use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HostAdamWConfig {
    pub lr: f32,
    pub engram_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
}

impl Default for HostAdamWConfig {
    fn default() -> Self {
        Self {
            lr: 4e-4,
            engram_lr: 4e-3,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.1,
            grad_clip_norm: 1.0,
        }
    }
}

pub struct ParamSlot {
    pub name: String,
    pub master: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub grad: Vec<f32>,
    pub weight_decay: bool,
    pub is_engram: bool,
    pub frozen: bool,
}

impl ParamSlot {
    pub fn new(name: String, initial: Vec<f32>, weight_decay: bool, is_engram: bool) -> Self {
        let len = initial.len();
        Self {
            name,
            master: initial,
            m: vec![0.0; len],
            v: vec![0.0; len],
            grad: vec![0.0; len],
            weight_decay,
            is_engram,
            frozen: false,
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    pub fn accumulate_grad(&mut self, incoming: &[f32]) {
        assert_eq!(self.grad.len(), incoming.len(), "grad mismatch for {}", self.name);
        for (dst, &src) in self.grad.iter_mut().zip(incoming.iter()) {
            *dst += src;
        }
    }
}

/// Rayon-parallel FP32 Master + AdamW in Host RAM.
/// Keeps 12 bytes/param off consumer 8 GB GPUs and updates in ~20-60ms on multi-core CPUs.
pub struct HostAdamW {
    pub config: HostAdamWConfig,
    pub step_count: u64,
    pub slots: BTreeMap<String, ParamSlot>,
}

impl HostAdamW {
    pub fn new(config: HostAdamWConfig) -> Self {
        Self {
            config,
            step_count: 0,
            slots: BTreeMap::new(),
        }
    }

    pub fn should_decay(name: &str) -> bool {
        name.ends_with(".weight")
            && name != "embed_tokens.weight"
            && name != "engram.table.weight"
            && !["norm", "alpha_proj", "beta_proj"]
                .iter()
                .any(|k| name.contains(k))
    }

    pub fn register(&mut self, name: String, initial: Vec<f32>) {
        let is_engram = name == "engram.table.weight";
        let wd = Self::should_decay(&name);
        self.slots
            .insert(name.clone(), ParamSlot::new(name, initial, wd, is_engram));
    }

    pub fn set_frozen(&mut self, name: &str, frozen: bool) {
        if let Some(slot) = self.slots.get_mut(name) {
            slot.frozen = frozen;
        }
    }

    pub fn zero_grads(&mut self) {
        self.slots.par_iter_mut().for_each(|(_, slot)| {
            slot.zero_grad();
        });
    }

    pub fn accumulate(&mut self, name: &str, incoming: &[f32]) {
        if let Some(slot) = self.slots.get_mut(name) {
            slot.accumulate_grad(incoming);
        }
    }

    /// Scans all accumulated parameter gradients in parallel for NaN/Inf (used by GradScaler
    /// before mutating master weights or AdamW moments).
    pub fn has_non_finite_grads(&self) -> bool {
        self.slots
            .par_iter()
            .any(|(_, s)| s.grad.iter().any(|g| !g.is_finite()))
    }

    /// Executes global L2 gradient clipping + decoupled AdamW step across all parameters in parallel.
    /// Returns `(global_grad_norm, step_ms)`.
    pub fn step(&mut self, grad_scale: f32) -> (f64, f64) {
        let t0 = Instant::now();
        self.step_count += 1;
        let t = self.step_count as i32;

        // Global gradient L2 norm (excluding engram table & frozen params, matching v1.7 convention)
        let norm_sq: f64 = self
            .slots
            .par_iter()
            .filter(|(_, s)| !s.is_engram && !s.frozen)
            .map(|(_, s)| {
                s.grad
                    .iter()
                    .map(|&g| {
                        let gs = f64::from(g) * f64::from(grad_scale);
                        gs * gs
                    })
                    .sum::<f64>()
            })
            .sum();
        let grad_norm = norm_sq.sqrt();
        let clip_coef = if self.config.grad_clip_norm > 0.0
            && grad_norm > f64::from(self.config.grad_clip_norm)
        {
            (f64::from(self.config.grad_clip_norm) / (grad_norm + 1e-6)) as f32
        } else {
            1.0
        };
        let eff_scale = grad_scale * clip_coef;

        let cfg = self.config;
        let bc1 = 1.0 - cfg.beta1.powi(t);
        let bc2 = 1.0 - cfg.beta2.powi(t);

        self.slots.par_iter_mut().for_each(|(_, slot)| {
            if slot.frozen {
                return;
            }
            let lr = if slot.is_engram { cfg.engram_lr } else { cfg.lr };
            let wd = if slot.weight_decay {
                cfg.weight_decay
            } else {
                0.0
            };
            let step_size = lr / bc1;
            let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
            let decay_mul = 1.0 - lr * wd;

            for i in 0..slot.master.len() {
                let g = slot.grad[i] * eff_scale;
                // Skip untouched sparse engram rows cleanly
                if slot.is_engram && g == 0.0 && slot.m[i] == 0.0 {
                    continue;
                }
                let m = cfg.beta1 * slot.m[i] + (1.0 - cfg.beta1) * g;
                let v = cfg.beta2 * slot.v[i] + (1.0 - cfg.beta2) * g * g;
                slot.m[i] = m;
                slot.v[i] = v;
                let denom = v.sqrt() * inv_sqrt_bc2 + cfg.eps;
                let w = if wd > 0.0 {
                    slot.master[i] * decay_mul
                } else {
                    slot.master[i]
                };
                slot.master[i] = w - step_size * (m / denom);
            }
        });

        (grad_norm, t0.elapsed().as_secs_f64() * 1000.0)
    }
}
