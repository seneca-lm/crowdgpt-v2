use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedGradDType {
    F32,
    F16,
    Bf16,
}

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

    /// Parallel zero-allocation decode + accumulate from raw little-endian GPU tensor bytes
    /// (`F32`, `F16`, or `BF16`) directly into this slot's FP32 gradient buffer.
    pub fn accumulate_grad_bytes(&mut self, raw: &[u8], dtype: PackedGradDType) {
        const PAR_CHUNK: usize = 65_536;
        match dtype {
            PackedGradDType::F32 => {
                assert_eq!(
                    raw.len(),
                    self.grad.len() * 4,
                    "f32 grad byte mismatch for {}",
                    self.name
                );
                if self.grad.len() >= PAR_CHUNK * 2 {
                    self.grad
                        .par_chunks_mut(PAR_CHUNK)
                        .zip(raw.par_chunks(PAR_CHUNK * 4))
                        .for_each(|(dst_c, src_c)| {
                            for (dst, b) in dst_c.iter_mut().zip(src_c.chunks_exact(4)) {
                                *dst += f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                            }
                        });
                } else {
                    for (dst, b) in self.grad.iter_mut().zip(raw.chunks_exact(4)) {
                        *dst += f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
            }
            PackedGradDType::F16 => {
                assert_eq!(
                    raw.len(),
                    self.grad.len() * 2,
                    "f16 grad byte mismatch for {}",
                    self.name
                );
                if self.grad.len() >= PAR_CHUNK * 2 {
                    self.grad
                        .par_chunks_mut(PAR_CHUNK)
                        .zip(raw.par_chunks(PAR_CHUNK * 2))
                        .for_each(|(dst_c, src_c)| {
                            for (dst, b) in dst_c.iter_mut().zip(src_c.chunks_exact(2)) {
                                *dst += f16::from_le_bytes([b[0], b[1]]).to_f32();
                            }
                        });
                } else {
                    for (dst, b) in self.grad.iter_mut().zip(raw.chunks_exact(2)) {
                        *dst += f16::from_le_bytes([b[0], b[1]]).to_f32();
                    }
                }
            }
            PackedGradDType::Bf16 => {
                assert_eq!(
                    raw.len(),
                    self.grad.len() * 2,
                    "bf16 grad byte mismatch for {}",
                    self.name
                );
                if self.grad.len() >= PAR_CHUNK * 2 {
                    self.grad
                        .par_chunks_mut(PAR_CHUNK)
                        .zip(raw.par_chunks(PAR_CHUNK * 2))
                        .for_each(|(dst_c, src_c)| {
                            for (dst, b) in dst_c.iter_mut().zip(src_c.chunks_exact(2)) {
                                *dst += bf16::from_le_bytes([b[0], b[1]]).to_f32();
                            }
                        });
                } else {
                    for (dst, b) in self.grad.iter_mut().zip(raw.chunks_exact(2)) {
                        *dst += bf16::from_le_bytes([b[0], b[1]]).to_f32();
                    }
                }
            }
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

    /// Accumulates a batch of raw little-endian GPU tensor buffers (`F32`/`F16`/`BF16`) into
    /// FP32 host gradient slots in parallel across all CPU cores (both across slots and within
    /// large tensors like `embed_tokens.weight`) with zero intermediate `Vec<f32>` allocations.
    pub fn accumulate_batch_bytes(&mut self, items: &[(&str, PackedGradDType, &[u8])]) {
        if items.is_empty() {
            return;
        }
        let lookup: HashMap<&str, (PackedGradDType, &[u8])> = items
            .iter()
            .map(|&(name, dt, bytes)| (name, (dt, bytes)))
            .collect();
        let mut targets: Vec<(&mut ParamSlot, PackedGradDType, &[u8])> =
            Vec::with_capacity(items.len());
        for (name, slot) in self.slots.iter_mut() {
            if let Some(&(dt, bytes)) = lookup.get(name.as_str()) {
                targets.push((slot, dt, bytes));
            }
        }
        targets.into_par_iter().for_each(|(slot, dt, bytes)| {
            slot.accumulate_grad_bytes(bytes, dt);
        });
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
