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
    /// Tracks whether any gradient was accumulated on this slot since the last step/zero_grad
    /// (unifies inactive-expert no-drift semantics with `GpuAdamW`!).
    pub has_grad: bool,
    /// Per-slot active optimizer step count so inactive experts don't get biased `bc1/bc2` on reactivation.
    pub step_count: u64,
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
            has_grad: false,
            step_count: 0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
        self.has_grad = false;
    }

    pub fn accumulate_grad(&mut self, incoming: &[f32]) {
        assert_eq!(self.grad.len(), incoming.len(), "grad mismatch for {}", self.name);
        for (dst, &src) in self.grad.iter_mut().zip(incoming.iter()) {
            *dst += src;
        }
        self.has_grad = true;
    }

    /// Parallel zero-allocation decode + accumulate from raw little-endian GPU tensor bytes
    /// (`F32`, `F16`, or `BF16`) directly into this slot's FP32 gradient buffer.
    pub fn accumulate_grad_bytes(&mut self, raw: &[u8], dtype: PackedGradDType) {
        self.has_grad = true;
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
            && name != "wte.weight"
            && name != "lm_head.weight"
            && name != "engram.table.weight"
            && !name.ends_with(".moe.router.weight")
            && !name.ends_with(".moe.router.keys")
            && !name.ends_with(".moe.router.load_bias")
            && !name.ends_with(".moe.alpha")
            && !name.ends_with(".o_gate_proj.weight")
            && !["norm", "loop_film", "loop_emb", "alpha_proj", "beta_proj"]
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
        let (norm, _skipped, ms) = self.step_checked(grad_scale, None, false);
        (norm, ms)
    }

    /// Fused non-finite check + global L2 gradient norm + decoupled AdamW step (+ optional
    /// L1-hot `embShared` WTE row-mean projection in the same update pass, eliminating both
    /// `has_non_finite_grads()` and duplicate `wte_row_mean_f64()` full-RAM scans!).
    ///
    /// Returns `(global_grad_norm, skipped_non_finite, step_ms)`.
    pub fn step_checked(
        &mut self,
        grad_scale: f32,
        emb_shared: Option<(usize, usize, f64)>,
        external_non_finite: bool,
    ) -> (f64, bool, f64) {
        let t0 = Instant::now();
        const PAR_CHUNK: usize = 65_536;
        let grad_scale_f64 = f64::from(grad_scale);

        // Single parallel pass: global gradient L2 norm + non-finite detection across ALL slots
        // (including frozen/engram checks so overflow never mutates master weights).
        let (norm_sq, found_non_finite): (f64, bool) = self
            .slots
            .par_iter()
            .map(|(_, s)| {
                let count_norm = !s.is_engram && !s.frozen;
                if s.grad.len() >= PAR_CHUNK * 2 {
                    s.grad
                        .par_chunks(PAR_CHUNK)
                        .map(|chunk| {
                            let mut acc = 0.0_f64;
                            let mut bad = false;
                            for &g in chunk {
                                if !g.is_finite() {
                                    bad = true;
                                } else if count_norm {
                                    let gs = f64::from(g) * grad_scale_f64;
                                    acc += gs * gs;
                                }
                            }
                            (acc, bad)
                        })
                        .reduce(|| (0.0_f64, false), |a, b| (a.0 + b.0, a.1 || b.1))
                } else {
                    let mut acc = 0.0_f64;
                    let mut bad = false;
                    for &g in &s.grad {
                        if !g.is_finite() {
                            bad = true;
                        } else if count_norm {
                            let gs = f64::from(g) * grad_scale_f64;
                            acc += gs * gs;
                        }
                    }
                    (acc, bad)
                }
            })
            .reduce(|| (0.0_f64, false), |a, b| (a.0 + b.0, a.1 || b.1));

        if found_non_finite || external_non_finite || !norm_sq.is_finite() {
            self.zero_grads();
            return (f64::NAN, true, t0.elapsed().as_secs_f64() * 1000.0);
        }

        self.step_count += 1;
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
        let one_minus_b1 = 1.0 - cfg.beta1;
        let one_minus_b2 = 1.0 - cfg.beta2;

        #[inline]
        #[allow(clippy::too_many_arguments)]
        fn update_dense_slice(
            master: &mut [f32],
            m_buf: &mut [f32],
            v_buf: &mut [f32],
            grad: &mut [f32],
            eff_scale: f32,
            beta1: f32,
            one_minus_b1: f32,
            beta2: f32,
            one_minus_b2: f32,
            step_size: f32,
            inv_sqrt_bc2: f32,
            eps: f32,
            decay_mul: f32,
            apply_wd: bool,
        ) {
            if apply_wd {
                for (((w, m_ref), v_ref), g_ref) in master
                    .iter_mut()
                    .zip(m_buf.iter_mut())
                    .zip(v_buf.iter_mut())
                    .zip(grad.iter_mut())
                {
                    let g = *g_ref * eff_scale;
                    *g_ref = 0.0;
                    let m = beta1 * *m_ref + one_minus_b1 * g;
                    let v = beta2 * *v_ref + one_minus_b2 * g * g;
                    *m_ref = m;
                    *v_ref = v;
                    let denom = v.sqrt() * inv_sqrt_bc2 + eps;
                    *w = *w * decay_mul - step_size * (m / denom);
                }
            } else {
                for (((w, m_ref), v_ref), g_ref) in master
                    .iter_mut()
                    .zip(m_buf.iter_mut())
                    .zip(v_buf.iter_mut())
                    .zip(grad.iter_mut())
                {
                    let g = *g_ref * eff_scale;
                    *g_ref = 0.0;
                    let m = beta1 * *m_ref + one_minus_b1 * g;
                    let v = beta2 * *v_ref + one_minus_b2 * g * g;
                    *m_ref = m;
                    *v_ref = v;
                    let denom = v.sqrt() * inv_sqrt_bc2 + eps;
                    *w -= step_size * (m / denom);
                }
            }
        }

        let wte_proj_cfg = emb_shared.filter(|&(rows, cols, beta)| rows > 0 && cols > 0 && beta < 1.0);

        self.slots.par_iter_mut().for_each(|(name, slot)| {
            // Skip frozen params, selection-only load_bias, AND inactive experts (zero grad received)!
            if slot.frozen || !slot.has_grad || name.ends_with(".moe.router.load_bias") {
                slot.grad.fill(0.0);
                slot.has_grad = false;
                return;
            }
            slot.step_count += 1;
            slot.has_grad = false;
            let t = slot.step_count as i32;
            let bc1 = 1.0 - cfg.beta1.powi(t);
            let bc2 = 1.0 - cfg.beta2.powi(t);
            let lr = if slot.is_engram { cfg.engram_lr } else { cfg.lr };
            let wd = if slot.weight_decay {
                cfg.weight_decay
            } else {
                0.0
            };
            let step_size = lr / bc1;
            let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
            let decay_mul = 1.0 - lr * wd;
            let apply_wd = wd > 0.0;

            let is_wte = name == "embed_tokens.weight" || name == "wte.weight";
            if let Some((rows, cols, beta)) = wte_proj_cfg {
                if is_wte && slot.master.len() == rows.saturating_mul(cols) {
                    // Fused WTE update + L1-hot per-column FP64 delta sum (eliminates BOTH
                    // pre-step and post-step `wte_row_mean_f64()` 402 MiB RAM scans!).
                    const CHUNK_ROWS: usize = 512;
                    let chunk_elems = CHUNK_ROWS * cols;
                    let dw_sum = slot
                        .master
                        .par_chunks_mut(chunk_elems)
                        .zip(slot.m.par_chunks_mut(chunk_elems))
                        .zip(slot.v.par_chunks_mut(chunk_elems))
                        .zip(slot.grad.par_chunks_mut(chunk_elems))
                        .map(|(((mw, mm), mv), mg)| {
                            let mut local = vec![0.0_f64; cols];
                            for (((rw, rm), rv), rg) in mw
                                .chunks_exact_mut(cols)
                                .zip(mm.chunks_exact_mut(cols))
                                .zip(mv.chunks_exact_mut(cols))
                                .zip(mg.chunks_exact_mut(cols))
                            {
                                for (c, (((w, m_ref), v_ref), g_ref)) in rw
                                    .iter_mut()
                                    .zip(rm.iter_mut())
                                    .zip(rv.iter_mut())
                                    .zip(rg.iter_mut())
                                    .enumerate()
                                {
                                    let g = *g_ref * eff_scale;
                                    *g_ref = 0.0;
                                    let m = cfg.beta1 * *m_ref + one_minus_b1 * g;
                                    let v = cfg.beta2 * *v_ref + one_minus_b2 * g * g;
                                    *m_ref = m;
                                    *v_ref = v;
                                    let denom = v.sqrt() * inv_sqrt_bc2 + cfg.eps;
                                    let w_old = *w;
                                    let w_new = if apply_wd {
                                        w_old * decay_mul - step_size * (m / denom)
                                    } else {
                                        w_old - step_size * (m / denom)
                                    };
                                    *w = w_new;
                                    local[c] += f64::from(w_new) - f64::from(w_old);
                                }
                            }
                            local
                        })
                        .reduce(
                            || vec![0.0_f64; cols],
                            |mut a, b| {
                                for (dst, src) in a.iter_mut().zip(b.into_iter()) {
                                    *dst += src;
                                }
                                a
                            },
                        );
                    let scale = (1.0 - beta.clamp(0.0, 1.0)) / (rows as f64);
                    let dm: Vec<f32> = dw_sum.iter().map(|&s| (s * scale) as f32).collect();
                    slot.master.par_chunks_mut(cols).for_each(|row| {
                        for (w, &d) in row.iter_mut().zip(dm.iter()) {
                            *w -= d;
                        }
                    });
                    return;
                }
            }

            if slot.is_engram {
                for (((w, m_ref), v_ref), g_ref) in slot
                    .master
                    .iter_mut()
                    .zip(slot.m.iter_mut())
                    .zip(slot.v.iter_mut())
                    .zip(slot.grad.iter_mut())
                {
                    let g = *g_ref * eff_scale;
                    *g_ref = 0.0;
                    if g == 0.0 && *m_ref == 0.0 {
                        continue;
                    }
                    let m = cfg.beta1 * *m_ref + one_minus_b1 * g;
                    let v = cfg.beta2 * *v_ref + one_minus_b2 * g * g;
                    *m_ref = m;
                    *v_ref = v;
                    let denom = v.sqrt() * inv_sqrt_bc2 + cfg.eps;
                    let w_dec = if apply_wd { *w * decay_mul } else { *w };
                    *w = w_dec - step_size * (m / denom);
                }
            } else if slot.master.len() >= PAR_CHUNK * 2 {
                slot.master
                    .par_chunks_mut(PAR_CHUNK)
                    .zip(slot.m.par_chunks_mut(PAR_CHUNK))
                    .zip(slot.v.par_chunks_mut(PAR_CHUNK))
                    .zip(slot.grad.par_chunks_mut(PAR_CHUNK))
                    .for_each(|(((mw, mm), mv), mg)| {
                        update_dense_slice(
                            mw,
                            mm,
                            mv,
                            mg,
                            eff_scale,
                            cfg.beta1,
                            one_minus_b1,
                            cfg.beta2,
                            one_minus_b2,
                            step_size,
                            inv_sqrt_bc2,
                            cfg.eps,
                            decay_mul,
                            apply_wd,
                        );
                    });
            } else {
                update_dense_slice(
                    &mut slot.master,
                    &mut slot.m,
                    &mut slot.v,
                    &mut slot.grad,
                    eff_scale,
                    cfg.beta1,
                    one_minus_b1,
                    cfg.beta2,
                    one_minus_b2,
                    step_size,
                    inv_sqrt_bc2,
                    cfg.eps,
                    decay_mul,
                    apply_wd,
                );
            }
        });

        (grad_norm, false, t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Computes the exact FP64 row mean of `embed_tokens.weight` (shape `[rows, cols]`),
    /// matching upstream `crowdgpt/client/training/projection.py::_wte_row_mean`.
    pub fn wte_row_mean_f64(&self, rows: usize, cols: usize) -> Option<Vec<f64>> {
        if rows == 0 || cols == 0 {
            return None;
        }
        let slot = self
            .slots
            .get("embed_tokens.weight")
            .or_else(|| self.slots.get("wte.weight"))?;
        if slot.master.len() != rows.saturating_mul(cols) {
            return None;
        }
        const CHUNK_ROWS: usize = 1024;
        let mut sum = slot
            .master
            .par_chunks(CHUNK_ROWS * cols)
            .map(|chunk| {
                let mut local = vec![0.0_f64; cols];
                for row in chunk.chunks_exact(cols) {
                    for (acc, &v) in local.iter_mut().zip(row.iter()) {
                        *acc += f64::from(v);
                    }
                }
                local
            })
            .reduce(
                || vec![0.0_f64; cols],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b.into_iter()) {
                        *dst += src;
                    }
                    a
                },
            );
        let inv_rows = 1.0 / (rows as f64);
        for v in &mut sum {
            *v *= inv_rows;
        }
        Some(sum)
    }

    /// Applies shared-mode embedding step projection (`embShared = beta`, `deltaSchema = "embproj1"`):
    /// `dW <- dW - (1 - beta) * mean_rows(dW)`, matching `projection.py::_wte_project_step` in FP64.
    pub fn project_wte_step(&mut self, m0: &[f64], rows: usize, cols: usize, beta: f64) {
        if beta >= 1.0 || m0.len() != cols || rows == 0 || cols == 0 {
            return;
        }
        let Some(m1) = self.wte_row_mean_f64(rows, cols) else {
            return;
        };
        let scale = 1.0 - beta.clamp(0.0, 1.0);
        let dm: Vec<f32> = m1
            .iter()
            .zip(m0.iter())
            .map(|(&a, &b)| ((a - b) * scale) as f32)
            .collect();
        let key = if self.slots.contains_key("embed_tokens.weight") {
            "embed_tokens.weight"
        } else {
            "wte.weight"
        };
        let Some(slot) = self.slots.get_mut(key) else {
            return;
        };
        if slot.master.len() != rows.saturating_mul(cols) {
            return;
        }
        slot.master.par_chunks_mut(cols).for_each(|row| {
            for (w, &d) in row.iter_mut().zip(dm.iter()) {
                *w -= d;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wte_shared_mode_projection_retains_exact_beta_of_row_mean_shift() {
        let rows = 2048usize;
        let cols = 32usize;
        let mut init = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                init[r * cols + c] = ((r * 31 + c * 17) % 101) as f32 * 0.01 - 0.5;
            }
        }
        let mut opt = HostAdamW::new(HostAdamWConfig {
            lr: 1e-3,
            weight_decay: 0.01,
            grad_clip_norm: 0.0,
            ..Default::default()
        });
        opt.register("embed_tokens.weight".into(), init.clone());
        let m0 = opt.wte_row_mean_f64(rows, cols).expect("m0");

        // Constant shared shift + per-row varying gradient
        let mut grad = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                grad[r * cols + c] = 0.25 + if r % 2 == 0 { 0.05 } else { -0.05 } * ((c + 1) as f32);
            }
        }
        opt.accumulate("embed_tokens.weight", &grad);
        let _ = opt.step(1.0);
        let m_unproj = opt.wte_row_mean_f64(rows, cols).expect("m_unproj");
        let beta = 0.1_f64;
        opt.project_wte_step(&m0, rows, cols, beta);
        let m_proj = opt.wte_row_mean_f64(rows, cols).expect("m_proj");

        for c in 0..cols {
            let expected = m0[c] + beta * (m_unproj[c] - m0[c]);
            assert!(
                (m_proj[c] - expected).abs() < 1e-6,
                "col {c}: got {}, expected {}",
                m_proj[c],
                expected
            );
        }

        // Verify fused `step_checked` matches two-pass `wte_row_mean_f64 + step + project_wte_step`
        let mut opt2 = HostAdamW::new(HostAdamWConfig {
            lr: 1e-3,
            weight_decay: 0.01,
            grad_clip_norm: 0.0,
            ..Default::default()
        });
        opt2.register("embed_tokens.weight".into(), init.clone());
        opt2.accumulate("embed_tokens.weight", &grad);
        let (_n2, skipped, _) = opt2.step_checked(1.0, Some((rows, cols, beta)), false);
        assert!(!skipped);
        for (i, (&a, &b)) in opt.slots["embed_tokens.weight"]
            .master
            .iter()
            .zip(opt2.slots["embed_tokens.weight"].master.iter())
            .enumerate()
        {
            assert!((a - b).abs() < 1e-6, "idx {i}: legacy={a} fused={b}");
        }

        // Non-finite guard skips update without mutating master weights
        let before = opt2.slots["embed_tokens.weight"].master.clone();
        let mut bad_g = grad.clone();
        bad_g[7] = f32::NAN;
        opt2.accumulate("embed_tokens.weight", &bad_g);
        let (_nb, skipped_bad, _) = opt2.step_checked(1.0, Some((rows, cols, beta)), false);
        assert!(skipped_bad);
        assert_eq!(opt2.slots["embed_tokens.weight"].master, before);
    }
}
