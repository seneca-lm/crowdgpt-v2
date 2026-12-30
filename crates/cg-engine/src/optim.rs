use half::{bf16, f16};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedGradDType {
    F32,
    F16,
    Bf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HostOptimMode {
    #[default]
    AdamW,
    Muon,
    NorMuon,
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
    /// Optimizer family for eligible 2D projection matrices (`AdamW` default; `Muon` / `NorMuon`
    /// applies Newton-Schulz-5 orthogonalization to 2D hidden matrices while keeping embeddings,
    /// norms, routers, gates, alphas & Engram on AdamW — exact parity with `crowd_moe/muon.py`!).
    #[serde(default)]
    pub mode: HostOptimMode,
    #[serde(default = "default_muon_lr")]
    pub muon_lr: f32,
    #[serde(default = "default_muon_momentum")]
    pub muon_momentum: f32,
    #[serde(default = "default_muon_ns_steps")]
    pub muon_ns_steps: usize,
    #[serde(default = "default_muon_norm_beta2")]
    pub muon_norm_beta2: f32,
    #[serde(default = "default_muon_weight_decay")]
    pub muon_weight_decay: f32,
}

fn default_muon_lr() -> f32 {
    3.0e-3
}
fn default_muon_momentum() -> f32 {
    0.95
}
fn default_muon_ns_steps() -> usize {
    5
}
fn default_muon_norm_beta2() -> f32 {
    0.95
}
fn default_muon_weight_decay() -> f32 {
    0.02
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
            mode: HostOptimMode::AdamW,
            muon_lr: default_muon_lr(),
            muon_momentum: default_muon_momentum(),
            muon_ns_steps: default_muon_ns_steps(),
            muon_norm_beta2: default_muon_norm_beta2(),
            muon_weight_decay: default_muon_weight_decay(),
        }
    }
}

/// Shared squared-Frobenius-norm floor below which Rust Host & GPU Newton-Schulz-5 return exact zero
/// (prevents quintic 485x small-signal gain from amplifying sub-1e-12 noise into a finite update;
/// Post-Astra `idea_008` — note Python `crowd_moe/muon.py` uses `eps=1e-7` without a hard cutoff).
pub const NS5_MIN_NORM_SQ: f64 = 1e-24;

/// Computes approximate polar factor `U V^T` of a row-major `[rows, cols]` matrix `g` via quintic
/// Newton-Schulz iterations (`a=3.4445, b=-4.7750, c=2.0315`), matching `crowd_moe/muon.py`!
/// Always transposes internally when `rows > cols` so `NS5(G^T) == NS5(G)^T` (transpose equivariance)
/// and handles zero/degenerate matrices safely.
pub fn zeropower_via_newtonschulz5_f32(
    g: &[f32],
    rows: usize,
    cols: usize,
    steps: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(g.len(), rows.saturating_mul(cols), "NS5 shape mismatch");
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let norm_sq: f64 = g.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if !norm_sq.is_finite() || norm_sq <= NS5_MIN_NORM_SQ {
        return vec![0.0_f32; g.len()];
    }
    let inv_norm = (1.0 / (norm_sq.sqrt() + f64::from(eps))) as f32;

    let transposed = rows > cols;
    let (m, n) = if transposed { (cols, rows) } else { (rows, cols) };

    // Copy & normalize into working row-major buffer `x [m, n]` (with `m <= n`).
    let mut x = vec![0.0_f32; m * n];
    if transposed {
        for r in 0..rows {
            for c in 0..cols {
                x[c * n + r] = g[r * cols + c] * inv_norm;
            }
        }
    } else {
        for (dst, &src) in x.iter_mut().zip(g.iter()) {
            *dst = src * inv_norm;
        }
    }

    const A_COEF: f32 = 3.4445;
    const B_COEF: f32 = -4.7750;
    const C_COEF: f32 = 2.0315;

    let mut a_mat = vec![0.0_f32; m * m];
    let mut b_mat = vec![0.0_f32; m * m];
    let mut x_next = vec![0.0_f32; m * n];

    for _ in 0..steps {
        // 1. Symmetric Gram matrix `A = X @ X^T` (`[m, m]`)
        for i in 0..m {
            let xi = &x[i * n..(i + 1) * n];
            for j in i..m {
                let xj = &x[j * n..(j + 1) * n];
                let mut acc = 0.0_f32;
                for k in 0..n {
                    acc += xi[k] * xj[k];
                }
                a_mat[i * m + j] = acc;
                a_mat[j * m + i] = acc;
            }
        }
        // 2. Symmetric `B = b * A + c * (A @ A)` (`[m, m]`)
        for i in 0..m {
            let ai = &a_mat[i * m..(i + 1) * m];
            for j in i..m {
                let aj = &a_mat[j * m..(j + 1) * m];
                let mut acc = 0.0_f32;
                for k in 0..m {
                    acc += ai[k] * aj[k];
                }
                let val = B_COEF * ai[j] + C_COEF * acc;
                b_mat[i * m + j] = val;
                b_mat[j * m + i] = val;
            }
        }
        // 3. `X_next = a * X + B @ X` (`[m, n]`, inner contiguous `j` loop for SIMD auto-vec)
        for i in 0..m {
            let out_row = &mut x_next[i * n..(i + 1) * n];
            let xi = &x[i * n..(i + 1) * n];
            for j in 0..n {
                out_row[j] = A_COEF * xi[j];
            }
            let bi = &b_mat[i * m..(i + 1) * m];
            for k in 0..m {
                let bik = bi[k];
                let xk = &x[k * n..(k + 1) * n];
                for j in 0..n {
                    out_row[j] += bik * xk[j];
                }
            }
        }
        std::mem::swap(&mut x, &mut x_next);
    }

    if transposed {
        let mut out = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = x[c * n + r];
            }
        }
        out
    } else {
        x
    }
}

pub struct ParamSlot {
    pub name: String,
    pub master: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub grad: Vec<f32>,
    /// Optional 2D `[out, in]` matrix dimensions (enables exact Muon / NorMuon orthogonalization!).
    pub shape_2d: Option<(usize, usize)>,
    /// Compact per-output-neuron variance tracker `[out]` allocated lazily only in `NorMuon` mode.
    pub row_v: Vec<f32>,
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
        Self::new_with_shape(name, initial, weight_decay, is_engram, None)
    }

    pub fn new_with_shape(
        name: String,
        initial: Vec<f32>,
        weight_decay: bool,
        is_engram: bool,
        shape_2d: Option<(usize, usize)>,
    ) -> Self {
        let len = initial.len();
        Self {
            name,
            master: initial,
            m: vec![0.0; len],
            v: vec![0.0; len],
            grad: vec![0.0; len],
            shape_2d,
            row_v: Vec::new(),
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

    /// Canonical full optimizer-state reset for fresh reloads & mode transitions (Post-Astra idea_005).
    /// Clears `m`, `v`, `row_v`, `grad`, `has_grad`, and `step_count` so no history can leak across tickets!
    pub fn reset_state(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.row_v.clear();
        self.grad.fill(0.0);
        self.has_grad = false;
        self.step_count = 0;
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
    /// Counts actual Newton-Schulz-5 executions (verifies Muon/NorMuon dispatch!).
    pub ns_call_count: AtomicU64,
}

impl HostAdamW {
    pub fn new(config: HostAdamWConfig) -> Self {
        Self {
            config,
            step_count: 0,
            slots: BTreeMap::new(),
            ns_call_count: AtomicU64::new(0),
        }
    }

    pub fn ns_calls(&self) -> u64 {
        self.ns_call_count.load(Ordering::Relaxed)
    }

    pub fn reset_all_states(&mut self) {
        for slot in self.slots.values_mut() {
            slot.reset_state();
        }
        self.step_count = 0;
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

    /// Exact Muon/NorMuon 2D matrix eligibility manifest (matches `crowd_moe/muon.py` & Astra #003/`idea_005`):
    /// eligible iff `should_decay(name)`, NOT an `engram.*` projection (`engram.proj.weight` uses AdamW+decay
    /// in Python `muon.py:189-209`!), AND `shape_2d == Some((r, c))` with `r >= 2 && c >= 2`.
    pub fn is_muon_eligible(name: &str, shape_2d: Option<(usize, usize)>) -> bool {
        matches!(shape_2d, Some((r, c)) if r >= 2 && c >= 2)
            && !name.starts_with("engram.")
            && Self::should_decay(name)
    }

    pub fn register(&mut self, name: String, initial: Vec<f32>) {
        self.register_with_shape(name, initial, None);
    }

    pub fn register_with_shape(
        &mut self,
        name: String,
        initial: Vec<f32>,
        shape_2d: Option<(usize, usize)>,
    ) {
        let is_engram = name == "engram.table.weight";
        let wd = Self::should_decay(&name);
        let valid_shape = shape_2d.filter(|&(r, c)| r.saturating_mul(c) == initial.len());
        self.slots.insert(
            name.clone(),
            ParamSlot::new_with_shape(name, initial, wd, is_engram, valid_shape),
        );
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
        let ns_counter = &self.ns_call_count;

        self.slots.par_iter_mut().for_each(|(name, slot)| {
            // Skip frozen params, selection-only load_bias, AND inactive experts (zero grad received)!
            if slot.frozen || !slot.has_grad || name.ends_with(".moe.router.load_bias") {
                slot.grad.fill(0.0);
                slot.has_grad = false;
                return;
            }
            slot.step_count += 1;
            slot.has_grad = false;

            // Muon / NorMuon path for eligible 2D projection matrices (exact parity with `crowd_moe/muon.py`)!
            if cfg.mode != HostOptimMode::AdamW && Self::is_muon_eligible(name, slot.shape_2d) {
                let (rows, cols) = slot.shape_2d.unwrap();
                let mom = cfg.muon_momentum;
                let one_minus_m = 1.0 - mom;
                let mut upd_in = vec![0.0_f32; slot.master.len()];
                for ((m_ref, g_ref), u_out) in slot
                    .m
                    .iter_mut()
                    .zip(slot.grad.iter_mut())
                    .zip(upd_in.iter_mut())
                {
                    let g = *g_ref * eff_scale;
                    *g_ref = 0.0;
                    let buf = mom * *m_ref + one_minus_m * g;
                    *m_ref = buf;
                    // Nesterov momentum: `g.lerp(buf, mom)`
                    *u_out = one_minus_m * g + mom * buf;
                }

                ns_counter.fetch_add(1, Ordering::Relaxed);
                let mut orth = zeropower_via_newtonschulz5_f32(
                    &upd_in,
                    rows,
                    cols,
                    cfg.muon_ns_steps,
                    1e-7,
                );
                // Moonlight / Kimi-K2 aspect-ratio RMS scaling: `0.2 * sqrt(max(rows, cols))`
                let rms_scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
                for x in &mut orth {
                    *x *= rms_scale;
                }

                if cfg.mode == HostOptimMode::NorMuon {
                    if slot.row_v.len() != rows {
                        slot.row_v.resize(rows, 0.0);
                    }
                    let b2 = cfg.muon_norm_beta2;
                    let one_minus_b2 = 1.0 - b2;
                    let bc2_row = 1.0 - b2.powi(slot.step_count as i32);
                    let inv_cols = 1.0 / (cols as f32);
                    let mut pre_sq = 0.0_f64;
                    for &x in &orth {
                        pre_sq += f64::from(x) * f64::from(x);
                    }
                    let pre_norm = (pre_sq.sqrt() as f32).max(cfg.eps);

                    let mut post_sq = 0.0_f64;
                    for r in 0..rows {
                        let row = &mut orth[r * cols..(r + 1) * cols];
                        let mut rsq = 0.0_f32;
                        for &x in row.iter() {
                            rsq += x * x;
                        }
                        let rv = b2 * slot.row_v[r] + one_minus_b2 * (rsq * inv_cols);
                        slot.row_v[r] = rv;
                        let denom = (rv / bc2_row).sqrt() + cfg.eps;
                        let inv_d = 1.0 / denom;
                        for x in row.iter_mut() {
                            *x *= inv_d;
                            post_sq += f64::from(*x) * f64::from(*x);
                        }
                    }
                    let post_norm = (post_sq.sqrt() as f32).max(cfg.eps);
                    let renorm = pre_norm / post_norm;
                    for x in &mut orth {
                        *x *= renorm;
                    }
                }

                let m_lr = cfg.muon_lr;
                let decay_mul_m = 1.0 - m_lr * cfg.muon_weight_decay;
                if cfg.muon_weight_decay > 0.0 {
                    for (w, &u) in slot.master.iter_mut().zip(orth.iter()) {
                        *w = *w * decay_mul_m - m_lr * u;
                    }
                } else {
                    for (w, &u) in slot.master.iter_mut().zip(orth.iter()) {
                        *w -= m_lr * u;
                    }
                }
                return;
            }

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

    #[test]
    fn ns5_rectangular_nonsymmetric_square_rank1_zero_and_transpose_equivariance() {
        let transpose = |a: &[f32], r: usize, c: usize| -> Vec<f32> {
            let mut t = vec![0.0_f32; r * c];
            for i in 0..r {
                for j in 0..c {
                    t[j * r + i] = a[i * c + j];
                }
            }
            t
        };

        // 1. Zero & sub-threshold (`<= 1e-12` norm) -> exact zero; above threshold (`2e-12` norm) -> nonzero finite!
        let z = zeropower_via_newtonschulz5_f32(&vec![0.0_f32; 24], 4, 6, 5, 1e-7);
        assert!(z.iter().all(|&x| x == 0.0));
        let sub_thresh = zeropower_via_newtonschulz5_f32(&[0.5e-12_f32, 0.0, 0.0, 0.0], 2, 2, 5, 1e-7);
        assert!(sub_thresh.iter().all(|&x| x == 0.0), "Sub-threshold 0.5e-12 must zero cleanly!");
        let above_thresh = zeropower_via_newtonschulz5_f32(&[2.0e-12_f32, 0.0, 0.0, 0.0], 2, 2, 5, 1e-7);
        assert!(above_thresh[0].is_finite() && above_thresh[0] > 0.0, "Above-threshold 2e-12 must stay nonzero!");

        // 2. Rectangular (4x10 & 10x4) + Nonsymmetric Square (8x8) transpose equivariance!
        for (rows, cols, seed) in [(4usize, 10usize, 11u64), (10, 4, 22), (8, 8, 33)] {
            let mut state = seed;
            let g: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407 + i as u64);
                    (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
                })
                .collect();
            let o1 = zeropower_via_newtonschulz5_f32(&g, rows, cols, 5, 1e-7);
            let gt = transpose(&g, rows, cols);
            let o2 = zeropower_via_newtonschulz5_f32(&gt, cols, rows, 5, 1e-7);
            let o2t = transpose(&o2, cols, rows);
            let max_diff = o1
                .iter()
                .zip(o2t.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "NS5 transpose equivariance failed for {rows}x{cols}: max_diff={max_diff:.3e}"
            );
            // Check quintic NS5 approximate semi-orthogonality (singular values sit in Keller Jordan's [0.60, 1.20] band -> diagonal in [0.35, 1.45], off-diagonal small)!
            let m = rows.min(cols);
            let (mat, n) = if rows <= cols { (&o1, cols) } else { (&o2, rows) };
            for i in 0..m {
                for j in 0..m {
                    let dot: f32 = (0..n).map(|k| mat[i * n + k] * mat[j * n + k]).sum();
                    if i == j {
                        assert!(
                            (0.35..=1.45).contains(&dot),
                            "NS5 polar diag ({rows}x{cols}) at ({i},{i}) out of quintic band: got {dot:.4}"
                        );
                    } else {
                        assert!(
                            dot.abs() < 0.25,
                            "NS5 polar off-diag ({rows}x{cols}) at ({i},{j}) too large: got {dot:.4}"
                        );
                    }
                }
            }
        }

        // 2b. Exact Python (`crowd_moe/muon.py::zeropower_via_newtonschulz5`) <-> Rust cross-language parity (< 1e-6)!
        let g_py: Vec<f32> = (0..24).map(|i| (((i * 7 + 3) % 19) as f32) / 10.0 - 0.9).collect();
        let expected_py: [f32; 24] = [
            -0.3624697, 0.1564597, 0.6141452, -0.1293211, 0.0385775, -0.7121921,
            -0.0717666, 0.1236714, -0.5026581, 0.1035111, 0.6360365, -0.3346831,
            0.0953662, 0.5388156, 0.0641503, 0.2482647, -0.6551829, -0.1339818,
            0.4075876, -0.366677, 0.0458925, 0.6711017, -0.194858, 0.0123161,
        ];
        let got_rs = zeropower_via_newtonschulz5_f32(&g_py, 4, 6, 5, 1e-7);
        let max_py_diff = got_rs
            .iter()
            .zip(expected_py.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_py_diff < 2e-6,
            "Python <-> Rust NS5 parity mismatch: max_diff={max_py_diff:.3e}"
        );

        // 3. Rank-1 matrix `u outer v`: polar factor must stay finite & aligned with `u outer v / (||u|| ||v||)`!
        let u = [1.0_f32, -2.0, 0.5, 1.5];
        let v = [0.3_f32, -0.7, 1.2, 0.4, -0.9, 0.8];
        let mut r1 = vec![0.0_f32; 24];
        for i in 0..4 {
            for j in 0..6 {
                r1[i * 6 + j] = u[i] * v[j];
            }
        }
        let or1 = zeropower_via_newtonschulz5_f32(&r1, 4, 6, 5, 1e-7);
        assert!(or1.iter().all(|x| x.is_finite()));
        let dot: f32 = r1.iter().zip(or1.iter()).map(|(&a, &b)| a * b).sum();
        let nr1: f32 = r1.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let nor1: f32 = or1.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(dot / (nr1 * nor1) > 0.9999, "Rank-1 polar alignment broken!");
    }

    #[test]
    fn host_muon_and_normuon_eligibility_inactive_expert_and_norm_preservation() {
        // Eligibility manifest matches Astra #003, idea_005 & crowd_moe/muon.py strictly:
        assert!(HostAdamW::is_muon_eligible("core_blocks.0.moe.experts.0.gate_proj.weight", Some((8, 4))));
        assert!(HostAdamW::is_muon_eligible("core_blocks.0.q_proj.weight", Some((8, 8))));
        assert!(!HostAdamW::is_muon_eligible("engram.proj.weight", Some((8, 4))));
        assert!(HostAdamW::should_decay("engram.proj.weight"));
        assert!(!HostAdamW::is_muon_eligible("embed_tokens.weight", Some((64, 8))));
        assert!(!HostAdamW::is_muon_eligible("core_blocks.0.o_gate_proj.weight", Some((4, 8))));
        assert!(!HostAdamW::is_muon_eligible("core_blocks.0.deltanet.alpha_proj.weight", Some((4, 8))));
        assert!(!HostAdamW::is_muon_eligible("core_blocks.0.deltanet.beta_proj.weight", Some((4, 8))));
        assert!(!HostAdamW::is_muon_eligible("core_blocks.0.moe.router.keys", Some((4, 8))));
        assert!(!HostAdamW::is_muon_eligible("core_blocks.0.moe.router.load_bias", Some((4, 1))));
        assert!(!HostAdamW::is_muon_eligible("core_blocks.0.moe.alpha", Some((2, 4))));

        // Run NorMuon with 1 active expert matrix, 1 inactive expert matrix, and 1 control tensor!
        let mut opt = HostAdamW::new(HostAdamWConfig {
            mode: HostOptimMode::NorMuon,
            lr: 1e-3,
            muon_lr: 3e-3,
            muon_weight_decay: 0.0,
            grad_clip_norm: 0.0,
            ..Default::default()
        });
        let init_e0: Vec<f32> = (0..32).map(|i| (i as f32) * 0.05 - 0.8).collect();
        let init_e1: Vec<f32> = (0..32).map(|i| (i as f32) * -0.03 + 0.4).collect();
        let init_ctrl = vec![0.25_f32; 16];
        opt.register_with_shape("core_blocks.0.moe.experts.0.gate_proj.weight".into(), init_e0.clone(), Some((8, 4)));
        opt.register_with_shape("core_blocks.0.moe.experts.1.gate_proj.weight".into(), init_e1.clone(), Some((8, 4)));
        opt.register_with_shape("core_blocks.0.o_gate_proj.weight".into(), init_ctrl.clone(), Some((2, 8)));

        let grad_e0: Vec<f32> = (0..32).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.6).collect();
        let grad_ctrl = vec![0.1_f32; 16];
        opt.accumulate("core_blocks.0.moe.experts.0.gate_proj.weight", &grad_e0);
        opt.accumulate("core_blocks.0.o_gate_proj.weight", &grad_ctrl);
        let (_, skipped, _) = opt.step_checked(1.0, None, false);
        assert!(!skipped);

        // Inactive expert 1 MUST stay bitwise identical with step_count == 0!
        let s1 = &opt.slots["core_blocks.0.moe.experts.1.gate_proj.weight"];
        assert_eq!(s1.master, init_e1);
        assert_eq!(s1.step_count, 0);
        assert!(s1.row_v.is_empty());

        // Active expert 0 MUST have moved AND allocated row_v[8], AND step norm MUST match Muon pre-norm!
        let s0 = &opt.slots["core_blocks.0.moe.experts.0.gate_proj.weight"];
        assert_eq!(s0.step_count, 1);
        assert_eq!(s0.row_v.len(), 8);
        let delta_normuon: Vec<f32> = s0.master.iter().zip(init_e0.iter()).map(|(&a, &b)| a - b).collect();
        let norm_nm: f32 = delta_normuon.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(norm_nm > 1e-4);

        // Compare Frobenius step norm against plain Muon (must match exact norm preservation!)
        let mut opt_m = HostAdamW::new(HostAdamWConfig {
            mode: HostOptimMode::Muon,
            lr: 1e-3,
            muon_lr: 3e-3,
            muon_weight_decay: 0.0,
            grad_clip_norm: 0.0,
            ..Default::default()
        });
        opt_m.register_with_shape("core_blocks.0.moe.experts.0.gate_proj.weight".into(), init_e0.clone(), Some((8, 4)));
        opt_m.accumulate("core_blocks.0.moe.experts.0.gate_proj.weight", &grad_e0);
        let _ = opt_m.step_checked(1.0, None, false);
        let norm_m: f32 = opt_m.slots["core_blocks.0.moe.experts.0.gate_proj.weight"]
            .master
            .iter()
            .zip(init_e0.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!((norm_nm - norm_m).abs() < 1e-5, "NorMuon Frobenius norm drift: {norm_nm} vs {norm_m}");

        // Control tensor `o_gate_proj.weight` MUST have used AdamW (not Muon, no row_v!)
        let sc = &opt.slots["core_blocks.0.o_gate_proj.weight"];
        assert!(sc.row_v.is_empty());
        assert!((sc.master[0] - (0.25 - 1e-3)).abs() < 1e-5);
        assert_eq!(opt.ns_calls(), 1, "Expected exactly 1 NS5 call for active expert 0");
    }

    /// Astra `idea_005` P0 Falsifier: 16 steps of `diag(1, 0)` on Engine A, then canonical fresh reload
    /// of identical zero master into Engine A and clean Engine B, followed by one step of `I / sqrt(2)`.
    /// Without clearing `row_v`, row-0 suffers a 19x old-variance leak (cosine 0.93153 < 0.95)!
    /// With `reset_state()`, A and B MUST match bitwise/FP32-exactly on every row!
    #[test]
    fn normuon_reload_clears_row_v_and_stays_history_independent() {
        let cfg = HostAdamWConfig {
            mode: HostOptimMode::NorMuon,
            lr: 1e-3,
            muon_lr: 3e-3,
            muon_momentum: 0.95,
            muon_norm_beta2: 0.95,
            muon_weight_decay: 0.0,
            grad_clip_norm: 0.0,
            ..Default::default()
        };
        let key = "core_blocks.0.q_proj.weight".to_string();
        let mut opt_a = HostAdamW::new(cfg);
        opt_a.register_with_shape(key.clone(), vec![0.0_f32; 4], Some((2, 2)));

        // Feed 16 steps of diag(1, 0) into A so row 0 accumulates large `row_v` while row 1 stays 0!
        for _ in 0..16 {
            opt_a.accumulate(&key, &[1.0, 0.0, 0.0, 0.0]);
            let (_, skipped, _) = opt_a.step_checked(1.0, None, false);
            assert!(!skipped);
        }
        assert!(opt_a.slots[&key].row_v[0] > 0.005);
        assert_eq!(opt_a.slots[&key].row_v[1], 0.0);

        // Fresh reload of identical zero master into A (via canonical reset_all_states) and clean B!
        opt_a.slots.get_mut(&key).unwrap().master.fill(0.0);
        opt_a.reset_all_states();
        assert!(opt_a.slots[&key].row_v.is_empty());

        let mut opt_b = HostAdamW::new(cfg);
        opt_b.register_with_shape(key.clone(), vec![0.0_f32; 4], Some((2, 2)));

        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        let g_test = [inv_sqrt2, 0.0, 0.0, inv_sqrt2];
        opt_a.accumulate(&key, &g_test);
        opt_b.accumulate(&key, &g_test);
        let _ = opt_a.step_checked(1.0, None, false);
        let _ = opt_b.step_checked(1.0, None, false);

        let wa = &opt_a.slots[&key].master;
        let wb = &opt_b.slots[&key].master;
        let max_diff = wa
            .iter()
            .zip(wb.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-7,
            "NorMuon post-reload row_v leak detected! wa={wa:?} wb={wb:?} max_diff={max_diff:.3e}"
        );
        // Both rows of I/sqrt(2) must move identically (ratio = 1.0000, NOT 0.43845!)
        let row0 = (wa[0] * wa[0] + wa[1] * wa[1]).sqrt();
        let row1 = (wa[2] * wa[2] + wa[3] * wa[3]).sqrt();
        assert!((row0 - row1).abs() < 1e-6, "Row asymmetry after reload: row0={row0} row1={row1}");
    }
}
