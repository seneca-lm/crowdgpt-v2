//! Portable CubeCL GPU-Resident Fused FP32 AdamW Optimizer (CUDA / ROCm / Vulkan / Metal).
//!
//! Unlocks 100% on-GPU optimizer steps on high-VRAM GPUs (24–32+ GiB, e.g. AMD R9700 32 GB,
//! NVIDIA RTX 4090 / RTX 5090, Apple Silicon 32 GB+) with:
//! - **Zero PCIe gradient downloads** and **zero PCIe weight uploads** (transfers only ~2.2 KB
//!   of per-tensor norm scalars instead of 3.96 GB per optimizer step!).
//! - **True zero-allocation in-place kernel** (`master_f32`, `m_f32`, `v_f32`, `param_e` all
//!   updated simultaneously in ONE coalesced memory pass, <= 5 storage buffers, 0 B SMEM).
//! - **Exact parity** with `HostAdamW` (global L2 grad clipping, dynamic FP16 GradScaler NaN/Inf
//!   guard, decoupled weight decay matching `HostAdamW::should_decay`).

use crate::kernels::native_blas::{
    fast_matmul_2d, fast_matmul_2d_mixed_f32_axpby, native_blas_any_loaded,
};
use burn::tensor::{DType, Int, Shape, Tensor as BurnTensor, TensorData, Transaction};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_cubecl::{
    Cube, CubeBackend, kernel::into_contiguous, ops::numeric::empty_device_dtype,
};
use burn_fusion::{
    FusionBackend, FusionRuntime,
    custom::{HandleContainer, OperationFn},
    stream::StreamId,
};
use burn_ir::{CustomOpIr, OperationIr, TensorIr};
use cg_engine::{HostAdamW, HostAdamWConfig, HostOptimMode, NS5_MIN_NORM_SQ};
use cubecl::prelude::*;
use half::bf16;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

type CubeHandleContainer =
    HandleContainer<<<CubeBackend as FusionBackend>::FusionRuntime as FusionRuntime>::FusionHandle>;

#[inline]
fn grid_2d(blocks: usize) -> CubeCount {
    let b = blocks.max(1);
    let gx = b.min(32768);
    let gy = (b + gx - 1) / gx;
    CubeCount::Static(gx as u32, gy as u32, 1)
}

/// Pass 1 of per-tensor squared L2 norm + non-finite detection (up to 256 cubes via grid-stride).
/// Buffers: 1 in + 1 out = 2 (<= 8). SMEM: 2 KB.
#[cube(launch)]
fn grad_norm_sq_partial_kernel<EG: Float>(
    grad: &Tensor<EG>,         // [N]
    partial: &mut Tensor<f32>, // [n_cubes, 2] -> [sum_sq, non_finite_flag]
    #[define(EG)] _dtype: ElemType,
) {
    let cid = CUBE_POS_X as usize;
    let n_cubes = CUBE_COUNT_X as usize;
    let tid = UNIT_POS_X as usize;
    let len = grad.shape(0);

    let mut s_sq = Shared::<[f32]>::new_slice(256usize);
    let mut s_bad = Shared::<[f32]>::new_slice(256usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let max_fin = f32::new(3.4028234e38_f32);
    let mut acc = zero;
    let mut bad = zero;

    let step = n_cubes * 256usize;
    let mut idx = cid * 256usize + tid;
    while idx < len {
        let g = f32::cast_from(grad[idx]);
        let ag = g.abs();
        if ag <= max_fin {
            acc = acc + g * g;
        } else {
            bad = one;
        }
        idx += step;
    }

    s_sq[tid] = acc;
    s_bad[tid] = bad;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            s_sq[tid] = s_sq[tid] + s_sq[tid + stride];
            if s_bad[tid + stride] > zero {
                s_bad[tid] = one;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid == 0 {
        let p_base = cid * partial.stride(0);
        partial[p_base] = s_sq[0];
        partial[p_base + 1usize] = s_bad[0];
    }
}

/// Pass 2: 1-cube reduction `[n_cubes, 2] -> [2]` (`[sum_sq, non_finite_flag]`).
/// Buffers: 1 in + 1 out = 2 (<= 8). SMEM: 2 KB.
#[cube(launch)]
fn grad_norm_sq_reduce_kernel(
    partial: &Tensor<f32>, // [n_cubes, 2]
    out: &mut Tensor<f32>, // [2]
) {
    let tid = UNIT_POS_X as usize;
    let n_cubes = partial.shape(0);
    let p_s0 = partial.stride(0);

    let mut s_sq = Shared::<[f32]>::new_slice(256usize);
    let mut s_bad = Shared::<[f32]>::new_slice(256usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    if tid < n_cubes {
        s_sq[tid] = partial[tid * p_s0];
        s_bad[tid] = partial[tid * p_s0 + 1usize];
    } else {
        s_sq[tid] = zero;
        s_bad[tid] = zero;
    }
    sync_cube();

    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            s_sq[tid] = s_sq[tid] + s_sq[tid + stride];
            if s_bad[tid + stride] > zero {
                s_bad[tid] = one;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid == 0 {
        out[0usize] = s_sq[0];
        out[1usize] = s_bad[0];
    }
}

/// Zero-allocation in-place fused FP32 AdamW + compute-dtype weight update (4x coalesced unroll).
/// Updates `master`, `m`, `v`, AND writes updated `param_out` in `EP` in ONE coalesced pass!
/// Buffers: 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn fused_adamw_inplace_kernel<EP: Float, EG: Float>(
    master: &mut Tensor<f32>,   // [N]
    m_buf: &mut Tensor<f32>,    // [N]
    v_buf: &mut Tensor<f32>,    // [N]
    grad: &Tensor<EG>,          // [N]
    param_out: &mut Tensor<EP>, // [N]
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
    #[define(EP, EG)] _dtypes: [ElemType; 2],
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let base = (block_id * 256usize + (UNIT_POS_X as usize)) * 4usize;
    let len = master.shape(0);
    #[unroll]
    for k in 0..4usize {
        let idx = base + k;
        if idx < len {
            let g = f32::cast_from(grad[idx]) * eff_scale;
            let m = beta1 * m_buf[idx] + one_minus_b1 * g;
            let v = beta2 * v_buf[idx] + one_minus_b2 * g * g;
            m_buf[idx] = m;
            v_buf[idx] = v;
            let denom = v.sqrt() * inv_sqrt_bc2 + eps;
            let w = master[idx] * decay_mul - step_size * (m / denom);
            master[idx] = w;
            param_out[idx] = EP::cast_from(w);
        }
    }
}

/// Fused in-place Muon/NorMuon momentum pre-pass: updates `m_buf` in-place and emits
/// Nesterov lookahead `upd_out = (1 - mom) * g + mom * m_new` in ONE coalesced memory pass.
/// Buffers: 3 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn fused_muon_pre_inplace_kernel<EG: Float>(
    m_buf: &mut Tensor<f32>,
    grad: &Tensor<EG>,
    upd_out: &mut Tensor<f32>,
    eff_scale: f32,
    mom: f32,
    one_minus_m: f32,
    #[define(EG)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let base = (block_id * 256usize + (UNIT_POS_X as usize)) * 4usize;
    let len = m_buf.shape(0);
    #[unroll]
    for k in 0..4usize {
        let idx = base + k;
        if idx < len {
            let g = f32::cast_from(grad[idx]) * eff_scale;
            let m = mom * m_buf[idx] + one_minus_m * g;
            m_buf[idx] = m;
            upd_out[idx] = one_minus_m * g + mom * m;
        }
    }
}

/// Fused in-place Muon/NorMuon weight update + compute-dtype sync: updates FP32 `master`
/// in-place (`w = w * decay_mul - lr * orth`) and writes `param_out` in `EP` in ONE pass.
/// Buffers: 3 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn fused_muon_post_inplace_kernel<EP: Float>(
    master: &mut Tensor<f32>,
    orth: &Tensor<f32>,
    param_out: &mut Tensor<EP>,
    decay_mul: f32,
    lr: f32,
    #[define(EP)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let base = (block_id * 256usize + (UNIT_POS_X as usize)) * 4usize;
    let len = master.shape(0);
    #[unroll]
    for k in 0..4usize {
        let idx = base + k;
        if idx < len {
            let w = master[idx] * decay_mul - lr * orth[idx];
            master[idx] = w;
            param_out[idx] = EP::cast_from(w);
        }
    }
}

/// Fused NorMuon Pass 1: 1 cube per row reduces `row_sum_sq` of `orth`, updates `row_v[row]` EMA
/// in-place, and writes `[inv_denom, row_sum_sq_scaled, post_row_sum_sq]` into compact `row_meta`
/// (`rows * 12 B`), avoiding ALL `[rows, cols]` intermediate allocations!
/// Buffers: 3 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn normuon_row_stats_kernel(
    orth: &Tensor<f32>,         // [rows * cols] contiguous row-major
    row_v: &mut Tensor<f32>,    // [rows] updated in-place
    row_meta: &mut Tensor<f32>, // [rows * 3] -> [inv_denom, pre_row_sq, post_row_sq]
    rows: u32,
    cols: u32,
    rms_scale_sq: f32,
    b2: f32,
    one_minus_b2: f32,
    inv_bc2: f32,
    eps: f32,
) {
    let row = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let rows_u = rows as usize;
    if row >= rows_u {
        terminate!();
    }
    let cols_u = cols as usize;
    let tid = UNIT_POS_X as usize;
    let mut s_sq = Shared::<[f32]>::new_slice(256usize);
    let mut acc = f32::new(0.0_f32);
    let row_off = row * cols_u;
    let mut c = tid;
    while c < cols_u {
        let x = orth[row_off + c];
        acc = acc + x * x;
        c += 256usize;
    }
    s_sq[tid] = acc;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            s_sq[tid] = s_sq[tid] + s_sq[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if tid == 0 {
        let row_sum_sq_scaled = s_sq[0] * rms_scale_sq;
        let row_sq = row_sum_sq_scaled / f32::cast_from(cols);
        let rv_new = b2 * row_v[row] + one_minus_b2 * row_sq;
        row_v[row] = rv_new;
        let denom = (rv_new * inv_bc2).sqrt() + eps;
        let inv_d = f32::new(1.0_f32) / denom;
        let m_off = row * 3usize;
        row_meta[m_off] = inv_d;
        row_meta[m_off + 1usize] = row_sum_sq_scaled;
        row_meta[m_off + 2usize] = row_sum_sq_scaled * inv_d * inv_d;
    }
}

/// Fused NorMuon Pass 2: 1-cube reduction over `row_meta` -> `ratio_out[0] = max(pre_norm, eps) / max(post_norm, eps)`.
/// Buffers: 2 (<= 8). SMEM: 2 KB.
#[cube(launch)]
fn normuon_global_ratio_kernel(
    row_meta: &Tensor<f32>,      // [rows * 3]
    ratio_out: &mut Tensor<f32>, // [1]
    rows: u32,
    eps: f32,
) {
    let tid = UNIT_POS_X as usize;
    let rows_u = rows as usize;
    let mut s_pre = Shared::<[f32]>::new_slice(256usize);
    let mut s_post = Shared::<[f32]>::new_slice(256usize);
    let mut acc_pre = f32::new(0.0_f32);
    let mut acc_post = f32::new(0.0_f32);
    let mut r = tid;
    while r < rows_u {
        let m_off = r * 3usize;
        acc_pre = acc_pre + row_meta[m_off + 1usize];
        acc_post = acc_post + row_meta[m_off + 2usize];
        r += 256usize;
    }
    s_pre[tid] = acc_pre;
    s_post[tid] = acc_post;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            s_pre[tid] = s_pre[tid] + s_pre[tid + stride];
            s_post[tid] = s_post[tid] + s_post[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if tid == 0 {
        let pre_n = s_pre[0].sqrt();
        let post_n = s_post[0].sqrt();
        let pre_c = if pre_n > eps { pre_n } else { eps };
        let post_c = if post_n > eps { post_n } else { eps };
        ratio_out[0usize] = pre_c / post_c;
    }
}

/// Fused NorMuon Pass 3: applies per-row normalization + Frobenius preservation + weight decay +
/// compute-dtype cast in ONE coalesced in-place pass (zero `[rows, cols]` temporaries!).
/// Buffers: 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn fused_normuon_post_inplace_kernel<EP: Float>(
    master: &mut Tensor<f32>,
    orth: &Tensor<f32>,
    row_meta: &Tensor<f32>,
    ratio_out: &Tensor<f32>,
    param_out: &mut Tensor<EP>,
    cols: u32,
    decay_mul: f32,
    lr_eff: f32,
    #[define(EP)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let base = (block_id * 256usize + (UNIT_POS_X as usize)) * 4usize;
    let len = master.shape(0);
    let cols_u = cols as usize;
    let lr_ratio = lr_eff * ratio_out[0usize];
    #[unroll]
    for k in 0..4usize {
        let idx = base + k;
        if idx < len {
            let row = idx / cols_u;
            let row_scale = row_meta[row * 3usize];
            let w = master[idx] * decay_mul - lr_ratio * (orth[idx] * row_scale);
            master[idx] = w;
            param_out[idx] = EP::cast_from(w);
        }
    }
}

/// Consumer-GPU `< 12 GiB` VRAM Fused 8-bit Muon/NorMuon Momentum Pre-Pass (`BLOCK = 256`,
/// `64` threads × `4` elements/thread = EXACT `1.0 B/param` packed `m`, ZERO `v` buffer!).
/// Decodes 4 signed-sqrt dynamic-exponent `u8` momentum entries per `u32` word, updates `m`
/// in FP32, writes Nesterov lookahead `upd_out = (1 - mom)*g + mom*m_new` directly in FP32,
/// reduces per-256-block absmax in 256 B SMEM, and re-packs `m` in-place.
/// Buffers: 4 (<= 8). SMEM: 256 B (<= 32 KB). Atomics: 0.
#[cube(launch)]
fn fused_muon_8bit_pre_inplace_kernel<EG: Float>(
    m_packed: &mut Tensor<u32>,
    scales: &mut Tensor<f32>,
    grad: &Tensor<EG>,
    upd_out: &mut Tensor<f32>,
    eff_scale: f32,
    mom: f32,
    one_minus_m: f32,
    #[define(EG)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_blocks = scales.shape(0);
    if block_id >= n_blocks {
        terminate!();
    }
    let tid = UNIT_POS_X as usize; // 0..64
    let len = grad.shape(0);
    let word_idx = block_id * 64usize + tid;
    let i0 = word_idx * 4usize;
    let i1 = i0 + 1usize;
    let i2 = i0 + 2usize;
    let i3 = i0 + 3usize;

    let mut s_abs_m = Shared::<[f32]>::new_slice(64usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let neg_one = f32::new(-1.0_f32);
    let half = f32::new(0.5_f32);
    let c127 = f32::new(127.0_f32);
    let c254 = f32::new(254.0_f32);
    let inv127 = f32::new(1.0_f32 / 127.0_f32);

    let old_sm = scales[block_id];
    let mut m0 = zero;
    let mut m1 = zero;
    let mut m2 = zero;
    let mut m3 = zero;

    if i0 < len {
        let packed = m_packed[word_idx];
        let q0 = f32::cast_from(packed & 255u32);
        let q1 = f32::cast_from((packed >> 8u32) & 255u32);
        let q2 = f32::cast_from((packed >> 16u32) & 255u32);
        let q3 = f32::cast_from((packed >> 24u32) & 255u32);

        let m0_old = old_sm * ((q0 - c127) * inv127);
        let g0 = f32::cast_from(grad[i0]) * eff_scale;
        m0 = mom * m0_old + one_minus_m * g0;
        upd_out[i0] = one_minus_m * g0 + mom * m0;

        if i1 < len {
            let m1_old = old_sm * ((q1 - c127) * inv127);
            let g1 = f32::cast_from(grad[i1]) * eff_scale;
            m1 = mom * m1_old + one_minus_m * g1;
            upd_out[i1] = one_minus_m * g1 + mom * m1;
        }
        if i2 < len {
            let m2_old = old_sm * ((q2 - c127) * inv127);
            let g2 = f32::cast_from(grad[i2]) * eff_scale;
            m2 = mom * m2_old + one_minus_m * g2;
            upd_out[i2] = one_minus_m * g2 + mom * m2;
        }
        if i3 < len {
            let m3_old = old_sm * ((q3 - c127) * inv127);
            let g3 = f32::cast_from(grad[i3]) * eff_scale;
            m3 = mom * m3_old + one_minus_m * g3;
            upd_out[i3] = one_minus_m * g3 + mom * m3;
        }
    }

    let a01 = if m0.abs() > m1.abs() { m0.abs() } else { m1.abs() };
    let a23 = if m2.abs() > m3.abs() { m2.abs() } else { m3.abs() };
    s_abs_m[tid] = if a01 > a23 { a01 } else { a23 };
    sync_cube();

    let mut stride = 32usize;
    while stride > 0 {
        if tid < stride {
            let om = s_abs_m[tid + stride];
            if om > s_abs_m[tid] {
                s_abs_m[tid] = om;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    let new_sm = s_abs_m[0];
    if tid == 0 {
        scales[block_id] = new_sm;
    }

    if i0 < len {
        let inv_sm = if new_sm > zero { one / new_sm } else { zero };

        // Symmetric uniform INT8 (`[-127..+127]`, exact `0` at `127`) cuts L2 quantization
        // noise in 2D Muon/NorMuon momentum matrices ~2x vs sqrt dynamic-exponent, sharply
        // reducing NS5 nullspace noise amplification with zero `.sqrt()` cost on GPU.
        let u0 = (m0 * inv_sm).clamp(neg_one, one);
        let q0_u = u32::cast_from((u0 * c127 + c127 + half).clamp(zero, c254));

        let mut q1_u = 127u32;
        let mut q2_u = 127u32;
        let mut q3_u = 127u32;
        if i1 < len {
            let u1 = (m1 * inv_sm).clamp(neg_one, one);
            q1_u = u32::cast_from((u1 * c127 + c127 + half).clamp(zero, c254));
        }
        if i2 < len {
            let u2 = (m2 * inv_sm).clamp(neg_one, one);
            q2_u = u32::cast_from((u2 * c127 + c127 + half).clamp(zero, c254));
        }
        if i3 < len {
            let u3 = (m3 * inv_sm).clamp(neg_one, one);
            q3_u = u32::cast_from((u3 * c127 + c127 + half).clamp(zero, c254));
        }
        m_packed[word_idx] = q0_u | (q1_u << 8u32) | (q2_u << 16u32) | (q3_u << 24u32);
    }
}

/// Zero-duplication BF16+residual plain Muon post-update (`2.0 B/param` master_res, `<= 1 FP32 ULP`,
/// zero separate FP32 master buffer!). Buffers: 3 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn fused_muon_post_bf16res_inplace_kernel<EP: Float>(
    master_res: &mut Tensor<u32>,
    orth: &Tensor<f32>,
    param: &mut Tensor<EP>,
    decay_mul: f32,
    lr: f32,
    #[define(EP)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let pair_idx = block_id * 128usize + (UNIT_POS_X as usize);
    let len = param.shape(0);
    let i0 = pair_idx * 2usize;
    let i1 = i0 + 1usize;
    if i0 < len {
        let res_word = master_res[pair_idx];
        let r0_old = res_word & 0xFFFFu32;
        let r1_old = (res_word >> 16u32) & 0xFFFFu32;

        let w0_old = decode_bf16_res(f32::cast_from(param[i0]), r0_old);
        let w0_new = w0_old * decay_mul - lr * orth[i0];
        let p0_new = EP::cast_from(w0_new);
        param[i0] = p0_new;
        let r0_new = encode_bf16_res_u16(w0_new, f32::cast_from(p0_new));

        let mut r1_new = 0u32;
        if i1 < len {
            let w1_old = decode_bf16_res(f32::cast_from(param[i1]), r1_old);
            let w1_new = w1_old * decay_mul - lr * orth[i1];
            let p1_new = EP::cast_from(w1_new);
            param[i1] = p1_new;
            r1_new = encode_bf16_res_u16(w1_new, f32::cast_from(p1_new));
        }
        master_res[pair_idx] = r0_new | (r1_new << 16u32);
    }
}

/// Zero-duplication BF16+residual NorMuon Pass 3: applies per-row normalization + Frobenius
/// preservation + weight decay directly on `(param_bf16, master_res)` with ZERO FP32 master!
/// Reuses exact Pass 1 (`normuon_row_stats_kernel`) & Pass 2 (`normuon_global_ratio_kernel`).
/// Buffers: 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn fused_normuon_post_bf16res_inplace_kernel<EP: Float>(
    master_res: &mut Tensor<u32>,
    orth: &Tensor<f32>,
    row_meta: &Tensor<f32>,
    ratio_out: &Tensor<f32>,
    param: &mut Tensor<EP>,
    cols: u32,
    decay_mul: f32,
    lr_eff: f32,
    #[define(EP)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let pair_idx = block_id * 128usize + (UNIT_POS_X as usize);
    let len = param.shape(0);
    let i0 = pair_idx * 2usize;
    let i1 = i0 + 1usize;
    let cols_u = cols as usize;
    let lr_ratio = lr_eff * ratio_out[0usize];
    if i0 < len {
        let res_word = master_res[pair_idx];
        let r0_old = res_word & 0xFFFFu32;
        let r1_old = (res_word >> 16u32) & 0xFFFFu32;

        let row0 = i0 / cols_u;
        let rs0 = row_meta[row0 * 3usize];
        let w0_old = decode_bf16_res(f32::cast_from(param[i0]), r0_old);
        let w0_new = w0_old * decay_mul - lr_ratio * (orth[i0] * rs0);
        let p0_new = EP::cast_from(w0_new);
        param[i0] = p0_new;
        let r0_new = encode_bf16_res_u16(w0_new, f32::cast_from(p0_new));

        let mut r1_new = 0u32;
        if i1 < len {
            let row1 = i1 / cols_u;
            let rs1 = row_meta[row1 * 3usize];
            let w1_old = decode_bf16_res(f32::cast_from(param[i1]), r1_old);
            let w1_new = w1_old * decay_mul - lr_ratio * (orth[i1] * rs1);
            let p1_new = EP::cast_from(w1_new);
            param[i1] = p1_new;
            r1_new = encode_bf16_res_u16(w1_new, f32::cast_from(p1_new));
        }
        master_res[pair_idx] = r0_new | (r1_new << 16u32);
    }
}

/// Pass 1 of shared-mode projected `embed_tokens.weight` AdamW (`embShared < 1.0`):
/// updates `master`, `m`, `v` in-place along coalesced columns and accumulates each 256-row
/// chunk's exact step delta `dw = w_new - w_old` into `partial_dw[chunk_y, col]` (avoiding
/// FP32 catastrophic cancellation on 65k-row sums). Buffers: 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn wte_adamw_row_partial_kernel<EG: Float>(
    master: &mut Tensor<f32>,
    m_buf: &mut Tensor<f32>,
    v_buf: &mut Tensor<f32>,
    grad: &Tensor<EG>,
    partial_dw: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
    rows_per_chunk: u32,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
    #[define(EG)] _dtype: ElemType,
) {
    let col = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let cols_u = cols as usize;
    if col >= cols_u {
        terminate!();
    }
    let chunk_y = CUBE_POS_Y as usize;
    let r_start = chunk_y * (rows_per_chunk as usize);
    let rows_u = rows as usize;
    let r_end = (r_start + (rows_per_chunk as usize)).min(rows_u);

    let mut dw_acc = f32::new(0.0_f32);
    let mut r = r_start;
    while r < r_end {
        let idx = r * cols_u + col;
        let g = f32::cast_from(grad[idx]) * eff_scale;
        let m = beta1 * m_buf[idx] + one_minus_b1 * g;
        let v = beta2 * v_buf[idx] + one_minus_b2 * g * g;
        m_buf[idx] = m;
        v_buf[idx] = v;
        let denom = v.sqrt() * inv_sqrt_bc2 + eps;
        let w_old = master[idx];
        let w_new = w_old * decay_mul - step_size * (m / denom);
        master[idx] = w_new;
        dw_acc = dw_acc + (w_new - w_old);
        r += 1usize;
    }
    partial_dw[chunk_y * cols_u + col] = dw_acc;
}

/// Pass 2 of shared-mode projected `embed_tokens.weight` AdamW: subtracts the FP64-reduced
/// shared-mode shift `dm[col] = (1 - beta) * mean_rows(dw)[col]` from every row of `master`
/// and writes updated `param_out` in `EP` in one coalesced pass. Buffers: 3 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn wte_apply_row_proj_kernel<EP: Float>(
    master: &mut Tensor<f32>,
    param_out: &mut Tensor<EP>,
    dm: &Tensor<f32>,
    cols: u32,
    #[define(EP)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let base = (block_id * 256usize + (UNIT_POS_X as usize)) * 4usize;
    let len = master.shape(0);
    let cols_u = cols as usize;
    #[unroll]
    for k in 0..4usize {
        let idx = base + k;
        if idx < len {
            let col = idx % cols_u;
            let w = master[idx] - dm[col];
            master[idx] = w;
            param_out[idx] = EP::cast_from(w);
        }
    }
}

/// Sums `rows_per_chunk` rows per column of `master [rows, cols]` into `partial [n_row_chunks, cols]`
/// so the host reduces `~1.5 MiB` in exact FP64 for shared-mode embedding projection (`embShared < 1.0`).
/// Buffers: 2 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn wte_row_sum_partial_kernel(
    master: &Tensor<f32>,
    partial: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
    rows_per_chunk: u32,
) {
    let col = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let cols_u = cols as usize;
    if col >= cols_u {
        terminate!();
    }
    let chunk_y = CUBE_POS_Y as usize;
    let r_start = chunk_y * (rows_per_chunk as usize);
    let rows_u = rows as usize;
    let r_end = (r_start + (rows_per_chunk as usize)).min(rows_u);
    let mut acc = f32::new(0.0_f32);
    let mut r = r_start;
    while r < r_end {
        acc = acc + master[r * cols_u + col];
        r += 1usize;
    }
    partial[chunk_y * cols_u + col] = acc;
}

/// Blockwise 8-bit dynamic-exponent GPU AdamW (`BLOCK = 256` params = 128 threads × 2 elems/thread).
///
/// Memory footprint:
/// - `master: f32` (`4.0 B/param`, exact FP32 master weights)
/// - `mv_packed: u32` (`2.0 B/param`, 1 `u32` per 2 elements holding `(q_m0, q_v0, q_m1, q_v1)`)
/// - `scales: f32` (`0.031 B/param`, per-256-block `[absmax_m, max_v]`)
/// Total optimizer state = `6.03 B/param` (`~3.99 GB` for 661M Crowd-v1.7 — saves `3.94 GB` vs FP32,
/// eliminating synchronous CPU `HostAdamW` stalls on 12–16 GB GPUs like RTX 5080 / 4080 / 4070 / 3060!).
///
/// Quantization (LUT-free dynamic-exponent mapping, exact zero, portable across CUDA/ROCm/Vulkan/Metal):
/// - `m`: signed sqrt (`s = sign(m/sm) * sqrt(|m/sm|)`), `q_m = round(s * 127) + 127` in `0..=254`
/// - `v`: 4th-root (`r = sqrt(sqrt(v/sv))`), `q_v = round(r * 255)` in `0..=255` (range `2.4e-10` in `v`, `1.5e-5` in `sqrt(v)`)
///
/// Buffers: 5 (<= 8). SMEM: 1.0 KB (<= 32 KB). Atomics: 0.
#[cube(launch)]
fn fused_adamw_8bit_inplace_kernel<EP: Float, EG: Float>(
    master: &mut Tensor<f32>,
    mv_packed: &mut Tensor<u32>,
    scales: &mut Tensor<f32>,
    grad: &Tensor<EG>,
    param_out: &mut Tensor<EP>,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
    #[define(EP, EG)] _dtypes: [ElemType; 2],
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_blocks = scales.shape(0) / 2usize;
    if block_id >= n_blocks {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let len = master.shape(0);
    let pair_idx = block_id * 128usize + tid;
    let i0 = pair_idx * 2usize;
    let i1 = i0 + 1usize;

    let mut s_abs_m = Shared::<[f32]>::new_slice(128usize);
    let mut s_max_v = Shared::<[f32]>::new_slice(128usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let neg_one = f32::new(-1.0_f32);
    let half = f32::new(0.5_f32);
    let c127 = f32::new(127.0_f32);
    let c254 = f32::new(254.0_f32);
    let c255 = f32::new(255.0_f32);
    let inv127 = f32::new(1.0_f32 / 127.0_f32);
    let inv255 = f32::new(1.0_f32 / 255.0_f32);

    let old_sm = scales[block_id * 2usize];
    let old_sv = scales[block_id * 2usize + 1usize];

    let mut m0 = zero;
    let mut v0 = zero;
    let mut m1 = zero;
    let mut v1 = zero;

    if i0 < len {
        let packed = mv_packed[pair_idx];
        let qm0 = f32::cast_from(packed & 255u32);
        let qv0 = f32::cast_from((packed >> 8u32) & 255u32);
        let qm1 = f32::cast_from((packed >> 16u32) & 255u32);
        let qv1 = f32::cast_from((packed >> 24u32) & 255u32);

        let sm0_n = (qm0 - c127) * inv127;
        let m0_old = old_sm * sm0_n * sm0_n.abs();
        let rv0 = qv0 * inv255;
        let rv0_2 = rv0 * rv0;
        let v0_old = old_sv * rv0_2 * rv0_2;

        let g0 = f32::cast_from(grad[i0]) * eff_scale;
        m0 = beta1 * m0_old + one_minus_b1 * g0;
        v0 = beta2 * v0_old + one_minus_b2 * g0 * g0;
        let denom0 = v0.sqrt() * inv_sqrt_bc2 + eps;
        let w0 = master[i0] * decay_mul - step_size * (m0 / denom0);
        master[i0] = w0;
        param_out[i0] = EP::cast_from(w0);

        if i1 < len {
            let sm1_n = (qm1 - c127) * inv127;
            let m1_old = old_sm * sm1_n * sm1_n.abs();
            let rv1 = qv1 * inv255;
            let rv1_2 = rv1 * rv1;
            let v1_old = old_sv * rv1_2 * rv1_2;

            let g1 = f32::cast_from(grad[i1]) * eff_scale;
            m1 = beta1 * m1_old + one_minus_b1 * g1;
            v1 = beta2 * v1_old + one_minus_b2 * g1 * g1;
            let denom1 = v1.sqrt() * inv_sqrt_bc2 + eps;
            let w1 = master[i1] * decay_mul - step_size * (m1 / denom1);
            master[i1] = w1;
            param_out[i1] = EP::cast_from(w1);
        }
    }

    let am0 = m0.abs();
    let am1 = m1.abs();
    s_abs_m[tid] = if am0 > am1 { am0 } else { am1 };
    s_max_v[tid] = if v0 > v1 { v0 } else { v1 };
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            let om = s_abs_m[tid + stride];
            if om > s_abs_m[tid] {
                s_abs_m[tid] = om;
            }
            let ov = s_max_v[tid + stride];
            if ov > s_max_v[tid] {
                s_max_v[tid] = ov;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    let new_sm = s_abs_m[0];
    let new_sv = s_max_v[0];
    if tid == 0 {
        scales[block_id * 2usize] = new_sm;
        scales[block_id * 2usize + 1usize] = new_sv;
    }

    if i0 < len {
        let inv_sm = if new_sm > zero { one / new_sm } else { zero };
        let inv_sv = if new_sv > zero { one / new_sv } else { zero };

        let u0 = (m0 * inv_sm).clamp(neg_one, one);
        let sm0_q = if u0 >= zero {
            u0.sqrt()
        } else {
            zero - (zero - u0).sqrt()
        };
        let qm0_u = u32::cast_from((sm0_q * c127 + c127 + half).clamp(zero, c254));
        let rv0_q = (v0 * inv_sv).clamp(zero, one).sqrt().sqrt();
        let qv0_u = u32::cast_from((rv0_q * c255 + half).clamp(zero, c255));

        let mut qm1_u = 127u32;
        let mut qv1_u = 0u32;
        if i1 < len {
            let u1 = (m1 * inv_sm).clamp(neg_one, one);
            let sm1_q = if u1 >= zero {
                u1.sqrt()
            } else {
                zero - (zero - u1).sqrt()
            };
            qm1_u = u32::cast_from((sm1_q * c127 + c127 + half).clamp(zero, c254));
            let rv1_q = (v1 * inv_sv).clamp(zero, one).sqrt().sqrt();
            qv1_u = u32::cast_from((rv1_q * c255 + half).clamp(zero, c255));
        }

        mv_packed[pair_idx] = qm0_u | (qv0_u << 8u32) | (qm1_u << 16u32) | (qv1_u << 24u32);
    }
}

/// Reconstructs an FP32 master weight from its BF16 value (cast to FP32, exact `hi16 << 16` bits)
/// and signed 16-bit residual (`r_u16` in two's complement) within `<= 1 FP32 ULP`.
#[cube]
fn decode_bf16_res(p_f32: f32, r_u16: u32) -> f32 {
    let hi_u = u32::reinterpret(p_f32);
    let r_ext = if r_u16 >= 0x8000u32 {
        r_u16 | 0xFFFF_0000u32
    } else {
        r_u16
    };
    f32::reinterpret(hi_u + r_ext)
}

/// Encodes the signed 16-bit residual `w_bits - hi_bits` in pure unsigned modular arithmetic.
/// Exact for every IEEE-754 finite float except exact positive tie `+32768`, which clamps to
/// `+32767` (`<= 1 FP32 ULP` = `~6e-8` relative error). Guards sign-flipping subnormal flush to 0.
#[cube]
fn encode_bf16_res_u16(w_new: f32, p_f32: f32) -> u32 {
    let w_u = u32::reinterpret(w_new);
    let hi_u = u32::reinterpret(p_f32);
    let diff = w_u - hi_u;
    let shifted = diff + 32768u32;
    let clamped = if shifted <= 65536u32 {
        if diff == 32768u32 { 32767u32 } else { diff }
    } else {
        0u32
    };
    clamped & 0xFFFFu32
}

/// Zero-duplication BF16 + low-16-bit residual + blockwise 8-bit GPU AdamW (`BLOCK = 256`).
///
/// Memory footprint (eliminates the duplicate 2.64 GB FP32 master buffer on BF16 GPUs!):
/// - `master_res: u32` (`2.0 B/param`, 2 signed `i16` residuals packed per `u32`)
/// - `mv_packed: u32` (`2.0 B/param`, 1 `u32` per 2 elements holding `(q_m0, q_v0, q_m1, q_v1)`)
/// - `scales: f32` (`0.031 B/param`, per-256-block `[absmax_m, max_v]`)
/// Total optimizer state = `4.03 B/param` (`~2.67 GB` for 661M Crowd-v1.7 — saves `1.32 GB` vs
/// `Blockwise8Bit` and `5.26 GB` vs `Fp32`, unlocking 100% GPU-resident AdamW even on 8 GB BF16 GPUs!).
///
/// Buffers: 5 (<= 8). SMEM: 1.0 KB (<= 32 KB). Atomics: 0.
#[cube(launch)]
fn fused_adamw_8bit_bf16res_inplace_kernel<EP: Float, EG: Float>(
    master_res: &mut Tensor<u32>,
    mv_packed: &mut Tensor<u32>,
    scales: &mut Tensor<f32>,
    grad: &Tensor<EG>,
    param: &mut Tensor<EP>,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
    #[define(EP, EG)] _dtypes: [ElemType; 2],
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_blocks = scales.shape(0) / 2usize;
    if block_id >= n_blocks {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let len = param.shape(0);
    let pair_idx = block_id * 128usize + tid;
    let i0 = pair_idx * 2usize;
    let i1 = i0 + 1usize;

    let mut s_abs_m = Shared::<[f32]>::new_slice(128usize);
    let mut s_max_v = Shared::<[f32]>::new_slice(128usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let neg_one = f32::new(-1.0_f32);
    let half = f32::new(0.5_f32);
    let c127 = f32::new(127.0_f32);
    let c254 = f32::new(254.0_f32);
    let c255 = f32::new(255.0_f32);
    let inv127 = f32::new(1.0_f32 / 127.0_f32);
    let inv255 = f32::new(1.0_f32 / 255.0_f32);

    let old_sm = scales[block_id * 2usize];
    let old_sv = scales[block_id * 2usize + 1usize];

    let mut m0 = zero;
    let mut v0 = zero;
    let mut m1 = zero;
    let mut v1 = zero;

    if i0 < len {
        let res_word = master_res[pair_idx];
        let r0_old = res_word & 0xFFFFu32;
        let r1_old = (res_word >> 16u32) & 0xFFFFu32;

        let packed = mv_packed[pair_idx];
        let qm0 = f32::cast_from(packed & 255u32);
        let qv0 = f32::cast_from((packed >> 8u32) & 255u32);
        let qm1 = f32::cast_from((packed >> 16u32) & 255u32);
        let qv1 = f32::cast_from((packed >> 24u32) & 255u32);

        let sm0_n = (qm0 - c127) * inv127;
        let m0_old = old_sm * sm0_n * sm0_n.abs();
        let rv0 = qv0 * inv255;
        let rv0_2 = rv0 * rv0;
        let v0_old = old_sv * rv0_2 * rv0_2;

        let w0_old = decode_bf16_res(f32::cast_from(param[i0]), r0_old);
        let g0 = f32::cast_from(grad[i0]) * eff_scale;
        m0 = beta1 * m0_old + one_minus_b1 * g0;
        v0 = beta2 * v0_old + one_minus_b2 * g0 * g0;
        let denom0 = v0.sqrt() * inv_sqrt_bc2 + eps;
        let w0_new = w0_old * decay_mul - step_size * (m0 / denom0);
        let p0_new = EP::cast_from(w0_new);
        param[i0] = p0_new;
        let r0_new = encode_bf16_res_u16(w0_new, f32::cast_from(p0_new));

        let mut r1_new = 0u32;
        if i1 < len {
            let sm1_n = (qm1 - c127) * inv127;
            let m1_old = old_sm * sm1_n * sm1_n.abs();
            let rv1 = qv1 * inv255;
            let rv1_2 = rv1 * rv1;
            let v1_old = old_sv * rv1_2 * rv1_2;

            let w1_old = decode_bf16_res(f32::cast_from(param[i1]), r1_old);
            let g1 = f32::cast_from(grad[i1]) * eff_scale;
            m1 = beta1 * m1_old + one_minus_b1 * g1;
            v1 = beta2 * v1_old + one_minus_b2 * g1 * g1;
            let denom1 = v1.sqrt() * inv_sqrt_bc2 + eps;
            let w1_new = w1_old * decay_mul - step_size * (m1 / denom1);
            let p1_new = EP::cast_from(w1_new);
            param[i1] = p1_new;
            r1_new = encode_bf16_res_u16(w1_new, f32::cast_from(p1_new));
        }

        master_res[pair_idx] = r0_new | (r1_new << 16u32);
    }

    let am0 = m0.abs();
    let am1 = m1.abs();
    s_abs_m[tid] = if am0 > am1 { am0 } else { am1 };
    s_max_v[tid] = if v0 > v1 { v0 } else { v1 };
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            let om = s_abs_m[tid + stride];
            if om > s_abs_m[tid] {
                s_abs_m[tid] = om;
            }
            let ov = s_max_v[tid + stride];
            if ov > s_max_v[tid] {
                s_max_v[tid] = ov;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    let new_sm = s_abs_m[0];
    let new_sv = s_max_v[0];
    if tid == 0 {
        scales[block_id * 2usize] = new_sm;
        scales[block_id * 2usize + 1usize] = new_sv;
    }

    if i0 < len {
        let inv_sm = if new_sm > zero { one / new_sm } else { zero };
        let inv_sv = if new_sv > zero { one / new_sv } else { zero };

        let u0 = (m0 * inv_sm).clamp(neg_one, one);
        let sm0_q = if u0 >= zero {
            u0.sqrt()
        } else {
            zero - (zero - u0).sqrt()
        };
        let qm0_u = u32::cast_from((sm0_q * c127 + c127 + half).clamp(zero, c254));
        let rv0_q = (v0 * inv_sv).clamp(zero, one).sqrt().sqrt();
        let qv0_u = u32::cast_from((rv0_q * c255 + half).clamp(zero, c255));

        let mut qm1_u = 127u32;
        let mut qv1_u = 0u32;
        if i1 < len {
            let u1 = (m1 * inv_sm).clamp(neg_one, one);
            let sm1_q = if u1 >= zero {
                u1.sqrt()
            } else {
                zero - (zero - u1).sqrt()
            };
            qm1_u = u32::cast_from((sm1_q * c127 + c127 + half).clamp(zero, c254));
            let rv1_q = (v1 * inv_sv).clamp(zero, one).sqrt().sqrt();
            qv1_u = u32::cast_from((rv1_q * c255 + half).clamp(zero, c255));
        }

        mv_packed[pair_idx] = qm0_u | (qv0_u << 8u32) | (qm1_u << 16u32) | (qv1_u << 24u32);
    }
}

/// Sums `rows_per_chunk` rows per column of reconstructed `(param_bf16 + master_res)` into
/// `partial [n_row_chunks, cols]` for shared-mode embedding projection (`embShared < 1.0`).
/// Buffers: 3 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn wte_row_sum_bf16res_partial_kernel<EP: Float>(
    param: &Tensor<EP>,
    master_res: &Tensor<u32>,
    partial: &mut Tensor<f32>,
    rows: u32,
    cols: u32,
    rows_per_chunk: u32,
    #[define(EP)] _dtype: ElemType,
) {
    let col = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let cols_u = cols as usize;
    if col >= cols_u {
        terminate!();
    }
    let chunk_y = CUBE_POS_Y as usize;
    let r_start = chunk_y * (rows_per_chunk as usize);
    let rows_u = rows as usize;
    let r_end = (r_start + (rows_per_chunk as usize)).min(rows_u);
    let mut acc = f32::new(0.0_f32);
    let mut r = r_start;
    while r < r_end {
        let idx = r * cols_u + col;
        let word = master_res[idx / 2usize];
        let r_u16 = if (idx & 1usize) == 0usize {
            word & 0xFFFFu32
        } else {
            (word >> 16u32) & 0xFFFFu32
        };
        let w = decode_bf16_res(f32::cast_from(param[idx]), r_u16);
        acc = acc + w;
        r += 1usize;
    }
    partial[chunk_y * cols_u + col] = acc;
}

/// Applies shared-mode row projection `w <- w - dm[col]` in-place on `(param_bf16, master_res)`.
/// Processes 1 pair `(i0, i1)` per thread so `master_res[pair_idx]` has zero write races.
/// Buffers: 3 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn wte_apply_row_proj_bf16res_kernel<EP: Float>(
    master_res: &mut Tensor<u32>,
    param: &mut Tensor<EP>,
    dm: &Tensor<f32>,
    cols: u32,
    #[define(EP)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let pair_idx = block_id * 128usize + (UNIT_POS_X as usize);
    let i0 = pair_idx * 2usize;
    let len = param.shape(0);
    if i0 >= len {
        terminate!();
    }
    let cols_u = cols as usize;
    let word = master_res[pair_idx];
    let r0_old = word & 0xFFFFu32;
    let r1_old = (word >> 16u32) & 0xFFFFu32;

    let w0 = decode_bf16_res(f32::cast_from(param[i0]), r0_old) - dm[i0 % cols_u];
    let p0 = EP::cast_from(w0);
    param[i0] = p0;
    let r0_new = encode_bf16_res_u16(w0, f32::cast_from(p0));

    let mut r1_new = 0u32;
    let i1 = i0 + 1usize;
    if i1 < len {
        let w1 = decode_bf16_res(f32::cast_from(param[i1]), r1_old) - dm[i1 % cols_u];
        let p1 = EP::cast_from(w1);
        param[i1] = p1;
        r1_new = encode_bf16_res_u16(w1, f32::cast_from(p1));
    }
    master_res[pair_idx] = r0_new | (r1_new << 16u32);
}

#[inline]
fn decode_bf16_res_cpu(hi_u32: u32, r_u16: u32) -> f32 {
    let r_ext = if r_u16 >= 0x8000 {
        r_u16 | 0xFFFF_0000
    } else {
        r_u16
    };
    f32::from_bits(hi_u32.wrapping_add(r_ext))
}

#[inline]
fn encode_bf16_res_cpu(w: f32, hi_u32: u32) -> u32 {
    let w_u = w.to_bits();
    let diff = w_u.wrapping_sub(hi_u32);
    let shifted = diff.wrapping_add(32768);
    let clamped = if shifted <= 65536 {
        if diff == 32768 { 32767 } else { diff }
    } else {
        0
    };
    clamped & 0xFFFF
}

/// Encodes an FP32 slice into packed `u32` low-16-bit BF16 residuals (`2.0 B/param`, 2 residuals/`u32`).
pub fn encode_bf16_residual_words(values: &[f32]) -> Vec<u32> {
    let packed_len = values.len().div_ceil(2).max(1);
    let mut out = vec![0u32; packed_len];
    for (pair_idx, chunk) in values.chunks(2).enumerate() {
        let w0 = chunk[0];
        let hi0 = u32::from(bf16::from_f32(w0).to_bits()) << 16;
        let r0 = encode_bf16_res_cpu(w0, hi0);
        let r1 = if chunk.len() > 1 {
            let w1 = chunk[1];
            let hi1 = u32::from(bf16::from_f32(w1).to_bits()) << 16;
            encode_bf16_res_cpu(w1, hi1)
        } else {
            0u32
        };
        out[pair_idx] = r0 | (r1 << 16);
    }
    out
}

/// Uploads packed low-16-bit BF16 residual words directly as a `DType::U32` GPU tensor
/// (zero temporary FP32 master GPU allocation).
pub fn upload_bf16_residual_u32(values: &[f32], device: &burn::tensor::Device) -> BurnTensor<1, Int> {
    let words = encode_bf16_residual_words(values);
    let packed_len = words.len();
    BurnTensor::<1, Int>::from_data(TensorData::new(words, [packed_len]), (device, DType::U32))
}

fn tensor_data_to_u32_vec(data: TensorData) -> Vec<u32> {
    match data.dtype() {
        DType::U32 => data.try_into_vec::<u32>().expect("u32 tensor"),
        DType::I32 => data
            .try_into_vec::<i32>()
            .expect("i32 tensor")
            .into_iter()
            .map(|x| x as u32)
            .collect(),
        _ => data
            .convert::<i64>()
            .try_into_vec::<i64>()
            .expect("i64 tensor")
            .into_iter()
            .map(|x| x as u32)
            .collect(),
    }
}

pub fn decode_bf16_residual_data(param_data: &TensorData, res_data: TensorData, len: usize) -> Vec<f32> {
    let res_words = tensor_data_to_u32_vec(res_data);
    let mut out = Vec::with_capacity(len);
    match param_data.dtype() {
        DType::BF16 => {
            let bytes = param_data.bytes();
            for i in 0..len {
                let hi16 = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                let hi_u = u32::from(hi16) << 16;
                let word = res_words[i / 2];
                let r_u16 = if (i & 1) == 0 {
                    word & 0xFFFF
                } else {
                    (word >> 16) & 0xFFFF
                };
                out.push(decode_bf16_res_cpu(hi_u, r_u16));
            }
        }
        DType::F32 => {
            let bytes = param_data.bytes();
            for i in 0..len {
                let hi_u = u32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
                let word = res_words[i / 2];
                let r_u16 = if (i & 1) == 0 {
                    word & 0xFFFF
                } else {
                    (word >> 16) & 0xFFFF
                };
                out.push(decode_bf16_res_cpu(hi_u, r_u16));
            }
        }
        other => {
            let vals = param_data
                .clone()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .unwrap_or_else(|e| panic!("unsupported param dtype {other:?}: {e:?}"));
            for (i, &p) in vals.iter().take(len).enumerate() {
                let word = res_words[i / 2];
                let r_u16 = if (i & 1) == 0 {
                    word & 0xFFFF
                } else {
                    (word >> 16) & 0xFFFF
                };
                out.push(decode_bf16_res_cpu(p.to_bits(), r_u16));
            }
        }
    }
    out
}

/// Computes `[sum_sq, non_finite_flag]` (`[2]` FP32) for a single GPU gradient tensor.
fn tensor_norm_sq_gpu(grad: &BurnTensor<1>) -> BurnTensor<1> {
    let len = grad.dims()[0];
    let g_dt = grad.dtype();
    if let Ok(g_ft) = grad.clone().try_into_primitive::<Cube>() {
        let client = g_ft.client.clone();
        let stream = StreamId::current();
        let g_ir = g_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([2]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_gpu_grad_norm_sq",
            &[g_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = g_c.client.clone();
                let c_dev = g_c.device.clone();

                let n_cubes = ((len + 255) / 256).clamp(1, 256);
                let partial_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([n_cubes, 2]),
                    DType::F32,
                );
                let out_c =
                    empty_device_dtype(c_client.clone(), c_dev, Shape::new([2]), DType::F32);
                grad_norm_sq_partial_kernel::launch(
                    &c_client,
                    CubeCount::Static(n_cubes as u32, 1, 1),
                    CubeDim::new_1d(256),
                    g_c.into_tensor_arg(),
                    partial_c.clone().into_tensor_arg(),
                    dtype_to_storage_type(g_dt),
                );
                grad_norm_sq_reduce_kernel::launch(
                    &c_client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    partial_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let g32 = if g_dt == DType::F32 {
        grad.clone()
    } else {
        grad.clone().cast(DType::F32)
    };
    let sq = g32.clone().mul(g32).sum();
    let zero = BurnTensor::<1>::zeros([1], &grad.device());
    BurnTensor::cat(vec![sq, zero], 0)
}

/// Runs ONE fused AdamW + compute-weight sync step on GPU (in-place whenever refcount == 1!).
#[allow(clippy::too_many_arguments)]
fn fused_adamw_update_tensor(
    master: BurnTensor<1>,
    m_buf: BurnTensor<1>,
    v_buf: BurnTensor<1>,
    grad: BurnTensor<1>,
    param_out: BurnTensor<1>,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
) -> (BurnTensor<1>, BurnTensor<1>, BurnTensor<1>, BurnTensor<1>) {
    let len = master.dims()[0];
    let p_dt = param_out.dtype();
    let g_dt = grad.dtype();

    let is_cube = master.clone().try_into_primitive::<Cube>().is_ok()
        && m_buf.clone().try_into_primitive::<Cube>().is_ok()
        && v_buf.clone().try_into_primitive::<Cube>().is_ok()
        && grad.clone().try_into_primitive::<Cube>().is_ok()
        && param_out.clone().try_into_primitive::<Cube>().is_ok();

    if is_cube {
        let master_ft = master.try_into_primitive::<Cube>().unwrap();
        let m_ft = m_buf.try_into_primitive::<Cube>().unwrap();
        let v_ft = v_buf.try_into_primitive::<Cube>().unwrap();
        let g_ft = grad.try_into_primitive::<Cube>().unwrap();
        let p_ft = param_out.try_into_primitive::<Cube>().unwrap();

        let client = master_ft.client.clone();
        let stream = StreamId::current();
        let (master_ir, m_ir, v_ir, g_ir, p_ir) = (
            master_ft.into_ir(),
            m_ft.into_ir(),
            v_ft.into_ir(),
            g_ft.into_ir(),
            p_ft.into_ir(),
        );
        let out_w_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_m_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_v_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ow_id, om_id, ov_id, op_id) = (out_w_ir.id, out_m_ir.id, out_v_ir.id, out_p_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw",
            &[
                master_ir.clone(),
                m_ir.clone(),
                v_ir.clone(),
                g_ir.clone(),
                p_ir.clone(),
            ],
            &[out_w_ir, out_m_ir, out_v_ir, out_p_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&master_ir));
                let mut m_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&m_ir));
                let mut v_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&v_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();

                // Guarantee exclusive mutation before launching the in-place update kernel
                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !m_c.can_mut() {
                    m_c = m_c.copy();
                }
                if !v_c.can_mut() {
                    v_c = v_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), p_dt);
                }

                let blocks = ((len + 3) / 4 + 255) / 256;
                fused_adamw_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    w_c.clone().into_tensor_arg(),
                    m_c.clone().into_tensor_arg(),
                    v_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    eff_scale,
                    beta1,
                    one_minus_b1,
                    beta2,
                    one_minus_b2,
                    step_size,
                    inv_sqrt_bc2,
                    eps,
                    decay_mul,
                    [dtype_to_storage_type(p_dt), dtype_to_storage_type(g_dt)],
                );
                handles.register_float_tensor::<CubeBackend>(&ow_id, w_c);
                handles.register_float_tensor::<CubeBackend>(&om_id, m_c);
                handles.register_float_tensor::<CubeBackend>(&ov_id, v_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let v_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let m_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let w_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (w_out, m_out, v_out, p_out);
    }

    // Exact Burn fallback (CPU)
    let g32 = if g_dt == DType::F32 {
        grad
    } else {
        grad.cast(DType::F32)
    };
    let g = g32.mul_scalar(eff_scale);
    let m_new = m_buf.mul_scalar(beta1).add(g.clone().mul_scalar(one_minus_b1));
    let v_new = v_buf
        .mul_scalar(beta2)
        .add(g.clone().mul(g).mul_scalar(one_minus_b2));
    let denom = v_new.clone().sqrt().mul_scalar(inv_sqrt_bc2).add_scalar(eps);
    let w_new = master
        .mul_scalar(decay_mul)
        .sub(m_new.clone().div(denom).mul_scalar(step_size));
    let p_new = if p_dt == DType::F32 {
        w_new.clone()
    } else {
        w_new.clone().cast(p_dt)
    };
    (w_new, m_new, v_new, p_new)
}

/// Runs ONE fused in-place Muon/NorMuon momentum pre-pass on GPU (`m_buf` in-place + `upd_out`).
fn fused_muon_pre_tensor(
    m_buf: BurnTensor<1>,
    grad: BurnTensor<1>,
    eff_scale: f32,
    mom: f32,
    one_minus_m: f32,
) -> (BurnTensor<1>, BurnTensor<1>) {
    let len = m_buf.dims()[0];
    let g_dt = grad.dtype();
    if m_buf.clone().try_into_primitive::<Cube>().is_ok()
        && grad.clone().try_into_primitive::<Cube>().is_ok()
    {
        let m_ft = m_buf.try_into_primitive::<Cube>().unwrap();
        let g_ft = grad.try_into_primitive::<Cube>().unwrap();
        let client = m_ft.client.clone();
        let stream = StreamId::current();
        let (m_ir, g_ir) = (m_ft.into_ir(), g_ft.into_ir());
        let out_m_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_u_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let (om_id, ou_id) = (out_m_ir.id, out_u_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_muon_pre",
            &[m_ir.clone(), g_ir.clone()],
            &[out_m_ir, out_u_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut m_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&m_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = m_c.client.clone();
                let c_dev = m_c.device.clone();
                if !m_c.can_mut() {
                    m_c = m_c.copy();
                }
                let u_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), DType::F32);
                let blocks = ((len + 3) / 4 + 255) / 256;
                fused_muon_pre_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    m_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    u_c.clone().into_tensor_arg(),
                    eff_scale,
                    mom,
                    one_minus_m,
                    dtype_to_storage_type(g_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&om_id, m_c);
                handles.register_float_tensor::<CubeBackend>(&ou_id, u_c);
                Ok(())
            }),
        );
        let u_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let m_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        return (m_out, u_out);
    }
    let g_f32 = if g_dt == DType::F32 {
        grad.mul_scalar(eff_scale)
    } else {
        grad.cast(DType::F32).mul_scalar(eff_scale)
    };
    let m_new = m_buf.mul_scalar(mom).add(g_f32.clone().mul_scalar(one_minus_m));
    let upd_in = g_f32
        .mul_scalar(one_minus_m)
        .add(m_new.clone().mul_scalar(mom));
    (m_new, upd_in)
}

/// Runs ONE fused in-place Muon/NorMuon weight update + compute-dtype cast on GPU.
fn fused_muon_post_tensor(
    master: BurnTensor<1>,
    orth: BurnTensor<1>,
    param_out: BurnTensor<1>,
    decay_mul: f32,
    lr: f32,
) -> (BurnTensor<1>, BurnTensor<1>) {
    let len = master.dims()[0];
    let p_dt = param_out.dtype();
    if master.clone().try_into_primitive::<Cube>().is_ok()
        && orth.clone().try_into_primitive::<Cube>().is_ok()
        && param_out.clone().try_into_primitive::<Cube>().is_ok()
    {
        let w_ft = master.try_into_primitive::<Cube>().unwrap();
        let o_ft = orth.try_into_primitive::<Cube>().unwrap();
        let p_ft = param_out.try_into_primitive::<Cube>().unwrap();
        let client = w_ft.client.clone();
        let stream = StreamId::current();
        let (w_ir, o_ir, p_ir) = (w_ft.into_ir(), o_ft.into_ir(), p_ft.into_ir());
        let out_w_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ow_id, op_id) = (out_w_ir.id, out_p_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_muon_post",
            &[w_ir.clone(), o_ir.clone(), p_ir.clone()],
            &[out_w_ir, out_p_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                let o_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&o_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();
                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), p_dt);
                }
                let blocks = ((len + 3) / 4 + 255) / 256;
                fused_muon_post_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    w_c.clone().into_tensor_arg(),
                    o_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    decay_mul,
                    lr,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&ow_id, w_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let w_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        return (w_out, p_out);
    }
    let w_new = if (decay_mul - 1.0).abs() > 0.0 {
        master.mul_scalar(decay_mul).sub(orth.mul_scalar(lr))
    } else {
        master.sub(orth.mul_scalar(lr))
    };
    let p_new = if p_dt == DType::F32 {
        w_new.clone()
    } else {
        w_new.clone().cast(p_dt)
    };
    (w_new, p_new)
}

/// Runs ONE fused GPU NorMuon row-variance normalization + Frobenius norm restore + weight update
/// in a single Burn CustomOp (3 tiny CubeCL launches, ZERO `[rows, cols]` intermediate allocations!).
#[allow(clippy::too_many_arguments)]
pub fn fused_normuon_post_tensor(
    master: BurnTensor<1>,
    orth_flat: BurnTensor<1>,
    row_v: BurnTensor<1>,
    param_out: BurnTensor<1>,
    rows: usize,
    cols: usize,
    rms_scale: f32,
    b2: f32,
    bc2_row: f32,
    eps: f32,
    decay_mul: f32,
    muon_lr: f32,
) -> (BurnTensor<1>, BurnTensor<1>, BurnTensor<1>) {
    let len = master.dims()[0];
    let p_dt = param_out.dtype();
    if master.clone().try_into_primitive::<Cube>().is_ok()
        && orth_flat.clone().try_into_primitive::<Cube>().is_ok()
        && row_v.clone().try_into_primitive::<Cube>().is_ok()
        && param_out.clone().try_into_primitive::<Cube>().is_ok()
    {
        let w_ft = master.try_into_primitive::<Cube>().unwrap();
        let o_ft = orth_flat.try_into_primitive::<Cube>().unwrap();
        let rv_ft = row_v.try_into_primitive::<Cube>().unwrap();
        let p_ft = param_out.try_into_primitive::<Cube>().unwrap();
        let client = w_ft.client.clone();
        let stream = StreamId::current();
        let (w_ir, o_ir, rv_ir, p_ir) = (
            w_ft.into_ir(),
            o_ft.into_ir(),
            rv_ft.into_ir(),
            p_ft.into_ir(),
        );
        let out_w_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_rv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([rows]), DType::F32);
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ow_id, orv_id, op_id) = (out_w_ir.id, out_rv_ir.id, out_p_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_normuon_post",
            &[w_ir.clone(), o_ir.clone(), rv_ir.clone(), p_ir.clone()],
            &[out_w_ir, out_rv_ir, out_p_ir],
        ));
        let rms_scale_sq = rms_scale * rms_scale;
        let one_minus_b2 = 1.0_f32 - b2;
        let inv_bc2 = 1.0_f32 / bc2_row;
        let lr_eff = muon_lr * rms_scale;
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                let o_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&o_ir));
                let mut rv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&rv_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();
                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !rv_c.can_mut() {
                    rv_c = rv_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([len]), p_dt);
                }
                let row_meta = empty_device_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([rows * 3]),
                    DType::F32,
                );
                let ratio_c =
                    empty_device_dtype(c_client.clone(), c_dev, Shape::new([1]), DType::F32);
                normuon_row_stats_kernel::launch(
                    &c_client,
                    grid_2d(rows),
                    CubeDim::new_1d(256),
                    o_c.clone().into_tensor_arg(),
                    rv_c.clone().into_tensor_arg(),
                    row_meta.clone().into_tensor_arg(),
                    rows as u32,
                    cols as u32,
                    rms_scale_sq,
                    b2,
                    one_minus_b2,
                    inv_bc2,
                    eps,
                );
                normuon_global_ratio_kernel::launch(
                    &c_client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    row_meta.clone().into_tensor_arg(),
                    ratio_c.clone().into_tensor_arg(),
                    rows as u32,
                    eps,
                );
                let blocks = ((len + 3) / 4 + 255) / 256;
                fused_normuon_post_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    w_c.clone().into_tensor_arg(),
                    o_c.into_tensor_arg(),
                    row_meta.into_tensor_arg(),
                    ratio_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    cols as u32,
                    decay_mul,
                    lr_eff,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&ow_id, w_c);
                handles.register_float_tensor::<CubeBackend>(&orv_id, rv_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let rv_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let w_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        return (w_out, rv_out, p_out);
    }

    // Exact Burn fallback (CPU NdArray)
    let orth = orth_flat.reshape([rows, cols]).mul_scalar(rms_scale);
    let row_sq = orth.clone().powf_scalar(2.0).mean_dim(1).reshape([rows]);
    let rv_new = row_v.mul_scalar(b2).add(row_sq.mul_scalar(1.0 - b2));
    let pre_norm = orth.clone().powf_scalar(2.0).sum().sqrt().clamp_min(eps);
    let denom = rv_new
        .clone()
        .div_scalar(bc2_row)
        .sqrt()
        .add_scalar(eps)
        .reshape([rows, 1]);
    let orth_n = orth.div(denom);
    let post_norm = orth_n.clone().powf_scalar(2.0).sum().sqrt().clamp_min(eps);
    let orth_final = orth_n
        .mul(pre_norm.div(post_norm).unsqueeze::<2>())
        .reshape([len]);
    let w_new = if (decay_mul - 1.0).abs() > 0.0 {
        master.mul_scalar(decay_mul).sub(orth_final.mul_scalar(muon_lr))
    } else {
        master.sub(orth_final.mul_scalar(muon_lr))
    };
    let p_new = if p_dt == DType::F32 {
        w_new.clone()
    } else {
        w_new.clone().cast(p_dt)
    };
    (w_new, rv_new, p_new)
}

/// Runs ONE fused 8-bit Muon/NorMuon momentum pre-pass (`1.0156 B/param`, ZERO `v` buffer!)
/// updating `m_packed` + `scales` in-place and returning FP32 Nesterov lookahead `upd_out`.
fn fused_muon_8bit_pre_tensor(
    m_packed: BurnTensor<1, Int>,
    scales: BurnTensor<1>,
    grad: BurnTensor<1>,
    eff_scale: f32,
    mom: f32,
    one_minus_m: f32,
) -> (BurnTensor<1, Int>, BurnTensor<1>, BurnTensor<1>) {
    let len = grad.dims()[0];
    let packed_len = m_packed.dims()[0];
    let n_blocks = scales.dims()[0];
    let g_dt = grad.dtype();

    if m_packed.clone().try_into_primitive::<Cube>().is_ok()
        && scales.clone().try_into_primitive::<Cube>().is_ok()
        && grad.clone().try_into_primitive::<Cube>().is_ok()
    {
        let mp_ft = m_packed.try_into_primitive::<Cube>().unwrap();
        let sc_ft = scales.try_into_primitive::<Cube>().unwrap();
        let g_ft = grad.try_into_primitive::<Cube>().unwrap();
        let client = mp_ft.client.clone();
        let stream = StreamId::current();
        let (mp_ir, sc_ir, g_ir) = (mp_ft.into_ir(), sc_ft.into_ir(), g_ft.into_ir());
        let out_mp_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_sc_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([n_blocks]),
            DType::F32,
        );
        let out_u_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let (omp_id, osc_id, ou_id) = (out_mp_ir.id, out_sc_ir.id, out_u_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_muon_8bit_pre",
            &[mp_ir.clone(), sc_ir.clone(), g_ir.clone()],
            &[out_mp_ir, out_sc_ir, out_u_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut mp_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&mp_ir));
                let mut sc_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&sc_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = sc_c.client.clone();
                let c_dev = sc_c.device.clone();
                if !mp_c.can_mut() {
                    mp_c = mp_c.copy();
                }
                if !sc_c.can_mut() {
                    sc_c = sc_c.copy();
                }
                let u_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), DType::F32);
                fused_muon_8bit_pre_inplace_kernel::launch(
                    &c_client,
                    grid_2d(n_blocks),
                    CubeDim::new_1d(64),
                    mp_c.clone().into_tensor_arg(),
                    sc_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    u_c.clone().into_tensor_arg(),
                    eff_scale,
                    mom,
                    one_minus_m,
                    dtype_to_storage_type(g_dt),
                );
                handles.register_int_tensor::<CubeBackend>(&omp_id, mp_c);
                handles.register_float_tensor::<CubeBackend>(&osc_id, sc_c);
                handles.register_float_tensor::<CubeBackend>(&ou_id, u_c);
                Ok(())
            }),
        );
        let u_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let sc_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let mp_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outs.pop().unwrap());
        return (mp_out, sc_out, u_out);
    }

    // Exact CPU reference fallback
    let dev = grad.device();
    let mp_orig_dtype = m_packed.dtype();
    let mut mp_vec = tensor_data_to_u32_vec(m_packed.into_data());
    let mut sc_vec = scales.into_data().try_into_vec::<f32>().expect("scales f32");
    let g_vec = if g_dt == DType::F32 {
        grad.into_data().try_into_vec::<f32>().expect("g f32")
    } else {
        grad.cast(DType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .expect("g cast f32")
    };
    let mut upd_vec = vec![0.0_f32; len];

    for b in 0..n_blocks {
        let old_sm = sc_vec[b];
        let b_start = b * 256;
        let b_end = (b_start + 256).min(len);
        let mut bm = [0.0_f32; 256];
        let mut new_sm = 0.0_f32;
        for local in 0..(b_end - b_start) {
            let idx = b_start + local;
            let w = mp_vec[idx / 4];
            let shift = (idx & 3) * 8;
            let q = ((w >> shift) & 255) as f32;
            let m_old = old_sm * ((q - 127.0) / 127.0);
            let g = g_vec[idx] * eff_scale;
            let m_new = mom * m_old + one_minus_m * g;
            bm[local] = m_new;
            upd_vec[idx] = one_minus_m * g + mom * m_new;
            new_sm = new_sm.max(m_new.abs());
        }
        sc_vec[b] = new_sm;
        let inv_sm = if new_sm > 0.0 { 1.0 / new_sm } else { 0.0 };
        let w_start = b * 64;
        let w_end = (w_start + 64).min(packed_len);
        for wi in w_start..w_end {
            let mut word = 0u32;
            for k in 0..4usize {
                let idx = wi * 4 + k;
                let q_u = if idx < b_end {
                    let u = (bm[idx - b_start] * inv_sm).clamp(-1.0, 1.0);
                    ((u * 127.0 + 127.0 + 0.5).clamp(0.0, 254.0)) as u32
                } else {
                    127u32
                };
                word |= q_u << (k * 8);
            }
            mp_vec[wi] = word;
        }
    }

    let mp_out = if mp_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(TensorData::new(mp_vec, [packed_len]), (&dev, DType::U32))
    } else {
        let i32_vec: Vec<i32> = mp_vec.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(TensorData::new(i32_vec, [packed_len]), (&dev, DType::I32))
    };
    let sc_out = BurnTensor::<1>::from_data(sc_vec.as_slice(), &dev);
    let u_out = BurnTensor::<1>::from_data(upd_vec.as_slice(), &dev);
    (mp_out, sc_out, u_out)
}

/// Runs ONE fused zero-duplication BF16+residual plain Muon post-update on GPU.
fn fused_muon_post_bf16res_tensor(
    master_res: BurnTensor<1, Int>,
    orth: BurnTensor<1>,
    param: BurnTensor<1>,
    decay_mul: f32,
    lr: f32,
) -> (BurnTensor<1, Int>, BurnTensor<1>) {
    let len = param.dims()[0];
    let packed_len = master_res.dims()[0];
    let p_dt = param.dtype();

    if master_res.clone().try_into_primitive::<Cube>().is_ok()
        && orth.clone().try_into_primitive::<Cube>().is_ok()
        && param.clone().try_into_primitive::<Cube>().is_ok()
    {
        let res_ft = master_res.try_into_primitive::<Cube>().unwrap();
        let o_ft = orth.try_into_primitive::<Cube>().unwrap();
        let p_ft = param.try_into_primitive::<Cube>().unwrap();
        let client = p_ft.client.clone();
        let stream = StreamId::current();
        let (res_ir, o_ir, p_ir) = (res_ft.into_ir(), o_ft.into_ir(), p_ft.into_ir());
        let out_res_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ores_id, op_id) = (out_res_ir.id, out_p_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_muon_post_bf16res",
            &[res_ir.clone(), o_ir.clone(), p_ir.clone()],
            &[out_res_ir, out_p_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut res_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&res_ir));
                let o_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&o_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = p_c.client.clone();
                if !res_c.can_mut() {
                    res_c = res_c.copy();
                }
                // `param` is READ-WRITE (top 16 bits of master): MUST copy, never empty!
                if !p_c.can_mut() {
                    p_c = p_c.copy();
                }
                let blocks = ((len + 1) / 2 + 127) / 128;
                fused_muon_post_bf16res_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(128),
                    res_c.clone().into_tensor_arg(),
                    o_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    decay_mul,
                    lr,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_int_tensor::<CubeBackend>(&ores_id, res_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let res_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outs.pop().unwrap());
        return (res_out, p_out);
    }

    // Exact CPU reference fallback
    let dev = param.device();
    let res_orig_dtype = master_res.dtype();
    let p_data = param.into_data();
    let res_data = master_res.into_data();
    let mut w_vec = decode_bf16_residual_data(&p_data, res_data, len);
    let o_vec = orth.into_data().try_into_vec::<f32>().expect("orth f32");
    for (w, &o) in w_vec.iter_mut().zip(o_vec.iter()) {
        *w = *w * decay_mul - lr * o;
    }
    let (p_new, res_words) = if p_dt == DType::BF16 {
        let bf_vals: Vec<bf16> = w_vec.iter().map(|&w| bf16::from_f32(w)).collect();
        let res_w = encode_bf16_residual_words(&w_vec);
        let p_t = BurnTensor::<1>::from_data(TensorData::new(bf_vals, [len]), (&dev, DType::BF16));
        (p_t, res_w)
    } else {
        let p_t = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
        let p_cast = if p_dt == DType::F32 { p_t } else { p_t.cast(p_dt) };
        (p_cast, vec![0u32; packed_len])
    };
    let res_new = if res_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(TensorData::new(res_words, [packed_len]), (&dev, DType::U32))
    } else {
        let res_i32: Vec<i32> = res_words.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(TensorData::new(res_i32, [packed_len]), (&dev, DType::I32))
    };
    (res_new, p_new)
}

/// Runs ONE fused zero-duplication BF16+residual GPU NorMuon row-variance normalization +
/// Frobenius norm restore + weight update in a single Burn CustomOp (3 tiny CubeCL launches,
/// ZERO FP32 master buffer, ZERO `[rows, cols]` intermediate allocations!).
#[allow(clippy::too_many_arguments)]
pub fn fused_normuon_post_bf16res_tensor(
    master_res: BurnTensor<1, Int>,
    orth_flat: BurnTensor<1>,
    row_v: BurnTensor<1>,
    param: BurnTensor<1>,
    rows: usize,
    cols: usize,
    rms_scale: f32,
    b2: f32,
    bc2_row: f32,
    eps: f32,
    decay_mul: f32,
    muon_lr: f32,
) -> (BurnTensor<1, Int>, BurnTensor<1>, BurnTensor<1>) {
    let len = param.dims()[0];
    let packed_len = master_res.dims()[0];
    let p_dt = param.dtype();

    if master_res.clone().try_into_primitive::<Cube>().is_ok()
        && orth_flat.clone().try_into_primitive::<Cube>().is_ok()
        && row_v.clone().try_into_primitive::<Cube>().is_ok()
        && param.clone().try_into_primitive::<Cube>().is_ok()
    {
        let res_ft = master_res.try_into_primitive::<Cube>().unwrap();
        let o_ft = orth_flat.try_into_primitive::<Cube>().unwrap();
        let rv_ft = row_v.try_into_primitive::<Cube>().unwrap();
        let p_ft = param.try_into_primitive::<Cube>().unwrap();
        let client = p_ft.client.clone();
        let stream = StreamId::current();
        let (res_ir, o_ir, rv_ir, p_ir) = (
            res_ft.into_ir(),
            o_ft.into_ir(),
            rv_ft.into_ir(),
            p_ft.into_ir(),
        );
        let out_res_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_rv_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([rows]), DType::F32);
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ores_id, orv_id, op_id) = (out_res_ir.id, out_rv_ir.id, out_p_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_normuon_post_bf16res",
            &[res_ir.clone(), o_ir.clone(), rv_ir.clone(), p_ir.clone()],
            &[out_res_ir, out_rv_ir, out_p_ir],
        ));
        let rms_scale_sq = rms_scale * rms_scale;
        let one_minus_b2 = 1.0_f32 - b2;
        let inv_bc2 = 1.0_f32 / bc2_row;
        let lr_eff = muon_lr * rms_scale;
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut res_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&res_ir));
                let o_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&o_ir));
                let mut rv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&rv_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = p_c.client.clone();
                let c_dev = p_c.device.clone();
                if !res_c.can_mut() {
                    res_c = res_c.copy();
                }
                if !rv_c.can_mut() {
                    rv_c = rv_c.copy();
                }
                // `param` is READ-WRITE (top 16 bits of master): MUST copy, never empty!
                if !p_c.can_mut() {
                    p_c = p_c.copy();
                }
                let row_meta = empty_device_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([rows * 3]),
                    DType::F32,
                );
                let ratio_c =
                    empty_device_dtype(c_client.clone(), c_dev, Shape::new([1]), DType::F32);
                normuon_row_stats_kernel::launch(
                    &c_client,
                    grid_2d(rows),
                    CubeDim::new_1d(256),
                    o_c.clone().into_tensor_arg(),
                    rv_c.clone().into_tensor_arg(),
                    row_meta.clone().into_tensor_arg(),
                    rows as u32,
                    cols as u32,
                    rms_scale_sq,
                    b2,
                    one_minus_b2,
                    inv_bc2,
                    eps,
                );
                normuon_global_ratio_kernel::launch(
                    &c_client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    row_meta.clone().into_tensor_arg(),
                    ratio_c.clone().into_tensor_arg(),
                    rows as u32,
                    eps,
                );
                let blocks = ((len + 1) / 2 + 127) / 128;
                fused_normuon_post_bf16res_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(128),
                    res_c.clone().into_tensor_arg(),
                    o_c.into_tensor_arg(),
                    row_meta.into_tensor_arg(),
                    ratio_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    cols as u32,
                    decay_mul,
                    lr_eff,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_int_tensor::<CubeBackend>(&ores_id, res_c);
                handles.register_float_tensor::<CubeBackend>(&orv_id, rv_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let rv_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let res_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outs.pop().unwrap());
        return (res_out, rv_out, p_out);
    }

    // Exact CPU reference fallback
    let dev = param.device();
    let res_orig_dtype = master_res.dtype();
    let p_data = param.into_data();
    let res_data = master_res.into_data();
    let mut w_vec = decode_bf16_residual_data(&p_data, res_data, len);
    let o_vec = orth_flat.into_data().try_into_vec::<f32>().expect("orth f32");
    let mut rv_vec = row_v.into_data().try_into_vec::<f32>().expect("row_v f32");

    let mut inv_d = vec![0.0_f32; rows];
    let mut pre_sq = 0.0_f64;
    let mut post_sq = 0.0_f64;
    let rms_sq = rms_scale * rms_scale;
    for r in 0..rows {
        let mut r_sum_sq = 0.0_f64;
        let off = r * cols;
        for c in 0..cols {
            let x = f64::from(o_vec[off + c]);
            r_sum_sq += x * x;
        }
        let r_scaled = (r_sum_sq as f32) * rms_sq;
        let r_sq = r_scaled / (cols as f32);
        let rv_n = b2 * rv_vec[r] + (1.0 - b2) * r_sq;
        rv_vec[r] = rv_n;
        let id = 1.0_f32 / ((rv_n / bc2_row).sqrt() + eps);
        inv_d[r] = id;
        pre_sq += f64::from(r_scaled);
        post_sq += f64::from(r_scaled) * f64::from(id) * f64::from(id);
    }
    let ratio = (pre_sq.sqrt().max(f64::from(eps)) / post_sq.sqrt().max(f64::from(eps))) as f32;
    let lr_ratio = muon_lr * rms_scale * ratio;
    for r in 0..rows {
        let rs = inv_d[r];
        let off = r * cols;
        for c in 0..cols {
            let idx = off + c;
            w_vec[idx] = w_vec[idx] * decay_mul - lr_ratio * (o_vec[idx] * rs);
        }
    }

    let (p_new, res_words) = if p_dt == DType::BF16 {
        let bf_vals: Vec<bf16> = w_vec.iter().map(|&w| bf16::from_f32(w)).collect();
        let res_w = encode_bf16_residual_words(&w_vec);
        let p_t = BurnTensor::<1>::from_data(TensorData::new(bf_vals, [len]), (&dev, DType::BF16));
        (p_t, res_w)
    } else {
        let p_t = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
        let p_cast = if p_dt == DType::F32 { p_t } else { p_t.cast(p_dt) };
        (p_cast, vec![0u32; packed_len])
    };
    let res_new = if res_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(TensorData::new(res_words, [packed_len]), (&dev, DType::U32))
    } else {
        let res_i32: Vec<i32> = res_words.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(TensorData::new(res_i32, [packed_len]), (&dev, DType::I32))
    };
    let rv_out = BurnTensor::<1>::from_data(rv_vec.as_slice(), &dev);
    (res_new, rv_out, p_new)
}

/// Runs fused GPU AdamW on `embed_tokens.weight` (`[rows, cols]`) with exact shared-mode
/// projection (`dW <- dW - (1 - beta) * mean_rows(dW)`), reducing chunk deltas in CPU FP64.
#[allow(clippy::too_many_arguments)]
fn fused_adamw_wte_projected(
    master: BurnTensor<1>,
    m_buf: BurnTensor<1>,
    v_buf: BurnTensor<1>,
    grad: BurnTensor<1>,
    param_out: BurnTensor<1>,
    rows: usize,
    cols: usize,
    emb_shared_beta: f64,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
) -> (BurnTensor<1>, BurnTensor<1>, BurnTensor<1>, BurnTensor<1>) {
    let len = master.dims()[0];
    let dev = master.device();
    let p_dt = param_out.dtype();
    let g_dt = grad.dtype();

    let is_cube = master.clone().try_into_primitive::<Cube>().is_ok()
        && m_buf.clone().try_into_primitive::<Cube>().is_ok()
        && v_buf.clone().try_into_primitive::<Cube>().is_ok()
        && grad.clone().try_into_primitive::<Cube>().is_ok()
        && param_out.clone().try_into_primitive::<Cube>().is_ok();

    if is_cube {
        const ROWS_PER_CHUNK: usize = 256;
        let n_row_chunks = (rows + ROWS_PER_CHUNK - 1) / ROWS_PER_CHUNK;
        let partial_len = n_row_chunks * cols;

        let master_ft = master.try_into_primitive::<Cube>().unwrap();
        let m_ft = m_buf.try_into_primitive::<Cube>().unwrap();
        let v_ft = v_buf.try_into_primitive::<Cube>().unwrap();
        let g_ft = grad.try_into_primitive::<Cube>().unwrap();

        let client = master_ft.client.clone();
        let stream = StreamId::current();
        let (master_ir, m_ir, v_ir, g_ir) = (
            master_ft.into_ir(),
            m_ft.into_ir(),
            v_ft.into_ir(),
            g_ft.into_ir(),
        );
        let out_w_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_m_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_v_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_part_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([partial_len]), DType::F32);
        let (ow_id, om_id, ov_id, opart_id) =
            (out_w_ir.id, out_m_ir.id, out_v_ir.id, out_part_ir.id);

        let op1 = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw_wte_p1",
            &[master_ir.clone(), m_ir.clone(), v_ir.clone(), g_ir.clone()],
            &[out_w_ir, out_m_ir, out_v_ir, out_part_ir],
        ));
        let mut outs1 = client.register(
            stream,
            op1,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&master_ir));
                let mut m_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&m_ir));
                let mut v_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&v_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();

                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !m_c.can_mut() {
                    m_c = m_c.copy();
                }
                if !v_c.can_mut() {
                    v_c = v_c.copy();
                }
                let part_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([partial_len]),
                    DType::F32,
                );
                let col_blocks = ((cols + 255) / 256).max(1);
                wte_adamw_row_partial_kernel::launch(
                    &c_client,
                    CubeCount::Static(col_blocks as u32, n_row_chunks as u32, 1),
                    CubeDim::new_1d(256),
                    w_c.clone().into_tensor_arg(),
                    m_c.clone().into_tensor_arg(),
                    v_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    part_c.clone().into_tensor_arg(),
                    rows as u32,
                    cols as u32,
                    ROWS_PER_CHUNK as u32,
                    eff_scale,
                    beta1,
                    one_minus_b1,
                    beta2,
                    one_minus_b2,
                    step_size,
                    inv_sqrt_bc2,
                    eps,
                    decay_mul,
                    dtype_to_storage_type(g_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&ow_id, w_c);
                handles.register_float_tensor::<CubeBackend>(&om_id, m_c);
                handles.register_float_tensor::<CubeBackend>(&ov_id, v_c);
                handles.register_float_tensor::<CubeBackend>(&opart_id, part_c);
                Ok(())
            }),
        );
        let part_t = BurnTensor::<1>::from_primitive::<Cube>(outs1.pop().unwrap());
        let v_out = BurnTensor::<1>::from_primitive::<Cube>(outs1.pop().unwrap());
        let m_out = BurnTensor::<1>::from_primitive::<Cube>(outs1.pop().unwrap());
        let w_mid = BurnTensor::<1>::from_primitive::<Cube>(outs1.pop().unwrap());

        // Reduce chunk sums (`[n_row_chunks, cols]`, ~1.5 MiB) in exact CPU FP64!
        let part_vec = part_t.into_data().try_into_vec::<f32>().expect("partial_dw f32");
        let mut col_sum = vec![0.0_f64; cols];
        for row_chunk in part_vec.chunks_exact(cols) {
            for (acc, &val) in col_sum.iter_mut().zip(row_chunk.iter()) {
                *acc += f64::from(val);
            }
        }
        let scale = (1.0 - emb_shared_beta.clamp(0.0, 1.0)) / (rows as f64);
        let dm_vec: Vec<f32> = col_sum.iter().map(|&s| (s * scale) as f32).collect();
        let dm_t = BurnTensor::<1>::from_data(dm_vec.as_slice(), &dev);

        let w_ft = w_mid.try_into_primitive::<Cube>().unwrap();
        let p_ft = param_out.try_into_primitive::<Cube>().unwrap();
        let dm_ft = dm_t.try_into_primitive::<Cube>().unwrap();
        let (w_ir2, p_ir2, dm_ir2) = (w_ft.into_ir(), p_ft.into_ir(), dm_ft.into_ir());
        let out_w2 =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_p2 =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ow2_id, op2_id) = (out_w2.id, out_p2.id);

        let op2 = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw_wte_p2",
            &[w_ir2.clone(), p_ir2.clone(), dm_ir2.clone()],
            &[out_w2, out_p2],
        ));
        let mut outs2 = client.register(
            stream,
            op2,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir2));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir2));
                let dm_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dm_ir2));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();

                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), p_dt);
                }
                let blocks = ((len + 3) / 4 + 255) / 256;
                wte_apply_row_proj_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    w_c.clone().into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    dm_c.into_tensor_arg(),
                    cols as u32,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&ow2_id, w_c);
                handles.register_float_tensor::<CubeBackend>(&op2_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs2.pop().unwrap());
        let w_out = BurnTensor::<1>::from_primitive::<Cube>(outs2.pop().unwrap());
        return (w_out, m_out, v_out, p_out);
    }

    // Exact Burn CPU fallback
    let w_old_vec = master.clone().into_data().try_into_vec::<f32>().expect("w_old f32");
    let (w_mid, m_new, v_new, _) = fused_adamw_update_tensor(
        master,
        m_buf,
        v_buf,
        grad,
        param_out,
        eff_scale,
        beta1,
        one_minus_b1,
        beta2,
        one_minus_b2,
        step_size,
        inv_sqrt_bc2,
        eps,
        decay_mul,
    );
    let mut w_vec = w_mid.into_data().try_into_vec::<f32>().expect("w_mid f32");
    let mut col_sum = vec![0.0_f64; cols];
    for (rn, ro) in w_vec.chunks_exact(cols).zip(w_old_vec.chunks_exact(cols)) {
        for ((acc, &a), &b) in col_sum.iter_mut().zip(rn.iter()).zip(ro.iter()) {
            *acc += f64::from(a) - f64::from(b);
        }
    }
    let scale = (1.0 - emb_shared_beta.clamp(0.0, 1.0)) / (rows as f64);
    let dm: Vec<f32> = col_sum.iter().map(|&s| (s * scale) as f32).collect();
    for row in w_vec.chunks_exact_mut(cols) {
        for (w, &d) in row.iter_mut().zip(dm.iter()) {
            *w -= d;
        }
    }
    let w_new = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
    let p_new = if p_dt == DType::F32 {
        w_new.clone()
    } else {
        w_new.clone().cast(p_dt)
    };
    (w_new, m_new, v_new, p_new)
}

/// Computes exact FP64 column means of `master [rows, cols]` on GPU (`~1.5 MiB` partial reduction).
fn gpu_wte_row_mean_f64(master: &BurnTensor<1>, rows: usize, cols: usize) -> Vec<f64> {
    if let Ok(m_ft) = master.clone().try_into_primitive::<Cube>() {
        const ROWS_PER_CHUNK: usize = 256;
        let n_row_chunks = (rows + ROWS_PER_CHUNK - 1) / ROWS_PER_CHUNK;
        let partial_len = n_row_chunks * cols;
        let client = m_ft.client.clone();
        let stream = StreamId::current();
        let m_ir = m_ft.into_ir();
        let out_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([partial_len]),
            DType::F32,
        );
        let out_id = out_ir.id;
        let op = OperationIr::Custom(CustomOpIr::new(
            "cg_gpu_wte_row_sum",
            &[m_ir.clone()],
            &[out_ir],
        ));
        let mut outs = client.register(
            stream,
            op,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let m_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&m_ir));
                let c_client = m_c.client.clone();
                let c_dev = m_c.device.clone();
                let part_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([partial_len]),
                    DType::F32,
                );
                let col_blocks = ((cols + 255) / 256).max(1);
                wte_row_sum_partial_kernel::launch(
                    &c_client,
                    CubeCount::Static(col_blocks as u32, n_row_chunks as u32, 1),
                    CubeDim::new_1d(256),
                    m_c.into_tensor_arg(),
                    part_c.clone().into_tensor_arg(),
                    rows as u32,
                    cols as u32,
                    ROWS_PER_CHUNK as u32,
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, part_c);
                Ok(())
            }),
        );
        let part_t = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let part_vec = part_t
            .into_data()
            .try_into_vec::<f32>()
            .expect("wte row sum partial f32");
        let mut col_sum = vec![0.0_f64; cols];
        for row_chunk in part_vec.chunks_exact(cols) {
            for (acc, &val) in col_sum.iter_mut().zip(row_chunk.iter()) {
                *acc += f64::from(val);
            }
        }
        let inv_rows = 1.0 / (rows as f64);
        for v in &mut col_sum {
            *v *= inv_rows;
        }
        return col_sum;
    }

    let w_vec = master
        .clone()
        .into_data()
        .try_into_vec::<f32>()
        .expect("wte master f32");
    let mut col_sum = vec![0.0_f64; cols];
    for row in w_vec.chunks_exact(cols) {
        for (acc, &val) in col_sum.iter_mut().zip(row.iter()) {
            *acc += f64::from(val);
        }
    }
    let inv_rows = 1.0 / (rows as f64);
    for v in &mut col_sum {
        *v *= inv_rows;
    }
    col_sum
}

/// Runs ONE fused blockwise 8-bit AdamW + compute-weight sync step on GPU (in-place when refcount == 1).
#[allow(clippy::too_many_arguments)]
fn fused_adamw_8bit_update_tensor(
    master: BurnTensor<1>,
    mv_packed: BurnTensor<1, Int>,
    scales: BurnTensor<1>,
    grad: BurnTensor<1>,
    param_out: BurnTensor<1>,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
) -> (BurnTensor<1>, BurnTensor<1, Int>, BurnTensor<1>, BurnTensor<1>) {
    let len = master.dims()[0];
    let packed_len = mv_packed.dims()[0];
    let scales_len = scales.dims()[0];
    let n_blocks = scales_len / 2;
    let p_dt = param_out.dtype();
    let g_dt = grad.dtype();

    let is_cube = master.clone().try_into_primitive::<Cube>().is_ok()
        && mv_packed.clone().try_into_primitive::<Cube>().is_ok()
        && scales.clone().try_into_primitive::<Cube>().is_ok()
        && grad.clone().try_into_primitive::<Cube>().is_ok()
        && param_out.clone().try_into_primitive::<Cube>().is_ok();

    if is_cube {
        let master_ft = master.try_into_primitive::<Cube>().unwrap();
        let mv_ft = mv_packed.try_into_primitive::<Cube>().unwrap();
        let sc_ft = scales.try_into_primitive::<Cube>().unwrap();
        let g_ft = grad.try_into_primitive::<Cube>().unwrap();
        let p_ft = param_out.try_into_primitive::<Cube>().unwrap();

        let client = master_ft.client.clone();
        let stream = StreamId::current();
        let (master_ir, mv_ir, sc_ir, g_ir, p_ir) = (
            master_ft.into_ir(),
            mv_ft.into_ir(),
            sc_ft.into_ir(),
            g_ft.into_ir(),
            p_ft.into_ir(),
        );
        let out_w_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_mv_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_sc_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([scales_len]),
            DType::F32,
        );
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ow_id, omv_id, osc_id, op_id) =
            (out_w_ir.id, out_mv_ir.id, out_sc_ir.id, out_p_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw_8bit",
            &[
                master_ir.clone(),
                mv_ir.clone(),
                sc_ir.clone(),
                g_ir.clone(),
                p_ir.clone(),
            ],
            &[out_w_ir, out_mv_ir, out_sc_ir, out_p_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&master_ir));
                let mut mv_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&mv_ir));
                let mut sc_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&sc_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();

                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !mv_c.can_mut() {
                    mv_c = mv_c.copy();
                }
                if !sc_c.can_mut() {
                    sc_c = sc_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), p_dt);
                }

                fused_adamw_8bit_inplace_kernel::launch(
                    &c_client,
                    grid_2d(n_blocks),
                    CubeDim::new_1d(128),
                    w_c.clone().into_tensor_arg(),
                    mv_c.clone().into_tensor_arg(),
                    sc_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    eff_scale,
                    beta1,
                    one_minus_b1,
                    beta2,
                    one_minus_b2,
                    step_size,
                    inv_sqrt_bc2,
                    eps,
                    decay_mul,
                    [dtype_to_storage_type(p_dt), dtype_to_storage_type(g_dt)],
                );
                handles.register_float_tensor::<CubeBackend>(&ow_id, w_c);
                handles.register_int_tensor::<CubeBackend>(&omv_id, mv_c);
                handles.register_float_tensor::<CubeBackend>(&osc_id, sc_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let sc_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let mv_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outputs.pop().unwrap());
        let w_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (w_out, mv_out, sc_out, p_out);
    }

    // Exact CPU reference fallback (matches GPU dynamic-exponent quantization bit-for-bit)
    let dev = master.device();
    let mv_orig_dtype = mv_packed.dtype();
    let mut w_vec = master.into_data().try_into_vec::<f32>().expect("w f32");
    let mv_data = mv_packed.into_data();
    let mut mv_vec: Vec<u32> = match mv_data.dtype() {
        DType::U32 => mv_data.try_into_vec::<u32>().expect("mv u32"),
        DType::I32 => mv_data
            .try_into_vec::<i32>()
            .expect("mv i32")
            .into_iter()
            .map(|x| x as u32)
            .collect(),
        _ => mv_data
            .convert::<i64>()
            .try_into_vec::<i64>()
            .expect("mv i64")
            .into_iter()
            .map(|x| x as u32)
            .collect(),
    };
    let mut sc_vec = scales.into_data().try_into_vec::<f32>().expect("scales f32");
    let g_vec = if g_dt == DType::F32 {
        grad.into_data().try_into_vec::<f32>().expect("g f32")
    } else {
        grad.cast(DType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .expect("g cast f32")
    };

    for b in 0..n_blocks {
        let old_sm = sc_vec[b * 2];
        let old_sv = sc_vec[b * 2 + 1];
        let mut bm = [0.0_f32; 256];
        let mut bv = [0.0_f32; 256];
        let mut new_sm = 0.0_f32;
        let mut new_sv = 0.0_f32;
        let b_start = b * 256;
        let b_end = (b_start + 256).min(len);
        for local in 0..(b_end - b_start) {
            let idx = b_start + local;
            let pair = mv_vec[idx / 2];
            let shift = (idx & 1) * 16;
            let qm = ((pair >> shift) & 255) as f32;
            let qv = ((pair >> (shift + 8)) & 255) as f32;
            let sm_n = (qm - 127.0) / 127.0;
            let m_old = old_sm * sm_n * sm_n.abs();
            let rv = qv / 255.0;
            let rv2 = rv * rv;
            let v_old = old_sv * rv2 * rv2;
            let g = g_vec[idx] * eff_scale;
            let m = beta1 * m_old + one_minus_b1 * g;
            let v = beta2 * v_old + one_minus_b2 * g * g;
            let denom = v.sqrt() * inv_sqrt_bc2 + eps;
            w_vec[idx] = w_vec[idx] * decay_mul - step_size * (m / denom);
            bm[local] = m;
            bv[local] = v;
            new_sm = new_sm.max(m.abs());
            new_sv = new_sv.max(v);
        }
        sc_vec[b * 2] = new_sm;
        sc_vec[b * 2 + 1] = new_sv;
        let inv_sm = if new_sm > 0.0 { 1.0 / new_sm } else { 0.0 };
        let inv_sv = if new_sv > 0.0 { 1.0 / new_sv } else { 0.0 };
        let mut local = 0usize;
        while b_start + local < b_end {
            let i0 = b_start + local;
            let u0 = (bm[local] * inv_sm).clamp(-1.0, 1.0);
            let s0 = if u0 >= 0.0 { u0.sqrt() } else { -(-u0).sqrt() };
            let qm0 = (s0 * 127.0 + 127.0 + 0.5).clamp(0.0, 254.0) as u32;
            let qv0 = ((bv[local] * inv_sv).clamp(0.0, 1.0).sqrt().sqrt() * 255.0 + 0.5)
                .clamp(0.0, 255.0) as u32;
            let (mut qm1, mut qv1) = (127u32, 0u32);
            if i0 + 1 < b_end {
                let u1 = (bm[local + 1] * inv_sm).clamp(-1.0, 1.0);
                let s1 = if u1 >= 0.0 { u1.sqrt() } else { -(-u1).sqrt() };
                qm1 = (s1 * 127.0 + 127.0 + 0.5).clamp(0.0, 254.0) as u32;
                qv1 = ((bv[local + 1] * inv_sv).clamp(0.0, 1.0).sqrt().sqrt() * 255.0 + 0.5)
                    .clamp(0.0, 255.0) as u32;
            }
            mv_vec[i0 / 2] = qm0 | (qv0 << 8) | (qm1 << 16) | (qv1 << 24);
            local += 2;
        }
    }

    let w_new = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
    let mv_new = if mv_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(
            burn::tensor::TensorData::new(mv_vec, [packed_len]),
            (&dev, DType::U32),
        )
    } else {
        let mv_i32: Vec<i32> = mv_vec.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(
            burn::tensor::TensorData::new(mv_i32, [packed_len]),
            (&dev, DType::I32),
        )
    };
    let sc_new = BurnTensor::<1>::from_data(sc_vec.as_slice(), &dev);
    let p_new = if p_dt == DType::F32 {
        w_new.clone()
    } else {
        w_new.clone().cast(p_dt)
    };
    (w_new, mv_new, sc_new, p_new)
}

/// Runs blockwise 8-bit GPU AdamW on `embed_tokens.weight` with exact shared-mode row-mean
/// projection (`dW <- dW - (1 - beta) * mean_rows(dW)`), supporting any `(rows, cols)` shape.
#[allow(clippy::too_many_arguments)]
fn fused_adamw_8bit_wte_projected(
    master: BurnTensor<1>,
    mv_packed: BurnTensor<1, Int>,
    scales: BurnTensor<1>,
    grad: BurnTensor<1>,
    param_out: BurnTensor<1>,
    rows: usize,
    cols: usize,
    emb_shared_beta: f64,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
) -> (BurnTensor<1>, BurnTensor<1, Int>, BurnTensor<1>, BurnTensor<1>) {
    let len = master.dims()[0];
    let dev = master.device();
    let p_dt = param_out.dtype();

    let m0 = gpu_wte_row_mean_f64(&master, rows, cols);
    let (w_mid, mv_out, sc_out, p_mid) = fused_adamw_8bit_update_tensor(
        master,
        mv_packed,
        scales,
        grad,
        param_out,
        eff_scale,
        beta1,
        one_minus_b1,
        beta2,
        one_minus_b2,
        step_size,
        inv_sqrt_bc2,
        eps,
        decay_mul,
    );
    let m1 = gpu_wte_row_mean_f64(&w_mid, rows, cols);
    let scale = 1.0 - emb_shared_beta.clamp(0.0, 1.0);
    let dm_vec: Vec<f32> = m1
        .iter()
        .zip(m0.iter())
        .map(|(&a, &b)| ((a - b) * scale) as f32)
        .collect();

    if let (Ok(w_ft), Ok(p_ft)) = (
        w_mid.clone().try_into_primitive::<Cube>(),
        p_mid.clone().try_into_primitive::<Cube>(),
    ) {
        let dm_t = BurnTensor::<1>::from_data(dm_vec.as_slice(), &dev);
        let dm_ft = dm_t.try_into_primitive::<Cube>().unwrap();
        let client = w_ft.client.clone();
        let stream = StreamId::current();
        let (w_ir, p_ir, dm_ir) = (w_ft.into_ir(), p_ft.into_ir(), dm_ft.into_ir());
        let out_w = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_p = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ow_id, op_id) = (out_w.id, out_p.id);
        let op = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw_8bit_wte_proj",
            &[w_ir.clone(), p_ir.clone(), dm_ir.clone()],
            &[out_w, out_p],
        ));
        let mut outs = client.register(
            stream,
            op,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let dm_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dm_ir));
                let c_client = w_c.client.clone();
                let c_dev = w_c.device.clone();
                if !w_c.can_mut() {
                    w_c = w_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([len]), p_dt);
                }
                let blocks = ((len + 3) / 4 + 255) / 256;
                wte_apply_row_proj_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    w_c.clone().into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    dm_c.into_tensor_arg(),
                    cols as u32,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&ow_id, w_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let w_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        return (w_out, mv_out, sc_out, p_out);
    }

    let mut w_vec = w_mid.into_data().try_into_vec::<f32>().expect("w_mid f32");
    for row in w_vec.chunks_exact_mut(cols) {
        for (w, &d) in row.iter_mut().zip(dm_vec.iter()) {
            *w -= d;
        }
    }
    let w_new = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
    let p_new = if p_dt == DType::F32 {
        w_new.clone()
    } else {
        w_new.clone().cast(p_dt)
    };
    (w_new, mv_out, sc_out, p_new)
}

/// Computes exact FP64 column means of `(param_bf16 + master_res)` on GPU (`~1.5 MiB` partial reduction).
fn gpu_wte_row_mean_bf16res_f64(
    param: &BurnTensor<1>,
    master_res: &BurnTensor<1, Int>,
    rows: usize,
    cols: usize,
) -> Vec<f64> {
    let p_dt = param.dtype();
    if let (Ok(p_ft), Ok(r_ft)) = (
        param.clone().try_into_primitive::<Cube>(),
        master_res.clone().try_into_primitive::<Cube>(),
    ) {
        const ROWS_PER_CHUNK: usize = 256;
        let n_row_chunks = (rows + ROWS_PER_CHUNK - 1) / ROWS_PER_CHUNK;
        let partial_len = n_row_chunks * cols;
        let client = p_ft.client.clone();
        let stream = StreamId::current();
        let (p_ir, r_ir) = (p_ft.into_ir(), r_ft.into_ir());
        let out_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([partial_len]),
            DType::F32,
        );
        let out_id = out_ir.id;
        let op = OperationIr::Custom(CustomOpIr::new(
            "cg_gpu_wte_row_sum_bf16res",
            &[p_ir.clone(), r_ir.clone()],
            &[out_ir],
        ));
        let mut outs = client.register(
            stream,
            op,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let r_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&r_ir));
                let c_client = p_c.client.clone();
                let c_dev = p_c.device.clone();
                let part_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([partial_len]),
                    DType::F32,
                );
                let col_blocks = ((cols + 255) / 256).max(1);
                wte_row_sum_bf16res_partial_kernel::launch(
                    &c_client,
                    CubeCount::Static(col_blocks as u32, n_row_chunks as u32, 1),
                    CubeDim::new_1d(256),
                    p_c.into_tensor_arg(),
                    r_c.into_tensor_arg(),
                    part_c.clone().into_tensor_arg(),
                    rows as u32,
                    cols as u32,
                    ROWS_PER_CHUNK as u32,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, part_c);
                Ok(())
            }),
        );
        let part_t = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let part_vec = part_t
            .into_data()
            .try_into_vec::<f32>()
            .expect("wte bf16res row sum partial f32");
        let mut col_sum = vec![0.0_f64; cols];
        for row_chunk in part_vec.chunks_exact(cols) {
            for (acc, &val) in col_sum.iter_mut().zip(row_chunk.iter()) {
                *acc += f64::from(val);
            }
        }
        let inv_rows = 1.0 / (rows as f64);
        for v in &mut col_sum {
            *v *= inv_rows;
        }
        return col_sum;
    }

    let len = rows * cols;
    let p_data = param.clone().into_data();
    let r_data = master_res.clone().into_data();
    let w_vec = decode_bf16_residual_data(&p_data, r_data, len);
    let mut col_sum = vec![0.0_f64; cols];
    for row in w_vec.chunks_exact(cols) {
        for (acc, &val) in col_sum.iter_mut().zip(row.iter()) {
            *acc += f64::from(val);
        }
    }
    let inv_rows = 1.0 / (rows as f64);
    for v in &mut col_sum {
        *v *= inv_rows;
    }
    col_sum
}

/// Runs ONE fused zero-duplication BF16+residual 8-bit AdamW step on GPU (in-place when refcount == 1).
#[allow(clippy::too_many_arguments)]
fn fused_adamw_8bit_bf16res_update_tensor(
    master_res: BurnTensor<1, Int>,
    mv_packed: BurnTensor<1, Int>,
    scales: BurnTensor<1>,
    grad: BurnTensor<1>,
    param: BurnTensor<1>,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
) -> (BurnTensor<1, Int>, BurnTensor<1, Int>, BurnTensor<1>, BurnTensor<1>) {
    let len = param.dims()[0];
    let packed_len = master_res.dims()[0];
    let scales_len = scales.dims()[0];
    let n_blocks = scales_len / 2;
    let p_dt = param.dtype();
    let g_dt = grad.dtype();

    let is_cube = master_res.clone().try_into_primitive::<Cube>().is_ok()
        && mv_packed.clone().try_into_primitive::<Cube>().is_ok()
        && scales.clone().try_into_primitive::<Cube>().is_ok()
        && grad.clone().try_into_primitive::<Cube>().is_ok()
        && param.clone().try_into_primitive::<Cube>().is_ok();

    if is_cube {
        let res_ft = master_res.try_into_primitive::<Cube>().unwrap();
        let mv_ft = mv_packed.try_into_primitive::<Cube>().unwrap();
        let sc_ft = scales.try_into_primitive::<Cube>().unwrap();
        let g_ft = grad.try_into_primitive::<Cube>().unwrap();
        let p_ft = param.try_into_primitive::<Cube>().unwrap();

        let client = res_ft.client.clone();
        let stream = StreamId::current();
        let (res_ir, mv_ir, sc_ir, g_ir, p_ir) = (
            res_ft.into_ir(),
            mv_ft.into_ir(),
            sc_ft.into_ir(),
            g_ft.into_ir(),
            p_ft.into_ir(),
        );
        let out_res_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_mv_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_sc_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([scales_len]),
            DType::F32,
        );
        let out_p_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ores_id, omv_id, osc_id, op_id) =
            (out_res_ir.id, out_mv_ir.id, out_sc_ir.id, out_p_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw_8bit_bf16res",
            &[
                res_ir.clone(),
                mv_ir.clone(),
                sc_ir.clone(),
                g_ir.clone(),
                p_ir.clone(),
            ],
            &[out_res_ir, out_mv_ir, out_sc_ir, out_p_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut res_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&res_ir));
                let mut mv_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&mv_ir));
                let mut sc_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&sc_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let c_client = p_c.client.clone();

                if !res_c.can_mut() {
                    res_c = res_c.copy();
                }
                if !mv_c.can_mut() {
                    mv_c = mv_c.copy();
                }
                if !sc_c.can_mut() {
                    sc_c = sc_c.copy();
                }
                // `param` is READ-WRITE (holds top 16 bits of master weight!): MUST copy, never empty!
                if !p_c.can_mut() {
                    p_c = p_c.copy();
                }

                fused_adamw_8bit_bf16res_inplace_kernel::launch(
                    &c_client,
                    grid_2d(n_blocks),
                    CubeDim::new_1d(128),
                    res_c.clone().into_tensor_arg(),
                    mv_c.clone().into_tensor_arg(),
                    sc_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    eff_scale,
                    beta1,
                    one_minus_b1,
                    beta2,
                    one_minus_b2,
                    step_size,
                    inv_sqrt_bc2,
                    eps,
                    decay_mul,
                    [dtype_to_storage_type(p_dt), dtype_to_storage_type(g_dt)],
                );
                handles.register_int_tensor::<CubeBackend>(&ores_id, res_c);
                handles.register_int_tensor::<CubeBackend>(&omv_id, mv_c);
                handles.register_float_tensor::<CubeBackend>(&osc_id, sc_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let sc_out = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let mv_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outputs.pop().unwrap());
        let res_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (res_out, mv_out, sc_out, p_out);
    }

    // Exact CPU reference fallback
    let dev = param.device();
    let mv_orig_dtype = mv_packed.dtype();
    let res_orig_dtype = master_res.dtype();
    let p_data = param.into_data();
    let res_data = master_res.into_data();
    let mut w_vec = decode_bf16_residual_data(&p_data, res_data, len);
    let mut mv_vec = tensor_data_to_u32_vec(mv_packed.into_data());
    let mut sc_vec = scales.into_data().try_into_vec::<f32>().expect("scales f32");
    let g_vec = if g_dt == DType::F32 {
        grad.into_data().try_into_vec::<f32>().expect("g f32")
    } else {
        grad.cast(DType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .expect("g cast f32")
    };

    for b in 0..n_blocks {
        let old_sm = sc_vec[b * 2];
        let old_sv = sc_vec[b * 2 + 1];
        let mut bm = [0.0_f32; 256];
        let mut bv = [0.0_f32; 256];
        let mut new_sm = 0.0_f32;
        let mut new_sv = 0.0_f32;
        let b_start = b * 256;
        let b_end = (b_start + 256).min(len);
        for local in 0..(b_end - b_start) {
            let idx = b_start + local;
            let pair = mv_vec[idx / 2];
            let shift = (idx & 1) * 16;
            let qm = ((pair >> shift) & 255) as f32;
            let qv = ((pair >> (shift + 8)) & 255) as f32;
            let sm_n = (qm - 127.0) / 127.0;
            let m_old = old_sm * sm_n * sm_n.abs();
            let rv = qv / 255.0;
            let rv2 = rv * rv;
            let v_old = old_sv * rv2 * rv2;
            let g = g_vec[idx] * eff_scale;
            let m = beta1 * m_old + one_minus_b1 * g;
            let v = beta2 * v_old + one_minus_b2 * g * g;
            let denom = v.sqrt() * inv_sqrt_bc2 + eps;
            w_vec[idx] = w_vec[idx] * decay_mul - step_size * (m / denom);
            bm[local] = m;
            bv[local] = v;
            new_sm = new_sm.max(m.abs());
            new_sv = new_sv.max(v);
        }
        sc_vec[b * 2] = new_sm;
        sc_vec[b * 2 + 1] = new_sv;
        let inv_sm = if new_sm > 0.0 { 1.0 / new_sm } else { 0.0 };
        let inv_sv = if new_sv > 0.0 { 1.0 / new_sv } else { 0.0 };
        let mut local = 0usize;
        while b_start + local < b_end {
            let i0 = b_start + local;
            let u0 = (bm[local] * inv_sm).clamp(-1.0, 1.0);
            let s0 = if u0 >= 0.0 { u0.sqrt() } else { -(-u0).sqrt() };
            let qm0 = (s0 * 127.0 + 127.0 + 0.5).clamp(0.0, 254.0) as u32;
            let qv0 = ((bv[local] * inv_sv).clamp(0.0, 1.0).sqrt().sqrt() * 255.0 + 0.5)
                .clamp(0.0, 255.0) as u32;
            let (mut qm1, mut qv1) = (127u32, 0u32);
            if i0 + 1 < b_end {
                let u1 = (bm[local + 1] * inv_sm).clamp(-1.0, 1.0);
                let s1 = if u1 >= 0.0 { u1.sqrt() } else { -(-u1).sqrt() };
                qm1 = (s1 * 127.0 + 127.0 + 0.5).clamp(0.0, 254.0) as u32;
                qv1 = ((bv[local + 1] * inv_sv).clamp(0.0, 1.0).sqrt().sqrt() * 255.0 + 0.5)
                    .clamp(0.0, 255.0) as u32;
            }
            mv_vec[i0 / 2] = qm0 | (qv0 << 8) | (qm1 << 16) | (qv1 << 24);
            local += 2;
        }
    }

    let (p_new, res_words) = if p_dt == DType::BF16 {
        let bf_vals: Vec<bf16> = w_vec.iter().map(|&w| bf16::from_f32(w)).collect();
        let res_w = encode_bf16_residual_words(&w_vec);
        let p_t = BurnTensor::<1>::from_data(TensorData::new(bf_vals, [len]), (&dev, DType::BF16));
        (p_t, res_w)
    } else {
        let p_t = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
        let p_cast = if p_dt == DType::F32 { p_t } else { p_t.cast(p_dt) };
        (p_cast, vec![0u32; packed_len])
    };
    let res_new = if res_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(TensorData::new(res_words, [packed_len]), (&dev, DType::U32))
    } else {
        let res_i32: Vec<i32> = res_words.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(TensorData::new(res_i32, [packed_len]), (&dev, DType::I32))
    };
    let mv_new = if mv_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(TensorData::new(mv_vec, [packed_len]), (&dev, DType::U32))
    } else {
        let mv_i32: Vec<i32> = mv_vec.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(TensorData::new(mv_i32, [packed_len]), (&dev, DType::I32))
    };
    let sc_new = BurnTensor::<1>::from_data(sc_vec.as_slice(), &dev);
    (res_new, mv_new, sc_new, p_new)
}

/// Runs zero-duplication BF16+residual 8-bit GPU AdamW on `embed_tokens.weight` with exact
/// shared-mode row-mean projection (`dW <- dW - (1 - beta) * mean_rows(dW)`).
#[allow(clippy::too_many_arguments)]
fn fused_adamw_8bit_bf16res_wte_projected(
    master_res: BurnTensor<1, Int>,
    mv_packed: BurnTensor<1, Int>,
    scales: BurnTensor<1>,
    grad: BurnTensor<1>,
    param: BurnTensor<1>,
    rows: usize,
    cols: usize,
    emb_shared_beta: f64,
    eff_scale: f32,
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_sqrt_bc2: f32,
    eps: f32,
    decay_mul: f32,
) -> (BurnTensor<1, Int>, BurnTensor<1, Int>, BurnTensor<1>, BurnTensor<1>) {
    let len = param.dims()[0];
    let packed_len = master_res.dims()[0];
    let dev = param.device();
    let p_dt = param.dtype();

    let m0 = gpu_wte_row_mean_bf16res_f64(&param, &master_res, rows, cols);
    let (res_mid, mv_out, sc_out, p_mid) = fused_adamw_8bit_bf16res_update_tensor(
        master_res,
        mv_packed,
        scales,
        grad,
        param,
        eff_scale,
        beta1,
        one_minus_b1,
        beta2,
        one_minus_b2,
        step_size,
        inv_sqrt_bc2,
        eps,
        decay_mul,
    );
    let m1 = gpu_wte_row_mean_bf16res_f64(&p_mid, &res_mid, rows, cols);
    let scale = 1.0 - emb_shared_beta.clamp(0.0, 1.0);
    let dm_vec: Vec<f32> = m1
        .iter()
        .zip(m0.iter())
        .map(|(&a, &b)| ((a - b) * scale) as f32)
        .collect();

    if let (Ok(res_ft), Ok(p_ft)) = (
        res_mid.clone().try_into_primitive::<Cube>(),
        p_mid.clone().try_into_primitive::<Cube>(),
    ) {
        let dm_t = BurnTensor::<1>::from_data(dm_vec.as_slice(), &dev);
        let dm_ft = dm_t.try_into_primitive::<Cube>().unwrap();
        let client = res_ft.client.clone();
        let stream = StreamId::current();
        let (res_ir, p_ir, dm_ir) = (res_ft.into_ir(), p_ft.into_ir(), dm_ft.into_ir());
        let out_res = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([packed_len]),
            DType::U32,
        );
        let out_p = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), p_dt);
        let (ores_id, op_id) = (out_res.id, out_p.id);
        let op = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_gpu_adamw_8bit_bf16res_wte_proj",
            &[res_ir.clone(), p_ir.clone(), dm_ir.clone()],
            &[out_res, out_p],
        ));
        let mut outs = client.register(
            stream,
            op,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut res_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&res_ir));
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let dm_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dm_ir));
                let c_client = p_c.client.clone();
                if !res_c.can_mut() {
                    res_c = res_c.copy();
                }
                if !p_c.can_mut() {
                    p_c = p_c.copy();
                }
                let blocks = packed_len.div_ceil(128).max(1);
                wte_apply_row_proj_bf16res_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(128),
                    res_c.clone().into_tensor_arg(),
                    p_c.clone().into_tensor_arg(),
                    dm_c.into_tensor_arg(),
                    cols as u32,
                    dtype_to_storage_type(p_dt),
                );
                handles.register_int_tensor::<CubeBackend>(&ores_id, res_c);
                handles.register_float_tensor::<CubeBackend>(&op_id, p_c);
                Ok(())
            }),
        );
        let p_out = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap());
        let res_out = BurnTensor::<1, Int>::from_primitive::<Cube>(outs.pop().unwrap());
        return (res_out, mv_out, sc_out, p_out);
    }

    let res_orig_dtype = res_mid.dtype();
    let p_data = p_mid.into_data();
    let r_data = res_mid.into_data();
    let mut w_vec = decode_bf16_residual_data(&p_data, r_data, len);
    for row in w_vec.chunks_exact_mut(cols) {
        for (w, &d) in row.iter_mut().zip(dm_vec.iter()) {
            *w -= d;
        }
    }
    let (p_new, res_words) = if p_dt == DType::BF16 {
        let bf_vals: Vec<bf16> = w_vec.iter().map(|&w| bf16::from_f32(w)).collect();
        let res_w = encode_bf16_residual_words(&w_vec);
        let p_t = BurnTensor::<1>::from_data(TensorData::new(bf_vals, [len]), (&dev, DType::BF16));
        (p_t, res_w)
    } else {
        let p_t = BurnTensor::<1>::from_data(w_vec.as_slice(), &dev);
        let p_cast = if p_dt == DType::F32 { p_t } else { p_t.cast(p_dt) };
        (p_cast, vec![0u32; packed_len])
    };
    let res_new = if res_orig_dtype == DType::U32 {
        BurnTensor::<1, Int>::from_data(TensorData::new(res_words, [packed_len]), (&dev, DType::U32))
    } else {
        let res_i32: Vec<i32> = res_words.into_iter().map(|x| x as i32).collect();
        BurnTensor::<1, Int>::from_data(TensorData::new(res_i32, [packed_len]), (&dev, DType::I32))
    };
    (res_new, mv_out, sc_out, p_new)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuAdamWMode {
    /// Full FP32 `master`, `m`, `v` (`12.0 B/param` — 24–32+ GB GPUs).
    Fp32,
    /// Exact FP32 `master` + blockwise 8-bit `(m, v)` packed in `u32` (`6.03 B/param` — FP16 12–16 GB GPUs).
    Blockwise8Bit,
    /// Zero-duplication BF16 param + low-16-bit residual + blockwise 8-bit `(m, v)`
    /// (`4.03 B/param`, `<= 1 FP32 ULP` — 8–16 GB BF16 GPUs, saves 1.32 GB VRAM vs `Blockwise8Bit`!).
    Bf16Residual8Bit,
}

impl GpuAdamWMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "gpu-adamw-fp32",
            Self::Blockwise8Bit => "gpu-adamw-8bit",
            Self::Bf16Residual8Bit => "gpu-adamw-8bit-bf16res",
        }
    }

    pub fn bytes_per_param(self) -> f64 {
        match self {
            Self::Fp32 => 12.0,
            Self::Blockwise8Bit => 6.03125,
            Self::Bf16Residual8Bit => 4.03125,
        }
    }
}

pub fn fnv64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn fnv64_bf16_from_f32(values: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in values {
        for b in bf16::from_f32(v).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub struct GpuParamSlot {
    pub master: Option<BurnTensor<1>>,
    pub master_res: Option<BurnTensor<1, Int>>,
    /// Astra `idea_021`: exact immutable FP32 source + canonical post-load GPU BF16 digest for
    /// frozen Option-A anchor weights under `Bf16Residual8Bit`. Eliminates `+32768` midpoint
    /// clamp 1-ULP false Layer-1 bans, saves GPU `master_res` VRAM, and still detects any real
    /// 1-ULP GPU mutation during `export_master_weights()`!
    pub frozen_exact_master: Option<Vec<f32>>,
    pub frozen_gpu_bytes_fnv64: Option<u64>,
    pub m: Option<BurnTensor<1>>,
    pub v: Option<BurnTensor<1>>,
    /// Compact FP32 per-output-neuron variance tracker `[out]` allocated lazily only in `NorMuon` mode.
    pub row_v: Option<BurnTensor<1>>,
    pub mv_packed: Option<BurnTensor<1, Int>>,
    pub mv_scales: Option<BurnTensor<1>>,
    pub shape_2d: Option<(usize, usize)>,
    pub weight_decay: bool,
    pub frozen: bool,
    pub numel: usize,
    /// Per-slot active step count matching `HostAdamW` so inactive experts stay bitwise untouched
    /// and reactivate with exact unbiased `bc1/bc2`!
    pub step_count: u64,
}

/// Strictly FP32 GPU Newton-Schulz-5 polar orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`),
/// matching `HostAdamW` & Python `crowd_moe/muon.py` with zero host syncs and exact zero/tiny-norm guard.
/// Uses CubeCL FP32 matmul (3.4x faster than non-WMMA hipBLAS FP32 on AMD RDNA4!).
pub fn gpu_zeropower_ns5_f32(upd_2d: BurnTensor<2>, steps: usize, eps: f32) -> BurnTensor<2> {
    let [rows, cols] = upd_2d.dims();
    if rows == 0 || cols == 0 {
        return upd_2d;
    }
    let norm_sq = upd_2d.clone().powf_scalar(2.0).sum(); // [1]
    // Shared zero/tiny-norm guard (Astra `idea_008`: identical `NS5_MIN_NORM_SQ = 1e-24` on Host & GPU!)
    let is_nz = norm_sq.clone().greater_elem(NS5_MIN_NORM_SQ as f32).float(); // [1]
    let inv_norm = is_nz.div(norm_sq.sqrt().add_scalar(eps)); // [1]
    let mut x = upd_2d.mul(inv_norm.unsqueeze::<2>());

    let transposed = rows > cols;
    if transposed {
        x = x.transpose();
    }
    for _ in 0..steps {
        let a = x.clone().matmul(x.clone().transpose());
        let aa = a.clone().matmul(a.clone());
        let b = a.mul_scalar(-4.7750_f32).add(aa.mul_scalar(2.0315_f32));
        x = x.clone().mul_scalar(3.4445_f32).add(b.matmul(x));
    }
    if transposed {
        x = x.transpose();
    }
    x
}

/// Astra `idea_012` Mixed-Precision BF16-Compute / FP32-Destination NS5:
/// Keeps `X` in FP32 throughout all 5 iterations, runs all 3 GEMMs (`A = H@H^T`, `D = Q(A)@Q(A)`,
/// `X <- Q(B)@H + 3.4445*X`) on BF16 WMMA Tensor Cores via `hipBLAS`/`cuBLAS`, and writes the
/// third GEMM directly into FP32 `X` with `beta = 3.4445` (eliminating first-order double-null
/// quantization noise by 71x vs all-BF16 AND saving 20.83 GiB temporary HBM traffic per dense step!).
pub fn gpu_zeropower_ns5_mixed_f32_dest(
    upd_2d: BurnTensor<2>,
    steps: usize,
    eps: f32,
) -> BurnTensor<2> {
    let [rows, cols] = upd_2d.dims();
    if rows == 0 || cols == 0 {
        return upd_2d;
    }
    let norm_sq = upd_2d.clone().powf_scalar(2.0).sum();
    let is_nz = norm_sq.clone().greater_elem(NS5_MIN_NORM_SQ as f32).float();
    let inv_norm = is_nz.div(norm_sq.sqrt().add_scalar(eps));
    let mut x = upd_2d.mul(inv_norm.unsqueeze::<2>());

    let transposed = rows > cols;
    if transposed {
        x = x.transpose();
    }
    for _ in 0..steps {
        let h = x.clone().cast(DType::BF16); // Independent BF16 buffer — zero alias with FP32 `x`!
        let a = fast_matmul_2d(h.clone(), h.clone().transpose()); // [m, m] BF16 WMMA
        let d = fast_matmul_2d(a.clone(), a.clone()); // [m, m] BF16 WMMA
        let b_bf16 = a
            .cast(DType::F32)
            .mul_scalar(-4.7750_f32)
            .add(d.cast(DType::F32).mul_scalar(2.0315_f32))
            .cast(DType::BF16);
        x = fast_matmul_2d_mixed_f32_axpby(b_bf16, h, x, 1.0_f32, 3.4445_f32);
    }
    if transposed {
        x = x.transpose();
    }
    x
}

/// Diagnostic-only naive all-BF16 NS5 (quantizes `Y` to BF16 before adding to `X`), used solely
/// by `cg-bench diag-v18` to prove Astra `idea_012`'s rank-1 falsifier on real hardware!
pub fn gpu_zeropower_ns5_all_bf16_diag(
    upd_2d: BurnTensor<2>,
    steps: usize,
    eps: f32,
) -> BurnTensor<2> {
    let [rows, cols] = upd_2d.dims();
    if rows == 0 || cols == 0 {
        return upd_2d;
    }
    let norm_sq = upd_2d.clone().powf_scalar(2.0).sum();
    let is_nz = norm_sq.clone().greater_elem(NS5_MIN_NORM_SQ as f32).float();
    let inv_norm = is_nz.div(norm_sq.sqrt().add_scalar(eps));
    let mut x = upd_2d.mul(inv_norm.unsqueeze::<2>());

    let transposed = rows > cols;
    if transposed {
        x = x.transpose();
    }
    for _ in 0..steps {
        let h = x.clone().cast(DType::BF16);
        let a = fast_matmul_2d(h.clone(), h.clone().transpose());
        let d = fast_matmul_2d(a.clone(), a.clone());
        let b_bf16 = a
            .cast(DType::F32)
            .mul_scalar(-4.7750_f32)
            .add(d.cast(DType::F32).mul_scalar(2.0315_f32))
            .cast(DType::BF16);
        let y_bf16 = fast_matmul_2d(b_bf16, h);
        x = x.mul_scalar(3.4445_f32).add(y_bf16.cast(DType::F32));
    }
    if transposed {
        x = x.transpose();
    }
    x
}

/// Complete GPU-resident FP32 Master + AdamW/Muon/NorMuon state.
pub struct GpuAdamW {
    pub config: HostAdamWConfig,
    pub mode: GpuAdamWMode,
    pub step_count: u64,
    pub slots: BTreeMap<String, GpuParamSlot>,
    pub ns_call_count: AtomicU64,
}

impl GpuAdamW {
    pub fn new(config: HostAdamWConfig) -> Self {
        Self::with_mode(config, GpuAdamWMode::Fp32)
    }

    pub fn with_mode(config: HostAdamWConfig, mode: GpuAdamWMode) -> Self {
        Self {
            config,
            mode,
            step_count: 0,
            slots: BTreeMap::new(),
            ns_call_count: AtomicU64::new(0),
        }
    }

    pub fn ns_calls(&self) -> u64 {
        self.ns_call_count.load(Ordering::Relaxed)
    }

    pub fn label(&self) -> &'static str {
        match (self.mode, self.config.mode) {
            (GpuAdamWMode::Fp32, HostOptimMode::Muon) => "gpu-muon-fp32",
            (GpuAdamWMode::Fp32, HostOptimMode::NorMuon) => "gpu-normuon-fp32",
            (GpuAdamWMode::Blockwise8Bit, HostOptimMode::Muon) => "gpu-muon-8bit",
            (GpuAdamWMode::Blockwise8Bit, HostOptimMode::NorMuon) => "gpu-normuon-8bit",
            (GpuAdamWMode::Bf16Residual8Bit, HostOptimMode::Muon) => "gpu-muon-8bit-bf16res",
            (GpuAdamWMode::Bf16Residual8Bit, HostOptimMode::NorMuon) => "gpu-normuon-8bit-bf16res",
            _ => self.mode.label(),
        }
    }

    pub fn reset_all_states(&mut self, _device: &burn::tensor::Device) {
        // Lazy-reset: drop all moment buffers immediately so switching optimizer families
        // (e.g. AdamW -> NorMuon) or leaving Option-A anchor params frozen allocates ZERO
        // unneeded slabs in CubeCL's PoolArena. Moments allocate on first `step()`!
        for slot in self.slots.values_mut() {
            slot.m = None;
            slot.v = None;
            slot.row_v = None;
            slot.mv_packed = None;
            slot.mv_scales = None;
            slot.step_count = 0;
        }
        self.step_count = 0;
    }

    pub fn alloc_zero_moments_for_slot(
        mode: GpuAdamWMode,
        numel: usize,
        skip_v: bool,
        device: &burn::tensor::Device,
    ) -> (
        Option<BurnTensor<1>>,
        Option<BurnTensor<1>>,
        Option<BurnTensor<1, Int>>,
        Option<BurnTensor<1>>,
    ) {
        match mode {
            GpuAdamWMode::Fp32 => (
                Some(BurnTensor::<1>::zeros([numel], device)),
                if skip_v {
                    None
                } else {
                    Some(BurnTensor::<1>::zeros([numel], device))
                },
                None,
                None,
            ),
            GpuAdamWMode::Blockwise8Bit | GpuAdamWMode::Bf16Residual8Bit if skip_v => {
                // Muon/NorMuon 8-bit `m`-only storage: 4x u8 per u32 (`1.0 B/param`, ZERO `v`!)
                // + 1 f32 absmax scale per 256 elements (`0.0156 B/param`)!
                let packed_len = numel.div_ceil(4).max(1);
                let n_blocks = numel.div_ceil(256).max(1);
                let m_packed = BurnTensor::<1, Int>::zeros([packed_len], device).cast(DType::U32);
                let m_scales = BurnTensor::<1>::zeros([n_blocks], device);
                (None, None, Some(m_packed), Some(m_scales))
            }
            _ => Self::alloc_zero_moments(mode, numel, device),
        }
    }

    pub fn mode(&self) -> GpuAdamWMode {
        self.mode
    }

    pub fn alloc_zero_moments(
        mode: GpuAdamWMode,
        numel: usize,
        device: &burn::tensor::Device,
    ) -> (
        Option<BurnTensor<1>>,
        Option<BurnTensor<1>>,
        Option<BurnTensor<1, Int>>,
        Option<BurnTensor<1>>,
    ) {
        match mode {
            GpuAdamWMode::Fp32 => (
                Some(BurnTensor::<1>::zeros([numel], device)),
                Some(BurnTensor::<1>::zeros([numel], device)),
                None,
                None,
            ),
            GpuAdamWMode::Blockwise8Bit | GpuAdamWMode::Bf16Residual8Bit => {
                let packed_len = numel.div_ceil(2).max(1);
                let n_blocks = numel.div_ceil(256).max(1);
                let mv_packed = BurnTensor::<1, Int>::zeros([packed_len], device).cast(DType::U32);
                let mv_scales = BurnTensor::<1>::zeros([n_blocks * 2], device);
                (None, None, Some(mv_packed), Some(mv_scales))
            }
        }
    }

    pub fn register(
        &mut self,
        name: String,
        master: BurnTensor<1>,
        device: &burn::tensor::Device,
    ) {
        self.register_with_shape(name, master, None, device);
    }

    pub fn register_with_shape(
        &mut self,
        name: String,
        master: BurnTensor<1>,
        shape_2d: Option<(usize, usize)>,
        _device: &burn::tensor::Device,
    ) {
        let numel = master.dims()[0];
        let weight_decay = HostAdamW::should_decay(&name);
        let valid_shape = shape_2d.filter(|&(r, c)| r.saturating_mul(c) == numel);
        // Lazy moment allocation on first `step()` saves up to 1.35 GB of PoolArena slabs
        // when switching AdamW -> NorMuon and 0 B for frozen Option-A anchor parameters!
        self.slots.insert(
            name,
            GpuParamSlot {
                master: Some(master),
                master_res: None,
                frozen_exact_master: None,
                frozen_gpu_bytes_fnv64: None,
                m: None,
                v: None,
                row_v: None,
                mv_packed: None,
                mv_scales: None,
                shape_2d: valid_shape,
                weight_decay,
                frozen: false,
                numel,
                step_count: 0,
            },
        );
    }

    /// Registers a 2D BF16 parameter under zero-duplication `Bf16Residual8Bit` mode, storing only
    /// its packed low-16-bit residual (`2.0 B/param`) and sharing the top 16 bits with `gpu_params[name]`.
    pub fn register_bf16_residual(
        &mut self,
        name: String,
        numel: usize,
        master_res: BurnTensor<1, Int>,
        device: &burn::tensor::Device,
    ) {
        self.register_bf16_residual_with_shape(name, numel, master_res, None, device);
    }

    pub fn register_bf16_residual_with_shape(
        &mut self,
        name: String,
        numel: usize,
        master_res: BurnTensor<1, Int>,
        shape_2d: Option<(usize, usize)>,
        _device: &burn::tensor::Device,
    ) {
        let weight_decay = HostAdamW::should_decay(&name);
        let valid_shape = shape_2d.filter(|&(r, c)| r.saturating_mul(c) == numel);
        self.slots.insert(
            name,
            GpuParamSlot {
                master: None,
                master_res: Some(master_res),
                frozen_exact_master: None,
                frozen_gpu_bytes_fnv64: None,
                m: None,
                v: None,
                row_v: None,
                mv_packed: None,
                mv_scales: None,
                shape_2d: valid_shape,
                weight_decay,
                frozen: false,
                numel,
                step_count: 0,
            },
        );
    }

    /// Registers an immutable frozen 2D BF16 anchor weight under `Bf16Residual8Bit` (Astra `idea_021`):
    /// allocates ZERO GPU `master_res` and ZERO moments, retains exact FP32 source + canonical BF16
    /// byte digest so unchanged weights export exact `0.0` delta (zero `+32768` midpoint clamp drift!)
    /// while any real 1-ULP GPU mutation is detected and surfaced to Layer-1 verification!
    pub fn register_frozen_bf16_anchor(
        &mut self,
        name: String,
        exact_master: Vec<f32>,
        shape_2d: Option<(usize, usize)>,
    ) {
        let numel = exact_master.len();
        let weight_decay = HostAdamW::should_decay(&name);
        let valid_shape = shape_2d.filter(|&(r, c)| r.saturating_mul(c) == numel);
        let digest = fnv64_bf16_from_f32(&exact_master);
        self.slots.insert(
            name,
            GpuParamSlot {
                master: None,
                master_res: None,
                frozen_exact_master: Some(exact_master),
                frozen_gpu_bytes_fnv64: Some(digest),
                m: None,
                v: None,
                row_v: None,
                mv_packed: None,
                mv_scales: None,
                shape_2d: valid_shape,
                weight_decay,
                frozen: true,
                numel,
                step_count: 0,
            },
        );
    }

    pub fn set_frozen(&mut self, name: &str, frozen: bool) {
        if let Some(s) = self.slots.get_mut(name) {
            s.frozen = frozen;
        }
    }

    /// Computes global unscaled gradient L2 norm + non-finite check across all GPU gradients
    /// via ONE single tiny Burn `Transaction` (~2.2 KB over PCIe instead of 2.64 GB!).
    pub fn grad_norm_and_finite(
        &self,
        gpu_grads: &BTreeMap<String, BurnTensor<1>>,
        eff_scale: f32,
    ) -> (f64, bool) {
        if gpu_grads.is_empty() {
            return (0.0, false);
        }
        let mut tx = Transaction::default();
        let mut count = 0usize;
        for (name, g) in gpu_grads {
            if self.slots.get(name).is_some_and(|s| s.frozen) {
                continue;
            }
            tx = tx.register(tensor_norm_sq_gpu(g));
            count += 1;
        }
        if count == 0 {
            return (0.0, false);
        }
        let datas = tx.execute();
        let mut total_sq = 0.0_f64;
        let mut found_non_finite = false;
        let scale_sq = f64::from(eff_scale) * f64::from(eff_scale);
        for d in datas {
            let vals = d.try_into_vec::<f32>().expect("norm_sq pair");
            let sq = vals[0];
            let bad = vals[1];
            if !sq.is_finite() || bad > 0.0 {
                found_non_finite = true;
            } else {
                total_sq += f64::from(sq) * scale_sq;
            }
        }
        (total_sq.sqrt(), found_non_finite)
    }

    /// Runs 100% GPU-resident fused FP32 AdamW + compute-dtype weight update in-place.
    /// Caller must drop any `.__packed_*` entries from `gpu_params` first so every param has
    /// unique ownership (`can_mut() == true`), then re-pack after return.
    pub fn step(
        &mut self,
        gpu_grads: &mut BTreeMap<String, BurnTensor<1>>,
        gpu_params: &mut BTreeMap<String, BurnTensor<1>>,
        grad_scale: f32,
        precomputed_norm: f64,
        emb_shared: Option<(usize, usize, f64)>,
    ) {
        self.step_count += 1;
        let cfg = self.config;
        let clip_coef = if cfg.grad_clip_norm > 0.0
            && precomputed_norm > f64::from(cfg.grad_clip_norm)
        {
            (f64::from(cfg.grad_clip_norm) / (precomputed_norm + 1e-6)) as f32
        } else {
            1.0
        };
        let eff_scale = grad_scale * clip_coef;
        let one_minus_b1 = 1.0 - cfg.beta1;
        let one_minus_b2 = 1.0 - cfg.beta2;

        for (name, slot) in self.slots.iter_mut() {
            // Skip frozen params, selection-only load_bias, and inactive experts (no grad)!
            if slot.frozen || name.ends_with(".moe.router.load_bias") {
                gpu_grads.remove(name);
                continue;
            }
            let Some(g) = gpu_grads.remove(name) else {
                continue;
            };
            let Some(p) = gpu_params.remove(name) else {
                continue;
            };
            slot.step_count += 1;
            let t = slot.step_count as i32;
            let bc1 = 1.0 - cfg.beta1.powi(t);
            let bc2 = 1.0 - cfg.beta2.powi(t);
            let step_size = cfg.lr / bc1;
            let inv_sqrt_bc2 = 1.0 / bc2.sqrt();
            let decay_mul = if slot.weight_decay {
                1.0 - cfg.lr * cfg.weight_decay
            } else {
                1.0
            };

            let is_wte = name == "embed_tokens.weight" || name == "wte.weight";
            match self.mode {
                GpuAdamWMode::Fp32 => {
                    // GPU-resident strictly-FP32 Muon / NorMuon for eligible 2D matrices (Astra #004 Sec 3)!
                    if cfg.mode != HostOptimMode::AdamW
                        && HostAdamW::is_muon_eligible(name, slot.shape_2d)
                    {
                        let (rows, cols) = slot.shape_2d.unwrap();
                        let master = slot.master.take().expect("gpu master");
                        let dev = master.device();
                        let m = slot
                            .m
                            .take()
                            .unwrap_or_else(|| BurnTensor::<1>::zeros([slot.numel], &dev));

                        let mom = cfg.muon_momentum;
                        let one_minus_m = 1.0 - mom;
                        let (m_new, upd_in) =
                            fused_muon_pre_tensor(m, g, eff_scale, mom, one_minus_m);

                        self.ns_call_count.fetch_add(1, Ordering::Relaxed);
                        let rms_scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
                        let force_fp32_ns5 = matches!(
                            std::env::var("CG_MUON_NS5_FP32").ok().as_deref().map(str::trim),
                            Some("1" | "true" | "TRUE" | "yes" | "on")
                        );
                        let use_mixed_bf16_ns5 = !force_fp32_ns5
                            && p.dtype() == DType::BF16
                            && upd_in.clone().try_into_primitive::<Cube>().is_ok()
                            && native_blas_any_loaded();
                        let orth_raw = if use_mixed_bf16_ns5 {
                            gpu_zeropower_ns5_mixed_f32_dest(
                                upd_in.reshape([rows, cols]),
                                cfg.muon_ns_steps,
                                1e-7,
                            )
                        } else {
                            gpu_zeropower_ns5_f32(
                                upd_in.reshape([rows, cols]),
                                cfg.muon_ns_steps,
                                1e-7,
                            )
                        };
                        let orth_flat = orth_raw.reshape([slot.numel]);
                        let decay_mul_m = if cfg.muon_weight_decay > 0.0 {
                            1.0 - cfg.muon_lr * cfg.muon_weight_decay
                        } else {
                            1.0
                        };

                        let (w_new, p_new) = if cfg.mode == HostOptimMode::NorMuon {
                            let row_v = slot
                                .row_v
                                .take()
                                .unwrap_or_else(|| BurnTensor::<1>::zeros([rows], &dev));
                            let b2 = cfg.muon_norm_beta2;
                            let bc2_row = 1.0 - b2.powi(t);
                            let (w_n, rv_n, p_n) = fused_normuon_post_tensor(
                                master,
                                orth_flat,
                                row_v,
                                p,
                                rows,
                                cols,
                                rms_scale,
                                b2,
                                bc2_row,
                                cfg.eps,
                                decay_mul_m,
                                cfg.muon_lr,
                            );
                            slot.row_v = Some(rv_n);
                            (w_n, p_n)
                        } else {
                            // Plain Muon: fold `rms_scale` directly into `lr` -> saves 8 GiB/step HBM copy!
                            fused_muon_post_tensor(
                                master,
                                orth_flat,
                                p,
                                decay_mul_m,
                                cfg.muon_lr * rms_scale,
                            )
                        };
                        slot.master = Some(w_new);
                        slot.m = Some(m_new);
                        gpu_params.insert(name.clone(), p_new);
                        continue;
                    }

                    let master = slot.master.take().expect("gpu master");
                    let dev = master.device();
                    let m = slot
                        .m
                        .take()
                        .unwrap_or_else(|| BurnTensor::<1>::zeros([slot.numel], &dev));
                    let v = slot
                        .v
                        .take()
                        .unwrap_or_else(|| BurnTensor::<1>::zeros([slot.numel], &dev));
                    let (w_new, m_new, v_new, p_new) = match emb_shared {
                        Some((rows, cols, beta))
                            if is_wte && beta < 1.0 && slot.numel == rows.saturating_mul(cols) =>
                        {
                            fused_adamw_wte_projected(
                                master,
                                m,
                                v,
                                g,
                                p,
                                rows,
                                cols,
                                beta,
                                eff_scale,
                                cfg.beta1,
                                one_minus_b1,
                                cfg.beta2,
                                one_minus_b2,
                                step_size,
                                inv_sqrt_bc2,
                                cfg.eps,
                                decay_mul,
                            )
                        }
                        _ => fused_adamw_update_tensor(
                            master,
                            m,
                            v,
                            g,
                            p,
                            eff_scale,
                            cfg.beta1,
                            one_minus_b1,
                            cfg.beta2,
                            one_minus_b2,
                            step_size,
                            inv_sqrt_bc2,
                            cfg.eps,
                            decay_mul,
                        ),
                    };
                    slot.master = Some(w_new);
                    slot.m = Some(m_new);
                    slot.v = Some(v_new);
                    gpu_params.insert(name.clone(), p_new);
                }
                GpuAdamWMode::Blockwise8Bit => {
                    // GPU-resident 8-bit `m`-only Muon / NorMuon (`5.0156 B/param` on FP16/F32 GPUs!)
                    if cfg.mode != HostOptimMode::AdamW
                        && HostAdamW::is_muon_eligible(name, slot.shape_2d)
                    {
                        let (rows, cols) = slot.shape_2d.unwrap();
                        let master = slot.master.take().expect("gpu master");
                        let dev = master.device();
                        let (m_packed, m_scales) = match (slot.mv_packed.take(), slot.mv_scales.take()) {
                            (Some(mp), Some(sc)) => (mp, sc),
                            _ => {
                                let (_, _, mp, sc) = Self::alloc_zero_moments_for_slot(
                                    self.mode, slot.numel, true, &dev,
                                );
                                (mp.expect("m_packed"), sc.expect("m_scales"))
                            }
                        };

                        let mom = cfg.muon_momentum;
                        let one_minus_m = 1.0 - mom;
                        let (mp_new, sc_new, upd_in) = fused_muon_8bit_pre_tensor(
                            m_packed,
                            m_scales,
                            g,
                            eff_scale,
                            mom,
                            one_minus_m,
                        );
                        self.ns_call_count.fetch_add(1, Ordering::Relaxed);
                        let rms_scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
                        let force_fp32_ns5 = matches!(
                            std::env::var("CG_MUON_NS5_FP32").ok().as_deref().map(str::trim),
                            Some("1" | "true" | "TRUE" | "yes" | "on")
                        );
                        let use_mixed_bf16_ns5 = !force_fp32_ns5
                            && p.dtype() == DType::BF16
                            && upd_in.clone().try_into_primitive::<Cube>().is_ok()
                            && native_blas_any_loaded();
                        let orth_raw = if use_mixed_bf16_ns5 {
                            gpu_zeropower_ns5_mixed_f32_dest(
                                upd_in.reshape([rows, cols]),
                                cfg.muon_ns_steps,
                                1e-7,
                            )
                        } else {
                            gpu_zeropower_ns5_f32(
                                upd_in.reshape([rows, cols]),
                                cfg.muon_ns_steps,
                                1e-7,
                            )
                        };
                        let orth_flat = orth_raw.reshape([slot.numel]);
                        let decay_mul_m = if cfg.muon_weight_decay > 0.0 {
                            1.0 - cfg.muon_lr * cfg.muon_weight_decay
                        } else {
                            1.0
                        };
                        let (w_new, p_new) = if cfg.mode == HostOptimMode::NorMuon {
                            let row_v = slot
                                .row_v
                                .take()
                                .unwrap_or_else(|| BurnTensor::<1>::zeros([rows], &dev));
                            let b2 = cfg.muon_norm_beta2;
                            let bc2_row = 1.0 - b2.powi(t);
                            let (w_n, rv_n, p_n) = fused_normuon_post_tensor(
                                master,
                                orth_flat,
                                row_v,
                                p,
                                rows,
                                cols,
                                rms_scale,
                                b2,
                                bc2_row,
                                cfg.eps,
                                decay_mul_m,
                                cfg.muon_lr,
                            );
                            slot.row_v = Some(rv_n);
                            (w_n, p_n)
                        } else {
                            fused_muon_post_tensor(
                                master,
                                orth_flat,
                                p,
                                decay_mul_m,
                                cfg.muon_lr * rms_scale,
                            )
                        };
                        slot.master = Some(w_new);
                        slot.mv_packed = Some(mp_new);
                        slot.mv_scales = Some(sc_new);
                        gpu_params.insert(name.clone(), p_new);
                        continue;
                    }

                    let master = slot.master.take().expect("gpu master");
                    let dev = master.device();
                    let (mv_packed, mv_scales) = match (slot.mv_packed.take(), slot.mv_scales.take()) {
                        (Some(mp), Some(sc)) => (mp, sc),
                        _ => {
                            let (_, _, mp, sc) = Self::alloc_zero_moments_for_slot(
                                self.mode, slot.numel, false, &dev,
                            );
                            (mp.expect("mv_packed"), sc.expect("mv_scales"))
                        }
                    };
                    let (w_new, mv_new, sc_new, p_new) = match emb_shared {
                        Some((rows, cols, beta))
                            if is_wte && beta < 1.0 && slot.numel == rows.saturating_mul(cols) =>
                        {
                            fused_adamw_8bit_wte_projected(
                                master,
                                mv_packed,
                                mv_scales,
                                g,
                                p,
                                rows,
                                cols,
                                beta,
                                eff_scale,
                                cfg.beta1,
                                one_minus_b1,
                                cfg.beta2,
                                one_minus_b2,
                                step_size,
                                inv_sqrt_bc2,
                                cfg.eps,
                                decay_mul,
                            )
                        }
                        _ => fused_adamw_8bit_update_tensor(
                            master,
                            mv_packed,
                            mv_scales,
                            g,
                            p,
                            eff_scale,
                            cfg.beta1,
                            one_minus_b1,
                            cfg.beta2,
                            one_minus_b2,
                            step_size,
                            inv_sqrt_bc2,
                            cfg.eps,
                            decay_mul,
                        ),
                    };
                    slot.master = Some(w_new);
                    slot.mv_packed = Some(mv_new);
                    slot.mv_scales = Some(sc_new);
                    gpu_params.insert(name.clone(), p_new);
                }
                GpuAdamWMode::Bf16Residual8Bit => {
                    // Consumer-GPU `< 12 GiB` VRAM zero-duplication BF16+residual + 8-bit `m`-only
                    // Muon/NorMuon (`3.0156 B/param` total optimizer state on Muon 2D matrices!).
                    if cfg.mode != HostOptimMode::AdamW
                        && HostAdamW::is_muon_eligible(name, slot.shape_2d)
                    {
                        let (rows, cols) = slot.shape_2d.unwrap();
                        let dev = p.device();
                        let (m_packed, m_scales) = match (slot.mv_packed.take(), slot.mv_scales.take()) {
                            (Some(mp), Some(sc)) => (mp, sc),
                            _ => {
                                let (_, _, mp, sc) = Self::alloc_zero_moments_for_slot(
                                    self.mode, slot.numel, true, &dev,
                                );
                                (mp.expect("m_packed"), sc.expect("m_scales"))
                            }
                        };

                        let mom = cfg.muon_momentum;
                        let one_minus_m = 1.0 - mom;
                        let (mp_new, sc_new, upd_in) = fused_muon_8bit_pre_tensor(
                            m_packed,
                            m_scales,
                            g,
                            eff_scale,
                            mom,
                            one_minus_m,
                        );
                        self.ns_call_count.fetch_add(1, Ordering::Relaxed);
                        let rms_scale = 0.2_f32 * (rows.max(cols) as f32).sqrt();
                        let force_fp32_ns5 = matches!(
                            std::env::var("CG_MUON_NS5_FP32").ok().as_deref().map(str::trim),
                            Some("1" | "true" | "TRUE" | "yes" | "on")
                        );
                        let use_mixed_bf16_ns5 = !force_fp32_ns5
                            && p.dtype() == DType::BF16
                            && upd_in.clone().try_into_primitive::<Cube>().is_ok()
                            && native_blas_any_loaded();
                        let orth_raw = if use_mixed_bf16_ns5 {
                            gpu_zeropower_ns5_mixed_f32_dest(
                                upd_in.reshape([rows, cols]),
                                cfg.muon_ns_steps,
                                1e-7,
                            )
                        } else {
                            gpu_zeropower_ns5_f32(
                                upd_in.reshape([rows, cols]),
                                cfg.muon_ns_steps,
                                1e-7,
                            )
                        };
                        let orth_flat = orth_raw.reshape([slot.numel]);
                        let decay_mul_m = if cfg.muon_weight_decay > 0.0 {
                            1.0 - cfg.muon_lr * cfg.muon_weight_decay
                        } else {
                            1.0
                        };

                        if let Some(master_res) = slot.master_res.take() {
                            let (res_new, p_new) = if cfg.mode == HostOptimMode::NorMuon {
                                let row_v = slot
                                    .row_v
                                    .take()
                                    .unwrap_or_else(|| BurnTensor::<1>::zeros([rows], &dev));
                                let b2 = cfg.muon_norm_beta2;
                                let bc2_row = 1.0 - b2.powi(t);
                                let (r_n, rv_n, p_n) = fused_normuon_post_bf16res_tensor(
                                    master_res,
                                    orth_flat,
                                    row_v,
                                    p,
                                    rows,
                                    cols,
                                    rms_scale,
                                    b2,
                                    bc2_row,
                                    cfg.eps,
                                    decay_mul_m,
                                    cfg.muon_lr,
                                );
                                slot.row_v = Some(rv_n);
                                (r_n, p_n)
                            } else {
                                fused_muon_post_bf16res_tensor(
                                    master_res,
                                    orth_flat,
                                    p,
                                    decay_mul_m,
                                    cfg.muon_lr * rms_scale,
                                )
                            };
                            slot.master_res = Some(res_new);
                            slot.mv_packed = Some(mp_new);
                            slot.mv_scales = Some(sc_new);
                            gpu_params.insert(name.clone(), p_new);
                        } else {
                            let master = slot.master.take().expect("gpu master");
                            let (w_new, p_new) = if cfg.mode == HostOptimMode::NorMuon {
                                let row_v = slot
                                    .row_v
                                    .take()
                                    .unwrap_or_else(|| BurnTensor::<1>::zeros([rows], &dev));
                                let b2 = cfg.muon_norm_beta2;
                                let bc2_row = 1.0 - b2.powi(t);
                                let (w_n, rv_n, p_n) = fused_normuon_post_tensor(
                                    master,
                                    orth_flat,
                                    row_v,
                                    p,
                                    rows,
                                    cols,
                                    rms_scale,
                                    b2,
                                    bc2_row,
                                    cfg.eps,
                                    decay_mul_m,
                                    cfg.muon_lr,
                                );
                                slot.row_v = Some(rv_n);
                                (w_n, p_n)
                            } else {
                                fused_muon_post_tensor(
                                    master,
                                    orth_flat,
                                    p,
                                    decay_mul_m,
                                    cfg.muon_lr * rms_scale,
                                )
                            };
                            slot.master = Some(w_new);
                            slot.mv_packed = Some(mp_new);
                            slot.mv_scales = Some(sc_new);
                            gpu_params.insert(name.clone(), p_new);
                        }
                        continue;
                    }

                    let dev = p.device();
                    let (mv_packed, mv_scales) = match (slot.mv_packed.take(), slot.mv_scales.take()) {
                        (Some(mp), Some(sc)) => (mp, sc),
                        _ => {
                            let (_, _, mp, sc) = Self::alloc_zero_moments_for_slot(
                                self.mode, slot.numel, false, &dev,
                            );
                            (mp.expect("mv_packed"), sc.expect("mv_scales"))
                        }
                    };
                    if let Some(master_res) = slot.master_res.take() {
                        let (res_new, mv_new, sc_new, p_new) = match emb_shared {
                            Some((rows, cols, beta))
                                if is_wte
                                    && beta < 1.0
                                    && slot.numel == rows.saturating_mul(cols) =>
                            {
                                fused_adamw_8bit_bf16res_wte_projected(
                                    master_res,
                                    mv_packed,
                                    mv_scales,
                                    g,
                                    p,
                                    rows,
                                    cols,
                                    beta,
                                    eff_scale,
                                    cfg.beta1,
                                    one_minus_b1,
                                    cfg.beta2,
                                    one_minus_b2,
                                    step_size,
                                    inv_sqrt_bc2,
                                    cfg.eps,
                                    decay_mul,
                                )
                            }
                            _ => fused_adamw_8bit_bf16res_update_tensor(
                                master_res,
                                mv_packed,
                                mv_scales,
                                g,
                                p,
                                eff_scale,
                                cfg.beta1,
                                one_minus_b1,
                                cfg.beta2,
                                one_minus_b2,
                                step_size,
                                inv_sqrt_bc2,
                                cfg.eps,
                                decay_mul,
                            ),
                        };
                        slot.master_res = Some(res_new);
                        slot.mv_packed = Some(mv_new);
                        slot.mv_scales = Some(sc_new);
                        gpu_params.insert(name.clone(), p_new);
                    } else {
                        // 1D FP32 control tensor (~0.5 MB total): keep exact FP32 master + 8-bit moments
                        let master = slot.master.take().expect("gpu 1d master");
                        let (w_new, mv_new, sc_new, p_new) = fused_adamw_8bit_update_tensor(
                            master,
                            mv_packed,
                            mv_scales,
                            g,
                            p,
                            eff_scale,
                            cfg.beta1,
                            one_minus_b1,
                            cfg.beta2,
                            one_minus_b2,
                            step_size,
                            inv_sqrt_bc2,
                            cfg.eps,
                            decay_mul,
                        );
                        slot.master = Some(w_new);
                        slot.mv_packed = Some(mv_new);
                        slot.mv_scales = Some(sc_new);
                        gpu_params.insert(name.clone(), p_new);
                    }
                }
            }
        }
        gpu_grads.clear();
    }

    /// Downloads all FP32 master weights from GPU in bounded 512 MiB `Transaction` batches
    /// (called only once per round for delta encoding or checkpoint saving).
    /// For `Bf16Residual8Bit` slots, reconstructs exact FP32 (`<= 1 ULP`) from `(gpu_params[name], master_res)`.
    pub fn export_master_weights(
        &self,
        gpu_params: &BTreeMap<String, BurnTensor<1>>,
    ) -> BTreeMap<String, Vec<f32>> {
        const MAX_TX_BYTES: usize = 512 * 1024 * 1024;
        enum ExportEntry {
            MasterF32(String),
            Bf16Residual(String, usize),
            FrozenBf16Anchor(String, usize),
        }
        let mut out = BTreeMap::new();
        let mut iter = self.slots.iter().peekable();
        while iter.peek().is_some() {
            let mut entries = Vec::new();
            let mut tx = Transaction::default();
            let mut batch_bytes = 0usize;
            while let Some((name, slot)) = iter.next() {
                if let Some(m) = &slot.master {
                    entries.push(ExportEntry::MasterF32(name.clone()));
                    tx = tx.register(m.clone());
                    batch_bytes += slot.numel * 4;
                    if batch_bytes >= MAX_TX_BYTES {
                        break;
                    }
                } else if let Some(res) = &slot.master_res {
                    let p = gpu_params
                        .get(name)
                        .unwrap_or_else(|| panic!("missing gpu_params['{name}'] for bf16res export"));
                    entries.push(ExportEntry::Bf16Residual(name.clone(), slot.numel));
                    tx = tx.register(p.clone());
                    tx = tx.register(res.clone());
                    batch_bytes += slot.numel * 4;
                    if batch_bytes >= MAX_TX_BYTES {
                        break;
                    }
                } else if slot.frozen_exact_master.is_some() {
                    let p = gpu_params
                        .get(name)
                        .unwrap_or_else(|| panic!("missing gpu_params['{name}'] for frozen anchor export"));
                    entries.push(ExportEntry::FrozenBf16Anchor(name.clone(), slot.numel));
                    tx = tx.register(p.clone());
                    batch_bytes += slot.numel * 2;
                    if batch_bytes >= MAX_TX_BYTES {
                        break;
                    }
                }
            }
            let mut datas = tx.execute().into_iter();
            for entry in entries {
                match entry {
                    ExportEntry::MasterF32(name) => {
                        let d = datas.next().expect("master data");
                        out.insert(name, d.try_into_vec::<f32>().expect("gpu master f32"));
                    }
                    ExportEntry::Bf16Residual(name, numel) => {
                        let p_data = datas.next().expect("bf16 param data");
                        let r_data = datas.next().expect("bf16 res data");
                        out.insert(name, decode_bf16_residual_data(&p_data, r_data, numel));
                    }
                    ExportEntry::FrozenBf16Anchor(name, numel) => {
                        let p_data = datas.next().expect("frozen bf16 param data");
                        let slot = &self.slots[&name];
                        let intact = match (p_data.dtype(), slot.frozen_gpu_bytes_fnv64) {
                            (DType::BF16, Some(want)) => fnv64_bytes(p_data.bytes()) == want,
                            (DType::F32, Some(want)) => {
                                let vals = p_data
                                    .clone()
                                    .try_into_vec::<f32>()
                                    .expect("frozen f32 data");
                                fnv64_bf16_from_f32(&vals) == want
                            }
                            _ => false,
                        };
                        if intact {
                            out.insert(
                                name,
                                slot.frozen_exact_master
                                    .as_ref()
                                    .expect("frozen_exact_master")
                                    .clone(),
                            );
                        } else {
                            // Real GPU mutation detected! Export the mutated GPU values so Layer 1
                            // catches and rejects the corruption instead of silently masking it!
                            let mutated: Vec<f32> = match p_data.dtype() {
                                DType::BF16 => {
                                    let b = p_data.bytes();
                                    (0..numel)
                                        .map(|i| bf16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32())
                                        .collect()
                                }
                                _ => p_data.convert::<f32>().try_into_vec::<f32>().unwrap_or_default(),
                            };
                            out.insert(name, mutated);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::open_device;
    use cg_engine::{BackendChoice, PrecisionMode};

    #[test]
    fn blockwise_8bit_adamw_matches_fp32_host_adamw_across_steps_and_wte_projection() {
        let (dev, _) =
            open_device(BackendChoice::Cpu, PrecisionMode::F32, None).expect("cpu device");
        let cfg = HostAdamWConfig {
            lr: 4e-4,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            ..Default::default()
        };
        let mut host = HostAdamW::new(cfg);
        let mut gpu8 = GpuAdamW::with_mode(cfg, GpuAdamWMode::Blockwise8Bit);
        let mut gpu_params = BTreeMap::new();

        // Include odd length (513) + WTE (128 x 32) + wide dynamic range grads
        let shapes: [(&str, usize); 2] = [
            ("core_blocks.0.gate_proj.weight", 513),
            ("embed_tokens.weight", 128 * 32),
        ];
        let mut init_map = BTreeMap::new();
        for (name, n) in shapes {
            let init: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + 11) % 211) as f32 - 105.0) * 0.005)
                .collect();
            host.register(name.into(), init.clone());
            let master = BurnTensor::<1>::from_data(init.as_slice(), &dev);
            gpu_params.insert(name.to_owned(), master.clone());
            gpu8.register(name.into(), master, &dev);
            init_map.insert(name.to_owned(), init);
        }

        let emb_proj = Some((128usize, 32usize, 0.1_f64));
        for step_idx in 0..8usize {
            let mut gpu_grads = BTreeMap::new();
            for (name, n) in shapes {
                let g: Vec<f32> = (0..n)
                    .map(|i| {
                        let base = (((i * 19 + step_idx * 43 + 7) % 199) as f32 - 99.0) * 0.002;
                        // Create realistic multi-order-of-magnitude variance across rows
                        let scale = if i % 17 == 0 { 0.02 } else { 1.0 };
                        base * scale + if name == "embed_tokens.weight" { 0.03 } else { 0.0 }
                    })
                    .collect();
                host.accumulate(name, &g);
                gpu_grads.insert(name.to_owned(), BurnTensor::<1>::from_data(g.as_slice(), &dev));
            }

            let m0 = host.wte_row_mean_f64(128, 32).expect("m0");
            let (h_norm, _) = host.step(1.0);
            host.project_wte_step(&m0, 128, 32, 0.1);

            let (g_norm, non_fin) = gpu8.grad_norm_and_finite(&gpu_grads, 1.0);
            assert!(!non_fin);
            assert!(
                (h_norm - g_norm).abs() < 1e-4 * h_norm.max(1.0),
                "grad norm mismatch: host={h_norm} gpu8={g_norm}"
            );
            gpu8.step(&mut gpu_grads, &mut gpu_params, 1.0, g_norm, emb_proj);
        }

        let exported = gpu8.export_master_weights(&gpu_params);
        for (name, _) in shapes {
            let h_init = &init_map[name];
            let h_end = &host.slots[name].master;
            let g_end = &exported[name];
            let (mut dot, mut nh, mut ng) = (0.0_f64, 0.0_f64, 0.0_f64);
            for ((&w0, &wh), &wg) in h_init.iter().zip(h_end.iter()).zip(g_end.iter()) {
                let dh = f64::from(wh - w0);
                let dg = f64::from(wg - w0);
                dot += dh * dg;
                nh += dh * dh;
                ng += dg * dg;
            }
            let cos = dot / (nh.sqrt() * ng.sqrt() + 1e-18);
            assert!(
                cos > 0.999,
                "8-bit GPU AdamW delta cosine too low on {name}: cos={cos:.6}"
            );
        }
    }

    #[test]
    fn bf16_residual_encode_decode_is_within_one_f32_ulp_across_edge_cases() {
        let mut cases = vec![
            0.0_f32,
            -0.0_f32,
            f32::from_bits(0x0000_0001), // smallest +subnormal
            f32::from_bits(0x8000_0001), // smallest -subnormal
            f32::from_bits(0x0000_7FFF),
            f32::from_bits(0x0000_8000),
            f32::from_bits(0x3F80_0000), // 1.0
            f32::from_bits(0x3F80_7FFF), // +32767
            f32::from_bits(0x3F80_8000), // +32768 even tie -> 1 ULP clamp
            f32::from_bits(0x3F81_8000), // -32768 odd tie -> exact!
            f32::from_bits(0xBF80_8000), // negative even tie -> 1 ULP clamp
            f32::from_bits(0xBF81_8000), // negative odd tie -> exact!
            -1e-7_f32,
            1.2345678e-4_f32,
            -987.6543_f32,
            f32::MAX,
            -f32::MAX,
        ];
        // Dense sweep across realistic weight distribution
        for i in 0..4096usize {
            let x = (((i * 2654435761usize) as u32) as f32 / (u32::MAX as f32) - 0.5) * 4.0;
            cases.push(x);
        }

        let words = encode_bf16_residual_words(&cases);
        for (i, &w) in cases.iter().enumerate() {
            let hi_u = u32::from(bf16::from_f32(w).to_bits()) << 16;
            let word = words[i / 2];
            let r_u16 = if (i & 1) == 0 {
                word & 0xFFFF
            } else {
                (word >> 16) & 0xFFFF
            };
            let recon = decode_bf16_res_cpu(hi_u, r_u16);
            assert!(recon.is_finite(), "non-finite reconstruction for {w:?}");
            let ulp_diff = (w.to_bits() as i64 - recon.to_bits() as i64).unsigned_abs();
            assert!(
                ulp_diff <= 1,
                "expected <= 1 FP32 ULP for {w:?} (0x{:08x}), got {recon:?} (0x{:08x}), diff={ulp_diff}",
                w.to_bits(),
                recon.to_bits()
            );
        }
    }

    #[test]
    fn bf16_residual_8bit_adamw_matches_fp32_host_adamw_across_steps_and_wte_projection() {
        let (dev, _) =
            open_device(BackendChoice::Cpu, PrecisionMode::F32, None).expect("cpu device");
        let cfg = HostAdamWConfig {
            lr: 4e-4,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            ..Default::default()
        };
        let mut host = HostAdamW::new(cfg);
        let mut g_res = GpuAdamW::with_mode(cfg, GpuAdamWMode::Bf16Residual8Bit);
        let mut gpu_params = BTreeMap::new();

        // Mix 2D BF16 odd-length weight, 2D BF16 WTE with shared-mode projection, and 1D FP32 norm!
        let specs: [(&str, usize, bool); 3] = [
            ("core_blocks.0.gate_proj.weight", 513, false),
            ("core_blocks.0.norm1.weight", 64, true),
            ("embed_tokens.weight", 128 * 32, false),
        ];
        let mut init_map = BTreeMap::new();
        for (name, n, is_1d) in specs {
            let init: Vec<f32> = (0..n)
                .map(|i| {
                    if is_1d {
                        1.0 + (((i * 13) % 31) as f32 - 15.0) * 0.003
                    } else {
                        (((i * 37 + 11) % 211) as f32 - 105.0) * 0.005
                    }
                })
                .collect();
            host.register(name.into(), init.clone());
            if is_1d {
                let master = BurnTensor::<1>::from_data(init.as_slice(), &dev);
                gpu_params.insert(name.to_owned(), master.clone());
                g_res.register(name.into(), master, &dev);
            } else {
                let bf_vals: Vec<bf16> = init.iter().map(|&w| bf16::from_f32(w)).collect();
                let p_bf16 = BurnTensor::<1>::from_data(
                    TensorData::new(bf_vals, [n]),
                    (&dev, DType::BF16),
                );
                let res_u32 = upload_bf16_residual_u32(&init, &dev);
                gpu_params.insert(name.to_owned(), p_bf16);
                g_res.register_bf16_residual(name.into(), n, res_u32, &dev);
            }
            init_map.insert(name.to_owned(), init);
        }

        let emb_proj = Some((128usize, 32usize, 0.1_f64));
        for step_idx in 0..8usize {
            let mut gpu_grads = BTreeMap::new();
            for (name, n, _) in specs {
                let g: Vec<f32> = (0..n)
                    .map(|i| {
                        let base = (((i * 19 + step_idx * 43 + 7) % 199) as f32 - 99.0) * 0.002;
                        let scale = if i % 17 == 0 { 0.02 } else { 1.0 };
                        base * scale + if name == "embed_tokens.weight" { 0.03 } else { 0.0 }
                    })
                    .collect();
                host.accumulate(name, &g);
                gpu_grads.insert(name.to_owned(), BurnTensor::<1>::from_data(g.as_slice(), &dev));
            }

            let m0 = host.wte_row_mean_f64(128, 32).expect("m0");
            let (h_norm, _) = host.step(1.0);
            host.project_wte_step(&m0, 128, 32, 0.1);

            let (g_norm, non_fin) = g_res.grad_norm_and_finite(&gpu_grads, 1.0);
            assert!(!non_fin);
            assert!((h_norm - g_norm).abs() < 1e-4 * h_norm.max(1.0));
            g_res.step(&mut gpu_grads, &mut gpu_params, 1.0, g_norm, emb_proj);
        }

        let exported = g_res.export_master_weights(&gpu_params);
        for (name, _, _) in specs {
            let h_init = &init_map[name];
            let h_end = &host.slots[name].master;
            let g_end = &exported[name];
            let (mut dot, mut nh, mut ng) = (0.0_f64, 0.0_f64, 0.0_f64);
            for ((&w0, &wh), &wg) in h_init.iter().zip(h_end.iter()).zip(g_end.iter()) {
                let dh = f64::from(wh - w0);
                let dg = f64::from(wg - w0);
                dot += dh * dg;
                nh += dh * dh;
                ng += dg * dg;
            }
            let cos = dot / (nh.sqrt() * ng.sqrt() + 1e-18);
            assert!(
                cos > 0.999,
                "bf16res 8-bit GPU AdamW delta cosine too low on {name}: cos={cos:.6}"
            );
        }
    }

    #[test]
    fn host_and_gpu_adamw_inactive_expert_active_inactive_active_parity() {
        // Verifies unified inactive-expert policy: active -> inactive (2 steps) -> active produces
        // bitwise-unchanged inactive weights/moments AND exact HostAdamW == GpuAdamW parity!
        let (dev, _) =
            open_device(BackendChoice::Cpu, PrecisionMode::F32, None).expect("cpu device");
        let cfg = HostAdamWConfig {
            lr: 5e-4,
            weight_decay: 0.05,
            grad_clip_norm: 0.0,
            ..Default::default()
        };
        let mut host = HostAdamW::new(cfg);
        let mut gpu = GpuAdamW::with_mode(cfg, GpuAdamWMode::Fp32);
        let mut gpu_params = BTreeMap::new();

        let names = [
            "core_blocks.0.moe.experts.0.gate_proj.weight",
            "core_blocks.0.moe.experts.1.gate_proj.weight",
            "core_blocks.0.moe.router.keys",
            "core_blocks.0.moe.router.load_bias",
        ];
        let mut init_map = BTreeMap::new();
        for (idx, &name) in names.iter().enumerate() {
            let init: Vec<f32> = (0..64)
                .map(|i| ((i as f32) * 0.13 + (idx as f32) * 0.5).sin() * 0.2 + 0.05)
                .collect();
            host.register(name.into(), init.clone());
            let m = BurnTensor::<1>::from_data(init.as_slice(), &dev);
            gpu_params.insert(name.to_owned(), m.clone());
            gpu.register(name.into(), m, &dev);
            init_map.insert(name.to_owned(), init);
        }
        // Verify no-decay on router.keys & load_bias!
        assert!(!HostAdamW::should_decay("core_blocks.0.moe.router.keys"));
        assert!(!HostAdamW::should_decay("core_blocks.0.moe.router.load_bias"));
        assert!(!HostAdamW::should_decay("core_blocks.0.moe.alpha"));

        let g_vec: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.27).cos() * 0.01).collect();
        let mut saved_e1_after_step1 = Vec::new();

        // Step 1: both experts active; Steps 2-3: expert 1 INACTIVE; Step 4: expert 1 REACTIVATES!
        for step_i in 1..=4usize {
            let mut gpu_grads = BTreeMap::new();
            let active_list: &[&str] = if step_i == 2 || step_i == 3 {
                &[
                    "core_blocks.0.moe.experts.0.gate_proj.weight",
                    "core_blocks.0.moe.router.keys",
                    "core_blocks.0.moe.router.load_bias",
                ]
            } else {
                &names
            };
            for &name in active_list {
                host.accumulate(name, &g_vec);
                gpu_grads.insert(
                    name.to_owned(),
                    BurnTensor::<1>::from_data(g_vec.as_slice(), &dev),
                );
            }
            let (h_norm, _) = host.step(1.0);
            let (g_norm, nf) = gpu.grad_norm_and_finite(&gpu_grads, 1.0);
            assert!(!nf);
            assert!((h_norm - g_norm).abs() < 1e-4);
            gpu.step(&mut gpu_grads, &mut gpu_params, 1.0, g_norm, None);

            let g_exp = gpu.export_master_weights(&gpu_params);
            // Selection-only load_bias must NEVER change under AdamW!
            assert_eq!(
                host.slots["core_blocks.0.moe.router.load_bias"].master,
                init_map["core_blocks.0.moe.router.load_bias"]
            );
            assert_eq!(
                g_exp["core_blocks.0.moe.router.load_bias"],
                init_map["core_blocks.0.moe.router.load_bias"]
            );

            if step_i == 1 {
                saved_e1_after_step1 =
                    host.slots["core_blocks.0.moe.experts.1.gate_proj.weight"].master.clone();
            } else if step_i == 2 || step_i == 3 {
                // Expert 1 inactive -> BITWISE UNCHANGED in BOTH HostAdamW and GpuAdamW!
                assert_eq!(
                    host.slots["core_blocks.0.moe.experts.1.gate_proj.weight"].master,
                    saved_e1_after_step1
                );
                assert_eq!(
                    g_exp["core_blocks.0.moe.experts.1.gate_proj.weight"],
                    saved_e1_after_step1
                );
            }
            // Exact Host == GPU parity on every tensor at every step!
            for &name in &names {
                let hw = &host.slots[name].master;
                let gw = &g_exp[name];
                let max_d = hw
                    .iter()
                    .zip(gw.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_d < 1e-6,
                    "Host vs GPU AdamW diverged at step {step_i} on {name}: max_d={max_d}"
                );
            }
        }
    }

    /// Astra #004 Section 3 + `idea_005` Acceptance Gates for GPU-Resident FP32 Muon & NorMuon:
    ///   - Relative Frobenius error <= 5e-4, cosine >= 0.99999 vs HostAdamW FP32 across rectangular,
    ///     nonsymmetric square, rank-1, exact-zero, tiny-norm (1e-13), wide/tall FFN, AND Astra's
    ///     exact singular-mode `[[256,272],[272,289]]/1024` matrix!
    ///   - Inactive expert stays bitwise untouched & reactivates identically;
    ///   - `reset_all_states()` clears `row_v` cleanly (Astra `idea_005` 2x2 reload falsifier!).
    #[test]
    fn gpu_muon_and_normuon_pass_astra_004_gates_vs_host_fp32() {
        let dev = burn::tensor::Device::default();

        for opt_mode in [HostOptimMode::Muon, HostOptimMode::NorMuon] {
            let cfg = HostAdamWConfig {
                mode: opt_mode,
                lr: 1e-3,
                muon_lr: 3e-3,
                muon_momentum: 0.95,
                muon_norm_beta2: 0.95,
                muon_weight_decay: 0.02,
                grad_clip_norm: 0.0,
                ..Default::default()
            };
            let mut host = HostAdamW::new(cfg);
            let mut gpu = GpuAdamW::with_mode(cfg, GpuAdamWMode::Fp32);
            let mut gpu_params = BTreeMap::new();

            let cases: Vec<(&str, (usize, usize), Vec<f32>)> = vec![
                // 1. Astra #004 singular-mode stress matrix [[256,272],[272,289]]/1024 (det=0!)
                (
                    "core_blocks.0.q_proj.weight",
                    (2, 2),
                    vec![256.0 / 1024.0, 272.0 / 1024.0, 272.0 / 1024.0, 289.0 / 1024.0],
                ),
                // 2. Rectangular 4x10 & tall 10x4 + nonsymmetric square 8x8
                (
                    "core_blocks.0.k_proj.weight",
                    (4, 10),
                    (0..40).map(|i| (((i * 11 + 3) % 23) as f32) * 0.05 - 0.55).collect(),
                ),
                (
                    "core_blocks.0.v_proj.weight",
                    (10, 4),
                    (0..40).map(|i| (((i * 7 + 5) % 19) as f32) * 0.06 - 0.50).collect(),
                ),
                (
                    "core_blocks.0.o_proj.weight",
                    (8, 8),
                    (0..64).map(|i| (((i * 13 + 1) % 29) as f32) * 0.04 - 0.56).collect(),
                ),
                // 3. Exact zero & tiny-norm 1e-13 gradients -> must produce ZERO spurious step!
                ("core_blocks.0.gate_proj.weight", (4, 8), vec![0.0_f32; 32]),
                ("core_blocks.0.up_proj.weight", (4, 8), vec![1e-13_f32; 32]),
                // 4. Wide/tall FFN (16x64) & inactive expert & non-Muon control `engram.proj.weight`
                (
                    "core_blocks.0.moe.experts.0.gate_proj.weight",
                    (16, 64),
                    (0..1024).map(|i| ((i as f32) * 0.17).sin() * 0.25).collect(),
                ),
                (
                    "core_blocks.0.moe.experts.1.gate_proj.weight",
                    (16, 64),
                    (0..1024).map(|i| ((i as f32) * 0.23).cos() * 0.25).collect(),
                ),
                (
                    "engram.proj.weight",
                    (8, 4),
                    (0..32).map(|i| (i as f32) * 0.02 - 0.3).collect(),
                ),
            ];

            let mut init_map = BTreeMap::new();
            for (name, shape, _) in &cases {
                let len = shape.0 * shape.1;
                let init: Vec<f32> = (0..len)
                    .map(|i| ((i as f32) * 0.09).sin() * 0.1)
                    .collect();
                host.register_with_shape((*name).into(), init.clone(), Some(*shape));
                let t = BurnTensor::<1>::from_data(init.as_slice(), &dev);
                gpu_params.insert((*name).to_owned(), t.clone());
                gpu.register_with_shape((*name).into(), t, Some(*shape), &dev);
                init_map.insert((*name).to_owned(), init);
            }

            // Run 3 steps: step 1 BOTH experts active, step 2 expert 1 INACTIVE, step 3 expert 1 REACTIVATES!
            let mut e1_after_s1_host = Vec::new();
            let mut e1_after_s1_gpu = Vec::new();
            for step_i in 1..=3usize {
                let mut gpu_grads = BTreeMap::new();
                for (name, _, g_base) in &cases {
                    if *name == "core_blocks.0.moe.experts.1.gate_proj.weight" && step_i == 2 {
                        continue;
                    }
                    let g: Vec<f32> = g_base
                        .iter()
                        .enumerate()
                        .map(|(j, &x)| x * (if step_i == 2 && j % 3 == 0 { 0.7 } else { 1.0 }))
                        .collect();
                    host.accumulate(name, &g);
                    gpu_grads.insert((*name).to_owned(), BurnTensor::<1>::from_data(g.as_slice(), &dev));
                }
                let (_, _) = host.step(1.0);
                let (g_norm, nf) = gpu.grad_norm_and_finite(&gpu_grads, 1.0);
                assert!(!nf);
                gpu.step(&mut gpu_grads, &mut gpu_params, 1.0, g_norm, None);
                if step_i == 1 {
                    e1_after_s1_host = host.slots["core_blocks.0.moe.experts.1.gate_proj.weight"].master.clone();
                    e1_after_s1_gpu = gpu.export_master_weights(&gpu_params)["core_blocks.0.moe.experts.1.gate_proj.weight"].clone();
                } else if step_i == 2 {
                    // Inactive expert 1 MUST stay bitwise identical during step 2!
                    assert_eq!(host.slots["core_blocks.0.moe.experts.1.gate_proj.weight"].master, e1_after_s1_host);
                    assert_eq!(gpu.export_master_weights(&gpu_params)["core_blocks.0.moe.experts.1.gate_proj.weight"], e1_after_s1_gpu);
                }
            }

            // Verify lazy v allocation: Muon-eligible slots must NOT hold unused FP32 Adam v!
            assert!(gpu.slots["core_blocks.0.q_proj.weight"].v.is_none());
            assert!(gpu.slots["engram.proj.weight"].v.is_some());
            assert_eq!(gpu.ns_calls(), host.ns_calls());
            assert!(gpu.ns_calls() > 0);
            let g_exp = gpu.export_master_weights(&gpu_params);

            for (name, _, _) in &cases {
                let hw = &host.slots[*name].master;
                let gw = &g_exp[*name];
                let init = &init_map[*name];
                let mut err_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                let mut got_sq = 0.0_f64;
                for i in 0..hw.len() {
                    let dh = f64::from(hw[i] - init[i]);
                    let dg = f64::from(gw[i] - init[i]);
                    err_sq += (dg - dh) * (dg - dh);
                    ref_sq += dh * dh;
                    got_sq += dg * dg;
                    dot += dg * dh;
                }
                if ref_sq > 1e-12 {
                    let rel = (err_sq / ref_sq).sqrt();
                    let cos = dot / (ref_sq.sqrt() * got_sq.sqrt()).max(1e-18);
                    assert!(
                        rel <= 5e-4 && cos >= 0.99999,
                        "GPU vs Host {opt_mode:?} failed Astra #004 gate on {name}: rel={rel:.3e}, cos={cos:.7}"
                    );
                } else {
                    assert!(err_sq.sqrt() < 1e-6, "Tiny/zero residual mismatch on {name}");
                }
            }
        }

        // Astra idea_005 2x2 reload falsifier on GPU NorMuon!
        let cfg_nm = HostAdamWConfig {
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
        let mut ga = GpuAdamW::with_mode(cfg_nm, GpuAdamWMode::Fp32);
        let mut pa = BTreeMap::new();
        let z0 = BurnTensor::<1>::zeros([4], &dev);
        pa.insert(key.clone(), z0.clone());
        ga.register_with_shape(key.clone(), z0, Some((2, 2)), &dev);
        for _ in 0..16 {
            let mut gg = BTreeMap::new();
            gg.insert(key.clone(), BurnTensor::<1>::from_data([1.0_f32, 0.0, 0.0, 0.0].as_slice(), &dev));
            ga.step(&mut gg, &mut pa, 1.0, 1.0, None);
        }
        // Reset + reload zero master into A, compare against fresh B!
        ga.reset_all_states(&dev);
        assert!(ga.slots[&key].row_v.is_none());
        ga.slots.get_mut(&key).unwrap().master = Some(BurnTensor::<1>::zeros([4], &dev));
        pa.insert(key.clone(), BurnTensor::<1>::zeros([4], &dev));

        let mut gb = GpuAdamW::with_mode(cfg_nm, GpuAdamWMode::Fp32);
        let mut pb = BTreeMap::new();
        pb.insert(key.clone(), BurnTensor::<1>::zeros([4], &dev));
        gb.register_with_shape(key.clone(), BurnTensor::<1>::zeros([4], &dev), Some((2, 2)), &dev);

        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let mut gga = BTreeMap::new();
        let mut ggb = BTreeMap::new();
        gga.insert(key.clone(), BurnTensor::<1>::from_data([inv_s2, 0.0, 0.0, inv_s2].as_slice(), &dev));
        ggb.insert(key.clone(), BurnTensor::<1>::from_data([inv_s2, 0.0, 0.0, inv_s2].as_slice(), &dev));
        ga.step(&mut gga, &mut pa, 1.0, 1.0, None);
        gb.step(&mut ggb, &mut pb, 1.0, 1.0, None);
        let wa = ga.export_master_weights(&pa)[&key].clone();
        let wb = gb.export_master_weights(&pb)[&key].clone();
        let md = wa.iter().zip(wb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert!(md < 1e-6, "GPU NorMuon post-reload row_v leak: md={md:.3e}");
    }

    #[test]
    fn gpu_normuon_8bit_bf16res_matches_fp32_host_and_halves_moment_storage() {
        let dev = burn::tensor::Device::default();

        for opt_mode in [HostOptimMode::Muon, HostOptimMode::NorMuon] {
            let cfg = HostAdamWConfig {
                mode: opt_mode,
                lr: 1e-3,
                muon_lr: 3e-3,
                muon_momentum: 0.95,
                muon_norm_beta2: 0.95,
                muon_weight_decay: 0.02,
                grad_clip_norm: 0.0,
                ..Default::default()
            };
            let mut host = HostAdamW::new(cfg);
            let mut gpu8 = GpuAdamW::with_mode(cfg, GpuAdamWMode::Bf16Residual8Bit);
            let mut gpu_params = BTreeMap::new();

            let cases: Vec<(&str, (usize, usize), Vec<f32>)> = vec![
                (
                    "core_blocks.0.q_proj.weight",
                    (2, 2),
                    vec![256.0 / 1024.0, 272.0 / 1024.0, 272.0 / 1024.0, 289.0 / 1024.0],
                ),
                (
                    "core_blocks.0.k_proj.weight",
                    (16, 64),
                    (0..1024).map(|i| (((i * 17 + 3) % 101) as f32 - 50.0) * 0.008).collect(),
                ),
                (
                    "core_blocks.0.down_proj.weight",
                    (64, 17), // odd total len (1088 -> wait 64*17=1088, let's also add odd 17*19=323!)
                    (0..64 * 17).map(|i| (((i * 29 + 5) % 97) as f32 - 48.0) * 0.007).collect(),
                ),
                (
                    "core_blocks.0.o_proj.weight",
                    (17, 19), // odd non-multiple-of-4 length = 323!
                    (0..323).map(|i| (((i * 13 + 7) % 89) as f32 - 44.0) * 0.009).collect(),
                ),
                ("core_blocks.0.gate_proj.weight", (4, 8), vec![0.0_f32; 32]),
                ("core_blocks.0.up_proj.weight", (4, 8), vec![1e-13_f32; 32]),
                (
                    "core_blocks.0.moe.experts.1.gate_proj.weight",
                    (16, 32),
                    (0..512)
                        .map(|i| (((i * 31 + 11) % 103) as f32 - 51.0) * 0.008)
                        .collect(),
                ),
                (
                    // Exact rank-2 adversarial matrix (`cos(0.23 * i)` has 14 zero singular values
                    // amplified ~484x by NS5): verify symmetric uniform INT8 still beats >= 0.985!
                    "core_blocks.0.moe.experts.2.up_proj.weight",
                    (16, 32),
                    (0..512).map(|i| ((i as f32) * 0.23).cos() * 0.25).collect(),
                ),
                (
                    "engram.proj.weight",
                    (8, 4),
                    (0..32).map(|i| (i as f32) * 0.02 - 0.3).collect(),
                ),
            ];

            let mut init_map = BTreeMap::new();
            for (name, shape, _) in &cases {
                let len = shape.0 * shape.1;
                let init: Vec<f32> = (0..len)
                    .map(|i| ((i as f32) * 0.09).sin() * 0.1)
                    .collect();
                host.register_with_shape((*name).into(), init.clone(), Some(*shape));
                let bf_vals: Vec<bf16> = init.iter().map(|&w| bf16::from_f32(w)).collect();
                let res_w = encode_bf16_residual_words(&init);
                let p_t =
                    BurnTensor::<1>::from_data(TensorData::new(bf_vals, [len]), (&dev, DType::BF16));
                let res_t = BurnTensor::<1, Int>::from_data(
                    TensorData::new(res_w, [len.div_ceil(2)]),
                    (&dev, DType::U32),
                );
                gpu_params.insert((*name).to_owned(), p_t);
                gpu8.register_bf16_residual_with_shape((*name).into(), len, res_t, Some(*shape), &dev);
                init_map.insert((*name).to_owned(), init);
            }

            // Lazy moment allocation: ZERO moment buffers before first `step()`!
            assert!(gpu8.slots["core_blocks.0.k_proj.weight"].mv_packed.is_none());
            assert!(gpu8.slots["core_blocks.0.k_proj.weight"].master.is_none());
            assert!(gpu8.slots["core_blocks.0.k_proj.weight"].master_res.is_some());
            assert_eq!(
                gpu8.label(),
                if opt_mode == HostOptimMode::NorMuon {
                    "gpu-normuon-8bit-bf16res"
                } else {
                    "gpu-muon-8bit-bf16res"
                }
            );

            // 3 steps including inactive expert step 2 + reactivation step 3!
            let mut e1_after_s1 = Vec::new();
            for step_i in 1..=3usize {
                let mut gpu_grads = BTreeMap::new();
                for (name, _, g_base) in &cases {
                    if *name == "core_blocks.0.moe.experts.1.gate_proj.weight" && step_i == 2 {
                        continue;
                    }
                    let g: Vec<f32> = g_base
                        .iter()
                        .enumerate()
                        .map(|(j, &x)| x * (if step_i == 2 && j % 3 == 0 { 0.7 } else { 1.0 }))
                        .collect();
                    host.accumulate(name, &g);
                    gpu_grads.insert(
                        (*name).to_owned(),
                        BurnTensor::<1>::from_data(g.as_slice(), &dev),
                    );
                }
                let (_, _) = host.step(1.0);
                let (g_norm, nf) = gpu8.grad_norm_and_finite(&gpu_grads, 1.0);
                assert!(!nf);
                gpu8.step(&mut gpu_grads, &mut gpu_params, 1.0, g_norm, None);
                if step_i == 1 {
                    // Verify EXACT 1.0 B/param (`numel.div_ceil(4)`) moment storage on Muon-eligible 2D slots
                    // vs full 2.0 B/param (`numel.div_ceil(2)`) on AdamW fallback `engram.proj.weight`!
                    assert_eq!(
                        gpu8.slots["core_blocks.0.k_proj.weight"]
                            .mv_packed
                            .as_ref()
                            .unwrap()
                            .dims()[0],
                        1024usize.div_ceil(4)
                    );
                    assert_eq!(
                        gpu8.slots["core_blocks.0.o_proj.weight"]
                            .mv_packed
                            .as_ref()
                            .unwrap()
                            .dims()[0],
                        323usize.div_ceil(4)
                    );
                    assert_eq!(
                        gpu8.slots["engram.proj.weight"]
                            .mv_packed
                            .as_ref()
                            .unwrap()
                            .dims()[0],
                        32usize.div_ceil(2)
                    );
                    e1_after_s1 = gpu8.export_master_weights(&gpu_params)
                        ["core_blocks.0.moe.experts.1.gate_proj.weight"]
                        .clone();
                } else if step_i == 2 {
                    assert_eq!(
                        gpu8.export_master_weights(&gpu_params)
                            ["core_blocks.0.moe.experts.1.gate_proj.weight"],
                        e1_after_s1
                    );
                }
            }

            let g_exp = gpu8.export_master_weights(&gpu_params);
            for (name, _, _) in &cases {
                let hw = &host.slots[*name].master;
                let gw = &g_exp[*name];
                let init = &init_map[*name];
                let mut err_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                let mut dot = 0.0_f64;
                let mut got_sq = 0.0_f64;
                for i in 0..hw.len() {
                    let dh = f64::from(hw[i] - init[i]);
                    let dg = f64::from(gw[i] - init[i]);
                    err_sq += (dg - dh) * (dg - dh);
                    ref_sq += dh * dh;
                    got_sq += dg * dg;
                    dot += dg * dh;
                }
                if ref_sq > 1e-12 {
                    let cos = dot / (ref_sq.sqrt() * got_sq.sqrt()).max(1e-18);
                    // Both `experts.2.up_proj` (rank-2 16x32) and `q_proj` (exact rank-1 2x2:
                    // `256*289 == 272*272`) amplify INT8/GPU rounding ~485x through NS5; Astra #011
                    // specifies `cos >= 0.985` for low-rank stress vs `>= 0.995` for full-rank!
                    let min_cos = if *name == "core_blocks.0.moe.experts.2.up_proj.weight"
                        || *name == "core_blocks.0.q_proj.weight"
                    {
                        0.985
                    } else {
                        0.995
                    };
                    assert!(
                        cos >= min_cos,
                        "8-bit BF16-res {opt_mode:?} diverged from FP32 Host on {name}: cos={cos:.6} (want >= {min_cos})"
                    );
                } else {
                    assert!(err_sq.sqrt() < 1e-5, "Tiny/zero residual mismatch on {name}");
                }
            }
        }
    }

    #[test]
    fn idea021_frozen_bf16_anchor_midpoint_zero_drift_and_real_mutation_detection() {
        let dev = burn::tensor::Device::default();
        let cfg = HostAdamWConfig {
            mode: HostOptimMode::NorMuon,
            ..Default::default()
        };
        let mut gpu = GpuAdamW::with_mode(cfg, GpuAdamWMode::Bf16Residual8Bit);
        let mut gpu_params = BTreeMap::new();

        // Astra `idea_021` exact midpoint counterexample: +0x3f808000 (even lane) & -0x3f808000 (odd lane)
        let pos_mid = f32::from_bits(0x3f80_8000);
        let neg_mid = f32::from_bits(0xbf80_8000);
        let exact_src = vec![pos_mid, neg_mid, 1.0_f32, -0.5_f32];
        let key = "core_blocks.0.q_proj.weight";
        let bf_vals: Vec<bf16> = exact_src.iter().map(|&w| bf16::from_f32(w)).collect();
        gpu_params.insert(
            key.to_owned(),
            BurnTensor::<1>::from_data(TensorData::new(bf_vals.clone(), [4]), (&dev, DType::BF16)),
        );
        gpu.register_frozen_bf16_anchor(key.into(), exact_src.clone(), Some((2, 2)));
        assert!(gpu.slots[key].master_res.is_none());
        assert!(gpu.slots[key].mv_packed.is_none());

        // 0-step export MUST match exact_src bit-for-bit (exact 0.0 delta, zero +32768 clamp drift!)
        let exp0 = gpu.export_master_weights(&gpu_params);
        assert_eq!(exp0[key], exact_src);

        // Deliberate 1-ULP GPU BF16 mutation MUST be detected and surfaced (NOT silently zeroed!)
        let mut mutated_bf = bf_vals;
        mutated_bf[2] = bf16::from_bits(mutated_bf[2].to_bits() + 1);
        gpu_params.insert(
            key.to_owned(),
            BurnTensor::<1>::from_data(TensorData::new(mutated_bf, [4]), (&dev, DType::BF16)),
        );
        let exp_mut = gpu.export_master_weights(&gpu_params);
        assert_ne!(
            exp_mut[key], exact_src,
            "1-ULP frozen GPU mutation must surface to Layer-1 verification!"
        );
    }
}
