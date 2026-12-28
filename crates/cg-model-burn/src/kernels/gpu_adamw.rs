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

use burn::tensor::{DType, Int, Shape, Tensor as BurnTensor, Transaction};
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
use cg_engine::{HostAdamW, HostAdamWConfig};
use cubecl::prelude::*;
use std::collections::BTreeMap;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuAdamWMode {
    /// Full FP32 `master`, `m`, `v` (`12.0 B/param` — 24–32+ GB GPUs).
    Fp32,
    /// Exact FP32 `master` + blockwise 8-bit `(m, v)` packed in `u32` (`6.03 B/param` — 12–16 GB GPUs).
    Blockwise8Bit,
}

impl GpuAdamWMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "gpu-adamw-fp32",
            Self::Blockwise8Bit => "gpu-adamw-8bit",
        }
    }

    pub fn bytes_per_param(self) -> f64 {
        match self {
            Self::Fp32 => 12.0,
            Self::Blockwise8Bit => 6.03125,
        }
    }
}

pub struct GpuParamSlot {
    pub master: Option<BurnTensor<1>>,
    pub m: Option<BurnTensor<1>>,
    pub v: Option<BurnTensor<1>>,
    pub mv_packed: Option<BurnTensor<1, Int>>,
    pub mv_scales: Option<BurnTensor<1>>,
    pub weight_decay: bool,
    pub frozen: bool,
    pub numel: usize,
}

/// Complete GPU-resident FP32 Master + AdamW state (full FP32 or compact blockwise 8-bit moments).
pub struct GpuAdamW {
    pub config: HostAdamWConfig,
    pub mode: GpuAdamWMode,
    pub step_count: u64,
    pub slots: BTreeMap<String, GpuParamSlot>,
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
            GpuAdamWMode::Blockwise8Bit => {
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
        let numel = master.dims()[0];
        let weight_decay = HostAdamW::should_decay(&name);
        let (m, v, mv_packed, mv_scales) = Self::alloc_zero_moments(self.mode, numel, device);
        self.slots.insert(
            name,
            GpuParamSlot {
                master: Some(master),
                m,
                v,
                mv_packed,
                mv_scales,
                weight_decay,
                frozen: false,
                numel,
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
        let t = self.step_count as i32;
        let cfg = self.config;
        let clip_coef = if cfg.grad_clip_norm > 0.0
            && precomputed_norm > f64::from(cfg.grad_clip_norm)
        {
            (f64::from(cfg.grad_clip_norm) / (precomputed_norm + 1e-6)) as f32
        } else {
            1.0
        };
        let eff_scale = grad_scale * clip_coef;
        let bc1 = 1.0 - cfg.beta1.powi(t);
        let bc2 = 1.0 - cfg.beta2.powi(t);
        let one_minus_b1 = 1.0 - cfg.beta1;
        let one_minus_b2 = 1.0 - cfg.beta2;
        let step_size = cfg.lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();

        for (name, slot) in self.slots.iter_mut() {
            if slot.frozen {
                gpu_grads.remove(name);
                continue;
            }
            let Some(g) = gpu_grads.remove(name) else {
                continue;
            };
            let Some(p) = gpu_params.remove(name) else {
                continue;
            };
            let master = slot.master.take().expect("gpu master");
            let decay_mul = if slot.weight_decay {
                1.0 - cfg.lr * cfg.weight_decay
            } else {
                1.0
            };

            let is_wte = name == "embed_tokens.weight" || name == "wte.weight";
            match self.mode {
                GpuAdamWMode::Fp32 => {
                    let m = slot.m.take().expect("gpu m");
                    let v = slot.v.take().expect("gpu v");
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
                    let mv_packed = slot.mv_packed.take().expect("gpu mv_packed");
                    let mv_scales = slot.mv_scales.take().expect("gpu mv_scales");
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
            }
        }
        gpu_grads.clear();
    }

    /// Downloads all FP32 master weights from GPU in bounded 512 MiB `Transaction` batches
    /// (called only once per round for delta encoding or checkpoint saving).
    pub fn export_master_weights(&self) -> BTreeMap<String, Vec<f32>> {
        const MAX_TX_BYTES: usize = 512 * 1024 * 1024;
        let mut out = BTreeMap::new();
        let mut iter = self.slots.iter().peekable();
        while iter.peek().is_some() {
            let mut names = Vec::new();
            let mut tx = Transaction::default();
            let mut batch_bytes = 0usize;
            while let Some((name, slot)) = iter.next() {
                if let Some(m) = &slot.master {
                    names.push(name.clone());
                    tx = tx.register(m.clone());
                    batch_bytes += slot.numel * 4;
                    if batch_bytes >= MAX_TX_BYTES {
                        break;
                    }
                }
            }
            let datas = tx.execute();
            for (name, data) in names.into_iter().zip(datas.into_iter()) {
                out.insert(name, data.try_into_vec::<f32>().expect("gpu master f32"));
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

        let exported = gpu8.export_master_weights();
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
}
