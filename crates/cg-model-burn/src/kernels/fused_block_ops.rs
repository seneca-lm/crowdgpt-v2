//! Kernel #4: Fused CubeCL Block Ops (RMSNorm, SwiGLU, Interleaved RoPE, 2D Manual Linear).
//!
//! Compiles from ONE Rust `#[cube]` source across CUDA, ROCm/HIP, Vulkan/SPIR-V, and Metal.
//! Eliminates 100% of Burn Autodiff overhead inside ALL 28 Transformer & DeltaNet blocks:
//! - `fused_rmsnorm_fwd` / `fused_rmsnorm_bwd`: replaces ~18 unfused FP32 Burn ops per norm.
//! - `fused_swiglu_fwd` / `fused_swiglu_bwd`: replaces ~12 unfused FP32 Burn ops + 64 MB FP32 casts.
//! - `fused_rope`: replaces ~25 unfused narrow/cat/mul/add ops (same kernel for fwd & bwd via sign).
//! - `linear_2d_fwd` / `linear_2d_bwd`: pure 2D Tensor-Core GEMMs (no 3D batched dW + sum_dim(0)).
//!
//! Portability verified: <= 5 storage buffers per kernel, <= 1 KB shared memory.

use burn::tensor::{DType, Shape, Tensor as BurnTensor, activation::sigmoid};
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
use cubecl::prelude::*;

type CubeHandleContainer =
    HandleContainer<<<CubeBackend as FusionBackend>::FusionRuntime as FusionRuntime>::FusionHandle>;

const NORM_BLOCK: u32 = 256;

/// Splits a 1D grid of `total` cubes into `(gx, gy)` with `gx <= 32768` and `gy <= 32768`,
/// staying strictly within WebGPU / Vulkan / Metal's `65535` per-dimension dispatch limit.
#[inline]
fn grid_2d(total: usize) -> CubeCount {
    let max_x: usize = 32768;
    if total <= max_x {
        CubeCount::Static(total.max(1) as u32, 1, 1)
    } else {
        let gy = (total + max_x - 1) / max_x;
        CubeCount::Static(max_x as u32, gy as u32, 1)
    }
}

#[inline]
pub fn cast_to<const D: usize>(t: BurnTensor<D>, dtype: DType) -> BurnTensor<D> {
    if t.dtype() == dtype { t } else { t.cast(dtype) }
}

// ============================================================================
// 1. Fused RMSNorm Forward + Backward (4 buffers fwd, 5 + 4 buffers bwd, 1 KB SMEM)
// ============================================================================

#[cube(launch)]
fn rmsnorm_fwd_kernel<E: Float>(
    x: &Tensor<f32>,         // [N, D]
    gain: &Tensor<f32>,      // [D]
    y_out: &mut Tensor<E>,   // [N, D] in compute_dtype (or f32)
    inv_rms: &mut Tensor<f32>, // [N]
    eps: f32,
    #[comptime] block_size: u32,
    #[define(E)] _dtype: ElemType,
) {
    let row = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_rows = x.shape(0);
    if row >= n_rows {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let bs_rt = CUBE_DIM_X as usize;
    let bs_ct = block_size as usize;
    let d_len = x.shape(1);
    let base = row * d_len;

    let mut s_sum = Shared::<[f32]>::new_slice(bs_ct);
    let zero = f32::new(0.0_f32);
    let mut acc = zero;

    let mut c = tid;
    while c < d_len {
        let v = x[base + c];
        acc = acc + v * v;
        c += bs_rt;
    }
    s_sum[tid] = acc;
    sync_cube();

    let mut stride = bs_rt / 2usize;
    while stride > 0 {
        if tid < stride {
            s_sum[tid] = s_sum[tid] + s_sum[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    let mean_sq = s_sum[0] / f32::cast_from(d_len as u32);
    let inv = f32::new(1.0_f32) / (mean_sq + eps).sqrt();
    if tid == 0 {
        inv_rms[row] = inv;
    }

    let mut col = tid;
    while col < d_len {
        let y = x[base + col] * inv * gain[col];
        y_out[base + col] = E::cast_from(y);
        col += bs_rt;
    }
}

#[cube(launch)]
fn rmsnorm_bwd_dx_kernel<E: Float>(
    dy: &Tensor<E>,        // [N, D]
    x: &Tensor<f32>,       // [N, D]
    inv_rms: &Tensor<f32>, // [N]
    gain: &Tensor<f32>,    // [D]
    dx: &mut Tensor<f32>,  // [N, D]
    #[comptime] block_size: u32,
    #[define(E)] _dtype: ElemType,
) {
    let row = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_rows = x.shape(0);
    if row >= n_rows {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let bs_rt = CUBE_DIM_X as usize;
    let bs_ct = block_size as usize;
    let d_len = x.shape(1);
    let base = row * d_len;

    let mut s_dot = Shared::<[f32]>::new_slice(bs_ct);
    let mut acc = f32::new(0.0_f32);

    let mut c = tid;
    while c < d_len {
        let g = gain[c];
        let dy_v = f32::cast_from(dy[base + c]);
        acc = acc + dy_v * g * x[base + c];
        c += bs_rt;
    }
    s_dot[tid] = acc;
    sync_cube();

    let mut stride = bs_rt / 2usize;
    while stride > 0 {
        if tid < stride {
            s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    let inv = inv_rms[row];
    let scale = (s_dot[0] / f32::cast_from(d_len as u32)) * inv * inv;

    let mut col = tid;
    while col < d_len {
        let dy_v = f32::cast_from(dy[base + col]);
        dx[base + col] = inv * (dy_v * gain[col] - x[base + col] * scale);
        col += bs_rt;
    }
}

/// Coalesced 2D-tiled reduction across `N` rows for `d_gain[d] = sum_r (dy[r, d] * x[r, d] * inv[r])`.
/// Each cube owns 32 consecutive columns (`col = tid % 32`, `ry = tid / 32` in `0..8`).
/// Buffers: 3 in + 1 out = 4 (<= 8). Shared memory: 1 KB.
#[cube(launch)]
fn rmsnorm_bwd_dgain_kernel<E: Float>(
    dy: &Tensor<E>,         // [N, D]
    x: &Tensor<f32>,        // [N, D]
    inv_rms: &Tensor<f32>,  // [N]
    d_gain: &mut Tensor<f32>, // [D]
    #[define(E)] _dtype: ElemType,
) {
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let tid = UNIT_POS_X as usize;
    let col = tid % 32usize;
    let ry = tid / 32usize; // 0..8
    let d_idx = d_base + col;

    let n_rows = x.shape(0);
    let d_len = x.shape(1);

    let mut s_acc = Shared::<[f32]>::new_slice(256usize); // 8 * 32

    let mut acc = f32::new(0.0_f32);
    if d_idx < d_len {
        let mut r = ry;
        while r < n_rows {
            let idx = r * d_len + d_idx;
            acc = acc + f32::cast_from(dy[idx]) * x[idx] * inv_rms[r];
            r += 8usize;
        }
    }
    s_acc[ry * 32usize + col] = acc;
    sync_cube();

    if ry == 0 && d_idx < d_len {
        let mut sum = f32::new(0.0_f32);
        for k in 0..8usize {
            sum = sum + s_acc[k * 32usize + col];
        }
        d_gain[d_idx] = sum;
    }
}

// ============================================================================
// 2. Fused SwiGLU Forward + Backward (3 buffers fwd, 5 buffers bwd, 0 SMEM)
// ============================================================================

#[cube(launch)]
fn swiglu_fwd_kernel<E: Float>(
    gate: &Tensor<E>,
    up: &Tensor<E>,
    out: &mut Tensor<E>,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let total = gate.len();
    if idx < total {
        let g = f32::cast_from(gate[idx]);
        let u = f32::cast_from(up[idx]);
        let one = f32::new(1.0_f32);
        let s = one / (one + (f32::new(0.0_f32) - g).exp());
        out[idx] = E::cast_from(g * s * u);
    }
}

#[cube(launch)]
fn swiglu_bwd_kernel<E: Float>(
    gate: &Tensor<E>,
    up: &Tensor<E>,
    d_act: &Tensor<E>,
    d_gate: &mut Tensor<E>,
    d_up: &mut Tensor<E>,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let total = gate.len();
    if idx < total {
        let g = f32::cast_from(gate[idx]);
        let u = f32::cast_from(up[idx]);
        let da = f32::cast_from(d_act[idx]);
        let one = f32::new(1.0_f32);
        let s = one / (one + (f32::new(0.0_f32) - g).exp());
        let silu_g = g * s;
        let d_silu = s * (one + g * (one - s));
        d_up[idx] = E::cast_from(da * silu_g);
        d_gate[idx] = E::cast_from(da * u * d_silu);
    }
}

// ============================================================================
// 3. Fused Interleaved RoPE (Forward: sign = +1.0, Backward: sign = -1.0)
// ============================================================================

#[cube(launch)]
fn interleaved_rope_kernel<E: Float>(
    x: &Tensor<E>,       // [BH, T, H]
    cos: &Tensor<f32>,   // [T, H/2]
    sin: &Tensor<f32>,   // [T, H/2]
    out: &mut Tensor<E>, // [BH, T, H]
    inv_sign: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let pair_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bh = x.shape(0);
    let seq_len = x.shape(1);
    let hd = x.shape(2);
    let half = hd / 2usize;
    let total_pairs = bh * seq_len * half;

    if pair_idx < total_pairs {
        let j = pair_idx % half;
        let rem = pair_idx / half;
        let t = rem % seq_len;
        let base = pair_idx * 2usize;

        let x0 = f32::cast_from(x[base]);
        let x1 = f32::cast_from(x[base + 1usize]);
        let cs_idx = t * half + j;
        let c = cos[cs_idx];
        let s = sin[cs_idx] * inv_sign;

        out[base] = E::cast_from(x0 * c - x1 * s);
        out[base + 1usize] = E::cast_from(x0 * s + x1 * c);
    }
}

// ============================================================================
// Burn Fusion CustomOp Dispatch Wrappers + CPU Fallbacks
// ============================================================================

/// Fused RMSNorm Forward on `[N, D]` FP32 input -> `(y [N, D] in out_dtype, inv_rms [N] f32)`.
pub fn fused_rmsnorm_fwd(
    x_2d: BurnTensor<2>,
    gain: BurnTensor<1>,
    eps: f32,
    out_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<1>) {
    let [n, d] = x_2d.dims();
    let x32 = cast_to(x_2d, DType::F32);
    let g32 = cast_to(gain, DType::F32);

    if let (Ok(x_ft), Ok(g_ft)) = (
        x32.clone().try_into_primitive::<Cube>(),
        g32.clone().try_into_primitive::<Cube>(),
    ) {
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let x_ir = x_ft.into_ir();
        let g_ir = g_ft.into_ir();

        let y_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), out_dtype);
        let inv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n]), DType::F32);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_rmsnorm_fwd",
            &[x_ir.clone(), g_ir.clone()],
            &[y_ir.clone(), inv_ir.clone()],
        ));
        let y_id = y_ir.id;
        let inv_id = inv_ir.id;

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = x_c.client.clone();
                let c_dev = x_c.device.clone();

                let y_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([n, d]), out_dtype);
                let inv_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n]), DType::F32);

                rmsnorm_fwd_kernel::launch(
                    &c_client,
                    grid_2d(n),
                    CubeDim::new_1d(NORM_BLOCK),
                    x_c.into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    y_c.clone().into_tensor_arg(),
                    inv_c.clone().into_tensor_arg(),
                    eps,
                    NORM_BLOCK,
                    dtype_to_storage_type(out_dtype),
                );

                handles.register_float_tensor::<CubeBackend>(&y_id, y_c);
                handles.register_float_tensor::<CubeBackend>(&inv_id, inv_c);
                Ok(())
            }),
        );

        let inv_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let y_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (y_t, inv_t);
    }

    // Exact CPU fallback
    let inv = x32
        .clone()
        .mul(x32.clone())
        .mean_dim(1)
        .add_scalar(eps)
        .sqrt()
        .recip(); // [N, 1]
    let y = x32.mul(inv.clone()).mul(g32.reshape([1, d]));
    (cast_to(y, out_dtype), inv.reshape([n]))
}

/// Fused RMSNorm Backward: `(dy [N, D] in E, x [N, D] f32, inv_rms [N] f32, gain [D] f32)`
/// -> `(dx [N, D] f32, d_gain [D] f32)`.
pub fn fused_rmsnorm_bwd(
    dy_2d: BurnTensor<2>,
    x_2d: BurnTensor<2>,
    inv_rms: BurnTensor<1>,
    gain: BurnTensor<1>,
) -> (BurnTensor<2>, BurnTensor<1>) {
    let [n, d] = x_2d.dims();
    let dy_dt = dy_2d.dtype();
    let x32 = cast_to(x_2d, DType::F32);
    let g32 = cast_to(gain, DType::F32);

    if let (Ok(dy_ft), Ok(x_ft), Ok(inv_ft), Ok(g_ft)) = (
        dy_2d.clone().try_into_primitive::<Cube>(),
        x32.clone().try_into_primitive::<Cube>(),
        inv_rms.clone().try_into_primitive::<Cube>(),
        g32.clone().try_into_primitive::<Cube>(),
    ) {
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let dy_ir = dy_ft.into_ir();
        let x_ir = x_ft.into_ir();
        let inv_ir = inv_ft.into_ir();
        let g_ir = g_ft.into_ir();

        let dx_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), DType::F32);
        let dg_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([d]), DType::F32);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_rmsnorm_bwd",
            &[dy_ir.clone(), x_ir.clone(), inv_ir.clone(), g_ir.clone()],
            &[dx_ir.clone(), dg_ir.clone()],
        ));
        let dx_id = dx_ir.id;
        let dg_id = dg_ir.id;

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let dy_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dy_ir));
                let x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let inv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&inv_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));

                let c_client = x_c.client.clone();
                let c_dev = x_c.device.clone();

                let dx_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([n, d]), DType::F32);
                let dg_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([d]), DType::F32);

                rmsnorm_bwd_dx_kernel::launch(
                    &c_client,
                    grid_2d(n),
                    CubeDim::new_1d(NORM_BLOCK),
                    dy_c.clone().into_tensor_arg(),
                    x_c.clone().into_tensor_arg(),
                    inv_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    dx_c.clone().into_tensor_arg(),
                    NORM_BLOCK,
                    dtype_to_storage_type(dy_dt),
                );

                let d_blocks = ((d + 31) / 32) as u32;
                rmsnorm_bwd_dgain_kernel::launch(
                    &c_client,
                    CubeCount::Static(d_blocks, 1, 1),
                    CubeDim::new_1d(256),
                    dy_c.into_tensor_arg(),
                    x_c.into_tensor_arg(),
                    inv_c.into_tensor_arg(),
                    dg_c.clone().into_tensor_arg(),
                    dtype_to_storage_type(dy_dt),
                );

                handles.register_float_tensor::<CubeBackend>(&dx_id, dx_c);
                handles.register_float_tensor::<CubeBackend>(&dg_id, dg_c);
                Ok(())
            }),
        );

        let dg_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dx_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (dx_t, dg_t);
    }

    // Exact CPU fallback
    let dy32 = cast_to(dy_2d, DType::F32);
    let inv2 = inv_rms.reshape([n, 1]);
    let d_gain = dy32
        .clone()
        .mul(x32.clone())
        .mul(inv2.clone())
        .sum_dim(0)
        .reshape([d]);
    let dy_g = dy32.mul(g32.reshape([1, d]));
    let dot = dy_g.clone().mul(x32.clone()).mean_dim(1); // [N, 1]
    let dx = inv2.clone().mul(dy_g.sub(x32.mul(dot).mul(inv2.clone().mul(inv2))));
    (dx, d_gain)
}

/// Fused SwiGLU Forward: `silu(gate) * up` in compute_dtype (FP32 internal).
pub fn fused_swiglu_fwd(gate: BurnTensor<2>, up: BurnTensor<2>) -> BurnTensor<2> {
    let [n, m] = gate.dims();
    let dt = gate.dtype();

    if let (Ok(g_ft), Ok(u_ft)) = (
        gate.clone().try_into_primitive::<Cube>(),
        up.clone().try_into_primitive::<Cube>(),
    ) {
        let client = g_ft.client.clone();
        let stream = StreamId::current();
        let g_ir = g_ft.into_ir();
        let u_ir = u_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, m]), dt);
        let out_id = out_ir.id;

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_swiglu_fwd",
            &[g_ir.clone(), u_ir.clone()],
            &[out_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let u_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&u_ir));
                let c_client = g_c.client.clone();
                let c_dev = g_c.device.clone();

                let out_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n, m]), dt);
                let blocks = ((n * m) + 255) / 256;
                swiglu_fwd_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    g_c.into_tensor_arg(),
                    u_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
    }

    let g32 = cast_to(gate, DType::F32);
    let u32 = cast_to(up, DType::F32);
    let s = sigmoid(g32.clone());
    cast_to(g32.mul(s).mul(u32), dt)
}

/// Fused SwiGLU Backward: `(gate, up, d_act)` -> `(d_gate, d_up)` in compute_dtype (FP32 internal).
pub fn fused_swiglu_bwd(
    gate: BurnTensor<2>,
    up: BurnTensor<2>,
    d_act: BurnTensor<2>,
) -> (BurnTensor<2>, BurnTensor<2>) {
    let [n, m] = gate.dims();
    let dt = gate.dtype();

    if let (Ok(g_ft), Ok(u_ft), Ok(da_ft)) = (
        gate.clone().try_into_primitive::<Cube>(),
        up.clone().try_into_primitive::<Cube>(),
        d_act.clone().try_into_primitive::<Cube>(),
    ) {
        let client = g_ft.client.clone();
        let stream = StreamId::current();
        let g_ir = g_ft.into_ir();
        let u_ir = u_ft.into_ir();
        let da_ir = da_ft.into_ir();
        let dg_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, m]), dt);
        let du_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, m]), dt);
        let dg_id = dg_ir.id;
        let du_id = du_ir.id;

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_swiglu_bwd",
            &[g_ir.clone(), u_ir.clone(), da_ir.clone()],
            &[dg_ir, du_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let u_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&u_ir));
                let da_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&da_ir));
                let c_client = g_c.client.clone();
                let c_dev = g_c.device.clone();

                let dg_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([n, m]), dt);
                let du_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n, m]), dt);
                let blocks = ((n * m) + 255) / 256;
                swiglu_bwd_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    g_c.into_tensor_arg(),
                    u_c.into_tensor_arg(),
                    da_c.into_tensor_arg(),
                    dg_c.clone().into_tensor_arg(),
                    du_c.clone().into_tensor_arg(),
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&dg_id, dg_c);
                handles.register_float_tensor::<CubeBackend>(&du_id, du_c);
                Ok(())
            }),
        );
        let du_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dg_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (dg_t, du_t);
    }

    let g32 = cast_to(gate, DType::F32);
    let u32 = cast_to(up, DType::F32);
    let da32 = cast_to(d_act, DType::F32);
    let s = sigmoid(g32.clone());
    let silu_g = g32.clone().mul(s.clone());
    let one_minus_s = s.clone().neg().add_scalar(1.0);
    let d_silu = s.mul(g32.mul(one_minus_s).add_scalar(1.0));
    let d_up = da32.clone().mul(silu_g);
    let d_gate = da32.mul(u32).mul(d_silu);
    (cast_to(d_gate, dt), cast_to(d_up, dt))
}

/// Fused Interleaved RoPE (`inv = false` for Forward, `inv = true` for exact Backward).
/// Inputs: `x [BH, T, H]`, `cos [T, H/2]` f32, `sin [T, H/2]` f32 -> `[BH, T, H]` in `x.dtype()`.
pub fn fused_interleaved_rope(
    x: BurnTensor<3>,
    cos_2d: BurnTensor<2>,
    sin_2d: BurnTensor<2>,
    inv: bool,
) -> BurnTensor<3> {
    let [bh, t, hd] = x.dims();
    let half = hd / 2;
    let dt = x.dtype();
    let sign = if inv { -1.0_f32 } else { 1.0_f32 };

    if let (Ok(x_ft), Ok(c_ft), Ok(s_ft)) = (
        x.clone().try_into_primitive::<Cube>(),
        cos_2d.clone().try_into_primitive::<Cube>(),
        sin_2d.clone().try_into_primitive::<Cube>(),
    ) {
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let x_ir = x_ft.into_ir();
        let c_ir = c_ft.into_ir();
        let s_ir = s_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), dt);
        let out_id = out_ir.id;

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_interleaved_rope",
            &[x_ir.clone(), c_ir.clone(), s_ir.clone()],
            &[out_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let c_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&c_ir));
                let s_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&s_ir));
                let c_client = x_c.client.clone();
                let c_dev = x_c.device.clone();

                let out_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([bh, t, hd]), dt);
                let total_pairs = bh * t * half;
                let blocks = (total_pairs + 255) / 256;
                interleaved_rope_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    x_c.into_tensor_arg(),
                    c_c.into_tensor_arg(),
                    s_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    sign,
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    }

    // Exact CPU fallback
    let x32 = cast_to(x, DType::F32);
    let c = cos_2d.reshape([1, t, half, 1]);
    let s = sin_2d.reshape([1, t, half, 1]).mul_scalar(sign);
    let pairs = x32.reshape([bh, t, half, 2]);
    let a = pairs.clone().narrow(3, 0, 1);
    let b = pairs.narrow(3, 1, 1);
    let out = BurnTensor::cat(
        vec![
            a.clone().mul(c.clone()).sub(b.clone().mul(s.clone())),
            a.mul(s).add(b.mul(c)),
        ],
        3,
    )
    .reshape([bh, t, hd]);
    cast_to(out, dt)
}

/// Pure 2D Tensor-Core Linear Forward (NO Burn autodiff!):
/// `x_c [N, in_dim] @ w_flat.reshape([out_dim, in_dim])^T` -> `[N, out_dim]` in `compute_dtype`.
#[inline]
pub fn linear_2d_fwd(
    x_c: BurnTensor<2>,
    w_flat: BurnTensor<1>,
    compute_dtype: DType,
) -> BurnTensor<2> {
    let [_n, in_d] = x_c.dims();
    let out_d = w_flat.dims()[0] / in_d;
    let x_t = cast_to(x_c, compute_dtype);
    let w_t = cast_to(w_flat, compute_dtype).reshape([out_d, in_d]);
    x_t.matmul(w_t.transpose())
}

/// Pure 2D Tensor-Core Linear Backward (NO Burn autodiff, NO 3D batched sum!):
/// Given `dy_c [N, out_d]`, `x_c [N, in_d]`, `w_flat [out_d * in_d]`:
/// Returns `(dx_c [N, in_d] in compute_dtype, dw_flat [out_d * in_d] in compute_dtype)`.
#[inline]
pub fn linear_2d_bwd(
    dy_c: BurnTensor<2>,
    x_c: BurnTensor<2>,
    w_flat: BurnTensor<1>,
    compute_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<1>) {
    let [_n, in_d] = x_c.dims();
    let out_d = w_flat.dims()[0] / in_d;
    let dy_t = cast_to(dy_c, compute_dtype);
    let x_t = cast_to(x_c, compute_dtype);
    let w_2d = cast_to(w_flat, compute_dtype).reshape([out_d, in_d]);

    let dx_c = dy_t.clone().matmul(w_2d);
    let dw_flat = dy_t.transpose().matmul(x_t).reshape([out_d * in_d]);
    (dx_c, dw_flat)
}
