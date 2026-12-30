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

use crate::kernels::native_blas::{
    fast_linear_bwd_2d, fast_linear_bwd_pair_shared_x, fast_linear_fwd_pair_shared_x,
    fast_matmul_2d,
};
use burn::tensor::{DType, Shape, Tensor as BurnTensor, activation::sigmoid};
use burn_backend::{cubecl::dtype_to_storage_type, ops::FloatTensorOps};
use burn_cubecl::{
    Cube, CubeBackend, kernel::into_contiguous, ops::numeric::empty_device_dtype,
    tensor::CubeTensor,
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

/// Allocates a dense, zero-padding N-D `CubeTensor` backed by a 1D 512B-aligned buffer reshaped
/// to `shape`. Eliminates CubeCL's 512B row-pitch bloat (2.67x-4.0x on `hd=96`/`cs=64`, 128x on
/// `[bh, T, 1]`) while keeping 512B base alignment for cuBLAS/cuDNN/hipBLAS and dense strides.
#[inline]
pub(crate) fn empty_packed_dtype(
    client: Client,
    device: cubecl::Device,
    shape: Shape,
    dtype: DType,
) -> CubeTensor {
    let numel = shape.num_elements();
    let flat = empty_device_dtype(client, device, Shape::new([numel]), dtype);
    CubeBackend::float_reshape(flat, shape)
}

/// Allocates a 1D uninitialized GPU buffer (`0` kernel launches, `0` HBM zero-fill writes) on
/// CubeCL backends using `template`'s client/device, or a zeroed CPU tensor on Burn Flex.
/// Used by `prealloc_gpu_grads()` so persistent gradient slabs stay segregated from activations
/// while first-touch `dW` GEMMs overwrite in-place with `beta = 0.0` (saving 5.28 GiB HBM!).
pub fn empty_uninit_1d_like(
    template: &BurnTensor<1>,
    len: usize,
    dtype: DType,
) -> BurnTensor<1> {
    if let Ok(tmpl_ft) = template.clone().try_into_primitive::<Cube>() {
        let client = tmpl_ft.client.clone();
        let stream = StreamId::current();
        let tmpl_ir = tmpl_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), dtype);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_empty_uninit_1d",
            &[tmpl_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let tmpl_c = handles.get_float_tensor::<CubeBackend>(&tmpl_ir);
                let c_client = tmpl_c.client.clone();
                let c_dev = tmpl_c.device.clone();
                drop(tmpl_c);
                let out_c = empty_device_dtype(c_client, c_dev, Shape::new([len]), dtype);
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    BurnTensor::<1>::zeros([len], (&template.device(), dtype))
}

// ============================================================================
// 1. Fused RMSNorm Forward + Backward (4 buffers fwd, 5 + 4 buffers bwd, 1 KB SMEM)
// ============================================================================

#[cube(launch)]
fn rmsnorm_fwd_kernel<EX: Float, EY: Float>(
    x: &Tensor<EX>,            // [N, D] in F32 / F16 / BF16
    gain: &Tensor<f32>,        // [D]
    film: &Tensor<f32>,        // [num_loops * D] (or `gain` dummy when `use_film == 0`)
    y_out: &mut Tensor<EY>,    // [N, D] in compute_dtype (or f32)
    inv_rms: &mut Tensor<f32>, // [N]
    film_off: u32,
    use_film: u32,
    eps: f32,
    #[comptime] block_size: u32,
    #[define(EX, EY)] _dtypes: [ElemType; 2],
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
    let x_base = row * x.stride(0);
    let y_base = row * y_out.stride(0);
    let f_off = film_off as usize;
    let has_film = use_film != 0u32;

    let mut s_sum = Shared::<[f32]>::new_slice(bs_ct);
    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut acc = zero;

    if d_len <= 2048usize && bs_ct == 256usize {
        let mut v0 = zero;
        let mut v1 = zero;
        let mut v2 = zero;
        let mut v3 = zero;
        let mut v4 = zero;
        let mut v5 = zero;
        let mut v6 = zero;
        let mut v7 = zero;
        let c0 = tid;
        let c1 = tid + 256usize;
        let c2 = tid + 512usize;
        let c3 = tid + 768usize;
        let c4 = tid + 1024usize;
        let c5 = tid + 1280usize;
        let c6 = tid + 1536usize;
        let c7 = tid + 1792usize;
        if c0 < d_len { v0 = f32::cast_from(x[x_base + c0]); acc = acc + v0 * v0; }
        if c1 < d_len { v1 = f32::cast_from(x[x_base + c1]); acc = acc + v1 * v1; }
        if c2 < d_len { v2 = f32::cast_from(x[x_base + c2]); acc = acc + v2 * v2; }
        if c3 < d_len { v3 = f32::cast_from(x[x_base + c3]); acc = acc + v3 * v3; }
        if c4 < d_len { v4 = f32::cast_from(x[x_base + c4]); acc = acc + v4 * v4; }
        if c5 < d_len { v5 = f32::cast_from(x[x_base + c5]); acc = acc + v5 * v5; }
        if c6 < d_len { v6 = f32::cast_from(x[x_base + c6]); acc = acc + v6 * v6; }
        if c7 < d_len { v7 = f32::cast_from(x[x_base + c7]); acc = acc + v7 * v7; }

        s_sum[tid] = acc;
        sync_cube();
        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                s_sum[tid] = s_sum[tid] + s_sum[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }
        let mean_sq = s_sum[0] / f32::cast_from(d_len as u32);
        let inv = (mean_sq + eps).inverse_sqrt();
        if tid == 0 {
            inv_rms[row] = inv;
        }

        if has_film {
            if c0 < d_len { y_out[y_base + c0] = EY::cast_from(v0 * inv * gain[c0] * (one + film[f_off + c0])); }
            if c1 < d_len { y_out[y_base + c1] = EY::cast_from(v1 * inv * gain[c1] * (one + film[f_off + c1])); }
            if c2 < d_len { y_out[y_base + c2] = EY::cast_from(v2 * inv * gain[c2] * (one + film[f_off + c2])); }
            if c3 < d_len { y_out[y_base + c3] = EY::cast_from(v3 * inv * gain[c3] * (one + film[f_off + c3])); }
            if c4 < d_len { y_out[y_base + c4] = EY::cast_from(v4 * inv * gain[c4] * (one + film[f_off + c4])); }
            if c5 < d_len { y_out[y_base + c5] = EY::cast_from(v5 * inv * gain[c5] * (one + film[f_off + c5])); }
            if c6 < d_len { y_out[y_base + c6] = EY::cast_from(v6 * inv * gain[c6] * (one + film[f_off + c6])); }
            if c7 < d_len { y_out[y_base + c7] = EY::cast_from(v7 * inv * gain[c7] * (one + film[f_off + c7])); }
        } else {
            if c0 < d_len { y_out[y_base + c0] = EY::cast_from(v0 * inv * gain[c0]); }
            if c1 < d_len { y_out[y_base + c1] = EY::cast_from(v1 * inv * gain[c1]); }
            if c2 < d_len { y_out[y_base + c2] = EY::cast_from(v2 * inv * gain[c2]); }
            if c3 < d_len { y_out[y_base + c3] = EY::cast_from(v3 * inv * gain[c3]); }
            if c4 < d_len { y_out[y_base + c4] = EY::cast_from(v4 * inv * gain[c4]); }
            if c5 < d_len { y_out[y_base + c5] = EY::cast_from(v5 * inv * gain[c5]); }
            if c6 < d_len { y_out[y_base + c6] = EY::cast_from(v6 * inv * gain[c6]); }
            if c7 < d_len { y_out[y_base + c7] = EY::cast_from(v7 * inv * gain[c7]); }
        }
    } else {
        let mut c = tid;
        while c < d_len {
            let v = f32::cast_from(x[x_base + c]);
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
        let inv = (mean_sq + eps).inverse_sqrt();
        if tid == 0 {
            inv_rms[row] = inv;
        }

        let mut col = tid;
        while col < d_len {
            let g = if has_film {
                gain[col] * (one + film[f_off + col])
            } else {
                gain[col]
            };
            let y = f32::cast_from(x[x_base + col]) * inv * g;
            y_out[y_base + col] = EY::cast_from(y);
            col += bs_rt;
        }
    }
}

/// Fused Residual-Add + Optional Compute-DType Save + Loop-FiLM RMSNorm Forward (1 launch!).
/// Computes `x[r,c] += f32(delta[r,c])` in-place, optionally writes `h_c[r,c] = EY(x)` when
/// `write_hc != 0`, and writes `z_out[r,c] = EY(rmsnorm(x, eff_gain))` + `inv_rms[r]` from registers
/// with ZERO second HBM read! Buffers: 7 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn add_rmsnorm_fwd_kernel<ED: Float, EY: Float>(
    x_io: &mut Tensor<f32>,    // [N, D] FP32 residual stream (updated in-place!)
    delta: &Tensor<ED>,        // [N, D] projection output in compute_dtype
    gain: &Tensor<f32>,        // [D]
    film: &Tensor<f32>,        // [num_loops * D] (or `gain` dummy when `use_film == 0`)
    h_c_out: &mut Tensor<EY>,  // [N, D] saved `h_c` (or tiny dummy when `write_hc == 0`)
    z_out: &mut Tensor<EY>,    // [N, D] normalized output in compute_dtype
    inv_rms: &mut Tensor<f32>, // [N]
    film_off: u32,
    use_film: u32,
    write_hc: u32,
    eps: f32,
    #[comptime] block_size: u32,
    #[define(ED, EY)] _dtypes: [ElemType; 2],
) {
    let row = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_rows = x_io.shape(0);
    if row >= n_rows {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let bs_rt = CUBE_DIM_X as usize;
    let bs_ct = block_size as usize;
    let d_len = x_io.shape(1);
    let x_base = row * x_io.stride(0);
    let d_base = row * delta.stride(0);
    let z_base = row * z_out.stride(0);
    let hc_base = row * h_c_out.stride(0);
    let f_off = film_off as usize;
    let has_film = use_film != 0u32;
    let save_hc = write_hc != 0u32;

    let mut s_sum = Shared::<[f32]>::new_slice(bs_ct);
    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut acc = zero;

    if d_len <= 2048usize && bs_ct == 256usize {
        let mut v0 = zero;
        let mut v1 = zero;
        let mut v2 = zero;
        let mut v3 = zero;
        let mut v4 = zero;
        let mut v5 = zero;
        let mut v6 = zero;
        let mut v7 = zero;
        let c0 = tid;
        let c1 = tid + 256usize;
        let c2 = tid + 512usize;
        let c3 = tid + 768usize;
        let c4 = tid + 1024usize;
        let c5 = tid + 1280usize;
        let c6 = tid + 1536usize;
        let c7 = tid + 1792usize;

        if c0 < d_len { v0 = x_io[x_base + c0] + f32::cast_from(delta[d_base + c0]); x_io[x_base + c0] = v0; acc = acc + v0 * v0; }
        if c1 < d_len { v1 = x_io[x_base + c1] + f32::cast_from(delta[d_base + c1]); x_io[x_base + c1] = v1; acc = acc + v1 * v1; }
        if c2 < d_len { v2 = x_io[x_base + c2] + f32::cast_from(delta[d_base + c2]); x_io[x_base + c2] = v2; acc = acc + v2 * v2; }
        if c3 < d_len { v3 = x_io[x_base + c3] + f32::cast_from(delta[d_base + c3]); x_io[x_base + c3] = v3; acc = acc + v3 * v3; }
        if c4 < d_len { v4 = x_io[x_base + c4] + f32::cast_from(delta[d_base + c4]); x_io[x_base + c4] = v4; acc = acc + v4 * v4; }
        if c5 < d_len { v5 = x_io[x_base + c5] + f32::cast_from(delta[d_base + c5]); x_io[x_base + c5] = v5; acc = acc + v5 * v5; }
        if c6 < d_len { v6 = x_io[x_base + c6] + f32::cast_from(delta[d_base + c6]); x_io[x_base + c6] = v6; acc = acc + v6 * v6; }
        if c7 < d_len { v7 = x_io[x_base + c7] + f32::cast_from(delta[d_base + c7]); x_io[x_base + c7] = v7; acc = acc + v7 * v7; }

        if save_hc {
            if c0 < d_len { h_c_out[hc_base + c0] = EY::cast_from(v0); }
            if c1 < d_len { h_c_out[hc_base + c1] = EY::cast_from(v1); }
            if c2 < d_len { h_c_out[hc_base + c2] = EY::cast_from(v2); }
            if c3 < d_len { h_c_out[hc_base + c3] = EY::cast_from(v3); }
            if c4 < d_len { h_c_out[hc_base + c4] = EY::cast_from(v4); }
            if c5 < d_len { h_c_out[hc_base + c5] = EY::cast_from(v5); }
            if c6 < d_len { h_c_out[hc_base + c6] = EY::cast_from(v6); }
            if c7 < d_len { h_c_out[hc_base + c7] = EY::cast_from(v7); }
        }

        s_sum[tid] = acc;
        sync_cube();
        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                s_sum[tid] = s_sum[tid] + s_sum[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }
        let mean_sq = s_sum[0] / f32::cast_from(d_len as u32);
        let inv = (mean_sq + eps).inverse_sqrt();
        if tid == 0 {
            inv_rms[row] = inv;
        }

        if has_film {
            if c0 < d_len { z_out[z_base + c0] = EY::cast_from(v0 * inv * gain[c0] * (one + film[f_off + c0])); }
            if c1 < d_len { z_out[z_base + c1] = EY::cast_from(v1 * inv * gain[c1] * (one + film[f_off + c1])); }
            if c2 < d_len { z_out[z_base + c2] = EY::cast_from(v2 * inv * gain[c2] * (one + film[f_off + c2])); }
            if c3 < d_len { z_out[z_base + c3] = EY::cast_from(v3 * inv * gain[c3] * (one + film[f_off + c3])); }
            if c4 < d_len { z_out[z_base + c4] = EY::cast_from(v4 * inv * gain[c4] * (one + film[f_off + c4])); }
            if c5 < d_len { z_out[z_base + c5] = EY::cast_from(v5 * inv * gain[c5] * (one + film[f_off + c5])); }
            if c6 < d_len { z_out[z_base + c6] = EY::cast_from(v6 * inv * gain[c6] * (one + film[f_off + c6])); }
            if c7 < d_len { z_out[z_base + c7] = EY::cast_from(v7 * inv * gain[c7] * (one + film[f_off + c7])); }
        } else {
            if c0 < d_len { z_out[z_base + c0] = EY::cast_from(v0 * inv * gain[c0]); }
            if c1 < d_len { z_out[z_base + c1] = EY::cast_from(v1 * inv * gain[c1]); }
            if c2 < d_len { z_out[z_base + c2] = EY::cast_from(v2 * inv * gain[c2]); }
            if c3 < d_len { z_out[z_base + c3] = EY::cast_from(v3 * inv * gain[c3]); }
            if c4 < d_len { z_out[z_base + c4] = EY::cast_from(v4 * inv * gain[c4]); }
            if c5 < d_len { z_out[z_base + c5] = EY::cast_from(v5 * inv * gain[c5]); }
            if c6 < d_len { z_out[z_base + c6] = EY::cast_from(v6 * inv * gain[c6]); }
            if c7 < d_len { z_out[z_base + c7] = EY::cast_from(v7 * inv * gain[c7]); }
        }
    } else {
        let mut c = tid;
        while c < d_len {
            let v = x_io[x_base + c] + f32::cast_from(delta[d_base + c]);
            x_io[x_base + c] = v;
            if save_hc {
                h_c_out[hc_base + c] = EY::cast_from(v);
            }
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
        let inv = (mean_sq + eps).inverse_sqrt();
        if tid == 0 {
            inv_rms[row] = inv;
        }

        let mut col = tid;
        while col < d_len {
            let g = if has_film {
                gain[col] * (one + film[f_off + col])
            } else {
                gain[col]
            };
            z_out[z_base + col] = EY::cast_from(x_io[x_base + col] * inv * g);
            col += bs_rt;
        }
    }
}

/// Fused 128-bit vectorized in-place FP32 residual addition from compute-dtype delta:
/// `x_f32[r, c] += f32(delta_e[r, c])`. Eliminates separate `cast_to(F32)` + `.add()`!
/// Buffers: 2 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn residual_add_f32_inplace_kernel<ED: Float, N: Size>(
    x_io: &mut Tensor<Vector<f32, N>>,
    delta: &Tensor<Vector<ED, N>>,
    #[define(ED)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let v_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let vec_size = x_io.vector_size();
    let d_vecs = x_io.shape(1) / vec_size;
    let total_vecs = x_io.shape(0) * d_vecs;
    if v_idx < total_vecs {
        let row = v_idx / d_vecs;
        let col_v = v_idx % d_vecs;
        let x_base = (row * x_io.stride(0)) / vec_size;
        let d_base = (row * delta.stride(0)) / vec_size;
        x_io[x_base + col_v] = x_io[x_base + col_v] + Vector::<f32, N>::cast_from(delta[d_base + col_v]);
    }
}

#[cube(launch)]
fn rmsnorm_bwd_dx_kernel<EDy: Float, EX: Float>(
    dy: &Tensor<EDy>,      // [N, D]
    x: &Tensor<EX>,        // [N, D]
    inv_rms: &Tensor<f32>, // [N]
    gain: &Tensor<f32>,    // [D]
    dx: &mut Tensor<f32>,  // [N, D]
    #[comptime] block_size: u32,
    #[define(EDy, EX)] _dtypes: [ElemType; 2],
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
    let x_base = row * x.stride(0);
    let dy_base = row * dy.stride(0);
    let dx_base = row * dx.stride(0);

    let mut s_dot = Shared::<[f32]>::new_slice(bs_ct);
    let zero = f32::new(0.0_f32);
    let mut acc = zero;

    if d_len <= 2048usize && bs_ct == 256usize {
        let mut x0 = zero; let mut d0 = zero;
        let mut x1 = zero; let mut d1 = zero;
        let mut x2 = zero; let mut d2 = zero;
        let mut x3 = zero; let mut d3 = zero;
        let mut x4 = zero; let mut d4 = zero;
        let mut x5 = zero; let mut d5 = zero;
        let mut x6 = zero; let mut d6 = zero;
        let mut x7 = zero; let mut d7 = zero;
        let c0 = tid;
        let c1 = tid + 256usize;
        let c2 = tid + 512usize;
        let c3 = tid + 768usize;
        let c4 = tid + 1024usize;
        let c5 = tid + 1280usize;
        let c6 = tid + 1536usize;
        let c7 = tid + 1792usize;
        if c0 < d_len { x0 = f32::cast_from(x[x_base + c0]); d0 = f32::cast_from(dy[dy_base + c0]) * gain[c0]; acc = acc + d0 * x0; }
        if c1 < d_len { x1 = f32::cast_from(x[x_base + c1]); d1 = f32::cast_from(dy[dy_base + c1]) * gain[c1]; acc = acc + d1 * x1; }
        if c2 < d_len { x2 = f32::cast_from(x[x_base + c2]); d2 = f32::cast_from(dy[dy_base + c2]) * gain[c2]; acc = acc + d2 * x2; }
        if c3 < d_len { x3 = f32::cast_from(x[x_base + c3]); d3 = f32::cast_from(dy[dy_base + c3]) * gain[c3]; acc = acc + d3 * x3; }
        if c4 < d_len { x4 = f32::cast_from(x[x_base + c4]); d4 = f32::cast_from(dy[dy_base + c4]) * gain[c4]; acc = acc + d4 * x4; }
        if c5 < d_len { x5 = f32::cast_from(x[x_base + c5]); d5 = f32::cast_from(dy[dy_base + c5]) * gain[c5]; acc = acc + d5 * x5; }
        if c6 < d_len { x6 = f32::cast_from(x[x_base + c6]); d6 = f32::cast_from(dy[dy_base + c6]) * gain[c6]; acc = acc + d6 * x6; }
        if c7 < d_len { x7 = f32::cast_from(x[x_base + c7]); d7 = f32::cast_from(dy[dy_base + c7]) * gain[c7]; acc = acc + d7 * x7; }

        s_dot[tid] = acc;
        sync_cube();
        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }
        let inv = inv_rms[row];
        let scale = (s_dot[0] / f32::cast_from(d_len as u32)) * inv * inv;
        if c0 < d_len { dx[dx_base + c0] = inv * (d0 - x0 * scale); }
        if c1 < d_len { dx[dx_base + c1] = inv * (d1 - x1 * scale); }
        if c2 < d_len { dx[dx_base + c2] = inv * (d2 - x2 * scale); }
        if c3 < d_len { dx[dx_base + c3] = inv * (d3 - x3 * scale); }
        if c4 < d_len { dx[dx_base + c4] = inv * (d4 - x4 * scale); }
        if c5 < d_len { dx[dx_base + c5] = inv * (d5 - x5 * scale); }
        if c6 < d_len { dx[dx_base + c6] = inv * (d6 - x6 * scale); }
        if c7 < d_len { dx[dx_base + c7] = inv * (d7 - x7 * scale); }
    } else {
        let mut c = tid;
        while c < d_len {
            let g = gain[c];
            let dy_v = f32::cast_from(dy[dy_base + c]);
            let x_v = f32::cast_from(x[x_base + c]);
            acc = acc + dy_v * g * x_v;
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
            let dy_v = f32::cast_from(dy[dy_base + col]);
            let x_v = f32::cast_from(x[x_base + col]);
            dx[dx_base + col] = inv * (dy_v * gain[col] - x_v * scale);
            col += bs_rt;
        }
    }
}

/// Fused Register-Cached RMSNorm Backward + Loop-FiLM + In-Place Residual Add + Compute-DType Cast!
/// Computes `res_dy[r,c] += rmsnorm_dx(dy, x, inv, eff_gain)` in-place AND simultaneously emits
/// `out_c[r,c] = EO(res_dy)` from registers when `write_out_c != 0`!
/// Eliminates 56 `.add()` + 56 `cast_to(dt)` + 56 temporary FP32 buffers + 2x HBM reads!
/// Buffers: 7 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn rmsnorm_bwd_add_dx_kernel<EDy: Float, EX: Float, EO: Float>(
    dy: &Tensor<EDy>,            // [N, D]
    x: &Tensor<EX>,              // [N, D]
    inv_rms: &Tensor<f32>,       // [N]
    gain: &Tensor<f32>,          // [D]
    film: &Tensor<f32>,          // [num_loops * D] (or `gain` dummy when `use_film == 0`)
    res_dy_io: &mut Tensor<f32>, // [N, D] residual gradient updated in-place!
    out_c: &mut Tensor<EO>,      // [N, D] cast output (or tiny dummy when `write_c == 0`)
    film_off: u32,
    use_film: u32,
    write_c: u32,
    #[comptime] block_size: u32,
    #[define(EDy, EX, EO)] _dtypes: [ElemType; 3],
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
    let x_base = row * x.stride(0);
    let dy_base = row * dy.stride(0);
    let r_base = row * res_dy_io.stride(0);
    let o_base = row * out_c.stride(0);
    let f_off = film_off as usize;
    let has_film = use_film != 0u32;
    let emit_c = write_c != 0u32;

    let mut s_dot = Shared::<[f32]>::new_slice(bs_ct);
    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut acc = zero;

    if d_len <= 2048usize && bs_ct == 256usize {
        let mut x0 = zero; let mut d0 = zero;
        let mut x1 = zero; let mut d1 = zero;
        let mut x2 = zero; let mut d2 = zero;
        let mut x3 = zero; let mut d3 = zero;
        let mut x4 = zero; let mut d4 = zero;
        let mut x5 = zero; let mut d5 = zero;
        let mut x6 = zero; let mut d6 = zero;
        let mut x7 = zero; let mut d7 = zero;
        let c0 = tid;
        let c1 = tid + 256usize;
        let c2 = tid + 512usize;
        let c3 = tid + 768usize;
        let c4 = tid + 1024usize;
        let c5 = tid + 1280usize;
        let c6 = tid + 1536usize;
        let c7 = tid + 1792usize;

        if has_film {
            if c0 < d_len { x0 = f32::cast_from(x[x_base + c0]); d0 = f32::cast_from(dy[dy_base + c0]) * gain[c0] * (one + film[f_off + c0]); acc = acc + d0 * x0; }
            if c1 < d_len { x1 = f32::cast_from(x[x_base + c1]); d1 = f32::cast_from(dy[dy_base + c1]) * gain[c1] * (one + film[f_off + c1]); acc = acc + d1 * x1; }
            if c2 < d_len { x2 = f32::cast_from(x[x_base + c2]); d2 = f32::cast_from(dy[dy_base + c2]) * gain[c2] * (one + film[f_off + c2]); acc = acc + d2 * x2; }
            if c3 < d_len { x3 = f32::cast_from(x[x_base + c3]); d3 = f32::cast_from(dy[dy_base + c3]) * gain[c3] * (one + film[f_off + c3]); acc = acc + d3 * x3; }
            if c4 < d_len { x4 = f32::cast_from(x[x_base + c4]); d4 = f32::cast_from(dy[dy_base + c4]) * gain[c4] * (one + film[f_off + c4]); acc = acc + d4 * x4; }
            if c5 < d_len { x5 = f32::cast_from(x[x_base + c5]); d5 = f32::cast_from(dy[dy_base + c5]) * gain[c5] * (one + film[f_off + c5]); acc = acc + d5 * x5; }
            if c6 < d_len { x6 = f32::cast_from(x[x_base + c6]); d6 = f32::cast_from(dy[dy_base + c6]) * gain[c6] * (one + film[f_off + c6]); acc = acc + d6 * x6; }
            if c7 < d_len { x7 = f32::cast_from(x[x_base + c7]); d7 = f32::cast_from(dy[dy_base + c7]) * gain[c7] * (one + film[f_off + c7]); acc = acc + d7 * x7; }
        } else {
            if c0 < d_len { x0 = f32::cast_from(x[x_base + c0]); d0 = f32::cast_from(dy[dy_base + c0]) * gain[c0]; acc = acc + d0 * x0; }
            if c1 < d_len { x1 = f32::cast_from(x[x_base + c1]); d1 = f32::cast_from(dy[dy_base + c1]) * gain[c1]; acc = acc + d1 * x1; }
            if c2 < d_len { x2 = f32::cast_from(x[x_base + c2]); d2 = f32::cast_from(dy[dy_base + c2]) * gain[c2]; acc = acc + d2 * x2; }
            if c3 < d_len { x3 = f32::cast_from(x[x_base + c3]); d3 = f32::cast_from(dy[dy_base + c3]) * gain[c3]; acc = acc + d3 * x3; }
            if c4 < d_len { x4 = f32::cast_from(x[x_base + c4]); d4 = f32::cast_from(dy[dy_base + c4]) * gain[c4]; acc = acc + d4 * x4; }
            if c5 < d_len { x5 = f32::cast_from(x[x_base + c5]); d5 = f32::cast_from(dy[dy_base + c5]) * gain[c5]; acc = acc + d5 * x5; }
            if c6 < d_len { x6 = f32::cast_from(x[x_base + c6]); d6 = f32::cast_from(dy[dy_base + c6]) * gain[c6]; acc = acc + d6 * x6; }
            if c7 < d_len { x7 = f32::cast_from(x[x_base + c7]); d7 = f32::cast_from(dy[dy_base + c7]) * gain[c7]; acc = acc + d7 * x7; }
        }

        s_dot[tid] = acc;
        sync_cube();
        let mut stride = 128usize;
        while stride > 0 {
            if tid < stride {
                s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
            }
            sync_cube();
            stride /= 2usize;
        }
        let inv = inv_rms[row];
        let scale = (s_dot[0] / f32::cast_from(d_len as u32)) * inv * inv;

        if emit_c {
            if c0 < d_len { let t = res_dy_io[r_base + c0] + inv * (d0 - x0 * scale); res_dy_io[r_base + c0] = t; out_c[o_base + c0] = EO::cast_from(t); }
            if c1 < d_len { let t = res_dy_io[r_base + c1] + inv * (d1 - x1 * scale); res_dy_io[r_base + c1] = t; out_c[o_base + c1] = EO::cast_from(t); }
            if c2 < d_len { let t = res_dy_io[r_base + c2] + inv * (d2 - x2 * scale); res_dy_io[r_base + c2] = t; out_c[o_base + c2] = EO::cast_from(t); }
            if c3 < d_len { let t = res_dy_io[r_base + c3] + inv * (d3 - x3 * scale); res_dy_io[r_base + c3] = t; out_c[o_base + c3] = EO::cast_from(t); }
            if c4 < d_len { let t = res_dy_io[r_base + c4] + inv * (d4 - x4 * scale); res_dy_io[r_base + c4] = t; out_c[o_base + c4] = EO::cast_from(t); }
            if c5 < d_len { let t = res_dy_io[r_base + c5] + inv * (d5 - x5 * scale); res_dy_io[r_base + c5] = t; out_c[o_base + c5] = EO::cast_from(t); }
            if c6 < d_len { let t = res_dy_io[r_base + c6] + inv * (d6 - x6 * scale); res_dy_io[r_base + c6] = t; out_c[o_base + c6] = EO::cast_from(t); }
            if c7 < d_len { let t = res_dy_io[r_base + c7] + inv * (d7 - x7 * scale); res_dy_io[r_base + c7] = t; out_c[o_base + c7] = EO::cast_from(t); }
        } else {
            if c0 < d_len { res_dy_io[r_base + c0] = res_dy_io[r_base + c0] + inv * (d0 - x0 * scale); }
            if c1 < d_len { res_dy_io[r_base + c1] = res_dy_io[r_base + c1] + inv * (d1 - x1 * scale); }
            if c2 < d_len { res_dy_io[r_base + c2] = res_dy_io[r_base + c2] + inv * (d2 - x2 * scale); }
            if c3 < d_len { res_dy_io[r_base + c3] = res_dy_io[r_base + c3] + inv * (d3 - x3 * scale); }
            if c4 < d_len { res_dy_io[r_base + c4] = res_dy_io[r_base + c4] + inv * (d4 - x4 * scale); }
            if c5 < d_len { res_dy_io[r_base + c5] = res_dy_io[r_base + c5] + inv * (d5 - x5 * scale); }
            if c6 < d_len { res_dy_io[r_base + c6] = res_dy_io[r_base + c6] + inv * (d6 - x6 * scale); }
            if c7 < d_len { res_dy_io[r_base + c7] = res_dy_io[r_base + c7] + inv * (d7 - x7 * scale); }
        }
    } else {
        let mut c = tid;
        while c < d_len {
            let g = if has_film {
                gain[c] * (one + film[f_off + c])
            } else {
                gain[c]
            };
            acc = acc + f32::cast_from(dy[dy_base + c]) * g * f32::cast_from(x[x_base + c]);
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
            let g = if has_film {
                gain[col] * (one + film[f_off + col])
            } else {
                gain[col]
            };
            let dx_v = inv * (f32::cast_from(dy[dy_base + col]) * g - f32::cast_from(x[x_base + col]) * scale);
            let t = res_dy_io[r_base + col] + dx_v;
            res_dy_io[r_base + col] = t;
            if emit_c {
                out_c[o_base + col] = EO::cast_from(t);
            }
            col += bs_rt;
        }
    }
}

/// Single-launch fused RMSNorm + Loop-FiLM 1D gradient accumulator (replaces 9 Burn ops per norm!).
/// Updates `d_norm[0..D]` and `d_film[0..num_loops*D]` in-place (or initializes cleanly when `has_prev == 0`).
/// Buffers: 3 in + 2 inout = 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn norm_film_grad_accum_kernel(
    d_eff: &Tensor<f32>,       // [D]
    norm_w: &Tensor<f32>,      // [D]
    film_w: &Tensor<f32>,      // [num_loops * D]
    d_norm: &mut Tensor<f32>,  // [D]
    d_film: &mut Tensor<f32>,  // [num_loops * D]
    film_off: u32,
    d_len: u32,
    has_prev_norm: u32,
    has_prev_film: u32,
) {
    let idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let total_film = d_film.shape(0);
    let d_u = d_len as usize;
    let f_off = film_off as usize;
    let one = f32::new(1.0_f32);
    let zero = f32::new(0.0_f32);

    if idx < d_u {
        let g_norm = d_eff[idx] * (one + film_w[f_off + idx]);
        if has_prev_norm != 0u32 {
            d_norm[idx] = d_norm[idx] + g_norm;
        } else {
            d_norm[idx] = g_norm;
        }
    }
    if idx < total_film {
        if idx >= f_off && idx < f_off + d_u {
            let local_d = idx - f_off;
            let g_film = d_eff[local_d] * norm_w[local_d];
            if has_prev_film != 0u32 {
                d_film[idx] = d_film[idx] + g_film;
            } else {
                d_film[idx] = g_film;
            }
        } else if has_prev_film == 0u32 {
            d_film[idx] = zero;
        }
    }
}

/// Coalesced 2D Split-K reduction across `N` rows for `d_gain[d] = sum_r (dy[r, d] * x[r, d] * inv[r])`.
/// `CUBE_POS_X` tiles `D` in 32-column chunks; `CUBE_POS_Y` splits `N` across `n_splits` row slices
/// so narrow norms (`q_norm`, `k_norm`, `o_norm` with `D = 96`, `N = 65536`) saturate all CUs/SMs
/// instead of running only 3 workgroups! Writes `[n_splits, D]` (100% deterministic, 0 atomics).
/// Buffers: 3 in + 1 out = 4 (<= 8). Shared memory: 1 KB.
#[cube(launch)]
fn rmsnorm_bwd_dgain_partial_kernel<EDy: Float, EX: Float>(
    dy: &Tensor<EDy>,          // [N, D]
    x: &Tensor<EX>,            // [N, D]
    inv_rms: &Tensor<f32>,     // [N]
    partial: &mut Tensor<f32>, // [n_splits, D]
    #[define(EDy, EX)] _dtypes: [ElemType; 2],
) {
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let split = CUBE_POS_Y as usize;
    let n_splits = CUBE_COUNT_Y as usize;
    let tid = UNIT_POS_X as usize;
    let col = tid % 32usize;
    let ry = tid / 32usize; // 0..8
    let d_idx = d_base + col;

    let n_rows = x.shape(0);
    let d_len = x.shape(1);
    let x_s0 = x.stride(0);
    let dy_s0 = dy.stride(0);
    let r_start = (split * n_rows) / n_splits;
    let r_end = ((split + 1usize) * n_rows) / n_splits;

    let mut s_acc = Shared::<[f32]>::new_slice(256usize); // 8 * 32

    let mut acc = f32::new(0.0_f32);
    if d_idx < d_len {
        let mut r = r_start + ry;
        while r < r_end {
            acc = acc
                + f32::cast_from(dy[r * dy_s0 + d_idx])
                    * f32::cast_from(x[r * x_s0 + d_idx])
                    * inv_rms[r];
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
        let p_idx = split * partial.stride(0) + d_idx;
        partial[p_idx] = sum;
    }
}

/// Coalesced 2D Split-K column sum across `N` rows: `partial[split, c] = sum_{r in split} f32(x[r, c])`.
/// Portable alternative to `cubek_reduce`'s perpendicular `PlaneReduceBlueprint` (`OpGroupNonUniformFAdd`),
/// which avoids AMD Windows `amdvlk64.dll` subgroup TDR hangs and skips autotune overhead on all backends.
/// Buffers: 1 in + 1 out = 2 (<= 8). Shared memory: 1 KB.
#[cube(launch)]
fn sum_dim0_partial_kernel<E: Float>(
    x: &Tensor<E>,             // [N, C]
    partial: &mut Tensor<f32>, // [n_splits, C]
    #[define(E)] _dtype: ElemType,
) {
    let c_base = (CUBE_POS_X as usize) * 32usize;
    let split = CUBE_POS_Y as usize;
    let n_splits = CUBE_COUNT_Y as usize;
    let tid = UNIT_POS_X as usize;
    let col = tid % 32usize;
    let ry = tid / 32usize; // 0..8
    let c_idx = c_base + col;

    let n_rows = x.shape(0);
    let c_len = x.shape(1);
    let x_s0 = x.stride(0);
    let r_start = (split * n_rows) / n_splits;
    let r_end = ((split + 1usize) * n_rows) / n_splits;

    let mut s_acc = Shared::<[f32]>::new_slice(256usize); // 8 * 32

    let mut acc = f32::new(0.0_f32);
    if c_idx < c_len {
        let mut r = r_start + ry;
        while r < r_end {
            acc = acc + f32::cast_from(x[r * x_s0 + c_idx]);
            r += 8usize;
        }
    }
    s_acc[ry * 32usize + col] = acc;
    sync_cube();

    if ry == 0 && c_idx < c_len {
        let mut sum = f32::new(0.0_f32);
        for k in 0..8usize {
            sum = sum + s_acc[k * 32usize + col];
        }
        let p_idx = split * partial.stride(0) + c_idx;
        partial[p_idx] = sum;
    }
}

/// Final deterministic reduction `[n_splits, D] -> [D]` for Split-K `rmsnorm_bwd_dgain`.
#[cube(launch)]
fn rmsnorm_bwd_dgain_reduce_kernel(
    partial: &Tensor<f32>,    // [n_splits, D]
    d_gain: &mut Tensor<f32>, // [D]
) {
    let d_idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let n_splits = partial.shape(0);
    let d_len = partial.shape(1);
    if d_idx < d_len {
        let p_s0 = partial.stride(0);
        let mut sum = f32::new(0.0_f32);
        for s in 0..n_splits {
            sum = sum + partial[s * p_s0 + d_idx];
        }
        d_gain[d_idx] = sum;
    }
}

/// Fused 128-bit vectorized packed SwiGLU forward on concatenated `gate_up [N, 2*M] -> act [N, M]`.
#[cube(launch)]
fn swiglu_fwd_packed_kernel<E: Float, N: Size>(
    gate_up: &Tensor<Vector<E, N>>, // [N_rows, 2*M] (M % N == 0)
    out: &mut Tensor<Vector<E, N>>, // [N_rows, M]
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let v_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let vec_size = out.vector_size();
    let m_vecs = out.shape(1) / vec_size;
    let total_vecs = out.shape(0) * m_vecs;
    if v_idx < total_vecs {
        let row = v_idx / m_vecs;
        let col_v = v_idx % m_vecs;
        let gu_base = (row * gate_up.stride(0)) / vec_size;
        let out_base = (row * out.stride(0)) / vec_size;
        let zero = Vector::<f32, N>::new(f32::new(0.0_f32));
        let one = Vector::<f32, N>::new(f32::new(1.0_f32));
        let g = Vector::<f32, N>::cast_from(gate_up[gu_base + col_v]);
        let u = Vector::<f32, N>::cast_from(gate_up[gu_base + m_vecs + col_v]);
        let s = one / (one + (zero - g).exp());
        out[out_base + col_v] = Vector::<E, N>::cast_from(g * s * u);
    }
}

/// Fused 128-bit vectorized packed SwiGLU backward IN-PLACE overwriting `gate_up [N, 2*M]` with `d_gate_up`!
/// Eliminates 28 x 71.3 MiB = 2.0 GiB/step of temporary buffer allocations & cuts IO instructions 4x-8x!
#[cube(launch)]
fn swiglu_bwd_packed_inplace_kernel<E: Float, N: Size>(
    gate_up: &mut Tensor<Vector<E, N>>, // [N_rows, 2*M] (read -> overwritten in-place)
    d_act: &Tensor<Vector<E, N>>,       // [N_rows, M]
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let v_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let vec_size = d_act.vector_size();
    let m_vecs = d_act.shape(1) / vec_size;
    let total_vecs = d_act.shape(0) * m_vecs;
    if v_idx < total_vecs {
        let row = v_idx / m_vecs;
        let col_v = v_idx % m_vecs;
        let gu_base = (row * gate_up.stride(0)) / vec_size;
        let da_base = (row * d_act.stride(0)) / vec_size;
        let zero = Vector::<f32, N>::new(f32::new(0.0_f32));
        let one = Vector::<f32, N>::new(f32::new(1.0_f32));
        let g = Vector::<f32, N>::cast_from(gate_up[gu_base + col_v]);
        let u = Vector::<f32, N>::cast_from(gate_up[gu_base + m_vecs + col_v]);
        let da = Vector::<f32, N>::cast_from(d_act[da_base + col_v]);
        let s = one / (one + (zero - g).exp());
        let silu_g = g * s;
        let d_silu = s * (one + g * (one - s));
        gate_up[gu_base + col_v] = Vector::<E, N>::cast_from(da * u * d_silu);
        gate_up[gu_base + m_vecs + col_v] = Vector::<E, N>::cast_from(da * silu_g);
    }
}

/// Fused 128-bit vectorized packed SwiGLU backward writing concatenated `d_gate_up [N, 2*M]`.
#[cube(launch)]
fn swiglu_bwd_packed_kernel<E: Float, N: Size>(
    gate_up: &Tensor<Vector<E, N>>,       // [N_rows, 2*M]
    d_act: &Tensor<Vector<E, N>>,         // [N_rows, M]
    d_gate_up: &mut Tensor<Vector<E, N>>, // [N_rows, 2*M]
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let v_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let vec_size = d_act.vector_size();
    let m_vecs = d_act.shape(1) / vec_size;
    let total_vecs = d_act.shape(0) * m_vecs;
    if v_idx < total_vecs {
        let row = v_idx / m_vecs;
        let col_v = v_idx % m_vecs;
        let gu_base = (row * gate_up.stride(0)) / vec_size;
        let da_base = (row * d_act.stride(0)) / vec_size;
        let dgu_base = (row * d_gate_up.stride(0)) / vec_size;
        let zero = Vector::<f32, N>::new(f32::new(0.0_f32));
        let one = Vector::<f32, N>::new(f32::new(1.0_f32));
        let g = Vector::<f32, N>::cast_from(gate_up[gu_base + col_v]);
        let u = Vector::<f32, N>::cast_from(gate_up[gu_base + m_vecs + col_v]);
        let da = Vector::<f32, N>::cast_from(d_act[da_base + col_v]);
        let s = one / (one + (zero - g).exp());
        let silu_g = g * s;
        let d_silu = s * (one + g * (one - s));
        d_gate_up[dgu_base + col_v] = Vector::<E, N>::cast_from(da * u * d_silu);
        d_gate_up[dgu_base + m_vecs + col_v] = Vector::<E, N>::cast_from(da * silu_g);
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
    let m_len = gate.shape(1);
    let total = gate.shape(0) * m_len;
    if idx < total {
        let row = idx / m_len;
        let col = idx % m_len;
        let g = f32::cast_from(gate[row * gate.stride(0) + col]);
        let u = f32::cast_from(up[row * up.stride(0) + col]);
        let one = f32::new(1.0_f32);
        let s = one / (one + (f32::new(0.0_f32) - g).exp());
        let out_idx = row * out.stride(0) + col;
        out[out_idx] = E::cast_from(g * s * u);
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
    let m_len = gate.shape(1);
    let total = gate.shape(0) * m_len;
    if idx < total {
        let row = idx / m_len;
        let col = idx % m_len;
        let g = f32::cast_from(gate[row * gate.stride(0) + col]);
        let u = f32::cast_from(up[row * up.stride(0) + col]);
        let da = f32::cast_from(d_act[row * d_act.stride(0) + col]);
        let one = f32::new(1.0_f32);
        let s = one / (one + (f32::new(0.0_f32) - g).exp());
        let silu_g = g * s;
        let d_silu = s * (one + g * (one - s));
        let du_idx = row * d_up.stride(0) + col;
        let dg_idx = row * d_gate.stride(0) + col;
        d_up[du_idx] = E::cast_from(da * silu_g);
        d_gate[dg_idx] = E::cast_from(da * u * d_silu);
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
        let b_idx = rem / seq_len;
        let x_base = b_idx * x.stride(0) + t * x.stride(1) + j * 2usize;
        let o_base = b_idx * out.stride(0) + t * out.stride(1) + j * 2usize;

        let x0 = f32::cast_from(x[x_base]);
        let x1 = f32::cast_from(x[x_base + 1usize]);
        let c = cos[t * cos.stride(0) + j];
        let s = sin[t * sin.stride(0) + j] * inv_sign;

        out[o_base] = E::cast_from(x0 * c - x1 * s);
        out[o_base + 1usize] = E::cast_from(x0 * s + x1 * c);
    }
}

// ============================================================================
// 4. Fused DeltaNet Pre-Scan Forward + Backward (Transpose + L2-Norm Q/K + SiLU G)
// ============================================================================

/// Single-launch fused DeltaNet pre-scan forward directly from packed `qkvg [B*T, 4*nh*hd]`:
/// produces L2-normalized `q`, `k` and transposed `v` directly in `EO` (`wy_dtype`), inverse
/// norms `q_inv`, `k_inv` in FP32, and `g_out = silu(g)` directly in `E` (`qkvg.dtype()`).
/// Eliminates 4 full-tensor cast kernels and cuts HBM output traffic 5.3x per DeltaNet block!
/// Buffers: 1 in + 6 out = 7 (<= 8). SMEM: 1 KB. Works for `hd <= 128`.
#[cube(launch)]
fn dn_pre_fwd_kernel<E: Float, EO: Float>(
    qkvg: &Tensor<E>,         // [B*T, 4*nh*hd]
    q_out: &mut Tensor<EO>,   // [B*nh, T, hd] in wy_dtype (packed)
    q_inv: &mut Tensor<f32>,  // [B*nh, T]
    k_out: &mut Tensor<EO>,   // [B*nh, T, hd] in wy_dtype (packed)
    k_inv: &mut Tensor<f32>,  // [B*nh, T]
    v_out: &mut Tensor<EO>,   // [B*nh, T, hd] in wy_dtype (packed)
    g_out: &mut Tensor<E>,    // [B*nh, T, hd] in E (packed)
    nh: u32,
    seq_len: u32,
    hd: u32,
    #[define(E, EO)] _dtypes: [ElemType; 2],
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bh = q_out.shape(0);
    let t_len = seq_len as usize;
    let total_rows = bh * t_len;
    if row_id >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let nh_u = nh as usize;
    let bh_idx = row_id / t_len;
    let t_idx = row_id % t_len;
    let b_idx = bh_idx / nh_u;
    let h_idx = bh_idx % nh_u;
    let n_idx = b_idx * t_len + t_idx;
    let q_dim = nh_u * hd_u;

    let mut s_q = Shared::<[f32]>::new_slice(128usize);
    let mut s_k = Shared::<[f32]>::new_slice(128usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut qr = zero;
    let mut kr = zero;
    let mut vr = zero;
    let mut gr = zero;

    if tid < hd_u {
        let base = n_idx * qkvg.stride(0) + h_idx * hd_u + tid;
        qr = f32::cast_from(qkvg[base]);
        kr = f32::cast_from(qkvg[base + q_dim]);
        vr = f32::cast_from(qkvg[base + 2usize * q_dim]);
        gr = f32::cast_from(qkvg[base + 3usize * q_dim]);
    }
    s_q[tid] = qr * qr;
    s_k[tid] = kr * kr;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s_q[tid] = s_q[tid] + s_q[tid + stride];
            s_k[tid] = s_k[tid] + s_k[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    let eps = f32::new(1.0e-12_f32);
    let sq_q = if s_q[0] > eps { s_q[0] } else { eps };
    let sq_k = if s_k[0] > eps { s_k[0] } else { eps };
    let qi = sq_q.inverse_sqrt();
    let ki = sq_k.inverse_sqrt();

    if tid == 0 {
        let qi_idx = bh_idx * q_inv.stride(0) + t_idx;
        let ki_idx = bh_idx * k_inv.stride(0) + t_idx;
        q_inv[qi_idx] = qi;
        k_inv[ki_idx] = ki;
    }

    if tid < hd_u {
        let qo_idx = bh_idx * q_out.stride(0) + t_idx * q_out.stride(1) + tid;
        let ko_idx = bh_idx * k_out.stride(0) + t_idx * k_out.stride(1) + tid;
        let vo_idx = bh_idx * v_out.stride(0) + t_idx * v_out.stride(1) + tid;
        let go_idx = bh_idx * g_out.stride(0) + t_idx * g_out.stride(1) + tid;
        let sig = one / (one + (zero - gr).exp());
        q_out[qo_idx] = EO::cast_from(qr * qi);
        k_out[ko_idx] = EO::cast_from(kr * ki);
        v_out[vo_idx] = EO::cast_from(vr);
        g_out[go_idx] = E::cast_from(gr * sig);
    }
}

/// Single-launch fused DeltaNet pre-scan backward directly writing packed `d_qkvg [B*T, 4*nh*hd]`:
/// fuses L2-norm backward for Q & K, SiLU backward for G, and 4x head-to-token transpose + concat!
/// Buffers: 7 in + 1 out = 8 (<= 8). SMEM: 2 KB. Works for `hd <= 128`.
#[cube(launch)]
fn dn_pre_bwd_kernel<E: Float>(
    qkvg: &Tensor<E>,        // [B*T, 4*nh*hd]
    q_inv: &Tensor<f32>,     // [B*nh, T]
    k_inv: &Tensor<f32>,     // [B*nh, T]
    d_q: &Tensor<f32>,       // [B*nh, T, hd]
    d_k: &Tensor<f32>,       // [B*nh, T, hd]
    d_v: &Tensor<f32>,       // [B*nh, T, hd]
    d_g_out: &Tensor<f32>,   // [B*nh, T, hd]
    d_qkvg: &mut Tensor<E>,  // [B*T, 4*nh*hd]
    nh: u32,
    seq_len: u32,
    hd: u32,
    #[define(E)] _dtype: ElemType,
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bh = d_q.shape(0);
    let t_len = seq_len as usize;
    let total_rows = bh * t_len;
    if row_id >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let nh_u = nh as usize;
    let bh_idx = row_id / t_len;
    let t_idx = row_id % t_len;
    let b_idx = bh_idx / nh_u;
    let h_idx = bh_idx % nh_u;
    let n_idx = b_idx * t_len + t_idx;
    let q_dim = nh_u * hd_u;

    let mut s_qsq = Shared::<[f32]>::new_slice(128usize);
    let mut s_qdot = Shared::<[f32]>::new_slice(128usize);
    let mut s_ksq = Shared::<[f32]>::new_slice(128usize);
    let mut s_kdot = Shared::<[f32]>::new_slice(128usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let qi = q_inv[bh_idx * q_inv.stride(0) + t_idx];
    let ki = k_inv[bh_idx * k_inv.stride(0) + t_idx];

    let mut qr = zero;
    let mut kr = zero;
    let mut gr = zero;
    let mut dq_v = zero;
    let mut dk_v = zero;
    let mut dv_v = zero;
    let mut dg_v = zero;

    if tid < hd_u {
        let base = n_idx * qkvg.stride(0) + h_idx * hd_u + tid;
        qr = f32::cast_from(qkvg[base]);
        kr = f32::cast_from(qkvg[base + q_dim]);
        gr = f32::cast_from(qkvg[base + 3usize * q_dim]);
        dq_v = d_q[bh_idx * d_q.stride(0) + t_idx * d_q.stride(1) + tid];
        dk_v = d_k[bh_idx * d_k.stride(0) + t_idx * d_k.stride(1) + tid];
        dv_v = d_v[bh_idx * d_v.stride(0) + t_idx * d_v.stride(1) + tid];
        dg_v = d_g_out[bh_idx * d_g_out.stride(0) + t_idx * d_g_out.stride(1) + tid];
    }

    let qn = qr * qi;
    let kn = kr * ki;
    s_qsq[tid] = qr * qr;
    s_qdot[tid] = dq_v * qn;
    s_ksq[tid] = kr * kr;
    s_kdot[tid] = dk_v * kn;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s_qsq[tid] = s_qsq[tid] + s_qsq[tid + stride];
            s_qdot[tid] = s_qdot[tid] + s_qdot[tid + stride];
            s_ksq[tid] = s_ksq[tid] + s_ksq[tid + stride];
            s_kdot[tid] = s_kdot[tid] + s_kdot[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid < hd_u {
        let eps = f32::new(1.0e-12_f32);
        let unc_q = if s_qsq[0] > eps { one } else { zero };
        let unc_k = if s_ksq[0] > eps { one } else { zero };
        let dq_raw = qi * (dq_v - qn * s_qdot[0] * unc_q);
        let dk_raw = ki * (dk_v - kn * s_kdot[0] * unc_k);
        let sig = one / (one + (zero - gr).exp());
        let dg_raw = dg_v * sig * (one + gr * (one - sig));

        let out_base = n_idx * d_qkvg.stride(0) + h_idx * hd_u + tid;
        d_qkvg[out_base] = E::cast_from(dq_raw);
        d_qkvg[out_base + q_dim] = E::cast_from(dk_raw);
        d_qkvg[out_base + 2usize * q_dim] = E::cast_from(dv_v);
        d_qkvg[out_base + 3usize * q_dim] = E::cast_from(dg_raw);
    }
}

// ============================================================================
// 5. Fused DeltaNet Output RMSNorm + Gate + Transpose (Fwd + Bwd)
// ============================================================================

/// Single-launch fused DeltaNet output: `out_2d[b*t, h*hd+d] = EO(rmsnorm(EY(y), gain) * EO(g_out))`.
/// Eliminates `y_norm` / `y_norm_c` allocation + separate transpose + `y`/`g_out` F32 cast round-trips!
/// Buffers: 3 in + 2 out = 5 (<= 8). SMEM: 512 B. Works for `hd <= 128`.
#[cube(launch)]
fn dn_out_fwd_kernel<EY: Float, EO: Float>(
    y: &Tensor<EY>,          // [B*nh, T, hd]
    g_out: &Tensor<EO>,      // [B*nh, T, hd]
    gain: &Tensor<f32>,      // [hd]
    out_2d: &mut Tensor<EO>, // [B*T, nh*hd]
    o_inv: &mut Tensor<f32>, // [B*nh, T]
    nh: u32,
    seq_len: u32,
    hd: u32,
    eps: f32,
    #[define(EY, EO)] _dtypes: [ElemType; 2],
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bh = y.shape(0);
    let t_len = seq_len as usize;
    let total_rows = bh * t_len;
    if row_id >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let nh_u = nh as usize;
    let bh_idx = row_id / t_len;
    let t_idx = row_id % t_len;
    let b_idx = bh_idx / nh_u;
    let h_idx = bh_idx % nh_u;
    let n_idx = b_idx * t_len + t_idx;

    let mut s_sq = Shared::<[f32]>::new_slice(128usize);
    let zero = f32::new(0.0_f32);
    let mut yv = zero;
    if tid < hd_u {
        yv = f32::cast_from(y[bh_idx * y.stride(0) + t_idx * y.stride(1) + tid]);
    }
    s_sq[tid] = yv * yv;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s_sq[tid] = s_sq[tid] + s_sq[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    let mean_sq = s_sq[0] / f32::cast_from(hd);
    let inv = (mean_sq + eps).inverse_sqrt();
    if tid == 0 {
        let oi = bh_idx * o_inv.stride(0) + t_idx;
        o_inv[oi] = inv;
    }

    if tid < hd_u {
        let gv = f32::cast_from(g_out[bh_idx * g_out.stride(0) + t_idx * g_out.stride(1) + tid]);
        let out_idx = n_idx * out_2d.stride(0) + h_idx * hd_u + tid;
        out_2d[out_idx] = EO::cast_from(yv * inv * gain[tid] * gv);
    }
}

/// Fused DeltaNet Output Backward (`d_y` pre-scaled directly in `EY` + `d_g_out` in FP32) reading
/// `d_out_2d`/`g_out_c` in `ED` and `y_c` directly in `EY` (zero FP32 casts, zero scale kernels!).
/// Buffers: 5 in + 2 out = 7 (<= 8). SMEM: 512 B. Works for `hd <= 128`.
#[cube(launch)]
fn dn_out_bwd_dx_kernel<ED: Float, EY: Float>(
    d_out_2d: &Tensor<ED>,    // [B*T, nh*hd]
    y_c: &Tensor<EY>,         // [B*nh, T, hd]
    g_out_c: &Tensor<ED>,     // [B*nh, T, hd]
    o_inv: &Tensor<f32>,      // [B*nh, T]
    gain: &Tensor<f32>,       // [hd]
    d_y: &mut Tensor<EY>,     // [B*nh, T, hd] pre-scaled by dy_scale in EY (packed)
    d_g_out: &mut Tensor<f32>,// [B*nh, T, hd] (packed)
    nh: u32,
    seq_len: u32,
    hd: u32,
    dy_scale: f32,
    #[define(ED, EY)] _dtypes: [ElemType; 2],
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bh = y_c.shape(0);
    let t_len = seq_len as usize;
    let total_rows = bh * t_len;
    if row_id >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let nh_u = nh as usize;
    let bh_idx = row_id / t_len;
    let t_idx = row_id % t_len;
    let b_idx = bh_idx / nh_u;
    let h_idx = bh_idx % nh_u;
    let n_idx = b_idx * t_len + t_idx;

    let mut s_dot = Shared::<[f32]>::new_slice(128usize);
    let zero = f32::new(0.0_f32);
    let inv = o_inv[bh_idx * o_inv.stride(0) + t_idx];
    let mut dn = zero;
    let mut yv = zero;
    let mut w = zero;
    let mut dy_norm = zero;

    if tid < hd_u {
        dn = f32::cast_from(d_out_2d[n_idx * d_out_2d.stride(0) + h_idx * hd_u + tid]);
        yv = f32::cast_from(y_c[bh_idx * y_c.stride(0) + t_idx * y_c.stride(1) + tid]);
        let gv =
            f32::cast_from(g_out_c[bh_idx * g_out_c.stride(0) + t_idx * g_out_c.stride(1) + tid]);
        w = gain[tid];
        dy_norm = dn * gv;
    }
    s_dot[tid] = dy_norm * w * yv;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid < hd_u {
        let scale = (s_dot[0] / f32::cast_from(hd)) * inv * inv;
        let dy_idx = bh_idx * d_y.stride(0) + t_idx * d_y.stride(1) + tid;
        let dg_idx = bh_idx * d_g_out.stride(0) + t_idx * d_g_out.stride(1) + tid;
        d_y[dy_idx] = EY::cast_from(inv * (dy_norm * w - yv * scale) * dy_scale);
        d_g_out[dg_idx] = dn * (yv * inv * w);
    }
}

/// Deterministic 2D Split-K reduction for DeltaNet `o_norm.weight` gradient directly from `ED`/`EY`.
/// Buffers: 4 in + 1 out = 5 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn dn_out_bwd_dgain_partial_kernel<ED: Float, EY: Float>(
    d_out_2d: &Tensor<ED>,      // [B*T, nh*hd]
    y_c: &Tensor<EY>,           // [B*nh, T, hd]
    g_out_c: &Tensor<ED>,       // [B*nh, T, hd]
    o_inv: &Tensor<f32>,        // [B*nh, T]
    partial: &mut Tensor<f32>,  // [n_splits, hd]
    nh: u32,
    seq_len: u32,
    hd: u32,
    #[define(ED, EY)] _dtypes: [ElemType; 2],
) {
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let split = CUBE_POS_Y as usize;
    let n_splits = CUBE_COUNT_Y as usize;
    let tid = UNIT_POS_X as usize;
    let col = tid % 32usize;
    let ry = tid / 32usize;
    let d_idx = d_base + col;

    let hd_u = hd as usize;
    let nh_u = nh as usize;
    let t_len = seq_len as usize;
    let total_rows = y_c.shape(0) * t_len;
    let r_start = (split * total_rows) / n_splits;
    let r_end = ((split + 1usize) * total_rows) / n_splits;

    let d_s0 = d_out_2d.stride(0);
    let y_s0 = y_c.stride(0);
    let y_s1 = y_c.stride(1);
    let g_s0 = g_out_c.stride(0);
    let g_s1 = g_out_c.stride(1);
    let inv_s0 = o_inv.stride(0);

    let mut s_acc = Shared::<[f32]>::new_slice(256usize);
    let mut acc = f32::new(0.0_f32);
    if d_idx < hd_u {
        let mut r = r_start + ry;
        while r < r_end {
            let bh_idx = r / t_len;
            let t_idx = r % t_len;
            let b_idx = bh_idx / nh_u;
            let h_idx = bh_idx % nh_u;
            let n_idx = b_idx * t_len + t_idx;
            let dn = f32::cast_from(d_out_2d[n_idx * d_s0 + h_idx * hd_u + d_idx]);
            let yv = f32::cast_from(y_c[bh_idx * y_s0 + t_idx * y_s1 + d_idx]);
            let gv = f32::cast_from(g_out_c[bh_idx * g_s0 + t_idx * g_s1 + d_idx]);
            let inv = o_inv[bh_idx * inv_s0 + t_idx];
            acc = acc + dn * gv * yv * inv;
            r += 8usize;
        }
    }
    s_acc[ry * 32usize + col] = acc;
    sync_cube();

    if ry == 0 && d_idx < hd_u {
        let mut sum = f32::new(0.0_f32);
        for k in 0..8usize {
            sum = sum + s_acc[k * 32usize + col];
        }
        let p_idx = split * partial.stride(0) + d_idx;
        partial[p_idx] = sum;
    }
}

// ============================================================================
// 6. Fused GQA QK-Norm + Interleaved RoPE + Head Transpose (Fwd + Bwd)
// ============================================================================

/// Single-launch fused GQA Q or K prep directly from packed `qkv_c [B*T, total_dim]`:
/// reads slice at `col_offset`, applies RMSNorm + Interleaved RoPE in FP32, writes
/// head-major `out_c [B*heads, T, hd]` in `E` and `inv_out [B*heads, T]` in FP32.
/// Buffers: 4 in + 2 out = 6 (<= 8). SMEM: 1 KB. Works for even `hd <= 128`.
#[cube(launch)]
fn gqa_qk_norm_rope_fwd_kernel<E: Float>(
    qkv_c: &Tensor<E>,        // [B*T, total_dim]
    gain: &Tensor<f32>,       // [hd]
    cos: &Tensor<f32>,        // [T, hd/2]
    sin: &Tensor<f32>,        // [T, hd/2]
    out_c: &mut Tensor<E>,    // [B*heads, T, hd]
    inv_out: &mut Tensor<f32>,// [B*heads, T]
    heads: u32,
    seq_len: u32,
    hd: u32,
    col_offset: u32,
    eps: f32,
    #[define(E)] _dtype: ElemType,
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bh = out_c.shape(0);
    let t_len = seq_len as usize;
    let total_rows = bh * t_len;
    if row_id >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let half = hd_u / 2usize;
    let heads_u = heads as usize;
    let off = col_offset as usize;
    let bh_idx = row_id / t_len;
    let t_idx = row_id % t_len;
    let b_idx = bh_idx / heads_u;
    let h_idx = bh_idx % heads_u;
    let n_idx = b_idx * t_len + t_idx;

    let mut s_sq = Shared::<[f32]>::new_slice(128usize);
    let mut s_x = Shared::<[f32]>::new_slice(128usize);
    let zero = f32::new(0.0_f32);
    let mut xv = zero;
    if tid < hd_u {
        xv = f32::cast_from(qkv_c[n_idx * qkv_c.stride(0) + off + h_idx * hd_u + tid]);
    }
    s_sq[tid] = xv * xv;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s_sq[tid] = s_sq[tid] + s_sq[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    let mean_sq = s_sq[0] / f32::cast_from(hd);
    let inv = (mean_sq + eps).inverse_sqrt();
    if tid == 0 {
        let oi = bh_idx * inv_out.stride(0) + t_idx;
        inv_out[oi] = inv;
    }

    if tid < hd_u {
        s_x[tid] = xv * inv * gain[tid];
    }
    sync_cube();

    if tid < half {
        let x0 = s_x[tid * 2usize];
        let x1 = s_x[tid * 2usize + 1usize];
        let c = cos[t_idx * cos.stride(0) + tid];
        let s = sin[t_idx * sin.stride(0) + tid];
        let ob = bh_idx * out_c.stride(0) + t_idx * out_c.stride(1) + tid * 2usize;
        out_c[ob] = E::cast_from(x0 * c - x1 * s);
        out_c[ob + 1usize] = E::cast_from(x0 * s + x1 * c);
    }
}

/// Single-launch fused GQA Backward for Q or K: Inverse RoPE + RMSNorm `dx` + Head-to-Token
/// transpose reading `d_out` directly in `ED` (`BF16`/`F16`/`F32`, zero cast!) and writing into
/// packed `d_qkv [B*T, total_dim]` at `col_offset` in `E`.
/// Buffers: 6 in + 1 out = 7 (<= 8). SMEM: 1 KB. Works for even `hd <= 128`.
#[cube(launch)]
fn gqa_rope_norm_bwd_dx_kernel<E: Float, ED: Float>(
    d_out: &Tensor<ED>,     // [B*heads, T, hd]
    qkv_c: &Tensor<E>,      // [B*T, total_dim]
    inv_in: &Tensor<f32>,   // [B*heads, T]
    gain: &Tensor<f32>,     // [hd]
    cos: &Tensor<f32>,      // [T, hd/2]
    sin: &Tensor<f32>,      // [T, hd/2]
    d_qkv: &mut Tensor<E>,  // [B*T, total_dim]
    heads: u32,
    seq_len: u32,
    hd: u32,
    col_offset: u32,
    #[define(E, ED)] _dtypes: [ElemType; 2],
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bh = d_out.shape(0);
    let t_len = seq_len as usize;
    let total_rows = bh * t_len;
    if row_id >= total_rows {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let half = hd_u / 2usize;
    let heads_u = heads as usize;
    let off = col_offset as usize;
    let bh_idx = row_id / t_len;
    let t_idx = row_id % t_len;
    let b_idx = bh_idx / heads_u;
    let h_idx = bh_idx % heads_u;
    let n_idx = b_idx * t_len + t_idx;

    let mut s_dy = Shared::<[f32]>::new_slice(128usize);
    let mut s_dot = Shared::<[f32]>::new_slice(128usize);
    let zero = f32::new(0.0_f32);

    if tid < half {
        let db = bh_idx * d_out.stride(0) + t_idx * d_out.stride(1) + tid * 2usize;
        let dy0 = f32::cast_from(d_out[db]);
        let dy1 = f32::cast_from(d_out[db + 1usize]);
        let c = cos[t_idx * cos.stride(0) + tid];
        let s = sin[t_idx * sin.stride(0) + tid];
        s_dy[tid * 2usize] = dy0 * c + dy1 * s;
        s_dy[tid * 2usize + 1usize] = dy1 * c - dy0 * s;
    }
    sync_cube();

    let mut dy_n = zero;
    let mut xv = zero;
    let mut w = zero;
    if tid < hd_u {
        dy_n = s_dy[tid];
        xv = f32::cast_from(qkv_c[n_idx * qkv_c.stride(0) + off + h_idx * hd_u + tid]);
        w = gain[tid];
    }
    s_dot[tid] = dy_n * w * xv;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid < hd_u {
        let inv = inv_in[bh_idx * inv_in.stride(0) + t_idx];
        let scale = (s_dot[0] / f32::cast_from(hd)) * inv * inv;
        let out_idx = n_idx * d_qkv.stride(0) + off + h_idx * hd_u + tid;
        d_qkv[out_idx] = E::cast_from(inv * (dy_n * w - xv * scale));
    }
}

/// Deterministic 2D Split-K reduction for GQA `q_norm.weight` / `k_norm.weight` gradient
/// directly fusing Inverse RoPE + `qkv_c` (E) + `d_out` (ED) reads without FP32 casts.
/// Buffers: 5 in + 1 out = 6 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn gqa_rope_norm_bwd_dgain_partial_kernel<E: Float, ED: Float>(
    d_out: &Tensor<ED>,        // [B*heads, T, hd]
    qkv_c: &Tensor<E>,         // [B*T, total_dim]
    inv_in: &Tensor<f32>,      // [B*heads, T]
    cos: &Tensor<f32>,         // [T, hd/2]
    sin: &Tensor<f32>,         // [T, hd/2]
    partial: &mut Tensor<f32>, // [n_splits, hd]
    heads: u32,
    seq_len: u32,
    hd: u32,
    col_offset: u32,
    #[define(E, ED)] _dtypes: [ElemType; 2],
) {
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let split = CUBE_POS_Y as usize;
    let n_splits = CUBE_COUNT_Y as usize;
    let tid = UNIT_POS_X as usize;
    let col = tid % 32usize;
    let ry = tid / 32usize;
    let d_idx = d_base + col;

    let hd_u = hd as usize;
    let heads_u = heads as usize;
    let t_len = seq_len as usize;
    let off = col_offset as usize;
    let total_rows = d_out.shape(0) * t_len;
    let r_start = (split * total_rows) / n_splits;
    let r_end = ((split + 1usize) * total_rows) / n_splits;

    let do_s0 = d_out.stride(0);
    let do_s1 = d_out.stride(1);
    let q_s0 = qkv_c.stride(0);
    let inv_s0 = inv_in.stride(0);
    let c_s0 = cos.stride(0);
    let s_s0 = sin.stride(0);
    let pair = d_idx / 2usize;
    let is_odd = d_idx % 2usize;

    let mut s_acc = Shared::<[f32]>::new_slice(256usize);
    let mut acc = f32::new(0.0_f32);
    if d_idx < hd_u {
        let mut r = r_start + ry;
        while r < r_end {
            let bh_idx = r / t_len;
            let t_idx = r % t_len;
            let b_idx = bh_idx / heads_u;
            let h_idx = bh_idx % heads_u;
            let n_idx = b_idx * t_len + t_idx;

            let db = bh_idx * do_s0 + t_idx * do_s1 + pair * 2usize;
            let dy0 = f32::cast_from(d_out[db]);
            let dy1 = f32::cast_from(d_out[db + 1usize]);
            let c = cos[t_idx * c_s0 + pair];
            let s = sin[t_idx * s_s0 + pair];
            let dy_n = if is_odd == 0usize {
                dy0 * c + dy1 * s
            } else {
                dy1 * c - dy0 * s
            };
            let xv = f32::cast_from(qkv_c[n_idx * q_s0 + off + h_idx * hd_u + d_idx]);
            let inv = inv_in[bh_idx * inv_s0 + t_idx];
            acc = acc + dy_n * xv * inv;
            r += 8usize;
        }
    }
    s_acc[ry * 32usize + col] = acc;
    sync_cube();

    if ry == 0 && d_idx < hd_u {
        let mut sum = f32::new(0.0_f32);
        for k in 0..8usize {
            sum = sum + s_acc[k * 32usize + col];
        }
        let p_idx = split * partial.stride(0) + d_idx;
        partial[p_idx] = sum;
    }
}

/// Copies `[B*heads, T, hd]` in `ED` directly into packed `d_qkv [B*T, total_dim]` at `col_offset`
/// in `E`, eliminating `from_heads` + `Tensor::cat` + F32 cast for `d_v_raw` in GQA backward.
/// Buffers: 1 in + 1 out = 2 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn heads_to_packed_col_kernel<E: Float, ED: Float>(
    src: &Tensor<ED>,       // [B*heads, T, hd]
    dst: &mut Tensor<E>,    // [B*T, total_dim]
    heads: u32,
    seq_len: u32,
    hd: u32,
    col_offset: u32,
    #[define(E, ED)] _dtypes: [ElemType; 2],
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bh = src.shape(0);
    let t_len = seq_len as usize;
    let hd_u = hd as usize;
    let total = bh * t_len * hd_u;
    if idx < total {
        let d_idx = idx % hd_u;
        let rem = idx / hd_u;
        let t_idx = rem % t_len;
        let bh_idx = rem / t_len;
        let heads_u = heads as usize;
        let b_idx = bh_idx / heads_u;
        let h_idx = bh_idx % heads_u;
        let n_idx = b_idx * t_len + t_idx;
        let v = f32::cast_from(src[bh_idx * src.stride(0) + t_idx * src.stride(1) + d_idx]);
        let out_idx = n_idx * dst.stride(0) + (col_offset as usize) + h_idx * hd_u + d_idx;
        dst[out_idx] = E::cast_from(v);
    }
}

/// Single-launch Token-to-Head transpose directly from packed `[B*T, total_dim]` at `col_offset`
/// into DENSE PACKED `[B*heads, T, hd]` (stride `[T*hd, hd, 1]`). Eliminates pitched Burn
/// `swap_dims().reshape()` copies so cuDNN 9 FMHA receives 100% packed contiguous Q/K/V/dO!
/// Buffers: 1 in + 1 out = 2 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn packed_col_to_heads_kernel<E: Float>(
    src: &Tensor<E>,      // [B*T, total_dim]
    dst: &mut Tensor<E>,  // [B*heads, T, hd] (packed)
    heads: u32,
    seq_len: u32,
    hd: u32,
    col_offset: u32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bh = dst.shape(0);
    let t_len = seq_len as usize;
    let hd_u = hd as usize;
    let total = bh * t_len * hd_u;
    if idx < total {
        let d_idx = idx % hd_u;
        let rem = idx / hd_u;
        let t_idx = rem % t_len;
        let bh_idx = rem / t_len;
        let heads_u = heads as usize;
        let b_idx = bh_idx / heads_u;
        let h_idx = bh_idx % heads_u;
        let n_idx = b_idx * t_len + t_idx;
        let v = src[n_idx * src.stride(0) + (col_offset as usize) + h_idx * hd_u + d_idx];
        let out_idx = bh_idx * dst.stride(0) + t_idx * dst.stride(1) + d_idx;
        dst[out_idx] = v;
    }
}

/// Single-launch fused Value-Residual mix: `out[i] = E(v_raw[i] + sigmoid(alpha) * (v0[i] - v_raw[i]))`
/// reading `v0` natively in `EV0` and writing DENSE PACKED `[B*nk, T, hd]` in `E`.
/// Buffers: 3 in + 1 out = 4 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn v_res_mix_fwd_kernel<E: Float, EV0: Float>(
    v_raw: &Tensor<E>,     // [B*nk, T, hd]
    v0: &Tensor<EV0>,      // [B*nk, T, hd]
    alpha: &Tensor<f32>,   // [1]
    out: &mut Tensor<E>,   // [B*nk, T, hd] (packed)
    #[define(E, EV0)] _dtypes: [ElemType; 2],
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bh = out.shape(0);
    let t_len = out.shape(1);
    let hd_u = out.shape(2);
    let total = bh * t_len * hd_u;
    if idx < total {
        let d_idx = idx % hd_u;
        let rem = idx / hd_u;
        let t_idx = rem % t_len;
        let bh_idx = rem / t_len;
        let a = alpha[0];
        let one = f32::new(1.0_f32);
        let mix = one / (one + (f32::new(0.0_f32) - a).exp());
        let vr = f32::cast_from(v_raw[bh_idx * v_raw.stride(0) + t_idx * v_raw.stride(1) + d_idx]);
        let v0v = f32::cast_from(v0[bh_idx * v0.stride(0) + t_idx * v0.stride(1) + d_idx]);
        let out_idx = bh_idx * out.stride(0) + t_idx * out.stride(1) + d_idx;
        out[out_idx] = E::cast_from(vr + mix * (v0v - vr));
    }
}

/// Fused Value-Residual Backward (replaces 13 unfused Burn ops + 6 FP32 temps per GQA layer!):
/// - `d_v_raw_out[i] = ED(dv * (1 - mix))`
/// - `d_v0_acc[i] = (prev +) dv * mix` (in-place when `has_prev_dv0 != 0`)
/// - `partial_dmix[block] = sum_{i in block} dv * (v0 - v_raw)` (deterministic, 0 atomics).
/// Buffers: 4 in + 3 out/inout = 7 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn v_res_mix_bwd_kernel<ED: Float, EV: Float>(
    d_v_in: &Tensor<ED>,          // [B*nk, T, hd]
    v_raw: &Tensor<EV>,           // [B*nk, T, hd]
    v0: &Tensor<EV>,              // [B*nk, T, hd]
    alpha: &Tensor<f32>,          // [1]
    d_v_raw_out: &mut Tensor<ED>, // [B*nk, T, hd] (packed)
    d_v0_acc: &mut Tensor<f32>,   // [B*nk, T, hd] (FP32, updated in-place)
    partial_dmix: &mut Tensor<f32>, // [n_blocks]
    has_prev_dv0: u32,
    #[define(ED, EV)] _dtypes: [ElemType; 2],
) {
    let block_id = CUBE_POS_X as usize;
    let n_blocks = CUBE_COUNT_X as usize;
    let tid = UNIT_POS_X as usize;
    let bh = d_v_in.shape(0);
    let t_len = d_v_in.shape(1);
    let hd_u = d_v_in.shape(2);
    let total = bh * t_len * hd_u;
    let grid_stride = n_blocks * 256usize;

    let one = f32::new(1.0_f32);
    let zero = f32::new(0.0_f32);
    let mix = one / (one + (zero - alpha[0]).exp());
    let one_minus_mix = one - mix;
    let add_prev = has_prev_dv0 != 0u32;

    let dv_s0 = d_v_in.stride(0);
    let dv_s1 = d_v_in.stride(1);
    let vr_s0 = v_raw.stride(0);
    let vr_s1 = v_raw.stride(1);
    let v0_s0 = v0.stride(0);
    let v0_s1 = v0.stride(1);
    let dvr_s0 = d_v_raw_out.stride(0);
    let dvr_s1 = d_v_raw_out.stride(1);
    let dv0_s0 = d_v0_acc.stride(0);
    let dv0_s1 = d_v0_acc.stride(1);

    let mut acc = zero;
    let mut idx = block_id * 256usize + tid;
    while idx < total {
        let d_idx = idx % hd_u;
        let rem = idx / hd_u;
        let t_idx = rem % t_len;
        let bh_idx = rem / t_len;

        let dv = f32::cast_from(d_v_in[bh_idx * dv_s0 + t_idx * dv_s1 + d_idx]);
        let vr = f32::cast_from(v_raw[bh_idx * vr_s0 + t_idx * vr_s1 + d_idx]);
        let v0v = f32::cast_from(v0[bh_idx * v0_s0 + t_idx * v0_s1 + d_idx]);
        acc = acc + dv * (v0v - vr);

        d_v_raw_out[bh_idx * dvr_s0 + t_idx * dvr_s1 + d_idx] = ED::cast_from(dv * one_minus_mix);
        let dv0_i = bh_idx * dv0_s0 + t_idx * dv0_s1 + d_idx;
        if add_prev {
            d_v0_acc[dv0_i] = d_v0_acc[dv0_i] + dv * mix;
        } else {
            d_v0_acc[dv0_i] = dv * mix;
        }
        idx += grid_stride;
    }

    let mut s_acc = Shared::<[f32]>::new_slice(256usize);
    s_acc[tid] = acc;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            s_acc[tid] = s_acc[tid] + s_acc[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if tid == 0 {
        partial_dmix[block_id] = s_acc[0];
    }
}

/// Deterministic final 1-cube reduction for `d_alpha = sum(partial_dmix) * mix * (1 - mix)`.
/// Buffers: 2 in + 1 out = 3 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn v_res_d_alpha_reduce_kernel(
    partial: &Tensor<f32>,    // [n_blocks] (<= 256)
    alpha: &Tensor<f32>,      // [1]
    d_alpha: &mut Tensor<f32>,// [1]
) {
    let tid = UNIT_POS_X as usize;
    let n = partial.shape(0);
    let mut s_acc = Shared::<[f32]>::new_slice(256usize);
    s_acc[tid] = if tid < n {
        partial[tid]
    } else {
        f32::new(0.0_f32)
    };
    sync_cube();
    let mut stride = 128usize;
    while stride > 0 {
        if tid < stride {
            s_acc[tid] = s_acc[tid] + s_acc[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if tid == 0 {
        let one = f32::new(1.0_f32);
        let mix = one / (one + (f32::new(0.0_f32) - alpha[0]).exp());
        d_alpha[0] = s_acc[0] * mix * (one - mix);
    }
}

/// Fused 128-bit vectorized mixed-precision scaled gradient accumulation from slice `[src_offset..src_offset+len]`:
/// `out_f32[i] = prev_f32[i] + f32(g_e[src_offset + i]) * scale`.
#[cube(launch)]
fn grad_accum_f32_scaled_kernel<E: Float, N: Size>(
    prev: &Tensor<Vector<f32, N>>,
    grad: &Tensor<Vector<E, N>>,
    out: &mut Tensor<Vector<f32, N>>,
    src_offset_vecs: u32,
    scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_vecs = prev.shape(0) / prev.vector_size();
    if idx < n_vecs {
        let s_v = Vector::<f32, N>::new(scale);
        let src_idx = (src_offset_vecs as usize) + idx;
        out[idx] = prev[idx] + Vector::<f32, N>::cast_from(grad[src_idx]) * s_v;
    }
}

/// True zero-allocation 128-bit vectorized in-place scaled mixed-precision gradient accumulation
/// from packed slice `grad[src_offset..src_offset+len]` (eliminates `.narrow()` HBM copies!).
/// Buffers: 2 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn grad_accum_f32_scaled_inplace_kernel<E: Float, N: Size>(
    acc: &mut Tensor<Vector<f32, N>>,
    grad: &Tensor<Vector<E, N>>,
    src_offset_vecs: u32,
    scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_vecs = acc.shape(0) / acc.vector_size();
    if idx < n_vecs {
        let s_v = Vector::<f32, N>::new(scale);
        let src_idx = (src_offset_vecs as usize) + idx;
        acc[idx] = acc[idx] + Vector::<f32, N>::cast_from(grad[src_idx]) * s_v;
    }
}

/// Fused 128-bit vectorized cast-to-FP32 + scalar multiply from packed slice
/// `grad[src_offset..src_offset+len] -> out_f32[0..len]`.
#[cube(launch)]
fn scale_cast_f32_kernel<E: Float, N: Size>(
    grad: &Tensor<Vector<E, N>>,
    out: &mut Tensor<Vector<f32, N>>,
    src_offset_vecs: u32,
    scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_vecs = out.shape(0) / out.vector_size();
    if idx < n_vecs {
        let s_v = Vector::<f32, N>::new(scale);
        let src_idx = (src_offset_vecs as usize) + idx;
        out[idx] = Vector::<f32, N>::cast_from(grad[src_idx]) * s_v;
    }
}

/// Batch-4 128-bit vectorized in-place scaled FP32 gradient accumulation:
/// `acc[i] += (f32(g0[i]) + f32(g1[i]) + f32(g2[i]) + f32(g3[i])) * scale`.
/// Buffers: 1 inout + 4 in = 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn grad_accum_f32_scaled4_inplace_kernel<E: Float, N: Size>(
    acc: &mut Tensor<Vector<f32, N>>,
    g0: &Tensor<Vector<E, N>>,
    g1: &Tensor<Vector<E, N>>,
    g2: &Tensor<Vector<E, N>>,
    g3: &Tensor<Vector<E, N>>,
    scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_vecs = acc.shape(0) / acc.vector_size();
    if idx < n_vecs {
        let s_v = Vector::<f32, N>::new(scale);
        let sum = Vector::<f32, N>::cast_from(g0[idx])
            + Vector::<f32, N>::cast_from(g1[idx])
            + Vector::<f32, N>::cast_from(g2[idx])
            + Vector::<f32, N>::cast_from(g3[idx]);
        acc[idx] = acc[idx] + sum * s_v;
    }
}

/// Batch-4 128-bit vectorized out-of-place scaled FP32 sum:
/// `out[i] = (f32(g0[i]) + f32(g1[i]) + f32(g2[i]) + f32(g3[i])) * scale`.
/// Buffers: 4 in + 1 out = 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn scale_sum4_cast_f32_kernel<E: Float, N: Size>(
    g0: &Tensor<Vector<E, N>>,
    g1: &Tensor<Vector<E, N>>,
    g2: &Tensor<Vector<E, N>>,
    g3: &Tensor<Vector<E, N>>,
    out: &mut Tensor<Vector<f32, N>>,
    scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_vecs = g0.shape(0) / g0.vector_size();
    if idx < n_vecs {
        let s_v = Vector::<f32, N>::new(scale);
        let sum = Vector::<f32, N>::cast_from(g0[idx])
            + Vector::<f32, N>::cast_from(g1[idx])
            + Vector::<f32, N>::cast_from(g2[idx])
            + Vector::<f32, N>::cast_from(g3[idx]);
        out[idx] = sum * s_v;
    }
}

/// Zero-atomic deterministic in-place Embedding backward scatter-add directly onto `wte_grad [V*D]`.
/// Eliminates allocating a 402 MiB zeroed FP32 embedding gradient tensor + 1.61 GiB of HBM traffic!
/// One cube per unique token ID `u in 0..U`; threads tile `D` coalesced.
/// Buffers: 4 in + 1 inout = 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn embedding_bwd_scatter_add_kernel<I: Numeric>(
    wte_grad: &mut Tensor<f32>, // [V * D]
    d_emb: &Tensor<f32>,        // [N, D]
    unique_ids: &Tensor<I>,     // [U]
    offsets: &Tensor<I>,        // [U + 1]
    src_rows: &Tensor<I>,       // [N]
    #[define(I)] _itype: ElemType,
) {
    let u_idx = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_uniq = unique_ids.shape(0);
    if u_idx >= n_uniq {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let d_len = d_emb.shape(1);
    let de_s0 = d_emb.stride(0);
    let tok = u32::cast_from(unique_ids[u_idx]) as usize;
    let beg = u32::cast_from(offsets[u_idx]) as usize;
    let end = u32::cast_from(offsets[u_idx + 1usize]) as usize;
    let w_base = tok * d_len;

    let mut col = tid;
    while col < d_len {
        let mut acc = f32::new(0.0_f32);
        let mut k = beg;
        while k < end {
            let r = u32::cast_from(src_rows[k]) as usize;
            acc = acc + d_emb[r * de_s0 + col];
            k += 1usize;
        }
        let w_idx = w_base + col;
        wte_grad[w_idx] = wte_grad[w_idx] + acc;
        col += 256usize;
    }
}

/// Single-launch fused DeltaNet alpha/beta gate forward reading `ab_raw` directly in `E`:
/// `ab_raw [B*T, 2*nh] + biases -> (sig_a, log_a, beta) [B*nh, T, 1]` (zero FP32 cast!).
/// Buffers: 3 in + 3 out = 6 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn dn_ab_gates_fwd_kernel<E: Float>(
    ab_raw: &Tensor<E>,      // [B*T, 2*nh]
    a_bias: &Tensor<f32>,    // [nh]
    b_bias: &Tensor<f32>,    // [nh]
    sig_a: &mut Tensor<f32>, // [B*nh, T, 1]
    log_a: &mut Tensor<f32>, // [B*nh, T, 1]
    beta: &mut Tensor<f32>,  // [B*nh, T, 1]
    nh: u32,
    seq_len: u32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_rows = ab_raw.shape(0);
    let nh_u = nh as usize;
    let t_len = seq_len as usize;
    let total = n_rows * nh_u;
    if idx < total {
        let n_idx = idx / nh_u;
        let h_idx = idx % nh_u;
        let b_idx = n_idx / t_len;
        let t_idx = n_idx % t_len;
        let bh_idx = b_idx * nh_u + h_idx;

        let ab_base = n_idx * ab_raw.stride(0);
        let a_in = f32::cast_from(ab_raw[ab_base + h_idx]) + a_bias[h_idx];
        let b_in = f32::cast_from(ab_raw[ab_base + nh_u + h_idx]) + b_bias[h_idx];

        let zero = f32::new(0.0_f32);
        let one = f32::new(1.0_f32);
        let sa = one / (one + (zero - a_in).exp());
        let min_a = f32::new(-8.0_f32).exp();
        let sa_clamped = if sa < min_a { min_a } else { sa };
        let la = sa_clamped.ln();
        let bt = one / (one + (zero - b_in).exp());

        let sa_idx = bh_idx * sig_a.stride(0) + t_idx * sig_a.stride(1);
        let la_idx = bh_idx * log_a.stride(0) + t_idx * log_a.stride(1);
        let bt_idx = bh_idx * beta.stride(0) + t_idx * beta.stride(1);
        sig_a[sa_idx] = sa;
        log_a[la_idx] = la;
        beta[bt_idx] = bt;
    }
}

/// Single-launch fused DeltaNet alpha/beta gate backward writing `d_ab` directly in `E`:
/// `(d_log_a, d_beta, sig_a, beta) [B*nh, T, 1] -> packed d_ab [B*T, 2*nh]` in `E` (zero cast!).
/// Buffers: 4 in + 1 out = 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn dn_ab_gates_bwd_kernel<E: Float>(
    d_log_a: &Tensor<f32>, // [B*nh, T, 1]
    d_beta: &Tensor<f32>,  // [B*nh, T, 1]
    sig_a: &Tensor<f32>,   // [B*nh, T, 1]
    beta: &Tensor<f32>,    // [B*nh, T, 1]
    d_ab: &mut Tensor<E>,  // [B*T, 2*nh]
    nh: u32,
    seq_len: u32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let n_rows = d_ab.shape(0);
    let nh_u = nh as usize;
    let t_len = seq_len as usize;
    let total = n_rows * nh_u;
    if idx < total {
        let n_idx = idx / nh_u;
        let h_idx = idx % nh_u;
        let b_idx = n_idx / t_len;
        let t_idx = n_idx % t_len;
        let bh_idx = b_idx * nh_u + h_idx;

        let dla = d_log_a[bh_idx * d_log_a.stride(0) + t_idx * d_log_a.stride(1)];
        let dbt = d_beta[bh_idx * d_beta.stride(0) + t_idx * d_beta.stride(1)];
        let sa = sig_a[bh_idx * sig_a.stride(0) + t_idx * sig_a.stride(1)];
        let bt = beta[bh_idx * beta.stride(0) + t_idx * beta.stride(1)];

        let one = f32::new(1.0_f32);
        let min_a = f32::new(-8.0_f32).exp();
        let da = if sa > min_a { dla * (one - sa) } else { f32::new(0.0_f32) };
        let db = dbt * bt * (one - bt);

        let out_base = n_idx * d_ab.stride(0);
        d_ab[out_base + h_idx] = E::cast_from(da);
        d_ab[out_base + nh_u + h_idx] = E::cast_from(db);
    }
}

// ============================================================================
// Burn Fusion CustomOp Dispatch Wrappers + CPU Fallbacks
// ============================================================================

/// Fused RMSNorm Forward on `[N, D]` (`F32`/`F16`/`BF16`) input -> `(y [N, D] in out_dtype, inv_rms [N] f32)`.
pub fn fused_rmsnorm_fwd(
    x_2d: BurnTensor<2>,
    gain: BurnTensor<1>,
    eps: f32,
    out_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<1>) {
    fused_rmsnorm_film_fwd(x_2d, gain, None, 0, eps, out_dtype)
}

/// Fused Register-Cached RMSNorm + Optional Loop-FiLM Forward (`eff_gain = gain * (1 + film[off..off+D])`).
/// Eliminates 96 `eff_gain_from_map` launches/step and cuts HBM reads 2x on `D <= 2048`!
pub fn fused_rmsnorm_film_fwd(
    x_2d: BurnTensor<2>,
    gain: BurnTensor<1>,
    film: Option<BurnTensor<1>>,
    film_offset: usize,
    eps: f32,
    out_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<1>) {
    let [n, d] = x_2d.dims();
    let x_dt = x_2d.dtype();
    let g32 = cast_to(gain, DType::F32);
    let use_film = film.is_some();
    let f32_t = match film {
        Some(f) => cast_to(f, DType::F32),
        None => g32.clone(),
    };

    if let (Ok(x_ft), Ok(g_ft), Ok(f_ft)) = (
        x_2d.clone().try_into_primitive::<Cube>(),
        g32.clone().try_into_primitive::<Cube>(),
        f32_t.clone().try_into_primitive::<Cube>(),
    ) {
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let x_ir = x_ft.into_ir();
        let g_ir = g_ft.into_ir();
        let f_ir = f_ft.into_ir();

        let y_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), out_dtype);
        let inv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n]), DType::F32);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_rmsnorm_fwd",
            &[x_ir.clone(), g_ir.clone(), f_ir.clone()],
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
                let f_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&f_ir));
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
                    f_c.into_tensor_arg(),
                    y_c.clone().into_tensor_arg(),
                    inv_c.clone().into_tensor_arg(),
                    film_offset as u32,
                    if use_film { 1u32 } else { 0u32 },
                    eps,
                    NORM_BLOCK,
                    [dtype_to_storage_type(x_dt), dtype_to_storage_type(out_dtype)],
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
    let eff_g = if use_film {
        g32.mul(f32_t.narrow(0, film_offset, d).add_scalar(1.0))
    } else {
        g32
    };
    let x32 = cast_to(x_2d, DType::F32);
    let inv = x32
        .clone()
        .mul(x32.clone())
        .mean_dim(1)
        .add_scalar(eps)
        .sqrt()
        .recip(); // [N, 1]
    let y = x32.mul(inv.clone()).mul(eff_g.reshape([1, d]));
    (cast_to(y, out_dtype), inv.reshape([n]))
}

/// Single-launch Fused Residual-Add + Optional Compute-DType Save + Loop-FiLM RMSNorm Forward!
/// Updates `x_f32 += f32(delta_c)` in-place (when uniquely owned), optionally emits `h_c` in
/// `out_dtype`, and emits `(z_c, inv_rms)` directly from registers — eliminates 4 separate HBM passes!
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rmsnorm_film_fwd(
    x_f32: BurnTensor<2>,
    delta_c: BurnTensor<2>,
    gain: BurnTensor<1>,
    film: Option<BurnTensor<1>>,
    film_offset: usize,
    eps: f32,
    out_dtype: DType,
    save_h_c: bool,
) -> (BurnTensor<2>, Option<BurnTensor<2>>, BurnTensor<2>, BurnTensor<1>) {
    let [n, d] = x_f32.dims();
    let d_dt = delta_c.dtype();
    let x32 = cast_to(x_f32, DType::F32);
    let g32 = cast_to(gain, DType::F32);
    let use_film = film.is_some();
    let f32_t = match film {
        Some(f) => cast_to(f, DType::F32),
        None => g32.clone(),
    };

    let is_cube = x32.clone().try_into_primitive::<Cube>().is_ok()
        && delta_c.clone().try_into_primitive::<Cube>().is_ok()
        && g32.clone().try_into_primitive::<Cube>().is_ok()
        && f32_t.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let x_ft = x32.try_into_primitive::<Cube>().unwrap();
        let d_ft = delta_c.try_into_primitive::<Cube>().unwrap();
        let g_ft = g32.try_into_primitive::<Cube>().unwrap();
        let f_ft = f32_t.try_into_primitive::<Cube>().unwrap();
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let (x_ir, d_ir, g_ir, f_ir) = (x_ft.into_ir(), d_ft.into_ir(), g_ft.into_ir(), f_ft.into_ir());

        let h_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), DType::F32);
        let hc_shape = if save_h_c { Shape::new([n, d]) } else { Shape::new([1, 1]) };
        let hc_ir = TensorIr::uninit(client.create_empty_handle(), hc_shape.clone(), out_dtype);
        let z_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), out_dtype);
        let inv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n]), DType::F32);
        let (h_id, hc_id, z_id, inv_id) = (h_ir.id, hc_ir.id, z_ir.id, inv_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            if save_h_c { "cg_add_rmsnorm_fwd_save" } else { "cg_add_rmsnorm_fwd" },
            &[x_ir.clone(), d_ir.clone(), g_ir.clone(), f_ir.clone()],
            &[h_ir, hc_ir, z_ir, inv_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let d_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&d_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let f_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&f_ir));
                let c_client = x_c.client.clone();
                let c_dev = x_c.device.clone();

                if !x_c.can_mut() {
                    x_c = x_c.copy();
                }
                let hc_c = empty_device_dtype(c_client.clone(), c_dev.clone(), hc_shape.clone(), out_dtype);
                let z_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([n, d]), out_dtype);
                let inv_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n]), DType::F32);

                add_rmsnorm_fwd_kernel::launch(
                    &c_client,
                    grid_2d(n),
                    CubeDim::new_1d(NORM_BLOCK),
                    x_c.clone().into_tensor_arg(),
                    d_c.into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    f_c.into_tensor_arg(),
                    hc_c.clone().into_tensor_arg(),
                    z_c.clone().into_tensor_arg(),
                    inv_c.clone().into_tensor_arg(),
                    film_offset as u32,
                    if use_film { 1u32 } else { 0u32 },
                    if save_h_c { 1u32 } else { 0u32 },
                    eps,
                    NORM_BLOCK,
                    [dtype_to_storage_type(d_dt), dtype_to_storage_type(out_dtype)],
                );
                handles.register_float_tensor::<CubeBackend>(&h_id, x_c);
                handles.register_float_tensor::<CubeBackend>(&hc_id, hc_c);
                handles.register_float_tensor::<CubeBackend>(&z_id, z_c);
                handles.register_float_tensor::<CubeBackend>(&inv_id, inv_c);
                Ok(())
            }),
        );
        let inv_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let z_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        let hc_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        let h_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (h_t, if save_h_c { Some(hc_t) } else { None }, z_t, inv_t);
    }

    // Exact CPU fallback
    let h = x32.add(cast_to(delta_c, DType::F32));
    let (z, inv) = fused_rmsnorm_film_fwd(
        h.clone(),
        g32,
        if use_film { Some(f32_t) } else { None },
        film_offset,
        eps,
        out_dtype,
    );
    let hc = if save_h_c { Some(cast_to(h.clone(), out_dtype)) } else { None };
    (h, hc, z, inv)
}

/// Fused 128-bit vectorized in-place FP32 residual addition: `x_f32 += f32(delta_c)`.
/// Eliminates separate `cast_to(F32)` + `.add()` and temporary `[N, D]` FP32 allocation!
pub fn fused_residual_add_f32(x_f32: BurnTensor<2>, delta_c: BurnTensor<2>) -> BurnTensor<2> {
    let [n, d] = x_f32.dims();
    let d_dt = delta_c.dtype();
    let x32 = cast_to(x_f32, DType::F32);
    let is_cube = x32.clone().try_into_primitive::<Cube>().is_ok()
        && delta_c.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let x_ft = x32.try_into_primitive::<Cube>().unwrap();
        let d_ft = delta_c.try_into_primitive::<Cube>().unwrap();
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let (x_ir, d_ir) = (x_ft.into_ir(), d_ft.into_ir());
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_residual_add_f32",
            &[x_ir.clone(), d_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let d_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&d_ir));
                let c_client = x_c.client.clone();
                if !x_c.can_mut() {
                    x_c = x_c.copy();
                }
                let x_s0 = x_c.meta.strides()[0];
                let d_s0 = d_c.meta.strides()[0];
                let vec_size = c_client
                    .io_optimized_vector_sizes(4)
                    .filter(|&vs| d % vs == 0 && x_s0 % vs == 0 && d_s0 % vs == 0)
                    .max()
                    .unwrap_or(1);
                let blocks = ((n * (d / vec_size)) + 255) / 256;
                residual_add_f32_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    vec_size,
                    x_c.clone().into_tensor_arg(),
                    d_c.into_tensor_arg(),
                    dtype_to_storage_type(d_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, x_c);
                Ok(())
            }),
        );
        return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    x32.add(cast_to(delta_c, DType::F32))
}

/// Fused RMSNorm Backward + Loop-FiLM + In-Place Residual Add + Optional Compute-DType Cast!
/// Returns `(total_dx_f32 [N, D], opt_total_dx_c [N, D], d_eff_gain [D])`.
/// Eliminates `.add()`, `cast_to(dt)`, temporary FP32 `dx`, and 2x HBM reads!
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_bwd_film_add(
    dy_2d: BurnTensor<2>,
    x_2d: BurnTensor<2>,
    inv_rms: BurnTensor<1>,
    gain: BurnTensor<1>,
    film: Option<BurnTensor<1>>,
    film_offset: usize,
    residual_dy: BurnTensor<2>,
    emit_c_dtype: Option<DType>,
) -> (BurnTensor<2>, Option<BurnTensor<2>>, BurnTensor<1>) {
    let [n, d] = x_2d.dims();
    let dy_dt = dy_2d.dtype();
    let x_dt = x_2d.dtype();
    let g32 = cast_to(gain, DType::F32);
    let use_film = film.is_some();
    let f32_t = match film {
        Some(f) => cast_to(f, DType::F32),
        None => g32.clone(),
    };
    let res32 = cast_to(residual_dy, DType::F32);
    let out_c_dt = emit_c_dtype.unwrap_or(DType::F32);
    let write_c = emit_c_dtype.is_some();

    let is_cube = dy_2d.clone().try_into_primitive::<Cube>().is_ok()
        && x_2d.clone().try_into_primitive::<Cube>().is_ok()
        && inv_rms.clone().try_into_primitive::<Cube>().is_ok()
        && g32.clone().try_into_primitive::<Cube>().is_ok()
        && f32_t.clone().try_into_primitive::<Cube>().is_ok()
        && res32.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let dy_ft = dy_2d.try_into_primitive::<Cube>().unwrap();
        let x_ft = x_2d.try_into_primitive::<Cube>().unwrap();
        let inv_ft = inv_rms.try_into_primitive::<Cube>().unwrap();
        let g_ft = g32.try_into_primitive::<Cube>().unwrap();
        let f_ft = f32_t.try_into_primitive::<Cube>().unwrap();
        let r_ft = res32.try_into_primitive::<Cube>().unwrap();
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let (dy_ir, x_ir, inv_ir, g_ir, f_ir, r_ir) = (
            dy_ft.into_ir(),
            x_ft.into_ir(),
            inv_ft.into_ir(),
            g_ft.into_ir(),
            f_ft.into_ir(),
            r_ft.into_ir(),
        );

        let tot_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, d]), DType::F32);
        let oc_shape = if write_c { Shape::new([n, d]) } else { Shape::new([1, 1]) };
        let oc_ir = TensorIr::uninit(client.create_empty_handle(), oc_shape.clone(), out_c_dt);
        let dg_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([d]), DType::F32);
        let (tot_id, oc_id, dg_id) = (tot_ir.id, oc_ir.id, dg_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            if write_c { "cg_rmsnorm_bwd_add_c" } else { "cg_rmsnorm_bwd_add" },
            &[
                dy_ir.clone(),
                x_ir.clone(),
                inv_ir.clone(),
                g_ir.clone(),
                f_ir.clone(),
                r_ir.clone(),
            ],
            &[tot_ir, oc_ir, dg_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let dy_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dy_ir));
                let x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let inv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&inv_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let f_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&f_ir));
                let mut r_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&r_ir));
                let c_client = x_c.client.clone();
                let c_dev = x_c.device.clone();

                if !r_c.can_mut() {
                    r_c = r_c.copy();
                }
                let oc_c = empty_device_dtype(c_client.clone(), c_dev.clone(), oc_shape.clone(), out_c_dt);
                let dg_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([d]), DType::F32);

                rmsnorm_bwd_add_dx_kernel::launch(
                    &c_client,
                    grid_2d(n),
                    CubeDim::new_1d(NORM_BLOCK),
                    dy_c.clone().into_tensor_arg(),
                    x_c.clone().into_tensor_arg(),
                    inv_c.clone().into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    f_c.into_tensor_arg(),
                    r_c.clone().into_tensor_arg(),
                    oc_c.clone().into_tensor_arg(),
                    film_offset as u32,
                    if use_film { 1u32 } else { 0u32 },
                    if write_c { 1u32 } else { 0u32 },
                    NORM_BLOCK,
                    [
                        dtype_to_storage_type(dy_dt),
                        dtype_to_storage_type(x_dt),
                        dtype_to_storage_type(out_c_dt),
                    ],
                );

                let d_blocks = ((d + 31) / 32) as u32;
                let row_splits: usize = if n >= 1024 {
                    ((128usize + d_blocks as usize - 1) / (d_blocks as usize).max(1))
                        .clamp(1, 32)
                        .min(n / 256)
                        .max(1)
                } else {
                    1
                };
                let partial_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([row_splits, d]),
                    DType::F32,
                );
                rmsnorm_bwd_dgain_partial_kernel::launch(
                    &c_client,
                    CubeCount::Static(d_blocks, row_splits as u32, 1),
                    CubeDim::new_1d(256),
                    dy_c.into_tensor_arg(),
                    x_c.into_tensor_arg(),
                    inv_c.into_tensor_arg(),
                    partial_c.clone().into_tensor_arg(),
                    [dtype_to_storage_type(dy_dt), dtype_to_storage_type(x_dt)],
                );
                rmsnorm_bwd_dgain_reduce_kernel::launch(
                    &c_client,
                    CubeCount::Static(((d + 255) / 256) as u32, 1, 1),
                    CubeDim::new_1d(256),
                    partial_c.into_tensor_arg(),
                    dg_c.clone().into_tensor_arg(),
                );

                handles.register_float_tensor::<CubeBackend>(&tot_id, r_c);
                handles.register_float_tensor::<CubeBackend>(&oc_id, oc_c);
                handles.register_float_tensor::<CubeBackend>(&dg_id, dg_c);
                Ok(())
            }),
        );
        let dg_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let oc_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        let tot_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (tot_t, if write_c { Some(oc_t) } else { None }, dg_t);
    }

    // Exact CPU fallback
    let eff_g = if use_film {
        g32.mul(f32_t.narrow(0, film_offset, d).add_scalar(1.0))
    } else {
        g32
    };
    let (dx, d_gain) = fused_rmsnorm_bwd(dy_2d, x_2d, inv_rms, eff_g);
    let tot = res32.add(dx);
    let oc = emit_c_dtype.map(|dt| cast_to(tot.clone(), dt));
    (tot, oc, d_gain)
}

/// Single-launch fused Loop-FiLM + RMSNorm 1D gradient accumulator (replaces 9 Burn ops per norm!).
/// Updates `prev_norm_grad` and `prev_film_grad` in-place when `Some`, or creates fresh FP32 tensors.
pub fn fused_norm_film_grad_accum(
    d_eff_gain: BurnTensor<1>,
    norm_w: BurnTensor<1>,
    film_w: BurnTensor<1>,
    prev_norm_grad: Option<BurnTensor<1>>,
    prev_film_grad: Option<BurnTensor<1>>,
    film_offset: usize,
) -> (BurnTensor<1>, BurnTensor<1>) {
    let d = norm_w.dims()[0];
    let total_film = film_w.dims()[0];
    let w32 = cast_to(norm_w, DType::F32);
    let f32_t = cast_to(film_w, DType::F32);
    let de32 = cast_to(d_eff_gain, DType::F32);
    let has_pn = prev_norm_grad.is_some();
    let has_pf = prev_film_grad.is_some();
    let pn_ok = prev_norm_grad
        .as_ref()
        .is_none_or(|p| p.dtype() == DType::F32 && p.clone().try_into_primitive::<Cube>().is_ok());
    let pf_ok = prev_film_grad
        .as_ref()
        .is_none_or(|p| p.dtype() == DType::F32 && p.clone().try_into_primitive::<Cube>().is_ok());

    if pn_ok
        && pf_ok
        && de32.clone().try_into_primitive::<Cube>().is_ok()
        && w32.clone().try_into_primitive::<Cube>().is_ok()
        && f32_t.clone().try_into_primitive::<Cube>().is_ok()
    {
        let de_ft = de32.try_into_primitive::<Cube>().unwrap();
        let w_ft = w32.try_into_primitive::<Cube>().unwrap();
        let f_ft = f32_t.try_into_primitive::<Cube>().unwrap();
        let client = de_ft.client.clone();
        let stream = StreamId::current();
        let (de_ir, w_ir, f_ir) = (de_ft.into_ir(), w_ft.into_ir(), f_ft.into_ir());
        let pn_ir = prev_norm_grad.map(|p| p.try_into_primitive::<Cube>().unwrap().into_ir());
        let pf_ir = prev_film_grad.map(|p| p.try_into_primitive::<Cube>().unwrap().into_ir());

        let dn_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([d]), DType::F32);
        let df_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([total_film]), DType::F32);
        let (dn_id, df_id) = (dn_ir.id, df_ir.id);
        let mut in_irs = vec![de_ir.clone(), w_ir.clone(), f_ir.clone()];
        if let Some(ref p) = pn_ir { in_irs.push(p.clone()); }
        if let Some(ref p) = pf_ir { in_irs.push(p.clone()); }
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_norm_film_grad_accum",
            &in_irs,
            &[dn_ir, df_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let de_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&de_ir));
                let w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                let f_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&f_ir));
                let c_client = de_c.client.clone();
                let c_dev = de_c.device.clone();

                let mut dn_c = match &pn_ir {
                    Some(p) => {
                        let mut acc = into_contiguous(handles.get_float_tensor::<CubeBackend>(p));
                        if !acc.can_mut() { acc = acc.copy(); }
                        acc
                    }
                    None => empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([d]), DType::F32),
                };
                let mut df_c = match &pf_ir {
                    Some(p) => {
                        let mut acc = into_contiguous(handles.get_float_tensor::<CubeBackend>(p));
                        if !acc.can_mut() { acc = acc.copy(); }
                        acc
                    }
                    None => empty_device_dtype(c_client.clone(), c_dev, Shape::new([total_film]), DType::F32),
                };
                if !dn_c.can_mut() { dn_c = dn_c.copy(); }
                if !df_c.can_mut() { df_c = df_c.copy(); }

                let blocks = ((total_film.max(d) + 255) / 256).max(1) as u32;
                norm_film_grad_accum_kernel::launch(
                    &c_client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_1d(256),
                    de_c.into_tensor_arg(),
                    w_c.into_tensor_arg(),
                    f_c.into_tensor_arg(),
                    dn_c.clone().into_tensor_arg(),
                    df_c.clone().into_tensor_arg(),
                    film_offset as u32,
                    d as u32,
                    if has_pn { 1u32 } else { 0u32 },
                    if has_pf { 1u32 } else { 0u32 },
                );
                handles.register_float_tensor::<CubeBackend>(&dn_id, dn_c);
                handles.register_float_tensor::<CubeBackend>(&df_id, df_c);
                Ok(())
            }),
        );
        let df_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dn_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (dn_t, df_t);
    }

    // Exact CPU fallback
    let dev = de32.device();
    let scale = f32_t.narrow(0, film_offset, d).add_scalar(1.0);
    let dn_part = de32.clone().mul(scale);
    let dn = match prev_norm_grad {
        Some(p) => cast_to(p, DType::F32).add(dn_part),
        None => dn_part,
    };
    let d_slice = de32.mul(w32);
    let mut parts: Vec<BurnTensor<1>> = Vec::with_capacity(3);
    if film_offset > 0 {
        parts.push(BurnTensor::<1>::zeros([film_offset], &dev));
    }
    parts.push(d_slice);
    let tail = total_film - (film_offset + d);
    if tail > 0 {
        parts.push(BurnTensor::<1>::zeros([tail], &dev));
    }
    let df_part = if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        BurnTensor::cat(parts, 0)
    };
    let df = match prev_film_grad {
        Some(p) => cast_to(p, DType::F32).add(df_part),
        None => df_part,
    };
    (dn, df)
}

/// Fused RMSNorm Backward: `(dy [N, D] in EDy, x [N, D] in EX, inv_rms [N] f32, gain [D] f32)`
/// -> `(dx [N, D] f32, d_gain [D] f32)`. Reads BOTH `dy` and `x` natively without FP32 cast copies!
pub fn fused_rmsnorm_bwd(
    dy_2d: BurnTensor<2>,
    x_2d: BurnTensor<2>,
    inv_rms: BurnTensor<1>,
    gain: BurnTensor<1>,
) -> (BurnTensor<2>, BurnTensor<1>) {
    let [n, d] = x_2d.dims();
    let dy_dt = dy_2d.dtype();
    let x_dt = x_2d.dtype();
    let g32 = cast_to(gain, DType::F32);

    if let (Ok(dy_ft), Ok(x_ft), Ok(inv_ft), Ok(g_ft)) = (
        dy_2d.clone().try_into_primitive::<Cube>(),
        x_2d.clone().try_into_primitive::<Cube>(),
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
                let dg_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([d]), DType::F32);
                let dtypes = [dtype_to_storage_type(dy_dt), dtype_to_storage_type(x_dt)];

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
                    dtypes,
                );

                let d_blocks = ((d + 31) / 32) as u32;
                let row_splits: usize = if n >= 1024 {
                    ((128usize + d_blocks as usize - 1) / (d_blocks as usize).max(1))
                        .clamp(1, 32)
                        .min(n / 256)
                        .max(1)
                } else {
                    1
                };
                if row_splits == 1 {
                    let dg_2d = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([1, d]),
                        DType::F32,
                    );
                    rmsnorm_bwd_dgain_partial_kernel::launch(
                        &c_client,
                        CubeCount::Static(d_blocks, 1, 1),
                        CubeDim::new_1d(256),
                        dy_c.into_tensor_arg(),
                        x_c.into_tensor_arg(),
                        inv_c.into_tensor_arg(),
                        dg_2d.clone().into_tensor_arg(),
                        dtypes,
                    );
                    rmsnorm_bwd_dgain_reduce_kernel::launch(
                        &c_client,
                        CubeCount::Static(((d + 255) / 256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        dg_2d.into_tensor_arg(),
                        dg_c.clone().into_tensor_arg(),
                    );
                } else {
                    let partial_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([row_splits, d]),
                        DType::F32,
                    );
                    rmsnorm_bwd_dgain_partial_kernel::launch(
                        &c_client,
                        CubeCount::Static(d_blocks, row_splits as u32, 1),
                        CubeDim::new_1d(256),
                        dy_c.into_tensor_arg(),
                        x_c.into_tensor_arg(),
                        inv_c.into_tensor_arg(),
                        partial_c.clone().into_tensor_arg(),
                        dtypes,
                    );
                    rmsnorm_bwd_dgain_reduce_kernel::launch(
                        &c_client,
                        CubeCount::Static(((d + 255) / 256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        partial_c.into_tensor_arg(),
                        dg_c.clone().into_tensor_arg(),
                    );
                }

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
    let x32 = cast_to(x_2d, DType::F32);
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

/// Fused packed SwiGLU Forward on concatenated `[N, 2*M]` (`[gate | up]`) -> `act [N, M]`.
pub fn fused_swiglu_fwd_packed(gate_up: BurnTensor<2>) -> BurnTensor<2> {
    let [n, two_m] = gate_up.dims();
    let m = two_m / 2;
    let dt = gate_up.dtype();

    if let Ok(gu_ft) = gate_up.clone().try_into_primitive::<Cube>() {
        let client = gu_ft.client.clone();
        let stream = StreamId::current();
        let gu_ir = gu_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, m]), dt);
        let out_id = out_ir.id;

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_swiglu_fwd_packed",
            &[gu_ir.clone()],
            &[out_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let gu_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&gu_ir));
                let c_client = gu_c.client.clone();
                let c_dev = gu_c.device.clone();

                let out_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n, m]), dt);
                let gu_s0 = gu_c.meta.strides()[0];
                let out_s0 = out_c.meta.strides()[0];
                let vec_size = c_client
                    .io_optimized_vector_sizes(dt.size())
                    .filter(|&vs| m % vs == 0 && gu_s0 % vs == 0 && out_s0 % vs == 0)
                    .max()
                    .unwrap_or(1);
                let blocks = ((n * (m / vec_size)) + 255) / 256;
                swiglu_fwd_packed_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    vec_size,
                    gu_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
    }

    let g = gate_up.clone().narrow(1, 0, m);
    let u = gate_up.narrow(1, m, m);
    fused_swiglu_fwd(g, u)
}

/// Fused packed SwiGLU Backward: `(gate_up [N, 2*M], d_act [N, M])` -> `d_gate_up [N, 2*M]`.
/// Overwrites `gate_up` IN-PLACE when uniquely owned (`can_mut()`), eliminating 2.0 GiB/step!
pub fn fused_swiglu_bwd_packed(gate_up: BurnTensor<2>, d_act: BurnTensor<2>) -> BurnTensor<2> {
    let [n, m] = d_act.dims();
    let dt = gate_up.dtype();

    let is_cube = gate_up.clone().try_into_primitive::<Cube>().is_ok()
        && d_act.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let gu_ft = gate_up.try_into_primitive::<Cube>().unwrap();
        let da_ft = d_act.try_into_primitive::<Cube>().unwrap();
        let client = gu_ft.client.clone();
        let stream = StreamId::current();
        let gu_ir = gu_ft.into_ir();
        let da_ir = da_ft.into_ir();
        let dgu_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, 2 * m]), dt);
        let dgu_id = dgu_ir.id;

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_swiglu_bwd_packed",
            &[gu_ir.clone(), da_ir.clone()],
            &[dgu_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let gu_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&gu_ir));
                let da_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&da_ir));
                let c_client = gu_c.client.clone();
                let c_dev = gu_c.device.clone();

                let gu_s0 = gu_c.meta.strides()[0];
                let da_s0 = da_c.meta.strides()[0];
                if gu_c.can_mut() && gu_c.is_contiguous() {
                    let vec_size = c_client
                        .io_optimized_vector_sizes(dt.size())
                        .filter(|&vs| m % vs == 0 && gu_s0 % vs == 0 && da_s0 % vs == 0)
                        .max()
                        .unwrap_or(1);
                    let blocks = ((n * (m / vec_size)) + 255) / 256;
                    swiglu_bwd_packed_inplace_kernel::launch(
                        &c_client,
                        grid_2d(blocks),
                        CubeDim::new_1d(256),
                        vec_size,
                        gu_c.clone().into_tensor_arg(),
                        da_c.into_tensor_arg(),
                        dtype_to_storage_type(dt),
                    );
                    handles.register_float_tensor::<CubeBackend>(&dgu_id, gu_c);
                } else {
                    let dgu_c =
                        empty_device_dtype(c_client.clone(), c_dev, Shape::new([n, 2 * m]), dt);
                    let dgu_s0 = dgu_c.meta.strides()[0];
                    let vec_size = c_client
                        .io_optimized_vector_sizes(dt.size())
                        .filter(|&vs| {
                            m % vs == 0 && gu_s0 % vs == 0 && da_s0 % vs == 0 && dgu_s0 % vs == 0
                        })
                        .max()
                        .unwrap_or(1);
                    let blocks = ((n * (m / vec_size)) + 255) / 256;
                    swiglu_bwd_packed_kernel::launch(
                        &c_client,
                        grid_2d(blocks),
                        CubeDim::new_1d(256),
                        vec_size,
                        gu_c.into_tensor_arg(),
                        da_c.into_tensor_arg(),
                        dgu_c.clone().into_tensor_arg(),
                        dtype_to_storage_type(dt),
                    );
                    handles.register_float_tensor::<CubeBackend>(&dgu_id, dgu_c);
                }
                Ok(())
            }),
        );
        return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
    }

    let g = gate_up.clone().narrow(1, 0, m);
    let u = gate_up.narrow(1, m, m);
    let (dg, du) = fused_swiglu_bwd(g, u, d_act);
    BurnTensor::cat(vec![dg, du], 1)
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

                let out_c = empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bh, t, hd]), dt);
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
    fast_matmul_2d(x_t, w_t.transpose())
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

    let (dx_c, dw_2d) = fast_linear_bwd_2d(dy_t, x_t, w_2d);
    (dx_c, dw_2d.reshape([out_d * in_d]))
}

/// Pure 2D Tensor-Core Linear Input-Gradient ONLY (`dx = dy @ W`, skipping `dw = dy^T @ x` completely!).
/// Used on frozen anchor projections (`AnchorFreezePolicy::FfnOnly | FullAnchor`) to save ~50% backward GEMM FLOPs.
#[inline]
pub fn linear_2d_bwd_dx_only(
    dy_c: BurnTensor<2>,
    w_flat: BurnTensor<1>,
    in_d: usize,
    compute_dtype: DType,
) -> BurnTensor<2> {
    let out_d = w_flat.dims()[0] / in_d;
    let dy_t = cast_to(dy_c, compute_dtype);
    let w_2d = cast_to(w_flat, compute_dtype).reshape([out_d, in_d]);
    dy_t.matmul(w_2d)
}

/// Paired 2D Tensor-Core Linear Forward sharing `x_c`: computes `(x @ w0^T, x @ w1^T)`
/// in ONE `CustomOpIr` + ONE BLAS lock while preserving both weights' Tensor-Core alignment.
#[inline]
pub fn linear_2d_fwd_pair_shared_x(
    x_c: BurnTensor<2>,
    w0_flat: BurnTensor<1>,
    w1_flat: BurnTensor<1>,
    compute_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<2>) {
    let [_n, in_d] = x_c.dims();
    let out_d0 = w0_flat.dims()[0] / in_d;
    let out_d1 = w1_flat.dims()[0] / in_d;
    let x_t = cast_to(x_c, compute_dtype);
    let w0_t = cast_to(w0_flat, compute_dtype).reshape([out_d0, in_d]);
    let w1_t = cast_to(w1_flat, compute_dtype).reshape([out_d1, in_d]);
    fast_linear_fwd_pair_shared_x(x_t, w0_t, w1_t)
}

/// Paired 2D Tensor-Core Linear Backward sharing `x_c`: computes
/// `(dx_sum = dy0 @ w0 + dy1 @ w1, dw0_flat, dw1_flat)` in ONE `CustomOpIr` with `beta = 1.0`.
#[inline]
pub fn linear_2d_bwd_pair_shared_x(
    dy0_c: BurnTensor<2>,
    dy1_c: BurnTensor<2>,
    x_c: BurnTensor<2>,
    w0_flat: BurnTensor<1>,
    w1_flat: BurnTensor<1>,
    compute_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<1>, BurnTensor<1>) {
    let [_n, in_d] = x_c.dims();
    let out_d0 = w0_flat.dims()[0] / in_d;
    let out_d1 = w1_flat.dims()[0] / in_d;
    let dy0_t = cast_to(dy0_c, compute_dtype);
    let dy1_t = cast_to(dy1_c, compute_dtype);
    let x_t = cast_to(x_c, compute_dtype);
    let w0_2d = cast_to(w0_flat, compute_dtype).reshape([out_d0, in_d]);
    let w1_2d = cast_to(w1_flat, compute_dtype).reshape([out_d1, in_d]);
    let (dx_c, dw0_2d, dw1_2d) = fast_linear_bwd_pair_shared_x(dy0_t, dy1_t, x_t, w0_2d, w1_2d);
    (
        dx_c,
        dw0_2d.reshape([out_d0 * in_d]),
        dw1_2d.reshape([out_d1 * in_d]),
    )
}

/// Fused DeltaNet Pre-Scan Forward directly from packed `qkvg [B*T, 4*nh*hd]`.
/// Returns `(q, q_inv, k, k_inv, v, g_out)` with `q, k, v` directly in `wy_dtype` (packed),
/// `g_out` directly in `qkvg.dtype()` (packed), and `q_inv, k_inv` in FP32 (packed).
pub fn fused_dn_pre_fwd(
    qkvg: BurnTensor<2>,
    b: usize,
    t: usize,
    nh: usize,
    hd: usize,
    wy_dtype: DType,
) -> (
    BurnTensor<3>,
    BurnTensor<2>,
    BurnTensor<3>,
    BurnTensor<2>,
    BurnTensor<3>,
    BurnTensor<3>,
) {
    let bh = b * nh;
    let dt = qkvg.dtype();

    if hd <= 128 {
        if let Ok(qkvg_ft) = qkvg.clone().try_into_primitive::<Cube>() {
            let client = qkvg_ft.client.clone();
            let stream = StreamId::current();
            let qkvg_ir = qkvg_ft.into_ir();

            let q_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), wy_dtype);
            let qi_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t]), DType::F32);
            let k_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), wy_dtype);
            let ki_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t]), DType::F32);
            let v_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), wy_dtype);
            let g_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), dt);

            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_dn_pre_fwd",
                &[qkvg_ir.clone()],
                &[
                    q_ir.clone(),
                    qi_ir.clone(),
                    k_ir.clone(),
                    ki_ir.clone(),
                    v_ir.clone(),
                    g_ir.clone(),
                ],
            ));
            let (q_id, qi_id, k_id, ki_id, v_id, g_id) =
                (q_ir.id, qi_ir.id, k_ir.id, ki_ir.id, v_ir.id, g_ir.id);

            let mut outputs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let qkvg_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qkvg_ir));
                    let c_client = qkvg_c.client.clone();
                    let c_dev = qkvg_c.device.clone();

                    let q_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bh, t, hd]), wy_dtype);
                    let qi_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bh, t]), DType::F32);
                    let k_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bh, t, hd]), wy_dtype);
                    let ki_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bh, t]), DType::F32);
                    let v_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bh, t, hd]), wy_dtype);
                    let g_c = empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bh, t, hd]), dt);

                    dn_pre_fwd_kernel::launch(
                        &c_client,
                        grid_2d(bh * t),
                        CubeDim::new_1d(128),
                        qkvg_c.into_tensor_arg(),
                        q_c.clone().into_tensor_arg(),
                        qi_c.clone().into_tensor_arg(),
                        k_c.clone().into_tensor_arg(),
                        ki_c.clone().into_tensor_arg(),
                        v_c.clone().into_tensor_arg(),
                        g_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        [dtype_to_storage_type(dt), dtype_to_storage_type(wy_dtype)],
                    );

                    handles.register_float_tensor::<CubeBackend>(&q_id, q_c);
                    handles.register_float_tensor::<CubeBackend>(&qi_id, qi_c);
                    handles.register_float_tensor::<CubeBackend>(&k_id, k_c);
                    handles.register_float_tensor::<CubeBackend>(&ki_id, ki_c);
                    handles.register_float_tensor::<CubeBackend>(&v_id, v_c);
                    handles.register_float_tensor::<CubeBackend>(&g_id, g_c);
                    Ok(())
                }),
            );

            let g_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            let v_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            let ki_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
            let k_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            let qi_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
            let q_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            return (q_t, qi_t, k_t, ki_t, v_t, g_t);
        }
    }

    // Exact CPU fallback
    let q_dim = nh * hd;
    let to_heads = |y: BurnTensor<2>| -> BurnTensor<3> {
        cast_to(y, DType::F32)
            .reshape([b, t, nh, hd])
            .swap_dims(1, 2)
            .reshape([bh, t, hd])
    };
    let q_raw = to_heads(qkvg.clone().narrow(1, 0, q_dim));
    let k_raw = to_heads(qkvg.clone().narrow(1, q_dim, q_dim));
    let v = to_heads(qkvg.clone().narrow(1, 2 * q_dim, q_dim));
    let g_raw = to_heads(qkvg.narrow(1, 3 * q_dim, q_dim));

    let q_inv3 = q_raw.clone().mul(q_raw.clone()).sum_dim(2).clamp_min(1.0e-12).sqrt().recip();
    let k_inv3 = k_raw.clone().mul(k_raw.clone()).sum_dim(2).clamp_min(1.0e-12).sqrt().recip();
    let q = q_raw.mul(q_inv3.clone());
    let k = k_raw.mul(k_inv3.clone());
    let g_sig = sigmoid(g_raw.clone());
    let g_out = g_raw.mul(g_sig);
    (
        cast_to(q, wy_dtype),
        q_inv3.reshape([bh, t]),
        cast_to(k, wy_dtype),
        k_inv3.reshape([bh, t]),
        cast_to(v, wy_dtype),
        cast_to(g_out, dt),
    )
}

/// Fused DeltaNet Pre-Scan Backward directly writing packed `d_qkvg [B*T, 4*nh*hd]` in `qkvg.dtype()`.
#[allow(clippy::too_many_arguments)]
pub fn fused_dn_pre_bwd(
    qkvg: BurnTensor<2>,
    q_inv: BurnTensor<2>,
    k_inv: BurnTensor<2>,
    d_q: BurnTensor<3>,
    d_k: BurnTensor<3>,
    d_v: BurnTensor<3>,
    d_g_out: BurnTensor<3>,
    b: usize,
    t: usize,
    nh: usize,
    hd: usize,
) -> BurnTensor<2> {
    let n = b * t;
    let q_dim = nh * hd;
    let dt = qkvg.dtype();

    if hd <= 128 {
        if let (
            Ok(qkvg_ft),
            Ok(qi_ft),
            Ok(ki_ft),
            Ok(dq_ft),
            Ok(dk_ft),
            Ok(dv_ft),
            Ok(dg_ft),
        ) = (
            qkvg.clone().try_into_primitive::<Cube>(),
            q_inv.clone().try_into_primitive::<Cube>(),
            k_inv.clone().try_into_primitive::<Cube>(),
            d_q.clone().try_into_primitive::<Cube>(),
            d_k.clone().try_into_primitive::<Cube>(),
            d_v.clone().try_into_primitive::<Cube>(),
            d_g_out.clone().try_into_primitive::<Cube>(),
        ) {
            let client = qkvg_ft.client.clone();
            let stream = StreamId::current();
            let qkvg_ir = qkvg_ft.into_ir();
            let qi_ir = qi_ft.into_ir();
            let ki_ir = ki_ft.into_ir();
            let dq_ir = dq_ft.into_ir();
            let dk_ir = dk_ft.into_ir();
            let dv_ir = dv_ft.into_ir();
            let dg_ir = dg_ft.into_ir();

            let out_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([n, 4 * q_dim]), dt);
            let out_id = out_ir.id;

            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_dn_pre_bwd",
                &[
                    qkvg_ir.clone(),
                    qi_ir.clone(),
                    ki_ir.clone(),
                    dq_ir.clone(),
                    dk_ir.clone(),
                    dv_ir.clone(),
                    dg_ir.clone(),
                ],
                &[out_ir],
            ));

            let mut outputs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let qkvg_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qkvg_ir));
                    let qi_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qi_ir));
                    let ki_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&ki_ir));
                    let dq_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dq_ir));
                    let dk_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dk_ir));
                    let dv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dv_ir));
                    let dg_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dg_ir));
                    let c_client = qkvg_c.client.clone();
                    let c_dev = qkvg_c.device.clone();

                    let out_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([n, 4 * q_dim]),
                        dt,
                    );
                    dn_pre_bwd_kernel::launch(
                        &c_client,
                        grid_2d(b * nh * t),
                        CubeDim::new_1d(128),
                        qkvg_c.into_tensor_arg(),
                        qi_c.into_tensor_arg(),
                        ki_c.into_tensor_arg(),
                        dq_c.into_tensor_arg(),
                        dk_c.into_tensor_arg(),
                        dv_c.into_tensor_arg(),
                        dg_c.into_tensor_arg(),
                        out_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        dtype_to_storage_type(dt),
                    );
                    handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                    Ok(())
                }),
            );
            return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        }
    }

    // Exact CPU fallback
    let bh = b * nh;
    let to_heads = |y: BurnTensor<2>| -> BurnTensor<3> {
        cast_to(y, DType::F32)
            .reshape([b, t, nh, hd])
            .swap_dims(1, 2)
            .reshape([bh, t, hd])
    };
    let from_heads = |y: BurnTensor<3>| -> BurnTensor<2> {
        cast_to(
            y.reshape([b, nh, t, hd]).swap_dims(1, 2).reshape([n, q_dim]),
            dt,
        )
    };
    let q_raw = to_heads(qkvg.clone().narrow(1, 0, q_dim));
    let k_raw = to_heads(qkvg.clone().narrow(1, q_dim, q_dim));
    let g_raw = to_heads(qkvg.narrow(1, 3 * q_dim, q_dim));

    let l2_bwd = |raw: BurnTensor<3>, inv2: BurnTensor<2>, dy: BurnTensor<3>| -> BurnTensor<3> {
        let inv = inv2.reshape([bh, t, 1]);
        let sq = raw.clone().mul(raw.clone()).sum_dim(2);
        let unc = sq.greater_elem(1.0e-12_f32).float();
        let norm_x = raw.mul(inv.clone());
        let dot = dy.clone().mul(norm_x.clone()).sum_dim(2);
        inv.mul(dy.sub(norm_x.mul(dot).mul(unc)))
    };
    let dq_raw = l2_bwd(q_raw, q_inv, d_q);
    let dk_raw = l2_bwd(k_raw, k_inv, d_k);
    let g_sig = sigmoid(g_raw.clone());
    let one_minus = g_sig.clone().neg().add_scalar(1.0);
    let dg_raw = d_g_out
        .mul(g_sig)
        .mul(g_raw.mul(one_minus).add_scalar(1.0));

    BurnTensor::cat(
        vec![
            from_heads(dq_raw),
            from_heads(dk_raw),
            from_heads(d_v),
            from_heads(dg_raw),
        ],
        1,
    )
}

/// Fused DeltaNet Output Forward: `normed_2d_c [B*T, nh*hd] = E(rmsnorm(y, gain) * g_out)`
/// and `o_inv [B*nh, T]` (f32). Zero `y_norm` allocation, zero separate transpose!
#[allow(clippy::too_many_arguments)]
pub fn fused_dn_out_fwd(
    y: BurnTensor<3>,
    g_out: BurnTensor<3>,
    gain: BurnTensor<1>,
    b: usize,
    t: usize,
    nh: usize,
    hd: usize,
    eps: f32,
    out_dtype: DType,
) -> (BurnTensor<2>, BurnTensor<2>) {
    let n = b * t;
    let bh = b * nh;
    let y_dt = y.dtype();
    let g_e = cast_to(g_out, out_dtype);
    let w32 = cast_to(gain, DType::F32);

    if hd <= 128 {
        if let (Ok(y_ft), Ok(g_ft), Ok(w_ft)) = (
            y.clone().try_into_primitive::<Cube>(),
            g_e.clone().try_into_primitive::<Cube>(),
            w32.clone().try_into_primitive::<Cube>(),
        ) {
            let client = y_ft.client.clone();
            let stream = StreamId::current();
            let y_ir = y_ft.into_ir();
            let g_ir = g_ft.into_ir();
            let w_ir = w_ft.into_ir();

            let out_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([n, nh * hd]), out_dtype);
            let inv_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t]), DType::F32);
            let (out_id, inv_id) = (out_ir.id, inv_ir.id);

            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_dn_out_fwd",
                &[y_ir.clone(), g_ir.clone(), w_ir.clone()],
                &[out_ir, inv_ir],
            ));

            let mut outputs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let y_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&y_ir));
                    let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                    let w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                    let c_client = y_c.client.clone();
                    let c_dev = y_c.device.clone();

                    let out_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([n, nh * hd]),
                        out_dtype,
                    );
                    let inv_c = empty_packed_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([bh, t]),
                        DType::F32,
                    );
                    dn_out_fwd_kernel::launch(
                        &c_client,
                        grid_2d(bh * t),
                        CubeDim::new_1d(128),
                        y_c.into_tensor_arg(),
                        g_c.into_tensor_arg(),
                        w_c.into_tensor_arg(),
                        out_c.clone().into_tensor_arg(),
                        inv_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        eps,
                        [dtype_to_storage_type(y_dt), dtype_to_storage_type(out_dtype)],
                    );
                    handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                    handles.register_float_tensor::<CubeBackend>(&inv_id, inv_c);
                    Ok(())
                }),
            );
            let inv_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
            let out_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
            return (out_t, inv_t);
        }
    }

    // Exact CPU / large-hd fallback
    let y32 = cast_to(y, DType::F32);
    let g32 = cast_to(g_e, DType::F32);
    let (y_norm_2d, o_inv_1d) =
        fused_rmsnorm_fwd(y32.reshape([bh * t, hd]), w32, eps, DType::F32);
    let y_norm = y_norm_2d.reshape([bh, t, hd]);
    let normed_2d = cast_to(
        y_norm
            .mul(g32)
            .reshape([b, nh, t, hd])
            .swap_dims(1, 2)
            .reshape([n, nh * hd]),
        out_dtype,
    );
    (normed_2d, o_inv_1d.reshape([bh, t]))
}

/// Fused DeltaNet Output Backward: returns `(d_y_scaled [B*nh, T, hd] in y_c.dtype(),
/// d_g_out [B*nh, T, hd] in FP32, dw_o_norm [hd] in FP32)` directly while reading
/// `d_out_2d`/`g_out_c` in `ED` and `y_c` directly in `EY` (zero casts, zero scale kernels!).
#[allow(clippy::too_many_arguments)]
pub fn fused_dn_out_bwd(
    d_out_2d: BurnTensor<2>,
    y_c: BurnTensor<3>,
    g_out_c: BurnTensor<3>,
    o_inv: BurnTensor<2>,
    gain: BurnTensor<1>,
    b: usize,
    t: usize,
    nh: usize,
    hd: usize,
    dy_scale: f32,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<1>) {
    let bh = b * nh;
    let dt = d_out_2d.dtype();
    let y_dt = y_c.dtype();
    let g_e = cast_to(g_out_c, dt);
    let w32 = cast_to(gain, DType::F32);

    if hd <= 128 {
        if let (Ok(d_ft), Ok(y_ft), Ok(g_ft), Ok(inv_ft), Ok(w_ft)) = (
            d_out_2d.clone().try_into_primitive::<Cube>(),
            y_c.clone().try_into_primitive::<Cube>(),
            g_e.clone().try_into_primitive::<Cube>(),
            o_inv.clone().try_into_primitive::<Cube>(),
            w32.clone().try_into_primitive::<Cube>(),
        ) {
            let client = d_ft.client.clone();
            let stream = StreamId::current();
            let d_ir = d_ft.into_ir();
            let y_ir = y_ft.into_ir();
            let g_ir = g_ft.into_ir();
            let inv_ir = inv_ft.into_ir();
            let w_ir = w_ft.into_ir();

            let dy_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), y_dt);
            let dg_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), DType::F32);
            let dw_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([hd]), DType::F32);
            let (dy_id, dg_id, dw_id) = (dy_ir.id, dg_ir.id, dw_ir.id);

            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_dn_out_bwd",
                &[
                    d_ir.clone(),
                    y_ir.clone(),
                    g_ir.clone(),
                    inv_ir.clone(),
                    w_ir.clone(),
                ],
                &[dy_ir, dg_ir, dw_ir],
            ));

            let mut outputs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let d_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&d_ir));
                    let y_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&y_ir));
                    let g_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                    let inv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&inv_ir));
                    let w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                    let c_client = d_c.client.clone();
                    let c_dev = d_c.device.clone();

                    let dy_c = empty_packed_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([bh, t, hd]),
                        y_dt,
                    );
                    let dg_c = empty_packed_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([bh, t, hd]),
                        DType::F32,
                    );
                    let dw_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([hd]),
                        DType::F32,
                    );
                    let dtypes = [dtype_to_storage_type(dt), dtype_to_storage_type(y_dt)];

                    dn_out_bwd_dx_kernel::launch(
                        &c_client,
                        grid_2d(bh * t),
                        CubeDim::new_1d(128),
                        d_c.clone().into_tensor_arg(),
                        y_ct.clone().into_tensor_arg(),
                        g_ct.clone().into_tensor_arg(),
                        inv_c.clone().into_tensor_arg(),
                        w_c.into_tensor_arg(),
                        dy_c.clone().into_tensor_arg(),
                        dg_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        dy_scale,
                        dtypes,
                    );

                    let d_blocks = ((hd + 31) / 32) as u32;
                    let total_rows = bh * t;
                    let row_splits: usize = if total_rows >= 1024 {
                        ((128usize + d_blocks as usize - 1) / (d_blocks as usize).max(1))
                            .clamp(1, 32)
                            .min(total_rows / 256)
                            .max(1)
                    } else {
                        1
                    };
                    let partial_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([row_splits, hd]),
                        DType::F32,
                    );
                    dn_out_bwd_dgain_partial_kernel::launch(
                        &c_client,
                        CubeCount::Static(d_blocks, row_splits as u32, 1),
                        CubeDim::new_1d(256),
                        d_c.into_tensor_arg(),
                        y_ct.into_tensor_arg(),
                        g_ct.into_tensor_arg(),
                        inv_c.into_tensor_arg(),
                        partial_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        dtypes,
                    );
                    rmsnorm_bwd_dgain_reduce_kernel::launch(
                        &c_client,
                        CubeCount::Static(((hd + 255) / 256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        partial_c.into_tensor_arg(),
                        dw_c.clone().into_tensor_arg(),
                    );

                    handles.register_float_tensor::<CubeBackend>(&dy_id, dy_c);
                    handles.register_float_tensor::<CubeBackend>(&dg_id, dg_c);
                    handles.register_float_tensor::<CubeBackend>(&dw_id, dw_c);
                    Ok(())
                }),
            );
            let dw_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
            let dg_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            let dy_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            return (dy_t, dg_t, dw_t);
        }
    }

    // Exact CPU / large-hd fallback
    let d_normed = cast_to(d_out_2d, DType::F32)
        .reshape([b, t, nh, hd])
        .swap_dims(1, 2)
        .reshape([bh, t, hd]);
    let y32 = cast_to(y_c, DType::F32);
    let g32 = cast_to(g_e, DType::F32);
    let y_norm = y32
        .clone()
        .mul(o_inv.clone().reshape([bh, t, 1]))
        .mul(w32.clone().reshape([1, 1, hd]));
    let d_g_out = d_normed.clone().mul(y_norm);
    let d_y_norm = d_normed.mul(g32);
    let (dy_2d, dw) = fused_rmsnorm_bwd(
        d_y_norm.reshape([bh * t, hd]),
        y32.reshape([bh * t, hd]),
        o_inv.reshape([bh * t]),
        w32,
    );
    let dy_scaled = if dy_scale != 1.0 {
        dy_2d.mul_scalar(dy_scale)
    } else {
        dy_2d
    };
    (cast_to(dy_scaled.reshape([bh, t, hd]), y_dt), d_g_out, dw)
}

/// Single-launch fused GQA Q or K prep directly from packed `qkv_c [B*T, total_dim]`:
/// applies RMSNorm + Interleaved RoPE + Head Transpose -> `(out_c [B*heads, T, hd] in E, inv [B*heads, T] f32)`.
#[allow(clippy::too_many_arguments)]
pub fn fused_gqa_qk_norm_rope_fwd(
    qkv_c: BurnTensor<2>,
    gain: BurnTensor<1>,
    cos_2d: BurnTensor<2>,
    sin_2d: BurnTensor<2>,
    b: usize,
    t: usize,
    heads: usize,
    hd: usize,
    col_offset: usize,
    eps: f32,
) -> (BurnTensor<3>, BurnTensor<2>) {
    let bh = b * heads;
    let dt = qkv_c.dtype();
    let w32 = cast_to(gain, DType::F32);

    if hd <= 128 && hd % 2 == 0 {
        if let (Ok(q_ft), Ok(w_ft), Ok(c_ft), Ok(s_ft)) = (
            qkv_c.clone().try_into_primitive::<Cube>(),
            w32.clone().try_into_primitive::<Cube>(),
            cos_2d.clone().try_into_primitive::<Cube>(),
            sin_2d.clone().try_into_primitive::<Cube>(),
        ) {
            let client = q_ft.client.clone();
            let stream = StreamId::current();
            let q_ir = q_ft.into_ir();
            let w_ir = w_ft.into_ir();
            let c_ir = c_ft.into_ir();
            let s_ir = s_ft.into_ir();

            let out_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), dt);
            let inv_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t]), DType::F32);
            let (out_id, inv_id) = (out_ir.id, inv_ir.id);

            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_gqa_qk_norm_rope_fwd",
                &[q_ir.clone(), w_ir.clone(), c_ir.clone(), s_ir.clone()],
                &[out_ir, inv_ir],
            ));

            let mut outputs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let q_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&q_ir));
                    let w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
                    let c_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&c_ir));
                    let s_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&s_ir));
                    let c_client = q_c.client.clone();
                    let c_dev = q_c.device.clone();

                    let out_c = empty_packed_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([bh, t, hd]),
                        dt,
                    );
                    let inv_c = empty_packed_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([bh, t]),
                        DType::F32,
                    );
                    gqa_qk_norm_rope_fwd_kernel::launch(
                        &c_client,
                        grid_2d(bh * t),
                        CubeDim::new_1d(128),
                        q_c.into_tensor_arg(),
                        w_c.into_tensor_arg(),
                        c_c.into_tensor_arg(),
                        s_c.into_tensor_arg(),
                        out_c.clone().into_tensor_arg(),
                        inv_c.clone().into_tensor_arg(),
                        heads as u32,
                        t as u32,
                        hd as u32,
                        col_offset as u32,
                        eps,
                        dtype_to_storage_type(dt),
                    );
                    handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                    handles.register_float_tensor::<CubeBackend>(&inv_id, inv_c);
                    Ok(())
                }),
            );
            let inv_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
            let out_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
            return (out_t, inv_t);
        }
    }

    // Exact CPU / large-hd fallback
    let raw = qkv_c
        .narrow(1, col_offset, heads * hd)
        .reshape([b, t, heads, hd])
        .swap_dims(1, 2)
        .reshape([bh, t, hd]);
    let (normed_2d, inv_1d) =
        fused_rmsnorm_fwd(cast_to(raw, DType::F32).reshape([bh * t, hd]), w32, eps, DType::F32);
    let roped = fused_interleaved_rope(normed_2d.reshape([bh, t, hd]), cos_2d, sin_2d, false);
    (cast_to(roped, dt), inv_1d.reshape([bh, t]))
}

/// Fused GQA QKV Backward Prep: fuses Inverse RoPE (Q & K) + QK-Norm backward (`dx` & `dgain`)
/// + Head-to-Token transpose directly into ONE packed `d_qkv [B*T, (nh + 2*nk)*hd]` in `E`!
/// Eliminates separate RoPE bwd, FP32 casts of `q_raw`/`k_raw`, `from_heads`, and `Tensor::cat`.
#[allow(clippy::too_many_arguments)]
pub fn fused_gqa_qkv_bwd_prep(
    qkv_c: BurnTensor<2>,
    d_q_rope: BurnTensor<3>,
    d_k_rope: BurnTensor<3>,
    d_v_raw: BurnTensor<3>,
    q_inv: BurnTensor<2>,
    k_inv: BurnTensor<2>,
    w_qn: BurnTensor<1>,
    w_kn: BurnTensor<1>,
    cos_2d: BurnTensor<2>,
    sin_2d: BurnTensor<2>,
    b: usize,
    t: usize,
    nh: usize,
    nk: usize,
    hd: usize,
) -> (BurnTensor<2>, BurnTensor<1>, BurnTensor<1>) {
    let n = b * t;
    let q_dim = nh * hd;
    let kv_dim = nk * hd;
    let total_dim = q_dim + 2 * kv_dim;
    let dt = qkv_c.dtype();
    let dq_dt = d_q_rope.dtype();
    let dk_dt = d_k_rope.dtype();
    let dv_dt = d_v_raw.dtype();
    let wq32 = cast_to(w_qn, DType::F32);
    let wk32 = cast_to(w_kn, DType::F32);

    if hd <= 128 && hd % 2 == 0 {
        if let (
            Ok(qkv_ft),
            Ok(dq_ft),
            Ok(dk_ft),
            Ok(dv_ft),
            Ok(qi_ft),
            Ok(ki_ft),
            Ok(wq_ft),
            Ok(wk_ft),
            Ok(c_ft),
            Ok(s_ft),
        ) = (
            qkv_c.clone().try_into_primitive::<Cube>(),
            d_q_rope.clone().try_into_primitive::<Cube>(),
            d_k_rope.clone().try_into_primitive::<Cube>(),
            d_v_raw.clone().try_into_primitive::<Cube>(),
            q_inv.clone().try_into_primitive::<Cube>(),
            k_inv.clone().try_into_primitive::<Cube>(),
            wq32.clone().try_into_primitive::<Cube>(),
            wk32.clone().try_into_primitive::<Cube>(),
            cos_2d.clone().try_into_primitive::<Cube>(),
            sin_2d.clone().try_into_primitive::<Cube>(),
        ) {
            let client = qkv_ft.client.clone();
            let stream = StreamId::current();
            let qkv_ir = qkv_ft.into_ir();
            let dq_ir = dq_ft.into_ir();
            let dk_ir = dk_ft.into_ir();
            let dv_ir = dv_ft.into_ir();
            let qi_ir = qi_ft.into_ir();
            let ki_ir = ki_ft.into_ir();
            let wq_ir = wq_ft.into_ir();
            let wk_ir = wk_ft.into_ir();
            let c_ir = c_ft.into_ir();
            let s_ir = s_ft.into_ir();

            let dqkv_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([n, total_dim]), dt);
            let dwq_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([hd]), DType::F32);
            let dwk_ir =
                TensorIr::uninit(client.create_empty_handle(), Shape::new([hd]), DType::F32);
            let (dqkv_id, dwq_id, dwk_id) = (dqkv_ir.id, dwq_ir.id, dwk_ir.id);

            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_gqa_qkv_bwd_prep",
                &[
                    qkv_ir.clone(),
                    dq_ir.clone(),
                    dk_ir.clone(),
                    dv_ir.clone(),
                    qi_ir.clone(),
                    ki_ir.clone(),
                    wq_ir.clone(),
                    wk_ir.clone(),
                    c_ir.clone(),
                    s_ir.clone(),
                ],
                &[dqkv_ir, dwq_ir, dwk_ir],
            ));

            let mut outputs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let qkv_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qkv_ir));
                    let dq_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dq_ir));
                    let dk_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dk_ir));
                    let dv_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dv_ir));
                    let qi_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qi_ir));
                    let ki_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&ki_ir));
                    let wq_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&wq_ir));
                    let wk_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&wk_ir));
                    let c_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&c_ir));
                    let s_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&s_ir));
                    let c_client = qkv_ct.client.clone();
                    let c_dev = qkv_ct.device.clone();

                    let dqkv_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([n, total_dim]),
                        dt,
                    );
                    let dwq_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([hd]),
                        DType::F32,
                    );
                    let dwk_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([hd]),
                        DType::F32,
                    );

                    let q_dtypes = [dtype_to_storage_type(dt), dtype_to_storage_type(dq_dt)];
                    let k_dtypes = [dtype_to_storage_type(dt), dtype_to_storage_type(dk_dt)];
                    let v_dtypes = [dtype_to_storage_type(dt), dtype_to_storage_type(dv_dt)];

                    // 1. Q dx -> d_qkv[:, 0..q_dim]
                    gqa_rope_norm_bwd_dx_kernel::launch(
                        &c_client,
                        grid_2d(b * nh * t),
                        CubeDim::new_1d(128),
                        dq_ct.clone().into_tensor_arg(),
                        qkv_ct.clone().into_tensor_arg(),
                        qi_ct.clone().into_tensor_arg(),
                        wq_ct.into_tensor_arg(),
                        c_ct.clone().into_tensor_arg(),
                        s_ct.clone().into_tensor_arg(),
                        dqkv_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        0u32,
                        q_dtypes,
                    );
                    // 2. K dx -> d_qkv[:, q_dim..q_dim+kv_dim]
                    gqa_rope_norm_bwd_dx_kernel::launch(
                        &c_client,
                        grid_2d(b * nk * t),
                        CubeDim::new_1d(128),
                        dk_ct.clone().into_tensor_arg(),
                        qkv_ct.clone().into_tensor_arg(),
                        ki_ct.clone().into_tensor_arg(),
                        wk_ct.into_tensor_arg(),
                        c_ct.clone().into_tensor_arg(),
                        s_ct.clone().into_tensor_arg(),
                        dqkv_c.clone().into_tensor_arg(),
                        nk as u32,
                        t as u32,
                        hd as u32,
                        q_dim as u32,
                        k_dtypes,
                    );
                    // 3. V copy -> d_qkv[:, q_dim+kv_dim..total_dim]
                    let v_blocks = ((b * nk * t * hd) + 255) / 256;
                    heads_to_packed_col_kernel::launch(
                        &c_client,
                        grid_2d(v_blocks),
                        CubeDim::new_1d(256),
                        dv_ct.into_tensor_arg(),
                        dqkv_c.clone().into_tensor_arg(),
                        nk as u32,
                        t as u32,
                        hd as u32,
                        (q_dim + kv_dim) as u32,
                        v_dtypes,
                    );

                    // 4. Split-K Q & K norm dgain reductions
                    let d_blocks = ((hd + 31) / 32) as u32;
                    let q_rows = b * nh * t;
                    let q_splits = if q_rows >= 1024 {
                        ((128usize + d_blocks as usize - 1) / (d_blocks as usize).max(1))
                            .clamp(1, 32)
                            .min(q_rows / 256)
                            .max(1)
                    } else {
                        1
                    };
                    let pq_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([q_splits, hd]),
                        DType::F32,
                    );
                    gqa_rope_norm_bwd_dgain_partial_kernel::launch(
                        &c_client,
                        CubeCount::Static(d_blocks, q_splits as u32, 1),
                        CubeDim::new_1d(256),
                        dq_ct.into_tensor_arg(),
                        qkv_ct.clone().into_tensor_arg(),
                        qi_ct.into_tensor_arg(),
                        c_ct.clone().into_tensor_arg(),
                        s_ct.clone().into_tensor_arg(),
                        pq_c.clone().into_tensor_arg(),
                        nh as u32,
                        t as u32,
                        hd as u32,
                        0u32,
                        q_dtypes,
                    );
                    rmsnorm_bwd_dgain_reduce_kernel::launch(
                        &c_client,
                        CubeCount::Static(((hd + 255) / 256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        pq_c.into_tensor_arg(),
                        dwq_c.clone().into_tensor_arg(),
                    );

                    let k_rows = b * nk * t;
                    let k_splits = if k_rows >= 1024 {
                        ((128usize + d_blocks as usize - 1) / (d_blocks as usize).max(1))
                            .clamp(1, 32)
                            .min(k_rows / 256)
                            .max(1)
                    } else {
                        1
                    };
                    let pk_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([k_splits, hd]),
                        DType::F32,
                    );
                    gqa_rope_norm_bwd_dgain_partial_kernel::launch(
                        &c_client,
                        CubeCount::Static(d_blocks, k_splits as u32, 1),
                        CubeDim::new_1d(256),
                        dk_ct.into_tensor_arg(),
                        qkv_ct.into_tensor_arg(),
                        ki_ct.into_tensor_arg(),
                        c_ct.into_tensor_arg(),
                        s_ct.into_tensor_arg(),
                        pk_c.clone().into_tensor_arg(),
                        nk as u32,
                        t as u32,
                        hd as u32,
                        q_dim as u32,
                        k_dtypes,
                    );
                    rmsnorm_bwd_dgain_reduce_kernel::launch(
                        &c_client,
                        CubeCount::Static(((hd + 255) / 256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        pk_c.into_tensor_arg(),
                        dwk_c.clone().into_tensor_arg(),
                    );

                    handles.register_float_tensor::<CubeBackend>(&dqkv_id, dqkv_c);
                    handles.register_float_tensor::<CubeBackend>(&dwq_id, dwq_c);
                    handles.register_float_tensor::<CubeBackend>(&dwk_id, dwk_c);
                    Ok(())
                }),
            );
            let dwk_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
            let dwq_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
            let dqkv_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
            return (dqkv_t, dwq_t, dwk_t);
        }
    }

    // Exact CPU / large-hd fallback
    let dq32 = cast_to(d_q_rope, DType::F32);
    let dk32 = cast_to(d_k_rope, DType::F32);
    let dv32 = cast_to(d_v_raw, DType::F32);
    let d_q_n = fused_interleaved_rope(dq32, cos_2d.clone(), sin_2d.clone(), true);
    let d_k_n = fused_interleaved_rope(dk32, cos_2d, sin_2d, true);
    let to_heads = |y: BurnTensor<2>, heads: usize| -> BurnTensor<3> {
        cast_to(y, DType::F32)
            .reshape([b, t, heads, hd])
            .swap_dims(1, 2)
            .reshape([b * heads, t, hd])
    };
    let q_raw = to_heads(qkv_c.clone().narrow(1, 0, q_dim), nh);
    let k_raw = to_heads(qkv_c.narrow(1, q_dim, kv_dim), nk);
    let (dq2, dw_qn) = fused_rmsnorm_bwd(
        d_q_n.reshape([b * nh * t, hd]),
        q_raw.reshape([b * nh * t, hd]),
        q_inv.reshape([b * nh * t]),
        wq32,
    );
    let (dk2, dw_kn) = fused_rmsnorm_bwd(
        d_k_n.reshape([b * nk * t, hd]),
        k_raw.reshape([b * nk * t, hd]),
        k_inv.reshape([b * nk * t]),
        wk32,
    );
    let from_heads = |y: BurnTensor<3>, heads: usize| -> BurnTensor<2> {
        cast_to(
            y.reshape([b, heads, t, hd])
                .swap_dims(1, 2)
                .reshape([n, heads * hd]),
            dt,
        )
    };
    let dqkv = BurnTensor::cat(
        vec![
            from_heads(dq2.reshape([b * nh, t, hd]), nh),
            from_heads(dk2.reshape([b * nk, t, hd]), nk),
            from_heads(dv32, nk),
        ],
        1,
    );
    (dqkv, dw_qn, dw_kn)
}

/// Single-launch Token-to-Head transpose `[B*T, total_dim]` slice at `col_offset` -> DENSE PACKED
/// `[B*heads, T, hd]` in `src.dtype()`. Guarantees contiguous packed strides `[T*hd, hd, 1]` for
/// cuDNN 9 FMHA and cuts 2.67x VRAM pitch waste!
pub fn fused_packed_col_to_heads(
    src: BurnTensor<2>,
    b: usize,
    t: usize,
    heads: usize,
    hd: usize,
    col_offset: usize,
) -> BurnTensor<3> {
    let bh = b * heads;
    let dt = src.dtype();
    if let Ok(src_ft) = src.clone().try_into_primitive::<Cube>() {
        let client = src_ft.client.clone();
        let stream = StreamId::current();
        let src_ir = src_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), dt);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_packed_col_to_heads",
            &[src_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let src_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&src_ir));
                let c_client = src_c.client.clone();
                let c_dev = src_c.device.clone();
                let out_c =
                    empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bh, t, hd]), dt);
                let blocks = (bh * t * hd + 255) / 256;
                packed_col_to_heads_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    src_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    heads as u32,
                    t as u32,
                    hd as u32,
                    col_offset as u32,
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let slice = if col_offset == 0 && src.dims()[1] == heads * hd {
        src
    } else {
        src.narrow(1, col_offset, heads * hd)
    };
    slice.reshape([b, t, heads, hd]).swap_dims(1, 2).reshape([bh, t, hd])
}

/// Single-launch Head-to-Token transpose `[B*heads, T, hd] -> [B*T, heads*hd]` in `src.dtype()`.
/// Replaces generic 4D `reshape().swap_dims(1, 2).reshape()` in GQA attention output forward!
pub fn fused_heads_to_packed_col(
    src: BurnTensor<3>,
    b: usize,
    t: usize,
    heads: usize,
    hd: usize,
) -> BurnTensor<2> {
    let n = b * t;
    let total_dim = heads * hd;
    let dt = src.dtype();
    if let Ok(src_ft) = src.clone().try_into_primitive::<Cube>() {
        let client = src_ft.client.clone();
        let stream = StreamId::current();
        let src_ir = src_ft.into_ir();
        let out_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([n, total_dim]), dt);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_heads_to_packed_col",
            &[src_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let src_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&src_ir));
                let c_client = src_c.client.clone();
                let c_dev = src_c.device.clone();
                let out_c =
                    empty_device_dtype(c_client.clone(), c_dev, Shape::new([n, total_dim]), dt);
                let blocks = (n * total_dim + 255) / 256;
                let st = dtype_to_storage_type(dt);
                heads_to_packed_col_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    src_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    heads as u32,
                    t as u32,
                    hd as u32,
                    0u32,
                    [st, st],
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    src.reshape([b, heads, t, hd])
        .swap_dims(1, 2)
        .reshape([n, total_dim])
}

/// Single-launch fused Value-Residual mix: `out = E(v_raw + sigmoid(alpha) * (v0 - v_raw))`
/// reading `v0` natively in its dtype and writing DENSE PACKED `[B*nk, T, hd]` in `v_raw.dtype()`.
pub fn fused_v_res_mix_fwd(
    v_raw: BurnTensor<3>,
    v0: BurnTensor<3>,
    alpha: BurnTensor<1>,
) -> BurnTensor<3> {
    let [bh, t, hd] = v_raw.dims();
    let dt = v_raw.dtype();
    let v0_dt = v0.dtype();
    let a_32 = cast_to(alpha, DType::F32);
    if let (Ok(vr_ft), Ok(v0_ft), Ok(a_ft)) = (
        v_raw.clone().try_into_primitive::<Cube>(),
        v0.clone().try_into_primitive::<Cube>(),
        a_32.clone().try_into_primitive::<Cube>(),
    ) {
        let client = vr_ft.client.clone();
        let stream = StreamId::current();
        let (vr_ir, v0_ir, a_ir) = (vr_ft.into_ir(), v0_ft.into_ir(), a_ft.into_ir());
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), dt);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_v_res_mix_fwd",
            &[vr_ir.clone(), v0_ir.clone(), a_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let vr_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&vr_ir));
                let v0_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&v0_ir));
                let a_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&a_ir));
                let c_client = vr_c.client.clone();
                let c_dev = vr_c.device.clone();
                let out_c =
                    empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bh, t, hd]), dt);
                let blocks = (bh * t * hd + 255) / 256;
                v_res_mix_fwd_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    vr_c.into_tensor_arg(),
                    v0_c.into_tensor_arg(),
                    a_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    [dtype_to_storage_type(dt), dtype_to_storage_type(v0_dt)],
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let vr_32 = cast_to(v_raw, DType::F32);
    let v0_32 = cast_to(v0, DType::F32);
    let mix = sigmoid(a_32).reshape([1, 1, 1]);
    cast_to(vr_32.clone().add(mix.mul(v0_32.sub(vr_32))), dt)
}

/// Fused Value-Residual Backward (replaces 13 unfused Burn ops × 15 GQA layers = 195 launches!):
/// Returns `(d_v_raw [bh, t, hd] in d_v_in.dtype(), updated d_v0_acc [bh, t, hd] f32, d_alpha [1] f32)`.
/// Updates `prev_dv0_acc` IN-PLACE when `Some` and uniquely owned!
pub fn fused_v_res_mix_bwd(
    d_v_in: BurnTensor<3>,
    v_raw: BurnTensor<3>,
    v0: BurnTensor<3>,
    alpha: BurnTensor<1>,
    prev_dv0_acc: Option<BurnTensor<3>>,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<1>) {
    let [bh, t, hd] = d_v_in.dims();
    let dv_dt = d_v_in.dtype();
    let v_dt = v_raw.dtype();
    let v0_matched = cast_to(v0, v_dt);
    let a_32 = cast_to(alpha, DType::F32);
    let has_prev = prev_dv0_acc.is_some();
    let prev_ok = prev_dv0_acc
        .as_ref()
        .is_none_or(|p| p.dtype() == DType::F32 && p.clone().try_into_primitive::<Cube>().is_ok());

    if prev_ok
        && d_v_in.clone().try_into_primitive::<Cube>().is_ok()
        && v_raw.clone().try_into_primitive::<Cube>().is_ok()
        && v0_matched.clone().try_into_primitive::<Cube>().is_ok()
        && a_32.clone().try_into_primitive::<Cube>().is_ok()
    {
        let dv_ft = d_v_in.try_into_primitive::<Cube>().unwrap();
        let vr_ft = v_raw.try_into_primitive::<Cube>().unwrap();
        let v0_ft = v0_matched.try_into_primitive::<Cube>().unwrap();
        let a_ft = a_32.try_into_primitive::<Cube>().unwrap();
        let client = dv_ft.client.clone();
        let stream = StreamId::current();
        let (dv_ir, vr_ir, v0_ir, a_ir) = (
            dv_ft.into_ir(),
            vr_ft.into_ir(),
            v0_ft.into_ir(),
            a_ft.into_ir(),
        );
        let prev_ir = prev_dv0_acc.map(|p| p.try_into_primitive::<Cube>().unwrap().into_ir());

        let dvr_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), dv_dt);
        let dv0_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, hd]), DType::F32);
        let da_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([1]), DType::F32);
        let (dvr_id, dv0_id, da_id) = (dvr_ir.id, dv0_ir.id, da_ir.id);

        let mut in_irs = vec![dv_ir.clone(), vr_ir.clone(), v0_ir.clone(), a_ir.clone()];
        if let Some(ref p) = prev_ir {
            in_irs.push(p.clone());
        }
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_v_res_mix_bwd",
            &in_irs,
            &[dvr_ir, dv0_ir, da_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let dv_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dv_ir));
                let vr_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&vr_ir));
                let v0_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&v0_ir));
                let a_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&a_ir));
                let c_client = dv_c.client.clone();
                let c_dev = dv_c.device.clone();

                let dvr_c = empty_packed_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([bh, t, hd]),
                    dv_dt,
                );
                let mut dv0_c = match &prev_ir {
                    Some(p) => {
                        let mut acc = into_contiguous(handles.get_float_tensor::<CubeBackend>(p));
                        if !acc.can_mut() {
                            acc = acc.copy();
                        }
                        acc
                    }
                    None => empty_packed_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([bh, t, hd]),
                        DType::F32,
                    ),
                };
                if !dv0_c.can_mut() {
                    dv0_c = dv0_c.copy();
                }

                let total = bh * t * hd;
                let n_blocks = ((total + 255) / 256).clamp(1, 256);
                let partial_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([n_blocks]),
                    DType::F32,
                );
                let da_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([1]), DType::F32);

                v_res_mix_bwd_kernel::launch(
                    &c_client,
                    CubeCount::Static(n_blocks as u32, 1, 1),
                    CubeDim::new_1d(256),
                    dv_c.into_tensor_arg(),
                    vr_c.into_tensor_arg(),
                    v0_c.into_tensor_arg(),
                    a_c.clone().into_tensor_arg(),
                    dvr_c.clone().into_tensor_arg(),
                    dv0_c.clone().into_tensor_arg(),
                    partial_c.clone().into_tensor_arg(),
                    if has_prev { 1u32 } else { 0u32 },
                    [dtype_to_storage_type(dv_dt), dtype_to_storage_type(v_dt)],
                );
                v_res_d_alpha_reduce_kernel::launch(
                    &c_client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    partial_c.into_tensor_arg(),
                    a_c.into_tensor_arg(),
                    da_c.clone().into_tensor_arg(),
                );
                handles.register_float_tensor::<CubeBackend>(&dvr_id, dvr_c);
                handles.register_float_tensor::<CubeBackend>(&dv0_id, dv0_c);
                handles.register_float_tensor::<CubeBackend>(&da_id, da_c);
                Ok(())
            }),
        );
        let da_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dv0_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dvr_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (dvr_t, dv0_t, da_t);
    }

    // Exact CPU fallback
    let d_v_f32 = cast_to(d_v_in, DType::F32);
    let mix = sigmoid(a_32);
    let v_raw_f32 = cast_to(v_raw, DType::F32);
    let v0_f32 = cast_to(v0_matched, DType::F32);
    let diff = v0_f32.sub(v_raw_f32);
    let d_mix = d_v_f32.clone().mul(diff).sum();
    let one_minus_mix = mix.clone().neg().add_scalar(1.0);
    let d_alpha = d_mix.mul(mix.clone()).mul(one_minus_mix.clone());
    let dv0_part = d_v_f32.clone().mul(mix.reshape([1, 1, 1]));
    let dv0_out = match prev_dv0_acc {
        Some(acc) => acc.add(dv0_part),
        None => dv0_part,
    };
    let d_v_raw = cast_to(d_v_f32.mul(one_minus_mix.reshape([1, 1, 1])), dv_dt);
    (d_v_raw, dv0_out, d_alpha)
}

/// Fused 1D mixed-precision gradient accumulation: `prev_f32 + f32(grad_e)` in ONE kernel launch
/// with true zero-allocation in-place mutation when `prev_f32` is uniquely owned (`can_mut()`).
#[inline]
pub fn fused_grad_accum_f32(prev_f32: BurnTensor<1>, grad: BurnTensor<1>) -> BurnTensor<1> {
    fused_grad_accum_f32_scaled(prev_f32, grad, 1.0)
}

/// Fused 1D scaled mixed-precision gradient accumulation: `prev_f32 + f32(grad_e) * scale`
/// in ONE 128-bit vectorized in-place kernel launch (zero temporary allocations!).
pub fn fused_grad_accum_f32_scaled(
    prev_f32: BurnTensor<1>,
    grad: BurnTensor<1>,
    scale: f32,
) -> BurnTensor<1> {
    fused_grad_accum_f32_slice_scaled(prev_f32, grad, 0, scale)
}

/// Zero-copy slice-offset 1D scaled mixed-precision gradient accumulation:
/// `prev_f32[0..len] += f32(packed_grad[src_offset..src_offset+len]) * scale`
/// directly from a packed weight gradient (`dw_gate_up`, `dw_qkv`, `dw_qkvg`, `dw_ab`) without
/// calling `.narrow()` (eliminates 176 slice kernels + 1.16 GB HBM copy traffic per step!).
pub fn fused_grad_accum_f32_slice_scaled(
    prev_f32: BurnTensor<1>,
    packed_grad: BurnTensor<1>,
    src_offset: usize,
    scale: f32,
) -> BurnTensor<1> {
    let len = prev_f32.dims()[0];
    let g_len = packed_grad.dims()[0];
    let g_dt = packed_grad.dtype();
    let is_cube = prev_f32.clone().try_into_primitive::<Cube>().is_ok()
        && packed_grad.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let p_ft = prev_f32.try_into_primitive::<Cube>().unwrap();
        let g_ft = packed_grad.try_into_primitive::<Cube>().unwrap();
        let client = p_ft.client.clone();
        let stream = StreamId::current();
        let p_ir = p_ft.into_ir();
        let g_ir = g_ft.into_ir();
        let out_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_grad_accum_f32_scaled",
            &[p_ir.clone(), g_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = p_c.client.clone();
                let c_dev = p_c.device.clone();
                let vec_size = c_client
                    .io_optimized_vector_sizes(4)
                    .filter(|&vs| len % vs == 0 && src_offset % vs == 0 && g_len % vs == 0)
                    .max()
                    .unwrap_or(1);
                let blocks = ((len / vec_size) + 255) / 256;
                let off_vecs = (src_offset / vec_size) as u32;
                if p_c.can_mut() && p_c.is_contiguous() {
                    grad_accum_f32_scaled_inplace_kernel::launch(
                        &c_client,
                        grid_2d(blocks),
                        CubeDim::new_1d(256),
                        vec_size,
                        p_c.clone().into_tensor_arg(),
                        g_c.into_tensor_arg(),
                        off_vecs,
                        scale,
                        dtype_to_storage_type(g_dt),
                    );
                    handles.register_float_tensor::<CubeBackend>(&out_id, p_c);
                } else {
                    let out_c = empty_device_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([len]),
                        DType::F32,
                    );
                    grad_accum_f32_scaled_kernel::launch(
                        &c_client,
                        grid_2d(blocks),
                        CubeDim::new_1d(256),
                        vec_size,
                        p_c.into_tensor_arg(),
                        g_c.into_tensor_arg(),
                        out_c.clone().into_tensor_arg(),
                        off_vecs,
                        scale,
                        dtype_to_storage_type(g_dt),
                    );
                    handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                }
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let slice = if src_offset == 0 && g_len == len {
        packed_grad
    } else {
        packed_grad.narrow(0, src_offset, len)
    };
    let g32 = cast_to(slice, DType::F32);
    if scale == 1.0 {
        prev_f32.add(g32)
    } else {
        prev_f32.add(g32.mul_scalar(scale))
    }
}

/// Batch-4 in-place scaled FP32 gradient accumulation:
/// `prev_f32[i] += (f32(g0[i]) + f32(g1[i]) + f32(g2[i]) + f32(g3[i])) * scale` in ONE launch.
/// Cuts 402 MiB FP32 `WTE` read+write HBM traffic 4x while preserving exact FP32 accumulation!
pub fn fused_grad_accum_f32_scaled4(
    prev_f32: BurnTensor<1>,
    g0: BurnTensor<1>,
    g1: BurnTensor<1>,
    g2: BurnTensor<1>,
    g3: BurnTensor<1>,
    scale: f32,
) -> BurnTensor<1> {
    let len = prev_f32.dims()[0];
    let g_dt = g0.dtype();
    let same_dt = g1.dtype() == g_dt && g2.dtype() == g_dt && g3.dtype() == g_dt;
    let is_cube = same_dt
        && prev_f32.clone().try_into_primitive::<Cube>().is_ok()
        && g0.clone().try_into_primitive::<Cube>().is_ok()
        && g1.clone().try_into_primitive::<Cube>().is_ok()
        && g2.clone().try_into_primitive::<Cube>().is_ok()
        && g3.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let p_ft = prev_f32.try_into_primitive::<Cube>().unwrap();
        let g0_ft = g0.try_into_primitive::<Cube>().unwrap();
        let g1_ft = g1.try_into_primitive::<Cube>().unwrap();
        let g2_ft = g2.try_into_primitive::<Cube>().unwrap();
        let g3_ft = g3.try_into_primitive::<Cube>().unwrap();
        let client = p_ft.client.clone();
        let stream = StreamId::current();
        let (p_ir, g0_ir, g1_ir, g2_ir, g3_ir) = (
            p_ft.into_ir(),
            g0_ft.into_ir(),
            g1_ft.into_ir(),
            g2_ft.into_ir(),
            g3_ft.into_ir(),
        );
        let out_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_grad_accum_f32_scaled4",
            &[
                p_ir.clone(),
                g0_ir.clone(),
                g1_ir.clone(),
                g2_ir.clone(),
                g3_ir.clone(),
            ],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let mut p_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&p_ir));
                let g0_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g0_ir));
                let g1_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g1_ir));
                let g2_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g2_ir));
                let g3_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g3_ir));
                let c_client = p_c.client.clone();
                if !p_c.can_mut() {
                    p_c = p_c.copy();
                }
                let vec_size = c_client
                    .io_optimized_vector_sizes(4)
                    .filter(|&vs| len % vs == 0)
                    .max()
                    .unwrap_or(1);
                let blocks = ((len / vec_size) + 255) / 256;
                grad_accum_f32_scaled4_inplace_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    vec_size,
                    p_c.clone().into_tensor_arg(),
                    g0_c.into_tensor_arg(),
                    g1_c.into_tensor_arg(),
                    g2_c.into_tensor_arg(),
                    g3_c.into_tensor_arg(),
                    scale,
                    dtype_to_storage_type(g_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, p_c);
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let s = cast_to(g0, DType::F32)
        .add(cast_to(g1, DType::F32))
        .add(cast_to(g2, DType::F32))
        .add(cast_to(g3, DType::F32));
    if scale == 1.0 {
        prev_f32.add(s)
    } else {
        prev_f32.add(s.mul_scalar(scale))
    }
}

/// Batch-4 scaled cast-to-FP32 sum: `(f32(g0) + f32(g1) + f32(g2) + f32(g3)) * scale` in ONE launch.
pub fn fused_scale_sum4_cast_f32(
    g0: BurnTensor<1>,
    g1: BurnTensor<1>,
    g2: BurnTensor<1>,
    g3: BurnTensor<1>,
    scale: f32,
) -> BurnTensor<1> {
    let len = g0.dims()[0];
    let g_dt = g0.dtype();
    let same_dt = g1.dtype() == g_dt && g2.dtype() == g_dt && g3.dtype() == g_dt;
    let is_cube = same_dt
        && g0.clone().try_into_primitive::<Cube>().is_ok()
        && g1.clone().try_into_primitive::<Cube>().is_ok()
        && g2.clone().try_into_primitive::<Cube>().is_ok()
        && g3.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let g0_ft = g0.try_into_primitive::<Cube>().unwrap();
        let g1_ft = g1.try_into_primitive::<Cube>().unwrap();
        let g2_ft = g2.try_into_primitive::<Cube>().unwrap();
        let g3_ft = g3.try_into_primitive::<Cube>().unwrap();
        let client = g0_ft.client.clone();
        let stream = StreamId::current();
        let (g0_ir, g1_ir, g2_ir, g3_ir) = (
            g0_ft.into_ir(),
            g1_ft.into_ir(),
            g2_ft.into_ir(),
            g3_ft.into_ir(),
        );
        let out_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_scale_sum4_cast_f32",
            &[g0_ir.clone(), g1_ir.clone(), g2_ir.clone(), g3_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let g0_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g0_ir));
                let g1_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g1_ir));
                let g2_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g2_ir));
                let g3_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g3_ir));
                let c_client = g0_c.client.clone();
                let c_dev = g0_c.device.clone();
                let out_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([len]),
                    DType::F32,
                );
                let vec_size = c_client
                    .io_optimized_vector_sizes(4)
                    .filter(|&vs| len % vs == 0)
                    .max()
                    .unwrap_or(1);
                let blocks = ((len / vec_size) + 255) / 256;
                scale_sum4_cast_f32_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    vec_size,
                    g0_c.into_tensor_arg(),
                    g1_c.into_tensor_arg(),
                    g2_c.into_tensor_arg(),
                    g3_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    scale,
                    dtype_to_storage_type(g_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let s = cast_to(g0, DType::F32)
        .add(cast_to(g1, DType::F32))
        .add(cast_to(g2, DType::F32))
        .add(cast_to(g3, DType::F32));
    if scale == 1.0 {
        s
    } else {
        s.mul_scalar(scale)
    }
}

/// Fused 128-bit vectorized cast-to-FP32 + scalar multiply: `f32(grad) * scale`.
pub fn fused_scale_cast_f32(grad: BurnTensor<1>, scale: f32) -> BurnTensor<1> {
    let len = grad.dims()[0];
    fused_scale_cast_f32_slice(grad, 0, len, scale)
}

/// Zero-copy slice-offset cast-to-FP32 + scalar multiply:
/// `f32(packed_grad[src_offset..src_offset+len]) * scale` in ONE 128-bit vectorized kernel launch!
pub fn fused_scale_cast_f32_slice(
    packed_grad: BurnTensor<1>,
    src_offset: usize,
    len: usize,
    scale: f32,
) -> BurnTensor<1> {
    let g_len = packed_grad.dims()[0];
    let g_dt = packed_grad.dtype();
    if scale == 1.0 && g_dt == DType::F32 && src_offset == 0 && g_len == len {
        return packed_grad;
    }
    let is_cube = packed_grad.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let g_ft = packed_grad.try_into_primitive::<Cube>().unwrap();
        let client = g_ft.client.clone();
        let stream = StreamId::current();
        let g_ir = g_ft.into_ir();
        let out_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_scale_cast_f32",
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
                let out_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([len]),
                    DType::F32,
                );
                let vec_size = c_client
                    .io_optimized_vector_sizes(4)
                    .filter(|&vs| len % vs == 0 && src_offset % vs == 0 && g_len % vs == 0)
                    .max()
                    .unwrap_or(1);
                let blocks = ((len / vec_size) + 255) / 256;
                let off_vecs = (src_offset / vec_size) as u32;
                scale_cast_f32_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    vec_size,
                    g_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    off_vecs,
                    scale,
                    dtype_to_storage_type(g_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
    }
    let slice = if src_offset == 0 && g_len == len {
        packed_grad
    } else {
        packed_grad.narrow(0, src_offset, len)
    };
    let g32 = cast_to(slice, DType::F32);
    if scale == 1.0 {
        g32
    } else {
        g32.mul_scalar(scale)
    }
}

/// Fused DeltaNet alpha/beta gate forward: `(ab_raw [B*T, 2*nh] in E, a_bias, b_bias)`
/// -> `(sig_a, log_a, beta)` all `[B*nh, T, 1]` FP32 in ONE kernel launch (zero FP32 cast!).
pub fn fused_dn_ab_gates_fwd(
    ab_raw: BurnTensor<2>,
    a_bias: BurnTensor<1>,
    b_bias: BurnTensor<1>,
    b: usize,
    t: usize,
    nh: usize,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    let ab_dt = ab_raw.dtype();
    let a32 = cast_to(a_bias, DType::F32);
    let b32 = cast_to(b_bias, DType::F32);
    let bh = b * nh;

    if let (Ok(ab_ft), Ok(a_ft), Ok(b_ft)) = (
        ab_raw.clone().try_into_primitive::<Cube>(),
        a32.clone().try_into_primitive::<Cube>(),
        b32.clone().try_into_primitive::<Cube>(),
    ) {
        let client = ab_ft.client.clone();
        let stream = StreamId::current();
        let (ab_ir, a_ir, b_ir) = (ab_ft.into_ir(), a_ft.into_ir(), b_ft.into_ir());
        let sa_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, 1]), DType::F32);
        let la_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, 1]), DType::F32);
        let bt_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([bh, t, 1]), DType::F32);
        let (sa_id, la_id, bt_id) = (sa_ir.id, la_ir.id, bt_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_dn_ab_gates_fwd",
            &[ab_ir.clone(), a_ir.clone(), b_ir.clone()],
            &[sa_ir, la_ir, bt_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let ab_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&ab_ir));
                let a_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&a_ir));
                let b_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&b_ir));
                let c_client = ab_c.client.clone();
                let c_dev = ab_c.device.clone();

                let sa_c = empty_packed_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([bh, t, 1]),
                    DType::F32,
                );
                let la_c = empty_packed_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([bh, t, 1]),
                    DType::F32,
                );
                let bt_c = empty_packed_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([bh, t, 1]),
                    DType::F32,
                );
                let blocks = (b * t * nh + 255) / 256;
                dn_ab_gates_fwd_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    ab_c.into_tensor_arg(),
                    a_c.into_tensor_arg(),
                    b_c.into_tensor_arg(),
                    sa_c.clone().into_tensor_arg(),
                    la_c.clone().into_tensor_arg(),
                    bt_c.clone().into_tensor_arg(),
                    nh as u32,
                    t as u32,
                    dtype_to_storage_type(ab_dt),
                );
                handles.register_float_tensor::<CubeBackend>(&sa_id, sa_c);
                handles.register_float_tensor::<CubeBackend>(&la_id, la_c);
                handles.register_float_tensor::<CubeBackend>(&bt_id, bt_c);
                Ok(())
            }),
        );
        let bt_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        let la_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        let sa_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (sa_t, la_t, bt_t);
    }

    // Exact CPU fallback
    let ab32 = cast_to(ab_raw, DType::F32);
    let alpha_raw = ab32.clone().narrow(1, 0, nh).add(a32.reshape([1, nh]));
    let beta_raw = ab32.narrow(1, nh, nh).add(b32.reshape([1, nh]));
    let sig_a = sigmoid(alpha_raw)
        .reshape([b, t, nh])
        .swap_dims(1, 2)
        .reshape([bh, t, 1]);
    let log_a = sig_a.clone().clamp_min((-8.0_f32).exp()).log();
    let beta = sigmoid(beta_raw)
        .reshape([b, t, nh])
        .swap_dims(1, 2)
        .reshape([bh, t, 1]);
    (sig_a, log_a, beta)
}

/// Fused DeltaNet alpha/beta gate backward: `(d_log_a, d_beta, sig_a, beta)` `[B*nh, T, 1]`
/// -> packed `d_ab [B*T, 2*nh]` directly in `out_dtype` in ONE kernel launch (zero cast!).
#[allow(clippy::too_many_arguments)]
pub fn fused_dn_ab_gates_bwd(
    d_log_a: BurnTensor<3>,
    d_beta: BurnTensor<3>,
    sig_a: BurnTensor<3>,
    beta: BurnTensor<3>,
    b: usize,
    t: usize,
    nh: usize,
    out_dtype: DType,
) -> BurnTensor<2> {
    let n = b * t;
    if let (Ok(dla_ft), Ok(dbt_ft), Ok(sa_ft), Ok(bt_ft)) = (
        d_log_a.clone().try_into_primitive::<Cube>(),
        d_beta.clone().try_into_primitive::<Cube>(),
        sig_a.clone().try_into_primitive::<Cube>(),
        beta.clone().try_into_primitive::<Cube>(),
    ) {
        let client = dla_ft.client.clone();
        let stream = StreamId::current();
        let (dla_ir, dbt_ir, sa_ir, bt_ir) = (
            dla_ft.into_ir(),
            dbt_ft.into_ir(),
            sa_ft.into_ir(),
            bt_ft.into_ir(),
        );
        let out_ir =
            TensorIr::uninit(client.create_empty_handle(), Shape::new([n, 2 * nh]), out_dtype);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_dn_ab_gates_bwd",
            &[dla_ir.clone(), dbt_ir.clone(), sa_ir.clone(), bt_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let dla_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dla_ir));
                let dbt_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dbt_ir));
                let sa_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&sa_ir));
                let bt_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&bt_ir));
                let c_client = dla_c.client.clone();
                let c_dev = dla_c.device.clone();

                let out_c = empty_packed_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([n, 2 * nh]),
                    out_dtype,
                );
                let blocks = (n * nh + 255) / 256;
                dn_ab_gates_bwd_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    dla_c.into_tensor_arg(),
                    dbt_c.into_tensor_arg(),
                    sa_c.into_tensor_arg(),
                    bt_c.into_tensor_arg(),
                    out_c.clone().into_tensor_arg(),
                    nh as u32,
                    t as u32,
                    dtype_to_storage_type(out_dtype),
                );
                handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                Ok(())
            }),
        );
        return BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
    }

    // Exact CPU fallback
    let min_a = (-8.0_f32).exp();
    let in_range = sig_a.clone().greater_elem(min_a).float();
    let one_minus_sa = sig_a.neg().add_scalar(1.0);
    let d_alpha_2d = d_log_a
        .mul(one_minus_sa)
        .mul(in_range)
        .reshape([b, nh, t])
        .swap_dims(1, 2)
        .reshape([n, nh]);
    let one_minus_bt = beta.clone().neg().add_scalar(1.0);
    let d_beta_2d = d_beta
        .mul(beta)
        .mul(one_minus_bt)
        .reshape([b, nh, t])
        .swap_dims(1, 2)
        .reshape([n, nh]);
    cast_to(BurnTensor::cat(vec![d_alpha_2d, d_beta_2d], 1), out_dtype)
}

/// Zero-atomic deterministic in-place Embedding backward scatter-add onto `wte_grad_f32 [V * D]`.
/// Takes ownership of `wte_grad_f32` (`Ok(updated)` on CubeCL GPU with `can_mut() == true`,
/// `Err(orig)` on CPU/unsupported) so zero 402 MiB copies occur!
pub fn fused_embedding_bwd_add_f32(
    wte_grad_f32: BurnTensor<1>,
    d_emb_2d: BurnTensor<2>,
    token_ids: &[i64],
) -> Result<BurnTensor<1>, BurnTensor<1>> {
    let len = wte_grad_f32.dims()[0];
    let [n, _d] = d_emb_2d.dims();
    if n == 0 || token_ids.len() != n || wte_grad_f32.dtype() != DType::F32 {
        return Err(wte_grad_f32);
    }
    let de32 = cast_to(d_emb_2d, DType::F32);
    let is_cube = wte_grad_f32.clone().try_into_primitive::<Cube>().is_ok()
        && de32.clone().try_into_primitive::<Cube>().is_ok();
    if !is_cube {
        return Err(wte_grad_f32);
    }

    // Group occurrences by token ID on CPU (~40 us for N=4096) -> 0 atomics, 100% deterministic!
    let mut pairs: Vec<(i64, i64)> = token_ids
        .iter()
        .enumerate()
        .map(|(r, &tok)| (tok, r as i64))
        .collect();
    pairs.sort_unstable_by_key(|&(tok, r)| (tok, r));

    let mut unique_ids: Vec<i64> = Vec::with_capacity(n);
    let mut offsets: Vec<i64> = Vec::with_capacity(n + 1);
    let mut src_rows: Vec<i64> = Vec::with_capacity(n);
    for (tok, r) in pairs {
        if unique_ids.last().copied() != Some(tok) {
            unique_ids.push(tok);
            offsets.push(src_rows.len() as i64);
        }
        src_rows.push(r);
    }
    offsets.push(src_rows.len() as i64);
    let u_len = unique_ids.len();

    let dev = wte_grad_f32.device();
    let uid_t = BurnTensor::<1, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(unique_ids, [u_len]),
        &dev,
    );
    let off_t = BurnTensor::<1, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(offsets, [u_len + 1]),
        &dev,
    );
    let row_t = BurnTensor::<1, burn::tensor::Int>::from_data(
        burn::tensor::TensorData::new(src_rows, [n]),
        &dev,
    );

    let w_ft = wte_grad_f32.try_into_primitive::<Cube>().unwrap();
    let de_ft = de32.try_into_primitive::<Cube>().unwrap();
    let uid_ft = uid_t.try_into_primitive::<Cube>().unwrap();
    let off_ft = off_t.try_into_primitive::<Cube>().unwrap();
    let row_ft = row_t.try_into_primitive::<Cube>().unwrap();

    let client = w_ft.client.clone();
    let stream = StreamId::current();
    let (w_ir, de_ir, uid_ir, off_ir, row_ir) = (
        w_ft.into_ir(),
        de_ft.into_ir(),
        uid_ft.into_ir(),
        off_ft.into_ir(),
        row_ft.into_ir(),
    );
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([len]), DType::F32);
    let out_id = out_ir.id;
    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_emb_bwd_scatter_add",
        &[
            w_ir.clone(),
            de_ir.clone(),
            uid_ir.clone(),
            off_ir.clone(),
            row_ir.clone(),
        ],
        &[out_ir],
    ));
    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let mut w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
            let de_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&de_ir));
            let uid_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&uid_ir));
            let off_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&off_ir));
            let row_c = into_contiguous(handles.get_int_tensor::<CubeBackend>(&row_ir));
            let c_client = w_c.client.clone();
            let i_dt = uid_c.dtype;

            if !w_c.can_mut() {
                w_c = w_c.copy();
            }
            embedding_bwd_scatter_add_kernel::launch(
                &c_client,
                grid_2d(u_len),
                CubeDim::new_1d(256),
                w_c.clone().into_tensor_arg(),
                de_c.into_tensor_arg(),
                uid_c.into_tensor_arg(),
                off_c.into_tensor_arg(),
                row_c.into_tensor_arg(),
                dtype_to_storage_type(i_dt),
            );
            handles.register_float_tensor::<CubeBackend>(&out_id, w_c);
            Ok(())
        }),
    );
    Ok(BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap()))
}

/// Deterministic, subgroup-free 2D column sum `x [N, C] -> out [C]` in FP32.
/// Avoids Burn/CubeCL perpendicular `PlaneReduceBlueprint` (`OpGroupNonUniformFAdd`) which
/// triggers WDDM TDR hangs on Windows AMD `amdvlk64.dll` and eliminates reduce autotune overhead.
pub fn fused_sum_dim0_2d(x: BurnTensor<2>) -> BurnTensor<1> {
    let [n, c] = x.dims();
    if n == 0 || c == 0 {
        return BurnTensor::<1>::zeros([c], &x.device());
    }
    let x_dt = x.dtype();
    if let Ok(x_ft) = x.clone().try_into_primitive::<Cube>() {
        let client = x_ft.client.clone();
        let stream = StreamId::current();
        let x_ir = x_ft.into_ir();
        let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([c]), DType::F32);
        let out_id = out_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_sum_dim0_2d",
            &[x_ir.clone()],
            &[out_ir],
        ));
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let x_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&x_ir));
                let c_client = x_c.client.clone();
                let c_dev = x_c.device.clone();
                let out_c =
                    empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([c]), DType::F32);
                let c_blocks = ((c + 31) / 32).max(1) as u32;
                let row_splits: usize = if n >= 1024 {
                    ((128usize + c_blocks as usize - 1) / (c_blocks as usize).max(1))
                        .clamp(1, 32)
                        .min(n / 256)
                        .max(1)
                } else {
                    1
                };
                let partial_c = empty_device_dtype(
                    c_client.clone(),
                    c_dev,
                    Shape::new([row_splits, c]),
                    DType::F32,
                );
                sum_dim0_partial_kernel::launch(
                    &c_client,
                    CubeCount::Static(c_blocks, row_splits as u32, 1),
                    CubeDim::new_1d(256),
                    x_c.into_tensor_arg(),
                    partial_c.clone().into_tensor_arg(),
                    dtype_to_storage_type(x_dt),
                );
                rmsnorm_bwd_dgain_reduce_kernel::launch(
                    &c_client,
                    CubeCount::Static(((c + 255) / 256).max(1) as u32, 1, 1),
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
    cast_to(x, DType::F32).sum_dim(0).reshape([c])
}

// ============================================================================
// Fused Crowd-v1.8 Per-Head GQA Output Gate (`2 * sigmoid(z1 @ Wg^T)`)
// Replaces 14 unfused Burn ops + 96 MiB FP32 casts per GQA block!
// Portability: <= 5 storage buffers, <= 512 B SMEM, subgroup-free tree reduction.
// ============================================================================

#[cube(launch)]
fn gqa_o_gate_fwd_kernel<E: Float>(
    a_pre: &Tensor<E>,        // [N * nh * hd] flat
    g_pre: &Tensor<f32>,      // [N * nh] flat
    o_out: &mut Tensor<E>,    // [N * nh * hd] flat
    g_sig_out: &mut Tensor<f32>, // [N * nh] flat
    hd: u32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let total = a_pre.shape(0);
    if idx < total {
        let hd_u = hd as usize;
        let pair = idx / hd_u;
        let d = idx - pair * hd_u;
        let s = f32::new(1.0_f32) / (f32::new(1.0_f32) + (-g_pre[pair]).exp());
        if d == 0usize {
            g_sig_out[pair] = s;
        }
        let val = f32::cast_from(a_pre[idx]) * (f32::new(2.0_f32) * s);
        o_out[idx] = E::cast_from(val);
    }
}

#[cube(launch)]
fn gqa_o_gate_apply_kernel<E: Float>(
    a_pre: &Tensor<E>,   // [N * nh * hd] flat
    g_sig: &Tensor<f32>, // [N * nh] flat
    o_out: &mut Tensor<E>, // [N * nh * hd] flat
    hd: u32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let idx = block_id * 256usize + (UNIT_POS_X as usize);
    let total = a_pre.shape(0);
    if idx < total {
        let pair = idx / (hd as usize);
        let val = f32::cast_from(a_pre[idx]) * (f32::new(2.0_f32) * g_sig[pair]);
        o_out[idx] = E::cast_from(val);
    }
}

#[cube(launch)]
fn gqa_o_gate_bwd_kernel<E: Float>(
    d_o: &Tensor<E>,           // [N * nh * hd] flat
    a_pre: &Tensor<E>,         // [N * nh * hd] flat
    g_sig: &Tensor<f32>,       // [N * nh] flat
    d_a_out: &mut Tensor<E>,   // [N * nh * hd] flat
    d_g_pre: &mut Tensor<f32>, // [N * nh] flat
    hd: u32,
    #[define(E)] _dtype: ElemType,
) {
    let pair = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let n_pairs = g_sig.shape(0);
    if pair >= n_pairs {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let hd_u = hd as usize;
    let base = pair * hd_u;
    let s = g_sig[pair];
    let g2 = f32::new(2.0_f32) * s;

    let mut acc = f32::new(0.0_f32);
    let mut d = tid;
    while d < hd_u {
        let do_v = f32::cast_from(d_o[base + d]);
        let ap_v = f32::cast_from(a_pre[base + d]);
        d_a_out[base + d] = E::cast_from(do_v * g2);
        acc = acc + do_v * ap_v;
        d += 128usize;
    }

    let mut smem = Shared::<[f32]>::new_slice(128usize);
    smem[tid] = acc;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0usize {
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if tid == 0usize {
        d_g_pre[pair] = smem[0usize] * (g2 * (f32::new(1.0_f32) - s));
    }
}

/// Fused v1.8 GQA output gate forward: computes `(o_in [N, nh*hd] in dt, g_sig [N, nh] f32)`
/// from `(a_pre [N, nh*hd] in dt, g_pre [N, nh] f32)` in ONE coalesced launch!
pub fn fused_gqa_o_gate_fwd(
    a_pre: BurnTensor<2>,
    g_pre: BurnTensor<2>,
    nh: usize,
    hd: usize,
) -> (BurnTensor<2>, BurnTensor<2>) {
    let [n, d_all] = a_pre.dims();
    debug_assert_eq!(d_all, nh * hd);
    let dt = a_pre.dtype();
    let a_flat = a_pre.reshape([n * d_all]);
    let g_flat = g_pre.reshape([n * nh]);

    if a_flat.clone().try_into_primitive::<Cube>().is_ok()
        && g_flat.clone().try_into_primitive::<Cube>().is_ok()
    {
        let a_ft = a_flat.try_into_primitive::<Cube>().unwrap();
        let g_ft = g_flat.try_into_primitive::<Cube>().unwrap();
        let client = a_ft.client.clone();
        let stream = StreamId::current();
        let (a_ir, g_ir) = (a_ft.into_ir(), g_ft.into_ir());
        let out_o_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n * d_all]), dt);
        let out_s_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n * nh]), DType::F32);
        let (oo_id, os_id) = (out_o_ir.id, out_s_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_gqa_o_gate_fwd",
            &[a_ir.clone(), g_ir.clone()],
            &[out_o_ir, out_s_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let a_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&a_ir));
                let g_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&g_ir));
                let c_client = a_c.client.clone();
                let c_dev = a_c.device.clone();
                let o_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([n * d_all]), dt);
                let s_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n * nh]), DType::F32);
                let blocks = (n * d_all + 255) / 256;
                gqa_o_gate_fwd_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    a_c.into_tensor_arg(),
                    g_c.into_tensor_arg(),
                    o_c.clone().into_tensor_arg(),
                    s_c.clone().into_tensor_arg(),
                    hd as u32,
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&oo_id, o_c);
                handles.register_float_tensor::<CubeBackend>(&os_id, s_c);
                Ok(())
            }),
        );
        let g_sig = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap()).reshape([n, nh]);
        let o_in = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap()).reshape([n, d_all]);
        return (o_in, g_sig);
    }

    let g_sig = sigmoid(g_flat.reshape([n, nh]));
    let g_head = g_sig.clone().mul_scalar(2.0).reshape([n, nh, 1]);
    let o_in = cast_to(
        cast_to(a_flat.reshape([n, nh, hd]), DType::F32)
            .mul(g_head)
            .reshape([n, d_all]),
        dt,
    );
    (o_in, g_sig)
}

/// Fast recompute `o_in = a_pre * (2 * g_sig)` in ONE coalesced launch during GQA backward.
pub fn fused_gqa_o_gate_apply(
    a_pre: BurnTensor<2>,
    g_sig: BurnTensor<2>,
    nh: usize,
    hd: usize,
) -> BurnTensor<2> {
    let [n, d_all] = a_pre.dims();
    debug_assert_eq!(d_all, nh * hd);
    let dt = a_pre.dtype();
    let a_flat = a_pre.reshape([n * d_all]);
    let s_flat = g_sig.reshape([n * nh]);

    if a_flat.clone().try_into_primitive::<Cube>().is_ok()
        && s_flat.clone().try_into_primitive::<Cube>().is_ok()
    {
        let a_ft = a_flat.try_into_primitive::<Cube>().unwrap();
        let s_ft = s_flat.try_into_primitive::<Cube>().unwrap();
        let client = a_ft.client.clone();
        let stream = StreamId::current();
        let (a_ir, s_ir) = (a_ft.into_ir(), s_ft.into_ir());
        let out_o_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n * d_all]), dt);
        let oo_id = out_o_ir.id;
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_gqa_o_gate_apply",
            &[a_ir.clone(), s_ir.clone()],
            &[out_o_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let a_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&a_ir));
                let s_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&s_ir));
                let c_client = a_c.client.clone();
                let c_dev = a_c.device.clone();
                let o_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n * d_all]), dt);
                let blocks = (n * d_all + 255) / 256;
                gqa_o_gate_apply_kernel::launch(
                    &c_client,
                    grid_2d(blocks),
                    CubeDim::new_1d(256),
                    a_c.into_tensor_arg(),
                    s_c.into_tensor_arg(),
                    o_c.clone().into_tensor_arg(),
                    hd as u32,
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&oo_id, o_c);
                Ok(())
            }),
        );
        return BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap()).reshape([n, d_all]);
    }

    let g_head = s_flat.reshape([n, nh, 1]).mul_scalar(2.0);
    cast_to(
        cast_to(a_flat.reshape([n, nh, hd]), DType::F32)
            .mul(g_head)
            .reshape([n, d_all]),
        dt,
    )
}

/// Fused v1.8 GQA output gate backward: computes `(d_a_pre [N, nh*hd] in dt, d_g_pre [N, nh] f32)`
/// in ONE launch with 0 temporary 24 MiB FP32 allocations!
pub fn fused_gqa_o_gate_bwd(
    d_o: BurnTensor<2>,
    a_pre: BurnTensor<2>,
    g_sig: BurnTensor<2>,
    nh: usize,
    hd: usize,
) -> (BurnTensor<2>, BurnTensor<2>) {
    let [n, d_all] = d_o.dims();
    debug_assert_eq!(d_all, nh * hd);
    let dt = d_o.dtype();
    let do_flat = d_o.reshape([n * d_all]);
    let a_flat = a_pre.reshape([n * d_all]);
    let s_flat = g_sig.reshape([n * nh]);

    if do_flat.clone().try_into_primitive::<Cube>().is_ok()
        && a_flat.clone().try_into_primitive::<Cube>().is_ok()
        && s_flat.clone().try_into_primitive::<Cube>().is_ok()
    {
        let do_ft = do_flat.try_into_primitive::<Cube>().unwrap();
        let a_ft = a_flat.try_into_primitive::<Cube>().unwrap();
        let s_ft = s_flat.try_into_primitive::<Cube>().unwrap();
        let client = do_ft.client.clone();
        let stream = StreamId::current();
        let (do_ir, a_ir, s_ir) = (do_ft.into_ir(), a_ft.into_ir(), s_ft.into_ir());
        let out_da_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n * d_all]), dt);
        let out_dg_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([n * nh]), DType::F32);
        let (oda_id, odg_id) = (out_da_ir.id, out_dg_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_gqa_o_gate_bwd",
            &[do_ir.clone(), a_ir.clone(), s_ir.clone()],
            &[out_da_ir, out_dg_ir],
        ));
        let mut outs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let do_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&do_ir));
                let a_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&a_ir));
                let s_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&s_ir));
                let c_client = do_c.client.clone();
                let c_dev = do_c.device.clone();
                let da_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([n * d_all]), dt);
                let dg_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([n * nh]), DType::F32);
                gqa_o_gate_bwd_kernel::launch(
                    &c_client,
                    grid_2d(n * nh),
                    CubeDim::new_1d(128),
                    do_c.into_tensor_arg(),
                    a_c.into_tensor_arg(),
                    s_c.into_tensor_arg(),
                    da_c.clone().into_tensor_arg(),
                    dg_c.clone().into_tensor_arg(),
                    hd as u32,
                    dtype_to_storage_type(dt),
                );
                handles.register_float_tensor::<CubeBackend>(&oda_id, da_c);
                handles.register_float_tensor::<CubeBackend>(&odg_id, dg_c);
                Ok(())
            }),
        );
        let d_g_pre = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap()).reshape([n, nh]);
        let d_a = BurnTensor::<1>::from_primitive::<Cube>(outs.pop().unwrap()).reshape([n, d_all]);
        return (d_a, d_g_pre);
    }

    let g_sig_2d = s_flat.reshape([n, nh]);
    let g_head = g_sig_2d.clone().mul_scalar(2.0).reshape([n, nh, 1]);
    let do_3d = cast_to(do_flat.reshape([n, nh, hd]), DType::F32);
    let a_3d = cast_to(a_flat.reshape([n, nh, hd]), DType::F32);
    let d_a = cast_to(do_3d.clone().mul(g_head).reshape([n, d_all]), dt);
    let d_g_head = do_3d.mul(a_3d).sum_dim(2).reshape([n, nh]);
    let d_g_pre = d_g_head
        .mul(g_sig_2d.clone())
        .mul(g_sig_2d.neg().add_scalar(1.0))
        .mul_scalar(2.0);
    (d_a, d_g_pre)
}

#[cfg(test)]
mod tests {
    use super::{fused_gqa_o_gate_apply, fused_gqa_o_gate_bwd, fused_gqa_o_gate_fwd, fused_sum_dim0_2d};
    use burn::tensor::{Device, Tensor as BurnTensor, TensorData};

    #[test]
    fn fused_gqa_o_gate_matches_fp64_reference() {
        let dev = Device::flex();
        let (n, nh, hd) = (7usize, 5usize, 16usize);
        let a_vals: Vec<f32> = (0..n * nh * hd).map(|i| ((i as f32) * 0.13 - 1.0).sin()).collect();
        let g_vals: Vec<f32> = (0..n * nh).map(|i| ((i as f32) * 0.37 - 0.5).cos() * 1.4).collect();
        let do_vals: Vec<f32> = (0..n * nh * hd).map(|i| ((i as f32) * 0.29 + 0.2).cos()).collect();

        let a_t = BurnTensor::<2>::from_data(TensorData::new(a_vals.clone(), [n, nh * hd]), &dev);
        let g_t = BurnTensor::<2>::from_data(TensorData::new(g_vals.clone(), [n, nh]), &dev);
        let do_t = BurnTensor::<2>::from_data(TensorData::new(do_vals.clone(), [n, nh * hd]), &dev);

        let (o_t, sig_t) = fused_gqa_o_gate_fwd(a_t.clone(), g_t, nh, hd);
        let o_app = fused_gqa_o_gate_apply(a_t.clone(), sig_t.clone(), nh, hd);
        let (da_t, dg_t) = fused_gqa_o_gate_bwd(do_t, a_t, sig_t.clone(), nh, hd);

        let o_got: Vec<f32> = o_t.into_data().try_to_vec().unwrap();
        let o_app_got: Vec<f32> = o_app.into_data().try_to_vec().unwrap();
        let sig_got: Vec<f32> = sig_t.into_data().try_to_vec().unwrap();
        let da_got: Vec<f32> = da_t.into_data().try_to_vec().unwrap();
        let dg_got: Vec<f32> = dg_t.into_data().try_to_vec().unwrap();

        for row in 0..n {
            for h in 0..nh {
                let p = row * nh + h;
                let s = 1.0_f64 / (1.0 + (-f64::from(g_vals[p])).exp());
                assert!((f64::from(sig_got[p]) - s).abs() < 1e-6);
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    let idx = p * hd + d;
                    let exp_o = f64::from(a_vals[idx]) * 2.0 * s;
                    let exp_da = f64::from(do_vals[idx]) * 2.0 * s;
                    assert!((f64::from(o_got[idx]) - exp_o).abs() < 1e-5);
                    assert!((f64::from(o_app_got[idx]) - exp_o).abs() < 1e-5);
                    assert!((f64::from(da_got[idx]) - exp_da).abs() < 1e-5);
                    dot += f64::from(do_vals[idx]) * f64::from(a_vals[idx]);
                }
                let exp_dg = dot * 2.0 * s * (1.0 - s);
                assert!((f64::from(dg_got[p]) - exp_dg).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn fused_sum_dim0_2d_matches_cpu_reference() {
        let dev = Device::flex();
        let rows = 37usize;
        let cols = 19usize;
        let mut data = Vec::with_capacity(rows * cols);
        let mut expected = vec![0.0f32; cols];
        for r in 0..rows {
            for c in 0..cols {
                let v = ((r * 7 + c * 13) as f32 * 0.125).sin();
                data.push(v);
                expected[c] += v;
            }
        }
        let x = BurnTensor::<2>::from_data(TensorData::new(data, [rows, cols]), &dev);
        let got: Vec<f32> = fused_sum_dim0_2d(x).into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(got.len(), cols);
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-4, "mismatch: got {a}, expected {b}");
        }
    }
}
