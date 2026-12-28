//! Kernel #1: Fused CubeCL Online-Softmax Cross-Entropy + Z-Loss (Forward + Backward).
//!
//! Compiles from ONE Rust `#[cube]` source across CUDA, ROCm/HIP, Vulkan/SPIR-V, and Metal.
//! Replaces Burn autodiff over `[N, 65536]` FP32 `log_softmax` + `gather` + `z_loss`,
//! cutting head memory ~3x and eliminating ~25 unfused backward kernels per chunk.

use crate::kernels::native_blas::{fast_linear_bwd_2d, fast_linear_bwd_2d_accum, fast_matmul_2d};
use burn::tensor::{DType, IndexingUpdateOp, Int, Shape, Tensor as BurnTensor, activation::log_softmax};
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

const BLOCK_SIZE: u32 = 512;

/// One cube (512 threads) per token row `r in 0..N` with 128-bit vectorized `Vector<E, N>` IO:
/// - Pass 1: online max + sum_exp in FP32 across vocab `0..V` + shared-memory tree reduction.
/// - Writes exact `out_nll[r]` and `out_obj[r] = nll + z_weight * lse^2`.
/// - Pass 2: writes exact scaled `d_logits[r, v] = grad_scale * (p_v * (1 + 2*z_w*lse) - 1_{v==tgt})`
///   directly in `E` (`f16` / `bf16` / `f32`) with zero intermediate FP32 `[N, V]` allocations.
#[cube(launch)]
fn fused_ce_zloss_kernel<E: Float, I: Numeric, N: Size>(
    logits: &Tensor<Vector<E, N>>,       // [N_rows, V] contiguous (V % N == 0)
    targets: &Tensor<I>,                 // [N_rows] contiguous
    d_logits: &mut Tensor<Vector<E, N>>, // [N_rows, V] contiguous
    out_obj: &mut Tensor<f32>,           // [N_rows]
    out_nll: &mut Tensor<f32>,           // [N_rows]
    z_weight: f32,
    grad_scale: f32,
    #[comptime] block_size: u32,
    #[define(E, I)] _dtypes: [ElemType; 2],
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let bs_rt = CUBE_DIM_X as usize;
    let bs_ct = block_size as usize;
    let vec_size = logits.vector_size();
    let v_vecs = logits.shape(1) / vec_size;
    let l_base = (row * logits.stride(0)) / vec_size;
    let dl_base = (row * d_logits.stride(0)) / vec_size;

    let mut s_max = Shared::<[f32]>::new_slice(bs_ct);
    let mut s_sum = Shared::<[f32]>::new_slice(bs_ct);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut local_max = f32::new(-1.0e30_f32);
    let mut local_sum = zero;

    let step2 = bs_rt * 2usize;
    let mut c = tid;
    while c + bs_rt < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + c]);
        let v1 = Vector::<f32, N>::cast_from(logits[l_base + c + bs_rt]);
        let mut mv = f32::new(-1.0e30_f32);
        #[unroll]
        for k in 0..N::value() {
            let x0 = v0.extract(k);
            let x1 = v1.extract(k);
            let m = if x0 > x1 { x0 } else { x1 };
            if m > mv {
                mv = m;
            }
        }
        if mv > local_max {
            if local_sum > zero {
                local_sum = local_sum * (local_max - mv).exp();
            }
            local_max = mv;
        }
        let lm_v = Vector::<f32, N>::new(local_max);
        local_sum = local_sum + (v0 - lm_v).exp().vector_sum() + (v1 - lm_v).exp().vector_sum();
        c += step2;
    }
    while c < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + c]);
        let mut mv = f32::new(-1.0e30_f32);
        #[unroll]
        for k in 0..N::value() {
            let x0 = v0.extract(k);
            if x0 > mv {
                mv = x0;
            }
        }
        if mv > local_max {
            if local_sum > zero {
                local_sum = local_sum * (local_max - mv).exp();
            }
            local_max = mv;
        }
        let lm_v = Vector::<f32, N>::new(local_max);
        local_sum = local_sum + (v0 - lm_v).exp().vector_sum();
        c += bs_rt;
    }

    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    sync_cube();

    // Parallel online-softmax tree reduction in shared memory
    let mut stride = bs_rt / 2;
    while stride > 0 {
        if tid < stride {
            let m_a = s_max[tid];
            let s_a = s_sum[tid];
            let m_b = s_max[tid + stride];
            let s_b = s_sum[tid + stride];
            if s_b > zero {
                if s_a == zero {
                    s_max[tid] = m_b;
                    s_sum[tid] = s_b;
                } else if m_a >= m_b {
                    s_sum[tid] = s_a + s_b * (m_b - m_a).exp();
                } else {
                    s_max[tid] = m_b;
                    s_sum[tid] = s_b + s_a * (m_a - m_b).exp();
                }
            }
        }
        sync_cube();
        stride /= 2;
    }

    let m_row = s_max[0];
    let sum_row = s_sum[0];
    let lse = m_row + sum_row.ln();
    let tgt = u32::cast_from(targets[row]) as usize;
    let tgt_vec = tgt / vec_size;
    let tgt_lane = tgt % vec_size;

    let mut x_tgt = zero;
    if tid == 0 {
        let tv = Vector::<f32, N>::cast_from(logits[l_base + tgt_vec]);
        #[unroll]
        for k in 0..N::value() {
            if k == tgt_lane {
                x_tgt = tv.extract(k);
            }
        }
        let nll = lse - x_tgt;
        out_nll[row] = nll;
        out_obj[row] = nll + z_weight * lse * lse;
    }

    let z_factor = one + f32::new(2.0_f32) * z_weight * lse;
    let coeff = z_factor * grad_scale;
    let lse_v = Vector::<f32, N>::new(lse);
    let coeff_v = Vector::<f32, N>::new(coeff);
    let mut col = tid;
    while col + bs_rt < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + col]);
        let v1 = Vector::<f32, N>::cast_from(logits[l_base + col + bs_rt]);
        d_logits[dl_base + col] = Vector::<E, N>::cast_from((v0 - lse_v).exp() * coeff_v);
        d_logits[dl_base + col + bs_rt] = Vector::<E, N>::cast_from((v1 - lse_v).exp() * coeff_v);
        col += step2;
    }
    while col < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + col]);
        d_logits[dl_base + col] = Vector::<E, N>::cast_from((v0 - lse_v).exp() * coeff_v);
        col += bs_rt;
    }
    sync_cube();
    if tid == 0 {
        let mut tv = d_logits[dl_base + tgt_vec];
        let g_tgt = E::cast_from((x_tgt - lse).exp() * coeff - grad_scale);
        #[unroll]
        for k in 0..N::value() {
            if k == tgt_lane {
                tv.insert(k, g_tgt);
            }
        }
        d_logits[dl_base + tgt_vec] = tv;
    }
}

/// True zero-allocation 128-bit vectorized in-place CE+ZLoss kernel: overwrites `logits` directly with `d_logits`!
/// Eliminates the 268 MiB `d_logits` temporary allocation and cuts CE memory instructions 4x-8x!
#[cube(launch)]
fn fused_ce_zloss_inplace_kernel<E: Float, I: Numeric, N: Size>(
    logits: &mut Tensor<Vector<E, N>>, // [N_rows, V] contiguous (read -> overwritten in-place with d_logits)
    targets: &Tensor<I>,               // [N_rows] contiguous
    out_obj: &mut Tensor<f32>,         // [N_rows]
    out_nll: &mut Tensor<f32>,         // [N_rows]
    z_weight: f32,
    grad_scale: f32,
    #[comptime] block_size: u32,
    #[define(E, I)] _dtypes: [ElemType; 2],
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let bs_rt = CUBE_DIM_X as usize;
    let bs_ct = block_size as usize;
    let vec_size = logits.vector_size();
    let v_vecs = logits.shape(1) / vec_size;
    let l_base = (row * logits.stride(0)) / vec_size;

    let mut s_max = Shared::<[f32]>::new_slice(bs_ct);
    let mut s_sum = Shared::<[f32]>::new_slice(bs_ct);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut local_max = f32::new(-1.0e30_f32);
    let mut local_sum = zero;

    let step2 = bs_rt * 2usize;
    let mut c = tid;
    while c + bs_rt < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + c]);
        let v1 = Vector::<f32, N>::cast_from(logits[l_base + c + bs_rt]);
        let mut mv = f32::new(-1.0e30_f32);
        #[unroll]
        for k in 0..N::value() {
            let x0 = v0.extract(k);
            let x1 = v1.extract(k);
            let m = if x0 > x1 { x0 } else { x1 };
            if m > mv {
                mv = m;
            }
        }
        if mv > local_max {
            if local_sum > zero {
                local_sum = local_sum * (local_max - mv).exp();
            }
            local_max = mv;
        }
        let lm_v = Vector::<f32, N>::new(local_max);
        local_sum = local_sum + (v0 - lm_v).exp().vector_sum() + (v1 - lm_v).exp().vector_sum();
        c += step2;
    }
    while c < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + c]);
        let mut mv = f32::new(-1.0e30_f32);
        #[unroll]
        for k in 0..N::value() {
            let x0 = v0.extract(k);
            if x0 > mv {
                mv = x0;
            }
        }
        if mv > local_max {
            if local_sum > zero {
                local_sum = local_sum * (local_max - mv).exp();
            }
            local_max = mv;
        }
        let lm_v = Vector::<f32, N>::new(local_max);
        local_sum = local_sum + (v0 - lm_v).exp().vector_sum();
        c += bs_rt;
    }

    s_max[tid] = local_max;
    s_sum[tid] = local_sum;
    sync_cube();

    let mut stride = bs_rt / 2;
    while stride > 0 {
        if tid < stride {
            let m_a = s_max[tid];
            let s_a = s_sum[tid];
            let m_b = s_max[tid + stride];
            let s_b = s_sum[tid + stride];
            if s_b > zero {
                if s_a == zero {
                    s_max[tid] = m_b;
                    s_sum[tid] = s_b;
                } else if m_a >= m_b {
                    s_sum[tid] = s_a + s_b * (m_b - m_a).exp();
                } else {
                    s_max[tid] = m_b;
                    s_sum[tid] = s_b + s_a * (m_a - m_b).exp();
                }
            }
        }
        sync_cube();
        stride /= 2;
    }

    let m_row = s_max[0];
    let sum_row = s_sum[0];
    let lse = m_row + sum_row.ln();
    let tgt = u32::cast_from(targets[row]) as usize;
    let tgt_vec = tgt / vec_size;
    let tgt_lane = tgt % vec_size;

    let mut x_tgt_saved = zero;
    if tid == 0 {
        let tv = Vector::<f32, N>::cast_from(logits[l_base + tgt_vec]);
        #[unroll]
        for k in 0..N::value() {
            if k == tgt_lane {
                x_tgt_saved = tv.extract(k);
            }
        }
        let nll = lse - x_tgt_saved;
        out_nll[row] = nll;
        out_obj[row] = nll + z_weight * lse * lse;
    }
    sync_cube();

    let z_factor = one + f32::new(2.0_f32) * z_weight * lse;
    let coeff = z_factor * grad_scale;
    let lse_v = Vector::<f32, N>::new(lse);
    let coeff_v = Vector::<f32, N>::new(coeff);
    let mut col = tid;
    while col + bs_rt < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + col]);
        let v1 = Vector::<f32, N>::cast_from(logits[l_base + col + bs_rt]);
        logits[l_base + col] = Vector::<E, N>::cast_from((v0 - lse_v).exp() * coeff_v);
        logits[l_base + col + bs_rt] = Vector::<E, N>::cast_from((v1 - lse_v).exp() * coeff_v);
        col += step2;
    }
    while col < v_vecs {
        let v0 = Vector::<f32, N>::cast_from(logits[l_base + col]);
        logits[l_base + col] = Vector::<E, N>::cast_from((v0 - lse_v).exp() * coeff_v);
        col += bs_rt;
    }
    sync_cube();
    if tid == 0 {
        let mut tv = logits[l_base + tgt_vec];
        let g_tgt = E::cast_from((x_tgt_saved - lse).exp() * coeff - grad_scale);
        #[unroll]
        for k in 0..N::value() {
            if k == tgt_lane {
                tv.insert(k, g_tgt);
            }
        }
        logits[l_base + tgt_vec] = tv;
    }
}

/// Runs the fused CubeCL CE+ZLoss kernel on GPU (CUDA/ROCm/Vulkan/Metal) or exact fallback on CPU.
///
/// Inputs (inner / non-autodiff tensors):
/// - `logits`: `[N, V]` in `compute_dtype`
/// - `targets`: `[N]` int indices
///
/// Returns `(d_logits_scaled [N, V] in compute_dtype, obj_sum [1] f32, nll_sum [1] f32)`.
fn fused_ce_logits_and_grad(
    logits: BurnTensor<2>,
    targets: BurnTensor<1, Int>,
    z_weight: f32,
    grad_scale: f32,
) -> (BurnTensor<2>, BurnTensor<1>, BurnTensor<1>) {
    let [n, v] = logits.dims();
    let logits_dtype = logits.dtype();

    // Fast path: dispatch directly into CubeCL via Burn Fusion CustomOpIr (zero host sync!)
    let is_cube = logits.clone().try_into_primitive::<Cube>().is_ok()
        && targets.clone().try_into_primitive::<Cube>().is_ok();
    if is_cube {
        let logits_ft = logits.try_into_primitive::<Cube>().unwrap();
        let targets_ft = targets.try_into_primitive::<Cube>().unwrap();
        let client = logits_ft.client.clone();
        let stream = StreamId::current();

        let logits_ir = logits_ft.into_ir();
        let targets_ir = targets_ft.into_ir();

        let d_logits_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([n, v]),
            logits_dtype,
        );
        let obj_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([n]),
            DType::F32,
        );
        let nll_ir = TensorIr::uninit(
            client.create_empty_handle(),
            Shape::new([n]),
            DType::F32,
        );

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_fused_ce_zloss",
            &[logits_ir.clone(), targets_ir.clone()],
            &[d_logits_ir.clone(), obj_ir.clone(), nll_ir.clone()],
        ));

        let l_ir = logits_ir;
        let t_ir = targets_ir;
        let dl_id = d_logits_ir.id;
        let o_id = obj_ir.id;
        let n_id = nll_ir.id;

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let l_cube = into_contiguous(handles.get_float_tensor::<CubeBackend>(&l_ir));
                let t_cube = into_contiguous(handles.get_int_tensor::<CubeBackend>(&t_ir));

                let c_client = l_cube.client.clone();
                let c_dev = l_cube.device.clone();
                let e_dtype = l_cube.dtype;
                let i_dtype = t_cube.dtype;

                let obj_cube = empty_device_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([n]),
                    DType::F32,
                );
                let nll_cube = empty_device_dtype(
                    c_client.clone(),
                    c_dev.clone(),
                    Shape::new([n]),
                    DType::F32,
                );

                let cube_count = CubeCount::Static(n as u32, 1, 1);
                let cube_dim = CubeDim::new_1d(BLOCK_SIZE);
                let l_s0 = l_cube.meta.strides()[0];
                let vec_size = c_client
                    .io_optimized_vector_sizes(e_dtype.size())
                    .filter(|&vs| v % vs == 0 && l_s0 % vs == 0)
                    .max()
                    .unwrap_or(1);

                if l_cube.can_mut() && l_cube.is_contiguous() {
                    fused_ce_zloss_inplace_kernel::launch(
                        &c_client,
                        cube_count,
                        cube_dim,
                        vec_size,
                        l_cube.clone().into_tensor_arg(),
                        t_cube.into_tensor_arg(),
                        obj_cube.clone().into_tensor_arg(),
                        nll_cube.clone().into_tensor_arg(),
                        z_weight,
                        grad_scale,
                        BLOCK_SIZE,
                        [
                            dtype_to_storage_type(e_dtype),
                            dtype_to_storage_type(i_dtype),
                        ],
                    );
                    handles.register_float_tensor::<CubeBackend>(&dl_id, l_cube);
                } else {
                    let d_logits_cube = empty_device_dtype(
                        c_client.clone(),
                        c_dev,
                        Shape::new([n, v]),
                        e_dtype,
                    );
                    let dl_s0 = d_logits_cube.meta.strides()[0];
                    let vec_size_oo = c_client
                        .io_optimized_vector_sizes(e_dtype.size())
                        .filter(|&vs| v % vs == 0 && l_s0 % vs == 0 && dl_s0 % vs == 0)
                        .max()
                        .unwrap_or(1);
                    fused_ce_zloss_kernel::launch(
                        &c_client,
                        cube_count,
                        cube_dim,
                        vec_size_oo,
                        l_cube.into_tensor_arg(),
                        t_cube.into_tensor_arg(),
                        d_logits_cube.clone().into_tensor_arg(),
                        obj_cube.clone().into_tensor_arg(),
                        nll_cube.clone().into_tensor_arg(),
                        z_weight,
                        grad_scale,
                        BLOCK_SIZE,
                        [
                            dtype_to_storage_type(e_dtype),
                            dtype_to_storage_type(i_dtype),
                        ],
                    );
                    handles.register_float_tensor::<CubeBackend>(&dl_id, d_logits_cube);
                }

                handles.register_float_tensor::<CubeBackend>(&o_id, obj_cube);
                handles.register_float_tensor::<CubeBackend>(&n_id, nll_cube);
                Ok(())
            }),
        );

        let nll_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let obj_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
        let d_logits_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        return (d_logits_t, obj_t.sum(), nll_t.sum());
    }

    // Exact CPU (Burn Flex) fallback: computes identical analytic gradient & losses in FP32.
    let logits32 = if logits_dtype == DType::F32 {
        logits
    } else {
        logits.cast(DType::F32)
    };
    let logp = log_softmax(logits32.clone(), 1);
    let lse = logits32.narrow(1, 0, 1).sub(logp.clone().narrow(1, 0, 1)); // [N, 1]
    let tgt_col = targets.reshape([n, 1]);
    let nll = logp.clone().gather(1, tgt_col.clone()).neg(); // [N, 1]
    let obj = nll.clone().add(lse.clone().mul(lse.clone()).mul_scalar(z_weight));

    let probs = logp.exp();
    let z_factor = lse.mul_scalar(2.0 * z_weight).add_scalar(1.0); // [N, 1]
    let device = probs.device();
    let ones = BurnTensor::<2>::ones([n, 1], &device);
    let one_hot =
        BurnTensor::<2>::zeros([n, v], &device).scatter(1, tgt_col, ones, IndexingUpdateOp::Add);
    let d_logits32 = probs.mul(z_factor).sub(one_hot).mul_scalar(grad_scale);
    let d_logits = if logits_dtype == DType::F32 {
        d_logits32
    } else {
        d_logits32.cast(logits_dtype)
    };
    (d_logits, obj.sum(), nll.sum())
}

/// Complete Fused Chunked Cross-Entropy + Z-Loss Forward + Backward (ZERO Burn autodiff!):
///
/// 1. `logits = h_c @ wte_c^T` (1 Tensor-Core GEMM)
/// 2. `fused_ce_zloss_kernel` (1 CubeCL kernel -> `d_logits_scaled`, `obj_sum`, `nll_sum`)
/// 3. `d_h_scaled = d_logits_scaled @ wte_c` (1 Tensor-Core GEMM)
/// 4. `d_wte_scaled = d_logits_scaled^T @ h_c` (1 Tensor-Core GEMM)
///
/// Caller multiplies `d_h_scaled` and `d_wte_scaled` by `loss_factor / (total_tokens * kernel_scale)`
/// (accumulating `d_wte_scaled` in FP32 across chunks before scaling ONCE!).
pub fn fused_chunk_ce_fwd_bwd(
    h_2d: BurnTensor<2>,       // [N, D]
    wte_2d: BurnTensor<2>,     // [V, D]
    targets: BurnTensor<1, Int>, // [N]
    z_weight: f32,
    compute_dtype: DType,
    kernel_scale: f32,
) -> (BurnTensor<1>, BurnTensor<1>, BurnTensor<2>, BurnTensor<2>) {
    let h_c = if h_2d.dtype() == compute_dtype {
        h_2d
    } else {
        h_2d.cast(compute_dtype)
    };
    let w_c = if wte_2d.dtype() == compute_dtype {
        wte_2d
    } else {
        wte_2d.cast(compute_dtype)
    };

    let logits = fast_matmul_2d(h_c.clone(), w_c.clone().transpose());
    let (d_logits_scaled, obj_sum, nll_sum) =
        fused_ce_logits_and_grad(logits, targets, z_weight, kernel_scale);

    let (d_h_scaled, d_wte_scaled) = fast_linear_bwd_2d(d_logits_scaled, h_c, w_c);

    (obj_sum, nll_sum, d_h_scaled, d_wte_scaled)
}

/// Fused Chunked Cross-Entropy + Z-Loss Forward + Backward with DIRECT BLAS FP32 `WTE` gradient
/// accumulation (`wte_grad += dw_alpha * (d_logits^T @ h_c)` via `cType = R_32F`, `beta = 0.0 / 1.0`).
/// Eliminates 4x 201 MiB transient BF16 `d_wte` buffers (~804 MiB VRAM) and `flush_wte_direct`!
/// Returns `(obj_sum, nll_sum, d_h_scaled, direct_wte_grad, fallback_dw_2d)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn fused_chunk_ce_fwd_bwd_accum(
    h_2d: BurnTensor<2>,
    wte_2d: BurnTensor<2>,
    targets: BurnTensor<1, Int>,
    z_weight: f32,
    compute_dtype: DType,
    kernel_scale: f32,
    prev_wte_grad: Option<BurnTensor<1>>,
    prev_is_uninit: bool,
    dw_dtype: DType,
    dw_alpha: f32,
) -> (
    BurnTensor<1>,
    BurnTensor<1>,
    BurnTensor<2>,
    Option<BurnTensor<1>>,
    Option<BurnTensor<2>>,
) {
    let h_c = if h_2d.dtype() == compute_dtype {
        h_2d
    } else {
        h_2d.cast(compute_dtype)
    };
    let w_c = if wte_2d.dtype() == compute_dtype {
        wte_2d
    } else {
        wte_2d.cast(compute_dtype)
    };

    let logits = fast_matmul_2d(h_c.clone(), w_c.clone().transpose());
    let (d_logits_scaled, obj_sum, nll_sum) =
        fused_ce_logits_and_grad(logits, targets, z_weight, kernel_scale);

    match fast_linear_bwd_2d_accum(
        d_logits_scaled.clone(),
        h_c.clone(),
        w_c.clone(),
        prev_wte_grad,
        prev_is_uninit,
        dw_dtype,
        dw_alpha,
    ) {
        Ok((d_h_scaled, updated_wte_grad)) => (
            obj_sum,
            nll_sum,
            d_h_scaled,
            Some(updated_wte_grad),
            None,
        ),
        Err(orig_prev) => {
            let (d_h_scaled, d_wte_scaled) = fast_linear_bwd_2d(d_logits_scaled, h_c, w_c);
            (obj_sum, nll_sum, d_h_scaled, orig_prev, Some(d_wte_scaled))
        }
    }
}
