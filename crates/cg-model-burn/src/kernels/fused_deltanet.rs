//! Kernel #2: Fused CubeCL Chunkwise Gated DeltaNet (Forward + Backward).
//!
//! Compiles from ONE Rust `#[cube]` source across CUDA, ROCm/HIP, Vulkan/SPIR-V, and Metal.
//! All 4 kernels strictly use <= 8 storage buffers and <= 17 KB shared memory so they run on
//! every volunteer GPU (NVIDIA CUDA, Linux AMD ROCm, Windows AMD Vulkan, Intel Arc, Apple Metal).
//!
//! Architecture:
//! 1. `wy_prep_fwd_kernel`: 1-launch fused cumsum + decay + causal QK + forward-substitution
//!    inversion `(I + L)^{-1}` for all `[B*H*n_chunks, cs, cs]` chunks (replaces 10 fwd + 20 bwd
//!    dyadic GEMMs!).
//! 2. `dn_scan_fwd_kernel`: 1-launch fused inter-chunk state recurrence parallelized across
//!    `(bh, H / 8)` with `H_tile[128, 8]` resident in shared memory + registers.
//! 3. `dn_scan_bwd_kernel`: 1-launch fused reverse inter-chunk state recurrence parallelized
//!    identically across `(bh, H / 8)`.
//! 4. `wy_prep_bwd_kernel`: 1-launch fused decay/clamp derivative + reverse cumsum for
//!    `(d_kk_raw, d_qk_raw, d_lab, d_btb)`.

use crate::kernels::fused_block_ops::empty_packed_dtype;
use crate::kernels::native_blas::{
    fast_matmul_3d_dn_final_bwd, fast_matmul_3d_dn_out_bwd, fast_matmul_3d_dn_rec_bwd,
    fast_matmul_3d_dn_wy_bwd, fast_matmul_3d_pair_shared_a, fast_matmul_3d_pair_shared_b,
    fast_matmul_3d_sum2,
};
use burn::tensor::{DType, Shape, Tensor as BurnTensor};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_cubecl::{Cube, CubeBackend, kernel::into_contiguous};
use burn_fusion::{
    FusionBackend, FusionRuntime,
    custom::{HandleContainer, OperationFn},
    stream::StreamId,
};
use burn_ir::{CustomOpIr, OperationIr, TensorIr};
use cubecl::prelude::*;

type CubeHandleContainer =
    HandleContainer<<<CubeBackend as FusionBackend>::FusionRuntime as FusionRuntime>::FusionHandle>;

const MAX_CS: usize = 64;
const MAX_HD: usize = 128;
const BV: usize = 16;

/// Compact saved state from fused DeltaNet forward, consumed by `fused_chunkwise_wy_bwd`.
/// Zero Burn autodiff nodes!
pub struct DeltaNetSaved {
    pub orig_t: usize,
    pub cs: usize,
    pub bh: usize,
    pub n_chunks: usize,
    pub hd: usize,
    pub compute_dtype: DType,
    pub qb_c: BurnTensor<3>,       // [bnc, cs, H] in compute_dtype
    pub kb_c: BurnTensor<3>,       // [bnc, cs, H] in compute_dtype
    pub vb_c: BurnTensor<3>,       // [bnc, cs, H] in compute_dtype
    pub btb: BurnTensor<2>,        // [bnc, cs] f32
    pub meta: BurnTensor<3>,       // [bnc, 3, cs] f32 (0: cum, 1: a_exp, 2: decay_end)
    pub chunk_decay: BurnTensor<2>,// [bh, n_chunks] f32
    pub kk_raw: BurnTensor<3>,     // [bnc, cs, cs] in compute_dtype
    pub qk_raw: BurnTensor<3>,     // [bnc, cs, cs] in compute_dtype
    pub inv: BurnTensor<3>,        // [bnc, cs, cs] in compute_dtype
    pub qk_causal: BurnTensor<3>,  // [bnc, cs, cs] in compute_dtype
    pub kb_scaled: BurnTensor<3>,  // [bnc, cs, H] in compute_dtype
    pub vb_scaled: BurnTensor<3>,  // [bnc, cs, H] in compute_dtype
    pub q_scaled: BurnTensor<3>,   // [bnc, cs, H] in compute_dtype
    pub kde: BurnTensor<3>,        // [bnc, cs, H] in compute_dtype
    pub w_all: BurnTensor<3>,      // [bnc, cs, H] in compute_dtype
    pub h_hist: BurnTensor<3>,     // [bnc, H, H] in compute_dtype
    pub u_adj: BurnTensor<3>,      // [bnc, cs, H] in compute_dtype
}

#[cube]
fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    let mut v = x;
    if v < lo {
        v = lo;
    }
    if v > hi {
        v = hi;
    }
    v
}

/// Kernel 2A: Fused WY chunk prep (cumsum, decay, causal QK, unit-lower-triangular inversion).
/// Storage buffers: 4 in + 3 out = 7 (<= 8 for Metal/Vulkan/WGPU portability).
/// Shared memory: (64 + 64 + 64 + 4096) * 4 = 16.75 KB.
#[cube(launch)]
fn wy_prep_fwd_kernel<E: Float>(
    kk_raw: &Tensor<E>,         // [bnc, cs, cs]
    qk_raw: &Tensor<E>,         // [bnc, cs, cs]
    lab: &Tensor<f32>,          // [bnc, cs]
    btb: &Tensor<f32>,          // [bnc, cs]
    inv_out: &mut Tensor<E>,    // [bnc, cs, cs]
    qk_out: &mut Tensor<E>,     // [bnc, cs, cs]
    meta_out: &mut Tensor<f32>, // [bnc, 3, cs] -> 0: cum, 1: a_exp, 2: decay_end
    #[define(E)] _dtype: ElemType,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cs = kk_raw.shape(1);
    let kk_b = b * kk_raw.stride(0);
    let kk_s1 = kk_raw.stride(1);
    let qk_b = b * qk_raw.stride(0);
    let qk_s1 = qk_raw.stride(1);
    let inv_b = b * inv_out.stride(0);
    let inv_s1 = inv_out.stride(1);
    let qko_b = b * qk_out.stride(0);
    let qko_s1 = qk_out.stride(1);
    let lab_b = b * lab.stride(0);
    let btb_b = b * btb.stride(0);
    let meta_b = b * meta_out.stride(0);
    let meta_s1 = meta_out.stride(1);

    let mut s_cum = Shared::<[f32]>::new_slice(64usize);
    let mut s_btb = Shared::<[f32]>::new_slice(64usize);
    let mut s_lrow = Shared::<[f32]>::new_slice(64usize);
    let mut s_inv = Shared::<[f32]>::new_slice(4096usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let c_lo = f32::new(-20.0_f32);
    let c_hi = f32::new(20.0_f32);

    if tid < cs {
        s_cum[tid] = lab[lab_b + tid];
        s_btb[tid] = btb[btb_b + tid];
    }
    sync_cube();

    if tid == 0 {
        let mut acc = zero;
        for i in 0..cs {
            acc = acc + s_cum[i];
            s_cum[i] = acc;
        }
    }
    sync_cube();

    let g_end = s_cum[cs - 1];
    if tid < cs {
        let c_val = s_cum[tid];
        meta_out[meta_b + tid] = c_val;
        meta_out[meta_b + meta_s1 + tid] = c_val.exp();
        let de_diff = clamp_f32(g_end - c_val, c_lo, c_hi);
        meta_out[meta_b + 2usize * meta_s1 + tid] = de_diff.exp();
    }

    // Forward substitution for inv = (I + L)^{-1} + causal QK decay
    // Guard exp() strictly to lower triangle (row >= tid), 4x-unroll inner k-loop, and write
    // inv_out directly from registers (drops both initial identity fill and trailing 64-row copy!).
    for row in 0..cs {
        let c_row = s_cum[row];
        let b_row = s_btb[row];
        if tid < cs {
            if row >= tid {
                let diff = clamp_f32(c_row - s_cum[tid], c_lo, c_hi);
                let dec = diff.exp();
                let qk_val = f32::cast_from(qk_raw[qk_b + row * qk_s1 + tid]) * dec;
                qk_out[qko_b + row * qko_s1 + tid] = E::cast_from(qk_val);

                let l_val = if row > tid {
                    f32::cast_from(kk_raw[kk_b + row * kk_s1 + tid]) * dec * b_row
                } else {
                    zero
                };
                s_lrow[tid] = l_val;
            } else {
                qk_out[qko_b + row * qko_s1 + tid] = E::cast_from(zero);
                s_lrow[tid] = zero;
            }
        }
        sync_cube();

        if tid < cs {
            let inv_val = if tid < row {
                let mut acc = zero - s_lrow[tid];
                if row > 1usize {
                    let mut k = tid + 1usize;
                    while k + 3usize < row {
                        acc = acc
                            - s_lrow[k] * s_inv[k * cs + tid]
                            - s_lrow[k + 1usize] * s_inv[(k + 1usize) * cs + tid]
                            - s_lrow[k + 2usize] * s_inv[(k + 2usize) * cs + tid]
                            - s_lrow[k + 3usize] * s_inv[(k + 3usize) * cs + tid];
                        k += 4usize;
                    }
                    while k < row {
                        acc = acc - s_lrow[k] * s_inv[k * cs + tid];
                        k += 1usize;
                    }
                }
                s_inv[row * cs + tid] = acc;
                acc
            } else if tid == row {
                one
            } else {
                zero
            };
            inv_out[inv_b + row * inv_s1 + tid] = E::cast_from(inv_val);
        }
        sync_cube();
    }
}

/// Kernel 2B: Fused Inter-Chunk Forward Recurrence Scan (`BV = 16`, bank-conflict-free SMEM).
/// Parallelized over `(bh, ceil(H / 16))`, 128 threads/cube, 21 KB shared memory, 6 buffers.
/// Strides padded (`17` / `33`) for zero 32-way/16-way bank conflicts, plus bit-exact dead-chunk
/// skipping (`c == 0` skips `w @ H_0`, last chunk skips unused `H_{n_chunks}` update)!
#[cube(launch)]
fn dn_scan_fwd_kernel<E: Float>(
    w_all: &Tensor<E>,           // [bh, n_chunks, cs, H]
    u_all: &Tensor<E>,           // [bh, n_chunks, cs, H]
    kde: &Tensor<E>,             // [bh, n_chunks, cs, H]
    chunk_decay: &Tensor<f32>,   // [bh, n_chunks]
    h_hist: &mut Tensor<E>,      // [bh, n_chunks, H, H]
    u_adj_out: &mut Tensor<E>,   // [bh, n_chunks, cs, H]
    #[define(E)] _dtype: ElemType,
) {
    let bh_idx = CUBE_POS_X as usize;
    let j0 = (CUBE_POS_Y as usize) * 16usize;
    let tid = UNIT_POS_X as usize;

    let n_chunks = w_all.shape(1);
    let cs = w_all.shape(2);
    let hd = w_all.shape(3);

    let mut s_h = Shared::<[f32]>::new_slice(2176usize); // 128 * 17 (padded -> 0 bank conflicts)
    let mut s_uadj = Shared::<[f32]>::new_slice(1088usize); // 64 * 17
    let mut s_mat = Shared::<[f32]>::new_slice(2112usize); // 64 * 33

    let zero = f32::new(0.0_f32);

    // Zero initial state H_0 = 0
    if tid < hd {
        let base = tid * 17usize;
        #[unroll]
        for k in 0..16usize {
            s_h[base + k] = zero;
        }
    }
    sync_cube();

    let t_row = tid % 64usize;
    let g = tid / 64usize; // 0 or 1
    let c_off = g * 8usize;
    let r_tiles = (hd + 31usize) / 32usize;
    let total_mat = cs * 32usize;

    let w_b0 = bh_idx * w_all.stride(0);
    let w_s1 = w_all.stride(1);
    let w_s2 = w_all.stride(2);
    let u_b0 = bh_idx * u_all.stride(0);
    let u_s1 = u_all.stride(1);
    let u_s2 = u_all.stride(2);
    let kde_b0 = bh_idx * kde.stride(0);
    let kde_s1 = kde.stride(1);
    let kde_s2 = kde.stride(2);
    let cd_b0 = bh_idx * chunk_decay.stride(0);
    let hh_b0 = bh_idx * h_hist.stride(0);
    let hh_s1 = h_hist.stride(1);
    let hh_s2 = h_hist.stride(2);
    let ua_b0 = bh_idx * u_adj_out.stride(0);
    let ua_s1 = u_adj_out.stride(1);
    let ua_s2 = u_adj_out.stride(2);

    for c in 0..n_chunks {
        let w_base = w_b0 + c * w_s1;
        let u_base = u_b0 + c * u_s1;
        let kde_base = kde_b0 + c * kde_s1;
        let h_base = hh_b0 + c * hh_s1;
        let ua_base = ua_b0 + c * ua_s1;

        // 1. Store H_hist[bh, c, r, j0..j0+16]
        if tid < hd {
            let s_off = tid * 17usize;
            let g_off = h_base + tid * hh_s2 + j0;
            #[unroll]
            for k in 0..16usize {
                if j0 + k < hd {
                    h_hist[g_off + k] = E::cast_from(s_h[s_off + k]);
                }
            }
        }

        // 2. Compute u_adj = u - w @ H (8 columns per thread; skipped when c == 0 since H_0 == 0!)
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        let mut acc4 = zero;
        let mut acc5 = zero;
        let mut acc6 = zero;
        let mut acc7 = zero;
        if t_row < cs {
            let u_row = u_base + t_row * u_s2 + j0 + c_off;
            if j0 + c_off + 0 < hd { acc0 = f32::cast_from(u_all[u_row + 0]); }
            if j0 + c_off + 1 < hd { acc1 = f32::cast_from(u_all[u_row + 1]); }
            if j0 + c_off + 2 < hd { acc2 = f32::cast_from(u_all[u_row + 2]); }
            if j0 + c_off + 3 < hd { acc3 = f32::cast_from(u_all[u_row + 3]); }
            if j0 + c_off + 4 < hd { acc4 = f32::cast_from(u_all[u_row + 4]); }
            if j0 + c_off + 5 < hd { acc5 = f32::cast_from(u_all[u_row + 5]); }
            if j0 + c_off + 6 < hd { acc6 = f32::cast_from(u_all[u_row + 6]); }
            if j0 + c_off + 7 < hd { acc7 = f32::cast_from(u_all[u_row + 7]); }
        }

        if c > 0usize {
            for rt in 0..r_tiles {
                let r_base = rt * 32usize;
                let full_tile = r_base + 32usize <= hd;
                let mut idx = tid;
                if full_tile {
                    while idx < total_mat {
                        let rr = idx / 32usize;
                        let cc = idx % 32usize;
                        s_mat[rr * 33usize + cc] =
                            f32::cast_from(w_all[w_base + rr * w_s2 + r_base + cc]);
                        idx += 128usize;
                    }
                } else {
                    while idx < total_mat {
                        let rr = idx / 32usize;
                        let cc = idx % 32usize;
                        let gr = r_base + cc;
                        let val = if gr < hd {
                            f32::cast_from(w_all[w_base + rr * w_s2 + gr])
                        } else {
                            zero
                        };
                        s_mat[rr * 33usize + cc] = val;
                        idx += 128usize;
                    }
                }
                sync_cube();

                if t_row < cs {
                    let m_base = t_row * 33usize;
                    if full_tile {
                        let mut dr = 0usize;
                        while dr < 32usize {
                            #[unroll]
                            for u in 0..4usize {
                                let wv = s_mat[m_base + dr + u];
                                let ho = (r_base + dr + u) * 17usize + c_off;
                                acc0 = acc0 - wv * s_h[ho + 0];
                                acc1 = acc1 - wv * s_h[ho + 1];
                                acc2 = acc2 - wv * s_h[ho + 2];
                                acc3 = acc3 - wv * s_h[ho + 3];
                                acc4 = acc4 - wv * s_h[ho + 4];
                                acc5 = acc5 - wv * s_h[ho + 5];
                                acc6 = acc6 - wv * s_h[ho + 6];
                                acc7 = acc7 - wv * s_h[ho + 7];
                            }
                            dr += 4usize;
                        }
                    } else {
                        for dr in 0..32usize {
                            let gr = r_base + dr;
                            if gr < hd {
                                let wv = s_mat[m_base + dr];
                                let ho = gr * 17usize + c_off;
                                acc0 = acc0 - wv * s_h[ho + 0];
                                acc1 = acc1 - wv * s_h[ho + 1];
                                acc2 = acc2 - wv * s_h[ho + 2];
                                acc3 = acc3 - wv * s_h[ho + 3];
                                acc4 = acc4 - wv * s_h[ho + 4];
                                acc5 = acc5 - wv * s_h[ho + 5];
                                acc6 = acc6 - wv * s_h[ho + 6];
                                acc7 = acc7 - wv * s_h[ho + 7];
                            }
                        }
                    }
                }
                sync_cube();
            }
        }

        if t_row < cs {
            let go = ua_base + t_row * ua_s2 + j0 + c_off;
            if j0 + c_off + 0 < hd { u_adj_out[go + 0] = E::cast_from(acc0); }
            if j0 + c_off + 1 < hd { u_adj_out[go + 1] = E::cast_from(acc1); }
            if j0 + c_off + 2 < hd { u_adj_out[go + 2] = E::cast_from(acc2); }
            if j0 + c_off + 3 < hd { u_adj_out[go + 3] = E::cast_from(acc3); }
            if j0 + c_off + 4 < hd { u_adj_out[go + 4] = E::cast_from(acc4); }
            if j0 + c_off + 5 < hd { u_adj_out[go + 5] = E::cast_from(acc5); }
            if j0 + c_off + 6 < hd { u_adj_out[go + 6] = E::cast_from(acc6); }
            if j0 + c_off + 7 < hd { u_adj_out[go + 7] = E::cast_from(acc7); }
        }

        // 3. State update: H = cd * H + kde^T @ u_adj (skipped on last chunk since H_{n_chunks} is unused!)
        if c + 1usize < n_chunks {
            if t_row < cs {
                let so = t_row * 17usize + c_off;
                s_uadj[so + 0] = acc0;
                s_uadj[so + 1] = acc1;
                s_uadj[so + 2] = acc2;
                s_uadj[so + 3] = acc3;
                s_uadj[so + 4] = acc4;
                s_uadj[so + 5] = acc5;
                s_uadj[so + 6] = acc6;
                s_uadj[so + 7] = acc7;
            }
            sync_cube();

            let cd = chunk_decay[cd_b0 + c];
            if tid < hd {
                let so = tid * 17usize;
                let mut h0 = cd * s_h[so + 0];
                let mut h1 = cd * s_h[so + 1];
                let mut h2 = cd * s_h[so + 2];
                let mut h3 = cd * s_h[so + 3];
                let mut h4 = cd * s_h[so + 4];
                let mut h5 = cd * s_h[so + 5];
                let mut h6 = cd * s_h[so + 6];
                let mut h7 = cd * s_h[so + 7];
                let mut h8 = cd * s_h[so + 8];
                let mut h9 = cd * s_h[so + 9];
                let mut h10 = cd * s_h[so + 10];
                let mut h11 = cd * s_h[so + 11];
                let mut h12 = cd * s_h[so + 12];
                let mut h13 = cd * s_h[so + 13];
                let mut h14 = cd * s_h[so + 14];
                let mut h15 = cd * s_h[so + 15];

                let mut t = 0usize;
                while t + 3usize < cs {
                    let kv0 = f32::cast_from(kde[kde_base + t * kde_s2 + tid]);
                    let kv1 = f32::cast_from(kde[kde_base + (t + 1usize) * kde_s2 + tid]);
                    let kv2 = f32::cast_from(kde[kde_base + (t + 2usize) * kde_s2 + tid]);
                    let kv3 = f32::cast_from(kde[kde_base + (t + 3usize) * kde_s2 + tid]);
                    let u0 = t * 17usize;
                    let u1 = (t + 1usize) * 17usize;
                    let u2 = (t + 2usize) * 17usize;
                    let u3 = (t + 3usize) * 17usize;
                    h0 = h0 + kv0 * s_uadj[u0 + 0] + kv1 * s_uadj[u1 + 0] + kv2 * s_uadj[u2 + 0] + kv3 * s_uadj[u3 + 0];
                    h1 = h1 + kv0 * s_uadj[u0 + 1] + kv1 * s_uadj[u1 + 1] + kv2 * s_uadj[u2 + 1] + kv3 * s_uadj[u3 + 1];
                    h2 = h2 + kv0 * s_uadj[u0 + 2] + kv1 * s_uadj[u1 + 2] + kv2 * s_uadj[u2 + 2] + kv3 * s_uadj[u3 + 2];
                    h3 = h3 + kv0 * s_uadj[u0 + 3] + kv1 * s_uadj[u1 + 3] + kv2 * s_uadj[u2 + 3] + kv3 * s_uadj[u3 + 3];
                    h4 = h4 + kv0 * s_uadj[u0 + 4] + kv1 * s_uadj[u1 + 4] + kv2 * s_uadj[u2 + 4] + kv3 * s_uadj[u3 + 4];
                    h5 = h5 + kv0 * s_uadj[u0 + 5] + kv1 * s_uadj[u1 + 5] + kv2 * s_uadj[u2 + 5] + kv3 * s_uadj[u3 + 5];
                    h6 = h6 + kv0 * s_uadj[u0 + 6] + kv1 * s_uadj[u1 + 6] + kv2 * s_uadj[u2 + 6] + kv3 * s_uadj[u3 + 6];
                    h7 = h7 + kv0 * s_uadj[u0 + 7] + kv1 * s_uadj[u1 + 7] + kv2 * s_uadj[u2 + 7] + kv3 * s_uadj[u3 + 7];
                    h8 = h8 + kv0 * s_uadj[u0 + 8] + kv1 * s_uadj[u1 + 8] + kv2 * s_uadj[u2 + 8] + kv3 * s_uadj[u3 + 8];
                    h9 = h9 + kv0 * s_uadj[u0 + 9] + kv1 * s_uadj[u1 + 9] + kv2 * s_uadj[u2 + 9] + kv3 * s_uadj[u3 + 9];
                    h10 = h10 + kv0 * s_uadj[u0 + 10] + kv1 * s_uadj[u1 + 10] + kv2 * s_uadj[u2 + 10] + kv3 * s_uadj[u3 + 10];
                    h11 = h11 + kv0 * s_uadj[u0 + 11] + kv1 * s_uadj[u1 + 11] + kv2 * s_uadj[u2 + 11] + kv3 * s_uadj[u3 + 11];
                    h12 = h12 + kv0 * s_uadj[u0 + 12] + kv1 * s_uadj[u1 + 12] + kv2 * s_uadj[u2 + 12] + kv3 * s_uadj[u3 + 12];
                    h13 = h13 + kv0 * s_uadj[u0 + 13] + kv1 * s_uadj[u1 + 13] + kv2 * s_uadj[u2 + 13] + kv3 * s_uadj[u3 + 13];
                    h14 = h14 + kv0 * s_uadj[u0 + 14] + kv1 * s_uadj[u1 + 14] + kv2 * s_uadj[u2 + 14] + kv3 * s_uadj[u3 + 14];
                    h15 = h15 + kv0 * s_uadj[u0 + 15] + kv1 * s_uadj[u1 + 15] + kv2 * s_uadj[u2 + 15] + kv3 * s_uadj[u3 + 15];
                    t += 4usize;
                }
                while t < cs {
                    let kv = f32::cast_from(kde[kde_base + t * kde_s2 + tid]);
                    let uo = t * 17usize;
                    h0 = h0 + kv * s_uadj[uo + 0];
                    h1 = h1 + kv * s_uadj[uo + 1];
                    h2 = h2 + kv * s_uadj[uo + 2];
                    h3 = h3 + kv * s_uadj[uo + 3];
                    h4 = h4 + kv * s_uadj[uo + 4];
                    h5 = h5 + kv * s_uadj[uo + 5];
                    h6 = h6 + kv * s_uadj[uo + 6];
                    h7 = h7 + kv * s_uadj[uo + 7];
                    h8 = h8 + kv * s_uadj[uo + 8];
                    h9 = h9 + kv * s_uadj[uo + 9];
                    h10 = h10 + kv * s_uadj[uo + 10];
                    h11 = h11 + kv * s_uadj[uo + 11];
                    h12 = h12 + kv * s_uadj[uo + 12];
                    h13 = h13 + kv * s_uadj[uo + 13];
                    h14 = h14 + kv * s_uadj[uo + 14];
                    h15 = h15 + kv * s_uadj[uo + 15];
                    t += 1usize;
                }

                s_h[so + 0] = h0;
                s_h[so + 1] = h1;
                s_h[so + 2] = h2;
                s_h[so + 3] = h3;
                s_h[so + 4] = h4;
                s_h[so + 5] = h5;
                s_h[so + 6] = h6;
                s_h[so + 7] = h7;
                s_h[so + 8] = h8;
                s_h[so + 9] = h9;
                s_h[so + 10] = h10;
                s_h[so + 11] = h11;
                s_h[so + 12] = h12;
                s_h[so + 13] = h13;
                s_h[so + 14] = h14;
                s_h[so + 15] = h15;
            }
            sync_cube();
        }
    }
}

/// Kernel 2C: Fused Inter-Chunk Reverse Recurrence Scan (Backward, `BV = 16`, bank-conflict-free).
/// Storage buffers: 5 in + 2 out = 7 (<= 8). Shared memory: 21 KB.
/// Strides padded (`17` / `33`) + bit-exact dead-chunk skipping (`step == 0` & final `c == 0`).
#[cube(launch)]
fn dn_scan_bwd_kernel<E: Float>(
    w_all: &Tensor<E>,            // [bh, n_chunks, cs, H]
    kde: &Tensor<E>,              // [bh, n_chunks, cs, H]
    chunk_decay: &Tensor<f32>,    // [bh, n_chunks]
    d_h_from_o: &Tensor<E>,       // [bh, n_chunks, H, H]
    d_u_adj_from_o: &Tensor<E>,   // [bh, n_chunks, cs, H]
    d_h_next_hist: &mut Tensor<E>,// [bh, n_chunks, H, H]
    d_u_adj_out: &mut Tensor<E>,  // [bh, n_chunks, cs, H]
    #[define(E)] _dtype: ElemType,
) {
    let bh_idx = CUBE_POS_X as usize;
    let j0 = (CUBE_POS_Y as usize) * 16usize;
    let tid = UNIT_POS_X as usize;

    let n_chunks = w_all.shape(1);
    let cs = w_all.shape(2);
    let hd = w_all.shape(3);

    let mut s_dh = Shared::<[f32]>::new_slice(2176usize); // 128 * 17
    let mut s_duadj = Shared::<[f32]>::new_slice(1088usize); // 64 * 17
    let mut s_mat = Shared::<[f32]>::new_slice(2112usize); // 64 * 33

    let zero = f32::new(0.0_f32);

    if tid < hd {
        let base = tid * 17usize;
        #[unroll]
        for k in 0..16usize {
            s_dh[base + k] = zero;
        }
    }
    sync_cube();

    let t_row = tid % 64usize;
    let g = tid / 64usize;
    let c_off = g * 8usize;
    let r_tiles = (hd + 31usize) / 32usize;
    let total_mat = cs * 32usize;

    let w_b0 = bh_idx * w_all.stride(0);
    let w_s1 = w_all.stride(1);
    let w_s2 = w_all.stride(2);
    let kde_b0 = bh_idx * kde.stride(0);
    let kde_s1 = kde.stride(1);
    let kde_s2 = kde.stride(2);
    let cd_b0 = bh_idx * chunk_decay.stride(0);
    let dho_b0 = bh_idx * d_h_from_o.stride(0);
    let dho_s1 = d_h_from_o.stride(1);
    let dho_s2 = d_h_from_o.stride(2);
    let duo_b0 = bh_idx * d_u_adj_from_o.stride(0);
    let duo_s1 = d_u_adj_from_o.stride(1);
    let duo_s2 = d_u_adj_from_o.stride(2);
    let dhn_b0 = bh_idx * d_h_next_hist.stride(0);
    let dhn_s1 = d_h_next_hist.stride(1);
    let dhn_s2 = d_h_next_hist.stride(2);
    let dua_b0 = bh_idx * d_u_adj_out.stride(0);
    let dua_s1 = d_u_adj_out.stride(1);
    let dua_s2 = d_u_adj_out.stride(2);

    for step in 0..n_chunks {
        let c = n_chunks - 1usize - step;
        let w_base = w_b0 + c * w_s1;
        let kde_base = kde_b0 + c * kde_s1;
        let dho_base = dho_b0 + c * dho_s1;
        let duo_base = duo_b0 + c * duo_s1;
        let dhn_base = dhn_b0 + c * dhn_s1;
        let dua_base = dua_b0 + c * dua_s1;

        // 1. Store dH_next_hist[bh, c, r, j0..j0+16]
        if tid < hd {
            let so = tid * 17usize;
            let go = dhn_base + tid * dhn_s2 + j0;
            #[unroll]
            for k in 0..16usize {
                if j0 + k < hd {
                    d_h_next_hist[go + k] = E::cast_from(s_dh[so + k]);
                }
            }
        }

        // 2. d_u_adj = d_u_adj_from_o + kde @ s_dh (skipped on step == 0 since dH == 0!)
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        let mut acc4 = zero;
        let mut acc5 = zero;
        let mut acc6 = zero;
        let mut acc7 = zero;
        if t_row < cs {
            let u_row = duo_base + t_row * duo_s2 + j0 + c_off;
            if j0 + c_off + 0 < hd { acc0 = f32::cast_from(d_u_adj_from_o[u_row + 0]); }
            if j0 + c_off + 1 < hd { acc1 = f32::cast_from(d_u_adj_from_o[u_row + 1]); }
            if j0 + c_off + 2 < hd { acc2 = f32::cast_from(d_u_adj_from_o[u_row + 2]); }
            if j0 + c_off + 3 < hd { acc3 = f32::cast_from(d_u_adj_from_o[u_row + 3]); }
            if j0 + c_off + 4 < hd { acc4 = f32::cast_from(d_u_adj_from_o[u_row + 4]); }
            if j0 + c_off + 5 < hd { acc5 = f32::cast_from(d_u_adj_from_o[u_row + 5]); }
            if j0 + c_off + 6 < hd { acc6 = f32::cast_from(d_u_adj_from_o[u_row + 6]); }
            if j0 + c_off + 7 < hd { acc7 = f32::cast_from(d_u_adj_from_o[u_row + 7]); }
        }

        if step > 0usize {
            for rt in 0..r_tiles {
                let r_base = rt * 32usize;
                let full_tile = r_base + 32usize <= hd;
                let mut idx = tid;
                if full_tile {
                    while idx < total_mat {
                        let rr = idx / 32usize;
                        let cc = idx % 32usize;
                        s_mat[rr * 33usize + cc] =
                            f32::cast_from(kde[kde_base + rr * kde_s2 + r_base + cc]);
                        idx += 128usize;
                    }
                } else {
                    while idx < total_mat {
                        let rr = idx / 32usize;
                        let cc = idx % 32usize;
                        let gr = r_base + cc;
                        let val = if gr < hd {
                            f32::cast_from(kde[kde_base + rr * kde_s2 + gr])
                        } else {
                            zero
                        };
                        s_mat[rr * 33usize + cc] = val;
                        idx += 128usize;
                    }
                }
                sync_cube();

                if t_row < cs {
                    let m_base = t_row * 33usize;
                    if full_tile {
                        let mut dr = 0usize;
                        while dr < 32usize {
                            #[unroll]
                            for u in 0..4usize {
                                let kv = s_mat[m_base + dr + u];
                                let ho = (r_base + dr + u) * 17usize + c_off;
                                acc0 = acc0 + kv * s_dh[ho + 0];
                                acc1 = acc1 + kv * s_dh[ho + 1];
                                acc2 = acc2 + kv * s_dh[ho + 2];
                                acc3 = acc3 + kv * s_dh[ho + 3];
                                acc4 = acc4 + kv * s_dh[ho + 4];
                                acc5 = acc5 + kv * s_dh[ho + 5];
                                acc6 = acc6 + kv * s_dh[ho + 6];
                                acc7 = acc7 + kv * s_dh[ho + 7];
                            }
                            dr += 4usize;
                        }
                    } else {
                        for dr in 0..32usize {
                            let gr = r_base + dr;
                            if gr < hd {
                                let kv = s_mat[m_base + dr];
                                let ho = gr * 17usize + c_off;
                                acc0 = acc0 + kv * s_dh[ho + 0];
                                acc1 = acc1 + kv * s_dh[ho + 1];
                                acc2 = acc2 + kv * s_dh[ho + 2];
                                acc3 = acc3 + kv * s_dh[ho + 3];
                                acc4 = acc4 + kv * s_dh[ho + 4];
                                acc5 = acc5 + kv * s_dh[ho + 5];
                                acc6 = acc6 + kv * s_dh[ho + 6];
                                acc7 = acc7 + kv * s_dh[ho + 7];
                            }
                        }
                    }
                }
                sync_cube();
            }
        }

        if t_row < cs {
            let go = dua_base + t_row * dua_s2 + j0 + c_off;
            if j0 + c_off + 0 < hd { d_u_adj_out[go + 0] = E::cast_from(acc0); }
            if j0 + c_off + 1 < hd { d_u_adj_out[go + 1] = E::cast_from(acc1); }
            if j0 + c_off + 2 < hd { d_u_adj_out[go + 2] = E::cast_from(acc2); }
            if j0 + c_off + 3 < hd { d_u_adj_out[go + 3] = E::cast_from(acc3); }
            if j0 + c_off + 4 < hd { d_u_adj_out[go + 4] = E::cast_from(acc4); }
            if j0 + c_off + 5 < hd { d_u_adj_out[go + 5] = E::cast_from(acc5); }
            if j0 + c_off + 6 < hd { d_u_adj_out[go + 6] = E::cast_from(acc6); }
            if j0 + c_off + 7 < hd { d_u_adj_out[go + 7] = E::cast_from(acc7); }
        }

        // 3. s_dh = d_h_from_o[c] + cd[c] * s_dh - w[c]^T @ d_u_adj (skipped on final c == 0!)
        if step + 1usize < n_chunks {
            if t_row < cs {
                let so = t_row * 17usize + c_off;
                s_duadj[so + 0] = acc0;
                s_duadj[so + 1] = acc1;
                s_duadj[so + 2] = acc2;
                s_duadj[so + 3] = acc3;
                s_duadj[so + 4] = acc4;
                s_duadj[so + 5] = acc5;
                s_duadj[so + 6] = acc6;
                s_duadj[so + 7] = acc7;
            }
            sync_cube();

            let cd = chunk_decay[cd_b0 + c];
            if tid < hd {
                let so = tid * 17usize;
                let ho = dho_base + tid * dho_s2 + j0;
                let mut h0 = cd * s_dh[so + 0];
                let mut h1 = cd * s_dh[so + 1];
                let mut h2 = cd * s_dh[so + 2];
                let mut h3 = cd * s_dh[so + 3];
                let mut h4 = cd * s_dh[so + 4];
                let mut h5 = cd * s_dh[so + 5];
                let mut h6 = cd * s_dh[so + 6];
                let mut h7 = cd * s_dh[so + 7];
                let mut h8 = cd * s_dh[so + 8];
                let mut h9 = cd * s_dh[so + 9];
                let mut h10 = cd * s_dh[so + 10];
                let mut h11 = cd * s_dh[so + 11];
                let mut h12 = cd * s_dh[so + 12];
                let mut h13 = cd * s_dh[so + 13];
                let mut h14 = cd * s_dh[so + 14];
                let mut h15 = cd * s_dh[so + 15];

                if j0 + 0 < hd { h0 = h0 + f32::cast_from(d_h_from_o[ho + 0]); }
                if j0 + 1 < hd { h1 = h1 + f32::cast_from(d_h_from_o[ho + 1]); }
                if j0 + 2 < hd { h2 = h2 + f32::cast_from(d_h_from_o[ho + 2]); }
                if j0 + 3 < hd { h3 = h3 + f32::cast_from(d_h_from_o[ho + 3]); }
                if j0 + 4 < hd { h4 = h4 + f32::cast_from(d_h_from_o[ho + 4]); }
                if j0 + 5 < hd { h5 = h5 + f32::cast_from(d_h_from_o[ho + 5]); }
                if j0 + 6 < hd { h6 = h6 + f32::cast_from(d_h_from_o[ho + 6]); }
                if j0 + 7 < hd { h7 = h7 + f32::cast_from(d_h_from_o[ho + 7]); }
                if j0 + 8 < hd { h8 = h8 + f32::cast_from(d_h_from_o[ho + 8]); }
                if j0 + 9 < hd { h9 = h9 + f32::cast_from(d_h_from_o[ho + 9]); }
                if j0 + 10 < hd { h10 = h10 + f32::cast_from(d_h_from_o[ho + 10]); }
                if j0 + 11 < hd { h11 = h11 + f32::cast_from(d_h_from_o[ho + 11]); }
                if j0 + 12 < hd { h12 = h12 + f32::cast_from(d_h_from_o[ho + 12]); }
                if j0 + 13 < hd { h13 = h13 + f32::cast_from(d_h_from_o[ho + 13]); }
                if j0 + 14 < hd { h14 = h14 + f32::cast_from(d_h_from_o[ho + 14]); }
                if j0 + 15 < hd { h15 = h15 + f32::cast_from(d_h_from_o[ho + 15]); }

                let mut t = 0usize;
                while t + 3usize < cs {
                    let wv0 = f32::cast_from(w_all[w_base + t * w_s2 + tid]);
                    let wv1 = f32::cast_from(w_all[w_base + (t + 1usize) * w_s2 + tid]);
                    let wv2 = f32::cast_from(w_all[w_base + (t + 2usize) * w_s2 + tid]);
                    let wv3 = f32::cast_from(w_all[w_base + (t + 3usize) * w_s2 + tid]);
                    let u0 = t * 17usize;
                    let u1 = (t + 1usize) * 17usize;
                    let u2 = (t + 2usize) * 17usize;
                    let u3 = (t + 3usize) * 17usize;
                    h0 = h0 - wv0 * s_duadj[u0 + 0] - wv1 * s_duadj[u1 + 0] - wv2 * s_duadj[u2 + 0] - wv3 * s_duadj[u3 + 0];
                    h1 = h1 - wv0 * s_duadj[u0 + 1] - wv1 * s_duadj[u1 + 1] - wv2 * s_duadj[u2 + 1] - wv3 * s_duadj[u3 + 1];
                    h2 = h2 - wv0 * s_duadj[u0 + 2] - wv1 * s_duadj[u1 + 2] - wv2 * s_duadj[u2 + 2] - wv3 * s_duadj[u3 + 2];
                    h3 = h3 - wv0 * s_duadj[u0 + 3] - wv1 * s_duadj[u1 + 3] - wv2 * s_duadj[u2 + 3] - wv3 * s_duadj[u3 + 3];
                    h4 = h4 - wv0 * s_duadj[u0 + 4] - wv1 * s_duadj[u1 + 4] - wv2 * s_duadj[u2 + 4] - wv3 * s_duadj[u3 + 4];
                    h5 = h5 - wv0 * s_duadj[u0 + 5] - wv1 * s_duadj[u1 + 5] - wv2 * s_duadj[u2 + 5] - wv3 * s_duadj[u3 + 5];
                    h6 = h6 - wv0 * s_duadj[u0 + 6] - wv1 * s_duadj[u1 + 6] - wv2 * s_duadj[u2 + 6] - wv3 * s_duadj[u3 + 6];
                    h7 = h7 - wv0 * s_duadj[u0 + 7] - wv1 * s_duadj[u1 + 7] - wv2 * s_duadj[u2 + 7] - wv3 * s_duadj[u3 + 7];
                    h8 = h8 - wv0 * s_duadj[u0 + 8] - wv1 * s_duadj[u1 + 8] - wv2 * s_duadj[u2 + 8] - wv3 * s_duadj[u3 + 8];
                    h9 = h9 - wv0 * s_duadj[u0 + 9] - wv1 * s_duadj[u1 + 9] - wv2 * s_duadj[u2 + 9] - wv3 * s_duadj[u3 + 9];
                    h10 = h10 - wv0 * s_duadj[u0 + 10] - wv1 * s_duadj[u1 + 10] - wv2 * s_duadj[u2 + 10] - wv3 * s_duadj[u3 + 10];
                    h11 = h11 - wv0 * s_duadj[u0 + 11] - wv1 * s_duadj[u1 + 11] - wv2 * s_duadj[u2 + 11] - wv3 * s_duadj[u3 + 11];
                    h12 = h12 - wv0 * s_duadj[u0 + 12] - wv1 * s_duadj[u1 + 12] - wv2 * s_duadj[u2 + 12] - wv3 * s_duadj[u3 + 12];
                    h13 = h13 - wv0 * s_duadj[u0 + 13] - wv1 * s_duadj[u1 + 13] - wv2 * s_duadj[u2 + 13] - wv3 * s_duadj[u3 + 13];
                    h14 = h14 - wv0 * s_duadj[u0 + 14] - wv1 * s_duadj[u1 + 14] - wv2 * s_duadj[u2 + 14] - wv3 * s_duadj[u3 + 14];
                    h15 = h15 - wv0 * s_duadj[u0 + 15] - wv1 * s_duadj[u1 + 15] - wv2 * s_duadj[u2 + 15] - wv3 * s_duadj[u3 + 15];
                    t += 4usize;
                }
                while t < cs {
                    let wv = f32::cast_from(w_all[w_base + t * w_s2 + tid]);
                    let uo = t * 17usize;
                    h0 = h0 - wv * s_duadj[uo + 0];
                    h1 = h1 - wv * s_duadj[uo + 1];
                    h2 = h2 - wv * s_duadj[uo + 2];
                    h3 = h3 - wv * s_duadj[uo + 3];
                    h4 = h4 - wv * s_duadj[uo + 4];
                    h5 = h5 - wv * s_duadj[uo + 5];
                    h6 = h6 - wv * s_duadj[uo + 6];
                    h7 = h7 - wv * s_duadj[uo + 7];
                    h8 = h8 - wv * s_duadj[uo + 8];
                    h9 = h9 - wv * s_duadj[uo + 9];
                    h10 = h10 - wv * s_duadj[uo + 10];
                    h11 = h11 - wv * s_duadj[uo + 11];
                    h12 = h12 - wv * s_duadj[uo + 12];
                    h13 = h13 - wv * s_duadj[uo + 13];
                    h14 = h14 - wv * s_duadj[uo + 14];
                    h15 = h15 - wv * s_duadj[uo + 15];
                    t += 1usize;
                }

                s_dh[so + 0] = h0;
                s_dh[so + 1] = h1;
                s_dh[so + 2] = h2;
                s_dh[so + 3] = h3;
                s_dh[so + 4] = h4;
                s_dh[so + 5] = h5;
                s_dh[so + 6] = h6;
                s_dh[so + 7] = h7;
                s_dh[so + 8] = h8;
                s_dh[so + 9] = h9;
                s_dh[so + 10] = h10;
                s_dh[so + 11] = h11;
                s_dh[so + 12] = h12;
                s_dh[so + 13] = h13;
                s_dh[so + 14] = h14;
                s_dh[so + 15] = h15;
            }
            sync_cube();
        }
    }
}

/// Kernel 2D: Fused WY prep backward (decay/clamp grads + reverse cumsum, bank-conflict-free!).
/// `vecs_in` packs 9 rows of `[cs]` f32 per chunk:
///   0: cum, 1: a_exp, 2: decay_end, 3: btb, 4: dot_dkbs_k, 5: dot_dvbs_v,
///   6: dot_dqs_q, 7: dot_dkde_k, 8: broadcast d_chunk_decay * chunk_decay (col 0).
/// `d_vecs_out` packs 2 rows of `[cs]` f32 per chunk: 0: d_lab, 1: d_btb.
/// Storage buffers: 5 in + 3 out = 8 (<= 8). Shared memory: 17.25 KB (`64 * 65` padded `s_gmat`).
#[cube(launch)]
fn wy_prep_bwd_kernel<E: Float>(
    kk_raw: &Tensor<E>,          // [bnc, cs, cs]
    qk_raw: &Tensor<E>,          // [bnc, cs, cs]
    d_l_mat: &Tensor<E>,         // [bnc, cs, cs]
    d_qk_causal: &Tensor<E>,     // [bnc, cs, cs]
    vecs_in: &Tensor<f32>,       // [bnc, 9, cs]
    d_kk_raw: &mut Tensor<E>,    // [bnc, cs, cs]
    d_qk_raw: &mut Tensor<E>,    // [bnc, cs, cs]
    d_vecs_out: &mut Tensor<f32>,// [bnc, 2, cs]
    inv_scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cs = kk_raw.shape(1);
    let kk_b = b * kk_raw.stride(0);
    let kk_s1 = kk_raw.stride(1);
    let qk_b = b * qk_raw.stride(0);
    let qk_s1 = qk_raw.stride(1);
    let dl_b = b * d_l_mat.stride(0);
    let dl_s1 = d_l_mat.stride(1);
    let dqkc_b = b * d_qk_causal.stride(0);
    let dqkc_s1 = d_qk_causal.stride(1);
    let dkk_b = b * d_kk_raw.stride(0);
    let dkk_s1 = d_kk_raw.stride(1);
    let dqkr_b = b * d_qk_raw.stride(0);
    let dqkr_s1 = d_qk_raw.stride(1);
    let v_b = b * vecs_in.stride(0);
    let v_s1 = vecs_in.stride(1);
    let o_b = b * d_vecs_out.stride(0);
    let o_s1 = d_vecs_out.stride(1);

    let mut s_cum = Shared::<[f32]>::new_slice(64usize);
    let mut s_btb = Shared::<[f32]>::new_slice(64usize);
    let mut s_dcum = Shared::<[f32]>::new_slice(64usize);
    let mut s_gde = Shared::<[f32]>::new_slice(64usize);
    let mut s_gmat = Shared::<[f32]>::new_slice(4160usize); // 64 * 65 (0 bank conflicts!)

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let c_lo = f32::new(-20.0_f32);
    let c_hi = f32::new(20.0_f32);

    if tid < cs {
        s_cum[tid] = vecs_in[v_b + tid];
        s_btb[tid] = vecs_in[v_b + 3usize * v_s1 + tid];
    }
    sync_cube();

    // Pass 1: thread `tid` owns column `tid` across all rows (coalesced global reads/writes!)
    // Strictly skip exp() on the upper triangle (`0..tid`) — cuts transcendental exp() calls by 50%!
    // Writes symmetrized `d_kk_raw[row, tid] = d_kk_raw[tid, row]` directly (deletes extra `swap_dims + add`!)
    // and negates `d_l_pos` (`d_l = -d_l_pos`) in-register (deletes extra `.neg()` kernel!).
    let mut col_sum_g = zero;
    if tid < cs {
        for row in 0..tid {
            d_qk_raw[dqkr_b + row * dqkr_s1 + tid] = E::cast_from(zero);
        }
        let c_col = s_cum[tid];
        for row in tid..cs {
            let diff = s_cum[row] - c_col;
            let dec = clamp_f32(diff, c_lo, c_hi).exp();
            let in_clamp = if diff > c_lo && diff < c_hi { one } else { zero };

            let mut g_dec = zero;
            if row > tid {
                let dl = zero - f32::cast_from(d_l_mat[dl_b + row * dl_s1 + tid]);
                let kk = f32::cast_from(kk_raw[kk_b + row * kk_s1 + tid]);
                let b_row = s_btb[row];
                let dl_dec = dl * dec;
                let dl_dec_kk = dl_dec * kk;
                let dkk_v = E::cast_from(dl_dec * b_row);
                d_kk_raw[dkk_b + row * dkk_s1 + tid] = dkk_v;
                d_kk_raw[dkk_b + tid * dkk_s1 + row] = dkk_v;
                g_dec = g_dec + dl_dec_kk * b_row * in_clamp;
                // Store `dl * dec * kk` into the unused strict upper triangle of `s_gmat`
                // (stride 65 -> zero 32-way bank conflicts in both Pass 1 & Pass 2!).
                s_gmat[tid * 65usize + row] = dl_dec_kk;
            } else {
                d_kk_raw[dkk_b + row * dkk_s1 + tid] = E::cast_from(zero);
            }

            let dqk = f32::cast_from(d_qk_causal[dqkc_b + row * dqkc_s1 + tid]);
            let qk = f32::cast_from(qk_raw[qk_b + row * qk_s1 + tid]);
            let dqk_dec = dqk * dec;
            d_qk_raw[dqkr_b + row * dqkr_s1 + tid] = E::cast_from(dqk_dec);
            g_dec = g_dec + dqk_dec * qk * in_clamp;
            s_gmat[row * 65usize + tid] = g_dec;

            col_sum_g = col_sum_g + g_dec;
        }
    }
    sync_cube();

    // Pass 2: thread `tid` owns row `tid` to sum row_sum_g, d_btb, and local d_cum
    // Reads strictly lower triangle for `g_dec` (j <= tid) and strictly upper triangle
    // `s_gmat[j * 65 + tid]` for `db_l` (j < tid) — ZERO global reads, ZERO bank conflicts!
    if tid < cs {
        let mut row_sum_g = zero;
        let mut db_l = zero;
        let c_row = s_cum[tid];
        for j in 0..=tid {
            row_sum_g = row_sum_g + s_gmat[tid * 65usize + j];
            if j < tid {
                db_l = db_l + s_gmat[j * 65usize + tid];
            }
        }

        let ae = vecs_in[v_b + v_s1 + tid];
        let de = vecs_in[v_b + 2usize * v_s1 + tid];
        let dkbs = vecs_in[v_b + 4usize * v_s1 + tid];
        let dvbs = vecs_in[v_b + 5usize * v_s1 + tid];
        let dqs = vecs_in[v_b + 6usize * v_s1 + tid];
        let dkde = vecs_in[v_b + 7usize * v_s1 + tid];

        d_vecs_out[o_b + o_s1 + tid] = (db_l + dkbs * ae + dvbs) * inv_scale;

        let de_diff = s_cum[cs - 1] - c_row;
        let de_in = if de_diff > c_lo && de_diff < c_hi {
            one
        } else {
            zero
        };
        let g_de = dkde * de * de_in;
        s_gde[tid] = g_de;
        s_dcum[tid] = (row_sum_g - col_sum_g) + (dkbs * s_btb[tid] + dqs) * ae - g_de;
    }
    sync_cube();

    // Pass 3: add g_de + chunk_decay contrib to d_cum[cs - 1], then reverse suffix sum -> d_lab
    if tid == 0 {
        let mut total_g_de = zero;
        for i in 0..cs {
            total_g_de = total_g_de + s_gde[i];
        }
        let d_cd_term = vecs_in[v_b + 8usize * v_s1];
        s_dcum[cs - 1] = s_dcum[cs - 1] + total_g_de + d_cd_term;

        let mut suf = zero;
        for k in 0..cs {
            let idx = cs - 1usize - k;
            suf = suf + s_dcum[idx];
            s_dcum[idx] = suf;
        }
    }
    sync_cube();

    if tid < cs {
        d_vecs_out[o_b + tid] = s_dcum[tid] * inv_scale;
    }
}

/// Kernel 2E: Fused 4x dot-products for DeltaNet WY backward reading directly from `E`
/// (eliminates 7 FP32 casts + 4 mul + 4 sum_dim kernels per DeltaNet block!).
/// Storage buffers: 7 in + 1 out = 8 (<= 8). SMEM: 2 KB. Works for `hd <= 128`.
#[cube(launch)]
fn dn_bwd_dots_kernel<E: Float>(
    qb_c: &Tensor<E>,        // [bnc, cs, hd]
    kb_c: &Tensor<E>,        // [bnc, cs, hd]
    vb_c: &Tensor<E>,        // [bnc, cs, hd]
    d_kb_s: &Tensor<E>,      // [bnc, cs, hd]
    d_vb_s: &Tensor<E>,      // [bnc, cs, hd]
    d_qs: &Tensor<E>,        // [bnc, cs, hd]
    d_kde: &Tensor<E>,       // [bnc, cs, hd]
    dots_out: &mut Tensor<f32>, // [bnc, 4, cs]
    #[define(E)] _dtype: ElemType,
) {
    let row_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let bnc = qb_c.shape(0);
    let cs = qb_c.shape(1);
    let hd = qb_c.shape(2);
    if row_id >= bnc * cs {
        terminate!();
    }
    let b_idx = row_id / cs;
    let t_idx = row_id % cs;
    let tid = UNIT_POS_X as usize;

    let mut s0 = Shared::<[f32]>::new_slice(128usize);
    let mut s1 = Shared::<[f32]>::new_slice(128usize);
    let mut s2 = Shared::<[f32]>::new_slice(128usize);
    let mut s3 = Shared::<[f32]>::new_slice(128usize);

    let zero = f32::new(0.0_f32);
    let mut v0 = zero;
    let mut v1 = zero;
    let mut v2 = zero;
    let mut v3 = zero;
    if tid < hd {
        let qv = f32::cast_from(qb_c[b_idx * qb_c.stride(0) + t_idx * qb_c.stride(1) + tid]);
        let kv = f32::cast_from(kb_c[b_idx * kb_c.stride(0) + t_idx * kb_c.stride(1) + tid]);
        let vv = f32::cast_from(vb_c[b_idx * vb_c.stride(0) + t_idx * vb_c.stride(1) + tid]);
        let dkbs = f32::cast_from(d_kb_s[b_idx * d_kb_s.stride(0) + t_idx * d_kb_s.stride(1) + tid]);
        let dvbs = f32::cast_from(d_vb_s[b_idx * d_vb_s.stride(0) + t_idx * d_vb_s.stride(1) + tid]);
        let dqs = f32::cast_from(d_qs[b_idx * d_qs.stride(0) + t_idx * d_qs.stride(1) + tid]);
        let dkde = f32::cast_from(d_kde[b_idx * d_kde.stride(0) + t_idx * d_kde.stride(1) + tid]);
        v0 = dkbs * kv;
        v1 = dvbs * vv;
        v2 = dqs * qv;
        v3 = dkde * kv;
    }
    s0[tid] = v0;
    s1[tid] = v1;
    s2[tid] = v2;
    s3[tid] = v3;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0 {
        if tid < stride {
            s0[tid] = s0[tid] + s0[tid + stride];
            s1[tid] = s1[tid] + s1[tid + stride];
            s2[tid] = s2[tid] + s2[tid + stride];
            s3[tid] = s3[tid] + s3[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid == 0 {
        let ob = b_idx * dots_out.stride(0);
        let os1 = dots_out.stride(1);
        dots_out[ob + t_idx] = s0[0];
        dots_out[ob + os1 + t_idx] = s1[0];
        dots_out[ob + 2usize * os1 + t_idx] = s2[0];
        dots_out[ob + 3usize * os1 + t_idx] = s3[0];
    }
}

/// Kernel 2F: Fused `d_cd_term[b, 0, 0] = sum(h_hist[b] * d_h_next_hist[b]) * chunk_decay[b]`
/// reading directly in `E` (eliminates 37.6 MiB/block of `[bnc, hd, hd]` FP32 casts!).
/// Storage buffers: 3 in + 1 out = 4 (<= 8). SMEM: 1 KB.
#[cube(launch)]
fn dn_bwd_cd_dot_kernel<E: Float>(
    h_hist: &Tensor<E>,        // [bnc, hd, hd]
    d_h_next: &Tensor<E>,      // [bnc, hd, hd]
    chunk_decay: &Tensor<f32>, // [bnc]
    d_cd_out: &mut Tensor<f32>,// [bnc, 1, cs]
    #[define(E)] _dtype: ElemType,
) {
    let b_idx = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let hd = h_hist.shape(1);
    let total = hd * hd;
    let hb = b_idx * h_hist.stride(0);
    let hs1 = h_hist.stride(1);
    let db = b_idx * d_h_next.stride(0);
    let ds1 = d_h_next.stride(1);

    let mut s_acc = Shared::<[f32]>::new_slice(256usize);
    let mut acc = f32::new(0.0_f32);
    let mut idx = tid;
    while idx < total {
        let r = idx / hd;
        let c = idx % hd;
        let hv = f32::cast_from(h_hist[hb + r * hs1 + c]);
        let dv = f32::cast_from(d_h_next[db + r * ds1 + c]);
        acc = acc + hv * dv;
        idx += 256usize;
    }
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

    let cs = d_cd_out.shape(2);
    let val = s_acc[0] * chunk_decay[b_idx];
    if tid < cs {
        let oi = b_idx * d_cd_out.stride(0) + tid;
        d_cd_out[oi] = val;
    }
}

/// Kernel 2G: Fused DeltaNet forward key scaling (4x unrolled along `hd` -> 4x fewer scalar loads!):
/// `kb_scaled = E(f32(kb_c) * btb * a_exp)` and `kde = E(f32(kb_c) * decay_end)` in ONE pass.
/// Storage buffers: 3 in + 2 out = 5 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn dn_wy_scale_kb_kernel<E: Float>(
    kb_c: &Tensor<E>,         // [bnc, cs, hd]
    meta: &Tensor<f32>,       // [bnc, 3, cs] (row 1 = a_exp, row 2 = decay_end)
    btb: &Tensor<f32>,        // [bnc, cs]
    kb_scaled: &mut Tensor<E>,// [bnc, cs, hd]
    kde: &mut Tensor<E>,      // [bnc, cs, hd]
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let q_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bnc = kb_c.shape(0);
    let cs = kb_c.shape(1);
    let hd = kb_c.shape(2);
    let d_quads = (hd + 3usize) / 4usize;
    let total_q = bnc * cs * d_quads;
    if q_idx < total_q {
        let d0 = (q_idx % d_quads) * 4usize;
        let rem = q_idx / d_quads;
        let t_idx = rem % cs;
        let b_idx = rem / cs;
        let m_base = b_idx * meta.stride(0);
        let m_s1 = meta.stride(1);
        let bt_ae = btb[b_idx * btb.stride(0) + t_idx] * meta[m_base + m_s1 + t_idx];
        let de = meta[m_base + 2usize * m_s1 + t_idx];
        let k_row = b_idx * kb_c.stride(0) + t_idx * kb_c.stride(1);
        let ks_row = b_idx * kb_scaled.stride(0) + t_idx * kb_scaled.stride(1);
        let kd_row = b_idx * kde.stride(0) + t_idx * kde.stride(1);
        #[unroll]
        for k in 0..4usize {
            let d_idx = d0 + k;
            if d_idx < hd {
                let kv = f32::cast_from(kb_c[k_row + d_idx]);
                kb_scaled[ks_row + d_idx] = E::cast_from(kv * bt_ae);
                kde[kd_row + d_idx] = E::cast_from(kv * de);
            }
        }
    }
}

/// Kernel 2H: Fused DeltaNet forward Q/V scaling (4x unrolled along `hd` -> 4x fewer scalar loads!):
/// `q_scaled = E(f32(qb_c) * a_exp)` and `vb_scaled = E(f32(vb_c) * btb)` in ONE pass.
/// Storage buffers: 4 in + 2 out = 6 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn dn_wy_scale_qv_kernel<E: Float>(
    qb_c: &Tensor<E>,         // [bnc, cs, hd]
    vb_c: &Tensor<E>,         // [bnc, cs, hd]
    meta: &Tensor<f32>,       // [bnc, 3, cs] (row 1 = a_exp)
    btb: &Tensor<f32>,        // [bnc, cs]
    q_scaled: &mut Tensor<E>, // [bnc, cs, hd]
    vb_scaled: &mut Tensor<E>,// [bnc, cs, hd]
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let q_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bnc = qb_c.shape(0);
    let cs = qb_c.shape(1);
    let hd = qb_c.shape(2);
    let d_quads = (hd + 3usize) / 4usize;
    let total_q = bnc * cs * d_quads;
    if q_idx < total_q {
        let d0 = (q_idx % d_quads) * 4usize;
        let rem = q_idx / d_quads;
        let t_idx = rem % cs;
        let b_idx = rem / cs;
        let a_e = meta[b_idx * meta.stride(0) + meta.stride(1) + t_idx];
        let bt = btb[b_idx * btb.stride(0) + t_idx];
        let q_row = b_idx * qb_c.stride(0) + t_idx * qb_c.stride(1);
        let v_row = b_idx * vb_c.stride(0) + t_idx * vb_c.stride(1);
        let qs_row = b_idx * q_scaled.stride(0) + t_idx * q_scaled.stride(1);
        let vs_row = b_idx * vb_scaled.stride(0) + t_idx * vb_scaled.stride(1);
        #[unroll]
        for k in 0..4usize {
            let d_idx = d0 + k;
            if d_idx < hd {
                let qv = f32::cast_from(qb_c[q_row + d_idx]);
                let vv = f32::cast_from(vb_c[v_row + d_idx]);
                q_scaled[qs_row + d_idx] = E::cast_from(qv * a_e);
                vb_scaled[vs_row + d_idx] = E::cast_from(vv * bt);
            }
        }
    }
}

/// Kernel 2I: Fused DeltaNet backward Q/V gradient combine + unscale directly from `E` (4x unrolled!).
/// Storage buffers: 5 in + 2 out = 7 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn dn_bwd_combine_qv_kernel<E: Float>(
    d_qs: &Tensor<E>,        // [bnc, cs, hd]
    dq_from_qk: &Tensor<E>,  // [bnc, cs, hd]
    d_vb_scaled: &Tensor<E>, // [bnc, cs, hd]
    meta: &Tensor<f32>,      // [bnc, 3, cs] (row 1 = a_exp)
    btb: &Tensor<f32>,       // [bnc, cs]
    d_q_out: &mut Tensor<f32>,// [bnc, cs, hd]
    d_v_out: &mut Tensor<f32>,// [bnc, cs, hd]
    inv_scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let q_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bnc = d_qs.shape(0);
    let cs = d_qs.shape(1);
    let hd = d_qs.shape(2);
    let d_quads = (hd + 3usize) / 4usize;
    let total_q = bnc * cs * d_quads;
    if q_idx < total_q {
        let d0 = (q_idx % d_quads) * 4usize;
        let rem = q_idx / d_quads;
        let t_idx = rem % cs;
        let b_idx = rem / cs;
        let a_e = meta[b_idx * meta.stride(0) + meta.stride(1) + t_idx];
        let bt_s = btb[b_idx * btb.stride(0) + t_idx] * inv_scale;
        let r_dqs = b_idx * d_qs.stride(0) + t_idx * d_qs.stride(1);
        let r_dqq = b_idx * dq_from_qk.stride(0) + t_idx * dq_from_qk.stride(1);
        let r_dvs = b_idx * d_vb_scaled.stride(0) + t_idx * d_vb_scaled.stride(1);
        let r_dq = b_idx * d_q_out.stride(0) + t_idx * d_q_out.stride(1);
        let r_dv = b_idx * d_v_out.stride(0) + t_idx * d_v_out.stride(1);
        #[unroll]
        for k in 0..4usize {
            let d_idx = d0 + k;
            if d_idx < hd {
                let q1 = f32::cast_from(d_qs[r_dqs + d_idx]);
                let q2 = f32::cast_from(dq_from_qk[r_dqq + d_idx]);
                let vv = f32::cast_from(d_vb_scaled[r_dvs + d_idx]);
                d_q_out[r_dq + d_idx] = (q1 * a_e + q2) * inv_scale;
                d_v_out[r_dv + d_idx] = vv * bt_s;
            }
        }
    }
}

/// Kernel 2J: Fused DeltaNet backward K gradient combine + unscale directly from `E` (4x unrolled!).
/// Storage buffers: 6 in + 1 out = 7 (<= 8). SMEM: 0 B.
#[cube(launch)]
fn dn_bwd_combine_k_kernel<E: Float>(
    d_kb_scaled: &Tensor<E>, // [bnc, cs, hd]
    d_kde: &Tensor<E>,       // [bnc, cs, hd]
    dk_from_kk: &Tensor<E>,  // [bnc, cs, hd]
    dk_from_qk: &Tensor<E>,  // [bnc, cs, hd]
    meta: &Tensor<f32>,      // [bnc, 3, cs] (row 1 = a_exp, row 2 = decay_end)
    btb: &Tensor<f32>,       // [bnc, cs]
    d_k_out: &mut Tensor<f32>,// [bnc, cs, hd]
    inv_scale: f32,
    #[define(E)] _dtype: ElemType,
) {
    let block_id = (CUBE_POS_Y as usize) * (CUBE_COUNT_X as usize) + (CUBE_POS_X as usize);
    let q_idx = block_id * 256usize + (UNIT_POS_X as usize);
    let bnc = d_kb_scaled.shape(0);
    let cs = d_kb_scaled.shape(1);
    let hd = d_kb_scaled.shape(2);
    let d_quads = (hd + 3usize) / 4usize;
    let total_q = bnc * cs * d_quads;
    if q_idx < total_q {
        let d0 = (q_idx % d_quads) * 4usize;
        let rem = q_idx / d_quads;
        let t_idx = rem % cs;
        let b_idx = rem / cs;
        let m_base = b_idx * meta.stride(0);
        let m_s1 = meta.stride(1);
        let bt_ae = btb[b_idx * btb.stride(0) + t_idx] * meta[m_base + m_s1 + t_idx];
        let de = meta[m_base + 2usize * m_s1 + t_idx];
        let r_k1 = b_idx * d_kb_scaled.stride(0) + t_idx * d_kb_scaled.stride(1);
        let r_k2 = b_idx * d_kde.stride(0) + t_idx * d_kde.stride(1);
        let r_k3 = b_idx * dk_from_kk.stride(0) + t_idx * dk_from_kk.stride(1);
        let r_k4 = b_idx * dk_from_qk.stride(0) + t_idx * dk_from_qk.stride(1);
        let r_dk = b_idx * d_k_out.stride(0) + t_idx * d_k_out.stride(1);
        #[unroll]
        for k in 0..4usize {
            let d_idx = d0 + k;
            if d_idx < hd {
                let k1 = f32::cast_from(d_kb_scaled[r_k1 + d_idx]);
                let k2 = f32::cast_from(d_kde[r_k2 + d_idx]);
                let k3 = f32::cast_from(dk_from_kk[r_k3 + d_idx]);
                let k4 = f32::cast_from(dk_from_qk[r_k4 + d_idx]);
                d_k_out[r_dk + d_idx] = (k1 * bt_ae + k2 * de + k3 + k4) * inv_scale;
            }
        }
    }
}

// ============================================================================
// Burn Fusion CustomOp Dispatch Wrappers (CUDA / ROCm / Vulkan / Metal) + CPU
// ============================================================================

fn dispatch_wy_prep_fwd(
    kk_raw: BurnTensor<3>,
    qk_raw: BurnTensor<3>,
    lab: BurnTensor<2>,
    btb: BurnTensor<2>,
) -> Option<(BurnTensor<3>, BurnTensor<3>, BurnTensor<3>)> {
    let [bnc, cs, _] = kk_raw.dims();
    if cs > MAX_CS {
        return None;
    }
    let e_dtype = kk_raw.dtype();

    let kk_ft = kk_raw.try_into_primitive::<Cube>().ok()?;
    let qk_ft = qk_raw.try_into_primitive::<Cube>().ok()?;
    let lab_ft = lab.try_into_primitive::<Cube>().ok()?;
    let btb_ft = btb.try_into_primitive::<Cube>().ok()?;

    let client = kk_ft.client.clone();
    let stream = StreamId::current();

    let kk_ir = kk_ft.into_ir();
    let qk_ir = qk_ft.into_ir();
    let lab_ir = lab_ft.into_ir();
    let btb_ir = btb_ft.into_ir();

    let inv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, cs]), e_dtype);
    let qko_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, cs]), e_dtype);
    let meta_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([bnc, 3, cs]),
        DType::F32,
    );

    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_wy_prep_fwd",
        &[kk_ir.clone(), qk_ir.clone(), lab_ir.clone(), btb_ir.clone()],
        &[inv_ir.clone(), qko_ir.clone(), meta_ir.clone()],
    ));

    let inv_id = inv_ir.id;
    let qko_id = qko_ir.id;
    let meta_id = meta_ir.id;

    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let kk_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&kk_ir));
            let qk_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qk_ir));
            let lab_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&lab_ir));
            let btb_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&btb_ir));

            let c_client = kk_c.client.clone();
            let c_dev = kk_c.device.clone();
            let dt = kk_c.dtype;

            let inv_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let qko_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let meta_c = empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bnc, 3, cs]), DType::F32);

            wy_prep_fwd_kernel::launch(
                &c_client,
                CubeCount::Static(bnc as u32, 1, 1),
                CubeDim::new_1d(64),
                kk_c.into_tensor_arg(),
                qk_c.into_tensor_arg(),
                lab_c.into_tensor_arg(),
                btb_c.into_tensor_arg(),
                inv_c.clone().into_tensor_arg(),
                qko_c.clone().into_tensor_arg(),
                meta_c.clone().into_tensor_arg(),
                dtype_to_storage_type(dt),
            );

            handles.register_float_tensor::<CubeBackend>(&inv_id, inv_c);
            handles.register_float_tensor::<CubeBackend>(&qko_id, qko_c);
            handles.register_float_tensor::<CubeBackend>(&meta_id, meta_c);
            Ok(())
        }),
    );

    let meta_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let qko_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let inv_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    Some((inv_t, qko_t, meta_t))
}

fn dispatch_dn_scan_fwd(
    w_all: BurnTensor<4>,
    u_all: BurnTensor<4>,
    kde: BurnTensor<4>,
    chunk_decay: BurnTensor<2>,
) -> Option<(BurnTensor<4>, BurnTensor<4>)> {
    let [bh, n_chunks, cs, hd] = w_all.dims();
    if cs > MAX_CS || hd > MAX_HD {
        return None;
    }
    let e_dtype = w_all.dtype();

    let w_ft = w_all.try_into_primitive::<Cube>().ok()?;
    let u_ft = u_all.try_into_primitive::<Cube>().ok()?;
    let kde_ft = kde.try_into_primitive::<Cube>().ok()?;
    let cd_ft = chunk_decay.try_into_primitive::<Cube>().ok()?;

    let client = w_ft.client.clone();
    let stream = StreamId::current();

    let w_ir = w_ft.into_ir();
    let u_ir = u_ft.into_ir();
    let kde_ir = kde_ft.into_ir();
    let cd_ir = cd_ft.into_ir();

    let hh_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([bh, n_chunks, hd, hd]),
        e_dtype,
    );
    let ua_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([bh, n_chunks, cs, hd]),
        e_dtype,
    );

    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_dn_scan_fwd",
        &[w_ir.clone(), u_ir.clone(), kde_ir.clone(), cd_ir.clone()],
        &[hh_ir.clone(), ua_ir.clone()],
    ));

    let hh_id = hh_ir.id;
    let ua_id = ua_ir.id;

    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
            let u_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&u_ir));
            let kde_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&kde_ir));
            let cd_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&cd_ir));

            let c_client = w_c.client.clone();
            let c_dev = w_c.device.clone();
            let dt = w_c.dtype;

            let hh_c = empty_packed_dtype(
                c_client.clone(),
                c_dev.clone(),
                Shape::new([bh, n_chunks, hd, hd]),
                dt,
            );
            let ua_c = empty_packed_dtype(
                c_client.clone(),
                c_dev,
                Shape::new([bh, n_chunks, cs, hd]),
                dt,
            );

            let v_tiles = ((hd + BV - 1) / BV) as u32;
            dn_scan_fwd_kernel::launch(
                &c_client,
                CubeCount::Static(bh as u32, v_tiles, 1),
                CubeDim::new_1d(128),
                w_c.into_tensor_arg(),
                u_c.into_tensor_arg(),
                kde_c.into_tensor_arg(),
                cd_c.into_tensor_arg(),
                hh_c.clone().into_tensor_arg(),
                ua_c.clone().into_tensor_arg(),
                dtype_to_storage_type(dt),
            );

            handles.register_float_tensor::<CubeBackend>(&hh_id, hh_c);
            handles.register_float_tensor::<CubeBackend>(&ua_id, ua_c);
            Ok(())
        }),
    );

    let ua_t = BurnTensor::<4>::from_primitive::<Cube>(outputs.pop().unwrap());
    let hh_t = BurnTensor::<4>::from_primitive::<Cube>(outputs.pop().unwrap());
    Some((hh_t, ua_t))
}

fn dispatch_dn_scan_bwd(
    w_all: BurnTensor<4>,
    kde: BurnTensor<4>,
    chunk_decay: BurnTensor<2>,
    d_h_from_o: BurnTensor<4>,
    d_u_adj_from_o: BurnTensor<4>,
) -> Option<(BurnTensor<4>, BurnTensor<4>)> {
    let [bh, n_chunks, cs, hd] = w_all.dims();
    if cs > MAX_CS || hd > MAX_HD {
        return None;
    }
    let e_dtype = w_all.dtype();

    let w_ft = w_all.try_into_primitive::<Cube>().ok()?;
    let kde_ft = kde.try_into_primitive::<Cube>().ok()?;
    let cd_ft = chunk_decay.try_into_primitive::<Cube>().ok()?;
    let dh_ft = d_h_from_o.try_into_primitive::<Cube>().ok()?;
    let du_ft = d_u_adj_from_o.try_into_primitive::<Cube>().ok()?;

    let client = w_ft.client.clone();
    let stream = StreamId::current();

    let w_ir = w_ft.into_ir();
    let kde_ir = kde_ft.into_ir();
    let cd_ir = cd_ft.into_ir();
    let dh_ir = dh_ft.into_ir();
    let du_ir = du_ft.into_ir();

    let dhn_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([bh, n_chunks, hd, hd]),
        e_dtype,
    );
    let dua_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([bh, n_chunks, cs, hd]),
        e_dtype,
    );

    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_dn_scan_bwd",
        &[
            w_ir.clone(),
            kde_ir.clone(),
            cd_ir.clone(),
            dh_ir.clone(),
            du_ir.clone(),
        ],
        &[dhn_ir.clone(), dua_ir.clone()],
    ));

    let dhn_id = dhn_ir.id;
    let dua_id = dua_ir.id;

    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let w_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&w_ir));
            let kde_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&kde_ir));
            let cd_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&cd_ir));
            let dh_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dh_ir));
            let du_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&du_ir));

            let c_client = w_c.client.clone();
            let c_dev = w_c.device.clone();
            let dt = w_c.dtype;

            let dhn_c = empty_packed_dtype(
                c_client.clone(),
                c_dev.clone(),
                Shape::new([bh, n_chunks, hd, hd]),
                dt,
            );
            let dua_c = empty_packed_dtype(
                c_client.clone(),
                c_dev,
                Shape::new([bh, n_chunks, cs, hd]),
                dt,
            );

            let v_tiles = ((hd + BV - 1) / BV) as u32;
            dn_scan_bwd_kernel::launch(
                &c_client,
                CubeCount::Static(bh as u32, v_tiles, 1),
                CubeDim::new_1d(128),
                w_c.into_tensor_arg(),
                kde_c.into_tensor_arg(),
                cd_c.into_tensor_arg(),
                dh_c.into_tensor_arg(),
                du_c.into_tensor_arg(),
                dhn_c.clone().into_tensor_arg(),
                dua_c.clone().into_tensor_arg(),
                dtype_to_storage_type(dt),
            );

            handles.register_float_tensor::<CubeBackend>(&dhn_id, dhn_c);
            handles.register_float_tensor::<CubeBackend>(&dua_id, dua_c);
            Ok(())
        }),
    );

    let dua_t = BurnTensor::<4>::from_primitive::<Cube>(outputs.pop().unwrap());
    let dhn_t = BurnTensor::<4>::from_primitive::<Cube>(outputs.pop().unwrap());
    Some((dhn_t, dua_t))
}

fn dispatch_wy_prep_bwd(
    kk_raw: BurnTensor<3>,
    qk_raw: BurnTensor<3>,
    d_l_mat: BurnTensor<3>,
    d_qk_causal: BurnTensor<3>,
    vecs_in: BurnTensor<3>,
    inv_scale: f32,
) -> Option<(BurnTensor<3>, BurnTensor<3>, BurnTensor<3>)> {
    let [bnc, cs, _] = kk_raw.dims();
    if cs > MAX_CS {
        return None;
    }
    let e_dtype = kk_raw.dtype();

    let kk_ft = kk_raw.try_into_primitive::<Cube>().ok()?;
    let qk_ft = qk_raw.try_into_primitive::<Cube>().ok()?;
    let dl_ft = d_l_mat.try_into_primitive::<Cube>().ok()?;
    let dqk_ft = d_qk_causal.try_into_primitive::<Cube>().ok()?;
    let vecs_ft = vecs_in.try_into_primitive::<Cube>().ok()?;

    let client = kk_ft.client.clone();
    let stream = StreamId::current();

    let kk_ir = kk_ft.into_ir();
    let qk_ir = qk_ft.into_ir();
    let dl_ir = dl_ft.into_ir();
    let dqk_ir = dqk_ft.into_ir();
    let vecs_ir = vecs_ft.into_ir();

    let dkk_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, cs]), e_dtype);
    let dqkr_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, cs]), e_dtype);
    let dvecs_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([bnc, 2, cs]),
        DType::F32,
    );

    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_wy_prep_bwd",
        &[
            kk_ir.clone(),
            qk_ir.clone(),
            dl_ir.clone(),
            dqk_ir.clone(),
            vecs_ir.clone(),
        ],
        &[dkk_ir.clone(), dqkr_ir.clone(), dvecs_ir.clone()],
    ));

    let dkk_id = dkk_ir.id;
    let dqkr_id = dqkr_ir.id;
    let dvecs_id = dvecs_ir.id;

    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let kk_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&kk_ir));
            let qk_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&qk_ir));
            let dl_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dl_ir));
            let dqk_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dqk_ir));
            let vecs_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&vecs_ir));

            let c_client = kk_c.client.clone();
            let c_dev = kk_c.device.clone();
            let dt = kk_c.dtype;

            let dkk_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let dqkr_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let dvecs_c = empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bnc, 2, cs]), DType::F32);

            wy_prep_bwd_kernel::launch(
                &c_client,
                CubeCount::Static(bnc as u32, 1, 1),
                CubeDim::new_1d(64),
                kk_c.into_tensor_arg(),
                qk_c.into_tensor_arg(),
                dl_c.into_tensor_arg(),
                dqk_c.into_tensor_arg(),
                vecs_c.into_tensor_arg(),
                dkk_c.clone().into_tensor_arg(),
                dqkr_c.clone().into_tensor_arg(),
                dvecs_c.clone().into_tensor_arg(),
                inv_scale,
                dtype_to_storage_type(dt),
            );

            handles.register_float_tensor::<CubeBackend>(&dkk_id, dkk_c);
            handles.register_float_tensor::<CubeBackend>(&dqkr_id, dqkr_c);
            handles.register_float_tensor::<CubeBackend>(&dvecs_id, dvecs_c);
            Ok(())
        }),
    );

    let dvecs_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let dqkr_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let dkk_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    Some((dkk_t, dqkr_t, dvecs_t))
}

// ============================================================================
// Exact CPU Fallbacks (for Burn Flex CPU parity & unsupported shapes)
// ============================================================================

fn dispatch_dn_bwd_dots(
    qb_c: BurnTensor<3>,
    kb_c: BurnTensor<3>,
    vb_c: BurnTensor<3>,
    d_kb_s: BurnTensor<3>,
    d_vb_s: BurnTensor<3>,
    d_qs: BurnTensor<3>,
    d_kde: BurnTensor<3>,
) -> Option<BurnTensor<3>> {
    let [bnc, cs, hd] = qb_c.dims();
    if hd > MAX_HD {
        return None;
    }
    let dt = qb_c.dtype();
    let (q_ft, k_ft, v_ft, dkbs_ft, dvbs_ft, dqs_ft, dkde_ft) = (
        qb_c.try_into_primitive::<Cube>().ok()?,
        kb_c.try_into_primitive::<Cube>().ok()?,
        vb_c.try_into_primitive::<Cube>().ok()?,
        d_kb_s.try_into_primitive::<Cube>().ok()?,
        d_vb_s.try_into_primitive::<Cube>().ok()?,
        d_qs.try_into_primitive::<Cube>().ok()?,
        d_kde.try_into_primitive::<Cube>().ok()?,
    );
    let client = q_ft.client.clone();
    let stream = StreamId::current();
    let (q_ir, k_ir, v_ir, dkbs_ir, dvbs_ir, dqs_ir, dkde_ir) = (
        q_ft.into_ir(),
        k_ft.into_ir(),
        v_ft.into_ir(),
        dkbs_ft.into_ir(),
        dvbs_ft.into_ir(),
        dqs_ft.into_ir(),
        dkde_ft.into_ir(),
    );
    let out_ir =
        TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, 4, cs]), DType::F32);
    let out_id = out_ir.id;
    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_dn_bwd_dots",
        &[
            q_ir.clone(),
            k_ir.clone(),
            v_ir.clone(),
            dkbs_ir.clone(),
            dvbs_ir.clone(),
            dqs_ir.clone(),
            dkde_ir.clone(),
        ],
        &[out_ir],
    ));
    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let q_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&q_ir));
            let k_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&k_ir));
            let v_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&v_ir));
            let dkbs_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dkbs_ir));
            let dvbs_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dvbs_ir));
            let dqs_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dqs_ir));
            let dkde_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dkde_ir));
            let c_client = q_ct.client.clone();
            let c_dev = q_ct.device.clone();

            let out_c = empty_packed_dtype(
                c_client.clone(),
                c_dev,
                Shape::new([bnc, 4, cs]),
                DType::F32,
            );
            let total = bnc * cs;
            let gx = total.min(32768);
            let gy = (total + gx - 1) / gx;
            dn_bwd_dots_kernel::launch(
                &c_client,
                CubeCount::Static(gx as u32, gy as u32, 1),
                CubeDim::new_1d(128),
                q_ct.into_tensor_arg(),
                k_ct.into_tensor_arg(),
                v_ct.into_tensor_arg(),
                dkbs_ct.into_tensor_arg(),
                dvbs_ct.into_tensor_arg(),
                dqs_ct.into_tensor_arg(),
                dkde_ct.into_tensor_arg(),
                out_c.clone().into_tensor_arg(),
                dtype_to_storage_type(dt),
            );
            handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
            Ok(())
        }),
    );
    Some(BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap()))
}

fn dispatch_dn_bwd_cd_dot(
    h_hist: BurnTensor<3>,
    d_h_next: BurnTensor<3>,
    chunk_decay: BurnTensor<1>,
    cs: usize,
) -> Option<BurnTensor<3>> {
    let [bnc, _, _] = h_hist.dims();
    let dt = h_hist.dtype();
    let (h_ft, dh_ft, cd_ft) = (
        h_hist.try_into_primitive::<Cube>().ok()?,
        d_h_next.try_into_primitive::<Cube>().ok()?,
        chunk_decay.try_into_primitive::<Cube>().ok()?,
    );
    let client = h_ft.client.clone();
    let stream = StreamId::current();
    let (h_ir, dh_ir, cd_ir) = (h_ft.into_ir(), dh_ft.into_ir(), cd_ft.into_ir());
    let out_ir =
        TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, 1, cs]), DType::F32);
    let out_id = out_ir.id;
    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_dn_bwd_cd_dot",
        &[h_ir.clone(), dh_ir.clone(), cd_ir.clone()],
        &[out_ir],
    ));
    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let h_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&h_ir));
            let dh_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dh_ir));
            let cd_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&cd_ir));
            let c_client = h_ct.client.clone();
            let c_dev = h_ct.device.clone();

            let out_c = empty_packed_dtype(
                c_client.clone(),
                c_dev,
                Shape::new([bnc, 1, cs]),
                DType::F32,
            );
            dn_bwd_cd_dot_kernel::launch(
                &c_client,
                CubeCount::Static(bnc as u32, 1, 1),
                CubeDim::new_1d(256),
                h_ct.into_tensor_arg(),
                dh_ct.into_tensor_arg(),
                cd_ct.into_tensor_arg(),
                out_c.clone().into_tensor_arg(),
                dtype_to_storage_type(dt),
            );
            handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
            Ok(())
        }),
    );
    Some(BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap()))
}

#[inline]
fn grid_2d_dn(blocks: usize) -> CubeCount {
    let b = blocks.max(1);
    let gx = b.min(32768);
    let gy = (b + gx - 1) / gx;
    CubeCount::Static(gx as u32, gy as u32, 1)
}

fn dispatch_dn_wy_scale_fwd(
    qb_c: BurnTensor<3>,
    kb_c: BurnTensor<3>,
    vb_c: BurnTensor<3>,
    meta: BurnTensor<3>,
    btb: BurnTensor<2>,
) -> Option<(BurnTensor<3>, BurnTensor<3>, BurnTensor<3>, BurnTensor<3>)> {
    let [bnc, cs, hd] = kb_c.dims();
    let dt = kb_c.dtype();
    let (q_ft, k_ft, v_ft, m_ft, b_ft) = (
        qb_c.try_into_primitive::<Cube>().ok()?,
        kb_c.try_into_primitive::<Cube>().ok()?,
        vb_c.try_into_primitive::<Cube>().ok()?,
        meta.try_into_primitive::<Cube>().ok()?,
        btb.try_into_primitive::<Cube>().ok()?,
    );
    let client = k_ft.client.clone();
    let stream = StreamId::current();
    let (q_ir, k_ir, v_ir, m_ir, b_ir) = (
        q_ft.into_ir(),
        k_ft.into_ir(),
        v_ft.into_ir(),
        m_ft.into_ir(),
        b_ft.into_ir(),
    );
    let ks_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), dt);
    let vs_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), dt);
    let qs_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), dt);
    let kd_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), dt);
    let (ks_id, vs_id, qs_id, kd_id) = (ks_ir.id, vs_ir.id, qs_ir.id, kd_ir.id);
    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_dn_wy_scale_fwd",
        &[
            q_ir.clone(),
            k_ir.clone(),
            v_ir.clone(),
            m_ir.clone(),
            b_ir.clone(),
        ],
        &[ks_ir, vs_ir, qs_ir, kd_ir],
    ));
    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let q_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&q_ir));
            let k_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&k_ir));
            let v_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&v_ir));
            let m_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&m_ir));
            let b_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&b_ir));
            let c_client = k_ct.client.clone();
            let c_dev = k_ct.device.clone();

            let ks_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, hd]), dt);
            let vs_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, hd]), dt);
            let qs_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, hd]), dt);
            let kd_c = empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bnc, cs, hd]), dt);

            let d_quads = (hd + 3) / 4;
            let blocks = (bnc * cs * d_quads + 255) / 256;
            let st = dtype_to_storage_type(dt);
            dn_wy_scale_kb_kernel::launch(
                &c_client,
                grid_2d_dn(blocks),
                CubeDim::new_1d(256),
                k_ct.into_tensor_arg(),
                m_ct.clone().into_tensor_arg(),
                b_ct.clone().into_tensor_arg(),
                ks_c.clone().into_tensor_arg(),
                kd_c.clone().into_tensor_arg(),
                st,
            );
            dn_wy_scale_qv_kernel::launch(
                &c_client,
                grid_2d_dn(blocks),
                CubeDim::new_1d(256),
                q_ct.into_tensor_arg(),
                v_ct.into_tensor_arg(),
                m_ct.into_tensor_arg(),
                b_ct.into_tensor_arg(),
                qs_c.clone().into_tensor_arg(),
                vs_c.clone().into_tensor_arg(),
                st,
            );
            handles.register_float_tensor::<CubeBackend>(&ks_id, ks_c);
            handles.register_float_tensor::<CubeBackend>(&vs_id, vs_c);
            handles.register_float_tensor::<CubeBackend>(&qs_id, qs_c);
            handles.register_float_tensor::<CubeBackend>(&kd_id, kd_c);
            Ok(())
        }),
    );
    let kd_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let qs_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let vs_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let ks_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    Some((ks_t, vs_t, qs_t, kd_t))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_dn_bwd_combine_qkv(
    d_qs: BurnTensor<3>,
    dq_from_qk: BurnTensor<3>,
    d_vb_scaled: BurnTensor<3>,
    d_kb_scaled: BurnTensor<3>,
    d_kde: BurnTensor<3>,
    dk_from_kk: BurnTensor<3>,
    dk_from_qk: BurnTensor<3>,
    meta: BurnTensor<3>,
    btb: BurnTensor<2>,
    inv_scale: f32,
) -> Option<(BurnTensor<3>, BurnTensor<3>, BurnTensor<3>)> {
    let [bnc, cs, hd] = d_qs.dims();
    let dt = d_qs.dtype();
    let (dqs_ft, dqqk_ft, dvbs_ft, dkbs_ft, dkde_ft, dkkk_ft, dkqk_ft, m_ft, bt_ft) = (
        d_qs.try_into_primitive::<Cube>().ok()?,
        dq_from_qk.try_into_primitive::<Cube>().ok()?,
        d_vb_scaled.try_into_primitive::<Cube>().ok()?,
        d_kb_scaled.try_into_primitive::<Cube>().ok()?,
        d_kde.try_into_primitive::<Cube>().ok()?,
        dk_from_kk.try_into_primitive::<Cube>().ok()?,
        dk_from_qk.try_into_primitive::<Cube>().ok()?,
        meta.try_into_primitive::<Cube>().ok()?,
        btb.try_into_primitive::<Cube>().ok()?,
    );
    let client = dqs_ft.client.clone();
    let stream = StreamId::current();
    let (dqs_ir, dqqk_ir, dvbs_ir, dkbs_ir, dkde_ir, dkkk_ir, dkqk_ir, m_ir, bt_ir) = (
        dqs_ft.into_ir(),
        dqqk_ft.into_ir(),
        dvbs_ft.into_ir(),
        dkbs_ft.into_ir(),
        dkde_ft.into_ir(),
        dkkk_ft.into_ir(),
        dkqk_ft.into_ir(),
        m_ft.into_ir(),
        bt_ft.into_ir(),
    );
    let dq_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), DType::F32);
    let dk_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), DType::F32);
    let dv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([bnc, cs, hd]), DType::F32);
    let (dq_id, dk_id, dv_id) = (dq_ir.id, dk_ir.id, dv_ir.id);
    let op_ir = OperationIr::Custom(CustomOpIr::new(
        "cg_dn_bwd_combine_qkv",
        &[
            dqs_ir.clone(),
            dqqk_ir.clone(),
            dvbs_ir.clone(),
            dkbs_ir.clone(),
            dkde_ir.clone(),
            dkkk_ir.clone(),
            dkqk_ir.clone(),
            m_ir.clone(),
            bt_ir.clone(),
        ],
        &[dq_ir, dk_ir, dv_ir],
    ));
    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let dqs_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dqs_ir));
            let dqqk_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dqqk_ir));
            let dvbs_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dvbs_ir));
            let dkbs_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dkbs_ir));
            let dkde_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dkde_ir));
            let dkkk_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dkkk_ir));
            let dkqk_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&dkqk_ir));
            let m_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&m_ir));
            let bt_ct = into_contiguous(handles.get_float_tensor::<CubeBackend>(&bt_ir));
            let c_client = dqs_ct.client.clone();
            let c_dev = dqs_ct.device.clone();

            let dq_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, hd]), DType::F32);
            let dk_c = empty_packed_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, hd]), DType::F32);
            let dv_c = empty_packed_dtype(c_client.clone(), c_dev, Shape::new([bnc, cs, hd]), DType::F32);

            let d_quads = (hd + 3) / 4;
            let blocks = (bnc * cs * d_quads + 255) / 256;
            let st = dtype_to_storage_type(dt);
            dn_bwd_combine_qv_kernel::launch(
                &c_client,
                grid_2d_dn(blocks),
                CubeDim::new_1d(256),
                dqs_ct.into_tensor_arg(),
                dqqk_ct.into_tensor_arg(),
                dvbs_ct.into_tensor_arg(),
                m_ct.clone().into_tensor_arg(),
                bt_ct.clone().into_tensor_arg(),
                dq_c.clone().into_tensor_arg(),
                dv_c.clone().into_tensor_arg(),
                inv_scale,
                st,
            );
            dn_bwd_combine_k_kernel::launch(
                &c_client,
                grid_2d_dn(blocks),
                CubeDim::new_1d(256),
                dkbs_ct.into_tensor_arg(),
                dkde_ct.into_tensor_arg(),
                dkkk_ct.into_tensor_arg(),
                dkqk_ct.into_tensor_arg(),
                m_ct.into_tensor_arg(),
                bt_ct.into_tensor_arg(),
                dk_c.clone().into_tensor_arg(),
                inv_scale,
                st,
            );
            handles.register_float_tensor::<CubeBackend>(&dq_id, dq_c);
            handles.register_float_tensor::<CubeBackend>(&dk_id, dk_c);
            handles.register_float_tensor::<CubeBackend>(&dv_id, dv_c);
            Ok(())
        }),
    );
    let dv_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let dk_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    let dq_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
    Some((dq_t, dk_t, dv_t))
}

fn cpu_wy_prep_fwd(
    kk_raw: BurnTensor<3>,
    qk_raw: BurnTensor<3>,
    lab: BurnTensor<2>,
    btb: BurnTensor<2>,
    compute_dtype: DType,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    let [bnc, cs, _] = kk_raw.dims();
    let dev = kk_raw.device();

    let mut causal_v = vec![0.0_f32; cs * cs];
    let mut strict_v = vec![0.0_f32; cs * cs];
    let mut eye_v = vec![0.0_f32; cs * cs];
    for r in 0..cs {
        for c in 0..cs {
            if r >= c { causal_v[r * cs + c] = 1.0; }
            if r > c { strict_v[r * cs + c] = 1.0; }
            if r == c { eye_v[r * cs + c] = 1.0; }
        }
    }
    let causal = BurnTensor::<3>::from_data(burn::tensor::TensorData::new(causal_v, [1, cs, cs]), &dev);
    let strict = BurnTensor::<3>::from_data(burn::tensor::TensorData::new(strict_v, [1, cs, cs]), &dev);
    let eye = BurnTensor::<3>::from_data(burn::tensor::TensorData::new(eye_v, [1, cs, cs]), &dev);

    let cum = causal.clone().repeat_dim(0, bnc).matmul(lab.reshape([bnc, cs, 1])); // [bnc, cs, 1]
    let decay = cum
        .clone()
        .sub(cum.clone().swap_dims(1, 2))
        .clamp(-20.0, 20.0)
        .exp();
    let kk32 = cast_to(kk_raw, DType::F32);
    let qk32 = cast_to(qk_raw, DType::F32);
    let neg_l = kk32
        .mul(strict)
        .mul(decay.clone())
        .mul(btb.reshape([bnc, cs, 1]))
        .neg();

    let mut inv = eye.repeat_dim(0, bnc);
    let mut width = 1usize;
    while width < cs {
        let links: Vec<f32> = (0..cs * cs)
            .map(|i| {
                let r = (i / cs) / width;
                let c = (i % cs) / width;
                if r % 2 == 1 && c + 1 == r { 1.0 } else { 0.0 }
            })
            .collect();
        let link = BurnTensor::<3>::from_data(burn::tensor::TensorData::new(links, [1, cs, cs]), &dev);
        let off = neg_l.clone().mul(link);
        let upd = if width == 1 {
            off
        } else {
            inv.clone().matmul(off).matmul(inv.clone())
        };
        inv = inv.add(upd);
        width *= 2;
    }

    let qk_causal = qk32.mul(causal).mul(decay);
    let a_exp = cum.clone().exp();
    let g_end = cum.clone().narrow(1, cs - 1, 1);
    let decay_end = g_end.sub(cum.clone()).clamp(-20.0, 20.0).exp();

    let meta = BurnTensor::cat(
        vec![
            cum.reshape([bnc, 1, cs]),
            a_exp.reshape([bnc, 1, cs]),
            decay_end.reshape([bnc, 1, cs]),
        ],
        1,
    );
    (cast_to(inv, compute_dtype), cast_to(qk_causal, compute_dtype), meta)
}

fn cpu_dn_scan_fwd(
    w_all: BurnTensor<4>,
    u_all: BurnTensor<4>,
    kde: BurnTensor<4>,
    chunk_decay: BurnTensor<2>,
    compute_dtype: DType,
) -> (BurnTensor<4>, BurnTensor<4>) {
    let [bh, n_chunks, cs, hd] = w_all.dims();
    let dev = w_all.device();
    let mut state = BurnTensor::<3>::zeros([bh, hd, hd], &dev);
    let mut hh_list = Vec::with_capacity(n_chunks);
    let mut ua_list = Vec::with_capacity(n_chunks);

    for c in 0..n_chunks {
        hh_list.push(cast_to(state.clone(), compute_dtype).reshape([bh, 1, hd, hd]));
        let w_c = cast_to(w_all.clone().narrow(1, c, 1).reshape([bh, cs, hd]), DType::F32);
        let u_c = cast_to(u_all.clone().narrow(1, c, 1).reshape([bh, cs, hd]), DType::F32);
        let kde_c = cast_to(kde.clone().narrow(1, c, 1).reshape([bh, cs, hd]), DType::F32);
        let cd_c = chunk_decay.clone().narrow(1, c, 1).reshape([bh, 1, 1]);

        let u_adj = u_c.sub(w_c.matmul(state.clone()));
        ua_list.push(cast_to(u_adj.clone(), compute_dtype).reshape([bh, 1, cs, hd]));
        state = state.mul(cd_c).add(kde_c.swap_dims(1, 2).matmul(u_adj));
    }
    (BurnTensor::cat(hh_list, 1), BurnTensor::cat(ua_list, 1))
}

fn cpu_dn_scan_bwd(
    w_all: BurnTensor<4>,
    kde: BurnTensor<4>,
    chunk_decay: BurnTensor<2>,
    d_h_from_o: BurnTensor<4>,
    d_u_adj_from_o: BurnTensor<4>,
    compute_dtype: DType,
) -> (BurnTensor<4>, BurnTensor<4>) {
    let [bh, n_chunks, cs, hd] = w_all.dims();
    let dev = w_all.device();
    let mut dh = BurnTensor::<3>::zeros([bh, hd, hd], &dev);
    let mut dhn_list: Vec<Option<BurnTensor<4>>> = vec![None; n_chunks];
    let mut dua_list: Vec<Option<BurnTensor<4>>> = vec![None; n_chunks];

    for c in (0..n_chunks).rev() {
        dhn_list[c] = Some(cast_to(dh.clone(), compute_dtype).reshape([bh, 1, hd, hd]));
        let w_c = cast_to(w_all.clone().narrow(1, c, 1).reshape([bh, cs, hd]), DType::F32);
        let kde_c = cast_to(kde.clone().narrow(1, c, 1).reshape([bh, cs, hd]), DType::F32);
        let cd_c = chunk_decay.clone().narrow(1, c, 1).reshape([bh, 1, 1]);
        let dh_o = cast_to(d_h_from_o.clone().narrow(1, c, 1).reshape([bh, hd, hd]), DType::F32);
        let du_o = cast_to(
            d_u_adj_from_o.clone().narrow(1, c, 1).reshape([bh, cs, hd]),
            DType::F32,
        );

        let d_u_adj = du_o.add(kde_c.matmul(dh.clone()));
        dua_list[c] = Some(cast_to(d_u_adj.clone(), compute_dtype).reshape([bh, 1, cs, hd]));
        dh = dh_o.add(dh.mul(cd_c)).sub(w_c.swap_dims(1, 2).matmul(d_u_adj));
    }

    let dhn = BurnTensor::cat(dhn_list.into_iter().map(|x| x.unwrap()).collect(), 1);
    let dua = BurnTensor::cat(dua_list.into_iter().map(|x| x.unwrap()).collect(), 1);
    (dhn, dua)
}

fn cpu_wy_prep_bwd(
    kk_raw: BurnTensor<3>,
    qk_raw: BurnTensor<3>,
    d_l_mat: BurnTensor<3>,
    d_qk_causal: BurnTensor<3>,
    vecs_in: BurnTensor<3>,
    compute_dtype: DType,
    inv_scale: f32,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    let [bnc, cs, _] = kk_raw.dims();
    let dev = kk_raw.device();

    let kk_v: Vec<f32> = cast_to(kk_raw, DType::F32).into_data().try_into_vec().unwrap();
    let qk_v: Vec<f32> = cast_to(qk_raw, DType::F32).into_data().try_into_vec().unwrap();
    let dl_v: Vec<f32> = cast_to(d_l_mat, DType::F32).into_data().try_into_vec().unwrap();
    let dqk_v: Vec<f32> = cast_to(d_qk_causal, DType::F32).into_data().try_into_vec().unwrap();
    let vecs_v: Vec<f32> = vecs_in.into_data().try_into_vec().unwrap();

    let mut d_kk = vec![0.0_f32; bnc * cs * cs];
    let mut d_qk = vec![0.0_f32; bnc * cs * cs];
    let mut d_vecs = vec![0.0_f32; bnc * 2 * cs];

    for b in 0..bnc {
        let mb = b * cs * cs;
        let vb = b * 9 * cs;
        let ob = b * 2 * cs;
        let cum = &vecs_v[vb..vb + cs];
        let a_exp = &vecs_v[vb + cs..vb + 2 * cs];
        let decay_end = &vecs_v[vb + 2 * cs..vb + 3 * cs];
        let btb = &vecs_v[vb + 3 * cs..vb + 4 * cs];
        let dkbs = &vecs_v[vb + 4 * cs..vb + 5 * cs];
        let dvbs = &vecs_v[vb + 5 * cs..vb + 6 * cs];
        let dqs = &vecs_v[vb + 6 * cs..vb + 7 * cs];
        let dkde = &vecs_v[vb + 7 * cs..vb + 8 * cs];
        let d_cd_term = vecs_v[vb + 8 * cs];

        let mut d_cum = vec![0.0_f32; cs];
        for i in 0..cs {
            let mut db_l = 0.0_f32;
            for j in 0..=i {
                let idx = mb + i * cs + j;
                let diff = cum[i] - cum[j];
                let dec = diff.clamp(-20.0, 20.0).exp();
                let in_c = if diff > -20.0 && diff < 20.0 { 1.0_f32 } else { 0.0_f32 };
                let mut g_dec = 0.0_f32;
                if i > j {
                    let dl_dec = (-dl_v[idx]) * dec;
                    let dkk_v = dl_dec * btb[i];
                    d_kk[idx] = dkk_v;
                    d_kk[mb + j * cs + i] = dkk_v;
                    db_l += dl_dec * kk_v[idx];
                    g_dec += dl_dec * kk_v[idx] * btb[i] * in_c;
                }
                let dqk_dec = dqk_v[idx] * dec;
                d_qk[idx] = dqk_dec;
                g_dec += dqk_dec * qk_v[idx] * in_c;
                d_cum[i] += g_dec;
                d_cum[j] -= g_dec;
            }
            d_vecs[ob + cs + i] = (db_l + dkbs[i] * a_exp[i] + dvbs[i]) * inv_scale;
            let de_diff = cum[cs - 1] - cum[i];
            let de_in = if de_diff > -20.0 && de_diff < 20.0 { 1.0_f32 } else { 0.0_f32 };
            let g_de = dkde[i] * decay_end[i] * de_in;
            d_cum[cs - 1] += g_de;
            d_cum[i] -= g_de;
            d_cum[i] += (dkbs[i] * btb[i] + dqs[i]) * a_exp[i];
        }
        d_cum[cs - 1] += d_cd_term;
        let mut suf = 0.0_f32;
        for i in (0..cs).rev() {
            suf += d_cum[i];
            d_vecs[ob + i] = suf * inv_scale;
        }
    }

    let d_kk_t = cast_to(
        BurnTensor::<3>::from_data(burn::tensor::TensorData::new(d_kk, [bnc, cs, cs]), &dev),
        compute_dtype,
    );
    let d_qk_t = cast_to(
        BurnTensor::<3>::from_data(burn::tensor::TensorData::new(d_qk, [bnc, cs, cs]), &dev),
        compute_dtype,
    );
    let d_vecs_t = BurnTensor::<3>::from_data(burn::tensor::TensorData::new(d_vecs, [bnc, 2, cs]), &dev);
    (d_kk_t, d_qk_t, d_vecs_t)
}

// ============================================================================
// Public Fused Forward + Backward API (ZERO Burn Autodiff!)
// ============================================================================

#[inline]
fn cast_to<const D: usize>(t: BurnTensor<D>, dtype: DType) -> BurnTensor<D> {
    if t.dtype() == dtype { t } else { t.cast(dtype) }
}

fn pad_time_inner(x: BurnTensor<3>, pad: usize) -> BurnTensor<3> {
    if pad == 0 {
        return x;
    }
    let [bh, _t, c] = x.dims();
    let z = BurnTensor::<3>::zeros([bh, pad, c], &x.device());
    let z = cast_to(z, x.dtype());
    BurnTensor::cat(vec![x, z], 1)
}

/// Returns the effective internal WY/scan compute dtype for DeltaNet.
/// 7-bit BF16 mantissa perturbs the WY Householder contraction `(I - K^T (I+L)^{-1} K)` over
/// long sequences (`cs=64`), whereas 10-bit F16 has 8x higher mantissa precision AND executes
/// all ~20 batched DeltaNet GEMMs on hardware WMMA/Tensor Cores. Set `CG_DN_WY_F32=1` for F32.
#[inline]
pub fn deltanet_wy_dtype(compute_dtype: DType) -> DType {
    if compute_dtype == DType::BF16 {
        static FORCE_F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_f32 = *FORCE_F32.get_or_init(|| {
            matches!(
                std::env::var("CG_DN_WY_F32").ok().as_deref().map(str::trim),
                Some("1" | "true" | "TRUE" | "yes" | "on")
            )
        });
        if force_f32 { DType::F32 } else { DType::F16 }
    } else {
        compute_dtype
    }
}

/// Returns the mathematically exact F16 anti-underflow backward scale factor for DeltaNet.
#[inline]
pub fn deltanet_bwd_scale(wy_dtype: DType, loss_scale: f32) -> f32 {
    if wy_dtype == DType::F16 {
        (64.0_f32 / loss_scale.max(1.0).sqrt()).clamp(1.0_f32, 64.0_f32)
    } else {
        1.0_f32
    }
}

/// Fused Chunkwise Gated DeltaNet Forward (NO Burn autodiff!).
/// Accepts `q, k, v` already in `deltanet_wy_dtype(compute_dtype)` (zero-cast fast path!) or FP32.
/// Returns `(y [bh, T, H] in wy_dtype, optional DeltaNetSaved for backward)`.
#[allow(clippy::too_many_arguments)]
pub fn fused_chunkwise_wy_fwd(
    q: BurnTensor<3>,
    k: BurnTensor<3>,
    v: BurnTensor<3>,
    log_a: BurnTensor<3>,
    beta: BurnTensor<3>,
    chunk_size: usize,
    compute_dtype: DType,
    save_for_bwd: bool,
) -> (BurnTensor<3>, Option<DeltaNetSaved>) {
    let [bh, t, hd] = q.dims();
    let cs = chunk_size.clamp(16, MAX_CS).min(t);
    let pad = (cs - (t % cs)) % cs;
    let t_pad = t + pad;
    let n_chunks = t_pad / cs;
    let bnc = bh * n_chunks;

    let q_p = pad_time_inner(q, pad);
    let k_p = pad_time_inner(k, pad);
    let v_p = pad_time_inner(v, pad);
    let la_p = pad_time_inner(log_a, pad);
    let bt_p = pad_time_inner(beta, pad);

    let qb_in = q_p.reshape([bnc, cs, hd]);
    let kb_in = k_p.reshape([bnc, cs, hd]);
    let vb_in = v_p.reshape([bnc, cs, hd]);
    let lab = cast_to(la_p.reshape([bnc, cs]), DType::F32);
    let btb = cast_to(bt_p.reshape([bnc, cs]), DType::F32);

    let wy_dtype = deltanet_wy_dtype(compute_dtype);
    let qb_c = cast_to(qb_in, wy_dtype);
    let kb_c = cast_to(kb_in, wy_dtype);
    let vb_c = cast_to(vb_in, wy_dtype);

    // 1. Batched Tensor-Core GEMMs for intra-chunk K@K^T and Q@K^T (1 op, shared K^T!)
    let (kk_raw, qk_raw) = fast_matmul_3d_pair_shared_b(kb_c.clone(), qb_c.clone(), kb_c.clone(), true);

    // 2. Kernel 2A: Fused cumsum + decay + causal QK + forward-substitution (I + L)^{-1}
    let (inv, qk_causal, meta) = dispatch_wy_prep_fwd(
        kk_raw.clone(),
        qk_raw.clone(),
        lab.clone(),
        btb.clone(),
    )
    .unwrap_or_else(|| {
        cpu_wy_prep_fwd(
            kk_raw.clone(),
            qk_raw.clone(),
            lab,
            btb.clone(),
            wy_dtype,
        )
    });

    let chunk_decay = meta
        .clone()
        .narrow(1, 1, 1)
        .narrow(2, cs - 1, 1)
        .reshape([bh, n_chunks]);

    // 3. Fused scale inputs (2 kernels replacing 10 Burn ops + 4 FP32 casts!) + 2 WY GEMMs
    let (kb_scaled, vb_scaled, q_scaled, kde) = dispatch_dn_wy_scale_fwd(
        qb_c.clone(),
        kb_c.clone(),
        vb_c.clone(),
        meta.clone(),
        btb.clone(),
    )
    .unwrap_or_else(|| {
        let a_exp = meta.clone().narrow(1, 1, 1).reshape([bnc, cs]);
        let decay_end = meta.clone().narrow(1, 2, 1).reshape([bnc, cs]);
        let qb_f32 = cast_to(qb_c.clone(), DType::F32);
        let kb_f32 = cast_to(kb_c.clone(), DType::F32);
        let vb_f32 = cast_to(vb_c.clone(), DType::F32);
        let a_exp_3 = a_exp.reshape([bnc, cs, 1]);
        let btb_3 = btb.clone().reshape([bnc, cs, 1]);
        let de_3 = decay_end.reshape([bnc, cs, 1]);
        (
            cast_to(kb_f32.clone().mul(btb_3.clone().mul(a_exp_3.clone())), wy_dtype),
            cast_to(vb_f32.mul(btb_3), wy_dtype),
            cast_to(qb_f32.mul(a_exp_3), wy_dtype),
            cast_to(kb_f32.mul(de_3), wy_dtype),
        )
    });

    let (w_all, u_all) =
        fast_matmul_3d_pair_shared_a(inv.clone(), kb_scaled.clone(), vb_scaled.clone());

    // 4. Kernel 2B: Fused Inter-Chunk Forward Recurrence Scan
    let (h_hist_4, u_adj_4) = dispatch_dn_scan_fwd(
        w_all.clone().reshape([bh, n_chunks, cs, hd]),
        u_all.clone().reshape([bh, n_chunks, cs, hd]),
        kde.clone().reshape([bh, n_chunks, cs, hd]),
        chunk_decay.clone(),
    )
    .unwrap_or_else(|| {
        cpu_dn_scan_fwd(
            w_all.clone().reshape([bh, n_chunks, cs, hd]),
            u_all.reshape([bh, n_chunks, cs, hd]),
            kde.clone().reshape([bh, n_chunks, cs, hd]),
            chunk_decay.clone(),
            wy_dtype,
        )
    });

    let h_hist = h_hist_4.reshape([bnc, hd, hd]);
    let u_adj = u_adj_4.reshape([bnc, cs, hd]);

    // 5. Fused Output GEMMs (1 op, beta=1.0 accum directly into o_all -> 0 extra buffer & 0 `.add()`!)
    let o_all = fast_matmul_3d_sum2(
        q_scaled.clone(),
        h_hist.clone(),
        qk_causal.clone(),
        u_adj.clone(),
    )
    .reshape([bh, t_pad, hd]);
    let y = if pad > 0 { o_all.narrow(1, 0, t) } else { o_all };

    let saved = if save_for_bwd {
        Some(DeltaNetSaved {
            orig_t: t,
            cs,
            bh,
            n_chunks,
            hd,
            compute_dtype: wy_dtype,
            qb_c,
            kb_c,
            vb_c,
            btb,
            meta,
            chunk_decay,
            kk_raw,
            qk_raw,
            inv,
            qk_causal,
            kb_scaled,
            vb_scaled,
            q_scaled,
            kde,
            w_all,
            h_hist,
            u_adj,
        })
    } else {
        None
    };

    (y, saved)
}

/// Fused Chunkwise Gated DeltaNet Backward (NO Burn autodiff!).
/// Takes `d_y [bh, T, H]` (f32), `saved`, and active `loss_scale` (prevents FP16 underflow when
/// GradScaler is off, e.g. BF16 training with F16 WY Tensor-Core GEMMs).
/// Returns `(d_q, d_k, d_v, d_log_a, d_beta)` in f32.
pub fn fused_chunkwise_wy_bwd(
    d_y: BurnTensor<3>,
    saved: DeltaNetSaved,
    loss_scale: f32,
) -> (
    BurnTensor<3>,
    BurnTensor<3>,
    BurnTensor<3>,
    BurnTensor<3>,
    BurnTensor<3>,
) {
    let dn_scale = deltanet_bwd_scale(saved.compute_dtype, loss_scale);
    let dy_scaled = if dn_scale != 1.0 {
        d_y.mul_scalar(dn_scale)
    } else {
        d_y
    };
    let d_y_e = cast_to(dy_scaled, saved.compute_dtype);
    fused_chunkwise_wy_bwd_prescaled(d_y_e, saved, dn_scale)
}

/// Zero-cast / zero-scale DeltaNet Backward accepting `d_y_scaled_e [bh, T, H]` already multiplied
/// by `applied_scale` and cast to `saved.compute_dtype` inside `fused_dn_out_bwd`.
pub fn fused_chunkwise_wy_bwd_prescaled(
    d_y_scaled_e: BurnTensor<3>,
    saved: DeltaNetSaved,
    applied_scale: f32,
) -> (
    BurnTensor<3>,
    BurnTensor<3>,
    BurnTensor<3>,
    BurnTensor<3>,
    BurnTensor<3>,
) {
    let t = saved.orig_t;
    let cs = saved.cs;
    let bh = saved.bh;
    let n_chunks = saved.n_chunks;
    let hd = saved.hd;
    let bnc = bh * n_chunks;
    let t_pad = n_chunks * cs;
    let pad = t_pad - t;
    let dt = saved.compute_dtype;
    let dn_scale = applied_scale;

    let dy_p = pad_time_inner(d_y_scaled_e, pad);
    let d_o = cast_to(dy_p.reshape([bnc, cs, hd]), dt);

    // 1. Output GEMM backward (all 4 batched Tensor-Core GEMMs in ONE op, sharing `d_o`!)
    let (d_qs, d_qk_causal, d_h_from_o, d_u_adj_from_o) = fast_matmul_3d_dn_out_bwd(
        d_o,
        saved.h_hist.clone(),
        saved.u_adj.clone(),
        saved.q_scaled,
        saved.qk_causal,
    );

    // 2. Kernel 2C: Fused Inter-Chunk Reverse Recurrence Scan
    let (d_h_next_hist_4, d_u_adj_4) = dispatch_dn_scan_bwd(
        saved.w_all.clone().reshape([bh, n_chunks, cs, hd]),
        saved.kde.clone().reshape([bh, n_chunks, cs, hd]),
        saved.chunk_decay.clone(),
        d_h_from_o.clone().reshape([bh, n_chunks, hd, hd]),
        d_u_adj_from_o.clone().reshape([bh, n_chunks, cs, hd]),
    )
    .unwrap_or_else(|| {
        cpu_dn_scan_bwd(
            saved.w_all.reshape([bh, n_chunks, cs, hd]),
            saved.kde.reshape([bh, n_chunks, cs, hd]),
            saved.chunk_decay.clone(),
            d_h_from_o.reshape([bh, n_chunks, hd, hd]),
            d_u_adj_from_o.reshape([bh, n_chunks, cs, hd]),
            dt,
        )
    });

    let d_h_next_hist = d_h_next_hist_4.reshape([bnc, hd, hd]);
    let d_u_adj = d_u_adj_4.reshape([bnc, cs, hd]);

    // 3. Recurrence factor grads outside the scan (2 batched GEMMs in 1 op with alpha=-1.0 + fused dot)
    let (d_w, d_kde) = fast_matmul_3d_dn_rec_bwd(
        d_u_adj.clone(),
        saved.h_hist.clone(),
        saved.u_adj,
        d_h_next_hist.clone(),
    );
    let cd_1d = saved.chunk_decay.reshape([bnc]);
    let d_cd_term = dispatch_dn_bwd_cd_dot(
        saved.h_hist.clone(),
        d_h_next_hist.clone(),
        cd_1d.clone(),
        cs,
    )
    .unwrap_or_else(|| {
        let d_chunk_decay = cast_to(saved.h_hist, DType::F32)
            .mul(cast_to(d_h_next_hist, DType::F32))
            .reshape([bnc, hd * hd])
            .sum_dim(1)
            .reshape([bnc]);
        d_chunk_decay
            .mul(cd_1d)
            .reshape([bnc, 1, 1])
            .repeat_dim(2, cs)
    });

    // 4. WY factors + exact matrix inverse derivative (all 6 GEMMs in ONE op, beta=1.0 accum!)
    let (d_kb_scaled, d_vb_scaled, d_l_pos) = fast_matmul_3d_dn_wy_bwd(
        d_w,
        d_u_adj,
        saved.kb_scaled,
        saved.vb_scaled,
        saved.inv,
    );

    // 5. Fused 4x dot products directly in E + Kernel 2D (wy_prep_bwd_kernel)
    let dots_4 = dispatch_dn_bwd_dots(
        saved.qb_c.clone(),
        saved.kb_c.clone(),
        saved.vb_c.clone(),
        d_kb_scaled.clone(),
        d_vb_scaled.clone(),
        d_qs.clone(),
        d_kde.clone(),
    )
    .unwrap_or_else(|| {
        let qb_f32 = cast_to(saved.qb_c.clone(), DType::F32);
        let kb_f32 = cast_to(saved.kb_c.clone(), DType::F32);
        let vb_f32 = cast_to(saved.vb_c, DType::F32);
        let dkbs_32 = cast_to(d_kb_scaled.clone(), DType::F32);
        let dvbs_32 = cast_to(d_vb_scaled.clone(), DType::F32);
        let dqs_32 = cast_to(d_qs.clone(), DType::F32);
        let dkde_32 = cast_to(d_kde.clone(), DType::F32);
        BurnTensor::cat(
            vec![
                dkbs_32.mul(kb_f32.clone()).sum_dim(2).reshape([bnc, 1, cs]),
                dvbs_32.mul(vb_f32).sum_dim(2).reshape([bnc, 1, cs]),
                dqs_32.mul(qb_f32).sum_dim(2).reshape([bnc, 1, cs]),
                dkde_32.mul(kb_f32).sum_dim(2).reshape([bnc, 1, cs]),
            ],
            1,
        )
    });

    let vecs_in = BurnTensor::cat(
        vec![
            saved.meta.clone(),
            saved.btb.clone().reshape([bnc, 1, cs]),
            dots_4,
            d_cd_term,
        ],
        1,
    );

    let inv_scale = 1.0_f32 / dn_scale;
    let (d_kk_sym, d_qk_raw, d_vecs_out) = dispatch_wy_prep_bwd(
        saved.kk_raw.clone(),
        saved.qk_raw.clone(),
        d_l_pos.clone(),
        d_qk_causal.clone(),
        vecs_in.clone(),
        inv_scale,
    )
    .unwrap_or_else(|| {
        cpu_wy_prep_bwd(
            saved.kk_raw,
            saved.qk_raw,
            d_l_pos,
            d_qk_causal,
            vecs_in,
            dt,
            inv_scale,
        )
    });

    // 6. Final gradients wrt q, k, v, log_a, beta (all 3 GEMMs in ONE op + 2 fused combine/unscale kernels!)
    // `d_kk_sym` is already symmetrized inside `wy_prep_bwd_kernel` (0 extra `swap_dims+add` copy!).
    let (dq_from_qk_e, dk_from_kk_e, dk_from_qk_e) =
        fast_matmul_3d_dn_final_bwd(d_qk_raw, d_kk_sym, saved.kb_c.clone(), saved.qb_c.clone());

    let (d_qb, d_kb, d_vb) = dispatch_dn_bwd_combine_qkv(
        d_qs.clone(),
        dq_from_qk_e.clone(),
        d_vb_scaled.clone(),
        d_kb_scaled.clone(),
        d_kde.clone(),
        dk_from_kk_e.clone(),
        dk_from_qk_e.clone(),
        saved.meta.clone(),
        saved.btb.clone(),
        inv_scale,
    )
    .unwrap_or_else(|| {
        let a_exp_3 = saved.meta.clone().narrow(1, 1, 1).reshape([bnc, cs, 1]);
        let btb_3 = saved.btb.reshape([bnc, cs, 1]);
        let de_3 = saved.meta.narrow(1, 2, 1).reshape([bnc, cs, 1]);
        let d_qb_raw = cast_to(d_qs, DType::F32)
            .mul(a_exp_3.clone())
            .add(cast_to(dq_from_qk_e, DType::F32));
        let d_kb_raw = cast_to(d_kb_scaled, DType::F32)
            .mul(btb_3.clone().mul(a_exp_3))
            .add(cast_to(d_kde, DType::F32).mul(de_3))
            .add(cast_to(dk_from_kk_e, DType::F32))
            .add(cast_to(dk_from_qk_e, DType::F32));
        let d_vb_raw = cast_to(d_vb_scaled, DType::F32).mul(btb_3);
        if dn_scale != 1.0 {
            (
                d_qb_raw.mul_scalar(inv_scale),
                d_kb_raw.mul_scalar(inv_scale),
                d_vb_raw.mul_scalar(inv_scale),
            )
        } else {
            (d_qb_raw, d_kb_raw, d_vb_raw)
        }
    });

    let d_lab = d_vecs_out.clone().narrow(1, 0, 1).reshape([bh, t_pad, 1]);
    let d_btb = d_vecs_out.narrow(1, 1, 1).reshape([bh, t_pad, 1]);

    let unpad = |x: BurnTensor<3>| -> BurnTensor<3> {
        if pad > 0 { x.narrow(1, 0, t) } else { x }
    };

    (
        unpad(d_qb.reshape([bh, t_pad, hd])),
        unpad(d_kb.reshape([bh, t_pad, hd])),
        unpad(d_vb.reshape([bh, t_pad, hd])),
        unpad(d_lab),
        unpad(d_btb),
    )
}
