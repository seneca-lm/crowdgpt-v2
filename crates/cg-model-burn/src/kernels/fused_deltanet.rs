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

use burn::tensor::{DType, Shape, Tensor as BurnTensor};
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

const MAX_CS: usize = 64;
const MAX_HD: usize = 128;
const BV: usize = 8;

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
    pub cum: BurnTensor<2>,        // [bnc, cs] f32
    pub a_exp: BurnTensor<2>,      // [bnc, cs] f32
    pub decay_end: BurnTensor<2>,  // [bnc, cs] f32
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
    let mat_base = b * cs * cs;
    let vec_base = b * cs;
    let meta_base = b * 3 * cs;

    let mut s_cum = Shared::<[f32]>::new_slice(64usize);
    let mut s_btb = Shared::<[f32]>::new_slice(64usize);
    let mut s_lrow = Shared::<[f32]>::new_slice(64usize);
    let mut s_inv = Shared::<[f32]>::new_slice(4096usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let c_lo = f32::new(-20.0_f32);
    let c_hi = f32::new(20.0_f32);

    if tid < cs {
        s_cum[tid] = lab[vec_base + tid];
        s_btb[tid] = btb[vec_base + tid];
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
        meta_out[meta_base + tid] = c_val;
        meta_out[meta_base + cs + tid] = c_val.exp();
        let de_diff = clamp_f32(g_end - c_val, c_lo, c_hi);
        meta_out[meta_base + 2 * cs + tid] = de_diff.exp();
    }

    // Initialize s_inv = Identity
    for r in 0..cs {
        if tid < cs {
            let val = if r == tid { one } else { zero };
            s_inv[r * cs + tid] = val;
        }
    }
    sync_cube();

    // Forward substitution for inv = (I + L)^{-1} + causal QK decay
    for row in 0..cs {
        let c_row = s_cum[row];
        let b_row = s_btb[row];
        if tid < cs {
            let diff = clamp_f32(c_row - s_cum[tid], c_lo, c_hi);
            let dec = diff.exp();
            let qk_val = if row >= tid {
                f32::cast_from(qk_raw[mat_base + row * cs + tid]) * dec
            } else {
                zero
            };
            qk_out[mat_base + row * cs + tid] = E::cast_from(qk_val);

            let l_val = if row > tid {
                f32::cast_from(kk_raw[mat_base + row * cs + tid]) * dec * b_row
            } else {
                zero
            };
            s_lrow[tid] = l_val;
        }
        sync_cube();

        if tid < row {
            let mut acc = zero - s_lrow[tid];
            for k in (tid + 1)..row {
                acc = acc - s_lrow[k] * s_inv[k * cs + tid];
            }
            s_inv[row * cs + tid] = acc;
        }
        sync_cube();
    }

    for wr in 0..cs {
        if tid < cs {
            inv_out[mat_base + wr * cs + tid] = E::cast_from(s_inv[wr * cs + tid]);
        }
    }
}

/// Kernel 2B: Fused Inter-Chunk Forward Recurrence Scan.
/// Parallelized over `(bh, ceil(H / 8))`, 128 threads/cube, 14 KB shared memory, 6 buffers.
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
    let j0 = (CUBE_POS_Y as usize) * 8usize;
    let tid = UNIT_POS_X as usize;

    let n_chunks = w_all.shape(1);
    let cs = w_all.shape(2);
    let hd = w_all.shape(3);

    let mut s_h = Shared::<[f32]>::new_slice(1024usize); // 128 * 8
    let mut s_uadj = Shared::<[f32]>::new_slice(512usize); // 64 * 8
    let mut s_mat = Shared::<[f32]>::new_slice(2048usize); // 64 * 32

    let zero = f32::new(0.0_f32);

    // Zero initial state H_0 = 0
    if tid < hd {
        let base = tid * 8usize;
        s_h[base + 0] = zero;
        s_h[base + 1] = zero;
        s_h[base + 2] = zero;
        s_h[base + 3] = zero;
        s_h[base + 4] = zero;
        s_h[base + 5] = zero;
        s_h[base + 6] = zero;
        s_h[base + 7] = zero;
    }
    sync_cube();

    let t_row = tid % 64usize;
    let g = tid / 64usize; // 0 or 1
    let c_off = g * 4usize;
    let r_tiles = (hd + 31usize) / 32usize;
    let total_mat = cs * 32usize;

    for c in 0..n_chunks {
        let chunk_idx = bh_idx * n_chunks + c;
        let h_base = chunk_idx * hd * hd;
        let u_base = chunk_idx * cs * hd;

        // 1. Store H_hist[bh, c, r, j0..j0+8]
        if tid < hd {
            let s_off = tid * 8usize;
            let g_off = h_base + tid * hd + j0;
            if j0 + 0 < hd { h_hist[g_off + 0] = E::cast_from(s_h[s_off + 0]); }
            if j0 + 1 < hd { h_hist[g_off + 1] = E::cast_from(s_h[s_off + 1]); }
            if j0 + 2 < hd { h_hist[g_off + 2] = E::cast_from(s_h[s_off + 2]); }
            if j0 + 3 < hd { h_hist[g_off + 3] = E::cast_from(s_h[s_off + 3]); }
            if j0 + 4 < hd { h_hist[g_off + 4] = E::cast_from(s_h[s_off + 4]); }
            if j0 + 5 < hd { h_hist[g_off + 5] = E::cast_from(s_h[s_off + 5]); }
            if j0 + 6 < hd { h_hist[g_off + 6] = E::cast_from(s_h[s_off + 6]); }
            if j0 + 7 < hd { h_hist[g_off + 7] = E::cast_from(s_h[s_off + 7]); }
        }

        // 2. Compute u_adj = u - w @ H
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        if t_row < cs {
            let u_row = u_base + t_row * hd + j0 + c_off;
            if j0 + c_off + 0 < hd { acc0 = f32::cast_from(u_all[u_row + 0]); }
            if j0 + c_off + 1 < hd { acc1 = f32::cast_from(u_all[u_row + 1]); }
            if j0 + c_off + 2 < hd { acc2 = f32::cast_from(u_all[u_row + 2]); }
            if j0 + c_off + 3 < hd { acc3 = f32::cast_from(u_all[u_row + 3]); }
        }

        for rt in 0..r_tiles {
            let r_base = rt * 32usize;
            let mut idx = tid;
            while idx < total_mat {
                let rr = idx / 32usize;
                let cc = idx % 32usize;
                let gr = r_base + cc;
                let val = if gr < hd {
                    f32::cast_from(w_all[u_base + rr * hd + gr])
                } else {
                    zero
                };
                s_mat[idx] = val;
                idx += 128usize;
            }
            sync_cube();

            if t_row < cs {
                for dr in 0..32usize {
                    let gr = r_base + dr;
                    if gr < hd {
                        let wv = s_mat[t_row * 32usize + dr];
                        let ho = gr * 8usize + c_off;
                        acc0 = acc0 - wv * s_h[ho + 0];
                        acc1 = acc1 - wv * s_h[ho + 1];
                        acc2 = acc2 - wv * s_h[ho + 2];
                        acc3 = acc3 - wv * s_h[ho + 3];
                    }
                }
            }
            sync_cube();
        }

        if t_row < cs {
            let so = t_row * 8usize + c_off;
            s_uadj[so + 0] = acc0;
            s_uadj[so + 1] = acc1;
            s_uadj[so + 2] = acc2;
            s_uadj[so + 3] = acc3;

            let go = u_base + t_row * hd + j0 + c_off;
            if j0 + c_off + 0 < hd { u_adj_out[go + 0] = E::cast_from(acc0); }
            if j0 + c_off + 1 < hd { u_adj_out[go + 1] = E::cast_from(acc1); }
            if j0 + c_off + 2 < hd { u_adj_out[go + 2] = E::cast_from(acc2); }
            if j0 + c_off + 3 < hd { u_adj_out[go + 3] = E::cast_from(acc3); }
        }
        sync_cube();

        // 3. State update: H = cd * H + kde^T @ u_adj
        let cd = chunk_decay[chunk_idx];
        if tid < hd {
            let so = tid * 8usize;
            let mut h0 = cd * s_h[so + 0];
            let mut h1 = cd * s_h[so + 1];
            let mut h2 = cd * s_h[so + 2];
            let mut h3 = cd * s_h[so + 3];
            let mut h4 = cd * s_h[so + 4];
            let mut h5 = cd * s_h[so + 5];
            let mut h6 = cd * s_h[so + 6];
            let mut h7 = cd * s_h[so + 7];

            for t in 0..cs {
                let kv = f32::cast_from(kde[u_base + t * hd + tid]);
                let uo = t * 8usize;
                h0 = h0 + kv * s_uadj[uo + 0];
                h1 = h1 + kv * s_uadj[uo + 1];
                h2 = h2 + kv * s_uadj[uo + 2];
                h3 = h3 + kv * s_uadj[uo + 3];
                h4 = h4 + kv * s_uadj[uo + 4];
                h5 = h5 + kv * s_uadj[uo + 5];
                h6 = h6 + kv * s_uadj[uo + 6];
                h7 = h7 + kv * s_uadj[uo + 7];
            }

            s_h[so + 0] = h0;
            s_h[so + 1] = h1;
            s_h[so + 2] = h2;
            s_h[so + 3] = h3;
            s_h[so + 4] = h4;
            s_h[so + 5] = h5;
            s_h[so + 6] = h6;
            s_h[so + 7] = h7;
        }
        sync_cube();
    }
}

/// Kernel 2C: Fused Inter-Chunk Reverse Recurrence Scan (Backward).
/// Storage buffers: 5 in + 2 out = 7 (<= 8). Shared memory: 14 KB.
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
    let j0 = (CUBE_POS_Y as usize) * 8usize;
    let tid = UNIT_POS_X as usize;

    let n_chunks = w_all.shape(1);
    let cs = w_all.shape(2);
    let hd = w_all.shape(3);

    let mut s_dh = Shared::<[f32]>::new_slice(1024usize);
    let mut s_duadj = Shared::<[f32]>::new_slice(512usize);
    let mut s_mat = Shared::<[f32]>::new_slice(2048usize);

    let zero = f32::new(0.0_f32);

    if tid < hd {
        let base = tid * 8usize;
        s_dh[base + 0] = zero;
        s_dh[base + 1] = zero;
        s_dh[base + 2] = zero;
        s_dh[base + 3] = zero;
        s_dh[base + 4] = zero;
        s_dh[base + 5] = zero;
        s_dh[base + 6] = zero;
        s_dh[base + 7] = zero;
    }
    sync_cube();

    let t_row = tid % 64usize;
    let g = tid / 64usize;
    let c_off = g * 4usize;
    let r_tiles = (hd + 31usize) / 32usize;
    let total_mat = cs * 32usize;

    for step in 0..n_chunks {
        let c = n_chunks - 1usize - step;
        let chunk_idx = bh_idx * n_chunks + c;
        let h_base = chunk_idx * hd * hd;
        let u_base = chunk_idx * cs * hd;

        // 1. Store dH_next_hist[bh, c, r, j0..j0+8]
        if tid < hd {
            let so = tid * 8usize;
            let go = h_base + tid * hd + j0;
            if j0 + 0 < hd { d_h_next_hist[go + 0] = E::cast_from(s_dh[so + 0]); }
            if j0 + 1 < hd { d_h_next_hist[go + 1] = E::cast_from(s_dh[so + 1]); }
            if j0 + 2 < hd { d_h_next_hist[go + 2] = E::cast_from(s_dh[so + 2]); }
            if j0 + 3 < hd { d_h_next_hist[go + 3] = E::cast_from(s_dh[so + 3]); }
            if j0 + 4 < hd { d_h_next_hist[go + 4] = E::cast_from(s_dh[so + 4]); }
            if j0 + 5 < hd { d_h_next_hist[go + 5] = E::cast_from(s_dh[so + 5]); }
            if j0 + 6 < hd { d_h_next_hist[go + 6] = E::cast_from(s_dh[so + 6]); }
            if j0 + 7 < hd { d_h_next_hist[go + 7] = E::cast_from(s_dh[so + 7]); }
        }

        // 2. d_u_adj = d_u_adj_from_o + kde @ s_dh
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        if t_row < cs {
            let u_row = u_base + t_row * hd + j0 + c_off;
            if j0 + c_off + 0 < hd { acc0 = f32::cast_from(d_u_adj_from_o[u_row + 0]); }
            if j0 + c_off + 1 < hd { acc1 = f32::cast_from(d_u_adj_from_o[u_row + 1]); }
            if j0 + c_off + 2 < hd { acc2 = f32::cast_from(d_u_adj_from_o[u_row + 2]); }
            if j0 + c_off + 3 < hd { acc3 = f32::cast_from(d_u_adj_from_o[u_row + 3]); }
        }

        for rt in 0..r_tiles {
            let r_base = rt * 32usize;
            let mut idx = tid;
            while idx < total_mat {
                let rr = idx / 32usize;
                let cc = idx % 32usize;
                let gr = r_base + cc;
                let val = if gr < hd {
                    f32::cast_from(kde[u_base + rr * hd + gr])
                } else {
                    zero
                };
                s_mat[idx] = val;
                idx += 128usize;
            }
            sync_cube();

            if t_row < cs {
                for dr in 0..32usize {
                    let gr = r_base + dr;
                    if gr < hd {
                        let kv = s_mat[t_row * 32usize + dr];
                        let ho = gr * 8usize + c_off;
                        acc0 = acc0 + kv * s_dh[ho + 0];
                        acc1 = acc1 + kv * s_dh[ho + 1];
                        acc2 = acc2 + kv * s_dh[ho + 2];
                        acc3 = acc3 + kv * s_dh[ho + 3];
                    }
                }
            }
            sync_cube();
        }

        if t_row < cs {
            let so = t_row * 8usize + c_off;
            s_duadj[so + 0] = acc0;
            s_duadj[so + 1] = acc1;
            s_duadj[so + 2] = acc2;
            s_duadj[so + 3] = acc3;

            let go = u_base + t_row * hd + j0 + c_off;
            if j0 + c_off + 0 < hd { d_u_adj_out[go + 0] = E::cast_from(acc0); }
            if j0 + c_off + 1 < hd { d_u_adj_out[go + 1] = E::cast_from(acc1); }
            if j0 + c_off + 2 < hd { d_u_adj_out[go + 2] = E::cast_from(acc2); }
            if j0 + c_off + 3 < hd { d_u_adj_out[go + 3] = E::cast_from(acc3); }
        }
        sync_cube();

        // 3. s_dh = d_h_from_o[c] + cd[c] * s_dh - w[c]^T @ d_u_adj
        let cd = chunk_decay[chunk_idx];
        if tid < hd {
            let so = tid * 8usize;
            let ho = h_base + tid * hd + j0;
            let mut h0 = cd * s_dh[so + 0];
            let mut h1 = cd * s_dh[so + 1];
            let mut h2 = cd * s_dh[so + 2];
            let mut h3 = cd * s_dh[so + 3];
            let mut h4 = cd * s_dh[so + 4];
            let mut h5 = cd * s_dh[so + 5];
            let mut h6 = cd * s_dh[so + 6];
            let mut h7 = cd * s_dh[so + 7];

            if j0 + 0 < hd { h0 = h0 + f32::cast_from(d_h_from_o[ho + 0]); }
            if j0 + 1 < hd { h1 = h1 + f32::cast_from(d_h_from_o[ho + 1]); }
            if j0 + 2 < hd { h2 = h2 + f32::cast_from(d_h_from_o[ho + 2]); }
            if j0 + 3 < hd { h3 = h3 + f32::cast_from(d_h_from_o[ho + 3]); }
            if j0 + 4 < hd { h4 = h4 + f32::cast_from(d_h_from_o[ho + 4]); }
            if j0 + 5 < hd { h5 = h5 + f32::cast_from(d_h_from_o[ho + 5]); }
            if j0 + 6 < hd { h6 = h6 + f32::cast_from(d_h_from_o[ho + 6]); }
            if j0 + 7 < hd { h7 = h7 + f32::cast_from(d_h_from_o[ho + 7]); }

            for t in 0..cs {
                let wv = f32::cast_from(w_all[u_base + t * hd + tid]);
                let uo = t * 8usize;
                h0 = h0 - wv * s_duadj[uo + 0];
                h1 = h1 - wv * s_duadj[uo + 1];
                h2 = h2 - wv * s_duadj[uo + 2];
                h3 = h3 - wv * s_duadj[uo + 3];
                h4 = h4 - wv * s_duadj[uo + 4];
                h5 = h5 - wv * s_duadj[uo + 5];
                h6 = h6 - wv * s_duadj[uo + 6];
                h7 = h7 - wv * s_duadj[uo + 7];
            }

            s_dh[so + 0] = h0;
            s_dh[so + 1] = h1;
            s_dh[so + 2] = h2;
            s_dh[so + 3] = h3;
            s_dh[so + 4] = h4;
            s_dh[so + 5] = h5;
            s_dh[so + 6] = h6;
            s_dh[so + 7] = h7;
        }
        sync_cube();
    }
}

/// Kernel 2D: Fused WY prep backward (decay/clamp grads + reverse cumsum).
/// `vecs_in` packs 9 rows of `[cs]` f32 per chunk:
///   0: cum, 1: btb, 2: a_exp, 3: decay_end, 4: dot_dkbs_k, 5: dot_dvbs_v,
///   6: dot_dqs_q, 7: dot_dkde_k, 8: broadcast d_chunk_decay * chunk_decay (col 0).
/// `d_vecs_out` packs 2 rows of `[cs]` f32 per chunk: 0: d_lab, 1: d_btb.
/// Storage buffers: 5 in + 3 out = 8 (<= 8). Shared memory: 17 KB.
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
    #[define(E)] _dtype: ElemType,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cs = kk_raw.shape(1);
    let mat_base = b * cs * cs;
    let v_base = b * 9 * cs;
    let o_base = b * 2 * cs;

    let mut s_cum = Shared::<[f32]>::new_slice(64usize);
    let mut s_btb = Shared::<[f32]>::new_slice(64usize);
    let mut s_dcum = Shared::<[f32]>::new_slice(64usize);
    let mut s_gde = Shared::<[f32]>::new_slice(64usize);
    let mut s_gmat = Shared::<[f32]>::new_slice(4096usize);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let c_lo = f32::new(-20.0_f32);
    let c_hi = f32::new(20.0_f32);

    if tid < cs {
        s_cum[tid] = vecs_in[v_base + tid];
        s_btb[tid] = vecs_in[v_base + cs + tid];
    }
    sync_cube();

    // Pass 1: thread `tid` owns column `tid` across all rows (coalesced global reads/writes!)
    let mut col_sum_g = zero;
    if tid < cs {
        let c_col = s_cum[tid];
        for row in 0..cs {
            let idx = mat_base + row * cs + tid;
            let diff = s_cum[row] - c_col;
            let dec = clamp_f32(diff, c_lo, c_hi).exp();
            let in_clamp = if diff > c_lo && diff < c_hi { one } else { zero };

            let mut g_dec = zero;
            if row > tid {
                let dl = f32::cast_from(d_l_mat[idx]);
                let kk = f32::cast_from(kk_raw[idx]);
                let b_row = s_btb[row];
                let dl_dec = dl * dec;
                d_kk_raw[idx] = E::cast_from(dl_dec * b_row);
                g_dec = g_dec + dl_dec * kk * b_row * in_clamp;
            } else {
                d_kk_raw[idx] = E::cast_from(zero);
            }

            if row >= tid {
                let dqk = f32::cast_from(d_qk_causal[idx]);
                let qk = f32::cast_from(qk_raw[idx]);
                let dqk_dec = dqk * dec;
                d_qk_raw[idx] = E::cast_from(dqk_dec);
                g_dec = g_dec + dqk_dec * qk * in_clamp;
            } else {
                d_qk_raw[idx] = E::cast_from(zero);
            }

            s_gmat[row * cs + tid] = g_dec;
            col_sum_g = col_sum_g + g_dec;
        }
    }
    sync_cube();

    // Pass 2: thread `tid` owns row `tid` to sum row_sum_g, d_btb, and local d_cum
    if tid < cs {
        let mut row_sum_g = zero;
        let mut db_l = zero;
        let c_row = s_cum[tid];
        for j in 0..cs {
            row_sum_g = row_sum_g + s_gmat[tid * cs + j];
            if j < tid {
                let idx = mat_base + tid * cs + j;
                let dec = clamp_f32(c_row - s_cum[j], c_lo, c_hi).exp();
                db_l = db_l + f32::cast_from(d_l_mat[idx]) * f32::cast_from(kk_raw[idx]) * dec;
            }
        }

        let ae = vecs_in[v_base + 2 * cs + tid];
        let de = vecs_in[v_base + 3 * cs + tid];
        let dkbs = vecs_in[v_base + 4 * cs + tid];
        let dvbs = vecs_in[v_base + 5 * cs + tid];
        let dqs = vecs_in[v_base + 6 * cs + tid];
        let dkde = vecs_in[v_base + 7 * cs + tid];

        d_vecs_out[o_base + cs + tid] = db_l + dkbs * ae + dvbs;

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
        let d_cd_term = vecs_in[v_base + 8 * cs];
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
        d_vecs_out[o_base + tid] = s_dcum[tid];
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

            let inv_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let qko_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let meta_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([bnc, 3, cs]), DType::F32);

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

            let hh_c = empty_device_dtype(
                c_client.clone(),
                c_dev.clone(),
                Shape::new([bh, n_chunks, hd, hd]),
                dt,
            );
            let ua_c = empty_device_dtype(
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

            let dhn_c = empty_device_dtype(
                c_client.clone(),
                c_dev.clone(),
                Shape::new([bh, n_chunks, hd, hd]),
                dt,
            );
            let dua_c = empty_device_dtype(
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

            let dkk_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let dqkr_c = empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([bnc, cs, cs]), dt);
            let dvecs_c = empty_device_dtype(c_client.clone(), c_dev, Shape::new([bnc, 2, cs]), DType::F32);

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
        let btb = &vecs_v[vb + cs..vb + 2 * cs];
        let a_exp = &vecs_v[vb + 2 * cs..vb + 3 * cs];
        let decay_end = &vecs_v[vb + 3 * cs..vb + 4 * cs];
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
                    let dl_dec = dl_v[idx] * dec;
                    d_kk[idx] = dl_dec * btb[i];
                    db_l += dl_dec * kk_v[idx];
                    g_dec += dl_dec * kk_v[idx] * btb[i] * in_c;
                }
                let dqk_dec = dqk_v[idx] * dec;
                d_qk[idx] = dqk_dec;
                g_dec += dqk_dec * qk_v[idx] * in_c;
                d_cum[i] += g_dec;
                d_cum[j] -= g_dec;
            }
            d_vecs[ob + cs + i] = db_l + dkbs[i] * a_exp[i] + dvbs[i];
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
            d_vecs[ob + i] = suf;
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

/// Fused Chunkwise Gated DeltaNet Forward (NO Burn autodiff!).
/// Returns `(y [bh, T, H] in f32, optional DeltaNetSaved for backward)`.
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

    let qb_f32 = q_p.reshape([bnc, cs, hd]);
    let kb_f32 = k_p.reshape([bnc, cs, hd]);
    let vb_f32 = v_p.reshape([bnc, cs, hd]);
    let lab = cast_to(la_p.reshape([bnc, cs]), DType::F32);
    let btb = cast_to(bt_p.reshape([bnc, cs]), DType::F32);

    // 7-bit BF16 mantissa perturbs the WY Householder contraction (I - K^T (I+L)^{-1} K) over
    // long sequences (cs=64, 32+ chunks -> NaN), matching fla-core which keeps WY/scan in FP32
    // under BF16 while 10-bit F16 stays stable.
    let wy_dtype = if compute_dtype == DType::BF16 {
        DType::F32
    } else {
        compute_dtype
    };

    let qb_c = cast_to(qb_f32.clone(), wy_dtype);
    let kb_c = cast_to(kb_f32.clone(), wy_dtype);
    let vb_c = cast_to(vb_f32.clone(), wy_dtype);

    // 1. Batched Tensor-Core GEMMs for intra-chunk K@K^T and Q@K^T
    let kb_ct = kb_c.clone().swap_dims(1, 2);
    let kk_raw = kb_c.clone().matmul(kb_ct.clone());
    let qk_raw = qb_c.clone().matmul(kb_ct);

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

    let cum = meta.clone().narrow(1, 0, 1).reshape([bnc, cs]);
    let a_exp = meta.clone().narrow(1, 1, 1).reshape([bnc, cs]);
    let decay_end = meta.narrow(1, 2, 1).reshape([bnc, cs]);
    let chunk_decay = a_exp
        .clone()
        .narrow(1, cs - 1, 1)
        .reshape([bh, n_chunks]);

    // 3. Scale inputs + 2 Batched Tensor-Core GEMMs for WY factors (w_all, u_all)
    let a_exp_3 = a_exp.clone().reshape([bnc, cs, 1]);
    let btb_3 = btb.clone().reshape([bnc, cs, 1]);
    let de_3 = decay_end.clone().reshape([bnc, cs, 1]);

    let kb_scaled = cast_to(
        kb_f32.clone().mul(btb_3.clone().mul(a_exp_3.clone())),
        wy_dtype,
    );
    let vb_scaled = cast_to(vb_f32.mul(btb_3), wy_dtype);
    let q_scaled = cast_to(qb_f32.mul(a_exp_3), wy_dtype);
    let kde = cast_to(kb_f32.mul(de_3), wy_dtype);

    let w_all = inv.clone().matmul(kb_scaled.clone());
    let u_all = inv.clone().matmul(vb_scaled.clone());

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

    // 5. Output GEMMs (parallel across all bnc chunks!)
    let o_all = q_scaled
        .clone()
        .matmul(h_hist.clone())
        .add(qk_causal.clone().matmul(u_adj.clone()));
    let o_f32 = cast_to(o_all, DType::F32).reshape([bh, t_pad, hd]);
    let y = if pad > 0 { o_f32.narrow(1, 0, t) } else { o_f32 };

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
            cum,
            a_exp,
            decay_end,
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
/// Takes `d_y [bh, T, H]` (f32) and `saved`, returns `(d_q, d_k, d_v, d_log_a, d_beta)` in f32.
pub fn fused_chunkwise_wy_bwd(
    d_y: BurnTensor<3>,
    saved: DeltaNetSaved,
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

    let dy_p = pad_time_inner(d_y, pad);
    let d_o = cast_to(dy_p.reshape([bnc, cs, hd]), dt);

    // 1. Output GEMM backward (4 batched Tensor-Core GEMMs across all bnc chunks)
    let d_qs = d_o.clone().matmul(saved.h_hist.clone().swap_dims(1, 2));
    let d_qk_causal = d_o.clone().matmul(saved.u_adj.clone().swap_dims(1, 2));
    let d_h_from_o = saved.q_scaled.swap_dims(1, 2).matmul(d_o.clone());
    let d_u_adj_from_o = saved.qk_causal.swap_dims(1, 2).matmul(d_o);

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

    // 3. Recurrence factor grads outside the scan (2 batched GEMMs + 1 sum)
    let d_w = d_u_adj
        .clone()
        .matmul(saved.h_hist.clone().swap_dims(1, 2))
        .neg();
    let d_kde = saved
        .u_adj
        .matmul(d_h_next_hist.clone().swap_dims(1, 2));
    let d_chunk_decay = cast_to(saved.h_hist, DType::F32)
        .mul(cast_to(d_h_next_hist, DType::F32))
        .reshape([bnc, hd * hd])
        .sum_dim(1)
        .reshape([bnc]);

    // 4. WY factors + exact matrix inverse derivative d_L = -(inv^T @ d_inv @ inv^T)
    let d_u = d_u_adj;
    let d_inv = d_w
        .clone()
        .matmul(saved.kb_scaled.swap_dims(1, 2))
        .add(d_u.clone().matmul(saved.vb_scaled.swap_dims(1, 2)));
    let inv_t = saved.inv.swap_dims(1, 2);
    let d_kb_scaled = inv_t.clone().matmul(d_w);
    let d_vb_scaled = inv_t.clone().matmul(d_u);
    let d_l_mat = inv_t.clone().matmul(d_inv).matmul(inv_t).neg();

    // 5. Dot products for vecs_in (FP32) + Kernel 2D (wy_prep_bwd_kernel)
    let qb_f32 = cast_to(saved.qb_c.clone(), DType::F32);
    let kb_f32 = cast_to(saved.kb_c.clone(), DType::F32);
    let vb_f32 = cast_to(saved.vb_c, DType::F32);

    let d_kb_scaled_f32 = cast_to(d_kb_scaled, DType::F32);
    let d_vb_scaled_f32 = cast_to(d_vb_scaled, DType::F32);
    let d_qs_f32 = cast_to(d_qs, DType::F32);
    let d_kde_f32 = cast_to(d_kde, DType::F32);

    let dot_dkbs_k = d_kb_scaled_f32.clone().mul(kb_f32.clone()).sum_dim(2).reshape([bnc, 1, cs]);
    let dot_dvbs_v = d_vb_scaled_f32.clone().mul(vb_f32).sum_dim(2).reshape([bnc, 1, cs]);
    let dot_dqs_q = d_qs_f32.clone().mul(qb_f32).sum_dim(2).reshape([bnc, 1, cs]);
    let dot_dkde_k = d_kde_f32.clone().mul(kb_f32).sum_dim(2).reshape([bnc, 1, cs]);

    let d_cd_term = d_chunk_decay
        .mul(saved.chunk_decay.reshape([bnc]))
        .reshape([bnc, 1, 1])
        .repeat_dim(2, cs);

    let vecs_in = BurnTensor::cat(
        vec![
            saved.cum.reshape([bnc, 1, cs]),
            saved.btb.clone().reshape([bnc, 1, cs]),
            saved.a_exp.clone().reshape([bnc, 1, cs]),
            saved.decay_end.clone().reshape([bnc, 1, cs]),
            dot_dkbs_k,
            dot_dvbs_v,
            dot_dqs_q,
            dot_dkde_k,
            d_cd_term,
        ],
        1,
    );

    let (d_kk_raw, d_qk_raw, d_vecs_out) = dispatch_wy_prep_bwd(
        saved.kk_raw.clone(),
        saved.qk_raw.clone(),
        d_l_mat.clone(),
        d_qk_causal.clone(),
        vecs_in.clone(),
    )
    .unwrap_or_else(|| {
        cpu_wy_prep_bwd(
            saved.kk_raw,
            saved.qk_raw,
            d_l_mat,
            d_qk_causal,
            vecs_in,
            dt,
        )
    });

    // 6. Final gradients wrt q, k, v, log_a, beta (3 batched GEMMs + elementwise)
    let a_exp_3 = saved.a_exp.reshape([bnc, cs, 1]);
    let btb_3 = saved.btb.reshape([bnc, cs, 1]);
    let de_3 = saved.decay_end.reshape([bnc, cs, 1]);

    let dq_from_qk = cast_to(d_qk_raw.clone().matmul(saved.kb_c.clone()), DType::F32);
    let d_qb = d_qs_f32.mul(a_exp_3.clone()).add(dq_from_qk);

    let dk_sym = d_kk_raw.clone().add(d_kk_raw.swap_dims(1, 2));
    let dk_from_kk = cast_to(dk_sym.matmul(saved.kb_c), DType::F32);
    let dk_from_qk = cast_to(d_qk_raw.swap_dims(1, 2).matmul(saved.qb_c), DType::F32);
    let d_kb = d_kb_scaled_f32
        .mul(btb_3.clone().mul(a_exp_3))
        .add(d_kde_f32.mul(de_3))
        .add(dk_from_kk)
        .add(dk_from_qk);

    let d_vb = d_vb_scaled_f32.mul(btb_3);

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
