use crate::cache::StepCache;
use crate::kernels::fused_deltanet::fused_chunkwise_wy_fwd;
use crate::ops::{proj_mixed, rms_norm};
use burn::tensor::{
    DType, Tensor,
    activation::{sigmoid, silu},
};

fn l2_normalize(x: Tensor<3>) -> Tensor<3> {
    let sq = x.clone().mul(x.clone()).sum_dim(2);
    x.mul(sq.clamp_min(1.0e-12).sqrt().recip())
}

/// Pre-recurrence projections for Gated DeltaNet: returns `(q, k, v, g_out, log_a, beta)`.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_pre(
    z: Tensor<3>,
    w_q: Tensor<1>,
    w_k: Tensor<1>,
    w_v: Tensor<1>,
    w_g: Tensor<1>,
    w_alpha: Tensor<1>,
    b_alpha: Tensor<1>,
    w_beta: Tensor<1>,
    b_beta: Tensor<1>,
    num_heads: usize,
    head_dim: usize,
    compute_dtype: DType,
) -> (Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>, Tensor<3>) {
    let [b, t, _d] = z.dims();
    let nh = num_heads;
    let h = head_dim;

    let to_heads = |proj: Tensor<3>| -> Tensor<3> {
        proj.reshape([b, t, nh, h])
            .swap_dims(1, 2)
            .reshape([b * nh, t, h])
    };

    let q = l2_normalize(to_heads(proj_mixed(z.clone(), w_q, None, compute_dtype)));
    let k = l2_normalize(to_heads(proj_mixed(z.clone(), w_k, None, compute_dtype)));
    let v = to_heads(proj_mixed(z.clone(), w_v, None, compute_dtype));
    let g_out = silu(to_heads(proj_mixed(z.clone(), w_g, None, compute_dtype)));

    // Gates stay FP32 for exact log-sigmoid / sigmoid stability
    let alpha_raw = proj_mixed(z.clone(), w_alpha, Some(b_alpha), DType::F32);
    let beta_raw = proj_mixed(z, w_beta, Some(b_beta), DType::F32);

    let log_a = sigmoid(alpha_raw)
        .swap_dims(1, 2)
        .reshape([b * nh, t, 1])
        .clamp_min((-8.0_f32).exp())
        .log();
    let beta = sigmoid(beta_raw).swap_dims(1, 2).reshape([b * nh, t, 1]);

    (q, k, v, g_out, log_a, beta)
}

/// Post-recurrence norm, gate, and output projection for Gated DeltaNet.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_post(
    y: Tensor<3>,
    g_out: Tensor<3>,
    w_o_norm: Tensor<1>,
    w_proj: Tensor<1>,
    batch: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    compute_dtype: DType,
) -> Tensor<3> {
    let normed = rms_norm(y, w_o_norm, rms_eps)
        .mul(g_out)
        .reshape([batch, num_heads, seq_len, head_dim])
        .swap_dims(1, 2)
        .reshape([batch, seq_len, num_heads * head_dim]);

    proj_mixed(normed, w_proj, None, compute_dtype)
}

/// Chunkwise-Parallel Gated DeltaNet forward.
///
/// - When `autodiff == false`: uses Kernel #2 (`fused_chunkwise_wy_fwd` CubeCL kernels, ZERO Burn
///   autodiff overhead, forward-substitution WY inverse + register-tiled inter-chunk scan).
/// - When `autodiff == true` (non-checkpointed live suffix fallback): uses differentiable Burn WY.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_forward(
    z: Tensor<3>,
    w_q: Tensor<1>,
    w_k: Tensor<1>,
    w_v: Tensor<1>,
    w_g: Tensor<1>,
    w_alpha: Tensor<1>,
    b_alpha: Tensor<1>,
    w_beta: Tensor<1>,
    b_beta: Tensor<1>,
    w_o_norm: Tensor<1>,
    w_proj: Tensor<1>,
    num_heads: usize,
    head_dim: usize,
    chunk_size: usize,
    rms_eps: f32,
    cache: &StepCache,
    compute_dtype: DType,
    autodiff: bool,
) -> Tensor<3> {
    let [b, t, _d] = z.dims();
    let (q, k, v, g_out, log_a, beta) = gated_deltanet_pre(
        z,
        w_q,
        w_k,
        w_v,
        w_g,
        w_alpha,
        b_alpha,
        w_beta,
        b_beta,
        num_heads,
        head_dim,
        compute_dtype,
    );

    let y = if autodiff {
        chunkwise_wy_batched(q, k, v, log_a, beta, chunk_size, cache, true)
    } else {
        fused_chunkwise_wy_fwd(q, k, v, log_a, beta, chunk_size, compute_dtype, false).0
    };

    gated_deltanet_post(
        y,
        g_out,
        w_o_norm,
        w_proj,
        b,
        t,
        num_heads,
        head_dim,
        rms_eps,
        compute_dtype,
    )
}

fn pad_time_3d(x: Tensor<3>, pad: usize, autodiff: bool) -> Tensor<3> {
    if pad == 0 {
        return x;
    }
    let [bh, _t, c] = x.dims();
    let z0 = Tensor::<3>::zeros([bh, pad, c], &x.device());
    let z = if autodiff { z0.autodiff() } else { z0 };
    Tensor::cat(vec![x, z], 1)
}

fn chunkwise_wy_batched(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    log_a: Tensor<3>,
    beta: Tensor<3>,
    chunk_size: usize,
    cache: &StepCache,
    autodiff: bool,
) -> Tensor<3> {
    let [bh, t, h] = q.dims();
    let device = q.device();
    let cs = chunk_size.max(16).min(t);
    let pad = (cs - (t % cs)) % cs;

    // Zero-padding beta=0 and log_a=0 leaves recurrent state strictly invariant on padded tail.
    let q = pad_time_3d(q, pad, autodiff);
    let k = pad_time_3d(k, pad, autodiff);
    let v = pad_time_3d(v, pad, autodiff);
    let log_a = pad_time_3d(log_a, pad, autodiff);
    let beta = pad_time_3d(beta, pad, autodiff);

    let t_pad = t + pad;
    let n_chunks = t_pad / cs;
    let bnc = bh * n_chunks;

    let masks = &cache.dn_masks[&cs];
    let causal = if autodiff {
        masks.causal.clone().autodiff()
    } else {
        masks.causal.clone()
    };
    let strict = if autodiff {
        masks.strict.clone().autodiff()
    } else {
        masks.strict.clone()
    };
    let eye = if autodiff {
        masks.eye.clone().autodiff()
    } else {
        masks.eye.clone()
    };

    // Flatten (bh, n_chunks) into batch dim -> [bnc, cs, *] so ALL chunks compute in parallel!
    let qb = q.reshape([bnc, cs, h]);
    let kb = k.reshape([bnc, cs, h]);
    let vb = v.reshape([bnc, cs, h]);
    let lab = log_a.reshape([bnc, cs, 1]);
    let btb = beta.reshape([bnc, cs, 1]);

    // Cumulative log-decay inside each chunk: [bnc, cs, 1]
    let cumulative = causal.clone().repeat_dim(0, bnc).matmul(lab);
    let decay = cumulative
        .clone()
        .sub(cumulative.clone().swap_dims(1, 2))
        .clamp(-20.0, 20.0)
        .exp();
    let kb_t = kb.clone().swap_dims(1, 2);

    // Parallel dyadic block inversion of (I + L) across ALL chunks simultaneously!
    let neg_l = kb
        .clone()
        .matmul(kb_t.clone())
        .mul(strict)
        .mul(decay.clone())
        .mul(btb.clone())
        .neg();

    let mut inv = eye.repeat_dim(0, bnc);
    for (width, link_inner) in &masks.link_masks {
        let link = if autodiff {
            link_inner.clone().autodiff()
        } else {
            link_inner.clone()
        };
        let off = neg_l.clone().mul(link);
        let update = if *width == 1 {
            off
        } else {
            inv.clone().matmul(off).matmul(inv.clone())
        };
        inv = inv.add(update);
    }

    let a_exp = cumulative.clone().exp(); // [bnc, cs, 1]
    // WY factors computed ONCE for all chunks in 2 big batched GEMMs!
    let w_all = inv
        .clone()
        .matmul(kb.clone().mul(btb.clone().mul(a_exp.clone())))
        .reshape([bh, n_chunks, cs, h]);
    let u_all = inv
        .matmul(vb.mul(btb))
        .reshape([bh, n_chunks, cs, h]);

    let qk_causal = qb
        .clone()
        .matmul(kb_t)
        .mul(causal)
        .mul(decay)
        .reshape([bh, n_chunks, cs, cs]);
    let q_scaled = qb.mul(a_exp).reshape([bh, n_chunks, cs, h]);

    let g_end = cumulative.clone().narrow(1, cs - 1, 1); // [bnc, 1, 1]
    let k_decay_end_t = kb
        .mul(g_end.clone().sub(cumulative).clamp(-20.0, 20.0).exp())
        .swap_dims(1, 2)
        .reshape([bh, n_chunks, h, cs]);
    let chunk_decay = g_end.exp().reshape([bh, n_chunks, 1, 1]);

    // Minimal sequential inter-chunk state recurrence (only 4 tiny ops per chunk!)
    let state0 = Tensor::<3>::zeros([bh, h, h], &device);
    let mut state = if autodiff { state0.autodiff() } else { state0 };
    let mut outs = Vec::with_capacity(n_chunks);

    for idx in 0..n_chunks {
        let w_c = w_all.clone().narrow(1, idx, 1).reshape([bh, cs, h]);
        let u_c = u_all.clone().narrow(1, idx, 1).reshape([bh, cs, h]);
        let qs_c = q_scaled.clone().narrow(1, idx, 1).reshape([bh, cs, h]);
        let qk_c = qk_causal.clone().narrow(1, idx, 1).reshape([bh, cs, cs]);
        let kde_t = k_decay_end_t.clone().narrow(1, idx, 1).reshape([bh, h, cs]);
        let cd_c = chunk_decay.clone().narrow(1, idx, 1).reshape([bh, 1, 1]);

        let u_adj = u_c.sub(w_c.matmul(state.clone()));
        let o_chunk = qs_c.matmul(state.clone()).add(qk_c.matmul(u_adj.clone()));
        outs.push(o_chunk);
        state = state.mul(cd_c).add(kde_t.matmul(u_adj));
    }

    let out = Tensor::cat(outs, 1);
    if pad > 0 {
        out.narrow(1, 0, t)
    } else {
        out
    }
}
