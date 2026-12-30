use crate::cache::StepCache;
use burn::tensor::{
    DType, Int, Tensor,
    activation::{log_softmax, silu, softmax},
    module::linear,
};

/// FP32-stabilized RMSNorm matching Crowd-v1.7 (`F.rms_norm`).
pub fn rms_norm(x: Tensor<3>, gain: Tensor<1>, eps: f32) -> Tensor<3> {
    let width = x.dims()[2];
    let x32 = if x.dtype() == DType::F32 {
        x
    } else {
        x.cast(DType::F32)
    };
    let g32 = if gain.dtype() == DType::F32 {
        gain
    } else {
        gain.cast(DType::F32)
    };
    let inv = x32
        .clone()
        .mul(x32.clone())
        .mean_dim(2)
        .add_scalar(eps)
        .sqrt()
        .recip();
    x32.mul(inv).mul(g32.reshape([1, 1, width]))
}

/// Mixed-precision linear projection: casts activation to `compute_dtype` to hit BF16/FP16
/// Tensor/Matrix Cores while weights are ALREADY GPU-resident in `compute_dtype`,
/// returning FP32 residual-safe output (or keeping compute dtype if desired).
pub fn proj_mixed(
    x: Tensor<3>,
    weight_flat: Tensor<1>,
    bias: Option<Tensor<1>>,
    compute_dtype: DType,
) -> Tensor<3> {
    let width = x.dims()[2];
    let rows = weight_flat.dims()[0] / width;
    let x_c = if x.dtype() == compute_dtype {
        x
    } else {
        x.cast(compute_dtype)
    };
    let w_c = if weight_flat.dtype() == compute_dtype {
        weight_flat
    } else {
        weight_flat.cast(compute_dtype)
    };
    let b_c = bias.map(|b| {
        if b.dtype() == compute_dtype {
            b
        } else {
            b.cast(compute_dtype)
        }
    });
    let out = linear(x_c, w_c.reshape([rows, width]).transpose(), b_c);
    if out.dtype() == DType::F32 {
        out
    } else {
        out.cast(DType::F32)
    }
}

/// Apply precomputed RoPE cos/sin (cached on GPU — zero CPU allocation per block).
pub fn apply_rope_cached(q: Tensor<3>, cache: &StepCache, autodiff: bool) -> Tensor<3> {
    let [bh, t, h] = q.dims();
    let half = h / 2;
    let c0 = cache.rope_cos.clone().narrow(1, 0, t);
    let s0 = cache.rope_sin.clone().narrow(1, 0, t);
    let c = if autodiff { c0.autodiff() } else { c0 };
    let s = if autodiff { s0.autodiff() } else { s0 };
    let pairs = q.reshape([bh, t, half, 2]);
    let a = pairs.clone().narrow(3, 0, 1);
    let b = pairs.narrow(3, 1, 1);
    Tensor::cat(
        vec![
            a.clone().mul(c.clone()).sub(b.clone().mul(s.clone())),
            a.mul(s).add(b.mul(c)),
        ],
        3,
    )
    .reshape([bh, t, h])
}

/// Tiled causal (or sliding-window causal) attention using precomputed GPU causal masks.
/// Performs QK^T and PV matmuls in `compute_dtype` (BF16/F16) with FP32 softmax for stability.
/// `window_size == 0` = full causal; `window_size > 0` = attend to `[max(0, q-(W-1))..=q]`.
pub fn causal_attention_cached(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    cache: &StepCache,
    compute_dtype: DType,
    autodiff: bool,
) -> Tensor<3> {
    causal_attention_cached_windowed(q, k, v, cache, compute_dtype, autodiff, 0)
}

pub fn causal_attention_cached_windowed(
    q: Tensor<3>,
    k: Tensor<3>,
    v: Tensor<3>,
    cache: &StepCache,
    compute_dtype: DType,
    autodiff: bool,
    window_size: usize,
) -> Tensor<3> {
    let [_, _t, h] = q.dims();
    let inv_sqrt_h = 1.0_f32 / (h as f32).sqrt();
    let dev = q.device();
    let q_c = if q.dtype() == compute_dtype {
        q
    } else {
        q.cast(compute_dtype)
    };
    let k_c = if k.dtype() == compute_dtype {
        k
    } else {
        k.cast(compute_dtype)
    };
    let v_c = if v.dtype() == compute_dtype {
        v
    } else {
        v.cast(compute_dtype)
    };

    let mut pieces = Vec::with_capacity(cache.attn_masks.len());
    for (start, n, mask_inner) in &cache.attn_masks {
        let end = *start + *n;
        let q_tile = q_c.clone().narrow(1, *start, *n);
        let k_prefix = k_c.clone().narrow(1, 0, end).swap_dims(1, 2);
        let mut scores = q_tile.matmul(k_prefix);
        if scores.dtype() != DType::F32 {
            scores = scores.cast(DType::F32);
        }
        let mask = if window_size == 0 {
            if autodiff {
                mask_inner.clone().autodiff()
            } else {
                mask_inner.clone()
            }
        } else {
            let w_mask: Vec<f32> = (0..(*n) * end)
                .map(|idx| {
                    let row = *start + idx / end;
                    let col = idx % end;
                    if col <= row && (row - col) < window_size {
                        0.0
                    } else {
                        -1.0e9
                    }
                })
                .collect();
            let t_mask = Tensor::<3>::from_data(burn::tensor::TensorData::new(w_mask, [1, *n, end]), &dev);
            if autodiff { t_mask.autodiff() } else { t_mask }
        };
        let probs = softmax(scores.mul_scalar(inv_sqrt_h).add(mask), 2);
        let probs_c = if compute_dtype == DType::F32 {
            probs
        } else {
            probs.cast(compute_dtype)
        };
        let v_prefix = v_c.clone().narrow(1, 0, end);
        let mut out_tile = probs_c.matmul(v_prefix);
        if out_tile.dtype() != DType::F32 {
            out_tile = out_tile.cast(DType::F32);
        }
        pieces.push(out_tile);
    }
    Tensor::cat(pieces, 1)
}

/// Chunked Cross-Entropy (+ optional z-loss) on a `[B, chunk_n, D]` slice.
/// Computes logits via `compute_dtype` GEMM and exact log_softmax in FP32.
pub fn chunk_cross_entropy(
    features: Tensor<3>,
    wte_flat: Tensor<1>,
    labels: Tensor<3, Int>,
    z_weight: f32,
    compute_dtype: DType,
) -> (Tensor<1>, Tensor<3>) {
    let logits = proj_mixed(features, wte_flat, None, compute_dtype);
    let logp = log_softmax(logits.clone(), 2);
    let logsum = logits.narrow(2, 0, 1).sub(logp.clone().narrow(2, 0, 1));
    let nll = logp.gather(2, labels).neg();
    let objective = if z_weight > 0.0 {
        nll.clone()
            .add(logsum.clone().mul(logsum).mul_scalar(z_weight))
            .mean()
    } else {
        nll.clone().mean()
    };
    (objective, nll)
}

/// Standard SwiGLU FFN: `down(silu(gate(z)) * up(z))`.
pub fn swiglu_ffn(
    z: Tensor<3>,
    w_gate: Tensor<1>,
    w_up: Tensor<1>,
    w_down: Tensor<1>,
    compute_dtype: DType,
) -> Tensor<3> {
    let g = silu(proj_mixed(z.clone(), w_gate, None, compute_dtype));
    let u = proj_mixed(z, w_up, None, compute_dtype);
    proj_mixed(g.mul(u), w_down, None, compute_dtype)
}
