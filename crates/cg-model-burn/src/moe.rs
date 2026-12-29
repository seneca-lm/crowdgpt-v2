//! Coarse-Grained Zero-Autodiff MoE-FFN Slot (Softmax + Option-A CosineSigmoid + Null-Gate + Per-Loop Alpha).
//!
//! Supports:
//! - `MoeMode::FrozenAnchorDelta` (Blueprint C / Option A): dense anchor SwiGLU FFN + Top-K sparse
//!   Delta Experts overlay with `CosineSigmoid` + Null-Gate + selection-only `load_bias` +
//!   `per_loop_alpha` (`2 * tanh(0.5 * alpha)`) + active `max_gate_sum` cap + Domain BCE loss!
//! - `MoeMode::TopKSparse`: pure Top-K sparse MoE with renormalized routing gates.
//! - Explicit `ExecMode { TrainCached, TrainRecompute, Eval }` so cached and recomputed training
//!   agree identically (smooth sigmoid retained below `null_threshold`), while `Eval` applies hard
//!   null-gate suppression (`< null_threshold -> 0.0` = pure anchor!).
//! - Mean aux-loss reduction across `active_moe_calls` matching Python `v17_core.py:971`.

use crate::cache::download_f32;
use crate::kernels::fused_block_ops::{
    cast_to, fused_swiglu_bwd, fused_swiglu_fwd, linear_2d_bwd, linear_2d_fwd,
};
use burn::tensor::{DType, IndexingUpdateOp, Int, Tensor, TensorData, activation::softmax};
use cg_proto::{MoeMode, MoeRouterMode, MoeSpec};
use std::collections::BTreeMap;

/// Explicit execution mode separating Eval null-gate suppression from uncached training recomputation
/// (fixes Astra Preflight A: `eval_loss_only` and uncached training previously passed identical flags!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecMode {
    /// Training forward pass saving intermediates for backward (smooth sigmoid below `null_threshold`).
    TrainCached,
    /// Uncached / checkpoint-prefix training forward pass (identical routing math to `TrainCached`, no save).
    TrainRecompute,
    /// Evaluation / inference forward pass (hard null-gate suppression `< null_threshold -> 0.0`, no save).
    Eval,
}

impl ExecMode {
    #[inline]
    pub fn is_train(self) -> bool {
        !matches!(self, Self::Eval)
    }

    #[inline]
    pub fn save_intermediates(self) -> bool {
        matches!(self, Self::TrainCached)
    }
}

/// Compact saved state per active expert in one MoE layer (zero Burn autodiff!).
pub struct ExpertSaved {
    pub expert_idx: usize,
    pub token_indices: Vec<i64>,
    pub eff_gates: Vec<f32>,
    /// Slot `(token_idx, k_pos)` so backward maps `d_eff_g_e` back to `[N, K]` with zero search.
    pub token_k_slots: Vec<(usize, usize)>,
    pub z_e_c: Tensor<2>,    // [n_e, D] in compute_dtype
    pub gate_e_c: Tensor<2>, // [n_e, M_e] in compute_dtype
    pub up_e_c: Tensor<2>,   // [n_e, M_e] in compute_dtype
    pub act_e_c: Tensor<2>,  // [n_e, M_e] in compute_dtype
    pub y_e_f32: Tensor<2>,  // [n_e, D] f32 (pre-gate expert output)
}

/// Complete saved state for one MoE FFN slot forward pass.
pub struct MoeSaved {
    pub n_tokens: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub active_moe_calls: usize,
    pub router_mode: MoeRouterMode,
    pub router_probs: Vec<f32>,    // [N * E] f32
    pub topk_indices: Vec<usize>,  // [N * K]
    pub topk_raw_g: Vec<f32>,      // [N * K] pre-cap raw gate (`p` in train, `0` if null-gated in eval)
    pub topk_base_g: Vec<f32>,     // [N * K] post-cap, pre-alpha gate
    pub expert_fracs: Vec<f32>,    // [E] f_e
    pub alpha_slot: usize,
    pub alpha_total_slots: usize,
    pub alpha_vals: Option<Vec<f32>>, // [alpha_total_slots * E] f32 if per_loop_alpha
    pub domain_targets: Option<Vec<f32>>, // [N] in {0.0, 1.0} if Domain BCE active
    pub router_bce_weight: f32,
    pub z2_f32: Tensor<2>,         // [N, D] f32 (for Softmax linear backward)
    pub h_norm: Option<Tensor<2>>, // [N, D] f32 (for CosineSigmoid backward)
    pub h_inv: Option<Tensor<2>>,  // [N, 1] f32
    pub k_norm: Option<Tensor<2>>, // [E, D] f32
    pub k_inv: Option<Tensor<2>>,  // [E, 1] f32
    pub active_experts: Vec<ExpertSaved>,
}

fn upload_ids_1d(ids: &[i64], device: &burn::tensor::Device) -> Tensor<1, Int> {
    Tensor::<1, Int>::from_data(TensorData::new(ids.to_vec(), [ids.len()]), device)
}

fn upload_f32_col(vals: &[f32], device: &burn::tensor::Device) -> Tensor<2> {
    Tensor::<2>::from_data(TensorData::new(vals.to_vec(), [vals.len(), 1]), device)
}

/// Zero-Autodiff MoE FFN Forward (without dense anchor — caller adds dense anchor when in
/// `FrozenAnchorDelta` mode!).
///
/// Returns `(moe_out [N, D] f32, mean_scaled_aux_loss f32, optional MoeSaved)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_fwd(
    z2_c: Tensor<2>,
    prefix: &str,
    loop_idx: Option<usize>,
    moe: &MoeSpec,
    params: &BTreeMap<String, Tensor<1>>,
    dt: DType,
    exec_mode: ExecMode,
    active_moe_calls: usize,
    domain_targets: Option<&[f32]>,
    router_bce_weight: f32,
) -> (Tensor<2>, f32, Option<MoeSaved>) {
    let [n, d] = z2_c.dims();
    let e_num = moe.num_experts;
    let k_top = moe.top_k.min(e_num).max(1);
    let active_calls = active_moe_calls.max(1);
    let device = z2_c.device();
    let save = exec_mode.save_intermediates();
    let is_train = exec_mode.is_train();

    let z2_f32 = cast_to(z2_c.clone(), DType::F32);

    // 1. Router logits & probabilities in FP32
    let (probs, raw_logits, load_bias_opt, h_norm_opt, h_inv_opt, k_norm_opt, k_inv_opt) =
        match moe.router_mode {
            MoeRouterMode::Softmax => {
                let w_router = params[&format!("{prefix}.moe.router.weight")].clone();
                let logits = linear_2d_fwd(z2_f32.clone(), w_router, DType::F32); // [N, E]
                let probs_t = softmax(logits, 1); // [N, E] f32
                let probs = download_f32(probs_t);
                (probs, None, None, None, None, None, None)
            }
            MoeRouterMode::CosineSigmoid => {
                let keys_1d = params[&format!("{prefix}.moe.router.keys")].clone();
                let keys_2d = keys_1d.reshape([e_num, d]);
                let h_inv = z2_f32
                    .clone()
                    .powf_scalar(2.0)
                    .sum_dim(1)
                    .sqrt()
                    .clamp_min(1.0e-6_f32)
                    .recip(); // [N, 1]
                let h_norm = z2_f32.clone().mul(h_inv.clone()); // [N, D]
                let k_inv = keys_2d
                    .clone()
                    .powf_scalar(2.0)
                    .sum_dim(1)
                    .sqrt()
                    .clamp_min(1.0e-6_f32)
                    .recip(); // [E, 1]
                let k_norm = keys_2d.mul(k_inv.clone()); // [E, D]

                let cos_gpu = linear_2d_fwd(h_norm.clone(), k_norm.clone().reshape([e_num * d]), DType::F32);
                let cos_vals = download_f32(cos_gpu);
                let bias_vals = download_f32(params[&format!("{prefix}.moe.router.bias")].clone());
                let lb_vals = if moe.use_load_bias {
                    params
                        .get(&format!("{prefix}.moe.router.load_bias"))
                        .map(|t| download_f32(t.clone()))
                } else {
                    None
                };

                let temp = moe.router_temperature;
                let mut logits_vec = vec![0.0_f32; n * e_num];
                let mut probs = vec![0.0_f32; n * e_num];
                for i in 0..n {
                    for e in 0..e_num {
                        let idx = i * e_num + e;
                        let l = temp * cos_vals[idx] + bias_vals[e];
                        logits_vec[idx] = l;
                        probs[idx] = 1.0_f32 / (1.0_f32 + (-l).exp());
                    }
                }
                (
                    probs,
                    Some(logits_vec),
                    lb_vals,
                    Some(h_norm),
                    Some(h_inv),
                    Some(k_norm),
                    Some(k_inv),
                )
            }
        };

    // Optional per-loop bounded alpha `2 * tanh(0.5 * alpha[slot, e])`
    let (alpha_vals, alpha_total_slots, alpha_slot, alpha_scales) = if moe.per_loop_alpha {
        let a_raw = download_f32(params[&format!("{prefix}.moe.alpha")].clone());
        let total_slots = (a_raw.len() / e_num).max(1);
        let slot = loop_idx.unwrap_or(0).min(total_slots - 1);
        let mut scales = vec![1.0_f32; e_num];
        for e in 0..e_num {
            scales[e] = 2.0_f32 * (0.5_f32 * a_raw[slot * e_num + e]).tanh();
        }
        (Some(a_raw), total_slots, slot, scales)
    } else {
        (None, 1usize, 0usize, vec![1.0_f32; e_num])
    };

    // 2. Deterministic Top-K selection, Null-Gate (Eval vs Train!), max_gate_sum cap & aux-loss
    let mut topk_indices = vec![0usize; n * k_top];
    let mut topk_raw_g = vec![0.0_f32; n * k_top];
    let mut topk_base_g = vec![0.0_f32; n * k_top];
    let mut expert_counts = vec![0usize; e_num];
    let mut mean_probs = vec![0.0_f32; e_num];

    let mut bucket_tokens: Vec<Vec<i64>> = (0..e_num).map(|_| Vec::new()).collect();
    let mut bucket_gates: Vec<Vec<f32>> = (0..e_num).map(|_| Vec::new()).collect();
    let mut bucket_slots: Vec<Vec<(usize, usize)>> = (0..e_num).map(|_| Vec::new()).collect();

    let mut order: Vec<usize> = (0..e_num).collect();
    for i in 0..n {
        let row = &probs[i * e_num..(i + 1) * e_num];
        for e in 0..e_num {
            mean_probs[e] += row[e];
        }
        order.clear();
        order.extend(0..e_num);
        if let Some(lb) = &load_bias_opt {
            order.sort_by(|&a, &b| {
                (row[b] + lb[b])
                    .total_cmp(&(row[a] + lb[a]))
                    .then_with(|| a.cmp(&b))
            });
        } else {
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        }

        let mut g_sum = 0.0_f32;
        for m in 0..k_top {
            let ex = order[m];
            let p = row[ex];
            topk_indices[i * k_top + m] = ex;
            // Null-Gate semantics:
            //   - Eval: hard zero-suppression below `null_threshold` -> exact pure anchor!
            //   - Train (Cached & Recompute): smooth sigmoid retained so router keeps gradient!
            let raw_g = if moe.router_mode == MoeRouterMode::CosineSigmoid
                && !is_train
                && p < moe.null_threshold
            {
                0.0_f32
            } else {
                p
            };
            topk_raw_g[i * k_top + m] = raw_g;
            g_sum += raw_g;
            if raw_g > 0.0 || is_train {
                expert_counts[ex] += 1;
            }
        }

        let scale = match moe.mode {
            MoeMode::TopKSparse => {
                if g_sum > 0.0 {
                    1.0_f32 / (g_sum + 1.0e-9_f32)
                } else {
                    0.0_f32
                }
            }
            MoeMode::FrozenAnchorDelta => match moe.max_gate_sum {
                Some(cap) if g_sum > cap => cap / g_sum,
                _ => 1.0_f32,
            },
            MoeMode::Dense => 0.0_f32,
        };

        for m in 0..k_top {
            let ex = topk_indices[i * k_top + m];
            let base_g = topk_raw_g[i * k_top + m] * scale;
            topk_base_g[i * k_top + m] = base_g;
            let eff_g = base_g * alpha_scales[ex];
            // In Eval, null-gated zero slots skip expert compute completely!
            if !is_train && eff_g == 0.0 {
                continue;
            }
            bucket_tokens[ex].push(i as i64);
            bucket_gates[ex].push(eff_g);
            bucket_slots[ex].push((i, m));
        }
    }

    let inv_n = 1.0_f32 / (n as f32);
    let inv_nk = 1.0_f32 / ((n * k_top) as f32);
    let inv_calls = 1.0_f32 / (active_calls as f32);
    let mut expert_fracs = vec![0.0_f32; e_num];
    let mut aux_dot = 0.0_f32;
    for e in 0..e_num {
        let f_e = (expert_counts[e] as f32) * inv_nk;
        let p_bar = mean_probs[e] * inv_n;
        expert_fracs[e] = f_e;
        aux_dot += f_e * p_bar;
    }
    // Mean aux-loss across active MoE layer calls (matches Python `torch.stack(aux_losses).mean()`)
    let mut aux_loss = if e_num > 1 && moe.aux_loss_weight > 0.0 {
        moe.aux_loss_weight * inv_calls * (e_num as f32) * aux_dot
    } else {
        0.0_f32
    };

    // Optional Router Domain BCE supervision (provides O(1) initial router gradient even at zero_down!)
    let mut saved_domain_targets = None;
    if moe.router_mode == MoeRouterMode::CosineSigmoid && router_bce_weight > 0.0 {
        if let (Some(tgts), Some(logits_v)) = (domain_targets, raw_logits.as_ref()) {
            assert_eq!(tgts.len(), n, "domain_targets length {} != tokens {n}", tgts.len());
            let mut bce_sum = 0.0_f64;
            for i in 0..n {
                let l = f64::from(logits_v[i * e_num]);
                let y = f64::from(tgts[i]);
                let bce = l.max(0.0) - l * y + (-l.abs()).exp().ln_1p();
                bce_sum += bce;
            }
            aux_loss += router_bce_weight * inv_calls * ((bce_sum / (n as f64)) as f32);
            if save {
                saved_domain_targets = Some(tgts.to_vec());
            }
        }
    }

    // 3. Token-grouped expert SwiGLU dispatch on GPU (Tensor Cores + Fused SwiGLU!)
    let mut moe_out = Tensor::<2>::zeros([n, d], &device);
    let mut active_experts = Vec::new();

    for e in 0..e_num {
        if bucket_tokens[e].is_empty() {
            continue;
        }
        let idx_gpu = upload_ids_1d(&bucket_tokens[e], &device);
        let gates_gpu = upload_f32_col(&bucket_gates[e], &device);

        let z_e_c = z2_c.clone().select(0, idx_gpu.clone());
        let w_gate = params[&format!("{prefix}.moe.experts.{e}.gate_proj.weight")].clone();
        let w_up = params[&format!("{prefix}.moe.experts.{e}.up_proj.weight")].clone();
        let w_down = params[&format!("{prefix}.moe.experts.{e}.down_proj.weight")].clone();

        let gate_e_c = linear_2d_fwd(z_e_c.clone(), w_gate, dt);
        let up_e_c = linear_2d_fwd(z_e_c.clone(), w_up, dt);
        let act_e_c = fused_swiglu_fwd(gate_e_c.clone(), up_e_c.clone());
        let y_e_f32 = cast_to(linear_2d_fwd(act_e_c.clone(), w_down, dt), DType::F32);

        let y_weighted = y_e_f32.clone().mul(gates_gpu);
        moe_out = moe_out.select_assign(0, idx_gpu, y_weighted, IndexingUpdateOp::Add);

        if save {
            active_experts.push(ExpertSaved {
                expert_idx: e,
                token_indices: std::mem::take(&mut bucket_tokens[e]),
                eff_gates: std::mem::take(&mut bucket_gates[e]),
                token_k_slots: std::mem::take(&mut bucket_slots[e]),
                z_e_c,
                gate_e_c,
                up_e_c,
                act_e_c,
                y_e_f32,
            });
        }
    }

    let saved = if save {
        Some(MoeSaved {
            n_tokens: n,
            num_experts: e_num,
            top_k: k_top,
            active_moe_calls: active_calls,
            router_mode: moe.router_mode,
            router_probs: probs,
            topk_indices,
            topk_raw_g,
            topk_base_g,
            expert_fracs,
            alpha_slot,
            alpha_total_slots,
            alpha_vals,
            domain_targets: saved_domain_targets,
            router_bce_weight,
            z2_f32,
            h_norm: h_norm_opt,
            h_inv: h_inv_opt,
            k_norm: k_norm_opt,
            k_inv: k_inv_opt,
            active_experts,
        })
    } else {
        None
    };

    (moe_out, aux_loss, saved)
}

/// Zero-Autodiff MoE FFN Backward (exact analytical gradients for Softmax, CosineSigmoid,
/// per-loop alpha, max_gate_sum cap, mean-reduced load-balancing aux-loss & Domain BCE!).
///
/// Returns `(d_z2_f32 [N, D], param_grads: Vec<(name, Tensor<1>)>)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_bwd(
    d_out_2d: Tensor<2>, // [N, D] f32 (already scaled by loss_scale)
    prefix: &str,
    moe: &MoeSpec,
    params: &BTreeMap<String, Tensor<1>>,
    saved: MoeSaved,
    dt: DType,
    loss_scale: f32,
) -> (Tensor<2>, Vec<(String, Tensor<1>)>) {
    let n = saved.n_tokens;
    let d = d_out_2d.dims()[1];
    let e_num = saved.num_experts;
    let k_top = saved.top_k;
    let inv_calls = 1.0_f32 / (saved.active_moe_calls.max(1) as f32);
    let device = d_out_2d.device();

    let mut d_z2_f32 = Tensor::<2>::zeros([n, d], &device);
    let mut grad_list: Vec<(String, Tensor<1>)> = Vec::new();

    // Collect `d_eff_g_e` GPU vectors and download ONCE after the expert loop (1 single sync!)
    let mut dg_gpu_parts: Vec<Tensor<1>> = Vec::with_capacity(saved.active_experts.len());
    let mut dg_slot_maps: Vec<Vec<(usize, usize)>> = Vec::with_capacity(saved.active_experts.len());

    for ex in saved.active_experts {
        let e = ex.expert_idx;
        let idx_gpu = upload_ids_1d(&ex.token_indices, &device);
        let gates_gpu = upload_f32_col(&ex.eff_gates, &device);
        let dy_e = d_out_2d.clone().select(0, idx_gpu.clone()); // [n_e, D] f32

        // 1. Effective gate gradient: d_eff_g = sum_d(dy_e * y_e)
        let dg_e = dy_e
            .clone()
            .mul(ex.y_e_f32)
            .sum_dim(1)
            .reshape([ex.token_indices.len()]);
        dg_gpu_parts.push(dg_e);
        dg_slot_maps.push(ex.token_k_slots);

        // 2. Expert SwiGLU 2D Tensor-Core backward
        let w_gate_name = format!("{prefix}.moe.experts.{e}.gate_proj.weight");
        let w_up_name = format!("{prefix}.moe.experts.{e}.up_proj.weight");
        let w_down_name = format!("{prefix}.moe.experts.{e}.down_proj.weight");
        let w_gate = params[&w_gate_name].clone();
        let w_up = params[&w_up_name].clone();
        let w_down = params[&w_down_name].clone();

        let dy_weighted_c = cast_to(dy_e.mul(gates_gpu), dt);
        let (d_act_e, dw_down) = linear_2d_bwd(dy_weighted_c, ex.act_e_c, w_down, dt);
        let (d_gate_e, d_up_e) = fused_swiglu_bwd(ex.gate_e_c, ex.up_e_c, d_act_e);
        let (dz_g_e, dw_gate) = linear_2d_bwd(d_gate_e, ex.z_e_c.clone(), w_gate, dt);
        let (dz_u_e, dw_up) = linear_2d_bwd(d_up_e, ex.z_e_c, w_up, dt);

        let dz_e_f32 = cast_to(dz_g_e.add(dz_u_e), DType::F32);
        d_z2_f32 = d_z2_f32.select_assign(0, idx_gpu, dz_e_f32, IndexingUpdateOp::Add);

        grad_list.push((w_down_name, dw_down));
        grad_list.push((w_gate_name, dw_gate));
        grad_list.push((w_up_name, dw_up));
    }

    // 3. Single batched download of all effective gate gradients
    let mut deff_g_table = vec![0.0_f32; n * k_top];
    if !dg_gpu_parts.is_empty() {
        let all_dg = download_f32(Tensor::cat(dg_gpu_parts, 0));
        let mut cursor = 0usize;
        for slots in dg_slot_maps {
            for (tok_i, k_m) in slots {
                deff_g_table[tok_i * k_top + k_m] = all_dg[cursor];
                cursor += 1;
            }
        }
    }

    // 4. Per-loop bounded alpha backward: eff_g = base_g * 2*tanh(0.5*alpha)
    let mut dbase_g_table = vec![0.0_f32; n * k_top];
    if let Some(a_vals) = &saved.alpha_vals {
        let mut d_alpha = vec![0.0_f32; saved.alpha_total_slots * e_num];
        let slot_off = saved.alpha_slot * e_num;
        let mut alpha_scale = vec![1.0_f32; e_num];
        let mut dscale_da = vec![0.0_f32; e_num];
        for e in 0..e_num {
            let t = (0.5_f32 * a_vals[slot_off + e]).tanh();
            alpha_scale[e] = 2.0_f32 * t;
            dscale_da[e] = 1.0_f32 - t * t; // d/da [2*tanh(0.5*a)] = sech^2(0.5*a)
        }
        for i in 0..n {
            for m in 0..k_top {
                let idx = i * k_top + m;
                let ex = saved.topk_indices[idx];
                let dg_eff = deff_g_table[idx];
                dbase_g_table[idx] = dg_eff * alpha_scale[ex];
                d_alpha[slot_off + ex] += dg_eff * saved.topk_base_g[idx] * dscale_da[ex];
            }
        }
        let d_alpha_gpu = Tensor::<1>::from_data(TensorData::new(d_alpha, [saved.alpha_total_slots * e_num]), &device);
        grad_list.push((format!("{prefix}.moe.alpha"), d_alpha_gpu));
    } else {
        dbase_g_table.copy_from_slice(&deff_g_table);
    }

    // 5. Build dP [N, E] = mean-reduced load-balance aux grad + top-k cap Jacobian -> d_logits [N, E]
    let aux_coef = if e_num > 1 && moe.aux_loss_weight > 0.0 {
        loss_scale * moe.aux_loss_weight * inv_calls * (e_num as f32) / (n as f32)
    } else {
        0.0_f32
    };
    let bce_coef = if saved.domain_targets.is_some() && saved.router_bce_weight > 0.0 {
        loss_scale * saved.router_bce_weight * inv_calls / (n as f32)
    } else {
        0.0_f32
    };

    let mut d_logits = vec![0.0_f32; n * e_num];
    let mut dp_row = vec![0.0_f32; e_num];
    let mut d_bias = vec![0.0_f32; e_num];

    for i in 0..n {
        let p_row = &saved.router_probs[i * e_num..(i + 1) * e_num];
        for e in 0..e_num {
            dp_row[e] = aux_coef * saved.expert_fracs[e];
        }

        let tk_idx = &saved.topk_indices[i * k_top..(i + 1) * k_top];
        let tk_raw = &saved.topk_raw_g[i * k_top..(i + 1) * k_top];
        let tk_dg = &dbase_g_table[i * k_top..(i + 1) * k_top];

        let g_sum: f32 = tk_raw.iter().sum();
        let (renorm_c, denom) = match moe.mode {
            MoeMode::TopKSparse if g_sum > 0.0 => (Some(1.0_f32), g_sum + 1.0e-9_f32),
            MoeMode::FrozenAnchorDelta => match moe.max_gate_sum {
                Some(cap) if g_sum > cap => (Some(cap), g_sum),
                _ => (None, 1.0_f32),
            },
            _ => (None, 1.0_f32),
        };

        if let Some(c) = renorm_c {
            let dot: f32 = (0..k_top).map(|m| tk_dg[m] * tk_raw[m]).sum();
            let inv_s = 1.0_f32 / denom;
            for m in 0..k_top {
                dp_row[tk_idx[m]] += c * inv_s * (tk_dg[m] - dot * inv_s);
            }
        } else {
            for m in 0..k_top {
                dp_row[tk_idx[m]] += tk_dg[m];
            }
        }

        let out_row = &mut d_logits[i * e_num..(i + 1) * e_num];
        match saved.router_mode {
            MoeRouterMode::Softmax => {
                // Exact softmax backward: dR_e = P_e * (dP_e - sum_j P_j * dP_j)
                let p_dot_dp: f32 = (0..e_num).map(|e| p_row[e] * dp_row[e]).sum();
                for e in 0..e_num {
                    out_row[e] = p_row[e] * (dp_row[e] - p_dot_dp);
                }
            }
            MoeRouterMode::CosineSigmoid => {
                // Independent sigmoid backward: dL_e = dP_e * p_e * (1 - p_e)
                for e in 0..e_num {
                    let dl = dp_row[e] * p_row[e] * (1.0_f32 - p_row[e]);
                    out_row[e] = dl;
                }
                // Optional Domain BCE gradient on expert 0: dL_0 += bce_coef * (p_0 - target_i)
                if let Some(tgts) = &saved.domain_targets {
                    out_row[0] += bce_coef * (p_row[0] - tgts[i]);
                }
                for e in 0..e_num {
                    d_bias[e] += out_row[e];
                }
            }
        }
    }

    let d_logits_gpu = Tensor::<2>::from_data(TensorData::new(d_logits, [n, e_num]), &device);
    match saved.router_mode {
        MoeRouterMode::Softmax => {
            let router_name = format!("{prefix}.moe.router.weight");
            let w_router = params[&router_name].clone();
            let (dz_router, dw_router) = linear_2d_bwd(d_logits_gpu, saved.z2_f32, w_router, DType::F32);
            grad_list.push((router_name, dw_router));
            (d_z2_f32.add(dz_router), grad_list)
        }
        MoeRouterMode::CosineSigmoid => {
            let h_norm = saved.h_norm.expect("h_norm");
            let h_inv = saved.h_inv.expect("h_inv");
            let k_norm = saved.k_norm.expect("k_norm");
            let k_inv = saved.k_inv.expect("k_inv");

            let d_cos = d_logits_gpu.mul_scalar(moe.router_temperature); // [N, E]
            let d_h_norm = d_cos.clone().matmul(k_norm.clone()); // [N, D]
            let d_k_norm = d_cos.transpose().matmul(h_norm.clone()); // [E, D]

            // Exact L2-normalization Jacobians:
            //   d_h = (d_h_norm - <d_h_norm, h_norm> * h_norm) * h_inv
            let h_dot = d_h_norm.clone().mul(h_norm.clone()).sum_dim(1); // [N, 1]
            let dz_router = d_h_norm.sub(h_norm.mul(h_dot)).mul(h_inv);

            let k_dot = d_k_norm.clone().mul(k_norm.clone()).sum_dim(1); // [E, 1]
            let dk_keys = d_k_norm
                .sub(k_norm.mul(k_dot))
                .mul(k_inv)
                .reshape([e_num * d]);

            let dbias_gpu = Tensor::<1>::from_data(TensorData::new(d_bias, [e_num]), &device);
            grad_list.push((format!("{prefix}.moe.router.keys"), dk_keys));
            grad_list.push((format!("{prefix}.moe.router.bias"), dbias_gpu));
            (d_z2_f32.add(dz_router), grad_list)
        }
    }
}
