//! Coarse-Grained Zero-Autodiff MoE-FFN Slot (Top-K Router + Load-Balancing Aux-Loss).
//!
//! Supports BOTH:
//! - `MoeMode::FrozenAnchorDelta` (Blueprint C): dense anchor SwiGLU FFN + Top-K sparse Delta
//!   Experts overlay with optional `max_gate_sum` cap and optional `freeze_anchor`.
//! - `MoeMode::TopKSparse`: pure Top-K sparse MoE with renormalized routing gates.
//!
//! Runs 100% Zero-Autodiff using our fused CubeCL SwiGLU kernel + 2D Tensor-Core GEMMs
//! (`linear_2d_fwd` / `linear_2d_bwd`), with exact analytical router + Switch-Transformer
//! load-balancing aux-loss gradients verified by Rust FP64 finite-difference gradcheck.

use crate::cache::download_f32;
use crate::kernels::fused_block_ops::{
    cast_to, fused_swiglu_bwd, fused_swiglu_fwd, linear_2d_bwd, linear_2d_fwd,
};
use burn::tensor::{DType, IndexingUpdateOp, Int, Tensor, TensorData, activation::softmax};
use cg_proto::{MoeMode, MoeSpec};
use std::collections::BTreeMap;

/// Compact saved state per active expert in one MoE layer (zero Burn autodiff!).
pub struct ExpertSaved {
    pub expert_idx: usize,
    pub token_indices: Vec<i64>,
    pub gates: Vec<f32>,
    /// Slot `(token_idx, k_pos)` so backward maps `d_g_e` back to `[N, K]` with zero search.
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
    pub router_probs: Vec<f32>,      // [N * E] f32
    pub topk_indices: Vec<usize>,    // [N * K]
    pub topk_probs: Vec<f32>,        // [N * K]
    pub expert_fracs: Vec<f32>,      // [E] f_e
    pub z2_f32: Tensor<2>,           // [N, D] f32 (for router linear backward)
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
/// Inputs:
/// - `z2_c`: `[N, D]` in `compute_dtype` (output of `norm2`)
/// - `params`: map containing `{prefix}.moe.router.weight` and `{prefix}.moe.experts.{e}.{gate,up,down}_proj.weight`
///
/// Returns `(moe_out [N, D] f32, aux_loss f32, optional MoeSaved)`.
#[allow(clippy::too_many_arguments)]
pub fn moe_ffn_fwd(
    z2_c: Tensor<2>,
    prefix: &str,
    moe: &MoeSpec,
    params: &BTreeMap<String, Tensor<1>>,
    dt: DType,
    save: bool,
) -> (Tensor<2>, f32, Option<MoeSaved>) {
    let [n, d] = z2_c.dims();
    let e_num = moe.num_experts;
    let k_top = moe.top_k.min(e_num).max(1);
    let device = z2_c.device();

    // 1. Router logits & softmax in FP32 for exact routing stability
    let z2_f32 = cast_to(z2_c.clone(), DType::F32);
    let w_router = params[&format!("{prefix}.moe.router.weight")].clone();
    let logits = linear_2d_fwd(z2_f32.clone(), w_router, DType::F32); // [N, E]
    let probs_t = softmax(logits, 1); // [N, E] f32
    let probs = download_f32(probs_t);

    // 2. Deterministic Top-K selection, gate normalization/cap, and Switch aux-loss on CPU
    let mut topk_indices = vec![0usize; n * k_top];
    let mut topk_probs = vec![0.0_f32; n * k_top];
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
        order.sort_by(|&a, &b| {
            row[b]
                .total_cmp(&row[a])
                .then_with(|| a.cmp(&b))
        });

        let mut p_sum = 0.0_f32;
        for m in 0..k_top {
            let ex = order[m];
            let p = row[ex];
            topk_indices[i * k_top + m] = ex;
            topk_probs[i * k_top + m] = p;
            p_sum += p;
            expert_counts[ex] += 1;
        }

        let scale = match moe.mode {
            MoeMode::TopKSparse => 1.0_f32 / (p_sum + 1.0e-9_f32),
            MoeMode::FrozenAnchorDelta => match moe.max_gate_sum {
                Some(cap) if p_sum > cap => cap / p_sum,
                _ => 1.0_f32,
            },
            MoeMode::Dense => 0.0_f32,
        };

        for m in 0..k_top {
            let ex = topk_indices[i * k_top + m];
            let g = topk_probs[i * k_top + m] * scale;
            bucket_tokens[ex].push(i as i64);
            bucket_gates[ex].push(g);
            bucket_slots[ex].push((i, m));
        }
    }

    let inv_n = 1.0_f32 / (n as f32);
    let inv_nk = 1.0_f32 / ((n * k_top) as f32);
    let mut expert_fracs = vec![0.0_f32; e_num];
    let mut aux_dot = 0.0_f32;
    for e in 0..e_num {
        let f_e = (expert_counts[e] as f32) * inv_nk;
        let p_bar = mean_probs[e] * inv_n;
        expert_fracs[e] = f_e;
        aux_dot += f_e * p_bar;
    }
    let aux_loss = moe.aux_loss_weight * (e_num as f32) * aux_dot;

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
                gates: std::mem::take(&mut bucket_gates[e]),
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
            router_probs: probs,
            topk_indices,
            topk_probs,
            expert_fracs,
            z2_f32,
            active_experts,
        })
    } else {
        None
    };

    (moe_out, aux_loss, saved)
}

/// Zero-Autodiff MoE FFN Backward.
///
/// Returns `(d_z2_f32 [N, D], param_grads: Vec<(name, Tensor<1>)>)`.
/// Correctly incorporates `loss_scale` into the Switch-Transformer aux-loss gradient so
/// FP16 `GradScaler` unscales both main CE and MoE aux-loss identically.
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
    let device = d_out_2d.device();

    let mut d_z2_f32 = Tensor::<2>::zeros([n, d], &device);
    let mut grad_list: Vec<(String, Tensor<1>)> = Vec::new();

    // Collect `d_g_e` GPU vectors and download ONCE after the expert loop (1 single sync!)
    let mut dg_gpu_parts: Vec<Tensor<1>> = Vec::with_capacity(saved.active_experts.len());
    let mut dg_slot_maps: Vec<Vec<(usize, usize)>> = Vec::with_capacity(saved.active_experts.len());

    for ex in saved.active_experts {
        let e = ex.expert_idx;
        let idx_gpu = upload_ids_1d(&ex.token_indices, &device);
        let gates_gpu = upload_f32_col(&ex.gates, &device);
        let dy_e = d_out_2d.clone().select(0, idx_gpu.clone()); // [n_e, D] f32

        // 1. Gate gradient: d_g = sum_d(dy_e * y_e)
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

    // 3. Single batched download of all gate gradients -> exact router + aux-loss backward!
    let mut dg_table = vec![0.0_f32; n * k_top];
    if !dg_gpu_parts.is_empty() {
        let all_dg = download_f32(Tensor::cat(dg_gpu_parts, 0));
        let mut cursor = 0usize;
        for slots in dg_slot_maps {
            for (tok_i, k_m) in slots {
                dg_table[tok_i * k_top + k_m] = all_dg[cursor];
                cursor += 1;
            }
        }
    }

    // Build dP [N, E] = aux_loss grad + top-k gate Jacobian
    let aux_coef = loss_scale * moe.aux_loss_weight * (e_num as f32) / (n as f32);
    let mut d_logits = vec![0.0_f32; n * e_num];
    let mut dp_row = vec![0.0_f32; e_num];

    for i in 0..n {
        let p_row = &saved.router_probs[i * e_num..(i + 1) * e_num];
        for e in 0..e_num {
            dp_row[e] = aux_coef * saved.expert_fracs[e];
        }

        let tk_idx = &saved.topk_indices[i * k_top..(i + 1) * k_top];
        let tk_p = &saved.topk_probs[i * k_top..(i + 1) * k_top];
        let tk_dg = &dg_table[i * k_top..(i + 1) * k_top];

        let p_sum: f32 = tk_p.iter().sum();
        let (renorm_c, denom) = match moe.mode {
            MoeMode::TopKSparse => (Some(1.0_f32), p_sum + 1.0e-9_f32),
            MoeMode::FrozenAnchorDelta => match moe.max_gate_sum {
                Some(cap) if p_sum > cap => (Some(cap), p_sum),
                _ => (None, 1.0_f32),
            },
            MoeMode::Dense => (None, 1.0_f32),
        };

        if let Some(c) = renorm_c {
            let dot: f32 = (0..k_top).map(|m| tk_dg[m] * tk_p[m]).sum();
            let inv_s = 1.0_f32 / denom;
            for m in 0..k_top {
                dp_row[tk_idx[m]] += c * inv_s * (tk_dg[m] - dot * inv_s);
            }
        } else {
            for m in 0..k_top {
                dp_row[tk_idx[m]] += tk_dg[m];
            }
        }

        // Exact softmax backward: dR_e = P_e * (dP_e - sum_j P_j * dP_j)
        let p_dot_dp: f32 = (0..e_num).map(|e| p_row[e] * dp_row[e]).sum();
        let out_row = &mut d_logits[i * e_num..(i + 1) * e_num];
        for e in 0..e_num {
            out_row[e] = p_row[e] * (dp_row[e] - p_dot_dp);
        }
    }

    let d_logits_gpu = Tensor::<2>::from_data(TensorData::new(d_logits, [n, e_num]), &device);
    let router_name = format!("{prefix}.moe.router.weight");
    let w_router = params[&router_name].clone();
    let (dz_router, dw_router) = linear_2d_bwd(d_logits_gpu, saved.z2_f32, w_router, DType::F32);
    grad_list.push((router_name, dw_router));

    (d_z2_f32.add(dz_router), grad_list)
}
