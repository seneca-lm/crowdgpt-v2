use cg_proto::{BlockSection, ModelSpec, MoeInitMode, MoeMode, MoeRouterMode};
use std::collections::BTreeMap;

/// Canonical parameter descriptor with exact HuggingFace multi-dimensional tensor shape.
#[derive(Debug, Clone)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub is_1d_control: bool,
}

impl ParamSpec {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Deterministic xorshift64 + Box-Muller initializer for reproducible benchmarks & training.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }
    fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        z * std
    }
}

/// Returns full canonical parameter descriptors (name, HF shape, is_1d_control) in exact
/// Crowd-v1.7 / Crowd-v2 parameter order (matches `model.named_parameters()`).
pub fn parameter_specs(spec: &ModelSpec) -> Vec<ParamSpec> {
    let d = spec.hidden_size;
    let ff = spec.intermediate_size;
    let nh = spec.num_attention_heads;
    let nk = spec.num_key_value_heads;
    let hd = spec.head_dim;
    let inner = nh * hd;

    let mut list = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, is_1d_control: bool| {
        list.push(ParamSpec {
            name,
            shape,
            is_1d_control,
        });
    };

    push("embed_tokens.weight".into(), vec![spec.vocab_size, d], false);

    let has_dense_anchor = spec
        .moe
        .as_ref()
        .is_none_or(|m| m.mode != MoeMode::TopKSparse);

    let mut first_gqa = true;
    let mut add_block = |prefix: &str, section: BlockSection, idx: usize| {
        // Exact PyTorch `nn.Module.named_parameters()` order on `_v17_Block`:
        // 1. Direct `nn.Parameter` attributes FIRST (`loop_film_*`, `v_res_alpha`),
        // 2. Child `nn.Module` attributes SECOND (`norm1`, `norm2`, attn/deltanet, MLP, MoE).
        let uses_dn = spec.block_uses_deltanet(section, idx);
        if section == BlockSection::Core && spec.use_loop_film {
            push(format!("{prefix}.loop_film_attn"), vec![spec.max_loops, d], true);
            push(format!("{prefix}.loop_film_mlp"), vec![spec.max_loops, d], true);
        }
        if !uses_dn {
            if !first_gqa && spec.use_value_residual {
                push(format!("{prefix}.v_res_alpha"), vec![1], true);
            }
            first_gqa = false;
        }
        push(format!("{prefix}.norm1.weight"), vec![d], true);
        push(format!("{prefix}.norm2.weight"), vec![d], true);
        if uses_dn {
            push(format!("{prefix}.deltanet.q_proj.weight"), vec![inner, d], false);
            push(format!("{prefix}.deltanet.k_proj.weight"), vec![inner, d], false);
            push(format!("{prefix}.deltanet.v_proj.weight"), vec![inner, d], false);
            push(format!("{prefix}.deltanet.g_proj.weight"), vec![inner, d], false);
            push(format!("{prefix}.deltanet.alpha_proj.weight"), vec![nh, d], true);
            push(format!("{prefix}.deltanet.alpha_proj.bias"), vec![nh], true);
            push(format!("{prefix}.deltanet.beta_proj.weight"), vec![nh, d], true);
            push(format!("{prefix}.deltanet.beta_proj.bias"), vec![nh], true);
            push(format!("{prefix}.deltanet.o_norm.weight"), vec![hd], true);
            push(format!("{prefix}.deltanet.proj.weight"), vec![d, inner], false);
        } else {
            push(format!("{prefix}.q_proj.weight"), vec![inner, d], false);
            push(format!("{prefix}.k_proj.weight"), vec![nk * hd, d], false);
            push(format!("{prefix}.v_proj.weight"), vec![nk * hd, d], false);
            push(format!("{prefix}.o_proj.weight"), vec![d, inner], false);
            if spec.qk_norm {
                push(format!("{prefix}.q_norm.weight"), vec![hd], true);
                push(format!("{prefix}.k_norm.weight"), vec![hd], true);
            }
            if spec.gqa_output_gate {
                push(format!("{prefix}.o_gate_proj.weight"), vec![nh, d], true);
            }
        }
        if has_dense_anchor {
            push(format!("{prefix}.gate_proj.weight"), vec![ff, d], false);
            push(format!("{prefix}.up_proj.weight"), vec![ff, d], false);
            push(format!("{prefix}.down_proj.weight"), vec![d, ff], false);
        }
        if let Some(moe) = &spec.moe {
            if moe.applies_to_section(section) {
                let eff = moe.expert_intermediate_size;
                // Keep all router & alpha control tensors in FP32 (`is_1d_control = true`)
                match moe.router_mode {
                    MoeRouterMode::Softmax => {
                        push(format!("{prefix}.moe.router.weight"), vec![moe.num_experts, d], true);
                    }
                    MoeRouterMode::CosineSigmoid => {
                        push(format!("{prefix}.moe.router.keys"), vec![moe.num_experts, d], true);
                        push(format!("{prefix}.moe.router.bias"), vec![moe.num_experts], true);
                        if moe.use_load_bias {
                            push(format!("{prefix}.moe.router.load_bias"), vec![moe.num_experts], true);
                        }
                    }
                }
                if moe.per_loop_alpha {
                    let slots = if section == BlockSection::Core { spec.max_loops } else { 1 };
                    push(format!("{prefix}.moe.alpha"), vec![slots, moe.num_experts], true);
                }
                for e in 0..moe.num_experts {
                    push(
                        format!("{prefix}.moe.experts.{e}.gate_proj.weight"),
                        vec![eff, d],
                        false,
                    );
                    push(
                        format!("{prefix}.moe.experts.{e}.up_proj.weight"),
                        vec![eff, d],
                        false,
                    );
                    push(
                        format!("{prefix}.moe.experts.{e}.down_proj.weight"),
                        vec![d, eff],
                        false,
                    );
                }
            }
        }
    };

    for i in 0..spec.num_entry_layers {
        add_block(&format!("entry_blocks.{i}"), BlockSection::Entry, i);
    }
    for i in 0..spec.num_core_layers {
        add_block(&format!("core_blocks.{i}"), BlockSection::Core, i);
    }
    for i in 0..spec.num_exit_layers {
        add_block(&format!("exit_blocks.{i}"), BlockSection::Exit, i);
    }

    // Exact PyTorch CrowdV17 module registration order:
    // loop_cond (direct params: loop_emb, loop_alpha; child: loop_norm)
    push("loop_cond.loop_emb".into(), vec![spec.max_loops, d], true);
    push("loop_cond.loop_alpha".into(), vec![spec.max_loops], true);
    push("loop_cond.loop_norm.weight".into(), vec![d], true);

    // Final RMSNorm
    push("norm.weight".into(), vec![d], true);

    // Exit MTP head (registered before engram in CrowdV17)
    if spec.mtp_weight > 0.0 {
        push("mtp_head.norm_h.weight".into(), vec![d], true);
        push("mtp_head.norm_e.weight".into(), vec![d], true);
        push("mtp_head.proj.weight".into(), vec![d, 2 * d], false);
        push("mtp_head.out_norm.weight".into(), vec![d], true);
    }

    // Compact Engram core params (direct param `gate` before child `norm` and `proj`;
    // `engram.table.weight` lives in its separate CPU-offloaded blob)
    if let Some(eg) = &spec.engram {
        push("engram.gate".into(), vec![1], true);
        push("engram.norm.weight".into(), vec![eg.dim], true);
        push("engram.proj.weight".into(), vec![d, eg.dim], false);
    }

    list
}

/// Returns `(name, numel, is_1d_control)` in exact canonical Crowd-v1.7 / Crowd-v2 parameter order.
pub fn parameter_layout(spec: &ModelSpec) -> Vec<(String, usize, bool)> {
    parameter_specs(spec)
        .into_iter()
        .map(|p| {
            let numel = p.numel();
            (p.name, numel, p.is_1d_control)
        })
        .collect()
}

/// Initializes deterministic model weights matching Crowd-v1.7 / Crowd-v2 init invariants (parallelized).
pub fn init_deterministic(spec: &ModelSpec, seed: u64) -> (BTreeMap<String, Vec<f32>>, Option<Vec<f32>>) {
    use rayon::prelude::*;
    let layout = parameter_layout(spec);
    let moe_zero_down = spec
        .moe
        .as_ref()
        .is_some_and(|m| m.init_mode == MoeInitMode::ZeroDown);
    let moe_init_alpha = spec.moe.as_ref().map_or(1.0_f32, |m| m.init_alpha);
    let kaiming_std = 1.0_f32 / (spec.hidden_size.max(1) as f32).sqrt();
    let pairs: Vec<(String, Vec<f32>)> = layout
        .into_par_iter()
        .enumerate()
        .map(|(idx, (name, numel, _is_1d))| {
            let mut rng = Rng(seed.max(1).wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let data = if name.ends_with("norm.weight")
                || name.ends_with("norm1.weight")
                || name.ends_with("norm2.weight")
                || name.ends_with("q_norm.weight")
                || name.ends_with("k_norm.weight")
                || name.ends_with("o_norm.weight")
                || name.ends_with("norm_h.weight")
                || name.ends_with("norm_e.weight")
                || name.ends_with("out_norm.weight")
            {
                vec![1.0_f32; numel]
            } else if name.ends_with("loop_film_attn")
                || name.ends_with("loop_film_mlp")
                || name == "loop_cond.loop_emb"
                || name == "engram.gate"
                || name.ends_with("v_res_alpha")
                || name.ends_with(".o_gate_proj.weight")
                || name.ends_with(".moe.router.load_bias")
            {
                vec![0.0_f32; numel]
            } else if name.ends_with(".moe.router.bias") {
                // Match Python CosineSigmoidRouter default init_bias = -1.0 (starts conservative/null on OOD)
                vec![-1.0_f32; numel]
            } else if name.ends_with(".moe.alpha") {
                vec![moe_init_alpha; numel]
            } else if moe_zero_down && name.contains(".moe.experts.") && name.ends_with(".down_proj.weight") {
                // Bit-exact Step-0 identity to the frozen anchor!
                vec![0.0_f32; numel]
            } else if moe_zero_down && name.contains(".moe.experts.") && (name.ends_with(".gate_proj.weight") || name.ends_with(".up_proj.weight")) {
                (0..numel).map(|_| rng.normal(kaiming_std)).collect()
            } else if name == "loop_cond.loop_alpha" {
                vec![0.8_f32; numel]
            } else if name.ends_with("alpha_proj.bias") {
                vec![2.8_f32; numel]
            } else if name.ends_with("beta_proj.bias") {
                vec![-1.6_f32; numel]
            } else if name == "engram.proj.weight"
                || name.ends_with(".moe.router.weight")
                || name.ends_with(".moe.router.keys")
            {
                (0..numel).map(|_| rng.normal(0.01)).collect()
            } else {
                (0..numel).map(|_| rng.normal(0.02)).collect()
            };
            (name, data)
        })
        .collect();
    let core: BTreeMap<String, Vec<f32>> = pairs.into_iter().collect();

    let engram_table = spec.engram.as_ref().map(|eg| {
        let n = eg.buckets * eg.dim;
        let mut v = vec![0.0_f32; n];
        v.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let x = ((i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed)) >> 33;
            *slot = ((x as f32 / ((1u32 << 31) as f32)) - 0.5) * 0.02;
        });
        v
    });

    (core, engram_table)
}
