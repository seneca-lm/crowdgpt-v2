use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockSection {
    Entry,
    Core,
    Exit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngramSpec {
    pub buckets: usize,
    pub dim: usize,
    /// 1-indexed entry layer after which Engram residual is injected (v1.7 = 2).
    pub layer: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeMode {
    Dense,
    FrozenAnchorDelta,
    TopKSparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorFreezePolicy {
    /// No weights frozen (full fine-tune / from-scratch training).
    #[default]
    None,
    /// Legacy v0.1.x policy: freezes ONLY the dense anchor FFN projections (`gate/up/down_proj`).
    FfnOnly,
    /// Production Option-A policy: freezes EVERY non-MoE anchor parameter (embeddings, attention,
    /// DeltaNet, dense FFN, norms, loop conditioner, MTP, AND CPU-offloaded Engram table!).
    FullAnchor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeRouterMode {
    /// Legacy linear + softmax router (sums to 1; `max_gate_sum <= 1` is inert).
    #[default]
    Softmax,
    /// Crowd-v1.7/v1.8 Option-A router: L2-normalized cosine similarity `temperature * <norm(h), norm(K)> + bias`,
    /// independent sigmoid gates, hard null-gate suppression `< null_threshold` at Eval (smooth sigmoid at Train),
    /// selection-only DeepSeek-V3 `load_bias`, and active `max_gate_sum` budget cap!
    CosineSigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeInitMode {
    /// Legacy random initialization of all three expert projections.
    #[default]
    Random,
    /// LoRA-style Zero-Output Init: Kaiming `gate_proj`/`up_proj`, exact `0.0` `down_proj`,
    /// `alpha = init_alpha` -> bit-exact Step-0 identity to the frozen anchor!
    ZeroDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeTargetSections {
    /// Legacy placement on all Entry + Core + Exit blocks.
    #[default]
    AllBlocks,
    /// Option-A 14-block Core + Exit placement (leaves Entry blocks pure anchor; saves +2.37 GiB on 30x1536).
    CoreAndExit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeSpec {
    pub mode: MoeMode,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_intermediate_size: usize,
    /// Optional residual gate-sum budget cap (prevents double-counting when merging specialists).
    pub max_gate_sum: Option<f32>,
    /// Switch-Transformer load-balancing auxiliary loss weight (default 0.01).
    #[serde(default = "default_moe_aux_loss_weight")]
    pub aux_loss_weight: f32,
    /// Legacy flag: if true in `FrozenAnchorDelta` mode and `anchor_freeze_policy` is `None`,
    /// maps to `AnchorFreezePolicy::FfnOnly` for backward compatibility with existing configs.
    #[serde(default)]
    pub freeze_anchor: bool,
    /// Explicit freeze policy (`None` | `FfnOnly` | `FullAnchor`). Overrides `freeze_anchor` when set.
    #[serde(default)]
    pub anchor_freeze_policy: Option<AnchorFreezePolicy>,
    /// Routing formulation (`Softmax` legacy vs `CosineSigmoid` Option-A).
    #[serde(default)]
    pub router_mode: MoeRouterMode,
    /// Null-gate threshold in `CosineSigmoid` mode: hard zero-suppression below threshold at Eval;
    /// smooth sigmoid retained during training (`TrainCached` / `TrainRecompute`).
    #[serde(default = "default_null_threshold")]
    pub null_threshold: f32,
    /// Cosine logit scale in `CosineSigmoid` mode (default 10.0, matching Python `CosineSigmoidRouter`).
    #[serde(default = "default_router_temperature")]
    pub router_temperature: f32,
    /// DeepSeek-V3 selection-only load-balance bias (updated outside AdamW & outer momentum).
    #[serde(default)]
    pub use_load_bias: bool,
    /// Per-loop bounded residual scale `2 * tanh(0.5 * alpha[loop_slot, e])`.
    #[serde(default)]
    pub per_loop_alpha: bool,
    /// Initial value of `alpha` when `per_loop_alpha` is enabled (default 1.0).
    #[serde(default = "default_init_alpha")]
    pub init_alpha: f32,
    /// Expert weight initialization (`Random` legacy vs `ZeroDown` bit-exact Step-0 identity).
    #[serde(default)]
    pub init_mode: MoeInitMode,
    /// Which physical sections receive MoE FFN overlays (`AllBlocks` legacy vs `CoreAndExit` Option-A).
    #[serde(default)]
    pub target_sections: MoeTargetSections,
}

impl MoeSpec {
    /// Resolves effective freeze policy while preserving 100% backward compatibility with old specs.
    pub fn effective_freeze_policy(&self) -> AnchorFreezePolicy {
        if let Some(p) = self.anchor_freeze_policy {
            p
        } else if self.mode == MoeMode::FrozenAnchorDelta && self.freeze_anchor {
            AnchorFreezePolicy::FfnOnly
        } else {
            AnchorFreezePolicy::None
        }
    }

    pub fn applies_to_section(&self, section: BlockSection) -> bool {
        if self.mode == MoeMode::Dense {
            return false;
        }
        match self.target_sections {
            MoeTargetSections::AllBlocks => true,
            MoeTargetSections::CoreAndExit => section != BlockSection::Entry,
        }
    }
}

fn default_moe_aux_loss_weight() -> f32 {
    0.01
}

fn default_null_threshold() -> f32 {
    0.5
}

fn default_router_temperature() -> f32 {
    10.0
}

fn default_init_alpha() -> f32 {
    1.0
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Declarative, config-driven architecture contract for CrowdGPT v2.
/// Covers Dense, Looped Dense, Hybrid GQA + Gated DeltaNet, CPU-Engram, MTP, and MoE FFN slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_entry_layers: usize,
    pub num_core_layers: usize,
    pub num_exit_layers: usize,
    pub num_loops: usize,
    pub max_loops: usize,
    pub native_context_length: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub qk_norm: bool,
    pub use_loop_film: bool,
    pub use_value_residual: bool,
    pub use_deltanet: bool,
    /// Every N-th core layer uses full GQA; remaining core layers use Gated DeltaNet (v1.7 = 4 -> 3:1).
    pub deltanet_full_every: usize,
    pub deltanet_chunk_size: usize,
    pub engram: Option<EngramSpec>,
    pub mtp_weight: f32,
    pub z_loss_weight: f32,
    pub chunked_ce_tokens: usize,
    pub tie_word_embeddings: bool,
    pub moe: Option<MoeSpec>,
    /// Optional Crowd-v1.8 identity-init per-head GQA output gate `2*sigmoid(h @ Wg)` (`Wg = 0` init).
    #[serde(default, skip_serializing_if = "is_false")]
    pub gqa_output_gate: bool,
    /// Optional explicit 1-indexed Core layer list that use full/windowed GQA instead of DeltaNet
    /// (e.g. `Some(vec![2, 5, 8])` for Crowd-v1.8 `{2,5,8}`; `None` uses `deltanet_full_every`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_gqa_layers: Option<Vec<usize>>,
    /// Optional per-loop sliding attention window for Core GQA blocks (`0` = full causal, `W > 0` =
    /// last `W` keys inclusive `[max(0, q - (W - 1))..=q]`). E.g. `Some(vec![512, 0])` for
    /// Loop-0 local -> Loop-1 global! `None` = full causal everywhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_gqa_window_by_loop: Option<Vec<usize>>,
}

impl ModelSpec {
    /// Exact production Crowd-v1.7 1.01B architecture (661M core + 350M CPU-offloadable Engram).
    pub fn crowd_v1_7() -> Self {
        Self {
            name: "crowd-v1.7-1b".into(),
            vocab_size: 65_536,
            hidden_size: 1536,
            intermediate_size: 4352,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 96,
            num_entry_layers: 6,
            num_core_layers: 8,
            num_exit_layers: 6,
            num_loops: 2,
            max_loops: 3,
            native_context_length: 4096,
            max_position_embeddings: 16_384,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            use_loop_film: true,
            use_value_residual: true,
            use_deltanet: true,
            deltanet_full_every: 4,
            deltanet_chunk_size: 64,
            engram: Some(EngramSpec {
                buckets: 683_593,
                dim: 512,
                layer: 2,
            }),
            mtp_weight: 0.2,
            z_loss_weight: 1e-4,
            chunked_ce_tokens: 512,
            tie_word_embeddings: true,
            moe: None,
            gqa_output_gate: false,
            core_gqa_layers: None,
            core_gqa_window_by_loop: None,
        }
    }

    /// Crowd-v1.8 candidate: v1.7 1B backbone + identity-init per-head GQA output gate (`+0.34M` params).
    pub fn crowd_v1_8_gated() -> Self {
        let mut s = Self::crowd_v1_7();
        s.name = "crowd-v1.8-gated".into();
        s.gqa_output_gate = true;
        s
    }

    /// Crowd-v1.8 candidate: `{2, 5, 8}` Core GQA placement (`-5.95M` ungated / `-5.58M` gated params vs v1.7).
    pub fn crowd_v1_8_258(gated: bool) -> Self {
        let mut s = Self::crowd_v1_7();
        s.name = if gated {
            "crowd-v1.8-gated-258".into()
        } else {
            "crowd-v1.8-258".into()
        };
        s.gqa_output_gate = gated;
        s.core_gqa_layers = Some(vec![2, 5, 8]);
        s
    }

    /// Crowd-v1.8 candidate: Loop-0 sliding window `W=512` -> Loop-1 full global `W=0` on Core GQA
    /// (`0` extra params when ungated; exact `O(T*W)` Loop-0 attention!).
    pub fn crowd_v1_8_win512(gated: bool) -> Self {
        let mut s = Self::crowd_v1_7();
        s.name = if gated {
            "crowd-v1.8-gated-win512".into()
        } else {
            "crowd-v1.8-win512".into()
        };
        s.gqa_output_gate = gated;
        s.core_gqa_window_by_loop = Some(vec![512, 0]);
        s
    }

    /// Tiny deterministic model with EVERY v1.7 feature active (Entry/Core/Exit, Looping,
    /// GQA + Gated DeltaNet 3:1, Loop-FiLM, Value Residual, Engram, MTP) for exact parity & gradcheck.
    pub fn tiny_v1_7_oracle() -> Self {
        Self {
            name: "crowd-v1.7-tiny-oracle".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            num_entry_layers: 2,
            num_core_layers: 4,
            num_exit_layers: 2,
            num_loops: 2,
            max_loops: 3,
            native_context_length: 128,
            max_position_embeddings: 256,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            use_loop_film: true,
            use_value_residual: true,
            use_deltanet: true,
            deltanet_full_every: 4,
            deltanet_chunk_size: 16,
            engram: Some(EngramSpec {
                buckets: 127,
                dim: 32,
                layer: 1,
            }),
            mtp_weight: 0.2,
            z_loss_weight: 1e-4,
            chunked_ce_tokens: 32,
            tie_word_embeddings: true,
            moe: None,
            gqa_output_gate: false,
            core_gqa_layers: None,
            core_gqa_window_by_loop: None,
        }
    }

    /// Candidate next-gen ~2.0B Looped Dense architecture (fits 8 GB VRAM floor in BF16 + CPU-AdamW).
    pub fn dense_2b_v2_candidate() -> Self {
        Self {
            name: "crowd-v2-2b-looped".into(),
            vocab_size: 65_536,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 128,
            num_entry_layers: 8,
            num_core_layers: 12,
            num_exit_layers: 8,
            num_loops: 2,
            max_loops: 3,
            native_context_length: 4096,
            max_position_embeddings: 16_384,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            use_loop_film: true,
            use_value_residual: true,
            use_deltanet: true,
            deltanet_full_every: 4,
            deltanet_chunk_size: 64,
            engram: Some(EngramSpec {
                buckets: 683_593,
                dim: 512,
                layer: 2,
            }),
            mtp_weight: 0.2,
            z_loss_weight: 1e-4,
            chunked_ce_tokens: 512,
            tie_word_embeddings: true,
            moe: None,
            gqa_output_gate: false,
            core_gqa_layers: None,
            core_gqa_window_by_loop: None,
        }
    }

    /// Crowd-v1.7 anchor + 4B-A1B MoE slot (Blueprint C legacy Softmax preset).
    pub fn moe_4b_a1b_coarse() -> Self {
        let mut base = Self::crowd_v1_7();
        base.name = "crowd-v2-4b-a1b-moe".into();
        base.moe = Some(MoeSpec {
            mode: MoeMode::FrozenAnchorDelta,
            num_experts: 30,
            top_k: 2,
            expert_intermediate_size: 1536,
            max_gate_sum: Some(1.0),
            aux_loss_weight: 0.01,
            freeze_anchor: false,
            anchor_freeze_policy: None,
            router_mode: MoeRouterMode::Softmax,
            null_threshold: 0.5,
            router_temperature: 10.0,
            use_load_bias: false,
            per_loop_alpha: false,
            init_alpha: 1.0,
            init_mode: MoeInitMode::Random,
            target_sections: MoeTargetSections::AllBlocks,
        });
        base
    }

    /// Production Crowd-v1.7/v1.8 Option-A 4B-A1B Delta-MoE contract:
    /// 14 Core+Exit blocks only, FullAnchor freeze (incl. Engram), CosineSigmoid + Null-Gate,
    /// ZeroDown Step-0 identity init, per-loop alpha, and active `max_gate_sum = 1.0` cap!
    pub fn moe_4b_a1b_option_a() -> Self {
        let mut base = Self::crowd_v1_7();
        base.name = "crowd-v2-4b-a1b-option-a".into();
        base.moe = Some(MoeSpec {
            mode: MoeMode::FrozenAnchorDelta,
            num_experts: 30,
            top_k: 2,
            expert_intermediate_size: 1536,
            max_gate_sum: Some(1.0),
            aux_loss_weight: 0.01,
            freeze_anchor: true,
            anchor_freeze_policy: Some(AnchorFreezePolicy::FullAnchor),
            router_mode: MoeRouterMode::CosineSigmoid,
            null_threshold: 0.5,
            router_temperature: 10.0,
            use_load_bias: true,
            per_loop_alpha: true,
            init_alpha: 1.0,
            init_mode: MoeInitMode::ZeroDown,
            target_sections: MoeTargetSections::CoreAndExit,
        });
        base
    }

    /// Blueprint-C Frozen-Anchor + ~100.7M SwiGLU Delta-Expert MoE preset (8 physical / 12 eff
    /// layers, 4 experts x 1024 intermediate = 100.66M expert params, ~185M total) for Phase-3
    /// single-GPU R9700 distributed MoE + INT4 CGPT2 + Canary Loss-Gate verification.
    pub fn moe_100m_smoke() -> Self {
        Self {
            name: "crowd-v2-moe-100m-smoke".into(),
            vocab_size: 4096,
            hidden_size: 1024,
            intermediate_size: 2048,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 64,
            num_entry_layers: 2,
            num_core_layers: 4,
            num_exit_layers: 2,
            num_loops: 2,
            max_loops: 3,
            native_context_length: 512,
            max_position_embeddings: 1024,
            rope_theta: 50_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            use_loop_film: true,
            use_value_residual: true,
            use_deltanet: true,
            deltanet_full_every: 4,
            deltanet_chunk_size: 32,
            engram: Some(EngramSpec {
                buckets: 4096,
                dim: 256,
                layer: 1,
            }),
            mtp_weight: 0.2,
            z_loss_weight: 1e-4,
            chunked_ce_tokens: 512,
            tie_word_embeddings: true,
            moe: Some(MoeSpec {
                mode: MoeMode::FrozenAnchorDelta,
                num_experts: 4,
                top_k: 2,
                expert_intermediate_size: 1024,
                max_gate_sum: Some(1.0),
                aux_loss_weight: 0.01,
                freeze_anchor: true,
                anchor_freeze_policy: None,
                router_mode: MoeRouterMode::Softmax,
                null_threshold: 0.5,
                router_temperature: 10.0,
                use_load_bias: false,
                per_loop_alpha: false,
                init_alpha: 1.0,
                init_mode: MoeInitMode::Random,
                target_sections: MoeTargetSections::AllBlocks,
            }),
            gqa_output_gate: false,
            core_gqa_layers: None,
            core_gqa_window_by_loop: None,
        }
    }

    /// Tiny deterministic MoE model (all v1.7 features + Top-2 MoE slot) for FP64 gradcheck & CI.
    pub fn tiny_v2_moe_oracle(mode: MoeMode) -> Self {
        let mut base = Self::tiny_v1_7_oracle();
        base.name = match mode {
            MoeMode::FrozenAnchorDelta => "crowd-v2-tiny-moe-delta".into(),
            MoeMode::TopKSparse => "crowd-v2-tiny-moe-sparse".into(),
            MoeMode::Dense => "crowd-v2-tiny-dense".into(),
        };
        if mode != MoeMode::Dense {
            base.moe = Some(MoeSpec {
                mode,
                num_experts: 4,
                top_k: 2,
                expert_intermediate_size: 64,
                max_gate_sum: Some(1.0),
                aux_loss_weight: 0.02,
                freeze_anchor: false,
                anchor_freeze_policy: None,
                router_mode: MoeRouterMode::Softmax,
                null_threshold: 0.5,
                router_temperature: 10.0,
                use_load_bias: false,
                per_loop_alpha: false,
                init_alpha: 1.0,
                init_mode: MoeInitMode::Random,
                target_sections: MoeTargetSections::AllBlocks,
            });
        }
        base
    }

    /// Tiny deterministic Option-A MoE oracle (Core+Exit only, CosineSigmoid, per_loop_alpha,
    /// ZeroDown, FullAnchor freeze, max_gate_sum=1.0) for FP64 gradchecks & contract tests.
    pub fn tiny_v2_option_a_oracle() -> Self {
        let mut base = Self::tiny_v1_7_oracle();
        base.name = "crowd-v2-tiny-option-a".into();
        base.moe = Some(MoeSpec {
            mode: MoeMode::FrozenAnchorDelta,
            num_experts: 4,
            top_k: 2,
            expert_intermediate_size: 48,
            max_gate_sum: Some(1.0),
            aux_loss_weight: 0.02,
            freeze_anchor: true,
            anchor_freeze_policy: Some(AnchorFreezePolicy::FullAnchor),
            router_mode: MoeRouterMode::CosineSigmoid,
            null_threshold: 0.5,
            router_temperature: 10.0,
            use_load_bias: true,
            per_loop_alpha: true,
            init_alpha: 1.0,
            init_mode: MoeInitMode::ZeroDown,
            target_sections: MoeTargetSections::CoreAndExit,
        });
        base
    }

    /// Single source of truth for parameter freeze checks across Engine, Optimizers, and Server Aggregator!
    pub fn is_param_frozen(&self, name: &str) -> bool {
        let Some(moe) = &self.moe else {
            return false;
        };
        match moe.effective_freeze_policy() {
            AnchorFreezePolicy::None => false,
            AnchorFreezePolicy::FfnOnly => {
                !name.contains(".moe.")
                    && (name.ends_with(".gate_proj.weight")
                        || name.ends_with(".up_proj.weight")
                        || name.ends_with(".down_proj.weight")
                        || name.ends_with(".__packed_gate_up"))
            }
            AnchorFreezePolicy::FullAnchor => !name.contains(".moe."),
        }
    }

    /// Counts the total number of MoE block executions per forward pass (counting Core loops!)
    /// so aux-loss reduction matches Python `torch.stack(aux_losses).mean()`.
    pub fn active_moe_calls_per_forward(&self) -> usize {
        let Some(moe) = &self.moe else {
            return 0;
        };
        if moe.mode == MoeMode::Dense {
            return 0;
        }
        let mut calls = 0usize;
        if moe.applies_to_section(BlockSection::Entry) {
            calls += self.num_entry_layers;
        }
        if moe.applies_to_section(BlockSection::Core) {
            calls += self.num_core_layers * self.num_loops;
        }
        if moe.applies_to_section(BlockSection::Exit) {
            calls += self.num_exit_layers;
        }
        calls
    }

    pub fn block_uses_deltanet(&self, section: BlockSection, layer_idx: usize) -> bool {
        if !self.use_deltanet || section != BlockSection::Core {
            return false;
        }
        let layer_1based = layer_idx + 1;
        if let Some(gqa_layers) = &self.core_gqa_layers {
            return !gqa_layers.contains(&layer_1based);
        }
        let every = self.deltanet_full_every.max(1);
        layer_1based % every != 0
    }

    /// Sliding attention window `W` (`0` = full causal, `W > 0` = attend to `[max(0, q-(W-1))..=q]`)
    /// for a GQA block in `section` at `loop_idx`. Applies strictly to `BlockSection::Core`.
    /// Missing entries beyond `wins.len()` default to `0` (full causal), matching Python `v17_core.py`!
    pub fn core_gqa_window(&self, section: BlockSection, loop_idx: Option<usize>) -> usize {
        if section != BlockSection::Core {
            return 0;
        }
        let Some(wins) = &self.core_gqa_window_by_loop else {
            return 0;
        };
        let idx = loop_idx.unwrap_or(0);
        wins.get(idx).copied().unwrap_or(0)
    }

    /// Validates v1.8 optional fields (`core_gqa_layers` unique, strictly sorted, in `1..=num_core_layers`;
    /// `core_gqa_window_by_loop` fits `u32`). Returns `Err(msg)` on ambiguous or invalid config.
    pub fn validate_v18_fields(&self) -> Result<(), String> {
        if let Some(layers) = &self.core_gqa_layers {
            let mut prev = 0usize;
            for &l in layers {
                if l == 0 || l > self.num_core_layers {
                    return Err(format!(
                        "core_gqa_layers entry {l} out of 1..={} range",
                        self.num_core_layers
                    ));
                }
                if l <= prev {
                    return Err(format!(
                        "core_gqa_layers must be strictly increasing & unique (got {layers:?})"
                    ));
                }
                prev = l;
            }
        }
        if let Some(wins) = &self.core_gqa_window_by_loop {
            for &w in wins {
                if w > u32::MAX as usize {
                    return Err(format!("core_gqa_window_by_loop entry {w} exceeds u32::MAX"));
                }
            }
        }
        Ok(())
    }

    pub fn effective_layers(&self) -> usize {
        self.num_entry_layers + self.num_core_layers * self.num_loops + self.num_exit_layers
    }

    pub fn physical_layers(&self) -> usize {
        self.num_entry_layers + self.num_core_layers + self.num_exit_layers
    }

    /// Exact parameter count for GPU-resident core weights (excluding CPU-offloadable Engram table).
    pub fn core_param_count(&self) -> usize {
        let d = self.hidden_size;
        let ff = self.intermediate_size;
        let nh = self.num_attention_heads;
        let nk = self.num_key_value_heads;
        let hd = self.head_dim;
        let inner = nh * hd;

        let mut total = self.vocab_size * d; // tied embed_tokens
        if !self.tie_word_embeddings {
            total += self.vocab_size * d;
        }

        let block_params = |section: BlockSection, idx: usize, first_gqa: &mut bool| -> usize {
            let mut p = 2 * d; // norm1 + norm2
            if section == BlockSection::Core && self.use_loop_film {
                p += 2 * self.max_loops * d;
            }
            if self.block_uses_deltanet(section, idx) {
                // q, k, v, g (d -> inner), proj (inner -> d), alpha/beta (d -> nh + nh), o_norm (hd)
                p += 4 * d * inner + inner * d + 2 * (d * nh + nh) + hd;
            } else {
                // q (d -> nh*hd), k,v (d -> nk*hd), o (nh*hd -> d)
                p += d * inner + 2 * d * (nk * hd) + inner * d;
                if self.qk_norm {
                    p += 2 * hd;
                }
                if !*first_gqa && self.use_value_residual {
                    p += 1; // v_res_alpha
                }
                if self.gqa_output_gate {
                    p += nh * d; // o_gate_proj.weight
                }
                *first_gqa = false;
            }
            // Dense SwiGLU MLP anchor (present in Dense and FrozenAnchorDelta, omitted in pure TopKSparse)
            let has_dense_anchor = self
                .moe
                .as_ref()
                .is_none_or(|m| m.mode != MoeMode::TopKSparse);
            if has_dense_anchor {
                p += 3 * d * ff;
            }
            // Optional MoE FFN overlay / sparse experts (respecting CoreAndExit vs AllBlocks!)
            if let Some(moe) = &self.moe {
                if moe.applies_to_section(section) {
                    p += d * moe.num_experts; // router.weight or router.keys
                    if moe.router_mode == MoeRouterMode::CosineSigmoid {
                        p += moe.num_experts; // router.bias
                        if moe.use_load_bias {
                            p += moe.num_experts; // router.load_bias
                        }
                    }
                    if moe.per_loop_alpha {
                        let slots = if section == BlockSection::Core { self.max_loops } else { 1 };
                        p += slots * moe.num_experts; // moe.alpha
                    }
                    p += moe.num_experts * 3 * d * moe.expert_intermediate_size;
                }
            }
            p
        };

        let mut first_gqa = true;
        for i in 0..self.num_entry_layers {
            total += block_params(BlockSection::Entry, i, &mut first_gqa);
        }
        for i in 0..self.num_core_layers {
            total += block_params(BlockSection::Core, i, &mut first_gqa);
        }
        for i in 0..self.num_exit_layers {
            total += block_params(BlockSection::Exit, i, &mut first_gqa);
        }

        // Loop conditioner: loop_emb (max_loops * d) + loop_norm (d) + loop_alpha (max_loops)
        total += self.max_loops * d + d + self.max_loops;
        // Final RMSNorm
        total += d;
        // Engram GPU projection (norm + proj + gate)
        if let Some(eg) = &self.engram {
            total += eg.dim + eg.dim * d + 1;
        }
        // Exit MTP head (norm_h, norm_e, proj 2d->d, out_norm)
        if self.mtp_weight > 0.0 {
            total += 3 * d + 2 * d * d;
        }
        total
    }

    pub fn engram_table_param_count(&self) -> usize {
        self.engram.as_ref().map_or(0, |e| e.buckets * e.dim)
    }

    pub fn spec_sha256(&self) -> String {
        let bytes = serde_json::to_vec(self).expect("ModelSpec serializes deterministically");
        let digest = Sha256::digest(&bytes);
        let mut hex = String::with_capacity(digest.len() * 2);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowd_v17_param_counts_match_production() {
        let spec = ModelSpec::crowd_v1_7();
        assert_eq!(spec.effective_layers(), 28);
        assert_eq!(spec.physical_layers(), 20);
        // Core layers 0,1,2,4,5,6 are DeltaNet; 3 and 7 are full GQA (3:1 hybrid)
        assert!(spec.block_uses_deltanet(BlockSection::Core, 0));
        assert!(spec.block_uses_deltanet(BlockSection::Core, 2));
        assert!(!spec.block_uses_deltanet(BlockSection::Core, 3));
        assert!(spec.block_uses_deltanet(BlockSection::Core, 4));
        assert!(!spec.block_uses_deltanet(BlockSection::Core, 7));
        assert!(!spec.block_uses_deltanet(BlockSection::Entry, 0));
        assert!(!spec.block_uses_deltanet(BlockSection::Exit, 0));

        // 661M core + 350M engram table = 1.011B
        let core = spec.core_param_count();
        let engram = spec.engram_table_param_count();
        assert!(core > 650_000_000 && core < 670_000_000, "core={core}");
        assert_eq!(engram, 683_593 * 512);
    }

    #[test]
    fn crowd_v17_json_and_sha256_omit_default_v18_fields() {
        let v17 = ModelSpec::crowd_v1_7();
        let json_str = serde_json::to_string(&v17).expect("serialize v17");
        assert!(
            !json_str.contains("gqa_output_gate"),
            "legacy v17 JSON must omit default gqa_output_gate"
        );
        assert!(
            !json_str.contains("core_gqa_layers"),
            "legacy v17 JSON must omit None core_gqa_layers"
        );
        assert!(
            !json_str.contains("core_gqa_window_by_loop"),
            "legacy v17 JSON must omit None core_gqa_window_by_loop"
        );
        let roundtrip: ModelSpec = serde_json::from_str(&json_str).expect("deserialize legacy v17");
        assert_eq!(roundtrip, v17);
        assert_eq!(roundtrip.spec_sha256(), v17.spec_sha256());
    }

    #[test]
    fn crowd_v18_258_and_win512_param_counts_and_routing() {
        let v17 = ModelSpec::crowd_v1_7();
        let v18_258 = ModelSpec::crowd_v1_8_258(false);
        let v18_258_g = ModelSpec::crowd_v1_8_258(true);
        let v18_win = ModelSpec::crowd_v1_8_win512(false);
        let v18_win_g = ModelSpec::crowd_v1_8_win512(true);

        // {2, 5, 8} 1-indexed -> 0-indexed Core blocks 1, 4, 7 are GQA; 0, 2, 3, 5, 6 are DeltaNet
        for idx in 0..8 {
            let expected_dn = !matches!(idx, 1 | 4 | 7);
            assert_eq!(
                v18_258.block_uses_deltanet(BlockSection::Core, idx),
                expected_dn,
                "core idx={idx}"
            );
        }
        // Exact param deltas vs v1.7 (Astra #007 exact accounting: -5,947,327 ungated / -5,578,687 gated!)
        let base_p = v17.core_param_count() as isize;
        assert_eq!(v18_258.core_param_count() as isize - base_p, -5_947_327);
        assert_eq!(v18_258_g.core_param_count() as isize - base_p, -5_578_687);
        assert_eq!(v18_win.core_param_count() as isize - base_p, 0);
        // 14 GQA blocks in v1.7 (6 Entry + 2 Core + 6 Exit) * 16 heads * 1536 hidden = +344,064
        assert_eq!(v18_win_g.core_param_count() as isize - base_p, 14 * 16 * 1536);

        // Loop window routing: Core loop 0 -> 512, Core loop 1 -> 0 (global), Entry/Exit -> 0
        assert_eq!(v18_win.core_gqa_window(BlockSection::Core, Some(0)), 512);
        assert_eq!(v18_win.core_gqa_window(BlockSection::Core, Some(1)), 0);
        assert_eq!(v18_win.core_gqa_window(BlockSection::Entry, None), 0);
        assert_eq!(v18_win.core_gqa_window(BlockSection::Exit, None), 0);
        assert_eq!(v17.core_gqa_window(BlockSection::Core, Some(0)), 0);

        // Short window list MUST default missing passes to 0 (full causal), matching Python `v17_core.py`!
        let mut short_w = v17.clone();
        short_w.core_gqa_window_by_loop = Some(vec![512]);
        assert_eq!(short_w.core_gqa_window(BlockSection::Core, Some(0)), 512);
        assert_eq!(short_w.core_gqa_window(BlockSection::Core, Some(1)), 0);
        let mut rev_w = v17.clone();
        rev_w.core_gqa_window_by_loop = Some(vec![0, 512]);
        assert_eq!(rev_w.core_gqa_window(BlockSection::Core, Some(2)), 0);

        // Changing ONLY v1.8 fields with `name` held constant MUST change `spec_sha256`!
        let mut same_name_512_0 = v17.clone();
        same_name_512_0.core_gqa_window_by_loop = Some(vec![512, 0]);
        let mut same_name_0_512 = v17.clone();
        same_name_0_512.core_gqa_window_by_loop = Some(vec![0, 512]);
        let mut same_name_gated = v17.clone();
        same_name_gated.gqa_output_gate = true;
        assert_ne!(v17.spec_sha256(), same_name_512_0.spec_sha256());
        assert_ne!(same_name_512_0.spec_sha256(), same_name_0_512.spec_sha256());
        assert_ne!(v17.spec_sha256(), same_name_gated.spec_sha256());

        // Validation catches unsorted, duplicate, and out-of-range core_gqa_layers!
        assert!(v18_258.validate_v18_fields().is_ok());
        let mut bad_dup = v17.clone();
        bad_dup.core_gqa_layers = Some(vec![5, 2, 8]);
        assert!(bad_dup.validate_v18_fields().is_err());
        let mut bad_oob = v17.clone();
        bad_oob.core_gqa_layers = Some(vec![2, 9]);
        assert!(bad_oob.validate_v18_fields().is_err());

        // Pinned pre-gate legacy JSON fixture without any v1.8 fields MUST deserialize to exact v1.7 & sha256!
        let legacy_json = r#"{"name":"crowd-v1.7-1b","vocab_size":65536,"hidden_size":1536,"intermediate_size":4352,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":96,"num_entry_layers":6,"num_core_layers":8,"num_exit_layers":6,"num_loops":2,"max_loops":3,"native_context_length":4096,"max_position_embeddings":16384,"rope_theta":50000.0,"rms_norm_eps":0.000001,"qk_norm":true,"use_loop_film":true,"use_value_residual":true,"use_deltanet":true,"deltanet_full_every":4,"deltanet_chunk_size":64,"engram":{"buckets":683593,"dim":512,"layer":2},"mtp_weight":0.2,"z_loss_weight":0.0001,"chunked_ce_tokens":512,"tie_word_embeddings":true,"moe":null}"#;
        let parsed: ModelSpec = serde_json::from_str(legacy_json).expect("legacy v1.7 JSON");
        assert_eq!(parsed, v17);
        assert_eq!(serde_json::to_string(&v17).unwrap(), legacy_json);
        let expected_legacy_sha = {
            let d = Sha256::digest(legacy_json.as_bytes());
            let mut h = String::with_capacity(64);
            for b in d {
                use std::fmt::Write;
                let _ = write!(&mut h, "{b:02x}");
            }
            h
        };
        assert_eq!(parsed.spec_sha256(), expected_legacy_sha);
        assert_eq!(v17.spec_sha256(), expected_legacy_sha);
    }
}
