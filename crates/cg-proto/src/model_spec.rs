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
    /// If true in `FrozenAnchorDelta` mode, keeps the dense anchor FFN weights frozen during MoE training.
    #[serde(default)]
    pub freeze_anchor: bool,
}

fn default_moe_aux_loss_weight() -> f32 {
    0.01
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
        }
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
        }
    }

    /// Crowd-v1.7 anchor + 4B-A1B MoE slot (Blueprint C: 30 x d=1536 SwiGLU Delta Experts, Top-2).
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
            }),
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
            });
        }
        base
    }

    pub fn block_uses_deltanet(&self, section: BlockSection, layer_idx: usize) -> bool {
        if !self.use_deltanet || section != BlockSection::Core {
            return false;
        }
        let every = self.deltanet_full_every.max(1);
        (layer_idx + 1) % every != 0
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
            // Optional MoE FFN overlay / sparse experts
            if let Some(moe) = &self.moe {
                if moe.mode != MoeMode::Dense {
                    // Router + per-expert SwiGLU
                    p += d * moe.num_experts + moe.num_experts * 3 * d * moe.expert_intermediate_size;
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
}
