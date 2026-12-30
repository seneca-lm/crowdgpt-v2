use crate::backend::{burn_dtype, open_device};
use crate::cache::{
    StepCache, download_f32, pack_f32_slices_to_tensor_data, upload_f32_1d, upload_ids_2d,
    upload_tensor_data_1d,
};
use crate::deltanet::gated_deltanet_forward;
use crate::engram::HostEngramTable;
use crate::kernels::act_compress::SavedTensor;
use crate::kernels::fused_attn::{
    FlashAttnSaved, fused_flash_attn_bwd_dt, fused_flash_attn_fwd_dt_windowed,
};
use crate::kernels::fused_block_ops::{
    cast_to, empty_uninit_1d_like, fused_add_rmsnorm_film_fwd, fused_dn_ab_gates_bwd,
    fused_dn_ab_gates_fwd, fused_dn_out_bwd, fused_dn_out_fwd, fused_dn_pre_bwd, fused_dn_pre_fwd,
    fused_embedding_bwd_add_f32, fused_gqa_o_gate_apply, fused_gqa_o_gate_bwd,
    fused_gqa_o_gate_fwd, fused_gqa_qk_norm_rope_fwd, fused_gqa_qkv_bwd_prep,
    fused_grad_accum_f32, fused_grad_accum_f32_scaled, fused_grad_accum_f32_scaled4,
    fused_heads_to_packed_col, fused_interleaved_rope, fused_norm_film_grad_accum,
    fused_packed_col_to_heads, fused_residual_add_f32, fused_rmsnorm_bwd,
    fused_rmsnorm_bwd_film_add, fused_rmsnorm_film_fwd, fused_rmsnorm_fwd, fused_scale_cast_f32,
    fused_scale_sum4_cast_f32, fused_sum_dim0_2d, fused_swiglu_bwd_packed, fused_swiglu_fwd_packed,
    fused_v_res_mix_bwd, fused_v_res_mix_fwd, linear_2d_bwd, linear_2d_bwd_dx_only,
    linear_2d_bwd_pair_shared_x, linear_2d_fwd, linear_2d_fwd_pair_shared_x,
};
use crate::kernels::fused_ce::{fused_chunk_ce_fwd_bwd, fused_chunk_ce_fwd_bwd_accum};
use crate::kernels::fused_deltanet::{
    DeltaNetSaved, deltanet_bwd_scale, deltanet_wy_dtype, fused_chunkwise_wy_bwd_prescaled,
    fused_chunkwise_wy_fwd,
};
use crate::kernels::gpu_adamw::{GpuAdamW, GpuAdamWMode, upload_bf16_residual_u32};
use crate::kernels::native_blas::{
    fast_linear_bwd_2d_accum, fast_linear_bwd_pair_shared_x_accum, fast_matmul_2d_mixed_f32_out,
};
use crate::moe::{ExecMode, MoeSaved, moe_ffn_bwd, moe_ffn_fwd};
use crate::ops::{
    apply_rope_cached, causal_attention_cached_windowed, proj_mixed, rms_norm, swiglu_ffn,
};
use crate::safetensors_io::{
    SaveDType, load_hf_checkpoint, load_v17_flat_blobs, save_hf_checkpoint,
};
use crate::weights::init_deterministic;
use anyhow::{Context, Result, bail};
use burn::tensor::{
    DType, Device, Gradients, Tensor, TensorData, Transaction,
    activation::sigmoid,
    module::embedding,
};
use cg_engine::{
    BackendChoice, ComputeEngine, EngineCapabilities, GradScaler, HostAdamW, HostAdamWConfig,
    MicroStepReport, OptimizerStepReport, PackedGradDType, PrecisionMode, PreviewCard,
    VramBudgetPlan, VramBudgetPlanner,
};
use cg_proto::{BlockSection, ModelSpec, MoeMode};
use rayon::prelude::*;
use std::borrow::Borrow;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

const WTE: &str = "embed_tokens.weight";

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum Stage {
    Block {
        prefix: String,
        section: BlockSection,
        idx: usize,
        loop_idx: Option<usize>,
        is_first_gqa: bool,
        accept_v_res: bool,
        uses_deltanet: bool,
    },
    Engram,
    LoopCond {
        loop_idx: usize,
    },
    FinalNorm,
}

impl Stage {
    fn param_prefix(&self) -> String {
        match self {
            Self::Block { prefix, .. } => format!("{prefix}."),
            Self::Engram => "engram.".into(),
            Self::LoopCond { .. } => "loop_cond.".into(),
            Self::FinalNorm => "norm.".into(),
        }
    }
}

fn build_stages(spec: &ModelSpec) -> Vec<Stage> {
    let mut stages = Vec::new();
    let mut seen_first_gqa = false;

    let mut make_block = |prefix: String, section: BlockSection, idx: usize, loop_idx: Option<usize>| -> Stage {
        let uses_deltanet = spec.block_uses_deltanet(section, idx);
        let is_first_gqa = !uses_deltanet && !seen_first_gqa;
        let accept_v_res = !uses_deltanet && seen_first_gqa && spec.use_value_residual;
        if is_first_gqa {
            seen_first_gqa = true;
        }
        Stage::Block {
            prefix,
            section,
            idx,
            loop_idx,
            is_first_gqa,
            accept_v_res,
            uses_deltanet,
        }
    };

    for i in 0..spec.num_entry_layers {
        stages.push(make_block(
            format!("entry_blocks.{i}"),
            BlockSection::Entry,
            i,
            None,
        ));
        if let Some(eg) = &spec.engram {
            if i + 1 == eg.layer {
                stages.push(Stage::Engram);
            }
        }
    }

    for lp in 0..spec.num_loops {
        stages.push(Stage::LoopCond { loop_idx: lp });
        for i in 0..spec.num_core_layers {
            stages.push(make_block(
                format!("core_blocks.{i}"),
                BlockSection::Core,
                i,
                Some(lp),
            ));
        }
    }

    for i in 0..spec.num_exit_layers {
        stages.push(make_block(
            format!("exit_blocks.{i}"),
            BlockSection::Exit,
            i,
            None,
        ));
    }

    stages.push(Stage::FinalNorm);
    stages
}

/// GPU-resident Burn 0.22 + CubeCL ComputeEngine implementation for CrowdGPT v2.
///
/// Architectural highlights:
/// - Compute weights live RESIDENT on GPU in BF16/F16/F32 (~1.32 GB for v1.7 1B core).
/// - Precomputed RoPE, attention masks, and DeltaNet WY masks live ONCE on GPU.
/// - Block-level activation checkpointing keeps only `[B, T, D]` stage boundaries on GPU.
/// - Gradients accumulate directly ON GPU across micro-batches (zero per-block PCIe stalls!).
/// - FP32 Master weights + AdamW `m`/`v` + 350M Engram live in Host RAM, synced ONCE per step.
pub struct BurnComputeEngine {
    pub spec: ModelSpec,
    device: Device,
    caps: EngineCapabilities,
    budget: VramBudgetPlan,
    compute_dtype: DType,
    grad_dtype: DType,
    stages: Vec<Stage>,
    /// Tracks whether each parameter is a 1D control tensor (kept FP32 on GPU).
    is_1d_control: BTreeMap<String, bool>,
    /// GPU-resident inner tensors (non-autodiff).
    gpu_params: BTreeMap<String, Tensor<1>>,
    /// GPU-resident accumulated gradients (inner tensors, synced to HostAdamW only on optimizer_step).
    gpu_grads: BTreeMap<String, Tensor<1>>,
    /// Keys in `gpu_grads` that were pre-allocated uninitialized before forward and have NOT been
    /// written yet — first-touch `dW` GEMMs overwrite them in-place with `beta = 0.0` (0 HBM zero
    /// write, 0 HBM zero read, AND unlocks cuBLASLt autotuning on 100% of `dW` GEMMs!).
    gpu_grads_uninit: HashSet<String>,
    /// Rayon-parallel FP32 Master + AdamW in Host RAM (used on 8–16 GB VRAM or CPU).
    host_optim: HostAdamW,
    /// Optional 100% GPU-resident Fused CubeCL FP32 AdamW (auto-enabled on 24–32+ GB GPUs
    /// when VRAM headroom fits `master + m + v`, cutting `optimizer_step` from ~2.9s to ~30ms!).
    gpu_optim: Option<GpuAdamW>,
    /// Optional CPU-offloaded Engram lexical table.
    engram_table: Option<HostEngramTable>,
    /// Number of initial stages (0..=stages.len()) that use block-level activation checkpointing.
    /// `stages.len()` = full 8 GB floor checkpointing; `0` = zero recomputation (high-VRAM tier).
    ckpt_stages: usize,
    /// Maximum number of trailing `Stage::Block` stages whose compact fused forward states
    /// (`DeltaNetBlockSaved` / `GqaBlockSaved`) are cached for zero-recompute backward.
    /// Computed automatically from `vram_limit_bytes` so 8 GB = 0, 12 GB = ~12, 16 GB = ~22,
    /// and 24-32 GB caches up to all 28 blocks while also fitting GPU-resident FP32 AdamW!
    max_cached_fused_blocks: usize,
    /// Whether cached `FfnSaved` blocks also retain `act_c = swiglu(gate_up_c)`.
    /// Enabled automatically when VRAM headroom permits (e.g. `<=2048` tok/step on >=14 GiB or
    /// uncompressed 32 GB+ runs); dropped when activation compression or tight VRAM is active.
    save_ffn_act: bool,
    /// Whether cached `StageFusedCache` blocks compress large BF16/F16 saved activation tensors
    /// to blockwise INT8 (`1.031 B/elem`), nearly doubling cached zero-recompute blocks on 10–24 GB GPUs.
    compress_saved_acts: bool,
    /// When true (auto-enabled when weights + full FP32 gpu_grads exceed VRAM limit, e.g. 2B on
    /// 8 GB VRAM), batches stage gradients on GPU up to `stream_flush_threshold_bytes` (~384 MiB),
    /// then downloads them via a single Burn `Transaction` directly into FP32 `host_optim` so
    /// CubeCL's memory pool immediately reuses the slabs (~5.8 GiB VRAM saved on 2B!).
    stream_grads_to_host: bool,
    /// Approximate resident bytes currently held in `self.gpu_grads`.
    pending_gpu_grad_bytes: usize,
    /// Byte threshold at which `stream_grads_to_host` triggers a batched `Transaction` flush.
    stream_flush_threshold_bytes: usize,
    /// Precomputed GPU caches keyed by active seq_len.
    step_cache: Option<StepCache>,
    /// Dynamic FP16 GradScaler (auto-enabled on FP16 in `new`/`from_hf_checkpoint`/`from_v17_flat_blobs`,
    /// disabled by default in `from_weights` for exact unscaled parity/gradcheck).
    grad_scaler: GradScaler,
    /// Shared-mode embedding step projection factor (`embShared`, default `1.0` = disabled;
    /// live Crowd-v1.7 uses `0.1` -> `deltaSchema: "embproj1"`).
    emb_shared_beta: f64,
    /// When true, captures up to 6 next-token prediction preview cards on the next micro-step
    /// without adding any extra GPU synchronization point.
    capture_preview: bool,
    /// Preview cards captured during the most recent micro-step (taken via `take_preview_cards`).
    last_preview_cards: Vec<PreviewCard>,
}

struct FfnSaved {
    h_c: SavedTensor<2>,
    z2_c: SavedTensor<2>,
    inv2: Tensor<1>,
    anchor: Option<(SavedTensor<2>, Option<SavedTensor<2>>)>,
    moe: Option<MoeSaved>,
}

impl FfnSaved {
    fn compress_in_place(&mut self) {
        // Keep pre-norm2 residual `h_c` exact (avoids residual outlier amplification in rmsnorm_bwd);
        // compress post-norm `z2_c` and large FFN `gate_up_c` (`128 MiB/block`).
        self.z2_c.compress_in_place();
        if let Some((gate_up, opt_act)) = &mut self.anchor {
            gate_up.compress_in_place();
            if let Some(act) = opt_act {
                act.compress_in_place();
            }
        }
    }
}

struct GqaBlockSaved {
    z1_c: SavedTensor<2>,
    inv1: Tensor<1>,
    qkv_c: Option<SavedTensor<2>>,
    q_inv: Option<Tensor<2>>,
    k_inv: Option<Tensor<2>>,
    v_raw_c: Option<SavedTensor<3>>,
    a_flat_c: SavedTensor<2>,
    g_sig: Option<Tensor<2>>,
    attn: FlashAttnSaved,
    ffn: FfnSaved,
}

impl GqaBlockSaved {
    fn compress_in_place(&mut self) {
        self.z1_c.compress_in_place();
        if let Some(qkv) = &mut self.qkv_c {
            qkv.compress_in_place();
        }
        if let Some(v_raw) = &mut self.v_raw_c {
            v_raw.compress_in_place();
        }
        self.a_flat_c.compress_in_place();
        self.ffn.compress_in_place();
    }
}

struct DeltaNetBlockSaved {
    z1_c: SavedTensor<2>,
    inv1: Tensor<1>,
    qkvg_c: SavedTensor<2>,
    q_inv: Tensor<2>,
    k_inv: Tensor<2>,
    g_out_c: SavedTensor<3>,
    sig_a: Tensor<3>,
    beta: Tensor<3>,
    y_c: SavedTensor<3>,
    o_inv: Tensor<2>,
    normed_2d_c: SavedTensor<2>,
    dn: DeltaNetSaved,
    ffn: FfnSaved,
}

impl DeltaNetBlockSaved {
    fn compress_in_place(&mut self) {
        // Keep pre-o_norm `y_c` exact; compress large linear/gate/post-norm tensors (~150 MiB/block saved!).
        self.z1_c.compress_in_place();
        self.qkvg_c.compress_in_place();
        self.g_out_c.compress_in_place();
        self.normed_2d_c.compress_in_place();
        self.ffn.compress_in_place();
    }
}

struct EngramSaved {
    mem_2d_c: Tensor<2>,
    normed_2d_c: Tensor<2>,
    inv: Tensor<1>,
    proj_f32: Tensor<2>,
}

struct LoopCondSaved {
    blended_2d: Option<Tensor<2>>,
    inv: Option<Tensor<1>>,
}

enum StageFusedCache {
    None,
    DeltaNet(Box<DeltaNetBlockSaved>),
    Gqa(Box<GqaBlockSaved>),
    Engram(Box<EngramSaved>),
    LoopCond(LoopCondSaved),
    FinalNorm(Tensor<1>),
}

impl StageFusedCache {
    fn compress_in_place(&mut self) {
        match self {
            Self::DeltaNet(s) => s.compress_in_place(),
            Self::Gqa(s) => s.compress_in_place(),
            _ => {}
        }
    }
}

impl BurnComputeEngine {
    pub fn new(
        spec: ModelSpec,
        backend: BackendChoice,
        precision: PrecisionMode,
        vram_limit_bytes: u64,
        requested_batch: usize,
        seq_len: usize,
        seed: u64,
    ) -> Result<Self> {
        spec.validate_v18_fields().map_err(anyhow::Error::msg)?;
        let (device, caps) = open_device(backend, precision, Some(vram_limit_bytes))?;
        let budget = VramBudgetPlanner::plan(
            &spec,
            vram_limit_bytes,
            caps.active_precision,
            requested_batch,
            seq_len,
        );
        let (core_weights, engram_weights) = init_deterministic(&spec, seed);
        let active_prec = caps.active_precision;
        let mut engine = Self::from_weights(spec, device, caps, budget, core_weights, engram_weights)?;
        engine.set_grad_scaler(GradScaler::for_precision(active_prec));
        Ok(engine)
    }

    /// Builds a `BurnComputeEngine` directly from already-loaded host FP32 weight maps
    /// (avoiding redundant deterministic initialization + double GPU upload).
    #[allow(clippy::too_many_arguments)]
    pub fn from_host_weights(
        spec: ModelSpec,
        core_weights: BTreeMap<String, Vec<f32>>,
        engram_weights: Option<Vec<f32>>,
        backend: BackendChoice,
        precision: PrecisionMode,
        vram_limit_bytes: u64,
        requested_batch: usize,
        seq_len: usize,
    ) -> Result<Self> {
        spec.validate_v18_fields().map_err(anyhow::Error::msg)?;
        let (device, caps) = open_device(backend, precision, Some(vram_limit_bytes))?;
        let budget = VramBudgetPlanner::plan(
            &spec,
            vram_limit_bytes,
            caps.active_precision,
            requested_batch,
            seq_len,
        );
        let active_prec = caps.active_precision;
        let mut engine =
            Self::from_weights(spec, device, caps, budget, core_weights, engram_weights)?;
        engine.set_grad_scaler(GradScaler::for_precision(active_prec));
        Ok(engine)
    }

    /// Loads a standard HuggingFace `.safetensors` file or checkpoint directory (`model.safetensors`
    /// or sharded `model.safetensors.index.json`) directly onto the target compute device.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hf_checkpoint(
        spec: ModelSpec,
        path: &Path,
        backend: BackendChoice,
        precision: PrecisionMode,
        vram_limit_bytes: u64,
        requested_batch: usize,
        seq_len: usize,
    ) -> Result<Self> {
        let (core_weights, engram_weights) = load_hf_checkpoint(path, &spec)?;
        let (device, caps) = open_device(backend, precision, Some(vram_limit_bytes))?;
        let budget = VramBudgetPlanner::plan(
            &spec,
            vram_limit_bytes,
            caps.active_precision,
            requested_batch,
            seq_len,
        );
        let active_prec = caps.active_precision;
        let mut engine = Self::from_weights(spec, device, caps, budget, core_weights, engram_weights)?;
        engine.set_grad_scaler(GradScaler::for_precision(active_prec));
        Ok(engine)
    }

    /// Loads CrowdGPT v1.7 flat-packed safetensors blobs (`model__*.safetensors` + optional
    /// `engram__*.safetensors`) directly into a live `BurnComputeEngine`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_v17_flat_blobs(
        spec: ModelSpec,
        model_blob: &Path,
        engram_blob: Option<&Path>,
        backend: BackendChoice,
        precision: PrecisionMode,
        vram_limit_bytes: u64,
        requested_batch: usize,
        seq_len: usize,
    ) -> Result<Self> {
        let (core_weights, engram_weights) = load_v17_flat_blobs(&spec, model_blob, engram_blob)?;
        let (device, caps) = open_device(backend, precision, Some(vram_limit_bytes))?;
        let budget = VramBudgetPlanner::plan(
            &spec,
            vram_limit_bytes,
            caps.active_precision,
            requested_batch,
            seq_len,
        );
        let active_prec = caps.active_precision;
        let mut engine = Self::from_weights(spec, device, caps, budget, core_weights, engram_weights)?;
        engine.set_grad_scaler(GradScaler::for_precision(active_prec));
        Ok(engine)
    }

    /// Exports current FP32 master weights + Engram table as a standard HuggingFace checkpoint
    /// (`config.json` + `model.safetensors`).
    pub fn save_hf_checkpoint(
        &self,
        dir: &Path,
        dtype: SaveDType,
        keep_controls_f32: bool,
    ) -> Result<()> {
        let core = if let Some(g_opt) = &self.gpu_optim {
            g_opt.export_master_weights(&self.gpu_params)
        } else {
            let mut m = BTreeMap::new();
            for (name, slot) in &self.host_optim.slots {
                m.insert(name.clone(), slot.master.clone());
            }
            m
        };
        let engram = self.engram_table.as_ref().map(|t| t.weights.as_slice());
        save_hf_checkpoint(dir, &self.spec, &core, engram, dtype, keep_controls_f32)
    }

    /// Plans `(gpu_optim_mode, max_cached_fused_blocks, compress_saved_acts, save_ffn_act)`
    /// jointly against `vram_limit_bytes` so:
    /// - 6 GB floor (`< 7.2 GiB`) / non-BF16 `< 11 GiB`: `0` cached blocks, fused `HostAdamW`.
    /// - 8 GB BF16 (`>= 7.2 GiB`, e.g. RTX 3060 Ti/3070/4060/4060 Ti 8 GB): **zero-duplication
    ///   `Bf16Residual8Bit` GPU AdamW** (`4.03 B/param = 2.67 GB`, `<= 1 FP32 ULP`, 0 CPU spikes!).
    /// - 10–16 GB BF16 (RTX 3080/3060-12G/4070/5070/4080/5080, RX 9070 XT): `Bf16Residual8Bit`
    ///   GPU AdamW + **blockwise INT8 saved-activation compression** (~10/28 cached blocks on 12 GB,
    ///   ~20/28 cached blocks on 16 GB RTX 5080 with exact FP32 grads!).
    /// - 24 GB BF16 (RTX 3090/4090): full FP32 `GpuAdamW` + INT8 saved-activation compression
    ///   -> **28/28 ALL blocks cached** (zero block recomputation!).
    /// - 32+ GB (R9700, RTX 5090): full FP32 `GpuAdamW` + **28/28 uncompressed** (`compress=false`,
    ///   `save_ffn_act=true` -> zero compression overhead!).
    fn plan_high_vram_policy(
        spec: &ModelSpec,
        caps: &EngineCapabilities,
        budget: &VramBudgetPlan,
        core_params: usize,
    ) -> (Option<GpuAdamWMode>, usize, bool, bool) {
        if caps.backend.contains("cpu") || budget.stream_grads_to_host {
            return (None, 0, false, false);
        }
        let eff_layers = spec.effective_layers();
        let tokens_per_step = budget.micro_batch.saturating_mul(budget.seq_len);
        // Only retain extra FFN post-SwiGLU `act` tensors on 48–96 GB GPUs (or short seq <= 2048),
        // since at B=2 T=4096 it adds ~1.74 GiB across 28 blocks.
        let save_ffn_act_uncomp = (budget.vram_limit_bytes >= 36 * 1024 * 1024 * 1024)
            || (budget.vram_limit_bytes >= 14 * 1024 * 1024 * 1024 && tokens_per_step <= 2048);

        // Exact measured weighted per-block cache footprint across DeltaNet (75%) + GQA (25%)
        // stages, INCLUDING DeltaNetSaved's 17 uncompressed WY tensors (26.13 B/elem alone!):
        // - DeltaNetBlockSaved: 56.8 B/elem raw (62.1 w/ ffn.act), 44.3 B/elem w/ INT8 compression.
        // - GqaBlockSaved:      28.0 B/elem raw (33.4 w/ ffn.act), 18.3 B/elem w/ INT8 compression.
        // - Weighted average (75% DeltaNet + 25% GQA) + CubeCL PoolArena slab overhead:
        //   * Uncompressed: 49.6 B/elem raw -> `54 B/elem` (54.9 -> `60 B/elem` w/ save_ffn_act).
        //   * Compressed:   37.8 B/elem raw + dual-bucket PoolArena -> `43 B/elem`.
        let uncomp_factor: u64 = if save_ffn_act_uncomp { 60 } else { 54 };
        let comp_factor: u64 = 43;
        let elem_base = (budget.micro_batch as u64)
            .saturating_mul(budget.seq_len as u64)
            .saturating_mul(spec.hidden_size as u64)
            .max(1);
        let uncomp_per_block_bytes = elem_base.saturating_mul(uncomp_factor).max(1);
        let comp_per_block_bytes = elem_base.saturating_mul(comp_factor).max(1);

        let fp32_optim_bytes = (core_params as u64).saturating_mul(12);
        let q8_optim_bytes = ((core_params as f64) * GpuAdamWMode::Blockwise8Bit.bytes_per_param())
            .ceil() as u64;
        let bf16res_optim_bytes =
            ((core_params as f64) * GpuAdamWMode::Bf16Residual8Bit.bytes_per_param()).ceil() as u64;

        let gpu_optim_env = std::env::var("CG_GPU_OPTIM")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase());
        let env_mode: Option<Option<GpuAdamWMode>> = match gpu_optim_env.as_deref() {
            Some("0" | "false" | "off" | "no" | "host") => Some(None),
            Some("bf16res" | "res8" | "compact8") => Some(Some(
                if caps.active_precision == PrecisionMode::Bf16 {
                    GpuAdamWMode::Bf16Residual8Bit
                } else {
                    GpuAdamWMode::Blockwise8Bit
                },
            )),
            Some("8bit" | "8" | "compact" | "q8") => Some(Some(GpuAdamWMode::Blockwise8Bit)),
            Some("1" | "true" | "on" | "yes" | "fp32" | "f32" | "32") => {
                Some(Some(GpuAdamWMode::Fp32))
            }
            _ => None,
        };

        let act_compress_env: Option<bool> = match std::env::var("CG_ACT_COMPRESS")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "false" | "off" | "no") => Some(false),
            Some("1" | "true" | "on" | "yes") => Some(true),
            _ => None,
        };

        let min_fp32_limit: u64 = if caps.backend.contains("rocm") {
            25 * 1024 * 1024 * 1024
        } else {
            22 * 1024 * 1024 * 1024
        };
        let min_q8_limit: u64 = 11 * 1024 * 1024 * 1024;
        let min_bf16res_limit: u64 = (7.2 * 1024.0 * 1024.0 * 1024.0) as u64;
        let usable_bytes = if budget.vram_limit_bytes >= 28 * 1024 * 1024 * 1024 {
            // 32+ GB GPUs (R9700, RTX 5090, PRO 6000): ample fixed headroom -> 28/28 cached blocks
            (budget.vram_limit_bytes as f64 * 0.92) as u64
        } else if budget.vram_limit_bytes >= 20 * 1024 * 1024 * 1024 {
            // 24 GB GPUs (RTX 3090/4090): FP32 GPU AdamW + ~12–14/28 cached blocks (~3 GiB safe margin)
            (budget.vram_limit_bytes as f64 * 0.88) as u64
        } else if budget.vram_limit_bytes < (8.5 * 1024.0 * 1024.0 * 1024.0) as u64 {
            // 8 GB BF16 (`0` cached blocks): Linux (7.5 GiB lim -> 6.75 GiB usable) fits Bf16Residual8Bit
            // (~6.60 GiB est, ~6.9/8.0 GiB real); Windows (7.0 GiB lim after 1 GiB WDDM reserve -> 6.30 GiB)
            // stays safely on HostAdamW (~5.4/8.0 GiB) to prevent WDDM Shared GPU Memory spilling.
            (budget.vram_limit_bytes as f64 * 0.90) as u64
        } else {
            // 10–16 GB GPUs (RTX 3080/4070/5070/4080/5080, RX 9070 XT): keep >=16% CubeCL PoolArena
            // + transient headroom so Windows WDDM never spills to Shared GPU Memory (Issue #571).
            (budget.vram_limit_bytes as f64 * 0.84) as u64
        };

        let gpu_optim_mode = if let Some(forced) = env_mode {
            forced
        } else if budget.offload_optimizer_to_host {
            None
        } else {
            let min_cache_with_fp32 = uncomp_per_block_bytes.saturating_mul((eff_layers / 4) as u64);
            if budget.vram_limit_bytes >= min_fp32_limit
                && budget
                    .est_gpu_peak_bytes
                    .saturating_add(fp32_optim_bytes)
                    .saturating_add(min_cache_with_fp32)
                    <= usable_bytes
            {
                Some(GpuAdamWMode::Fp32)
            } else if caps.active_precision == PrecisionMode::Bf16
                && budget.vram_limit_bytes >= min_bf16res_limit
                && budget
                    .est_gpu_peak_bytes
                    .saturating_add(bf16res_optim_bytes)
                    <= usable_bytes
            {
                Some(GpuAdamWMode::Bf16Residual8Bit)
            } else if budget.vram_limit_bytes >= min_q8_limit
                && budget
                    .est_gpu_peak_bytes
                    .saturating_add(q8_optim_bytes)
                    <= usable_bytes
            {
                Some(GpuAdamWMode::Blockwise8Bit)
            } else {
                None
            }
        };

        let forced_cache_blocks = std::env::var("CG_CACHE_BLOCKS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok());

        if budget.vram_limit_bytes < (8.5 * 1024.0 * 1024.0 * 1024.0) as u64 {
            let blocks = forced_cache_blocks.unwrap_or(0).min(eff_layers);
            let compress = blocks > 0 && act_compress_env.unwrap_or(true);
            return (gpu_optim_mode, blocks, compress, false);
        }

        let optim_bytes = match gpu_optim_mode {
            Some(GpuAdamWMode::Fp32) => fp32_optim_bytes,
            Some(GpuAdamWMode::Blockwise8Bit) => q8_optim_bytes,
            Some(GpuAdamWMode::Bf16Residual8Bit) => bf16res_optim_bytes,
            None => 0,
        };
        let base_plus_optim = budget.est_gpu_peak_bytes.saturating_add(optim_bytes);
        let headroom = usable_bytes.saturating_sub(base_plus_optim);
        let uncomp_blocks = ((headroom / uncomp_per_block_bytes) as usize).min(eff_layers);
        let comp_blocks = ((headroom / comp_per_block_bytes) as usize).min(eff_layers);

        // Only pay INT8 pack/unpack + dual-bucket PoolArena overhead when it unlocks >= 3 extra blocks.
        let compress_saved_acts = match act_compress_env {
            Some(v) => v,
            None => uncomp_blocks < eff_layers && comp_blocks >= uncomp_blocks.saturating_add(3),
        };
        let max_blocks = if let Some(forced) = forced_cache_blocks {
            forced.min(eff_layers)
        } else if compress_saved_acts {
            comp_blocks
        } else {
            uncomp_blocks
        };
        let save_ffn_act = !compress_saved_acts && save_ffn_act_uncomp;
        (gpu_optim_mode, max_blocks, compress_saved_acts, save_ffn_act)
    }

    pub fn from_weights(
        spec: ModelSpec,
        device: Device,
        caps: EngineCapabilities,
        budget: VramBudgetPlan,
        core_weights: BTreeMap<String, Vec<f32>>,
        engram_weights: Option<Vec<f32>>,
    ) -> Result<Self> {
        spec.validate_v18_fields().map_err(anyhow::Error::msg)?;
        let compute_dtype = burn_dtype(caps.active_precision);
        // When host-gradient streaming is active, keep 2D stage grads in `compute_dtype` (F16/BF16).
        // When unstreamed, keep BF16 grads on <=14 GiB BF16 GPUs (1.32 GB vs 2.64 GB, unlocking
        // 8 GB BF16 zero-duplication GPU AdamW and giving 12 GB cards ~10 cached compressed blocks!)
        // and FP32 grads on >=15 GiB / F16 / F32 budgets.
        let grad_dtype = if budget.stream_grads_to_host {
            compute_dtype
        } else if compute_dtype == DType::BF16
            && budget.vram_limit_bytes <= (13.5 * 1024.0 * 1024.0 * 1024.0) as u64
        {
            DType::BF16
        } else {
            DType::F32
        };

        let param_specs = crate::weights::parameter_specs(&spec);
        let mut is_1d_control = BTreeMap::new();
        let mut gpu_params = BTreeMap::new();
        let mut host_optim = HostAdamW::new(HostAdamWConfig::default());
        let stream_grads_to_host = budget.stream_grads_to_host;
        let (gpu_optim_mode, max_cached_fused_blocks, compress_saved_acts, save_ffn_act) =
            Self::plan_high_vram_policy(&spec, &caps, &budget, spec.core_param_count());
        let mut gpu_optim = gpu_optim_mode
            .map(|mode| GpuAdamW::with_mode(HostAdamWConfig::default(), mode));

        for pspec in param_specs {
            let numel = pspec.numel();
            let is_1d = pspec.is_1d_control;
            let shape_2d = if pspec.shape.len() == 2 {
                Some((pspec.shape[0], pspec.shape[1]))
            } else {
                None
            };
            let name = pspec.name;
            let values = core_weights
                .get(&name)
                .with_context(|| format!("missing weight tensor '{name}'"))?;
            if values.len() != numel {
                bail!("weight '{name}' has {} elements, expected {numel}", values.len());
            }
            let target_dtype = if is_1d { DType::F32 } else { compute_dtype };
            let is_frozen = spec.is_param_frozen(&name);
            is_1d_control.insert(name.clone(), is_1d);

            if let Some(g_opt) = gpu_optim.as_mut() {
                if g_opt.mode() == GpuAdamWMode::Bf16Residual8Bit && target_dtype == DType::BF16 {
                    let param_t = upload_f32_1d(values, &device, DType::BF16);
                    gpu_params.insert(name.clone(), param_t);
                    if is_frozen {
                        // Astra `idea_021`: zero `master_res` GPU alloc + exact bit-identical
                        // export for intact frozen anchors (eliminates +32768 midpoint 1-ULP bans!)
                        g_opt.register_frozen_bf16_anchor(name.clone(), values.clone(), shape_2d);
                    } else {
                        // Direct CPU->GPU BF16 + low-16-bit residual upload (ZERO FP32 master GPU alloc!)
                        let master_res = upload_bf16_residual_u32(values, &device);
                        g_opt.register_bf16_residual_with_shape(name.clone(), numel, master_res, shape_2d, &device);
                    }
                } else {
                    let master_f32 = upload_f32_1d(values, &device, DType::F32);
                    let param_t = if target_dtype == DType::F32 {
                        upload_f32_1d(values, &device, DType::F32)
                    } else {
                        cast_to(master_f32.clone(), target_dtype)
                    };
                    gpu_params.insert(name.clone(), param_t);
                    g_opt.register_with_shape(name.clone(), master_f32, shape_2d, &device);
                    if is_frozen {
                        g_opt.set_frozen(&name, true);
                    }
                }
            } else {
                host_optim.register_with_shape(name.clone(), values.clone(), shape_2d);
                if is_frozen {
                    host_optim.set_frozen(&name, true);
                }
            }
        }

        let engram_table = match (&spec.engram, engram_weights) {
            (Some(eg), Some(w)) => Some(HostEngramTable::new(eg.buckets, eg.dim, w)),
            _ => None,
        };

        if gpu_optim.is_some() {
            Self::pack_block_projections(&spec, &mut gpu_params);
        } else {
            Self::upload_host_weights_packed_slabs(
                &spec,
                &host_optim,
                &is_1d_control,
                &device,
                compute_dtype,
                &mut gpu_params,
                true,
            );
        }

        let stages = build_stages(&spec);
        let ckpt_stages = stages.len();
        let step_cache = Some(StepCache::new(&spec, budget.seq_len, budget.attn_tile, &device));

        Ok(Self {
            spec,
            device,
            caps,
            budget,
            compute_dtype,
            grad_dtype,
            stages,
            is_1d_control,
            gpu_params,
            gpu_grads: BTreeMap::new(),
            gpu_grads_uninit: HashSet::new(),
            host_optim,
            gpu_optim,
            engram_table,
            ckpt_stages,
            max_cached_fused_blocks,
            save_ffn_act,
            compress_saved_acts,
            stream_grads_to_host,
            pending_gpu_grad_bytes: 0,
            stream_flush_threshold_bytes: 384 * 1024 * 1024,
            step_cache,
            grad_scaler: GradScaler::disabled(),
            emb_shared_beta: 1.0,
            capture_preview: false,
            last_preview_cards: Vec::new(),
        })
    }

    pub fn set_capture_preview(&mut self, enable: bool) {
        self.capture_preview = enable;
        if !enable {
            self.last_preview_cards.clear();
        }
    }

    pub fn take_preview_cards(&mut self) -> Vec<PreviewCard> {
        std::mem::take(&mut self.last_preview_cards)
    }

    /// Picks up to 6 `(batch_idx, token_pos)` positions matching upstream `client.py` /
    /// `crowdgpt_burn` and computes their FP32 logits `[k, vocab]` on GPU without forcing a sync.
    fn build_preview_logits(
        &self,
        hidden_inner: &Tensor<3>,
        batch: usize,
        seq_len: usize,
    ) -> Option<(Vec<(usize, usize)>, Tensor<2>)> {
        let mut items: Vec<(usize, usize)> = Vec::with_capacity(6);
        if seq_len > 0 {
            for b in 0..batch.min(3) {
                items.push((b, seq_len - 1));
            }
            for offset in [24usize, 48, 72] {
                if let Some(p) = seq_len.checked_sub(offset + 1) {
                    if p >= 9 {
                        items.push((0, p));
                    }
                }
            }
        }
        items.truncate(6);
        if items.is_empty() {
            return None;
        }
        let d = self.spec.hidden_size;
        let v = self.spec.vocab_size;
        let wte_raw = self.gpu_params[WTE].clone().reshape([v, d]);
        let w_dt = wte_raw.dtype();
        let rows: Vec<Tensor<2>> = items
            .iter()
            .map(|&(b, p)| {
                let row = hidden_inner
                    .clone()
                    .narrow(0, b, 1)
                    .narrow(1, p, 1)
                    .reshape([1, d]);
                cast_to(row, w_dt)
            })
            .collect();
        let h_rows = if rows.len() == 1 {
            rows.into_iter().next().unwrap()
        } else {
            Tensor::cat(rows, 0)
        };
        let logits = h_rows.matmul(wte_raw.transpose());
        Some((items, cast_to(logits, DType::F32)))
    }

    pub fn optimizer_mode_label(&self) -> &'static str {
        match &self.gpu_optim {
            Some(g) => g.label(),
            None => match self.host_optim.config.mode {
                cg_engine::HostOptimMode::AdamW => "host-adamw-fp32",
                cg_engine::HostOptimMode::Muon => "host-muon-fp32",
                cg_engine::HostOptimMode::NorMuon => "host-normuon-fp32",
            },
        }
    }

    /// Returns the canonical versioned `inner_optim_profile` ID corresponding to the engine's
    /// ACTUAL realized inner optimizer family, EXACT state precision class, and full hyperparameters
    /// (Astra `#011/#012/idea_024`: never alias `Blockwise8Bit` FP32-master Q8 or Q8 AdamW to
    /// `Bf16Residual8Bit` or `Fp32State`, and fail closed to `"custom_unregistered"` on any deviation!).
    pub fn active_optim_profile_id(&self) -> &'static str {
        let cfg = self
            .gpu_optim
            .as_ref()
            .map_or(&self.host_optim.config, |g| &g.config);
        let gpu_mode = self.gpu_optim.as_ref().map(|g| g.mode());
        let force_fp32_ns5 = matches!(
            std::env::var("CG_MUON_NS5_FP32").ok().as_deref().map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "on")
        );
        let candidate = match (cfg.mode, gpu_mode) {
            (cg_engine::HostOptimMode::AdamW, None | Some(GpuAdamWMode::Fp32)) => {
                &cg_proto::PROFILE_ADAMW_V1
            }
            (cg_engine::HostOptimMode::Muon, None | Some(GpuAdamWMode::Fp32)) => {
                &cg_proto::PROFILE_MUON_NS5_FRESH_V1
            }
            (cg_engine::HostOptimMode::NorMuon, None | Some(GpuAdamWMode::Fp32)) => {
                &cg_proto::PROFILE_NORMUON_NS5_FRESH_V1
            }
            (cg_engine::HostOptimMode::NorMuon, Some(GpuAdamWMode::Bf16Residual8Bit)) => {
                &cg_proto::PROFILE_NORMUON_8BIT_NS5_FRESH_V1
            }
            // Plain `Blockwise8Bit` (FP32 master + Q8 moments) and Q8 AdamW have distinct state
            // classes not yet registered in the signed profile registry -> fail closed!
            _ => return "custom_unregistered",
        };
        if force_fp32_ns5 && cfg.mode != cg_engine::HostOptimMode::AdamW {
            return "custom_unregistered";
        }
        let eq = |a: f32, b: f32| a.to_bits() == b.to_bits();
        let hparams_match = eq(cfg.lr, candidate.lr)
            && eq(cfg.engram_lr, candidate.engram_lr)
            && eq(cfg.beta1, candidate.beta1)
            && eq(cfg.beta2, candidate.beta2)
            && eq(cfg.eps, candidate.eps)
            && eq(cfg.weight_decay, candidate.weight_decay)
            && eq(cfg.grad_clip_norm, candidate.grad_clip_norm)
            && eq(cfg.muon_lr, candidate.muon_lr)
            && eq(cfg.muon_momentum, candidate.muon_momentum)
            && cfg.muon_ns_steps == candidate.muon_ns_steps
            && eq(cfg.muon_norm_beta2, candidate.muon_norm_beta2)
            && eq(cfg.muon_weight_decay, candidate.muon_weight_decay);
        if hparams_match {
            candidate.id
        } else {
            "custom_unregistered"
        }
    }

    /// Applies a validated versioned [`cg_proto::InnerOptimProfileSpec`] to this engine's inner
    /// optimizer (setting exact hyperparameters, NS5 steps, and mode cleanly).
    pub fn apply_inner_optim_profile(
        &mut self,
        profile: &cg_proto::InnerOptimProfileSpec,
    ) -> Result<()> {
        let mode = match profile.family {
            cg_proto::InnerOptimFamily::AdamW => cg_engine::HostOptimMode::AdamW,
            cg_proto::InnerOptimFamily::Muon => cg_engine::HostOptimMode::Muon,
            cg_proto::InnerOptimFamily::NorMuon => cg_engine::HostOptimMode::NorMuon,
        };
        self.set_optimizer_mode(mode, Some(profile.muon_lr), Some(profile.muon_weight_decay));
        let apply_cfg = |cfg: &mut cg_engine::HostAdamWConfig| {
            cfg.lr = profile.lr;
            cfg.engram_lr = profile.engram_lr;
            cfg.beta1 = profile.beta1;
            cfg.beta2 = profile.beta2;
            cfg.eps = profile.eps;
            cfg.weight_decay = profile.weight_decay;
            cfg.grad_clip_norm = profile.grad_clip_norm;
            cfg.muon_lr = profile.muon_lr;
            cfg.muon_momentum = profile.muon_momentum;
            cfg.muon_ns_steps = profile.muon_ns_steps;
            cfg.muon_norm_beta2 = profile.muon_norm_beta2;
            cfg.muon_weight_decay = profile.muon_weight_decay;
        };
        apply_cfg(&mut self.host_optim.config);
        if let Some(g_opt) = self.gpu_optim.as_mut() {
            apply_cfg(&mut g_opt.config);
        }
        Ok(())
    }

    pub fn optimizer_ns_calls(&self) -> u64 {
        match &self.gpu_optim {
            Some(g) => g.ns_calls(),
            None => self.host_optim.ns_calls(),
        }
    }

    pub fn max_cached_fused_blocks(&self) -> usize {
        self.max_cached_fused_blocks
    }

    pub fn compress_saved_acts(&self) -> bool {
        self.compress_saved_acts
    }

    pub fn grad_dtype_label(&self) -> &'static str {
        match self.grad_dtype {
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            _ => "fp32",
        }
    }

    pub fn set_stream_grads_to_host(&mut self, enable: bool) {
        self.stream_grads_to_host = enable;
        if enable {
            self.max_cached_fused_blocks = 0;
            self.compress_saved_acts = false;
            self.grad_dtype = self.compute_dtype;
            if let Some(g_opt) = self.gpu_optim.take() {
                let shape_map: BTreeMap<String, Option<(usize, usize)>> =
                    crate::weights::parameter_specs(&self.spec)
                        .into_iter()
                        .map(|ps| {
                            let s2 = if ps.shape.len() == 2 {
                                Some((ps.shape[0], ps.shape[1]))
                            } else {
                                None
                            };
                            (ps.name, s2)
                        })
                        .collect();
                let masters = g_opt.export_master_weights(&self.gpu_params);
                for (name, vals) in masters {
                    let frozen = g_opt.slots.get(&name).is_some_and(|s| s.frozen);
                    let shape_2d = shape_map.get(&name).copied().flatten();
                    self.host_optim.register_with_shape(name.clone(), vals, shape_2d);
                    if frozen {
                        self.host_optim.set_frozen(&name, true);
                    }
                }
            }
        }
    }

    pub fn set_stream_flush_threshold_bytes(&mut self, bytes: usize) {
        self.stream_flush_threshold_bytes = bytes.max(1);
    }

    /// Configures shared-mode embedding step projection (`beta < 1.0` enables `embproj1`).
    pub fn set_emb_shared_beta(&mut self, beta: f64) {
        self.emb_shared_beta = if beta.is_finite() {
            beta.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    /// Updates the inner learning rate (proportionally scaling `muon_lr` during warmup so Muon
    /// never stays pinned at peak LR while AdamW warms up — Post-Astra idea_005!).
    pub fn set_learning_rate(&mut self, lr: f32) {
        if lr.is_finite() && lr > 0.0 {
            let old = self.host_optim.config.lr;
            if old.is_finite() && old > 0.0 {
                let ratio = lr / old;
                self.host_optim.config.muon_lr *= ratio;
            }
            self.host_optim.config.lr = lr;
            if let Some(g_opt) = self.gpu_optim.as_mut() {
                if g_opt.config.lr.is_finite() && g_opt.config.lr > 0.0 {
                    g_opt.config.muon_lr *= lr / g_opt.config.lr;
                }
                g_opt.config.lr = lr;
            }
        }
    }

    /// Updates both base and Engram learning rates simultaneously (used for linear warmup).
    pub fn set_learning_rates(&mut self, lr: f32, engram_lr: f32) {
        self.set_learning_rate(lr);
        if engram_lr.is_finite() && engram_lr > 0.0 {
            self.host_optim.config.engram_lr = engram_lr;
            if let Some(g_opt) = self.gpu_optim.as_mut() {
                g_opt.config.engram_lr = engram_lr;
            }
        }
    }

    /// Configures all AdamW hyperparameters across both `HostAdamW` and `GpuAdamW`.
    pub fn set_optimizer_hparams(
        &mut self,
        lr: f32,
        engram_lr: f32,
        weight_decay: f32,
        grad_clip_norm: f32,
    ) {
        let apply = |cfg: &mut HostAdamWConfig| {
            if lr.is_finite() && lr > 0.0 {
                cfg.lr = lr;
            }
            if engram_lr.is_finite() && engram_lr > 0.0 {
                cfg.engram_lr = engram_lr;
            }
            if weight_decay.is_finite() && weight_decay >= 0.0 {
                cfg.weight_decay = weight_decay;
            }
            if grad_clip_norm.is_finite() && grad_clip_norm >= 0.0 {
                cfg.grad_clip_norm = grad_clip_norm;
            }
        };
        apply(&mut self.host_optim.config);
        if let Some(g_opt) = self.gpu_optim.as_mut() {
            apply(&mut g_opt.config);
        }
    }

    /// Configures `AdamW`, `Muon`, or `NorMuon` optimizer mode on `BurnComputeEngine`.
    /// All GPU optimizer modes (`Fp32`, `Blockwise8Bit`, and `Bf16Residual8Bit`) execute Muon and
    /// NorMuon 100% GPU-resident with zero PCIe round-trips (unlocking `< 12 GiB` consumer-GPU
    /// 1B Crowd-v1.8 NorMuon!). Resets optimizer moments cleanly on any family change.
    pub fn set_optimizer_mode(
        &mut self,
        mode: cg_engine::HostOptimMode,
        muon_lr: Option<f32>,
        muon_weight_decay: Option<f32>,
    ) {
        let mode_changed = self.host_optim.config.mode != mode;
        if mode_changed {
            self.host_optim.reset_all_states();
        }
        self.host_optim.config.mode = mode;
        if let Some(mlr) = muon_lr.filter(|x| x.is_finite() && *x > 0.0) {
            self.host_optim.config.muon_lr = mlr;
        }
        if let Some(mwd) = muon_weight_decay.filter(|x| x.is_finite() && *x >= 0.0) {
            self.host_optim.config.muon_weight_decay = mwd;
        }
        if let Some(g_opt) = self.gpu_optim.as_mut() {
            let gpu_mode_changed = g_opt.config.mode != mode;
            // Assign destination mode BEFORE reset_all_states so lazy `v` & 8-bit `m`-only
            // allocation matches the new mode!
            g_opt.config.mode = mode;
            if gpu_mode_changed {
                g_opt.reset_all_states(&self.device);
            }
            if let Some(mlr) = muon_lr.filter(|x| x.is_finite() && *x > 0.0) {
                g_opt.config.muon_lr = mlr;
            }
            if let Some(mwd) = muon_weight_decay.filter(|x| x.is_finite() && *x >= 0.0) {
                g_opt.config.muon_weight_decay = mwd;
            }
        }
    }

    pub fn gpu_grads_is_empty(&self) -> bool {
        self.gpu_grads.len() == self.gpu_grads_uninit.len()
    }

    /// Triggers a batched `Transaction` flush when `stream_grads_to_host` is active and
    /// accumulated resident GPU gradient bytes reach `stream_flush_threshold_bytes`.
    fn maybe_flush_gpu_grads(&mut self) {
        if self.stream_grads_to_host
            && self.pending_gpu_grad_bytes >= self.stream_flush_threshold_bytes
        {
            self.flush_gpu_grads_to_host();
        }
    }

    fn purge_uninit_gpu_grads(&mut self) {
        if self.gpu_grads_uninit.is_empty() {
            return;
        }
        for key in self.gpu_grads_uninit.drain() {
            if let Some(t) = self.gpu_grads.remove(&key) {
                let bytes = t.dims()[0] * t.dtype().size();
                self.pending_gpu_grad_bytes = self.pending_gpu_grad_bytes.saturating_sub(bytes);
            }
        }
    }

    /// Flushes all currently resident GPU gradient buffers into FP32 `host_optim` in bounded
    /// Burn `Transaction` batches (<= 512 MiB per GPU sync, zero `Tensor::cat` copies, native
    /// F16/BF16/F32 PCIe transfer, rayon-parallel in-place CPU decode + accumulate) and drops
    /// GPU tensor handles immediately so CubeCL reuses the memory slabs.
    fn flush_gpu_grads_to_host(&mut self) {
        self.purge_uninit_gpu_grads();
        if self.gpu_grads.is_empty() {
            self.pending_gpu_grad_bytes = 0;
            return;
        }
        let pending = std::mem::take(&mut self.gpu_grads);
        self.pending_gpu_grad_bytes = 0;

        const MAX_TX_BYTES: usize = 512 * 1024 * 1024;
        let mut iter = pending.into_iter().peekable();
        while iter.peek().is_some() {
            let mut names: Vec<String> = Vec::new();
            let mut tx = Transaction::default();
            let mut batch_bytes: usize = 0;
            while let Some((name, g_tensor)) = iter.next() {
                let t_bytes = g_tensor.dims()[0] * g_tensor.dtype().size();
                names.push(name);
                tx = tx.register(g_tensor);
                batch_bytes += t_bytes;
                if batch_bytes >= MAX_TX_BYTES {
                    break;
                }
            }
            let datas = tx.execute();
            let mut unpacked_meta: Vec<(String, usize, PackedGradDType, usize, usize)> =
                Vec::with_capacity(names.len() * 2);
            for (idx, (n, d)) in names.iter().zip(datas.iter()).enumerate() {
                let kind = match d.dtype() {
                    DType::F32 => PackedGradDType::F32,
                    DType::F16 => PackedGradDType::F16,
                    DType::BF16 => PackedGradDType::Bf16,
                    other => panic!("unsupported gradient dtype in flush: {other:?}"),
                };
                let elem_bytes = d.dtype().size();
                if let Some(members) = self.packed_grad_members(n) {
                    for (member_name, off, len) in members {
                        unpacked_meta.push((
                            member_name,
                            idx,
                            kind,
                            off * elem_bytes,
                            (off + len) * elem_bytes,
                        ));
                    }
                } else {
                    let b_len = d.bytes().len();
                    unpacked_meta.push((n.clone(), idx, kind, 0, b_len));
                }
            }
            let items: Vec<(&str, PackedGradDType, &[u8])> = unpacked_meta
                .iter()
                .map(|(m_name, idx, kind, b0, b1)| {
                    (m_name.as_str(), *kind, &datas[*idx].bytes()[*b0..*b1])
                })
                .collect();
            self.host_optim.accumulate_batch_bytes(&items);
        }
    }

    pub fn set_grad_scaler(&mut self, scaler: GradScaler) {
        self.grad_scaler = scaler;
    }

    pub fn grad_scaler(&self) -> &GradScaler {
        &self.grad_scaler
    }

    pub fn grad_scaler_mut(&mut self) -> &mut GradScaler {
        &mut self.grad_scaler
    }

    /// Injects a synthetic gradient into `gpu_grads` (used by unit/integration tests to verify
    /// `GradScaler` overflow detection and rollback deterministically).
    pub fn inject_gpu_grad(&mut self, name: &str, values: &[f32]) {
        let g = upload_f32_1d(values, &self.device, DType::F32);
        self.add_gpu_grad(name, g);
    }

    /// Replaces master + GPU weights in-place and resets optimizer moments (reuses compiled GPU
    /// kernels across rounds, Layer-2 Canary probes, and Layer-3 Spot-Audits with zero overhead!).
    /// Accepts either `&BTreeMap<String, Vec<f32>>` or zero-copy `&BTreeMap<String, Arc<Vec<f32>>>`.
    pub fn reload_weights<V: Borrow<Vec<f32>>>(&mut self, weights: &BTreeMap<String, V>) -> Result<()> {
        self.gpu_grads.clear();
        self.gpu_grads_uninit.clear();
        self.pending_gpu_grad_bytes = 0;
        self.gpu_params.retain(|k, _| !k.contains(".__packed_"));
        if let Some(g_opt) = self.gpu_optim.as_mut() {
            for (name, slot) in g_opt.slots.iter_mut() {
                let src: &[f32] = weights
                    .get(name)
                    .with_context(|| format!("missing weight '{name}' in reload_weights"))?
                    .borrow();
                if src.len() != slot.numel {
                    bail!(
                        "reload_weights shape mismatch on '{name}': {} vs {}",
                        src.len(),
                        slot.numel
                    );
                }
                let is_1d = self.is_1d_control.get(name).copied().unwrap_or(true);
                let target_dtype = if is_1d { DType::F32 } else { self.compute_dtype };
                self.gpu_params.remove(name);
                slot.master = None;
                slot.master_res = None;
                slot.frozen_exact_master = None;
                slot.frozen_gpu_bytes_fnv64 = None;
                slot.m = None;
                slot.v = None;
                slot.row_v = None;
                slot.mv_packed = None;
                slot.mv_scales = None;
                slot.step_count = 0;
                if g_opt.mode == GpuAdamWMode::Bf16Residual8Bit && target_dtype == DType::BF16 {
                    let param_t = upload_f32_1d(src, &self.device, DType::BF16);
                    self.gpu_params.insert(name.clone(), param_t);
                    if slot.frozen {
                        slot.frozen_gpu_bytes_fnv64 = Some(
                            crate::kernels::gpu_adamw::fnv64_bf16_from_f32(src),
                        );
                        slot.frozen_exact_master = Some(src.to_vec());
                    } else {
                        let master_res = upload_bf16_residual_u32(src, &self.device);
                        slot.master_res = Some(master_res);
                    }
                } else {
                    let master_f32 = upload_f32_1d(src, &self.device, DType::F32);
                    let param_t = if target_dtype == DType::F32 {
                        upload_f32_1d(src, &self.device, DType::F32)
                    } else {
                        cast_to(master_f32.clone(), target_dtype)
                    };
                    self.gpu_params.insert(name.clone(), param_t);
                    slot.master = Some(master_f32);
                }
            }
            g_opt.step_count = 0;
            Self::pack_block_projections(&self.spec, &mut self.gpu_params);
        } else {
            for (name, slot) in self.host_optim.slots.iter_mut() {
                let src: &[f32] = weights
                    .get(name)
                    .with_context(|| format!("missing weight '{name}' in reload_weights"))?
                    .borrow();
                if src.len() != slot.master.len() {
                    bail!(
                        "reload_weights shape mismatch on '{name}': {} vs {}",
                        src.len(),
                        slot.master.len()
                    );
                }
                slot.master.copy_from_slice(src);
                slot.reset_state();
            }
            self.host_optim.step_count = 0;
            Self::upload_host_weights_packed_slabs(
                &self.spec,
                &self.host_optim,
                &self.is_1d_control,
                &self.device,
                self.compute_dtype,
                &mut self.gpu_params,
                true,
            );
        }

        if let Some(tbl) = self.engram_table.as_mut() {
            if let Some(src_v) = weights.get("engram.table.weight") {
                let src: &[f32] = src_v.borrow();
                if src.len() != tbl.weights.len() {
                    bail!(
                        "reload_weights engram mismatch: {} vs {}",
                        src.len(),
                        tbl.weights.len()
                    );
                }
                tbl.weights.copy_from_slice(src);
            }
            tbl.m.fill(0.0);
            tbl.v.fill(0.0);
            tbl.zero_grads();
        }
        if self.grad_scaler.is_enabled() {
            self.grad_scaler = GradScaler::for_precision(self.caps.active_precision);
        }
        Ok(())
    }

    /// Fast forward-only loss evaluation (no backward pass, no gradient mutation) used by `cg-verify`
    /// Layer-2 Holdout-Canary Loss-Gate and held-out perplexity tracking.
    pub fn eval_loss_only(&mut self, tokens: &[i64], batch: usize, seq_len: usize) -> Result<f32> {
        if tokens.len() != batch * (seq_len + 1) {
            bail!(
                "eval_loss_only: expected {} tokens, got {}",
                batch * (seq_len + 1),
                tokens.len()
            );
        }
        self.ensure_cache(seq_len);

        let mut inputs_flat = Vec::with_capacity(batch * seq_len);
        let mut targets_flat = Vec::with_capacity(batch * seq_len);
        for row in tokens.chunks_exact(seq_len + 1) {
            inputs_flat.extend_from_slice(&row[..seq_len]);
            targets_flat.extend_from_slice(&row[1..]);
        }

        let engram_gpu = self.engram_table.as_ref().map(|tbl| {
            let [h2, h3] = HostEngramTable::hashes(&inputs_flat, batch, seq_len, tbl.buckets);
            let td = tbl.lookup_tensor_data(&h2, &h3, batch, seq_len, self.compute_dtype);
            Tensor::<3>::from_data(td, (&self.device, self.compute_dtype))
        });

        let d = self.spec.hidden_size;
        let v = self.spec.vocab_size;
        let ids_gpu = upload_ids_2d(inputs_flat, batch, seq_len, &self.device);
        let wte_2d = self.gpu_params[WTE].clone().reshape([v, d]);
        let mut x = embedding(wte_2d.clone(), ids_gpu);
        if x.dtype() != DType::F32 {
            x = x.cast(DType::F32);
        }

        let mut entry_anchor = x.clone();
        let mut first_v0: Option<Tensor<3>> = None;
        let cache = self.step_cache.as_ref().unwrap();
        let stages = self.stages.clone();

        for stage in &stages {
            if matches!(stage, Stage::LoopCond { loop_idx: 0 }) {
                entry_anchor = x.clone();
            }
            let params = self.stage_params(&stage.param_prefix(), false);
            let (next_x, emitted_v0, _aux, _) = Self::run_stage(
                &self.spec,
                stage,
                &params,
                x,
                first_v0.clone(),
                &entry_anchor,
                engram_gpu.as_ref(),
                cache,
                self.compute_dtype,
                false,
                ExecMode::Eval,
                None,
                0.0,
            );
            if let Some(v0) = emitted_v0 {
                first_v0 = Some(v0);
            }
            x = next_x;
        }

        // Compute chunked next-token cross-entropy loss directly via Kernel #1
        let chunk_t = (self.budget.ce_chunk_tokens / batch.max(1)).max(16).min(seq_len);
        let main_denom = (batch * seq_len) as f32;
        let mut nll_gpu = Tensor::<1>::zeros([1], &self.device);
        for start in (0..seq_len).step_by(chunk_t) {
            let n = (seq_len - start).min(chunk_t);
            let h_chunk = x.clone().narrow(1, start, n).reshape([batch * n, d]);
            let mut lbl = Vec::with_capacity(batch * n);
            for b_idx in 0..batch {
                let row = &targets_flat[b_idx * seq_len..(b_idx + 1) * seq_len];
                lbl.extend_from_slice(&row[start..start + n]);
            }
            let labels = upload_ids_2d(lbl, 1, batch * n, &self.device).reshape([batch * n]);
            let (_obj, nll_sum, _dh, _dw) = fused_chunk_ce_fwd_bwd(
                h_chunk,
                wte_2d.clone(),
                labels,
                0.0,
                self.compute_dtype,
                1.0,
            );
            nll_gpu = nll_gpu.add(nll_sum.div_scalar(main_denom));
        }
        Ok(download_f32(nll_gpu)[0])
    }

    pub fn set_ckpt_stages(&mut self, n: usize) {
        self.ckpt_stages = n.min(self.stages.len());
    }

    pub fn set_attn_tile(&mut self, tile: usize) {
        self.budget.attn_tile = tile.max(64);
        self.step_cache = None;
    }

    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    fn ensure_cache(&mut self, seq_len: usize) {
        let needs_rebuild = self
            .step_cache
            .as_ref()
            .is_none_or(|c| c.seq_len != seq_len || c.attn_tile != self.budget.attn_tile);
        if needs_rebuild {
            self.step_cache = Some(StepCache::new(
                &self.spec,
                seq_len,
                self.budget.attn_tile,
                &self.device,
            ));
        }
    }

    fn packed_group_specs(spec: &ModelSpec) -> Vec<(String, Vec<String>)> {
        let mut prefixes = Vec::new();
        for i in 0..spec.num_entry_layers {
            prefixes.push((
                format!("entry_blocks.{i}"),
                spec.block_uses_deltanet(BlockSection::Entry, i),
            ));
        }
        for i in 0..spec.num_core_layers {
            prefixes.push((
                format!("core_blocks.{i}"),
                spec.block_uses_deltanet(BlockSection::Core, i),
            ));
        }
        for i in 0..spec.num_exit_layers {
            prefixes.push((
                format!("exit_blocks.{i}"),
                spec.block_uses_deltanet(BlockSection::Exit, i),
            ));
        }

        let mut groups = Vec::with_capacity(prefixes.len() * 3);
        for (prefix, uses_dn) in prefixes {
            groups.push((
                format!("{prefix}.__packed_gate_up"),
                vec![
                    format!("{prefix}.gate_proj.weight"),
                    format!("{prefix}.up_proj.weight"),
                ],
            ));
            if uses_dn {
                groups.push((
                    format!("{prefix}.__packed_qkvg"),
                    vec![
                        format!("{prefix}.deltanet.q_proj.weight"),
                        format!("{prefix}.deltanet.k_proj.weight"),
                        format!("{prefix}.deltanet.v_proj.weight"),
                        format!("{prefix}.deltanet.g_proj.weight"),
                    ],
                ));
                groups.push((
                    format!("{prefix}.__packed_ab"),
                    vec![
                        format!("{prefix}.deltanet.alpha_proj.weight"),
                        format!("{prefix}.deltanet.beta_proj.weight"),
                    ],
                ));
            } else {
                groups.push((
                    format!("{prefix}.__packed_qkv"),
                    vec![
                        format!("{prefix}.q_proj.weight"),
                        format!("{prefix}.k_proj.weight"),
                        format!("{prefix}.v_proj.weight"),
                    ],
                ));
            }
        }
        groups
    }

    /// Uploads HostAdamW master weights DIRECTLY in packed form (CPU-concatenated `.__packed_*`
    /// groups + standalone weights) with ZERO GPU `Tensor::cat` copies, ZERO `.narrow()` slice
    /// launches, ZERO giant-slab `PoolArena` VRAM inflation, and Rayon-parallel conversion!
    fn upload_host_weights_packed_slabs(
        spec: &ModelSpec,
        host_optim: &HostAdamW,
        is_1d_control: &BTreeMap<String, bool>,
        device: &Device,
        compute_dtype: DType,
        gpu_params: &mut BTreeMap<String, Tensor<1>>,
        include_frozen: bool,
    ) {
        let profile = std::env::var("CG_PROFILE").is_ok();
        let groups = Self::packed_group_specs(spec);
        let mut placed: HashSet<String> = HashSet::new();

        // Each job produces ONE GPU tensor directly (no `Tensor::cat`, no `.narrow()`!).
        let mut jobs: Vec<(String, Vec<&[f32]>, DType)> = Vec::new();
        let mut keys_to_drop: Vec<String> = Vec::new();

        // 1. Direct CPU-concatenated packed projection groups (`__packed_gate_up`, `__packed_qkv`,
        //    `__packed_qkvg`, `__packed_ab`): replaces 176 uploads + 68 GPU `Tensor::cat`s + 176
        //    `narrow()` slices with 68 direct contiguous uploads!
        for (packed_key, members) in &groups {
            if members.is_empty() {
                continue;
            }
            let all_present = members.iter().all(|m| host_optim.slots.contains_key(m));
            if !all_present {
                continue;
            }
            let any_needs_sync = members
                .iter()
                .any(|m| include_frozen || !host_optim.slots[m].frozen);
            for m in members {
                placed.insert(m.clone());
            }
            if !any_needs_sync {
                continue;
            }
            let group_is_1d = is_1d_control.get(&members[0]).copied().unwrap_or(false);
            let target_dtype = if group_is_1d { DType::F32 } else { compute_dtype };
            let slices: Vec<&[f32]> = members
                .iter()
                .map(|m| host_optim.slots[m].master.as_slice())
                .collect();
            for m in members {
                keys_to_drop.push(m.clone());
            }
            keys_to_drop.push(packed_key.clone());
            jobs.push((packed_key.clone(), slices, target_dtype));
        }

        // 2. Standalone parameters (`WTE`, `o_proj`, `down_proj`, `deltanet.proj`, 1D controls, MoE)
        for (name, slot) in &host_optim.slots {
            if placed.contains(name) || (!include_frozen && slot.frozen) {
                continue;
            }
            let is_1d = is_1d_control.get(name).copied().unwrap_or(true);
            let target_dtype = if is_1d { DType::F32 } else { compute_dtype };
            keys_to_drop.push(name.clone());
            jobs.push((name.clone(), vec![slot.master.as_slice()], target_dtype));
        }

        if jobs.is_empty() {
            return;
        }

        if include_frozen {
            gpu_params.clear();
        } else {
            for k in &keys_to_drop {
                gpu_params.remove(k);
            }
        }

        let mut convert_ms = 0.0_f64;
        let mut h2d_ms = 0.0_f64;
        let n_jobs = jobs.len();

        // Overlap CPU Rayon FP32->BF16/F16 staging with PCIe H2D upload via a bounded 2-slot
        // producer/consumer pipeline so chunk `k+1` converts on CPU while chunk `k` uploads!
        let (tx, rx) = std::sync::mpsc::sync_channel::<(f64, Vec<(&str, TensorData, DType)>)>(2);
        std::thread::scope(|s| {
            let jobs_ref = &jobs;
            s.spawn(move || {
                for chunk in jobs_ref.chunks(16) {
                    let t0 = Instant::now();
                    let packed_tds: Vec<(&str, TensorData, DType)> = chunk
                        .par_iter()
                        .map(|(name, slices, dt)| {
                            (name.as_str(), pack_f32_slices_to_tensor_data(slices, *dt), *dt)
                        })
                        .collect();
                    let c_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if tx.send((c_ms, packed_tds)).is_err() {
                        break;
                    }
                }
            });

            for (c_ms, packed_tds) in rx {
                convert_ms += c_ms;
                let t1 = Instant::now();
                for (name, td, dt) in packed_tds {
                    gpu_params.insert(name.to_owned(), upload_tensor_data_1d(td, device, dt));
                }
                h2d_ms += t1.elapsed().as_secs_f64() * 1000.0;
            }
        });

        if profile {
            eprintln!(
                "[profile:weight_sync] direct_tensors={n_jobs} convert={convert_ms:.1}ms h2d={h2d_ms:.1}ms"
            );
        }
    }

    /// Packs per-block parallel projections (`gate+up`, GQA `q+k+v`, DeltaNet `q+k+v+g` and
    /// `alpha+beta`) into single contiguous GPU buffers ONCE after weight load/sync, and replaces
    /// the individual entries with zero-copy `narrow` views (0 bytes extra VRAM, 2.7x fewer GEMM
    /// launches, 2-4x wider Tensor-Core GEMMs, 100% v1.7 checkpoint compatibility).
    fn pack_block_projections(spec: &ModelSpec, gpu_params: &mut BTreeMap<String, Tensor<1>>) {
        let pack_group =
            |params: &mut BTreeMap<String, Tensor<1>>, packed_key: String, keys: &[String]| {
                if !keys.iter().all(|k| params.contains_key(k)) {
                    return;
                }
                let mut tensors = Vec::with_capacity(keys.len());
                let mut lens = Vec::with_capacity(keys.len());
                for k in keys {
                    let t = params.remove(k).unwrap();
                    lens.push(t.dims()[0]);
                    tensors.push(t);
                }
                let packed = Tensor::cat(tensors, 0);
                let mut off = 0usize;
                for (k, len) in keys.iter().zip(lens.iter()) {
                    params.insert(k.clone(), packed.clone().narrow(0, off, *len));
                    off += *len;
                }
                params.insert(packed_key, packed);
            };

        for (packed_key, members) in Self::packed_group_specs(spec) {
            pack_group(gpu_params, packed_key, &members);
        }
    }

    /// Pre-allocates zeroed persistent 2D GPU gradient tensors before the first forward pass
    /// so CubeCL's memory pool keeps permanent `gpu_grads` (~2.5 GiB) completely segregated from
    /// transient `saved_fused` activation slabs (prevents 2x activation slab fragmentation!).
    fn prealloc_gpu_grads(&mut self) {
        let mut packed_members = std::collections::HashSet::<String>::new();
        let packed_keys: Vec<String> = self
            .gpu_params
            .keys()
            .filter(|k| k.contains(".__packed_"))
            .cloned()
            .collect();
        for pkey in &packed_keys {
            if let Some(members) = self.packed_grad_members(pkey) {
                for (m, _, _) in members {
                    packed_members.insert(m);
                }
            }
        }
        let targets: Vec<(String, usize)> = self
            .gpu_params
            .iter()
            .filter_map(|(name, param)| {
                let len = param.dims()[0];
                let is_1d = !name.contains(".__packed_")
                    && self.is_1d_control.get(name).copied().unwrap_or(false);
                if len < 4096 || is_1d || packed_members.contains(name) || name.contains(".experts.")
                {
                    return None;
                }
                if self.spec.is_param_frozen(name) {
                    return None;
                }
                Some((name.clone(), len))
            })
            .collect();

        let Some(tmpl) = self.gpu_params.values().next().cloned() else {
            return;
        };
        let target_dt = self.grad_dtype;
        let elem_bytes = target_dt.size();
        for (name, len) in targets {
            if !self.gpu_grads.contains_key(&name) {
                let buf = empty_uninit_1d_like(&tmpl, len, target_dt);
                self.pending_gpu_grad_bytes += len * elem_bytes;
                self.gpu_grads.insert(name.clone(), buf);
                self.gpu_grads_uninit.insert(name);
            }
        }
    }

    /// Collects stage parameters as either pure inner tensors (forward) or leaf autodiff tensors (backward).
    /// When `require_grad == true`, lazily unpacks any `.__packed_*` projection tensors into their
    /// individual member leaf slices (so zero-autodiff `HostAdamW` avoids 176 eager `narrow()` ops!).
    fn stage_params(&self, prefix: &str, require_grad: bool) -> BTreeMap<String, Tensor<1>> {
        let mut out = BTreeMap::new();
        for (k, t) in self
            .gpu_params
            .range(prefix.to_owned()..)
            .take_while(|(k, _)| k.starts_with(prefix))
        {
            if require_grad && k.contains(".__packed_") {
                if let Some(members) = self.packed_grad_members(k) {
                    for (m_name, off, len) in members {
                        out.entry(m_name).or_insert_with(|| {
                            t.clone().narrow(0, off, len).autodiff().require_grad()
                        });
                    }
                }
                continue;
            }
            let p = if require_grad {
                t.clone().autodiff().require_grad()
            } else {
                t.clone()
            };
            out.insert(k.clone(), p);
        }
        out
    }

    /// Resolves a packed gradient key (`{prefix}.__packed_{gate_up|qkv|qkvg|ab}`) into its
    /// ordered member parameter names and `(offset, len)` element ranges.
    fn packed_grad_members(&self, key: &str) -> Option<Vec<(String, usize, usize)>> {
        let (prefix, suffix) = key.split_once(".__packed_")?;
        let member_names: Vec<String> = match suffix {
            "gate_up" => vec![
                format!("{prefix}.gate_proj.weight"),
                format!("{prefix}.up_proj.weight"),
            ],
            "qkv" => vec![
                format!("{prefix}.q_proj.weight"),
                format!("{prefix}.k_proj.weight"),
                format!("{prefix}.v_proj.weight"),
            ],
            "qkvg" => vec![
                format!("{prefix}.deltanet.q_proj.weight"),
                format!("{prefix}.deltanet.k_proj.weight"),
                format!("{prefix}.deltanet.v_proj.weight"),
                format!("{prefix}.deltanet.g_proj.weight"),
            ],
            "ab" => vec![
                format!("{prefix}.deltanet.alpha_proj.weight"),
                format!("{prefix}.deltanet.beta_proj.weight"),
            ],
            _ => return None,
        };
        let mut out = Vec::with_capacity(member_names.len());
        let mut off = 0usize;
        for name in member_names {
            let len = self
                .gpu_params
                .get(&name)
                .map(|t| t.dims()[0])
                .or_else(|| self.host_optim.slots.get(&name).map(|s| s.master.len()))?;
            out.push((name, off, len));
            off += len;
        }
        Some(out)
    }

    /// Expands any packed entries in `self.gpu_grads` into zero-copy `.narrow()` views for
    /// `GpuAdamW` (called ONCE per optimizer step, zero GPU copies!).
    fn unpack_packed_gpu_grads(&mut self) {
        self.purge_uninit_gpu_grads();
        let packed_keys: Vec<String> = self
            .gpu_grads
            .keys()
            .filter(|k| k.contains(".__packed_"))
            .cloned()
            .collect();
        for pkey in packed_keys {
            let Some(members) = self.packed_grad_members(&pkey) else {
                continue;
            };
            let Some(packed) = self.gpu_grads.remove(&pkey) else {
                continue;
            };
            let total_len = packed.dims()[0];
            let dt = packed.dtype();
            let expected: usize = members.iter().map(|(_, _, len)| *len).sum();
            debug_assert_eq!(total_len, expected, "packed grad length mismatch on {pkey}");
            self.pending_gpu_grad_bytes = self
                .pending_gpu_grad_bytes
                .saturating_sub(total_len * dt.size());
            for (name, off, len) in members {
                let view = packed.clone().narrow(0, off, len);
                if let Some(prev) = self.gpu_grads.remove(&name) {
                    let prev_dt = prev.dtype();
                    let merged = if prev_dt == DType::F32 && view.dtype() != DType::F32 {
                        fused_grad_accum_f32(prev, view)
                    } else {
                        prev.add(cast_to(view, prev_dt))
                    };
                    self.gpu_grads.insert(name, merged);
                } else {
                    self.pending_gpu_grad_bytes += len * view.dtype().size();
                    self.gpu_grads.insert(name, view);
                }
            }
        }
    }

    /// 2D Linear backward with direct native BLAS FP32/grad_dtype in-place accumulation onto
    /// `self.gpu_grads[grad_key]` (`cType = R_32F`, `beta = 0.0/1.0`) -> eliminates temporary
    /// BF16/F16 `dw` allocations AND separate `add_gpu_grad*` accumulation kernels!
    /// Falls back cleanly to `linear_2d_bwd` + `add_gpu_grad` on Vulkan/Metal/CPU or when disabled.
    fn linear_2d_bwd_accum(
        &mut self,
        grad_key: &str,
        dy: Tensor<2>,
        x: Tensor<2>,
        w_1d: Tensor<1>,
        dt: DType,
    ) -> Tensor<2> {
        let [_, in_d] = x.dims();
        if self.spec.is_param_frozen(grad_key) {
            return linear_2d_bwd_dx_only(dy, w_1d, in_d, dt);
        }
        let [_n, out_d] = dy.dims();
        let dy_c = cast_to(dy, dt);
        let x_c = cast_to(x, dt);
        let w_c = cast_to(w_1d.clone(), dt).reshape([out_d, in_d]);
        let target_dt = self.grad_dtype;
        let prev = self.gpu_grads.remove(grad_key);
        let prev_is_uninit = self.gpu_grads_uninit.remove(grad_key);
        let had_prev = prev.is_some();
        match fast_linear_bwd_2d_accum(
            dy_c.clone(),
            x_c.clone(),
            w_c,
            prev,
            prev_is_uninit,
            target_dt,
            1.0,
        ) {
            Ok((dx_c, dw_accum)) => {
                if !had_prev {
                    self.pending_gpu_grad_bytes +=
                        dw_accum.dims()[0] * dw_accum.dtype().size();
                }
                self.gpu_grads.insert(grad_key.to_owned(), dw_accum);
                dx_c
            }
            Err(orig_prev) => {
                if let Some(p) = orig_prev {
                    if prev_is_uninit {
                        // Drop uninit prealloc slab so CubeCL's pool reuses it for `dw_1d` cleanly!
                        let bytes = p.dims()[0] * p.dtype().size();
                        self.pending_gpu_grad_bytes =
                            self.pending_gpu_grad_bytes.saturating_sub(bytes);
                    } else {
                        self.gpu_grads.insert(grad_key.to_owned(), p);
                    }
                }
                let (dx_c, dw_1d) = linear_2d_bwd(dy_c, x_c, w_1d, dt);
                self.add_gpu_grad(grad_key, dw_1d);
                dx_c
            }
        }
    }

    /// Paired 2D Linear backward sharing `x` with direct native BLAS in-place accumulation onto
    /// `self.gpu_grads[grad_key0]` & `self.gpu_grads[grad_key1]`.
    #[allow(clippy::too_many_arguments)]
    fn linear_2d_bwd_pair_accum(
        &mut self,
        grad_key0: &str,
        grad_key1: &str,
        dy0: Tensor<2>,
        dy1: Tensor<2>,
        x: Tensor<2>,
        w0_1d: Tensor<1>,
        w1_1d: Tensor<1>,
        dt: DType,
    ) -> Tensor<2> {
        let [_, in_d] = x.dims();
        if self.spec.is_param_frozen(grad_key0) && self.spec.is_param_frozen(grad_key1) {
            let dx0 = linear_2d_bwd_dx_only(dy0, w0_1d, in_d, dt);
            let dx1 = linear_2d_bwd_dx_only(dy1, w1_1d, in_d, dt);
            return dx0.add(dx1);
        }
        let [_n, out_d0] = dy0.dims();
        let [_, out_d1] = dy1.dims();
        let dy0_c = cast_to(dy0, dt);
        let dy1_c = cast_to(dy1, dt);
        let x_c = cast_to(x, dt);
        let w0_c = cast_to(w0_1d.clone(), dt).reshape([out_d0, in_d]);
        let w1_c = cast_to(w1_1d.clone(), dt).reshape([out_d1, in_d]);
        let target_dt = self.grad_dtype;
        let prev0 = self.gpu_grads.remove(grad_key0);
        let prev1 = self.gpu_grads.remove(grad_key1);
        let prev0_uninit = self.gpu_grads_uninit.remove(grad_key0);
        let prev1_uninit = self.gpu_grads_uninit.remove(grad_key1);
        let had0 = prev0.is_some();
        let had1 = prev1.is_some();
        match fast_linear_bwd_pair_shared_x_accum(
            dy0_c.clone(),
            dy1_c.clone(),
            x_c.clone(),
            w0_c,
            w1_c,
            prev0,
            prev1,
            prev0_uninit,
            prev1_uninit,
            target_dt,
        ) {
            Ok((dx_c, dw0_accum, dw1_accum)) => {
                if !had0 {
                    self.pending_gpu_grad_bytes +=
                        dw0_accum.dims()[0] * dw0_accum.dtype().size();
                }
                if !had1 {
                    self.pending_gpu_grad_bytes +=
                        dw1_accum.dims()[0] * dw1_accum.dtype().size();
                }
                self.gpu_grads.insert(grad_key0.to_owned(), dw0_accum);
                self.gpu_grads.insert(grad_key1.to_owned(), dw1_accum);
                dx_c
            }
            Err((orig0, orig1)) => {
                if let Some(p0) = orig0 {
                    if prev0_uninit {
                        let bytes = p0.dims()[0] * p0.dtype().size();
                        self.pending_gpu_grad_bytes =
                            self.pending_gpu_grad_bytes.saturating_sub(bytes);
                    } else {
                        self.gpu_grads.insert(grad_key0.to_owned(), p0);
                    }
                }
                if let Some(p1) = orig1 {
                    if prev1_uninit {
                        let bytes = p1.dims()[0] * p1.dtype().size();
                        self.pending_gpu_grad_bytes =
                            self.pending_gpu_grad_bytes.saturating_sub(bytes);
                    } else {
                        self.gpu_grads.insert(grad_key1.to_owned(), p1);
                    }
                }
                let (dx_c, dw0, dw1) =
                    linear_2d_bwd_pair_shared_x(dy0_c, dy1_c, x_c, w0_1d, w1_1d, dt);
                self.add_gpu_grad(grad_key0, dw0);
                self.add_gpu_grad(grad_key1, dw1);
                dx_c
            }
        }
    }

    /// Accumulates GPU-resident inner gradient tensor into `self.gpu_grads` without CPU sync.
    fn add_gpu_grad(&mut self, name: &str, grad_inner: Tensor<1>) {
        if self.spec.is_param_frozen(name) || name.ends_with(".moe.router.load_bias") {
            return;
        }
        let is_1d = !name.contains(".__packed_")
            && self.is_1d_control.get(name).copied().unwrap_or(true);
        let target_dtype = if is_1d { DType::F32 } else { self.grad_dtype };
        let was_uninit = self.gpu_grads_uninit.remove(name);
        if was_uninit {
            if let Some(old) = self.gpu_grads.remove(name) {
                let bytes = old.dims()[0] * old.dtype().size();
                self.pending_gpu_grad_bytes = self.pending_gpu_grad_bytes.saturating_sub(bytes);
            }
        }
        if let Some(prev) = self.gpu_grads.remove(name) {
            let merged = if target_dtype == DType::F32 && grad_inner.dtype() != DType::F32 {
                fused_grad_accum_f32(prev, grad_inner)
            } else {
                let g = cast_to(grad_inner, target_dtype);
                prev.add(g)
            };
            self.gpu_grads.insert(name.to_owned(), merged);
        } else {
            let g = cast_to(grad_inner, target_dtype);
            self.pending_gpu_grad_bytes += g.dims()[0] * g.dtype().size();
            self.gpu_grads.insert(name.to_owned(), g);
        }
    }

    fn collect_stage_grads(&mut self, params: BTreeMap<String, Tensor<1>>, grads: &mut Gradients) {
        self.collect_stage_grads_ref(&params, grads);
    }

    fn collect_stage_grads_ref(
        &mut self,
        params: &BTreeMap<String, Tensor<1>>,
        grads: &mut Gradients,
    ) {
        for (name, leaf) in params {
            if let Some(g) = leaf.grad_remove(grads) {
                self.add_gpu_grad(name, g);
            }
        }
    }

    fn add_norm_and_film_grad(
        &mut self,
        prefix: &str,
        norm_name: &str,
        film_name: &str,
        loop_idx: Option<usize>,
        d_eff_gain: Tensor<1>,
    ) {
        let norm_key = format!("{prefix}.{norm_name}");
        if self.spec.is_param_frozen(&norm_key) {
            return;
        }
        if let (Some(lp), true) = (loop_idx, self.spec.use_loop_film) {
            let d = self.spec.hidden_size;
            let film_key = format!("{prefix}.{film_name}");
            let norm_w = self.gpu_params[&norm_key].clone();
            let film_w = self.gpu_params[&film_key].clone();
            for key in [&norm_key, &film_key] {
                if self.gpu_grads_uninit.remove(key) {
                    if let Some(old) = self.gpu_grads.remove(key) {
                        self.pending_gpu_grad_bytes = self
                            .pending_gpu_grad_bytes
                            .saturating_sub(old.dims()[0] * old.dtype().size());
                    }
                }
            }
            let prev_norm = self.gpu_grads.remove(&norm_key);
            let prev_film = self.gpu_grads.remove(&film_key);
            let had_norm = prev_norm.is_some();
            let had_film = prev_film.is_some();
            let (d_norm, d_film) = fused_norm_film_grad_accum(
                d_eff_gain,
                norm_w,
                film_w,
                prev_norm,
                prev_film,
                lp * d,
            );
            if !had_norm {
                self.pending_gpu_grad_bytes += d_norm.dims()[0] * d_norm.dtype().size();
            }
            if !had_film {
                self.pending_gpu_grad_bytes += d_film.dims()[0] * d_film.dtype().size();
            }
            self.gpu_grads.insert(norm_key, d_norm);
            self.gpu_grads.insert(film_key, d_film);
        } else {
            self.add_gpu_grad(&norm_key, d_eff_gain);
        }
    }

    fn film_param_and_offset(
        params: &BTreeMap<String, Tensor<1>>,
        prefix: &str,
        film_name: &str,
        loop_idx: Option<usize>,
        use_loop_film: bool,
        d: usize,
    ) -> (Option<Tensor<1>>, usize) {
        if let (Some(lp), true) = (loop_idx, use_loop_film) {
            (Some(params[&format!("{prefix}.{film_name}")].clone()), lp * d)
        } else {
            (None, 0)
        }
    }

    /// Zero-Autodiff SwiGLU / MoE-FFN-Slot + fused residual-add & norm2 forward
    /// (`x_2d [N, D] f32 + attn_proj_c [N, D] dt -> (out_2d, aux_loss, saved)`).
    #[allow(clippy::too_many_arguments)]
    fn ffn_zero_ad_fwd(
        spec: &ModelSpec,
        prefix: &str,
        section: BlockSection,
        loop_idx: Option<usize>,
        params: &BTreeMap<String, Tensor<1>>,
        x_2d: Tensor<2>,
        attn_proj_c: Tensor<2>,
        eps: f32,
        dt: DType,
        exec_mode: ExecMode,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> (Tensor<2>, f32, Option<FfnSaved>) {
        let save = exec_mode.save_intermediates();
        let d = spec.hidden_size;
        let norm2_w = params[&format!("{prefix}.norm2.weight")].clone();
        let (film2, off2) = Self::film_param_and_offset(
            params,
            prefix,
            "loop_film_mlp",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (h_2d, opt_h_c, z2_c, inv2) =
            fused_add_rmsnorm_film_fwd(x_2d, attn_proj_c, norm2_w, film2, off2, eps, dt, save);
        let has_dense_anchor = spec
            .moe
            .as_ref()
            .is_none_or(|m| m.mode != MoeMode::TopKSparse);

        let (anchor_out_c, anchor_saved) = if has_dense_anchor {
            let w_gate_up = params[&format!("{prefix}.__packed_gate_up")].clone();
            let w_down = params[&format!("{prefix}.down_proj.weight")].clone();
            let gate_up_c = linear_2d_fwd(z2_c.clone(), w_gate_up, dt);
            let act_c = fused_swiglu_fwd_packed(gate_up_c.clone());
            let ff_c = linear_2d_fwd(act_c.clone(), w_down, dt);
            let a_saved = if save {
                Some((SavedTensor::exact(gate_up_c), Some(SavedTensor::exact(act_c))))
            } else {
                None
            };
            (Some(ff_c), a_saved)
        } else {
            (None, None)
        };

        let active_calls = spec.active_moe_calls_per_forward().max(1);
        let (moe_out, aux_loss, moe_saved) = match &spec.moe {
            Some(moe) if moe.applies_to_section(section) => {
                let (m_out, aux, m_saved) = moe_ffn_fwd(
                    z2_c.clone(),
                    prefix,
                    loop_idx,
                    moe,
                    params,
                    dt,
                    exec_mode,
                    active_calls,
                    domain_targets,
                    router_bce_weight,
                );
                (Some(m_out), aux, m_saved)
            }
            _ => (None, 0.0_f32, None),
        };

        let out_2d = match (anchor_out_c, moe_out) {
            (Some(ff_c), None) => fused_residual_add_f32(h_2d, ff_c),
            (Some(ff_c), Some(m)) => fused_residual_add_f32(h_2d, ff_c).add(m),
            (None, Some(m)) => h_2d.add(m),
            (None, None) => unreachable!("FFN slot must have dense anchor or MoE experts"),
        };

        let saved = if save {
            Some(FfnSaved {
                h_c: SavedTensor::exact(opt_h_c.expect("saved h_c")),
                z2_c: SavedTensor::exact(z2_c),
                inv2,
                anchor: anchor_saved,
                moe: moe_saved,
            })
        } else {
            None
        };
        (out_2d, aux_loss, saved)
    }

    /// Zero-Autodiff SwiGLU / MoE-FFN-Slot + fused norm2/residual/cast backward:
    /// returns `(d_h_2d [N, D] f32, d_h_c [N, D] dt)`.
    fn ffn_zero_ad_bwd(
        &mut self,
        prefix: &str,
        loop_idx: Option<usize>,
        d_out_2d: Tensor<2>,
        d_out_c_pre: Option<Tensor<2>>,
        saved: FfnSaved,
    ) -> (Tensor<2>, Tensor<2>) {
        let dt = self.compute_dtype;
        let d = self.spec.hidden_size;

        let mut d_z2_in: Option<Tensor<2>> = None;

        if let Some((gate_up_s, opt_act_s)) = saved.anchor {
            let gate_up_c = gate_up_s.into_tensor();
            let act_c = match opt_act_s {
                Some(a) => a.into_tensor(),
                None => fused_swiglu_fwd_packed(gate_up_c.clone()),
            };
            let w_gate_up = self.gpu_params[&format!("{prefix}.__packed_gate_up")].clone();
            let w_down = self.gpu_params[&format!("{prefix}.down_proj.weight")].clone();

            let freeze_ffn = self.spec.is_param_frozen(&format!("{prefix}.down_proj.weight"));
            let d_out_c = d_out_c_pre.unwrap_or_else(|| cast_to(d_out_2d.clone(), dt));
            let z2_c = saved.z2_c.into_tensor();
            let d_z2_c = if freeze_ffn {
                // True dX-only frozen FFN backward (skips both `dw` GEMMs -> 2x faster!)
                let d_act_c = linear_2d_bwd_dx_only(d_out_c, w_down, act_c.dims()[1], dt);
                let d_gate_up_c = fused_swiglu_bwd_packed(gate_up_c, d_act_c);
                linear_2d_bwd_dx_only(d_gate_up_c, w_gate_up, z2_c.dims()[1], dt)
            } else {
                let d_act_c = self.linear_2d_bwd_accum(
                    &format!("{prefix}.down_proj.weight"),
                    d_out_c,
                    act_c,
                    w_down,
                    dt,
                );
                let d_gate_up_c = fused_swiglu_bwd_packed(gate_up_c, d_act_c);
                self.linear_2d_bwd_accum(
                    &format!("{prefix}.__packed_gate_up"),
                    d_gate_up_c,
                    z2_c,
                    w_gate_up,
                    dt,
                )
            };
            d_z2_in = Some(d_z2_c);
        }

        if let Some(moe_saved) = saved.moe {
            let moe = self.spec.moe.as_ref().expect("moe spec").clone();
            let (dz2_moe, moe_grads) = moe_ffn_bwd(
                d_out_2d.clone(),
                prefix,
                &moe,
                &self.gpu_params,
                moe_saved,
                dt,
                self.grad_scaler.scale(),
            );
            for (name, g) in moe_grads {
                self.add_gpu_grad(&name, g);
            }
            d_z2_in = Some(match d_z2_in {
                Some(prev) => cast_to(prev, DType::F32).add(dz2_moe),
                None => dz2_moe,
            });
        }

        let norm2_w = self.gpu_params[&format!("{prefix}.norm2.weight")].clone();
        let (film2, off2) = Self::film_param_and_offset(
            &self.gpu_params,
            prefix,
            "loop_film_mlp",
            loop_idx,
            self.spec.use_loop_film,
            d,
        );
        let (d_h_2d, d_h_c, d_eff_gain2) = fused_rmsnorm_bwd_film_add(
            d_z2_in.expect("d_z2"),
            saved.h_c.into_tensor(),
            saved.inv2,
            norm2_w,
            film2,
            off2,
            d_out_2d,
            Some(dt),
        );
        self.add_norm_and_film_grad(prefix, "norm2.weight", "loop_film_mlp", loop_idx, d_eff_gain2);

        (d_h_2d, d_h_c.expect("d_h_c"))
    }

    /// Zero-Autodiff GQA Block Forward (Kernel #3 + Kernel #4, ZERO Burn autodiff!).
    #[allow(clippy::too_many_arguments)]
    fn block_gqa_zero_ad_fwd(
        spec: &ModelSpec,
        prefix: &str,
        section: BlockSection,
        loop_idx: Option<usize>,
        is_first_gqa: bool,
        accept_v_res: bool,
        params: &BTreeMap<String, Tensor<1>>,
        x: Tensor<3>,
        first_v0: Option<Tensor<3>>,
        cache: &StepCache,
        dt: DType,
        exec_mode: ExecMode,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> (Tensor<3>, Option<Tensor<3>>, f32, Option<Box<GqaBlockSaved>>) {
        let save = exec_mode.save_intermediates();
        let [b, t, d] = x.dims();
        let n = b * t;
        let nh = spec.num_attention_heads;
        let nk = spec.num_key_value_heads;
        let hd = spec.head_dim;
        let eps = spec.rms_norm_eps;
        let p = |suffix: &str| params[&format!("{prefix}.{suffix}")].clone();

        let x_2d = cast_to(x.reshape([n, d]), DType::F32);
        let (film1, off1) = Self::film_param_and_offset(
            params,
            prefix,
            "loop_film_attn",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (z1_c, inv1) =
            fused_rmsnorm_film_fwd(x_2d.clone(), p("norm1.weight"), film1, off1, eps, dt);

        let to_heads = |y_2d: Tensor<2>, heads: usize| -> Tensor<3> {
            y_2d.reshape([b, t, heads, hd])
                .swap_dims(1, 2)
                .reshape([b * heads, t, hd])
        };

        let q_dim = nh * hd;
        let kv_dim = nk * hd;
        let qkv_c = linear_2d_fwd(z1_c.clone(), p("__packed_qkv"), dt);
        let cos_2d = cache.rope_cos_2d.clone().narrow(0, 0, t);
        let sin_2d = cache.rope_sin_2d.clone().narrow(0, 0, t);

        let (q_rope, q_inv, k_rope, k_inv, saved_qkv) = if spec.qk_norm {
            let (qr, qi) = fused_gqa_qk_norm_rope_fwd(
                qkv_c.clone(),
                p("q_norm.weight"),
                cos_2d.clone(),
                sin_2d.clone(),
                b,
                t,
                nh,
                hd,
                0,
                eps,
            );
            let (kr, ki) = fused_gqa_qk_norm_rope_fwd(
                qkv_c.clone(),
                p("k_norm.weight"),
                cos_2d,
                sin_2d,
                b,
                t,
                nk,
                hd,
                q_dim,
                eps,
            );
            (
                qr,
                Some(qi),
                kr,
                Some(ki),
                if save { Some(qkv_c.clone()) } else { None },
            )
        } else {
            let q_raw = cast_to(to_heads(qkv_c.clone().narrow(1, 0, q_dim), nh), DType::F32);
            let k_raw = cast_to(to_heads(qkv_c.clone().narrow(1, q_dim, kv_dim), nk), DType::F32);
            let qr = fused_interleaved_rope(q_raw, cos_2d.clone(), sin_2d.clone(), false);
            let kr = fused_interleaved_rope(k_raw, cos_2d, sin_2d, false);
            (qr, None, kr, None, None)
        };
        let v_raw_c = fused_packed_col_to_heads(qkv_c, b, t, nk, hd, q_dim + kv_dim);

        let mut emitted_v0 = None;
        let mut saved_v_raw = None;
        let v_in = if is_first_gqa {
            emitted_v0 = Some(v_raw_c.clone());
            v_raw_c
        } else if accept_v_res {
            if let Some(v0) = first_v0 {
                if save {
                    saved_v_raw = Some(v_raw_c.clone());
                }
                fused_v_res_mix_fwd(v_raw_c, v0, p("v_res_alpha"))
            } else {
                v_raw_c
            }
        } else {
            v_raw_c
        };

        let window_size = spec.core_gqa_window(section, loop_idx);
        let (a_out_c, attn_saved) = fused_flash_attn_fwd_dt_windowed(
            q_rope,
            k_rope,
            v_in,
            nh,
            nk,
            cache.attn_tile,
            dt,
            save,
            window_size,
        );
        let a_flat_c = fused_heads_to_packed_col(a_out_c, b, t, nh, hd);
        let (o_in_c, saved_g_sig) = if spec.gqa_output_gate {
            // Fused v1.8 identity-init per-head output gate: BF16 WMMA -> FP32 logits (0 z1 cast!) + 1-launch gate
            let w_og_c = cast_to(p("o_gate_proj.weight"), dt).reshape([nh, d]).transpose();
            let g_pre = fast_matmul_2d_mixed_f32_out(z1_c.clone(), w_og_c); // [N, nh] f32
            let (o_gated, g_sig) = fused_gqa_o_gate_fwd(a_flat_c.clone(), g_pre, nh, hd);
            (o_gated, if save { Some(g_sig) } else { None })
        } else {
            (a_flat_c.clone(), None)
        };
        let attn_proj_c = linear_2d_fwd(o_in_c, p("o_proj.weight"), dt);
        let (out_2d, aux_loss, ffn_saved) = Self::ffn_zero_ad_fwd(
            spec,
            prefix,
            section,
            loop_idx,
            params,
            x_2d,
            attn_proj_c,
            eps,
            dt,
            exec_mode,
            domain_targets,
            router_bce_weight,
        );

        let block_saved = if save {
            Some(Box::new(GqaBlockSaved {
                z1_c: SavedTensor::exact(z1_c),
                inv1,
                qkv_c: saved_qkv.map(SavedTensor::exact),
                q_inv,
                k_inv,
                v_raw_c: saved_v_raw.map(SavedTensor::exact),
                a_flat_c: SavedTensor::exact(a_flat_c),
                g_sig: saved_g_sig,
                attn: attn_saved.expect("attn saved"),
                ffn: ffn_saved.expect("ffn saved"),
            }))
        } else {
            None
        };

        (out_2d.reshape([b, t, d]), emitted_v0, aux_loss, block_saved)
    }

    /// 100% Zero-Autodiff GQA Block Backward (ZERO `.autodiff()`, ZERO `.backward()`!).
    #[allow(clippy::too_many_arguments)]
    fn backward_gqa_block_zero_ad(
        &mut self,
        prefix: &str,
        section: BlockSection,
        loop_idx: Option<usize>,
        is_first_gqa: bool,
        accept_v_res: bool,
        x_f32: Tensor<3>,
        dx: Tensor<3>,
        dx_c_pre: Option<Tensor<2>>,
        emit_dx_c: bool,
        first_v0_inner: Option<Tensor<3>>,
        d_v0_acc: &mut Option<Tensor<3>>,
        cached: Option<Box<GqaBlockSaved>>,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> (Tensor<3>, Option<Tensor<2>>) {
        let [b, t, d] = x_f32.dims();
        let n = b * t;
        let nh = self.spec.num_attention_heads;
        let nk = self.spec.num_key_value_heads;
        let hd = self.spec.head_dim;
        let dt = self.compute_dtype;

        let saved = match cached {
            Some(s) => *s,
            None => {
                let cache = self.step_cache.as_ref().unwrap();
                let (_, _, _, s) = Self::block_gqa_zero_ad_fwd(
                    &self.spec,
                    prefix,
                    section,
                    loop_idx,
                    is_first_gqa,
                    accept_v_res,
                    &self.gpu_params,
                    x_f32.clone(),
                    first_v0_inner.clone(),
                    cache,
                    dt,
                    ExecMode::TrainCached,
                    domain_targets,
                    router_bce_weight,
                );
                *s.expect("recomputed gqa saved")
            }
        };

        let mp = std::env::var("CG_MICRO_PROFILE").is_ok() && prefix == "entry_blocks.0";
        let sync2 = |t: &Tensor<2>| {
            let _ = download_f32(t.clone().narrow(0, 0, 1).narrow(1, 0, 1));
        };
        let sync3 = |t: &Tensor<3>| {
            let _ = download_f32(t.clone().narrow(0, 0, 1).narrow(1, 0, 1).narrow(2, 0, 1));
        };
        let t0 = Instant::now();

        // 1. SwiGLU / MoE FFN + fused norm2/residual/cast backward
        let (d_h_2d, d_h_c) =
            self.ffn_zero_ad_bwd(prefix, loop_idx, dx.reshape([n, d]), dx_c_pre, saved.ffn);
        let t_ffn = if mp { sync2(&d_h_2d); t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t1 = Instant::now();

        // 2. o_proj (+ optional v1.8 per-head GQA Output Gate) 2D backward
        let w_o = self.gpu_params[&format!("{prefix}.o_proj.weight")].clone();
        let a_flat_pre = saved.a_flat_c.into_tensor();
        let z1_saved_c = saved.z1_c.into_tensor();
        let (d_a_flat_c, d_z1_gate_f32) = if let Some(g_sig) = saved.g_sig {
            let o_in_c = fused_gqa_o_gate_apply(a_flat_pre.clone(), g_sig.clone(), nh, hd);
            let d_o_in_c = self.linear_2d_bwd_accum(
                &format!("{prefix}.o_proj.weight"),
                d_h_c,
                o_in_c,
                w_o,
                dt,
            );
            let (d_a_pre_c, d_g_pre) =
                fused_gqa_o_gate_bwd(d_o_in_c, a_flat_pre, g_sig, nh, hd);
            let w_og = self.gpu_params[&format!("{prefix}.o_gate_proj.weight")].clone();
            let dz1_g = self.linear_2d_bwd_accum(
                &format!("{prefix}.o_gate_proj.weight"),
                cast_to(d_g_pre, dt),
                z1_saved_c.clone(),
                cast_to(w_og, dt),
                dt,
            );
            (d_a_pre_c, Some(cast_to(dz1_g, DType::F32)))
        } else {
            let d_a_c = self.linear_2d_bwd_accum(
                &format!("{prefix}.o_proj.weight"),
                d_h_c,
                a_flat_pre,
                w_o,
                dt,
            );
            (d_a_c, None)
        };
        let d_a = fused_packed_col_to_heads(d_a_flat_c, b, t, nh, hd, 0);
        let t_o = if mp { sync3(&d_a); t1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t2 = Instant::now();

        // 3. Kernel #3 FlashAttention-2 backward (scale-aware for FP16 GradScaler, native dtype!)
        let (d_q_rope, d_k_rope, d_v_in) =
            fused_flash_attn_bwd_dt(d_a, saved.attn, self.grad_scaler.scale());
        let t_attn = if mp { sync3(&d_q_rope); t2.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t3 = Instant::now();

        // 4. Fused Value-Residual backward (replaces 13 unfused Burn ops x 15 GQA layers!)
        let d_v_raw = if is_first_gqa {
            match d_v0_acc.take() {
                Some(dv0) => {
                    let bnk = b * nk;
                    fused_residual_add_f32(
                        dv0.reshape([bnk * t, hd]),
                        d_v_in.reshape([bnk * t, hd]),
                    )
                    .reshape([bnk, t, hd])
                }
                None => d_v_in,
            }
        } else if accept_v_res {
            if let Some(v0) = first_v0_inner {
                let alpha_key = format!("{prefix}.v_res_alpha");
                let alpha = self.gpu_params[&alpha_key].clone();
                let (d_v_raw, dv0_next, d_alpha) = fused_v_res_mix_bwd(
                    d_v_in,
                    saved.v_raw_c.unwrap().into_tensor(),
                    v0,
                    alpha,
                    d_v0_acc.take(),
                );
                self.add_gpu_grad(&alpha_key, d_alpha);
                *d_v0_acc = Some(dv0_next);
                d_v_raw
            } else {
                d_v_in
            }
        } else {
            d_v_in
        };

        // 5-6. Fused Inverse RoPE + QK-Norm backward + Head-to-Token pack -> d_qkv
        let (cos_2d, sin_2d) = {
            let cache = self.step_cache.as_ref().unwrap();
            (
                cache.rope_cos_2d.clone().narrow(0, 0, t),
                cache.rope_sin_2d.clone().narrow(0, 0, t),
            )
        };
        let d_qkv = if self.spec.qk_norm {
            let w_qn = self.gpu_params[&format!("{prefix}.q_norm.weight")].clone();
            let w_kn = self.gpu_params[&format!("{prefix}.k_norm.weight")].clone();
            let (dqkv, dw_qn, dw_kn) = fused_gqa_qkv_bwd_prep(
                saved.qkv_c.unwrap().into_tensor(),
                d_q_rope,
                d_k_rope,
                d_v_raw,
                saved.q_inv.unwrap(),
                saved.k_inv.unwrap(),
                w_qn,
                w_kn,
                cos_2d,
                sin_2d,
                b,
                t,
                nh,
                nk,
                hd,
            );
            self.add_gpu_grad(&format!("{prefix}.q_norm.weight"), dw_qn);
            self.add_gpu_grad(&format!("{prefix}.k_norm.weight"), dw_kn);
            dqkv
        } else {
            let d_q_n = fused_interleaved_rope(d_q_rope, cos_2d.clone(), sin_2d.clone(), true);
            let d_k_n = fused_interleaved_rope(d_k_rope, cos_2d, sin_2d, true);
            let from_heads = |y: Tensor<3>, heads: usize| -> Tensor<2> {
                cast_to(
                    y.reshape([b, heads, t, hd])
                        .swap_dims(1, 2)
                        .reshape([n, heads * hd]),
                    dt,
                )
            };
            Tensor::cat(
                vec![
                    from_heads(d_q_n, nh),
                    from_heads(d_k_n, nk),
                    from_heads(d_v_raw, nk),
                ],
                1,
            )
        };
        let t_rope = 0.0_f64;
        let t_qkn = if mp { sync2(&d_qkv); t3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t5 = Instant::now();

        // 7. Fused Q/K/V 2D linear backward (6 GEMMs -> 2 GEMMs + direct BLAS packed FP32 accum!)
        let w_qkv = self.gpu_params[&format!("{prefix}.__packed_qkv")].clone();
        let d_z1_qkv = self.linear_2d_bwd_accum(
            &format!("{prefix}.__packed_qkv"),
            d_qkv,
            z1_saved_c,
            w_qkv,
            dt,
        );
        let d_z1_in = match d_z1_gate_f32 {
            Some(dz_g) => cast_to(d_z1_qkv, DType::F32).add(dz_g),
            None => d_z1_qkv,
        };

        // 8. Fused norm1 backward + in-place residual merge + optional compute-dtype cast
        let norm1_w = self.gpu_params[&format!("{prefix}.norm1.weight")].clone();
        let (film1, off1) = Self::film_param_and_offset(
            &self.gpu_params,
            prefix,
            "loop_film_attn",
            loop_idx,
            self.spec.use_loop_film,
            d,
        );
        let (out_2d, out_c, d_eff_gain1) = fused_rmsnorm_bwd_film_add(
            d_z1_in,
            x_f32.reshape([n, d]),
            saved.inv1,
            norm1_w,
            film1,
            off1,
            d_h_2d,
            emit_dx_c.then_some(dt),
        );
        self.add_norm_and_film_grad(prefix, "norm1.weight", "loop_film_attn", loop_idx, d_eff_gain1);

        let out = out_2d.reshape([b, t, d]);
        if mp {
            sync3(&out);
            let t_qkv_norm1 = t5.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[micro:gqa_bwd] ffn={t_ffn:.2} o_proj={t_o:.2} attn={t_attn:.2} rope={t_rope:.2} qkn={t_qkn:.2} qkv+n1={t_qkv_norm1:.2} total={:.2}ms",
                t_ffn + t_o + t_attn + t_rope + t_qkn + t_qkv_norm1
            );
        }
        (out, out_c)
    }

    /// Zero-Autodiff Gated DeltaNet Block Forward (Kernel #2 + Kernel #4, ZERO Burn autodiff!).
    #[allow(clippy::too_many_arguments)]
    fn block_deltanet_zero_ad_fwd(
        spec: &ModelSpec,
        prefix: &str,
        section: BlockSection,
        loop_idx: Option<usize>,
        params: &BTreeMap<String, Tensor<1>>,
        x: Tensor<3>,
        dt: DType,
        exec_mode: ExecMode,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> (Tensor<3>, f32, Option<Box<DeltaNetBlockSaved>>) {
        let save = exec_mode.save_intermediates();
        let [b, t, d] = x.dims();
        let n = b * t;
        let nh = spec.num_attention_heads;
        let hd = spec.head_dim;
        let eps = spec.rms_norm_eps;
        let cs = spec.deltanet_chunk_size;
        let p = |suffix: &str| params[&format!("{prefix}.{suffix}")].clone();

        let x_2d = cast_to(x.reshape([n, d]), DType::F32);
        let (film1, off1) = Self::film_param_and_offset(
            params,
            prefix,
            "loop_film_attn",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (z1_c, inv1) =
            fused_rmsnorm_film_fwd(x_2d.clone(), p("norm1.weight"), film1, off1, eps, dt);

        // Paired `qkvg + ab` linear forward sharing `z1_c` in ONE CustomOpIr & ONE BLAS lock
        // while keeping both 6144 and 32 Tensor-Core aligned!
        let (qkvg_c, ab_raw) = linear_2d_fwd_pair_shared_x(
            z1_c.clone(),
            p("__packed_qkvg"),
            p("__packed_ab"),
            dt,
        );
        let wy_dt = deltanet_wy_dtype(dt);
        let (q, q_inv, k, k_inv, v_c, g_out_c) =
            fused_dn_pre_fwd(qkvg_c.clone(), b, t, nh, hd, wy_dt);

        let (sig_a, log_a, beta) = fused_dn_ab_gates_fwd(
            ab_raw,
            p("deltanet.alpha_proj.bias"),
            p("deltanet.beta_proj.bias"),
            b,
            t,
            nh,
        );

        let (y, dn_saved) = fused_chunkwise_wy_fwd(q, k, v_c, log_a, beta.clone(), cs, dt, save);

        let (normed_2d_c, o_inv) = fused_dn_out_fwd(
            y.clone(),
            g_out_c.clone(),
            p("deltanet.o_norm.weight"),
            b,
            t,
            nh,
            hd,
            eps,
            dt,
        );
        let attn_proj_c = linear_2d_fwd(normed_2d_c.clone(), p("deltanet.proj.weight"), dt);
        let (out_2d, aux_loss, ffn_saved) = Self::ffn_zero_ad_fwd(
            spec,
            prefix,
            section,
            loop_idx,
            params,
            x_2d,
            attn_proj_c,
            eps,
            dt,
            exec_mode,
            domain_targets,
            router_bce_weight,
        );

        let block_saved = if save {
            Some(Box::new(DeltaNetBlockSaved {
                z1_c: SavedTensor::exact(z1_c),
                inv1,
                qkvg_c: SavedTensor::exact(qkvg_c),
                q_inv,
                k_inv,
                g_out_c: SavedTensor::exact(g_out_c),
                sig_a,
                beta,
                y_c: SavedTensor::exact(y),
                o_inv,
                normed_2d_c: SavedTensor::exact(normed_2d_c),
                dn: dn_saved.expect("dn saved"),
                ffn: ffn_saved.expect("ffn saved"),
            }))
        } else {
            None
        };

        (out_2d.reshape([b, t, d]), aux_loss, block_saved)
    }

    /// 100% Zero-Autodiff Gated DeltaNet Block Backward (ZERO `.autodiff()`, ZERO `.backward()`!).
    #[allow(clippy::too_many_arguments)]
    fn backward_deltanet_block_zero_ad(
        &mut self,
        prefix: &str,
        section: BlockSection,
        loop_idx: Option<usize>,
        x_f32: Tensor<3>,
        dx: Tensor<3>,
        dx_c_pre: Option<Tensor<2>>,
        emit_dx_c: bool,
        cached: Option<Box<DeltaNetBlockSaved>>,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> (Tensor<3>, Option<Tensor<2>>) {
        let [b, t, d] = x_f32.dims();
        let n = b * t;
        let nh = self.spec.num_attention_heads;
        let hd = self.spec.head_dim;
        let dt = self.compute_dtype;

        let saved = match cached {
            Some(s) => *s,
            None => {
                let (_, _, s) = Self::block_deltanet_zero_ad_fwd(
                    &self.spec,
                    prefix,
                    section,
                    loop_idx,
                    &self.gpu_params,
                    x_f32.clone(),
                    dt,
                    ExecMode::TrainCached,
                    domain_targets,
                    router_bce_weight,
                );
                *s.expect("recomputed dn saved")
            }
        };

        let mp = std::env::var("CG_MICRO_PROFILE").is_ok()
            && prefix == "core_blocks.0"
            && loop_idx == Some(0);
        let sync2 = |t: &Tensor<2>| {
            let _ = download_f32(t.clone().narrow(0, 0, 1).narrow(1, 0, 1));
        };
        let sync3 = |t: &Tensor<3>| {
            let _ = download_f32(t.clone().narrow(0, 0, 1).narrow(1, 0, 1).narrow(2, 0, 1));
        };
        let t0 = Instant::now();

        // 1. SwiGLU FFN + fused norm2/residual/cast backward
        let (d_h_2d, d_h_c) =
            self.ffn_zero_ad_bwd(prefix, loop_idx, dx.reshape([n, d]), dx_c_pre, saved.ffn);
        let t_ffn = if mp { sync2(&d_h_2d); t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t1 = Instant::now();

        // 2-3. deltanet.proj 2D backward (direct BLAS grad accum!) + single-launch fused o_norm * g_out bwd
        let w_proj = self.gpu_params[&format!("{prefix}.deltanet.proj.weight")].clone();
        let d_normed_2d_c = self.linear_2d_bwd_accum(
            &format!("{prefix}.deltanet.proj.weight"),
            d_h_c,
            saved.normed_2d_c.into_tensor(),
            w_proj,
            dt,
        );

        let w_o_norm = self.gpu_params[&format!("{prefix}.deltanet.o_norm.weight")].clone();
        let dn_scale = deltanet_bwd_scale(saved.dn.compute_dtype, self.grad_scaler.scale());
        let (d_y_scaled_e, d_g_out, dw_o_norm) = fused_dn_out_bwd(
            d_normed_2d_c,
            saved.y_c.into_tensor(),
            saved.g_out_c.into_tensor(),
            saved.o_inv,
            w_o_norm,
            b,
            t,
            nh,
            hd,
            dn_scale,
        );
        self.add_gpu_grad(&format!("{prefix}.deltanet.o_norm.weight"), dw_o_norm);
        let t_proj_onorm = if mp { sync3(&d_y_scaled_e); t1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t2 = Instant::now();

        // 4. Kernel #2 Fused Chunkwise WY Backward (pre-scaled & native dtype from fused_dn_out_bwd!)
        let (d_q, d_k, d_v, d_log_a, d_beta) =
            fused_chunkwise_wy_bwd_prescaled(d_y_scaled_e, saved.dn, dn_scale);
        let t_wy = if mp { sync3(&d_q); t2.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t3 = Instant::now();

        // 5-6. Single-launch fused L2-norm bwd (Q/K) + SiLU bwd (G) + 4x transpose -> d_qkvg!
        let d_qkvg = fused_dn_pre_bwd(
            saved.qkvg_c.into_tensor(),
            saved.q_inv,
            saved.k_inv,
            d_q,
            d_k,
            d_v,
            d_g_out,
            b,
            t,
            nh,
            hd,
        );
        let t_pre = if mp { sync2(&d_qkvg); t3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t4 = Instant::now();

        // 7-8. Single-launch fused alpha/beta gate backward + Paired Q/K/V/G + Alpha/Beta 2D linear bwd
        // (4 GEMMs in ONE CustomOpIr using BLAS beta=1.0 -> zero `dz1_ab` buffer & direct FP32 packed accum!)
        let d_ab_c = fused_dn_ab_gates_bwd(d_log_a, d_beta, saved.sig_a, saved.beta, b, t, nh, dt);
        let w_qkvg = self.gpu_params[&format!("{prefix}.__packed_qkvg")].clone();
        let w_ab = self.gpu_params[&format!("{prefix}.__packed_ab")].clone();
        let d_z1_c = self.linear_2d_bwd_pair_accum(
            &format!("{prefix}.__packed_qkvg"),
            &format!("{prefix}.__packed_ab"),
            d_qkvg,
            d_ab_c.clone(),
            saved.z1_c.into_tensor(),
            w_qkvg,
            w_ab,
            dt,
        );
        let db_ab = fused_sum_dim0_2d(d_ab_c);
        let db_a = db_ab.clone().narrow(0, 0, nh);
        let db_b = db_ab.narrow(0, nh, nh);
        self.add_gpu_grad(&format!("{prefix}.deltanet.alpha_proj.bias"), db_a);
        self.add_gpu_grad(&format!("{prefix}.deltanet.beta_proj.bias"), db_b);

        // 9. Fused norm1 backward + in-place residual merge + optional compute-dtype cast
        let norm1_w = self.gpu_params[&format!("{prefix}.norm1.weight")].clone();
        let (film1, off1) = Self::film_param_and_offset(
            &self.gpu_params,
            prefix,
            "loop_film_attn",
            loop_idx,
            self.spec.use_loop_film,
            d,
        );
        let (out_2d, out_c, d_eff_gain1) = fused_rmsnorm_bwd_film_add(
            d_z1_c,
            x_f32.reshape([n, d]),
            saved.inv1,
            norm1_w,
            film1,
            off1,
            d_h_2d,
            emit_dx_c.then_some(dt),
        );
        self.add_norm_and_film_grad(prefix, "norm1.weight", "loop_film_attn", loop_idx, d_eff_gain1);

        let out = out_2d.reshape([b, t, d]);
        if mp {
            sync3(&out);
            let t_qkvg_n1 = t4.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[micro:dn_bwd] ffn={t_ffn:.2} proj+onorm={t_proj_onorm:.2} wy={t_wy:.2} pre={t_pre:.2} qkvg+n1={t_qkvg_n1:.2} total={:.2}ms",
                t_ffn + t_proj_onorm + t_wy + t_pre + t_qkvg_n1
            );
        }
        (out, out_c)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stage(
        spec: &ModelSpec,
        stage: &Stage,
        params: &BTreeMap<String, Tensor<1>>,
        x: Tensor<3>,
        first_v0: Option<Tensor<3>>,
        entry_anchor: &Tensor<3>,
        engram_in: Option<&Tensor<3>>,
        cache: &StepCache,
        compute_dtype: DType,
        autodiff: bool,
        exec_mode: ExecMode,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> (Tensor<3>, Option<Tensor<3>>, f32, StageFusedCache) {
        let save_fused = exec_mode.save_intermediates();
        let get = |k: &str| -> Tensor<1> {
            params
                .get(k)
                .unwrap_or_else(|| panic!("missing parameter '{k}' in stage"))
                .clone()
        };

        match stage {
            Stage::Engram => {
                let mem = engram_in.expect("engram input required for Stage::Engram").clone();
                if !autodiff {
                    let [b, t, eg_dim] = mem.dims();
                    let d = spec.hidden_size;
                    let mem_2d_c = mem.reshape([b * t, eg_dim]);
                    let (normed_2d_c, inv) = fused_rmsnorm_fwd(
                        mem_2d_c.clone(),
                        get("engram.norm.weight"),
                        spec.rms_norm_eps,
                        compute_dtype,
                    );
                    let proj_f32 = cast_to(
                        linear_2d_fwd(normed_2d_c.clone(), get("engram.proj.weight"), compute_dtype),
                        DType::F32,
                    );
                    let gate = cast_to(get("engram.gate"), DType::F32).tanh().reshape([1, 1, 1]);
                    let out = x.add(proj_f32.clone().reshape([b, t, d]).mul(gate));
                    let fc = if save_fused {
                        StageFusedCache::Engram(Box::new(EngramSaved {
                            mem_2d_c,
                            normed_2d_c,
                            inv,
                            proj_f32,
                        }))
                    } else {
                        StageFusedCache::None
                    };
                    (out, None, 0.0, fc)
                } else {
                    let mem_f32 = cast_to(mem, DType::F32);
                    let normed = rms_norm(mem_f32, get("engram.norm.weight"), spec.rms_norm_eps);
                    let proj = proj_mixed(normed, get("engram.proj.weight"), None, compute_dtype);
                    let gate = get("engram.gate").tanh().reshape([1, 1, 1]);
                    (x.add(proj.mul(gate)), None, 0.0, StageFusedCache::None)
                }
            }
            Stage::LoopCond { loop_idx } => {
                let d = spec.hidden_size;
                let lp = *loop_idx;
                if !autodiff {
                    let [b, t, _] = x.dims();
                    let (h, fc) = if lp > 0 {
                        let a = sigmoid(cast_to(
                            get("loop_cond.loop_alpha").narrow(0, lp, 1),
                            DType::F32,
                        ))
                        .reshape([1, 1, 1]);
                        let one_minus_a = a.clone().neg().add_scalar(1.0);
                        let blended = x.mul(a).add(entry_anchor.clone().mul(one_minus_a));
                        let blended_2d = blended.reshape([b * t, d]);
                        let (normed_2d, inv) = fused_rmsnorm_fwd(
                            blended_2d.clone(),
                            get("loop_cond.loop_norm.weight"),
                            spec.rms_norm_eps,
                            DType::F32,
                        );
                        let lc_saved = if save_fused {
                            LoopCondSaved {
                                blended_2d: Some(blended_2d),
                                inv: Some(inv),
                            }
                        } else {
                            LoopCondSaved {
                                blended_2d: None,
                                inv: None,
                            }
                        };
                        (normed_2d.reshape([b, t, d]), StageFusedCache::LoopCond(lc_saved))
                    } else {
                        (
                            x,
                            StageFusedCache::LoopCond(LoopCondSaved {
                                blended_2d: None,
                                inv: None,
                            }),
                        )
                    };
                    let emb = cast_to(
                        get("loop_cond.loop_emb").narrow(0, lp * d, d),
                        DType::F32,
                    )
                    .reshape([1, 1, d]);
                    (h.add(emb), None, 0.0, fc)
                } else {
                    let mut h = x;
                    if lp > 0 {
                        let a = sigmoid(get("loop_cond.loop_alpha").narrow(0, lp, 1))
                            .reshape([1, 1, 1]);
                        let one_minus_a = a.clone().neg().add_scalar(1.0);
                        let blended = h.mul(a).add(entry_anchor.clone().mul(one_minus_a));
                        h = rms_norm(blended, get("loop_cond.loop_norm.weight"), spec.rms_norm_eps);
                    }
                    let emb = get("loop_cond.loop_emb")
                        .narrow(0, lp * d, d)
                        .reshape([1, 1, d]);
                    (h.add(emb), None, 0.0, StageFusedCache::None)
                }
            }
            Stage::FinalNorm => {
                if !autodiff {
                    let [b, t, d] = x.dims();
                    let (y, inv) = fused_rmsnorm_fwd(
                        x.reshape([b * t, d]),
                        get("norm.weight"),
                        spec.rms_norm_eps,
                        DType::F32,
                    );
                    let fc = if save_fused {
                        StageFusedCache::FinalNorm(inv)
                    } else {
                        StageFusedCache::None
                    };
                    (y.reshape([b, t, d]), None, 0.0, fc)
                } else {
                    (
                        rms_norm(x, get("norm.weight"), spec.rms_norm_eps),
                        None,
                        0.0,
                        StageFusedCache::None,
                    )
                }
            }
            Stage::Block {
                prefix,
                section,
                loop_idx,
                is_first_gqa,
                accept_v_res,
                uses_deltanet,
                ..
            } => {
                // Fast path: 100% Zero-Autodiff Fused Block Forward (Kernel #2 + #3 + #4 + MoE)
                if !autodiff {
                    if *uses_deltanet {
                        let (out, aux_loss, saved) = Self::block_deltanet_zero_ad_fwd(
                            spec,
                            prefix,
                            *section,
                            *loop_idx,
                            params,
                            x,
                            compute_dtype,
                            exec_mode,
                            domain_targets,
                            router_bce_weight,
                        );
                        let fc = match saved {
                            Some(s) => StageFusedCache::DeltaNet(s),
                            None => StageFusedCache::None,
                        };
                        return (out, None, aux_loss, fc);
                    } else {
                        let (out, emitted_v0, aux_loss, saved) = Self::block_gqa_zero_ad_fwd(
                            spec,
                            prefix,
                            *section,
                            *loop_idx,
                            *is_first_gqa,
                            *accept_v_res,
                            params,
                            x,
                            first_v0,
                            cache,
                            compute_dtype,
                            exec_mode,
                            domain_targets,
                            router_bce_weight,
                        );
                        let fc = match saved {
                            Some(s) => StageFusedCache::Gqa(s),
                            None => StageFusedCache::None,
                        };
                        return (out, emitted_v0, aux_loss, fc);
                    }
                }
                assert!(
                    spec.moe.as_ref().is_none_or(|m| m.mode == MoeMode::Dense),
                    "MoE blocks execute exclusively on the zero-autodiff fused path"
                );

                let [b, t, d] = x.dims();
                let nh = spec.num_attention_heads;
                let nk = spec.num_key_value_heads;
                let hd = spec.head_dim;

                let p = |suffix: &str| get(&format!("{prefix}.{suffix}"));
                let gain = |norm_name: &str, film_name: &str| -> Tensor<1> {
                    let w = p(norm_name);
                    if let (Some(lp), true) = (*loop_idx, spec.use_loop_film) {
                        let scale = p(film_name).narrow(0, lp * d, d).add_scalar(1.0);
                        w.mul(scale)
                    } else {
                        w
                    }
                };

                let z1 = rms_norm(x.clone(), gain("norm1.weight", "loop_film_attn"), spec.rms_norm_eps);
                let mut emitted_v0 = None;

                let attn_out = if *uses_deltanet {
                    gated_deltanet_forward(
                        z1,
                        p("deltanet.q_proj.weight"),
                        p("deltanet.k_proj.weight"),
                        p("deltanet.v_proj.weight"),
                        p("deltanet.g_proj.weight"),
                        p("deltanet.alpha_proj.weight"),
                        p("deltanet.alpha_proj.bias"),
                        p("deltanet.beta_proj.weight"),
                        p("deltanet.beta_proj.bias"),
                        p("deltanet.o_norm.weight"),
                        p("deltanet.proj.weight"),
                        nh,
                        hd,
                        spec.deltanet_chunk_size,
                        spec.rms_norm_eps,
                        cache,
                        compute_dtype,
                        true,
                    )
                } else {
                    let project_heads = |w: Tensor<1>, heads: usize| -> Tensor<3> {
                        proj_mixed(z1.clone(), w, None, compute_dtype)
                            .reshape([b, t, heads, hd])
                            .swap_dims(1, 2)
                            .reshape([b * heads, t, hd])
                    };

                    let mut q = project_heads(p("q_proj.weight"), nh);
                    let mut k = project_heads(p("k_proj.weight"), nk);
                    if spec.qk_norm {
                        q = rms_norm(q, p("q_norm.weight"), spec.rms_norm_eps);
                        k = rms_norm(k, p("k_norm.weight"), spec.rms_norm_eps);
                    }
                    q = apply_rope_cached(q, cache, true);
                    k = apply_rope_cached(k, cache, true);

                    let mut v = project_heads(p("v_proj.weight"), nk);
                    if *is_first_gqa {
                        emitted_v0 = Some(v.clone());
                    } else if *accept_v_res {
                        if let Some(v0) = first_v0 {
                            let mix = sigmoid(p("v_res_alpha")).reshape([1, 1, 1]);
                            v = v.clone().add(mix.mul(v0.sub(v)));
                        }
                    }

                    let repeat_kv = |x_kv: Tensor<3>| -> Tensor<3> {
                        if nh == nk {
                            x_kv
                        } else {
                            x_kv.reshape([b * nk, 1, t, hd])
                                .repeat_dim(1, nh / nk)
                                .reshape([b * nh, t, hd])
                        }
                    };
                    let window_size = spec.core_gqa_window(*section, *loop_idx);
                    let a = causal_attention_cached_windowed(
                        q,
                        repeat_kv(k),
                        repeat_kv(v),
                        cache,
                        compute_dtype,
                        true,
                        window_size,
                    );

                    let mut a_heads = a
                        .reshape([b, nh, t, hd])
                        .swap_dims(1, 2);
                    if spec.gqa_output_gate {
                        // Exact match to zero-AD fused GQA path (`proj_mixed` computes in `compute_dtype` -> returns FP32!).
                        let gate_logits = proj_mixed(z1, p("o_gate_proj.weight"), None, compute_dtype);
                        let gate = sigmoid(gate_logits).mul_scalar(2.0).reshape([b, t, nh, 1]);
                        a_heads = a_heads.mul(gate);
                    }
                    let a_flat = a_heads.reshape([b, t, nh * hd]);
                    proj_mixed(a_flat, p("o_proj.weight"), None, compute_dtype)
                };

                let h = x.add(attn_out);
                let z2 = rms_norm(h.clone(), gain("norm2.weight", "loop_film_mlp"), spec.rms_norm_eps);
                let ff = swiglu_ffn(
                    z2,
                    p("gate_proj.weight"),
                    p("up_proj.weight"),
                    p("down_proj.weight"),
                    compute_dtype,
                );
                (h.add(ff), emitted_v0, 0.0, StageFusedCache::None)
            }
        }
    }

    fn run_heads_and_backward(
        &mut self,
        hidden_inner: Tensor<3>,
        emb_inner: Tensor<3>,
        targets_flat: &[i64],
        batch: usize,
        seq_len: usize,
    ) -> (Tensor<1>, Tensor<3>, Option<Tensor<3>>) {
        let d = self.spec.hidden_size;
        let v = self.spec.vocab_size;
        let dt = self.compute_dtype;
        let eps = self.spec.rms_norm_eps;
        let chunk_t = (self.budget.ce_chunk_tokens / batch.max(1)).max(16).min(seq_len);
        let wte_2d = cast_to(self.gpu_params[WTE].clone().reshape([v, d]), dt);

        // Prevent FP16 underflow on 1/65536 probabilities inside `d_logits` GEMMs
        // while keeping safe headroom against FP16 GEMM overflow on frequent tokens.
        let kernel_scale = if dt == DType::F16 {
            4.0_f32
        } else {
            1.0_f32
        };

        let mut d_hidden_chunks: Vec<Tensor<3>> = Vec::new();

        // Accumulate scalar sums ON GPU -> returned WITHOUT mid-step GPU sync!
        let mut total_loss_gpu = Tensor::<1>::zeros([1], &self.device);
        let mut main_ce_gpu = Tensor::<1>::zeros([1], &self.device);
        let mut mtp_ce_gpu = Tensor::<1>::zeros([1], &self.device);

        // 1. Main next-token head (offset = 0) via Fused CubeCL CE+ZLoss (ZERO autodiff!)
        let loss_scale = self.grad_scaler.scale();
        let main_denom = (batch * seq_len) as f32;
        let main_post_scale = loss_scale / (main_denom * kernel_scale);
        let wte_frozen = self.spec.is_param_frozen(WTE);
        let direct_wte_f32 = self.grad_dtype == DType::F32 && !wte_frozen;
        // Batch 4 WTE chunks per FP32 accumulation on >=14 GiB GPUs (16 GB cards have ~15.39 GiB budget;
        // cuts 402 MiB FP32 WTE read+write traffic 4x: -9.7 GiB/step! 8-12 GB stays at 1 = zero extra VRAM!).
        let wte_batch_cap = if direct_wte_f32
            && self.budget.vram_limit_bytes >= (13.5 * 1024.0 * 1024.0 * 1024.0) as u64
        {
            4usize
        } else {
            1usize
        };
        let mut wte_pending: Vec<Tensor<1>> = Vec::with_capacity(wte_batch_cap);
        let mut d_wte_acc: Option<Tensor<1>> = None;

        let flush_wte_direct = |pending: &mut Vec<Tensor<1>>,
                                gpu_grads: &mut BTreeMap<String, Tensor<1>>,
                                pending_bytes: &mut usize,
                                scale: f32| {
            while pending.len() >= 4 {
                let g3 = pending.pop().unwrap();
                let g2 = pending.pop().unwrap();
                let g1 = pending.pop().unwrap();
                let g0 = pending.pop().unwrap();
                if let Some(prev) = gpu_grads.remove(WTE) {
                    let merged = fused_grad_accum_f32_scaled4(prev, g0, g1, g2, g3, scale);
                    gpu_grads.insert(WTE.to_owned(), merged);
                } else {
                    let scaled = fused_scale_sum4_cast_f32(g0, g1, g2, g3, scale);
                    *pending_bytes += scaled.dims()[0] * scaled.dtype().size();
                    gpu_grads.insert(WTE.to_owned(), scaled);
                }
            }
            for dw_1d in pending.drain(..) {
                if let Some(prev) = gpu_grads.remove(WTE) {
                    let merged = fused_grad_accum_f32_scaled(prev, dw_1d, scale);
                    gpu_grads.insert(WTE.to_owned(), merged);
                } else {
                    let scaled = fused_scale_cast_f32(dw_1d, scale);
                    *pending_bytes += scaled.dims()[0] * scaled.dtype().size();
                    gpu_grads.insert(WTE.to_owned(), scaled);
                }
            }
        };

        // Upload all target token IDs ONCE to GPU before Main + MTP CE loops (eliminates 4+ mid-stream H2D syncs!).
        let targets_gpu = upload_ids_2d(targets_flat.to_vec(), batch, seq_len, &self.device);

        // Prefer 100% contiguous ZERO-COPY dim-0 (batch) chunking whenever `seq_len <= ce_chunk_tokens`
        // (B=4 T=512, B=8 T=512, B=2 T=1024 -> eliminates strided dim-1 narrow/cat copies!).
        let chunk_by_batch = seq_len <= self.budget.ce_chunk_tokens;
        let chunk_b = (self.budget.ce_chunk_tokens / seq_len.max(1))
            .max(1)
            .min(batch);

        if chunk_by_batch {
            for b0 in (0..batch).step_by(chunk_b) {
                let bn = (batch - b0).min(chunk_b);
                let h_chunk = hidden_inner
                    .clone()
                    .narrow(0, b0, bn)
                    .reshape([bn * seq_len, d]);
                let labels = targets_gpu
                    .clone()
                    .narrow(0, b0, bn)
                    .reshape([bn * seq_len]);

                let (obj_sum, nll_sum, d_h_scaled, fallback_dw) = if direct_wte_f32 {
                    let prev_wte = self.gpu_grads.remove(WTE);
                    let prev_uninit = self.gpu_grads_uninit.remove(WTE);
                    let had_prev = prev_wte.is_some();
                    let (obj_s, nll_s, dh_s, direct_wte, fb_dw) = fused_chunk_ce_fwd_bwd_accum(
                        h_chunk,
                        wte_2d.clone(),
                        labels,
                        self.spec.z_loss_weight,
                        dt,
                        kernel_scale,
                        prev_wte,
                        prev_uninit,
                        DType::F32,
                        main_post_scale,
                    );
                    if let Some(updated_wte) = direct_wte {
                        if fb_dw.is_some() && prev_uninit {
                            let bytes = updated_wte.dims()[0] * updated_wte.dtype().size();
                            self.pending_gpu_grad_bytes =
                                self.pending_gpu_grad_bytes.saturating_sub(bytes);
                        } else {
                            if !had_prev {
                                self.pending_gpu_grad_bytes +=
                                    updated_wte.dims()[0] * updated_wte.dtype().size();
                            }
                            self.gpu_grads.insert(WTE.to_owned(), updated_wte);
                        }
                    }
                    (obj_s, nll_s, dh_s, fb_dw)
                } else {
                    let (obj_s, nll_s, dh_s, dw_s) = fused_chunk_ce_fwd_bwd(
                        h_chunk,
                        wte_2d.clone(),
                        labels,
                        self.spec.z_loss_weight,
                        dt,
                        kernel_scale,
                    );
                    (obj_s, nll_s, dh_s, Some(dw_s))
                };

                total_loss_gpu = total_loss_gpu.add(obj_sum.div_scalar(main_denom));
                main_ce_gpu = main_ce_gpu.add(nll_sum.div_scalar(main_denom));

                let d_h_3d = fused_scale_cast_f32(
                    d_h_scaled.reshape([bn * seq_len * d]),
                    main_post_scale,
                )
                .reshape([bn, seq_len, d]);
                d_hidden_chunks.push(d_h_3d);

                if let Some(d_wte_scaled) = fallback_dw {
                    let dw_1d = d_wte_scaled.reshape([v * d]);
                    if direct_wte_f32 {
                        wte_pending.push(dw_1d);
                        if wte_pending.len() >= wte_batch_cap {
                            flush_wte_direct(
                                &mut wte_pending,
                                &mut self.gpu_grads,
                                &mut self.pending_gpu_grad_bytes,
                                main_post_scale,
                            );
                        }
                    } else {
                        d_wte_acc = Some(match d_wte_acc {
                            Some(prev) => fused_grad_accum_f32(prev, dw_1d),
                            None => cast_to(dw_1d, DType::F32),
                        });
                    }
                }
            }
        } else {
            for start in (0..seq_len).step_by(chunk_t) {
                let n = (seq_len - start).min(chunk_t);
                let h_chunk = hidden_inner
                    .clone()
                    .narrow(1, start, n)
                    .reshape([batch * n, d]);

                let labels = targets_gpu
                    .clone()
                    .narrow(1, start, n)
                    .reshape([batch * n]);

                let (obj_sum, nll_sum, d_h_scaled, fallback_dw) = if direct_wte_f32 {
                    let prev_wte = self.gpu_grads.remove(WTE);
                    let prev_uninit = self.gpu_grads_uninit.remove(WTE);
                    let had_prev = prev_wte.is_some();
                    let (obj_s, nll_s, dh_s, direct_wte, fb_dw) = fused_chunk_ce_fwd_bwd_accum(
                        h_chunk,
                        wte_2d.clone(),
                        labels,
                        self.spec.z_loss_weight,
                        dt,
                        kernel_scale,
                        prev_wte,
                        prev_uninit,
                        DType::F32,
                        main_post_scale,
                    );
                    if let Some(updated_wte) = direct_wte {
                        if fb_dw.is_some() && prev_uninit {
                            // Native BLAS unavailable (e.g. Vulkan): drop uninit slab so `flush_wte_direct` initializes cleanly.
                            let bytes = updated_wte.dims()[0] * updated_wte.dtype().size();
                            self.pending_gpu_grad_bytes =
                                self.pending_gpu_grad_bytes.saturating_sub(bytes);
                        } else {
                            if !had_prev {
                                self.pending_gpu_grad_bytes +=
                                    updated_wte.dims()[0] * updated_wte.dtype().size();
                            }
                            self.gpu_grads.insert(WTE.to_owned(), updated_wte);
                        }
                    }
                    (obj_s, nll_s, dh_s, fb_dw)
                } else {
                    let (obj_s, nll_s, dh_s, dw_s) = fused_chunk_ce_fwd_bwd(
                        h_chunk,
                        wte_2d.clone(),
                        labels,
                        self.spec.z_loss_weight,
                        dt,
                        kernel_scale,
                    );
                    (obj_s, nll_s, dh_s, Some(dw_s))
                };

                total_loss_gpu = total_loss_gpu.add(obj_sum.div_scalar(main_denom));
                main_ce_gpu = main_ce_gpu.add(nll_sum.div_scalar(main_denom));

                let d_h_3d = fused_scale_cast_f32(
                    d_h_scaled.reshape([batch * n * d]),
                    main_post_scale,
                )
                .reshape([batch, n, d]);
                d_hidden_chunks.push(d_h_3d);

                if let Some(d_wte_scaled) = fallback_dw {
                    let dw_1d = d_wte_scaled.reshape([v * d]);
                    if direct_wte_f32 {
                        wte_pending.push(dw_1d);
                        if wte_pending.len() >= wte_batch_cap {
                            flush_wte_direct(
                                &mut wte_pending,
                                &mut self.gpu_grads,
                                &mut self.pending_gpu_grad_bytes,
                                main_post_scale,
                            );
                        }
                    } else {
                        d_wte_acc = Some(match d_wte_acc {
                            Some(prev) => fused_grad_accum_f32(prev, dw_1d),
                            None => cast_to(dw_1d, DType::F32),
                        });
                    }
                }
            }
        }

        let mut d_hidden = if d_hidden_chunks.len() == 1 {
            d_hidden_chunks.pop().unwrap()
        } else if chunk_by_batch {
            Tensor::cat(d_hidden_chunks, 0)
        } else {
            Tensor::cat(d_hidden_chunks, 1)
        };

        // 2. Exit MTP (t+2) head — 100% Zero-Autodiff, hoisted full-sequence RMSNorm/Proj Fwd+Bwd
        //    outside the CE chunk loop (8x fewer MTP kernel launches + full Tensor-Core proj GEMM!)
        let d_emb_mtp = if self.spec.mtp_weight > 0.0 && seq_len > 1 {
            let mtp_len = seq_len - 1;
            let mtp_n = batch * mtp_len;
            let mtp_denom = mtp_n as f32;
            let mtp_kernel_scale = kernel_scale * (self.spec.mtp_weight * main_denom / mtp_denom);
            let w_norm_h = self.gpu_params["mtp_head.norm_h.weight"].clone();
            let w_norm_e = self.gpu_params["mtp_head.norm_e.weight"].clone();
            let w_proj = self.gpu_params["mtp_head.proj.weight"].clone();
            let w_out_norm = self.gpu_params["mtp_head.out_norm.weight"].clone();

            let prior = hidden_inner
                .narrow(1, 0, mtp_len)
                .reshape([mtp_n, d]);
            let next_e = emb_inner
                .narrow(1, 1, mtp_len)
                .reshape([mtp_n, d]);

            let (h_n, inv_h) = fused_rmsnorm_fwd(prior.clone(), w_norm_h.clone(), eps, dt);
            let (e_n, inv_e) = fused_rmsnorm_fwd(next_e.clone(), w_norm_e.clone(), eps, dt);
            let pair_c = Tensor::cat(vec![h_n, e_n], 1);
            let proj_c = linear_2d_fwd(pair_c.clone(), w_proj.clone(), dt);
            let (fused, _, features_c, inv_out) = fused_add_rmsnorm_film_fwd(
                prior.clone(),
                proj_c,
                w_out_norm.clone(),
                None,
                0,
                eps,
                dt,
                false,
            );
            let features_3d = features_c.reshape([batch, mtp_len, d]);

            let mut d_feat_chunks: Vec<Tensor<3>> = Vec::new();
            let mtp_by_batch = mtp_len <= self.budget.ce_chunk_tokens;
            let mtp_chunk_b = (self.budget.ce_chunk_tokens / mtp_len.max(1))
                .max(1)
                .min(batch);

            if mtp_by_batch {
                for b0 in (0..batch).step_by(mtp_chunk_b) {
                    let bn = (batch - b0).min(mtp_chunk_b);
                    let feat_chunk = features_3d
                        .clone()
                        .narrow(0, b0, bn)
                        .reshape([bn * mtp_len, d]);
                    let labels = targets_gpu
                        .clone()
                        .narrow(0, b0, bn)
                        .narrow(1, 1, mtp_len)
                        .reshape([bn * mtp_len]);

                    let (obj_sum, nll_sum, d_feat_scaled, fallback_dw) = if direct_wte_f32 {
                        let prev_wte = self.gpu_grads.remove(WTE);
                        let prev_uninit = self.gpu_grads_uninit.remove(WTE);
                        let had_prev = prev_wte.is_some();
                        let (obj_s, nll_s, df_s, direct_wte, fb_dw) =
                            fused_chunk_ce_fwd_bwd_accum(
                                feat_chunk,
                                wte_2d.clone(),
                                labels,
                                0.0,
                                dt,
                                mtp_kernel_scale,
                                prev_wte,
                                prev_uninit,
                                DType::F32,
                                main_post_scale,
                            );
                        if let Some(updated_wte) = direct_wte {
                            if fb_dw.is_some() && prev_uninit {
                                let bytes = updated_wte.dims()[0] * updated_wte.dtype().size();
                                self.pending_gpu_grad_bytes =
                                    self.pending_gpu_grad_bytes.saturating_sub(bytes);
                            } else {
                                if !had_prev {
                                    self.pending_gpu_grad_bytes +=
                                        updated_wte.dims()[0] * updated_wte.dtype().size();
                                }
                                self.gpu_grads.insert(WTE.to_owned(), updated_wte);
                            }
                        }
                        (obj_s, nll_s, df_s, fb_dw)
                    } else {
                        let (obj_s, nll_s, df_s, dw_s) = fused_chunk_ce_fwd_bwd(
                            feat_chunk,
                            wte_2d.clone(),
                            labels,
                            0.0,
                            dt,
                            mtp_kernel_scale,
                        );
                        (obj_s, nll_s, df_s, Some(dw_s))
                    };

                    total_loss_gpu = total_loss_gpu.add(
                        obj_sum.mul_scalar(self.spec.mtp_weight / mtp_denom),
                    );
                    mtp_ce_gpu = mtp_ce_gpu.add(nll_sum.div_scalar(mtp_denom));

                    d_feat_chunks.push(d_feat_scaled.reshape([bn, mtp_len, d]));

                    if let Some(d_wte_scaled) = fallback_dw {
                        let dw_1d = d_wte_scaled.reshape([v * d]);
                        if direct_wte_f32 {
                            wte_pending.push(dw_1d);
                            if wte_pending.len() >= wte_batch_cap {
                                flush_wte_direct(
                                    &mut wte_pending,
                                    &mut self.gpu_grads,
                                    &mut self.pending_gpu_grad_bytes,
                                    main_post_scale,
                                );
                            }
                        } else {
                            d_wte_acc = Some(match d_wte_acc {
                                Some(prev) => fused_grad_accum_f32(prev, dw_1d),
                                None => cast_to(dw_1d, DType::F32),
                            });
                        }
                    }
                }
            } else {
                for start in (0..mtp_len).step_by(chunk_t) {
                    let n = (mtp_len - start).min(chunk_t);
                    let feat_chunk = features_3d
                        .clone()
                        .narrow(1, start, n)
                        .reshape([batch * n, d]);

                    // Targets for t+2 are targets_gpu[:, start + 1 .. start + 1 + n] (zero-H2D GPU slice!)
                    let labels = targets_gpu
                        .clone()
                        .narrow(1, start + 1, n)
                        .reshape([batch * n]);

                    let (obj_sum, nll_sum, d_feat_scaled, fallback_dw) = if direct_wte_f32 {
                        let prev_wte = self.gpu_grads.remove(WTE);
                        let prev_uninit = self.gpu_grads_uninit.remove(WTE);
                        let had_prev = prev_wte.is_some();
                        let (obj_s, nll_s, df_s, direct_wte, fb_dw) =
                            fused_chunk_ce_fwd_bwd_accum(
                                feat_chunk,
                                wte_2d.clone(),
                                labels,
                                0.0,
                                dt,
                                mtp_kernel_scale,
                                prev_wte,
                                prev_uninit,
                                DType::F32,
                                main_post_scale,
                            );
                        if let Some(updated_wte) = direct_wte {
                            if fb_dw.is_some() && prev_uninit {
                                let bytes = updated_wte.dims()[0] * updated_wte.dtype().size();
                                self.pending_gpu_grad_bytes =
                                    self.pending_gpu_grad_bytes.saturating_sub(bytes);
                            } else {
                                if !had_prev {
                                    self.pending_gpu_grad_bytes +=
                                        updated_wte.dims()[0] * updated_wte.dtype().size();
                                }
                                self.gpu_grads.insert(WTE.to_owned(), updated_wte);
                            }
                        }
                        (obj_s, nll_s, df_s, fb_dw)
                    } else {
                        let (obj_s, nll_s, df_s, dw_s) = fused_chunk_ce_fwd_bwd(
                            feat_chunk,
                            wte_2d.clone(),
                            labels,
                            0.0,
                            dt,
                            mtp_kernel_scale,
                        );
                        (obj_s, nll_s, df_s, Some(dw_s))
                    };

                    total_loss_gpu = total_loss_gpu.add(
                        obj_sum.mul_scalar(self.spec.mtp_weight / mtp_denom),
                    );
                    mtp_ce_gpu = mtp_ce_gpu.add(nll_sum.div_scalar(mtp_denom));

                    d_feat_chunks.push(d_feat_scaled.reshape([batch, n, d]));

                    if let Some(d_wte_scaled) = fallback_dw {
                        let dw_1d = d_wte_scaled.reshape([v * d]);
                        if direct_wte_f32 {
                            wte_pending.push(dw_1d);
                            if wte_pending.len() >= wte_batch_cap {
                                flush_wte_direct(
                                    &mut wte_pending,
                                    &mut self.gpu_grads,
                                    &mut self.pending_gpu_grad_bytes,
                                    main_post_scale,
                                );
                            }
                        } else {
                            d_wte_acc = Some(match d_wte_acc {
                                Some(prev) => fused_grad_accum_f32(prev, dw_1d),
                                None => cast_to(dw_1d, DType::F32),
                            });
                        }
                    }
                }
            }

            let d_feat_cat = if d_feat_chunks.len() == 1 {
                d_feat_chunks.pop().unwrap()
            } else if mtp_by_batch {
                Tensor::cat(d_feat_chunks, 0)
            } else {
                Tensor::cat(d_feat_chunks, 1)
            };
            let d_feat = fused_scale_cast_f32(d_feat_cat.reshape([mtp_n * d]), main_post_scale)
                .reshape([mtp_n, d]);
            let (d_fused, dw_out_norm) =
                fused_rmsnorm_bwd(d_feat, fused, inv_out, w_out_norm);
            let d_pair_c = self.linear_2d_bwd_accum(
                "mtp_head.proj.weight",
                cast_to(d_fused.clone(), dt),
                pair_c,
                w_proj,
                dt,
            );
            let d_h_n = d_pair_c.clone().narrow(1, 0, d);
            let d_e_n = d_pair_c.narrow(1, d, d);
            let (d_prior_total, _, dw_norm_h) = fused_rmsnorm_bwd_film_add(
                d_h_n, prior, inv_h, w_norm_h, None, 0, d_fused, None,
            );
            let (d_next_e, dw_norm_e) =
                fused_rmsnorm_bwd(d_e_n, next_e, inv_e, w_norm_e);

            self.add_gpu_grad("mtp_head.out_norm.weight", dw_out_norm);
            self.add_gpu_grad("mtp_head.norm_h.weight", dw_norm_h);
            self.add_gpu_grad("mtp_head.norm_e.weight", dw_norm_e);

            let zero_tail = Tensor::<3>::zeros([batch, 1, d], &self.device);
            let mtp_dx_cat = d_prior_total.reshape([batch, mtp_len, d]);
            let mtp_dx_full = Tensor::cat(vec![mtp_dx_cat, zero_tail.clone()], 1);
            d_hidden = d_hidden.add(mtp_dx_full);

            let d_emb_cat = d_next_e.reshape([batch, mtp_len, d]);
            Some(Tensor::cat(vec![zero_tail, d_emb_cat], 1))
        } else {
            None
        };

        if !wte_frozen {
            if !wte_pending.is_empty() {
                flush_wte_direct(
                    &mut wte_pending,
                    &mut self.gpu_grads,
                    &mut self.pending_gpu_grad_bytes,
                    main_post_scale,
                );
            }

            if let Some(dw) = d_wte_acc {
                self.add_gpu_grad(WTE, dw.mul_scalar(main_post_scale));
            }
        }

        self.maybe_flush_gpu_grads();

        let scalars_gpu = Tensor::cat(vec![total_loss_gpu, main_ce_gpu, mtp_ce_gpu], 0);
        (scalars_gpu, d_hidden, d_emb_mtp)
    }

    /// Exports current accumulated gradients (both GPU-resident and host-streamed) as FP32 Vecs.
    pub fn download_gpu_grads_f32(&self) -> BTreeMap<String, Vec<f32>> {
        let mut out = BTreeMap::new();
        for (name, slot) in &self.host_optim.slots {
            if self.stream_grads_to_host || slot.grad.iter().any(|&x| x != 0.0) {
                out.insert(name.clone(), slot.grad.clone());
            }
        }
        for (name, g) in &self.gpu_grads {
            if self.gpu_grads_uninit.contains(name) {
                continue;
            }
            let g_vec = download_f32(g.clone());
            if let Some(members) = self.packed_grad_members(name) {
                for (member_name, off, len) in members {
                    let slice = &g_vec[off..off + len];
                    if let Some(existing) = out.get_mut(&member_name) {
                        for (dst, &src) in existing.iter_mut().zip(slice.iter()) {
                            *dst += src;
                        }
                    } else {
                        out.insert(member_name, slice.to_vec());
                    }
                }
            } else if let Some(existing) = out.get_mut(name) {
                for (dst, &src) in existing.iter_mut().zip(g_vec.iter()) {
                    *dst += src;
                }
            } else {
                out.insert(name.clone(), g_vec);
            }
        }
        if let Some(table) = &self.engram_table {
            let mut full = vec![0.0_f32; table.buckets * table.dim];
            for (row, g) in table.iter_active_grads() {
                let base = row * table.dim;
                for j in 0..table.dim {
                    full[base + j] += g[j];
                }
            }
            out.insert("engram.table.weight".into(), full);
        }
        out
    }

    /// Test/tuning helper controlling how many prefix blocks cache intermediates vs recompute.
    pub fn set_max_cached_fused_blocks(&mut self, n: usize) {
        self.max_cached_fused_blocks = n;
    }

    /// Inherent training microbatch entry point supporting optional per-token `domain_targets`
    /// (`[batch * seq_len]` in `{0.0, 1.0}`) and `router_bce_weight` for Option-A `CosineSigmoid`
    /// router supervision (provides O(1) router gradients even at Step-0 `zero_down` init!).
    pub fn forward_backward_microbatch_with_domain_targets(
        &mut self,
        tokens: &[i64],
        batch: usize,
        seq_len: usize,
        domain_targets: Option<&[f32]>,
        router_bce_weight: f32,
    ) -> Result<MicroStepReport> {
        let t_total = Instant::now();
        if tokens.len() != batch * (seq_len + 1) {
            bail!(
                "expected {} tokens (batch={batch} * (seq_len+1={})), got {}",
                batch * (seq_len + 1),
                seq_len + 1,
                tokens.len()
            );
        }
        self.ensure_cache(seq_len);
        // Pre-allocate large 2D GPU gradient buffers BEFORE forward allocates transient
        // activation caches so permanent `gpu_grads` never pin/fragment freed activation slabs
        // across microbatches (saves ~4-7 GiB peak VRAM!).
        if self.gpu_grads.is_empty()
            && !self.stream_grads_to_host
            && !self.caps.backend.contains("cpu")
        {
            self.prealloc_gpu_grads();
        }

        let mut inputs_flat = Vec::with_capacity(batch * seq_len);
        let mut targets_flat = Vec::with_capacity(batch * seq_len);
        for row in tokens.chunks_exact(seq_len + 1) {
            inputs_flat.extend_from_slice(&row[..seq_len]);
            targets_flat.extend_from_slice(&row[1..]);
        }

        // 1. CPU-offloadable Engram lookup (Rayon-parallel host-RAM gather, 2x smaller PCIe in F16/BF16!)
        let engram_ctx = self.engram_table.as_ref().map(|tbl| {
            let [h2, h3] = HostEngramTable::hashes(&inputs_flat, batch, seq_len, tbl.buckets);
            let td = tbl.lookup_tensor_data(&h2, &h3, batch, seq_len, self.compute_dtype);
            let gpu_t = Tensor::<3>::from_data(td, (&self.device, self.compute_dtype));
            (h2, h3, gpu_t)
        });

        // 2. GPU embedding lookup
        let d = self.spec.hidden_size;
        let ids_gpu = upload_ids_2d(inputs_flat.clone(), batch, seq_len, &self.device);
        let stages = self.stages.clone();
        let split = self.ckpt_stages.min(stages.len());

        // Fast path when `split < stages.len()` (selective or zero checkpointing for 16-32 GB GPUs!):
        // - Stages `0..split` run without autodiff tape and recompute per-stage during backward.
        // - Stages `split..stages.len()` run ONCE with autodiff active -> zero forward recomputation!
        let t_fwd = Instant::now();
        let trace = std::env::var("CG_TRACE").is_ok();
        let profile = std::env::var("CG_PROFILE").is_ok();
        let sync_t3 = |t: &Tensor<3>| {
            let _ = download_f32(t.clone().narrow(0, 0, 1).narrow(1, 0, 1).narrow(2, 0, 1));
        };
        let mut p_fwd_gqa_ms = 0.0_f64;
        let mut p_fwd_dn_ms = 0.0_f64;
        let mut p_fwd_other_ms = 0.0_f64;
        let mut p_bwd_gqa_ms = 0.0_f64;
        let mut p_bwd_dn_ms = 0.0_f64;
        let mut p_bwd_other_ms = 0.0_f64;
        let mut p_heads_ms = 0.0_f64;
        let mut p_emb_bwd_ms = 0.0_f64;

        let mut saved_inputs: Vec<Tensor<3>> = Vec::with_capacity(split);
        let mut saved_fused: Vec<StageFusedCache> = Vec::with_capacity(split);
        let mut wte_live_leaf: Option<Tensor<1>> = None;
        let mut emb_live: Option<Tensor<3>> = None;

        let emb_inner: Tensor<3>;
        let mut x_ckpt: Option<Tensor<3>> = None;
        let mut x_live: Option<Tensor<3>> = None;
        let mut entry_anchor_inner: Option<Tensor<3>> = None;
        let mut entry_anchor_live: Option<Tensor<3>> = None;
        let mut first_v0_inner: Option<Tensor<3>> = None;
        let mut first_v0_live: Option<Tensor<3>> = None;

        // Track boundary leaves at `split` (when `0 < split < stages.len()`)
        let mut x_split_leaf: Option<Tensor<3>> = None;
        let mut v0_split_leaf: Option<Tensor<3>> = None;
        let mut entry_split_leaf: Option<Tensor<3>> = None;
        let mut engram_live_leaf: Option<Tensor<3>> = None;

        // Shared leaf params map for all stages in `split..stages.len()` (so Loop 0 & Loop 1 sum grads!)
        let mut live_params: BTreeMap<String, Tensor<1>> = BTreeMap::new();
        if split < stages.len() {
            for stage in &stages[split..] {
                let prefix = stage.param_prefix();
                for (k, t) in self.stage_params(&prefix, true) {
                    live_params.entry(k).or_insert(t);
                }
            }
        }

        if split == 0 {
            // Zero-checkpointing path: embedding itself is live in the autodiff graph!
            let wte_leaf = self.gpu_params[WTE].clone().autodiff().require_grad();
            let mut emb_ad = embedding(
                wte_leaf.clone().reshape([self.spec.vocab_size, d]),
                ids_gpu.clone(),
            );
            if emb_ad.dtype() != DType::F32 {
                emb_ad = emb_ad.cast(DType::F32);
            }
            emb_inner = emb_ad.clone().inner();
            wte_live_leaf = Some(wte_leaf);
            emb_live = Some(emb_ad.clone());
            x_live = Some(emb_ad.clone());
            entry_anchor_live = Some(emb_ad);
            engram_live_leaf = engram_ctx
                .as_ref()
                .map(|(_, _, t)| t.clone().autodiff().require_grad());
        } else {
            let wte_2d = self.gpu_params[WTE].clone().reshape([self.spec.vocab_size, d]);
            let mut e_in = embedding(wte_2d, ids_gpu.clone());
            if e_in.dtype() != DType::F32 {
                e_in = e_in.cast(DType::F32);
            }
            emb_inner = e_in.clone();
            x_ckpt = Some(e_in.clone());
            entry_anchor_inner = Some(e_in);
        }

        // 3a. Forward pass over checkpointed prefix `0..split` (no autodiff tape)
        // Cache the LAST `max_cached_fused_blocks` block stages so they pop & free FIRST in backward
        // before any earlier uncached block recomputes (minimizes peak VRAM on 12-32 GB GPUs!).
        let total_prefix_blocks = stages[..split]
            .iter()
            .filter(|s| matches!(s, Stage::Block { .. }))
            .count();
        let first_cached_block_ord = total_prefix_blocks.saturating_sub(self.max_cached_fused_blocks);
        let mut block_ord = 0usize;

        let mut total_aux_loss = 0.0_f32;
        {
            let cache = self.step_cache.as_ref().unwrap();
            let engram_ref = engram_ctx.as_ref().map(|(_, _, t)| t);
            let mut x = x_ckpt.take();
            for (si, stage) in stages[..split].iter().enumerate() {
                let t_s = Instant::now();
                let cur_x = x.take().unwrap();
                if matches!(stage, Stage::LoopCond { loop_idx: 0 }) {
                    entry_anchor_inner = Some(cur_x.clone());
                }
                let saved = if cur_x.dtype() == self.compute_dtype {
                    cur_x.clone()
                } else {
                    cur_x.clone().cast(self.compute_dtype)
                };
                saved_inputs.push(saved);

                let save_this_stage = match stage {
                    Stage::Block { .. } => {
                        let save = block_ord >= first_cached_block_ord;
                        block_ord += 1;
                        save
                    }
                    // Tiny non-block stages (~25-50 MB total) always cache when >=12 GB (or tiny overhead)
                    Stage::Engram | Stage::LoopCond { .. } | Stage::FinalNorm => {
                        self.max_cached_fused_blocks > 0
                    }
                };

                let params = self.stage_params(&stage.param_prefix(), false);
                let stage_exec = if save_this_stage {
                    ExecMode::TrainCached
                } else {
                    ExecMode::TrainRecompute
                };
                let (next_x, emitted_v0, aux_loss, mut f_cache) = Self::run_stage(
                    &self.spec,
                    stage,
                    &params,
                    cur_x,
                    first_v0_inner.clone(),
                    entry_anchor_inner.as_ref().unwrap(),
                    engram_ref,
                    cache,
                    self.compute_dtype,
                    false,
                    stage_exec,
                    domain_targets,
                    router_bce_weight,
                );
                if !self.save_ffn_act {
                    match &mut f_cache {
                        StageFusedCache::DeltaNet(s) => {
                            if let Some((_, act_slot)) = &mut s.ffn.anchor {
                                *act_slot = None;
                            }
                        }
                        StageFusedCache::Gqa(s) => {
                            if let Some((_, act_slot)) = &mut s.ffn.anchor {
                                *act_slot = None;
                            }
                        }
                        _ => {}
                    }
                }
                if self.compress_saved_acts {
                    f_cache.compress_in_place();
                }
                total_aux_loss += aux_loss;
                saved_fused.push(f_cache);
                if let Some(v0) = emitted_v0 {
                    first_v0_inner = Some(v0);
                }
                if profile {
                    sync_t3(&next_x);
                    let dt_ms = t_s.elapsed().as_secs_f64() * 1000.0;
                    match stage {
                        Stage::Block { uses_deltanet: true, .. } => p_fwd_dn_ms += dt_ms,
                        Stage::Block { uses_deltanet: false, .. } => p_fwd_gqa_ms += dt_ms,
                        _ => p_fwd_other_ms += dt_ms,
                    }
                }
                x = Some(next_x);
                if trace {
                    eprintln!("[trace] fwd(ckpt) stage {si}/{}: {:?} {:.1}ms", stages.len(), stage.param_prefix(), t_s.elapsed().as_secs_f64() * 1000.0);
                }
            }
            x_ckpt = x;
        }

        // Bridge from checkpointed prefix to live suffix when `0 < split < stages.len()`
        if split > 0 && split < stages.len() {
            let x_b = x_ckpt.take().unwrap().autodiff().require_grad();
            x_split_leaf = Some(x_b.clone());
            x_live = Some(x_b);

            if let Some(v0) = &first_v0_inner {
                let v0_l = cast_to(v0.clone(), DType::F32).autodiff().require_grad();
                v0_split_leaf = Some(v0_l.clone());
                first_v0_live = Some(v0_l);
            }
            // If Loop(0) was already executed in 0..split, bridge entry_anchor as a leaf!
            let loop0_before_split = stages[..split]
                .iter()
                .any(|s| matches!(s, Stage::LoopCond { loop_idx: 0 }));
            if loop0_before_split {
                let e_l = entry_anchor_inner.as_ref().unwrap().clone().autodiff().require_grad();
                entry_split_leaf = Some(e_l.clone());
                entry_anchor_live = Some(e_l);
            } else {
                entry_anchor_live = x_live.clone();
            }
            // If Stage::Engram is in split..len, prepare live engram leaf
            if stages[split..].iter().any(|s| matches!(s, Stage::Engram)) {
                engram_live_leaf = engram_ctx
                    .as_ref()
                    .map(|(_, _, t)| t.clone().autodiff().require_grad());
            }
        }

        // 3b. Forward pass over live suffix `split..stages.len()` (ONE pass with autodiff active!)
        if split < stages.len() {
            let cache = self.step_cache.as_ref().unwrap();
            let mut x = x_live.take().unwrap();
            for (offset, stage) in stages[split..].iter().enumerate() {
                let si = split + offset;
                let t_s = Instant::now();
                if matches!(stage, Stage::LoopCond { loop_idx: 0 }) {
                    entry_anchor_live = Some(x.clone());
                }
                let (next_x, emitted_v0, _aux, _) = Self::run_stage(
                    &self.spec,
                    stage,
                    &live_params,
                    x,
                    first_v0_live.clone(),
                    entry_anchor_live.as_ref().unwrap(),
                    engram_live_leaf.as_ref(),
                    cache,
                    self.compute_dtype,
                    true,
                    ExecMode::TrainRecompute,
                    domain_targets,
                    router_bce_weight,
                );
                if let Some(v0) = emitted_v0 {
                    first_v0_live = Some(v0);
                }
                x = next_x;
                if trace {
                    eprintln!("[trace] fwd(live) stage {si}/{}: {:?} {:.1}ms", stages.len(), stage.param_prefix(), t_s.elapsed().as_secs_f64() * 1000.0);
                }
            }
            x_live = Some(x);
        }

        let hidden_inner = if split < stages.len() {
            x_live.as_ref().unwrap().clone().inner()
        } else {
            x_ckpt.take().unwrap()
        };

        let forward_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;
        if trace {
            eprintln!("[trace] forward done {:.1}ms (split={split}/{}), running heads...", forward_ms, stages.len());
        }

        // 4. Chunked LM-Head + MTP forward/backward (ZERO mid-step GPU sync!)
        let preview_pending = if self.capture_preview {
            self.build_preview_logits(&hidden_inner, batch, seq_len)
        } else {
            self.last_preview_cards.clear();
            None
        };
        let t_bwd = Instant::now();
        let t_h = Instant::now();
        let (scalars_gpu, mut dx, d_emb_mtp) =
            self.run_heads_and_backward(hidden_inner, emb_inner, &targets_flat, batch, seq_len);
        if profile {
            sync_t3(&dx);
            p_heads_ms = t_h.elapsed().as_secs_f64() * 1000.0;
        }
        if trace {
            eprintln!("[trace] heads+bwd done {:.1}ms", t_bwd.elapsed().as_secs_f64() * 1000.0);
        }

        let mut d_v0_acc: Option<Tensor<3>> = None;
        let mut d_entry_acc: Option<Tensor<3>> = None;
        let mut d_engram_gpu: Option<Tensor<3>> = None;

        // 4a. Single backward pass for live suffix `split..stages.len()` (ZERO recomputation!)
        if split < stages.len() {
            let t_live_bwd = Instant::now();
            let h_live = x_live.take().unwrap();
            let mut objective = h_live.mul(dx.clone().autodiff()).sum();
            if split == 0 {
                if let (Some(e_live), Some(de_mtp)) = (emb_live.take(), d_emb_mtp.clone()) {
                    objective = objective.add(e_live.mul(de_mtp.autodiff()).sum());
                }
            }
            let mut g = objective.backward();
            if trace {
                eprintln!("[trace] live suffix backward done {:.1}ms", t_live_bwd.elapsed().as_secs_f64() * 1000.0);
            }
            self.collect_stage_grads(live_params, &mut g);

            if let Some(wte_l) = wte_live_leaf.take() {
                if let Some(dw_emb) = wte_l.grad_remove(&mut g) {
                    self.add_gpu_grad(WTE, dw_emb);
                }
            }
            if let Some(eg_l) = engram_live_leaf.take() {
                if let Some(deg) = eg_l.grad_remove(&mut g) {
                    d_engram_gpu = Some(deg);
                }
            }
            if let Some(x_l) = x_split_leaf.take() {
                dx = x_l.grad_remove(&mut g).expect("split boundary d_x");
            }
            if let Some(v_l) = v0_split_leaf.take() {
                if let Some(dv_part) = v_l.grad_remove(&mut g) {
                    d_v0_acc = Some(dv_part);
                }
            }
            if let Some(e_l) = entry_split_leaf.take() {
                if let Some(de_part) = e_l.grad_remove(&mut g) {
                    d_entry_acc = Some(de_part);
                }
            }
        }

        // 4b. Reverse checkpointed backward over `0..split`
        if split > 0 {
            let entry_anchor_ref = entry_anchor_inner.as_ref().unwrap();
            let mut dx_c: Option<Tensor<2>> = None;
            for (rev_i, stage) in stages[..split].iter().enumerate().rev() {
                let t_s = Instant::now();
                let saved = saved_inputs.pop().expect("saved stage boundary");
                let f_cache = saved_fused.pop().unwrap_or(StageFusedCache::None);
                let next_is_block =
                    rev_i > 0 && matches!(stages[rev_i - 1], Stage::Block { .. });

                // Fast path: 100% Zero-Autodiff Fused DeltaNet Block Backward (Kernel #2 + #4)
                // Passes `saved` directly in `compute_dtype` into `fused_rmsnorm_bwd` (eliminates
                // 28 x 37.8 MiB = 1.06 GiB/step of pointless F16->F32 boundary casts!).
                if let Stage::Block {
                    prefix,
                    section,
                    loop_idx,
                    uses_deltanet: true,
                    ..
                } = stage
                {
                    let dn_cached = match f_cache {
                        StageFusedCache::DeltaNet(s) => Some(s),
                        _ => None,
                    };
                    let (next_dx, next_dx_c) = self.backward_deltanet_block_zero_ad(
                        prefix,
                        *section,
                        *loop_idx,
                        saved,
                        dx,
                        dx_c.take(),
                        next_is_block,
                        dn_cached,
                        domain_targets,
                        router_bce_weight,
                    );
                    dx = next_dx;
                    dx_c = next_dx_c;
                    self.maybe_flush_gpu_grads();
                    if profile {
                        sync_t3(&dx);
                        p_bwd_dn_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                    }
                    if trace {
                        eprintln!(
                            "[trace] bwd(zero-ad-dn) stage {rev_i}: {:?} {:.1}ms",
                            stage.param_prefix(),
                            t_s.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    continue;
                }

                // Fast path: 100% Zero-Autodiff Fused GQA Block Backward (Kernel #3 + #4)
                if let Stage::Block {
                    prefix,
                    section,
                    loop_idx,
                    is_first_gqa,
                    accept_v_res,
                    uses_deltanet: false,
                    ..
                } = stage
                {
                    let gqa_cached = match f_cache {
                        StageFusedCache::Gqa(s) => Some(s),
                        _ => None,
                    };
                    let (next_dx, next_dx_c) = self.backward_gqa_block_zero_ad(
                        prefix,
                        *section,
                        *loop_idx,
                        *is_first_gqa,
                        *accept_v_res,
                        saved,
                        dx,
                        dx_c.take(),
                        next_is_block,
                        first_v0_inner.clone(),
                        &mut d_v0_acc,
                        gqa_cached,
                        domain_targets,
                        router_bce_weight,
                    );
                    dx = next_dx;
                    dx_c = next_dx_c;
                    self.maybe_flush_gpu_grads();
                    if profile {
                        sync_t3(&dx);
                        p_bwd_gqa_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                    }
                    if trace {
                        eprintln!(
                            "[trace] bwd(zero-ad-gqa) stage {rev_i}: {:?} {:.1}ms",
                            stage.param_prefix(),
                            t_s.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    continue;
                }
                dx_c = None;

                // Fast path: 100% Zero-Autodiff Fused Engram Backward (eliminates ~25 ms Burn autodiff!)
                if matches!(stage, Stage::Engram) {
                    let dt = self.compute_dtype;
                    let eps = self.spec.rms_norm_eps;
                    let [b_e, t_e, d_e] = dx.dims();
                    let w_norm = self.gpu_params["engram.norm.weight"].clone();
                    let w_proj = self.gpu_params["engram.proj.weight"].clone();
                    let g_param = cast_to(self.gpu_params["engram.gate"].clone(), DType::F32);
                    let eg_saved = match f_cache {
                        StageFusedCache::Engram(s) => *s,
                        _ => {
                            let mem = engram_ctx.as_ref().expect("engram ctx").2.clone();
                            let eg_dim = mem.dims()[2];
                            let mem_2d_c = mem.reshape([b_e * t_e, eg_dim]);
                            let (normed_2d_c, inv) =
                                fused_rmsnorm_fwd(mem_2d_c.clone(), w_norm.clone(), eps, dt);
                            let proj_f32 = cast_to(
                                linear_2d_fwd(normed_2d_c.clone(), w_proj.clone(), dt),
                                DType::F32,
                            );
                            EngramSaved {
                                mem_2d_c,
                                normed_2d_c,
                                inv,
                                proj_f32,
                            }
                        }
                    };
                    let eg_dim = eg_saved.mem_2d_c.dims()[1];
                    let th = g_param.tanh(); // [1]
                    let one_minus_th2 = th.clone().mul(th.clone()).neg().add_scalar(1.0); // [1]
                    let dx_2d = dx.clone().reshape([b_e * t_e, d_e]);
                    let d_gate = dx_2d
                        .clone()
                        .mul(eg_saved.proj_f32)
                        .sum()
                        .mul(one_minus_th2); // [1]
                    self.add_gpu_grad("engram.gate", d_gate);

                    let d_proj_c = cast_to(dx_2d.mul(th.reshape([1, 1])), dt);
                    let d_normed_c = self.linear_2d_bwd_accum(
                        "engram.proj.weight",
                        d_proj_c,
                        eg_saved.normed_2d_c,
                        w_proj,
                        dt,
                    );

                    let (d_mem_2d, dw_norm) =
                        fused_rmsnorm_bwd(d_normed_c, eg_saved.mem_2d_c, eg_saved.inv, w_norm);
                    self.add_gpu_grad("engram.norm.weight", dw_norm);

                    d_engram_gpu = Some(cast_to(d_mem_2d.reshape([b_e, t_e, eg_dim]), dt));
                    self.maybe_flush_gpu_grads();
                    if profile {
                        sync_t3(&dx);
                        p_bwd_other_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                    }
                    continue;
                }

                // Fast path: 100% Zero-Autodiff LoopCond Backward (eliminates ~35 ms Burn autodiff!)
                if let Stage::LoopCond { loop_idx } = stage {
                    let lp = *loop_idx;
                    let [b_l, t_l, d_l] = dx.dims();
                    let d_emb_slice = fused_sum_dim0_2d(dx.clone().reshape([b_l * t_l, d_l]));
                    let total_emb = self.gpu_params["loop_cond.loop_emb"].dims()[0];
                    let mut emb_parts: Vec<Tensor<1>> = Vec::with_capacity(3);
                    if lp * d_l > 0 {
                        emb_parts.push(Tensor::<1>::zeros([lp * d_l], &self.device));
                    }
                    emb_parts.push(d_emb_slice);
                    let emb_tail = total_emb - (lp + 1) * d_l;
                    if emb_tail > 0 {
                        emb_parts.push(Tensor::<1>::zeros([emb_tail], &self.device));
                    }
                    let d_emb_full = if emb_parts.len() == 1 {
                        emb_parts.pop().unwrap()
                    } else {
                        Tensor::cat(emb_parts, 0)
                    };
                    self.add_gpu_grad("loop_cond.loop_emb", d_emb_full);

                    if lp == 0 {
                        if let Some(de) = d_entry_acc.take() {
                            dx = dx.add(de);
                        }
                    } else {
                        let x_f32 = cast_to(saved, DType::F32);
                        let w_ln = self.gpu_params["loop_cond.loop_norm.weight"].clone();
                        let alpha_all = cast_to(self.gpu_params["loop_cond.loop_alpha"].clone(), DType::F32);
                        let total_alpha = alpha_all.dims()[0];
                        let a = sigmoid(alpha_all.narrow(0, lp, 1)); // [1]
                        let one_minus_a = a.clone().neg().add_scalar(1.0); // [1]

                        let (blended_2d, inv) = match f_cache {
                            StageFusedCache::LoopCond(LoopCondSaved {
                                blended_2d: Some(b2),
                                inv: Some(iv),
                            }) => (b2, iv),
                            _ => {
                                let bl = x_f32
                                    .clone()
                                    .mul(a.clone().reshape([1, 1, 1]))
                                    .add(entry_anchor_ref.clone().mul(one_minus_a.clone().reshape([1, 1, 1])))
                                    .reshape([b_l * t_l, d_l]);
                                let (_, iv) = fused_rmsnorm_fwd(
                                    bl.clone(),
                                    w_ln.clone(),
                                    self.spec.rms_norm_eps,
                                    DType::F32,
                                );
                                (bl, iv)
                            }
                        };

                        let (d_blended_2d, dw_ln) = fused_rmsnorm_bwd(
                            dx.reshape([b_l * t_l, d_l]),
                            blended_2d,
                            inv,
                            w_ln,
                        );
                        self.add_gpu_grad("loop_cond.loop_norm.weight", dw_ln);
                        let d_blended = d_blended_2d.reshape([b_l, t_l, d_l]);

                        let d_a = d_blended
                            .clone()
                            .mul(x_f32.sub(entry_anchor_ref.clone()))
                            .sum(); // [1]
                        let d_alpha_lp = d_a.mul(a.clone()).mul(one_minus_a.clone()); // [1]
                        let mut a_parts: Vec<Tensor<1>> = Vec::with_capacity(3);
                        if lp > 0 {
                            a_parts.push(Tensor::<1>::zeros([lp], &self.device));
                        }
                        a_parts.push(d_alpha_lp);
                        let a_tail = total_alpha - (lp + 1);
                        if a_tail > 0 {
                            a_parts.push(Tensor::<1>::zeros([a_tail], &self.device));
                        }
                        let d_alpha_full = if a_parts.len() == 1 {
                            a_parts.pop().unwrap()
                        } else {
                            Tensor::cat(a_parts, 0)
                        };
                        self.add_gpu_grad("loop_cond.loop_alpha", d_alpha_full);

                        let de_part = d_blended.clone().mul(one_minus_a.reshape([1, 1, 1]));
                        d_entry_acc = Some(match d_entry_acc {
                            Some(acc) => acc.add(de_part),
                            None => de_part,
                        });
                        dx = d_blended.mul(a.reshape([1, 1, 1]));
                    }
                    self.maybe_flush_gpu_grads();
                    if profile {
                        sync_t3(&dx);
                        p_bwd_other_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                    }
                    continue;
                }

                // Fast path: Zero-Autodiff Fused FinalNorm Backward (native EX = compute_dtype!)
                if matches!(stage, Stage::FinalNorm) {
                    let [b_n, t_n, d_n] = saved.dims();
                    let w_norm = self.gpu_params["norm.weight"].clone();
                    let inv = match f_cache {
                        StageFusedCache::FinalNorm(i) => i,
                        _ => {
                            let (_, i) = fused_rmsnorm_fwd(
                                saved.clone().reshape([b_n * t_n, d_n]),
                                w_norm.clone(),
                                self.spec.rms_norm_eps,
                                DType::F32,
                            );
                            i
                        }
                    };
                    let (d_in_2d, dw_norm) = fused_rmsnorm_bwd(
                        dx.reshape([b_n * t_n, d_n]),
                        saved.reshape([b_n * t_n, d_n]),
                        inv,
                        w_norm,
                    );
                    self.add_gpu_grad("norm.weight", dw_norm);
                    dx = d_in_2d.reshape([b_n, t_n, d_n]);
                    self.maybe_flush_gpu_grads();
                    if profile {
                        sync_t3(&dx);
                        p_bwd_other_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                    }
                    continue;
                }

                let x_f32 = cast_to(saved, DType::F32);
                let x_leaf = x_f32.autodiff().require_grad();
                let params = self.stage_params(&stage.param_prefix(), true);

                let entry_leaf = entry_anchor_ref.clone().autodiff().require_grad();
                let engram_leaf = engram_ctx
                    .as_ref()
                    .map(|(_, _, t)| t.clone().autodiff().require_grad());
                let v0_leaf = match stage {
                    Stage::Block { accept_v_res: true, .. } => first_v0_inner
                        .clone()
                        .map(|v| cast_to(v, DType::F32).autodiff().require_grad()),
                    _ => None,
                };

                let (y, emitted_v0, _aux, _) = {
                    let cache = self.step_cache.as_ref().unwrap();
                    Self::run_stage(
                        &self.spec,
                        stage,
                        &params,
                        x_leaf.clone(),
                        v0_leaf.clone(),
                        &entry_leaf,
                        engram_leaf.as_ref(),
                        cache,
                        self.compute_dtype,
                        true,
                        ExecMode::TrainRecompute,
                        domain_targets,
                        router_bce_weight,
                    )
                };

                let dx_ad = dx.autodiff();
                let mut objective = y.mul(dx_ad).sum();
                if let Stage::Block { is_first_gqa: true, .. } = stage {
                    if let (Some(v0_out), Some(dv)) = (emitted_v0, d_v0_acc.take()) {
                        objective = objective.add(v0_out.mul(dv.autodiff()).sum());
                    }
                }

                let mut g = objective.backward();
                dx = x_leaf.grad_remove(&mut g).expect("stage d_x");

                if let Some(v_l) = v0_leaf {
                    if let Some(dv_part) = v_l.grad_remove(&mut g) {
                        d_v0_acc = Some(match d_v0_acc {
                            Some(acc) => acc.add(dv_part),
                            None => dv_part,
                        });
                    }
                }

                match stage {
                    Stage::LoopCond { loop_idx } if *loop_idx > 0 => {
                        if let Some(de_part) = entry_leaf.grad_remove(&mut g) {
                            d_entry_acc = Some(match d_entry_acc {
                                Some(acc) => acc.add(de_part),
                                None => de_part,
                            });
                        }
                    }
                    Stage::LoopCond { loop_idx: 0 } => {
                        if let Some(de) = d_entry_acc.take() {
                            dx = dx.add(de);
                        }
                    }
                    Stage::Engram => {
                        if let Some(eg_l) = engram_leaf {
                            if let Some(deg) = eg_l.grad_remove(&mut g) {
                                d_engram_gpu = Some(deg);
                            }
                        }
                    }
                    _ => {}
                }

                self.collect_stage_grads(params, &mut g);
                self.maybe_flush_gpu_grads();
                if profile {
                    sync_t3(&dx);
                    p_bwd_other_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                }
                if trace {
                    eprintln!("[trace] bwd(ckpt) stage {rev_i}: {:?} {:.1}ms", stage.param_prefix(), t_s.elapsed().as_secs_f64() * 1000.0);
                }
            }

            // 6. Zero-Autodiff In-Place Embedding backward directly onto GPU `gpu_grads[WTE]`!
            //    Skipped completely when WTE is frozen (`AnchorFreezePolicy::FullAnchor`).
            let t_eb = Instant::now();
            if !self.spec.is_param_frozen(WTE) {
                let d_emb_total = match d_emb_mtp {
                    Some(de_mtp) => dx.add(de_mtp),
                    None => dx,
                };
                let mut emb_bwd_done = false;
                if !self.gpu_grads_uninit.contains(WTE) {
                    if let Some(prev_wte) = self.gpu_grads.remove(WTE) {
                        match fused_embedding_bwd_add_f32(
                            prev_wte,
                            d_emb_total.clone().reshape([batch * seq_len, d]),
                            &inputs_flat,
                        ) {
                            Ok(updated) => {
                                self.gpu_grads.insert(WTE.to_owned(), updated);
                                emb_bwd_done = true;
                            }
                            Err(orig) => {
                                self.gpu_grads.insert(WTE.to_owned(), orig);
                            }
                        }
                    }
                }
                if !emb_bwd_done {
                    let wte_leaf = self.gpu_params[WTE].clone().autodiff().require_grad();
                    let mut emb_re =
                        embedding(wte_leaf.clone().reshape([self.spec.vocab_size, d]), ids_gpu);
                    if emb_re.dtype() != DType::F32 {
                        emb_re = emb_re.cast(DType::F32);
                    }
                    let mut g_emb = emb_re.mul(d_emb_total.autodiff()).sum().backward();
                    if let Some(dw_emb) = wte_leaf.grad_remove(&mut g_emb) {
                        self.add_gpu_grad(WTE, dw_emb);
                    }
                }
            }
            if profile {
                if let Some(w_g) = self.gpu_grads.get(WTE) {
                    let _ = download_f32(w_g.clone().narrow(0, 0, 1));
                }
                p_emb_bwd_ms = t_eb.elapsed().as_secs_f64() * 1000.0;
            }
        }

        if self.stream_grads_to_host {
            self.flush_gpu_grads_to_host();
        }

        // 5. Single unified end-of-step GPU->CPU Transaction (loss scalars + CPU-Engram gradient + optional preview logits)
        //    Eliminates mid-step pipeline stall completely!
        let t_eg = Instant::now();
        let engram_frozen = self.spec.is_param_frozen("engram.table.weight");
        let has_engram = !engram_frozen
            && matches!(
                (&engram_ctx, &d_engram_gpu, &self.engram_table),
                (Some(_), Some(_), Some(_))
            );
        let (total_loss, next_token_ce, mtp_ce) = if has_engram || preview_pending.is_some() {
            let mut tx = Transaction::default().register(scalars_gpu);
            if has_engram {
                if let Some(deg_gpu) = d_engram_gpu.take() {
                    tx = tx.register(deg_gpu);
                }
            }
            let preview_items = if let Some((items, logits_gpu)) = preview_pending {
                tx = tx.register(logits_gpu);
                Some(items)
            } else {
                None
            };
            let datas = tx.execute();
            let scalars: Vec<f32> = datas[0].try_to_vec::<f32>().unwrap_or_else(|_| vec![0.0; 3]);
            let mut next_idx = 1usize;
            if has_engram {
                if let (Some((h2, h3, _)), Some(tbl)) = (engram_ctx, self.engram_table.as_mut()) {
                    tbl.scatter_grad_data(&h2, &h3, &datas[next_idx]);
                }
                next_idx += 1;
            }
            if let Some(items) = preview_items {
                let logits_f32: Vec<f32> = datas[next_idx].try_to_vec::<f32>().unwrap_or_default();
                self.last_preview_cards = decode_preview_cards(
                    &items,
                    &logits_f32,
                    self.spec.vocab_size,
                    &inputs_flat,
                    &targets_flat,
                    seq_len,
                );
            }
            (scalars[0], scalars[1], scalars[2])
        } else {
            let scalars = download_f32(scalars_gpu);
            (scalars[0], scalars[1], scalars[2])
        };
        if profile {
            let p_engram_host_ms = t_eg.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[profile] fwd(gqa={p_fwd_gqa_ms:.1} dn={p_fwd_dn_ms:.1} oth={p_fwd_other_ms:.1}) heads={p_heads_ms:.1} bwd(gqa={p_bwd_gqa_ms:.1} dn={p_bwd_dn_ms:.1} oth={p_bwd_other_ms:.1} emb={p_emb_bwd_ms:.1}) engram_host={p_engram_host_ms:.1} sum={:.1}ms",
                p_fwd_gqa_ms + p_fwd_dn_ms + p_fwd_other_ms + p_heads_ms + p_bwd_gqa_ms + p_bwd_dn_ms + p_bwd_other_ms + p_emb_bwd_ms + p_engram_host_ms
            );
        }

        let backward_ms = t_bwd.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok(MicroStepReport {
            total_loss: total_loss + total_aux_loss,
            next_token_ce,
            mtp_ce,
            aux_loss: total_aux_loss,
            tokens: batch * seq_len,
            forward_ms,
            backward_ms,
            total_ms,
        })
    }
}

impl ComputeEngine for BurnComputeEngine {
    fn capabilities(&self) -> &EngineCapabilities {
        &self.caps
    }

    fn budget_plan(&self) -> &VramBudgetPlan {
        &self.budget
    }

    fn self_check(&self) -> Result<()> {
        // Verify GPU matmul against CPU reference in active compute precision
        let (m, k, n) = (32, 64, 32);
        let a_cpu: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
        let b_cpu: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.017).cos()).collect();
        let mut ref_c = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f32;
                for p in 0..k {
                    acc += a_cpu[r * k + p] * b_cpu[p * n + c];
                }
                ref_c[r * n + c] = acc;
            }
        }
        let a = Tensor::<2>::from_data(TensorData::new(a_cpu, [m, k]), &self.device)
            .cast(self.compute_dtype);
        let b = Tensor::<2>::from_data(TensorData::new(b_cpu, [k, n]), &self.device)
            .cast(self.compute_dtype);
        let got = download_f32(crate::kernels::native_blas::fast_matmul_2d(a, b));
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for (x, y) in got.iter().zip(ref_c.iter()) {
            err_sq += f64::from(x - y).powi(2);
            ref_sq += f64::from(*y).powi(2);
        }
        let rel = (err_sq / ref_sq.max(1e-12)).sqrt();
        let tol = match self.caps.active_precision {
            PrecisionMode::Bf16 => 2e-2,
            PrecisionMode::F16 => 5e-3,
            PrecisionMode::F32 | PrecisionMode::Auto => 1e-4,
        };
        if !rel.is_finite() || rel > tol {
            bail!("GPU self-check failed: GEMM rel_l2={rel:.6} > tol={tol:.6}");
        }
        Ok(())
    }

    fn forward_backward_microbatch(
        &mut self,
        tokens: &[i64],
        batch: usize,
        seq_len: usize,
    ) -> Result<MicroStepReport> {
        self.forward_backward_microbatch_with_domain_targets(tokens, batch, seq_len, None, 0.0)
    }

    fn optimizer_step(&mut self, grad_scale: f32) -> Result<OptimizerStepReport> {
        let forced_test_overflow = self.grad_scaler.take_forced_test_overflow();
        // Fast path: 100% GPU-resident Fused CubeCL FP32 AdamW (zero PCIe grad/weight round-trip!)
        if let Some(mut g_opt) = self.gpu_optim.take() {
            self.unpack_packed_gpu_grads();
            let eff_scale = grad_scale / self.grad_scaler.scale();
            let t_opt = Instant::now();
            let (grad_norm, gpu_non_finite) = g_opt.grad_norm_and_finite(&self.gpu_grads, eff_scale);
            let engram_non_finite = self
                .engram_table
                .as_ref()
                .is_some_and(|tbl| tbl.has_non_finite_grads());

            if gpu_non_finite || engram_non_finite || forced_test_overflow {
                self.gpu_grads.clear();
                self.gpu_grads_uninit.clear();
                self.pending_gpu_grad_bytes = 0;
                if let Some(tbl) = self.engram_table.as_mut() {
                    tbl.zero_grads();
                }
                let step = g_opt.step_count;
                self.gpu_optim = Some(g_opt);
                let new_scale = self.grad_scaler.update(true);
                return Ok(OptimizerStepReport {
                    step,
                    grad_norm: f64::NAN,
                    grad_scale: new_scale,
                    skipped_overflow: true,
                    host_optim_ms: 0.0,
                    weight_sync_ms: 0.0,
                });
            }

            // Drop packed views first so every weight tensor in `gpu_params` has refcount == 1!
            self.gpu_params.retain(|k, _| !k.contains(".__packed_"));
            let emb_proj = if self.emb_shared_beta < 1.0 {
                Some((self.spec.vocab_size, self.spec.hidden_size, self.emb_shared_beta))
            } else {
                None
            };
            g_opt.step(
                &mut self.gpu_grads,
                &mut self.gpu_params,
                eff_scale,
                grad_norm,
                emb_proj,
            );
            self.pending_gpu_grad_bytes = 0;

            let step = g_opt.step_count;
            let cfg = g_opt.config;
            self.gpu_optim = Some(g_opt);

            if !self.spec.is_param_frozen("engram.table.weight") {
                if let Some(tbl) = self.engram_table.as_mut() {
                    tbl.apply_sparse_adamw(step, cfg.engram_lr, cfg.beta1, cfg.beta2, cfg.eps, eff_scale);
                }
            }

            let t_pack = Instant::now();
            Self::pack_block_projections(&self.spec, &mut self.gpu_params);
            // 1-scalar sync so reported timing reflects actual GPU completion!
            if let Some(wte) = self.gpu_params.get(WTE) {
                let _ = download_f32(wte.clone().narrow(0, 0, 1));
            }
            let total_opt_ms = t_opt.elapsed().as_secs_f64() * 1000.0;
            let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
            let new_scale = self.grad_scaler.update(false);

            return Ok(OptimizerStepReport {
                step,
                grad_norm,
                grad_scale: new_scale,
                skipped_overflow: false,
                host_optim_ms: (total_opt_ms - pack_ms).max(0.0),
                weight_sync_ms: pack_ms,
            });
        }

        // 8 GB VRAM / CPU path: Fused Rayon-parallel HostAdamW + pipelined H2D weight upload.
        // Start wall-clock timer BEFORE D2H flush so `host_optim_ms + weight_sync_ms` reports the
        // complete true optimizer stall (flush + norm/non-finite + AdamW + WTE proj + Engram + H2D).
        let t_host = Instant::now();

        // 1. Download any remaining GPU-resident grads ONCE per optimizer step
        self.flush_gpu_grads_to_host();

        // 2. Fused non-finite guard + global L2 norm + parallel FP32 AdamW + L1-hot WTE projection
        let engram_non_finite = self
            .engram_table
            .as_ref()
            .is_some_and(|tbl| tbl.has_non_finite_grads());
        let eff_scale = grad_scale / self.grad_scaler.scale();
        let emb_proj = if self.emb_shared_beta < 1.0 {
            Some((
                self.spec.vocab_size,
                self.spec.hidden_size,
                self.emb_shared_beta,
            ))
        } else {
            None
        };
        let (grad_norm, skipped_non_finite, _core_step_ms) =
            self.host_optim.step_checked(
                eff_scale,
                emb_proj,
                engram_non_finite || forced_test_overflow,
            );

        if skipped_non_finite {
            if let Some(tbl) = self.engram_table.as_mut() {
                tbl.zero_grads();
            }
            let new_scale = self.grad_scaler.update(true);
            return Ok(OptimizerStepReport {
                step: self.host_optim.step_count,
                grad_norm: f64::NAN,
                grad_scale: new_scale,
                skipped_overflow: true,
                host_optim_ms: t_host.elapsed().as_secs_f64() * 1000.0,
                weight_sync_ms: 0.0,
            });
        }

        // 3. Sparse Engram AdamW on CPU (skipped when Host Engram is frozen under FullAnchor!)
        if !self.spec.is_param_frozen("engram.table.weight") {
            if let Some(tbl) = self.engram_table.as_mut() {
                let cfg = self.host_optim.config;
                tbl.apply_sparse_adamw(
                    self.host_optim.step_count,
                    cfg.engram_lr,
                    cfg.beta1,
                    cfg.beta2,
                    cfg.eps,
                    eff_scale,
                );
            }
        }
        let host_optim_ms = t_host.elapsed().as_secs_f64() * 1000.0;

        // 4. Pipelined FP32->BF16/F16 staging & H2D upload back to GPU
        let t_sync = Instant::now();
        Self::upload_host_weights_packed_slabs(
            &self.spec,
            &self.host_optim,
            &self.is_1d_control,
            &self.device,
            self.compute_dtype,
            &mut self.gpu_params,
            false,
        );
        let weight_sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;

        // Non-frozen grads were already zeroed in-place inside `HostAdamW::step_checked` while hot in L1.
        let new_scale = self.grad_scaler.update(false);

        Ok(OptimizerStepReport {
            step: self.host_optim.step_count,
            grad_norm,
            grad_scale: new_scale,
            skipped_overflow: false,
            host_optim_ms,
            weight_sync_ms,
        })
    }

    fn zero_grads(&mut self) {
        if !self.stream_grads_to_host && !self.caps.backend.contains("cpu") {
            // Retain persistent 2D GPU gradient slabs in-place and mark them uninitialized so the
            // next microbatch overwrites them directly via `beta = 0.0` (0 dealloc/realloc churn,
            // prevents +1.1 GiB CubeCL PoolArena fragmentation spikes on `zero_grads()`!).
            let is_1d_map = &self.is_1d_control;
            let mut retained_bytes = 0usize;
            self.gpu_grads_uninit.clear();
            self.gpu_grads.retain(|name, t| {
                let len = t.dims()[0];
                let is_1d = !name.contains(".__packed_")
                    && is_1d_map.get(name).copied().unwrap_or(false);
                if len >= 4096 && !is_1d {
                    retained_bytes += len * t.dtype().size();
                    true
                } else {
                    false
                }
            });
            for name in self.gpu_grads.keys() {
                self.gpu_grads_uninit.insert(name.clone());
            }
            self.pending_gpu_grad_bytes = retained_bytes;
        } else {
            self.gpu_grads.clear();
            self.gpu_grads_uninit.clear();
            self.pending_gpu_grad_bytes = 0;
        }
        self.host_optim.zero_grads();
        if let Some(tbl) = self.engram_table.as_mut() {
            tbl.zero_grads();
        }
    }

    fn export_master_weights(&self) -> BTreeMap<String, Vec<f32>> {
        let mut out = if let Some(g_opt) = &self.gpu_optim {
            g_opt.export_master_weights(&self.gpu_params)
        } else {
            let mut m = BTreeMap::new();
            for (name, slot) in &self.host_optim.slots {
                m.insert(name.clone(), slot.master.clone());
            }
            m
        };
        if let Some(tbl) = &self.engram_table {
            out.insert("engram.table.weight".into(), tbl.weights.clone());
        }
        out
    }
}

fn decode_preview_cards(
    items: &[(usize, usize)],
    logits_f32: &[f32],
    vocab_size: usize,
    inputs_flat: &[i64],
    targets_flat: &[i64],
    seq_len: usize,
) -> Vec<PreviewCard> {
    if vocab_size == 0 || logits_f32.len() < items.len().saturating_mul(vocab_size) {
        return Vec::new();
    }
    let mut cards = Vec::with_capacity(items.len());
    for (i, &(b, p)) in items.iter().enumerate() {
        let row = &logits_f32[i * vocab_size..(i + 1) * vocab_size];
        let (mut pred, mut top) = (0usize, f32::NEG_INFINITY);
        for (j, &val) in row.iter().enumerate() {
            if val.is_finite() && val > top {
                top = val;
                pred = j;
            }
        }
        let prob = if top.is_finite() {
            let sum: f32 = row
                .iter()
                .map(|&val| if val.is_finite() { (val - top).exp() } else { 0.0 })
                .sum();
            if sum.is_finite() && sum > 0.0 {
                1.0 / sum
            } else {
                0.0
            }
        } else {
            0.0
        };
        let start = p.saturating_sub(9);
        let base = b * seq_len;
        let context_ids: Vec<u32> = inputs_flat[base + start..=base + p]
            .iter()
            .map(|&id| id.clamp(0, i64::from(u32::MAX)) as u32)
            .collect();
        let target_id = targets_flat[base + p].clamp(0, i64::from(u32::MAX)) as u32;
        cards.push(PreviewCard {
            context_ids,
            target_id,
            pred_id: pred as u32,
            prob,
        });
    }
    cards
}

#[cfg(test)]
mod preview_tests {
    use super::*;

    #[test]
    fn preview_cards_capture_valid_predictions_on_cpu() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let batch = 2usize;
        let seq = 96usize;
        let mut engine = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            batch,
            seq,
            42,
        )
        .expect("init tiny CPU engine");
        let vocab = spec.vocab_size as i64;
        let tokens: Vec<i64> = (0..(batch * (seq + 1)))
            .map(|i| ((i * 17 + 3) as i64) % vocab)
            .collect();

        engine.set_capture_preview(true);
        let rep = engine
            .forward_backward_microbatch(&tokens, batch, seq)
            .expect("fwd+bwd with preview");
        assert!(rep.total_loss.is_finite());
        let cards = engine.take_preview_cards();
        // batch=2 gives (0,79),(1,79) plus offsets 24,48,72 -> 5 cards (all p >= 9)
        assert_eq!(cards.len(), 5);
        for c in &cards {
            assert_eq!(c.context_ids.len(), 10);
            assert!((c.pred_id as usize) < spec.vocab_size);
            assert!((c.target_id as usize) < spec.vocab_size);
            assert!(c.prob.is_finite() && c.prob > 0.0 && c.prob <= 1.0);
        }
        // Second take is empty; disabling capture produces no cards.
        assert!(engine.take_preview_cards().is_empty());
        engine.set_capture_preview(false);
        engine.zero_grads();
        engine
            .forward_backward_microbatch(&tokens, batch, seq)
            .expect("fwd+bwd without preview");
        assert!(engine.take_preview_cards().is_empty());
    }

    #[test]
    fn high_vram_policy_plans_8gb_to_32gb_cleanly() {
        let spec = ModelSpec::crowd_v1_7();
        let core_params = spec.core_param_count();
        let make_caps = |backend: &str, prec: PrecisionMode| EngineCapabilities {
            backend: backend.to_string(),
            device_name: "Test GPU".to_string(),
            supports_bf16: prec == PrecisionMode::Bf16,
            supports_f16: true,
            active_precision: prec,
            vram_budget_bytes: None,
        };
        let eval = |vram_gib: f64, backend: &str, prec: PrecisionMode| {
            let vlim = (vram_gib * (1024.0 * 1024.0 * 1024.0)) as u64;
            let budget = VramBudgetPlanner::plan(&spec, vlim, prec, 2, 4096);
            BurnComputeEngine::plan_high_vram_policy(
                &spec,
                &make_caps(backend, prec),
                &budget,
                core_params,
            )
        };

        // 6 GB BF16 floor -> HostAdamW, 0 cached blocks, compress=false
        let (m6, c6, comp6, _) = eval(5.50, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m6, None);
        assert_eq!(c6, 0);
        assert!(!comp6);

        // 8 GB FP16 -> HostAdamW, 0 cached blocks
        let (m8_f16, c8_f16, comp8_f16, _) = eval(7.50, "burn-vulkan:0", PrecisionMode::F16);
        assert_eq!(m8_f16, None);
        assert_eq!(c8_f16, 0);
        assert!(!comp8_f16);

        // 8 GB BF16 Windows (7.00 GiB after 1.0 GiB WDDM reserve) -> HostAdamW (avoids WDDM spill!)
        let (m8_win, c8_win, comp8_win, _) = eval(7.00, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m8_win, None);
        assert_eq!(c8_win, 0);
        assert!(!comp8_win);

        // 8 GB BF16 Linux (7.50 GiB after 512 MiB reserve) -> Bf16Residual8Bit GPU AdamW (0 cached blocks)
        let (m8_lin, c8_lin, comp8_lin, _) = eval(7.50, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m8_lin, Some(GpuAdamWMode::Bf16Residual8Bit));
        assert_eq!(c8_lin, 0);
        assert!(!comp8_lin);

        // 12 GB BF16 Windows (10.50 GiB) -> B=1 + Bf16Residual8Bit + safe uncompressed blocks (~6/28)
        let (m12_win, c12_win, comp12_win, _) = eval(10.50, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m12_win, Some(GpuAdamWMode::Bf16Residual8Bit));
        assert!(!comp12_win, "12 GB Windows should skip INT8 overhead when gain < 3 blocks");
        assert!((5..=10).contains(&c12_win), "expected safe 5-10 cached blocks on 12 GB Win, got {c12_win}");

        // 12 GB BF16 Linux (11.50 GiB) -> B=1 + Bf16Residual8Bit + INT8 compression (~12/28 blocks)
        let (m12_lin, c12_lin, comp12_lin, _) = eval(11.50, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m12_lin, Some(GpuAdamWMode::Bf16Residual8Bit));
        assert!(comp12_lin);
        assert!((10..=16).contains(&c12_lin), "expected safe 10-16 cached blocks on 12 GB Linux, got {c12_lin}");

        // 16 GB RTX 5080 Windows (14.42 GiB after 1.5 GiB WDDM reserve) -> B=1 + FP32 grads + Bf16Residual8Bit
        // + 16/28 compressed blocks (~13.3/15.6 GiB dedicated = +2.3 GiB WDDM safety margin, zero spill!)
        let (m16_win, c16_win, comp16_win, _) = eval(14.42, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m16_win, Some(GpuAdamWMode::Bf16Residual8Bit));
        assert!(comp16_win);
        assert!((14..=18).contains(&c16_win), "expected WDDM-safe 14-18 cached blocks on 16 GB Win, got {c16_win}");

        // 16 GB Linux (15.42 GiB) -> B=1 + FP32 grads + Bf16Residual8Bit + 20/28 compressed blocks
        let (m16_lin, c16_lin, comp16_lin, _) = eval(15.42, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m16_lin, Some(GpuAdamWMode::Bf16Residual8Bit));
        assert!(comp16_lin);
        assert!((18..=22).contains(&c16_lin), "expected safe 18-22 cached blocks on 16 GB Linux, got {c16_lin}");

        // 24 GB GPU (RTX 3090/4090, 22.50 GiB Win / 23.50 GiB Lin) -> B=2 + FP32 GPU AdamW + 12–15/28 blocks (zero spill!)
        let (m24, c24, comp24, _) = eval(23.50, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m24, Some(GpuAdamWMode::Fp32));
        assert!(comp24);
        assert!((12..=18).contains(&c24), "expected safe 12-18 cached blocks on 24 GB B=2, got {c24}");

        // 32 GB R9700 / RTX 5090 -> B=2 + FP32 GPU AdamW + full 28/28 cached blocks with >=3 GiB safety margin
        let (m32, c32, comp32, save_act32) = eval(31.36, "burn-rocm:0", PrecisionMode::Bf16);
        assert_eq!(m32, Some(GpuAdamWMode::Fp32));
        assert_eq!(c32, spec.effective_layers());
        assert!(comp32);
        assert!(!save_act32);

        // 96 GB PRO 6000 -> B=2 + FP32 GPU AdamW + full 28/28 UNCOMPRESSED + save_ffn_act=true
        let (m96, c96, comp96, save_act96) = eval(95.50, "burn-cuda:0", PrecisionMode::Bf16);
        assert_eq!(m96, Some(GpuAdamWMode::Fp32));
        assert_eq!(c96, spec.effective_layers());
        assert!(!comp96);
        assert!(save_act96);
    }

    #[test]
    fn compressed_saved_activations_match_exact_training_step_on_tiny_v17() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let batch = 2usize;
        let seq = 64usize;
        let mut eng_exact = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            batch,
            seq,
            77,
        )
        .expect("init exact engine");
        let mut eng_comp = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            batch,
            seq,
            77,
        )
        .expect("init compressed engine");

        eng_exact.max_cached_fused_blocks = spec.effective_layers();
        eng_exact.compress_saved_acts = false;
        eng_comp.max_cached_fused_blocks = spec.effective_layers();
        eng_comp.compress_saved_acts = true;
        eng_comp.save_ffn_act = false;

        let init = eng_exact.export_master_weights();
        let vocab = spec.vocab_size as i64;
        let tokens: Vec<i64> = (0..(batch * (seq + 1)))
            .map(|i| ((i * 29 + 5) as i64) % vocab)
            .collect();

        let r_exact = eng_exact
            .forward_backward_microbatch(&tokens, batch, seq)
            .expect("exact fwd+bwd");
        let r_comp = eng_comp
            .forward_backward_microbatch(&tokens, batch, seq)
            .expect("comp fwd+bwd");
        assert!(
            (r_exact.total_loss - r_comp.total_loss).abs() < 1e-5,
            "forward loss must be identical: exact={} comp={}",
            r_exact.total_loss,
            r_comp.total_loss
        );

        // Verify raw backward gradient cosine BEFORE AdamW step-1 sign amplification (`> 0.9995`!)
        eng_exact.flush_gpu_grads_to_host();
        eng_comp.flush_gpu_grads_to_host();
        let (mut g_dot, mut g_na, mut g_nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (name, s_ex) in &eng_exact.host_optim.slots {
            let s_co = &eng_comp.host_optim.slots[name];
            for (&ge, &gc) in s_ex.grad.iter().zip(s_co.grad.iter()) {
                let (fe, fc) = (f64::from(ge), f64::from(gc));
                g_dot += fe * fc;
                g_na += fe * fe;
                g_nb += fc * fc;
            }
        }
        let g_cos = g_dot / (g_na.sqrt() * g_nb.sqrt() + 1e-18);
        assert!(
            g_cos > 0.9995,
            "compressed saved-activation raw gradient cosine too low: g_cos={g_cos:.6}"
        );

        // Run 4 full optimizer steps and verify cumulative weight-delta cosine (`> 0.998`!)
        for step_i in 0..4usize {
            if step_i > 0 {
                let step_tokens: Vec<i64> = (0..(batch * (seq + 1)))
                    .map(|i| ((i * 29 + step_i * 53 + 5) as i64) % vocab)
                    .collect();
                eng_exact
                    .forward_backward_microbatch(&step_tokens, batch, seq)
                    .expect("exact fwd+bwd");
                eng_comp
                    .forward_backward_microbatch(&step_tokens, batch, seq)
                    .expect("comp fwd+bwd");
            }
            let o_exact = eng_exact.optimizer_step(1.0).expect("exact optim");
            let o_comp = eng_comp.optimizer_step(1.0).expect("comp optim");
            assert!(!o_exact.skipped_overflow && !o_comp.skipped_overflow);
        }

        let w_exact = eng_exact.export_master_weights();
        let w_comp = eng_comp.export_master_weights();
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (name, w0) in &init {
            let we = &w_exact[name];
            let wc = &w_comp[name];
            for ((&a0, &ae), &ac) in w0.iter().zip(we.iter()).zip(wc.iter()) {
                let de = f64::from(ae - a0);
                let dc = f64::from(ac - a0);
                dot += de * dc;
                na += de * de;
                nb += dc * dc;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-18);
        assert!(
            cos > 0.998,
            "compressed saved-activation 4-step weight delta cosine too low: cos={cos:.6} (raw grad cos={g_cos:.6})"
        );
    }

    #[test]
    fn b1_microbatch_split_matches_b2_gradients_and_loss_on_tiny_v17() {
        let spec = ModelSpec::tiny_v1_7_oracle();
        let seq = 64usize;
        let mut eng_b2 = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            2,
            seq,
            99,
        )
        .expect("init b2 engine");
        let mut eng_b1 = BurnComputeEngine::new(
            spec.clone(),
            BackendChoice::Cpu,
            PrecisionMode::F32,
            2 * 1024 * 1024 * 1024,
            1,
            seq,
            99,
        )
        .expect("init b1 engine");

        let init = eng_b2.export_master_weights();
        let vocab = spec.vocab_size as i64;
        let row_len = seq + 1;
        let tokens_b2: Vec<i64> = (0..(2 * row_len))
            .map(|i| ((i * 31 + 7) as i64) % vocab)
            .collect();

        let r_b2 = eng_b2
            .forward_backward_microbatch(&tokens_b2, 2, seq)
            .expect("b2 fwd+bwd");
        let r_b1_a = eng_b1
            .forward_backward_microbatch(&tokens_b2[..row_len], 1, seq)
            .expect("b1a fwd+bwd");
        let r_b1_b = eng_b1
            .forward_backward_microbatch(&tokens_b2[row_len..], 1, seq)
            .expect("b1b fwd+bwd");

        let loss_b1_avg = 0.5 * (r_b1_a.total_loss + r_b1_b.total_loss);
        assert!(
            (r_b2.total_loss - loss_b1_avg).abs() < 1e-5,
            "B=2 vs 2xB=1 loss mismatch: b2={} b1_avg={loss_b1_avg}",
            r_b2.total_loss
        );

        let o_b2 = eng_b2.optimizer_step(1.0).expect("b2 optim");
        let o_b1 = eng_b1.optimizer_step(0.5).expect("b1 optim");
        assert!(!o_b2.skipped_overflow && !o_b1.skipped_overflow);

        let w_b2 = eng_b2.export_master_weights();
        let w_b1 = eng_b1.export_master_weights();
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (name, w0) in &init {
            let wb2 = &w_b2[name];
            let wb1 = &w_b1[name];
            for ((&a0, &a2), &a1) in w0.iter().zip(wb2.iter()).zip(wb1.iter()) {
                let d2 = f64::from(a2 - a0);
                let d1 = f64::from(a1 - a0);
                dot += d2 * d1;
                na += d2 * d2;
                nb += d1 * d1;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-18);
        assert!(
            cos > 0.9999,
            "B=2 vs 2xB=1 weight delta cosine too low: cos={cos:.6}"
        );
    }
}
