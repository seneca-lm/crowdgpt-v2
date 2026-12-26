use crate::backend::{burn_dtype, open_device};
use crate::cache::{StepCache, download_f32, upload_f32_1d, upload_ids_2d};
use crate::deltanet::gated_deltanet_forward;
use crate::engram::HostEngramTable;
use crate::kernels::fused_attn::{FlashAttnSaved, fused_flash_attn_bwd, fused_flash_attn_fwd};
use crate::kernels::fused_block_ops::{
    cast_to, fused_interleaved_rope, fused_rmsnorm_bwd, fused_rmsnorm_fwd, fused_swiglu_bwd,
    fused_swiglu_fwd, linear_2d_bwd, linear_2d_fwd,
};
use crate::kernels::fused_ce::fused_chunk_ce_fwd_bwd;
use crate::kernels::fused_deltanet::{
    DeltaNetSaved, fused_chunkwise_wy_bwd, fused_chunkwise_wy_fwd,
};
use crate::moe::{MoeSaved, moe_ffn_bwd, moe_ffn_fwd};
use crate::ops::{apply_rope_cached, causal_attention_cached, proj_mixed, rms_norm, swiglu_ffn};
use crate::safetensors_io::{
    SaveDType, load_hf_checkpoint, load_v17_flat_blobs, save_hf_checkpoint,
};
use crate::weights::{init_deterministic, parameter_layout};
use anyhow::{Context, Result, bail};
use burn::tensor::{
    DType, Device, Gradients, Tensor, TensorData, Transaction,
    activation::sigmoid,
    module::embedding,
};
use cg_engine::{
    BackendChoice, ComputeEngine, EngineCapabilities, GradScaler, HostAdamW, HostAdamWConfig,
    MicroStepReport, OptimizerStepReport, PackedGradDType, PrecisionMode, VramBudgetPlan,
    VramBudgetPlanner,
};
use cg_proto::{BlockSection, ModelSpec, MoeMode};
use std::collections::BTreeMap;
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
    /// Rayon-parallel FP32 Master + AdamW in Host RAM.
    host_optim: HostAdamW,
    /// Optional CPU-offloaded Engram lexical table.
    engram_table: Option<HostEngramTable>,
    /// Number of initial stages (0..=stages.len()) that use block-level activation checkpointing.
    /// `stages.len()` = full 8 GB floor checkpointing; `0` = zero recomputation (high-VRAM tier).
    ckpt_stages: usize,
    /// When true (auto-enabled on >= 12 GB VRAM when not grad-streaming), caches compact
    /// `DeltaNetSaved` + `FlashAttnSaved` from forward so backward skips recomputation.
    cache_fused_states: bool,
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
}

struct FfnSaved {
    h_c: Tensor<2>,
    z2_c: Tensor<2>,
    inv2: Tensor<1>,
    anchor: Option<(Tensor<2>, Tensor<2>, Tensor<2>)>,
    moe: Option<MoeSaved>,
}

struct GqaBlockSaved {
    z1_c: Tensor<2>,
    inv1: Tensor<1>,
    q_raw_c: Option<Tensor<3>>,
    q_inv: Option<Tensor<1>>,
    k_raw_c: Option<Tensor<3>>,
    k_inv: Option<Tensor<1>>,
    v_raw_c: Option<Tensor<3>>,
    a_flat_c: Tensor<2>,
    attn: FlashAttnSaved,
    ffn: FfnSaved,
}

struct DeltaNetBlockSaved {
    z1_c: Tensor<2>,
    inv1: Tensor<1>,
    q_raw_c: Tensor<3>,
    q_inv: Tensor<3>,
    k_raw_c: Tensor<3>,
    k_inv: Tensor<3>,
    g_raw_c: Tensor<3>,
    g_sig_c: Tensor<3>,
    sig_a: Tensor<3>,
    beta: Tensor<3>,
    y_c: Tensor<3>,
    y_norm_c: Tensor<3>,
    o_inv: Tensor<1>,
    normed_2d_c: Tensor<2>,
    dn: DeltaNetSaved,
    ffn: FfnSaved,
}

enum StageFusedCache {
    None,
    DeltaNet(Box<DeltaNetBlockSaved>),
    Gqa(Box<GqaBlockSaved>),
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
        let mut core = BTreeMap::new();
        for (name, slot) in &self.host_optim.slots {
            core.insert(name.clone(), slot.master.clone());
        }
        let engram = self.engram_table.as_ref().map(|t| t.weights.as_slice());
        save_hf_checkpoint(dir, &self.spec, &core, engram, dtype, keep_controls_f32)
    }

    pub fn from_weights(
        spec: ModelSpec,
        device: Device,
        caps: EngineCapabilities,
        budget: VramBudgetPlan,
        core_weights: BTreeMap<String, Vec<f32>>,
        engram_weights: Option<Vec<f32>>,
    ) -> Result<Self> {
        let compute_dtype = burn_dtype(caps.active_precision);
        // When host-gradient streaming is active, keep 2D stage grads in `compute_dtype` (F16/BF16),
        // matching the exact dtype already emitted by `linear_2d_bwd`: 2x less GPU staging VRAM,
        // 2x less PCIe bandwidth, zero GPU F16->F32 cast, and immediate accumulation into FP32 on CPU!
        // When unstreamed, keep BF16 grads on tight <=10GB budgets and FP32 otherwise.
        let grad_dtype = if budget.stream_grads_to_host {
            compute_dtype
        } else if compute_dtype == DType::BF16
            && budget.vram_limit_bytes <= 10 * 1024 * 1024 * 1024
        {
            DType::BF16
        } else {
            DType::F32
        };

        let layout = parameter_layout(&spec);
        let mut is_1d_control = BTreeMap::new();
        let mut gpu_params = BTreeMap::new();
        let mut host_optim = HostAdamW::new(HostAdamWConfig::default());

        let freeze_anchor = spec
            .moe
            .as_ref()
            .is_some_and(|m| m.mode == MoeMode::FrozenAnchorDelta && m.freeze_anchor);

        for (name, numel, is_1d) in layout {
            let values = core_weights
                .get(&name)
                .with_context(|| format!("missing weight tensor '{name}'"))?;
            if values.len() != numel {
                bail!("weight '{name}' has {} elements, expected {numel}", values.len());
            }
            let target_dtype = if is_1d { DType::F32 } else { compute_dtype };
            gpu_params.insert(name.clone(), upload_f32_1d(values, &device, target_dtype));
            is_1d_control.insert(name.clone(), is_1d);
            host_optim.register(name.clone(), values.clone());
            if freeze_anchor
                && !name.contains(".moe.")
                && (name.ends_with(".gate_proj.weight")
                    || name.ends_with(".up_proj.weight")
                    || name.ends_with(".down_proj.weight"))
            {
                host_optim.set_frozen(&name, true);
            }
        }

        let engram_table = match (&spec.engram, engram_weights) {
            (Some(eg), Some(w)) => Some(HostEngramTable::new(eg.buckets, eg.dim, w)),
            _ => None,
        };

        let stages = build_stages(&spec);
        let ckpt_stages = stages.len();
        let stream_grads_to_host = budget.stream_grads_to_host;
        let cache_fused_states =
            budget.vram_limit_bytes >= 12 * 1024 * 1024 * 1024 && !stream_grads_to_host;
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
            host_optim,
            engram_table,
            ckpt_stages,
            cache_fused_states,
            stream_grads_to_host,
            pending_gpu_grad_bytes: 0,
            stream_flush_threshold_bytes: 384 * 1024 * 1024,
            step_cache,
            grad_scaler: GradScaler::disabled(),
        })
    }

    pub fn set_stream_grads_to_host(&mut self, enable: bool) {
        self.stream_grads_to_host = enable;
        if enable {
            self.cache_fused_states = false;
            self.grad_dtype = self.compute_dtype;
        }
    }

    pub fn set_stream_flush_threshold_bytes(&mut self, bytes: usize) {
        self.stream_flush_threshold_bytes = bytes.max(1);
    }

    pub fn gpu_grads_is_empty(&self) -> bool {
        self.gpu_grads.is_empty()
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

    /// Flushes all currently resident GPU gradient buffers into FP32 `host_optim` in bounded
    /// Burn `Transaction` batches (<= 512 MiB per GPU sync, zero `Tensor::cat` copies, native
    /// F16/BF16/F32 PCIe transfer, rayon-parallel in-place CPU decode + accumulate) and drops
    /// GPU tensor handles immediately so CubeCL reuses the memory slabs.
    fn flush_gpu_grads_to_host(&mut self) {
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
            let items: Vec<(&str, PackedGradDType, &[u8])> = names
                .iter()
                .zip(datas.iter())
                .map(|(n, d)| {
                    let kind = match d.dtype() {
                        DType::F32 => PackedGradDType::F32,
                        DType::F16 => PackedGradDType::F16,
                        DType::BF16 => PackedGradDType::Bf16,
                        other => panic!("unsupported gradient dtype in flush: {other:?}"),
                    };
                    (n.as_str(), kind, d.bytes().as_ref())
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

    /// Injects a synthetic gradient into `gpu_grads` (used by unit/integration tests to verify
    /// `GradScaler` overflow detection and rollback deterministically).
    pub fn inject_gpu_grad(&mut self, name: &str, values: &[f32]) {
        let g = upload_f32_1d(values, &self.device, DType::F32);
        self.add_gpu_grad(name, g);
    }

    /// Replaces master + GPU weights in-place and resets optimizer moments (reuses compiled GPU
    /// kernels across rounds, Layer-2 Canary probes, and Layer-3 Spot-Audits with zero overhead!).
    pub fn reload_weights(&mut self, weights: &BTreeMap<String, Vec<f32>>) -> Result<()> {
        self.gpu_grads.clear();
        self.pending_gpu_grad_bytes = 0;
        for (name, slot) in self.host_optim.slots.iter_mut() {
            let src = weights
                .get(name)
                .with_context(|| format!("missing weight '{name}' in reload_weights"))?;
            if src.len() != slot.master.len() {
                bail!(
                    "reload_weights shape mismatch on '{name}': {} vs {}",
                    src.len(),
                    slot.master.len()
                );
            }
            slot.master.copy_from_slice(src);
            slot.m.fill(0.0);
            slot.v.fill(0.0);
            slot.grad.fill(0.0);

            let is_1d = self.is_1d_control.get(name).copied().unwrap_or(true);
            let target_dtype = if is_1d { DType::F32 } else { self.compute_dtype };
            self.gpu_params.remove(name);
            self.gpu_params.insert(
                name.clone(),
                upload_f32_1d(src, &self.device, target_dtype),
            );
        }
        self.host_optim.step_count = 0;

        if let Some(tbl) = self.engram_table.as_mut() {
            if let Some(src) = weights.get("engram.table.weight") {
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
            let gathered = tbl.lookup(&h2, &h3);
            Tensor::<3>::from_data(
                TensorData::new(gathered, [batch, seq_len, tbl.dim]),
                &self.device,
            )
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
                false,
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

    /// Collects stage parameters as either pure inner tensors (forward) or leaf autodiff tensors (backward).
    fn stage_params(&self, prefix: &str, require_grad: bool) -> BTreeMap<String, Tensor<1>> {
        self.gpu_params
            .range(prefix.to_owned()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, t)| {
                let p = if require_grad {
                    t.clone().autodiff().require_grad()
                } else {
                    t.clone()
                };
                (k.clone(), p)
            })
            .collect()
    }

    /// Accumulates GPU-resident inner gradient tensor into `self.gpu_grads` without CPU sync.
    fn add_gpu_grad(&mut self, name: &str, grad_inner: Tensor<1>) {
        let is_1d = self.is_1d_control.get(name).copied().unwrap_or(true);
        let target_dtype = if is_1d { DType::F32 } else { self.grad_dtype };
        let g = if grad_inner.dtype() == target_dtype {
            grad_inner
        } else {
            grad_inner.cast(target_dtype)
        };
        if let Some(prev) = self.gpu_grads.remove(name) {
            self.gpu_grads.insert(name.to_owned(), prev.add(g));
        } else {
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
        if let (Some(lp), true) = (loop_idx, self.spec.use_loop_film) {
            let d = self.spec.hidden_size;
            let film_key = format!("{prefix}.{film_name}");
            let w = cast_to(self.gpu_params[&norm_key].clone(), DType::F32);
            let film = cast_to(self.gpu_params[&film_key].clone(), DType::F32);
            let total_film = film.dims()[0];
            let scale = film.narrow(0, lp * d, d).add_scalar(1.0);
            self.add_gpu_grad(&norm_key, d_eff_gain.clone().mul(scale));

            let d_slice = d_eff_gain.mul(w);
            let mut parts: Vec<Tensor<1>> = Vec::with_capacity(3);
            if lp * d > 0 {
                parts.push(Tensor::<1>::zeros([lp * d], &self.device));
            }
            parts.push(d_slice);
            let tail = total_film - (lp + 1) * d;
            if tail > 0 {
                parts.push(Tensor::<1>::zeros([tail], &self.device));
            }
            let d_film_full = if parts.len() == 1 {
                parts.pop().unwrap()
            } else {
                Tensor::cat(parts, 0)
            };
            self.add_gpu_grad(&film_key, d_film_full);
        } else {
            self.add_gpu_grad(&norm_key, d_eff_gain);
        }
    }

    fn eff_gain_from_map(
        params: &BTreeMap<String, Tensor<1>>,
        prefix: &str,
        norm_name: &str,
        film_name: &str,
        loop_idx: Option<usize>,
        use_loop_film: bool,
        d: usize,
    ) -> Tensor<1> {
        let w = cast_to(params[&format!("{prefix}.{norm_name}")].clone(), DType::F32);
        if let (Some(lp), true) = (loop_idx, use_loop_film) {
            let film = cast_to(params[&format!("{prefix}.{film_name}")].clone(), DType::F32);
            let scale = film.narrow(0, lp * d, d).add_scalar(1.0);
            w.mul(scale)
        } else {
            w
        }
    }

    /// Zero-Autodiff SwiGLU / MoE-FFN-Slot + norm2 forward (`h_2d [N, D] f32 -> (out_2d, aux_loss, saved)`).
    #[allow(clippy::too_many_arguments)]
    fn ffn_zero_ad_fwd(
        spec: &ModelSpec,
        prefix: &str,
        params: &BTreeMap<String, Tensor<1>>,
        h_2d: Tensor<2>,
        eff_gain2: Tensor<1>,
        eps: f32,
        dt: DType,
        save: bool,
    ) -> (Tensor<2>, f32, Option<FfnSaved>) {
        let (z2_c, inv2) = fused_rmsnorm_fwd(h_2d.clone(), eff_gain2, eps, dt);
        let has_dense_anchor = spec
            .moe
            .as_ref()
            .is_none_or(|m| m.mode != MoeMode::TopKSparse);

        let (anchor_out, anchor_saved) = if has_dense_anchor {
            let w_gate = params[&format!("{prefix}.gate_proj.weight")].clone();
            let w_up = params[&format!("{prefix}.up_proj.weight")].clone();
            let w_down = params[&format!("{prefix}.down_proj.weight")].clone();
            let gate_c = linear_2d_fwd(z2_c.clone(), w_gate, dt);
            let up_c = linear_2d_fwd(z2_c.clone(), w_up, dt);
            let act_c = fused_swiglu_fwd(gate_c.clone(), up_c.clone());
            let ff_f32 = cast_to(linear_2d_fwd(act_c.clone(), w_down, dt), DType::F32);
            let a_saved = if save {
                Some((gate_c, up_c, act_c))
            } else {
                None
            };
            (Some(ff_f32), a_saved)
        } else {
            (None, None)
        };

        let (moe_out, aux_loss, moe_saved) = match &spec.moe {
            Some(moe) if moe.mode != MoeMode::Dense => {
                let (m_out, aux, m_saved) = moe_ffn_fwd(z2_c.clone(), prefix, moe, params, dt, save);
                (Some(m_out), aux, m_saved)
            }
            _ => (None, 0.0_f32, None),
        };

        let ff_total = match (anchor_out, moe_out) {
            (Some(a), Some(m)) => a.add(m),
            (Some(a), None) => a,
            (None, Some(m)) => m,
            (None, None) => unreachable!("FFN slot must have dense anchor or MoE experts"),
        };

        let out_2d = h_2d.clone().add(ff_total);
        let saved = if save {
            Some(FfnSaved {
                h_c: cast_to(h_2d, dt),
                z2_c,
                inv2,
                anchor: anchor_saved,
                moe: moe_saved,
            })
        } else {
            None
        };
        (out_2d, aux_loss, saved)
    }

    /// Zero-Autodiff SwiGLU / MoE-FFN-Slot + norm2 backward (`d_out_2d [N, D] f32 -> d_h_2d [N, D] f32`).
    fn ffn_zero_ad_bwd(
        &mut self,
        prefix: &str,
        loop_idx: Option<usize>,
        d_out_2d: Tensor<2>,
        saved: FfnSaved,
    ) -> Tensor<2> {
        let dt = self.compute_dtype;
        let d = self.spec.hidden_size;
        let eff_gain2 = Self::eff_gain_from_map(
            &self.gpu_params,
            prefix,
            "norm2.weight",
            "loop_film_mlp",
            loop_idx,
            self.spec.use_loop_film,
            d,
        );

        let mut d_z2_f32: Option<Tensor<2>> = None;

        if let Some((gate_c, up_c, act_c)) = saved.anchor {
            let w_gate = self.gpu_params[&format!("{prefix}.gate_proj.weight")].clone();
            let w_up = self.gpu_params[&format!("{prefix}.up_proj.weight")].clone();
            let w_down = self.gpu_params[&format!("{prefix}.down_proj.weight")].clone();

            let d_out_c = cast_to(d_out_2d.clone(), dt);
            let (d_act_c, dw_down) = linear_2d_bwd(d_out_c, act_c, w_down, dt);
            let (d_gate_c, d_up_c) = fused_swiglu_bwd(gate_c, up_c, d_act_c);
            let (dz2_g, dw_gate) = linear_2d_bwd(d_gate_c, saved.z2_c.clone(), w_gate, dt);
            let (dz2_u, dw_up) = linear_2d_bwd(d_up_c, saved.z2_c, w_up, dt);
            let d_z2_anchor = cast_to(dz2_g.add(dz2_u), DType::F32);

            let freeze_anchor = self
                .spec
                .moe
                .as_ref()
                .is_some_and(|m| m.mode == MoeMode::FrozenAnchorDelta && m.freeze_anchor);
            if !freeze_anchor {
                self.add_gpu_grad(&format!("{prefix}.down_proj.weight"), dw_down);
                self.add_gpu_grad(&format!("{prefix}.gate_proj.weight"), dw_gate);
                self.add_gpu_grad(&format!("{prefix}.up_proj.weight"), dw_up);
            }
            d_z2_f32 = Some(d_z2_anchor);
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
            d_z2_f32 = Some(match d_z2_f32 {
                Some(prev) => prev.add(dz2_moe),
                None => dz2_moe,
            });
        }

        let (d_h_ff, d_eff_gain2) = fused_rmsnorm_bwd(
            d_z2_f32.expect("d_z2"),
            cast_to(saved.h_c, DType::F32),
            saved.inv2,
            eff_gain2,
        );
        self.add_norm_and_film_grad(prefix, "norm2.weight", "loop_film_mlp", loop_idx, d_eff_gain2);

        d_out_2d.add(d_h_ff)
    }

    /// Zero-Autodiff GQA Block Forward (Kernel #3 + Kernel #4, ZERO Burn autodiff!).
    #[allow(clippy::too_many_arguments)]
    fn block_gqa_zero_ad_fwd(
        spec: &ModelSpec,
        prefix: &str,
        loop_idx: Option<usize>,
        is_first_gqa: bool,
        accept_v_res: bool,
        params: &BTreeMap<String, Tensor<1>>,
        x: Tensor<3>,
        first_v0: Option<Tensor<3>>,
        cache: &StepCache,
        dt: DType,
        save: bool,
    ) -> (Tensor<3>, Option<Tensor<3>>, f32, Option<Box<GqaBlockSaved>>) {
        let [b, t, d] = x.dims();
        let n = b * t;
        let nh = spec.num_attention_heads;
        let nk = spec.num_key_value_heads;
        let hd = spec.head_dim;
        let eps = spec.rms_norm_eps;
        let p = |suffix: &str| params[&format!("{prefix}.{suffix}")].clone();

        let x_2d = cast_to(x.reshape([n, d]), DType::F32);
        let eff_gain1 = Self::eff_gain_from_map(
            params,
            prefix,
            "norm1.weight",
            "loop_film_attn",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (z1_c, inv1) = fused_rmsnorm_fwd(x_2d.clone(), eff_gain1, eps, dt);

        let to_heads = |y_2d: Tensor<2>, heads: usize| -> Tensor<3> {
            y_2d.reshape([b, t, heads, hd])
                .swap_dims(1, 2)
                .reshape([b * heads, t, hd])
        };

        let q_raw_c = to_heads(linear_2d_fwd(z1_c.clone(), p("q_proj.weight"), dt), nh);
        let k_raw_c = to_heads(linear_2d_fwd(z1_c.clone(), p("k_proj.weight"), dt), nk);
        let v_raw_c = to_heads(linear_2d_fwd(z1_c.clone(), p("v_proj.weight"), dt), nk);

        let (q_n, q_inv, k_n, k_inv, saved_q_raw, saved_k_raw) = if spec.qk_norm {
            let (qn2, qi) = fused_rmsnorm_fwd(
                cast_to(q_raw_c.clone(), DType::F32).reshape([b * nh * t, hd]),
                p("q_norm.weight"),
                eps,
                DType::F32,
            );
            let (kn2, ki) = fused_rmsnorm_fwd(
                cast_to(k_raw_c.clone(), DType::F32).reshape([b * nk * t, hd]),
                p("k_norm.weight"),
                eps,
                DType::F32,
            );
            (
                qn2.reshape([b * nh, t, hd]),
                Some(qi),
                kn2.reshape([b * nk, t, hd]),
                Some(ki),
                if save { Some(q_raw_c) } else { None },
                if save { Some(k_raw_c) } else { None },
            )
        } else {
            (
                cast_to(q_raw_c, DType::F32),
                None,
                cast_to(k_raw_c, DType::F32),
                None,
                None,
                None,
            )
        };

        let cos_2d = cache.rope_cos_2d.clone().narrow(0, 0, t);
        let sin_2d = cache.rope_sin_2d.clone().narrow(0, 0, t);
        let q_rope = fused_interleaved_rope(q_n, cos_2d.clone(), sin_2d.clone(), false);
        let k_rope = fused_interleaved_rope(k_n, cos_2d, sin_2d, false);

        let v_raw_f32 = cast_to(v_raw_c.clone(), DType::F32);
        let mut emitted_v0 = None;
        let mut saved_v_raw = None;
        let v_in = if is_first_gqa {
            emitted_v0 = Some(v_raw_f32.clone());
            v_raw_f32
        } else if accept_v_res {
            if let Some(v0) = first_v0 {
                if save {
                    saved_v_raw = Some(v_raw_c);
                }
                let mix = sigmoid(cast_to(p("v_res_alpha"), DType::F32)).reshape([1, 1, 1]);
                v_raw_f32.clone().add(mix.mul(v0.sub(v_raw_f32)))
            } else {
                v_raw_f32
            }
        } else {
            v_raw_f32
        };

        let (a_out, attn_saved) = fused_flash_attn_fwd(q_rope, k_rope, v_in, nh, nk, dt, save);
        let a_flat_c = cast_to(
            a_out
                .reshape([b, nh, t, hd])
                .swap_dims(1, 2)
                .reshape([n, nh * hd]),
            dt,
        );
        let attn_proj = cast_to(linear_2d_fwd(a_flat_c.clone(), p("o_proj.weight"), dt), DType::F32);
        let h_2d = x_2d.add(attn_proj);

        let eff_gain2 = Self::eff_gain_from_map(
            params,
            prefix,
            "norm2.weight",
            "loop_film_mlp",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (out_2d, aux_loss, ffn_saved) = Self::ffn_zero_ad_fwd(
            spec,
            prefix,
            params,
            h_2d,
            eff_gain2,
            eps,
            dt,
            save,
        );

        let block_saved = if save {
            Some(Box::new(GqaBlockSaved {
                z1_c,
                inv1,
                q_raw_c: saved_q_raw,
                q_inv,
                k_raw_c: saved_k_raw,
                k_inv,
                v_raw_c: saved_v_raw,
                a_flat_c,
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
        loop_idx: Option<usize>,
        is_first_gqa: bool,
        accept_v_res: bool,
        x_f32: Tensor<3>,
        dx: Tensor<3>,
        first_v0_inner: Option<Tensor<3>>,
        d_v0_acc: &mut Option<Tensor<3>>,
        cached: Option<Box<GqaBlockSaved>>,
    ) -> Tensor<3> {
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
                    loop_idx,
                    is_first_gqa,
                    accept_v_res,
                    &self.gpu_params,
                    x_f32.clone(),
                    first_v0_inner.clone(),
                    cache,
                    dt,
                    true,
                );
                *s.expect("recomputed gqa saved")
            }
        };

        // 1. SwiGLU / MoE FFN + norm2 backward
        let d_h_2d = self.ffn_zero_ad_bwd(prefix, loop_idx, dx.reshape([n, d]), saved.ffn);

        // 2. o_proj 2D backward
        let w_o = self.gpu_params[&format!("{prefix}.o_proj.weight")].clone();
        let (d_a_flat_c, dw_o) = linear_2d_bwd(cast_to(d_h_2d.clone(), dt), saved.a_flat_c, w_o, dt);
        self.add_gpu_grad(&format!("{prefix}.o_proj.weight"), dw_o);
        let d_a = cast_to(d_a_flat_c, DType::F32)
            .reshape([b, t, nh, hd])
            .swap_dims(1, 2)
            .reshape([b * nh, t, hd]);

        // 3. Kernel #3 FlashAttention-2 backward (scale-aware for FP16 GradScaler!)
        let (d_q_rope, d_k_rope, d_v_in) =
            fused_flash_attn_bwd(d_a, saved.attn, self.grad_scaler.scale());

        // 4. Inverse RoPE (same kernel, sign = -1.0!)
        let (cos_2d, sin_2d) = {
            let cache = self.step_cache.as_ref().unwrap();
            (
                cache.rope_cos_2d.clone().narrow(0, 0, t),
                cache.rope_sin_2d.clone().narrow(0, 0, t),
            )
        };
        let d_q_n = fused_interleaved_rope(d_q_rope, cos_2d.clone(), sin_2d.clone(), true);
        let d_k_n = fused_interleaved_rope(d_k_rope, cos_2d, sin_2d, true);

        // 5. QK-Norm backward
        let (d_q_raw, d_k_raw) = if self.spec.qk_norm {
            let w_qn = self.gpu_params[&format!("{prefix}.q_norm.weight")].clone();
            let w_kn = self.gpu_params[&format!("{prefix}.k_norm.weight")].clone();
            let (dq2, dw_qn) = fused_rmsnorm_bwd(
                d_q_n.reshape([b * nh * t, hd]),
                cast_to(saved.q_raw_c.unwrap(), DType::F32).reshape([b * nh * t, hd]),
                saved.q_inv.unwrap(),
                w_qn,
            );
            let (dk2, dw_kn) = fused_rmsnorm_bwd(
                d_k_n.reshape([b * nk * t, hd]),
                cast_to(saved.k_raw_c.unwrap(), DType::F32).reshape([b * nk * t, hd]),
                saved.k_inv.unwrap(),
                w_kn,
            );
            self.add_gpu_grad(&format!("{prefix}.q_norm.weight"), dw_qn);
            self.add_gpu_grad(&format!("{prefix}.k_norm.weight"), dw_kn);
            (dq2.reshape([b * nh, t, hd]), dk2.reshape([b * nk, t, hd]))
        } else {
            (d_q_n, d_k_n)
        };

        // 6. Value-Residual backward
        let d_v_raw = if is_first_gqa {
            match d_v0_acc.take() {
                Some(dv0) => d_v_in.add(dv0),
                None => d_v_in,
            }
        } else if accept_v_res {
            if let Some(v0) = first_v0_inner {
                let alpha_key = format!("{prefix}.v_res_alpha");
                let mix = sigmoid(cast_to(self.gpu_params[&alpha_key].clone(), DType::F32)); // [1]
                let v_raw_f32 = cast_to(saved.v_raw_c.unwrap(), DType::F32);
                let diff = v0.sub(v_raw_f32);
                let d_mix = d_v_in.clone().mul(diff).sum(); // [1]
                let one_minus_mix = mix.clone().neg().add_scalar(1.0);
                let d_alpha = d_mix.mul(mix.clone()).mul(one_minus_mix.clone());
                self.add_gpu_grad(&alpha_key, d_alpha);

                let dv0_part = d_v_in.clone().mul(mix.reshape([1, 1, 1]));
                *d_v0_acc = Some(match d_v0_acc.take() {
                    Some(acc) => acc.add(dv0_part),
                    None => dv0_part,
                });
                d_v_in.mul(one_minus_mix.reshape([1, 1, 1]))
            } else {
                d_v_in
            }
        } else {
            d_v_in
        };

        // 7. Q/K/V 2D linear backward
        let from_heads = |y: Tensor<3>, heads: usize| -> Tensor<2> {
            cast_to(
                y.reshape([b, heads, t, hd])
                    .swap_dims(1, 2)
                    .reshape([n, heads * hd]),
                dt,
            )
        };
        let w_q = self.gpu_params[&format!("{prefix}.q_proj.weight")].clone();
        let w_k = self.gpu_params[&format!("{prefix}.k_proj.weight")].clone();
        let w_v = self.gpu_params[&format!("{prefix}.v_proj.weight")].clone();

        let (dz1_q, dw_q) = linear_2d_bwd(from_heads(d_q_raw, nh), saved.z1_c.clone(), w_q, dt);
        let (dz1_k, dw_k) = linear_2d_bwd(from_heads(d_k_raw, nk), saved.z1_c.clone(), w_k, dt);
        let (dz1_v, dw_v) = linear_2d_bwd(from_heads(d_v_raw, nk), saved.z1_c, w_v, dt);

        self.add_gpu_grad(&format!("{prefix}.q_proj.weight"), dw_q);
        self.add_gpu_grad(&format!("{prefix}.k_proj.weight"), dw_k);
        self.add_gpu_grad(&format!("{prefix}.v_proj.weight"), dw_v);

        let d_z1_c = dz1_q.add(dz1_k).add(dz1_v);

        // 8. norm1 backward + residual merge
        let eff_gain1 = Self::eff_gain_from_map(
            &self.gpu_params,
            prefix,
            "norm1.weight",
            "loop_film_attn",
            loop_idx,
            self.spec.use_loop_film,
            d,
        );
        let (d_x_attn, d_eff_gain1) =
            fused_rmsnorm_bwd(d_z1_c, x_f32.reshape([n, d]), saved.inv1, eff_gain1);
        self.add_norm_and_film_grad(prefix, "norm1.weight", "loop_film_attn", loop_idx, d_eff_gain1);

        d_h_2d.add(d_x_attn).reshape([b, t, d])
    }

    /// Zero-Autodiff Gated DeltaNet Block Forward (Kernel #2 + Kernel #4, ZERO Burn autodiff!).
    #[allow(clippy::too_many_arguments)]
    fn block_deltanet_zero_ad_fwd(
        spec: &ModelSpec,
        prefix: &str,
        loop_idx: Option<usize>,
        params: &BTreeMap<String, Tensor<1>>,
        x: Tensor<3>,
        dt: DType,
        save: bool,
    ) -> (Tensor<3>, f32, Option<Box<DeltaNetBlockSaved>>) {
        let [b, t, d] = x.dims();
        let n = b * t;
        let nh = spec.num_attention_heads;
        let hd = spec.head_dim;
        let eps = spec.rms_norm_eps;
        let cs = spec.deltanet_chunk_size;
        let p = |suffix: &str| params[&format!("{prefix}.{suffix}")].clone();

        let x_2d = cast_to(x.reshape([n, d]), DType::F32);
        let eff_gain1 = Self::eff_gain_from_map(
            params,
            prefix,
            "norm1.weight",
            "loop_film_attn",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (z1_c, inv1) = fused_rmsnorm_fwd(x_2d.clone(), eff_gain1, eps, dt);

        let to_heads = |y_2d: Tensor<2>| -> Tensor<3> {
            y_2d.reshape([b, t, nh, hd])
                .swap_dims(1, 2)
                .reshape([b * nh, t, hd])
        };

        let q_raw_c = to_heads(linear_2d_fwd(z1_c.clone(), p("deltanet.q_proj.weight"), dt));
        let k_raw_c = to_heads(linear_2d_fwd(z1_c.clone(), p("deltanet.k_proj.weight"), dt));
        let v_f32 = cast_to(
            to_heads(linear_2d_fwd(z1_c.clone(), p("deltanet.v_proj.weight"), dt)),
            DType::F32,
        );
        let g_raw_c = to_heads(linear_2d_fwd(z1_c.clone(), p("deltanet.g_proj.weight"), dt));

        let q_raw_f32 = cast_to(q_raw_c.clone(), DType::F32);
        let k_raw_f32 = cast_to(k_raw_c.clone(), DType::F32);
        let q_inv = q_raw_f32
            .clone()
            .mul(q_raw_f32.clone())
            .sum_dim(2)
            .clamp_min(1.0e-12)
            .sqrt()
            .recip();
        let k_inv = k_raw_f32
            .clone()
            .mul(k_raw_f32.clone())
            .sum_dim(2)
            .clamp_min(1.0e-12)
            .sqrt()
            .recip();
        let q = q_raw_f32.mul(q_inv.clone());
        let k = k_raw_f32.mul(k_inv.clone());

        let g_raw_f32 = cast_to(g_raw_c.clone(), DType::F32);
        let g_sig = sigmoid(g_raw_f32.clone());
        let g_out = g_raw_f32.mul(g_sig.clone());

        // Gates stay FP32 for exact log-sigmoid / sigmoid stability
        let z1_f32 = cast_to(z1_c.clone(), DType::F32);
        let alpha_raw = linear_2d_fwd(z1_f32.clone(), p("deltanet.alpha_proj.weight"), DType::F32)
            .add(cast_to(p("deltanet.alpha_proj.bias"), DType::F32).reshape([1, nh]));
        let beta_raw = linear_2d_fwd(z1_f32, p("deltanet.beta_proj.weight"), DType::F32)
            .add(cast_to(p("deltanet.beta_proj.bias"), DType::F32).reshape([1, nh]));

        let sig_a = sigmoid(alpha_raw)
            .reshape([b, t, nh])
            .swap_dims(1, 2)
            .reshape([b * nh, t, 1]);
        let log_a = sig_a.clone().clamp_min((-8.0_f32).exp()).log();
        let beta = sigmoid(beta_raw)
            .reshape([b, t, nh])
            .swap_dims(1, 2)
            .reshape([b * nh, t, 1]);

        let (y, dn_saved) = fused_chunkwise_wy_fwd(q, k, v_f32, log_a, beta.clone(), cs, dt, save);

        let (y_norm_2d, o_inv) = fused_rmsnorm_fwd(
            y.clone().reshape([b * nh * t, hd]),
            p("deltanet.o_norm.weight"),
            eps,
            DType::F32,
        );
        let y_norm = y_norm_2d.reshape([b * nh, t, hd]);
        let normed_2d_c = cast_to(
            y_norm
                .clone()
                .mul(g_out)
                .reshape([b, nh, t, hd])
                .swap_dims(1, 2)
                .reshape([n, nh * hd]),
            dt,
        );
        let attn_proj = cast_to(
            linear_2d_fwd(normed_2d_c.clone(), p("deltanet.proj.weight"), dt),
            DType::F32,
        );
        let h_2d = x_2d.add(attn_proj);

        let eff_gain2 = Self::eff_gain_from_map(
            params,
            prefix,
            "norm2.weight",
            "loop_film_mlp",
            loop_idx,
            spec.use_loop_film,
            d,
        );
        let (out_2d, aux_loss, ffn_saved) = Self::ffn_zero_ad_fwd(
            spec,
            prefix,
            params,
            h_2d,
            eff_gain2,
            eps,
            dt,
            save,
        );

        let block_saved = if save {
            Some(Box::new(DeltaNetBlockSaved {
                z1_c,
                inv1,
                q_raw_c,
                q_inv,
                k_raw_c,
                k_inv,
                g_raw_c,
                g_sig_c: cast_to(g_sig, dt),
                sig_a,
                beta,
                y_c: cast_to(y, dt),
                y_norm_c: cast_to(y_norm, dt),
                o_inv,
                normed_2d_c,
                dn: dn_saved.expect("dn saved"),
                ffn: ffn_saved.expect("ffn saved"),
            }))
        } else {
            None
        };

        (out_2d.reshape([b, t, d]), aux_loss, block_saved)
    }

    /// 100% Zero-Autodiff Gated DeltaNet Block Backward (ZERO `.autodiff()`, ZERO `.backward()`!).
    fn backward_deltanet_block_zero_ad(
        &mut self,
        prefix: &str,
        loop_idx: Option<usize>,
        x_f32: Tensor<3>,
        dx: Tensor<3>,
        cached: Option<Box<DeltaNetBlockSaved>>,
    ) -> Tensor<3> {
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
                    loop_idx,
                    &self.gpu_params,
                    x_f32.clone(),
                    dt,
                    true,
                );
                *s.expect("recomputed dn saved")
            }
        };

        // 1. SwiGLU FFN + norm2 backward
        let d_h_2d = self.ffn_zero_ad_bwd(prefix, loop_idx, dx.reshape([n, d]), saved.ffn);

        // 2. deltanet.proj 2D backward
        let w_proj = self.gpu_params[&format!("{prefix}.deltanet.proj.weight")].clone();
        let (d_normed_2d_c, dw_proj) =
            linear_2d_bwd(cast_to(d_h_2d.clone(), dt), saved.normed_2d_c, w_proj, dt);
        self.add_gpu_grad(&format!("{prefix}.deltanet.proj.weight"), dw_proj);

        let d_normed = cast_to(d_normed_2d_c, DType::F32)
            .reshape([b, t, nh, hd])
            .swap_dims(1, 2)
            .reshape([b * nh, t, hd]);

        // 3. o_norm * g_out backward
        let g_raw_f32 = cast_to(saved.g_raw_c, DType::F32);
        let g_sig_f32 = cast_to(saved.g_sig_c, DType::F32);
        let g_out_f32 = g_raw_f32.clone().mul(g_sig_f32.clone());
        let y_norm_f32 = cast_to(saved.y_norm_c, DType::F32);

        let d_g_out = d_normed.clone().mul(y_norm_f32);
        let d_y_norm = d_normed.mul(g_out_f32);

        let w_o_norm = self.gpu_params[&format!("{prefix}.deltanet.o_norm.weight")].clone();
        let (d_y_2d, dw_o_norm) = fused_rmsnorm_bwd(
            d_y_norm.reshape([b * nh * t, hd]),
            cast_to(saved.y_c, DType::F32).reshape([b * nh * t, hd]),
            saved.o_inv,
            w_o_norm,
        );
        self.add_gpu_grad(&format!("{prefix}.deltanet.o_norm.weight"), dw_o_norm);

        // 4. Kernel #2 Fused Chunkwise WY Backward
        let (d_q, d_k, d_v, d_log_a, d_beta) =
            fused_chunkwise_wy_bwd(d_y_2d.reshape([b * nh, t, hd]), saved.dn);

        // 5. L2-norm backward for Q and K
        let l2_bwd = |raw_c: Tensor<3>, inv: Tensor<3>, dy: Tensor<3>| -> Tensor<3> {
            let raw = cast_to(raw_c, DType::F32);
            let sq = raw.clone().mul(raw.clone()).sum_dim(2);
            let unclamped = sq.greater_elem(1.0e-12_f32).float();
            let norm_x = raw.mul(inv.clone());
            let dot = dy.clone().mul(norm_x.clone()).sum_dim(2);
            inv.mul(dy.sub(norm_x.mul(dot).mul(unclamped)))
        };
        let d_q_raw = l2_bwd(saved.q_raw_c, saved.q_inv, d_q);
        let d_k_raw = l2_bwd(saved.k_raw_c, saved.k_inv, d_k);

        // 6. SiLU backward for g_raw
        let one_minus_gs = g_sig_f32.clone().neg().add_scalar(1.0);
        let d_g_raw = d_g_out
            .mul(g_sig_f32)
            .mul(g_raw_f32.mul(one_minus_gs).add_scalar(1.0));

        // 7. Log-clamp-sigmoid backward for alpha_raw & sigmoid backward for beta_raw
        let min_a = (-8.0_f32).exp();
        let in_range = saved.sig_a.clone().greater_elem(min_a).float();
        let one_minus_sa = saved.sig_a.neg().add_scalar(1.0);
        let d_alpha_2d = d_log_a
            .mul(one_minus_sa)
            .mul(in_range)
            .reshape([b, nh, t])
            .swap_dims(1, 2)
            .reshape([n, nh]);

        let one_minus_bt = saved.beta.clone().neg().add_scalar(1.0);
        let d_beta_2d = d_beta
            .mul(saved.beta)
            .mul(one_minus_bt)
            .reshape([b, nh, t])
            .swap_dims(1, 2)
            .reshape([n, nh]);

        // 8. 6x 2D linear backwards
        let from_heads = |y: Tensor<3>| -> Tensor<2> {
            cast_to(
                y.reshape([b, nh, t, hd])
                    .swap_dims(1, 2)
                    .reshape([n, nh * hd]),
                dt,
            )
        };
        let w_q = self.gpu_params[&format!("{prefix}.deltanet.q_proj.weight")].clone();
        let w_k = self.gpu_params[&format!("{prefix}.deltanet.k_proj.weight")].clone();
        let w_v = self.gpu_params[&format!("{prefix}.deltanet.v_proj.weight")].clone();
        let w_g = self.gpu_params[&format!("{prefix}.deltanet.g_proj.weight")].clone();
        let w_a = self.gpu_params[&format!("{prefix}.deltanet.alpha_proj.weight")].clone();
        let w_b = self.gpu_params[&format!("{prefix}.deltanet.beta_proj.weight")].clone();

        let (dz1_q, dw_q) = linear_2d_bwd(from_heads(d_q_raw), saved.z1_c.clone(), w_q, dt);
        let (dz1_k, dw_k) = linear_2d_bwd(from_heads(d_k_raw), saved.z1_c.clone(), w_k, dt);
        let (dz1_v, dw_v) = linear_2d_bwd(from_heads(d_v), saved.z1_c.clone(), w_v, dt);
        let (dz1_g, dw_g) = linear_2d_bwd(from_heads(d_g_raw), saved.z1_c.clone(), w_g, dt);

        let z1_f32 = cast_to(saved.z1_c, DType::F32);
        let (dz1_a, dw_a) = linear_2d_bwd(d_alpha_2d.clone(), z1_f32.clone(), w_a, DType::F32);
        let (dz1_b, dw_b) = linear_2d_bwd(d_beta_2d.clone(), z1_f32, w_b, DType::F32);
        let db_a = d_alpha_2d.sum_dim(0).reshape([nh]);
        let db_b = d_beta_2d.sum_dim(0).reshape([nh]);

        self.add_gpu_grad(&format!("{prefix}.deltanet.q_proj.weight"), dw_q);
        self.add_gpu_grad(&format!("{prefix}.deltanet.k_proj.weight"), dw_k);
        self.add_gpu_grad(&format!("{prefix}.deltanet.v_proj.weight"), dw_v);
        self.add_gpu_grad(&format!("{prefix}.deltanet.g_proj.weight"), dw_g);
        self.add_gpu_grad(&format!("{prefix}.deltanet.alpha_proj.weight"), dw_a);
        self.add_gpu_grad(&format!("{prefix}.deltanet.alpha_proj.bias"), db_a);
        self.add_gpu_grad(&format!("{prefix}.deltanet.beta_proj.weight"), dw_b);
        self.add_gpu_grad(&format!("{prefix}.deltanet.beta_proj.bias"), db_b);

        let d_z1_f32 = cast_to(dz1_q.add(dz1_k).add(dz1_v).add(dz1_g), DType::F32)
            .add(dz1_a)
            .add(dz1_b);

        // 9. norm1 backward + residual merge
        let eff_gain1 = Self::eff_gain_from_map(
            &self.gpu_params,
            prefix,
            "norm1.weight",
            "loop_film_attn",
            loop_idx,
            self.spec.use_loop_film,
            d,
        );
        let (d_x_attn, d_eff_gain1) =
            fused_rmsnorm_bwd(d_z1_f32, x_f32.reshape([n, d]), saved.inv1, eff_gain1);
        self.add_norm_and_film_grad(prefix, "norm1.weight", "loop_film_attn", loop_idx, d_eff_gain1);

        d_h_2d.add(d_x_attn).reshape([b, t, d])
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
        save_fused: bool,
    ) -> (Tensor<3>, Option<Tensor<3>>, f32, StageFusedCache) {
        let get = |k: &str| -> Tensor<1> {
            params
                .get(k)
                .unwrap_or_else(|| panic!("missing parameter '{k}' in stage"))
                .clone()
        };

        match stage {
            Stage::Engram => {
                let mem = engram_in.expect("engram input required for Stage::Engram").clone();
                let normed = rms_norm(mem, get("engram.norm.weight"), spec.rms_norm_eps);
                let proj = proj_mixed(normed, get("engram.proj.weight"), None, compute_dtype);
                let gate = get("engram.gate").tanh().reshape([1, 1, 1]);
                (x.add(proj.mul(gate)), None, 0.0, StageFusedCache::None)
            }
            Stage::LoopCond { loop_idx } => {
                let d = spec.hidden_size;
                let lp = *loop_idx;
                let mut h = x;
                if lp > 0 {
                    let a = sigmoid(get("loop_cond.loop_alpha").narrow(0, lp, 1)).reshape([1, 1, 1]);
                    let one_minus_a = a.clone().neg().add_scalar(1.0);
                    let blended = h.mul(a).add(entry_anchor.clone().mul(one_minus_a));
                    h = rms_norm(blended, get("loop_cond.loop_norm.weight"), spec.rms_norm_eps);
                }
                let emb = get("loop_cond.loop_emb")
                    .narrow(0, lp * d, d)
                    .reshape([1, 1, d]);
                (h.add(emb), None, 0.0, StageFusedCache::None)
            }
            Stage::FinalNorm => (
                rms_norm(x, get("norm.weight"), spec.rms_norm_eps),
                None,
                0.0,
                StageFusedCache::None,
            ),
            Stage::Block {
                prefix,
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
                            *loop_idx,
                            params,
                            x,
                            compute_dtype,
                            save_fused,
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
                            *loop_idx,
                            *is_first_gqa,
                            *accept_v_res,
                            params,
                            x,
                            first_v0,
                            cache,
                            compute_dtype,
                            save_fused,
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
                    let a = causal_attention_cached(
                        q,
                        repeat_kv(k),
                        repeat_kv(v),
                        cache,
                        compute_dtype,
                        true,
                    );

                    let a_flat = a
                        .reshape([b, nh, t, hd])
                        .swap_dims(1, 2)
                        .reshape([b, t, nh * hd]);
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
    ) -> (f32, f32, f32, Tensor<3>, Option<Tensor<3>>) {
        let d = self.spec.hidden_size;
        let v = self.spec.vocab_size;
        let chunk_t = (self.budget.ce_chunk_tokens / batch.max(1)).max(16).min(seq_len);
        let wte_2d = self.gpu_params[WTE].clone().reshape([v, d]);

        // Prevent FP16 underflow on 1/65536 probabilities inside `d_logits` GEMMs
        // while keeping safe headroom against FP16 GEMM overflow on frequent tokens.
        let kernel_scale = if self.compute_dtype == DType::F16 {
            4.0_f32
        } else {
            1.0_f32
        };

        let mut d_hidden_chunks: Vec<Tensor<3>> = Vec::new();
        let mut d_emb_mtp_chunks: Vec<Tensor<3>> = Vec::new();

        // Accumulate scalar sums ON GPU -> ONE single sync at end of heads!
        let mut total_loss_gpu = Tensor::<1>::zeros([1], &self.device);
        let mut main_ce_gpu = Tensor::<1>::zeros([1], &self.device);
        let mut mtp_ce_gpu = Tensor::<1>::zeros([1], &self.device);

        // 1. Main next-token head (offset = 0) via Fused CubeCL CE+ZLoss (ZERO autodiff!)
        let loss_scale = self.grad_scaler.scale();
        let main_denom = (batch * seq_len) as f32;
        let main_post_scale = loss_scale / (main_denom * kernel_scale);
        let mut d_wte_main_acc: Option<Tensor<2>> = None;

        for start in (0..seq_len).step_by(chunk_t) {
            let n = (seq_len - start).min(chunk_t);
            let h_chunk = hidden_inner
                .clone()
                .narrow(1, start, n)
                .reshape([batch * n, d]);

            let mut lbl = Vec::with_capacity(batch * n);
            for b_idx in 0..batch {
                let row = &targets_flat[b_idx * seq_len..(b_idx + 1) * seq_len];
                lbl.extend_from_slice(&row[start..start + n]);
            }
            let labels = upload_ids_2d(lbl, 1, batch * n, &self.device).reshape([batch * n]);

            let (obj_sum, nll_sum, d_h_scaled, d_wte_scaled) = fused_chunk_ce_fwd_bwd(
                h_chunk,
                wte_2d.clone(),
                labels,
                self.spec.z_loss_weight,
                self.compute_dtype,
                kernel_scale,
            );

            total_loss_gpu = total_loss_gpu.add(obj_sum.div_scalar(main_denom));
            main_ce_gpu = main_ce_gpu.add(nll_sum.div_scalar(main_denom));

            let mut d_h = d_h_scaled;
            if d_h.dtype() != DType::F32 {
                d_h = d_h.cast(DType::F32);
            }
            d_hidden_chunks.push(d_h.mul_scalar(main_post_scale).reshape([batch, n, d]));

            let dw_f32 = if d_wte_scaled.dtype() == DType::F32 {
                d_wte_scaled
            } else {
                d_wte_scaled.cast(DType::F32)
            };
            d_wte_main_acc = Some(match d_wte_main_acc {
                Some(prev) => prev.add(dw_f32),
                None => dw_f32,
            });
        }
        if let Some(dw) = d_wte_main_acc {
            self.add_gpu_grad(WTE, dw.mul_scalar(main_post_scale).reshape([v * d]));
        }

        let mut d_hidden = Tensor::cat(d_hidden_chunks, 1);

        // 2. Exit MTP (t+2) head via Fused CubeCL CE + tiny autodiff only over MTP projection!
        let d_emb_mtp = if self.spec.mtp_weight > 0.0 && seq_len > 1 {
            let mtp_len = seq_len - 1;
            let mtp_denom = (batch * mtp_len) as f32;
            let mtp_post_scale = loss_scale * self.spec.mtp_weight / (mtp_denom * kernel_scale);
            let mut mtp_dx_chunks = Vec::new();
            let mut d_wte_mtp_acc: Option<Tensor<2>> = None;

            for start in (0..mtp_len).step_by(chunk_t) {
                let n = (mtp_len - start).min(chunk_t);
                let prior_leaf = hidden_inner
                    .clone()
                    .narrow(1, start, n)
                    .autodiff()
                    .require_grad();
                let next_leaf = emb_inner
                    .clone()
                    .narrow(1, start + 1, n)
                    .autodiff()
                    .require_grad();
                let mtp_params = self.stage_params("mtp_head.", true);

                let pair = Tensor::cat(
                    vec![
                        rms_norm(
                            prior_leaf.clone(),
                            mtp_params["mtp_head.norm_h.weight"].clone(),
                            self.spec.rms_norm_eps,
                        ),
                        rms_norm(
                            next_leaf.clone(),
                            mtp_params["mtp_head.norm_e.weight"].clone(),
                            self.spec.rms_norm_eps,
                        ),
                    ],
                    2,
                );
                let fused = prior_leaf.clone().add(proj_mixed(
                    pair,
                    mtp_params["mtp_head.proj.weight"].clone(),
                    None,
                    self.compute_dtype,
                ));
                let features = rms_norm(
                    fused,
                    mtp_params["mtp_head.out_norm.weight"].clone(),
                    self.spec.rms_norm_eps,
                );

                // Targets for t+2 are targets_flat[start + 1 .. start + 1 + n]
                let mut lbl = Vec::with_capacity(batch * n);
                for b_idx in 0..batch {
                    let row = &targets_flat[b_idx * seq_len..(b_idx + 1) * seq_len];
                    lbl.extend_from_slice(&row[start + 1..start + 1 + n]);
                }
                let labels = upload_ids_2d(lbl, 1, batch * n, &self.device).reshape([batch * n]);

                let (obj_sum, nll_sum, d_feat_scaled, d_wte_scaled) = fused_chunk_ce_fwd_bwd(
                    features.clone().inner().reshape([batch * n, d]),
                    wte_2d.clone(),
                    labels,
                    0.0,
                    self.compute_dtype,
                    kernel_scale,
                );

                total_loss_gpu = total_loss_gpu.add(
                    obj_sum.mul_scalar(self.spec.mtp_weight / mtp_denom),
                );
                mtp_ce_gpu = mtp_ce_gpu.add(nll_sum.div_scalar(mtp_denom));

                let mut d_feat = d_feat_scaled;
                if d_feat.dtype() != DType::F32 {
                    d_feat = d_feat.cast(DType::F32);
                }
                let d_feat_3d = d_feat.mul_scalar(mtp_post_scale).reshape([batch, n, d]);

                let mut g = features.mul(d_feat_3d.autodiff()).sum().backward();
                mtp_dx_chunks.push(prior_leaf.grad_remove(&mut g).expect("mtp d_prior"));
                d_emb_mtp_chunks.push(next_leaf.grad_remove(&mut g).expect("mtp d_next_emb"));
                self.collect_stage_grads(mtp_params, &mut g);

                let dw_f32 = if d_wte_scaled.dtype() == DType::F32 {
                    d_wte_scaled
                } else {
                    d_wte_scaled.cast(DType::F32)
                };
                d_wte_mtp_acc = Some(match d_wte_mtp_acc {
                    Some(prev) => prev.add(dw_f32),
                    None => dw_f32,
                });
            }

            if let Some(dw) = d_wte_mtp_acc {
                self.add_gpu_grad(WTE, dw.mul_scalar(mtp_post_scale).reshape([v * d]));
            }

            // Pad last time step with zero so mtp d_prior aligns with [B, seq_len, D]
            let zero_tail = Tensor::<3>::zeros([batch, 1, d], &self.device);
            let mtp_dx_full = Tensor::cat(vec![Tensor::cat(mtp_dx_chunks, 1), zero_tail.clone()], 1);
            d_hidden = d_hidden.add(mtp_dx_full);

            // Pad leading time step 0 with zero so d_next_emb aligns with emb[0..seq_len]
            Some(Tensor::cat(vec![zero_tail, Tensor::cat(d_emb_mtp_chunks, 1)], 1))
        } else {
            None
        };

        self.maybe_flush_gpu_grads();

        // ONE single scalar sync!
        let scalars = download_f32(Tensor::cat(vec![total_loss_gpu, main_ce_gpu, mtp_ce_gpu], 0));
        (scalars[0], scalars[1], scalars[2], d_hidden, d_emb_mtp)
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
            let g_vec = download_f32(g.clone());
            if let Some(existing) = out.get_mut(name) {
                for (dst, &src) in existing.iter_mut().zip(g_vec.iter()) {
                    *dst += src;
                }
            } else {
                out.insert(name.clone(), g_vec);
            }
        }
        if let Some(table) = &self.engram_table {
            let mut full = vec![0.0_f32; table.buckets * table.dim];
            for (row, g) in &table.grad_rows {
                let base = row * table.dim;
                for j in 0..table.dim {
                    full[base + j] += g[j];
                }
            }
            out.insert("engram.table.weight".into(), full);
        }
        out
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
        let got = download_f32(a.matmul(b));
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

        let mut inputs_flat = Vec::with_capacity(batch * seq_len);
        let mut targets_flat = Vec::with_capacity(batch * seq_len);
        for row in tokens.chunks_exact(seq_len + 1) {
            inputs_flat.extend_from_slice(&row[..seq_len]);
            targets_flat.extend_from_slice(&row[1..]);
        }

        // 1. CPU-offloadable Engram lookup (fast host-RAM gather)
        let engram_ctx = self.engram_table.as_ref().map(|tbl| {
            let [h2, h3] = HostEngramTable::hashes(&inputs_flat, batch, seq_len, tbl.buckets);
            let gathered = tbl.lookup(&h2, &h3);
            let gpu_t = Tensor::<3>::from_data(
                TensorData::new(gathered, [batch, seq_len, tbl.dim]),
                &self.device,
            );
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
                for (k, t) in self
                    .gpu_params
                    .range(prefix.clone()..)
                    .take_while(|(k, _)| k.starts_with(&prefix))
                {
                    live_params
                        .entry(k.clone())
                        .or_insert_with(|| t.clone().autodiff().require_grad());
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

                let params = self.stage_params(&stage.param_prefix(), false);
                let (next_x, emitted_v0, aux_loss, f_cache) = Self::run_stage(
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
                    self.cache_fused_states,
                );
                total_aux_loss += aux_loss;
                saved_fused.push(f_cache);
                if let Some(v0) = emitted_v0 {
                    first_v0_inner = Some(v0);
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
                let v0_l = v0.clone().autodiff().require_grad();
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
                    false,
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

        // 4. Chunked LM-Head + MTP forward/backward
        let t_bwd = Instant::now();
        let (total_loss, next_token_ce, mtp_ce, mut dx, d_emb_mtp) =
            self.run_heads_and_backward(hidden_inner, emb_inner, &targets_flat, batch, seq_len);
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
            for (rev_i, stage) in stages[..split].iter().enumerate().rev() {
                let t_s = Instant::now();
                let saved = saved_inputs.pop().expect("saved stage boundary");
                let f_cache = saved_fused.pop().unwrap_or(StageFusedCache::None);
                let x_f32 = if saved.dtype() == DType::F32 {
                    saved
                } else {
                    saved.cast(DType::F32)
                };

                // Fast path: 100% Zero-Autodiff Fused DeltaNet Block Backward (Kernel #2 + #4)
                if let Stage::Block {
                    prefix,
                    loop_idx,
                    uses_deltanet: true,
                    ..
                } = stage
                {
                    let dn_cached = match f_cache {
                        StageFusedCache::DeltaNet(s) => Some(s),
                        _ => None,
                    };
                    dx = self.backward_deltanet_block_zero_ad(prefix, *loop_idx, x_f32, dx, dn_cached);
                    self.maybe_flush_gpu_grads();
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
                    dx = self.backward_gqa_block_zero_ad(
                        prefix,
                        *loop_idx,
                        *is_first_gqa,
                        *accept_v_res,
                        x_f32,
                        dx,
                        first_v0_inner.clone(),
                        &mut d_v0_acc,
                        gqa_cached,
                    );
                    self.maybe_flush_gpu_grads();
                    if trace {
                        eprintln!(
                            "[trace] bwd(zero-ad-gqa) stage {rev_i}: {:?} {:.1}ms",
                            stage.param_prefix(),
                            t_s.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    continue;
                }

                let x_leaf = x_f32.autodiff().require_grad();
                let params = self.stage_params(&stage.param_prefix(), true);

                let entry_leaf = entry_anchor_ref.clone().autodiff().require_grad();
                let engram_leaf = engram_ctx
                    .as_ref()
                    .map(|(_, _, t)| t.clone().autodiff().require_grad());
                let v0_leaf = match stage {
                    Stage::Block { accept_v_res: true, .. } => {
                        first_v0_inner.clone().map(|v| v.autodiff().require_grad())
                    }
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
                        false,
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
                if trace {
                    eprintln!("[trace] bwd(ckpt) stage {rev_i}: {:?} {:.1}ms", stage.param_prefix(), t_s.elapsed().as_secs_f64() * 1000.0);
                }
            }

            // 6. Embedding backward directly on GPU when split > 0
            let d_emb_total = match d_emb_mtp {
                Some(de_mtp) => dx.add(de_mtp),
                None => dx,
            };
            let wte_leaf = self.gpu_params[WTE].clone().autodiff().require_grad();
            let mut emb_re = embedding(wte_leaf.clone().reshape([self.spec.vocab_size, d]), ids_gpu);
            if emb_re.dtype() != DType::F32 {
                emb_re = emb_re.cast(DType::F32);
            }
            let mut g_emb = emb_re.mul(d_emb_total.autodiff()).sum().backward();
            if let Some(dw_emb) = wte_leaf.grad_remove(&mut g_emb) {
                self.add_gpu_grad(WTE, dw_emb);
            }
        }

        if self.stream_grads_to_host {
            self.flush_gpu_grads_to_host();
        }

        // 5. Scatter CPU-Engram gradient if active (single deferred GPU->CPU read after backward!)
        if let (Some((h2, h3, _)), Some(deg_gpu), Some(tbl)) =
            (engram_ctx, d_engram_gpu, self.engram_table.as_mut())
        {
            let deg = download_f32(deg_gpu);
            tbl.scatter_grad(&h2, &h3, &deg);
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

    fn optimizer_step(&mut self, grad_scale: f32) -> Result<OptimizerStepReport> {
        // 1. Download any remaining GPU-resident grads ONCE per optimizer step
        self.flush_gpu_grads_to_host();

        // 2. Dynamic FP16 GradScaler overflow guard (check BEFORE mutating master weights!)
        let found_inf = self.host_optim.has_non_finite_grads()
            || self
                .engram_table
                .as_ref()
                .is_some_and(|tbl| tbl.has_non_finite_grads());

        if found_inf {
            self.host_optim.zero_grads();
            if let Some(tbl) = self.engram_table.as_mut() {
                tbl.zero_grads();
            }
            let new_scale = self.grad_scaler.update(true);
            return Ok(OptimizerStepReport {
                step: self.host_optim.step_count,
                grad_norm: f64::NAN,
                grad_scale: new_scale,
                skipped_overflow: true,
                host_optim_ms: 0.0,
                weight_sync_ms: 0.0,
            });
        }

        // 3. Unscale by active GradScaler factor & run parallel FP32 Master + AdamW on CPU
        let eff_scale = grad_scale / self.grad_scaler.scale();
        let (grad_norm, host_optim_ms) = self.host_optim.step(eff_scale);

        // 4. Sparse Engram AdamW on CPU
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

        // 5. Sync updated weights back to GPU ONCE in compute_dtype (drop old slab first!)
        let t_sync = Instant::now();
        for (name, slot) in &self.host_optim.slots {
            if slot.frozen {
                continue;
            }
            let is_1d = self.is_1d_control.get(name).copied().unwrap_or(true);
            let target_dtype = if is_1d { DType::F32 } else { self.compute_dtype };
            self.gpu_params.remove(name);
            self.gpu_params.insert(
                name.clone(),
                upload_f32_1d(&slot.master, &self.device, target_dtype),
            );
        }
        let weight_sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;

        self.host_optim.zero_grads();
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
        self.gpu_grads.clear();
        self.pending_gpu_grad_bytes = 0;
        self.host_optim.zero_grads();
        if let Some(tbl) = self.engram_table.as_mut() {
            tbl.zero_grads();
        }
    }

    fn export_master_weights(&self) -> BTreeMap<String, Vec<f32>> {
        let mut out = BTreeMap::new();
        for (name, slot) in &self.host_optim.slots {
            out.insert(name.clone(), slot.master.clone());
        }
        if let Some(tbl) = &self.engram_table {
            out.insert("engram.table.weight".into(), tbl.weights.clone());
        }
        out
    }
}
