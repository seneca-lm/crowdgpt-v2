use crate::device::PrecisionMode;
use cg_proto::ModelSpec;
use serde::{Deserialize, Serialize};

/// Static memory & chunking plan computed BEFORE allocating GPU tensors so Burn never hits OOM panic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramBudgetPlan {
    pub vram_limit_bytes: u64,
    pub compute_precision: PrecisionMode,
    pub micro_batch: usize,
    pub seq_len: usize,
    pub ce_chunk_tokens: usize,
    pub attn_tile: usize,
    pub checkpoint_blocks: bool,
    pub offload_optimizer_to_host: bool,
    pub offload_engram_to_host: bool,
    /// When true, flushes per-stage gradients from GPU to Host RAM right after each block's
    /// backward pass so 2B+ models fit comfortably inside an 8 GB VRAM floor (dropping peak
    /// GPU gradient residency from 6.4+ GiB down to ~0.5 GiB).
    pub stream_grads_to_host: bool,
    pub est_gpu_weights_bytes: u64,
    pub est_gpu_grad_scratch_bytes: u64,
    pub est_gpu_activations_bytes: u64,
    pub est_gpu_peak_bytes: u64,
    pub est_host_ram_bytes: u64,
    pub fits_budget: bool,
}

pub struct VramBudgetPlanner;

impl VramBudgetPlanner {
    pub fn plan(
        spec: &ModelSpec,
        vram_limit_bytes: u64,
        precision: PrecisionMode,
        requested_batch: usize,
        seq_len: usize,
    ) -> VramBudgetPlan {
        let elem_bytes = precision.bytes_per_element() as u64;
        let core_params = spec.core_param_count() as u64;
        let engram_params = spec.engram_table_param_count() as u64;

        // GPU-resident weights in compute dtype (BF16/F16 = 2B, F32 = 4B)
        let est_gpu_weights_bytes = core_params * elem_bytes;

        // Host RAM: FP32 master + AdamW m + AdamW v (12 B/param) + Engram table + AdamW (12 B/param)
        let offload_optimizer_to_host = vram_limit_bytes < 20 * 1024 * 1024 * 1024;
        let offload_engram_to_host = spec.engram.is_some();
        // Auto-enable per-stage host gradient streaming whenever resident weights + full FP32
        // GPU gradients + 1.5 GiB activation/runtime headroom exceed the target VRAM ceiling.
        // Leaves 1B models on 8 GB and 2B models on 24 GB completely unstreamed (max speed!),
        // while allowing 2B Looped Dense to run cleanly inside 8 GB VRAM!
        let stream_grads_to_host =
            est_gpu_weights_bytes + core_params * 4 + 1_500_000_000 > vram_limit_bytes;

        // When optimizer is offloaded, GPU holds at most one block's autodiff graph + persistent
        // BF16/FP32 gradient accumulator or streaming grad buffer.
        // In our Gate-0 resident-weight engine:
        // - GPU holds resident compute weights (core_params * elem_bytes)
        // - Block-level activation checkpointing keeps only boundary activations:
        //   (effective_layers + 4) * B * T * D * elem_bytes
        // - Single-block backward workspace + chunked CE logits ([ce_chunk, vocab] * 4B)
        let mut micro_batch = requested_batch.max(1);
        // For large vocabularies (e.g. Crowd-v1.7 V=65,536):
        // - >=14 GiB GPUs (RTX 4080/5080 16GB, RTX 4090/5090, R9700): `ce_chunk_tokens = 1024`
        //   halves the 201 MiB `embed_tokens` weight re-reads across LM+MTP heads for only +128 MiB VRAM!
        // - 8-12 GiB GPUs stay at `512` to preserve strict VRAM headroom.
        // Optional `CG_CE_CHUNK` env override lets benchmarks test 512/1024/2048 directly.
        let mut ce_chunk_tokens = if let Some(ov) = std::env::var("CG_CE_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 128)
        {
            ov
        } else if spec.vocab_size >= 32768 {
            if vram_limit_bytes >= 14 * 1024 * 1024 * 1024 {
                1024
            } else {
                512
            }
        } else if vram_limit_bytes >= 20 * 1024 * 1024 * 1024 {
            spec.chunked_ce_tokens.max(2048).min(4096)
        } else {
            spec.chunked_ce_tokens.max(1024).min(2048)
        };
        // Keep `attn_tile = 512` on >9 GiB GPUs: for T=1024, 512x512 tiles keep S+dP (32 MB)
        // inside GPU L2 cache (e.g. RTX 5080 64 MB L2) AND skip the entire upper-right 512x512
        // causal zero quadrant (25% fewer attention GEMM FLOPs vs tile=1024!).
        let mut attn_tile = if vram_limit_bytes <= 9 * 1024 * 1024 * 1024 {
            256
        } else {
            512
        };

        let safe_ceiling = (vram_limit_bytes as f64 * 0.88) as u64;

        let estimate = |b: usize, ce_chunk: usize, tile: usize| -> (u64, u64, u64) {
            let boundary_count = (spec.effective_layers() + 6) as u64;
            let boundary_bytes =
                boundary_count * (b as u64) * (seq_len as u64) * (spec.hidden_size as u64) * elem_bytes;
            // Single-block transient graph + attention tile + chunked CE logits (FP32)
            let attn_bytes = (b as u64)
                * (spec.num_attention_heads as u64)
                * (tile as u64)
                * (seq_len as u64)
                * 4
                * 3;
            // Fused CubeCL CE+ZLoss stores only logits + d_logits in compute_dtype (no FP32 log_softmax tape!)
            let ce_bytes = (ce_chunk as u64) * (spec.vocab_size as u64) * elem_bytes * 2;
            // Peak single-block MLP/proj activation + grad scratch
            let block_scratch = (b as u64)
                * (seq_len as u64)
                * (spec.intermediate_size as u64)
                * 4
                * 6;
            let act_bytes = boundary_bytes + attn_bytes.max(ce_bytes).max(block_scratch);
            // Gradient accumulator on GPU (full FP32 when comfortable, batched half-precision
            // host-streamed on tight VRAM so at most ~384-512 MiB of grads reside on GPU at once)
            let grad_bytes = if stream_grads_to_host {
                let emb_grad = (spec.vocab_size as u64) * (spec.hidden_size as u64) * elem_bytes;
                emb_grad.max(384 * 1024 * 1024)
            } else {
                core_params * 4
            };
            // Runtime allocator & CubeCL cache overhead (~450 MB)
            let runtime_overhead = 450 * 1024 * 1024;
            let peak = est_gpu_weights_bytes + act_bytes + grad_bytes + runtime_overhead;
            (grad_bytes, act_bytes, peak)
        };

        let (mut grad_bytes, mut act_bytes, mut peak) = estimate(micro_batch, ce_chunk_tokens, attn_tile);

        // Deterministically step down chunking & micro-batch before ever risking OOM
        while peak > safe_ceiling && ce_chunk_tokens > 128 {
            ce_chunk_tokens /= 2;
            (grad_bytes, act_bytes, peak) = estimate(micro_batch, ce_chunk_tokens, attn_tile);
        }
        while peak > safe_ceiling && attn_tile > 128 {
            attn_tile /= 2;
            (grad_bytes, act_bytes, peak) = estimate(micro_batch, ce_chunk_tokens, attn_tile);
        }
        while peak > safe_ceiling && micro_batch > 1 {
            micro_batch /= 2;
            (grad_bytes, act_bytes, peak) = estimate(micro_batch, ce_chunk_tokens, attn_tile);
        }

        let est_host_ram_bytes =
            (core_params + engram_params) * 12 + (core_params * 4);

        VramBudgetPlan {
            vram_limit_bytes,
            compute_precision: precision,
            micro_batch,
            seq_len,
            ce_chunk_tokens,
            attn_tile,
            checkpoint_blocks: true,
            offload_optimizer_to_host,
            offload_engram_to_host,
            stream_grads_to_host,
            est_gpu_weights_bytes,
            est_gpu_grad_scratch_bytes: grad_bytes,
            est_gpu_activations_bytes: act_bytes,
            est_gpu_peak_bytes: peak,
            est_host_ram_bytes,
            fits_budget: peak <= vram_limit_bytes,
        }
    }
}
