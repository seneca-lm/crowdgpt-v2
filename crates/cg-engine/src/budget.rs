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

        // Optimizer residency policy:
        // - >= 22/25 GiB: full FP32 GPU-resident AdamW (`12.0 B/param`)
        // - >= 7.2 GiB on BF16 GPUs (8–16 GB: RTX 3060 Ti/3070/4060/4070/4080/5070/5080, RX 9070 XT):
        //   zero-duplication BF16 + low-16-bit residual 8-bit GPU AdamW (`4.03 B/param` = `2.67 GB`,
        //   `<= 1 FP32 ULP`, eliminates CPU `HostAdamW` spikes even on 8 GB BF16 GPUs!)
        // - >= 11 GiB on non-BF16 GPUs (FP16 12–16 GB): blockwise 8-bit GPU AdamW (`6.03 B/param`)
        // - < 7.2 GiB (6 GB floor) or non-BF16 < 11 GiB: host-offloaded Rayon FP32 AdamW (`HostAdamW`)
        let can_bf16res_gpu_optim = precision == PrecisionMode::Bf16
            && vram_limit_bytes >= (7.2 * 1024.0 * 1024.0 * 1024.0) as u64;
        let offload_engram_to_host = spec.engram.is_some();
        // Auto-enable per-stage host gradient streaming whenever resident weights + gradients
        // + activation/pool headroom exceed the target VRAM ceiling.
        // Leaves 1B BF16 models on >=8 GB (7.2 GiB usable) and 2B models on 24 GB completely
        // unstreamed (max speed + 100% GPU AdamW!), while keeping 6 GB / 8 GB FP16 / 2B-on-8GB
        // cards safely under budget even at full Crowd-v1.7 `T=4096`!
        let bf16_compact_grads =
            precision == PrecisionMode::Bf16 && vram_limit_bytes <= 14 * 1024 * 1024 * 1024;
        let full_grad_bytes = if bf16_compact_grads {
            core_params * 2
        } else {
            core_params * 4
        };
        let stream_grads_to_host =
            est_gpu_weights_bytes + full_grad_bytes + 3_500_000_000 > vram_limit_bytes
                || (!can_bf16res_gpu_optim
                    && core_params >= 100_000_000
                    && seq_len >= 4096
                    && vram_limit_bytes <= (8.5 * 1024.0 * 1024.0 * 1024.0) as u64);
        let offload_optimizer_to_host = stream_grads_to_host
            || !(can_bf16res_gpu_optim || vram_limit_bytes >= 11 * 1024 * 1024 * 1024);

        // When optimizer is offloaded, GPU holds at most one block's autodiff graph + persistent
        // BF16/FP32 gradient accumulator or streaming grad buffer.
        // In our Gate-0 resident-weight engine:
        // - GPU holds resident compute weights (core_params * elem_bytes)
        // - Block-level activation checkpointing keeps only boundary activations:
        //   (effective_layers + 4) * B * T * D * elem_bytes
        // - Single-block backward workspace + chunked CE logits ([ce_chunk, vocab] * 4B)
        // Micro-batch planning (`CG_MICRO_BATCH` override supported; capped to `requested_batch`):
        // - <= 9.0 GiB (8 GB cards): step down to `micro_batch = 1` for strict OOM safety.
        // - 10–18 GiB (RTX 3080 10G, RTX 3060/4070/5070 12G, RTX 4080/5080 16G, RX 9070 XT 16G)
        //   at `seq_len >= 4096` on 1B+ models: split `B=2` into `2 × B=1` (`v17_coord` runs exact
        //   chunks of `eff_b` with identical averaged gradients & loss). Halving per-block activation
        //   size jumps cached blocks from 3→12 (10 GB), 9→24 (12 GB), and 19→28/28 (16 GB), cutting
        //   backward recomputation for +5–10% live throughput (Issue #571) while keeping GPU AdamW!
        // - >= 20 GiB (24–96 GB cards): keep `requested_batch` (`B=2`), since all 28/28 blocks fit.
        let env_micro_batch = std::env::var("CG_MICRO_BATCH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 1);
        let mut micro_batch = if let Some(ov) = env_micro_batch {
            ov.min(requested_batch.max(1)).max(1)
        } else if core_params >= 100_000_000
            && seq_len >= 4096
            && requested_batch >= 2
            && vram_limit_bytes <= (18.0 * 1024.0 * 1024.0 * 1024.0) as u64
        {
            1
        } else {
            requested_batch.max(1)
        };
        // For large vocabularies (e.g. Crowd-v1.7 V=65,536):
        // - >=20 GiB GPUs (RTX 3090/4090/5090, R9700, PRO 5000/6000): `ce_chunk_tokens = 2048`
        //   (+1.0% repeatable speedup on B=2 T=4096 with abundant VRAM headroom, Issue #571).
        // - 14–19.9 GiB GPUs (16 GB cards, running B=1 split): `1024` avoids any VRAM cliff while
        //   matching 2048 speed at B=1.
        // - 8–12 GiB GPUs stay at `512` to preserve strict VRAM headroom.
        // Optional `CG_CE_CHUNK` env override lets benchmarks test 512/1024/2048 directly.
        let mut ce_chunk_tokens = if let Some(ov) = std::env::var("CG_CE_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 128)
        {
            ov
        } else if spec.vocab_size >= 32768 {
            if vram_limit_bytes >= 20 * 1024 * 1024 * 1024 {
                2048
            } else if vram_limit_bytes >= 14 * 1024 * 1024 * 1024 {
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
            // Gradient accumulator on GPU (FP32 normally, BF16 on <=14 GiB BF16 GPUs to unlock
            // 12 GB 8-bit GPU AdamW, or host-streamed on tight <=8 GB ceilings).
            let grad_bytes = if stream_grads_to_host {
                let emb_grad = (spec.vocab_size as u64) * (spec.hidden_size as u64) * elem_bytes;
                emb_grad.max(384 * 1024 * 1024)
            } else {
                full_grad_bytes
            };
            // Runtime allocator, CubeCL PoolArena & cuDNN/hipBLAS workspace overhead:
            // Keep conservative 900 MiB reserve when streaming/offloading on <=10 GiB;
            // GPU-resident AdamW tiers reserve additional `usable_bytes` headroom in `plan_high_vram_policy`.
            let runtime_overhead = if core_params >= 100_000_000 && seq_len >= 2048 {
                if offload_optimizer_to_host && vram_limit_bytes <= 10 * 1024 * 1024 * 1024 {
                    900 * 1024 * 1024
                } else {
                    640 * 1024 * 1024
                }
            } else {
                450 * 1024 * 1024
            };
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

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

    #[test]
    fn vram_budget_planner_unlocks_8gb_bf16_and_protects_6gb_and_fp16() {
        let v17 = ModelSpec::crowd_v1_7();

        // 8 GB BF16 (7.40 GiB usable): B=1, unstreamed BF16 grads, GPU-resident Bf16Residual8Bit eligible!
        let p8_bf16 = VramBudgetPlanner::plan(&v17, (7.40 * GIB) as u64, PrecisionMode::Bf16, 2, 4096);
        assert_eq!(p8_bf16.micro_batch, 1);
        assert!(!p8_bf16.stream_grads_to_host);
        assert!(!p8_bf16.offload_optimizer_to_host);
        assert!(p8_bf16.fits_budget);

        // 8 GB FP16 (7.40 GiB usable): stays safely on host-offloaded AdamW + streamed grads
        let p8_f16 = VramBudgetPlanner::plan(&v17, (7.40 * GIB) as u64, PrecisionMode::F16, 2, 4096);
        assert_eq!(p8_f16.micro_batch, 1);
        assert!(p8_f16.stream_grads_to_host);
        assert!(p8_f16.offload_optimizer_to_host);
        assert!(p8_f16.fits_budget);

        // 6 GB BF16 (5.50 GiB usable): stays safely on host-offloaded AdamW + streamed grads
        let p6_bf16 = VramBudgetPlanner::plan(&v17, (5.50 * GIB) as u64, PrecisionMode::Bf16, 2, 4096);
        assert_eq!(p6_bf16.micro_batch, 1);
        assert!(p6_bf16.stream_grads_to_host);
        assert!(p6_bf16.offload_optimizer_to_host);

        // 10–16 GB BF16 at T=4096: split `B=2` into `2 × B=1` (unlocks 12/24/28 cached blocks) + GPU AdamW
        let p10_bf16 = VramBudgetPlanner::plan(&v17, (9.50 * GIB) as u64, PrecisionMode::Bf16, 2, 4096);
        assert_eq!(p10_bf16.micro_batch, 1);
        assert!(!p10_bf16.stream_grads_to_host);
        assert!(!p10_bf16.offload_optimizer_to_host);

        let p16_bf16 = VramBudgetPlanner::plan(&v17, (15.39 * GIB) as u64, PrecisionMode::Bf16, 2, 4096);
        assert_eq!(p16_bf16.micro_batch, 1);
        assert_eq!(p16_bf16.ce_chunk_tokens, 1024);
        assert!(!p16_bf16.stream_grads_to_host);
        assert!(!p16_bf16.offload_optimizer_to_host);

        // 24 GB BF16 at T=4096: keeps B=2 (all 28/28 blocks already cached) and bumps ce_chunk=2048
        let p24_bf16 = VramBudgetPlanner::plan(&v17, (23.50 * GIB) as u64, PrecisionMode::Bf16, 2, 4096);
        assert_eq!(p24_bf16.micro_batch, 2);
        assert_eq!(p24_bf16.ce_chunk_tokens, 2048);
        assert!(!p24_bf16.stream_grads_to_host);
        assert!(!p24_bf16.offload_optimizer_to_host);

        // 2B model on 8 GB BF16: auto-streams grads and offloads optimizer
        let m2b = ModelSpec::dense_2b_v2_candidate();
        let p2b_8 = VramBudgetPlanner::plan(&m2b, (7.40 * GIB) as u64, PrecisionMode::Bf16, 2, 4096);
        assert!(p2b_8.stream_grads_to_host);
        assert!(p2b_8.offload_optimizer_to_host);
    }
}
