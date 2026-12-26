"""Gate-0 PyTorch Oracle & R9700 Baseline Benchmark for CrowdGPT v2.

Modes:
  1. --export-golden <out.json> : Exports deterministic tiny Crowd-v1.7 forward+backward
     tensors & gradients (all features active: Entry/Core/Exit, GQA + Gated DeltaNet 3:1,
     Looping + FiLM + Value Residual, Engram, MTP) for exact Burn parity testing.
  2. --bench-v17 : Benchmarks real production 1.01B Crowd-v1.7 on GPU (BF16 + activation
     checkpointing + chunked CE), testing both pure-PyTorch Chunkwise-WY DeltaNet and
     optional fla-core Triton DeltaNet for fair Gate-0 apples-to-apples comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def load_v17_modules(model_dir: str):
    sys.path.insert(0, model_dir)
    from configuration_crowd_v1_7 import CrowdV17Config
    from modeling_crowd_v1_7 import CrowdV17ForCausalLM, chunked_cross_entropy
    return CrowdV17Config, CrowdV17ForCausalLM, chunked_cross_entropy


def export_golden(model_dir: str, out_path: str):
    CrowdV17Config, CrowdV17ForCausalLM, _ = load_v17_modules(model_dir)
    os.environ["CROWD_V1_7_DISABLE_FLA"] = "1"
    torch.manual_seed(42)

    cfg = CrowdV17Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_entry_layers=2,
        num_core_layers=4,
        num_exit_layers=2,
        num_loops=2,
        max_loops=3,
        max_position_embeddings=256,
        native_context_length=128,
        rope_theta=50000.0,
        rms_norm_eps=1e-6,
        qk_norm=True,
        use_loop_film=True,
        use_value_residual=True,
        use_deltanet=True,
        deltanet_full_every=4,
        deltanet_chunk_size=16,
        engram_buckets=127,
        engram_dim=32,
        engram_layer=1,
        mtp_weight=0.2,
        z_loss_weight=1e-4,
        chunked_ce_tokens=32,
        tie_word_embeddings=True,
    )
    model = CrowdV17ForCausalLM(cfg).float()
    # Non-zero init for gates so all paths have rich non-zero gradients
    with torch.no_grad():
        model.engram.gate.fill_(0.25)
        model.loop_cond.loop_emb.normal_(0.0, 0.05)
        for blk in model.core_blocks:
            if blk.loop_film_attn is not None:
                blk.loop_film_attn.normal_(0.0, 0.05)
            if blk.loop_film_mlp is not None:
                blk.loop_film_mlp.normal_(0.0, 0.05)
        for name, p in model.named_parameters():
            if name.endswith("v_res_alpha"):
                p.fill_(0.3)

    b, t = 2, 32
    tokens = torch.randint(0, cfg.vocab_size, (b, t + 1), dtype=torch.long)

    # Standard HF causal shift on [B, T+1] is strictly causal -> identical loss & grads to
    # running backbone on [B, T] predicting tokens[:, 1:] and MTP predicting tokens[:, 2:].
    out = model(input_ids=tokens, labels=tokens, use_cache=False, return_logits=False)
    loss = out.loss
    loss.backward()

    params_dict = {}
    grads_dict = {}
    for name, p in model.named_parameters():
        params_dict[name] = p.detach().cpu().float().reshape(-1).tolist()
        grads_dict[name] = (
            p.grad.detach().cpu().float().reshape(-1).tolist()
            if p.grad is not None
            else [0.0] * p.numel()
        )

    payload = {
        "batch": b,
        "seq_len": t,
        "tokens": tokens.reshape(-1).tolist(),
        "loss": float(loss.detach().cpu().item()),
        "parameters": params_dict,
        "gradients": grads_dict,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(json.dumps({
        "status": "exported",
        "path": out_path,
        "loss": payload["loss"],
        "param_tensors": len(params_dict),
        "total_params": sum(len(v) for v in params_dict.values()),
    }))


def bench_v17(model_dir: str, batch: int, seq_len: int, warmup: int, steps: int, disable_fla: bool, dtype_str: str):
    if disable_fla:
        os.environ["CROWD_V1_7_DISABLE_FLA"] = "1"
    else:
        os.environ.pop("CROWD_V1_7_DISABLE_FLA", None)

    CrowdV17Config, CrowdV17ForCausalLM, _ = load_v17_modules(model_dir)
    device = torch.device("cuda:0")
    torch.manual_seed(1)

    cfg = CrowdV17Config()
    cfg.chunked_ce_tokens = 512
    model = CrowdV17ForCausalLM(cfg)
    model.gradient_checkpointing_enable()
    if hasattr(model, "engram") and model.engram is not None:
        model.engram.set_cpu_offload(True)

    compute_dtype = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype_str]
    # Keep engram table on CPU, move core to GPU in compute dtype (matching resident-weight v2)
    for name, mod in model.named_children():
        if name == "engram":
            mod.norm.to(device=device, dtype=torch.float32)
            mod.proj.to(device=device, dtype=compute_dtype)
            mod.gate.data = mod.gate.data.to(device=device, dtype=torch.float32)
            mod.table.to("cpu")
        else:
            mod.to(device=device, dtype=compute_dtype)

    tokens = torch.randint(0, cfg.vocab_size, (batch, seq_len + 1), device=device, dtype=torch.long)

    def run_microstep():
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(compute_dtype != torch.float32)):
            out = model(input_ids=tokens, labels=tokens, use_cache=False, return_logits=False)
            loss = out.loss
        loss.backward()
        return float(loss.detach().cpu().item())

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        _ = run_microstep()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        last_loss = run_microstep()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    reserved_vram_mib = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
    total_tokens = batch * seq_len * steps
    tok_s = total_tokens / elapsed
    ms_per_step = (elapsed / steps) * 1000.0

    print(json.dumps({
        "engine": "pytorch",
        "device": torch.cuda.get_device_name(device),
        "fla_disabled": disable_fla,
        "dtype": dtype_str,
        "batch": batch,
        "seq_len": seq_len,
        "steps": steps,
        "ms_per_step": round(ms_per_step, 2),
        "tok_s": round(tok_s, 1),
        "peak_alloc_mib": round(peak_vram_mib, 1),
        "peak_reserved_mib": round(reserved_vram_mib, 1),
        "last_loss": round(last_loss, 4),
    }, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--export-golden", type=str, default=None)
    p.add_argument("--bench-v17", action="store_true")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--disable-fla", action="store_true")
    p.add_argument("--dtype", choices=["bf16", "f16", "f32"], default="bf16")
    args = p.parse_args()

    if args.export_golden:
        export_golden(args.model_dir, args.export_golden)
    if args.bench_v17:
        bench_v17(args.model_dir, args.batch, args.seq_len, args.warmup, args.steps, args.disable_fla, args.dtype)


if __name__ == "__main__":
    main()
