# CrowdGPT v2 — Weg B: Custom CubeCL Kernel & 5k-Push Report

Ergebnis auf einer AMD Radeon AI PRO R9700 (`Crowd-v1.7 1.01B`, Pure Rust + Burn 0.22.1 + CubeCL 0.11.4):

- **8 GB VRAM Floor (`5.81 GiB` Peak):** `3,491 tok/s` (Vulkan FP16) / `3,437 tok/s` (ROCm BF16) — **+64% bis +88%** gegenüber Gate-0 Baseline (`2,131` / `1,825 tok/s`) und **+24% schneller** als PyTorch + `fla-core` Triton (`2,810 tok/s`).
- **24 GB VRAM Unlocked (`cache_fused_states = true`):**
  - Hybrid 3:1 `B=2, T=2048`: **`4,364 tok/s`** (Vulkan FP16, `13.33 GiB`) / **`4,207 tok/s`** (ROCm BF16, `16.25 GiB`).
  - Pure-GQA `B=2, T=2048`: **`4,929 tok/s`** (Peak `5,027`, Vulkan FP16, `11.07 GiB`) / **`5,078 tok/s`** (Peak `5,105`, ROCm BF16, `15.52 GiB`).
  - Hybrid 3:1 `B=2, T=4096`: **`3,824 tok/s`** (Vulkan FP16, `21.60 GiB`, **+43% schneller** als PyTorch + `fla-core` `2,667 tok/s`).
- **5-Backend Golden Parity (`v17_tiny.json`, 125 Tensoren):**
  - CPU F32: `loss_diff=9.54e-7`, `grad_rel_l2=5.06e-7` (PASS)
  - Vulkan F32: `loss_diff=4.77e-7`, `grad_rel_l2=5.05e-7` (PASS)
  - ROCm F32: `loss_diff=0.0`, `grad_rel_l2=4.97e-7` (PASS)
  - Vulkan F16: `loss_diff=1.10e-5`, `grad_rel_l2=0.00130` (PASS)
  - ROCm BF16: `loss_diff=8.58e-6`, `grad_rel_l2=0.01299` (PASS)

Siehe `crates/cg-model-burn/src/kernels/{fused_ce,fused_deltanet,fused_attn,fused_block_ops}.rs` und `crates/cg-model-burn/src/engine.rs`.
