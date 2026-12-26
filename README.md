# CrowdGPT v2 — Pure-Rust Decentralized LLM Training Stack

Greenfield **100 % Pure-Rust** decentralized LLM training stack built on **Burn 0.22 + CubeCL 0.11**, targeting all 5 volunteer GPU platforms (**NVIDIA CUDA, Linux AMD ROCm, Windows AMD Vulkan, Intel Arc Vulkan, Apple Silicon Metal**) with an **8 GB VRAM floor** and automatic **≥ 12 GB unlocked VRAM caching**.

## Workspace Architecture (13 Crates)

| Crate / Tool | Role |
| :--- | :--- |
| `crates/cg-proto` | Declarative `ModelSpec` (GQA, 3:1 Gated DeltaNet, Looping + FiLM + Value-Res, CPU-Engram, MTP, MoE-FFN-Slot), Ed25519 job tickets, Equal-Wall-Clock scheduler & staleness math |
| `crates/cg-engine` | `ComputeEngine` trait, multi-vendor device/precision policy, 8 GB VRAM budget planner, Rayon-parallel Host FP32 Master + AdamW, dynamic FP16 `GradScaler` |
| `crates/cg-model-burn` | 100 % zero-autodiff block execution with 4 portable CubeCL kernel suites (Fused CE+ZLoss, Chunkwise WY DeltaNet, Hybrid WMMA FlashAttention-2, Fused RMSNorm/SwiGLU/RoPE), zero-autodiff MoE-FFN-Slot (`FrozenAnchorDelta` & `TopKSparse`), native HF `safetensors` I/O + Crowd-v1.7 flat-blob importer, pure-Rust FP64 gradcheck suite |
| `crates/cg-codec` | `CGPT2` hybrid wire format (lossless FP32 1D controls + scaled Block-INT4 `g=32` + parallel chunked Zstd + optional Top-K block sparsity + incremental Checkpoint-Diffs) |
| `crates/cg-data` | Zero-copy binary token shards (`CGS1`) with SHA-256 verification and dataset filter-audit headers |
| `crates/cg-storage` | Decoupled Data Plane: `LocalObjectStore` (HMAC-SHA256 presigned HTTP URLs) & pure-Rust AWS SigV4 `S3ObjectStore` (Cloudflare R2 / S3 / MinIO) |
| `crates/cg-verify` | 3-Layer Defense-in-Depth (Layer 1 CPU norm/momentum filter, Layer 2 GPU Holdout-Canary Loss-Gate, Layer 3 Spot-Audit replay) + Delay-Compensated Outer-Nesterov |
| `crates/cg-coord` | `crowdgpt-coord` — Axum HTTP/JSON Control Plane + SQLite WAL + Equal-Wall-Clock scheduler + incremental diff chain resolver |
| `crates/cg-agg` | `crowdgpt-agg` — GPU Verifier & Aggregator daemon (`model.safetensors`, `CGPT2` diffs & `nutrition.json`) |
| `crates/cg-client` | `crowdgpt-client` — Single-binary volunteer worker (`check`, `bench`, `train` with `ratatui` TUI + embedded local Web Dashboard on `127.0.0.1:7860` + Gaming/Activity auto-pause + Ed25519 self-updater) |
| `tools/cg-bench` | Throughput, peak VRAM, PyTorch parity, `safetensors` checkpoint & 661M `CGPT2` codec benchmark CLI |
| `tools/cg-sharder` | Binary `CGS1` shard builder with mandatory multilingual FineWeb2-HQ vulgarity/erotica content-filter audit gate |
| `tools/cg-stress` | Phase-3 real-GPU stress harness (`fleet` Sync vs. Async vs. DiLoCo v2, `poisoning` 4/4 defense, `moe100m`) |

## Quick Start

```bash
# Run full workspace test suite (24 tests: FP64 gradcheck, CGPT2, E2E + 4/4 poisoning, FineWeb2-HQ filter, Web-UI, updater)
cargo test --workspace --release

# 1. Start Coordinator (single-box dev mode with local presigned Data Plane)
cargo run --release -p cg-coord -- --listen 0.0.0.0:8080 --preset v17 --bootstrap-dev

# 2. Start GPU Verifier / Aggregator
cargo run --release -p cg-agg -- --coord http://127.0.0.1:8080 --preset v17 --device vulkan:0 --dtype f16

# 3. Start Volunteer Client (interactive TUI + local Web UI at http://127.0.0.1:7860)
cargo run --release -p cg-client -- train --coord http://127.0.0.1:8080 --preset v17 --device vulkan:0 --dtype f16 --auto-calibrate --rounds 0
```

## FineWeb2-HQ Dataset Policy

Before building any new FineWeb2-HQ (`epfml/FineWeb2-HQ`, `fineweb2hq_*`) training shard, run the mandatory multilingual content-filter audit gate:

```bash
cargo run --release -p cg-sharder -- audit-filter
```
