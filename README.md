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

## R9700 profile for Crowd-v1.7

On Linux, the ROCm engine checks the Radeon AI PRO R9700 at model load. It requires the standard Crowd-v1.7 model, BF16, batch 2, sequence length 4096, GPU FP32 AdamW, and at least 31 GiB in **both** the configured budget and current free VRAM. It maps the logical HIP device to its PCI address before checking available VRAM. Unknown devices, missing telemetry, smaller budgets and unsupported training shapes keep the standard planner. The engine logs the selected profile, number of cached blocks, FFN cache and CE chunk size at startup.

Set `CG_R9700_PROFILE` to compare profiles. Explicit settings for `CG_CACHE_BLOCKS`, `CG_CE_CHUNK`, `CG_ACT_COMPRESS`, `CG_GPU_OPTIM` or `CG_MICRO_BATCH` take precedence and disable the profile.

| Setting | Block cache | FFN activations | CE chunk |
| --- | --- | --- | --- |
| `off` | Standard planner | Standard planner | Standard planner |
| `cache` | 28 | Recompute | 2048 |
| `ffn` | 28 | Keep | 2048 |
| `ffn1024` | 28 | Keep | 1024 |
| `auto` (default) | Same as `ffn1024` when eligible | | |

For an offline comparison, use a matching pair of the v1.7 flat model and engram files. Supply the same little-endian uint16 windows in each run, two 4097-token windows per microstep. The example uses logical ROCm device 0, so expose only the intended card to the process.

```bash
cargo build --release --locked -p cg-bench --example r9700 --no-default-features --features rocm
export ROCR_VISIBLE_DEVICES=1  # choose the physical card for this test
for profile in off cache ffn ffn1024; do
  CG_R9700_PROFILE="$profile" target/release/examples/r9700 \
    --model "$MODEL" --engram "$ENGRAM" --windows "$WINDOWS" \
    --steps 48 --expect "$profile" || break
done
```

The example counts training and optimizer time after eight warm-up microsteps. It aborts on a profile mismatch, non-finite loss or skipped optimizer update. Use `--write-reference PATH` on the first run and `--compare PATH` on the others to compare the full FP32 weight changes. Use a new local file with about 4 GB available and keep it private. The reference contains model updates. No data is sent to a coordinator.

### Optional microbatch calibration

The default follows the assignment. When the coordinator explicitly sends
`crossCheck.flexibleMicrobatch=true` on a seeded task, you can set
`CROWDGPT_COHORT_MICROBATCH` to `1`, `2`, `4`, `8` or `auto`. The client preserves
the number and order of samples, the effective batch and any partial final update.
It keeps the assigned layout when either the total or the accumulation window
cannot be split evenly. Larger batches can reduce the activation cache and
change the optimizer selected by the memory planner.

To calibrate an idle Linux R9700, use the same offline inputs as above and
set `STATE` to the directory passed to the client's `--state-dir`. Expose just
that card as logical `rocm:0`. Keep manual memory overrides unset.

```bash
target/release/examples/r9700 --model "$MODEL" --engram "$ENGRAM" \
  --windows "$WINDOWS" --steps 48 --tune "$STATE"
export CROWDGPT_COHORT_MICROBATCH=auto
```

The example runs each layout in a fresh process with the same sample count.
It excludes the first optimizer step from speed, rejects optimizer changes and
mean CE deviations over 0.01, and requires a speed gain above 2% to switch.
The measurements stay in `cohort-layout.json`. Auto checks the version, model,
device name and index, VRAM budget and sequence length. It applies to ROCm
BF16 or automatic precision with 16 samples per optimizer step. Recalibrate
after changing drivers, hardware or memory settings. Set `CG_PROFILE_COHORT=1`
to log throughput after the first optimizer step alongside the full training rate.

## Local container build and private CA support

Run the build script from the repository root on Linux with Rust 1.95 or newer.
It compiles the client on the host using `Cargo.lock`, copies only the binary
and Dockerfile into the build context, then checks the image version offline.
Rootless device access depends on the host's group and user namespace setup.

### CUDA with Docker or Podman

Install the NVIDIA driver and [configure GPU access](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)
for your container engine. Podman uses NVIDIA CDI. The image needs the host
CUDA toolkit (NVRTC and cuBLAS). Set `CUDA_HOME` if it lives outside `/usr/local/cuda`.
Choose one example. Both run an offline GPU check and leave training stopped.

**Docker**

```bash
./scripts/build-container.sh cuda cg-cuda:local
docker run --rm --gpus all \
  -v "$(readlink -f "${CUDA_HOME:-/usr/local/cuda}"):/usr/local/cuda:ro" \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib \
  cg-cuda:local --check --device cuda:0
```

**Podman**

```bash
CONTAINER_ENGINE=podman ./scripts/build-container.sh cuda cg-cuda:local
podman run --rm --device nvidia.com/gpu=all \
  -v "$(readlink -f "${CUDA_HOME:-/usr/local/cuda}"):/usr/local/cuda:ro" \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib \
  cg-cuda:local --check --device cuda:0
```

Look for `[check] ok` and your NVIDIA GPU name. To train, replace
`--check --device cuda:0` with your usual `run` arguments.
For HTTPS behind a private CA, see [Private CA certificates](#private-ca-certificates).

### ROCm with Docker

Build the image with `./scripts/build-container.sh rocm cg-r9700:local`.
This example uses ROCm in `/opt/rocm` and an AMD-provided device ID database.
Pick the render node for your GPU. If the
host has no AMD ID file, omit that mount and check the reported GPU name.
An outdated database may identify the card only as AMD Radeon Graphics,
which leaves the R9700 profile disabled. Use a writable state directory and
set `COORDINATOR` to the intended HTTPS server before starting this one-round run.

```bash
NODE=/dev/dri/renderD128
docker run --rm --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$NODE")" \
  --device /dev/kfd --device "$NODE" \
  -v "$(readlink -f /opt/rocm):/opt/rocm:ro" \
  -v /opt/amdgpu/share/libdrm/amdgpu.ids:/usr/share/libdrm/amdgpu.ids:ro \
  -v "${STATE:?}:/state" cg-r9700:local run --v17 --no-tui --no-web \
  --device rocm:0 --state-dir /state --server "${COORDINATOR:?}" --anon --rounds 1
```

### Private CA certificates

The HTTPS client uses both bundled WebPKI roots and native roots. On Linux,
set `SSL_CERT_FILE` to the absolute path of a trusted PEM bundle containing
your CA. For Docker or Podman, add these options before the image name
to pass the bundle to the client.

```bash
  -v "${SSL_CERT_FILE:?}:/tmp/ca.pem:ro" -e SSL_CERT_FILE=/tmp/ca.pem \
```

Mount only public CA certificates. TLS verification stays enabled.
The offline GPU check does not test HTTPS.

## FineWeb2-HQ Dataset Policy

Before building any new FineWeb2-HQ (`epfml/FineWeb2-HQ`, `fineweb2hq_*`) training shard, run the mandatory multilingual content-filter audit gate:

```bash
cargo run --release -p cg-sharder -- audit-filter
```
