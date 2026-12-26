# Gate-0 Benchmark Summary (AMD Radeon AI PRO R9700, Crowd-v1.7 1.01B, T=2048)

**Verdict: GO on 100% Pure Rust + Burn 0.22 + CubeCL**

| Engine | Variant | Batch | Dtype | Cold Start | Steady tok/s | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch + FLA Triton | 3:1 Hybrid DeltaNet | 2 | BF16 | ~15s | 2,809.9 | 3.74 GiB |
| crowdgpt-rs (Hand-HIP) | 3:1 Hybrid DeltaNet | 1 | BF16 | ~10s | 2,685.9 | 6.03 GiB |
| PyTorch Pure-Torch WY | 3:1 Hybrid DeltaNet | 2 | BF16 | ~5s | 507.0 | 4.22 GiB |
| cg-model-burn-v2 (ROCm) | 3:1 Hybrid DeltaNet | 2 | BF16 | 259s | 1,825.4 | 6.22 GiB |
| cg-model-burn-v2 (ROCm) | Pure-GQA 28L Looped | 2 | BF16 | 261s | 2,268.8 | 6.52 GiB |
| cg-model-burn-v2 (Vulkan) | 3:1 Hybrid DeltaNet | 1 | F16 | 51s | 2,030.4 | 5.90 GiB |
| cg-model-burn-v2 (Vulkan) | 3:1 Hybrid DeltaNet | 2 | F16 | 56s | 2,130.9 | 6.29 GiB |
| cg-model-burn-v2 (Vulkan) | Pure-GQA 28L Looped | 2 | F16 | 42s | 2,743.3 | 7.43 GiB |

Math parity vs PyTorch `modeling_crowd_v1_7.py` (all 125 tensors):
- CPU F32: loss_diff=9.54e-7, grad_rel_l2=4.96e-7 (PASS)
- ROCm F32: loss_diff=0.0, grad_rel_l2=5.67e-7 (PASS)
- Vulkan F32: loss_diff=4.77e-7, grad_rel_l2=4.76e-7 (PASS)
- Vulkan F16: loss_diff=7.15e-6, grad_rel_l2=0.0012 (PASS)
- ROCm BF16: loss_diff=5.87e-5, grad_rel_l2=0.0127 (PASS)
