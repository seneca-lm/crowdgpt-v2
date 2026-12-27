use anyhow::{Result, bail};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use burn::tensor::DeviceKind;
use burn::tensor::{DType, Device};
use cg_engine::{BackendChoice, EngineCapabilities, PrecisionMode};

pub fn open_device(
    choice: BackendChoice,
    requested_precision: PrecisionMode,
    vram_budget_bytes: Option<u64>,
) -> Result<(Device, EngineCapabilities)> {
    let (device, backend_label) = match choice {
        BackendChoice::Cpu => (Device::flex(), "burn-cpu".to_string()),
        #[cfg(feature = "rocm")]
        BackendChoice::Rocm(idx) => (Device::rocm(idx), format!("burn-rocm:{idx}")),
        #[cfg(not(feature = "rocm"))]
        BackendChoice::Rocm(_) => bail!("rocm feature was not compiled into this binary"),
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda(idx) => (Device::cuda(idx), format!("burn-cuda:{idx}")),
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda(_) => bail!("cuda feature was not compiled into this binary"),
        #[cfg(feature = "vulkan")]
        BackendChoice::Vulkan(idx) => {
            if idx == 0 {
                (
                    Device::vulkan(DeviceKind::DefaultDevice),
                    "burn-vulkan:0".to_string(),
                )
            } else {
                (
                    Device::vulkan(DeviceKind::DiscreteGpu(idx)),
                    format!("burn-vulkan:{idx}"),
                )
            }
        }
        #[cfg(not(feature = "vulkan"))]
        BackendChoice::Vulkan(_) => bail!("vulkan feature was not compiled into this binary"),
        #[cfg(feature = "metal")]
        BackendChoice::Metal => (
            Device::metal(DeviceKind::DefaultDevice),
            "burn-metal".to_string(),
        ),
        #[cfg(not(feature = "metal"))]
        BackendChoice::Metal => bail!("metal feature was not compiled into this binary"),
        BackendChoice::Auto => {
            #[cfg(feature = "metal")]
            {
                (
                    Device::metal(DeviceKind::DefaultDevice),
                    "burn-metal".to_string(),
                )
            }
            #[cfg(all(not(feature = "metal"), feature = "cuda"))]
            {
                (Device::cuda(0), "burn-cuda:0".to_string())
            }
            #[cfg(all(not(feature = "metal"), not(feature = "cuda"), feature = "rocm"))]
            {
                (Device::rocm(0), "burn-rocm:0".to_string())
            }
            #[cfg(all(
                not(feature = "metal"),
                not(feature = "cuda"),
                not(feature = "rocm"),
                feature = "vulkan"
            ))]
            {
                (
                    Device::vulkan(DeviceKind::DefaultDevice),
                    "burn-vulkan:0".to_string(),
                )
            }
            #[cfg(all(
                not(feature = "metal"),
                not(feature = "cuda"),
                not(feature = "rocm"),
                not(feature = "vulkan")
            ))]
            {
                (Device::flex(), "burn-cpu".to_string())
            }
        }
    };

    let is_cpu = device.identity().is_none();
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut device_name = device
        .identity()
        .map_or_else(|| "CPU (Burn Flex)".to_string(), |id| id.name);

    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut supports_bf16 = !is_cpu && device.supports_dtype(DType::BF16);
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut supports_f16 = !is_cpu && device.supports_dtype(DType::F16);

    // NVIDIA CUDA architecture guard (Pascal sm_60 -> Blackwell RTX 50-series sm_120):
    // - BF16 Tensor Cores require Ampere sm_80+ (RTX 30xx/40xx/50xx, A100/H100).
    // - Fast FP16 requires Pascal sm_60+ / Turing sm_75+ (GTX 10/16/RTX 20 use F16/F32 cleanly).
    #[cfg(feature = "cuda")]
    if let Some(cuda_idx) = match choice {
        BackendChoice::Cuda(i) => Some(i),
        BackendChoice::Auto if backend_label.starts_with("burn-cuda:") => Some(0),
        _ => None,
    } {
        if let Some((maj, min)) = crate::kernels::native_blas::cuda_compute_capability(cuda_idx) {
            if maj < 8 {
                supports_bf16 = false;
            }
            if maj < 6 {
                supports_f16 = false;
            }
            device_name = format!("{device_name} (sm_{maj}{min})");
        }
    }

    let active_precision = match requested_precision {
        PrecisionMode::Auto => {
            if supports_bf16 {
                PrecisionMode::Bf16
            } else if supports_f16 {
                PrecisionMode::F16
            } else {
                PrecisionMode::F32
            }
        }
        PrecisionMode::Bf16 => {
            if supports_bf16 {
                PrecisionMode::Bf16
            } else {
                bail!("requested bf16, but device '{device_name}' ({backend_label}) does not support BF16");
            }
        }
        PrecisionMode::F16 => {
            if supports_f16 {
                PrecisionMode::F16
            } else {
                bail!("requested f16, but device '{device_name}' ({backend_label}) does not support F16");
            }
        }
        PrecisionMode::F32 => PrecisionMode::F32,
    };

    let caps = EngineCapabilities {
        backend: backend_label,
        device_name,
        supports_bf16,
        supports_f16,
        active_precision,
        vram_budget_bytes,
    };

    Ok((device, caps))
}

pub fn burn_dtype(mode: PrecisionMode) -> DType {
    match mode {
        PrecisionMode::Bf16 => DType::BF16,
        PrecisionMode::F16 => DType::F16,
        PrecisionMode::F32 | PrecisionMode::Auto => DType::F32,
    }
}

pub fn list_physical_devices() -> Vec<serde_json::Value> {
    Device::enumerate_physical()
        .into_iter()
        .enumerate()
        .map(|(index, gpu)| {
            serde_json::json!({
                "index": index,
                "name": gpu.name,
                "pci_address": gpu.physical.pci_address.map(|a| a.to_string()),
                "vendor": gpu.physical.vendor.map(|v| v.to_string()),
            })
        })
        .collect()
}
