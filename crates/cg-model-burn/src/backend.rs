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
        BackendChoice::Vulkan(idx) => open_vulkan_device(idx),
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
                open_vulkan_device(0)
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
    // - Fast FP16 Tensor Cores / 2:1 FP16 require Volta/Turing sm_70+ (RTX 20xx+, GTX 16xx sm_75).
    //   Pascal (GTX 10-series sm_61) only has 1/64-rate FP16, so force clean FP32 below sm_70.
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
            if maj < 7 {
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

/// Returns `"sm_XX"` ONLY when `choice` resolves to an NVIDIA CUDA backend (matching upstream
/// CrowdGPT `X-Client-Compute-Cap` pooling semantics where ROCm/Vulkan/Metal/CPU leave it empty).
pub fn cuda_compute_capability_tag(choice: BackendChoice) -> Option<String> {
    #[cfg(feature = "cuda")]
    {
        let idx = match choice {
            BackendChoice::Cuda(i) => Some(i),
            #[cfg(not(feature = "metal"))]
            BackendChoice::Auto => Some(0),
            _ => None,
        }?;
        let (maj, min) = crate::kernels::native_blas::cuda_compute_capability(idx)?;
        Some(format!("sm_{maj}{min}"))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = choice;
        None
    }
}

#[cfg(feature = "vulkan")]
#[derive(Clone, Copy)]
struct VulkanDeviceInfo {
    vram_bytes: u64,
    #[cfg(windows)]
    vendor_id: u32,
}

#[cfg(feature = "vulkan")]
struct VulkanProbe {
    discrete: Vec<VulkanDeviceInfo>,
    other: Vec<VulkanDeviceInfo>,
}

#[cfg(feature = "vulkan")]
fn probe_vulkan_devices() -> Option<VulkanProbe> {
    use core::ffi::{c_char, c_void};

    const VK_SUCCESS: i32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
    const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x1;

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const c_void,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: u32,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: u64,
        flags: u32,
        _pad: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C, align(8))]
    struct VkPhysicalDevicePropertiesHead {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        _rest: [u8; 2048],
    }

    type VkCreateInstanceFn =
        unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
    type VkDestroyInstanceFn = unsafe extern "system" fn(*mut c_void, *const c_void);
    type VkEnumeratePhysicalDevicesFn =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type VkGetPhysicalDevicePropertiesFn =
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDevicePropertiesHead);
    type VkGetPhysicalDeviceMemoryPropertiesFn =
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);

    #[cfg(windows)]
    let cands = &["vulkan-1.dll"][..];
    #[cfg(target_os = "macos")]
    let cands = &["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"][..];
    #[cfg(all(not(windows), not(target_os = "macos")))]
    let cands = &["libvulkan.so.1", "libvulkan.so"][..];

    let lib = cands
        .iter()
        .find_map(|name| unsafe { libloading::Library::new(name).ok() })?;

    unsafe {
        let create_inst = *lib.get::<VkCreateInstanceFn>(b"vkCreateInstance\0").ok()?;
        let destroy_inst = *lib.get::<VkDestroyInstanceFn>(b"vkDestroyInstance\0").ok()?;
        let enum_devs = *lib
            .get::<VkEnumeratePhysicalDevicesFn>(b"vkEnumeratePhysicalDevices\0")
            .ok()?;
        let get_props = *lib
            .get::<VkGetPhysicalDevicePropertiesFn>(b"vkGetPhysicalDeviceProperties\0")
            .ok()?;
        let get_mem_props = *lib
            .get::<VkGetPhysicalDeviceMemoryPropertiesFn>(b"vkGetPhysicalDeviceMemoryProperties\0")
            .ok()?;

        let info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: core::ptr::null(),
            flags: 0,
            p_application_info: core::ptr::null(),
            enabled_layer_count: 0,
            pp_enabled_layer_names: core::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: core::ptr::null(),
        };
        let mut instance: *mut c_void = core::ptr::null_mut();
        if create_inst(&info, core::ptr::null(), &mut instance) != VK_SUCCESS || instance.is_null() {
            return None;
        }

        let mut count: u32 = 0;
        if enum_devs(instance, &mut count, core::ptr::null_mut()) != VK_SUCCESS || count == 0 {
            destroy_inst(instance, core::ptr::null());
            return None;
        }
        let mut devs = vec![core::ptr::null_mut::<c_void>(); count as usize];
        if enum_devs(instance, &mut count, devs.as_mut_ptr()) != VK_SUCCESS {
            destroy_inst(instance, core::ptr::null());
            return None;
        }
        devs.truncate(count as usize);

        let mut discrete = Vec::new();
        let mut other = Vec::new();
        for &dev in &devs {
            let mut props: VkPhysicalDevicePropertiesHead = core::mem::zeroed();
            get_props(dev, &mut props);
            let mut mem: VkPhysicalDeviceMemoryProperties = core::mem::zeroed();
            get_mem_props(dev, &mut mem);
            let n_heaps = (mem.memory_heap_count as usize).min(16);
            let mut device_local_bytes = 0u64;
            for h in &mem.memory_heaps[..n_heaps] {
                if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                    device_local_bytes = device_local_bytes.saturating_add(h.size);
                }
            }
            if device_local_bytes > 0 {
                let info = VulkanDeviceInfo {
                    vram_bytes: device_local_bytes,
                    #[cfg(windows)]
                    vendor_id: props.vendor_id,
                };
                if props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
                    discrete.push(info);
                } else {
                    other.push(info);
                }
            }
        }

        destroy_inst(instance, core::ptr::null());
        Some(VulkanProbe { discrete, other })
    }
}

/// Returns `true` when the Vulkan loader exposes at least one discrete GPU (e.g. AMD Radeon RX,
/// Intel Arc, NVIDIA RTX), ensuring laptops/desktops with an iGPU always pick the dGPU first.
#[cfg(feature = "vulkan")]
fn vulkan_has_discrete_gpu() -> bool {
    static HAS_DGPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_DGPU.get_or_init(|| probe_vulkan_devices().is_some_and(|p| !p.discrete.is_empty()))
}

#[cfg(all(windows, feature = "vulkan"))]
fn vulkan_device_vendor_id(dev_idx: usize) -> Option<u32> {
    let p = probe_vulkan_devices()?;
    if !p.discrete.is_empty() {
        p.discrete
            .get(dev_idx)
            .or_else(|| p.discrete.first())
            .map(|d| d.vendor_id)
    } else {
        p.other
            .get(dev_idx)
            .or_else(|| p.other.first())
            .map(|d| d.vendor_id)
    }
}

#[cfg(feature = "vulkan")]
fn open_vulkan_device(idx: usize) -> (Device, String) {
    let kind = if vulkan_has_discrete_gpu() {
        DeviceKind::DiscreteGpu(idx)
    } else if idx == 0 {
        DeviceKind::DefaultDevice
    } else {
        DeviceKind::IntegratedGpu(idx)
    };

    // On Windows AMD (`vendor_id == 0x1002`), AMD's proprietary `amdvlk64.dll` Vulkan LLPC
    // compiler can segfault (`0xC0000005`) when compiling CubeCL's warp-specialized double-buffered
    // CMMA matmul (`OpCooperativeMatrixMulAddKHR` + `FusedMatmulArgs`) and can TDR-hang on
    // `Plane::NonUniformControlFlow` subgroup reductions. Route Windows AMD cleanly through
    // DirectX 12 (`cubecl::wgpu::Dx12` -> WGSL/HLSL/DXC, full native `F16` via `SHADER_F16`)
    // unless the user explicitly opts into raw Vulkan SPIR-V via `CG_WINDOWS_AMD_VULKAN=1`.
    #[cfg(windows)]
    {
        const PCI_VENDOR_AMD: u32 = 0x1002;
        let force_vk = std::env::var("CG_WINDOWS_AMD_VULKAN")
            .map(|v| matches!(v.as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        if !force_vk && vulkan_device_vendor_id(idx) == Some(PCI_VENDOR_AMD) {
            let wgpu_kind = match kind {
                DeviceKind::DiscreteGpu(i) => cubecl::wgpu::WgpuDeviceKind::DiscreteGpu(i),
                DeviceKind::IntegratedGpu(i) => cubecl::wgpu::WgpuDeviceKind::IntegratedGpu(i),
                _ => cubecl::wgpu::WgpuDeviceKind::DefaultDevice,
            };
            let wgpu_dev = cubecl::wgpu::WgpuDevice::new(wgpu_kind);
            match cubecl::wgpu::try_init_setup::<cubecl::wgpu::Dx12>(
                &wgpu_dev,
                cubecl::wgpu::RuntimeOptions::default(),
            ) {
                Ok(_) | Err(cubecl::wgpu::WgpuInitError::Registration { .. }) => {
                    return (Device::wgpu(kind), format!("burn-dx12:{idx}"));
                }
                Err(err) => {
                    eprintln!(
                        "[backend] Windows AMD DX12 init failed ({err:?}); falling back to Vulkan"
                    );
                }
            }
        }
    }

    (Device::vulkan(kind), format!("burn-vulkan:{idx}"))
}

#[cfg(feature = "vulkan")]
fn vulkan_device_vram_bytes(dev_idx: usize) -> Option<u64> {
    let p = probe_vulkan_devices()?;
    if !p.discrete.is_empty() {
        p.discrete
            .get(dev_idx)
            .or_else(|| p.discrete.first())
            .map(|d| d.vram_bytes)
    } else {
        p.other
            .get(dev_idx)
            .or_else(|| p.other.first())
            .map(|d| d.vram_bytes)
    }
}

#[cfg(all(target_os = "linux", any(feature = "rocm", feature = "vulkan")))]
fn linux_drm_vram_bytes(dev_idx: usize) -> Option<u64> {
    let mut cards: Vec<(String, u64)> = Vec::new();
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for ent in entries.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let p = ent.path().join("device/mem_info_vram_total");
        if let Ok(raw) = std::fs::read_to_string(p) {
            if let Ok(bytes) = raw.trim().parse::<u64>() {
                if bytes > 0 {
                    cards.push((name, bytes));
                }
            }
        }
    }
    cards.sort_by(|a, b| a.0.cmp(&b.0));
    if cards.is_empty() {
        return None;
    }
    // Respect HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES when a single GPU index is pinned.
    let pinned_idx = std::env::var("HIP_VISIBLE_DEVICES")
        .or_else(|_| std::env::var("ROCR_VISIBLE_DEVICES"))
        .ok()
        .and_then(|s| s.split(',').nth(dev_idx)?.trim().parse::<usize>().ok());
    let target = pinned_idx.unwrap_or(dev_idx);
    cards.get(target).or_else(|| cards.first()).map(|(_, b)| *b)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn macos_unified_vram_bytes() -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    let bytes = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()?;
    // Apple Silicon allows ~75% of unified memory for Metal GPU buffers.
    Some(bytes.saturating_mul(3) / 4)
}

/// Auto-detects total physical GPU VRAM (in bytes) across CUDA, ROCm, Vulkan (Windows/Linux),
/// and Metal (macOS unified memory) without static driver dependencies.
pub fn detect_device_vram_bytes(choice: BackendChoice) -> Option<u64> {
    match choice {
        BackendChoice::Cpu => None,
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda(idx) => crate::kernels::native_blas::cuda_device_vram_bytes(idx),
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda(_) => None,
        #[cfg(feature = "rocm")]
        BackendChoice::Rocm(idx) => {
            if let Some(b) = crate::kernels::native_blas::hip_device_vram_bytes(idx) {
                return Some(b);
            }
            #[cfg(target_os = "linux")]
            {
                linux_drm_vram_bytes(idx)
            }
            #[cfg(not(target_os = "linux"))]
            {
                None
            }
        }
        #[cfg(not(feature = "rocm"))]
        BackendChoice::Rocm(_) => None,
        #[cfg(feature = "vulkan")]
        BackendChoice::Vulkan(idx) => {
            if let Some(b) = vulkan_device_vram_bytes(idx) {
                return Some(b);
            }
            #[cfg(target_os = "linux")]
            {
                linux_drm_vram_bytes(idx)
            }
            #[cfg(not(target_os = "linux"))]
            {
                None
            }
        }
        #[cfg(not(feature = "vulkan"))]
        BackendChoice::Vulkan(_) => None,
        #[cfg(all(feature = "metal", target_os = "macos"))]
        BackendChoice::Metal => macos_unified_vram_bytes(),
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        BackendChoice::Metal => None,
        BackendChoice::Auto => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                return macos_unified_vram_bytes();
            }
            #[cfg(all(not(feature = "metal"), feature = "cuda"))]
            {
                return crate::kernels::native_blas::cuda_device_vram_bytes(0);
            }
            #[cfg(all(not(feature = "metal"), not(feature = "cuda"), feature = "rocm"))]
            {
                return detect_device_vram_bytes(BackendChoice::Rocm(0));
            }
            #[cfg(all(
                not(feature = "metal"),
                not(feature = "cuda"),
                not(feature = "rocm"),
                feature = "vulkan"
            ))]
            {
                return detect_device_vram_bytes(BackendChoice::Vulkan(0));
            }
            #[cfg(all(
                not(feature = "metal"),
                not(feature = "cuda"),
                not(feature = "rocm"),
                not(feature = "vulkan")
            ))]
            {
                None
            }
        }
    }
}

fn resolve_default_kernel_cache_dir() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            if !local.is_empty() {
                return Some(std::path::PathBuf::from(local).join("cubecl"));
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return Some(std::path::PathBuf::from(xdg).join("cubecl"));
            }
        }
        if let Some(home) = std::env::var_os("HOME") {
            if !home.is_empty() {
                return Some(std::path::PathBuf::from(home).join(".cache").join("cubecl"));
            }
        }
    }
    None
}

/// Enables CubeCL's persistent compiled-kernel cache (PTX / HSACO / SPIR-V / MSL) and the
/// direct atomic CUDA PTX file cache (`CG_PTX_CACHE_DIR`) before any GPU device is opened so
/// subsequent process launches reuse compiled kernels from disk instead of paying the 13–19 s
/// cold NVRTC/HIPCC compilation stall on step 1.
///
/// Set `CG_KERNEL_CACHE=0` to disable. Safe to call multiple times (first call wins).
pub fn init_persistent_kernel_cache(cache_dir: Option<&std::path::Path>) -> bool {
    if matches!(
        std::env::var("CG_KERNEL_CACHE")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    ) {
        return false;
    }
    // Configure the direct, atomic file-backed CUDA PTX cache (`vendor/cubecl-cuda`) so Windows
    // and Linux both persist NVRTC compilations reliably even if Turso WAL stays uncheckpointed
    // (`default.db` = 0 B on Windows, Issue #571). Also give NVIDIA's driver SASS cache 1 GiB.
    if std::env::var_os("CG_PTX_CACHE_DIR").is_none() {
        let ptx_root = cache_dir
            .map(|d| d.to_path_buf())
            .or_else(resolve_default_kernel_cache_dir);
        if let Some(root) = ptx_root {
            let ptx_dir = root.join("ptx_v1");
            if std::fs::create_dir_all(&ptx_dir).is_ok() {
                // SAFETY: called once at startup before GPU runtime initialization.
                unsafe {
                    std::env::set_var("CG_PTX_CACHE_DIR", &ptx_dir);
                }
            }
        }
    }
    if std::env::var_os("CUDA_CACHE_MAXSIZE").is_none() {
        // SAFETY: called once at startup before CUDA driver initialization.
        unsafe {
            std::env::set_var("CUDA_CACHE_MAXSIZE", "1073741824");
        }
    }
    #[cfg(any(
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan",
        feature = "metal"
    ))]
    {
        use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
        let mut cfg = CubeClRuntimeConfig::from_current_dir().override_from_env();
        cfg.compilation.cache = true;
        cfg.environment.path = match cache_dir {
            Some(dir) => {
                let _ = std::fs::create_dir_all(dir);
                CacheConfig::Directory(dir.to_path_buf())
            }
            None => CacheConfig::Global,
        };
        CubeClRuntimeConfig::try_set(cfg)
    }
    #[cfg(not(any(
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan",
        feature = "metal"
    )))]
    {
        let _ = cache_dir;
        false
    }
}

/// Computes the safe usable VRAM budget from an explicit `--vram-gb` override or auto-detected
/// hardware VRAM (reserving OS/display headroom; falls back to 8 GiB if undetectable).
///
/// On Windows WDDM, DWM + desktop apps + Electron/WebUI routinely occupy 1.2–1.5 GiB of VRAM
/// and the NVIDIA/AMD driver silently overcommits into PCIe Shared GPU Memory (5× slowdown)
/// instead of throwing CUDA OOM, so Windows reserves 1.5 GiB on `>= 11.5 GiB` GPUs and 1.0 GiB
/// on `7.5–11.5 GiB` GPUs. Linux/macOS reserve 512 MiB.
///
/// Returns `(vram_limit_bytes, was_auto_detected)`.
pub fn resolve_vram_limit_bytes(choice: BackendChoice, explicit_gb: Option<f64>) -> (u64, bool) {
    const GIB: u64 = 1024 * 1024 * 1024;

    if let Some(gb) = explicit_gb {
        if gb.is_finite() && gb > 0.0 {
            let bytes = (gb.max(4.0) * (GIB as f64)) as u64;
            return (bytes, false);
        }
    }
    if let Some(total) = detect_device_vram_bytes(choice) {
        let usable = auto_usable_vram_bytes(total, cfg!(target_os = "windows"));
        return (usable, true);
    }
    (8 * GIB, false)
}

#[inline]
pub fn auto_usable_vram_bytes(total: u64, is_windows: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    if is_windows {
        if total >= (11.5 * (GIB as f64)) as u64 {
            total.saturating_sub(1536 * MIB).max(6 * GIB)
        } else if total >= (7.5 * (GIB as f64)) as u64 {
            total.saturating_sub(1024 * MIB).max(6 * GIB)
        } else if total >= 6 * GIB {
            total.saturating_sub(512 * MIB).max(5 * GIB)
        } else {
            (total.saturating_mul(9) / 10).max(4 * GIB)
        }
    } else if total >= 6 * GIB {
        total.saturating_sub(512 * MIB).max(6 * GIB)
    } else {
        (total.saturating_mul(9) / 10).max(4 * GIB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_vram_limit_explicit_override_and_cpu_fallback() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let (bytes, auto) = resolve_vram_limit_bytes(BackendChoice::Cpu, Some(28.0));
        assert!(!auto);
        assert_eq!(bytes, 28 * GIB);

        // Explicit floor clamp at 4 GiB
        let (bytes_min, auto_min) = resolve_vram_limit_bytes(BackendChoice::Cpu, Some(2.0));
        assert!(!auto_min);
        assert_eq!(bytes_min, 4 * GIB);

        // CPU auto fallback is 8 GiB
        let (bytes_cpu, auto_cpu) = resolve_vram_limit_bytes(BackendChoice::Cpu, None);
        assert!(!auto_cpu);
        assert_eq!(bytes_cpu, 8 * GIB);

        // Windows WDDM reserve: 1.5 GiB on >=11.5 GiB (RTX 5080 15.92 GiB -> 14.42 GiB), 1.0 GiB on 8–10 GiB
        let rtx5080 = (15.92 * (GIB as f64)) as u64;
        assert_eq!(auto_usable_vram_bytes(rtx5080, true), rtx5080 - 1536 * MIB);
        assert_eq!(auto_usable_vram_bytes(rtx5080, false), rtx5080 - 512 * MIB);
        assert_eq!(auto_usable_vram_bytes(8 * GIB, true), 7 * GIB);
        assert_eq!(auto_usable_vram_bytes(8 * GIB, false), 8 * GIB - 512 * MIB);
    }
}
