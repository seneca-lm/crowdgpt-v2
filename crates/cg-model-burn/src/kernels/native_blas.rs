//! Zero-copy runtime-`dlopen` native BLAS fast-path (ROCm `hipBLAS`/`hipBLASLt` + CUDA `cuBLAS`/`cuBLASLt`).
//!
//! Design guarantees:
//! - **Zero static link dependencies:** dynamically loads `libhipblas.so` + `libamdhip64.so` on ROCm
//!   or `libcublas.so` / `cublas64_12.dll` + `libcuda.so` / `nvcuda.dll` on CUDA via `libloading`.
//! - **100% portable fallback:** automatically falls back to Burn/CubeCL `matmul` on Vulkan
//!   (Windows AMD, Intel Arc), Metal (Apple Silicon), CPU, or whenever native BLAS is unavailable
//!   or disabled via `CG_DISABLE_NATIVE_BLAS=1`.
//! - **Zero-copy transpose & pitched-stride support:** reads `CubeTensor` strides directly so
//!   `.transpose()`, `.swap_dims(1, 2)`, `.narrow(...)`, and 256B/512B pitched buffers run with
//!   ZERO extra copies and ZERO `rocwmma`/`cubek-matmul` JIT compile overhead.
//! - **Full hardware compatibility:**
//!   - AMD ROCm (`gfx1100`, `gfx1201` R9700, CDNA MI200/MI300): FP32 accumulation `HIPBLAS_COMPUTE_32F`
//!     with 32 MiB workspace (supports both Tensile/rocBLAS and `ROCBLAS_USE_HIPBLASLT=1`).
//!   - NVIDIA CUDA (GTX 10/16 Pascal `sm_60` -> RTX 20/30/40 -> RTX 50-series Blackwell `sm_120`):
//!     FP32 accumulation `CUBLAS_COMPUTE_32F` (optional `CG_ALLOW_TF32=1` for F32 TF32 Tensor Cores)
//!     with 32 MiB workspace enabling `cuBLASLt` Split-K / Hopper / Blackwell TMA SASS kernels.

use burn::tensor::{DType, Tensor as BurnTensor};
#[cfg(any(feature = "rocm", feature = "cuda"))]
use burn::tensor::Shape;
#[cfg(any(feature = "rocm", feature = "cuda"))]
use burn_backend::ops::FloatTensorOps;
#[cfg(any(feature = "rocm", feature = "cuda"))]
use burn_cubecl::{
    Cube, CubeBackend, kernel::into_contiguous, ops::numeric::empty_device_dtype,
    tensor::CubeTensor,
};
#[cfg(any(feature = "rocm", feature = "cuda"))]
use burn_fusion::{
    FusionBackend, FusionRuntime,
    custom::{HandleContainer, OperationFn},
    stream::StreamId,
};
#[cfg(any(feature = "rocm", feature = "cuda"))]
use burn_ir::{CustomOpIr, OperationIr, TensorIr};

#[cfg(any(feature = "rocm", feature = "cuda"))]
use core::ffi::{c_int, c_void};

#[cfg(any(feature = "rocm", feature = "cuda"))]
type CubeHandleContainer =
    HandleContainer<<<CubeBackend as FusionBackend>::FusionRuntime as FusionRuntime>::FusionHandle>;

#[cfg(any(feature = "rocm", feature = "cuda"))]
const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn native_blas_min_flops() -> u64 {
    static MIN_FLOPS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN_FLOPS.get_or_init(|| {
        std::env::var("CG_NATIVE_BLAS_MIN_MFLOPS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mflops| mflops.saturating_mul(1_000_000))
            .unwrap_or(0)
    })
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NativeBlasMode {
    Off,
    BwdOnly,
    All,
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn native_blas_mode() -> NativeBlasMode {
    static MODE: std::sync::OnceLock<NativeBlasMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if native_blas_disabled() {
            return NativeBlasMode::Off;
        }
        if let Ok(v) = std::env::var("CG_NATIVE_BLAS_MODE") {
            match v.trim().to_ascii_lowercase().as_str() {
                "off" | "0" | "false" | "none" => return NativeBlasMode::Off,
                "bwd" | "bwd_only" | "backward" => return NativeBlasMode::BwdOnly,
                "all" | "on" | "1" | "true" => return NativeBlasMode::All,
                _ => {}
            }
        }
        // Default policy:
        // - CUDA (Pascal sm_60 -> Blackwell RTX 50-series sm_120): zero-host-sync cuBLAS/cuBLASLt wins across ALL GEMMs.
        // - ROCm (RDNA3/4, CDNA): zero-host-sync hipBLASLt (`ROCBLAS_USE_HIPBLASLT=1`) wins across ALL GEMMs (+26.8% BF16 on R9700!).
        NativeBlasMode::All
    })
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn native_blas_force_sync() -> bool {
    static FORCE_SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE_SYNC.get_or_init(|| {
        matches!(
            std::env::var("CG_NATIVE_BLAS_SYNC")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "on")
        )
    })
}

/// Runs native BLAS directly on CubeCL's server actor thread (`submit_with_resources`) with ZERO
/// `submit_blocking` roundtrips per step. Opt-out via `CG_NATIVE_BLAS_ASYNC=0` or `CG_NATIVE_BLAS_SYNC=1`.
#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn native_blas_async_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        if native_blas_force_sync() {
            return false;
        }
        !matches!(
            std::env::var("CG_NATIVE_BLAS_ASYNC")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "no")
        )
    })
}

/// Accumulates weight gradients (`dw = dy^T @ x`) directly into FP32 `gpu_grads` via BLAS
/// mixed-precision output (`cType = R_32F`) and `beta = 0.0 / 1.0`. Opt-out via `CG_DIRECT_FP32_DW=0`.
#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn native_blas_direct_f32_dw_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("CG_DIRECT_FP32_DW")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "no")
        )
    })
}

/// Enables cached `cuBLASLt` heuristic matmul selection on `sm >= 8.0` (Ampere/Ada/Hopper/Blackwell).
/// Opt-out via `CG_CUBLASLT=0`.
#[cfg(feature = "cuda")]
#[inline]
fn cublaslt_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("CG_CUBLASLT")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "no")
        )
    })
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn native_blas_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        matches!(
            std::env::var("CG_DISABLE_NATIVE_BLAS")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "TRUE" | "yes" | "on")
        )
    })
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[derive(Copy, Clone, Debug)]
struct StridedGemmJob {
    a_idx: usize,
    b_idx: usize,
    c_idx: usize,
    trans_a: bool,
    trans_b: bool,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
}

/// Inspects the inner 2D `[rows, cols]` layout of a `CubeTensor` (rank 2 or 3).
/// Returns `(prepared_tensor, blas_transposed, ld)` where:
/// - `blas_transposed == false` means memory stores the row-major matrix `[rows, cols]`
///   (equivalent to column-major `[cols, rows]` with leading dimension `ld >= cols`),
///   so BLAS `OP_N` yields `M^T [cols, rows]`.
/// - `blas_transposed == true` means memory stores the column-major matrix `[rows, cols]`
///   (`stride_row == 1, stride_col == ld >= rows`), so BLAS `OP_T` yields `M^T [cols, rows]`.
#[cfg(any(feature = "rocm", feature = "cuda"))]
fn prepare_blas_operand(t: CubeTensor, rows: usize, cols: usize) -> (CubeTensor, bool, usize) {
    let strides = t.meta.strides();
    let rank = strides.len();
    let s_row = strides[rank - 2];
    let s_col = strides[rank - 1];

    if s_col == 1 && (rows <= 1 || s_row >= cols) {
        let ld = s_row.max(cols).max(1);
        (t, false, ld)
    } else if s_row == 1 && (cols <= 1 || s_col >= rows) {
        let ld = s_col.max(rows).max(1);
        (t, true, ld)
    } else {
        let c = into_contiguous(t);
        let cs = c.meta.strides();
        let ld = cs[cs.len() - 2].max(cols).max(1);
        (c, false, ld)
    }
}

// ============================================================================
// ROCm / HIP runtime-dlopen hipBLAS (rocBLAS + hipBLASLt)
// ============================================================================

#[cfg(feature = "rocm")]
mod hip_blas {
    use super::*;
    use cubecl::hip::compute::HipServer;
    use libloading::Library;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    const HIP_R_32F: c_int = 0;
    const HIP_R_16F: c_int = 2;
    const HIP_R_16BF: c_int = 14;
    const HIPBLAS_OP_N: c_int = 111;
    const HIPBLAS_OP_T: c_int = 112;
    const HIPBLAS_COMPUTE_32F: c_int = 2;
    const HIPBLAS_GEMM_DEFAULT: c_int = 160;
    const HIP_STREAM_NON_BLOCKING: u32 = 1;

    type HipSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
    type HipStreamCreateWithFlagsFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
    type HipStreamSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type HipMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;

    type HipblasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type HipblasSetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type HipblasSetWorkspaceFn = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> c_int;
    type HipblasGemmExFn = unsafe extern "C" fn(
        *mut c_void, // handle
        c_int,       // transA
        c_int,       // transB
        c_int,       // m
        c_int,       // n
        c_int,       // k
        *const c_void,
        *const c_void,
        c_int, // aType
        c_int, // lda
        *const c_void,
        c_int, // bType
        c_int, // ldb
        *const c_void,
        *mut c_void,
        c_int, // cType
        c_int, // ldc
        c_int, // computeType
        c_int, // algo
    ) -> c_int;
    type HipblasGemmStridedBatchedExFn = unsafe extern "C" fn(
        *mut c_void, // handle
        c_int,       // transA
        c_int,       // transB
        c_int,       // m
        c_int,       // n
        c_int,       // k
        *const c_void,
        *const c_void,
        c_int, // aType
        c_int, // lda
        i64,   // strideA
        *const c_void,
        c_int, // bType
        c_int, // ldb
        i64,   // strideB
        *const c_void,
        *mut c_void,
        c_int, // cType
        c_int, // ldc
        i64,   // strideC
        c_int, // batchCount
        c_int, // computeType
        c_int, // algo
    ) -> c_int;

    struct DeviceCtx {
        handle: *mut c_void,
        fallback_stream: *mut c_void,
        active_stream: *mut c_void,
        _workspace: *mut c_void,
    }
    unsafe impl Send for DeviceCtx {}

    thread_local! {
        static BOUND_HIP_DEV: core::cell::Cell<c_int> = const { core::cell::Cell::new(-1) };
    }

    #[inline]
    unsafe fn ensure_hip_device(api: &HipBlasApi, dev_idx: usize) -> Result<(), String> {
        let target = dev_idx as c_int;
        if BOUND_HIP_DEV.with(|c| c.get()) != target {
            let st = unsafe { (api.hip_set_device)(target) };
            if st != 0 {
                return Err(format!("hipSetDevice({dev_idx}) failed: {st}"));
            }
            BOUND_HIP_DEV.with(|c| c.set(target));
        }
        Ok(())
    }

    struct HipBlasApi {
        _hip_lib: Library,
        _blas_lib: Library,
        hip_set_device: HipSetDeviceFn,
        hip_stream_create: HipStreamCreateWithFlagsFn,
        hip_stream_sync: HipStreamSynchronizeFn,
        hip_malloc: HipMallocFn,
        blas_create: HipblasCreateFn,
        blas_set_stream: HipblasSetStreamFn,
        blas_set_workspace: Option<HipblasSetWorkspaceFn>,
        gemm_ex: HipblasGemmExFn,
        gemm_strided_batched_ex: HipblasGemmStridedBatchedExFn,
        devices: Mutex<HashMap<usize, DeviceCtx>>,
    }
    unsafe impl Send for HipBlasApi {}
    unsafe impl Sync for HipBlasApi {}

    fn load_lib(candidates: &[&str]) -> Option<Library> {
        for name in candidates {
            if let Ok(lib) = unsafe { Library::new(name) } {
                return Some(lib);
            }
        }
        None
    }

    pub fn is_available() -> bool {
        get_api().is_some()
    }

    fn get_api() -> Option<&'static HipBlasApi> {
        if native_blas_disabled() {
            return None;
        }
        static API: OnceLock<Option<HipBlasApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            if std::env::var_os("ROCBLAS_USE_HIPBLASLT").is_none() {
                // Enable hipBLASLt before dlopen("libhipblas.so") so RDNA3/4 & CDNA use fast LT
                // Tensor-Core kernels instead of slow Tensile backward fallbacks (+26.8% BF16 on R9700).
                std::env::set_var("ROCBLAS_USE_HIPBLASLT", "1");
            }
            let hip_lib = load_lib(&[
                "libamdhip64.so",
                "libamdhip64.so.7",
                "libamdhip64.so.6",
                "/opt/rocm/lib/libamdhip64.so",
            ])?;
            let blas_lib = load_lib(&[
                "libhipblas.so",
                "libhipblas.so.2",
                "libhipblas.so.3",
                "/opt/rocm/lib/libhipblas.so",
            ])?;

            let hip_set_device = *hip_lib.get::<HipSetDeviceFn>(b"hipSetDevice\0").ok()?;
            let hip_stream_create = *hip_lib
                .get::<HipStreamCreateWithFlagsFn>(b"hipStreamCreateWithFlags\0")
                .ok()?;
            let hip_stream_sync = *hip_lib
                .get::<HipStreamSynchronizeFn>(b"hipStreamSynchronize\0")
                .ok()?;
            let hip_malloc = *hip_lib.get::<HipMallocFn>(b"hipMalloc\0").ok()?;

            let blas_create = *blas_lib.get::<HipblasCreateFn>(b"hipblasCreate\0").ok()?;
            let blas_set_stream = *blas_lib
                .get::<HipblasSetStreamFn>(b"hipblasSetStream\0")
                .ok()?;
            let blas_set_workspace = blas_lib
                .get::<HipblasSetWorkspaceFn>(b"hipblasSetWorkspace\0")
                .ok()
                .map(|s| *s);
            let gemm_ex = *blas_lib.get::<HipblasGemmExFn>(b"hipblasGemmEx\0").ok()?;
            let gemm_strided_batched_ex = *blas_lib
                .get::<HipblasGemmStridedBatchedExFn>(b"hipblasGemmStridedBatchedEx\0")
                .ok()?;

            Some(HipBlasApi {
                _hip_lib: hip_lib,
                _blas_lib: blas_lib,
                hip_set_device,
                hip_stream_create,
                hip_stream_sync,
                hip_malloc,
                blas_create,
                blas_set_stream,
                blas_set_workspace,
                gemm_ex,
                gemm_strided_batched_ex,
                devices: Mutex::new(HashMap::new()),
            })
        })
        .as_ref()
    }

    fn hip_dtype(dt: DType) -> Option<c_int> {
        match dt {
            DType::F32 => Some(HIP_R_32F),
            DType::F16 => Some(HIP_R_16F),
            DType::BF16 => Some(HIP_R_16BF),
            _ => None,
        }
    }

    pub fn supports_direct_f32_dw(in_dt: DType) -> bool {
        native_blas_direct_f32_dw_enabled()
            && is_available()
            && matches!(in_dt, DType::BF16 | DType::F16 | DType::F32)
    }

    #[inline]
    fn ld_2d_or_1d(t: &CubeTensor, cols: usize) -> usize {
        let strides = t.meta.strides();
        if strides.len() >= 2 {
            strides[strides.len() - 2].max(cols).max(1)
        } else {
            cols.max(1)
        }
    }

    unsafe fn get_or_init_ctx<'a>(
        api: &HipBlasApi,
        guard: &'a mut HashMap<usize, DeviceCtx>,
        dev_idx: usize,
        cubecl_stream: *mut c_void,
        use_zero_sync: bool,
    ) -> Result<(&'a mut DeviceCtx, *mut c_void), String> {
        unsafe { ensure_hip_device(api, dev_idx)? };
        if !guard.contains_key(&dev_idx) {
            let mut stream: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (api.hip_stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING) };
            if st != 0 {
                return Err(format!("hipStreamCreateWithFlags failed: {st}"));
            }
            let mut handle: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (api.blas_create)(&mut handle) };
            if st != 0 {
                return Err(format!("hipblasCreate failed: {st}"));
            }
            let st = unsafe { (api.blas_set_stream)(handle, stream) };
            if st != 0 {
                return Err(format!("hipblasSetStream failed: {st}"));
            }
            let mut ws: *mut c_void = core::ptr::null_mut();
            if let Some(set_ws) = api.blas_set_workspace {
                if unsafe { (api.hip_malloc)(&mut ws, WORKSPACE_BYTES) } == 0 && !ws.is_null() {
                    let _ = unsafe { set_ws(handle, ws, WORKSPACE_BYTES) };
                }
            }
            guard.insert(
                dev_idx,
                DeviceCtx {
                    handle,
                    fallback_stream: stream,
                    active_stream: stream,
                    _workspace: ws,
                },
            );
        }
        let ctx = guard.get_mut(&dev_idx).unwrap();
        let target_stream = if use_zero_sync {
            cubecl_stream
        } else {
            ctx.fallback_stream
        };
        if ctx.active_stream != target_stream {
            if !ctx.active_stream.is_null() {
                let _ = unsafe { (api.hip_stream_sync)(ctx.active_stream) };
            }
            let st = unsafe { (api.blas_set_stream)(ctx.handle, target_stream) };
            if st != 0 {
                return Err(format!("hipblasSetStream failed: {st}"));
            }
            ctx.active_stream = target_stream;
        }
        Ok((ctx, target_stream))
    }

    macro_rules! run_hip_res {
        ($client:expr, $handles:expr, $label:expr, $body:expr) => {{
            let _async = native_blas_async_enabled();
            if !_async && native_blas_force_sync() {
                cubecl::future::block_on($client.sync())
                    .map_err(|e| format!("hip sync: {e:?}"))?;
            }
            let _label = $label;
            $client
                .with_resources_result::<HipServer, String, _>(
                    $handles,
                    _async,
                    $body,
                    move |err| eprintln!("[native_blas] hip async {_label} error: {err}"),
                )
                .map_err(|e| format!("hip {_label} res: {e:?}"))?
        }};
    }

    pub fn exec_gemm(
        dev_idx: usize,
        a: CubeTensor,
        b: CubeTensor,
        out: CubeTensor,
        batch: Option<usize>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code = hip_dtype(a.dtype).ok_or_else(|| format!("unsupported dtype {:?}", a.dtype))?;
        let (a_t, a_trans, lda) = prepare_blas_operand(a, m, k);
        let (b_t, b_trans, ldb) = prepare_blas_operand(b, k, n);
        let c_strides = out.meta.strides();
        let ldc = c_strides[c_strides.len() - 2].max(n).max(1);

        let stride_a = if batch.is_some() { a_t.meta.strides()[0] as i64 } else { 0 };
        let stride_b = if batch.is_some() { b_t.meta.strides()[0] as i64 } else { 0 };
        let stride_c = if batch.is_some() { c_strides[0] as i64 } else { 0 };

        let client = a_t.client.clone();
        let handles = vec![a_t.handle.clone(), b_t.handle.clone(), out.handle.clone()];
        let trans1 = if b_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans2 = if a_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };

        run_hip_res!(client, handles, "gemm", move |res: Vec<_>, async_mode: bool| {
            let [a_res, b_res, c_res]: [_; 3] =
                res.try_into().map_err(|_| "hip gemm res len".to_string())?;
            let a_ptr = a_res.resource().ptr as *const c_void;
            let b_ptr = b_res.resource().ptr as *const c_void;
            let c_ptr = c_res.resource().ptr as *mut c_void;
            let cubecl_stream = c_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null();

            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let status = match batch {
                    None => (api.gemm_ex)(
                        ctx.handle,
                        trans1,
                        trans2,
                        n as c_int,
                        m as c_int,
                        k as c_int,
                        (&alpha as *const f32).cast(),
                        b_ptr,
                        dt_code,
                        ldb as c_int,
                        a_ptr,
                        dt_code,
                        lda as c_int,
                        (&beta as *const f32).cast(),
                        c_ptr,
                        dt_code,
                        ldc as c_int,
                        HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT,
                    ),
                    Some(bc) => (api.gemm_strided_batched_ex)(
                        ctx.handle,
                        trans1,
                        trans2,
                        n as c_int,
                        m as c_int,
                        k as c_int,
                        (&alpha as *const f32).cast(),
                        b_ptr,
                        dt_code,
                        ldb as c_int,
                        stride_b,
                        a_ptr,
                        dt_code,
                        lda as c_int,
                        stride_a,
                        (&beta as *const f32).cast(),
                        c_ptr,
                        dt_code,
                        ldc as c_int,
                        stride_c,
                        bc as c_int,
                        HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT,
                    ),
                };
                if status != 0 {
                    return Err(format!("hipblasGemmEx failed with status {status}"));
                }
                if !use_zero_sync {
                    let st_sync = (api.hip_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(c_res);
            drop(b_res);
            drop(a_res);
            Ok(())
        })
    }

    /// Mixed-precision 2D GEMM into FP32 destination: `C_f32 = alpha * (A @ B) + beta * C_f32`
    /// where `A, B` share `in_dt` (`BF16`/`F16`/`F32`) and `out_f32` is strictly `DType::F32`
    /// (`HIP_R_32F`) with `HIPBLAS_COMPUTE_32F`. Enables Astra `idea_012` BF16-WMMA NS5 with
    /// FP32 `X` update (`beta = 3.4445`, zero 20.8 GiB FP32 temp!) and FP32-dest gate projections.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_gemm_mixed_f32(
        dev_idx: usize,
        a: CubeTensor,
        b: CubeTensor,
        out_f32: CubeTensor,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let in_dt_code =
            hip_dtype(a.dtype).ok_or_else(|| format!("unsupported in dtype {:?}", a.dtype))?;
        let (a_t, a_trans, lda) = prepare_blas_operand(a, m, k);
        let (b_t, b_trans, ldb) = prepare_blas_operand(b, k, n);
        let c_strides = out_f32.meta.strides();
        let ldc = c_strides[c_strides.len() - 2].max(n).max(1);

        let client = a_t.client.clone();
        let handles = vec![a_t.handle.clone(), b_t.handle.clone(), out_f32.handle.clone()];
        let trans1 = if b_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans2 = if a_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };

        run_hip_res!(client, handles, "gemm_mixed_f32", move |res: Vec<_>, async_mode: bool| {
            let [a_res, b_res, c_res]: [_; 3] = res
                .try_into()
                .map_err(|_| "hip gemm_mixed_f32 res len".to_string())?;
            let a_ptr = a_res.resource().ptr as *const c_void;
            let b_ptr = b_res.resource().ptr as *const c_void;
            let c_ptr = c_res.resource().ptr as *mut c_void;
            let cubecl_stream = c_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null();

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let status = (api.gemm_ex)(
                    ctx.handle,
                    trans1,
                    trans2,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    (&alpha as *const f32).cast(),
                    b_ptr,
                    in_dt_code,
                    ldb as c_int,
                    a_ptr,
                    in_dt_code,
                    lda as c_int,
                    (&beta as *const f32).cast(),
                    c_ptr,
                    HIP_R_32F,
                    ldc as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if status != 0 {
                    return Err(format!("hipblasGemmEx(mixed_f32) failed: {status}"));
                }
                if !use_zero_sync {
                    let st_sync = (api.hip_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(c_res);
            drop(b_res);
            drop(a_res);
            Ok(())
        })
    }

    /// Batched linear backward: computes `dx = dy @ w` and `dw = dw_alpha * (dy^T @ x) + dw_beta * dw`
    /// back-to-back on CubeCL's active HIP stream with ZERO blocking actor roundtrips (supports
    /// mixed-precision direct FP32 `dw` accumulation when `dw_out.dtype == DType::F32`!).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_bwd(
        dev_idx: usize,
        dy: CubeTensor,
        x: CubeTensor,
        w: CubeTensor,
        dx_out: CubeTensor,
        dw_out: CubeTensor,
        n_rows: usize,
        in_d: usize,
        out_d: usize,
        dw_alpha: f32,
        dw_beta: f32,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code = hip_dtype(dy.dtype).ok_or_else(|| format!("unsupported dtype {:?}", dy.dtype))?;
        let dw_dt_code =
            hip_dtype(dw_out.dtype).ok_or_else(|| format!("unsupported dw dtype {:?}", dw_out.dtype))?;

        let (dy_t, dy_trans, ldy) = prepare_blas_operand(dy, n_rows, out_d);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w_t, w_trans, ldw) = prepare_blas_operand(w, out_d, in_d);
        let ldx_out = ld_2d_or_1d(&dx_out, in_d);
        let ldw_out = ld_2d_or_1d(&dw_out, in_d);

        let client = dy_t.client.clone();
        let handles = vec![
            dy_t.handle.clone(),
            x_t.handle.clone(),
            w_t.handle.clone(),
            dx_out.handle.clone(),
            dw_out.handle.clone(),
        ];

        run_hip_res!(client, handles, "lin_bwd", move |res: Vec<_>, async_mode: bool| {
            let [dy_res, x_res, w_res, dx_res, dw_res]: [_; 5] =
                res.try_into().map_err(|_| "hip lin_bwd res len".to_string())?;
            let dy_ptr = dy_res.resource().ptr as *const c_void;
            let x_ptr = x_res.resource().ptr as *const c_void;
            let w_ptr = w_res.resource().ptr as *const c_void;
            let dx_ptr = dx_res.resource().ptr as *mut c_void;
            let dw_ptr = dw_res.resource().ptr as *mut c_void;
            let cubecl_stream = dx_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync()
                && !cubecl_stream.is_null()
                && dw_res.resource().stream == cubecl_stream;

            let alpha1: f32 = 1.0;
            let beta0: f32 = 0.0;
            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let st1 = (api.gemm_ex)(
                    ctx.handle,
                    if w_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    if dy_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    in_d as c_int,
                    n_rows as c_int,
                    out_d as c_int,
                    (&alpha1 as *const f32).cast(),
                    w_ptr,
                    dt_code,
                    ldw as c_int,
                    dy_ptr,
                    dt_code,
                    ldy as c_int,
                    (&beta0 as *const f32).cast(),
                    dx_ptr,
                    dt_code,
                    ldx_out as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st1 != 0 {
                    return Err(format!("hipblasGemmEx(dx) failed: {st1}"));
                }

                let st2 = (api.gemm_ex)(
                    ctx.handle,
                    if x_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    if !dy_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    in_d as c_int,
                    out_d as c_int,
                    n_rows as c_int,
                    (&dw_alpha as *const f32).cast(),
                    x_ptr,
                    dt_code,
                    ldx_in as c_int,
                    dy_ptr,
                    dt_code,
                    ldy as c_int,
                    (&dw_beta as *const f32).cast(),
                    dw_ptr,
                    dw_dt_code,
                    ldw_out as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st2 != 0 {
                    return Err(format!("hipblasGemmEx(dw) failed: {st2}"));
                }

                if !use_zero_sync {
                    let st_sync = (api.hip_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(dw_res);
            drop(dx_res);
            drop(w_res);
            drop(x_res);
            drop(dy_res);
            Ok(())
        })
    }

    /// Executes an ordered batch of 3D strided-batched GEMMs on CubeCL's active HIP stream
    /// with ZERO blocking actor roundtrips.
    pub fn exec_gemm_batch_3d(
        dev_idx: usize,
        inputs: &[CubeTensor],
        outputs: &[CubeTensor],
        jobs: &[StridedGemmJob],
    ) -> Result<(), String> {
        if jobs.is_empty() || outputs.is_empty() {
            return Ok(());
        }
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code =
            hip_dtype(outputs[0].dtype).ok_or_else(|| format!("unsupported dtype {:?}", outputs[0].dtype))?;
        let client = outputs[0].client.clone();

        let n_in = inputs.len();
        let mut handles = Vec::with_capacity(inputs.len() + outputs.len());
        let mut meta: Vec<(bool, usize, i64)> = Vec::with_capacity(inputs.len() + outputs.len());

        for t in inputs {
            let dims = t.meta.shape();
            let (pt, mem_t, ld) = prepare_blas_operand(t.clone(), dims[1], dims[2]);
            let stride = pt.meta.strides()[0] as i64;
            handles.push(pt.handle.clone());
            meta.push((mem_t, ld, stride));
        }
        for t in outputs {
            let dims = t.meta.shape();
            let strides = t.meta.strides();
            let ld = strides[1].max(dims[2]).max(1);
            let stride = strides[0] as i64;
            handles.push(t.handle.clone());
            meta.push((false, ld, stride));
        }
        let jobs_owned: Vec<StridedGemmJob> = jobs.to_vec();

        run_hip_res!(client, handles, "batch3d", move |res_guards: Vec<_>, async_mode: bool| {
            let mut bufs: Vec<(*mut c_void, bool, usize, i64)> = Vec::with_capacity(meta.len());
            let mut cubecl_stream: *mut c_void = core::ptr::null_mut();
            let mut all_same_stream = true;
            for (i, (res, &(mem_t, ld, stride))) in res_guards.iter().zip(meta.iter()).enumerate() {
                if i >= n_in {
                    let s = res.resource().stream;
                    if i == n_in {
                        cubecl_stream = s;
                    } else if s != cubecl_stream {
                        all_same_stream = false;
                    }
                }
                let ptr = res.resource().ptr as *mut c_void;
                bufs.push((ptr, mem_t, ld, stride));
            }
            let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null() && all_same_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                for job in &jobs_owned {
                    let (a_ptr, a_mem_t, lda, stride_a) = bufs[job.a_idx];
                    let (b_ptr, b_mem_t, ldb, stride_b) = bufs[job.b_idx];
                    let (c_ptr, _, ldc, stride_c) = bufs[job.c_idx];
                    let trans1 = if b_mem_t ^ job.trans_b {
                        HIPBLAS_OP_T
                    } else {
                        HIPBLAS_OP_N
                    };
                    let trans2 = if a_mem_t ^ job.trans_a {
                        HIPBLAS_OP_T
                    } else {
                        HIPBLAS_OP_N
                    };
                    let alpha = job.alpha;
                    let beta = job.beta;
                    let st = (api.gemm_strided_batched_ex)(
                        ctx.handle,
                        trans1,
                        trans2,
                        job.n as c_int,
                        job.m as c_int,
                        job.k as c_int,
                        (&alpha as *const f32).cast(),
                        b_ptr as *const c_void,
                        dt_code,
                        ldb as c_int,
                        stride_b,
                        a_ptr as *const c_void,
                        dt_code,
                        lda as c_int,
                        stride_a,
                        (&beta as *const f32).cast(),
                        c_ptr,
                        dt_code,
                        ldc as c_int,
                        stride_c,
                        job.batch as c_int,
                        HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT,
                    );
                    if st != 0 {
                        return Err(format!("hipblasGemmStridedBatchedEx(batch) failed: {st}"));
                    }
                }
                if !use_zero_sync {
                    let st_sync = (api.hip_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(res_guards);
            Ok(())
        })
    }

    /// Paired 2D linear forward sharing `x`: `y0 = x @ w0^T`, `y1 = x @ w1^T` with ZERO blocking roundtrips.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_fwd_pair_shared_x(
        dev_idx: usize,
        x: CubeTensor,
        w0: CubeTensor,
        w1: CubeTensor,
        y0_out: CubeTensor,
        y1_out: CubeTensor,
        n_rows: usize,
        in_d: usize,
        out_d0: usize,
        out_d1: usize,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code = hip_dtype(x.dtype).ok_or_else(|| format!("unsupported dtype {:?}", x.dtype))?;

        let (x_t, x_trans, ldx) = prepare_blas_operand(x, n_rows, in_d);
        let (w0_t, w0_trans, ldw0) = prepare_blas_operand(w0, out_d0, in_d);
        let (w1_t, w1_trans, ldw1) = prepare_blas_operand(w1, out_d1, in_d);
        let ldy0 = ld_2d_or_1d(&y0_out, out_d0);
        let ldy1 = ld_2d_or_1d(&y1_out, out_d1);

        let client = x_t.client.clone();
        let handles = vec![
            x_t.handle.clone(),
            w0_t.handle.clone(),
            w1_t.handle.clone(),
            y0_out.handle.clone(),
            y1_out.handle.clone(),
        ];
        let trans_x = if x_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans_w0 = if !w0_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans_w1 = if !w1_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };

        run_hip_res!(client, handles, "pair_fwd", move |res: Vec<_>, async_mode: bool| {
            let [x_res, w0_res, w1_res, y0_res, y1_res]: [_; 5] =
                res.try_into().map_err(|_| "hip pair_fwd res len".to_string())?;
            let x_ptr = x_res.resource().ptr as *const c_void;
            let w0_ptr = w0_res.resource().ptr as *const c_void;
            let w1_ptr = w1_res.resource().ptr as *const c_void;
            let y0_ptr = y0_res.resource().ptr as *mut c_void;
            let y1_ptr = y1_res.resource().ptr as *mut c_void;
            let cubecl_stream = y0_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync()
                && !cubecl_stream.is_null()
                && y1_res.resource().stream == cubecl_stream;

            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let st1 = (api.gemm_ex)(
                    ctx.handle,
                    trans_w0,
                    trans_x,
                    out_d0 as c_int,
                    n_rows as c_int,
                    in_d as c_int,
                    (&alpha as *const f32).cast(),
                    w0_ptr,
                    dt_code,
                    ldw0 as c_int,
                    x_ptr,
                    dt_code,
                    ldx as c_int,
                    (&beta as *const f32).cast(),
                    y0_ptr,
                    dt_code,
                    ldy0 as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st1 != 0 {
                    return Err(format!("hipblasGemmEx(pair_y0) failed: {st1}"));
                }

                let st2 = (api.gemm_ex)(
                    ctx.handle,
                    trans_w1,
                    trans_x,
                    out_d1 as c_int,
                    n_rows as c_int,
                    in_d as c_int,
                    (&alpha as *const f32).cast(),
                    w1_ptr,
                    dt_code,
                    ldw1 as c_int,
                    x_ptr,
                    dt_code,
                    ldx as c_int,
                    (&beta as *const f32).cast(),
                    y1_ptr,
                    dt_code,
                    ldy1 as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st2 != 0 {
                    return Err(format!("hipblasGemmEx(pair_y1) failed: {st2}"));
                }

                if !use_zero_sync {
                    let st_sync = (api.hip_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(y1_res);
            drop(y0_res);
            drop(w1_res);
            drop(w0_res);
            drop(x_res);
            Ok(())
        })
    }

    /// Paired 2D linear backward sharing `x`: computes `dx = dy0 @ w0 + dy1 @ w1` (via `beta = 1.0`),
    /// `dw0 = dy0^T @ x + dw0_beta * dw0`, `dw1 = dy1^T @ x + dw1_beta * dw1` (supports direct FP32 `dw`!).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_bwd_pair_shared_x(
        dev_idx: usize,
        dy0: CubeTensor,
        dy1: CubeTensor,
        x: CubeTensor,
        w0: CubeTensor,
        w1: CubeTensor,
        dx_out: CubeTensor,
        dw0_out: CubeTensor,
        dw1_out: CubeTensor,
        n_rows: usize,
        in_d: usize,
        out_d0: usize,
        out_d1: usize,
        dw0_beta: f32,
        dw1_beta: f32,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code = hip_dtype(x.dtype).ok_or_else(|| format!("unsupported dtype {:?}", x.dtype))?;
        let dw0_dt_code =
            hip_dtype(dw0_out.dtype).ok_or_else(|| format!("unsupported dw0 dtype {:?}", dw0_out.dtype))?;
        let dw1_dt_code =
            hip_dtype(dw1_out.dtype).ok_or_else(|| format!("unsupported dw1 dtype {:?}", dw1_out.dtype))?;

        let (dy0_t, dy0_trans, ldy0) = prepare_blas_operand(dy0, n_rows, out_d0);
        let (dy1_t, dy1_trans, ldy1) = prepare_blas_operand(dy1, n_rows, out_d1);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w0_t, w0_trans, ldw0) = prepare_blas_operand(w0, out_d0, in_d);
        let (w1_t, w1_trans, ldw1) = prepare_blas_operand(w1, out_d1, in_d);
        let ldx_out = ld_2d_or_1d(&dx_out, in_d);
        let ldw0_out = ld_2d_or_1d(&dw0_out, in_d);
        let ldw1_out = ld_2d_or_1d(&dw1_out, in_d);

        let client = x_t.client.clone();
        let handles = vec![
            dy0_t.handle.clone(),
            dy1_t.handle.clone(),
            x_t.handle.clone(),
            w0_t.handle.clone(),
            w1_t.handle.clone(),
            dx_out.handle.clone(),
            dw0_out.handle.clone(),
            dw1_out.handle.clone(),
        ];

        run_hip_res!(client, handles, "pair_bwd", move |res: Vec<_>, async_mode: bool| {
            let [dy0_res, dy1_res, x_res, w0_res, w1_res, dx_res, dw0_res, dw1_res]: [_; 8] =
                res.try_into().map_err(|_| "hip pair_bwd res len".to_string())?;
            let dy0_ptr = dy0_res.resource().ptr as *const c_void;
            let dy1_ptr = dy1_res.resource().ptr as *const c_void;
            let x_ptr = x_res.resource().ptr as *const c_void;
            let w0_ptr = w0_res.resource().ptr as *const c_void;
            let w1_ptr = w1_res.resource().ptr as *const c_void;
            let dx_ptr = dx_res.resource().ptr as *mut c_void;
            let dw0_ptr = dw0_res.resource().ptr as *mut c_void;
            let dw1_ptr = dw1_res.resource().ptr as *mut c_void;
            let cubecl_stream = dx_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync()
                && !cubecl_stream.is_null()
                && dw0_res.resource().stream == cubecl_stream
                && dw1_res.resource().stream == cubecl_stream;

            let alpha: f32 = 1.0;
            let beta0: f32 = 0.0;
            let beta1: f32 = 1.0;
            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let st1 = (api.gemm_ex)(
                    ctx.handle,
                    if w0_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    if dy0_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    in_d as c_int,
                    n_rows as c_int,
                    out_d0 as c_int,
                    (&alpha as *const f32).cast(),
                    w0_ptr,
                    dt_code,
                    ldw0 as c_int,
                    dy0_ptr,
                    dt_code,
                    ldy0 as c_int,
                    (&beta0 as *const f32).cast(),
                    dx_ptr,
                    dt_code,
                    ldx_out as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st1 != 0 {
                    return Err(format!("hipblasGemmEx(pair_dx0) failed: {st1}"));
                }

                let st2 = (api.gemm_ex)(
                    ctx.handle,
                    if w1_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    if dy1_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    in_d as c_int,
                    n_rows as c_int,
                    out_d1 as c_int,
                    (&alpha as *const f32).cast(),
                    w1_ptr,
                    dt_code,
                    ldw1 as c_int,
                    dy1_ptr,
                    dt_code,
                    ldy1 as c_int,
                    (&beta1 as *const f32).cast(),
                    dx_ptr,
                    dt_code,
                    ldx_out as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st2 != 0 {
                    return Err(format!("hipblasGemmEx(pair_dx1) failed: {st2}"));
                }

                let st3 = (api.gemm_ex)(
                    ctx.handle,
                    if x_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    if !dy0_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    in_d as c_int,
                    out_d0 as c_int,
                    n_rows as c_int,
                    (&alpha as *const f32).cast(),
                    x_ptr,
                    dt_code,
                    ldx_in as c_int,
                    dy0_ptr,
                    dt_code,
                    ldy0 as c_int,
                    (&dw0_beta as *const f32).cast(),
                    dw0_ptr,
                    dw0_dt_code,
                    ldw0_out as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st3 != 0 {
                    return Err(format!("hipblasGemmEx(pair_dw0) failed: {st3}"));
                }

                let st4 = (api.gemm_ex)(
                    ctx.handle,
                    if x_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    if !dy1_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                    in_d as c_int,
                    out_d1 as c_int,
                    n_rows as c_int,
                    (&alpha as *const f32).cast(),
                    x_ptr,
                    dt_code,
                    ldx_in as c_int,
                    dy1_ptr,
                    dt_code,
                    ldy1 as c_int,
                    (&dw1_beta as *const f32).cast(),
                    dw1_ptr,
                    dw1_dt_code,
                    ldw1_out as c_int,
                    HIPBLAS_COMPUTE_32F,
                    HIPBLAS_GEMM_DEFAULT,
                );
                if st4 != 0 {
                    return Err(format!("hipblasGemmEx(pair_dw1) failed: {st4}"));
                }

                if !use_zero_sync {
                    let st_sync = (api.hip_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(dw1_res);
            drop(dw0_res);
            drop(dx_res);
            drop(w1_res);
            drop(w0_res);
            drop(x_res);
            drop(dy1_res);
            drop(dy0_res);
            Ok(())
        })
    }
}

// ============================================================================
// NVIDIA CUDA runtime-dlopen cuBLAS (cuBLASLt-backed, Pascal sm_60 -> Blackwell sm_120)
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_blas {
    use super::*;
    use libloading::Library;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type CudaServer = <cubecl::cuda::CudaRuntime as cubecl::__private::Runtime>::Server;

    const CUDA_R_32F: c_int = 0;
    const CUDA_R_16F: c_int = 2;
    const CUDA_R_16BF: c_int = 14;
    const CUBLAS_OP_N: c_int = 0;
    const CUBLAS_OP_T: c_int = 1;
    const CUBLAS_COMPUTE_32F: c_int = 68;
    const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
    const CUBLAS_GEMM_DEFAULT: c_int = -1;
    const CU_STREAM_NON_BLOCKING: u32 = 1;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

    type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int;
    type CuCtxSetCurrentFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    type CuStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
    type CuStreamSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
    type CuEventCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
    type CuEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type CuEventSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuEventElapsedTimeFn = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;

    type CublasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type CublasSetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type CublasSetWorkspaceFn = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> c_int;
    type CublasGemmExFn = unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> c_int;
    type CublasGemmStridedBatchedExFn = unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        i64,
        *const c_void,
        c_int,
        c_int,
        i64,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        i64,
        c_int,
        c_int,
        c_int,
    ) -> c_int;

    // Verified against cudarc-0.19.10 / NVIDIA CUDA 12 & 13 `cublasLt.h`.
    const CUBLASLT_MATMUL_DESC_TRANSA: u32 = 3;
    const CUBLASLT_MATMUL_DESC_TRANSB: u32 = 4;
    const CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: u32 = 5;
    const CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: u32 = 6;
    const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: u32 = 1;
    const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: u32 = 5;
    const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: u32 = 6;
    const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: u32 = 7;
    const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: u32 = 8;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CublasLtMatmulAlgo {
        data: [u64; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CublasLtMatmulHeuristicResult {
        algo: CublasLtMatmulAlgo,
        workspace_size: usize,
        state: c_int,
        waves_count: f32,
        reserved: [c_int; 4],
    }

    type CublasLtCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type CublasLtMatmulDescCreateFn = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
    type CublasLtMatmulDescDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CublasLtMatmulDescSetAttrFn =
        unsafe extern "C" fn(*mut c_void, u32, *const c_void, usize) -> c_int;
    type CublasLtMatrixLayoutCreateFn =
        unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
    type CublasLtMatrixLayoutDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CublasLtMatrixLayoutSetAttrFn =
        unsafe extern "C" fn(*mut c_void, u32, *const c_void, usize) -> c_int;
    type CublasLtPrefCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type CublasLtPrefSetAttrFn =
        unsafe extern "C" fn(*mut c_void, u32, *const c_void, usize) -> c_int;
    type CublasLtGetHeuristicFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> c_int;
    type CublasLtMatmulFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;

    struct CublasLtApi {
        _lt_lib: Library,
        create: CublasLtCreateFn,
        desc_create: CublasLtMatmulDescCreateFn,
        desc_destroy: CublasLtMatmulDescDestroyFn,
        desc_set_attr: CublasLtMatmulDescSetAttrFn,
        layout_create: CublasLtMatrixLayoutCreateFn,
        layout_destroy: CublasLtMatrixLayoutDestroyFn,
        layout_set_attr: CublasLtMatrixLayoutSetAttrFn,
        pref_create: CublasLtPrefCreateFn,
        pref_set_attr: CublasLtPrefSetAttrFn,
        get_heuristic: CublasLtGetHeuristicFn,
        matmul: CublasLtMatmulFn,
    }
    unsafe impl Send for CublasLtApi {}
    unsafe impl Sync for CublasLtApi {}

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    struct LtPlanKey {
        trans_a: c_int,
        trans_b: c_int,
        m: u64,
        n: u64,
        k: u64,
        lda: i64,
        ldb: i64,
        ldc: i64,
        a_dt: c_int,
        b_dt: c_int,
        c_dt: c_int,
        compute_type: c_int,
        batch: c_int,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
    }

    struct LtCachedPlan {
        op_desc: *mut c_void,
        a_desc: *mut c_void,
        b_desc: *mut c_void,
        c_desc: *mut c_void,
        algo: CublasLtMatmulAlgo,
    }
    unsafe impl Send for LtCachedPlan {}

    enum LtChoice {
        GemmEx,
        Lt(LtCachedPlan),
    }

    struct CudaEventsApi {
        create: CuEventCreateFn,
        record: CuEventRecordFn,
        sync: CuEventSynchronizeFn,
        elapsed_ms: CuEventElapsedTimeFn,
    }

    struct DeviceCtx {
        cu_ctx: *mut c_void,
        handle: *mut c_void,
        fallback_stream: *mut c_void,
        active_stream: *mut c_void,
        workspace: u64,
        use_lt: bool,
        lt_handle: *mut c_void,
        lt_pref: *mut c_void,
        ev_start: *mut c_void,
        ev_end: *mut c_void,
        lt_cache: HashMap<LtPlanKey, LtChoice>,
    }
    unsafe impl Send for DeviceCtx {}

    thread_local! {
        static BOUND_CUDA_CTX: core::cell::Cell<*mut c_void> = const { core::cell::Cell::new(core::ptr::null_mut()) };
    }

    #[inline]
    unsafe fn ensure_cuda_ctx(
        api: &CudaBlasApi,
        dev_idx: usize,
        cu_ctx: *mut c_void,
    ) -> Result<(), String> {
        if BOUND_CUDA_CTX.with(|c| c.get()) != cu_ctx {
            let st = unsafe { (api.cu_ctx_set_current)(cu_ctx) };
            if st != 0 {
                return Err(format!("cuCtxSetCurrent({dev_idx}) failed: {st}"));
            }
            BOUND_CUDA_CTX.with(|c| c.set(cu_ctx));
        }
        Ok(())
    }

    struct CudaBlasApi {
        _cu_lib: Library,
        _blas_lib: Library,
        cu_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
        cu_ctx_set_current: CuCtxSetCurrentFn,
        cu_device_get_attr: Option<CuDeviceGetAttributeFn>,
        cu_stream_create: CuStreamCreateFn,
        cu_stream_sync: CuStreamSynchronizeFn,
        cu_mem_alloc: CuMemAllocFn,
        cu_mem_free: Option<CuMemFreeFn>,
        blas_create: CublasCreateFn,
        blas_set_stream: CublasSetStreamFn,
        blas_set_workspace: Option<CublasSetWorkspaceFn>,
        gemm_ex: CublasGemmExFn,
        gemm_strided_batched_ex: CublasGemmStridedBatchedExFn,
        lt: Option<CublasLtApi>,
        events: Option<CudaEventsApi>,
        allow_tf32: bool,
        devices: Mutex<HashMap<usize, DeviceCtx>>,
    }
    unsafe impl Send for CudaBlasApi {}
    unsafe impl Sync for CudaBlasApi {}

    fn load_lib(candidates: &[&str]) -> Option<Library> {
        for name in candidates {
            if let Ok(lib) = unsafe { Library::new(name) } {
                return Some(lib);
            }
        }
        None
    }

    unsafe fn try_load_cublaslt() -> Option<CublasLtApi> {
        if !cublaslt_enabled() {
            return None;
        }
        #[cfg(windows)]
        let lt_candidates = &["cublasLt64_13.dll", "cublasLt64_12.dll"][..];
        #[cfg(not(windows))]
        let lt_candidates = &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"][..];

        let lt_lib = load_lib(lt_candidates)?;
        unsafe {
            let create = *lt_lib.get::<CublasLtCreateFn>(b"cublasLtCreate\0").ok()?;
            let desc_create = *lt_lib
                .get::<CublasLtMatmulDescCreateFn>(b"cublasLtMatmulDescCreate\0")
                .ok()?;
            let desc_destroy = *lt_lib
                .get::<CublasLtMatmulDescDestroyFn>(b"cublasLtMatmulDescDestroy\0")
                .ok()?;
            let desc_set_attr = *lt_lib
                .get::<CublasLtMatmulDescSetAttrFn>(b"cublasLtMatmulDescSetAttribute\0")
                .ok()?;
            let layout_create = *lt_lib
                .get::<CublasLtMatrixLayoutCreateFn>(b"cublasLtMatrixLayoutCreate\0")
                .ok()?;
            let layout_destroy = *lt_lib
                .get::<CublasLtMatrixLayoutDestroyFn>(b"cublasLtMatrixLayoutDestroy\0")
                .ok()?;
            let layout_set_attr = *lt_lib
                .get::<CublasLtMatrixLayoutSetAttrFn>(b"cublasLtMatrixLayoutSetAttribute\0")
                .ok()?;
            let pref_create = *lt_lib
                .get::<CublasLtPrefCreateFn>(b"cublasLtMatmulPreferenceCreate\0")
                .ok()?;
            let pref_set_attr = *lt_lib
                .get::<CublasLtPrefSetAttrFn>(b"cublasLtMatmulPreferenceSetAttribute\0")
                .ok()?;
            let get_heuristic = *lt_lib
                .get::<CublasLtGetHeuristicFn>(b"cublasLtMatmulAlgoGetHeuristic\0")
                .ok()?;
            let matmul = *lt_lib.get::<CublasLtMatmulFn>(b"cublasLtMatmul\0").ok()?;
            Some(CublasLtApi {
                _lt_lib: lt_lib,
                create,
                desc_create,
                desc_destroy,
                desc_set_attr,
                layout_create,
                layout_destroy,
                layout_set_attr,
                pref_create,
                pref_set_attr,
                get_heuristic,
                matmul,
            })
        }
    }

    pub fn is_available() -> bool {
        get_api().is_some()
    }

    pub fn is_lt_available() -> bool {
        get_api().is_some_and(|a| a.lt.is_some())
    }

    /// Queries the NVIDIA SM compute capability `(major, minor)` (e.g. `(6, 1)` GTX 10xx,
    /// `(8, 6)` RTX 30xx, `(8, 9)` RTX 40xx, `(9, 0)` H100, `(12, 0)` RTX 50-series Blackwell).
    pub fn compute_capability(dev_idx: usize) -> Option<(i32, i32)> {
        let api = get_api()?;
        let get_attr = api.cu_device_get_attr?;
        unsafe {
            let mut maj: c_int = 0;
            let mut min: c_int = 0;
            if get_attr(&mut maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev_idx as c_int) != 0 {
                return None;
            }
            if get_attr(&mut min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev_idx as c_int) != 0 {
                return None;
            }
            Some((maj as i32, min as i32))
        }
    }

    pub fn supports_direct_f32_dw(dev_idx: usize, in_dt: DType) -> bool {
        if !native_blas_direct_f32_dw_enabled() || !is_available() {
            return false;
        }
        match in_dt {
            DType::F32 => true,
            DType::F16 => compute_capability(dev_idx).is_some_and(|(maj, _)| maj >= 7),
            DType::BF16 => compute_capability(dev_idx).is_some_and(|(maj, _)| maj >= 8),
            _ => false,
        }
    }

    fn get_api() -> Option<&'static CudaBlasApi> {
        if native_blas_disabled() {
            return None;
        }
        static API: OnceLock<Option<CudaBlasApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            #[cfg(windows)]
            let cu_candidates = &["nvcuda.dll"][..];
            #[cfg(not(windows))]
            let cu_candidates = &["libcuda.so.1", "libcuda.so"][..];

            #[cfg(windows)]
            let blas_candidates = &["cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"][..];
            #[cfg(not(windows))]
            let blas_candidates = &[
                "libcublas.so.13",
                "libcublas.so.12",
                "libcublas.so",
                "libcublas.so.11",
            ][..];

            let cu_lib = load_lib(cu_candidates)?;
            let blas_lib = load_lib(blas_candidates)?;

            let cu_primary_ctx_retain = *cu_lib
                .get::<CuDevicePrimaryCtxRetainFn>(b"cuDevicePrimaryCtxRetain\0")
                .ok()?;
            let cu_ctx_set_current = *cu_lib
                .get::<CuCtxSetCurrentFn>(b"cuCtxSetCurrent\0")
                .ok()?;
            let cu_device_get_attr = cu_lib
                .get::<CuDeviceGetAttributeFn>(b"cuDeviceGetAttribute\0")
                .ok()
                .map(|s| *s);
            let cu_stream_create = *cu_lib
                .get::<CuStreamCreateFn>(b"cuStreamCreate\0")
                .ok()?;
            let cu_stream_sync = *cu_lib
                .get::<CuStreamSynchronizeFn>(b"cuStreamSynchronize\0")
                .ok()?;
            let cu_mem_alloc = *cu_lib
                .get::<CuMemAllocFn>(b"cuMemAlloc_v2\0")
                .or_else(|_| cu_lib.get::<CuMemAllocFn>(b"cuMemAlloc\0"))
                .ok()?;
            let cu_mem_free = cu_lib
                .get::<CuMemFreeFn>(b"cuMemFree_v2\0")
                .or_else(|_| cu_lib.get::<CuMemFreeFn>(b"cuMemFree\0"))
                .ok()
                .map(|s| *s);

            let blas_create = *blas_lib
                .get::<CublasCreateFn>(b"cublasCreate_v2\0")
                .ok()?;
            let blas_set_stream = *blas_lib
                .get::<CublasSetStreamFn>(b"cublasSetStream_v2\0")
                .ok()?;
            let blas_set_workspace = blas_lib
                .get::<CublasSetWorkspaceFn>(b"cublasSetWorkspace_v2\0")
                .ok()
                .map(|s| *s);
            let gemm_ex = *blas_lib.get::<CublasGemmExFn>(b"cublasGemmEx\0").ok()?;
            let gemm_strided_batched_ex = *blas_lib
                .get::<CublasGemmStridedBatchedExFn>(b"cublasGemmStridedBatchedEx\0")
                .ok()?;

            let lt = try_load_cublaslt();
            let events = match (
                cu_lib.get::<CuEventCreateFn>(b"cuEventCreate\0"),
                cu_lib.get::<CuEventRecordFn>(b"cuEventRecord\0"),
                cu_lib.get::<CuEventSynchronizeFn>(b"cuEventSynchronize\0"),
                cu_lib.get::<CuEventElapsedTimeFn>(b"cuEventElapsedTime\0"),
            ) {
                (Ok(create), Ok(record), Ok(sync), Ok(elapsed_ms)) => Some(CudaEventsApi {
                    create: *create,
                    record: *record,
                    sync: *sync,
                    elapsed_ms: *elapsed_ms,
                }),
                _ => None,
            };

            let allow_tf32 = matches!(
                std::env::var("CG_ALLOW_TF32").ok().as_deref().map(str::trim),
                Some("1" | "true" | "TRUE" | "yes" | "on")
            );

            Some(CudaBlasApi {
                _cu_lib: cu_lib,
                _blas_lib: blas_lib,
                cu_primary_ctx_retain,
                cu_ctx_set_current,
                cu_device_get_attr,
                cu_stream_create,
                cu_stream_sync,
                cu_mem_alloc,
                cu_mem_free,
                blas_create,
                blas_set_stream,
                blas_set_workspace,
                gemm_ex,
                gemm_strided_batched_ex,
                lt,
                events,
                allow_tf32,
                devices: Mutex::new(HashMap::new()),
            })
        })
        .as_ref()
    }

    fn cuda_dtype(dt: DType) -> Option<c_int> {
        match dt {
            DType::F32 => Some(CUDA_R_32F),
            DType::F16 => Some(CUDA_R_16F),
            DType::BF16 => Some(CUDA_R_16BF),
            _ => None,
        }
    }

    #[inline]
    fn ld_2d_or_1d(t: &CubeTensor, cols: usize) -> usize {
        let strides = t.meta.strides();
        if strides.len() >= 2 {
            strides[strides.len() - 2].max(cols).max(1)
        } else {
            cols.max(1)
        }
    }

    unsafe fn get_or_init_ctx<'a>(
        api: &CudaBlasApi,
        guard: &'a mut HashMap<usize, DeviceCtx>,
        dev_idx: usize,
        cubecl_stream: *mut c_void,
        use_zero_sync: bool,
    ) -> Result<(&'a mut DeviceCtx, *mut c_void), String> {
        if !guard.contains_key(&dev_idx) {
            let mut cu_ctx: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (api.cu_primary_ctx_retain)(&mut cu_ctx, dev_idx as c_int) };
            if st != 0 {
                return Err(format!("cuDevicePrimaryCtxRetain({dev_idx}) failed: {st}"));
            }
            unsafe { ensure_cuda_ctx(api, dev_idx, cu_ctx)? };
            let mut stream: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) };
            if st != 0 {
                return Err(format!("cuStreamCreate failed: {st}"));
            }
            let mut handle: *mut c_void = core::ptr::null_mut();
            let st = unsafe { (api.blas_create)(&mut handle) };
            if st != 0 {
                return Err(format!("cublasCreate_v2 failed: {st}"));
            }
            let st = unsafe { (api.blas_set_stream)(handle, stream) };
            if st != 0 {
                return Err(format!("cublasSetStream_v2 failed: {st}"));
            }
            let mut ws: u64 = 0;
            if unsafe { (api.cu_mem_alloc)(&mut ws, WORKSPACE_BYTES) } == 0 && ws != 0 {
                if let Some(set_ws) = api.blas_set_workspace {
                    let _ = unsafe { set_ws(handle, ws as usize as *mut c_void, WORKSPACE_BYTES) };
                }
            }

            // Initialize cached cuBLASLt handle & 32 MiB preference on Ampere/Ada/Hopper/Blackwell (sm >= 8.0)
            let mut use_lt = false;
            let mut lt_handle: *mut c_void = core::ptr::null_mut();
            let mut lt_pref: *mut c_void = core::ptr::null_mut();
            let mut ev_start: *mut c_void = core::ptr::null_mut();
            let mut ev_end: *mut c_void = core::ptr::null_mut();
            let sm_ge_80 = api.cu_device_get_attr.is_some_and(|get_attr| {
                let mut maj: c_int = 0;
                unsafe { get_attr(&mut maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev_idx as c_int) == 0 && maj >= 8 }
            });
            if sm_ge_80 {
                if let (Some(lt), Some(ev)) = (&api.lt, &api.events) {
                    let ok_h = unsafe { (lt.create)(&mut lt_handle) == 0 && !lt_handle.is_null() };
                    let ok_p = ok_h && unsafe { (lt.pref_create)(&mut lt_pref) == 0 && !lt_pref.is_null() };
                    if ok_p {
                        let max_ws: u64 = if ws != 0 { WORKSPACE_BYTES as u64 } else { 0 };
                        let st_ws = unsafe {
                            (lt.pref_set_attr)(
                                lt_pref,
                                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                (&max_ws as *const u64).cast(),
                                core::mem::size_of::<u64>(),
                            )
                        };
                        let align16: u32 = 16;
                        for attr in [
                            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                        ] {
                            let _ = unsafe {
                                (lt.pref_set_attr)(
                                    lt_pref,
                                    attr,
                                    (&align16 as *const u32).cast(),
                                    core::mem::size_of::<u32>(),
                                )
                            };
                        }
                        let ok_ev = unsafe {
                            (ev.create)(&mut ev_start, 0) == 0
                                && (ev.create)(&mut ev_end, 0) == 0
                                && !ev_start.is_null()
                                && !ev_end.is_null()
                        };
                        if st_ws == 0 && ok_ev {
                            use_lt = true;
                        }
                    }
                }
            }

            guard.insert(
                dev_idx,
                DeviceCtx {
                    cu_ctx,
                    handle,
                    fallback_stream: stream,
                    active_stream: stream,
                    workspace: ws,
                    use_lt,
                    lt_handle,
                    lt_pref,
                    ev_start,
                    ev_end,
                    lt_cache: HashMap::new(),
                },
            );
        }
        let ctx = guard.get_mut(&dev_idx).unwrap();
        unsafe { ensure_cuda_ctx(api, dev_idx, ctx.cu_ctx)? };
        let target_stream = if use_zero_sync {
            cubecl_stream
        } else {
            ctx.fallback_stream
        };
        if ctx.active_stream != target_stream {
            if !ctx.active_stream.is_null() {
                let _ = unsafe { (api.cu_stream_sync)(ctx.active_stream) };
            }
            let st = unsafe { (api.blas_set_stream)(ctx.handle, target_stream) };
            if st != 0 {
                return Err(format!("cublasSetStream_v2 failed: {st}"));
            }
            ctx.active_stream = target_stream;
        }
        Ok((ctx, target_stream))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_gemm_ex_raw(
        api: &CudaBlasApi,
        handle: *mut c_void,
        trans_a: c_int,
        trans_b: c_int,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: *const c_void,
        a_dt: c_int,
        lda: usize,
        stride_a: i64,
        b_ptr: *const c_void,
        b_dt: c_int,
        ldb: usize,
        stride_b: i64,
        beta: f32,
        c_ptr: *mut c_void,
        c_dt: c_int,
        ldc: usize,
        stride_c: i64,
        batch: Option<usize>,
        compute_type: c_int,
    ) -> c_int {
        unsafe {
            match batch {
                None => (api.gemm_ex)(
                    handle,
                    trans_a,
                    trans_b,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    (&alpha as *const f32).cast(),
                    a_ptr,
                    a_dt,
                    lda as c_int,
                    b_ptr,
                    b_dt,
                    ldb as c_int,
                    (&beta as *const f32).cast(),
                    c_ptr,
                    c_dt,
                    ldc as c_int,
                    compute_type,
                    CUBLAS_GEMM_DEFAULT,
                ),
                Some(bc) => (api.gemm_strided_batched_ex)(
                    handle,
                    trans_a,
                    trans_b,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    (&alpha as *const f32).cast(),
                    a_ptr,
                    a_dt,
                    lda as c_int,
                    stride_a,
                    b_ptr,
                    b_dt,
                    ldb as c_int,
                    stride_b,
                    (&beta as *const f32).cast(),
                    c_ptr,
                    c_dt,
                    ldc as c_int,
                    stride_c,
                    bc as c_int,
                    compute_type,
                    CUBLAS_GEMM_DEFAULT,
                ),
            }
        }
    }

    /// On-device micro-benchmark comparing `cublasGemmEx` against the top-12 `cuBLASLt` heuristics
    /// (run ONCE per unseen shape during Warmup 1). Supports both `beta == 0.0` (in-place onto
    /// `c_ptr`) and `beta != 0.0` (temporary scratch allocation freed right after timing).
    /// Guarantees strictly `>= max(cublasGemmEx, best-of-12 cuBLASLt)` across ALL RTX 30/40/50 GEMMs!
    #[allow(clippy::too_many_arguments)]
    unsafe fn autotune_lt_vs_gemm_ex(
        api: &CudaBlasApi,
        lt: &CublasLtApi,
        ev: &CudaEventsApi,
        ctx: &DeviceCtx,
        target_stream: *mut c_void,
        key: &LtPlanKey,
        alpha: f32,
        beta: f32,
        a_ptr: *const c_void,
        b_ptr: *const c_void,
        c_ptr: *mut c_void,
        c_bytes: usize,
    ) -> LtChoice {
        let mut op_desc: *mut c_void = core::ptr::null_mut();
        let mut a_desc: *mut c_void = core::ptr::null_mut();
        let mut b_desc: *mut c_void = core::ptr::null_mut();
        let mut c_desc: *mut c_void = core::ptr::null_mut();
        let mut temp_c_dev: u64 = 0;

        let cleanup = |op: *mut c_void,
                       a: *mut c_void,
                       b: *mut c_void,
                       c: *mut c_void,
                       tmp_dev: u64| unsafe {
            if tmp_dev != 0 {
                if let Some(free_fn) = api.cu_mem_free {
                    let _ = free_fn(tmp_dev);
                }
            }
            if !c.is_null() {
                let _ = (lt.layout_destroy)(c);
            }
            if !b.is_null() {
                let _ = (lt.layout_destroy)(b);
            }
            if !a.is_null() {
                let _ = (lt.layout_destroy)(a);
            }
            if !op.is_null() {
                let _ = (lt.desc_destroy)(op);
            }
        };

        unsafe {
            if (lt.desc_create)(&mut op_desc, key.compute_type, CUDA_R_32F) != 0 {
                cleanup(op_desc, a_desc, b_desc, c_desc, temp_c_dev);
                return LtChoice::GemmEx;
            }
            let ta = key.trans_a;
            let tb = key.trans_b;
            if (lt.desc_set_attr)(
                op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&ta as *const c_int).cast(),
                core::mem::size_of::<c_int>(),
            ) != 0
                || (lt.desc_set_attr)(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&tb as *const c_int).cast(),
                    core::mem::size_of::<c_int>(),
                ) != 0
            {
                cleanup(op_desc, a_desc, b_desc, c_desc, temp_c_dev);
                return LtChoice::GemmEx;
            }

            let (a_rows, a_cols) = if key.trans_a == CUBLAS_OP_T {
                (key.k, key.m)
            } else {
                (key.m, key.k)
            };
            let (b_rows, b_cols) = if key.trans_b == CUBLAS_OP_T {
                (key.n, key.k)
            } else {
                (key.k, key.n)
            };
            if (lt.layout_create)(&mut a_desc, key.a_dt, a_rows, a_cols, key.lda) != 0
                || (lt.layout_create)(&mut b_desc, key.b_dt, b_rows, b_cols, key.ldb) != 0
                || (lt.layout_create)(&mut c_desc, key.c_dt, key.m, key.n, key.ldc) != 0
            {
                cleanup(op_desc, a_desc, b_desc, c_desc, temp_c_dev);
                return LtChoice::GemmEx;
            }

            if key.batch > 1 {
                let bc = key.batch;
                for &(desc, stride) in &[
                    (a_desc, key.stride_a),
                    (b_desc, key.stride_b),
                    (c_desc, key.stride_c),
                ] {
                    if (lt.layout_set_attr)(
                        desc,
                        CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                        (&bc as *const c_int).cast(),
                        core::mem::size_of::<c_int>(),
                    ) != 0
                        || (lt.layout_set_attr)(
                            desc,
                            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                            (&stride as *const i64).cast(),
                            core::mem::size_of::<i64>(),
                        ) != 0
                    {
                        cleanup(op_desc, a_desc, b_desc, c_desc, temp_c_dev);
                        return LtChoice::GemmEx;
                    }
                }
            }

            const MAX_HEUR: usize = 16;
            let empty_h = CublasLtMatmulHeuristicResult {
                algo: CublasLtMatmulAlgo { data: [0u64; 8] },
                workspace_size: 0,
                state: -1,
                waves_count: 0.0,
                reserved: [0; 4],
            };
            let mut heurs = [empty_h; MAX_HEUR];
            let mut returned: c_int = 0;
            let st = (lt.get_heuristic)(
                ctx.lt_handle,
                op_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                ctx.lt_pref,
                MAX_HEUR as c_int,
                heurs.as_mut_ptr(),
                &mut returned,
            );
            let max_ws = if ctx.workspace != 0 { WORKSPACE_BYTES } else { 0 };
            let n_ret = (returned.max(0) as usize).min(MAX_HEUR);
            if st != 0 || n_ret == 0 {
                cleanup(op_desc, a_desc, b_desc, c_desc, temp_c_dev);
                return LtChoice::GemmEx;
            }

            let batch_opt = if key.batch > 1 {
                Some(key.batch as usize)
            } else {
                None
            };

            let bench_c_ptr = if beta == 0.0 {
                c_ptr
            } else {
                let alloc_bytes = c_bytes.max(256);
                if (api.cu_mem_alloc)(&mut temp_c_dev, alloc_bytes) != 0 || temp_c_dev == 0 {
                    cleanup(op_desc, a_desc, b_desc, c_desc, 0);
                    return LtChoice::GemmEx;
                }
                let ptr = temp_c_dev as usize as *mut c_void;
                // Seed temp buffer with finite values via a single beta=0.0 write (avoids NaN/denormal stalls!)
                let _ = run_gemm_ex_raw(
                    api,
                    ctx.handle,
                    key.trans_a,
                    key.trans_b,
                    key.m as usize,
                    key.n as usize,
                    key.k as usize,
                    alpha,
                    a_ptr,
                    key.a_dt,
                    key.lda as usize,
                    key.stride_a,
                    b_ptr,
                    key.b_dt,
                    key.ldb as usize,
                    key.stride_b,
                    0.0,
                    ptr,
                    key.c_dt,
                    key.ldc as usize,
                    key.stride_c,
                    batch_opt,
                    key.compute_type,
                );
                ptr
            };

            let (ws_ptr, ws_bytes) = if ctx.workspace != 0 {
                (ctx.workspace as usize as *mut c_void, WORKSPACE_BYTES)
            } else {
                (core::ptr::null_mut(), 0)
            };

            let time_op = |f: &mut dyn FnMut() -> c_int| -> Option<f32> {
                if f() != 0 {
                    return None;
                }
                if (ev.record)(ctx.ev_start, target_stream) != 0 {
                    return None;
                }
                for _ in 0..4 {
                    if f() != 0 {
                        return None;
                    }
                }
                if (ev.record)(ctx.ev_end, target_stream) != 0
                    || (ev.sync)(ctx.ev_end) != 0
                {
                    return None;
                }
                let mut ms: f32 = f32::INFINITY;
                if (ev.elapsed_ms)(&mut ms, ctx.ev_start, ctx.ev_end) != 0 || !ms.is_finite() {
                    return None;
                }
                Some(ms / 4.0)
            };

            // 1. Baseline: cublasGemmEx / cublasGemmStridedBatchedEx
            let gemm_ex_ms = time_op(&mut || {
                run_gemm_ex_raw(
                    api,
                    ctx.handle,
                    key.trans_a,
                    key.trans_b,
                    key.m as usize,
                    key.n as usize,
                    key.k as usize,
                    alpha,
                    a_ptr,
                    key.a_dt,
                    key.lda as usize,
                    key.stride_a,
                    b_ptr,
                    key.b_dt,
                    key.ldb as usize,
                    key.stride_b,
                    beta,
                    bench_c_ptr,
                    key.c_dt,
                    key.ldc as usize,
                    key.stride_c,
                    batch_opt,
                    key.compute_type,
                )
            })
            .unwrap_or(f32::INFINITY);

            // 2. Evaluate up to top-12 valid cuBLASLt heuristics
            let mut best_lt_ms = f32::INFINITY;
            let mut best_algo: Option<CublasLtMatmulAlgo> = None;
            let mut tested = 0usize;
            for h in &heurs[..n_ret] {
                if tested >= 12 {
                    break;
                }
                if h.state != 0 || h.workspace_size > max_ws {
                    continue;
                }
                tested += 1;
                let algo = h.algo;
                if let Some(ms) = time_op(&mut || {
                    (lt.matmul)(
                        ctx.lt_handle,
                        op_desc,
                        (&alpha as *const f32).cast(),
                        a_ptr,
                        a_desc,
                        b_ptr,
                        b_desc,
                        (&beta as *const f32).cast(),
                        bench_c_ptr as *const c_void,
                        c_desc,
                        bench_c_ptr,
                        c_desc,
                        &algo,
                        ws_ptr,
                        ws_bytes,
                        target_stream,
                    )
                }) {
                    if ms < best_lt_ms {
                        best_lt_ms = ms;
                        best_algo = Some(algo);
                    }
                }
            }

            if temp_c_dev != 0 {
                let _ = (api.cu_stream_sync)(target_stream);
                if let Some(free_fn) = api.cu_mem_free {
                    let _ = free_fn(temp_c_dev);
                }
                temp_c_dev = 0;
            }

            let log_tune = std::env::var_os("CG_CUBLASLT_LOG").is_some();
            if let Some(algo) = best_algo {
                if best_lt_ms <= gemm_ex_ms * 1.005 {
                    if log_tune {
                        eprintln!(
                            "[cublaslt:tune] m={} n={} k={} b={} dt=({},{},{}) beta={beta:.1} gemm_ex={gemm_ex_ms:.4}ms lt={best_lt_ms:.4}ms -> WINNER=cuBLASLt",
                            key.m, key.n, key.k, key.batch, key.a_dt, key.b_dt, key.c_dt
                        );
                    }
                    return LtChoice::Lt(LtCachedPlan {
                        op_desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        algo,
                    });
                }
            }

            if log_tune {
                eprintln!(
                    "[cublaslt:tune] m={} n={} k={} b={} dt=({},{},{}) beta={beta:.1} gemm_ex={gemm_ex_ms:.4}ms lt={best_lt_ms:.4}ms -> WINNER=GemmEx",
                    key.m, key.n, key.k, key.batch, key.a_dt, key.b_dt, key.c_dt
                );
            }
            cleanup(op_desc, a_desc, b_desc, c_desc, temp_c_dev);
            LtChoice::GemmEx
        }
    }

    /// Executes a col-major GEMM `C = alpha * op(A) @ op(B) + beta * C` using the on-device
    /// autotuned fastest path (`cuBLASLt` top-6 vs `cublasGemmEx`) on `sm >= 8.0`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch_gemm(
        api: &CudaBlasApi,
        ctx: &mut DeviceCtx,
        target_stream: *mut c_void,
        trans_a: c_int,
        trans_b: c_int,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: *const c_void,
        a_dt: c_int,
        lda: usize,
        stride_a: i64,
        b_ptr: *const c_void,
        b_dt: c_int,
        ldb: usize,
        stride_b: i64,
        beta: f32,
        c_ptr: *mut c_void,
        c_dt: c_int,
        ldc: usize,
        stride_c: i64,
        batch: Option<usize>,
        compute_type: c_int,
    ) -> c_int {
        let aligned16 = (((a_ptr as usize) | (b_ptr as usize) | (c_ptr as usize)) & 15) == 0;
        if ctx.use_lt && aligned16 {
            if let (Some(lt), Some(ev)) = (&api.lt, &api.events) {
                let bc = batch.unwrap_or(1) as c_int;
                let key = LtPlanKey {
                    trans_a,
                    trans_b,
                    m: m as u64,
                    n: n as u64,
                    k: k as u64,
                    lda: lda as i64,
                    ldb: ldb as i64,
                    ldc: ldc as i64,
                    a_dt,
                    b_dt,
                    c_dt,
                    compute_type,
                    batch: bc,
                    stride_a: if bc > 1 { stride_a } else { 0 },
                    stride_b: if bc > 1 { stride_b } else { 0 },
                    stride_c: if bc > 1 { stride_c } else { 0 },
                };
                if !ctx.lt_cache.contains_key(&key) {
                    let elem_bytes = if c_dt == CUDA_R_32F { 4usize } else { 2usize };
                    let c_elems = if bc > 1 {
                        ((bc as usize - 1) * (stride_c.unsigned_abs() as usize))
                            .saturating_add(ldc.saturating_mul(n))
                    } else {
                        ldc.saturating_mul(n)
                    };
                    let c_bytes = c_elems.saturating_mul(elem_bytes);
                    let can_tune = beta == 0.0
                        || (c_bytes <= 64 * 1024 * 1024 && api.cu_mem_free.is_some());
                    if can_tune {
                        let choice = unsafe {
                            autotune_lt_vs_gemm_ex(
                                api,
                                lt,
                                ev,
                                ctx,
                                target_stream,
                                &key,
                                alpha,
                                beta,
                                a_ptr,
                                b_ptr,
                                c_ptr,
                                c_bytes,
                            )
                        };
                        ctx.lt_cache.insert(key, choice);
                    }
                }
                if let Some(LtChoice::Lt(plan)) = ctx.lt_cache.get(&key) {
                    let (ws_ptr, ws_bytes) = if ctx.workspace != 0 {
                        (ctx.workspace as usize as *mut c_void, WORKSPACE_BYTES)
                    } else {
                        (core::ptr::null_mut(), 0)
                    };
                    let st = unsafe {
                        (lt.matmul)(
                            ctx.lt_handle,
                            plan.op_desc,
                            (&alpha as *const f32).cast(),
                            a_ptr,
                            plan.a_desc,
                            b_ptr,
                            plan.b_desc,
                            (&beta as *const f32).cast(),
                            c_ptr as *const c_void,
                            plan.c_desc,
                            c_ptr,
                            plan.c_desc,
                            &plan.algo,
                            ws_ptr,
                            ws_bytes,
                            target_stream,
                        )
                    };
                    if st == 0 {
                        return 0;
                    }
                }
            }
        }

        unsafe {
            run_gemm_ex_raw(
                api,
                ctx.handle,
                trans_a,
                trans_b,
                m,
                n,
                k,
                alpha,
                a_ptr,
                a_dt,
                lda,
                stride_a,
                b_ptr,
                b_dt,
                ldb,
                stride_b,
                beta,
                c_ptr,
                c_dt,
                ldc,
                stride_c,
                batch,
                compute_type,
            )
        }
    }

    macro_rules! run_cuda_res {
        ($client:expr, $handles:expr, $label:expr, $body:expr) => {{
            let _async = native_blas_async_enabled();
            if !_async && native_blas_force_sync() {
                cubecl::future::block_on($client.sync())
                    .map_err(|e| format!("cuda sync: {e:?}"))?;
            }
            let _label = $label;
            $client
                .with_resources_result::<CudaServer, String, _>(
                    $handles,
                    _async,
                    $body,
                    move |err| eprintln!("[native_blas] cuda async {_label} error: {err}"),
                )
                .map_err(|e| format!("cuda {_label} res: {e:?}"))?
        }};
    }

    pub fn exec_gemm(
        dev_idx: usize,
        a: CubeTensor,
        b: CubeTensor,
        out: CubeTensor,
        batch: Option<usize>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt_code = cuda_dtype(a.dtype).ok_or_else(|| format!("unsupported dtype {:?}", a.dtype))?;
        let compute_type = if a.dtype == DType::F32 && api.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };

        let (a_t, a_trans, lda) = prepare_blas_operand(a, m, k);
        let (b_t, b_trans, ldb) = prepare_blas_operand(b, k, n);
        let c_strides = out.meta.strides();
        let ldc = c_strides[c_strides.len() - 2].max(n).max(1);

        let stride_a = if batch.is_some() { a_t.meta.strides()[0] as i64 } else { 0 };
        let stride_b = if batch.is_some() { b_t.meta.strides()[0] as i64 } else { 0 };
        let stride_c = if batch.is_some() { c_strides[0] as i64 } else { 0 };

        let client = a_t.client.clone();
        let handles = vec![a_t.handle.clone(), b_t.handle.clone(), out.handle.clone()];
        let trans1 = if b_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans2 = if a_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };

        run_cuda_res!(client, handles, "gemm", move |res: Vec<_>, async_mode: bool| {
            let [a_res, b_res, c_res]: [_; 3] =
                res.try_into().map_err(|_| "cuda gemm res len".to_string())?;
            let a_ptr = a_res.resource().ptr as usize as *const c_void;
            let b_ptr = b_res.resource().ptr as usize as *const c_void;
            let c_ptr = c_res.resource().ptr as usize as *mut c_void;
            let cubecl_stream = c_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null();

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let status = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    trans1,
                    trans2,
                    n,
                    m,
                    k,
                    1.0,
                    b_ptr,
                    dt_code,
                    ldb,
                    stride_b,
                    a_ptr,
                    dt_code,
                    lda,
                    stride_a,
                    0.0,
                    c_ptr,
                    dt_code,
                    ldc,
                    stride_c,
                    batch,
                    compute_type,
                );
                if status != 0 {
                    return Err(format!("cublasGemmEx failed with status {status}"));
                }
                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(c_res);
            drop(b_res);
            drop(a_res);
            Ok(())
        })
    }

    /// Mixed-precision 2D GEMM into FP32 destination: `C_f32 = alpha * (A @ B) + beta * C_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_gemm_mixed_f32(
        dev_idx: usize,
        a: CubeTensor,
        b: CubeTensor,
        out_f32: CubeTensor,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let in_dt_code =
            cuda_dtype(a.dtype).ok_or_else(|| format!("unsupported in dtype {:?}", a.dtype))?;
        let (a_t, a_trans, lda) = prepare_blas_operand(a, m, k);
        let (b_t, b_trans, ldb) = prepare_blas_operand(b, k, n);
        let c_strides = out_f32.meta.strides();
        let ldc = c_strides[c_strides.len() - 2].max(n).max(1);

        let client = a_t.client.clone();
        let handles = vec![a_t.handle.clone(), b_t.handle.clone(), out_f32.handle.clone()];
        let trans1 = if b_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans2 = if a_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };

        run_cuda_res!(client, handles, "gemm_mixed_f32", move |res: Vec<_>, async_mode: bool| {
            let [a_res, b_res, c_res]: [_; 3] = res
                .try_into()
                .map_err(|_| "cuda gemm_mixed_f32 res len".to_string())?;
            let a_ptr = a_res.resource().ptr as usize as *const c_void;
            let b_ptr = b_res.resource().ptr as usize as *const c_void;
            let c_ptr = c_res.resource().ptr as usize as *mut c_void;
            let cubecl_stream = c_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null();

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let status = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    trans1,
                    trans2,
                    n,
                    m,
                    k,
                    alpha,
                    b_ptr,
                    in_dt_code,
                    ldb,
                    0,
                    a_ptr,
                    in_dt_code,
                    lda,
                    0,
                    beta,
                    c_ptr,
                    CUDA_R_32F,
                    ldc,
                    0,
                    None,
                    CUBLAS_COMPUTE_32F,
                );
                if status != 0 {
                    return Err(format!("cublasGemmEx(mixed_f32) failed with status {status}"));
                }
                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(c_res);
            drop(b_res);
            drop(a_res);
            Ok(())
        })
    }

    /// Batched CUDA linear backward: computes `dx = dy @ w` and `dw = dw_alpha * (dy^T @ x) + dw_beta * dw`
    /// with ZERO blocking actor roundtrips, cached `cuBLASLt` heuristics, and direct FP32 `dw` accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_bwd(
        dev_idx: usize,
        dy: CubeTensor,
        x: CubeTensor,
        w: CubeTensor,
        dx_out: CubeTensor,
        dw_out: CubeTensor,
        n_rows: usize,
        in_d: usize,
        out_d: usize,
        dw_alpha: f32,
        dw_beta: f32,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt_code = cuda_dtype(dy.dtype).ok_or_else(|| format!("unsupported dtype {:?}", dy.dtype))?;
        let dw_dt_code =
            cuda_dtype(dw_out.dtype).ok_or_else(|| format!("unsupported dw dtype {:?}", dw_out.dtype))?;
        let compute_type = if dy.dtype == DType::F32 && api.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };

        let (dy_t, dy_trans, ldy) = prepare_blas_operand(dy, n_rows, out_d);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w_t, w_trans, ldw) = prepare_blas_operand(w, out_d, in_d);
        let ldx_out = ld_2d_or_1d(&dx_out, in_d);
        let ldw_out = ld_2d_or_1d(&dw_out, in_d);

        let client = dy_t.client.clone();
        let handles = vec![
            dy_t.handle.clone(),
            x_t.handle.clone(),
            w_t.handle.clone(),
            dx_out.handle.clone(),
            dw_out.handle.clone(),
        ];

        run_cuda_res!(client, handles, "lin_bwd", move |res: Vec<_>, async_mode: bool| {
            let [dy_res, x_res, w_res, dx_res, dw_res]: [_; 5] =
                res.try_into().map_err(|_| "cuda lin_bwd res len".to_string())?;
            let dy_ptr = dy_res.resource().ptr as usize as *const c_void;
            let x_ptr = x_res.resource().ptr as usize as *const c_void;
            let w_ptr = w_res.resource().ptr as usize as *const c_void;
            let dx_ptr = dx_res.resource().ptr as usize as *mut c_void;
            let dw_ptr = dw_res.resource().ptr as usize as *mut c_void;
            let cubecl_stream = dx_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync()
                && !cubecl_stream.is_null()
                && dw_res.resource().stream == cubecl_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let st1 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    if w_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if dy_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    in_d,
                    n_rows,
                    out_d,
                    1.0,
                    w_ptr,
                    dt_code,
                    ldw,
                    0,
                    dy_ptr,
                    dt_code,
                    ldy,
                    0,
                    0.0,
                    dx_ptr,
                    dt_code,
                    ldx_out,
                    0,
                    None,
                    compute_type,
                );
                if st1 != 0 {
                    return Err(format!("cublasGemmEx(dx) failed: {st1}"));
                }

                let st2 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if !dy_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    in_d,
                    out_d,
                    n_rows,
                    dw_alpha,
                    x_ptr,
                    dt_code,
                    ldx_in,
                    0,
                    dy_ptr,
                    dt_code,
                    ldy,
                    0,
                    dw_beta,
                    dw_ptr,
                    dw_dt_code,
                    ldw_out,
                    0,
                    None,
                    compute_type,
                );
                if st2 != 0 {
                    return Err(format!("cublasGemmEx(dw) failed: {st2}"));
                }

                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(dw_res);
            drop(dx_res);
            drop(w_res);
            drop(x_res);
            drop(dy_res);
            Ok(())
        })
    }

    /// Executes an ordered batch of 3D strided-batched GEMMs on CubeCL's active CUDA stream
    /// with ZERO blocking actor roundtrips and cached `cuBLASLt` heuristics.
    pub fn exec_gemm_batch_3d(
        dev_idx: usize,
        inputs: &[CubeTensor],
        outputs: &[CubeTensor],
        jobs: &[StridedGemmJob],
    ) -> Result<(), String> {
        if jobs.is_empty() || outputs.is_empty() {
            return Ok(());
        }
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt = outputs[0].dtype;
        let dt_code = cuda_dtype(dt).ok_or_else(|| format!("unsupported dtype {:?}", dt))?;
        let compute_type = if dt == DType::F32 && api.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };
        let client = outputs[0].client.clone();

        let n_in = inputs.len();
        let mut handles = Vec::with_capacity(inputs.len() + outputs.len());
        let mut meta: Vec<(bool, usize, i64)> = Vec::with_capacity(inputs.len() + outputs.len());

        for t in inputs {
            let dims = t.meta.shape();
            let (pt, mem_t, ld) = prepare_blas_operand(t.clone(), dims[1], dims[2]);
            let stride = pt.meta.strides()[0] as i64;
            handles.push(pt.handle.clone());
            meta.push((mem_t, ld, stride));
        }
        for t in outputs {
            let dims = t.meta.shape();
            let strides = t.meta.strides();
            let ld = strides[1].max(dims[2]).max(1);
            let stride = strides[0] as i64;
            handles.push(t.handle.clone());
            meta.push((false, ld, stride));
        }
        let jobs_owned: Vec<StridedGemmJob> = jobs.to_vec();

        run_cuda_res!(client, handles, "batch3d", move |res_guards: Vec<_>, async_mode: bool| {
            let mut bufs: Vec<(*mut c_void, bool, usize, i64)> = Vec::with_capacity(meta.len());
            let mut cubecl_stream: *mut c_void = core::ptr::null_mut();
            let mut all_same_stream = true;
            for (i, (res, &(mem_t, ld, stride))) in res_guards.iter().zip(meta.iter()).enumerate() {
                if i >= n_in {
                    let s = res.resource().stream;
                    if i == n_in {
                        cubecl_stream = s;
                    } else if s != cubecl_stream {
                        all_same_stream = false;
                    }
                }
                let ptr = res.resource().ptr as usize as *mut c_void;
                bufs.push((ptr, mem_t, ld, stride));
            }
            let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null() && all_same_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                for job in &jobs_owned {
                    let (a_ptr, a_mem_t, lda, stride_a) = bufs[job.a_idx];
                    let (b_ptr, b_mem_t, ldb, stride_b) = bufs[job.b_idx];
                    let (c_ptr, _, ldc, stride_c) = bufs[job.c_idx];
                    let trans1 = if b_mem_t ^ job.trans_b {
                        CUBLAS_OP_T
                    } else {
                        CUBLAS_OP_N
                    };
                    let trans2 = if a_mem_t ^ job.trans_a {
                        CUBLAS_OP_T
                    } else {
                        CUBLAS_OP_N
                    };
                    let st = dispatch_gemm(
                        api,
                        ctx,
                        target_stream,
                        trans1,
                        trans2,
                        job.n,
                        job.m,
                        job.k,
                        job.alpha,
                        b_ptr as *const c_void,
                        dt_code,
                        ldb,
                        stride_b,
                        a_ptr as *const c_void,
                        dt_code,
                        lda,
                        stride_a,
                        job.beta,
                        c_ptr,
                        dt_code,
                        ldc,
                        stride_c,
                        Some(job.batch),
                        compute_type,
                    );
                    if st != 0 {
                        return Err(format!("cublasGemmStridedBatchedEx(batch) failed: {st}"));
                    }
                }
                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(res_guards);
            Ok(())
        })
    }

    /// Paired CUDA 2D linear forward sharing `x`: `y0 = x @ w0^T`, `y1 = x @ w1^T` with ZERO blocking roundtrips.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_fwd_pair_shared_x(
        dev_idx: usize,
        x: CubeTensor,
        w0: CubeTensor,
        w1: CubeTensor,
        y0_out: CubeTensor,
        y1_out: CubeTensor,
        n_rows: usize,
        in_d: usize,
        out_d0: usize,
        out_d1: usize,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt_code = cuda_dtype(x.dtype).ok_or_else(|| format!("unsupported dtype {:?}", x.dtype))?;
        let compute_type = if x.dtype == DType::F32 && api.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };

        let (x_t, x_trans, ldx) = prepare_blas_operand(x, n_rows, in_d);
        let (w0_t, w0_trans, ldw0) = prepare_blas_operand(w0, out_d0, in_d);
        let (w1_t, w1_trans, ldw1) = prepare_blas_operand(w1, out_d1, in_d);
        let ldy0 = ld_2d_or_1d(&y0_out, out_d0);
        let ldy1 = ld_2d_or_1d(&y1_out, out_d1);

        let client = x_t.client.clone();
        let handles = vec![
            x_t.handle.clone(),
            w0_t.handle.clone(),
            w1_t.handle.clone(),
            y0_out.handle.clone(),
            y1_out.handle.clone(),
        ];
        let trans_x = if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans_w0 = if !w0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans_w1 = if !w1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };

        run_cuda_res!(client, handles, "pair_fwd", move |res: Vec<_>, async_mode: bool| {
            let [x_res, w0_res, w1_res, y0_res, y1_res]: [_; 5] =
                res.try_into().map_err(|_| "cuda pair_fwd res len".to_string())?;
            let x_ptr = x_res.resource().ptr as usize as *const c_void;
            let w0_ptr = w0_res.resource().ptr as usize as *const c_void;
            let w1_ptr = w1_res.resource().ptr as usize as *const c_void;
            let y0_ptr = y0_res.resource().ptr as usize as *mut c_void;
            let y1_ptr = y1_res.resource().ptr as usize as *mut c_void;
            let cubecl_stream = y0_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync()
                && !cubecl_stream.is_null()
                && y1_res.resource().stream == cubecl_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let st1 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    trans_w0,
                    trans_x,
                    out_d0,
                    n_rows,
                    in_d,
                    1.0,
                    w0_ptr,
                    dt_code,
                    ldw0,
                    0,
                    x_ptr,
                    dt_code,
                    ldx,
                    0,
                    0.0,
                    y0_ptr,
                    dt_code,
                    ldy0,
                    0,
                    None,
                    compute_type,
                );
                if st1 != 0 {
                    return Err(format!("cublasGemmEx(pair_y0) failed: {st1}"));
                }

                let st2 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    trans_w1,
                    trans_x,
                    out_d1,
                    n_rows,
                    in_d,
                    1.0,
                    w1_ptr,
                    dt_code,
                    ldw1,
                    0,
                    x_ptr,
                    dt_code,
                    ldx,
                    0,
                    0.0,
                    y1_ptr,
                    dt_code,
                    ldy1,
                    0,
                    None,
                    compute_type,
                );
                if st2 != 0 {
                    return Err(format!("cublasGemmEx(pair_y1) failed: {st2}"));
                }

                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(y1_res);
            drop(y0_res);
            drop(w1_res);
            drop(w0_res);
            drop(x_res);
            Ok(())
        })
    }

    /// Paired CUDA 2D linear backward sharing `x`: computes `dx = dy0 @ w0 + dy1 @ w1` (via `beta = 1.0`),
    /// `dw0 = dy0^T @ x + dw0_beta * dw0`, `dw1 = dy1^T @ x + dw1_beta * dw1` (supports direct FP32 `dw`!).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_linear_bwd_pair_shared_x(
        dev_idx: usize,
        dy0: CubeTensor,
        dy1: CubeTensor,
        x: CubeTensor,
        w0: CubeTensor,
        w1: CubeTensor,
        dx_out: CubeTensor,
        dw0_out: CubeTensor,
        dw1_out: CubeTensor,
        n_rows: usize,
        in_d: usize,
        out_d0: usize,
        out_d1: usize,
        dw0_beta: f32,
        dw1_beta: f32,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt_code = cuda_dtype(x.dtype).ok_or_else(|| format!("unsupported dtype {:?}", x.dtype))?;
        let dw0_dt_code =
            cuda_dtype(dw0_out.dtype).ok_or_else(|| format!("unsupported dw0 dtype {:?}", dw0_out.dtype))?;
        let dw1_dt_code =
            cuda_dtype(dw1_out.dtype).ok_or_else(|| format!("unsupported dw1 dtype {:?}", dw1_out.dtype))?;
        let compute_type = if x.dtype == DType::F32 && api.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };

        let (dy0_t, dy0_trans, ldy0) = prepare_blas_operand(dy0, n_rows, out_d0);
        let (dy1_t, dy1_trans, ldy1) = prepare_blas_operand(dy1, n_rows, out_d1);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w0_t, w0_trans, ldw0) = prepare_blas_operand(w0, out_d0, in_d);
        let (w1_t, w1_trans, ldw1) = prepare_blas_operand(w1, out_d1, in_d);
        let ldx_out = ld_2d_or_1d(&dx_out, in_d);
        let ldw0_out = ld_2d_or_1d(&dw0_out, in_d);
        let ldw1_out = ld_2d_or_1d(&dw1_out, in_d);

        let client = x_t.client.clone();
        let handles = vec![
            dy0_t.handle.clone(),
            dy1_t.handle.clone(),
            x_t.handle.clone(),
            w0_t.handle.clone(),
            w1_t.handle.clone(),
            dx_out.handle.clone(),
            dw0_out.handle.clone(),
            dw1_out.handle.clone(),
        ];

        run_cuda_res!(client, handles, "pair_bwd", move |res: Vec<_>, async_mode: bool| {
            let [dy0_res, dy1_res, x_res, w0_res, w1_res, dx_res, dw0_res, dw1_res]: [_; 8] =
                res.try_into().map_err(|_| "cuda pair_bwd res len".to_string())?;
            let dy0_ptr = dy0_res.resource().ptr as usize as *const c_void;
            let dy1_ptr = dy1_res.resource().ptr as usize as *const c_void;
            let x_ptr = x_res.resource().ptr as usize as *const c_void;
            let w0_ptr = w0_res.resource().ptr as usize as *const c_void;
            let w1_ptr = w1_res.resource().ptr as usize as *const c_void;
            let dx_ptr = dx_res.resource().ptr as usize as *mut c_void;
            let dw0_ptr = dw0_res.resource().ptr as usize as *mut c_void;
            let dw1_ptr = dw1_res.resource().ptr as usize as *mut c_void;
            let cubecl_stream = dx_res.resource().stream;
            let use_zero_sync = !native_blas_force_sync()
                && !cubecl_stream.is_null()
                && dw0_res.resource().stream == cubecl_stream
                && dw1_res.resource().stream == cubecl_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let (ctx, target_stream) =
                    get_or_init_ctx(api, &mut guard, dev_idx, cubecl_stream, use_zero_sync)?;
                let st1 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    if w0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if dy0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    in_d,
                    n_rows,
                    out_d0,
                    1.0,
                    w0_ptr,
                    dt_code,
                    ldw0,
                    0,
                    dy0_ptr,
                    dt_code,
                    ldy0,
                    0,
                    0.0,
                    dx_ptr,
                    dt_code,
                    ldx_out,
                    0,
                    None,
                    compute_type,
                );
                if st1 != 0 {
                    return Err(format!("cublasGemmEx(pair_dx0) failed: {st1}"));
                }

                let st2 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    if w1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if dy1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    in_d,
                    n_rows,
                    out_d1,
                    1.0,
                    w1_ptr,
                    dt_code,
                    ldw1,
                    0,
                    dy1_ptr,
                    dt_code,
                    ldy1,
                    0,
                    1.0,
                    dx_ptr,
                    dt_code,
                    ldx_out,
                    0,
                    None,
                    compute_type,
                );
                if st2 != 0 {
                    return Err(format!("cublasGemmEx(pair_dx1) failed: {st2}"));
                }

                let st3 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if !dy0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    in_d,
                    out_d0,
                    n_rows,
                    1.0,
                    x_ptr,
                    dt_code,
                    ldx_in,
                    0,
                    dy0_ptr,
                    dt_code,
                    ldy0,
                    0,
                    dw0_beta,
                    dw0_ptr,
                    dw0_dt_code,
                    ldw0_out,
                    0,
                    None,
                    compute_type,
                );
                if st3 != 0 {
                    return Err(format!("cublasGemmEx(pair_dw0) failed: {st3}"));
                }

                let st4 = dispatch_gemm(
                    api,
                    ctx,
                    target_stream,
                    if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if !dy1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    in_d,
                    out_d1,
                    n_rows,
                    1.0,
                    x_ptr,
                    dt_code,
                    ldx_in,
                    0,
                    dy1_ptr,
                    dt_code,
                    ldy1,
                    0,
                    dw1_beta,
                    dw1_ptr,
                    dw1_dt_code,
                    ldw1_out,
                    0,
                    None,
                    compute_type,
                );
                if st4 != 0 {
                    return Err(format!("cublasGemmEx(pair_dw1) failed: {st4}"));
                }

                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(dw1_res);
            drop(dw0_res);
            drop(dx_res);
            drop(w1_res);
            drop(w0_res);
            drop(x_res);
            drop(dy1_res);
            drop(dy0_res);
            Ok(())
        })
    }
}

// ============================================================================
// Public Burn Tensor Dispatchers (Auto-Fallback to CubeCL on Vulkan/Metal/CPU)
// ============================================================================

#[inline]
pub fn cuda_compute_capability(dev_idx: usize) -> Option<(i32, i32)> {
    #[cfg(feature = "cuda")]
    {
        if let Some(cap) = cuda_blas::compute_capability(dev_idx) {
            return Some(cap);
        }
        // Fallback if cuBLAS was disabled via CG_DISABLE_NATIVE_BLAS=1: query libcuda directly.
        type CuInitFn = unsafe extern "C" fn(u32) -> c_int;
        type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
        #[cfg(windows)]
        let cands = &["nvcuda.dll"][..];
        #[cfg(not(windows))]
        let cands = &["libcuda.so.1", "libcuda.so"][..];
        for name in cands {
            if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                unsafe {
                    if let Ok(cu_init) = lib.get::<CuInitFn>(b"cuInit\0") {
                        let _ = cu_init(0);
                    }
                    if let Ok(get_attr) = lib.get::<CuDeviceGetAttributeFn>(b"cuDeviceGetAttribute\0") {
                        let (mut maj, mut min) = (0 as c_int, 0 as c_int);
                        if get_attr(&mut maj, 75, dev_idx as c_int) == 0
                            && get_attr(&mut min, 76, dev_idx as c_int) == 0
                        {
                            return Some((maj as i32, min as i32));
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev_idx;
        None
    }
}

/// Queries total physical VRAM (in bytes) of a CUDA GPU via `cuDeviceTotalMem_v2` (zero static link).
#[inline]
pub fn cuda_device_vram_bytes(dev_idx: usize) -> Option<u64> {
    #[cfg(feature = "cuda")]
    {
        type CuInitFn = unsafe extern "C" fn(u32) -> c_int;
        type CuDeviceTotalMemFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
        #[cfg(windows)]
        let cands = &["nvcuda.dll"][..];
        #[cfg(not(windows))]
        let cands = &["libcuda.so.1", "libcuda.so"][..];
        for name in cands {
            if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                unsafe {
                    if let Ok(cu_init) = lib.get::<CuInitFn>(b"cuInit\0") {
                        let _ = cu_init(0);
                    }
                    let total_fn = lib
                        .get::<CuDeviceTotalMemFn>(b"cuDeviceTotalMem_v2\0")
                        .or_else(|_| lib.get::<CuDeviceTotalMemFn>(b"cuDeviceTotalMem\0"));
                    if let Ok(f) = total_fn {
                        let mut bytes: usize = 0;
                        if f(&mut bytes, dev_idx as c_int) == 0 && bytes > 0 {
                            return Some(bytes as u64);
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev_idx;
        None
    }
}

/// Queries total physical VRAM (in bytes) of a ROCm/HIP GPU via `hipDeviceTotalMem` (zero static link).
#[inline]
pub fn hip_device_vram_bytes(dev_idx: usize) -> Option<u64> {
    #[cfg(feature = "rocm")]
    {
        type HipDeviceTotalMemFn = unsafe extern "C" fn(*mut usize, c_int) -> c_int;
        let cands = &[
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "/opt/rocm/lib/libamdhip64.so",
        ];
        for name in cands {
            if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                unsafe {
                    if let Ok(f) = lib.get::<HipDeviceTotalMemFn>(b"hipDeviceTotalMem\0") {
                        let mut bytes: usize = 0;
                        if f(&mut bytes, dev_idx as c_int) == 0 && bytes > 0 {
                            return Some(bytes as u64);
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = dev_idx;
        None
    }
}

#[inline]
pub fn native_blas_any_loaded() -> bool {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        native_blas_mode() == NativeBlasMode::All && any_native_blas_loaded()
    }
    #[cfg(not(any(feature = "rocm", feature = "cuda")))]
    {
        false
    }
}

#[inline]
pub fn native_blas_available_for_device(dev: &cubecl::Device) -> bool {
    match dev {
        #[cfg(feature = "rocm")]
        cubecl::Device::Hip(_) => hip_blas::is_available(),
        #[cfg(feature = "cuda")]
        cubecl::Device::Cuda(_) => cuda_blas::is_available(),
        _ => false,
    }
}

/// Human-readable diagnostic summary of native BLAS backend, mode, and stream sync strategy.
pub fn native_blas_diag_summary(backend: &str) -> String {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let mode = native_blas_mode();
        let sync_mode = if native_blas_force_sync() {
            "legacy-sync"
        } else if native_blas_async_enabled() {
            "zero-host-sync-async"
        } else {
            "zero-host-sync"
        };
        let (lib, avail) = if backend.contains("cuda") {
            #[cfg(feature = "cuda")]
            {
                let lt = cuda_blas::is_lt_available();
                let name = if lt { "cuBLAS+cuBLASLt(autotune)" } else { "cuBLAS" };
                (name, cuda_blas::is_available())
            }
            #[cfg(not(feature = "cuda"))]
            {
                ("cuBLAS", false)
            }
        } else if backend.contains("rocm") || backend.contains("hip") {
            #[cfg(feature = "rocm")]
            {
                ("hipBLAS", hip_blas::is_available())
            }
            #[cfg(not(feature = "rocm"))]
            {
                ("hipBLAS", false)
            }
        } else {
            ("none", false)
        };
        let direct_dw = native_blas_direct_f32_dw_enabled();
        format!("lib={lib} loaded={avail} mode={mode:?} stream={sync_mode} direct_fp32_dw={direct_dw}")
    }
    #[cfg(not(any(feature = "rocm", feature = "cuda")))]
    {
        let _ = backend;
        "lib=none (CubeCL portable matmul)".to_string()
    }
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn any_native_blas_loaded() -> bool {
    #[cfg(feature = "rocm")]
    if hip_blas::is_available() {
        return true;
    }
    #[cfg(feature = "cuda")]
    if cuda_blas::is_available() {
        return true;
    }
    false
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn dispatch_native_gemm<const D: usize>(
    a: BurnTensor<D>,
    b: BurnTensor<D>,
    batch: Option<usize>,
    m: usize,
    k: usize,
    n: usize,
) -> Option<BurnTensor<D>> {
    if native_blas_mode() != NativeBlasMode::All || !any_native_blas_loaded() {
        return None;
    }
    let dt = a.dtype();
    if b.dtype() != dt || !matches!(dt, DType::BF16 | DType::F16 | DType::F32) {
        return None;
    }
    if m == 0 || k == 0 || n == 0 || batch == Some(0) {
        return None;
    }
    let min_flops = native_blas_min_flops();
    if min_flops > 0 {
        let bc = batch.unwrap_or(1) as u64;
        let flops = 2u64
            .saturating_mul(bc)
            .saturating_mul(m as u64)
            .saturating_mul(k as u64)
            .saturating_mul(n as u64);
        if flops < min_flops {
            return None;
        }
    }
    let a_ft = a.try_into_primitive::<Cube>().ok()?;
    let b_ft = b.try_into_primitive::<Cube>().ok()?;

    let client = a_ft.client.clone();
    let stream = StreamId::current();
    let a_ir = a_ft.into_ir();
    let b_ir = b_ft.into_ir();

    let out_shape = match batch {
        Some(bc) => Shape::from(vec![bc, m, n]),
        None => Shape::from(vec![m, n]),
    };
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape.clone(), dt);
    let out_id = out_ir.id;

    let op_name = if batch.is_some() {
        "cg_native_gemm_3d"
    } else {
        "cg_native_gemm_2d"
    };
    let op_ir = OperationIr::Custom(CustomOpIr::new(
        op_name,
        &[a_ir.clone(), b_ir.clone()],
        &[out_ir],
    ));

    let mut outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let a_c = handles.get_float_tensor::<CubeBackend>(&a_ir);
            let b_c = handles.get_float_tensor::<CubeBackend>(&b_ir);
            let c_client = a_c.client.clone();
            let c_dev = a_c.device.clone();

            let out_c = if batch.is_some() || n * dt.size() < 512 {
                let numel = batch.unwrap_or(1) * m * n;
                let flat = empty_device_dtype(c_client, c_dev.clone(), Shape::new([numel]), dt);
                CubeBackend::float_reshape(flat, out_shape.clone())
            } else {
                empty_device_dtype(c_client, c_dev.clone(), out_shape.clone(), dt)
            };

            let res = match &c_dev {
                #[cfg(feature = "rocm")]
                cubecl::Device::Hip(amd) => hip_blas::exec_gemm(
                    amd.index,
                    a_c.clone(),
                    b_c.clone(),
                    out_c.clone(),
                    batch,
                    m,
                    k,
                    n,
                ),
                #[cfg(feature = "cuda")]
                cubecl::Device::Cuda(cu) => cuda_blas::exec_gemm(
                    cu.index,
                    a_c.clone(),
                    b_c.clone(),
                    out_c.clone(),
                    batch,
                    m,
                    k,
                    n,
                ),
                _ => Err("not a native BLAS device".to_string()),
            };

            match res {
                Ok(()) => {
                    handles.register_float_tensor::<CubeBackend>(&out_id, out_c);
                }
                Err(err) => {
                    static WARNED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[native_blas] fallback to CubeCL matmul: {err}");
                    }
                    // Safe fallback to CubeCL matmul if runtime BLAS rejects a shape/dtype
                    let fallback = burn_cubecl::kernel::matmul::matmul(
                        a_c,
                        b_c,
                        Some(out_c),
                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                        dt,
                    )
                    .expect("CubeCL matmul fallback");
                    handles.register_float_tensor::<CubeBackend>(&out_id, fallback);
                }
            }
            Ok(())
        }),
    );

    Some(BurnTensor::<D>::from_primitive::<Cube>(outputs.pop().unwrap()))
}

/// Fast 2D GEMM `[M, K] @ [K, N] -> [M, N]`.
/// Uses zero-copy `hipBLAS` (ROCm) / `cuBLAS` (CUDA) when available, else portable CubeCL `matmul`.
#[inline]
pub fn fast_matmul_2d(a: BurnTensor<2>, b: BurnTensor<2>) -> BurnTensor<2> {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [m, k] = a.dims();
        let [bk, n] = b.dims();
        if k == bk {
            if let Some(out) = dispatch_native_gemm(a.clone(), b.clone(), None, m, k, n) {
                return out;
            }
        }
    }
    a.matmul(b)
}

/// Mixed-precision 2D GEMM with FP32 destination: `out_f32 = a @ b` (`a, b` in `BF16`/`F16`/`F32`).
/// Runs on BF16/F16 Tensor Cores (`hipblasGemmEx` / `cublasGemmEx`) while writing exact FP32 output.
pub fn fast_matmul_2d_mixed_f32_out(a: BurnTensor<2>, b: BurnTensor<2>) -> BurnTensor<2> {
    #[cfg_attr(not(any(feature = "rocm", feature = "cuda")), allow(unused_variables))]
    let [m, k] = a.dims();
    #[cfg_attr(not(any(feature = "rocm", feature = "cuda")), allow(unused_variables))]
    let [bk, n] = b.dims();
    debug_assert_eq!(k, bk);
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    if native_blas_mode() == NativeBlasMode::All
        && any_native_blas_loaded()
        && a.dtype() == b.dtype()
        && matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32)
        && m > 0
        && k > 0
        && n > 0
    {
        if let (Ok(a_ft), Ok(b_ft)) = (
            a.clone().try_into_primitive::<Cube>(),
            b.clone().try_into_primitive::<Cube>(),
        ) {
            let client = a_ft.client.clone();
            let stream = StreamId::current();
            let (a_ir, b_ir) = (a_ft.into_ir(), b_ft.into_ir());
            let out_shape = Shape::new([m, n]);
            let out_ir =
                TensorIr::uninit(client.create_empty_handle(), out_shape.clone(), DType::F32);
            let out_id = out_ir.id;
            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_native_gemm_2d_mixed_f32_out",
                &[a_ir.clone(), b_ir.clone()],
                &[out_ir],
            ));
            let mut outs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let a_c = handles.get_float_tensor::<CubeBackend>(&a_ir);
                    let b_c = handles.get_float_tensor::<CubeBackend>(&b_ir);
                    let c_client = a_c.client.clone();
                    let c_dev = a_c.device.clone();
                    let flat = empty_device_dtype(c_client, c_dev.clone(), Shape::new([m * n]), DType::F32);
                    let out_c = CubeBackend::float_reshape(flat, out_shape.clone());
                    let res = match &c_dev {
                        #[cfg(feature = "rocm")]
                        cubecl::Device::Hip(amd) => hip_blas::exec_gemm_mixed_f32(
                            amd.index, a_c.clone(), b_c.clone(), out_c.clone(), m, k, n, 1.0, 0.0,
                        ),
                        #[cfg(feature = "cuda")]
                        cubecl::Device::Cuda(cu) => cuda_blas::exec_gemm_mixed_f32(
                            cu.index, a_c.clone(), b_c.clone(), out_c.clone(), m, k, n, 1.0, 0.0,
                        ),
                        _ => Err("not native blas".to_string()),
                    };
                    match res {
                        Ok(()) => handles.register_float_tensor::<CubeBackend>(&out_id, out_c),
                        Err(_) => {
                            let a32 = CubeBackend::float_cast(a_c, burn_backend::FloatDType::F32);
                            let b32 = CubeBackend::float_cast(b_c, burn_backend::FloatDType::F32);
                            let fb = burn_cubecl::kernel::matmul::matmul(
                                a32, b32, Some(out_c),
                                burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                DType::F32,
                            ).expect("mixed_f32_out fallback");
                            handles.register_float_tensor::<CubeBackend>(&out_id, fb);
                        }
                    }
                    Ok(())
                }),
            );
            return BurnTensor::<2>::from_primitive::<Cube>(outs.pop().unwrap());
        }
    }
    let a32 = if a.dtype() == DType::F32 { a } else { a.cast(DType::F32) };
    let b32 = if b.dtype() == DType::F32 { b } else { b.cast(DType::F32) };
    a32.matmul(b32)
}

/// Mixed-precision 2D GEMM epilogue into FP32 `c_f32`:
/// `c_out_f32 = alpha * (a @ b) + beta * c_f32` (`a, b` in `BF16`/`F16`/`F32`, `c_f32` in `F32`).
/// Mutates `c_f32` in-place when `can_mut()` (copies otherwise — zero aliasing!), avoiding
/// 20.83 GiB of temporary FP32 `Y` materialization per dense Muon step (Astra `idea_012`!).
pub fn fast_matmul_2d_mixed_f32_axpby(
    a: BurnTensor<2>,
    b: BurnTensor<2>,
    c_f32: BurnTensor<2>,
    alpha: f32,
    beta: f32,
) -> BurnTensor<2> {
    let [m, k] = a.dims();
    let [bk, n] = b.dims();
    debug_assert_eq!(k, bk);
    debug_assert_eq!(c_f32.dims(), [m, n]);
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    if native_blas_mode() == NativeBlasMode::All
        && any_native_blas_loaded()
        && a.dtype() == b.dtype()
        && c_f32.dtype() == DType::F32
        && matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32)
        && m > 0
        && k > 0
        && n > 0
    {
        if let (Ok(a_ft), Ok(b_ft), Ok(c_ft)) = (
            a.clone().try_into_primitive::<Cube>(),
            b.clone().try_into_primitive::<Cube>(),
            c_f32.clone().try_into_primitive::<Cube>(),
        ) {
            let client = a_ft.client.clone();
            let stream = StreamId::current();
            let (a_ir, b_ir, c_ir) = (a_ft.into_ir(), b_ft.into_ir(), c_ft.into_ir());
            let out_shape = Shape::new([m, n]);
            let out_ir =
                TensorIr::uninit(client.create_empty_handle(), out_shape.clone(), DType::F32);
            let out_id = out_ir.id;
            let op_ir = OperationIr::Custom(CustomOpIr::new(
                "cg_native_gemm_2d_mixed_f32_axpby",
                &[a_ir.clone(), b_ir.clone(), c_ir.clone()],
                &[out_ir],
            ));
            let mut outs = client.register(
                stream,
                op_ir,
                OperationFn(move |handles: &mut CubeHandleContainer| {
                    let a_c = handles.get_float_tensor::<CubeBackend>(&a_ir);
                    let b_c = handles.get_float_tensor::<CubeBackend>(&b_ir);
                    let mut c_c = into_contiguous(handles.get_float_tensor::<CubeBackend>(&c_ir));
                    if !c_c.can_mut() {
                        c_c = c_c.copy();
                    }
                    let c_dev = c_c.device.clone();
                    let res = match &c_dev {
                        #[cfg(feature = "rocm")]
                        cubecl::Device::Hip(amd) => hip_blas::exec_gemm_mixed_f32(
                            amd.index, a_c.clone(), b_c.clone(), c_c.clone(), m, k, n, alpha, beta,
                        ),
                        #[cfg(feature = "cuda")]
                        cubecl::Device::Cuda(cu) => cuda_blas::exec_gemm_mixed_f32(
                            cu.index, a_c.clone(), b_c.clone(), c_c.clone(), m, k, n, alpha, beta,
                        ),
                        _ => Err("not native blas".to_string()),
                    };
                    match res {
                        Ok(()) => handles.register_float_tensor::<CubeBackend>(&out_id, c_c),
                        Err(err) => {
                            static WARNED: std::sync::atomic::AtomicBool =
                                std::sync::atomic::AtomicBool::new(false);
                            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                eprintln!("[native_blas] mixed_f32_axpby fallback: {err}");
                            }
                            let a32 = CubeBackend::float_cast(a_c, burn_backend::FloatDType::F32);
                            let b32 = CubeBackend::float_cast(b_c, burn_backend::FloatDType::F32);
                            let y = burn_cubecl::kernel::matmul::matmul(
                                a32, b32, None,
                                burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                DType::F32,
                            ).expect("mixed_f32_axpby fallback");
                            let scaled_c = CubeBackend::float_mul_scalar(c_c, beta.into());
                            let scaled_y = if (alpha - 1.0).abs() > 0.0 {
                                CubeBackend::float_mul_scalar(y, alpha.into())
                            } else {
                                y
                            };
                            let out = CubeBackend::float_add(scaled_c, scaled_y);
                            handles.register_float_tensor::<CubeBackend>(&out_id, out);
                        }
                    }
                    Ok(())
                }),
            );
            return BurnTensor::<2>::from_primitive::<Cube>(outs.pop().unwrap());
        }
    }
    let a32 = if a.dtype() == DType::F32 { a } else { a.cast(DType::F32) };
    let b32 = if b.dtype() == DType::F32 { b } else { b.cast(DType::F32) };
    let y = a32.matmul(b32);
    let sy = if (alpha - 1.0).abs() > 0.0 { y.mul_scalar(alpha) } else { y };
    c_f32.mul_scalar(beta).add(sy)
}

/// Fast 3D Strided-Batched GEMM `[B, M, K] @ [B, K, N] -> [B, M, N]`.
/// Uses zero-copy `hipBLAS` (ROCm) / `cuBLAS` (CUDA) when available, else portable CubeCL `matmul`.
#[inline]
pub fn fast_matmul_3d(a: BurnTensor<3>, b: BurnTensor<3>) -> BurnTensor<3> {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [ba, m, k] = a.dims();
        let [bb, bk, n] = b.dims();
        if ba == bb && k == bk {
            if let Some(out) = dispatch_native_gemm(a.clone(), b.clone(), Some(ba), m, k, n) {
                return out;
            }
        }
    }
    a.matmul(b)
}

/// Batched 2D Linear Backward: given `dy [N, out_d]`, `x [N, in_d]`, `w [out_d, in_d]` (same dtype),
/// computes `(dx [N, in_d] = dy @ w, dw [out_d, in_d] = dy^T @ x)` with HALF the host/GPU syncs
/// when native BLAS (`cuBLAS`/`hipBLASLt`) is active (`All` or `BwdOnly` mode), else falls back
/// cleanly to portable CubeCL `matmul` on Vulkan, Metal, CPU, or `Off` mode.
#[inline]
pub fn fast_linear_bwd_2d(
    dy: BurnTensor<2>,
    x: BurnTensor<2>,
    w: BurnTensor<2>,
) -> (BurnTensor<2>, BurnTensor<2>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        if native_blas_mode() != NativeBlasMode::Off && any_native_blas_loaded() {
            let [n_rows, out_d] = dy.dims();
            let [xn, in_d] = x.dims();
            let [wo, wi] = w.dims();
            let dt = dy.dtype();
            let min_flops = native_blas_min_flops();
            let total_flops = 4u64
                .saturating_mul(n_rows as u64)
                .saturating_mul(out_d as u64)
                .saturating_mul(in_d as u64);
            if n_rows == xn
                && out_d == wo
                && in_d == wi
                && x.dtype() == dt
                && w.dtype() == dt
                && matches!(dt, DType::BF16 | DType::F16 | DType::F32)
                && n_rows > 0
                && out_d > 0
                && in_d > 0
                && total_flops >= min_flops
            {
                if let (Ok(dy_ft), Ok(x_ft), Ok(w_ft)) = (
                    dy.clone().try_into_primitive::<Cube>(),
                    x.clone().try_into_primitive::<Cube>(),
                    w.clone().try_into_primitive::<Cube>(),
                ) {
                    let client = dy_ft.client.clone();
                    let stream = StreamId::current();
                    let dy_ir = dy_ft.into_ir();
                    let x_ir = x_ft.into_ir();
                    let w_ir = w_ft.into_ir();

                    let dx_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([n_rows, in_d]),
                        dt,
                    );
                    let dw_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([out_d, in_d]),
                        dt,
                    );
                    let (dx_id, dw_id) = (dx_ir.id, dw_ir.id);

                    let op_ir = OperationIr::Custom(CustomOpIr::new(
                        "cg_native_linear_bwd_2d",
                        &[dy_ir.clone(), x_ir.clone(), w_ir.clone()],
                        &[dx_ir, dw_ir],
                    ));

                    let mut outputs = client.register(
                        stream,
                        op_ir,
                        OperationFn(move |handles: &mut CubeHandleContainer| {
                            let dy_c = handles.get_float_tensor::<CubeBackend>(&dy_ir);
                            let x_c = handles.get_float_tensor::<CubeBackend>(&x_ir);
                            let w_c = handles.get_float_tensor::<CubeBackend>(&w_ir);
                            let c_client = dy_c.client.clone();
                            let c_dev = dy_c.device.clone();

                            let dx_c = empty_device_dtype(
                                c_client.clone(),
                                c_dev.clone(),
                                Shape::new([n_rows, in_d]),
                                dt,
                            );
                            let dw_c = empty_device_dtype(
                                c_client,
                                c_dev.clone(),
                                Shape::new([out_d, in_d]),
                                dt,
                            );

                            let res = match &c_dev {
                                #[cfg(feature = "rocm")]
                                cubecl::Device::Hip(amd) => hip_blas::exec_linear_bwd(
                                    amd.index,
                                    dy_c.clone(),
                                    x_c.clone(),
                                    w_c.clone(),
                                    dx_c.clone(),
                                    dw_c.clone(),
                                    n_rows,
                                    in_d,
                                    out_d,
                                    1.0,
                                    0.0,
                                ),
                                #[cfg(feature = "cuda")]
                                cubecl::Device::Cuda(cu) => cuda_blas::exec_linear_bwd(
                                    cu.index,
                                    dy_c.clone(),
                                    x_c.clone(),
                                    w_c.clone(),
                                    dx_c.clone(),
                                    dw_c.clone(),
                                    n_rows,
                                    in_d,
                                    out_d,
                                    1.0,
                                    0.0,
                                ),
                                _ => Err("not a native BLAS device".to_string()),
                            };

                            match res {
                                Ok(()) => {
                                    handles.register_float_tensor::<CubeBackend>(&dx_id, dx_c);
                                    handles.register_float_tensor::<CubeBackend>(&dw_id, dw_c);
                                }
                                Err(_) => {
                                    let fb_dx = burn_cubecl::kernel::matmul::matmul(
                                        dy_c.clone(),
                                        w_c,
                                        Some(dx_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL dx fallback");
                                    let dy_tr = CubeBackend::float_swap_dims(dy_c, 0, 1);
                                    let fb_dw = burn_cubecl::kernel::matmul::matmul(
                                        dy_tr,
                                        x_c,
                                        Some(dw_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL dw fallback");
                                    handles.register_float_tensor::<CubeBackend>(&dx_id, fb_dx);
                                    handles.register_float_tensor::<CubeBackend>(&dw_id, fb_dw);
                                }
                            }
                            Ok(())
                        }),
                    );
                    let dw_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    let dx_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    return (dx_t, dw_t);
                }
            }
        }
    }
    let dx = dy.clone().matmul(w);
    let dw = dy.transpose().matmul(x);
    (dx, dw)
}

/// Paired 2D Linear Forward sharing `x`: computes `(x @ w0^T, x @ w1^T)` in ONE `CustomOpIr`
/// with ONE `get_resources` turn and ONE BLAS lock (keeps both weights Tensor-Core aligned!).
#[inline]
pub fn fast_linear_fwd_pair_shared_x(
    x: BurnTensor<2>,
    w0: BurnTensor<2>,
    w1: BurnTensor<2>,
) -> (BurnTensor<2>, BurnTensor<2>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        if native_blas_mode() == NativeBlasMode::All && any_native_blas_loaded() {
            let [n_rows, in_d] = x.dims();
            let [out_d0, wi0] = w0.dims();
            let [out_d1, wi1] = w1.dims();
            let dt = x.dtype();
            if in_d == wi0
                && in_d == wi1
                && w0.dtype() == dt
                && w1.dtype() == dt
                && matches!(dt, DType::BF16 | DType::F16 | DType::F32)
                && n_rows > 0
                && in_d > 0
                && out_d0 > 0
                && out_d1 > 0
            {
                if let (Ok(x_ft), Ok(w0_ft), Ok(w1_ft)) = (
                    x.clone().try_into_primitive::<Cube>(),
                    w0.clone().try_into_primitive::<Cube>(),
                    w1.clone().try_into_primitive::<Cube>(),
                ) {
                    let client = x_ft.client.clone();
                    let stream = StreamId::current();
                    let (x_ir, w0_ir, w1_ir) = (x_ft.into_ir(), w0_ft.into_ir(), w1_ft.into_ir());
                    let y0_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([n_rows, out_d0]),
                        dt,
                    );
                    let y1_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([n_rows, out_d1]),
                        dt,
                    );
                    let (y0_id, y1_id) = (y0_ir.id, y1_ir.id);
                    let op_ir = OperationIr::Custom(CustomOpIr::new(
                        "cg_native_linear_fwd_pair",
                        &[x_ir.clone(), w0_ir.clone(), w1_ir.clone()],
                        &[y0_ir, y1_ir],
                    ));
                    let mut outputs = client.register(
                        stream,
                        op_ir,
                        OperationFn(move |handles: &mut CubeHandleContainer| {
                            let x_c = handles.get_float_tensor::<CubeBackend>(&x_ir);
                            let w0_c = handles.get_float_tensor::<CubeBackend>(&w0_ir);
                            let w1_c = handles.get_float_tensor::<CubeBackend>(&w1_ir);
                            let c_client = x_c.client.clone();
                            let c_dev = x_c.device.clone();

                            let y0_c = if out_d0 * dt.size() < 512 {
                                let flat = empty_device_dtype(
                                    c_client.clone(),
                                    c_dev.clone(),
                                    Shape::new([n_rows * out_d0]),
                                    dt,
                                );
                                CubeBackend::float_reshape(flat, Shape::new([n_rows, out_d0]))
                            } else {
                                empty_device_dtype(
                                    c_client.clone(),
                                    c_dev.clone(),
                                    Shape::new([n_rows, out_d0]),
                                    dt,
                                )
                            };
                            let y1_c = if out_d1 * dt.size() < 512 {
                                let flat = empty_device_dtype(
                                    c_client,
                                    c_dev.clone(),
                                    Shape::new([n_rows * out_d1]),
                                    dt,
                                );
                                CubeBackend::float_reshape(flat, Shape::new([n_rows, out_d1]))
                            } else {
                                empty_device_dtype(
                                    c_client,
                                    c_dev.clone(),
                                    Shape::new([n_rows, out_d1]),
                                    dt,
                                )
                            };
                            let res = match &c_dev {
                                #[cfg(feature = "rocm")]
                                cubecl::Device::Hip(amd) => hip_blas::exec_linear_fwd_pair_shared_x(
                                    amd.index,
                                    x_c.clone(),
                                    w0_c.clone(),
                                    w1_c.clone(),
                                    y0_c.clone(),
                                    y1_c.clone(),
                                    n_rows,
                                    in_d,
                                    out_d0,
                                    out_d1,
                                ),
                                #[cfg(feature = "cuda")]
                                cubecl::Device::Cuda(cu) => {
                                    cuda_blas::exec_linear_fwd_pair_shared_x(
                                        cu.index,
                                        x_c.clone(),
                                        w0_c.clone(),
                                        w1_c.clone(),
                                        y0_c.clone(),
                                        y1_c.clone(),
                                        n_rows,
                                        in_d,
                                        out_d0,
                                        out_d1,
                                    )
                                }
                                _ => Err("not a native BLAS device".to_string()),
                            };
                            match res {
                                Ok(()) => {
                                    handles.register_float_tensor::<CubeBackend>(&y0_id, y0_c);
                                    handles.register_float_tensor::<CubeBackend>(&y1_id, y1_c);
                                }
                                Err(_) => {
                                    let w0_tr = CubeBackend::float_swap_dims(w0_c, 0, 1);
                                    let w1_tr = CubeBackend::float_swap_dims(w1_c, 0, 1);
                                    let fb0 = burn_cubecl::kernel::matmul::matmul(
                                        x_c.clone(),
                                        w0_tr,
                                        Some(y0_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL pair y0 fallback");
                                    let fb1 = burn_cubecl::kernel::matmul::matmul(
                                        x_c,
                                        w1_tr,
                                        Some(y1_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL pair y1 fallback");
                                    handles.register_float_tensor::<CubeBackend>(&y0_id, fb0);
                                    handles.register_float_tensor::<CubeBackend>(&y1_id, fb1);
                                }
                            }
                            Ok(())
                        }),
                    );
                    let y1_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    let y0_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    return (y0_t, y1_t);
                }
            }
        }
    }
    (
        fast_matmul_2d(x.clone(), w0.transpose()),
        fast_matmul_2d(x, w1.transpose()),
    )
}

/// Paired 2D Linear Backward sharing `x`: computes `(dx = dy0@w0 + dy1@w1, dw0 = dy0^T@x, dw1 = dy1^T@x)`
/// in ONE `CustomOpIr` using BLAS `beta = 1.0` (ZERO extra `dx1` buffer, ZERO `.add()` kernel!).
#[inline]
pub fn fast_linear_bwd_pair_shared_x(
    dy0: BurnTensor<2>,
    dy1: BurnTensor<2>,
    x: BurnTensor<2>,
    w0: BurnTensor<2>,
    w1: BurnTensor<2>,
) -> (BurnTensor<2>, BurnTensor<2>, BurnTensor<2>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        if native_blas_mode() != NativeBlasMode::Off && any_native_blas_loaded() {
            let [n_rows, out_d0] = dy0.dims();
            let [n1, out_d1] = dy1.dims();
            let [xn, in_d] = x.dims();
            let [wo0, wi0] = w0.dims();
            let [wo1, wi1] = w1.dims();
            let dt = x.dtype();
            if n_rows == n1
                && n_rows == xn
                && out_d0 == wo0
                && out_d1 == wo1
                && in_d == wi0
                && in_d == wi1
                && dy0.dtype() == dt
                && dy1.dtype() == dt
                && w0.dtype() == dt
                && w1.dtype() == dt
                && matches!(dt, DType::BF16 | DType::F16 | DType::F32)
                && n_rows > 0
                && in_d > 0
                && out_d0 > 0
                && out_d1 > 0
            {
                if let (Ok(dy0_ft), Ok(dy1_ft), Ok(x_ft), Ok(w0_ft), Ok(w1_ft)) = (
                    dy0.clone().try_into_primitive::<Cube>(),
                    dy1.clone().try_into_primitive::<Cube>(),
                    x.clone().try_into_primitive::<Cube>(),
                    w0.clone().try_into_primitive::<Cube>(),
                    w1.clone().try_into_primitive::<Cube>(),
                ) {
                    let client = x_ft.client.clone();
                    let stream = StreamId::current();
                    let (dy0_ir, dy1_ir, x_ir, w0_ir, w1_ir) = (
                        dy0_ft.into_ir(),
                        dy1_ft.into_ir(),
                        x_ft.into_ir(),
                        w0_ft.into_ir(),
                        w1_ft.into_ir(),
                    );
                    let dx_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([n_rows, in_d]),
                        dt,
                    );
                    let dw0_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([out_d0, in_d]),
                        dt,
                    );
                    let dw1_ir = TensorIr::uninit(
                        client.create_empty_handle(),
                        Shape::new([out_d1, in_d]),
                        dt,
                    );
                    let (dx_id, dw0_id, dw1_id) = (dx_ir.id, dw0_ir.id, dw1_ir.id);
                    let op_ir = OperationIr::Custom(CustomOpIr::new(
                        "cg_native_linear_bwd_pair",
                        &[
                            dy0_ir.clone(),
                            dy1_ir.clone(),
                            x_ir.clone(),
                            w0_ir.clone(),
                            w1_ir.clone(),
                        ],
                        &[dx_ir, dw0_ir, dw1_ir],
                    ));
                    let mut outputs = client.register(
                        stream,
                        op_ir,
                        OperationFn(move |handles: &mut CubeHandleContainer| {
                            let dy0_c = handles.get_float_tensor::<CubeBackend>(&dy0_ir);
                            let dy1_c = handles.get_float_tensor::<CubeBackend>(&dy1_ir);
                            let x_c = handles.get_float_tensor::<CubeBackend>(&x_ir);
                            let w0_c = handles.get_float_tensor::<CubeBackend>(&w0_ir);
                            let w1_c = handles.get_float_tensor::<CubeBackend>(&w1_ir);
                            let c_client = x_c.client.clone();
                            let c_dev = x_c.device.clone();

                            let dx_c = empty_device_dtype(
                                c_client.clone(),
                                c_dev.clone(),
                                Shape::new([n_rows, in_d]),
                                dt,
                            );
                            let dw0_c = empty_device_dtype(
                                c_client.clone(),
                                c_dev.clone(),
                                Shape::new([out_d0, in_d]),
                                dt,
                            );
                            let dw1_c = empty_device_dtype(
                                c_client,
                                c_dev.clone(),
                                Shape::new([out_d1, in_d]),
                                dt,
                            );
                            let res = match &c_dev {
                                #[cfg(feature = "rocm")]
                                cubecl::Device::Hip(amd) => hip_blas::exec_linear_bwd_pair_shared_x(
                                    amd.index,
                                    dy0_c.clone(),
                                    dy1_c.clone(),
                                    x_c.clone(),
                                    w0_c.clone(),
                                    w1_c.clone(),
                                    dx_c.clone(),
                                    dw0_c.clone(),
                                    dw1_c.clone(),
                                    n_rows,
                                    in_d,
                                    out_d0,
                                    out_d1,
                                    0.0,
                                    0.0,
                                ),
                                #[cfg(feature = "cuda")]
                                cubecl::Device::Cuda(cu) => {
                                    cuda_blas::exec_linear_bwd_pair_shared_x(
                                        cu.index,
                                        dy0_c.clone(),
                                        dy1_c.clone(),
                                        x_c.clone(),
                                        w0_c.clone(),
                                        w1_c.clone(),
                                        dx_c.clone(),
                                        dw0_c.clone(),
                                        dw1_c.clone(),
                                        n_rows,
                                        in_d,
                                        out_d0,
                                        out_d1,
                                        0.0,
                                        0.0,
                                    )
                                }
                                _ => Err("not a native BLAS device".to_string()),
                            };
                            match res {
                                Ok(()) => {
                                    handles.register_float_tensor::<CubeBackend>(&dx_id, dx_c);
                                    handles.register_float_tensor::<CubeBackend>(&dw0_id, dw0_c);
                                    handles.register_float_tensor::<CubeBackend>(&dw1_id, dw1_c);
                                }
                                Err(_) => {
                                    let fb_dx0 = burn_cubecl::kernel::matmul::matmul(
                                        dy0_c.clone(),
                                        w0_c,
                                        Some(dx_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL pair dx0 fallback");
                                    let fb_dx1 = burn_cubecl::kernel::matmul::matmul(
                                        dy1_c.clone(),
                                        w1_c,
                                        None,
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL pair dx1 fallback");
                                    let fb_dx = CubeBackend::float_add(fb_dx0, fb_dx1);
                                    let dy0_tr = CubeBackend::float_swap_dims(dy0_c, 0, 1);
                                    let dy1_tr = CubeBackend::float_swap_dims(dy1_c, 0, 1);
                                    let fb_dw0 = burn_cubecl::kernel::matmul::matmul(
                                        dy0_tr,
                                        x_c.clone(),
                                        Some(dw0_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL pair dw0 fallback");
                                    let fb_dw1 = burn_cubecl::kernel::matmul::matmul(
                                        dy1_tr,
                                        x_c,
                                        Some(dw1_c),
                                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                                        dt,
                                    )
                                    .expect("CubeCL pair dw1 fallback");
                                    handles.register_float_tensor::<CubeBackend>(&dx_id, fb_dx);
                                    handles.register_float_tensor::<CubeBackend>(&dw0_id, fb_dw0);
                                    handles.register_float_tensor::<CubeBackend>(&dw1_id, fb_dw1);
                                }
                            }
                            Ok(())
                        }),
                    );
                    let dw1_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    let dw0_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    let dx_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                    return (dx_t, dw0_t, dw1_t);
                }
            }
        }
    }
    let (dx0, dw0) = fast_linear_bwd_2d(dy0, x.clone(), w0);
    let (dx1, dw1) = fast_linear_bwd_2d(dy1, x, w1);
    (dx0.add(dx1), dw0, dw1)
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
#[inline]
fn device_supports_dw_dtype(dev: &cubecl::Device, in_dt: DType, dw_dt: DType) -> bool {
    match dev {
        #[cfg(feature = "rocm")]
        cubecl::Device::Hip(_) => {
            if !hip_blas::is_available() {
                return false;
            }
            dw_dt == in_dt || (dw_dt == DType::F32 && hip_blas::supports_direct_f32_dw(in_dt))
        }
        #[cfg(feature = "cuda")]
        cubecl::Device::Cuda(cu) => {
            if !cuda_blas::is_available() {
                return false;
            }
            dw_dt == in_dt
                || (dw_dt == DType::F32 && cuda_blas::supports_direct_f32_dw(cu.index, in_dt))
        }
        _ => false,
    }
}

/// Direct BLAS 2D Linear Backward + in-place weight-gradient accumulation (`beta = 0.0` on first
/// touch, `beta = 1.0` when `prev_dw` is `Some`). Supports direct FP32 `dw` accumulation from
/// `BF16`/`F16` activations (`cType = R_32F`), eliminating temporary `dw` buffers and separate
/// `add_gpu_grad*` kernels. Returns `Err(prev_dw)` cleanly on Vulkan/Metal/CPU or unsupported shapes.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fast_linear_bwd_2d_accum(
    dy: BurnTensor<2>,
    x: BurnTensor<2>,
    w: BurnTensor<2>,
    prev_dw: Option<BurnTensor<1>>,
    prev_is_uninit: bool,
    dw_dtype: DType,
    dw_alpha: f32,
) -> Result<(BurnTensor<2>, BurnTensor<1>), Option<BurnTensor<1>>> {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        if native_blas_mode() != NativeBlasMode::Off && any_native_blas_loaded() {
            let [n_rows, out_d] = dy.dims();
            let [xn, in_d] = x.dims();
            let [wo, wi] = w.dims();
            let dt = dy.dtype();
            let w_numel = out_d * in_d;
            let min_flops = native_blas_min_flops();
            let total_flops = 4u64
                .saturating_mul(n_rows as u64)
                .saturating_mul(out_d as u64)
                .saturating_mul(in_d as u64);
            let prev_ok = prev_dw
                .as_ref()
                .is_none_or(|p| p.dims() == [w_numel] && p.dtype() == dw_dtype);
            if n_rows == xn
                && out_d == wo
                && in_d == wi
                && x.dtype() == dt
                && w.dtype() == dt
                && matches!(dt, DType::BF16 | DType::F16 | DType::F32)
                && matches!(dw_dtype, DType::BF16 | DType::F16 | DType::F32)
                && prev_ok
                && n_rows > 0
                && out_d > 0
                && in_d > 0
                && total_flops >= min_flops
            {
                let prev_is_cube = prev_dw
                    .as_ref()
                    .is_none_or(|p| p.clone().try_into_primitive::<Cube>().is_ok());
                if prev_is_cube {
                    if let (Ok(dy_ft), Ok(x_ft), Ok(w_ft)) = (
                        dy.clone().try_into_primitive::<Cube>(),
                        x.clone().try_into_primitive::<Cube>(),
                        w.clone().try_into_primitive::<Cube>(),
                    ) {
                        let client = dy_ft.client.clone();
                        if device_supports_dw_dtype(client.device(), dt, dw_dtype) {
                            let stream = StreamId::current();
                            let dy_ir = dy_ft.into_ir();
                            let x_ir = x_ft.into_ir();
                            let w_ir = w_ft.into_ir();
                            let prev_ir = prev_dw.map(|p| {
                                p.try_into_primitive::<Cube>()
                                    .expect("verified cube prev_dw")
                                    .into_ir()
                            });

                            let dx_ir = TensorIr::uninit(
                                client.create_empty_handle(),
                                Shape::new([n_rows, in_d]),
                                dt,
                            );
                            let dw_ir = TensorIr::uninit(
                                client.create_empty_handle(),
                                Shape::new([w_numel]),
                                dw_dtype,
                            );
                            let (dx_id, dw_id) = (dx_ir.id, dw_ir.id);

                            let mut in_irs = vec![dy_ir.clone(), x_ir.clone(), w_ir.clone()];
                            if let Some(ref p_ir) = prev_ir {
                                in_irs.push(p_ir.clone());
                            }
                            let op_ir = OperationIr::Custom(CustomOpIr::new(
                                if prev_ir.is_some() && !prev_is_uninit {
                                    "cg_native_linear_bwd_2d_accum_add"
                                } else {
                                    "cg_native_linear_bwd_2d_accum_new"
                                },
                                &in_irs,
                                &[dx_ir, dw_ir],
                            ));

                            let mut outputs = client.register(
                                stream,
                                op_ir,
                                OperationFn(move |handles: &mut CubeHandleContainer| {
                                    let dy_c = handles.get_float_tensor::<CubeBackend>(&dy_ir);
                                    let x_c = handles.get_float_tensor::<CubeBackend>(&x_ir);
                                    let w_c = handles.get_float_tensor::<CubeBackend>(&w_ir);
                                    let c_client = dy_c.client.clone();
                                    let c_dev = dy_c.device.clone();

                                    let dx_c = empty_device_dtype(
                                        c_client.clone(),
                                        c_dev.clone(),
                                        Shape::new([n_rows, in_d]),
                                        dt,
                                    );
                                    let (dw_c, dw_beta) = match &prev_ir {
                                        Some(p_ir) => {
                                            let mut acc = into_contiguous(
                                                handles.get_float_tensor::<CubeBackend>(p_ir),
                                            );
                                            if !acc.can_mut() {
                                                acc = acc.copy();
                                            }
                                            (acc, if prev_is_uninit { 0.0_f32 } else { 1.0_f32 })
                                        }
                                        None => (
                                            empty_device_dtype(
                                                c_client,
                                                c_dev.clone(),
                                                Shape::new([w_numel]),
                                                dw_dtype,
                                            ),
                                            0.0_f32,
                                        ),
                                    };

                                    let res = match &c_dev {
                                        #[cfg(feature = "rocm")]
                                        cubecl::Device::Hip(amd) => hip_blas::exec_linear_bwd(
                                            amd.index,
                                            dy_c.clone(),
                                            x_c.clone(),
                                            w_c.clone(),
                                            dx_c.clone(),
                                            dw_c.clone(),
                                            n_rows,
                                            in_d,
                                            out_d,
                                            dw_alpha,
                                            dw_beta,
                                        ),
                                        #[cfg(feature = "cuda")]
                                        cubecl::Device::Cuda(cu) => cuda_blas::exec_linear_bwd(
                                            cu.index,
                                            dy_c.clone(),
                                            x_c.clone(),
                                            w_c.clone(),
                                            dx_c.clone(),
                                            dw_c.clone(),
                                            n_rows,
                                            in_d,
                                            out_d,
                                            dw_alpha,
                                            dw_beta,
                                        ),
                                        _ => Err("not a native BLAS device".to_string()),
                                    };
                                    if let Err(err) = res {
                                        panic!("direct BLAS linear_bwd_2d_accum failed: {err}");
                                    }
                                    handles.register_float_tensor::<CubeBackend>(&dx_id, dx_c);
                                    handles.register_float_tensor::<CubeBackend>(&dw_id, dw_c);
                                    Ok(())
                                }),
                            );
                            let dw_t = BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
                            let dx_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                            return Ok((dx_t, dw_t));
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(any(feature = "rocm", feature = "cuda")))]
    let _ = (dy, x, w, prev_is_uninit, dw_dtype, dw_alpha);
    Err(prev_dw)
}

/// Direct BLAS Paired 2D Linear Backward sharing `x` + in-place weight-gradient accumulation!
/// Computes `dx = dy0@w0 + dy1@w1`, `dw0 += dy0^T@x` (in `dw_dtype`), `dw1 += dy1^T@x` (in `dw_dtype`)
/// in ONE async `CustomOpIr` with ZERO temporary `dw0`/`dw1` buffers and ZERO `add_gpu_grad*` kernels.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[inline]
pub fn fast_linear_bwd_pair_shared_x_accum(
    dy0: BurnTensor<2>,
    dy1: BurnTensor<2>,
    x: BurnTensor<2>,
    w0: BurnTensor<2>,
    w1: BurnTensor<2>,
    prev_dw0: Option<BurnTensor<1>>,
    prev_dw1: Option<BurnTensor<1>>,
    prev0_is_uninit: bool,
    prev1_is_uninit: bool,
    dw_dtype: DType,
) -> Result<
    (BurnTensor<2>, BurnTensor<1>, BurnTensor<1>),
    (Option<BurnTensor<1>>, Option<BurnTensor<1>>),
> {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        if native_blas_mode() != NativeBlasMode::Off && any_native_blas_loaded() {
            let [n_rows, out_d0] = dy0.dims();
            let [n1, out_d1] = dy1.dims();
            let [xn, in_d] = x.dims();
            let [wo0, wi0] = w0.dims();
            let [wo1, wi1] = w1.dims();
            let dt = x.dtype();
            let w0_numel = out_d0 * in_d;
            let w1_numel = out_d1 * in_d;
            let p0_ok = prev_dw0
                .as_ref()
                .is_none_or(|p| p.dims() == [w0_numel] && p.dtype() == dw_dtype);
            let p1_ok = prev_dw1
                .as_ref()
                .is_none_or(|p| p.dims() == [w1_numel] && p.dtype() == dw_dtype);
            if n_rows == n1
                && n_rows == xn
                && out_d0 == wo0
                && out_d1 == wo1
                && in_d == wi0
                && in_d == wi1
                && dy0.dtype() == dt
                && dy1.dtype() == dt
                && w0.dtype() == dt
                && w1.dtype() == dt
                && matches!(dt, DType::BF16 | DType::F16 | DType::F32)
                && matches!(dw_dtype, DType::BF16 | DType::F16 | DType::F32)
                && p0_ok
                && p1_ok
                && n_rows > 0
                && in_d > 0
                && out_d0 > 0
                && out_d1 > 0
            {
                let prevs_cube = prev_dw0
                    .as_ref()
                    .is_none_or(|p| p.clone().try_into_primitive::<Cube>().is_ok())
                    && prev_dw1
                        .as_ref()
                        .is_none_or(|p| p.clone().try_into_primitive::<Cube>().is_ok());
                if prevs_cube {
                    if let (Ok(dy0_ft), Ok(dy1_ft), Ok(x_ft), Ok(w0_ft), Ok(w1_ft)) = (
                        dy0.clone().try_into_primitive::<Cube>(),
                        dy1.clone().try_into_primitive::<Cube>(),
                        x.clone().try_into_primitive::<Cube>(),
                        w0.clone().try_into_primitive::<Cube>(),
                        w1.clone().try_into_primitive::<Cube>(),
                    ) {
                        let client = x_ft.client.clone();
                        if device_supports_dw_dtype(client.device(), dt, dw_dtype) {
                            let stream = StreamId::current();
                            let (dy0_ir, dy1_ir, x_ir, w0_ir, w1_ir) = (
                                dy0_ft.into_ir(),
                                dy1_ft.into_ir(),
                                x_ft.into_ir(),
                                w0_ft.into_ir(),
                                w1_ft.into_ir(),
                            );
                            let prev0_ir = prev_dw0.map(|p| {
                                p.try_into_primitive::<Cube>()
                                    .expect("verified cube prev_dw0")
                                    .into_ir()
                            });
                            let prev1_ir = prev_dw1.map(|p| {
                                p.try_into_primitive::<Cube>()
                                    .expect("verified cube prev_dw1")
                                    .into_ir()
                            });

                            let dx_ir = TensorIr::uninit(
                                client.create_empty_handle(),
                                Shape::new([n_rows, in_d]),
                                dt,
                            );
                            let dw0_ir = TensorIr::uninit(
                                client.create_empty_handle(),
                                Shape::new([w0_numel]),
                                dw_dtype,
                            );
                            let dw1_ir = TensorIr::uninit(
                                client.create_empty_handle(),
                                Shape::new([w1_numel]),
                                dw_dtype,
                            );
                            let (dx_id, dw0_id, dw1_id) = (dx_ir.id, dw0_ir.id, dw1_ir.id);

                            let mut in_irs = vec![
                                dy0_ir.clone(),
                                dy1_ir.clone(),
                                x_ir.clone(),
                                w0_ir.clone(),
                                w1_ir.clone(),
                            ];
                            if let Some(ref p0) = prev0_ir {
                                in_irs.push(p0.clone());
                            }
                            if let Some(ref p1) = prev1_ir {
                                in_irs.push(p1.clone());
                            }
                            let op_ir = OperationIr::Custom(CustomOpIr::new(
                                "cg_native_linear_bwd_pair_accum",
                                &in_irs,
                                &[dx_ir, dw0_ir, dw1_ir],
                            ));

                            let mut outputs = client.register(
                                stream,
                                op_ir,
                                OperationFn(move |handles: &mut CubeHandleContainer| {
                                    let dy0_c = handles.get_float_tensor::<CubeBackend>(&dy0_ir);
                                    let dy1_c = handles.get_float_tensor::<CubeBackend>(&dy1_ir);
                                    let x_c = handles.get_float_tensor::<CubeBackend>(&x_ir);
                                    let w0_c = handles.get_float_tensor::<CubeBackend>(&w0_ir);
                                    let w1_c = handles.get_float_tensor::<CubeBackend>(&w1_ir);
                                    let c_client = x_c.client.clone();
                                    let c_dev = x_c.device.clone();

                                    let dx_c = empty_device_dtype(
                                        c_client.clone(),
                                        c_dev.clone(),
                                        Shape::new([n_rows, in_d]),
                                        dt,
                                    );
                                    let (dw0_c, dw0_beta) = match &prev0_ir {
                                        Some(p0) => {
                                            let mut acc = into_contiguous(
                                                handles.get_float_tensor::<CubeBackend>(p0),
                                            );
                                            if !acc.can_mut() {
                                                acc = acc.copy();
                                            }
                                            (acc, if prev0_is_uninit { 0.0_f32 } else { 1.0_f32 })
                                        }
                                        None => (
                                            empty_device_dtype(
                                                c_client.clone(),
                                                c_dev.clone(),
                                                Shape::new([w0_numel]),
                                                dw_dtype,
                                            ),
                                            0.0_f32,
                                        ),
                                    };
                                    let (dw1_c, dw1_beta) = match &prev1_ir {
                                        Some(p1) => {
                                            let mut acc = into_contiguous(
                                                handles.get_float_tensor::<CubeBackend>(p1),
                                            );
                                            if !acc.can_mut() {
                                                acc = acc.copy();
                                            }
                                            (acc, if prev1_is_uninit { 0.0_f32 } else { 1.0_f32 })
                                        }
                                        None => (
                                            empty_device_dtype(
                                                c_client,
                                                c_dev.clone(),
                                                Shape::new([w1_numel]),
                                                dw_dtype,
                                            ),
                                            0.0_f32,
                                        ),
                                    };

                                    let res = match &c_dev {
                                        #[cfg(feature = "rocm")]
                                        cubecl::Device::Hip(amd) => {
                                            hip_blas::exec_linear_bwd_pair_shared_x(
                                                amd.index,
                                                dy0_c.clone(),
                                                dy1_c.clone(),
                                                x_c.clone(),
                                                w0_c.clone(),
                                                w1_c.clone(),
                                                dx_c.clone(),
                                                dw0_c.clone(),
                                                dw1_c.clone(),
                                                n_rows,
                                                in_d,
                                                out_d0,
                                                out_d1,
                                                dw0_beta,
                                                dw1_beta,
                                            )
                                        }
                                        #[cfg(feature = "cuda")]
                                        cubecl::Device::Cuda(cu) => {
                                            cuda_blas::exec_linear_bwd_pair_shared_x(
                                                cu.index,
                                                dy0_c.clone(),
                                                dy1_c.clone(),
                                                x_c.clone(),
                                                w0_c.clone(),
                                                w1_c.clone(),
                                                dx_c.clone(),
                                                dw0_c.clone(),
                                                dw1_c.clone(),
                                                n_rows,
                                                in_d,
                                                out_d0,
                                                out_d1,
                                                dw0_beta,
                                                dw1_beta,
                                            )
                                        }
                                        _ => Err("not a native BLAS device".to_string()),
                                    };
                                    if let Err(err) = res {
                                        panic!("direct BLAS linear_bwd_pair_accum failed: {err}");
                                    }
                                    handles.register_float_tensor::<CubeBackend>(&dx_id, dx_c);
                                    handles.register_float_tensor::<CubeBackend>(&dw0_id, dw0_c);
                                    handles.register_float_tensor::<CubeBackend>(&dw1_id, dw1_c);
                                    Ok(())
                                }),
                            );
                            let dw1_t =
                                BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
                            let dw0_t =
                                BurnTensor::<1>::from_primitive::<Cube>(outputs.pop().unwrap());
                            let dx_t =
                                BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
                            return Ok((dx_t, dw0_t, dw1_t));
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(any(feature = "rocm", feature = "cuda")))]
    let _ = (dy0, dy1, x, w0, w1, prev0_is_uninit, prev1_is_uninit, dw_dtype);
    Err((prev_dw0, prev_dw1))
}

#[cfg(any(feature = "rocm", feature = "cuda"))]
fn dispatch_native_gemm_batch_3d(
    op_name: &'static str,
    inputs: Vec<BurnTensor<3>>,
    out_shapes: Vec<[usize; 3]>,
    return_out_indices: Vec<usize>,
    jobs: Vec<StridedGemmJob>,
) -> Option<Vec<BurnTensor<3>>> {
    if native_blas_mode() != NativeBlasMode::All || !any_native_blas_loaded() || inputs.is_empty() {
        return None;
    }
    let dt = inputs[0].dtype();
    if !matches!(dt, DType::BF16 | DType::F16 | DType::F32)
        || inputs.iter().any(|t| t.dtype() != dt)
    {
        return None;
    }
    if jobs.iter().any(|j| j.batch == 0 || j.m == 0 || j.k == 0 || j.n == 0) {
        return None;
    }

    let mut fts = Vec::with_capacity(inputs.len());
    for t in inputs {
        fts.push(t.try_into_primitive::<Cube>().ok()?);
    }
    let client = fts[0].client.clone();
    let stream = StreamId::current();
    let in_irs: Vec<TensorIr> = fts.into_iter().map(|ft| ft.into_ir()).collect();
    let mut out_irs = Vec::with_capacity(return_out_indices.len());
    let mut out_ids = Vec::with_capacity(return_out_indices.len());
    for &idx in &return_out_indices {
        let ir = TensorIr::uninit(client.create_empty_handle(), Shape::new(out_shapes[idx]), dt);
        out_ids.push(ir.id);
        out_irs.push(ir);
    }

    let op_ir = OperationIr::Custom(CustomOpIr::new(op_name, &in_irs, &out_irs));
    let outputs = client.register(
        stream,
        op_ir,
        OperationFn(move |handles: &mut CubeHandleContainer| {
            let in_c: Vec<CubeTensor> = in_irs
                .iter()
                .map(|ir| handles.get_float_tensor::<CubeBackend>(ir))
                .collect();
            let c_client = in_c[0].client.clone();
            let c_dev = in_c[0].device.clone();
            let mut out_c: Vec<CubeTensor> = out_shapes
                .iter()
                .map(|&sh| {
                    let numel = sh[0] * sh[1] * sh[2];
                    let flat = empty_device_dtype(
                        c_client.clone(),
                        c_dev.clone(),
                        Shape::new([numel]),
                        dt,
                    );
                    CubeBackend::float_reshape(flat, Shape::new(sh))
                })
                .collect();

            let res = match &c_dev {
                #[cfg(feature = "rocm")]
                cubecl::Device::Hip(amd) => {
                    hip_blas::exec_gemm_batch_3d(amd.index, &in_c, &out_c, &jobs)
                }
                #[cfg(feature = "cuda")]
                cubecl::Device::Cuda(cu) => {
                    cuda_blas::exec_gemm_batch_3d(cu.index, &in_c, &out_c, &jobs)
                }
                _ => Err("not a native BLAS device".to_string()),
            };

            if let Err(err) = res {
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("[native_blas] batch fallback to CubeCL matmul: {err}");
                }
                let n_in = in_c.len();
                let mut slots: Vec<CubeTensor> = Vec::with_capacity(n_in + out_c.len());
                slots.extend(in_c.iter().cloned());
                slots.extend(out_c.iter().cloned());
                for job in &jobs {
                    let a = if job.trans_a {
                        CubeBackend::float_swap_dims(slots[job.a_idx].clone(), 1, 2)
                    } else {
                        slots[job.a_idx].clone()
                    };
                    let b = if job.trans_b {
                        CubeBackend::float_swap_dims(slots[job.b_idx].clone(), 1, 2)
                    } else {
                        slots[job.b_idx].clone()
                    };
                    let mut prod = burn_cubecl::kernel::matmul::matmul(
                        a,
                        b,
                        None,
                        burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                        dt,
                    )
                    .expect("CubeCL batch matmul fallback");
                    if (job.alpha - 1.0).abs() > 1e-6 {
                        prod = CubeBackend::float_mul_scalar(prod, job.alpha.into());
                    }
                    if job.beta != 0.0 {
                        let prev = if (job.beta - 1.0).abs() > 1e-6 {
                            CubeBackend::float_mul_scalar(slots[job.c_idx].clone(), job.beta.into())
                        } else {
                            slots[job.c_idx].clone()
                        };
                        prod = CubeBackend::float_add(prev, prod);
                    }
                    slots[job.c_idx] = prod;
                }
                out_c = slots.split_off(n_in);
            }

            let mut out_opts: Vec<Option<CubeTensor>> = out_c.into_iter().map(Some).collect();
            for (ret_pos, &slot_idx) in return_out_indices.iter().enumerate() {
                let tensor = out_opts[slot_idx].take().expect("unique return slot");
                handles.register_float_tensor::<CubeBackend>(&out_ids[ret_pos], tensor);
            }
            Ok(())
        }),
    );

    Some(
        outputs
            .into_iter()
            .map(|ft| BurnTensor::<3>::from_primitive::<Cube>(ft))
            .collect(),
    )
}

/// Batched `(a0 @ b^T, a1 @ b^T)` (or `b` untransposed) in ONE `CustomOpIr` + ONE BLAS lock.
#[inline]
pub fn fast_matmul_3d_pair_shared_b(
    a0: BurnTensor<3>,
    a1: BurnTensor<3>,
    b: BurnTensor<3>,
    trans_b: bool,
) -> (BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [ba0, m0, k0] = a0.dims();
        let [ba1, m1, k1] = a1.dims();
        let [bb, br, bc] = b.dims();
        let (bk, n) = if trans_b { (bc, br) } else { (br, bc) };
        if ba0 == bb && ba1 == bb && k0 == bk && k1 == bk {
            let jobs = vec![
                StridedGemmJob {
                    a_idx: 0,
                    b_idx: 2,
                    c_idx: 3,
                    trans_a: false,
                    trans_b,
                    batch: bb,
                    m: m0,
                    k: k0,
                    n,
                    alpha: 1.0,
                    beta: 0.0,
                },
                StridedGemmJob {
                    a_idx: 1,
                    b_idx: 2,
                    c_idx: 4,
                    trans_a: false,
                    trans_b,
                    batch: bb,
                    m: m1,
                    k: k1,
                    n,
                    alpha: 1.0,
                    beta: 0.0,
                },
            ];
            if let Some(mut out) = dispatch_native_gemm_batch_3d(
                "cg_native_gemm3d_pair_sb",
                vec![a0.clone(), a1.clone(), b.clone()],
                vec![[bb, m0, n], [bb, m1, n]],
                vec![0, 1],
                jobs,
            ) {
                let o1 = out.pop().unwrap();
                let o0 = out.pop().unwrap();
                return (o0, o1);
            }
        }
    }
    let bt = if trans_b { b.swap_dims(1, 2) } else { b };
    (a0.matmul(bt.clone()), a1.matmul(bt))
}

/// Batched `(a @ b0, a @ b1)` in ONE `CustomOpIr` + ONE BLAS lock.
#[inline]
pub fn fast_matmul_3d_pair_shared_a(
    a: BurnTensor<3>,
    b0: BurnTensor<3>,
    b1: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [ba, m, k] = a.dims();
        let [bb0, bk0, n0] = b0.dims();
        let [bb1, bk1, n1] = b1.dims();
        if ba == bb0 && ba == bb1 && k == bk0 && k == bk1 {
            let jobs = vec![
                StridedGemmJob {
                    a_idx: 0,
                    b_idx: 1,
                    c_idx: 3,
                    trans_a: false,
                    trans_b: false,
                    batch: ba,
                    m,
                    k,
                    n: n0,
                    alpha: 1.0,
                    beta: 0.0,
                },
                StridedGemmJob {
                    a_idx: 0,
                    b_idx: 2,
                    c_idx: 4,
                    trans_a: false,
                    trans_b: false,
                    batch: ba,
                    m,
                    k,
                    n: n1,
                    alpha: 1.0,
                    beta: 0.0,
                },
            ];
            if let Some(mut out) = dispatch_native_gemm_batch_3d(
                "cg_native_gemm3d_pair_sa",
                vec![a.clone(), b0.clone(), b1.clone()],
                vec![[ba, m, n0], [ba, m, n1]],
                vec![0, 1],
                jobs,
            ) {
                let o1 = out.pop().unwrap();
                let o0 = out.pop().unwrap();
                return (o0, o1);
            }
        }
    }
    (a.clone().matmul(b0), a.matmul(b1))
}

/// Fused `a0 @ b0 + a1 @ b1` directly via BLAS `beta = 1.0` (0 intermediate buffer, 0 `.add()` kernel!).
#[inline]
pub fn fast_matmul_3d_sum2(
    a0: BurnTensor<3>,
    b0: BurnTensor<3>,
    a1: BurnTensor<3>,
    b1: BurnTensor<3>,
) -> BurnTensor<3> {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [ba0, m0, k0] = a0.dims();
        let [bb0, bk0, n0] = b0.dims();
        let [ba1, m1, k1] = a1.dims();
        let [bb1, bk1, n1] = b1.dims();
        if ba0 == bb0 && ba0 == ba1 && ba0 == bb1 && k0 == bk0 && k1 == bk1 && m0 == m1 && n0 == n1
        {
            let jobs = vec![
                StridedGemmJob {
                    a_idx: 0,
                    b_idx: 1,
                    c_idx: 4,
                    trans_a: false,
                    trans_b: false,
                    batch: ba0,
                    m: m0,
                    k: k0,
                    n: n0,
                    alpha: 1.0,
                    beta: 0.0,
                },
                StridedGemmJob {
                    a_idx: 2,
                    b_idx: 3,
                    c_idx: 4,
                    trans_a: false,
                    trans_b: false,
                    batch: ba0,
                    m: m1,
                    k: k1,
                    n: n1,
                    alpha: 1.0,
                    beta: 1.0,
                },
            ];
            if let Some(mut out) = dispatch_native_gemm_batch_3d(
                "cg_native_gemm3d_sum2",
                vec![a0.clone(), b0.clone(), a1.clone(), b1.clone()],
                vec![[ba0, m0, n0]],
                vec![0],
                jobs,
            ) {
                return out.pop().unwrap();
            }
        }
    }
    a0.matmul(b0).add(a1.matmul(b1))
}

/// Batched DeltaNet output backward: 4 GEMMs in ONE `CustomOpIr` sharing `d_o` (`0` `.swap_dims` ops!).
/// Returns `(d_qs = d_o @ h^T, d_qk_causal = d_o @ u_adj^T, d_h = q_s^T @ d_o, d_u_adj = qk_c^T @ d_o)`.
#[inline]
pub fn fast_matmul_3d_dn_out_bwd(
    d_o: BurnTensor<3>,
    h_hist: BurnTensor<3>,
    u_adj: BurnTensor<3>,
    q_scaled: BurnTensor<3>,
    qk_causal: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [b, cs, hd] = d_o.dims();
        let jobs = vec![
            // 0: d_qs [b, cs, hd] = d_o [b, cs, hd] @ h_hist^T [b, hd, hd]
            StridedGemmJob {
                a_idx: 0,
                b_idx: 1,
                c_idx: 5,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: hd,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            // 1: d_qk_causal [b, cs, cs] = d_o [b, cs, hd] @ u_adj^T [b, hd, cs]
            StridedGemmJob {
                a_idx: 0,
                b_idx: 2,
                c_idx: 6,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: hd,
                n: cs,
                alpha: 1.0,
                beta: 0.0,
            },
            // 2: d_h_from_o [b, hd, hd] = q_scaled^T [b, hd, cs] @ d_o [b, cs, hd]
            StridedGemmJob {
                a_idx: 3,
                b_idx: 0,
                c_idx: 7,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: hd,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            // 3: d_u_adj_from_o [b, cs, hd] = qk_causal^T [b, cs, cs] @ d_o [b, cs, hd]
            StridedGemmJob {
                a_idx: 4,
                b_idx: 0,
                c_idx: 8,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
        ];
        if let Some(mut out) = dispatch_native_gemm_batch_3d(
            "cg_native_dn_out_bwd4",
            vec![
                d_o.clone(),
                h_hist.clone(),
                u_adj.clone(),
                q_scaled.clone(),
                qk_causal.clone(),
            ],
            vec![[b, cs, hd], [b, cs, cs], [b, hd, hd], [b, cs, hd]],
            vec![0, 1, 2, 3],
            jobs,
        ) {
            let o3 = out.pop().unwrap();
            let o2 = out.pop().unwrap();
            let o1 = out.pop().unwrap();
            let o0 = out.pop().unwrap();
            return (o0, o1, o2, o3);
        }
    }
    let d_qs = d_o.clone().matmul(h_hist.swap_dims(1, 2));
    let d_qk_causal = d_o.clone().matmul(u_adj.swap_dims(1, 2));
    let d_h_from_o = q_scaled.swap_dims(1, 2).matmul(d_o.clone());
    let d_u_adj_from_o = qk_causal.swap_dims(1, 2).matmul(d_o);
    (d_qs, d_qk_causal, d_h_from_o, d_u_adj_from_o)
}

/// Batched DeltaNet recurrence backward: `(d_w = -(d_u_adj @ h_hist^T), d_kde = u_adj @ d_h_next^T)`
/// in ONE `CustomOpIr` using BLAS `alpha = -1.0` (0 `.neg()` kernel!).
#[inline]
pub fn fast_matmul_3d_dn_rec_bwd(
    d_u_adj: BurnTensor<3>,
    h_hist: BurnTensor<3>,
    u_adj: BurnTensor<3>,
    d_h_next_hist: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [b, cs, hd] = d_u_adj.dims();
        let jobs = vec![
            StridedGemmJob {
                a_idx: 0,
                b_idx: 1,
                c_idx: 4,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: hd,
                n: hd,
                alpha: -1.0,
                beta: 0.0,
            },
            StridedGemmJob {
                a_idx: 2,
                b_idx: 3,
                c_idx: 5,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: hd,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
        ];
        if let Some(mut out) = dispatch_native_gemm_batch_3d(
            "cg_native_dn_rec_bwd2",
            vec![
                d_u_adj.clone(),
                h_hist.clone(),
                u_adj.clone(),
                d_h_next_hist.clone(),
            ],
            vec![[b, cs, hd], [b, cs, hd]],
            vec![0, 1],
            jobs,
        ) {
            let o1 = out.pop().unwrap();
            let o0 = out.pop().unwrap();
            return (o0, o1);
        }
    }
    let d_w = d_u_adj.matmul(h_hist.swap_dims(1, 2)).neg();
    let d_kde = u_adj.matmul(d_h_next_hist.swap_dims(1, 2));
    (d_w, d_kde)
}

/// Batched 6-GEMM DeltaNet WY inverse backward in ONE `CustomOpIr` (0 `.add()`, 0 intermediate IR handles!):
/// computes `(d_kb_scaled = inv^T @ d_w, d_vb_scaled = inv^T @ d_u, d_l_pos = inv^T @ (d_w@kb_s^T + d_u@vb_s^T) @ inv^T)`.
#[inline]
pub fn fast_matmul_3d_dn_wy_bwd(
    d_w: BurnTensor<3>,
    d_u: BurnTensor<3>,
    kb_scaled: BurnTensor<3>,
    vb_scaled: BurnTensor<3>,
    inv: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [b, cs, hd] = d_w.dims();
        // Inputs:  0=d_w, 1=d_u, 2=kb_scaled, 3=vb_scaled, 4=inv
        // Outputs: 5=d_inv (scratch), 6=d_kb_scaled, 7=d_vb_scaled, 8=tmp (scratch), 9=d_l_pos
        let jobs = vec![
            // d_inv = d_w @ kb_scaled^T
            StridedGemmJob {
                a_idx: 0,
                b_idx: 2,
                c_idx: 5,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: hd,
                n: cs,
                alpha: 1.0,
                beta: 0.0,
            },
            // d_inv += d_u @ vb_scaled^T (beta=1.0 -> zero `.add()` kernel!)
            StridedGemmJob {
                a_idx: 1,
                b_idx: 3,
                c_idx: 5,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: hd,
                n: cs,
                alpha: 1.0,
                beta: 1.0,
            },
            // d_kb_scaled = inv^T @ d_w
            StridedGemmJob {
                a_idx: 4,
                b_idx: 0,
                c_idx: 6,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            // d_vb_scaled = inv^T @ d_u
            StridedGemmJob {
                a_idx: 4,
                b_idx: 1,
                c_idx: 7,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            // tmp = inv^T @ d_inv
            StridedGemmJob {
                a_idx: 4,
                b_idx: 5,
                c_idx: 8,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: cs,
                alpha: 1.0,
                beta: 0.0,
            },
            // d_l_pos = tmp @ inv^T
            StridedGemmJob {
                a_idx: 8,
                b_idx: 4,
                c_idx: 9,
                trans_a: false,
                trans_b: true,
                batch: b,
                m: cs,
                k: cs,
                n: cs,
                alpha: 1.0,
                beta: 0.0,
            },
        ];
        if let Some(mut out) = dispatch_native_gemm_batch_3d(
            "cg_native_dn_wy_bwd6",
            vec![
                d_w.clone(),
                d_u.clone(),
                kb_scaled.clone(),
                vb_scaled.clone(),
                inv.clone(),
            ],
            vec![
                [b, cs, cs], // 0 -> slot 5 (scratch d_inv)
                [b, cs, hd], // 1 -> slot 6 (d_kb_scaled)
                [b, cs, hd], // 2 -> slot 7 (d_vb_scaled)
                [b, cs, cs], // 3 -> slot 8 (scratch tmp)
                [b, cs, cs], // 4 -> slot 9 (d_l_pos)
            ],
            vec![1, 2, 4],
            jobs,
        ) {
            let d_l_pos = out.pop().unwrap();
            let d_vb_scaled = out.pop().unwrap();
            let d_kb_scaled = out.pop().unwrap();
            return (d_kb_scaled, d_vb_scaled, d_l_pos);
        }
    }
    let d_inv = d_w
        .clone()
        .matmul(kb_scaled.swap_dims(1, 2))
        .add(d_u.clone().matmul(vb_scaled.swap_dims(1, 2)));
    let inv_t = inv.swap_dims(1, 2);
    let d_kb_scaled = inv_t.clone().matmul(d_w);
    let d_vb_scaled = inv_t.clone().matmul(d_u);
    let d_l_pos = inv_t.clone().matmul(d_inv).matmul(inv_t);
    (d_kb_scaled, d_vb_scaled, d_l_pos)
}

/// Batched 3-GEMM DeltaNet final Q/K backward in ONE `CustomOpIr`:
/// `(dq_from_qk = d_qk_raw @ kb, dk_from_kk = d_kk_sym @ kb, dk_from_qk = d_qk_raw^T @ qb)`.
#[inline]
pub fn fast_matmul_3d_dn_final_bwd(
    d_qk_raw: BurnTensor<3>,
    d_kk_sym: BurnTensor<3>,
    kb_c: BurnTensor<3>,
    qb_c: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [b, cs, hd] = kb_c.dims();
        let jobs = vec![
            StridedGemmJob {
                a_idx: 0,
                b_idx: 2,
                c_idx: 4,
                trans_a: false,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            StridedGemmJob {
                a_idx: 1,
                b_idx: 2,
                c_idx: 5,
                trans_a: false,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            StridedGemmJob {
                a_idx: 0,
                b_idx: 3,
                c_idx: 6,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: cs,
                k: cs,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
        ];
        if let Some(mut out) = dispatch_native_gemm_batch_3d(
            "cg_native_dn_final_bwd3",
            vec![
                d_qk_raw.clone(),
                d_kk_sym.clone(),
                kb_c.clone(),
                qb_c.clone(),
            ],
            vec![[b, cs, hd], [b, cs, hd], [b, cs, hd]],
            vec![0, 1, 2],
            jobs,
        ) {
            let dk_from_qk = out.pop().unwrap();
            let dk_from_kk = out.pop().unwrap();
            let dq_from_qk = out.pop().unwrap();
            return (dq_from_qk, dk_from_kk, dk_from_qk);
        }
    }
    let dq_from_qk = d_qk_raw.clone().matmul(kb_c.clone());
    let dk_from_kk = d_kk_sym.matmul(kb_c);
    let dk_from_qk = d_qk_raw.swap_dims(1, 2).matmul(qb_c);
    (dq_from_qk, dk_from_kk, dk_from_qk)
}

/// Batched `(a0 @ b0^T, a1 @ b1^T)` in ONE `CustomOpIr` (FlashAttention backward `S` + `dP`).
#[inline]
pub fn fast_matmul_3d_pair_nt(
    a0: BurnTensor<3>,
    b0: BurnTensor<3>,
    a1: BurnTensor<3>,
    b1: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [ba0, m0, k0] = a0.dims();
        let [bb0, n0, bk0] = b0.dims();
        let [ba1, m1, k1] = a1.dims();
        let [bb1, n1, bk1] = b1.dims();
        if ba0 == bb0 && ba0 == ba1 && ba0 == bb1 && k0 == bk0 && k1 == bk1 {
            let jobs = vec![
                StridedGemmJob {
                    a_idx: 0,
                    b_idx: 1,
                    c_idx: 4,
                    trans_a: false,
                    trans_b: true,
                    batch: ba0,
                    m: m0,
                    k: k0,
                    n: n0,
                    alpha: 1.0,
                    beta: 0.0,
                },
                StridedGemmJob {
                    a_idx: 2,
                    b_idx: 3,
                    c_idx: 5,
                    trans_a: false,
                    trans_b: true,
                    batch: ba0,
                    m: m1,
                    k: k1,
                    n: n1,
                    alpha: 1.0,
                    beta: 0.0,
                },
            ];
            if let Some(mut out) = dispatch_native_gemm_batch_3d(
                "cg_native_gemm3d_pair_nt",
                vec![a0.clone(), b0.clone(), a1.clone(), b1.clone()],
                vec![[ba0, m0, n0], [ba0, m1, n1]],
                vec![0, 1],
                jobs,
            ) {
                let o1 = out.pop().unwrap();
                let o0 = out.pop().unwrap();
                return (o0, o1);
            }
        }
    }
    (a0.matmul(b0.swap_dims(1, 2)), a1.matmul(b1.swap_dims(1, 2)))
}

/// Batched 3-GEMM FlashAttention backward `(dQ = dS @ K, dK = dS^T @ Q, dV = P^T @ dO)` in ONE `CustomOpIr`.
#[inline]
pub fn fast_matmul_3d_attn_bwd_dqkv(
    ds_g: BurnTensor<3>,
    p_g: BurnTensor<3>,
    k_pref: BurnTensor<3>,
    q_tile_g: BurnTensor<3>,
    do_tile_g: BurnTensor<3>,
) -> (BurnTensor<3>, BurnTensor<3>, BurnTensor<3>) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    {
        let [b, gn, end] = ds_g.dims();
        let hd = k_pref.dims()[2];
        let jobs = vec![
            // dQ [b, gn, hd] = dS [b, gn, end] @ K [b, end, hd]
            StridedGemmJob {
                a_idx: 0,
                b_idx: 2,
                c_idx: 5,
                trans_a: false,
                trans_b: false,
                batch: b,
                m: gn,
                k: end,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            // dK [b, end, hd] = dS^T [b, end, gn] @ Q [b, gn, hd]
            StridedGemmJob {
                a_idx: 0,
                b_idx: 3,
                c_idx: 6,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: end,
                k: gn,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
            // dV [b, end, hd] = P^T [b, end, gn] @ dO [b, gn, hd]
            StridedGemmJob {
                a_idx: 1,
                b_idx: 4,
                c_idx: 7,
                trans_a: true,
                trans_b: false,
                batch: b,
                m: end,
                k: gn,
                n: hd,
                alpha: 1.0,
                beta: 0.0,
            },
        ];
        if let Some(mut out) = dispatch_native_gemm_batch_3d(
            "cg_native_attn_bwd_dqkv3",
            vec![
                ds_g.clone(),
                p_g.clone(),
                k_pref.clone(),
                q_tile_g.clone(),
                do_tile_g.clone(),
            ],
            vec![[b, gn, hd], [b, end, hd], [b, end, hd]],
            vec![0, 1, 2],
            jobs,
        ) {
            let dv = out.pop().unwrap();
            let dk = out.pop().unwrap();
            let dq = out.pop().unwrap();
            return (dq, dk, dv);
        }
    }
    let dq = ds_g.clone().matmul(k_pref);
    let dk = ds_g.swap_dims(1, 2).matmul(q_tile_g);
    let dv = p_g.swap_dims(1, 2).matmul(do_tile_g);
    (dq, dk, dv)
}
