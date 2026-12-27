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

use burn::tensor::Tensor as BurnTensor;
#[cfg(any(feature = "rocm", feature = "cuda"))]
use burn::tensor::{DType, Shape};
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
        let res = client
            .get_resources::<HipServer>(vec![
                a_t.handle.clone(),
                b_t.handle.clone(),
                out.handle.clone(),
            ])
            .map_err(|e| format!("hip gemm res: {e:?}"))?;
        let [a_res, b_res, c_res]: [_; 3] =
            res.try_into().map_err(|_| "hip gemm res len".to_string())?;

        let a_ptr = a_res.resource().ptr as *const c_void;
        let b_ptr = b_res.resource().ptr as *const c_void;
        let c_ptr = c_res.resource().ptr as *mut c_void;
        let cubecl_stream = c_res.resource().stream;
        let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null();

        if !use_zero_sync {
            // Legacy fallback: ensure all prior CubeCL kernels producing A/B (or releasing C's slab) have finished.
            cubecl::future::block_on(client.sync()).map_err(|e| format!("hip sync: {e:?}"))?;
        }

        // Column-major swap: C^T[N, M] = op(B)[N, K] @ op(A)[K, M]
        let trans1 = if b_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans2 = if a_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            ensure_hip_device(api, dev_idx)?;
            if !guard.contains_key(&dev_idx) {
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.hip_stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("hipStreamCreateWithFlags failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("hipblasCreate failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                let mut ws: *mut c_void = core::ptr::null_mut();
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.hip_malloc)(&mut ws, WORKSPACE_BYTES) == 0 && !ws.is_null() {
                        let _ = set_ws(handle, ws, WORKSPACE_BYTES);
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
                    let _ = (api.hip_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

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
                if st_sync != 0 {
                    return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                }
            }
        }
        drop(guard);
        drop(c_res);
        drop(b_res);
        drop(a_res);
        Ok(())
    }

    /// Batched linear backward: computes `dx = dy @ w` and `dw = dy^T @ x` back-to-back on the
    /// same hipBLAS stream with ONE CubeCL sync and ONE HIP stream sync (2x lower sync overhead!).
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
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code = hip_dtype(dy.dtype).ok_or_else(|| format!("unsupported dtype {:?}", dy.dtype))?;

        let (dy_t, dy_trans, ldy) = prepare_blas_operand(dy, n_rows, out_d);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w_t, w_trans, ldw) = prepare_blas_operand(w, out_d, in_d);
        let ldx_out = dx_out.meta.strides()[0].max(in_d).max(1);
        let ldw_out = dw_out.meta.strides()[0].max(in_d).max(1);

        let client = dy_t.client.clone();
        let res = client
            .get_resources::<HipServer>(vec![
                dy_t.handle.clone(),
                x_t.handle.clone(),
                w_t.handle.clone(),
                dx_out.handle.clone(),
                dw_out.handle.clone(),
            ])
            .map_err(|e| format!("hip lin_bwd res: {e:?}"))?;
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

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("hip sync: {e:?}"))?;
        }

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            ensure_hip_device(api, dev_idx)?;
            if !guard.contains_key(&dev_idx) {
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.hip_stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("hipStreamCreateWithFlags failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("hipblasCreate failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                let mut ws: *mut c_void = core::ptr::null_mut();
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.hip_malloc)(&mut ws, WORKSPACE_BYTES) == 0 && !ws.is_null() {
                        let _ = set_ws(handle, ws, WORKSPACE_BYTES);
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
                    let _ = (api.hip_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

            let st1 = (api.gemm_ex)(
                ctx.handle,
                if w_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                if dy_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N },
                in_d as c_int,
                n_rows as c_int,
                out_d as c_int,
                (&alpha as *const f32).cast(),
                w_ptr,
                dt_code,
                ldw as c_int,
                dy_ptr,
                dt_code,
                ldy as c_int,
                (&beta as *const f32).cast(),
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
                (&alpha as *const f32).cast(),
                x_ptr,
                dt_code,
                ldx_in as c_int,
                dy_ptr,
                dt_code,
                ldy as c_int,
                (&beta as *const f32).cast(),
                dw_ptr,
                dt_code,
                ldw_out as c_int,
                HIPBLAS_COMPUTE_32F,
                HIPBLAS_GEMM_DEFAULT,
            );
            if st2 != 0 {
                return Err(format!("hipblasGemmEx(dw) failed: {st2}"));
            }

            if !use_zero_sync {
                let st_sync = (api.hip_stream_sync)(target_stream);
                if st_sync != 0 {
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
    }

    /// Executes an ordered batch of 3D strided-batched GEMMs on CubeCL's active HIP stream
    /// under ONE mutex lock, ONE device check, and ZERO host syncs (each shared input tensor
    /// is resolved via `get_resource` ONCE across the entire batch).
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

        let mut prep_tensors: Vec<CubeTensor> = Vec::with_capacity(inputs.len());
        let mut handles = Vec::with_capacity(inputs.len() + outputs.len());
        let mut meta: Vec<(bool, usize, i64)> = Vec::with_capacity(inputs.len() + outputs.len());

        for t in inputs {
            let dims = t.meta.shape();
            let (pt, mem_t, ld) = prepare_blas_operand(t.clone(), dims[1], dims[2]);
            let stride = pt.meta.strides()[0] as i64;
            handles.push(pt.handle.clone());
            meta.push((mem_t, ld, stride));
            prep_tensors.push(pt);
        }
        for t in outputs {
            let dims = t.meta.shape();
            let strides = t.meta.strides();
            let ld = strides[1].max(dims[2]).max(1);
            let stride = strides[0] as i64;
            handles.push(t.handle.clone());
            meta.push((false, ld, stride));
        }

        let res_guards = client
            .get_resources::<HipServer>(handles)
            .map_err(|e| format!("hip batch res: {e:?}"))?;

        let mut bufs: Vec<(*mut c_void, bool, usize, i64)> = Vec::with_capacity(meta.len());
        let mut cubecl_stream: *mut c_void = core::ptr::null_mut();
        let mut all_same_stream = true;
        let n_in = inputs.len();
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
        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("hip sync: {e:?}"))?;
        }

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            ensure_hip_device(api, dev_idx)?;
            if !guard.contains_key(&dev_idx) {
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.hip_stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("hipStreamCreateWithFlags failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("hipblasCreate failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                let mut ws: *mut c_void = core::ptr::null_mut();
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.hip_malloc)(&mut ws, WORKSPACE_BYTES) == 0 && !ws.is_null() {
                        let _ = set_ws(handle, ws, WORKSPACE_BYTES);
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
                    let _ = (api.hip_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

            for job in jobs {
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
                if st_sync != 0 {
                    return Err(format!("hipStreamSynchronize failed: {st_sync}"));
                }
            }
        }
        drop(guard);
        drop(res_guards);
        drop(prep_tensors);
        Ok(())
    }

    /// Paired 2D linear forward sharing `x`: `y0 = x @ w0^T`, `y1 = x @ w1^T` in ONE actor turn & ONE lock.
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
        let ldy0 = y0_out.meta.strides()[0].max(out_d0).max(1);
        let ldy1 = y1_out.meta.strides()[0].max(out_d1).max(1);

        let client = x_t.client.clone();
        let res = client
            .get_resources::<HipServer>(vec![
                x_t.handle.clone(),
                w0_t.handle.clone(),
                w1_t.handle.clone(),
                y0_out.handle.clone(),
                y1_out.handle.clone(),
            ])
            .map_err(|e| format!("hip pair_fwd res: {e:?}"))?;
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

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("hip sync: {e:?}"))?;
        }

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let trans_x = if x_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans_w0 = if !w0_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };
        let trans_w1 = if !w1_trans { HIPBLAS_OP_T } else { HIPBLAS_OP_N };

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            ensure_hip_device(api, dev_idx)?;
            if !guard.contains_key(&dev_idx) {
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.hip_stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("hipStreamCreateWithFlags failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("hipblasCreate failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                let mut ws: *mut c_void = core::ptr::null_mut();
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.hip_malloc)(&mut ws, WORKSPACE_BYTES) == 0 && !ws.is_null() {
                        let _ = set_ws(handle, ws, WORKSPACE_BYTES);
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
                    let _ = (api.hip_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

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
                if st_sync != 0 {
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
    }

    /// Paired 2D linear backward sharing `x`: computes `dx = dy0 @ w0 + dy1 @ w1` (via `beta = 1.0`,
    /// ZERO extra `dx1` buffer and ZERO `.add()` kernel!), `dw0 = dy0^T @ x`, `dw1 = dy1^T @ x`.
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
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "hipBLAS unavailable".to_string())?;
        let dt_code = hip_dtype(x.dtype).ok_or_else(|| format!("unsupported dtype {:?}", x.dtype))?;

        let (dy0_t, dy0_trans, ldy0) = prepare_blas_operand(dy0, n_rows, out_d0);
        let (dy1_t, dy1_trans, ldy1) = prepare_blas_operand(dy1, n_rows, out_d1);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w0_t, w0_trans, ldw0) = prepare_blas_operand(w0, out_d0, in_d);
        let (w1_t, w1_trans, ldw1) = prepare_blas_operand(w1, out_d1, in_d);
        let ldx_out = dx_out.meta.strides()[0].max(in_d).max(1);
        let ldw0_out = dw0_out.meta.strides()[0].max(in_d).max(1);
        let ldw1_out = dw1_out.meta.strides()[0].max(in_d).max(1);

        let client = x_t.client.clone();
        let res = client
            .get_resources::<HipServer>(vec![
                dy0_t.handle.clone(),
                dy1_t.handle.clone(),
                x_t.handle.clone(),
                w0_t.handle.clone(),
                w1_t.handle.clone(),
                dx_out.handle.clone(),
                dw0_out.handle.clone(),
                dw1_out.handle.clone(),
            ])
            .map_err(|e| format!("hip pair_bwd res: {e:?}"))?;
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

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("hip sync: {e:?}"))?;
        }

        let alpha: f32 = 1.0;
        let beta0: f32 = 0.0;
        let beta1: f32 = 1.0;

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            ensure_hip_device(api, dev_idx)?;
            if !guard.contains_key(&dev_idx) {
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.hip_stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("hipStreamCreateWithFlags failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("hipblasCreate failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                let mut ws: *mut c_void = core::ptr::null_mut();
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.hip_malloc)(&mut ws, WORKSPACE_BYTES) == 0 && !ws.is_null() {
                        let _ = set_ws(handle, ws, WORKSPACE_BYTES);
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
                    let _ = (api.hip_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("hipblasSetStream failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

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
                (&beta0 as *const f32).cast(),
                dw0_ptr,
                dt_code,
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
                (&beta0 as *const f32).cast(),
                dw1_ptr,
                dt_code,
                ldw1_out as c_int,
                HIPBLAS_COMPUTE_32F,
                HIPBLAS_GEMM_DEFAULT,
            );
            if st4 != 0 {
                return Err(format!("hipblasGemmEx(pair_dw1) failed: {st4}"));
            }

            if !use_zero_sync {
                let st_sync = (api.hip_stream_sync)(target_stream);
                if st_sync != 0 {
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

    struct DeviceCtx {
        cu_ctx: *mut c_void,
        handle: *mut c_void,
        fallback_stream: *mut c_void,
        active_stream: *mut c_void,
        _workspace: u64,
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
        blas_create: CublasCreateFn,
        blas_set_stream: CublasSetStreamFn,
        blas_set_workspace: Option<CublasSetWorkspaceFn>,
        gemm_ex: CublasGemmExFn,
        gemm_strided_batched_ex: CublasGemmStridedBatchedExFn,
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

    pub fn is_available() -> bool {
        get_api().is_some()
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
                blas_create,
                blas_set_stream,
                blas_set_workspace,
                gemm_ex,
                gemm_strided_batched_ex,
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
        let res = client
            .get_resources::<CudaServer>(vec![
                a_t.handle.clone(),
                b_t.handle.clone(),
                out.handle.clone(),
            ])
            .map_err(|e| format!("cuda gemm res: {e:?}"))?;
        let [a_res, b_res, c_res]: [_; 3] =
            res.try_into().map_err(|_| "cuda gemm res len".to_string())?;

        let a_ptr = a_res.resource().ptr as usize as *const c_void;
        let b_ptr = b_res.resource().ptr as usize as *const c_void;
        let c_ptr = c_res.resource().ptr as usize as *mut c_void;
        let cubecl_stream = c_res.resource().stream;
        let use_zero_sync = !native_blas_force_sync() && !cubecl_stream.is_null();

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("cuda sync: {e:?}"))?;
        }

        let trans1 = if b_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans2 = if a_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            if !guard.contains_key(&dev_idx) {
                let mut cu_ctx: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_primary_ctx_retain)(&mut cu_ctx, dev_idx as c_int);
                if st != 0 {
                    return Err(format!("cuDevicePrimaryCtxRetain({dev_idx}) failed: {st}"));
                }
                let st = (api.cu_ctx_set_current)(cu_ctx);
                if st != 0 {
                    return Err(format!("cuCtxSetCurrent({dev_idx}) failed: {st}"));
                }
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("cuStreamCreate failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("cublasCreate_v2 failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                let mut ws: u64 = 0;
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.cu_mem_alloc)(&mut ws, WORKSPACE_BYTES) == 0 && ws != 0 {
                        let _ = set_ws(handle, ws as usize as *mut c_void, WORKSPACE_BYTES);
                    }
                }
                guard.insert(
                    dev_idx,
                    DeviceCtx {
                        cu_ctx,
                        handle,
                        fallback_stream: stream,
                        active_stream: stream,
                        _workspace: ws,
                    },
                );
            }
            let ctx = guard.get_mut(&dev_idx).unwrap();
            ensure_cuda_ctx(api, dev_idx, ctx.cu_ctx)?;
            let target_stream = if use_zero_sync {
                cubecl_stream
            } else {
                ctx.fallback_stream
            };
            if ctx.active_stream != target_stream {
                if !ctx.active_stream.is_null() {
                    let _ = (api.cu_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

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
                    compute_type,
                    CUBLAS_GEMM_DEFAULT,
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
                    compute_type,
                    CUBLAS_GEMM_DEFAULT,
                ),
            };
            if status != 0 {
                return Err(format!("cublasGemmEx failed with status {status}"));
            }
            if !use_zero_sync {
                let st_sync = (api.cu_stream_sync)(target_stream);
                if st_sync != 0 {
                    return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                }
            }
        }
        drop(guard);
        drop(c_res);
        drop(b_res);
        drop(a_res);
        Ok(())
    }

    /// Batched CUDA linear backward: computes `dx = dy @ w` and `dw = dy^T @ x` back-to-back on
    /// the same cuBLAS stream with ONE CubeCL sync and ONE CUDA stream sync (Blackwell/Ampere/Ada/Turing/Pascal).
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
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt_code = cuda_dtype(dy.dtype).ok_or_else(|| format!("unsupported dtype {:?}", dy.dtype))?;
        let compute_type = if dy.dtype == DType::F32 && api.allow_tf32 {
            CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            CUBLAS_COMPUTE_32F
        };

        let (dy_t, dy_trans, ldy) = prepare_blas_operand(dy, n_rows, out_d);
        let (x_t, x_trans, ldx_in) = prepare_blas_operand(x, n_rows, in_d);
        let (w_t, w_trans, ldw) = prepare_blas_operand(w, out_d, in_d);
        let ldx_out = dx_out.meta.strides()[0].max(in_d).max(1);
        let ldw_out = dw_out.meta.strides()[0].max(in_d).max(1);

        let client = dy_t.client.clone();
        let res = client
            .get_resources::<CudaServer>(vec![
                dy_t.handle.clone(),
                x_t.handle.clone(),
                w_t.handle.clone(),
                dx_out.handle.clone(),
                dw_out.handle.clone(),
            ])
            .map_err(|e| format!("cuda lin_bwd res: {e:?}"))?;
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

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("cuda sync: {e:?}"))?;
        }

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            if !guard.contains_key(&dev_idx) {
                let mut cu_ctx: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_primary_ctx_retain)(&mut cu_ctx, dev_idx as c_int);
                if st != 0 {
                    return Err(format!("cuDevicePrimaryCtxRetain({dev_idx}) failed: {st}"));
                }
                let st = (api.cu_ctx_set_current)(cu_ctx);
                if st != 0 {
                    return Err(format!("cuCtxSetCurrent({dev_idx}) failed: {st}"));
                }
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("cuStreamCreate failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("cublasCreate_v2 failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                let mut ws: u64 = 0;
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.cu_mem_alloc)(&mut ws, WORKSPACE_BYTES) == 0 && ws != 0 {
                        let _ = set_ws(handle, ws as usize as *mut c_void, WORKSPACE_BYTES);
                    }
                }
                guard.insert(
                    dev_idx,
                    DeviceCtx {
                        cu_ctx,
                        handle,
                        fallback_stream: stream,
                        active_stream: stream,
                        _workspace: ws,
                    },
                );
            }
            let ctx = guard.get_mut(&dev_idx).unwrap();
            ensure_cuda_ctx(api, dev_idx, ctx.cu_ctx)?;
            let target_stream = if use_zero_sync {
                cubecl_stream
            } else {
                ctx.fallback_stream
            };
            if ctx.active_stream != target_stream {
                if !ctx.active_stream.is_null() {
                    let _ = (api.cu_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

            let st1 = (api.gemm_ex)(
                ctx.handle,
                if w_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                if dy_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                in_d as c_int,
                n_rows as c_int,
                out_d as c_int,
                (&alpha as *const f32).cast(),
                w_ptr,
                dt_code,
                ldw as c_int,
                dy_ptr,
                dt_code,
                ldy as c_int,
                (&beta as *const f32).cast(),
                dx_ptr,
                dt_code,
                ldx_out as c_int,
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st1 != 0 {
                return Err(format!("cublasGemmEx(dx) failed: {st1}"));
            }

            let st2 = (api.gemm_ex)(
                ctx.handle,
                if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                if !dy_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                in_d as c_int,
                out_d as c_int,
                n_rows as c_int,
                (&alpha as *const f32).cast(),
                x_ptr,
                dt_code,
                ldx_in as c_int,
                dy_ptr,
                dt_code,
                ldy as c_int,
                (&beta as *const f32).cast(),
                dw_ptr,
                dt_code,
                ldw_out as c_int,
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st2 != 0 {
                return Err(format!("cublasGemmEx(dw) failed: {st2}"));
            }

            if !use_zero_sync {
                let st_sync = (api.cu_stream_sync)(target_stream);
                if st_sync != 0 {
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
    }

    /// Executes an ordered batch of 3D strided-batched GEMMs on CubeCL's active CUDA stream
    /// under ONE mutex lock, cached TLS context, and ZERO host syncs (each shared input tensor
    /// is resolved via `get_resource` ONCE across the entire batch).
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

        let mut prep_tensors: Vec<CubeTensor> = Vec::with_capacity(inputs.len());
        let mut handles = Vec::with_capacity(inputs.len() + outputs.len());
        let mut meta: Vec<(bool, usize, i64)> = Vec::with_capacity(inputs.len() + outputs.len());

        for t in inputs {
            let dims = t.meta.shape();
            let (pt, mem_t, ld) = prepare_blas_operand(t.clone(), dims[1], dims[2]);
            let stride = pt.meta.strides()[0] as i64;
            handles.push(pt.handle.clone());
            meta.push((mem_t, ld, stride));
            prep_tensors.push(pt);
        }
        for t in outputs {
            let dims = t.meta.shape();
            let strides = t.meta.strides();
            let ld = strides[1].max(dims[2]).max(1);
            let stride = strides[0] as i64;
            handles.push(t.handle.clone());
            meta.push((false, ld, stride));
        }

        let res_guards = client
            .get_resources::<CudaServer>(handles)
            .map_err(|e| format!("cuda batch res: {e:?}"))?;

        let mut bufs: Vec<(*mut c_void, bool, usize, i64)> = Vec::with_capacity(meta.len());
        let mut cubecl_stream: *mut c_void = core::ptr::null_mut();
        let mut all_same_stream = true;
        let n_in = inputs.len();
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
        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("cuda sync: {e:?}"))?;
        }

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            if !guard.contains_key(&dev_idx) {
                let mut cu_ctx: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_primary_ctx_retain)(&mut cu_ctx, dev_idx as c_int);
                if st != 0 {
                    return Err(format!("cuDevicePrimaryCtxRetain({dev_idx}) failed: {st}"));
                }
                ensure_cuda_ctx(api, dev_idx, cu_ctx)?;
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("cuStreamCreate failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("cublasCreate_v2 failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                let mut ws: u64 = 0;
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.cu_mem_alloc)(&mut ws, WORKSPACE_BYTES) == 0 && ws != 0 {
                        let _ = set_ws(handle, ws as usize as *mut c_void, WORKSPACE_BYTES);
                    }
                }
                guard.insert(
                    dev_idx,
                    DeviceCtx {
                        cu_ctx,
                        handle,
                        fallback_stream: stream,
                        active_stream: stream,
                        _workspace: ws,
                    },
                );
            }
            let ctx = guard.get_mut(&dev_idx).unwrap();
            ensure_cuda_ctx(api, dev_idx, ctx.cu_ctx)?;
            let target_stream = if use_zero_sync {
                cubecl_stream
            } else {
                ctx.fallback_stream
            };
            if ctx.active_stream != target_stream {
                if !ctx.active_stream.is_null() {
                    let _ = (api.cu_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

            for job in jobs {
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
                    compute_type,
                    CUBLAS_GEMM_DEFAULT,
                );
                if st != 0 {
                    return Err(format!("cublasGemmStridedBatchedEx(batch) failed: {st}"));
                }
            }

            if !use_zero_sync {
                let st_sync = (api.cu_stream_sync)(target_stream);
                if st_sync != 0 {
                    return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                }
            }
        }
        drop(guard);
        drop(res_guards);
        drop(prep_tensors);
        Ok(())
    }

    /// Paired CUDA 2D linear forward sharing `x`: `y0 = x @ w0^T`, `y1 = x @ w1^T` in ONE actor turn & ONE lock.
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
        let ldy0 = y0_out.meta.strides()[0].max(out_d0).max(1);
        let ldy1 = y1_out.meta.strides()[0].max(out_d1).max(1);

        let client = x_t.client.clone();
        let res = client
            .get_resources::<CudaServer>(vec![
                x_t.handle.clone(),
                w0_t.handle.clone(),
                w1_t.handle.clone(),
                y0_out.handle.clone(),
                y1_out.handle.clone(),
            ])
            .map_err(|e| format!("cuda pair_fwd res: {e:?}"))?;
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

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("cuda sync: {e:?}"))?;
        }

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let trans_x = if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans_w0 = if !w0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let trans_w1 = if !w1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N };

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            if !guard.contains_key(&dev_idx) {
                let mut cu_ctx: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_primary_ctx_retain)(&mut cu_ctx, dev_idx as c_int);
                if st != 0 {
                    return Err(format!("cuDevicePrimaryCtxRetain({dev_idx}) failed: {st}"));
                }
                ensure_cuda_ctx(api, dev_idx, cu_ctx)?;
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("cuStreamCreate failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("cublasCreate_v2 failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                let mut ws: u64 = 0;
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.cu_mem_alloc)(&mut ws, WORKSPACE_BYTES) == 0 && ws != 0 {
                        let _ = set_ws(handle, ws as usize as *mut c_void, WORKSPACE_BYTES);
                    }
                }
                guard.insert(
                    dev_idx,
                    DeviceCtx {
                        cu_ctx,
                        handle,
                        fallback_stream: stream,
                        active_stream: stream,
                        _workspace: ws,
                    },
                );
            }
            let ctx = guard.get_mut(&dev_idx).unwrap();
            ensure_cuda_ctx(api, dev_idx, ctx.cu_ctx)?;
            let target_stream = if use_zero_sync {
                cubecl_stream
            } else {
                ctx.fallback_stream
            };
            if ctx.active_stream != target_stream {
                if !ctx.active_stream.is_null() {
                    let _ = (api.cu_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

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
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st1 != 0 {
                return Err(format!("cublasGemmEx(pair_y0) failed: {st1}"));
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
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st2 != 0 {
                return Err(format!("cublasGemmEx(pair_y1) failed: {st2}"));
            }

            if !use_zero_sync {
                let st_sync = (api.cu_stream_sync)(target_stream);
                if st_sync != 0 {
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
    }

    /// Paired CUDA 2D linear backward sharing `x`: computes `dx = dy0 @ w0 + dy1 @ w1` (via `beta = 1.0`,
    /// ZERO extra `dx1` buffer and ZERO `.add()` kernel!), `dw0 = dy0^T @ x`, `dw1 = dy1^T @ x`.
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
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuBLAS unavailable".to_string())?;
        let dt_code = cuda_dtype(x.dtype).ok_or_else(|| format!("unsupported dtype {:?}", x.dtype))?;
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
        let ldx_out = dx_out.meta.strides()[0].max(in_d).max(1);
        let ldw0_out = dw0_out.meta.strides()[0].max(in_d).max(1);
        let ldw1_out = dw1_out.meta.strides()[0].max(in_d).max(1);

        let client = x_t.client.clone();
        let res = client
            .get_resources::<CudaServer>(vec![
                dy0_t.handle.clone(),
                dy1_t.handle.clone(),
                x_t.handle.clone(),
                w0_t.handle.clone(),
                w1_t.handle.clone(),
                dx_out.handle.clone(),
                dw0_out.handle.clone(),
                dw1_out.handle.clone(),
            ])
            .map_err(|e| format!("cuda pair_bwd res: {e:?}"))?;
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

        if !use_zero_sync {
            cubecl::future::block_on(client.sync()).map_err(|e| format!("cuda sync: {e:?}"))?;
        }

        let alpha: f32 = 1.0;
        let beta0: f32 = 0.0;
        let beta1: f32 = 1.0;

        let mut guard = api.devices.lock().unwrap();
        unsafe {
            if !guard.contains_key(&dev_idx) {
                let mut cu_ctx: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_primary_ctx_retain)(&mut cu_ctx, dev_idx as c_int);
                if st != 0 {
                    return Err(format!("cuDevicePrimaryCtxRetain({dev_idx}) failed: {st}"));
                }
                ensure_cuda_ctx(api, dev_idx, cu_ctx)?;
                let mut stream: *mut c_void = core::ptr::null_mut();
                let st = (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
                if st != 0 {
                    return Err(format!("cuStreamCreate failed: {st}"));
                }
                let mut handle: *mut c_void = core::ptr::null_mut();
                let st = (api.blas_create)(&mut handle);
                if st != 0 {
                    return Err(format!("cublasCreate_v2 failed: {st}"));
                }
                let st = (api.blas_set_stream)(handle, stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                let mut ws: u64 = 0;
                if let Some(set_ws) = api.blas_set_workspace {
                    if (api.cu_mem_alloc)(&mut ws, WORKSPACE_BYTES) == 0 && ws != 0 {
                        let _ = set_ws(handle, ws as usize as *mut c_void, WORKSPACE_BYTES);
                    }
                }
                guard.insert(
                    dev_idx,
                    DeviceCtx {
                        cu_ctx,
                        handle,
                        fallback_stream: stream,
                        active_stream: stream,
                        _workspace: ws,
                    },
                );
            }
            let ctx = guard.get_mut(&dev_idx).unwrap();
            ensure_cuda_ctx(api, dev_idx, ctx.cu_ctx)?;
            let target_stream = if use_zero_sync {
                cubecl_stream
            } else {
                ctx.fallback_stream
            };
            if ctx.active_stream != target_stream {
                if !ctx.active_stream.is_null() {
                    let _ = (api.cu_stream_sync)(ctx.active_stream);
                }
                let st = (api.blas_set_stream)(ctx.handle, target_stream);
                if st != 0 {
                    return Err(format!("cublasSetStream_v2 failed: {st}"));
                }
                ctx.active_stream = target_stream;
            }

            let st1 = (api.gemm_ex)(
                ctx.handle,
                if w0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                if dy0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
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
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st1 != 0 {
                return Err(format!("cublasGemmEx(pair_dx0) failed: {st1}"));
            }

            let st2 = (api.gemm_ex)(
                ctx.handle,
                if w1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                if dy1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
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
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st2 != 0 {
                return Err(format!("cublasGemmEx(pair_dx1) failed: {st2}"));
            }

            let st3 = (api.gemm_ex)(
                ctx.handle,
                if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                if !dy0_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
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
                (&beta0 as *const f32).cast(),
                dw0_ptr,
                dt_code,
                ldw0_out as c_int,
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st3 != 0 {
                return Err(format!("cublasGemmEx(pair_dw0) failed: {st3}"));
            }

            let st4 = (api.gemm_ex)(
                ctx.handle,
                if x_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
                if !dy1_trans { CUBLAS_OP_T } else { CUBLAS_OP_N },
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
                (&beta0 as *const f32).cast(),
                dw1_ptr,
                dt_code,
                ldw1_out as c_int,
                compute_type,
                CUBLAS_GEMM_DEFAULT,
            );
            if st4 != 0 {
                return Err(format!("cublasGemmEx(pair_dw1) failed: {st4}"));
            }

            if !use_zero_sync {
                let st_sync = (api.cu_stream_sync)(target_stream);
                if st_sync != 0 {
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
        } else {
            "zero-host-sync"
        };
        let (lib, avail) = if backend.contains("cuda") {
            #[cfg(feature = "cuda")]
            {
                ("cuBLAS", cuda_blas::is_available())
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
        format!("lib={lib} loaded={avail} mode={mode:?} stream={sync_mode}")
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

            let out_c = empty_device_dtype(c_client, c_dev.clone(), out_shape.clone(), dt);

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

                            let y0_c = empty_device_dtype(
                                c_client.clone(),
                                c_dev.clone(),
                                Shape::new([n_rows, out_d0]),
                                dt,
                            );
                            let y1_c = empty_device_dtype(
                                c_client,
                                c_dev.clone(),
                                Shape::new([n_rows, out_d1]),
                                dt,
                            );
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
                .map(|&sh| empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new(sh), dt))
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
