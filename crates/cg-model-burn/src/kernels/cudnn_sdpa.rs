//! Zero-static-dep runtime-`dlopen` cuDNN 9 Fused Causal GQA SDPA (FlashAttention-2 / Blackwell FMHA).
//!
//! Targets NVIDIA Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and
//! **Blackwell RTX 50-series (`sm_120`)** in `BF16`/`FP16` with native GQA head broadcasting,
//! cached cuDNN ExecutionPlans, and 100% automatic runtime fallback to our Zero-Copy GQA CubeCL
//! FlashAttention-2 on:
//! - Pascal (`sm_60`/`sm_61` GTX 10-series) and Turing (`sm_75` GTX 16xx / RTX 20-series)
//! - FP32 precision
//! - Missing `libcudnn.so.9` / `cudnn64_9.dll`
//! - Non-CUDA backends (Linux AMD ROCm, Windows AMD Vulkan, Intel Arc, Apple Silicon Metal, CPU)
//!
//! Controlled via `CROWDGPT_ATTN` (matching CrowdGPT v1.7):
//! - `auto` (default): enables cuDNN 9 SDPA on `sm >= 8.0` BF16/FP16 when `libcudnn` 9+ is loaded
//!   and passes plan finalization + 1-shot numerical self-check.
//! - `cudnn`: explicitly requests cuDNN 9 SDPA on `sm >= 8.0` BF16/FP16 (still falls back safely if unavailable).
//! - `cubecl`: forces portable Zero-Copy GQA CubeCL FlashAttention-2 everywhere.

#[cfg(feature = "cuda")]
use burn::tensor::DType;
use burn::tensor::Tensor as BurnTensor;

#[cfg(feature = "cuda")]
#[allow(unsafe_op_in_unsafe_fn)]
mod imp {
    use super::*;
    use crate::kernels::native_blas::cuda_compute_capability;
    use burn::tensor::{Shape, TensorData};
    use burn_backend::ops::FloatTensorOps;
    use burn_cubecl::{
        Cube, CubeBackend, kernel::into_contiguous, ops::numeric::empty_device_dtype,
        tensor::CubeTensor,
    };
    use burn_fusion::{
        FusionBackend, FusionRuntime,
        custom::{HandleContainer, OperationFn},
        stream::StreamId,
    };
    use burn_ir::{CustomOpIr, OperationIr, TensorIr};
    use core::ffi::{c_int, c_void};
    use libloading::Library;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    type CudaServer = <cubecl::cuda::CudaRuntime as cubecl::__private::Runtime>::Server;

    type CubeHandleContainer = HandleContainer<
        <<CubeBackend as FusionBackend>::FusionRuntime as FusionRuntime>::FusionHandle,
    >;

    // Verified against cudarc-0.19.10 / official NVIDIA cuDNN 9 headers.
    const CUDNN_STATUS_SUCCESS: c_int = 0;

    // cudnnDataType_t
    const CUDNN_DATA_FLOAT: u32 = 0;
    const CUDNN_DATA_HALF: u32 = 2;
    const CUDNN_DATA_INT32: u32 = 4;
    const CUDNN_DATA_BFLOAT16: u32 = 9;
    const CUDNN_DATA_BOOLEAN: u32 = 11;

    // cudnnBackendDescriptorType_t
    const CUDNN_BACKEND_POINTWISE_DESCRIPTOR: u32 = 0;
    const CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR: u32 = 4;
    const CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR: u32 = 5;
    const CUDNN_BACKEND_ENGINECFG_DESCRIPTOR: u32 = 3;
    const CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: u32 = 13;
    const CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR: u32 = 15;
    const CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR: u32 = 16;
    const CUDNN_BACKEND_TENSOR_DESCRIPTOR: u32 = 17;
    const CUDNN_BACKEND_MATMUL_DESCRIPTOR: u32 = 18;
    const CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: u32 = 19;
    const CUDNN_BACKEND_REDUCTION_DESCRIPTOR: u32 = 21;
    const CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR: u32 = 22;
    const CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: u32 = 31;

    // cudnnBackendAttributeType_t
    const CUDNN_TYPE_HANDLE: u32 = 0;
    const CUDNN_TYPE_DATA_TYPE: u32 = 1;
    const CUDNN_TYPE_BOOLEAN: u32 = 2;
    const CUDNN_TYPE_INT64: u32 = 3;
    const CUDNN_TYPE_VOID_PTR: u32 = 6;
    const CUDNN_TYPE_HEUR_MODE: u32 = 8;
    const CUDNN_TYPE_POINTWISE_MODE: u32 = 14;
    const CUDNN_TYPE_BACKEND_DESCRIPTOR: u32 = 15;
    const CUDNN_TYPE_REDUCTION_OPERATOR_TYPE: u32 = 18;

    // cudnnBackendAttributeName_t
    const CUDNN_ATTR_POINTWISE_MODE: u32 = 0;
    const CUDNN_ATTR_POINTWISE_MATH_PREC: u32 = 1;
    const CUDNN_ATTR_POINTWISE_AXIS: u32 = 9;
    const CUDNN_ATTR_ENGINEHEUR_MODE: u32 = 200;
    const CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH: u32 = 201;
    const CUDNN_ATTR_ENGINEHEUR_RESULTS: u32 = 202;
    const CUDNN_ATTR_EXECUTION_PLAN_HANDLE: u32 = 400;
    const CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG: u32 = 401;
    const CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE: u32 = 402;
    const CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR: u32 = 750;
    const CUDNN_ATTR_OPERATION_POINTWISE_XDESC: u32 = 751;
    const CUDNN_ATTR_OPERATION_POINTWISE_BDESC: u32 = 752;
    const CUDNN_ATTR_OPERATION_POINTWISE_YDESC: u32 = 753;
    const CUDNN_ATTR_OPERATION_POINTWISE_TDESC: u32 = 758;
    const CUDNN_ATTR_OPERATIONGRAPH_HANDLE: u32 = 800;
    const CUDNN_ATTR_OPERATIONGRAPH_OPS: u32 = 801;
    const CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT: u32 = 900;
    const CUDNN_ATTR_TENSOR_DATA_TYPE: u32 = 901;
    const CUDNN_ATTR_TENSOR_DIMENSIONS: u32 = 902;
    const CUDNN_ATTR_TENSOR_STRIDES: u32 = 903;
    const CUDNN_ATTR_TENSOR_UNIQUE_ID: u32 = 906;
    const CUDNN_ATTR_TENSOR_IS_VIRTUAL: u32 = 907;
    const CUDNN_ATTR_TENSOR_IS_BY_VALUE: u32 = 908;
    const CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS: u32 = 1000;
    const CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS: u32 = 1001;
    const CUDNN_ATTR_VARIANT_PACK_WORKSPACE: u32 = 1003;
    const CUDNN_ATTR_MATMUL_COMP_TYPE: u32 = 1500;
    const CUDNN_ATTR_OPERATION_MATMUL_ADESC: u32 = 1520;
    const CUDNN_ATTR_OPERATION_MATMUL_BDESC: u32 = 1521;
    const CUDNN_ATTR_OPERATION_MATMUL_CDESC: u32 = 1522;
    const CUDNN_ATTR_OPERATION_MATMUL_DESC: u32 = 1523;
    const CUDNN_ATTR_REDUCTION_OPERATOR: u32 = 1600;
    const CUDNN_ATTR_REDUCTION_COMP_TYPE: u32 = 1601;
    const CUDNN_ATTR_OPERATION_REDUCTION_XDESC: u32 = 1610;
    const CUDNN_ATTR_OPERATION_REDUCTION_YDESC: u32 = 1611;
    const CUDNN_ATTR_OPERATION_REDUCTION_DESC: u32 = 1612;
    const CUDNN_ATTR_OPERATION_RESHAPE_XDESC: u32 = 2200;
    const CUDNN_ATTR_OPERATION_RESHAPE_YDESC: u32 = 2201;

    // cudnnPointwiseMode_t
    const CUDNN_POINTWISE_ADD: u32 = 0;
    const CUDNN_POINTWISE_MUL: u32 = 1;
    const CUDNN_POINTWISE_DIV: u32 = 6;
    const CUDNN_POINTWISE_SUB: u32 = 9;
    const CUDNN_POINTWISE_EXP: u32 = 13;
    const CUDNN_POINTWISE_LOG: u32 = 15;
    const CUDNN_POINTWISE_IDENTITY: u32 = 21;
    const CUDNN_POINTWISE_CMP_GE: u32 = 303;
    const CUDNN_POINTWISE_GEN_INDEX: u32 = 501;
    const CUDNN_POINTWISE_BINARY_SELECT: u32 = 601;

    // cudnnReduceTensorOp_t
    const CUDNN_REDUCE_TENSOR_ADD: u32 = 0;
    const CUDNN_REDUCE_TENSOR_MAX: u32 = 3;

    // cudnnBackendHeurMode_t
    const CUDNN_HEUR_MODE_A: u32 = 3;
    const CUDNN_HEUR_MODE_FALLBACK: u32 = 2;

    const CU_STREAM_NON_BLOCKING: u32 = 1;

    // UIDs for Forward & Backward SDPA graphs
    const UID_Q: i64 = 1;
    const UID_K: i64 = 2;
    const UID_V: i64 = 3;
    const UID_O: i64 = 4;
    const UID_STATS: i64 = 5;
    const UID_SCALE: i64 = 6;
    const UID_NEG_INF: i64 = 7;
    const UID_DO: i64 = 8;
    const UID_ONE: i64 = 9;
    const UID_SOFTMAX_SUM: i64 = 10;
    const UID_DQ_ACCUM: i64 = 14;
    const UID_DQ: i64 = 11;
    const UID_DK: i64 = 12;
    const UID_DV: i64 = 13;

    type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int;
    type CuCtxSetCurrentFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
    type CuStreamSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
    type CuMemsetD8AsyncFn = unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> c_int;

    type CudnnGetVersionFn = unsafe extern "C" fn() -> usize;
    type CudnnCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type CudnnSetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type CudnnBackendCreateDescFn = unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int;
    type CudnnBackendDestroyDescFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CudnnBackendSetAttrFn =
        unsafe extern "C" fn(*mut c_void, u32, u32, i64, *const c_void) -> c_int;
    type CudnnBackendGetAttrFn =
        unsafe extern "C" fn(*mut c_void, u32, u32, i64, *mut i64, *mut c_void) -> c_int;
    type CudnnBackendFinalizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CudnnBackendExecuteFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> c_int;

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    struct PlanKey {
        is_bwd: bool,
        b: usize,
        nh: usize,
        nk: usize,
        t: usize,
        hd: usize,
        dt: u32,
        q_s: [i64; 4],
        k_s: [i64; 4],
        v_s: [i64; 4],
        o_s: [i64; 4],
        do_s: [i64; 4],
        lse_s: [i64; 4],
        dq_s: [i64; 4],
        dk_s: [i64; 4],
        dv_s: [i64; 4],
    }

    struct CachedPlan {
        plan: *mut c_void,
        workspace_bytes: usize,
    }
    unsafe impl Send for CachedPlan {}

    struct DeviceCudnnCtx {
        cu_ctx: *mut c_void,
        handle: *mut c_void,
        fallback_stream: *mut c_void,
        active_stream: *mut c_void,
        workspace_ptr: u64,
        workspace_cap: usize,
        plans: HashMap<PlanKey, CachedPlan>,
    }
    unsafe impl Send for DeviceCudnnCtx {}

    struct CudnnApi {
        _cu_lib: Library,
        _cudnn_lib: Library,
        version: usize,
        cu_primary_ctx_retain: CuDevicePrimaryCtxRetainFn,
        cu_ctx_set_current: CuCtxSetCurrentFn,
        cu_stream_create: CuStreamCreateFn,
        cu_stream_sync: CuStreamSynchronizeFn,
        cu_mem_alloc: CuMemAllocFn,
        cu_mem_free: CuMemFreeFn,
        cu_memset_d8_async: Option<CuMemsetD8AsyncFn>,
        cudnn_create: CudnnCreateFn,
        cudnn_set_stream: CudnnSetStreamFn,
        desc_create: CudnnBackendCreateDescFn,
        desc_destroy: CudnnBackendDestroyDescFn,
        desc_set_attr: CudnnBackendSetAttrFn,
        desc_get_attr: CudnnBackendGetAttrFn,
        desc_finalize: CudnnBackendFinalizeFn,
        execute: CudnnBackendExecuteFn,
        devices: Mutex<HashMap<usize, DeviceCudnnCtx>>,
    }
    unsafe impl Send for CudnnApi {}
    unsafe impl Sync for CudnnApi {}

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum AttnMode {
        Cudnn,
        Cubecl,
    }

    fn attn_mode() -> AttnMode {
        static MODE: OnceLock<AttnMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            // Auto-enable verified cuDNN 9 GQA FlashAttention (sm_80+) when `cudnn64_9.dll` /
            // `libcudnn.so.9` >= 9.0.0 is available; set `CROWDGPT_ATTN=cubecl` to force CubeCL fallback.
            match std::env::var("CROWDGPT_ATTN")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("cubecl" | "0" | "off" | "false") => AttnMode::Cubecl,
                _ => AttnMode::Cudnn,
            }
        })
    }

    #[inline]
    fn cudnn_force_sync() -> bool {
        static FORCE_SYNC: OnceLock<bool> = OnceLock::new();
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

    fn load_lib(candidates: &[&str]) -> Option<Library> {
        for name in candidates {
            if let Ok(lib) = unsafe { Library::new(name) } {
                return Some(lib);
            }
        }
        None
    }

    fn get_api() -> Option<&'static CudnnApi> {
        if attn_mode() == AttnMode::Cubecl {
            return None;
        }
        static API: OnceLock<Option<CudnnApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            #[cfg(windows)]
            let cu_candidates = &["nvcuda.dll"][..];
            #[cfg(not(windows))]
            let cu_candidates = &["libcuda.so.1", "libcuda.so"][..];

            #[cfg(windows)]
            let cudnn_candidates = &["cudnn64_9.dll", "cudnn_graph64_9.dll"][..];
            #[cfg(not(windows))]
            let cudnn_candidates = &["libcudnn.so.9", "libcudnn.so", "libcudnn_graph.so.9"][..];

            let cu_lib = load_lib(cu_candidates)?;
            let cudnn_lib = load_lib(cudnn_candidates)?;

            let get_ver = *cudnn_lib.get::<CudnnGetVersionFn>(b"cudnnGetVersion\0").ok()?;
            let version = get_ver();
            // Require cuDNN >= 9.0.0 (90000) for full GQA FlashAttention-2 / Blackwell FMHA graphs
            if version < 90000 {
                return None;
            }

            let cu_primary_ctx_retain = *cu_lib
                .get::<CuDevicePrimaryCtxRetainFn>(b"cuDevicePrimaryCtxRetain\0")
                .ok()?;
            let cu_ctx_set_current = *cu_lib
                .get::<CuCtxSetCurrentFn>(b"cuCtxSetCurrent\0")
                .ok()?;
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
            let cu_mem_free = *cu_lib
                .get::<CuMemFreeFn>(b"cuMemFree_v2\0")
                .or_else(|_| cu_lib.get::<CuMemFreeFn>(b"cuMemFree\0"))
                .ok()?;
            let cu_memset_d8_async = cu_lib
                .get::<CuMemsetD8AsyncFn>(b"cuMemsetD8Async\0")
                .ok()
                .map(|s| *s);

            let cudnn_create = *cudnn_lib.get::<CudnnCreateFn>(b"cudnnCreate\0").ok()?;
            let cudnn_set_stream = *cudnn_lib
                .get::<CudnnSetStreamFn>(b"cudnnSetStream\0")
                .ok()?;
            let desc_create = *cudnn_lib
                .get::<CudnnBackendCreateDescFn>(b"cudnnBackendCreateDescriptor\0")
                .ok()?;
            let desc_destroy = *cudnn_lib
                .get::<CudnnBackendDestroyDescFn>(b"cudnnBackendDestroyDescriptor\0")
                .ok()?;
            let desc_set_attr = *cudnn_lib
                .get::<CudnnBackendSetAttrFn>(b"cudnnBackendSetAttribute\0")
                .ok()?;
            let desc_get_attr = *cudnn_lib
                .get::<CudnnBackendGetAttrFn>(b"cudnnBackendGetAttribute\0")
                .ok()?;
            let desc_finalize = *cudnn_lib
                .get::<CudnnBackendFinalizeFn>(b"cudnnBackendFinalize\0")
                .ok()?;
            let execute = *cudnn_lib
                .get::<CudnnBackendExecuteFn>(b"cudnnBackendExecute\0")
                .ok()?;

            Some(CudnnApi {
                _cu_lib: cu_lib,
                _cudnn_lib: cudnn_lib,
                version,
                cu_primary_ctx_retain,
                cu_ctx_set_current,
                cu_stream_create,
                cu_stream_sync,
                cu_mem_alloc,
                cu_mem_free,
                cu_memset_d8_async,
                cudnn_create,
                cudnn_set_stream,
                desc_create,
                desc_destroy,
                desc_set_attr,
                desc_get_attr,
                desc_finalize,
                execute,
                devices: Mutex::new(HashMap::new()),
            })
        })
        .as_ref()
    }

    pub fn is_supported_device(dev_idx: usize) -> bool {
        if get_api().is_none() {
            return false;
        }
        // cuDNN 9 FMHA requires Ampere (sm_80+) / Ada (sm_89) / Hopper (sm_90) / Blackwell (sm_120).
        // Pascal (sm_60) and Turing (sm_75) cleanly fall back to portable CubeCL FlashAttention-2.
        match cuda_compute_capability(dev_idx) {
            Some((major, _)) => major >= 8,
            None => false,
        }
    }

    pub fn cudnn_version() -> Option<usize> {
        get_api().map(|a| a.version)
    }

    fn cudnn_dtype(dt: DType) -> Option<u32> {
        match dt {
            DType::F16 => Some(CUDNN_DATA_HALF),
            DType::BF16 => Some(CUDNN_DATA_BFLOAT16),
            _ => None,
        }
    }

    struct DescGuard<'a> {
        api: &'a CudnnApi,
        ptr: *mut c_void,
    }
    impl<'a> DescGuard<'a> {
        unsafe fn new(api: &'a CudnnApi, kind: u32) -> Result<Self, String> {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let st = (api.desc_create)(kind, &mut ptr);
            if st != CUDNN_STATUS_SUCCESS || ptr.is_null() {
                return Err(format!("cudnnBackendCreateDescriptor({kind}) failed: {st}"));
            }
            Ok(Self { api, ptr })
        }
        unsafe fn set_attr(
            &self,
            attr: u32,
            ty: u32,
            count: i64,
            data: *const c_void,
        ) -> Result<(), String> {
            let st = (self.api.desc_set_attr)(self.ptr, attr, ty, count, data);
            if st != CUDNN_STATUS_SUCCESS {
                return Err(format!("cudnnBackendSetAttribute({attr}) failed: {st}"));
            }
            Ok(())
        }
        unsafe fn finalize(&self) -> Result<(), String> {
            let st = (self.api.desc_finalize)(self.ptr);
            if st != CUDNN_STATUS_SUCCESS {
                return Err(format!("cudnnBackendFinalize failed: {st}"));
            }
            Ok(())
        }
        fn into_raw(self) -> *mut c_void {
            let p = self.ptr;
            core::mem::forget(self);
            p
        }
    }
    impl Drop for DescGuard<'_> {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = (self.api.desc_destroy)(self.ptr);
                }
            }
        }
    }

    unsafe fn make_tensor_desc<'a>(
        api: &'a CudnnApi,
        uid: i64,
        dtype: u32,
        dims: &[i64; 4],
        strides: &[i64; 4],
        is_virtual: bool,
        is_by_value: bool,
    ) -> Result<DescGuard<'a>, String> {
        let d = DescGuard::new(api, CUDNN_BACKEND_TENSOR_DESCRIPTOR)?;
        let align: i64 = 16;
        d.set_attr(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, (&uid as *const i64).cast())?;
        d.set_attr(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, (&dtype as *const u32).cast())?;
        d.set_attr(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, (&align as *const i64).cast())?;
        d.set_attr(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims.as_ptr().cast())?;
        d.set_attr(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides.as_ptr().cast())?;
        if is_virtual {
            let t: u8 = 1;
            d.set_attr(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, (&t as *const u8).cast())?;
        }
        if is_by_value {
            let t: u8 = 1;
            d.set_attr(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, (&t as *const u8).cast())?;
        }
        d.finalize()?;
        Ok(d)
    }

    unsafe fn make_matmul_op<'a>(
        api: &'a CudnnApi,
        a: &DescGuard<'a>,
        b: &DescGuard<'a>,
        c: &DescGuard<'a>,
    ) -> Result<DescGuard<'a>, String> {
        let mm = DescGuard::new(api, CUDNN_BACKEND_MATMUL_DESCRIPTOR)?;
        let comp = CUDNN_DATA_FLOAT;
        mm.set_attr(CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, (&comp as *const u32).cast())?;
        mm.finalize()?;

        let op = DescGuard::new(api, CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR)?;
        op.set_attr(CUDNN_ATTR_OPERATION_MATMUL_ADESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&a.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_MATMUL_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&b.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_MATMUL_CDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&c.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_MATMUL_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&mm.ptr as *const *mut c_void).cast())?;
        op.finalize()?;
        Ok(op)
    }

    unsafe fn make_pw_op<'a>(
        api: &'a CudnnApi,
        mode: u32,
        math_prec: u32,
        axis: Option<i64>,
        x: &DescGuard<'a>,
        b: Option<&DescGuard<'a>>,
        t: Option<&DescGuard<'a>>,
        y: &DescGuard<'a>,
    ) -> Result<DescGuard<'a>, String> {
        let pw = DescGuard::new(api, CUDNN_BACKEND_POINTWISE_DESCRIPTOR)?;
        pw.set_attr(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, (&mode as *const u32).cast())?;
        pw.set_attr(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, (&math_prec as *const u32).cast())?;
        if let Some(ax) = axis {
            pw.set_attr(CUDNN_ATTR_POINTWISE_AXIS, CUDNN_TYPE_INT64, 1, (&ax as *const i64).cast())?;
        }
        pw.finalize()?;

        let op = DescGuard::new(api, CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR)?;
        op.set_attr(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&pw.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&x.ptr as *const *mut c_void).cast())?;
        if let Some(bd) = b {
            op.set_attr(CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&bd.ptr as *const *mut c_void).cast())?;
        }
        if let Some(td) = t {
            op.set_attr(CUDNN_ATTR_OPERATION_POINTWISE_TDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&td.ptr as *const *mut c_void).cast())?;
        }
        op.set_attr(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&y.ptr as *const *mut c_void).cast())?;
        op.finalize()?;
        Ok(op)
    }

    unsafe fn make_reduce_op<'a>(
        api: &'a CudnnApi,
        reduce_op: u32,
        x: &DescGuard<'a>,
        y: &DescGuard<'a>,
    ) -> Result<DescGuard<'a>, String> {
        let red = DescGuard::new(api, CUDNN_BACKEND_REDUCTION_DESCRIPTOR)?;
        let comp = CUDNN_DATA_FLOAT;
        red.set_attr(CUDNN_ATTR_REDUCTION_OPERATOR, CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, (&reduce_op as *const u32).cast())?;
        red.set_attr(CUDNN_ATTR_REDUCTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, (&comp as *const u32).cast())?;
        red.finalize()?;

        let op = DescGuard::new(api, CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR)?;
        op.set_attr(CUDNN_ATTR_OPERATION_REDUCTION_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&x.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_REDUCTION_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&y.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_REDUCTION_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&red.ptr as *const *mut c_void).cast())?;
        op.finalize()?;
        Ok(op)
    }

    unsafe fn make_reshape_op<'a>(
        api: &'a CudnnApi,
        x: &DescGuard<'a>,
        y: &DescGuard<'a>,
    ) -> Result<DescGuard<'a>, String> {
        let op = DescGuard::new(api, CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR)?;
        op.set_attr(CUDNN_ATTR_OPERATION_RESHAPE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&x.ptr as *const *mut c_void).cast())?;
        op.set_attr(CUDNN_ATTR_OPERATION_RESHAPE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, (&y.ptr as *const *mut c_void).cast())?;
        op.finalize()?;
        Ok(op)
    }

    unsafe fn build_plan_from_ops(
        api: &CudnnApi,
        handle: *mut c_void,
        ops: &[DescGuard<'_>],
    ) -> Result<CachedPlan, String> {
        let graph = DescGuard::new(api, CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR)?;
        let op_ptrs: Vec<*mut c_void> = ops.iter().map(|o| o.ptr).collect();
        graph.set_attr(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, (&handle as *const *mut c_void).cast())?;
        graph.set_attr(
            CUDNN_ATTR_OPERATIONGRAPH_OPS,
            CUDNN_TYPE_BACKEND_DESCRIPTOR,
            op_ptrs.len() as i64,
            op_ptrs.as_ptr().cast(),
        )?;
        graph.finalize()?;

        for mode in [CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_FALLBACK] {
            let heur = match DescGuard::new(api, CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR) {
                Ok(h) => h,
                Err(_) => continue,
            };
            if heur
                .set_attr(
                    CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,
                    CUDNN_TYPE_BACKEND_DESCRIPTOR,
                    1,
                    (&graph.ptr as *const *mut c_void).cast(),
                )
                .is_err()
                || heur
                    .set_attr(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, (&mode as *const u32).cast())
                    .is_err()
                || heur.finalize().is_err()
            {
                continue;
            }

            let mut count: i64 = 0;
            if (api.desc_get_attr)(
                heur.ptr,
                CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                0,
                &mut count,
                core::ptr::null_mut(),
            ) != CUDNN_STATUS_SUCCESS
                || count <= 0
            {
                continue;
            }
            let n = (count as usize).min(8);
            let mut cfgs = Vec::with_capacity(n);
            for _ in 0..n {
                cfgs.push(DescGuard::new(api, CUDNN_BACKEND_ENGINECFG_DESCRIPTOR)?);
            }
            let mut cfg_ptrs: Vec<*mut c_void> = cfgs.iter().map(|c| c.ptr).collect();
            let mut out_cnt: i64 = 0;
            if (api.desc_get_attr)(
                heur.ptr,
                CUDNN_ATTR_ENGINEHEUR_RESULTS,
                CUDNN_TYPE_BACKEND_DESCRIPTOR,
                n as i64,
                &mut out_cnt,
                cfg_ptrs.as_mut_ptr().cast(),
            ) != CUDNN_STATUS_SUCCESS
            {
                continue;
            }

            for cfg in cfgs.iter().take((out_cnt as usize).min(n)) {
                let plan = match DescGuard::new(api, CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR) {
                    Ok(p) => p,
                    Err(_) => continue,
                };
                if plan
                    .set_attr(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, (&handle as *const *mut c_void).cast())
                    .is_err()
                    || plan
                        .set_attr(
                            CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                            CUDNN_TYPE_BACKEND_DESCRIPTOR,
                            1,
                            (&cfg.ptr as *const *mut c_void).cast(),
                        )
                        .is_err()
                    || plan.finalize().is_err()
                {
                    continue;
                }
                let mut ws_size: i64 = 0;
                let mut got: i64 = 0;
                let _ = (api.desc_get_attr)(
                    plan.ptr,
                    CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                    CUDNN_TYPE_INT64,
                    1,
                    &mut got,
                    (&mut ws_size as *mut i64).cast(),
                );
                return Ok(CachedPlan {
                    plan: plan.into_raw(),
                    workspace_bytes: ws_size.max(0) as usize,
                });
            }
        }
        Err("no cuDNN 9 FMHA execution plan finalized".to_string())
    }

    unsafe fn build_fwd_plan(
        api: &CudnnApi,
        handle: *mut c_void,
        key: &PlanKey,
    ) -> Result<CachedPlan, String> {
        let (b, nh, nk, t, hd) = (
            key.b as i64,
            key.nh as i64,
            key.nk as i64,
            key.t as i64,
            key.hd as i64,
        );
        let kt_dims = [b, nk, hd, t];
        let kt_strides = [key.k_s[0], key.k_s[1], key.k_s[3], key.k_s[2]];
        let s_dims = [b, nh, t, t];
        let s_strides = [nh * t * t, t * t, t, 1];
        let st_dims = [b, nh, t, 1];
        let st_strides = [nh * t, t, 1, 1];
        let sc_dims = [1, 1, 1, 1];
        let sc_strides = [1, 1, 1, 1];

        let q_d = make_tensor_desc(api, UID_Q, key.dt, &[b, nh, t, hd], &key.q_s, false, false)?;
        let kt_d = make_tensor_desc(api, UID_K, key.dt, &kt_dims, &kt_strides, false, false)?;
        let v_d = make_tensor_desc(api, UID_V, key.dt, &[b, nk, t, hd], &key.v_s, false, false)?;
        let o_d = make_tensor_desc(api, UID_O, key.dt, &[b, nh, t, hd], &key.o_s, false, false)?;
        let stats_d = make_tensor_desc(api, UID_STATS, CUDNN_DATA_FLOAT, &st_dims, &key.lse_s, false, false)?;
        let scale_d = make_tensor_desc(api, UID_SCALE, CUDNN_DATA_FLOAT, &sc_dims, &sc_strides, false, true)?;
        let neginf_d = make_tensor_desc(api, UID_NEG_INF, CUDNN_DATA_FLOAT, &sc_dims, &sc_strides, false, true)?;

        let s_raw = make_tensor_desc(api, 100, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let s_scaled = make_tensor_desc(api, 101, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let row_idx = make_tensor_desc(api, 102, CUDNN_DATA_INT32, &s_dims, &s_strides, true, false)?;
        let col_idx = make_tensor_desc(api, 103, CUDNN_DATA_INT32, &s_dims, &s_strides, true, false)?;
        let mask_b = make_tensor_desc(api, 104, CUDNN_DATA_BOOLEAN, &s_dims, &s_strides, true, false)?;
        let s_masked = make_tensor_desc(api, 105, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let m_max = make_tensor_desc(api, 106, CUDNN_DATA_FLOAT, &st_dims, &st_strides, true, false)?;
        let s_sub = make_tensor_desc(api, 107, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let p_exp = make_tensor_desc(api, 108, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let s_sum = make_tensor_desc(api, 109, CUDNN_DATA_FLOAT, &st_dims, &st_strides, true, false)?;
        let p_prob = make_tensor_desc(api, 110, key.dt, &s_dims, &s_strides, true, false)?;
        let log_sum = make_tensor_desc(api, 111, CUDNN_DATA_FLOAT, &st_dims, &st_strides, true, false)?;

        let ops = vec![
            make_matmul_op(api, &q_d, &kt_d, &s_raw)?,
            make_pw_op(api, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, None, &s_raw, Some(&scale_d), None, &s_scaled)?,
            make_pw_op(api, CUDNN_POINTWISE_GEN_INDEX, CUDNN_DATA_INT32, Some(2), &s_scaled, None, None, &row_idx)?,
            make_pw_op(api, CUDNN_POINTWISE_GEN_INDEX, CUDNN_DATA_INT32, Some(3), &s_scaled, None, None, &col_idx)?,
            make_pw_op(api, CUDNN_POINTWISE_CMP_GE, CUDNN_DATA_INT32, None, &row_idx, Some(&col_idx), None, &mask_b)?,
            make_pw_op(api, CUDNN_POINTWISE_BINARY_SELECT, CUDNN_DATA_FLOAT, None, &s_scaled, Some(&neginf_d), Some(&mask_b), &s_masked)?,
            make_reduce_op(api, CUDNN_REDUCE_TENSOR_MAX, &s_masked, &m_max)?,
            make_pw_op(api, CUDNN_POINTWISE_SUB, CUDNN_DATA_FLOAT, None, &s_masked, Some(&m_max), None, &s_sub)?,
            make_pw_op(api, CUDNN_POINTWISE_EXP, CUDNN_DATA_FLOAT, None, &s_sub, None, None, &p_exp)?,
            make_reduce_op(api, CUDNN_REDUCE_TENSOR_ADD, &p_exp, &s_sum)?,
            make_pw_op(api, CUDNN_POINTWISE_DIV, CUDNN_DATA_FLOAT, None, &p_exp, Some(&s_sum), None, &p_prob)?,
            make_pw_op(api, CUDNN_POINTWISE_LOG, CUDNN_DATA_FLOAT, None, &s_sum, None, None, &log_sum)?,
            make_pw_op(api, CUDNN_POINTWISE_ADD, CUDNN_DATA_FLOAT, None, &m_max, Some(&log_sum), None, &stats_d)?,
            make_matmul_op(api, &p_prob, &v_d, &o_d)?,
        ];
        build_plan_from_ops(api, handle, &ops)
    }

    /// Builds a cuDNN 9 Fused Causal GQA SDPA Backward ExecutionPlan (`Q, K, V, O, dO, Stats -> dQ, dK, dV`)
    /// matching NVIDIA `cudnn-frontend` `CompositeSDPABackwardNode` (Hopper `sm_90`, Ada `sm_89`,
    /// Ampere `sm_80`, and Blackwell RTX 50-series `sm_120`):
    /// - Non-virtual FP32 `softmax_sum` (`D = sum(dO * O) * 1.0`) and `dQ_accum` workspace tensors.
    /// - Exact causal mask placement: `Q @ K^T -> * scale -> - stats -> causal_mask(-inf) -> exp`.
    /// - `CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR` for `P -> P^T`, `dS -> dS^T`, and `K^T -> K`.
    /// - Direct 4D GQA `REDUCTION_ADD([B, nh, T, hd] -> [B, nk, T, hd])` in `key.dt`.
    unsafe fn build_bwd_plan(
        api: &CudnnApi,
        handle: *mut c_void,
        key: &PlanKey,
    ) -> Result<CachedPlan, String> {
        let (b, nh, nk, t, hd) = (
            key.b as i64,
            key.nh as i64,
            key.nk as i64,
            key.t as i64,
            key.hd as i64,
        );
        let kt_dims = [b, nk, hd, t];
        let kt_strides = [key.k_s[0], key.k_s[1], key.k_s[3], key.k_s[2]];
        let vt_dims = [b, nk, hd, t];
        let vt_strides = [key.v_s[0], key.v_s[1], key.v_s[3], key.v_s[2]];
        let s_dims = [b, nh, t, t];
        let s_strides = [nh * t * t, t * t, t, 1];
        let s_strides_t = [nh * t * t, t * t, 1, t]; // transposed [B, nh, T_k, T_q]
        let stat_dims = [b, nh, t, 1];
        let stat_strides = [nh * t, t, 1, 1];
        let sc_dims = [1, 1, 1, 1];
        let sc_strides = [1, 1, 1, 1];
        let q_dims = [b, nh, t, hd];
        let k_dims = [b, nk, t, hd];
        let bhsd_q_strides = [nh * t * hd, t * hd, hd, 1];

        // Non-virtual graph inputs / outputs / workspace intermediates (each uses its EXACT tensor strides!)
        let q_d = make_tensor_desc(api, UID_Q, key.dt, &q_dims, &key.q_s, false, false)?;
        let kt_d = make_tensor_desc(api, UID_K, key.dt, &kt_dims, &kt_strides, false, false)?;
        let vt_d = make_tensor_desc(api, UID_V, key.dt, &vt_dims, &vt_strides, false, false)?;
        let o_d = make_tensor_desc(api, UID_O, key.dt, &q_dims, &key.o_s, false, false)?;
        let do_d = make_tensor_desc(api, UID_DO, key.dt, &q_dims, &key.do_s, false, false)?;
        let stats_d = make_tensor_desc(api, UID_STATS, CUDNN_DATA_FLOAT, &stat_dims, &key.lse_s, false, false)?;
        let scale_d = make_tensor_desc(api, UID_SCALE, CUDNN_DATA_FLOAT, &sc_dims, &sc_strides, false, true)?;
        let neginf_d = make_tensor_desc(api, UID_NEG_INF, CUDNN_DATA_FLOAT, &sc_dims, &sc_strides, false, true)?;
        let one_d = make_tensor_desc(api, UID_ONE, CUDNN_DATA_FLOAT, &sc_dims, &sc_strides, false, true)?;
        let softmax_sum_d = make_tensor_desc(
            api,
            UID_SOFTMAX_SUM,
            CUDNN_DATA_FLOAT,
            &stat_dims,
            &stat_strides,
            false,
            false,
        )?;
        let dq_accum_d = make_tensor_desc(
            api,
            UID_DQ_ACCUM,
            CUDNN_DATA_FLOAT,
            &q_dims,
            &bhsd_q_strides,
            false,
            false,
        )?;
        let dq_d = make_tensor_desc(api, UID_DQ, key.dt, &q_dims, &key.dq_s, false, false)?;
        let dk_d = make_tensor_desc(api, UID_DK, key.dt, &k_dims, &key.dk_s, false, false)?;
        let dv_d = make_tensor_desc(api, UID_DV, key.dt, &k_dims, &key.dv_s, false, false)?;

        // Virtual intermediate descriptors
        let mul_do_o = make_tensor_desc(api, 200, CUDNN_DATA_FLOAT, &q_dims, &bhsd_q_strides, true, false)?;
        let red_do_o = make_tensor_desc(api, 201, CUDNN_DATA_FLOAT, &stat_dims, &stat_strides, true, false)?;
        let s_raw = make_tensor_desc(api, 202, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let s_scaled = make_tensor_desc(api, 203, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let s_sub = make_tensor_desc(api, 204, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let row_idx = make_tensor_desc(api, 205, CUDNN_DATA_INT32, &s_dims, &s_strides, true, false)?;
        let col_idx = make_tensor_desc(api, 206, CUDNN_DATA_INT32, &s_dims, &s_strides, true, false)?;
        let mask_b = make_tensor_desc(api, 207, CUDNN_DATA_BOOLEAN, &s_dims, &s_strides, true, false)?;
        let s_masked = make_tensor_desc(api, 208, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let exp_s = make_tensor_desc(api, 209, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let p_t_dt = make_tensor_desc(api, 210, key.dt, &s_dims, &s_strides_t, true, false)?;
        let dp_f32 = make_tensor_desc(api, 211, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let dp_sub = make_tensor_desc(api, 212, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let ds_raw = make_tensor_desc(api, 213, CUDNN_DATA_FLOAT, &s_dims, &s_strides, true, false)?;
        let ds_scaled = make_tensor_desc(api, 214, key.dt, &s_dims, &s_strides, true, false)?;
        let ds_t_dt = make_tensor_desc(api, 215, key.dt, &s_dims, &s_strides_t, true, false)?;
        let k_untrans = make_tensor_desc(api, 216, key.dt, &k_dims, &key.k_s, true, false)?;

        let mut ops = vec![
            // 1. softmax_sum = sum(dO * O, dim=-1) * 1.0  (non-virtual FP32 workspace)
            make_pw_op(api, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, None, &do_d, Some(&o_d), None, &mul_do_o)?,
            make_reduce_op(api, CUDNN_REDUCE_TENSOR_ADD, &mul_do_o, &red_do_o)?,
            make_pw_op(api, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, None, &red_do_o, Some(&one_d), None, &softmax_sum_d)?,
            // 2. Q @ K^T -> * scale -> - stats -> causal_mask(-inf) -> exp(S) -> reshape_p -> P^T
            make_matmul_op(api, &q_d, &kt_d, &s_raw)?,
            make_pw_op(api, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, None, &s_raw, Some(&scale_d), None, &s_scaled)?,
            make_pw_op(api, CUDNN_POINTWISE_SUB, CUDNN_DATA_FLOAT, None, &s_scaled, Some(&stats_d), None, &s_sub)?,
            make_pw_op(api, CUDNN_POINTWISE_GEN_INDEX, CUDNN_DATA_INT32, Some(2), &s_sub, None, None, &row_idx)?,
            make_pw_op(api, CUDNN_POINTWISE_GEN_INDEX, CUDNN_DATA_INT32, Some(3), &s_sub, None, None, &col_idx)?,
            make_pw_op(api, CUDNN_POINTWISE_CMP_GE, CUDNN_DATA_INT32, None, &row_idx, Some(&col_idx), None, &mask_b)?,
            make_pw_op(api, CUDNN_POINTWISE_BINARY_SELECT, CUDNN_DATA_FLOAT, None, &s_sub, Some(&neginf_d), Some(&mask_b), &s_masked)?,
            make_pw_op(api, CUDNN_POINTWISE_EXP, CUDNN_DATA_FLOAT, None, &s_masked, None, None, &exp_s)?,
            make_reshape_op(api, &exp_s, &p_t_dt)?,
        ];

        // Keep optional GQA full-head descriptors alive until `build_plan_from_ops` finishes
        let mut _keep_descs: Vec<DescGuard<'_>> = Vec::new();

        // 3. dV = P^T @ dO  (with direct 4D GQA reduction when nh != nk)
        if nh == nk {
            ops.push(make_matmul_op(api, &p_t_dt, &do_d, &dv_d)?);
        } else {
            let dv_full = make_tensor_desc(api, 220, key.dt, &q_dims, &bhsd_q_strides, true, false)?;
            ops.push(make_matmul_op(api, &p_t_dt, &do_d, &dv_full)?);
            ops.push(make_reduce_op(api, CUDNN_REDUCE_TENSOR_ADD, &dv_full, &dv_d)?);
            _keep_descs.push(dv_full);
        }

        // 4. dP = dO @ V^T -> (dP - softmax_sum) * P * scale -> reshape_dS -> dS^T
        ops.push(make_matmul_op(api, &do_d, &vt_d, &dp_f32)?);
        ops.push(make_pw_op(api, CUDNN_POINTWISE_SUB, CUDNN_DATA_FLOAT, None, &dp_f32, Some(&softmax_sum_d), None, &dp_sub)?);
        ops.push(make_pw_op(api, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, None, &dp_sub, Some(&exp_s), None, &ds_raw)?);
        ops.push(make_pw_op(api, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, None, &ds_raw, Some(&scale_d), None, &ds_scaled)?);
        ops.push(make_reshape_op(api, &ds_scaled, &ds_t_dt)?);

        // 5. dK = dS^T @ Q  (with direct 4D GQA reduction when nh != nk)
        if nh == nk {
            ops.push(make_matmul_op(api, &ds_t_dt, &q_d, &dk_d)?);
        } else {
            let dk_full = make_tensor_desc(api, 221, key.dt, &q_dims, &bhsd_q_strides, true, false)?;
            ops.push(make_matmul_op(api, &ds_t_dt, &q_d, &dk_full)?);
            ops.push(make_reduce_op(api, CUDNN_REDUCE_TENSOR_ADD, &dk_full, &dk_d)?);
            _keep_descs.push(dk_full);
        }

        // 6. K = reshape(K^T) -> dQ_accum (FP32 workspace) = dS @ K -> identity -> dQ
        ops.push(make_reshape_op(api, &kt_d, &k_untrans)?);
        ops.push(make_matmul_op(api, &ds_scaled, &k_untrans, &dq_accum_d)?);
        ops.push(make_pw_op(api, CUDNN_POINTWISE_IDENTITY, CUDNN_DATA_FLOAT, None, &dq_accum_d, None, None, &dq_d)?);

        build_plan_from_ops(api, handle, &ops)
    }

    unsafe fn get_or_init_device<'a>(
        api: &CudnnApi,
        guard: &'a mut HashMap<usize, DeviceCudnnCtx>,
        dev_idx: usize,
    ) -> Result<&'a mut DeviceCudnnCtx, String> {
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
            let st = (api.cudnn_create)(&mut handle);
            if st != CUDNN_STATUS_SUCCESS {
                return Err(format!("cudnnCreate failed: {st}"));
            }
            let st = (api.cudnn_set_stream)(handle, stream);
            if st != CUDNN_STATUS_SUCCESS {
                return Err(format!("cudnnSetStream failed: {st}"));
            }
            guard.insert(
                dev_idx,
                DeviceCudnnCtx {
                    cu_ctx,
                    handle,
                    fallback_stream: stream,
                    active_stream: stream,
                    workspace_ptr: 0,
                    workspace_cap: 0,
                    plans: HashMap::new(),
                },
            );
        }
        let ctx = guard.get_mut(&dev_idx).unwrap();
        thread_local! {
            static BOUND_CUDNN_CTX: core::cell::Cell<*mut c_void> = const { core::cell::Cell::new(core::ptr::null_mut()) };
        }
        if BOUND_CUDNN_CTX.with(|c| c.get()) != ctx.cu_ctx {
            let st = (api.cu_ctx_set_current)(ctx.cu_ctx);
            if st != 0 {
                return Err(format!("cuCtxSetCurrent({dev_idx}) failed: {st}"));
            }
            BOUND_CUDNN_CTX.with(|c| c.set(ctx.cu_ctx));
        }
        Ok(ctx)
    }

    unsafe fn select_stream(
        api: &CudnnApi,
        ctx: &mut DeviceCudnnCtx,
        target_stream: *mut c_void,
    ) -> Result<(), String> {
        if ctx.active_stream != target_stream {
            if !ctx.active_stream.is_null() {
                let _ = (api.cu_stream_sync)(ctx.active_stream);
            }
            let st = (api.cudnn_set_stream)(ctx.handle, target_stream);
            if st != CUDNN_STATUS_SUCCESS {
                return Err(format!("cudnnSetStream failed: {st}"));
            }
            ctx.active_stream = target_stream;
        }
        Ok(())
    }

    unsafe fn ensure_workspace(
        api: &CudnnApi,
        ctx: &mut DeviceCudnnCtx,
        need: usize,
    ) -> Result<*mut c_void, String> {
        if need == 0 {
            return Ok(core::ptr::null_mut());
        }
        if need > ctx.workspace_cap {
            if ctx.workspace_ptr != 0 {
                if !ctx.active_stream.is_null() {
                    let _ = (api.cu_stream_sync)(ctx.active_stream);
                }
                let _ = (api.cu_mem_free)(ctx.workspace_ptr);
                ctx.workspace_ptr = 0;
                ctx.workspace_cap = 0;
            }
            let alloc = need.max(16 * 1024 * 1024);
            let mut ptr: u64 = 0;
            let st = (api.cu_mem_alloc)(&mut ptr, alloc);
            if st != 0 || ptr == 0 {
                return Err(format!("cuMemAlloc workspace({alloc}) failed: {st}"));
            }
            ctx.workspace_ptr = ptr;
            ctx.workspace_cap = alloc;
        }
        Ok(ctx.workspace_ptr as usize as *mut c_void)
    }

    fn strides_4d_from_3d(t: &CubeTensor, heads: usize) -> [i64; 4] {
        let s = t.meta.strides();
        let s0 = s[0] as i64;
        let s1 = s[1] as i64;
        let s2 = s[2] as i64;
        [(heads as i64) * s0, s0, s1, s2]
    }

    fn strides_4d_from_2d(t: &CubeTensor, heads: usize) -> [i64; 4] {
        let s = t.meta.strides();
        let s0 = s[0] as i64;
        let s1 = s[1] as i64;
        [(heads as i64) * s0, s0, s1, 1]
    }

    /// Ensures the cuDNN execution plan for `key` (with exact pitched/unpitched tensor strides)
    /// is compiled and cached before dispatching async execution on the server actor thread.
    fn ensure_plan_cached(api: &CudnnApi, dev_idx: usize, key: &PlanKey) -> Result<(), String> {
        let mut guard = api.devices.lock().unwrap();
        unsafe {
            let ctx = get_or_init_device(api, &mut guard, dev_idx)?;
            if !ctx.plans.contains_key(key) {
                let built = if key.is_bwd {
                    build_bwd_plan(api, ctx.handle, key)?
                } else {
                    build_fwd_plan(api, ctx.handle, key)?
                };
                ctx.plans.insert(*key, built);
            }
        }
        Ok(())
    }

    macro_rules! run_cuda_sdpa_res {
        ($client:expr, $handles:expr, $label:expr, $body:expr) => {{
            let _use_async = !cudnn_force_sync()
                && !matches!(
                    std::env::var("CG_NATIVE_BLAS_ASYNC").ok().as_deref().map(str::trim),
                    Some("0" | "false" | "FALSE" | "off" | "no")
                );
            if !_use_async && cudnn_force_sync() {
                cubecl::future::block_on($client.sync())
                    .map_err(|e| format!("cuda sync: {e:?}"))?;
            }
            let _label = $label;
            $client
                .with_resources_result::<CudaServer, String, _>(
                    $handles,
                    _use_async,
                    $body,
                    move |err| eprintln!("[cudnn_sdpa] async {_label} error: {err}"),
                )
                .map_err(|e| format!("{e:?}"))?
        }};
    }

    fn exec_fwd(
        dev_idx: usize,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        o: CubeTensor,
        lse: CubeTensor,
        b: usize,
        nh: usize,
        nk: usize,
        t: usize,
        hd: usize,
        scale: f32,
    ) -> Result<(), String> {
        if !is_supported_device(dev_idx) {
            return Err("device < sm_80 or cuDNN 9 unavailable".to_string());
        }
        let api = get_api().ok_or_else(|| "cuDNN 9 unavailable".to_string())?;
        let dt = cudnn_dtype(q.dtype).ok_or_else(|| format!("unsupported dtype {:?}", q.dtype))?;

        let q_c = into_contiguous(q);
        let k_c = into_contiguous(k);
        let v_c = into_contiguous(v);
        let client = q_c.client.clone();

        let q_s = strides_4d_from_3d(&q_c, nh);
        let k_s = strides_4d_from_3d(&k_c, nk);
        let v_s = strides_4d_from_3d(&v_c, nk);
        let o_s = strides_4d_from_3d(&o, nh);
        let lse_s = strides_4d_from_2d(&lse, nh);
        let key = PlanKey {
            is_bwd: false,
            b,
            nh,
            nk,
            t,
            hd,
            dt,
            q_s,
            k_s,
            v_s,
            o_s,
            do_s: o_s,
            lse_s,
            dq_s: q_s,
            dk_s: k_s,
            dv_s: v_s,
        };
        ensure_plan_cached(api, dev_idx, &key)?;
        let handles = vec![
            q_c.handle.clone(),
            k_c.handle.clone(),
            v_c.handle.clone(),
            o.handle.clone(),
            lse.handle.clone(),
        ];

        run_cuda_sdpa_res!(client, handles, "fwd", move |res: Vec<_>, async_mode: bool| {
            let [q_res, k_res, v_res, o_res, s_res]: [_; 5] =
                res.try_into().map_err(|_| "cuda sdpa fwd res len".to_string())?;
            let cubecl_stream = o_res.resource().stream;
            let use_zero_sync = !cudnn_force_sync()
                && !cubecl_stream.is_null()
                && s_res.resource().stream == cubecl_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let ctx = get_or_init_device(api, &mut guard, dev_idx)?;
                let target_stream = if use_zero_sync {
                    cubecl_stream
                } else {
                    ctx.fallback_stream
                };
                select_stream(api, ctx, target_stream)?;
                if !ctx.plans.contains_key(&key) {
                    let built = build_fwd_plan(api, ctx.handle, &key)?;
                    ctx.plans.insert(key, built);
                }
                let (plan_ptr, ws_need) = {
                    let p = ctx.plans.get(&key).unwrap();
                    (p.plan, p.workspace_bytes)
                };
                let ws_ptr = ensure_workspace(api, ctx, ws_need)?;

                let mut neg_inf: f32 = -1.0e30_f32;
                let mut scale_v: f32 = scale;
                let uids: [i64; 7] = [UID_Q, UID_K, UID_V, UID_O, UID_STATS, UID_SCALE, UID_NEG_INF];
                let ptrs: [*mut c_void; 7] = [
                    q_res.resource().ptr as usize as *mut c_void,
                    k_res.resource().ptr as usize as *mut c_void,
                    v_res.resource().ptr as usize as *mut c_void,
                    o_res.resource().ptr as usize as *mut c_void,
                    s_res.resource().ptr as usize as *mut c_void,
                    (&mut scale_v as *mut f32).cast(),
                    (&mut neg_inf as *mut f32).cast(),
                ];

                let vp = DescGuard::new(api, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)?;
                vp.set_attr(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 7, uids.as_ptr().cast())?;
                vp.set_attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 7, ptrs.as_ptr().cast())?;
                vp.set_attr(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, (&ws_ptr as *const *mut c_void).cast())?;
                vp.finalize()?;

                let st = (api.execute)(ctx.handle, plan_ptr, vp.ptr);
                if st != CUDNN_STATUS_SUCCESS {
                    return Err(format!("cudnnBackendExecute(SDPA fwd) failed: {st}"));
                }
                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(s_res);
            drop(o_res);
            drop(v_res);
            drop(k_res);
            drop(q_res);
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_bwd(
        dev_idx: usize,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        o: CubeTensor,
        do_t: CubeTensor,
        lse: CubeTensor,
        dq: CubeTensor,
        dk: CubeTensor,
        dv: CubeTensor,
        b: usize,
        nh: usize,
        nk: usize,
        t: usize,
        hd: usize,
        scale: f32,
    ) -> Result<(), String> {
        if !is_supported_device(dev_idx) {
            return Err("device < sm_80 or cuDNN 9 unavailable".to_string());
        }
        let api = get_api().ok_or_else(|| "cuDNN 9 unavailable".to_string())?;
        let dt = cudnn_dtype(q.dtype).ok_or_else(|| format!("unsupported dtype {:?}", q.dtype))?;

        let q_c = into_contiguous(q);
        let k_c = into_contiguous(k);
        let v_c = into_contiguous(v);
        let o_c = into_contiguous(o);
        let do_c = into_contiguous(do_t);
        let lse_c = into_contiguous(lse);
        let client = q_c.client.clone();

        let key = PlanKey {
            is_bwd: true,
            b,
            nh,
            nk,
            t,
            hd,
            dt,
            q_s: strides_4d_from_3d(&q_c, nh),
            k_s: strides_4d_from_3d(&k_c, nk),
            v_s: strides_4d_from_3d(&v_c, nk),
            o_s: strides_4d_from_3d(&o_c, nh),
            do_s: strides_4d_from_3d(&do_c, nh),
            lse_s: strides_4d_from_2d(&lse_c, nh),
            dq_s: strides_4d_from_3d(&dq, nh),
            dk_s: strides_4d_from_3d(&dk, nk),
            dv_s: strides_4d_from_3d(&dv, nk),
        };
        ensure_plan_cached(api, dev_idx, &key)?;
        let handles = vec![
            q_c.handle.clone(),
            k_c.handle.clone(),
            v_c.handle.clone(),
            o_c.handle.clone(),
            do_c.handle.clone(),
            lse_c.handle.clone(),
            dq.handle.clone(),
            dk.handle.clone(),
            dv.handle.clone(),
        ];

        run_cuda_sdpa_res!(client, handles, "bwd", move |res: Vec<_>, async_mode: bool| {
            let [q_res, k_res, v_res, o_res, do_res, s_res, dq_res, dk_res, dv_res]: [_; 9] =
                res.try_into().map_err(|_| "cuda sdpa bwd res len".to_string())?;
            let cubecl_stream = dq_res.resource().stream;
            let use_zero_sync = !cudnn_force_sync()
                && !cubecl_stream.is_null()
                && dk_res.resource().stream == cubecl_stream
                && dv_res.resource().stream == cubecl_stream;

            let mut guard = api.devices.lock().unwrap();
            unsafe {
                let ctx = get_or_init_device(api, &mut guard, dev_idx)?;
                let target_stream = if use_zero_sync {
                    cubecl_stream
                } else {
                    ctx.fallback_stream
                };
                select_stream(api, ctx, target_stream)?;
                if !ctx.plans.contains_key(&key) {
                    let built = build_bwd_plan(api, ctx.handle, &key)?;
                    ctx.plans.insert(key, built);
                }
                let (plan_ptr, ws_need) = {
                    let p = ctx.plans.get(&key).unwrap();
                    (p.plan, p.workspace_bytes)
                };
                // Partition single device workspace into:
                //   [0 .. plan_ws_aligned)                  -> cuDNN ExecutionPlan workspace
                //   [plan_ws_aligned .. +softmax_sum_bytes) -> non-virtual FP32 `softmax_sum`
                //   [.. +dq_accum_bytes)                    -> non-virtual FP32 `dQ_accum` (zero-filled)
                let align256 = |n: usize| (n + 255) & !255;
                let plan_ws_off = align256(ws_need);
                let softmax_sum_bytes = align256(b * nh * t * 4);
                let dq_accum_bytes = align256(b * nh * t * hd * 4);
                let total_ws_bytes = plan_ws_off + softmax_sum_bytes + dq_accum_bytes;
                let base_ws_ptr = ensure_workspace(api, ctx, total_ws_bytes)?;
                let base_ws_addr = base_ws_ptr as usize;
                let softmax_sum_addr = (base_ws_addr + plan_ws_off) as u64;
                let dq_accum_addr = (base_ws_addr + plan_ws_off + softmax_sum_bytes) as u64;
                if let Some(memset_fn) = api.cu_memset_d8_async {
                    let _ = memset_fn(dq_accum_addr, 0, b * nh * t * hd * 4, target_stream);
                }

                let mut neg_inf: f32 = -1.0e30_f32;
                let mut scale_v: f32 = scale;
                let mut one_v: f32 = 1.0_f32;
                let uids: [i64; 14] = [
                    UID_Q,
                    UID_K,
                    UID_V,
                    UID_O,
                    UID_DO,
                    UID_STATS,
                    UID_SCALE,
                    UID_NEG_INF,
                    UID_ONE,
                    UID_SOFTMAX_SUM,
                    UID_DQ_ACCUM,
                    UID_DQ,
                    UID_DK,
                    UID_DV,
                ];
                let ptrs: [*mut c_void; 14] = [
                    q_res.resource().ptr as usize as *mut c_void,
                    k_res.resource().ptr as usize as *mut c_void,
                    v_res.resource().ptr as usize as *mut c_void,
                    o_res.resource().ptr as usize as *mut c_void,
                    do_res.resource().ptr as usize as *mut c_void,
                    s_res.resource().ptr as usize as *mut c_void,
                    (&mut scale_v as *mut f32).cast(),
                    (&mut neg_inf as *mut f32).cast(),
                    (&mut one_v as *mut f32).cast(),
                    softmax_sum_addr as usize as *mut c_void,
                    dq_accum_addr as usize as *mut c_void,
                    dq_res.resource().ptr as usize as *mut c_void,
                    dk_res.resource().ptr as usize as *mut c_void,
                    dv_res.resource().ptr as usize as *mut c_void,
                ];

                let vp = DescGuard::new(api, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR)?;
                vp.set_attr(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 14, uids.as_ptr().cast())?;
                vp.set_attr(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 14, ptrs.as_ptr().cast())?;
                vp.set_attr(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, (&base_ws_ptr as *const *mut c_void).cast())?;
                vp.finalize()?;

                let st = (api.execute)(ctx.handle, plan_ptr, vp.ptr);
                if st != CUDNN_STATUS_SUCCESS {
                    return Err(format!("cudnnBackendExecute(SDPA bwd) failed: {st}"));
                }
                if !use_zero_sync {
                    let st_sync = (api.cu_stream_sync)(target_stream);
                    if st_sync != 0 && !async_mode {
                        return Err(format!("cuStreamSynchronize failed: {st_sync}"));
                    }
                }
            }
            drop(guard);
            drop(dv_res);
            drop(dk_res);
            drop(dq_res);
            drop(s_res);
            drop(do_res);
            drop(o_res);
            drop(v_res);
            drop(k_res);
            drop(q_res);
            Ok(())
        })
    }

    pub fn try_sdpa_fwd(
        q_c: BurnTensor<3>,
        k_c: BurnTensor<3>,
        v_c: BurnTensor<3>,
        nh: usize,
        nk: usize,
        scale: f32,
    ) -> Option<(BurnTensor<3>, BurnTensor<2>)> {
        let _api = get_api()?;
        let dt = q_c.dtype();
        cudnn_dtype(dt)?;
        let [b_nh, t, hd] = q_c.dims();
        let b = b_nh / nh;
        if b == 0 || b * nh != b_nh || t < 16 || hd % 8 != 0 || hd > 256 {
            return None;
        }
        // Only engage cuDNN if a previous call hasn't permanently tripped fallback on this process
        static DISABLED_BY_ERROR: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if DISABLED_BY_ERROR.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }

        let q_ft = q_c.try_into_primitive::<Cube>().ok()?;
        let k_ft = k_c.try_into_primitive::<Cube>().ok()?;
        let v_ft = v_c.try_into_primitive::<Cube>().ok()?;

        let client = q_ft.client.clone();
        // Check device eligibility before inserting CustomOp into fusion stream
        let dev_idx = match client.device() {
            cubecl::Device::Cuda(cu) if is_supported_device(cu.index) => cu.index,
            _ => return None,
        };

        // Pre-validate cuDNN ExecutionPlan on first shape BEFORE registering CustomOp so we
        // can cleanly fall back to CubeCL FlashAttention-2 if cuDNN rejects this shape/arch.
        if precheck_fwd_plan(dev_idx, b, nh, nk, t, hd, dt).is_err() {
            DISABLED_BY_ERROR.store(true, std::sync::atomic::Ordering::Relaxed);
            return None;
        }

        let stream = StreamId::current();
        let (q_ir, k_ir, v_ir) = (q_ft.into_ir(), k_ft.into_ir(), v_ft.into_ir());

        let o_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([b_nh, t, hd]), dt);
        let lse_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([b_nh, t]), DType::F32);
        let (o_id, lse_id) = (o_ir.id, lse_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_cudnn_sdpa_fwd",
            &[q_ir.clone(), k_ir.clone(), v_ir.clone()],
            &[o_ir, lse_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let q_ct = handles.get_float_tensor::<CubeBackend>(&q_ir);
                let k_ct = handles.get_float_tensor::<CubeBackend>(&k_ir);
                let v_ct = handles.get_float_tensor::<CubeBackend>(&v_ir);
                let c_client = q_ct.client.clone();
                let c_dev = q_ct.device.clone();

                let o_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([b_nh * t * hd]), dt),
                    Shape::new([b_nh, t, hd]),
                );
                let lse_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client, c_dev.clone(), Shape::new([b_nh * t]), DType::F32),
                    Shape::new([b_nh, t]),
                );
                let di = match &c_dev {
                    cubecl::Device::Cuda(cu) => cu.index,
                    _ => 0,
                };
                if let Err(e) = exec_fwd(
                    di,
                    q_ct,
                    k_ct,
                    v_ct,
                    o_ct.clone(),
                    lse_ct.clone(),
                    b,
                    nh,
                    nk,
                    t,
                    hd,
                    scale,
                ) {
                    DISABLED_BY_ERROR.store(true, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("[cudnn_sdpa] runtime execute error (disabling cuDNN SDPA): {e}");
                }
                handles.register_float_tensor::<CubeBackend>(&o_id, o_ct);
                handles.register_float_tensor::<CubeBackend>(&lse_id, lse_ct);
                Ok(())
            }),
        );

        let lse_t = BurnTensor::<2>::from_primitive::<Cube>(outputs.pop().unwrap());
        let o_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        Some((o_t, lse_t))
    }

    fn precheck_fwd_plan(
        dev_idx: usize,
        b: usize,
        nh: usize,
        nk: usize,
        t: usize,
        hd: usize,
        dt: DType,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuDNN 9 unavailable".to_string())?;
        let dt_code = cudnn_dtype(dt).ok_or_else(|| "unsupported dtype".to_string())?;
        // Check contiguous-stride plan support once per (dev_idx, b, nh, nk, t, hd, dt)
        let q_s = [(nh * t * hd) as i64, (t * hd) as i64, hd as i64, 1];
        let k_s = [(nk * t * hd) as i64, (t * hd) as i64, hd as i64, 1];
        let lse_s = [(nh * t) as i64, t as i64, 1, 1];
        let key = PlanKey {
            is_bwd: false,
            b,
            nh,
            nk,
            t,
            hd,
            dt: dt_code,
            q_s,
            k_s,
            v_s: k_s,
            o_s: q_s,
            do_s: q_s,
            lse_s,
            dq_s: q_s,
            dk_s: k_s,
            dv_s: k_s,
        };
        let mut guard = api.devices.lock().unwrap();
        unsafe {
            let ctx = get_or_init_device(api, &mut guard, dev_idx)?;
            if !ctx.plans.contains_key(&key) {
                let built = build_fwd_plan(api, ctx.handle, &key)?;
                ctx.plans.insert(key, built);
            }
        }
        Ok(())
    }

    fn precheck_bwd_plan(
        dev_idx: usize,
        b: usize,
        nh: usize,
        nk: usize,
        t: usize,
        hd: usize,
        dt: DType,
    ) -> Result<(), String> {
        let api = get_api().ok_or_else(|| "cuDNN 9 unavailable".to_string())?;
        let dt_code = cudnn_dtype(dt).ok_or_else(|| "unsupported dtype".to_string())?;
        let q_s = [(nh * t * hd) as i64, (t * hd) as i64, hd as i64, 1];
        let k_s = [(nk * t * hd) as i64, (t * hd) as i64, hd as i64, 1];
        let lse_s = [(nh * t) as i64, t as i64, 1, 1];
        let key = PlanKey {
            is_bwd: true,
            b,
            nh,
            nk,
            t,
            hd,
            dt: dt_code,
            q_s,
            k_s,
            v_s: k_s,
            o_s: q_s,
            do_s: q_s,
            lse_s,
            dq_s: q_s,
            dk_s: k_s,
            dv_s: k_s,
        };
        let mut guard = api.devices.lock().unwrap();
        unsafe {
            let ctx = get_or_init_device(api, &mut guard, dev_idx)?;
            if !ctx.plans.contains_key(&key) {
                let built = build_bwd_plan(api, ctx.handle, &key)?;
                ctx.plans.insert(key, built);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_sdpa_bwd(
        q_c: BurnTensor<3>,
        k_c: BurnTensor<3>,
        v_c: BurnTensor<3>,
        o_c: BurnTensor<3>,
        do_c: BurnTensor<3>,
        lse: BurnTensor<2>,
        nh: usize,
        nk: usize,
        scale: f32,
    ) -> Option<(BurnTensor<3>, BurnTensor<3>, BurnTensor<3>)> {
        let _api = get_api()?;
        let dt = q_c.dtype();
        cudnn_dtype(dt)?;
        let [b_nh, t, hd] = q_c.dims();
        let [b_nk, _, _] = k_c.dims();
        let b = b_nh / nh;
        if b == 0 || b * nh != b_nh || b * nk != b_nk || t < 16 || hd % 8 != 0 || hd > 256 {
            return None;
        }
        static BWD_DISABLED_BY_ERROR: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if BWD_DISABLED_BY_ERROR.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }

        let dev_burn = q_c.device();
        let q_ft = q_c.try_into_primitive::<Cube>().ok()?;
        let k_ft = k_c.try_into_primitive::<Cube>().ok()?;
        let v_ft = v_c.try_into_primitive::<Cube>().ok()?;
        let o_ft = o_c.try_into_primitive::<Cube>().ok()?;
        let do_ft = do_c.try_into_primitive::<Cube>().ok()?;
        let lse_ft = lse.try_into_primitive::<Cube>().ok()?;

        let client = q_ft.client.clone();
        let dev_idx = match client.device() {
            cubecl::Device::Cuda(cu) if is_supported_device(cu.index) => cu.index,
            _ => return None,
        };

        if precheck_bwd_plan(dev_idx, b, nh, nk, t, hd, dt).is_err() {
            BWD_DISABLED_BY_ERROR.store(true, std::sync::atomic::Ordering::Relaxed);
            return None;
        }

        // One-shot ~1 ms numerical parity guard on first backward invocation (verifies finite
        // non-corrupted dQ/dK/dV against exact FP32 CPU causal GQA attention on hd=96!).
        static BWD_SELFCHECK_OK: OnceLock<bool> = OnceLock::new();
        let sc_ok = *BWD_SELFCHECK_OK.get_or_init(|| {
            run_bwd_numeric_selfcheck(&dev_burn, dev_idx, dt)
        });
        if !sc_ok {
            BWD_DISABLED_BY_ERROR.store(true, std::sync::atomic::Ordering::Relaxed);
            return None;
        }

        let stream = StreamId::current();
        let (q_ir, k_ir, v_ir, o_ir, do_ir, lse_ir) = (
            q_ft.into_ir(),
            k_ft.into_ir(),
            v_ft.into_ir(),
            o_ft.into_ir(),
            do_ft.into_ir(),
            lse_ft.into_ir(),
        );

        let dq_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([b_nh, t, hd]), dt);
        let dk_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([b_nk, t, hd]), dt);
        let dv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([b_nk, t, hd]), dt);
        let (dq_id, dk_id, dv_id) = (dq_ir.id, dk_ir.id, dv_ir.id);

        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_cudnn_sdpa_bwd",
            &[
                q_ir.clone(),
                k_ir.clone(),
                v_ir.clone(),
                o_ir.clone(),
                do_ir.clone(),
                lse_ir.clone(),
            ],
            &[dq_ir, dk_ir, dv_ir],
        ));

        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let q_ct = handles.get_float_tensor::<CubeBackend>(&q_ir);
                let k_ct = handles.get_float_tensor::<CubeBackend>(&k_ir);
                let v_ct = handles.get_float_tensor::<CubeBackend>(&v_ir);
                let o_ct = handles.get_float_tensor::<CubeBackend>(&o_ir);
                let do_ct = handles.get_float_tensor::<CubeBackend>(&do_ir);
                let lse_ct = handles.get_float_tensor::<CubeBackend>(&lse_ir);
                let c_client = q_ct.client.clone();
                let c_dev = q_ct.device.clone();

                let dq_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([b_nh * t * hd]), dt),
                    Shape::new([b_nh, t, hd]),
                );
                let dk_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([b_nk * t * hd]), dt),
                    Shape::new([b_nk, t, hd]),
                );
                let dv_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client, c_dev.clone(), Shape::new([b_nk * t * hd]), dt),
                    Shape::new([b_nk, t, hd]),
                );
                let di = match &c_dev {
                    cubecl::Device::Cuda(cu) => cu.index,
                    _ => 0,
                };
                if let Err(e) = exec_bwd(
                    di,
                    q_ct,
                    k_ct,
                    v_ct,
                    o_ct,
                    do_ct,
                    lse_ct,
                    dq_ct.clone(),
                    dk_ct.clone(),
                    dv_ct.clone(),
                    b,
                    nh,
                    nk,
                    t,
                    hd,
                    scale,
                ) {
                    BWD_DISABLED_BY_ERROR.store(true, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("[cudnn_sdpa] runtime bwd execute error (disabling cuDNN SDPA bwd): {e}");
                }
                handles.register_float_tensor::<CubeBackend>(&dq_id, dq_ct);
                handles.register_float_tensor::<CubeBackend>(&dk_id, dk_ct);
                handles.register_float_tensor::<CubeBackend>(&dv_id, dv_ct);
                Ok(())
            }),
        );

        let dv_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dk_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        let dq_t = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap());
        Some((dq_t, dk_t, dv_t))
    }

    /// Runs a 1-shot numerical sanity check (`B=1, nh=4, nk=2, T=64, hd=96`) verifying cuDNN 9
    /// SDPA backward matches exact FP32 CPU causal GQA attention (zero NaN/Inf, `rel_l2 < 0.05`).
    fn run_bwd_numeric_selfcheck(
        dev: &burn::tensor::Device,
        dev_idx: usize,
        dt: DType,
    ) -> bool {
        let (b, nh, nk, t, hd) = (1usize, 4usize, 2usize, 64usize, 96usize);
        let group = nh / nk;
        let scale = (hd as f32).sqrt().recip();
        if precheck_fwd_plan(dev_idx, b, nh, nk, t, hd, dt).is_err()
            || precheck_bwd_plan(dev_idx, b, nh, nk, t, hd, dt).is_err()
        {
            return false;
        }

        let q_cpu: Vec<f32> = (0..nh * t * hd).map(|i| (((i * 29 + 3) % 499) as f32 / 499.0 - 0.5) * 0.5).collect();
        let k_cpu: Vec<f32> = (0..nk * t * hd).map(|i| (((i * 43 + 7) % 491) as f32 / 491.0 - 0.5) * 0.5).collect();
        let v_cpu: Vec<f32> = (0..nk * t * hd).map(|i| (((i * 61 + 11) % 487) as f32 / 487.0 - 0.5) * 0.5).collect();
        let do_cpu: Vec<f32> = (0..nh * t * hd).map(|i| (((i * 71 + 13) % 479) as f32 / 479.0 - 0.5) * 0.2).collect();

        // Exact FP32 CPU causal GQA reference
        let mut ref_dq = vec![0.0_f32; nh * t * hd];
        let mut ref_dk = vec![0.0_f32; nk * t * hd];
        let mut ref_dv = vec![0.0_f32; nk * t * hd];
        let mut probs = vec![0.0_f32; t * t];
        let mut o_row = vec![0.0_f32; hd];
        for h in 0..nh {
            let kh = h / group;
            for i in 0..t {
                let mut m = f32::NEG_INFINITY;
                for j in 0..=i {
                    let mut dot = 0.0_f32;
                    for d in 0..hd {
                        dot += q_cpu[(h * t + i) * hd + d] * k_cpu[(kh * t + j) * hd + d];
                    }
                    let s = dot * scale;
                    probs[i * t + j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0_f32;
                for j in 0..=i {
                    let e = (probs[i * t + j] - m).exp();
                    probs[i * t + j] = e;
                    sum += e;
                }
                for j in 0..=i {
                    probs[i * t + j] /= sum;
                }
                for j in (i + 1)..t {
                    probs[i * t + j] = 0.0;
                }
                o_row.fill(0.0);
                for j in 0..=i {
                    let p = probs[i * t + j];
                    for d in 0..hd {
                        o_row[d] += p * v_cpu[(kh * t + j) * hd + d];
                    }
                }
                let mut d_val = 0.0_f32;
                for d in 0..hd {
                    d_val += do_cpu[(h * t + i) * hd + d] * o_row[d];
                }
                for j in 0..=i {
                    let p = probs[i * t + j];
                    let mut dp = 0.0_f32;
                    for d in 0..hd {
                        dp += do_cpu[(h * t + i) * hd + d] * v_cpu[(kh * t + j) * hd + d];
                        ref_dv[(kh * t + j) * hd + d] += p * do_cpu[(h * t + i) * hd + d];
                    }
                    let ds = p * (dp - d_val) * scale;
                    for d in 0..hd {
                        ref_dq[(h * t + i) * hd + d] += ds * k_cpu[(kh * t + j) * hd + d];
                        ref_dk[(kh * t + j) * hd + d] += ds * q_cpu[(h * t + i) * hd + d];
                    }
                }
            }
        }

        let up3 = |v: &[f32], shape: [usize; 3]| {
            BurnTensor::<1>::from_data(TensorData::new(v.to_vec(), [v.len()]), (dev, DType::F32))
                .cast(dt)
                .reshape(shape)
        };
        let q_g = up3(&q_cpu, [nh, t, hd]);
        let k_g = up3(&k_cpu, [nk, t, hd]);
        let v_g = up3(&v_cpu, [nk, t, hd]);
        let do_g = up3(&do_cpu, [nh, t, hd]);

        let Some((o_g, lse_g)) = try_sdpa_fwd(q_g.clone(), k_g.clone(), v_g.clone(), nh, nk, scale) else {
            return false;
        };

        // Run raw backward directly without recursing into `BWD_SELFCHECK_OK`
        let (Ok(q_ft), Ok(k_ft), Ok(v_ft), Ok(o_ft), Ok(do_ft), Ok(lse_ft)) = (
            q_g.try_into_primitive::<Cube>(),
            k_g.try_into_primitive::<Cube>(),
            v_g.try_into_primitive::<Cube>(),
            o_g.try_into_primitive::<Cube>(),
            do_g.try_into_primitive::<Cube>(),
            lse_g.try_into_primitive::<Cube>(),
        ) else {
            return false;
        };
        let client = q_ft.client.clone();
        let stream = StreamId::current();
        let (q_ir, k_ir, v_ir, o_ir, do_ir, lse_ir) = (
            q_ft.into_ir(),
            k_ft.into_ir(),
            v_ft.into_ir(),
            o_ft.into_ir(),
            do_ft.into_ir(),
            lse_ft.into_ir(),
        );
        let dq_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([nh, t, hd]), dt);
        let dk_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([nk, t, hd]), dt);
        let dv_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([nk, t, hd]), dt);
        let (dq_id, dk_id, dv_id) = (dq_ir.id, dk_ir.id, dv_ir.id);
        let op_ir = OperationIr::Custom(CustomOpIr::new(
            "cg_cudnn_sdpa_bwd_selfcheck",
            &[q_ir.clone(), k_ir.clone(), v_ir.clone(), o_ir.clone(), do_ir.clone(), lse_ir.clone()],
            &[dq_ir, dk_ir, dv_ir],
        ));
        let exec_ok = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let exec_ok_c = exec_ok.clone();
        let mut outputs = client.register(
            stream,
            op_ir,
            OperationFn(move |handles: &mut CubeHandleContainer| {
                let q_ct = handles.get_float_tensor::<CubeBackend>(&q_ir);
                let k_ct = handles.get_float_tensor::<CubeBackend>(&k_ir);
                let v_ct = handles.get_float_tensor::<CubeBackend>(&v_ir);
                let o_ct = handles.get_float_tensor::<CubeBackend>(&o_ir);
                let do_ct = handles.get_float_tensor::<CubeBackend>(&do_ir);
                let lse_ct = handles.get_float_tensor::<CubeBackend>(&lse_ir);
                let c_client = q_ct.client.clone();
                let c_dev = q_ct.device.clone();
                let dq_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([nh * t * hd]), dt),
                    Shape::new([nh, t, hd]),
                );
                let dk_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client.clone(), c_dev.clone(), Shape::new([nk * t * hd]), dt),
                    Shape::new([nk, t, hd]),
                );
                let dv_ct = CubeBackend::float_reshape(
                    empty_device_dtype(c_client, c_dev.clone(), Shape::new([nk * t * hd]), dt),
                    Shape::new([nk, t, hd]),
                );
                if exec_bwd(
                    dev_idx,
                    q_ct,
                    k_ct,
                    v_ct,
                    o_ct,
                    do_ct,
                    lse_ct,
                    dq_ct.clone(),
                    dk_ct.clone(),
                    dv_ct.clone(),
                    b,
                    nh,
                    nk,
                    t,
                    hd,
                    scale,
                )
                .is_err()
                {
                    exec_ok_c.store(false, std::sync::atomic::Ordering::Relaxed);
                }
                handles.register_float_tensor::<CubeBackend>(&dq_id, dq_ct);
                handles.register_float_tensor::<CubeBackend>(&dk_id, dk_ct);
                handles.register_float_tensor::<CubeBackend>(&dv_id, dv_ct);
                Ok(())
            }),
        );
        let dv_v: Vec<f32> = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap())
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        let dk_v: Vec<f32> = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap())
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        let dq_v: Vec<f32> = BurnTensor::<3>::from_primitive::<Cube>(outputs.pop().unwrap())
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        if !exec_ok.load(std::sync::atomic::Ordering::Relaxed)
            || dq_v.len() != ref_dq.len()
            || dk_v.len() != ref_dk.len()
            || dv_v.len() != ref_dv.len()
        {
            return false;
        }
        let check = |got: &[f32], exp: &[f32]| -> (f64, usize) {
            let mut nf = 0usize;
            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for (&g, &e) in got.iter().zip(exp.iter()) {
                if !g.is_finite() {
                    nf += 1;
                } else {
                    let d = (g - e) as f64;
                    err2 += d * d;
                }
                ref2 += (e as f64) * (e as f64);
            }
            ((err2.sqrt()) / ref2.sqrt().max(1e-12), nf)
        };
        let (rel_dq, nf_q) = check(&dq_v, &ref_dq);
        let (rel_dk, nf_k) = check(&dk_v, &ref_dk);
        let (rel_dv, nf_v) = check(&dv_v, &ref_dv);
        let ok = nf_q == 0 && nf_k == 0 && nf_v == 0 && rel_dq < 0.05 && rel_dk < 0.05 && rel_dv < 0.05;
        if !ok {
            eprintln!(
                "[cudnn_sdpa] bwd self-check FAILED (rel_dq={rel_dq:.3e} nf={nf_q}, rel_dk={rel_dk:.3e} nf={nf_k}, rel_dv={rel_dv:.3e} nf={nf_v}) -> falling back to CubeCL FlashAttention-2 bwd"
            );
        }
        ok
    }
}

/// Returns `true` if cuDNN 9 Fused SDPA is available and supported on CUDA device `dev_idx` (`sm >= 8.0`).
#[inline]
pub fn cudnn_sdpa_available(dev_idx: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        imp::is_supported_device(dev_idx)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev_idx;
        false
    }
}

/// Returns the loaded cuDNN version integer (e.g. `90800` for cuDNN 9.8.0), if available.
#[inline]
pub fn cudnn_version() -> Option<usize> {
    #[cfg(feature = "cuda")]
    {
        imp::cudnn_version()
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// Attempts cuDNN 9 Fused Causal GQA SDPA Forward (`O [B*nh, T, H]` in `compute_dtype`, `LSE [B*nh, T]` f32).
/// Returns `None` on non-CUDA backends, `sm < 8.0` (GTX 10/16/RTX 20), FP32, `CROWDGPT_ATTN=cubecl`,
/// or missing cuDNN 9 — caller transparently executes Zero-Copy GQA CubeCL FlashAttention-2.
#[inline]
pub fn try_cudnn_sdpa_fwd(
    q_c: BurnTensor<3>,
    k_c: BurnTensor<3>,
    v_c: BurnTensor<3>,
    nh: usize,
    nk: usize,
    scale: f32,
) -> Option<(BurnTensor<3>, BurnTensor<2>)> {
    #[cfg(feature = "cuda")]
    {
        imp::try_sdpa_fwd(q_c, k_c, v_c, nh, nk, scale)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q_c, k_c, v_c, nh, nk, scale);
        None
    }
}

/// Attempts cuDNN 9 Fused Causal GQA SDPA Backward (`dQ [B*nh, T, H], dK [B*nk, T, H], dV [B*nk, T, H]`
/// in `compute_dtype`). Returns `None` on non-CUDA backends, `sm < 8.0`, FP32, `CROWDGPT_ATTN=cubecl`,
/// or missing cuDNN 9 — caller transparently executes Zero-Copy GQA CubeCL FlashAttention-2 Backward.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn try_cudnn_sdpa_bwd(
    q_c: BurnTensor<3>,
    k_c: BurnTensor<3>,
    v_c: BurnTensor<3>,
    o_c: BurnTensor<3>,
    do_c: BurnTensor<3>,
    lse: BurnTensor<2>,
    nh: usize,
    nk: usize,
    scale: f32,
) -> Option<(BurnTensor<3>, BurnTensor<3>, BurnTensor<3>)> {
    #[cfg(feature = "cuda")]
    {
        imp::try_sdpa_bwd(q_c, k_c, v_c, o_c, do_c, lse, nh, nk, scale)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q_c, k_c, v_c, o_c, do_c, lse, nh, nk, scale);
        None
    }
}
