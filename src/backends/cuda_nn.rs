// OchreML CUDA Neural Network Backend (cuBLAS + sm_50 Runtime PTX) (*≧ω≦*)
// Dynamic libcublas loading (cublasSgemm_v2, cublasSgemmStridedBatched, cublasGemmEx for BF16/F16)
// plus universal sm_50 runtime PTX kernels for N8/N9/N10 and persistent VRAM workspace cache.

use crate::backends::cuda::{
    CUDA_SUCCESS, CuContext, CuDevicePtr, CuResult, CudaDriver, get_driver,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::dtype::{DType, TensorStorage};
use crate::nn::quant::QuantType;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::{Arc, Mutex, OnceLock};

type CublasStatus = i32;
type CublasHandle = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;

const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;

// cudaDataType_t & cublasComputeType_t ABI constants
const CUDA_R_32F: i32 = 0;
const CUDA_R_16F: i32 = 2;
const CUDA_R_16BF: i32 = 14;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: i32 = 99;
const CUBLAS_TF32_TENSOR_OP_MATH: i32 = 3;

const DEFAULT_NN_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const MIN_CUDA_NN_ELEMENTS: usize = 16_384;
const MIN_CUDA_GEMM_OPS: usize = 131_072;

type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;

type FnCublasCreate = unsafe extern "C" fn(*mut CublasHandle) -> CublasStatus;
type FnCublasDestroy = unsafe extern "C" fn(CublasHandle) -> CublasStatus;
type FnCublasSetMathMode = unsafe extern "C" fn(CublasHandle, i32) -> CublasStatus;
type FnCublasSgemm = unsafe extern "C" fn(
    CublasHandle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    CuDevicePtr,
    i32,
    CuDevicePtr,
    i32,
    *const f32,
    CuDevicePtr,
    i32,
) -> CublasStatus;
type FnCublasSgemmStridedBatched = unsafe extern "C" fn(
    CublasHandle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    CuDevicePtr,
    i32,
    i64,
    CuDevicePtr,
    i32,
    i64,
    *const f32,
    CuDevicePtr,
    i32,
    i64,
    i32,
) -> CublasStatus;
type FnCublasGemmEx = unsafe extern "C" fn(
    CublasHandle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    CuDevicePtr,
    i32,
    i32,
    CuDevicePtr,
    i32,
    i32,
    *const f32,
    CuDevicePtr,
    i32,
    i32,
    i32,
    i32,
) -> CublasStatus;
type FnCublasGemmStridedBatchedEx = unsafe extern "C" fn(
    CublasHandle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    CuDevicePtr,
    i32,
    i32,
    i64,
    CuDevicePtr,
    i32,
    i32,
    i64,
    *const f32,
    CuDevicePtr,
    i32,
    i32,
    i64,
    i32,
    i32,
    i32,
) -> CublasStatus;

/// Persistent VRAM workspace cache for NN forward/backward tensors.
pub struct CudaNnWorkspace {
    ptr: CuDevicePtr,
    byte_len: usize,
    ctx: CuContext,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

// SAFETY: Access is serialized per CUDA context through a Mutex in CudaNnRuntime.
unsafe impl Send for CudaNnWorkspace {}
// SAFETY: Guarded by Mutex.
unsafe impl Sync for CudaNnWorkspace {}

impl Drop for CudaNnWorkspace {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Bind owning CUDA context before releasing persistent device buffer.
            unsafe {
                let _ = (self.cu_ctx_set_current)(self.ctx);
                let _ = (self.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
            self.byte_len = 0;
        }
    }
}

#[inline]
fn align256(bytes: usize) -> usize {
    (bytes + 255) & !255
}

impl CudaNnWorkspace {
    fn new(driver: &CudaDriver, ctx: CuContext) -> Self {
        Self {
            ptr: 0,
            byte_len: 0,
            ctx,
            cu_ctx_set_current: driver.cu_ctx_set_current,
            cu_mem_free: driver.cu_mem_free,
        }
    }

    pub(crate) fn ensure_bytes(
        &mut self,
        driver: &CudaDriver,
        required: usize,
    ) -> OchreResult<CuDevicePtr> {
        let needed = align256(required.max(256));
        if self.ptr != 0 && self.byte_len >= needed {
            return Ok(self.ptr);
        }
        let alloc_bytes = needed.max(DEFAULT_NN_WORKSPACE_BYTES);
        let mut new_ptr: CuDevicePtr = 0;
        // SAFETY: Context is bound by caller; `new_ptr` receives device allocation.
        let rc = unsafe { (driver.cu_mem_alloc)(&mut new_ptr, alloc_bytes) };
        if rc != CUDA_SUCCESS || new_ptr == 0 {
            return Err(OchreError::DeviceError(format!(
                "CUDA NN cuMemAlloc({alloc_bytes}) failed with code {rc} (´；ω；`)"
            )));
        }
        if self.ptr != 0 {
            // SAFETY: Old buffer is idle because context execution is serialized by mutex.
            unsafe {
                let _ = (driver.cu_mem_free)(self.ptr);
            }
        }
        self.ptr = new_ptr;
        self.byte_len = alloc_bytes;
        Ok(self.ptr)
    }
}

const VRAM_POOL_MIN_BYTES: usize = 256;
const VRAM_POOL_POW2_MAX_BYTES: usize = 16 * 1024 * 1024;
const VRAM_POOL_LARGE_ALIGN_BYTES: usize = 1024 * 1024;
const VRAM_POOL_MAX_CACHED_BYTES: usize = 512 * 1024 * 1024;
const VRAM_POOL_MAX_BUFS_PER_BUCKET: usize = 32;

/// Rounds a VRAM allocation size up to its slab pool bucket size:
/// clamped to at least 256 B, next power of two up to 16 MiB, and 1 MiB-aligned above 16 MiB.
#[inline]
pub(crate) fn pool_bucket_size(byte_len: usize) -> usize {
    let clamped = byte_len.max(VRAM_POOL_MIN_BYTES);
    if clamped <= VRAM_POOL_POW2_MAX_BYTES {
        clamped.next_power_of_two()
    } else {
        let align = VRAM_POOL_LARGE_ALIGN_BYTES;
        clamped.saturating_add(align - 1) & !(align - 1)
    }
}

struct VramPool {
    ctx: CuContext,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    buckets: HashMap<usize, Vec<CuDevicePtr>>,
    cached_bytes: usize,
    max_cached_bytes: usize,
}

// SAFETY: Serialized via Arc<Mutex<VramPool>> and binds `self.ctx` before releasing device pointers.
unsafe impl Send for VramPool {}
// SAFETY: Guarded by Mutex.
unsafe impl Sync for VramPool {}

impl VramPool {
    fn new(driver: &CudaDriver, ctx: CuContext) -> Self {
        Self {
            ctx,
            cu_ctx_set_current: driver.cu_ctx_set_current,
            cu_mem_free: driver.cu_mem_free,
            buckets: HashMap::new(),
            cached_bytes: 0,
            max_cached_bytes: VRAM_POOL_MAX_CACHED_BYTES,
        }
    }

    fn pop(&mut self, bucket_len: usize) -> Option<CuDevicePtr> {
        let ptr = self.buckets.get_mut(&bucket_len)?.pop()?;
        self.cached_bytes = self.cached_bytes.saturating_sub(bucket_len);
        Some(ptr)
    }

    fn recycle(&mut self, bucket_len: usize, ptr: CuDevicePtr) {
        if ptr == 0 {
            return;
        }
        let under_bucket_cap =
            self.buckets.get(&bucket_len).map_or(0, Vec::len) < VRAM_POOL_MAX_BUFS_PER_BUCKET;
        if under_bucket_cap && self.cached_bytes.saturating_add(bucket_len) <= self.max_cached_bytes
        {
            self.buckets.entry(bucket_len).or_default().push(ptr);
            self.cached_bytes += bucket_len;
        } else {
            // SAFETY: Bind owning CUDA context before freeing evicted device buffer.
            unsafe {
                let _ = (self.cu_ctx_set_current)(self.ctx);
                let _ = (self.cu_mem_free)(ptr);
            }
        }
    }

    fn drain_all(&mut self) {
        if self.buckets.is_empty() {
            return;
        }
        // SAFETY: Bind owning CUDA context once before releasing all remaining pooled buffers.
        unsafe {
            let _ = (self.cu_ctx_set_current)(self.ctx);
            for (_, ptrs) in self.buckets.drain() {
                for ptr in ptrs {
                    if ptr != 0 {
                        let _ = (self.cu_mem_free)(ptr);
                    }
                }
            }
        }
        self.cached_bytes = 0;
    }
}

impl Drop for VramPool {
    fn drop(&mut self) {
        self.drain_all();
    }
}

struct NnPtxFuncs {
    _module: CuModule,
    gelu: CuFunction,
    gelu_bwd: CuFunction,
    silu: CuFunction,
    silu_bwd: CuFunction,
    row_layernorm: CuFunction,
    row_rmsnorm: CuFunction,
    causal_mask: CuFunction,
    cross_entropy_grad: CuFunction,
    adamw_step: CuFunction,
    im2col: CuFunction,
    col2im: CuFunction,
    im2col_3d: CuFunction,
    col2im_3d: CuFunction,
    nhwc_to_nchw_bias_3d: CuFunction,
    nchw_to_nhwc_3d: CuFunction,
    max_pool2d: CuFunction,
    avg_pool2d: CuFunction,
    // VRAM-resident training & inference kernels
    fill_f32: CuFunction,
    copy_f32: CuFunction,
    add_inplace_f32: CuFunction,
    mul_f32: CuFunction,
    f32_to_bf16: CuFunction,
    gather_rows_f32: CuFunction,
    gather_u64: CuFunction,
    add_bias_row_f32: CuFunction,
    sum_rows_f32: CuFunction,
    act_fwd_f32: CuFunction,
    act_bwd_f32: CuFunction,
    mse_grad_f32: CuFunction,
    reduce_sum_add_f32: CuFunction,
    reduce_sum_sq_add_f32: CuFunction,
    clip_scale_f32: CuFunction,
    sgd_step_f32: CuFunction,
    adam_step_f32: CuFunction,
    nhwc_to_nchw_bias_f32: CuFunction,
    nchw_to_nhwc_f32: CuFunction,
    sum_nchw_channel_f32: CuFunction,
    bn2d_fwd_train_f32: CuFunction,
    bn2d_fwd_eval_f32: CuFunction,
    bn2d_bwd_f32: CuFunction,
    max_pool2d_bwd_f32: CuFunction,
    global_avg_pool2d_fwd_f32: CuFunction,
    global_avg_pool2d_bwd_f32: CuFunction,
    row_layernorm_bwd_dx_f32: CuFunction,
    row_layernorm_bwd_dgb_f32: CuFunction,
    row_rmsnorm_bwd_dx_f32: CuFunction,
    row_rmsnorm_bwd_dg_f32: CuFunction,
    dropout_fwd_f32: CuFunction,
    // Wave 1: RNN/GRU/LSTM fused step kernels & Transformer VRAM kernels
    rnn_step_fwd_f32: CuFunction,
    rnn_step_bwd_f32: CuFunction,
    gru_step_fwd_f32: CuFunction,
    gru_step_bwd_f32: CuFunction,
    lstm_step_fwd_f32: CuFunction,
    lstm_step_bwd_f32: CuFunction,
    // Persistent full-sequence recurrence kernels (H <= 256, 1 launch for all seq_len steps)
    transpose_2d_f32: CuFunction,
    rnn_seq_fwd_f32: CuFunction,
    rnn_seq_bwd_f32: CuFunction,
    gru_seq_fwd_f32: CuFunction,
    gru_seq_bwd_f32: CuFunction,
    lstm_seq_fwd_f32: CuFunction,
    lstm_seq_bwd_f32: CuFunction,
    // Cooperative persistent shared-memory-pinned W_hh forward kernels (H <= 128, 1 launch, 0 L2 reload)
    gru_coop_fwd_f32: CuFunction,
    lstm_coop_fwd_f32: CuFunction,
    rope_fwd_bwd_f32: CuFunction,
    swiglu_fwd_f32: CuFunction,
    swiglu_bwd_f32: CuFunction,
    flash_sdpa_fwd_f32: CuFunction,
    flash_sdpa_bwd_dq_f32: CuFunction,
    flash_sdpa_bwd_dkv_f32: CuFunction,
    sdpa_causal_softmax_f32: CuFunction,
    sdpa_bwd_ds_f32: CuFunction,
    embedding_scatter_add_f32: CuFunction,
    bshd_to_bhsd_f32: CuFunction,
    bhsd_to_bshd_f32: CuFunction,
    quant_matvec_bf16: CuFunction,
    quant_matvec_f16: CuFunction,
    quant_matvec_q8_0: CuFunction,
    quant_matvec_q4_0: CuFunction,
    f32_to_f16: CuFunction,
    quant_matvec_nf4: CuFunction,
    quant_matvec_q4_k: CuFunction,
    quant_dequant_nf4: CuFunction,
    quant_dequant_q4_0: CuFunction,
    quant_dequant_q8_0: CuFunction,
    quant_dequant_bf16: CuFunction,
    quant_dequant_f16: CuFunction,
    quant_dequant_q4_k: CuFunction,
    adamw8bit_step: CuFunction,
    embedding_bag_fwd_f32: CuFunction,
    embedding_bag_bwd_f32: CuFunction,
    routed_linear_fwd_f32: CuFunction,
    routed_linear_bwd_dx_f32: CuFunction,
    routed_linear_bwd_dw_f32: CuFunction,
    routed_linear_bwd_db_f32: CuFunction,
    bce_with_logits_grad_f32: CuFunction,
    muon_momentum_f32: CuFunction,
    muon_norm_scale_f32: CuFunction,
    muon_poly_b_f32: CuFunction,
    muon_apply_f32: CuFunction,
    cross_entropy_grad_block: CuFunction,
    row_rmsnorm_block: CuFunction,
    row_rmsnorm_bwd_dx_block: CuFunction,
    f32_to_bf16_vec4: CuFunction,
    row_rmsnorm_bwd_dg_2d: CuFunction,
    sdpa_causal_softmax_bf16: CuFunction,
    sdpa_bwd_ds_bf16: CuFunction,
}

const VRAM_WEIGHT_CACHE_MAX_ENTRIES: usize = 8192;
const VRAM_WEIGHT_CACHE_MIN_BYTES: usize = 512 * 1024 * 1024;
const VRAM_WEIGHT_CACHE_DEFAULT_BYTES: usize = 2 * 1024 * 1024 * 1024;
const VRAM_WEIGHT_CACHE_MAX_CAP_BYTES: usize = 64 * 1024 * 1024 * 1024;
const SEQ_PERSISTENT_MAX_H: usize = 256;

/// Computes the dynamic VRAM weight cache budget (bytes) from an optional `OCHREML_VRAM_CACHE_MB`
/// override or `75%` of free device VRAM, clamped to `[512 MiB, 64 GiB]` (＾▽＾).
pub(crate) fn compute_vram_weight_cache_limit(
    vram_free_total: Option<(usize, usize)>,
    env_override_mb: Option<usize>,
) -> usize {
    if let Some(mb) = env_override_mb
        && mb > 0
    {
        return mb
            .saturating_mul(1024 * 1024)
            .clamp(VRAM_WEIGHT_CACHE_MIN_BYTES, VRAM_WEIGHT_CACHE_MAX_CAP_BYTES);
    }
    if let Some((free_bytes, _total_bytes)) = vram_free_total
        && free_bytes > 0
    {
        let budget = (free_bytes / 4).saturating_mul(3);
        return budget.clamp(VRAM_WEIGHT_CACHE_MIN_BYTES, VRAM_WEIGHT_CACHE_MAX_CAP_BYTES);
    }
    VRAM_WEIGHT_CACHE_DEFAULT_BYTES
}

/// Returns `true` when `QuantType` has a native CUDA PTX dequantization kernel to FP32.
#[inline]
pub fn supports_cuda_quant_dequant(qtype: QuantType) -> bool {
    matches!(
        qtype,
        QuantType::F32
            | QuantType::BF16
            | QuantType::F16
            | QuantType::Q8_0
            | QuantType::Q4_0
            | QuantType::NF4
            | QuantType::Q4_K
    )
}

/// 1D persistent CTA tiling (`b_tile = 1`) maximizes active SM count (`grid = batch` CTAs)
/// for small `W_hh` (`<= 64 KB`, e.g. `RNN` up to `h = 128`).
#[inline]
fn seq_b_tile(_batch: usize, _h: usize) -> usize {
    1
}

/// Persistent single-CTA-per-batch PTX is fastest when `W_hh` (`gate_mult * h * h * 4` bytes)
/// fits in SM L1/Tex cache (`<= 64 KB`, e.g. `RNN` up to `h = 128` or small `GRU`/`LSTM` with
/// `h <= 64`) or when `batch <= 4`. For larger `W_hh` (`> 64 KB`, e.g. `GRU`/`LSTM` at
/// `h >= 96, batch >= 8`), per-step cuBLAS `sgemm_dev` (accelerated by CUDA Graph replay in
/// multi-step training) reuses `W_hh` across the full batch with 32x less L2 traffic.
#[inline]
fn use_persistent_seq(gate_mult: usize, batch: usize, h: usize) -> bool {
    if h == 0 || h > SEQ_PERSISTENT_MAX_H {
        return false;
    }
    // Software-pipelined `B_TILE=2, K_SPLIT=4` persistent PTX covers RNN/GRU/LSTM up to `H <= 128`
    // with zero cuDNN host/JIT RAM and high SM occupancy (`ceil(B/2)` CTAs, 5-17 KB smem).
    if h <= crate::backends::cuda_rnn_ptx::RNN_BT2_MAX_H {
        return true;
    }
    let w_hh_bytes = gate_mult
        .saturating_mul(h)
        .saturating_mul(h)
        .saturating_mul(4);
    w_hh_bytes <= 65_536 || batch <= 4
}

type CuStream = *mut c_void;
type CuGraph = *mut c_void;
type CuGraphExec = *mut c_void;

const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

type FnCublasSetStream = unsafe extern "C" fn(CublasHandle, CuStream) -> i32;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, u32) -> i32;
type FnCuStreamDestroy = unsafe extern "C" fn(CuStream) -> i32;
type FnCuStreamBeginCapture = unsafe extern "C" fn(CuStream, u32) -> i32;
type FnCuStreamEndCapture = unsafe extern "C" fn(CuStream, *mut CuGraph) -> i32;
type FnCuGraphInstantiateWithFlags = unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> i32;
type FnCuGraphInstantiateV2 =
    unsafe extern "C" fn(*mut CuGraphExec, CuGraph, *mut c_void, *mut c_char, usize) -> i32;
type FnCuGraphLaunch = unsafe extern "C" fn(CuGraphExec, CuStream) -> i32;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CuGraphExec) -> i32;
type FnCuGraphDestroy = unsafe extern "C" fn(CuGraph) -> i32;

const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: i32 = 95;

type FnCuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type FnCuOccupancyMaxActiveBlocksPerSm =
    unsafe extern "C" fn(*mut i32, CuFunction, i32, usize) -> i32;
type FnCuLaunchCooperativeKernel = unsafe extern "C" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CuStream,
    *mut *mut c_void,
) -> i32;

#[derive(Clone, Copy)]
struct CudaCoopApi {
    cu_device_get: FnCuDeviceGet,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_occupancy_max_active_blocks: FnCuOccupancyMaxActiveBlocksPerSm,
    cu_launch_cooperative_kernel: FnCuLaunchCooperativeKernel,
}

#[derive(Clone, Copy)]
struct CudaGraphApi {
    cublas_set_stream: FnCublasSetStream,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags>,
    cu_graph_instantiate_v2: Option<FnCuGraphInstantiateV2>,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    cu_graph_destroy: FnCuGraphDestroy,
}

/// Safe RAII handle around an instantiated CUDA Graph (`CUgraphExec`).
pub struct CudaCapturedGraph {
    exec: CuGraphExec,
    destroy: FnCuGraphExecDestroy,
}

impl Drop for CudaCapturedGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            // SAFETY: Destroys a valid instantiated `CUgraphExec` handle owned by this wrapper.
            unsafe {
                let _ = (self.destroy)(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
    }
}

struct CudaNnCtxState {
    handle: CublasHandle,
    cublas_destroy: FnCublasDestroy,
    workspace: CudaNnWorkspace,
    vram_pool: Arc<Mutex<VramPool>>,
    weight_cache: HashMap<(usize, u64, u64), CudaDeviceBuf>,
    weight_cache_bytes: usize,
    weight_cache_max_bytes: usize,
    nf4_lut_buf: Option<CudaDeviceBuf>,
    ptx: Option<NnPtxFuncs>,
    capture_stream: CuStream,
    cu_stream_destroy: Option<FnCuStreamDestroy>,
}

// SAFETY: Serialized via per-context Mutex inside CudaNnRuntime.
unsafe impl Send for CudaNnCtxState {}
// SAFETY: Guarded by Mutex.
unsafe impl Sync for CudaNnCtxState {}

impl Drop for CudaNnCtxState {
    fn drop(&mut self) {
        if !self.capture_stream.is_null()
            && let Some(destroy_stream) = self.cu_stream_destroy
        {
            // SAFETY: Bind context and destroy owned non-blocking capture stream on teardown.
            unsafe {
                let _ = (self.workspace.cu_ctx_set_current)(self.workspace.ctx);
                let _ = destroy_stream(self.capture_stream);
            }
            self.capture_stream = std::ptr::null_mut();
        }
        if !self.handle.is_null() {
            // SAFETY: Bind context and destroy cuBLAS handle on teardown.
            unsafe {
                let _ = (self.workspace.cu_ctx_set_current)(self.workspace.ctx);
                let _ = (self.cublas_destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

struct CudaNnRuntime {
    _cublas_lib: Library,
    cublas_create: FnCublasCreate,
    cublas_destroy: FnCublasDestroy,
    cublas_set_math_mode: Option<FnCublasSetMathMode>,
    cublas_sgemm: FnCublasSgemm,
    cublas_sgemm_strided_batched: Option<FnCublasSgemmStridedBatched>,
    cublas_gemm_ex: Option<FnCublasGemmEx>,
    cublas_gemm_strided_batched_ex: Option<FnCublasGemmStridedBatchedEx>,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    graph_api: Option<CudaGraphApi>,
    coop_api: Option<CudaCoopApi>,
    contexts: Mutex<HashMap<usize, Box<Mutex<CudaNnCtxState>>>>,
}

// SAFETY: Dynamic libraries and resolved symbols are immutable after init; context map is Mutex-protected.
unsafe impl Send for CudaNnRuntime {}
// SAFETY: Guarded by Mutex.
unsafe impl Sync for CudaNnRuntime {}

static CUDA_NN_RUNTIME: OnceLock<Option<CudaNnRuntime>> = OnceLock::new();

// Universal sm_50 PTX kernels for N8, N9, and N10 (no sm_75+ instructions).
const OCHRE_NN_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

// Helper macro semantics implemented inline:
// tanh(u) via ex2: clamp 2u in [-40, 40], e = exp(2u), (e - 1)/(e + 1)

.visible .entry ochre_gelu_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DONE;

    ld.param.u64 %rd3, [p_x];
    ld.param.u64 %rd4, [p_out];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f1, [%rd3]; // x

    mul.f32 %f2, %f1, %f1;
    mul.f32 %f2, %f2, %f1;                // x^3
    mov.f32 %f3, 0f3D372713;              // 0.044715
    fma.rn.f32 %f4, %f3, %f2, %f1;        // x + 0.044715 * x^3
    mov.f32 %f5, 0f3F4C422A;              // sqrt(2/pi) = 0.79788456
    mul.f32 %f6, %f4, %f5;                // u
    add.f32 %f7, %f6, %f6;                // 2u
    mov.f32 %f8, 0fC2200000;              // -40.0
    mov.f32 %f9, 0f42200000;              // +40.0
    max.f32 %f7, %f7, %f8;
    min.f32 %f7, %f7, %f9;
    mov.f32 %f10, 0f3FB8AA3B;             // log2(e) = 1.44269504
    mul.f32 %f7, %f7, %f10;
    ex2.approx.f32 %f11, %f7;             // exp(2u)
    mov.f32 %f12, 0f3F800000;             // 1.0
    sub.f32 %f13, %f11, %f12;
    add.f32 %f14, %f11, %f12;
    div.rn.f32 %f15, %f13, %f14;          // tanh(u)
    add.f32 %f15, %f15, %f12;             // 1 + tanh(u)
    mov.f32 %f12, 0f3F000000;             // 0.5
    mul.f32 %f15, %f15, %f12;
    mul.f32 %f15, %f15, %f1;
    st.global.f32 [%rd4], %f15;
DONE:
    ret;
}

.visible .entry ochre_gelu_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_dx,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<22>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DONE;

    ld.param.u64 %rd3, [p_dy];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_dx];
    shl.b64 %rd6, %rd1, 2;
    add.u64 %rd3, %rd3, %rd6;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.f32 %f1, [%rd3]; // dy
    ld.global.f32 %f2, [%rd4]; // x

    mul.f32 %f3, %f2, %f2;                // x^2
    mul.f32 %f4, %f3, %f2;                // x^3
    mov.f32 %f5, 0f3D372713;              // 0.044715
    fma.rn.f32 %f6, %f5, %f4, %f2;        // x + k*x^3
    mov.f32 %f7, 0f3F4C422A;              // c = 0.79788456
    mul.f32 %f8, %f6, %f7;                // u
    add.f32 %f9, %f8, %f8;                // 2u
    mov.f32 %f10, 0fC2200000;
    mov.f32 %f11, 0f42200000;
    max.f32 %f9, %f9, %f10;
    min.f32 %f9, %f9, %f11;
    mov.f32 %f12, 0f3FB8AA3B;
    mul.f32 %f9, %f9, %f12;
    ex2.approx.f32 %f13, %f9;
    mov.f32 %f14, 0f3F800000;             // 1.0
    sub.f32 %f15, %f13, %f14;
    add.f32 %f16, %f13, %f14;
    div.rn.f32 %f17, %f15, %f16;          // t = tanh(u)

    // sech^2 = 1 - t*t
    mul.f32 %f18, %f17, %f17;
    sub.f32 %f18, %f14, %f18;
    // du/dx = c * (1 + 3*k*x^2)
    mov.f32 %f19, 0f3E0972E2;             // 3 * 0.044715 = 0.134145
    fma.rn.f32 %f20, %f19, %f3, %f14;
    mul.f32 %f20, %f20, %f7;
    // dgelu = 0.5*(1+t) + 0.5*x*sech^2*du_dx
    add.f32 %f21, %f14, %f17;
    mul.f32 %f18, %f18, %f20;
    fma.rn.f32 %f21, %f2, %f18, %f21;
    mov.f32 %f12, 0f3F000000;             // 0.5
    mul.f32 %f21, %f21, %f12;
    mul.f32 %f21, %f21, %f1;
    st.global.f32 [%rd5], %f21;
DONE:
    ret;
}

.visible .entry ochre_silu_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DONE;

    ld.param.u64 %rd3, [p_x];
    ld.param.u64 %rd4, [p_out];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f1, [%rd3];
    neg.f32 %f2, %f1;
    mov.f32 %f3, 0fC2A00000;              // -80.0
    mov.f32 %f4, 0f42A00000;              // +80.0
    max.f32 %f2, %f2, %f3;
    min.f32 %f2, %f2, %f4;
    mov.f32 %f5, 0f3FB8AA3B;              // log2(e)
    mul.f32 %f2, %f2, %f5;
    ex2.approx.f32 %f6, %f2;
    mov.f32 %f7, 0f3F800000;
    add.f32 %f8, %f7, %f6;
    div.rn.f32 %f9, %f1, %f8;
    st.global.f32 [%rd4], %f9;
DONE:
    ret;
}

.visible .entry ochre_silu_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_dx,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<14>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DONE;

    ld.param.u64 %rd3, [p_dy];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_dx];
    shl.b64 %rd6, %rd1, 2;
    add.u64 %rd3, %rd3, %rd6;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.f32 %f1, [%rd3]; // dy
    ld.global.f32 %f2, [%rd4]; // x

    neg.f32 %f3, %f2;
    mov.f32 %f4, 0fC2A00000;
    mov.f32 %f5, 0f42A00000;
    max.f32 %f3, %f3, %f4;
    min.f32 %f3, %f3, %f5;
    mov.f32 %f6, 0f3FB8AA3B;
    mul.f32 %f3, %f3, %f6;
    ex2.approx.f32 %f7, %f3;
    mov.f32 %f8, 0f3F800000;              // 1.0
    add.f32 %f9, %f8, %f7;
    div.rn.f32 %f10, %f8, %f9;            // sig
    sub.f32 %f11, %f8, %f10;              // 1 - sig
    mul.f32 %f12, %f2, %f11;              // x * (1 - sig)
    add.f32 %f12, %f8, %f12;              // 1 + x*(1-sig)
    mul.f32 %f13, %f10, %f12;
    mul.f32 %f13, %f13, %f1;
    st.global.f32 [%rd5], %f13;
DONE:
    ret;
}

.visible .entry ochre_row_layernorm_f32(
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_beta,
    .param .u64 p_out,
    .param .u64 p_mean,
    .param .u64 p_rstd,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u32 p_has_gamma,
    .param .u32 p_has_beta,
    .param .f32 p_eps
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<12>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1; // row r
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra LN_DONE;

    ld.param.u64 %rd3, [p_cols];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    mul.lo.u64 %rd6, %rd1, %rd3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd4, %rd4, %rd6; // x_row
    add.u64 %rd5, %rd5, %rd6; // out_row

    mov.f32 %f1, 0f00000000; // sum
    mov.u64 %rd7, 0;
LN_SUM:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra LN_SUM_END;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd7, %rd7, 1;
    bra LN_SUM;
LN_SUM_END:
    cvt.rn.f32.u64 %f3, %rd3;
    div.rn.f32 %f4, %f1, %f3; // mean

    mov.f32 %f5, 0f00000000; // var_sum
    mov.u64 %rd7, 0;
LN_VAR:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra LN_VAR_END;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    sub.f32 %f6, %f2, %f4;
    fma.rn.f32 %f5, %f6, %f6, %f5;
    add.u64 %rd7, %rd7, 1;
    bra LN_VAR;
LN_VAR_END:
    div.rn.f32 %f5, %f5, %f3; // var
    ld.param.f32 %f7, [p_eps];
    add.f32 %f5, %f5, %f7;
    rsqrt.approx.f32 %f8, %f5; // rstd

    ld.param.u64 %rd10, [p_mean];
    ld.param.u64 %rd11, [p_rstd];
    shl.b64 %rd12, %rd1, 2;
    add.u64 %rd10, %rd10, %rd12;
    add.u64 %rd11, %rd11, %rd12;
    st.global.f32 [%rd10], %f4;
    st.global.f32 [%rd11], %f8;

    ld.param.u64 %rd13, [p_gamma];
    ld.param.u64 %rd14, [p_beta];
    ld.param.u32 %r4, [p_has_gamma];
    ld.param.u32 %r5, [p_has_beta];

    mov.u64 %rd7, 0;
LN_NORM:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra LN_DONE;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    sub.f32 %f6, %f2, %f4;
    mul.f32 %f6, %f6, %f8; // x_hat

    mov.f32 %f9, 0f3F800000;
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra LN_NO_G;
    add.u64 %rd15, %rd13, %rd8;
    ld.global.f32 %f9, [%rd15];
LN_NO_G:
    mov.f32 %f10, 0f00000000;
    setp.eq.u32 %p4, %r5, 0;
    @%p4 bra LN_NO_B;
    add.u64 %rd15, %rd14, %rd8;
    ld.global.f32 %f10, [%rd15];
LN_NO_B:
    fma.rn.f32 %f11, %f6, %f9, %f10;
    add.u64 %rd15, %rd5, %rd8;
    st.global.f32 [%rd15], %f11;
    add.u64 %rd7, %rd7, 1;
    bra LN_NORM;
LN_DONE:
    ret;
}

.visible .entry ochre_row_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_out,
    .param .u64 p_rstd,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u32 p_has_gamma,
    .param .f32 p_eps
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RN_DONE;

    ld.param.u64 %rd3, [p_cols];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    mul.lo.u64 %rd6, %rd1, %rd3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd7, 0;
RN_SUM:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra RN_END;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u64 %rd7, %rd7, 1;
    bra RN_SUM;
RN_END:
    cvt.rn.f32.u64 %f3, %rd3;
    div.rn.f32 %f1, %f1, %f3;
    ld.param.f32 %f4, [p_eps];
    add.f32 %f1, %f1, %f4;
    rsqrt.approx.f32 %f5, %f1; // rstd

    ld.param.u64 %rd10, [p_rstd];
    shl.b64 %rd11, %rd1, 2;
    add.u64 %rd10, %rd10, %rd11;
    st.global.f32 [%rd10], %f5;

    ld.param.u64 %rd12, [p_gamma];
    ld.param.u32 %r4, [p_has_gamma];
    mov.u64 %rd7, 0;
RN_OUT:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra RN_DONE;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    mul.f32 %f6, %f2, %f5;
    mov.f32 %f7, 0f3F800000;
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra RN_NO_G;
    add.u64 %rd13, %rd12, %rd8;
    ld.global.f32 %f7, [%rd13];
RN_NO_G:
    mul.f32 %f8, %f6, %f7;
    add.u64 %rd13, %rd5, %rd8;
    st.global.f32 [%rd13], %f8;
    add.u64 %rd7, %rd7, 1;
    bra RN_OUT;
RN_DONE:
    ret;
}

.visible .entry ochre_causal_mask_f32(
    .param .u64 p_scores,
    .param .u64 p_total,
    .param .u64 p_q_len,
    .param .u64 p_k_len,
    .param .u64 p_offset
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra CM_DONE;

    ld.param.u64 %rd3, [p_k_len];
    ld.param.u64 %rd4, [p_q_len];
    ld.param.u64 %rd5, [p_offset];

    rem.u64 %rd6, %rd1, %rd3;       // kj
    div.u64 %rd7, %rd1, %rd3;       // rem
    rem.u64 %rd8, %rd7, %rd4;       // qi
    add.u64 %rd8, %rd8, %rd5;       // offset + qi
    setp.le.u64 %p2, %rd6, %rd8;
    @%p2 bra CM_DONE;

    ld.param.u64 %rd9, [p_scores];
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd9, %rd9, %rd1;
    mov.f32 %f1, 0fFF800000;        // -Infinity
    st.global.f32 [%rd9], %f1;
CM_DONE:
    ret;
}

.visible .entry ochre_adamw_step_f32(
    .param .u64 p_param,
    .param .u64 p_grad,
    .param .u64 p_m,
    .param .u64 p_v,
    .param .u64 p_n,
    .param .f32 p_lr,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .f32 p_inv_bc1,
    .param .f32 p_inv_bc2
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<18>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra AW_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_param];
    ld.param.u64 %rd5, [p_grad];
    ld.param.u64 %rd6, [p_m];
    ld.param.u64 %rd7, [p_v];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    add.u64 %rd7, %rd7, %rd3;

    ld.global.f32 %f1, [%rd4]; // param
    ld.global.f32 %f2, [%rd5]; // grad
    ld.global.f32 %f3, [%rd6]; // m
    ld.global.f32 %f4, [%rd7]; // v

    ld.param.f32 %f5, [p_lr];
    ld.param.f32 %f6, [p_beta1];
    ld.param.f32 %f7, [p_beta2];
    ld.param.f32 %f8, [p_eps];
    ld.param.f32 %f9, [p_wd];
    ld.param.f32 %f10, [p_inv_bc1];
    ld.param.f32 %f11, [p_inv_bc2];

    mov.f32 %f12, 0f3F800000;
    sub.f32 %f13, %f12, %f6;   // 1 - beta1
    mul.f32 %f3, %f3, %f6;
    fma.rn.f32 %f3, %f13, %f2, %f3; // m_new

    sub.f32 %f14, %f12, %f7;   // 1 - beta2
    mul.f32 %f15, %f2, %f2;    // g^2
    mul.f32 %f4, %f4, %f7;
    fma.rn.f32 %f4, %f14, %f15, %f4; // v_new

    st.global.f32 [%rd6], %f3;
    st.global.f32 [%rd7], %f4;

    // decoupled weight decay: param * (1 - lr * wd)
    mul.f32 %f16, %f5, %f9;
    sub.f32 %f16, %f12, %f16;
    mul.f32 %f1, %f1, %f16;

    // update: param -= lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + eps)
    mul.f32 %f13, %f3, %f10;
    mul.f32 %f14, %f4, %f11;
    sqrt.rn.f32 %f14, %f14;
    add.f32 %f14, %f14, %f8;
    div.rn.f32 %f17, %f13, %f14;
    mul.f32 %f17, %f17, %f5;
    sub.f32 %f1, %f1, %f17;
    st.global.f32 [%rd4], %f1;
AW_DONE:
    ret;
}

.visible .entry ochre_cross_entropy_grad_f32(
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u64 p_dlogits,
    .param .u64 p_losses,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .f32 p_ls,
    .param .u64 p_ignore,
    .param .u32 p_has_ignore,
    .param .f32 p_inv_valid
)
{
    .reg .pred %p<5>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1; // row r
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra CE_DONE;

    ld.param.u64 %rd3, [p_cols];
    ld.param.u64 %rd4, [p_targets];
    shl.b64 %rd5, %rd1, 3;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.u64 %rd6, [%rd4]; // target t

    ld.param.u64 %rd7, [p_logits];
    ld.param.u64 %rd8, [p_dlogits];
    mul.lo.u64 %rd9, %rd1, %rd3;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd8, %rd8, %rd9;

    ld.param.u64 %rd10, [p_losses];
    shl.b64 %rd11, %rd1, 2;
    add.u64 %rd10, %rd10, %rd11;

    ld.param.u32 %r4, [p_has_ignore];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra CE_ACTIVE;
    ld.param.u64 %rd12, [p_ignore];
    setp.ne.u64 %p3, %rd6, %rd12;
    @%p3 bra CE_ACTIVE;

    // Ignored row: zero loss and zero grad
    mov.f32 %f1, 0f00000000;
    st.global.f32 [%rd10], %f1;
    mov.u64 %rd13, 0;
CE_ZERO:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CE_DONE;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd8, %rd11;
    st.global.f32 [%rd12], %f1;
    add.u64 %rd13, %rd13, 1;
    bra CE_ZERO;

CE_ACTIVE:
    ld.global.f32 %f1, [%rd7]; // max_v
    mov.u64 %rd13, 1;
CE_MAX:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CE_MAX_END;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f32 %f2, [%rd12];
    max.f32 %f1, %f1, %f2;
    add.u64 %rd13, %rd13, 1;
    bra CE_MAX;
CE_MAX_END:

    mov.f32 %f3, 0f00000000; // sum_exp
    mov.f32 %f4, 0f3FB8AA3B; // log2(e)
    mov.u64 %rd13, 0;
CE_EXP:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CE_EXP_END;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f32 %f2, [%rd12];
    sub.f32 %f5, %f2, %f1;
    mul.f32 %f5, %f5, %f4;
    ex2.approx.f32 %f5, %f5;
    add.f32 %f3, %f3, %f5;
    add.u64 %rd12, %rd8, %rd11;
    st.global.f32 [%rd12], %f5; // store unnormalized exp temporarily in dlogits
    add.u64 %rd13, %rd13, 1;
    bra CE_EXP;
CE_EXP_END:

    lg2.approx.f32 %f6, %f3;
    mov.f32 %f7, 0f3F317218; // ln(2) = 0.69314718
    mul.f32 %f6, %f6, %f7;
    add.f32 %f6, %f6, %f1;   // log_z

    ld.param.f32 %f8, [p_ls];
    cvt.rn.f32.u64 %f9, %rd3;
    div.rn.f32 %f10, %f8, %f9; // smooth_base = ls / cols
    mov.f32 %f11, 0f3F800000;
    sub.f32 %f11, %f11, %f8;   // 1 - ls
    ld.param.f32 %f12, [p_inv_valid];

    mov.f32 %f13, 0f00000000; // row_loss
    mov.u64 %rd13, 0;
CE_GRAD:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CE_GRAD_END;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd8, %rd11;
    ld.global.f32 %f5, [%rd12];
    div.rn.f32 %f5, %f5, %f3; // prob

    mov.f32 %f14, %f10;
    setp.ne.u64 %p3, %rd13, %rd6;
    @%p3 bra CE_NOT_TGT;
    add.f32 %f14, %f14, %f11; // q_j
CE_NOT_TGT:
    // loss -= q_j * (logit - log_z)
    add.u64 %rd9, %rd7, %rd11;
    ld.global.f32 %f2, [%rd9];
    sub.f32 %f15, %f2, %f6;
    mul.f32 %f15, %f15, %f14;
    sub.f32 %f13, %f13, %f15;

    sub.f32 %f5, %f5, %f14;
    mul.f32 %f5, %f5, %f12;
    st.global.f32 [%rd12], %f5;
    add.u64 %rd13, %rd13, 1;
    bra CE_GRAD;
CE_GRAD_END:
    st.global.f32 [%rd10], %f13;
CE_DONE:
    ret;
}

.visible .entry ochre_im2col_f32(
    .param .u64 p_in,
    .param .u64 p_col,
    .param .u64 p_total,
    .param .u64 p_c,
    .param .u64 p_h,
    .param .u64 p_w,
    .param .u64 p_kh,
    .param .u64 p_kw,
    .param .u64 p_sh,
    .param .u64 p_sw,
    .param .u64 p_ph,
    .param .u64 p_pw,
    .param .u64 p_dh,
    .param .u64 p_dw,
    .param .u64 p_oh,
    .param .u64 p_ow
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<28>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1; // flat idx in col_mat
    ld.param.u64 %rd2, [p_total];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra IC_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_kh];
    ld.param.u64 %rd5, [p_kw];
    ld.param.u64 %rd6, [p_oh];
    ld.param.u64 %rd7, [p_ow];

    mul.lo.u64 %rd8, %rd3, %rd4;
    mul.lo.u64 %rd8, %rd8, %rd5;  // col_width = c * kh * kw
    div.u64 %rd9, %rd1, %rd8;     // row
    rem.u64 %rd10, %rd1, %rd8;    // col

    rem.u64 %rd11, %rd9, %rd7;    // ow
    div.u64 %rd12, %rd9, %rd7;
    rem.u64 %rd13, %rd12, %rd6;   // oh
    div.u64 %rd14, %rd12, %rd6;   // b

    rem.u64 %rd15, %rd10, %rd5;   // kx
    div.u64 %rd16, %rd10, %rd5;
    rem.u64 %rd17, %rd16, %rd4;   // ky
    div.u64 %rd18, %rd16, %rd4;   // ch

    ld.param.u64 %rd19, [p_sh];
    ld.param.u64 %rd20, [p_dh];
    ld.param.u64 %rd21, [p_ph];
    mul.lo.u64 %rd22, %rd13, %rd19;
    mul.lo.u64 %rd23, %rd17, %rd20;
    add.u64 %rd22, %rd22, %rd23;
    sub.s64 %rd22, %rd22, %rd21;  // iy (signed)

    ld.param.u64 %rd19, [p_sw];
    ld.param.u64 %rd20, [p_dw];
    ld.param.u64 %rd21, [p_pw];
    mul.lo.u64 %rd23, %rd11, %rd19;
    mul.lo.u64 %rd24, %rd15, %rd20;
    add.u64 %rd23, %rd23, %rd24;
    sub.s64 %rd23, %rd23, %rd21;  // ix (signed)

    ld.param.u64 %rd24, [p_h];
    ld.param.u64 %rd25, [p_w];
    mov.f32 %f1, 0f00000000;
    setp.lt.s64 %p2, %rd22, 0;
    setp.ge.s64 %p3, %rd22, %rd24;
    setp.lt.s64 %p4, %rd23, 0;
    setp.ge.s64 %p5, %rd23, %rd25;
    or.pred %p2, %p2, %p3;
    or.pred %p4, %p4, %p5;
    or.pred %p2, %p2, %p4;
    @%p2 bra IC_STORE;

    // in_idx = ((b * c + ch) * h + iy) * w + ix
    mul.lo.u64 %rd26, %rd14, %rd3;
    add.u64 %rd26, %rd26, %rd18;
    mul.lo.u64 %rd26, %rd26, %rd24;
    add.u64 %rd26, %rd26, %rd22;
    mul.lo.u64 %rd26, %rd26, %rd25;
    add.u64 %rd26, %rd26, %rd23;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_in];
    add.u64 %rd27, %rd27, %rd26;
    ld.global.f32 %f1, [%rd27];

IC_STORE:
    ld.param.u64 %rd27, [p_col];
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd27, %rd27, %rd1;
    st.global.f32 [%rd27], %f1;
IC_DONE:
    ret;
}

.visible .entry ochre_col2im_f32(
    .param .u64 p_col,
    .param .u64 p_img,
    .param .u64 p_total_in,
    .param .u64 p_c,
    .param .u64 p_h,
    .param .u64 p_w,
    .param .u64 p_kh,
    .param .u64 p_kw,
    .param .u64 p_sh,
    .param .u64 p_sw,
    .param .u64 p_ph,
    .param .u64 p_pw,
    .param .u64 p_dh,
    .param .u64 p_dw,
    .param .u64 p_oh,
    .param .u64 p_ow
)
{
    .reg .pred %p<9>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1; // idx in img
    ld.param.u64 %rd2, [p_total_in];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra C2I_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_h];
    ld.param.u64 %rd5, [p_w];
    rem.u64 %rd6, %rd1, %rd5;     // ix
    div.u64 %rd7, %rd1, %rd5;
    rem.u64 %rd8, %rd7, %rd4;     // iy
    div.u64 %rd7, %rd7, %rd4;
    rem.u64 %rd9, %rd7, %rd3;     // ch
    div.u64 %rd10, %rd7, %rd3;    // b

    ld.param.u64 %rd11, [p_kh];
    ld.param.u64 %rd12, [p_kw];
    ld.param.u64 %rd13, [p_sh];
    ld.param.u64 %rd14, [p_sw];
    ld.param.u64 %rd15, [p_ph];
    ld.param.u64 %rd16, [p_pw];
    ld.param.u64 %rd17, [p_dh];
    ld.param.u64 %rd18, [p_dw];
    ld.param.u64 %rd19, [p_oh];
    ld.param.u64 %rd20, [p_ow];
    ld.param.u64 %rd21, [p_col];

    mul.lo.u64 %rd22, %rd3, %rd11;
    mul.lo.u64 %rd22, %rd22, %rd12; // col_width = c*kh*kw

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd23, 0; // ky
C2I_KY:
    setp.ge.u64 %p2, %rd23, %rd11;
    @%p2 bra C2I_END;
    // num_y = iy + ph - ky * dh
    mul.lo.u64 %rd24, %rd23, %rd17;
    add.u64 %rd25, %rd8, %rd15;
    sub.s64 %rd25, %rd25, %rd24;
    setp.lt.s64 %p3, %rd25, 0;
    @%p3 bra C2I_NEXT_KY;
    rem.u64 %rd26, %rd25, %rd13;
    setp.ne.u64 %p4, %rd26, 0;
    @%p4 bra C2I_NEXT_KY;
    div.u64 %rd25, %rd25, %rd13; // oh
    setp.ge.u64 %p5, %rd25, %rd19;
    @%p5 bra C2I_NEXT_KY;

    mov.u64 %rd27, 0; // kx
C2I_KX:
    setp.ge.u64 %p6, %rd27, %rd12;
    @%p6 bra C2I_NEXT_KY;
    mul.lo.u64 %rd24, %rd27, %rd18;
    add.u64 %rd28, %rd6, %rd16;
    sub.s64 %rd28, %rd28, %rd24;
    setp.lt.s64 %p7, %rd28, 0;
    @%p7 bra C2I_NEXT_KX;
    rem.u64 %rd26, %rd28, %rd14;
    setp.ne.u64 %p8, %rd26, 0;
    @%p8 bra C2I_NEXT_KX;
    div.u64 %rd28, %rd28, %rd14; // ow
    setp.ge.u64 %p7, %rd28, %rd20;
    @%p7 bra C2I_NEXT_KX;

    // row = (b * oh_dim + oh) * ow_dim + ow
    mul.lo.u64 %rd29, %rd10, %rd19;
    add.u64 %rd29, %rd29, %rd25;
    mul.lo.u64 %rd29, %rd29, %rd20;
    add.u64 %rd29, %rd29, %rd28;
    // col = (ch * kh + ky) * kw + kx
    mul.lo.u64 %rd30, %rd9, %rd11;
    add.u64 %rd30, %rd30, %rd23;
    mul.lo.u64 %rd30, %rd30, %rd12;
    add.u64 %rd30, %rd30, %rd27;

    mul.lo.u64 %rd31, %rd29, %rd22;
    add.u64 %rd31, %rd31, %rd30;
    shl.b64 %rd31, %rd31, 2;
    add.u64 %rd31, %rd21, %rd31;
    ld.global.f32 %f2, [%rd31];
    add.f32 %f1, %f1, %f2;

C2I_NEXT_KX:
    add.u64 %rd27, %rd27, 1;
    bra C2I_KX;
C2I_NEXT_KY:
    add.u64 %rd23, %rd23, 1;
    bra C2I_KY;

C2I_END:
    ld.param.u64 %rd31, [p_img];
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd31, %rd31, %rd1;
    st.global.f32 [%rd31], %f1;
C2I_DONE:
    ret;
}

// Fast 3D-grid u32 im2col (0 div.u64, 100% coalesced col writes; grid = (ceil(col_w/256), oh*ow, batch))
.visible .entry ochre_im2col_3d_f32(
    .param .u64 p_in,
    .param .u64 p_col,
    .param .u32 p_c,
    .param .u32 p_h,
    .param .u32 p_w,
    .param .u32 p_kh,
    .param .u32 p_kw,
    .param .u32 p_sh,
    .param .u32 p_sw,
    .param .u32 p_ph,
    .param .u32 p_pw,
    .param .u32 p_dh,
    .param .u32 p_dw,
    .param .u32 p_oh,
    .param .u32 p_ow
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<5>;
    .reg .f32 %f1;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // col
    ld.param.u32 %r6, [p_c];
    ld.param.u32 %r9, [p_kh];
    ld.param.u32 %r10, [p_kw];
    mul.lo.u32 %r13, %r6, %r9;
    mul.lo.u32 %r13, %r13, %r10;    // col_width = c * kh * kw
    setp.ge.u32 %p1, %r3, %r13;
    @%p1 bra IC3_DONE;

    mov.u32 %r4, %ctaid.y;          // spatial_idx in 0..oh*ow
    mov.u32 %r5, %ctaid.z;          // b
    ld.param.u32 %r7, [p_h];
    ld.param.u32 %r8, [p_w];
    ld.param.u32 %r11, [p_oh];
    ld.param.u32 %r12, [p_ow];

    div.u32 %r14, %r4, %r12;        // oy
    mul.lo.u32 %r22, %r14, %r12;
    sub.u32 %r15, %r4, %r22;        // ox

    div.u32 %r16, %r3, %r10;        // tmp = col / kw
    mul.lo.u32 %r22, %r16, %r10;
    sub.u32 %r17, %r3, %r22;        // kx
    div.u32 %r18, %r16, %r9;        // ch = tmp / kh
    mul.lo.u32 %r22, %r18, %r9;
    sub.u32 %r19, %r16, %r22;       // ky

    ld.param.u32 %r22, [p_sh];
    mul.lo.u32 %r20, %r14, %r22;
    ld.param.u32 %r22, [p_dh];
    mad.lo.u32 %r20, %r19, %r22, %r20;
    ld.param.u32 %r22, [p_ph];
    sub.u32 %r20, %r20, %r22;       // iy (unsigned >= h catches < 0 too)

    ld.param.u32 %r22, [p_sw];
    mul.lo.u32 %r21, %r15, %r22;
    ld.param.u32 %r22, [p_dw];
    mad.lo.u32 %r21, %r17, %r22, %r21;
    ld.param.u32 %r22, [p_pw];
    sub.u32 %r21, %r21, %r22;       // ix (unsigned >= w catches < 0 too)

    mov.f32 %f1, 0f00000000;
    setp.ge.u32 %p2, %r20, %r7;
    setp.ge.u32 %p3, %r21, %r8;
    or.pred %p2, %p2, %p3;
    @%p2 bra IC3_STORE;

    mad.lo.u32 %r22, %r5, %r6, %r18;  // b*c + ch
    mad.lo.u32 %r22, %r22, %r7, %r20; // (b*c + ch)*h + iy
    mul.wide.u32 %rd1, %r22, %r8;
    cvt.u64.u32 %rd2, %r21;
    add.u64 %rd1, %rd1, %rd2;
    shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd3, [p_in];
    add.u64 %rd3, %rd3, %rd1;
    ld.global.nc.f32 %f1, [%rd3];

IC3_STORE:
    mul.lo.u32 %r23, %r11, %r12;      // oh * ow
    mad.lo.u32 %r23, %r5, %r23, %r4;  // row = b*oh*ow + spatial_idx
    mul.wide.u32 %rd1, %r23, %r13;
    cvt.u64.u32 %rd2, %r3;
    add.u64 %rd1, %rd1, %rd2;
    shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd4, [p_col];
    add.u64 %rd4, %rd4, %rd1;
    st.global.f32 [%rd4], %f1;
IC3_DONE:
    ret;
}

// Fast 3D-grid u32 col2im (0 div.u64, 0 inner div for stride=1, coalesced img writes)
.visible .entry ochre_col2im_3d_f32(
    .param .u64 p_col,
    .param .u64 p_img,
    .param .u32 p_c,
    .param .u32 p_h,
    .param .u32 p_w,
    .param .u32 p_kh,
    .param .u32 p_kw,
    .param .u32 p_sh,
    .param .u32 p_sw,
    .param .u32 p_ph,
    .param .u32 p_pw,
    .param .u32 p_dh,
    .param .u32 p_dw,
    .param .u32 p_oh,
    .param .u32 p_ow
)
{
    .reg .pred %p<9>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // p in 0..h*w
    ld.param.u32 %r7, [p_h];
    ld.param.u32 %r8, [p_w];
    mul.lo.u32 %r9, %r7, %r8;       // hw
    setp.ge.u32 %p1, %r3, %r9;
    @%p1 bra C23_DONE;

    mov.u32 %r4, %ctaid.y;          // ch
    mov.u32 %r5, %ctaid.z;          // b
    ld.param.u32 %r6, [p_c];
    div.u32 %r10, %r3, %r8;         // iy
    mul.lo.u32 %r31, %r10, %r8;
    sub.u32 %r11, %r3, %r31;        // ix

    ld.param.u32 %r12, [p_kh];
    ld.param.u32 %r13, [p_kw];
    ld.param.u32 %r14, [p_sh];
    ld.param.u32 %r15, [p_sw];
    ld.param.u32 %r16, [p_ph];
    ld.param.u32 %r17, [p_pw];
    ld.param.u32 %r18, [p_dh];
    ld.param.u32 %r19, [p_dw];
    ld.param.u32 %r20, [p_oh];
    ld.param.u32 %r21, [p_ow];
    ld.param.u64 %rd1, [p_col];

    mul.lo.u32 %r22, %r6, %r12;
    mul.lo.u32 %r22, %r22, %r13;    // col_width
    mul.lo.u32 %r23, %r5, %r20;     // b * oh
    mul.lo.u32 %r24, %r4, %r12;     // ch * kh

    mov.f32 %f1, 0f00000000;
    mov.u32 %r25, 0;                // ky
C23_KY:
    setp.ge.u32 %p2, %r25, %r12;
    @%p2 bra C23_END;
    mul.lo.u32 %r31, %r25, %r18;
    add.u32 %r27, %r10, %r16;
    sub.s32 %r27, %r27, %r31;       // num_y
    setp.lt.s32 %p3, %r27, 0;
    @%p3 bra C23_NEXT_KY;
    setp.eq.u32 %p4, %r14, 1;
    @%p4 bra C23_OY_OK;
    div.u32 %r31, %r27, %r14;
    mul.lo.u32 %r32, %r31, %r14;
    setp.ne.u32 %p4, %r32, %r27;
    @%p4 bra C23_NEXT_KY;
    mov.u32 %r27, %r31;
C23_OY_OK:
    setp.ge.u32 %p5, %r27, %r20;
    @%p5 bra C23_NEXT_KY;

    add.u32 %r29, %r23, %r27;
    mul.lo.u32 %r29, %r29, %r21;    // row_base = (b*oh + oy)*ow
    add.u32 %r30, %r24, %r25;
    mul.lo.u32 %r30, %r30, %r13;    // col_base = (ch*kh + ky)*kw

    mov.u32 %r26, 0;                // kx
C23_KX:
    setp.ge.u32 %p6, %r26, %r13;
    @%p6 bra C23_NEXT_KY;
    mul.lo.u32 %r31, %r26, %r19;
    add.u32 %r28, %r11, %r17;
    sub.s32 %r28, %r28, %r31;       // num_x
    setp.lt.s32 %p7, %r28, 0;
    @%p7 bra C23_NEXT_KX;
    setp.eq.u32 %p8, %r15, 1;
    @%p8 bra C23_OX_OK;
    div.u32 %r31, %r28, %r15;
    mul.lo.u32 %r32, %r31, %r15;
    setp.ne.u32 %p8, %r32, %r28;
    @%p8 bra C23_NEXT_KX;
    mov.u32 %r28, %r31;
C23_OX_OK:
    setp.ge.u32 %p7, %r28, %r21;
    @%p7 bra C23_NEXT_KX;

    add.u32 %r31, %r29, %r28;       // row
    add.u32 %r32, %r30, %r26;       // col
    mul.wide.u32 %rd2, %r31, %r22;
    cvt.u64.u32 %rd3, %r32;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.nc.f32 %f2, [%rd2];
    add.f32 %f1, %f1, %f2;

C23_NEXT_KX:
    add.u32 %r26, %r26, 1;
    bra C23_KX;
C23_NEXT_KY:
    add.u32 %r25, %r25, 1;
    bra C23_KY;

C23_END:
    mad.lo.u32 %r33, %r5, %r6, %r4; // bc = b*c + ch
    mul.wide.u32 %rd2, %r33, %r9;
    cvt.u64.u32 %rd3, %r3;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    ld.param.u64 %rd4, [p_img];
    add.u64 %rd4, %rd4, %rd2;
    st.global.f32 [%rd4], %f1;
C23_DONE:
    ret;
}

.visible .entry ochre_max_pool2d_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_argmax,
    .param .u64 p_total_out,
    .param .u64 p_c,
    .param .u64 p_h,
    .param .u64 p_w,
    .param .u64 p_kh,
    .param .u64 p_kw,
    .param .u64 p_sh,
    .param .u64 p_sw,
    .param .u64 p_ph,
    .param .u64 p_pw,
    .param .u64 p_oh,
    .param .u64 p_ow
)
{
    .reg .pred %p<9>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<26>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_out];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MP_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_h];
    ld.param.u64 %rd5, [p_w];
    ld.param.u64 %rd6, [p_oh];
    ld.param.u64 %rd7, [p_ow];

    rem.u64 %rd8, %rd1, %rd7;      // ow
    div.u64 %rd9, %rd1, %rd7;
    rem.u64 %rd10, %rd9, %rd6;     // oh
    div.u64 %rd9, %rd9, %rd6;
    rem.u64 %rd11, %rd9, %rd3;     // ch
    div.u64 %rd12, %rd9, %rd3;     // b

    ld.param.u64 %rd13, [p_kh];
    ld.param.u64 %rd14, [p_kw];
    ld.param.u64 %rd15, [p_sh];
    ld.param.u64 %rd16, [p_sw];
    ld.param.u64 %rd17, [p_ph];
    ld.param.u64 %rd18, [p_pw];
    ld.param.u64 %rd19, [p_in];

    mov.f32 %f1, 0fFF800000;       // best_val = -inf
    mov.u64 %rd20, 18446744073709551615; // u64::MAX sentinel

    mov.u64 %rd21, 0; // ky
MP_KY:
    setp.ge.u64 %p2, %rd21, %rd13;
    @%p2 bra MP_END;
    mul.lo.u64 %rd22, %rd10, %rd15;
    add.u64 %rd22, %rd22, %rd21;
    sub.s64 %rd22, %rd22, %rd17; // iy
    setp.lt.s64 %p3, %rd22, 0;
    setp.ge.s64 %p4, %rd22, %rd4;
    or.pred %p3, %p3, %p4;
    @%p3 bra MP_NEXT_KY;

    mov.u64 %rd23, 0; // kx
MP_KX:
    setp.ge.u64 %p5, %rd23, %rd14;
    @%p5 bra MP_NEXT_KY;
    mul.lo.u64 %rd24, %rd8, %rd16;
    add.u64 %rd24, %rd24, %rd23;
    sub.s64 %rd24, %rd24, %rd18; // ix
    setp.lt.s64 %p6, %rd24, 0;
    setp.ge.s64 %p7, %rd24, %rd5;
    or.pred %p6, %p6, %p7;
    @%p6 bra MP_NEXT_KX;

    mul.lo.u64 %rd25, %rd12, %rd3;
    add.u64 %rd25, %rd25, %rd11;
    mul.lo.u64 %rd25, %rd25, %rd4;
    add.u64 %rd25, %rd25, %rd22;
    mul.lo.u64 %rd25, %rd25, %rd5;
    add.u64 %rd25, %rd25, %rd24; // in_idx

    shl.b64 %rd24, %rd25, 2;
    add.u64 %rd24, %rd19, %rd24;
    ld.global.f32 %f2, [%rd24];
    setp.gt.f32 %p8, %f2, %f1;
    @%p8 mov.f32 %f1, %f2;
    @%p8 mov.u64 %rd20, %rd25;

MP_NEXT_KX:
    add.u64 %rd23, %rd23, 1;
    bra MP_KX;
MP_NEXT_KY:
    add.u64 %rd21, %rd21, 1;
    bra MP_KY;

MP_END:
    ld.param.u64 %rd24, [p_out];
    shl.b64 %rd25, %rd1, 2;
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;

    ld.param.u64 %rd24, [p_argmax];
    shl.b64 %rd25, %rd1, 3;
    add.u64 %rd24, %rd24, %rd25;
    st.global.u64 [%rd24], %rd20;
MP_DONE:
    ret;
}

.visible .entry ochre_avg_pool2d_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_total_out,
    .param .u64 p_c,
    .param .u64 p_h,
    .param .u64 p_w,
    .param .u64 p_kh,
    .param .u64 p_kw,
    .param .u64 p_sh,
    .param .u64 p_sw,
    .param .u64 p_ph,
    .param .u64 p_pw,
    .param .u64 p_oh,
    .param .u64 p_ow
)
{
    .reg .pred %p<8>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<26>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_out];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra AP_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_h];
    ld.param.u64 %rd5, [p_w];
    ld.param.u64 %rd6, [p_oh];
    ld.param.u64 %rd7, [p_ow];

    rem.u64 %rd8, %rd1, %rd7;
    div.u64 %rd9, %rd1, %rd7;
    rem.u64 %rd10, %rd9, %rd6;
    div.u64 %rd9, %rd9, %rd6;
    rem.u64 %rd11, %rd9, %rd3;
    div.u64 %rd12, %rd9, %rd3;

    ld.param.u64 %rd13, [p_kh];
    ld.param.u64 %rd14, [p_kw];
    ld.param.u64 %rd15, [p_sh];
    ld.param.u64 %rd16, [p_sw];
    ld.param.u64 %rd17, [p_ph];
    ld.param.u64 %rd18, [p_pw];
    ld.param.u64 %rd19, [p_in];

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd21, 0;
AP_KY:
    setp.ge.u64 %p2, %rd21, %rd13;
    @%p2 bra AP_END;
    mul.lo.u64 %rd22, %rd10, %rd15;
    add.u64 %rd22, %rd22, %rd21;
    sub.s64 %rd22, %rd22, %rd17;
    setp.lt.s64 %p3, %rd22, 0;
    setp.ge.s64 %p4, %rd22, %rd4;
    or.pred %p3, %p3, %p4;
    @%p3 bra AP_NEXT_KY;

    mov.u64 %rd23, 0;
AP_KX:
    setp.ge.u64 %p5, %rd23, %rd14;
    @%p5 bra AP_NEXT_KY;
    mul.lo.u64 %rd24, %rd8, %rd16;
    add.u64 %rd24, %rd24, %rd23;
    sub.s64 %rd24, %rd24, %rd18;
    setp.lt.s64 %p6, %rd24, 0;
    setp.ge.s64 %p7, %rd24, %rd5;
    or.pred %p6, %p6, %p7;
    @%p6 bra AP_NEXT_KX;

    mul.lo.u64 %rd25, %rd12, %rd3;
    add.u64 %rd25, %rd25, %rd11;
    mul.lo.u64 %rd25, %rd25, %rd4;
    add.u64 %rd25, %rd25, %rd22;
    mul.lo.u64 %rd25, %rd25, %rd5;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd24, %rd25, 2;
    add.u64 %rd24, %rd19, %rd24;
    ld.global.f32 %f2, [%rd24];
    add.f32 %f1, %f1, %f2;

AP_NEXT_KX:
    add.u64 %rd23, %rd23, 1;
    bra AP_KX;
AP_NEXT_KY:
    add.u64 %rd21, %rd21, 1;
    bra AP_KY;

AP_END:
    mul.lo.u64 %rd24, %rd13, %rd14;
    cvt.rn.f32.u64 %f3, %rd24;
    div.rn.f32 %f1, %f1, %f3;
    ld.param.u64 %rd24, [p_out];
    shl.b64 %rd25, %rd1, 2;
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;
AP_DONE:
    ret;
}

.visible .entry ochre_fill_f32(
    .param .u64 p_dst,
    .param .f32 p_val,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<5>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra FILL_DONE;

    ld.param.u64 %rd3, [p_dst];
    ld.param.f32 %f1, [p_val];
    shl.b64 %rd4, %rd1, 2;
    add.u64 %rd3, %rd3, %rd4;
    st.global.f32 [%rd3], %f1;
FILL_DONE:
    ret;
}

.visible .entry ochre_copy_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra CPY_DONE;

    ld.param.u64 %rd3, [p_src];
    ld.param.u64 %rd4, [p_dst];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f1, [%rd3];
    st.global.f32 [%rd4], %f1;
CPY_DONE:
    ret;
}

.visible .entry ochre_add_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra ADDI_DONE;

    ld.param.u64 %rd3, [p_dst];
    ld.param.u64 %rd4, [p_src];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd3], %f1;
ADDI_DONE:
    ret;
}

.visible .entry ochre_mul_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MUL_DONE;

    ld.param.u64 %rd3, [p_a];
    ld.param.u64 %rd4, [p_b];
    ld.param.u64 %rd5, [p_out];
    shl.b64 %rd6, %rd1, 2;
    add.u64 %rd3, %rd3, %rd6;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    mul.f32 %f3, %f1, %f2;
    st.global.f32 [%rd5], %f3;
MUL_DONE:
    ret;
}

.visible .entry ochre_f32_to_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .u16 %rs<2>;
    .reg .b64 %rd<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra BF16_DONE;

    ld.param.u64 %rd3, [p_src];
    ld.param.u64 %rd4, [p_dst];
    shl.b64 %rd5, %rd1, 2;
    shl.b64 %rd6, %rd1, 1;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd6;
    ld.global.u32 %r4, [%rd3];
    shr.u32 %r5, %r4, 16;
    and.b32 %r5, %r5, 1;
    add.u32 %r5, %r5, 32767;
    add.u32 %r4, %r4, %r5;
    shr.u32 %r4, %r4, 16;
    cvt.u16.u32 %rs1, %r4;
    st.global.u16 [%rd4], %rs1;
BF16_DONE:
    ret;
}

.visible .entry ochre_gather_rows_f32(
    .param .u64 p_src,
    .param .u64 p_indices,
    .param .u64 p_dst,
    .param .u64 p_batch,
    .param .u64 p_cols
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<12>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra GR_DONE;

    div.u64 %rd5, %rd1, %rd3;      // row
    rem.u64 %rd6, %rd1, %rd3;      // col
    ld.param.u64 %rd7, [p_indices];
    shl.b64 %rd8, %rd5, 3;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.u64 %rd9, [%rd7];    // src_row

    mul.lo.u64 %rd10, %rd9, %rd3;
    add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2;
    ld.param.u64 %rd11, [p_src];
    add.u64 %rd11, %rd11, %rd10;
    ld.global.f32 %f1, [%rd11];

    ld.param.u64 %rd11, [p_dst];
    shl.b64 %rd10, %rd1, 2;
    add.u64 %rd11, %rd11, %rd10;
    st.global.f32 [%rd11], %f1;
GR_DONE:
    ret;
}

.visible .entry ochre_gather_u64(
    .param .u64 p_src,
    .param .u64 p_indices,
    .param .u64 p_dst,
    .param .u64 p_batch
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<9>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra GU_DONE;

    shl.b64 %rd3, %rd1, 3;
    ld.param.u64 %rd4, [p_indices];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.u64 %rd5, [%rd4];
    shl.b64 %rd5, %rd5, 3;
    ld.param.u64 %rd6, [p_src];
    add.u64 %rd6, %rd6, %rd5;
    ld.global.u64 %rd7, [%rd6];

    ld.param.u64 %rd8, [p_dst];
    add.u64 %rd8, %rd8, %rd3;
    st.global.u64 [%rd8], %rd7;
GU_DONE:
    ret;
}

.visible .entry ochre_add_bias_row_f32(
    .param .u64 p_y,
    .param .u64 p_bias,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra ABR_DONE;

    rem.u64 %rd5, %rd1, %rd3;      // col
    ld.param.u64 %rd6, [p_y];
    ld.param.u64 %rd7, [p_bias];
    shl.b64 %rd8, %rd1, 2;
    add.u64 %rd6, %rd6, %rd8;
    shl.b64 %rd8, %rd5, 2;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd6], %f1;
ABR_DONE:
    ret;
}

.visible .entry ochre_sum_rows_f32(
    .param .u64 p_dy,
    .param .u64 p_db,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // col c
    ld.param.u64 %rd2, [p_cols];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SR_DONE;

    ld.param.u64 %rd3, [p_rows];
    ld.param.u64 %rd4, [p_dy];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd4, %rd4, %rd5;      // &dy[0, c]
    shl.b64 %rd6, %rd2, 2;         // row_stride_bytes

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd7, 0;
SR_LOOP:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra SR_END;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd7, %rd7, 1;
    bra SR_LOOP;
SR_END:
    ld.param.u64 %rd8, [p_db];
    add.u64 %rd8, %rd8, %rd5;
    st.global.f32 [%rd8], %f1;
SR_DONE:
    ret;
}

.visible .entry ochre_act_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_n,
    .param .u32 p_kind
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra AF_DONE;

    ld.param.u64 %rd3, [p_x];
    ld.param.u64 %rd4, [p_out];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f1, [%rd3];
    ld.param.u32 %r4, [p_kind];

    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra AF_RELU;
    setp.eq.u32 %p3, %r4, 1;
    @%p3 bra AF_SIG;
    setp.eq.u32 %p2, %r4, 5;
    @%p2 bra AF_CRELU;
    setp.eq.u32 %p3, %r4, 6;
    @%p3 bra AF_SCRELU;

    // kind == 2: Tanh via ex2
    add.f32 %f2, %f1, %f1;
    mov.f32 %f3, 0fC2200000;       // -40.0
    mov.f32 %f4, 0f42200000;       // +40.0
    max.f32 %f2, %f2, %f3;
    min.f32 %f2, %f2, %f4;
    mov.f32 %f5, 0f3FB8AA3B;       // log2(e)
    mul.f32 %f2, %f2, %f5;
    ex2.approx.f32 %f6, %f2;
    mov.f32 %f7, 0f3F800000;       // 1.0
    sub.f32 %f8, %f6, %f7;
    add.f32 %f9, %f6, %f7;
    div.rn.f32 %f1, %f8, %f9;
    bra AF_STORE;

AF_SIG:
    neg.f32 %f2, %f1;
    mov.f32 %f3, 0fC2A00000;       // -80.0
    mov.f32 %f4, 0f42A00000;       // +80.0
    max.f32 %f2, %f2, %f3;
    min.f32 %f2, %f2, %f4;
    mov.f32 %f5, 0f3FB8AA3B;
    mul.f32 %f2, %f2, %f5;
    ex2.approx.f32 %f6, %f2;
    mov.f32 %f7, 0f3F800000;
    add.f32 %f8, %f7, %f6;
    div.rn.f32 %f1, %f7, %f8;
    bra AF_STORE;

AF_CRELU:
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f3F800000;
    max.f32 %f1, %f1, %f2;
    min.f32 %f1, %f1, %f3;
    bra AF_STORE;

AF_SCRELU:
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f3F800000;
    max.f32 %f1, %f1, %f2;
    min.f32 %f1, %f1, %f3;
    mul.f32 %f1, %f1, %f1;
    bra AF_STORE;

AF_RELU:
    mov.f32 %f2, 0f00000000;
    max.f32 %f1, %f1, %f2;

AF_STORE:
    st.global.f32 [%rd4], %f1;
AF_DONE:
    ret;
}

.visible .entry ochre_act_bwd_f32(
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u64 p_dy,
    .param .u64 p_dx,
    .param .u64 p_n,
    .param .u32 p_kind
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra AB_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_y];
    ld.param.u64 %rd6, [p_dy];
    ld.param.u64 %rd7, [p_dx];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    add.u64 %rd7, %rd7, %rd3;
    ld.global.f32 %f1, [%rd6];     // dy
    ld.param.u32 %r4, [p_kind];

    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra AB_RELU;
    setp.eq.u32 %p3, %r4, 1;
    @%p3 bra AB_SIG;
    setp.eq.u32 %p2, %r4, 5;
    @%p2 bra AB_CRELU;
    setp.eq.u32 %p3, %r4, 6;
    @%p3 bra AB_SCRELU;

    // kind == 2: Tanh bwd: dy * (1 - y*y)
    ld.global.f32 %f2, [%rd5];     // y
    mov.f32 %f3, 0f3F800000;
    mul.f32 %f4, %f2, %f2;
    sub.f32 %f4, %f3, %f4;
    mul.f32 %f1, %f1, %f4;
    bra AB_STORE;

AB_SIG:
    // Sigmoid bwd: dy * y * (1 - y)
    ld.global.f32 %f2, [%rd5];     // y
    mov.f32 %f3, 0f3F800000;
    sub.f32 %f4, %f3, %f2;
    mul.f32 %f4, %f2, %f4;
    mul.f32 %f1, %f1, %f4;
    bra AB_STORE;

AB_CRELU:
    // CReLU bwd: (x > 0 && x < 1) ? dy : 0
    ld.global.f32 %f2, [%rd4];     // x
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f3F800000;
    setp.gt.f32 %p4, %f2, %f3;
    setp.lt.f32 %p5, %f2, %f4;
    and.pred %p4, %p4, %p5;
    selp.f32 %f1, %f1, %f3, %p4;
    bra AB_STORE;

AB_SCRELU:
    // SCReLU bwd: (x > 0 && x < 1) ? (2 * x * dy) : 0
    ld.global.f32 %f2, [%rd4];     // x
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f3F800000;
    setp.gt.f32 %p4, %f2, %f3;
    setp.lt.f32 %p5, %f2, %f4;
    and.pred %p4, %p4, %p5;
    add.f32 %f5, %f2, %f2;
    mul.f32 %f5, %f5, %f1;
    selp.f32 %f1, %f5, %f3, %p4;
    bra AB_STORE;

AB_RELU:
    ld.global.f32 %f2, [%rd4];     // x
    mov.f32 %f3, 0f00000000;
    setp.gt.f32 %p4, %f2, %f3;
    selp.f32 %f1, %f1, %f3, %p4;

AB_STORE:
    st.global.f32 [%rd7], %f1;
AB_DONE:
    ret;
}

.visible .entry ochre_mse_grad_f32(
    .param .u64 p_pred,
    .param .u64 p_target,
    .param .u64 p_dpred,
    .param .u64 p_sq,
    .param .u64 p_n,
    .param .f32 p_scale
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MSE_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_pred];
    ld.param.u64 %rd5, [p_target];
    ld.param.u64 %rd6, [p_dpred];
    ld.param.u64 %rd7, [p_sq];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    add.u64 %rd7, %rd7, %rd3;

    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    ld.param.f32 %f3, [p_scale];
    sub.f32 %f4, %f1, %f2;         // diff
    mul.f32 %f5, %f4, %f3;         // scale * diff
    mul.f32 %f4, %f4, %f4;         // diff * diff
    st.global.f32 [%rd6], %f5;
    st.global.f32 [%rd7], %f4;
MSE_DONE:
    ret;
}

.visible .entry ochre_reduce_sum_add_f32(
    .param .u64 p_src,
    .param .u64 p_accum,
    .param .u64 p_n,
    .param .f32 p_scale
)
{
    .shared .f32 smem_rs[256];
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<5>;

    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r1;         // idx
    ld.param.u64 %rd2, [p_n];
    ld.param.u64 %rd3, [p_src];

    mov.f32 %f1, 0f00000000;
RS_LOOP:
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RS_REDUCE;
    shl.b64 %rd4, %rd1, 2;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f2, [%rd5];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd1, %rd1, 256;
    bra RS_LOOP;

RS_REDUCE:
    mov.u64 %rd6, smem_rs;
    cvt.u64.u32 %rd7, %r1;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
RS_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra RS_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra RS_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd9, %r3;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd6, %rd9;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd8], %f1;
RS_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra RS_TREE;

RS_WRITE:
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra RS_DONE;
    ld.param.u64 %rd9, [p_accum];
    ld.param.f32 %f3, [p_scale];
    ld.global.f32 %f4, [%rd9];
    fma.rn.f32 %f4, %f1, %f3, %f4;
    st.global.f32 [%rd9], %f4;
RS_DONE:
    ret;
}

.visible .entry ochre_reduce_sum_sq_add_f32(
    .param .u64 p_src,
    .param .u64 p_accum,
    .param .u64 p_n
)
{
    .shared .f32 smem_sq[256];
    .reg .pred %p<3>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<11>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %nctaid.x;
    mad.lo.u32 %r6, %r4, 256, %r1;
    cvt.u64.u32 %rd1, %r6;
    mul.lo.u32 %r6, %r5, 256;
    cvt.u64.u32 %rd10, %r6;        // grid stride
    ld.param.u64 %rd2, [p_n];
    ld.param.u64 %rd3, [p_src];

    mov.f32 %f1, 0f00000000;
RSQ_LOOP:
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RSQ_REDUCE;
    shl.b64 %rd4, %rd1, 2;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u64 %rd1, %rd1, %rd10;
    bra RSQ_LOOP;

RSQ_REDUCE:
    mov.u64 %rd6, smem_sq;
    cvt.u64.u32 %rd7, %r1;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
RSQ_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra RSQ_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra RSQ_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd9, %r3;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd6, %rd9;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd8], %f1;
RSQ_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra RSQ_TREE;

RSQ_WRITE:
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra RSQ_DONE;
    ld.param.u64 %rd9, [p_accum];
    atom.global.add.f32 %f3, [%rd9], %f1;
RSQ_DONE:
    ret;
}

.visible .entry ochre_clip_scale_f32(
    .param .u64 p_grad,
    .param .u64 p_norm_sq,
    .param .f32 p_max_norm,
    .param .u64 p_n
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra CS_DONE;

    ld.param.u64 %rd3, [p_norm_sq];
    ld.global.f32 %f1, [%rd3];
    sqrt.rn.f32 %f2, %f1;          // total_norm
    ld.param.f32 %f3, [p_max_norm];
    setp.le.f32 %p2, %f2, %f3;
    @%p2 bra CS_DONE;

    mov.f32 %f4, 0f358637BD;       // 1e-6
    add.f32 %f5, %f2, %f4;
    div.rn.f32 %f5, %f3, %f5;      // scale = max_norm / (total_norm + 1e-6)

    ld.param.u64 %rd4, [p_grad];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f6, [%rd4];
    mul.f32 %f6, %f6, %f5;
    st.global.f32 [%rd4], %f6;
CS_DONE:
    ret;
}

.visible .entry ochre_sgd_step_f32(
    .param .u64 p_param,
    .param .u64 p_grad,
    .param .u64 p_vel,
    .param .u64 p_n,
    .param .f32 p_lr,
    .param .f32 p_mom,
    .param .f32 p_wd,
    .param .u32 p_has_mom
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<9>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SGD_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_param];
    ld.param.u64 %rd5, [p_grad];
    ld.param.u64 %rd6, [p_vel];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;

    ld.global.f32 %f1, [%rd4];     // param
    ld.global.f32 %f2, [%rd5];     // grad
    ld.param.f32 %f3, [p_lr];
    ld.param.f32 %f4, [p_mom];
    ld.param.f32 %f5, [p_wd];
    ld.param.u32 %r4, [p_has_mom];

    fma.rn.f32 %f6, %f5, %f1, %f2; // g = grad + wd * param
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra SGD_NO_MOM;
    ld.global.f32 %f7, [%rd6];     // vel
    fma.rn.f32 %f6, %f7, %f4, %f6; // v = vel * mom + g
    st.global.f32 [%rd6], %f6;
SGD_NO_MOM:
    mul.f32 %f8, %f3, %f6;
    sub.f32 %f1, %f1, %f8;
    st.global.f32 [%rd4], %f1;
SGD_DONE:
    ret;
}

.visible .entry ochre_adam_step_f32(
    .param .u64 p_param,
    .param .u64 p_grad,
    .param .u64 p_m,
    .param .u64 p_v,
    .param .u64 p_n,
    .param .f32 p_lr,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .f32 p_inv_bc1,
    .param .f32 p_inv_bc2
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<18>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra AD_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_param];
    ld.param.u64 %rd5, [p_grad];
    ld.param.u64 %rd6, [p_m];
    ld.param.u64 %rd7, [p_v];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    add.u64 %rd7, %rd7, %rd3;

    ld.global.f32 %f1, [%rd4];     // param
    ld.global.f32 %f2, [%rd5];     // grad
    ld.global.f32 %f3, [%rd6];     // m
    ld.global.f32 %f4, [%rd7];     // v

    ld.param.f32 %f5, [p_lr];
    ld.param.f32 %f6, [p_beta1];
    ld.param.f32 %f7, [p_beta2];
    ld.param.f32 %f8, [p_eps];
    ld.param.f32 %f9, [p_wd];
    ld.param.f32 %f10, [p_inv_bc1];
    ld.param.f32 %f11, [p_inv_bc2];

    // Coupled L2 weight decay: g = grad + wd * param
    fma.rn.f32 %f2, %f9, %f1, %f2;

    mov.f32 %f12, 0f3F800000;
    sub.f32 %f13, %f12, %f6;
    mul.f32 %f3, %f3, %f6;
    fma.rn.f32 %f3, %f13, %f2, %f3;

    sub.f32 %f14, %f12, %f7;
    mul.f32 %f15, %f2, %f2;
    mul.f32 %f4, %f4, %f7;
    fma.rn.f32 %f4, %f14, %f15, %f4;

    st.global.f32 [%rd6], %f3;
    st.global.f32 [%rd7], %f4;

    mul.f32 %f13, %f3, %f10;
    mul.f32 %f14, %f4, %f11;
    sqrt.rn.f32 %f14, %f14;
    add.f32 %f14, %f14, %f8;
    div.rn.f32 %f17, %f13, %f14;
    mul.f32 %f17, %f17, %f5;
    sub.f32 %f1, %f1, %f17;
    st.global.f32 [%rd4], %f1;
AD_DONE:
    ret;
}

.visible .entry ochre_nhwc_to_nchw_bias_f32(
    .param .u64 p_ymat,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_spatial,
    .param .u32 p_has_bias
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // nchw idx
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_spatial];
    mul.lo.u64 %rd5, %rd2, %rd3;
    mul.lo.u64 %rd5, %rd5, %rd4;
    setp.ge.u64 %p1, %rd1, %rd5;
    @%p1 bra N2C_DONE;

    rem.u64 %rd6, %rd1, %rd4;      // s
    div.u64 %rd7, %rd1, %rd4;
    rem.u64 %rd8, %rd7, %rd3;      // oc
    div.u64 %rd9, %rd7, %rd3;      // b

    // y_idx = (b * spatial + s) * c + oc
    mul.lo.u64 %rd10, %rd9, %rd4;
    add.u64 %rd10, %rd10, %rd6;
    mul.lo.u64 %rd10, %rd10, %rd3;
    add.u64 %rd10, %rd10, %rd8;
    shl.b64 %rd10, %rd10, 2;
    ld.param.u64 %rd11, [p_ymat];
    add.u64 %rd11, %rd11, %rd10;
    ld.global.f32 %f1, [%rd11];

    ld.param.u32 %r4, [p_has_bias];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra N2C_STORE;
    ld.param.u64 %rd12, [p_bias];
    shl.b64 %rd10, %rd8, 2;
    add.u64 %rd12, %rd12, %rd10;
    ld.global.f32 %f2, [%rd12];
    add.f32 %f1, %f1, %f2;

N2C_STORE:
    ld.param.u64 %rd13, [p_out];
    shl.b64 %rd10, %rd1, 2;
    add.u64 %rd13, %rd13, %rd10;
    st.global.f32 [%rd13], %f1;
N2C_DONE:
    ret;
}

.visible .entry ochre_nchw_to_nhwc_f32(
    .param .u64 p_nchw,
    .param .u64 p_nhwc,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_spatial
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<13>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_spatial];
    mul.lo.u64 %rd5, %rd2, %rd3;
    mul.lo.u64 %rd5, %rd5, %rd4;
    setp.ge.u64 %p1, %rd1, %rd5;
    @%p1 bra C2N_DONE;

    rem.u64 %rd6, %rd1, %rd4;      // s
    div.u64 %rd7, %rd1, %rd4;
    rem.u64 %rd8, %rd7, %rd3;      // oc
    div.u64 %rd9, %rd7, %rd3;      // b

    ld.param.u64 %rd10, [p_nchw];
    shl.b64 %rd11, %rd1, 2;
    add.u64 %rd10, %rd10, %rd11;
    ld.global.f32 %f1, [%rd10];

    mul.lo.u64 %rd11, %rd9, %rd4;
    add.u64 %rd11, %rd11, %rd6;
    mul.lo.u64 %rd11, %rd11, %rd3;
    add.u64 %rd11, %rd11, %rd8;
    shl.b64 %rd11, %rd11, 2;
    ld.param.u64 %rd12, [p_nhwc];
    add.u64 %rd12, %rd12, %rd11;
    st.global.f32 [%rd12], %f1;
C2N_DONE:
    ret;
}

// Fast 3D-grid ZERO-division NHWC -> NCHW + optional bias: grid = (ceil(spatial/256), c, batch)
.visible .entry ochre_nhwc_to_nchw_bias_3d_f32(
    .param .u64 p_ymat,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 p_c,
    .param .u32 p_spatial,
    .param .u32 p_has_bias
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // s
    ld.param.u32 %r6, [p_spatial];
    setp.ge.u32 %p1, %r3, %r6;
    @%p1 bra N2C3_DONE;

    mov.u32 %r4, %ctaid.y;          // oc
    mov.u32 %r5, %ctaid.z;          // b
    ld.param.u32 %r7, [p_c];

    mad.lo.u32 %r8, %r5, %r6, %r3;  // b * spatial + s
    mul.wide.u32 %rd1, %r8, %r7;
    cvt.u64.u32 %rd2, %r4;
    add.u64 %rd1, %rd1, %rd2;
    shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd3, [p_ymat];
    add.u64 %rd3, %rd3, %rd1;
    ld.global.nc.f32 %f1, [%rd3];

    ld.param.u32 %r8, [p_has_bias];
    setp.eq.u32 %p2, %r8, 0;
    @%p2 bra N2C3_STORE;
    ld.param.u64 %rd4, [p_bias];
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;

N2C3_STORE:
    mad.lo.u32 %r8, %r5, %r7, %r4;  // b * c + oc
    mul.wide.u32 %rd1, %r8, %r6;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd1, %rd1, %rd5;
    shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd4, [p_out];
    add.u64 %rd4, %rd4, %rd1;
    st.global.f32 [%rd4], %f1;
N2C3_DONE:
    ret;
}

// Fast 3D-grid ZERO-division NCHW -> NHWC: grid = (ceil(spatial/256), c, batch)
.visible .entry ochre_nchw_to_nhwc_3d_f32(
    .param .u64 p_nchw,
    .param .u64 p_nhwc,
    .param .u32 p_c,
    .param .u32 p_spatial
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<5>;
    .reg .f32 %f1;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;  // s
    ld.param.u32 %r6, [p_spatial];
    setp.ge.u32 %p1, %r3, %r6;
    @%p1 bra C2N3_DONE;

    mov.u32 %r4, %ctaid.y;          // oc
    mov.u32 %r5, %ctaid.z;          // b
    ld.param.u32 %r7, [p_c];

    mad.lo.u32 %r8, %r5, %r7, %r4;  // b * c + oc
    mul.wide.u32 %rd1, %r8, %r6;
    cvt.u64.u32 %rd2, %r3;
    add.u64 %rd1, %rd1, %rd2;
    shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd3, [p_nchw];
    add.u64 %rd3, %rd3, %rd1;
    ld.global.nc.f32 %f1, [%rd3];

    mad.lo.u32 %r8, %r5, %r6, %r3;  // b * spatial + s
    mul.wide.u32 %rd1, %r8, %r7;
    cvt.u64.u32 %rd4, %r4;
    add.u64 %rd1, %rd1, %rd4;
    shl.b64 %rd1, %rd1, 2;
    ld.param.u64 %rd3, [p_nhwc];
    add.u64 %rd3, %rd3, %rd1;
    st.global.f32 [%rd3], %f1;
C2N3_DONE:
    ret;
}

.visible .entry ochre_sum_nchw_channel_f32(
    .param .u64 p_dy,
    .param .u64 p_db,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_spatial
)
{
    .shared .f32 smem_sc[256];
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<3>;

    mov.u32 %r4, %ctaid.x;         // ch
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;         // ch u64
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_spatial];
    mul.lo.u64 %rd5, %rd2, %rd4;   // m = batch * spatial
    ld.param.u64 %rd6, [p_dy];

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd7, %r1;         // idx
SC_LOOP:
    setp.ge.u64 %p1, %rd7, %rd5;
    @%p1 bra SC_REDUCE;
    div.u64 %rd8, %rd7, %rd4;      // b
    rem.u64 %rd9, %rd7, %rd4;      // s
    mul.lo.u64 %rd10, %rd8, %rd3;
    add.u64 %rd10, %rd10, %rd1;
    mul.lo.u64 %rd10, %rd10, %rd4;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.f32 %f2, [%rd10];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd7, %rd7, 256;
    bra SC_LOOP;

SC_REDUCE:
    mov.u64 %rd11, smem_sc;
    cvt.u64.u32 %rd12, %r1;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd11, %rd12;
    st.shared.f32 [%rd12], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
SC_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra SC_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra SC_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd13, %r3;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd11, %rd13;
    ld.shared.f32 %f2, [%rd13];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd12], %f1;
SC_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SC_TREE;

SC_WRITE:
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra SC_DONE;
    ld.param.u64 %rd13, [p_db];
    shl.b64 %rd10, %rd1, 2;
    add.u64 %rd13, %rd13, %rd10;
    st.global.f32 [%rd13], %f1;
SC_DONE:
    ret;
}

.visible .entry ochre_bn2d_fwd_train_f32(
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_beta,
    .param .u64 p_rm,
    .param .u64 p_rv,
    .param .u64 p_out,
    .param .u64 p_smean,
    .param .u64 p_sinv,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_plane,
    .param .f32 p_eps,
    .param .f32 p_mom,
    .param .u32 p_has_affine
)
{
    .shared .f32 smem_bn[256];
    .reg .pred %p<5>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;

    mov.u32 %r4, %ctaid.x;         // ch
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;         // ch u64
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_plane];
    mul.lo.u64 %rd5, %rd2, %rd4;   // m = batch * plane
    ld.param.u64 %rd6, [p_x];

    // Pass 1: sum
    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd7, %r1;
BNF_SUM:
    setp.ge.u64 %p1, %rd7, %rd5;
    @%p1 bra BNF_SUM_RED;
    div.u64 %rd8, %rd7, %rd4;
    rem.u64 %rd9, %rd7, %rd4;
    mul.lo.u64 %rd10, %rd8, %rd3;
    add.u64 %rd10, %rd10, %rd1;
    mul.lo.u64 %rd10, %rd10, %rd4;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.f32 %f2, [%rd10];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd7, %rd7, 256;
    bra BNF_SUM;

BNF_SUM_RED:
    mov.u64 %rd11, smem_bn;
    cvt.u64.u32 %rd12, %r1;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd11, %rd12;
    st.shared.f32 [%rd12], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
BNF_S_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra BNF_MU;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra BNF_S_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd13, %r3;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd11, %rd13;
    ld.shared.f32 %f2, [%rd13];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd12], %f1;
BNF_S_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra BNF_S_TREE;

BNF_MU:
    ld.shared.f32 %f3, [%rd11];    // total_sum
    cvt.rn.f32.u64 %f4, %rd5;      // m_f32
    div.rn.f32 %f5, %f3, %f4;      // mu
    bar.sync 0;

    // Pass 2: variance sum
    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd7, %r1;
BNF_VAR:
    setp.ge.u64 %p1, %rd7, %rd5;
    @%p1 bra BNF_VAR_RED;
    div.u64 %rd8, %rd7, %rd4;
    rem.u64 %rd9, %rd7, %rd4;
    mul.lo.u64 %rd10, %rd8, %rd3;
    add.u64 %rd10, %rd10, %rd1;
    mul.lo.u64 %rd10, %rd10, %rd4;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.f32 %f2, [%rd10];
    sub.f32 %f6, %f2, %f5;
    fma.rn.f32 %f1, %f6, %f6, %f1;
    add.u64 %rd7, %rd7, 256;
    bra BNF_VAR;

BNF_VAR_RED:
    st.shared.f32 [%rd12], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
BNF_V_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra BNF_STATS;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra BNF_V_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd13, %r3;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd11, %rd13;
    ld.shared.f32 %f2, [%rd13];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd12], %f1;
BNF_V_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra BNF_V_TREE;

BNF_STATS:
    ld.shared.f32 %f6, [%rd11];    // sq
    div.rn.f32 %f7, %f6, %f4;      // var = sq / m
    ld.param.f32 %f8, [p_eps];
    add.f32 %f9, %f7, %f8;
    sqrt.rn.f32 %f9, %f9;
    mov.f32 %f10, 0f3F800000;
    div.rn.f32 %f11, %f10, %f9;    // inv_std

    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra BNF_NORM;
    shl.b64 %rd14, %rd1, 2;
    ld.param.u64 %rd15, [p_smean];
    add.u64 %rd15, %rd15, %rd14;
    st.global.f32 [%rd15], %f5;
    ld.param.u64 %rd15, [p_sinv];
    add.u64 %rd15, %rd15, %rd14;
    st.global.f32 [%rd15], %f11;

    // unbiased_var
    mov.f32 %f12, %f7;
    setp.le.u64 %p3, %rd5, 1;
    @%p3 bra BNF_UP_RUN;
    sub.u64 %rd13, %rd5, 1;
    cvt.rn.f32.u64 %f13, %rd13;
    div.rn.f32 %f12, %f6, %f13;
BNF_UP_RUN:
    ld.param.f32 %f13, [p_mom];
    sub.f32 %f14, %f10, %f13;      // 1 - mom
    ld.param.u64 %rd15, [p_rm];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f15, [%rd15];
    mul.f32 %f15, %f15, %f14;
    fma.rn.f32 %f15, %f13, %f5, %f15;
    st.global.f32 [%rd15], %f15;

    ld.param.u64 %rd15, [p_rv];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f15, [%rd15];
    mul.f32 %f15, %f15, %f14;
    fma.rn.f32 %f15, %f13, %f12, %f15;
    st.global.f32 [%rd15], %f15;

BNF_NORM:
    mov.f32 %f12, 0f3F800000;      // gamma = 1
    mov.f32 %f13, 0f00000000;      // beta = 0
    ld.param.u32 %r5, [p_has_affine];
    setp.eq.u32 %p4, %r5, 0;
    @%p4 bra BNF_OUT_LOOP;
    shl.b64 %rd14, %rd1, 2;
    ld.param.u64 %rd15, [p_gamma];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f12, [%rd15];
    ld.param.u64 %rd15, [p_beta];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f13, [%rd15];

BNF_OUT_LOOP:
    ld.param.u64 %rd15, [p_out];
    cvt.u64.u32 %rd7, %r1;
BNF_OUT:
    setp.ge.u64 %p1, %rd7, %rd5;
    @%p1 bra BNF_DONE;
    div.u64 %rd8, %rd7, %rd4;
    rem.u64 %rd9, %rd7, %rd4;
    mul.lo.u64 %rd10, %rd8, %rd3;
    add.u64 %rd10, %rd10, %rd1;
    mul.lo.u64 %rd10, %rd10, %rd4;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd13, %rd6, %rd10;
    ld.global.f32 %f2, [%rd13];
    sub.f32 %f6, %f2, %f5;
    mul.f32 %f6, %f6, %f11;        // x_hat
    fma.rn.f32 %f6, %f6, %f12, %f13;
    add.u64 %rd13, %rd15, %rd10;
    st.global.f32 [%rd13], %f6;
    add.u64 %rd7, %rd7, 256;
    bra BNF_OUT;
BNF_DONE:
    ret;
}

.visible .entry ochre_bn2d_fwd_eval_f32(
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_beta,
    .param .u64 p_rm,
    .param .u64 p_rv,
    .param .u64 p_out,
    .param .u64 p_total,
    .param .u64 p_c,
    .param .u64 p_plane,
    .param .f32 p_eps,
    .param .u32 p_has_affine
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
    .reg .f32 %f<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra BNE_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_plane];
    div.u64 %rd5, %rd1, %rd4;
    rem.u64 %rd5, %rd5, %rd3;      // ch
    shl.b64 %rd6, %rd5, 2;

    ld.param.u64 %rd7, [p_rm];
    add.u64 %rd7, %rd7, %rd6;
    ld.global.f32 %f1, [%rd7];     // mu
    ld.param.u64 %rd7, [p_rv];
    add.u64 %rd7, %rd7, %rd6;
    ld.global.f32 %f2, [%rd7];     // var
    ld.param.f32 %f3, [p_eps];
    add.f32 %f2, %f2, %f3;
    sqrt.rn.f32 %f2, %f2;
    mov.f32 %f4, 0f3F800000;
    div.rn.f32 %f5, %f4, %f2;      // inv_std

    mov.f32 %f6, 0f3F800000;       // g
    mov.f32 %f7, 0f00000000;       // b
    ld.param.u32 %r4, [p_has_affine];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra BNE_COMP;
    ld.param.u64 %rd8, [p_gamma];
    add.u64 %rd8, %rd8, %rd6;
    ld.global.f32 %f6, [%rd8];
    ld.param.u64 %rd8, [p_beta];
    add.u64 %rd8, %rd8, %rd6;
    ld.global.f32 %f7, [%rd8];

BNE_COMP:
    shl.b64 %rd9, %rd1, 2;
    ld.param.u64 %rd10, [p_x];
    add.u64 %rd10, %rd10, %rd9;
    ld.global.f32 %f8, [%rd10];
    sub.f32 %f9, %f8, %f1;
    mul.f32 %f9, %f9, %f5;
    fma.rn.f32 %f9, %f9, %f6, %f7;
    ld.param.u64 %rd10, [p_out];
    add.u64 %rd10, %rd10, %rd9;
    st.global.f32 [%rd10], %f9;
BNE_DONE:
    ret;
}

.visible .entry ochre_bn2d_bwd_f32(
    .param .u64 p_x,
    .param .u64 p_dy,
    .param .u64 p_gamma,
    .param .u64 p_smean,
    .param .u64 p_sinv,
    .param .u64 p_dx,
    .param .u64 p_dg,
    .param .u64 p_db,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_plane,
    .param .u32 p_has_affine,
    .param .u32 p_need_dx
)
{
    .shared .f32 smem_bdy[256];
    .shared .f32 smem_bdyx[256];
    .reg .pred %p<5>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<16>;

    mov.u32 %r4, %ctaid.x;         // ch
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_plane];
    mul.lo.u64 %rd5, %rd2, %rd4;   // m
    ld.param.u64 %rd6, [p_x];
    ld.param.u64 %rd7, [p_dy];

    shl.b64 %rd14, %rd1, 2;
    ld.param.u64 %rd15, [p_smean];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f3, [%rd15];    // mu
    ld.param.u64 %rd15, [p_sinv];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f4, [%rd15];    // inv_std

    mov.f32 %f1, 0f00000000;       // sum_dy
    mov.f32 %f2, 0f00000000;       // sum_dy_xhat
    cvt.u64.u32 %rd8, %r1;
BNB_SUM:
    setp.ge.u64 %p1, %rd8, %rd5;
    @%p1 bra BNB_RED;
    div.u64 %rd9, %rd8, %rd4;
    rem.u64 %rd10, %rd8, %rd4;
    mul.lo.u64 %rd11, %rd9, %rd3;
    add.u64 %rd11, %rd11, %rd1;
    mul.lo.u64 %rd11, %rd11, %rd4;
    add.u64 %rd11, %rd11, %rd10;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd6, %rd11;
    add.u64 %rd13, %rd7, %rd11;
    ld.global.f32 %f5, [%rd12];    // x
    ld.global.f32 %f6, [%rd13];    // dy
    sub.f32 %f7, %f5, %f3;
    mul.f32 %f7, %f7, %f4;         // x_hat
    add.f32 %f1, %f1, %f6;
    fma.rn.f32 %f2, %f6, %f7, %f2;
    add.u64 %rd8, %rd8, 256;
    bra BNB_SUM;

BNB_RED:
    mov.u64 %rd12, smem_bdy;
    mov.u64 %rd13, smem_bdyx;
    cvt.u64.u32 %rd16, %r1;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd12, %rd16;
    st.shared.f32 [%rd17], %f1;
    add.u64 %rd17, %rd13, %rd16;
    st.shared.f32 [%rd17], %f2;
    bar.sync 0;

    mov.u32 %r2, 128;
BNB_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra BNB_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra BNB_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd17, %r3;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd11, %rd12, %rd17;
    ld.shared.f32 %f5, [%rd11];
    add.f32 %f1, %f1, %f5;
    add.u64 %rd11, %rd12, %rd16;
    st.shared.f32 [%rd11], %f1;

    add.u64 %rd11, %rd13, %rd17;
    ld.shared.f32 %f6, [%rd11];
    add.f32 %f2, %f2, %f6;
    add.u64 %rd11, %rd13, %rd16;
    st.shared.f32 [%rd11], %f2;
BNB_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra BNB_TREE;

BNB_WRITE:
    ld.shared.f32 %f8, [%rd12];    // total_sum_dy
    ld.shared.f32 %f9, [%rd13];    // total_sum_dy_xhat

    ld.param.u32 %r5, [p_has_affine];
    setp.ne.u32 %p1, %r1, 0;
    setp.eq.u32 %p3, %r5, 0;
    or.pred %p1, %p1, %p3;
    @%p1 bra BNB_DX_CHECK;
    ld.param.u64 %rd15, [p_dg];
    add.u64 %rd15, %rd15, %rd14;
    st.global.f32 [%rd15], %f9;
    ld.param.u64 %rd15, [p_db];
    add.u64 %rd15, %rd15, %rd14;
    st.global.f32 [%rd15], %f8;

BNB_DX_CHECK:
    ld.param.u32 %r3, [p_need_dx];
    setp.eq.u32 %p4, %r3, 0;
    @%p4 bra BNB_DONE;

    mov.f32 %f10, 0f3F800000;      // gamma = 1
    setp.eq.u32 %p3, %r5, 0;
    @%p3 bra BNB_DX_INIT;
    ld.param.u64 %rd15, [p_gamma];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f10, [%rd15];

BNB_DX_INIT:
    cvt.rn.f32.u64 %f11, %rd5;     // m_f32
    mul.f32 %f12, %f10, %f4;
    div.rn.f32 %f12, %f12, %f11;   // scale = g * inv_std / m
    ld.param.u64 %rd15, [p_dx];
    cvt.u64.u32 %rd8, %r1;
BNB_DX_LOOP:
    setp.ge.u64 %p1, %rd8, %rd5;
    @%p1 bra BNB_DONE;
    div.u64 %rd9, %rd8, %rd4;
    rem.u64 %rd10, %rd8, %rd4;
    mul.lo.u64 %rd11, %rd9, %rd3;
    add.u64 %rd11, %rd11, %rd1;
    mul.lo.u64 %rd11, %rd11, %rd4;
    add.u64 %rd11, %rd11, %rd10;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd6, %rd11;
    add.u64 %rd13, %rd7, %rd11;
    ld.global.f32 %f5, [%rd12];    // x
    ld.global.f32 %f6, [%rd13];    // dy
    sub.f32 %f7, %f5, %f3;
    mul.f32 %f7, %f7, %f4;         // x_hat
    mul.f32 %f13, %f11, %f6;       // m * dy
    sub.f32 %f13, %f13, %f8;       // m * dy - sum_dy
    mul.f32 %f14, %f7, %f9;        // x_hat * sum_dy_xhat
    sub.f32 %f13, %f13, %f14;
    mul.f32 %f15, %f12, %f13;
    add.u64 %rd17, %rd15, %rd11;
    st.global.f32 [%rd17], %f15;
    add.u64 %rd8, %rd8, 256;
    bra BNB_DX_LOOP;
BNB_DONE:
    ret;
}

.visible .entry ochre_max_pool2d_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_argmax,
    .param .u64 p_dx,
    .param .u64 p_total_out
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_out];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MPB_DONE;

    ld.param.u64 %rd3, [p_argmax];
    shl.b64 %rd4, %rd1, 3;
    add.u64 %rd3, %rd3, %rd4;
    ld.global.u64 %rd5, [%rd3];
    mov.u64 %rd6, 18446744073709551615;
    setp.eq.u64 %p2, %rd5, %rd6;
    @%p2 bra MPB_DONE;

    ld.param.u64 %rd7, [p_dy];
    shl.b64 %rd4, %rd1, 2;
    add.u64 %rd7, %rd7, %rd4;
    ld.global.f32 %f1, [%rd7];

    ld.param.u64 %rd8, [p_dx];
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd8, %rd8, %rd5;
    atom.global.add.f32 %f2, [%rd8], %f1;
MPB_DONE:
    ret;
}

.visible .entry ochre_global_avg_pool2d_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bc_total,
    .param .u64 p_plane
)
{
    .shared .f32 smem_gap[128];
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
    .reg .f32 %f<4>;

    mov.u32 %r4, %ctaid.x;         // bc
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_bc_total];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra GAPF_DONE;

    ld.param.u64 %rd3, [p_plane];
    ld.param.u64 %rd4, [p_x];
    mul.lo.u64 %rd5, %rd1, %rd3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd4, %rd4, %rd5;      // &x[bc * plane]

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd6, %r1;
GAPF_LOOP:
    setp.ge.u64 %p1, %rd6, %rd3;
    @%p1 bra GAPF_RED;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.f32 %f2, [%rd7];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd6, %rd6, 128;
    bra GAPF_LOOP;

GAPF_RED:
    mov.u64 %rd8, smem_gap;
    cvt.u64.u32 %rd9, %r1;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd8, %rd9;
    st.shared.f32 [%rd9], %f1;
    bar.sync 0;

    mov.u32 %r2, 64;
GAPF_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra GAPF_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra GAPF_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd10, %r3;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd8, %rd10;
    ld.shared.f32 %f2, [%rd10];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd9], %f1;
GAPF_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra GAPF_TREE;

GAPF_WRITE:
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra GAPF_DONE;
    cvt.rn.f32.u64 %f3, %rd3;
    div.rn.f32 %f1, %f1, %f3;
    ld.param.u64 %rd10, [p_out];
    shl.b64 %rd7, %rd1, 2;
    add.u64 %rd10, %rd10, %rd7;
    st.global.f32 [%rd10], %f1;
GAPF_DONE:
    ret;
}

.visible .entry ochre_global_avg_pool2d_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_dx,
    .param .u64 p_total_in,
    .param .u64 p_plane
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_in];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra GAPB_DONE;

    ld.param.u64 %rd3, [p_plane];
    div.u64 %rd4, %rd1, %rd3;      // bc
    ld.param.u64 %rd5, [p_dy];
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.f32 %f1, [%rd5];
    cvt.rn.f32.u64 %f2, %rd3;
    div.rn.f32 %f1, %f1, %f2;

    ld.param.u64 %rd7, [p_dx];
    shl.b64 %rd6, %rd1, 2;
    add.u64 %rd7, %rd7, %rd6;
    st.global.f32 [%rd7], %f1;
GAPB_DONE:
    ret;
}

.visible .entry ochre_row_layernorm_bwd_dx_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_mean,
    .param .u64 p_rstd,
    .param .u64 p_dx,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u32 p_has_gamma
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<15>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // row
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra LNBX_DONE;

    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd1, %rd3;
    shl.b64 %rd4, %rd4, 2;
    ld.param.u64 %rd5, [p_dy];
    ld.param.u64 %rd6, [p_x];
    ld.param.u64 %rd7, [p_dx];
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd6, %rd6, %rd4;
    add.u64 %rd7, %rd7, %rd4;

    shl.b64 %rd8, %rd1, 2;
    ld.param.u64 %rd9, [p_mean];
    add.u64 %rd9, %rd9, %rd8;
    ld.global.f32 %f1, [%rd9];     // mean
    ld.param.u64 %rd9, [p_rstd];
    add.u64 %rd9, %rd9, %rd8;
    ld.global.f32 %f2, [%rd9];     // rstd

    ld.param.u64 %rd10, [p_gamma];
    ld.param.u32 %r4, [p_has_gamma];

    mov.f32 %f3, 0f00000000;       // sum_dyg
    mov.f32 %f4, 0f00000000;       // sum_dyg_xhat
    mov.u64 %rd11, 0;
LNBX_S:
    setp.ge.u64 %p2, %rd11, %rd3;
    @%p2 bra LNBX_S_END;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f5, [%rd13];    // dy
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f6, [%rd13];    // x
    mov.f32 %f7, 0f3F800000;
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra LNBX_NG1;
    add.u64 %rd14, %rd10, %rd12;
    ld.global.f32 %f7, [%rd14];
LNBX_NG1:
    mul.f32 %f8, %f5, %f7;         // dyg
    sub.f32 %f9, %f6, %f1;
    mul.f32 %f9, %f9, %f2;         // xhat
    add.f32 %f3, %f3, %f8;
    fma.rn.f32 %f4, %f8, %f9, %f4;
    add.u64 %rd11, %rd11, 1;
    bra LNBX_S;
LNBX_S_END:

    cvt.rn.f32.u64 %f10, %rd3;     // cols_f
    div.rn.f32 %f11, %f2, %f10;    // rstd / cols
    mov.u64 %rd11, 0;
LNBX_W:
    setp.ge.u64 %p2, %rd11, %rd3;
    @%p2 bra LNBX_DONE;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f5, [%rd13];
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f6, [%rd13];
    mov.f32 %f7, 0f3F800000;
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra LNBX_NG2;
    add.u64 %rd14, %rd10, %rd12;
    ld.global.f32 %f7, [%rd14];
LNBX_NG2:
    mul.f32 %f8, %f5, %f7;
    sub.f32 %f9, %f6, %f1;
    mul.f32 %f9, %f9, %f2;
    mul.f32 %f12, %f10, %f8;
    sub.f32 %f12, %f12, %f3;
    mul.f32 %f13, %f9, %f4;
    sub.f32 %f12, %f12, %f13;
    mul.f32 %f14, %f11, %f12;
    add.u64 %rd13, %rd7, %rd12;
    st.global.f32 [%rd13], %f14;
    add.u64 %rd11, %rd11, 1;
    bra LNBX_W;
LNBX_DONE:
    ret;
}

.visible .entry ochre_row_layernorm_bwd_dgb_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_mean,
    .param .u64 p_rstd,
    .param .u64 p_dg,
    .param .u64 p_db,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u32 p_has_gamma,
    .param .u32 p_has_beta
)
{
    .reg .pred %p<5>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<8>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // col
    ld.param.u64 %rd2, [p_cols];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra LNBG_DONE;

    ld.param.u64 %rd3, [p_rows];
    ld.param.u64 %rd4, [p_dy];
    ld.param.u64 %rd5, [p_x];
    ld.param.u64 %rd6, [p_mean];
    ld.param.u64 %rd7, [p_rstd];

    shl.b64 %rd8, %rd1, 2;
    add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd5, %rd5, %rd8;
    shl.b64 %rd9, %rd2, 2;         // row_stride

    mov.f32 %f1, 0f00000000;       // sum_dg
    mov.f32 %f2, 0f00000000;       // sum_db
    mov.u64 %rd10, 0;
LNBG_LOOP:
    setp.ge.u64 %p2, %rd10, %rd3;
    @%p2 bra LNBG_END;
    ld.global.f32 %f3, [%rd4];     // dy
    ld.global.f32 %f4, [%rd5];     // x
    shl.b64 %rd11, %rd10, 2;
    add.u64 %rd12, %rd6, %rd11;
    ld.global.f32 %f5, [%rd12];    // mean
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f32 %f6, [%rd12];    // rstd
    sub.f32 %f7, %f4, %f5;
    mul.f32 %f7, %f7, %f6;         // xhat
    fma.rn.f32 %f1, %f3, %f7, %f1;
    add.f32 %f2, %f2, %f3;
    add.u64 %rd4, %rd4, %rd9;
    add.u64 %rd5, %rd5, %rd9;
    add.u64 %rd10, %rd10, 1;
    bra LNBG_LOOP;

LNBG_END:
    ld.param.u32 %r4, [p_has_gamma];
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra LNBG_B;
    ld.param.u64 %rd13, [p_dg];
    add.u64 %rd13, %rd13, %rd8;
    st.global.f32 [%rd13], %f1;
LNBG_B:
    ld.param.u32 %r5, [p_has_beta];
    setp.eq.u32 %p4, %r5, 0;
    @%p4 bra LNBG_DONE;
    ld.param.u64 %rd13, [p_db];
    add.u64 %rd13, %rd13, %rd8;
    st.global.f32 [%rd13], %f2;
LNBG_DONE:
    ret;
}

.visible .entry ochre_row_rmsnorm_bwd_dx_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_rstd,
    .param .u64 p_dx,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<11>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RNBX_DONE;

    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd1, %rd3;
    shl.b64 %rd4, %rd4, 2;
    ld.param.u64 %rd5, [p_dy];
    ld.param.u64 %rd6, [p_x];
    ld.param.u64 %rd7, [p_dx];
    ld.param.u64 %rd8, [p_gamma];
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd6, %rd6, %rd4;
    add.u64 %rd7, %rd7, %rd4;

    shl.b64 %rd9, %rd1, 2;
    ld.param.u64 %rd10, [p_rstd];
    add.u64 %rd10, %rd10, %rd9;
    ld.global.f32 %f1, [%rd10];    // rstd

    mov.f32 %f2, 0f00000000;       // dot
    mov.u64 %rd11, 0;
RNBX_S:
    setp.ge.u64 %p2, %rd11, %rd3;
    @%p2 bra RNBX_S_END;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f3, [%rd13];
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f4, [%rd13];
    add.u64 %rd13, %rd8, %rd12;
    ld.global.f32 %f5, [%rd13];
    mul.f32 %f6, %f3, %f5;
    fma.rn.f32 %f2, %f6, %f4, %f2;
    add.u64 %rd11, %rd11, 1;
    bra RNBX_S;
RNBX_S_END:

    cvt.rn.f32.u64 %f7, %rd3;
    mul.f32 %f8, %f1, %f1;
    mul.f32 %f8, %f8, %f1;
    div.rn.f32 %f8, %f8, %f7;
    mul.f32 %f8, %f8, %f2;         // coeff = (rstd^3 / cols) * dot

    mov.u64 %rd11, 0;
RNBX_W:
    setp.ge.u64 %p2, %rd11, %rd3;
    @%p2 bra RNBX_DONE;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f3, [%rd13];
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f4, [%rd13];
    add.u64 %rd13, %rd8, %rd12;
    ld.global.f32 %f5, [%rd13];
    mul.f32 %f9, %f3, %f5;
    mul.f32 %f9, %f9, %f1;
    mul.f32 %f10, %f4, %f8;
    sub.f32 %f9, %f9, %f10;
    add.u64 %rd13, %rd7, %rd12;
    st.global.f32 [%rd13], %f9;
    add.u64 %rd11, %rd11, 1;
    bra RNBX_W;
RNBX_DONE:
    ret;
}

.visible .entry ochre_row_rmsnorm_bwd_dg_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_rstd,
    .param .u64 p_dg,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<13>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_cols];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RNBG_DONE;

    ld.param.u64 %rd3, [p_rows];
    ld.param.u64 %rd4, [p_dy];
    ld.param.u64 %rd5, [p_x];
    ld.param.u64 %rd6, [p_rstd];
    shl.b64 %rd7, %rd1, 2;
    add.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd7;
    shl.b64 %rd8, %rd2, 2;

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd9, 0;
RNBG_LOOP:
    setp.ge.u64 %p2, %rd9, %rd3;
    @%p2 bra RNBG_END;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    shl.b64 %rd10, %rd9, 2;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f4, [%rd11];
    mul.f32 %f5, %f3, %f4;
    fma.rn.f32 %f1, %f2, %f5, %f1;
    add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd5, %rd5, %rd8;
    add.u64 %rd9, %rd9, 1;
    bra RNBG_LOOP;
RNBG_END:
    ld.param.u64 %rd12, [p_dg];
    add.u64 %rd12, %rd12, %rd7;
    st.global.f32 [%rd12], %f1;
RNBG_DONE:
    ret;
}

.visible .entry ochre_dropout_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_mask,
    .param .u64 p_n,
    .param .f32 p_p,
    .param .f32 p_scale,
    .param .u64 p_seed
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
    .reg .f32 %f<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DO_DONE;

    // SplitMix64 stateless hash
    ld.param.u64 %rd3, [p_seed];
    xor.b64 %rd4, %rd3, %rd1;
    add.u64 %rd4, %rd4, 11400714819323198485;
    shr.u64 %rd5, %rd4, 30;
    xor.b64 %rd4, %rd4, %rd5;
    mul.lo.u64 %rd4, %rd4, 13787848793156543929;
    shr.u64 %rd5, %rd4, 27;
    xor.b64 %rd4, %rd4, %rd5;
    mul.lo.u64 %rd4, %rd4, 10723151780598845931;
    shr.u64 %rd5, %rd4, 31;
    xor.b64 %rd4, %rd4, %rd5;

    shr.u64 %rd4, %rd4, 40;
    cvt.u32.u64 %r4, %rd4;
    cvt.rn.f32.u32 %f1, %r4;
    mov.f32 %f2, 0f33800000;       // 1.0 / 16777216.0 = 2^-24
    mul.f32 %f1, %f1, %f2;

    ld.param.f32 %f3, [p_p];
    ld.param.f32 %f4, [p_scale];
    mov.f32 %f5, 0f00000000;
    setp.lt.f32 %p2, %f1, %f3;
    selp.f32 %f4, %f5, %f4, %p2;   // mask

    shl.b64 %rd6, %rd1, 2;
    ld.param.u64 %rd7, [p_x];
    ld.param.u64 %rd8, [p_out];
    ld.param.u64 %rd9, [p_mask];
    add.u64 %rd7, %rd7, %rd6;
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd9, %rd9, %rd6;
    ld.global.f32 %f6, [%rd7];
    mul.f32 %f6, %f6, %f4;
    st.global.f32 [%rd9], %f4;
    st.global.f32 [%rd8], %f6;
DO_DONE:
    ret;
}

.visible .entry ochre_rnn_step_fwd_f32(
    .param .u64 p_x_proj,
    .param .u64 p_h_proj,
    .param .u64 p_bias,
    .param .u64 p_h_cur,
    .param .u64 p_layer_out,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_t,
    .param .u64 p_dir_off,
    .param .u32 p_nonlin,
    .param .u32 p_has_bias
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<12>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // idx = b * h + j
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_h];
    mul.lo.u64 %rd4, %rd2, %rd3;   // bh
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra RSF_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // j
    ld.param.u64 %rd7, [p_seq_len];
    ld.param.u64 %rd8, [p_t];
    mul.lo.u64 %rd9, %rd5, %rd7;
    add.u64 %rd9, %rd9, %rd8;      // b * seq_len + t

    // x_proj[(b * seq_len + t) * h + j]
    mul.lo.u64 %rd10, %rd9, %rd3;
    add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2;
    ld.param.u64 %rd11, [p_x_proj];
    add.u64 %rd11, %rd11, %rd10;
    ld.global.f32 %f1, [%rd11];

    // h_proj[idx]
    shl.b64 %rd12, %rd1, 2;
    ld.param.u64 %rd11, [p_h_proj];
    add.u64 %rd11, %rd11, %rd12;
    ld.global.f32 %f2, [%rd11];
    add.f32 %f1, %f1, %f2;

    ld.param.u32 %r4, [p_has_bias];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra RSF_ACT;
    ld.param.u64 %rd11, [p_bias];
    shl.b64 %rd13, %rd6, 2;
    add.u64 %rd11, %rd11, %rd13;
    ld.global.f32 %f3, [%rd11];
    add.f32 %f1, %f1, %f3;

RSF_ACT:
    ld.param.u32 %r5, [p_nonlin];
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra RSF_RELU;

    // Tanh via clamped ex2(2u * log2(e))
    add.f32 %f4, %f1, %f1;
    mov.f32 %f5, 0fC2200000;       // -40.0
    mov.f32 %f6, 0f42200000;       // +40.0
    max.f32 %f4, %f4, %f5;
    min.f32 %f4, %f4, %f6;
    mov.f32 %f7, 0f3FB8AA3B;       // log2(e)
    mul.f32 %f4, %f4, %f7;
    ex2.approx.f32 %f8, %f4;
    mov.f32 %f9, 0f3F800000;       // 1.0
    sub.f32 %f10, %f8, %f9;
    add.f32 %f11, %f8, %f9;
    div.rn.f32 %f1, %f10, %f11;
    bra RSF_STORE;

RSF_RELU:
    mov.f32 %f4, 0f00000000;
    max.f32 %f1, %f1, %f4;

RSF_STORE:
    ld.param.u64 %rd11, [p_h_cur];
    add.u64 %rd11, %rd11, %rd12;
    st.global.f32 [%rd11], %f1;

    ld.param.u64 %rd14, [p_out_dim];
    ld.param.u64 %rd15, [p_dir_off];
    mul.lo.u64 %rd10, %rd9, %rd14;
    add.u64 %rd10, %rd10, %rd15;
    add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2;
    ld.param.u64 %rd11, [p_layer_out];
    add.u64 %rd11, %rd11, %rd10;
    st.global.f32 [%rd11], %f1;
RSF_DONE:
    ret;
}

.visible .entry ochre_rnn_step_bwd_f32(
    .param .u64 p_d_out,
    .param .u64 p_dh_next,
    .param .u64 p_h_cur,
    .param .u64 p_da_step,
    .param .u64 p_da_all,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_t,
    .param .u64 p_dir_off,
    .param .u32 p_nonlin
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_h];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra RSB_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // j
    ld.param.u64 %rd7, [p_seq_len];
    ld.param.u64 %rd8, [p_t];
    mul.lo.u64 %rd9, %rd5, %rd7;
    add.u64 %rd9, %rd9, %rd8;      // b * seq_len + t

    ld.param.u64 %rd10, [p_out_dim];
    ld.param.u64 %rd11, [p_dir_off];
    mul.lo.u64 %rd12, %rd9, %rd10;
    add.u64 %rd12, %rd12, %rd11;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd13, [p_d_out];
    add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f1, [%rd13];    // d_out

    shl.b64 %rd14, %rd1, 2;
    ld.param.u64 %rd13, [p_dh_next];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f2, [%rd13];    // dh_next
    add.f32 %f1, %f1, %f2;         // dh

    ld.param.u64 %rd13, [p_h_cur];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f3, [%rd13];    // y = h_cur

    ld.param.u32 %r4, [p_nonlin];
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra RSB_RELU;

    // Tanh derivative: dh * (1 - y*y)
    mov.f32 %f4, 0f3F800000;
    mul.f32 %f5, %f3, %f3;
    sub.f32 %f5, %f4, %f5;
    mul.f32 %f6, %f1, %f5;
    bra RSB_STORE;

RSB_RELU:
    mov.f32 %f4, 0f00000000;
    setp.gt.f32 %p3, %f3, %f4;
    selp.f32 %f6, %f1, %f4, %p3;

RSB_STORE:
    ld.param.u64 %rd13, [p_da_step];
    add.u64 %rd13, %rd13, %rd14;
    st.global.f32 [%rd13], %f6;

    mul.lo.u64 %rd15, %rd9, %rd3;
    add.u64 %rd15, %rd15, %rd6;
    shl.b64 %rd15, %rd15, 2;
    ld.param.u64 %rd13, [p_da_all];
    add.u64 %rd13, %rd13, %rd15;
    st.global.f32 [%rd13], %f6;
RSB_DONE:
    ret;
}

.visible .entry ochre_gru_step_fwd_f32(
    .param .u64 p_gi_all,
    .param .u64 p_gh,
    .param .u64 p_biases,
    .param .u64 p_h_prev,
    .param .u64 p_h_cur,
    .param .u64 p_layer_out,
    .param .u64 p_r_out,
    .param .u64 p_z_out,
    .param .u64 p_n_out,
    .param .u64 p_ghn_out,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_t,
    .param .u64 p_dir_off,
    .param .u32 p_save_cache
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<24>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // idx = b * h + j
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_h];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra GSF_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // j
    ld.param.u64 %rd7, [p_seq_len];
    ld.param.u64 %rd8, [p_t];
    mul.lo.u64 %rd9, %rd5, %rd7;
    add.u64 %rd9, %rd9, %rd8;      // bt = b * seq_len + t

    mul.lo.u64 %rd10, %rd3, 3;     // h3 = 3 * h
    mul.lo.u64 %rd11, %rd9, %rd10;
    add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 2;       // gi byte offset for gate 0
    mul.lo.u64 %rd12, %rd5, %rd10;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;       // gh byte offset for gate 0
    shl.b64 %rd13, %rd3, 2;        // h_bytes = h * 4

    ld.param.u64 %rd14, [p_gi_all];
    add.u64 %rd14, %rd14, %rd11;
    ld.param.u64 %rd15, [p_gh];
    add.u64 %rd15, %rd15, %rd12;
    ld.param.u64 %rd16, [p_biases];
    shl.b64 %rd17, %rd6, 2;
    add.u64 %rd16, %rd16, %rd17;   // &biases[j]

    // Constants
    mov.f32 %f16, 0fC2A00000;      // -80.0
    mov.f32 %f17, 0f42A00000;      // +80.0
    mov.f32 %f18, 0f3FB8AA3B;      // log2(e)
    mov.f32 %f19, 0f3F800000;      // 1.0

    // Gate r = sigmoid(gi[0] + gh[0] + br_sum[j])
    ld.global.f32 %f1, [%rd14];
    ld.global.f32 %f2, [%rd15];
    ld.global.f32 %f3, [%rd16];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    neg.f32 %f4, %f1;
    max.f32 %f4, %f4, %f16;
    min.f32 %f4, %f4, %f17;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f19, %f4;
    div.rn.f32 %f20, %f19, %f4;    // r

    // Gate z = sigmoid(gi[h] + gh[h] + bz_sum[j])
    add.u64 %rd14, %rd14, %rd13;
    add.u64 %rd15, %rd15, %rd13;
    add.u64 %rd16, %rd16, %rd13;
    ld.global.f32 %f1, [%rd14];
    ld.global.f32 %f2, [%rd15];
    ld.global.f32 %f3, [%rd16];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    neg.f32 %f4, %f1;
    max.f32 %f4, %f4, %f16;
    min.f32 %f4, %f4, %f17;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f19, %f4;
    div.rn.f32 %f21, %f19, %f4;    // z

    // Gate n: ghn = gh[2h] + bh_n[j], n = tanh(gi[2h] + bi_n[j] + r * ghn)
    add.u64 %rd14, %rd14, %rd13;
    add.u64 %rd15, %rd15, %rd13;
    add.u64 %rd16, %rd16, %rd13;   // bi_n[j]
    ld.global.f32 %f1, [%rd14];    // gi[2h]
    ld.global.f32 %f2, [%rd15];    // gh[2h]
    ld.global.f32 %f3, [%rd16];    // bi_n
    add.u64 %rd16, %rd16, %rd13;   // bh_n[j]
    ld.global.f32 %f5, [%rd16];    // bh_n
    add.f32 %f22, %f2, %f5;        // ghn
    add.f32 %f1, %f1, %f3;
    fma.rn.f32 %f1, %f20, %f22, %f1; // pre_n
    add.f32 %f6, %f1, %f1;
    mov.f32 %f7, 0fC2200000;       // -40.0
    mov.f32 %f8, 0f42200000;       // +40.0
    max.f32 %f6, %f6, %f7;
    min.f32 %f6, %f6, %f8;
    mul.f32 %f6, %f6, %f18;
    ex2.approx.f32 %f6, %f6;
    sub.f32 %f9, %f6, %f19;
    add.f32 %f10, %f6, %f19;
    div.rn.f32 %f23, %f9, %f10;    // n

    // h_cur = (1 - z) * n + z * h_prev
    shl.b64 %rd17, %rd1, 2;
    ld.param.u64 %rd14, [p_h_prev];
    add.u64 %rd14, %rd14, %rd17;
    ld.global.f32 %f11, [%rd14];   // h_prev
    sub.f32 %f12, %f19, %f21;      // 1 - z
    mul.f32 %f13, %f12, %f23;
    fma.rn.f32 %f13, %f21, %f11, %f13; // h_cur

    ld.param.u64 %rd14, [p_h_cur];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f13;

    ld.param.u64 %rd14, [p_out_dim];
    ld.param.u64 %rd15, [p_dir_off];
    mul.lo.u64 %rd11, %rd9, %rd14;
    add.u64 %rd11, %rd11, %rd15;
    add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 2;
    ld.param.u64 %rd16, [p_layer_out];
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f13;

    ld.param.u32 %r4, [p_save_cache];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra GSF_DONE;

    ld.param.u64 %rd14, [p_r_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f20;
    ld.param.u64 %rd14, [p_z_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f21;
    ld.param.u64 %rd14, [p_n_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f23;
    ld.param.u64 %rd14, [p_ghn_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f22;
GSF_DONE:
    ret;
}

.visible .entry ochre_gru_step_bwd_f32(
    .param .u64 p_d_out,
    .param .u64 p_dh_next,
    .param .u64 p_h_prev,
    .param .u64 p_r,
    .param .u64 p_z,
    .param .u64 p_n,
    .param .u64 p_ghn,
    .param .u64 p_dgi_all,
    .param .u64 p_dgh_step,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_t,
    .param .u64 p_dir_off
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<19>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_h];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra GSB_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // j
    ld.param.u64 %rd7, [p_seq_len];
    ld.param.u64 %rd8, [p_t];
    mul.lo.u64 %rd9, %rd5, %rd7;
    add.u64 %rd9, %rd9, %rd8;      // bt

    ld.param.u64 %rd10, [p_out_dim];
    ld.param.u64 %rd11, [p_dir_off];
    mul.lo.u64 %rd12, %rd9, %rd10;
    add.u64 %rd12, %rd12, %rd11;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd13, [p_d_out];
    add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f1, [%rd13];    // d_out

    shl.b64 %rd14, %rd1, 2;
    ld.param.u64 %rd15, [p_dh_next];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f2, [%rd15];    // dh_next
    add.f32 %f1, %f1, %f2;         // dh

    ld.param.u64 %rd13, [p_h_prev];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f3, [%rd13];    // hp
    ld.param.u64 %rd13, [p_r];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f4, [%rd13];    // r
    ld.param.u64 %rd13, [p_z];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f5, [%rd13];    // z
    ld.param.u64 %rd13, [p_n];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f6, [%rd13];    // n
    ld.param.u64 %rd13, [p_ghn];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f7, [%rd13];    // ghn

    mov.f32 %f8, 0f3F800000;       // 1.0
    sub.f32 %f9, %f8, %f5;         // 1 - z
    mul.f32 %f10, %f1, %f9;        // dn = dh * (1 - z)
    sub.f32 %f11, %f3, %f6;        // hp - n
    mul.f32 %f11, %f1, %f11;       // dz = dh * (hp - n)
    mul.f32 %f12, %f6, %f6;
    sub.f32 %f12, %f8, %f12;
    mul.f32 %f13, %f10, %f12;      // da_n = dn * (1 - n^2)
    mul.f32 %f14, %f13, %f7;       // dr = da_n * ghn
    mul.f32 %f15, %f11, %f5;
    mul.f32 %f15, %f15, %f9;       // da_z = dz * z * (1 - z)
    sub.f32 %f16, %f8, %f4;        // 1 - r
    mul.f32 %f16, %f4, %f16;
    mul.f32 %f16, %f14, %f16;      // da_r = dr * r * (1 - r)
    mul.f32 %f17, %f13, %f4;       // da_n * r
    mul.f32 %f18, %f1, %f5;        // dh * z

    // Update dh_next in-place with dh * z
    st.global.f32 [%rd15], %f18;

    // Store dgi_all[(bt)*3h + (0,h,2h) + j] and dgh_step[b*3h + (0,h,2h) + j]
    mul.lo.u64 %rd10, %rd3, 3;     // 3h
    shl.b64 %rd11, %rd3, 2;        // h * 4

    mul.lo.u64 %rd12, %rd9, %rd10;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd16, [p_dgi_all];
    add.u64 %rd16, %rd16, %rd12;
    st.global.f32 [%rd16], %f16;
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f15;
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f13;

    mul.lo.u64 %rd12, %rd5, %rd10;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd17, [p_dgh_step];
    add.u64 %rd17, %rd17, %rd12;
    st.global.f32 [%rd17], %f16;
    add.u64 %rd17, %rd17, %rd11;
    st.global.f32 [%rd17], %f15;
    add.u64 %rd17, %rd17, %rd11;
    st.global.f32 [%rd17], %f17;
GSB_DONE:
    ret;
}

.visible .entry ochre_lstm_step_fwd_f32(
    .param .u64 p_gi_all,
    .param .u64 p_gh,
    .param .u64 p_b_total,
    .param .u64 p_c_prev,
    .param .u64 p_h_cur,
    .param .u64 p_c_cur,
    .param .u64 p_layer_out,
    .param .u64 p_i_out,
    .param .u64 p_f_out,
    .param .u64 p_g_out,
    .param .u64 p_o_out,
    .param .u64 p_tc_out,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_t,
    .param .u64 p_dir_off,
    .param .u32 p_save_cache
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<26>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_h];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra LSF_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // j
    ld.param.u64 %rd7, [p_seq_len];
    ld.param.u64 %rd8, [p_t];
    mul.lo.u64 %rd9, %rd5, %rd7;
    add.u64 %rd9, %rd9, %rd8;      // bt

    shl.b64 %rd10, %rd3, 2;        // h4 = 4 * h (elements)
    mul.lo.u64 %rd11, %rd9, %rd10;
    add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 2;
    mul.lo.u64 %rd12, %rd5, %rd10;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    shl.b64 %rd13, %rd3, 2;        // h_bytes = h * 4

    ld.param.u64 %rd14, [p_gi_all];
    add.u64 %rd14, %rd14, %rd11;
    ld.param.u64 %rd15, [p_gh];
    add.u64 %rd15, %rd15, %rd12;
    ld.param.u64 %rd16, [p_b_total];
    shl.b64 %rd17, %rd6, 2;
    add.u64 %rd16, %rd16, %rd17;

    mov.f32 %f14, 0fC2A00000;      // -80.0
    mov.f32 %f15, 0f42A00000;      // +80.0
    mov.f32 %f16, 0fC2200000;      // -40.0
    mov.f32 %f17, 0f42200000;      // +40.0
    mov.f32 %f18, 0f3FB8AA3B;      // log2(e)
    mov.f32 %f19, 0f3F800000;      // 1.0

    // i = sigmoid(gi[0] + gh[0] + b[0])
    ld.global.f32 %f1, [%rd14];
    ld.global.f32 %f2, [%rd15];
    ld.global.f32 %f3, [%rd16];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    neg.f32 %f4, %f1;
    max.f32 %f4, %f4, %f14;
    min.f32 %f4, %f4, %f15;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f19, %f4;
    div.rn.f32 %f20, %f19, %f4;    // iv

    // f = sigmoid(gi[h] + gh[h] + b[h])
    add.u64 %rd14, %rd14, %rd13;
    add.u64 %rd15, %rd15, %rd13;
    add.u64 %rd16, %rd16, %rd13;
    ld.global.f32 %f1, [%rd14];
    ld.global.f32 %f2, [%rd15];
    ld.global.f32 %f3, [%rd16];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    neg.f32 %f4, %f1;
    max.f32 %f4, %f4, %f14;
    min.f32 %f4, %f4, %f15;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f19, %f4;
    div.rn.f32 %f21, %f19, %f4;    // fv

    // g = tanh(gi[2h] + gh[2h] + b[2h])
    add.u64 %rd14, %rd14, %rd13;
    add.u64 %rd15, %rd15, %rd13;
    add.u64 %rd16, %rd16, %rd13;
    ld.global.f32 %f1, [%rd14];
    ld.global.f32 %f2, [%rd15];
    ld.global.f32 %f3, [%rd16];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    add.f32 %f4, %f1, %f1;
    max.f32 %f4, %f4, %f16;
    min.f32 %f4, %f4, %f17;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    sub.f32 %f5, %f4, %f19;
    add.f32 %f6, %f4, %f19;
    div.rn.f32 %f22, %f5, %f6;     // gv

    // o = sigmoid(gi[3h] + gh[3h] + b[3h])
    add.u64 %rd14, %rd14, %rd13;
    add.u64 %rd15, %rd15, %rd13;
    add.u64 %rd16, %rd16, %rd13;
    ld.global.f32 %f1, [%rd14];
    ld.global.f32 %f2, [%rd15];
    ld.global.f32 %f3, [%rd16];
    add.f32 %f1, %f1, %f2;
    add.f32 %f1, %f1, %f3;
    neg.f32 %f4, %f1;
    max.f32 %f4, %f4, %f14;
    min.f32 %f4, %f4, %f15;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f19, %f4;
    div.rn.f32 %f23, %f19, %f4;    // ov

    // c_new = fv * c_prev + iv * gv, tc = tanh(c_new), h_new = ov * tc
    shl.b64 %rd17, %rd1, 2;
    ld.param.u64 %rd14, [p_c_prev];
    add.u64 %rd14, %rd14, %rd17;
    ld.global.f32 %f7, [%rd14];    // c_prev
    mul.f32 %f8, %f21, %f7;
    fma.rn.f32 %f8, %f20, %f22, %f8; // c_new

    add.f32 %f4, %f8, %f8;
    max.f32 %f4, %f4, %f16;
    min.f32 %f4, %f4, %f17;
    mul.f32 %f4, %f4, %f18;
    ex2.approx.f32 %f4, %f4;
    sub.f32 %f5, %f4, %f19;
    add.f32 %f6, %f4, %f19;
    div.rn.f32 %f24, %f5, %f6;     // tc = tanh(c_new)
    mul.f32 %f25, %f23, %f24;      // h_new = ov * tc

    ld.param.u64 %rd14, [p_c_cur];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f8;

    ld.param.u64 %rd14, [p_h_cur];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f25;

    ld.param.u64 %rd14, [p_out_dim];
    ld.param.u64 %rd15, [p_dir_off];
    mul.lo.u64 %rd11, %rd9, %rd14;
    add.u64 %rd11, %rd11, %rd15;
    add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 2;
    ld.param.u64 %rd16, [p_layer_out];
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f25;

    ld.param.u32 %r4, [p_save_cache];
    setp.eq.u32 %p2, %r4, 0;
    @%p2 bra LSF_DONE;

    ld.param.u64 %rd14, [p_i_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f20;
    ld.param.u64 %rd14, [p_f_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f21;
    ld.param.u64 %rd14, [p_g_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f22;
    ld.param.u64 %rd14, [p_o_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f23;
    ld.param.u64 %rd14, [p_tc_out];
    add.u64 %rd14, %rd14, %rd17;
    st.global.f32 [%rd14], %f24;
LSF_DONE:
    ret;
}

.visible .entry ochre_lstm_step_bwd_f32(
    .param .u64 p_d_out,
    .param .u64 p_dh_next,
    .param .u64 p_dc_next,
    .param .u64 p_c_prev,
    .param .u64 p_i,
    .param .u64 p_f,
    .param .u64 p_g,
    .param .u64 p_o,
    .param .u64 p_tc,
    .param .u64 p_dg_all,
    .param .u64 p_dg_step,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_t,
    .param .u64 p_dir_off
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_h];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra LSB_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // j
    ld.param.u64 %rd7, [p_seq_len];
    ld.param.u64 %rd8, [p_t];
    mul.lo.u64 %rd9, %rd5, %rd7;
    add.u64 %rd9, %rd9, %rd8;      // bt

    ld.param.u64 %rd10, [p_out_dim];
    ld.param.u64 %rd11, [p_dir_off];
    mul.lo.u64 %rd12, %rd9, %rd10;
    add.u64 %rd12, %rd12, %rd11;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd13, [p_d_out];
    add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f1, [%rd13];    // d_out

    shl.b64 %rd14, %rd1, 2;
    ld.param.u64 %rd13, [p_dh_next];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f2, [%rd13];    // dh_next
    add.f32 %f1, %f1, %f2;         // dh

    ld.param.u64 %rd15, [p_dc_next];
    add.u64 %rd15, %rd15, %rd14;
    ld.global.f32 %f3, [%rd15];    // dc_next

    ld.param.u64 %rd13, [p_c_prev];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f4, [%rd13];    // cp
    ld.param.u64 %rd13, [p_i];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f5, [%rd13];    // iv
    ld.param.u64 %rd13, [p_f];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f6, [%rd13];    // fv
    ld.param.u64 %rd13, [p_g];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f7, [%rd13];    // gv
    ld.param.u64 %rd13, [p_o];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f8, [%rd13];    // ov
    ld.param.u64 %rd13, [p_tc];
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f9, [%rd13];    // tc

    mov.f32 %f10, 0f3F800000;      // 1.0
    mul.f32 %f11, %f1, %f9;        // do_v = dh * tc
    mul.f32 %f12, %f9, %f9;
    sub.f32 %f12, %f10, %f12;      // 1 - tc^2
    mul.f32 %f12, %f8, %f12;       // ov * (1 - tc^2)
    fma.rn.f32 %f13, %f1, %f12, %f3; // dc = dh * ov * (1 - tc^2) + dc_next

    // da_i = dc * gv * iv * (1 - iv)
    sub.f32 %f14, %f10, %f5;
    mul.f32 %f14, %f5, %f14;
    mul.f32 %f14, %f7, %f14;
    mul.f32 %f14, %f13, %f14;

    // da_f = dc * cp * fv * (1 - fv)
    sub.f32 %f15, %f10, %f6;
    mul.f32 %f15, %f6, %f15;
    mul.f32 %f15, %f4, %f15;
    mul.f32 %f15, %f13, %f15;

    // da_g = dc * iv * (1 - gv^2)
    mul.f32 %f16, %f7, %f7;
    sub.f32 %f16, %f10, %f16;
    mul.f32 %f16, %f5, %f16;
    mul.f32 %f16, %f13, %f16;

    // da_o = do_v * ov * (1 - ov)
    sub.f32 %f17, %f10, %f8;
    mul.f32 %f17, %f8, %f17;
    mul.f32 %f17, %f11, %f17;

    // dc_next = dc * fv
    mul.f32 %f18, %f13, %f6;
    st.global.f32 [%rd15], %f18;

    shl.b64 %rd10, %rd3, 2;        // 4h elements
    shl.b64 %rd11, %rd3, 2;        // h * 4 bytes

    mul.lo.u64 %rd12, %rd9, %rd10;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd16, [p_dg_all];
    add.u64 %rd16, %rd16, %rd12;
    st.global.f32 [%rd16], %f14;
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f15;
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f16;
    add.u64 %rd16, %rd16, %rd11;
    st.global.f32 [%rd16], %f17;

    mul.lo.u64 %rd12, %rd5, %rd10;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd17, [p_dg_step];
    add.u64 %rd17, %rd17, %rd12;
    st.global.f32 [%rd17], %f14;
    add.u64 %rd17, %rd17, %rd11;
    st.global.f32 [%rd17], %f15;
    add.u64 %rd17, %rd17, %rd11;
    st.global.f32 [%rd17], %f16;
    add.u64 %rd17, %rd17, %rd11;
    st.global.f32 [%rd17], %f17;
LSB_DONE:
    ret;
}

// ============================================================================
// Persistent Full-Sequence Recurrence Kernels (H <= 256, 1 launch per unit)
// gridDim.x = batch, blockDim.x = h
// All forward kernels read coalesced W_hh_t [H, gates] via ld.global.nc.f32
// ============================================================================

.visible .entry ochre_transpose_2d_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra TR2D_DONE;

    div.u64 %rd5, %rd1, %rd3;      // r
    rem.u64 %rd6, %rd1, %rd3;      // c
    shl.b64 %rd7, %rd1, 2;
    ld.param.u64 %rd8, [p_src];
    add.u64 %rd8, %rd8, %rd7;
    ld.global.nc.f32 %f1, [%rd8];

    mul.lo.u64 %rd9, %rd6, %rd2;
    add.u64 %rd9, %rd9, %rd5;      // c * rows + r
    shl.b64 %rd9, %rd9, 2;
    ld.param.u64 %rd8, [p_dst];
    add.u64 %rd8, %rd8, %rd9;
    st.global.f32 [%rd8], %f1;
TR2D_DONE:
    ret;
}

.visible .entry ochre_rnn_seq_fwd_f32(
    .param .u64 p_x_proj,
    .param .u64 p_w_hh,
    .param .u64 p_bias,
    .param .u64 p_h0,
    .param .u64 p_all_h,
    .param .u64 p_hn,
    .param .u64 p_layer_out,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir,
    .param .u32 p_nonlin,
    .param .u32 p_has_bias,
    .param .u32 p_save_cache
)
{
    .shared .f32 smem_rqf[1024];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.u32 %r1, %r1, %r6, %r7; // b = ctaid.x * ntid.y + tid.y
    mov.u32 %r2, %tid.x;           // j
    cvt.u64.u32 %rd1, %r1;         // b
    cvt.u64.u32 %rd2, %r2;         // j
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra RQF_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;         // idx * 4

    // Load h0 into smem_rqf[j]
    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd9, [p_h0];
    setp.eq.u64 %p2, %rd9, 0;
    @%p2 bra RQF_H0_SET;
    add.u64 %rd9, %rd9, %rd8;
    ld.global.f32 %f1, [%rd9];
RQF_H0_SET:
    cvt.u64.u32 %rd11, %r7;
    mul.lo.u64 %rd11, %rd11, %rd5;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd10, smem_rqf;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd11, %rd2, 2;
    add.u64 %rd12, %rd10, %rd11;
    st.shared.f32 [%rd12], %f1;

    ld.param.u32 %r3, [p_save_cache];
    setp.eq.u32 %p3, %r3, 0;
    @%p3 bra RQF_NO_H0_SAVE;
    ld.param.u64 %rd9, [p_all_h];
    add.u64 %rd9, %rd9, %rd8;
    st.global.f32 [%rd9], %f1;
RQF_NO_H0_SAVE:
    bar.sync 0;

    // Preload bias[j]
    mov.f32 %f2, 0f00000000;
    ld.param.u32 %r4, [p_has_bias];
    setp.eq.u32 %p4, %r4, 0;
    @%p4 bra RQF_BIAS_DONE;
    ld.param.u64 %rd9, [p_bias];
    add.u64 %rd9, %rd9, %rd11;
    ld.global.f32 %f2, [%rd9];
RQF_BIAS_DONE:

    // Coalesced column j of w_hh_t [h, h]: &w_hh_t[0 * h + j], row stride = h * 4 bytes
    ld.param.u64 %rd13, [p_w_hh];
    add.u64 %rd13, %rd13, %rd11;
    shl.b64 %rd14, %rd5, 2;

    ld.param.u32 %r5, [p_dir];
    mov.u64 %rd15, 0;              // step = 0
RQF_STEP:
    setp.ge.u64 %p1, %rd15, %rd4;
    @%p1 bra RQF_FINISH;

    // t = dir == 0 ? step : (seq_len - 1 - step)
    setp.eq.u32 %p5, %r5, 0;
    sub.u64 %rd16, %rd4, 1;
    sub.u64 %rd16, %rd16, %rd15;
    selp.u64 %rd16, %rd15, %rd16, %p5;

    // Coalesced dot product: sum_k smem_rqf[k] * w_hh_t[k * h + j]
    mov.f32 %f3, 0f00000000;
    mov.u64 %rd17, 0;
    mov.u64 %rd20, %rd13;
RQF_DOT:
    setp.ge.u64 %p6, %rd17, %rd5;
    @%p6 bra RQF_DOT_END;
    shl.b64 %rd18, %rd17, 2;
    add.u64 %rd19, %rd10, %rd18;
    ld.shared.f32 %f4, [%rd19];
    ld.global.nc.f32 %f5, [%rd20];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u64 %rd20, %rd20, %rd14;
    add.u64 %rd17, %rd17, 1;
    bra RQF_DOT;
RQF_DOT_END:

    // bt = b * seq_len + t
    mul.lo.u64 %rd17, %rd1, %rd4;
    add.u64 %rd17, %rd17, %rd16;
    mul.lo.u64 %rd18, %rd17, %rd5;
    add.u64 %rd18, %rd18, %rd2;
    shl.b64 %rd18, %rd18, 2;
    ld.param.u64 %rd19, [p_x_proj];
    add.u64 %rd19, %rd19, %rd18;
    ld.global.f32 %f6, [%rd19];
    add.f32 %f3, %f3, %f6;
    add.f32 %f3, %f3, %f2;

    ld.param.u32 %r4, [p_nonlin];
    setp.ne.u32 %p6, %r4, 0;
    @%p6 bra RQF_RELU;

    add.f32 %f7, %f3, %f3;
    mov.f32 %f8, 0fC2200000;
    mov.f32 %f9, 0f42200000;
    max.f32 %f7, %f7, %f8;
    min.f32 %f7, %f7, %f9;
    mov.f32 %f10, 0f3FB8AA3B;
    mul.f32 %f7, %f7, %f10;
    ex2.approx.f32 %f11, %f7;
    mov.f32 %f12, 0f3F800000;
    sub.f32 %f13, %f11, %f12;
    add.f32 %f14, %f11, %f12;
    div.rn.f32 %f1, %f13, %f14;
    bra RQF_STORE;

RQF_RELU:
    mov.f32 %f7, 0f00000000;
    max.f32 %f1, %f3, %f7;

RQF_STORE:
    ld.param.u64 %rd18, [p_out_dim];
    ld.param.u64 %rd19, [p_dir_off];
    mul.lo.u64 %rd20, %rd17, %rd18;
    add.u64 %rd20, %rd20, %rd19;
    add.u64 %rd20, %rd20, %rd2;
    shl.b64 %rd20, %rd20, 2;
    ld.param.u64 %rd21, [p_layer_out];
    add.u64 %rd21, %rd21, %rd20;
    st.global.f32 [%rd21], %f1;

    @%p3 bra RQF_NEXT;
    add.u64 %rd18, %rd15, 1;
    mul.lo.u64 %rd18, %rd18, %rd6;
    add.u64 %rd18, %rd18, %rd7;
    shl.b64 %rd18, %rd18, 2;
    ld.param.u64 %rd19, [p_all_h];
    add.u64 %rd19, %rd19, %rd18;
    st.global.f32 [%rd19], %f1;

RQF_NEXT:
    bar.sync 0;
    st.shared.f32 [%rd12], %f1;
    bar.sync 0;
    add.u64 %rd15, %rd15, 1;
    bra RQF_STEP;

RQF_FINISH:
    ld.param.u64 %rd9, [p_hn];
    setp.eq.u64 %p2, %rd9, 0;
    @%p2 bra RQF_DONE;
    add.u64 %rd9, %rd9, %rd8;
    st.global.f32 [%rd9], %f1;
RQF_DONE:
    ret;
}

.visible .entry ochre_rnn_seq_bwd_f32(
    .param .u64 p_d_out,
    .param .u64 p_w_hh,
    .param .u64 p_all_h,
    .param .u64 p_dgh_steps,
    .param .u64 p_dgi_all,
    .param .u64 p_dh_next_io,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir,
    .param .u32 p_nonlin
)
{
    .shared .f32 smem_rqb[1024];
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<10>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.u32 %r1, %r1, %r6, %r7; // b = ctaid.x * ntid.y + tid.y
    mov.u32 %r2, %tid.x;           // j
    cvt.u64.u32 %rd1, %r1;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra RQB_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    cvt.u64.u32 %rd11, %r7;
    mul.lo.u64 %rd11, %rd11, %rd5;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd10, smem_rqb;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd11, %rd2, 2;
    add.u64 %rd12, %rd10, %rd11;

    // Load initial dh_next into %f1
    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd9, [p_dh_next_io];
    setp.eq.u64 %p2, %rd9, 0;
    @%p2 bra RQB_INIT_DONE;
    add.u64 %rd9, %rd9, %rd8;
    ld.global.f32 %f1, [%rd9];
RQB_INIT_DONE:

    ld.param.u64 %rd13, [p_w_hh];
    add.u64 %rd13, %rd13, %rd11;   // &w_hh[0 * h + j]
    shl.b64 %rd14, %rd5, 2;        // row stride = h * 4 bytes
    ld.param.u32 %r3, [p_dir];
    ld.param.u32 %r4, [p_nonlin];

    mov.u64 %rd15, %rd4;           // rem = seq_len
RQB_STEP:
    setp.eq.u64 %p1, %rd15, 0;
    @%p1 bra RQB_FINISH;
    sub.u64 %rd15, %rd15, 1;       // step = seq_len - 1 .. 0

    setp.eq.u32 %p3, %r3, 0;
    sub.u64 %rd16, %rd4, 1;
    sub.u64 %rd16, %rd16, %rd15;
    selp.u64 %rd16, %rd15, %rd16, %p3; // t

    // d_out[(b * seq_len + t) * out_dim + dir_off + j]
    mul.lo.u64 %rd17, %rd1, %rd4;
    add.u64 %rd17, %rd17, %rd16;   // bt
    ld.param.u64 %rd18, [p_out_dim];
    ld.param.u64 %rd19, [p_dir_off];
    mul.lo.u64 %rd20, %rd17, %rd18;
    add.u64 %rd20, %rd20, %rd19;
    add.u64 %rd20, %rd20, %rd2;
    shl.b64 %rd20, %rd20, 2;
    ld.param.u64 %rd21, [p_d_out];
    add.u64 %rd21, %rd21, %rd20;
    ld.global.f32 %f2, [%rd21];
    add.f32 %f2, %f2, %f1;         // dh

    // y = all_h[(step + 1) * bh + idx]
    add.u64 %rd18, %rd15, 1;
    mul.lo.u64 %rd18, %rd18, %rd6;
    add.u64 %rd18, %rd18, %rd7;
    shl.b64 %rd18, %rd18, 2;
    ld.param.u64 %rd19, [p_all_h];
    add.u64 %rd19, %rd19, %rd18;
    ld.global.f32 %f3, [%rd19];

    setp.ne.u32 %p4, %r4, 0;
    @%p4 bra RQB_RELU;
    mov.f32 %f4, 0f3F800000;
    mul.f32 %f5, %f3, %f3;
    sub.f32 %f5, %f4, %f5;
    mul.f32 %f6, %f2, %f5;         // da
    bra RQB_STORE;
RQB_RELU:
    mov.f32 %f4, 0f00000000;
    setp.gt.f32 %p5, %f3, %f4;
    selp.f32 %f6, %f2, %f4, %p5;

RQB_STORE:
    // dgh_steps[step * bh + idx] = da
    mul.lo.u64 %rd18, %rd15, %rd6;
    add.u64 %rd18, %rd18, %rd7;
    shl.b64 %rd18, %rd18, 2;
    ld.param.u64 %rd19, [p_dgh_steps];
    add.u64 %rd19, %rd19, %rd18;
    st.global.f32 [%rd19], %f6;

    // dgi_all[bt * h + j] = da
    mul.lo.u64 %rd18, %rd17, %rd5;
    add.u64 %rd18, %rd18, %rd2;
    shl.b64 %rd18, %rd18, 2;
    ld.param.u64 %rd19, [p_dgi_all];
    add.u64 %rd19, %rd19, %rd18;
    st.global.f32 [%rd19], %f6;

    st.shared.f32 [%rd12], %f6;
    bar.sync 0;

    // Coalesced dh_next = sum_g smem_rqb[g] * w_hh[g * h + j]
    mov.f32 %f1, 0f00000000;
    mov.u64 %rd18, 0;
    mov.u64 %rd19, %rd13;
RQB_DOT:
    setp.ge.u64 %p5, %rd18, %rd5;
    @%p5 bra RQB_DOT_END;
    shl.b64 %rd20, %rd18, 2;
    add.u64 %rd21, %rd10, %rd20;
    ld.shared.f32 %f7, [%rd21];
    ld.global.nc.f32 %f8, [%rd19];
    fma.rn.f32 %f1, %f7, %f8, %f1;
    add.u64 %rd19, %rd19, %rd14;
    add.u64 %rd18, %rd18, 1;
    bra RQB_DOT;
RQB_DOT_END:
    bar.sync 0;
    bra RQB_STEP;

RQB_FINISH:
    @%p2 bra RQB_DONE;
    st.global.f32 [%rd9], %f1;
RQB_DONE:
    ret;
}

.visible .entry ochre_gru_seq_fwd_f32(
    .param .u64 p_gi_all,
    .param .u64 p_w_hh,
    .param .u64 p_biases,
    .param .u64 p_h0,
    .param .u64 p_all_h,
    .param .u64 p_hn,
    .param .u64 p_layer_out,
    .param .u64 p_r_all,
    .param .u64 p_z_all,
    .param .u64 p_n_all,
    .param .u64 p_ghn_all,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir,
    .param .u32 p_save_cache
)
{
    .shared .f32 smem_gqf[1024];
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<26>;
    .reg .f32 %f<32>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.u32 %r1, %r1, %r6, %r7; // b = ctaid.x * ntid.y + tid.y
    mov.u32 %r2, %tid.x;           // j
    cvt.u64.u32 %rd1, %r1;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GQF_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;         // idx * 4
    shl.b64 %rd9, %rd5, 2;         // h_bytes = h * 4

    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd10, [p_h0];
    setp.eq.u64 %p2, %rd10, 0;
    @%p2 bra GQF_H0_SET;
    add.u64 %rd10, %rd10, %rd8;
    ld.global.f32 %f1, [%rd10];
GQF_H0_SET:
    cvt.u64.u32 %rd12, %r7;
    mul.lo.u64 %rd12, %rd12, %rd5;
    shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd11, smem_gqf;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd12, %rd2, 2;
    add.u64 %rd13, %rd11, %rd12;
    st.shared.f32 [%rd13], %f1;

    ld.param.u32 %r3, [p_save_cache];
    setp.eq.u32 %p3, %r3, 0;
    @%p3 bra GQF_NO_H0_SAVE;
    ld.param.u64 %rd10, [p_all_h];
    add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f1;
GQF_NO_H0_SAVE:
    bar.sync 0;

    // Preload packed biases [br_sum, bz_sum, bi_n, bh_n]
    ld.param.u64 %rd14, [p_biases];
    add.u64 %rd14, %rd14, %rd12;
    ld.global.f32 %f2, [%rd14];    // br_sum
    add.u64 %rd14, %rd14, %rd9;
    ld.global.f32 %f3, [%rd14];    // bz_sum
    add.u64 %rd14, %rd14, %rd9;
    ld.global.f32 %f4, [%rd14];    // bi_n
    add.u64 %rd14, %rd14, %rd9;
    ld.global.f32 %f5, [%rd14];    // bh_n

    // Coalesced column pointers in w_hh_t [h, 3h] for gates r, z, n
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd12;   // &w_hh_t[0 * 3h + 0*h + j]
    mul.lo.u64 %rd17, %rd9, 3;     // 3h * 4 bytes (row stride between k and k+1)
    add.u64 %rd18, %rd15, %rd9;    // &w_hh_t[0 * 3h + 1*h + j]
    add.u64 %rd19, %rd18, %rd9;    // &w_hh_t[0 * 3h + 2*h + j]

    mov.f32 %f20, 0fC2A00000;      // -80.0
    mov.f32 %f21, 0f42A00000;      // +80.0
    mov.f32 %f22, 0fC2200000;      // -40.0
    mov.f32 %f23, 0f42200000;      // +40.0
    mov.f32 %f24, 0f3FB8AA3B;      // log2(e)
    mov.f32 %f25, 0f3F800000;      // 1.0

    ld.param.u32 %r4, [p_dir];
    mov.u64 %rd20, 0;              // step
GQF_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra GQF_FINISH;

    setp.eq.u32 %p4, %r4, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p4; // t

    // Coalesced single pass over k = 0..h for 3 gates using w_hh_t [h, 3h]
    mov.f32 %f6, 0f00000000;       // gh_r
    mov.f32 %f7, 0f00000000;       // gh_z
    mov.f32 %f8, 0f00000000;       // gh_n
    mov.u64 %rd22, 0;
    mov.u64 %rd16, 0;              // byte offset k * 3h * 4
GQF_DOT:
    setp.ge.u64 %p5, %rd22, %rd5;
    @%p5 bra GQF_DOT_END;
    shl.b64 %rd23, %rd22, 2;
    add.u64 %rd24, %rd11, %rd23;
    ld.shared.f32 %f9, [%rd24];
    add.u64 %rd25, %rd15, %rd16;
    ld.global.nc.f32 %f10, [%rd25];
    fma.rn.f32 %f6, %f9, %f10, %f6;
    add.u64 %rd25, %rd18, %rd16;
    ld.global.nc.f32 %f10, [%rd25];
    fma.rn.f32 %f7, %f9, %f10, %f7;
    add.u64 %rd25, %rd19, %rd16;
    ld.global.nc.f32 %f10, [%rd25];
    fma.rn.f32 %f8, %f9, %f10, %f8;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd22, %rd22, 1;
    bra GQF_DOT;
GQF_DOT_END:

    // bt = b * seq_len + t, gi_all[bt * 3h + j]
    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;   // bt
    mul.lo.u64 %rd23, %rd5, 3;
    mul.lo.u64 %rd23, %rd22, %rd23;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_gi_all];
    add.u64 %rd24, %rd24, %rd23;

    // r = sigmoid(gi_r + gh_r + br_sum)
    ld.global.f32 %f11, [%rd24];
    add.f32 %f11, %f11, %f6;
    add.f32 %f11, %f11, %f2;
    neg.f32 %f11, %f11;
    max.f32 %f11, %f11, %f20;
    min.f32 %f11, %f11, %f21;
    mul.f32 %f11, %f11, %f24;
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f25, %f11;
    div.rn.f32 %f26, %f25, %f11;   // r

    // z = sigmoid(gi_z + gh_z + bz_sum)
    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f11, [%rd24];
    add.f32 %f11, %f11, %f7;
    add.f32 %f11, %f11, %f3;
    neg.f32 %f11, %f11;
    max.f32 %f11, %f11, %f20;
    min.f32 %f11, %f11, %f21;
    mul.f32 %f11, %f11, %f24;
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f25, %f11;
    div.rn.f32 %f27, %f25, %f11;   // z

    // ghn = gh_n + bh_n; n = tanh(gi_n + bi_n + r * ghn)
    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f11, [%rd24];
    add.f32 %f28, %f8, %f5;        // ghn
    add.f32 %f11, %f11, %f4;
    fma.rn.f32 %f11, %f26, %f28, %f11;
    add.f32 %f12, %f11, %f11;
    max.f32 %f12, %f12, %f22;
    min.f32 %f12, %f12, %f23;
    mul.f32 %f12, %f12, %f24;
    ex2.approx.f32 %f12, %f12;
    sub.f32 %f13, %f12, %f25;
    add.f32 %f14, %f12, %f25;
    div.rn.f32 %f29, %f13, %f14;   // n

    // h_cur = (1 - z) * n + z * h_prev (%f1)
    sub.f32 %f15, %f25, %f27;
    mul.f32 %f30, %f15, %f29;
    fma.rn.f32 %f1, %f27, %f1, %f30;

    // Write layer_out[bt * out_dim + dir_off + j]
    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd24, [p_layer_out];
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;

    @%p3 bra GQF_NEXT;
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;       // step * bh + idx (bytes)
    ld.param.u64 %rd24, [p_r_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f26;
    ld.param.u64 %rd24, [p_z_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f27;
    ld.param.u64 %rd24, [p_n_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f29;
    ld.param.u64 %rd24, [p_ghn_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f28;

    shl.b64 %rd25, %rd6, 2;
    add.u64 %rd23, %rd23, %rd25;   // (step + 1) * bh + idx (bytes)
    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f1;

GQF_NEXT:
    bar.sync 0;
    st.shared.f32 [%rd13], %f1;
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra GQF_STEP;

GQF_FINISH:
    ld.param.u64 %rd10, [p_hn];
    setp.eq.u64 %p2, %rd10, 0;
    @%p2 bra GQF_DONE;
    add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f1;
GQF_DONE:
    ret;
}

.visible .entry ochre_gru_seq_bwd_f32(
    .param .u64 p_d_out,
    .param .u64 p_w_hh,
    .param .u64 p_all_h,
    .param .u64 p_r_all,
    .param .u64 p_z_all,
    .param .u64 p_n_all,
    .param .u64 p_ghn_all,
    .param .u64 p_dgi_all,
    .param .u64 p_dgh_steps,
    .param .u64 p_dh_next_io,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir
)
{
    .shared .f32 smem_gqb[3072];
    .reg .pred %p<5>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<28>;
    .reg .f32 %f<30>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.u32 %r1, %r1, %r6, %r7; // b = ctaid.x * ntid.y + tid.y
    mov.u32 %r2, %tid.x;           // j
    cvt.u64.u32 %rd1, %r1;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GQB_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;         // h_bytes
    mul.lo.u64 %rd10, %rd5, 3;     // h3 = 3 * h
    cvt.u64.u32 %rd12, %r7;
    mul.lo.u64 %rd12, %rd12, %rd10;
    shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd11, smem_gqb;
    add.u64 %rd11, %rd11, %rd12;   // &smem_gqb[tid.y * 3h]
    shl.b64 %rd12, %rd2, 2;
    add.u64 %rd13, %rd11, %rd12;   // &smem[j]

    mov.f32 %f1, 0f00000000;       // dh_next
    ld.param.u64 %rd14, [p_dh_next_io];
    setp.eq.u64 %p2, %rd14, 0;
    @%p2 bra GQB_INIT_DONE;
    add.u64 %rd14, %rd14, %rd8;
    ld.global.f32 %f1, [%rd14];
GQB_INIT_DONE:

    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd12;   // &w_hh[0 * h + j]
    ld.param.u32 %r3, [p_dir];
    mov.f32 %f8, 0f3F800000;       // 1.0

    mov.u64 %rd16, %rd4;
GQB_STEP:
    setp.eq.u64 %p1, %rd16, 0;
    @%p1 bra GQB_FINISH;
    sub.u64 %rd16, %rd16, 1;       // step

    setp.eq.u32 %p3, %r3, 0;
    sub.u64 %rd17, %rd4, 1;
    sub.u64 %rd17, %rd17, %rd16;
    selp.u64 %rd17, %rd16, %rd17, %p3; // t

    // bt = b * seq_len + t
    mul.lo.u64 %rd18, %rd1, %rd4;
    add.u64 %rd18, %rd18, %rd17;
    ld.param.u64 %rd19, [p_out_dim];
    ld.param.u64 %rd20, [p_dir_off];
    mul.lo.u64 %rd21, %rd18, %rd19;
    add.u64 %rd21, %rd21, %rd20;
    add.u64 %rd21, %rd21, %rd2;
    shl.b64 %rd21, %rd21, 2;
    ld.param.u64 %rd22, [p_d_out];
    add.u64 %rd22, %rd22, %rd21;
    ld.global.f32 %f2, [%rd22];
    add.f32 %f2, %f2, %f1;         // dh

    // off_bytes = (step * bh + idx) * 4
    mul.lo.u64 %rd19, %rd16, %rd6;
    add.u64 %rd19, %rd19, %rd7;
    shl.b64 %rd19, %rd19, 2;

    ld.param.u64 %rd20, [p_all_h];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f3, [%rd20];    // hp
    ld.param.u64 %rd20, [p_r_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f4, [%rd20];    // r
    ld.param.u64 %rd20, [p_z_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f5, [%rd20];    // z
    ld.param.u64 %rd20, [p_n_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f6, [%rd20];    // n
    ld.param.u64 %rd20, [p_ghn_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f7, [%rd20];    // ghn

    sub.f32 %f9, %f8, %f5;         // 1 - z
    mul.f32 %f10, %f2, %f9;        // dn
    sub.f32 %f11, %f3, %f6;
    mul.f32 %f11, %f2, %f11;       // dz
    mul.f32 %f12, %f6, %f6;
    sub.f32 %f12, %f8, %f12;
    mul.f32 %f13, %f10, %f12;      // da_n
    mul.f32 %f14, %f13, %f7;       // dr
    mul.f32 %f15, %f11, %f5;
    mul.f32 %f15, %f15, %f9;       // da_z
    sub.f32 %f16, %f8, %f4;
    mul.f32 %f16, %f4, %f16;
    mul.f32 %f16, %f14, %f16;      // da_r
    mul.f32 %f17, %f13, %f4;       // da_n * r
    mul.f32 %f1, %f2, %f5;         // dh_next seed = dh * z

    // Store dgi_all[bt * 3h + (0,h,2h) + j]
    mul.lo.u64 %rd20, %rd18, %rd10;
    add.u64 %rd20, %rd20, %rd2;
    shl.b64 %rd20, %rd20, 2;
    ld.param.u64 %rd21, [p_dgi_all];
    add.u64 %rd21, %rd21, %rd20;
    st.global.f32 [%rd21], %f16;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f15;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f13;

    // Store dgh_steps[(step * batch + b) * 3h + (0,h,2h) + j]
    mul.lo.u64 %rd20, %rd16, %rd3;
    add.u64 %rd20, %rd20, %rd1;
    mul.lo.u64 %rd20, %rd20, %rd10;
    add.u64 %rd20, %rd20, %rd2;
    shl.b64 %rd20, %rd20, 2;
    ld.param.u64 %rd21, [p_dgh_steps];
    add.u64 %rd21, %rd21, %rd20;
    st.global.f32 [%rd21], %f16;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f15;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f17;

    // Store [da_r, da_z, da_n * r] into smem_gqb
    st.shared.f32 [%rd13], %f16;
    add.u64 %rd22, %rd13, %rd9;
    st.shared.f32 [%rd22], %f15;
    add.u64 %rd22, %rd22, %rd9;
    st.shared.f32 [%rd22], %f17;
    bar.sync 0;

    // Coalesced 4-way unrolled dh_next += sum(g=0..3h-1) smem_gqb[g] * w_hh[g * h + j]
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.u64 %rd22, 0;
    mov.u64 %rd23, %rd15;
    sub.u64 %rd25, %rd10, 3;
GQB_DOT4:
    setp.ge.u64 %p4, %rd22, %rd25;
    @%p4 bra GQB_DOT_TAIL;
    shl.b64 %rd24, %rd22, 2;
    add.u64 %rd24, %rd11, %rd24;
    ld.shared.f32 %f19, [%rd24];
    ld.shared.f32 %f25, [%rd24+4];
    ld.shared.f32 %f26, [%rd24+8];
    ld.shared.f32 %f27, [%rd24+12];
    ld.global.nc.f32 %f20, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    ld.global.nc.f32 %f21, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    ld.global.nc.f32 %f28, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    ld.global.nc.f32 %f29, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    fma.rn.f32 %f1, %f19, %f20, %f1;
    fma.rn.f32 %f22, %f25, %f21, %f22;
    fma.rn.f32 %f23, %f26, %f28, %f23;
    fma.rn.f32 %f24, %f27, %f29, %f24;
    add.u64 %rd22, %rd22, 4;
    bra GQB_DOT4;
GQB_DOT_TAIL:
    add.f32 %f1, %f1, %f22;
    add.f32 %f23, %f23, %f24;
    add.f32 %f1, %f1, %f23;
GQB_DOT:
    setp.ge.u64 %p4, %rd22, %rd10;
    @%p4 bra GQB_DOT_END;
    shl.b64 %rd24, %rd22, 2;
    add.u64 %rd24, %rd11, %rd24;
    ld.shared.f32 %f19, [%rd24];
    ld.global.nc.f32 %f20, [%rd23];
    fma.rn.f32 %f1, %f19, %f20, %f1;
    add.u64 %rd23, %rd23, %rd9;
    add.u64 %rd22, %rd22, 1;
    bra GQB_DOT;
GQB_DOT_END:
    bar.sync 0;
    bra GQB_STEP;

GQB_FINISH:
    @%p2 bra GQB_DONE;
    st.global.f32 [%rd14], %f1;
GQB_DONE:
    ret;
}

.visible .entry ochre_lstm_seq_fwd_f32(
    .param .u64 p_gi_all,
    .param .u64 p_w_hh,
    .param .u64 p_b_total,
    .param .u64 p_h0,
    .param .u64 p_c0,
    .param .u64 p_all_h,
    .param .u64 p_all_c,
    .param .u64 p_hn,
    .param .u64 p_cn,
    .param .u64 p_layer_out,
    .param .u64 p_i_all,
    .param .u64 p_f_all,
    .param .u64 p_g_all,
    .param .u64 p_o_all,
    .param .u64 p_tc_all,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir,
    .param .u32 p_save_cache
)
{
    .shared .f32 smem_lqf[1024];
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<28>;
    .reg .f32 %f<34>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.u32 %r1, %r1, %r6, %r7; // b = ctaid.x * ntid.y + tid.y
    mov.u32 %r2, %tid.x;           // j
    cvt.u64.u32 %rd1, %r1;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LQF_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;         // idx * 4
    shl.b64 %rd9, %rd5, 2;         // h_bytes = h * 4

    mov.f32 %f1, 0f00000000;       // h_cur
    ld.param.u64 %rd10, [p_h0];
    setp.eq.u64 %p2, %rd10, 0;
    @%p2 bra LQF_H0_SET;
    add.u64 %rd10, %rd10, %rd8;
    ld.global.f32 %f1, [%rd10];
LQF_H0_SET:
    mov.f32 %f2, 0f00000000;       // c_cur (kept in register!)
    ld.param.u64 %rd10, [p_c0];
    setp.eq.u64 %p2, %rd10, 0;
    @%p2 bra LQF_C0_SET;
    add.u64 %rd10, %rd10, %rd8;
    ld.global.f32 %f2, [%rd10];
LQF_C0_SET:
    cvt.u64.u32 %rd12, %r7;
    mul.lo.u64 %rd12, %rd12, %rd5;
    shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd11, smem_lqf;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd12, %rd2, 2;
    add.u64 %rd13, %rd11, %rd12;
    st.shared.f32 [%rd13], %f1;

    ld.param.u32 %r3, [p_save_cache];
    setp.eq.u32 %p3, %r3, 0;
    @%p3 bra LQF_NO_INIT_SAVE;
    ld.param.u64 %rd10, [p_all_h];
    add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f1;
    ld.param.u64 %rd10, [p_all_c];
    add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f2;
LQF_NO_INIT_SAVE:
    bar.sync 0;

    // Preload biases [bi, bf, bg, bo]
    ld.param.u64 %rd14, [p_b_total];
    add.u64 %rd14, %rd14, %rd12;
    ld.global.f32 %f3, [%rd14];    // bi
    add.u64 %rd14, %rd14, %rd9;
    ld.global.f32 %f4, [%rd14];    // bf
    add.u64 %rd14, %rd14, %rd9;
    ld.global.f32 %f5, [%rd14];    // bg
    add.u64 %rd14, %rd14, %rd9;
    ld.global.f32 %f6, [%rd14];    // bo

    // Coalesced column pointers in w_hh_t [h, 4h] for gates i, f, g, o
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd12;   // &w_hh_t[0 * 4h + 0*h + j]
    shl.b64 %rd17, %rd9, 2;        // 4h * 4 bytes (row stride between k and k+1)
    add.u64 %rd18, %rd15, %rd9;    // &w_hh_t[0 * 4h + 1*h + j]
    add.u64 %rd19, %rd18, %rd9;    // &w_hh_t[0 * 4h + 2*h + j]
    add.u64 %rd20, %rd19, %rd9;    // &w_hh_t[0 * 4h + 3*h + j]

    mov.f32 %f20, 0fC2A00000;      // -80.0
    mov.f32 %f21, 0f42A00000;      // +80.0
    mov.f32 %f22, 0fC2200000;      // -40.0
    mov.f32 %f23, 0f42200000;      // +40.0
    mov.f32 %f24, 0f3FB8AA3B;      // log2(e)
    mov.f32 %f25, 0f3F800000;      // 1.0

    ld.param.u32 %r4, [p_dir];
    mov.u64 %rd21, 0;              // step
LQF_STEP:
    setp.ge.u64 %p1, %rd21, %rd4;
    @%p1 bra LQF_FINISH;

    setp.eq.u32 %p4, %r4, 0;
    sub.u64 %rd22, %rd4, 1;
    sub.u64 %rd22, %rd22, %rd21;
    selp.u64 %rd22, %rd21, %rd22, %p4; // t

    // Coalesced single pass over k = 0..h for 4 gates using w_hh_t [h, 4h]
    mov.f32 %f7, 0f00000000;       // gh_i
    mov.f32 %f8, 0f00000000;       // gh_f
    mov.f32 %f9, 0f00000000;       // gh_g
    mov.f32 %f10, 0f00000000;      // gh_o
    mov.u64 %rd23, 0;
    mov.u64 %rd16, 0;              // byte offset k * 4h * 4
LQF_DOT:
    setp.ge.u64 %p5, %rd23, %rd5;
    @%p5 bra LQF_DOT_END;
    shl.b64 %rd24, %rd23, 2;
    add.u64 %rd25, %rd11, %rd24;
    ld.shared.f32 %f11, [%rd25];
    add.u64 %rd26, %rd15, %rd16;
    ld.global.nc.f32 %f12, [%rd26];
    fma.rn.f32 %f7, %f11, %f12, %f7;
    add.u64 %rd26, %rd18, %rd16;
    ld.global.nc.f32 %f12, [%rd26];
    fma.rn.f32 %f8, %f11, %f12, %f8;
    add.u64 %rd26, %rd19, %rd16;
    ld.global.nc.f32 %f12, [%rd26];
    fma.rn.f32 %f9, %f11, %f12, %f9;
    add.u64 %rd26, %rd20, %rd16;
    ld.global.nc.f32 %f12, [%rd26];
    fma.rn.f32 %f10, %f11, %f12, %f10;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd23, %rd23, 1;
    bra LQF_DOT;
LQF_DOT_END:

    // bt = b * seq_len + t, gi_all[bt * 4h + j]
    mul.lo.u64 %rd23, %rd1, %rd4;
    add.u64 %rd23, %rd23, %rd22;   // bt
    shl.b64 %rd24, %rd5, 2;        // 4h elements
    mul.lo.u64 %rd24, %rd23, %rd24;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_gi_all];
    add.u64 %rd25, %rd25, %rd24;

    // i = sigmoid(gi_i + gh_i + bi)
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f7;
    add.f32 %f13, %f13, %f3;
    neg.f32 %f13, %f13;
    max.f32 %f13, %f13, %f20;
    min.f32 %f13, %f13, %f21;
    mul.f32 %f13, %f13, %f24;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f25, %f13;
    div.rn.f32 %f26, %f25, %f13;   // iv

    // f = sigmoid(gi_f + gh_f + bf)
    add.u64 %rd25, %rd25, %rd9;
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f8;
    add.f32 %f13, %f13, %f4;
    neg.f32 %f13, %f13;
    max.f32 %f13, %f13, %f20;
    min.f32 %f13, %f13, %f21;
    mul.f32 %f13, %f13, %f24;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f25, %f13;
    div.rn.f32 %f27, %f25, %f13;   // fv

    // g = tanh(gi_g + gh_g + bg)
    add.u64 %rd25, %rd25, %rd9;
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f9;
    add.f32 %f13, %f13, %f5;
    add.f32 %f14, %f13, %f13;
    max.f32 %f14, %f14, %f22;
    min.f32 %f14, %f14, %f23;
    mul.f32 %f14, %f14, %f24;
    ex2.approx.f32 %f14, %f14;
    sub.f32 %f15, %f14, %f25;
    add.f32 %f16, %f14, %f25;
    div.rn.f32 %f28, %f15, %f16;   // gv

    // o = sigmoid(gi_o + gh_o + bo)
    add.u64 %rd25, %rd25, %rd9;
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f10;
    add.f32 %f13, %f13, %f6;
    neg.f32 %f13, %f13;
    max.f32 %f13, %f13, %f20;
    min.f32 %f13, %f13, %f21;
    mul.f32 %f13, %f13, %f24;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f25, %f13;
    div.rn.f32 %f29, %f25, %f13;   // ov

    // c_new = fv * c_prev + iv * gv; tc = tanh(c_new); h_new = ov * tc
    mul.f32 %f2, %f27, %f2;
    fma.rn.f32 %f2, %f26, %f28, %f2;
    add.f32 %f14, %f2, %f2;
    max.f32 %f14, %f14, %f22;
    min.f32 %f14, %f14, %f23;
    mul.f32 %f14, %f14, %f24;
    ex2.approx.f32 %f14, %f14;
    sub.f32 %f15, %f14, %f25;
    add.f32 %f16, %f14, %f25;
    div.rn.f32 %f30, %f15, %f16;   // tc
    mul.f32 %f1, %f29, %f30;       // h_new

    // Write layer_out[bt * out_dim + dir_off + j]
    ld.param.u64 %rd24, [p_out_dim];
    ld.param.u64 %rd25, [p_dir_off];
    mul.lo.u64 %rd26, %rd23, %rd24;
    add.u64 %rd26, %rd26, %rd25;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_layer_out];
    add.u64 %rd27, %rd27, %rd26;
    st.global.f32 [%rd27], %f1;

    @%p3 bra LQF_NEXT;
    mul.lo.u64 %rd24, %rd21, %rd6;
    add.u64 %rd24, %rd24, %rd7;
    shl.b64 %rd24, %rd24, 2;       // step * bh + idx (bytes)
    ld.param.u64 %rd25, [p_i_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f26;
    ld.param.u64 %rd25, [p_f_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f27;
    ld.param.u64 %rd25, [p_g_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f28;
    ld.param.u64 %rd25, [p_o_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f29;
    ld.param.u64 %rd25, [p_tc_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f30;

    shl.b64 %rd26, %rd6, 2;
    add.u64 %rd24, %rd24, %rd26;   // (step + 1) * bh + idx (bytes)
    ld.param.u64 %rd25, [p_all_h];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f1;
    ld.param.u64 %rd25, [p_all_c];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f2;

LQF_NEXT:
    bar.sync 0;
    st.shared.f32 [%rd13], %f1;
    bar.sync 0;
    add.u64 %rd21, %rd21, 1;
    bra LQF_STEP;

LQF_FINISH:
    ld.param.u64 %rd10, [p_hn];
    setp.eq.u64 %p2, %rd10, 0;
    @%p2 bra LQF_CN;
    add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f1;
LQF_CN:
    ld.param.u64 %rd10, [p_cn];
    setp.eq.u64 %p2, %rd10, 0;
    @%p2 bra LQF_DONE;
    add.u64 %rd10, %rd10, %rd8;
    st.global.f32 [%rd10], %f2;
LQF_DONE:
    ret;
}

.visible .entry ochre_lstm_seq_bwd_f32(
    .param .u64 p_d_out,
    .param .u64 p_w_hh,
    .param .u64 p_all_c,
    .param .u64 p_i_all,
    .param .u64 p_f_all,
    .param .u64 p_g_all,
    .param .u64 p_o_all,
    .param .u64 p_tc_all,
    .param .u64 p_dg_all,
    .param .u64 p_dg_steps,
    .param .u64 p_dh_next_io,
    .param .u64 p_dc_next_io,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir
)
{
    .shared .f32 smem_lqb[4096];
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<28>;
    .reg .f32 %f<30>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r6, %ntid.y;
    mov.u32 %r7, %tid.y;
    mad.lo.u32 %r1, %r1, %r6, %r7; // b = ctaid.x * ntid.y + tid.y
    mov.u32 %r2, %tid.x;           // j
    cvt.u64.u32 %rd1, %r1;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LQB_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;         // h_bytes
    shl.b64 %rd10, %rd5, 2;        // h4 = 4 * h elements
    cvt.u64.u32 %rd12, %r7;
    mul.lo.u64 %rd12, %rd12, %rd10;
    shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd11, smem_lqb;
    add.u64 %rd11, %rd11, %rd12;   // &smem_lqb[tid.y * 4h]
    shl.b64 %rd12, %rd2, 2;
    add.u64 %rd13, %rd11, %rd12;   // &smem[j]

    mov.f32 %f1, 0f00000000;       // dh_next
    ld.param.u64 %rd14, [p_dh_next_io];
    setp.eq.u64 %p2, %rd14, 0;
    @%p2 bra LQB_DH_DONE;
    add.u64 %rd14, %rd14, %rd8;
    ld.global.f32 %f1, [%rd14];
LQB_DH_DONE:
    mov.f32 %f3, 0f00000000;       // dc_next
    ld.param.u64 %rd25, [p_dc_next_io];
    setp.eq.u64 %p5, %rd25, 0;
    @%p5 bra LQB_DC_DONE;
    add.u64 %rd25, %rd25, %rd8;
    ld.global.f32 %f3, [%rd25];
LQB_DC_DONE:

    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd12;   // &w_hh[0 * h + j]
    ld.param.u32 %r3, [p_dir];
    mov.f32 %f10, 0f3F800000;      // 1.0

    mov.u64 %rd16, %rd4;
LQB_STEP:
    setp.eq.u64 %p1, %rd16, 0;
    @%p1 bra LQB_FINISH;
    sub.u64 %rd16, %rd16, 1;       // step

    setp.eq.u32 %p3, %r3, 0;
    sub.u64 %rd17, %rd4, 1;
    sub.u64 %rd17, %rd17, %rd16;
    selp.u64 %rd17, %rd16, %rd17, %p3; // t

    // bt = b * seq_len + t
    mul.lo.u64 %rd18, %rd1, %rd4;
    add.u64 %rd18, %rd18, %rd17;
    ld.param.u64 %rd19, [p_out_dim];
    ld.param.u64 %rd20, [p_dir_off];
    mul.lo.u64 %rd21, %rd18, %rd19;
    add.u64 %rd21, %rd21, %rd20;
    add.u64 %rd21, %rd21, %rd2;
    shl.b64 %rd21, %rd21, 2;
    ld.param.u64 %rd22, [p_d_out];
    add.u64 %rd22, %rd22, %rd21;
    ld.global.f32 %f2, [%rd22];
    add.f32 %f2, %f2, %f1;         // dh

    // off_bytes = (step * bh + idx) * 4
    mul.lo.u64 %rd19, %rd16, %rd6;
    add.u64 %rd19, %rd19, %rd7;
    shl.b64 %rd19, %rd19, 2;

    ld.param.u64 %rd20, [p_all_c];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f4, [%rd20];    // cp
    ld.param.u64 %rd20, [p_i_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f5, [%rd20];    // iv
    ld.param.u64 %rd20, [p_f_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f6, [%rd20];    // fv
    ld.param.u64 %rd20, [p_g_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f7, [%rd20];    // gv
    ld.param.u64 %rd20, [p_o_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f8, [%rd20];    // ov
    ld.param.u64 %rd20, [p_tc_all];
    add.u64 %rd20, %rd20, %rd19;
    ld.global.f32 %f9, [%rd20];    // tc

    mul.f32 %f11, %f2, %f9;        // do_v
    mul.f32 %f12, %f9, %f9;
    sub.f32 %f12, %f10, %f12;
    mul.f32 %f12, %f8, %f12;
    fma.rn.f32 %f13, %f2, %f12, %f3; // dc

    sub.f32 %f14, %f10, %f5;
    mul.f32 %f14, %f5, %f14;
    mul.f32 %f14, %f7, %f14;
    mul.f32 %f14, %f13, %f14;      // da_i

    sub.f32 %f15, %f10, %f6;
    mul.f32 %f15, %f6, %f15;
    mul.f32 %f15, %f4, %f15;
    mul.f32 %f15, %f13, %f15;      // da_f

    mul.f32 %f16, %f7, %f7;
    sub.f32 %f16, %f10, %f16;
    mul.f32 %f16, %f5, %f16;
    mul.f32 %f16, %f13, %f16;      // da_g

    sub.f32 %f17, %f10, %f8;
    mul.f32 %f17, %f8, %f17;
    mul.f32 %f17, %f11, %f17;      // da_o

    // Update dc_next in register
    mul.f32 %f3, %f13, %f6;

    // Store dg_all[bt * 4h + (0,h,2h,3h) + j]
    mul.lo.u64 %rd20, %rd18, %rd10;
    add.u64 %rd20, %rd20, %rd2;
    shl.b64 %rd20, %rd20, 2;
    ld.param.u64 %rd21, [p_dg_all];
    add.u64 %rd21, %rd21, %rd20;
    st.global.f32 [%rd21], %f14;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f15;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f16;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f17;

    // Store dg_steps[(step * batch + b) * 4h + (0,h,2h,3h) + j]
    mul.lo.u64 %rd20, %rd16, %rd3;
    add.u64 %rd20, %rd20, %rd1;
    mul.lo.u64 %rd20, %rd20, %rd10;
    add.u64 %rd20, %rd20, %rd2;
    shl.b64 %rd20, %rd20, 2;
    ld.param.u64 %rd21, [p_dg_steps];
    add.u64 %rd21, %rd21, %rd20;
    st.global.f32 [%rd21], %f14;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f15;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f16;
    add.u64 %rd21, %rd21, %rd9;
    st.global.f32 [%rd21], %f17;

    // Store [da_i, da_f, da_g, da_o] into smem_lqb
    st.shared.f32 [%rd13], %f14;
    add.u64 %rd22, %rd13, %rd9;
    st.shared.f32 [%rd22], %f15;
    add.u64 %rd22, %rd22, %rd9;
    st.shared.f32 [%rd22], %f16;
    add.u64 %rd22, %rd22, %rd9;
    st.shared.f32 [%rd22], %f17;
    bar.sync 0;

    // Coalesced 4-way unrolled dh_next = sum(g=0..4h-1) smem_lqb[g] * w_hh[g * h + j]
    mov.f32 %f1, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.u64 %rd22, 0;
    mov.u64 %rd23, %rd15;
    sub.u64 %rd26, %rd10, 3;
LQB_DOT4:
    setp.ge.u64 %p4, %rd22, %rd26;
    @%p4 bra LQB_DOT_TAIL;
    shl.b64 %rd24, %rd22, 2;
    add.u64 %rd24, %rd11, %rd24;
    ld.shared.f32 %f19, [%rd24];
    ld.shared.f32 %f25, [%rd24+4];
    ld.shared.f32 %f26, [%rd24+8];
    ld.shared.f32 %f27, [%rd24+12];
    ld.global.nc.f32 %f20, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    ld.global.nc.f32 %f21, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    ld.global.nc.f32 %f28, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    ld.global.nc.f32 %f29, [%rd23];
    add.u64 %rd23, %rd23, %rd9;
    fma.rn.f32 %f1, %f19, %f20, %f1;
    fma.rn.f32 %f22, %f25, %f21, %f22;
    fma.rn.f32 %f23, %f26, %f28, %f23;
    fma.rn.f32 %f24, %f27, %f29, %f24;
    add.u64 %rd22, %rd22, 4;
    bra LQB_DOT4;
LQB_DOT_TAIL:
    add.f32 %f1, %f1, %f22;
    add.f32 %f23, %f23, %f24;
    add.f32 %f1, %f1, %f23;
LQB_DOT:
    setp.ge.u64 %p4, %rd22, %rd10;
    @%p4 bra LQB_DOT_END;
    shl.b64 %rd24, %rd22, 2;
    add.u64 %rd24, %rd11, %rd24;
    ld.shared.f32 %f19, [%rd24];
    ld.global.nc.f32 %f20, [%rd23];
    fma.rn.f32 %f1, %f19, %f20, %f1;
    add.u64 %rd23, %rd23, %rd9;
    add.u64 %rd22, %rd22, 1;
    bra LQB_DOT;
LQB_DOT_END:
    bar.sync 0;
    bra LQB_STEP;

LQB_FINISH:
    @%p2 bra LQB_WR_DC;
    st.global.f32 [%rd14], %f1;
LQB_WR_DC:
    @%p5 bra LQB_DONE;
    st.global.f32 [%rd25], %f3;
LQB_DONE:
    ret;
}

.visible .entry ochre_gru_coop_fwd_f32(
    .param .u64 p_gi_all,
    .param .u64 p_w_hh,
    .param .u64 p_biases,
    .param .u64 p_h0,
    .param .u64 p_h_a,
    .param .u64 p_h_b,
    .param .u64 p_bar,
    .param .u64 p_all_h,
    .param .u64 p_hn,
    .param .u64 p_layer_out,
    .param .u64 p_r_all,
    .param .u64 p_z_all,
    .param .u64 p_n_all,
    .param .u64 p_ghn_all,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir,
    .param .u32 p_save_cache
)
{
    .shared .f32 smem_w_gc[1536];
    .reg .pred %p<7>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<32>;

    mov.u32 %r1, %ctaid.x;         // c = 0..h/4-1
    mov.u32 %r2, %tid.x;           // tid = b * 4 + jl
    mov.u32 %r3, %ntid.x;          // block_x = batch * 4
    mov.u32 %r4, %nctaid.x;        // grid_x = h / 4
    shr.u32 %r5, %r2, 2;           // b
    and.b32 %r6, %r2, 3;           // jl
    shl.b32 %r7, %r1, 2;           // j_base = c * 4
    add.u32 %r8, %r7, %r6;         // j = c * 4 + jl

    cvt.u64.u32 %rd1, %r5;         // b
    cvt.u64.u32 %rd2, %r8;         // j
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];

    // Cooperatively load W_hh rows for our 4 hidden indices (3 gates * 4 * h) into smem_w_gc
    mul.lo.u64 %rd6, %rd5, 12;     // total_w = 12 * h
    cvt.u64.u32 %rd7, %r2;         // idx = tid
    cvt.u64.u32 %rd8, %r3;         // stride = block_x
    cvt.u64.u32 %rd9, %r7;         // j_base
    mov.u64 %rd10, smem_w_gc;
    ld.param.u64 %rd11, [p_w_hh];
GC_LOAD_W:
    setp.ge.u64 %p1, %rd7, %rd6;
    @%p1 bra GC_LOAD_W_DONE;
    div.u64 %rd12, %rd7, %rd5;     // row_local = 0..11
    rem.u64 %rd13, %rd7, %rd5;     // k = 0..h-1
    shr.u64 %rd14, %rd12, 2;       // gate = 0..2
    and.b64 %rd15, %rd12, 3;       // jl_w = 0..3
    mul.lo.u64 %rd16, %rd14, %rd5;
    add.u64 %rd16, %rd16, %rd9;
    add.u64 %rd16, %rd16, %rd15;   // global_row = gate * h + j_base + jl_w
    mul.lo.u64 %rd16, %rd16, %rd5;
    add.u64 %rd16, %rd16, %rd13;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd11, %rd16;
    ld.global.nc.f32 %f1, [%rd16];
    shl.b64 %rd17, %rd7, 2;
    add.u64 %rd17, %rd10, %rd17;
    st.shared.f32 [%rd17], %f1;
    add.u64 %rd7, %rd7, %rd8;
    bra GC_LOAD_W;
GC_LOAD_W_DONE:

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh = batch * h
    mul.lo.u64 %rd7, %rd1, %rd5;   // b * h
    add.u64 %rd8, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd9, %rd8, 2;         // idx * 4
    shl.b64 %rd11, %rd5, 2;        // h_bytes = h * 4

    // Initialize h_cur from h0 (or 0.0) into p_h_a[idx]
    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd12, [p_h0];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra GC_H0_SET;
    add.u64 %rd12, %rd12, %rd9;
    ld.global.f32 %f1, [%rd12];
GC_H0_SET:
    ld.param.u64 %rd13, [p_h_a];   // h_in
    ld.param.u64 %rd14, [p_h_b];   // h_out
    add.u64 %rd15, %rd13, %rd9;
    st.global.f32 [%rd15], %f1;

    ld.param.u32 %r9, [p_save_cache];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra GC_NO_H0_SAVE;
    ld.param.u64 %rd15, [p_all_h];
    add.u64 %rd15, %rd15, %rd9;
    st.global.f32 [%rd15], %f1;
GC_NO_H0_SAVE:

    // Initial cooperative grid barrier so all CTAs see initialized h_a
    ld.param.u64 %rd29, [p_bar];
    mov.u32 %r10, %r4;             // bar_target = grid_x
    bar.sync 0;
    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra GC_BAR0_DONE;
    membar.gl;
    atom.global.add.u32 %r11, [%rd29], 1;
GC_BAR0_SPIN:
    ld.volatile.global.u32 %r11, [%rd29];
    setp.lt.u32 %p5, %r11, %r10;
    @%p5 bra GC_BAR0_SPIN;
    membar.gl;
GC_BAR0_DONE:
    bar.sync 0;

    // Preload packed biases [br_sum, bz_sum, bi_n, bh_n] for column j
    shl.b64 %rd15, %rd2, 2;        // j * 4
    ld.param.u64 %rd16, [p_biases];
    add.u64 %rd16, %rd16, %rd15;
    ld.global.f32 %f2, [%rd16];    // br_sum
    add.u64 %rd16, %rd16, %rd11;
    ld.global.f32 %f3, [%rd16];    // bz_sum
    add.u64 %rd16, %rd16, %rd11;
    ld.global.f32 %f4, [%rd16];    // bi_n
    add.u64 %rd16, %rd16, %rd11;
    ld.global.f32 %f5, [%rd16];    // bh_n

    // Precompute shared-memory base pointers for this thread's jl across gates 0, 1, 2
    cvt.u64.u32 %rd15, %r6;        // jl
    mul.lo.u64 %rd15, %rd15, %rd5;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd10, %rd15;   // &smem_w_gc[(0*4 + jl)*h]
    shl.b64 %rd17, %rd11, 2;       // 4 * h * 4 bytes (gate stride)
    add.u64 %rd18, %rd16, %rd17;   // &smem_w_gc[(1*4 + jl)*h]
    add.u64 %rd19, %rd18, %rd17;   // &smem_w_gc[(2*4 + jl)*h]

    mov.f32 %f20, 0fC2A00000;      // -80.0
    mov.f32 %f21, 0f42A00000;      // +80.0
    mov.f32 %f22, 0fC2200000;      // -40.0
    mov.f32 %f23, 0f42200000;      // +40.0
    mov.f32 %f24, 0f3FB8AA3B;      // log2(e)
    mov.f32 %f25, 0f3F800000;      // 1.0

    ld.param.u32 %r9, [p_dir];
    mov.u64 %rd20, 0;              // step
GC_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra GC_FINISH;

    setp.eq.u32 %p4, %r9, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p4; // t

    // Dot product against shared-memory-pinned W_hh (zero global weight reads!)
    mov.f32 %f6, 0f00000000;       // gh_r
    mov.f32 %f7, 0f00000000;       // gh_z
    mov.f32 %f8, 0f00000000;       // gh_n
    shl.b64 %rd22, %rd7, 2;        // b * h * 4
    add.u64 %rd22, %rd13, %rd22;   // &h_in[b * h]
    mov.u64 %rd23, 0;              // k_bytes = 0
GC_DOT:
    setp.ge.u64 %p5, %rd23, %rd11;
    @%p5 bra GC_DOT_END;
    add.u64 %rd24, %rd22, %rd23;
    ld.global.f32 %f9, [%rd24];
    add.u64 %rd25, %rd16, %rd23;
    ld.shared.f32 %f10, [%rd25];
    fma.rn.f32 %f6, %f9, %f10, %f6;
    add.u64 %rd25, %rd18, %rd23;
    ld.shared.f32 %f10, [%rd25];
    fma.rn.f32 %f7, %f9, %f10, %f7;
    add.u64 %rd25, %rd19, %rd23;
    ld.shared.f32 %f10, [%rd25];
    fma.rn.f32 %f8, %f9, %f10, %f8;
    add.u64 %rd23, %rd23, 4;
    bra GC_DOT;
GC_DOT_END:

    // bt = b * seq_len + t, gi_all[bt * 3h + j]
    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;   // bt
    mul.lo.u64 %rd23, %rd5, 3;
    mul.lo.u64 %rd23, %rd22, %rd23;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_gi_all];
    add.u64 %rd24, %rd24, %rd23;

    // r = sigmoid(gi_r + gh_r + br_sum)
    ld.global.f32 %f11, [%rd24];
    add.f32 %f11, %f11, %f6;
    add.f32 %f11, %f11, %f2;
    neg.f32 %f11, %f11;
    max.f32 %f11, %f11, %f20;
    min.f32 %f11, %f11, %f21;
    mul.f32 %f11, %f11, %f24;
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f25, %f11;
    div.rn.f32 %f26, %f25, %f11;   // r

    // z = sigmoid(gi_z + gh_z + bz_sum)
    add.u64 %rd24, %rd24, %rd11;
    ld.global.f32 %f11, [%rd24];
    add.f32 %f11, %f11, %f7;
    add.f32 %f11, %f11, %f3;
    neg.f32 %f11, %f11;
    max.f32 %f11, %f11, %f20;
    min.f32 %f11, %f11, %f21;
    mul.f32 %f11, %f11, %f24;
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f25, %f11;
    div.rn.f32 %f27, %f25, %f11;   // z

    // ghn = gh_n + bh_n; n = tanh(gi_n + bi_n + r * ghn)
    add.u64 %rd24, %rd24, %rd11;
    ld.global.f32 %f11, [%rd24];
    add.f32 %f28, %f8, %f5;        // ghn
    add.f32 %f11, %f11, %f4;
    fma.rn.f32 %f11, %f26, %f28, %f11;
    add.f32 %f12, %f11, %f11;
    max.f32 %f12, %f12, %f22;
    min.f32 %f12, %f12, %f23;
    mul.f32 %f12, %f12, %f24;
    ex2.approx.f32 %f12, %f12;
    sub.f32 %f13, %f12, %f25;
    add.f32 %f14, %f12, %f25;
    div.rn.f32 %f29, %f13, %f14;   // n

    // h_cur = (1 - z) * n + z * h_prev
    sub.f32 %f15, %f25, %f27;
    mul.f32 %f30, %f15, %f29;
    fma.rn.f32 %f1, %f27, %f1, %f30;

    // Write layer_out and h_out
    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd24, [p_layer_out];
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;

    add.u64 %rd25, %rd14, %rd9;
    st.global.f32 [%rd25], %f1;

    @%p3 bra GC_NEXT;
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd8;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_r_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f26;
    ld.param.u64 %rd24, [p_z_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f27;
    ld.param.u64 %rd24, [p_n_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f29;
    ld.param.u64 %rd24, [p_ghn_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f28;
    shl.b64 %rd25, %rd6, 2;
    add.u64 %rd23, %rd23, %rd25;
    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f1;

GC_NEXT:
    add.u64 %rd20, %rd20, 1;
    setp.ge.u64 %p6, %rd20, %rd4;
    @%p6 bra GC_FINISH;

    // Cooperative grid barrier before next timestep
    add.u32 %r10, %r10, %r4;
    bar.sync 0;
    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra GC_BAR_DONE;
    membar.gl;
    atom.global.add.u32 %r11, [%rd29], 1;
GC_BAR_SPIN:
    ld.volatile.global.u32 %r11, [%rd29];
    setp.lt.u32 %p5, %r11, %r10;
    @%p5 bra GC_BAR_SPIN;
    membar.gl;
GC_BAR_DONE:
    bar.sync 0;

    // Swap h_in (%rd13) <-> h_out (%rd14)
    mov.u64 %rd26, %rd13;
    mov.u64 %rd13, %rd14;
    mov.u64 %rd14, %rd26;
    bra GC_STEP;

GC_FINISH:
    ld.param.u64 %rd12, [p_hn];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra GC_DONE;
    add.u64 %rd12, %rd12, %rd9;
    st.global.f32 [%rd12], %f1;
GC_DONE:
    ret;
}

.visible .entry ochre_lstm_coop_fwd_f32(
    .param .u64 p_gi_all,
    .param .u64 p_w_hh,
    .param .u64 p_b_total,
    .param .u64 p_h0,
    .param .u64 p_c0,
    .param .u64 p_h_a,
    .param .u64 p_h_b,
    .param .u64 p_bar,
    .param .u64 p_all_h,
    .param .u64 p_all_c,
    .param .u64 p_hn,
    .param .u64 p_cn,
    .param .u64 p_layer_out,
    .param .u64 p_i_all,
    .param .u64 p_f_all,
    .param .u64 p_g_all,
    .param .u64 p_o_all,
    .param .u64 p_tc_all,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_h,
    .param .u64 p_out_dim,
    .param .u64 p_dir_off,
    .param .u32 p_dir,
    .param .u32 p_save_cache
)
{
    .shared .f32 smem_w_lc[2048];
    .reg .pred %p<7>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<34>;

    mov.u32 %r1, %ctaid.x;         // c = 0..h/4-1
    mov.u32 %r2, %tid.x;           // tid = b * 4 + jl
    mov.u32 %r3, %ntid.x;          // block_x = batch * 4
    mov.u32 %r4, %nctaid.x;        // grid_x = h / 4
    shr.u32 %r5, %r2, 2;           // b
    and.b32 %r6, %r2, 3;           // jl
    shl.b32 %r7, %r1, 2;           // j_base = c * 4
    add.u32 %r8, %r7, %r6;         // j = c * 4 + jl

    cvt.u64.u32 %rd1, %r5;         // b
    cvt.u64.u32 %rd2, %r8;         // j
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];

    // Cooperatively load W_hh rows for our 4 hidden indices (4 gates * 4 * h) into smem_w_lc
    shl.b64 %rd6, %rd5, 4;         // total_w = 16 * h
    cvt.u64.u32 %rd7, %r2;         // idx = tid
    cvt.u64.u32 %rd8, %r3;         // stride = block_x
    cvt.u64.u32 %rd9, %r7;         // j_base
    mov.u64 %rd10, smem_w_lc;
    ld.param.u64 %rd11, [p_w_hh];
LC_LOAD_W:
    setp.ge.u64 %p1, %rd7, %rd6;
    @%p1 bra LC_LOAD_W_DONE;
    div.u64 %rd12, %rd7, %rd5;     // row_local = 0..15
    rem.u64 %rd13, %rd7, %rd5;     // k = 0..h-1
    shr.u64 %rd14, %rd12, 2;       // gate = 0..3
    and.b64 %rd15, %rd12, 3;       // jl_w = 0..3
    mul.lo.u64 %rd16, %rd14, %rd5;
    add.u64 %rd16, %rd16, %rd9;
    add.u64 %rd16, %rd16, %rd15;
    mul.lo.u64 %rd16, %rd16, %rd5;
    add.u64 %rd16, %rd16, %rd13;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd11, %rd16;
    ld.global.nc.f32 %f1, [%rd16];
    shl.b64 %rd17, %rd7, 2;
    add.u64 %rd17, %rd10, %rd17;
    st.shared.f32 [%rd17], %f1;
    add.u64 %rd7, %rd7, %rd8;
    bra LC_LOAD_W;
LC_LOAD_W_DONE:

    mul.lo.u64 %rd6, %rd3, %rd5;   // bh
    mul.lo.u64 %rd7, %rd1, %rd5;   // b * h
    add.u64 %rd8, %rd7, %rd2;      // idx = b * h + j
    shl.b64 %rd9, %rd8, 2;         // idx * 4
    shl.b64 %rd11, %rd5, 2;        // h_bytes = h * 4

    mov.f32 %f1, 0f00000000;       // h_cur
    ld.param.u64 %rd12, [p_h0];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra LC_H0_SET;
    add.u64 %rd12, %rd12, %rd9;
    ld.global.f32 %f1, [%rd12];
LC_H0_SET:
    mov.f32 %f2, 0f00000000;       // c_cur (kept in register!)
    ld.param.u64 %rd12, [p_c0];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra LC_C0_SET;
    add.u64 %rd12, %rd12, %rd9;
    ld.global.f32 %f2, [%rd12];
LC_C0_SET:
    ld.param.u64 %rd13, [p_h_a];   // h_in
    ld.param.u64 %rd14, [p_h_b];   // h_out
    add.u64 %rd15, %rd13, %rd9;
    st.global.f32 [%rd15], %f1;

    ld.param.u32 %r9, [p_save_cache];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra LC_NO_INIT_SAVE;
    ld.param.u64 %rd15, [p_all_h];
    add.u64 %rd15, %rd15, %rd9;
    st.global.f32 [%rd15], %f1;
    ld.param.u64 %rd15, [p_all_c];
    add.u64 %rd15, %rd15, %rd9;
    st.global.f32 [%rd15], %f2;
LC_NO_INIT_SAVE:

    // Initial cooperative grid barrier
    ld.param.u64 %rd31, [p_bar];
    mov.u32 %r10, %r4;
    bar.sync 0;
    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra LC_BAR0_DONE;
    membar.gl;
    atom.global.add.u32 %r11, [%rd31], 1;
LC_BAR0_SPIN:
    ld.volatile.global.u32 %r11, [%rd31];
    setp.lt.u32 %p5, %r11, %r10;
    @%p5 bra LC_BAR0_SPIN;
    membar.gl;
LC_BAR0_DONE:
    bar.sync 0;

    // Preload biases [bi, bf, bg, bo]
    shl.b64 %rd15, %rd2, 2;
    ld.param.u64 %rd16, [p_b_total];
    add.u64 %rd16, %rd16, %rd15;
    ld.global.f32 %f3, [%rd16];    // bi
    add.u64 %rd16, %rd16, %rd11;
    ld.global.f32 %f4, [%rd16];    // bf
    add.u64 %rd16, %rd16, %rd11;
    ld.global.f32 %f5, [%rd16];    // bg
    add.u64 %rd16, %rd16, %rd11;
    ld.global.f32 %f6, [%rd16];    // bo

    // Precompute shared-memory base pointers for gates 0, 1, 2, 3
    cvt.u64.u32 %rd15, %r6;        // jl
    mul.lo.u64 %rd15, %rd15, %rd5;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd10, %rd15;   // gate 0 (i)
    shl.b64 %rd17, %rd11, 2;       // 4 * h * 4 bytes
    add.u64 %rd18, %rd16, %rd17;   // gate 1 (f)
    add.u64 %rd19, %rd18, %rd17;   // gate 2 (g)
    add.u64 %rd20, %rd19, %rd17;   // gate 3 (o)

    mov.f32 %f20, 0fC2A00000;      // -80.0
    mov.f32 %f21, 0f42A00000;      // +80.0
    mov.f32 %f22, 0fC2200000;      // -40.0
    mov.f32 %f23, 0f42200000;      // +40.0
    mov.f32 %f24, 0f3FB8AA3B;      // log2(e)
    mov.f32 %f25, 0f3F800000;      // 1.0

    ld.param.u32 %r9, [p_dir];
    mov.u64 %rd21, 0;              // step
LC_STEP:
    setp.ge.u64 %p1, %rd21, %rd4;
    @%p1 bra LC_FINISH;

    setp.eq.u32 %p4, %r9, 0;
    sub.u64 %rd22, %rd4, 1;
    sub.u64 %rd22, %rd22, %rd21;
    selp.u64 %rd22, %rd21, %rd22, %p4; // t

    // Dot product against shared-memory-pinned W_hh (zero global weight reads!)
    mov.f32 %f7, 0f00000000;       // gh_i
    mov.f32 %f8, 0f00000000;       // gh_f
    mov.f32 %f9, 0f00000000;       // gh_g
    mov.f32 %f10, 0f00000000;      // gh_o
    shl.b64 %rd23, %rd7, 2;        // b * h * 4
    add.u64 %rd23, %rd13, %rd23;   // &h_in[b * h]
    mov.u64 %rd24, 0;              // k_bytes
LC_DOT:
    setp.ge.u64 %p5, %rd24, %rd11;
    @%p5 bra LC_DOT_END;
    add.u64 %rd25, %rd23, %rd24;
    ld.global.f32 %f11, [%rd25];
    add.u64 %rd26, %rd16, %rd24;
    ld.shared.f32 %f12, [%rd26];
    fma.rn.f32 %f7, %f11, %f12, %f7;
    add.u64 %rd26, %rd18, %rd24;
    ld.shared.f32 %f12, [%rd26];
    fma.rn.f32 %f8, %f11, %f12, %f8;
    add.u64 %rd26, %rd19, %rd24;
    ld.shared.f32 %f12, [%rd26];
    fma.rn.f32 %f9, %f11, %f12, %f9;
    add.u64 %rd26, %rd20, %rd24;
    ld.shared.f32 %f12, [%rd26];
    fma.rn.f32 %f10, %f11, %f12, %f10;
    add.u64 %rd24, %rd24, 4;
    bra LC_DOT;
LC_DOT_END:

    // bt = b * seq_len + t, gi_all[bt * 4h + j]
    mul.lo.u64 %rd23, %rd1, %rd4;
    add.u64 %rd23, %rd23, %rd22;   // bt
    shl.b64 %rd24, %rd5, 2;        // 4h elements
    mul.lo.u64 %rd24, %rd23, %rd24;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_gi_all];
    add.u64 %rd25, %rd25, %rd24;

    // i = sigmoid(gi_i + gh_i + bi)
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f7;
    add.f32 %f13, %f13, %f3;
    neg.f32 %f13, %f13;
    max.f32 %f13, %f13, %f20;
    min.f32 %f13, %f13, %f21;
    mul.f32 %f13, %f13, %f24;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f25, %f13;
    div.rn.f32 %f26, %f25, %f13;   // iv

    // f = sigmoid(gi_f + gh_f + bf)
    add.u64 %rd25, %rd25, %rd11;
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f8;
    add.f32 %f13, %f13, %f4;
    neg.f32 %f13, %f13;
    max.f32 %f13, %f13, %f20;
    min.f32 %f13, %f13, %f21;
    mul.f32 %f13, %f13, %f24;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f25, %f13;
    div.rn.f32 %f27, %f25, %f13;   // fv

    // g = tanh(gi_g + gh_g + bg)
    add.u64 %rd25, %rd25, %rd11;
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f9;
    add.f32 %f13, %f13, %f5;
    add.f32 %f14, %f13, %f13;
    max.f32 %f14, %f14, %f22;
    min.f32 %f14, %f14, %f23;
    mul.f32 %f14, %f14, %f24;
    ex2.approx.f32 %f14, %f14;
    sub.f32 %f15, %f14, %f25;
    add.f32 %f16, %f14, %f25;
    div.rn.f32 %f28, %f15, %f16;   // gv

    // o = sigmoid(gi_o + gh_o + bo)
    add.u64 %rd25, %rd25, %rd11;
    ld.global.f32 %f13, [%rd25];
    add.f32 %f13, %f13, %f10;
    add.f32 %f13, %f13, %f6;
    neg.f32 %f13, %f13;
    max.f32 %f13, %f13, %f20;
    min.f32 %f13, %f13, %f21;
    mul.f32 %f13, %f13, %f24;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f25, %f13;
    div.rn.f32 %f29, %f25, %f13;   // ov

    // c_new = fv * c_prev + iv * gv; tc = tanh(c_new); h_new = ov * tc
    mul.f32 %f2, %f27, %f2;
    fma.rn.f32 %f2, %f26, %f28, %f2;
    add.f32 %f14, %f2, %f2;
    max.f32 %f14, %f14, %f22;
    min.f32 %f14, %f14, %f23;
    mul.f32 %f14, %f14, %f24;
    ex2.approx.f32 %f14, %f14;
    sub.f32 %f15, %f14, %f25;
    add.f32 %f16, %f14, %f25;
    div.rn.f32 %f30, %f15, %f16;   // tc
    mul.f32 %f1, %f29, %f30;       // h_new

    // Write layer_out and h_out
    ld.param.u64 %rd24, [p_out_dim];
    ld.param.u64 %rd25, [p_dir_off];
    mul.lo.u64 %rd26, %rd23, %rd24;
    add.u64 %rd26, %rd26, %rd25;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_layer_out];
    add.u64 %rd27, %rd27, %rd26;
    st.global.f32 [%rd27], %f1;

    add.u64 %rd26, %rd14, %rd9;
    st.global.f32 [%rd26], %f1;

    @%p3 bra LC_NEXT;
    mul.lo.u64 %rd24, %rd21, %rd6;
    add.u64 %rd24, %rd24, %rd8;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_i_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f26;
    ld.param.u64 %rd25, [p_f_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f27;
    ld.param.u64 %rd25, [p_g_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f28;
    ld.param.u64 %rd25, [p_o_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f29;
    ld.param.u64 %rd25, [p_tc_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f30;
    shl.b64 %rd26, %rd6, 2;
    add.u64 %rd24, %rd24, %rd26;
    ld.param.u64 %rd25, [p_all_h];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f1;
    ld.param.u64 %rd25, [p_all_c];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f2;

LC_NEXT:
    add.u64 %rd21, %rd21, 1;
    setp.ge.u64 %p6, %rd21, %rd4;
    @%p6 bra LC_FINISH;

    // Cooperative grid barrier before next timestep
    add.u32 %r10, %r10, %r4;
    bar.sync 0;
    setp.ne.u32 %p4, %r2, 0;
    @%p4 bra LC_BAR_DONE;
    membar.gl;
    atom.global.add.u32 %r11, [%rd31], 1;
LC_BAR_SPIN:
    ld.volatile.global.u32 %r11, [%rd31];
    setp.lt.u32 %p5, %r11, %r10;
    @%p5 bra LC_BAR_SPIN;
    membar.gl;
LC_BAR_DONE:
    bar.sync 0;

    // Swap h_in (%rd13) <-> h_out (%rd14)
    mov.u64 %rd28, %rd13;
    mov.u64 %rd13, %rd14;
    mov.u64 %rd14, %rd28;
    bra LC_STEP;

LC_FINISH:
    ld.param.u64 %rd12, [p_hn];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra LC_CN;
    add.u64 %rd12, %rd12, %rd9;
    st.global.f32 [%rd12], %f1;
LC_CN:
    ld.param.u64 %rd12, [p_cn];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra LC_DONE;
    add.u64 %rd12, %rd12, %rd9;
    st.global.f32 [%rd12], %f2;
LC_DONE:
    ret;
}

.visible .entry ochre_rope_fwd_bwd_f32(
    .param .u64 p_data,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_total_pairs,
    .param .u64 p_seq_len,
    .param .u64 p_half_dim,
    .param .u64 p_offset,
    .param .u32 p_inverse
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<8>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // pair idx
    ld.param.u64 %rd2, [p_total_pairs];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra ROPE_DONE;

    ld.param.u64 %rd3, [p_half_dim];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_offset];

    rem.u64 %rd6, %rd1, %rd3;      // d in 0..half
    div.u64 %rd7, %rd1, %rd3;      // token_idx
    rem.u64 %rd8, %rd7, %rd4;      // s in 0..seq_len
    add.u64 %rd8, %rd8, %rd5;      // pos = offset + s

    // cos/sin offset: (pos * half + d) * 4
    mul.lo.u64 %rd9, %rd8, %rd3;
    add.u64 %rd9, %rd9, %rd6;
    shl.b64 %rd9, %rd9, 2;
    ld.param.u64 %rd10, [p_cos];
    add.u64 %rd10, %rd10, %rd9;
    ld.global.f32 %f3, [%rd10];    // c
    ld.param.u64 %rd10, [p_sin];
    add.u64 %rd10, %rd10, %rd9;
    ld.global.f32 %f4, [%rd10];    // sn

    // data offsets: base0 = (token_idx * 2 * half + d) * 4, base1 = base0 + half * 4
    shl.b64 %rd11, %rd3, 1;        // head_dim = 2 * half
    mul.lo.u64 %rd12, %rd7, %rd11;
    add.u64 %rd12, %rd12, %rd6;
    shl.b64 %rd12, %rd12, 2;
    ld.param.u64 %rd13, [p_data];
    add.u64 %rd13, %rd13, %rd12;   // &data[base + d]
    shl.b64 %rd14, %rd3, 2;        // half * 4
    add.u64 %rd14, %rd13, %rd14;   // &data[base + half + d]

    ld.global.f32 %f1, [%rd13];    // x0
    ld.global.f32 %f2, [%rd14];    // x1

    ld.param.u32 %r4, [p_inverse];
    setp.ne.u32 %p2, %r4, 0;
    @%p2 bra ROPE_INV;

    // Forward: y0 = x0*c - x1*sn, y1 = x0*sn + x1*c
    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f5, %f5, %f6;
    mul.f32 %f7, %f1, %f4;
    fma.rn.f32 %f7, %f2, %f3, %f7;
    bra ROPE_STORE;

ROPE_INV:
    // Inverse: y0 = x0*c + x1*sn, y1 = -x0*sn + x1*c
    mul.f32 %f5, %f1, %f3;
    fma.rn.f32 %f5, %f2, %f4, %f5;
    mul.f32 %f6, %f2, %f3;
    mul.f32 %f7, %f1, %f4;
    sub.f32 %f7, %f6, %f7;

ROPE_STORE:
    st.global.f32 [%rd13], %f5;
    st.global.f32 [%rd14], %f7;
ROPE_DONE:
    ret;
}

.visible .entry ochre_swiglu_fwd_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<11>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SWF_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_gate];
    ld.param.u64 %rd5, [p_up];
    ld.param.u64 %rd6, [p_out];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    ld.global.f32 %f1, [%rd4];     // g
    ld.global.f32 %f2, [%rd5];     // u

    neg.f32 %f3, %f1;
    mov.f32 %f4, 0fC2A00000;       // -80.0
    mov.f32 %f5, 0f42A00000;       // +80.0
    max.f32 %f3, %f3, %f4;
    min.f32 %f3, %f3, %f5;
    mov.f32 %f6, 0f3FB8AA3B;       // log2(e)
    mul.f32 %f3, %f3, %f6;
    ex2.approx.f32 %f7, %f3;
    mov.f32 %f8, 0f3F800000;
    add.f32 %f9, %f8, %f7;
    div.rn.f32 %f10, %f1, %f9;     // silu(g)
    mul.f32 %f10, %f10, %f2;       // silu(g) * u
    st.global.f32 [%rd6], %f10;
SWF_DONE:
    ret;
}

.visible .entry ochre_swiglu_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_dgate,
    .param .u64 p_dup,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<16>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SWB_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_dy];
    ld.param.u64 %rd5, [p_gate];
    ld.param.u64 %rd6, [p_up];
    ld.param.u64 %rd7, [p_dgate];
    ld.param.u64 %rd8, [p_dup];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    add.u64 %rd7, %rd7, %rd3;
    add.u64 %rd8, %rd8, %rd3;

    ld.global.f32 %f1, [%rd4];     // dy
    ld.global.f32 %f2, [%rd5];     // g
    ld.global.f32 %f3, [%rd6];     // u

    neg.f32 %f4, %f2;
    mov.f32 %f5, 0fC2A00000;
    mov.f32 %f6, 0f42A00000;
    max.f32 %f4, %f4, %f5;
    min.f32 %f4, %f4, %f6;
    mov.f32 %f7, 0f3FB8AA3B;
    mul.f32 %f4, %f4, %f7;
    ex2.approx.f32 %f8, %f4;
    mov.f32 %f9, 0f3F800000;       // 1.0
    add.f32 %f10, %f9, %f8;
    div.rn.f32 %f11, %f9, %f10;    // sig

    // dup = dy * g * sig
    mul.f32 %f12, %f2, %f11;       // silu(g)
    mul.f32 %f13, %f1, %f12;       // dup
    st.global.f32 [%rd8], %f13;

    // dgate = dy * u * sig * (1 + g * (1 - sig))
    sub.f32 %f14, %f9, %f11;       // 1 - sig
    fma.rn.f32 %f14, %f2, %f14, %f9; // 1 + g * (1 - sig)
    mul.f32 %f15, %f11, %f14;      // dsilu
    mul.f32 %f15, %f15, %f3;
    mul.f32 %f15, %f15, %f1;
    st.global.f32 [%rd7], %f15;
SWB_DONE:
    ret;
}

.visible .entry ochre_flash_sdpa_fwd_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_out,
    .param .u64 p_lse,
    .param .u64 p_total_q_rows,
    .param .u64 p_num_heads,
    .param .u64 p_num_kv_heads,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u64 p_head_dim,
    .param .u32 p_causal,
    .param .u64 p_kv_offset,
    .param .f32 p_scale
)
{
    .shared .f32 smem_fsf_s[64];
    .shared .f32 smem_fsf_p[64];
    .shared .f32 smem_fsf_r[64];
    .reg .pred %p<6>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<26>;
    .reg .f32 %f<18>;

    mov.u32 %r4, %ctaid.x;         // row_idx = bh * q_len + qi
    mov.u32 %r1, %tid.x;           // tid in 0..63
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_q_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra FSF_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    ld.param.u64 %rd5, [p_head_dim];
    ld.param.u64 %rd6, [p_num_heads];
    ld.param.u64 %rd7, [p_num_kv_heads];

    div.u64 %rd8, %rd1, %rd3;      // bh
    rem.u64 %rd9, %rd1, %rd3;      // qi
    div.u64 %rd10, %rd8, %rd6;     // b
    rem.u64 %rd11, %rd8, %rd6;     // h
    div.u64 %rd12, %rd6, %rd7;     // group_size
    div.u64 %rd11, %rd11, %rd12;   // kv_h
    mul.lo.u64 %rd10, %rd10, %rd7;
    add.u64 %rd10, %rd10, %rd11;   // kv_bh = b * num_kv_heads + kv_h

    // valid_kv = causal ? min(kv_offset + qi + 1, kv_len) : kv_len
    mov.u64 %rd12, %rd4;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra FSF_VKV_OK;
    ld.param.u64 %rd13, [p_kv_offset];
    add.u64 %rd13, %rd13, %rd9;
    add.u64 %rd13, %rd13, 1;
    min.u64 %rd12, %rd12, %rd13;
FSF_VKV_OK:

    // Base pointers: q_row, out_row, k_head, v_head
    mul.lo.u64 %rd14, %rd1, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd15, [p_q];
    add.u64 %rd15, %rd15, %rd14;   // q_row
    ld.param.u64 %rd16, [p_out];
    add.u64 %rd16, %rd16, %rd14;   // out_row

    mul.lo.u64 %rd14, %rd10, %rd4;
    mul.lo.u64 %rd14, %rd14, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd17, [p_k];
    add.u64 %rd17, %rd17, %rd14;   // k_head
    ld.param.u64 %rd18, [p_v];
    add.u64 %rd18, %rd18, %rd14;   // v_head

    // Handle valid_kv == 0 uniformly
    setp.ne.u64 %p2, %rd12, 0;
    @%p2 bra FSF_INIT;
    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd19, %r1;
FSF_ZERO:
    setp.ge.u64 %p3, %rd19, %rd5;
    @%p3 bra FSF_ZERO_LSE;
    shl.b64 %rd20, %rd19, 2;
    add.u64 %rd21, %rd16, %rd20;
    st.global.f32 [%rd21], %f1;
    add.u64 %rd19, %rd19, 64;
    bra FSF_ZERO;
FSF_ZERO_LSE:
    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra FSF_DONE;
    ld.param.u64 %rd20, [p_lse];
    shl.b64 %rd21, %rd1, 2;
    add.u64 %rd20, %rd20, %rd21;
    mov.f32 %f2, 0fFF800000;       // -inf
    st.global.f32 [%rd20], %f2;
    bra FSF_DONE;

FSF_INIT:
    mov.f32 %f1, 0fFF800000;       // m_i = -inf
    mov.f32 %f2, 0f00000000;       // l_i = 0.0
    ld.param.f32 %f3, [p_scale];
    mov.u64 %rd19, 0;              // j_start = 0
    cvt.u64.u32 %rd24, %r1;        // tid u64
    shl.b64 %rd25, %rd24, 2;       // tid * 4

FSF_TILE:
    setp.ge.u64 %p2, %rd19, %rd12;
    @%p2 bra FSF_FINAL;

    sub.u64 %rd20, %rd12, %rd19;
    mov.u64 %rd21, 64;
    min.u64 %rd20, %rd20, %rd21;   // bc = min(64, valid_kv - j_start)

    // Each thread tid < bc computes score s_j = dot(q_row, k_head[j_start + tid]) * scale
    mov.f32 %f4, 0fFF800000;       // s_j = -inf
    setp.ge.u64 %p3, %rd24, %rd20;
    @%p3 bra FSF_STORE_S;
    add.u64 %rd21, %rd19, %rd24;   // kj = j_start + tid
    mul.lo.u64 %rd21, %rd21, %rd5;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd17, %rd21;   // &k_head[kj * D]
    mov.f32 %f4, 0f00000000;
    mov.u64 %rd22, 0;
FSF_DOT:
    setp.ge.u64 %p4, %rd22, %rd5;
    @%p4 bra FSF_DOT_END;
    shl.b64 %rd23, %rd22, 2;
    add.u64 %rd14, %rd15, %rd23;
    ld.global.f32 %f5, [%rd14];
    add.u64 %rd14, %rd21, %rd23;
    ld.global.f32 %f6, [%rd14];
    fma.rn.f32 %f4, %f5, %f6, %f4;
    add.u64 %rd22, %rd22, 1;
    bra FSF_DOT;
FSF_DOT_END:
    mul.f32 %f4, %f4, %f3;         // s_j = dot * scale

FSF_STORE_S:
    mov.u64 %rd21, smem_fsf_s;
    add.u64 %rd21, %rd21, %rd25;
    st.shared.f32 [%rd21], %f4;
    mov.u64 %rd22, smem_fsf_r;
    add.u64 %rd22, %rd22, %rd25;
    st.shared.f32 [%rd22], %f4;
    bar.sync 0;

    // Tree max reduction over 64 threads
    mov.u32 %r2, 32;
FSF_MAX_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra FSF_MAX_DONE;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra FSF_MAX_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd23, %r3;
    shl.b64 %rd23, %rd23, 2;
    mov.u64 %rd14, smem_fsf_r;
    add.u64 %rd14, %rd14, %rd23;
    ld.shared.f32 %f5, [%rd14];
    ld.shared.f32 %f6, [%rd22];
    max.f32 %f6, %f6, %f5;
    st.shared.f32 [%rd22], %f6;
FSF_MAX_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra FSF_MAX_TREE;

FSF_MAX_DONE:
    mov.u64 %rd14, smem_fsf_r;
    ld.shared.f32 %f7, [%rd14];    // tile_max
    max.f32 %f8, %f1, %f7;         // m_new = max(m_i, tile_max)

    // alpha = (j_start == 0) ? 0.0 : exp(clamp(m_i - m_new, -80, 0))
    mov.f32 %f9, 0f00000000;
    setp.eq.u64 %p4, %rd19, 0;
    @%p4 bra FSF_ALPHA_OK;
    sub.f32 %f10, %f1, %f8;
    mov.f32 %f11, 0fC2A00000;      // -80.0
    max.f32 %f10, %f10, %f11;
    mov.f32 %f12, 0f3FB8AA3B;      // log2(e)
    mul.f32 %f10, %f10, %f12;
    ex2.approx.f32 %f9, %f10;      // alpha
FSF_ALPHA_OK:
    bar.sync 0;

    // Each thread computes p_j = (tid < bc) ? exp(clamp(s_j - m_new, -80, 0)) : 0.0
    mov.f32 %f13, 0f00000000;
    setp.ge.u64 %p3, %rd24, %rd20;
    @%p3 bra FSF_STORE_P;
    ld.shared.f32 %f4, [%rd21];    // s_j
    sub.f32 %f10, %f4, %f8;
    mov.f32 %f11, 0fC2A00000;
    max.f32 %f10, %f10, %f11;
    mov.f32 %f12, 0f3FB8AA3B;
    mul.f32 %f10, %f10, %f12;
    ex2.approx.f32 %f13, %f10;     // p_j
FSF_STORE_P:
    mov.u64 %rd21, smem_fsf_p;
    add.u64 %rd21, %rd21, %rd25;
    st.shared.f32 [%rd21], %f13;
    st.shared.f32 [%rd22], %f13;
    bar.sync 0;

    // Tree sum reduction over 64 threads
    mov.u32 %r2, 32;
FSF_SUM_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra FSF_SUM_DONE;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra FSF_SUM_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd23, %r3;
    shl.b64 %rd23, %rd23, 2;
    mov.u64 %rd14, smem_fsf_r;
    add.u64 %rd14, %rd14, %rd23;
    ld.shared.f32 %f5, [%rd14];
    ld.shared.f32 %f6, [%rd22];
    add.f32 %f6, %f6, %f5;
    st.shared.f32 [%rd22], %f6;
FSF_SUM_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra FSF_SUM_TREE;

FSF_SUM_DONE:
    mov.u64 %rd14, smem_fsf_r;
    ld.shared.f32 %f14, [%rd14];   // tile_sum
    fma.rn.f32 %f2, %f2, %f9, %f14; // l_i = l_i * alpha + tile_sum
    mov.f32 %f1, %f8;              // m_i = m_new

    // Accumulate O[qi, d] = O[qi, d] * alpha + sum(c=0..bc) smem_p[c] * V[j_start+c, d]
    mov.u64 %rd22, %rd24;          // d = tid
FSF_OUT_D:
    setp.ge.u64 %p3, %rd22, %rd5;
    @%p3 bra FSF_OUT_END;
    shl.b64 %rd23, %rd22, 2;
    add.u64 %rd14, %rd16, %rd23;   // &out_row[d]
    mov.f32 %f15, 0f00000000;
    setp.eq.u64 %p4, %rd19, 0;
    @%p4 bra FSF_V_INIT;
    ld.global.f32 %f15, [%rd14];
    mul.f32 %f15, %f15, %f9;
FSF_V_INIT:
    mov.u64 %rd21, 0;              // c = 0
FSF_V_LOOP:
    setp.ge.u64 %p5, %rd21, %rd20;
    @%p5 bra FSF_V_STORE;
    shl.b64 %rd13, %rd21, 2;
    mov.u64 %rd11, smem_fsf_p;
    add.u64 %rd11, %rd11, %rd13;
    ld.shared.f32 %f16, [%rd11];   // p_c
    add.u64 %rd11, %rd19, %rd21;   // j_start + c
    mul.lo.u64 %rd11, %rd11, %rd5;
    add.u64 %rd11, %rd11, %rd22;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd18, %rd11;   // &v_head[(j_start+c)*D + d]
    ld.global.f32 %f17, [%rd11];
    fma.rn.f32 %f15, %f16, %f17, %f15;
    add.u64 %rd21, %rd21, 1;
    bra FSF_V_LOOP;
FSF_V_STORE:
    st.global.f32 [%rd14], %f15;
    add.u64 %rd22, %rd22, 64;
    bra FSF_OUT_D;

FSF_OUT_END:
    bar.sync 0;
    add.u64 %rd19, %rd19, 64;
    bra FSF_TILE;

FSF_FINAL:
    mov.f32 %f10, 0f3F800000;
    div.rn.f32 %f11, %f10, %f2;    // inv_l = 1.0 / l_i
    mov.u64 %rd22, %rd24;
FSF_NORM_D:
    setp.ge.u64 %p3, %rd22, %rd5;
    @%p3 bra FSF_LSE;
    shl.b64 %rd23, %rd22, 2;
    add.u64 %rd14, %rd16, %rd23;
    ld.global.f32 %f15, [%rd14];
    mul.f32 %f15, %f15, %f11;
    st.global.f32 [%rd14], %f15;
    add.u64 %rd22, %rd22, 64;
    bra FSF_NORM_D;

FSF_LSE:
    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra FSF_DONE;
    lg2.approx.f32 %f12, %f2;
    mov.f32 %f13, 0f3F317218;      // ln(2)
    fma.rn.f32 %f12, %f12, %f13, %f1; // m_i + ln(l_i)
    ld.param.u64 %rd20, [p_lse];
    shl.b64 %rd21, %rd1, 2;
    add.u64 %rd20, %rd20, %rd21;
    st.global.f32 [%rd20], %f12;
FSF_DONE:
    ret;
}

.visible .entry ochre_flash_sdpa_bwd_dq_f32(
    .param .u64 p_do,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_out,
    .param .u64 p_lse,
    .param .u64 p_d_row,
    .param .u64 p_dq,
    .param .u64 p_total_q_rows,
    .param .u64 p_num_heads,
    .param .u64 p_num_kv_heads,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u64 p_head_dim,
    .param .u32 p_causal,
    .param .u64 p_kv_offset,
    .param .f32 p_scale
)
{
    .shared .f32 smem_fsq_d[64];
    .shared .f32 smem_fsq_ds[64];
    .reg .pred %p<6>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<28>;
    .reg .f32 %f<16>;

    mov.u32 %r4, %ctaid.x;         // row_idx = bh * q_len + qi
    mov.u32 %r1, %tid.x;           // tid in 0..63
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_q_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra FSQ_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    ld.param.u64 %rd5, [p_head_dim];
    ld.param.u64 %rd6, [p_num_heads];
    ld.param.u64 %rd7, [p_num_kv_heads];

    div.u64 %rd8, %rd1, %rd3;      // bh
    rem.u64 %rd9, %rd1, %rd3;      // qi
    div.u64 %rd10, %rd8, %rd6;     // b
    rem.u64 %rd11, %rd8, %rd6;     // h
    div.u64 %rd12, %rd6, %rd7;     // group_size
    div.u64 %rd11, %rd11, %rd12;   // kv_h
    mul.lo.u64 %rd10, %rd10, %rd7;
    add.u64 %rd10, %rd10, %rd11;   // kv_bh

    // Base pointers
    mul.lo.u64 %rd14, %rd1, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd15, [p_q];
    add.u64 %rd15, %rd15, %rd14;   // q_row
    ld.param.u64 %rd16, [p_do];
    add.u64 %rd16, %rd16, %rd14;   // do_row
    ld.param.u64 %rd26, [p_out];
    add.u64 %rd26, %rd26, %rd14;   // out_row
    ld.param.u64 %rd27, [p_dq];
    add.u64 %rd27, %rd27, %rd14;   // dq_row

    cvt.u64.u32 %rd24, %r1;
    shl.b64 %rd25, %rd24, 2;

    // Step 1: Compute D_i = sum_d do_row[d] * out_row[d] and zero dq_row
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u64 %rd19, %rd24;
FSQ_DI_LOOP:
    setp.ge.u64 %p2, %rd19, %rd5;
    @%p2 bra FSQ_DI_RED;
    shl.b64 %rd20, %rd19, 2;
    add.u64 %rd21, %rd16, %rd20;
    ld.global.f32 %f3, [%rd21];
    add.u64 %rd21, %rd26, %rd20;
    ld.global.f32 %f4, [%rd21];
    fma.rn.f32 %f1, %f3, %f4, %f1;
    add.u64 %rd21, %rd27, %rd20;
    st.global.f32 [%rd21], %f2;    // zero dq_row[d]
    add.u64 %rd19, %rd19, 64;
    bra FSQ_DI_LOOP;

FSQ_DI_RED:
    mov.u64 %rd22, smem_fsq_d;
    add.u64 %rd22, %rd22, %rd25;
    st.shared.f32 [%rd22], %f1;
    bar.sync 0;

    mov.u32 %r2, 32;
FSQ_DI_TREE:
    setp.eq.u32 %p3, %r2, 0;
    @%p3 bra FSQ_DI_DONE;
    setp.ge.u32 %p2, %r1, %r2;
    @%p2 bra FSQ_DI_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd20, %r3;
    shl.b64 %rd20, %rd20, 2;
    mov.u64 %rd21, smem_fsq_d;
    add.u64 %rd21, %rd21, %rd20;
    ld.shared.f32 %f3, [%rd21];
    ld.shared.f32 %f4, [%rd22];
    add.f32 %f4, %f4, %f3;
    st.shared.f32 [%rd22], %f4;
FSQ_DI_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra FSQ_DI_TREE;

FSQ_DI_DONE:
    mov.u64 %rd21, smem_fsq_d;
    ld.shared.f32 %f1, [%rd21];    // D_i
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra FSQ_CHECK_LSE;
    ld.param.u64 %rd20, [p_d_row];
    shl.b64 %rd21, %rd1, 2;
    add.u64 %rd20, %rd20, %rd21;
    st.global.f32 [%rd20], %f1;

FSQ_CHECK_LSE:
    ld.param.u64 %rd20, [p_lse];
    shl.b64 %rd21, %rd1, 2;
    add.u64 %rd20, %rd20, %rd21;
    ld.global.f32 %f2, [%rd20];    // lse_i
    mov.f32 %f3, 0fFC000000;       // -1.06e36 guard for -inf
    setp.le.f32 %p2, %f2, %f3;
    @%p2 bra FSQ_DONE;

    // valid_kv = causal ? min(kv_offset + qi + 1, kv_len) : kv_len
    mov.u64 %rd12, %rd4;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra FSQ_VKV_OK;
    ld.param.u64 %rd13, [p_kv_offset];
    add.u64 %rd13, %rd13, %rd9;
    add.u64 %rd13, %rd13, 1;
    min.u64 %rd12, %rd12, %rd13;
FSQ_VKV_OK:
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra FSQ_DONE;

    mul.lo.u64 %rd14, %rd10, %rd4;
    mul.lo.u64 %rd14, %rd14, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd17, [p_k];
    add.u64 %rd17, %rd17, %rd14;   // k_head
    ld.param.u64 %rd18, [p_v];
    add.u64 %rd18, %rd18, %rd14;   // v_head

    ld.param.f32 %f3, [p_scale];
    mov.u64 %rd19, 0;              // j_start

FSQ_TILE:
    setp.ge.u64 %p2, %rd19, %rd12;
    @%p2 bra FSQ_DONE;

    sub.u64 %rd20, %rd12, %rd19;
    mov.u64 %rd21, 64;
    min.u64 %rd20, %rd20, %rd21;   // bc

    mov.f32 %f10, 0f00000000;      // ds_j = 0.0
    setp.ge.u64 %p3, %rd24, %rd20;
    @%p3 bra FSQ_STORE_DS;

    add.u64 %rd21, %rd19, %rd24;   // kj
    mul.lo.u64 %rd21, %rd21, %rd5;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd17, %rd21;   // k_kj
    add.u64 %rd23, %rd18, %rd21;   // v_kj
    mov.f32 %f4, 0f00000000;       // s_j
    mov.f32 %f5, 0f00000000;       // dp_j
    mov.u64 %rd13, 0;
FSQ_DOT:
    setp.ge.u64 %p4, %rd13, %rd5;
    @%p4 bra FSQ_DOT_END;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd11, %rd15, %rd14;
    ld.global.f32 %f6, [%rd11];    // q
    add.u64 %rd11, %rd22, %rd14;
    ld.global.f32 %f7, [%rd11];    // k
    fma.rn.f32 %f4, %f6, %f7, %f4;
    add.u64 %rd11, %rd16, %rd14;
    ld.global.f32 %f8, [%rd11];    // do
    add.u64 %rd11, %rd23, %rd14;
    ld.global.f32 %f9, [%rd11];    // v
    fma.rn.f32 %f5, %f8, %f9, %f5;
    add.u64 %rd13, %rd13, 1;
    bra FSQ_DOT;
FSQ_DOT_END:
    mul.f32 %f4, %f4, %f3;         // s_j * scale
    sub.f32 %f11, %f4, %f2;        // s_j - lse_i
    mov.f32 %f12, 0fC2A00000;      // -80.0
    mov.f32 %f13, 0f42A00000;      // +80.0
    max.f32 %f11, %f11, %f12;
    min.f32 %f11, %f11, %f13;
    mov.f32 %f14, 0f3FB8AA3B;      // log2(e)
    mul.f32 %f11, %f11, %f14;
    ex2.approx.f32 %f11, %f11;     // p_j
    sub.f32 %f15, %f5, %f1;        // dp_j - D_i
    mul.f32 %f10, %f11, %f15;
    mul.f32 %f10, %f10, %f3;       // ds_j = p_j * (dp_j - D_i) * scale

FSQ_STORE_DS:
    mov.u64 %rd21, smem_fsq_ds;
    add.u64 %rd21, %rd21, %rd25;
    st.shared.f32 [%rd21], %f10;
    bar.sync 0;

    // Accumulate dQ[qi, d] += sum(c=0..bc) smem_ds[c] * K[j_start + c, d]
    mov.u64 %rd22, %rd24;
FSQ_ACC_D:
    setp.ge.u64 %p3, %rd22, %rd5;
    @%p3 bra FSQ_ACC_END;
    shl.b64 %rd23, %rd22, 2;
    add.u64 %rd14, %rd27, %rd23;   // &dq_row[d]
    ld.global.f32 %f15, [%rd14];
    mov.u64 %rd21, 0;
FSQ_K_LOOP:
    setp.ge.u64 %p5, %rd21, %rd20;
    @%p5 bra FSQ_K_STORE;
    shl.b64 %rd13, %rd21, 2;
    mov.u64 %rd11, smem_fsq_ds;
    add.u64 %rd11, %rd11, %rd13;
    ld.shared.f32 %f11, [%rd11];
    add.u64 %rd11, %rd19, %rd21;
    mul.lo.u64 %rd11, %rd11, %rd5;
    add.u64 %rd11, %rd11, %rd22;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd17, %rd11;
    ld.global.f32 %f12, [%rd11];
    fma.rn.f32 %f15, %f11, %f12, %f15;
    add.u64 %rd21, %rd21, 1;
    bra FSQ_K_LOOP;
FSQ_K_STORE:
    st.global.f32 [%rd14], %f15;
    add.u64 %rd22, %rd22, 64;
    bra FSQ_ACC_D;

FSQ_ACC_END:
    bar.sync 0;
    add.u64 %rd19, %rd19, 64;
    bra FSQ_TILE;
FSQ_DONE:
    ret;
}

.visible .entry ochre_flash_sdpa_bwd_dkv_f32(
    .param .u64 p_do,
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_lse,
    .param .u64 p_d_row,
    .param .u64 p_dk,
    .param .u64 p_dv,
    .param .u64 p_total_kv_rows,
    .param .u64 p_num_heads,
    .param .u64 p_num_kv_heads,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u64 p_head_dim,
    .param .u32 p_causal,
    .param .u64 p_kv_offset,
    .param .f32 p_scale
)
{
    .shared .f32 smem_fsk_p[64];
    .shared .f32 smem_fsk_ds[64];
    .reg .pred %p<6>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<18>;

    mov.u32 %r4, %ctaid.x;         // kv_row_idx = kv_bh * kv_len + kj
    mov.u32 %r1, %tid.x;           // tid in 0..63
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_kv_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra FSK_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    ld.param.u64 %rd5, [p_head_dim];
    ld.param.u64 %rd6, [p_num_heads];
    ld.param.u64 %rd7, [p_num_kv_heads];

    div.u64 %rd8, %rd1, %rd4;      // kv_bh
    rem.u64 %rd9, %rd1, %rd4;      // kj
    div.u64 %rd10, %rd8, %rd7;     // b
    rem.u64 %rd11, %rd8, %rd7;     // kv_h
    div.u64 %rd12, %rd6, %rd7;     // group_size

    // Base pointers for k_row, v_row, dk_row, dv_row
    mul.lo.u64 %rd14, %rd1, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd15, [p_k];
    add.u64 %rd15, %rd15, %rd14;   // k_row
    ld.param.u64 %rd16, [p_v];
    add.u64 %rd16, %rd16, %rd14;   // v_row
    ld.param.u64 %rd17, [p_dk];
    add.u64 %rd17, %rd17, %rd14;   // dk_row
    ld.param.u64 %rd18, [p_dv];
    add.u64 %rd18, %rd18, %rd14;   // dv_row

    cvt.u64.u32 %rd24, %r1;
    shl.b64 %rd25, %rd24, 2;

    // Zero dk_row and dv_row
    mov.f32 %f1, 0f00000000;
    mov.u64 %rd19, %rd24;
FSK_ZERO:
    setp.ge.u64 %p2, %rd19, %rd5;
    @%p2 bra FSK_ZERO_DONE;
    shl.b64 %rd20, %rd19, 2;
    add.u64 %rd21, %rd17, %rd20;
    st.global.f32 [%rd21], %f1;
    add.u64 %rd21, %rd18, %rd20;
    st.global.f32 [%rd21], %f1;
    add.u64 %rd19, %rd19, 64;
    bra FSK_ZERO;
FSK_ZERO_DONE:

    // qi_start = causal ? saturating_sub(kj, kv_offset) : 0
    mov.u64 %rd13, 0;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra FSK_QI_OK;
    ld.param.u64 %rd20, [p_kv_offset];
    setp.le.u64 %p2, %rd9, %rd20;
    @%p2 bra FSK_QI_OK;
    sub.u64 %rd13, %rd9, %rd20;
FSK_QI_OK:
    setp.ge.u64 %p2, %rd13, %rd3;
    @%p2 bra FSK_DONE;

    ld.param.f32 %f3, [p_scale];
    // First query head for this kv_h: bh_base = b * num_heads + kv_h * group_size
    mul.lo.u64 %rd26, %rd10, %rd6;
    mul.lo.u64 %rd20, %rd11, %rd12;
    add.u64 %rd26, %rd26, %rd20;   // bh_base

    mov.u64 %rd27, 0;              // g = 0..group_size
FSK_G_LOOP:
    setp.ge.u64 %p2, %rd27, %rd12;
    @%p2 bra FSK_DONE;

    add.u64 %rd28, %rd26, %rd27;   // bh = bh_base + g
    mul.lo.u64 %rd29, %rd28, %rd3; // bh * q_len

    mov.u64 %rd19, %rd13;          // i_start = qi_start
FSK_I_TILE:
    setp.ge.u64 %p2, %rd19, %rd3;
    @%p2 bra FSK_G_NEXT;

    sub.u64 %rd20, %rd3, %rd19;
    mov.u64 %rd21, 64;
    min.u64 %rd20, %rd20, %rd21;   // br

    mov.f32 %f10, 0f00000000;      // p_i
    mov.f32 %f11, 0f00000000;      // ds_i
    setp.ge.u64 %p3, %rd24, %rd20;
    @%p3 bra FSK_STORE_PDS;

    add.u64 %rd21, %rd19, %rd24;   // qi = i_start + tid
    add.u64 %rd21, %rd29, %rd21;   // row_idx = bh * q_len + qi
    shl.b64 %rd22, %rd21, 2;
    ld.param.u64 %rd23, [p_lse];
    add.u64 %rd23, %rd23, %rd22;
    ld.global.f32 %f2, [%rd23];    // lse_i
    mov.f32 %f4, 0fFC000000;
    setp.le.f32 %p4, %f2, %f4;
    @%p4 bra FSK_STORE_PDS;

    ld.param.u64 %rd23, [p_d_row];
    add.u64 %rd23, %rd23, %rd22;
    ld.global.f32 %f1, [%rd23];    // D_i

    mul.lo.u64 %rd21, %rd21, %rd5;
    shl.b64 %rd21, %rd21, 2;
    ld.param.u64 %rd22, [p_q];
    add.u64 %rd22, %rd22, %rd21;   // q_qi
    ld.param.u64 %rd23, [p_do];
    add.u64 %rd23, %rd23, %rd21;   // do_qi

    mov.f32 %f4, 0f00000000;       // s_i
    mov.f32 %f5, 0f00000000;       // dp_i
    mov.u64 %rd14, 0;
FSK_DOT:
    setp.ge.u64 %p5, %rd14, %rd5;
    @%p5 bra FSK_DOT_END;
    shl.b64 %rd8, %rd14, 2;
    add.u64 %rd10, %rd22, %rd8;
    ld.global.f32 %f6, [%rd10];
    add.u64 %rd10, %rd15, %rd8;
    ld.global.f32 %f7, [%rd10];
    fma.rn.f32 %f4, %f6, %f7, %f4;
    add.u64 %rd10, %rd23, %rd8;
    ld.global.f32 %f8, [%rd10];
    add.u64 %rd10, %rd16, %rd8;
    ld.global.f32 %f9, [%rd10];
    fma.rn.f32 %f5, %f8, %f9, %f5;
    add.u64 %rd14, %rd14, 1;
    bra FSK_DOT;
FSK_DOT_END:
    mul.f32 %f4, %f4, %f3;
    sub.f32 %f12, %f4, %f2;
    mov.f32 %f13, 0fC2A00000;
    mov.f32 %f14, 0f42A00000;
    max.f32 %f12, %f12, %f13;
    min.f32 %f12, %f12, %f14;
    mov.f32 %f15, 0f3FB8AA3B;
    mul.f32 %f12, %f12, %f15;
    ex2.approx.f32 %f10, %f12;     // p_i
    sub.f32 %f16, %f5, %f1;
    mul.f32 %f11, %f10, %f16;
    mul.f32 %f11, %f11, %f3;       // ds_i

FSK_STORE_PDS:
    mov.u64 %rd21, smem_fsk_p;
    add.u64 %rd21, %rd21, %rd25;
    st.shared.f32 [%rd21], %f10;
    mov.u64 %rd21, smem_fsk_ds;
    add.u64 %rd21, %rd21, %rd25;
    st.shared.f32 [%rd21], %f11;
    bar.sync 0;

    // Accumulate dV[kj, d] and dK[kj, d]
    mov.u64 %rd22, %rd24;
FSK_ACC_D:
    setp.ge.u64 %p3, %rd22, %rd5;
    @%p3 bra FSK_ACC_END;
    shl.b64 %rd23, %rd22, 2;
    add.u64 %rd14, %rd17, %rd23;   // &dk_row[d]
    add.u64 %rd8, %rd18, %rd23;    // &dv_row[d]
    ld.global.f32 %f16, [%rd14];   // dk_acc
    ld.global.f32 %f17, [%rd8];    // dv_acc

    mov.u64 %rd21, 0;              // r = 0..br
FSK_R_LOOP:
    setp.ge.u64 %p5, %rd21, %rd20;
    @%p5 bra FSK_R_STORE;
    shl.b64 %rd10, %rd21, 2;
    mov.u64 %rd11, smem_fsk_p;
    add.u64 %rd11, %rd11, %rd10;
    ld.shared.f32 %f10, [%rd11];   // p_r
    mov.u64 %rd11, smem_fsk_ds;
    add.u64 %rd11, %rd11, %rd10;
    ld.shared.f32 %f11, [%rd11];   // ds_r

    add.u64 %rd11, %rd19, %rd21;   // qi = i_start + r
    add.u64 %rd11, %rd29, %rd11;   // bh * q_len + qi
    mul.lo.u64 %rd11, %rd11, %rd5;
    add.u64 %rd11, %rd11, %rd22;
    shl.b64 %rd11, %rd11, 2;
    ld.param.u64 %rd10, [p_q];
    add.u64 %rd10, %rd10, %rd11;
    ld.global.f32 %f12, [%rd10];   // Q[bh, qi, d]
    fma.rn.f32 %f16, %f11, %f12, %f16;
    ld.param.u64 %rd10, [p_do];
    add.u64 %rd10, %rd10, %rd11;
    ld.global.f32 %f13, [%rd10];   // dO[bh, qi, d]
    fma.rn.f32 %f17, %f10, %f13, %f17;

    add.u64 %rd21, %rd21, 1;
    bra FSK_R_LOOP;
FSK_R_STORE:
    st.global.f32 [%rd14], %f16;
    st.global.f32 [%rd8], %f17;
    add.u64 %rd22, %rd22, 64;
    bra FSK_ACC_D;

FSK_ACC_END:
    bar.sync 0;
    add.u64 %rd19, %rd19, 64;
    bra FSK_I_TILE;

FSK_G_NEXT:
    add.u64 %rd27, %rd27, 1;
    bra FSK_G_LOOP;
FSK_DONE:
    ret;
}

.visible .entry ochre_embedding_scatter_add_f32(
    .param .u64 p_dy,
    .param .u64 p_ids,
    .param .u64 p_dweight,
    .param .u64 p_num_tokens,
    .param .u64 p_d_model
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_num_tokens];
    ld.param.u64 %rd3, [p_d_model];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra ESA_DONE;

    div.u64 %rd5, %rd1, %rd3;      // tok
    rem.u64 %rd6, %rd1, %rd3;      // col

    ld.param.u64 %rd7, [p_ids];
    shl.b64 %rd8, %rd5, 3;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.u64 %rd9, [%rd7];    // vocab_id

    ld.param.u64 %rd10, [p_dy];
    shl.b64 %rd8, %rd1, 2;
    add.u64 %rd10, %rd10, %rd8;
    ld.global.f32 %f1, [%rd10];

    mul.lo.u64 %rd11, %rd9, %rd3;
    add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 2;
    ld.param.u64 %rd10, [p_dweight];
    add.u64 %rd10, %rd10, %rd11;
    atom.global.add.f32 %f2, [%rd10], %f1;
ESA_DONE:
    ret;
}

.visible .entry ochre_embedding_bag_fwd_f32(
    .param .u64 p_indices,
    .param .u64 p_weight,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u64 p_batch,
    .param .u64 p_bag_len,
    .param .u64 p_dim,
    .param .u64 p_num_emb,
    .param .s64 p_pad_idx,
    .param .u32 p_mode
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .s64 %sd<4>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_dim];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra EBF_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // col
    ld.param.u64 %rd7, [p_bag_len];
    ld.param.u64 %rd8, [p_indices];
    mul.lo.u64 %rd9, %rd5, %rd7;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;      // &indices[b * bag_len]

    ld.param.u64 %rd10, [p_weight];
    ld.param.u64 %rd11, [p_num_emb];
    ld.param.s64 %sd1, [p_pad_idx];
    mov.f32 %f1, 0f00000000;       // acc = 0.0
    mov.u32 %r4, 0;                // count = 0
    mov.u64 %rd12, 0;              // k = 0

EBF_LOOP:
    setp.ge.u64 %p2, %rd12, %rd7;
    @%p2 bra EBF_END_LOOP;
    shl.b64 %rd13, %rd12, 2;
    add.u64 %rd13, %rd8, %rd13;
    ld.global.f32 %f2, [%rd13];
    mov.f32 %f3, 0f00000000;
    setp.lt.f32 %p3, %f2, %f3;
    @%p3 bra EBF_NEXT;
    cvt.rni.s64.f32 %sd2, %f2;
    setp.lt.s64 %p3, %sd2, 0;
    @%p3 bra EBF_NEXT;
    setp.eq.s64 %p3, %sd2, %sd1;
    @%p3 bra EBF_NEXT;
    mov.b64 %rd14, %sd2;
    setp.ge.u64 %p3, %rd14, %rd11;
    @%p3 bra EBF_NEXT;

    mul.lo.u64 %rd15, %rd14, %rd3;
    add.u64 %rd15, %rd15, %rd6;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd10, %rd15;
    ld.global.f32 %f4, [%rd15];
    add.f32 %f1, %f1, %f4;
    add.u32 %r4, %r4, 1;

EBF_NEXT:
    add.u64 %rd12, %rd12, 1;
    bra EBF_LOOP;

EBF_END_LOOP:
    ld.param.u32 %r5, [p_mode];
    setp.eq.u32 %p4, %r5, 1;
    setp.gt.u32 %p5, %r4, 0;
    and.pred %p4, %p4, %p5;
    @!%p4 bra EBF_BIAS;
    cvt.rn.f32.u32 %f5, %r4;
    div.rn.f32 %f1, %f1, %f5;

EBF_BIAS:
    ld.param.u64 %rd13, [p_bias];
    setp.eq.u64 %p4, %rd13, 0;
    @%p4 bra EBF_STORE;
    shl.b64 %rd14, %rd6, 2;
    add.u64 %rd13, %rd13, %rd14;
    ld.global.f32 %f4, [%rd13];
    add.f32 %f1, %f1, %f4;

EBF_STORE:
    ld.param.u64 %rd15, [p_out];
    shl.b64 %rd14, %rd1, 2;
    add.u64 %rd15, %rd15, %rd14;
    st.global.f32 [%rd15], %f1;
EBF_DONE:
    ret;
}

.visible .entry ochre_embedding_bag_bwd_f32(
    .param .u64 p_indices,
    .param .u64 p_dy,
    .param .u64 p_dweight,
    .param .u64 p_dbias,
    .param .u64 p_batch,
    .param .u64 p_bag_len,
    .param .u64 p_dim,
    .param .u64 p_num_emb,
    .param .s64 p_pad_idx,
    .param .u32 p_mode
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .s64 %sd<4>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_dim];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra EBB_DONE;

    div.u64 %rd5, %rd1, %rd3;      // b
    rem.u64 %rd6, %rd1, %rd3;      // col

    ld.param.u64 %rd10, [p_dy];
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd10, %rd10, %rd9;
    ld.global.f32 %f1, [%rd10];    // dy[b, col]

    // Accumulate dbias if present
    ld.param.u64 %rd11, [p_dbias];
    setp.eq.u64 %p2, %rd11, 0;
    @%p2 bra EBB_SKIP_BIAS;
    shl.b64 %rd12, %rd6, 2;
    add.u64 %rd11, %rd11, %rd12;
    atom.global.add.f32 %f2, [%rd11], %f1;

EBB_SKIP_BIAS:
    ld.param.u64 %rd7, [p_bag_len];
    ld.param.u64 %rd8, [p_indices];
    mul.lo.u64 %rd9, %rd5, %rd7;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;      // &indices[b * bag_len]
    ld.param.u64 %rd11, [p_num_emb];
    ld.param.s64 %sd1, [p_pad_idx];
    ld.param.u32 %r5, [p_mode];

    setp.eq.u32 %p4, %r5, 1;
    @!%p4 bra EBB_SCATTER_INIT;

    // Count valid items for Mean mode
    mov.u32 %r4, 0;
    mov.u64 %rd12, 0;
EBB_CNT_LOOP:
    setp.ge.u64 %p2, %rd12, %rd7;
    @%p2 bra EBB_CNT_DONE;
    shl.b64 %rd13, %rd12, 2;
    add.u64 %rd13, %rd8, %rd13;
    ld.global.f32 %f2, [%rd13];
    mov.f32 %f3, 0f00000000;
    setp.lt.f32 %p3, %f2, %f3;
    @%p3 bra EBB_CNT_NEXT;
    cvt.rni.s64.f32 %sd2, %f2;
    setp.lt.s64 %p3, %sd2, 0;
    @%p3 bra EBB_CNT_NEXT;
    setp.eq.s64 %p3, %sd2, %sd1;
    @%p3 bra EBB_CNT_NEXT;
    mov.b64 %rd14, %sd2;
    setp.ge.u64 %p3, %rd14, %rd11;
    @%p3 bra EBB_CNT_NEXT;
    add.u32 %r4, %r4, 1;
EBB_CNT_NEXT:
    add.u64 %rd12, %rd12, 1;
    bra EBB_CNT_LOOP;

EBB_CNT_DONE:
    setp.eq.u32 %p5, %r4, 0;
    @%p5 bra EBB_DONE;
    cvt.rn.f32.u32 %f4, %r4;
    div.rn.f32 %f1, %f1, %f4;

EBB_SCATTER_INIT:
    ld.param.u64 %rd10, [p_dweight];
    mov.u64 %rd12, 0;
EBB_SCATTER_LOOP:
    setp.ge.u64 %p2, %rd12, %rd7;
    @%p2 bra EBB_DONE;
    shl.b64 %rd13, %rd12, 2;
    add.u64 %rd13, %rd8, %rd13;
    ld.global.f32 %f2, [%rd13];
    mov.f32 %f3, 0f00000000;
    setp.lt.f32 %p3, %f2, %f3;
    @%p3 bra EBB_SCATTER_NEXT;
    cvt.rni.s64.f32 %sd2, %f2;
    setp.lt.s64 %p3, %sd2, 0;
    @%p3 bra EBB_SCATTER_NEXT;
    setp.eq.s64 %p3, %sd2, %sd1;
    @%p3 bra EBB_SCATTER_NEXT;
    mov.b64 %rd14, %sd2;
    setp.ge.u64 %p3, %rd14, %rd11;
    @%p3 bra EBB_SCATTER_NEXT;

    mul.lo.u64 %rd15, %rd14, %rd3;
    add.u64 %rd15, %rd15, %rd6;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd10, %rd15;
    atom.global.add.f32 %f5, [%rd15], %f1;

EBB_SCATTER_NEXT:
    add.u64 %rd12, %rd12, 1;
    bra EBB_SCATTER_LOOP;
EBB_DONE:
    ret;
}

.visible .entry ochre_routed_linear_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_b,
    .param .u64 p_routes,
    .param .u64 p_out,
    .param .u64 p_bs,
    .param .u64 p_in_f,
    .param .u64 p_out_f,
    .param .u64 p_num_routes
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<19>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_bs];
    ld.param.u64 %rd3, [p_out_f];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra RLF_DONE;

    div.u64 %rd5, %rd1, %rd3;      // row
    rem.u64 %rd6, %rd1, %rd3;      // oc
    ld.param.u64 %rd7, [p_in_f];
    ld.param.u64 %rd8, [p_num_routes];
    ld.param.u64 %rd9, [p_routes];
    mov.u64 %rd10, 0;
    setp.eq.u64 %p2, %rd9, 0;
    @%p2 bra RLF_HAVE_ROUTE;
    shl.b64 %rd11, %rd5, 3;
    add.u64 %rd11, %rd9, %rd11;
    ld.global.u64 %rd10, [%rd11];
    sub.u64 %rd12, %rd8, 1;
    setp.ge.u64 %p2, %rd10, %rd8;
    @%p2 mov.u64 %rd10, %rd12;

RLF_HAVE_ROUTE:
    // w_row_idx = r * out_f + oc
    mul.lo.u64 %rd11, %rd10, %rd3;
    add.u64 %rd11, %rd11, %rd6;

    // acc = bias[w_row_idx] if bias != 0 else 0.0
    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd12, [p_b];
    setp.eq.u64 %p2, %rd12, 0;
    @%p2 bra RLF_NO_BIAS;
    shl.b64 %rd13, %rd11, 2;
    add.u64 %rd12, %rd12, %rd13;
    ld.global.f32 %f1, [%rd12];

RLF_NO_BIAS:
    // x_ptr = p_x + row * in_f * 4
    ld.param.u64 %rd12, [p_x];
    mul.lo.u64 %rd13, %rd5, %rd7;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;

    // w_ptr = p_w + (w_row_idx * in_f) * 4
    ld.param.u64 %rd14, [p_w];
    mul.lo.u64 %rd15, %rd11, %rd7;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd14, %rd15;

    mov.u64 %rd16, 0;
RLF_LOOP:
    setp.ge.u64 %p3, %rd16, %rd7;
    @%p3 bra RLF_STORE;
    shl.b64 %rd17, %rd16, 2;
    add.u64 %rd18, %rd12, %rd17;
    ld.global.f32 %f2, [%rd18];
    add.u64 %rd18, %rd14, %rd17;
    ld.global.f32 %f3, [%rd18];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u64 %rd16, %rd16, 1;
    bra RLF_LOOP;

RLF_STORE:
    ld.param.u64 %rd15, [p_out];
    shl.b64 %rd17, %rd1, 2;
    add.u64 %rd15, %rd15, %rd17;
    st.global.f32 [%rd15], %f1;
RLF_DONE:
    ret;
}

.visible .entry ochre_routed_linear_bwd_dx_f32(
    .param .u64 p_dy,
    .param .u64 p_w,
    .param .u64 p_routes,
    .param .u64 p_dx,
    .param .u64 p_bs,
    .param .u64 p_in_f,
    .param .u64 p_out_f,
    .param .u64 p_num_routes
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<19>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_bs];
    ld.param.u64 %rd3, [p_in_f];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra RLDX_DONE;

    div.u64 %rd5, %rd1, %rd3;      // row
    rem.u64 %rd6, %rd1, %rd3;      // k
    ld.param.u64 %rd7, [p_out_f];
    ld.param.u64 %rd8, [p_num_routes];
    ld.param.u64 %rd9, [p_routes];
    mov.u64 %rd10, 0;
    setp.eq.u64 %p2, %rd9, 0;
    @%p2 bra RLDX_HAVE_ROUTE;
    shl.b64 %rd11, %rd5, 3;
    add.u64 %rd11, %rd9, %rd11;
    ld.global.u64 %rd10, [%rd11];
    sub.u64 %rd12, %rd8, 1;
    setp.ge.u64 %p2, %rd10, %rd8;
    @%p2 mov.u64 %rd10, %rd12;

RLDX_HAVE_ROUTE:
    // dy_ptr = p_dy + row * out_f * 4
    ld.param.u64 %rd12, [p_dy];
    mul.lo.u64 %rd13, %rd5, %rd7;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;

    // w_base = p_w + (r * out_f * in_f + k) * 4, step per oc = in_f * 4
    ld.param.u64 %rd14, [p_w];
    mul.lo.u64 %rd15, %rd10, %rd7;
    mul.lo.u64 %rd15, %rd15, %rd3;
    add.u64 %rd15, %rd15, %rd6;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd18, %rd3, 2;        // in_f * 4 byte stride

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd16, 0;
RLDX_LOOP:
    setp.ge.u64 %p3, %rd16, %rd7;
    @%p3 bra RLDX_STORE;
    shl.b64 %rd17, %rd16, 2;
    add.u64 %rd17, %rd12, %rd17;
    ld.global.f32 %f2, [%rd17];
    ld.global.f32 %f3, [%rd14];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u64 %rd14, %rd14, %rd18;
    add.u64 %rd16, %rd16, 1;
    bra RLDX_LOOP;

RLDX_STORE:
    ld.param.u64 %rd15, [p_dx];
    shl.b64 %rd17, %rd1, 2;
    add.u64 %rd15, %rd15, %rd17;
    st.global.f32 [%rd15], %f1;
RLDX_DONE:
    ret;
}

.visible .entry ochre_routed_linear_bwd_dw_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_routes,
    .param .u64 p_dw,
    .param .u64 p_bs,
    .param .u64 p_in_f,
    .param .u64 p_out_f,
    .param .u64 p_num_routes
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_num_routes];
    ld.param.u64 %rd3, [p_out_f];
    ld.param.u64 %rd4, [p_in_f];
    mul.lo.u64 %rd5, %rd3, %rd4;   // route_stride = out_f * in_f
    mul.lo.u64 %rd6, %rd2, %rd5;   // total = num_routes * out_f * in_f
    setp.ge.u64 %p1, %rd1, %rd6;
    @%p1 bra RLDW_DONE;

    div.u64 %rd7, %rd1, %rd5;      // target route r
    rem.u64 %rd8, %rd1, %rd5;
    div.u64 %rd9, %rd8, %rd4;      // oc
    rem.u64 %rd10, %rd8, %rd4;     // k

    ld.param.u64 %rd11, [p_bs];
    ld.param.u64 %rd12, [p_routes];
    ld.param.u64 %rd13, [p_dy];
    ld.param.u64 %rd14, [p_x];
    sub.u64 %rd15, %rd2, 1;        // num_routes - 1
    mov.f32 %f1, 0f00000000;
    mov.u64 %rd16, 0;              // row = 0

RLDW_LOOP:
    setp.ge.u64 %p2, %rd16, %rd11;
    @%p2 bra RLDW_STORE;
    mov.u64 %rd17, 0;
    setp.eq.u64 %p3, %rd12, 0;
    @%p3 bra RLDW_CHECK_R;
    shl.b64 %rd18, %rd16, 3;
    add.u64 %rd18, %rd12, %rd18;
    ld.global.u64 %rd17, [%rd18];
    setp.ge.u64 %p3, %rd17, %rd2;
    @%p3 mov.u64 %rd17, %rd15;

RLDW_CHECK_R:
    setp.ne.u64 %p3, %rd17, %rd7;
    @%p3 bra RLDW_NEXT;

    mul.lo.u64 %rd18, %rd16, %rd3;
    add.u64 %rd18, %rd18, %rd9;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd13, %rd18;
    ld.global.f32 %f2, [%rd18];

    mul.lo.u64 %rd19, %rd16, %rd4;
    add.u64 %rd19, %rd19, %rd10;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd14, %rd19;
    ld.global.f32 %f3, [%rd19];

    fma.rn.f32 %f1, %f2, %f3, %f1;

RLDW_NEXT:
    add.u64 %rd16, %rd16, 1;
    bra RLDW_LOOP;

RLDW_STORE:
    ld.param.u64 %rd18, [p_dw];
    shl.b64 %rd19, %rd1, 2;
    add.u64 %rd18, %rd18, %rd19;
    st.global.f32 [%rd18], %f1;
RLDW_DONE:
    ret;
}

.visible .entry ochre_routed_linear_bwd_db_f32(
    .param .u64 p_dy,
    .param .u64 p_routes,
    .param .u64 p_db,
    .param .u64 p_bs,
    .param .u64 p_out_f,
    .param .u64 p_num_routes
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_num_routes];
    ld.param.u64 %rd3, [p_out_f];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra RLDB_DONE;

    div.u64 %rd5, %rd1, %rd3;      // target route r
    rem.u64 %rd6, %rd1, %rd3;      // oc
    ld.param.u64 %rd7, [p_bs];
    ld.param.u64 %rd8, [p_routes];
    ld.param.u64 %rd9, [p_dy];
    sub.u64 %rd10, %rd2, 1;
    mov.f32 %f1, 0f00000000;
    mov.u64 %rd11, 0;

RLDB_LOOP:
    setp.ge.u64 %p2, %rd11, %rd7;
    @%p2 bra RLDB_STORE;
    mov.u64 %rd12, 0;
    setp.eq.u64 %p3, %rd8, 0;
    @%p3 bra RLDB_CHECK_R;
    shl.b64 %rd13, %rd11, 3;
    add.u64 %rd13, %rd8, %rd13;
    ld.global.u64 %rd12, [%rd13];
    setp.ge.u64 %p3, %rd12, %rd2;
    @%p3 mov.u64 %rd12, %rd10;

RLDB_CHECK_R:
    setp.ne.u64 %p3, %rd12, %rd5;
    @%p3 bra RLDB_NEXT;

    mul.lo.u64 %rd14, %rd11, %rd3;
    add.u64 %rd14, %rd14, %rd6;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd9, %rd14;
    ld.global.f32 %f2, [%rd14];
    add.f32 %f1, %f1, %f2;

RLDB_NEXT:
    add.u64 %rd11, %rd11, 1;
    bra RLDB_LOOP;

RLDB_STORE:
    ld.param.u64 %rd14, [p_db];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    st.global.f32 [%rd14], %f1;
RLDB_DONE:
    ret;
}

.visible .entry ochre_bce_with_logits_grad_f32(
    .param .u64 p_logits,
    .param .u64 p_target,
    .param .u64 p_dlogits,
    .param .u64 p_losses,
    .param .u64 p_n,
    .param .f32 p_inv_n
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<13>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra BCE_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_logits];
    ld.param.u64 %rd5, [p_target];
    ld.param.u64 %rd6, [p_dlogits];
    ld.param.u64 %rd7, [p_losses];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;
    add.u64 %rd7, %rd7, %rd3;

    ld.global.f32 %f1, [%rd4];     // z
    ld.global.f32 %f2, [%rd5];     // y
    ld.param.f32 %f3, [p_inv_n];

    abs.f32 %f4, %f1;              // |z|
    neg.f32 %f5, %f4;              // -|z|
    mul.f32 %f5, %f5, 0f3FB8AA3B;  // -|z| * log2(e)
    ex2.approx.f32 %f6, %f5;       // e = exp(-|z|)
    add.f32 %f7, %f6, 0f3F800000;  // 1 + e

    // Stable loss = max(z, 0) - z*y + ln(1 + exp(-|z|))
    lg2.approx.f32 %f8, %f7;
    mul.f32 %f8, %f8, 0f3F317218;  // ln(1 + e)
    max.f32 %f9, %f1, 0f00000000;  // max(z, 0)
    mul.f32 %f10, %f1, %f2;        // z * y
    sub.f32 %f9, %f9, %f10;
    add.f32 %f9, %f9, %f8;         // loss

    // Stable sigmoid(z) = (z >= 0 ? 1.0 : e) / (1 + e)
    setp.ge.f32 %p2, %f1, 0f00000000;
    selp.f32 %f11, 0f3F800000, %f6, %p2;
    div.rn.f32 %f11, %f11, %f7;    // sigmoid(z)
    sub.f32 %f12, %f11, %f2;       // sigmoid(z) - y
    mul.f32 %f12, %f12, %f3;       // (sigmoid(z) - y) * inv_n

    st.global.f32 [%rd6], %f12;
    st.global.f32 [%rd7], %f9;
BCE_DONE:
    ret;
}

.visible .entry ochre_bshd_to_bhsd_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_batch,
    .param .u64 p_seq_len,
    .param .u64 p_num_heads,
    .param .u64 p_head_dim
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<15>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // flat src idx in [B, S, H, D]
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_seq_len];
    ld.param.u64 %rd4, [p_num_heads];
    ld.param.u64 %rd5, [p_head_dim];
    mul.lo.u64 %rd6, %rd2, %rd3;
    mul.lo.u64 %rd6, %rd6, %rd4;
    mul.lo.u64 %rd6, %rd6, %rd5;
    setp.ge.u64 %p1, %rd1, %rd6;
    @%p1 bra BSHD_DONE;

    rem.u64 %rd7, %rd1, %rd5;      // d
    div.u64 %rd8, %rd1, %rd5;
    rem.u64 %rd9, %rd8, %rd4;      // h
    div.u64 %rd8, %rd8, %rd4;
    rem.u64 %rd10, %rd8, %rd3;     // s
    div.u64 %rd11, %rd8, %rd3;     // b

    ld.param.u64 %rd12, [p_src];
    shl.b64 %rd13, %rd1, 2;
    add.u64 %rd12, %rd12, %rd13;
    ld.global.f32 %f1, [%rd12];

    // dst idx = ((b * H + h) * S + s) * D + d
    mul.lo.u64 %rd14, %rd11, %rd4;
    add.u64 %rd14, %rd14, %rd9;
    mul.lo.u64 %rd14, %rd14, %rd3;
    add.u64 %rd14, %rd14, %rd10;
    mul.lo.u64 %rd14, %rd14, %rd5;
    add.u64 %rd14, %rd14, %rd7;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd12, [p_dst];
    add.u64 %rd12, %rd12, %rd14;
    st.global.f32 [%rd12], %f1;
BSHD_DONE:
    ret;
}

.visible .entry ochre_bhsd_to_bshd_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_batch,
    .param .u64 p_num_heads,
    .param .u64 p_seq_len,
    .param .u64 p_head_dim
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<15>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // flat src idx in [B, H, S, D]
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_num_heads];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_head_dim];
    mul.lo.u64 %rd6, %rd2, %rd3;
    mul.lo.u64 %rd6, %rd6, %rd4;
    mul.lo.u64 %rd6, %rd6, %rd5;
    setp.ge.u64 %p1, %rd1, %rd6;
    @%p1 bra BHSD_DONE;

    rem.u64 %rd7, %rd1, %rd5;      // d
    div.u64 %rd8, %rd1, %rd5;
    rem.u64 %rd9, %rd8, %rd4;      // s
    div.u64 %rd8, %rd8, %rd4;
    rem.u64 %rd10, %rd8, %rd3;     // h
    div.u64 %rd11, %rd8, %rd3;     // b

    ld.param.u64 %rd12, [p_src];
    shl.b64 %rd13, %rd1, 2;
    add.u64 %rd12, %rd12, %rd13;
    ld.global.f32 %f1, [%rd12];

    // dst idx = ((b * S + s) * H + h) * D + d
    mul.lo.u64 %rd14, %rd11, %rd4;
    add.u64 %rd14, %rd14, %rd9;
    mul.lo.u64 %rd14, %rd14, %rd3;
    add.u64 %rd14, %rd14, %rd10;
    mul.lo.u64 %rd14, %rd14, %rd5;
    add.u64 %rd14, %rd14, %rd7;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd12, [p_dst];
    add.u64 %rd12, %rd12, %rd14;
    st.global.f32 [%rd12], %f1;
BHSD_DONE:
    ret;
}

.visible .entry ochre_sdpa_causal_softmax_f32(
    .param .u64 p_s,
    .param .u64 p_lse,
    .param .u64 p_total_rows,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u32 p_causal,
    .param .u64 p_kv_offset
)
{
    .shared .f32 smem_scs[128];
    .reg .pred %p<5>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<10>;

    mov.u32 %r4, %ctaid.x;         // row_idx
    mov.u32 %r1, %tid.x;           // tid in 0..127
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SCS_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    rem.u64 %rd5, %rd1, %rd3;      // qi = row_idx % q_len

    // valid_kv = causal ? min(kv_offset + qi + 1, kv_len) : kv_len
    mov.u64 %rd6, %rd4;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra SCS_VKV_OK;
    ld.param.u64 %rd7, [p_kv_offset];
    add.u64 %rd7, %rd7, %rd5;
    add.u64 %rd7, %rd7, 1;
    min.u64 %rd6, %rd6, %rd7;
SCS_VKV_OK:

    mul.lo.u64 %rd8, %rd1, %rd4;
    shl.b64 %rd8, %rd8, 2;
    ld.param.u64 %rd9, [p_s];
    add.u64 %rd9, %rd9, %rd8;      // s_row

    cvt.u64.u32 %rd10, %r1;        // tid u64
    shl.b64 %rd11, %rd10, 2;       // tid * 4
    mov.u64 %rd12, smem_scs;
    add.u64 %rd12, %rd12, %rd11;   // &smem_scs[tid]

    // Handle valid_kv == 0
    setp.ne.u64 %p2, %rd6, 0;
    @%p2 bra SCS_MAX_INIT;
    mov.f32 %f1, 0f00000000;
    mov.u64 %rd13, %rd10;
SCS_ZERO_ALL:
    setp.ge.u64 %p3, %rd13, %rd4;
    @%p3 bra SCS_ZERO_LSE;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd9, %rd14;
    st.global.f32 [%rd15], %f1;
    add.u64 %rd13, %rd13, 128;
    bra SCS_ZERO_ALL;
SCS_ZERO_LSE:
    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra SCS_DONE;
    ld.param.u64 %rd14, [p_lse];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f2, 0fFF800000;       // -inf
    st.global.f32 [%rd14], %f2;
    bra SCS_DONE;

SCS_MAX_INIT:
    mov.f32 %f1, 0fFF800000;       // local_max = -inf
    mov.u64 %rd13, %rd10;
SCS_MAX_LOOP:
    setp.ge.u64 %p3, %rd13, %rd6;
    @%p3 bra SCS_MAX_RED;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd9, %rd14;
    ld.global.f32 %f2, [%rd15];
    max.f32 %f1, %f1, %f2;
    add.u64 %rd13, %rd13, 128;
    bra SCS_MAX_LOOP;

SCS_MAX_RED:
    st.shared.f32 [%rd12], %f1;
    bar.sync 0;
    mov.u32 %r2, 64;
SCS_MAX_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra SCS_MAX_DONE;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra SCS_MAX_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd14, %r3;
    shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd15, smem_scs;
    add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f2, [%rd15];
    max.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd12], %f1;
SCS_MAX_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SCS_MAX_TREE;

SCS_MAX_DONE:
    mov.u64 %rd15, smem_scs;
    ld.shared.f32 %f3, [%rd15];    // row_max
    bar.sync 0;

    // Pass 2: exp(s - row_max) for c < valid_kv, zero for c >= valid_kv
    mov.f32 %f4, 0f00000000;       // local_sum
    mov.f32 %f5, 0fC2A00000;       // -80.0
    mov.f32 %f6, 0f3FB8AA3B;       // log2(e)
    mov.u64 %rd13, %rd10;
SCS_EXP_LOOP:
    setp.ge.u64 %p3, %rd13, %rd4;
    @%p3 bra SCS_SUM_RED;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd9, %rd14;
    setp.ge.u64 %p4, %rd13, %rd6;
    @%p4 bra SCS_EXP_MASK;
    ld.global.f32 %f2, [%rd15];
    sub.f32 %f7, %f2, %f3;
    max.f32 %f7, %f7, %f5;
    mul.f32 %f7, %f7, %f6;
    ex2.approx.f32 %f8, %f7;
    add.f32 %f4, %f4, %f8;
    st.global.f32 [%rd15], %f8;
    bra SCS_EXP_NEXT;
SCS_EXP_MASK:
    mov.f32 %f8, 0f00000000;
    st.global.f32 [%rd15], %f8;
SCS_EXP_NEXT:
    add.u64 %rd13, %rd13, 128;
    bra SCS_EXP_LOOP;

SCS_SUM_RED:
    st.shared.f32 [%rd12], %f4;
    bar.sync 0;
    mov.u32 %r2, 64;
SCS_SUM_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra SCS_SUM_DONE;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra SCS_SUM_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd14, %r3;
    shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd15, smem_scs;
    add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f2, [%rd15];
    add.f32 %f4, %f4, %f2;
    st.shared.f32 [%rd12], %f4;
SCS_SUM_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SCS_SUM_TREE;

SCS_SUM_DONE:
    mov.u64 %rd15, smem_scs;
    ld.shared.f32 %f9, [%rd15];    // row_sum
    mov.f32 %f5, 0f3F800000;       // 1.0
    div.rn.f32 %f6, %f5, %f9;      // inv_sum = 1.0 / row_sum

    mov.u64 %rd13, %rd10;
SCS_NORM_LOOP:
    setp.ge.u64 %p3, %rd13, %rd6;
    @%p3 bra SCS_WRITE_LSE;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd15, %rd9, %rd14;
    ld.global.f32 %f7, [%rd15];
    mul.f32 %f7, %f7, %f6;
    st.global.f32 [%rd15], %f7;
    add.u64 %rd13, %rd13, 128;
    bra SCS_NORM_LOOP;

SCS_WRITE_LSE:
    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra SCS_DONE;
    lg2.approx.f32 %f7, %f9;
    mov.f32 %f8, 0f3F317218;       // ln(2)
    fma.rn.f32 %f7, %f7, %f8, %f3; // row_max + ln(row_sum)
    ld.param.u64 %rd14, [p_lse];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    st.global.f32 [%rd14], %f7;
SCS_DONE:
    ret;
}

.visible .entry ochre_sdpa_bwd_ds_f32(
    .param .u64 p_do,
    .param .u64 p_o,
    .param .u64 p_s,
    .param .u64 p_dp,
    .param .u64 p_lse,
    .param .u64 p_total_rows,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u64 p_head_dim,
    .param .u32 p_causal,
    .param .u64 p_kv_offset,
    .param .f32 p_scale
)
{
    .shared .f32 smem_sbd[128];
    .reg .pred %p<5>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<13>;

    mov.u32 %r4, %ctaid.x;         // row_idx
    mov.u32 %r1, %tid.x;           // tid in 0..127
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SBD_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    ld.param.u64 %rd5, [p_head_dim];
    rem.u64 %rd6, %rd1, %rd3;      // qi = row_idx % q_len

    // valid_kv = causal ? min(kv_offset + qi + 1, kv_len) : kv_len
    mov.u64 %rd7, %rd4;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra SBD_VKV_OK;
    ld.param.u64 %rd8, [p_kv_offset];
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd8, %rd8, 1;
    min.u64 %rd7, %rd7, %rd8;
SBD_VKV_OK:

    mul.lo.u64 %rd9, %rd1, %rd4;
    shl.b64 %rd9, %rd9, 2;
    ld.param.u64 %rd10, [p_s];
    add.u64 %rd10, %rd10, %rd9;    // s_row
    ld.param.u64 %rd11, [p_dp];
    add.u64 %rd11, %rd11, %rd9;    // dp_row

    cvt.u64.u32 %rd12, %r1;        // tid u64
    shl.b64 %rd13, %rd12, 2;       // tid * 4

    ld.param.u64 %rd14, [p_lse];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    ld.global.f32 %f1, [%rd14];    // lse_i
    setp.eq.u64 %p2, %rd7, 0;
    @%p2 bra SBD_ZERO_ROW;
    mov.f32 %f2, 0fFC000000;
    setp.le.f32 %p2, %f1, %f2;
    @%p2 bra SBD_ZERO_ROW;
    bra SBD_COMPUTE_DI;

SBD_ZERO_ROW:
    mov.f32 %f3, 0f00000000;
    mov.u64 %rd16, %rd12;
SBD_ZERO_LOOP:
    setp.ge.u64 %p3, %rd16, %rd4;
    @%p3 bra SBD_DONE;
    shl.b64 %rd17, %rd16, 2;
    add.u64 %rd18, %rd10, %rd17;
    st.global.f32 [%rd18], %f3;
    add.u64 %rd18, %rd11, %rd17;
    st.global.f32 [%rd18], %f3;
    add.u64 %rd16, %rd16, 128;
    bra SBD_ZERO_LOOP;

SBD_COMPUTE_DI:
    mul.lo.u64 %rd14, %rd1, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd15, [p_do];
    add.u64 %rd15, %rd15, %rd14;   // do_row
    ld.param.u64 %rd16, [p_o];
    add.u64 %rd16, %rd16, %rd14;   // o_row

    mov.f32 %f2, 0f00000000;       // local D_i
    mov.u64 %rd17, %rd12;
SBD_DI_LOOP:
    setp.ge.u64 %p3, %rd17, %rd5;
    @%p3 bra SBD_DI_RED;
    shl.b64 %rd18, %rd17, 2;
    add.u64 %rd19, %rd15, %rd18;
    ld.global.f32 %f3, [%rd19];
    add.u64 %rd19, %rd16, %rd18;
    ld.global.f32 %f4, [%rd19];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u64 %rd17, %rd17, 128;
    bra SBD_DI_LOOP;

SBD_DI_RED:
    mov.u64 %rd17, smem_sbd;
    add.u64 %rd17, %rd17, %rd13;
    st.shared.f32 [%rd17], %f2;
    bar.sync 0;

    mov.u32 %r2, 64;
SBD_DI_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra SBD_DI_DONE;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra SBD_DI_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd18, %r3;
    shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd19, smem_sbd;
    add.u64 %rd19, %rd19, %rd18;
    ld.shared.f32 %f3, [%rd19];
    add.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd17], %f2;
SBD_DI_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SBD_DI_TREE;

SBD_DI_DONE:
    mov.u64 %rd19, smem_sbd;
    ld.shared.f32 %f2, [%rd19];    // D_i
    ld.param.f32 %f3, [p_scale];
    mov.f32 %f4, 0fC2A00000;       // -80.0
    mov.f32 %f5, 0f42A00000;       // +80.0
    mov.f32 %f6, 0f3FB8AA3B;       // log2(e)

    mov.u64 %rd16, %rd12;
SBD_OUT_LOOP:
    setp.ge.u64 %p3, %rd16, %rd4;
    @%p3 bra SBD_DONE;
    shl.b64 %rd17, %rd16, 2;
    add.u64 %rd18, %rd10, %rd17;   // &s_row[c]
    add.u64 %rd19, %rd11, %rd17;   // &dp_row[c]
    setp.ge.u64 %p4, %rd16, %rd7;
    @%p4 bra SBD_OUT_MASK;

    ld.global.f32 %f7, [%rd18];    // s_val
    ld.global.f32 %f8, [%rd19];    // dp_val
    sub.f32 %f9, %f7, %f1;         // s_val - lse_i
    max.f32 %f9, %f9, %f4;
    min.f32 %f9, %f9, %f5;
    mul.f32 %f9, %f9, %f6;
    ex2.approx.f32 %f10, %f9;      // p_val
    sub.f32 %f11, %f8, %f2;        // dp_val - D_i
    mul.f32 %f12, %f10, %f11;
    mul.f32 %f12, %f12, %f3;       // dS = p * (dp - D_i) * scale
    st.global.f32 [%rd18], %f10;   // overwrite s with P
    st.global.f32 [%rd19], %f12;   // overwrite dp with dS
    bra SBD_OUT_NEXT;

SBD_OUT_MASK:
    mov.f32 %f10, 0f00000000;
    st.global.f32 [%rd18], %f10;
    st.global.f32 [%rd19], %f10;
SBD_OUT_NEXT:
    add.u64 %rd16, %rd16, 128;
    bra SBD_OUT_LOOP;

SBD_DONE:
    ret;
}

.visible .entry ochre_quant_matvec_bf16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .shared .f32 smem_qbf[128];
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra QMV_BF16_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_cols];

    mul.lo.u64 %rd7, %rd1, %rd6;
    shl.b64 %rd7, %rd7, 1;
    add.u64 %rd3, %rd3, %rd7;

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd8, %r2;
QMV_BF16_LOOP:
    setp.ge.u64 %p1, %rd8, %rd6;
    @%p1 bra QMV_BF16_RED;
    shl.b64 %rd9, %rd8, 1;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.u16 %r3, [%rd10];
    shl.b32 %r3, %r3, 16;
    mov.b32 %f2, %r3;
    shl.b64 %rd9, %rd8, 2;
    add.u64 %rd10, %rd4, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u64 %rd8, %rd8, 128;
    bra QMV_BF16_LOOP;

QMV_BF16_RED:
    cvt.u64.u32 %rd8, %r2;
    shl.b64 %rd9, %rd8, 2;
    mov.u64 %rd10, smem_qbf;
    add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f1;
    bar.sync 0;

    mov.u32 %r3, 64;
QMV_BF16_TREE:
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra QMV_BF16_STORE;
    setp.ge.u32 %p1, %r2, %r3;
    @%p1 bra QMV_BF16_SYNC;
    add.u32 %r4, %r2, %r3;
    cvt.u64.u32 %rd11, %r4;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd9, smem_qbf;
    add.u64 %rd9, %rd9, %rd11;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd10], %f1;
QMV_BF16_SYNC:
    bar.sync 0;
    shr.u32 %r3, %r3, 1;
    bra QMV_BF16_TREE;

QMV_BF16_STORE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra QMV_BF16_EXIT;
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd5, %rd5, %rd9;
    st.global.f32 [%rd5], %f1;
QMV_BF16_EXIT:
    ret;
}

.visible .entry ochre_quant_matvec_f16(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .shared .f32 smem_qf16[128];
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra QMV_F16_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_cols];

    mul.lo.u64 %rd7, %rd1, %rd6;
    shl.b64 %rd7, %rd7, 1;
    add.u64 %rd3, %rd3, %rd7;

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd8, %r2;
QMV_F16_LOOP:
    setp.ge.u64 %p1, %rd8, %rd6;
    @%p1 bra QMV_F16_RED;
    shl.b64 %rd9, %rd8, 1;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.u16 %r3, [%rd10];

    and.b32 %r4, %r3, 32768;
    shl.b32 %r4, %r4, 16;
    and.b32 %r5, %r3, 31744;
    shr.u32 %r5, %r5, 10;
    and.b32 %r6, %r3, 1023;
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra QMV_F16_EXP0;
    setp.eq.u32 %p2, %r5, 31;
    @%p2 bra QMV_F16_INF;
    add.u32 %r5, %r5, 112;
    shl.b32 %r5, %r5, 23;
    shl.b32 %r6, %r6, 13;
    or.b32 %r4, %r4, %r5;
    or.b32 %r4, %r4, %r6;
    bra QMV_F16_GOT;
QMV_F16_EXP0:
    setp.eq.u32 %p1, %r6, 0;
    @%p1 bra QMV_F16_GOT;
    clz.b32 %r7, %r6;
    sub.u32 %r8, %r7, 21;
    shl.b32 %r6, %r6, %r8;
    and.b32 %r6, %r6, 1023;
    mov.u32 %r9, 113;
    sub.u32 %r9, %r9, %r8;
    shl.b32 %r9, %r9, 23;
    shl.b32 %r6, %r6, 13;
    or.b32 %r4, %r4, %r9;
    or.b32 %r4, %r4, %r6;
    bra QMV_F16_GOT;
QMV_F16_INF:
    or.b32 %r4, %r4, 2139095040;
    shl.b32 %r6, %r6, 13;
    or.b32 %r4, %r4, %r6;
QMV_F16_GOT:
    mov.b32 %f2, %r4;
    shl.b64 %rd9, %rd8, 2;
    add.u64 %rd10, %rd4, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u64 %rd8, %rd8, 128;
    bra QMV_F16_LOOP;

QMV_F16_RED:
    cvt.u64.u32 %rd8, %r2;
    shl.b64 %rd9, %rd8, 2;
    mov.u64 %rd10, smem_qf16;
    add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f1;
    bar.sync 0;

    mov.u32 %r3, 64;
QMV_F16_TREE:
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra QMV_F16_STORE;
    setp.ge.u32 %p1, %r2, %r3;
    @%p1 bra QMV_F16_SYNC;
    add.u32 %r4, %r2, %r3;
    cvt.u64.u32 %rd11, %r4;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd9, smem_qf16;
    add.u64 %rd9, %rd9, %rd11;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd10], %f1;
QMV_F16_SYNC:
    bar.sync 0;
    shr.u32 %r3, %r3, 1;
    bra QMV_F16_TREE;

QMV_F16_STORE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra QMV_F16_EXIT;
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd5, %rd5, %rd9;
    st.global.f32 [%rd5], %f1;
QMV_F16_EXIT:
    ret;
}

.visible .entry ochre_quant_matvec_q8_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .shared .f32 smem_qq8[128];
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .s32 %rs<2>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra QMV_Q8_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_cols];

    shr.u64 %rd7, %rd6, 5;          // num_blocks = cols / 32
    mul.lo.u64 %rd8, %rd7, 34;      // row_bytes
    mul.lo.u64 %rd8, %rd1, %rd8;
    add.u64 %rd3, %rd3, %rd8;       // row_ptr

    shr.u32 %r3, %r2, 5;            // warp_id = tid / 32
    and.b32 %r4, %r2, 31;           // lane = tid & 31
    cvt.u64.u32 %rd9, %r4;          // lane u64
    add.u64 %rd10, %rd9, 2;         // 2 + lane

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd8, %r3;          // blk = warp_id
QMV_Q8_LOOP:
    setp.ge.u64 %p1, %rd8, %rd7;
    @%p1 bra QMV_Q8_RED;

    mul.lo.u64 %rd11, %rd8, 34;
    add.u64 %rd11, %rd3, %rd11;     // blk_ptr
    ld.global.u16 %r5, [%rd11];     // d_f16

    and.b32 %r6, %r5, 32768;
    shl.b32 %r6, %r6, 16;
    and.b32 %r7, %r5, 31744;
    shr.u32 %r7, %r7, 10;
    and.b32 %r8, %r5, 1023;
    setp.eq.u32 %p1, %r7, 0;
    @%p1 bra QMV_Q8_D_EXP0;
    setp.eq.u32 %p2, %r7, 31;
    @%p2 bra QMV_Q8_D_INF;
    add.u32 %r7, %r7, 112;
    shl.b32 %r7, %r7, 23;
    shl.b32 %r8, %r8, 13;
    or.b32 %r6, %r6, %r7;
    or.b32 %r6, %r6, %r8;
    bra QMV_Q8_D_GOT;
QMV_Q8_D_EXP0:
    setp.eq.u32 %p1, %r8, 0;
    @%p1 bra QMV_Q8_D_GOT;
    clz.b32 %r9, %r8;
    sub.u32 %r10, %r9, 21;
    shl.b32 %r8, %r8, %r10;
    and.b32 %r8, %r8, 1023;
    mov.u32 %r11, 113;
    sub.u32 %r11, %r11, %r10;
    shl.b32 %r11, %r11, 23;
    shl.b32 %r8, %r8, 13;
    or.b32 %r6, %r6, %r11;
    or.b32 %r6, %r6, %r8;
    bra QMV_Q8_D_GOT;
QMV_Q8_D_INF:
    or.b32 %r6, %r6, 2139095040;
    shl.b32 %r8, %r8, 13;
    or.b32 %r6, %r6, %r8;
QMV_Q8_D_GOT:
    mov.b32 %f2, %r6;               // d

    add.u64 %rd12, %rd11, %rd10;
    ld.global.s8 %rs1, [%rd12];
    cvt.rn.f32.s32 %f3, %rs1;

    shl.b64 %rd12, %rd8, 5;
    add.u64 %rd12, %rd12, %rd9;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd4, %rd12;
    ld.global.f32 %f4, [%rd13];

    mul.f32 %f5, %f3, %f4;
    fma.rn.f32 %f1, %f5, %f2, %f1;
    add.u64 %rd8, %rd8, 4;
    bra QMV_Q8_LOOP;

QMV_Q8_RED:
    cvt.u64.u32 %rd8, %r2;
    shl.b64 %rd9, %rd8, 2;
    mov.u64 %rd10, smem_qq8;
    add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f1;
    bar.sync 0;

    mov.u32 %r5, 64;
QMV_Q8_TREE:
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra QMV_Q8_STORE;
    setp.ge.u32 %p1, %r2, %r5;
    @%p1 bra QMV_Q8_SYNC;
    add.u32 %r6, %r2, %r5;
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd9, smem_qq8;
    add.u64 %rd9, %rd9, %rd11;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd10], %f1;
QMV_Q8_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra QMV_Q8_TREE;

QMV_Q8_STORE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra QMV_Q8_EXIT;
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd5, %rd5, %rd9;
    st.global.f32 [%rd5], %f1;
QMV_Q8_EXIT:
    ret;
}

.visible .entry ochre_quant_matvec_q4_0(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .shared .f32 smem_qq4[128];
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .s32 %rs<2>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra QMV_Q4_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_cols];

    shr.u64 %rd7, %rd6, 5;          // num_blocks = cols / 32
    mul.lo.u64 %rd8, %rd7, 18;      // row_bytes
    mul.lo.u64 %rd8, %rd1, %rd8;
    add.u64 %rd3, %rd3, %rd8;

    shr.u32 %r3, %r2, 5;            // warp_id
    and.b32 %r4, %r2, 31;           // lane
    and.b32 %r12, %r4, 15;          // qs_off = lane & 15
    shr.u32 %r13, %r4, 4;           // is_hi = lane >> 4
    shl.b32 %r13, %r13, 2;          // shift = 0 or 4
    cvt.u64.u32 %rd9, %r4;          // lane u64
    cvt.u64.u32 %rd10, %r12;
    add.u64 %rd10, %rd10, 2;        // 2 + qs_off

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd8, %r3;
QMV_Q4_LOOP:
    setp.ge.u64 %p1, %rd8, %rd7;
    @%p1 bra QMV_Q4_RED;

    mul.lo.u64 %rd11, %rd8, 18;
    add.u64 %rd11, %rd3, %rd11;
    ld.global.u16 %r5, [%rd11];

    and.b32 %r6, %r5, 32768;
    shl.b32 %r6, %r6, 16;
    and.b32 %r7, %r5, 31744;
    shr.u32 %r7, %r7, 10;
    and.b32 %r8, %r5, 1023;
    setp.eq.u32 %p1, %r7, 0;
    @%p1 bra QMV_Q4_D_EXP0;
    setp.eq.u32 %p2, %r7, 31;
    @%p2 bra QMV_Q4_D_INF;
    add.u32 %r7, %r7, 112;
    shl.b32 %r7, %r7, 23;
    shl.b32 %r8, %r8, 13;
    or.b32 %r6, %r6, %r7;
    or.b32 %r6, %r6, %r8;
    bra QMV_Q4_D_GOT;
QMV_Q4_D_EXP0:
    setp.eq.u32 %p1, %r8, 0;
    @%p1 bra QMV_Q4_D_GOT;
    clz.b32 %r9, %r8;
    sub.u32 %r10, %r9, 21;
    shl.b32 %r8, %r8, %r10;
    and.b32 %r8, %r8, 1023;
    mov.u32 %r11, 113;
    sub.u32 %r11, %r11, %r10;
    shl.b32 %r11, %r11, 23;
    shl.b32 %r8, %r8, 13;
    or.b32 %r6, %r6, %r11;
    or.b32 %r6, %r6, %r8;
    bra QMV_Q4_D_GOT;
QMV_Q4_D_INF:
    or.b32 %r6, %r6, 2139095040;
    shl.b32 %r8, %r8, 13;
    or.b32 %r6, %r6, %r8;
QMV_Q4_D_GOT:
    mov.b32 %f2, %r6;

    add.u64 %rd12, %rd11, %rd10;
    ld.global.u8 %r5, [%rd12];
    shr.u32 %r5, %r5, %r13;
    and.b32 %r5, %r5, 15;
    mov.b32 %rs1, %r5;
    sub.s32 %rs1, %rs1, 8;
    cvt.rn.f32.s32 %f3, %rs1;

    shl.b64 %rd12, %rd8, 5;
    add.u64 %rd12, %rd12, %rd9;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd4, %rd12;
    ld.global.f32 %f4, [%rd13];

    mul.f32 %f5, %f3, %f4;
    fma.rn.f32 %f1, %f5, %f2, %f1;
    add.u64 %rd8, %rd8, 4;
    bra QMV_Q4_LOOP;

QMV_Q4_RED:
    cvt.u64.u32 %rd8, %r2;
    shl.b64 %rd9, %rd8, 2;
    mov.u64 %rd10, smem_qq4;
    add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f1;
    bar.sync 0;

    mov.u32 %r5, 64;
QMV_Q4_TREE:
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra QMV_Q4_STORE;
    setp.ge.u32 %p1, %r2, %r5;
    @%p1 bra QMV_Q4_SYNC;
    add.u32 %r6, %r2, %r5;
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd9, smem_qq4;
    add.u64 %rd9, %rd9, %rd11;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd10], %f1;
QMV_Q4_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra QMV_Q4_TREE;

QMV_Q4_STORE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra QMV_Q4_EXIT;
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd5, %rd5, %rd9;
    st.global.f32 [%rd5], %f1;
QMV_Q4_EXIT:
    ret;
}

.visible .entry ochre_f32_to_f16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .f32 %f<2>;
    .reg .b16 %h<2>;
    .reg .b64 %rd<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra F16_CONV_DONE;

    ld.param.u64 %rd3, [p_src];
    ld.param.u64 %rd4, [p_dst];
    shl.b64 %rd5, %rd1, 2;
    shl.b64 %rd6, %rd1, 1;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd6;
    ld.global.f32 %f1, [%rd3];
    cvt.rn.f16.f32 %h1, %f1;
    st.global.b16 [%rd4], %h1;
F16_CONV_DONE:
    ret;
}

.visible .entry ochre_quant_matvec_nf4(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u64 p_lut
)
{
    .shared .f32 smem_qnf4[128];
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .b16 %h<2>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra QMV_NF4_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_cols];
    ld.param.u64 %rd14, [p_lut];

    shr.u64 %rd7, %rd6, 6;          // num_blocks = cols / 64
    mul.lo.u64 %rd8, %rd7, 34;      // row_bytes = num_blocks * 34
    mul.lo.u64 %rd8, %rd1, %rd8;
    add.u64 %rd3, %rd3, %rd8;

    shr.u32 %r3, %r2, 6;            // grp = tid >> 6 (0 or 1)
    and.b32 %r4, %r2, 63;           // lane64 = tid & 63
    and.b32 %r5, %r4, 31;           // qs_off = lane64 & 31
    shr.u32 %r6, %r4, 5;            // is_hi = lane64 >> 5
    shl.b32 %r6, %r6, 2;            // shift = 0 or 4
    cvt.u64.u32 %rd9, %r4;          // lane64 u64
    cvt.u64.u32 %rd10, %r5;
    add.u64 %rd10, %rd10, 2;        // 2 + qs_off

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd8, %r3;          // blk_idx = grp
QMV_NF4_LOOP:
    setp.ge.u64 %p1, %rd8, %rd7;
    @%p1 bra QMV_NF4_RED;

    mul.lo.u64 %rd11, %rd8, 34;
    add.u64 %rd11, %rd3, %rd11;
    ld.global.b16 %h1, [%rd11];
    cvt.f32.f16 %f2, %h1;

    add.u64 %rd12, %rd11, %rd10;
    ld.global.u8 %r7, [%rd12];
    shr.u32 %r7, %r7, %r6;
    and.b32 %r7, %r7, 15;
    cvt.u64.u32 %rd15, %r7;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd14, %rd15;
    ld.global.f32 %f3, [%rd15];

    shl.b64 %rd12, %rd8, 6;
    add.u64 %rd12, %rd12, %rd9;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd4, %rd12;
    ld.global.f32 %f4, [%rd13];

    mul.f32 %f5, %f3, %f4;
    fma.rn.f32 %f1, %f5, %f2, %f1;
    add.u64 %rd8, %rd8, 2;
    bra QMV_NF4_LOOP;

QMV_NF4_RED:
    cvt.u64.u32 %rd8, %r2;
    shl.b64 %rd9, %rd8, 2;
    mov.u64 %rd10, smem_qnf4;
    add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f1;
    bar.sync 0;

    mov.u32 %r5, 64;
QMV_NF4_TREE:
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra QMV_NF4_STORE;
    setp.ge.u32 %p1, %r2, %r5;
    @%p1 bra QMV_NF4_SYNC;
    add.u32 %r6, %r2, %r5;
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd9, smem_qnf4;
    add.u64 %rd9, %rd9, %rd11;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd10], %f1;
QMV_NF4_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra QMV_NF4_TREE;

QMV_NF4_STORE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra QMV_NF4_EXIT;
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd5, %rd5, %rd9;
    st.global.f32 [%rd5], %f1;
QMV_NF4_EXIT:
    ret;
}

.visible .entry ochre_quant_matvec_q4_k(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .shared .f32 smem_qq4k[128];
    .reg .pred %p<3>;
    .reg .u32 %r<22>;
    .reg .b16 %h<3>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<12>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra QMV_Q4K_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_cols];

    shr.u64 %rd7, %rd6, 8;          // num_blocks = cols / 256
    mul.lo.u64 %rd8, %rd7, 144;     // row_bytes = num_blocks * 144
    mul.lo.u64 %rd8, %rd1, %rd8;
    add.u64 %rd3, %rd3, %rd8;

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd8, 0;                // blk_idx = 0
QMV_Q4K_LOOP:
    setp.ge.u64 %p1, %rd8, %rd7;
    @%p1 bra QMV_Q4K_RED;

    mul.lo.u64 %rd11, %rd8, 144;
    add.u64 %rd11, %rd3, %rd11;     // blk_ptr
    ld.global.b16 %h1, [%rd11];
    ld.global.b16 %h2, [%rd11+2];
    cvt.f32.f16 %f2, %h1;           // d
    cvt.f32.f16 %f3, %h2;           // dmin

    // Each thread processes 2 elements: elem = tid (pass 0) and elem = tid + 128 (pass 1)
    mov.u32 %r19, 0;
QMV_Q4K_PASS:
    setp.ge.u32 %p1, %r19, 2;
    @%p1 bra QMV_Q4K_NEXT_BLK;
    shl.b32 %r20, %r19, 7;          // 0 or 128
    add.u32 %r3, %r2, %r20;         // elem in 0..256
    shr.u32 %r4, %r3, 5;            // j = elem >> 5 (0..8)
    shr.u32 %r5, %r3, 6;            // chunk = elem >> 6 (0..4)
    and.b32 %r6, %r4, 1;            // is_hi
    shl.b32 %r6, %r6, 2;            // shift = 0 or 4
    and.b32 %r7, %r3, 31;           // lane32

    // get_scale_min_k4(j, blk+4)
    setp.lt.u32 %p2, %r4, 4;
    @%p2 bra QMV_Q4K_SM_LO;
    add.u32 %r8, %r4, 8;            // 4 + (j + 4)
    cvt.u64.u32 %rd12, %r8;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.u8 %r9, [%rd12];      // scales[j+4]
    cvt.u64.u32 %rd12, %r4;         // 4 + (j - 4) == j
    add.u64 %rd12, %rd11, %rd12;
    ld.global.u8 %r10, [%rd12];     // scales[j-4]
    add.u32 %r11, %r4, 4;           // 4 + j
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.u8 %r12, [%rd12];     // scales[j]
    and.b32 %r13, %r9, 15;
    shr.u32 %r10, %r10, 6;
    shl.b32 %r10, %r10, 4;
    or.b32 %r13, %r13, %r10;        // sc
    shr.u32 %r14, %r9, 4;
    shr.u32 %r12, %r12, 6;
    shl.b32 %r12, %r12, 4;
    or.b32 %r14, %r14, %r12;        // mn
    bra QMV_Q4K_SM_DONE;
QMV_Q4K_SM_LO:
    add.u32 %r8, %r4, 4;            // 4 + j
    cvt.u64.u32 %rd12, %r8;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.u8 %r13, [%rd12];
    and.b32 %r13, %r13, 63;         // sc
    add.u32 %r8, %r4, 8;            // 4 + j + 4
    cvt.u64.u32 %rd12, %r8;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.u8 %r14, [%rd12];
    and.b32 %r14, %r14, 63;         // mn
QMV_Q4K_SM_DONE:
    cvt.rn.f32.u32 %f4, %r13;
    cvt.rn.f32.u32 %f5, %r14;
    mul.f32 %f4, %f2, %f4;          // d * sc
    mul.f32 %f5, %f3, %f5;          // dmin * mn

    shl.b32 %r15, %r5, 5;           // chunk * 32
    add.u32 %r15, %r15, %r7;
    add.u32 %r15, %r15, 16;         // 16 + chunk*32 + lane32
    cvt.u64.u32 %rd12, %r15;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.u8 %r16, [%rd12];
    shr.u32 %r16, %r16, %r6;
    and.b32 %r16, %r16, 15;
    cvt.rn.f32.u32 %f6, %r16;
    mul.f32 %f7, %f4, %f6;
    sub.f32 %f7, %f7, %f5;          // w_val

    shl.b64 %rd13, %rd8, 8;
    cvt.u64.u32 %rd14, %r3;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd4, %rd13;
    ld.global.f32 %f8, [%rd13];
    fma.rn.f32 %f1, %f7, %f8, %f1;

    add.u32 %r19, %r19, 1;
    bra QMV_Q4K_PASS;

QMV_Q4K_NEXT_BLK:
    add.u64 %rd8, %rd8, 1;
    bra QMV_Q4K_LOOP;

QMV_Q4K_RED:
    cvt.u64.u32 %rd8, %r2;
    shl.b64 %rd9, %rd8, 2;
    mov.u64 %rd10, smem_qq4k;
    add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f1;
    bar.sync 0;

    mov.u32 %r5, 64;
QMV_Q4K_TREE:
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra QMV_Q4K_STORE;
    setp.ge.u32 %p1, %r2, %r5;
    @%p1 bra QMV_Q4K_SYNC;
    add.u32 %r6, %r2, %r5;
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd9, smem_qq4k;
    add.u64 %rd9, %rd9, %rd11;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd10], %f1;
QMV_Q4K_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra QMV_Q4K_TREE;

QMV_Q4K_STORE:
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra QMV_Q4K_EXIT;
    shl.b64 %rd9, %rd1, 2;
    add.u64 %rd5, %rd5, %rd9;
    st.global.f32 [%rd5], %f1;
QMV_Q4K_EXIT:
    ret;
}

.visible .entry ochre_quant_dequant_nf4_to_f32(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u64 p_lut
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .b16 %h<2>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;          // idx
    ld.param.u64 %rd2, [p_rows];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra DQ_NF4_EXIT;

    ld.param.u64 %rd5, [p_w];
    ld.param.u64 %rd6, [p_out];
    ld.param.u64 %rd7, [p_lut];

    div.u64 %rd8, %rd1, %rd3;       // row
    rem.u64 %rd9, %rd1, %rd3;       // col
    shr.u64 %rd10, %rd3, 6;         // blocks_per_row
    mul.lo.u64 %rd11, %rd10, 34;    // row_bytes
    mul.lo.u64 %rd11, %rd8, %rd11;
    shr.u64 %rd12, %rd9, 6;         // blk_idx
    mul.lo.u64 %rd12, %rd12, 34;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd11, %rd5, %rd11;     // blk_ptr

    ld.global.b16 %h1, [%rd11];
    cvt.f32.f16 %f1, %h1;

    cvt.u32.u64 %r4, %rd9;
    and.b32 %r4, %r4, 63;           // lane64
    and.b32 %r5, %r4, 31;           // qs_off
    shr.u32 %r6, %r4, 5;
    shl.b32 %r6, %r6, 2;            // shift = 0 or 4
    cvt.u64.u32 %rd13, %r5;
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r7, [%rd13];
    shr.u32 %r7, %r7, %r6;
    and.b32 %r7, %r7, 15;
    cvt.u64.u32 %rd14, %r7;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd7, %rd14;
    ld.global.f32 %f2, [%rd14];
    mul.f32 %f3, %f1, %f2;

    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd6, %rd6, %rd15;
    st.global.f32 [%rd6], %f3;
DQ_NF4_EXIT:
    ret;
}

.visible .entry ochre_quant_dequant_q4_0_to_f32(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<2>;
    .reg .b16 %h<2>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra DQ_Q4_0_EXIT;

    ld.param.u64 %rd5, [p_w];
    ld.param.u64 %rd6, [p_out];

    div.u64 %rd8, %rd1, %rd3;
    rem.u64 %rd9, %rd1, %rd3;
    shr.u64 %rd10, %rd3, 5;
    mul.lo.u64 %rd11, %rd10, 18;
    mul.lo.u64 %rd11, %rd8, %rd11;
    shr.u64 %rd12, %rd9, 5;
    mul.lo.u64 %rd12, %rd12, 18;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd11, %rd5, %rd11;

    ld.global.b16 %h1, [%rd11];
    cvt.f32.f16 %f1, %h1;

    cvt.u32.u64 %r4, %rd9;
    and.b32 %r4, %r4, 31;
    and.b32 %r5, %r4, 15;
    shr.u32 %r6, %r4, 4;
    shl.b32 %r6, %r6, 2;
    cvt.u64.u32 %rd13, %r5;
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r7, [%rd13];
    shr.u32 %r7, %r7, %r6;
    and.b32 %r7, %r7, 15;
    mov.b32 %rs1, %r7;
    sub.s32 %rs1, %rs1, 8;
    cvt.rn.f32.s32 %f2, %rs1;
    mul.f32 %f3, %f1, %f2;

    shl.b64 %rd14, %rd1, 2;
    add.u64 %rd6, %rd6, %rd14;
    st.global.f32 [%rd6], %f3;
DQ_Q4_0_EXIT:
    ret;
}

.visible .entry ochre_quant_dequant_q8_0_to_f32(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .s32 %rs<2>;
    .reg .b16 %h<2>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra DQ_Q8_0_EXIT;

    ld.param.u64 %rd5, [p_w];
    ld.param.u64 %rd6, [p_out];

    div.u64 %rd8, %rd1, %rd3;
    rem.u64 %rd9, %rd1, %rd3;
    shr.u64 %rd10, %rd3, 5;
    mul.lo.u64 %rd11, %rd10, 34;
    mul.lo.u64 %rd11, %rd8, %rd11;
    shr.u64 %rd12, %rd9, 5;
    mul.lo.u64 %rd12, %rd12, 34;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd11, %rd5, %rd11;

    ld.global.b16 %h1, [%rd11];
    cvt.f32.f16 %f1, %h1;

    cvt.u32.u64 %r4, %rd9;
    and.b32 %r4, %r4, 31;
    cvt.u64.u32 %rd13, %r4;
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.s8 %rs1, [%rd13];
    cvt.rn.f32.s32 %f2, %rs1;
    mul.f32 %f3, %f1, %f2;

    shl.b64 %rd14, %rd1, 2;
    add.u64 %rd6, %rd6, %rd14;
    st.global.f32 [%rd6], %f3;
DQ_Q8_0_EXIT:
    ret;
}

.visible .entry ochre_quant_dequant_bf16_to_f32(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .b64 %rd<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DQ_BF16_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_out];
    shl.b64 %rd5, %rd1, 1;
    shl.b64 %rd6, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd6;
    ld.global.u16 %r4, [%rd3];
    shl.b32 %r4, %r4, 16;
    st.global.u32 [%rd4], %r4;
DQ_BF16_EXIT:
    ret;
}

.visible .entry ochre_quant_dequant_f16_to_f32(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .b16 %h<2>;
    .reg .f32 %f<2>;
    .reg .b64 %rd<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra DQ_F16_EXIT;

    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_out];
    shl.b64 %rd5, %rd1, 1;
    shl.b64 %rd6, %rd1, 2;
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd6;
    ld.global.b16 %h1, [%rd3];
    cvt.f32.f16 %f1, %h1;
    st.global.f32 [%rd4], %f1;
DQ_F16_EXIT:
    ret;
}

.visible .entry ochre_quant_dequant_q4_k_to_f32(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<18>;
    .reg .b16 %h<3>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<8>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_rows];
    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd2, %rd3;
    setp.ge.u64 %p1, %rd1, %rd4;
    @%p1 bra DQ_Q4K_EXIT;

    ld.param.u64 %rd5, [p_w];
    ld.param.u64 %rd6, [p_out];

    div.u64 %rd8, %rd1, %rd3;
    rem.u64 %rd9, %rd1, %rd3;
    shr.u64 %rd10, %rd3, 8;
    mul.lo.u64 %rd11, %rd10, 144;
    mul.lo.u64 %rd11, %rd8, %rd11;
    shr.u64 %rd12, %rd9, 8;
    mul.lo.u64 %rd12, %rd12, 144;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd11, %rd5, %rd11;

    ld.global.b16 %h1, [%rd11];
    ld.global.b16 %h2, [%rd11+2];
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;

    cvt.u32.u64 %r4, %rd9;
    and.b32 %r4, %r4, 255;          // elem in 0..256
    shr.u32 %r5, %r4, 5;            // j
    shr.u32 %r6, %r4, 6;            // chunk
    and.b32 %r7, %r5, 1;
    shl.b32 %r7, %r7, 2;            // shift = 0 or 4
    and.b32 %r8, %r4, 31;           // lane32

    setp.lt.u32 %p2, %r5, 4;
    @%p2 bra DQ_Q4K_SM_LO;
    add.u32 %r9, %r5, 8;
    cvt.u64.u32 %rd13, %r9;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r10, [%rd13];
    cvt.u64.u32 %rd13, %r5;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r11, [%rd13];
    add.u32 %r12, %r5, 4;
    cvt.u64.u32 %rd13, %r12;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r13, [%rd13];
    and.b32 %r14, %r10, 15;
    shr.u32 %r11, %r11, 6;
    shl.b32 %r11, %r11, 4;
    or.b32 %r14, %r14, %r11;
    shr.u32 %r15, %r10, 4;
    shr.u32 %r13, %r13, 6;
    shl.b32 %r13, %r13, 4;
    or.b32 %r15, %r15, %r13;
    bra DQ_Q4K_SM_DONE;
DQ_Q4K_SM_LO:
    add.u32 %r9, %r5, 4;
    cvt.u64.u32 %rd13, %r9;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r14, [%rd13];
    and.b32 %r14, %r14, 63;
    add.u32 %r9, %r5, 8;
    cvt.u64.u32 %rd13, %r9;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r15, [%rd13];
    and.b32 %r15, %r15, 63;
DQ_Q4K_SM_DONE:
    cvt.rn.f32.u32 %f3, %r14;
    cvt.rn.f32.u32 %f4, %r15;
    mul.f32 %f3, %f1, %f3;
    mul.f32 %f4, %f2, %f4;

    shl.b32 %r16, %r6, 5;
    add.u32 %r16, %r16, %r8;
    add.u32 %r16, %r16, 16;
    cvt.u64.u32 %rd13, %r16;
    add.u64 %rd13, %rd11, %rd13;
    ld.global.u8 %r17, [%rd13];
    shr.u32 %r17, %r17, %r7;
    and.b32 %r17, %r17, 15;
    cvt.rn.f32.u32 %f5, %r17;
    mul.f32 %f6, %f3, %f5;
    sub.f32 %f7, %f6, %f4;

    shl.b64 %rd14, %rd1, 2;
    add.u64 %rd6, %rd6, %rd14;
    st.global.f32 [%rd6], %f7;
DQ_Q4K_EXIT:
    ret;
}

.visible .entry ochre_adamw8bit_step_f32(
    .param .u64 p_param,
    .param .u64 p_grad,
    .param .u64 p_m_q,
    .param .u64 p_v_q,
    .param .u64 p_m_sc,
    .param .u64 p_v_sc,
    .param .u64 p_n,
    .param .f32 p_lr,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .f32 p_inv_bc1,
    .param .f32 p_inv_bc2
)
{
    .shared .f32 smem_a8m[256];
    .shared .f32 smem_a8v[256];
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .s32 %rs<4>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<22>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r1, 8;
    add.u32 %r3, %r3, %r2;
    cvt.u64.u32 %rd1, %r3;          // idx
    ld.param.u64 %rd2, [p_n];
    setp.lt.u64 %p1, %rd1, %rd2;

    mov.f32 %f10, 0f00000000;       // m_new
    mov.f32 %f11, 0f00000000;       // sv_new
    mov.f32 %f12, 0f00000000;       // abs(m_new)

    @!%p1 bra A8_STORE_SMEM;

    ld.param.u64 %rd3, [p_param];
    ld.param.u64 %rd4, [p_grad];
    ld.param.u64 %rd5, [p_m_q];
    ld.param.u64 %rd6, [p_v_q];
    ld.param.u64 %rd7, [p_m_sc];
    ld.param.u64 %rd8, [p_v_sc];

    cvt.u64.u32 %rd9, %r1;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd7, %rd9;
    add.u64 %rd11, %rd8, %rd9;
    ld.global.f32 %f1, [%rd10];     // m_sc
    ld.global.f32 %f2, [%rd11];     // v_sc

    add.u64 %rd12, %rd5, %rd1;
    add.u64 %rd13, %rd6, %rd1;
    ld.global.s8 %rs1, [%rd12];
    ld.global.u8 %r4, [%rd13];
    cvt.rn.f32.s32 %f3, %rs1;
    cvt.rn.f32.u32 %f4, %r4;
    mul.f32 %f3, %f3, %f1;
    mul.f32 %f3, %f3, 0f3BFE01FE;   // 1/127
    mul.f32 %f4, %f4, %f2;
    mul.f32 %f4, %f4, 0f3B808081;   // 1/255
    mul.f32 %f4, %f4, %f4;          // v = sv^2

    shl.b64 %rd14, %rd1, 2;
    add.u64 %rd15, %rd3, %rd14;
    add.u64 %rd14, %rd4, %rd14;
    ld.global.f32 %f5, [%rd15];     // param
    ld.global.f32 %f6, [%rd14];     // grad

    ld.param.f32 %f7, [p_beta1];
    ld.param.f32 %f8, [p_beta2];
    mov.f32 %f9, 0f3F800000;        // 1.0
    sub.f32 %f13, %f9, %f7;         // 1 - beta1
    sub.f32 %f14, %f9, %f8;         // 1 - beta2

    mul.f32 %f10, %f7, %f3;
    fma.rn.f32 %f10, %f13, %f6, %f10;   // m_new
    mul.f32 %f15, %f6, %f6;             // g^2
    mul.f32 %f16, %f8, %f4;
    fma.rn.f32 %f16, %f14, %f15, %f16;  // v_new
    sqrt.approx.f32 %f11, %f16;         // sv_new
    abs.f32 %f12, %f10;                 // abs(m_new)

    ld.param.f32 %f17, [p_lr];
    ld.param.f32 %f18, [p_wd];
    ld.param.f32 %f19, [p_eps];
    ld.param.f32 %f20, [p_inv_bc1];
    ld.param.f32 %f21, [p_inv_bc2];

    // Decoupled weight decay: p *= (1 - lr * wd)
    mul.f32 %f18, %f17, %f18;
    sub.f32 %f18, %f9, %f18;
    mul.f32 %f5, %f5, %f18;

    // p -= lr * (m_new * inv_bc1) / (sqrt(v_new * inv_bc2) + eps)
    mul.f32 %f20, %f10, %f20;
    mul.f32 %f21, %f16, %f21;
    sqrt.approx.f32 %f21, %f21;
    add.f32 %f21, %f21, %f19;
    div.approx.f32 %f20, %f20, %f21;
    mul.f32 %f20, %f17, %f20;
    sub.f32 %f5, %f5, %f20;
    st.global.f32 [%rd15], %f5;

A8_STORE_SMEM:
    cvt.u64.u32 %rd9, %r2;
    shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd10, smem_a8m;
    mov.u64 %rd11, smem_a8v;
    add.u64 %rd10, %rd10, %rd9;
    add.u64 %rd11, %rd11, %rd9;
    st.shared.f32 [%rd10], %f12;
    st.shared.f32 [%rd11], %f11;
    bar.sync 0;

    mov.u32 %r5, 128;
A8_RED:
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra A8_RED_DONE;
    setp.ge.u32 %p2, %r2, %r5;
    @%p2 bra A8_SYNC;
    add.u32 %r6, %r2, %r5;
    cvt.u64.u32 %rd12, %r6;
    shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd13, smem_a8m;
    mov.u64 %rd14, smem_a8v;
    add.u64 %rd13, %rd13, %rd12;
    add.u64 %rd14, %rd14, %rd12;
    ld.shared.f32 %f1, [%rd13];
    ld.shared.f32 %f2, [%rd14];
    max.f32 %f12, %f12, %f1;
    max.f32 %f11, %f11, %f2;
    st.shared.f32 [%rd10], %f12;
    st.shared.f32 [%rd11], %f11;
A8_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra A8_RED;

A8_RED_DONE:
    mov.u64 %rd10, smem_a8m;
    mov.u64 %rd11, smem_a8v;
    ld.shared.f32 %f1, [%rd10];     // new_m_sc
    ld.shared.f32 %f2, [%rd11];     // new_v_sc

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra A8_QUANT;
    ld.param.u64 %rd7, [p_m_sc];
    ld.param.u64 %rd8, [p_v_sc];
    cvt.u64.u32 %rd9, %r1;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd8, %rd8, %rd9;
    st.global.f32 [%rd7], %f1;
    st.global.f32 [%rd8], %f2;

A8_QUANT:
    @!%p1 bra A8_EXIT;
    ld.param.u64 %rd5, [p_m_q];
    ld.param.u64 %rd6, [p_v_q];
    add.u64 %rd5, %rd5, %rd1;
    add.u64 %rd6, %rd6, %rd1;

    mov.s32 %rs2, 0;
    setp.gt.f32 %p2, %f1, 0f00000000;
    @!%p2 bra A8_ST_M;
    div.approx.f32 %f3, %f10, %f1;
    mul.f32 %f3, %f3, 0f42FE0000;   // * 127.0
    cvt.rni.s32.f32 %rs2, %f3;
    min.s32 %rs2, %rs2, 127;
    max.s32 %rs2, %rs2, -127;
A8_ST_M:
    st.global.s8 [%rd5], %rs2;

    mov.u32 %r7, 0;
    setp.gt.f32 %p2, %f2, 0f00000000;
    @!%p2 bra A8_ST_V;
    // Reload thread's own sv_new from %f16 (sqrt)
    sqrt.approx.f32 %f4, %f16;
    div.approx.f32 %f4, %f4, %f2;
    mul.f32 %f4, %f4, 0f437F0000;   // * 255.0
    cvt.rni.u32.f32 %r7, %f4;
    min.u32 %r7, %r7, 255;
A8_ST_V:
    st.global.u8 [%rd6], %r7;
A8_EXIT:
    ret;
}

.visible .entry ochre_muon_momentum_f32(
    .param .u64 p_grad,
    .param .u64 p_buf,
    .param .u64 p_out,
    .param .u64 p_n,
    .param .f32 p_mom,
    .param .u32 p_nesterov
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MM_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_grad];
    ld.param.u64 %rd5, [p_buf];
    ld.param.u64 %rd6, [p_out];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;

    ld.global.f32 %f1, [%rd4];     // g
    ld.global.f32 %f2, [%rd5];     // buf
    ld.param.f32 %f3, [p_mom];
    fma.rn.f32 %f4, %f2, %f3, %f1; // v = buf * mom + g
    st.global.f32 [%rd5], %f4;

    ld.param.u32 %r4, [p_nesterov];
    setp.ne.u32 %p2, %r4, 0;
    mov.f32 %f5, %f4;
    @%p2 fma.rn.f32 %f5, %f4, %f3, %f1; // g + mom * v
    st.global.f32 [%rd6], %f5;
MM_DONE:
    ret;
}

.visible .entry ochre_muon_norm_scale_f32(
    .param .u64 p_x,
    .param .u64 p_norm_sq,
    .param .u64 p_n
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MNS_DONE;

    ld.param.u64 %rd3, [p_norm_sq];
    ld.global.f32 %f1, [%rd3];
    setp.gt.f32 %p2, %f1, 0f00000000;
    mov.f32 %f4, 0f00000000;
    @!%p2 bra MNS_APPLY;
    sqrt.rn.f32 %f2, %f1;
    add.f32 %f3, %f2, 0f33D6BF95;  // + 1e-7
    rcp.rn.f32 %f4, %f3;
MNS_APPLY:
    ld.param.u64 %rd4, [p_x];
    shl.b64 %rd5, %rd1, 2;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.f32 %f5, [%rd4];
    mul.f32 %f5, %f5, %f4;
    st.global.f32 [%rd4], %f5;
MNS_DONE:
    ret;
}

.visible .entry ochre_muon_poly_b_f32(
    .param .u64 p_gram,
    .param .u64 p_gram2,
    .param .u64 p_b,
    .param .u64 p_n,
    .param .f32 p_coef_b,
    .param .f32 p_coef_c
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MPB_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_gram];
    ld.param.u64 %rd5, [p_gram2];
    ld.param.u64 %rd6, [p_b];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;
    add.u64 %rd6, %rd6, %rd3;

    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    ld.param.f32 %f3, [p_coef_b];
    ld.param.f32 %f4, [p_coef_c];
    mul.f32 %f5, %f1, %f3;
    fma.rn.f32 %f5, %f2, %f4, %f5;
    st.global.f32 [%rd6], %f5;
MPB_DONE:
    ret;
}

.visible .entry ochre_muon_apply_f32(
    .param .u64 p_param,
    .param .u64 p_orth,
    .param .u64 p_n,
    .param .f32 p_decay,
    .param .f32 p_step_scale
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra MA_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_param];
    ld.param.u64 %rd5, [p_orth];
    add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd5, %rd3;

    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd5];
    ld.param.f32 %f3, [p_decay];
    ld.param.f32 %f4, [p_step_scale];
    mul.f32 %f5, %f1, %f3;
    neg.f32 %f4, %f4;
    fma.rn.f32 %f5, %f2, %f4, %f5;
    st.global.f32 [%rd4], %f5;
MA_DONE:
    ret;
}

.visible .entry ochre_cross_entropy_grad_block_f32(
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u64 p_dlogits,
    .param .u64 p_losses,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .f32 p_ls,
    .param .u64 p_ignore,
    .param .u32 p_has_ignore,
    .param .f32 p_inv_valid
)
{
    .shared .f32 smem_ceb[256];
    .reg .pred %p<6>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<18>;

    mov.u32 %r4, %ctaid.x;         // row r
    mov.u32 %r1, %tid.x;           // tid in 0..255
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra CEB_DONE;

    ld.param.u64 %rd3, [p_cols];
    ld.param.u64 %rd4, [p_targets];
    shl.b64 %rd5, %rd1, 3;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.u64 %rd6, [%rd4];    // target t

    ld.param.u64 %rd7, [p_logits];
    ld.param.u64 %rd8, [p_dlogits];
    mul.lo.u64 %rd9, %rd1, %rd3;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd7, %rd7, %rd9;      // logits_row
    add.u64 %rd8, %rd8, %rd9;      // dlogits_row

    ld.param.u64 %rd10, [p_losses];
    shl.b64 %rd11, %rd1, 2;
    add.u64 %rd10, %rd10, %rd11;   // &losses[r]

    cvt.u64.u32 %rd14, %r1;        // tid u64
    mov.u64 %rd15, smem_ceb;
    shl.b64 %rd16, %rd14, 2;
    add.u64 %rd16, %rd15, %rd16;   // &smem_ceb[tid]

    ld.param.u32 %r5, [p_has_ignore];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra CEB_ACTIVE;
    ld.param.u64 %rd12, [p_ignore];
    setp.ne.u64 %p3, %rd6, %rd12;
    @%p3 bra CEB_ACTIVE;

    // Ignored row: coalesced zero dlogits, thread 0 zeroes loss
    mov.f32 %f1, 0f00000000;
    mov.u64 %rd13, %rd14;
CEB_ZERO:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CEB_ZERO_L;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd8, %rd11;
    st.global.f32 [%rd12], %f1;
    add.u64 %rd13, %rd13, 256;
    bra CEB_ZERO;
CEB_ZERO_L:
    setp.ne.u32 %p4, %r1, 0;
    @%p4 bra CEB_DONE;
    st.global.f32 [%rd10], %f1;
    bra CEB_DONE;

CEB_ACTIVE:
    // Pass 1: coalesced row_max
    mov.f32 %f1, 0fFF800000;       // -inf
    mov.u64 %rd13, %rd14;
CEB_MAX:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CEB_MAX_RED;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f32 %f2, [%rd12];
    max.f32 %f1, %f1, %f2;
    add.u64 %rd13, %rd13, 256;
    bra CEB_MAX;

CEB_MAX_RED:
    st.shared.f32 [%rd16], %f1;
    bar.sync 0;
    mov.u32 %r2, 128;
CEB_MAX_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra CEB_MAX_BCAST;
    setp.ge.u32 %p5, %r1, %r2;
    @%p5 bra CEB_MAX_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd17, %r3;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd15, %rd17;
    ld.shared.f32 %f2, [%rd17];
    max.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd16], %f1;
CEB_MAX_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra CEB_MAX_TREE;

CEB_MAX_BCAST:
    ld.shared.f32 %f1, [%rd15];    // row_max
    bar.sync 0;

    // Pass 2: coalesced exp & sum_exp
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f3FB8AA3B;       // log2(e)
    mov.u64 %rd13, %rd14;
CEB_EXP:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CEB_EXP_RED;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd7, %rd11;
    ld.global.f32 %f2, [%rd12];
    sub.f32 %f5, %f2, %f1;
    mul.f32 %f5, %f5, %f4;
    ex2.approx.f32 %f5, %f5;
    add.f32 %f3, %f3, %f5;
    add.u64 %rd12, %rd8, %rd11;
    st.global.f32 [%rd12], %f5;
    add.u64 %rd13, %rd13, 256;
    bra CEB_EXP;

CEB_EXP_RED:
    st.shared.f32 [%rd16], %f3;
    bar.sync 0;
    mov.u32 %r2, 128;
CEB_EXP_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra CEB_EXP_BCAST;
    setp.ge.u32 %p5, %r1, %r2;
    @%p5 bra CEB_EXP_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd17, %r3;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd15, %rd17;
    ld.shared.f32 %f2, [%rd17];
    add.f32 %f3, %f3, %f2;
    st.shared.f32 [%rd16], %f3;
CEB_EXP_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra CEB_EXP_TREE;

CEB_EXP_BCAST:
    ld.shared.f32 %f3, [%rd15];    // sum_exp
    bar.sync 0;

    lg2.approx.f32 %f6, %f3;
    mov.f32 %f7, 0f3F317218;       // ln(2)
    mul.f32 %f6, %f6, %f7;
    add.f32 %f6, %f6, %f1;         // log_z
    rcp.rn.f32 %f16, %f3;          // inv_sum

    ld.param.f32 %f8, [p_ls];
    cvt.rn.f32.u64 %f9, %rd3;
    div.rn.f32 %f10, %f8, %f9;     // smooth_base = ls / cols
    mov.f32 %f11, 0f3F800000;
    sub.f32 %f11, %f11, %f8;       // 1 - ls
    ld.param.f32 %f12, [p_inv_valid];

    // Pass 3: coalesced grad & loss (only reads logits when q_j != 0)
    mov.f32 %f13, 0f00000000;      // local_loss
    mov.u64 %rd13, %rd14;
CEB_GRAD:
    setp.ge.u64 %p4, %rd13, %rd3;
    @%p4 bra CEB_LOSS_RED;
    shl.b64 %rd11, %rd13, 2;
    add.u64 %rd12, %rd8, %rd11;
    ld.global.f32 %f5, [%rd12];
    mul.f32 %f5, %f5, %f16;        // prob

    mov.f32 %f14, %f10;
    setp.ne.u64 %p3, %rd13, %rd6;
    @%p3 bra CEB_NOT_TGT;
    add.f32 %f14, %f14, %f11;      // q_j
CEB_NOT_TGT:
    setp.eq.f32 %p5, %f14, 0f00000000;
    @%p5 bra CEB_SKIP_LOSS;
    add.u64 %rd9, %rd7, %rd11;
    ld.global.f32 %f2, [%rd9];
    sub.f32 %f15, %f2, %f6;
    mul.f32 %f15, %f15, %f14;
    sub.f32 %f13, %f13, %f15;
CEB_SKIP_LOSS:
    sub.f32 %f5, %f5, %f14;
    mul.f32 %f5, %f5, %f12;
    st.global.f32 [%rd12], %f5;
    add.u64 %rd13, %rd13, 256;
    bra CEB_GRAD;

CEB_LOSS_RED:
    st.shared.f32 [%rd16], %f13;
    bar.sync 0;
    mov.u32 %r2, 128;
CEB_LOSS_TREE:
    setp.eq.u32 %p4, %r2, 0;
    @%p4 bra CEB_WRITE_LOSS;
    setp.ge.u32 %p5, %r1, %r2;
    @%p5 bra CEB_LOSS_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd17, %r3;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd15, %rd17;
    ld.shared.f32 %f2, [%rd17];
    add.f32 %f13, %f13, %f2;
    st.shared.f32 [%rd16], %f13;
CEB_LOSS_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra CEB_LOSS_TREE;

CEB_WRITE_LOSS:
    setp.ne.u32 %p4, %r1, 0;
    @%p4 bra CEB_DONE;
    st.global.f32 [%rd10], %f13;
CEB_DONE:
    ret;
}

.visible .entry ochre_row_rmsnorm_block_f32(
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_out,
    .param .u64 p_rstd,
    .param .u64 p_rows,
    .param .u64 p_cols,
    .param .u32 p_has_gamma,
    .param .f32 p_eps
)
{
    .shared .f32 smem_rnb[256];
    .reg .pred %p<5>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<10>;

    mov.u32 %r4, %ctaid.x;         // row
    mov.u32 %r1, %tid.x;           // tid in 0..255
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RNB_DONE;

    ld.param.u64 %rd3, [p_cols];
    ld.param.u64 %rd4, [p_x];
    ld.param.u64 %rd5, [p_out];
    mul.lo.u64 %rd6, %rd1, %rd3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd6;

    cvt.u64.u32 %rd13, %r1;
    mov.u64 %rd14, smem_rnb;
    shl.b64 %rd15, %rd13, 2;
    add.u64 %rd15, %rd14, %rd15;

    mov.f32 %f1, 0f00000000;
    mov.u64 %rd7, %rd13;
RNB_SUM:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra RNB_RED;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u64 %rd7, %rd7, 256;
    bra RNB_SUM;

RNB_RED:
    st.shared.f32 [%rd15], %f1;
    bar.sync 0;
    mov.u32 %r2, 128;
RNB_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra RNB_BCAST;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra RNB_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd9, %r3;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd14, %rd9;
    ld.shared.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd15], %f1;
RNB_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra RNB_TREE;

RNB_BCAST:
    ld.shared.f32 %f1, [%rd14];
    cvt.rn.f32.u64 %f3, %rd3;
    div.rn.f32 %f1, %f1, %f3;
    ld.param.f32 %f4, [p_eps];
    add.f32 %f1, %f1, %f4;
    rsqrt.approx.f32 %f5, %f1;     // rstd

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra RNB_OUT_INIT;
    ld.param.u64 %rd10, [p_rstd];
    shl.b64 %rd11, %rd1, 2;
    add.u64 %rd10, %rd10, %rd11;
    st.global.f32 [%rd10], %f5;

RNB_OUT_INIT:
    ld.param.u64 %rd12, [p_gamma];
    ld.param.u32 %r5, [p_has_gamma];
    setp.ne.u32 %p4, %r5, 0;
    mov.u64 %rd7, %rd13;
RNB_OUT:
    setp.ge.u64 %p2, %rd7, %rd3;
    @%p2 bra RNB_DONE;
    shl.b64 %rd8, %rd7, 2;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.f32 %f2, [%rd9];
    mul.f32 %f6, %f2, %f5;
    @!%p4 bra RNB_STORE;
    add.u64 %rd9, %rd12, %rd8;
    ld.global.f32 %f7, [%rd9];
    mul.f32 %f6, %f6, %f7;
RNB_STORE:
    add.u64 %rd9, %rd5, %rd8;
    st.global.f32 [%rd9], %f6;
    add.u64 %rd7, %rd7, 256;
    bra RNB_OUT;
RNB_DONE:
    ret;
}

.visible .entry ochre_row_rmsnorm_bwd_dx_block_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_rstd,
    .param .u64 p_dx,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .shared .f32 smem_rnbx[256];
    .reg .pred %p<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<17>;
    .reg .f32 %f<11>;

    mov.u32 %r4, %ctaid.x;         // row
    mov.u32 %r1, %tid.x;           // tid in 0..255
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RNBXB_DONE;

    ld.param.u64 %rd3, [p_cols];
    mul.lo.u64 %rd4, %rd1, %rd3;
    shl.b64 %rd4, %rd4, 2;
    ld.param.u64 %rd5, [p_dy];
    ld.param.u64 %rd6, [p_x];
    ld.param.u64 %rd7, [p_dx];
    ld.param.u64 %rd8, [p_gamma];
    add.u64 %rd5, %rd5, %rd4;
    add.u64 %rd6, %rd6, %rd4;
    add.u64 %rd7, %rd7, %rd4;

    shl.b64 %rd9, %rd1, 2;
    ld.param.u64 %rd10, [p_rstd];
    add.u64 %rd10, %rd10, %rd9;
    ld.global.f32 %f1, [%rd10];    // rstd

    cvt.u64.u32 %rd14, %r1;
    mov.u64 %rd15, smem_rnbx;
    shl.b64 %rd16, %rd14, 2;
    add.u64 %rd16, %rd15, %rd16;

    mov.f32 %f2, 0f00000000;       // local dot
    mov.u64 %rd11, %rd14;
RNBXB_S:
    setp.ge.u64 %p2, %rd11, %rd3;
    @%p2 bra RNBXB_RED;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f3, [%rd13];
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f4, [%rd13];
    add.u64 %rd13, %rd8, %rd12;
    ld.global.f32 %f5, [%rd13];
    mul.f32 %f6, %f3, %f5;
    fma.rn.f32 %f2, %f6, %f4, %f2;
    add.u64 %rd11, %rd11, 256;
    bra RNBXB_S;

RNBXB_RED:
    st.shared.f32 [%rd16], %f2;
    bar.sync 0;
    mov.u32 %r2, 128;
RNBXB_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra RNBXB_BCAST;
    setp.ge.u32 %p3, %r1, %r2;
    @%p3 bra RNBXB_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd13, %r3;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd15, %rd13;
    ld.shared.f32 %f3, [%rd13];
    add.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd16], %f2;
RNBXB_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra RNBXB_TREE;

RNBXB_BCAST:
    ld.shared.f32 %f2, [%rd15];    // dot
    cvt.rn.f32.u64 %f7, %rd3;
    mul.f32 %f8, %f1, %f1;
    mul.f32 %f8, %f8, %f1;
    div.rn.f32 %f8, %f8, %f7;
    mul.f32 %f8, %f8, %f2;         // coeff = (rstd^3 / cols) * dot

    mov.u64 %rd11, %rd14;
RNBXB_W:
    setp.ge.u64 %p2, %rd11, %rd3;
    @%p2 bra RNBXB_DONE;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd13, %rd5, %rd12;
    ld.global.f32 %f3, [%rd13];
    add.u64 %rd13, %rd6, %rd12;
    ld.global.f32 %f4, [%rd13];
    add.u64 %rd13, %rd8, %rd12;
    ld.global.f32 %f5, [%rd13];
    mul.f32 %f9, %f3, %f5;
    mul.f32 %f9, %f9, %f1;
    mul.f32 %f10, %f4, %f8;
    sub.f32 %f9, %f9, %f10;
    add.u64 %rd13, %rd7, %rd12;
    st.global.f32 [%rd13], %f9;
    add.u64 %rd11, %rd11, 256;
    bra RNBXB_W;
RNBXB_DONE:
    ret;
}

.visible .entry ochre_f32_to_bf16_vec4(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_n4
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<11>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n4];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra BF16V4_DONE;

    ld.param.u64 %rd3, [p_src];
    ld.param.u64 %rd4, [p_dst];
    shl.b64 %rd5, %rd1, 4;         // idx * 16 bytes (4 f32)
    shl.b64 %rd6, %rd1, 3;         // idx * 8 bytes (4 bf16)
    add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd4, %rd4, %rd6;

    ld.global.u64 %rd7, [%rd3];
    ld.global.u64 %rd8, [%rd3+8];
    cvt.u32.u64 %r4, %rd7;
    shr.b64 %rd9, %rd7, 32;
    cvt.u32.u64 %r5, %rd9;
    cvt.u32.u64 %r6, %rd8;
    shr.b64 %rd10, %rd8, 32;
    cvt.u32.u64 %r7, %rd10;

    // RNE f32 -> bf16 for r4, r5 -> packed u32 r8
    shr.u32 %r10, %r4, 16;
    and.b32 %r10, %r10, 1;
    add.u32 %r10, %r10, 32767;
    add.u32 %r4, %r4, %r10;
    shr.u32 %r4, %r4, 16;

    shr.u32 %r11, %r5, 16;
    and.b32 %r11, %r11, 1;
    add.u32 %r11, %r11, 32767;
    add.u32 %r5, %r5, %r11;
    and.b32 %r5, %r5, 0xFFFF0000;
    or.b32 %r8, %r4, %r5;

    // RNE f32 -> bf16 for r6, r7 -> packed u32 r9
    shr.u32 %r10, %r6, 16;
    and.b32 %r10, %r10, 1;
    add.u32 %r10, %r10, 32767;
    add.u32 %r6, %r6, %r10;
    shr.u32 %r6, %r6, 16;

    shr.u32 %r11, %r7, 16;
    and.b32 %r11, %r11, 1;
    add.u32 %r11, %r11, 32767;
    add.u32 %r7, %r7, %r11;
    and.b32 %r7, %r7, 0xFFFF0000;
    or.b32 %r9, %r6, %r7;

    cvt.u64.u32 %rd9, %r8;
    cvt.u64.u32 %rd10, %r9;
    shl.b64 %rd10, %rd10, 32;
    or.b64 %rd9, %rd9, %rd10;
    st.global.u64 [%rd4], %rd9;
BF16V4_DONE:
    ret;
}

.visible .entry ochre_row_rmsnorm_bwd_dg_2d_f32(
    .param .u64 p_dy,
    .param .u64 p_x,
    .param .u64 p_rstd,
    .param .u64 p_dg,
    .param .u64 p_rows,
    .param .u64 p_cols
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<15>;
    .reg .f32 %f<7>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;         // col
    ld.param.u64 %rd2, [p_cols];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra RNBG2D_DONE;

    ld.param.u64 %rd3, [p_rows];
    mov.u32 %r4, %ctaid.y;         // row slice id
    mov.u32 %r5, %nctaid.y;        // num row slices
    cvt.u64.u32 %rd9, %r4;         // r = ctaid.y
    cvt.u64.u32 %rd14, %r5;        // row_stride = nctaid.y

    ld.param.u64 %rd4, [p_dy];
    ld.param.u64 %rd5, [p_x];
    ld.param.u64 %rd6, [p_rstd];

    mul.lo.u64 %rd7, %rd9, %rd2;
    add.u64 %rd7, %rd7, %rd1;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd7;

    mul.lo.u64 %rd8, %rd14, %rd2;
    shl.b64 %rd8, %rd8, 2;         // byte stride across row_stride rows

    mov.f32 %f1, 0f00000000;
RNBG2D_LOOP:
    setp.ge.u64 %p2, %rd9, %rd3;
    @%p2 bra RNBG2D_END;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    shl.b64 %rd10, %rd9, 2;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f4, [%rd11];
    mul.f32 %f5, %f3, %f4;
    fma.rn.f32 %f1, %f2, %f5, %f1;
    add.u64 %rd4, %rd4, %rd8;
    add.u64 %rd5, %rd5, %rd8;
    add.u64 %rd9, %rd9, %rd14;
    bra RNBG2D_LOOP;
RNBG2D_END:
    ld.param.u64 %rd12, [p_dg];
    shl.b64 %rd13, %rd1, 2;
    add.u64 %rd12, %rd12, %rd13;
    atom.global.add.f32 %f6, [%rd12], %f1;
RNBG2D_DONE:
    ret;
}

.visible .entry ochre_sdpa_causal_softmax_bf16(
    .param .u64 p_s,
    .param .u64 p_lse,
    .param .u64 p_total_rows,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u32 p_causal,
    .param .u64 p_kv_offset
)
{
    .shared .f32 smem_scsb[256];
    .reg .pred %p<5>;
    .reg .b32 %r<9>;
    .reg .u16 %rs<2>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<10>;

    mov.u32 %r4, %ctaid.x;         // row_idx
    mov.u32 %r1, %tid.x;           // tid in 0..255
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SCSB_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    rem.u64 %rd5, %rd1, %rd3;      // qi = row_idx % q_len

    mov.u64 %rd6, %rd4;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra SCSB_VKV_OK;
    ld.param.u64 %rd7, [p_kv_offset];
    add.u64 %rd7, %rd7, %rd5;
    add.u64 %rd7, %rd7, 1;
    min.u64 %rd6, %rd6, %rd7;
SCSB_VKV_OK:

    mul.lo.u64 %rd8, %rd1, %rd4;
    shl.b64 %rd8, %rd8, 1;         // bf16: 2 bytes/elem
    ld.param.u64 %rd9, [p_s];
    add.u64 %rd9, %rd9, %rd8;      // s_row (bf16)

    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd11, %rd10, 2;
    mov.u64 %rd12, smem_scsb;
    add.u64 %rd12, %rd12, %rd11;

    setp.ne.u64 %p2, %rd6, 0;
    @%p2 bra SCSB_MAX_INIT;
    mov.u16 %rs1, 0;
    mov.u64 %rd13, %rd10;
SCSB_ZERO_ALL:
    setp.ge.u64 %p3, %rd13, %rd4;
    @%p3 bra SCSB_ZERO_LSE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd15, %rd9, %rd14;
    st.global.u16 [%rd15], %rs1;
    add.u64 %rd13, %rd13, 256;
    bra SCSB_ZERO_ALL;
SCSB_ZERO_LSE:
    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra SCSB_DONE;
    ld.param.u64 %rd14, [p_lse];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f2, 0fFF800000;
    st.global.f32 [%rd14], %f2;
    bra SCSB_DONE;

SCSB_MAX_INIT:
    mov.f32 %f1, 0fFF800000;
    mov.u64 %rd13, %rd10;
SCSB_MAX_LOOP:
    setp.ge.u64 %p3, %rd13, %rd6;
    @%p3 bra SCSB_MAX_RED;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd15, %rd9, %rd14;
    ld.global.u16 %rs1, [%rd15];
    cvt.u32.u16 %r6, %rs1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f2, %r6;
    max.f32 %f1, %f1, %f2;
    add.u64 %rd13, %rd13, 256;
    bra SCSB_MAX_LOOP;

SCSB_MAX_RED:
    st.shared.f32 [%rd12], %f1;
    bar.sync 0;
    mov.u32 %r2, 128;
SCSB_MAX_TREE:
    setp.eq.u32 %p3, %r2, 0;
    @%p3 bra SCSB_MAX_BCAST;
    setp.ge.u32 %p4, %r1, %r2;
    @%p4 bra SCSB_MAX_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd14, %r3;
    shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd15, smem_scsb;
    add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f2, [%rd15];
    max.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd12], %f1;
SCSB_MAX_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SCSB_MAX_TREE;

SCSB_MAX_BCAST:
    mov.u64 %rd15, smem_scsb;
    ld.shared.f32 %f1, [%rd15];    // row_max
    bar.sync 0;

    mov.f32 %f3, 0f00000000;       // local sum_exp
    mov.f32 %f4, 0f3FB8AA3B;       // log2(e)
    mov.u64 %rd13, %rd10;
SCSB_EXP_LOOP:
    setp.ge.u64 %p3, %rd13, %rd6;
    @%p3 bra SCSB_EXP_RED;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd15, %rd9, %rd14;
    ld.global.u16 %rs1, [%rd15];
    cvt.u32.u16 %r6, %rs1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f2, %r6;
    sub.f32 %f5, %f2, %f1;
    mul.f32 %f5, %f5, %f4;
    ex2.approx.f32 %f5, %f5;
    add.f32 %f3, %f3, %f5;
    mov.b32 %r6, %f5;
    shr.u32 %r7, %r6, 16;
    and.b32 %r7, %r7, 1;
    add.u32 %r7, %r7, 32767;
    add.u32 %r6, %r6, %r7;
    shr.u32 %r6, %r6, 16;
    cvt.u16.u32 %rs1, %r6;
    st.global.u16 [%rd15], %rs1;
    add.u64 %rd13, %rd13, 256;
    bra SCSB_EXP_LOOP;

SCSB_EXP_RED:
    st.shared.f32 [%rd12], %f3;
    bar.sync 0;
    mov.u32 %r2, 128;
SCSB_EXP_TREE:
    setp.eq.u32 %p3, %r2, 0;
    @%p3 bra SCSB_EXP_BCAST;
    setp.ge.u32 %p4, %r1, %r2;
    @%p4 bra SCSB_EXP_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd14, %r3;
    shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd15, smem_scsb;
    add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f2, [%rd15];
    add.f32 %f3, %f3, %f2;
    st.shared.f32 [%rd12], %f3;
SCSB_EXP_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SCSB_EXP_TREE;

SCSB_EXP_BCAST:
    mov.u64 %rd15, smem_scsb;
    ld.shared.f32 %f3, [%rd15];    // sum_exp
    rcp.rn.f32 %f6, %f3;           // inv_sum

    setp.ne.u32 %p3, %r1, 0;
    @%p3 bra SCSB_NORM_INIT;
    lg2.approx.f32 %f7, %f3;
    mov.f32 %f8, 0f3F317218;       // ln(2)
    fma.rn.f32 %f7, %f7, %f8, %f1; // lse
    ld.param.u64 %rd14, [p_lse];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    st.global.f32 [%rd14], %f7;

SCSB_NORM_INIT:
    mov.u64 %rd13, %rd10;
SCSB_NORM_LOOP:
    setp.ge.u64 %p3, %rd13, %rd4;
    @%p3 bra SCSB_DONE;
    shl.b64 %rd14, %rd13, 1;
    add.u64 %rd15, %rd9, %rd14;
    setp.lt.u64 %p4, %rd13, %rd6;
    @%p4 bra SCSB_NORM_VALID;
    mov.u16 %rs1, 0;
    st.global.u16 [%rd15], %rs1;
    bra SCSB_NORM_NEXT;
SCSB_NORM_VALID:
    ld.global.u16 %rs1, [%rd15];
    cvt.u32.u16 %r6, %rs1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f5, %r6;
    mul.f32 %f5, %f5, %f6;
    mov.b32 %r6, %f5;
    shr.u32 %r7, %r6, 16;
    and.b32 %r7, %r7, 1;
    add.u32 %r7, %r7, 32767;
    add.u32 %r6, %r6, %r7;
    shr.u32 %r6, %r6, 16;
    cvt.u16.u32 %rs1, %r6;
    st.global.u16 [%rd15], %rs1;
SCSB_NORM_NEXT:
    add.u64 %rd13, %rd13, 256;
    bra SCSB_NORM_LOOP;
SCSB_DONE:
    ret;
}

.visible .entry ochre_sdpa_bwd_ds_bf16(
    .param .u64 p_do,
    .param .u64 p_o,
    .param .u64 p_s,
    .param .u64 p_dp,
    .param .u64 p_lse,
    .param .u64 p_total_rows,
    .param .u64 p_q_len,
    .param .u64 p_kv_len,
    .param .u64 p_head_dim,
    .param .u32 p_causal,
    .param .u64 p_kv_offset,
    .param .f32 p_scale
)
{
    .shared .f32 smem_sbdb[256];
    .reg .pred %p<5>;
    .reg .b32 %r<9>;
    .reg .u16 %rs<2>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<13>;

    mov.u32 %r4, %ctaid.x;         // row_idx
    mov.u32 %r1, %tid.x;           // tid in 0..255
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_total_rows];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SBDB_DONE;

    ld.param.u64 %rd3, [p_q_len];
    ld.param.u64 %rd4, [p_kv_len];
    ld.param.u64 %rd5, [p_head_dim];
    rem.u64 %rd6, %rd1, %rd3;

    mov.u64 %rd7, %rd4;
    ld.param.u32 %r5, [p_causal];
    setp.eq.u32 %p2, %r5, 0;
    @%p2 bra SBDB_VKV_OK;
    ld.param.u64 %rd8, [p_kv_offset];
    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd8, %rd8, 1;
    min.u64 %rd7, %rd7, %rd8;
SBDB_VKV_OK:

    mul.lo.u64 %rd9, %rd1, %rd4;
    shl.b64 %rd9, %rd9, 1;         // bf16: 2 bytes/elem
    ld.param.u64 %rd10, [p_s];
    add.u64 %rd10, %rd10, %rd9;    // s_row (bf16)
    ld.param.u64 %rd11, [p_dp];
    add.u64 %rd11, %rd11, %rd9;    // dp_row (bf16)

    cvt.u64.u32 %rd12, %r1;
    shl.b64 %rd13, %rd12, 2;

    ld.param.u64 %rd14, [p_lse];
    shl.b64 %rd15, %rd1, 2;
    add.u64 %rd14, %rd14, %rd15;
    ld.global.f32 %f1, [%rd14];    // lse_i
    setp.eq.u64 %p2, %rd7, 0;
    @%p2 bra SBDB_ZERO_ROW;
    mov.f32 %f2, 0fFC000000;
    setp.le.f32 %p2, %f1, %f2;
    @%p2 bra SBDB_ZERO_ROW;
    bra SBDB_COMPUTE_DI;

SBDB_ZERO_ROW:
    mov.u16 %rs1, 0;
    mov.u64 %rd16, %rd12;
SBDB_ZERO_LOOP:
    setp.ge.u64 %p3, %rd16, %rd4;
    @%p3 bra SBDB_DONE;
    shl.b64 %rd17, %rd16, 1;
    add.u64 %rd18, %rd10, %rd17;
    st.global.u16 [%rd18], %rs1;
    add.u64 %rd18, %rd11, %rd17;
    st.global.u16 [%rd18], %rs1;
    add.u64 %rd16, %rd16, 256;
    bra SBDB_ZERO_LOOP;

SBDB_COMPUTE_DI:
    // D_i = sum_d dO[row, d] * O[row, d] (both f32)
    mul.lo.u64 %rd14, %rd1, %rd5;
    shl.b64 %rd14, %rd14, 2;
    ld.param.u64 %rd15, [p_do];
    add.u64 %rd15, %rd15, %rd14;
    ld.param.u64 %rd19, [p_o];
    add.u64 %rd19, %rd19, %rd14;

    mov.f32 %f3, 0f00000000;
    mov.u64 %rd16, %rd12;
SBDB_DI_LOOP:
    setp.ge.u64 %p3, %rd16, %rd5;
    @%p3 bra SBDB_DI_RED;
    shl.b64 %rd17, %rd16, 2;
    add.u64 %rd18, %rd15, %rd17;
    ld.global.f32 %f4, [%rd18];
    add.u64 %rd18, %rd19, %rd17;
    ld.global.f32 %f5, [%rd18];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u64 %rd16, %rd16, 256;
    bra SBDB_DI_LOOP;

SBDB_DI_RED:
    mov.u64 %rd17, smem_sbdb;
    add.u64 %rd18, %rd17, %rd13;
    st.shared.f32 [%rd18], %f3;
    bar.sync 0;
    mov.u32 %r2, 128;
SBDB_DI_TREE:
    setp.eq.u32 %p3, %r2, 0;
    @%p3 bra SBDB_DI_BCAST;
    setp.ge.u32 %p4, %r1, %r2;
    @%p4 bra SBDB_DI_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd14, %r3;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd17, %rd14;
    ld.shared.f32 %f4, [%rd14];
    add.f32 %f3, %f3, %f4;
    st.shared.f32 [%rd18], %f3;
SBDB_DI_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SBDB_DI_TREE;

SBDB_DI_BCAST:
    ld.shared.f32 %f3, [%rd17];    // D_i
    mov.f32 %f6, 0f3FB8AA3B;       // log2(e)
    ld.param.f32 %f7, [p_scale];

    mov.u64 %rd16, %rd12;
SBDB_MAIN_LOOP:
    setp.ge.u64 %p3, %rd16, %rd4;
    @%p3 bra SBDB_DONE;
    shl.b64 %rd17, %rd16, 1;
    add.u64 %rd18, %rd10, %rd17;
    add.u64 %rd19, %rd11, %rd17;
    setp.lt.u64 %p4, %rd16, %rd7;
    @%p4 bra SBDB_VALID;
    mov.u16 %rs1, 0;
    st.global.u16 [%rd18], %rs1;
    st.global.u16 [%rd19], %rs1;
    bra SBDB_NEXT;
SBDB_VALID:
    ld.global.u16 %rs1, [%rd18];
    cvt.u32.u16 %r6, %rs1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f8, %r6;              // s_ij
    sub.f32 %f9, %f8, %f1;         // s_ij - lse_i
    mul.f32 %f9, %f9, %f6;
    ex2.approx.f32 %f9, %f9;       // p_ij

    // Store p_ij (bf16) into s_row
    mov.b32 %r6, %f9;
    shr.u32 %r7, %r6, 16;
    and.b32 %r7, %r7, 1;
    add.u32 %r7, %r7, 32767;
    add.u32 %r6, %r6, %r7;
    shr.u32 %r6, %r6, 16;
    cvt.u16.u32 %rs1, %r6;
    st.global.u16 [%rd18], %rs1;

    ld.global.u16 %rs1, [%rd19];
    cvt.u32.u16 %r6, %rs1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f10, %r6;             // dP_ij
    sub.f32 %f11, %f10, %f3;       // dP_ij - D_i
    mul.f32 %f12, %f9, %f11;
    mul.f32 %f12, %f12, %f7;       // dS_ij = p_ij * (dP_ij - D_i) * scale

    // Store dS_ij (bf16) into dp_row
    mov.b32 %r6, %f12;
    shr.u32 %r7, %r6, 16;
    and.b32 %r7, %r7, 1;
    add.u32 %r7, %r7, 32767;
    add.u32 %r6, %r6, %r7;
    shr.u32 %r6, %r6, 16;
    cvt.u16.u32 %rs1, %r6;
    st.global.u16 [%rd19], %rs1;
SBDB_NEXT:
    add.u64 %rd16, %rd16, 256;
    bra SBDB_MAIN_LOOP;
SBDB_DONE:
    ret;
}
"#;

fn load_cublas_library() -> Option<Library> {
    #[cfg(target_os = "windows")]
    let candidates = ["cublas64_12.dll", "cublas64_11.dll", "cublas64_10.dll"];
    #[cfg(not(target_os = "windows"))]
    let candidates = ["libcublas.so.12", "libcublas.so.11", "libcublas.so"];

    for name in candidates {
        // SAFETY: Loading standard system cuBLAS library by SONAME.
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Some(lib);
        }
    }
    None
}

fn init_nn_runtime() -> Option<CudaNnRuntime> {
    let driver = get_driver()?;
    let cublas_lib = load_cublas_library()?;

    // SAFETY: Resolving standard CUDA Driver PTX and cuBLAS C ABI symbols.
    unsafe {
        let cublas_create = *cublas_lib
            .get::<FnCublasCreate>(b"cublasCreate_v2\0")
            .ok()?;
        let cublas_destroy = *cublas_lib
            .get::<FnCublasDestroy>(b"cublasDestroy_v2\0")
            .ok()?;
        let cublas_set_math_mode = cublas_lib
            .get::<FnCublasSetMathMode>(b"cublasSetMathMode\0")
            .ok()
            .map(|s| *s);
        let cublas_sgemm = *cublas_lib.get::<FnCublasSgemm>(b"cublasSgemm_v2\0").ok()?;
        let cublas_sgemm_strided_batched = cublas_lib
            .get::<FnCublasSgemmStridedBatched>(b"cublasSgemmStridedBatched\0")
            .ok()
            .map(|s| *s);
        let cublas_gemm_ex = cublas_lib
            .get::<FnCublasGemmEx>(b"cublasGemmEx\0")
            .ok()
            .map(|s| *s);
        let cublas_gemm_strided_batched_ex = cublas_lib
            .get::<FnCublasGemmStridedBatchedEx>(b"cublasGemmStridedBatchedEx\0")
            .ok()
            .map(|s| *s);

        let cu_module_load_data = *driver
            ._cuda_lib
            .get::<FnCuModuleLoadData>(b"cuModuleLoadData\0")
            .ok()?;
        let cu_module_get_function = *driver
            ._cuda_lib
            .get::<FnCuModuleGetFunction>(b"cuModuleGetFunction\0")
            .ok()?;
        let cu_launch_kernel = *driver
            ._cuda_lib
            .get::<FnCuLaunchKernel>(b"cuLaunchKernel\0")
            .ok()?;
        let cu_ctx_synchronize = *driver
            ._cuda_lib
            .get::<FnCuCtxSynchronize>(b"cuCtxSynchronize\0")
            .ok()?;

        let graph_api = (|| -> Option<CudaGraphApi> {
            let cublas_set_stream = *cublas_lib
                .get::<FnCublasSetStream>(b"cublasSetStream_v2\0")
                .ok()?;
            let cu_stream_create = *driver
                ._cuda_lib
                .get::<FnCuStreamCreate>(b"cuStreamCreate\0")
                .ok()?;
            let cu_stream_destroy = *driver
                ._cuda_lib
                .get::<FnCuStreamDestroy>(b"cuStreamDestroy_v2\0")
                .ok()?;
            let cu_stream_begin_capture = *driver
                ._cuda_lib
                .get::<FnCuStreamBeginCapture>(b"cuStreamBeginCapture_v2\0")
                .ok()?;
            let cu_stream_end_capture = *driver
                ._cuda_lib
                .get::<FnCuStreamEndCapture>(b"cuStreamEndCapture\0")
                .ok()?;
            let cu_graph_instantiate_with_flags = driver
                ._cuda_lib
                .get::<FnCuGraphInstantiateWithFlags>(b"cuGraphInstantiateWithFlags\0")
                .ok()
                .map(|s| *s);
            let cu_graph_instantiate_v2 = driver
                ._cuda_lib
                .get::<FnCuGraphInstantiateV2>(b"cuGraphInstantiate_v2\0")
                .ok()
                .map(|s| *s);
            if cu_graph_instantiate_with_flags.is_none() && cu_graph_instantiate_v2.is_none() {
                return None;
            }
            let cu_graph_launch = *driver
                ._cuda_lib
                .get::<FnCuGraphLaunch>(b"cuGraphLaunch\0")
                .ok()?;
            let cu_graph_exec_destroy = *driver
                ._cuda_lib
                .get::<FnCuGraphExecDestroy>(b"cuGraphExecDestroy\0")
                .ok()?;
            let cu_graph_destroy = *driver
                ._cuda_lib
                .get::<FnCuGraphDestroy>(b"cuGraphDestroy\0")
                .ok()?;
            Some(CudaGraphApi {
                cublas_set_stream,
                cu_stream_create,
                cu_stream_destroy,
                cu_stream_begin_capture,
                cu_stream_end_capture,
                cu_graph_instantiate_with_flags,
                cu_graph_instantiate_v2,
                cu_graph_launch,
                cu_graph_exec_destroy,
                cu_graph_destroy,
            })
        })();

        let coop_api = (|| -> Option<CudaCoopApi> {
            let cu_device_get = *driver
                ._cuda_lib
                .get::<FnCuDeviceGet>(b"cuDeviceGet\0")
                .ok()?;
            let cu_device_get_attribute = *driver
                ._cuda_lib
                .get::<FnCuDeviceGetAttribute>(b"cuDeviceGetAttribute\0")
                .ok()?;
            let cu_occupancy_max_active_blocks = *driver
                ._cuda_lib
                .get::<FnCuOccupancyMaxActiveBlocksPerSm>(
                    b"cuOccupancyMaxActiveBlocksPerMultiprocessor\0",
                )
                .ok()?;
            let cu_launch_cooperative_kernel = *driver
                ._cuda_lib
                .get::<FnCuLaunchCooperativeKernel>(b"cuLaunchCooperativeKernel\0")
                .ok()?;
            Some(CudaCoopApi {
                cu_device_get,
                cu_device_get_attribute,
                cu_occupancy_max_active_blocks,
                cu_launch_cooperative_kernel,
            })
        })();

        Some(CudaNnRuntime {
            _cublas_lib: cublas_lib,
            cublas_create,
            cublas_destroy,
            cublas_set_math_mode,
            cublas_sgemm,
            cublas_sgemm_strided_batched,
            cublas_gemm_ex,
            cublas_gemm_strided_batched_ex,
            cu_module_load_data,
            cu_module_get_function,
            cu_launch_kernel,
            cu_ctx_synchronize,
            graph_api,
            coop_api,
            contexts: Mutex::new(HashMap::new()),
        })
    }
}

fn get_nn_runtime() -> Option<&'static CudaNnRuntime> {
    CUDA_NN_RUNTIME.get_or_init(init_nn_runtime).as_ref()
}

fn load_ptx_funcs(rt: &CudaNnRuntime) -> Option<NnPtxFuncs> {
    let ptx_c = CString::new(OCHRE_NN_PTX).ok()?;
    let mut module: CuModule = std::ptr::null_mut();
    // SAFETY: `ptx_c` is null-terminated PTX source and current CUDA context is bound.
    let rc = unsafe { (rt.cu_module_load_data)(&mut module, ptx_c.as_ptr().cast()) };
    if rc != CUDA_SUCCESS || module.is_null() {
        return None;
    }

    let get_fn = |name: &str| -> Option<CuFunction> {
        let cname = CString::new(name).ok()?;
        let mut func: CuFunction = std::ptr::null_mut();
        // SAFETY: `module` is a valid loaded CUmodule on the active context.
        let frc = unsafe { (rt.cu_module_get_function)(&mut func, module, cname.as_ptr()) };
        if frc == CUDA_SUCCESS && !func.is_null() {
            Some(func)
        } else {
            None
        }
    };

    Some(NnPtxFuncs {
        _module: module,
        gelu: get_fn("ochre_gelu_f32")?,
        gelu_bwd: get_fn("ochre_gelu_bwd_f32")?,
        silu: get_fn("ochre_silu_f32")?,
        silu_bwd: get_fn("ochre_silu_bwd_f32")?,
        row_layernorm: get_fn("ochre_row_layernorm_f32")?,
        row_rmsnorm: get_fn("ochre_row_rmsnorm_f32")?,
        causal_mask: get_fn("ochre_causal_mask_f32")?,
        cross_entropy_grad: get_fn("ochre_cross_entropy_grad_f32")?,
        adamw_step: get_fn("ochre_adamw_step_f32")?,
        im2col: get_fn("ochre_im2col_f32")?,
        col2im: get_fn("ochre_col2im_f32")?,
        im2col_3d: get_fn("ochre_im2col_3d_f32")?,
        col2im_3d: get_fn("ochre_col2im_3d_f32")?,
        nhwc_to_nchw_bias_3d: get_fn("ochre_nhwc_to_nchw_bias_3d_f32")?,
        nchw_to_nhwc_3d: get_fn("ochre_nchw_to_nhwc_3d_f32")?,
        max_pool2d: get_fn("ochre_max_pool2d_f32")?,
        avg_pool2d: get_fn("ochre_avg_pool2d_f32")?,
        fill_f32: get_fn("ochre_fill_f32")?,
        copy_f32: get_fn("ochre_copy_f32")?,
        add_inplace_f32: get_fn("ochre_add_inplace_f32")?,
        mul_f32: get_fn("ochre_mul_f32")?,
        f32_to_bf16: get_fn("ochre_f32_to_bf16")?,
        gather_rows_f32: get_fn("ochre_gather_rows_f32")?,
        gather_u64: get_fn("ochre_gather_u64")?,
        add_bias_row_f32: get_fn("ochre_add_bias_row_f32")?,
        sum_rows_f32: get_fn("ochre_sum_rows_f32")?,
        act_fwd_f32: get_fn("ochre_act_fwd_f32")?,
        act_bwd_f32: get_fn("ochre_act_bwd_f32")?,
        mse_grad_f32: get_fn("ochre_mse_grad_f32")?,
        reduce_sum_add_f32: get_fn("ochre_reduce_sum_add_f32")?,
        reduce_sum_sq_add_f32: get_fn("ochre_reduce_sum_sq_add_f32")?,
        clip_scale_f32: get_fn("ochre_clip_scale_f32")?,
        sgd_step_f32: get_fn("ochre_sgd_step_f32")?,
        adam_step_f32: get_fn("ochre_adam_step_f32")?,
        nhwc_to_nchw_bias_f32: get_fn("ochre_nhwc_to_nchw_bias_f32")?,
        nchw_to_nhwc_f32: get_fn("ochre_nchw_to_nhwc_f32")?,
        sum_nchw_channel_f32: get_fn("ochre_sum_nchw_channel_f32")?,
        bn2d_fwd_train_f32: get_fn("ochre_bn2d_fwd_train_f32")?,
        bn2d_fwd_eval_f32: get_fn("ochre_bn2d_fwd_eval_f32")?,
        bn2d_bwd_f32: get_fn("ochre_bn2d_bwd_f32")?,
        max_pool2d_bwd_f32: get_fn("ochre_max_pool2d_bwd_f32")?,
        global_avg_pool2d_fwd_f32: get_fn("ochre_global_avg_pool2d_fwd_f32")?,
        global_avg_pool2d_bwd_f32: get_fn("ochre_global_avg_pool2d_bwd_f32")?,
        row_layernorm_bwd_dx_f32: get_fn("ochre_row_layernorm_bwd_dx_f32")?,
        row_layernorm_bwd_dgb_f32: get_fn("ochre_row_layernorm_bwd_dgb_f32")?,
        row_rmsnorm_bwd_dx_f32: get_fn("ochre_row_rmsnorm_bwd_dx_f32")?,
        row_rmsnorm_bwd_dg_f32: get_fn("ochre_row_rmsnorm_bwd_dg_f32")?,
        dropout_fwd_f32: get_fn("ochre_dropout_fwd_f32")?,
        rnn_step_fwd_f32: get_fn("ochre_rnn_step_fwd_f32")?,
        rnn_step_bwd_f32: get_fn("ochre_rnn_step_bwd_f32")?,
        gru_step_fwd_f32: get_fn("ochre_gru_step_fwd_f32")?,
        gru_step_bwd_f32: get_fn("ochre_gru_step_bwd_f32")?,
        lstm_step_fwd_f32: get_fn("ochre_lstm_step_fwd_f32")?,
        lstm_step_bwd_f32: get_fn("ochre_lstm_step_bwd_f32")?,
        transpose_2d_f32: get_fn("ochre_transpose_2d_f32")?,
        rnn_seq_fwd_f32: get_fn("ochre_rnn_seq_fwd_f32")?,
        rnn_seq_bwd_f32: get_fn("ochre_rnn_seq_bwd_f32")?,
        gru_seq_fwd_f32: get_fn("ochre_gru_seq_fwd_f32")?,
        gru_seq_bwd_f32: get_fn("ochre_gru_seq_bwd_f32")?,
        lstm_seq_fwd_f32: get_fn("ochre_lstm_seq_fwd_f32")?,
        lstm_seq_bwd_f32: get_fn("ochre_lstm_seq_bwd_f32")?,
        gru_coop_fwd_f32: get_fn("ochre_gru_coop_fwd_f32")?,
        lstm_coop_fwd_f32: get_fn("ochre_lstm_coop_fwd_f32")?,
        rope_fwd_bwd_f32: get_fn("ochre_rope_fwd_bwd_f32")?,
        swiglu_fwd_f32: get_fn("ochre_swiglu_fwd_f32")?,
        swiglu_bwd_f32: get_fn("ochre_swiglu_bwd_f32")?,
        flash_sdpa_fwd_f32: get_fn("ochre_flash_sdpa_fwd_f32")?,
        flash_sdpa_bwd_dq_f32: get_fn("ochre_flash_sdpa_bwd_dq_f32")?,
        flash_sdpa_bwd_dkv_f32: get_fn("ochre_flash_sdpa_bwd_dkv_f32")?,
        sdpa_causal_softmax_f32: get_fn("ochre_sdpa_causal_softmax_f32")?,
        sdpa_bwd_ds_f32: get_fn("ochre_sdpa_bwd_ds_f32")?,
        embedding_scatter_add_f32: get_fn("ochre_embedding_scatter_add_f32")?,
        bshd_to_bhsd_f32: get_fn("ochre_bshd_to_bhsd_f32")?,
        bhsd_to_bshd_f32: get_fn("ochre_bhsd_to_bshd_f32")?,
        quant_matvec_bf16: get_fn("ochre_quant_matvec_bf16")?,
        quant_matvec_f16: get_fn("ochre_quant_matvec_f16")?,
        quant_matvec_q8_0: get_fn("ochre_quant_matvec_q8_0")?,
        quant_matvec_q4_0: get_fn("ochre_quant_matvec_q4_0")?,
        f32_to_f16: get_fn("ochre_f32_to_f16")?,
        quant_matvec_nf4: get_fn("ochre_quant_matvec_nf4")?,
        quant_matvec_q4_k: get_fn("ochre_quant_matvec_q4_k")?,
        quant_dequant_nf4: get_fn("ochre_quant_dequant_nf4_to_f32")?,
        quant_dequant_q4_0: get_fn("ochre_quant_dequant_q4_0_to_f32")?,
        quant_dequant_q8_0: get_fn("ochre_quant_dequant_q8_0_to_f32")?,
        quant_dequant_bf16: get_fn("ochre_quant_dequant_bf16_to_f32")?,
        quant_dequant_f16: get_fn("ochre_quant_dequant_f16_to_f32")?,
        quant_dequant_q4_k: get_fn("ochre_quant_dequant_q4_k_to_f32")?,
        adamw8bit_step: get_fn("ochre_adamw8bit_step_f32")?,
        embedding_bag_fwd_f32: get_fn("ochre_embedding_bag_fwd_f32")?,
        embedding_bag_bwd_f32: get_fn("ochre_embedding_bag_bwd_f32")?,
        routed_linear_fwd_f32: get_fn("ochre_routed_linear_fwd_f32")?,
        routed_linear_bwd_dx_f32: get_fn("ochre_routed_linear_bwd_dx_f32")?,
        routed_linear_bwd_dw_f32: get_fn("ochre_routed_linear_bwd_dw_f32")?,
        routed_linear_bwd_db_f32: get_fn("ochre_routed_linear_bwd_db_f32")?,
        bce_with_logits_grad_f32: get_fn("ochre_bce_with_logits_grad_f32")?,
        muon_momentum_f32: get_fn("ochre_muon_momentum_f32")?,
        muon_norm_scale_f32: get_fn("ochre_muon_norm_scale_f32")?,
        muon_poly_b_f32: get_fn("ochre_muon_poly_b_f32")?,
        muon_apply_f32: get_fn("ochre_muon_apply_f32")?,
        cross_entropy_grad_block: get_fn("ochre_cross_entropy_grad_block_f32")?,
        row_rmsnorm_block: get_fn("ochre_row_rmsnorm_block_f32")?,
        row_rmsnorm_bwd_dx_block: get_fn("ochre_row_rmsnorm_bwd_dx_block_f32")?,
        f32_to_bf16_vec4: get_fn("ochre_f32_to_bf16_vec4")?,
        row_rmsnorm_bwd_dg_2d: get_fn("ochre_row_rmsnorm_bwd_dg_2d_f32")?,
        sdpa_causal_softmax_bf16: get_fn("ochre_sdpa_causal_softmax_bf16")?,
        sdpa_bwd_ds_bf16: get_fn("ochre_sdpa_bwd_ds_bf16")?,
    })
}

fn get_nn_ctx_mutex(
    driver: &CudaDriver,
    rt: &CudaNnRuntime,
    gpu_id: usize,
) -> Option<&'static Mutex<CudaNnCtxState>> {
    let ctx_arc = driver.get_device_ctx(gpu_id).ok()?;
    let cu_ctx = {
        let guard = ctx_arc.lock().ok()?;
        guard.ctx
    };

    let mut map = rt.contexts.lock().ok()?;
    let key = cu_ctx as usize;
    if let std::collections::hash_map::Entry::Vacant(e) = map.entry(key) {
        // SAFETY: Bind `cu_ctx` before creating cuBLAS handle and loading PTX module.
        let set_rc = unsafe { (driver.cu_ctx_set_current)(cu_ctx) };
        if set_rc != CUDA_SUCCESS {
            return None;
        }
        let mut handle: CublasHandle = std::ptr::null_mut();
        // SAFETY: Initializes cuBLAS handle on bound context.
        let blas_rc = unsafe { (rt.cublas_create)(&mut handle) };
        if blas_rc != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return None;
        }
        // Enable TF32 Tensor Core acceleration for cublasSgemm / cublasSgemmStridedBatched on Ampere/Hopper
        if let Some(set_math_mode) = rt.cublas_set_math_mode {
            // SAFETY: Valid cuBLAS handle on bound context; pre-Ampere GPUs safely ignore TF32 mode.
            let _ = unsafe { set_math_mode(handle, CUBLAS_TF32_TENSOR_OP_MATH) };
        }
        let ptx = load_ptx_funcs(rt);
        crate::backends::cuda_rnn_ptx::preload_for_ctx(
            key,
            rt.cu_module_load_data,
            rt.cu_module_get_function,
        );
        let vram_info = driver.query_vram_info();
        let env_mb = std::env::var("OCHREML_VRAM_CACHE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let weight_cache_max_bytes = compute_vram_weight_cache_limit(vram_info, env_mb);
        let mut pool = VramPool::new(driver, cu_ctx);
        if let Some((_free, total)) = vram_info {
            pool.max_cached_bytes =
                (total / 8).clamp(VRAM_POOL_MAX_CACHED_BYTES, 2 * 1024 * 1024 * 1024);
        }
        let state = CudaNnCtxState {
            handle,
            cublas_destroy: rt.cublas_destroy,
            workspace: CudaNnWorkspace::new(driver, cu_ctx),
            vram_pool: Arc::new(Mutex::new(pool)),
            weight_cache: HashMap::new(),
            weight_cache_bytes: 0,
            weight_cache_max_bytes,
            nf4_lut_buf: None,
            ptx,
            capture_stream: std::ptr::null_mut(),
            cu_stream_destroy: rt.graph_api.map(|g| g.cu_stream_destroy),
        };
        e.insert(Box::new(Mutex::new(state)));
    }
    let boxed = map.get(&key)?;
    // SAFETY: Entries in `rt.contexts` live for `'static` and are never removed.
    Some(unsafe { &*(boxed.as_ref() as *const Mutex<CudaNnCtxState>) })
}

fn with_nn_ctx<R>(
    gpu_id: usize,
    f: impl FnOnce(&CudaDriver, &CudaNnRuntime, &mut CudaNnCtxState) -> OchreResult<R>,
) -> Option<OchreResult<R>> {
    let driver = get_driver()?;
    let rt = get_nn_runtime()?;
    let ctx_mutex = get_nn_ctx_mutex(driver, rt, gpu_id)?;

    let mut state = ctx_mutex.lock().ok()?;
    // SAFETY: Bind CUDA context for this calling thread.
    let rc = unsafe { (driver.cu_ctx_set_current)(state.workspace.ctx) };
    if rc != CUDA_SUCCESS {
        return Some(Err(OchreError::DeviceError(format!(
            "CUDA cuCtxSetCurrent failed with code {rc} ( >_< )"
        ))));
    }
    Some(f(driver, rt, &mut state))
}

#[inline]
fn htod_bytes(driver: &CudaDriver, dst: CuDevicePtr, src: &[u8]) -> OchreResult<()> {
    if !src.is_empty() {
        // SAFETY: `dst` is a valid CUDA device pointer with at least `src.len()` bytes.
        let rc = unsafe { (driver.cu_memcpy_htod)(dst, src.as_ptr().cast(), src.len()) };
        if rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA NN cuMemcpyHtoD failed with code {rc} (´；ω；`)"
            )));
        }
    }
    Ok(())
}

#[inline]
fn dtoh_bytes(driver: &CudaDriver, dst: &mut [u8], src: CuDevicePtr) -> OchreResult<()> {
    if !dst.is_empty() {
        // SAFETY: `src` is a valid CUDA device pointer and `dst` has `dst.len()` capacity.
        let rc = unsafe { (driver.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) };
        if rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA NN cuMemcpyDtoH failed with code {rc} (´；ω；`)"
            )));
        }
    }
    Ok(())
}

#[inline]
fn htod_f32(driver: &CudaDriver, dst: CuDevicePtr, src: &[f32]) -> OchreResult<()> {
    // SAFETY: `f32` has no padding and valid byte representation for device transfer.
    let bytes = unsafe {
        std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
    };
    htod_bytes(driver, dst, bytes)
}

#[inline]
fn dtoh_f32(driver: &CudaDriver, dst: &mut [f32], src: CuDevicePtr) -> OchreResult<()> {
    // SAFETY: `dst` is a valid mutable `f32` slice of `dst.len() * 4` bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(dst))
    };
    dtoh_bytes(driver, bytes, src)
}

fn check_cublas(status: CublasStatus, op: &str) -> OchreResult<()> {
    if status != CUBLAS_STATUS_SUCCESS {
        return Err(OchreError::DeviceError(format!(
            "cuBLAS {op} failed with status {status} (´；ω；`)"
        )));
    }
    Ok(())
}

fn launch_1d(
    rt: &CudaNnRuntime,
    func: CuFunction,
    total_threads: usize,
    block_x: u32,
    params: &mut [*mut c_void],
) -> OchreResult<()> {
    if total_threads == 0 {
        return Ok(());
    }
    let grid_x = ((total_threads as u64).div_ceil(block_x as u64)).min(u32::MAX as u64) as u32;
    // SAFETY: Caller supplies kernel parameters matching `func`'s PTX signature.
    let rc = unsafe {
        (rt.cu_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            block_x,
            1,
            1,
            0,
            std::ptr::null_mut(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != CUDA_SUCCESS {
        return Err(OchreError::DeviceError(format!(
            "CUDA cuLaunchKernel failed with code {rc} ( >_< )"
        )));
    }
    // SAFETY: Synchronize default stream on bound context before host readback.
    let sync_rc = unsafe { (rt.cu_ctx_synchronize)() };
    if sync_rc != CUDA_SUCCESS {
        return Err(OchreError::DeviceError(format!(
            "CUDA cuCtxSynchronize failed with code {sync_rc} ( >_< )"
        )));
    }
    Ok(())
}

/// N7: CUDA cuBLAS SGEMM (`C = alpha * op(A) * op(B) + beta * C`).
#[allow(clippy::too_many_arguments)]
pub fn cuda_sgemm_f32(
    gpu_id: usize,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    beta: f32,
) -> Option<OchreResult<()>> {
    if m.saturating_mul(n).saturating_mul(k) < MIN_CUDA_GEMM_OPS || m == 0 || n == 0 || k == 0 {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let a_elems = m * k;
        let b_elems = k * n;
        let c_elems = m * n;
        let off_a = 0usize;
        let off_b = align256(a_elems * 4);
        let off_c = off_b + align256(b_elems * 4);
        let total_bytes = off_c + align256(c_elems * 4);

        let base = state.workspace.ensure_bytes(driver, total_bytes)?;
        let d_a = base + off_a as u64;
        let d_b = base + off_b as u64;
        let d_c = base + off_c as u64;

        htod_f32(driver, d_a, &a[..a_elems])?;
        htod_f32(driver, d_b, &b[..b_elems])?;
        if beta != 0.0 {
            htod_f32(driver, d_c, &c[..c_elems])?;
        }

        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };

        // SAFETY: All device pointers lie within persistent workspace on the bound context.
        let status = unsafe {
            (rt.cublas_sgemm)(
                state.handle,
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b,
                ldb,
                d_a,
                lda,
                &beta,
                d_c,
                n as i32,
            )
        };
        check_cublas(status, "cublasSgemm_v2")?;
        dtoh_f32(driver, &mut c[..c_elems], d_c)?;
        Ok(())
    })
}

/// N7: CUDA `cublasSgemmStridedBatched` for batched f32 matmul.
#[allow(clippy::too_many_arguments)]
pub fn cuda_batched_matmul_f32(
    gpu_id: usize,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    trans_a: bool,
    trans_b: bool,
) -> Option<OchreResult<Vec<f32>>> {
    if batch == 0
        || m == 0
        || n == 0
        || k == 0
        || batch.saturating_mul(m).saturating_mul(n).saturating_mul(k) < MIN_CUDA_GEMM_OPS
    {
        return None;
    }
    if batch == 1 {
        let mut out = vec![0.0f32; m * n];
        let res = cuda_sgemm_f32(gpu_id, m, n, k, a, b, &mut out, trans_a, trans_b, 1.0, 0.0)?;
        return Some(res.map(|()| out));
    }

    with_nn_ctx(gpu_id, |driver, rt, state| {
        let strided_fn = rt.cublas_sgemm_strided_batched.ok_or_else(|| {
            OchreError::DeviceError("cublasSgemmStridedBatched not available ( >_< )".to_string())
        })?;
        let stride_a = m * k;
        let stride_b = k * n;
        let stride_c = m * n;
        let a_elems = batch * stride_a;
        let b_elems = batch * stride_b;
        let c_elems = batch * stride_c;

        let off_a = 0usize;
        let off_b = align256(a_elems * 4);
        let off_c = off_b + align256(b_elems * 4);
        let total_bytes = off_c + align256(c_elems * 4);

        let base = state.workspace.ensure_bytes(driver, total_bytes)?;
        let d_a = base + off_a as u64;
        let d_b = base + off_b as u64;
        let d_c = base + off_c as u64;

        htod_f32(driver, d_a, &a[..a_elems])?;
        htod_f32(driver, d_b, &b[..b_elems])?;

        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };
        let alpha = 1.0f32;
        let beta = 0.0f32;

        // SAFETY: Strided batched buffers fit inside `state.workspace`.
        let status = unsafe {
            strided_fn(
                state.handle,
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b,
                ldb,
                stride_b as i64,
                d_a,
                lda,
                stride_a as i64,
                &beta,
                d_c,
                n as i32,
                stride_c as i64,
                batch as i32,
            )
        };
        check_cublas(status, "cublasSgemmStridedBatched")?;
        let mut out = vec![0.0f32; c_elems];
        dtoh_f32(driver, &mut out, d_c)?;
        Ok(out)
    })
}

/// Tensor-Core `cublasGemmEx` supporting `DType::BF16`, `DType::F16`, and `DType::F32`
/// with `CUBLAS_COMPUTE_32F` accumulation into `Vec<f32>`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gemm_ex(
    gpu_id: usize,
    m: usize,
    n: usize,
    k: usize,
    a_bytes: &[u8],
    b_bytes: &[u8],
    dtype: DType,
    trans_a: bool,
    trans_b: bool,
) -> Option<OchreResult<Vec<f32>>> {
    if m.saturating_mul(n).saturating_mul(k) < MIN_CUDA_GEMM_OPS || m == 0 || n == 0 || k == 0 {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let gemm_ex = rt.cublas_gemm_ex.ok_or_else(|| {
            OchreError::DeviceError("cublasGemmEx not available ( >_< )".to_string())
        })?;
        let elem_sz = dtype.size_bytes();
        let req_a = m * k * elem_sz;
        let req_b = k * n * elem_sz;
        if a_bytes.len() < req_a || b_bytes.len() < req_b {
            return Err(OchreError::InvalidParameter(
                "cuda_gemm_ex input byte slice too small ( >_< )".to_string(),
            ));
        }

        let cuda_ty = match dtype {
            DType::F32 => CUDA_R_32F,
            DType::BF16 => CUDA_R_16BF,
            DType::F16 => CUDA_R_16F,
        };
        let off_a = 0usize;
        let off_b = align256(req_a);
        let off_c = off_b + align256(req_b);
        let total_bytes = off_c + align256(m * n * 4);

        let base = state.workspace.ensure_bytes(driver, total_bytes)?;
        let d_a = base + off_a as u64;
        let d_b = base + off_b as u64;
        let d_c = base + off_c as u64;

        htod_bytes(driver, d_a, &a_bytes[..req_a])?;
        htod_bytes(driver, d_b, &b_bytes[..req_b])?;

        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };
        let alpha = 1.0f32;
        let beta = 0.0f32;

        // SAFETY: `d_a`, `d_b`, `d_c` are properly aligned inside persistent VRAM workspace.
        let status = unsafe {
            gemm_ex(
                state.handle,
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b,
                cuda_ty,
                ldb,
                d_a,
                cuda_ty,
                lda,
                &beta,
                d_c,
                CUDA_R_32F,
                n as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        check_cublas(status, "cublasGemmEx")?;
        let mut out = vec![0.0f32; m * n];
        dtoh_f32(driver, &mut out, d_c)?;
        Ok(out)
    })
}

/// N8: CUDA GELU forward.
pub fn cuda_gelu_f32(gpu_id: usize, x: &[f32]) -> Option<OchreResult<Vec<f32>>> {
    if x.len() < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .gelu;
        let n = x.len();
        let off_out = align256(n * 4);
        let base = state
            .workspace
            .ensure_bytes(driver, off_out + align256(n * 4))?;
        let mut d_x = base;
        let mut d_out = base + off_out as u64;
        let mut n_u64 = n as u64;
        htod_f32(driver, d_x, x)?;
        let mut params: [*mut c_void; 3] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, n, 256, &mut params)?;
        let mut out = vec![0.0f32; n];
        dtoh_f32(driver, &mut out, d_out)?;
        Ok(out)
    })
}

/// N8: CUDA GELU backward.
pub fn cuda_gelu_bwd_f32(gpu_id: usize, dy: &[f32], x: &[f32]) -> Option<OchreResult<Vec<f32>>> {
    if x.len() < MIN_CUDA_NN_ELEMENTS || dy.len() != x.len() {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .gelu_bwd;
        let n = x.len();
        let stride = align256(n * 4);
        let base = state.workspace.ensure_bytes(driver, stride * 3)?;
        let mut d_dy = base;
        let mut d_x = base + stride as u64;
        let mut d_dx = base + (stride * 2) as u64;
        let mut n_u64 = n as u64;
        htod_f32(driver, d_dy, dy)?;
        htod_f32(driver, d_x, x)?;
        let mut params: [*mut c_void; 4] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_dx as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, n, 256, &mut params)?;
        let mut out = vec![0.0f32; n];
        dtoh_f32(driver, &mut out, d_dx)?;
        Ok(out)
    })
}

/// N8: CUDA SiLU forward.
pub fn cuda_silu_f32(gpu_id: usize, x: &[f32]) -> Option<OchreResult<Vec<f32>>> {
    if x.len() < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .silu;
        let n = x.len();
        let stride = align256(n * 4);
        let base = state.workspace.ensure_bytes(driver, stride * 2)?;
        let mut d_x = base;
        let mut d_out = base + stride as u64;
        let mut n_u64 = n as u64;
        htod_f32(driver, d_x, x)?;
        let mut params: [*mut c_void; 3] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, n, 256, &mut params)?;
        let mut out = vec![0.0f32; n];
        dtoh_f32(driver, &mut out, d_out)?;
        Ok(out)
    })
}

/// N8: CUDA SiLU backward.
pub fn cuda_silu_bwd_f32(gpu_id: usize, dy: &[f32], x: &[f32]) -> Option<OchreResult<Vec<f32>>> {
    if x.len() < MIN_CUDA_NN_ELEMENTS || dy.len() != x.len() {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .silu_bwd;
        let n = x.len();
        let stride = align256(n * 4);
        let base = state.workspace.ensure_bytes(driver, stride * 3)?;
        let mut d_dy = base;
        let mut d_x = base + stride as u64;
        let mut d_dx = base + (stride * 2) as u64;
        let mut n_u64 = n as u64;
        htod_f32(driver, d_dy, dy)?;
        htod_f32(driver, d_x, x)?;
        let mut params: [*mut c_void; 4] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_dx as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, n, 256, &mut params)?;
        let mut out = vec![0.0f32; n];
        dtoh_f32(driver, &mut out, d_dx)?;
        Ok(out)
    })
}

/// N8: CUDA row LayerNorm forward.
#[allow(clippy::type_complexity)]
pub fn cuda_row_layernorm_f32(
    gpu_id: usize,
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
    if rows * cols < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .row_layernorm;
        let off_x = 0usize;
        let off_g = off_x + align256(x.len() * 4);
        let off_b = off_g + align256(cols * 4);
        let off_out = off_b + align256(cols * 4);
        let off_mean = off_out + align256(x.len() * 4);
        let off_rstd = off_mean + align256(rows * 4);
        let total = off_rstd + align256(rows * 4);

        let base = state.workspace.ensure_bytes(driver, total)?;
        let mut d_x = base + off_x as u64;
        let mut d_g = base + off_g as u64;
        let mut d_b = base + off_b as u64;
        let mut d_out = base + off_out as u64;
        let mut d_mean = base + off_mean as u64;
        let mut d_rstd = base + off_rstd as u64;

        htod_f32(driver, d_x, x)?;
        if let Some(g) = gamma {
            htod_f32(driver, d_g, g)?;
        }
        if let Some(b) = beta {
            htod_f32(driver, d_b, b)?;
        }

        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut has_g: u32 = u32::from(gamma.is_some());
        let mut has_b: u32 = u32::from(beta.is_some());
        let mut eps_f32 = eps;
        let mut params: [*mut c_void; 11] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_g as *mut CuDevicePtr).cast(),
            (&mut d_b as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_mean as *mut CuDevicePtr).cast(),
            (&mut d_rstd as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
            (&mut has_g as *mut u32).cast(),
            (&mut has_b as *mut u32).cast(),
            (&mut eps_f32 as *mut f32).cast(),
        ];
        launch_1d(rt, func, rows, 128, &mut params)?;

        let mut out = vec![0.0f32; x.len()];
        let mut mean = vec![0.0f32; rows];
        let mut rstd = vec![0.0f32; rows];
        dtoh_f32(driver, &mut out, d_out)?;
        dtoh_f32(driver, &mut mean, d_mean)?;
        dtoh_f32(driver, &mut rstd, d_rstd)?;
        Ok((out, mean, rstd))
    })
}

/// N8: CUDA row RMSNorm forward.
pub fn cuda_row_rmsnorm_f32(
    gpu_id: usize,
    x: &[f32],
    gamma: Option<&[f32]>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>)>> {
    if rows * cols < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .row_rmsnorm;
        let off_x = 0usize;
        let off_g = off_x + align256(x.len() * 4);
        let off_out = off_g + align256(cols * 4);
        let off_rstd = off_out + align256(x.len() * 4);
        let total = off_rstd + align256(rows * 4);

        let base = state.workspace.ensure_bytes(driver, total)?;
        let mut d_x = base + off_x as u64;
        let mut d_g = base + off_g as u64;
        let mut d_out = base + off_out as u64;
        let mut d_rstd = base + off_rstd as u64;

        htod_f32(driver, d_x, x)?;
        if let Some(g) = gamma {
            htod_f32(driver, d_g, g)?;
        }

        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut has_g: u32 = u32::from(gamma.is_some());
        let mut eps_f32 = eps;
        let mut params: [*mut c_void; 8] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_g as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_rstd as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
            (&mut has_g as *mut u32).cast(),
            (&mut eps_f32 as *mut f32).cast(),
        ];
        launch_1d(rt, func, rows, 128, &mut params)?;

        let mut out = vec![0.0f32; x.len()];
        let mut rstd = vec![0.0f32; rows];
        dtoh_f32(driver, &mut out, d_out)?;
        dtoh_f32(driver, &mut rstd, d_rstd)?;
        Ok((out, rstd))
    })
}

/// N8: CUDA causal mask in-place.
pub fn cuda_causal_mask_f32(
    gpu_id: usize,
    scores: &mut [f32],
    batch_heads: usize,
    q_len: usize,
    k_len: usize,
    offset: usize,
) -> Option<OchreResult<()>> {
    let total = batch_heads * q_len * k_len;
    if total < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .causal_mask;
        let mut d_scores = state.workspace.ensure_bytes(driver, total * 4)?;
        htod_f32(driver, d_scores, scores)?;
        let mut total_u64 = total as u64;
        let mut q_u64 = q_len as u64;
        let mut k_u64 = k_len as u64;
        let mut off_u64 = offset as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut d_scores as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut q_u64 as *mut u64).cast(),
            (&mut k_u64 as *mut u64).cast(),
            (&mut off_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, total, 256, &mut params)?;
        dtoh_f32(driver, scores, d_scores)?;
        Ok(())
    })
}

/// N9: CUDA fused cross-entropy + gradient kernel.
pub fn cuda_cross_entropy_grad_f32(
    gpu_id: usize,
    logits: &[f32],
    targets: &[usize],
    rows: usize,
    cols: usize,
    label_smoothing: f32,
    ignore_index: Option<usize>,
) -> Option<OchreResult<(f32, Vec<f32>)>> {
    if rows * cols < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    let valid_count = targets.iter().filter(|&&t| Some(t) != ignore_index).count();
    if valid_count == 0 {
        return Some(Ok((0.0, vec![0.0; rows * cols])));
    }
    let targets_u64: Vec<u64> = targets.iter().map(|&t| t as u64).collect();
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .cross_entropy_grad;
        let off_logits = 0usize;
        let off_targets = off_logits + align256(logits.len() * 4);
        let off_dlogits = off_targets + align256(targets_u64.len() * 8);
        let off_losses = off_dlogits + align256(logits.len() * 4);
        let total_bytes = off_losses + align256(rows * 4);

        let base = state.workspace.ensure_bytes(driver, total_bytes)?;
        let mut d_logits = base + off_logits as u64;
        let mut d_targets = base + off_targets as u64;
        let mut d_dlogits = base + off_dlogits as u64;
        let mut d_losses = base + off_losses as u64;

        htod_f32(driver, d_logits, logits)?;
        // SAFETY: `targets_u64` is a valid contiguous `u64` slice.
        let t_bytes = unsafe {
            std::slice::from_raw_parts(
                targets_u64.as_ptr().cast::<u8>(),
                std::mem::size_of_val(targets_u64.as_slice()),
            )
        };
        htod_bytes(driver, d_targets, t_bytes)?;

        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut ls = label_smoothing;
        let mut ign_u64 = ignore_index.unwrap_or(usize::MAX) as u64;
        let mut has_ign = u32::from(ignore_index.is_some());
        let mut inv_valid = 1.0f32 / (valid_count as f32);

        let mut params: [*mut c_void; 10] = [
            (&mut d_logits as *mut CuDevicePtr).cast(),
            (&mut d_targets as *mut CuDevicePtr).cast(),
            (&mut d_dlogits as *mut CuDevicePtr).cast(),
            (&mut d_losses as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
            (&mut ls as *mut f32).cast(),
            (&mut ign_u64 as *mut u64).cast(),
            (&mut has_ign as *mut u32).cast(),
            (&mut inv_valid as *mut f32).cast(),
        ];
        launch_1d(rt, func, rows, 128, &mut params)?;

        let mut d_grad = vec![0.0f32; logits.len()];
        let mut losses = vec![0.0f32; rows];
        dtoh_f32(driver, &mut d_grad, d_dlogits)?;
        dtoh_f32(driver, &mut losses, d_losses)?;
        let sum_loss: f64 = losses.iter().map(|&v| v as f64).sum();
        let mean_loss = (sum_loss / valid_count as f64) as f32;
        Ok((mean_loss, d_grad))
    })
}

/// N9: CUDA fused AdamW step.
#[allow(clippy::too_many_arguments)]
pub fn cuda_adamw_step_f32(
    gpu_id: usize,
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: usize,
) -> Option<OchreResult<()>> {
    if param.len() < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .adamw_step;
        let n = param.len();
        let stride = align256(n * 4);
        let base = state.workspace.ensure_bytes(driver, stride * 4)?;
        let mut d_p = base;
        let mut d_g = base + stride as u64;
        let mut d_m = base + (stride * 2) as u64;
        let mut d_v = base + (stride * 3) as u64;

        htod_f32(driver, d_p, param)?;
        htod_f32(driver, d_g, grad)?;
        htod_f32(driver, d_m, m)?;
        htod_f32(driver, d_v, v)?;

        let inv_bc1 = (1.0 / (1.0 - (beta1 as f64).powi(step as i32))) as f32;
        let inv_bc2 = (1.0 / (1.0 - (beta2 as f64).powi(step as i32))) as f32;
        let mut n_u64 = n as u64;
        let mut lr_v = lr;
        let mut b1_v = beta1;
        let mut b2_v = beta2;
        let mut eps_v = eps;
        let mut wd_v = weight_decay;
        let mut ib1_v = inv_bc1;
        let mut ib2_v = inv_bc2;

        let mut params: [*mut c_void; 12] = [
            (&mut d_p as *mut CuDevicePtr).cast(),
            (&mut d_g as *mut CuDevicePtr).cast(),
            (&mut d_m as *mut CuDevicePtr).cast(),
            (&mut d_v as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut lr_v as *mut f32).cast(),
            (&mut b1_v as *mut f32).cast(),
            (&mut b2_v as *mut f32).cast(),
            (&mut eps_v as *mut f32).cast(),
            (&mut wd_v as *mut f32).cast(),
            (&mut ib1_v as *mut f32).cast(),
            (&mut ib2_v as *mut f32).cast(),
        ];
        launch_1d(rt, func, n, 256, &mut params)?;
        dtoh_f32(driver, param, d_p)?;
        dtoh_f32(driver, m, d_m)?;
        dtoh_f32(driver, v, d_v)?;
        Ok(())
    })
}

/// N10: CUDA im2col.
#[allow(clippy::too_many_arguments)]
pub fn cuda_im2col_f32(
    gpu_id: usize,
    input: &[f32],
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    out_h: usize,
    out_w: usize,
) -> Option<OchreResult<Vec<f32>>> {
    let total_col = batch * out_h * out_w * c * kh * kw;
    if total_col < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .im2col;
        let off_col = align256(input.len() * 4);
        let base = state
            .workspace
            .ensure_bytes(driver, off_col + align256(total_col * 4))?;
        let mut d_in = base;
        let mut d_col = base + off_col as u64;
        htod_f32(driver, d_in, input)?;

        let mut total_u64 = total_col as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut dh_u64 = dil_h as u64;
        let mut dw_u64 = dil_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 16] = [
            (&mut d_in as *mut CuDevicePtr).cast(),
            (&mut d_col as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut dh_u64 as *mut u64).cast(),
            (&mut dw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, total_col, 256, &mut params)?;
        let mut out = vec![0.0f32; total_col];
        dtoh_f32(driver, &mut out, d_col)?;
        Ok(out)
    })
}

/// N10: CUDA col2im.
#[allow(clippy::too_many_arguments)]
pub fn cuda_col2im_f32(
    gpu_id: usize,
    col: &[f32],
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    out_h: usize,
    out_w: usize,
) -> Option<OchreResult<Vec<f32>>> {
    let total_in = batch * c * h * w;
    if col.len() < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .col2im;
        let off_img = align256(col.len() * 4);
        let base = state
            .workspace
            .ensure_bytes(driver, off_img + align256(total_in * 4))?;
        let mut d_col = base;
        let mut d_img = base + off_img as u64;
        htod_f32(driver, d_col, col)?;

        let mut total_u64 = total_in as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut dh_u64 = dil_h as u64;
        let mut dw_u64 = dil_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 16] = [
            (&mut d_col as *mut CuDevicePtr).cast(),
            (&mut d_img as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut dh_u64 as *mut u64).cast(),
            (&mut dw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, total_in, 256, &mut params)?;
        let mut out = vec![0.0f32; total_in];
        dtoh_f32(driver, &mut out, d_img)?;
        Ok(out)
    })
}

/// N10: CUDA max_pool2d.
#[allow(clippy::too_many_arguments)]
pub fn cuda_max_pool2d_f32(
    gpu_id: usize,
    input: &[f32],
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_h: usize,
    out_w: usize,
) -> Option<OchreResult<(Vec<f32>, Vec<usize>)>> {
    let total_out = batch * c * out_h * out_w;
    if input.len() < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .max_pool2d;
        let off_out = align256(input.len() * 4);
        let off_arg = off_out + align256(total_out * 4);
        let total_bytes = off_arg + align256(total_out * 8);
        let base = state.workspace.ensure_bytes(driver, total_bytes)?;
        let mut d_in = base;
        let mut d_out = base + off_out as u64;
        let mut d_arg = base + off_arg as u64;
        htod_f32(driver, d_in, input)?;

        let mut total_u64 = total_out as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 15] = [
            (&mut d_in as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_arg as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, total_out, 256, &mut params)?;
        let mut out = vec![0.0f32; total_out];
        let mut arg_u64 = vec![0u64; total_out];
        dtoh_f32(driver, &mut out, d_out)?;
        // SAFETY: `arg_u64` has `total_out * 8` bytes.
        let arg_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                arg_u64.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(arg_u64.as_slice()),
            )
        };
        dtoh_bytes(driver, arg_bytes, d_arg)?;
        let argmax = arg_u64.into_iter().map(|v| v as usize).collect();
        Ok((out, argmax))
    })
}

/// N10: CUDA avg_pool2d.
#[allow(clippy::too_many_arguments)]
pub fn cuda_avg_pool2d_f32(
    gpu_id: usize,
    input: &[f32],
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    out_h: usize,
    out_w: usize,
) -> Option<OchreResult<Vec<f32>>> {
    let total_out = batch * c * out_h * out_w;
    if input.len() < MIN_CUDA_NN_ELEMENTS {
        return None;
    }
    with_nn_ctx(gpu_id, |driver, rt, state| {
        let func = state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))?
            .avg_pool2d;
        let off_out = align256(input.len() * 4);
        let base = state
            .workspace
            .ensure_bytes(driver, off_out + align256(total_out * 4))?;
        let mut d_in = base;
        let mut d_out = base + off_out as u64;
        htod_f32(driver, d_in, input)?;

        let mut total_u64 = total_out as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 14] = [
            (&mut d_in as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d(rt, func, total_out, 256, &mut params)?;
        let mut out = vec![0.0f32; total_out];
        dtoh_f32(driver, &mut out, d_out)?;
        Ok(out)
    })
}

// ============================================================================
// VRAM-Resident CUDA Device Buffers & Session (Zero Per-Op Host Copies / Sync)
// ============================================================================

/// Safe RAII wrapper around a pooled CUDA device memory allocation (`CuDevicePtr`).
/// Automatically recycles into its owning `VramPool` on drop (zero `cuMemFree` on hot drops).
pub struct CudaDeviceBuf {
    ptr: CuDevicePtr,
    byte_len: usize,
    bucket_len: usize,
    pool: Arc<Mutex<VramPool>>,
}

// SAFETY: `CudaDeviceBuf` owns a unique device pointer and recycles into a Mutex-guarded `VramPool`.
unsafe impl Send for CudaDeviceBuf {}
// SAFETY: `&CudaDeviceBuf` exposes only immutable pointer/size metadata; actual CUDA device operations
// are serialized through the per-context Mutex inside `with_vram_session`.
unsafe impl Sync for CudaDeviceBuf {}

impl Drop for CudaDeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let ptr = self.ptr;
            let bucket_len = self.bucket_len;
            self.ptr = 0;
            self.byte_len = 0;
            match self.pool.lock() {
                Ok(mut pool) => pool.recycle(bucket_len, ptr),
                Err(poisoned) => poisoned.into_inner().recycle(bucket_len, ptr),
            }
        }
    }
}

impl CudaDeviceBuf {
    /// Returns the raw CUDA device pointer (`u64`).
    #[inline]
    pub fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Returns the allocated size in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns the number of `f32` elements that fit in this buffer.
    #[inline]
    pub fn len_f32(&self) -> usize {
        self.byte_len / 4
    }

    /// Returns the number of `u64` elements that fit in this buffer.
    #[inline]
    pub fn len_u64(&self) -> usize {
        self.byte_len / 8
    }

    /// Returns a device pointer offset by `elem_offset` `f32` elements.
    #[inline]
    pub fn ptr_offset_f32(&self, elem_offset: usize) -> CuDevicePtr {
        self.ptr + (elem_offset * 4) as u64
    }

    /// Returns a device pointer offset by `elem_offset` `u64` elements.
    #[inline]
    pub fn ptr_offset_u64(&self, elem_offset: usize) -> CuDevicePtr {
        self.ptr + (elem_offset * 8) as u64
    }
}

/// Device-resident CUDA session holding an active CUDA context, cuBLAS handle, and PTX module.
/// All kernel launches and cuBLAS GEMMs enqueue asynchronously on the default stream (stream 0)
/// in strict FIFO order without intermediate `cuCtxSynchronize()` stalls.
pub struct CudaVramSession<'a> {
    driver: &'a CudaDriver,
    rt: &'a CudaNnRuntime,
    state: &'a mut CudaNnCtxState,
    bf16_gemm_ex_ok: bool,
    f16_gemm_ex_ok: bool,
}

thread_local! {
    static ACTIVE_CAPTURE_STREAM: std::cell::Cell<CuStream> = const { std::cell::Cell::new(std::ptr::null_mut()) };
}

struct StreamBindGuard {
    handle: CublasHandle,
    cublas_set_stream: FnCublasSetStream,
}

impl Drop for StreamBindGuard {
    fn drop(&mut self) {
        ACTIVE_CAPTURE_STREAM.with(|c| c.set(std::ptr::null_mut()));
        // SAFETY: Restores cuBLAS handle back to the default stream (null) after graph capture.
        unsafe {
            let _ = (self.cublas_set_stream)(self.handle, std::ptr::null_mut());
        }
    }
}

fn launch_grid_async(
    rt: &CudaNnRuntime,
    func: CuFunction,
    grid_x: u32,
    block_x: u32,
    params: &mut [*mut c_void],
) -> OchreResult<()> {
    launch_grid_3d_async(rt, func, grid_x, 1, 1, block_x, params)
}

fn launch_grid_3d_async(
    rt: &CudaNnRuntime,
    func: CuFunction,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    params: &mut [*mut c_void],
) -> OchreResult<()> {
    if grid_x == 0 || grid_y == 0 || grid_z == 0 || block_x == 0 {
        return Ok(());
    }
    let stream = ACTIVE_CAPTURE_STREAM.with(std::cell::Cell::get);
    // SAFETY: Caller supplies kernel parameters matching `func`'s PTX signature on the bound context.
    let rc = unsafe {
        (rt.cu_launch_kernel)(
            func,
            grid_x,
            grid_y,
            grid_z,
            block_x,
            1,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != CUDA_SUCCESS {
        return Err(OchreError::DeviceError(format!(
            "CUDA cuLaunchKernel failed with code {rc} ( >_< )"
        )));
    }
    Ok(())
}

fn launch_seq_2d_async(
    rt: &CudaNnRuntime,
    func: CuFunction,
    batch: usize,
    h: usize,
    params: &mut [*mut c_void],
) -> OchreResult<()> {
    if batch == 0 || h == 0 {
        return Ok(());
    }
    let b_tile = seq_b_tile(batch, h);
    let grid_x = (batch / b_tile) as u32;
    let stream = ACTIVE_CAPTURE_STREAM.with(std::cell::Cell::get);
    // SAFETY: Caller supplies kernel parameters matching `func`'s PTX signature on the bound context.
    let rc = unsafe {
        (rt.cu_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            h as u32,
            b_tile as u32,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != CUDA_SUCCESS {
        return Err(OchreError::DeviceError(format!(
            "CUDA cuLaunchKernel (2D seq) failed with code {rc} ( >_< )"
        )));
    }
    Ok(())
}

fn launch_1d_async(
    rt: &CudaNnRuntime,
    func: CuFunction,
    total_threads: usize,
    block_x: u32,
    params: &mut [*mut c_void],
) -> OchreResult<()> {
    if total_threads == 0 {
        return Ok(());
    }
    let grid_x = ((total_threads as u64).div_ceil(block_x as u64)).min(u32::MAX as u64) as u32;
    launch_grid_async(rt, func, grid_x, block_x, params)
}

/// Runs `f` inside a VRAM-resident CUDA session on `gpu_id`.
/// Returns `None` if CUDA driver, cuBLAS, or universal PTX module is unavailable (clean CPU fallback).
pub fn with_vram_session<R>(
    gpu_id: usize,
    f: impl FnOnce(&mut CudaVramSession<'_>) -> OchreResult<R>,
) -> Option<OchreResult<R>> {
    let driver = get_driver()?;
    let rt = get_nn_runtime()?;
    let ctx_mutex = get_nn_ctx_mutex(driver, rt, gpu_id)?;

    let mut state = ctx_mutex.lock().ok()?;
    state.ptx.as_ref()?;
    // SAFETY: Bind CUDA context for this calling thread.
    let rc = unsafe { (driver.cu_ctx_set_current)(state.workspace.ctx) };
    if rc != CUDA_SUCCESS {
        return Some(Err(OchreError::DeviceError(format!(
            "CUDA cuCtxSetCurrent failed with code {rc} ( >_< )"
        ))));
    }
    let bf16_gemm_ex_ok = rt.cublas_gemm_ex.is_some();
    let f16_gemm_ex_ok = rt.cublas_gemm_ex.is_some();
    let mut session = CudaVramSession {
        driver,
        rt,
        state: &mut state,
        bf16_gemm_ex_ok,
        f16_gemm_ex_ok,
    };
    Some(f(&mut session))
}

impl<'a> CudaVramSession<'a> {
    #[inline]
    fn ptx(&self) -> OchreResult<&NnPtxFuncs> {
        self.state
            .ptx
            .as_ref()
            .ok_or_else(|| OchreError::DeviceError("CUDA NN PTX not loaded ( >_< )".to_string()))
    }

    #[inline]
    pub(crate) fn gpu_ctx_key(&self) -> usize {
        self.state.workspace.ctx as usize
    }

    #[inline]
    pub(crate) fn workspace_ptr(&self) -> CuDevicePtr {
        self.state.workspace.ptr
    }

    pub(crate) fn load_ptx_module(&self, ptx_src: &str) -> Option<*mut c_void> {
        let ptx_c = CString::new(ptx_src).ok()?;
        let mut module: CuModule = std::ptr::null_mut();
        // SAFETY: `ptx_c` is null-terminated PTX source and the CUDA context is bound by `self`.
        let rc = unsafe { (self.rt.cu_module_load_data)(&mut module, ptx_c.as_ptr().cast()) };
        if rc == CUDA_SUCCESS && !module.is_null() {
            Some(module)
        } else {
            None
        }
    }

    pub(crate) fn get_ptx_function(&self, module: *mut c_void, name: &str) -> Option<*mut c_void> {
        let cname = CString::new(name).ok()?;
        let mut func: CuFunction = std::ptr::null_mut();
        // SAFETY: `module` is a valid loaded CUmodule on the active CUDA context.
        let rc = unsafe { (self.rt.cu_module_get_function)(&mut func, module, cname.as_ptr()) };
        if rc == CUDA_SUCCESS && !func.is_null() {
            Some(func)
        } else {
            None
        }
    }

    pub(crate) fn launch_ptx_2d(
        &self,
        func: *mut c_void,
        grid_x: u32,
        block_x: u32,
        block_y: u32,
        params: &mut [*mut c_void],
    ) -> OchreResult<()> {
        if grid_x == 0 || block_x == 0 || block_y == 0 {
            return Ok(());
        }
        let stream = ACTIVE_CAPTURE_STREAM.with(std::cell::Cell::get);
        // SAFETY: Caller supplies kernel parameters matching `func`'s PTX signature on the bound context.
        let rc = unsafe {
            (self.rt.cu_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                block_x,
                block_y,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuLaunchKernel (2D PTX) failed with code {rc} ( >_< )"
            )));
        }
        Ok(())
    }

    /// Allocates at least `byte_len` bytes in VRAM from the persistent slab pool (or `cuMemAlloc` on miss).
    pub fn alloc_bytes(&self, byte_len: usize) -> OchreResult<CudaDeviceBuf> {
        let logical_sz = byte_len.max(4);
        let bucket_len = pool_bucket_size(logical_sz);
        if let Ok(mut pool) = self.state.vram_pool.lock()
            && let Some(ptr) = pool.pop(bucket_len)
        {
            return Ok(CudaDeviceBuf {
                ptr,
                byte_len: logical_sz,
                bucket_len,
                pool: Arc::clone(&self.state.vram_pool),
            });
        }
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: Context is bound by `CudaVramSession`; `ptr` receives a valid device allocation.
        let mut rc = unsafe { (self.driver.cu_mem_alloc)(&mut ptr, bucket_len) };
        if (rc != CUDA_SUCCESS || ptr == 0)
            && let Ok(mut pool) = self.state.vram_pool.lock()
        {
            pool.drain_all();
            ptr = 0;
            // SAFETY: Retry allocation after releasing cached slab buffers.
            rc = unsafe { (self.driver.cu_mem_alloc)(&mut ptr, bucket_len) };
        }
        if rc != CUDA_SUCCESS || ptr == 0 {
            return Err(OchreError::DeviceError(format!(
                "CUDA VRAM cuMemAlloc({bucket_len}) failed with code {rc} (´；ω；`)"
            )));
        }
        Ok(CudaDeviceBuf {
            ptr,
            byte_len: logical_sz,
            bucket_len,
            pool: Arc::clone(&self.state.vram_pool),
        })
    }

    /// Allocates `len` uninitialized `f32` elements in VRAM.
    pub fn alloc_f32(&self, len: usize) -> OchreResult<CudaDeviceBuf> {
        self.alloc_bytes(len.saturating_mul(4))
    }

    /// Allocates `len` zero-initialized `f32` elements in VRAM.
    pub fn alloc_zeros_f32(&self, len: usize) -> OchreResult<CudaDeviceBuf> {
        let buf = self.alloc_f32(len)?;
        if len > 0 {
            self.fill_f32(buf.ptr(), 0.0, len)?;
        }
        Ok(buf)
    }

    /// Allocates `len` uninitialized `u64` elements in VRAM.
    pub fn alloc_u64(&self, len: usize) -> OchreResult<CudaDeviceBuf> {
        self.alloc_bytes(len.saturating_mul(8))
    }

    /// Allocates and uploads an `f32` slice to VRAM.
    pub fn upload_f32(&self, src: &[f32]) -> OchreResult<CudaDeviceBuf> {
        let buf = self.alloc_f32(src.len())?;
        htod_f32(self.driver, buf.ptr(), src)?;
        Ok(buf)
    }

    /// Uploads a read-only `f32` parameter slice to VRAM with content-addressed caching.
    /// Returns a `CuDevicePtr` valid for the lifetime of this session lock, eliminating
    /// redundant `cuMemcpyHtoD` transfers for unchanged weights/BN stats across inference calls.
    pub fn upload_cached_f32(&mut self, src: &[f32]) -> OchreResult<CuDevicePtr> {
        if src.is_empty() {
            return Ok(0);
        }
        let key = hash_f32_slice(src);
        if let Some(buf) = self.state.weight_cache.get(&key) {
            return Ok(buf.ptr());
        }
        let bytes = src.len().saturating_mul(4);
        if self.state.weight_cache.len() >= VRAM_WEIGHT_CACHE_MAX_ENTRIES
            || self.state.weight_cache_bytes.saturating_add(bytes)
                > self.state.weight_cache_max_bytes
        {
            self.state.weight_cache.clear();
            self.state.weight_cache_bytes = 0;
        }
        let buf = self.upload_f32(src)?;
        let ptr = buf.ptr();
        self.state.weight_cache.insert(key, buf);
        self.state.weight_cache_bytes = self.state.weight_cache_bytes.saturating_add(bytes);
        Ok(ptr)
    }

    /// Returns a cached VRAM buffer holding `transpose(src)` (`[cols, rows]`) keyed by `src`'s
    /// content hash (salted to avoid colliding with the untransposed `src` entry), computing
    /// `transpose_2d_f32` on GPU only on cache miss.
    pub fn upload_cached_transposed_f32(
        &mut self,
        src: &[f32],
        d_src: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<CuDevicePtr> {
        if src.is_empty() {
            return Ok(0);
        }
        let (len, h1, h2) = hash_f32_slice(src);
        let key = (len, h1 ^ 0x5452_414E_5350_4F53, h2.rotate_left(13));
        if let Some(buf) = self.state.weight_cache.get(&key) {
            return Ok(buf.ptr());
        }
        let bytes = src.len().saturating_mul(4);
        if self.state.weight_cache.len() >= VRAM_WEIGHT_CACHE_MAX_ENTRIES
            || self.state.weight_cache_bytes.saturating_add(bytes)
                > self.state.weight_cache_max_bytes
        {
            self.state.weight_cache.clear();
            self.state.weight_cache_bytes = 0;
        }
        let buf = self.alloc_f32(src.len())?;
        self.transpose_2d_f32(d_src, buf.ptr(), rows, cols)?;
        let ptr = buf.ptr();
        self.state.weight_cache.insert(key, buf);
        self.state.weight_cache_bytes = self.state.weight_cache_bytes.saturating_add(bytes);
        Ok(ptr)
    }

    /// Inserts an already-resident VRAM buffer into the content-addressed weight cache
    /// keyed by `host_slice`, avoiding a cold `cuMemcpyHtoD` on the next inference call.
    pub fn cache_existing_buf_f32(&mut self, host_slice: &[f32], buf: CudaDeviceBuf) {
        if host_slice.is_empty() {
            return;
        }
        let key = hash_f32_slice(host_slice);
        if self.state.weight_cache.contains_key(&key) {
            return;
        }
        let bytes = host_slice.len().saturating_mul(4);
        if self.state.weight_cache.len() >= VRAM_WEIGHT_CACHE_MAX_ENTRIES
            || self.state.weight_cache_bytes.saturating_add(bytes)
                > self.state.weight_cache_max_bytes
        {
            self.state.weight_cache.clear();
            self.state.weight_cache_bytes = 0;
        }
        self.state.weight_cache.insert(key, buf);
        self.state.weight_cache_bytes = self.state.weight_cache_bytes.saturating_add(bytes);
    }

    /// Uploads a read-only quantized byte buffer to VRAM with O(1) sampled-content caching (＾▽＾).
    pub fn upload_cached_bytes(&mut self, src: &[u8], tag: u64) -> OchreResult<CuDevicePtr> {
        if src.is_empty() {
            return Ok(0);
        }
        let key = sample_hash_u8_slice(src, tag);
        if let Some(buf) = self.state.weight_cache.get(&key) {
            return Ok(buf.ptr());
        }
        let bytes = src.len();
        if self.state.weight_cache.len() >= VRAM_WEIGHT_CACHE_MAX_ENTRIES
            || self.state.weight_cache_bytes.saturating_add(bytes)
                > self.state.weight_cache_max_bytes
        {
            self.state.weight_cache.clear();
            self.state.weight_cache_bytes = 0;
        }
        let buf = self.alloc_bytes(bytes)?;
        htod_bytes(self.driver, buf.ptr(), src)?;
        let ptr = buf.ptr();
        self.state.weight_cache.insert(key, buf);
        self.state.weight_cache_bytes = self.state.weight_cache_bytes.saturating_add(bytes);
        Ok(ptr)
    }

    /// Returns the dynamic VRAM weight cache byte budget for this CUDA context.
    #[inline]
    pub fn weight_cache_max_bytes(&self) -> usize {
        self.state.weight_cache_max_bytes
    }

    /// Lazily uploads the 16-entry `NF4_CODEBOOK` to VRAM once per context (64 bytes).
    fn nf4_lut_ptr(&mut self) -> OchreResult<CuDevicePtr> {
        if let Some(ref buf) = self.state.nf4_lut_buf {
            return Ok(buf.ptr());
        }
        let buf = self.upload_f32(&crate::nn::quant::NF4_CODEBOOK)?;
        let ptr = buf.ptr();
        self.state.nf4_lut_buf = Some(buf);
        Ok(ptr)
    }

    /// Launches a fused quantized matrix-vector PTX kernel (`d_out = W * d_x`) directly on VRAM pointers (*≧ω≦*).
    pub fn quant_matvec_dev(
        &mut self,
        d_w: CuDevicePtr,
        d_x: CuDevicePtr,
        d_out: CuDevicePtr,
        rows: usize,
        cols: usize,
        qtype: QuantType,
    ) -> OchreResult<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let grid_x = u32::try_from(rows).map_err(|_| {
            OchreError::InvalidParameter("CUDA quant matvec row count exceeds u32 ( >_< )".into())
        })?;
        if qtype == QuantType::NF4 {
            let mut p_lut = self.nf4_lut_ptr()?;
            let func = self.ptx()?.quant_matvec_nf4;
            let mut p_w = d_w;
            let mut p_x = d_x;
            let mut p_out = d_out;
            let mut p_rows = rows as u64;
            let mut p_cols = cols as u64;
            let mut params: [*mut c_void; 6] = [
                (&mut p_w as *mut CuDevicePtr).cast(),
                (&mut p_x as *mut CuDevicePtr).cast(),
                (&mut p_out as *mut CuDevicePtr).cast(),
                (&mut p_rows as *mut u64).cast(),
                (&mut p_cols as *mut u64).cast(),
                (&mut p_lut as *mut CuDevicePtr).cast(),
            ];
            return self.launch_ptx_2d(func, grid_x, 128, 1, &mut params);
        }
        let ptx = self.ptx()?;
        let func = match qtype {
            QuantType::BF16 => ptx.quant_matvec_bf16,
            QuantType::F16 => ptx.quant_matvec_f16,
            QuantType::Q8_0 => ptx.quant_matvec_q8_0,
            QuantType::Q4_0 => ptx.quant_matvec_q4_0,
            QuantType::Q4_K => ptx.quant_matvec_q4_k,
            other => {
                return Err(OchreError::InvalidParameter(format!(
                    "CUDA quant_matvec_dev does not support QuantType::{other} ( >_< )"
                )));
            }
        };
        let mut p_w = d_w;
        let mut p_x = d_x;
        let mut p_out = d_out;
        let mut p_rows = rows as u64;
        let mut p_cols = cols as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut p_w as *mut CuDevicePtr).cast(),
            (&mut p_x as *mut CuDevicePtr).cast(),
            (&mut p_out as *mut CuDevicePtr).cast(),
            (&mut p_rows as *mut u64).cast(),
            (&mut p_cols as *mut u64).cast(),
        ];
        self.launch_ptx_2d(func, grid_x, 128, 1, &mut params)
    }

    /// Dequantizes a compact VRAM weight matrix `[rows, cols]` into an FP32 VRAM scratch buffer (*≧ω≦*).
    pub fn quant_dequant_to_f32_dev(
        &mut self,
        d_w: CuDevicePtr,
        d_out: CuDevicePtr,
        rows: usize,
        cols: usize,
        qtype: QuantType,
    ) -> OchreResult<()> {
        let total = rows.saturating_mul(cols);
        if total == 0 {
            return Ok(());
        }
        match qtype {
            QuantType::F32 => self.copy_f32(d_w, d_out, total),
            QuantType::BF16 | QuantType::F16 => {
                let func = if qtype == QuantType::BF16 {
                    self.ptx()?.quant_dequant_bf16
                } else {
                    self.ptx()?.quant_dequant_f16
                };
                let mut p_w = d_w;
                let mut p_out = d_out;
                let mut p_n = total as u64;
                let mut params: [*mut c_void; 3] = [
                    (&mut p_w as *mut CuDevicePtr).cast(),
                    (&mut p_out as *mut CuDevicePtr).cast(),
                    (&mut p_n as *mut u64).cast(),
                ];
                launch_1d_async(self.rt, func, total, 256, &mut params)
            }
            QuantType::NF4 => {
                let mut p_lut = self.nf4_lut_ptr()?;
                let func = self.ptx()?.quant_dequant_nf4;
                let mut p_w = d_w;
                let mut p_out = d_out;
                let mut p_rows = rows as u64;
                let mut p_cols = cols as u64;
                let mut params: [*mut c_void; 5] = [
                    (&mut p_w as *mut CuDevicePtr).cast(),
                    (&mut p_out as *mut CuDevicePtr).cast(),
                    (&mut p_rows as *mut u64).cast(),
                    (&mut p_cols as *mut u64).cast(),
                    (&mut p_lut as *mut CuDevicePtr).cast(),
                ];
                launch_1d_async(self.rt, func, total, 256, &mut params)
            }
            QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q4_K => {
                let ptx = self.ptx()?;
                let func = match qtype {
                    QuantType::Q4_0 => ptx.quant_dequant_q4_0,
                    QuantType::Q8_0 => ptx.quant_dequant_q8_0,
                    QuantType::Q4_K => ptx.quant_dequant_q4_k,
                    _ => unreachable!(),
                };
                let mut p_w = d_w;
                let mut p_out = d_out;
                let mut p_rows = rows as u64;
                let mut p_cols = cols as u64;
                let mut params: [*mut c_void; 4] = [
                    (&mut p_w as *mut CuDevicePtr).cast(),
                    (&mut p_out as *mut CuDevicePtr).cast(),
                    (&mut p_rows as *mut u64).cast(),
                    (&mut p_cols as *mut u64).cast(),
                ];
                launch_1d_async(self.rt, func, total, 256, &mut params)
            }
            other => Err(OchreError::InvalidParameter(format!(
                "CUDA quant_dequant_to_f32_dev does not support QuantType::{other} ( >_< )"
            ))),
        }
    }

    /// Allocates and uploads a `u64` slice to VRAM.
    pub fn upload_u64(&self, src: &[u64]) -> OchreResult<CudaDeviceBuf> {
        let buf = self.alloc_u64(src.len())?;
        self.htod_u64(&buf, src)?;
        Ok(buf)
    }

    /// Copies a host `f32` slice into an existing device buffer.
    pub fn htod_f32(&self, dst: &CudaDeviceBuf, src: &[f32]) -> OchreResult<()> {
        htod_f32(self.driver, dst.ptr(), src)
    }

    /// Copies a host `u64` slice into an existing device buffer.
    pub fn htod_u64(&self, dst: &CudaDeviceBuf, src: &[u64]) -> OchreResult<()> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `u64` has no padding and valid byte representation for device transfer.
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
        };
        htod_bytes(self.driver, dst.ptr(), bytes)
    }

    /// Copies a device `f32` buffer back to host `dst` (implicitly synchronizes default stream).
    pub fn dtoh_f32(&self, dst: &mut [f32], src: &CudaDeviceBuf) -> OchreResult<()> {
        dtoh_f32(self.driver, dst, src.ptr())
    }

    /// Uploads raw bytes into an existing device buffer.
    pub fn htod_bytes(&self, dst: &CudaDeviceBuf, src: &[u8]) -> OchreResult<()> {
        htod_bytes(self.driver, dst.ptr(), src)
    }

    /// Downloads raw bytes from a device buffer back to host `dst`.
    pub fn dtoh_bytes(&self, dst: &mut [u8], src: &CudaDeviceBuf) -> OchreResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst` has valid writable length `dst.len()`; `src` is a valid device pointer.
        let rc =
            unsafe { (self.driver.cu_memcpy_dtoh)(dst.as_mut_ptr().cast(), src.ptr(), dst.len()) };
        if rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuMemcpyDtoH (bytes) failed with code {rc} (´；ω；`)"
            )));
        }
        Ok(())
    }

    /// Allocates and uploads an `i32` slice to VRAM.
    pub fn upload_i32(&self, src: &[i32]) -> OchreResult<CudaDeviceBuf> {
        let buf = self.alloc_bytes(src.len().saturating_mul(4))?;
        if !src.is_empty() {
            // SAFETY: `i32` has valid contiguous byte representation with no padding.
            let bytes = unsafe {
                std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src))
            };
            htod_bytes(self.driver, buf.ptr(), bytes)?;
        }
        Ok(buf)
    }

    /// Synchronizes the default stream on the bound CUDA context.
    pub fn sync(&self) -> OchreResult<()> {
        // SAFETY: Synchronizes bound CUDA context.
        let rc = unsafe { (self.rt.cu_ctx_synchronize)() };
        if rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuCtxSynchronize failed with code {rc} ( >_< )"
            )));
        }
        Ok(())
    }

    /// Captures all cuBLAS + PTX kernel launches inside `f` into an instantiated CUDA Graph.
    /// Returns `None` if CUDA Graph APIs are unavailable or capture fails (caller falls back
    /// cleanly to normal stream execution).
    pub fn capture_graph(
        &mut self,
        f: impl FnOnce(&mut Self) -> OchreResult<()>,
    ) -> Option<CudaCapturedGraph> {
        let api = self.rt.graph_api?;
        if self.state.capture_stream.is_null() {
            let mut stream: CuStream = std::ptr::null_mut();
            // SAFETY: Creates a non-blocking stream on the bound context for graph capture.
            let rc = unsafe { (api.cu_stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) };
            if rc != CUDA_SUCCESS || stream.is_null() {
                return None;
            }
            self.state.capture_stream = stream;
        }
        let stream = self.state.capture_stream;
        // SAFETY: Binds cuBLAS to `stream` and begins thread-local stream capture.
        let blas_rc = unsafe { (api.cublas_set_stream)(self.state.handle, stream) };
        if blas_rc != CUBLAS_STATUS_SUCCESS {
            return None;
        }
        let _guard = StreamBindGuard {
            handle: self.state.handle,
            cublas_set_stream: api.cublas_set_stream,
        };
        ACTIVE_CAPTURE_STREAM.with(|c| c.set(stream));
        // SAFETY: `stream` is a valid non-blocking CUDA stream owned by this context.
        let begin_rc =
            unsafe { (api.cu_stream_begin_capture)(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if begin_rc != CUDA_SUCCESS {
            return None;
        }
        let body_res = f(self);
        let mut graph: CuGraph = std::ptr::null_mut();
        // SAFETY: Always terminates capture started above on `stream`.
        let end_rc = unsafe { (api.cu_stream_end_capture)(stream, &mut graph) };
        drop(_guard);
        if body_res.is_err() || end_rc != CUDA_SUCCESS || graph.is_null() {
            if !graph.is_null() {
                // SAFETY: Releases partial graph on capture error.
                unsafe {
                    let _ = (api.cu_graph_destroy)(graph);
                }
            }
            return None;
        }
        let mut exec: CuGraphExec = std::ptr::null_mut();
        // SAFETY: Instantiates valid `graph` into executable `exec` handle.
        let inst_rc = unsafe {
            if let Some(inst_flags) = api.cu_graph_instantiate_with_flags {
                inst_flags(&mut exec, graph, 0)
            } else if let Some(inst_v2) = api.cu_graph_instantiate_v2 {
                inst_v2(
                    &mut exec,
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            } else {
                -1
            }
        };
        // SAFETY: Destroys template `graph` now that `exec` has been instantiated.
        unsafe {
            let _ = (api.cu_graph_destroy)(graph);
        }
        if inst_rc != CUDA_SUCCESS || exec.is_null() {
            return None;
        }
        Some(CudaCapturedGraph {
            exec,
            destroy: api.cu_graph_exec_destroy,
        })
    }

    /// Replays a previously captured `CudaCapturedGraph` asynchronously on the default stream.
    pub fn launch_graph(&self, graph: &CudaCapturedGraph) -> OchreResult<()> {
        let api = self.rt.graph_api.ok_or_else(|| {
            OchreError::DeviceError("CUDA Graph API unavailable ( >_< )".to_string())
        })?;
        // SAFETY: Replays valid instantiated `CUgraphExec` on default stream (null).
        let rc = unsafe { (api.cu_graph_launch)(graph.exec, std::ptr::null_mut()) };
        if rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuGraphLaunch failed with code {rc} ( >_< )"
            )));
        }
        Ok(())
    }

    /// Returns `true` when hardware BF16 `cublasGemmEx` Tensor Cores are available on this session.
    #[inline]
    pub fn bf16_gemm_ex_ok(&self) -> bool {
        self.bf16_gemm_ex_ok && self.rt.cublas_gemm_ex.is_some()
    }

    /// Device-resident cuBLAS GEMM (`C = alpha * op(A) * op(B) + beta * C`) where `d_b16` is ALREADY
    /// cached in BF16 in VRAM (skips redundant weight FP32->BF16 conversion on every forward/backward call!).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_a_f32_b_bf16_dev(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a: CuDevicePtr,
        d_b16: CuDevicePtr,
        d_c: CuDevicePtr,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> OchreResult<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };

        let gemm_ex = self.rt.cublas_gemm_ex.ok_or_else(|| {
            OchreError::DeviceError("cublasGemmEx unavailable ( >_< )".to_string())
        })?;
        let a_elems = m * k;
        let total_bytes = align256(a_elems * 2);
        let d_a16 = self.state.workspace.ensure_bytes(self.driver, total_bytes)?;
        self.f32_to_bf16_dev(d_a, d_a16, a_elems)?;
        // SAFETY: `d_a16`, `d_b16`, `d_c` are valid device pointers on the bound context.
        let status = unsafe {
            gemm_ex(
                self.state.handle,
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b16,
                CUDA_R_16BF,
                ldb,
                d_a16,
                CUDA_R_16BF,
                lda,
                &beta,
                d_c,
                CUDA_R_32F,
                n as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        if status == CUBLAS_STATUS_SUCCESS {
            return Ok(());
        }
        self.bf16_gemm_ex_ok = false;
        Err(OchreError::DeviceError(format!(
            "cublasGemmEx(a_f32_b_bf16) failed with status {status} ( >_< )"
        )))
    }

    /// Device-resident BF16 strided batched Tensor Core GEMM (`cublasGemmStridedBatchedEx`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided_batched_bf16_dev(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a16: CuDevicePtr,
        stride_a: usize,
        d_b16: CuDevicePtr,
        stride_b: usize,
        d_c: CuDevicePtr,
        stride_c: usize,
        batch_count: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
        out_bf16: bool,
    ) -> OchreResult<()> {
        if batch_count == 0 || m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let ex_fn = self.rt.cublas_gemm_strided_batched_ex.ok_or_else(|| {
            OchreError::DeviceError("cublasGemmStridedBatchedEx unavailable ( >_< )".to_string())
        })?;
        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };
        let c_type = if out_bf16 { CUDA_R_16BF } else { CUDA_R_32F };
        // SAFETY: All strided device slices lie within valid allocations on the bound CUDA context.
        let status = unsafe {
            ex_fn(
                self.state.handle,
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b16,
                CUDA_R_16BF,
                ldb,
                stride_b as i64,
                d_a16,
                CUDA_R_16BF,
                lda,
                stride_a as i64,
                &beta,
                d_c,
                c_type,
                n as i32,
                stride_c as i64,
                batch_count as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        };
        check_cublas(status, "cublasGemmStridedBatchedEx(BF16)")
    }

    /// Device-resident cuBLAS GEMM (`C = alpha * op(A) * op(B) + beta * C`) on raw `CuDevicePtr`s.
    /// Uses Tensor Core `cublasGemmEx` (`CUDA_R_16BF`) when `dtype == DType::BF16` and supported,
    /// seamlessly falling back to `cublasSgemm_v2` on pre-Ampere GPUs (e.g. T4 `sm_75`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_dev(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        d_c: CuDevicePtr,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
        dtype: DType,
    ) -> OchreResult<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };

        if dtype == DType::BF16
            && self.bf16_gemm_ex_ok
            && m.saturating_mul(n).saturating_mul(k) >= 4096
            && let Some(gemm_ex) = self.rt.cublas_gemm_ex
        {
            let a_elems = m * k;
            let b_elems = k * n;
            let off_b = align256(a_elems * 2);
            let total_bytes = off_b + align256(b_elems * 2);
            if let Ok(base) = self.state.workspace.ensure_bytes(self.driver, total_bytes) {
                let d_a16 = base;
                let d_b16 = base + off_b as u64;
                self.f32_to_bf16_dev(d_a, d_a16, a_elems)?;
                self.f32_to_bf16_dev(d_b, d_b16, b_elems)?;
                // SAFETY: `d_a16`, `d_b16`, `d_c` are valid device pointers on the bound context.
                let status = unsafe {
                    gemm_ex(
                        self.state.handle,
                        op_b,
                        op_a,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha,
                        d_b16,
                        CUDA_R_16BF,
                        ldb,
                        d_a16,
                        CUDA_R_16BF,
                        lda,
                        &beta,
                        d_c,
                        CUDA_R_32F,
                        n as i32,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                };
                if status == CUBLAS_STATUS_SUCCESS {
                    return Ok(());
                }
                // Pre-Ampere GPUs (e.g. T4 sm_75) lack hardware BF16 GemmEx; disable for session.
                self.bf16_gemm_ex_ok = false;
            }
        }

        if dtype == DType::F16
            && self.f16_gemm_ex_ok
            && m.saturating_mul(n).saturating_mul(k) >= 4096
            && let Some(gemm_ex) = self.rt.cublas_gemm_ex
        {
            let a_elems = m * k;
            let b_elems = k * n;
            let off_b = align256(a_elems * 2);
            let total_bytes = off_b + align256(b_elems * 2);
            if let Ok(base) = self.state.workspace.ensure_bytes(self.driver, total_bytes) {
                let d_a16 = base;
                let d_b16 = base + off_b as u64;
                self.f32_to_f16_dev(d_a, d_a16, a_elems)?;
                self.f32_to_f16_dev(d_b, d_b16, b_elems)?;
                // SAFETY: `d_a16`, `d_b16`, `d_c` are valid device pointers on the bound context.
                let status = unsafe {
                    gemm_ex(
                        self.state.handle,
                        op_b,
                        op_a,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha,
                        d_b16,
                        CUDA_R_16F,
                        ldb,
                        d_a16,
                        CUDA_R_16F,
                        lda,
                        &beta,
                        d_c,
                        CUDA_R_32F,
                        n as i32,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                };
                if status == CUBLAS_STATUS_SUCCESS {
                    return Ok(());
                }
                self.f16_gemm_ex_ok = false;
            }
        }

        // SAFETY: All device pointers are valid allocations on the bound CUDA context.
        let status = unsafe {
            (self.rt.cublas_sgemm)(
                self.state.handle,
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                d_b,
                ldb,
                d_a,
                lda,
                &beta,
                d_c,
                n as i32,
            )
        };
        check_cublas(status, "cublasSgemm_v2(dev)")
    }

    /// Device-resident strided batched cuBLAS SGEMM (`C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b]`),
    /// falling back to a loop over `sgemm_dev` when `cublasSgemmStridedBatched` is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided_batched_dev(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        d_a: CuDevicePtr,
        stride_a: usize,
        d_b: CuDevicePtr,
        stride_b: usize,
        d_c: CuDevicePtr,
        stride_c: usize,
        batch_count: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> OchreResult<()> {
        if batch_count == 0 || m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if let Some(strided_fn) = self.rt.cublas_sgemm_strided_batched {
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let lda = if trans_a { m as i32 } else { k as i32 };
            let ldb = if trans_b { k as i32 } else { n as i32 };
            // SAFETY: All strided device slices lie within valid allocations on the bound CUDA context.
            let status = unsafe {
                strided_fn(
                    self.state.handle,
                    op_b,
                    op_a,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha,
                    d_b,
                    ldb,
                    stride_b as i64,
                    d_a,
                    lda,
                    stride_a as i64,
                    &beta,
                    d_c,
                    n as i32,
                    stride_c as i64,
                    batch_count as i32,
                )
            };
            return check_cublas(status, "cublasSgemmStridedBatched(dev)");
        }
        for b in 0..batch_count {
            self.sgemm_dev(
                m,
                n,
                k,
                d_a + ((b * stride_a * 4) as u64),
                d_b + ((b * stride_b * 4) as u64),
                d_c + ((b * stride_c * 4) as u64),
                trans_a,
                trans_b,
                alpha,
                beta,
                DType::F32,
            )?;
        }
        Ok(())
    }

    /// Converts `n` f32 elements at `d_src` to bf16 at `d_dst` on GPU.
    pub fn f32_to_bf16_dev(
        &self,
        mut d_src: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        if n == 0 {
            return Ok(());
        }
        let ptx = self.ptx()?;
        if n.is_multiple_of(4) && (d_src & 15) == 0 && (d_dst & 7) == 0 {
            let mut n4_u64 = (n / 4) as u64;
            let mut params: [*mut c_void; 3] = [
                (&mut d_src as *mut CuDevicePtr).cast(),
                (&mut d_dst as *mut CuDevicePtr).cast(),
                (&mut n4_u64 as *mut u64).cast(),
            ];
            return launch_1d_async(self.rt, ptx.f32_to_bf16_vec4, n / 4, 256, &mut params);
        }
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, ptx.f32_to_bf16, n, 256, &mut params)
    }

    /// Converts `n` f32 elements at `d_src` to IEEE f16 at `d_dst` on GPU (T4/Volta+ Tensor Cores).
    pub fn f32_to_f16_dev(
        &self,
        mut d_src: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.f32_to_f16;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Fills `d_dst[0..n]` with `val` on GPU.
    pub fn fill_f32(&self, mut d_dst: CuDevicePtr, mut val: f32, n: usize) -> OchreResult<()> {
        let func = self.ptx()?.fill_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut val as *mut f32).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Copies `n` f32 elements from `d_src` to `d_dst` on GPU.
    pub fn copy_f32(
        &self,
        mut d_src: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.copy_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// In-place elementwise `d_dst[i] += d_src[i]` on GPU.
    pub fn add_inplace_dev_f32(
        &self,
        mut d_dst: CuDevicePtr,
        mut d_src: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.add_inplace_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Elementwise `d_out[i] = d_a[i] * d_b[i]` on GPU.
    pub fn mul_dev_f32(
        &self,
        mut d_a: CuDevicePtr,
        mut d_b: CuDevicePtr,
        mut d_out: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.mul_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_a as *mut CuDevicePtr).cast(),
            (&mut d_b as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Gathers `batch` rows of width `cols` from `d_src` using `d_indices` (u64) into `d_dst`.
    pub fn gather_rows_f32(
        &self,
        mut d_src: CuDevicePtr,
        mut d_indices: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        batch: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.gather_rows_f32;
        let mut b_u64 = batch as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_indices as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, batch * cols, 256, &mut params)
    }

    /// Gathers `batch` u64 elements from `d_src` using `d_indices` into `d_dst`.
    pub fn gather_u64(
        &self,
        mut d_src: CuDevicePtr,
        mut d_indices: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        batch: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.gather_u64;
        let mut b_u64 = batch as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_indices as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, batch, 256, &mut params)
    }

    /// In-place `Y[r, c] += bias[c]` on GPU.
    pub fn add_bias_row_f32(
        &self,
        mut d_y: CuDevicePtr,
        mut d_bias: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.add_bias_row_f32;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_y as *mut CuDevicePtr).cast(),
            (&mut d_bias as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, rows * cols, 256, &mut params)
    }

    /// Computes `db[c] = sum_r dY[r, c]` on GPU.
    pub fn sum_rows_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_db: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.sum_rows_f32;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_db as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, cols, 256, &mut params)
    }

    /// Device-resident activation forward (`kind`: 0=ReLU, 1=Sigmoid, 2=Tanh, 3=GELU, 4=SiLU).
    pub fn act_fwd_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_out: CuDevicePtr,
        n: usize,
        mut kind: u32,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut n_u64 = n as u64;
        match kind {
            3 => {
                let mut params: [*mut c_void; 3] = [
                    (&mut d_x as *mut CuDevicePtr).cast(),
                    (&mut d_out as *mut CuDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                ];
                launch_1d_async(self.rt, ptx.gelu, n, 256, &mut params)
            }
            4 => {
                let mut params: [*mut c_void; 3] = [
                    (&mut d_x as *mut CuDevicePtr).cast(),
                    (&mut d_out as *mut CuDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                ];
                launch_1d_async(self.rt, ptx.silu, n, 256, &mut params)
            }
            _ => {
                let mut params: [*mut c_void; 4] = [
                    (&mut d_x as *mut CuDevicePtr).cast(),
                    (&mut d_out as *mut CuDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                    (&mut kind as *mut u32).cast(),
                ];
                launch_1d_async(self.rt, ptx.act_fwd_f32, n, 256, &mut params)
            }
        }
    }

    /// Device-resident activation backward (`kind`: 0=ReLU, 1=Sigmoid, 2=Tanh, 3=GELU, 4=SiLU, 5=CReLU, 6=SCReLU).
    pub fn act_bwd_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_y: CuDevicePtr,
        mut d_dy: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        n: usize,
        mut kind: u32,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut n_u64 = n as u64;
        match kind {
            3 => {
                let mut params: [*mut c_void; 4] = [
                    (&mut d_dy as *mut CuDevicePtr).cast(),
                    (&mut d_x as *mut CuDevicePtr).cast(),
                    (&mut d_dx as *mut CuDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                ];
                launch_1d_async(self.rt, ptx.gelu_bwd, n, 256, &mut params)
            }
            4 => {
                let mut params: [*mut c_void; 4] = [
                    (&mut d_dy as *mut CuDevicePtr).cast(),
                    (&mut d_x as *mut CuDevicePtr).cast(),
                    (&mut d_dx as *mut CuDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                ];
                launch_1d_async(self.rt, ptx.silu_bwd, n, 256, &mut params)
            }
            _ => {
                let mut params: [*mut c_void; 6] = [
                    (&mut d_x as *mut CuDevicePtr).cast(),
                    (&mut d_y as *mut CuDevicePtr).cast(),
                    (&mut d_dy as *mut CuDevicePtr).cast(),
                    (&mut d_dx as *mut CuDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                    (&mut kind as *mut u32).cast(),
                ];
                launch_1d_async(self.rt, ptx.act_bwd_f32, n, 256, &mut params)
            }
        }
    }

    /// Device-resident `EmbeddingBag` forward from `f32`-encoded `[batch, bag_len]` indices.
    #[allow(clippy::too_many_arguments)]
    pub fn embedding_bag_fwd_dev_f32(
        &self,
        mut d_indices: CuDevicePtr,
        mut d_weight: CuDevicePtr,
        mut d_bias: CuDevicePtr,
        mut d_out: CuDevicePtr,
        batch: usize,
        bag_len: usize,
        dim: usize,
        num_emb: usize,
        mut pad_idx: i64,
        mut mode: u32,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut batch_u64 = batch as u64;
        let mut bag_u64 = bag_len as u64;
        let mut dim_u64 = dim as u64;
        let mut num_u64 = num_emb as u64;
        let mut params: [*mut c_void; 10] = [
            (&mut d_indices as *mut CuDevicePtr).cast(),
            (&mut d_weight as *mut CuDevicePtr).cast(),
            (&mut d_bias as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut batch_u64 as *mut u64).cast(),
            (&mut bag_u64 as *mut u64).cast(),
            (&mut dim_u64 as *mut u64).cast(),
            (&mut num_u64 as *mut u64).cast(),
            (&mut pad_idx as *mut i64).cast(),
            (&mut mode as *mut u32).cast(),
        ];
        launch_1d_async(
            self.rt,
            ptx.embedding_bag_fwd_f32,
            batch * dim,
            256,
            &mut params,
        )
    }

    /// Device-resident `EmbeddingBag` scatter-add backward from `f32`-encoded `[batch, bag_len]` indices.
    #[allow(clippy::too_many_arguments)]
    pub fn embedding_bag_bwd_dev_f32(
        &self,
        mut d_indices: CuDevicePtr,
        mut d_dy: CuDevicePtr,
        mut d_dweight: CuDevicePtr,
        mut d_dbias: CuDevicePtr,
        batch: usize,
        bag_len: usize,
        dim: usize,
        num_emb: usize,
        mut pad_idx: i64,
        mut mode: u32,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut batch_u64 = batch as u64;
        let mut bag_u64 = bag_len as u64;
        let mut dim_u64 = dim as u64;
        let mut num_u64 = num_emb as u64;
        let mut params: [*mut c_void; 10] = [
            (&mut d_indices as *mut CuDevicePtr).cast(),
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_dweight as *mut CuDevicePtr).cast(),
            (&mut d_dbias as *mut CuDevicePtr).cast(),
            (&mut batch_u64 as *mut u64).cast(),
            (&mut bag_u64 as *mut u64).cast(),
            (&mut dim_u64 as *mut u64).cast(),
            (&mut num_u64 as *mut u64).cast(),
            (&mut pad_idx as *mut i64).cast(),
            (&mut mode as *mut u32).cast(),
        ];
        launch_1d_async(
            self.rt,
            ptx.embedding_bag_bwd_f32,
            batch * dim,
            256,
            &mut params,
        )
    }

    /// Device-resident fused CrossEntropy + gradient; accumulates `batch_loss * rows` into `d_epoch_loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_grad_dev_f32(
        &self,
        mut d_logits: CuDevicePtr,
        mut d_targets: CuDevicePtr,
        mut d_dlogits: CuDevicePtr,
        mut d_losses: CuDevicePtr,
        d_epoch_loss: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut ls = 0.0f32;
        let mut ign_u64 = u64::MAX;
        let mut has_ign = 0u32;
        let mut inv_valid = 1.0f32 / (rows as f32);
        let mut params: [*mut c_void; 10] = [
            (&mut d_logits as *mut CuDevicePtr).cast(),
            (&mut d_targets as *mut CuDevicePtr).cast(),
            (&mut d_dlogits as *mut CuDevicePtr).cast(),
            (&mut d_losses as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
            (&mut ls as *mut f32).cast(),
            (&mut ign_u64 as *mut u64).cast(),
            (&mut has_ign as *mut u32).cast(),
            (&mut inv_valid as *mut f32).cast(),
        ];
        if cols >= 128 {
            launch_grid_async(
                self.rt,
                ptx.cross_entropy_grad_block,
                rows as u32,
                256,
                &mut params,
            )?;
        } else {
            launch_1d_async(self.rt, ptx.cross_entropy_grad, rows, 128, &mut params)?;
        }
        self.reduce_sum_add_f32(d_losses, d_epoch_loss, rows, 1.0)
    }

    /// Device-resident fused MSE loss + gradient; accumulates `batch_loss * rows` into `d_epoch_loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn mse_grad_dev_f32(
        &self,
        mut d_pred: CuDevicePtr,
        mut d_target: CuDevicePtr,
        mut d_dpred: CuDevicePtr,
        mut d_sq: CuDevicePtr,
        d_epoch_loss: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let n = rows * cols;
        let mut n_u64 = n as u64;
        let mut scale = 2.0f32 / (n as f32);
        let mut params: [*mut c_void; 6] = [
            (&mut d_pred as *mut CuDevicePtr).cast(),
            (&mut d_target as *mut CuDevicePtr).cast(),
            (&mut d_dpred as *mut CuDevicePtr).cast(),
            (&mut d_sq as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, ptx.mse_grad_f32, n, 256, &mut params)?;
        self.reduce_sum_add_f32(d_sq, d_epoch_loss, n, 1.0f32 / (cols as f32))
    }

    /// Device-resident fused BCEWithLogits loss + gradient; accumulates `batch_loss * rows` into `d_epoch_loss`.
    #[allow(clippy::too_many_arguments)]
    pub fn bce_with_logits_grad_dev_f32(
        &self,
        mut d_logits: CuDevicePtr,
        mut d_target: CuDevicePtr,
        mut d_dlogits: CuDevicePtr,
        mut d_losses: CuDevicePtr,
        d_epoch_loss: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let n = rows * cols;
        let mut n_u64 = n as u64;
        let mut inv_n = 1.0f32 / (n as f32);
        let mut params: [*mut c_void; 6] = [
            (&mut d_logits as *mut CuDevicePtr).cast(),
            (&mut d_target as *mut CuDevicePtr).cast(),
            (&mut d_dlogits as *mut CuDevicePtr).cast(),
            (&mut d_losses as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut inv_n as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, ptx.bce_with_logits_grad_f32, n, 256, &mut params)?;
        self.reduce_sum_add_f32(d_losses, d_epoch_loss, n, 1.0f32 / (cols as f32))
    }

    /// Device-resident `RoutedLinear` forward (`[batch, in_f] -> [batch, out_f]`).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_linear_fwd_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_w: CuDevicePtr,
        mut d_b: CuDevicePtr,
        mut d_routes: CuDevicePtr,
        mut d_out: CuDevicePtr,
        bs: usize,
        in_f: usize,
        out_f: usize,
        num_routes: usize,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut bs_u64 = bs as u64;
        let mut in_u64 = in_f as u64;
        let mut out_u64 = out_f as u64;
        let mut nr_u64 = num_routes as u64;
        let mut params: [*mut c_void; 9] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_w as *mut CuDevicePtr).cast(),
            (&mut d_b as *mut CuDevicePtr).cast(),
            (&mut d_routes as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut bs_u64 as *mut u64).cast(),
            (&mut in_u64 as *mut u64).cast(),
            (&mut out_u64 as *mut u64).cast(),
            (&mut nr_u64 as *mut u64).cast(),
        ];
        launch_1d_async(
            self.rt,
            ptx.routed_linear_fwd_f32,
            bs * out_f,
            256,
            &mut params,
        )
    }

    /// Device-resident `RoutedLinear` backward (`dx`, `dw`, optional `db`).
    #[allow(clippy::too_many_arguments)]
    pub fn routed_linear_bwd_dev_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_x: CuDevicePtr,
        mut d_w: CuDevicePtr,
        mut d_routes: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        mut d_dw: CuDevicePtr,
        mut d_db: CuDevicePtr,
        bs: usize,
        in_f: usize,
        out_f: usize,
        num_routes: usize,
        need_dx: bool,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut bs_u64 = bs as u64;
        let mut in_u64 = in_f as u64;
        let mut out_u64 = out_f as u64;
        let mut nr_u64 = num_routes as u64;
        if need_dx {
            let mut params_dx: [*mut c_void; 8] = [
                (&mut d_dy as *mut CuDevicePtr).cast(),
                (&mut d_w as *mut CuDevicePtr).cast(),
                (&mut d_routes as *mut CuDevicePtr).cast(),
                (&mut d_dx as *mut CuDevicePtr).cast(),
                (&mut bs_u64 as *mut u64).cast(),
                (&mut in_u64 as *mut u64).cast(),
                (&mut out_u64 as *mut u64).cast(),
                (&mut nr_u64 as *mut u64).cast(),
            ];
            launch_1d_async(
                self.rt,
                ptx.routed_linear_bwd_dx_f32,
                bs * in_f,
                256,
                &mut params_dx,
            )?;
        }
        let mut params_dw: [*mut c_void; 8] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_routes as *mut CuDevicePtr).cast(),
            (&mut d_dw as *mut CuDevicePtr).cast(),
            (&mut bs_u64 as *mut u64).cast(),
            (&mut in_u64 as *mut u64).cast(),
            (&mut out_u64 as *mut u64).cast(),
            (&mut nr_u64 as *mut u64).cast(),
        ];
        launch_1d_async(
            self.rt,
            ptx.routed_linear_bwd_dw_f32,
            num_routes * out_f * in_f,
            256,
            &mut params_dw,
        )?;
        if d_db != 0 {
            let mut params_db: [*mut c_void; 6] = [
                (&mut d_dy as *mut CuDevicePtr).cast(),
                (&mut d_routes as *mut CuDevicePtr).cast(),
                (&mut d_db as *mut CuDevicePtr).cast(),
                (&mut bs_u64 as *mut u64).cast(),
                (&mut out_u64 as *mut u64).cast(),
                (&mut nr_u64 as *mut u64).cast(),
            ];
            launch_1d_async(
                self.rt,
                ptx.routed_linear_bwd_db_f32,
                num_routes * out_f,
                256,
                &mut params_db,
            )?;
        }
        Ok(())
    }

    /// Reduces `d_src[0..n]` and adds `sum * scale` into scalar `d_accum[0]` on GPU.
    pub fn reduce_sum_add_f32(
        &self,
        mut d_src: CuDevicePtr,
        mut d_accum: CuDevicePtr,
        n: usize,
        mut scale: f32,
    ) -> OchreResult<()> {
        let func = self.ptx()?.reduce_sum_add_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_accum as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        launch_grid_async(self.rt, func, 1, 256, &mut params)
    }

    /// Reduces sum-of-squares of `d_src[0..n]` and adds into scalar `d_accum[0]` on GPU.
    pub fn reduce_sum_sq_add_f32(
        &self,
        mut d_src: CuDevicePtr,
        mut d_accum: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.reduce_sum_sq_add_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 3] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_accum as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        let grid = n.div_ceil(1024).clamp(1, 256) as u32;
        launch_grid_async(self.rt, func, grid, 256, &mut params)
    }

    /// Scales `d_grad[0..n]` in-place by `max_norm / (sqrt(d_norm_sq[0]) + 1e-6)` if norm > max_norm.
    pub fn clip_scale_dev_f32(
        &self,
        mut d_grad: CuDevicePtr,
        mut d_norm_sq: CuDevicePtr,
        mut max_norm: f32,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.clip_scale_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_grad as *mut CuDevicePtr).cast(),
            (&mut d_norm_sq as *mut CuDevicePtr).cast(),
            (&mut max_norm as *mut f32).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Device-resident in-place AdamW step.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_dev_f32(
        &self,
        mut d_param: CuDevicePtr,
        mut d_grad: CuDevicePtr,
        mut d_m: CuDevicePtr,
        mut d_v: CuDevicePtr,
        n: usize,
        mut lr: f32,
        mut beta1: f32,
        mut beta2: f32,
        mut eps: f32,
        mut weight_decay: f32,
        step: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.adamw_step;
        let mut inv_bc1 = (1.0 / (1.0 - (beta1 as f64).powi(step as i32))) as f32;
        let mut inv_bc2 = (1.0 / (1.0 - (beta2 as f64).powi(step as i32))) as f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 12] = [
            (&mut d_param as *mut CuDevicePtr).cast(),
            (&mut d_grad as *mut CuDevicePtr).cast(),
            (&mut d_m as *mut CuDevicePtr).cast(),
            (&mut d_v as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut lr as *mut f32).cast(),
            (&mut beta1 as *mut f32).cast(),
            (&mut beta2 as *mut f32).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut weight_decay as *mut f32).cast(),
            (&mut inv_bc1 as *mut f32).cast(),
            (&mut inv_bc2 as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Device-resident Muon (MomentUm Orthogonalized by Newton-schulz) step for a 2D `[rows, cols]` weight matrix.
    /// Runs momentum/Nesterov, Frobenius normalization, quintic Newton-Schulz via cuBLAS (BF16 Tensor Cores when
    /// `dtype == DType::BF16`), and decoupled weight decay entirely in VRAM without host syncs (*≧ω≦*).
    #[allow(clippy::too_many_arguments)]
    pub fn muon_step_dev_f32(
        &mut self,
        mut d_param: CuDevicePtr,
        mut d_grad: CuDevicePtr,
        mut d_buf: CuDevicePtr,
        rows: usize,
        cols: usize,
        lr: f32,
        mut momentum: f32,
        nesterov: bool,
        ns_steps: usize,
        weight_decay: f32,
        dtype: DType,
    ) -> OchreResult<()> {
        let n = rows.saturating_mul(cols);
        if n == 0 {
            return Ok(());
        }
        let d_g_in = self.alloc_f32(n)?;
        let d_norm_sq = self.alloc_zeros_f32(1)?;

        // 1. Update momentum buffer & compute Nesterov/momentum gradient in-place on GPU
        {
            let func = self.ptx()?.muon_momentum_f32;
            let mut d_out_ptr = d_g_in.ptr();
            let mut n_u64 = n as u64;
            let mut nest_u32 = u32::from(nesterov);
            let mut params: [*mut c_void; 6] = [
                (&mut d_grad as *mut CuDevicePtr).cast(),
                (&mut d_buf as *mut CuDevicePtr).cast(),
                (&mut d_out_ptr as *mut CuDevicePtr).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut momentum as *mut f32).cast(),
                (&mut nest_u32 as *mut u32).cast(),
            ];
            launch_1d_async(self.rt, func, n, 256, &mut params)?;
        }

        // 2. Frobenius normalization on GPU: X = g_in / (||g_in||_F + 1e-7)
        self.reduce_sum_sq_add_f32(d_g_in.ptr(), d_norm_sq.ptr(), n)?;
        {
            let func = self.ptx()?.muon_norm_scale_f32;
            let mut d_x_ptr = d_g_in.ptr();
            let mut d_nsq_ptr = d_norm_sq.ptr();
            let mut n_u64 = n as u64;
            let mut params: [*mut c_void; 3] = [
                (&mut d_x_ptr as *mut CuDevicePtr).cast(),
                (&mut d_nsq_ptr as *mut CuDevicePtr).cast(),
                (&mut n_u64 as *mut u64).cast(),
            ];
            launch_1d_async(self.rt, func, n, 256, &mut params)?;
        }

        // 3. Transpose tall matrices so X @ X^T stays min(rows, cols) x min(rows, cols)
        let transposed = rows > cols;
        let (m, k_dim) = if transposed {
            (cols, rows)
        } else {
            (rows, cols)
        };
        let mut d_x = if transposed {
            let d_xt = self.alloc_f32(n)?;
            self.transpose_2d_f32(d_g_in.ptr(), d_xt.ptr(), rows, cols)?;
            d_xt
        } else {
            d_g_in
        };

        // 4. Quintic Newton-Schulz iterations via cuBLAS (BF16 Tensor Cores on Ampere/Hopper)
        const NS_A: f32 = 3.4445;
        const NS_B: f32 = -4.7750;
        const NS_C: f32 = 2.0315;
        let mm = m * m;
        let d_gram = self.alloc_f32(mm)?;
        let d_gram2 = self.alloc_f32(mm)?;
        let d_b = self.alloc_f32(mm)?;
        let mut d_x_next = self.alloc_f32(n)?;

        for _ in 0..ns_steps.max(1) {
            self.sgemm_dev(
                m,
                m,
                k_dim,
                d_x.ptr(),
                d_x.ptr(),
                d_gram.ptr(),
                false,
                true,
                1.0,
                0.0,
                dtype,
            )?;
            self.sgemm_dev(
                m,
                m,
                m,
                d_gram.ptr(),
                d_gram.ptr(),
                d_gram2.ptr(),
                false,
                false,
                1.0,
                0.0,
                dtype,
            )?;
            {
                let func = self.ptx()?.muon_poly_b_f32;
                let mut g_ptr = d_gram.ptr();
                let mut g2_ptr = d_gram2.ptr();
                let mut b_ptr = d_b.ptr();
                let mut mm_u64 = mm as u64;
                let mut coef_b = NS_B;
                let mut coef_c = NS_C;
                let mut params: [*mut c_void; 6] = [
                    (&mut g_ptr as *mut CuDevicePtr).cast(),
                    (&mut g2_ptr as *mut CuDevicePtr).cast(),
                    (&mut b_ptr as *mut CuDevicePtr).cast(),
                    (&mut mm_u64 as *mut u64).cast(),
                    (&mut coef_b as *mut f32).cast(),
                    (&mut coef_c as *mut f32).cast(),
                ];
                launch_1d_async(self.rt, func, mm, 256, &mut params)?;
            }
            self.copy_f32(d_x.ptr(), d_x_next.ptr(), n)?;
            self.sgemm_dev(
                m,
                k_dim,
                m,
                d_b.ptr(),
                d_x.ptr(),
                d_x_next.ptr(),
                false,
                false,
                1.0,
                NS_A,
                dtype,
            )?;
            std::mem::swap(&mut d_x, &mut d_x_next);
        }

        // 5. Transpose back if needed and apply decoupled weight decay + RMS-scaled Muon step
        let mut d_orth_ptr = if transposed {
            self.transpose_2d_f32(d_x.ptr(), d_x_next.ptr(), cols, rows)?;
            d_x_next.ptr()
        } else {
            d_x.ptr()
        };
        let rms_scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
        let mut decay = 1.0 - lr * weight_decay;
        let mut step_scale = lr * rms_scale;
        let mut n_u64 = n as u64;
        let func = self.ptx()?.muon_apply_f32;
        let mut params: [*mut c_void; 5] = [
            (&mut d_param as *mut CuDevicePtr).cast(),
            (&mut d_orth_ptr as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut decay as *mut f32).cast(),
            (&mut step_scale as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Device-resident blockwise 8-bit AdamW update (block size 256, ~4x smaller optimizer VRAM) (*≧ω≦*).
    /// Enables 7B from-scratch training on 1x A100 80 GB / G4 96 GB and 1B on T4 16 GB.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw8bit_step_dev_f32(
        &self,
        mut d_param: CuDevicePtr,
        mut d_grad: CuDevicePtr,
        mut d_m_q: CuDevicePtr,
        mut d_v_q: CuDevicePtr,
        mut d_m_scale: CuDevicePtr,
        mut d_v_scale: CuDevicePtr,
        n: usize,
        mut lr: f32,
        mut beta1: f32,
        mut beta2: f32,
        mut eps: f32,
        mut weight_decay: f32,
        step: usize,
    ) -> OchreResult<()> {
        if n == 0 {
            return Ok(());
        }
        let func = self.ptx()?.adamw8bit_step;
        let mut inv_bc1 = (1.0 / (1.0 - (beta1 as f64).powi(step as i32))) as f32;
        let mut inv_bc2 = (1.0 / (1.0 - (beta2 as f64).powi(step as i32))) as f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 14] = [
            (&mut d_param as *mut CuDevicePtr).cast(),
            (&mut d_grad as *mut CuDevicePtr).cast(),
            (&mut d_m_q as *mut CuDevicePtr).cast(),
            (&mut d_v_q as *mut CuDevicePtr).cast(),
            (&mut d_m_scale as *mut CuDevicePtr).cast(),
            (&mut d_v_scale as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut lr as *mut f32).cast(),
            (&mut beta1 as *mut f32).cast(),
            (&mut beta2 as *mut f32).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut weight_decay as *mut f32).cast(),
            (&mut inv_bc1 as *mut f32).cast(),
            (&mut inv_bc2 as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Device-resident in-place Adam step (coupled L2 weight decay).
    #[allow(clippy::too_many_arguments)]
    pub fn adam_step_dev_f32(
        &self,
        mut d_param: CuDevicePtr,
        mut d_grad: CuDevicePtr,
        mut d_m: CuDevicePtr,
        mut d_v: CuDevicePtr,
        n: usize,
        mut lr: f32,
        mut beta1: f32,
        mut beta2: f32,
        mut eps: f32,
        mut weight_decay: f32,
        step: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.adam_step_f32;
        let mut inv_bc1 = (1.0 / (1.0 - (beta1 as f64).powi(step as i32))) as f32;
        let mut inv_bc2 = (1.0 / (1.0 - (beta2 as f64).powi(step as i32))) as f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 12] = [
            (&mut d_param as *mut CuDevicePtr).cast(),
            (&mut d_grad as *mut CuDevicePtr).cast(),
            (&mut d_m as *mut CuDevicePtr).cast(),
            (&mut d_v as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut lr as *mut f32).cast(),
            (&mut beta1 as *mut f32).cast(),
            (&mut beta2 as *mut f32).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut weight_decay as *mut f32).cast(),
            (&mut inv_bc1 as *mut f32).cast(),
            (&mut inv_bc2 as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Device-resident in-place SGD step with momentum & L2 weight decay.
    #[allow(clippy::too_many_arguments)]
    pub fn sgd_step_dev_f32(
        &self,
        mut d_param: CuDevicePtr,
        mut d_grad: CuDevicePtr,
        mut d_vel: CuDevicePtr,
        n: usize,
        mut lr: f32,
        mut momentum: f32,
        mut weight_decay: f32,
    ) -> OchreResult<()> {
        let func = self.ptx()?.sgd_step_f32;
        let mut n_u64 = n as u64;
        let mut has_mom = u32::from(momentum > 0.0);
        let mut params: [*mut c_void; 8] = [
            (&mut d_param as *mut CuDevicePtr).cast(),
            (&mut d_grad as *mut CuDevicePtr).cast(),
            (&mut d_vel as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut lr as *mut f32).cast(),
            (&mut momentum as *mut f32).cast(),
            (&mut weight_decay as *mut f32).cast(),
            (&mut has_mom as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Device-resident im2col (auto-dispatches zero-`div.u64` 3D grid when dimensions fit).
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_dev_f32(
        &self,
        mut d_in: CuDevicePtr,
        mut d_col: CuDevicePtr,
        batch: usize,
        c: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        dil_h: usize,
        dil_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> OchreResult<()> {
        let spatial_out = out_h.saturating_mul(out_w);
        let col_width = c.saturating_mul(kh).saturating_mul(kw);
        let u32_lim = (u32::MAX as usize) / 2;
        if spatial_out > 0
            && col_width > 0
            && batch > 0
            && spatial_out <= 65535
            && batch <= 65535
            && batch.saturating_mul(spatial_out) <= u32_lim
            && batch.saturating_mul(c).saturating_mul(h) <= u32_lim
            && col_width <= u32_lim
            && h <= u32_lim
            && w <= u32_lim
        {
            let func = self.ptx()?.im2col_3d;
            let mut c32 = c as u32;
            let mut h32 = h as u32;
            let mut w32 = w as u32;
            let mut kh32 = kh as u32;
            let mut kw32 = kw as u32;
            let mut sh32 = stride_h as u32;
            let mut sw32 = stride_w as u32;
            let mut ph32 = pad_h as u32;
            let mut pw32 = pad_w as u32;
            let mut dh32 = dil_h as u32;
            let mut dw32 = dil_w as u32;
            let mut oh32 = out_h as u32;
            let mut ow32 = out_w as u32;
            let mut params: [*mut c_void; 15] = [
                (&mut d_in as *mut CuDevicePtr).cast(),
                (&mut d_col as *mut CuDevicePtr).cast(),
                (&mut c32 as *mut u32).cast(),
                (&mut h32 as *mut u32).cast(),
                (&mut w32 as *mut u32).cast(),
                (&mut kh32 as *mut u32).cast(),
                (&mut kw32 as *mut u32).cast(),
                (&mut sh32 as *mut u32).cast(),
                (&mut sw32 as *mut u32).cast(),
                (&mut ph32 as *mut u32).cast(),
                (&mut pw32 as *mut u32).cast(),
                (&mut dh32 as *mut u32).cast(),
                (&mut dw32 as *mut u32).cast(),
                (&mut oh32 as *mut u32).cast(),
                (&mut ow32 as *mut u32).cast(),
            ];
            return launch_grid_3d_async(
                self.rt,
                func,
                col_width.div_ceil(256) as u32,
                spatial_out as u32,
                batch as u32,
                256,
                &mut params,
            );
        }
        let func = self.ptx()?.im2col;
        let total = batch * out_h * out_w * c * kh * kw;
        let mut total_u64 = total as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut dh_u64 = dil_h as u64;
        let mut dw_u64 = dil_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 16] = [
            (&mut d_in as *mut CuDevicePtr).cast(),
            (&mut d_col as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut dh_u64 as *mut u64).cast(),
            (&mut dw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, total, 256, &mut params)
    }

    /// Device-resident col2im (auto-dispatches zero-`div.u64` 3D grid when dimensions fit).
    #[allow(clippy::too_many_arguments)]
    pub fn col2im_dev_f32(
        &self,
        mut d_col: CuDevicePtr,
        mut d_img: CuDevicePtr,
        batch: usize,
        c: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        dil_h: usize,
        dil_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> OchreResult<()> {
        let hw = h.saturating_mul(w);
        let col_width = c.saturating_mul(kh).saturating_mul(kw);
        let u32_lim = (u32::MAX as usize) / 2;
        if hw > 0
            && c > 0
            && batch > 0
            && c <= 65535
            && batch <= 65535
            && hw <= u32_lim
            && batch.saturating_mul(out_h).saturating_mul(out_w) <= u32_lim
            && batch.saturating_mul(c) <= u32_lim
            && col_width <= u32_lim
        {
            let func = self.ptx()?.col2im_3d;
            let mut c32 = c as u32;
            let mut h32 = h as u32;
            let mut w32 = w as u32;
            let mut kh32 = kh as u32;
            let mut kw32 = kw as u32;
            let mut sh32 = stride_h as u32;
            let mut sw32 = stride_w as u32;
            let mut ph32 = pad_h as u32;
            let mut pw32 = pad_w as u32;
            let mut dh32 = dil_h as u32;
            let mut dw32 = dil_w as u32;
            let mut oh32 = out_h as u32;
            let mut ow32 = out_w as u32;
            let mut params: [*mut c_void; 15] = [
                (&mut d_col as *mut CuDevicePtr).cast(),
                (&mut d_img as *mut CuDevicePtr).cast(),
                (&mut c32 as *mut u32).cast(),
                (&mut h32 as *mut u32).cast(),
                (&mut w32 as *mut u32).cast(),
                (&mut kh32 as *mut u32).cast(),
                (&mut kw32 as *mut u32).cast(),
                (&mut sh32 as *mut u32).cast(),
                (&mut sw32 as *mut u32).cast(),
                (&mut ph32 as *mut u32).cast(),
                (&mut pw32 as *mut u32).cast(),
                (&mut dh32 as *mut u32).cast(),
                (&mut dw32 as *mut u32).cast(),
                (&mut oh32 as *mut u32).cast(),
                (&mut ow32 as *mut u32).cast(),
            ];
            return launch_grid_3d_async(
                self.rt,
                func,
                hw.div_ceil(256) as u32,
                c as u32,
                batch as u32,
                256,
                &mut params,
            );
        }
        let func = self.ptx()?.col2im;
        let total_in = batch * c * h * w;
        let mut total_u64 = total_in as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut dh_u64 = dil_h as u64;
        let mut dw_u64 = dil_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 16] = [
            (&mut d_col as *mut CuDevicePtr).cast(),
            (&mut d_img as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut dh_u64 as *mut u64).cast(),
            (&mut dw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, total_in, 256, &mut params)
    }

    /// Transposes `[batch * spatial, c]` -> `[batch, c, spatial]` and optionally adds per-channel bias.
    #[allow(clippy::too_many_arguments)]
    pub fn nhwc_to_nchw_bias_dev_f32(
        &self,
        mut d_ymat: CuDevicePtr,
        mut d_bias: CuDevicePtr,
        mut d_out: CuDevicePtr,
        batch: usize,
        c: usize,
        spatial: usize,
        has_bias: bool,
    ) -> OchreResult<()> {
        let u32_lim = (u32::MAX as usize) / 2;
        if spatial > 0
            && c > 0
            && batch > 0
            && c <= 65535
            && batch <= 65535
            && batch.saturating_mul(spatial) <= u32_lim
            && batch.saturating_mul(c) <= u32_lim
        {
            let func = self.ptx()?.nhwc_to_nchw_bias_3d;
            let mut c32 = c as u32;
            let mut s32 = spatial as u32;
            let mut hb = u32::from(has_bias);
            let mut params: [*mut c_void; 6] = [
                (&mut d_ymat as *mut CuDevicePtr).cast(),
                (&mut d_bias as *mut CuDevicePtr).cast(),
                (&mut d_out as *mut CuDevicePtr).cast(),
                (&mut c32 as *mut u32).cast(),
                (&mut s32 as *mut u32).cast(),
                (&mut hb as *mut u32).cast(),
            ];
            return launch_grid_3d_async(
                self.rt,
                func,
                spatial.div_ceil(256) as u32,
                c as u32,
                batch as u32,
                256,
                &mut params,
            );
        }
        let func = self.ptx()?.nhwc_to_nchw_bias_f32;
        let mut b_u64 = batch as u64;
        let mut c_u64 = c as u64;
        let mut s_u64 = spatial as u64;
        let mut hb = u32::from(has_bias);
        let mut params: [*mut c_void; 7] = [
            (&mut d_ymat as *mut CuDevicePtr).cast(),
            (&mut d_bias as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut hb as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, batch * c * spatial, 256, &mut params)
    }

    /// Transposes `[batch, c, spatial]` -> `[batch * spatial, c]` on GPU.
    pub fn nchw_to_nhwc_dev_f32(
        &self,
        mut d_nchw: CuDevicePtr,
        mut d_nhwc: CuDevicePtr,
        batch: usize,
        c: usize,
        spatial: usize,
    ) -> OchreResult<()> {
        let u32_lim = (u32::MAX as usize) / 2;
        if spatial > 0
            && c > 0
            && batch > 0
            && c <= 65535
            && batch <= 65535
            && batch.saturating_mul(spatial) <= u32_lim
            && batch.saturating_mul(c) <= u32_lim
        {
            let func = self.ptx()?.nchw_to_nhwc_3d;
            let mut c32 = c as u32;
            let mut s32 = spatial as u32;
            let mut params: [*mut c_void; 4] = [
                (&mut d_nchw as *mut CuDevicePtr).cast(),
                (&mut d_nhwc as *mut CuDevicePtr).cast(),
                (&mut c32 as *mut u32).cast(),
                (&mut s32 as *mut u32).cast(),
            ];
            return launch_grid_3d_async(
                self.rt,
                func,
                spatial.div_ceil(256) as u32,
                c as u32,
                batch as u32,
                256,
                &mut params,
            );
        }
        let func = self.ptx()?.nchw_to_nhwc_f32;
        let mut b_u64 = batch as u64;
        let mut c_u64 = c as u64;
        let mut s_u64 = spatial as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut d_nchw as *mut CuDevicePtr).cast(),
            (&mut d_nhwc as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, batch * c * spatial, 256, &mut params)
    }

    /// Sums NCHW `[batch, c, spatial]` across `(batch, spatial)` into `d_db[c]` on GPU.
    pub fn sum_nchw_channel_dev_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_db: CuDevicePtr,
        batch: usize,
        c: usize,
        spatial: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.sum_nchw_channel_f32;
        let mut b_u64 = batch as u64;
        let mut c_u64 = c as u64;
        let mut s_u64 = spatial as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_db as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
        ];
        launch_grid_async(self.rt, func, c as u32, 256, &mut params)
    }

    /// Device-resident BatchNorm2d forward (training mode: computes stats, updates running stats, normalizes).
    #[allow(clippy::too_many_arguments)]
    pub fn batchnorm2d_fwd_train_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_beta: CuDevicePtr,
        mut d_rm: CuDevicePtr,
        mut d_rv: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_smean: CuDevicePtr,
        mut d_sinv: CuDevicePtr,
        batch: usize,
        c: usize,
        plane: usize,
        mut eps: f32,
        mut momentum: f32,
        has_affine: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.bn2d_fwd_train_f32;
        let mut b_u64 = batch as u64;
        let mut c_u64 = c as u64;
        let mut p_u64 = plane as u64;
        let mut ha = u32::from(has_affine);
        let mut params: [*mut c_void; 14] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_gamma as *mut CuDevicePtr).cast(),
            (&mut d_beta as *mut CuDevicePtr).cast(),
            (&mut d_rm as *mut CuDevicePtr).cast(),
            (&mut d_rv as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_smean as *mut CuDevicePtr).cast(),
            (&mut d_sinv as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut p_u64 as *mut u64).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut momentum as *mut f32).cast(),
            (&mut ha as *mut u32).cast(),
        ];
        launch_grid_async(self.rt, func, c as u32, 256, &mut params)
    }

    /// Device-resident BatchNorm2d forward (eval mode: uses running_mean / running_var).
    #[allow(clippy::too_many_arguments)]
    pub fn batchnorm2d_fwd_eval_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_beta: CuDevicePtr,
        mut d_rm: CuDevicePtr,
        mut d_rv: CuDevicePtr,
        mut d_out: CuDevicePtr,
        batch: usize,
        c: usize,
        plane: usize,
        mut eps: f32,
        has_affine: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.bn2d_fwd_eval_f32;
        let total = batch * c * plane;
        let mut total_u64 = total as u64;
        let mut c_u64 = c as u64;
        let mut p_u64 = plane as u64;
        let mut ha = u32::from(has_affine);
        let mut params: [*mut c_void; 11] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_gamma as *mut CuDevicePtr).cast(),
            (&mut d_beta as *mut CuDevicePtr).cast(),
            (&mut d_rm as *mut CuDevicePtr).cast(),
            (&mut d_rv as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut p_u64 as *mut u64).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut ha as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, total, 256, &mut params)
    }

    /// Device-resident BatchNorm2d backward (training mode).
    #[allow(clippy::too_many_arguments)]
    pub fn batchnorm2d_bwd_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_dy: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_smean: CuDevicePtr,
        mut d_sinv: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        mut d_dg: CuDevicePtr,
        mut d_db: CuDevicePtr,
        batch: usize,
        c: usize,
        plane: usize,
        has_affine: bool,
        need_dx: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.bn2d_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut c_u64 = c as u64;
        let mut p_u64 = plane as u64;
        let mut ha = u32::from(has_affine);
        let mut ndx = u32::from(need_dx);
        let mut params: [*mut c_void; 13] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_gamma as *mut CuDevicePtr).cast(),
            (&mut d_smean as *mut CuDevicePtr).cast(),
            (&mut d_sinv as *mut CuDevicePtr).cast(),
            (&mut d_dx as *mut CuDevicePtr).cast(),
            (&mut d_dg as *mut CuDevicePtr).cast(),
            (&mut d_db as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut p_u64 as *mut u64).cast(),
            (&mut ha as *mut u32).cast(),
            (&mut ndx as *mut u32).cast(),
        ];
        launch_grid_async(self.rt, func, c as u32, 256, &mut params)
    }

    /// Device-resident MaxPool2d forward.
    #[allow(clippy::too_many_arguments)]
    pub fn maxpool2d_fwd_dev_f32(
        &self,
        mut d_in: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_argmax: CuDevicePtr,
        batch: usize,
        c: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.max_pool2d;
        let total_out = batch * c * out_h * out_w;
        let mut total_u64 = total_out as u64;
        let mut c_u64 = c as u64;
        let mut h_u64 = h as u64;
        let mut w_u64 = w as u64;
        let mut kh_u64 = kh as u64;
        let mut kw_u64 = kw as u64;
        let mut sh_u64 = stride_h as u64;
        let mut sw_u64 = stride_w as u64;
        let mut ph_u64 = pad_h as u64;
        let mut pw_u64 = pad_w as u64;
        let mut oh_u64 = out_h as u64;
        let mut ow_u64 = out_w as u64;
        let mut params: [*mut c_void; 15] = [
            (&mut d_in as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_argmax as *mut CuDevicePtr).cast(),
            (&mut total_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut w_u64 as *mut u64).cast(),
            (&mut kh_u64 as *mut u64).cast(),
            (&mut kw_u64 as *mut u64).cast(),
            (&mut sh_u64 as *mut u64).cast(),
            (&mut sw_u64 as *mut u64).cast(),
            (&mut ph_u64 as *mut u64).cast(),
            (&mut pw_u64 as *mut u64).cast(),
            (&mut oh_u64 as *mut u64).cast(),
            (&mut ow_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, total_out, 256, &mut params)
    }

    /// Device-resident MaxPool2d backward (zeroes `d_dx` then scatters `d_dy` via atomic add).
    pub fn maxpool2d_bwd_dev_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_argmax: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        total_in: usize,
        total_out: usize,
    ) -> OchreResult<()> {
        self.fill_f32(d_dx, 0.0, total_in)?;
        let func = self.ptx()?.max_pool2d_bwd_f32;
        let mut to_u64 = total_out as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_argmax as *mut CuDevicePtr).cast(),
            (&mut d_dx as *mut CuDevicePtr).cast(),
            (&mut to_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, total_out, 256, &mut params)
    }

    /// Device-resident GlobalAvgPool2d forward.
    pub fn global_avg_pool2d_fwd_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_out: CuDevicePtr,
        bc_total: usize,
        plane: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.global_avg_pool2d_fwd_f32;
        let mut bc_u64 = bc_total as u64;
        let mut pl_u64 = plane as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut bc_u64 as *mut u64).cast(),
            (&mut pl_u64 as *mut u64).cast(),
        ];
        launch_grid_async(self.rt, func, bc_total as u32, 128, &mut params)
    }

    /// Device-resident GlobalAvgPool2d backward.
    pub fn global_avg_pool2d_bwd_dev_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        total_in: usize,
        plane: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.global_avg_pool2d_bwd_f32;
        let mut ti_u64 = total_in as u64;
        let mut pl_u64 = plane as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_dx as *mut CuDevicePtr).cast(),
            (&mut ti_u64 as *mut u64).cast(),
            (&mut pl_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, total_in, 256, &mut params)
    }

    /// Device-resident LayerNorm forward.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fwd_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_beta: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_mean: CuDevicePtr,
        mut d_rstd: CuDevicePtr,
        rows: usize,
        cols: usize,
        has_gamma: bool,
        has_beta: bool,
        mut eps: f32,
    ) -> OchreResult<()> {
        let func = self.ptx()?.row_layernorm;
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut hg = u32::from(has_gamma);
        let mut hb = u32::from(has_beta);
        let mut params: [*mut c_void; 11] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_gamma as *mut CuDevicePtr).cast(),
            (&mut d_beta as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_mean as *mut CuDevicePtr).cast(),
            (&mut d_rstd as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
            (&mut hg as *mut u32).cast(),
            (&mut hb as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        launch_1d_async(self.rt, func, rows, 128, &mut params)
    }

    /// Device-resident LayerNorm backward.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd_dev_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_x: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_mean: CuDevicePtr,
        mut d_rstd: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        mut d_dg: CuDevicePtr,
        mut d_db: CuDevicePtr,
        rows: usize,
        cols: usize,
        has_gamma: bool,
        has_beta: bool,
        need_dx: bool,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut hg = u32::from(has_gamma);
        let mut hb = u32::from(has_beta);
        if need_dx {
            let mut params: [*mut c_void; 9] = [
                (&mut d_dy as *mut CuDevicePtr).cast(),
                (&mut d_x as *mut CuDevicePtr).cast(),
                (&mut d_gamma as *mut CuDevicePtr).cast(),
                (&mut d_mean as *mut CuDevicePtr).cast(),
                (&mut d_rstd as *mut CuDevicePtr).cast(),
                (&mut d_dx as *mut CuDevicePtr).cast(),
                (&mut rows_u64 as *mut u64).cast(),
                (&mut cols_u64 as *mut u64).cast(),
                (&mut hg as *mut u32).cast(),
            ];
            launch_1d_async(
                self.rt,
                ptx.row_layernorm_bwd_dx_f32,
                rows,
                128,
                &mut params,
            )?;
        }
        if has_gamma || has_beta {
            let mut params: [*mut c_void; 10] = [
                (&mut d_dy as *mut CuDevicePtr).cast(),
                (&mut d_x as *mut CuDevicePtr).cast(),
                (&mut d_mean as *mut CuDevicePtr).cast(),
                (&mut d_rstd as *mut CuDevicePtr).cast(),
                (&mut d_dg as *mut CuDevicePtr).cast(),
                (&mut d_db as *mut CuDevicePtr).cast(),
                (&mut rows_u64 as *mut u64).cast(),
                (&mut cols_u64 as *mut u64).cast(),
                (&mut hg as *mut u32).cast(),
                (&mut hb as *mut u32).cast(),
            ];
            launch_1d_async(
                self.rt,
                ptx.row_layernorm_bwd_dgb_f32,
                cols,
                128,
                &mut params,
            )?;
        }
        Ok(())
    }

    /// Device-resident RMSNorm forward.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_rstd: CuDevicePtr,
        rows: usize,
        cols: usize,
        mut eps: f32,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        let mut hg = 1u32;
        let mut params: [*mut c_void; 8] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_gamma as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_rstd as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
            (&mut hg as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        if cols >= 128 {
            launch_grid_async(self.rt, ptx.row_rmsnorm_block, rows as u32, 256, &mut params)
        } else {
            launch_1d_async(self.rt, ptx.row_rmsnorm, rows, 128, &mut params)
        }
    }

    /// Device-resident RMSNorm backward.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_dev_f32(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_x: CuDevicePtr,
        mut d_gamma: CuDevicePtr,
        mut d_rstd: CuDevicePtr,
        mut d_dx: CuDevicePtr,
        mut d_dg: CuDevicePtr,
        rows: usize,
        cols: usize,
        need_dx: bool,
    ) -> OchreResult<()> {
        let ptx = self.ptx()?;
        let mut rows_u64 = rows as u64;
        let mut cols_u64 = cols as u64;
        if need_dx {
            let mut params: [*mut c_void; 7] = [
                (&mut d_dy as *mut CuDevicePtr).cast(),
                (&mut d_x as *mut CuDevicePtr).cast(),
                (&mut d_gamma as *mut CuDevicePtr).cast(),
                (&mut d_rstd as *mut CuDevicePtr).cast(),
                (&mut d_dx as *mut CuDevicePtr).cast(),
                (&mut rows_u64 as *mut u64).cast(),
                (&mut cols_u64 as *mut u64).cast(),
            ];
            if cols >= 128 {
                launch_grid_async(
                    self.rt,
                    ptx.row_rmsnorm_bwd_dx_block,
                    rows as u32,
                    256,
                    &mut params,
                )?;
            } else {
                launch_1d_async(self.rt, ptx.row_rmsnorm_bwd_dx_f32, rows, 128, &mut params)?;
            }
        }
        if rows >= 512 {
            self.fill_f32(d_dg, 0.0, cols)?;
            let gx = cols.div_ceil(128) as u32;
            let gy = rows.div_ceil(256).clamp(1, 32) as u32;
            let mut params: [*mut c_void; 6] = [
                (&mut d_dy as *mut CuDevicePtr).cast(),
                (&mut d_x as *mut CuDevicePtr).cast(),
                (&mut d_rstd as *mut CuDevicePtr).cast(),
                (&mut d_dg as *mut CuDevicePtr).cast(),
                (&mut rows_u64 as *mut u64).cast(),
                (&mut cols_u64 as *mut u64).cast(),
            ];
            return launch_grid_3d_async(self.rt, ptx.row_rmsnorm_bwd_dg_2d, gx, gy, 1, 128, &mut params);
        }
        let mut params: [*mut c_void; 6] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_rstd as *mut CuDevicePtr).cast(),
            (&mut d_dg as *mut CuDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut cols_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, ptx.row_rmsnorm_bwd_dg_f32, cols, 128, &mut params)
    }

    /// Device-resident inverted Dropout forward.
    #[allow(clippy::too_many_arguments)]
    pub fn dropout_fwd_dev_f32(
        &self,
        mut d_x: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_mask: CuDevicePtr,
        n: usize,
        mut p: f32,
        mut seed: u64,
    ) -> OchreResult<()> {
        let func = self.ptx()?.dropout_fwd_f32;
        let mut n_u64 = n as u64;
        let mut scale = 1.0f32 / (1.0f32 - p);
        let mut params: [*mut c_void; 7] = [
            (&mut d_x as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_mask as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut p as *mut f32).cast(),
            (&mut scale as *mut f32).cast(),
            (&mut seed as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// Alias for `rmsnorm_fwd_dev_f32` (VRAM-resident RMSNorm forward).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_fwd_dev(
        &self,
        d_x: CuDevicePtr,
        d_gamma: CuDevicePtr,
        d_out: CuDevicePtr,
        d_rstd: CuDevicePtr,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> OchreResult<()> {
        self.rmsnorm_fwd_dev_f32(d_x, d_gamma, d_out, d_rstd, rows, cols, eps)
    }

    /// Alias for `rmsnorm_bwd_dev_f32` (VRAM-resident RMSNorm backward).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_dev(
        &self,
        d_dy: CuDevicePtr,
        d_x: CuDevicePtr,
        d_gamma: CuDevicePtr,
        d_rstd: CuDevicePtr,
        d_dx: CuDevicePtr,
        d_dg: CuDevicePtr,
        rows: usize,
        cols: usize,
        need_dx: bool,
    ) -> OchreResult<()> {
        self.rmsnorm_bwd_dev_f32(d_dy, d_x, d_gamma, d_rstd, d_dx, d_dg, rows, cols, need_dx)
    }

    /// VRAM-resident embedding gather: `d_out[tok, :] = d_weight[d_ids[tok], :]`.
    pub fn embedding_gather_dev(
        &self,
        d_weight: CuDevicePtr,
        d_ids: CuDevicePtr,
        d_out: CuDevicePtr,
        num_tokens: usize,
        d_model: usize,
    ) -> OchreResult<()> {
        self.gather_rows_f32(d_weight, d_ids, d_out, num_tokens, d_model)
    }

    /// VRAM-resident embedding backward scatter-add: `d_dweight[d_ids[tok], :] += d_dy[tok, :]`.
    /// Caller should zero `d_dweight` before accumulation unless accumulating gradients.
    pub fn embedding_scatter_add_dev(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_ids: CuDevicePtr,
        mut d_dweight: CuDevicePtr,
        num_tokens: usize,
        d_model: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.embedding_scatter_add_f32;
        let mut nt_u64 = num_tokens as u64;
        let mut dm_u64 = d_model as u64;
        let mut params: [*mut c_void; 5] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_ids as *mut CuDevicePtr).cast(),
            (&mut d_dweight as *mut CuDevicePtr).cast(),
            (&mut nt_u64 as *mut u64).cast(),
            (&mut dm_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, num_tokens * d_model, 256, &mut params)
    }

    /// VRAM-resident transpose `[B, S, H, D]` -> `[B, H, S, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn bshd_to_bhsd_dev(
        &self,
        mut d_src: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.bshd_to_bhsd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = num_heads as u64;
        let mut d_u64 = head_dim as u64;
        let mut params: [*mut c_void; 6] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut d_u64 as *mut u64).cast(),
        ];
        launch_1d_async(
            self.rt,
            func,
            batch * seq_len * num_heads * head_dim,
            256,
            &mut params,
        )
    }

    /// VRAM-resident transpose `[B, H, S, D]` -> `[B, S, H, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn bhsd_to_bshd_dev(
        &self,
        mut d_src: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        batch: usize,
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.bhsd_to_bshd_f32;
        let mut b_u64 = batch as u64;
        let mut h_u64 = num_heads as u64;
        let mut s_u64 = seq_len as u64;
        let mut d_u64 = head_dim as u64;
        let mut params: [*mut c_void; 6] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut d_u64 as *mut u64).cast(),
        ];
        launch_1d_async(
            self.rt,
            func,
            batch * num_heads * seq_len * head_dim,
            256,
            &mut params,
        )
    }

    /// In-place VRAM-resident RoPE forward (`inverse=false`) or inverse/backward (`inverse=true`)
    /// on `[batch, num_heads, seq_len, head_dim]` using precomputed `[max_seq_len, head_dim/2]` cos/sin tables.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        mut d_data: CuDevicePtr,
        mut d_cos: CuDevicePtr,
        mut d_sin: CuDevicePtr,
        batch: usize,
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
        offset: usize,
        inverse: bool,
    ) -> OchreResult<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA RoPE head_dim={head_dim} must be positive and even ( >_< )"
            )));
        }
        let half = head_dim / 2;
        let total_pairs = batch * num_heads * seq_len * half;
        if total_pairs == 0 {
            return Ok(());
        }
        let func = self.ptx()?.rope_fwd_bwd_f32;
        let mut tp_u64 = total_pairs as u64;
        let mut s_u64 = seq_len as u64;
        let mut hd_u64 = half as u64;
        let mut off_u64 = offset as u64;
        let mut inv_u32 = u32::from(inverse);
        let mut params: [*mut c_void; 8] = [
            (&mut d_data as *mut CuDevicePtr).cast(),
            (&mut d_cos as *mut CuDevicePtr).cast(),
            (&mut d_sin as *mut CuDevicePtr).cast(),
            (&mut tp_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut hd_u64 as *mut u64).cast(),
            (&mut off_u64 as *mut u64).cast(),
            (&mut inv_u32 as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, total_pairs, 256, &mut params)
    }

    /// VRAM-resident fused SwiGLU forward: `d_out[i] = silu(d_gate[i]) * d_up[i]`.
    pub fn swiglu_fwd(
        &self,
        mut d_gate: CuDevicePtr,
        mut d_up: CuDevicePtr,
        mut d_out: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.swiglu_fwd_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_gate as *mut CuDevicePtr).cast(),
            (&mut d_up as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// VRAM-resident fused SwiGLU backward computing both `d_dgate` and `d_dup` in one kernel.
    pub fn swiglu_bwd(
        &self,
        mut d_dy: CuDevicePtr,
        mut d_gate: CuDevicePtr,
        mut d_up: CuDevicePtr,
        mut d_dgate: CuDevicePtr,
        mut d_dup: CuDevicePtr,
        n: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.swiglu_bwd_f32;
        let mut n_u64 = n as u64;
        let mut params: [*mut c_void; 6] = [
            (&mut d_dy as *mut CuDevicePtr).cast(),
            (&mut d_gate as *mut CuDevicePtr).cast(),
            (&mut d_up as *mut CuDevicePtr).cast(),
            (&mut d_dgate as *mut CuDevicePtr).cast(),
            (&mut d_dup as *mut CuDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, n, 256, &mut params)
    }

    /// VRAM-resident GQA-native FlashSDPA forward supporting causal masking and `kv_offset`.
    /// Uses batched cuBLAS + `ochre_sdpa_causal_softmax_f32` (0 K/V duplication) when `q_len * kv_len <= 512 * 512`,
    /// and tiled online-softmax PTX `ochre_flash_sdpa_fwd_f32` for larger sequences.
    /// `d_q`/`d_out`: `[B, H, q_len, D]`, `d_k`/`d_v`: `[B, H_kv, kv_len, D]`, `d_lse`: `[B, H, q_len]`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_fwd(
        &mut self,
        mut d_q: CuDevicePtr,
        mut d_k: CuDevicePtr,
        mut d_v: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_lse: CuDevicePtr,
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        causal: bool,
        kv_offset: usize,
    ) -> OchreResult<()> {
        if batch == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || q_len == 0 {
            return Ok(());
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA flash_sdpa_fwd num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads}) ( >_< )"
            )));
        }
        let total_q_rows = batch * num_heads * q_len;
        if kv_len == 0 {
            self.fill_f32(d_out, 0.0, total_q_rows * head_dim)?;
            self.fill_f32(d_lse, f32::NEG_INFINITY, total_q_rows)?;
            return Ok(());
        }
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let b_kv = batch * num_kv_heads;
        let g = num_heads / num_kv_heads;
        let m_q = g * q_len;
        let stride_q = m_q * head_dim;
        let stride_kv = kv_len * head_dim;
        let stride_s = m_q * kv_len;

        // Fast path: BF16 Tensor Core cublasGemmStridedBatchedEx + BF16 S (2x less HBM traffic, 312/989 TFLOPs)
        const SDPA_FWD_SCRATCH_MAX_BYTES: usize = 512 * 1024 * 1024;
        let slice_bytes_bf16 = stride_s.saturating_mul(2);
        if self.bf16_gemm_ex_ok
            && self.rt.cublas_gemm_strided_batched_ex.is_some()
            && q_len.saturating_mul(kv_len) >= 256 * 256
            && slice_bytes_bf16 > 0
            && slice_bytes_bf16 <= SDPA_FWD_SCRATCH_MAX_BYTES
        {
            let chunk_b = (SDPA_FWD_SCRATCH_MAX_BYTES / slice_bytes_bf16).clamp(1, b_kv);
            let q_elems = b_kv * stride_q;
            let kv_elems = b_kv * stride_kv;
            let d_q16 = self.alloc_bytes(q_elems * 2)?;
            let d_k16 = self.alloc_bytes(kv_elems * 2)?;
            let d_v16 = self.alloc_bytes(kv_elems * 2)?;
            let d_s16 = self.alloc_bytes(chunk_b * stride_s * 2)?;
            self.f32_to_bf16_dev(d_q, d_q16.ptr(), q_elems)?;
            self.f32_to_bf16_dev(d_k, d_k16.ptr(), kv_elems)?;
            self.f32_to_bf16_dev(d_v, d_v16.ptr(), kv_elems)?;
            let softmax_fn = self.ptx()?.sdpa_causal_softmax_bf16;
            let mut b0 = 0usize;
            let mut bf16_ok = true;
            while b0 < b_kv {
                let cb = (b_kv - b0).min(chunk_b);
                let q_off = d_q16.ptr() + (b0 * stride_q * 2) as u64;
                let k_off = d_k16.ptr() + (b0 * stride_kv * 2) as u64;
                let v_off = d_v16.ptr() + (b0 * stride_kv * 2) as u64;
                let out_off = d_out + (b0 * stride_q * 4) as u64;
                let mut lse_off = d_lse + (b0 * m_q * 4) as u64;

                if self
                    .sgemm_strided_batched_bf16_dev(
                        m_q,
                        kv_len,
                        head_dim,
                        q_off,
                        stride_q,
                        k_off,
                        stride_kv,
                        d_s16.ptr(),
                        stride_s,
                        cb,
                        false,
                        true,
                        scale,
                        0.0,
                        true,
                    )
                    .is_err()
                {
                    self.bf16_gemm_ex_ok = false;
                    bf16_ok = false;
                    break;
                }

                let mut d_s_ptr = d_s16.ptr();
                let mut tr_u64 = (cb * m_q) as u64;
                let mut ql_u64 = q_len as u64;
                let mut kvl_u64 = kv_len as u64;
                let mut causal_u32 = u32::from(causal);
                let mut kvo_u64 = kv_offset as u64;
                let mut sm_params: [*mut c_void; 7] = [
                    (&mut d_s_ptr as *mut CuDevicePtr).cast(),
                    (&mut lse_off as *mut CuDevicePtr).cast(),
                    (&mut tr_u64 as *mut u64).cast(),
                    (&mut ql_u64 as *mut u64).cast(),
                    (&mut kvl_u64 as *mut u64).cast(),
                    (&mut causal_u32 as *mut u32).cast(),
                    (&mut kvo_u64 as *mut u64).cast(),
                ];
                launch_grid_async(
                    self.rt,
                    softmax_fn,
                    (cb * m_q) as u32,
                    256,
                    &mut sm_params,
                )?;

                self.sgemm_strided_batched_bf16_dev(
                    m_q,
                    head_dim,
                    kv_len,
                    d_s16.ptr(),
                    stride_s,
                    v_off,
                    stride_kv,
                    out_off,
                    stride_q,
                    cb,
                    false,
                    false,
                    1.0,
                    0.0,
                    false,
                )?;
                b0 += cb;
            }
            if bf16_ok {
                return Ok(());
            }
        }

        let slice_bytes = stride_s.saturating_mul(4);
        if slice_bytes > 0 && slice_bytes <= SDPA_FWD_SCRATCH_MAX_BYTES {
            let chunk_b = (SDPA_FWD_SCRATCH_MAX_BYTES / slice_bytes).clamp(1, b_kv);
            let d_s = self.alloc_f32(chunk_b * stride_s)?;
            let softmax_fn = self.ptx()?.sdpa_causal_softmax_f32;
            let mut b0 = 0usize;
            while b0 < b_kv {
                let cb = (b_kv - b0).min(chunk_b);
                let q_off = d_q + (b0 * stride_q * 4) as u64;
                let k_off = d_k + (b0 * stride_kv * 4) as u64;
                let v_off = d_v + (b0 * stride_kv * 4) as u64;
                let out_off = d_out + (b0 * stride_q * 4) as u64;
                let mut lse_off = d_lse + (b0 * m_q * 4) as u64;

                self.sgemm_strided_batched_dev(
                    m_q,
                    kv_len,
                    head_dim,
                    q_off,
                    stride_q,
                    k_off,
                    stride_kv,
                    d_s.ptr(),
                    stride_s,
                    cb,
                    false,
                    true,
                    scale,
                    0.0,
                )?;

                let mut d_s_ptr = d_s.ptr();
                let mut tr_u64 = (cb * m_q) as u64;
                let mut ql_u64 = q_len as u64;
                let mut kvl_u64 = kv_len as u64;
                let mut causal_u32 = u32::from(causal);
                let mut kvo_u64 = kv_offset as u64;
                let mut sm_params: [*mut c_void; 7] = [
                    (&mut d_s_ptr as *mut CuDevicePtr).cast(),
                    (&mut lse_off as *mut CuDevicePtr).cast(),
                    (&mut tr_u64 as *mut u64).cast(),
                    (&mut ql_u64 as *mut u64).cast(),
                    (&mut kvl_u64 as *mut u64).cast(),
                    (&mut causal_u32 as *mut u32).cast(),
                    (&mut kvo_u64 as *mut u64).cast(),
                ];
                launch_grid_async(
                    self.rt,
                    softmax_fn,
                    (cb * m_q) as u32,
                    128,
                    &mut sm_params,
                )?;

                self.sgemm_strided_batched_dev(
                    m_q,
                    head_dim,
                    kv_len,
                    d_s.ptr(),
                    stride_s,
                    v_off,
                    stride_kv,
                    out_off,
                    stride_q,
                    cb,
                    false,
                    false,
                    1.0,
                    0.0,
                )?;
                b0 += cb;
            }
            return Ok(());
        }

        let func = self.ptx()?.flash_sdpa_fwd_f32;
        let mut tqr_u64 = total_q_rows as u64;
        let mut nh_u64 = num_heads as u64;
        let mut nkvh_u64 = num_kv_heads as u64;
        let mut ql_u64 = q_len as u64;
        let mut kvl_u64 = kv_len as u64;
        let mut hd_u64 = head_dim as u64;
        let mut causal_u32 = u32::from(causal);
        let mut kvo_u64 = kv_offset as u64;
        let mut scale_arg = scale;
        let mut params: [*mut c_void; 14] = [
            (&mut d_q as *mut CuDevicePtr).cast(),
            (&mut d_k as *mut CuDevicePtr).cast(),
            (&mut d_v as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_lse as *mut CuDevicePtr).cast(),
            (&mut tqr_u64 as *mut u64).cast(),
            (&mut nh_u64 as *mut u64).cast(),
            (&mut nkvh_u64 as *mut u64).cast(),
            (&mut ql_u64 as *mut u64).cast(),
            (&mut kvl_u64 as *mut u64).cast(),
            (&mut hd_u64 as *mut u64).cast(),
            (&mut causal_u32 as *mut u32).cast(),
            (&mut kvo_u64 as *mut u64).cast(),
            (&mut scale_arg as *mut f32).cast(),
        ];
        launch_grid_async(self.rt, func, total_q_rows as u32, 64, &mut params)
    }

    /// VRAM-resident GQA-native FlashSDPA backward supporting causal masking and `kv_offset`.
    /// Uses batched cuBLAS + `ochre_sdpa_bwd_ds_f32` (0 K/V duplication) when `q_len * kv_len <= 512 * 512`,
    /// and tiled PTX `ochre_flash_sdpa_bwd_{dq,dkv}_f32` for larger sequences.
    /// `d_row_scratch` must have capacity for `batch * num_heads * q_len` `f32` elements on the tiled path.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sdpa_bwd(
        &mut self,
        mut d_do: CuDevicePtr,
        mut d_q: CuDevicePtr,
        mut d_k: CuDevicePtr,
        mut d_v: CuDevicePtr,
        mut d_out: CuDevicePtr,
        mut d_lse: CuDevicePtr,
        mut d_row_scratch: CuDevicePtr,
        mut d_dq: CuDevicePtr,
        mut d_dk: CuDevicePtr,
        mut d_dv: CuDevicePtr,
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        causal: bool,
        kv_offset: usize,
    ) -> OchreResult<()> {
        if batch == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        if !num_heads.is_multiple_of(num_kv_heads) {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA flash_sdpa_bwd num_heads ({num_heads}) not divisible by num_kv_heads ({num_kv_heads}) ( >_< )"
            )));
        }
        if q_len == 0 || kv_len == 0 {
            self.fill_f32(d_dq, 0.0, batch * num_heads * q_len * head_dim)?;
            self.fill_f32(d_dk, 0.0, batch * num_kv_heads * kv_len * head_dim)?;
            self.fill_f32(d_dv, 0.0, batch * num_kv_heads * kv_len * head_dim)?;
            return Ok(());
        }
        let total_q_rows = batch * num_heads * q_len;
        let mut scale = 1.0f32 / (head_dim as f32).sqrt();
        let b_kv = batch * num_kv_heads;
        let g = num_heads / num_kv_heads;
        let m_q = g * q_len;
        let stride_q = m_q * head_dim;
        let stride_kv = kv_len * head_dim;
        let stride_s = m_q * kv_len;
        const SDPA_BWD_SCRATCH_MAX_BYTES: usize = 512 * 1024 * 1024;
        let pair_slice_bytes_bf16 = stride_s.saturating_mul(4);
        if self.bf16_gemm_ex_ok
            && self.rt.cublas_gemm_strided_batched_ex.is_some()
            && q_len.saturating_mul(kv_len) >= 256 * 256
            && pair_slice_bytes_bf16 > 0
            && pair_slice_bytes_bf16 <= SDPA_BWD_SCRATCH_MAX_BYTES
        {
            let chunk_b = (SDPA_BWD_SCRATCH_MAX_BYTES / pair_slice_bytes_bf16).clamp(1, b_kv);
            let q_elems = b_kv * stride_q;
            let kv_elems = b_kv * stride_kv;
            let d_q16 = self.alloc_bytes(q_elems * 2)?;
            let d_do16 = self.alloc_bytes(q_elems * 2)?;
            let d_k16 = self.alloc_bytes(kv_elems * 2)?;
            let d_v16 = self.alloc_bytes(kv_elems * 2)?;
            let d_s16 = self.alloc_bytes(chunk_b * stride_s * 2)?;
            let d_dp16 = self.alloc_bytes(chunk_b * stride_s * 2)?;
            self.f32_to_bf16_dev(d_q, d_q16.ptr(), q_elems)?;
            self.f32_to_bf16_dev(d_do, d_do16.ptr(), q_elems)?;
            self.f32_to_bf16_dev(d_k, d_k16.ptr(), kv_elems)?;
            self.f32_to_bf16_dev(d_v, d_v16.ptr(), kv_elems)?;
            let ds_fn = self.ptx()?.sdpa_bwd_ds_bf16;
            let mut b0 = 0usize;
            let mut bf16_ok = true;
            while b0 < b_kv {
                let cb = (b_kv - b0).min(chunk_b);
                let mut do_f32_off = d_do + (b0 * stride_q * 4) as u64;
                let mut out_f32_off = d_out + (b0 * stride_q * 4) as u64;
                let q16_off = d_q16.ptr() + (b0 * stride_q * 2) as u64;
                let do16_off = d_do16.ptr() + (b0 * stride_q * 2) as u64;
                let k16_off = d_k16.ptr() + (b0 * stride_kv * 2) as u64;
                let v16_off = d_v16.ptr() + (b0 * stride_kv * 2) as u64;
                let dq_off = d_dq + (b0 * stride_q * 4) as u64;
                let dk_off = d_dk + (b0 * stride_kv * 4) as u64;
                let dv_off = d_dv + (b0 * stride_kv * 4) as u64;
                let mut lse_off = d_lse + (b0 * m_q * 4) as u64;

                if self
                    .sgemm_strided_batched_bf16_dev(
                        m_q,
                        kv_len,
                        head_dim,
                        q16_off,
                        stride_q,
                        k16_off,
                        stride_kv,
                        d_s16.ptr(),
                        stride_s,
                        cb,
                        false,
                        true,
                        scale,
                        0.0,
                        true,
                    )
                    .is_err()
                {
                    self.bf16_gemm_ex_ok = false;
                    bf16_ok = false;
                    break;
                }
                self.sgemm_strided_batched_bf16_dev(
                    m_q,
                    kv_len,
                    head_dim,
                    do16_off,
                    stride_q,
                    v16_off,
                    stride_kv,
                    d_dp16.ptr(),
                    stride_s,
                    cb,
                    false,
                    true,
                    1.0,
                    0.0,
                    true,
                )?;

                let mut d_s_ptr = d_s16.ptr();
                let mut d_dp_ptr = d_dp16.ptr();
                let mut tr_u64 = (cb * m_q) as u64;
                let mut ql_u64 = q_len as u64;
                let mut kvl_u64 = kv_len as u64;
                let mut hd_u64 = head_dim as u64;
                let mut causal_u32 = u32::from(causal);
                let mut kvo_u64 = kv_offset as u64;
                let mut ds_params: [*mut c_void; 12] = [
                    (&mut do_f32_off as *mut CuDevicePtr).cast(),
                    (&mut out_f32_off as *mut CuDevicePtr).cast(),
                    (&mut d_s_ptr as *mut CuDevicePtr).cast(),
                    (&mut d_dp_ptr as *mut CuDevicePtr).cast(),
                    (&mut lse_off as *mut CuDevicePtr).cast(),
                    (&mut tr_u64 as *mut u64).cast(),
                    (&mut ql_u64 as *mut u64).cast(),
                    (&mut kvl_u64 as *mut u64).cast(),
                    (&mut hd_u64 as *mut u64).cast(),
                    (&mut causal_u32 as *mut u32).cast(),
                    (&mut kvo_u64 as *mut u64).cast(),
                    (&mut scale as *mut f32).cast(),
                ];
                launch_grid_async(self.rt, ds_fn, (cb * m_q) as u32, 256, &mut ds_params)?;

                self.sgemm_strided_batched_bf16_dev(
                    kv_len,
                    head_dim,
                    m_q,
                    d_s16.ptr(),
                    stride_s,
                    do16_off,
                    stride_q,
                    dv_off,
                    stride_kv,
                    cb,
                    true,
                    false,
                    1.0,
                    0.0,
                    false,
                )?;
                self.sgemm_strided_batched_bf16_dev(
                    m_q,
                    head_dim,
                    kv_len,
                    d_dp16.ptr(),
                    stride_s,
                    k16_off,
                    stride_kv,
                    dq_off,
                    stride_q,
                    cb,
                    false,
                    false,
                    1.0,
                    0.0,
                    false,
                )?;
                self.sgemm_strided_batched_bf16_dev(
                    kv_len,
                    head_dim,
                    m_q,
                    d_dp16.ptr(),
                    stride_s,
                    q16_off,
                    stride_q,
                    dk_off,
                    stride_kv,
                    cb,
                    true,
                    false,
                    1.0,
                    0.0,
                    false,
                )?;
                b0 += cb;
            }
            if bf16_ok {
                return Ok(());
            }
        }

        let pair_slice_bytes = stride_s.saturating_mul(8);
        if pair_slice_bytes > 0 && pair_slice_bytes <= SDPA_BWD_SCRATCH_MAX_BYTES {
            let chunk_b = (SDPA_BWD_SCRATCH_MAX_BYTES / pair_slice_bytes).clamp(1, b_kv);
            let d_s = self.alloc_f32(chunk_b * stride_s)?;
            let d_dp = self.alloc_f32(chunk_b * stride_s)?;
            let ds_fn = self.ptx()?.sdpa_bwd_ds_f32;
            let mut b0 = 0usize;
            while b0 < b_kv {
                let cb = (b_kv - b0).min(chunk_b);
                let mut do_off = d_do + (b0 * stride_q * 4) as u64;
                let mut out_off = d_out + (b0 * stride_q * 4) as u64;
                let q_off = d_q + (b0 * stride_q * 4) as u64;
                let dq_off = d_dq + (b0 * stride_q * 4) as u64;
                let k_off = d_k + (b0 * stride_kv * 4) as u64;
                let v_off = d_v + (b0 * stride_kv * 4) as u64;
                let dk_off = d_dk + (b0 * stride_kv * 4) as u64;
                let dv_off = d_dv + (b0 * stride_kv * 4) as u64;
                let mut lse_off = d_lse + (b0 * m_q * 4) as u64;

                self.sgemm_strided_batched_dev(
                    m_q,
                    kv_len,
                    head_dim,
                    q_off,
                    stride_q,
                    k_off,
                    stride_kv,
                    d_s.ptr(),
                    stride_s,
                    cb,
                    false,
                    true,
                    scale,
                    0.0,
                )?;
                self.sgemm_strided_batched_dev(
                    m_q,
                    kv_len,
                    head_dim,
                    do_off,
                    stride_q,
                    v_off,
                    stride_kv,
                    d_dp.ptr(),
                    stride_s,
                    cb,
                    false,
                    true,
                    1.0,
                    0.0,
                )?;

                let mut d_s_ptr = d_s.ptr();
                let mut d_dp_ptr = d_dp.ptr();
                let mut tr_u64 = (cb * m_q) as u64;
                let mut ql_u64 = q_len as u64;
                let mut kvl_u64 = kv_len as u64;
                let mut hd_u64 = head_dim as u64;
                let mut causal_u32 = u32::from(causal);
                let mut kvo_u64 = kv_offset as u64;
                let mut ds_params: [*mut c_void; 12] = [
                    (&mut do_off as *mut CuDevicePtr).cast(),
                    (&mut out_off as *mut CuDevicePtr).cast(),
                    (&mut d_s_ptr as *mut CuDevicePtr).cast(),
                    (&mut d_dp_ptr as *mut CuDevicePtr).cast(),
                    (&mut lse_off as *mut CuDevicePtr).cast(),
                    (&mut tr_u64 as *mut u64).cast(),
                    (&mut ql_u64 as *mut u64).cast(),
                    (&mut kvl_u64 as *mut u64).cast(),
                    (&mut hd_u64 as *mut u64).cast(),
                    (&mut causal_u32 as *mut u32).cast(),
                    (&mut kvo_u64 as *mut u64).cast(),
                    (&mut scale as *mut f32).cast(),
                ];
                launch_grid_async(self.rt, ds_fn, (cb * m_q) as u32, 128, &mut ds_params)?;

                self.sgemm_strided_batched_dev(
                    kv_len,
                    head_dim,
                    m_q,
                    d_s.ptr(),
                    stride_s,
                    do_off,
                    stride_q,
                    dv_off,
                    stride_kv,
                    cb,
                    true,
                    false,
                    1.0,
                    0.0,
                )?;
                self.sgemm_strided_batched_dev(
                    m_q,
                    head_dim,
                    kv_len,
                    d_dp.ptr(),
                    stride_s,
                    k_off,
                    stride_kv,
                    dq_off,
                    stride_q,
                    cb,
                    false,
                    false,
                    1.0,
                    0.0,
                )?;
                self.sgemm_strided_batched_dev(
                    kv_len,
                    head_dim,
                    m_q,
                    d_dp.ptr(),
                    stride_s,
                    q_off,
                    stride_q,
                    dk_off,
                    stride_kv,
                    cb,
                    true,
                    false,
                    1.0,
                    0.0,
                )?;
                b0 += cb;
            }
            return Ok(());
        }

        let ptx = self.ptx()?;
        let total_kv_rows = batch * num_kv_heads * kv_len;
        let mut tqr_u64 = total_q_rows as u64;
        let mut tkvr_u64 = total_kv_rows as u64;
        let mut nh_u64 = num_heads as u64;
        let mut nkvh_u64 = num_kv_heads as u64;
        let mut ql_u64 = q_len as u64;
        let mut kvl_u64 = kv_len as u64;
        let mut hd_u64 = head_dim as u64;
        let mut causal_u32 = u32::from(causal);
        let mut kvo_u64 = kv_offset as u64;

        let mut dq_params: [*mut c_void; 17] = [
            (&mut d_do as *mut CuDevicePtr).cast(),
            (&mut d_q as *mut CuDevicePtr).cast(),
            (&mut d_k as *mut CuDevicePtr).cast(),
            (&mut d_v as *mut CuDevicePtr).cast(),
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_lse as *mut CuDevicePtr).cast(),
            (&mut d_row_scratch as *mut CuDevicePtr).cast(),
            (&mut d_dq as *mut CuDevicePtr).cast(),
            (&mut tqr_u64 as *mut u64).cast(),
            (&mut nh_u64 as *mut u64).cast(),
            (&mut nkvh_u64 as *mut u64).cast(),
            (&mut ql_u64 as *mut u64).cast(),
            (&mut kvl_u64 as *mut u64).cast(),
            (&mut hd_u64 as *mut u64).cast(),
            (&mut causal_u32 as *mut u32).cast(),
            (&mut kvo_u64 as *mut u64).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        launch_grid_async(
            self.rt,
            ptx.flash_sdpa_bwd_dq_f32,
            total_q_rows as u32,
            64,
            &mut dq_params,
        )?;

        let mut dkv_params: [*mut c_void; 17] = [
            (&mut d_do as *mut CuDevicePtr).cast(),
            (&mut d_q as *mut CuDevicePtr).cast(),
            (&mut d_k as *mut CuDevicePtr).cast(),
            (&mut d_v as *mut CuDevicePtr).cast(),
            (&mut d_lse as *mut CuDevicePtr).cast(),
            (&mut d_row_scratch as *mut CuDevicePtr).cast(),
            (&mut d_dk as *mut CuDevicePtr).cast(),
            (&mut d_dv as *mut CuDevicePtr).cast(),
            (&mut tkvr_u64 as *mut u64).cast(),
            (&mut nh_u64 as *mut u64).cast(),
            (&mut nkvh_u64 as *mut u64).cast(),
            (&mut ql_u64 as *mut u64).cast(),
            (&mut kvl_u64 as *mut u64).cast(),
            (&mut hd_u64 as *mut u64).cast(),
            (&mut causal_u32 as *mut u32).cast(),
            (&mut kvo_u64 as *mut u64).cast(),
            (&mut scale as *mut f32).cast(),
        ];
        launch_grid_async(
            self.rt,
            ptx.flash_sdpa_bwd_dkv_f32,
            total_kv_rows as u32,
            64,
            &mut dkv_params,
        )
    }

    /// VRAM-resident fused Elman RNN timestep forward.
    #[allow(clippy::too_many_arguments)]
    pub fn rnn_step_fwd_dev(
        &self,
        mut d_x_proj: CuDevicePtr,
        mut d_h_proj: CuDevicePtr,
        mut d_bias: CuDevicePtr,
        mut d_h_cur: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        t: usize,
        dir_off: usize,
        is_relu: bool,
        has_bias: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.rnn_step_fwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut t_u64 = t as u64;
        let mut doff_u64 = dir_off as u64;
        let mut nonlin = u32::from(is_relu);
        let mut hb = u32::from(has_bias);
        let mut params: [*mut c_void; 13] = [
            (&mut d_x_proj as *mut CuDevicePtr).cast(),
            (&mut d_h_proj as *mut CuDevicePtr).cast(),
            (&mut d_bias as *mut CuDevicePtr).cast(),
            (&mut d_h_cur as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut t_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut nonlin as *mut u32).cast(),
            (&mut hb as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, batch * h, 256, &mut params)
    }

    /// VRAM-resident fused Elman RNN timestep backward.
    #[allow(clippy::too_many_arguments)]
    pub fn rnn_step_bwd_dev(
        &self,
        mut d_out: CuDevicePtr,
        mut d_dh_next: CuDevicePtr,
        mut d_h_cur: CuDevicePtr,
        mut d_da_step: CuDevicePtr,
        mut d_da_all: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        t: usize,
        dir_off: usize,
        is_relu: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.rnn_step_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut t_u64 = t as u64;
        let mut doff_u64 = dir_off as u64;
        let mut nonlin = u32::from(is_relu);
        let mut params: [*mut c_void; 12] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_dh_next as *mut CuDevicePtr).cast(),
            (&mut d_h_cur as *mut CuDevicePtr).cast(),
            (&mut d_da_step as *mut CuDevicePtr).cast(),
            (&mut d_da_all as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut t_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut nonlin as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, batch * h, 256, &mut params)
    }

    /// VRAM-resident fused GRU 3-gate timestep forward.
    #[allow(clippy::too_many_arguments)]
    pub fn gru_step_fwd_dev(
        &self,
        mut d_gi_all: CuDevicePtr,
        mut d_gh: CuDevicePtr,
        mut d_biases: CuDevicePtr,
        mut d_h_prev: CuDevicePtr,
        mut d_h_cur: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        mut d_r_out: CuDevicePtr,
        mut d_z_out: CuDevicePtr,
        mut d_n_out: CuDevicePtr,
        mut d_ghn_out: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        t: usize,
        dir_off: usize,
        save_cache: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.gru_step_fwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut t_u64 = t as u64;
        let mut doff_u64 = dir_off as u64;
        let mut sc = u32::from(save_cache);
        let mut params: [*mut c_void; 17] = [
            (&mut d_gi_all as *mut CuDevicePtr).cast(),
            (&mut d_gh as *mut CuDevicePtr).cast(),
            (&mut d_biases as *mut CuDevicePtr).cast(),
            (&mut d_h_prev as *mut CuDevicePtr).cast(),
            (&mut d_h_cur as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut d_r_out as *mut CuDevicePtr).cast(),
            (&mut d_z_out as *mut CuDevicePtr).cast(),
            (&mut d_n_out as *mut CuDevicePtr).cast(),
            (&mut d_ghn_out as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut t_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut sc as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, batch * h, 256, &mut params)
    }

    /// VRAM-resident fused GRU 3-gate timestep backward (updates `d_dh_next` in-place with `dh * z`).
    #[allow(clippy::too_many_arguments)]
    pub fn gru_step_bwd_dev(
        &self,
        mut d_out: CuDevicePtr,
        mut d_dh_next: CuDevicePtr,
        mut d_h_prev: CuDevicePtr,
        mut d_r: CuDevicePtr,
        mut d_z: CuDevicePtr,
        mut d_n: CuDevicePtr,
        mut d_ghn: CuDevicePtr,
        mut d_dgi_all: CuDevicePtr,
        mut d_dgh_step: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        t: usize,
        dir_off: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.gru_step_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut t_u64 = t as u64;
        let mut doff_u64 = dir_off as u64;
        let mut params: [*mut c_void; 15] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_dh_next as *mut CuDevicePtr).cast(),
            (&mut d_h_prev as *mut CuDevicePtr).cast(),
            (&mut d_r as *mut CuDevicePtr).cast(),
            (&mut d_z as *mut CuDevicePtr).cast(),
            (&mut d_n as *mut CuDevicePtr).cast(),
            (&mut d_ghn as *mut CuDevicePtr).cast(),
            (&mut d_dgi_all as *mut CuDevicePtr).cast(),
            (&mut d_dgh_step as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut t_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, batch * h, 256, &mut params)
    }

    /// VRAM-resident fused LSTM 4-gate timestep forward.
    #[allow(clippy::too_many_arguments)]
    pub fn lstm_step_fwd_dev(
        &self,
        mut d_gi_all: CuDevicePtr,
        mut d_gh: CuDevicePtr,
        mut d_b_total: CuDevicePtr,
        mut d_c_prev: CuDevicePtr,
        mut d_h_cur: CuDevicePtr,
        mut d_c_cur: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        mut d_i_out: CuDevicePtr,
        mut d_f_out: CuDevicePtr,
        mut d_g_out: CuDevicePtr,
        mut d_o_out: CuDevicePtr,
        mut d_tc_out: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        t: usize,
        dir_off: usize,
        save_cache: bool,
    ) -> OchreResult<()> {
        let func = self.ptx()?.lstm_step_fwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut t_u64 = t as u64;
        let mut doff_u64 = dir_off as u64;
        let mut sc = u32::from(save_cache);
        let mut params: [*mut c_void; 19] = [
            (&mut d_gi_all as *mut CuDevicePtr).cast(),
            (&mut d_gh as *mut CuDevicePtr).cast(),
            (&mut d_b_total as *mut CuDevicePtr).cast(),
            (&mut d_c_prev as *mut CuDevicePtr).cast(),
            (&mut d_h_cur as *mut CuDevicePtr).cast(),
            (&mut d_c_cur as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut d_i_out as *mut CuDevicePtr).cast(),
            (&mut d_f_out as *mut CuDevicePtr).cast(),
            (&mut d_g_out as *mut CuDevicePtr).cast(),
            (&mut d_o_out as *mut CuDevicePtr).cast(),
            (&mut d_tc_out as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut t_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut sc as *mut u32).cast(),
        ];
        launch_1d_async(self.rt, func, batch * h, 256, &mut params)
    }

    /// VRAM-resident fused LSTM 4-gate timestep backward (updates `d_dc_next` in-place with `dc * fv`).
    #[allow(clippy::too_many_arguments)]
    pub fn lstm_step_bwd_dev(
        &self,
        mut d_out: CuDevicePtr,
        mut d_dh_next: CuDevicePtr,
        mut d_dc_next: CuDevicePtr,
        mut d_c_prev: CuDevicePtr,
        mut d_i: CuDevicePtr,
        mut d_f: CuDevicePtr,
        mut d_g: CuDevicePtr,
        mut d_o: CuDevicePtr,
        mut d_tc: CuDevicePtr,
        mut d_dg_all: CuDevicePtr,
        mut d_dg_step: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        t: usize,
        dir_off: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.lstm_step_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut t_u64 = t as u64;
        let mut doff_u64 = dir_off as u64;
        let mut params: [*mut c_void; 17] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_dh_next as *mut CuDevicePtr).cast(),
            (&mut d_dc_next as *mut CuDevicePtr).cast(),
            (&mut d_c_prev as *mut CuDevicePtr).cast(),
            (&mut d_i as *mut CuDevicePtr).cast(),
            (&mut d_f as *mut CuDevicePtr).cast(),
            (&mut d_g as *mut CuDevicePtr).cast(),
            (&mut d_o as *mut CuDevicePtr).cast(),
            (&mut d_tc as *mut CuDevicePtr).cast(),
            (&mut d_dg_all as *mut CuDevicePtr).cast(),
            (&mut d_dg_step as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut t_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, batch * h, 256, &mut params)
    }

    /// Out-of-place 2D transpose `[rows, cols] -> [cols, rows]` in VRAM for coalesced access.
    pub fn transpose_2d_f32(
        &self,
        mut d_src: CuDevicePtr,
        mut d_dst: CuDevicePtr,
        rows: usize,
        cols: usize,
    ) -> OchreResult<()> {
        let func = self.ptx()?.transpose_2d_f32;
        let mut r_u64 = rows as u64;
        let mut c_u64 = cols as u64;
        let mut params: [*mut c_void; 4] = [
            (&mut d_src as *mut CuDevicePtr).cast(),
            (&mut d_dst as *mut CuDevicePtr).cast(),
            (&mut r_u64 as *mut u64).cast(),
            (&mut c_u64 as *mut u64).cast(),
        ];
        launch_1d_async(self.rt, func, rows * cols, 256, &mut params)
    }

    /// Persistent full-sequence Elman RNN forward kernel (`H <= 256`, 1 launch for all `seq_len` steps).
    #[allow(clippy::too_many_arguments)]
    pub fn rnn_seq_fwd_dev(
        &self,
        mut d_x_proj: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_bias: CuDevicePtr,
        mut d_h0: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_hn: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
        is_relu: bool,
        has_bias: bool,
        save_cache: bool,
    ) -> OchreResult<()> {
        if crate::backends::cuda_rnn_ptx::try_launch_rnn_seq_fwd_bt2(
            self,
            d_x_proj,
            d_w_hh,
            d_bias,
            d_h0,
            d_all_h,
            d_hn,
            d_layer_out,
            batch,
            seq_len,
            h,
            out_dim,
            dir_off,
            dir,
            is_relu,
            has_bias,
            save_cache,
        )? {
            return Ok(());
        }
        let func = self.ptx()?.rnn_seq_fwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut nonlin_u32 = u32::from(is_relu);
        let mut hb_u32 = u32::from(has_bias);
        let mut sc_u32 = u32::from(save_cache);
        let mut params: [*mut c_void; 16] = [
            (&mut d_x_proj as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_bias as *mut CuDevicePtr).cast(),
            (&mut d_h0 as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_hn as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
            (&mut nonlin_u32 as *mut u32).cast(),
            (&mut hb_u32 as *mut u32).cast(),
            (&mut sc_u32 as *mut u32).cast(),
        ];
        launch_seq_2d_async(self.rt, func, batch, h, &mut params)
    }

    /// Persistent full-sequence Elman RNN backward kernel (`H <= 256`, 1 launch for all `seq_len` steps).
    #[allow(clippy::too_many_arguments)]
    pub fn rnn_seq_bwd_dev(
        &self,
        mut d_out: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_dgh_steps: CuDevicePtr,
        mut d_dgi_all: CuDevicePtr,
        mut d_dh_next_io: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
        is_relu: bool,
    ) -> OchreResult<()> {
        if crate::backends::cuda_rnn_ptx::try_launch_rnn_seq_bwd_bt2(
            self,
            d_out,
            d_w_hh,
            d_all_h,
            d_dgh_steps,
            d_dgi_all,
            d_dh_next_io,
            batch,
            seq_len,
            h,
            out_dim,
            dir_off,
            dir,
            is_relu,
        )? {
            return Ok(());
        }
        let func = self.ptx()?.rnn_seq_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut nonlin_u32 = u32::from(is_relu);
        let mut params: [*mut c_void; 13] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_dgh_steps as *mut CuDevicePtr).cast(),
            (&mut d_dgi_all as *mut CuDevicePtr).cast(),
            (&mut d_dh_next_io as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
            (&mut nonlin_u32 as *mut u32).cast(),
        ];
        launch_seq_2d_async(self.rt, func, batch, h, &mut params)
    }

    /// Persistent full-sequence GRU forward kernel (`H <= 256`, 1 launch for all `seq_len` steps).
    #[allow(clippy::too_many_arguments)]
    pub fn gru_seq_fwd_dev(
        &self,
        mut d_gi_all: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_biases: CuDevicePtr,
        mut d_h0: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_hn: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        mut d_r_all: CuDevicePtr,
        mut d_z_all: CuDevicePtr,
        mut d_n_all: CuDevicePtr,
        mut d_ghn_all: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
        save_cache: bool,
    ) -> OchreResult<()> {
        if crate::backends::cuda_rnn_ptx::try_launch_gru_seq_fwd_bt2(
            self,
            d_gi_all,
            d_w_hh,
            d_biases,
            d_h0,
            d_all_h,
            d_hn,
            d_layer_out,
            d_r_all,
            d_z_all,
            d_n_all,
            d_ghn_all,
            batch,
            seq_len,
            h,
            out_dim,
            dir_off,
            dir,
            save_cache,
        )? {
            return Ok(());
        }
        let func = self.ptx()?.gru_seq_fwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut sc_u32 = u32::from(save_cache);
        let mut params: [*mut c_void; 18] = [
            (&mut d_gi_all as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_biases as *mut CuDevicePtr).cast(),
            (&mut d_h0 as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_hn as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut d_r_all as *mut CuDevicePtr).cast(),
            (&mut d_z_all as *mut CuDevicePtr).cast(),
            (&mut d_n_all as *mut CuDevicePtr).cast(),
            (&mut d_ghn_all as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
            (&mut sc_u32 as *mut u32).cast(),
        ];
        launch_seq_2d_async(self.rt, func, batch, h, &mut params)
    }

    /// Persistent full-sequence GRU backward kernel (`H <= 256`, 1 launch for all `seq_len` steps).
    #[allow(clippy::too_many_arguments)]
    pub fn gru_seq_bwd_dev(
        &self,
        mut d_out: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_r_all: CuDevicePtr,
        mut d_z_all: CuDevicePtr,
        mut d_n_all: CuDevicePtr,
        mut d_ghn_all: CuDevicePtr,
        mut d_dgi_all: CuDevicePtr,
        mut d_dgh_steps: CuDevicePtr,
        mut d_dh_next_io: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
    ) -> OchreResult<()> {
        if crate::backends::cuda_rnn_ptx::try_launch_gru_seq_bwd_bt2(
            self,
            d_out,
            d_w_hh,
            d_all_h,
            d_r_all,
            d_z_all,
            d_n_all,
            d_ghn_all,
            d_dgi_all,
            d_dgh_steps,
            d_dh_next_io,
            batch,
            seq_len,
            h,
            out_dim,
            dir_off,
            dir,
        )? {
            return Ok(());
        }
        let func = self.ptx()?.gru_seq_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut params: [*mut c_void; 16] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_r_all as *mut CuDevicePtr).cast(),
            (&mut d_z_all as *mut CuDevicePtr).cast(),
            (&mut d_n_all as *mut CuDevicePtr).cast(),
            (&mut d_ghn_all as *mut CuDevicePtr).cast(),
            (&mut d_dgi_all as *mut CuDevicePtr).cast(),
            (&mut d_dgh_steps as *mut CuDevicePtr).cast(),
            (&mut d_dh_next_io as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
        ];
        launch_seq_2d_async(self.rt, func, batch, h, &mut params)
    }

    /// Persistent full-sequence LSTM forward kernel (`H <= 256`, 1 launch for all `seq_len` steps).
    #[allow(clippy::too_many_arguments)]
    pub fn lstm_seq_fwd_dev(
        &self,
        mut d_gi_all: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_b_total: CuDevicePtr,
        mut d_h0: CuDevicePtr,
        mut d_c0: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_all_c: CuDevicePtr,
        mut d_hn: CuDevicePtr,
        mut d_cn: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        mut d_i_all: CuDevicePtr,
        mut d_f_all: CuDevicePtr,
        mut d_g_all: CuDevicePtr,
        mut d_o_all: CuDevicePtr,
        mut d_tc_all: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
        save_cache: bool,
    ) -> OchreResult<()> {
        if crate::backends::cuda_rnn_ptx::try_launch_lstm_seq_fwd_bt2(
            self,
            d_gi_all,
            d_w_hh,
            d_b_total,
            d_h0,
            d_c0,
            d_all_h,
            d_all_c,
            d_hn,
            d_cn,
            d_layer_out,
            d_i_all,
            d_f_all,
            d_g_all,
            d_o_all,
            d_tc_all,
            batch,
            seq_len,
            h,
            out_dim,
            dir_off,
            dir,
            save_cache,
        )? {
            return Ok(());
        }
        let func = self.ptx()?.lstm_seq_fwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut sc_u32 = u32::from(save_cache);
        let mut params: [*mut c_void; 22] = [
            (&mut d_gi_all as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_b_total as *mut CuDevicePtr).cast(),
            (&mut d_h0 as *mut CuDevicePtr).cast(),
            (&mut d_c0 as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_all_c as *mut CuDevicePtr).cast(),
            (&mut d_hn as *mut CuDevicePtr).cast(),
            (&mut d_cn as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut d_i_all as *mut CuDevicePtr).cast(),
            (&mut d_f_all as *mut CuDevicePtr).cast(),
            (&mut d_g_all as *mut CuDevicePtr).cast(),
            (&mut d_o_all as *mut CuDevicePtr).cast(),
            (&mut d_tc_all as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
            (&mut sc_u32 as *mut u32).cast(),
        ];
        launch_seq_2d_async(self.rt, func, batch, h, &mut params)
    }

    /// Persistent full-sequence LSTM backward kernel (`H <= 256`, 1 launch for all `seq_len` steps).
    #[allow(clippy::too_many_arguments)]
    pub fn lstm_seq_bwd_dev(
        &self,
        mut d_out: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_all_c: CuDevicePtr,
        mut d_i_all: CuDevicePtr,
        mut d_f_all: CuDevicePtr,
        mut d_g_all: CuDevicePtr,
        mut d_o_all: CuDevicePtr,
        mut d_tc_all: CuDevicePtr,
        mut d_dg_all: CuDevicePtr,
        mut d_dg_steps: CuDevicePtr,
        mut d_dh_next_io: CuDevicePtr,
        mut d_dc_next_io: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
    ) -> OchreResult<()> {
        if crate::backends::cuda_rnn_ptx::try_launch_lstm_seq_bwd_bt2(
            self,
            d_out,
            d_w_hh,
            d_all_c,
            d_i_all,
            d_f_all,
            d_g_all,
            d_o_all,
            d_tc_all,
            d_dg_all,
            d_dg_steps,
            d_dh_next_io,
            d_dc_next_io,
            batch,
            seq_len,
            h,
            out_dim,
            dir_off,
            dir,
        )? {
            return Ok(());
        }
        let func = self.ptx()?.lstm_seq_bwd_f32;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut params: [*mut c_void; 18] = [
            (&mut d_out as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_all_c as *mut CuDevicePtr).cast(),
            (&mut d_i_all as *mut CuDevicePtr).cast(),
            (&mut d_f_all as *mut CuDevicePtr).cast(),
            (&mut d_g_all as *mut CuDevicePtr).cast(),
            (&mut d_o_all as *mut CuDevicePtr).cast(),
            (&mut d_tc_all as *mut CuDevicePtr).cast(),
            (&mut d_dg_all as *mut CuDevicePtr).cast(),
            (&mut d_dg_steps as *mut CuDevicePtr).cast(),
            (&mut d_dh_next_io as *mut CuDevicePtr).cast(),
            (&mut d_dc_next_io as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
        ];
        launch_seq_2d_async(self.rt, func, batch, h, &mut params)
    }

    fn try_launch_cooperative(
        &self,
        gpu_id: usize,
        func: CuFunction,
        grid_x: u32,
        block_x: u32,
        params: &mut [*mut c_void],
    ) -> bool {
        let Some(api) = self.rt.coop_api else {
            return false;
        };
        if grid_x == 0 || block_x == 0 {
            return false;
        }
        let mut dev: i32 = 0;
        let mut coop_ok: i32 = 0;
        let mut num_sms: i32 = 0;
        let mut blocks_per_sm: i32 = 0;
        // SAFETY: Queries device attributes and occupancy for `func` on bound CUDA context.
        unsafe {
            if (api.cu_device_get)(&mut dev, gpu_id as i32) != CUDA_SUCCESS
                || (api.cu_device_get_attribute)(
                    &mut coop_ok,
                    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
                    dev,
                ) != CUDA_SUCCESS
                || coop_ok == 0
                || (api.cu_device_get_attribute)(
                    &mut num_sms,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                ) != CUDA_SUCCESS
                || (api.cu_occupancy_max_active_blocks)(&mut blocks_per_sm, func, block_x as i32, 0)
                    != CUDA_SUCCESS
                || num_sms <= 0
                || blocks_per_sm <= 0
            {
                return false;
            }
            let max_grid = (num_sms as u64).saturating_mul(blocks_per_sm as u64);
            if (grid_x as u64) > max_grid {
                return false;
            }
            let stream = ACTIVE_CAPTURE_STREAM.with(std::cell::Cell::get);
            (api.cu_launch_cooperative_kernel)(
                func,
                grid_x,
                1,
                1,
                block_x,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
            ) == CUDA_SUCCESS
        }
    }

    /// Cooperative persistent GRU forward (`H <= 128`, `H % 4 == 0`, `batch * 4 <= 512`):
    /// pins `W_hh` in shared memory (0 L2 reloads across timesteps, 1 launch).
    /// Returns `Ok(true)` if launched cooperatively, `Ok(false)` to fall back.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gru_coop_fwd_dev(
        &self,
        gpu_id: usize,
        mut d_gi_all: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_biases: CuDevicePtr,
        mut d_h0: CuDevicePtr,
        mut d_h_a: CuDevicePtr,
        mut d_h_b: CuDevicePtr,
        mut d_bar: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_hn: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        mut d_r_all: CuDevicePtr,
        mut d_z_all: CuDevicePtr,
        mut d_n_all: CuDevicePtr,
        mut d_ghn_all: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
        save_cache: bool,
    ) -> OchreResult<bool> {
        if h == 0 || h > 128 || !h.is_multiple_of(4) || batch < 8 || batch * 4 > 512 {
            return Ok(false);
        }
        let func = self.ptx()?.gru_coop_fwd_f32;
        self.fill_f32(d_bar, 0.0, 1)?;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut sc_u32 = u32::from(save_cache);
        let mut params: [*mut c_void; 21] = [
            (&mut d_gi_all as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_biases as *mut CuDevicePtr).cast(),
            (&mut d_h0 as *mut CuDevicePtr).cast(),
            (&mut d_h_a as *mut CuDevicePtr).cast(),
            (&mut d_h_b as *mut CuDevicePtr).cast(),
            (&mut d_bar as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_hn as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut d_r_all as *mut CuDevicePtr).cast(),
            (&mut d_z_all as *mut CuDevicePtr).cast(),
            (&mut d_n_all as *mut CuDevicePtr).cast(),
            (&mut d_ghn_all as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
            (&mut sc_u32 as *mut u32).cast(),
        ];
        Ok(self.try_launch_cooperative(
            gpu_id,
            func,
            (h / 4) as u32,
            (batch * 4) as u32,
            &mut params,
        ))
    }

    /// Cooperative persistent LSTM forward (`H <= 128`, `H % 4 == 0`, `batch * 4 <= 512`):
    /// pins `W_hh` in shared memory (0 L2 reloads across timesteps, 1 launch).
    /// Returns `Ok(true)` if launched cooperatively, `Ok(false)` to fall back.
    #[allow(clippy::too_many_arguments)]
    pub fn try_lstm_coop_fwd_dev(
        &self,
        gpu_id: usize,
        mut d_gi_all: CuDevicePtr,
        mut d_w_hh: CuDevicePtr,
        mut d_b_total: CuDevicePtr,
        mut d_h0: CuDevicePtr,
        mut d_c0: CuDevicePtr,
        mut d_h_a: CuDevicePtr,
        mut d_h_b: CuDevicePtr,
        mut d_bar: CuDevicePtr,
        mut d_all_h: CuDevicePtr,
        mut d_all_c: CuDevicePtr,
        mut d_hn: CuDevicePtr,
        mut d_cn: CuDevicePtr,
        mut d_layer_out: CuDevicePtr,
        mut d_i_all: CuDevicePtr,
        mut d_f_all: CuDevicePtr,
        mut d_g_all: CuDevicePtr,
        mut d_o_all: CuDevicePtr,
        mut d_tc_all: CuDevicePtr,
        batch: usize,
        seq_len: usize,
        h: usize,
        out_dim: usize,
        dir_off: usize,
        dir: usize,
        save_cache: bool,
    ) -> OchreResult<bool> {
        if h == 0 || h > 128 || !h.is_multiple_of(4) || batch < 8 || batch * 4 > 512 {
            return Ok(false);
        }
        let func = self.ptx()?.lstm_coop_fwd_f32;
        self.fill_f32(d_bar, 0.0, 1)?;
        let mut b_u64 = batch as u64;
        let mut s_u64 = seq_len as u64;
        let mut h_u64 = h as u64;
        let mut od_u64 = out_dim as u64;
        let mut doff_u64 = dir_off as u64;
        let mut dir_u32 = dir as u32;
        let mut sc_u32 = u32::from(save_cache);
        let mut params: [*mut c_void; 25] = [
            (&mut d_gi_all as *mut CuDevicePtr).cast(),
            (&mut d_w_hh as *mut CuDevicePtr).cast(),
            (&mut d_b_total as *mut CuDevicePtr).cast(),
            (&mut d_h0 as *mut CuDevicePtr).cast(),
            (&mut d_c0 as *mut CuDevicePtr).cast(),
            (&mut d_h_a as *mut CuDevicePtr).cast(),
            (&mut d_h_b as *mut CuDevicePtr).cast(),
            (&mut d_bar as *mut CuDevicePtr).cast(),
            (&mut d_all_h as *mut CuDevicePtr).cast(),
            (&mut d_all_c as *mut CuDevicePtr).cast(),
            (&mut d_hn as *mut CuDevicePtr).cast(),
            (&mut d_cn as *mut CuDevicePtr).cast(),
            (&mut d_layer_out as *mut CuDevicePtr).cast(),
            (&mut d_i_all as *mut CuDevicePtr).cast(),
            (&mut d_f_all as *mut CuDevicePtr).cast(),
            (&mut d_g_all as *mut CuDevicePtr).cast(),
            (&mut d_o_all as *mut CuDevicePtr).cast(),
            (&mut d_tc_all as *mut CuDevicePtr).cast(),
            (&mut b_u64 as *mut u64).cast(),
            (&mut s_u64 as *mut u64).cast(),
            (&mut h_u64 as *mut u64).cast(),
            (&mut od_u64 as *mut u64).cast(),
            (&mut doff_u64 as *mut u64).cast(),
            (&mut dir_u32 as *mut u32).cast(),
            (&mut sc_u32 as *mut u32).cast(),
        ];
        Ok(self.try_launch_cooperative(
            gpu_id,
            func,
            (h / 4) as u32,
            (batch * 4) as u32,
            &mut params,
        ))
    }
}

/// CUDA fused dequant-GEMV supporting `BF16`, `F16`, `Q8_0`, and `Q4_0` via runtime `sm_50` PTX (*≧ω≦*).
/// Returns `None` cleanly when CUDA is unavailable, below dispatch threshold, or for `Q4_K`/`Q6_K`/`Q5_0`/`Q5_K`/`NF4`/`F32`
/// so CPU SIMD+Rayon fallback executes seamlessly.
pub fn cuda_quant_matvec_f32(
    gpu_id: usize,
    mat_data: &[u8],
    rows: usize,
    cols: usize,
    qtype: QuantType,
    x: &[f32],
    out: &mut [f32],
) -> Option<OchreResult<()>> {
    if rows == 0 || cols == 0 {
        return Some(Ok(()));
    }
    match qtype {
        QuantType::BF16 | QuantType::F16 | QuantType::Q8_0 | QuantType::Q4_0 => {}
        QuantType::F32
        | QuantType::Q4_K
        | QuantType::Q6_K
        | QuantType::Q5_0
        | QuantType::Q5_K
        | QuantType::NF4 => return None,
    }
    if rows.saturating_mul(cols) < MIN_CUDA_NN_ELEMENTS {
        return None;
    }

    with_vram_session(gpu_id, |sess| {
        if x.len() != cols {
            return Err(OchreError::MatvecDimensionMismatch { cols, len: x.len() });
        }
        if out.len() != rows {
            return Err(OchreError::DimensionMismatch {
                expected_rows: rows,
                expected_cols: 1,
                actual_rows: out.len(),
                actual_cols: 1,
            });
        }
        let expected_bytes = rows.checked_mul(qtype.row_bytes(cols)?).ok_or_else(|| {
            OchreError::InvalidParameter("CUDA quant matvec byte size overflow ( >_< )".to_string())
        })?;
        if mat_data.len() != expected_bytes {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA quant matvec expected {expected_bytes} bytes, got {} ( >_< )",
                mat_data.len()
            )));
        }

        let mut _transient_w: Option<CudaDeviceBuf> = None;
        let d_w = if mat_data.len() <= sess.weight_cache_max_bytes() {
            sess.upload_cached_bytes(mat_data, qtype.to_tag() as u64)?
        } else {
            let buf = sess.alloc_bytes(mat_data.len())?;
            htod_bytes(sess.driver, buf.ptr(), mat_data)?;
            let ptr = buf.ptr();
            _transient_w = Some(buf);
            ptr
        };

        let d_x = sess.upload_f32(x)?;
        let d_out = sess.alloc_f32(rows)?;
        sess.quant_matvec_dev(d_w, d_x.ptr(), d_out.ptr(), rows, cols, qtype)?;
        sess.sync()?;
        sess.dtoh_f32(out, &d_out)?;
        Ok(())
    })
}

/// O(1) pointer + length + sampled-content hash for immutable quantized weight buffers (＾▽＾).
/// Avoids scanning hundreds of megabytes on CPU per matvec while still detecting pointer reuse.
#[inline]
fn sample_hash_u8_slice(src: &[u8], tag: u64) -> (usize, u64, u64) {
    let n = src.len();
    let ptr = src.as_ptr() as u64;
    let mut h1: u64 = 0xcbf29ce484222325 ^ tag.wrapping_mul(0x9e3779b97f4a7c15) ^ ptr;
    let mut h2: u64 =
        0x9e3779b97f4a7c15 ^ (n as u64).wrapping_mul(0x100000001b3) ^ ptr.rotate_left(27);
    let sample_offsets = [0usize, n / 2, n.saturating_sub(64)];
    for &start in &sample_offsets {
        let end = (start + 64).min(n);
        for chunk in src[start..end].chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            let w = u64::from_le_bytes(buf);
            h1 = (h1 ^ w).wrapping_mul(0x100000001b3);
            h2 = h2
                .wrapping_add(w.rotate_left(19))
                .wrapping_mul(0x9e3779b97f4a7c15);
        }
    }
    (n, h1, h2)
}

/// Fast dual-64-bit content hash over an `f32` slice for VRAM weight caching (4 floats/iter).
#[inline]
pub(crate) fn hash_f32_slice(src: &[f32]) -> (usize, u64, u64) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    let (chunks, rem) = src.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        let w0 = (a.to_bits() as u64) | ((b.to_bits() as u64) << 32);
        let w1 = (c.to_bits() as u64) | ((d.to_bits() as u64) << 32);
        h1 = (h1 ^ w0).wrapping_mul(0x100000001b3);
        h2 = (h2 ^ w1).wrapping_mul(0x94d049bb133111eb);
        h1 = h1.rotate_left(23);
        h2 = h2.rotate_left(29);
    }
    for &v in rem {
        let bits = v.to_bits() as u64;
        h1 = (h1 ^ bits).wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_add(bits.wrapping_mul(0xbf58476d1ce4e5b9));
    }
    (src.len(), h1, h2)
}

// ============================================================================
// High-Level VRAM-Resident FlashAttention & RNN / GRU / LSTM Runners
// ============================================================================

/// Host wrapper for VRAM-resident CUDA FlashAttention forward.
/// Returns `None` if CUDA is unavailable (graceful CPU fallback).
#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_attention_fwd(
    gpu_id: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    causal: bool,
    kv_offset: usize,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>)>> {
    if batch == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || q_len == 0 {
        return None;
    }
    with_vram_session(gpu_id, |sess| {
        let d_q = sess.upload_f32(q)?;
        let d_k = sess.upload_f32(k)?;
        let d_v = sess.upload_f32(v)?;
        let out_len = batch * num_heads * q_len * head_dim;
        let lse_len = batch * num_heads * q_len;
        let d_out = sess.alloc_f32(out_len)?;
        let d_lse = sess.alloc_f32(lse_len)?;
        sess.flash_sdpa_fwd(
            d_q.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            d_out.ptr(),
            d_lse.ptr(),
            batch,
            num_heads,
            num_kv_heads,
            q_len,
            kv_len,
            head_dim,
            causal,
            kv_offset,
        )?;
        let mut out = vec![0.0f32; out_len];
        let mut lse = vec![0.0f32; lse_len];
        sess.dtoh_f32(&mut out, &d_out)?;
        sess.dtoh_f32(&mut lse, &d_lse)?;
        Ok((out, lse))
    })
}

/// Host wrapper for VRAM-resident CUDA FlashAttention backward.
/// Returns `None` if CUDA is unavailable (graceful CPU fallback).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cuda_flash_attention_bwd(
    gpu_id: usize,
    d_out: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &[f32],
    lse: &[f32],
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    causal: bool,
    kv_offset: usize,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
    if batch == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return None;
    }
    with_vram_session(gpu_id, |sess| {
        let d_do = sess.upload_f32(d_out)?;
        let d_q = sess.upload_f32(q)?;
        let d_k = sess.upload_f32(k)?;
        let d_v = sess.upload_f32(v)?;
        let d_o = sess.upload_f32(out)?;
        let d_lse = sess.upload_f32(lse)?;
        let d_row = sess.alloc_f32(batch * num_heads * q_len)?;
        let d_dq = sess.alloc_f32(q.len())?;
        let d_dk = sess.alloc_f32(k.len())?;
        let d_dv = sess.alloc_f32(v.len())?;
        sess.flash_sdpa_bwd(
            d_do.ptr(),
            d_q.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            d_o.ptr(),
            d_lse.ptr(),
            d_row.ptr(),
            d_dq.ptr(),
            d_dk.ptr(),
            d_dv.ptr(),
            batch,
            num_heads,
            num_kv_heads,
            q_len,
            kv_len,
            head_dim,
            causal,
            kv_offset,
        )?;
        let mut dq = vec![0.0f32; q.len()];
        let mut dk = vec![0.0f32; k.len()];
        let mut dv = vec![0.0f32; v.len()];
        sess.dtoh_f32(&mut dq, &d_dq)?;
        sess.dtoh_f32(&mut dk, &d_dk)?;
        sess.dtoh_f32(&mut dv, &d_dv)?;
        Ok((dq, dk, dv))
    })
}

/// Device-resident FlashAttention activation cache kept in VRAM between
/// `cuda_flash_attention_fwd_cached` and `cuda_flash_attention_bwd_cached`.
pub struct CudaFlashCache {
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    causal: bool,
    kv_offset: usize,
    d_q: CudaDeviceBuf,
    d_k: CudaDeviceBuf,
    d_v: CudaDeviceBuf,
    d_out: CudaDeviceBuf,
    d_lse: CudaDeviceBuf,
}

/// Host wrapper for VRAM-resident CUDA FlashAttention forward that keeps `Q, K, V, O, LSE`
/// resident in VRAM inside `CudaFlashCache` for zero-reupload autograd backward.
#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_attention_fwd_cached(
    gpu_id: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    causal: bool,
    kv_offset: usize,
) -> Option<OchreResult<(Vec<f32>, CudaFlashCache)>> {
    if batch == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || q_len == 0 {
        return None;
    }
    with_vram_session(gpu_id, |sess| {
        let d_q = sess.upload_f32(q)?;
        let d_k = sess.upload_f32(k)?;
        let d_v = sess.upload_f32(v)?;
        let out_len = batch * num_heads * q_len * head_dim;
        let lse_len = batch * num_heads * q_len;
        let d_out = sess.alloc_f32(out_len)?;
        let d_lse = sess.alloc_f32(lse_len)?;
        sess.flash_sdpa_fwd(
            d_q.ptr(),
            d_k.ptr(),
            d_v.ptr(),
            d_out.ptr(),
            d_lse.ptr(),
            batch,
            num_heads,
            num_kv_heads,
            q_len,
            kv_len,
            head_dim,
            causal,
            kv_offset,
        )?;
        let mut out = vec![0.0f32; out_len];
        sess.dtoh_f32(&mut out, &d_out)?;
        Ok((
            out,
            CudaFlashCache {
                batch,
                num_heads,
                num_kv_heads,
                q_len,
                kv_len,
                head_dim,
                causal,
                kv_offset,
                d_q,
                d_k,
                d_v,
                d_out,
                d_lse,
            },
        ))
    })
}

/// Host wrapper for VRAM-resident CUDA FlashAttention backward consuming `CudaFlashCache`
/// without re-uploading `Q, K, V, O, LSE`.
#[allow(clippy::type_complexity)]
pub fn cuda_flash_attention_bwd_cached(
    gpu_id: usize,
    cache: &CudaFlashCache,
    d_out: &[f32],
) -> Option<OchreResult<(Vec<f32>, Vec<f32>, Vec<f32>)>> {
    if cache.batch == 0 || cache.num_heads == 0 || cache.num_kv_heads == 0 || cache.head_dim == 0 {
        return None;
    }
    with_vram_session(gpu_id, |sess| {
        if d_out.len() != cache.d_out.len_f32() {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA flash attention cached backward d_out len {} != expected {} ( >_< )",
                d_out.len(),
                cache.d_out.len_f32()
            )));
        }
        let d_do = sess.upload_f32(d_out)?;
        let d_row_ptr = if cache.q_len.saturating_mul(cache.kv_len) > 512 * 512 {
            Some(sess.alloc_f32(cache.batch * cache.num_heads * cache.q_len)?)
        } else {
            None
        };
        let d_dq = sess.alloc_f32(cache.d_q.len_f32())?;
        let d_dk = sess.alloc_f32(cache.d_k.len_f32())?;
        let d_dv = sess.alloc_f32(cache.d_v.len_f32())?;
        sess.flash_sdpa_bwd(
            d_do.ptr(),
            cache.d_q.ptr(),
            cache.d_k.ptr(),
            cache.d_v.ptr(),
            cache.d_out.ptr(),
            cache.d_lse.ptr(),
            d_row_ptr.as_ref().map_or(0, CudaDeviceBuf::ptr),
            d_dq.ptr(),
            d_dk.ptr(),
            d_dv.ptr(),
            cache.batch,
            cache.num_heads,
            cache.num_kv_heads,
            cache.q_len,
            cache.kv_len,
            cache.head_dim,
            cache.causal,
            cache.kv_offset,
        )?;
        let mut dq = vec![0.0f32; cache.d_q.len_f32()];
        let mut dk = vec![0.0f32; cache.d_k.len_f32()];
        let mut dv = vec![0.0f32; cache.d_v.len_f32()];
        sess.dtoh_f32(&mut dq, &d_dq)?;
        sess.dtoh_f32(&mut dk, &d_dk)?;
        sess.dtoh_f32(&mut dv, &d_dv)?;
        Ok((dq, dk, dv))
    })
}

/// Gradient buffers downloaded once at the end of VRAM-resident RNN/GRU/LSTM backward.
#[derive(Clone, Debug)]
pub struct CudaSeqGradOutput {
    pub d_input: Vec<f32>,
    pub d_h0: Vec<f32>,
    pub d_c0: Option<Vec<f32>>,
    pub d_weight_ih: Vec<Vec<f32>>,
    pub d_weight_hh: Vec<Vec<f32>>,
    pub d_bias_ih: Vec<Option<Vec<f32>>>,
    pub d_bias_hh: Vec<Option<Vec<f32>>>,
}

/// Device-resident activation & weight cache kept in VRAM between `cuda_rnn_forward` and `cuda_rnn_backward`.
pub struct CudaRnnCache {
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    is_relu: bool,
    dtype: DType,
    has_bias_ih: Vec<bool>,
    has_bias_hh: Vec<bool>,
    w_ih_lens: Vec<usize>,
    w_hh_lens: Vec<usize>,
    d_weight_ih: Vec<CudaDeviceBuf>,
    d_weight_hh: Vec<CudaDeviceBuf>,
    d_layer_inputs: Vec<CudaDeviceBuf>,
    /// Per unit: `[(seq_len + 1) * B * H]` holding `[h_0, h_1, ..., h_T]` in VRAM.
    d_unit_all_h: Vec<CudaDeviceBuf>,
}

/// Device-resident activation & weight cache kept in VRAM between `cuda_gru_forward` and `cuda_gru_backward`.
pub struct CudaGruCache {
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    has_bias_ih: Vec<bool>,
    has_bias_hh: Vec<bool>,
    w_ih_lens: Vec<usize>,
    w_hh_lens: Vec<usize>,
    d_weight_ih: Vec<CudaDeviceBuf>,
    d_weight_hh: Vec<CudaDeviceBuf>,
    d_layer_inputs: Vec<CudaDeviceBuf>,
    d_unit_all_h: Vec<CudaDeviceBuf>,
    d_unit_r: Vec<CudaDeviceBuf>,
    d_unit_z: Vec<CudaDeviceBuf>,
    d_unit_n: Vec<CudaDeviceBuf>,
    d_unit_ghn: Vec<CudaDeviceBuf>,
}

/// Device-resident activation & weight cache kept in VRAM between `cuda_lstm_forward` and `cuda_lstm_backward`.
pub struct CudaLstmCache {
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    has_bias_ih: Vec<bool>,
    has_bias_hh: Vec<bool>,
    w_ih_lens: Vec<usize>,
    w_hh_lens: Vec<usize>,
    d_weight_ih: Vec<CudaDeviceBuf>,
    d_weight_hh: Vec<CudaDeviceBuf>,
    d_layer_inputs: Vec<CudaDeviceBuf>,
    d_unit_all_h: Vec<CudaDeviceBuf>,
    d_unit_all_c: Vec<CudaDeviceBuf>,
    d_unit_i: Vec<CudaDeviceBuf>,
    d_unit_f: Vec<CudaDeviceBuf>,
    d_unit_g: Vec<CudaDeviceBuf>,
    d_unit_o: Vec<CudaDeviceBuf>,
    d_unit_tc: Vec<CudaDeviceBuf>,
}

/// 100% VRAM-resident multi-layer (optionally bidirectional) Elman RNN forward pass.
/// Uploads `x`, `h0`, and weights once, runs all layers and timesteps in VRAM with zero per-step host copies,
/// and downloads only `(output, h_n)`. When `save_cache == true`, keeps activations in VRAM inside `CudaRnnCache`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cuda_rnn_forward(
    gpu_id: usize,
    x: &[f32],
    h0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    is_relu: bool,
    dtype: DType,
    save_cache: bool,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>, Option<CudaRnnCache>)>> {
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let h = hidden_size;
    let bh = batch * h;

    with_vram_session(gpu_id, |sess| {
        if x.len() != batch * seq_len * input_size {
            return Err(OchreError::InvalidParameter(
                "CUDA RNN input length mismatch ( >_< )".to_string(),
            ));
        }
        if let Some(h_init) = h0
            && h_init.len() != units * bh
        {
            return Err(OchreError::InvalidParameter(
                "CUDA RNN h0 length mismatch ( >_< )".to_string(),
            ));
        }
        if weight_ih.len() != units
            || weight_hh.len() != units
            || bias_ih.len() != units
            || bias_hh.len() != units
        {
            return Err(OchreError::InvalidParameter(
                "CUDA RNN weight/bias unit count mismatch ( >_< )".to_string(),
            ));
        }

        let mut d_w_ih_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_w_hh_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_w_ih_ptrs = Vec::with_capacity(units);
        let mut d_w_hh_ptrs = Vec::with_capacity(units);
        let mut d_b_total_ptrs = Vec::with_capacity(units);
        let mut d_b_total_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut has_bias_any = Vec::with_capacity(units);
        let mut has_bias_ih = Vec::with_capacity(units);
        let mut has_bias_hh = Vec::with_capacity(units);
        let mut w_ih_lens = Vec::with_capacity(units);
        let mut w_hh_lens = Vec::with_capacity(units);

        for u in 0..units {
            w_ih_lens.push(weight_ih[u].len());
            w_hh_lens.push(weight_hh[u].len());
            if save_cache {
                let bw_ih = sess.upload_f32(weight_ih[u])?;
                let bw_hh = sess.upload_f32(weight_hh[u])?;
                d_w_ih_ptrs.push(bw_ih.ptr());
                d_w_hh_ptrs.push(bw_hh.ptr());
                d_w_ih_owned.push(bw_ih);
                d_w_hh_owned.push(bw_hh);
            } else {
                d_w_ih_ptrs.push(sess.upload_cached_f32(weight_ih[u])?);
                d_w_hh_ptrs.push(sess.upload_cached_f32(weight_hh[u])?);
            }
            has_bias_ih.push(bias_ih[u].is_some());
            has_bias_hh.push(bias_hh[u].is_some());
            let hb = bias_ih[u].is_some() || bias_hh[u].is_some();
            has_bias_any.push(hb);
            let mut bt = vec![0.0f32; h];
            if let Some(b) = bias_ih[u] {
                for (d, &s) in bt.iter_mut().zip(b.iter()) {
                    *d += s;
                }
            }
            if let Some(b) = bias_hh[u] {
                for (d, &s) in bt.iter_mut().zip(b.iter()) {
                    *d += s;
                }
            }
            if save_cache {
                let bb = sess.upload_f32(&bt)?;
                d_b_total_ptrs.push(bb.ptr());
                d_b_total_owned.push(bb);
            } else {
                d_b_total_ptrs.push(sess.upload_cached_f32(&bt)?);
            }
        }
        let _ = &d_b_total_owned;

        let d_h0 = match h0 {
            Some(hi) => Some(sess.upload_f32(hi)?),
            None => None,
        };
        let mut d_cur_input = sess.upload_f32(x)?;
        let d_hn = sess.alloc_f32(units * bh)?;
        let d_x_proj = sess.alloc_f32(batch * seq_len * h)?;
        let use_persistent = use_persistent_seq(1, batch, h);
        let d_h_proj = if !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };

        // Ping-pong buffers for eval mode (!save_cache) when falling back to step kernels
        let d_ping = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_pong = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };

        let mut d_layer_inputs = Vec::with_capacity(if save_cache { num_layers } else { 0 });
        let mut d_unit_all_h = Vec::with_capacity(if save_cache { units } else { 0 });

        for layer in 0..num_layers {
            let in_dim = if layer == 0 { input_size } else { h * dirs };
            let out_dim = h * dirs;
            let d_layer_out = sess.alloc_f32(batch * seq_len * out_dim)?;

            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.sgemm_dev(
                    batch * seq_len,
                    h,
                    in_dim,
                    d_cur_input.ptr(),
                    d_w_ih_ptrs[u],
                    d_x_proj.ptr(),
                    false,
                    true,
                    1.0,
                    0.0,
                    dtype,
                )?;

                if use_persistent {
                    let h0_ptr = d_h0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let d_w_hh_t = sess.alloc_f32(h * h)?;
                    sess.transpose_2d_f32(d_w_hh_ptrs[u], d_w_hh_t.ptr(), h, h)?;
                    if save_cache {
                        let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
                        sess.rnn_seq_fwd_dev(
                            d_x_proj.ptr(),
                            d_w_hh_t.ptr(),
                            d_b_total_ptrs[u],
                            h0_ptr,
                            d_all_h.ptr(),
                            d_hn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            is_relu,
                            has_bias_any[u],
                            true,
                        )?;
                        d_unit_all_h.push(d_all_h);
                    } else {
                        sess.rnn_seq_fwd_dev(
                            d_x_proj.ptr(),
                            d_w_hh_t.ptr(),
                            d_b_total_ptrs[u],
                            h0_ptr,
                            0,
                            d_hn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            is_relu,
                            has_bias_any[u],
                            false,
                        )?;
                    }
                } else if save_cache {
                    let d_h_proj_ptr = d_h_proj.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
                    if let Some(ref h0_buf) = d_h0 {
                        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), d_all_h.ptr(), bh)?;
                    } else {
                        sess.fill_f32(d_all_h.ptr(), 0.0, bh)?;
                    }

                    for step in 0..seq_len {
                        let t = if dir == 0 { step } else { seq_len - 1 - step };
                        let p_prev = d_all_h.ptr_offset_f32(step * bh);
                        let p_cur = d_all_h.ptr_offset_f32((step + 1) * bh);
                        sess.sgemm_dev(
                            batch,
                            h,
                            h,
                            p_prev,
                            d_w_hh_ptrs[u],
                            d_h_proj_ptr,
                            false,
                            true,
                            1.0,
                            0.0,
                            dtype,
                        )?;
                        sess.rnn_step_fwd_dev(
                            d_x_proj.ptr(),
                            d_h_proj_ptr,
                            d_b_total_ptrs[u],
                            p_cur,
                            d_layer_out.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            t,
                            dir * h,
                            is_relu,
                            has_bias_any[u],
                        )?;
                    }
                    sess.copy_f32(
                        d_all_h.ptr_offset_f32(seq_len * bh),
                        d_hn.ptr_offset_f32(u * bh),
                        bh,
                    )?;
                    d_unit_all_h.push(d_all_h);
                } else {
                    let d_h_proj_ptr = d_h_proj.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let (mut p_prev, mut p_cur) = match (&d_ping, &d_pong) {
                        (Some(a), Some(b)) => (a.ptr(), b.ptr()),
                        _ => unreachable!(),
                    };
                    if let Some(ref h0_buf) = d_h0 {
                        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), p_prev, bh)?;
                    } else {
                        sess.fill_f32(p_prev, 0.0, bh)?;
                    }
                    for step in 0..seq_len {
                        let t = if dir == 0 { step } else { seq_len - 1 - step };
                        sess.sgemm_dev(
                            batch,
                            h,
                            h,
                            p_prev,
                            d_w_hh_ptrs[u],
                            d_h_proj_ptr,
                            false,
                            true,
                            1.0,
                            0.0,
                            dtype,
                        )?;
                        sess.rnn_step_fwd_dev(
                            d_x_proj.ptr(),
                            d_h_proj_ptr,
                            d_b_total_ptrs[u],
                            p_cur,
                            d_layer_out.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            t,
                            dir * h,
                            is_relu,
                            has_bias_any[u],
                        )?;
                        std::mem::swap(&mut p_prev, &mut p_cur);
                    }
                    sess.copy_f32(p_prev, d_hn.ptr_offset_f32(u * bh), bh)?;
                }
            }

            if save_cache {
                d_layer_inputs.push(d_cur_input);
            }
            d_cur_input = d_layer_out;
        }

        let mut out = vec![0.0f32; batch * seq_len * h * dirs];
        let mut hn = vec![0.0f32; units * bh];
        sess.dtoh_f32(&mut out, &d_cur_input)?;
        sess.dtoh_f32(&mut hn, &d_hn)?;

        let cache = if save_cache {
            Some(CudaRnnCache {
                batch,
                seq_len,
                input_size,
                hidden_size,
                num_layers,
                bidirectional,
                is_relu,
                dtype,
                has_bias_ih,
                has_bias_hh,
                w_ih_lens,
                w_hh_lens,
                d_weight_ih: d_w_ih_owned,
                d_weight_hh: d_w_hh_owned,
                d_layer_inputs,
                d_unit_all_h,
            })
        } else {
            None
        };
        Ok((out, hn, cache))
    })
}

/// 100% VRAM-resident BPTT backward pass for Elman RNN using `CudaRnnCache`.
pub fn cuda_rnn_backward(
    gpu_id: usize,
    cache: &CudaRnnCache,
    d_output: &[f32],
    d_hn: &[f32],
) -> Option<OchreResult<CudaSeqGradOutput>> {
    let dirs = if cache.bidirectional { 2 } else { 1 };
    let units = cache.num_layers * dirs;
    let h = cache.hidden_size;
    let batch = cache.batch;
    let seq_len = cache.seq_len;
    let bh = batch * h;

    with_vram_session(gpu_id, |sess| {
        let mut d_cur_out = sess.upload_f32(d_output)?;
        let d_hn_in = sess.upload_f32(d_hn)?;
        let d_h0_out = sess.alloc_f32(units * bh)?;
        let d_dh_next = sess.alloc_f32(bh)?;
        let d_da_all = sess.alloc_f32(batch * seq_len * h)?;
        let d_da_steps = sess.alloc_f32(seq_len * bh)?;
        let d_db_tmp = sess.alloc_f32(h)?;

        let mut d_weight_ih: Vec<Vec<f32>> = cache
            .w_ih_lens
            .iter()
            .map(|&len| vec![0.0f32; len])
            .collect();
        let mut d_weight_hh: Vec<Vec<f32>> = cache
            .w_hh_lens
            .iter()
            .map(|&len| vec![0.0f32; len])
            .collect();
        let mut d_bias_ih: Vec<Option<Vec<f32>>> = vec![None; units];
        let mut d_bias_hh: Vec<Option<Vec<f32>>> = vec![None; units];

        for layer in (0..cache.num_layers).rev() {
            let in_dim = if layer == 0 {
                cache.input_size
            } else {
                h * dirs
            };
            let out_dim = h * dirs;
            let d_layer_in = sess.alloc_f32(batch * seq_len * in_dim)?;
            let d_x_layer = &cache.d_layer_inputs[layer];

            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.copy_f32(d_hn_in.ptr_offset_f32(u * bh), d_dh_next.ptr(), bh)?;

                for step in (0..seq_len).rev() {
                    let t = if dir == 0 { step } else { seq_len - 1 - step };
                    let p_h_cur = cache.d_unit_all_h[u].ptr_offset_f32((step + 1) * bh);
                    let p_da_step = d_da_steps.ptr_offset_f32(step * bh);
                    sess.rnn_step_bwd_dev(
                        d_cur_out.ptr(),
                        d_dh_next.ptr(),
                        p_h_cur,
                        p_da_step,
                        d_da_all.ptr(),
                        batch,
                        seq_len,
                        h,
                        out_dim,
                        t,
                        dir * h,
                        cache.is_relu,
                    )?;
                    sess.sgemm_dev(
                        batch,
                        h,
                        h,
                        p_da_step,
                        cache.d_weight_hh[u].ptr(),
                        d_dh_next.ptr(),
                        false,
                        false,
                        1.0,
                        0.0,
                        cache.dtype,
                    )?;
                }

                sess.copy_f32(d_dh_next.ptr(), d_h0_out.ptr_offset_f32(u * bh), bh)?;

                if cache.has_bias_ih[u] || cache.has_bias_hh[u] {
                    sess.sum_rows_f32(d_da_steps.ptr(), d_db_tmp.ptr(), seq_len * batch, h)?;
                    let mut db_host = vec![0.0f32; h];
                    sess.dtoh_f32(&mut db_host, &d_db_tmp)?;
                    if cache.has_bias_ih[u] {
                        d_bias_ih[u] = Some(db_host.clone());
                    }
                    if cache.has_bias_hh[u] {
                        d_bias_hh[u] = Some(db_host);
                    }
                }

                let d_dw_hh = sess.alloc_f32(cache.w_hh_lens[u])?;
                sess.sgemm_dev(
                    h,
                    h,
                    seq_len * batch,
                    d_da_steps.ptr(),
                    cache.d_unit_all_h[u].ptr(),
                    d_dw_hh.ptr(),
                    true,
                    false,
                    1.0,
                    0.0,
                    cache.dtype,
                )?;
                let d_dw_ih = sess.alloc_f32(cache.w_ih_lens[u])?;
                sess.sgemm_dev(
                    h,
                    in_dim,
                    batch * seq_len,
                    d_da_all.ptr(),
                    d_x_layer.ptr(),
                    d_dw_ih.ptr(),
                    true,
                    false,
                    1.0,
                    0.0,
                    cache.dtype,
                )?;
                sess.sgemm_dev(
                    batch * seq_len,
                    in_dim,
                    h,
                    d_da_all.ptr(),
                    cache.d_weight_ih[u].ptr(),
                    d_layer_in.ptr(),
                    false,
                    false,
                    1.0,
                    if dir == 0 { 0.0 } else { 1.0 },
                    cache.dtype,
                )?;

                sess.dtoh_f32(&mut d_weight_hh[u], &d_dw_hh)?;
                sess.dtoh_f32(&mut d_weight_ih[u], &d_dw_ih)?;
            }

            d_cur_out = d_layer_in;
        }

        let mut d_input = vec![0.0f32; batch * seq_len * cache.input_size];
        let mut d_h0 = vec![0.0f32; units * bh];
        sess.dtoh_f32(&mut d_input, &d_cur_out)?;
        sess.dtoh_f32(&mut d_h0, &d_h0_out)?;

        Ok(CudaSeqGradOutput {
            d_input,
            d_h0,
            d_c0: None,
            d_weight_ih,
            d_weight_hh,
            d_bias_ih,
            d_bias_hh,
        })
    })
}

/// 100% VRAM-resident multi-layer (optionally bidirectional) GRU forward pass.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cuda_gru_forward(
    gpu_id: usize,
    x: &[f32],
    h0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    save_cache: bool,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>, Option<CudaGruCache>)>> {
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let h = hidden_size;
    let h3 = 3 * h;
    let bh = batch * h;

    with_vram_session(gpu_id, |sess| {
        if x.len() != batch * seq_len * input_size {
            return Err(OchreError::InvalidParameter(
                "CUDA GRU input length mismatch ( >_< )".to_string(),
            ));
        }
        if let Some(h_init) = h0
            && h_init.len() != units * bh
        {
            return Err(OchreError::InvalidParameter(
                "CUDA GRU h0 length mismatch ( >_< )".to_string(),
            ));
        }
        if weight_ih.len() != units
            || weight_hh.len() != units
            || bias_ih.len() != units
            || bias_hh.len() != units
        {
            return Err(OchreError::InvalidParameter(
                "CUDA GRU weight/bias unit count mismatch ( >_< )".to_string(),
            ));
        }

        let mut d_w_ih_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_w_hh_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_w_ih_ptrs = Vec::with_capacity(units);
        let mut d_w_hh_ptrs = Vec::with_capacity(units);
        let mut d_biases_ptrs = Vec::with_capacity(units);
        let mut d_biases_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut has_bias_ih = Vec::with_capacity(units);
        let mut has_bias_hh = Vec::with_capacity(units);
        let mut w_ih_lens = Vec::with_capacity(units);
        let mut w_hh_lens = Vec::with_capacity(units);

        for u in 0..units {
            w_ih_lens.push(weight_ih[u].len());
            w_hh_lens.push(weight_hh[u].len());
            if save_cache {
                let bw_ih = sess.upload_f32(weight_ih[u])?;
                let bw_hh = sess.upload_f32(weight_hh[u])?;
                d_w_ih_ptrs.push(bw_ih.ptr());
                d_w_hh_ptrs.push(bw_hh.ptr());
                d_w_ih_owned.push(bw_ih);
                d_w_hh_owned.push(bw_hh);
            } else {
                d_w_ih_ptrs.push(sess.upload_cached_f32(weight_ih[u])?);
                d_w_hh_ptrs.push(sess.upload_cached_f32(weight_hh[u])?);
            }
            has_bias_ih.push(bias_ih[u].is_some());
            has_bias_hh.push(bias_hh[u].is_some());
            // Pack [br_sum (H) | bz_sum (H) | bi_n (H) | bh_n (H)]
            let mut packed = vec![0.0f32; 4 * h];
            if let Some(v) = bias_ih[u] {
                for j in 0..h {
                    packed[j] += v[j];
                    packed[h + j] += v[h + j];
                    packed[2 * h + j] = v[2 * h + j];
                }
            }
            if let Some(v) = bias_hh[u] {
                for j in 0..h {
                    packed[j] += v[j];
                    packed[h + j] += v[h + j];
                    packed[3 * h + j] = v[2 * h + j];
                }
            }
            if save_cache {
                let bb = sess.upload_f32(&packed)?;
                d_biases_ptrs.push(bb.ptr());
                d_biases_owned.push(bb);
            } else {
                d_biases_ptrs.push(sess.upload_cached_f32(&packed)?);
            }
        }
        let _ = &d_biases_owned;

        let d_h0 = match h0 {
            Some(hi) => Some(sess.upload_f32(hi)?),
            None => None,
        };
        let mut d_cur_input = sess.upload_f32(x)?;
        let d_hn = sess.alloc_f32(units * bh)?;
        let d_gi_all = sess.alloc_f32(batch * seq_len * h3)?;
        let use_persistent = use_persistent_seq(3, batch, h);
        let d_gh = if !use_persistent {
            Some(sess.alloc_f32(batch * h3)?)
        } else {
            None
        };

        let d_ping = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_pong = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };

        let mut d_layer_inputs = Vec::with_capacity(if save_cache { num_layers } else { 0 });
        let mut d_unit_all_h = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_r = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_z = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_n = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_ghn = Vec::with_capacity(if save_cache { units } else { 0 });

        for layer in 0..num_layers {
            let in_dim = if layer == 0 { input_size } else { h * dirs };
            let out_dim = h * dirs;
            let d_layer_out = sess.alloc_f32(batch * seq_len * out_dim)?;

            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.sgemm_dev(
                    batch * seq_len,
                    h3,
                    in_dim,
                    d_cur_input.ptr(),
                    d_w_ih_ptrs[u],
                    d_gi_all.ptr(),
                    false,
                    true,
                    1.0,
                    0.0,
                    dtype,
                )?;

                if use_persistent {
                    let h0_ptr = d_h0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let d_w_hh_t = sess.alloc_f32(h3 * h)?;
                    sess.transpose_2d_f32(d_w_hh_ptrs[u], d_w_hh_t.ptr(), h3, h)?;
                    if save_cache {
                        let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
                        let d_r = sess.alloc_f32(seq_len * bh)?;
                        let d_z = sess.alloc_f32(seq_len * bh)?;
                        let d_n = sess.alloc_f32(seq_len * bh)?;
                        let d_ghn = sess.alloc_f32(seq_len * bh)?;
                        sess.gru_seq_fwd_dev(
                            d_gi_all.ptr(),
                            d_w_hh_t.ptr(),
                            d_biases_ptrs[u],
                            h0_ptr,
                            d_all_h.ptr(),
                            d_hn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            d_r.ptr(),
                            d_z.ptr(),
                            d_n.ptr(),
                            d_ghn.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            true,
                        )?;
                        d_unit_all_h.push(d_all_h);
                        d_unit_r.push(d_r);
                        d_unit_z.push(d_z);
                        d_unit_n.push(d_n);
                        d_unit_ghn.push(d_ghn);
                    } else {
                        sess.gru_seq_fwd_dev(
                            d_gi_all.ptr(),
                            d_w_hh_t.ptr(),
                            d_biases_ptrs[u],
                            h0_ptr,
                            0,
                            d_hn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            false,
                        )?;
                    }
                } else if save_cache {
                    let d_gh_ptr = d_gh.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
                    let d_r = sess.alloc_f32(seq_len * bh)?;
                    let d_z = sess.alloc_f32(seq_len * bh)?;
                    let d_n = sess.alloc_f32(seq_len * bh)?;
                    let d_ghn = sess.alloc_f32(seq_len * bh)?;

                    if let Some(ref h0_buf) = d_h0 {
                        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), d_all_h.ptr(), bh)?;
                    } else {
                        sess.fill_f32(d_all_h.ptr(), 0.0, bh)?;
                    }

                    for step in 0..seq_len {
                        let t = if dir == 0 { step } else { seq_len - 1 - step };
                        let p_prev = d_all_h.ptr_offset_f32(step * bh);
                        let p_cur = d_all_h.ptr_offset_f32((step + 1) * bh);
                        sess.sgemm_dev(
                            batch,
                            h3,
                            h,
                            p_prev,
                            d_w_hh_ptrs[u],
                            d_gh_ptr,
                            false,
                            true,
                            1.0,
                            0.0,
                            dtype,
                        )?;
                        sess.gru_step_fwd_dev(
                            d_gi_all.ptr(),
                            d_gh_ptr,
                            d_biases_ptrs[u],
                            p_prev,
                            p_cur,
                            d_layer_out.ptr(),
                            d_r.ptr_offset_f32(step * bh),
                            d_z.ptr_offset_f32(step * bh),
                            d_n.ptr_offset_f32(step * bh),
                            d_ghn.ptr_offset_f32(step * bh),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            t,
                            dir * h,
                            true,
                        )?;
                    }

                    sess.copy_f32(
                        d_all_h.ptr_offset_f32(seq_len * bh),
                        d_hn.ptr_offset_f32(u * bh),
                        bh,
                    )?;
                    d_unit_all_h.push(d_all_h);
                    d_unit_r.push(d_r);
                    d_unit_z.push(d_z);
                    d_unit_n.push(d_n);
                    d_unit_ghn.push(d_ghn);
                } else {
                    let d_gh_ptr = d_gh.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let (mut p_prev, mut p_cur) = match (&d_ping, &d_pong) {
                        (Some(a), Some(b)) => (a.ptr(), b.ptr()),
                        _ => unreachable!(),
                    };
                    if let Some(ref h0_buf) = d_h0 {
                        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), p_prev, bh)?;
                    } else {
                        sess.fill_f32(p_prev, 0.0, bh)?;
                    }
                    for step in 0..seq_len {
                        let t = if dir == 0 { step } else { seq_len - 1 - step };
                        sess.sgemm_dev(
                            batch,
                            h3,
                            h,
                            p_prev,
                            d_w_hh_ptrs[u],
                            d_gh_ptr,
                            false,
                            true,
                            1.0,
                            0.0,
                            dtype,
                        )?;
                        sess.gru_step_fwd_dev(
                            d_gi_all.ptr(),
                            d_gh_ptr,
                            d_biases_ptrs[u],
                            p_prev,
                            p_cur,
                            d_layer_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            t,
                            dir * h,
                            false,
                        )?;
                        std::mem::swap(&mut p_prev, &mut p_cur);
                    }
                    sess.copy_f32(p_prev, d_hn.ptr_offset_f32(u * bh), bh)?;
                }
            }

            if save_cache {
                d_layer_inputs.push(d_cur_input);
            }
            d_cur_input = d_layer_out;
        }

        let mut out = vec![0.0f32; batch * seq_len * h * dirs];
        let mut hn = vec![0.0f32; units * bh];
        sess.dtoh_f32(&mut out, &d_cur_input)?;
        sess.dtoh_f32(&mut hn, &d_hn)?;

        let cache = if save_cache {
            Some(CudaGruCache {
                batch,
                seq_len,
                input_size,
                hidden_size,
                num_layers,
                bidirectional,
                dtype,
                has_bias_ih,
                has_bias_hh,
                w_ih_lens,
                w_hh_lens,
                d_weight_ih: d_w_ih_owned,
                d_weight_hh: d_w_hh_owned,
                d_layer_inputs,
                d_unit_all_h,
                d_unit_r,
                d_unit_z,
                d_unit_n,
                d_unit_ghn,
            })
        } else {
            None
        };
        Ok((out, hn, cache))
    })
}

/// 100% VRAM-resident BPTT backward pass for GRU using `CudaGruCache`.
pub fn cuda_gru_backward(
    gpu_id: usize,
    cache: &CudaGruCache,
    d_output: &[f32],
    d_hn: &[f32],
) -> Option<OchreResult<CudaSeqGradOutput>> {
    let dirs = if cache.bidirectional { 2 } else { 1 };
    let units = cache.num_layers * dirs;
    let h = cache.hidden_size;
    let h3 = 3 * h;
    let batch = cache.batch;
    let seq_len = cache.seq_len;
    let bh = batch * h;
    let bh3 = batch * h3;

    with_vram_session(gpu_id, |sess| {
        let mut d_cur_out = sess.upload_f32(d_output)?;
        let d_hn_in = sess.upload_f32(d_hn)?;
        let d_h0_out = sess.alloc_f32(units * bh)?;
        let d_dh_next = sess.alloc_f32(bh)?;
        let d_dgi_all = sess.alloc_f32(batch * seq_len * h3)?;
        let d_dgh_steps = sess.alloc_f32(seq_len * bh3)?;
        let d_db_tmp = sess.alloc_f32(h3)?;

        let mut d_weight_ih: Vec<Vec<f32>> = cache
            .w_ih_lens
            .iter()
            .map(|&len| vec![0.0f32; len])
            .collect();
        let mut d_weight_hh: Vec<Vec<f32>> = cache
            .w_hh_lens
            .iter()
            .map(|&len| vec![0.0f32; len])
            .collect();
        let mut d_bias_ih: Vec<Option<Vec<f32>>> = vec![None; units];
        let mut d_bias_hh: Vec<Option<Vec<f32>>> = vec![None; units];

        for layer in (0..cache.num_layers).rev() {
            let in_dim = if layer == 0 {
                cache.input_size
            } else {
                h * dirs
            };
            let out_dim = h * dirs;
            let d_layer_in = sess.alloc_f32(batch * seq_len * in_dim)?;
            let d_x_layer = &cache.d_layer_inputs[layer];

            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.copy_f32(d_hn_in.ptr_offset_f32(u * bh), d_dh_next.ptr(), bh)?;

                for step in (0..seq_len).rev() {
                    let t = if dir == 0 { step } else { seq_len - 1 - step };
                    let off = step * bh;
                    let p_dgh = d_dgh_steps.ptr_offset_f32(step * bh3);
                    sess.gru_step_bwd_dev(
                        d_cur_out.ptr(),
                        d_dh_next.ptr(),
                        cache.d_unit_all_h[u].ptr_offset_f32(off),
                        cache.d_unit_r[u].ptr_offset_f32(off),
                        cache.d_unit_z[u].ptr_offset_f32(off),
                        cache.d_unit_n[u].ptr_offset_f32(off),
                        cache.d_unit_ghn[u].ptr_offset_f32(off),
                        d_dgi_all.ptr(),
                        p_dgh,
                        batch,
                        seq_len,
                        h,
                        out_dim,
                        t,
                        dir * h,
                    )?;
                    // gru_step_bwd_dev already wrote `dh * z` into d_dh_next, so accumulate beta = 1.0!
                    sess.sgemm_dev(
                        batch,
                        h,
                        h3,
                        p_dgh,
                        cache.d_weight_hh[u].ptr(),
                        d_dh_next.ptr(),
                        false,
                        false,
                        1.0,
                        1.0,
                        cache.dtype,
                    )?;
                }

                sess.copy_f32(d_dh_next.ptr(), d_h0_out.ptr_offset_f32(u * bh), bh)?;

                if cache.has_bias_ih[u] {
                    sess.sum_rows_f32(d_dgi_all.ptr(), d_db_tmp.ptr(), batch * seq_len, h3)?;
                    let mut db_host = vec![0.0f32; h3];
                    sess.dtoh_f32(&mut db_host, &d_db_tmp)?;
                    d_bias_ih[u] = Some(db_host);
                }
                if cache.has_bias_hh[u] {
                    sess.sum_rows_f32(d_dgh_steps.ptr(), d_db_tmp.ptr(), seq_len * batch, h3)?;
                    let mut db_host = vec![0.0f32; h3];
                    sess.dtoh_f32(&mut db_host, &d_db_tmp)?;
                    d_bias_hh[u] = Some(db_host);
                }

                let d_dw_hh = sess.alloc_f32(cache.w_hh_lens[u])?;
                sess.sgemm_dev(
                    h3,
                    h,
                    seq_len * batch,
                    d_dgh_steps.ptr(),
                    cache.d_unit_all_h[u].ptr(),
                    d_dw_hh.ptr(),
                    true,
                    false,
                    1.0,
                    0.0,
                    cache.dtype,
                )?;
                let d_dw_ih = sess.alloc_f32(cache.w_ih_lens[u])?;
                sess.sgemm_dev(
                    h3,
                    in_dim,
                    batch * seq_len,
                    d_dgi_all.ptr(),
                    d_x_layer.ptr(),
                    d_dw_ih.ptr(),
                    true,
                    false,
                    1.0,
                    0.0,
                    cache.dtype,
                )?;
                sess.sgemm_dev(
                    batch * seq_len,
                    in_dim,
                    h3,
                    d_dgi_all.ptr(),
                    cache.d_weight_ih[u].ptr(),
                    d_layer_in.ptr(),
                    false,
                    false,
                    1.0,
                    if dir == 0 { 0.0 } else { 1.0 },
                    cache.dtype,
                )?;

                sess.dtoh_f32(&mut d_weight_hh[u], &d_dw_hh)?;
                sess.dtoh_f32(&mut d_weight_ih[u], &d_dw_ih)?;
            }

            d_cur_out = d_layer_in;
        }

        let mut d_input = vec![0.0f32; batch * seq_len * cache.input_size];
        let mut d_h0 = vec![0.0f32; units * bh];
        sess.dtoh_f32(&mut d_input, &d_cur_out)?;
        sess.dtoh_f32(&mut d_h0, &d_h0_out)?;

        Ok(CudaSeqGradOutput {
            d_input,
            d_h0,
            d_c0: None,
            d_weight_ih,
            d_weight_hh,
            d_bias_ih,
            d_bias_hh,
        })
    })
}

/// 100% VRAM-resident multi-layer (optionally bidirectional) LSTM forward pass.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cuda_lstm_forward(
    gpu_id: usize,
    x: &[f32],
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    save_cache: bool,
) -> Option<OchreResult<(Vec<f32>, Vec<f32>, Vec<f32>, Option<CudaLstmCache>)>> {
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let h = hidden_size;
    let h4 = 4 * h;
    let bh = batch * h;

    with_vram_session(gpu_id, |sess| {
        if x.len() != batch * seq_len * input_size {
            return Err(OchreError::InvalidParameter(
                "CUDA LSTM input length mismatch ( >_< )".to_string(),
            ));
        }
        if let Some(h_init) = h0
            && h_init.len() != units * bh
        {
            return Err(OchreError::InvalidParameter(
                "CUDA LSTM h0 length mismatch ( >_< )".to_string(),
            ));
        }
        if let Some(c_init) = c0
            && c_init.len() != units * bh
        {
            return Err(OchreError::InvalidParameter(
                "CUDA LSTM c0 length mismatch ( >_< )".to_string(),
            ));
        }
        if weight_ih.len() != units
            || weight_hh.len() != units
            || bias_ih.len() != units
            || bias_hh.len() != units
        {
            return Err(OchreError::InvalidParameter(
                "CUDA LSTM weight/bias unit count mismatch ( >_< )".to_string(),
            ));
        }

        let mut d_w_ih_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_w_hh_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_w_ih_ptrs = Vec::with_capacity(units);
        let mut d_w_hh_ptrs = Vec::with_capacity(units);
        let mut d_b_total_ptrs = Vec::with_capacity(units);
        let mut d_b_total_owned = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut has_bias_ih = Vec::with_capacity(units);
        let mut has_bias_hh = Vec::with_capacity(units);
        let mut w_ih_lens = Vec::with_capacity(units);
        let mut w_hh_lens = Vec::with_capacity(units);

        for u in 0..units {
            w_ih_lens.push(weight_ih[u].len());
            w_hh_lens.push(weight_hh[u].len());
            if save_cache {
                let bw_ih = sess.upload_f32(weight_ih[u])?;
                let bw_hh = sess.upload_f32(weight_hh[u])?;
                d_w_ih_ptrs.push(bw_ih.ptr());
                d_w_hh_ptrs.push(bw_hh.ptr());
                d_w_ih_owned.push(bw_ih);
                d_w_hh_owned.push(bw_hh);
            } else {
                d_w_ih_ptrs.push(sess.upload_cached_f32(weight_ih[u])?);
                d_w_hh_ptrs.push(sess.upload_cached_f32(weight_hh[u])?);
            }
            has_bias_ih.push(bias_ih[u].is_some());
            has_bias_hh.push(bias_hh[u].is_some());
            let mut bt = vec![0.0f32; h4];
            if let Some(v) = bias_ih[u] {
                for (d, &s) in bt.iter_mut().zip(v.iter()) {
                    *d += s;
                }
            }
            if let Some(v) = bias_hh[u] {
                for (d, &s) in bt.iter_mut().zip(v.iter()) {
                    *d += s;
                }
            }
            if save_cache {
                let bb = sess.upload_f32(&bt)?;
                d_b_total_ptrs.push(bb.ptr());
                d_b_total_owned.push(bb);
            } else {
                d_b_total_ptrs.push(sess.upload_cached_f32(&bt)?);
            }
        }
        let _ = &d_b_total_owned;

        let d_h0 = match h0 {
            Some(hi) => Some(sess.upload_f32(hi)?),
            None => None,
        };
        let d_c0 = match c0 {
            Some(ci) => Some(sess.upload_f32(ci)?),
            None => None,
        };
        let mut d_cur_input = sess.upload_f32(x)?;
        let d_hn = sess.alloc_f32(units * bh)?;
        let d_cn = sess.alloc_f32(units * bh)?;
        let d_gi_all = sess.alloc_f32(batch * seq_len * h4)?;
        let use_persistent = use_persistent_seq(4, batch, h);
        let d_gh = if !use_persistent {
            Some(sess.alloc_f32(batch * h4)?)
        } else {
            None
        };

        let d_h_ping = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_h_pong = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_c_ping = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_c_pong = if !save_cache && !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };

        let mut d_layer_inputs = Vec::with_capacity(if save_cache { num_layers } else { 0 });
        let mut d_unit_all_h = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_all_c = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_i = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_f = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_g = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_o = Vec::with_capacity(if save_cache { units } else { 0 });
        let mut d_unit_tc = Vec::with_capacity(if save_cache { units } else { 0 });

        for layer in 0..num_layers {
            let in_dim = if layer == 0 { input_size } else { h * dirs };
            let out_dim = h * dirs;
            let d_layer_out = sess.alloc_f32(batch * seq_len * out_dim)?;

            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.sgemm_dev(
                    batch * seq_len,
                    h4,
                    in_dim,
                    d_cur_input.ptr(),
                    d_w_ih_ptrs[u],
                    d_gi_all.ptr(),
                    false,
                    true,
                    1.0,
                    0.0,
                    dtype,
                )?;

                if use_persistent {
                    let h0_ptr = d_h0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let c0_ptr = d_c0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let d_w_hh_t = sess.alloc_f32(h4 * h)?;
                    sess.transpose_2d_f32(d_w_hh_ptrs[u], d_w_hh_t.ptr(), h4, h)?;
                    if save_cache {
                        let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
                        let d_all_c = sess.alloc_f32((seq_len + 1) * bh)?;
                        let d_i = sess.alloc_f32(seq_len * bh)?;
                        let d_f = sess.alloc_f32(seq_len * bh)?;
                        let d_g = sess.alloc_f32(seq_len * bh)?;
                        let d_o = sess.alloc_f32(seq_len * bh)?;
                        let d_tc = sess.alloc_f32(seq_len * bh)?;
                        sess.lstm_seq_fwd_dev(
                            d_gi_all.ptr(),
                            d_w_hh_t.ptr(),
                            d_b_total_ptrs[u],
                            h0_ptr,
                            c0_ptr,
                            d_all_h.ptr(),
                            d_all_c.ptr(),
                            d_hn.ptr_offset_f32(u * bh),
                            d_cn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            d_i.ptr(),
                            d_f.ptr(),
                            d_g.ptr(),
                            d_o.ptr(),
                            d_tc.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            true,
                        )?;
                        d_unit_all_h.push(d_all_h);
                        d_unit_all_c.push(d_all_c);
                        d_unit_i.push(d_i);
                        d_unit_f.push(d_f);
                        d_unit_g.push(d_g);
                        d_unit_o.push(d_o);
                        d_unit_tc.push(d_tc);
                    } else {
                        sess.lstm_seq_fwd_dev(
                            d_gi_all.ptr(),
                            d_w_hh_t.ptr(),
                            d_b_total_ptrs[u],
                            h0_ptr,
                            c0_ptr,
                            0,
                            0,
                            d_hn.ptr_offset_f32(u * bh),
                            d_cn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            0,
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            false,
                        )?;
                    }
                } else if save_cache {
                    let d_gh_ptr = d_gh.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
                    let d_all_c = sess.alloc_f32((seq_len + 1) * bh)?;
                    let d_i = sess.alloc_f32(seq_len * bh)?;
                    let d_f = sess.alloc_f32(seq_len * bh)?;
                    let d_g = sess.alloc_f32(seq_len * bh)?;
                    let d_o = sess.alloc_f32(seq_len * bh)?;
                    let d_tc = sess.alloc_f32(seq_len * bh)?;

                    if let Some(ref h0_buf) = d_h0 {
                        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), d_all_h.ptr(), bh)?;
                    } else {
                        sess.fill_f32(d_all_h.ptr(), 0.0, bh)?;
                    }
                    if let Some(ref c0_buf) = d_c0 {
                        sess.copy_f32(c0_buf.ptr_offset_f32(u * bh), d_all_c.ptr(), bh)?;
                    } else {
                        sess.fill_f32(d_all_c.ptr(), 0.0, bh)?;
                    }

                    for step in 0..seq_len {
                        let t = if dir == 0 { step } else { seq_len - 1 - step };
                        let p_hp = d_all_h.ptr_offset_f32(step * bh);
                        let p_hc = d_all_h.ptr_offset_f32((step + 1) * bh);
                        let p_cp = d_all_c.ptr_offset_f32(step * bh);
                        let p_cc = d_all_c.ptr_offset_f32((step + 1) * bh);
                        sess.sgemm_dev(
                            batch,
                            h4,
                            h,
                            p_hp,
                            d_w_hh_ptrs[u],
                            d_gh_ptr,
                            false,
                            true,
                            1.0,
                            0.0,
                            dtype,
                        )?;
                        sess.lstm_step_fwd_dev(
                            d_gi_all.ptr(),
                            d_gh_ptr,
                            d_b_total_ptrs[u],
                            p_cp,
                            p_hc,
                            p_cc,
                            d_layer_out.ptr(),
                            d_i.ptr_offset_f32(step * bh),
                            d_f.ptr_offset_f32(step * bh),
                            d_g.ptr_offset_f32(step * bh),
                            d_o.ptr_offset_f32(step * bh),
                            d_tc.ptr_offset_f32(step * bh),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            t,
                            dir * h,
                            true,
                        )?;
                    }

                    sess.copy_f32(
                        d_all_h.ptr_offset_f32(seq_len * bh),
                        d_hn.ptr_offset_f32(u * bh),
                        bh,
                    )?;
                    sess.copy_f32(
                        d_all_c.ptr_offset_f32(seq_len * bh),
                        d_cn.ptr_offset_f32(u * bh),
                        bh,
                    )?;
                    d_unit_all_h.push(d_all_h);
                    d_unit_all_c.push(d_all_c);
                    d_unit_i.push(d_i);
                    d_unit_f.push(d_f);
                    d_unit_g.push(d_g);
                    d_unit_o.push(d_o);
                    d_unit_tc.push(d_tc);
                } else {
                    let d_gh_ptr = d_gh.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let (mut p_hp, mut p_hc) = match (&d_h_ping, &d_h_pong) {
                        (Some(a), Some(b)) => (a.ptr(), b.ptr()),
                        _ => unreachable!(),
                    };
                    let (mut p_cp, mut p_cc) = match (&d_c_ping, &d_c_pong) {
                        (Some(a), Some(b)) => (a.ptr(), b.ptr()),
                        _ => unreachable!(),
                    };
                    if let Some(ref h0_buf) = d_h0 {
                        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), p_hp, bh)?;
                    } else {
                        sess.fill_f32(p_hp, 0.0, bh)?;
                    }
                    if let Some(ref c0_buf) = d_c0 {
                        sess.copy_f32(c0_buf.ptr_offset_f32(u * bh), p_cp, bh)?;
                    } else {
                        sess.fill_f32(p_cp, 0.0, bh)?;
                    }

                    for step in 0..seq_len {
                        let t = if dir == 0 { step } else { seq_len - 1 - step };
                        sess.sgemm_dev(
                            batch,
                            h4,
                            h,
                            p_hp,
                            d_w_hh_ptrs[u],
                            d_gh_ptr,
                            false,
                            true,
                            1.0,
                            0.0,
                            dtype,
                        )?;
                        sess.lstm_step_fwd_dev(
                            d_gi_all.ptr(),
                            d_gh_ptr,
                            d_b_total_ptrs[u],
                            p_cp,
                            p_hc,
                            p_cc,
                            d_layer_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            0,
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            t,
                            dir * h,
                            false,
                        )?;
                        std::mem::swap(&mut p_hp, &mut p_hc);
                        std::mem::swap(&mut p_cp, &mut p_cc);
                    }
                    sess.copy_f32(p_hp, d_hn.ptr_offset_f32(u * bh), bh)?;
                    sess.copy_f32(p_cp, d_cn.ptr_offset_f32(u * bh), bh)?;
                }
            }

            if save_cache {
                d_layer_inputs.push(d_cur_input);
            }
            d_cur_input = d_layer_out;
        }

        let mut out = vec![0.0f32; batch * seq_len * h * dirs];
        let mut hn = vec![0.0f32; units * bh];
        let mut cn = vec![0.0f32; units * bh];
        sess.dtoh_f32(&mut out, &d_cur_input)?;
        sess.dtoh_f32(&mut hn, &d_hn)?;
        sess.dtoh_f32(&mut cn, &d_cn)?;

        let cache = if save_cache {
            Some(CudaLstmCache {
                batch,
                seq_len,
                input_size,
                hidden_size,
                num_layers,
                bidirectional,
                dtype,
                has_bias_ih,
                has_bias_hh,
                w_ih_lens,
                w_hh_lens,
                d_weight_ih: d_w_ih_owned,
                d_weight_hh: d_w_hh_owned,
                d_layer_inputs,
                d_unit_all_h,
                d_unit_all_c,
                d_unit_i,
                d_unit_f,
                d_unit_g,
                d_unit_o,
                d_unit_tc,
            })
        } else {
            None
        };
        Ok((out, hn, cn, cache))
    })
}

/// 100% VRAM-resident BPTT backward pass for LSTM using `CudaLstmCache`.
pub fn cuda_lstm_backward(
    gpu_id: usize,
    cache: &CudaLstmCache,
    d_output: &[f32],
    d_hn: &[f32],
    d_cn: &[f32],
) -> Option<OchreResult<CudaSeqGradOutput>> {
    let dirs = if cache.bidirectional { 2 } else { 1 };
    let units = cache.num_layers * dirs;
    let h = cache.hidden_size;
    let h4 = 4 * h;
    let batch = cache.batch;
    let seq_len = cache.seq_len;
    let bh = batch * h;
    let bh4 = batch * h4;

    with_vram_session(gpu_id, |sess| {
        let mut d_cur_out = sess.upload_f32(d_output)?;
        let d_hn_in = sess.upload_f32(d_hn)?;
        let d_cn_in = sess.upload_f32(d_cn)?;
        let d_h0_out = sess.alloc_f32(units * bh)?;
        let d_c0_out = sess.alloc_f32(units * bh)?;
        let d_dh_next = sess.alloc_f32(bh)?;
        let d_dc_next = sess.alloc_f32(bh)?;
        let d_dg_all = sess.alloc_f32(batch * seq_len * h4)?;
        let d_dg_steps = sess.alloc_f32(seq_len * bh4)?;
        let d_db_tmp = sess.alloc_f32(h4)?;

        let mut d_weight_ih: Vec<Vec<f32>> = cache
            .w_ih_lens
            .iter()
            .map(|&len| vec![0.0f32; len])
            .collect();
        let mut d_weight_hh: Vec<Vec<f32>> = cache
            .w_hh_lens
            .iter()
            .map(|&len| vec![0.0f32; len])
            .collect();
        let mut d_bias_ih: Vec<Option<Vec<f32>>> = vec![None; units];
        let mut d_bias_hh: Vec<Option<Vec<f32>>> = vec![None; units];

        for layer in (0..cache.num_layers).rev() {
            let in_dim = if layer == 0 {
                cache.input_size
            } else {
                h * dirs
            };
            let out_dim = h * dirs;
            let d_layer_in = sess.alloc_f32(batch * seq_len * in_dim)?;
            let d_x_layer = &cache.d_layer_inputs[layer];

            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.copy_f32(d_hn_in.ptr_offset_f32(u * bh), d_dh_next.ptr(), bh)?;
                sess.copy_f32(d_cn_in.ptr_offset_f32(u * bh), d_dc_next.ptr(), bh)?;

                for step in (0..seq_len).rev() {
                    let t = if dir == 0 { step } else { seq_len - 1 - step };
                    let off = step * bh;
                    let p_dg_step = d_dg_steps.ptr_offset_f32(step * bh4);
                    sess.lstm_step_bwd_dev(
                        d_cur_out.ptr(),
                        d_dh_next.ptr(),
                        d_dc_next.ptr(),
                        cache.d_unit_all_c[u].ptr_offset_f32(off),
                        cache.d_unit_i[u].ptr_offset_f32(off),
                        cache.d_unit_f[u].ptr_offset_f32(off),
                        cache.d_unit_g[u].ptr_offset_f32(off),
                        cache.d_unit_o[u].ptr_offset_f32(off),
                        cache.d_unit_tc[u].ptr_offset_f32(off),
                        d_dg_all.ptr(),
                        p_dg_step,
                        batch,
                        seq_len,
                        h,
                        out_dim,
                        t,
                        dir * h,
                    )?;
                    sess.sgemm_dev(
                        batch,
                        h,
                        h4,
                        p_dg_step,
                        cache.d_weight_hh[u].ptr(),
                        d_dh_next.ptr(),
                        false,
                        false,
                        1.0,
                        0.0,
                        cache.dtype,
                    )?;
                }

                sess.copy_f32(d_dh_next.ptr(), d_h0_out.ptr_offset_f32(u * bh), bh)?;
                sess.copy_f32(d_dc_next.ptr(), d_c0_out.ptr_offset_f32(u * bh), bh)?;

                if cache.has_bias_ih[u] || cache.has_bias_hh[u] {
                    sess.sum_rows_f32(d_dg_steps.ptr(), d_db_tmp.ptr(), seq_len * batch, h4)?;
                    let mut db_host = vec![0.0f32; h4];
                    sess.dtoh_f32(&mut db_host, &d_db_tmp)?;
                    if cache.has_bias_ih[u] {
                        d_bias_ih[u] = Some(db_host.clone());
                    }
                    if cache.has_bias_hh[u] {
                        d_bias_hh[u] = Some(db_host);
                    }
                }

                let d_dw_hh = sess.alloc_f32(cache.w_hh_lens[u])?;
                sess.sgemm_dev(
                    h4,
                    h,
                    seq_len * batch,
                    d_dg_steps.ptr(),
                    cache.d_unit_all_h[u].ptr(),
                    d_dw_hh.ptr(),
                    true,
                    false,
                    1.0,
                    0.0,
                    cache.dtype,
                )?;
                let d_dw_ih = sess.alloc_f32(cache.w_ih_lens[u])?;
                sess.sgemm_dev(
                    h4,
                    in_dim,
                    batch * seq_len,
                    d_dg_all.ptr(),
                    d_x_layer.ptr(),
                    d_dw_ih.ptr(),
                    true,
                    false,
                    1.0,
                    0.0,
                    cache.dtype,
                )?;
                sess.sgemm_dev(
                    batch * seq_len,
                    in_dim,
                    h4,
                    d_dg_all.ptr(),
                    cache.d_weight_ih[u].ptr(),
                    d_layer_in.ptr(),
                    false,
                    false,
                    1.0,
                    if dir == 0 { 0.0 } else { 1.0 },
                    cache.dtype,
                )?;

                sess.dtoh_f32(&mut d_weight_hh[u], &d_dw_hh)?;
                sess.dtoh_f32(&mut d_weight_ih[u], &d_dw_ih)?;
            }

            d_cur_out = d_layer_in;
        }

        let mut d_input = vec![0.0f32; batch * seq_len * cache.input_size];
        let mut d_h0 = vec![0.0f32; units * bh];
        let mut d_c0 = vec![0.0f32; units * bh];
        sess.dtoh_f32(&mut d_input, &d_cur_out)?;
        sess.dtoh_f32(&mut d_h0, &d_h0_out)?;
        sess.dtoh_f32(&mut d_c0, &d_c0_out)?;

        Ok(CudaSeqGradOutput {
            d_input,
            d_h0,
            d_c0: Some(d_c0),
            d_weight_ih,
            d_weight_hh,
            d_bias_ih,
            d_bias_hh,
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SeqCellKind {
    Rnn { is_relu: bool },
    Gru,
    Lstm,
}

impl SeqCellKind {
    #[inline]
    pub(crate) fn gate_mult(self) -> usize {
        match self {
            Self::Rnn { .. } => 1,
            Self::Gru => 3,
            Self::Lstm => 4,
        }
    }

    #[inline]
    fn packed_bias_elems(self, h: usize) -> usize {
        match self {
            Self::Rnn { .. } => h,
            Self::Gru => 4 * h,
            Self::Lstm => 4 * h,
        }
    }

    #[inline]
    fn label(self) -> &'static str {
        match self {
            Self::Rnn { .. } => "RNN",
            Self::Gru => "GRU",
            Self::Lstm => "LSTM",
        }
    }
}

struct SeqTrainUnitState {
    w_ih_idx: usize,
    w_hh_idx: usize,
    b_ih_idx: Option<usize>,
    b_hh_idx: Option<usize>,
    has_bias_any: bool,
    d_b_packed: CudaDeviceBuf,
    d_all_h: CudaDeviceBuf,
    d_all_c: Option<CudaDeviceBuf>,
    gate_bufs: Vec<CudaDeviceBuf>,
}

#[allow(clippy::too_many_arguments)]
fn validate_seq_train_args(
    kind: SeqCellKind,
    x: &[f32],
    target: &[f32],
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    weight_ih: &[&mut [f32]],
    weight_hh: &[&mut [f32]],
    bias_ih: &[Option<&mut [f32]>],
    bias_hh: &[Option<&mut [f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
) -> OchreResult<()> {
    let label = kind.label();
    if batch == 0 || seq_len == 0 || input_size == 0 || hidden_size == 0 || num_layers == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} train_steps dimensions must all be > 0 ( >_< )"
        )));
    }
    if steps == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} train_steps steps must be > 0 ( >_< )"
        )));
    }
    if !lr.is_finite() || lr < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} train_steps lr={lr} must be finite and >= 0 ( >_< )"
        )));
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} train_steps weight_decay={weight_decay} must be finite and >= 0 ( >_< )"
        )));
    }
    if let Some(gc) = grad_clip
        && (!gc.is_finite() || gc < 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} train_steps grad_clip={gc} must be finite and >= 0 ( >_< )"
        )));
    }
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let gates = kind.gate_mult() * hidden_size;
    let bh = batch * hidden_size;
    if x.len() != batch * seq_len * input_size {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} input length {} != expected {} ( >_< )",
            x.len(),
            batch * seq_len * input_size
        )));
    }
    if target.len() != batch * seq_len * hidden_size * dirs {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} target length {} != expected {} ( >_< )",
            target.len(),
            batch * seq_len * hidden_size * dirs
        )));
    }
    if let Some(h_init) = h0
        && h_init.len() != units * bh
    {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} h0 length mismatch ( >_< )"
        )));
    }
    if let Some(c_init) = c0
        && c_init.len() != units * bh
    {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} c0 length mismatch ( >_< )"
        )));
    }
    if weight_ih.len() != units
        || weight_hh.len() != units
        || bias_ih.len() != units
        || bias_hh.len() != units
    {
        return Err(OchreError::InvalidParameter(format!(
            "CUDA {label} weight/bias unit count mismatch ( >_< )"
        )));
    }
    for u in 0..units {
        let layer = u / dirs;
        let in_dim = if layer == 0 {
            input_size
        } else {
            hidden_size * dirs
        };
        if weight_ih[u].len() != gates * in_dim || weight_hh[u].len() != gates * hidden_size {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA {label} unit {u} weight size mismatch ( >_< )"
            )));
        }
        if let Some(b) = bias_ih[u].as_deref()
            && b.len() != gates
        {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA {label} unit {u} bias_ih size mismatch ( >_< )"
            )));
        }
        if let Some(b) = bias_hh[u].as_deref()
            && b.len() != gates
        {
            return Err(OchreError::InvalidParameter(format!(
                "CUDA {label} unit {u} bias_hh size mismatch ( >_< )"
            )));
        }
    }
    Ok(())
}

fn pack_seq_unit_bias_dev(
    sess: &CudaVramSession<'_>,
    kind: SeqCellKind,
    h: usize,
    b_ih_ptr: Option<CuDevicePtr>,
    b_hh_ptr: Option<CuDevicePtr>,
    d_b_packed: CuDevicePtr,
) -> OchreResult<()> {
    match kind {
        SeqCellKind::Rnn { .. } | SeqCellKind::Lstm => {
            let gates = kind.gate_mult() * h;
            match (b_ih_ptr, b_hh_ptr) {
                (Some(bih), Some(bhh)) => {
                    sess.copy_f32(bih, d_b_packed, gates)?;
                    sess.add_inplace_dev_f32(d_b_packed, bhh, gates)?;
                }
                (Some(bih), None) => sess.copy_f32(bih, d_b_packed, gates)?,
                (None, Some(bhh)) => sess.copy_f32(bhh, d_b_packed, gates)?,
                (None, None) => {}
            }
        }
        SeqCellKind::Gru => {
            sess.fill_f32(d_b_packed, 0.0, 4 * h)?;
            if let Some(bih) = b_ih_ptr {
                sess.copy_f32(bih, d_b_packed, 2 * h)?;
                sess.copy_f32(
                    bih + ((2 * h * 4) as u64),
                    d_b_packed + ((2 * h * 4) as u64),
                    h,
                )?;
            }
            if let Some(bhh) = b_hh_ptr {
                sess.add_inplace_dev_f32(d_b_packed, bhh, 2 * h)?;
                sess.copy_f32(
                    bhh + ((2 * h * 4) as u64),
                    d_b_packed + ((3 * h * 4) as u64),
                    h,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn seq_train_unit_fwd_dev(
    sess: &mut CudaVramSession<'_>,
    kind: SeqCellKind,
    unit: &SeqTrainUnitState,
    d_params: &[CudaDeviceBuf],
    d_x_layer: CuDevicePtr,
    d_layer_out: CuDevicePtr,
    d_h0: Option<&CudaDeviceBuf>,
    d_c0: Option<&CudaDeviceBuf>,
    d_gi_all: CuDevicePtr,
    d_gh: CuDevicePtr,
    batch: usize,
    seq_len: usize,
    in_dim: usize,
    h: usize,
    out_dim: usize,
    u: usize,
    dir: usize,
    dtype: DType,
) -> OchreResult<()> {
    let gates = kind.gate_mult() * h;
    let bh = batch * h;
    let d_w_ih = d_params[unit.w_ih_idx].ptr();
    let d_w_hh = d_params[unit.w_hh_idx].ptr();

    sess.sgemm_dev(
        batch * seq_len,
        gates,
        in_dim,
        d_x_layer,
        d_w_ih,
        d_gi_all,
        false,
        true,
        1.0,
        0.0,
        dtype,
    )?;

    if use_persistent_seq(kind.gate_mult(), batch, h) {
        let h0_ptr = d_h0.map_or(0, |b| b.ptr_offset_f32(u * bh));
        let c0_ptr = d_c0.map_or(0, |b| b.ptr_offset_f32(u * bh));
        let d_w_hh_t = sess.alloc_f32(gates * h)?;
        sess.transpose_2d_f32(d_w_hh, d_w_hh_t.ptr(), gates, h)?;
        match kind {
            SeqCellKind::Rnn { is_relu } => sess.rnn_seq_fwd_dev(
                d_gi_all,
                d_w_hh_t.ptr(),
                unit.d_b_packed.ptr(),
                h0_ptr,
                unit.d_all_h.ptr(),
                0,
                d_layer_out,
                batch,
                seq_len,
                h,
                out_dim,
                dir * h,
                dir,
                is_relu,
                unit.has_bias_any,
                true,
            )?,
            SeqCellKind::Gru => sess.gru_seq_fwd_dev(
                d_gi_all,
                d_w_hh_t.ptr(),
                unit.d_b_packed.ptr(),
                h0_ptr,
                unit.d_all_h.ptr(),
                0,
                d_layer_out,
                unit.gate_bufs[0].ptr(),
                unit.gate_bufs[1].ptr(),
                unit.gate_bufs[2].ptr(),
                unit.gate_bufs[3].ptr(),
                batch,
                seq_len,
                h,
                out_dim,
                dir * h,
                dir,
                true,
            )?,
            SeqCellKind::Lstm => {
                let all_c = unit.d_all_c.as_ref().ok_or_else(|| {
                    OchreError::DeviceError("Missing LSTM cell state buffer ( >_< )".to_string())
                })?;
                sess.lstm_seq_fwd_dev(
                    d_gi_all,
                    d_w_hh_t.ptr(),
                    unit.d_b_packed.ptr(),
                    h0_ptr,
                    c0_ptr,
                    unit.d_all_h.ptr(),
                    all_c.ptr(),
                    0,
                    0,
                    d_layer_out,
                    unit.gate_bufs[0].ptr(),
                    unit.gate_bufs[1].ptr(),
                    unit.gate_bufs[2].ptr(),
                    unit.gate_bufs[3].ptr(),
                    unit.gate_bufs[4].ptr(),
                    batch,
                    seq_len,
                    h,
                    out_dim,
                    dir * h,
                    dir,
                    true,
                )?;
            }
        }
        return Ok(());
    }

    if let Some(h0_buf) = d_h0 {
        sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), unit.d_all_h.ptr(), bh)?;
    } else {
        sess.fill_f32(unit.d_all_h.ptr(), 0.0, bh)?;
    }
    if let Some(ref all_c) = unit.d_all_c {
        if let Some(c0_buf) = d_c0 {
            sess.copy_f32(c0_buf.ptr_offset_f32(u * bh), all_c.ptr(), bh)?;
        } else {
            sess.fill_f32(all_c.ptr(), 0.0, bh)?;
        }
    }

    for step in 0..seq_len {
        let t = if dir == 0 { step } else { seq_len - 1 - step };
        let p_hp = unit.d_all_h.ptr_offset_f32(step * bh);
        let p_hc = unit.d_all_h.ptr_offset_f32((step + 1) * bh);
        sess.sgemm_dev(
            batch, gates, h, p_hp, d_w_hh, d_gh, false, true, 1.0, 0.0, dtype,
        )?;
        match kind {
            SeqCellKind::Rnn { is_relu } => sess.rnn_step_fwd_dev(
                d_gi_all,
                d_gh,
                unit.d_b_packed.ptr(),
                p_hc,
                d_layer_out,
                batch,
                seq_len,
                h,
                out_dim,
                t,
                dir * h,
                is_relu,
                unit.has_bias_any,
            )?,
            SeqCellKind::Gru => sess.gru_step_fwd_dev(
                d_gi_all,
                d_gh,
                unit.d_b_packed.ptr(),
                p_hp,
                p_hc,
                d_layer_out,
                unit.gate_bufs[0].ptr_offset_f32(step * bh),
                unit.gate_bufs[1].ptr_offset_f32(step * bh),
                unit.gate_bufs[2].ptr_offset_f32(step * bh),
                unit.gate_bufs[3].ptr_offset_f32(step * bh),
                batch,
                seq_len,
                h,
                out_dim,
                t,
                dir * h,
                true,
            )?,
            SeqCellKind::Lstm => {
                let all_c = unit.d_all_c.as_ref().ok_or_else(|| {
                    OchreError::DeviceError("Missing LSTM cell state buffer ( >_< )".to_string())
                })?;
                sess.lstm_step_fwd_dev(
                    d_gi_all,
                    d_gh,
                    unit.d_b_packed.ptr(),
                    all_c.ptr_offset_f32(step * bh),
                    p_hc,
                    all_c.ptr_offset_f32((step + 1) * bh),
                    d_layer_out,
                    unit.gate_bufs[0].ptr_offset_f32(step * bh),
                    unit.gate_bufs[1].ptr_offset_f32(step * bh),
                    unit.gate_bufs[2].ptr_offset_f32(step * bh),
                    unit.gate_bufs[3].ptr_offset_f32(step * bh),
                    unit.gate_bufs[4].ptr_offset_f32(step * bh),
                    batch,
                    seq_len,
                    h,
                    out_dim,
                    t,
                    dir * h,
                    true,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn seq_train_unit_bwd_dev(
    sess: &mut CudaVramSession<'_>,
    kind: SeqCellKind,
    unit: &SeqTrainUnitState,
    d_params: &[CudaDeviceBuf],
    d_grads: &[CudaDeviceBuf],
    d_cur_out: CuDevicePtr,
    d_x_layer: CuDevicePtr,
    d_layer_in: Option<CuDevicePtr>,
    d_dh_next: CuDevicePtr,
    d_dc_next: Option<CuDevicePtr>,
    d_dgi_all: CuDevicePtr,
    d_dgh_steps: CuDevicePtr,
    batch: usize,
    seq_len: usize,
    in_dim: usize,
    h: usize,
    out_dim: usize,
    dir: usize,
    dtype: DType,
) -> OchreResult<()> {
    let gates = kind.gate_mult() * h;
    let bh = batch * h;
    let b_gates = batch * gates;
    let d_w_ih = d_params[unit.w_ih_idx].ptr();
    let d_w_hh = d_params[unit.w_hh_idx].ptr();

    if use_persistent_seq(kind.gate_mult(), batch, h) {
        match kind {
            SeqCellKind::Rnn { is_relu } => sess.rnn_seq_bwd_dev(
                d_cur_out,
                d_w_hh,
                unit.d_all_h.ptr(),
                d_dgh_steps,
                d_dgi_all,
                0,
                batch,
                seq_len,
                h,
                out_dim,
                dir * h,
                dir,
                is_relu,
            )?,
            SeqCellKind::Gru => sess.gru_seq_bwd_dev(
                d_cur_out,
                d_w_hh,
                unit.d_all_h.ptr(),
                unit.gate_bufs[0].ptr(),
                unit.gate_bufs[1].ptr(),
                unit.gate_bufs[2].ptr(),
                unit.gate_bufs[3].ptr(),
                d_dgi_all,
                d_dgh_steps,
                0,
                batch,
                seq_len,
                h,
                out_dim,
                dir * h,
                dir,
            )?,
            SeqCellKind::Lstm => {
                let all_c = unit.d_all_c.as_ref().ok_or_else(|| {
                    OchreError::DeviceError("Missing LSTM cell state buffer ( >_< )".to_string())
                })?;
                sess.lstm_seq_bwd_dev(
                    d_cur_out,
                    d_w_hh,
                    all_c.ptr(),
                    unit.gate_bufs[0].ptr(),
                    unit.gate_bufs[1].ptr(),
                    unit.gate_bufs[2].ptr(),
                    unit.gate_bufs[3].ptr(),
                    unit.gate_bufs[4].ptr(),
                    d_dgi_all,
                    d_dgh_steps,
                    0,
                    0,
                    batch,
                    seq_len,
                    h,
                    out_dim,
                    dir * h,
                    dir,
                )?;
            }
        }
    } else {
        sess.fill_f32(d_dh_next, 0.0, bh)?;
        if let Some(dc_next) = d_dc_next {
            sess.fill_f32(dc_next, 0.0, bh)?;
        }

        for step in (0..seq_len).rev() {
            let t = if dir == 0 { step } else { seq_len - 1 - step };
            let p_dgh = d_dgh_steps + ((step * b_gates * 4) as u64);
            match kind {
                SeqCellKind::Rnn { is_relu } => {
                    sess.rnn_step_bwd_dev(
                        d_cur_out,
                        d_dh_next,
                        unit.d_all_h.ptr_offset_f32((step + 1) * bh),
                        p_dgh,
                        d_dgi_all,
                        batch,
                        seq_len,
                        h,
                        out_dim,
                        t,
                        dir * h,
                        is_relu,
                    )?;
                    sess.sgemm_dev(
                        batch, h, h, p_dgh, d_w_hh, d_dh_next, false, false, 1.0, 0.0, dtype,
                    )?;
                }
                SeqCellKind::Gru => {
                    let off = step * bh;
                    sess.gru_step_bwd_dev(
                        d_cur_out,
                        d_dh_next,
                        unit.d_all_h.ptr_offset_f32(off),
                        unit.gate_bufs[0].ptr_offset_f32(off),
                        unit.gate_bufs[1].ptr_offset_f32(off),
                        unit.gate_bufs[2].ptr_offset_f32(off),
                        unit.gate_bufs[3].ptr_offset_f32(off),
                        d_dgi_all,
                        p_dgh,
                        batch,
                        seq_len,
                        h,
                        out_dim,
                        t,
                        dir * h,
                    )?;
                    sess.sgemm_dev(
                        batch, h, gates, p_dgh, d_w_hh, d_dh_next, false, false, 1.0, 1.0, dtype,
                    )?;
                }
                SeqCellKind::Lstm => {
                    let off = step * bh;
                    let all_c = unit.d_all_c.as_ref().ok_or_else(|| {
                        OchreError::DeviceError(
                            "Missing LSTM cell state buffer ( >_< )".to_string(),
                        )
                    })?;
                    let dc_next = d_dc_next.ok_or_else(|| {
                        OchreError::DeviceError("Missing LSTM dc_next buffer ( >_< )".to_string())
                    })?;
                    sess.lstm_step_bwd_dev(
                        d_cur_out,
                        d_dh_next,
                        dc_next,
                        all_c.ptr_offset_f32(off),
                        unit.gate_bufs[0].ptr_offset_f32(off),
                        unit.gate_bufs[1].ptr_offset_f32(off),
                        unit.gate_bufs[2].ptr_offset_f32(off),
                        unit.gate_bufs[3].ptr_offset_f32(off),
                        unit.gate_bufs[4].ptr_offset_f32(off),
                        d_dgi_all,
                        p_dgh,
                        batch,
                        seq_len,
                        h,
                        out_dim,
                        t,
                        dir * h,
                    )?;
                    sess.sgemm_dev(
                        batch, h, gates, p_dgh, d_w_hh, d_dh_next, false, false, 1.0, 0.0, dtype,
                    )?;
                }
            }
        }
    }

    match kind {
        SeqCellKind::Gru => {
            if let Some(idx) = unit.b_ih_idx {
                sess.sum_rows_f32(d_dgi_all, d_grads[idx].ptr(), batch * seq_len, gates)?;
            }
            if let Some(idx) = unit.b_hh_idx {
                sess.sum_rows_f32(d_dgh_steps, d_grads[idx].ptr(), seq_len * batch, gates)?;
            }
        }
        SeqCellKind::Rnn { .. } | SeqCellKind::Lstm => {
            if let Some(ih_idx) = unit.b_ih_idx {
                sess.sum_rows_f32(d_dgh_steps, d_grads[ih_idx].ptr(), seq_len * batch, gates)?;
                if let Some(hh_idx) = unit.b_hh_idx {
                    sess.copy_f32(d_grads[ih_idx].ptr(), d_grads[hh_idx].ptr(), gates)?;
                }
            } else if let Some(hh_idx) = unit.b_hh_idx {
                sess.sum_rows_f32(d_dgh_steps, d_grads[hh_idx].ptr(), seq_len * batch, gates)?;
            }
        }
    }

    sess.sgemm_dev(
        gates,
        h,
        seq_len * batch,
        d_dgh_steps,
        unit.d_all_h.ptr(),
        d_grads[unit.w_hh_idx].ptr(),
        true,
        false,
        1.0,
        0.0,
        dtype,
    )?;
    sess.sgemm_dev(
        gates,
        in_dim,
        batch * seq_len,
        d_dgi_all,
        d_x_layer,
        d_grads[unit.w_ih_idx].ptr(),
        true,
        false,
        1.0,
        0.0,
        dtype,
    )?;
    if let Some(layer_in) = d_layer_in {
        sess.sgemm_dev(
            batch * seq_len,
            in_dim,
            gates,
            d_dgi_all,
            d_w_ih,
            layer_in,
            false,
            false,
            1.0,
            if dir == 0 { 0.0 } else { 1.0 },
            dtype,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cuda_seq_train_steps_inner(
    gpu_id: usize,
    kind: SeqCellKind,
    x: &[f32],
    target: &[f32],
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    weight_ih: &mut [&mut [f32]],
    weight_hh: &mut [&mut [f32]],
    bias_ih: &mut [Option<&mut [f32]>],
    bias_hh: &mut [Option<&mut [f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
) -> Option<OchreResult<Vec<f32>>> {
    if let Err(e) = validate_seq_train_args(
        kind,
        x,
        target,
        h0,
        c0,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        steps,
        lr,
        weight_decay,
        grad_clip,
    ) {
        return Some(Err(e));
    }

    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let h = hidden_size;
    let gates = kind.gate_mult() * h;
    let bh = batch * h;
    let out_dim = h * dirs;
    let rows = batch * seq_len;

    let use_persistent = use_persistent_seq(kind.gate_mult(), batch, h);

    with_vram_session(gpu_id, |sess| {
        // Tier 1: Optional dynamic cuDNN for large-H GRU/LSTM multi-step training (`H > 128`).
        // For `H <= 128`, stay on OchreML's register-blocked persistent PTX (zero cuDNN RAM).
        if !use_persistent
            && matches!(kind, SeqCellKind::Gru | SeqCellKind::Lstm)
            && let Some(cudnn_res) = crate::backends::cudnn::try_cudnn_seq_train_steps(
                sess,
                gpu_id,
                kind,
                x,
                target,
                h0,
                c0,
                weight_ih,
                weight_hh,
                bias_ih,
                bias_hh,
                batch,
                seq_len,
                input_size,
                hidden_size,
                num_layers,
                bidirectional,
                dtype,
                steps,
                lr,
                weight_decay,
                grad_clip,
            )
        {
            return cudnn_res;
        }

        // 1. Upload inputs, targets, initial states, and weights ONCE.
        let d_x = sess.upload_f32(x)?;
        let d_target = sess.upload_f32(target)?;
        let d_h0 = match h0 {
            Some(hi) => Some(sess.upload_f32(hi)?),
            None => None,
        };
        let d_c0 = match c0 {
            Some(ci) => Some(sess.upload_f32(ci)?),
            None => None,
        };

        let mut d_params = Vec::with_capacity(units * 4);
        let mut d_grads = Vec::with_capacity(units * 4);
        let mut d_opt_m = Vec::with_capacity(units * 4);
        let mut d_opt_v = Vec::with_capacity(units * 4);
        let mut param_lens = Vec::with_capacity(units * 4);

        let mut push_param = |slice: &[f32]| -> OchreResult<usize> {
            let idx = d_params.len();
            let len = slice.len();
            param_lens.push(len);
            d_params.push(sess.upload_f32(slice)?);
            d_grads.push(sess.alloc_f32(len)?);
            d_opt_m.push(sess.alloc_zeros_f32(len)?);
            d_opt_v.push(sess.alloc_zeros_f32(len)?);
            Ok(idx)
        };

        let mut unit_states = Vec::with_capacity(units);
        for u in 0..units {
            let w_ih_idx = push_param(weight_ih[u])?;
            let w_hh_idx = push_param(weight_hh[u])?;
            let b_ih_idx = match bias_ih[u].as_deref() {
                Some(b) => Some(push_param(b)?),
                None => None,
            };
            let b_hh_idx = match bias_hh[u].as_deref() {
                Some(b) => Some(push_param(b)?),
                None => None,
            };
            let has_bias_any = b_ih_idx.is_some() || b_hh_idx.is_some();
            let d_b_packed = sess.alloc_zeros_f32(kind.packed_bias_elems(h))?;
            let d_all_h = sess.alloc_f32((seq_len + 1) * bh)?;
            let d_all_c = if kind == SeqCellKind::Lstm {
                Some(sess.alloc_f32((seq_len + 1) * bh)?)
            } else {
                None
            };
            let n_gate_bufs = match kind {
                SeqCellKind::Rnn { .. } => 0,
                SeqCellKind::Gru => 4,
                SeqCellKind::Lstm => 5,
            };
            let mut gate_bufs = Vec::with_capacity(n_gate_bufs);
            for _ in 0..n_gate_bufs {
                gate_bufs.push(sess.alloc_f32(seq_len * bh)?);
            }
            unit_states.push(SeqTrainUnitState {
                w_ih_idx,
                w_hh_idx,
                b_ih_idx,
                b_hh_idx,
                has_bias_any,
                d_b_packed,
                d_all_h,
                d_all_c,
                gate_bufs,
            });
        }

        // 2. Pre-allocate pooled layer activations, loss, and scratch buffers ONCE.
        let mut d_layer_acts = Vec::with_capacity(num_layers.saturating_sub(1));
        for _ in 1..num_layers {
            d_layer_acts.push(sess.alloc_f32(rows * out_dim)?);
        }
        let d_output = sess.alloc_f32(rows * out_dim)?;
        let d_doutput = sess.alloc_f32(rows * out_dim)?;
        let d_sq = sess.alloc_f32(rows * out_dim)?;
        let d_step_losses = sess.alloc_zeros_f32(steps)?;
        let d_norm_sq = sess.alloc_zeros_f32(1)?;

        let d_gi_all = sess.alloc_f32(rows * gates)?;
        let d_gh = sess.alloc_f32(batch * gates)?;
        let d_dgi_all = sess.alloc_f32(rows * gates)?;
        let d_dgh_steps = sess.alloc_f32(seq_len * batch * gates)?;
        let d_dh_next = sess.alloc_f32(bh)?;
        let d_dc_next = if kind == SeqCellKind::Lstm {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_layer_grad_a = if num_layers > 1 {
            Some(sess.alloc_f32(rows * out_dim)?)
        } else {
            None
        };
        let d_layer_grad_b = if num_layers > 1 {
            Some(sess.alloc_f32(rows * out_dim)?)
        } else {
            None
        };

        // 3. Run all training steps 100% asynchronously in VRAM (zero per-step host sync stalls).
        // For non-persistent cuBLAS sequence paths (`GRU`/`LSTM` at large `H`), capture forward
        // and backward passes into CUDA Graphs so all `steps` replay 96+ kernels in 1 launch each.
        let run_fwd = |sess: &mut CudaVramSession<'_>| -> OchreResult<()> {
            for unit in &unit_states {
                pack_seq_unit_bias_dev(
                    sess,
                    kind,
                    h,
                    unit.b_ih_idx.map(|i| d_params[i].ptr()),
                    unit.b_hh_idx.map(|i| d_params[i].ptr()),
                    unit.d_b_packed.ptr(),
                )?;
            }
            for layer in 0..num_layers {
                let in_dim = if layer == 0 { input_size } else { out_dim };
                let x_ptr = if layer == 0 {
                    d_x.ptr()
                } else {
                    d_layer_acts[layer - 1].ptr()
                };
                let out_ptr = if layer + 1 < num_layers {
                    d_layer_acts[layer].ptr()
                } else {
                    d_output.ptr()
                };
                for dir in 0..dirs {
                    let u = layer * dirs + dir;
                    seq_train_unit_fwd_dev(
                        sess,
                        kind,
                        &unit_states[u],
                        &d_params,
                        x_ptr,
                        out_ptr,
                        d_h0.as_ref(),
                        d_c0.as_ref(),
                        d_gi_all.ptr(),
                        d_gh.ptr(),
                        batch,
                        seq_len,
                        in_dim,
                        h,
                        out_dim,
                        u,
                        dir,
                        dtype,
                    )?;
                }
            }
            Ok(())
        };

        let run_bwd = |sess: &mut CudaVramSession<'_>| -> OchreResult<()> {
            let mut cur_out_ptr = d_doutput.ptr();
            for layer in (0..num_layers).rev() {
                let in_dim = if layer == 0 { input_size } else { out_dim };
                let x_ptr = if layer == 0 {
                    d_x.ptr()
                } else {
                    d_layer_acts[layer - 1].ptr()
                };
                let layer_in_ptr = if layer > 0 {
                    match (&d_layer_grad_a, &d_layer_grad_b) {
                        (Some(ga), Some(gb)) => {
                            if cur_out_ptr == ga.ptr() {
                                Some(gb.ptr())
                            } else {
                                Some(ga.ptr())
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                for dir in 0..dirs {
                    let u = layer * dirs + dir;
                    seq_train_unit_bwd_dev(
                        sess,
                        kind,
                        &unit_states[u],
                        &d_params,
                        &d_grads,
                        cur_out_ptr,
                        x_ptr,
                        layer_in_ptr,
                        d_dh_next.ptr(),
                        d_dc_next.as_ref().map(CudaDeviceBuf::ptr),
                        d_dgi_all.ptr(),
                        d_dgh_steps.ptr(),
                        batch,
                        seq_len,
                        in_dim,
                        h,
                        out_dim,
                        dir,
                        dtype,
                    )?;
                }
                if let Some(next_in) = layer_in_ptr {
                    cur_out_ptr = next_in;
                }
            }
            Ok(())
        };

        // Only amortize CUDA Graph capture/instantiation overhead (~10-14 ms) when `steps >= 16`.
        let use_graph = !use_persistent_seq(kind.gate_mult(), batch, h) && steps >= 16;
        let fwd_graph = if use_graph {
            sess.capture_graph(|s| run_fwd(s))
        } else {
            None
        };
        let bwd_graph = if use_graph {
            sess.capture_graph(|s| run_bwd(s))
        } else {
            None
        };

        for step in 0..steps {
            if let Some(ref g) = fwd_graph {
                sess.launch_graph(g)?;
            } else {
                run_fwd(sess)?;
            }

            sess.mse_grad_dev_f32(
                d_output.ptr(),
                d_target.ptr(),
                d_doutput.ptr(),
                d_sq.ptr(),
                d_step_losses.ptr_offset_f32(step),
                rows,
                out_dim,
            )?;

            if let Some(ref g) = bwd_graph {
                sess.launch_graph(g)?;
            } else {
                run_bwd(sess)?;
            }

            if let Some(max_norm) = grad_clip
                && max_norm > 0.0
            {
                sess.fill_f32(d_norm_sq.ptr(), 0.0, 1)?;
                for (dg, &len) in d_grads.iter().zip(param_lens.iter()) {
                    sess.reduce_sum_sq_add_f32(dg.ptr(), d_norm_sq.ptr(), len)?;
                }
                for (dg, &len) in d_grads.iter().zip(param_lens.iter()) {
                    sess.clip_scale_dev_f32(dg.ptr(), d_norm_sq.ptr(), max_norm, len)?;
                }
            }

            for i in 0..d_params.len() {
                sess.adamw_step_dev_f32(
                    d_params[i].ptr(),
                    d_grads[i].ptr(),
                    d_opt_m[i].ptr(),
                    d_opt_v[i].ptr(),
                    param_lens[i],
                    lr,
                    0.9,
                    0.999,
                    1e-8,
                    weight_decay,
                    step + 1,
                )?;
            }
        }

        // Download all step losses in a single transfer after the async training loop.
        let mut loss_history = vec![0.0f32; steps];
        sess.dtoh_f32(&mut loss_history, &d_step_losses)?;
        let inv_rows = 1.0f32 / (rows as f32);
        for v in &mut loss_history {
            *v *= inv_rows;
        }

        // 4. Download updated weights/biases back to host slices ONCE at the end, and
        // warm the VRAM weight cache with the already-resident F32 parameter buffers so
        // immediate post-training inference avoids a cold HtoD upload.
        let mut d_param_slots: Vec<Option<CudaDeviceBuf>> =
            d_params.into_iter().map(Some).collect();
        let download_param = |sess: &mut CudaVramSession<'_>,
                              slots: &mut [Option<CudaDeviceBuf>],
                              idx: usize,
                              dst: &mut [f32],
                              warm_cache: bool|
         -> OchreResult<()> {
            if let Some(buf) = slots[idx].take() {
                sess.dtoh_f32(dst, &buf)?;
                if dtype != DType::F32 {
                    let q = TensorStorage::from_f32_slice(dst, dtype).to_f32_vec();
                    dst.copy_from_slice(&q);
                } else if warm_cache {
                    sess.cache_existing_buf_f32(dst, buf);
                }
            }
            Ok(())
        };

        for (u, unit) in unit_states.into_iter().enumerate() {
            download_param(sess, &mut d_param_slots, unit.w_ih_idx, weight_ih[u], true)?;
            download_param(sess, &mut d_param_slots, unit.w_hh_idx, weight_hh[u], true)?;
            if let (Some(idx), Some(dst)) = (unit.b_ih_idx, bias_ih[u].as_deref_mut()) {
                download_param(sess, &mut d_param_slots, idx, dst, false)?;
            }
            if let (Some(idx), Some(dst)) = (unit.b_hh_idx, bias_hh[u].as_deref_mut()) {
                download_param(sess, &mut d_param_slots, idx, dst, false)?;
            }
            if dtype == DType::F32 {
                let mut packed = vec![0.0f32; kind.packed_bias_elems(h)];
                match kind {
                    SeqCellKind::Gru => {
                        if let Some(v) = bias_ih[u].as_deref() {
                            for j in 0..h {
                                packed[j] += v[j];
                                packed[h + j] += v[h + j];
                                packed[2 * h + j] = v[2 * h + j];
                            }
                        }
                        if let Some(v) = bias_hh[u].as_deref() {
                            for j in 0..h {
                                packed[j] += v[j];
                                packed[h + j] += v[h + j];
                                packed[3 * h + j] = v[2 * h + j];
                            }
                        }
                    }
                    SeqCellKind::Rnn { .. } | SeqCellKind::Lstm => {
                        if let Some(v) = bias_ih[u].as_deref() {
                            for (d, &s) in packed.iter_mut().zip(v.iter()) {
                                *d += s;
                            }
                        }
                        if let Some(v) = bias_hh[u].as_deref() {
                            for (d, &s) in packed.iter_mut().zip(v.iter()) {
                                *d += s;
                            }
                        }
                    }
                }
                let _ = sess.upload_cached_f32(&packed);
                if use_persistent_seq(kind.gate_mult(), batch, h)
                    && let Ok(w_hh_ptr) = sess.upload_cached_f32(weight_hh[u])
                {
                    let _ = sess.upload_cached_transposed_f32(weight_hh[u], w_hh_ptr, gates, h);
                }
            }
        }

        Ok(loss_history)
    })
}

/// Downloads `len` `f32` elements from a VRAM-resident `CudaDeviceBuf` on `gpu_id`.
pub fn cuda_download_buf_f32(
    gpu_id: usize,
    buf: &CudaDeviceBuf,
    len: usize,
) -> OchreResult<Vec<f32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    with_vram_session(gpu_id, |sess| {
        let mut out = vec![0.0f32; len];
        sess.dtoh_f32(&mut out, buf)?;
        Ok(out)
    })
    .ok_or_else(|| {
        OchreError::DeviceError(format!(
            "CUDA device {gpu_id} unavailable while downloading VRAM tensor (´；ω；`)"
        ))
    })?
}

/// Uploads an `f32` slice once into a VRAM-resident `CudaDeviceBuf` on `gpu_id`.
pub fn cuda_upload_buf_f32(gpu_id: usize, src: &[f32]) -> Option<OchreResult<CudaDeviceBuf>> {
    with_vram_session(gpu_id, |sess| sess.upload_f32(src))
}

/// 100% VRAM-resident inference-only sequence forward pass (RNN / GRU / LSTM) returning
/// device buffers `(d_out, d_hn, Option<d_cn>)` after `cuCtxSynchronize()` with zero DtoH copy.
#[allow(clippy::too_many_arguments)]
fn cuda_seq_forward_vram_inner(
    gpu_id: usize,
    kind: SeqCellKind,
    x: &[f32],
    x_vram: Option<&CudaDeviceBuf>,
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
) -> Option<OchreResult<(CudaDeviceBuf, CudaDeviceBuf, Option<CudaDeviceBuf>)>> {
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let h = hidden_size;
    let gates = kind.gate_mult() * h;
    let bh = batch * h;
    if h == 0 {
        return None;
    }
    let use_persistent = use_persistent_seq(kind.gate_mult(), batch, h);

    with_vram_session(gpu_id, |sess| {
        if x_vram.is_none() && x.len() != batch * seq_len * input_size {
            return Err(OchreError::InvalidParameter(
                "CUDA sequence VRAM input length mismatch ( >_< )".to_string(),
            ));
        }

        // Tier 1: Optional dynamic cuDNN VRAM-resident inference (warm weightSpace cache).
        // Skip cuDNN when single-CTA persistent PTX is active (Elman RNN H <= 128), which already
        // warmed the session weight/transpose cache during `train_steps` and runs in ~0.25 ms.
        if !use_persistent
            && let Some(cudnn_res) = crate::backends::cudnn::try_cudnn_seq_forward_vram(
                sess,
                gpu_id,
                kind,
                x,
                x_vram,
                h0,
                c0,
                weight_ih,
                weight_hh,
                bias_ih,
                bias_hh,
                batch,
                seq_len,
                input_size,
                hidden_size,
                num_layers,
                bidirectional,
                dtype,
            )
        {
            return cudnn_res;
        }

        let mut d_w_ih = Vec::with_capacity(units);
        let mut d_w_hh = Vec::with_capacity(units);
        let mut d_w_hh_t = Vec::with_capacity(units);
        let mut d_b = Vec::with_capacity(units);
        let mut has_bias_any = Vec::with_capacity(units);
        for u in 0..units {
            d_w_ih.push(sess.upload_cached_f32(weight_ih[u])?);
            let w_hh_ptr = sess.upload_cached_f32(weight_hh[u])?;
            d_w_hh.push(w_hh_ptr);
            if use_persistent {
                d_w_hh_t.push(sess.upload_cached_transposed_f32(
                    weight_hh[u],
                    w_hh_ptr,
                    gates,
                    h,
                )?);
            }
            let hb = bias_ih[u].is_some() || bias_hh[u].is_some();
            has_bias_any.push(hb);
            let mut packed = vec![0.0f32; kind.packed_bias_elems(h)];
            match kind {
                SeqCellKind::Gru => {
                    if let Some(v) = bias_ih[u] {
                        for j in 0..h {
                            packed[j] += v[j];
                            packed[h + j] += v[h + j];
                            packed[2 * h + j] = v[2 * h + j];
                        }
                    }
                    if let Some(v) = bias_hh[u] {
                        for j in 0..h {
                            packed[j] += v[j];
                            packed[h + j] += v[h + j];
                            packed[3 * h + j] = v[2 * h + j];
                        }
                    }
                }
                SeqCellKind::Rnn { .. } | SeqCellKind::Lstm => {
                    if let Some(v) = bias_ih[u] {
                        for (d, &s) in packed.iter_mut().zip(v.iter()) {
                            *d += s;
                        }
                    }
                    if let Some(v) = bias_hh[u] {
                        for (d, &s) in packed.iter_mut().zip(v.iter()) {
                            *d += s;
                        }
                    }
                }
            }
            d_b.push(sess.upload_cached_f32(&packed)?);
        }

        let x_in_ptr = match x_vram {
            Some(buf) => buf.ptr(),
            None => sess.upload_cached_f32(x)?,
        };
        let d_h0 = match h0 {
            Some(hi) => Some(sess.upload_f32(hi)?),
            None => None,
        };
        let d_c0 = match c0 {
            Some(ci) => Some(sess.upload_f32(ci)?),
            None => None,
        };
        let d_hn = sess.alloc_f32(units * bh)?;
        let d_cn = if kind == SeqCellKind::Lstm {
            Some(sess.alloc_f32(units * bh)?)
        } else {
            None
        };
        let d_gi_all = sess.alloc_f32(batch * seq_len * gates)?;
        let d_gh = if !use_persistent {
            Some(sess.alloc_f32(batch * gates)?)
        } else {
            None
        };
        let d_h_ping = if !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_h_pong = if !use_persistent {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_c_ping = if !use_persistent && kind == SeqCellKind::Lstm {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_c_pong = if !use_persistent && kind == SeqCellKind::Lstm {
            Some(sess.alloc_f32(bh)?)
        } else {
            None
        };
        let d_coop_bar = if !use_persistent && matches!(kind, SeqCellKind::Gru | SeqCellKind::Lstm)
        {
            Some(sess.alloc_f32(1)?)
        } else {
            None
        };

        let mut cur_buf: Option<CudaDeviceBuf> = None;
        for layer in 0..num_layers {
            let in_dim = if layer == 0 { input_size } else { h * dirs };
            let out_dim = h * dirs;
            let in_ptr = cur_buf.as_ref().map_or(x_in_ptr, CudaDeviceBuf::ptr);
            let d_layer_out = sess.alloc_f32(batch * seq_len * out_dim)?;
            for dir in 0..dirs {
                let u = layer * dirs + dir;
                sess.sgemm_dev(
                    batch * seq_len,
                    gates,
                    in_dim,
                    in_ptr,
                    d_w_ih[u],
                    d_gi_all.ptr(),
                    false,
                    true,
                    1.0,
                    0.0,
                    dtype,
                )?;
                if use_persistent {
                    let w_hh_t_ptr = d_w_hh_t[u];
                    let h0_ptr = d_h0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let c0_ptr = d_c0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    match kind {
                        SeqCellKind::Rnn { is_relu } => sess.rnn_seq_fwd_dev(
                            d_gi_all.ptr(),
                            w_hh_t_ptr,
                            d_b[u],
                            h0_ptr,
                            0,
                            d_hn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            is_relu,
                            has_bias_any[u],
                            false,
                        )?,
                        SeqCellKind::Gru => sess.gru_seq_fwd_dev(
                            d_gi_all.ptr(),
                            w_hh_t_ptr,
                            d_b[u],
                            h0_ptr,
                            0,
                            d_hn.ptr_offset_f32(u * bh),
                            d_layer_out.ptr(),
                            0,
                            0,
                            0,
                            0,
                            batch,
                            seq_len,
                            h,
                            out_dim,
                            dir * h,
                            dir,
                            false,
                        )?,
                        SeqCellKind::Lstm => {
                            let cn_ptr = d_cn.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                            sess.lstm_seq_fwd_dev(
                                d_gi_all.ptr(),
                                w_hh_t_ptr,
                                d_b[u],
                                h0_ptr,
                                c0_ptr,
                                0,
                                0,
                                d_hn.ptr_offset_f32(u * bh),
                                cn_ptr,
                                d_layer_out.ptr(),
                                0,
                                0,
                                0,
                                0,
                                0,
                                batch,
                                seq_len,
                                h,
                                out_dim,
                                dir * h,
                                dir,
                                false,
                            )?;
                        }
                    }
                } else {
                    let h0_ptr = d_h0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let c0_ptr = d_c0.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                    let h_a_ptr = d_h_ping.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let h_b_ptr = d_h_pong.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    let bar_ptr = d_coop_bar.as_ref().map_or(0, CudaDeviceBuf::ptr);
                    // Tier 2 (pure sm_50 PTX): Cooperative Persistent shared-memory-pinned W_hh
                    let coop_ran = if bar_ptr != 0 {
                        match kind {
                            SeqCellKind::Gru => sess.try_gru_coop_fwd_dev(
                                gpu_id,
                                d_gi_all.ptr(),
                                d_w_hh[u],
                                d_b[u],
                                h0_ptr,
                                h_a_ptr,
                                h_b_ptr,
                                bar_ptr,
                                0,
                                d_hn.ptr_offset_f32(u * bh),
                                d_layer_out.ptr(),
                                0,
                                0,
                                0,
                                0,
                                batch,
                                seq_len,
                                h,
                                out_dim,
                                dir * h,
                                dir,
                                false,
                            )?,
                            SeqCellKind::Lstm => {
                                let cn_ptr = d_cn.as_ref().map_or(0, |b| b.ptr_offset_f32(u * bh));
                                sess.try_lstm_coop_fwd_dev(
                                    gpu_id,
                                    d_gi_all.ptr(),
                                    d_w_hh[u],
                                    d_b[u],
                                    h0_ptr,
                                    c0_ptr,
                                    h_a_ptr,
                                    h_b_ptr,
                                    bar_ptr,
                                    0,
                                    0,
                                    d_hn.ptr_offset_f32(u * bh),
                                    cn_ptr,
                                    d_layer_out.ptr(),
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    batch,
                                    seq_len,
                                    h,
                                    out_dim,
                                    dir * h,
                                    dir,
                                    false,
                                )?
                            }
                            SeqCellKind::Rnn { .. } => false,
                        }
                    } else {
                        false
                    };
                    if !coop_ran {
                        // Tier 3: cuBLAS sgemm_dev + fused step_fwd_dev fallback
                        let gh_ptr = d_gh.as_ref().map_or(0, CudaDeviceBuf::ptr);
                        let mut h_in = h_a_ptr;
                        let mut h_out = h_b_ptr;
                        if let Some(ref h0_buf) = d_h0 {
                            sess.copy_f32(h0_buf.ptr_offset_f32(u * bh), h_in, bh)?;
                        } else {
                            sess.fill_f32(h_in, 0.0, bh)?;
                        }
                        let mut c_in = d_c_ping.as_ref().map_or(0, CudaDeviceBuf::ptr);
                        let mut c_out = d_c_pong.as_ref().map_or(0, CudaDeviceBuf::ptr);
                        if kind == SeqCellKind::Lstm {
                            if let Some(ref c0_buf) = d_c0 {
                                sess.copy_f32(c0_buf.ptr_offset_f32(u * bh), c_in, bh)?;
                            } else {
                                sess.fill_f32(c_in, 0.0, bh)?;
                            }
                        }
                        for step in 0..seq_len {
                            let t = if dir == 0 { step } else { seq_len - 1 - step };
                            sess.sgemm_dev(
                                batch, gates, h, h_in, d_w_hh[u], gh_ptr, false, true, 1.0, 0.0,
                                dtype,
                            )?;
                            match kind {
                                SeqCellKind::Rnn { is_relu } => sess.rnn_step_fwd_dev(
                                    d_gi_all.ptr(),
                                    gh_ptr,
                                    d_b[u],
                                    h_out,
                                    d_layer_out.ptr(),
                                    batch,
                                    seq_len,
                                    h,
                                    out_dim,
                                    t,
                                    dir * h,
                                    is_relu,
                                    has_bias_any[u],
                                )?,
                                SeqCellKind::Gru => sess.gru_step_fwd_dev(
                                    d_gi_all.ptr(),
                                    gh_ptr,
                                    d_b[u],
                                    h_in,
                                    h_out,
                                    d_layer_out.ptr(),
                                    0,
                                    0,
                                    0,
                                    0,
                                    batch,
                                    seq_len,
                                    h,
                                    out_dim,
                                    t,
                                    dir * h,
                                    false,
                                )?,
                                SeqCellKind::Lstm => sess.lstm_step_fwd_dev(
                                    d_gi_all.ptr(),
                                    gh_ptr,
                                    d_b[u],
                                    c_in,
                                    h_out,
                                    c_out,
                                    d_layer_out.ptr(),
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                    batch,
                                    seq_len,
                                    h,
                                    out_dim,
                                    t,
                                    dir * h,
                                    false,
                                )?,
                            }
                            std::mem::swap(&mut h_in, &mut h_out);
                            if kind == SeqCellKind::Lstm {
                                std::mem::swap(&mut c_in, &mut c_out);
                            }
                        }
                        sess.copy_f32(h_in, d_hn.ptr_offset_f32(u * bh), bh)?;
                        if let Some(ref cn_buf) = d_cn {
                            sess.copy_f32(c_in, cn_buf.ptr_offset_f32(u * bh), bh)?;
                        }
                    }
                }
            }
            cur_buf = Some(d_layer_out);
        }
        sess.sync()?;
        let d_out = cur_buf.ok_or_else(|| {
            OchreError::InvalidParameter("num_layers must be >= 1 ( >_< )".to_string())
        })?;
        Ok((d_out, d_hn, d_cn))
    })
}

/// VRAM-resident inference-only Elman RNN forward pass returning `(d_out, d_hn)`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_rnn_forward_vram(
    gpu_id: usize,
    x: &[f32],
    x_vram: Option<&CudaDeviceBuf>,
    h0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    is_relu: bool,
    dtype: DType,
) -> Option<OchreResult<(CudaDeviceBuf, CudaDeviceBuf)>> {
    cuda_seq_forward_vram_inner(
        gpu_id,
        SeqCellKind::Rnn { is_relu },
        x,
        x_vram,
        h0,
        None,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        dtype,
    )
    .map(|r| r.map(|(o, h, _)| (o, h)))
}

/// VRAM-resident inference-only GRU forward pass returning `(d_out, d_hn)`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_gru_forward_vram(
    gpu_id: usize,
    x: &[f32],
    x_vram: Option<&CudaDeviceBuf>,
    h0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
) -> Option<OchreResult<(CudaDeviceBuf, CudaDeviceBuf)>> {
    cuda_seq_forward_vram_inner(
        gpu_id,
        SeqCellKind::Gru,
        x,
        x_vram,
        h0,
        None,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        dtype,
    )
    .map(|r| r.map(|(o, h, _)| (o, h)))
}

/// VRAM-resident inference-only LSTM forward pass returning `(d_out, d_hn, d_cn)`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_lstm_forward_vram(
    gpu_id: usize,
    x: &[f32],
    x_vram: Option<&CudaDeviceBuf>,
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
) -> Option<OchreResult<(CudaDeviceBuf, CudaDeviceBuf, CudaDeviceBuf)>> {
    cuda_seq_forward_vram_inner(
        gpu_id,
        SeqCellKind::Lstm,
        x,
        x_vram,
        h0,
        c0,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        dtype,
    )
    .map(|r| {
        r.and_then(|(o, h, c_opt)| {
            let c = c_opt.ok_or_else(|| {
                OchreError::DeviceError("Missing LSTM cn VRAM buffer ( >_< )".to_string())
            })?;
            Ok((o, h, c))
        })
    })
}

/// 100% VRAM-resident multi-step AdamW + MSE training loop for Elman `RNN`.
/// Uploads inputs and weights once, runs all `steps` in VRAM (downloading only 1 scalar MSE loss
/// per step), and downloads updated weights back to host slices once at the end.
/// Returns `None` if CUDA is unavailable (graceful CPU fallback).
#[allow(clippy::too_many_arguments)]
pub fn cuda_rnn_train_steps(
    gpu_id: usize,
    x: &[f32],
    target: &[f32],
    h0: Option<&[f32]>,
    weight_ih: &mut [&mut [f32]],
    weight_hh: &mut [&mut [f32]],
    bias_ih: &mut [Option<&mut [f32]>],
    bias_hh: &mut [Option<&mut [f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    is_relu: bool,
    dtype: DType,
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
) -> Option<OchreResult<Vec<f32>>> {
    cuda_seq_train_steps_inner(
        gpu_id,
        SeqCellKind::Rnn { is_relu },
        x,
        target,
        h0,
        None,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        dtype,
        steps,
        lr,
        weight_decay,
        grad_clip,
    )
}

/// 100% VRAM-resident multi-step AdamW + MSE training loop for `GRU`.
/// Uploads inputs and weights once, runs all `steps` in VRAM (downloading only 1 scalar MSE loss
/// per step), and downloads updated weights back to host slices once at the end.
/// Returns `None` if CUDA is unavailable (graceful CPU fallback).
#[allow(clippy::too_many_arguments)]
pub fn cuda_gru_train_steps(
    gpu_id: usize,
    x: &[f32],
    target: &[f32],
    h0: Option<&[f32]>,
    weight_ih: &mut [&mut [f32]],
    weight_hh: &mut [&mut [f32]],
    bias_ih: &mut [Option<&mut [f32]>],
    bias_hh: &mut [Option<&mut [f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
) -> Option<OchreResult<Vec<f32>>> {
    cuda_seq_train_steps_inner(
        gpu_id,
        SeqCellKind::Gru,
        x,
        target,
        h0,
        None,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        dtype,
        steps,
        lr,
        weight_decay,
        grad_clip,
    )
}

/// 100% VRAM-resident multi-step AdamW + MSE training loop for `LSTM`.
/// Uploads inputs and weights once, runs all `steps` in VRAM (downloading only 1 scalar MSE loss
/// per step), and downloads updated weights back to host slices once at the end.
/// Returns `None` if CUDA is unavailable (graceful CPU fallback).
#[allow(clippy::too_many_arguments)]
pub fn cuda_lstm_train_steps(
    gpu_id: usize,
    x: &[f32],
    target: &[f32],
    h0: Option<&[f32]>,
    c0: Option<&[f32]>,
    weight_ih: &mut [&mut [f32]],
    weight_hh: &mut [&mut [f32]],
    bias_ih: &mut [Option<&mut [f32]>],
    bias_hh: &mut [Option<&mut [f32]>],
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
    dtype: DType,
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
) -> Option<OchreResult<Vec<f32>>> {
    cuda_seq_train_steps_inner(
        gpu_id,
        SeqCellKind::Lstm,
        x,
        target,
        h0,
        c0,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        dtype,
        steps,
        lr,
        weight_decay,
        grad_clip,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_nn_ptx_syntax_and_graceful_fallback() {
        assert!(OCHRE_NN_PTX.contains(".target sm_50"));
        assert!(OCHRE_NN_PTX.contains("ochre_gelu_f32"));
        assert!(OCHRE_NN_PTX.contains("ochre_adamw_step_f32"));
        assert!(OCHRE_NN_PTX.contains("ochre_im2col_f32"));
        assert!(!OCHRE_NN_PTX.contains("tanh.approx"));

        // Below threshold always returns None cleanly for CPU fallback
        let small = vec![1.0f32; 16];
        assert!(cuda_gelu_f32(0, &small).is_none());
        assert!(cuda_batched_matmul_f32(0, 1, 4, 4, 4, &small, &small, false, false).is_none());
    }

    #[test]
    fn test_vram_resident_ptx_entries_and_sm50_compliance() {
        let required_entries = [
            "ochre_fill_f32",
            "ochre_copy_f32",
            "ochre_add_inplace_f32",
            "ochre_mul_f32",
            "ochre_f32_to_bf16",
            "ochre_gather_rows_f32",
            "ochre_gather_u64",
            "ochre_add_bias_row_f32",
            "ochre_sum_rows_f32",
            "ochre_act_fwd_f32",
            "ochre_act_bwd_f32",
            "ochre_mse_grad_f32",
            "ochre_reduce_sum_add_f32",
            "ochre_reduce_sum_sq_add_f32",
            "ochre_clip_scale_f32",
            "ochre_sgd_step_f32",
            "ochre_adam_step_f32",
            "ochre_nhwc_to_nchw_bias_f32",
            "ochre_nchw_to_nhwc_f32",
            "ochre_im2col_3d_f32",
            "ochre_col2im_3d_f32",
            "ochre_nhwc_to_nchw_bias_3d_f32",
            "ochre_nchw_to_nhwc_3d_f32",
            "ochre_sum_nchw_channel_f32",
            "ochre_bn2d_fwd_train_f32",
            "ochre_bn2d_fwd_eval_f32",
            "ochre_bn2d_bwd_f32",
            "ochre_max_pool2d_bwd_f32",
            "ochre_global_avg_pool2d_fwd_f32",
            "ochre_global_avg_pool2d_bwd_f32",
            "ochre_row_layernorm_bwd_dx_f32",
            "ochre_row_layernorm_bwd_dgb_f32",
            "ochre_row_rmsnorm_bwd_dx_f32",
            "ochre_row_rmsnorm_bwd_dg_f32",
            "ochre_dropout_fwd_f32",
            "ochre_rnn_step_fwd_f32",
            "ochre_rnn_step_bwd_f32",
            "ochre_gru_step_fwd_f32",
            "ochre_gru_step_bwd_f32",
            "ochre_lstm_step_fwd_f32",
            "ochre_lstm_step_bwd_f32",
            "ochre_transpose_2d_f32",
            "ochre_rnn_seq_fwd_f32",
            "ochre_rnn_seq_bwd_f32",
            "ochre_gru_seq_fwd_f32",
            "ochre_gru_seq_bwd_f32",
            "ochre_lstm_seq_fwd_f32",
            "ochre_lstm_seq_bwd_f32",
            "ochre_gru_coop_fwd_f32",
            "ochre_lstm_coop_fwd_f32",
            "ochre_rope_fwd_bwd_f32",
            "ochre_swiglu_fwd_f32",
            "ochre_swiglu_bwd_f32",
            "ochre_flash_sdpa_fwd_f32",
            "ochre_flash_sdpa_bwd_dq_f32",
            "ochre_flash_sdpa_bwd_dkv_f32",
            "ochre_sdpa_causal_softmax_f32",
            "ochre_sdpa_bwd_ds_f32",
            "ochre_embedding_scatter_add_f32",
            "ochre_bshd_to_bhsd_f32",
            "ochre_bhsd_to_bshd_f32",
            "ochre_quant_matvec_bf16",
            "ochre_quant_matvec_f16",
            "ochre_quant_matvec_q8_0",
            "ochre_quant_matvec_q4_0",
            "ochre_f32_to_f16",
            "ochre_quant_matvec_nf4",
            "ochre_quant_matvec_q4_k",
            "ochre_quant_dequant_nf4_to_f32",
            "ochre_quant_dequant_q4_0_to_f32",
            "ochre_quant_dequant_q8_0_to_f32",
            "ochre_quant_dequant_bf16_to_f32",
            "ochre_quant_dequant_f16_to_f32",
            "ochre_quant_dequant_q4_k_to_f32",
            "ochre_adamw8bit_step_f32",
            "ochre_embedding_bag_fwd_f32",
            "ochre_embedding_bag_bwd_f32",
            "ochre_routed_linear_fwd_f32",
            "ochre_routed_linear_bwd_dx_f32",
            "ochre_routed_linear_bwd_dw_f32",
            "ochre_routed_linear_bwd_db_f32",
            "ochre_bce_with_logits_grad_f32",
        ];
        for entry in required_entries {
            assert!(
                OCHRE_NN_PTX.contains(&format!(".visible .entry {entry}")),
                "missing PTX entry: {entry}"
            );
        }
        // Strict sm_50 compliance: no Turing/Ampere+ PTX ops
        assert!(!OCHRE_NN_PTX.contains("tanh.approx"));
        assert!(!OCHRE_NN_PTX.contains("mma.sync"));
        assert!(!OCHRE_NN_PTX.contains("ldmatrix"));

        // Balanced braces across all kernels
        let opens = OCHRE_NN_PTX.matches('{').count();
        let closes = OCHRE_NN_PTX.matches('}').count();
        let entries = OCHRE_NN_PTX.matches(".visible .entry").count();
        assert_eq!(opens, closes);
        assert_eq!(opens, entries);

        // Session either initializes cleanly on CUDA hosts or returns None on CPU-only hosts
        if let Some(res) = with_vram_session(0, |sess| {
            let buf = sess.upload_f32(&[1.0, 2.0, 3.0, 4.0])?;
            let mut out = vec![0.0f32; 4];
            sess.dtoh_f32(&mut out, &buf)?;
            Ok(out)
        }) {
            assert_eq!(res.unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        }
    }

    #[test]
    fn test_vram_pool_bucket_rounding() {
        assert_eq!(pool_bucket_size(0), 256);
        assert_eq!(pool_bucket_size(4), 256);
        assert_eq!(pool_bucket_size(255), 256);
        assert_eq!(pool_bucket_size(256), 256);
        assert_eq!(pool_bucket_size(257), 512);
        assert_eq!(pool_bucket_size(1024), 1024);
        assert_eq!(pool_bucket_size(1025), 2048);
        let mib16 = 16 * 1024 * 1024;
        assert_eq!(pool_bucket_size(mib16 - 1), mib16);
        assert_eq!(pool_bucket_size(mib16), mib16);
        assert_eq!(pool_bucket_size(mib16 + 1), 17 * 1024 * 1024);
        assert_eq!(pool_bucket_size(20 * 1024 * 1024 + 123), 21 * 1024 * 1024);
    }

    #[test]
    fn test_dynamic_vram_weight_cache_limit() {
        let gib = 1024 * 1024 * 1024;
        assert_eq!(compute_vram_weight_cache_limit(None, None), 2 * gib);
        assert_eq!(
            compute_vram_weight_cache_limit(Some((38 * gib, 40 * gib)), None),
            (38 * gib / 4) * 3
        );
        assert_eq!(
            compute_vram_weight_cache_limit(Some((90 * gib, 96 * gib)), None),
            64 * gib
        );
        assert_eq!(
            compute_vram_weight_cache_limit(Some((128 * 1024 * 1024, gib)), None),
            512 * 1024 * 1024
        );
        assert_eq!(
            compute_vram_weight_cache_limit(Some((40 * gib, 40 * gib)), Some(8192)),
            8 * gib
        );
    }

    #[test]
    fn test_cuda_seq_train_steps_validation_and_fallback() {
        let mut w_ih = vec![0.1f32; 8];
        let mut w_hh = vec![0.1f32; 4];
        let mut b_ih = vec![0.0f32; 2];
        let mut b_hh = vec![0.0f32; 2];
        let x = vec![0.5f32; 12];
        let target = vec![0.25f32; 6];

        // Invalid steps = 0 returns Some(Err(...)) even on CPU-only hosts
        let err_res = cuda_rnn_train_steps(
            0,
            &x,
            &target,
            None,
            &mut [w_ih.as_mut_slice()],
            &mut [w_hh.as_mut_slice()],
            &mut [Some(b_ih.as_mut_slice())],
            &mut [Some(b_hh.as_mut_slice())],
            1,
            3,
            4,
            2,
            1,
            false,
            false,
            DType::F32,
            0,
            0.01,
            0.0,
            None,
        );
        assert!(matches!(err_res, Some(Err(_))));

        // Valid args: either None on CPU-only hosts or Ok(losses) on CUDA hosts
        if let Some(res) = cuda_rnn_train_steps(
            0,
            &x,
            &target,
            None,
            &mut [w_ih.as_mut_slice()],
            &mut [w_hh.as_mut_slice()],
            &mut [Some(b_ih.as_mut_slice())],
            &mut [Some(b_hh.as_mut_slice())],
            1,
            3,
            4,
            2,
            1,
            false,
            false,
            DType::F32,
            3,
            0.01,
            0.0,
            Some(1.0),
        ) {
            let losses = res.unwrap();
            assert_eq!(losses.len(), 3);
            assert!(losses.iter().all(|v| v.is_finite()));
        }
    }
}
