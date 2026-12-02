// OchreML Optional Dynamic cuDNN Backend (*≧ω≦*)
// Runtime-loaded NVIDIA cuDNN (`libcudnn_ops.so.9` / `libcudnn_adv.so.9` / `libcudnn.so.8`)
// for high-throughput GPU RNN / GRU / LSTM forward & training with 0-byte wheel overhead
// and automatic graceful fallback to OchreML Cooperative PTX / cuBLAS when cuDNN is absent.

use crate::backends::cuda::CuDevicePtr;
use crate::backends::cuda_nn::{CudaDeviceBuf, CudaVramSession, SeqCellKind, hash_f32_slice};
use crate::error::{OchreError, OchreResult};
use crate::nn::dtype::DType;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type CudnnHandle = *mut c_void;
type CudnnRnnDesc = *mut c_void;
type CudnnRnnDataDesc = *mut c_void;
type CudnnTensorDesc = *mut c_void;
type CudnnDropoutDesc = *mut c_void;

const CUDNN_STATUS_SUCCESS: i32 = 0;
const CUDNN_DATA_FLOAT: i32 = 0;
const CUDNN_DEFAULT_MATH: i32 = 0;
const CUDNN_TENSOR_OP_MATH: i32 = 1;
const CUDNN_RNN_ALGO_STANDARD: i32 = 0;
const CUDNN_RNN_ALGO_PERSIST_STATIC: i32 = 1;
const CUDNN_RNN_RELU: i32 = 0;
const CUDNN_RNN_TANH: i32 = 1;
const CUDNN_LSTM: i32 = 2;
const CUDNN_GRU: i32 = 3;
const CUDNN_RNN_NO_BIAS: i32 = 0;
const CUDNN_RNN_SINGLE_INP_BIAS: i32 = 1;
const CUDNN_RNN_DOUBLE_BIAS: i32 = 2;
const CUDNN_RNN_SINGLE_REC_BIAS: i32 = 3;
const CUDNN_UNIDIRECTIONAL: i32 = 0;
const CUDNN_BIDIRECTIONAL: i32 = 1;
const CUDNN_LINEAR_INPUT: i32 = 0;
const CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED: i32 = 0;
const CUDNN_FWD_MODE_INFERENCE: i32 = 0;
const CUDNN_FWD_MODE_TRAINING: i32 = 1;
const CUDNN_WGRAD_MODE_ADD: i32 = 0;
const CUDNN_RNN_PADDED_IO_DISABLED: u32 = 0;

const CUDNN_WEIGHT_CACHE_MAX_ENTRIES: usize = 64;
const CUDNN_PLAN_CACHE_MAX_ENTRIES: usize = 64;

fn cudnn_debug_enabled() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("OCHREML_DEBUG").is_ok_and(|v| v == "1"))
}

macro_rules! cudnn_dbg {
    ($($arg:tt)*) => {
        if cudnn_debug_enabled() {
            eprintln!("[ochreml::cudnn] {}", format_args!($($arg)*));
        }
    };
}

type FnCudnnCreate = unsafe extern "C" fn(*mut CudnnHandle) -> i32;
type FnCudnnDestroy = unsafe extern "C" fn(CudnnHandle) -> i32;
type FnCudnnDropoutGetStatesSize = unsafe extern "C" fn(CudnnHandle, *mut usize) -> i32;
type FnCudnnCreateDropoutDesc = unsafe extern "C" fn(*mut CudnnDropoutDesc) -> i32;
type FnCudnnDestroyDropoutDesc = unsafe extern "C" fn(CudnnDropoutDesc) -> i32;
type FnCudnnSetDropoutDesc =
    unsafe extern "C" fn(CudnnDropoutDesc, CudnnHandle, f32, *mut c_void, usize, u64) -> i32;
type FnCudnnCreateTensorDesc = unsafe extern "C" fn(*mut CudnnTensorDesc) -> i32;
type FnCudnnDestroyTensorDesc = unsafe extern "C" fn(CudnnTensorDesc) -> i32;
type FnCudnnSetTensorNdDesc =
    unsafe extern "C" fn(CudnnTensorDesc, i32, i32, *const i32, *const i32) -> i32;
type FnCudnnCreateRnnDesc = unsafe extern "C" fn(*mut CudnnRnnDesc) -> i32;
type FnCudnnDestroyRnnDesc = unsafe extern "C" fn(CudnnRnnDesc) -> i32;
type FnCudnnSetRnnDescV8 = unsafe extern "C" fn(
    CudnnRnnDesc,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    CudnnDropoutDesc,
    u32,
) -> i32;
type FnCudnnCreateRnnDataDesc = unsafe extern "C" fn(*mut CudnnRnnDataDesc) -> i32;
type FnCudnnDestroyRnnDataDesc = unsafe extern "C" fn(CudnnRnnDataDesc) -> i32;
type FnCudnnSetRnnDataDesc =
    unsafe extern "C" fn(CudnnRnnDataDesc, i32, i32, i32, i32, i32, *const i32, *mut c_void) -> i32;
type FnCudnnGetRnnWeightSpaceSize =
    unsafe extern "C" fn(CudnnHandle, CudnnRnnDesc, *mut usize) -> i32;
type FnCudnnGetRnnTempSpaceSizes = unsafe extern "C" fn(
    CudnnHandle,
    CudnnRnnDesc,
    i32,
    CudnnRnnDataDesc,
    *mut usize,
    *mut usize,
) -> i32;
type FnCudnnGetRnnWeightParams = unsafe extern "C" fn(
    CudnnHandle,
    CudnnRnnDesc,
    i32,
    usize,
    *const c_void,
    i32,
    CudnnTensorDesc,
    *mut *mut c_void,
    CudnnTensorDesc,
    *mut *mut c_void,
) -> i32;
type FnCudnnRnnForward = unsafe extern "C" fn(
    CudnnHandle,
    CudnnRnnDesc,
    i32,
    *const i32,
    CudnnRnnDataDesc,
    *const c_void,
    CudnnRnnDataDesc,
    *mut c_void,
    CudnnTensorDesc,
    *const c_void,
    *mut c_void,
    CudnnTensorDesc,
    *const c_void,
    *mut c_void,
    usize,
    *const c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;
type FnCudnnRnnBackwardDataV8 = unsafe extern "C" fn(
    CudnnHandle,
    CudnnRnnDesc,
    *const i32,
    CudnnRnnDataDesc,
    *const c_void,
    *const c_void,
    CudnnRnnDataDesc,
    *mut c_void,
    CudnnTensorDesc,
    *const c_void,
    *const c_void,
    *mut c_void,
    CudnnTensorDesc,
    *const c_void,
    *const c_void,
    *mut c_void,
    usize,
    *const c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;
type FnCudnnRnnBackwardWeightsV8 = unsafe extern "C" fn(
    CudnnHandle,
    CudnnRnnDesc,
    i32,
    *const i32,
    CudnnRnnDataDesc,
    *const c_void,
    CudnnTensorDesc,
    *const c_void,
    CudnnRnnDataDesc,
    *const c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;

struct CudnnHandleGuard {
    handle: CudnnHandle,
    destroy: FnCudnnDestroy,
    dropout_states: Option<CudaDeviceBuf>,
}

// SAFETY: Access is serialized per GPU device through `CudnnRuntime::handles` Mutex.
unsafe impl Send for CudnnHandleGuard {}

impl Drop for CudnnHandleGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Destroys valid cuDNN handle owned by this guard.
            unsafe {
                let _ = (self.destroy)(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RnnPlanKey {
    gpu_id: usize,
    algo: i32,
    cell_tag: u8,
    bias_mode: i32,
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
}

struct CachedRnnPlan {
    descs: RnnDescriptors,
    algo: i32,
    weight_space_size: usize,
    infer_work_size: usize,
    train_work_size: usize,
    train_reserve_size: usize,
    d_seq_lens: CudaDeviceBuf,
}

// SAFETY: cuDNN descriptors inside `CachedRnnPlan` are immutable after initialization,
// `d_seq_lens` is read-only device memory, and `CudaVramSession` serializes per-device access.
unsafe impl Send for CachedRnnPlan {}
// SAFETY: Immutable after initialization; accessed under serialized per-device CUDA session.
unsafe impl Sync for CachedRnnPlan {}

struct CudnnRuntime {
    _libs: Vec<Library>,
    create: FnCudnnCreate,
    destroy: FnCudnnDestroy,
    dropout_get_states_size: Option<FnCudnnDropoutGetStatesSize>,
    create_dropout_desc: FnCudnnCreateDropoutDesc,
    destroy_dropout_desc: FnCudnnDestroyDropoutDesc,
    set_dropout_desc: FnCudnnSetDropoutDesc,
    create_tensor_desc: FnCudnnCreateTensorDesc,
    destroy_tensor_desc: FnCudnnDestroyTensorDesc,
    set_tensor_nd_desc: FnCudnnSetTensorNdDesc,
    create_rnn_desc: FnCudnnCreateRnnDesc,
    destroy_rnn_desc: FnCudnnDestroyRnnDesc,
    set_rnn_desc_v8: FnCudnnSetRnnDescV8,
    create_rnn_data_desc: FnCudnnCreateRnnDataDesc,
    destroy_rnn_data_desc: FnCudnnDestroyRnnDataDesc,
    set_rnn_data_desc: FnCudnnSetRnnDataDesc,
    get_rnn_weight_space_size: FnCudnnGetRnnWeightSpaceSize,
    get_rnn_temp_space_sizes: FnCudnnGetRnnTempSpaceSizes,
    get_rnn_weight_params: FnCudnnGetRnnWeightParams,
    rnn_forward: FnCudnnRnnForward,
    rnn_backward_data_v8: FnCudnnRnnBackwardDataV8,
    rnn_backward_weights_v8: FnCudnnRnnBackwardWeightsV8,
    handles: Mutex<HashMap<usize, CudnnHandleGuard>>,
    weight_cache: Mutex<HashMap<(i32, usize, u64, u64), CudaDeviceBuf>>,
    plan_cache: Mutex<HashMap<RnnPlanKey, Arc<CachedRnnPlan>>>,
    persist_static_unsupported: AtomicBool,
    null_seq_lens_unsupported: AtomicBool,
}

// SAFETY: Dynamic libraries and resolved function pointers are immutable after init;
// mutable state (`handles` and `weight_cache`) is Mutex-guarded.
unsafe impl Send for CudnnRuntime {}
// SAFETY: Guarded by Mutex.
unsafe impl Sync for CudnnRuntime {}

static CUDNN_RUNTIME: OnceLock<Option<CudnnRuntime>> = OnceLock::new();

fn push_unique_dir(dirs: &mut Vec<PathBuf>, p: PathBuf) {
    if p.is_dir() && !dirs.iter().any(|existing| existing == &p) {
        dirs.push(p);
    }
}

fn candidate_cudnn_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(path) = std::env::var("CUDNN_LIBRARY_PATH") {
        let p = PathBuf::from(path);
        if p.is_dir() {
            push_unique_dir(&mut dirs, p);
        } else if let Some(parent) = p.parent() {
            push_unique_dir(&mut dirs, parent.to_path_buf());
        }
    }
    // Discover directories of any `libcudnn*.so*` already mapped in this process (e.g., loaded by PyTorch).
    #[cfg(target_os = "linux")]
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            if let Some(path_idx) = line.find('/') {
                let mapped = line[path_idx..].trim();
                if mapped.contains("libcudnn")
                    && let Some(parent) = Path::new(mapped).parent()
                {
                    push_unique_dir(&mut dirs, parent.to_path_buf());
                }
            }
        }
    }
    for env_var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(base) = std::env::var(env_var) {
            for py in ["python3.13", "python3.12", "python3.11", "python3.10"] {
                push_unique_dir(
                    &mut dirs,
                    Path::new(&base)
                        .join("lib")
                        .join(py)
                        .join("site-packages/nvidia/cudnn/lib"),
                );
            }
        }
    }
    for base in [
        "/usr/local/lib/python3.13/dist-packages/nvidia/cudnn/lib",
        "/usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib",
        "/usr/local/lib/python3.11/dist-packages/nvidia/cudnn/lib",
        "/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib",
        "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib",
        "/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib",
        "/opt/conda/lib/python3.12/site-packages/nvidia/cudnn/lib",
        "/opt/conda/lib/python3.11/site-packages/nvidia/cudnn/lib",
        "/opt/conda/lib/python3.10/site-packages/nvidia/cudnn/lib",
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ] {
        push_unique_dir(&mut dirs, PathBuf::from(base));
    }
    dirs
}

fn open_shared_lib<P: AsRef<std::ffi::OsStr>>(path: P) -> Result<Library, libloading::Error> {
    #[cfg(unix)]
    {
        // RTLD_GLOBAL ensures `libcudnn_ops.so.9` symbols are visible to `libcudnn_adv.so.9`
        // even when loaded from an explicit pip `nvidia/cudnn/lib` directory outside LD_LIBRARY_PATH.
        let flags = libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL;
        // SAFETY: Dynamic library loading via standard POSIX `dlopen`.
        unsafe { libloading::os::unix::Library::open(Some(path), flags).map(Library::from) }
    }
    #[cfg(not(unix))]
    {
        // SAFETY: Dynamic library loading via standard OS loader.
        unsafe { Library::new(path) }
    }
}

fn try_open_lib(names: &[&str], search_dirs: &[PathBuf]) -> Option<Library> {
    for &name in names {
        if let Ok(lib) = open_shared_lib(name) {
            cudnn_dbg!("loaded {name} via default loader");
            return Some(lib);
        }
    }
    for dir in search_dirs {
        for &name in names {
            let full = dir.join(name);
            if full.is_file()
                && let Ok(lib) = open_shared_lib(&full)
            {
                cudnn_dbg!("loaded {}", full.display());
                return Some(lib);
            }
        }
    }
    None
}

unsafe fn resolve_sym<T: Copy>(libs: &[Library], sym: &[u8]) -> Option<T> {
    for lib in libs {
        // SAFETY: Caller supplies exact C symbol name and matching function pointer type `T`.
        if let Ok(s) = unsafe { lib.get::<T>(sym) } {
            return Some(*s);
        }
    }
    None
}

fn init_cudnn_runtime() -> Option<CudnnRuntime> {
    let dirs = candidate_cudnn_dirs();
    let mut libs = Vec::new();
    // cuDNN 9 splits ops and adv libraries; load both when present, plus unified shim/v8 fallback.
    if let Some(ops) = try_open_lib(&["libcudnn_ops.so.9", "libcudnn_ops_infer.so.8"], &dirs) {
        libs.push(ops);
    }
    if let Some(adv) = try_open_lib(&["libcudnn_adv.so.9", "libcudnn_adv_train.so.8"], &dirs) {
        libs.push(adv);
    }
    if let Some(main_lib) = try_open_lib(&["libcudnn.so.9", "libcudnn.so.8", "libcudnn.so"], &dirs)
    {
        libs.push(main_lib);
    }
    if libs.is_empty() {
        return None;
    }

    // SAFETY: Symbol names and C signatures match NVIDIA cuDNN v8/v9 `cudnn_ops.h` & `cudnn_adv.h`.
    unsafe {
        let create = resolve_sym(&libs, b"cudnnCreate\0")?;
        let destroy = resolve_sym(&libs, b"cudnnDestroy\0")?;
        let dropout_get_states_size = resolve_sym(&libs, b"cudnnDropoutGetStatesSize\0");
        let create_dropout_desc = resolve_sym(&libs, b"cudnnCreateDropoutDescriptor\0")?;
        let destroy_dropout_desc = resolve_sym(&libs, b"cudnnDestroyDropoutDescriptor\0")?;
        let set_dropout_desc = resolve_sym(&libs, b"cudnnSetDropoutDescriptor\0")?;
        let create_tensor_desc = resolve_sym(&libs, b"cudnnCreateTensorDescriptor\0")?;
        let destroy_tensor_desc = resolve_sym(&libs, b"cudnnDestroyTensorDescriptor\0")?;
        let set_tensor_nd_desc = resolve_sym(&libs, b"cudnnSetTensorNdDescriptor\0")?;
        let create_rnn_desc = resolve_sym(&libs, b"cudnnCreateRNNDescriptor\0")?;
        let destroy_rnn_desc = resolve_sym(&libs, b"cudnnDestroyRNNDescriptor\0")?;
        let set_rnn_desc_v8 = resolve_sym(&libs, b"cudnnSetRNNDescriptor_v8\0")?;
        let create_rnn_data_desc = resolve_sym(&libs, b"cudnnCreateRNNDataDescriptor\0")?;
        let destroy_rnn_data_desc = resolve_sym(&libs, b"cudnnDestroyRNNDataDescriptor\0")?;
        let set_rnn_data_desc = resolve_sym(&libs, b"cudnnSetRNNDataDescriptor\0")?;
        let get_rnn_weight_space_size = resolve_sym(&libs, b"cudnnGetRNNWeightSpaceSize\0")?;
        let get_rnn_temp_space_sizes = resolve_sym(&libs, b"cudnnGetRNNTempSpaceSizes\0")?;
        let get_rnn_weight_params = resolve_sym(&libs, b"cudnnGetRNNWeightParams\0")?;
        let rnn_forward = resolve_sym(&libs, b"cudnnRNNForward\0")?;
        let rnn_backward_data_v8 = resolve_sym(&libs, b"cudnnRNNBackwardData_v8\0")?;
        let rnn_backward_weights_v8 = resolve_sym(&libs, b"cudnnRNNBackwardWeights_v8\0")?;

        cudnn_dbg!(
            "initialized cuDNN runtime with {} library handle(s)",
            libs.len()
        );
        Some(CudnnRuntime {
            _libs: libs,
            create,
            destroy,
            dropout_get_states_size,
            create_dropout_desc,
            destroy_dropout_desc,
            set_dropout_desc,
            create_tensor_desc,
            destroy_tensor_desc,
            set_tensor_nd_desc,
            create_rnn_desc,
            destroy_rnn_desc,
            set_rnn_desc_v8,
            create_rnn_data_desc,
            destroy_rnn_data_desc,
            set_rnn_data_desc,
            get_rnn_weight_space_size,
            get_rnn_temp_space_sizes,
            get_rnn_weight_params,
            rnn_forward,
            rnn_backward_data_v8,
            rnn_backward_weights_v8,
            handles: Mutex::new(HashMap::new()),
            weight_cache: Mutex::new(HashMap::new()),
            plan_cache: Mutex::new(HashMap::new()),
            persist_static_unsupported: AtomicBool::new(false),
            null_seq_lens_unsupported: AtomicBool::new(false),
        })
    }
}

/// Returns `true` if a compatible cuDNN v8/v9 runtime library is available on this host.
pub fn is_cudnn_available() -> bool {
    CUDNN_RUNTIME.get_or_init(init_cudnn_runtime).is_some()
}

fn get_cudnn_runtime() -> Option<&'static CudnnRuntime> {
    CUDNN_RUNTIME.get_or_init(init_cudnn_runtime).as_ref()
}

struct RnnDescriptors {
    rt: &'static CudnnRuntime,
    dropout: CudnnDropoutDesc,
    rnn: CudnnRnnDesc,
    x_data: CudnnRnnDataDesc,
    y_data: CudnnRnnDataDesc,
    h_desc: CudnnTensorDesc,
    tmp_m_desc: CudnnTensorDesc,
    tmp_b_desc: CudnnTensorDesc,
}

impl Drop for RnnDescriptors {
    fn drop(&mut self) {
        // SAFETY: Destroys all non-null cuDNN descriptors allocated during `RnnDescriptors::new`.
        unsafe {
            if !self.tmp_b_desc.is_null() {
                let _ = (self.rt.destroy_tensor_desc)(self.tmp_b_desc);
            }
            if !self.tmp_m_desc.is_null() {
                let _ = (self.rt.destroy_tensor_desc)(self.tmp_m_desc);
            }
            if !self.h_desc.is_null() {
                let _ = (self.rt.destroy_tensor_desc)(self.h_desc);
            }
            if !self.y_data.is_null() {
                let _ = (self.rt.destroy_rnn_data_desc)(self.y_data);
            }
            if !self.x_data.is_null() {
                let _ = (self.rt.destroy_rnn_data_desc)(self.x_data);
            }
            if !self.rnn.is_null() {
                let _ = (self.rt.destroy_rnn_desc)(self.rnn);
            }
            if !self.dropout.is_null() {
                let _ = (self.rt.destroy_dropout_desc)(self.dropout);
            }
        }
    }
}

impl RnnDescriptors {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rt: &'static CudnnRuntime,
        sess: &CudaVramSession<'_>,
        gpu_id: usize,
        handle: CudnnHandle,
        algo: i32,
        kind: SeqCellKind,
        bias_mode: i32,
        batch: usize,
        seq_len: usize,
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
    ) -> Option<Self> {
        let mut d = Self {
            rt,
            dropout: std::ptr::null_mut(),
            rnn: std::ptr::null_mut(),
            x_data: std::ptr::null_mut(),
            y_data: std::ptr::null_mut(),
            h_desc: std::ptr::null_mut(),
            tmp_m_desc: std::ptr::null_mut(),
            tmp_b_desc: std::ptr::null_mut(),
        };
        let dirs = if bidirectional { 2 } else { 1 };
        let cell_mode = match kind {
            SeqCellKind::Rnn { is_relu: true } => CUDNN_RNN_RELU,
            SeqCellKind::Rnn { is_relu: false } => CUDNN_RNN_TANH,
            SeqCellKind::Lstm => CUDNN_LSTM,
            SeqCellKind::Gru => CUDNN_GRU,
        };
        let dir_mode = if bidirectional {
            CUDNN_BIDIRECTIONAL
        } else {
            CUDNN_UNIDIRECTIONAL
        };
        let host_seq_lens = vec![seq_len as i32; batch];
        let mut pad_fill = 0.0f32;
        let h_dims = [(num_layers * dirs) as i32, batch as i32, hidden_size as i32];
        let h_strides = [(batch * hidden_size) as i32, hidden_size as i32, 1i32];

        // SAFETY: All descriptor pointers are valid output pointers; status is checked after every call.
        unsafe {
            let rc_cd = (rt.create_dropout_desc)(&mut d.dropout);
            if rc_cd != CUDNN_STATUS_SUCCESS {
                cudnn_dbg!("cudnnCreateDropoutDescriptor failed: rc={rc_cd}");
                return None;
            }
            // Prefer zero-cost `(NULL, 0)` when `dropout == 0.0` (avoids ~14 ms cuRAND state init);
            // fall back to a cached per-device state buffer only if this cuDNN build rejects NULL.
            let mut rc_sd =
                (rt.set_dropout_desc)(d.dropout, handle, 0.0, std::ptr::null_mut(), 0, 0);
            if rc_sd != CUDNN_STATUS_SUCCESS
                && let Some((st_ptr, st_bytes)) =
                    get_or_alloc_dropout_states(rt, sess, gpu_id, handle)
            {
                rc_sd = (rt.set_dropout_desc)(
                    d.dropout,
                    handle,
                    0.0,
                    st_ptr as *mut c_void,
                    st_bytes,
                    0,
                );
            }
            if rc_sd != CUDNN_STATUS_SUCCESS {
                cudnn_dbg!("cudnnSetDropoutDescriptor failed: rc={rc_sd}");
                return None;
            }
            let rc_cr = (rt.create_rnn_desc)(&mut d.rnn);
            if rc_cr != CUDNN_STATUS_SUCCESS {
                cudnn_dbg!("cudnnCreateRNNDescriptor failed: rc={rc_cr}");
                return None;
            }
            let mut rc_sr = (rt.set_rnn_desc_v8)(
                d.rnn,
                algo,
                cell_mode,
                bias_mode,
                dir_mode,
                CUDNN_LINEAR_INPUT,
                CUDNN_DATA_FLOAT,
                CUDNN_DATA_FLOAT,
                CUDNN_TENSOR_OP_MATH,
                input_size as i32,
                hidden_size as i32,
                hidden_size as i32,
                num_layers as i32,
                d.dropout,
                CUDNN_RNN_PADDED_IO_DISABLED,
            );
            if rc_sr != CUDNN_STATUS_SUCCESS {
                rc_sr = (rt.set_rnn_desc_v8)(
                    d.rnn,
                    algo,
                    cell_mode,
                    bias_mode,
                    dir_mode,
                    CUDNN_LINEAR_INPUT,
                    CUDNN_DATA_FLOAT,
                    CUDNN_DATA_FLOAT,
                    CUDNN_DEFAULT_MATH,
                    input_size as i32,
                    hidden_size as i32,
                    hidden_size as i32,
                    num_layers as i32,
                    d.dropout,
                    CUDNN_RNN_PADDED_IO_DISABLED,
                );
            }
            if rc_sr != CUDNN_STATUS_SUCCESS {
                cudnn_dbg!("cudnnSetRNNDescriptor_v8(algo={algo}) failed: rc={rc_sr}");
                return None;
            }
            let rc_x1 = (rt.create_rnn_data_desc)(&mut d.x_data);
            let rc_x2 = if rc_x1 == CUDNN_STATUS_SUCCESS {
                (rt.set_rnn_data_desc)(
                    d.x_data,
                    CUDNN_DATA_FLOAT,
                    CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                    seq_len as i32,
                    batch as i32,
                    input_size as i32,
                    host_seq_lens.as_ptr(),
                    (&mut pad_fill as *mut f32).cast(),
                )
            } else {
                rc_x1
            };
            if rc_x2 != CUDNN_STATUS_SUCCESS {
                cudnn_dbg!("cudnnSetRNNDataDescriptor(x) failed: rc={rc_x2}");
                return None;
            }
            let rc_y1 = (rt.create_rnn_data_desc)(&mut d.y_data);
            let rc_y2 = if rc_y1 == CUDNN_STATUS_SUCCESS {
                (rt.set_rnn_data_desc)(
                    d.y_data,
                    CUDNN_DATA_FLOAT,
                    CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                    seq_len as i32,
                    batch as i32,
                    (hidden_size * dirs) as i32,
                    host_seq_lens.as_ptr(),
                    (&mut pad_fill as *mut f32).cast(),
                )
            } else {
                rc_y1
            };
            if rc_y2 != CUDNN_STATUS_SUCCESS {
                cudnn_dbg!("cudnnSetRNNDataDescriptor(y) failed: rc={rc_y2}");
                return None;
            }
            if (rt.create_tensor_desc)(&mut d.h_desc) != CUDNN_STATUS_SUCCESS
                || (rt.set_tensor_nd_desc)(
                    d.h_desc,
                    CUDNN_DATA_FLOAT,
                    3,
                    h_dims.as_ptr(),
                    h_strides.as_ptr(),
                ) != CUDNN_STATUS_SUCCESS
                || (rt.create_tensor_desc)(&mut d.tmp_m_desc) != CUDNN_STATUS_SUCCESS
                || (rt.create_tensor_desc)(&mut d.tmp_b_desc) != CUDNN_STATUS_SUCCESS
            {
                cudnn_dbg!("tensor descriptor creation failed");
                return None;
            }
        }
        Some(d)
    }
}

fn resolve_bias_mode(has_ih: bool, has_hh: bool) -> i32 {
    match (has_ih, has_hh) {
        (false, false) => CUDNN_RNN_NO_BIAS,
        (true, false) => CUDNN_RNN_SINGLE_INP_BIAS,
        (false, true) => CUDNN_RNN_SINGLE_REC_BIAS,
        (true, true) => CUDNN_RNN_DOUBLE_BIAS,
    }
}

fn get_or_create_handle(rt: &CudnnRuntime, gpu_id: usize) -> Option<CudnnHandle> {
    let mut map = rt.handles.lock().ok()?;
    if let Some(g) = map.get(&gpu_id) {
        return Some(g.handle);
    }
    let mut handle: CudnnHandle = std::ptr::null_mut();
    // SAFETY: Caller holds bound CUDA context via `CudaVramSession`.
    let rc = unsafe { (rt.create)(&mut handle) };
    if rc != CUDNN_STATUS_SUCCESS || handle.is_null() {
        cudnn_dbg!("cudnnCreate failed on gpu {gpu_id}: rc={rc}");
        return None;
    }
    map.insert(
        gpu_id,
        CudnnHandleGuard {
            handle,
            destroy: rt.destroy,
            dropout_states: None,
        },
    );
    Some(handle)
}

fn get_or_alloc_dropout_states(
    rt: &CudnnRuntime,
    sess: &CudaVramSession<'_>,
    gpu_id: usize,
    handle: CudnnHandle,
) -> Option<(CuDevicePtr, usize)> {
    let mut map = rt.handles.lock().ok()?;
    let guard = map.get_mut(&gpu_id)?;
    if let Some(ref buf) = guard.dropout_states {
        return Some((buf.ptr(), buf.byte_len()));
    }
    let get_sz = rt.dropout_get_states_size?;
    let mut sz = 0usize;
    // SAFETY: Queries required dropout RNG state buffer size for valid `handle`.
    let rc = unsafe { get_sz(handle, &mut sz) };
    if rc != CUDNN_STATUS_SUCCESS || sz == 0 {
        return None;
    }
    let buf = sess.alloc_bytes(sz).ok()?;
    let ptr = buf.ptr();
    guard.dropout_states = Some(buf);
    Some((ptr, sz))
}

fn hash_seq_weights(
    kind: SeqCellKind,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
) -> (usize, u64, u64) {
    let mut total = 0usize;
    let mut h1: u64 = match kind {
        SeqCellKind::Rnn { is_relu: true } => 0x1111_2222_3333_4444,
        SeqCellKind::Rnn { is_relu: false } => 0x2222_3333_4444_5555,
        SeqCellKind::Gru => 0x3333_4444_5555_6666,
        SeqCellKind::Lstm => 0x4444_5555_6666_7777,
    };
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut mix = |s: &[f32]| {
        let (n, a, b) = hash_f32_slice(s);
        total = total.saturating_add(n);
        h1 = (h1 ^ a).wrapping_mul(0x100000001b3).rotate_left(17);
        h2 = (h2 ^ b).wrapping_mul(0x94d049bb133111eb).rotate_left(23);
    };
    for u in 0..weight_ih.len() {
        mix(weight_ih[u]);
        mix(weight_hh[u]);
        if let Some(b) = bias_ih[u] {
            mix(b);
        }
        if let Some(b) = bias_hh[u] {
            mix(b);
        }
    }
    (total, h1, h2)
}

#[derive(Clone, Copy)]
struct ParamSliceMapping {
    unit: usize,
    is_hh: bool,
    gate_idx: usize,
    m_off_bytes: usize,
    m_elems: usize,
    b_off_bytes: Option<usize>,
    b_elems: usize,
}

fn cell_kind_tag(kind: SeqCellKind) -> u8 {
    match kind {
        SeqCellKind::Rnn { is_relu: true } => 0,
        SeqCellKind::Rnn { is_relu: false } => 1,
        SeqCellKind::Lstm => 2,
        SeqCellKind::Gru => 3,
    }
}

fn candidate_algos(
    rt: &CudnnRuntime,
    batch: usize,
    input_size: usize,
    hidden_size: usize,
) -> &'static [i32] {
    if !rt.persist_static_unsupported.load(Ordering::Relaxed)
        && hidden_size <= 256
        && batch <= 32
        && hidden_size.is_multiple_of(8)
        && input_size.is_multiple_of(8)
    {
        &[CUDNN_RNN_ALGO_PERSIST_STATIC, CUDNN_RNN_ALGO_STANDARD]
    } else {
        &[CUDNN_RNN_ALGO_STANDARD]
    }
}

#[allow(clippy::too_many_arguments)]
fn get_or_create_rnn_plan(
    rt: &'static CudnnRuntime,
    sess: &CudaVramSession<'_>,
    gpu_id: usize,
    handle: CudnnHandle,
    algo: i32,
    kind: SeqCellKind,
    bias_mode: i32,
    batch: usize,
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    bidirectional: bool,
) -> Option<Arc<CachedRnnPlan>> {
    let key = RnnPlanKey {
        gpu_id,
        algo,
        cell_tag: cell_kind_tag(kind),
        bias_mode,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
    };
    if let Ok(cache) = rt.plan_cache.lock()
        && let Some(plan) = cache.get(&key)
    {
        return Some(Arc::clone(plan));
    }

    let descs = RnnDescriptors::new(
        rt,
        sess,
        gpu_id,
        handle,
        algo,
        kind,
        bias_mode,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
    )?;

    let mut weight_space_size = 0usize;
    let mut infer_work_size = 0usize;
    let mut infer_reserve_unused = 0usize;
    let mut train_work_size = 0usize;
    let mut train_reserve_size = 0usize;
    // SAFETY: Queries cuDNN weight, workspace, and reserve byte sizes using valid handle and descriptors.
    unsafe {
        if (rt.get_rnn_weight_space_size)(handle, descs.rnn, &mut weight_space_size)
            != CUDNN_STATUS_SUCCESS
            || (rt.get_rnn_temp_space_sizes)(
                handle,
                descs.rnn,
                CUDNN_FWD_MODE_INFERENCE,
                descs.x_data,
                &mut infer_work_size,
                &mut infer_reserve_unused,
            ) != CUDNN_STATUS_SUCCESS
            || (rt.get_rnn_temp_space_sizes)(
                handle,
                descs.rnn,
                CUDNN_FWD_MODE_TRAINING,
                descs.x_data,
                &mut train_work_size,
                &mut train_reserve_size,
            ) != CUDNN_STATUS_SUCCESS
        {
            cudnn_dbg!("cudnnGetRNNWeightSpaceSize / TempSpaceSizes(algo={algo}) failed");
            return None;
        }
    }

    let seq_lens_i32 = vec![seq_len as i32; batch];
    let d_seq_lens = sess.upload_i32(&seq_lens_i32).ok()?;
    let plan = Arc::new(CachedRnnPlan {
        descs,
        algo,
        weight_space_size,
        infer_work_size,
        train_work_size,
        train_reserve_size,
        d_seq_lens,
    });
    if let Ok(mut cache) = rt.plan_cache.lock() {
        if cache.len() >= CUDNN_PLAN_CACHE_MAX_ENTRIES {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&plan));
    }
    Some(plan)
}

#[allow(clippy::too_many_arguments)]
fn query_weight_mappings(
    rt: &CudnnRuntime,
    handle: CudnnHandle,
    descs: &RnnDescriptors,
    kind: SeqCellKind,
    units: usize,
    dirs: usize,
    input_size: usize,
    h: usize,
    has_b_ih: bool,
    has_b_hh: bool,
    weight_space_size: usize,
    base_ptr: CuDevicePtr,
) -> Option<Vec<ParamSliceMapping>> {
    let gate_mult = kind.gate_mult();
    let lin_count = 2 * gate_mult;
    let mut mappings = Vec::with_capacity(units * lin_count);
    for u in 0..units {
        let layer = u / dirs;
        let in_dim = if layer == 0 { input_size } else { h * dirs };
        for lid in 0..lin_count {
            let is_hh = lid >= gate_mult;
            let gate_idx = if is_hh { lid - gate_mult } else { lid };
            let cols = if is_hh { h } else { in_dim };
            let m_elems = h * cols;
            let want_bias = if is_hh { has_b_hh } else { has_b_ih };

            let mut m_addr: *mut c_void = std::ptr::null_mut();
            let mut b_addr: *mut c_void = std::ptr::null_mut();
            // SAFETY: Queries device sub-pointer offsets within `base_ptr..base_ptr + weight_space_size`.
            let rc = unsafe {
                (rt.get_rnn_weight_params)(
                    handle,
                    descs.rnn,
                    u as i32,
                    weight_space_size,
                    base_ptr as *const c_void,
                    lid as i32,
                    descs.tmp_m_desc,
                    &mut m_addr,
                    if want_bias {
                        descs.tmp_b_desc
                    } else {
                        std::ptr::null_mut()
                    },
                    if want_bias {
                        &mut b_addr
                    } else {
                        std::ptr::null_mut()
                    },
                )
            };
            if rc != CUDNN_STATUS_SUCCESS || m_addr.is_null() {
                cudnn_dbg!(
                    "cudnnGetRNNWeightParams(u={u}, lid={lid}) failed: rc={rc}, m_addr={:p}",
                    m_addr
                );
                return None;
            }
            let m_ptr = m_addr as usize;
            let base = base_ptr as usize;
            if m_ptr < base || m_ptr - base + m_elems * 4 > weight_space_size {
                cudnn_dbg!(
                    "cudnnGetRNNWeightParams(u={u}, lid={lid}) matrix bounds mismatch: m_ptr={m_ptr:#x}, base={base:#x}, bytes={}, ws={weight_space_size}",
                    m_elems * 4
                );
                return None;
            }
            let b_off_bytes = if want_bias {
                if b_addr.is_null() {
                    cudnn_dbg!("cudnnGetRNNWeightParams(u={u}, lid={lid}) null b_addr");
                    return None;
                }
                let bp = b_addr as usize;
                if bp < base || bp - base + h * 4 > weight_space_size {
                    cudnn_dbg!(
                        "cudnnGetRNNWeightParams(u={u}, lid={lid}) bias bounds mismatch: bp={bp:#x}, base={base:#x}, ws={weight_space_size}"
                    );
                    return None;
                }
                Some(bp - base)
            } else {
                None
            };
            mappings.push(ParamSliceMapping {
                unit: u,
                is_hh,
                gate_idx,
                m_off_bytes: m_ptr - base,
                m_elems,
                b_off_bytes,
                b_elems: h,
            });
        }
    }
    Some(mappings)
}

fn pack_weights_host(
    mappings: &[ParamSliceMapping],
    weight_space_size: usize,
    weight_ih: &[&[f32]],
    weight_hh: &[&[f32]],
    bias_ih: &[Option<&[f32]>],
    bias_hh: &[Option<&[f32]>],
) -> Vec<u8> {
    let mut host_ws = vec![0u8; weight_space_size];
    for m in mappings {
        let w_src = if m.is_hh {
            weight_hh[m.unit]
        } else {
            weight_ih[m.unit]
        };
        let m_start = m.gate_idx * m.m_elems;
        let m_slice = &w_src[m_start..m_start + m.m_elems];
        // SAFETY: `f32` has valid byte representation with no padding.
        let m_bytes =
            unsafe { std::slice::from_raw_parts(m_slice.as_ptr().cast::<u8>(), m.m_elems * 4) };
        host_ws[m.m_off_bytes..m.m_off_bytes + m.m_elems * 4].copy_from_slice(m_bytes);

        if let Some(b_off) = m.b_off_bytes {
            let b_opt = if m.is_hh {
                bias_hh[m.unit]
            } else {
                bias_ih[m.unit]
            };
            if let Some(b_src) = b_opt {
                let b_start = m.gate_idx * m.b_elems;
                let b_slice = &b_src[b_start..b_start + m.b_elems];
                // SAFETY: `f32` has valid byte representation with no padding.
                let b_bytes = unsafe {
                    std::slice::from_raw_parts(b_slice.as_ptr().cast::<u8>(), m.b_elems * 4)
                };
                host_ws[b_off..b_off + m.b_elems * 4].copy_from_slice(b_bytes);
            }
        }
    }
    host_ws
}

fn unpack_weights_host(
    mappings: &[ParamSliceMapping],
    host_ws: &[u8],
    weight_ih: &mut [&mut [f32]],
    weight_hh: &mut [&mut [f32]],
    bias_ih: &mut [Option<&mut [f32]>],
    bias_hh: &mut [Option<&mut [f32]>],
) {
    for m in mappings {
        let w_dst: &mut [f32] = if m.is_hh {
            &mut *weight_hh[m.unit]
        } else {
            &mut *weight_ih[m.unit]
        };
        let m_start = m.gate_idx * m.m_elems;
        let m_dst = &mut w_dst[m_start..m_start + m.m_elems];
        let src_bytes = &host_ws[m.m_off_bytes..m.m_off_bytes + m.m_elems * 4];
        for (dst, &chunk) in m_dst.iter_mut().zip(src_bytes.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(chunk);
        }

        if let Some(b_off) = m.b_off_bytes {
            let b_opt = if m.is_hh {
                bias_hh[m.unit].as_deref_mut()
            } else {
                bias_ih[m.unit].as_deref_mut()
            };
            if let Some(b_dst_all) = b_opt {
                let b_start = m.gate_idx * m.b_elems;
                let b_dst = &mut b_dst_all[b_start..b_start + m.b_elems];
                let b_bytes = &host_ws[b_off..b_off + m.b_elems * 4];
                for (dst, &chunk) in b_dst.iter_mut().zip(b_bytes.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(chunk);
                }
            }
        }
    }
}

/// Optional cuDNN-accelerated VRAM-resident inference forward pass for `RNN`/`GRU`/`LSTM`.
/// Returns `None` if cuDNN is unavailable or unsupported for the given configuration.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_cudnn_seq_forward_vram(
    sess: &mut CudaVramSession<'_>,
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
    if dtype != DType::F32 || batch == 0 || seq_len == 0 || hidden_size == 0 {
        return None;
    }
    let rt = get_cudnn_runtime()?;
    let handle = get_or_create_handle(rt, gpu_id)?;
    let has_b_ih = bias_ih.iter().all(|b| b.is_some());
    let has_b_hh = bias_hh.iter().all(|b| b.is_some());
    if bias_ih.iter().any(|b| b.is_some()) != has_b_ih
        || bias_hh.iter().any(|b| b.is_some()) != has_b_hh
    {
        return None;
    }
    let bias_mode = resolve_bias_mode(has_b_ih, has_b_hh);
    for &algo in candidate_algos(rt, batch, input_size, hidden_size) {
        if let Some(res) = try_cudnn_seq_forward_vram_with_algo(
            rt,
            sess,
            gpu_id,
            handle,
            algo,
            kind,
            bias_mode,
            has_b_ih,
            has_b_hh,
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
        ) {
            return Some(res);
        }
        if algo == CUDNN_RNN_ALGO_PERSIST_STATIC {
            rt.persist_static_unsupported.store(true, Ordering::Relaxed);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn try_cudnn_seq_forward_vram_with_algo(
    rt: &'static CudnnRuntime,
    sess: &mut CudaVramSession<'_>,
    gpu_id: usize,
    handle: CudnnHandle,
    algo: i32,
    kind: SeqCellKind,
    bias_mode: i32,
    has_b_ih: bool,
    has_b_hh: bool,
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
) -> Option<OchreResult<(CudaDeviceBuf, CudaDeviceBuf, Option<CudaDeviceBuf>)>> {
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let plan = get_or_create_rnn_plan(
        rt,
        sess,
        gpu_id,
        handle,
        algo,
        kind,
        bias_mode,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
    )?;
    let descs = &plan.descs;
    let weight_space_size = plan.weight_space_size;
    let work_space_size = plan.infer_work_size;
    let d_seq_lens_ptr = plan.d_seq_lens.ptr() as *const i32;

    let (w_tot, w_h1, w_h2) = hash_seq_weights(kind, weight_ih, weight_hh, bias_ih, bias_hh);
    let cache_key = (plan.algo, w_tot, w_h1, w_h2);
    let ws_ptr: CuDevicePtr = {
        let mut cache = rt.weight_cache.lock().ok()?;
        if let Some(buf) = cache.get(&cache_key)
            && buf.byte_len() >= weight_space_size
        {
            buf.ptr()
        } else {
            let d_ws = match sess.alloc_bytes(weight_space_size.max(4)) {
                Ok(b) => b,
                Err(e) => return Some(Err(e)),
            };
            let mappings = query_weight_mappings(
                rt,
                handle,
                descs,
                kind,
                units,
                dirs,
                input_size,
                hidden_size,
                has_b_ih,
                has_b_hh,
                weight_space_size,
                d_ws.ptr(),
            )?;
            let host_ws = pack_weights_host(
                &mappings,
                weight_space_size,
                weight_ih,
                weight_hh,
                bias_ih,
                bias_hh,
            );
            if let Err(e) = sess.htod_bytes(&d_ws, &host_ws) {
                return Some(Err(e));
            }
            let ptr = d_ws.ptr();
            if cache.len() >= CUDNN_WEIGHT_CACHE_MAX_ENTRIES {
                cache.clear();
            }
            cache.insert(cache_key, d_ws);
            ptr
        }
    };

    let x_ptr = match x_vram {
        Some(buf) => buf.ptr(),
        None => match sess.upload_cached_f32(x) {
            Ok(p) => p,
            Err(e) => return Some(Err(e)),
        },
    };
    let d_h0 = match h0 {
        Some(hi) => match sess.upload_f32(hi) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        },
        None => None,
    };
    let d_c0 = match c0 {
        Some(ci) => match sess.upload_f32(ci) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        },
        None => None,
    };
    let out_dim = hidden_size * dirs;
    // Transpose `[B, T, I] -> [T, B, I]` so cuDNN runs its fast `SEQ_MAJOR_UNPACKED` unpadded path.
    let d_x_seq = match sess.alloc_f32(batch * seq_len * input_size) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    if let Err(e) = sess.bshd_to_bhsd_dev(x_ptr, d_x_seq.ptr(), 1, batch, seq_len, input_size) {
        return Some(Err(e));
    }
    let d_out_seq = match sess.alloc_f32(batch * seq_len * out_dim) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_out = match sess.alloc_f32(batch * seq_len * out_dim) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_hn = match sess.alloc_f32(units * batch * hidden_size) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_cn = if kind == SeqCellKind::Lstm {
        match sess.alloc_f32(units * batch * hidden_size) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        }
    } else {
        None
    };
    let d_work = if work_space_size > 0 {
        match sess.alloc_bytes(work_space_size) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        }
    } else {
        None
    };

    let mut use_null_seq = !rt.null_seq_lens_unsupported.load(Ordering::Relaxed);
    let call_fwd = |seq_ptr: *const i32| -> i32 {
        // SAFETY: All device pointers and sizes match the validated cuDNN descriptors.
        unsafe {
            (rt.rnn_forward)(
                handle,
                descs.rnn,
                CUDNN_FWD_MODE_INFERENCE,
                seq_ptr,
                descs.x_data,
                d_x_seq.ptr() as *const c_void,
                descs.y_data,
                d_out_seq.ptr() as *mut c_void,
                descs.h_desc,
                d_h0.as_ref()
                    .map_or(std::ptr::null(), |b| b.ptr() as *const c_void),
                d_hn.ptr() as *mut c_void,
                if kind == SeqCellKind::Lstm {
                    descs.h_desc
                } else {
                    std::ptr::null_mut()
                },
                d_c0.as_ref()
                    .map_or(std::ptr::null(), |b| b.ptr() as *const c_void),
                d_cn.as_ref()
                    .map_or(std::ptr::null_mut(), |b| b.ptr() as *mut c_void),
                weight_space_size,
                ws_ptr as *const c_void,
                work_space_size,
                d_work
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |b| b.ptr() as *mut c_void),
                0,
                std::ptr::null_mut(),
            )
        }
    };
    let mut rc = call_fwd(if use_null_seq {
        std::ptr::null()
    } else {
        d_seq_lens_ptr
    });
    if rc != CUDNN_STATUS_SUCCESS && use_null_seq {
        let rc_retry = call_fwd(d_seq_lens_ptr);
        if rc_retry == CUDNN_STATUS_SUCCESS {
            rt.null_seq_lens_unsupported.store(true, Ordering::Relaxed);
            use_null_seq = false;
            rc = rc_retry;
        }
    }
    if rc != CUDNN_STATUS_SUCCESS {
        cudnn_dbg!("cudnnRNNForward(inference, algo={algo}) failed: rc={rc}");
        return None;
    }
    if let Err(e) = sess.bhsd_to_bshd_dev(d_out_seq.ptr(), d_out.ptr(), 1, seq_len, batch, out_dim)
    {
        return Some(Err(e));
    }
    if let Err(e) = sess.sync() {
        return Some(Err(e));
    }
    cudnn_dbg!(
        "cudnnRNNForward(inference) ok: algo={algo}, null_seq={use_null_seq}, B={batch}, T={seq_len}, I={input_size}, H={hidden_size}"
    );
    Some(Ok((d_out, d_hn, d_cn)))
}

/// Optional cuDNN-accelerated 100% VRAM-resident AdamW + MSE multi-step training loop.
/// Packs weights into cuDNN's contiguous `weightSpace` once, runs all `steps` in VRAM
/// (updating `weightSpace` with a single `adamw_step_dev_f32`), unpacks weights back to host,
/// and leaves the trained `weightSpace` warm in cuDNN's cache for immediate post-train inference.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_cudnn_seq_train_steps(
    sess: &mut CudaVramSession<'_>,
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
    if dtype != DType::F32 || batch == 0 || seq_len == 0 || hidden_size == 0 || steps == 0 {
        return None;
    }
    let rt = get_cudnn_runtime()?;
    let handle = get_or_create_handle(rt, gpu_id)?;
    let has_b_ih = bias_ih.iter().all(|b| b.is_some());
    let has_b_hh = bias_hh.iter().all(|b| b.is_some());
    if bias_ih.iter().any(|b| b.is_some()) != has_b_ih
        || bias_hh.iter().any(|b| b.is_some()) != has_b_hh
    {
        return None;
    }
    let bias_mode = resolve_bias_mode(has_b_ih, has_b_hh);
    for &algo in candidate_algos(rt, batch, input_size, hidden_size) {
        if let Some(res) = try_cudnn_seq_train_steps_with_algo(
            rt,
            sess,
            gpu_id,
            handle,
            algo,
            kind,
            bias_mode,
            has_b_ih,
            has_b_hh,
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
            return Some(res);
        }
        if algo == CUDNN_RNN_ALGO_PERSIST_STATIC {
            rt.persist_static_unsupported.store(true, Ordering::Relaxed);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn try_cudnn_seq_train_steps_with_algo(
    rt: &'static CudnnRuntime,
    sess: &mut CudaVramSession<'_>,
    gpu_id: usize,
    handle: CudnnHandle,
    algo: i32,
    kind: SeqCellKind,
    bias_mode: i32,
    has_b_ih: bool,
    has_b_hh: bool,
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
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
) -> Option<OchreResult<Vec<f32>>> {
    let dirs = if bidirectional { 2 } else { 1 };
    let units = num_layers * dirs;
    let plan = get_or_create_rnn_plan(
        rt,
        sess,
        gpu_id,
        handle,
        algo,
        kind,
        bias_mode,
        batch,
        seq_len,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
    )?;
    let descs = &plan.descs;
    let weight_space_size = plan.weight_space_size;
    let work_space_size = plan.train_work_size;
    let reserve_space_size = plan.train_reserve_size;
    let d_seq_lens_ptr = plan.d_seq_lens.ptr() as *const i32;
    if weight_space_size == 0 || !weight_space_size.is_multiple_of(4) {
        return None;
    }
    let ws_elems = weight_space_size / 4;

    let d_ws = match sess.alloc_bytes(weight_space_size) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let mappings = query_weight_mappings(
        rt,
        handle,
        descs,
        kind,
        units,
        dirs,
        input_size,
        hidden_size,
        has_b_ih,
        has_b_hh,
        weight_space_size,
        d_ws.ptr(),
    )?;

    let w_ih_refs: Vec<&[f32]> = weight_ih.iter().map(|s| &**s).collect();
    let w_hh_refs: Vec<&[f32]> = weight_hh.iter().map(|s| &**s).collect();
    let b_ih_refs: Vec<Option<&[f32]>> = bias_ih.iter().map(|b| b.as_deref()).collect();
    let b_hh_refs: Vec<Option<&[f32]>> = bias_hh.iter().map(|b| b.as_deref()).collect();
    let host_ws_init = pack_weights_host(
        &mappings,
        weight_space_size,
        &w_ih_refs,
        &w_hh_refs,
        &b_ih_refs,
        &b_hh_refs,
    );
    if let Err(e) = sess.htod_bytes(&d_ws, &host_ws_init) {
        return Some(Err(e));
    }

    let d_dws = match sess.alloc_zeros_f32(ws_elems) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_opt_m = match sess.alloc_zeros_f32(ws_elems) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_opt_v = match sess.alloc_zeros_f32(ws_elems) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };

    let rows = batch * seq_len;
    let out_dim = hidden_size * dirs;
    // Transpose `x` and `target` ONCE `[B, T, D] -> [T, B, D]` outside the training loop so every
    // step executes cuDNN's fast `SEQ_MAJOR_UNPACKED` unpadded path with zero in-loop transposes.
    let d_x = match sess.alloc_f32(x.len()) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    {
        let d_x_raw = match sess.upload_f32(x) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if let Err(e) =
            sess.bshd_to_bhsd_dev(d_x_raw.ptr(), d_x.ptr(), 1, batch, seq_len, input_size)
        {
            return Some(Err(e));
        }
    }
    let d_dx = match sess.alloc_f32(x.len()) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_target = match sess.alloc_f32(target.len()) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    {
        let d_target_raw = match sess.upload_f32(target) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if let Err(e) = sess.bshd_to_bhsd_dev(
            d_target_raw.ptr(),
            d_target.ptr(),
            1,
            batch,
            seq_len,
            out_dim,
        ) {
            return Some(Err(e));
        }
    }
    {
        let d_target_raw = match sess.upload_f32(target) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if let Err(e) = sess.bshd_to_bhsd_dev(
            d_target_raw.ptr(),
            d_target.ptr(),
            1,
            batch,
            seq_len,
            out_dim,
        ) {
            return Some(Err(e));
        }
    }
    let d_output = match sess.alloc_f32(rows * out_dim) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_doutput = match sess.alloc_f32(rows * out_dim) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_sq = match sess.alloc_f32(rows * out_dim) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_step_losses = match sess.alloc_zeros_f32(steps) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_norm_sq = match sess.alloc_zeros_f32(1) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_h0 = match h0 {
        Some(hi) => match sess.upload_f32(hi) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        },
        None => None,
    };
    let d_c0 = match c0 {
        Some(ci) => match sess.upload_f32(ci) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        },
        None => None,
    };
    let d_hn = match sess.alloc_f32(units * batch * hidden_size) {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let d_cn = if kind == SeqCellKind::Lstm {
        match sess.alloc_f32(units * batch * hidden_size) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        }
    } else {
        None
    };
    let d_work = if work_space_size > 0 {
        match sess.alloc_bytes(work_space_size) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        }
    } else {
        None
    };
    let d_reserve = if reserve_space_size > 0 {
        match sess.alloc_bytes(reserve_space_size) {
            Ok(b) => Some(b),
            Err(e) => return Some(Err(e)),
        }
    } else {
        None
    };

    let c_desc = if kind == SeqCellKind::Lstm {
        descs.h_desc
    } else {
        std::ptr::null_mut()
    };
    let h0_ptr = d_h0
        .as_ref()
        .map_or(std::ptr::null(), |b| b.ptr() as *const c_void);
    let c0_ptr = d_c0
        .as_ref()
        .map_or(std::ptr::null(), |b| b.ptr() as *const c_void);
    let cn_ptr = d_cn
        .as_ref()
        .map_or(std::ptr::null_mut(), |b| b.ptr() as *mut c_void);
    let work_ptr = d_work
        .as_ref()
        .map_or(std::ptr::null_mut(), |b| b.ptr() as *mut c_void);
    let res_ptr = d_reserve
        .as_ref()
        .map_or(std::ptr::null_mut(), |b| b.ptr() as *mut c_void);

    let mut use_null_seq = !rt.null_seq_lens_unsupported.load(Ordering::Relaxed);
    for step in 0..steps {
        let mut seq_ptr = if use_null_seq {
            std::ptr::null()
        } else {
            d_seq_lens_ptr
        };
        // SAFETY: Validated cuDNN descriptors and VRAM buffers on the bound CUDA context.
        let mut rc_fwd = unsafe {
            (rt.rnn_forward)(
                handle,
                descs.rnn,
                CUDNN_FWD_MODE_TRAINING,
                seq_ptr,
                descs.x_data,
                d_x.ptr() as *const c_void,
                descs.y_data,
                d_output.ptr() as *mut c_void,
                descs.h_desc,
                h0_ptr,
                d_hn.ptr() as *mut c_void,
                c_desc,
                c0_ptr,
                cn_ptr,
                weight_space_size,
                d_ws.ptr() as *const c_void,
                work_space_size,
                work_ptr,
                reserve_space_size,
                res_ptr,
            )
        };
        if rc_fwd != CUDNN_STATUS_SUCCESS && use_null_seq && step == 0 {
            // Legacy cuDNN (< 8.9.1) fallback when `devSeqLengths == NULL` is rejected.
            // SAFETY: Validated cuDNN descriptors and non-null `d_seq_lens_ptr`.
            let rc_retry = unsafe {
                (rt.rnn_forward)(
                    handle,
                    descs.rnn,
                    CUDNN_FWD_MODE_TRAINING,
                    d_seq_lens_ptr,
                    descs.x_data,
                    d_x.ptr() as *const c_void,
                    descs.y_data,
                    d_output.ptr() as *mut c_void,
                    descs.h_desc,
                    h0_ptr,
                    d_hn.ptr() as *mut c_void,
                    c_desc,
                    c0_ptr,
                    cn_ptr,
                    weight_space_size,
                    d_ws.ptr() as *const c_void,
                    work_space_size,
                    work_ptr,
                    reserve_space_size,
                    res_ptr,
                )
            };
            if rc_retry == CUDNN_STATUS_SUCCESS {
                rt.null_seq_lens_unsupported.store(true, Ordering::Relaxed);
                use_null_seq = false;
                seq_ptr = d_seq_lens_ptr;
                rc_fwd = rc_retry;
            }
        }
        if rc_fwd != CUDNN_STATUS_SUCCESS {
            cudnn_dbg!("cudnnRNNForward(training, algo={algo}) failed: rc={rc_fwd}");
            return None;
        }
        if let Err(e) = sess.mse_grad_dev_f32(
            d_output.ptr(),
            d_target.ptr(),
            d_doutput.ptr(),
            d_sq.ptr(),
            d_step_losses.ptr_offset_f32(step),
            rows,
            out_dim,
        ) {
            return Some(Err(e));
        }
        // SAFETY: Validated cuDNN backward data call using `d_reserve` populated by `rnn_forward`.
        let rc_bwd_d = unsafe {
            (rt.rnn_backward_data_v8)(
                handle,
                descs.rnn,
                seq_ptr,
                descs.y_data,
                d_output.ptr() as *const c_void,
                d_doutput.ptr() as *const c_void,
                descs.x_data,
                d_dx.ptr() as *mut c_void,
                descs.h_desc,
                h0_ptr,
                std::ptr::null(),
                std::ptr::null_mut(),
                c_desc,
                c0_ptr,
                std::ptr::null(),
                std::ptr::null_mut(),
                weight_space_size,
                d_ws.ptr() as *const c_void,
                work_space_size,
                work_ptr,
                reserve_space_size,
                res_ptr,
            )
        };
        if rc_bwd_d != CUDNN_STATUS_SUCCESS {
            cudnn_dbg!("cudnnRNNBackwardData_v8(algo={algo}) failed: rc={rc_bwd_d}");
            return None;
        }
        // cuDNN `cudnnRNNBackwardWeights_v8` only supports `CUDNN_WGRAD_MODE_ADD`; zero `d_dws` first.
        if let Err(e) = sess.fill_f32(d_dws.ptr(), 0.0, ws_elems) {
            return Some(Err(e));
        }
        // SAFETY: Validated cuDNN backward weights call accumulating into zeroed `d_dws`.
        let rc_bwd_w = unsafe {
            (rt.rnn_backward_weights_v8)(
                handle,
                descs.rnn,
                CUDNN_WGRAD_MODE_ADD,
                seq_ptr,
                descs.x_data,
                d_x.ptr() as *const c_void,
                descs.h_desc,
                h0_ptr,
                descs.y_data,
                d_output.ptr() as *const c_void,
                weight_space_size,
                d_dws.ptr() as *mut c_void,
                work_space_size,
                work_ptr,
                reserve_space_size,
                res_ptr,
            )
        };
        if rc_bwd_w != CUDNN_STATUS_SUCCESS {
            cudnn_dbg!("cudnnRNNBackwardWeights_v8(algo={algo}) failed: rc={rc_bwd_w}");
            return None;
        }
        if let Some(max_norm) = grad_clip
            && max_norm > 0.0
        {
            if let Err(e) = sess.fill_f32(d_norm_sq.ptr(), 0.0, 1) {
                return Some(Err(e));
            }
            if let Err(e) = sess.reduce_sum_sq_add_f32(d_dws.ptr(), d_norm_sq.ptr(), ws_elems) {
                return Some(Err(e));
            }
            if let Err(e) =
                sess.clip_scale_dev_f32(d_dws.ptr(), d_norm_sq.ptr(), max_norm, ws_elems)
            {
                return Some(Err(e));
            }
        }
        if let Err(e) = sess.adamw_step_dev_f32(
            d_ws.ptr(),
            d_dws.ptr(),
            d_opt_m.ptr(),
            d_opt_v.ptr(),
            ws_elems,
            lr,
            0.9,
            0.999,
            1e-8,
            weight_decay,
            step + 1,
        ) {
            return Some(Err(e));
        }
    }

    let mut loss_history = vec![0.0f32; steps];
    if let Err(e) = sess.dtoh_f32(&mut loss_history, &d_step_losses) {
        return Some(Err(e));
    }
    let inv_rows = 1.0f32 / (rows as f32);
    for v in &mut loss_history {
        *v *= inv_rows;
    }

    let mut host_ws_final = vec![0u8; weight_space_size];
    if let Err(e) = sess.dtoh_bytes(&mut host_ws_final, &d_ws) {
        return Some(Err(e));
    }
    unpack_weights_host(
        &mappings,
        &host_ws_final,
        weight_ih,
        weight_hh,
        bias_ih,
        bias_hh,
    );

    // Warm cuDNN weightSpace cache so immediate post-training inference has zero HtoD/repack cost.
    let w_ih_new: Vec<&[f32]> = weight_ih.iter().map(|s| &**s).collect();
    let w_hh_new: Vec<&[f32]> = weight_hh.iter().map(|s| &**s).collect();
    let b_ih_new: Vec<Option<&[f32]>> = bias_ih.iter().map(|b| b.as_deref()).collect();
    let b_hh_new: Vec<Option<&[f32]>> = bias_hh.iter().map(|b| b.as_deref()).collect();
    let (new_tot, new_h1, new_h2) =
        hash_seq_weights(kind, &w_ih_new, &w_hh_new, &b_ih_new, &b_hh_new);
    let new_key = (plan.algo, new_tot, new_h1, new_h2);
    if let Ok(mut cache) = rt.weight_cache.lock() {
        if cache.len() >= CUDNN_WEIGHT_CACHE_MAX_ENTRIES {
            cache.clear();
        }
        cache.insert(new_key, d_ws);
    }

    cudnn_dbg!(
        "cudnn_seq_train_steps ok: algo={algo}, null_seq={use_null_seq}, steps={steps}, B={batch}, T={seq_len}, I={input_size}, H={hidden_size}"
    );
    let _ = OchreError::EmptyData;
    Some(Ok(loss_history))
}
