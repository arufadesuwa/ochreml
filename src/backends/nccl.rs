// OchreML Dynamic NVIDIA NCCL Multi-GPU Collective Backend (*≧ω≦*)
// Runtime-loaded `libnccl.so.2` (`libnccl.so` fallback) via `libloading` with zero bundled binaries,
// RAII `NcclCommGroup`, and clean parallel CPU thread-reduce fallback when NCCL is unavailable.

use crate::backends::cuda::{
    CUDA_SUCCESS, CuContext, CuDevicePtr, CuResult, CudaDriver, get_driver,
};
use crate::error::{OchreError, OchreResult};
use libloading::Library;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

type NcclResult = c_int;
type NcclComm = *mut c_void;
type CuStream = *mut c_void;

const NCCL_SUCCESS: NcclResult = 0;
const NCCL_FLOAT32: c_int = 7;
const NCCL_SUM: c_int = 0;
const NCCL_AVG: c_int = 4;
const NCCL_AVG_MIN_VERSION: i32 = 21000;

type FnNcclGetVersion = unsafe extern "C" fn(*mut c_int) -> NcclResult;
type FnNcclGetErrorString = unsafe extern "C" fn(NcclResult) -> *const c_char;
type FnNcclCommInitAll = unsafe extern "C" fn(*mut NcclComm, c_int, *const c_int) -> NcclResult;
type FnNcclCommDestroy = unsafe extern "C" fn(NcclComm) -> NcclResult;
type FnNcclGroupStart = unsafe extern "C" fn() -> NcclResult;
type FnNcclGroupEnd = unsafe extern "C" fn() -> NcclResult;
type FnNcclAllReduce = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CuStream,
) -> NcclResult;
type FnNcclReduceScatter = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    c_int,
    NcclComm,
    CuStream,
) -> NcclResult;
type FnNcclAllGather = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    c_int,
    NcclComm,
    CuStream,
) -> NcclResult;

type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;

fn nccl_debug_enabled() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("OCHREML_DEBUG").is_ok_and(|v| v == "1"))
}

macro_rules! nccl_dbg {
    ($($arg:tt)*) => {
        if nccl_debug_enabled() {
            eprintln!("[ochreml::nccl] {}", format_args!($($arg)*));
        }
    };
}

/// Active backend used for a multi-rank collective reduction (＾ω＾)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllReduceBackend {
    /// Hardware NCCL collective over NVLink / PCIe / GPUDirect.
    Nccl,
    /// Parallel host CPU thread-reduction fallback.
    CpuThreadReduce,
}

/// RAII NCCL communicator group across a set of CUDA devices; `Drop` destroys all communicators (＾▽＾)
pub struct NcclCommGroup {
    comms: Vec<NcclComm>,
    gpu_ids: Vec<usize>,
    comm_destroy: FnNcclCommDestroy,
}

// SAFETY: NCCL communicators are thread-safe when synchronized via `Mutex` and paired with each
// rank's bound CUDA device context on collective calls.
unsafe impl Send for NcclCommGroup {}
// SAFETY: Shared access is serialized through `Mutex<NcclCommGroup>`.
unsafe impl Sync for NcclCommGroup {}

impl Drop for NcclCommGroup {
    fn drop(&mut self) {
        for &comm in &self.comms {
            if !comm.is_null() {
                // SAFETY: `comm` was initialized by `ncclCommInitAll` and is destroyed once on Drop.
                unsafe {
                    let _ = (self.comm_destroy)(comm);
                }
            }
        }
        self.comms.clear();
    }
}

impl NcclCommGroup {
    /// Initializes an NCCL communicator group over `gpu_ids` (`>= 1` unique CUDA device indices).
    pub fn new(gpu_ids: &[usize]) -> OchreResult<Self> {
        if gpu_ids.is_empty() {
            return Err(OchreError::EmptyData);
        }
        let mut seen = HashSet::with_capacity(gpu_ids.len());
        for &id in gpu_ids {
            if !seen.insert(id) {
                return Err(OchreError::InvalidParameter(format!(
                    "Duplicate GPU index {id} in NCCL communicator group ( >_< )"
                )));
            }
        }

        let driver = get_driver().ok_or_else(|| {
            OchreError::DeviceError("CUDA driver is not available for NCCL (´；ω；`)".into())
        })?;
        let rt = get_nccl_runtime().ok_or_else(|| {
            OchreError::DeviceError(
                "NCCL shared library (libnccl.so.2) is not available (´；ω；`)".into(),
            )
        })?;

        // Retain CUDA primary contexts for every rank before ncclCommInitAll.
        let mut dev_list = Vec::with_capacity(gpu_ids.len());
        for &gpu_id in gpu_ids {
            let _ctx = driver.get_device_ctx(gpu_id)?;
            let dev_i32 = i32::try_from(gpu_id).map_err(|_| {
                OchreError::InvalidParameter(format!("GPU index {gpu_id} overflows c_int ( >_< )"))
            })?;
            dev_list.push(dev_i32);
        }

        let ndev = c_int::try_from(dev_list.len()).map_err(|_| {
            OchreError::InvalidParameter("NCCL device count overflows c_int ( >_< )".into())
        })?;
        let mut comms: Vec<NcclComm> = vec![std::ptr::null_mut(); dev_list.len()];
        // SAFETY: `comms` and `dev_list` have length `ndev` and all CUDA contexts are initialized.
        let rc = unsafe { (rt.comm_init_all)(comms.as_mut_ptr(), ndev, dev_list.as_ptr()) };
        if rc != NCCL_SUCCESS {
            for comm in comms {
                if !comm.is_null() {
                    // SAFETY: Clean up any partially initialized communicators on failure.
                    unsafe {
                        let _ = (rt.comm_destroy)(comm);
                    }
                }
            }
            return Err(nccl_err(rt, rc, "ncclCommInitAll"));
        }

        Ok(Self {
            comms,
            gpu_ids: gpu_ids.to_vec(),
            comm_destroy: rt.comm_destroy,
        })
    }

    /// Number of ranks in this communicator group.
    #[inline]
    pub fn len(&self) -> usize {
        self.comms.len()
    }

    /// Returns `true` when this group contains zero communicators.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.comms.is_empty()
    }

    /// CUDA device IDs participating in this communicator group.
    #[inline]
    pub fn gpu_ids(&self) -> &[usize] {
        &self.gpu_ids
    }
}

struct NcclDeviceBuffer {
    ptr: CuDevicePtr,
    ctx: CuContext,
    cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
}

impl Drop for NcclDeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Bind owning CUDA context before freeing the device allocation.
            unsafe {
                let _ = (self.cu_ctx_set_current)(self.ctx);
                let _ = (self.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

impl NcclDeviceBuffer {
    fn alloc_and_upload_f32(driver: &CudaDriver, gpu_id: usize, data: &[f32]) -> OchreResult<Self> {
        let ctx_arc = driver.get_device_ctx(gpu_id)?;
        let ctx = {
            let guard = ctx_arc.lock().map_err(|_| {
                OchreError::DeviceError("CUDA context mutex poisoned ( >_< )".into())
            })?;
            guard.ctx
        };
        // SAFETY: Bind `ctx` to the current thread prior to allocation and upload.
        let set_rc = unsafe { (driver.cu_ctx_set_current)(ctx) };
        if set_rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuCtxSetCurrent(gpu={gpu_id}) failed with code {set_rc} ( >_< )"
            )));
        }

        let bytes = std::mem::size_of_val(data).max(4);
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ctx` is bound; `ptr` receives a valid device buffer of `bytes` size.
        let alloc_rc = unsafe { (driver.cu_mem_alloc)(&mut ptr, bytes) };
        if alloc_rc != CUDA_SUCCESS || ptr == 0 {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuMemAlloc({bytes}) on gpu={gpu_id} failed with code {alloc_rc} (´；ω；`)"
            )));
        }

        let buf = Self {
            ptr,
            ctx,
            cu_ctx_set_current: driver.cu_ctx_set_current,
            cu_mem_free: driver.cu_mem_free,
        };

        if !data.is_empty() {
            // SAFETY: `buf.ptr` holds at least `size_of_val(data)` device bytes on bound `ctx`.
            let copy_rc = unsafe {
                (driver.cu_memcpy_htod)(
                    buf.ptr,
                    data.as_ptr() as *const c_void,
                    std::mem::size_of_val(data),
                )
            };
            if copy_rc != CUDA_SUCCESS {
                return Err(OchreError::DeviceError(format!(
                    "CUDA cuMemcpyHtoD on gpu={gpu_id} failed with code {copy_rc} (´；ω；`)"
                )));
            }
        }
        Ok(buf)
    }

    fn alloc_f32(driver: &CudaDriver, gpu_id: usize, count: usize) -> OchreResult<Self> {
        let ctx_arc = driver.get_device_ctx(gpu_id)?;
        let ctx = {
            let guard = ctx_arc.lock().map_err(|_| {
                OchreError::DeviceError("CUDA context mutex poisoned ( >_< )".into())
            })?;
            guard.ctx
        };
        // SAFETY: Bind `ctx` to the current thread prior to allocation.
        let set_rc = unsafe { (driver.cu_ctx_set_current)(ctx) };
        if set_rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuCtxSetCurrent(gpu={gpu_id}) failed with code {set_rc} ( >_< )"
            )));
        }

        let bytes = count.saturating_mul(std::mem::size_of::<f32>()).max(4);
        let mut ptr: CuDevicePtr = 0;
        // SAFETY: `ctx` is bound; `ptr` receives a valid device buffer of `bytes` size.
        let alloc_rc = unsafe { (driver.cu_mem_alloc)(&mut ptr, bytes) };
        if alloc_rc != CUDA_SUCCESS || ptr == 0 {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuMemAlloc({bytes}) on gpu={gpu_id} failed with code {alloc_rc} (´；ω；`)"
            )));
        }
        Ok(Self {
            ptr,
            ctx,
            cu_ctx_set_current: driver.cu_ctx_set_current,
            cu_mem_free: driver.cu_mem_free,
        })
    }

    fn download_f32(&self, driver: &CudaDriver, dst: &mut [f32]) -> OchreResult<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: Bind owning CUDA context before copying device memory back to host.
        let set_rc = unsafe { (driver.cu_ctx_set_current)(self.ctx) };
        if set_rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuCtxSetCurrent failed with code {set_rc} ( >_< )"
            )));
        }
        // SAFETY: `self.ptr` holds at least `size_of_val(dst)` bytes; `dst` is writable.
        let copy_rc = unsafe {
            (driver.cu_memcpy_dtoh)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                std::mem::size_of_val(dst),
            )
        };
        if copy_rc != CUDA_SUCCESS {
            return Err(OchreError::DeviceError(format!(
                "CUDA cuMemcpyDtoH failed with code {copy_rc} (´；ω；`)"
            )));
        }
        Ok(())
    }
}

struct NcclRuntime {
    _lib: Library,
    version: Option<i32>,
    get_error_string: Option<FnNcclGetErrorString>,
    comm_init_all: FnNcclCommInitAll,
    comm_destroy: FnNcclCommDestroy,
    group_start: FnNcclGroupStart,
    group_end: FnNcclGroupEnd,
    all_reduce: FnNcclAllReduce,
    reduce_scatter: FnNcclReduceScatter,
    all_gather: FnNcclAllGather,
    comm_cache: Mutex<HashMap<Vec<usize>, Arc<Mutex<NcclCommGroup>>>>,
}

// SAFETY: Dynamic library handle and resolved NCCL symbols remain valid for `'static`.
unsafe impl Send for NcclRuntime {}
// SAFETY: Mutable communicator cache is protected by a Mutex.
unsafe impl Sync for NcclRuntime {}

static NCCL_RUNTIME: OnceLock<Option<NcclRuntime>> = OnceLock::new();

fn push_unique_dir(dirs: &mut Vec<PathBuf>, dir: PathBuf) {
    if dir.is_dir() && !dirs.contains(&dir) {
        dirs.push(dir);
    }
}

fn nccl_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "linux")]
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            if let Some(path_idx) = line.find('/') {
                let mapped = line[path_idx..].trim();
                if mapped.contains("libnccl")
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
                        .join("site-packages/nvidia/nccl/lib"),
                );
            }
        }
    }
    for base in [
        "/usr/local/lib/python3.13/dist-packages/nvidia/nccl/lib",
        "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib",
        "/usr/local/lib/python3.11/dist-packages/nvidia/nccl/lib",
        "/usr/local/lib/python3.10/dist-packages/nvidia/nccl/lib",
        "/opt/conda/lib/python3.12/site-packages/nvidia/nccl/lib",
        "/opt/conda/lib/python3.11/site-packages/nvidia/nccl/lib",
        "/opt/conda/lib/python3.10/site-packages/nvidia/nccl/lib",
        "/usr/local/cuda/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ] {
        push_unique_dir(&mut dirs, PathBuf::from(base));
    }
    dirs
}

fn try_open_nccl_lib() -> Option<Library> {
    #[cfg(target_os = "windows")]
    let names = ["nccl64_2.dll", "nccl.dll"];
    #[cfg(not(target_os = "windows"))]
    let names = ["libnccl.so.2", "libnccl.so"];

    for name in &names {
        // SAFETY: Dynamic loading of system NCCL library by standard SONAME.
        if let Ok(lib) = unsafe { Library::new(name) } {
            nccl_dbg!("loaded {name} via default loader");
            return Some(lib);
        }
    }
    for dir in nccl_search_dirs() {
        for name in &names {
            let full = dir.join(name);
            if full.is_file() {
                // SAFETY: Dynamic loading of verified NCCL shared object path.
                if let Ok(lib) = unsafe { Library::new(&full) } {
                    nccl_dbg!("loaded {}", full.display());
                    return Some(lib);
                }
            }
        }
    }
    None
}

fn init_nccl_runtime() -> Option<NcclRuntime> {
    let lib = try_open_nccl_lib()?;
    // SAFETY: Resolve standard NCCL C ABI symbols from loaded `libnccl`.
    unsafe {
        let get_version = *lib.get::<FnNcclGetVersion>(b"ncclGetVersion\0").ok()?;
        let get_error_string = lib
            .get::<FnNcclGetErrorString>(b"ncclGetErrorString\0")
            .ok()
            .map(|s| *s);
        let comm_init_all = *lib.get::<FnNcclCommInitAll>(b"ncclCommInitAll\0").ok()?;
        let comm_destroy = *lib.get::<FnNcclCommDestroy>(b"ncclCommDestroy\0").ok()?;
        let group_start = *lib.get::<FnNcclGroupStart>(b"ncclGroupStart\0").ok()?;
        let group_end = *lib.get::<FnNcclGroupEnd>(b"ncclGroupEnd\0").ok()?;
        let all_reduce = *lib.get::<FnNcclAllReduce>(b"ncclAllReduce\0").ok()?;
        let reduce_scatter = *lib
            .get::<FnNcclReduceScatter>(b"ncclReduceScatter\0")
            .ok()?;
        let all_gather = *lib.get::<FnNcclAllGather>(b"ncclAllGather\0").ok()?;

        let mut ver: c_int = 0;
        let version = if get_version(&mut ver) == NCCL_SUCCESS {
            Some(ver)
        } else {
            None
        };

        nccl_dbg!("NCCL initialized (version={version:?})");
        Some(NcclRuntime {
            _lib: lib,
            version,
            get_error_string,
            comm_init_all,
            comm_destroy,
            group_start,
            group_end,
            all_reduce,
            reduce_scatter,
            all_gather,
            comm_cache: Mutex::new(HashMap::new()),
        })
    }
}

fn get_nccl_runtime() -> Option<&'static NcclRuntime> {
    NCCL_RUNTIME.get_or_init(init_nccl_runtime).as_ref()
}

fn nccl_err(rt: &NcclRuntime, code: NcclResult, op: &str) -> OchreError {
    if let Some(err_fn) = rt.get_error_string {
        // SAFETY: `ncclGetErrorString` returns a static null-terminated C string.
        let ptr = unsafe { err_fn(code) };
        if !ptr.is_null() {
            // SAFETY: Non-null static C string from `ncclGetErrorString`.
            let msg = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
            return OchreError::DeviceError(format!(
                "NCCL {op} failed (code {code}): {msg} (´；ω；`)"
            ));
        }
    }
    OchreError::DeviceError(format!("NCCL {op} failed with code {code} (´；ω；`)"))
}

impl NcclRuntime {
    fn get_or_init_comm_group(&self, gpu_ids: &[usize]) -> OchreResult<Arc<Mutex<NcclCommGroup>>> {
        let key = gpu_ids.to_vec();
        {
            let cache = self.comm_cache.lock().map_err(|_| {
                OchreError::DeviceError("NCCL communicator cache mutex poisoned ( >_< )".into())
            })?;
            if let Some(existing) = cache.get(&key) {
                return Ok(Arc::clone(existing));
            }
        }

        let group = Arc::new(Mutex::new(NcclCommGroup::new(gpu_ids)?));
        let mut cache = self.comm_cache.lock().map_err(|_| {
            OchreError::DeviceError("NCCL communicator cache mutex poisoned ( >_< )".into())
        })?;
        let entry = cache.entry(key).or_insert(group);
        Ok(Arc::clone(entry))
    }
}

fn sync_contexts(driver: &CudaDriver, bufs: &[NcclDeviceBuffer]) -> OchreResult<()> {
    // SAFETY: Resolve optional `cuCtxSynchronize` from the active `libcuda` handle.
    let ctx_sync: Option<FnCuCtxSynchronize> = unsafe {
        driver
            ._cuda_lib
            .get::<FnCuCtxSynchronize>(b"cuCtxSynchronize\0")
            .ok()
            .map(|s| *s)
    };
    if let Some(sync_fn) = ctx_sync {
        for buf in bufs {
            // SAFETY: Bind rank context and synchronize default stream before host transfer.
            unsafe {
                let set_rc = (driver.cu_ctx_set_current)(buf.ctx);
                if set_rc != CUDA_SUCCESS {
                    return Err(OchreError::DeviceError(format!(
                        "CUDA cuCtxSetCurrent failed with code {set_rc} ( >_< )"
                    )));
                }
                let sync_rc = sync_fn();
                if sync_rc != CUDA_SUCCESS {
                    return Err(OchreError::DeviceError(format!(
                        "CUDA cuCtxSynchronize failed with code {sync_rc} (´；ω；`)"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Returns `true` when `libnccl.so.2` (or `libnccl.so`) and the CUDA driver are both ready (＾ω＾)
pub fn is_nccl_available() -> bool {
    get_nccl_runtime().is_some() && crate::backends::cuda::is_available()
}

/// Returns the loaded NCCL library version integer (from `ncclGetVersion`), if available (＾ω＾)
pub fn nccl_version() -> Option<i32> {
    get_nccl_runtime().and_then(|rt| rt.version)
}

/// Multi-GPU `f32` AllReduce across `gpu_ids` using NCCL when available, or CPU thread-reduce fallback (*≧ω≦*)
pub fn all_reduce_f32_multi_gpu(
    per_rank_bufs: &mut [Vec<f32>],
    gpu_ids: &[usize],
    average: bool,
) -> OchreResult<AllReduceBackend> {
    if per_rank_bufs.is_empty() {
        return Err(OchreError::EmptyData);
    }
    let nranks = per_rank_bufs.len();
    if !gpu_ids.is_empty() && gpu_ids.len() != nranks {
        return Err(OchreError::InvalidParameter(format!(
            "all_reduce_f32_multi_gpu rank mismatch: {} buffers vs {} GPU IDs ( >_< )",
            nranks,
            gpu_ids.len()
        )));
    }
    let count = per_rank_bufs[0].len();
    for (rank, buf) in per_rank_bufs.iter().enumerate() {
        if buf.len() != count {
            return Err(OchreError::InvalidParameter(format!(
                "all_reduce_f32_multi_gpu length mismatch on rank {rank}: expected {count}, got {} ( >_< )",
                buf.len()
            )));
        }
    }
    if nranks == 1 || count == 0 {
        return Ok(AllReduceBackend::CpuThreadReduce);
    }

    if gpu_ids.len() >= 2
        && is_nccl_available()
        && let (Some(rt), Some(driver)) = (get_nccl_runtime(), get_driver())
    {
        let group_arc = rt.get_or_init_comm_group(gpu_ids)?;
        let group = group_arc.lock().map_err(|_| {
            OchreError::DeviceError("NCCL communicator group mutex poisoned ( >_< )".into())
        })?;

        let mut dev_bufs = Vec::with_capacity(nranks);
        for (rank, &gpu_id) in gpu_ids.iter().enumerate() {
            dev_bufs.push(NcclDeviceBuffer::alloc_and_upload_f32(
                driver,
                gpu_id,
                &per_rank_bufs[rank],
            )?);
        }

        let use_nccl_avg = average && rt.version.is_some_and(|v| v >= NCCL_AVG_MIN_VERSION);
        let red_op = if use_nccl_avg { NCCL_AVG } else { NCCL_SUM };

        // SAFETY: Grouped in-place `ncclAllReduce` over valid device buffers and communicators.
        unsafe {
            let gs = (rt.group_start)();
            if gs != NCCL_SUCCESS {
                return Err(nccl_err(rt, gs, "ncclGroupStart"));
            }
            for (rank, dev_buf) in dev_bufs.iter().enumerate() {
                let set_rc = (driver.cu_ctx_set_current)(dev_buf.ctx);
                if set_rc != CUDA_SUCCESS {
                    let _ = (rt.group_end)();
                    return Err(OchreError::DeviceError(format!(
                        "CUDA cuCtxSetCurrent failed with code {set_rc} ( >_< )"
                    )));
                }
                let ptr = dev_buf.ptr as usize as *mut c_void;
                let rc = (rt.all_reduce)(
                    ptr as *const c_void,
                    ptr,
                    count,
                    NCCL_FLOAT32,
                    red_op,
                    group.comms[rank],
                    std::ptr::null_mut(),
                );
                if rc != NCCL_SUCCESS {
                    let _ = (rt.group_end)();
                    return Err(nccl_err(rt, rc, "ncclAllReduce"));
                }
            }
            let ge = (rt.group_end)();
            if ge != NCCL_SUCCESS {
                return Err(nccl_err(rt, ge, "ncclGroupEnd"));
            }
        }

        sync_contexts(driver, &dev_bufs)?;
        for (rank, dev_buf) in dev_bufs.iter().enumerate() {
            dev_buf.download_f32(driver, &mut per_rank_bufs[rank])?;
            if average && !use_nccl_avg {
                let inv = 1.0f32 / (nranks as f32);
                for v in &mut per_rank_bufs[rank] {
                    *v *= inv;
                }
            }
        }
        return Ok(AllReduceBackend::Nccl);
    }

    cpu_all_reduce_f32(per_rank_bufs, average);
    Ok(AllReduceBackend::CpuThreadReduce)
}

/// Multi-GPU `f32` ReduceScatter across `gpu_ids`, splitting `total_len` evenly across ranks (＾▽＾)
pub fn reduce_scatter_f32_multi_gpu(
    per_rank_inputs: &[Vec<f32>],
    gpu_ids: &[usize],
    average: bool,
) -> OchreResult<(Vec<Vec<f32>>, AllReduceBackend)> {
    if per_rank_inputs.is_empty() {
        return Err(OchreError::EmptyData);
    }
    let nranks = per_rank_inputs.len();
    if !gpu_ids.is_empty() && gpu_ids.len() != nranks {
        return Err(OchreError::InvalidParameter(format!(
            "reduce_scatter_f32_multi_gpu rank mismatch: {} inputs vs {} GPU IDs ( >_< )",
            nranks,
            gpu_ids.len()
        )));
    }
    let total_len = per_rank_inputs[0].len();
    if !total_len.is_multiple_of(nranks) {
        return Err(OchreError::InvalidParameter(format!(
            "reduce_scatter_f32_multi_gpu input len ({total_len}) must be divisible by nranks ({nranks}) ( >_< )"
        )));
    }
    for (rank, buf) in per_rank_inputs.iter().enumerate() {
        if buf.len() != total_len {
            return Err(OchreError::InvalidParameter(format!(
                "reduce_scatter_f32_multi_gpu length mismatch on rank {rank}: expected {total_len}, got {} ( >_< )",
                buf.len()
            )));
        }
    }
    let recv_count = total_len / nranks;
    if recv_count == 0 {
        return Ok((vec![Vec::new(); nranks], AllReduceBackend::CpuThreadReduce));
    }

    if gpu_ids.len() >= 2
        && is_nccl_available()
        && let (Some(rt), Some(driver)) = (get_nccl_runtime(), get_driver())
    {
        let group_arc = rt.get_or_init_comm_group(gpu_ids)?;
        let group = group_arc.lock().map_err(|_| {
            OchreError::DeviceError("NCCL communicator group mutex poisoned ( >_< )".into())
        })?;

        let mut send_bufs = Vec::with_capacity(nranks);
        let mut recv_bufs = Vec::with_capacity(nranks);
        for (rank, &gpu_id) in gpu_ids.iter().enumerate() {
            send_bufs.push(NcclDeviceBuffer::alloc_and_upload_f32(
                driver,
                gpu_id,
                &per_rank_inputs[rank],
            )?);
            recv_bufs.push(NcclDeviceBuffer::alloc_f32(driver, gpu_id, recv_count)?);
        }

        let use_nccl_avg = average && rt.version.is_some_and(|v| v >= NCCL_AVG_MIN_VERSION);
        let red_op = if use_nccl_avg { NCCL_AVG } else { NCCL_SUM };

        // SAFETY: Grouped `ncclReduceScatter` with disjoint send/recv device buffers per rank.
        unsafe {
            let gs = (rt.group_start)();
            if gs != NCCL_SUCCESS {
                return Err(nccl_err(rt, gs, "ncclGroupStart"));
            }
            for rank in 0..nranks {
                let set_rc = (driver.cu_ctx_set_current)(send_bufs[rank].ctx);
                if set_rc != CUDA_SUCCESS {
                    let _ = (rt.group_end)();
                    return Err(OchreError::DeviceError(format!(
                        "CUDA cuCtxSetCurrent failed with code {set_rc} ( >_< )"
                    )));
                }
                let rc = (rt.reduce_scatter)(
                    send_bufs[rank].ptr as usize as *const c_void,
                    recv_bufs[rank].ptr as usize as *mut c_void,
                    recv_count,
                    NCCL_FLOAT32,
                    red_op,
                    group.comms[rank],
                    std::ptr::null_mut(),
                );
                if rc != NCCL_SUCCESS {
                    let _ = (rt.group_end)();
                    return Err(nccl_err(rt, rc, "ncclReduceScatter"));
                }
            }
            let ge = (rt.group_end)();
            if ge != NCCL_SUCCESS {
                return Err(nccl_err(rt, ge, "ncclGroupEnd"));
            }
        }

        sync_contexts(driver, &recv_bufs)?;
        let mut outputs = vec![vec![0.0f32; recv_count]; nranks];
        for (rank, recv_buf) in recv_bufs.iter().enumerate() {
            recv_buf.download_f32(driver, &mut outputs[rank])?;
            if average && !use_nccl_avg {
                let inv = 1.0f32 / (nranks as f32);
                for v in &mut outputs[rank] {
                    *v *= inv;
                }
            }
        }
        return Ok((outputs, AllReduceBackend::Nccl));
    }

    let inv = if average {
        1.0f64 / (nranks as f64)
    } else {
        1.0f64
    };
    let outputs: Vec<Vec<f32>> = (0..nranks)
        .into_par_iter()
        .map(|rank| {
            let start = rank * recv_count;
            let mut shard = Vec::with_capacity(recv_count);
            for offset in 0..recv_count {
                let idx = start + offset;
                let mut sum = 0.0f64;
                for input in per_rank_inputs {
                    sum += input[idx] as f64;
                }
                shard.push((sum * inv) as f32);
            }
            shard
        })
        .collect();
    Ok((outputs, AllReduceBackend::CpuThreadReduce))
}

/// Multi-GPU `f32` AllGather across `gpu_ids`, gathering each rank's shard onto all ranks (＾▽＾)
pub fn all_gather_f32_multi_gpu(
    per_rank_shards: &[Vec<f32>],
    gpu_ids: &[usize],
) -> OchreResult<(Vec<Vec<f32>>, AllReduceBackend)> {
    if per_rank_shards.is_empty() {
        return Err(OchreError::EmptyData);
    }
    let nranks = per_rank_shards.len();
    if !gpu_ids.is_empty() && gpu_ids.len() != nranks {
        return Err(OchreError::InvalidParameter(format!(
            "all_gather_f32_multi_gpu rank mismatch: {} shards vs {} GPU IDs ( >_< )",
            nranks,
            gpu_ids.len()
        )));
    }
    let send_count = per_rank_shards[0].len();
    for (rank, shard) in per_rank_shards.iter().enumerate() {
        if shard.len() != send_count {
            return Err(OchreError::InvalidParameter(format!(
                "all_gather_f32_multi_gpu shard length mismatch on rank {rank}: expected {send_count}, got {} ( >_< )",
                shard.len()
            )));
        }
    }
    if send_count == 0 {
        return Ok((vec![Vec::new(); nranks], AllReduceBackend::CpuThreadReduce));
    }

    if gpu_ids.len() >= 2
        && is_nccl_available()
        && let (Some(rt), Some(driver)) = (get_nccl_runtime(), get_driver())
    {
        let group_arc = rt.get_or_init_comm_group(gpu_ids)?;
        let group = group_arc.lock().map_err(|_| {
            OchreError::DeviceError("NCCL communicator group mutex poisoned ( >_< )".into())
        })?;

        let total_count = nranks * send_count;
        let mut send_bufs = Vec::with_capacity(nranks);
        let mut recv_bufs = Vec::with_capacity(nranks);
        for (rank, &gpu_id) in gpu_ids.iter().enumerate() {
            send_bufs.push(NcclDeviceBuffer::alloc_and_upload_f32(
                driver,
                gpu_id,
                &per_rank_shards[rank],
            )?);
            recv_bufs.push(NcclDeviceBuffer::alloc_f32(driver, gpu_id, total_count)?);
        }

        // SAFETY: Grouped `ncclAllGather` across initialized ranks and matching send/recv device buffers.
        unsafe {
            let gs = (rt.group_start)();
            if gs != NCCL_SUCCESS {
                return Err(nccl_err(rt, gs, "ncclGroupStart"));
            }
            for rank in 0..nranks {
                let set_rc = (driver.cu_ctx_set_current)(send_bufs[rank].ctx);
                if set_rc != CUDA_SUCCESS {
                    let _ = (rt.group_end)();
                    return Err(OchreError::DeviceError(format!(
                        "CUDA cuCtxSetCurrent failed with code {set_rc} ( >_< )"
                    )));
                }
                let rc = (rt.all_gather)(
                    send_bufs[rank].ptr as usize as *const c_void,
                    recv_bufs[rank].ptr as usize as *mut c_void,
                    send_count,
                    NCCL_FLOAT32,
                    group.comms[rank],
                    std::ptr::null_mut(),
                );
                if rc != NCCL_SUCCESS {
                    let _ = (rt.group_end)();
                    return Err(nccl_err(rt, rc, "ncclAllGather"));
                }
            }
            let ge = (rt.group_end)();
            if ge != NCCL_SUCCESS {
                return Err(nccl_err(rt, ge, "ncclGroupEnd"));
            }
        }

        sync_contexts(driver, &recv_bufs)?;
        let mut outputs = vec![vec![0.0f32; total_count]; nranks];
        for (rank, recv_buf) in recv_bufs.iter().enumerate() {
            recv_buf.download_f32(driver, &mut outputs[rank])?;
        }
        return Ok((outputs, AllReduceBackend::Nccl));
    }

    let mut gathered = Vec::with_capacity(nranks * send_count);
    for shard in per_rank_shards {
        gathered.extend_from_slice(shard);
    }
    Ok((vec![gathered; nranks], AllReduceBackend::CpuThreadReduce))
}

/// Synchronizes and sums/averages multi-rank parameter gradient vectors (`[rank][param][elem]`) (*≧ω≦*)
///
/// Uses grouped bucketed NCCL `AllReduce` when `gpu_ids.len() >= 2` and `libnccl.so.2` + CUDA
/// are ready, otherwise executes a deterministic Rayon parallel CPU thread-reduce fallback.
pub fn all_reduce_grad_vecs(
    per_rank_grads: &mut [Vec<Vec<f32>>],
    gpu_ids: &[usize],
    average: bool,
) -> OchreResult<AllReduceBackend> {
    if per_rank_grads.is_empty() {
        return Err(OchreError::EmptyData);
    }
    let nranks = per_rank_grads.len();
    if !gpu_ids.is_empty() && gpu_ids.len() != nranks {
        return Err(OchreError::InvalidParameter(format!(
            "all_reduce_grad_vecs rank mismatch: {} ranks vs {} GPU IDs ( >_< )",
            nranks,
            gpu_ids.len()
        )));
    }
    let num_tensors = per_rank_grads[0].len();
    for (rank, rank_vecs) in per_rank_grads.iter().enumerate() {
        if rank_vecs.len() != num_tensors {
            return Err(OchreError::InvalidParameter(format!(
                "all_reduce_grad_vecs tensor count mismatch on rank {rank}: expected {num_tensors}, got {} ( >_< )",
                rank_vecs.len()
            )));
        }
        for (tensor_idx, vec) in rank_vecs.iter().enumerate() {
            let expected_len = per_rank_grads[0][tensor_idx].len();
            if vec.len() != expected_len {
                return Err(OchreError::InvalidParameter(format!(
                    "all_reduce_grad_vecs tensor[{tensor_idx}] length mismatch on rank {rank}: expected {expected_len}, got {} ( >_< )",
                    vec.len()
                )));
            }
        }
    }

    if nranks == 1 || num_tensors == 0 {
        return Ok(AllReduceBackend::CpuThreadReduce);
    }

    if gpu_ids.len() >= 2 && is_nccl_available() {
        let total_elems: usize = per_rank_grads[0].iter().map(Vec::len).sum();
        if total_elems == 0 {
            return Ok(AllReduceBackend::CpuThreadReduce);
        }

        // Flatten all gradient tensors per rank into one contiguous bucket to launch a single NCCL AllReduce.
        let mut flat_ranks: Vec<Vec<f32>> = per_rank_grads
            .par_iter()
            .map(|rank_vecs| {
                let mut flat = Vec::with_capacity(total_elems);
                for v in rank_vecs {
                    flat.extend_from_slice(v);
                }
                flat
            })
            .collect();

        let backend = all_reduce_f32_multi_gpu(&mut flat_ranks, gpu_ids, average)?;
        for (rank, rank_vecs) in per_rank_grads.iter_mut().enumerate() {
            let mut offset = 0;
            for v in rank_vecs {
                let len = v.len();
                v.copy_from_slice(&flat_ranks[rank][offset..offset + len]);
                offset += len;
            }
        }
        return Ok(backend);
    }

    let inv = if average {
        1.0f64 / (nranks as f64)
    } else {
        1.0f64
    };
    let reduced_tensors: Vec<Vec<f32>> = (0..num_tensors)
        .into_par_iter()
        .map(|tensor_idx| {
            let len = per_rank_grads[0][tensor_idx].len();
            let mut out = vec![0.0f32; len];
            for (elem_idx, slot) in out.iter_mut().enumerate() {
                let mut sum = 0.0f64;
                for rank_vecs in per_rank_grads.iter() {
                    sum += rank_vecs[tensor_idx][elem_idx] as f64;
                }
                *slot = (sum * inv) as f32;
            }
            out
        })
        .collect();

    for rank_vecs in per_rank_grads.iter_mut() {
        for (tensor_idx, v) in rank_vecs.iter_mut().enumerate() {
            v.copy_from_slice(&reduced_tensors[tensor_idx]);
        }
    }
    Ok(AllReduceBackend::CpuThreadReduce)
}

fn cpu_all_reduce_f32(per_rank_bufs: &mut [Vec<f32>], average: bool) {
    let nranks = per_rank_bufs.len();
    let count = per_rank_bufs[0].len();
    let inv = if average {
        1.0f64 / (nranks as f64)
    } else {
        1.0f64
    };

    let reduced: Vec<f32> = (0..count)
        .into_par_iter()
        .map(|idx| {
            let mut sum = 0.0f64;
            for buf in per_rank_bufs.iter() {
                sum += buf[idx] as f64;
            }
            (sum * inv) as f32
        })
        .collect();

    for buf in per_rank_bufs.iter_mut() {
        buf.copy_from_slice(&reduced);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nccl_graceful_probe_and_fallback() {
        // Must never panic regardless of whether libnccl.so.2 / CUDA GPUs exist on this host.
        let avail = is_nccl_available();
        let ver = nccl_version();
        if avail {
            assert!(ver.is_some());
        }
    }

    #[test]
    fn test_all_reduce_grad_vecs_multi_rank_parity() {
        let mut per_rank_sum = vec![
            vec![vec![1.0f32, -2.5, 3.25], vec![10.0, 20.0]],
            vec![vec![4.0f32, 0.5, -1.25], vec![-4.0, 6.0]],
            vec![vec![-2.0f32, 8.0, 4.0], vec![3.0, -2.0]],
        ];

        // Pass 3 GPU IDs (or empty) — on CPU-only hosts this cleanly uses CpuThreadReduce;
        // on multi-GPU hosts with >=3 GPUs and NCCL it verifies live NCCL parity.
        let gpu_ids = if is_nccl_available() {
            // Only invoke hardware NCCL if >= 3 GPUs are genuinely present on host
            let caps = crate::device::SystemCapabilities::probe();
            if caps.gpu_count >= 3 {
                vec![0, 1, 2]
            } else {
                vec![]
            }
        } else {
            vec![0, 1, 2]
        };

        let backend = all_reduce_grad_vecs(&mut per_rank_sum, &gpu_ids, false).unwrap();
        if gpu_ids.is_empty() || !is_nccl_available() {
            assert_eq!(backend, AllReduceBackend::CpuThreadReduce);
        }

        let expected_sum_0 = [3.0f32, 6.0, 6.0];
        let expected_sum_1 = [9.0f32, 24.0];
        for rank in &per_rank_sum {
            for (a, b) in rank[0].iter().zip(expected_sum_0.iter()) {
                assert!((a - b).abs() < 1e-5, "sum[0] mismatch: {a} vs {b}");
            }
            for (a, b) in rank[1].iter().zip(expected_sum_1.iter()) {
                assert!((a - b).abs() < 1e-5, "sum[1] mismatch: {a} vs {b}");
            }
        }

        // Verify average=true
        let mut per_rank_avg = vec![
            vec![vec![1.5f32, 3.0], vec![9.0]],
            vec![vec![4.5f32, 9.0], vec![3.0]],
        ];
        let avg_ids =
            if is_nccl_available() && crate::device::SystemCapabilities::probe().gpu_count < 2 {
                vec![]
            } else {
                vec![0, 1]
            };
        let _ = all_reduce_grad_vecs(&mut per_rank_avg, &avg_ids, true).unwrap();
        for rank in &per_rank_avg {
            assert!((rank[0][0] - 3.0).abs() < 1e-5);
            assert!((rank[0][1] - 6.0).abs() < 1e-5);
            assert!((rank[1][0] - 6.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_reduce_scatter_and_all_gather_cpu_fallback_parity() {
        let inputs = vec![vec![1.0f32, 2.0, 3.0, 4.0], vec![5.0f32, 6.0, 7.0, 8.0]];
        let (scattered, backend) = reduce_scatter_f32_multi_gpu(&inputs, &[], true).unwrap();
        assert_eq!(backend, AllReduceBackend::CpuThreadReduce);
        assert_eq!(scattered, vec![vec![3.0f32, 4.0], vec![5.0f32, 6.0]]);

        let (gathered, gather_backend) = all_gather_f32_multi_gpu(&scattered, &[]).unwrap();
        assert_eq!(gather_backend, AllReduceBackend::CpuThreadReduce);
        assert_eq!(
            gathered,
            vec![vec![3.0f32, 4.0, 5.0, 6.0], vec![3.0f32, 4.0, 5.0, 6.0],]
        );
    }

    #[test]
    fn test_nccl_comm_group_rejects_invalid_args() {
        assert!(NcclCommGroup::new(&[]).is_err());
        assert!(NcclCommGroup::new(&[0, 0]).is_err());
    }
}
