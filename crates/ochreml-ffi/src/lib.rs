//! OchreML C FFI Inference Runtime (`libochreml_ffi` + `include/ochreml.h`) (*≧ω≦*)
//! Provides safe opaque handles, thread-local error reporting, panic guards,
//! and zero-Python `.dit` inference for C/C++/Go/Android/iOS/Edge Linux.

use ochreml::dit_runtime::{LoadedDit, LoadedModel};
use ochreml::matrix::Matrix;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

pub const OCHREML_OK: i32 = 0;
pub const OCHREML_ERR_NULL_PTR: i32 = -1;
pub const OCHREML_ERR_INVALID_ARG: i32 = -2;
pub const OCHREML_ERR_BUFFER_TOO_SMALL: i32 = -3;
pub const OCHREML_ERR_RUNTIME: i32 = -4;
pub const OCHREML_ERR_PANIC: i32 = -5;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let raw = msg.into().replace('\0', " ");
    let cstr = CString::new(raw).unwrap_or_else(|_| {
        CString::new("Unknown FFI error ( >_< )").expect("literal has no NUL byte")
    });
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

/// Opaque C handle owning a loaded `.dit` model (＾▽＾).
pub struct OchreModel {
    inner: LoadedDit,
}

/// Returns the thread-local last error message, or NULL if none.
#[unsafe(no_mangle)]
pub extern "C" fn ochreml_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
        Some(cstr) => cstr.as_ptr(),
        None => ptr::null(),
    })
}

/// Clears the thread-local last error message.
#[unsafe(no_mangle)]
pub extern "C" fn ochreml_clear_error() {
    clear_last_error();
}

/// Returns a newly allocated NUL-terminated version string (free with `ochreml_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn ochreml_version() -> *mut c_char {
    match CString::new(env!("CARGO_PKG_VERSION")) {
        Ok(cstr) => cstr.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Frees a NUL-terminated string allocated by `ochreml_version` (NULL-safe).
///
/// # Safety
/// `ptr` must be NULL or a pointer previously returned by `ochreml_version` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ptr` came from `CString::into_raw` and is freed at most once.
    unsafe {
        let _ = CString::from_raw(ptr);
    }
}

/// Loads a `.dit` model file from disk into an opaque `OchreModel*` handle (*≧ω≦*).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string. `device` may be NULL (defaults to `"cpu"`)
/// or a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_load_dit(
    path: *const c_char,
    device: *const c_char,
) -> *mut OchreModel {
    clear_last_error();
    let res = catch_unwind(|| {
        if path.is_null() {
            set_last_error("ochreml_load_dit: path pointer is NULL ( >_< )");
            return ptr::null_mut();
        }
        // SAFETY: Checked non-null; caller guarantees valid NUL-terminated C string.
        let path_str = match unsafe { CStr::from_ptr(path) }.to_str() {
            Ok(s) => s,
            Err(_) => {
                set_last_error("ochreml_load_dit: path is not valid UTF-8 ( >_< )");
                return ptr::null_mut();
            }
        };
        let dev_opt = if device.is_null() {
            Some("cpu")
        } else {
            // SAFETY: Checked non-null; caller guarantees valid NUL-terminated C string.
            match unsafe { CStr::from_ptr(device) }.to_str() {
                Ok(s) => Some(s),
                Err(_) => {
                    set_last_error("ochreml_load_dit: device is not valid UTF-8 ( >_< )");
                    return ptr::null_mut();
                }
            }
        };
        match LoadedModel::from_dit_path(path_str, dev_opt) {
            Ok(loaded) => Box::into_raw(Box::new(OchreModel { inner: loaded })),
            Err(e) => {
                set_last_error(e.to_string());
                ptr::null_mut()
            }
        }
    });
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("ochreml_load_dit: unexpected Rust panic across FFI boundary (´；ω；`)");
            ptr::null_mut()
        }
    }
}

/// Loads a `.dit` model from an in-memory byte slice into an opaque `OchreModel*` handle.
///
/// # Safety
/// `data` must be valid for reads of `len` bytes. `device` may be NULL or a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_load_dit_bytes(
    data: *const u8,
    len: usize,
    device: *const c_char,
) -> *mut OchreModel {
    clear_last_error();
    let res = catch_unwind(|| {
        if data.is_null() || len == 0 {
            set_last_error("ochreml_load_dit_bytes: data pointer is NULL or empty ( >_< )");
            return ptr::null_mut();
        }
        // SAFETY: Caller guarantees `data` points to `len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data, len) };
        let dev_opt = if device.is_null() {
            Some("cpu")
        } else {
            // SAFETY: Checked non-null; caller guarantees valid NUL-terminated C string.
            match unsafe { CStr::from_ptr(device) }.to_str() {
                Ok(s) => Some(s),
                Err(_) => {
                    set_last_error("ochreml_load_dit_bytes: device is not valid UTF-8 ( >_< )");
                    return ptr::null_mut();
                }
            }
        };
        match LoadedModel::from_dit_bytes(bytes, dev_opt) {
            Ok(loaded) => Box::into_raw(Box::new(OchreModel { inner: loaded })),
            Err(e) => {
                set_last_error(e.to_string());
                ptr::null_mut()
            }
        }
    });
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error(
                "ochreml_load_dit_bytes: unexpected Rust panic across FFI boundary (´；ω；`)",
            );
            ptr::null_mut()
        }
    }
}

/// Frees an `OchreModel*` handle previously returned by `ochreml_load_dit*` (NULL-safe).
///
/// # Safety
/// `model` must be NULL or a valid pointer allocated by `ochreml_load_dit*` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_free_model(model: *mut OchreModel) {
    if model.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `model` came from `Box::into_raw` and is freed at most once.
    unsafe {
        let _ = Box::from_raw(model);
    }
}

/// Returns the binary `DIT\x01` tag byte (>= 0), or -1 if `model` is NULL.
///
/// # Safety
/// `model` must be NULL or a valid pointer returned by `ochreml_load_dit*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_model_tag(model: *const OchreModel) -> i32 {
    if model.is_null() {
        return -1;
    }
    // SAFETY: Checked non-null; caller guarantees valid `OchreModel`.
    let m = unsafe { &*model };
    i32::from(m.inner.model.tag())
}

/// Returns the expected input feature count, or -1 if unknown or NULL.
///
/// # Safety
/// `model` must be NULL or a valid pointer returned by `ochreml_load_dit*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_model_n_features(model: *const OchreModel) -> i64 {
    if model.is_null() {
        return -1;
    }
    // SAFETY: Checked non-null; caller guarantees valid `OchreModel`.
    let m = unsafe { &*model };
    m.inner
        .model
        .n_features_in()
        .map(|n| n as i64)
        .unwrap_or(-1)
}

/// Returns the number of scalar `f64` outputs per sample, or -1 if `model` is NULL.
///
/// # Safety
/// `model` must be NULL or a valid pointer returned by `ochreml_load_dit*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_model_n_outputs(model: *const OchreModel) -> i64 {
    if model.is_null() {
        return -1;
    }
    // SAFETY: Checked non-null; caller guarantees valid `OchreModel`.
    let m = unsafe { &*model };
    m.inner.model.n_outputs() as i64
}

/// Runs batched row-major `f64` prediction into a caller-owned output buffer (*≧ω≦*).
///
/// # Safety
/// `model` must be valid, `x` must point to `n_rows * n_cols` readable `f64`s,
/// and `out` must point to `out_len` writable `f64`s (non-overlapping with `x`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ochreml_predict_f64(
    model: *const OchreModel,
    x: *const f64,
    n_rows: usize,
    n_cols: usize,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() || x.is_null() || out.is_null() {
            set_last_error("ochreml_predict_f64: NULL pointer argument ( >_< )");
            return OCHREML_ERR_NULL_PTR;
        }
        let Some(total_in) = n_rows.checked_mul(n_cols) else {
            set_last_error("ochreml_predict_f64: input dimension overflow ( >_< )");
            return OCHREML_ERR_INVALID_ARG;
        };
        if total_in == 0 {
            set_last_error("ochreml_predict_f64: empty input matrix ( >_< )");
            return OCHREML_ERR_INVALID_ARG;
        }
        // SAFETY: Validated non-null pointers and checked element count.
        let m = unsafe { &*model };
        let x_slice = unsafe { std::slice::from_raw_parts(x, total_in) };
        let mat = match Matrix::from_vec(n_rows, n_cols, x_slice.to_vec()) {
            Ok(mat) => mat,
            Err(e) => {
                set_last_error(e.to_string());
                return OCHREML_ERR_INVALID_ARG;
            }
        };
        let preds = match m.inner.model.predict_f64(&mat) {
            Ok(p) => p,
            Err(e) => {
                set_last_error(e.to_string());
                return OCHREML_ERR_RUNTIME;
            }
        };
        if out_len < preds.len() {
            set_last_error(format!(
                "ochreml_predict_f64: output buffer too small ({out_len} < {}) ( >_< )",
                preds.len()
            ));
            return OCHREML_ERR_BUFFER_TOO_SMALL;
        }
        // SAFETY: Validated non-null `out` with capacity >= `preds.len()`.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out, preds.len()) };
        out_slice.copy_from_slice(&preds);
        OCHREML_OK
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            set_last_error(
                "ochreml_predict_f64: unexpected Rust panic across FFI boundary (´；ω；`)",
            );
            OCHREML_ERR_PANIC
        }
    }
}

/// Runs autoregressive token generation for a loaded `CausalLM` `.dit` model (＾▽＾).
///
/// # Safety
/// `model` must be valid, `prompt_tokens` must point to `prompt_len` readable `u32`s,
/// `out_tokens` must point to `out_cap` writable `u32`s, and `out_written` may be NULL or writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ochreml_llm_generate(
    model: *const OchreModel,
    prompt_tokens: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_tokens: *mut u32,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() || prompt_tokens.is_null() || out_tokens.is_null() {
            set_last_error("ochreml_llm_generate: NULL pointer argument ( >_< )");
            return OCHREML_ERR_NULL_PTR;
        }
        if prompt_len == 0 {
            set_last_error("ochreml_llm_generate: prompt_len must be >= 1 ( >_< )");
            return OCHREML_ERR_INVALID_ARG;
        }
        // SAFETY: Validated non-null pointers and lengths.
        let m = unsafe { &*model };
        let prompt = unsafe { std::slice::from_raw_parts(prompt_tokens, prompt_len) };
        let generated = match m.inner.model.generate_tokens(
            prompt,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            seed,
        ) {
            Ok(toks) => toks,
            Err(e) => {
                set_last_error(e.to_string());
                return OCHREML_ERR_RUNTIME;
            }
        };
        if out_cap < generated.len() {
            set_last_error(format!(
                "ochreml_llm_generate: out_cap ({out_cap}) < generated length ({}) ( >_< )",
                generated.len()
            ));
            return OCHREML_ERR_BUFFER_TOO_SMALL;
        }
        // SAFETY: Validated non-null `out_tokens` with capacity >= `generated.len()`.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_tokens, generated.len()) };
        dst.copy_from_slice(&generated);
        if !out_written.is_null() {
            // SAFETY: Checked non-null writable output pointer.
            unsafe {
                *out_written = generated.len();
            }
        }
        OCHREML_OK
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            set_last_error(
                "ochreml_llm_generate: unexpected Rust panic across FFI boundary (´；ω；`)",
            );
            OCHREML_ERR_PANIC
        }
    }
}
