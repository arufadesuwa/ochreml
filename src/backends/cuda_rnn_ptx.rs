//! Software-pipelined register-blocked (`B_TILE=2`, `K_SPLIT=4`) persistent PTX kernels
//! for CUDA `RNN`, `GRU`, and `LSTM` `(＾ω＾)`
//!
//! Designed for maximum Tesla T4 / Turing+ throughput and minimal host RAM (`0 MB` cuDNN):
//! - `B_TILE = 2` (`grid = ceil(batch / 2)`): activates 2x more SMs (`16/40` SMs at `B=32`)
//!   while halving shared memory (`5–17 KB <= 48 KB`) for higher SM occupancy.
//! - `K_SPLIT = 4` (`block = (H, 4)`): 16 warps per CTA at `H = 128` to hide L2 latency.
//! - Unrolled software-pipelined global loads (`4` to `8` `ld.global.nc.f32` instructions issued
//!   back-to-back into distinct registers before FMAs) to saturate L2 memory-level parallelism.
//! - Eagerly compiled at CUDA context init (`preload_for_ctx`) so the first `GRU`/`LSTM` call
//!   pays zero JIT compilation latency.

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::{Mutex, OnceLock};

use crate::backends::cuda::CuDevicePtr;
use crate::backends::cuda_nn::CudaVramSession;
use crate::backends::cuda_rnn_bt8_ptx::OCHRE_RNN_BT8_PTX_ENTRIES;
use crate::error::OchreResult;

/// Maximum hidden size supported by the static shared-memory `B_TILE=2/8` kernels.
pub(crate) const RNN_BT2_MAX_H: usize = 128;

/// Minimum batch size where `B_TILE=2` weight reuse outperforms `B_TILE=1`.
pub(crate) const RNN_BT2_MIN_BATCH: usize = 2;

/// Minimum batch size where `B_TILE=8` gate-parallel `GRU`/`LSTM` cuts L2 traffic 4x over `bt2`.
pub(crate) const RNN_BT8_MIN_BATCH: usize = 8;

type CuModulePtr = *mut c_void;
type CuFuncPtr = *mut c_void;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModulePtr, *const c_void) -> i32;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFuncPtr, CuModulePtr, *const c_char) -> i32;

const CUDA_SUCCESS: i32 = 0;

#[derive(Clone, Copy)]
struct RnnBt2Funcs {
    _module: CuModulePtr,
    rnn_fwd: CuFuncPtr,
    rnn_bwd: CuFuncPtr,
    gru_fwd: CuFuncPtr,
    gru_bwd: CuFuncPtr,
    lstm_fwd: CuFuncPtr,
    lstm_bwd: CuFuncPtr,
    gru_fwd_bt8: CuFuncPtr,
    gru_bwd_bt8: CuFuncPtr,
    lstm_fwd_bt8: CuFuncPtr,
    lstm_bwd_bt8: CuFuncPtr,
}

// SAFETY: CUDA module and function handles are opaque driver handles synchronized by `Mutex`
// and invoked only while the owning CUDA context is bound via `CudaVramSession`.
unsafe impl Send for RnnBt2Funcs {}
// SAFETY: Synchronized access via `Mutex`; handles are read-only once loaded.
unsafe impl Sync for RnnBt2Funcs {}

static RNN_BT2_MODULES: OnceLock<Mutex<HashMap<usize, Option<RnnBt2Funcs>>>> = OnceLock::new();

// Universal `sm_50` PTX kernels (`B_TILE=2`, `K_SPLIT=4`, `H <= 128`).
const OCHRE_RNN_BT2_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

// ============================================================================
// Elman RNN Forward (`B_TILE=2, K_SPLIT=4`, 4x K-unroll, 5 KB smem)
// ============================================================================
.visible .entry ochre_rnn_seq_fwd_bt2_f32(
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
    .shared .f32 smem_h[256];
    .shared .f32 smem_red[1024];
    .reg .pred %p<8>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<28>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // ks in 0..3 (Phase A), b_local in 0..1 (Phase B)
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 1;            // b_base = ctaid.x * 2
    add.u32 %r4, %r3, %r1;          // b = b_base + tid.y
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra RF2_DONE;

    setp.ge.u32 %p7, %r1, 2;        // tid.y >= 2
    setp.ge.u64 %p0, %rd1, %rd3;    // b >= batch
    or.pred %p0, %p0, %p7;          // %p0 = inactive in Phase B

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4

    mov.u64 %rd10, smem_h;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd11, %rd25, %rd9;
    add.u64 %rd11, %rd10, %rd11;
    add.u64 %rd11, %rd11, %rd12;    // &smem_h[b_local * h + j] (valid for tid.y < 2)

    mov.f32 %f1, 0f00000000;
    @%p0 bra RF2_H0_SET;
    ld.param.u64 %rd26, [p_h0];
    setp.eq.u64 %p2, %rd26, 0;
    @%p2 bra RF2_H0_SET;
    add.u64 %rd26, %rd26, %rd8;
    ld.global.f32 %f1, [%rd26];
RF2_H0_SET:
    @%p7 bra RF2_NO_H0_SMEM;
    st.shared.f32 [%rd11], %f1;
RF2_NO_H0_SMEM:
    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;
    @%p0 bra RF2_NO_H0_SAVE;
    @%p3 bra RF2_NO_H0_SAVE;
    ld.param.u64 %rd26, [p_all_h];
    add.u64 %rd26, %rd26, %rd8;
    st.global.f32 [%rd26], %f1;
RF2_NO_H0_SAVE:
    bar.sync 0;

    // Preload bias[j]
    mov.f32 %f2, 0f00000000;
    ld.param.u32 %r6, [p_has_bias];
    setp.eq.u32 %p4, %r6, 0;
    @%p4 bra RF2_BIAS_DONE;
    ld.param.u64 %rd26, [p_bias];
    add.u64 %rd26, %rd26, %rd12;
    ld.global.nc.f32 %f2, [%rd26];
RF2_BIAS_DONE:

    // w_hh_t [h, h] column start for k = ks: &w_hh_t[ks * h + j]
    shl.b64 %rd14, %rd9, 2;         // 4 * h_bytes (step k -> k+4)
    shl.b64 %rd16, %rd9, 4;         // 16 * h_bytes (step k -> k+16)
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;

    // smem_red[ks, b_local, j]: stride_ks = 2 * h_bytes
    shl.b64 %rd17, %rd9, 1;         // 2 * h_bytes
    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd17;
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase A write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase B read base

    ld.param.u32 %r7, [p_dir];
    ld.param.u32 %r8, [p_nonlin];
    mov.u64 %rd20, 0;               // step = 0
RF2_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra RF2_FINISH;

    // ---- Phase A: 4x-unrolled K-split dot product (4 L2 loads in flight) ----
    mov.f32 %f3, 0f00000000;        // a0
    mov.f32 %f4, 0f00000000;        // a1
    cvt.u64.u32 %rd21, %r1;         // k = ks
    mov.u64 %rd22, %rd15;           // w_ptr
RF2_DOT4:
    add.u64 %rd23, %rd21, 12;
    setp.ge.u64 %p5, %rd23, %rd5;
    @%p5 bra RF2_DOT1;

    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd10, %rd24;    // &smem_h[0 * h + k]
    add.u64 %rd25, %rd24, %rd9;     // &smem_h[1 * h + k]
    ld.shared.f32 %f5, [%rd24];
    ld.shared.f32 %f6, [%rd25];
    ld.shared.f32 %f7, [%rd24+16];
    ld.shared.f32 %f8, [%rd25+16];
    ld.shared.f32 %f9, [%rd24+32];
    ld.shared.f32 %f10, [%rd25+32];
    ld.shared.f32 %f11, [%rd24+48];
    ld.shared.f32 %f12, [%rd25+48];

    // Issue 4 global loads back-to-back into distinct registers
    add.u64 %rd26, %rd22, %rd14;
    add.u64 %rd27, %rd26, %rd14;
    add.u64 %rd28, %rd27, %rd14;
    ld.global.nc.f32 %f13, [%rd22];
    ld.global.nc.f32 %f14, [%rd26];
    ld.global.nc.f32 %f15, [%rd27];
    ld.global.nc.f32 %f16, [%rd28];

    fma.rn.f32 %f3, %f5, %f13, %f3;
    fma.rn.f32 %f4, %f6, %f13, %f4;
    fma.rn.f32 %f3, %f7, %f14, %f3;
    fma.rn.f32 %f4, %f8, %f14, %f4;
    fma.rn.f32 %f3, %f9, %f15, %f3;
    fma.rn.f32 %f4, %f10, %f15, %f4;
    fma.rn.f32 %f3, %f11, %f16, %f3;
    fma.rn.f32 %f4, %f12, %f16, %f4;

    add.u64 %rd22, %rd22, %rd16;
    add.u64 %rd21, %rd21, 16;
    bra RF2_DOT4;

RF2_DOT1:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra RF2_DOT_END;
    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd10, %rd24;
    ld.shared.f32 %f5, [%rd24];
    add.u64 %rd25, %rd24, %rd9;
    ld.shared.f32 %f6, [%rd25];
    ld.global.nc.f32 %f13, [%rd22];
    fma.rn.f32 %f3, %f5, %f13, %f3;
    fma.rn.f32 %f4, %f6, %f13, %f4;
    add.u64 %rd22, %rd22, %rd14;
    add.u64 %rd21, %rd21, 4;
    bra RF2_DOT1;
RF2_DOT_END:

    st.shared.f32 [%rd18], %f3;
    add.u64 %rd25, %rd18, %rd9;
    st.shared.f32 [%rd25], %f4;
    bar.sync 0;

    // ---- Phase B: Reduce 4 K-slices & apply activation for b_local in 0..1 ----
    @%p0 bra RF2_NEXT;

    mov.u64 %rd25, %rd19;
    ld.shared.f32 %f3, [%rd25];
    add.u64 %rd25, %rd25, %rd17;
    ld.shared.f32 %f5, [%rd25];
    add.u64 %rd25, %rd25, %rd17;
    ld.shared.f32 %f6, [%rd25];
    add.u64 %rd25, %rd25, %rd17;
    ld.shared.f32 %f7, [%rd25];
    add.f32 %f3, %f3, %f5;
    add.f32 %f6, %f6, %f7;
    add.f32 %f3, %f3, %f6;

    setp.eq.u32 %p5, %r7, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p5;

    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;    // bt
    mul.lo.u64 %rd23, %rd22, %rd5;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_x_proj];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f8, [%rd24];
    add.f32 %f3, %f3, %f8;
    add.f32 %f3, %f3, %f2;

    setp.ne.u32 %p6, %r8, 0;
    @%p6 bra RF2_RELU;

    add.f32 %f9, %f3, %f3;
    mov.f32 %f10, 0fC2200000;
    mov.f32 %f11, 0f42200000;
    max.f32 %f9, %f9, %f10;
    min.f32 %f9, %f9, %f11;
    mov.f32 %f12, 0f3FB8AA3B;
    mul.f32 %f9, %f9, %f12;
    ex2.approx.f32 %f13, %f9;
    mov.f32 %f14, 0f3F800000;
    sub.f32 %f15, %f13, %f14;
    add.f32 %f16, %f13, %f14;
    div.rn.f32 %f1, %f15, %f16;
    bra RF2_STORE;

RF2_RELU:
    mov.f32 %f9, 0f00000000;
    max.f32 %f1, %f3, %f9;

RF2_STORE:
    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd24, [p_layer_out];
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;
    st.shared.f32 [%rd11], %f1;

    @%p3 bra RF2_NEXT;
    add.u64 %rd23, %rd20, 1;
    mul.lo.u64 %rd23, %rd23, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f1;

RF2_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra RF2_STEP;

RF2_FINISH:
    @%p0 bra RF2_DONE;
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra RF2_DONE;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
RF2_DONE:
    ret;
}

// ============================================================================
// Elman RNN Backward (`B_TILE=2, K_SPLIT=4`, 4x G-unroll, 5 KB smem)
// ============================================================================
.visible .entry ochre_rnn_seq_bwd_bt2_f32(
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
    .shared .f32 smem_da[256];
    .shared .f32 smem_red[1024];
    .reg .pred %p<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<26>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r0, 1;
    add.u32 %r4, %r3, %r1;
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra RB2_DONE;

    setp.ge.u32 %p7, %r1, 2;
    setp.ge.u64 %p0, %rd1, %rd3;
    or.pred %p0, %p0, %p7;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    shl.b64 %rd12, %rd2, 2;         // j_bytes

    mov.u64 %rd13, smem_da;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd9;
    add.u64 %rd14, %rd13, %rd26;
    add.u64 %rd14, %rd14, %rd12;    // &smem_da[b_local * h + j]

    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd15, [p_dh_next_io];
    setp.eq.u64 %p2, %rd15, 0;
    @%p0 bra RB2_INIT_DONE;
    @%p2 bra RB2_INIT_DONE;
    add.u64 %rd15, %rd15, %rd8;
    ld.global.f32 %f1, [%rd15];
RB2_INIT_DONE:

    shl.b64 %rd16, %rd9, 2;         // 4 * h_bytes
    shl.b64 %rd10, %rd9, 4;         // 16 * h_bytes
    ld.param.u64 %rd17, [p_w_hh];
    add.u64 %rd17, %rd17, %rd26;
    add.u64 %rd17, %rd17, %rd12;

    shl.b64 %rd11, %rd9, 1;         // 2 * h_bytes (stride_ks in smem_red)
    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd11;
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase B write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase C read base

    ld.param.u32 %r5, [p_dir];
    ld.param.u32 %r6, [p_nonlin];
    mov.u64 %rd20, %rd4;
RB2_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra RB2_FINISH;
    sub.u64 %rd20, %rd20, 1;

    @%p0 bra RB2_OOB_A;

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p3;

    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;    // bt
    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd26, [p_d_out];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f2, [%rd26];
    add.f32 %f2, %f2, %f1;

    add.u64 %rd23, %rd20, 1;
    mul.lo.u64 %rd23, %rd23, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f3, [%rd24];

    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra RB2_RELU;
    mov.f32 %f4, 0f3F800000;
    mul.f32 %f5, %f3, %f3;
    sub.f32 %f5, %f4, %f5;
    mul.f32 %f6, %f2, %f5;
    bra RB2_STORE_A;
RB2_RELU:
    mov.f32 %f4, 0f00000000;
    setp.gt.f32 %p5, %f3, %f4;
    selp.f32 %f6, %f2, %f4, %p5;

RB2_STORE_A:
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_dgh_steps];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f6;

    mul.lo.u64 %rd23, %rd22, %rd5;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_dgi_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f6;

    st.shared.f32 [%rd14], %f6;
    bra RB2_AFTER_A;

RB2_OOB_A:
    @%p7 bra RB2_AFTER_A;
    mov.f32 %f6, 0f00000000;
    st.shared.f32 [%rd14], %f6;

RB2_AFTER_A:
    bar.sync 0;

    // ---- Phase B: 4x-unrolled G-split dot product ----
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    cvt.u64.u32 %rd21, %r1;         // g = ks
    mov.u64 %rd22, %rd17;
RB2_DOT4:
    add.u64 %rd23, %rd21, 12;
    setp.ge.u64 %p4, %rd23, %rd5;
    @%p4 bra RB2_DOT1;

    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd13, %rd24;
    add.u64 %rd25, %rd24, %rd9;
    ld.shared.f32 %f7, [%rd24];
    ld.shared.f32 %f8, [%rd25];
    ld.shared.f32 %f9, [%rd24+16];
    ld.shared.f32 %f10, [%rd25+16];
    ld.shared.f32 %f11, [%rd24+32];
    ld.shared.f32 %f12, [%rd25+32];
    ld.shared.f32 %f13, [%rd24+48];
    ld.shared.f32 %f14, [%rd25+48];

    add.u64 %rd26, %rd22, %rd16;
    add.u64 %rd27, %rd26, %rd16;
    add.u64 %rd28, %rd27, %rd16;
    ld.global.nc.f32 %f20, [%rd22];
    ld.global.nc.f32 %f21, [%rd26];
    ld.global.nc.f32 %f22, [%rd27];
    ld.global.nc.f32 %f23, [%rd28];

    fma.rn.f32 %f18, %f7, %f20, %f18;
    fma.rn.f32 %f19, %f8, %f20, %f19;
    fma.rn.f32 %f18, %f9, %f21, %f18;
    fma.rn.f32 %f19, %f10, %f21, %f19;
    fma.rn.f32 %f18, %f11, %f22, %f18;
    fma.rn.f32 %f19, %f12, %f22, %f19;
    fma.rn.f32 %f18, %f13, %f23, %f18;
    fma.rn.f32 %f19, %f14, %f23, %f19;

    add.u64 %rd22, %rd22, %rd10;
    add.u64 %rd21, %rd21, 16;
    bra RB2_DOT4;

RB2_DOT1:
    setp.ge.u64 %p4, %rd21, %rd5;
    @%p4 bra RB2_DOT_END;
    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd13, %rd24;
    ld.shared.f32 %f7, [%rd24];
    add.u64 %rd25, %rd24, %rd9;
    ld.shared.f32 %f8, [%rd25];
    ld.global.nc.f32 %f20, [%rd22];
    fma.rn.f32 %f18, %f7, %f20, %f18;
    fma.rn.f32 %f19, %f8, %f20, %f19;
    add.u64 %rd22, %rd22, %rd16;
    add.u64 %rd21, %rd21, 4;
    bra RB2_DOT1;
RB2_DOT_END:

    st.shared.f32 [%rd18], %f18;
    add.u64 %rd23, %rd18, %rd9;
    st.shared.f32 [%rd23], %f19;
    bar.sync 0;

    @%p0 bra RB2_STEP;
    mov.u64 %rd23, %rd19;
    ld.shared.f32 %f20, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f21, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f23, [%rd23];
    add.f32 %f20, %f20, %f21;
    add.f32 %f22, %f22, %f23;
    add.f32 %f1, %f20, %f22;
    bra RB2_STEP;

RB2_FINISH:
    @%p0 bra RB2_DONE;
    @%p2 bra RB2_DONE;
    st.global.f32 [%rd15], %f1;
RB2_DONE:
    ret;
}

// ============================================================================
// GRU Forward (`B_TILE=2, K_SPLIT=4`, 2x K-unroll, 6 loads in flight, 13 KB smem)
// ============================================================================
.visible .entry ochre_gru_seq_fwd_bt2_f32(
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
    .shared .f32 smem_h[256];
    .shared .f32 smem_red[3072];
    .reg .pred %p<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<38>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // ks in 0..3 (Phase A), b_local in 0..1 (Phase B)
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 1;            // b_base = ctaid.x * 2
    add.u32 %r4, %r3, %r1;          // b = b_base + tid.y
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GF2_DONE;

    setp.ge.u32 %p7, %r1, 2;
    setp.ge.u64 %p0, %rd1, %rd3;
    or.pred %p0, %p0, %p7;          // %p0 = inactive in Phase B

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4

    mov.u64 %rd10, smem_h;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd11, %rd25, %rd9;
    add.u64 %rd11, %rd10, %rd11;
    add.u64 %rd11, %rd11, %rd12;    // &smem_h[b_local * h + j]

    mov.f32 %f1, 0f00000000;
    @%p0 bra GF2_H0_SET;
    ld.param.u64 %rd26, [p_h0];
    setp.eq.u64 %p2, %rd26, 0;
    @%p2 bra GF2_H0_SET;
    add.u64 %rd26, %rd26, %rd8;
    ld.global.f32 %f1, [%rd26];
GF2_H0_SET:
    @%p7 bra GF2_NO_H0_SMEM;
    st.shared.f32 [%rd11], %f1;
GF2_NO_H0_SMEM:
    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;
    @%p0 bra GF2_NO_H0_SAVE;
    @%p3 bra GF2_NO_H0_SAVE;
    ld.param.u64 %rd26, [p_all_h];
    add.u64 %rd26, %rd26, %rd8;
    st.global.f32 [%rd26], %f1;
GF2_NO_H0_SAVE:
    bar.sync 0;

    // Preload packed biases [br_sum, bz_sum, bi_n, bh_n]
    ld.param.u64 %rd26, [p_biases];
    add.u64 %rd26, %rd26, %rd12;
    ld.global.nc.f32 %f2, [%rd26];  // br_sum
    add.u64 %rd26, %rd26, %rd9;
    ld.global.nc.f32 %f3, [%rd26];  // bz_sum
    add.u64 %rd26, %rd26, %rd9;
    ld.global.nc.f32 %f4, [%rd26];  // bi_n
    add.u64 %rd26, %rd26, %rd9;
    ld.global.nc.f32 %f5, [%rd26];  // bh_n

    // Precompute strides and w_hh_t [h, 3h] starts
    mul.lo.u64 %rd13, %rd9, 3;      // w_row_stride = 3 * h_bytes
    shl.b64 %rd14, %rd13, 2;        // 12 * h_bytes (step k -> k+4)
    shl.b64 %rd29, %rd13, 3;        // 24 * h_bytes (step k -> k+8)
    shl.b64 %rd30, %rd13, 1;        // 6 * h_bytes (stride_ks in smem_red)

    mul.lo.u64 %rd26, %rd25, %rd13; // ks * 3 * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;    // gate r start
    add.u64 %rd16, %rd15, %rd9;     // gate z start
    add.u64 %rd17, %rd16, %rd9;     // gate n start

    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd30; // ks * 6 * h_bytes
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase A write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase B read base

    mov.f32 %f30, 0fC2A00000;       // -80.0
    mov.f32 %f31, 0f42A00000;       // +80.0
    mov.f32 %f32, 0fC2200000;       // -40.0
    mov.f32 %f33, 0f42200000;       // +40.0
    mov.f32 %f34, 0f3FB8AA3B;       // log2(e)
    mov.f32 %f35, 0f3F800000;       // 1.0

    ld.param.u32 %r6, [p_dir];
    mov.u64 %rd20, 0;
GF2_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra GF2_FINISH;

    // ---- Phase A: 2x-unrolled K-split dot (6 L2 loads in flight) ----
    mov.f32 %f6, 0f00000000;        // r0
    mov.f32 %f7, 0f00000000;        // r1
    mov.f32 %f8, 0f00000000;        // z0
    mov.f32 %f9, 0f00000000;        // z1
    mov.f32 %f10, 0f00000000;       // n0
    mov.f32 %f11, 0f00000000;       // n1

    cvt.u64.u32 %rd21, %r1;         // k = ks
    mov.u64 %rd22, %rd15;           // wr_ptr
    mov.u64 %rd23, %rd16;           // wz_ptr
    mov.u64 %rd24, %rd17;           // wn_ptr
GF2_DOT2:
    add.u64 %rd25, %rd21, 4;
    setp.ge.u64 %p5, %rd25, %rd5;
    @%p5 bra GF2_DOT1;

    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd10, %rd25;    // &smem_h[0 * h + k]
    add.u64 %rd26, %rd25, %rd9;     // &smem_h[1 * h + k]
    ld.shared.f32 %f12, [%rd25];    // h0_a
    ld.shared.f32 %f13, [%rd26];    // h1_a
    ld.shared.f32 %f14, [%rd25+16]; // h0_b
    ld.shared.f32 %f15, [%rd26+16]; // h1_b

    // Issue all 6 global loads back-to-back into 6 distinct registers
    add.u64 %rd27, %rd22, %rd14;
    add.u64 %rd28, %rd23, %rd14;
    add.u64 %rd31, %rd24, %rd14;
    ld.global.nc.f32 %f16, [%rd22]; // wr_a
    ld.global.nc.f32 %f17, [%rd23]; // wz_a
    ld.global.nc.f32 %f18, [%rd24]; // wn_a
    ld.global.nc.f32 %f19, [%rd27]; // wr_b
    ld.global.nc.f32 %f20, [%rd28]; // wz_b
    ld.global.nc.f32 %f21, [%rd31]; // wn_b

    fma.rn.f32 %f6, %f12, %f16, %f6;
    fma.rn.f32 %f7, %f13, %f16, %f7;
    fma.rn.f32 %f8, %f12, %f17, %f8;
    fma.rn.f32 %f9, %f13, %f17, %f9;
    fma.rn.f32 %f10, %f12, %f18, %f10;
    fma.rn.f32 %f11, %f13, %f18, %f11;

    fma.rn.f32 %f6, %f14, %f19, %f6;
    fma.rn.f32 %f7, %f15, %f19, %f7;
    fma.rn.f32 %f8, %f14, %f20, %f8;
    fma.rn.f32 %f9, %f15, %f20, %f9;
    fma.rn.f32 %f10, %f14, %f21, %f10;
    fma.rn.f32 %f11, %f15, %f21, %f11;

    add.u64 %rd22, %rd22, %rd29;
    add.u64 %rd23, %rd23, %rd29;
    add.u64 %rd24, %rd24, %rd29;
    add.u64 %rd21, %rd21, 8;
    bra GF2_DOT2;

GF2_DOT1:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra GF2_DOT_END;
    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd10, %rd25;
    ld.shared.f32 %f12, [%rd25];
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f13, [%rd26];
    ld.global.nc.f32 %f16, [%rd22];
    ld.global.nc.f32 %f17, [%rd23];
    ld.global.nc.f32 %f18, [%rd24];
    fma.rn.f32 %f6, %f12, %f16, %f6;
    fma.rn.f32 %f7, %f13, %f16, %f7;
    fma.rn.f32 %f8, %f12, %f17, %f8;
    fma.rn.f32 %f9, %f13, %f17, %f9;
    fma.rn.f32 %f10, %f12, %f18, %f10;
    fma.rn.f32 %f11, %f13, %f18, %f11;
GF2_DOT_END:

    // Store 6 partial sums to smem_red[ks, b_local, gate, j]
    mov.u64 %rd25, %rd18;
    st.shared.f32 [%rd25], %f6;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f8;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f10;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f7;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f9;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f11;
    bar.sync 0;

    // ---- Phase B: Reduce 4 K-slices & apply GRU gates for b_local in 0..1 ----
    @%p0 bra GF2_NEXT;

    mov.u64 %rd25, %rd19;           // ks = 0
    ld.shared.f32 %f6, [%rd25];     // gh_r
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f7, [%rd26];     // gh_z
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f8, [%rd26];     // gh_n

    add.u64 %rd25, %rd25, %rd30;    // ks = 1
    ld.shared.f32 %f18, [%rd25];
    add.f32 %f6, %f6, %f18;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f7, %f7, %f18;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f8, %f8, %f18;

    add.u64 %rd25, %rd25, %rd30;    // ks = 2
    ld.shared.f32 %f18, [%rd25];
    add.f32 %f6, %f6, %f18;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f7, %f7, %f18;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f8, %f8, %f18;

    add.u64 %rd25, %rd25, %rd30;    // ks = 3
    ld.shared.f32 %f18, [%rd25];
    add.f32 %f6, %f6, %f18;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f7, %f7, %f18;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f8, %f8, %f18;

    setp.eq.u32 %p4, %r6, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p4;

    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;
    mul.lo.u64 %rd23, %rd5, 3;
    mul.lo.u64 %rd23, %rd22, %rd23;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_gi_all];
    add.u64 %rd24, %rd24, %rd23;

    // r = sigmoid(gi_r + gh_r + br_sum)
    ld.global.f32 %f23, [%rd24];
    add.f32 %f23, %f23, %f6;
    add.f32 %f23, %f23, %f2;
    neg.f32 %f23, %f23;
    max.f32 %f23, %f23, %f30;
    min.f32 %f23, %f23, %f31;
    mul.f32 %f23, %f23, %f34;
    ex2.approx.f32 %f23, %f23;
    add.f32 %f23, %f35, %f23;
    div.rn.f32 %f26, %f35, %f23;    // r

    // z = sigmoid(gi_z + gh_z + bz_sum)
    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f23, [%rd24];
    add.f32 %f23, %f23, %f7;
    add.f32 %f23, %f23, %f3;
    neg.f32 %f23, %f23;
    max.f32 %f23, %f23, %f30;
    min.f32 %f23, %f23, %f31;
    mul.f32 %f23, %f23, %f34;
    ex2.approx.f32 %f23, %f23;
    add.f32 %f23, %f35, %f23;
    div.rn.f32 %f27, %f35, %f23;    // z

    // ghn = gh_n + bh_n; n = tanh(gi_n + bi_n + r * ghn)
    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f23, [%rd24];
    add.f32 %f28, %f8, %f5;         // ghn
    add.f32 %f23, %f23, %f4;
    fma.rn.f32 %f23, %f26, %f28, %f23;
    add.f32 %f24, %f23, %f23;
    max.f32 %f24, %f24, %f32;
    min.f32 %f24, %f24, %f33;
    mul.f32 %f24, %f24, %f34;
    ex2.approx.f32 %f24, %f24;
    sub.f32 %f25, %f24, %f35;
    add.f32 %f36, %f24, %f35;
    div.rn.f32 %f29, %f25, %f36;    // n

    sub.f32 %f36, %f35, %f27;
    mul.f32 %f37, %f36, %f29;
    fma.rn.f32 %f1, %f27, %f1, %f37;

    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd24, [p_layer_out];
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;
    st.shared.f32 [%rd11], %f1;

    @%p3 bra GF2_NEXT;
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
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

GF2_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra GF2_STEP;

GF2_FINISH:
    @%p0 bra GF2_DONE;
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra GF2_DONE;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
GF2_DONE:
    ret;
}

// ============================================================================
// GRU Backward (`B_TILE=2, K_SPLIT=4`, 4x G-unroll, 4 loads in flight, 7 KB smem)
// ============================================================================
.visible .entry ochre_gru_seq_bwd_bt2_f32(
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
    .shared .f32 smem_dgh[768];
    .shared .f32 smem_red[1024];
    .reg .pred %p<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<30>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r0, 1;
    add.u32 %r4, %r3, %r1;
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GB2_DONE;

    setp.ge.u32 %p7, %r1, 2;
    setp.ge.u64 %p0, %rd1, %rd3;
    or.pred %p0, %p0, %p7;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    mul.lo.u64 %rd10, %rd5, 3;      // h3 = 3 * h
    mul.lo.u64 %rd11, %rd9, 3;      // h3_bytes = 3 * h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes

    mov.u64 %rd13, smem_dgh;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd11;
    add.u64 %rd14, %rd13, %rd26;
    add.u64 %rd14, %rd14, %rd12;    // &smem_dgh[b_local * 3h + j]

    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd15, [p_dh_next_io];
    setp.eq.u64 %p2, %rd15, 0;
    @%p0 bra GB2_INIT_DONE;
    @%p2 bra GB2_INIT_DONE;
    add.u64 %rd15, %rd15, %rd8;
    ld.global.f32 %f1, [%rd15];
GB2_INIT_DONE:

    shl.b64 %rd16, %rd9, 2;         // 4 * h_bytes
    shl.b64 %rd29, %rd9, 4;         // 16 * h_bytes
    shl.b64 %rd30, %rd9, 1;         // 2 * h_bytes (stride_ks in smem_red)
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd17, [p_w_hh];
    add.u64 %rd17, %rd17, %rd26;
    add.u64 %rd17, %rd17, %rd12;

    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd30; // ks * 2 * h_bytes
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase B write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase C read base

    ld.param.u32 %r5, [p_dir];
    mov.f32 %f8, 0f3F800000;
    mov.u64 %rd20, %rd4;
GB2_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra GB2_FINISH;
    sub.u64 %rd20, %rd20, 1;

    @%p0 bra GB2_OOB_A;

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p3;

    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;
    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd26, [p_d_out];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f2, [%rd26];
    add.f32 %f2, %f2, %f1;

    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;

    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f3, [%rd24];
    ld.param.u64 %rd24, [p_r_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f4, [%rd24];
    ld.param.u64 %rd24, [p_z_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f5, [%rd24];
    ld.param.u64 %rd24, [p_n_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f6, [%rd24];
    ld.param.u64 %rd24, [p_ghn_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f7, [%rd24];

    sub.f32 %f9, %f8, %f5;
    mul.f32 %f10, %f2, %f9;
    sub.f32 %f11, %f3, %f6;
    mul.f32 %f11, %f2, %f11;
    mul.f32 %f12, %f6, %f6;
    sub.f32 %f12, %f8, %f12;
    mul.f32 %f13, %f10, %f12;
    mul.f32 %f14, %f13, %f7;
    mul.f32 %f15, %f11, %f5;
    mul.f32 %f15, %f15, %f9;
    sub.f32 %f16, %f8, %f4;
    mul.f32 %f16, %f4, %f16;
    mul.f32 %f16, %f14, %f16;
    mul.f32 %f17, %f13, %f4;
    mul.f32 %f1, %f2, %f5;

    mul.lo.u64 %rd24, %rd22, %rd10;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_dgi_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f13;

    mul.lo.u64 %rd24, %rd20, %rd3;
    add.u64 %rd24, %rd24, %rd1;
    mul.lo.u64 %rd24, %rd24, %rd10;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_dgh_steps];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f17;

    st.shared.f32 [%rd14], %f16;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f17;
    bra GB2_AFTER_A;

GB2_OOB_A:
    @%p7 bra GB2_AFTER_A;
    mov.f32 %f16, 0f00000000;
    st.shared.f32 [%rd14], %f16;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f16;

GB2_AFTER_A:
    bar.sync 0;

    // ---- Phase B: 4x-unrolled G-split dot (4 L2 loads in flight) ----
    mov.f32 %f18, 0f00000000;       // a0
    mov.f32 %f19, 0f00000000;       // a1
    cvt.u64.u32 %rd21, %r1;         // g = ks
    mov.u64 %rd22, %rd17;
GB2_DOT4:
    add.u64 %rd23, %rd21, 12;
    setp.ge.u64 %p4, %rd23, %rd10;
    @%p4 bra GB2_DOT1;

    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd13, %rd24;
    add.u64 %rd25, %rd24, %rd11;
    ld.shared.f32 %f20, [%rd24];
    ld.shared.f32 %f21, [%rd25];
    ld.shared.f32 %f22, [%rd24+16];
    ld.shared.f32 %f23, [%rd25+16];
    ld.shared.f32 %f24, [%rd24+32];
    ld.shared.f32 %f25, [%rd25+32];
    ld.shared.f32 %f26, [%rd24+48];
    ld.shared.f32 %f27, [%rd25+48];

    add.u64 %rd26, %rd22, %rd16;
    add.u64 %rd27, %rd26, %rd16;
    add.u64 %rd28, %rd27, %rd16;
    ld.global.nc.f32 %f9, [%rd22];
    ld.global.nc.f32 %f10, [%rd26];
    ld.global.nc.f32 %f11, [%rd27];
    ld.global.nc.f32 %f12, [%rd28];

    fma.rn.f32 %f18, %f20, %f9, %f18;
    fma.rn.f32 %f19, %f21, %f9, %f19;
    fma.rn.f32 %f18, %f22, %f10, %f18;
    fma.rn.f32 %f19, %f23, %f10, %f19;
    fma.rn.f32 %f18, %f24, %f11, %f18;
    fma.rn.f32 %f19, %f25, %f11, %f19;
    fma.rn.f32 %f18, %f26, %f12, %f18;
    fma.rn.f32 %f19, %f27, %f12, %f19;

    add.u64 %rd22, %rd22, %rd29;
    add.u64 %rd21, %rd21, 16;
    bra GB2_DOT4;

GB2_DOT1:
    setp.ge.u64 %p4, %rd21, %rd10;
    @%p4 bra GB2_DOT_END;
    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd13, %rd24;
    ld.shared.f32 %f20, [%rd24];
    add.u64 %rd25, %rd24, %rd11;
    ld.shared.f32 %f21, [%rd25];
    ld.global.nc.f32 %f9, [%rd22];
    fma.rn.f32 %f18, %f20, %f9, %f18;
    fma.rn.f32 %f19, %f21, %f9, %f19;
    add.u64 %rd22, %rd22, %rd16;
    add.u64 %rd21, %rd21, 4;
    bra GB2_DOT1;
GB2_DOT_END:

    st.shared.f32 [%rd18], %f18;
    add.u64 %rd23, %rd18, %rd9;
    st.shared.f32 [%rd23], %f19;
    bar.sync 0;

    @%p0 bra GB2_STEP;
    mov.u64 %rd23, %rd19;
    ld.shared.f32 %f20, [%rd23];
    add.u64 %rd23, %rd23, %rd30;
    ld.shared.f32 %f21, [%rd23];
    add.u64 %rd23, %rd23, %rd30;
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd30;
    ld.shared.f32 %f23, [%rd23];
    add.f32 %f20, %f20, %f21;
    add.f32 %f22, %f22, %f23;
    add.f32 %f20, %f20, %f22;
    add.f32 %f1, %f1, %f20;
    bra GB2_STEP;

GB2_FINISH:
    @%p0 bra GB2_DONE;
    @%p2 bra GB2_DONE;
    st.global.f32 [%rd15], %f1;
GB2_DONE:
    ret;
}

// ============================================================================
// LSTM Forward (`B_TILE=2, K_SPLIT=4`, 2x K-unroll, 8 loads in flight, 17 KB smem)
// ============================================================================
.visible .entry ochre_lstm_seq_fwd_bt2_f32(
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
    .shared .f32 smem_h[256];
    .shared .f32 smem_red[4096];
    .reg .pred %p<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<44>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r0, 1;
    add.u32 %r4, %r3, %r1;
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LF2_DONE;

    setp.ge.u32 %p7, %r1, 2;
    setp.ge.u64 %p0, %rd1, %rd3;
    or.pred %p0, %p0, %p7;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    shl.b64 %rd12, %rd2, 2;         // j_bytes

    mov.u64 %rd10, smem_h;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd11, %rd25, %rd9;
    add.u64 %rd11, %rd10, %rd11;
    add.u64 %rd11, %rd11, %rd12;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    @%p0 bra LF2_INIT_STORE;
    ld.param.u64 %rd26, [p_h0];
    setp.eq.u64 %p2, %rd26, 0;
    @%p2 bra LF2_C0_CHK;
    add.u64 %rd26, %rd26, %rd8;
    ld.global.f32 %f1, [%rd26];
LF2_C0_CHK:
    ld.param.u64 %rd26, [p_c0];
    setp.eq.u64 %p2, %rd26, 0;
    @%p2 bra LF2_INIT_STORE;
    add.u64 %rd26, %rd26, %rd8;
    ld.global.f32 %f2, [%rd26];
LF2_INIT_STORE:
    @%p7 bra LF2_NO_H0_SMEM;
    st.shared.f32 [%rd11], %f1;
LF2_NO_H0_SMEM:
    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;
    @%p0 bra LF2_NO_INIT_SAVE;
    @%p3 bra LF2_NO_INIT_SAVE;
    ld.param.u64 %rd26, [p_all_h];
    add.u64 %rd26, %rd26, %rd8;
    st.global.f32 [%rd26], %f1;
    ld.param.u64 %rd26, [p_all_c];
    add.u64 %rd26, %rd26, %rd8;
    st.global.f32 [%rd26], %f2;
LF2_NO_INIT_SAVE:
    bar.sync 0;

    // Preload biases [bi, bf, bg, bo]
    ld.param.u64 %rd26, [p_b_total];
    add.u64 %rd26, %rd26, %rd12;
    ld.global.nc.f32 %f3, [%rd26];
    add.u64 %rd26, %rd26, %rd9;
    ld.global.nc.f32 %f4, [%rd26];
    add.u64 %rd26, %rd26, %rd9;
    ld.global.nc.f32 %f5, [%rd26];
    add.u64 %rd26, %rd26, %rd9;
    ld.global.nc.f32 %f6, [%rd26];

    shl.b64 %rd13, %rd9, 2;         // w_row_stride = 4 * h_bytes
    shl.b64 %rd14, %rd13, 2;        // 16 * h_bytes (step k -> k+4)
    shl.b64 %rd30, %rd13, 3;        // 32 * h_bytes (step k -> k+8)
    shl.b64 %rd31, %rd13, 1;        // 8 * h_bytes (stride_ks in smem_red)

    mul.lo.u64 %rd26, %rd25, %rd13; // ks * 4 * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;    // gate i
    add.u64 %rd16, %rd15, %rd9;     // gate f
    add.u64 %rd17, %rd16, %rd9;     // gate g
    add.u64 %rd29, %rd17, %rd9;     // gate o

    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd31; // ks * 8 * h_bytes
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase A write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase B read base

    mov.f32 %f36, 0fC2A00000;
    mov.f32 %f37, 0f42A00000;
    mov.f32 %f38, 0fC2200000;
    mov.f32 %f39, 0f42200000;
    mov.f32 %f40, 0f3FB8AA3B;
    mov.f32 %f41, 0f3F800000;

    ld.param.u32 %r6, [p_dir];
    mov.u64 %rd20, 0;
LF2_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra LF2_FINISH;

    // ---- Phase A: 2x-unrolled K-split dot (8 L2 loads in flight) ----
    mov.f32 %f7, 0f00000000;        // i0
    mov.f32 %f8, 0f00000000;        // i1
    mov.f32 %f9, 0f00000000;        // f0
    mov.f32 %f10, 0f00000000;       // f1
    mov.f32 %f11, 0f00000000;       // g0
    mov.f32 %f12, 0f00000000;       // g1
    mov.f32 %f13, 0f00000000;       // o0
    mov.f32 %f14, 0f00000000;       // o1

    cvt.u64.u32 %rd21, %r1;         // k = ks
    mov.u64 %rd22, %rd15;
    mov.u64 %rd23, %rd16;
    mov.u64 %rd24, %rd17;
    mov.u64 %rd32, %rd29;
LF2_DOT2:
    add.u64 %rd25, %rd21, 4;
    setp.ge.u64 %p5, %rd25, %rd5;
    @%p5 bra LF2_DOT1;

    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd10, %rd25;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f15, [%rd25];    // h0_a
    ld.shared.f32 %f16, [%rd26];    // h1_a
    ld.shared.f32 %f17, [%rd25+16]; // h0_b
    ld.shared.f32 %f18, [%rd26+16]; // h1_b

    // Issue all 8 global loads back-to-back into 8 distinct registers
    add.u64 %rd27, %rd22, %rd14;
    add.u64 %rd28, %rd23, %rd14;
    add.u64 %rd33, %rd24, %rd14;
    add.u64 %rd34, %rd32, %rd14;
    ld.global.nc.f32 %f19, [%rd22]; // wi_a
    ld.global.nc.f32 %f20, [%rd23]; // wf_a
    ld.global.nc.f32 %f21, [%rd24]; // wg_a
    ld.global.nc.f32 %f22, [%rd32]; // wo_a
    ld.global.nc.f32 %f23, [%rd27]; // wi_b
    ld.global.nc.f32 %f24, [%rd28]; // wf_b
    ld.global.nc.f32 %f25, [%rd33]; // wg_b
    ld.global.nc.f32 %f26, [%rd34]; // wo_b

    fma.rn.f32 %f7, %f15, %f19, %f7;
    fma.rn.f32 %f8, %f16, %f19, %f8;
    fma.rn.f32 %f9, %f15, %f20, %f9;
    fma.rn.f32 %f10, %f16, %f20, %f10;
    fma.rn.f32 %f11, %f15, %f21, %f11;
    fma.rn.f32 %f12, %f16, %f21, %f12;
    fma.rn.f32 %f13, %f15, %f22, %f13;
    fma.rn.f32 %f14, %f16, %f22, %f14;

    fma.rn.f32 %f7, %f17, %f23, %f7;
    fma.rn.f32 %f8, %f18, %f23, %f8;
    fma.rn.f32 %f9, %f17, %f24, %f9;
    fma.rn.f32 %f10, %f18, %f24, %f10;
    fma.rn.f32 %f11, %f17, %f25, %f11;
    fma.rn.f32 %f12, %f18, %f25, %f12;
    fma.rn.f32 %f13, %f17, %f26, %f13;
    fma.rn.f32 %f14, %f18, %f26, %f14;

    add.u64 %rd22, %rd22, %rd30;
    add.u64 %rd23, %rd23, %rd30;
    add.u64 %rd24, %rd24, %rd30;
    add.u64 %rd32, %rd32, %rd30;
    add.u64 %rd21, %rd21, 8;
    bra LF2_DOT2;

LF2_DOT1:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra LF2_DOT_END;
    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd10, %rd25;
    ld.shared.f32 %f15, [%rd25];
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f16, [%rd26];
    ld.global.nc.f32 %f19, [%rd22];
    ld.global.nc.f32 %f20, [%rd23];
    ld.global.nc.f32 %f21, [%rd24];
    ld.global.nc.f32 %f22, [%rd32];
    fma.rn.f32 %f7, %f15, %f19, %f7;
    fma.rn.f32 %f8, %f16, %f19, %f8;
    fma.rn.f32 %f9, %f15, %f20, %f9;
    fma.rn.f32 %f10, %f16, %f20, %f10;
    fma.rn.f32 %f11, %f15, %f21, %f11;
    fma.rn.f32 %f12, %f16, %f21, %f12;
    fma.rn.f32 %f13, %f15, %f22, %f13;
    fma.rn.f32 %f14, %f16, %f22, %f14;
LF2_DOT_END:

    // Store 8 partial sums to smem_red[ks, b_local, gate, j]
    mov.u64 %rd25, %rd18;
    st.shared.f32 [%rd25], %f7;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f9;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f11;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f13;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f8;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f10;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f12;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;
    bar.sync 0;

    // ---- Phase B: Reduce 4 K-slices & apply LSTM gates for b_local in 0..1 ----
    @%p0 bra LF2_NEXT;

    mov.u64 %rd25, %rd19;
    ld.shared.f32 %f7, [%rd25];     // gh_i
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f8, [%rd26];     // gh_f
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f9, [%rd26];     // gh_g
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f10, [%rd26];    // gh_o

    add.u64 %rd25, %rd25, %rd31;
    ld.shared.f32 %f23, [%rd25];
    add.f32 %f7, %f7, %f23;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f8, %f8, %f23;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f9, %f9, %f23;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f10, %f10, %f23;

    add.u64 %rd25, %rd25, %rd31;
    ld.shared.f32 %f23, [%rd25];
    add.f32 %f7, %f7, %f23;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f8, %f8, %f23;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f9, %f9, %f23;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f10, %f10, %f23;

    add.u64 %rd25, %rd25, %rd31;
    ld.shared.f32 %f23, [%rd25];
    add.f32 %f7, %f7, %f23;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f8, %f8, %f23;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f9, %f9, %f23;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f23, [%rd26];
    add.f32 %f10, %f10, %f23;

    setp.eq.u32 %p4, %r6, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p4;

    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;
    shl.b64 %rd23, %rd5, 2;
    mul.lo.u64 %rd23, %rd22, %rd23;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_gi_all];
    add.u64 %rd24, %rd24, %rd23;

    ld.global.f32 %f28, [%rd24];
    add.f32 %f28, %f28, %f7;
    add.f32 %f28, %f28, %f3;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f31, %f41, %f28;

    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f28, [%rd24];
    add.f32 %f28, %f28, %f8;
    add.f32 %f28, %f28, %f4;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f32, %f41, %f28;

    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f28, [%rd24];
    add.f32 %f28, %f28, %f9;
    add.f32 %f28, %f28, %f5;
    add.f32 %f29, %f28, %f28;
    max.f32 %f29, %f29, %f38;
    min.f32 %f29, %f29, %f39;
    mul.f32 %f29, %f29, %f40;
    ex2.approx.f32 %f29, %f29;
    sub.f32 %f30, %f29, %f41;
    add.f32 %f42, %f29, %f41;
    div.rn.f32 %f33, %f30, %f42;

    add.u64 %rd24, %rd24, %rd9;
    ld.global.f32 %f28, [%rd24];
    add.f32 %f28, %f28, %f10;
    add.f32 %f28, %f28, %f6;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f34, %f41, %f28;

    mul.f32 %f2, %f32, %f2;
    fma.rn.f32 %f2, %f31, %f33, %f2;
    add.f32 %f29, %f2, %f2;
    max.f32 %f29, %f29, %f38;
    min.f32 %f29, %f29, %f39;
    mul.f32 %f29, %f29, %f40;
    ex2.approx.f32 %f29, %f29;
    sub.f32 %f30, %f29, %f41;
    add.f32 %f42, %f29, %f41;
    div.rn.f32 %f35, %f30, %f42;
    mul.f32 %f1, %f34, %f35;

    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd24, [p_layer_out];
    add.u64 %rd24, %rd24, %rd25;
    st.global.f32 [%rd24], %f1;
    st.shared.f32 [%rd11], %f1;

    @%p3 bra LF2_NEXT;
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_i_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f31;
    ld.param.u64 %rd24, [p_f_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f32;
    ld.param.u64 %rd24, [p_g_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f33;
    ld.param.u64 %rd24, [p_o_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f34;
    ld.param.u64 %rd24, [p_tc_all];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f35;

    shl.b64 %rd25, %rd6, 2;
    add.u64 %rd23, %rd23, %rd25;
    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f1;
    ld.param.u64 %rd24, [p_all_c];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f2;

LF2_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra LF2_STEP;

LF2_FINISH:
    @%p0 bra LF2_DONE;
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF2_CN;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
LF2_CN:
    ld.param.u64 %rd25, [p_cn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF2_DONE;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f2;
LF2_DONE:
    ret;
}

// ============================================================================
// LSTM Backward (`B_TILE=2, K_SPLIT=4`, 4x G-unroll, 4 loads in flight, 8 KB smem)
// ============================================================================
.visible .entry ochre_lstm_seq_bwd_bt2_f32(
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
    .shared .f32 smem_dgh[1024];
    .shared .f32 smem_red[1024];
    .reg .pred %p<8>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<34>;
    .reg .f32 %f<30>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r0, 1;
    add.u32 %r4, %r3, %r1;
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LB2_DONE;

    setp.ge.u32 %p7, %r1, 2;
    setp.ge.u64 %p0, %rd1, %rd3;
    or.pred %p0, %p0, %p7;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    shl.b64 %rd10, %rd5, 2;         // h4 = 4 * h elements
    shl.b64 %rd11, %rd9, 2;         // h4_bytes = 4 * h_bytes
    shl.b64 %rd12, %rd2, 2;         // j_bytes

    mov.u64 %rd13, smem_dgh;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd11;
    add.u64 %rd14, %rd13, %rd26;
    add.u64 %rd14, %rd14, %rd12;

    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd15, [p_dh_next_io];
    setp.eq.u64 %p2, %rd15, 0;
    @%p0 bra LB2_DH_DONE;
    @%p2 bra LB2_DH_DONE;
    add.u64 %rd15, %rd15, %rd8;
    ld.global.f32 %f1, [%rd15];
LB2_DH_DONE:
    mov.f32 %f3, 0f00000000;
    ld.param.u64 %rd29, [p_dc_next_io];
    setp.eq.u64 %p5, %rd29, 0;
    @%p0 bra LB2_DC_DONE;
    @%p5 bra LB2_DC_DONE;
    add.u64 %rd29, %rd29, %rd8;
    ld.global.f32 %f3, [%rd29];
LB2_DC_DONE:

    shl.b64 %rd30, %rd9, 4;         // 16 * h_bytes
    shl.b64 %rd31, %rd9, 1;         // 2 * h_bytes (stride_ks in smem_red)
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd17, [p_w_hh];
    add.u64 %rd17, %rd17, %rd26;
    add.u64 %rd17, %rd17, %rd12;

    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd31; // ks * 2 * h_bytes
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase B write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase C read base

    ld.param.u32 %r5, [p_dir];
    mov.f32 %f10, 0f3F800000;
    mov.u64 %rd20, %rd4;
LB2_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra LB2_FINISH;
    sub.u64 %rd20, %rd20, 1;

    @%p0 bra LB2_OOB_A;

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p3;

    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;
    ld.param.u64 %rd23, [p_out_dim];
    ld.param.u64 %rd24, [p_dir_off];
    mul.lo.u64 %rd25, %rd22, %rd23;
    add.u64 %rd25, %rd25, %rd24;
    add.u64 %rd25, %rd25, %rd2;
    shl.b64 %rd25, %rd25, 2;
    ld.param.u64 %rd26, [p_d_out];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f2, [%rd26];
    add.f32 %f2, %f2, %f1;

    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;

    ld.param.u64 %rd24, [p_all_c];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f4, [%rd24];
    ld.param.u64 %rd24, [p_i_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f5, [%rd24];
    ld.param.u64 %rd24, [p_f_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f6, [%rd24];
    ld.param.u64 %rd24, [p_g_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f7, [%rd24];
    ld.param.u64 %rd24, [p_o_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f8, [%rd24];
    ld.param.u64 %rd24, [p_tc_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f9, [%rd24];

    mul.f32 %f11, %f2, %f9;
    mul.f32 %f12, %f9, %f9;
    sub.f32 %f12, %f10, %f12;
    mul.f32 %f12, %f8, %f12;
    fma.rn.f32 %f13, %f2, %f12, %f3;

    sub.f32 %f14, %f10, %f5;
    mul.f32 %f14, %f5, %f14;
    mul.f32 %f14, %f7, %f14;
    mul.f32 %f14, %f13, %f14;

    sub.f32 %f15, %f10, %f6;
    mul.f32 %f15, %f6, %f15;
    mul.f32 %f15, %f4, %f15;
    mul.f32 %f15, %f13, %f15;

    mul.f32 %f16, %f7, %f7;
    sub.f32 %f16, %f10, %f16;
    mul.f32 %f16, %f5, %f16;
    mul.f32 %f16, %f13, %f16;

    sub.f32 %f17, %f10, %f8;
    mul.f32 %f17, %f8, %f17;
    mul.f32 %f17, %f11, %f17;

    mul.f32 %f3, %f13, %f6;

    mul.lo.u64 %rd24, %rd22, %rd10;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_dg_all];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f17;

    mul.lo.u64 %rd24, %rd20, %rd3;
    add.u64 %rd24, %rd24, %rd1;
    mul.lo.u64 %rd24, %rd24, %rd10;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd25, [p_dg_steps];
    add.u64 %rd25, %rd25, %rd24;
    st.global.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.global.f32 [%rd25], %f17;

    st.shared.f32 [%rd14], %f14;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f17;
    bra LB2_AFTER_A;

LB2_OOB_A:
    @%p7 bra LB2_AFTER_A;
    mov.f32 %f14, 0f00000000;
    st.shared.f32 [%rd14], %f14;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;

LB2_AFTER_A:
    bar.sync 0;

    // ---- Phase B: 4x-unrolled G-split dot (4 L2 loads in flight) ----
    mov.f32 %f18, 0f00000000;       // a0
    mov.f32 %f19, 0f00000000;       // a1
    cvt.u64.u32 %rd21, %r1;         // g = ks
    mov.u64 %rd22, %rd17;
LB2_DOT4:
    add.u64 %rd23, %rd21, 12;
    setp.ge.u64 %p4, %rd23, %rd10;
    @%p4 bra LB2_DOT1;

    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd13, %rd24;
    add.u64 %rd25, %rd24, %rd11;
    ld.shared.f32 %f20, [%rd24];
    ld.shared.f32 %f21, [%rd25];
    ld.shared.f32 %f22, [%rd24+16];
    ld.shared.f32 %f23, [%rd25+16];
    ld.shared.f32 %f24, [%rd24+32];
    ld.shared.f32 %f25, [%rd25+32];
    ld.shared.f32 %f26, [%rd24+48];
    ld.shared.f32 %f27, [%rd25+48];

    add.u64 %rd26, %rd22, %rd11;
    add.u64 %rd27, %rd26, %rd11;
    add.u64 %rd28, %rd27, %rd11;
    ld.global.nc.f32 %f11, [%rd22];
    ld.global.nc.f32 %f12, [%rd26];
    ld.global.nc.f32 %f13, [%rd27];
    ld.global.nc.f32 %f14, [%rd28];

    fma.rn.f32 %f18, %f20, %f11, %f18;
    fma.rn.f32 %f19, %f21, %f11, %f19;
    fma.rn.f32 %f18, %f22, %f12, %f18;
    fma.rn.f32 %f19, %f23, %f12, %f19;
    fma.rn.f32 %f18, %f24, %f13, %f18;
    fma.rn.f32 %f19, %f25, %f13, %f19;
    fma.rn.f32 %f18, %f26, %f14, %f18;
    fma.rn.f32 %f19, %f27, %f14, %f19;

    add.u64 %rd22, %rd22, %rd30;
    add.u64 %rd21, %rd21, 16;
    bra LB2_DOT4;

LB2_DOT1:
    setp.ge.u64 %p4, %rd21, %rd10;
    @%p4 bra LB2_DOT_END;
    shl.b64 %rd24, %rd21, 2;
    add.u64 %rd24, %rd13, %rd24;
    ld.shared.f32 %f20, [%rd24];
    add.u64 %rd25, %rd24, %rd11;
    ld.shared.f32 %f21, [%rd25];
    ld.global.nc.f32 %f11, [%rd22];
    fma.rn.f32 %f18, %f20, %f11, %f18;
    fma.rn.f32 %f19, %f21, %f11, %f19;
    add.u64 %rd22, %rd22, %rd11;
    add.u64 %rd21, %rd21, 4;
    bra LB2_DOT1;
LB2_DOT_END:

    st.shared.f32 [%rd18], %f18;
    add.u64 %rd23, %rd18, %rd9;
    st.shared.f32 [%rd23], %f19;
    bar.sync 0;

    @%p0 bra LB2_STEP;
    mov.u64 %rd23, %rd19;
    ld.shared.f32 %f20, [%rd23];
    add.u64 %rd23, %rd23, %rd31;
    ld.shared.f32 %f21, [%rd23];
    add.u64 %rd23, %rd23, %rd31;
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd31;
    ld.shared.f32 %f23, [%rd23];
    add.f32 %f20, %f20, %f21;
    add.f32 %f22, %f22, %f23;
    add.f32 %f1, %f20, %f22;
    bra LB2_STEP;

LB2_FINISH:
    @%p0 bra LB2_DONE;
    @%p2 bra LB2_WR_DC;
    st.global.f32 [%rd15], %f1;
LB2_WR_DC:
    @%p5 bra LB2_DONE;
    st.global.f32 [%rd29], %f3;
LB2_DONE:
    ret;
}
"#;

fn combined_rnn_ptx() -> String {
    let mut s =
        String::with_capacity(OCHRE_RNN_BT2_PTX.len() + OCHRE_RNN_BT8_PTX_ENTRIES.len() + 2);
    s.push_str(OCHRE_RNN_BT2_PTX);
    s.push('\n');
    s.push_str(OCHRE_RNN_BT8_PTX_ENTRIES);
    s
}

fn load_funcs_raw(
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
) -> Option<RnnBt2Funcs> {
    let ptx_c = CString::new(combined_rnn_ptx()).ok()?;
    let mut module: CuModulePtr = std::ptr::null_mut();
    // SAFETY: `ptx_c` is null-terminated PTX source and the CUDA context is bound by caller.
    let rc = unsafe { cu_module_load_data(&mut module, ptx_c.as_ptr().cast()) };
    if rc != CUDA_SUCCESS || module.is_null() {
        return None;
    }
    let get_fn = |name: &str| -> Option<CuFuncPtr> {
        let cname = CString::new(name).ok()?;
        let mut func: CuFuncPtr = std::ptr::null_mut();
        // SAFETY: `module` is a valid loaded CUmodule on the active CUDA context.
        let frc = unsafe { cu_module_get_function(&mut func, module, cname.as_ptr()) };
        if frc == CUDA_SUCCESS && !func.is_null() {
            Some(func)
        } else {
            None
        }
    };
    Some(RnnBt2Funcs {
        _module: module,
        rnn_fwd: get_fn("ochre_rnn_seq_fwd_bt2_f32")?,
        rnn_bwd: get_fn("ochre_rnn_seq_bwd_bt2_f32")?,
        gru_fwd: get_fn("ochre_gru_seq_fwd_bt2_f32")?,
        gru_bwd: get_fn("ochre_gru_seq_bwd_bt2_f32")?,
        lstm_fwd: get_fn("ochre_lstm_seq_fwd_bt2_f32")?,
        lstm_bwd: get_fn("ochre_lstm_seq_bwd_bt2_f32")?,
        gru_fwd_bt8: get_fn("ochre_gru_seq_fwd_bt8_f32")?,
        gru_bwd_bt8: get_fn("ochre_gru_seq_bwd_bt8_f32")?,
        lstm_fwd_bt8: get_fn("ochre_lstm_seq_fwd_bt8_f32")?,
        lstm_bwd_bt8: get_fn("ochre_lstm_seq_bwd_bt8_f32")?,
    })
}

/// Eagerly compiles and caches `OCHRE_RNN_BT2_PTX` + `OCHRE_RNN_BT8_PTX_ENTRIES` on the currently
/// bound CUDA context so the first `RNN`/`GRU`/`LSTM` call incurs zero JIT compilation overhead.
pub(crate) fn preload_for_ctx(
    ctx_key: usize,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
) {
    let cache = RNN_BT2_MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut map) = cache.lock() {
        map.entry(ctx_key)
            .or_insert_with(|| load_funcs_raw(cu_module_load_data, cu_module_get_function));
    }
}

fn get_or_load_funcs(sess: &CudaVramSession<'_>) -> Option<RnnBt2Funcs> {
    let ctx_key = sess.gpu_ctx_key();
    let cache = RNN_BT2_MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().ok()?;
    if let Some(entry) = map.get(&ctx_key) {
        return *entry;
    }
    let loaded = (|| -> Option<RnnBt2Funcs> {
        let full_ptx = combined_rnn_ptx();
        let module = sess.load_ptx_module(&full_ptx)?;
        Some(RnnBt2Funcs {
            _module: module,
            rnn_fwd: sess.get_ptx_function(module, "ochre_rnn_seq_fwd_bt2_f32")?,
            rnn_bwd: sess.get_ptx_function(module, "ochre_rnn_seq_bwd_bt2_f32")?,
            gru_fwd: sess.get_ptx_function(module, "ochre_gru_seq_fwd_bt2_f32")?,
            gru_bwd: sess.get_ptx_function(module, "ochre_gru_seq_bwd_bt2_f32")?,
            lstm_fwd: sess.get_ptx_function(module, "ochre_lstm_seq_fwd_bt2_f32")?,
            lstm_bwd: sess.get_ptx_function(module, "ochre_lstm_seq_bwd_bt2_f32")?,
            gru_fwd_bt8: sess.get_ptx_function(module, "ochre_gru_seq_fwd_bt8_f32")?,
            gru_bwd_bt8: sess.get_ptx_function(module, "ochre_gru_seq_bwd_bt8_f32")?,
            lstm_fwd_bt8: sess.get_ptx_function(module, "ochre_lstm_seq_fwd_bt8_f32")?,
            lstm_bwd_bt8: sess.get_ptx_function(module, "ochre_lstm_seq_bwd_bt8_f32")?,
        })
    })();
    map.insert(ctx_key, loaded);
    loaded
}

#[inline]
pub(crate) fn can_use_rnn_bt2(batch: usize, h: usize) -> bool {
    batch >= RNN_BT2_MIN_BATCH && h > 0 && h <= RNN_BT2_MAX_H
}

/// Attempts to launch `ochre_rnn_seq_fwd_bt2_f32` (`B_TILE=2, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_rnn_seq_fwd_bt2(
    sess: &CudaVramSession<'_>,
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
) -> OchreResult<bool> {
    if !can_use_rnn_bt2(batch, h) {
        return Ok(false);
    }
    let Some(funcs) = get_or_load_funcs(sess) else {
        return Ok(false);
    };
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
    let grid_x = batch.div_ceil(2) as u32;
    sess.launch_ptx_2d(funcs.rnn_fwd, grid_x, h as u32, 4, &mut params)?;
    Ok(true)
}

/// Attempts to launch `ochre_rnn_seq_bwd_bt2_f32` (`B_TILE=2, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_rnn_seq_bwd_bt2(
    sess: &CudaVramSession<'_>,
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
) -> OchreResult<bool> {
    if !can_use_rnn_bt2(batch, h) {
        return Ok(false);
    }
    let Some(funcs) = get_or_load_funcs(sess) else {
        return Ok(false);
    };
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
    let grid_x = batch.div_ceil(2) as u32;
    sess.launch_ptx_2d(funcs.rnn_bwd, grid_x, h as u32, 4, &mut params)?;
    Ok(true)
}

/// Attempts to launch `ochre_gru_seq_fwd_bt2_f32` (`B_TILE=2, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_gru_seq_fwd_bt2(
    sess: &CudaVramSession<'_>,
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
) -> OchreResult<bool> {
    if !can_use_rnn_bt2(batch, h) {
        return Ok(false);
    }
    let Some(funcs) = get_or_load_funcs(sess) else {
        return Ok(false);
    };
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
    if batch >= RNN_BT8_MIN_BATCH {
        let grid_x = batch.div_ceil(8) as u32;
        sess.launch_ptx_2d(funcs.gru_fwd_bt8, grid_x, h as u32, 3, &mut params)?;
    } else {
        let grid_x = batch.div_ceil(2) as u32;
        sess.launch_ptx_2d(funcs.gru_fwd, grid_x, h as u32, 4, &mut params)?;
    }
    Ok(true)
}

/// Attempts to launch `ochre_gru_seq_bwd_bt2_f32` (`B_TILE=2, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_gru_seq_bwd_bt2(
    sess: &CudaVramSession<'_>,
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
) -> OchreResult<bool> {
    if !can_use_rnn_bt2(batch, h) {
        return Ok(false);
    }
    let Some(funcs) = get_or_load_funcs(sess) else {
        return Ok(false);
    };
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
    if batch >= RNN_BT8_MIN_BATCH {
        let grid_x = batch.div_ceil(8) as u32;
        sess.launch_ptx_2d(funcs.gru_bwd_bt8, grid_x, h as u32, 4, &mut params)?;
    } else {
        let grid_x = batch.div_ceil(2) as u32;
        sess.launch_ptx_2d(funcs.gru_bwd, grid_x, h as u32, 4, &mut params)?;
    }
    Ok(true)
}

/// Attempts to launch `ochre_lstm_seq_fwd_bt2_f32` (`B_TILE=2, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_lstm_seq_fwd_bt2(
    sess: &CudaVramSession<'_>,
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
) -> OchreResult<bool> {
    if !can_use_rnn_bt2(batch, h) {
        return Ok(false);
    }
    let Some(funcs) = get_or_load_funcs(sess) else {
        return Ok(false);
    };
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
    if batch >= RNN_BT8_MIN_BATCH {
        let grid_x = batch.div_ceil(8) as u32;
        sess.launch_ptx_2d(funcs.lstm_fwd_bt8, grid_x, h as u32, 4, &mut params)?;
    } else {
        let grid_x = batch.div_ceil(2) as u32;
        sess.launch_ptx_2d(funcs.lstm_fwd, grid_x, h as u32, 4, &mut params)?;
    }
    Ok(true)
}

/// Attempts to launch `ochre_lstm_seq_bwd_bt2_f32` (`B_TILE=2, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_lstm_seq_bwd_bt2(
    sess: &CudaVramSession<'_>,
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
) -> OchreResult<bool> {
    if !can_use_rnn_bt2(batch, h) {
        return Ok(false);
    }
    let Some(funcs) = get_or_load_funcs(sess) else {
        return Ok(false);
    };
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
    if batch >= RNN_BT8_MIN_BATCH {
        let grid_x = batch.div_ceil(8) as u32;
        sess.launch_ptx_2d(funcs.lstm_bwd_bt8, grid_x, h as u32, 4, &mut params)?;
    } else {
        let grid_x = batch.div_ceil(2) as u32;
        sess.launch_ptx_2d(funcs.lstm_bwd, grid_x, h as u32, 4, &mut params)?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn verify_ptx_entry(ptx: &str, entry_name: &str, expected_params: usize, max_smem: usize) {
        let marker = format!(".visible .entry {entry_name}(");
        let start = ptx
            .find(&marker)
            .unwrap_or_else(|| panic!("Missing entry {entry_name}"));
        let rest = &ptx[start..];
        let body_start = rest.find('{').expect("Missing opening brace");
        let body_end = rest.find("\n}").expect("Missing closing brace");
        let header = &rest[..body_start];
        let body = &rest[body_start + 1..body_end];

        let mut declared_params = HashSet::new();
        for line in header.lines() {
            let trimmed = line.split("//").next().unwrap_or("").trim();
            if trimmed.starts_with(".param") {
                let name = trimmed
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .trim_end_matches(',');
                declared_params.insert(name.to_string());
            }
        }
        assert_eq!(
            declared_params.len(),
            expected_params,
            "{entry_name}: param count mismatch"
        );

        let mut reg_limits: HashMap<String, usize> = HashMap::new();
        let mut labels = HashSet::new();
        let mut smem_bytes = 0usize;

        for raw_line in body.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(lbl) = line.strip_suffix(':') {
                assert!(
                    labels.insert(lbl.to_string()),
                    "{entry_name}: duplicate label {lbl}"
                );
                continue;
            }
            if line.starts_with(".shared") {
                let open = line.find('[').expect("shared array [");
                let close = line.find(']').expect("shared array ]");
                let count: usize = line[open + 1..close].parse().expect("shared array count");
                smem_bytes += count * 4;
                continue;
            }
            if line.starts_with(".reg") {
                let token = line
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .trim_end_matches(';');
                let lt = token.find('<').expect("reg <");
                let gt = token.find('>').expect("reg >");
                let prefix = token[..lt].to_string();
                let count: usize = token[lt + 1..gt].parse().expect("reg count");
                reg_limits.insert(prefix, count);
                continue;
            }
        }

        assert!(
            smem_bytes <= max_smem,
            "{entry_name}: static smem {smem_bytes} exceeds {max_smem} byte limit"
        );

        for raw_line in body.lines() {
            let line = raw_line.split("//").next().unwrap_or("").trim();
            if line.is_empty()
                || line.ends_with(':')
                || line.starts_with(".shared")
                || line.starts_with(".reg")
            {
                continue;
            }
            assert!(
                line.ends_with(';'),
                "{entry_name}: missing semicolon on `{line}`"
            );
            let tokens: Vec<&str> = line.split_whitespace().collect();
            for w in tokens.windows(2) {
                if w[0] == "bra" {
                    let target = w[1].trim_end_matches(';');
                    assert!(
                        labels.contains(target),
                        "{entry_name}: unknown branch target `{target}`"
                    );
                }
            }
            if let Some(lb) = line.find("[p_") {
                let rb = line[lb..].find(']').expect("closing ]") + lb;
                let pname = &line[lb + 1..rb];
                assert!(
                    declared_params.contains(pname),
                    "{entry_name}: unknown param `{pname}`"
                );
            }
            let bytes = line.as_bytes();
            let mut idx = 0usize;
            while idx < bytes.len() {
                if bytes[idx] == b'%' {
                    let start_tok = idx;
                    idx += 1;
                    while idx < bytes.len()
                        && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'.')
                    {
                        idx += 1;
                    }
                    let tok = &line[start_tok..idx];
                    if matches!(tok, "%ctaid.x" | "%tid.x" | "%tid.y" | "%ntid.y") {
                        continue;
                    }
                    let split_at = tok
                        .find(|c: char| c.is_ascii_digit())
                        .unwrap_or_else(|| panic!("{entry_name}: unexpected reg `{tok}`"));
                    let prefix = &tok[..split_at];
                    let num: usize = tok[split_at..]
                        .parse()
                        .unwrap_or_else(|_| panic!("{entry_name}: bad reg num `{tok}`"));
                    let limit = *reg_limits
                        .get(prefix)
                        .unwrap_or_else(|| panic!("{entry_name}: undeclared reg bank `{prefix}`"));
                    assert!(
                        num < limit,
                        "{entry_name}: register `{tok}` out of bounds (< {limit})"
                    );
                } else {
                    idx += 1;
                }
            }
        }
    }

    #[test]
    fn test_rnn_bt2_ptx_static_verification() {
        let full = combined_rnn_ptx();
        assert!(full.contains(".version 7.0"));
        assert!(full.contains(".target sm_50"));
        assert!(!full.contains("tanh.approx"));

        verify_ptx_entry(&full, "ochre_rnn_seq_fwd_bt2_f32", 16, 20_480);
        verify_ptx_entry(&full, "ochre_rnn_seq_bwd_bt2_f32", 13, 20_480);
        verify_ptx_entry(&full, "ochre_gru_seq_fwd_bt2_f32", 18, 20_480);
        verify_ptx_entry(&full, "ochre_gru_seq_bwd_bt2_f32", 16, 20_480);
        verify_ptx_entry(&full, "ochre_lstm_seq_fwd_bt2_f32", 22, 20_480);
        verify_ptx_entry(&full, "ochre_lstm_seq_bwd_bt2_f32", 18, 20_480);

        verify_ptx_entry(&full, "ochre_gru_seq_fwd_bt8_f32", 18, 49_152);
        verify_ptx_entry(&full, "ochre_gru_seq_bwd_bt8_f32", 16, 49_152);
        verify_ptx_entry(&full, "ochre_lstm_seq_fwd_bt8_f32", 22, 49_152);
        verify_ptx_entry(&full, "ochre_lstm_seq_bwd_bt8_f32", 18, 49_152);
    }

    #[test]
    fn test_can_use_rnn_bt2_bounds() {
        assert!(!can_use_rnn_bt2(0, 128));
        assert!(!can_use_rnn_bt2(1, 128));
        assert!(!can_use_rnn_bt2(32, 0));
        assert!(!can_use_rnn_bt2(32, 129));
        assert!(can_use_rnn_bt2(2, 1));
        assert!(can_use_rnn_bt2(32, 128));
        assert!(can_use_rnn_bt2(31, 64));
    }
}
