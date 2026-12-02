//! Register-blocked (`B_TILE=4`, `K_SPLIT=4`) persistent PTX kernels for CUDA `GRU` and `LSTM` `(＾ω＾)`
//!
//! Eliminates per-timestep kernel launch overhead and cuDNN host/JIT memory footprint for
//! `H <= 128, batch >= 4` by reusing each loaded `W_hh` weight across 4 batch rows in registers
//! while splitting the inner `K` reduction across 4 warps per CTA (`blockDim = (H, 4)`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::backends::cuda::CuDevicePtr;
use crate::backends::cuda_nn::CudaVramSession;
use crate::error::OchreResult;

/// Maximum hidden size supported by the static shared-memory `B_TILE=4, K_SPLIT=4` kernels.
pub(crate) const RNN_BT4_MAX_H: usize = 128;

/// Minimum batch size where `B_TILE=4` weight reuse outperforms `B_TILE=1`.
pub(crate) const RNN_BT4_MIN_BATCH: usize = 4;

type CuModulePtr = *mut c_void;
type CuFuncPtr = *mut c_void;

struct RnnBt4Funcs {
    _module: CuModulePtr,
    gru_fwd: CuFuncPtr,
    gru_bwd: CuFuncPtr,
    lstm_fwd: CuFuncPtr,
    lstm_bwd: CuFuncPtr,
}

// SAFETY: CUDA module and function handles are opaque driver handles synchronized by `Mutex`
// and invoked only while the owning CUDA context is bound via `CudaVramSession`.
unsafe impl Send for RnnBt4Funcs {}
// SAFETY: Synchronized access via `Mutex`; handles are read-only once loaded.
unsafe impl Sync for RnnBt4Funcs {}

static RNN_BT4_MODULES: OnceLock<Mutex<HashMap<usize, Option<RnnBt4Funcs>>>> = OnceLock::new();

// Universal `sm_50` PTX kernels (`B_TILE=4`, `K_SPLIT=4`, `H <= 128`).
const OCHRE_RNN_BT4_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

// ============================================================================
// GRU Forward Persistent (`B_TILE=4, K_SPLIT=4`, `block=(h, 4)`, `grid=(ceil(B/4), 1)`)
// Shared memory: smem_h[512] (2 KB) + smem_red[6144] (24 KB) = 26 KB <= 48 KB
// ============================================================================
.visible .entry ochre_gru_seq_fwd_bt4_f32(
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
    .shared .f32 smem_h[512];
    .shared .f32 smem_red[6144];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<38>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // ks (Phase A) / b_local (Phase B) in 0..3
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 2;            // b_base = ctaid.x * 4
    add.u32 %r4, %r3, %r1;          // b = b_base + tid.y
    cvt.u64.u32 %rd1, %r4;          // b
    cvt.u64.u32 %rd2, %r2;          // j
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GF4_DONE;

    setp.ge.u64 %p0, %rd1, %rd3;    // %p0 = (b >= batch) out-of-bounds

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;          // idx * 4
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4

    // smem_h slot for (b_local = tid.y, j)
    mov.u64 %rd10, smem_h;
    cvt.u64.u32 %rd11, %r1;
    mul.lo.u64 %rd11, %rd11, %rd9;
    add.u64 %rd11, %rd10, %rd11;
    add.u64 %rd11, %rd11, %rd12;    // &smem_h[b_local * h + j]

    // Init h_cur (%f1) from h0 (or 0.0 if h0 == NULL or b >= batch)
    mov.f32 %f1, 0f00000000;
    @%p0 bra GF4_H0_SET;
    ld.param.u64 %rd25, [p_h0];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra GF4_H0_SET;
    add.u64 %rd25, %rd25, %rd8;
    ld.global.f32 %f1, [%rd25];
GF4_H0_SET:
    st.shared.f32 [%rd11], %f1;

    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;
    @%p0 bra GF4_NO_H0_SAVE;
    @%p3 bra GF4_NO_H0_SAVE;
    ld.param.u64 %rd25, [p_all_h];
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
GF4_NO_H0_SAVE:
    bar.sync 0;

    // Preload packed biases [br_sum, bz_sum, bi_n, bh_n]
    ld.param.u64 %rd25, [p_biases];
    add.u64 %rd25, %rd25, %rd12;
    ld.global.nc.f32 %f2, [%rd25];  // br_sum
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f3, [%rd25];  // bz_sum
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f4, [%rd25];  // bi_n
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f5, [%rd25];  // bh_n

    // Precompute strides and w_hh_t [h, 3h] column starts for k = ks (tid.y)
    mul.lo.u64 %rd13, %rd9, 3;      // w_row_stride = 3 * h_bytes
    shl.b64 %rd14, %rd13, 2;        // stride_ks = 12 * h_bytes = 4 * w_row_stride
    cvt.u64.u32 %rd25, %r1;         // ks
    mul.lo.u64 %rd26, %rd25, %rd13; // ks * 3 * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;    // &w_hh_t[ks * 3h + 0*h + j]
    add.u64 %rd16, %rd15, %rd9;     // &w_hh_t[ks * 3h + 1*h + j]
    add.u64 %rd17, %rd16, %rd9;     // &w_hh_t[ks * 3h + 2*h + j]

    // smem_red pointers:
    // Phase A write base: &smem_red[ks * 12*h + j]
    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd14;
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;
    // Phase B read base: &smem_red[b_local * 3*h + j]
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;

    mov.f32 %f30, 0fC2A00000;       // -80.0
    mov.f32 %f31, 0f42A00000;       // +80.0
    mov.f32 %f32, 0fC2200000;       // -40.0
    mov.f32 %f33, 0f42200000;       // +40.0
    mov.f32 %f34, 0f3FB8AA3B;       // log2(e)
    mov.f32 %f35, 0f3F800000;       // 1.0

    ld.param.u32 %r6, [p_dir];
    mov.u64 %rd20, 0;               // step = 0
GF4_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra GF4_FINISH;

    // ---- Phase A: K-split dot product across 4 batch rows & 3 gates ----
    mov.f32 %f6, 0f00000000;        // r0
    mov.f32 %f7, 0f00000000;        // r1
    mov.f32 %f8, 0f00000000;        // r2
    mov.f32 %f9, 0f00000000;        // r3
    mov.f32 %f10, 0f00000000;       // z0
    mov.f32 %f11, 0f00000000;       // z1
    mov.f32 %f12, 0f00000000;       // z2
    mov.f32 %f13, 0f00000000;       // z3
    mov.f32 %f14, 0f00000000;       // n0
    mov.f32 %f15, 0f00000000;       // n1
    mov.f32 %f16, 0f00000000;       // n2
    mov.f32 %f17, 0f00000000;       // n3

    cvt.u64.u32 %rd21, %r1;         // k = ks
    mov.u64 %rd22, %rd15;           // wr_ptr
    mov.u64 %rd23, %rd16;           // wz_ptr
    mov.u64 %rd24, %rd17;           // wn_ptr
GF4_DOT:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra GF4_DOT_END;
    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd10, %rd25;    // &smem_h[0 * h + k]
    ld.shared.f32 %f18, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.shared.f32 %f19, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.shared.f32 %f20, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.shared.f32 %f21, [%rd25];

    ld.global.nc.f32 %f22, [%rd22];
    fma.rn.f32 %f6, %f18, %f22, %f6;
    fma.rn.f32 %f7, %f19, %f22, %f7;
    fma.rn.f32 %f8, %f20, %f22, %f8;
    fma.rn.f32 %f9, %f21, %f22, %f9;

    ld.global.nc.f32 %f22, [%rd23];
    fma.rn.f32 %f10, %f18, %f22, %f10;
    fma.rn.f32 %f11, %f19, %f22, %f11;
    fma.rn.f32 %f12, %f20, %f22, %f12;
    fma.rn.f32 %f13, %f21, %f22, %f13;

    ld.global.nc.f32 %f22, [%rd24];
    fma.rn.f32 %f14, %f18, %f22, %f14;
    fma.rn.f32 %f15, %f19, %f22, %f15;
    fma.rn.f32 %f16, %f20, %f22, %f16;
    fma.rn.f32 %f17, %f21, %f22, %f17;

    add.u64 %rd22, %rd22, %rd14;
    add.u64 %rd23, %rd23, %rd14;
    add.u64 %rd24, %rd24, %rd14;
    add.u64 %rd21, %rd21, 4;
    bra GF4_DOT;
GF4_DOT_END:

    // Store 12 partial sums to smem_red[ks, b_local, gate, j]
    mov.u64 %rd25, %rd18;
    st.shared.f32 [%rd25], %f6;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f10;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f7;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f11;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f8;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f12;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f9;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f13;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f17;
    bar.sync 0;

    // ---- Phase B: Reduce 4 K-slices & apply GRU gates for b_local = tid.y ----
    @%p0 bra GF4_NEXT;

    // Reduce gate r (%f6), gate z (%f7), gate n (%f8)
    mov.u64 %rd25, %rd19;           // ks = 0
    ld.shared.f32 %f6, [%rd25];
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f7, [%rd26];
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f8, [%rd26];

    add.u64 %rd25, %rd25, %rd14;    // ks = 1
    ld.shared.f32 %f18, [%rd25];
    add.f32 %f6, %f6, %f18;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f7, %f7, %f18;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f8, %f8, %f18;

    add.u64 %rd25, %rd25, %rd14;    // ks = 2
    ld.shared.f32 %f18, [%rd25];
    add.f32 %f6, %f6, %f18;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f7, %f7, %f18;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f8, %f8, %f18;

    add.u64 %rd25, %rd25, %rd14;    // ks = 3
    ld.shared.f32 %f18, [%rd25];
    add.f32 %f6, %f6, %f18;
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f7, %f7, %f18;
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f18, [%rd26];
    add.f32 %f8, %f8, %f18;

    // t = (dir == 0) ? step : (seq_len - 1 - step)
    setp.eq.u32 %p4, %r6, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p4;

    // bt = b * seq_len + t, gi_all[bt * 3h + j]
    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;    // bt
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

    // h_cur = (1 - z) * n + z * h_prev
    sub.f32 %f36, %f35, %f27;
    mul.f32 %f37, %f36, %f29;
    fma.rn.f32 %f1, %f27, %f1, %f37;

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

    st.shared.f32 [%rd11], %f1;

    @%p3 bra GF4_NEXT;
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;        // (step * bh + idx) * 4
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
    add.u64 %rd23, %rd23, %rd25;    // ((step + 1) * bh + idx) * 4
    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    st.global.f32 [%rd24], %f1;

GF4_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra GF4_STEP;

GF4_FINISH:
    @%p0 bra GF4_DONE;
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra GF4_DONE;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
GF4_DONE:
    ret;
}

// ============================================================================
// GRU Backward Persistent (`B_TILE=4, K_SPLIT=4`, `block=(h, 4)`, `grid=(ceil(B/4), 1)`)
// Shared memory: smem_dgh[1536] (6 KB) + smem_red[2048] (8 KB) = 14 KB <= 48 KB
// ============================================================================
.visible .entry ochre_gru_seq_bwd_bt4_f32(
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
    .shared .f32 smem_dgh[1536];
    .shared .f32 smem_red[2048];
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<28>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // b_local (Phase A/C) / ks (Phase B) in 0..3
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 2;
    add.u32 %r4, %r3, %r1;          // b = ctaid.x * 4 + tid.y
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GB4_DONE;

    setp.ge.u64 %p0, %rd1, %rd3;    // %p0 = (b >= batch)

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    mul.lo.u64 %rd10, %rd5, 3;      // h3 = 3 * h
    mul.lo.u64 %rd11, %rd9, 3;      // h3_bytes = 3 * h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4

    // &smem_dgh[b_local * 3h + j]
    mov.u64 %rd13, smem_dgh;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd11;
    add.u64 %rd14, %rd13, %rd26;
    add.u64 %rd14, %rd14, %rd12;

    // Init dh_next (%f1)
    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd15, [p_dh_next_io];
    setp.eq.u64 %p2, %rd15, 0;
    @%p0 bra GB4_INIT_DONE;
    @%p2 bra GB4_INIT_DONE;
    add.u64 %rd15, %rd15, %rd8;
    ld.global.f32 %f1, [%rd15];
GB4_INIT_DONE:

    // w_hh [3h, h] column start for g = ks: &w_hh[ks * h + j], stride = 4 * h_bytes
    shl.b64 %rd16, %rd9, 2;         // 4 * h_bytes
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd17, [p_w_hh];
    add.u64 %rd17, %rd17, %rd26;
    add.u64 %rd17, %rd17, %rd12;

    // smem_red pointers:
    // Phase B write base: &smem_red[ks * 4 * h + j]
    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd16; // ks * 4 * h_bytes
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;
    // Phase C read base: &smem_red[b_local * h + j]
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;

    ld.param.u32 %r5, [p_dir];
    mov.f32 %f8, 0f3F800000;        // 1.0
    mov.u64 %rd20, %rd4;            // step counter = seq_len
GB4_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra GB4_FINISH;
    sub.u64 %rd20, %rd20, 1;        // step

    // ---- Phase A: Gate backward for b_local = tid.y ----
    @%p0 bra GB4_ZERO_OOB;

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p3; // t

    // bt = b * seq_len + t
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
    add.f32 %f2, %f2, %f1;          // dh

    // off_bytes = (step * bh + idx) * 4
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;

    ld.param.u64 %rd24, [p_all_h];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f3, [%rd24];     // hp
    ld.param.u64 %rd24, [p_r_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f4, [%rd24];     // r
    ld.param.u64 %rd24, [p_z_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f5, [%rd24];     // z
    ld.param.u64 %rd24, [p_n_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f6, [%rd24];     // n
    ld.param.u64 %rd24, [p_ghn_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f7, [%rd24];     // ghn

    sub.f32 %f9, %f8, %f5;          // 1 - z
    mul.f32 %f10, %f2, %f9;         // dn
    sub.f32 %f11, %f3, %f6;
    mul.f32 %f11, %f2, %f11;        // dz
    mul.f32 %f12, %f6, %f6;
    sub.f32 %f12, %f8, %f12;
    mul.f32 %f13, %f10, %f12;       // da_n
    mul.f32 %f14, %f13, %f7;        // dr
    mul.f32 %f15, %f11, %f5;
    mul.f32 %f15, %f15, %f9;        // da_z
    sub.f32 %f16, %f8, %f4;
    mul.f32 %f16, %f4, %f16;
    mul.f32 %f16, %f14, %f16;       // da_r
    mul.f32 %f17, %f13, %f4;        // da_n * r
    mul.f32 %f1, %f2, %f5;          // dh_next seed = dh * z

    // Store dgi_all[bt * 3h + (0,h,2h) + j]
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

    // Store dgh_steps[(step * batch + b) * 3h + (0,h,2h) + j]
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

    // Store [da_r, da_z, da_n * r] into smem_dgh[b_local * 3h + (0,h,2h) + j]
    st.shared.f32 [%rd14], %f16;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f17;
    bra GB4_AFTER_A;

GB4_ZERO_OOB:
    mov.f32 %f16, 0f00000000;
    st.shared.f32 [%rd14], %f16;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f16;

GB4_AFTER_A:
    bar.sync 0;

    // ---- Phase B: K-split dot over g = ks, ks+4, ... < 3h for 4 batch rows ----
    mov.f32 %f18, 0f00000000;       // a0
    mov.f32 %f19, 0f00000000;       // a1
    mov.f32 %f20, 0f00000000;       // a2
    mov.f32 %f21, 0f00000000;       // a3
    cvt.u64.u32 %rd21, %r1;         // g = ks
    mov.u64 %rd22, %rd17;           // w_ptr = &w_hh[ks * h + j]
GB4_DOT:
    setp.ge.u64 %p4, %rd21, %rd10;
    @%p4 bra GB4_DOT_END;
    shl.b64 %rd23, %rd21, 2;
    add.u64 %rd23, %rd13, %rd23;    // &smem_dgh[0 * 3h + g]
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f23, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f24, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f25, [%rd23];

    ld.global.nc.f32 %f26, [%rd22];
    fma.rn.f32 %f18, %f22, %f26, %f18;
    fma.rn.f32 %f19, %f23, %f26, %f19;
    fma.rn.f32 %f20, %f24, %f26, %f20;
    fma.rn.f32 %f21, %f25, %f26, %f21;

    add.u64 %rd22, %rd22, %rd16;    // += 4 * h_bytes
    add.u64 %rd21, %rd21, 4;
    bra GB4_DOT;
GB4_DOT_END:

    mov.u64 %rd23, %rd18;
    st.shared.f32 [%rd23], %f18;
    add.u64 %rd23, %rd23, %rd9;
    st.shared.f32 [%rd23], %f19;
    add.u64 %rd23, %rd23, %rd9;
    st.shared.f32 [%rd23], %f20;
    add.u64 %rd23, %rd23, %rd9;
    st.shared.f32 [%rd23], %f21;
    bar.sync 0;

    // ---- Phase C: Reduce 4 K-slices into dh_next (%f1) ----
    @%p0 bra GB4_STEP;
    mov.u64 %rd23, %rd19;
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd16;
    ld.shared.f32 %f23, [%rd23];
    add.u64 %rd23, %rd23, %rd16;
    ld.shared.f32 %f24, [%rd23];
    add.u64 %rd23, %rd23, %rd16;
    ld.shared.f32 %f25, [%rd23];
    add.f32 %f22, %f22, %f23;
    add.f32 %f24, %f24, %f25;
    add.f32 %f22, %f22, %f24;
    add.f32 %f1, %f1, %f22;
    bra GB4_STEP;

GB4_FINISH:
    @%p0 bra GB4_DONE;
    @%p2 bra GB4_DONE;
    st.global.f32 [%rd15], %f1;
GB4_DONE:
    ret;
}

// ============================================================================
// LSTM Forward Persistent (`B_TILE=4, K_SPLIT=4`, `block=(h, 4)`, `grid=(ceil(B/4), 1)`)
// Shared memory: smem_h[512] (2 KB) + smem_red[8192] (32 KB) = 34 KB <= 48 KB
// ============================================================================
.visible .entry ochre_lstm_seq_fwd_bt4_f32(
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
    .shared .f32 smem_h[512];
    .shared .f32 smem_red[8192];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<46>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // ks (Phase A) / b_local (Phase B) in 0..3
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 2;
    add.u32 %r4, %r3, %r1;          // b = ctaid.x * 4 + tid.y
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LF4_DONE;

    setp.ge.u64 %p0, %rd1, %rd3;    // %p0 = (b >= batch)

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;          // idx * 4
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4

    mov.u64 %rd10, smem_h;
    cvt.u64.u32 %rd11, %r1;
    mul.lo.u64 %rd11, %rd11, %rd9;
    add.u64 %rd11, %rd10, %rd11;
    add.u64 %rd11, %rd11, %rd12;    // &smem_h[b_local * h + j]

    // Init h_cur (%f1) and c_cur (%f2)
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    @%p0 bra LF4_INIT_STORE;
    ld.param.u64 %rd25, [p_h0];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF4_C0_CHK;
    add.u64 %rd25, %rd25, %rd8;
    ld.global.f32 %f1, [%rd25];
LF4_C0_CHK:
    ld.param.u64 %rd25, [p_c0];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF4_INIT_STORE;
    add.u64 %rd25, %rd25, %rd8;
    ld.global.f32 %f2, [%rd25];
LF4_INIT_STORE:
    st.shared.f32 [%rd11], %f1;

    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;
    @%p0 bra LF4_NO_INIT_SAVE;
    @%p3 bra LF4_NO_INIT_SAVE;
    ld.param.u64 %rd25, [p_all_h];
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
    ld.param.u64 %rd25, [p_all_c];
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f2;
LF4_NO_INIT_SAVE:
    bar.sync 0;

    // Preload biases [bi, bf, bg, bo]
    ld.param.u64 %rd25, [p_b_total];
    add.u64 %rd25, %rd25, %rd12;
    ld.global.nc.f32 %f3, [%rd25];  // bi
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f4, [%rd25];  // bf
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f5, [%rd25];  // bg
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f6, [%rd25];  // bo

    // Precompute strides and w_hh_t [h, 4h] column starts for k = ks
    shl.b64 %rd13, %rd9, 2;         // w_row_stride = 4 * h_bytes
    shl.b64 %rd14, %rd13, 2;        // stride_ks = 16 * h_bytes = 4 * w_row_stride
    cvt.u64.u32 %rd25, %r1;         // ks
    mul.lo.u64 %rd26, %rd25, %rd13; // ks * 4 * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;    // gate i start
    add.u64 %rd16, %rd15, %rd9;     // gate f start
    add.u64 %rd17, %rd16, %rd9;     // gate g start
    add.u64 %rd29, %rd17, %rd9;     // gate o start

    // smem_red pointers:
    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd14;
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase A write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase B read base

    mov.f32 %f36, 0fC2A00000;       // -80.0
    mov.f32 %f37, 0f42A00000;       // +80.0
    mov.f32 %f38, 0fC2200000;       // -40.0
    mov.f32 %f39, 0f42200000;       // +40.0
    mov.f32 %f40, 0f3FB8AA3B;       // log2(e)
    mov.f32 %f41, 0f3F800000;       // 1.0

    ld.param.u32 %r6, [p_dir];
    mov.u64 %rd20, 0;               // step = 0
LF4_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra LF4_FINISH;

    // ---- Phase A: K-split dot product across 4 batch rows & 4 gates ----
    mov.f32 %f7, 0f00000000;        // i0..i3
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;       // f0..f3
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;       // g0..g3
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;       // o0..o3
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;

    cvt.u64.u32 %rd21, %r1;         // k = ks
    mov.u64 %rd22, %rd15;
    mov.u64 %rd23, %rd16;
    mov.u64 %rd24, %rd17;
    mov.u64 %rd30, %rd29;
LF4_DOT:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra LF4_DOT_END;
    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd10, %rd25;
    ld.shared.f32 %f23, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.shared.f32 %f24, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.shared.f32 %f25, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.shared.f32 %f26, [%rd25];

    ld.global.nc.f32 %f27, [%rd22];
    fma.rn.f32 %f7, %f23, %f27, %f7;
    fma.rn.f32 %f8, %f24, %f27, %f8;
    fma.rn.f32 %f9, %f25, %f27, %f9;
    fma.rn.f32 %f10, %f26, %f27, %f10;

    ld.global.nc.f32 %f27, [%rd23];
    fma.rn.f32 %f11, %f23, %f27, %f11;
    fma.rn.f32 %f12, %f24, %f27, %f12;
    fma.rn.f32 %f13, %f25, %f27, %f13;
    fma.rn.f32 %f14, %f26, %f27, %f14;

    ld.global.nc.f32 %f27, [%rd24];
    fma.rn.f32 %f15, %f23, %f27, %f15;
    fma.rn.f32 %f16, %f24, %f27, %f16;
    fma.rn.f32 %f17, %f25, %f27, %f17;
    fma.rn.f32 %f18, %f26, %f27, %f18;

    ld.global.nc.f32 %f27, [%rd30];
    fma.rn.f32 %f19, %f23, %f27, %f19;
    fma.rn.f32 %f20, %f24, %f27, %f20;
    fma.rn.f32 %f21, %f25, %f27, %f21;
    fma.rn.f32 %f22, %f26, %f27, %f22;

    add.u64 %rd22, %rd22, %rd14;
    add.u64 %rd23, %rd23, %rd14;
    add.u64 %rd24, %rd24, %rd14;
    add.u64 %rd30, %rd30, %rd14;
    add.u64 %rd21, %rd21, 4;
    bra LF4_DOT;
LF4_DOT_END:

    // Store 16 partial sums to smem_red[ks, b_local, gate, j]
    mov.u64 %rd25, %rd18;
    st.shared.f32 [%rd25], %f7;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f11;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f19;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f8;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f12;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f20;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f9;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f13;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f17;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f21;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f10;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f18;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f22;
    bar.sync 0;

    // ---- Phase B: Reduce 4 K-slices & apply LSTM gates for b_local = tid.y ----
    @%p0 bra LF4_NEXT;

    mov.u64 %rd25, %rd19;           // ks = 0
    ld.shared.f32 %f7, [%rd25];     // gh_i
    add.u64 %rd26, %rd25, %rd9;
    ld.shared.f32 %f8, [%rd26];     // gh_f
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f9, [%rd26];     // gh_g
    add.u64 %rd26, %rd26, %rd9;
    ld.shared.f32 %f10, [%rd26];    // gh_o

    add.u64 %rd25, %rd25, %rd14;    // ks = 1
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

    add.u64 %rd25, %rd25, %rd14;    // ks = 2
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

    add.u64 %rd25, %rd25, %rd14;    // ks = 3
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

    // t = (dir == 0) ? step : (seq_len - 1 - step)
    setp.eq.u32 %p4, %r6, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p4;

    // bt = b * seq_len + t, gi_all[bt * 4h + j]
    mul.lo.u64 %rd22, %rd1, %rd4;
    add.u64 %rd22, %rd22, %rd21;
    shl.b64 %rd23, %rd5, 2;
    mul.lo.u64 %rd23, %rd22, %rd23;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    ld.param.u64 %rd24, [p_gi_all];
    add.u64 %rd24, %rd24, %rd23;

    // i = sigmoid(gi_i + gh_i + bi)
    ld.global.f32 %f28, [%rd24];
    add.f32 %f28, %f28, %f7;
    add.f32 %f28, %f28, %f3;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f31, %f41, %f28;    // iv

    // f = sigmoid(gi_f + gh_f + bf)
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
    div.rn.f32 %f32, %f41, %f28;    // fv

    // g = tanh(gi_g + gh_g + bg)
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
    div.rn.f32 %f33, %f30, %f42;    // gv

    // o = sigmoid(gi_o + gh_o + bo)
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
    div.rn.f32 %f34, %f41, %f28;    // ov

    // c_new = fv * c_prev + iv * gv; tc = tanh(c_new); h_new = ov * tc
    mul.f32 %f2, %f32, %f2;
    fma.rn.f32 %f2, %f31, %f33, %f2;
    add.f32 %f29, %f2, %f2;
    max.f32 %f29, %f29, %f38;
    min.f32 %f29, %f29, %f39;
    mul.f32 %f29, %f29, %f40;
    ex2.approx.f32 %f29, %f29;
    sub.f32 %f30, %f29, %f41;
    add.f32 %f42, %f29, %f41;
    div.rn.f32 %f35, %f30, %f42;    // tc
    mul.f32 %f1, %f34, %f35;        // h_new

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

    st.shared.f32 [%rd11], %f1;

    @%p3 bra LF4_NEXT;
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

LF4_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra LF4_STEP;

LF4_FINISH:
    @%p0 bra LF4_DONE;
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF4_CN;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f1;
LF4_CN:
    ld.param.u64 %rd25, [p_cn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF4_DONE;
    add.u64 %rd25, %rd25, %rd8;
    st.global.f32 [%rd25], %f2;
LF4_DONE:
    ret;
}

// ============================================================================
// LSTM Backward Persistent (`B_TILE=4, K_SPLIT=4`, `block=(h, 4)`, `grid=(ceil(B/4), 1)`)
// Shared memory: smem_dgh[2048] (8 KB) + smem_red[2048] (8 KB) = 16 KB <= 48 KB
// ============================================================================
.visible .entry ochre_lstm_seq_bwd_bt4_f32(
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
    .shared .f32 smem_dgh[2048];
    .shared .f32 smem_red[2048];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<31>;
    .reg .f32 %f<28>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // b_local (Phase A/C) / ks (Phase B) in 0..3
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 2;
    add.u32 %r4, %r3, %r1;          // b = ctaid.x * 4 + tid.y
    cvt.u64.u32 %rd1, %r4;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LB4_DONE;

    setp.ge.u64 %p0, %rd1, %rd3;    // %p0 = (b >= batch)

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    mul.lo.u64 %rd7, %rd1, %rd5;
    add.u64 %rd7, %rd7, %rd2;       // idx = b * h + j
    shl.b64 %rd8, %rd7, 2;
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    shl.b64 %rd10, %rd5, 2;         // h4 = 4 * h elements
    shl.b64 %rd11, %rd9, 2;         // h4_bytes = 4 * h * 4 (also == 4 * h_bytes!)
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4

    // &smem_dgh[b_local * 4h + j]
    mov.u64 %rd13, smem_dgh;
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd11;
    add.u64 %rd14, %rd13, %rd26;
    add.u64 %rd14, %rd14, %rd12;

    // Init dh_next (%f1) & dc_next (%f3)
    mov.f32 %f1, 0f00000000;
    ld.param.u64 %rd15, [p_dh_next_io];
    setp.eq.u64 %p2, %rd15, 0;
    @%p0 bra LB4_DH_DONE;
    @%p2 bra LB4_DH_DONE;
    add.u64 %rd15, %rd15, %rd8;
    ld.global.f32 %f1, [%rd15];
LB4_DH_DONE:
    mov.f32 %f3, 0f00000000;
    ld.param.u64 %rd29, [p_dc_next_io];
    setp.eq.u64 %p5, %rd29, 0;
    @%p0 bra LB4_DC_DONE;
    @%p5 bra LB4_DC_DONE;
    add.u64 %rd29, %rd29, %rd8;
    ld.global.f32 %f3, [%rd29];
LB4_DC_DONE:

    // w_hh [4h, h] column start for g = ks: &w_hh[ks * h + j], stride = 4 * h_bytes (%rd11)
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd17, [p_w_hh];
    add.u64 %rd17, %rd17, %rd26;
    add.u64 %rd17, %rd17, %rd12;

    // smem_red pointers:
    mov.u64 %rd27, smem_red;
    mul.lo.u64 %rd28, %rd25, %rd11; // ks * 4 * h_bytes
    add.u64 %rd18, %rd27, %rd28;
    add.u64 %rd18, %rd18, %rd12;    // Phase B write base
    add.u64 %rd19, %rd27, %rd26;
    add.u64 %rd19, %rd19, %rd12;    // Phase C read base

    ld.param.u32 %r5, [p_dir];
    mov.f32 %f10, 0f3F800000;       // 1.0
    mov.u64 %rd20, %rd4;            // step counter = seq_len
LB4_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra LB4_FINISH;
    sub.u64 %rd20, %rd20, 1;        // step

    // ---- Phase A: Gate backward for b_local = tid.y ----
    @%p0 bra LB4_ZERO_OOB;

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd21, %rd4, 1;
    sub.u64 %rd21, %rd21, %rd20;
    selp.u64 %rd21, %rd20, %rd21, %p3; // t

    // bt = b * seq_len + t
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
    add.f32 %f2, %f2, %f1;          // dh

    // off_bytes = (step * bh + idx) * 4
    mul.lo.u64 %rd23, %rd20, %rd6;
    add.u64 %rd23, %rd23, %rd7;
    shl.b64 %rd23, %rd23, 2;

    ld.param.u64 %rd24, [p_all_c];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f4, [%rd24];     // cp
    ld.param.u64 %rd24, [p_i_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f5, [%rd24];     // iv
    ld.param.u64 %rd24, [p_f_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f6, [%rd24];     // fv
    ld.param.u64 %rd24, [p_g_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f7, [%rd24];     // gv
    ld.param.u64 %rd24, [p_o_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f8, [%rd24];     // ov
    ld.param.u64 %rd24, [p_tc_all];
    add.u64 %rd24, %rd24, %rd23;
    ld.global.f32 %f9, [%rd24];     // tc

    mul.f32 %f11, %f2, %f9;         // do_v
    mul.f32 %f12, %f9, %f9;
    sub.f32 %f12, %f10, %f12;
    mul.f32 %f12, %f8, %f12;
    fma.rn.f32 %f13, %f2, %f12, %f3; // dc

    sub.f32 %f14, %f10, %f5;
    mul.f32 %f14, %f5, %f14;
    mul.f32 %f14, %f7, %f14;
    mul.f32 %f14, %f13, %f14;       // da_i

    sub.f32 %f15, %f10, %f6;
    mul.f32 %f15, %f6, %f15;
    mul.f32 %f15, %f4, %f15;
    mul.f32 %f15, %f13, %f15;       // da_f

    mul.f32 %f16, %f7, %f7;
    sub.f32 %f16, %f10, %f16;
    mul.f32 %f16, %f5, %f16;
    mul.f32 %f16, %f13, %f16;       // da_g

    sub.f32 %f17, %f10, %f8;
    mul.f32 %f17, %f8, %f17;
    mul.f32 %f17, %f11, %f17;       // da_o

    // Update dc_next in register
    mul.f32 %f3, %f13, %f6;

    // Store dg_all[bt * 4h + (0,h,2h,3h) + j]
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

    // Store dg_steps[(step * batch + b) * 4h + (0,h,2h,3h) + j]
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

    // Store [da_i, da_f, da_g, da_o] into smem_dgh[b_local * 4h + (0,h,2h,3h) + j]
    st.shared.f32 [%rd14], %f14;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f15;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f16;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f17;
    bra LB4_AFTER_A;

LB4_ZERO_OOB:
    mov.f32 %f14, 0f00000000;
    st.shared.f32 [%rd14], %f14;
    add.u64 %rd25, %rd14, %rd9;
    st.shared.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f14;

LB4_AFTER_A:
    bar.sync 0;

    // ---- Phase B: K-split dot over g = ks, ks+4, ... < 4h for 4 batch rows ----
    mov.f32 %f18, 0f00000000;       // a0
    mov.f32 %f19, 0f00000000;       // a1
    mov.f32 %f20, 0f00000000;       // a2
    mov.f32 %f21, 0f00000000;       // a3
    cvt.u64.u32 %rd21, %r1;         // g = ks
    mov.u64 %rd22, %rd17;           // w_ptr = &w_hh[ks * h + j]
LB4_DOT:
    setp.ge.u64 %p4, %rd21, %rd10;
    @%p4 bra LB4_DOT_END;
    shl.b64 %rd23, %rd21, 2;
    add.u64 %rd23, %rd13, %rd23;    // &smem_dgh[0 * 4h + g]
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f23, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f24, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f25, [%rd23];

    ld.global.nc.f32 %f26, [%rd22];
    fma.rn.f32 %f18, %f22, %f26, %f18;
    fma.rn.f32 %f19, %f23, %f26, %f19;
    fma.rn.f32 %f20, %f24, %f26, %f20;
    fma.rn.f32 %f21, %f25, %f26, %f21;

    add.u64 %rd22, %rd22, %rd11;    // += 4 * h_bytes
    add.u64 %rd21, %rd21, 4;
    bra LB4_DOT;
LB4_DOT_END:

    mov.u64 %rd23, %rd18;
    st.shared.f32 [%rd23], %f18;
    add.u64 %rd23, %rd23, %rd9;
    st.shared.f32 [%rd23], %f19;
    add.u64 %rd23, %rd23, %rd9;
    st.shared.f32 [%rd23], %f20;
    add.u64 %rd23, %rd23, %rd9;
    st.shared.f32 [%rd23], %f21;
    bar.sync 0;

    // ---- Phase C: Reduce 4 K-slices into dh_next (%f1) ----
    @%p0 bra LB4_STEP;
    mov.u64 %rd23, %rd19;
    ld.shared.f32 %f22, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f23, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f24, [%rd23];
    add.u64 %rd23, %rd23, %rd11;
    ld.shared.f32 %f25, [%rd23];
    add.f32 %f22, %f22, %f23;
    add.f32 %f24, %f24, %f25;
    add.f32 %f1, %f22, %f24;
    bra LB4_STEP;

LB4_FINISH:
    @%p0 bra LB4_DONE;
    @%p2 bra LB4_WR_DC;
    st.global.f32 [%rd15], %f1;
LB4_WR_DC:
    @%p5 bra LB4_DONE;
    st.global.f32 [%rd29], %f3;
LB4_DONE:
    ret;
}
"#;

fn get_or_load_funcs(
    sess: &CudaVramSession<'_>,
) -> Option<(CuFuncPtr, CuFuncPtr, CuFuncPtr, CuFuncPtr)> {
    let ctx_key = sess.gpu_ctx_key();
    let cache = RNN_BT4_MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().ok()?;
    if let Some(entry) = map.get(&ctx_key) {
        return entry
            .as_ref()
            .map(|f| (f.gru_fwd, f.gru_bwd, f.lstm_fwd, f.lstm_bwd));
    }
    let loaded = (|| -> Option<RnnBt4Funcs> {
        let module = sess.load_ptx_module(OCHRE_RNN_BT4_PTX)?;
        Some(RnnBt4Funcs {
            _module: module,
            gru_fwd: sess.get_ptx_function(module, "ochre_gru_seq_fwd_bt4_f32")?,
            gru_bwd: sess.get_ptx_function(module, "ochre_gru_seq_bwd_bt4_f32")?,
            lstm_fwd: sess.get_ptx_function(module, "ochre_lstm_seq_fwd_bt4_f32")?,
            lstm_bwd: sess.get_ptx_function(module, "ochre_lstm_seq_bwd_bt4_f32")?,
        })
    })();
    let out = loaded
        .as_ref()
        .map(|f| (f.gru_fwd, f.gru_bwd, f.lstm_fwd, f.lstm_bwd));
    map.insert(ctx_key, loaded);
    out
}

#[inline]
pub(crate) fn can_use_rnn_bt4(batch: usize, h: usize) -> bool {
    batch >= RNN_BT4_MIN_BATCH && h > 0 && h <= RNN_BT4_MAX_H
}

/// Attempts to launch `ochre_gru_seq_fwd_bt4_f32` (`B_TILE=4, K_SPLIT=4`).
/// Returns `Ok(true)` if launched, `Ok(false)` if unavailable (caller falls back to `B_TILE=1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_gru_seq_fwd_bt4(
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
    if !can_use_rnn_bt4(batch, h) {
        return Ok(false);
    }
    let Some((func, _, _, _)) = get_or_load_funcs(sess) else {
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
    let grid_x = batch.div_ceil(4) as u32;
    sess.launch_ptx_2d(func, grid_x, h as u32, 4, &mut params)?;
    Ok(true)
}

/// Attempts to launch `ochre_gru_seq_bwd_bt4_f32` (`B_TILE=4, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_gru_seq_bwd_bt4(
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
    if !can_use_rnn_bt4(batch, h) {
        return Ok(false);
    }
    let Some((_, func, _, _)) = get_or_load_funcs(sess) else {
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
    let grid_x = batch.div_ceil(4) as u32;
    sess.launch_ptx_2d(func, grid_x, h as u32, 4, &mut params)?;
    Ok(true)
}

/// Attempts to launch `ochre_lstm_seq_fwd_bt4_f32` (`B_TILE=4, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_lstm_seq_fwd_bt4(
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
    if !can_use_rnn_bt4(batch, h) {
        return Ok(false);
    }
    let Some((_, _, func, _)) = get_or_load_funcs(sess) else {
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
    let grid_x = batch.div_ceil(4) as u32;
    sess.launch_ptx_2d(func, grid_x, h as u32, 4, &mut params)?;
    Ok(true)
}

/// Attempts to launch `ochre_lstm_seq_bwd_bt4_f32` (`B_TILE=4, K_SPLIT=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_launch_lstm_seq_bwd_bt4(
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
    if !can_use_rnn_bt4(batch, h) {
        return Ok(false);
    }
    let Some((_, _, _, func)) = get_or_load_funcs(sess) else {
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
    let grid_x = batch.div_ceil(4) as u32;
    sess.launch_ptx_2d(func, grid_x, h as u32, 4, &mut params)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn verify_ptx_entry(entry_name: &str, expected_params: usize) {
        let marker = format!(".visible .entry {entry_name}(");
        let start = OCHRE_RNN_BT4_PTX
            .find(&marker)
            .unwrap_or_else(|| panic!("Missing entry {entry_name}"));
        let rest = &OCHRE_RNN_BT4_PTX[start..];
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
            smem_bytes <= 49_152,
            "{entry_name}: static smem {smem_bytes} exceeds 48 KB limit"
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
            // Verify branch target labels exist.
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
            // Verify [p_*] param references exist.
            if let Some(lb) = line.find("[p_") {
                let rb = line[lb..].find(']').expect("closing ]") + lb;
                let pname = &line[lb + 1..rb];
                assert!(
                    declared_params.contains(pname),
                    "{entry_name}: unknown param `{pname}`"
                );
            }
            // Verify every register index is within its declared `.reg` bound.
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
    fn test_rnn_bt4_ptx_static_verification() {
        assert!(OCHRE_RNN_BT4_PTX.contains(".version 7.0"));
        assert!(OCHRE_RNN_BT4_PTX.contains(".target sm_50"));
        assert!(!OCHRE_RNN_BT4_PTX.contains("tanh.approx"));

        verify_ptx_entry("ochre_gru_seq_fwd_bt4_f32", 18);
        verify_ptx_entry("ochre_gru_seq_bwd_bt4_f32", 16);
        verify_ptx_entry("ochre_lstm_seq_fwd_bt4_f32", 22);
        verify_ptx_entry("ochre_lstm_seq_bwd_bt4_f32", 18);
    }

    #[test]
    fn test_can_use_rnn_bt4_bounds() {
        assert!(!can_use_rnn_bt4(0, 128));
        assert!(!can_use_rnn_bt4(3, 128));
        assert!(!can_use_rnn_bt4(32, 0));
        assert!(!can_use_rnn_bt4(32, 129));
        assert!(can_use_rnn_bt4(4, 1));
        assert!(can_use_rnn_bt4(32, 128));
        assert!(can_use_rnn_bt4(31, 64));
    }
}
