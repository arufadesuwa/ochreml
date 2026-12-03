//! High-reuse (`B_TILE=8`) gate-parallel persistent PTX kernels for CUDA `GRU` and `LSTM` `(＾ω＾)`
//!
//! For `batch >= 8, H <= 128`, Tesla T4's L2 bandwidth is the dominant bottleneck for `GRU`/`LSTM`
//! recurrence (`192-256 KB` `W_hh` exceeds L1). Tiling 8 batch items per CTA (`grid = ceil(B/8)`)
//! cuts total L2 weight traffic by **4x** compared to `B_TILE=2` (`36.8 MB` GRU / `49.2 MB` LSTM
//! across 48 steps at `B=32`) while keeping register pressure low (`8` accumulators/thread) via:
//! - Forward: `tid.y = gate` (`block = (H, 3)` GRU / `(H, 4)` LSTM), 4x K-unrolled with 4 global
//!   loads in flight (`32` FMAs per 4 global loads = `8x` weight reuse), zero K-split reduction!
//! - Backward: `block = (H, 4)` (`K_SPLIT=4`), 2x G-unrolled with 2 global loads in flight
//!   (`16` FMAs per 2 global loads = `8x` weight reuse), static smem `32-40 KB <= 48 KB`.

/// Universal `sm_50` PTX entries appended to `OCHRE_RNN_BT2_PTX` inside the same `CUmodule`.
pub(crate) const OCHRE_RNN_BT8_PTX_ENTRIES: &str = r#"

// ============================================================================
// GRU Forward (`B_TILE=8, tid.y=gate`, `block=(h, 3)`, 4x K-unroll, 16 KB smem)
// ============================================================================
.visible .entry ochre_gru_seq_fwd_bt8_f32(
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
    .shared .f32 smem_h[1024];
    .shared .f32 smem_g[3072];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<38>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // gate in 0..2
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 3;            // b_base = ctaid.x * 8
    cvt.u64.u32 %rd1, %r3;          // b_base
    cvt.u64.u32 %rd2, %r2;          // j
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GF8_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    shl.b64 %rd9, %rd5, 2;          // h_bytes = h * 4
    shl.b64 %rd12, %rd2, 2;         // j_bytes = j * 4
    mul.lo.u64 %rd13, %rd9, 3;      // 3 * h_bytes (w_row_stride & smem_g b_local stride)
    shl.b64 %rd14, %rd13, 2;        // 12 * h_bytes (4-row stride in w_hh_t)
    mov.u64 %rd10, smem_h;
    mov.u64 %rd11, smem_g;
    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;        // %p3 = !save_cache

    // Init smem_h[0..7][j] from h0 (each tid.y in 0..2 handles b_local = tid.y, tid.y+3, tid.y+6)
    cvt.u64.u32 %rd21, %r1;         // b_local
GF8_INIT_LOOP:
    setp.ge.u64 %p2, %rd21, 8;
    @%p2 bra GF8_INIT_END;
    add.u64 %rd22, %rd1, %rd21;     // b = b_base + b_local
    mov.f32 %f1, 0f00000000;
    setp.ge.u64 %p4, %rd22, %rd3;
    @%p4 bra GF8_INIT_STORE;
    ld.param.u64 %rd23, [p_h0];
    setp.eq.u64 %p5, %rd23, 0;
    @%p5 bra GF8_INIT_SAVE;
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd23, %rd23, %rd24;
    ld.global.f32 %f1, [%rd23];
GF8_INIT_SAVE:
    @%p3 bra GF8_INIT_STORE;
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd23, [p_all_h];
    add.u64 %rd23, %rd23, %rd24;
    st.global.f32 [%rd23], %f1;
GF8_INIT_STORE:
    mul.lo.u64 %rd24, %rd21, %rd9;
    add.u64 %rd24, %rd10, %rd24;
    add.u64 %rd24, %rd24, %rd12;
    st.shared.f32 [%rd24], %f1;
    add.u64 %rd21, %rd21, 3;
    bra GF8_INIT_LOOP;
GF8_INIT_END:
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

    // w_hh_t [h, 3h] start for this thread's gate = tid.y
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd9;  // gate * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;    // &w_hh_t[0 * 3h + gate * h + j]

    // smem_g write base for this thread's gate: &smem_g[0 * 3h + gate * h + j]
    add.u64 %rd18, %rd11, %rd26;
    add.u64 %rd18, %rd18, %rd12;

    mov.f32 %f30, 0fC2A00000;       // -80.0
    mov.f32 %f31, 0f42A00000;       // +80.0
    mov.f32 %f32, 0fC2200000;       // -40.0
    mov.f32 %f33, 0f42200000;       // +40.0
    mov.f32 %f34, 0f3FB8AA3B;       // log2(e)
    mov.f32 %f35, 0f3F800000;       // 1.0

    ld.param.u32 %r6, [p_dir];
    mov.u64 %rd20, 0;               // step
GF8_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra GF8_FINISH;

    // ---- Phase A: 1 gate across 8 batch rows, 4x K-unrolled (4 loads in flight, 32 FMAs) ----
    mov.f32 %f6, 0f00000000;        // a0..a7
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;

    mov.u64 %rd21, 0;               // k = 0
    mov.u64 %rd22, %rd15;           // w_ptr
GF8_DOT4:
    add.u64 %rd23, %rd21, 3;
    setp.ge.u64 %p5, %rd23, %rd5;
    @%p5 bra GF8_DOT1;

    // Issue 4 global loads back-to-back into distinct registers
    add.u64 %rd24, %rd22, %rd13;
    add.u64 %rd25, %rd24, %rd13;
    add.u64 %rd26, %rd25, %rd13;
    ld.global.nc.f32 %f14, [%rd22]; // w(k)
    ld.global.nc.f32 %f15, [%rd24]; // w(k+1)
    ld.global.nc.f32 %f16, [%rd25]; // w(k+2)
    ld.global.nc.f32 %f17, [%rd26]; // w(k+3)

    shl.b64 %rd27, %rd21, 2;
    add.u64 %rd27, %rd10, %rd27;    // &smem_h[0 * h + k]

    // m = 0 (k)
    mov.u64 %rd28, %rd27;
    ld.shared.f32 %f18, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    fma.rn.f32 %f6, %f18, %f14, %f6;
    fma.rn.f32 %f7, %f19, %f14, %f7;
    fma.rn.f32 %f8, %f20, %f14, %f8;
    fma.rn.f32 %f9, %f21, %f14, %f9;
    fma.rn.f32 %f10, %f22, %f14, %f10;
    fma.rn.f32 %f11, %f23, %f14, %f11;
    fma.rn.f32 %f12, %f24, %f14, %f12;
    fma.rn.f32 %f13, %f25, %f14, %f13;

    // m = 1 (k+1)
    add.u64 %rd28, %rd27, 4;
    ld.shared.f32 %f18, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    fma.rn.f32 %f6, %f18, %f15, %f6;
    fma.rn.f32 %f7, %f19, %f15, %f7;
    fma.rn.f32 %f8, %f20, %f15, %f8;
    fma.rn.f32 %f9, %f21, %f15, %f9;
    fma.rn.f32 %f10, %f22, %f15, %f10;
    fma.rn.f32 %f11, %f23, %f15, %f11;
    fma.rn.f32 %f12, %f24, %f15, %f12;
    fma.rn.f32 %f13, %f25, %f15, %f13;

    // m = 2 (k+2)
    add.u64 %rd28, %rd27, 8;
    ld.shared.f32 %f18, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    fma.rn.f32 %f6, %f18, %f16, %f6;
    fma.rn.f32 %f7, %f19, %f16, %f7;
    fma.rn.f32 %f8, %f20, %f16, %f8;
    fma.rn.f32 %f9, %f21, %f16, %f9;
    fma.rn.f32 %f10, %f22, %f16, %f10;
    fma.rn.f32 %f11, %f23, %f16, %f11;
    fma.rn.f32 %f12, %f24, %f16, %f12;
    fma.rn.f32 %f13, %f25, %f16, %f13;

    // m = 3 (k+3)
    add.u64 %rd28, %rd27, 12;
    ld.shared.f32 %f18, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    fma.rn.f32 %f6, %f18, %f17, %f6;
    fma.rn.f32 %f7, %f19, %f17, %f7;
    fma.rn.f32 %f8, %f20, %f17, %f8;
    fma.rn.f32 %f9, %f21, %f17, %f9;
    fma.rn.f32 %f10, %f22, %f17, %f10;
    fma.rn.f32 %f11, %f23, %f17, %f11;
    fma.rn.f32 %f12, %f24, %f17, %f12;
    fma.rn.f32 %f13, %f25, %f17, %f13;

    add.u64 %rd22, %rd22, %rd14;
    add.u64 %rd21, %rd21, 4;
    bra GF8_DOT4;

GF8_DOT1:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra GF8_DOT_END;
    ld.global.nc.f32 %f14, [%rd22];
    shl.b64 %rd28, %rd21, 2;
    add.u64 %rd28, %rd10, %rd28;
    ld.shared.f32 %f18, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    fma.rn.f32 %f6, %f18, %f14, %f6;
    fma.rn.f32 %f7, %f19, %f14, %f7;
    fma.rn.f32 %f8, %f20, %f14, %f8;
    fma.rn.f32 %f9, %f21, %f14, %f9;
    fma.rn.f32 %f10, %f22, %f14, %f10;
    fma.rn.f32 %f11, %f23, %f14, %f11;
    fma.rn.f32 %f12, %f24, %f14, %f12;
    fma.rn.f32 %f13, %f25, %f14, %f13;
    add.u64 %rd22, %rd22, %rd13;
    add.u64 %rd21, %rd21, 1;
    bra GF8_DOT1;
GF8_DOT_END:

    // Store 8 gate sums into smem_g[(b_local * 3 + gate) * h + j]
    mov.u64 %rd25, %rd18;
    st.shared.f32 [%rd25], %f6;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f7;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f8;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f9;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f10;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f11;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f12;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f13;
    bar.sync 0;

    // ---- Phase B: Apply GRU activations for b_local = tid.y, tid.y+3, tid.y+6 ----
    setp.eq.u32 %p4, %r6, 0;
    sub.u64 %rd19, %rd4, 1;
    sub.u64 %rd19, %rd19, %rd20;
    selp.u64 %rd19, %rd20, %rd19, %p4; // t

    cvt.u64.u32 %rd21, %r1;         // b_local
GF8_ACT_LOOP:
    setp.ge.u64 %p2, %rd21, 8;
    @%p2 bra GF8_NEXT;
    add.u64 %rd22, %rd1, %rd21;     // b
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra GF8_ACT_CONT;

    // Load h_prev from smem_h[b_local * h + j]
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd10, %rd23;
    add.u64 %rd23, %rd23, %rd12;
    ld.shared.f32 %f1, [%rd23];

    // Load gh_r, gh_z, gh_n from smem_g[b_local * 3h + (0,h,2h) + j]
    mul.lo.u64 %rd24, %rd21, %rd13;
    add.u64 %rd24, %rd11, %rd24;
    add.u64 %rd24, %rd24, %rd12;
    ld.shared.f32 %f6, [%rd24];
    add.u64 %rd24, %rd24, %rd9;
    ld.shared.f32 %f7, [%rd24];
    add.u64 %rd24, %rd24, %rd9;
    ld.shared.f32 %f8, [%rd24];

    // bt = b * seq_len + t, gi_all[bt * 3h + j]
    mul.lo.u64 %rd25, %rd22, %rd4;
    add.u64 %rd25, %rd25, %rd19;    // bt
    mul.lo.u64 %rd26, %rd5, 3;
    mul.lo.u64 %rd26, %rd25, %rd26;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_gi_all];
    add.u64 %rd27, %rd27, %rd26;

    // r = sigmoid(gi_r + gh_r + br_sum)
    ld.global.f32 %f14, [%rd27];
    add.f32 %f14, %f14, %f6;
    add.f32 %f14, %f14, %f2;
    neg.f32 %f14, %f14;
    max.f32 %f14, %f14, %f30;
    min.f32 %f14, %f14, %f31;
    mul.f32 %f14, %f14, %f34;
    ex2.approx.f32 %f14, %f14;
    add.f32 %f14, %f35, %f14;
    div.rn.f32 %f26, %f35, %f14;    // r

    // z = sigmoid(gi_z + gh_z + bz_sum)
    add.u64 %rd27, %rd27, %rd9;
    ld.global.f32 %f14, [%rd27];
    add.f32 %f14, %f14, %f7;
    add.f32 %f14, %f14, %f3;
    neg.f32 %f14, %f14;
    max.f32 %f14, %f14, %f30;
    min.f32 %f14, %f14, %f31;
    mul.f32 %f14, %f14, %f34;
    ex2.approx.f32 %f14, %f14;
    add.f32 %f14, %f35, %f14;
    div.rn.f32 %f27, %f35, %f14;    // z

    // ghn = gh_n + bh_n; n = tanh(gi_n + bi_n + r * ghn)
    add.u64 %rd27, %rd27, %rd9;
    ld.global.f32 %f14, [%rd27];
    add.f32 %f28, %f8, %f5;         // ghn
    add.f32 %f14, %f14, %f4;
    fma.rn.f32 %f14, %f26, %f28, %f14;
    add.f32 %f15, %f14, %f14;
    max.f32 %f15, %f15, %f32;
    min.f32 %f15, %f15, %f33;
    mul.f32 %f15, %f15, %f34;
    ex2.approx.f32 %f15, %f15;
    sub.f32 %f16, %f15, %f35;
    add.f32 %f36, %f15, %f35;
    div.rn.f32 %f29, %f16, %f36;    // n

    sub.f32 %f36, %f35, %f27;
    mul.f32 %f37, %f36, %f29;
    fma.rn.f32 %f1, %f27, %f1, %f37;

    // Write layer_out[bt * out_dim + dir_off + j] and smem_h
    ld.param.u64 %rd26, [p_out_dim];
    ld.param.u64 %rd27, [p_dir_off];
    mul.lo.u64 %rd28, %rd25, %rd26;
    add.u64 %rd28, %rd28, %rd27;
    add.u64 %rd28, %rd28, %rd2;
    shl.b64 %rd28, %rd28, 2;
    ld.param.u64 %rd27, [p_layer_out];
    add.u64 %rd27, %rd27, %rd28;
    st.global.f32 [%rd27], %f1;
    st.shared.f32 [%rd23], %f1;

    @%p3 bra GF8_ACT_CONT;
    mul.lo.u64 %rd26, %rd22, %rd5;
    add.u64 %rd26, %rd26, %rd2;     // idx = b * h + j
    mul.lo.u64 %rd27, %rd20, %rd6;
    add.u64 %rd27, %rd27, %rd26;
    shl.b64 %rd27, %rd27, 2;
    ld.param.u64 %rd28, [p_r_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f26;
    ld.param.u64 %rd28, [p_z_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f27;
    ld.param.u64 %rd28, [p_n_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f29;
    ld.param.u64 %rd28, [p_ghn_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f28;

    shl.b64 %rd28, %rd6, 2;
    add.u64 %rd27, %rd27, %rd28;
    ld.param.u64 %rd28, [p_all_h];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f1;

GF8_ACT_CONT:
    add.u64 %rd21, %rd21, 3;
    bra GF8_ACT_LOOP;

GF8_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra GF8_STEP;

GF8_FINISH:
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra GF8_DONE;
    cvt.u64.u32 %rd21, %r1;
GF8_FIN_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra GF8_DONE;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra GF8_FIN_CONT;
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd10, %rd23;
    add.u64 %rd23, %rd23, %rd12;
    ld.shared.f32 %f1, [%rd23];
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd24, %rd25, %rd24;
    st.global.f32 [%rd24], %f1;
GF8_FIN_CONT:
    add.u64 %rd21, %rd21, 3;
    bra GF8_FIN_LOOP;
GF8_DONE:
    ret;
}

// ============================================================================
// GRU Backward (`B_TILE=8, K_SPLIT=4`, `block=(h, 4)`, 2x G-unroll, 32 KB smem)
// ============================================================================
.visible .entry ochre_gru_seq_bwd_bt8_f32(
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
    .shared .f32 smem_dgh[3072];
    .shared .f32 smem_dh[1024];
    .shared .f32 smem_red[4096];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<34>;
    .reg .f32 %f<36>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // ks in 0..3
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 3;            // b_base = ctaid.x * 8
    cvt.u64.u32 %rd1, %r3;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra GB8_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    mul.lo.u64 %rd10, %rd5, 3;      // h3 = 3 * h
    mul.lo.u64 %rd11, %rd9, 3;      // h3_bytes = 3 * h_bytes
    shl.b64 %rd12, %rd2, 2;         // j_bytes
    mov.u64 %rd13, smem_dgh;
    mov.u64 %rd14, smem_dh;
    mov.u64 %rd15, smem_red;

    // Init smem_dh[b_local * h + j] for b_local = tid.y, tid.y+4
    ld.param.u64 %rd16, [p_dh_next_io];
    setp.eq.u64 %p2, %rd16, 0;
    cvt.u64.u32 %rd21, %r1;
GB8_INIT:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra GB8_INIT_END;
    add.u64 %rd22, %rd1, %rd21;     // b
    mov.f32 %f1, 0f00000000;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra GB8_INIT_ST;
    @%p2 bra GB8_INIT_ST;
    mul.lo.u64 %rd23, %rd22, %rd5;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    add.u64 %rd23, %rd16, %rd23;
    ld.global.f32 %f1, [%rd23];
GB8_INIT_ST:
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd14, %rd23;
    add.u64 %rd23, %rd23, %rd12;
    st.shared.f32 [%rd23], %f1;
    add.u64 %rd21, %rd21, 4;
    bra GB8_INIT;
GB8_INIT_END:
    bar.sync 0;

    // Precompute w_hh [3h, h] start for g = ks: &w_hh[ks * h + j]
    shl.b64 %rd17, %rd9, 2;         // 4 * h_bytes (step g -> g+4)
    shl.b64 %rd18, %rd9, 3;         // 8 * h_bytes (step g -> g+8 AND stride_ks in smem_red!)
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd19, [p_w_hh];
    add.u64 %rd19, %rd19, %rd26;
    add.u64 %rd19, %rd19, %rd12;

    // smem_red Phase B write base: &smem_red[ks * 8 * h + j]
    mul.lo.u64 %rd27, %rd25, %rd18;
    add.u64 %rd28, %rd15, %rd27;
    add.u64 %rd28, %rd28, %rd12;

    ld.param.u32 %r5, [p_dir];
    mov.f32 %f8, 0f3F800000;
    mov.u64 %rd20, %rd4;            // step counter = seq_len
GB8_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra GB8_FINISH;
    sub.u64 %rd20, %rd20, 1;        // step

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd29, %rd4, 1;
    sub.u64 %rd29, %rd29, %rd20;
    selp.u64 %rd29, %rd20, %rd29, %p3; // t

    // ---- Phase A: Gate backward for b_local = tid.y, tid.y+4 ----
    cvt.u64.u32 %rd21, %r1;
GB8_PA_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra GB8_PA_END;
    add.u64 %rd22, %rd1, %rd21;     // b
    mul.lo.u64 %rd30, %rd21, %rd11;
    add.u64 %rd30, %rd13, %rd30;
    add.u64 %rd30, %rd30, %rd12;    // &smem_dgh[b_local * 3h + j]

    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra GB8_PA_ZERO;

    mul.lo.u64 %rd31, %rd21, %rd9;
    add.u64 %rd31, %rd14, %rd31;
    add.u64 %rd31, %rd31, %rd12;    // &smem_dh[b_local * h + j]
    ld.shared.f32 %f1, [%rd31];     // dh_next

    // bt = b * seq_len + t
    mul.lo.u64 %rd23, %rd22, %rd4;
    add.u64 %rd23, %rd23, %rd29;
    ld.param.u64 %rd24, [p_out_dim];
    ld.param.u64 %rd25, [p_dir_off];
    mul.lo.u64 %rd26, %rd23, %rd24;
    add.u64 %rd26, %rd26, %rd25;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_d_out];
    add.u64 %rd27, %rd27, %rd26;
    ld.global.f32 %f2, [%rd27];
    add.f32 %f2, %f2, %f1;          // dh

    // off_bytes = (step * bh + b * h + j) * 4
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;     // idx
    mul.lo.u64 %rd25, %rd20, %rd6;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd25, %rd25, 2;

    ld.param.u64 %rd26, [p_all_h];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f3, [%rd26];
    ld.param.u64 %rd26, [p_r_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f4, [%rd26];
    ld.param.u64 %rd26, [p_z_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f5, [%rd26];
    ld.param.u64 %rd26, [p_n_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f6, [%rd26];
    ld.param.u64 %rd26, [p_ghn_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f7, [%rd26];

    sub.f32 %f9, %f8, %f5;
    mul.f32 %f10, %f2, %f9;
    sub.f32 %f11, %f3, %f6;
    mul.f32 %f11, %f2, %f11;
    mul.f32 %f12, %f6, %f6;
    sub.f32 %f12, %f8, %f12;
    mul.f32 %f13, %f10, %f12;       // da_n
    mul.f32 %f14, %f13, %f7;
    mul.f32 %f15, %f11, %f5;
    mul.f32 %f15, %f15, %f9;        // da_z
    sub.f32 %f16, %f8, %f4;
    mul.f32 %f16, %f4, %f16;
    mul.f32 %f16, %f14, %f16;       // da_r
    mul.f32 %f17, %f13, %f4;        // da_n * r
    mul.f32 %f1, %f2, %f5;          // dh_next seed = dh * z
    st.shared.f32 [%rd31], %f1;

    mul.lo.u64 %rd26, %rd23, %rd10;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_dgi_all];
    add.u64 %rd27, %rd27, %rd26;
    st.global.f32 [%rd27], %f16;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f15;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f13;

    mul.lo.u64 %rd26, %rd20, %rd3;
    add.u64 %rd26, %rd26, %rd22;
    mul.lo.u64 %rd26, %rd26, %rd10;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_dgh_steps];
    add.u64 %rd27, %rd27, %rd26;
    st.global.f32 [%rd27], %f16;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f15;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f17;

    st.shared.f32 [%rd30], %f16;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f15;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f17;
    bra GB8_PA_CONT;

GB8_PA_ZERO:
    mov.f32 %f16, 0f00000000;
    st.shared.f32 [%rd30], %f16;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f16;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f16;

GB8_PA_CONT:
    add.u64 %rd21, %rd21, 4;
    bra GB8_PA_LOOP;
GB8_PA_END:
    bar.sync 0;

    // ---- Phase B: K-split over g = ks, ks+4, ... < 3h, 2x G-unrolled (2 loads, 16 FMAs) ----
    mov.f32 %f18, 0f00000000;       // a0..a7
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.f32 %f25, 0f00000000;

    cvt.u64.u32 %rd21, %r1;         // g = ks
    mov.u64 %rd22, %rd19;           // w_ptr
GB8_DOT2:
    add.u64 %rd23, %rd21, 4;
    setp.ge.u64 %p4, %rd23, %rd10;
    @%p4 bra GB8_DOT1;

    add.u64 %rd24, %rd22, %rd17;
    ld.global.nc.f32 %f26, [%rd22]; // w(g)
    ld.global.nc.f32 %f27, [%rd24]; // w(g+4)

    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd13, %rd25;    // &smem_dgh[0 * 3h + g]

    mov.u64 %rd26, %rd25;
    ld.shared.f32 %f28, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f29, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f30, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f31, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f32, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f33, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f34, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f35, [%rd26];
    fma.rn.f32 %f18, %f28, %f26, %f18;
    fma.rn.f32 %f19, %f29, %f26, %f19;
    fma.rn.f32 %f20, %f30, %f26, %f20;
    fma.rn.f32 %f21, %f31, %f26, %f21;
    fma.rn.f32 %f22, %f32, %f26, %f22;
    fma.rn.f32 %f23, %f33, %f26, %f23;
    fma.rn.f32 %f24, %f34, %f26, %f24;
    fma.rn.f32 %f25, %f35, %f26, %f25;

    add.u64 %rd26, %rd25, 16;
    ld.shared.f32 %f28, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f29, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f30, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f31, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f32, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f33, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f34, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f35, [%rd26];
    fma.rn.f32 %f18, %f28, %f27, %f18;
    fma.rn.f32 %f19, %f29, %f27, %f19;
    fma.rn.f32 %f20, %f30, %f27, %f20;
    fma.rn.f32 %f21, %f31, %f27, %f21;
    fma.rn.f32 %f22, %f32, %f27, %f22;
    fma.rn.f32 %f23, %f33, %f27, %f23;
    fma.rn.f32 %f24, %f34, %f27, %f24;
    fma.rn.f32 %f25, %f35, %f27, %f25;

    add.u64 %rd22, %rd22, %rd18;
    add.u64 %rd21, %rd21, 8;
    bra GB8_DOT2;

GB8_DOT1:
    setp.ge.u64 %p4, %rd21, %rd10;
    @%p4 bra GB8_DOT_END;
    ld.global.nc.f32 %f26, [%rd22];
    shl.b64 %rd26, %rd21, 2;
    add.u64 %rd26, %rd13, %rd26;
    ld.shared.f32 %f28, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f29, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f30, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f31, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f32, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f33, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f34, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f35, [%rd26];
    fma.rn.f32 %f18, %f28, %f26, %f18;
    fma.rn.f32 %f19, %f29, %f26, %f19;
    fma.rn.f32 %f20, %f30, %f26, %f20;
    fma.rn.f32 %f21, %f31, %f26, %f21;
    fma.rn.f32 %f22, %f32, %f26, %f22;
    fma.rn.f32 %f23, %f33, %f26, %f23;
    fma.rn.f32 %f24, %f34, %f26, %f24;
    fma.rn.f32 %f25, %f35, %f26, %f25;
GB8_DOT_END:

    mov.u64 %rd25, %rd28;
    st.shared.f32 [%rd25], %f18;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f19;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f20;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f21;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f22;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f23;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f24;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f25;
    bar.sync 0;

    // ---- Phase C: Reduce 4 K-slices into smem_dh[b_local * h + j] ----
    cvt.u64.u32 %rd21, %r1;
GB8_PC_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra GB8_STEP;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra GB8_PC_CONT;

    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd24, %rd15, %rd23;
    add.u64 %rd24, %rd24, %rd12;    // &smem_red[0 * 8h + b_local * h + j]
    ld.shared.f32 %f28, [%rd24];
    add.u64 %rd24, %rd24, %rd18;
    ld.shared.f32 %f29, [%rd24];
    add.u64 %rd24, %rd24, %rd18;
    ld.shared.f32 %f30, [%rd24];
    add.u64 %rd24, %rd24, %rd18;
    ld.shared.f32 %f31, [%rd24];
    add.f32 %f28, %f28, %f29;
    add.f32 %f30, %f30, %f31;
    add.f32 %f28, %f28, %f30;

    add.u64 %rd25, %rd14, %rd23;
    add.u64 %rd25, %rd25, %rd12;
    ld.shared.f32 %f1, [%rd25];
    add.f32 %f1, %f1, %f28;
    st.shared.f32 [%rd25], %f1;

GB8_PC_CONT:
    add.u64 %rd21, %rd21, 4;
    bra GB8_PC_LOOP;

GB8_FINISH:
    @%p2 bra GB8_DONE;
    cvt.u64.u32 %rd21, %r1;
GB8_FIN_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra GB8_DONE;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra GB8_FIN_CONT;
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd14, %rd23;
    add.u64 %rd23, %rd23, %rd12;
    ld.shared.f32 %f1, [%rd23];
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd24, %rd16, %rd24;
    st.global.f32 [%rd24], %f1;
GB8_FIN_CONT:
    add.u64 %rd21, %rd21, 4;
    bra GB8_FIN_LOOP;
GB8_DONE:
    ret;
}

// ============================================================================
// LSTM Forward (`B_TILE=8, tid.y=gate`, `block=(h, 4)`, 4x K-unroll, 24 KB smem)
// ============================================================================
.visible .entry ochre_lstm_seq_fwd_bt8_f32(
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
    .shared .f32 smem_h[1024];
    .shared .f32 smem_c[1024];
    .shared .f32 smem_g[4096];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<44>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;            // gate in 0..3
    mov.u32 %r2, %tid.x;            // j in 0..h-1
    shl.b32 %r3, %r0, 3;            // b_base = ctaid.x * 8
    cvt.u64.u32 %rd1, %r3;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LF8_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    shl.b64 %rd12, %rd2, 2;         // j_bytes
    shl.b64 %rd13, %rd9, 2;         // 4 * h_bytes (w_row_stride & smem_g b_local stride)
    shl.b64 %rd14, %rd13, 2;        // 16 * h_bytes (4-row stride in w_hh_t)
    mov.u64 %rd10, smem_h;
    mov.u64 %rd16, smem_c;
    mov.u64 %rd11, smem_g;
    ld.param.u32 %r5, [p_save_cache];
    setp.eq.u32 %p3, %r5, 0;

    // Init smem_h & smem_c for b_local = tid.y, tid.y+4
    cvt.u64.u32 %rd21, %r1;
LF8_INIT_LOOP:
    setp.ge.u64 %p2, %rd21, 8;
    @%p2 bra LF8_INIT_END;
    add.u64 %rd22, %rd1, %rd21;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    setp.ge.u64 %p4, %rd22, %rd3;
    @%p4 bra LF8_INIT_STORE;
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    ld.param.u64 %rd23, [p_h0];
    setp.eq.u64 %p5, %rd23, 0;
    @%p5 bra LF8_INIT_C0;
    add.u64 %rd23, %rd23, %rd24;
    ld.global.f32 %f1, [%rd23];
LF8_INIT_C0:
    ld.param.u64 %rd23, [p_c0];
    setp.eq.u64 %p5, %rd23, 0;
    @%p5 bra LF8_INIT_SAVE;
    add.u64 %rd23, %rd23, %rd24;
    ld.global.f32 %f2, [%rd23];
LF8_INIT_SAVE:
    @%p3 bra LF8_INIT_STORE;
    ld.param.u64 %rd23, [p_all_h];
    add.u64 %rd23, %rd23, %rd24;
    st.global.f32 [%rd23], %f1;
    ld.param.u64 %rd23, [p_all_c];
    add.u64 %rd23, %rd23, %rd24;
    st.global.f32 [%rd23], %f2;
LF8_INIT_STORE:
    mul.lo.u64 %rd24, %rd21, %rd9;
    add.u64 %rd25, %rd10, %rd24;
    add.u64 %rd25, %rd25, %rd12;
    st.shared.f32 [%rd25], %f1;
    add.u64 %rd25, %rd16, %rd24;
    add.u64 %rd25, %rd25, %rd12;
    st.shared.f32 [%rd25], %f2;
    add.u64 %rd21, %rd21, 4;
    bra LF8_INIT_LOOP;
LF8_INIT_END:
    bar.sync 0;

    // Preload biases [bi, bf, bg, bo]
    ld.param.u64 %rd25, [p_b_total];
    add.u64 %rd25, %rd25, %rd12;
    ld.global.nc.f32 %f3, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f4, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f5, [%rd25];
    add.u64 %rd25, %rd25, %rd9;
    ld.global.nc.f32 %f6, [%rd25];

    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd9;  // gate * h_bytes
    ld.param.u64 %rd15, [p_w_hh];
    add.u64 %rd15, %rd15, %rd26;
    add.u64 %rd15, %rd15, %rd12;

    add.u64 %rd18, %rd11, %rd26;
    add.u64 %rd18, %rd18, %rd12;    // smem_g write base for this gate

    mov.f32 %f36, 0fC2A00000;
    mov.f32 %f37, 0f42A00000;
    mov.f32 %f38, 0fC2200000;
    mov.f32 %f39, 0f42200000;
    mov.f32 %f40, 0f3FB8AA3B;
    mov.f32 %f41, 0f3F800000;

    ld.param.u32 %r6, [p_dir];
    mov.u64 %rd20, 0;
LF8_STEP:
    setp.ge.u64 %p1, %rd20, %rd4;
    @%p1 bra LF8_FINISH;

    // ---- Phase A: 1 gate across 8 batch rows, 4x K-unrolled (4 loads in flight, 32 FMAs) ----
    mov.f32 %f7, 0f00000000;        // a0..a7
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;

    mov.u64 %rd21, 0;
    mov.u64 %rd22, %rd15;
LF8_DOT4:
    add.u64 %rd23, %rd21, 3;
    setp.ge.u64 %p5, %rd23, %rd5;
    @%p5 bra LF8_DOT1;

    add.u64 %rd24, %rd22, %rd13;
    add.u64 %rd25, %rd24, %rd13;
    add.u64 %rd26, %rd25, %rd13;
    ld.global.nc.f32 %f15, [%rd22];
    ld.global.nc.f32 %f16, [%rd24];
    ld.global.nc.f32 %f17, [%rd25];
    ld.global.nc.f32 %f18, [%rd26];

    shl.b64 %rd27, %rd21, 2;
    add.u64 %rd27, %rd10, %rd27;

    mov.u64 %rd28, %rd27;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f26, [%rd28];
    fma.rn.f32 %f7, %f19, %f15, %f7;
    fma.rn.f32 %f8, %f20, %f15, %f8;
    fma.rn.f32 %f9, %f21, %f15, %f9;
    fma.rn.f32 %f10, %f22, %f15, %f10;
    fma.rn.f32 %f11, %f23, %f15, %f11;
    fma.rn.f32 %f12, %f24, %f15, %f12;
    fma.rn.f32 %f13, %f25, %f15, %f13;
    fma.rn.f32 %f14, %f26, %f15, %f14;

    add.u64 %rd28, %rd27, 4;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f26, [%rd28];
    fma.rn.f32 %f7, %f19, %f16, %f7;
    fma.rn.f32 %f8, %f20, %f16, %f8;
    fma.rn.f32 %f9, %f21, %f16, %f9;
    fma.rn.f32 %f10, %f22, %f16, %f10;
    fma.rn.f32 %f11, %f23, %f16, %f11;
    fma.rn.f32 %f12, %f24, %f16, %f12;
    fma.rn.f32 %f13, %f25, %f16, %f13;
    fma.rn.f32 %f14, %f26, %f16, %f14;

    add.u64 %rd28, %rd27, 8;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f26, [%rd28];
    fma.rn.f32 %f7, %f19, %f17, %f7;
    fma.rn.f32 %f8, %f20, %f17, %f8;
    fma.rn.f32 %f9, %f21, %f17, %f9;
    fma.rn.f32 %f10, %f22, %f17, %f10;
    fma.rn.f32 %f11, %f23, %f17, %f11;
    fma.rn.f32 %f12, %f24, %f17, %f12;
    fma.rn.f32 %f13, %f25, %f17, %f13;
    fma.rn.f32 %f14, %f26, %f17, %f14;

    add.u64 %rd28, %rd27, 12;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f26, [%rd28];
    fma.rn.f32 %f7, %f19, %f18, %f7;
    fma.rn.f32 %f8, %f20, %f18, %f8;
    fma.rn.f32 %f9, %f21, %f18, %f9;
    fma.rn.f32 %f10, %f22, %f18, %f10;
    fma.rn.f32 %f11, %f23, %f18, %f11;
    fma.rn.f32 %f12, %f24, %f18, %f12;
    fma.rn.f32 %f13, %f25, %f18, %f13;
    fma.rn.f32 %f14, %f26, %f18, %f14;

    add.u64 %rd22, %rd22, %rd14;
    add.u64 %rd21, %rd21, 4;
    bra LF8_DOT4;

LF8_DOT1:
    setp.ge.u64 %p5, %rd21, %rd5;
    @%p5 bra LF8_DOT_END;
    ld.global.nc.f32 %f15, [%rd22];
    shl.b64 %rd28, %rd21, 2;
    add.u64 %rd28, %rd10, %rd28;
    ld.shared.f32 %f19, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f20, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f21, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f22, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f23, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f24, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f25, [%rd28];
    add.u64 %rd28, %rd28, %rd9;
    ld.shared.f32 %f26, [%rd28];
    fma.rn.f32 %f7, %f19, %f15, %f7;
    fma.rn.f32 %f8, %f20, %f15, %f8;
    fma.rn.f32 %f9, %f21, %f15, %f9;
    fma.rn.f32 %f10, %f22, %f15, %f10;
    fma.rn.f32 %f11, %f23, %f15, %f11;
    fma.rn.f32 %f12, %f24, %f15, %f12;
    fma.rn.f32 %f13, %f25, %f15, %f13;
    fma.rn.f32 %f14, %f26, %f15, %f14;
    add.u64 %rd22, %rd22, %rd13;
    add.u64 %rd21, %rd21, 1;
    bra LF8_DOT1;
LF8_DOT_END:

    mov.u64 %rd25, %rd18;
    st.shared.f32 [%rd25], %f7;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f8;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f9;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f10;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f11;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f12;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f13;
    add.u64 %rd25, %rd25, %rd13;
    st.shared.f32 [%rd25], %f14;
    bar.sync 0;

    // ---- Phase B: Apply LSTM activations for b_local = tid.y, tid.y+4 ----
    setp.eq.u32 %p4, %r6, 0;
    sub.u64 %rd19, %rd4, 1;
    sub.u64 %rd19, %rd19, %rd20;
    selp.u64 %rd19, %rd20, %rd19, %p4; // t

    cvt.u64.u32 %rd21, %r1;
LF8_ACT_LOOP:
    setp.ge.u64 %p2, %rd21, 8;
    @%p2 bra LF8_NEXT;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra LF8_ACT_CONT;

    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd29, %rd16, %rd23;
    add.u64 %rd29, %rd29, %rd12;    // &smem_c[b_local * h + j]
    ld.shared.f32 %f2, [%rd29];     // c_prev
    add.u64 %rd23, %rd10, %rd23;
    add.u64 %rd23, %rd23, %rd12;    // &smem_h[b_local * h + j]

    mul.lo.u64 %rd24, %rd21, %rd13;
    add.u64 %rd24, %rd11, %rd24;
    add.u64 %rd24, %rd24, %rd12;
    ld.shared.f32 %f7, [%rd24];     // gh_i
    add.u64 %rd24, %rd24, %rd9;
    ld.shared.f32 %f8, [%rd24];     // gh_f
    add.u64 %rd24, %rd24, %rd9;
    ld.shared.f32 %f9, [%rd24];     // gh_g
    add.u64 %rd24, %rd24, %rd9;
    ld.shared.f32 %f10, [%rd24];    // gh_o

    mul.lo.u64 %rd25, %rd22, %rd4;
    add.u64 %rd25, %rd25, %rd19;    // bt
    shl.b64 %rd26, %rd5, 2;
    mul.lo.u64 %rd26, %rd25, %rd26;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_gi_all];
    add.u64 %rd27, %rd27, %rd26;

    ld.global.f32 %f28, [%rd27];
    add.f32 %f28, %f28, %f7;
    add.f32 %f28, %f28, %f3;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f31, %f41, %f28;    // iv

    add.u64 %rd27, %rd27, %rd9;
    ld.global.f32 %f28, [%rd27];
    add.f32 %f28, %f28, %f8;
    add.f32 %f28, %f28, %f4;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f32, %f41, %f28;    // fv

    add.u64 %rd27, %rd27, %rd9;
    ld.global.f32 %f28, [%rd27];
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

    add.u64 %rd27, %rd27, %rd9;
    ld.global.f32 %f28, [%rd27];
    add.f32 %f28, %f28, %f10;
    add.f32 %f28, %f28, %f6;
    neg.f32 %f28, %f28;
    max.f32 %f28, %f28, %f36;
    min.f32 %f28, %f28, %f37;
    mul.f32 %f28, %f28, %f40;
    ex2.approx.f32 %f28, %f28;
    add.f32 %f28, %f41, %f28;
    div.rn.f32 %f34, %f41, %f28;    // ov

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

    ld.param.u64 %rd26, [p_out_dim];
    ld.param.u64 %rd27, [p_dir_off];
    mul.lo.u64 %rd28, %rd25, %rd26;
    add.u64 %rd28, %rd28, %rd27;
    add.u64 %rd28, %rd28, %rd2;
    shl.b64 %rd28, %rd28, 2;
    ld.param.u64 %rd27, [p_layer_out];
    add.u64 %rd27, %rd27, %rd28;
    st.global.f32 [%rd27], %f1;
    st.shared.f32 [%rd23], %f1;
    st.shared.f32 [%rd29], %f2;

    @%p3 bra LF8_ACT_CONT;
    mul.lo.u64 %rd26, %rd22, %rd5;
    add.u64 %rd26, %rd26, %rd2;
    mul.lo.u64 %rd27, %rd20, %rd6;
    add.u64 %rd27, %rd27, %rd26;
    shl.b64 %rd27, %rd27, 2;
    ld.param.u64 %rd28, [p_i_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f31;
    ld.param.u64 %rd28, [p_f_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f32;
    ld.param.u64 %rd28, [p_g_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f33;
    ld.param.u64 %rd28, [p_o_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f34;
    ld.param.u64 %rd28, [p_tc_all];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f35;

    shl.b64 %rd28, %rd6, 2;
    add.u64 %rd27, %rd27, %rd28;
    ld.param.u64 %rd28, [p_all_h];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f1;
    ld.param.u64 %rd28, [p_all_c];
    add.u64 %rd28, %rd28, %rd27;
    st.global.f32 [%rd28], %f2;

LF8_ACT_CONT:
    add.u64 %rd21, %rd21, 4;
    bra LF8_ACT_LOOP;

LF8_NEXT:
    bar.sync 0;
    add.u64 %rd20, %rd20, 1;
    bra LF8_STEP;

LF8_FINISH:
    cvt.u64.u32 %rd21, %r1;
LF8_FIN_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra LF8_DONE;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra LF8_FIN_CONT;
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd23, %rd12;
    ld.param.u64 %rd25, [p_hn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF8_FIN_CN;
    add.u64 %rd26, %rd10, %rd23;
    ld.shared.f32 %f1, [%rd26];
    add.u64 %rd26, %rd25, %rd24;
    st.global.f32 [%rd26], %f1;
LF8_FIN_CN:
    ld.param.u64 %rd25, [p_cn];
    setp.eq.u64 %p2, %rd25, 0;
    @%p2 bra LF8_FIN_CONT;
    add.u64 %rd26, %rd16, %rd23;
    ld.shared.f32 %f2, [%rd26];
    add.u64 %rd26, %rd25, %rd24;
    st.global.f32 [%rd26], %f2;
LF8_FIN_CONT:
    add.u64 %rd21, %rd21, 4;
    bra LF8_FIN_LOOP;
LF8_DONE:
    ret;
}

// ============================================================================
// LSTM Backward (`B_TILE=8, K_SPLIT=4`, `block=(h, 4)`, 2x G-unroll, 40 KB smem)
// ============================================================================
.visible .entry ochre_lstm_seq_bwd_bt8_f32(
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
    .shared .f32 smem_dgh[4096];
    .shared .f32 smem_dh[1024];
    .shared .f32 smem_dc[1024];
    .shared .f32 smem_red[4096];
    .reg .pred %p<7>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<36>;
    .reg .f32 %f<36>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %tid.y;
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r0, 3;
    cvt.u64.u32 %rd1, %r3;
    cvt.u64.u32 %rd2, %r2;
    ld.param.u64 %rd3, [p_batch];
    ld.param.u64 %rd4, [p_seq_len];
    ld.param.u64 %rd5, [p_h];
    setp.ge.u64 %p1, %rd2, %rd5;
    @%p1 bra LB8_DONE;

    mul.lo.u64 %rd6, %rd3, %rd5;    // bh
    shl.b64 %rd9, %rd5, 2;          // h_bytes
    shl.b64 %rd10, %rd5, 2;         // h4 = 4 * h elements
    shl.b64 %rd11, %rd9, 2;         // h4_bytes = 4 * h_bytes (also step g -> g+4!)
    shl.b64 %rd12, %rd2, 2;         // j_bytes
    mov.u64 %rd13, smem_dgh;
    mov.u64 %rd14, smem_dh;
    mov.u64 %rd33, smem_dc;
    mov.u64 %rd15, smem_red;

    ld.param.u64 %rd16, [p_dh_next_io];
    setp.eq.u64 %p2, %rd16, 0;
    ld.param.u64 %rd34, [p_dc_next_io];
    setp.eq.u64 %p6, %rd34, 0;

    cvt.u64.u32 %rd21, %r1;
LB8_INIT:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra LB8_INIT_END;
    add.u64 %rd22, %rd1, %rd21;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f3, 0f00000000;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra LB8_INIT_ST;
    mul.lo.u64 %rd23, %rd22, %rd5;
    add.u64 %rd23, %rd23, %rd2;
    shl.b64 %rd23, %rd23, 2;
    @%p2 bra LB8_INIT_C;
    add.u64 %rd24, %rd16, %rd23;
    ld.global.f32 %f1, [%rd24];
LB8_INIT_C:
    @%p6 bra LB8_INIT_ST;
    add.u64 %rd24, %rd34, %rd23;
    ld.global.f32 %f3, [%rd24];
LB8_INIT_ST:
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd23, %rd12;
    add.u64 %rd24, %rd14, %rd23;
    st.shared.f32 [%rd24], %f1;
    add.u64 %rd24, %rd33, %rd23;
    st.shared.f32 [%rd24], %f3;
    add.u64 %rd21, %rd21, 4;
    bra LB8_INIT;
LB8_INIT_END:
    bar.sync 0;

    shl.b64 %rd18, %rd9, 3;         // 8 * h_bytes (step g -> g+8 AND stride_ks in smem_red!)
    cvt.u64.u32 %rd25, %r1;
    mul.lo.u64 %rd26, %rd25, %rd9;  // ks * h_bytes
    ld.param.u64 %rd19, [p_w_hh];
    add.u64 %rd19, %rd19, %rd26;
    add.u64 %rd19, %rd19, %rd12;

    mul.lo.u64 %rd27, %rd25, %rd18;
    add.u64 %rd28, %rd15, %rd27;
    add.u64 %rd28, %rd28, %rd12;    // smem_red Phase B write base

    ld.param.u32 %r5, [p_dir];
    mov.f32 %f10, 0f3F800000;
    mov.u64 %rd20, %rd4;
LB8_STEP:
    setp.eq.u64 %p1, %rd20, 0;
    @%p1 bra LB8_FINISH;
    sub.u64 %rd20, %rd20, 1;

    setp.eq.u32 %p3, %r5, 0;
    sub.u64 %rd29, %rd4, 1;
    sub.u64 %rd29, %rd29, %rd20;
    selp.u64 %rd29, %rd20, %rd29, %p3; // t

    // ---- Phase A: Gate backward for b_local = tid.y, tid.y+4 ----
    cvt.u64.u32 %rd21, %r1;
LB8_PA_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra LB8_PA_END;
    add.u64 %rd22, %rd1, %rd21;
    mul.lo.u64 %rd30, %rd21, %rd11;
    add.u64 %rd30, %rd13, %rd30;
    add.u64 %rd30, %rd30, %rd12;    // &smem_dgh[b_local * 4h + j]

    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra LB8_PA_ZERO;

    mul.lo.u64 %rd31, %rd21, %rd9;
    add.u64 %rd31, %rd31, %rd12;
    add.u64 %rd32, %rd14, %rd31;
    ld.shared.f32 %f1, [%rd32];     // dh_next
    add.u64 %rd32, %rd33, %rd31;
    ld.shared.f32 %f3, [%rd32];     // dc_next

    mul.lo.u64 %rd23, %rd22, %rd4;
    add.u64 %rd23, %rd23, %rd29;    // bt
    ld.param.u64 %rd24, [p_out_dim];
    ld.param.u64 %rd25, [p_dir_off];
    mul.lo.u64 %rd26, %rd23, %rd24;
    add.u64 %rd26, %rd26, %rd25;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_d_out];
    add.u64 %rd27, %rd27, %rd26;
    ld.global.f32 %f2, [%rd27];
    add.f32 %f2, %f2, %f1;

    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    mul.lo.u64 %rd25, %rd20, %rd6;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd25, %rd25, 2;

    ld.param.u64 %rd26, [p_all_c];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f4, [%rd26];
    ld.param.u64 %rd26, [p_i_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f5, [%rd26];
    ld.param.u64 %rd26, [p_f_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f6, [%rd26];
    ld.param.u64 %rd26, [p_g_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f7, [%rd26];
    ld.param.u64 %rd26, [p_o_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f8, [%rd26];
    ld.param.u64 %rd26, [p_tc_all];
    add.u64 %rd26, %rd26, %rd25;
    ld.global.f32 %f9, [%rd26];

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
    st.shared.f32 [%rd32], %f3;     // update smem_dc

    mul.lo.u64 %rd26, %rd23, %rd10;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_dg_all];
    add.u64 %rd27, %rd27, %rd26;
    st.global.f32 [%rd27], %f14;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f15;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f16;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f17;

    mul.lo.u64 %rd26, %rd20, %rd3;
    add.u64 %rd26, %rd26, %rd22;
    mul.lo.u64 %rd26, %rd26, %rd10;
    add.u64 %rd26, %rd26, %rd2;
    shl.b64 %rd26, %rd26, 2;
    ld.param.u64 %rd27, [p_dg_steps];
    add.u64 %rd27, %rd27, %rd26;
    st.global.f32 [%rd27], %f14;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f15;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f16;
    add.u64 %rd27, %rd27, %rd9;
    st.global.f32 [%rd27], %f17;

    st.shared.f32 [%rd30], %f14;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f15;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f16;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f17;
    bra LB8_PA_CONT;

LB8_PA_ZERO:
    mov.f32 %f14, 0f00000000;
    st.shared.f32 [%rd30], %f14;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f14;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f14;
    add.u64 %rd30, %rd30, %rd9;
    st.shared.f32 [%rd30], %f14;

LB8_PA_CONT:
    add.u64 %rd21, %rd21, 4;
    bra LB8_PA_LOOP;
LB8_PA_END:
    bar.sync 0;

    // ---- Phase B: K-split over g = ks, ks+4, ... < 4h, 2x G-unrolled ----
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.f32 %f22, 0f00000000;
    mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000;
    mov.f32 %f25, 0f00000000;

    cvt.u64.u32 %rd21, %r1;
    mov.u64 %rd22, %rd19;
LB8_DOT2:
    add.u64 %rd23, %rd21, 4;
    setp.ge.u64 %p4, %rd23, %rd10;
    @%p4 bra LB8_DOT1;

    add.u64 %rd24, %rd22, %rd11;
    ld.global.nc.f32 %f26, [%rd22];
    ld.global.nc.f32 %f27, [%rd24];

    shl.b64 %rd25, %rd21, 2;
    add.u64 %rd25, %rd13, %rd25;

    mov.u64 %rd26, %rd25;
    ld.shared.f32 %f28, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f29, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f30, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f31, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f32, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f33, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f34, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f35, [%rd26];
    fma.rn.f32 %f18, %f28, %f26, %f18;
    fma.rn.f32 %f19, %f29, %f26, %f19;
    fma.rn.f32 %f20, %f30, %f26, %f20;
    fma.rn.f32 %f21, %f31, %f26, %f21;
    fma.rn.f32 %f22, %f32, %f26, %f22;
    fma.rn.f32 %f23, %f33, %f26, %f23;
    fma.rn.f32 %f24, %f34, %f26, %f24;
    fma.rn.f32 %f25, %f35, %f26, %f25;

    add.u64 %rd26, %rd25, 16;
    ld.shared.f32 %f28, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f29, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f30, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f31, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f32, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f33, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f34, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f35, [%rd26];
    fma.rn.f32 %f18, %f28, %f27, %f18;
    fma.rn.f32 %f19, %f29, %f27, %f19;
    fma.rn.f32 %f20, %f30, %f27, %f20;
    fma.rn.f32 %f21, %f31, %f27, %f21;
    fma.rn.f32 %f22, %f32, %f27, %f22;
    fma.rn.f32 %f23, %f33, %f27, %f23;
    fma.rn.f32 %f24, %f34, %f27, %f24;
    fma.rn.f32 %f25, %f35, %f27, %f25;

    add.u64 %rd22, %rd22, %rd18;
    add.u64 %rd21, %rd21, 8;
    bra LB8_DOT2;

LB8_DOT1:
    setp.ge.u64 %p4, %rd21, %rd10;
    @%p4 bra LB8_DOT_END;
    ld.global.nc.f32 %f26, [%rd22];
    shl.b64 %rd26, %rd21, 2;
    add.u64 %rd26, %rd13, %rd26;
    ld.shared.f32 %f28, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f29, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f30, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f31, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f32, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f33, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f34, [%rd26];
    add.u64 %rd26, %rd26, %rd11;
    ld.shared.f32 %f35, [%rd26];
    fma.rn.f32 %f18, %f28, %f26, %f18;
    fma.rn.f32 %f19, %f29, %f26, %f19;
    fma.rn.f32 %f20, %f30, %f26, %f20;
    fma.rn.f32 %f21, %f31, %f26, %f21;
    fma.rn.f32 %f22, %f32, %f26, %f22;
    fma.rn.f32 %f23, %f33, %f26, %f23;
    fma.rn.f32 %f24, %f34, %f26, %f24;
    fma.rn.f32 %f25, %f35, %f26, %f25;
LB8_DOT_END:

    mov.u64 %rd25, %rd28;
    st.shared.f32 [%rd25], %f18;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f19;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f20;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f21;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f22;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f23;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f24;
    add.u64 %rd25, %rd25, %rd9;
    st.shared.f32 [%rd25], %f25;
    bar.sync 0;

    // ---- Phase C: Reduce 4 K-slices into smem_dh[b_local * h + j] ----
    cvt.u64.u32 %rd21, %r1;
LB8_PC_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra LB8_STEP;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra LB8_PC_CONT;

    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd24, %rd15, %rd23;
    add.u64 %rd24, %rd24, %rd12;
    ld.shared.f32 %f28, [%rd24];
    add.u64 %rd24, %rd24, %rd18;
    ld.shared.f32 %f29, [%rd24];
    add.u64 %rd24, %rd24, %rd18;
    ld.shared.f32 %f30, [%rd24];
    add.u64 %rd24, %rd24, %rd18;
    ld.shared.f32 %f31, [%rd24];
    add.f32 %f28, %f28, %f29;
    add.f32 %f30, %f30, %f31;
    add.f32 %f1, %f28, %f30;

    add.u64 %rd25, %rd14, %rd23;
    add.u64 %rd25, %rd25, %rd12;
    st.shared.f32 [%rd25], %f1;

LB8_PC_CONT:
    add.u64 %rd21, %rd21, 4;
    bra LB8_PC_LOOP;

LB8_FINISH:
    cvt.u64.u32 %rd21, %r1;
LB8_FIN_LOOP:
    setp.ge.u64 %p4, %rd21, 8;
    @%p4 bra LB8_DONE;
    add.u64 %rd22, %rd1, %rd21;
    setp.ge.u64 %p5, %rd22, %rd3;
    @%p5 bra LB8_FIN_CONT;
    mul.lo.u64 %rd24, %rd22, %rd5;
    add.u64 %rd24, %rd24, %rd2;
    shl.b64 %rd24, %rd24, 2;
    mul.lo.u64 %rd23, %rd21, %rd9;
    add.u64 %rd23, %rd23, %rd12;
    @%p2 bra LB8_FIN_DC;
    add.u64 %rd25, %rd14, %rd23;
    ld.shared.f32 %f1, [%rd25];
    add.u64 %rd25, %rd16, %rd24;
    st.global.f32 [%rd25], %f1;
LB8_FIN_DC:
    @%p6 bra LB8_FIN_CONT;
    add.u64 %rd25, %rd33, %rd23;
    ld.shared.f32 %f3, [%rd25];
    add.u64 %rd25, %rd34, %rd24;
    st.global.f32 [%rd25], %f3;
LB8_FIN_CONT:
    add.u64 %rd21, %rd21, 4;
    bra LB8_FIN_LOOP;
LB8_DONE:
    ret;
}
"#;
