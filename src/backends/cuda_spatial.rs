// OchreML 100% VRAM-Resident CUDA Backend for SpatialUNet & SpatialPPO (*≧ω≦*)
// Eliminates per-layer PCIe host<->VRAM round-trips by executing the entire 3-scale
// ResNet-UNet forward, backward, global gradient-norm clip, and AdamW step inside a
// single CudaVramSession using cuBLAS SGEMM, im2col/col2im, and universal sm_50 PTX kernels.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use crate::backends::cuda::CuDevicePtr;
use crate::backends::cuda_nn::{
    CudaCapturedGraph, CudaDeviceBuf, CudaVramSession, with_vram_session,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::cnn::Conv2d;
use crate::nn::dtype::DType;
use crate::rl::spatial_unet::{SpatialUNet, SpatialUNetOutput};

const GN_EPS: f32 = 1e-5;
const SILU_ACT_KIND: u32 = 4;
const BWD_LOSS_SCALE_F16: f32 = 1024.0;
const MAX_CACHED_INFER_PLANS: usize = 4;

#[inline]
fn spatial_gemm_dtype() -> DType {
    if std::env::var_os("OCHREML_SPATIAL_FP32").is_some() {
        DType::F32
    } else {
        DType::F16
    }
}

type CuModulePtr = *mut c_void;
type CuFuncPtr = *mut c_void;

#[derive(Clone, Copy)]
struct SpatialPtxFuncs {
    _module: CuModulePtr,
    gn2d_fwd: CuFuncPtr,
    gn2d_bwd_dx: CuFuncPtr,
    gn2d_bwd_gb: CuFuncPtr,
    add_spatial_bias: CuFuncPtr,
    sum_spatial_bias_bwd: CuFuncPtr,
    upsample2x_fwd: CuFuncPtr,
    upsample2x_bwd: CuFuncPtr,
    concat_ch: CuFuncPtr,
    split_ch_bwd: CuFuncPtr,
    gpool_concat_fwd: CuFuncPtr,
    gpool_bwd_dx: CuFuncPtr,
    gpool_bwd_ds: CuFuncPtr,
    scale_inplace: CuFuncPtr,
}

struct SendGraph(CudaCapturedGraph);
// SAFETY: `CudaCapturedGraph` is accessed exclusively under `SPATIAL_INFER_PLANS` Mutex
// while the owning CUDA context is bound by `CudaVramSession`.
unsafe impl Send for SendGraph {}

type SpatialInferKey = (usize, usize, usize, usize, usize, usize, usize, usize);

struct SpatialInferPlan {
    weight_version: u64,
    captured_workspace_ptr: CuDevicePtr,
    graph: Option<SendGraph>,
    d_params: Vec<CudaDeviceBuf>,
    d_grid: CudaDeviceBuf,
    d_scalars: CudaDeviceBuf,
    d_col: CudaDeviceBuf,
    d_ymat: CudaDeviceBuf,
    d_s_emb: CudaDeviceBuf,
    d_a64: CudaDeviceBuf,
    d_b64: CudaDeviceBuf,
    d_t64: CudaDeviceBuf,
    d_x64: CudaDeviceBuf,
    d_u64: CudaDeviceBuf,
    d_a32: CudaDeviceBuf,
    d_b32: CudaDeviceBuf,
    d_t32: CudaDeviceBuf,
    d_x32: CudaDeviceBuf,
    d_u32: CudaDeviceBuf,
    d_a16: CudaDeviceBuf,
    d_b16: CudaDeviceBuf,
    d_t16: CudaDeviceBuf,
    d_c16: CudaDeviceBuf,
    d_x16: CudaDeviceBuf,
    d_gfeat: CudaDeviceBuf,
    d_h128: CudaDeviceBuf,
    d_up32: CudaDeviceBuf,
    d_cat32: CudaDeviceBuf,
    d_up64: CudaDeviceBuf,
    d_cat64: CudaDeviceBuf,
    d_type_logits: CudaDeviceBuf,
    d_spatial_logits: CudaDeviceBuf,
    d_values: CudaDeviceBuf,
}

static SPATIAL_INFER_PLANS: OnceLock<Mutex<HashMap<SpatialInferKey, SpatialInferPlan>>> =
    OnceLock::new();

// SAFETY: CUDA module and function handles are opaque driver handles synchronized by `Mutex`
// and invoked only while the owning CUDA context is bound via `CudaVramSession`.
unsafe impl Send for SpatialPtxFuncs {}
// SAFETY: Read-only handles after load; access is serialized through `Mutex`.
unsafe impl Sync for SpatialPtxFuncs {}

static SPATIAL_PTX_MODULES: OnceLock<Mutex<HashMap<usize, Option<SpatialPtxFuncs>>>> =
    OnceLock::new();

// Universal `sm_50` PTX kernels (0 div.u64 / 0 rem.u64!) for GroupNorm2d,
// spatial bias broadcast/reduce, nearest-2x upsampling, channel concat/split, and global avg+max pool.
const OCHRE_SPATIAL_PTX: &str = r#"
.version 7.0
.target sm_50
.address_size 64

// ============================================================================
// 1. GroupNorm2d Forward: grid = batch * num_groups, block = 256 (0 inner div!)
// ============================================================================
.visible .entry ochre_gn2d_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_gamma,
    .param .u64 p_beta,
    .param .u64 p_out,
    .param .u64 p_mean,
    .param .u64 p_rstd,
    .param .u64 p_c,
    .param .u64 p_g,
    .param .u64 p_hw,
    .param .f32 p_eps,
    .param .u32 p_save_stats
)
{
    .shared .f32 smem_gnf[256];
    .reg .pred %p<6>;
    .reg .b32 %r<15>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<15>;

    mov.u32 %r4, %ctaid.x;         // bg = b * g + grp
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;         // bg u64
    ld.param.u64 %rd2, [p_c];
    ld.param.u64 %rd3, [p_g];
    ld.param.u64 %rd4, [p_hw];
    cvt.u32.u64 %r6, %rd2;         // c u32
    cvt.u32.u64 %r7, %rd3;         // g u32
    cvt.u32.u64 %r8, %rd4;         // hw u32

    div.u32 %r9, %r4, %r7;         // b = bg / g
    mul.lo.u32 %r10, %r9, %r7;
    sub.u32 %r9, %r4, %r10;        // grp = bg - b*g
    div.u32 %r10, %r6, %r7;        // c_per_g = c / g
    mul.lo.u32 %r11, %r9, %r10;    // c0 = grp * c_per_g

    cvt.u64.u32 %rd6, %r10;        // c_per_g u64
    mul.lo.u64 %rd8, %rd6, %rd4;   // group_size = c_per_g * hw
    mul.lo.u64 %rd9, %rd1, %rd8;   // base_elem = bg * group_size
    shl.b64 %rd9, %rd9, 2;         // base_bytes

    ld.param.u64 %rd10, [p_x];
    add.u64 %rd10, %rd10, %rd9;    // x_base

    // Pass 1: coalesced sum over group_size
    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd11, %r1;
GNF_SUM:
    setp.ge.u64 %p1, %rd11, %rd8;
    @%p1 bra GNF_SUM_RED;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd10, %rd12;
    ld.global.f32 %f2, [%rd12];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd11, %rd11, 256;
    bra GNF_SUM;

GNF_SUM_RED:
    mov.u64 %rd13, smem_gnf;
    cvt.u64.u32 %rd14, %r1;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd13, %rd14;
    st.shared.f32 [%rd14], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
GNF_S_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra GNF_MU;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra GNF_S_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd15, %r3;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd13, %rd15;
    ld.shared.f32 %f2, [%rd15];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd14], %f1;
GNF_S_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra GNF_S_TREE;

GNF_MU:
    ld.shared.f32 %f3, [%rd13];    // total_sum
    cvt.rn.f32.u64 %f4, %rd8;      // group_size_f32
    div.rn.f32 %f5, %f3, %f4;      // mu
    bar.sync 0;

    // Pass 2: coalesced variance over group_size
    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd11, %r1;
GNF_VAR:
    setp.ge.u64 %p1, %rd11, %rd8;
    @%p1 bra GNF_VAR_RED;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd10, %rd12;
    ld.global.f32 %f2, [%rd12];
    sub.f32 %f6, %f2, %f5;
    fma.rn.f32 %f1, %f6, %f6, %f1;
    add.u64 %rd11, %rd11, 256;
    bra GNF_VAR;

GNF_VAR_RED:
    st.shared.f32 [%rd14], %f1;
    bar.sync 0;

    mov.u32 %r2, 128;
GNF_V_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra GNF_STATS;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra GNF_V_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd15, %r3;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd13, %rd15;
    ld.shared.f32 %f2, [%rd15];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd14], %f1;
GNF_V_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra GNF_V_TREE;

GNF_STATS:
    ld.shared.f32 %f6, [%rd13];    // sq
    div.rn.f32 %f7, %f6, %f4;      // var
    ld.param.f32 %f8, [p_eps];
    add.f32 %f9, %f7, %f8;
    sqrt.rn.f32 %f9, %f9;
    mov.f32 %f10, 0f3F800000;
    div.rn.f32 %f11, %f10, %f9;    // rstd

    ld.param.u32 %r5, [p_save_stats];
    setp.ne.u32 %p3, %r1, 0;
    setp.eq.u32 %p4, %r5, 0;
    or.pred %p3, %p3, %p4;
    @%p3 bra GNF_NORM;
    shl.b64 %rd15, %rd1, 2;
    ld.param.u64 %rd16, [p_mean];
    add.u64 %rd16, %rd16, %rd15;
    st.global.f32 [%rd16], %f5;
    ld.param.u64 %rd16, [p_rstd];
    add.u64 %rd16, %rd16, %rd15;
    st.global.f32 [%rd16], %f11;

GNF_NORM:
    // Pass 3: outer loop ci in 0..c_per_g (0 divs, loads gamma/beta ONCE per channel!)
    ld.param.u64 %rd16, [p_out];
    add.u64 %rd16, %rd16, %rd9;    // out_base
    ld.param.u64 %rd17, [p_gamma];
    ld.param.u64 %rd18, [p_beta];
    shl.b64 %rd20, %rd4, 2;        // hw_bytes
    mov.u32 %r12, 0;               // ci = 0
GNF_CH_LOOP:
    setp.ge.u32 %p5, %r12, %r10;
    @%p5 bra GNF_DONE;
    add.u32 %r13, %r11, %r12;      // ch = c0 + ci
    cvt.u64.u32 %rd12, %r13;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd19, %rd17, %rd12;
    ld.global.nc.f32 %f12, [%rd19]; // gamma[ch]
    add.u64 %rd19, %rd18, %rd12;
    ld.global.nc.f32 %f13, [%rd19]; // beta[ch]

    cvt.u64.u32 %rd15, %r12;
    mul.lo.u64 %rd15, %rd15, %rd20; // ci * hw_bytes
    add.u64 %rd21, %rd10, %rd15;    // x_ch
    add.u64 %rd15, %rd16, %rd15;    // out_ch

    mov.u32 %r14, %r1;              // p = tid
GNF_P_LOOP:
    setp.ge.u32 %p1, %r14, %r8;
    @%p1 bra GNF_NEXT_CH;
    cvt.u64.u32 %rd12, %r14;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd19, %rd21, %rd12;
    ld.global.f32 %f2, [%rd19];
    sub.f32 %f14, %f2, %f5;
    mul.f32 %f14, %f14, %f11;       // xhat
    fma.rn.f32 %f14, %f14, %f12, %f13;
    add.u64 %rd19, %rd15, %rd12;
    st.global.f32 [%rd19], %f14;
    add.u32 %r14, %r14, 256;
    bra GNF_P_LOOP;
GNF_NEXT_CH:
    add.u32 %r12, %r12, 1;
    bra GNF_CH_LOOP;
GNF_DONE:
    ret;
}

// ============================================================================
// 2. GroupNorm2d Backward dx: grid = batch * num_groups, block = 256 (0 inner div!)
// ============================================================================
.visible .entry ochre_gn2d_bwd_dx_f32(
    .param .u64 p_x,
    .param .u64 p_dy,
    .param .u64 p_gamma,
    .param .u64 p_mean,
    .param .u64 p_rstd,
    .param .u64 p_dx,
    .param .u64 p_c,
    .param .u64 p_g,
    .param .u64 p_hw
)
{
    .shared .f32 smem_g1[256];
    .shared .f32 smem_g2[256];
    .reg .pred %p<4>;
    .reg .b32 %r<15>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<16>;

    mov.u32 %r4, %ctaid.x;         // bg
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_c];
    ld.param.u64 %rd3, [p_g];
    ld.param.u64 %rd4, [p_hw];
    cvt.u32.u64 %r6, %rd2;
    cvt.u32.u64 %r7, %rd3;
    cvt.u32.u64 %r8, %rd4;

    div.u32 %r9, %r4, %r7;
    mul.lo.u32 %r10, %r9, %r7;
    sub.u32 %r9, %r4, %r10;        // grp
    div.u32 %r10, %r6, %r7;        // c_per_g
    mul.lo.u32 %r11, %r9, %r10;    // c0

    cvt.u64.u32 %rd6, %r10;
    mul.lo.u64 %rd8, %rd6, %rd4;   // group_size
    mul.lo.u64 %rd9, %rd1, %rd8;
    shl.b64 %rd9, %rd9, 2;         // base_bytes
    shl.b64 %rd22, %rd4, 2;        // hw_bytes

    ld.param.u64 %rd10, [p_x];
    add.u64 %rd10, %rd10, %rd9;    // x_base
    ld.param.u64 %rd11, [p_dy];
    add.u64 %rd11, %rd11, %rd9;    // dy_base
    ld.param.u64 %rd12, [p_gamma];

    shl.b64 %rd13, %rd1, 2;
    ld.param.u64 %rd14, [p_mean];
    add.u64 %rd14, %rd14, %rd13;
    ld.global.f32 %f3, [%rd14];    // mu
    ld.param.u64 %rd14, [p_rstd];
    add.u64 %rd14, %rd14, %rd13;
    ld.global.f32 %f4, [%rd14];    // rstd

    mov.f32 %f1, 0f00000000;       // sum1 = sum(dy * gam)
    mov.f32 %f2, 0f00000000;       // sum2 = sum(dy * gam * xhat)
    mov.u32 %r12, 0;               // ci = 0
GNX_CH1:
    setp.ge.u32 %p3, %r12, %r10;
    @%p3 bra GNX_RED;
    add.u32 %r13, %r11, %r12;
    cvt.u64.u32 %rd16, %r13;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd12, %rd16;
    ld.global.nc.f32 %f5, [%rd17]; // gamma[ch]

    cvt.u64.u32 %rd15, %r12;
    mul.lo.u64 %rd15, %rd15, %rd22;
    add.u64 %rd20, %rd10, %rd15;   // x_ch
    add.u64 %rd23, %rd11, %rd15;   // dy_ch

    mov.u32 %r14, %r1;             // p = tid
GNX_P1:
    setp.ge.u32 %p1, %r14, %r8;
    @%p1 bra GNX_NEXT_CH1;
    cvt.u64.u32 %rd18, %r14;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd20, %rd18;
    ld.global.f32 %f6, [%rd19];    // x
    add.u64 %rd19, %rd23, %rd18;
    ld.global.f32 %f7, [%rd19];    // dy
    sub.f32 %f8, %f6, %f3;
    mul.f32 %f8, %f8, %f4;         // xhat
    mul.f32 %f9, %f7, %f5;         // dy * gamma
    add.f32 %f1, %f1, %f9;
    fma.rn.f32 %f2, %f9, %f8, %f2;
    add.u32 %r14, %r14, 256;
    bra GNX_P1;
GNX_NEXT_CH1:
    add.u32 %r12, %r12, 1;
    bra GNX_CH1;

GNX_RED:
    mov.u64 %rd16, smem_g1;
    mov.u64 %rd17, smem_g2;
    cvt.u64.u32 %rd18, %r1;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd16, %rd18;
    st.shared.f32 [%rd19], %f1;
    add.u64 %rd19, %rd17, %rd18;
    st.shared.f32 [%rd19], %f2;
    bar.sync 0;

    mov.u32 %r2, 128;
GNX_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra GNX_DX_INIT;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra GNX_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd20, %r3;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd19, %rd16, %rd20;
    ld.shared.f32 %f5, [%rd19];
    add.f32 %f1, %f1, %f5;
    add.u64 %rd19, %rd16, %rd18;
    st.shared.f32 [%rd19], %f1;

    add.u64 %rd19, %rd17, %rd20;
    ld.shared.f32 %f6, [%rd19];
    add.f32 %f2, %f2, %f6;
    add.u64 %rd19, %rd17, %rd18;
    st.shared.f32 [%rd19], %f2;
GNX_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra GNX_TREE;

GNX_DX_INIT:
    ld.shared.f32 %f10, [%rd16];   // total1
    ld.shared.f32 %f11, [%rd17];   // total2
    cvt.rn.f32.u64 %f12, %rd8;     // group_size_f32
    div.rn.f32 %f10, %f10, %f12;   // s1
    div.rn.f32 %f11, %f11, %f12;   // s2

    ld.param.u64 %rd21, [p_dx];
    add.u64 %rd21, %rd21, %rd9;    // dx_base
    mov.u32 %r12, 0;               // ci = 0
GNX_CH2:
    setp.ge.u32 %p3, %r12, %r10;
    @%p3 bra GNX_DONE;
    add.u32 %r13, %r11, %r12;
    cvt.u64.u32 %rd16, %r13;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd12, %rd16;
    ld.global.nc.f32 %f5, [%rd17]; // gamma[ch]

    cvt.u64.u32 %rd15, %r12;
    mul.lo.u64 %rd15, %rd15, %rd22;
    add.u64 %rd20, %rd10, %rd15;   // x_ch
    add.u64 %rd23, %rd11, %rd15;   // dy_ch
    add.u64 %rd16, %rd21, %rd15;   // dx_ch

    mov.u32 %r14, %r1;             // p = tid
GNX_P2:
    setp.ge.u32 %p1, %r14, %r8;
    @%p1 bra GNX_NEXT_CH2;
    cvt.u64.u32 %rd18, %r14;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd20, %rd18;
    ld.global.f32 %f6, [%rd19];    // x
    add.u64 %rd19, %rd23, %rd18;
    ld.global.f32 %f7, [%rd19];    // dy
    sub.f32 %f8, %f6, %f3;
    mul.f32 %f8, %f8, %f4;         // xhat
    mul.f32 %f13, %f7, %f5;        // dy * gam
    sub.f32 %f13, %f13, %f10;      // dy * gam - s1
    mul.f32 %f14, %f8, %f11;       // xhat * s2
    sub.f32 %f13, %f13, %f14;
    mul.f32 %f15, %f4, %f13;       // rstd * (...)
    add.u64 %rd19, %rd16, %rd18;
    st.global.f32 [%rd19], %f15;
    add.u32 %r14, %r14, 256;
    bra GNX_P2;
GNX_NEXT_CH2:
    add.u32 %r12, %r12, 1;
    bra GNX_CH2;
GNX_DONE:
    ret;
}

// ============================================================================
// 3. GroupNorm2d Backward dgamma/dbeta: grid = C, block = 256 (0 inner div!)
// ============================================================================
.visible .entry ochre_gn2d_bwd_gb_f32(
    .param .u64 p_x,
    .param .u64 p_dy,
    .param .u64 p_mean,
    .param .u64 p_rstd,
    .param .u64 p_dg,
    .param .u64 p_db,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_g,
    .param .u64 p_hw
)
{
    .shared .f32 smem_gb1[256];
    .shared .f32 smem_gb2[256];
    .reg .pred %p<4>;
    .reg .b32 %r<15>;
    .reg .b64 %rd<23>;
    .reg .f32 %f<10>;

    mov.u32 %r4, %ctaid.x;         // ch
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;         // ch u64
    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_g];
    ld.param.u64 %rd5, [p_hw];
    cvt.u32.u64 %r6, %rd2;         // batch u32
    cvt.u32.u64 %r7, %rd3;         // c u32
    cvt.u32.u64 %r8, %rd4;         // g u32
    cvt.u32.u64 %r9, %rd5;         // hw u32

    div.u32 %r10, %r7, %r8;        // c_per_g
    div.u32 %r11, %r4, %r10;       // grp = ch / c_per_g

    ld.param.u64 %rd9, [p_x];
    ld.param.u64 %rd10, [p_dy];
    ld.param.u64 %rd11, [p_mean];
    ld.param.u64 %rd12, [p_rstd];

    mov.f32 %f1, 0f00000000;       // dg
    mov.f32 %f2, 0f00000000;       // db
    mov.u32 %r12, 0;               // b = 0
GNGB_B_LOOP:
    setp.ge.u32 %p3, %r12, %r6;
    @%p3 bra GNGB_RED;

    mad.lo.u32 %r13, %r12, %r8, %r11; // bg = b * g + grp
    cvt.u64.u32 %rd16, %r13;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd11, %rd16;
    ld.global.nc.f32 %f3, [%rd17]; // mu
    add.u64 %rd17, %rd12, %rd16;
    ld.global.nc.f32 %f4, [%rd17]; // rstd

    mad.lo.u32 %r13, %r12, %r7, %r4; // b * c + ch
    mul.wide.u32 %rd18, %r13, %r9;   // (b * c + ch) * hw
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd21, %rd9, %rd18;      // x_plane
    add.u64 %rd22, %rd10, %rd18;     // dy_plane

    mov.u32 %r14, %r1;               // p = tid
GNGB_P_LOOP:
    setp.ge.u32 %p1, %r14, %r9;
    @%p1 bra GNGB_NEXT_B;
    cvt.u64.u32 %rd17, %r14;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd19, %rd21, %rd17;
    ld.global.f32 %f5, [%rd19];      // x
    add.u64 %rd19, %rd22, %rd17;
    ld.global.f32 %f6, [%rd19];      // dy
    sub.f32 %f7, %f5, %f3;
    mul.f32 %f7, %f7, %f4;           // xhat
    fma.rn.f32 %f1, %f6, %f7, %f1;
    add.f32 %f2, %f2, %f6;
    add.u32 %r14, %r14, 256;
    bra GNGB_P_LOOP;
GNGB_NEXT_B:
    add.u32 %r12, %r12, 1;
    bra GNGB_B_LOOP;

GNGB_RED:
    mov.u64 %rd16, smem_gb1;
    mov.u64 %rd17, smem_gb2;
    cvt.u64.u32 %rd18, %r1;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd16, %rd18;
    st.shared.f32 [%rd19], %f1;
    add.u64 %rd19, %rd17, %rd18;
    st.shared.f32 [%rd19], %f2;
    bar.sync 0;

    mov.u32 %r2, 128;
GNGB_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra GNGB_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra GNGB_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd20, %r3;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd19, %rd16, %rd20;
    ld.shared.f32 %f5, [%rd19];
    add.f32 %f1, %f1, %f5;
    add.u64 %rd19, %rd16, %rd18;
    st.shared.f32 [%rd19], %f1;

    add.u64 %rd19, %rd17, %rd20;
    ld.shared.f32 %f6, [%rd19];
    add.f32 %f2, %f2, %f6;
    add.u64 %rd19, %rd17, %rd18;
    st.shared.f32 [%rd19], %f2;
GNGB_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra GNGB_TREE;

GNGB_WRITE:
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra GNGB_DONE;
    shl.b64 %rd21, %rd1, 2;
    ld.param.u64 %rd19, [p_dg];
    add.u64 %rd19, %rd19, %rd21;
    st.global.f32 [%rd19], %f1;
    ld.param.u64 %rd19, [p_db];
    add.u64 %rd19, %rd19, %rd21;
    st.global.f32 [%rd19], %f2;
GNGB_DONE:
    ret;
}

// ============================================================================
// 4. Add spatial bias: y[bc * hw + p] += s_emb[bc] (u32 div)
// ============================================================================
.visible .entry ochre_add_spatial_bias_f32(
    .param .u64 p_y,
    .param .u64 p_s_emb,
    .param .u64 p_total,
    .param .u64 p_hw
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra ASB_DONE;

    ld.param.u64 %rd3, [p_hw];
    cvt.u32.u64 %r4, %rd3;
    div.u32 %r5, %r1, %r4;         // bc
    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd4, %rd4, 2;
    ld.param.u64 %rd5, [p_s_emb];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.nc.f32 %f1, [%rd5];

    shl.b64 %rd6, %rd1, 2;
    ld.param.u64 %rd5, [p_y];
    add.u64 %rd5, %rd5, %rd6;
    ld.global.f32 %f2, [%rd5];
    add.f32 %f2, %f2, %f1;
    st.global.f32 [%rd5], %f2;
ASB_DONE:
    ret;
}

// ============================================================================
// 5. Sum spatial bias backward: ds_emb[bc] += sum_p dy[bc * hw + p]
//    grid = batch * c, block = 128
// ============================================================================
.visible .entry ochre_sum_spatial_bias_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_ds_emb,
    .param .u64 p_bc_total,
    .param .u64 p_hw
)
{
    .shared .f32 smem_sb[128];
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
    .reg .f32 %f<4>;

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd1, %r4;
    ld.param.u64 %rd2, [p_bc_total];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SSB_DONE;

    ld.param.u64 %rd3, [p_hw];
    ld.param.u64 %rd4, [p_dy];
    mul.lo.u64 %rd5, %rd1, %rd3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd4, %rd4, %rd5;

    mov.f32 %f1, 0f00000000;
    cvt.u64.u32 %rd6, %r1;
SSB_LOOP:
    setp.ge.u64 %p1, %rd6, %rd3;
    @%p1 bra SSB_RED;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.f32 %f2, [%rd7];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd6, %rd6, 128;
    bra SSB_LOOP;

SSB_RED:
    mov.u64 %rd8, smem_sb;
    cvt.u64.u32 %rd9, %r1;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd8, %rd9;
    st.shared.f32 [%rd9], %f1;
    bar.sync 0;

    mov.u32 %r2, 64;
SSB_TREE:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra SSB_WRITE;
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra SSB_SYNC;
    add.u32 %r3, %r1, %r2;
    cvt.u64.u32 %rd10, %r3;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd8, %rd10;
    ld.shared.f32 %f2, [%rd10];
    add.f32 %f1, %f1, %f2;
    st.shared.f32 [%rd9], %f1;
SSB_SYNC:
    bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra SSB_TREE;

SSB_WRITE:
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra SSB_DONE;
    ld.param.u64 %rd10, [p_ds_emb];
    shl.b64 %rd7, %rd1, 2;
    add.u64 %rd10, %rd10, %rd7;
    ld.global.f32 %f3, [%rd10];
    add.f32 %f3, %f3, %f1;
    st.global.f32 [%rd10], %f3;
SSB_DONE:
    ret;
}

// ============================================================================
// 6. Nearest-2x Upsample Forward: [B, C, H, W] -> [B, C, 2H, 2W] (u32 div)
// ============================================================================
.visible .entry ochre_upsample2x_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_total_out,
    .param .u64 p_h,
    .param .u64 p_w
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<15>;
    .reg .b64 %rd<6>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_out];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra UPF_DONE;

    ld.param.u64 %rd3, [p_h];
    ld.param.u64 %rd4, [p_w];
    cvt.u32.u64 %r4, %rd3;         // h
    cvt.u32.u64 %r5, %rd4;         // w
    shl.b32 %r6, %r4, 1;           // oh = 2*h
    shl.b32 %r7, %r5, 1;           // ow = 2*w
    mul.lo.u32 %r8, %r6, %r7;      // out_plane
    div.u32 %r9, %r1, %r8;         // bc
    mul.lo.u32 %r14, %r9, %r8;
    sub.u32 %r10, %r1, %r14;       // rem
    div.u32 %r11, %r10, %r7;       // oy
    mul.lo.u32 %r14, %r11, %r7;
    sub.u32 %r12, %r10, %r14;      // ox
    shr.u32 %r11, %r11, 1;         // iy
    shr.u32 %r12, %r12, 1;         // ix

    mad.lo.u32 %r13, %r9, %r4, %r11; // bc*h + iy
    mul.wide.u32 %rd3, %r13, %r5;
    cvt.u64.u32 %rd4, %r12;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd5, [p_x];
    add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f1, [%rd5];

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd5, [p_out];
    add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %f1;
UPF_DONE:
    ret;
}

// ============================================================================
// 7. Nearest-2x Upsample Backward (2x2 sum-pool): [B, C, 2H, 2W] -> [B, C, H, W]
// ============================================================================
.visible .entry ochre_upsample2x_bwd_f32(
    .param .u64 p_dy,
    .param .u64 p_dx,
    .param .u64 p_total_in,
    .param .u64 p_h,
    .param .u64 p_w
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<15>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<5>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_in];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra UPB_DONE;

    ld.param.u64 %rd3, [p_h];
    ld.param.u64 %rd4, [p_w];
    cvt.u32.u64 %r4, %rd3;         // h
    cvt.u32.u64 %r5, %rd4;         // w
    mul.lo.u32 %r6, %r4, %r5;      // in_plane
    div.u32 %r7, %r1, %r6;         // bc
    mul.lo.u32 %r14, %r7, %r6;
    sub.u32 %r8, %r1, %r14;        // rem
    div.u32 %r9, %r8, %r5;         // iy
    mul.lo.u32 %r14, %r9, %r5;
    sub.u32 %r10, %r8, %r14;       // ix

    shl.b32 %r11, %r5, 1;          // ow = 2*w
    shl.b32 %r12, %r6, 2;          // out_plane = 4*in_plane
    mul.wide.u32 %rd3, %r7, %r12;  // bc * out_plane
    shl.b32 %r13, %r9, 1;          // 2*iy
    mul.lo.u32 %r13, %r13, %r11;
    shl.b32 %r14, %r10, 1;         // 2*ix
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd4, %r13;
    add.u64 %rd3, %rd3, %rd4;      // r0
    cvt.u64.u32 %rd5, %r11;        // ow u64
    add.u64 %rd4, %rd3, %rd5;      // r1 = r0 + ow

    ld.param.u64 %rd6, [p_dy];
    shl.b64 %rd3, %rd3, 2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd3, %rd6, %rd3;
    add.u64 %rd4, %rd6, %rd4;
    ld.global.nc.f32 %f1, [%rd3];
    ld.global.nc.f32 %f2, [%rd3+4];
    ld.global.nc.f32 %f3, [%rd4];
    ld.global.nc.f32 %f4, [%rd4+4];
    add.f32 %f1, %f1, %f2;
    add.f32 %f3, %f3, %f4;
    add.f32 %f1, %f1, %f3;

    shl.b64 %rd5, %rd1, 2;
    ld.param.u64 %rd6, [p_dx];
    add.u64 %rd6, %rd6, %rd5;
    st.global.f32 [%rd6], %f1;
UPB_DONE:
    ret;
}

// ============================================================================
// 8. Channel Concat: [B, Ca, HW] + [B, Cb, HW] -> [B, Ca+Cb, HW] (u32 div)
// ============================================================================
.visible .entry ochre_concat_ch_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u64 p_total_out,
    .param .u64 p_ca,
    .param .u64 p_cb,
    .param .u64 p_hw
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<13>;
    .reg .b64 %rd<7>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_out];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra CAT_DONE;

    ld.param.u64 %rd3, [p_ca];
    ld.param.u64 %rd4, [p_cb];
    ld.param.u64 %rd5, [p_hw];
    cvt.u32.u64 %r4, %rd3;         // ca
    cvt.u32.u64 %r5, %rd4;         // cb
    cvt.u32.u64 %r6, %rd5;         // hw
    mul.lo.u32 %r7, %r4, %r6;      // sa
    mul.lo.u32 %r8, %r5, %r6;      // sb
    add.u32 %r9, %r7, %r8;         // so
    div.u32 %r10, %r1, %r9;        // n
    mul.lo.u32 %r12, %r10, %r9;
    sub.u32 %r11, %r1, %r12;       // rem

    setp.ge.u32 %p2, %r11, %r7;
    @%p2 bra CAT_B;
    mul.wide.u32 %rd3, %r10, %r7;
    cvt.u64.u32 %rd4, %r11;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd6, [p_a];
    add.u64 %rd6, %rd6, %rd3;
    ld.global.nc.f32 %f1, [%rd6];
    bra CAT_STORE;

CAT_B:
    sub.u32 %r12, %r11, %r7;
    mul.wide.u32 %rd3, %r10, %r8;
    cvt.u64.u32 %rd4, %r12;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd6, [p_b];
    add.u64 %rd6, %rd6, %rd3;
    ld.global.nc.f32 %f1, [%rd6];

CAT_STORE:
    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd6, [p_out];
    add.u64 %rd6, %rd6, %rd3;
    st.global.f32 [%rd6], %f1;
CAT_DONE:
    ret;
}

// ============================================================================
// 9. Channel Split Backward: [B, Ca+Cb, HW] -> ([B, Ca, HW], [B, Cb, HW])
// ============================================================================
.visible .entry ochre_split_ch_bwd_f32(
    .param .u64 p_dcat,
    .param .u64 p_da,
    .param .u64 p_db,
    .param .u64 p_total_out,
    .param .u64 p_ca,
    .param .u64 p_cb,
    .param .u64 p_hw
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<13>;
    .reg .b64 %rd<7>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_out];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SPL_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd6, [p_dcat];
    add.u64 %rd6, %rd6, %rd3;
    ld.global.nc.f32 %f1, [%rd6];

    ld.param.u64 %rd3, [p_ca];
    ld.param.u64 %rd4, [p_cb];
    ld.param.u64 %rd5, [p_hw];
    cvt.u32.u64 %r4, %rd3;         // ca
    cvt.u32.u64 %r5, %rd4;         // cb
    cvt.u32.u64 %r6, %rd5;         // hw
    mul.lo.u32 %r7, %r4, %r6;      // sa
    mul.lo.u32 %r8, %r5, %r6;      // sb
    add.u32 %r9, %r7, %r8;         // so
    div.u32 %r10, %r1, %r9;        // n
    mul.lo.u32 %r12, %r10, %r9;
    sub.u32 %r11, %r1, %r12;       // rem

    setp.ge.u32 %p2, %r11, %r7;
    @%p2 bra SPL_B;
    mul.wide.u32 %rd3, %r10, %r7;
    cvt.u64.u32 %rd4, %r11;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd6, [p_da];
    add.u64 %rd6, %rd6, %rd3;
    st.global.f32 [%rd6], %f1;
    ret;

SPL_B:
    sub.u32 %r12, %r11, %r7;
    mul.wide.u32 %rd3, %r10, %r8;
    cvt.u64.u32 %rd4, %r12;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    ld.param.u64 %rd6, [p_db];
    add.u64 %rd6, %rd6, %rd3;
    st.global.f32 [%rd6], %f1;
SPL_DONE:
    ret;
}

// ============================================================================
// 10. Global Avg+Max Pool + Concat s_emb Forward: total = batch * (c + s_dim)
// ============================================================================
.visible .entry ochre_gpool_concat_fwd_f32(
    .param .u64 p_x,
    .param .u64 p_s_emb,
    .param .u64 p_out,
    .param .u64 p_argmax,
    .param .u64 p_batch,
    .param .u64 p_c,
    .param .u64 p_hw,
    .param .u64 p_s_dim
)
{
    .reg .pred %p<5>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<6>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;

    ld.param.u64 %rd2, [p_batch];
    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_s_dim];
    cvt.u32.u64 %r5, %rd2;         // batch
    cvt.u32.u64 %r6, %rd3;         // c
    cvt.u32.u64 %r7, %rd4;         // s_dim
    add.u32 %r8, %r6, %r7;         // stride = c + s_dim
    mul.lo.u32 %r9, %r5, %r8;      // total
    setp.ge.u32 %p1, %r1, %r9;
    @%p1 bra GPF_DONE;

    div.u32 %r10, %r1, %r8;        // b
    mul.lo.u32 %r15, %r10, %r8;
    sub.u32 %r11, %r1, %r15;       // k
    shl.b32 %r12, %r6, 1;          // 2*c
    add.u32 %r13, %r12, %r7;       // g_dim = 2*c + s_dim
    mul.lo.u32 %r14, %r10, %r13;   // b * g_dim
    ld.param.u64 %rd5, [p_out];

    setp.ge.u32 %p2, %r11, %r6;
    @%p2 bra GPF_SCALAR;

    // Channel k in 0..c: compute avg + max + argmax over hw
    ld.param.u64 %rd6, [p_hw];
    cvt.u32.u64 %r9, %rd6;         // hw u32
    mad.lo.u32 %r15, %r10, %r6, %r11; // bc = b * c + k
    mul.wide.u32 %rd7, %r15, %r9;
    shl.b64 %rd7, %rd7, 2;
    ld.param.u64 %rd8, [p_x];
    add.u64 %rd8, %rd8, %rd7;      // &x[bc * hw]

    ld.global.f32 %f1, [%rd8];     // sum = x[0]
    mov.f32 %f2, %f1;              // best_v = x[0]
    mov.u32 %r4, 0;                // best_i = 0
    mov.u32 %r5, 1;                // i = 1
GPF_LOOP:
    setp.ge.u32 %p3, %r5, %r9;
    @%p3 bra GPF_STORE_POOL;
    cvt.u64.u32 %rd9, %r5;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd8, %rd9;
    ld.global.f32 %f3, [%rd9];
    add.f32 %f1, %f1, %f3;
    setp.gt.f32 %p4, %f3, %f2;
    @!%p4 bra GPF_NEXT;
    mov.f32 %f2, %f3;
    mov.u32 %r4, %r5;
GPF_NEXT:
    add.u32 %r5, %r5, 1;
    bra GPF_LOOP;

GPF_STORE_POOL:
    cvt.rn.f32.u32 %f4, %r9;
    div.rn.f32 %f5, %f1, %f4;      // avg
    add.u32 %r5, %r14, %r11;       // b*g_dim + k
    cvt.u64.u32 %rd9, %r5;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;
    st.global.f32 [%rd9], %f5;

    add.u32 %r5, %r5, %r6;         // b*g_dim + c + k
    cvt.u64.u32 %rd9, %r5;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;
    st.global.f32 [%rd9], %f2;

    ld.param.u64 %rd10, [p_argmax];
    setp.eq.u64 %p3, %rd10, 0;
    @%p3 bra GPF_DONE;
    cvt.u64.u32 %rd11, %r15;
    shl.b64 %rd11, %rd11, 2;       // bc * 4 (u32)
    add.u64 %rd10, %rd10, %rd11;
    st.global.u32 [%rd10], %r4;
    ret;

GPF_SCALAR:
    sub.u32 %r5, %r11, %r6;        // s = k - c
    mad.lo.u32 %r15, %r10, %r7, %r5; // b * s_dim + s
    cvt.u64.u32 %rd9, %r15;
    shl.b64 %rd9, %rd9, 2;
    ld.param.u64 %rd10, [p_s_emb];
    add.u64 %rd10, %rd10, %rd9;
    ld.global.nc.f32 %f1, [%rd10];

    add.u32 %r15, %r14, %r12;
    add.u32 %r15, %r15, %r5;       // b*g_dim + 2*c + s
    cvt.u64.u32 %rd9, %r15;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd5, %rd9;
    st.global.f32 [%rd9], %f1;
GPF_DONE:
    ret;
}

// ============================================================================
// 11a. Global Pool Backward dx: total_x = batch * c * hw (u32 div)
// ============================================================================
.visible .entry ochre_gpool_bwd_dx_f32(
    .param .u64 p_dg,
    .param .u64 p_argmax,
    .param .u64 p_dx,
    .param .u64 p_total_x,
    .param .u64 p_c,
    .param .u64 p_hw,
    .param .u64 p_s_dim
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<9>;
    .reg .f32 %f<4>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_x];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra GPBX_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_hw];
    ld.param.u64 %rd5, [p_s_dim];
    cvt.u32.u64 %r4, %rd3;         // c
    cvt.u32.u64 %r5, %rd4;         // hw
    cvt.u32.u64 %r6, %rd5;         // s_dim

    div.u32 %r7, %r1, %r5;         // bc
    mul.lo.u32 %r15, %r7, %r5;
    sub.u32 %r8, %r1, %r15;        // p
    div.u32 %r9, %r7, %r4;         // b
    mul.lo.u32 %r15, %r9, %r4;
    sub.u32 %r10, %r7, %r15;       // ch

    shl.b32 %r11, %r4, 1;
    add.u32 %r11, %r11, %r6;       // g_dim = 2*c + s_dim
    mul.lo.u32 %r12, %r9, %r11;    // b * g_dim
    add.u32 %r13, %r12, %r10;      // b*g_dim + ch
    cvt.u64.u32 %rd6, %r13;
    shl.b64 %rd6, %rd6, 2;
    ld.param.u64 %rd7, [p_dg];
    add.u64 %rd8, %rd7, %rd6;
    ld.global.nc.f32 %f1, [%rd8];  // dg_avg
    cvt.rn.f32.u32 %f2, %r5;
    div.rn.f32 %f1, %f1, %f2;      // d_avg / hw

    ld.param.u64 %rd8, [p_argmax];
    cvt.u64.u32 %rd6, %r7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd8, %rd8, %rd6;
    ld.global.nc.u32 %r14, [%rd8];
    setp.ne.u32 %p2, %r8, %r14;
    @%p2 bra GPBX_STORE;

    add.u32 %r13, %r13, %r4;       // b*g_dim + c + ch
    cvt.u64.u32 %rd6, %r13;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd8, %rd7, %rd6;
    ld.global.nc.f32 %f3, [%rd8];  // dg_max
    add.f32 %f1, %f1, %f3;

GPBX_STORE:
    shl.b64 %rd6, %rd1, 2;
    ld.param.u64 %rd8, [p_dx];
    add.u64 %rd8, %rd8, %rd6;
    st.global.f32 [%rd8], %f1;
GPBX_DONE:
    ret;
}

// ============================================================================
// 11b. Global Pool Backward ds: total_s = batch * s_dim (u32 div)
// ============================================================================
.visible .entry ochre_gpool_bwd_ds_f32(
    .param .u64 p_dg,
    .param .u64 p_ds,
    .param .u64 p_total_s,
    .param .u64 p_c,
    .param .u64 p_s_dim
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<7>;
    .reg .f32 %f1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_total_s];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra GPBS_DONE;

    ld.param.u64 %rd3, [p_c];
    ld.param.u64 %rd4, [p_s_dim];
    cvt.u32.u64 %r4, %rd3;         // c
    cvt.u32.u64 %r5, %rd4;         // s_dim
    div.u32 %r6, %r1, %r5;         // b
    mul.lo.u32 %r11, %r6, %r5;
    sub.u32 %r7, %r1, %r11;        // s
    shl.b32 %r8, %r4, 1;           // 2*c
    add.u32 %r9, %r8, %r5;         // g_dim
    mad.lo.u32 %r10, %r6, %r9, %r8;
    add.u32 %r10, %r10, %r7;       // b*g_dim + 2*c + s
    cvt.u64.u32 %rd5, %r10;
    shl.b64 %rd5, %rd5, 2;
    ld.param.u64 %rd6, [p_dg];
    add.u64 %rd6, %rd6, %rd5;
    ld.global.nc.f32 %f1, [%rd6];

    shl.b64 %rd5, %rd1, 2;
    ld.param.u64 %rd6, [p_ds];
    add.u64 %rd6, %rd6, %rd5;
    st.global.f32 [%rd6], %f1;
GPBS_DONE:
    ret;
}

// ============================================================================
// 12. In-place f32 scaling: x[i] *= scale (for FP16 backward loss unscaling)
// ============================================================================
.visible .entry ochre_scale_inplace_f32(
    .param .u64 p_x,
    .param .f32 p_scale,
    .param .u64 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    cvt.u64.u32 %rd1, %r1;
    ld.param.u64 %rd2, [p_n];
    setp.ge.u64 %p1, %rd1, %rd2;
    @%p1 bra SCI_DONE;

    shl.b64 %rd3, %rd1, 2;
    ld.param.u64 %rd4, [p_x];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.param.f32 %f2, [p_scale];
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
SCI_DONE:
    ret;
}
"#;

fn get_spatial_ptx(sess: &CudaVramSession<'_>) -> OchreResult<SpatialPtxFuncs> {
    let ctx_key = sess.gpu_ctx_key();
    let map_mutex = SPATIAL_PTX_MODULES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_mutex
        .lock()
        .map_err(|_| OchreError::DeviceError("Spatial CUDA PTX mutex poisoned ( >_< )".into()))?;
    if let Some(entry) = map.get(&ctx_key) {
        return entry.ok_or_else(|| {
            OchreError::DeviceError("Spatial CUDA PTX module unavailable ( >_< )".into())
        });
    }
    let loaded = (|| {
        let module = sess.load_ptx_module(OCHRE_SPATIAL_PTX)?;
        Some(SpatialPtxFuncs {
            _module: module,
            gn2d_fwd: sess.get_ptx_function(module, "ochre_gn2d_fwd_f32")?,
            gn2d_bwd_dx: sess.get_ptx_function(module, "ochre_gn2d_bwd_dx_f32")?,
            gn2d_bwd_gb: sess.get_ptx_function(module, "ochre_gn2d_bwd_gb_f32")?,
            add_spatial_bias: sess.get_ptx_function(module, "ochre_add_spatial_bias_f32")?,
            sum_spatial_bias_bwd: sess
                .get_ptx_function(module, "ochre_sum_spatial_bias_bwd_f32")?,
            upsample2x_fwd: sess.get_ptx_function(module, "ochre_upsample2x_fwd_f32")?,
            upsample2x_bwd: sess.get_ptx_function(module, "ochre_upsample2x_bwd_f32")?,
            concat_ch: sess.get_ptx_function(module, "ochre_concat_ch_f32")?,
            split_ch_bwd: sess.get_ptx_function(module, "ochre_split_ch_bwd_f32")?,
            gpool_concat_fwd: sess.get_ptx_function(module, "ochre_gpool_concat_fwd_f32")?,
            gpool_bwd_dx: sess.get_ptx_function(module, "ochre_gpool_bwd_dx_f32")?,
            gpool_bwd_ds: sess.get_ptx_function(module, "ochre_gpool_bwd_ds_f32")?,
            scale_inplace: sess.get_ptx_function(module, "ochre_scale_inplace_f32")?,
        })
    })();
    map.insert(ctx_key, loaded);
    loaded.ok_or_else(|| {
        OchreError::DeviceError("Failed to load Spatial CUDA PTX kernels (´；ω；`)".into())
    })
}

fn scale_inplace_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_x: CuDevicePtr,
    mut scale: f32,
    n: usize,
) -> OchreResult<()> {
    let mut n_u64 = n as u64;
    let mut params: [*mut c_void; 3] = [
        (&mut d_x as *mut CuDevicePtr).cast(),
        (&mut scale as *mut f32).cast(),
        (&mut n_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.scale_inplace, n, 256, &mut params)
}

#[inline]
fn launch_1d(
    sess: &CudaVramSession<'_>,
    func: CuFuncPtr,
    total: usize,
    block_x: u32,
    params: &mut [*mut c_void],
) -> OchreResult<()> {
    if total == 0 {
        return Ok(());
    }
    let grid_x = total.div_ceil(block_x as usize) as u32;
    sess.launch_ptx_2d(func, grid_x, block_x, 1, params)
}

#[allow(clippy::too_many_arguments)]
fn gn2d_fwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_x: CuDevicePtr,
    mut d_gamma: CuDevicePtr,
    mut d_beta: CuDevicePtr,
    mut d_out: CuDevicePtr,
    mut d_mean: CuDevicePtr,
    mut d_rstd: CuDevicePtr,
    batch: usize,
    c: usize,
    g: usize,
    hw: usize,
    save_stats: bool,
) -> OchreResult<()> {
    let mut c_u64 = c as u64;
    let mut g_u64 = g as u64;
    let mut hw_u64 = hw as u64;
    let mut eps = GN_EPS;
    let mut ss = u32::from(save_stats);
    let mut params: [*mut c_void; 11] = [
        (&mut d_x as *mut CuDevicePtr).cast(),
        (&mut d_gamma as *mut CuDevicePtr).cast(),
        (&mut d_beta as *mut CuDevicePtr).cast(),
        (&mut d_out as *mut CuDevicePtr).cast(),
        (&mut d_mean as *mut CuDevicePtr).cast(),
        (&mut d_rstd as *mut CuDevicePtr).cast(),
        (&mut c_u64 as *mut u64).cast(),
        (&mut g_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
        (&mut eps as *mut f32).cast(),
        (&mut ss as *mut u32).cast(),
    ];
    sess.launch_ptx_2d(ptx.gn2d_fwd, (batch * g) as u32, 256, 1, &mut params)
}

#[allow(clippy::too_many_arguments)]
fn gn2d_bwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_x: CuDevicePtr,
    mut d_dy: CuDevicePtr,
    mut d_gamma: CuDevicePtr,
    mut d_mean: CuDevicePtr,
    mut d_rstd: CuDevicePtr,
    mut d_dx: CuDevicePtr,
    mut d_dg: CuDevicePtr,
    mut d_db: CuDevicePtr,
    batch: usize,
    c: usize,
    g: usize,
    hw: usize,
) -> OchreResult<()> {
    let mut b_u64 = batch as u64;
    let mut c_u64 = c as u64;
    let mut g_u64 = g as u64;
    let mut hw_u64 = hw as u64;
    let mut p_dx: [*mut c_void; 9] = [
        (&mut d_x as *mut CuDevicePtr).cast(),
        (&mut d_dy as *mut CuDevicePtr).cast(),
        (&mut d_gamma as *mut CuDevicePtr).cast(),
        (&mut d_mean as *mut CuDevicePtr).cast(),
        (&mut d_rstd as *mut CuDevicePtr).cast(),
        (&mut d_dx as *mut CuDevicePtr).cast(),
        (&mut c_u64 as *mut u64).cast(),
        (&mut g_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
    ];
    sess.launch_ptx_2d(ptx.gn2d_bwd_dx, (batch * g) as u32, 256, 1, &mut p_dx)?;

    let mut p_gb: [*mut c_void; 10] = [
        (&mut d_x as *mut CuDevicePtr).cast(),
        (&mut d_dy as *mut CuDevicePtr).cast(),
        (&mut d_mean as *mut CuDevicePtr).cast(),
        (&mut d_rstd as *mut CuDevicePtr).cast(),
        (&mut d_dg as *mut CuDevicePtr).cast(),
        (&mut d_db as *mut CuDevicePtr).cast(),
        (&mut b_u64 as *mut u64).cast(),
        (&mut c_u64 as *mut u64).cast(),
        (&mut g_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
    ];
    sess.launch_ptx_2d(ptx.gn2d_bwd_gb, c as u32, 256, 1, &mut p_gb)
}

fn add_spatial_bias_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_y: CuDevicePtr,
    mut d_s_emb: CuDevicePtr,
    batch: usize,
    c: usize,
    hw: usize,
) -> OchreResult<()> {
    let total = batch * c * hw;
    let mut t_u64 = total as u64;
    let mut hw_u64 = hw as u64;
    let mut params: [*mut c_void; 4] = [
        (&mut d_y as *mut CuDevicePtr).cast(),
        (&mut d_s_emb as *mut CuDevicePtr).cast(),
        (&mut t_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.add_spatial_bias, total, 256, &mut params)
}

fn sum_spatial_bias_bwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_dy: CuDevicePtr,
    mut d_ds_emb: CuDevicePtr,
    batch: usize,
    c: usize,
    hw: usize,
) -> OchreResult<()> {
    let bc = batch * c;
    let mut bc_u64 = bc as u64;
    let mut hw_u64 = hw as u64;
    let mut params: [*mut c_void; 4] = [
        (&mut d_dy as *mut CuDevicePtr).cast(),
        (&mut d_ds_emb as *mut CuDevicePtr).cast(),
        (&mut bc_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
    ];
    sess.launch_ptx_2d(ptx.sum_spatial_bias_bwd, bc as u32, 128, 1, &mut params)
}

#[allow(clippy::too_many_arguments)]
fn upsample2x_fwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_x: CuDevicePtr,
    mut d_out: CuDevicePtr,
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
) -> OchreResult<()> {
    let total_out = batch * c * (h * 2) * (w * 2);
    let mut t_u64 = total_out as u64;
    let mut h_u64 = h as u64;
    let mut w_u64 = w as u64;
    let mut params: [*mut c_void; 5] = [
        (&mut d_x as *mut CuDevicePtr).cast(),
        (&mut d_out as *mut CuDevicePtr).cast(),
        (&mut t_u64 as *mut u64).cast(),
        (&mut h_u64 as *mut u64).cast(),
        (&mut w_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.upsample2x_fwd, total_out, 256, &mut params)
}

#[allow(clippy::too_many_arguments)]
fn upsample2x_bwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_dy: CuDevicePtr,
    mut d_dx: CuDevicePtr,
    batch: usize,
    c: usize,
    h: usize,
    w: usize,
) -> OchreResult<()> {
    let total_in = batch * c * h * w;
    let mut t_u64 = total_in as u64;
    let mut h_u64 = h as u64;
    let mut w_u64 = w as u64;
    let mut params: [*mut c_void; 5] = [
        (&mut d_dy as *mut CuDevicePtr).cast(),
        (&mut d_dx as *mut CuDevicePtr).cast(),
        (&mut t_u64 as *mut u64).cast(),
        (&mut h_u64 as *mut u64).cast(),
        (&mut w_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.upsample2x_bwd, total_in, 256, &mut params)
}

#[allow(clippy::too_many_arguments)]
fn concat_ch_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_a: CuDevicePtr,
    mut d_b: CuDevicePtr,
    mut d_out: CuDevicePtr,
    batch: usize,
    ca: usize,
    cb: usize,
    hw: usize,
) -> OchreResult<()> {
    let total_out = batch * (ca + cb) * hw;
    let mut t_u64 = total_out as u64;
    let mut ca_u64 = ca as u64;
    let mut cb_u64 = cb as u64;
    let mut hw_u64 = hw as u64;
    let mut params: [*mut c_void; 7] = [
        (&mut d_a as *mut CuDevicePtr).cast(),
        (&mut d_b as *mut CuDevicePtr).cast(),
        (&mut d_out as *mut CuDevicePtr).cast(),
        (&mut t_u64 as *mut u64).cast(),
        (&mut ca_u64 as *mut u64).cast(),
        (&mut cb_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.concat_ch, total_out, 256, &mut params)
}

#[allow(clippy::too_many_arguments)]
fn split_ch_bwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_dcat: CuDevicePtr,
    mut d_da: CuDevicePtr,
    mut d_db: CuDevicePtr,
    batch: usize,
    ca: usize,
    cb: usize,
    hw: usize,
) -> OchreResult<()> {
    let total_out = batch * (ca + cb) * hw;
    let mut t_u64 = total_out as u64;
    let mut ca_u64 = ca as u64;
    let mut cb_u64 = cb as u64;
    let mut hw_u64 = hw as u64;
    let mut params: [*mut c_void; 7] = [
        (&mut d_dcat as *mut CuDevicePtr).cast(),
        (&mut d_da as *mut CuDevicePtr).cast(),
        (&mut d_db as *mut CuDevicePtr).cast(),
        (&mut t_u64 as *mut u64).cast(),
        (&mut ca_u64 as *mut u64).cast(),
        (&mut cb_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.split_ch_bwd, total_out, 256, &mut params)
}

#[allow(clippy::too_many_arguments)]
fn gpool_concat_fwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_x: CuDevicePtr,
    mut d_s_emb: CuDevicePtr,
    mut d_out: CuDevicePtr,
    mut d_argmax: CuDevicePtr,
    batch: usize,
    c: usize,
    hw: usize,
    s_dim: usize,
) -> OchreResult<()> {
    let mut b_u64 = batch as u64;
    let mut c_u64 = c as u64;
    let mut hw_u64 = hw as u64;
    let mut s_u64 = s_dim as u64;
    let mut params: [*mut c_void; 8] = [
        (&mut d_x as *mut CuDevicePtr).cast(),
        (&mut d_s_emb as *mut CuDevicePtr).cast(),
        (&mut d_out as *mut CuDevicePtr).cast(),
        (&mut d_argmax as *mut CuDevicePtr).cast(),
        (&mut b_u64 as *mut u64).cast(),
        (&mut c_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
        (&mut s_u64 as *mut u64).cast(),
    ];
    launch_1d(
        sess,
        ptx.gpool_concat_fwd,
        batch * (c + s_dim),
        256,
        &mut params,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpool_concat_bwd_dev(
    sess: &CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    mut d_dg: CuDevicePtr,
    mut d_argmax: CuDevicePtr,
    mut d_dx: CuDevicePtr,
    mut d_ds: CuDevicePtr,
    batch: usize,
    c: usize,
    hw: usize,
    s_dim: usize,
) -> OchreResult<()> {
    let total_x = batch * c * hw;
    let mut tx_u64 = total_x as u64;
    let mut c_u64 = c as u64;
    let mut hw_u64 = hw as u64;
    let mut s_u64 = s_dim as u64;
    let mut p_dx: [*mut c_void; 7] = [
        (&mut d_dg as *mut CuDevicePtr).cast(),
        (&mut d_argmax as *mut CuDevicePtr).cast(),
        (&mut d_dx as *mut CuDevicePtr).cast(),
        (&mut tx_u64 as *mut u64).cast(),
        (&mut c_u64 as *mut u64).cast(),
        (&mut hw_u64 as *mut u64).cast(),
        (&mut s_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.gpool_bwd_dx, total_x, 256, &mut p_dx)?;

    let total_s = batch * s_dim;
    let mut ts_u64 = total_s as u64;
    let mut p_ds: [*mut c_void; 5] = [
        (&mut d_dg as *mut CuDevicePtr).cast(),
        (&mut d_ds as *mut CuDevicePtr).cast(),
        (&mut ts_u64 as *mut u64).cast(),
        (&mut c_u64 as *mut u64).cast(),
        (&mut s_u64 as *mut u64).cast(),
    ];
    launch_1d(sess, ptx.gpool_bwd_ds, total_s, 256, &mut p_ds)
}

#[inline]
fn is_pointwise_1x1(c: &Conv2d) -> bool {
    c.kernel_size == (1, 1) && c.stride == (1, 1) && c.padding == (0, 0) && c.dilation == (1, 1)
}

#[allow(clippy::too_many_arguments)]
fn conv2d_fwd_dev(
    sess: &mut CudaVramSession<'_>,
    c: &Conv2d,
    d_in: CuDevicePtr,
    d_w: CuDevicePtr,
    d_bias: Option<CuDevicePtr>,
    d_out: CuDevicePtr,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    in_h: usize,
    in_w: usize,
) -> OchreResult<()> {
    let (oh, ow) = c.output_shape(in_h, in_w)?;
    let spatial = oh * ow;
    let total_rows = bs * spatial;
    let patch = c.in_channels * c.kernel_size.0 * c.kernel_size.1;
    let gemm_dt = spatial_gemm_dtype();
    if is_pointwise_1x1(c) {
        sess.nchw_to_nhwc_dev_f32(d_in, d_col, bs, c.in_channels, spatial)?;
    } else {
        sess.im2col_dev_f32(
            d_in,
            d_col,
            bs,
            c.in_channels,
            in_h,
            in_w,
            c.kernel_size.0,
            c.kernel_size.1,
            c.stride.0,
            c.stride.1,
            c.padding.0,
            c.padding.1,
            c.dilation.0,
            c.dilation.1,
            oh,
            ow,
        )?;
    }
    sess.sgemm_dev(
        total_rows,
        c.out_channels,
        patch,
        d_col,
        d_w,
        d_ymat,
        false,
        true,
        1.0,
        0.0,
        gemm_dt,
    )?;
    sess.nhwc_to_nchw_bias_dev_f32(
        d_ymat,
        d_bias.unwrap_or(0),
        d_out,
        bs,
        c.out_channels,
        spatial,
        d_bias.is_some(),
    )
}

#[allow(clippy::too_many_arguments)]
fn conv2d_bwd_dev(
    sess: &mut CudaVramSession<'_>,
    c: &Conv2d,
    d_x: CuDevicePtr,
    d_dy: CuDevicePtr,
    d_w: CuDevicePtr,
    d_dx: Option<CuDevicePtr>,
    d_dw: CuDevicePtr,
    d_db: Option<CuDevicePtr>,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    in_h: usize,
    in_w: usize,
) -> OchreResult<()> {
    let (oh, ow) = c.output_shape(in_h, in_w)?;
    let spatial = oh * ow;
    let total_rows = bs * spatial;
    let patch = c.in_channels * c.kernel_size.0 * c.kernel_size.1;
    let pointwise = is_pointwise_1x1(c);
    let gemm_dt = spatial_gemm_dtype();
    if pointwise {
        sess.nchw_to_nhwc_dev_f32(d_x, d_col, bs, c.in_channels, spatial)?;
    } else {
        sess.im2col_dev_f32(
            d_x,
            d_col,
            bs,
            c.in_channels,
            in_h,
            in_w,
            c.kernel_size.0,
            c.kernel_size.1,
            c.stride.0,
            c.stride.1,
            c.padding.0,
            c.padding.1,
            c.dilation.0,
            c.dilation.1,
            oh,
            ow,
        )?;
    }
    sess.nchw_to_nhwc_dev_f32(d_dy, d_ymat, bs, c.out_channels, spatial)?;
    sess.sgemm_dev(
        c.out_channels,
        patch,
        total_rows,
        d_ymat,
        d_col,
        d_dw,
        true,
        false,
        1.0,
        0.0,
        gemm_dt,
    )?;
    if let Some(db_ptr) = d_db {
        sess.sum_nchw_channel_dev_f32(d_dy, db_ptr, bs, c.out_channels, spatial)?;
    }
    if let Some(dx_ptr) = d_dx {
        sess.sgemm_dev(
            total_rows,
            patch,
            c.out_channels,
            d_ymat,
            d_w,
            d_col,
            false,
            false,
            1.0,
            0.0,
            gemm_dt,
        )?;
        if pointwise {
            sess.nhwc_to_nchw_bias_dev_f32(d_col, 0, dx_ptr, bs, c.in_channels, spatial, false)?;
        } else {
            sess.col2im_dev_f32(
                d_col,
                dx_ptr,
                bs,
                c.in_channels,
                in_h,
                in_w,
                c.kernel_size.0,
                c.kernel_size.1,
                c.stride.0,
                c.stride.1,
                c.padding.0,
                c.padding.1,
                c.dilation.0,
                c.dilation.1,
                oh,
                ow,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn linear_fwd_dev(
    sess: &mut CudaVramSession<'_>,
    d_x: CuDevicePtr,
    d_w: CuDevicePtr,
    d_b: CuDevicePtr,
    d_out: CuDevicePtr,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> OchreResult<()> {
    sess.sgemm_dev(
        batch,
        out_dim,
        in_dim,
        d_x,
        d_w,
        d_out,
        false,
        true,
        1.0,
        0.0,
        spatial_gemm_dtype(),
    )?;
    sess.add_bias_row_f32(d_out, d_b, batch, out_dim)
}

#[allow(clippy::too_many_arguments)]
fn linear_bwd_dev(
    sess: &mut CudaVramSession<'_>,
    d_x: CuDevicePtr,
    d_dy: CuDevicePtr,
    d_w: CuDevicePtr,
    d_dx: Option<CuDevicePtr>,
    d_dw: CuDevicePtr,
    d_db: CuDevicePtr,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> OchreResult<()> {
    let gemm_dt = spatial_gemm_dtype();
    if let Some(dx_ptr) = d_dx {
        sess.sgemm_dev(
            batch, in_dim, out_dim, d_dy, d_w, dx_ptr, false, false, 1.0, 0.0, gemm_dt,
        )?;
    }
    sess.sgemm_dev(
        out_dim, in_dim, batch, d_dy, d_x, d_dw, true, false, 1.0, 0.0, gemm_dt,
    )?;
    sess.sum_rows_f32(d_dy, d_db, batch, out_dim)
}

fn scratch_sizes(net: &SpatialUNet, max_bs: usize) -> (usize, usize) {
    let g = net.grid_size;
    let hw64 = g * g;
    let hw32 = (g / 2) * (g / 2);
    let hw16 = (g / 4) * (g / 4);
    let max_col = (max_bs * hw64 * (net.base_ch * 9))
        .max(max_bs * hw64 * (net.in_channels * 9))
        .max(max_bs * hw64 * (net.c32 + net.base_ch))
        .max(max_bs * hw32 * (net.c32 * 9))
        .max(max_bs * hw32 * (net.c16 + net.c32))
        .max(max_bs * hw16 * (net.c16 * 9));
    let max_ymat = (max_bs * hw64 * net.base_ch)
        .max(max_bs * hw64 * net.num_spatial_slots)
        .max(max_bs * hw32 * net.c32)
        .max(max_bs * hw16 * net.c16);
    (max_col, max_ymat)
}

#[allow(clippy::too_many_arguments)]
fn conv_gn_silu_infer_dev(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    conv: &Conv2d,
    groups: usize,
    d_x: CuDevicePtr,
    d_w: CuDevicePtr,
    d_g: CuDevicePtr,
    d_b: CuDevicePtr,
    d_tmp: CuDevicePtr,
    d_out: CuDevicePtr,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    in_h: usize,
    in_w: usize,
) -> OchreResult<()> {
    let (oh, ow) = conv.output_shape(in_h, in_w)?;
    let n = bs * conv.out_channels * oh * ow;
    conv2d_fwd_dev(
        sess, conv, d_x, d_w, None, d_tmp, d_col, d_ymat, bs, in_h, in_w,
    )?;
    gn2d_fwd_dev(
        sess,
        ptx,
        d_tmp,
        d_g,
        d_b,
        d_out,
        0,
        0,
        bs,
        conv.out_channels,
        groups,
        oh * ow,
        false,
    )?;
    sess.act_fwd_f32(d_out, d_out, n, SILU_ACT_KIND)
}

#[allow(clippy::too_many_arguments)]
fn resblock_infer_dev(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    conv1: &Conv2d,
    conv2: &Conv2d,
    groups: usize,
    d_x: CuDevicePtr,
    d_w1: CuDevicePtr,
    d_g1: CuDevicePtr,
    d_b1: CuDevicePtr,
    d_w2: CuDevicePtr,
    d_g2: CuDevicePtr,
    d_b2: CuDevicePtr,
    d_tmp1: CuDevicePtr,
    d_tmp2: CuDevicePtr,
    d_out: CuDevicePtr,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    h: usize,
    w: usize,
) -> OchreResult<()> {
    let c = conv1.out_channels;
    let hw = h * w;
    let n = bs * c * hw;
    conv2d_fwd_dev(
        sess, conv1, d_x, d_w1, None, d_tmp1, d_col, d_ymat, bs, h, w,
    )?;
    gn2d_fwd_dev(
        sess, ptx, d_tmp1, d_g1, d_b1, d_tmp2, 0, 0, bs, c, groups, hw, false,
    )?;
    sess.act_fwd_f32(d_tmp2, d_tmp2, n, SILU_ACT_KIND)?;
    conv2d_fwd_dev(
        sess, conv2, d_tmp2, d_w2, None, d_tmp1, d_col, d_ymat, bs, h, w,
    )?;
    gn2d_fwd_dev(
        sess, ptx, d_tmp1, d_g2, d_b2, d_out, 0, 0, bs, c, groups, hw, false,
    )?;
    sess.add_inplace_dev_f32(d_out, d_x, n)?;
    sess.act_fwd_f32(d_out, d_out, n, SILU_ACT_KIND)
}

fn run_infer_plan_ops(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    net: &SpatialUNet,
    plan: &SpatialInferPlan,
    batch: usize,
) -> OchreResult<()> {
    let p: Vec<CuDevicePtr> = plan.d_params.iter().map(CudaDeviceBuf::ptr).collect();
    let g = net.grid_size;
    let hw64 = g * g;
    let g32 = g / 2;
    let hw32 = g32 * g32;
    let g16 = g / 4;
    let hw16 = g16 * g16;
    let gdim = net.c16 * 2 + net.base_ch;

    // Scalar projection + SiLU
    linear_fwd_dev(
        sess,
        plan.d_scalars.ptr(),
        p[0],
        p[1],
        plan.d_s_emb.ptr(),
        batch,
        net.scalar_dim,
        net.base_ch,
    )?;
    sess.act_fwd_f32(
        plan.d_s_emb.ptr(),
        plan.d_s_emb.ptr(),
        batch * net.base_ch,
        SILU_ACT_KIND,
    )?;

    // Stem + spatial bias + enc64
    conv_gn_silu_infer_dev(
        sess,
        ptx,
        &net.stem.conv,
        net.stem.gn.num_groups,
        plan.d_grid.ptr(),
        p[2],
        p[3],
        p[4],
        plan.d_a64.ptr(),
        plan.d_b64.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g,
        g,
    )?;
    add_spatial_bias_dev(
        sess,
        ptx,
        plan.d_b64.ptr(),
        plan.d_s_emb.ptr(),
        batch,
        net.base_ch,
        hw64,
    )?;
    resblock_infer_dev(
        sess,
        ptx,
        &net.enc64.conv1,
        &net.enc64.conv2,
        net.enc64.gn1.num_groups,
        plan.d_b64.ptr(),
        p[5],
        p[6],
        p[7],
        p[8],
        p[9],
        p[10],
        plan.d_a64.ptr(),
        plan.d_t64.ptr(),
        plan.d_x64.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g,
        g,
    )?;

    // Down32 + enc32
    conv_gn_silu_infer_dev(
        sess,
        ptx,
        &net.down32.conv,
        net.down32.gn.num_groups,
        plan.d_x64.ptr(),
        p[11],
        p[12],
        p[13],
        plan.d_a32.ptr(),
        plan.d_b32.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g,
        g,
    )?;
    resblock_infer_dev(
        sess,
        ptx,
        &net.enc32.conv1,
        &net.enc32.conv2,
        net.enc32.gn1.num_groups,
        plan.d_b32.ptr(),
        p[14],
        p[15],
        p[16],
        p[17],
        p[18],
        p[19],
        plan.d_a32.ptr(),
        plan.d_t32.ptr(),
        plan.d_x32.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g32,
        g32,
    )?;

    // Down16 + bot16_a + bot16_b
    conv_gn_silu_infer_dev(
        sess,
        ptx,
        &net.down16.conv,
        net.down16.gn.num_groups,
        plan.d_x32.ptr(),
        p[20],
        p[21],
        p[22],
        plan.d_a16.ptr(),
        plan.d_b16.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g32,
        g32,
    )?;
    resblock_infer_dev(
        sess,
        ptx,
        &net.bot16_a.conv1,
        &net.bot16_a.conv2,
        net.bot16_a.gn1.num_groups,
        plan.d_b16.ptr(),
        p[23],
        p[24],
        p[25],
        p[26],
        p[27],
        p[28],
        plan.d_a16.ptr(),
        plan.d_t16.ptr(),
        plan.d_c16.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g16,
        g16,
    )?;
    resblock_infer_dev(
        sess,
        ptx,
        &net.bot16_b.conv1,
        &net.bot16_b.conv2,
        net.bot16_b.gn1.num_groups,
        plan.d_c16.ptr(),
        p[29],
        p[30],
        p[31],
        p[32],
        p[33],
        p[34],
        plan.d_a16.ptr(),
        plan.d_t16.ptr(),
        plan.d_x16.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g16,
        g16,
    )?;

    // Global heads (type_head + value_head)
    gpool_concat_fwd_dev(
        sess,
        ptx,
        plan.d_x16.ptr(),
        plan.d_s_emb.ptr(),
        plan.d_gfeat.ptr(),
        0,
        batch,
        net.c16,
        hw16,
        net.base_ch,
    )?;
    linear_fwd_dev(
        sess,
        plan.d_gfeat.ptr(),
        p[53],
        p[54],
        plan.d_h128.ptr(),
        batch,
        gdim,
        128,
    )?;
    sess.act_fwd_f32(
        plan.d_h128.ptr(),
        plan.d_h128.ptr(),
        batch * 128,
        SILU_ACT_KIND,
    )?;
    linear_fwd_dev(
        sess,
        plan.d_h128.ptr(),
        p[55],
        p[56],
        plan.d_type_logits.ptr(),
        batch,
        128,
        net.num_actions,
    )?;

    linear_fwd_dev(
        sess,
        plan.d_gfeat.ptr(),
        p[57],
        p[58],
        plan.d_h128.ptr(),
        batch,
        gdim,
        128,
    )?;
    sess.act_fwd_f32(
        plan.d_h128.ptr(),
        plan.d_h128.ptr(),
        batch * 128,
        SILU_ACT_KIND,
    )?;
    linear_fwd_dev(
        sess,
        plan.d_h128.ptr(),
        p[59],
        p[60],
        plan.d_values.ptr(),
        batch,
        128,
        1,
    )?;

    // UNet decoder 16 -> 32
    upsample2x_fwd_dev(
        sess,
        ptx,
        plan.d_x16.ptr(),
        plan.d_up32.ptr(),
        batch,
        net.c16,
        g16,
        g16,
    )?;
    concat_ch_dev(
        sess,
        ptx,
        plan.d_up32.ptr(),
        plan.d_x32.ptr(),
        plan.d_cat32.ptr(),
        batch,
        net.c16,
        net.c32,
        hw32,
    )?;
    conv_gn_silu_infer_dev(
        sess,
        ptx,
        &net.up32_proj.conv,
        net.up32_proj.gn.num_groups,
        plan.d_cat32.ptr(),
        p[35],
        p[36],
        p[37],
        plan.d_a32.ptr(),
        plan.d_b32.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g32,
        g32,
    )?;
    resblock_infer_dev(
        sess,
        ptx,
        &net.dec32.conv1,
        &net.dec32.conv2,
        net.dec32.gn1.num_groups,
        plan.d_b32.ptr(),
        p[38],
        p[39],
        p[40],
        p[41],
        p[42],
        p[43],
        plan.d_a32.ptr(),
        plan.d_t32.ptr(),
        plan.d_u32.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g32,
        g32,
    )?;

    // UNet decoder 32 -> 64
    upsample2x_fwd_dev(
        sess,
        ptx,
        plan.d_u32.ptr(),
        plan.d_up64.ptr(),
        batch,
        net.c32,
        g32,
        g32,
    )?;
    concat_ch_dev(
        sess,
        ptx,
        plan.d_up64.ptr(),
        plan.d_x64.ptr(),
        plan.d_cat64.ptr(),
        batch,
        net.c32,
        net.base_ch,
        hw64,
    )?;
    conv_gn_silu_infer_dev(
        sess,
        ptx,
        &net.up64_proj.conv,
        net.up64_proj.gn.num_groups,
        plan.d_cat64.ptr(),
        p[44],
        p[45],
        p[46],
        plan.d_a64.ptr(),
        plan.d_b64.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g,
        g,
    )?;
    resblock_infer_dev(
        sess,
        ptx,
        &net.dec64.conv1,
        &net.dec64.conv2,
        net.dec64.gn1.num_groups,
        plan.d_b64.ptr(),
        p[47],
        p[48],
        p[49],
        p[50],
        p[51],
        p[52],
        plan.d_a64.ptr(),
        plan.d_t64.ptr(),
        plan.d_u64.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g,
        g,
    )?;

    // Spatial 1x1 head
    conv2d_fwd_dev(
        sess,
        &net.spatial_head,
        plan.d_u64.ptr(),
        p[61],
        Some(p[62]),
        plan.d_spatial_logits.ptr(),
        plan.d_col.ptr(),
        plan.d_ymat.ptr(),
        batch,
        g,
        g,
    )
}

/// Executes `SpatialUNet::forward_infer` 100% resident in CUDA VRAM with FP16 Tensor Cores,
/// O(1) `weight_version` cache invalidation (0 CPU hashing), and persistent CUDA Graph replay (*≧ω≦*).
pub(crate) fn cuda_spatial_unet_infer(
    gpu_id: usize,
    net: &SpatialUNet,
    grid: &[f32],
    scalars: &[f32],
    batch: usize,
) -> Option<OchreResult<SpatialUNetOutput>> {
    with_vram_session(gpu_id, |sess| {
        let ptx = get_spatial_ptx(sess)?;
        let g = net.grid_size;
        let hw64 = g * g;
        let g32 = g / 2;
        let hw32 = g32 * g32;
        let g16 = g / 4;
        let hw16 = g16 * g16;
        let gdim = net.c16 * 2 + net.base_ch;
        let key: SpatialInferKey = (
            sess.gpu_ctx_key(),
            net.in_channels,
            g,
            net.scalar_dim,
            net.num_actions,
            net.num_spatial_slots,
            net.base_ch,
            batch,
        );

        let plans_mutex = SPATIAL_INFER_PLANS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut plans = plans_mutex.lock().map_err(|_| {
            OchreError::DeviceError("Spatial infer cache mutex poisoned ( >_< )".into())
        })?;

        if !plans.contains_key(&key) {
            if plans.len() >= MAX_CACHED_INFER_PLANS {
                plans.clear();
            }
            let (max_col, max_ymat) = scratch_sizes(net, batch);
            let params = net.named_params();
            let mut d_params = Vec::with_capacity(params.len());
            for &(_, slice) in &params {
                d_params.push(sess.upload_f32(slice)?);
            }
            plans.insert(
                key,
                SpatialInferPlan {
                    weight_version: net.weight_version,
                    captured_workspace_ptr: 0,
                    graph: None,
                    d_params,
                    d_grid: sess.alloc_f32(batch * net.in_channels * hw64)?,
                    d_scalars: sess.alloc_f32(batch * net.scalar_dim)?,
                    d_col: sess.alloc_f32(max_col)?,
                    d_ymat: sess.alloc_f32(max_ymat)?,
                    d_s_emb: sess.alloc_f32(batch * net.base_ch)?,
                    d_a64: sess.alloc_f32(batch * net.base_ch * hw64)?,
                    d_b64: sess.alloc_f32(batch * net.base_ch * hw64)?,
                    d_t64: sess.alloc_f32(batch * net.base_ch * hw64)?,
                    d_x64: sess.alloc_f32(batch * net.base_ch * hw64)?,
                    d_u64: sess.alloc_f32(batch * net.base_ch * hw64)?,
                    d_a32: sess.alloc_f32(batch * net.c32 * hw32)?,
                    d_b32: sess.alloc_f32(batch * net.c32 * hw32)?,
                    d_t32: sess.alloc_f32(batch * net.c32 * hw32)?,
                    d_x32: sess.alloc_f32(batch * net.c32 * hw32)?,
                    d_u32: sess.alloc_f32(batch * net.c32 * hw32)?,
                    d_a16: sess.alloc_f32(batch * net.c16 * hw16)?,
                    d_b16: sess.alloc_f32(batch * net.c16 * hw16)?,
                    d_t16: sess.alloc_f32(batch * net.c16 * hw16)?,
                    d_c16: sess.alloc_f32(batch * net.c16 * hw16)?,
                    d_x16: sess.alloc_f32(batch * net.c16 * hw16)?,
                    d_gfeat: sess.alloc_f32(batch * gdim)?,
                    d_h128: sess.alloc_f32(batch * 128)?,
                    d_up32: sess.alloc_f32(batch * net.c16 * hw32)?,
                    d_cat32: sess.alloc_f32(batch * (net.c16 + net.c32) * hw32)?,
                    d_up64: sess.alloc_f32(batch * net.c32 * hw64)?,
                    d_cat64: sess.alloc_f32(batch * (net.c32 + net.base_ch) * hw64)?,
                    d_type_logits: sess.alloc_f32(batch * net.num_actions)?,
                    d_spatial_logits: sess.alloc_f32(batch * net.num_spatial_slots * hw64)?,
                    d_values: sess.alloc_f32(batch)?,
                },
            );
        }

        let plan = plans.get_mut(&key).ok_or_else(|| {
            OchreError::DeviceError("Spatial infer plan missing after insert ( >_< )".into())
        })?;

        // Sync weights in-place ONLY when `weight_version` changed (graph pointers stay valid!).
        if plan.weight_version != net.weight_version {
            for (dst, &(_, slice)) in plan.d_params.iter().zip(net.named_params().iter()) {
                sess.htod_f32(dst, slice)?;
            }
            plan.weight_version = net.weight_version;
        }

        sess.htod_f32(&plan.d_grid, grid)?;
        sess.htod_f32(&plan.d_scalars, scalars)?;

        // Replay captured CUDA Graph when workspace pointer is unchanged; otherwise warm up + capture.
        let cur_ws = sess.workspace_ptr();
        if let Some(ref sg) = plan.graph
            && plan.captured_workspace_ptr == cur_ws
        {
            sess.launch_graph(&sg.0)?;
        } else {
            plan.graph = None;
            run_infer_plan_ops(sess, &ptx, net, plan, batch)?;
            let ws_after = sess.workspace_ptr();
            if let Some(captured) =
                sess.capture_graph(|s| run_infer_plan_ops(s, &ptx, net, plan, batch))
                && sess.workspace_ptr() == ws_after
            {
                plan.captured_workspace_ptr = ws_after;
                plan.graph = Some(SendGraph(captured));
            }
        }

        // Download ONLY outputs
        let mut type_logits = vec![0.0f32; batch * net.num_actions];
        let mut spatial_logits = vec![0.0f32; batch * net.num_spatial_slots * hw64];
        let mut values = vec![0.0f32; batch];
        sess.dtoh_f32(&mut type_logits, &plan.d_type_logits)?;
        sess.dtoh_f32(&mut spatial_logits, &plan.d_spatial_logits)?;
        sess.dtoh_f32(&mut values, &plan.d_values)?;

        Ok(SpatialUNetOutput {
            type_logits,
            spatial_logits,
            values,
        })
    })
}

/// Device-resident activation buffers for a `ConvGnSilu` block during training.
struct DevConvGnCache {
    c_out: CudaDeviceBuf,
    mean: CudaDeviceBuf,
    rstd: CudaDeviceBuf,
    pre_silu: CudaDeviceBuf,
    out: CudaDeviceBuf,
}

impl DevConvGnCache {
    fn alloc(
        sess: &CudaVramSession<'_>,
        max_bs: usize,
        out_c: usize,
        groups: usize,
        oh: usize,
        ow: usize,
    ) -> OchreResult<Self> {
        let n = max_bs * out_c * oh * ow;
        Ok(Self {
            c_out: sess.alloc_f32(n)?,
            mean: sess.alloc_f32(max_bs * groups)?,
            rstd: sess.alloc_f32(max_bs * groups)?,
            pre_silu: sess.alloc_f32(n)?,
            out: sess.alloc_f32(n)?,
        })
    }
}

/// Device-resident activation buffers for a `ResBlock2d` during training.
struct DevResCache {
    c1: CudaDeviceBuf,
    mean1: CudaDeviceBuf,
    rstd1: CudaDeviceBuf,
    pre_silu1: CudaDeviceBuf,
    h1: CudaDeviceBuf,
    c2: CudaDeviceBuf,
    mean2: CudaDeviceBuf,
    rstd2: CudaDeviceBuf,
    pre_silu2: CudaDeviceBuf,
    out: CudaDeviceBuf,
}

impl DevResCache {
    fn alloc(
        sess: &CudaVramSession<'_>,
        max_bs: usize,
        c: usize,
        groups: usize,
        h: usize,
        w: usize,
    ) -> OchreResult<Self> {
        let n = max_bs * c * h * w;
        Ok(Self {
            c1: sess.alloc_f32(n)?,
            mean1: sess.alloc_f32(max_bs * groups)?,
            rstd1: sess.alloc_f32(max_bs * groups)?,
            pre_silu1: sess.alloc_f32(n)?,
            h1: sess.alloc_f32(n)?,
            c2: sess.alloc_f32(n)?,
            mean2: sess.alloc_f32(max_bs * groups)?,
            rstd2: sess.alloc_f32(max_bs * groups)?,
            pre_silu2: sess.alloc_f32(n)?,
            out: sess.alloc_f32(n)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn conv_gn_silu_train_fwd(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    conv: &Conv2d,
    groups: usize,
    d_x: CuDevicePtr,
    d_w: CuDevicePtr,
    d_g: CuDevicePtr,
    d_b: CuDevicePtr,
    c: &DevConvGnCache,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    in_h: usize,
    in_w: usize,
) -> OchreResult<()> {
    let (oh, ow) = conv.output_shape(in_h, in_w)?;
    let n = bs * conv.out_channels * oh * ow;
    conv2d_fwd_dev(
        sess,
        conv,
        d_x,
        d_w,
        None,
        c.c_out.ptr(),
        d_col,
        d_ymat,
        bs,
        in_h,
        in_w,
    )?;
    gn2d_fwd_dev(
        sess,
        ptx,
        c.c_out.ptr(),
        d_g,
        d_b,
        c.pre_silu.ptr(),
        c.mean.ptr(),
        c.rstd.ptr(),
        bs,
        conv.out_channels,
        groups,
        oh * ow,
        true,
    )?;
    sess.act_fwd_f32(c.pre_silu.ptr(), c.out.ptr(), n, SILU_ACT_KIND)
}

#[allow(clippy::too_many_arguments)]
fn conv_gn_silu_train_bwd(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    conv: &Conv2d,
    groups: usize,
    d_x: CuDevicePtr,
    d_dy: CuDevicePtr,
    d_w: CuDevicePtr,
    d_g: CuDevicePtr,
    c: &DevConvGnCache,
    d_dx: Option<CuDevicePtr>,
    d_dw: CuDevicePtr,
    d_dg: CuDevicePtr,
    d_db: CuDevicePtr,
    d_tmp1: CuDevicePtr,
    d_tmp2: CuDevicePtr,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    in_h: usize,
    in_w: usize,
) -> OchreResult<()> {
    let (oh, ow) = conv.output_shape(in_h, in_w)?;
    let n = bs * conv.out_channels * oh * ow;
    sess.act_bwd_f32(c.pre_silu.ptr(), 0, d_dy, d_tmp1, n, SILU_ACT_KIND)?;
    gn2d_bwd_dev(
        sess,
        ptx,
        c.c_out.ptr(),
        d_tmp1,
        d_g,
        c.mean.ptr(),
        c.rstd.ptr(),
        d_tmp2,
        d_dg,
        d_db,
        bs,
        conv.out_channels,
        groups,
        oh * ow,
    )?;
    conv2d_bwd_dev(
        sess, conv, d_x, d_tmp2, d_w, d_dx, d_dw, None, d_col, d_ymat, bs, in_h, in_w,
    )
}

#[allow(clippy::too_many_arguments)]
fn resblock_train_fwd(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    conv1: &Conv2d,
    conv2: &Conv2d,
    groups: usize,
    d_x: CuDevicePtr,
    d_w1: CuDevicePtr,
    d_g1: CuDevicePtr,
    d_b1: CuDevicePtr,
    d_w2: CuDevicePtr,
    d_g2: CuDevicePtr,
    d_b2: CuDevicePtr,
    c: &DevResCache,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    h: usize,
    w: usize,
) -> OchreResult<()> {
    let ch = conv1.out_channels;
    let hw = h * w;
    let n = bs * ch * hw;
    conv2d_fwd_dev(
        sess,
        conv1,
        d_x,
        d_w1,
        None,
        c.c1.ptr(),
        d_col,
        d_ymat,
        bs,
        h,
        w,
    )?;
    gn2d_fwd_dev(
        sess,
        ptx,
        c.c1.ptr(),
        d_g1,
        d_b1,
        c.pre_silu1.ptr(),
        c.mean1.ptr(),
        c.rstd1.ptr(),
        bs,
        ch,
        groups,
        hw,
        true,
    )?;
    sess.act_fwd_f32(c.pre_silu1.ptr(), c.h1.ptr(), n, SILU_ACT_KIND)?;
    conv2d_fwd_dev(
        sess,
        conv2,
        c.h1.ptr(),
        d_w2,
        None,
        c.c2.ptr(),
        d_col,
        d_ymat,
        bs,
        h,
        w,
    )?;
    gn2d_fwd_dev(
        sess,
        ptx,
        c.c2.ptr(),
        d_g2,
        d_b2,
        c.pre_silu2.ptr(),
        c.mean2.ptr(),
        c.rstd2.ptr(),
        bs,
        ch,
        groups,
        hw,
        true,
    )?;
    sess.add_inplace_dev_f32(c.pre_silu2.ptr(), d_x, n)?;
    sess.act_fwd_f32(c.pre_silu2.ptr(), c.out.ptr(), n, SILU_ACT_KIND)
}

#[allow(clippy::too_many_arguments)]
fn resblock_train_bwd(
    sess: &mut CudaVramSession<'_>,
    ptx: &SpatialPtxFuncs,
    conv1: &Conv2d,
    conv2: &Conv2d,
    groups: usize,
    d_x: CuDevicePtr,
    d_dy: CuDevicePtr,
    d_w1: CuDevicePtr,
    d_g1: CuDevicePtr,
    d_w2: CuDevicePtr,
    d_g2: CuDevicePtr,
    c: &DevResCache,
    d_dx: CuDevicePtr,
    d_dw1: CuDevicePtr,
    d_dg1: CuDevicePtr,
    d_db1: CuDevicePtr,
    d_dw2: CuDevicePtr,
    d_dg2: CuDevicePtr,
    d_db2: CuDevicePtr,
    d_sum: CuDevicePtr,
    d_tmp1: CuDevicePtr,
    d_tmp2: CuDevicePtr,
    d_col: CuDevicePtr,
    d_ymat: CuDevicePtr,
    bs: usize,
    h: usize,
    w: usize,
) -> OchreResult<()> {
    let ch = conv1.out_channels;
    let hw = h * w;
    let n = bs * ch * hw;
    sess.act_bwd_f32(c.pre_silu2.ptr(), 0, d_dy, d_sum, n, SILU_ACT_KIND)?;
    gn2d_bwd_dev(
        sess,
        ptx,
        c.c2.ptr(),
        d_sum,
        d_g2,
        c.mean2.ptr(),
        c.rstd2.ptr(),
        d_tmp1,
        d_dg2,
        d_db2,
        bs,
        ch,
        groups,
        hw,
    )?;
    conv2d_bwd_dev(
        sess,
        conv2,
        c.h1.ptr(),
        d_tmp1,
        d_w2,
        Some(d_tmp2),
        d_dw2,
        None,
        d_col,
        d_ymat,
        bs,
        h,
        w,
    )?;
    sess.act_bwd_f32(c.pre_silu1.ptr(), 0, d_tmp2, d_tmp1, n, SILU_ACT_KIND)?;
    gn2d_bwd_dev(
        sess,
        ptx,
        c.c1.ptr(),
        d_tmp1,
        d_g1,
        c.mean1.ptr(),
        c.rstd1.ptr(),
        d_tmp2,
        d_dg1,
        d_db1,
        bs,
        ch,
        groups,
        hw,
    )?;
    conv2d_bwd_dev(
        sess,
        conv1,
        d_x,
        d_tmp2,
        d_w1,
        Some(d_dx),
        d_dw1,
        None,
        d_col,
        d_ymat,
        bs,
        h,
        w,
    )?;
    sess.add_inplace_dev_f32(d_dx, d_sum, n)
}

type EvalLossFn<'a> = dyn FnMut(&SpatialUNetOutput, &mut [f32], &mut [f32], &mut [f32]) + 'a;
type RunMinibatchFn<'a> =
    dyn FnMut(&[f32], &[f32], usize, &mut EvalLossFn<'_>) -> OchreResult<()> + 'a;

/// Runs an entire multi-epoch, multi-minibatch `SpatialPPO` rollout update 100% resident in CUDA
/// VRAM: weights and AdamW moments stay in VRAM for all minibatches, while `eval_loss_fn` computes
/// exact masked PPO loss gradients on host from the compact logits outputs (*≧ω≦*).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_spatial_ppo_train_rollout<F>(
    gpu_id: usize,
    net: &mut SpatialUNet,
    opt_step: &mut usize,
    opt_m: &mut Vec<Vec<f32>>,
    opt_v: &mut Vec<Vec<f32>>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    max_grad_norm: f32,
    max_bs: usize,
    mut step_fn: F,
) -> Option<OchreResult<()>>
where
    F: FnMut(&mut RunMinibatchFn<'_>) -> OchreResult<()>,
{
    with_vram_session(gpu_id, |sess| {
        let ptx = get_spatial_ptx(sess)?;

        // 1. Upload all 63 params + AdamW (m, v) + allocate 63 grad buffers ONCE
        let host_params: Vec<Vec<f32>> = net
            .named_params()
            .into_iter()
            .map(|(_, s)| s.to_vec())
            .collect();
        let n_params = host_params.len();
        let mut d_params: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params);
        let mut d_grads: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params);
        let mut d_m: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params);
        let mut d_v: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params);
        for (i, hp) in host_params.iter().enumerate() {
            d_params.push(sess.upload_f32(hp)?);
            d_grads.push(sess.alloc_f32(hp.len())?);
            if opt_m.get(i).is_some_and(|m| m.len() == hp.len()) {
                d_m.push(sess.upload_f32(&opt_m[i])?);
                d_v.push(sess.upload_f32(&opt_v[i])?);
            } else {
                d_m.push(sess.alloc_zeros_f32(hp.len())?);
                d_v.push(sess.alloc_zeros_f32(hp.len())?);
            }
        }
        let p: Vec<CuDevicePtr> = d_params.iter().map(CudaDeviceBuf::ptr).collect();
        let gr: Vec<CuDevicePtr> = d_grads.iter().map(CudaDeviceBuf::ptr).collect();

        // 2. Pre-allocate all reusable activation, backward scratch, and conv workspace buffers ONCE
        let g = net.grid_size;
        let hw64 = g * g;
        let g32 = g / 2;
        let hw32 = g32 * g32;
        let g16 = g / 4;
        let hw16 = g16 * g16;
        let gdim = net.c16 * 2 + net.base_ch;
        let (max_col, max_ymat) = scratch_sizes(net, max_bs);

        let d_col = sess.alloc_f32(max_col)?;
        let d_ymat = sess.alloc_f32(max_ymat)?;
        let d_norm_sq = sess.alloc_f32(1)?;

        let d_grid = sess.alloc_f32(max_bs * net.in_channels * hw64)?;
        let d_scalars = sess.alloc_f32(max_bs * net.scalar_dim)?;
        let d_s_pre = sess.alloc_f32(max_bs * net.base_ch)?;
        let d_s_emb = sess.alloc_f32(max_bs * net.base_ch)?;

        let c_stem =
            DevConvGnCache::alloc(sess, max_bs, net.base_ch, net.stem.gn.num_groups, g, g)?;
        let d_stem_y = sess.alloc_f32(max_bs * net.base_ch * hw64)?;
        let c_enc64 =
            DevResCache::alloc(sess, max_bs, net.base_ch, net.enc64.gn1.num_groups, g, g)?;
        let c_down32 =
            DevConvGnCache::alloc(sess, max_bs, net.c32, net.down32.gn.num_groups, g32, g32)?;
        let c_enc32 =
            DevResCache::alloc(sess, max_bs, net.c32, net.enc32.gn1.num_groups, g32, g32)?;
        let c_down16 =
            DevConvGnCache::alloc(sess, max_bs, net.c16, net.down16.gn.num_groups, g16, g16)?;
        let c_bot16_a =
            DevResCache::alloc(sess, max_bs, net.c16, net.bot16_a.gn1.num_groups, g16, g16)?;
        let c_bot16_b =
            DevResCache::alloc(sess, max_bs, net.c16, net.bot16_b.gn1.num_groups, g16, g16)?;

        let d_argmax16 = sess.alloc_bytes(max_bs * net.c16 * 4)?;
        let d_gfeat = sess.alloc_f32(max_bs * gdim)?;
        let d_th_pre = sess.alloc_f32(max_bs * 128)?;
        let d_th = sess.alloc_f32(max_bs * 128)?;
        let d_type_logits = sess.alloc_f32(max_bs * net.num_actions)?;
        let d_vh_pre = sess.alloc_f32(max_bs * 128)?;
        let d_vh = sess.alloc_f32(max_bs * 128)?;
        let d_values = sess.alloc_f32(max_bs)?;

        let d_up32 = sess.alloc_f32(max_bs * net.c16 * hw32)?;
        let d_cat32 = sess.alloc_f32(max_bs * (net.c16 + net.c32) * hw32)?;
        let c_up32_proj =
            DevConvGnCache::alloc(sess, max_bs, net.c32, net.up32_proj.gn.num_groups, g32, g32)?;
        let c_dec32 =
            DevResCache::alloc(sess, max_bs, net.c32, net.dec32.gn1.num_groups, g32, g32)?;

        let d_up64 = sess.alloc_f32(max_bs * net.c32 * hw64)?;
        let d_cat64 = sess.alloc_f32(max_bs * (net.c32 + net.base_ch) * hw64)?;
        let c_up64_proj =
            DevConvGnCache::alloc(sess, max_bs, net.base_ch, net.up64_proj.gn.num_groups, g, g)?;
        let c_dec64 =
            DevResCache::alloc(sess, max_bs, net.base_ch, net.dec64.gn1.num_groups, g, g)?;
        let d_spatial_logits = sess.alloc_f32(max_bs * net.num_spatial_slots * hw64)?;

        // Backward gradient scratch buffers
        let d_dtype_logits = sess.alloc_f32(max_bs * net.num_actions)?;
        let d_dspatial_logits = sess.alloc_f32(max_bs * net.num_spatial_slots * hw64)?;
        let d_dvalues = sess.alloc_f32(max_bs)?;

        let d_du64 = sess.alloc_f32(max_bs * net.base_ch * hw64)?;
        let d_dp64 = sess.alloc_f32(max_bs * net.base_ch * hw64)?;
        let d_dcat64 = sess.alloc_f32(max_bs * (net.c32 + net.base_ch) * hw64)?;
        let d_dup64 = sess.alloc_f32(max_bs * net.c32 * hw64)?;
        let d_dx64_skip = sess.alloc_f32(max_bs * net.base_ch * hw64)?;

        let d_du32 = sess.alloc_f32(max_bs * net.c32 * hw32)?;
        let d_dp32 = sess.alloc_f32(max_bs * net.c32 * hw32)?;
        let d_dcat32 = sess.alloc_f32(max_bs * (net.c16 + net.c32) * hw32)?;
        let d_dup32 = sess.alloc_f32(max_bs * net.c16 * hw32)?;
        let d_dx32_skip = sess.alloc_f32(max_bs * net.c32 * hw32)?;

        let d_dx16 = sess.alloc_f32(max_bs * net.c16 * hw16)?;
        let d_dx16_pool = sess.alloc_f32(max_bs * net.c16 * hw16)?;
        let d_db16a = sess.alloc_f32(max_bs * net.c16 * hw16)?;
        let d_dd16 = sess.alloc_f32(max_bs * net.c16 * hw16)?;
        let d_dx32 = sess.alloc_f32(max_bs * net.c32 * hw32)?;
        let d_dd32 = sess.alloc_f32(max_bs * net.c32 * hw32)?;
        let d_dx64 = sess.alloc_f32(max_bs * net.base_ch * hw64)?;
        let d_dstem_sum = sess.alloc_f32(max_bs * net.base_ch * hw64)?;

        let d_dth = sess.alloc_f32(max_bs * 128)?;
        let d_dth_pre = sess.alloc_f32(max_bs * 128)?;
        let d_dg_type = sess.alloc_f32(max_bs * gdim)?;
        let d_dg_val = sess.alloc_f32(max_bs * gdim)?;
        let d_ds_emb = sess.alloc_f32(max_bs * net.base_ch)?;
        let d_ds_pre = sess.alloc_f32(max_bs * net.base_ch)?;

        // Shared 3-buffer pool for ResBlock/ConvGn backward temporaries (sized to max spatial plane)
        let max_plane = (max_bs * net.base_ch * hw64)
            .max(max_bs * net.c32 * hw32)
            .max(max_bs * net.c16 * hw16);
        let d_btmp0 = sess.alloc_f32(max_plane)?;
        let d_btmp1 = sess.alloc_f32(max_plane)?;
        let d_btmp2 = sess.alloc_f32(max_plane)?;

        // Host staging buffers reused across minibatches
        let mut h_type_logits = vec![0.0f32; max_bs * net.num_actions];
        let mut h_spatial_logits = vec![0.0f32; max_bs * net.num_spatial_slots * hw64];
        let mut h_values = vec![0.0f32; max_bs];
        let mut h_dtype = vec![0.0f32; max_bs * net.num_actions];
        let mut h_dspatial = vec![0.0f32; max_bs * net.num_spatial_slots * hw64];
        let mut h_dvalues = vec![0.0f32; max_bs];

        let use_f16_loss_scale = spatial_gemm_dtype() == DType::F16;
        let inv_loss_scale = 1.0f32 / BWD_LOSS_SCALE_F16;
        let mut fwd_graph: Option<CudaCapturedGraph> = None;
        let mut bwd_graph: Option<CudaCapturedGraph> = None;
        let mut graph_ws_ptr: CuDevicePtr = 0;

        let run_fwd_dev = |sess: &mut CudaVramSession<'_>, bsz: usize| -> OchreResult<()> {
            // ---- FORWARD (100% in VRAM) ----
            linear_fwd_dev(
                sess,
                d_scalars.ptr(),
                p[0],
                p[1],
                d_s_pre.ptr(),
                bsz,
                net.scalar_dim,
                net.base_ch,
            )?;
            sess.act_fwd_f32(
                d_s_pre.ptr(),
                d_s_emb.ptr(),
                bsz * net.base_ch,
                SILU_ACT_KIND,
            )?;

            conv_gn_silu_train_fwd(
                sess,
                &ptx,
                &net.stem.conv,
                net.stem.gn.num_groups,
                d_grid.ptr(),
                p[2],
                p[3],
                p[4],
                &c_stem,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            sess.copy_f32(c_stem.out.ptr(), d_stem_y.ptr(), bsz * net.base_ch * hw64)?;
            add_spatial_bias_dev(
                sess,
                &ptx,
                d_stem_y.ptr(),
                d_s_emb.ptr(),
                bsz,
                net.base_ch,
                hw64,
            )?;
            resblock_train_fwd(
                sess,
                &ptx,
                &net.enc64.conv1,
                &net.enc64.conv2,
                net.enc64.gn1.num_groups,
                d_stem_y.ptr(),
                p[5],
                p[6],
                p[7],
                p[8],
                p[9],
                p[10],
                &c_enc64,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;

            conv_gn_silu_train_fwd(
                sess,
                &ptx,
                &net.down32.conv,
                net.down32.gn.num_groups,
                c_enc64.out.ptr(),
                p[11],
                p[12],
                p[13],
                &c_down32,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            resblock_train_fwd(
                sess,
                &ptx,
                &net.enc32.conv1,
                &net.enc32.conv2,
                net.enc32.gn1.num_groups,
                c_down32.out.ptr(),
                p[14],
                p[15],
                p[16],
                p[17],
                p[18],
                p[19],
                &c_enc32,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;

            conv_gn_silu_train_fwd(
                sess,
                &ptx,
                &net.down16.conv,
                net.down16.gn.num_groups,
                c_enc32.out.ptr(),
                p[20],
                p[21],
                p[22],
                &c_down16,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;
            resblock_train_fwd(
                sess,
                &ptx,
                &net.bot16_a.conv1,
                &net.bot16_a.conv2,
                net.bot16_a.gn1.num_groups,
                c_down16.out.ptr(),
                p[23],
                p[24],
                p[25],
                p[26],
                p[27],
                p[28],
                &c_bot16_a,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g16,
                g16,
            )?;
            resblock_train_fwd(
                sess,
                &ptx,
                &net.bot16_b.conv1,
                &net.bot16_b.conv2,
                net.bot16_b.gn1.num_groups,
                c_bot16_a.out.ptr(),
                p[29],
                p[30],
                p[31],
                p[32],
                p[33],
                p[34],
                &c_bot16_b,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g16,
                g16,
            )?;

            gpool_concat_fwd_dev(
                sess,
                &ptx,
                c_bot16_b.out.ptr(),
                d_s_emb.ptr(),
                d_gfeat.ptr(),
                d_argmax16.ptr(),
                bsz,
                net.c16,
                hw16,
                net.base_ch,
            )?;
            linear_fwd_dev(
                sess,
                d_gfeat.ptr(),
                p[53],
                p[54],
                d_th_pre.ptr(),
                bsz,
                gdim,
                128,
            )?;
            sess.act_fwd_f32(d_th_pre.ptr(), d_th.ptr(), bsz * 128, SILU_ACT_KIND)?;
            linear_fwd_dev(
                sess,
                d_th.ptr(),
                p[55],
                p[56],
                d_type_logits.ptr(),
                bsz,
                128,
                net.num_actions,
            )?;

            linear_fwd_dev(
                sess,
                d_gfeat.ptr(),
                p[57],
                p[58],
                d_vh_pre.ptr(),
                bsz,
                gdim,
                128,
            )?;
            sess.act_fwd_f32(d_vh_pre.ptr(), d_vh.ptr(), bsz * 128, SILU_ACT_KIND)?;
            linear_fwd_dev(sess, d_vh.ptr(), p[59], p[60], d_values.ptr(), bsz, 128, 1)?;

            upsample2x_fwd_dev(
                sess,
                &ptx,
                c_bot16_b.out.ptr(),
                d_up32.ptr(),
                bsz,
                net.c16,
                g16,
                g16,
            )?;
            concat_ch_dev(
                sess,
                &ptx,
                d_up32.ptr(),
                c_enc32.out.ptr(),
                d_cat32.ptr(),
                bsz,
                net.c16,
                net.c32,
                hw32,
            )?;
            conv_gn_silu_train_fwd(
                sess,
                &ptx,
                &net.up32_proj.conv,
                net.up32_proj.gn.num_groups,
                d_cat32.ptr(),
                p[35],
                p[36],
                p[37],
                &c_up32_proj,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;
            resblock_train_fwd(
                sess,
                &ptx,
                &net.dec32.conv1,
                &net.dec32.conv2,
                net.dec32.gn1.num_groups,
                c_up32_proj.out.ptr(),
                p[38],
                p[39],
                p[40],
                p[41],
                p[42],
                p[43],
                &c_dec32,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;

            upsample2x_fwd_dev(
                sess,
                &ptx,
                c_dec32.out.ptr(),
                d_up64.ptr(),
                bsz,
                net.c32,
                g32,
                g32,
            )?;
            concat_ch_dev(
                sess,
                &ptx,
                d_up64.ptr(),
                c_enc64.out.ptr(),
                d_cat64.ptr(),
                bsz,
                net.c32,
                net.base_ch,
                hw64,
            )?;
            conv_gn_silu_train_fwd(
                sess,
                &ptx,
                &net.up64_proj.conv,
                net.up64_proj.gn.num_groups,
                d_cat64.ptr(),
                p[44],
                p[45],
                p[46],
                &c_up64_proj,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            resblock_train_fwd(
                sess,
                &ptx,
                &net.dec64.conv1,
                &net.dec64.conv2,
                net.dec64.gn1.num_groups,
                c_up64_proj.out.ptr(),
                p[47],
                p[48],
                p[49],
                p[50],
                p[51],
                p[52],
                &c_dec64,
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            conv2d_fwd_dev(
                sess,
                &net.spatial_head,
                c_dec64.out.ptr(),
                p[61],
                Some(p[62]),
                d_spatial_logits.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )
        };

        let run_bwd_clip_dev = |sess: &mut CudaVramSession<'_>, bsz: usize| -> OchreResult<()> {
            // ---- BACKWARD (100% in VRAM) ----
            conv2d_bwd_dev(
                sess,
                &net.spatial_head,
                c_dec64.out.ptr(),
                d_dspatial_logits.ptr(),
                p[61],
                Some(d_du64.ptr()),
                gr[61],
                Some(gr[62]),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            resblock_train_bwd(
                sess,
                &ptx,
                &net.dec64.conv1,
                &net.dec64.conv2,
                net.dec64.gn1.num_groups,
                c_up64_proj.out.ptr(),
                d_du64.ptr(),
                p[47],
                p[48],
                p[50],
                p[51],
                &c_dec64,
                d_dp64.ptr(),
                gr[47],
                gr[48],
                gr[49],
                gr[50],
                gr[51],
                gr[52],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_btmp2.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            conv_gn_silu_train_bwd(
                sess,
                &ptx,
                &net.up64_proj.conv,
                net.up64_proj.gn.num_groups,
                d_cat64.ptr(),
                d_dp64.ptr(),
                p[44],
                p[45],
                &c_up64_proj,
                Some(d_dcat64.ptr()),
                gr[44],
                gr[45],
                gr[46],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            split_ch_bwd_dev(
                sess,
                &ptx,
                d_dcat64.ptr(),
                d_dup64.ptr(),
                d_dx64_skip.ptr(),
                bsz,
                net.c32,
                net.base_ch,
                hw64,
            )?;
            upsample2x_bwd_dev(
                sess,
                &ptx,
                d_dup64.ptr(),
                d_du32.ptr(),
                bsz,
                net.c32,
                g32,
                g32,
            )?;

            resblock_train_bwd(
                sess,
                &ptx,
                &net.dec32.conv1,
                &net.dec32.conv2,
                net.dec32.gn1.num_groups,
                c_up32_proj.out.ptr(),
                d_du32.ptr(),
                p[38],
                p[39],
                p[41],
                p[42],
                &c_dec32,
                d_dp32.ptr(),
                gr[38],
                gr[39],
                gr[40],
                gr[41],
                gr[42],
                gr[43],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_btmp2.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;
            conv_gn_silu_train_bwd(
                sess,
                &ptx,
                &net.up32_proj.conv,
                net.up32_proj.gn.num_groups,
                d_cat32.ptr(),
                d_dp32.ptr(),
                p[35],
                p[36],
                &c_up32_proj,
                Some(d_dcat32.ptr()),
                gr[35],
                gr[36],
                gr[37],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;
            split_ch_bwd_dev(
                sess,
                &ptx,
                d_dcat32.ptr(),
                d_dup32.ptr(),
                d_dx32_skip.ptr(),
                bsz,
                net.c16,
                net.c32,
                hw32,
            )?;
            upsample2x_bwd_dev(
                sess,
                &ptx,
                d_dup32.ptr(),
                d_dx16.ptr(),
                bsz,
                net.c16,
                g16,
                g16,
            )?;

            // Global heads backward
            linear_bwd_dev(
                sess,
                d_th.ptr(),
                d_dtype_logits.ptr(),
                p[55],
                Some(d_dth.ptr()),
                gr[55],
                gr[56],
                bsz,
                128,
                net.num_actions,
            )?;
            sess.act_bwd_f32(
                d_th_pre.ptr(),
                0,
                d_dth.ptr(),
                d_dth_pre.ptr(),
                bsz * 128,
                SILU_ACT_KIND,
            )?;
            linear_bwd_dev(
                sess,
                d_gfeat.ptr(),
                d_dth_pre.ptr(),
                p[53],
                Some(d_dg_type.ptr()),
                gr[53],
                gr[54],
                bsz,
                gdim,
                128,
            )?;

            linear_bwd_dev(
                sess,
                d_vh.ptr(),
                d_dvalues.ptr(),
                p[59],
                Some(d_dth.ptr()),
                gr[59],
                gr[60],
                bsz,
                128,
                1,
            )?;
            sess.act_bwd_f32(
                d_vh_pre.ptr(),
                0,
                d_dth.ptr(),
                d_dth_pre.ptr(),
                bsz * 128,
                SILU_ACT_KIND,
            )?;
            linear_bwd_dev(
                sess,
                d_gfeat.ptr(),
                d_dth_pre.ptr(),
                p[57],
                Some(d_dg_val.ptr()),
                gr[57],
                gr[58],
                bsz,
                gdim,
                128,
            )?;

            sess.add_inplace_dev_f32(d_dg_type.ptr(), d_dg_val.ptr(), bsz * gdim)?;
            gpool_concat_bwd_dev(
                sess,
                &ptx,
                d_dg_type.ptr(),
                d_argmax16.ptr(),
                d_dx16_pool.ptr(),
                d_ds_emb.ptr(),
                bsz,
                net.c16,
                hw16,
                net.base_ch,
            )?;
            sess.add_inplace_dev_f32(d_dx16.ptr(), d_dx16_pool.ptr(), bsz * net.c16 * hw16)?;

            // Bottleneck 16 -> Encoder 32 -> Encoder 64 -> Stem + Scalar proj
            resblock_train_bwd(
                sess,
                &ptx,
                &net.bot16_b.conv1,
                &net.bot16_b.conv2,
                net.bot16_b.gn1.num_groups,
                c_bot16_a.out.ptr(),
                d_dx16.ptr(),
                p[29],
                p[30],
                p[32],
                p[33],
                &c_bot16_b,
                d_db16a.ptr(),
                gr[29],
                gr[30],
                gr[31],
                gr[32],
                gr[33],
                gr[34],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_btmp2.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g16,
                g16,
            )?;
            resblock_train_bwd(
                sess,
                &ptx,
                &net.bot16_a.conv1,
                &net.bot16_a.conv2,
                net.bot16_a.gn1.num_groups,
                c_down16.out.ptr(),
                d_db16a.ptr(),
                p[23],
                p[24],
                p[26],
                p[27],
                &c_bot16_a,
                d_dd16.ptr(),
                gr[23],
                gr[24],
                gr[25],
                gr[26],
                gr[27],
                gr[28],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_btmp2.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g16,
                g16,
            )?;
            conv_gn_silu_train_bwd(
                sess,
                &ptx,
                &net.down16.conv,
                net.down16.gn.num_groups,
                c_enc32.out.ptr(),
                d_dd16.ptr(),
                p[20],
                p[21],
                &c_down16,
                Some(d_dx32.ptr()),
                gr[20],
                gr[21],
                gr[22],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;
            sess.add_inplace_dev_f32(d_dx32.ptr(), d_dx32_skip.ptr(), bsz * net.c32 * hw32)?;

            resblock_train_bwd(
                sess,
                &ptx,
                &net.enc32.conv1,
                &net.enc32.conv2,
                net.enc32.gn1.num_groups,
                c_down32.out.ptr(),
                d_dx32.ptr(),
                p[14],
                p[15],
                p[17],
                p[18],
                &c_enc32,
                d_dd32.ptr(),
                gr[14],
                gr[15],
                gr[16],
                gr[17],
                gr[18],
                gr[19],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_btmp2.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g32,
                g32,
            )?;
            conv_gn_silu_train_bwd(
                sess,
                &ptx,
                &net.down32.conv,
                net.down32.gn.num_groups,
                c_enc64.out.ptr(),
                d_dd32.ptr(),
                p[11],
                p[12],
                &c_down32,
                Some(d_dx64.ptr()),
                gr[11],
                gr[12],
                gr[13],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            sess.add_inplace_dev_f32(d_dx64.ptr(), d_dx64_skip.ptr(), bsz * net.base_ch * hw64)?;

            resblock_train_bwd(
                sess,
                &ptx,
                &net.enc64.conv1,
                &net.enc64.conv2,
                net.enc64.gn1.num_groups,
                d_stem_y.ptr(),
                d_dx64.ptr(),
                p[5],
                p[6],
                p[8],
                p[9],
                &c_enc64,
                d_dstem_sum.ptr(),
                gr[5],
                gr[6],
                gr[7],
                gr[8],
                gr[9],
                gr[10],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_btmp2.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;
            sum_spatial_bias_bwd_dev(
                sess,
                &ptx,
                d_dstem_sum.ptr(),
                d_ds_emb.ptr(),
                bsz,
                net.base_ch,
                hw64,
            )?;
            conv_gn_silu_train_bwd(
                sess,
                &ptx,
                &net.stem.conv,
                net.stem.gn.num_groups,
                d_grid.ptr(),
                d_dstem_sum.ptr(),
                p[2],
                p[3],
                &c_stem,
                None,
                gr[2],
                gr[3],
                gr[4],
                d_btmp0.ptr(),
                d_btmp1.ptr(),
                d_col.ptr(),
                d_ymat.ptr(),
                bsz,
                g,
                g,
            )?;

            sess.act_bwd_f32(
                d_s_pre.ptr(),
                0,
                d_ds_emb.ptr(),
                d_ds_pre.ptr(),
                bsz * net.base_ch,
                SILU_ACT_KIND,
            )?;
            linear_bwd_dev(
                sess,
                d_scalars.ptr(),
                d_ds_pre.ptr(),
                p[0],
                None,
                gr[0],
                gr[1],
                bsz,
                net.scalar_dim,
                net.base_ch,
            )?;

            // ---- UNSCALE (for FP16 Tensor Core bwd) + GPU GLOBAL GRAD-NORM CLIP ----
            if use_f16_loss_scale {
                for (i, hp) in host_params.iter().enumerate() {
                    scale_inplace_dev(sess, &ptx, gr[i], inv_loss_scale, hp.len())?;
                }
            }
            if max_grad_norm > 0.0 {
                sess.fill_f32(d_norm_sq.ptr(), 0.0, 1)?;
                for (i, hp) in host_params.iter().enumerate() {
                    sess.reduce_sum_sq_add_f32(gr[i], d_norm_sq.ptr(), hp.len())?;
                }
                for (i, hp) in host_params.iter().enumerate() {
                    sess.clip_scale_dev_f32(gr[i], d_norm_sq.ptr(), max_grad_norm, hp.len())?;
                }
            }
            Ok(())
        };

        let mut run_mb = |mb_grids: &[f32],
                          mb_scalars: &[f32],
                          bsz: usize,
                          eval_loss: &mut EvalLossFn<'_>|
         -> OchreResult<()> {
            sess.htod_f32(&d_grid, mb_grids)?;
            sess.htod_f32(&d_scalars, mb_scalars)?;

            let can_replay = bsz == max_bs && graph_ws_ptr == sess.workspace_ptr();
            if can_replay
                && let Some(ref fg) = fwd_graph
                && bwd_graph.is_some()
            {
                sess.launch_graph(fg)?;
            } else {
                run_fwd_dev(sess, bsz)?;
            }

            // ---- PPO MASKED LOSS & GRADS ON HOST (tiny logits only) ----
            let t_len = bsz * net.num_actions;
            let s_len = bsz * net.num_spatial_slots * hw64;
            sess.dtoh_f32(&mut h_type_logits[..t_len], &d_type_logits)?;
            sess.dtoh_f32(&mut h_spatial_logits[..s_len], &d_spatial_logits)?;
            sess.dtoh_f32(&mut h_values[..bsz], &d_values)?;

            let out = SpatialUNetOutput {
                type_logits: h_type_logits[..t_len].to_vec(),
                spatial_logits: h_spatial_logits[..s_len].to_vec(),
                values: h_values[..bsz].to_vec(),
            };
            h_dtype[..t_len].fill(0.0);
            h_dspatial[..s_len].fill(0.0);
            h_dvalues[..bsz].fill(0.0);
            eval_loss(
                &out,
                &mut h_dtype[..t_len],
                &mut h_dspatial[..s_len],
                &mut h_dvalues[..bsz],
            );
            if use_f16_loss_scale {
                for v in &mut h_dtype[..t_len] {
                    *v *= BWD_LOSS_SCALE_F16;
                }
                for v in &mut h_dspatial[..s_len] {
                    *v *= BWD_LOSS_SCALE_F16;
                }
                for v in &mut h_dvalues[..bsz] {
                    *v *= BWD_LOSS_SCALE_F16;
                }
            }

            sess.htod_f32(&d_dtype_logits, &h_dtype[..t_len])?;
            sess.htod_f32(&d_dspatial_logits, &h_dspatial[..s_len])?;
            sess.htod_f32(&d_dvalues, &h_dvalues[..bsz])?;

            if can_replay
                && fwd_graph.is_some()
                && let Some(ref bg) = bwd_graph
            {
                sess.launch_graph(bg)?;
            } else {
                run_bwd_clip_dev(sess, bsz)?;
                // Capture reusable forward + backward CUDA Graphs after 1 eager warmup settles workspace!
                if bsz == max_bs && fwd_graph.is_none() {
                    let ws_settled = sess.workspace_ptr();
                    let fg = sess.capture_graph(|s| run_fwd_dev(s, max_bs));
                    let bg = sess.capture_graph(|s| run_bwd_clip_dev(s, max_bs));
                    if fg.is_some() && bg.is_some() && sess.workspace_ptr() == ws_settled {
                        fwd_graph = fg;
                        bwd_graph = bg;
                        graph_ws_ptr = ws_settled;
                    }
                }
            }

            *opt_step = opt_step.saturating_add(1);
            for (i, hp) in host_params.iter().enumerate() {
                sess.adamw_step_dev_f32(
                    p[i],
                    gr[i],
                    d_m[i].ptr(),
                    d_v[i].ptr(),
                    hp.len(),
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    *opt_step,
                )?;
            }
            Ok(())
        };

        step_fn(&mut run_mb)?;

        // 3. Sync updated weights & AdamW moments back to host ONCE!
        if opt_m.len() < n_params {
            opt_m.resize_with(n_params, Vec::new);
            opt_v.resize_with(n_params, Vec::new);
        }
        {
            let mut slices = net.param_slices_mut();
            for (i, dst) in slices.iter_mut().enumerate() {
                sess.dtoh_f32(dst, &d_params[i])?;
                if opt_m[i].len() != dst.len() {
                    opt_m[i].resize(dst.len(), 0.0);
                    opt_v[i].resize(dst.len(), 0.0);
                }
                sess.dtoh_f32(&mut opt_m[i], &d_m[i])?;
                sess.dtoh_f32(&mut opt_v[i], &d_v[i])?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::OCHRE_SPATIAL_PTX;

    #[test]
    fn test_spatial_ptx_contains_all_expected_entries() {
        for name in [
            "ochre_gn2d_fwd_f32",
            "ochre_gn2d_bwd_dx_f32",
            "ochre_gn2d_bwd_gb_f32",
            "ochre_add_spatial_bias_f32",
            "ochre_sum_spatial_bias_bwd_f32",
            "ochre_upsample2x_fwd_f32",
            "ochre_upsample2x_bwd_f32",
            "ochre_concat_ch_f32",
            "ochre_split_ch_bwd_f32",
            "ochre_gpool_concat_fwd_f32",
            "ochre_gpool_bwd_dx_f32",
            "ochre_gpool_bwd_ds_f32",
            "ochre_scale_inplace_f32",
        ] {
            let entry = format!(".visible .entry {name}(");
            assert!(
                OCHRE_SPATIAL_PTX.contains(&entry),
                "Missing PTX entry {name} in OCHRE_SPATIAL_PTX"
            );
        }
        assert!(
            !OCHRE_SPATIAL_PTX.contains("div.u64") && !OCHRE_SPATIAL_PTX.contains("rem.u64"),
            "OCHRE_SPATIAL_PTX must not emit slow 64-bit integer divisions"
        );
    }
}
