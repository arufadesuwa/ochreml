// OchreML Google TPU StableHLO CausalLM Engine (v5e-1 / v6e-1 HBM-Resident) (*≧ω≦*)
// Compiles per-block StableHLO MLIR graphs with native BF16 MXU `stablehlo.dot_general` and
// keeps model weights + KV-caches resident in TPU HBM across tokens and training steps.
// Falls back cleanly to CPU when `libtpu.so` / PJRT runtime is unavailable.

use crate::backends::tpu_nn::{self, TpuHbmBuffer, TpuSession};
use crate::error::{OchreError, OchreResult};
use crate::nn::attention::{
    flash_attention_backward_into, flash_attention_forward_strided_into,
    transpose_bhsd_to_bshd_into, transpose_bshd_to_bhsd_into,
};
use crate::nn::dataset::TokenDataset;
use crate::nn::dtype::f32_to_bf16;
use crate::nn::gemm_f32::sgemm;
use crate::nn::lora::{CausalLMLoRA, LoRAAdapterMatrix};
use crate::nn::optim::DynamicLossScaler;
use crate::nn::qlora_train::{
    FrozenModelView, FrozenProj, LoRAGradMap, LoRAOptimizer, LoRATrainOptions,
};
use crate::nn::quant::{QuantType, QuantizedMatrix};
use crate::nn::simd_math::{simd_silu_bwd_into, simd_silu_fwd_into};
use crate::nn::transformer::{
    CausalLMConfig, CausalLMWeights, CompactWeights, add_bias_rows, clip_grad_vecs_inplace,
    compute_step_lr, rmsnorm_bwd_dx_only_cpu, rmsnorm_fwd_with_rstd_into_cpu, select_micro_batch,
    validate_lm_training_inputs,
};
use std::fmt::Write as _;

/// Shape & feature descriptor for a cached TPU StableHLO 1-token decode block program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TpuDecodeBlockSpec {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_kv_len: usize,
    pub norm_eps_bits: u32,
    pub has_q_bias: bool,
    pub has_k_bias: bool,
    pub has_v_bias: bool,
    pub has_o_bias: bool,
    pub has_q_norm: bool,
    pub has_k_norm: bool,
}

impl TpuDecodeBlockSpec {
    pub fn cache_key(&self) -> String {
        format!(
            "ochre_tpu_dec_d{}_h{}_kv{}_hd{}_ff{}_s{}_e{:08x}_b{}{}{}{}_n{}{}",
            self.d_model,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.ffn_dim,
            self.max_kv_len,
            self.norm_eps_bits,
            usize::from(self.has_q_bias),
            usize::from(self.has_k_bias),
            usize::from(self.has_v_bias),
            usize::from(self.has_o_bias),
            usize::from(self.has_q_norm),
            usize::from(self.has_k_norm),
        )
    }
}

/// Emits a fused 1-token HBM-resident Transformer block StableHLO MLIR program for TPU MXU (＾▽＾).
///
/// All weights and KV-caches reside in TPU HBM in native `bf16`; intermediate norms, RoPE,
/// and softmax attention accumulate in `f32` for numerical stability.
pub fn emit_tpu_decode_block_mlir(spec: &TpuDecodeBlockSpec) -> String {
    let d = spec.d_model;
    let nh = spec.num_heads;
    let nkv = spec.num_kv_heads;
    let hd = spec.head_dim;
    let half_hd = hd / 2;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let ff = spec.ffn_dim;
    let max_s = spec.max_kv_len;
    let eps = f32::from_bits(spec.norm_eps_bits);
    let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
    let inv_d = 1.0f32 / (d as f32);
    let inv_hd = 1.0f32 / (hd as f32);

    let mut args = vec![
        format!("%x: tensor<1x{d}xf32>"),
        format!("%k_cache: tensor<{nkv}x{max_s}x{hd}xbf16>"),
        format!("%v_cache: tensor<{nkv}x{max_s}x{hd}xbf16>"),
        "%pos: tensor<i32>".to_string(),
        format!("%cos_row: tensor<1x{half_hd}xf32>"),
        format!("%sin_row: tensor<1x{half_hd}xf32>"),
        format!("%an: tensor<{d}xf32>"),
        format!("%wq: tensor<{q_dim}x{d}xbf16>"),
        format!("%wk: tensor<{kv_dim}x{d}xbf16>"),
        format!("%wv: tensor<{kv_dim}x{d}xbf16>"),
        format!("%wo: tensor<{d}x{q_dim}xbf16>"),
        format!("%fn_g: tensor<{d}xf32>"),
        format!("%wg: tensor<{ff}x{d}xbf16>"),
        format!("%wu: tensor<{ff}x{d}xbf16>"),
        format!("%wd: tensor<{d}x{ff}xbf16>"),
    ];
    if spec.has_q_bias {
        args.push(format!("%qb: tensor<{q_dim}xf32>"));
    }
    if spec.has_k_bias {
        args.push(format!("%kb: tensor<{kv_dim}xf32>"));
    }
    if spec.has_v_bias {
        args.push(format!("%vb: tensor<{kv_dim}xf32>"));
    }
    if spec.has_o_bias {
        args.push(format!("%ob: tensor<{d}xf32>"));
    }
    if spec.has_q_norm {
        args.push(format!("%qn: tensor<{hd}xf32>"));
    }
    if spec.has_k_norm {
        args.push(format!("%kn: tensor<{hd}xf32>"));
    }

    let mut s = String::with_capacity(8192);
    let _ = writeln!(s, "module @ochreml_tpu_decode_block {{");
    let _ = writeln!(
        s,
        "  func.func @main({}) -> (tensor<1x{d}xf32>, tensor<{nkv}x{max_s}x{hd}xbf16>, tensor<{nkv}x{max_s}x{hd}xbf16>) {{",
        args.join(", ")
    );

    // Helper constants
    let _ = writeln!(
        s,
        "    %c0_f32 = stablehlo.constant dense<0.0> : tensor<f32>"
    );
    let _ = writeln!(s, "    %c0_i32 = stablehlo.constant dense<0> : tensor<i32>");
    let _ = writeln!(
        s,
        "    %c_eps = stablehlo.constant dense<{eps:.8e}> : tensor<1x1xf32>"
    );
    let _ = writeln!(
        s,
        "    %c_inv_d = stablehlo.constant dense<{inv_d:.8e}> : tensor<1x1xf32>"
    );
    let _ = writeln!(
        s,
        "    %c_scale = stablehlo.constant dense<{inv_sqrt_hd:.8e}> : tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %c_neg_inf = stablehlo.constant dense<-1.0e+30> : tensor<{nh}x1x{max_s}xf32>"
    );

    // 1. Attention RMSNorm: xn1 = x * rsqrt(mean(x^2) + eps) * an
    let _ = writeln!(
        s,
        "    %x_sq = stablehlo.multiply %x, %x : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %x_sum = stablehlo.reduce(%x_sq init: %c0_f32) across dimensions = [1] : (tensor<1x{d}xf32>, tensor<f32>) -> tensor<1xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}"
    );
    let _ = writeln!(
        s,
        "    %x_sum2 = stablehlo.reshape %x_sum : (tensor<1xf32>) -> tensor<1x1xf32>"
    );
    let _ = writeln!(
        s,
        "    %x_mean = stablehlo.multiply %x_sum2, %c_inv_d : tensor<1x1xf32>"
    );
    let _ = writeln!(
        s,
        "    %x_var = stablehlo.add %x_mean, %c_eps : tensor<1x1xf32>"
    );
    let _ = writeln!(s, "    %rstd1 = stablehlo.rsqrt %x_var : tensor<1x1xf32>");
    let _ = writeln!(
        s,
        "    %rstd1_b = stablehlo.broadcast_in_dim %rstd1, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %an_b = stablehlo.broadcast_in_dim %an, dims = [1] : (tensor<{d}xf32>) -> tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %xn1_0 = stablehlo.multiply %x, %rstd1_b : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %xn1 = stablehlo.multiply %xn1_0, %an_b : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %xn1_bf = stablehlo.convert %xn1 : (tensor<1x{d}xf32>) -> tensor<1x{d}xbf16>"
    );

    // 2. Q, K, V projections via BF16 MXU dot_general
    let _ = writeln!(
        s,
        "    %q0 = stablehlo.dot_general %xn1_bf, %wq, contracting_dims = [1] x [1] : (tensor<1x{d}xbf16>, tensor<{q_dim}x{d}xbf16>) -> tensor<1x{q_dim}xf32>"
    );
    let _ = writeln!(
        s,
        "    %k0 = stablehlo.dot_general %xn1_bf, %wk, contracting_dims = [1] x [1] : (tensor<1x{d}xbf16>, tensor<{kv_dim}x{d}xbf16>) -> tensor<1x{kv_dim}xf32>"
    );
    let _ = writeln!(
        s,
        "    %v0 = stablehlo.dot_general %xn1_bf, %wv, contracting_dims = [1] x [1] : (tensor<1x{d}xbf16>, tensor<{kv_dim}x{d}xbf16>) -> tensor<1x{kv_dim}xf32>"
    );

    let q_cur = if spec.has_q_bias {
        let _ = writeln!(
            s,
            "    %qb_b = stablehlo.broadcast_in_dim %qb, dims = [1] : (tensor<{q_dim}xf32>) -> tensor<1x{q_dim}xf32>"
        );
        let _ = writeln!(
            s,
            "    %q1 = stablehlo.add %q0, %qb_b : tensor<1x{q_dim}xf32>"
        );
        "%q1"
    } else {
        "%q0"
    };
    let k_cur = if spec.has_k_bias {
        let _ = writeln!(
            s,
            "    %kb_b = stablehlo.broadcast_in_dim %kb, dims = [1] : (tensor<{kv_dim}xf32>) -> tensor<1x{kv_dim}xf32>"
        );
        let _ = writeln!(
            s,
            "    %k1 = stablehlo.add %k0, %kb_b : tensor<1x{kv_dim}xf32>"
        );
        "%k1"
    } else {
        "%k0"
    };
    let v_cur = if spec.has_v_bias {
        let _ = writeln!(
            s,
            "    %vb_b = stablehlo.broadcast_in_dim %vb, dims = [1] : (tensor<{kv_dim}xf32>) -> tensor<1x{kv_dim}xf32>"
        );
        let _ = writeln!(
            s,
            "    %v1 = stablehlo.add %v0, %vb_b : tensor<1x{kv_dim}xf32>"
        );
        "%v1"
    } else {
        "%v0"
    };

    let _ = writeln!(
        s,
        "    %q_h = stablehlo.reshape {q_cur} : (tensor<1x{q_dim}xf32>) -> tensor<{nh}x{hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %k_h = stablehlo.reshape {k_cur} : (tensor<1x{kv_dim}xf32>) -> tensor<{nkv}x{hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %v_h = stablehlo.reshape {v_cur} : (tensor<1x{kv_dim}xf32>) -> tensor<{nkv}x1x{hd}xf32>"
    );

    // Optional QK-Norm per head
    let q_normed = if spec.has_q_norm {
        let _ = writeln!(
            s,
            "    %c_eps_q = stablehlo.constant dense<{eps:.8e}> : tensor<{nh}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %c_invhd_q = stablehlo.constant dense<{inv_hd:.8e}> : tensor<{nh}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %q_sq = stablehlo.multiply %q_h, %q_h : tensor<{nh}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %q_sm = stablehlo.reduce(%q_sq init: %c0_f32) across dimensions = [1] : (tensor<{nh}x{hd}xf32>, tensor<f32>) -> tensor<{nh}xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}"
        );
        let _ = writeln!(
            s,
            "    %q_sm2 = stablehlo.reshape %q_sm : (tensor<{nh}xf32>) -> tensor<{nh}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %q_mn = stablehlo.multiply %q_sm2, %c_invhd_q : tensor<{nh}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %q_vr = stablehlo.add %q_mn, %c_eps_q : tensor<{nh}x1xf32>"
        );
        let _ = writeln!(s, "    %q_rs = stablehlo.rsqrt %q_vr : tensor<{nh}x1xf32>");
        let _ = writeln!(
            s,
            "    %q_rsb = stablehlo.broadcast_in_dim %q_rs, dims = [0, 1] : (tensor<{nh}x1xf32>) -> tensor<{nh}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %qn_b = stablehlo.broadcast_in_dim %qn, dims = [1] : (tensor<{hd}xf32>) -> tensor<{nh}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %q_n0 = stablehlo.multiply %q_h, %q_rsb : tensor<{nh}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %q_n1 = stablehlo.multiply %q_n0, %qn_b : tensor<{nh}x{hd}xf32>"
        );
        "%q_n1"
    } else {
        "%q_h"
    };
    let k_normed = if spec.has_k_norm {
        let _ = writeln!(
            s,
            "    %c_eps_k = stablehlo.constant dense<{eps:.8e}> : tensor<{nkv}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %c_invhd_k = stablehlo.constant dense<{inv_hd:.8e}> : tensor<{nkv}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %k_sq = stablehlo.multiply %k_h, %k_h : tensor<{nkv}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %k_sm = stablehlo.reduce(%k_sq init: %c0_f32) across dimensions = [1] : (tensor<{nkv}x{hd}xf32>, tensor<f32>) -> tensor<{nkv}xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}"
        );
        let _ = writeln!(
            s,
            "    %k_sm2 = stablehlo.reshape %k_sm : (tensor<{nkv}xf32>) -> tensor<{nkv}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %k_mn = stablehlo.multiply %k_sm2, %c_invhd_k : tensor<{nkv}x1xf32>"
        );
        let _ = writeln!(
            s,
            "    %k_vr = stablehlo.add %k_mn, %c_eps_k : tensor<{nkv}x1xf32>"
        );
        let _ = writeln!(s, "    %k_rs = stablehlo.rsqrt %k_vr : tensor<{nkv}x1xf32>");
        let _ = writeln!(
            s,
            "    %k_rsb = stablehlo.broadcast_in_dim %k_rs, dims = [0, 1] : (tensor<{nkv}x1xf32>) -> tensor<{nkv}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %kn_b = stablehlo.broadcast_in_dim %kn, dims = [1] : (tensor<{hd}xf32>) -> tensor<{nkv}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %k_n0 = stablehlo.multiply %k_h, %k_rsb : tensor<{nkv}x{hd}xf32>"
        );
        let _ = writeln!(
            s,
            "    %k_n1 = stablehlo.multiply %k_n0, %kn_b : tensor<{nkv}x{hd}xf32>"
        );
        "%k_n1"
    } else {
        "%k_h"
    };

    // 3. Half-split RoPE on Q and K
    let _ = writeln!(
        s,
        "    %q_lo = stablehlo.slice {q_normed} [0:{nh}, 0:{half_hd}] : (tensor<{nh}x{hd}xf32>) -> tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %q_hi = stablehlo.slice {q_normed} [0:{nh}, {half_hd}:{hd}] : (tensor<{nh}x{hd}xf32>) -> tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %cos_q = stablehlo.broadcast_in_dim %cos_row, dims = [0, 1] : (tensor<1x{half_hd}xf32>) -> tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %sin_q = stablehlo.broadcast_in_dim %sin_row, dims = [0, 1] : (tensor<1x{half_hd}xf32>) -> tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %qr_a = stablehlo.multiply %q_lo, %cos_q : tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %qr_b = stablehlo.multiply %q_hi, %sin_q : tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %qr_0 = stablehlo.subtract %qr_a, %qr_b : tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %qr_c = stablehlo.multiply %q_lo, %sin_q : tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %qr_d = stablehlo.multiply %q_hi, %cos_q : tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %qr_1 = stablehlo.add %qr_c, %qr_d : tensor<{nh}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %q_rot = stablehlo.concatenate %qr_0, %qr_1, dim = 1 : (tensor<{nh}x{half_hd}xf32>, tensor<{nh}x{half_hd}xf32>) -> tensor<{nh}x{hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %q_3d = stablehlo.reshape %q_rot : (tensor<{nh}x{hd}xf32>) -> tensor<{nh}x1x{hd}xf32>"
    );

    let _ = writeln!(
        s,
        "    %k_lo = stablehlo.slice {k_normed} [0:{nkv}, 0:{half_hd}] : (tensor<{nkv}x{hd}xf32>) -> tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %k_hi = stablehlo.slice {k_normed} [0:{nkv}, {half_hd}:{hd}] : (tensor<{nkv}x{hd}xf32>) -> tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %cos_k = stablehlo.broadcast_in_dim %cos_row, dims = [0, 1] : (tensor<1x{half_hd}xf32>) -> tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %sin_k = stablehlo.broadcast_in_dim %sin_row, dims = [0, 1] : (tensor<1x{half_hd}xf32>) -> tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %kr_a = stablehlo.multiply %k_lo, %cos_k : tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %kr_b = stablehlo.multiply %k_hi, %sin_k : tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %kr_0 = stablehlo.subtract %kr_a, %kr_b : tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %kr_c = stablehlo.multiply %k_lo, %sin_k : tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %kr_d = stablehlo.multiply %k_hi, %cos_k : tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %kr_1 = stablehlo.add %kr_c, %kr_d : tensor<{nkv}x{half_hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %k_rot = stablehlo.concatenate %kr_0, %kr_1, dim = 1 : (tensor<{nkv}x{half_hd}xf32>, tensor<{nkv}x{half_hd}xf32>) -> tensor<{nkv}x{hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %k_3d = stablehlo.reshape %k_rot : (tensor<{nkv}x{hd}xf32>) -> tensor<{nkv}x1x{hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %k_3d_bf = stablehlo.convert %k_3d : (tensor<{nkv}x1x{hd}xf32>) -> tensor<{nkv}x1x{hd}xbf16>"
    );
    let _ = writeln!(
        s,
        "    %v_3d_bf = stablehlo.convert %v_h : (tensor<{nkv}x1x{hd}xf32>) -> tensor<{nkv}x1x{hd}xbf16>"
    );

    // 4. In-HBM KV-Cache update via dynamic_update_slice
    let _ = writeln!(
        s,
        "    %k_cache_new = stablehlo.dynamic_update_slice %k_cache, %k_3d_bf, %c0_i32, %pos, %c0_i32 : (tensor<{nkv}x{max_s}x{hd}xbf16>, tensor<{nkv}x1x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{nkv}x{max_s}x{hd}xbf16>"
    );
    let _ = writeln!(
        s,
        "    %v_cache_new = stablehlo.dynamic_update_slice %v_cache, %v_3d_bf, %c0_i32, %pos, %c0_i32 : (tensor<{nkv}x{max_s}x{hd}xbf16>, tensor<{nkv}x1x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{nkv}x{max_s}x{hd}xbf16>"
    );

    // 5. GQA repeat KV heads if nh > nkv
    let (k_attn_var, v_attn_var) = if nh == nkv {
        ("%k_cache_new", "%v_cache_new")
    } else {
        let rep = nh / nkv;
        let _ = writeln!(
            s,
            "    %k_exp = stablehlo.broadcast_in_dim %k_cache_new, dims = [0, 2, 3] : (tensor<{nkv}x{max_s}x{hd}xbf16>) -> tensor<{nkv}x{rep}x{max_s}x{hd}xbf16>"
        );
        let _ = writeln!(
            s,
            "    %k_gqa = stablehlo.reshape %k_exp : (tensor<{nkv}x{rep}x{max_s}x{hd}xbf16>) -> tensor<{nh}x{max_s}x{hd}xbf16>"
        );
        let _ = writeln!(
            s,
            "    %v_exp = stablehlo.broadcast_in_dim %v_cache_new, dims = [0, 2, 3] : (tensor<{nkv}x{max_s}x{hd}xbf16>) -> tensor<{nkv}x{rep}x{max_s}x{hd}xbf16>"
        );
        let _ = writeln!(
            s,
            "    %v_gqa = stablehlo.reshape %v_exp : (tensor<{nkv}x{rep}x{max_s}x{hd}xbf16>) -> tensor<{nh}x{max_s}x{hd}xbf16>"
        );
        ("%k_gqa", "%v_gqa")
    };

    // 6. Causal masked softmax attention
    let _ = writeln!(
        s,
        "    %q_3d_bf = stablehlo.convert %q_3d : (tensor<{nh}x1x{hd}xf32>) -> tensor<{nh}x1x{hd}xbf16>"
    );
    let _ = writeln!(
        s,
        "    %scores0 = stablehlo.dot_general %q_3d_bf, {k_attn_var}, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<{nh}x1x{hd}xbf16>, tensor<{nh}x{max_s}x{hd}xbf16>) -> tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %scores1 = stablehlo.multiply %scores0, %c_scale : tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %idx_s = stablehlo.iota dim = 2 : tensor<{nh}x1x{max_s}xi32>"
    );
    let _ = writeln!(
        s,
        "    %pos_b = stablehlo.broadcast_in_dim %pos, dims = [] : (tensor<i32>) -> tensor<{nh}x1x{max_s}xi32>"
    );
    let _ = writeln!(
        s,
        "    %mask = stablehlo.compare LE, %idx_s, %pos_b, SIGNED : (tensor<{nh}x1x{max_s}xi32>, tensor<{nh}x1x{max_s}xi32>) -> tensor<{nh}x1x{max_s}xi1>"
    );
    let _ = writeln!(
        s,
        "    %scores_m = stablehlo.select %mask, %scores1, %c_neg_inf : tensor<{nh}x1x{max_s}xi1>, tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %c_ninf_s = stablehlo.constant dense<-1.0e+30> : tensor<f32>"
    );
    let _ = writeln!(
        s,
        "    %s_max = stablehlo.reduce(%scores_m init: %c_ninf_s) across dimensions = [2] : (tensor<{nh}x1x{max_s}xf32>, tensor<f32>) -> tensor<{nh}x1xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.maximum %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}"
    );
    let _ = writeln!(
        s,
        "    %s_max_b = stablehlo.broadcast_in_dim %s_max, dims = [0, 1] : (tensor<{nh}x1xf32>) -> tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %s_sh = stablehlo.subtract %scores_m, %s_max_b : tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %s_exp = stablehlo.exponential %s_sh : tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %s_sum = stablehlo.reduce(%s_exp init: %c0_f32) across dimensions = [2] : (tensor<{nh}x1x{max_s}xf32>, tensor<f32>) -> tensor<{nh}x1xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}"
    );
    let _ = writeln!(
        s,
        "    %s_sum_b = stablehlo.broadcast_in_dim %s_sum, dims = [0, 1] : (tensor<{nh}x1xf32>) -> tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %probs = stablehlo.divide %s_exp, %s_sum_b : tensor<{nh}x1x{max_s}xf32>"
    );
    let _ = writeln!(
        s,
        "    %probs_bf = stablehlo.convert %probs : (tensor<{nh}x1x{max_s}xf32>) -> tensor<{nh}x1x{max_s}xbf16>"
    );
    let _ = writeln!(
        s,
        "    %ctx = stablehlo.dot_general %probs_bf, {v_attn_var}, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<{nh}x1x{max_s}xbf16>, tensor<{nh}x{max_s}x{hd}xbf16>) -> tensor<{nh}x1x{hd}xf32>"
    );
    let _ = writeln!(
        s,
        "    %ctx_2d = stablehlo.reshape %ctx : (tensor<{nh}x1x{hd}xf32>) -> tensor<1x{q_dim}xf32>"
    );
    let _ = writeln!(
        s,
        "    %ctx_bf = stablehlo.convert %ctx_2d : (tensor<1x{q_dim}xf32>) -> tensor<1x{q_dim}xbf16>"
    );

    // 7. O projection + residual
    let _ = writeln!(
        s,
        "    %o0 = stablehlo.dot_general %ctx_bf, %wo, contracting_dims = [1] x [1] : (tensor<1x{q_dim}xbf16>, tensor<{d}x{q_dim}xbf16>) -> tensor<1x{d}xf32>"
    );
    let o_cur = if spec.has_o_bias {
        let _ = writeln!(
            s,
            "    %ob_b = stablehlo.broadcast_in_dim %ob, dims = [1] : (tensor<{d}xf32>) -> tensor<1x{d}xf32>"
        );
        let _ = writeln!(s, "    %o1 = stablehlo.add %o0, %ob_b : tensor<1x{d}xf32>");
        "%o1"
    } else {
        "%o0"
    };
    let _ = writeln!(
        s,
        "    %h_mid = stablehlo.add %x, {o_cur} : tensor<1x{d}xf32>"
    );

    // 8. FFN RMSNorm + SwiGLU MLP + residual
    let _ = writeln!(
        s,
        "    %hm_sq = stablehlo.multiply %h_mid, %h_mid : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %hm_sum = stablehlo.reduce(%hm_sq init: %c0_f32) across dimensions = [1] : (tensor<1x{d}xf32>, tensor<f32>) -> tensor<1xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}"
    );
    let _ = writeln!(
        s,
        "    %hm_sum2 = stablehlo.reshape %hm_sum : (tensor<1xf32>) -> tensor<1x1xf32>"
    );
    let _ = writeln!(
        s,
        "    %hm_mean = stablehlo.multiply %hm_sum2, %c_inv_d : tensor<1x1xf32>"
    );
    let _ = writeln!(
        s,
        "    %hm_var = stablehlo.add %hm_mean, %c_eps : tensor<1x1xf32>"
    );
    let _ = writeln!(s, "    %rstd2 = stablehlo.rsqrt %hm_var : tensor<1x1xf32>");
    let _ = writeln!(
        s,
        "    %rstd2_b = stablehlo.broadcast_in_dim %rstd2, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %fn_b = stablehlo.broadcast_in_dim %fn_g, dims = [1] : (tensor<{d}xf32>) -> tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %xn2_0 = stablehlo.multiply %h_mid, %rstd2_b : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %xn2 = stablehlo.multiply %xn2_0, %fn_b : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %xn2_bf = stablehlo.convert %xn2 : (tensor<1x{d}xf32>) -> tensor<1x{d}xbf16>"
    );

    let _ = writeln!(
        s,
        "    %gate = stablehlo.dot_general %xn2_bf, %wg, contracting_dims = [1] x [1] : (tensor<1x{d}xbf16>, tensor<{ff}x{d}xbf16>) -> tensor<1x{ff}xf32>"
    );
    let _ = writeln!(
        s,
        "    %up = stablehlo.dot_general %xn2_bf, %wu, contracting_dims = [1] x [1] : (tensor<1x{d}xbf16>, tensor<{ff}x{d}xbf16>) -> tensor<1x{ff}xf32>"
    );
    let _ = writeln!(
        s,
        "    %sig = stablehlo.logistic %gate : tensor<1x{ff}xf32>"
    );
    let _ = writeln!(
        s,
        "    %silu = stablehlo.multiply %gate, %sig : tensor<1x{ff}xf32>"
    );
    let _ = writeln!(
        s,
        "    %sw = stablehlo.multiply %silu, %up : tensor<1x{ff}xf32>"
    );
    let _ = writeln!(
        s,
        "    %sw_bf = stablehlo.convert %sw : (tensor<1x{ff}xf32>) -> tensor<1x{ff}xbf16>"
    );
    let _ = writeln!(
        s,
        "    %down = stablehlo.dot_general %sw_bf, %wd, contracting_dims = [1] x [1] : (tensor<1x{ff}xbf16>, tensor<{d}x{ff}xbf16>) -> tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    %x_out = stablehlo.add %h_mid, %down : tensor<1x{d}xf32>"
    );
    let _ = writeln!(
        s,
        "    return %x_out, %k_cache_new, %v_cache_new : tensor<1x{d}xf32>, tensor<{nkv}x{max_s}x{hd}xbf16>, tensor<{nkv}x{max_s}x{hd}xbf16>"
    );
    let _ = writeln!(s, "  }}");
    let _ = writeln!(s, "}}");
    s
}

/// Emits StableHLO MLIR for final RMSNorm + BF16 MXU LM Head projection (`[1, D] -> [1, V]`).
pub fn emit_tpu_lm_head_mlir(d_model: usize, vocab_size: usize, eps: f32) -> String {
    let inv_d = 1.0f32 / (d_model as f32);
    format!(
        "module @ochreml_tpu_lm_head {{\n\
         \x20 func.func @main(%x: tensor<1x{d_model}xf32>, %g: tensor<{d_model}xf32>, %w: tensor<{vocab_size}x{d_model}xbf16>) -> tensor<1x{vocab_size}xf32> {{\n\
         \x20   %c0 = stablehlo.constant dense<0.0> : tensor<f32>\n\
         \x20   %c_eps = stablehlo.constant dense<{eps:.8e}> : tensor<1x1xf32>\n\
         \x20   %c_inv = stablehlo.constant dense<{inv_d:.8e}> : tensor<1x1xf32>\n\
         \x20   %sq = stablehlo.multiply %x, %x : tensor<1x{d_model}xf32>\n\
         \x20   %sm = stablehlo.reduce(%sq init: %c0) across dimensions = [1] : (tensor<1x{d_model}xf32>, tensor<f32>) -> tensor<1xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}\n\
         \x20   %sm2 = stablehlo.reshape %sm : (tensor<1xf32>) -> tensor<1x1xf32>\n\
         \x20   %mn = stablehlo.multiply %sm2, %c_inv : tensor<1x1xf32>\n\
         \x20   %vr = stablehlo.add %mn, %c_eps : tensor<1x1xf32>\n\
         \x20   %rs = stablehlo.rsqrt %vr : tensor<1x1xf32>\n\
         \x20   %rs_b = stablehlo.broadcast_in_dim %rs, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x{d_model}xf32>\n\
         \x20   %g_b = stablehlo.broadcast_in_dim %g, dims = [1] : (tensor<{d_model}xf32>) -> tensor<1x{d_model}xf32>\n\
         \x20   %n0 = stablehlo.multiply %x, %rs_b : tensor<1x{d_model}xf32>\n\
         \x20   %n1 = stablehlo.multiply %n0, %g_b : tensor<1x{d_model}xf32>\n\
         \x20   %n1_bf = stablehlo.convert %n1 : (tensor<1x{d_model}xf32>) -> tensor<1x{d_model}xbf16>\n\
         \x20   %logits = stablehlo.dot_general %n1_bf, %w, contracting_dims = [1] x [1] : (tensor<1x{d_model}xbf16>, tensor<{vocab_size}x{d_model}xbf16>) -> tensor<1x{vocab_size}xf32>\n\
         \x20   return %logits : tensor<1x{vocab_size}xf32>\n\
         \x20 }}\n\
         }}\n"
    )
}

/// Emits StableHLO MLIR for BF16 MXU linear forward (`Y = X @ W^T`) on TPU HBM weights.
pub fn emit_tpu_linear_nt_mlir(rows: usize, out_dim: usize, in_dim: usize) -> String {
    format!(
        "module @ochreml_tpu_lin_nt {{\n\
         \x20 func.func @main(%x: tensor<{rows}x{in_dim}xf32>, %w: tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{out_dim}xf32> {{\n\
         \x20   %x_bf = stablehlo.convert %x : (tensor<{rows}x{in_dim}xf32>) -> tensor<{rows}x{in_dim}xbf16>\n\
         \x20   %y = stablehlo.dot_general %x_bf, %w, contracting_dims = [1] x [1] : (tensor<{rows}x{in_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{out_dim}xf32>\n\
         \x20   return %y : tensor<{rows}x{out_dim}xf32>\n\
         \x20 }}\n\
         }}\n"
    )
}

/// Emits StableHLO MLIR for BF16 MXU linear backward (`dX = dY @ W`) on TPU HBM weights.
pub fn emit_tpu_linear_nn_mlir(rows: usize, out_dim: usize, in_dim: usize) -> String {
    format!(
        "module @ochreml_tpu_lin_nn {{\n\
         \x20 func.func @main(%dy: tensor<{rows}x{out_dim}xf32>, %w: tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{in_dim}xf32> {{\n\
         \x20   %dy_bf = stablehlo.convert %dy : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>\n\
         \x20   %dx = stablehlo.dot_general %dy_bf, %w, contracting_dims = [1] x [0] : (tensor<{rows}x{out_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{in_dim}xf32>\n\
         \x20   return %dx : tensor<{rows}x{in_dim}xf32>\n\
         \x20 }}\n\
         }}\n"
    )
}

/// Emits fused StableHLO MLIR for Chunked Linear Cross-Entropy (`h @ W^T -> softmax loss + d_hidden`)
/// executing completely on TPU MXU without ever downloading `[C, V]` logits to CPU (*≧ω≦*).
pub fn emit_tpu_lm_head_ce_mlir(chunk_tokens: usize, d_model: usize, vocab_size: usize) -> String {
    let c = chunk_tokens;
    let d = d_model;
    let v = vocab_size;
    format!(
        "module @ochreml_tpu_chunked_ce {{\n\
         \x20 func.func @main(%h: tensor<{c}x{d}xf32>, %w: tensor<{v}x{d}xbf16>, %tgts: tensor<{c}xi32>, %scale: tensor<f32>) -> (tensor<f32>, tensor<{c}x{d}xf32>) {{\n\
         \x20   %c0 = stablehlo.constant dense<0.0> : tensor<f32>\n\
         \x20   %c_ninf = stablehlo.constant dense<-1.0e+30> : tensor<f32>\n\
         \x20   %c1 = stablehlo.constant dense<1.0> : tensor<{c}x{v}xf32>\n\
         \x20   %c0_2d = stablehlo.constant dense<0.0> : tensor<{c}x{v}xf32>\n\
         \x20   %h_bf = stablehlo.convert %h : (tensor<{c}x{d}xf32>) -> tensor<{c}x{d}xbf16>\n\
         \x20   %logits = stablehlo.dot_general %h_bf, %w, contracting_dims = [1] x [1] : (tensor<{c}x{d}xbf16>, tensor<{v}x{d}xbf16>) -> tensor<{c}x{v}xf32>\n\
         \x20   %m = stablehlo.reduce(%logits init: %c_ninf) across dimensions = [1] : (tensor<{c}x{v}xf32>, tensor<f32>) -> tensor<{c}xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.maximum %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}\n\
         \x20   %m_b = stablehlo.broadcast_in_dim %m, dims = [0] : (tensor<{c}xf32>) -> tensor<{c}x{v}xf32>\n\
         \x20   %sh = stablehlo.subtract %logits, %m_b : tensor<{c}x{v}xf32>\n\
         \x20   %ex = stablehlo.exponential %sh : tensor<{c}x{v}xf32>\n\
         \x20   %sm = stablehlo.reduce(%ex init: %c0) across dimensions = [1] : (tensor<{c}x{v}xf32>, tensor<f32>) -> tensor<{c}xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}\n\
         \x20   %sm_b = stablehlo.broadcast_in_dim %sm, dims = [0] : (tensor<{c}xf32>) -> tensor<{c}x{v}xf32>\n\
         \x20   %probs = stablehlo.divide %ex, %sm_b : tensor<{c}x{v}xf32>\n\
         \x20   %lse = stablehlo.log %sm : tensor<{c}xf32>\n\
         \x20   %col = stablehlo.iota dim = 1 : tensor<{c}x{v}xi32>\n\
         \x20   %t_b = stablehlo.broadcast_in_dim %tgts, dims = [0] : (tensor<{c}xi32>) -> tensor<{c}x{v}xi32>\n\
         \x20   %eq = stablehlo.compare EQ, %col, %t_b, SIGNED : (tensor<{c}x{v}xi32>, tensor<{c}x{v}xi32>) -> tensor<{c}x{v}xi1>\n\
         \x20   %oh = stablehlo.select %eq, %c1, %c0_2d : tensor<{c}x{v}xi1>, tensor<{c}x{v}xf32>\n\
         \x20   %t_sh = stablehlo.multiply %sh, %oh : tensor<{c}x{v}xf32>\n\
         \x20   %t_val = stablehlo.reduce(%t_sh init: %c0) across dimensions = [1] : (tensor<{c}x{v}xf32>, tensor<f32>) -> tensor<{c}xf32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}\n\
         \x20   %nll = stablehlo.subtract %lse, %t_val : tensor<{c}xf32>\n\
         \x20   %loss_sum = stablehlo.reduce(%nll init: %c0) across dimensions = [0] : (tensor<{c}xf32>, tensor<f32>) -> tensor<f32> reducer(%a: tensor<f32>, %b: tensor<f32>) {{\n      %r = stablehlo.add %a, %b : tensor<f32>\n      stablehlo.return %r : tensor<f32>\n    }}\n\
         \x20   %dlog0 = stablehlo.subtract %probs, %oh : tensor<{c}x{v}xf32>\n\
         \x20   %sc_b = stablehlo.broadcast_in_dim %scale, dims = [] : (tensor<f32>) -> tensor<{c}x{v}xf32>\n\
         \x20   %dlog = stablehlo.multiply %dlog0, %sc_b : tensor<{c}x{v}xf32>\n\
         \x20   %dlog_bf = stablehlo.convert %dlog : (tensor<{c}x{v}xf32>) -> tensor<{c}x{v}xbf16>\n\
         \x20   %dh = stablehlo.dot_general %dlog_bf, %w, contracting_dims = [1] x [0] : (tensor<{c}x{v}xbf16>, tensor<{v}x{d}xbf16>) -> tensor<{c}x{d}xf32>\n\
         \x20   return %loss_sum, %dh : tensor<f32>, tensor<{c}x{d}xf32>\n\
         \x20 }}\n\
         }}\n"
    )
}

/// Uploads a `QuantizedMatrix` directly into TPU HBM as native `bf16` `[rows, cols]`.
fn upload_quant_as_tpu_bf16(sess: &TpuSession, qm: &QuantizedMatrix) -> OchreResult<TpuHbmBuffer> {
    let dims = [qm.rows as i64, qm.cols as i64];
    if qm.qtype == QuantType::BF16 {
        let mut bf16 = Vec::with_capacity(qm.rows * qm.cols);
        for chunk in qm.data.as_chunks::<2>().0 {
            bf16.push(u16::from_le_bytes(*chunk));
        }
        return sess.upload_bf16(&bf16, &dims);
    }
    let mut row_f32 = vec![0.0f32; qm.cols];
    let mut bf16 = Vec::with_capacity(qm.rows * qm.cols);
    for r in 0..qm.rows {
        qm.gather_row_f32(r, &mut row_f32)?;
        bf16.extend(row_f32.iter().map(|&v| f32_to_bf16(v)));
    }
    sess.upload_bf16(&bf16, &dims)
}

fn upload_frozen_proj_tpu_bf16(
    sess: &TpuSession,
    proj: &FrozenProj<'_>,
) -> OchreResult<TpuHbmBuffer> {
    match proj {
        FrozenProj::Quant(qm) => upload_quant_as_tpu_bf16(sess, qm),
        FrozenProj::Dense { weight, rows, cols } => {
            sess.upload_f32_as_bf16(weight, &[*rows as i64, *cols as i64])
        }
    }
}

struct TpuDecodeLayerHbm {
    mlir: String,
    cache_key: String,
    an: TpuHbmBuffer,
    wq: TpuHbmBuffer,
    wk: TpuHbmBuffer,
    wv: TpuHbmBuffer,
    wo: TpuHbmBuffer,
    fn_g: TpuHbmBuffer,
    wg: TpuHbmBuffer,
    wu: TpuHbmBuffer,
    wd: TpuHbmBuffer,
    qb: Option<TpuHbmBuffer>,
    kb: Option<TpuHbmBuffer>,
    vb: Option<TpuHbmBuffer>,
    ob: Option<TpuHbmBuffer>,
    qn: Option<TpuHbmBuffer>,
    kn: Option<TpuHbmBuffer>,
    k_cache: TpuHbmBuffer,
    v_cache: TpuHbmBuffer,
}

/// Persistent HBM-resident TPU decode state for `Compact` `CausalLM` models (v5e-1 / v6e-1) (＾▽＾).
pub(crate) struct TpuCompactDecodeState {
    tpu_id: usize,
    cur_len: usize,
    max_kv_len: usize,
    layers: Vec<TpuDecodeLayerHbm>,
    final_norm: TpuHbmBuffer,
    lm_head: TpuHbmBuffer,
    lm_head_mlir: String,
    lm_head_key: String,
    host_h: Vec<f32>,
}

/// Initializes an HBM-resident TPU decode session if PJRT TPU runtime is active.
/// Returns `None` cleanly on non-TPU hosts or unsupported configurations (e.g. interleaved RoPE or LoRA).
pub(crate) fn try_init_tpu_compact_decode(
    tpu_id: usize,
    config: &CausalLMConfig,
    c: &CompactWeights,
    has_lora: bool,
    total_len: usize,
) -> Option<TpuCompactDecodeState> {
    if has_lora || config.rope_interleaved {
        return None;
    }
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let ffn_dim = config.ffn_hidden_dim;
    let vocab_size = config.vocab_size;
    let max_kv_len = total_len.max(16).next_power_of_two();
    let kv_zeros = vec![0u16; num_kv_heads * max_kv_len * head_dim];
    let kv_dims = [num_kv_heads as i64, max_kv_len as i64, head_dim as i64];

    tpu_nn::with_tpu_session(tpu_id, |sess| {
        let mut layers = Vec::with_capacity(c.layers.len());
        for b in &c.layers {
            let spec = TpuDecodeBlockSpec {
                d_model,
                num_heads,
                num_kv_heads,
                head_dim,
                ffn_dim,
                max_kv_len,
                norm_eps_bits: config.norm_eps.to_bits(),
                has_q_bias: b.q_bias.is_some(),
                has_k_bias: b.k_bias.is_some(),
                has_v_bias: b.v_bias.is_some(),
                has_o_bias: b.o_bias.is_some(),
                has_q_norm: b.q_norm.is_some(),
                has_k_norm: b.k_norm.is_some(),
            };
            let cache_key = spec.cache_key();
            let mlir = emit_tpu_decode_block_mlir(&spec);
            let q_dim = num_heads * head_dim;
            let kv_dim = num_kv_heads * head_dim;
            layers.push(TpuDecodeLayerHbm {
                mlir,
                cache_key,
                an: sess.upload_f32(&b.attn_norm, &[d_model as i64])?,
                wq: upload_quant_as_tpu_bf16(sess, &b.q_proj)?,
                wk: upload_quant_as_tpu_bf16(sess, &b.k_proj)?,
                wv: upload_quant_as_tpu_bf16(sess, &b.v_proj)?,
                wo: upload_quant_as_tpu_bf16(sess, &b.o_proj)?,
                fn_g: sess.upload_f32(&b.ffn_norm, &[d_model as i64])?,
                wg: upload_quant_as_tpu_bf16(sess, &b.w_gate)?,
                wu: upload_quant_as_tpu_bf16(sess, &b.w_up)?,
                wd: upload_quant_as_tpu_bf16(sess, &b.w_down)?,
                qb: b
                    .q_bias
                    .as_deref()
                    .map(|v| sess.upload_f32(v, &[q_dim as i64]))
                    .transpose()?,
                kb: b
                    .k_bias
                    .as_deref()
                    .map(|v| sess.upload_f32(v, &[kv_dim as i64]))
                    .transpose()?,
                vb: b
                    .v_bias
                    .as_deref()
                    .map(|v| sess.upload_f32(v, &[kv_dim as i64]))
                    .transpose()?,
                ob: b
                    .o_bias
                    .as_deref()
                    .map(|v| sess.upload_f32(v, &[d_model as i64]))
                    .transpose()?,
                qn: b
                    .q_norm
                    .as_deref()
                    .map(|v| sess.upload_f32(v, &[head_dim as i64]))
                    .transpose()?,
                kn: b
                    .k_norm
                    .as_deref()
                    .map(|v| sess.upload_f32(v, &[head_dim as i64]))
                    .transpose()?,
                k_cache: sess.upload_bf16(&kv_zeros, &kv_dims)?,
                v_cache: sess.upload_bf16(&kv_zeros, &kv_dims)?,
            });
        }
        let head = c.lm_head.as_ref().unwrap_or(&c.tok_embeddings);
        let final_norm = sess.upload_f32(&c.final_norm, &[d_model as i64])?;
        let lm_head = upload_quant_as_tpu_bf16(sess, head)?;
        let lm_head_mlir = emit_tpu_lm_head_mlir(d_model, vocab_size, config.norm_eps);
        let lm_head_key = format!(
            "ochre_tpu_head_d{d_model}_v{vocab_size}_e{:08x}",
            config.norm_eps.to_bits()
        );
        Ok(TpuCompactDecodeState {
            tpu_id,
            cur_len: 0,
            max_kv_len,
            layers,
            final_norm,
            lm_head,
            lm_head_mlir,
            lm_head_key,
            host_h: vec![0.0f32; d_model],
        })
    })
    .and_then(|res| res.ok())
}

/// Executes 1 or more decode tokens through HBM-resident TPU StableHLO blocks and writes final
/// logits `[vocab_size]` into `logits_out`.
pub(crate) fn tpu_compact_forward_tokens(
    c: &CompactWeights,
    config: &CausalLMConfig,
    st: &mut TpuCompactDecodeState,
    token_ids: &[usize],
    logits_out: &mut [f32],
) -> OchreResult<()> {
    if token_ids.is_empty() {
        return Err(OchreError::EmptyData);
    }
    let d_model = config.d_model;
    let head_dim = config.effective_head_dim();
    let half_hd = head_dim / 2;
    let num_kv_heads = config.num_kv_heads;
    let vocab_size = config.vocab_size;

    let res = tpu_nn::with_tpu_session(st.tpu_id, |sess| {
        let n_toks = token_ids.len();
        for (ti, &tok_id) in token_ids.iter().enumerate() {
            let cur_pos = st.cur_len;
            if cur_pos >= st.max_kv_len {
                return Err(OchreError::InvalidParameter(format!(
                    "TPU KV-cache overflow: pos={cur_pos} >= max_kv_len={} ( >_< )",
                    st.max_kv_len
                )));
            }
            c.tok_embeddings.gather_row_f32(tok_id, &mut st.host_h)?;
            let mut h_buf = sess.upload_f32(&st.host_h, &[1, d_model as i64])?;
            let pos_buf = sess.upload_i32(&[cur_pos as i32], &[])?;
            let rope_off = cur_pos * half_hd;
            let cos_buf = sess.upload_f32(
                &c.rope.cos_table[rope_off..rope_off + half_hd],
                &[1, half_hd as i64],
            )?;
            let sin_buf = sess.upload_f32(
                &c.rope.sin_table[rope_off..rope_off + half_hd],
                &[1, half_hd as i64],
            )?;

            let out_specs = [
                (vec![1i64, d_model as i64], false),
                (
                    vec![num_kv_heads as i64, st.max_kv_len as i64, head_dim as i64],
                    true,
                ),
                (
                    vec![num_kv_heads as i64, st.max_kv_len as i64, head_dim as i64],
                    true,
                ),
            ];
            for layer in &mut st.layers {
                let mut inputs: Vec<&TpuHbmBuffer> = vec![
                    &h_buf,
                    &layer.k_cache,
                    &layer.v_cache,
                    &pos_buf,
                    &cos_buf,
                    &sin_buf,
                    &layer.an,
                    &layer.wq,
                    &layer.wk,
                    &layer.wv,
                    &layer.wo,
                    &layer.fn_g,
                    &layer.wg,
                    &layer.wu,
                    &layer.wd,
                ];
                if let Some(ref b) = layer.qb {
                    inputs.push(b);
                }
                if let Some(ref b) = layer.kb {
                    inputs.push(b);
                }
                if let Some(ref b) = layer.vb {
                    inputs.push(b);
                }
                if let Some(ref b) = layer.ob {
                    inputs.push(b);
                }
                if let Some(ref n) = layer.qn {
                    inputs.push(n);
                }
                if let Some(ref n) = layer.kn {
                    inputs.push(n);
                }
                let mut outs =
                    sess.compile_and_run(&layer.cache_key, &layer.mlir, &inputs, &out_specs)?;
                layer.v_cache = outs.pop().ok_or_else(|| {
                    OchreError::DeviceError("TPU decode block missing v_cache output".into())
                })?;
                layer.k_cache = outs.pop().ok_or_else(|| {
                    OchreError::DeviceError("TPU decode block missing k_cache output".into())
                })?;
                h_buf = outs.pop().ok_or_else(|| {
                    OchreError::DeviceError("TPU decode block missing hidden output".into())
                })?;
            }
            st.cur_len = cur_pos + 1;

            if ti + 1 == n_toks {
                let head_outs = sess.compile_and_run(
                    &st.lm_head_key,
                    &st.lm_head_mlir,
                    &[&h_buf, &st.final_norm, &st.lm_head],
                    &[(vec![1i64, vocab_size as i64], false)],
                )?;
                sess.download_f32(&head_outs[0], &mut logits_out[..vocab_size])?;
            }
        }
        Ok(())
    });

    match res {
        Some(r) => r,
        None => Err(OchreError::DeviceError(
            "TPU PJRT session unavailable during decode (´；ω；`)".into(),
        )),
    }
}

/// Input source for TPU HBM-resident BF16-LoRA training.
pub(crate) enum TpuLoRABatchSource<'a> {
    Fixed {
        input_ids: &'a [usize],
        targets: &'a [usize],
        batch: usize,
        seq_len: usize,
    },
    Dataset(&'a mut TokenDataset),
}

struct TpuFrozenLayerHbm {
    wq: TpuHbmBuffer,
    wk: TpuHbmBuffer,
    wv: TpuHbmBuffer,
    wo: TpuHbmBuffer,
    wg: TpuHbmBuffer,
    wu: TpuHbmBuffer,
    wd: TpuHbmBuffer,
}

fn tpu_linear_nt(
    sess: &TpuSession,
    x: &[f32],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    w_hbm: &TpuHbmBuffer,
    out: &mut [f32],
) -> OchreResult<()> {
    let key = format!("ochre_tpu_lin_nt_r{rows}_o{out_dim}_i{in_dim}");
    let mlir = emit_tpu_linear_nt_mlir(rows, out_dim, in_dim);
    let x_buf = sess.upload_f32(x, &[rows as i64, in_dim as i64])?;
    let outs = sess.compile_and_run(
        &key,
        &mlir,
        &[&x_buf, w_hbm],
        &[(vec![rows as i64, out_dim as i64], false)],
    )?;
    sess.download_f32(&outs[0], out)
}

#[allow(clippy::too_many_arguments)]
fn tpu_linear_nn_add(
    sess: &TpuSession,
    dy: &[f32],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    w_hbm: &TpuHbmBuffer,
    dx_out: &mut [f32],
    beta: f32,
    tmp: &mut [f32],
) -> OchreResult<()> {
    let key = format!("ochre_tpu_lin_nn_r{rows}_o{out_dim}_i{in_dim}");
    let mlir = emit_tpu_linear_nn_mlir(rows, out_dim, in_dim);
    let dy_buf = sess.upload_f32(dy, &[rows as i64, out_dim as i64])?;
    let outs = sess.compile_and_run(
        &key,
        &mlir,
        &[&dy_buf, w_hbm],
        &[(vec![rows as i64, in_dim as i64], false)],
    )?;
    if beta == 0.0 {
        sess.download_f32(&outs[0], dx_out)
    } else {
        sess.download_f32(&outs[0], tmp)?;
        for (dst, &v) in dx_out.iter_mut().zip(tmp.iter()) {
            *dst = beta * *dst + v;
        }
        Ok(())
    }
}

fn apply_lora_fwd_cpu(
    adapter: Option<&LoRAAdapterMatrix>,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) -> OchreResult<()> {
    if let Some(a) = adapter {
        a.forward_add(x, rows, out)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_lora_bwd_cpu(
    adapter: Option<&LoRAAdapterMatrix>,
    slot: Option<(usize, usize)>,
    dy: &[f32],
    x: &[f32],
    rows: usize,
    dx_out: &mut [f32],
    grads: &mut [Vec<f32>],
    lora_tmp: &mut [f32],
    lora_grad: &mut [f32],
) -> OchreResult<()> {
    let (Some(a), Some((idx_a, idx_b))) = (adapter, slot) else {
        return Ok(());
    };
    let r = a.rank;
    let scale = a.alpha / (r as f32);
    let tmp = &mut lora_tmp[..rows * r];
    let g_tmp = &mut lora_grad[..rows * r];
    sgemm(rows, r, a.in_features, x, &a.a, tmp, false, true, 1.0, 0.0)?;
    sgemm(
        a.out_features,
        r,
        rows,
        dy,
        tmp,
        &mut grads[idx_b],
        true,
        false,
        scale,
        1.0,
    )?;
    sgemm(
        rows,
        r,
        a.out_features,
        dy,
        &a.b,
        g_tmp,
        false,
        false,
        1.0,
        0.0,
    )?;
    sgemm(
        r,
        a.in_features,
        rows,
        g_tmp,
        x,
        &mut grads[idx_a],
        true,
        false,
        scale,
        1.0,
    )?;
    sgemm(
        rows,
        a.in_features,
        r,
        g_tmp,
        &a.a,
        dx_out,
        false,
        false,
        scale,
        1.0,
    )
}

/// Runs TPU HBM-resident BF16-LoRA fine-tuning on `v5e-1` / `v6e-1` TPU (*≧ω≦*).
///
/// All frozen base layer weights and `lm_head` stay resident in TPU HBM in native `bf16`; all
/// heavy dense projections (`Q/K/V/O/gate/up/down`) and Chunked Linear Cross-Entropy execute on
/// TPU MXU. Returns `None` cleanly when TPU PJRT runtime is absent (graceful CPU fallback).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tpu_qlora_hbm(
    tpu_id: usize,
    config: &CausalLMConfig,
    weights: &CausalLMWeights,
    lora: &mut CausalLMLoRA,
    grad_map: &LoRAGradMap,
    opts: &LoRATrainOptions,
    mut source: TpuLoRABatchSource<'_>,
) -> Option<OchreResult<Vec<f32>>> {
    let view = match FrozenModelView::new(config, weights) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let (batch, seq_len) = match &source {
        TpuLoRABatchSource::Fixed { batch, seq_len, .. } => (*batch, *seq_len),
        TpuLoRABatchSource::Dataset(ds) => (ds.batch_size(), ds.seq_len()),
    };
    let micro_batch = if batch.is_multiple_of(opts.grad_accum_steps) {
        batch / opts.grad_accum_steps
    } else {
        1
    };
    let rows = micro_batch * seq_len;
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = config.ffn_hidden_dim;
    let vocab_size = config.vocab_size;
    let num_layers = config.num_layers;
    let c_max = opts.chunk_tokens.min(rows).max(1);

    tpu_nn::with_tpu_session(tpu_id, |sess| {
        // Upload all frozen base weights ONCE to TPU HBM in native BF16
        let mut hbm_layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let layer = view.layer(l);
            hbm_layers.push(TpuFrozenLayerHbm {
                wq: upload_frozen_proj_tpu_bf16(sess, &layer.q_proj())?,
                wk: upload_frozen_proj_tpu_bf16(sess, &layer.k_proj())?,
                wv: upload_frozen_proj_tpu_bf16(sess, &layer.v_proj())?,
                wo: upload_frozen_proj_tpu_bf16(sess, &layer.o_proj())?,
                wg: upload_frozen_proj_tpu_bf16(sess, &layer.w_gate())?,
                wu: upload_frozen_proj_tpu_bf16(sess, &layer.w_up())?,
                wd: upload_frozen_proj_tpu_bf16(sess, &layer.w_down())?,
            });
        }
        let hbm_lm_head = match weights {
            CausalLMWeights::Compact(c) => {
                let qm = if config.tie_word_embeddings {
                    &c.tok_embeddings
                } else {
                    c.lm_head.as_ref().unwrap_or(&c.tok_embeddings)
                };
                upload_quant_as_tpu_bf16(sess, qm)?
            }
            CausalLMWeights::Trainable(t) => {
                let w = if config.tie_word_embeddings {
                    &t.tok_embeddings.weight.data
                } else {
                    &t.lm_head.weight.data
                };
                sess.upload_f32_as_bf16(w, &[vocab_size as i64, d_model as i64])?
            }
        };

        let mut optimizer = LoRAOptimizer::new(opts.optimizer, opts.lr, opts.weight_decay)?;
        let mut loss_scaler = if opts.use_loss_scaler {
            DynamicLossScaler::default_enabled()
        } else {
            DynamicLossScaler::disabled()
        };
        let mut grads = grad_map.alloc_grads(lora);
        let mut loss_history = Vec::with_capacity(opts.steps);

        let max_rank = lora
            .layers
            .iter()
            .flat_map(|ll| {
                [
                    &ll.q_proj,
                    &ll.k_proj,
                    &ll.v_proj,
                    &ll.o_proj,
                    &ll.gate_proj,
                    &ll.up_proj,
                    &ll.down_proj,
                ]
                .into_iter()
                .flatten()
            })
            .map(|a| a.rank)
            .max()
            .unwrap_or(1);

        let mut layer_x_in: Vec<Vec<f32>> = (0..num_layers)
            .map(|_| vec![0.0f32; rows * d_model])
            .collect();
        let mut x_after = vec![0.0f32; rows * d_model];
        let mut final_norm_out = vec![0.0f32; rows * d_model];
        let mut final_rstd = vec![0.0f32; rows];
        let mut d_norm = vec![0.0f32; rows * d_model];
        let mut d_h = vec![0.0f32; rows * d_model];
        let mut d_h_next = vec![0.0f32; rows * d_model];
        let mut dx_tmp = vec![0.0f32; rows * d_model.max(ffn_dim).max(q_dim)];

        // Activation checkpointing: reuse 1 block scratch across all layers
        let mut xn1 = vec![0.0f32; rows * d_model];
        let mut rstd1 = vec![0.0f32; rows];
        let mut q_bshd = vec![0.0f32; rows * q_dim];
        let mut k_bshd = vec![0.0f32; rows * kv_dim];
        let mut v_bshd = vec![0.0f32; rows * kv_dim];
        let mut q_pre = vec![0.0f32; rows * q_dim];
        let mut q_rstd = vec![0.0f32; rows * num_heads];
        let mut k_pre = vec![0.0f32; rows * kv_dim];
        let mut k_rstd = vec![0.0f32; rows * num_kv_heads];
        let mut q_bhsd = vec![0.0f32; rows * q_dim];
        let mut k_bhsd = vec![0.0f32; rows * kv_dim];
        let mut v_bhsd = vec![0.0f32; rows * kv_dim];
        let mut attn_bhsd = vec![0.0f32; rows * q_dim];
        let mut lse = vec![0.0f32; micro_batch * num_heads * seq_len];
        let mut attn_bshd = vec![0.0f32; rows * q_dim];
        let mut h_mid = vec![0.0f32; rows * d_model];
        let mut xn2 = vec![0.0f32; rows * d_model];
        let mut rstd2 = vec![0.0f32; rows];
        let mut gate = vec![0.0f32; rows * ffn_dim];
        let mut up = vec![0.0f32; rows * ffn_dim];
        let mut silu = vec![0.0f32; rows * ffn_dim];
        let mut swiglu_out = vec![0.0f32; rows * ffn_dim];
        let mut d_swiglu = vec![0.0f32; rows * ffn_dim];
        let mut d_gate = vec![0.0f32; rows * ffn_dim];
        let mut d_up = vec![0.0f32; rows * ffn_dim];
        let mut d_attn_bshd = vec![0.0f32; rows * q_dim];
        let mut d_attn_bhsd = vec![0.0f32; rows * q_dim];
        let mut dq_bhsd = vec![0.0f32; rows * q_dim];
        let mut dk_bhsd = vec![0.0f32; rows * kv_dim];
        let mut dv_bhsd = vec![0.0f32; rows * kv_dim];
        let mut dq_bshd = vec![0.0f32; rows * q_dim];
        let mut dk_bshd = vec![0.0f32; rows * kv_dim];
        let mut dv_bshd = vec![0.0f32; rows * kv_dim];
        let mut lora_tmp = vec![0.0f32; rows * max_rank];
        let mut lora_grad = vec![0.0f32; rows * max_rank];

        for step in 0..opts.steps {
            let step_lr =
                compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
            optimizer.set_lr(step_lr);
            for g in &mut grads {
                g.fill(0.0);
            }
            let micro_scale = loss_scaler.current_scale() / (opts.grad_accum_steps as f32);
            let mut step_loss_acc = 0.0f64;

            let owned_batch;
            let (step_ids, step_tgts, step_batch): (&[usize], &[usize], usize) = match &mut source {
                TpuLoRABatchSource::Fixed {
                    input_ids,
                    targets,
                    batch,
                    ..
                } => (*input_ids, *targets, *batch),
                TpuLoRABatchSource::Dataset(ds) => {
                    let b = match ds.next_batch()? {
                        Some(b) => b,
                        None => {
                            ds.reset();
                            ds.next_batch()?.ok_or_else(|| {
                                OchreError::InvalidParameter(
                                    "TokenDataset yielded 0 batches ( >_< )".into(),
                                )
                            })?
                        }
                    };
                    validate_lm_training_inputs(
                        config,
                        &b.input_ids,
                        &b.targets,
                        b.batch,
                        b.seq_len,
                    )?;
                    owned_batch = b;
                    (
                        owned_batch.input_ids.as_slice(),
                        owned_batch.targets.as_slice(),
                        owned_batch.batch,
                    )
                }
            };

            for micro_step in 0..opts.grad_accum_steps {
                let (m_ids, m_tgts, _) = select_micro_batch(
                    step_ids,
                    step_tgts,
                    step_batch,
                    seq_len,
                    opts.grad_accum_steps,
                    step,
                    micro_step,
                );
                view.embed_tokens(m_ids, &mut layer_x_in[0])?;

                // Forward across all layers (activation checkpointing: store only layer_x_in[l])
                for l in 0..num_layers {
                    let layer = view.layer(l);
                    let hl = &hbm_layers[l];
                    let ll = &lora.layers[l];
                    rmsnorm_fwd_with_rstd_into_cpu(
                        &layer_x_in[l],
                        layer.attn_norm(),
                        rows,
                        d_model,
                        config.norm_eps,
                        &mut xn1,
                        &mut rstd1,
                    );
                    tpu_linear_nt(sess, &xn1, rows, q_dim, d_model, &hl.wq, &mut q_bshd)?;
                    apply_lora_fwd_cpu(ll.q_proj.as_ref(), &xn1, rows, &mut q_bshd)?;
                    add_bias_rows(&mut q_bshd, layer.q_bias(), rows, q_dim);

                    tpu_linear_nt(sess, &xn1, rows, kv_dim, d_model, &hl.wk, &mut k_bshd)?;
                    apply_lora_fwd_cpu(ll.k_proj.as_ref(), &xn1, rows, &mut k_bshd)?;
                    add_bias_rows(&mut k_bshd, layer.k_bias(), rows, kv_dim);

                    tpu_linear_nt(sess, &xn1, rows, kv_dim, d_model, &hl.wv, &mut v_bshd)?;
                    apply_lora_fwd_cpu(ll.v_proj.as_ref(), &xn1, rows, &mut v_bshd)?;
                    add_bias_rows(&mut v_bshd, layer.v_bias(), rows, kv_dim);

                    if let Some(qg) = layer.q_norm() {
                        q_pre.copy_from_slice(&q_bshd);
                        rmsnorm_fwd_with_rstd_into_cpu(
                            &q_pre,
                            qg,
                            rows * num_heads,
                            head_dim,
                            config.norm_eps,
                            &mut q_bshd,
                            &mut q_rstd,
                        );
                    }
                    if let Some(kg) = layer.k_norm() {
                        k_pre.copy_from_slice(&k_bshd);
                        rmsnorm_fwd_with_rstd_into_cpu(
                            &k_pre,
                            kg,
                            rows * num_kv_heads,
                            head_dim,
                            config.norm_eps,
                            &mut k_bshd,
                            &mut k_rstd,
                        );
                    }
                    transpose_bshd_to_bhsd_into(
                        &q_bshd,
                        &mut q_bhsd,
                        micro_batch,
                        seq_len,
                        num_heads,
                        head_dim,
                    );
                    transpose_bshd_to_bhsd_into(
                        &k_bshd,
                        &mut k_bhsd,
                        micro_batch,
                        seq_len,
                        num_kv_heads,
                        head_dim,
                    );
                    transpose_bshd_to_bhsd_into(
                        &v_bshd,
                        &mut v_bhsd,
                        micro_batch,
                        seq_len,
                        num_kv_heads,
                        head_dim,
                    );
                    if let Some(rope) = view.layer_rope(l) {
                        rope.apply_inplace(&mut q_bhsd, micro_batch, num_heads, seq_len, 0)?;
                        rope.apply_inplace(&mut k_bhsd, micro_batch, num_kv_heads, seq_len, 0)?;
                    }
                    flash_attention_forward_strided_into(
                        &q_bhsd,
                        &k_bhsd,
                        &v_bhsd,
                        micro_batch,
                        num_heads,
                        num_kv_heads,
                        seq_len,
                        seq_len,
                        seq_len,
                        head_dim,
                        true,
                        0,
                        &mut attn_bhsd,
                        Some(&mut lse),
                    )?;
                    transpose_bhsd_to_bshd_into(
                        &attn_bhsd,
                        &mut attn_bshd,
                        micro_batch,
                        num_heads,
                        seq_len,
                        head_dim,
                    );
                    tpu_linear_nt(sess, &attn_bshd, rows, d_model, q_dim, &hl.wo, &mut h_mid)?;
                    apply_lora_fwd_cpu(ll.o_proj.as_ref(), &attn_bshd, rows, &mut h_mid)?;
                    add_bias_rows(&mut h_mid, layer.o_bias(), rows, d_model);
                    for (dst, &r) in h_mid.iter_mut().zip(layer_x_in[l].iter()) {
                        *dst += r;
                    }
                    rmsnorm_fwd_with_rstd_into_cpu(
                        &h_mid,
                        layer.ffn_norm(),
                        rows,
                        d_model,
                        config.norm_eps,
                        &mut xn2,
                        &mut rstd2,
                    );
                    tpu_linear_nt(sess, &xn2, rows, ffn_dim, d_model, &hl.wg, &mut gate)?;
                    apply_lora_fwd_cpu(ll.gate_proj.as_ref(), &xn2, rows, &mut gate)?;
                    tpu_linear_nt(sess, &xn2, rows, ffn_dim, d_model, &hl.wu, &mut up)?;
                    apply_lora_fwd_cpu(ll.up_proj.as_ref(), &xn2, rows, &mut up)?;
                    simd_silu_fwd_into(&gate, &mut silu);
                    for ((sw, &si), &uv) in swiglu_out.iter_mut().zip(silu.iter()).zip(up.iter()) {
                        *sw = si * uv;
                    }
                    let next_buf = if l + 1 < num_layers {
                        &mut layer_x_in[l + 1]
                    } else {
                        &mut x_after
                    };
                    tpu_linear_nt(sess, &swiglu_out, rows, d_model, ffn_dim, &hl.wd, next_buf)?;
                    apply_lora_fwd_cpu(ll.down_proj.as_ref(), &swiglu_out, rows, next_buf)?;
                    for (dst, &hm) in next_buf.iter_mut().zip(h_mid.iter()) {
                        *dst += hm;
                    }
                }

                // Final RMSNorm + TPU MXU Chunked Linear Cross-Entropy
                rmsnorm_fwd_with_rstd_into_cpu(
                    &x_after,
                    view.final_norm(),
                    rows,
                    d_model,
                    config.norm_eps,
                    &mut final_norm_out,
                    &mut final_rstd,
                );
                let mut start = 0usize;
                while start < rows {
                    let c = (rows - start).min(c_max);
                    let h_slice = &final_norm_out[start * d_model..(start + c) * d_model];
                    let t_i32: Vec<i32> =
                        m_tgts[start..start + c].iter().map(|&t| t as i32).collect();
                    let chunk_scale = micro_scale / (rows as f32);
                    let ce_key = format!("ochre_tpu_ce_c{c}_d{d_model}_v{vocab_size}");
                    let ce_mlir = emit_tpu_lm_head_ce_mlir(c, d_model, vocab_size);
                    let h_buf = sess.upload_f32(h_slice, &[c as i64, d_model as i64])?;
                    let t_buf = sess.upload_i32(&t_i32, &[c as i64])?;
                    let s_buf = sess.upload_f32(&[chunk_scale], &[])?;
                    let outs = sess.compile_and_run(
                        &ce_key,
                        &ce_mlir,
                        &[&h_buf, &hbm_lm_head, &t_buf, &s_buf],
                        &[(vec![], false), (vec![c as i64, d_model as i64], false)],
                    )?;
                    let mut loss_chunk = [0.0f32; 1];
                    sess.download_f32(&outs[0], &mut loss_chunk)?;
                    step_loss_acc += loss_chunk[0] as f64;
                    sess.download_f32(
                        &outs[1],
                        &mut d_norm[start * d_model..(start + c) * d_model],
                    )?;
                    start += c;
                }

                rmsnorm_bwd_dx_only_cpu(
                    &d_norm,
                    &x_after,
                    view.final_norm(),
                    &final_rstd,
                    rows,
                    d_model,
                    &mut d_h,
                );

                // Backward with activation checkpointing recomputation per layer
                for l in (0..num_layers).rev() {
                    let layer = view.layer(l);
                    let hl = &hbm_layers[l];
                    let ll = &lora.layers[l];
                    let slots = grad_map.layers[l];

                    // Recompute block activations for layer l
                    rmsnorm_fwd_with_rstd_into_cpu(
                        &layer_x_in[l],
                        layer.attn_norm(),
                        rows,
                        d_model,
                        config.norm_eps,
                        &mut xn1,
                        &mut rstd1,
                    );
                    tpu_linear_nt(sess, &xn1, rows, q_dim, d_model, &hl.wq, &mut q_bshd)?;
                    apply_lora_fwd_cpu(ll.q_proj.as_ref(), &xn1, rows, &mut q_bshd)?;
                    add_bias_rows(&mut q_bshd, layer.q_bias(), rows, q_dim);

                    tpu_linear_nt(sess, &xn1, rows, kv_dim, d_model, &hl.wk, &mut k_bshd)?;
                    apply_lora_fwd_cpu(ll.k_proj.as_ref(), &xn1, rows, &mut k_bshd)?;
                    add_bias_rows(&mut k_bshd, layer.k_bias(), rows, kv_dim);

                    tpu_linear_nt(sess, &xn1, rows, kv_dim, d_model, &hl.wv, &mut v_bshd)?;
                    apply_lora_fwd_cpu(ll.v_proj.as_ref(), &xn1, rows, &mut v_bshd)?;
                    add_bias_rows(&mut v_bshd, layer.v_bias(), rows, kv_dim);

                    if let Some(qg) = layer.q_norm() {
                        q_pre.copy_from_slice(&q_bshd);
                        rmsnorm_fwd_with_rstd_into_cpu(
                            &q_pre,
                            qg,
                            rows * num_heads,
                            head_dim,
                            config.norm_eps,
                            &mut q_bshd,
                            &mut q_rstd,
                        );
                    }
                    if let Some(kg) = layer.k_norm() {
                        k_pre.copy_from_slice(&k_bshd);
                        rmsnorm_fwd_with_rstd_into_cpu(
                            &k_pre,
                            kg,
                            rows * num_kv_heads,
                            head_dim,
                            config.norm_eps,
                            &mut k_bshd,
                            &mut k_rstd,
                        );
                    }
                    transpose_bshd_to_bhsd_into(
                        &q_bshd,
                        &mut q_bhsd,
                        micro_batch,
                        seq_len,
                        num_heads,
                        head_dim,
                    );
                    transpose_bshd_to_bhsd_into(
                        &k_bshd,
                        &mut k_bhsd,
                        micro_batch,
                        seq_len,
                        num_kv_heads,
                        head_dim,
                    );
                    transpose_bshd_to_bhsd_into(
                        &v_bshd,
                        &mut v_bhsd,
                        micro_batch,
                        seq_len,
                        num_kv_heads,
                        head_dim,
                    );
                    if let Some(rope) = view.layer_rope(l) {
                        rope.apply_inplace(&mut q_bhsd, micro_batch, num_heads, seq_len, 0)?;
                        rope.apply_inplace(&mut k_bhsd, micro_batch, num_kv_heads, seq_len, 0)?;
                    }
                    flash_attention_forward_strided_into(
                        &q_bhsd,
                        &k_bhsd,
                        &v_bhsd,
                        micro_batch,
                        num_heads,
                        num_kv_heads,
                        seq_len,
                        seq_len,
                        seq_len,
                        head_dim,
                        true,
                        0,
                        &mut attn_bhsd,
                        Some(&mut lse),
                    )?;
                    transpose_bhsd_to_bshd_into(
                        &attn_bhsd,
                        &mut attn_bshd,
                        micro_batch,
                        num_heads,
                        seq_len,
                        head_dim,
                    );
                    tpu_linear_nt(sess, &attn_bshd, rows, d_model, q_dim, &hl.wo, &mut h_mid)?;
                    apply_lora_fwd_cpu(ll.o_proj.as_ref(), &attn_bshd, rows, &mut h_mid)?;
                    add_bias_rows(&mut h_mid, layer.o_bias(), rows, d_model);
                    for (dst, &r) in h_mid.iter_mut().zip(layer_x_in[l].iter()) {
                        *dst += r;
                    }
                    rmsnorm_fwd_with_rstd_into_cpu(
                        &h_mid,
                        layer.ffn_norm(),
                        rows,
                        d_model,
                        config.norm_eps,
                        &mut xn2,
                        &mut rstd2,
                    );
                    tpu_linear_nt(sess, &xn2, rows, ffn_dim, d_model, &hl.wg, &mut gate)?;
                    apply_lora_fwd_cpu(ll.gate_proj.as_ref(), &xn2, rows, &mut gate)?;
                    tpu_linear_nt(sess, &xn2, rows, ffn_dim, d_model, &hl.wu, &mut up)?;
                    apply_lora_fwd_cpu(ll.up_proj.as_ref(), &xn2, rows, &mut up)?;
                    simd_silu_fwd_into(&gate, &mut silu);
                    for ((sw, &si), &uv) in swiglu_out.iter_mut().zip(silu.iter()).zip(up.iter()) {
                        *sw = si * uv;
                    }

                    // FFN backward
                    tpu_linear_nn_add(
                        sess,
                        &d_h,
                        rows,
                        d_model,
                        ffn_dim,
                        &hl.wd,
                        &mut d_swiglu,
                        0.0,
                        &mut dx_tmp[..rows * ffn_dim],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.down_proj.as_ref(),
                        slots.down,
                        &d_h,
                        &swiglu_out,
                        rows,
                        &mut d_swiglu,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    for ((du, &ds), &si) in d_up.iter_mut().zip(d_swiglu.iter()).zip(silu.iter()) {
                        *du = ds * si;
                    }
                    for (ds, &uv) in d_swiglu.iter_mut().zip(up.iter()) {
                        *ds *= uv;
                    }
                    simd_silu_bwd_into(&d_swiglu, &gate, &mut d_gate);
                    tpu_linear_nn_add(
                        sess,
                        &d_gate,
                        rows,
                        ffn_dim,
                        d_model,
                        &hl.wg,
                        &mut d_norm,
                        0.0,
                        &mut dx_tmp[..rows * d_model],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.gate_proj.as_ref(),
                        slots.gate,
                        &d_gate,
                        &xn2,
                        rows,
                        &mut d_norm,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    tpu_linear_nn_add(
                        sess,
                        &d_up,
                        rows,
                        ffn_dim,
                        d_model,
                        &hl.wu,
                        &mut d_norm,
                        1.0,
                        &mut dx_tmp[..rows * d_model],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.up_proj.as_ref(),
                        slots.up,
                        &d_up,
                        &xn2,
                        rows,
                        &mut d_norm,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    rmsnorm_bwd_dx_only_cpu(
                        &d_norm,
                        &h_mid,
                        layer.ffn_norm(),
                        &rstd2,
                        rows,
                        d_model,
                        &mut d_h_next,
                    );
                    for (dh, &dn) in d_h.iter_mut().zip(d_h_next.iter()) {
                        *dh += dn;
                    }

                    // Attention backward
                    tpu_linear_nn_add(
                        sess,
                        &d_h,
                        rows,
                        d_model,
                        q_dim,
                        &hl.wo,
                        &mut d_attn_bshd,
                        0.0,
                        &mut dx_tmp[..rows * q_dim],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.o_proj.as_ref(),
                        slots.o,
                        &d_h,
                        &attn_bshd,
                        rows,
                        &mut d_attn_bshd,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    transpose_bshd_to_bhsd_into(
                        &d_attn_bshd,
                        &mut d_attn_bhsd,
                        micro_batch,
                        seq_len,
                        num_heads,
                        head_dim,
                    );
                    flash_attention_backward_into(
                        &d_attn_bhsd,
                        &q_bhsd,
                        &k_bhsd,
                        &v_bhsd,
                        &attn_bhsd,
                        &lse,
                        micro_batch,
                        num_heads,
                        num_kv_heads,
                        seq_len,
                        seq_len,
                        head_dim,
                        true,
                        0,
                        &mut dq_bhsd,
                        &mut dk_bhsd,
                        &mut dv_bhsd,
                    )?;
                    if let Some(rope) = view.layer_rope(l) {
                        rope.apply_backward_inplace(
                            &mut dq_bhsd,
                            micro_batch,
                            num_heads,
                            seq_len,
                            0,
                        )?;
                        rope.apply_backward_inplace(
                            &mut dk_bhsd,
                            micro_batch,
                            num_kv_heads,
                            seq_len,
                            0,
                        )?;
                    }
                    transpose_bhsd_to_bshd_into(
                        &dq_bhsd,
                        &mut dq_bshd,
                        micro_batch,
                        num_heads,
                        seq_len,
                        head_dim,
                    );
                    transpose_bhsd_to_bshd_into(
                        &dk_bhsd,
                        &mut dk_bshd,
                        micro_batch,
                        num_kv_heads,
                        seq_len,
                        head_dim,
                    );
                    transpose_bhsd_to_bshd_into(
                        &dv_bhsd,
                        &mut dv_bshd,
                        micro_batch,
                        num_kv_heads,
                        seq_len,
                        head_dim,
                    );
                    if let Some(qg) = layer.q_norm() {
                        rmsnorm_bwd_dx_only_cpu(
                            &dq_bshd,
                            &q_pre,
                            qg,
                            &q_rstd,
                            rows * num_heads,
                            head_dim,
                            &mut q_bshd,
                        );
                        dq_bshd.copy_from_slice(&q_bshd);
                    }
                    if let Some(kg) = layer.k_norm() {
                        rmsnorm_bwd_dx_only_cpu(
                            &dk_bshd,
                            &k_pre,
                            kg,
                            &k_rstd,
                            rows * num_kv_heads,
                            head_dim,
                            &mut k_bshd,
                        );
                        dk_bshd.copy_from_slice(&k_bshd);
                    }

                    tpu_linear_nn_add(
                        sess,
                        &dq_bshd,
                        rows,
                        q_dim,
                        d_model,
                        &hl.wq,
                        &mut d_norm,
                        0.0,
                        &mut dx_tmp[..rows * d_model],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.q_proj.as_ref(),
                        slots.q,
                        &dq_bshd,
                        &xn1,
                        rows,
                        &mut d_norm,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    tpu_linear_nn_add(
                        sess,
                        &dk_bshd,
                        rows,
                        kv_dim,
                        d_model,
                        &hl.wk,
                        &mut d_norm,
                        1.0,
                        &mut dx_tmp[..rows * d_model],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.k_proj.as_ref(),
                        slots.k,
                        &dk_bshd,
                        &xn1,
                        rows,
                        &mut d_norm,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    tpu_linear_nn_add(
                        sess,
                        &dv_bshd,
                        rows,
                        kv_dim,
                        d_model,
                        &hl.wv,
                        &mut d_norm,
                        1.0,
                        &mut dx_tmp[..rows * d_model],
                    )?;
                    apply_lora_bwd_cpu(
                        ll.v_proj.as_ref(),
                        slots.v,
                        &dv_bshd,
                        &xn1,
                        rows,
                        &mut d_norm,
                        &mut grads,
                        &mut lora_tmp,
                        &mut lora_grad,
                    )?;
                    rmsnorm_bwd_dx_only_cpu(
                        &d_norm,
                        &layer_x_in[l],
                        layer.attn_norm(),
                        &rstd1,
                        rows,
                        d_model,
                        &mut d_h_next,
                    );
                    for (dh, &dn) in d_h.iter_mut().zip(d_h_next.iter()) {
                        *dh += dn;
                    }
                }
            }

            let step_loss = (step_loss_acc / ((rows * opts.grad_accum_steps) as f64)) as f32;
            loss_history.push(step_loss);
            let all_finite = loss_scaler.unscale_and_check_vecs(&mut grads);
            loss_scaler.update(!all_finite);
            if !all_finite {
                continue;
            }
            if let Some(max_norm) = opts.grad_clip {
                clip_grad_vecs_inplace(&mut grads, max_norm);
            }
            optimizer.step_lora(lora, &grads)?;
        }

        Ok(loss_history)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_tpu_decode_block_mlir_syntax_and_variants() {
        let spec = TpuDecodeBlockSpec {
            d_model: 576,
            num_heads: 9,
            num_kv_heads: 3,
            head_dim: 64,
            ffn_dim: 1536,
            max_kv_len: 256,
            norm_eps_bits: 1e-5f32.to_bits(),
            has_q_bias: true,
            has_k_bias: true,
            has_v_bias: true,
            has_o_bias: false,
            has_q_norm: true,
            has_k_norm: true,
        };
        let mlir = emit_tpu_decode_block_mlir(&spec);
        assert!(mlir.contains("module @ochreml_tpu_decode_block"));
        assert!(mlir.contains("stablehlo.dynamic_update_slice"));
        assert!(mlir.contains("stablehlo.dot_general"));
        assert!(mlir.contains("stablehlo.logistic"));
        assert!(mlir.contains("stablehlo.rsqrt"));
        assert!(mlir.contains("%qb: tensor<576xf32>"));
        assert!(mlir.contains("%qn: tensor<64xf32>"));
        assert!(mlir.contains("tensor<3x3x256x64xbf16>"));
        assert!(!mlir.contains(';'));
        assert_eq!(mlir.matches('{').count(), mlir.matches('}').count());
    }

    #[test]
    fn test_emit_tpu_lm_head_and_chunked_ce_mlir_syntax() {
        let head_mlir = emit_tpu_lm_head_mlir(2048, 49152, 1e-5);
        assert!(head_mlir.contains("module @ochreml_tpu_lm_head"));
        assert!(head_mlir.contains("tensor<49152x2048xbf16>"));
        assert_eq!(
            head_mlir.matches('{').count(),
            head_mlir.matches('}').count()
        );

        let ce_mlir = emit_tpu_lm_head_ce_mlir(64, 2048, 49152);
        assert!(ce_mlir.contains("module @ochreml_tpu_chunked_ce"));
        assert!(ce_mlir.contains("stablehlo.compare EQ"));
        assert!(ce_mlir.contains("-> (tensor<f32>, tensor<64x2048xf32>)"));
        assert_eq!(ce_mlir.matches('{').count(), ce_mlir.matches('}').count());

        let nt_mlir = emit_tpu_linear_nt_mlir(128, 2048, 576);
        assert!(nt_mlir.contains("contracting_dims = [1] x [1]"));
        let nn_mlir = emit_tpu_linear_nn_mlir(128, 2048, 576);
        assert!(nn_mlir.contains("contracting_dims = [1] x [0]"));
    }
}
