// OchreML Transformer, SwiGLU, FeedForward & CausalLM Module (*≧ω≦*)
// Implements SwiGLU, GELU FeedForward, TransformerEncoder/Decoder, and LLaMA-style CausalLM
// with GQA, RoPE, KVCache generation, and DIT\x01 tag 101 serialization.

use crate::backend::get_backend;
#[cfg(feature = "cuda-dynamic")]
use crate::backends::cuda_nn::{self, CudaDeviceBuf};
#[cfg(feature = "cuda-dynamic")]
use crate::backends::nccl;
use crate::device::DeviceType;
use crate::dit_io::{StreamReader, StreamWriter};
use crate::error::{OchreError, OchreResult};
use crate::nn::attention::{
    KVCache, KVCacheDType, MultiHeadAttention, RoPE, RopeScaling, flash_attention_backward_into,
    flash_attention_forward_strided_into, flash_attention_with_kv_cache,
    transpose_bhsd_to_bshd_into, transpose_bshd_to_bhsd_into,
};
use crate::nn::dtype::{DType, TensorStorage};
use crate::nn::gemm_f32::sgemm;
use crate::nn::layers::{Embedding, Linear};
use crate::nn::lora::{CausalLMLoRA, LayerLoRAAdapters, LoRAAdapterState};
use crate::nn::losses::ChunkedLinearCrossEntropy;
use crate::nn::norm::{LayerNorm, RMSNorm};
use crate::nn::optim::{DynamicLossScaler, WarmupCosineLR};
use crate::nn::qlora_train::{LoRATrainOptions, train_lora_steps};
use crate::nn::quant::{QuantType, QuantizedMatrix};
use crate::nn::safetensors::{SafeTensorDType, SafeTensorWriteSpec, write_safetensors_streaming};
use crate::nn::simd_math::{simd_adamw_step_f32, simd_silu_bwd_into, simd_silu_fwd_into};
use crate::nn::tensor::{FastRng, Tensor};
use crate::nn::tokenizer::BpeTokenizer;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

#[derive(Default)]
struct SwiGluScratch {
    gate: Vec<f32>,
    up: Vec<f32>,
}

#[derive(Default)]
struct FfnScratch {
    hidden: Vec<f32>,
}

thread_local! {
    static SWIGLU_SCRATCH: RefCell<SwiGluScratch> = RefCell::new(SwiGluScratch::default());
    static FFN_SCRATCH: RefCell<FfnScratch> = RefCell::new(FfnScratch::default());
}

#[inline]
fn ensure_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
}

#[inline]
pub(crate) fn rmsnorm_into_cpu(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
    out: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    for r in 0..rows {
        let x_row = &x[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        let chunks = cols / 4;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..chunks {
            let off = i * 4;
            let a = x_row[off];
            let b = x_row[off + 1];
            let c = x_row[off + 2];
            let d = x_row[off + 3];
            s0 += a * a;
            s1 += b * b;
            s2 += c * c;
            s3 += d * d;
        }
        let mut sum_sq = (s0 + s1) + (s2 + s3);
        for &v in &x_row[chunks * 4..] {
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq * inv_cols + eps).sqrt();
        for ((dst, &xv), &gv) in o_row.iter_mut().zip(x_row.iter()).zip(gamma.iter()) {
            *dst = xv * inv_rms * gv;
        }
    }
}

#[inline]
pub(crate) fn rmsnorm_fwd_with_rstd_into_cpu(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
    out: &mut [f32],
    rstd: &mut [f32],
) {
    let inv_cols = 1.0f32 / (cols as f32);
    for r in 0..rows {
        let x_row = &x[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        let chunks = cols / 4;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..chunks {
            let off = i * 4;
            let a = x_row[off];
            let b = x_row[off + 1];
            let c = x_row[off + 2];
            let d = x_row[off + 3];
            s0 += a * a;
            s1 += b * b;
            s2 += c * c;
            s3 += d * d;
        }
        let mut sum_sq = (s0 + s1) + (s2 + s3);
        for &v in &x_row[chunks * 4..] {
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq * inv_cols + eps).sqrt();
        rstd[r] = inv_rms;
        for ((dst, &xv), &gv) in o_row.iter_mut().zip(x_row.iter()).zip(gamma.iter()) {
            *dst = xv * inv_rms * gv;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rmsnorm_bwd_into_cpu(
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    rstd: &[f32],
    rows: usize,
    cols: usize,
    dx: &mut [f32],
    dgamma: &mut [f32],
    dgamma_accum: &mut [f64],
    accum_dgamma: bool,
) {
    let inv_cols = 1.0f64 / (cols as f64);
    dgamma_accum.fill(0.0);
    for r in 0..rows {
        let dy_row = &dy[r * cols..(r + 1) * cols];
        let x_row = &x[r * cols..(r + 1) * cols];
        let dx_row = &mut dx[r * cols..(r + 1) * cols];
        let rs = rstd[r] as f64;
        let mut dot = 0.0f64;
        for j in 0..cols {
            let dyv = dy_row[j] as f64;
            let g = gamma[j] as f64;
            let x_hat = (x_row[j] as f64) * rs;
            dot += (dyv * g) * x_hat;
            dgamma_accum[j] += dyv * x_hat;
        }
        for j in 0..cols {
            let g = gamma[j] as f64;
            let dy_g = (dy_row[j] as f64) * g;
            let x_hat = (x_row[j] as f64) * rs;
            dx_row[j] = (rs * (dy_g - x_hat * dot * inv_cols)) as f32;
        }
    }
    if accum_dgamma {
        for (dst, &acc) in dgamma.iter_mut().zip(dgamma_accum.iter()) {
            *dst += acc as f32;
        }
    } else {
        for (dst, &acc) in dgamma.iter_mut().zip(dgamma_accum.iter()) {
            *dst = acc as f32;
        }
    }
}

pub(crate) fn rmsnorm_bwd_dx_only_cpu(
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    rstd: &[f32],
    rows: usize,
    cols: usize,
    dx: &mut [f32],
) {
    let inv_cols = 1.0f64 / (cols as f64);
    for r in 0..rows {
        let dy_row = &dy[r * cols..(r + 1) * cols];
        let x_row = &x[r * cols..(r + 1) * cols];
        let dx_row = &mut dx[r * cols..(r + 1) * cols];
        let rs = rstd[r] as f64;
        let mut dot = 0.0f64;
        for j in 0..cols {
            let dyv = dy_row[j] as f64;
            let g = gamma[j] as f64;
            let x_hat = (x_row[j] as f64) * rs;
            dot += (dyv * g) * x_hat;
        }
        for j in 0..cols {
            let g = gamma[j] as f64;
            let dy_g = (dy_row[j] as f64) * g;
            let x_hat = (x_row[j] as f64) * rs;
            dx_row[j] = (rs * (dy_g - x_hat * dot * inv_cols)) as f32;
        }
    }
}

pub(crate) fn clip_grad_vecs_inplace(grads: &mut [Vec<f32>], max_norm: f32) {
    let mut sum_sq = 0.0f64;
    for g in grads.iter() {
        for &v in g.iter() {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
    }
    let total_norm = sum_sq.sqrt() as f32;
    if max_norm > 0.0 && total_norm > max_norm {
        let scale = max_norm / (total_norm + 1e-6);
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= scale;
            }
        }
    }
}

pub(crate) fn compute_step_lr(
    base_lr: f32,
    min_lr: Option<f32>,
    warmup_steps: usize,
    total_steps: usize,
    step: usize,
) -> OchreResult<f32> {
    if warmup_steps == 0 && min_lr.is_none() {
        return Ok(base_lr);
    }
    let mut sched = WarmupCosineLR::new(base_lr, warmup_steps, total_steps, min_lr.unwrap_or(0.0))?;
    sched.current_step = step;
    Ok(sched.get_lr())
}

pub(crate) fn select_micro_batch<'a>(
    input_ids: &'a [usize],
    targets: &'a [usize],
    batch: usize,
    seq_len: usize,
    num_splits: usize,
    step: usize,
    split_idx: usize,
) -> (&'a [usize], &'a [usize], usize) {
    if num_splits <= 1 {
        return (input_ids, targets, batch);
    }
    if batch.is_multiple_of(num_splits) {
        let mb = batch / num_splits;
        let start = split_idx * mb * seq_len;
        let end = (split_idx + 1) * mb * seq_len;
        return (&input_ids[start..end], &targets[start..end], mb);
    }
    let seq_idx = (step * num_splits + split_idx) % batch;
    let start = seq_idx * seq_len;
    (
        &input_ids[start..start + seq_len],
        &targets[start..start + seq_len],
        1,
    )
}

pub(crate) fn validate_lm_training_inputs(
    config: &CausalLMConfig,
    input_ids: &[usize],
    targets: &[usize],
    batch: usize,
    seq_len: usize,
) -> OchreResult<()> {
    if batch == 0 || seq_len == 0 {
        return Err(OchreError::EmptyData);
    }
    if seq_len > config.max_seq_len {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM training seq_len={seq_len} exceeds max_seq_len={} ( >_< )",
            config.max_seq_len
        )));
    }
    let n_tokens = batch.checked_mul(seq_len).ok_or_else(|| {
        OchreError::InvalidParameter("CausalLM training token count overflow ( >_< )".to_string())
    })?;
    if input_ids.len() != n_tokens || targets.len() != n_tokens {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM training expected {n_tokens} tokens ({batch}x{seq_len}), got inputs={} targets={} ( >_< )",
            input_ids.len(),
            targets.len()
        )));
    }
    for &id in input_ids {
        if id >= config.vocab_size {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLM training input token ID {id} >= vocab_size {} ( >_< )",
                config.vocab_size
            )));
        }
    }
    for &id in targets {
        if id >= config.vocab_size {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLM training target token ID {id} >= vocab_size {} ( >_< )",
                config.vocab_size
            )));
        }
    }
    Ok(())
}

/// Binary serialization tag for trainable `CausalLM` in `.dit` files.
pub const TAG_NN_TRANSFORMER_LM: u8 = 101;
/// Binary serialization tag for compact quantized `CausalLM` (with optional embedded tokenizer) in `.dit` files.
pub const TAG_NN_CAUSAL_LM_COMPACT: u8 = 103;

#[inline]
fn rmsnorm_inplace_cpu(x: &mut [f32], gamma: &[f32], rows: usize, cols: usize, eps: f32) {
    let inv_cols = 1.0f32 / (cols as f32);
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        let mut sum_sq = 0.0f32;
        for &v in row.iter() {
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq * inv_cols + eps).sqrt();
        for (dst, &gv) in row.iter_mut().zip(gamma.iter()) {
            *dst *= inv_rms * gv;
        }
    }
}

/// SwiGLU feed-forward block: `down(silu(gate(x)) * up(x))`.
#[derive(Clone, Debug)]
pub struct SwiGLU {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
    pub d_model: usize,
    pub hidden_dim: usize,
}

impl SwiGLU {
    /// Creates a `SwiGLU` block with projections `[d_model -> hidden_dim -> d_model]`.
    pub fn new(
        d_model: usize,
        hidden_dim: usize,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if d_model == 0 || hidden_dim == 0 {
            return Err(OchreError::InvalidParameter(
                "SwiGLU d_model and hidden_dim must be > 0 ( >_< )".to_string(),
            ));
        }
        let w_gate = Linear::new(d_model, hidden_dim, use_bias, dtype, device.clone(), seed)?;
        let w_up = Linear::new(
            d_model,
            hidden_dim,
            use_bias,
            dtype,
            device.clone(),
            seed.wrapping_add(13),
        )?;
        let w_down = Linear::new(
            hidden_dim,
            d_model,
            use_bias,
            dtype,
            device,
            seed.wrapping_add(29),
        )?;
        Ok(Self {
            w_gate,
            w_up,
            w_down,
            d_model,
            hidden_dim,
        })
    }

    /// Autograd-tracked forward pass using N8 `SiLU` (`silu_f32` / `silu_bwd_f32`).
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        let gate = self.w_gate.forward(x)?.silu()?;
        let up = self.w_up.forward(x)?;
        let fused = gate.mul(&up)?;
        self.w_down.forward(&fused)
    }

    /// Raw forward pass over `[rows, d_model]` without autograd tape recording.
    pub fn forward_raw(&self, x: &[f32], rows: usize, out: &mut [f32]) -> OchreResult<()> {
        if x.len() != rows * self.d_model || out.len() != rows * self.d_model {
            return Err(OchreError::DimensionMismatch {
                expected_rows: rows,
                expected_cols: self.d_model,
                actual_rows: x.len(),
                actual_cols: out.len(),
            });
        }
        let hidden_len = rows * self.hidden_dim;
        SWIGLU_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            ensure_len(&mut scratch.gate, hidden_len);
            ensure_len(&mut scratch.up, hidden_len);
            let SwiGluScratch { gate, up } = &mut *scratch;
            let gate_slice = &mut gate[..hidden_len];
            let up_slice = &mut up[..hidden_len];

            self.w_gate.forward_raw(x, rows, gate_slice)?;
            self.w_up.forward_raw(x, rows, up_slice)?;
            if self.w_gate.device == DeviceType::Cpu {
                for (g, &u) in gate_slice.iter_mut().zip(up_slice.iter()) {
                    let gv = *g;
                    *g = (gv / (1.0 + (-gv).exp())) * u;
                }
            } else {
                let silu_gate = get_backend(&self.w_gate.device).silu_f32(gate_slice);
                for ((dst, &s), &u) in gate_slice
                    .iter_mut()
                    .zip(silu_gate.iter())
                    .zip(up_slice.iter())
                {
                    *dst = s * u;
                }
            }
            self.w_down.forward_raw(gate_slice, rows, out)
        })
    }

    /// Returns references to all parameters in `w_gate`, `w_up`, `w_down`.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::with_capacity(6);
        for lin in [&self.w_gate, &self.w_up, &self.w_down] {
            params.push(&lin.weight);
            if let Some(ref b) = lin.bias {
                params.push(b);
            }
        }
        params
    }

    /// Returns mutable references to all parameters in `w_gate`, `w_up`, `w_down`.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::with_capacity(6);
        for lin in [&mut self.w_gate, &mut self.w_up, &mut self.w_down] {
            params.push(&mut lin.weight);
            if let Some(ref mut b) = lin.bias {
                params.push(b);
            }
        }
        params
    }
}

/// Standard Transformer FeedForward network: `fc1 -> GELU -> fc2`.
#[derive(Clone, Debug)]
pub struct FeedForward {
    pub fc1: Linear,
    pub fc2: Linear,
    pub d_model: usize,
    pub d_ff: usize,
}

impl FeedForward {
    /// Creates a `FeedForward` block `[d_model -> d_ff -> d_model]`.
    pub fn new(
        d_model: usize,
        d_ff: usize,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if d_model == 0 || d_ff == 0 {
            return Err(OchreError::InvalidParameter(
                "FeedForward d_model and d_ff must be > 0 ( >_< )".to_string(),
            ));
        }
        let fc1 = Linear::new(d_model, d_ff, use_bias, dtype, device.clone(), seed)?;
        let fc2 = Linear::new(
            d_ff,
            d_model,
            use_bias,
            dtype,
            device,
            seed.wrapping_add(19),
        )?;
        Ok(Self {
            fc1,
            fc2,
            d_model,
            d_ff,
        })
    }

    /// Autograd-tracked forward pass using N8 `GELU` (`gelu_f32` / `gelu_bwd_f32`).
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        let h = self.fc1.forward(x)?.gelu()?;
        self.fc2.forward(&h)
    }

    /// Raw forward pass over `[rows, d_model]` without autograd tape recording.
    pub fn forward_raw(&self, x: &[f32], rows: usize, out: &mut [f32]) -> OchreResult<()> {
        if x.len() != rows * self.d_model || out.len() != rows * self.d_model {
            return Err(OchreError::DimensionMismatch {
                expected_rows: rows,
                expected_cols: self.d_model,
                actual_rows: x.len(),
                actual_cols: out.len(),
            });
        }
        let hidden_len = rows * self.d_ff;
        FFN_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            ensure_len(&mut scratch.hidden, hidden_len);
            let h = &mut scratch.hidden[..hidden_len];
            self.fc1.forward_raw(x, rows, h)?;
            let act = get_backend(&self.fc1.device).gelu_f32(h);
            self.fc2.forward_raw(&act, rows, out)
        })
    }

    /// Returns references to all parameters in `fc1` and `fc2`.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::with_capacity(4);
        for lin in [&self.fc1, &self.fc2] {
            params.push(&lin.weight);
            if let Some(ref b) = lin.bias {
                params.push(b);
            }
        }
        params
    }

    /// Returns mutable references to all parameters in `fc1` and `fc2`.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::with_capacity(4);
        for lin in [&mut self.fc1, &mut self.fc2] {
            params.push(&mut lin.weight);
            if let Some(ref mut b) = lin.bias {
                params.push(b);
            }
        }
        params
    }
}

/// Transformer Encoder Layer supporting pre-norm and post-norm configurations.
#[derive(Clone, Debug)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiHeadAttention,
    pub ffn: FeedForward,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub pre_norm: bool,
}

impl TransformerEncoderLayer {
    /// Creates a `TransformerEncoderLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        pre_norm: bool,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        let self_attn = MultiHeadAttention::new(
            d_model,
            num_heads,
            num_heads,
            use_bias,
            false,
            None,
            dtype,
            device.clone(),
            seed,
        )?;
        let ffn = FeedForward::new(
            d_model,
            d_ff,
            use_bias,
            dtype,
            device.clone(),
            seed.wrapping_add(101),
        )?;
        let norm1 = LayerNorm::new(d_model, eps, true, dtype, device.clone())?;
        let norm2 = LayerNorm::new(d_model, eps, true, dtype, device)?;
        Ok(Self {
            self_attn,
            ffn,
            norm1,
            norm2,
            pre_norm,
        })
    }

    /// Autograd-tracked encoder layer forward pass.
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        if self.pre_norm {
            let n1 = self.norm1.forward(x)?;
            let attn = self.self_attn.forward(&n1, &n1, &n1, None)?;
            let h = x.add(&attn)?;
            let n2 = self.norm2.forward(&h)?;
            let ff = self.ffn.forward(&n2)?;
            h.add(&ff)
        } else {
            let attn = self.self_attn.forward(x, x, x, None)?;
            let h = self.norm1.forward(&x.add(&attn)?)?;
            let ff = self.ffn.forward(&h)?;
            self.norm2.forward(&h.add(&ff)?)
        }
    }

    /// Returns references to all trainable parameters.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.self_attn.parameters();
        params.extend(self.ffn.parameters());
        params.extend(self.norm1.parameters());
        params.extend(self.norm2.parameters());
        params
    }

    /// Returns mutable references to all trainable parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.self_attn.parameters_mut();
        params.extend(self.ffn.parameters_mut());
        params.extend(self.norm1.parameters_mut());
        params.extend(self.norm2.parameters_mut());
        params
    }
}

/// Stack of `TransformerEncoderLayer` blocks with optional final `LayerNorm`.
#[derive(Clone, Debug)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    pub final_norm: Option<LayerNorm>,
}

impl TransformerEncoder {
    /// Creates a `TransformerEncoder` of `num_layers` encoder layers.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        pre_norm: bool,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if num_layers == 0 {
            return Err(OchreError::InvalidParameter(
                "TransformerEncoder num_layers must be > 0 ( >_< )".to_string(),
            ));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(TransformerEncoderLayer::new(
                d_model,
                num_heads,
                d_ff,
                eps,
                pre_norm,
                use_bias,
                dtype,
                device.clone(),
                seed.wrapping_add((i as u64) * 997),
            )?);
        }
        let final_norm = if pre_norm {
            Some(LayerNorm::new(d_model, eps, true, dtype, device)?)
        } else {
            None
        };
        Ok(Self { layers, final_norm })
    }

    /// Autograd-tracked forward pass across all encoder layers.
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        let mut h = self.layers[0].forward(x)?;
        for layer in &self.layers[1..] {
            h = layer.forward(&h)?;
        }
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h)?;
        }
        Ok(h)
    }

    /// Returns references to all trainable parameters.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        if let Some(ref norm) = self.final_norm {
            params.extend(norm.parameters());
        }
        params
    }

    /// Returns mutable references to all trainable parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        if let Some(ref mut norm) = self.final_norm {
            params.extend(norm.parameters_mut());
        }
        params
    }
}

/// FFN variant inside `TransformerDecoderLayer`.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum DecoderFfn {
    FeedForward(FeedForward),
    SwiGLU(SwiGLU),
}

impl DecoderFfn {
    fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        match self {
            DecoderFfn::FeedForward(ff) => ff.forward(x),
            DecoderFfn::SwiGLU(sg) => sg.forward(x),
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        match self {
            DecoderFfn::FeedForward(ff) => ff.parameters(),
            DecoderFfn::SwiGLU(sg) => sg.parameters(),
        }
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        match self {
            DecoderFfn::FeedForward(ff) => ff.parameters_mut(),
            DecoderFfn::SwiGLU(sg) => sg.parameters_mut(),
        }
    }
}

/// Transformer Decoder Layer with causal self-attention, optional cross-attention, and FFN/SwiGLU.
#[derive(Clone, Debug)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiHeadAttention,
    pub cross_attn: Option<MultiHeadAttention>,
    pub ffn: DecoderFfn,
    pub norm1: LayerNorm,
    pub norm_cross: Option<LayerNorm>,
    pub norm2: LayerNorm,
    pub pre_norm: bool,
}

impl TransformerDecoderLayer {
    /// Creates a `TransformerDecoderLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        with_cross_attn: bool,
        use_swiglu: bool,
        pre_norm: bool,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        let self_attn = MultiHeadAttention::new(
            d_model,
            num_heads,
            num_heads,
            use_bias,
            true,
            None,
            dtype,
            device.clone(),
            seed,
        )?;
        let (cross_attn, norm_cross) = if with_cross_attn {
            (
                Some(MultiHeadAttention::new(
                    d_model,
                    num_heads,
                    num_heads,
                    use_bias,
                    false,
                    None,
                    dtype,
                    device.clone(),
                    seed.wrapping_add(53),
                )?),
                Some(LayerNorm::new(d_model, eps, true, dtype, device.clone())?),
            )
        } else {
            (None, None)
        };
        let ffn = if use_swiglu {
            DecoderFfn::SwiGLU(SwiGLU::new(
                d_model,
                d_ff,
                use_bias,
                dtype,
                device.clone(),
                seed.wrapping_add(107),
            )?)
        } else {
            DecoderFfn::FeedForward(FeedForward::new(
                d_model,
                d_ff,
                use_bias,
                dtype,
                device.clone(),
                seed.wrapping_add(107),
            )?)
        };
        let norm1 = LayerNorm::new(d_model, eps, true, dtype, device.clone())?;
        let norm2 = LayerNorm::new(d_model, eps, true, dtype, device)?;
        Ok(Self {
            self_attn,
            cross_attn,
            ffn,
            norm1,
            norm_cross,
            norm2,
            pre_norm,
        })
    }

    /// Autograd-tracked decoder layer forward pass with optional `memory` and `kv_cache`.
    pub fn forward(
        &self,
        x: &Tensor,
        memory: Option<&Tensor>,
        kv_cache: Option<&mut KVCache>,
    ) -> OchreResult<Tensor> {
        if self.cross_attn.is_some() && memory.is_none() {
            return Err(OchreError::InvalidParameter(
                "TransformerDecoderLayer has cross_attn enabled but memory is None ( >_< )"
                    .to_string(),
            ));
        }
        if self.pre_norm {
            let n1 = self.norm1.forward(x)?;
            let sa = self.self_attn.forward(&n1, &n1, &n1, kv_cache)?;
            let mut h = x.add(&sa)?;
            if let (Some(ca), Some(nc), Some(mem)) = (&self.cross_attn, &self.norm_cross, memory) {
                let n_ca = nc.forward(&h)?;
                let ca_out = ca.forward(&n_ca, mem, mem, None)?;
                h = h.add(&ca_out)?;
            }
            let n2 = self.norm2.forward(&h)?;
            let ff = self.ffn.forward(&n2)?;
            h.add(&ff)
        } else {
            let sa = self.self_attn.forward(x, x, x, kv_cache)?;
            let mut h = self.norm1.forward(&x.add(&sa)?)?;
            if let (Some(ca), Some(nc), Some(mem)) = (&self.cross_attn, &self.norm_cross, memory) {
                let ca_out = ca.forward(&h, mem, mem, None)?;
                h = nc.forward(&h.add(&ca_out)?)?;
            }
            let ff = self.ffn.forward(&h)?;
            self.norm2.forward(&h.add(&ff)?)
        }
    }

    /// Returns references to all trainable parameters.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.self_attn.parameters();
        if let Some(ref ca) = self.cross_attn {
            params.extend(ca.parameters());
        }
        params.extend(self.ffn.parameters());
        params.extend(self.norm1.parameters());
        if let Some(ref nc) = self.norm_cross {
            params.extend(nc.parameters());
        }
        params.extend(self.norm2.parameters());
        params
    }

    /// Returns mutable references to all trainable parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.self_attn.parameters_mut();
        if let Some(ref mut ca) = self.cross_attn {
            params.extend(ca.parameters_mut());
        }
        params.extend(self.ffn.parameters_mut());
        params.extend(self.norm1.parameters_mut());
        if let Some(ref mut nc) = self.norm_cross {
            params.extend(nc.parameters_mut());
        }
        params.extend(self.norm2.parameters_mut());
        params
    }
}

/// Stack of `TransformerDecoderLayer` blocks with optional final `LayerNorm`.
#[derive(Clone, Debug)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub final_norm: Option<LayerNorm>,
}

impl TransformerDecoder {
    /// Creates a `TransformerDecoder` of `num_layers` decoder layers.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        with_cross_attn: bool,
        use_swiglu: bool,
        pre_norm: bool,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if num_layers == 0 {
            return Err(OchreError::InvalidParameter(
                "TransformerDecoder num_layers must be > 0 ( >_< )".to_string(),
            ));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(TransformerDecoderLayer::new(
                d_model,
                num_heads,
                d_ff,
                eps,
                with_cross_attn,
                use_swiglu,
                pre_norm,
                use_bias,
                dtype,
                device.clone(),
                seed.wrapping_add((i as u64) * 997),
            )?);
        }
        let final_norm = if pre_norm {
            Some(LayerNorm::new(d_model, eps, true, dtype, device)?)
        } else {
            None
        };
        Ok(Self { layers, final_norm })
    }

    /// Autograd-tracked forward pass across all decoder layers.
    pub fn forward(
        &self,
        x: &Tensor,
        memory: Option<&Tensor>,
        mut kv_caches: Option<&mut [KVCache]>,
    ) -> OchreResult<Tensor> {
        if let Some(ref caches) = kv_caches
            && caches.len() != self.layers.len()
        {
            return Err(OchreError::InvalidParameter(format!(
                "TransformerDecoder kv_caches len {} != num_layers {} ( >_< )",
                caches.len(),
                self.layers.len()
            )));
        }
        let first_cache = kv_caches.as_deref_mut().map(|c| &mut c[0]);
        let mut h = self.layers[0].forward(x, memory, first_cache)?;
        for (i, layer) in self.layers.iter().enumerate().skip(1) {
            let cache_i = kv_caches.as_deref_mut().map(|c| &mut c[i]);
            h = layer.forward(&h, memory, cache_i)?;
        }
        if let Some(ref norm) = self.final_norm {
            h = norm.forward(&h)?;
        }
        Ok(h)
    }

    /// Returns references to all trainable parameters.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        if let Some(ref norm) = self.final_norm {
            params.extend(norm.parameters());
        }
        params
    }

    /// Returns mutable references to all trainable parameters.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        if let Some(ref mut norm) = self.final_norm {
            params.extend(norm.parameters_mut());
        }
        params
    }
}

/// Configuration for LLaMA/Qwen/Mistral-style `CausalLM` (＾ω＾).
#[derive(Clone, Debug, PartialEq)]
pub struct CausalLMConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    /// Explicit per-head attention dimension (`0` derives `d_model / num_heads`).
    pub head_dim: usize,
    pub ffn_hidden_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub dtype: DType,
    pub tie_word_embeddings: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub rope_scaling: RopeScaling,
    pub rope_interleaved: bool,
    pub kv_dtype: KVCacheDType,
}

impl Default for CausalLMConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32_000,
            d_model: 256,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            head_dim: 0,
            ffn_hidden_dim: 512,
            max_seq_len: 2048,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            dtype: DType::F32,
            tie_word_embeddings: false,
            qkv_bias: false,
            qk_norm: false,
            rope_scaling: RopeScaling::None,
            rope_interleaved: false,
            kv_dtype: KVCacheDType::F32,
        }
    }
}

impl CausalLMConfig {
    /// Returns the effective per-head dimension (`head_dim` if non-zero, else `d_model / num_heads`).
    #[inline]
    pub fn effective_head_dim(&self) -> usize {
        if self.head_dim > 0 {
            self.head_dim
        } else {
            self.d_model.checked_div(self.num_heads).unwrap_or(0)
        }
    }

    /// Validates architectural invariants for `CausalLMConfig`.
    pub fn validate(&self) -> OchreResult<()> {
        if self.vocab_size == 0
            || self.d_model == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.ffn_hidden_dim == 0
            || self.max_seq_len == 0
        {
            return Err(OchreError::InvalidParameter(
                "CausalLMConfig dimensions must all be > 0 ( >_< )".to_string(),
            ));
        }
        if self.head_dim == 0 && !self.d_model.is_multiple_of(self.num_heads) {
            return Err(OchreError::InvalidParameter(format!(
                "d_model ({}) must be divisible by num_heads ({}) when head_dim is 0 ( >_< )",
                self.d_model, self.num_heads
            )));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(OchreError::InvalidParameter(format!(
                "num_heads ({}) must be divisible by num_kv_heads ({}) ( >_< )",
                self.num_heads, self.num_kv_heads
            )));
        }
        let head_dim = self.effective_head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLM head_dim ({head_dim}) must be > 0 and even for RoPE ( >_< )"
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLMConfig rope_theta={} must be finite and > 0 ( >_< )",
                self.rope_theta
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLMConfig norm_eps={} must be finite and >= 0 ( >_< )",
                self.norm_eps
            )));
        }
        Ok(())
    }
}

/// Single decoder block inside `CausalLM`: `RMSNorm -> GQA+RoPE -> RMSNorm -> SwiGLU`.
#[derive(Clone, Debug)]
pub struct CausalLMBlock {
    pub attn_norm: RMSNorm,
    pub attn: MultiHeadAttention,
    pub ffn_norm: RMSNorm,
    pub ffn: SwiGLU,
}

impl CausalLMBlock {
    /// Creates a `CausalLMBlock` with shared `RoPE` tables.
    pub fn new(
        config: &CausalLMConfig,
        rope: RoPE,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        let attn_norm = RMSNorm::new(
            config.d_model,
            config.norm_eps,
            config.dtype,
            device.clone(),
        )?;
        let attn = MultiHeadAttention::new(
            config.d_model,
            config.num_heads,
            config.num_kv_heads,
            false,
            true,
            Some(rope),
            config.dtype,
            device.clone(),
            seed,
        )?;
        let ffn_norm = RMSNorm::new(
            config.d_model,
            config.norm_eps,
            config.dtype,
            device.clone(),
        )?;
        let ffn = SwiGLU::new(
            config.d_model,
            config.ffn_hidden_dim,
            false,
            config.dtype,
            device,
            seed.wrapping_add(211),
        )?;
        Ok(Self {
            attn_norm,
            attn,
            ffn_norm,
            ffn,
        })
    }

    /// Autograd-tracked block forward pass.
    pub fn forward(&self, x: &Tensor, kv_cache: Option<&mut KVCache>) -> OchreResult<Tensor> {
        let xn = self.attn_norm.forward(x)?;
        let attn_out = self.attn.forward(&xn, &xn, &xn, kv_cache)?;
        let h = x.add(&attn_out)?;
        let fn_in = self.ffn_norm.forward(&h)?;
        let ff_out = self.ffn.forward(&fn_in)?;
        h.add(&ff_out)
    }

    /// Fast raw forward pass over `[batch, seq_len, d_model]` without autograd tape recording.
    pub fn forward_raw(
        &self,
        h: &mut [f32],
        norm_buf: &mut [f32],
        sub_buf: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_cache: Option<&mut KVCache>,
    ) -> OchreResult<()> {
        let rows = batch * seq_len;
        let d_model = self.attn.d_model;
        if self.attn_norm.device == DeviceType::Cpu {
            rmsnorm_into_cpu(
                h,
                &self.attn_norm.gamma.data,
                rows,
                d_model,
                self.attn_norm.eps,
                norm_buf,
            );
            self.attn.forward_raw(
                norm_buf, norm_buf, norm_buf, batch, seq_len, seq_len, kv_cache, sub_buf,
            )?;
        } else {
            let (norm1, _) = self.attn_norm.forward_raw(h, rows)?;
            self.attn.forward_raw(
                &norm1, &norm1, &norm1, batch, seq_len, seq_len, kv_cache, sub_buf,
            )?;
        }
        for (hv, &av) in h.iter_mut().zip(sub_buf.iter()) {
            *hv += av;
        }
        if self.ffn_norm.device == DeviceType::Cpu {
            rmsnorm_into_cpu(
                h,
                &self.ffn_norm.gamma.data,
                rows,
                d_model,
                self.ffn_norm.eps,
                norm_buf,
            );
            self.ffn.forward_raw(norm_buf, rows, sub_buf)?;
        } else {
            let (norm2, _) = self.ffn_norm.forward_raw(h, rows)?;
            self.ffn.forward_raw(&norm2, rows, sub_buf)?;
        }
        for (hv, &fv) in h.iter_mut().zip(sub_buf.iter()) {
            *hv += fv;
        }
        Ok(())
    }

    /// Fast raw forward pass over `[batch, seq_len, d_model]` with optional LoRA adapters.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_raw_with_lora(
        &self,
        h: &mut [f32],
        norm_buf: &mut [f32],
        sub_buf: &mut [f32],
        batch: usize,
        seq_len: usize,
        kv_cache: Option<&mut KVCache>,
        lora: Option<&LayerLoRAAdapters>,
    ) -> OchreResult<()> {
        let Some(ll) = lora else {
            return self.forward_raw(h, norm_buf, sub_buf, batch, seq_len, kv_cache);
        };
        let rows = batch * seq_len;
        let d_model = self.attn.d_model;
        let num_heads = self.attn.num_heads;
        let num_kv_heads = self.attn.num_kv_heads;
        let head_dim = self.attn.head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let hidden_dim = self.ffn.hidden_dim;

        if self.attn_norm.device == DeviceType::Cpu {
            rmsnorm_into_cpu(
                h,
                &self.attn_norm.gamma.data,
                rows,
                d_model,
                self.attn_norm.eps,
                norm_buf,
            );
        } else {
            let (norm1, _) = self.attn_norm.forward_raw(h, rows)?;
            norm_buf.copy_from_slice(&norm1);
        }

        let mut q_bshd = vec![0.0f32; rows * d_model];
        let mut k_bshd = vec![0.0f32; rows * kv_dim];
        let mut v_bshd = vec![0.0f32; rows * kv_dim];
        self.attn.q_proj.forward_raw(norm_buf, rows, &mut q_bshd)?;
        self.attn.k_proj.forward_raw(norm_buf, rows, &mut k_bshd)?;
        self.attn.v_proj.forward_raw(norm_buf, rows, &mut v_bshd)?;
        if let Some(ref a) = ll.q_proj {
            a.forward_add(norm_buf, rows, &mut q_bshd)?;
        }
        if let Some(ref a) = ll.k_proj {
            a.forward_add(norm_buf, rows, &mut k_bshd)?;
        }
        if let Some(ref a) = ll.v_proj {
            a.forward_add(norm_buf, rows, &mut v_bshd)?;
        }

        let mut q_bhsd = vec![0.0f32; rows * d_model];
        let mut k_bhsd = vec![0.0f32; rows * kv_dim];
        let mut v_bhsd = vec![0.0f32; rows * kv_dim];
        transpose_bshd_to_bhsd_into(&q_bshd, &mut q_bhsd, batch, seq_len, num_heads, head_dim);
        transpose_bshd_to_bhsd_into(&k_bshd, &mut k_bhsd, batch, seq_len, num_kv_heads, head_dim);
        transpose_bshd_to_bhsd_into(&v_bshd, &mut v_bhsd, batch, seq_len, num_kv_heads, head_dim);

        let rope_offset = kv_cache.as_ref().map_or(0, |c| c.cur_len);
        if let Some(ref rope) = self.attn.rope {
            rope.apply_inplace(&mut q_bhsd, batch, num_heads, seq_len, rope_offset)?;
            rope.apply_inplace(&mut k_bhsd, batch, num_kv_heads, seq_len, rope_offset)?;
        }

        let mut attn_bhsd = vec![0.0f32; rows * d_model];
        if let Some(cache) = kv_cache {
            cache.append(&k_bhsd, &v_bhsd, seq_len)?;
            flash_attention_with_kv_cache(
                &q_bhsd,
                cache,
                num_heads,
                seq_len,
                self.attn.causal,
                &mut attn_bhsd,
            )?;
        } else {
            flash_attention_forward_strided_into(
                &q_bhsd,
                &k_bhsd,
                &v_bhsd,
                batch,
                num_heads,
                num_kv_heads,
                seq_len,
                seq_len,
                seq_len,
                head_dim,
                self.attn.causal,
                0,
                &mut attn_bhsd,
                None,
            )?;
        }

        let mut attn_bshd = vec![0.0f32; rows * d_model];
        transpose_bhsd_to_bshd_into(
            &attn_bhsd,
            &mut attn_bshd,
            batch,
            num_heads,
            seq_len,
            head_dim,
        );
        self.attn.o_proj.forward_raw(&attn_bshd, rows, sub_buf)?;
        if let Some(ref a) = ll.o_proj {
            a.forward_add(&attn_bshd, rows, sub_buf)?;
        }
        for (hv, &av) in h.iter_mut().zip(sub_buf.iter()) {
            *hv += av;
        }

        if self.ffn_norm.device == DeviceType::Cpu {
            rmsnorm_into_cpu(
                h,
                &self.ffn_norm.gamma.data,
                rows,
                d_model,
                self.ffn_norm.eps,
                norm_buf,
            );
        } else {
            let (norm2, _) = self.ffn_norm.forward_raw(h, rows)?;
            norm_buf.copy_from_slice(&norm2);
        }

        let mut gate = vec![0.0f32; rows * hidden_dim];
        let mut up = vec![0.0f32; rows * hidden_dim];
        let mut swiglu = vec![0.0f32; rows * hidden_dim];
        self.ffn.w_gate.forward_raw(norm_buf, rows, &mut gate)?;
        self.ffn.w_up.forward_raw(norm_buf, rows, &mut up)?;
        if let Some(ref a) = ll.gate_proj {
            a.forward_add(norm_buf, rows, &mut gate)?;
        }
        if let Some(ref a) = ll.up_proj {
            a.forward_add(norm_buf, rows, &mut up)?;
        }
        simd_silu_fwd_into(&gate, &mut swiglu);
        for (sv, &uv) in swiglu.iter_mut().zip(up.iter()) {
            *sv *= uv;
        }
        self.ffn.w_down.forward_raw(&swiglu, rows, sub_buf)?;
        if let Some(ref a) = ll.down_proj {
            a.forward_add(&swiglu, rows, sub_buf)?;
        }
        for (hv, &fv) in h.iter_mut().zip(sub_buf.iter()) {
            *hv += fv;
        }
        Ok(())
    }

    /// Returns references to all trainable parameters in this block.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = self.attn_norm.parameters();
        params.extend(self.attn.parameters());
        params.extend(self.ffn_norm.parameters());
        params.extend(self.ffn.parameters());
        params
    }

    /// Returns mutable references to all trainable parameters in this block.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = self.attn_norm.parameters_mut();
        params.extend(self.attn.parameters_mut());
        params.extend(self.ffn_norm.parameters_mut());
        params.extend(self.ffn.parameters_mut());
        params
    }
}

/// Compact quantized decoder block supporting QKV bias and Qwen3 QK-Norm (＾▽＾).
#[derive(Clone, Debug)]
pub struct CompactBlock {
    pub attn_norm: Vec<f32>,
    pub q_proj: QuantizedMatrix,
    pub q_bias: Option<Vec<f32>>,
    pub k_proj: QuantizedMatrix,
    pub k_bias: Option<Vec<f32>>,
    pub v_proj: QuantizedMatrix,
    pub v_bias: Option<Vec<f32>>,
    pub o_proj: QuantizedMatrix,
    pub o_bias: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantizedMatrix,
    pub w_up: QuantizedMatrix,
    pub w_down: QuantizedMatrix,
}

/// Zero-bloat quantized model weights loaded from SafeTensors, GGUF, or TAG 103 `.dit` (*≧ω≦*).
#[derive(Clone, Debug)]
pub struct CompactWeights {
    pub tok_embeddings: QuantizedMatrix,
    pub layers: Vec<CompactBlock>,
    pub final_norm: Vec<f32>,
    pub lm_head: Option<QuantizedMatrix>,
    pub rope: RoPE,
}

/// Standard trainable `CausalLM` weights backed by autograd `Tensor`s.
#[derive(Clone, Debug)]
pub struct TrainableCausalWeights {
    pub tok_embeddings: Embedding,
    pub layers: Vec<CausalLMBlock>,
    pub final_norm: RMSNorm,
    pub lm_head: Linear,
    /// Accelerator-resident AdamW moments kept alive between `train_steps`/`train_dataset` calls.
    pub opt_cache: OptimizerStateCache,
}

/// VRAM-resident AdamW / 8-bit AdamW moments persisted across CUDA training calls.
///
/// In 8-bit mode `m`/`v` hold packed quantized states and `m_sc`/`v_sc` the blockwise scales;
/// in FP32 mode `m_sc`/`v_sc` stay empty.
#[cfg(feature = "cuda-dynamic")]
struct CudaOptState {
    gpu_id: usize,
    optimizer_8bit: bool,
    param_lens: Vec<usize>,
    m: Vec<CudaDeviceBuf>,
    v: Vec<CudaDeviceBuf>,
    m_sc: Vec<CudaDeviceBuf>,
    v_sc: Vec<CudaDeviceBuf>,
    opt_step: usize,
}

#[cfg(feature = "cuda-dynamic")]
impl CudaOptState {
    fn alloc(
        sess: &cuda_nn::CudaVramSession<'_>,
        gpu_id: usize,
        optimizer_8bit: bool,
        param_lens: &[usize],
    ) -> OchreResult<Self> {
        let n = param_lens.len();
        let mut state = Self {
            gpu_id,
            optimizer_8bit,
            param_lens: param_lens.to_vec(),
            m: Vec::with_capacity(n),
            v: Vec::with_capacity(n),
            m_sc: Vec::with_capacity(if optimizer_8bit { n } else { 0 }),
            v_sc: Vec::with_capacity(if optimizer_8bit { n } else { 0 }),
            opt_step: 0,
        };
        for &len in param_lens {
            if !optimizer_8bit {
                state.m.push(sess.alloc_zeros_f32(len)?);
                state.v.push(sess.alloc_zeros_f32(len)?);
                continue;
            }
            let num_blocks = len.div_ceil(256);
            // Zero-init quantized 8-bit states on GPU (4-byte padded) without host RAM.
            state.m.push(sess.alloc_zeros_f32(len.div_ceil(4))?);
            state.v.push(sess.alloc_zeros_f32(len.div_ceil(4))?);
            state.m_sc.push(sess.alloc_zeros_f32(num_blocks)?);
            let v_sc = sess.alloc_f32(num_blocks)?;
            if num_blocks > 0 {
                sess.fill_f32(v_sc.ptr(), 1e-12, num_blocks)?;
            }
            state.v_sc.push(v_sc);
        }
        Ok(state)
    }

    fn matches(&self, gpu_id: usize, optimizer_8bit: bool, param_lens: &[usize]) -> bool {
        self.gpu_id == gpu_id
            && self.optimizer_8bit == optimizer_8bit
            && self.param_lens == param_lens
    }
}

/// Shared handle to persisted optimizer state (cheap to clone; clones share the same state).
///
/// Without this cache every `train_dataset` call restarted AdamW from zero moments and
/// `t = 0`, producing large bias-corrected updates and loss spikes at each chunk boundary.
#[derive(Clone, Default)]
pub struct OptimizerStateCache {
    #[cfg(feature = "cuda-dynamic")]
    cuda: Arc<std::sync::Mutex<Option<CudaOptState>>>,
}

impl std::fmt::Debug for OptimizerStateCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptimizerStateCache")
            .field("step", &self.step())
            .finish()
    }
}

impl OptimizerStateCache {
    /// Drops any persisted optimizer state, releasing its accelerator memory.
    pub fn clear(&self) {
        #[cfg(feature = "cuda-dynamic")]
        if let Ok(mut guard) = self.cuda.lock() {
            *guard = None;
        }
    }

    /// Number of optimizer steps accumulated in the persisted state (`0` if none).
    pub fn step(&self) -> usize {
        #[cfg(feature = "cuda-dynamic")]
        if let Ok(guard) = self.cuda.lock() {
            return guard.as_ref().map_or(0, |s| s.opt_step);
        }
        0
    }

    #[cfg(feature = "cuda-dynamic")]
    fn take_cuda(
        &self,
        gpu_id: usize,
        optimizer_8bit: bool,
        param_lens: &[usize],
    ) -> Option<CudaOptState> {
        let state = self.cuda.lock().ok()?.take()?;
        state
            .matches(gpu_id, optimizer_8bit, param_lens)
            .then_some(state)
    }

    #[cfg(feature = "cuda-dynamic")]
    fn store_cuda(&self, state: CudaOptState) {
        if let Ok(mut guard) = self.cuda.lock() {
            *guard = Some(state);
        }
    }
}

struct TrainableGradOptState {
    grads: Vec<Vec<f32>>,
    opt_m: Vec<Vec<f32>>,
    opt_v: Vec<Vec<f32>>,
    master_weights: Vec<Option<Vec<f32>>>,
}

impl TrainableCausalWeights {
    fn has_linear_bias(&self) -> bool {
        self.lm_head.bias.is_some()
            || self.layers.iter().any(|b| {
                b.attn.q_proj.bias.is_some()
                    || b.attn.k_proj.bias.is_some()
                    || b.attn.v_proj.bias.is_some()
                    || b.attn.o_proj.bias.is_some()
                    || b.ffn.w_gate.bias.is_some()
                    || b.ffn.w_up.bias.is_some()
                    || b.ffn.w_down.bias.is_some()
            })
    }

    fn parameters(&self) -> Vec<&Tensor> {
        let mut params = vec![&self.tok_embeddings.weight];
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params.extend(self.final_norm.parameters());
        params.push(&self.lm_head.weight);
        if let Some(ref b) = self.lm_head.bias {
            params.push(b);
        }
        params
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = vec![&mut self.tok_embeddings.weight];
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        params.extend(self.final_norm.parameters_mut());
        params.push(&mut self.lm_head.weight);
        if let Some(ref mut b) = self.lm_head.bias {
            params.push(b);
        }
        params
    }
}

/// Backing storage for [`CausalLM`], supporting both trainable autograd and compact quantized inference.
#[derive(Clone, Debug)]
pub enum CausalLMWeights {
    Trainable(Arc<TrainableCausalWeights>),
    Compact(Arc<CompactWeights>),
}

/// LLaMA/Qwen/Mistral-style Causal Language Model with RMSNorm, GQA+RoPE, SwiGLU, and `.dit` persistence (＾▽＾).
#[derive(Clone, Debug)]
pub struct CausalLM {
    pub config: CausalLMConfig,
    pub weights: CausalLMWeights,
    pub device: DeviceType,
    pub embedded_tokenizer: Option<BpeTokenizer>,
    pub lora: Option<CausalLMLoRA>,
}

fn validate_quant_mat_shape(
    mat: &QuantizedMatrix,
    expected_rows: usize,
    expected_cols: usize,
    name: &str,
) -> OchreResult<()> {
    if mat.rows != expected_rows || mat.cols != expected_cols {
        return Err(OchreError::DimensionMismatch {
            expected_rows,
            expected_cols,
            actual_rows: mat.rows,
            actual_cols: mat.cols,
        });
    }
    if name.is_empty() {
        return Ok(());
    }
    Ok(())
}

fn validate_opt_vec_len(
    vec: &Option<Vec<f32>>,
    expected_len: usize,
    name: &str,
) -> OchreResult<()> {
    if let Some(v) = vec
        && v.len() != expected_len
    {
        return Err(OchreError::InvalidParameter(format!(
            "CompactBlock {name} length {} != expected {expected_len} ( >_< )",
            v.len()
        )));
    }
    Ok(())
}

/// Configuration options for [`CausalLM::train_steps_with_options`] (＾▽＾).
#[derive(Clone, Debug)]
pub struct TrainStepsOptions {
    pub steps: usize,
    pub lr: f32,
    pub min_lr: Option<f32>,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: Option<f32>,
    pub checkpoint: bool,
    pub grad_accum_steps: usize,
    pub chunk_tokens: usize,
    pub use_loss_scaler: bool,
    /// When `true`, uses blockwise 8-bit `AdamW8bit` optimizer state (~4× lower VRAM/RAM,
    /// allowing 7B from-scratch pretraining on 1× A100 80 GB / G4 96 GB).
    pub optimizer_8bit: bool,
    /// When `true`, uses GPU-resident `Muon` (Newton-Schulz orthogonalized momentum) for 2D hidden
    /// linear weights and `AdamW` fallback for 1D norms, `tok_embeddings`, and `lm_head` (＾▽＾).
    pub use_muon: bool,
    /// Learning rate for 2D hidden weights when `use_muon == true` (scaled by the same schedule as `lr`).
    pub muon_lr: f32,
    /// Momentum factor for Muon (default `0.95`).
    pub muon_momentum: f32,
    /// Quintic Newton-Schulz iterations per Muon step (default `5`).
    pub muon_ns_steps: usize,
    /// ZeRO optimizer/gradient sharding stage for multi-GPU DDP (`0` = standard DDP,
    /// `2` = ZeRO-2 reduce-scatter gradients + sharded optimizer state + all-gather weights).
    pub zero_stage: u8,
}

impl Default for TrainStepsOptions {
    fn default() -> Self {
        Self {
            steps: 1,
            lr: 1e-4,
            min_lr: None,
            warmup_steps: 0,
            weight_decay: 0.0,
            grad_clip: None,
            checkpoint: false,
            grad_accum_steps: 1,
            chunk_tokens: 64,
            use_loss_scaler: false,
            optimizer_8bit: false,
            use_muon: false,
            muon_lr: 0.02,
            muon_momentum: 0.95,
            muon_ns_steps: 5,
            zero_stage: 0,
        }
    }
}

fn validate_train_steps_options(opts: &TrainStepsOptions) -> OchreResult<()> {
    if opts.steps == 0 {
        return Err(OchreError::InvalidParameter(
            "CausalLM::train_steps steps must be > 0 ( >_< )".to_string(),
        ));
    }
    if !opts.lr.is_finite() || opts.lr < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM::train_steps lr={} must be finite and >= 0 ( >_< )",
            opts.lr
        )));
    }
    if let Some(mlr) = opts.min_lr
        && (!mlr.is_finite() || mlr < 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM::train_steps min_lr={mlr} must be finite and >= 0 ( >_< )"
        )));
    }
    if !opts.weight_decay.is_finite() || opts.weight_decay < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM::train_steps weight_decay={} must be finite and >= 0 ( >_< )",
            opts.weight_decay
        )));
    }
    if let Some(gc) = opts.grad_clip
        && (!gc.is_finite() || gc < 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM::train_steps grad_clip={gc} must be finite and >= 0 ( >_< )"
        )));
    }
    if opts.grad_accum_steps == 0 {
        return Err(OchreError::InvalidParameter(
            "CausalLM::train_steps grad_accum_steps must be > 0 ( >_< )".to_string(),
        ));
    }
    if opts.chunk_tokens == 0 {
        return Err(OchreError::InvalidParameter(
            "CausalLM::train_steps chunk_tokens must be > 0 ( >_< )".to_string(),
        ));
    }
    if opts.zero_stage != 0 && opts.zero_stage != 2 {
        return Err(OchreError::InvalidParameter(format!(
            "CausalLM::train_steps zero_stage={} must be 0 (standard DDP) or 2 (ZeRO-2) ( >_< )",
            opts.zero_stage
        )));
    }
    Ok(())
}

impl CausalLM {
    /// Builds a trainable `CausalLM` from `config` on `device`.
    pub fn new(config: CausalLMConfig, device: DeviceType, seed: u64) -> OchreResult<Self> {
        config.validate()?;
        let head_dim = config.effective_head_dim();
        if config.num_heads * head_dim != config.d_model {
            return Err(OchreError::InvalidParameter(format!(
                "Trainable CausalLM::new requires num_heads * head_dim == d_model ({}*{} != {}); use CausalLM::from_compact for decoupled head_dim ( >_< )",
                config.num_heads, head_dim, config.d_model
            )));
        }
        let rope = RoPE::new_with_options(
            head_dim,
            config.max_seq_len,
            config.rope_theta,
            config.rope_scaling.clone(),
            config.rope_interleaved,
        )?;
        let tok_embeddings = Embedding::new(
            config.vocab_size,
            config.d_model,
            config.dtype,
            device.clone(),
            seed,
        )?;
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            layers.push(CausalLMBlock::new(
                &config,
                rope.clone(),
                device.clone(),
                seed.wrapping_add(((i + 1) as u64) * 1009),
            )?);
        }
        let final_norm = RMSNorm::new(
            config.d_model,
            config.norm_eps,
            config.dtype,
            device.clone(),
        )?;
        let mut lm_head = Linear::new(
            config.d_model,
            config.vocab_size,
            false,
            config.dtype,
            device.clone(),
            seed.wrapping_add(999_983),
        )?;
        if config.tie_word_embeddings {
            lm_head
                .weight
                .data
                .copy_from_slice(&tok_embeddings.weight.data);
        }
        Ok(Self {
            config,
            weights: CausalLMWeights::Trainable(Arc::new(TrainableCausalWeights {
                tok_embeddings,
                layers,
                final_norm,
                lm_head,
                opt_cache: OptimizerStateCache::default(),
            })),
            device,
            embedded_tokenizer: None,
            lora: None,
        })
    }

    /// Constructs a compact quantized `CausalLM` from pre-loaded [`CompactWeights`] (*≧ω≦*).
    pub fn from_compact(
        config: CausalLMConfig,
        compact: CompactWeights,
        device: DeviceType,
        embedded_tokenizer: Option<BpeTokenizer>,
    ) -> OchreResult<Self> {
        config.validate()?;
        let head_dim = config.effective_head_dim();
        let q_dim = config.num_heads * head_dim;
        let kv_dim = config.num_kv_heads * head_dim;

        if compact.layers.len() != config.num_layers {
            return Err(OchreError::InvalidParameter(format!(
                "CompactWeights layer count {} != config.num_layers {} ( >_< )",
                compact.layers.len(),
                config.num_layers
            )));
        }
        validate_quant_mat_shape(
            &compact.tok_embeddings,
            config.vocab_size,
            config.d_model,
            "tok_embeddings",
        )?;
        if compact.final_norm.len() != config.d_model {
            return Err(OchreError::InvalidParameter(format!(
                "CompactWeights final_norm length {} != d_model {} ( >_< )",
                compact.final_norm.len(),
                config.d_model
            )));
        }
        if let Some(ref head) = compact.lm_head {
            validate_quant_mat_shape(head, config.vocab_size, config.d_model, "lm_head")?;
        }
        for layer in &compact.layers {
            if layer.attn_norm.len() != config.d_model || layer.ffn_norm.len() != config.d_model {
                return Err(OchreError::InvalidParameter(format!(
                    "CompactBlock norm length must equal d_model {} ( >_< )",
                    config.d_model
                )));
            }
            validate_quant_mat_shape(&layer.q_proj, q_dim, config.d_model, "q_proj")?;
            validate_quant_mat_shape(&layer.k_proj, kv_dim, config.d_model, "k_proj")?;
            validate_quant_mat_shape(&layer.v_proj, kv_dim, config.d_model, "v_proj")?;
            validate_quant_mat_shape(&layer.o_proj, config.d_model, q_dim, "o_proj")?;
            validate_quant_mat_shape(
                &layer.w_gate,
                config.ffn_hidden_dim,
                config.d_model,
                "w_gate",
            )?;
            validate_quant_mat_shape(&layer.w_up, config.ffn_hidden_dim, config.d_model, "w_up")?;
            validate_quant_mat_shape(
                &layer.w_down,
                config.d_model,
                config.ffn_hidden_dim,
                "w_down",
            )?;
            validate_opt_vec_len(&layer.q_bias, q_dim, "q_bias")?;
            validate_opt_vec_len(&layer.k_bias, kv_dim, "k_bias")?;
            validate_opt_vec_len(&layer.v_bias, kv_dim, "v_bias")?;
            validate_opt_vec_len(&layer.o_bias, config.d_model, "o_bias")?;
            validate_opt_vec_len(&layer.q_norm, head_dim, "q_norm")?;
            validate_opt_vec_len(&layer.k_norm, head_dim, "k_norm")?;
        }

        Ok(Self {
            config,
            weights: CausalLMWeights::Compact(Arc::new(compact)),
            device,
            embedded_tokenizer,
            lora: None,
        })
    }

    /// Total weight footprint in bytes across all parameters/quantized matrices.
    pub fn weight_bytes(&self) -> usize {
        match &self.weights {
            CausalLMWeights::Trainable(t) => t
                .parameters()
                .iter()
                .map(|p| p.numel().saturating_mul(p.dtype.size_bytes()))
                .sum(),
            CausalLMWeights::Compact(c) => {
                let mut total = c.tok_embeddings.byte_len() + c.final_norm.len() * 4;
                if let Some(ref head) = c.lm_head {
                    total += head.byte_len();
                }
                for b in &c.layers {
                    total += b.attn_norm.len() * 4
                        + b.q_proj.byte_len()
                        + b.k_proj.byte_len()
                        + b.v_proj.byte_len()
                        + b.o_proj.byte_len()
                        + b.ffn_norm.len() * 4
                        + b.w_gate.byte_len()
                        + b.w_up.byte_len()
                        + b.w_down.byte_len()
                        + b.q_bias.as_ref().map_or(0, |v| v.len() * 4)
                        + b.k_bias.as_ref().map_or(0, |v| v.len() * 4)
                        + b.v_bias.as_ref().map_or(0, |v| v.len() * 4)
                        + b.o_bias.as_ref().map_or(0, |v| v.len() * 4)
                        + b.q_norm.as_ref().map_or(0, |v| v.len() * 4)
                        + b.k_norm.as_ref().map_or(0, |v| v.len() * 4);
                }
                total
            }
        }
    }

    /// Human-readable quantization and memory summary for this `CausalLM` (＾ω＾).
    pub fn quant_summary(&self) -> String {
        let mb = (self.weight_bytes() as f64) / (1024.0 * 1024.0);
        match &self.weights {
            CausalLMWeights::Trainable(_) => {
                format!("trainable(dtype={}) {:.2} MiB", self.config.dtype, mb)
            }
            CausalLMWeights::Compact(c) => {
                let mut counts = [0usize; 10];
                counts[c.tok_embeddings.qtype.to_tag() as usize] += 1;
                if let Some(ref head) = c.lm_head {
                    counts[head.qtype.to_tag() as usize] += 1;
                }
                for b in &c.layers {
                    for m in [
                        &b.q_proj, &b.k_proj, &b.v_proj, &b.o_proj, &b.w_gate, &b.w_up, &b.w_down,
                    ] {
                        counts[m.qtype.to_tag() as usize] += 1;
                    }
                }
                let mut parts = Vec::new();
                for (tag, &cnt) in counts.iter().enumerate() {
                    if cnt > 0
                        && let Ok(qt) = QuantType::from_tag(tag as u8)
                    {
                        parts.push(format!("{qt}:{cnt}"));
                    }
                }
                let kv_str = match self.config.kv_dtype {
                    KVCacheDType::F32 => "f32",
                    KVCacheDType::F16 => "f16",
                    KVCacheDType::Q8_0 => "q8_0",
                };
                format!(
                    "compact[{}] kv={kv_str}{} {:.2} MiB",
                    parts.join(", "),
                    if c.lm_head.is_none() { " tied" } else { "" },
                    mb
                )
            }
        }
    }

    /// Pre-allocates one `KVCache` per transformer layer for `batch` sequences.
    pub fn new_kv_caches(&self, batch: usize) -> OchreResult<Vec<KVCache>> {
        self.new_kv_caches_with_dtype(batch, self.config.kv_dtype)
    }

    /// Pre-allocates one `KVCache` per transformer layer with an explicit `KVCacheDType`.
    pub fn new_kv_caches_with_dtype(
        &self,
        batch: usize,
        kv_dtype: KVCacheDType,
    ) -> OchreResult<Vec<KVCache>> {
        let head_dim = self.config.effective_head_dim();
        let mut caches = Vec::with_capacity(self.config.num_layers);
        for _ in 0..self.config.num_layers {
            caches.push(KVCache::new_with_dtype(
                batch,
                self.config.num_kv_heads,
                self.config.max_seq_len,
                head_dim,
                kv_dtype,
            )?);
        }
        Ok(caches)
    }

    /// Forward pass on token IDs `[batch, seq_len]`, returning logits `[batch, seq_len, vocab_size]`.
    pub fn forward_ids(
        &self,
        input_ids: &[usize],
        batch: usize,
        seq_len: usize,
        mut kv_cache: Option<&mut [KVCache]>,
    ) -> OchreResult<Tensor> {
        if batch == 0 || seq_len == 0 {
            return Err(OchreError::EmptyData);
        }
        if input_ids.len() != batch * seq_len {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLM::forward_ids expected {} tokens ({batch}x{seq_len}), got {} ( >_< )",
                batch * seq_len,
                input_ids.len()
            )));
        }
        if let Some(ref caches) = kv_cache
            && caches.len() != self.config.num_layers
        {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLM kv_cache len {} != num_layers {} ( >_< )",
                caches.len(),
                self.config.num_layers
            )));
        }

        match &self.weights {
            CausalLMWeights::Trainable(t) => {
                if let Some(ref lora) = self.lora {
                    let rows = batch * seq_len;
                    let d_model = self.config.d_model;
                    let vocab_size = self.config.vocab_size;
                    let mut h = vec![0.0f32; rows * d_model];
                    let mut norm_buf = vec![0.0f32; rows * d_model];
                    let mut sub_buf = vec![0.0f32; rows * d_model];
                    t.tok_embeddings.forward_raw(input_ids, &mut h)?;
                    for (i, block) in t.layers.iter().enumerate() {
                        let cache_i = kv_cache.as_deref_mut().map(|c| &mut c[i]);
                        block.forward_raw_with_lora(
                            &mut h,
                            &mut norm_buf,
                            &mut sub_buf,
                            batch,
                            seq_len,
                            cache_i,
                            lora.layers.get(i),
                        )?;
                    }
                    if t.final_norm.device == DeviceType::Cpu {
                        rmsnorm_into_cpu(
                            &h,
                            &t.final_norm.gamma.data,
                            rows,
                            d_model,
                            t.final_norm.eps,
                            &mut norm_buf,
                        );
                    } else {
                        let (final_h, _) = t.final_norm.forward_raw(&h, rows)?;
                        norm_buf.copy_from_slice(&final_h);
                    }
                    let mut logits = vec![0.0f32; rows * vocab_size];
                    let head_w = if self.config.tie_word_embeddings {
                        &t.tok_embeddings.weight.data
                    } else {
                        &t.lm_head.weight.data
                    };
                    sgemm(
                        rows,
                        vocab_size,
                        d_model,
                        &norm_buf,
                        head_w,
                        &mut logits,
                        false,
                        true,
                        1.0,
                        0.0,
                    )?;
                    return Tensor::new(
                        logits,
                        vec![batch, seq_len, vocab_size],
                        DType::F32,
                        self.device.clone(),
                        false,
                    );
                }
                let mut h = t.tok_embeddings.forward_2d(input_ids, batch, seq_len)?;
                for (i, block) in t.layers.iter().enumerate() {
                    let cache_i = kv_cache.as_deref_mut().map(|c| &mut c[i]);
                    h = block.forward(&h, cache_i)?;
                }
                h = t.final_norm.forward(&h)?;
                t.lm_head.forward(&h)
            }
            CausalLMWeights::Compact(c) => {
                if batch > 1 && kv_cache.is_some() {
                    return Err(OchreError::InvalidParameter(
                        "Compact CausalLM::forward_ids with KVCache supports batch=1 ( >_< )"
                            .to_string(),
                    ));
                }
                let vocab_size = self.config.vocab_size;
                let mut all_logits = vec![0.0f32; batch * seq_len * vocab_size];
                let mut scratch = CompactScratch::new(&self.config, seq_len);
                if batch == 1 {
                    compact_forward_sequence(
                        c,
                        &self.config,
                        &self.device,
                        input_ids,
                        kv_cache,
                        &mut scratch,
                        &mut all_logits,
                        true,
                        self.lora.as_ref(),
                    )?;
                } else {
                    for b in 0..batch {
                        let ids_b = &input_ids[b * seq_len..(b + 1) * seq_len];
                        let out_b = &mut all_logits
                            [b * seq_len * vocab_size..(b + 1) * seq_len * vocab_size];
                        compact_forward_sequence(
                            c,
                            &self.config,
                            &self.device,
                            ids_b,
                            None,
                            &mut scratch,
                            out_b,
                            true,
                            self.lora.as_ref(),
                        )?;
                    }
                }
                Tensor::new(
                    all_logits,
                    vec![batch, seq_len, vocab_size],
                    DType::F32,
                    self.device.clone(),
                    false,
                )
            }
        }
    }

    fn has_linear_bias(&self) -> bool {
        match &self.weights {
            CausalLMWeights::Trainable(t) => t.has_linear_bias(),
            CausalLMWeights::Compact(c) => c.layers.iter().any(|b| {
                b.q_bias.is_some() || b.k_bias.is_some() || b.v_bias.is_some() || b.o_bias.is_some()
            }),
        }
    }

    fn validate_generate_args(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) -> OchreResult<usize> {
        if prompt_ids.is_empty() {
            return Err(OchreError::EmptyData);
        }
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "generate temperature={temperature} must be finite and >= 0 ( >_< )"
            )));
        }
        if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
            return Err(OchreError::InvalidParameter(format!(
                "generate top_p={top_p} must be in (0.0, 1.0] ( >_< )"
            )));
        }
        let total_len = prompt_ids.len().saturating_add(max_new_tokens);
        if total_len > self.config.max_seq_len {
            return Err(OchreError::InvalidParameter(format!(
                "generate total length {total_len} exceeds max_seq_len {} ( >_< )",
                self.config.max_seq_len
            )));
        }
        for &id in prompt_ids {
            if id >= self.config.vocab_size {
                return Err(OchreError::InvalidParameter(format!(
                    "generate prompt token ID {id} >= vocab_size {} ( >_< )",
                    self.config.vocab_size
                )));
            }
        }
        Ok(total_len)
    }

    /// 100% VRAM-resident autoregressive generation for trainable `CausalLM` (single-GPU CUDA, bias-free).
    #[cfg(feature = "cuda-dynamic")]
    #[allow(clippy::too_many_arguments)]
    pub fn generate_cuda_vram(
        &self,
        gpu_id: usize,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> Option<OchreResult<Vec<usize>>> {
        self.generate_cuda_vram_inner(
            gpu_id,
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            &[],
            seed,
        )
    }

    /// Internal 100% VRAM-resident autoregressive generation supporting early stop tokens and tied embeddings.
    #[cfg(feature = "cuda-dynamic")]
    #[allow(clippy::too_many_arguments)]
    fn generate_cuda_vram_inner(
        &self,
        gpu_id: usize,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        stop_token_ids: &[usize],
        seed: u64,
    ) -> Option<OchreResult<Vec<usize>>> {
        let CausalLMWeights::Trainable(trainable) = &self.weights else {
            return None;
        };
        let total_len =
            match self.validate_generate_args(prompt_ids, max_new_tokens, temperature, top_p) {
                Ok(tl) => tl,
                Err(e) => return Some(Err(e)),
            };
        if trainable.has_linear_bias() {
            return None;
        }
        let mut output = Vec::with_capacity(total_len);
        output.extend_from_slice(prompt_ids);
        if max_new_tokens == 0 {
            return Some(Ok(output));
        }

        let p_len = prompt_ids.len();
        let d_model = self.config.d_model;
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads;
        let head_dim = self.config.effective_head_dim();
        let kv_dim = num_kv_heads * head_dim;
        let hidden_dim = self.config.ffn_hidden_dim;
        let vocab_size = self.config.vocab_size;
        let max_seq_len = self.config.max_seq_len;
        let num_layers = trainable.layers.len();
        let dtype = self.config.dtype;

        cuda_nn::with_vram_session(gpu_id, |sess| {
            struct CudaGenLayer {
                an_g: CudaDeviceBuf,
                wq: CudaDeviceBuf,
                wk: CudaDeviceBuf,
                wv: CudaDeviceBuf,
                wo: CudaDeviceBuf,
                fn_g: CudaDeviceBuf,
                wg: CudaDeviceBuf,
                wu: CudaDeviceBuf,
                wd: CudaDeviceBuf,
                rope: Option<(CudaDeviceBuf, CudaDeviceBuf)>,
                an_eps: f32,
                fn_eps: f32,
                k_cache: CudaDeviceBuf,
                v_cache: CudaDeviceBuf,
            }

            let d_emb = sess.upload_f32(&trainable.tok_embeddings.weight.data)?;
            let kv_cache_elems = num_kv_heads * max_seq_len * head_dim;
            let mut gen_layers = Vec::with_capacity(num_layers);
            for layer in &trainable.layers {
                let rope = match &layer.attn.rope {
                    Some(r) => Some((
                        sess.upload_f32(&r.cos_table)?,
                        sess.upload_f32(&r.sin_table)?,
                    )),
                    None => None,
                };
                gen_layers.push(CudaGenLayer {
                    an_g: sess.upload_f32(&layer.attn_norm.gamma.data)?,
                    wq: sess.upload_f32(&layer.attn.q_proj.weight.data)?,
                    wk: sess.upload_f32(&layer.attn.k_proj.weight.data)?,
                    wv: sess.upload_f32(&layer.attn.v_proj.weight.data)?,
                    wo: sess.upload_f32(&layer.attn.o_proj.weight.data)?,
                    fn_g: sess.upload_f32(&layer.ffn_norm.gamma.data)?,
                    wg: sess.upload_f32(&layer.ffn.w_gate.weight.data)?,
                    wu: sess.upload_f32(&layer.ffn.w_up.weight.data)?,
                    wd: sess.upload_f32(&layer.ffn.w_down.weight.data)?,
                    rope,
                    an_eps: layer.attn_norm.eps,
                    fn_eps: layer.ffn_norm.eps,
                    k_cache: sess.alloc_f32(kv_cache_elems)?,
                    v_cache: sess.alloc_f32(kv_cache_elems)?,
                });
            }
            let d_final_g = sess.upload_f32(&trainable.final_norm.gamma.data)?;
            let d_lm_head = if self.config.tie_word_embeddings {
                None
            } else {
                Some(sess.upload_f32(&trainable.lm_head.weight.data)?)
            };
            let d_lm_head_ptr = d_lm_head.as_ref().map_or(d_emb.ptr(), CudaDeviceBuf::ptr);

            let prompt_u64: Vec<u64> = prompt_ids.iter().map(|&id| id as u64).collect();
            let d_prompt_ids = sess.upload_u64(&prompt_u64)?;
            let d_step_id = sess.alloc_u64(1)?;

            let max_tok = p_len.max(1);
            let d_h = sess.alloc_f32(max_tok * d_model)?;
            let d_xn = sess.alloc_f32(max_tok * d_model)?;
            let d_rstd = sess.alloc_f32(max_tok)?;
            let d_q_bshd = sess.alloc_f32(max_tok * d_model)?;
            let d_q_bhsd = sess.alloc_f32(max_tok * d_model)?;
            let d_k_bshd = sess.alloc_f32(max_tok * kv_dim)?;
            let d_v_bshd = sess.alloc_f32(max_tok * kv_dim)?;
            let d_k_bhsd_new = sess.alloc_f32(max_tok * kv_dim)?;
            let d_k_bhsd_full = if num_kv_heads > 1 {
                Some(sess.alloc_f32(total_len * kv_dim)?)
            } else {
                None
            };
            let d_v_bhsd_full = if num_kv_heads > 1 {
                Some(sess.alloc_f32(total_len * kv_dim)?)
            } else {
                None
            };
            let d_attn_bhsd = sess.alloc_f32(max_tok * d_model)?;
            let d_attn_merged = sess.alloc_f32(max_tok * d_model)?;
            let d_lse = sess.alloc_f32(num_heads * max_tok)?;
            let d_sub = sess.alloc_f32(max_tok * d_model)?;
            let d_gate = sess.alloc_f32(max_tok * hidden_dim)?;
            let d_up = sess.alloc_f32(max_tok * hidden_dim)?;
            let d_swiglu = sess.alloc_f32(max_tok * hidden_dim)?;
            let d_final_h = sess.alloc_f32(d_model)?;
            let d_final_rstd = sess.alloc_f32(1)?;
            let d_logits = sess.alloc_f32(vocab_size)?;

            let mut logits = vec![0.0f32; vocab_size];
            let mut sample_buf: Vec<(usize, f32)> = if temperature > 1e-6 {
                Vec::with_capacity(vocab_size)
            } else {
                Vec::new()
            };
            let mut rng = FastRng::new(seed);
            let mut tok_u64 = [0u64; 1];

            for step_idx in 0..max_new_tokens {
                let (seq_len, cur_len, ids_ptr) = if step_idx == 0 {
                    (p_len, 0usize, d_prompt_ids.ptr())
                } else {
                    (1usize, p_len + step_idx - 1, d_step_id.ptr())
                };
                let total_kv_len = cur_len + seq_len;

                sess.embedding_gather_dev(d_emb.ptr(), ids_ptr, d_h.ptr(), seq_len, d_model)?;

                for layer in &gen_layers {
                    sess.rmsnorm_fwd_dev(
                        d_h.ptr(),
                        layer.an_g.ptr(),
                        d_xn.ptr(),
                        d_rstd.ptr(),
                        seq_len,
                        d_model,
                        layer.an_eps,
                    )?;
                    sess.sgemm_dev(
                        seq_len,
                        d_model,
                        d_model,
                        d_xn.ptr(),
                        layer.wq.ptr(),
                        d_q_bshd.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;
                    sess.sgemm_dev(
                        seq_len,
                        kv_dim,
                        d_model,
                        d_xn.ptr(),
                        layer.wk.ptr(),
                        d_k_bshd.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;
                    sess.sgemm_dev(
                        seq_len,
                        kv_dim,
                        d_model,
                        d_xn.ptr(),
                        layer.wv.ptr(),
                        d_v_bshd.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;

                    let q_ptr = if seq_len > 1 && num_heads > 1 {
                        sess.bshd_to_bhsd_dev(
                            d_q_bshd.ptr(),
                            d_q_bhsd.ptr(),
                            1,
                            seq_len,
                            num_heads,
                            head_dim,
                        )?;
                        d_q_bhsd.ptr()
                    } else {
                        d_q_bshd.ptr()
                    };
                    if let Some((d_cos, d_sin)) = &layer.rope {
                        sess.rope(
                            q_ptr,
                            d_cos.ptr(),
                            d_sin.ptr(),
                            1,
                            num_heads,
                            seq_len,
                            head_dim,
                            cur_len,
                            false,
                        )?;
                    }

                    // Append RoPE-rotated K and raw V to per-layer BSHD KV cache `[max_seq_len, kv_dim]`.
                    if seq_len > 1 && num_kv_heads > 1 {
                        sess.bshd_to_bhsd_dev(
                            d_k_bshd.ptr(),
                            d_k_bhsd_new.ptr(),
                            1,
                            seq_len,
                            num_kv_heads,
                            head_dim,
                        )?;
                        if let Some((d_cos, d_sin)) = &layer.rope {
                            sess.rope(
                                d_k_bhsd_new.ptr(),
                                d_cos.ptr(),
                                d_sin.ptr(),
                                1,
                                num_kv_heads,
                                seq_len,
                                head_dim,
                                cur_len,
                                false,
                            )?;
                        }
                        sess.bhsd_to_bshd_dev(
                            d_k_bhsd_new.ptr(),
                            layer.k_cache.ptr_offset_f32(cur_len * kv_dim),
                            1,
                            num_kv_heads,
                            seq_len,
                            head_dim,
                        )?;
                    } else {
                        if let Some((d_cos, d_sin)) = &layer.rope {
                            sess.rope(
                                d_k_bshd.ptr(),
                                d_cos.ptr(),
                                d_sin.ptr(),
                                1,
                                num_kv_heads,
                                seq_len,
                                head_dim,
                                cur_len,
                                false,
                            )?;
                        }
                        sess.copy_f32(
                            d_k_bshd.ptr(),
                            layer.k_cache.ptr_offset_f32(cur_len * kv_dim),
                            seq_len * kv_dim,
                        )?;
                    }
                    sess.copy_f32(
                        d_v_bshd.ptr(),
                        layer.v_cache.ptr_offset_f32(cur_len * kv_dim),
                        seq_len * kv_dim,
                    )?;

                    let (k_sdpa_ptr, v_sdpa_ptr) = match (&d_k_bhsd_full, &d_v_bhsd_full) {
                        (Some(kf), Some(vf)) => {
                            sess.bshd_to_bhsd_dev(
                                layer.k_cache.ptr(),
                                kf.ptr(),
                                1,
                                total_kv_len,
                                num_kv_heads,
                                head_dim,
                            )?;
                            sess.bshd_to_bhsd_dev(
                                layer.v_cache.ptr(),
                                vf.ptr(),
                                1,
                                total_kv_len,
                                num_kv_heads,
                                head_dim,
                            )?;
                            (kf.ptr(), vf.ptr())
                        }
                        _ => (layer.k_cache.ptr(), layer.v_cache.ptr()),
                    };

                    sess.flash_sdpa_fwd(
                        q_ptr,
                        k_sdpa_ptr,
                        v_sdpa_ptr,
                        d_attn_bhsd.ptr(),
                        d_lse.ptr(),
                        1,
                        num_heads,
                        num_kv_heads,
                        seq_len,
                        total_kv_len,
                        head_dim,
                        true,
                        cur_len,
                    )?;

                    let attn_merged_ptr = if seq_len > 1 && num_heads > 1 {
                        sess.bhsd_to_bshd_dev(
                            d_attn_bhsd.ptr(),
                            d_attn_merged.ptr(),
                            1,
                            num_heads,
                            seq_len,
                            head_dim,
                        )?;
                        d_attn_merged.ptr()
                    } else {
                        d_attn_bhsd.ptr()
                    };

                    sess.sgemm_dev(
                        seq_len,
                        d_model,
                        d_model,
                        attn_merged_ptr,
                        layer.wo.ptr(),
                        d_sub.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;
                    sess.add_inplace_dev_f32(d_h.ptr(), d_sub.ptr(), seq_len * d_model)?;

                    sess.rmsnorm_fwd_dev(
                        d_h.ptr(),
                        layer.fn_g.ptr(),
                        d_xn.ptr(),
                        d_rstd.ptr(),
                        seq_len,
                        d_model,
                        layer.fn_eps,
                    )?;
                    sess.sgemm_dev(
                        seq_len,
                        hidden_dim,
                        d_model,
                        d_xn.ptr(),
                        layer.wg.ptr(),
                        d_gate.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;
                    sess.sgemm_dev(
                        seq_len,
                        hidden_dim,
                        d_model,
                        d_xn.ptr(),
                        layer.wu.ptr(),
                        d_up.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;
                    sess.swiglu_fwd(
                        d_gate.ptr(),
                        d_up.ptr(),
                        d_swiglu.ptr(),
                        seq_len * hidden_dim,
                    )?;
                    sess.sgemm_dev(
                        seq_len,
                        d_model,
                        hidden_dim,
                        d_swiglu.ptr(),
                        layer.wd.ptr(),
                        d_sub.ptr(),
                        false,
                        true,
                        1.0,
                        0.0,
                        dtype,
                    )?;
                    sess.add_inplace_dev_f32(d_h.ptr(), d_sub.ptr(), seq_len * d_model)?;
                }

                let last_h_ptr = d_h.ptr_offset_f32((seq_len - 1) * d_model);
                sess.rmsnorm_fwd_dev(
                    last_h_ptr,
                    d_final_g.ptr(),
                    d_final_h.ptr(),
                    d_final_rstd.ptr(),
                    1,
                    d_model,
                    trainable.final_norm.eps,
                )?;
                sess.sgemm_dev(
                    1,
                    vocab_size,
                    d_model,
                    d_final_h.ptr(),
                    d_lm_head_ptr,
                    d_logits.ptr(),
                    false,
                    true,
                    1.0,
                    0.0,
                    dtype,
                )?;

                sess.dtoh_f32(&mut logits, &d_logits)?;
                let next_tok = sample_next_token(
                    &logits,
                    temperature,
                    top_k,
                    top_p,
                    &mut rng,
                    &mut sample_buf,
                );
                if stop_token_ids.contains(&next_tok) {
                    break;
                }
                output.push(next_tok);

                if step_idx + 1 < max_new_tokens {
                    tok_u64[0] = next_tok as u64;
                    sess.htod_u64(&d_step_id, &tok_u64)?;
                }
            }

            Ok(output)
        })
    }

    /// Autoregressive token generation using pre-allocated `KVCache` buffers.
    /// Returns `prompt_ids` followed by `max_new_tokens` newly generated token IDs.
    pub fn generate(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
    ) -> OchreResult<Vec<usize>> {
        self.generate_with_options(
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            &[],
            None,
            seed,
        )
    }

    /// Autoregressive token generation supporting `Compact` and `Trainable` models,
    /// optional `stop_token_ids`, and optional `KVCacheDType` override (＾▽＾).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_options(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        stop_token_ids: &[usize],
        kv_dtype: Option<KVCacheDType>,
        seed: u64,
    ) -> OchreResult<Vec<usize>> {
        let total_len =
            self.validate_generate_args(prompt_ids, max_new_tokens, temperature, top_p)?;

        let mut output = Vec::with_capacity(total_len);
        output.extend_from_slice(prompt_ids);
        if max_new_tokens == 0 {
            return Ok(output);
        }

        let effective_kv = kv_dtype.unwrap_or(self.config.kv_dtype);
        #[cfg(feature = "cuda-dynamic")]
        if let Some(res) = self.try_generate_trainable_vram(
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            stop_token_ids,
            seed,
        ) {
            output.extend(res?);
            return Ok(output);
        }

        let mut session = self.begin_decode(
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            stop_token_ids,
            Some(effective_kv),
            seed,
        )?;
        while let Some(tok) = session.next_token()? {
            output.push(tok);
        }
        Ok(output)
    }

    /// Runs 100% VRAM-resident generation for eligible trainable CUDA models and returns only the
    /// newly generated tokens, truncated before the first stop token (matching `DecodeSession`).
    ///
    /// The VRAM path keeps its KV cache in FP32, so any requested `kv_dtype` is satisfied at equal or
    /// higher precision; this avoids the host-RAM CPU decode that re-reads all FP32 weights per token.
    #[cfg(feature = "cuda-dynamic")]
    #[allow(clippy::too_many_arguments)]
    fn try_generate_trainable_vram(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        stop_token_ids: &[usize],
        seed: u64,
    ) -> Option<OchreResult<Vec<usize>>> {
        let gpu_id = match &self.device {
            DeviceType::Gpu(id) => *id,
            DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
            _ => return None,
        };
        let eligible = matches!(self.weights, CausalLMWeights::Trainable(_))
            && !self.has_linear_bias()
            && self.lora.is_none();
        if !eligible || max_new_tokens == 0 {
            return None;
        }
        let res = self.generate_cuda_vram_inner(
            gpu_id,
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            stop_token_ids,
            seed,
        )?;
        Some(res.map(|full| full.into_iter().skip(prompt_ids.len()).collect()))
    }

    /// Number of optimizer steps held in the persisted accelerator optimizer state (`0` if none).
    pub fn optimizer_step(&self) -> usize {
        match &self.weights {
            CausalLMWeights::Trainable(t) => t.opt_cache.step(),
            CausalLMWeights::Compact(_) => 0,
        }
    }

    /// Drops persisted AdamW moments (frees their VRAM); the next training call restarts at `t = 0`.
    pub fn reset_optimizer_state(&self) {
        if let CausalLMWeights::Trainable(t) = &self.weights {
            t.opt_cache.clear();
        }
    }

    /// Starts a streaming incremental token decoding session (`DecodeSession`) (*≧ω≦*).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_decode(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        stop_token_ids: &[usize],
        kv_dtype: Option<KVCacheDType>,
        seed: u64,
    ) -> OchreResult<DecodeSession> {
        let total_len =
            self.validate_generate_args(prompt_ids, max_new_tokens, temperature, top_p)?;
        let effective_kv = kv_dtype.unwrap_or(self.config.kv_dtype);

        #[cfg(feature = "cuda-dynamic")]
        let precomputed = match self.try_generate_trainable_vram(
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            stop_token_ids,
            seed,
        ) {
            Some(res) => Some(std::collections::VecDeque::from(res?)),
            None => None,
        };
        #[cfg(not(feature = "cuda-dynamic"))]
        let precomputed: Option<std::collections::VecDeque<usize>> = None;
        let use_precomputed = precomputed.is_some();

        #[cfg(feature = "cuda-dynamic")]
        let cuda_compact = if use_precomputed {
            None
        } else {
            self.try_init_cuda_compact_decode(total_len)
        };
        #[cfg(feature = "tpu-pjrt")]
        let tpu_compact = match (&self.device, &self.weights) {
            (DeviceType::Tpu(tpu_id), CausalLMWeights::Compact(c)) => {
                crate::nn::tpu_llm::try_init_tpu_compact_decode(
                    *tpu_id,
                    &self.config,
                    c,
                    self.lora.is_some(),
                    total_len,
                )
            }
            _ => None,
        };

        #[cfg(feature = "cuda-dynamic")]
        let use_cuda_compact = cuda_compact.is_some();
        #[cfg(not(feature = "cuda-dynamic"))]
        let use_cuda_compact = false;
        #[cfg(feature = "tpu-pjrt")]
        let use_tpu_compact = tpu_compact.is_some();
        #[cfg(not(feature = "tpu-pjrt"))]
        let use_tpu_compact = false;

        let (caches, scratch) = if use_cuda_compact || use_tpu_compact || use_precomputed {
            (Vec::new(), DecodeScratch::None)
        } else {
            let head_dim = self.config.effective_head_dim();
            let kv_cap = total_len.max(1);
            let mut vc = Vec::with_capacity(self.config.num_layers);
            for _ in 0..self.config.num_layers {
                vc.push(KVCache::new_with_dtype(
                    1,
                    self.config.num_kv_heads,
                    kv_cap,
                    head_dim,
                    effective_kv,
                )?);
            }
            (vc, DecodeScratch::new(&self.config, prompt_ids.len()))
        };
        let sample_buf = if temperature > 1e-6 && !use_precomputed {
            Vec::with_capacity(self.config.vocab_size)
        } else {
            Vec::new()
        };
        Ok(DecodeSession {
            model: self.clone(),
            caches,
            scratch,
            precomputed,
            #[cfg(feature = "cuda-dynamic")]
            cuda_compact,
            #[cfg(feature = "tpu-pjrt")]
            tpu_compact,
            prompt_ids: prompt_ids.to_vec(),
            stop_token_ids: stop_token_ids.to_vec(),
            max_new_tokens,
            generated_count: 0,
            temperature,
            top_k,
            top_p,
            rng: FastRng::new(seed),
            sample_buf,
            logits: vec![0.0f32; self.config.vocab_size],
            pending_token: None,
            prefilled: false,
            finished: max_new_tokens == 0,
        })
    }

    /// Zero-GIL, pre-allocated multi-step training loop for `CausalLM` using AdamW + CrossEntropy.
    #[allow(clippy::too_many_arguments)]
    pub fn train_steps(
        &mut self,
        input_ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
    ) -> OchreResult<Vec<f32>> {
        let opts = TrainStepsOptions {
            steps,
            lr,
            weight_decay,
            grad_clip,
            ..Default::default()
        };
        self.train_steps_with_options(input_ids, targets, batch, seq_len, &opts)
    }

    /// Full-parameter multi-step training with chunked linear cross-entropy, activation
    /// checkpointing, gradient accumulation, `WarmupCosineLR`, `DynamicLossScaler`, and DDP (*≧ω≦*).
    pub fn train_steps_with_options(
        &mut self,
        input_ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        opts: &TrainStepsOptions,
    ) -> OchreResult<Vec<f32>> {
        validate_train_steps_options(opts)?;
        validate_lm_training_inputs(&self.config, input_ids, targets, batch, seq_len)?;
        if self.has_linear_bias() {
            return Err(OchreError::InvalidParameter(
                "CausalLM::train_steps does not support biased Linear layers ( >_< )".to_string(),
            ));
        }

        let config = self.config.clone();
        let device = self.device.clone();
        let trainable = match &mut self.weights {
            CausalLMWeights::Trainable(arc_t) => Arc::make_mut(arc_t),
            CausalLMWeights::Compact(_) => {
                return Err(OchreError::InvalidParameter(
                    "CausalLM::train_steps is only supported for Trainable CausalLM models; use train_lora_steps for Compact models ( >_< )".to_string(),
                ));
            }
        };

        if let DeviceType::MultiGpu(ref gpu_ids) = device
            && gpu_ids.len() >= 2
        {
            return trainable
                .train_steps_ddp(&config, gpu_ids, input_ids, targets, batch, seq_len, opts);
        }

        #[cfg(feature = "cuda-dynamic")]
        if matches!(device, DeviceType::Gpu(_) | DeviceType::MultiGpu(_)) {
            let gpu_id = match &device {
                DeviceType::Gpu(id) => *id,
                DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
                _ => 0,
            };
            if let Some(res) = trainable.train_steps_cuda_vram(
                &config,
                gpu_id,
                LmBatchSource::Fixed {
                    input_ids,
                    targets,
                    batch,
                    seq_len,
                },
                opts,
            ) {
                return res;
            }
        }

        trainable.train_steps_cpu(
            &config,
            LmBatchSource::Fixed {
                input_ids,
                targets,
                batch,
                seq_len,
            },
            opts,
        )
    }

    /// Persistent multi-step training directly over a streaming [`crate::nn::dataset::TokenDataset`].
    /// On CUDA GPUs, model weights and AdamW first/second moments (`m`, `v`) remain resident in VRAM
    /// across all `opts.steps` batches without per-step host transfers (*≧ω≦*).
    pub fn train_dataset(
        &mut self,
        dataset: &mut crate::nn::dataset::TokenDataset,
        opts: &TrainStepsOptions,
    ) -> OchreResult<Vec<f32>> {
        validate_train_steps_options(opts)?;
        if dataset.is_empty() {
            return Err(OchreError::InvalidParameter(
                "TokenDataset is empty; cannot run CausalLM::train_dataset ( >_< )".to_string(),
            ));
        }
        let seq_len = dataset.seq_len();
        if seq_len == 0 || seq_len > self.config.max_seq_len {
            return Err(OchreError::InvalidParameter(format!(
                "TokenDataset seq_len={seq_len} exceeds model.max_seq_len={} ( >_< )",
                self.config.max_seq_len
            )));
        }
        if self.has_linear_bias() {
            return Err(OchreError::InvalidParameter(
                "CausalLM::train_dataset does not support biased Linear layers ( >_< )".to_string(),
            ));
        }

        let config = self.config.clone();
        #[cfg(feature = "cuda-dynamic")]
        let device = self.device.clone();
        let trainable = match &mut self.weights {
            CausalLMWeights::Trainable(arc_t) => Arc::make_mut(arc_t),
            CausalLMWeights::Compact(_) => {
                return Err(OchreError::InvalidParameter(
                    "CausalLM::train_dataset is only supported for Trainable CausalLM models; use train_lora_dataset for Compact models ( >_< )".to_string(),
                ));
            }
        };

        #[cfg(feature = "cuda-dynamic")]
        if matches!(device, DeviceType::Gpu(_) | DeviceType::MultiGpu(_)) {
            let gpu_id = match &device {
                DeviceType::Gpu(id) => *id,
                DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
                _ => 0,
            };
            if let Some(res) = trainable.train_steps_cuda_vram(
                &config,
                gpu_id,
                LmBatchSource::Dataset(dataset),
                opts,
            ) {
                return res;
            }
        }

        trainable.train_steps_cpu(&config, LmBatchSource::Dataset(dataset), opts)
    }

    /// Persistent QLoRA fine-tuning directly over a streaming [`crate::nn::dataset::TokenDataset`] (*≧ω≦*).
    pub fn train_lora_dataset(
        &mut self,
        dataset: &mut crate::nn::dataset::TokenDataset,
        opts: &crate::nn::qlora_train::LoRATrainOptions,
    ) -> OchreResult<Vec<f32>> {
        crate::nn::qlora_train::train_lora_dataset(self, dataset, opts)
    }
}

enum LmBatchSource<'a> {
    Fixed {
        input_ids: &'a [usize],
        targets: &'a [usize],
        batch: usize,
        seq_len: usize,
    },
    Dataset(&'a mut crate::nn::dataset::TokenDataset),
}

impl<'a> LmBatchSource<'a> {
    fn dims(&self) -> (usize, usize) {
        match self {
            Self::Fixed { batch, seq_len, .. } => (*batch, *seq_len),
            Self::Dataset(ds) => (ds.batch_size(), ds.seq_len()),
        }
    }
}

struct TrainableBlockActs {
    xn1: Vec<f32>,
    rstd1: Vec<f32>,
    q_bhsd: Vec<f32>,
    k_bhsd: Vec<f32>,
    v_bhsd: Vec<f32>,
    attn_bhsd: Vec<f32>,
    lse: Vec<f32>,
    attn_merged: Vec<f32>,
    h_mid: Vec<f32>,
    xn2: Vec<f32>,
    rstd2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu_out: Vec<f32>,
}

impl TrainableBlockActs {
    fn new(config: &CausalLMConfig, batch: usize, seq_len: usize) -> Self {
        let rows = batch * seq_len;
        let d_model = config.d_model;
        let head_dim = config.effective_head_dim();
        let kv_dim = config.num_kv_heads * head_dim;
        let hidden_dim = config.ffn_hidden_dim;
        Self {
            xn1: vec![0.0f32; rows * d_model],
            rstd1: vec![0.0f32; rows],
            q_bhsd: vec![0.0f32; rows * d_model],
            k_bhsd: vec![0.0f32; rows * kv_dim],
            v_bhsd: vec![0.0f32; rows * kv_dim],
            attn_bhsd: vec![0.0f32; rows * d_model],
            lse: vec![0.0f32; batch * config.num_heads * seq_len],
            attn_merged: vec![0.0f32; rows * d_model],
            h_mid: vec![0.0f32; rows * d_model],
            xn2: vec![0.0f32; rows * d_model],
            rstd2: vec![0.0f32; rows],
            gate: vec![0.0f32; rows * hidden_dim],
            up: vec![0.0f32; rows * hidden_dim],
            swiglu_out: vec![0.0f32; rows * hidden_dim],
        }
    }
}

struct TrainableFwdTmp {
    q_bshd: Vec<f32>,
    k_bshd: Vec<f32>,
    v_bshd: Vec<f32>,
}

impl TrainableFwdTmp {
    fn new(config: &CausalLMConfig, batch: usize, seq_len: usize) -> Self {
        let rows = batch * seq_len;
        let kv_dim = config.num_kv_heads * config.effective_head_dim();
        Self {
            q_bshd: vec![0.0f32; rows * config.d_model],
            k_bshd: vec![0.0f32; rows * kv_dim],
            v_bshd: vec![0.0f32; rows * kv_dim],
        }
    }
}

struct TrainableCpuWorkspace {
    layer_x_in: Vec<Vec<f32>>,
    acts: Vec<TrainableBlockActs>,
    fwd_tmp: TrainableFwdTmp,
    x_after_layers: Vec<f32>,
    final_norm_out: Vec<f32>,
    final_rstd: Vec<f32>,
    d_h: Vec<f32>,
    d_norm_tmp: Vec<f32>,
    d_norm_dx: Vec<f32>,
    d_attn_merged: Vec<f32>,
    d_attn_bhsd: Vec<f32>,
    d_q_bhsd: Vec<f32>,
    d_k_bhsd: Vec<f32>,
    d_v_bhsd: Vec<f32>,
    d_swiglu_out: Vec<f32>,
    d_gate: Vec<f32>,
    d_up: Vec<f32>,
    ffn_tmp: Vec<f32>,
    dgamma_accum: Vec<f64>,
    recompute_sink: Vec<f32>,
}

impl TrainableCpuWorkspace {
    fn new(config: &CausalLMConfig, batch: usize, seq_len: usize, checkpoint: bool) -> Self {
        let rows = batch * seq_len;
        let d_model = config.d_model;
        let kv_dim = config.num_kv_heads * config.effective_head_dim();
        let hidden_dim = config.ffn_hidden_dim;
        let num_layers = config.num_layers;
        let act_count = if checkpoint { 1 } else { num_layers };
        Self {
            layer_x_in: (0..num_layers)
                .map(|_| vec![0.0f32; rows * d_model])
                .collect(),
            acts: (0..act_count)
                .map(|_| TrainableBlockActs::new(config, batch, seq_len))
                .collect(),
            fwd_tmp: TrainableFwdTmp::new(config, batch, seq_len),
            x_after_layers: vec![0.0f32; rows * d_model],
            final_norm_out: vec![0.0f32; rows * d_model],
            final_rstd: vec![0.0f32; rows],
            d_h: vec![0.0f32; rows * d_model],
            d_norm_tmp: vec![0.0f32; rows * d_model],
            d_norm_dx: vec![0.0f32; rows * d_model],
            d_attn_merged: vec![0.0f32; rows * d_model],
            d_attn_bhsd: vec![0.0f32; rows * d_model],
            d_q_bhsd: vec![0.0f32; rows * d_model],
            d_k_bhsd: vec![0.0f32; rows * kv_dim],
            d_v_bhsd: vec![0.0f32; rows * kv_dim],
            d_swiglu_out: vec![0.0f32; rows * hidden_dim],
            d_gate: vec![0.0f32; rows * hidden_dim],
            d_up: vec![0.0f32; rows * hidden_dim],
            ffn_tmp: vec![0.0f32; rows * hidden_dim],
            dgamma_accum: vec![0.0f64; d_model],
            recompute_sink: vec![0.0f32; rows * d_model],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trainable_forward_block_cpu(
    block: &CausalLMBlock,
    config: &CausalLMConfig,
    x_in: &[f32],
    x_out: &mut [f32],
    acts: &mut TrainableBlockActs,
    tmp: &mut TrainableFwdTmp,
    batch: usize,
    seq_len: usize,
) -> OchreResult<()> {
    let rows = batch * seq_len;
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let kv_dim = num_kv_heads * head_dim;
    let hidden_dim = config.ffn_hidden_dim;

    rmsnorm_fwd_with_rstd_into_cpu(
        x_in,
        &block.attn_norm.gamma.data,
        rows,
        d_model,
        block.attn_norm.eps,
        &mut acts.xn1,
        &mut acts.rstd1,
    );
    sgemm(
        rows,
        d_model,
        d_model,
        &acts.xn1,
        &block.attn.q_proj.weight.data,
        &mut tmp.q_bshd,
        false,
        true,
        1.0,
        0.0,
    )?;
    sgemm(
        rows,
        kv_dim,
        d_model,
        &acts.xn1,
        &block.attn.k_proj.weight.data,
        &mut tmp.k_bshd,
        false,
        true,
        1.0,
        0.0,
    )?;
    sgemm(
        rows,
        kv_dim,
        d_model,
        &acts.xn1,
        &block.attn.v_proj.weight.data,
        &mut tmp.v_bshd,
        false,
        true,
        1.0,
        0.0,
    )?;

    transpose_bshd_to_bhsd_into(
        &tmp.q_bshd,
        &mut acts.q_bhsd,
        batch,
        seq_len,
        num_heads,
        head_dim,
    );
    transpose_bshd_to_bhsd_into(
        &tmp.k_bshd,
        &mut acts.k_bhsd,
        batch,
        seq_len,
        num_kv_heads,
        head_dim,
    );
    transpose_bshd_to_bhsd_into(
        &tmp.v_bshd,
        &mut acts.v_bhsd,
        batch,
        seq_len,
        num_kv_heads,
        head_dim,
    );

    if let Some(ref rope) = block.attn.rope {
        rope.apply_inplace(&mut acts.q_bhsd, batch, num_heads, seq_len, 0)?;
        rope.apply_inplace(&mut acts.k_bhsd, batch, num_kv_heads, seq_len, 0)?;
    }

    flash_attention_forward_strided_into(
        &acts.q_bhsd,
        &acts.k_bhsd,
        &acts.v_bhsd,
        batch,
        num_heads,
        num_kv_heads,
        seq_len,
        seq_len,
        seq_len,
        head_dim,
        true,
        0,
        &mut acts.attn_bhsd,
        Some(&mut acts.lse),
    )?;
    transpose_bhsd_to_bshd_into(
        &acts.attn_bhsd,
        &mut acts.attn_merged,
        batch,
        num_heads,
        seq_len,
        head_dim,
    );

    sgemm(
        rows,
        d_model,
        d_model,
        &acts.attn_merged,
        &block.attn.o_proj.weight.data,
        &mut acts.h_mid,
        false,
        true,
        1.0,
        0.0,
    )?;
    for (hm, &xi) in acts.h_mid.iter_mut().zip(x_in.iter()) {
        *hm += xi;
    }

    rmsnorm_fwd_with_rstd_into_cpu(
        &acts.h_mid,
        &block.ffn_norm.gamma.data,
        rows,
        d_model,
        block.ffn_norm.eps,
        &mut acts.xn2,
        &mut acts.rstd2,
    );
    sgemm(
        rows,
        hidden_dim,
        d_model,
        &acts.xn2,
        &block.ffn.w_gate.weight.data,
        &mut acts.gate,
        false,
        true,
        1.0,
        0.0,
    )?;
    sgemm(
        rows,
        hidden_dim,
        d_model,
        &acts.xn2,
        &block.ffn.w_up.weight.data,
        &mut acts.up,
        false,
        true,
        1.0,
        0.0,
    )?;

    simd_silu_fwd_into(&acts.gate, &mut acts.swiglu_out);
    for (sg, &uv) in acts.swiglu_out.iter_mut().zip(acts.up.iter()) {
        *sg *= uv;
    }

    sgemm(
        rows,
        d_model,
        hidden_dim,
        &acts.swiglu_out,
        &block.ffn.w_down.weight.data,
        x_out,
        false,
        true,
        1.0,
        0.0,
    )?;
    for (xo, &hm) in x_out.iter_mut().zip(acts.h_mid.iter()) {
        *xo += hm;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn trainable_backward_block_cpu(
    block: &CausalLMBlock,
    config: &CausalLMConfig,
    layer_idx: usize,
    x_in: &[f32],
    acts: &TrainableBlockActs,
    ws: &mut TrainableCpuWorkspace,
    tmp: &mut TrainableFwdTmp,
    grads: &mut [Vec<f32>],
    batch: usize,
    seq_len: usize,
) -> OchreResult<()> {
    let rows = batch * seq_len;
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let kv_dim = num_kv_heads * head_dim;
    let hidden_dim = config.ffn_hidden_dim;

    let base = 1 + 9 * layer_idx;
    let (an_g_idx, wq_idx, wk_idx, wv_idx, wo_idx, fn_g_idx, wg_idx, wu_idx, wd_idx) = (
        base,
        base + 1,
        base + 2,
        base + 3,
        base + 4,
        base + 5,
        base + 6,
        base + 7,
        base + 8,
    );

    sgemm(
        d_model,
        hidden_dim,
        rows,
        &ws.d_h,
        &acts.swiglu_out,
        &mut grads[wd_idx],
        true,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        rows,
        hidden_dim,
        d_model,
        &ws.d_h,
        &block.ffn.w_down.weight.data,
        &mut ws.d_swiglu_out,
        false,
        false,
        1.0,
        0.0,
    )?;

    simd_silu_fwd_into(&acts.gate, &mut ws.d_up);
    for (du, &dy) in ws.d_up.iter_mut().zip(ws.d_swiglu_out.iter()) {
        *du *= dy;
    }
    for (ft, (&dy, &uv)) in ws
        .ffn_tmp
        .iter_mut()
        .zip(ws.d_swiglu_out.iter().zip(acts.up.iter()))
    {
        *ft = dy * uv;
    }
    simd_silu_bwd_into(&ws.ffn_tmp, &acts.gate, &mut ws.d_gate);

    sgemm(
        hidden_dim,
        d_model,
        rows,
        &ws.d_gate,
        &acts.xn2,
        &mut grads[wg_idx],
        true,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        hidden_dim,
        d_model,
        rows,
        &ws.d_up,
        &acts.xn2,
        &mut grads[wu_idx],
        true,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        rows,
        d_model,
        hidden_dim,
        &ws.d_gate,
        &block.ffn.w_gate.weight.data,
        &mut ws.d_norm_tmp,
        false,
        false,
        1.0,
        0.0,
    )?;
    sgemm(
        rows,
        d_model,
        hidden_dim,
        &ws.d_up,
        &block.ffn.w_up.weight.data,
        &mut ws.d_norm_tmp,
        false,
        false,
        1.0,
        1.0,
    )?;

    rmsnorm_bwd_into_cpu(
        &ws.d_norm_tmp,
        &acts.h_mid,
        &block.ffn_norm.gamma.data,
        &acts.rstd2,
        rows,
        d_model,
        &mut ws.d_norm_dx,
        &mut grads[fn_g_idx],
        &mut ws.dgamma_accum,
        true,
    );
    for (dhv, &dxv) in ws.d_h.iter_mut().zip(ws.d_norm_dx.iter()) {
        *dhv += dxv;
    }

    sgemm(
        d_model,
        d_model,
        rows,
        &ws.d_h,
        &acts.attn_merged,
        &mut grads[wo_idx],
        true,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        rows,
        d_model,
        d_model,
        &ws.d_h,
        &block.attn.o_proj.weight.data,
        &mut ws.d_attn_merged,
        false,
        false,
        1.0,
        0.0,
    )?;

    transpose_bshd_to_bhsd_into(
        &ws.d_attn_merged,
        &mut ws.d_attn_bhsd,
        batch,
        seq_len,
        num_heads,
        head_dim,
    );
    flash_attention_backward_into(
        &ws.d_attn_bhsd,
        &acts.q_bhsd,
        &acts.k_bhsd,
        &acts.v_bhsd,
        &acts.attn_bhsd,
        &acts.lse,
        batch,
        num_heads,
        num_kv_heads,
        seq_len,
        seq_len,
        head_dim,
        true,
        0,
        &mut ws.d_q_bhsd,
        &mut ws.d_k_bhsd,
        &mut ws.d_v_bhsd,
    )?;

    if let Some(ref rope) = block.attn.rope {
        rope.apply_backward_inplace(&mut ws.d_q_bhsd, batch, num_heads, seq_len, 0)?;
        rope.apply_backward_inplace(&mut ws.d_k_bhsd, batch, num_kv_heads, seq_len, 0)?;
    }

    transpose_bhsd_to_bshd_into(
        &ws.d_q_bhsd,
        &mut tmp.q_bshd,
        batch,
        num_heads,
        seq_len,
        head_dim,
    );
    transpose_bhsd_to_bshd_into(
        &ws.d_k_bhsd,
        &mut tmp.k_bshd,
        batch,
        num_kv_heads,
        seq_len,
        head_dim,
    );
    transpose_bhsd_to_bshd_into(
        &ws.d_v_bhsd,
        &mut tmp.v_bshd,
        batch,
        num_kv_heads,
        seq_len,
        head_dim,
    );

    sgemm(
        d_model,
        d_model,
        rows,
        &tmp.q_bshd,
        &acts.xn1,
        &mut grads[wq_idx],
        true,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        kv_dim,
        d_model,
        rows,
        &tmp.k_bshd,
        &acts.xn1,
        &mut grads[wk_idx],
        true,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        kv_dim,
        d_model,
        rows,
        &tmp.v_bshd,
        &acts.xn1,
        &mut grads[wv_idx],
        true,
        false,
        1.0,
        1.0,
    )?;

    sgemm(
        rows,
        d_model,
        d_model,
        &tmp.q_bshd,
        &block.attn.q_proj.weight.data,
        &mut ws.d_norm_tmp,
        false,
        false,
        1.0,
        0.0,
    )?;
    sgemm(
        rows,
        d_model,
        kv_dim,
        &tmp.k_bshd,
        &block.attn.k_proj.weight.data,
        &mut ws.d_norm_tmp,
        false,
        false,
        1.0,
        1.0,
    )?;
    sgemm(
        rows,
        d_model,
        kv_dim,
        &tmp.v_bshd,
        &block.attn.v_proj.weight.data,
        &mut ws.d_norm_tmp,
        false,
        false,
        1.0,
        1.0,
    )?;

    rmsnorm_bwd_into_cpu(
        &ws.d_norm_tmp,
        x_in,
        &block.attn_norm.gamma.data,
        &acts.rstd1,
        rows,
        d_model,
        &mut ws.d_norm_dx,
        &mut grads[an_g_idx],
        &mut ws.dgamma_accum,
        true,
    );
    for (dhv, &dxv) in ws.d_h.iter_mut().zip(ws.d_norm_dx.iter()) {
        *dhv += dxv;
    }
    Ok(())
}

impl TrainableCausalWeights {
    #[allow(clippy::too_many_arguments)]
    fn compute_micro_batch_grads_cpu(
        &self,
        config: &CausalLMConfig,
        chunked_ce: &ChunkedLinearCrossEntropy,
        micro_ids: &[usize],
        micro_targets: &[usize],
        micro_batch: usize,
        seq_len: usize,
        checkpoint: bool,
        loss_scale: f32,
        ws: &mut TrainableCpuWorkspace,
        grads: &mut [Vec<f32>],
    ) -> OchreResult<f32> {
        let rows = micro_batch * seq_len;
        let d_model = config.d_model;
        let vocab_size = config.vocab_size;
        let num_layers = self.layers.len();
        let final_norm_g_idx = 1 + 9 * num_layers;
        let lm_head_w_idx = final_norm_g_idx + 1;

        self.tok_embeddings
            .forward_raw(micro_ids, &mut ws.layer_x_in[0])?;

        for l in 0..num_layers {
            let act_idx = if checkpoint { 0 } else { l };
            let (x_in_slice, x_out_slice): (&[f32], &mut [f32]) = if l + 1 < num_layers {
                let (left, right) = ws.layer_x_in.split_at_mut(l + 1);
                (&left[l], &mut right[0])
            } else {
                (&ws.layer_x_in[l], &mut ws.x_after_layers)
            };
            trainable_forward_block_cpu(
                &self.layers[l],
                config,
                x_in_slice,
                x_out_slice,
                &mut ws.acts[act_idx],
                &mut ws.fwd_tmp,
                micro_batch,
                seq_len,
            )?;
        }

        rmsnorm_fwd_with_rstd_into_cpu(
            &ws.x_after_layers,
            &self.final_norm.gamma.data,
            rows,
            d_model,
            self.final_norm.eps,
            &mut ws.final_norm_out,
            &mut ws.final_rstd,
        );

        let head_w = if config.tie_word_embeddings {
            &self.tok_embeddings.weight.data
        } else {
            &self.lm_head.weight.data
        };
        let dw_idx = if config.tie_word_embeddings {
            0
        } else {
            lm_head_w_idx
        };
        let loss = chunked_ce.forward_backward_f32(
            &ws.final_norm_out,
            head_w,
            micro_targets,
            rows,
            d_model,
            vocab_size,
            &mut ws.d_norm_tmp,
            Some(&mut grads[dw_idx]),
            loss_scale,
        )?;

        rmsnorm_bwd_into_cpu(
            &ws.d_norm_tmp,
            &ws.x_after_layers,
            &self.final_norm.gamma.data,
            &ws.final_rstd,
            rows,
            d_model,
            &mut ws.d_h,
            &mut grads[final_norm_g_idx],
            &mut ws.dgamma_accum,
            true,
        );

        let mut tmp_bwd = TrainableFwdTmp::new(config, micro_batch, seq_len);
        for l in (0..num_layers).rev() {
            let act_idx = if checkpoint { 0 } else { l };
            if checkpoint {
                let mut sink = std::mem::take(&mut ws.recompute_sink);
                let mut local_tmp = TrainableFwdTmp {
                    q_bshd: std::mem::take(&mut ws.fwd_tmp.q_bshd),
                    k_bshd: std::mem::take(&mut ws.fwd_tmp.k_bshd),
                    v_bshd: std::mem::take(&mut ws.fwd_tmp.v_bshd),
                };
                let res = trainable_forward_block_cpu(
                    &self.layers[l],
                    config,
                    &ws.layer_x_in[l],
                    &mut sink,
                    &mut ws.acts[0],
                    &mut local_tmp,
                    micro_batch,
                    seq_len,
                );
                ws.recompute_sink = sink;
                ws.fwd_tmp.q_bshd = local_tmp.q_bshd;
                ws.fwd_tmp.k_bshd = local_tmp.k_bshd;
                ws.fwd_tmp.v_bshd = local_tmp.v_bshd;
                res?;
            }
            let x_in = std::mem::take(&mut ws.layer_x_in[l]);
            let acts = std::mem::take(&mut ws.acts);
            let res = trainable_backward_block_cpu(
                &self.layers[l],
                config,
                l,
                &x_in,
                &acts[act_idx],
                ws,
                &mut tmp_bwd,
                grads,
                micro_batch,
                seq_len,
            );
            ws.layer_x_in[l] = x_in;
            ws.acts = acts;
            res?;
        }

        // Accumulate into grads[0] (do NOT zero grads[0] here: preserves grad_accum and tie_word_embeddings).
        self.tok_embeddings
            .backward_raw(micro_ids, &ws.d_h, &mut grads[0])?;

        Ok(loss)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_grad_accum_cpu(
        &self,
        config: &CausalLMConfig,
        chunked_ce: &ChunkedLinearCrossEntropy,
        input_ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        step: usize,
        grad_accum_steps: usize,
        checkpoint: bool,
        scaler_scale: f32,
        ws: &mut TrainableCpuWorkspace,
        grads: &mut [Vec<f32>],
    ) -> OchreResult<f32> {
        for g in grads.iter_mut() {
            g.fill(0.0);
        }
        let micro_scale = scaler_scale / (grad_accum_steps as f32);
        let mut loss_acc = 0.0f64;
        for micro_step in 0..grad_accum_steps {
            let (m_ids, m_tgts, m_batch) = select_micro_batch(
                input_ids,
                targets,
                batch,
                seq_len,
                grad_accum_steps,
                step,
                micro_step,
            );
            let micro_loss = self.compute_micro_batch_grads_cpu(
                config,
                chunked_ce,
                m_ids,
                m_tgts,
                m_batch,
                seq_len,
                checkpoint,
                micro_scale,
                ws,
                grads,
            )?;
            loss_acc += micro_loss as f64;
        }
        Ok((loss_acc / (grad_accum_steps as f64)) as f32)
    }

    fn alloc_grad_and_opt_state(&self, dtype: DType) -> TrainableGradOptState {
        let params = self.parameters();
        let n_params = params.len();
        let mut grads = Vec::with_capacity(n_params);
        let mut opt_m = Vec::with_capacity(n_params);
        let mut opt_v = Vec::with_capacity(n_params);
        let mut master_weights = Vec::with_capacity(n_params);
        for p in params {
            let len = p.data.len();
            grads.push(vec![0.0f32; len]);
            opt_m.push(vec![0.0f32; len]);
            opt_v.push(vec![0.0f32; len]);
            master_weights.push(if dtype != DType::F32 {
                Some(p.data.clone())
            } else {
                None
            });
        }
        TrainableGradOptState {
            grads,
            opt_m,
            opt_v,
            master_weights,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_adamw_update_cpu(
        &mut self,
        config: &CausalLMConfig,
        grads: &[Vec<f32>],
        opt_m: &mut [Vec<f32>],
        opt_v: &mut [Vec<f32>],
        master_weights: &mut [Option<Vec<f32>>],
        step_lr: f32,
        weight_decay: f32,
        opt_step: usize,
    ) {
        let dtype = config.dtype;
        {
            let mut params_mut = self.parameters_mut();
            for (i, p) in params_mut.iter_mut().enumerate() {
                if let Some(ref mut mw) = master_weights[i] {
                    simd_adamw_step_f32(
                        mw,
                        &grads[i],
                        &mut opt_m[i],
                        &mut opt_v[i],
                        step_lr,
                        0.9,
                        0.999,
                        1e-8,
                        weight_decay,
                        opt_step,
                    );
                    let q = TensorStorage::from_f32_slice(mw, dtype).to_f32_vec();
                    p.data.copy_from_slice(&q);
                } else {
                    simd_adamw_step_f32(
                        &mut p.data,
                        &grads[i],
                        &mut opt_m[i],
                        &mut opt_v[i],
                        step_lr,
                        0.9,
                        0.999,
                        1e-8,
                        weight_decay,
                        opt_step,
                    );
                }
            }
        }
        if config.tie_word_embeddings {
            self.lm_head
                .weight
                .data
                .copy_from_slice(&self.tok_embeddings.weight.data);
        }
    }

    fn apply_adamw8bit_update_cpu(
        &mut self,
        config: &CausalLMConfig,
        grads: &[Vec<f32>],
        opt8: &mut crate::nn::optim::AdamW8bit,
        master_weights: &mut [Option<Vec<f32>>],
        step_lr: f32,
    ) -> OchreResult<()> {
        let dtype = config.dtype;
        opt8.set_lr(step_lr);
        {
            let mut params_mut = self.parameters_mut();
            let grad_slices: Vec<&[f32]> = grads.iter().map(Vec::as_slice).collect();
            let mut param_slices: Vec<&mut [f32]> = params_mut
                .iter_mut()
                .zip(master_weights.iter_mut())
                .map(|(p, mw)| {
                    if let Some(m) = mw.as_mut() {
                        m.as_mut_slice()
                    } else {
                        p.data.as_mut_slice()
                    }
                })
                .collect();
            opt8.step_slices(&mut param_slices, &grad_slices)?;
            for (p, mw) in params_mut.iter_mut().zip(master_weights.iter()) {
                if let Some(m) = mw {
                    let q = TensorStorage::from_f32_slice(m, dtype).to_f32_vec();
                    p.data.copy_from_slice(&q);
                }
            }
        }
        if config.tie_word_embeddings {
            self.lm_head
                .weight
                .data
                .copy_from_slice(&self.tok_embeddings.weight.data);
        }
        Ok(())
    }

    fn train_steps_cpu(
        &mut self,
        config: &CausalLMConfig,
        mut source: LmBatchSource<'_>,
        opts: &TrainStepsOptions,
    ) -> OchreResult<Vec<f32>> {
        let (batch, seq_len) = source.dims();
        let micro_batch = if batch.is_multiple_of(opts.grad_accum_steps) {
            batch / opts.grad_accum_steps
        } else {
            1
        };
        let (mut grads, mut opt_m, mut opt_v, mut master_weights, mut opt8) = if opts.optimizer_8bit
        {
            let params = self.parameters();
            let g = params.iter().map(|p| vec![0.0f32; p.data.len()]).collect();
            let mw = params
                .iter()
                .map(|p| {
                    if config.dtype != DType::F32 {
                        Some(p.data.clone())
                    } else {
                        None
                    }
                })
                .collect();
            let o8 = crate::nn::optim::AdamW8bit::with_lr(opts.lr, opts.weight_decay)?;
            (g, Vec::new(), Vec::new(), mw, Some(o8))
        } else {
            let st = self.alloc_grad_and_opt_state(config.dtype);
            (st.grads, st.opt_m, st.opt_v, st.master_weights, None)
        };
        let mut ws = TrainableCpuWorkspace::new(config, micro_batch, seq_len, opts.checkpoint);
        let chunked_ce = ChunkedLinearCrossEntropy::new(opts.chunk_tokens, 0.0, None)?;
        let mut loss_scaler = if opts.use_loss_scaler {
            DynamicLossScaler::default_enabled()
        } else {
            DynamicLossScaler::disabled()
        };
        let mut opt_step = 0usize;
        let mut loss_history = Vec::with_capacity(opts.steps);

        for step in 0..opts.steps {
            let owned_batch;
            let (step_ids, step_tgts, step_batch): (&[usize], &[usize], usize) = match &mut source {
                LmBatchSource::Fixed {
                    input_ids,
                    targets,
                    batch,
                    ..
                } => (*input_ids, *targets, *batch),
                LmBatchSource::Dataset(ds) => {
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
            let step_lr =
                compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
            let step_loss = self.compute_grad_accum_cpu(
                config,
                &chunked_ce,
                step_ids,
                step_tgts,
                step_batch,
                seq_len,
                step,
                opts.grad_accum_steps,
                opts.checkpoint,
                loss_scaler.current_scale(),
                &mut ws,
                &mut grads,
            )?;
            loss_history.push(step_loss);

            let all_finite = loss_scaler.unscale_and_check_vecs(&mut grads);
            loss_scaler.update(!all_finite);
            if !all_finite {
                continue;
            }
            if let Some(max_norm) = opts.grad_clip {
                clip_grad_vecs_inplace(&mut grads, max_norm);
            }
            opt_step += 1;
            if let Some(ref mut o8) = opt8 {
                self.apply_adamw8bit_update_cpu(config, &grads, o8, &mut master_weights, step_lr)?;
            } else {
                self.apply_adamw_update_cpu(
                    config,
                    &grads,
                    &mut opt_m,
                    &mut opt_v,
                    &mut master_weights,
                    step_lr,
                    opts.weight_decay,
                    opt_step,
                );
            }
        }

        Ok(loss_history)
    }

    #[allow(clippy::too_many_arguments)]
    fn train_steps_ddp(
        &mut self,
        config: &CausalLMConfig,
        gpu_ids: &[usize],
        input_ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        opts: &TrainStepsOptions,
    ) -> OchreResult<Vec<f32>> {
        let nranks = gpu_ids.len();
        let rank_batch = if batch.is_multiple_of(nranks) {
            batch / nranks
        } else {
            1
        };
        let micro_batch = if rank_batch.is_multiple_of(opts.grad_accum_steps) {
            rank_batch / opts.grad_accum_steps
        } else {
            1
        };

        let (base_grads, mut opt_m, mut opt_v, mut master_weights, mut opt8, mut zero2) =
            if opts.zero_stage == 2 {
                let params = self.parameters();
                let lens: Vec<usize> = params.iter().map(|p| p.data.len()).collect();
                let init_slices: Vec<&[f32]> = params.iter().map(|p| p.data.as_slice()).collect();
                let g: Vec<Vec<f32>> = lens.iter().map(|&l| vec![0.0f32; l]).collect();
                let z2 = crate::nn::distributed::Zero2OptimizerState::new(
                    &lens,
                    nranks,
                    opts.optimizer_8bit,
                    config.dtype != DType::F32,
                    Some(&init_slices),
                    opts.lr,
                    opts.weight_decay,
                )?;
                (g, Vec::new(), Vec::new(), Vec::new(), None, Some(z2))
            } else if opts.optimizer_8bit {
                let params = self.parameters();
                let g = params.iter().map(|p| vec![0.0f32; p.data.len()]).collect();
                let mw = params
                    .iter()
                    .map(|p| {
                        if config.dtype != DType::F32 {
                            Some(p.data.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                let o8 = crate::nn::optim::AdamW8bit::with_lr(opts.lr, opts.weight_decay)?;
                (g, Vec::new(), Vec::new(), mw, Some(o8), None)
            } else {
                let st = self.alloc_grad_and_opt_state(config.dtype);
                (st.grads, st.opt_m, st.opt_v, st.master_weights, None, None)
            };
        let mut per_rank_grads: Vec<Vec<Vec<f32>>> = vec![base_grads; nranks];
        let mut rank_workspaces: Vec<TrainableCpuWorkspace> = (0..nranks)
            .map(|_| TrainableCpuWorkspace::new(config, micro_batch, seq_len, opts.checkpoint))
            .collect();
        let chunked_ce = ChunkedLinearCrossEntropy::new(opts.chunk_tokens, 0.0, None)?;
        let mut loss_scaler = if opts.use_loss_scaler {
            DynamicLossScaler::default_enabled()
        } else {
            DynamicLossScaler::disabled()
        };
        let mut opt_step = 0usize;
        let mut loss_history = Vec::with_capacity(opts.steps);

        for step in 0..opts.steps {
            let step_lr =
                compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
            let scaler_scale = loss_scaler.current_scale();
            let mut rank_losses = vec![0.0f32; nranks];

            let results: Vec<OchreResult<()>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(nranks);
                for (rank_idx, ((ws, grads), loss_slot)) in rank_workspaces
                    .iter_mut()
                    .zip(per_rank_grads.iter_mut())
                    .zip(rank_losses.iter_mut())
                    .enumerate()
                {
                    let self_ref = &*self;
                    let ce_ref = &chunked_ce;
                    handles.push(s.spawn(move || -> OchreResult<()> {
                        let (r_ids, r_tgts, r_batch) = select_micro_batch(
                            input_ids, targets, batch, seq_len, nranks, step, rank_idx,
                        );
                        *loss_slot = self_ref.compute_grad_accum_cpu(
                            config,
                            ce_ref,
                            r_ids,
                            r_tgts,
                            r_batch,
                            seq_len,
                            step,
                            opts.grad_accum_steps,
                            opts.checkpoint,
                            scaler_scale,
                            ws,
                            grads,
                        )?;
                        Ok(())
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(OchreError::General(
                                "Multi-GPU DDP worker thread panicked ( >_< )".into(),
                            ))
                        })
                    })
                    .collect()
            });
            for res in results {
                res?;
            }

            let step_loss =
                (rank_losses.iter().map(|&v| v as f64).sum::<f64>() / (nranks as f64)) as f32;
            loss_history.push(step_loss);

            #[cfg(feature = "cuda-dynamic")]
            let usable_ids: &[usize] = if gpu_ids
                .iter()
                .all(|&id| cuda_nn::with_vram_session(id, |_| Ok(())).is_some())
            {
                gpu_ids
            } else {
                &[]
            };
            #[cfg(not(feature = "cuda-dynamic"))]
            let usable_ids: &[usize] = &[];

            if let Some(ref mut z2) = zero2 {
                let dtype = config.dtype;
                {
                    let mut params_mut = self.parameters_mut();
                    let mut p_slices: Vec<&mut [f32]> = params_mut
                        .iter_mut()
                        .map(|p| p.data.as_mut_slice())
                        .collect();
                    let applied = z2.step(
                        &mut p_slices,
                        &per_rank_grads,
                        usable_ids,
                        step_lr,
                        opts.weight_decay,
                        opts.grad_clip,
                        &mut loss_scaler,
                    )?;
                    if applied && dtype != DType::F32 {
                        for p in params_mut.iter_mut() {
                            let q = TensorStorage::from_f32_slice(&p.data, dtype).to_f32_vec();
                            p.data.copy_from_slice(&q);
                        }
                    }
                }
                if config.tie_word_embeddings {
                    self.lm_head
                        .weight
                        .data
                        .copy_from_slice(&self.tok_embeddings.weight.data);
                }
                continue;
            }

            #[cfg(feature = "cuda-dynamic")]
            {
                let _ = nccl::all_reduce_grad_vecs(&mut per_rank_grads, usable_ids, true)?;
            }
            #[cfg(not(feature = "cuda-dynamic"))]
            {
                let n_vecs = per_rank_grads[0].len();
                let inv = 1.0f64 / (nranks as f64);
                for v_idx in 0..n_vecs {
                    let len = per_rank_grads[0][v_idx].len();
                    for e_idx in 0..len {
                        let mut sum = 0.0f64;
                        for rank in &per_rank_grads {
                            sum += rank[v_idx][e_idx] as f64;
                        }
                        per_rank_grads[0][v_idx][e_idx] = (sum * inv) as f32;
                    }
                }
            }

            let all_finite = loss_scaler.unscale_and_check_vecs(&mut per_rank_grads[0]);
            loss_scaler.update(!all_finite);
            if !all_finite {
                continue;
            }
            if let Some(max_norm) = opts.grad_clip {
                clip_grad_vecs_inplace(&mut per_rank_grads[0], max_norm);
            }
            opt_step += 1;
            if let Some(ref mut o8) = opt8 {
                self.apply_adamw8bit_update_cpu(
                    config,
                    &per_rank_grads[0],
                    o8,
                    &mut master_weights,
                    step_lr,
                )?;
            } else {
                self.apply_adamw_update_cpu(
                    config,
                    &per_rank_grads[0],
                    &mut opt_m,
                    &mut opt_v,
                    &mut master_weights,
                    step_lr,
                    opts.weight_decay,
                    opt_step,
                );
            }
        }

        Ok(loss_history)
    }

    #[cfg(feature = "cuda-dynamic")]
    #[allow(clippy::too_many_arguments)]
    fn train_steps_cuda_vram(
        &mut self,
        config: &CausalLMConfig,
        gpu_id: usize,
        mut source: LmBatchSource<'_>,
        opts: &TrainStepsOptions,
    ) -> Option<OchreResult<Vec<f32>>> {
        let (batch, seq_len) = source.dims();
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
        let kv_dim = num_kv_heads * head_dim;
        let hidden_dim = config.ffn_hidden_dim;
        let vocab_size = config.vocab_size;
        let num_layers = self.layers.len();
        let dtype = config.dtype;
        let c_max = opts.chunk_tokens.min(rows).max(1);
        let opt_cache = self.opt_cache.clone();

        cuda_nn::with_vram_session(gpu_id, |sess| {
            struct CudaLayerActs {
                xn1: CudaDeviceBuf,
                rstd1: CudaDeviceBuf,
                q_bhsd: CudaDeviceBuf,
                k_bhsd: CudaDeviceBuf,
                v_bhsd: CudaDeviceBuf,
                attn_bhsd: CudaDeviceBuf,
                lse: CudaDeviceBuf,
                attn_merged: CudaDeviceBuf,
                h_mid: CudaDeviceBuf,
                xn2: CudaDeviceBuf,
                rstd2: CudaDeviceBuf,
                gate: CudaDeviceBuf,
                up: CudaDeviceBuf,
                swiglu_out: CudaDeviceBuf,
            }

            let d_micro_ids = sess.alloc_u64(rows)?;
            let d_micro_targets = sess.alloc_u64(rows)?;

            let mut d_rope_tables: Vec<Option<(CudaDeviceBuf, CudaDeviceBuf)>> =
                Vec::with_capacity(num_layers);
            for layer in &self.layers {
                if let Some(ref rope) = layer.attn.rope {
                    d_rope_tables.push(Some((
                        sess.upload_f32(&rope.cos_table)?,
                        sess.upload_f32(&rope.sin_table)?,
                    )));
                } else {
                    d_rope_tables.push(None);
                }
            }

            let params_host = self.parameters();
            let n_params = params_host.len();
            let mut param_lens = Vec::with_capacity(n_params);
            let mut param_shapes = Vec::with_capacity(n_params);
            let mut d_params = Vec::with_capacity(n_params);
            let mut d_grads = Vec::with_capacity(n_params);
            for p in params_host {
                let len = p.data.len();
                param_lens.push(len);
                param_shapes.push(p.shape.clone());
                d_params.push(sess.upload_f32(&p.data)?);
                d_grads.push(sess.alloc_zeros_f32(len)?);
            }
            let use_bf16_weight_cache = dtype == DType::BF16 && sess.bf16_gemm_ex_ok();
            let mut d_params_bf16: Vec<Option<CudaDeviceBuf>> = Vec::with_capacity(n_params);
            for i in 0..n_params {
                if use_bf16_weight_cache && param_shapes[i].len() == 2 && param_lens[i] > 0 {
                    d_params_bf16.push(Some(sess.alloc_bytes(param_lens[i] * 2)?));
                } else {
                    d_params_bf16.push(None);
                }
            }
            let use_8bit = opts.optimizer_8bit && !opts.use_muon;
            let mut opt_state = match opt_cache.take_cuda(gpu_id, use_8bit, &param_lens) {
                Some(state) => state,
                None => CudaOptState::alloc(sess, gpu_id, use_8bit, &param_lens)?,
            };

            let mut d_layer_x_in = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                d_layer_x_in.push(sess.alloc_f32(rows * d_model)?);
            }
            let act_count = if opts.checkpoint { 1 } else { num_layers };
            let mut layer_acts = Vec::with_capacity(act_count);
            for _ in 0..act_count {
                layer_acts.push(CudaLayerActs {
                    xn1: sess.alloc_f32(rows * d_model)?,
                    rstd1: sess.alloc_f32(rows)?,
                    q_bhsd: sess.alloc_f32(rows * d_model)?,
                    k_bhsd: sess.alloc_f32(rows * kv_dim)?,
                    v_bhsd: sess.alloc_f32(rows * kv_dim)?,
                    attn_bhsd: sess.alloc_f32(rows * d_model)?,
                    lse: sess.alloc_f32(micro_batch * num_heads * seq_len)?,
                    attn_merged: sess.alloc_f32(rows * d_model)?,
                    h_mid: sess.alloc_f32(rows * d_model)?,
                    xn2: sess.alloc_f32(rows * d_model)?,
                    rstd2: sess.alloc_f32(rows)?,
                    gate: sess.alloc_f32(rows * hidden_dim)?,
                    up: sess.alloc_f32(rows * hidden_dim)?,
                    swiglu_out: sess.alloc_f32(rows * hidden_dim)?,
                });
            }

            let d_x_after_layers = sess.alloc_f32(rows * d_model)?;
            let d_recompute_sink = if opts.checkpoint {
                Some(sess.alloc_f32(rows * d_model)?)
            } else {
                None
            };
            let d_dg_tmp = if opts.grad_accum_steps > 1 {
                Some(sess.alloc_f32(d_model)?)
            } else {
                None
            };
            let d_final_norm_out = sess.alloc_f32(rows * d_model)?;
            let d_final_rstd = sess.alloc_f32(rows)?;
            let d_logits_chunk = sess.alloc_f32(c_max * vocab_size)?;
            let d_dlogits_chunk = sess.alloc_f32(c_max * vocab_size)?;
            let d_losses_chunk = sess.alloc_f32(c_max)?;
            let d_step_loss = sess.alloc_zeros_f32(1)?;
            let d_norm_sq = sess.alloc_zeros_f32(1)?;

            let d_q_bshd_tmp = sess.alloc_f32(rows * d_model)?;
            let d_k_bshd_tmp = sess.alloc_f32(rows * kv_dim)?;
            let d_v_bshd_tmp = sess.alloc_f32(rows * kv_dim)?;
            let d_h = sess.alloc_f32(rows * d_model)?;
            let d_norm_tmp = sess.alloc_f32(rows * d_model)?;
            let d_norm_dx = sess.alloc_f32(rows * d_model)?;
            let d_attn_merged = sess.alloc_f32(rows * d_model)?;
            let d_attn_bhsd = sess.alloc_f32(rows * d_model)?;
            let d_dq_bhsd = sess.alloc_f32(rows * d_model)?;
            let d_dk_bhsd = sess.alloc_f32(rows * kv_dim)?;
            let d_dv_bhsd = sess.alloc_f32(rows * kv_dim)?;
            let d_row_scratch = sess.alloc_f32(micro_batch * num_heads * seq_len)?;
            let d_swiglu_out = sess.alloc_f32(rows * hidden_dim)?;
            let d_dgate = sess.alloc_f32(rows * hidden_dim)?;
            let d_dup = sess.alloc_f32(rows * hidden_dim)?;

            let final_norm_g_idx = 1 + 9 * num_layers;
            let lm_head_w_idx = final_norm_g_idx + 1;
            let mut loss_history = Vec::with_capacity(opts.steps);
            let mut host_step_loss = [0.0f32; 1];
            let mut loss_scaler = if opts.use_loss_scaler {
                DynamicLossScaler::default_enabled()
            } else {
                DynamicLossScaler::disabled()
            };
            let mut opt_step = opt_state.opt_step;
            let mut m_ids_u64 = vec![0u64; rows];
            let mut m_tgts_u64 = vec![0u64; rows];
            let mut host_grads_scratch: Vec<Vec<f32>> = if opts.use_loss_scaler {
                param_lens.iter().map(|&l| vec![0.0f32; l]).collect()
            } else {
                Vec::new()
            };

            let run_fwd_block = |sess: &mut cuda_nn::CudaVramSession,
                                 l: usize,
                                 x_in_ptr: crate::backends::cuda::CuDevicePtr,
                                 x_out_ptr: crate::backends::cuda::CuDevicePtr,
                                 act: &CudaLayerActs|
             -> OchreResult<()> {
                let base = 1 + 9 * l;
                let (an_g_idx, wq_idx, wk_idx, wv_idx, wo_idx, fn_g_idx, wg_idx, wu_idx, wd_idx) = (
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    base + 4,
                    base + 5,
                    base + 6,
                    base + 7,
                    base + 8,
                );
                let an_eps = self.layers[l].attn_norm.eps;
                let fn_eps = self.layers[l].ffn_norm.eps;
                let sgemm_w = |sess: &mut cuda_nn::CudaVramSession<'_>,
                               m: usize,
                               n: usize,
                               k: usize,
                               d_a: u64,
                               w_idx: usize,
                               d_c: u64,
                               trans_b: bool|
                 -> OchreResult<()> {
                    if dtype == DType::BF16
                        && sess.bf16_gemm_ex_ok()
                        && let Some(ref b16) = d_params_bf16[w_idx]
                        && sess
                            .sgemm_a_f32_b_bf16_dev(
                                m,
                                n,
                                k,
                                d_a,
                                b16.ptr(),
                                d_c,
                                false,
                                trans_b,
                                1.0,
                                0.0,
                            )
                            .is_ok()
                    {
                        return Ok(());
                    }
                    sess.sgemm_dev(
                        m,
                        n,
                        k,
                        d_a,
                        d_params[w_idx].ptr(),
                        d_c,
                        false,
                        trans_b,
                        1.0,
                        0.0,
                        dtype,
                    )
                };

                sess.rmsnorm_fwd_dev(
                    x_in_ptr,
                    d_params[an_g_idx].ptr(),
                    act.xn1.ptr(),
                    act.rstd1.ptr(),
                    rows,
                    d_model,
                    an_eps,
                )?;
                sgemm_w(sess, rows, d_model, d_model, act.xn1.ptr(), wq_idx, d_q_bshd_tmp.ptr(), true)?;
                sgemm_w(sess, rows, kv_dim, d_model, act.xn1.ptr(), wk_idx, d_k_bshd_tmp.ptr(), true)?;
                sgemm_w(sess, rows, kv_dim, d_model, act.xn1.ptr(), wv_idx, d_v_bshd_tmp.ptr(), true)?;
                sess.bshd_to_bhsd_dev(
                    d_q_bshd_tmp.ptr(),
                    act.q_bhsd.ptr(),
                    micro_batch,
                    seq_len,
                    num_heads,
                    head_dim,
                )?;
                sess.bshd_to_bhsd_dev(
                    d_k_bshd_tmp.ptr(),
                    act.k_bhsd.ptr(),
                    micro_batch,
                    seq_len,
                    num_kv_heads,
                    head_dim,
                )?;
                sess.bshd_to_bhsd_dev(
                    d_v_bshd_tmp.ptr(),
                    act.v_bhsd.ptr(),
                    micro_batch,
                    seq_len,
                    num_kv_heads,
                    head_dim,
                )?;
                if let Some((d_cos, d_sin)) = &d_rope_tables[l] {
                    sess.rope(
                        act.q_bhsd.ptr(),
                        d_cos.ptr(),
                        d_sin.ptr(),
                        micro_batch,
                        num_heads,
                        seq_len,
                        head_dim,
                        0,
                        false,
                    )?;
                    sess.rope(
                        act.k_bhsd.ptr(),
                        d_cos.ptr(),
                        d_sin.ptr(),
                        micro_batch,
                        num_kv_heads,
                        seq_len,
                        head_dim,
                        0,
                        false,
                    )?;
                }
                sess.flash_sdpa_fwd(
                    act.q_bhsd.ptr(),
                    act.k_bhsd.ptr(),
                    act.v_bhsd.ptr(),
                    act.attn_bhsd.ptr(),
                    act.lse.ptr(),
                    micro_batch,
                    num_heads,
                    num_kv_heads,
                    seq_len,
                    seq_len,
                    head_dim,
                    true,
                    0,
                )?;
                sess.bhsd_to_bshd_dev(
                    act.attn_bhsd.ptr(),
                    act.attn_merged.ptr(),
                    micro_batch,
                    num_heads,
                    seq_len,
                    head_dim,
                )?;
                sgemm_w(sess, rows, d_model, d_model, act.attn_merged.ptr(), wo_idx, act.h_mid.ptr(), true)?;
                sess.add_inplace_dev_f32(act.h_mid.ptr(), x_in_ptr, rows * d_model)?;

                sess.rmsnorm_fwd_dev(
                    act.h_mid.ptr(),
                    d_params[fn_g_idx].ptr(),
                    act.xn2.ptr(),
                    act.rstd2.ptr(),
                    rows,
                    d_model,
                    fn_eps,
                )?;
                sgemm_w(sess, rows, hidden_dim, d_model, act.xn2.ptr(), wg_idx, act.gate.ptr(), true)?;
                sgemm_w(sess, rows, hidden_dim, d_model, act.xn2.ptr(), wu_idx, act.up.ptr(), true)?;
                sess.swiglu_fwd(
                    act.gate.ptr(),
                    act.up.ptr(),
                    act.swiglu_out.ptr(),
                    rows * hidden_dim,
                )?;
                sgemm_w(sess, rows, d_model, hidden_dim, act.swiglu_out.ptr(), wd_idx, x_out_ptr, true)?;
                sess.add_inplace_dev_f32(x_out_ptr, act.h_mid.ptr(), rows * d_model)
            };

            for step in 0..opts.steps {
                let step_lr =
                    compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
                let micro_scale = loss_scaler.current_scale() / (opts.grad_accum_steps as f32);

                if dtype == DType::BF16 && sess.bf16_gemm_ex_ok() {
                    for i in 0..n_params {
                        if let Some(ref b16) = d_params_bf16[i] {
                            sess.f32_to_bf16_dev(d_params[i].ptr(), b16.ptr(), param_lens[i])?;
                        }
                    }
                }

                for (dg, &len) in d_grads.iter().zip(param_lens.iter()) {
                    sess.fill_f32(dg.ptr(), 0.0, len)?;
                }
                sess.fill_f32(d_step_loss.ptr(), 0.0, 1)?;

                let owned_batch;
                let (step_ids, step_tgts, step_batch): (&[usize], &[usize], usize) =
                    match &mut source {
                        LmBatchSource::Fixed {
                            input_ids,
                            targets,
                            batch,
                            ..
                        } => (*input_ids, *targets, *batch),
                        LmBatchSource::Dataset(ds) => {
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
                    for (dst, &src) in m_ids_u64.iter_mut().zip(m_ids.iter()) {
                        *dst = src as u64;
                    }
                    for (dst, &src) in m_tgts_u64.iter_mut().zip(m_tgts.iter()) {
                        *dst = src as u64;
                    }
                    sess.htod_u64(&d_micro_ids, &m_ids_u64)?;
                    sess.htod_u64(&d_micro_targets, &m_tgts_u64)?;

                    sess.embedding_gather_dev(
                        d_params[0].ptr(),
                        d_micro_ids.ptr(),
                        d_layer_x_in[0].ptr(),
                        rows,
                        d_model,
                    )?;

                    for l in 0..num_layers {
                        let act_idx = if opts.checkpoint { 0 } else { l };
                        let x_out_ptr = if l + 1 < num_layers {
                            d_layer_x_in[l + 1].ptr()
                        } else {
                            d_x_after_layers.ptr()
                        };
                        run_fwd_block(
                            sess,
                            l,
                            d_layer_x_in[l].ptr(),
                            x_out_ptr,
                            &layer_acts[act_idx],
                        )?;
                    }

                    sess.rmsnorm_fwd_dev(
                        d_x_after_layers.ptr(),
                        d_params[final_norm_g_idx].ptr(),
                        d_final_norm_out.ptr(),
                        d_final_rstd.ptr(),
                        rows,
                        d_model,
                        self.final_norm.eps,
                    )?;

                    let head_w_idx = if config.tie_word_embeddings {
                        0
                    } else {
                        lm_head_w_idx
                    };
                    let head_w_ptr = d_params[head_w_idx].ptr();
                    let head_w_b16 = d_params_bf16[head_w_idx].as_ref().map(|b| b.ptr());
                    let dw_ptr = if config.tie_word_embeddings {
                        d_grads[0].ptr()
                    } else {
                        d_grads[lm_head_w_idx].ptr()
                    };

                    let mut start = 0usize;
                    while start < rows {
                        let c = (rows - start).min(c_max);
                        let hidden_c_ptr = d_final_norm_out.ptr_offset_f32(start * d_model);
                        let dnorm_c_ptr = d_norm_tmp.ptr_offset_f32(start * d_model);
                        let tgt_c_ptr = d_micro_targets.ptr_offset_u64(start);
                        let chunk_grad_alpha = micro_scale * (c as f32) / (rows as f32);

                        if dtype == DType::BF16
                            && sess.bf16_gemm_ex_ok()
                            && let Some(b16_ptr) = head_w_b16
                        {
                            sess.sgemm_a_f32_b_bf16_dev(
                                c,
                                vocab_size,
                                d_model,
                                hidden_c_ptr,
                                b16_ptr,
                                d_logits_chunk.ptr(),
                                false,
                                true,
                                1.0,
                                0.0,
                            )?;
                        } else {
                            sess.sgemm_dev(
                                c,
                                vocab_size,
                                d_model,
                                hidden_c_ptr,
                                head_w_ptr,
                                d_logits_chunk.ptr(),
                                false,
                                true,
                                1.0,
                                0.0,
                                dtype,
                            )?;
                        }
                        sess.cross_entropy_grad_dev_f32(
                            d_logits_chunk.ptr(),
                            tgt_c_ptr,
                            d_dlogits_chunk.ptr(),
                            d_losses_chunk.ptr(),
                            d_step_loss.ptr(),
                            c,
                            vocab_size,
                        )?;
                        if dtype == DType::BF16
                            && sess.bf16_gemm_ex_ok()
                            && let Some(b16_ptr) = head_w_b16
                        {
                            sess.sgemm_a_f32_b_bf16_dev(
                                c,
                                d_model,
                                vocab_size,
                                d_dlogits_chunk.ptr(),
                                b16_ptr,
                                dnorm_c_ptr,
                                false,
                                false,
                                chunk_grad_alpha,
                                0.0,
                            )?;
                        } else {
                            sess.sgemm_dev(
                                c,
                                d_model,
                                vocab_size,
                                d_dlogits_chunk.ptr(),
                                head_w_ptr,
                                dnorm_c_ptr,
                                false,
                                false,
                                chunk_grad_alpha,
                                0.0,
                                dtype,
                            )?;
                        }
                        sess.sgemm_dev(
                            vocab_size,
                            d_model,
                            c,
                            d_dlogits_chunk.ptr(),
                            hidden_c_ptr,
                            dw_ptr,
                            true,
                            false,
                            chunk_grad_alpha,
                            1.0,
                            dtype,
                        )?;
                        start += c;
                    }

                    let fn_dg_ptr = d_dg_tmp
                        .as_ref()
                        .map_or(d_grads[final_norm_g_idx].ptr(), |b| b.ptr());
                    sess.rmsnorm_bwd_dev(
                        d_norm_tmp.ptr(),
                        d_x_after_layers.ptr(),
                        d_params[final_norm_g_idx].ptr(),
                        d_final_rstd.ptr(),
                        d_h.ptr(),
                        fn_dg_ptr,
                        rows,
                        d_model,
                        true,
                    )?;
                    if let Some(ref tmp) = d_dg_tmp {
                        sess.add_inplace_dev_f32(
                            d_grads[final_norm_g_idx].ptr(),
                            tmp.ptr(),
                            d_model,
                        )?;
                    }

                    for l in (0..num_layers).rev() {
                        let act_idx = if opts.checkpoint { 0 } else { l };
                        if let Some(ref sink) = d_recompute_sink {
                            run_fwd_block(
                                sess,
                                l,
                                d_layer_x_in[l].ptr(),
                                sink.ptr(),
                                &layer_acts[0],
                            )?;
                        }
                        let act = &layer_acts[act_idx];
                        let base = 1 + 9 * l;
                        let (
                            an_g_idx,
                            wq_idx,
                            wk_idx,
                            wv_idx,
                            wo_idx,
                            fn_g_idx,
                            wg_idx,
                            wu_idx,
                            wd_idx,
                        ) = (
                            base,
                            base + 1,
                            base + 2,
                            base + 3,
                            base + 4,
                            base + 5,
                            base + 6,
                            base + 7,
                            base + 8,
                        );

                        let sgemm_bwd_w = |sess: &mut cuda_nn::CudaVramSession<'_>,
                                           m: usize,
                                           n: usize,
                                           k: usize,
                                           d_a: u64,
                                           w_idx: usize,
                                           d_c: u64,
                                           beta: f32|
                         -> OchreResult<()> {
                            if dtype == DType::BF16
                                && sess.bf16_gemm_ex_ok()
                                && let Some(ref b16) = d_params_bf16[w_idx]
                                && sess
                                    .sgemm_a_f32_b_bf16_dev(
                                        m,
                                        n,
                                        k,
                                        d_a,
                                        b16.ptr(),
                                        d_c,
                                        false,
                                        false,
                                        1.0,
                                        beta,
                                    )
                                    .is_ok()
                            {
                                return Ok(());
                            }
                            sess.sgemm_dev(
                                m,
                                n,
                                k,
                                d_a,
                                d_params[w_idx].ptr(),
                                d_c,
                                false,
                                false,
                                1.0,
                                beta,
                                dtype,
                            )
                        };

                        sess.sgemm_dev(
                            d_model,
                            hidden_dim,
                            rows,
                            d_h.ptr(),
                            act.swiglu_out.ptr(),
                            d_grads[wd_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sgemm_bwd_w(sess, rows, hidden_dim, d_model, d_h.ptr(), wd_idx, d_swiglu_out.ptr(), 0.0)?;
                        sess.swiglu_bwd(
                            d_swiglu_out.ptr(),
                            act.gate.ptr(),
                            act.up.ptr(),
                            d_dgate.ptr(),
                            d_dup.ptr(),
                            rows * hidden_dim,
                        )?;
                        sess.sgemm_dev(
                            hidden_dim,
                            d_model,
                            rows,
                            d_dgate.ptr(),
                            act.xn2.ptr(),
                            d_grads[wg_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sess.sgemm_dev(
                            hidden_dim,
                            d_model,
                            rows,
                            d_dup.ptr(),
                            act.xn2.ptr(),
                            d_grads[wu_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sgemm_bwd_w(sess, rows, d_model, hidden_dim, d_dgate.ptr(), wg_idx, d_norm_tmp.ptr(), 0.0)?;
                        sgemm_bwd_w(sess, rows, d_model, hidden_dim, d_dup.ptr(), wu_idx, d_norm_tmp.ptr(), 1.0)?;

                        let f_dg_ptr = d_dg_tmp
                            .as_ref()
                            .map_or(d_grads[fn_g_idx].ptr(), |b| b.ptr());
                        sess.rmsnorm_bwd_dev(
                            d_norm_tmp.ptr(),
                            act.h_mid.ptr(),
                            d_params[fn_g_idx].ptr(),
                            act.rstd2.ptr(),
                            d_norm_dx.ptr(),
                            f_dg_ptr,
                            rows,
                            d_model,
                            true,
                        )?;
                        if let Some(ref tmp) = d_dg_tmp {
                            sess.add_inplace_dev_f32(d_grads[fn_g_idx].ptr(), tmp.ptr(), d_model)?;
                        }
                        sess.add_inplace_dev_f32(d_h.ptr(), d_norm_dx.ptr(), rows * d_model)?;

                        sess.sgemm_dev(
                            d_model,
                            d_model,
                            rows,
                            d_h.ptr(),
                            act.attn_merged.ptr(),
                            d_grads[wo_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sgemm_bwd_w(sess, rows, d_model, d_model, d_h.ptr(), wo_idx, d_attn_merged.ptr(), 0.0)?;
                        sess.bshd_to_bhsd_dev(
                            d_attn_merged.ptr(),
                            d_attn_bhsd.ptr(),
                            micro_batch,
                            seq_len,
                            num_heads,
                            head_dim,
                        )?;
                        sess.flash_sdpa_bwd(
                            d_attn_bhsd.ptr(),
                            act.q_bhsd.ptr(),
                            act.k_bhsd.ptr(),
                            act.v_bhsd.ptr(),
                            act.attn_bhsd.ptr(),
                            act.lse.ptr(),
                            d_row_scratch.ptr(),
                            d_dq_bhsd.ptr(),
                            d_dk_bhsd.ptr(),
                            d_dv_bhsd.ptr(),
                            micro_batch,
                            num_heads,
                            num_kv_heads,
                            seq_len,
                            seq_len,
                            head_dim,
                            true,
                            0,
                        )?;
                        if let Some((d_cos, d_sin)) = &d_rope_tables[l] {
                            sess.rope(
                                d_dq_bhsd.ptr(),
                                d_cos.ptr(),
                                d_sin.ptr(),
                                micro_batch,
                                num_heads,
                                seq_len,
                                head_dim,
                                0,
                                true,
                            )?;
                            sess.rope(
                                d_dk_bhsd.ptr(),
                                d_cos.ptr(),
                                d_sin.ptr(),
                                micro_batch,
                                num_kv_heads,
                                seq_len,
                                head_dim,
                                0,
                                true,
                            )?;
                        }
                        sess.bhsd_to_bshd_dev(
                            d_dq_bhsd.ptr(),
                            d_q_bshd_tmp.ptr(),
                            micro_batch,
                            num_heads,
                            seq_len,
                            head_dim,
                        )?;
                        sess.bhsd_to_bshd_dev(
                            d_dk_bhsd.ptr(),
                            d_k_bshd_tmp.ptr(),
                            micro_batch,
                            num_kv_heads,
                            seq_len,
                            head_dim,
                        )?;
                        sess.bhsd_to_bshd_dev(
                            d_dv_bhsd.ptr(),
                            d_v_bshd_tmp.ptr(),
                            micro_batch,
                            num_kv_heads,
                            seq_len,
                            head_dim,
                        )?;

                        sess.sgemm_dev(
                            d_model,
                            d_model,
                            rows,
                            d_q_bshd_tmp.ptr(),
                            act.xn1.ptr(),
                            d_grads[wq_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sess.sgemm_dev(
                            kv_dim,
                            d_model,
                            rows,
                            d_k_bshd_tmp.ptr(),
                            act.xn1.ptr(),
                            d_grads[wk_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sess.sgemm_dev(
                            kv_dim,
                            d_model,
                            rows,
                            d_v_bshd_tmp.ptr(),
                            act.xn1.ptr(),
                            d_grads[wv_idx].ptr(),
                            true,
                            false,
                            1.0,
                            1.0,
                            dtype,
                        )?;
                        sgemm_bwd_w(sess, rows, d_model, d_model, d_q_bshd_tmp.ptr(), wq_idx, d_norm_tmp.ptr(), 0.0)?;
                        sgemm_bwd_w(sess, rows, d_model, kv_dim, d_k_bshd_tmp.ptr(), wk_idx, d_norm_tmp.ptr(), 1.0)?;
                        sgemm_bwd_w(sess, rows, d_model, kv_dim, d_v_bshd_tmp.ptr(), wv_idx, d_norm_tmp.ptr(), 1.0)?;

                        let a_dg_ptr = d_dg_tmp
                            .as_ref()
                            .map_or(d_grads[an_g_idx].ptr(), |b| b.ptr());
                        sess.rmsnorm_bwd_dev(
                            d_norm_tmp.ptr(),
                            d_layer_x_in[l].ptr(),
                            d_params[an_g_idx].ptr(),
                            act.rstd1.ptr(),
                            d_norm_dx.ptr(),
                            a_dg_ptr,
                            rows,
                            d_model,
                            true,
                        )?;
                        if let Some(ref tmp) = d_dg_tmp {
                            sess.add_inplace_dev_f32(d_grads[an_g_idx].ptr(), tmp.ptr(), d_model)?;
                        }
                        sess.add_inplace_dev_f32(d_h.ptr(), d_norm_dx.ptr(), rows * d_model)?;
                    }

                    sess.embedding_scatter_add_dev(
                        d_h.ptr(),
                        d_micro_ids.ptr(),
                        d_grads[0].ptr(),
                        rows,
                        d_model,
                    )?;
                }

                sess.dtoh_f32(&mut host_step_loss, &d_step_loss)?;
                loss_history.push(host_step_loss[0] / ((opts.grad_accum_steps * rows) as f32));

                if opts.use_loss_scaler {
                    for (hg, dg) in host_grads_scratch.iter_mut().zip(d_grads.iter()) {
                        sess.dtoh_f32(hg, dg)?;
                    }
                    let all_finite = loss_scaler.unscale_and_check_vecs(&mut host_grads_scratch);
                    loss_scaler.update(!all_finite);
                    if !all_finite {
                        continue;
                    }
                    for (dg, hg) in d_grads.iter().zip(host_grads_scratch.iter()) {
                        sess.htod_f32(dg, hg)?;
                    }
                }

                if let Some(max_norm) = opts.grad_clip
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

                opt_step += 1;
                if opts.use_muon {
                    let muon_step_lr = if opts.lr > 0.0 {
                        opts.muon_lr * (step_lr / opts.lr)
                    } else {
                        opts.muon_lr
                    };
                    for i in 0..n_params {
                        let is_hidden_2d =
                            param_shapes[i].len() == 2 && i != 0 && i != lm_head_w_idx;
                        if is_hidden_2d {
                            sess.muon_step_dev_f32(
                                d_params[i].ptr(),
                                d_grads[i].ptr(),
                                opt_state.m[i].ptr(),
                                param_shapes[i][0],
                                param_shapes[i][1],
                                muon_step_lr,
                                opts.muon_momentum,
                                true,
                                opts.muon_ns_steps,
                                opts.weight_decay,
                                dtype,
                            )?;
                        } else if opts.optimizer_8bit {
                            sess.adamw8bit_step_dev_f32(
                                d_params[i].ptr(),
                                d_grads[i].ptr(),
                                opt_state.m[i].ptr(),
                                opt_state.v[i].ptr(),
                                opt_state.m_sc[i].ptr(),
                                opt_state.v_sc[i].ptr(),
                                param_lens[i],
                                step_lr,
                                0.9,
                                0.999,
                                1e-8,
                                opts.weight_decay,
                                opt_step,
                            )?;
                        } else {
                            sess.adamw_step_dev_f32(
                                d_params[i].ptr(),
                                d_grads[i].ptr(),
                                opt_state.m[i].ptr(),
                                opt_state.v[i].ptr(),
                                param_lens[i],
                                step_lr,
                                0.9,
                                0.999,
                                1e-8,
                                opts.weight_decay,
                                opt_step,
                            )?;
                        }
                    }
                } else if opts.optimizer_8bit {
                    for i in 0..n_params {
                        sess.adamw8bit_step_dev_f32(
                            d_params[i].ptr(),
                            d_grads[i].ptr(),
                            opt_state.m[i].ptr(),
                            opt_state.v[i].ptr(),
                            opt_state.m_sc[i].ptr(),
                            opt_state.v_sc[i].ptr(),
                            param_lens[i],
                            step_lr,
                            0.9,
                            0.999,
                            1e-8,
                            opts.weight_decay,
                            opt_step,
                        )?;
                    }
                } else {
                    for i in 0..n_params {
                        sess.adamw_step_dev_f32(
                            d_params[i].ptr(),
                            d_grads[i].ptr(),
                            opt_state.m[i].ptr(),
                            opt_state.v[i].ptr(),
                            param_lens[i],
                            step_lr,
                            0.9,
                            0.999,
                            1e-8,
                            opts.weight_decay,
                            opt_step,
                        )?;
                    }
                }
                if config.tie_word_embeddings {
                    sess.copy_f32(
                        d_params[0].ptr(),
                        d_params[lm_head_w_idx].ptr(),
                        vocab_size * d_model,
                    )?;
                }
            }

            // Download FP32 master weights directly into host buffers (zero temporary host clones
            // and preserves full FP32 master precision across chunked mixed-precision training calls).
            let mut params_mut = self.parameters_mut();
            for (i, p) in params_mut.iter_mut().enumerate() {
                sess.dtoh_f32(&mut p.data, &d_params[i])?;
            }
            if config.tie_word_embeddings {
                self.lm_head
                    .weight
                    .data
                    .copy_from_slice(&self.tok_embeddings.weight.data);
            }
            opt_state.opt_step = opt_step;
            opt_cache.store_cuda(opt_state);

            Ok(loss_history)
        })
    }
}

impl CausalLM {
    /// Attaches zero-initialized LoRA (`B=0`, Kaiming `A`) adapters to selected decoder projections (＾▽＾).
    pub fn attach_lora(
        &mut self,
        rank: usize,
        alpha: f32,
        target_modules: Option<&[String]>,
        seed: u64,
    ) -> OchreResult<()> {
        let default_targets: Vec<String> = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let targets = target_modules.unwrap_or(&default_targets);
        let head_dim = self.config.effective_head_dim();
        let q_dim = self.config.num_heads * head_dim;
        let kv_dim = self.config.num_kv_heads * head_dim;
        let lora = CausalLMLoRA::new(
            self.config.num_layers,
            self.config.d_model,
            q_dim,
            kv_dim,
            self.config.ffn_hidden_dim,
            rank,
            alpha,
            targets,
            seed,
        )?;
        self.lora = Some(lora);
        Ok(())
    }

    /// Returns `true` if LoRA adapters are currently attached to this `CausalLM`.
    #[inline]
    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    /// Returns the total number of trainable scalar LoRA parameters (`0` if none attached).
    #[inline]
    pub fn lora_num_parameters(&self) -> usize {
        self.lora.as_ref().map_or(0, CausalLMLoRA::num_parameters)
    }

    /// Runs QLoRA fine-tuning on the attached LoRA adapters while keeping base weights frozen (*≧ω≦*).
    pub fn train_lora_steps(
        &mut self,
        input_ids: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        opts: &LoRATrainOptions,
    ) -> OchreResult<Vec<f32>> {
        train_lora_steps(self, input_ids, targets, batch, seq_len, opts)
    }

    /// Saves attached LoRA adapters to a `DIT\x01` (`TAG 102`) file (＾ω＾).
    pub fn save_lora(&self, path: &str) -> OchreResult<()> {
        let lora = self.lora.as_ref().ok_or_else(|| {
            OchreError::InvalidParameter(
                "CausalLM has no attached LoRA adapters to save ( >_< )".to_string(),
            )
        })?;
        let state = lora.to_adapter_state()?;
        let bytes = state.to_dit_bytes();
        std::fs::write(path, &bytes).map_err(|err| {
            OchreError::General(format!(
                "Failed to write LoRA file '{path}': {err} (´；ω；`)"
            ))
        })
    }

    /// Loads LoRA adapters from a `DIT\x01` (`TAG 102`) file, validating rank/alpha/shapes and attaching (＾▽＾).
    pub fn load_lora(&mut self, path: &str) -> OchreResult<()> {
        let bytes = std::fs::read(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to read LoRA file '{path}': {err} (´；ω；`)"
            ))
        })?;
        let state = LoRAAdapterState::from_dit_bytes(&bytes, DeviceType::Cpu)?;
        if state.adapters.is_empty() {
            return Err(OchreError::InvalidParameter(
                "LoRA adapter file contains zero adapters ( >_< )".to_string(),
            ));
        }

        if let Some(ref mut existing) = self.lora {
            return existing.load_from_adapter_state(&state);
        }

        let rank = state.adapters[0].rank;
        let alpha = state.adapters[0].alpha;
        let mut present = Vec::new();
        for entry in &state.adapters {
            let suffix = entry.name.rsplit('.').next().ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "Invalid LoRA adapter key '{}' ( >_< )",
                    entry.name
                ))
            })?;
            if !present.iter().any(|m: &String| m == suffix) {
                present.push(suffix.to_string());
            }
        }
        const CANONICAL_ORDER: [&str; 7] = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ];
        let targets: Vec<String> = CANONICAL_ORDER
            .iter()
            .filter(|m| present.iter().any(|p| p == **m))
            .map(|m| (*m).to_string())
            .collect();
        for p in &present {
            if !CANONICAL_ORDER.contains(&p.as_str()) {
                return Err(OchreError::InvalidParameter(format!(
                    "Unsupported LoRA target module '{p}' in adapter file ( >_< )"
                )));
            }
        }

        let head_dim = self.config.effective_head_dim();
        let q_dim = self.config.num_heads * head_dim;
        let kv_dim = self.config.num_kv_heads * head_dim;
        let mut lora = CausalLMLoRA::new(
            self.config.num_layers,
            self.config.d_model,
            q_dim,
            kv_dim,
            self.config.ffn_hidden_dim,
            rank,
            alpha,
            &targets,
            0,
        )?;
        lora.load_from_adapter_state(&state)?;
        self.lora = Some(lora);
        Ok(())
    }

    /// Exports either attached LoRA adapters (`lora_only = true`) or the full merged model
    /// (`lora_only = false`) to a HuggingFace-compatible `.safetensors` file using streaming I/O (*≧ω≦*).
    pub fn export_safetensors(&self, path: &str, lora_only: bool) -> OchreResult<()> {
        let out_path = Path::new(path);
        if lora_only {
            let lora = self.lora.as_ref().ok_or_else(|| {
                OchreError::InvalidParameter(
                    "Cannot export LoRA-only SafeTensors: no LoRA adapters attached ( >_< )"
                        .to_string(),
                )
            })?;
            let mut entries: Vec<(String, [usize; 2], &[f32])> = Vec::new();
            for (i, layer) in lora.layers.iter().enumerate() {
                for (subpath, opt) in [
                    ("self_attn.q_proj", &layer.q_proj),
                    ("self_attn.k_proj", &layer.k_proj),
                    ("self_attn.v_proj", &layer.v_proj),
                    ("self_attn.o_proj", &layer.o_proj),
                    ("mlp.gate_proj", &layer.gate_proj),
                    ("mlp.up_proj", &layer.up_proj),
                    ("mlp.down_proj", &layer.down_proj),
                ] {
                    if let Some(a) = opt {
                        entries.push((
                            format!("model.layers.{i}.{subpath}.lora_A.weight"),
                            [a.rank, a.in_features],
                            &a.a,
                        ));
                        entries.push((
                            format!("model.layers.{i}.{subpath}.lora_B.weight"),
                            [a.out_features, a.rank],
                            &a.b,
                        ));
                    }
                }
            }
            let specs: Vec<SafeTensorWriteSpec<'_>> = entries
                .iter()
                .map(|(n, s, _)| SafeTensorWriteSpec::new(n, SafeTensorDType::F32, s))
                .collect();
            return write_safetensors_streaming(out_path, &specs, |w| {
                for (_, _, data) in &entries {
                    w.write_f32_slice(data)?;
                }
                Ok(())
            });
        }

        let default_2d = SafeTensorDType::from_dtype(self.config.dtype);
        let qm_export_dtype = |qm: &QuantizedMatrix, has_lora: bool| -> SafeTensorDType {
            if !has_lora {
                match qm.qtype {
                    QuantType::F32 => SafeTensorDType::F32,
                    QuantType::BF16 => SafeTensorDType::BF16,
                    QuantType::F16 => SafeTensorDType::F16,
                    _ => default_2d,
                }
            } else if qm.qtype == QuantType::F32 {
                SafeTensorDType::F32
            } else {
                default_2d
            }
        };

        enum ExportPayload<'a> {
            F32Slice(&'a [f32]),
            QuantMaybeMerged(
                &'a QuantizedMatrix,
                Option<&'a crate::nn::lora::LoRAAdapterMatrix>,
            ),
            DenseMaybeMerged(
                &'a [f32],
                usize,
                usize,
                Option<&'a crate::nn::lora::LoRAAdapterMatrix>,
            ),
        }

        let mut items: Vec<(String, SafeTensorDType, Vec<usize>, ExportPayload<'_>)> = Vec::new();
        let d_model = self.config.d_model;
        let vocab_size = self.config.vocab_size;

        match &self.weights {
            CausalLMWeights::Compact(c) => {
                items.push((
                    "model.embed_tokens.weight".to_string(),
                    qm_export_dtype(&c.tok_embeddings, false),
                    vec![vocab_size, d_model],
                    ExportPayload::QuantMaybeMerged(&c.tok_embeddings, None),
                ));
                for (i, b) in c.layers.iter().enumerate() {
                    let ll = self.lora.as_ref().and_then(|l| l.layers.get(i));
                    items.push((
                        format!("model.layers.{i}.input_layernorm.weight"),
                        SafeTensorDType::F32,
                        vec![d_model],
                        ExportPayload::F32Slice(&b.attn_norm),
                    ));
                    for (subpath, qm, bias_opt, lora_opt) in [
                        (
                            "self_attn.q_proj",
                            &b.q_proj,
                            &b.q_bias,
                            ll.and_then(|x| x.q_proj.as_ref()),
                        ),
                        (
                            "self_attn.k_proj",
                            &b.k_proj,
                            &b.k_bias,
                            ll.and_then(|x| x.k_proj.as_ref()),
                        ),
                        (
                            "self_attn.v_proj",
                            &b.v_proj,
                            &b.v_bias,
                            ll.and_then(|x| x.v_proj.as_ref()),
                        ),
                        (
                            "self_attn.o_proj",
                            &b.o_proj,
                            &b.o_bias,
                            ll.and_then(|x| x.o_proj.as_ref()),
                        ),
                    ] {
                        items.push((
                            format!("model.layers.{i}.{subpath}.weight"),
                            qm_export_dtype(qm, lora_opt.is_some()),
                            vec![qm.rows, qm.cols],
                            ExportPayload::QuantMaybeMerged(qm, lora_opt),
                        ));
                        if let Some(bias) = bias_opt {
                            items.push((
                                format!("model.layers.{i}.{subpath}.bias"),
                                SafeTensorDType::F32,
                                vec![bias.len()],
                                ExportPayload::F32Slice(bias),
                            ));
                        }
                    }
                    if let Some(ref qn) = b.q_norm {
                        items.push((
                            format!("model.layers.{i}.self_attn.q_norm.weight"),
                            SafeTensorDType::F32,
                            vec![qn.len()],
                            ExportPayload::F32Slice(qn),
                        ));
                    }
                    if let Some(ref kn) = b.k_norm {
                        items.push((
                            format!("model.layers.{i}.self_attn.k_norm.weight"),
                            SafeTensorDType::F32,
                            vec![kn.len()],
                            ExportPayload::F32Slice(kn),
                        ));
                    }
                    items.push((
                        format!("model.layers.{i}.post_attention_layernorm.weight"),
                        SafeTensorDType::F32,
                        vec![d_model],
                        ExportPayload::F32Slice(&b.ffn_norm),
                    ));
                    for (subpath, qm, lora_opt) in [
                        (
                            "mlp.gate_proj",
                            &b.w_gate,
                            ll.and_then(|x| x.gate_proj.as_ref()),
                        ),
                        ("mlp.up_proj", &b.w_up, ll.and_then(|x| x.up_proj.as_ref())),
                        (
                            "mlp.down_proj",
                            &b.w_down,
                            ll.and_then(|x| x.down_proj.as_ref()),
                        ),
                    ] {
                        items.push((
                            format!("model.layers.{i}.{subpath}.weight"),
                            qm_export_dtype(qm, lora_opt.is_some()),
                            vec![qm.rows, qm.cols],
                            ExportPayload::QuantMaybeMerged(qm, lora_opt),
                        ));
                    }
                }
                items.push((
                    "model.norm.weight".to_string(),
                    SafeTensorDType::F32,
                    vec![d_model],
                    ExportPayload::F32Slice(&c.final_norm),
                ));
                if let Some(ref head) = c.lm_head {
                    items.push((
                        "lm_head.weight".to_string(),
                        qm_export_dtype(head, false),
                        vec![head.rows, head.cols],
                        ExportPayload::QuantMaybeMerged(head, None),
                    ));
                }
            }
            CausalLMWeights::Trainable(t) => {
                items.push((
                    "model.embed_tokens.weight".to_string(),
                    default_2d,
                    vec![vocab_size, d_model],
                    ExportPayload::F32Slice(&t.tok_embeddings.weight.data),
                ));
                for (i, b) in t.layers.iter().enumerate() {
                    let ll = self.lora.as_ref().and_then(|l| l.layers.get(i));
                    items.push((
                        format!("model.layers.{i}.input_layernorm.weight"),
                        SafeTensorDType::F32,
                        vec![d_model],
                        ExportPayload::F32Slice(&b.attn_norm.gamma.data),
                    ));
                    for (subpath, lin, lora_opt) in [
                        (
                            "self_attn.q_proj",
                            &b.attn.q_proj,
                            ll.and_then(|x| x.q_proj.as_ref()),
                        ),
                        (
                            "self_attn.k_proj",
                            &b.attn.k_proj,
                            ll.and_then(|x| x.k_proj.as_ref()),
                        ),
                        (
                            "self_attn.v_proj",
                            &b.attn.v_proj,
                            ll.and_then(|x| x.v_proj.as_ref()),
                        ),
                        (
                            "self_attn.o_proj",
                            &b.attn.o_proj,
                            ll.and_then(|x| x.o_proj.as_ref()),
                        ),
                    ] {
                        items.push((
                            format!("model.layers.{i}.{subpath}.weight"),
                            default_2d,
                            vec![lin.out_features, lin.in_features],
                            ExportPayload::DenseMaybeMerged(
                                &lin.weight.data,
                                lin.out_features,
                                lin.in_features,
                                lora_opt,
                            ),
                        ));
                        if let Some(ref bias) = lin.bias {
                            items.push((
                                format!("model.layers.{i}.{subpath}.bias"),
                                SafeTensorDType::F32,
                                vec![bias.data.len()],
                                ExportPayload::F32Slice(&bias.data),
                            ));
                        }
                    }
                    items.push((
                        format!("model.layers.{i}.post_attention_layernorm.weight"),
                        SafeTensorDType::F32,
                        vec![d_model],
                        ExportPayload::F32Slice(&b.ffn_norm.gamma.data),
                    ));
                    for (subpath, lin, lora_opt) in [
                        (
                            "mlp.gate_proj",
                            &b.ffn.w_gate,
                            ll.and_then(|x| x.gate_proj.as_ref()),
                        ),
                        (
                            "mlp.up_proj",
                            &b.ffn.w_up,
                            ll.and_then(|x| x.up_proj.as_ref()),
                        ),
                        (
                            "mlp.down_proj",
                            &b.ffn.w_down,
                            ll.and_then(|x| x.down_proj.as_ref()),
                        ),
                    ] {
                        items.push((
                            format!("model.layers.{i}.{subpath}.weight"),
                            default_2d,
                            vec![lin.out_features, lin.in_features],
                            ExportPayload::DenseMaybeMerged(
                                &lin.weight.data,
                                lin.out_features,
                                lin.in_features,
                                lora_opt,
                            ),
                        ));
                    }
                }
                items.push((
                    "model.norm.weight".to_string(),
                    SafeTensorDType::F32,
                    vec![d_model],
                    ExportPayload::F32Slice(&t.final_norm.gamma.data),
                ));
                if !self.config.tie_word_embeddings {
                    items.push((
                        "lm_head.weight".to_string(),
                        default_2d,
                        vec![vocab_size, d_model],
                        ExportPayload::F32Slice(&t.lm_head.weight.data),
                    ));
                }
            }
        }

        let specs: Vec<SafeTensorWriteSpec<'_>> = items
            .iter()
            .map(|(n, dt, shape, _)| SafeTensorWriteSpec::new(n, *dt, shape))
            .collect();
        const EXPORT_CHUNK_ROWS: usize = 256;

        write_safetensors_streaming(out_path, &specs, |w| {
            for (_, _, _, payload) in &items {
                match payload {
                    ExportPayload::F32Slice(data) => w.write_f32_slice(data)?,
                    ExportPayload::QuantMaybeMerged(qm, None) => w.write_quantized_matrix(qm)?,
                    ExportPayload::QuantMaybeMerged(qm, Some(adapter)) => {
                        let max_chunk = qm.rows.min(EXPORT_CHUNK_ROWS);
                        let mut buf = vec![0.0f32; max_chunk * qm.cols];
                        let scale = adapter.scaling();
                        let mut row = 0usize;
                        while row < qm.rows {
                            let c = (qm.rows - row).min(EXPORT_CHUNK_ROWS);
                            let slice = &mut buf[..c * qm.cols];
                            qm.dequantize_row_slice(row, c, slice)?;
                            let b_chunk = &adapter.b[row * adapter.rank..(row + c) * adapter.rank];
                            sgemm(
                                c,
                                qm.cols,
                                adapter.rank,
                                b_chunk,
                                &adapter.a,
                                slice,
                                false,
                                false,
                                scale,
                                1.0,
                            )?;
                            w.write_f32_chunk(slice)?;
                            row += c;
                        }
                    }
                    ExportPayload::DenseMaybeMerged(data, rows, cols, None) => {
                        let _ = (rows, cols);
                        w.write_f32_slice(data)?;
                    }
                    ExportPayload::DenseMaybeMerged(data, rows, cols, Some(adapter)) => {
                        let max_chunk = (*rows).min(EXPORT_CHUNK_ROWS);
                        let mut buf = vec![0.0f32; max_chunk * (*cols)];
                        let scale = adapter.scaling();
                        let mut row = 0usize;
                        while row < *rows {
                            let c = (*rows - row).min(EXPORT_CHUNK_ROWS);
                            let slice = &mut buf[..c * (*cols)];
                            slice.copy_from_slice(&data[row * (*cols)..(row + c) * (*cols)]);
                            let b_chunk = &adapter.b[row * adapter.rank..(row + c) * adapter.rank];
                            sgemm(
                                c,
                                *cols,
                                adapter.rank,
                                b_chunk,
                                &adapter.a,
                                slice,
                                false,
                                false,
                                scale,
                                1.0,
                            )?;
                            w.write_f32_chunk(slice)?;
                            row += c;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Returns references to all trainable parameters in the `CausalLM` (empty for compact models).
    pub fn parameters(&self) -> Vec<&Tensor> {
        match &self.weights {
            CausalLMWeights::Trainable(t) => t.parameters(),
            CausalLMWeights::Compact(_) => Vec::new(),
        }
    }

    /// Returns mutable references to all trainable parameters in the `CausalLM` (empty for compact models).
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        match &mut self.weights {
            CausalLMWeights::Trainable(t) => Arc::make_mut(t).parameters_mut(),
            CausalLMWeights::Compact(_) => Vec::new(),
        }
    }

    /// Streams the `CausalLM` directly to a `.dit` file (TAG 101 for trainable, TAG 103 for compact) (*≧ω≦*).
    pub fn save_to_path(&self, path: &str) -> OchreResult<()> {
        let mut writer = StreamWriter::from_file_create(path)?;
        self.write_to_stream(&mut writer)?;
        writer.flush()
    }

    /// Streams a `CausalLM` from a `.dit` file (auto-detecting TAG 101 or TAG 103) without full-file `fs::read` (＾▽＾).
    pub fn load_from_path(path: &str, device: DeviceType) -> OchreResult<Self> {
        let mut reader = StreamReader::from_file_open(path)?;
        Self::read_from_stream(&mut reader, device)
    }

    /// Serializes the `CausalLM` into `DIT\x01` bytes (TAG 101 for trainable, TAG 103 for compact).
    pub fn to_dit_bytes(&self) -> Vec<u8> {
        let mut writer = StreamWriter::new(Vec::new());
        if self.write_to_stream(&mut writer).is_err() {
            return Vec::new();
        }
        writer.into_inner().unwrap_or_default()
    }

    /// Deserializes a `CausalLM` from `DIT\x01` bytes (TAG 101 or TAG 103) onto `device`.
    pub fn from_dit_bytes(bytes: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut reader = StreamReader::new(bytes);
        Self::read_from_stream(&mut reader, device)
    }

    fn write_to_stream<W: std::io::Write>(&self, w: &mut StreamWriter<W>) -> OchreResult<()> {
        match &self.weights {
            CausalLMWeights::Trainable(t) => {
                w.write_header(TAG_NN_TRANSFORMER_LM)?;
                w.write_usize(self.config.vocab_size)?;
                w.write_usize(self.config.d_model)?;
                w.write_usize(self.config.num_layers)?;
                w.write_usize(self.config.num_heads)?;
                w.write_usize(self.config.num_kv_heads)?;
                w.write_usize(self.config.ffn_hidden_dim)?;
                w.write_usize(self.config.max_seq_len)?;
                w.write_f32(self.config.rope_theta)?;
                w.write_f32(self.config.norm_eps)?;
                w.write_u8(dtype_to_tag(self.config.dtype))?;

                w.write_f32_slice(&t.tok_embeddings.weight.data)?;
                for block in &t.layers {
                    w.write_f32_slice(&block.attn_norm.gamma.data)?;
                    write_linear_stream(w, &block.attn.q_proj)?;
                    write_linear_stream(w, &block.attn.k_proj)?;
                    write_linear_stream(w, &block.attn.v_proj)?;
                    write_linear_stream(w, &block.attn.o_proj)?;
                    w.write_f32_slice(&block.ffn_norm.gamma.data)?;
                    write_linear_stream(w, &block.ffn.w_gate)?;
                    write_linear_stream(w, &block.ffn.w_up)?;
                    write_linear_stream(w, &block.ffn.w_down)?;
                }
                w.write_f32_slice(&t.final_norm.gamma.data)?;
                write_linear_stream(w, &t.lm_head)?;
                Ok(())
            }
            CausalLMWeights::Compact(c) => {
                w.write_header(TAG_NN_CAUSAL_LM_COMPACT)?;
                w.write_usize(self.config.vocab_size)?;
                w.write_usize(self.config.d_model)?;
                w.write_usize(self.config.num_layers)?;
                w.write_usize(self.config.num_heads)?;
                w.write_usize(self.config.num_kv_heads)?;
                w.write_usize(self.config.head_dim)?;
                w.write_usize(self.config.ffn_hidden_dim)?;
                w.write_usize(self.config.max_seq_len)?;
                w.write_f32(self.config.rope_theta)?;
                w.write_f32(self.config.norm_eps)?;
                w.write_u8(dtype_to_tag(self.config.dtype))?;
                w.write_bool(self.config.tie_word_embeddings)?;
                w.write_bool(self.config.qkv_bias)?;
                w.write_bool(self.config.qk_norm)?;
                w.write_bool(self.config.rope_interleaved)?;
                w.write_u8(kv_dtype_to_tag(self.config.kv_dtype))?;
                write_rope_scaling_stream(w, &self.config.rope_scaling)?;

                write_quant_matrix_stream(w, &c.tok_embeddings)?;
                for block in &c.layers {
                    w.write_f32_slice(&block.attn_norm)?;
                    write_quant_matrix_stream(w, &block.q_proj)?;
                    write_opt_f32_stream(w, &block.q_bias)?;
                    write_quant_matrix_stream(w, &block.k_proj)?;
                    write_opt_f32_stream(w, &block.k_bias)?;
                    write_quant_matrix_stream(w, &block.v_proj)?;
                    write_opt_f32_stream(w, &block.v_bias)?;
                    write_quant_matrix_stream(w, &block.o_proj)?;
                    write_opt_f32_stream(w, &block.o_bias)?;
                    write_opt_f32_stream(w, &block.q_norm)?;
                    write_opt_f32_stream(w, &block.k_norm)?;
                    w.write_f32_slice(&block.ffn_norm)?;
                    write_quant_matrix_stream(w, &block.w_gate)?;
                    write_quant_matrix_stream(w, &block.w_up)?;
                    write_quant_matrix_stream(w, &block.w_down)?;
                }
                w.write_f32_slice(&c.final_norm)?;
                match &c.lm_head {
                    Some(head) => {
                        w.write_bool(true)?;
                        write_quant_matrix_stream(w, head)?;
                    }
                    None => w.write_bool(false)?,
                }
                match &self.embedded_tokenizer {
                    Some(tok) => {
                        w.write_bool(true)?;
                        w.write_bytes(&tok.to_compact_bytes())?;
                    }
                    None => w.write_bool(false)?,
                }
                Ok(())
            }
        }
    }

    fn read_from_stream<R: std::io::Read>(
        r: &mut StreamReader<R>,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let tag = r.read_magic_and_tag()?;
        match tag {
            TAG_NN_TRANSFORMER_LM => Self::read_tag101(r, device),
            TAG_NN_CAUSAL_LM_COMPACT => Self::read_tag103(r, device),
            _ => Err(OchreError::DitTagMismatch {
                expected: TAG_NN_CAUSAL_LM_COMPACT,
                actual: tag,
            }),
        }
    }

    fn read_tag101<R: std::io::Read>(
        r: &mut StreamReader<R>,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let vocab_size = r.read_usize()?;
        let d_model = r.read_usize()?;
        let num_layers = r.read_usize()?;
        let num_heads = r.read_usize()?;
        let num_kv_heads = r.read_usize()?;
        let ffn_hidden_dim = r.read_usize()?;
        let max_seq_len = r.read_usize()?;
        let rope_theta = r.read_f32()?;
        let norm_eps = r.read_f32()?;
        let dtype = tag_to_dtype(r.read_u8()?)?;

        let config = CausalLMConfig {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim: 0,
            ffn_hidden_dim,
            max_seq_len,
            rope_theta,
            norm_eps,
            dtype,
            tie_word_embeddings: false,
            qkv_bias: false,
            qk_norm: false,
            rope_scaling: RopeScaling::None,
            rope_interleaved: false,
            kv_dtype: KVCacheDType::F32,
        };
        config.validate()?;

        let emb_data = r.read_f32_vec()?;
        let emb_weight =
            Tensor::parameter(emb_data, vec![vocab_size, d_model], dtype, device.clone())?;
        let tok_embeddings = Embedding::from_weight(emb_weight)?;

        let head_dim = config.effective_head_dim();
        let kv_dim = num_kv_heads * head_dim;
        let rope = RoPE::new(head_dim, max_seq_len, rope_theta)?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let an_g = Tensor::parameter(r.read_f32_vec()?, vec![d_model], dtype, device.clone())?;
            let attn_norm = RMSNorm::from_weight(d_model, norm_eps, an_g)?;

            let q_proj = read_linear_stream(r, d_model, d_model, dtype, &device)?;
            let k_proj = read_linear_stream(r, d_model, kv_dim, dtype, &device)?;
            let v_proj = read_linear_stream(r, d_model, kv_dim, dtype, &device)?;
            let o_proj = read_linear_stream(r, d_model, d_model, dtype, &device)?;

            let attn = MultiHeadAttention {
                d_model,
                num_heads,
                num_kv_heads,
                head_dim,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                rope: Some(rope.clone()),
                causal: true,
                dtype,
                device: device.clone(),
            };

            let fn_g = Tensor::parameter(r.read_f32_vec()?, vec![d_model], dtype, device.clone())?;
            let ffn_norm = RMSNorm::from_weight(d_model, norm_eps, fn_g)?;

            let w_gate = read_linear_stream(r, d_model, ffn_hidden_dim, dtype, &device)?;
            let w_up = read_linear_stream(r, d_model, ffn_hidden_dim, dtype, &device)?;
            let w_down = read_linear_stream(r, ffn_hidden_dim, d_model, dtype, &device)?;
            let ffn = SwiGLU {
                w_gate,
                w_up,
                w_down,
                d_model,
                hidden_dim: ffn_hidden_dim,
            };

            layers.push(CausalLMBlock {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
            });
        }

        let final_g = Tensor::parameter(r.read_f32_vec()?, vec![d_model], dtype, device.clone())?;
        let final_norm = RMSNorm::from_weight(d_model, norm_eps, final_g)?;
        let lm_head = read_linear_stream(r, d_model, vocab_size, dtype, &device)?;

        Ok(Self {
            config,
            weights: CausalLMWeights::Trainable(Arc::new(TrainableCausalWeights {
                tok_embeddings,
                layers,
                final_norm,
                lm_head,
                opt_cache: OptimizerStateCache::default(),
            })),
            device,
            embedded_tokenizer: None,
            lora: None,
        })
    }

    fn read_tag103<R: std::io::Read>(
        r: &mut StreamReader<R>,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let vocab_size = r.read_usize()?;
        let d_model = r.read_usize()?;
        let num_layers = r.read_usize()?;
        let num_heads = r.read_usize()?;
        let num_kv_heads = r.read_usize()?;
        let head_dim = r.read_usize()?;
        let ffn_hidden_dim = r.read_usize()?;
        let max_seq_len = r.read_usize()?;
        let rope_theta = r.read_f32()?;
        let norm_eps = r.read_f32()?;
        let dtype = tag_to_dtype(r.read_u8()?)?;
        let tie_word_embeddings = r.read_bool()?;
        let qkv_bias = r.read_bool()?;
        let qk_norm = r.read_bool()?;
        let rope_interleaved = r.read_bool()?;
        let kv_dtype = tag_to_kv_dtype(r.read_u8()?)?;
        let rope_scaling = read_rope_scaling_stream(r)?;

        let config = CausalLMConfig {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            ffn_hidden_dim,
            max_seq_len,
            rope_theta,
            norm_eps,
            dtype,
            tie_word_embeddings,
            qkv_bias,
            qk_norm,
            rope_scaling,
            rope_interleaved,
            kv_dtype,
        };
        config.validate()?;

        let eff_head_dim = config.effective_head_dim();
        let rope = RoPE::new_with_options(
            eff_head_dim,
            max_seq_len,
            rope_theta,
            config.rope_scaling.clone(),
            rope_interleaved,
        )?;

        let tok_embeddings = read_quant_matrix_stream(r)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let attn_norm = r.read_f32_vec()?;
            let q_proj = read_quant_matrix_stream(r)?;
            let q_bias = read_opt_f32_stream(r)?;
            let k_proj = read_quant_matrix_stream(r)?;
            let k_bias = read_opt_f32_stream(r)?;
            let v_proj = read_quant_matrix_stream(r)?;
            let v_bias = read_opt_f32_stream(r)?;
            let o_proj = read_quant_matrix_stream(r)?;
            let o_bias = read_opt_f32_stream(r)?;
            let q_norm = read_opt_f32_stream(r)?;
            let k_norm = read_opt_f32_stream(r)?;
            let ffn_norm = r.read_f32_vec()?;
            let w_gate = read_quant_matrix_stream(r)?;
            let w_up = read_quant_matrix_stream(r)?;
            let w_down = read_quant_matrix_stream(r)?;
            layers.push(CompactBlock {
                attn_norm,
                q_proj,
                q_bias,
                k_proj,
                k_bias,
                v_proj,
                v_bias,
                o_proj,
                o_bias,
                q_norm,
                k_norm,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }
        let final_norm = r.read_f32_vec()?;
        let lm_head = if r.read_bool()? {
            Some(read_quant_matrix_stream(r)?)
        } else {
            None
        };
        let embedded_tokenizer = if r.read_bool()? {
            let tok_bytes = r.read_bytes()?;
            Some(BpeTokenizer::from_compact_bytes(&tok_bytes)?)
        } else {
            None
        };

        Self::from_compact(
            config,
            CompactWeights {
                tok_embeddings,
                layers,
                final_norm,
                lm_head,
                rope,
            },
            device,
            embedded_tokenizer,
        )
    }
}

struct CompactScratch {
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    q_bshd: Vec<f32>,
    k_bshd: Vec<f32>,
    v_bshd: Vec<f32>,
    q_bhsd: Vec<f32>,
    k_bhsd: Vec<f32>,
    v_bhsd: Vec<f32>,
    attn_bhsd: Vec<f32>,
    attn_bshd: Vec<f32>,
    sub_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    silu_buf: Vec<f32>,
}

impl CompactScratch {
    fn new(config: &CausalLMConfig, max_tok: usize) -> Self {
        let tok = max_tok.max(1);
        let d_model = config.d_model;
        let head_dim = config.effective_head_dim();
        let q_dim = config.num_heads * head_dim;
        let kv_dim = config.num_kv_heads * head_dim;
        let ffn_dim = config.ffn_hidden_dim;
        Self {
            h: vec![0.0f32; tok * d_model],
            norm_buf: vec![0.0f32; tok * d_model],
            q_bshd: vec![0.0f32; tok * q_dim],
            k_bshd: vec![0.0f32; tok * kv_dim],
            v_bshd: vec![0.0f32; tok * kv_dim],
            q_bhsd: vec![0.0f32; tok * q_dim],
            k_bhsd: vec![0.0f32; tok * kv_dim],
            v_bhsd: vec![0.0f32; tok * kv_dim],
            attn_bhsd: vec![0.0f32; tok * q_dim],
            attn_bshd: vec![0.0f32; tok * q_dim],
            sub_buf: vec![0.0f32; tok * d_model],
            gate_buf: vec![0.0f32; tok * ffn_dim],
            up_buf: vec![0.0f32; tok * ffn_dim],
            silu_buf: vec![0.0f32; tok * ffn_dim],
        }
    }

    fn ensure_tokens(&mut self, config: &CausalLMConfig, seq_len: usize) {
        let tok = seq_len.max(1);
        let d_model = config.d_model;
        let head_dim = config.effective_head_dim();
        let q_dim = config.num_heads * head_dim;
        let kv_dim = config.num_kv_heads * head_dim;
        let ffn_dim = config.ffn_hidden_dim;
        ensure_len(&mut self.h, tok * d_model);
        ensure_len(&mut self.norm_buf, tok * d_model);
        ensure_len(&mut self.q_bshd, tok * q_dim);
        ensure_len(&mut self.k_bshd, tok * kv_dim);
        ensure_len(&mut self.v_bshd, tok * kv_dim);
        ensure_len(&mut self.q_bhsd, tok * q_dim);
        ensure_len(&mut self.k_bhsd, tok * kv_dim);
        ensure_len(&mut self.v_bhsd, tok * kv_dim);
        ensure_len(&mut self.attn_bhsd, tok * q_dim);
        ensure_len(&mut self.attn_bshd, tok * q_dim);
        ensure_len(&mut self.sub_buf, tok * d_model);
        ensure_len(&mut self.gate_buf, tok * ffn_dim);
        ensure_len(&mut self.up_buf, tok * ffn_dim);
        ensure_len(&mut self.silu_buf, tok * ffn_dim);
    }
}

pub(crate) fn add_bias_rows(buf: &mut [f32], bias: Option<&[f32]>, seq_len: usize, width: usize) {
    if let Some(b) = bias {
        for t in 0..seq_len {
            let row = &mut buf[t * width..(t + 1) * width];
            for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                *dst += bv;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compact_forward_sequence(
    compact: &CompactWeights,
    config: &CausalLMConfig,
    device: &DeviceType,
    token_ids: &[usize],
    kv_caches: Option<&mut [KVCache]>,
    scratch: &mut CompactScratch,
    logits_out: &mut [f32],
    all_positions: bool,
    lora: Option<&CausalLMLoRA>,
) -> OchreResult<()> {
    let seq_len = token_ids.len();
    if seq_len == 0 {
        return Err(OchreError::EmptyData);
    }
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = config.ffn_hidden_dim;
    let vocab_size = config.vocab_size;

    scratch.ensure_tokens(config, seq_len);

    // If no external KVCache was supplied, allocate short-lived caches sized for `seq_len`.
    let mut temp_caches: Option<Vec<KVCache>> = if kv_caches.is_none() {
        let mut vc = Vec::with_capacity(compact.layers.len());
        for _ in 0..compact.layers.len() {
            vc.push(KVCache::new_with_dtype(
                1,
                num_kv_heads,
                seq_len,
                head_dim,
                config.kv_dtype,
            )?);
        }
        Some(vc)
    } else {
        None
    };

    for (t, &tok_id) in token_ids.iter().enumerate() {
        compact
            .tok_embeddings
            .gather_row_f32(tok_id, &mut scratch.h[t * d_model..(t + 1) * d_model])?;
    }

    let caches_slice: &mut [KVCache] = match kv_caches {
        Some(c) => c,
        None => temp_caches
            .as_deref_mut()
            .ok_or_else(|| OchreError::General("Missing temporary KV cache ( >_< )".into()))?,
    };
    if caches_slice.len() != compact.layers.len() {
        return Err(OchreError::InvalidParameter(format!(
            "Compact CausalLM kv_cache len {} != num_layers {} ( >_< )",
            caches_slice.len(),
            compact.layers.len()
        )));
    }

    for (layer_idx, block) in compact.layers.iter().enumerate() {
        let layer_lora = lora.and_then(|l| l.layers.get(layer_idx));
        rmsnorm_into_cpu(
            &scratch.h[..seq_len * d_model],
            &block.attn_norm,
            seq_len,
            d_model,
            config.norm_eps,
            &mut scratch.norm_buf[..seq_len * d_model],
        );

        if seq_len == 1 {
            QuantizedMatrix::matvec_3_f32(
                &block.q_proj,
                &block.k_proj,
                &block.v_proj,
                &scratch.norm_buf[..d_model],
                &mut scratch.q_bshd[..q_dim],
                &mut scratch.k_bshd[..kv_dim],
                &mut scratch.v_bshd[..kv_dim],
                device,
            )?;
        } else {
            block.q_proj.matmul_nt_f32(
                &scratch.norm_buf[..seq_len * d_model],
                seq_len,
                &mut scratch.q_bshd[..seq_len * q_dim],
                device,
            )?;
            block.k_proj.matmul_nt_f32(
                &scratch.norm_buf[..seq_len * d_model],
                seq_len,
                &mut scratch.k_bshd[..seq_len * kv_dim],
                device,
            )?;
            block.v_proj.matmul_nt_f32(
                &scratch.norm_buf[..seq_len * d_model],
                seq_len,
                &mut scratch.v_bshd[..seq_len * kv_dim],
                device,
            )?;
        }
        if let Some(ll) = layer_lora {
            if let Some(ref a) = ll.q_proj {
                a.forward_add(
                    &scratch.norm_buf[..seq_len * d_model],
                    seq_len,
                    &mut scratch.q_bshd[..seq_len * q_dim],
                )?;
            }
            if let Some(ref a) = ll.k_proj {
                a.forward_add(
                    &scratch.norm_buf[..seq_len * d_model],
                    seq_len,
                    &mut scratch.k_bshd[..seq_len * kv_dim],
                )?;
            }
            if let Some(ref a) = ll.v_proj {
                a.forward_add(
                    &scratch.norm_buf[..seq_len * d_model],
                    seq_len,
                    &mut scratch.v_bshd[..seq_len * kv_dim],
                )?;
            }
        }

        add_bias_rows(
            &mut scratch.q_bshd[..seq_len * q_dim],
            block.q_bias.as_deref(),
            seq_len,
            q_dim,
        );
        add_bias_rows(
            &mut scratch.k_bshd[..seq_len * kv_dim],
            block.k_bias.as_deref(),
            seq_len,
            kv_dim,
        );
        add_bias_rows(
            &mut scratch.v_bshd[..seq_len * kv_dim],
            block.v_bias.as_deref(),
            seq_len,
            kv_dim,
        );

        if let Some(ref qn) = block.q_norm {
            rmsnorm_inplace_cpu(
                &mut scratch.q_bshd[..seq_len * q_dim],
                qn,
                seq_len * num_heads,
                head_dim,
                config.norm_eps,
            );
        }
        if let Some(ref kn) = block.k_norm {
            rmsnorm_inplace_cpu(
                &mut scratch.k_bshd[..seq_len * kv_dim],
                kn,
                seq_len * num_kv_heads,
                head_dim,
                config.norm_eps,
            );
        }

        if seq_len == 1 {
            scratch.q_bhsd[..q_dim].copy_from_slice(&scratch.q_bshd[..q_dim]);
            scratch.k_bhsd[..kv_dim].copy_from_slice(&scratch.k_bshd[..kv_dim]);
            scratch.v_bhsd[..kv_dim].copy_from_slice(&scratch.v_bshd[..kv_dim]);
        } else {
            transpose_bshd_to_bhsd_into(
                &scratch.q_bshd[..seq_len * q_dim],
                &mut scratch.q_bhsd[..seq_len * q_dim],
                1,
                seq_len,
                num_heads,
                head_dim,
            );
            transpose_bshd_to_bhsd_into(
                &scratch.k_bshd[..seq_len * kv_dim],
                &mut scratch.k_bhsd[..seq_len * kv_dim],
                1,
                seq_len,
                num_kv_heads,
                head_dim,
            );
            transpose_bshd_to_bhsd_into(
                &scratch.v_bshd[..seq_len * kv_dim],
                &mut scratch.v_bhsd[..seq_len * kv_dim],
                1,
                seq_len,
                num_kv_heads,
                head_dim,
            );
        }

        let cache = &mut caches_slice[layer_idx];
        let pos_offset = cache.cur_len;
        compact.rope.apply_inplace(
            &mut scratch.q_bhsd[..seq_len * q_dim],
            1,
            num_heads,
            seq_len,
            pos_offset,
        )?;
        compact.rope.apply_inplace(
            &mut scratch.k_bhsd[..seq_len * kv_dim],
            1,
            num_kv_heads,
            seq_len,
            pos_offset,
        )?;
        cache.append(
            &scratch.k_bhsd[..seq_len * kv_dim],
            &scratch.v_bhsd[..seq_len * kv_dim],
            seq_len,
        )?;

        flash_attention_with_kv_cache(
            &scratch.q_bhsd[..seq_len * q_dim],
            cache,
            num_heads,
            seq_len,
            true,
            &mut scratch.attn_bhsd[..seq_len * q_dim],
        )?;

        if seq_len == 1 {
            scratch.attn_bshd[..q_dim].copy_from_slice(&scratch.attn_bhsd[..q_dim]);
        } else {
            transpose_bhsd_to_bshd_into(
                &scratch.attn_bhsd[..seq_len * q_dim],
                &mut scratch.attn_bshd[..seq_len * q_dim],
                1,
                num_heads,
                seq_len,
                head_dim,
            );
        }

        block.o_proj.matmul_nt_f32(
            &scratch.attn_bshd[..seq_len * q_dim],
            seq_len,
            &mut scratch.sub_buf[..seq_len * d_model],
            device,
        )?;
        if let Some(a) = layer_lora.and_then(|ll| ll.o_proj.as_ref()) {
            a.forward_add(
                &scratch.attn_bshd[..seq_len * q_dim],
                seq_len,
                &mut scratch.sub_buf[..seq_len * d_model],
            )?;
        }
        add_bias_rows(
            &mut scratch.sub_buf[..seq_len * d_model],
            block.o_bias.as_deref(),
            seq_len,
            d_model,
        );
        for (hv, &av) in scratch.h[..seq_len * d_model]
            .iter_mut()
            .zip(scratch.sub_buf[..seq_len * d_model].iter())
        {
            *hv += av;
        }

        rmsnorm_into_cpu(
            &scratch.h[..seq_len * d_model],
            &block.ffn_norm,
            seq_len,
            d_model,
            config.norm_eps,
            &mut scratch.norm_buf[..seq_len * d_model],
        );
        if seq_len == 1 {
            QuantizedMatrix::matvec_2_f32(
                &block.w_gate,
                &block.w_up,
                &scratch.norm_buf[..d_model],
                &mut scratch.gate_buf[..ffn_dim],
                &mut scratch.up_buf[..ffn_dim],
                device,
            )?;
        } else {
            block.w_gate.matmul_nt_f32(
                &scratch.norm_buf[..seq_len * d_model],
                seq_len,
                &mut scratch.gate_buf[..seq_len * ffn_dim],
                device,
            )?;
            block.w_up.matmul_nt_f32(
                &scratch.norm_buf[..seq_len * d_model],
                seq_len,
                &mut scratch.up_buf[..seq_len * ffn_dim],
                device,
            )?;
        }
        if let Some(ll) = layer_lora {
            if let Some(ref a) = ll.gate_proj {
                a.forward_add(
                    &scratch.norm_buf[..seq_len * d_model],
                    seq_len,
                    &mut scratch.gate_buf[..seq_len * ffn_dim],
                )?;
            }
            if let Some(ref a) = ll.up_proj {
                a.forward_add(
                    &scratch.norm_buf[..seq_len * d_model],
                    seq_len,
                    &mut scratch.up_buf[..seq_len * ffn_dim],
                )?;
            }
        }
        simd_silu_fwd_into(
            &scratch.gate_buf[..seq_len * ffn_dim],
            &mut scratch.silu_buf[..seq_len * ffn_dim],
        );
        for (sv, &uv) in scratch.silu_buf[..seq_len * ffn_dim]
            .iter_mut()
            .zip(scratch.up_buf[..seq_len * ffn_dim].iter())
        {
            *sv *= uv;
        }
        block.w_down.matmul_nt_f32(
            &scratch.silu_buf[..seq_len * ffn_dim],
            seq_len,
            &mut scratch.sub_buf[..seq_len * d_model],
            device,
        )?;
        if let Some(a) = layer_lora.and_then(|ll| ll.down_proj.as_ref()) {
            a.forward_add(
                &scratch.silu_buf[..seq_len * ffn_dim],
                seq_len,
                &mut scratch.sub_buf[..seq_len * d_model],
            )?;
        }
        for (hv, &fv) in scratch.h[..seq_len * d_model]
            .iter_mut()
            .zip(scratch.sub_buf[..seq_len * d_model].iter())
        {
            *hv += fv;
        }
    }

    let head = compact.lm_head.as_ref().unwrap_or(&compact.tok_embeddings);
    if all_positions {
        rmsnorm_into_cpu(
            &scratch.h[..seq_len * d_model],
            &compact.final_norm,
            seq_len,
            d_model,
            config.norm_eps,
            &mut scratch.norm_buf[..seq_len * d_model],
        );
        head.matmul_nt_f32(
            &scratch.norm_buf[..seq_len * d_model],
            seq_len,
            &mut logits_out[..seq_len * vocab_size],
            device,
        )
    } else {
        let last_h = &scratch.h[(seq_len - 1) * d_model..seq_len * d_model];
        rmsnorm_into_cpu(
            last_h,
            &compact.final_norm,
            1,
            d_model,
            config.norm_eps,
            &mut scratch.norm_buf[..d_model],
        );
        head.matvec_f32(
            &scratch.norm_buf[..d_model],
            &mut logits_out[..vocab_size],
            device,
        )
    }
}

enum DecodeScratch {
    None,
    Trainable {
        h: Vec<f32>,
        norm_buf: Vec<f32>,
        sub_buf: Vec<f32>,
    },
    Compact(Box<CompactScratch>),
}

impl DecodeScratch {
    fn new(config: &CausalLMConfig, prompt_len: usize) -> Self {
        let max_tok = prompt_len.max(1);
        Self::Compact(Box::new(CompactScratch::new(config, max_tok)))
    }
}

#[cfg(feature = "cuda-dynamic")]
struct CudaCompactDecodeState {
    gpu_id: usize,
    cur_len: usize,
    k_caches: Vec<CudaDeviceBuf>,
    v_caches: Vec<CudaDeviceBuf>,
    d_h: CudaDeviceBuf,
    d_xn: CudaDeviceBuf,
    d_rstd: CudaDeviceBuf,
    d_qk_rstd: CudaDeviceBuf,
    d_qk_tmp: Option<CudaDeviceBuf>,
    d_lora_tmp: Option<CudaDeviceBuf>,
    d_q: CudaDeviceBuf,
    d_k: CudaDeviceBuf,
    d_v: CudaDeviceBuf,
    d_k_bhsd_full: Option<CudaDeviceBuf>,
    d_v_bhsd_full: Option<CudaDeviceBuf>,
    d_attn: CudaDeviceBuf,
    d_lse: CudaDeviceBuf,
    d_sub: CudaDeviceBuf,
    d_gate: CudaDeviceBuf,
    d_up: CudaDeviceBuf,
    d_swiglu: CudaDeviceBuf,
    d_logits: CudaDeviceBuf,
    host_h: Vec<f32>,
}

#[cfg(feature = "cuda-dynamic")]
fn is_cuda_compact_qtype(qt: QuantType) -> bool {
    matches!(
        qt,
        QuantType::BF16
            | QuantType::F16
            | QuantType::Q8_0
            | QuantType::Q4_0
            | QuantType::NF4
            | QuantType::Q4_K
    )
}

#[cfg(feature = "cuda-dynamic")]
impl CausalLM {
    fn try_init_cuda_compact_decode(&self, total_len: usize) -> Option<CudaCompactDecodeState> {
        let CausalLMWeights::Compact(c) = &self.weights else {
            return None;
        };
        let gpu_id = match &self.device {
            DeviceType::Gpu(id) => *id,
            DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
            _ => return None,
        };
        if self.config.rope_interleaved {
            return None;
        }
        let head = c.lm_head.as_ref().unwrap_or(&c.tok_embeddings);
        if !is_cuda_compact_qtype(head.qtype) {
            return None;
        }
        let mut has_qk_norm = self.config.qk_norm;
        for b in &c.layers {
            if b.q_norm.is_some() || b.k_norm.is_some() {
                has_qk_norm = true;
            }
            if !is_cuda_compact_qtype(b.q_proj.qtype)
                || !is_cuda_compact_qtype(b.k_proj.qtype)
                || !is_cuda_compact_qtype(b.v_proj.qtype)
                || !is_cuda_compact_qtype(b.o_proj.qtype)
                || !is_cuda_compact_qtype(b.w_gate.qtype)
                || !is_cuda_compact_qtype(b.w_up.qtype)
                || !is_cuda_compact_qtype(b.w_down.qtype)
            {
                return None;
            }
        }
        let max_lora_rank = self.lora.as_ref().map_or(0, |l| {
            l.layers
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
                .unwrap_or(0)
        });

        let d_model = self.config.d_model;
        let num_heads = self.config.num_heads;
        let num_kv_heads = self.config.num_kv_heads;
        let head_dim = self.config.effective_head_dim();
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let ffn_dim = self.config.ffn_hidden_dim;
        let vocab_size = self.config.vocab_size;
        let kv_cap = total_len.max(1);

        cuda_nn::with_vram_session(gpu_id, |sess| {
            let mut k_caches = Vec::with_capacity(c.layers.len());
            let mut v_caches = Vec::with_capacity(c.layers.len());
            for _ in 0..c.layers.len() {
                k_caches.push(sess.alloc_f32(kv_cap * kv_dim)?);
                v_caches.push(sess.alloc_f32(kv_cap * kv_dim)?);
            }
            let d_k_bhsd_full = if num_kv_heads > 1 {
                Some(sess.alloc_f32(kv_cap * kv_dim)?)
            } else {
                None
            };
            let d_v_bhsd_full = if num_kv_heads > 1 {
                Some(sess.alloc_f32(kv_cap * kv_dim)?)
            } else {
                None
            };
            Ok(CudaCompactDecodeState {
                gpu_id,
                cur_len: 0,
                k_caches,
                v_caches,
                d_h: sess.alloc_f32(d_model)?,
                d_xn: sess.alloc_f32(d_model)?,
                d_rstd: sess.alloc_f32(1)?,
                d_qk_rstd: sess.alloc_f32(num_heads.max(num_kv_heads).max(1))?,
                d_qk_tmp: if has_qk_norm {
                    Some(sess.alloc_f32(q_dim.max(kv_dim))?)
                } else {
                    None
                },
                d_lora_tmp: if max_lora_rank > 0 {
                    Some(sess.alloc_f32(max_lora_rank)?)
                } else {
                    None
                },
                d_q: sess.alloc_f32(q_dim)?,
                d_k: sess.alloc_f32(kv_dim)?,
                d_v: sess.alloc_f32(kv_dim)?,
                d_k_bhsd_full,
                d_v_bhsd_full,
                d_attn: sess.alloc_f32(q_dim)?,
                d_lse: sess.alloc_f32(num_heads)?,
                d_sub: sess.alloc_f32(d_model)?,
                d_gate: sess.alloc_f32(ffn_dim)?,
                d_up: sess.alloc_f32(ffn_dim)?,
                d_swiglu: sess.alloc_f32(ffn_dim)?,
                d_logits: sess.alloc_f32(vocab_size)?,
                host_h: vec![0.0f32; d_model],
            })
        })
        .and_then(|res| res.ok())
    }
}

#[cfg(feature = "cuda-dynamic")]
fn cuda_decode_lora_add(
    sess: &mut cuda_nn::CudaVramSession<'_>,
    adapter: Option<&crate::nn::lora::LoRAAdapterMatrix>,
    d_x: crate::backends::cuda::CuDevicePtr,
    d_out: crate::backends::cuda::CuDevicePtr,
    d_lora_tmp: Option<&CudaDeviceBuf>,
) -> OchreResult<()> {
    let (Some(a), Some(tmp)) = (adapter, d_lora_tmp) else {
        return Ok(());
    };
    let d_a = sess.upload_cached_f32(&a.a)?;
    let d_b = sess.upload_cached_f32(&a.b)?;
    let scale = a.alpha / (a.rank as f32);
    sess.sgemm_dev(
        1,
        a.rank,
        a.in_features,
        d_x,
        d_a,
        tmp.ptr(),
        false,
        true,
        1.0,
        0.0,
        DType::F32,
    )?;
    sess.sgemm_dev(
        1,
        a.out_features,
        a.rank,
        tmp.ptr(),
        d_b,
        d_out,
        false,
        true,
        scale,
        1.0,
        DType::F32,
    )
}

#[cfg(feature = "cuda-dynamic")]
fn cuda_compact_forward_tokens(
    c: &CompactWeights,
    config: &CausalLMConfig,
    lora: Option<&crate::nn::lora::CausalLMLoRA>,
    st: &mut CudaCompactDecodeState,
    token_ids: &[usize],
    logits_out: &mut [f32],
) -> OchreResult<()> {
    if token_ids.is_empty() {
        return Err(OchreError::EmptyData);
    }
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = config.ffn_hidden_dim;
    let vocab_size = config.vocab_size;
    let eps = config.norm_eps;
    let head = c.lm_head.as_ref().unwrap_or(&c.tok_embeddings);

    let res = cuda_nn::with_vram_session(st.gpu_id, |sess| {
        let d_cos = sess.upload_cached_f32(&c.rope.cos_table)?;
        let d_sin = sess.upload_cached_f32(&c.rope.sin_table)?;
        let d_final_g = sess.upload_cached_f32(&c.final_norm)?;
        let d_lm_head = sess.upload_cached_bytes(&head.data, head.qtype.to_tag() as u64)?;

        let n_toks = token_ids.len();
        for (ti, &tok_id) in token_ids.iter().enumerate() {
            let cur_pos = st.cur_len;
            let total_kv_len = cur_pos + 1;
            c.tok_embeddings.gather_row_f32(tok_id, &mut st.host_h)?;
            sess.htod_f32(&st.d_h, &st.host_h)?;

            for (l, b) in c.layers.iter().enumerate() {
                let d_an = sess.upload_cached_f32(&b.attn_norm)?;
                let d_wq =
                    sess.upload_cached_bytes(&b.q_proj.data, b.q_proj.qtype.to_tag() as u64)?;
                let d_wk =
                    sess.upload_cached_bytes(&b.k_proj.data, b.k_proj.qtype.to_tag() as u64)?;
                let d_wv =
                    sess.upload_cached_bytes(&b.v_proj.data, b.v_proj.qtype.to_tag() as u64)?;
                let d_wo =
                    sess.upload_cached_bytes(&b.o_proj.data, b.o_proj.qtype.to_tag() as u64)?;
                let d_fn = sess.upload_cached_f32(&b.ffn_norm)?;
                let d_wg =
                    sess.upload_cached_bytes(&b.w_gate.data, b.w_gate.qtype.to_tag() as u64)?;
                let d_wu = sess.upload_cached_bytes(&b.w_up.data, b.w_up.qtype.to_tag() as u64)?;
                let d_wd =
                    sess.upload_cached_bytes(&b.w_down.data, b.w_down.qtype.to_tag() as u64)?;

                let layer_lora = lora.and_then(|lm| lm.layers.get(l));
                sess.rmsnorm_fwd_dev(
                    st.d_h.ptr(),
                    d_an,
                    st.d_xn.ptr(),
                    st.d_rstd.ptr(),
                    1,
                    d_model,
                    eps,
                )?;
                sess.quant_matvec_dev(
                    d_wq,
                    st.d_xn.ptr(),
                    st.d_q.ptr(),
                    q_dim,
                    d_model,
                    b.q_proj.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.q_proj.as_ref()),
                    st.d_xn.ptr(),
                    st.d_q.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                if let Some(ref qb) = b.q_bias {
                    let d_qb = sess.upload_cached_f32(qb)?;
                    sess.add_bias_row_f32(st.d_q.ptr(), d_qb, 1, q_dim)?;
                }
                sess.quant_matvec_dev(
                    d_wk,
                    st.d_xn.ptr(),
                    st.d_k.ptr(),
                    kv_dim,
                    d_model,
                    b.k_proj.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.k_proj.as_ref()),
                    st.d_xn.ptr(),
                    st.d_k.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                if let Some(ref kb) = b.k_bias {
                    let d_kb = sess.upload_cached_f32(kb)?;
                    sess.add_bias_row_f32(st.d_k.ptr(), d_kb, 1, kv_dim)?;
                }
                sess.quant_matvec_dev(
                    d_wv,
                    st.d_xn.ptr(),
                    st.d_v.ptr(),
                    kv_dim,
                    d_model,
                    b.v_proj.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.v_proj.as_ref()),
                    st.d_xn.ptr(),
                    st.d_v.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                if let Some(ref vb) = b.v_bias {
                    let d_vb = sess.upload_cached_f32(vb)?;
                    sess.add_bias_row_f32(st.d_v.ptr(), d_vb, 1, kv_dim)?;
                }
                if let (Some(qg), Some(qk_tmp)) = (&b.q_norm, &st.d_qk_tmp) {
                    let d_qg = sess.upload_cached_f32(qg)?;
                    sess.rmsnorm_fwd_dev(
                        st.d_q.ptr(),
                        d_qg,
                        qk_tmp.ptr(),
                        st.d_qk_rstd.ptr(),
                        num_heads,
                        head_dim,
                        eps,
                    )?;
                    sess.copy_f32(qk_tmp.ptr(), st.d_q.ptr(), q_dim)?;
                }
                if let (Some(kg), Some(qk_tmp)) = (&b.k_norm, &st.d_qk_tmp) {
                    let d_kg = sess.upload_cached_f32(kg)?;
                    sess.rmsnorm_fwd_dev(
                        st.d_k.ptr(),
                        d_kg,
                        qk_tmp.ptr(),
                        st.d_qk_rstd.ptr(),
                        num_kv_heads,
                        head_dim,
                        eps,
                    )?;
                    sess.copy_f32(qk_tmp.ptr(), st.d_k.ptr(), kv_dim)?;
                }

                sess.rope(
                    st.d_q.ptr(),
                    d_cos,
                    d_sin,
                    1,
                    num_heads,
                    1,
                    head_dim,
                    cur_pos,
                    false,
                )?;
                sess.rope(
                    st.d_k.ptr(),
                    d_cos,
                    d_sin,
                    1,
                    num_kv_heads,
                    1,
                    head_dim,
                    cur_pos,
                    false,
                )?;

                sess.copy_f32(
                    st.d_k.ptr(),
                    st.k_caches[l].ptr_offset_f32(cur_pos * kv_dim),
                    kv_dim,
                )?;
                sess.copy_f32(
                    st.d_v.ptr(),
                    st.v_caches[l].ptr_offset_f32(cur_pos * kv_dim),
                    kv_dim,
                )?;

                let (k_sdpa_ptr, v_sdpa_ptr) = match (&st.d_k_bhsd_full, &st.d_v_bhsd_full) {
                    (Some(kf), Some(vf)) => {
                        sess.bshd_to_bhsd_dev(
                            st.k_caches[l].ptr(),
                            kf.ptr(),
                            1,
                            total_kv_len,
                            num_kv_heads,
                            head_dim,
                        )?;
                        sess.bshd_to_bhsd_dev(
                            st.v_caches[l].ptr(),
                            vf.ptr(),
                            1,
                            total_kv_len,
                            num_kv_heads,
                            head_dim,
                        )?;
                        (kf.ptr(), vf.ptr())
                    }
                    _ => (st.k_caches[l].ptr(), st.v_caches[l].ptr()),
                };

                sess.flash_sdpa_fwd(
                    st.d_q.ptr(),
                    k_sdpa_ptr,
                    v_sdpa_ptr,
                    st.d_attn.ptr(),
                    st.d_lse.ptr(),
                    1,
                    num_heads,
                    num_kv_heads,
                    1,
                    total_kv_len,
                    head_dim,
                    true,
                    cur_pos,
                )?;
                sess.quant_matvec_dev(
                    d_wo,
                    st.d_attn.ptr(),
                    st.d_sub.ptr(),
                    d_model,
                    q_dim,
                    b.o_proj.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.o_proj.as_ref()),
                    st.d_attn.ptr(),
                    st.d_sub.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                if let Some(ref ob) = b.o_bias {
                    let d_ob = sess.upload_cached_f32(ob)?;
                    sess.add_bias_row_f32(st.d_sub.ptr(), d_ob, 1, d_model)?;
                }
                sess.add_inplace_dev_f32(st.d_h.ptr(), st.d_sub.ptr(), d_model)?;

                sess.rmsnorm_fwd_dev(
                    st.d_h.ptr(),
                    d_fn,
                    st.d_xn.ptr(),
                    st.d_rstd.ptr(),
                    1,
                    d_model,
                    eps,
                )?;
                sess.quant_matvec_dev(
                    d_wg,
                    st.d_xn.ptr(),
                    st.d_gate.ptr(),
                    ffn_dim,
                    d_model,
                    b.w_gate.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.gate_proj.as_ref()),
                    st.d_xn.ptr(),
                    st.d_gate.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                sess.quant_matvec_dev(
                    d_wu,
                    st.d_xn.ptr(),
                    st.d_up.ptr(),
                    ffn_dim,
                    d_model,
                    b.w_up.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.up_proj.as_ref()),
                    st.d_xn.ptr(),
                    st.d_up.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                sess.swiglu_fwd(st.d_gate.ptr(), st.d_up.ptr(), st.d_swiglu.ptr(), ffn_dim)?;
                sess.quant_matvec_dev(
                    d_wd,
                    st.d_swiglu.ptr(),
                    st.d_sub.ptr(),
                    d_model,
                    ffn_dim,
                    b.w_down.qtype,
                )?;
                cuda_decode_lora_add(
                    sess,
                    layer_lora.and_then(|ll| ll.down_proj.as_ref()),
                    st.d_swiglu.ptr(),
                    st.d_sub.ptr(),
                    st.d_lora_tmp.as_ref(),
                )?;
                sess.add_inplace_dev_f32(st.d_h.ptr(), st.d_sub.ptr(), d_model)?;
            }

            st.cur_len = total_kv_len;

            if ti + 1 == n_toks {
                sess.rmsnorm_fwd_dev(
                    st.d_h.ptr(),
                    d_final_g,
                    st.d_xn.ptr(),
                    st.d_rstd.ptr(),
                    1,
                    d_model,
                    eps,
                )?;
                sess.quant_matvec_dev(
                    d_lm_head,
                    st.d_xn.ptr(),
                    st.d_logits.ptr(),
                    vocab_size,
                    d_model,
                    head.qtype,
                )?;
                sess.dtoh_f32(logits_out, &st.d_logits)?;
            }
        }
        Ok(())
    });
    match res {
        Some(r) => r,
        None => Err(OchreError::DeviceError(
            "CUDA VRAM session unavailable during compact decode ( >_< )".to_string(),
        )),
    }
}

/// Incremental streaming token generation session for [`CausalLM`] (*≧ω≦*).
pub struct DecodeSession {
    model: CausalLM,
    caches: Vec<KVCache>,
    scratch: DecodeScratch,
    /// Tokens already produced by the VRAM-resident fast path, drained one per `next_token` call.
    precomputed: Option<std::collections::VecDeque<usize>>,
    #[cfg(feature = "cuda-dynamic")]
    cuda_compact: Option<CudaCompactDecodeState>,
    #[cfg(feature = "tpu-pjrt")]
    tpu_compact: Option<crate::nn::tpu_llm::TpuCompactDecodeState>,
    prompt_ids: Vec<usize>,
    stop_token_ids: Vec<usize>,
    pub max_new_tokens: usize,
    pub generated_count: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: FastRng,
    sample_buf: Vec<(usize, f32)>,
    logits: Vec<f32>,
    pending_token: Option<usize>,
    prefilled: bool,
    finished: bool,
}

impl DecodeSession {
    /// Generates and returns the next sampled token ID, or `None` when complete or a stop token is hit.
    pub fn next_token(&mut self) -> OchreResult<Option<usize>> {
        if self.finished || self.generated_count >= self.max_new_tokens {
            self.finished = true;
            return Ok(None);
        }
        if let Some(queue) = self.precomputed.as_mut() {
            let next = queue.pop_front();
            match next {
                Some(_) => self.generated_count += 1,
                None => self.finished = true,
            }
            return Ok(next);
        }

        let d_model = self.model.config.d_model;
        let is_prefill = !self.prefilled;

        match &self.model.weights {
            CausalLMWeights::Trainable(t) => {
                if let DecodeScratch::Compact(_) = self.scratch {
                    let max_tok = self.prompt_ids.len().max(1);
                    self.scratch = DecodeScratch::Trainable {
                        h: vec![0.0f32; max_tok * d_model],
                        norm_buf: vec![0.0f32; max_tok * d_model],
                        sub_buf: vec![0.0f32; max_tok * d_model],
                    };
                }
                let DecodeScratch::Trainable {
                    h,
                    norm_buf,
                    sub_buf,
                } = &mut self.scratch
                else {
                    return Err(OchreError::General("Invalid DecodeScratch state".into()));
                };

                let seq_len = if is_prefill { self.prompt_ids.len() } else { 1 };
                if is_prefill {
                    t.tok_embeddings
                        .forward_raw(&self.prompt_ids, &mut h[..seq_len * d_model])?;
                } else {
                    let prev = self.pending_token.ok_or_else(|| {
                        OchreError::General("DecodeSession missing previous token ( >_< )".into())
                    })?;
                    t.tok_embeddings.forward_raw(&[prev], &mut h[..d_model])?;
                }

                for (i, block) in t.layers.iter().enumerate() {
                    block.forward_raw_with_lora(
                        &mut h[..seq_len * d_model],
                        &mut norm_buf[..seq_len * d_model],
                        &mut sub_buf[..seq_len * d_model],
                        1,
                        seq_len,
                        Some(&mut self.caches[i]),
                        self.model.lora.as_ref().and_then(|l| l.layers.get(i)),
                    )?;
                }
                let last_h = &h[(seq_len - 1) * d_model..seq_len * d_model];
                let norm_last = if t.final_norm.device == DeviceType::Cpu {
                    rmsnorm_into_cpu(
                        last_h,
                        &t.final_norm.gamma.data,
                        1,
                        d_model,
                        t.final_norm.eps,
                        &mut norm_buf[..d_model],
                    );
                    &norm_buf[..d_model]
                } else {
                    let (final_h, _) = t.final_norm.forward_raw(last_h, 1)?;
                    norm_buf[..d_model].copy_from_slice(&final_h);
                    &norm_buf[..d_model]
                };
                if self.model.config.tie_word_embeddings {
                    sgemm(
                        1,
                        self.model.config.vocab_size,
                        d_model,
                        norm_last,
                        &t.tok_embeddings.weight.data,
                        &mut self.logits,
                        false,
                        true,
                        1.0,
                        0.0,
                    )?;
                } else {
                    t.lm_head.forward_raw(norm_last, 1, &mut self.logits)?;
                }
            }
            CausalLMWeights::Compact(c) => {
                #[allow(unused_mut)]
                let mut handled_accel = false;
                #[cfg(feature = "cuda-dynamic")]
                if let Some(ref mut cuda_st) = self.cuda_compact {
                    handled_accel = true;
                    if is_prefill {
                        cuda_compact_forward_tokens(
                            c,
                            &self.model.config,
                            self.model.lora.as_ref(),
                            cuda_st,
                            &self.prompt_ids,
                            &mut self.logits,
                        )?;
                    } else {
                        let prev = self.pending_token.ok_or_else(|| {
                            OchreError::General(
                                "DecodeSession missing previous token ( >_< )".into(),
                            )
                        })?;
                        cuda_compact_forward_tokens(
                            c,
                            &self.model.config,
                            self.model.lora.as_ref(),
                            cuda_st,
                            &[prev],
                            &mut self.logits,
                        )?;
                    }
                }
                #[cfg(feature = "tpu-pjrt")]
                if !handled_accel && let Some(ref mut tpu_st) = self.tpu_compact {
                    handled_accel = true;
                    if is_prefill {
                        crate::nn::tpu_llm::tpu_compact_forward_tokens(
                            c,
                            &self.model.config,
                            tpu_st,
                            &self.prompt_ids,
                            &mut self.logits,
                        )?;
                    } else {
                        let prev = self.pending_token.ok_or_else(|| {
                            OchreError::General(
                                "DecodeSession missing previous token ( >_< )".into(),
                            )
                        })?;
                        crate::nn::tpu_llm::tpu_compact_forward_tokens(
                            c,
                            &self.model.config,
                            tpu_st,
                            &[prev],
                            &mut self.logits,
                        )?;
                    }
                }
                if !handled_accel {
                    let DecodeScratch::Compact(ref mut cs) = self.scratch else {
                        return Err(OchreError::General("Invalid DecodeScratch state".into()));
                    };
                    if is_prefill {
                        compact_forward_sequence(
                            c,
                            &self.model.config,
                            &self.model.device,
                            &self.prompt_ids,
                            Some(&mut self.caches),
                            cs,
                            &mut self.logits,
                            false,
                            self.model.lora.as_ref(),
                        )?;
                    } else {
                        let prev = self.pending_token.ok_or_else(|| {
                            OchreError::General(
                                "DecodeSession missing previous token ( >_< )".into(),
                            )
                        })?;
                        compact_forward_sequence(
                            c,
                            &self.model.config,
                            &self.model.device,
                            &[prev],
                            Some(&mut self.caches),
                            cs,
                            &mut self.logits,
                            false,
                            self.model.lora.as_ref(),
                        )?;
                    }
                }
            }
        }

        self.prefilled = true;
        let next_tok = sample_next_token(
            &self.logits,
            self.temperature,
            self.top_k,
            self.top_p,
            &mut self.rng,
            &mut self.sample_buf,
        );
        if self.stop_token_ids.contains(&next_tok) {
            self.finished = true;
            return Ok(None);
        }
        self.pending_token = Some(next_tok);
        self.generated_count += 1;
        if self.generated_count >= self.max_new_tokens {
            self.finished = true;
        }
        Ok(Some(next_tok))
    }

    /// Resets the KV caches and decode cursor so the session can be re-run from the prompt.
    pub fn reset(&mut self) {
        for c in &mut self.caches {
            c.reset();
        }
        self.generated_count = 0;
        self.pending_token = None;
        self.prefilled = false;
        self.finished = self.max_new_tokens == 0;
    }
}

fn sample_next_token(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut FastRng,
    candidates: &mut Vec<(usize, f32)>,
) -> usize {
    if temperature <= 1e-6 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx;
    }

    let inv_t = 1.0f32 / temperature;
    candidates.clear();
    candidates.extend(logits.iter().enumerate().map(|(i, &v)| (i, v * inv_t)));

    if top_k > 0 && top_k < candidates.len() {
        candidates.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        candidates.truncate(top_k);
    }
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = candidates[0].1;
    let mut sum_exp = 0.0f64;
    for (_, val) in candidates.iter_mut() {
        let e = ((*val - max_l) as f64).exp();
        *val = e as f32;
        sum_exp += e;
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return candidates[0].0;
    }
    let inv_sum = 1.0f64 / sum_exp;
    for (_, val) in candidates.iter_mut() {
        *val = ((*val as f64) * inv_sum) as f32;
    }

    if top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for (_, p) in candidates.iter() {
            cum += *p as f64;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        let renorm: f64 = candidates.iter().map(|(_, p)| *p as f64).sum();
        if renorm > 0.0 {
            let inv_renorm = 1.0f64 / renorm;
            for (_, p) in candidates.iter_mut() {
                *p = ((*p as f64) * inv_renorm) as f32;
            }
        }
    }

    let u = rng.next_f32() as f64;
    let mut acc = 0.0f64;
    for &(idx, p) in candidates.iter() {
        acc += p as f64;
        if u <= acc {
            return idx;
        }
    }
    candidates[candidates.len() - 1].0
}

fn dtype_to_tag(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => 0,
        DType::BF16 => 1,
        DType::F16 => 2,
    }
}

fn tag_to_dtype(tag: u8) -> OchreResult<DType> {
    match tag {
        0 => Ok(DType::F32),
        1 => Ok(DType::BF16),
        2 => Ok(DType::F16),
        _ => Err(OchreError::CorruptedDitFile),
    }
}

fn kv_dtype_to_tag(dt: KVCacheDType) -> u8 {
    match dt {
        KVCacheDType::F32 => 0,
        KVCacheDType::F16 => 1,
        KVCacheDType::Q8_0 => 2,
    }
}

fn tag_to_kv_dtype(tag: u8) -> OchreResult<KVCacheDType> {
    match tag {
        0 => Ok(KVCacheDType::F32),
        1 => Ok(KVCacheDType::F16),
        2 => Ok(KVCacheDType::Q8_0),
        _ => Err(OchreError::CorruptedDitFile),
    }
}

fn write_rope_scaling_stream<W: std::io::Write>(
    w: &mut StreamWriter<W>,
    scaling: &RopeScaling,
) -> OchreResult<()> {
    match scaling {
        RopeScaling::None => w.write_u8(0),
        RopeScaling::Linear { factor } => {
            w.write_u8(1)?;
            w.write_f32(*factor)
        }
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            w.write_u8(2)?;
            w.write_f32(*factor)?;
            w.write_f32(*low_freq_factor)?;
            w.write_f32(*high_freq_factor)?;
            w.write_usize(*original_max_position_embeddings)
        }
    }
}

fn read_rope_scaling_stream<R: std::io::Read>(r: &mut StreamReader<R>) -> OchreResult<RopeScaling> {
    match r.read_u8()? {
        0 => Ok(RopeScaling::None),
        1 => Ok(RopeScaling::Linear {
            factor: r.read_f32()?,
        }),
        2 => Ok(RopeScaling::Llama3 {
            factor: r.read_f32()?,
            low_freq_factor: r.read_f32()?,
            high_freq_factor: r.read_f32()?,
            original_max_position_embeddings: r.read_usize()?,
        }),
        _ => Err(OchreError::CorruptedDitFile),
    }
}

fn write_quant_matrix_stream<W: std::io::Write>(
    w: &mut StreamWriter<W>,
    mat: &QuantizedMatrix,
) -> OchreResult<()> {
    w.write_usize(mat.rows)?;
    w.write_usize(mat.cols)?;
    w.write_u8(mat.qtype.to_tag())?;
    w.write_bytes(&mat.data)
}

fn read_quant_matrix_stream<R: std::io::Read>(
    r: &mut StreamReader<R>,
) -> OchreResult<QuantizedMatrix> {
    let rows = r.read_usize()?;
    let cols = r.read_usize()?;
    let qtype = QuantType::from_tag(r.read_u8()?).map_err(|_| OchreError::CorruptedDitFile)?;
    let data = r.read_bytes()?;
    QuantizedMatrix::from_raw(rows, cols, qtype, data)
}

fn write_opt_f32_stream<W: std::io::Write>(
    w: &mut StreamWriter<W>,
    opt: &Option<Vec<f32>>,
) -> OchreResult<()> {
    match opt {
        Some(v) => {
            w.write_bool(true)?;
            w.write_f32_slice(v)
        }
        None => w.write_bool(false),
    }
}

fn read_opt_f32_stream<R: std::io::Read>(r: &mut StreamReader<R>) -> OchreResult<Option<Vec<f32>>> {
    if r.read_bool()? {
        Ok(Some(r.read_f32_vec()?))
    } else {
        Ok(None)
    }
}

fn write_linear_stream<W: std::io::Write>(
    w: &mut StreamWriter<W>,
    lin: &Linear,
) -> OchreResult<()> {
    w.write_f32_slice(&lin.weight.data)?;
    match &lin.bias {
        Some(b) => {
            w.write_bool(true)?;
            w.write_f32_slice(&b.data)
        }
        None => w.write_bool(false),
    }
}

fn read_linear_stream<R: std::io::Read>(
    r: &mut StreamReader<R>,
    in_features: usize,
    out_features: usize,
    dtype: DType,
    device: &DeviceType,
) -> OchreResult<Linear> {
    let w_data = r.read_f32_vec()?;
    let weight = Tensor::parameter(
        w_data,
        vec![out_features, in_features],
        dtype,
        device.clone(),
    )?;
    let bias = if r.read_bool()? {
        let b_data = r.read_f32_vec()?;
        Some(Tensor::parameter(
            b_data,
            vec![out_features],
            dtype,
            device.clone(),
        )?)
    } else {
        None
    };
    Linear::from_weights(weight, bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::autograd::{AutogradTape, with_no_grad};

    #[test]
    fn test_swiglu_and_feedforward_finite_diff_grad_check() {
        AutogradTape::clear();
        let swiglu = SwiGLU::new(4, 6, true, DType::F32, DeviceType::Cpu, 11).unwrap();
        let x = Tensor::parameter(
            vec![0.4, -0.8, 1.1, -0.2, 0.3, 0.9, -0.5, 0.7],
            vec![2, 4],
            DType::F32,
            DeviceType::Cpu,
        )
        .unwrap();
        let w = Tensor::new(
            vec![0.6, -0.4, 0.9, 0.2, -0.3, 0.8, -0.7, 0.5],
            vec![2, 4],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();

        let y_sg = swiglu.forward(&x).unwrap();
        let mut raw_sg = vec![0.0f32; 8];
        swiglu.forward_raw(&x.data, 2, &mut raw_sg).unwrap();
        for (&a, &b) in y_sg.data.iter().zip(raw_sg.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let grads_sg = y_sg.mul(&w).unwrap().sum(None).unwrap().backward().unwrap();
        let dx_sg = grads_sg.get(x.node_id.unwrap()).unwrap();
        let eps = 1e-3f32;
        for i in 0..x.numel() {
            let mut xp = x.data.clone();
            let mut xm = x.data.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = with_no_grad(|| {
                let tp = Tensor::new(xp, vec![2, 4], DType::F32, DeviceType::Cpu, false).unwrap();
                let tm = Tensor::new(xm, vec![2, 4], DType::F32, DeviceType::Cpu, false).unwrap();
                let lp = swiglu
                    .forward(&tp)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                let lm = swiglu
                    .forward(&tm)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (lp.data[0] - lm.data[0]) / (2.0 * eps)
            });
            assert!(
                (dx_sg[i] - num).abs() < 5e-3,
                "SwiGLU dx[{i}] mismatch: {} vs {num}",
                dx_sg[i]
            );
        }

        AutogradTape::clear();
        let ffn = FeedForward::new(4, 6, true, DType::F32, DeviceType::Cpu, 23).unwrap();
        let x2 =
            Tensor::parameter(x.data.clone(), vec![2, 4], DType::F32, DeviceType::Cpu).unwrap();
        let y_ff = ffn.forward(&x2).unwrap();
        let mut raw_ff = vec![0.0f32; 8];
        ffn.forward_raw(&x2.data, 2, &mut raw_ff).unwrap();
        for (&a, &b) in y_ff.data.iter().zip(raw_ff.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let grads_ff = y_ff.mul(&w).unwrap().sum(None).unwrap().backward().unwrap();
        let dx_ff = grads_ff.get(x2.node_id.unwrap()).unwrap();
        for i in 0..x2.numel() {
            let mut xp = x2.data.clone();
            let mut xm = x2.data.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = with_no_grad(|| {
                let tp = Tensor::new(xp, vec![2, 4], DType::F32, DeviceType::Cpu, false).unwrap();
                let tm = Tensor::new(xm, vec![2, 4], DType::F32, DeviceType::Cpu, false).unwrap();
                let lp = ffn
                    .forward(&tp)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                let lm = ffn
                    .forward(&tm)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (lp.data[0] - lm.data[0]) / (2.0 * eps)
            });
            assert!(
                (dx_ff[i] - num).abs() < 5e-3,
                "FeedForward dx[{i}] mismatch: {} vs {num}",
                dx_ff[i]
            );
        }
    }

    #[test]
    fn test_encoder_and_decoder_autograd() {
        AutogradTape::clear();
        let enc = TransformerEncoder::new(
            2,
            8,
            2,
            16,
            1e-5,
            true,
            true,
            DType::F32,
            DeviceType::Cpu,
            7,
        )
        .unwrap();
        let src = Tensor::randn_with(
            vec![1, 4, 8],
            0.0,
            0.5,
            DType::F32,
            DeviceType::Cpu,
            3,
            true,
        );
        let mem = enc.forward(&src).unwrap();
        assert_eq!(mem.shape, vec![1, 4, 8]);

        let dec = TransformerDecoder::new(
            2,
            8,
            2,
            16,
            1e-5,
            true,
            true,
            false,
            true,
            DType::F32,
            DeviceType::Cpu,
            19,
        )
        .unwrap();
        let tgt = Tensor::randn_with(
            vec![1, 3, 8],
            0.0,
            0.5,
            DType::F32,
            DeviceType::Cpu,
            5,
            true,
        );
        let out = dec.forward(&tgt, Some(&mem), None).unwrap();
        assert_eq!(out.shape, vec![1, 3, 8]);
        let grads = out.mean(None).unwrap().backward().unwrap();
        assert!(grads.get(src.node_id.unwrap()).is_some());
        assert!(grads.get(tgt.node_id.unwrap()).is_some());
    }

    #[test]
    fn test_causallm_kv_cache_generate_and_dit_roundtrip() {
        let cfg = CausalLMConfig {
            vocab_size: 32,
            d_model: 16,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            ffn_hidden_dim: 32,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            dtype: DType::F32,
            ..Default::default()
        };
        let lm = CausalLM::new(cfg.clone(), DeviceType::Cpu, 42).unwrap();

        let prompt = [1usize, 5, 12, 3, 9];
        let full_logits = with_no_grad(|| lm.forward_ids(&prompt, 1, prompt.len(), None).unwrap());
        assert_eq!(full_logits.shape, vec![1, prompt.len(), cfg.vocab_size]);

        let mut caches = lm.new_kv_caches(1).unwrap();
        let prefill_logits = with_no_grad(|| {
            lm.forward_ids(&prompt[..3], 1, 3, Some(&mut caches))
                .unwrap()
        });
        let step1_logits = with_no_grad(|| {
            lm.forward_ids(&prompt[3..4], 1, 1, Some(&mut caches))
                .unwrap()
        });
        let step2_logits = with_no_grad(|| {
            lm.forward_ids(&prompt[4..5], 1, 1, Some(&mut caches))
                .unwrap()
        });
        let mut combined = prefill_logits.data.clone();
        combined.extend_from_slice(&step1_logits.data);
        combined.extend_from_slice(&step2_logits.data);
        let max_err = full_logits
            .data
            .iter()
            .zip(combined.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "CausalLM KVCache parity max_err={max_err}");

        // Generation test (greedy and top-k/top-p)
        let gen_greedy = lm.generate(&[1, 5, 12], 5, 0.0, 0, 1.0, 7).unwrap();
        assert_eq!(gen_greedy.len(), 8);
        assert_eq!(&gen_greedy[..3], &[1, 5, 12]);
        assert!(gen_greedy.iter().all(|&id| id < cfg.vocab_size));

        let gen_sampled = lm.generate(&[1, 5, 12], 4, 0.8, 8, 0.9, 99).unwrap();
        assert_eq!(gen_sampled.len(), 7);
        assert!(gen_sampled.iter().all(|&id| id < cfg.vocab_size));

        // .dit save/load round-trip
        let bytes = lm.to_dit_bytes();
        assert_eq!(&bytes[0..4], b"DIT\x01");
        assert_eq!(bytes[4], TAG_NN_TRANSFORMER_LM);

        let loaded = CausalLM::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.config, lm.config);
        let loaded_logits =
            with_no_grad(|| loaded.forward_ids(&prompt, 1, prompt.len(), None).unwrap());
        let roundtrip_err = full_logits
            .data
            .iter()
            .zip(loaded_logits.data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(roundtrip_err < 1e-6);

        let loaded_greedy = loaded.generate(&[1, 5, 12], 5, 0.0, 0, 1.0, 7).unwrap();
        assert_eq!(gen_greedy, loaded_greedy);

        // GPU dispatch (runs generate_cuda_vram on CUDA hosts or falls back cleanly to CPU)
        let lm_gpu = CausalLM::from_dit_bytes(&bytes, DeviceType::Gpu(0)).unwrap();
        let gpu_greedy = lm_gpu.generate(&[1, 5, 12], 5, 0.0, 0, 1.0, 7).unwrap();
        assert_eq!(gpu_greedy, gen_greedy);
    }

    #[test]
    fn test_causallm_train_steps_parity_and_loss_reduction() {
        use crate::nn::losses::CrossEntropyLoss;
        use crate::nn::optim::{AdamW, clip_grad_store_norm_};

        let cfg = CausalLMConfig {
            vocab_size: 16,
            d_model: 8,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            ffn_hidden_dim: 16,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            dtype: DType::F32,
            ..Default::default()
        };

        let mut lm_fast = CausalLM::new(cfg.clone(), DeviceType::Cpu, 123).unwrap();
        let mut lm_ref = lm_fast.clone();

        let batch = 2usize;
        let seq_len = 5usize;
        let input_ids = [1usize, 3, 5, 7, 9, 2, 4, 6, 8, 10];
        let targets = [3usize, 5, 7, 9, 11, 4, 6, 8, 10, 12];
        let steps = 8usize;
        let lr = 0.03f32;
        let wd = 0.01f32;

        let fast_losses = lm_fast
            .train_steps(
                &input_ids,
                &targets,
                batch,
                seq_len,
                steps,
                lr,
                wd,
                Some(1.0),
            )
            .unwrap();
        assert_eq!(fast_losses.len(), steps);

        let ce = CrossEntropyLoss::default();
        let mut adamw = AdamW::with_lr(lr, wd, DeviceType::Cpu).unwrap();
        let mut ref_losses = Vec::with_capacity(steps);
        for _ in 0..steps {
            AutogradTape::clear();
            let logits = lm_ref
                .forward_ids(&input_ids, batch, seq_len, None)
                .unwrap();
            let loss_t = ce.forward_tensor(&logits, &targets).unwrap();
            ref_losses.push(loss_t.data[0]);
            let mut grads = loss_t.backward().unwrap();
            let mut params = lm_ref.parameters_mut();
            let node_ids: Vec<usize> = params.iter().filter_map(|p| p.node_id).collect();
            clip_grad_store_norm_(&mut grads, &node_ids, 1.0);
            adamw.step(&mut params, &grads).unwrap();
        }

        for (step, (&fl, &rl)) in fast_losses.iter().zip(ref_losses.iter()).enumerate() {
            assert!(
                (fl - rl).abs() < 2e-4,
                "CausalLM::train_steps loss mismatch at step {step}: {fl} vs {rl}"
            );
        }

        let fast_params = lm_fast.parameters();
        let ref_params = lm_ref.parameters();
        assert_eq!(fast_params.len(), ref_params.len());
        for (pi, (fp, rp)) in fast_params.iter().zip(ref_params.iter()).enumerate() {
            let max_diff = fp
                .data
                .iter()
                .zip(rp.data.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-4,
                "CausalLM::train_steps param[{pi}] max_diff={max_diff}"
            );
        }

        // Loss reduction + GPU fallback test
        let mut lm_gpu = CausalLM::new(cfg, DeviceType::Gpu(0), 123).unwrap();
        let gpu_losses = lm_gpu
            .train_steps(
                &input_ids,
                &targets,
                batch,
                seq_len,
                25,
                0.05,
                0.0,
                Some(1.0),
            )
            .unwrap();
        assert_eq!(gpu_losses.len(), 25);
        assert!(gpu_losses.iter().all(|v| v.is_finite()));
        assert!(
            gpu_losses[24] < gpu_losses[0],
            "expected loss to drop: {} -> {}",
            gpu_losses[0],
            gpu_losses[24]
        );
    }

    #[test]
    fn test_causallm_train_steps_validation_errors() {
        let cfg = CausalLMConfig {
            vocab_size: 8,
            d_model: 4,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            ffn_hidden_dim: 8,
            max_seq_len: 8,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            dtype: DType::F32,
            ..Default::default()
        };
        let mut lm = CausalLM::new(cfg, DeviceType::Cpu, 1).unwrap();
        assert!(
            lm.train_steps(&[0, 1], &[1, 2], 1, 2, 0, 0.01, 0.0, None)
                .is_err()
        );
        assert!(
            lm.train_steps(&[0, 1], &[1, 2], 1, 2, 2, -0.1, 0.0, None)
                .is_err()
        );
        assert!(
            lm.train_steps(&[0, 1], &[1], 1, 2, 2, 0.01, 0.0, None)
                .is_err()
        );
        assert!(
            lm.train_steps(&[0, 8], &[1, 2], 1, 2, 2, 0.01, 0.0, None)
                .is_err()
        );
        assert!(
            lm.train_steps(&[0, 1], &[1, 8], 1, 2, 2, 0.01, 0.0, None)
                .is_err()
        );
    }

    #[test]
    fn test_compact_causallm_qwen3_features_decode_session_and_tag103_stream() {
        let cfg = CausalLMConfig {
            vocab_size: 64,
            d_model: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16, // decoupled head_dim (4 * 16 = 64 != d_model=32, Qwen3-style)
            ffn_hidden_dim: 64,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            dtype: DType::BF16,
            tie_word_embeddings: true,
            qkv_bias: true,
            qk_norm: true,
            rope_scaling: RopeScaling::Llama3 {
                factor: 2.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 32,
            },
            rope_interleaved: true,
            kv_dtype: KVCacheDType::Q8_0,
        };
        cfg.validate().unwrap();

        let make_qm = |rows: usize, cols: usize, qt: QuantType, seed: usize| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i + seed * 17) as f32) * 0.21).sin() * 0.15)
                .collect();
            QuantizedMatrix::quantize_from_f32(&data, rows, cols, qt).unwrap()
        };

        let rope = RoPE::new_with_options(
            cfg.effective_head_dim(),
            cfg.max_seq_len,
            cfg.rope_theta,
            cfg.rope_scaling.clone(),
            cfg.rope_interleaved,
        )
        .unwrap();

        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            layers.push(CompactBlock {
                attn_norm: vec![1.0; cfg.d_model],
                q_proj: make_qm(q_dim, cfg.d_model, QuantType::Q8_0, l * 10 + 1),
                q_bias: Some(vec![0.02; q_dim]),
                k_proj: make_qm(kv_dim, cfg.d_model, QuantType::Q8_0, l * 10 + 2),
                k_bias: Some(vec![-0.01; kv_dim]),
                v_proj: make_qm(kv_dim, cfg.d_model, QuantType::Q8_0, l * 10 + 3),
                v_bias: Some(vec![0.005; kv_dim]),
                o_proj: make_qm(cfg.d_model, q_dim, QuantType::Q8_0, l * 10 + 4),
                o_bias: None,
                q_norm: Some(vec![1.05; cfg.head_dim]),
                k_norm: Some(vec![0.95; cfg.head_dim]),
                ffn_norm: vec![1.0; cfg.d_model],
                w_gate: make_qm(cfg.ffn_hidden_dim, cfg.d_model, QuantType::Q8_0, l * 10 + 5),
                w_up: make_qm(cfg.ffn_hidden_dim, cfg.d_model, QuantType::Q8_0, l * 10 + 6),
                w_down: make_qm(cfg.d_model, cfg.ffn_hidden_dim, QuantType::Q8_0, l * 10 + 7),
            });
        }

        let compact = CompactWeights {
            tok_embeddings: make_qm(cfg.vocab_size, cfg.d_model, QuantType::F16, 99),
            layers,
            final_norm: vec![1.0; cfg.d_model],
            lm_head: None,
            rope,
        };

        let tok_vocab: Vec<String> = (0..cfg.vocab_size).map(|i| format!("t{i}")).collect();
        let tok = BpeTokenizer::from_gguf_metadata(
            "qwen2",
            Some("qwen2"),
            tok_vocab,
            Vec::new(),
            Some(0),
            Some(1),
            None,
        )
        .unwrap();

        let lm = CausalLM::from_compact(cfg.clone(), compact, DeviceType::Cpu, Some(tok)).unwrap();
        assert!(lm.weight_bytes() > 0);
        assert!(lm.quant_summary().contains("compact["));
        assert!(lm.quant_summary().contains("tied"));

        let prompt = [2usize, 5, 11];
        let logits_t = lm.forward_ids(&prompt, 1, prompt.len(), None).unwrap();
        assert_eq!(logits_t.shape, vec![1, 3, cfg.vocab_size]);

        // DecodeSession greedy vs generate_with_options parity
        let mut session = lm
            .begin_decode(&prompt, 4, 0.0, 0, 1.0, &[], None, 7)
            .unwrap();
        let mut streamed = prompt.to_vec();
        while let Some(t) = session.next_token().unwrap() {
            streamed.push(t);
        }
        assert_eq!(streamed.len(), 7);
        assert!(session.next_token().unwrap().is_none());

        let generated = lm
            .generate_with_options(&prompt, 4, 0.0, 0, 1.0, &[], None, 7)
            .unwrap();
        assert_eq!(generated, streamed);

        // Stop token test
        let first_gen = streamed[3];
        let stopped = lm
            .generate_with_options(&prompt, 4, 0.0, 0, 1.0, &[first_gen], None, 7)
            .unwrap();
        assert_eq!(stopped, prompt);

        // Streaming TAG 103 .dit save_to_path / load_from_path roundtrip
        let mut path = std::env::temp_dir();
        path.push(format!("ochreml_tag103_test_{}.dit", std::process::id()));
        let path_str = path.to_string_lossy().to_string();
        lm.save_to_path(&path_str).unwrap();

        let reloaded = CausalLM::load_from_path(&path_str, DeviceType::Cpu).unwrap();
        assert_eq!(reloaded.config, lm.config);
        assert!(reloaded.embedded_tokenizer.is_some());
        let reloaded_gen = reloaded
            .generate_with_options(&prompt, 4, 0.0, 0, 1.0, &[], None, 7)
            .unwrap();
        assert_eq!(reloaded_gen, streamed);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_causallm_train_steps_with_options_checkpoint_accum_tied_ddp_parity() {
        let cfg = CausalLMConfig {
            vocab_size: 16,
            d_model: 8,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            ffn_hidden_dim: 16,
            max_seq_len: 16,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            dtype: DType::F32,
            ..Default::default()
        };

        let base = CausalLM::new(cfg.clone(), DeviceType::Cpu, 77).unwrap();
        let input_ids = [1usize, 3, 5, 7, 2, 4, 6, 8];
        let targets = [3usize, 5, 7, 9, 4, 6, 8, 10];

        let opts_full = TrainStepsOptions {
            steps: 4,
            lr: 0.02,
            weight_decay: 0.01,
            grad_clip: Some(1.0),
            checkpoint: false,
            grad_accum_steps: 1,
            chunk_tokens: 3, // exercises multi-chunk ChunkedLinearCrossEntropy
            use_loss_scaler: false,
            ..Default::default()
        };
        let opts_ckpt = TrainStepsOptions {
            checkpoint: true,
            ..opts_full.clone()
        };
        let opts_accum = TrainStepsOptions {
            grad_accum_steps: 2,
            ..opts_full.clone()
        };

        let mut lm_full = base.clone();
        let mut lm_ckpt = base.clone();
        let mut lm_accum = base.clone();
        let mut lm_opt8 = base.clone();
        let mut lm_ddp = base.clone();
        let mut lm_zero2 = base;
        lm_ddp.device = DeviceType::MultiGpu(vec![0, 1]);
        lm_zero2.device = DeviceType::MultiGpu(vec![0, 1]);

        let opts_opt8 = TrainStepsOptions {
            optimizer_8bit: true,
            ..opts_full.clone()
        };
        let opts_zero2 = TrainStepsOptions {
            zero_stage: 2,
            ..opts_full.clone()
        };

        let l_full = lm_full
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_full)
            .unwrap();
        let l_ckpt = lm_ckpt
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_ckpt)
            .unwrap();
        let l_accum = lm_accum
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_accum)
            .unwrap();
        let l_opt8 = lm_opt8
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_opt8)
            .unwrap();
        let l_ddp = lm_ddp
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_full)
            .unwrap();
        let l_zero2 = lm_zero2
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_zero2)
            .unwrap();

        assert!(l_opt8.iter().all(|v| v.is_finite()));
        assert!(
            l_opt8[3] < l_opt8[0],
            "optimizer_8bit loss did not decrease"
        );
        for s in 0..4 {
            assert!(
                (l_full[s] - l_ckpt[s]).abs() < 1e-5,
                "checkpoint loss mismatch at step {s}: {} vs {}",
                l_full[s],
                l_ckpt[s]
            );
            assert!(
                (l_full[s] - l_accum[s]).abs() < 1e-5,
                "grad_accum loss mismatch at step {s}: {} vs {}",
                l_full[s],
                l_accum[s]
            );
            assert!(
                (l_full[s] - l_ddp[s]).abs() < 1e-5,
                "ddp loss mismatch at step {s}: {} vs {}",
                l_full[s],
                l_ddp[s]
            );
            assert!(
                (l_full[s] - l_zero2[s]).abs() < 1e-5,
                "zero2 loss mismatch at step {s}: {} vs {}",
                l_full[s],
                l_zero2[s]
            );
        }

        for (pi, ((pf, pc), pa)) in lm_full
            .parameters()
            .iter()
            .zip(lm_ckpt.parameters().iter())
            .zip(lm_accum.parameters().iter())
            .enumerate()
        {
            for (&vf, (&vc, &va)) in pf.data.iter().zip(pc.data.iter().zip(pa.data.iter())) {
                assert!((vf - vc).abs() < 1e-5, "ckpt param[{pi}] mismatch");
                assert!((vf - va).abs() < 1e-5, "accum param[{pi}] mismatch");
            }
        }

        // Tied embeddings + WarmupCosineLR + DynamicLossScaler
        let mut tied_cfg = cfg;
        tied_cfg.tie_word_embeddings = true;
        let mut lm_tied = CausalLM::new(tied_cfg, DeviceType::Cpu, 19).unwrap();
        let opts_tied = TrainStepsOptions {
            steps: 10,
            lr: 0.03,
            min_lr: Some(0.003),
            warmup_steps: 2,
            weight_decay: 0.0,
            grad_clip: Some(1.0),
            checkpoint: true,
            grad_accum_steps: 2,
            chunk_tokens: 2,
            use_loss_scaler: true,
            ..Default::default()
        };
        let l_tied = lm_tied
            .train_steps_with_options(&input_ids, &targets, 2, 4, &opts_tied)
            .unwrap();
        assert!(l_tied.iter().all(|v| v.is_finite()));
        assert!(l_tied[9] < l_tied[0], "tied LM loss did not decrease");
        if let CausalLMWeights::Trainable(t) = &lm_tied.weights {
            assert_eq!(t.tok_embeddings.weight.data, t.lm_head.weight.data);
        } else {
            panic!("Expected Trainable weights");
        }
    }
}
