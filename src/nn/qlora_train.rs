// OchreML QLoRA (Quantized Low-Rank Adaptation) Training Engine (*≧ω≦*)
// Memory-minimal fine-tuning for Compact (NF4/BF16/F16/F32/GGUF Q4_K/Q5_K/Q6_K/Q8_0) and Trainable
// CausalLM models with activation checkpointing, chunked linear cross-entropy, gradient
// accumulation, WarmupCosineLR, DynamicLossScaler, AdamW8bit/AdamW/Muon, and Multi-GPU DDP.

use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::attention::{
    RoPE, flash_attention_backward_into, flash_attention_forward_strided_into,
    transpose_bhsd_to_bshd_into, transpose_bshd_to_bhsd_into,
};
use crate::nn::dataset::TokenDataset;
use crate::nn::gemm_f32::sgemm;
use crate::nn::lora::{CausalLMLoRA, LayerLoRAAdapters, LoRAAdapterMatrix};
use crate::nn::losses::ChunkedLinearCrossEntropy;
use crate::nn::optim::{AdamW, AdamW8bit, DynamicLossScaler, Muon};
use crate::nn::quant::QuantizedMatrix;
use crate::nn::simd_math::{simd_silu_bwd_into, simd_silu_fwd_into};
use crate::nn::transformer::{
    CausalLM, CausalLMBlock, CausalLMConfig, CausalLMWeights, CompactBlock, add_bias_rows,
    clip_grad_vecs_inplace, compute_step_lr, rmsnorm_bwd_dx_only_cpu,
    rmsnorm_fwd_with_rstd_into_cpu, select_micro_batch, validate_lm_training_inputs,
};

#[cfg(feature = "cuda-dynamic")]
use crate::backends::cuda_nn;
#[cfg(feature = "cuda-dynamic")]
use crate::backends::nccl;
#[cfg(feature = "cuda-dynamic")]
use crate::nn::qlora_cuda::{self, QLoRABatchSource};
#[cfg(feature = "tpu-pjrt")]
use crate::nn::tpu_llm::{self, TpuLoRABatchSource};

/// Optimizer choice for QLoRA adapter updates (＾ω＾).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoRAOptimizerKind {
    /// Blockwise 8-bit AdamW (~4x smaller optimizer state).
    AdamW8bit,
    /// Standard FP32 AdamW.
    AdamW,
    /// Orthogonalized Newton-Schulz Muon for 2D LoRA matrices.
    Muon,
}

/// Hyperparameters and memory-saving options for [`train_lora_steps`] (＾▽＾).
#[derive(Clone, Debug)]
pub struct LoRATrainOptions {
    pub steps: usize,
    pub lr: f32,
    pub min_lr: Option<f32>,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: Option<f32>,
    pub checkpoint: bool,
    pub grad_accum_steps: usize,
    pub chunk_tokens: usize,
    pub optimizer: LoRAOptimizerKind,
    pub use_loss_scaler: bool,
}

impl Default for LoRATrainOptions {
    fn default() -> Self {
        Self {
            steps: 1,
            lr: 2e-4,
            min_lr: None,
            warmup_steps: 0,
            weight_decay: 0.0,
            grad_clip: Some(1.0),
            checkpoint: true,
            grad_accum_steps: 1,
            chunk_tokens: 64,
            optimizer: LoRAOptimizerKind::AdamW8bit,
            use_loss_scaler: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct LayerGradSlots {
    pub(crate) q: Option<(usize, usize)>,
    pub(crate) k: Option<(usize, usize)>,
    pub(crate) v: Option<(usize, usize)>,
    pub(crate) o: Option<(usize, usize)>,
    pub(crate) gate: Option<(usize, usize)>,
    pub(crate) up: Option<(usize, usize)>,
    pub(crate) down: Option<(usize, usize)>,
}

pub(crate) struct LoRAGradMap {
    pub(crate) layers: Vec<LayerGradSlots>,
    pub(crate) num_vecs: usize,
}

impl LoRAGradMap {
    pub(crate) fn from_lora(lora: &CausalLMLoRA) -> Self {
        let mut idx = 0usize;
        let mut layers = Vec::with_capacity(lora.layers.len());
        let mut next_pair = |present: bool| -> Option<(usize, usize)> {
            if present {
                let da = idx;
                let db = idx + 1;
                idx += 2;
                Some((da, db))
            } else {
                None
            }
        };
        for l in &lora.layers {
            layers.push(LayerGradSlots {
                q: next_pair(l.q_proj.is_some()),
                k: next_pair(l.k_proj.is_some()),
                v: next_pair(l.v_proj.is_some()),
                o: next_pair(l.o_proj.is_some()),
                gate: next_pair(l.gate_proj.is_some()),
                up: next_pair(l.up_proj.is_some()),
                down: next_pair(l.down_proj.is_some()),
            });
        }
        Self {
            layers,
            num_vecs: idx,
        }
    }

    pub(crate) fn alloc_grads(&self, lora: &CausalLMLoRA) -> Vec<Vec<f32>> {
        let mut grads = Vec::with_capacity(self.num_vecs);
        for l in &lora.layers {
            for a in [
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ]
            .into_iter()
            .flatten()
            {
                grads.push(vec![0.0f32; a.a.len()]);
                grads.push(vec![0.0f32; a.b.len()]);
            }
        }
        grads
    }
}

struct BlockActivations {
    xn1: Vec<f32>,
    rstd1: Vec<f32>,
    q_pre_norm: Vec<f32>,
    q_rstd: Vec<f32>,
    k_pre_norm: Vec<f32>,
    k_rstd: Vec<f32>,
    q_bhsd: Vec<f32>,
    k_bhsd: Vec<f32>,
    v_bhsd: Vec<f32>,
    attn_bhsd: Vec<f32>,
    lse: Vec<f32>,
    attn_bshd: Vec<f32>,
    h_mid: Vec<f32>,
    xn2: Vec<f32>,
    rstd2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu_out: Vec<f32>,
}

impl BlockActivations {
    fn new(config: &CausalLMConfig, batch: usize, seq_len: usize, with_qk_norm: bool) -> Self {
        let rows = batch * seq_len;
        let d_model = config.d_model;
        let head_dim = config.effective_head_dim();
        let q_dim = config.num_heads * head_dim;
        let kv_dim = config.num_kv_heads * head_dim;
        let ffn_dim = config.ffn_hidden_dim;
        Self {
            xn1: vec![0.0f32; rows * d_model],
            rstd1: vec![0.0f32; rows],
            q_pre_norm: if with_qk_norm {
                vec![0.0f32; rows * q_dim]
            } else {
                Vec::new()
            },
            q_rstd: if with_qk_norm {
                vec![0.0f32; rows * config.num_heads]
            } else {
                Vec::new()
            },
            k_pre_norm: if with_qk_norm {
                vec![0.0f32; rows * kv_dim]
            } else {
                Vec::new()
            },
            k_rstd: if with_qk_norm {
                vec![0.0f32; rows * config.num_kv_heads]
            } else {
                Vec::new()
            },
            q_bhsd: vec![0.0f32; rows * q_dim],
            k_bhsd: vec![0.0f32; rows * kv_dim],
            v_bhsd: vec![0.0f32; rows * kv_dim],
            attn_bhsd: vec![0.0f32; rows * q_dim],
            lse: vec![0.0f32; batch * config.num_heads * seq_len],
            attn_bshd: vec![0.0f32; rows * q_dim],
            h_mid: vec![0.0f32; rows * d_model],
            xn2: vec![0.0f32; rows * d_model],
            rstd2: vec![0.0f32; rows],
            gate: vec![0.0f32; rows * ffn_dim],
            up: vec![0.0f32; rows * ffn_dim],
            swiglu_out: vec![0.0f32; rows * ffn_dim],
        }
    }
}

struct FwdQkvTmp {
    q_bshd: Vec<f32>,
    k_bshd: Vec<f32>,
    v_bshd: Vec<f32>,
}

impl FwdQkvTmp {
    fn new(config: &CausalLMConfig, batch: usize, seq_len: usize) -> Self {
        let rows = batch * seq_len;
        let head_dim = config.effective_head_dim();
        Self {
            q_bshd: vec![0.0f32; rows * config.num_heads * head_dim],
            k_bshd: vec![0.0f32; rows * config.num_kv_heads * head_dim],
            v_bshd: vec![0.0f32; rows * config.num_kv_heads * head_dim],
        }
    }
}

struct BackwardScratch {
    x_after_layers: Vec<f32>,
    final_norm_out: Vec<f32>,
    final_rstd: Vec<f32>,
    d_h: Vec<f32>,
    d_norm_tmp: Vec<f32>,
    d_norm_dx: Vec<f32>,
    d_attn_bshd: Vec<f32>,
    d_attn_bhsd: Vec<f32>,
    d_q_bhsd: Vec<f32>,
    d_k_bhsd: Vec<f32>,
    d_v_bhsd: Vec<f32>,
    d_q_bshd: Vec<f32>,
    d_k_bshd: Vec<f32>,
    d_v_bshd: Vec<f32>,
    d_qk_norm_tmp: Vec<f32>,
    d_swiglu_out: Vec<f32>,
    d_gate: Vec<f32>,
    d_up: Vec<f32>,
    ffn_tmp: Vec<f32>,
    recompute_sink: Vec<f32>,
}

impl BackwardScratch {
    fn new(config: &CausalLMConfig, batch: usize, seq_len: usize) -> Self {
        let rows = batch * seq_len;
        let d_model = config.d_model;
        let head_dim = config.effective_head_dim();
        let q_dim = config.num_heads * head_dim;
        let kv_dim = config.num_kv_heads * head_dim;
        let ffn_dim = config.ffn_hidden_dim;
        Self {
            x_after_layers: vec![0.0f32; rows * d_model],
            final_norm_out: vec![0.0f32; rows * d_model],
            final_rstd: vec![0.0f32; rows],
            d_h: vec![0.0f32; rows * d_model],
            d_norm_tmp: vec![0.0f32; rows * d_model],
            d_norm_dx: vec![0.0f32; rows * d_model],
            d_attn_bshd: vec![0.0f32; rows * q_dim],
            d_attn_bhsd: vec![0.0f32; rows * q_dim],
            d_q_bhsd: vec![0.0f32; rows * q_dim],
            d_k_bhsd: vec![0.0f32; rows * kv_dim],
            d_v_bhsd: vec![0.0f32; rows * kv_dim],
            d_q_bshd: vec![0.0f32; rows * q_dim],
            d_k_bshd: vec![0.0f32; rows * kv_dim],
            d_v_bshd: vec![0.0f32; rows * kv_dim],
            d_qk_norm_tmp: vec![0.0f32; rows * q_dim.max(kv_dim)],
            d_swiglu_out: vec![0.0f32; rows * ffn_dim],
            d_gate: vec![0.0f32; rows * ffn_dim],
            d_up: vec![0.0f32; rows * ffn_dim],
            ffn_tmp: vec![0.0f32; rows * ffn_dim],
            recompute_sink: vec![0.0f32; rows * d_model],
        }
    }
}

struct QLoRAWorkspace {
    layer_x_in: Vec<Vec<f32>>,
    acts: Vec<BlockActivations>,
    qkv_tmp: FwdQkvTmp,
    scratch: BackwardScratch,
}

impl QLoRAWorkspace {
    fn new(
        config: &CausalLMConfig,
        micro_batch: usize,
        seq_len: usize,
        checkpoint: bool,
        with_qk_norm: bool,
    ) -> Self {
        let rows = micro_batch * seq_len;
        let num_layers = config.num_layers;
        let act_count = if checkpoint { 1 } else { num_layers };
        Self {
            layer_x_in: (0..num_layers)
                .map(|_| vec![0.0f32; rows * config.d_model])
                .collect(),
            acts: (0..act_count)
                .map(|_| BlockActivations::new(config, micro_batch, seq_len, with_qk_norm))
                .collect(),
            qkv_tmp: FwdQkvTmp::new(config, micro_batch, seq_len),
            scratch: BackwardScratch::new(config, micro_batch, seq_len),
        }
    }
}

pub(crate) enum LoRAOptimizer {
    AdamW8bit(AdamW8bit),
    AdamW(AdamW),
    Muon(Muon),
}

impl LoRAOptimizer {
    pub(crate) fn new(kind: LoRAOptimizerKind, lr: f32, weight_decay: f32) -> OchreResult<Self> {
        match kind {
            LoRAOptimizerKind::AdamW8bit => {
                Ok(Self::AdamW8bit(AdamW8bit::with_lr(lr, weight_decay)?))
            }
            LoRAOptimizerKind::AdamW => Ok(Self::AdamW(AdamW::with_lr(
                lr,
                weight_decay,
                DeviceType::Cpu,
            )?)),
            LoRAOptimizerKind::Muon => Ok(Self::Muon(Muon::with_lr(lr, weight_decay)?)),
        }
    }

    pub(crate) fn set_lr(&mut self, lr: f32) {
        match self {
            Self::AdamW8bit(o) => o.set_lr(lr),
            Self::AdamW(o) => o.lr = lr,
            Self::Muon(o) => o.set_lr(lr),
        }
    }

    pub(crate) fn step_lora(
        &mut self,
        lora: &mut CausalLMLoRA,
        grads: &[Vec<f32>],
    ) -> OchreResult<()> {
        let grad_refs: Vec<&[f32]> = grads.iter().map(Vec::as_slice).collect();
        let (mut param_slices, shapes) = lora.flat_params_mut_and_shapes();
        match self {
            Self::AdamW8bit(o) => o.step_slices(&mut param_slices, &grad_refs),
            Self::AdamW(o) => o.step_slices(&mut param_slices, &grad_refs),
            Self::Muon(o) => {
                let shape_refs: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
                o.step_slices_with_shapes(&mut param_slices, &shape_refs, &grad_refs)
            }
        }
    }
}

pub(crate) enum FrozenLayerRef<'a> {
    Compact(&'a CompactBlock),
    Trainable(&'a CausalLMBlock),
}

pub(crate) enum FrozenProj<'a> {
    Quant(&'a QuantizedMatrix),
    Dense {
        weight: &'a [f32],
        rows: usize,
        cols: usize,
    },
}

impl<'a> FrozenProj<'a> {
    fn forward_nt(
        &self,
        x: &[f32],
        seq_len: usize,
        out: &mut [f32],
        device: &DeviceType,
    ) -> OchreResult<()> {
        match self {
            Self::Quant(qm) => qm.matmul_nt_f32(x, seq_len, out, device),
            Self::Dense { weight, rows, cols } => {
                sgemm(seq_len, *rows, *cols, x, weight, out, false, true, 1.0, 0.0)
            }
        }
    }

    fn backward_nn(
        &self,
        dy: &[f32],
        seq_len: usize,
        dx_out: &mut [f32],
        beta: f32,
        device: &DeviceType,
    ) -> OchreResult<()> {
        match self {
            Self::Quant(qm) => qm.matmul_nn_f32(dy, seq_len, dx_out, beta, device),
            Self::Dense { weight, rows, cols } => sgemm(
                seq_len, *cols, *rows, dy, weight, dx_out, false, false, 1.0, beta,
            ),
        }
    }
}

impl<'a> FrozenLayerRef<'a> {
    pub(crate) fn attn_norm(&self) -> &[f32] {
        match self {
            Self::Compact(b) => &b.attn_norm,
            Self::Trainable(b) => &b.attn_norm.gamma.data,
        }
    }

    pub(crate) fn ffn_norm(&self) -> &[f32] {
        match self {
            Self::Compact(b) => &b.ffn_norm,
            Self::Trainable(b) => &b.ffn_norm.gamma.data,
        }
    }

    pub(crate) fn q_bias(&self) -> Option<&[f32]> {
        match self {
            Self::Compact(b) => b.q_bias.as_deref(),
            Self::Trainable(b) => b.attn.q_proj.bias.as_ref().map(|t| t.data.as_slice()),
        }
    }

    pub(crate) fn k_bias(&self) -> Option<&[f32]> {
        match self {
            Self::Compact(b) => b.k_bias.as_deref(),
            Self::Trainable(b) => b.attn.k_proj.bias.as_ref().map(|t| t.data.as_slice()),
        }
    }

    pub(crate) fn v_bias(&self) -> Option<&[f32]> {
        match self {
            Self::Compact(b) => b.v_bias.as_deref(),
            Self::Trainable(b) => b.attn.v_proj.bias.as_ref().map(|t| t.data.as_slice()),
        }
    }

    pub(crate) fn o_bias(&self) -> Option<&[f32]> {
        match self {
            Self::Compact(b) => b.o_bias.as_deref(),
            Self::Trainable(b) => b.attn.o_proj.bias.as_ref().map(|t| t.data.as_slice()),
        }
    }

    pub(crate) fn q_norm(&self) -> Option<&[f32]> {
        match self {
            Self::Compact(b) => b.q_norm.as_deref(),
            Self::Trainable(_) => None,
        }
    }

    pub(crate) fn k_norm(&self) -> Option<&[f32]> {
        match self {
            Self::Compact(b) => b.k_norm.as_deref(),
            Self::Trainable(_) => None,
        }
    }

    pub(crate) fn q_proj(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.q_proj),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.attn.q_proj.weight.data,
                rows: b.attn.q_proj.out_features,
                cols: b.attn.q_proj.in_features,
            },
        }
    }

    pub(crate) fn k_proj(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.k_proj),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.attn.k_proj.weight.data,
                rows: b.attn.k_proj.out_features,
                cols: b.attn.k_proj.in_features,
            },
        }
    }

    pub(crate) fn v_proj(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.v_proj),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.attn.v_proj.weight.data,
                rows: b.attn.v_proj.out_features,
                cols: b.attn.v_proj.in_features,
            },
        }
    }

    pub(crate) fn o_proj(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.o_proj),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.attn.o_proj.weight.data,
                rows: b.attn.o_proj.out_features,
                cols: b.attn.o_proj.in_features,
            },
        }
    }

    pub(crate) fn w_gate(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.w_gate),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.ffn.w_gate.weight.data,
                rows: b.ffn.w_gate.out_features,
                cols: b.ffn.w_gate.in_features,
            },
        }
    }

    pub(crate) fn w_up(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.w_up),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.ffn.w_up.weight.data,
                rows: b.ffn.w_up.out_features,
                cols: b.ffn.w_up.in_features,
            },
        }
    }

    pub(crate) fn w_down(&self) -> FrozenProj<'a> {
        match self {
            Self::Compact(b) => FrozenProj::Quant(&b.w_down),
            Self::Trainable(b) => FrozenProj::Dense {
                weight: &b.ffn.w_down.weight.data,
                rows: b.ffn.w_down.out_features,
                cols: b.ffn.w_down.in_features,
            },
        }
    }
}

pub(crate) struct FrozenModelView<'a> {
    config: &'a CausalLMConfig,
    weights: &'a CausalLMWeights,
    rope_fallback: Option<RoPE>,
}

impl<'a> FrozenModelView<'a> {
    pub(crate) fn new(
        config: &'a CausalLMConfig,
        weights: &'a CausalLMWeights,
    ) -> OchreResult<Self> {
        let rope_fallback = match weights {
            CausalLMWeights::Compact(_) => None,
            CausalLMWeights::Trainable(t) => {
                if t.layers
                    .first()
                    .and_then(|l| l.attn.rope.as_ref())
                    .is_some()
                {
                    None
                } else {
                    Some(RoPE::new_with_options(
                        config.effective_head_dim(),
                        config.max_seq_len,
                        config.rope_theta,
                        config.rope_scaling.clone(),
                        config.rope_interleaved,
                    )?)
                }
            }
        };
        Ok(Self {
            config,
            weights,
            rope_fallback,
        })
    }

    pub(crate) fn has_qk_norm(&self) -> bool {
        match self.weights {
            CausalLMWeights::Compact(c) => c
                .layers
                .iter()
                .any(|b| b.q_norm.is_some() || b.k_norm.is_some()),
            CausalLMWeights::Trainable(_) => false,
        }
    }

    pub(crate) fn embed_tokens(&self, input_ids: &[usize], out: &mut [f32]) -> OchreResult<()> {
        let d_model = self.config.d_model;
        match self.weights {
            CausalLMWeights::Compact(c) => {
                for (t, &tok_id) in input_ids.iter().enumerate() {
                    c.tok_embeddings
                        .gather_row_f32(tok_id, &mut out[t * d_model..(t + 1) * d_model])?;
                }
                Ok(())
            }
            CausalLMWeights::Trainable(t) => t.tok_embeddings.forward_raw(input_ids, out),
        }
    }

    pub(crate) fn layer(&self, idx: usize) -> FrozenLayerRef<'a> {
        match self.weights {
            CausalLMWeights::Compact(c) => FrozenLayerRef::Compact(&c.layers[idx]),
            CausalLMWeights::Trainable(t) => FrozenLayerRef::Trainable(&t.layers[idx]),
        }
    }

    pub(crate) fn layer_rope(&self, idx: usize) -> Option<&RoPE> {
        match self.weights {
            CausalLMWeights::Compact(c) => Some(&c.rope),
            CausalLMWeights::Trainable(t) => t.layers[idx]
                .attn
                .rope
                .as_ref()
                .or(self.rope_fallback.as_ref()),
        }
    }

    pub(crate) fn final_norm(&self) -> &[f32] {
        match self.weights {
            CausalLMWeights::Compact(c) => &c.final_norm,
            CausalLMWeights::Trainable(t) => &t.final_norm.gamma.data,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head_loss_and_dhidden(
        &self,
        chunked_ce: &ChunkedLinearCrossEntropy,
        hidden: &[f32],
        targets: &[usize],
        rows: usize,
        d_hidden_out: &mut [f32],
        device: &DeviceType,
        loss_scale: f32,
    ) -> OchreResult<f32> {
        let d_model = self.config.d_model;
        let vocab_size = self.config.vocab_size;
        match self.weights {
            CausalLMWeights::Compact(c) => {
                let head = c.lm_head.as_ref().unwrap_or(&c.tok_embeddings);
                chunked_ce.forward_backward_quant(
                    hidden,
                    head,
                    targets,
                    rows,
                    d_hidden_out,
                    device,
                    loss_scale,
                )
            }
            CausalLMWeights::Trainable(t) => {
                let head_w = if self.config.tie_word_embeddings {
                    &t.tok_embeddings.weight.data
                } else {
                    &t.lm_head.weight.data
                };
                chunked_ce.forward_backward_f32(
                    hidden,
                    head_w,
                    targets,
                    rows,
                    d_model,
                    vocab_size,
                    d_hidden_out,
                    None,
                    loss_scale,
                )
            }
        }
    }
}

#[inline]
fn apply_lora_fwd(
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

#[inline]
fn split_two_mut(grads: &mut [Vec<f32>], idx_a: usize, idx_b: usize) -> (&mut [f32], &mut [f32]) {
    if idx_a < idx_b {
        let (left, right) = grads.split_at_mut(idx_b);
        (&mut left[idx_a], &mut right[0])
    } else {
        let (left, right) = grads.split_at_mut(idx_a);
        (&mut right[0], &mut left[idx_b])
    }
}

#[inline]
fn apply_lora_bwd(
    adapter: Option<&LoRAAdapterMatrix>,
    slot: Option<(usize, usize)>,
    x: &[f32],
    dy: &[f32],
    rows: usize,
    dx_out: &mut [f32],
    grads: &mut [Vec<f32>],
) -> OchreResult<()> {
    if let (Some(a), Some((da_idx, db_idx))) = (adapter, slot) {
        let (da, db) = split_two_mut(grads, da_idx, db_idx);
        a.backward_accum(x, dy, rows, dx_out, da, db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_block(
    view: &FrozenModelView<'_>,
    layer_idx: usize,
    x_in: &[f32],
    x_out: &mut [f32],
    acts: &mut BlockActivations,
    tmp: &mut FwdQkvTmp,
    lora_layer: &LayerLoRAAdapters,
    batch: usize,
    seq_len: usize,
    device: &DeviceType,
) -> OchreResult<()> {
    let config = view.config;
    let rows = batch * seq_len;
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let ffn_dim = config.ffn_hidden_dim;
    let layer = view.layer(layer_idx);

    rmsnorm_fwd_with_rstd_into_cpu(
        x_in,
        layer.attn_norm(),
        rows,
        d_model,
        config.norm_eps,
        &mut acts.xn1,
        &mut acts.rstd1,
    );

    layer
        .q_proj()
        .forward_nt(&acts.xn1, rows, &mut tmp.q_bshd, device)?;
    apply_lora_fwd(lora_layer.q_proj.as_ref(), &acts.xn1, rows, &mut tmp.q_bshd)?;
    add_bias_rows(&mut tmp.q_bshd, layer.q_bias(), rows, q_dim);

    layer
        .k_proj()
        .forward_nt(&acts.xn1, rows, &mut tmp.k_bshd, device)?;
    apply_lora_fwd(lora_layer.k_proj.as_ref(), &acts.xn1, rows, &mut tmp.k_bshd)?;
    add_bias_rows(&mut tmp.k_bshd, layer.k_bias(), rows, kv_dim);

    layer
        .v_proj()
        .forward_nt(&acts.xn1, rows, &mut tmp.v_bshd, device)?;
    apply_lora_fwd(lora_layer.v_proj.as_ref(), &acts.xn1, rows, &mut tmp.v_bshd)?;
    add_bias_rows(&mut tmp.v_bshd, layer.v_bias(), rows, kv_dim);

    if let Some(qn) = layer.q_norm() {
        acts.q_pre_norm.copy_from_slice(&tmp.q_bshd);
        rmsnorm_fwd_with_rstd_into_cpu(
            &acts.q_pre_norm,
            qn,
            rows * num_heads,
            head_dim,
            config.norm_eps,
            &mut tmp.q_bshd,
            &mut acts.q_rstd,
        );
    }
    if let Some(kn) = layer.k_norm() {
        acts.k_pre_norm.copy_from_slice(&tmp.k_bshd);
        rmsnorm_fwd_with_rstd_into_cpu(
            &acts.k_pre_norm,
            kn,
            rows * num_kv_heads,
            head_dim,
            config.norm_eps,
            &mut tmp.k_bshd,
            &mut acts.k_rstd,
        );
    }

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

    if let Some(rope) = view.layer_rope(layer_idx) {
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
        &mut acts.attn_bshd,
        batch,
        num_heads,
        seq_len,
        head_dim,
    );

    layer
        .o_proj()
        .forward_nt(&acts.attn_bshd, rows, &mut acts.h_mid, device)?;
    apply_lora_fwd(
        lora_layer.o_proj.as_ref(),
        &acts.attn_bshd,
        rows,
        &mut acts.h_mid,
    )?;
    add_bias_rows(&mut acts.h_mid, layer.o_bias(), rows, d_model);
    for (hm, &xi) in acts.h_mid.iter_mut().zip(x_in.iter()) {
        *hm += xi;
    }

    rmsnorm_fwd_with_rstd_into_cpu(
        &acts.h_mid,
        layer.ffn_norm(),
        rows,
        d_model,
        config.norm_eps,
        &mut acts.xn2,
        &mut acts.rstd2,
    );

    layer
        .w_gate()
        .forward_nt(&acts.xn2, rows, &mut acts.gate, device)?;
    apply_lora_fwd(
        lora_layer.gate_proj.as_ref(),
        &acts.xn2,
        rows,
        &mut acts.gate,
    )?;

    layer
        .w_up()
        .forward_nt(&acts.xn2, rows, &mut acts.up, device)?;
    apply_lora_fwd(lora_layer.up_proj.as_ref(), &acts.xn2, rows, &mut acts.up)?;

    simd_silu_fwd_into(&acts.gate, &mut acts.swiglu_out);
    for (sg, &uv) in acts.swiglu_out[..rows * ffn_dim]
        .iter_mut()
        .zip(acts.up[..rows * ffn_dim].iter())
    {
        *sg *= uv;
    }

    layer
        .w_down()
        .forward_nt(&acts.swiglu_out, rows, x_out, device)?;
    apply_lora_fwd(lora_layer.down_proj.as_ref(), &acts.swiglu_out, rows, x_out)?;
    for (xo, &hm) in x_out.iter_mut().zip(acts.h_mid.iter()) {
        *xo += hm;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn backward_block(
    view: &FrozenModelView<'_>,
    layer_idx: usize,
    x_in: &[f32],
    acts: &BlockActivations,
    scratch: &mut BackwardScratch,
    lora_layer: &LayerLoRAAdapters,
    grad_slots: LayerGradSlots,
    grads: &mut [Vec<f32>],
    batch: usize,
    seq_len: usize,
    device: &DeviceType,
) -> OchreResult<()> {
    let config = view.config;
    let rows = batch * seq_len;
    let d_model = config.d_model;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.effective_head_dim();
    let layer = view.layer(layer_idx);

    layer
        .w_down()
        .backward_nn(&scratch.d_h, rows, &mut scratch.d_swiglu_out, 0.0, device)?;
    apply_lora_bwd(
        lora_layer.down_proj.as_ref(),
        grad_slots.down,
        &acts.swiglu_out,
        &scratch.d_h,
        rows,
        &mut scratch.d_swiglu_out,
        grads,
    )?;

    simd_silu_fwd_into(&acts.gate, &mut scratch.d_up);
    for (du, &dy) in scratch.d_up.iter_mut().zip(scratch.d_swiglu_out.iter()) {
        *du *= dy;
    }
    for (tmp, (&dy, &uv)) in scratch
        .ffn_tmp
        .iter_mut()
        .zip(scratch.d_swiglu_out.iter().zip(acts.up.iter()))
    {
        *tmp = dy * uv;
    }
    simd_silu_bwd_into(&scratch.ffn_tmp, &acts.gate, &mut scratch.d_gate);

    layer
        .w_gate()
        .backward_nn(&scratch.d_gate, rows, &mut scratch.d_norm_tmp, 0.0, device)?;
    layer
        .w_up()
        .backward_nn(&scratch.d_up, rows, &mut scratch.d_norm_tmp, 1.0, device)?;
    apply_lora_bwd(
        lora_layer.gate_proj.as_ref(),
        grad_slots.gate,
        &acts.xn2,
        &scratch.d_gate,
        rows,
        &mut scratch.d_norm_tmp,
        grads,
    )?;
    apply_lora_bwd(
        lora_layer.up_proj.as_ref(),
        grad_slots.up,
        &acts.xn2,
        &scratch.d_up,
        rows,
        &mut scratch.d_norm_tmp,
        grads,
    )?;

    rmsnorm_bwd_dx_only_cpu(
        &scratch.d_norm_tmp,
        &acts.h_mid,
        layer.ffn_norm(),
        &acts.rstd2,
        rows,
        d_model,
        &mut scratch.d_norm_dx,
    );
    for (dhv, &dxv) in scratch.d_h.iter_mut().zip(scratch.d_norm_dx.iter()) {
        *dhv += dxv;
    }

    layer
        .o_proj()
        .backward_nn(&scratch.d_h, rows, &mut scratch.d_attn_bshd, 0.0, device)?;
    apply_lora_bwd(
        lora_layer.o_proj.as_ref(),
        grad_slots.o,
        &acts.attn_bshd,
        &scratch.d_h,
        rows,
        &mut scratch.d_attn_bshd,
        grads,
    )?;

    transpose_bshd_to_bhsd_into(
        &scratch.d_attn_bshd,
        &mut scratch.d_attn_bhsd,
        batch,
        seq_len,
        num_heads,
        head_dim,
    );
    flash_attention_backward_into(
        &scratch.d_attn_bhsd,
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
        &mut scratch.d_q_bhsd,
        &mut scratch.d_k_bhsd,
        &mut scratch.d_v_bhsd,
    )?;

    if let Some(rope) = view.layer_rope(layer_idx) {
        rope.apply_backward_inplace(&mut scratch.d_q_bhsd, batch, num_heads, seq_len, 0)?;
        rope.apply_backward_inplace(&mut scratch.d_k_bhsd, batch, num_kv_heads, seq_len, 0)?;
    }

    transpose_bhsd_to_bshd_into(
        &scratch.d_q_bhsd,
        &mut scratch.d_q_bshd,
        batch,
        num_heads,
        seq_len,
        head_dim,
    );
    transpose_bhsd_to_bshd_into(
        &scratch.d_k_bhsd,
        &mut scratch.d_k_bshd,
        batch,
        num_kv_heads,
        seq_len,
        head_dim,
    );
    transpose_bhsd_to_bshd_into(
        &scratch.d_v_bhsd,
        &mut scratch.d_v_bshd,
        batch,
        num_kv_heads,
        seq_len,
        head_dim,
    );

    if let Some(qn) = layer.q_norm() {
        let q_len = rows * num_heads * head_dim;
        rmsnorm_bwd_dx_only_cpu(
            &scratch.d_q_bshd,
            &acts.q_pre_norm,
            qn,
            &acts.q_rstd,
            rows * num_heads,
            head_dim,
            &mut scratch.d_qk_norm_tmp[..q_len],
        );
        scratch
            .d_q_bshd
            .copy_from_slice(&scratch.d_qk_norm_tmp[..q_len]);
    }
    if let Some(kn) = layer.k_norm() {
        let kv_len = rows * num_kv_heads * head_dim;
        rmsnorm_bwd_dx_only_cpu(
            &scratch.d_k_bshd,
            &acts.k_pre_norm,
            kn,
            &acts.k_rstd,
            rows * num_kv_heads,
            head_dim,
            &mut scratch.d_qk_norm_tmp[..kv_len],
        );
        scratch
            .d_k_bshd
            .copy_from_slice(&scratch.d_qk_norm_tmp[..kv_len]);
    }

    layer.q_proj().backward_nn(
        &scratch.d_q_bshd,
        rows,
        &mut scratch.d_norm_tmp,
        0.0,
        device,
    )?;
    layer.k_proj().backward_nn(
        &scratch.d_k_bshd,
        rows,
        &mut scratch.d_norm_tmp,
        1.0,
        device,
    )?;
    layer.v_proj().backward_nn(
        &scratch.d_v_bshd,
        rows,
        &mut scratch.d_norm_tmp,
        1.0,
        device,
    )?;
    apply_lora_bwd(
        lora_layer.q_proj.as_ref(),
        grad_slots.q,
        &acts.xn1,
        &scratch.d_q_bshd,
        rows,
        &mut scratch.d_norm_tmp,
        grads,
    )?;
    apply_lora_bwd(
        lora_layer.k_proj.as_ref(),
        grad_slots.k,
        &acts.xn1,
        &scratch.d_k_bshd,
        rows,
        &mut scratch.d_norm_tmp,
        grads,
    )?;
    apply_lora_bwd(
        lora_layer.v_proj.as_ref(),
        grad_slots.v,
        &acts.xn1,
        &scratch.d_v_bshd,
        rows,
        &mut scratch.d_norm_tmp,
        grads,
    )?;

    if layer_idx > 0 {
        rmsnorm_bwd_dx_only_cpu(
            &scratch.d_norm_tmp,
            x_in,
            layer.attn_norm(),
            &acts.rstd1,
            rows,
            d_model,
            &mut scratch.d_norm_dx,
        );
        for (dhv, &dxv) in scratch.d_h.iter_mut().zip(scratch.d_norm_dx.iter()) {
            *dhv += dxv;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_micro_batch_qlora(
    view: &FrozenModelView<'_>,
    lora: &CausalLMLoRA,
    grad_map: &LoRAGradMap,
    chunked_ce: &ChunkedLinearCrossEntropy,
    micro_ids: &[usize],
    micro_targets: &[usize],
    micro_batch: usize,
    seq_len: usize,
    checkpoint: bool,
    loss_scale: f32,
    device: &DeviceType,
    ws: &mut QLoRAWorkspace,
    grads: &mut [Vec<f32>],
) -> OchreResult<f32> {
    let config = view.config;
    let num_layers = config.num_layers;
    let rows = micro_batch * seq_len;
    let d_model = config.d_model;

    view.embed_tokens(micro_ids, &mut ws.layer_x_in[0])?;

    for l in 0..num_layers {
        let act_idx = if checkpoint { 0 } else { l };
        let (x_in_slice, x_out_slice): (&[f32], &mut [f32]) = if l + 1 < num_layers {
            let (left, right) = ws.layer_x_in.split_at_mut(l + 1);
            (&left[l], &mut right[0])
        } else {
            (&ws.layer_x_in[l], &mut ws.scratch.x_after_layers)
        };
        forward_block(
            view,
            l,
            x_in_slice,
            x_out_slice,
            &mut ws.acts[act_idx],
            &mut ws.qkv_tmp,
            &lora.layers[l],
            micro_batch,
            seq_len,
            device,
        )?;
    }

    rmsnorm_fwd_with_rstd_into_cpu(
        &ws.scratch.x_after_layers,
        view.final_norm(),
        rows,
        d_model,
        config.norm_eps,
        &mut ws.scratch.final_norm_out,
        &mut ws.scratch.final_rstd,
    );

    let loss = view.lm_head_loss_and_dhidden(
        chunked_ce,
        &ws.scratch.final_norm_out,
        micro_targets,
        rows,
        &mut ws.scratch.d_norm_tmp,
        device,
        loss_scale,
    )?;

    rmsnorm_bwd_dx_only_cpu(
        &ws.scratch.d_norm_tmp,
        &ws.scratch.x_after_layers,
        view.final_norm(),
        &ws.scratch.final_rstd,
        rows,
        d_model,
        &mut ws.scratch.d_h,
    );

    for l in (0..num_layers).rev() {
        let act_idx = if checkpoint { 0 } else { l };
        if checkpoint {
            forward_block(
                view,
                l,
                &ws.layer_x_in[l],
                &mut ws.scratch.recompute_sink,
                &mut ws.acts[0],
                &mut ws.qkv_tmp,
                &lora.layers[l],
                micro_batch,
                seq_len,
                device,
            )?;
        }
        backward_block(
            view,
            l,
            &ws.layer_x_in[l],
            &ws.acts[act_idx],
            &mut ws.scratch,
            &lora.layers[l],
            grad_map.layers[l],
            grads,
            micro_batch,
            seq_len,
            device,
        )?;
    }

    Ok(loss)
}

#[allow(clippy::too_many_arguments)]
fn run_grad_accum_qlora(
    view: &FrozenModelView<'_>,
    lora: &CausalLMLoRA,
    grad_map: &LoRAGradMap,
    chunked_ce: &ChunkedLinearCrossEntropy,
    input_ids: &[usize],
    targets: &[usize],
    batch: usize,
    seq_len: usize,
    step: usize,
    grad_accum_steps: usize,
    checkpoint: bool,
    scaler_scale: f32,
    device: &DeviceType,
    ws: &mut QLoRAWorkspace,
    grads: &mut [Vec<f32>],
) -> OchreResult<f32> {
    for g in grads.iter_mut() {
        g.fill(0.0);
    }
    let micro_scale = scaler_scale / (grad_accum_steps as f32);
    let mut loss_acc = 0.0f64;
    for micro_step in 0..grad_accum_steps {
        let (micro_ids, micro_targets, micro_batch) = select_micro_batch(
            input_ids,
            targets,
            batch,
            seq_len,
            grad_accum_steps,
            step,
            micro_step,
        );
        let micro_loss = run_micro_batch_qlora(
            view,
            lora,
            grad_map,
            chunked_ce,
            micro_ids,
            micro_targets,
            micro_batch,
            seq_len,
            checkpoint,
            micro_scale,
            device,
            ws,
            grads,
        )?;
        loss_acc += micro_loss as f64;
    }
    Ok((loss_acc / (grad_accum_steps as f64)) as f32)
}

fn validate_lora_train_options(opts: &LoRATrainOptions) -> OchreResult<()> {
    if opts.steps == 0 {
        return Err(OchreError::InvalidParameter(
            "LoRATrainOptions::steps must be > 0 ( >_< )".to_string(),
        ));
    }
    if !opts.lr.is_finite() || opts.lr < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "LoRATrainOptions::lr={} must be finite and >= 0 ( >_< )",
            opts.lr
        )));
    }
    if let Some(mlr) = opts.min_lr
        && (!mlr.is_finite() || mlr < 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "LoRATrainOptions::min_lr={mlr} must be finite and >= 0 ( >_< )"
        )));
    }
    if !opts.weight_decay.is_finite() || opts.weight_decay < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "LoRATrainOptions::weight_decay={} must be finite and >= 0 ( >_< )",
            opts.weight_decay
        )));
    }
    if let Some(gc) = opts.grad_clip
        && (!gc.is_finite() || gc < 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "LoRATrainOptions::grad_clip={gc} must be finite and >= 0 ( >_< )"
        )));
    }
    if opts.grad_accum_steps == 0 {
        return Err(OchreError::InvalidParameter(
            "LoRATrainOptions::grad_accum_steps must be > 0 ( >_< )".to_string(),
        ));
    }
    if opts.chunk_tokens == 0 {
        return Err(OchreError::InvalidParameter(
            "LoRATrainOptions::chunk_tokens must be > 0 ( >_< )".to_string(),
        ));
    }
    Ok(())
}

fn all_reduce_lora_grads(
    per_rank_grads: &mut [Vec<Vec<f32>>],
    gpu_ids: &[usize],
) -> OchreResult<()> {
    #[cfg(feature = "cuda-dynamic")]
    {
        let usable_ids: &[usize] = if gpu_ids.len() >= 2
            && gpu_ids
                .iter()
                .all(|&id| cuda_nn::with_vram_session(id, |_| Ok(())).is_some())
        {
            gpu_ids
        } else {
            &[]
        };
        let _ = nccl::all_reduce_grad_vecs(per_rank_grads, usable_ids, true)?;
        Ok(())
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        let _ = gpu_ids;
        let nranks = per_rank_grads.len();
        if nranks <= 1 {
            return Ok(());
        }
        let n_vecs = per_rank_grads[0].len();
        let inv = 1.0f64 / (nranks as f64);
        for v_idx in 0..n_vecs {
            let len = per_rank_grads[0][v_idx].len();
            for e_idx in 0..len {
                let mut sum = 0.0f64;
                for rank in per_rank_grads.iter() {
                    sum += rank[v_idx][e_idx] as f64;
                }
                per_rank_grads[0][v_idx][e_idx] = (sum * inv) as f32;
            }
        }
        Ok(())
    }
}

/// Runs memory-minimal QLoRA fine-tuning on `model.lora` for `opts.steps` steps (*≧ω≦*).
///
/// Base model weights (`Compact` NF4/BF16/F16/F32/GGUF or `Trainable`) remain frozen while
/// only the attached `CausalLMLoRA` low-rank `(A, B)` adapters are updated.
pub fn train_lora_steps(
    model: &mut CausalLM,
    input_ids: &[usize],
    targets: &[usize],
    batch: usize,
    seq_len: usize,
    opts: &LoRATrainOptions,
) -> OchreResult<Vec<f32>> {
    validate_lora_train_options(opts)?;
    validate_lm_training_inputs(&model.config, input_ids, targets, batch, seq_len)?;

    let mut lora = model.lora.take().ok_or_else(|| {
        OchreError::InvalidParameter(
            "CausalLM has no attached LoRA adapters; call attach_lora() first ( >_< )".to_string(),
        )
    })?;

    let result = (|| -> OchreResult<Vec<f32>> {
        if lora.layers.len() != model.config.num_layers {
            return Err(OchreError::InvalidParameter(format!(
                "Attached CausalLMLoRA layer count {} != config.num_layers {} ( >_< )",
                lora.layers.len(),
                model.config.num_layers
            )));
        }
        if lora.num_parameters() == 0 {
            return Err(OchreError::InvalidParameter(
                "Attached CausalLMLoRA has 0 trainable parameters ( >_< )".to_string(),
            ));
        }

        let config = &model.config;
        let device = &model.device;
        let grad_map = LoRAGradMap::from_lora(&lora);

        #[cfg(feature = "cuda-dynamic")]
        if let DeviceType::Gpu(gpu_id) = *device
            && let Some(res) = qlora_cuda::run_qlora_cuda_vram(
                gpu_id,
                config,
                &model.weights,
                &mut lora,
                &grad_map,
                opts,
                QLoRABatchSource::Fixed {
                    input_ids,
                    targets,
                    batch,
                    seq_len,
                },
            )
        {
            return res;
        }
        #[cfg(feature = "tpu-pjrt")]
        if let DeviceType::Tpu(tpu_id) = *device
            && let Some(res) = tpu_llm::run_tpu_qlora_hbm(
                tpu_id,
                config,
                &model.weights,
                &mut lora,
                &grad_map,
                opts,
                TpuLoRABatchSource::Fixed {
                    input_ids,
                    targets,
                    batch,
                    seq_len,
                },
            )
        {
            return res;
        }

        let view = FrozenModelView::new(config, &model.weights)?;
        let chunked_ce = ChunkedLinearCrossEntropy::new(opts.chunk_tokens, 0.0, None)?;
        let with_qk_norm = view.has_qk_norm();

        let mut optimizer = LoRAOptimizer::new(opts.optimizer, opts.lr, opts.weight_decay)?;
        let mut loss_scaler = if opts.use_loss_scaler {
            DynamicLossScaler::default_enabled()
        } else {
            DynamicLossScaler::disabled()
        };

        let mut loss_history = Vec::with_capacity(opts.steps);

        if let DeviceType::MultiGpu(ref gpu_ids) = *device
            && gpu_ids.len() >= 2
        {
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

            let mut rank_workspaces: Vec<QLoRAWorkspace> = (0..nranks)
                .map(|_| {
                    QLoRAWorkspace::new(config, micro_batch, seq_len, opts.checkpoint, with_qk_norm)
                })
                .collect();
            let mut per_rank_grads: Vec<Vec<Vec<f32>>> =
                (0..nranks).map(|_| grad_map.alloc_grads(&lora)).collect();

            for step in 0..opts.steps {
                let step_lr =
                    compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
                optimizer.set_lr(step_lr);
                let scaler_scale = loss_scaler.current_scale();

                let mut rank_losses = vec![0.0f32; nranks];
                let rank_results: Vec<OchreResult<()>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nranks);
                    for (rank_idx, ((ws, grads), loss_slot)) in rank_workspaces
                        .iter_mut()
                        .zip(per_rank_grads.iter_mut())
                        .zip(rank_losses.iter_mut())
                        .enumerate()
                    {
                        let view_ref = &view;
                        let lora_ref = &lora;
                        let gm_ref = &grad_map;
                        let ce_ref = &chunked_ce;
                        let rank_dev = DeviceType::Gpu(gpu_ids[rank_idx]);
                        handles.push(s.spawn(move || -> OchreResult<()> {
                            let (r_ids, r_tgts, r_batch) = select_micro_batch(
                                input_ids, targets, batch, seq_len, nranks, step, rank_idx,
                            );
                            *loss_slot = run_grad_accum_qlora(
                                view_ref,
                                lora_ref,
                                gm_ref,
                                ce_ref,
                                r_ids,
                                r_tgts,
                                r_batch,
                                seq_len,
                                step,
                                opts.grad_accum_steps,
                                opts.checkpoint,
                                scaler_scale,
                                &rank_dev,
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
                                    "Multi-GPU QLoRA worker thread panicked ( >_< )".into(),
                                ))
                            })
                        })
                        .collect()
                });
                for res in rank_results {
                    res?;
                }

                all_reduce_lora_grads(&mut per_rank_grads, gpu_ids)?;
                let step_loss: f32 =
                    (rank_losses.iter().map(|&v| v as f64).sum::<f64>() / (nranks as f64)) as f32;
                loss_history.push(step_loss);

                let all_finite = loss_scaler.unscale_and_check_vecs(&mut per_rank_grads[0]);
                loss_scaler.update(!all_finite);
                if !all_finite {
                    continue;
                }
                if let Some(max_norm) = opts.grad_clip {
                    clip_grad_vecs_inplace(&mut per_rank_grads[0], max_norm);
                }
                optimizer.step_lora(&mut lora, &per_rank_grads[0])?;
            }
            return Ok(loss_history);
        }

        let micro_batch = if batch.is_multiple_of(opts.grad_accum_steps) {
            batch / opts.grad_accum_steps
        } else {
            1
        };
        let mut ws =
            QLoRAWorkspace::new(config, micro_batch, seq_len, opts.checkpoint, with_qk_norm);
        let mut grads = grad_map.alloc_grads(&lora);

        for step in 0..opts.steps {
            let step_lr =
                compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
            optimizer.set_lr(step_lr);
            let scaler_scale = loss_scaler.current_scale();

            let step_loss = run_grad_accum_qlora(
                &view,
                &lora,
                &grad_map,
                &chunked_ce,
                input_ids,
                targets,
                batch,
                seq_len,
                step,
                opts.grad_accum_steps,
                opts.checkpoint,
                scaler_scale,
                device,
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
            optimizer.step_lora(&mut lora, &grads)?;
        }

        Ok(loss_history)
    })();

    model.lora = Some(lora);
    result
}

/// Runs persistent QLoRA fine-tuning for `opts.steps` steps directly over a streaming
/// [`TokenDataset`], keeping frozen base weights, LoRA adapters, and optimizer state persistent
/// across all steps (VRAM-resident on CUDA GPUs, zero-copy streaming on CPU) (*≧ω≦*).
pub fn train_lora_dataset(
    model: &mut CausalLM,
    dataset: &mut TokenDataset,
    opts: &LoRATrainOptions,
) -> OchreResult<Vec<f32>> {
    validate_lora_train_options(opts)?;
    if dataset.is_empty() {
        return Err(OchreError::InvalidParameter(
            "TokenDataset is empty; cannot run train_lora_dataset ( >_< )".to_string(),
        ));
    }
    let batch = dataset.batch_size();
    let seq_len = dataset.seq_len();
    if seq_len == 0 || seq_len > model.config.max_seq_len {
        return Err(OchreError::InvalidParameter(format!(
            "TokenDataset seq_len={seq_len} exceeds model.max_seq_len={} ( >_< )",
            model.config.max_seq_len
        )));
    }

    let mut lora = model.lora.take().ok_or_else(|| {
        OchreError::InvalidParameter(
            "CausalLM has no attached LoRA adapters; call attach_lora() first ( >_< )".to_string(),
        )
    })?;

    let result = (|| -> OchreResult<Vec<f32>> {
        if lora.layers.len() != model.config.num_layers {
            return Err(OchreError::InvalidParameter(format!(
                "Attached CausalLMLoRA layer count {} != config.num_layers {} ( >_< )",
                lora.layers.len(),
                model.config.num_layers
            )));
        }
        if lora.num_parameters() == 0 {
            return Err(OchreError::InvalidParameter(
                "Attached CausalLMLoRA has 0 trainable parameters ( >_< )".to_string(),
            ));
        }

        let config = &model.config;
        let device = &model.device;
        let grad_map = LoRAGradMap::from_lora(&lora);

        #[cfg(feature = "cuda-dynamic")]
        if let DeviceType::Gpu(gpu_id) = *device
            && let Some(res) = qlora_cuda::run_qlora_cuda_vram(
                gpu_id,
                config,
                &model.weights,
                &mut lora,
                &grad_map,
                opts,
                QLoRABatchSource::Dataset(dataset),
            )
        {
            return res;
        }
        #[cfg(feature = "tpu-pjrt")]
        if let DeviceType::Tpu(tpu_id) = *device
            && let Some(res) = tpu_llm::run_tpu_qlora_hbm(
                tpu_id,
                config,
                &model.weights,
                &mut lora,
                &grad_map,
                opts,
                TpuLoRABatchSource::Dataset(dataset),
            )
        {
            return res;
        }

        let view = FrozenModelView::new(config, &model.weights)?;
        let chunked_ce = ChunkedLinearCrossEntropy::new(opts.chunk_tokens, 0.0, None)?;
        let with_qk_norm = view.has_qk_norm();
        let mut optimizer = LoRAOptimizer::new(opts.optimizer, opts.lr, opts.weight_decay)?;
        let mut loss_scaler = if opts.use_loss_scaler {
            DynamicLossScaler::default_enabled()
        } else {
            DynamicLossScaler::disabled()
        };
        let micro_batch = if batch.is_multiple_of(opts.grad_accum_steps) {
            batch / opts.grad_accum_steps
        } else {
            1
        };
        let mut ws =
            QLoRAWorkspace::new(config, micro_batch, seq_len, opts.checkpoint, with_qk_norm);
        let mut grads = grad_map.alloc_grads(&lora);
        let mut loss_history = Vec::with_capacity(opts.steps);

        for step in 0..opts.steps {
            let tok_batch = match dataset.next_batch()? {
                Some(b) => b,
                None => {
                    dataset.reset();
                    dataset.next_batch()?.ok_or_else(|| {
                        OchreError::InvalidParameter(
                            "TokenDataset yielded 0 batches ( >_< )".into(),
                        )
                    })?
                }
            };
            validate_lm_training_inputs(
                config,
                &tok_batch.input_ids,
                &tok_batch.targets,
                tok_batch.batch,
                tok_batch.seq_len,
            )?;

            let step_lr =
                compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
            optimizer.set_lr(step_lr);
            let scaler_scale = loss_scaler.current_scale();

            let step_loss = run_grad_accum_qlora(
                &view,
                &lora,
                &grad_map,
                &chunked_ce,
                &tok_batch.input_ids,
                &tok_batch.targets,
                tok_batch.batch,
                tok_batch.seq_len,
                step,
                opts.grad_accum_steps,
                opts.checkpoint,
                scaler_scale,
                device,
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
            optimizer.step_lora(&mut lora, &grads)?;
        }

        Ok(loss_history)
    })();

    model.lora = Some(lora);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::attention::{KVCacheDType, RopeScaling};
    use crate::nn::dtype::DType;
    use crate::nn::quant::QuantType;
    use crate::nn::safetensors::SafeTensorsArchive;
    use crate::nn::transformer::CompactWeights;

    fn build_qwen3_compact_model(qtype: QuantType, tied: bool) -> CausalLM {
        let cfg = CausalLMConfig {
            vocab_size: 32,
            d_model: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 32, // decoupled head_dim (4 * 32 = 128 != d_model=64)
            ffn_hidden_dim: 256,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            dtype: DType::BF16,
            tie_word_embeddings: tied,
            qkv_bias: true,
            qk_norm: true,
            rope_scaling: RopeScaling::Llama3 {
                factor: 2.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 16,
            },
            rope_interleaved: false,
            kv_dtype: KVCacheDType::F32,
        };
        let make_qm = |rows: usize, cols: usize, qt: QuantType, seed: usize| {
            let eff_qt = crate::nn::quant::resolve_tensor_quant(qt, cols);
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i + seed * 31) as f32) * 0.19).sin() * 0.12)
                .collect();
            QuantizedMatrix::quantize_from_f32(&data, rows, cols, eff_qt).unwrap()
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
                q_proj: make_qm(q_dim, cfg.d_model, qtype, l * 10 + 1),
                q_bias: Some(vec![0.01; q_dim]),
                k_proj: make_qm(kv_dim, cfg.d_model, qtype, l * 10 + 2),
                k_bias: Some(vec![-0.01; kv_dim]),
                v_proj: make_qm(kv_dim, cfg.d_model, qtype, l * 10 + 3),
                v_bias: Some(vec![0.005; kv_dim]),
                o_proj: make_qm(cfg.d_model, q_dim, qtype, l * 10 + 4),
                o_bias: None,
                q_norm: Some(vec![1.05; cfg.head_dim]),
                k_norm: Some(vec![0.95; cfg.head_dim]),
                ffn_norm: vec![1.0; cfg.d_model],
                w_gate: make_qm(cfg.ffn_hidden_dim, cfg.d_model, qtype, l * 10 + 5),
                w_up: make_qm(cfg.ffn_hidden_dim, cfg.d_model, qtype, l * 10 + 6),
                w_down: make_qm(cfg.d_model, cfg.ffn_hidden_dim, qtype, l * 10 + 7),
            });
        }
        let lm_head = if tied {
            None
        } else {
            Some(make_qm(cfg.vocab_size, cfg.d_model, qtype, 77))
        };
        let compact = CompactWeights {
            tok_embeddings: make_qm(cfg.vocab_size, cfg.d_model, QuantType::BF16, 99),
            layers,
            final_norm: vec![1.0; cfg.d_model],
            lm_head,
            rope,
        };
        CausalLM::from_compact(cfg, compact, DeviceType::Cpu, None).unwrap()
    }

    #[test]
    fn test_qlora_loss_decreases_across_bf16_nf4_q4k_and_quant_summary() {
        let input_ids = [1usize, 3, 5, 7, 9, 2, 4, 6, 8, 10];
        let targets = [3usize, 5, 7, 9, 11, 4, 6, 8, 10, 12];

        for (qtype, tied) in [
            (QuantType::BF16, true),
            (QuantType::NF4, true),
            (QuantType::Q4_K, false),
        ] {
            let mut lm = build_qwen3_compact_model(qtype, tied);
            if let CausalLMWeights::Compact(c) = &lm.weights {
                match qtype {
                    QuantType::NF4 => assert_eq!(c.layers[0].q_proj.qtype, QuantType::NF4),
                    QuantType::Q4_K => assert_eq!(c.layers[0].w_down.qtype, QuantType::Q4_K),
                    QuantType::BF16 => assert_eq!(c.layers[0].q_proj.qtype, QuantType::BF16),
                    _ => {}
                }
            }
            // Verify quant_summary never panics (including QuantType::NF4 tag 9).
            let summary = lm.quant_summary();
            assert!(summary.contains("compact["));

            lm.attach_lora(4, 8.0, None, 42).unwrap();
            assert!(lm.has_lora());
            assert!(lm.lora_num_parameters() > 0);

            let logits_before = lm.forward_ids(&input_ids[..5], 1, 5, None).unwrap();

            let opts = LoRATrainOptions {
                steps: 12,
                lr: 2e-2,
                min_lr: Some(2e-3),
                warmup_steps: 2,
                weight_decay: 0.01,
                grad_clip: Some(1.0),
                checkpoint: true,
                grad_accum_steps: 1,
                chunk_tokens: 3,
                optimizer: LoRAOptimizerKind::AdamW8bit,
                use_loss_scaler: false,
            };
            let losses = lm
                .train_lora_steps(&input_ids, &targets, 2, 5, &opts)
                .unwrap();
            assert_eq!(losses.len(), 12);
            assert!(losses.iter().all(|v| v.is_finite()));
            assert!(
                losses[11] < losses[0],
                "QLoRA {qtype} loss did not drop: {} -> {}",
                losses[0],
                losses[11]
            );

            let logits_after = lm.forward_ids(&input_ids[..5], 1, 5, None).unwrap();
            let max_logit_diff = logits_before
                .data
                .iter()
                .zip(logits_after.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_logit_diff > 1e-3,
                "Inference logits should change after QLoRA update (diff={max_logit_diff})"
            );
        }
    }

    #[test]
    fn test_qlora_checkpoint_grad_accum_optimizers_and_ddp_parity() {
        let input_ids = [1usize, 4, 7, 10, 2, 5, 8, 11];
        let targets = [4usize, 7, 10, 13, 5, 8, 11, 14];

        let mut base = build_qwen3_compact_model(QuantType::NF4, true);
        base.attach_lora(4, 8.0, None, 7).unwrap();

        let mut m_ckpt = base.clone();
        let mut m_nockpt = base.clone();
        let opts_ckpt = LoRATrainOptions {
            steps: 5,
            lr: 5e-3,
            checkpoint: true,
            grad_accum_steps: 1,
            chunk_tokens: 2,
            optimizer: LoRAOptimizerKind::AdamW,
            use_loss_scaler: true,
            ..Default::default()
        };
        let mut opts_nockpt = opts_ckpt.clone();
        opts_nockpt.checkpoint = false;

        let l_ckpt = m_ckpt
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts_ckpt)
            .unwrap();
        let l_nockpt = m_nockpt
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts_nockpt)
            .unwrap();
        for (a, b) in l_ckpt.iter().zip(l_nockpt.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "Checkpoint vs non-checkpoint loss mismatch: {a} vs {b}"
            );
        }
        let p_ckpt = m_ckpt.lora.as_ref().unwrap().to_flat_params();
        let p_nockpt = m_nockpt.lora.as_ref().unwrap().to_flat_params();
        for (a, b) in p_ckpt.iter().zip(p_nockpt.iter()) {
            assert!((a - b).abs() < 1e-5, "Checkpoint param mismatch");
        }

        // Gradient accumulation parity (grad_accum_steps=2 on batch=2) and DDP parity (MultiGpu([0,1]))
        let mut m_accum = base.clone();
        let mut opts_accum = opts_nockpt.clone();
        opts_accum.grad_accum_steps = 2;
        opts_accum.use_loss_scaler = false;
        let mut opts_full = opts_nockpt.clone();
        opts_full.use_loss_scaler = false;
        let mut m_full = base.clone();
        let l_full = m_full
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts_full)
            .unwrap();
        let l_accum = m_accum
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts_accum)
            .unwrap();
        for (a, b) in l_full.iter().zip(l_accum.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "grad_accum_steps=2 parity mismatch: {a} vs {b}"
            );
        }

        let mut m_ddp = base.clone();
        m_ddp.device = DeviceType::MultiGpu(vec![0, 1]);
        let l_ddp = m_ddp
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts_full)
            .unwrap();
        for (a, b) in l_full.iter().zip(l_ddp.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "MultiGpu DDP parity mismatch: {a} vs {b}"
            );
        }

        // Muon optimizer test on QLoRA
        let mut m_muon = base;
        let opts_muon = LoRATrainOptions {
            steps: 8,
            lr: 0.02,
            optimizer: LoRAOptimizerKind::Muon,
            ..Default::default()
        };
        let l_muon = m_muon
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts_muon)
            .unwrap();
        assert!(l_muon[7] < l_muon[0], "Muon QLoRA loss did not drop");
    }

    #[test]
    fn test_qlora_save_load_tag102_export_safetensors_and_trainable_lora() {
        let mut lm = build_qwen3_compact_model(QuantType::NF4, true);
        lm.attach_lora(4, 8.0, Some(&["q_proj".into(), "o_proj".into()]), 11)
            .unwrap();

        let input_ids = [1usize, 3, 5, 7, 2, 4, 6, 8];
        let targets = [3usize, 5, 7, 9, 4, 6, 8, 10];
        let opts = LoRATrainOptions {
            steps: 6,
            lr: 1e-2,
            ..Default::default()
        };
        lm.train_lora_steps(&input_ids, &targets, 2, 4, &opts)
            .unwrap();

        let mut dir = std::env::temp_dir();
        dir.push(format!("ochreml_qlora_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let lora_path = dir.join("adapter.dit");
        let lora_path_str = lora_path.to_string_lossy().to_string();
        lm.save_lora(&lora_path_str).unwrap();

        let ref_logits = lm.forward_ids(&input_ids[..4], 1, 4, None).unwrap();
        let ref_gen = lm.generate(&input_ids[..3], 3, 0.0, 0, 1.0, 5).unwrap();

        // Reload onto fresh compact model with lora=None (auto-attaches from TAG 102)
        let mut reloaded = build_qwen3_compact_model(QuantType::NF4, true);
        reloaded.load_lora(&lora_path_str).unwrap();
        assert!(reloaded.has_lora());
        assert_eq!(reloaded.lora_num_parameters(), lm.lora_num_parameters());

        let rel_logits = reloaded.forward_ids(&input_ids[..4], 1, 4, None).unwrap();
        for (a, b) in ref_logits.data.iter().zip(rel_logits.data.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        let rel_gen = reloaded
            .generate(&input_ids[..3], 3, 0.0, 0, 1.0, 5)
            .unwrap();
        assert_eq!(rel_gen, ref_gen);

        // Strict rank validation error when an incompatible rank is already attached
        let mut wrong_rank = build_qwen3_compact_model(QuantType::NF4, true);
        wrong_rank
            .attach_lora(2, 8.0, Some(&["q_proj".into(), "o_proj".into()]), 11)
            .unwrap();
        assert!(wrong_rank.load_lora(&lora_path_str).is_err());

        // SafeTensors export (lora_only = true and lora_only = false merged)
        let st_lora_path = dir.join("lora_only.safetensors");
        lm.export_safetensors(&st_lora_path.to_string_lossy(), true)
            .unwrap();
        let st_lora = SafeTensorsArchive::open(&st_lora_path).unwrap();
        assert!(st_lora.contains("model.layers.0.self_attn.q_proj.lora_A.weight"));
        assert!(st_lora.contains("model.layers.0.self_attn.q_proj.lora_B.weight"));
        assert!(!st_lora.contains("model.embed_tokens.weight"));

        let st_merged_path = dir.join("merged.safetensors");
        lm.export_safetensors(&st_merged_path.to_string_lossy(), false)
            .unwrap();
        let st_merged = SafeTensorsArchive::open(&st_merged_path).unwrap();
        assert!(st_merged.contains("model.embed_tokens.weight"));
        assert!(st_merged.contains("model.layers.0.self_attn.q_proj.weight"));
        assert!(st_merged.contains("model.layers.0.self_attn.q_norm.weight"));
        assert!(st_merged.contains("model.norm.weight"));

        // Trainable CausalLM LoRA training & forward_ids / generate parity
        let t_cfg = CausalLMConfig {
            vocab_size: 16,
            d_model: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            ffn_hidden_dim: 16,
            max_seq_len: 16,
            dtype: DType::F32,
            ..Default::default()
        };
        let mut t_lm = CausalLM::new(t_cfg, DeviceType::Cpu, 99).unwrap();
        t_lm.attach_lora(2, 4.0, None, 13).unwrap();
        let t_before = t_lm.forward_ids(&input_ids[..4], 1, 4, None).unwrap();
        let t_losses = t_lm
            .train_lora_steps(&input_ids, &targets, 2, 4, &opts)
            .unwrap();
        assert!(t_losses[5] < t_losses[0]);
        let t_after = t_lm.forward_ids(&input_ids[..4], 1, 4, None).unwrap();
        let t_diff = t_before
            .data
            .iter()
            .zip(t_after.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(t_diff > 1e-3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
