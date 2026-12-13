// OchreML CUDA VRAM-Resident QLoRA Training Engine (*≧ω≦*)
// Keeps frozen Compact (NF4/Q4_0/Q8_0/Q4_K/BF16/F16/F32) or Trainable base weights compact in VRAM,
// dequantizes one projection at a time into a shared scratch buffer for cuBLAS Tensor Core GEMMs,
// and executes RMSNorm, QK-Norm, RoPE, FlashAttention-2, SwiGLU, and vocab-striped Chunked CE
// completely in VRAM with activation checkpointing and persistent LoRA adapter buffers.

use crate::backends::cuda::CuDevicePtr;
use crate::backends::cuda_nn::{self, CudaDeviceBuf, CudaVramSession};
use crate::error::{OchreError, OchreResult};
use crate::nn::dataset::TokenDataset;
use crate::nn::dtype::DType;
use crate::nn::lora::{CausalLMLoRA, LayerLoRAAdapters, LoRAAdapterMatrix};
use crate::nn::optim::DynamicLossScaler;
use crate::nn::qlora_train::{
    FrozenModelView, FrozenProj, LayerGradSlots, LoRAGradMap, LoRAOptimizer, LoRATrainOptions,
};
use crate::nn::quant::QuantType;
use crate::nn::transformer::{
    CausalLMConfig, CausalLMWeights, clip_grad_vecs_inplace, compute_step_lr, select_micro_batch,
};

const LM_HEAD_VOCAB_STRIPE: usize = 8192;

/// Input source for CUDA VRAM-resident QLoRA training (fixed batch or streaming dataset).
pub(crate) enum QLoRABatchSource<'a> {
    Fixed {
        input_ids: &'a [usize],
        targets: &'a [usize],
        batch: usize,
        seq_len: usize,
    },
    Dataset(&'a mut TokenDataset),
}

struct DevProj {
    ptr: CuDevicePtr,
    rows: usize,
    cols: usize,
    qtype: QuantType,
    row_bytes: usize,
}

struct DevLayerWeights {
    attn_norm: CuDevicePtr,
    ffn_norm: CuDevicePtr,
    q_bias: Option<CuDevicePtr>,
    k_bias: Option<CuDevicePtr>,
    v_bias: Option<CuDevicePtr>,
    o_bias: Option<CuDevicePtr>,
    q_norm: Option<CuDevicePtr>,
    k_norm: Option<CuDevicePtr>,
    rope: Option<(CuDevicePtr, CuDevicePtr)>,
    q_proj: DevProj,
    k_proj: DevProj,
    v_proj: DevProj,
    o_proj: DevProj,
    w_gate: DevProj,
    w_up: DevProj,
    w_down: DevProj,
}

struct CudaQLoRALayerActs {
    xn1: CudaDeviceBuf,
    rstd1: CudaDeviceBuf,
    q_pre_norm: Option<CudaDeviceBuf>,
    q_rstd: Option<CudaDeviceBuf>,
    k_pre_norm: Option<CudaDeviceBuf>,
    k_rstd: Option<CudaDeviceBuf>,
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

impl CudaQLoRALayerActs {
    fn alloc(
        sess: &CudaVramSession<'_>,
        micro_batch: usize,
        seq_len: usize,
        config: &CausalLMConfig,
        with_qk_norm: bool,
    ) -> OchreResult<Self> {
        let rows = micro_batch * seq_len;
        let d_model = config.d_model;
        let num_heads = config.num_heads;
        let num_kv_heads = config.num_kv_heads;
        let head_dim = config.effective_head_dim();
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let hidden_dim = config.ffn_hidden_dim;
        Ok(Self {
            xn1: sess.alloc_f32(rows * d_model)?,
            rstd1: sess.alloc_f32(rows)?,
            q_pre_norm: if with_qk_norm {
                Some(sess.alloc_f32(rows * q_dim)?)
            } else {
                None
            },
            q_rstd: if with_qk_norm {
                Some(sess.alloc_f32(rows * num_heads)?)
            } else {
                None
            },
            k_pre_norm: if with_qk_norm {
                Some(sess.alloc_f32(rows * kv_dim)?)
            } else {
                None
            },
            k_rstd: if with_qk_norm {
                Some(sess.alloc_f32(rows * num_kv_heads)?)
            } else {
                None
            },
            q_bhsd: sess.alloc_f32(rows * q_dim)?,
            k_bhsd: sess.alloc_f32(rows * kv_dim)?,
            v_bhsd: sess.alloc_f32(rows * kv_dim)?,
            attn_bhsd: sess.alloc_f32(rows * q_dim)?,
            lse: sess.alloc_f32(micro_batch * num_heads * seq_len)?,
            attn_merged: sess.alloc_f32(rows * q_dim)?,
            h_mid: sess.alloc_f32(rows * d_model)?,
            xn2: sess.alloc_f32(rows * d_model)?,
            rstd2: sess.alloc_f32(rows)?,
            gate: sess.alloc_f32(rows * hidden_dim)?,
            up: sess.alloc_f32(rows * hidden_dim)?,
            swiglu_out: sess.alloc_f32(rows * hidden_dim)?,
        })
    }
}

/// Checks whether all frozen base projections in `weights` have native CUDA PTX dequant support.
pub(crate) fn can_run_qlora_cuda(config: &CausalLMConfig, weights: &CausalLMWeights) -> bool {
    if config.rope_interleaved {
        return false;
    }
    match weights {
        CausalLMWeights::Trainable(_) => true,
        CausalLMWeights::Compact(c) => {
            let head_qt = if config.tie_word_embeddings {
                c.tok_embeddings.qtype
            } else {
                c.lm_head
                    .as_ref()
                    .map_or(c.tok_embeddings.qtype, |h| h.qtype)
            };
            if !cuda_nn::supports_cuda_quant_dequant(head_qt) {
                return false;
            }
            c.layers.iter().all(|b| {
                cuda_nn::supports_cuda_quant_dequant(b.q_proj.qtype)
                    && cuda_nn::supports_cuda_quant_dequant(b.k_proj.qtype)
                    && cuda_nn::supports_cuda_quant_dequant(b.v_proj.qtype)
                    && cuda_nn::supports_cuda_quant_dequant(b.o_proj.qtype)
                    && cuda_nn::supports_cuda_quant_dequant(b.w_gate.qtype)
                    && cuda_nn::supports_cuda_quant_dequant(b.w_up.qtype)
                    && cuda_nn::supports_cuda_quant_dequant(b.w_down.qtype)
            })
        }
    }
}

fn upload_frozen_proj(
    sess: &mut CudaVramSession<'_>,
    proj: &FrozenProj<'_>,
) -> OchreResult<DevProj> {
    match proj {
        FrozenProj::Quant(qm) => {
            let qtype = qm.qtype;
            let ptr = sess.upload_cached_bytes(&qm.data, qtype.to_tag() as u64)?;
            let row_bytes = qtype.row_bytes(qm.cols)?;
            Ok(DevProj {
                ptr,
                rows: qm.rows,
                cols: qm.cols,
                qtype,
                row_bytes,
            })
        }
        FrozenProj::Dense { weight, rows, cols } => {
            let ptr = sess.upload_cached_f32(weight)?;
            Ok(DevProj {
                ptr,
                rows: *rows,
                cols: *cols,
                qtype: QuantType::F32,
                row_bytes: cols * 4,
            })
        }
    }
}

fn upload_lm_head_proj(
    sess: &mut CudaVramSession<'_>,
    config: &CausalLMConfig,
    weights: &CausalLMWeights,
) -> OchreResult<DevProj> {
    match weights {
        CausalLMWeights::Compact(c) => {
            let qm = if config.tie_word_embeddings {
                &c.tok_embeddings
            } else {
                c.lm_head.as_ref().unwrap_or(&c.tok_embeddings)
            };
            upload_frozen_proj(sess, &FrozenProj::Quant(qm))
        }
        CausalLMWeights::Trainable(t) => {
            let w = if config.tie_word_embeddings {
                &t.tok_embeddings.weight.data
            } else {
                &t.lm_head.weight.data
            };
            upload_frozen_proj(
                sess,
                &FrozenProj::Dense {
                    weight: w,
                    rows: config.vocab_size,
                    cols: config.d_model,
                },
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_proj_fwd(
    sess: &mut CudaVramSession<'_>,
    proj: &DevProj,
    d_x: CuDevicePtr,
    d_out: CuDevicePtr,
    d_w_scratch: CuDevicePtr,
    rows: usize,
    gemm_dtype: DType,
    adapter: Option<&LoRAAdapterMatrix>,
    slot: Option<(usize, usize)>,
    d_lora_params: &[CudaDeviceBuf],
    d_lora_tmp: CuDevicePtr,
) -> OchreResult<()> {
    let w_ptr = if proj.qtype == QuantType::F32 {
        proj.ptr
    } else {
        sess.quant_dequant_to_f32_dev(proj.ptr, d_w_scratch, proj.rows, proj.cols, proj.qtype)?;
        d_w_scratch
    };
    sess.sgemm_dev(
        rows, proj.rows, proj.cols, d_x, w_ptr, d_out, false, true, 1.0, 0.0, gemm_dtype,
    )?;
    if let (Some(a), Some((idx_a, idx_b))) = (adapter, slot) {
        let r = a.rank;
        let scale = a.alpha / (r as f32);
        sess.sgemm_dev(
            rows,
            r,
            proj.cols,
            d_x,
            d_lora_params[idx_a].ptr(),
            d_lora_tmp,
            false,
            true,
            1.0,
            0.0,
            DType::F32,
        )?;
        sess.sgemm_dev(
            rows,
            proj.rows,
            r,
            d_lora_tmp,
            d_lora_params[idx_b].ptr(),
            d_out,
            false,
            true,
            scale,
            1.0,
            DType::F32,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cuda_proj_bwd(
    sess: &mut CudaVramSession<'_>,
    proj: &DevProj,
    d_dy: CuDevicePtr,
    d_x: CuDevicePtr,
    d_dx: CuDevicePtr,
    beta_dx: f32,
    d_w_scratch: CuDevicePtr,
    rows: usize,
    gemm_dtype: DType,
    adapter: Option<&LoRAAdapterMatrix>,
    slot: Option<(usize, usize)>,
    d_lora_params: &[CudaDeviceBuf],
    d_lora_grads: &[CudaDeviceBuf],
    d_lora_tmp: CuDevicePtr,
    d_lora_grad_tmp: CuDevicePtr,
) -> OchreResult<()> {
    let mut cur_beta = beta_dx;
    if let (Some(a), Some((idx_a, idx_b))) = (adapter, slot) {
        let r = a.rank;
        let scale = a.alpha / (r as f32);
        // tmp = X @ A^T  [rows, r]
        sess.sgemm_dev(
            rows,
            r,
            proj.cols,
            d_x,
            d_lora_params[idx_a].ptr(),
            d_lora_tmp,
            false,
            true,
            1.0,
            0.0,
            DType::F32,
        )?;
        // dB += scale * dY^T @ tmp  [out_dim, r]
        sess.sgemm_dev(
            proj.rows,
            r,
            rows,
            d_dy,
            d_lora_tmp,
            d_lora_grads[idx_b].ptr(),
            true,
            false,
            scale,
            1.0,
            DType::F32,
        )?;
        // g_tmp = dY @ B  [rows, r]
        sess.sgemm_dev(
            rows,
            r,
            proj.rows,
            d_dy,
            d_lora_params[idx_b].ptr(),
            d_lora_grad_tmp,
            false,
            false,
            1.0,
            0.0,
            DType::F32,
        )?;
        // dA += scale * g_tmp^T @ X  [r, in_dim]
        sess.sgemm_dev(
            r,
            proj.cols,
            rows,
            d_lora_grad_tmp,
            d_x,
            d_lora_grads[idx_a].ptr(),
            true,
            false,
            scale,
            1.0,
            DType::F32,
        )?;
        // dX = beta_dx * dX + scale * g_tmp @ A  [rows, in_dim]
        sess.sgemm_dev(
            rows,
            proj.cols,
            r,
            d_lora_grad_tmp,
            d_lora_params[idx_a].ptr(),
            d_dx,
            false,
            false,
            scale,
            cur_beta,
            DType::F32,
        )?;
        cur_beta = 1.0;
    }

    let w_ptr = if proj.qtype == QuantType::F32 {
        proj.ptr
    } else {
        sess.quant_dequant_to_f32_dev(proj.ptr, d_w_scratch, proj.rows, proj.cols, proj.qtype)?;
        d_w_scratch
    };
    sess.sgemm_dev(
        rows, proj.cols, proj.rows, d_dy, w_ptr, d_dx, false, false, 1.0, cur_beta, gemm_dtype,
    )
}

fn collect_lora_param_slices(lora: &CausalLMLoRA) -> Vec<&[f32]> {
    let mut out = Vec::new();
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
            out.push(a.a.as_slice());
            out.push(a.b.as_slice());
        }
    }
    out
}

/// Runs CUDA VRAM-resident QLoRA training for `opts.steps` steps over a fixed batch or streaming
/// [`TokenDataset`]. Returns `None` if CUDA is unavailable or a weight format lacks PTX dequant
/// support, allowing seamless fallback to CPU QLoRA (＾▽＾).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_qlora_cuda_vram(
    gpu_id: usize,
    config: &CausalLMConfig,
    weights: &CausalLMWeights,
    lora: &mut CausalLMLoRA,
    grad_map: &LoRAGradMap,
    opts: &LoRATrainOptions,
    mut source: QLoRABatchSource<'_>,
) -> Option<OchreResult<Vec<f32>>> {
    if !can_run_qlora_cuda(config, weights) {
        return None;
    }
    let view = match FrozenModelView::new(config, weights) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let with_qk_norm = view.has_qk_norm();

    let (batch, seq_len) = match &source {
        QLoRABatchSource::Fixed { batch, seq_len, .. } => (*batch, *seq_len),
        QLoRABatchSource::Dataset(ds) => (ds.batch_size(), ds.seq_len()),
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
    let hidden_dim = config.ffn_hidden_dim;
    let vocab_size = config.vocab_size;
    let num_layers = config.num_layers;
    let c_max = opts.chunk_tokens.min(rows).max(1);
    let gemm_dtype = match config.dtype {
        DType::BF16 => DType::BF16,
        DType::F16 => DType::F16,
        _ => DType::F32,
    };

    cuda_nn::with_vram_session(gpu_id, |sess| {
        // Upload frozen base weights once (compact in VRAM via content-addressed cache)
        let mut dev_layers = Vec::with_capacity(num_layers);
        let mut max_proj_elems = vocab_size.min(LM_HEAD_VOCAB_STRIPE) * d_model;
        for l in 0..num_layers {
            let layer = view.layer(l);
            let q_proj = upload_frozen_proj(sess, &layer.q_proj())?;
            let k_proj = upload_frozen_proj(sess, &layer.k_proj())?;
            let v_proj = upload_frozen_proj(sess, &layer.v_proj())?;
            let o_proj = upload_frozen_proj(sess, &layer.o_proj())?;
            let w_gate = upload_frozen_proj(sess, &layer.w_gate())?;
            let w_up = upload_frozen_proj(sess, &layer.w_up())?;
            let w_down = upload_frozen_proj(sess, &layer.w_down())?;
            for p in [&q_proj, &k_proj, &v_proj, &o_proj, &w_gate, &w_up, &w_down] {
                max_proj_elems = max_proj_elems.max(p.rows * p.cols);
            }
            let rope = if let Some(r) = view.layer_rope(l) {
                Some((
                    sess.upload_cached_f32(&r.cos_table)?,
                    sess.upload_cached_f32(&r.sin_table)?,
                ))
            } else {
                None
            };
            dev_layers.push(DevLayerWeights {
                attn_norm: sess.upload_cached_f32(layer.attn_norm())?,
                ffn_norm: sess.upload_cached_f32(layer.ffn_norm())?,
                q_bias: layer
                    .q_bias()
                    .map(|b| sess.upload_cached_f32(b))
                    .transpose()?,
                k_bias: layer
                    .k_bias()
                    .map(|b| sess.upload_cached_f32(b))
                    .transpose()?,
                v_bias: layer
                    .v_bias()
                    .map(|b| sess.upload_cached_f32(b))
                    .transpose()?,
                o_bias: layer
                    .o_bias()
                    .map(|b| sess.upload_cached_f32(b))
                    .transpose()?,
                q_norm: layer
                    .q_norm()
                    .map(|g| sess.upload_cached_f32(g))
                    .transpose()?,
                k_norm: layer
                    .k_norm()
                    .map(|g| sess.upload_cached_f32(g))
                    .transpose()?,
                rope,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                w_gate,
                w_up,
                w_down,
            });
        }
        let d_final_norm = sess.upload_cached_f32(view.final_norm())?;
        let dev_lm_head = upload_lm_head_proj(sess, config, weights)?;

        // Single shared dequant scratch buffer (never duplicates the full 7B model in FP32)
        let d_w_scratch = sess.alloc_f32(max_proj_elems.max(1))?;

        // Upload LoRA A/B parameters and allocate VRAM gradient accumulators
        let init_slices = collect_lora_param_slices(lora);
        let mut d_lora_params = Vec::with_capacity(init_slices.len());
        let mut d_lora_grads = Vec::with_capacity(init_slices.len());
        let mut max_rank = 1usize;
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
                max_rank = max_rank.max(a.rank);
            }
        }
        for s in &init_slices {
            d_lora_params.push(sess.upload_f32(s)?);
            d_lora_grads.push(sess.alloc_zeros_f32(s.len())?);
        }
        let mut host_grads = grad_map.alloc_grads(lora);

        // Activation & scratch VRAM buffers
        let num_act_slots = if opts.checkpoint { 1 } else { num_layers };
        let mut layer_acts = Vec::with_capacity(num_act_slots);
        for _ in 0..num_act_slots {
            layer_acts.push(CudaQLoRALayerActs::alloc(
                sess,
                micro_batch,
                seq_len,
                config,
                with_qk_norm,
            )?);
        }
        let mut d_layer_x_in = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            d_layer_x_in.push(sess.alloc_f32(rows * d_model)?);
        }
        let d_x_after_layers = sess.alloc_f32(rows * d_model)?;
        let d_recompute_sink = if opts.checkpoint {
            Some(sess.alloc_f32(rows * d_model)?)
        } else {
            None
        };
        let d_final_norm_out = sess.alloc_f32(rows * d_model)?;
        let d_final_rstd = sess.alloc_f32(rows)?;
        let d_norm_tmp = sess.alloc_f32(rows * d_model)?;
        let d_h = sess.alloc_f32(rows * d_model)?;
        let d_h_next = sess.alloc_f32(rows * d_model)?;
        let d_dg_dummy = sess.alloc_f32(d_model.max(head_dim))?;

        let d_q_bshd_tmp = sess.alloc_f32(rows * q_dim)?;
        let d_k_bshd_tmp = sess.alloc_f32(rows * kv_dim)?;
        let d_v_bshd_tmp = sess.alloc_f32(rows * kv_dim)?;
        let d_dattn_bshd = sess.alloc_f32(rows * q_dim)?;
        let d_dattn_bhsd = sess.alloc_f32(rows * q_dim)?;
        let d_dq_bhsd = sess.alloc_f32(rows * q_dim)?;
        let d_dk_bhsd = sess.alloc_f32(rows * kv_dim)?;
        let d_dv_bhsd = sess.alloc_f32(rows * kv_dim)?;
        let d_dq_bshd = sess.alloc_f32(rows * q_dim)?;
        let d_dk_bshd = sess.alloc_f32(rows * kv_dim)?;
        let d_dv_bshd = sess.alloc_f32(rows * kv_dim)?;
        let d_sdpa_row_scratch = sess.alloc_f32(micro_batch * num_heads * seq_len)?;
        let d_dgate = sess.alloc_f32(rows * hidden_dim)?;
        let d_dup = sess.alloc_f32(rows * hidden_dim)?;
        let d_dswiglu = sess.alloc_f32(rows * hidden_dim)?;
        let d_lora_tmp = sess.alloc_f32(rows * max_rank)?;
        let d_lora_grad_tmp = sess.alloc_f32(rows * max_rank)?;

        let d_micro_targets = sess.alloc_u64(rows)?;
        let d_logits_chunk = sess.alloc_f32(c_max * vocab_size)?;
        let d_dlogits_chunk = sess.alloc_f32(c_max * vocab_size)?;
        let d_losses_chunk = sess.alloc_f32(c_max)?;
        let d_step_loss = sess.alloc_f32(1)?;
        let d_logits_stripe = sess.alloc_f32(c_max * vocab_size.min(LM_HEAD_VOCAB_STRIPE))?;

        let mut host_x_in = vec![0.0f32; rows * d_model];
        let mut tgt_u64 = vec![0u64; rows];
        let mut optimizer = LoRAOptimizer::new(opts.optimizer, opts.lr, opts.weight_decay)?;
        let mut loss_scaler = if opts.use_loss_scaler {
            DynamicLossScaler::default_enabled()
        } else {
            DynamicLossScaler::disabled()
        };
        let mut loss_history = Vec::with_capacity(opts.steps);

        let run_fwd_block = |sess: &mut CudaVramSession<'_>,
                             l: usize,
                             x_in_ptr: CuDevicePtr,
                             x_out_ptr: CuDevicePtr,
                             act: &CudaQLoRALayerActs,
                             lora_layer: &LayerLoRAAdapters,
                             slots: LayerGradSlots,
                             d_lora_params: &[CudaDeviceBuf]|
         -> OchreResult<()> {
            let lw = &dev_layers[l];
            sess.rmsnorm_fwd_dev(
                x_in_ptr,
                lw.attn_norm,
                act.xn1.ptr(),
                act.rstd1.ptr(),
                rows,
                d_model,
                config.norm_eps,
            )?;
            cuda_proj_fwd(
                sess,
                &lw.q_proj,
                act.xn1.ptr(),
                d_q_bshd_tmp.ptr(),
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.q_proj.as_ref(),
                slots.q,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            cuda_proj_fwd(
                sess,
                &lw.k_proj,
                act.xn1.ptr(),
                d_k_bshd_tmp.ptr(),
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.k_proj.as_ref(),
                slots.k,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            cuda_proj_fwd(
                sess,
                &lw.v_proj,
                act.xn1.ptr(),
                d_v_bshd_tmp.ptr(),
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.v_proj.as_ref(),
                slots.v,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            if let Some(qb) = lw.q_bias {
                sess.add_bias_row_f32(d_q_bshd_tmp.ptr(), qb, rows, q_dim)?;
            }
            if let Some(kb) = lw.k_bias {
                sess.add_bias_row_f32(d_k_bshd_tmp.ptr(), kb, rows, kv_dim)?;
            }
            if let Some(vb) = lw.v_bias {
                sess.add_bias_row_f32(d_v_bshd_tmp.ptr(), vb, rows, kv_dim)?;
            }
            if let (Some(qg), Some(q_pre), Some(q_rstd)) = (lw.q_norm, &act.q_pre_norm, &act.q_rstd)
            {
                sess.copy_f32(d_q_bshd_tmp.ptr(), q_pre.ptr(), rows * q_dim)?;
                sess.rmsnorm_fwd_dev(
                    q_pre.ptr(),
                    qg,
                    d_q_bshd_tmp.ptr(),
                    q_rstd.ptr(),
                    rows * num_heads,
                    head_dim,
                    config.norm_eps,
                )?;
            }
            if let (Some(kg), Some(k_pre), Some(k_rstd)) = (lw.k_norm, &act.k_pre_norm, &act.k_rstd)
            {
                sess.copy_f32(d_k_bshd_tmp.ptr(), k_pre.ptr(), rows * kv_dim)?;
                sess.rmsnorm_fwd_dev(
                    k_pre.ptr(),
                    kg,
                    d_k_bshd_tmp.ptr(),
                    k_rstd.ptr(),
                    rows * num_kv_heads,
                    head_dim,
                    config.norm_eps,
                )?;
            }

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
            if let Some((d_cos, d_sin)) = lw.rope {
                sess.rope(
                    act.q_bhsd.ptr(),
                    d_cos,
                    d_sin,
                    micro_batch,
                    num_heads,
                    seq_len,
                    head_dim,
                    0,
                    false,
                )?;
                sess.rope(
                    act.k_bhsd.ptr(),
                    d_cos,
                    d_sin,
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
            cuda_proj_fwd(
                sess,
                &lw.o_proj,
                act.attn_merged.ptr(),
                act.h_mid.ptr(),
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.o_proj.as_ref(),
                slots.o,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            if let Some(ob) = lw.o_bias {
                sess.add_bias_row_f32(act.h_mid.ptr(), ob, rows, d_model)?;
            }
            sess.add_inplace_dev_f32(act.h_mid.ptr(), x_in_ptr, rows * d_model)?;

            sess.rmsnorm_fwd_dev(
                act.h_mid.ptr(),
                lw.ffn_norm,
                act.xn2.ptr(),
                act.rstd2.ptr(),
                rows,
                d_model,
                config.norm_eps,
            )?;
            cuda_proj_fwd(
                sess,
                &lw.w_gate,
                act.xn2.ptr(),
                act.gate.ptr(),
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.gate_proj.as_ref(),
                slots.gate,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            cuda_proj_fwd(
                sess,
                &lw.w_up,
                act.xn2.ptr(),
                act.up.ptr(),
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.up_proj.as_ref(),
                slots.up,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            sess.swiglu_fwd(
                act.gate.ptr(),
                act.up.ptr(),
                act.swiglu_out.ptr(),
                rows * hidden_dim,
            )?;
            cuda_proj_fwd(
                sess,
                &lw.w_down,
                act.swiglu_out.ptr(),
                x_out_ptr,
                d_w_scratch.ptr(),
                rows,
                gemm_dtype,
                lora_layer.down_proj.as_ref(),
                slots.down,
                d_lora_params,
                d_lora_tmp.ptr(),
            )?;
            sess.add_inplace_dev_f32(x_out_ptr, act.h_mid.ptr(), rows * d_model)
        };

        for step in 0..opts.steps {
            let step_lr =
                compute_step_lr(opts.lr, opts.min_lr, opts.warmup_steps, opts.steps, step)?;
            optimizer.set_lr(step_lr);
            let micro_scale = loss_scaler.current_scale() / (opts.grad_accum_steps as f32);

            for (dg, hg) in d_lora_grads.iter().zip(host_grads.iter()) {
                sess.fill_f32(dg.ptr(), 0.0, hg.len())?;
            }
            sess.fill_f32(d_step_loss.ptr(), 0.0, 1)?;

            // Fetch one batch for this step (either from Fixed slice or streaming TokenDataset)
            let owned_batch;
            let (step_ids, step_tgts, step_batch): (&[usize], &[usize], usize) = match &mut source {
                QLoRABatchSource::Fixed {
                    input_ids,
                    targets,
                    batch,
                    ..
                } => (*input_ids, *targets, *batch),
                QLoRABatchSource::Dataset(ds) => {
                    let b = match ds.next_batch()? {
                        Some(b) => b,
                        None => {
                            ds.reset();
                            ds.next_batch()?.ok_or_else(|| {
                                OchreError::InvalidParameter(
                                    "TokenDataset yielded 0 batches for QLoRA training ( >_< )"
                                        .into(),
                                )
                            })?
                        }
                    };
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
                view.embed_tokens(m_ids, &mut host_x_in)?;
                sess.htod_f32(&d_layer_x_in[0], &host_x_in)?;
                for (dst, &t) in tgt_u64.iter_mut().zip(m_tgts.iter()) {
                    *dst = t as u64;
                }
                sess.htod_u64(&d_micro_targets, &tgt_u64)?;

                for l in 0..num_layers {
                    let x_out_ptr = if l + 1 < num_layers {
                        d_layer_x_in[l + 1].ptr()
                    } else {
                        d_x_after_layers.ptr()
                    };
                    let act_idx = if opts.checkpoint { 0 } else { l };
                    run_fwd_block(
                        sess,
                        l,
                        d_layer_x_in[l].ptr(),
                        x_out_ptr,
                        &layer_acts[act_idx],
                        &lora.layers[l],
                        grad_map.layers[l],
                        &d_lora_params,
                    )?;
                }

                sess.rmsnorm_fwd_dev(
                    d_x_after_layers.ptr(),
                    d_final_norm,
                    d_final_norm_out.ptr(),
                    d_final_rstd.ptr(),
                    rows,
                    d_model,
                    config.norm_eps,
                )?;

                // Vocab-striped Chunked Linear Cross-Entropy (never materializes full FP32 lm_head)
                let mut start = 0usize;
                while start < rows {
                    let c = (rows - start).min(c_max);
                    let hidden_c_ptr = d_final_norm_out.ptr_offset_f32(start * d_model);
                    let dnorm_c_ptr = d_norm_tmp.ptr_offset_f32(start * d_model);
                    let tgt_c_ptr = d_micro_targets.ptr_offset_u64(start);
                    let chunk_grad_alpha = micro_scale * (c as f32) / (rows as f32);

                    if dev_lm_head.qtype == QuantType::F32 {
                        sess.sgemm_dev(
                            c,
                            vocab_size,
                            d_model,
                            hidden_c_ptr,
                            dev_lm_head.ptr,
                            d_logits_chunk.ptr(),
                            false,
                            true,
                            1.0,
                            0.0,
                            gemm_dtype,
                        )?;
                    } else {
                        let mut v0 = 0usize;
                        while v0 < vocab_size {
                            let v_len = (vocab_size - v0).min(LM_HEAD_VOCAB_STRIPE);
                            let head_slice_ptr =
                                dev_lm_head.ptr + (v0 * dev_lm_head.row_bytes) as u64;
                            sess.quant_dequant_to_f32_dev(
                                head_slice_ptr,
                                d_w_scratch.ptr(),
                                v_len,
                                d_model,
                                dev_lm_head.qtype,
                            )?;
                            if v0 == 0 && v_len == vocab_size {
                                sess.sgemm_dev(
                                    c,
                                    v_len,
                                    d_model,
                                    hidden_c_ptr,
                                    d_w_scratch.ptr(),
                                    d_logits_chunk.ptr(),
                                    false,
                                    true,
                                    1.0,
                                    0.0,
                                    gemm_dtype,
                                )?;
                            } else {
                                sess.sgemm_dev(
                                    c,
                                    v_len,
                                    d_model,
                                    hidden_c_ptr,
                                    d_w_scratch.ptr(),
                                    d_logits_stripe.ptr(),
                                    false,
                                    true,
                                    1.0,
                                    0.0,
                                    gemm_dtype,
                                )?;
                                for r_i in 0..c {
                                    sess.copy_f32(
                                        d_logits_stripe.ptr_offset_f32(r_i * v_len),
                                        d_logits_chunk.ptr_offset_f32(r_i * vocab_size + v0),
                                        v_len,
                                    )?;
                                }
                            }
                            v0 += v_len;
                        }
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

                    if dev_lm_head.qtype == QuantType::F32 {
                        sess.sgemm_dev(
                            c,
                            d_model,
                            vocab_size,
                            d_dlogits_chunk.ptr(),
                            dev_lm_head.ptr,
                            dnorm_c_ptr,
                            false,
                            false,
                            chunk_grad_alpha,
                            0.0,
                            gemm_dtype,
                        )?;
                    } else {
                        let mut v0 = 0usize;
                        while v0 < vocab_size {
                            let v_len = (vocab_size - v0).min(LM_HEAD_VOCAB_STRIPE);
                            let head_slice_ptr =
                                dev_lm_head.ptr + (v0 * dev_lm_head.row_bytes) as u64;
                            sess.quant_dequant_to_f32_dev(
                                head_slice_ptr,
                                d_w_scratch.ptr(),
                                v_len,
                                d_model,
                                dev_lm_head.qtype,
                            )?;
                            let beta = if v0 == 0 { 0.0 } else { 1.0 };
                            if v0 == 0 && v_len == vocab_size {
                                sess.sgemm_dev(
                                    c,
                                    d_model,
                                    v_len,
                                    d_dlogits_chunk.ptr(),
                                    d_w_scratch.ptr(),
                                    dnorm_c_ptr,
                                    false,
                                    false,
                                    chunk_grad_alpha,
                                    beta,
                                    gemm_dtype,
                                )?;
                            } else {
                                for r_i in 0..c {
                                    sess.copy_f32(
                                        d_dlogits_chunk.ptr_offset_f32(r_i * vocab_size + v0),
                                        d_logits_stripe.ptr_offset_f32(r_i * v_len),
                                        v_len,
                                    )?;
                                }
                                sess.sgemm_dev(
                                    c,
                                    d_model,
                                    v_len,
                                    d_logits_stripe.ptr(),
                                    d_w_scratch.ptr(),
                                    dnorm_c_ptr,
                                    false,
                                    false,
                                    chunk_grad_alpha,
                                    beta,
                                    gemm_dtype,
                                )?;
                            }
                            v0 += v_len;
                        }
                    }
                    start += c;
                }

                sess.rmsnorm_bwd_dev(
                    d_norm_tmp.ptr(),
                    d_x_after_layers.ptr(),
                    d_final_norm,
                    d_final_rstd.ptr(),
                    d_h.ptr(),
                    d_dg_dummy.ptr(),
                    rows,
                    d_model,
                    false,
                )?;

                for l in (0..num_layers).rev() {
                    let act_idx = if opts.checkpoint { 0 } else { l };
                    if let Some(ref sink) = d_recompute_sink {
                        run_fwd_block(
                            sess,
                            l,
                            d_layer_x_in[l].ptr(),
                            sink.ptr(),
                            &layer_acts[0],
                            &lora.layers[l],
                            grad_map.layers[l],
                            &d_lora_params,
                        )?;
                    }
                    let act = &layer_acts[act_idx];
                    let lw = &dev_layers[l];
                    let lora_layer = &lora.layers[l];
                    let slots = grad_map.layers[l];

                    // FFN backward: w_down -> swiglu -> w_gate/w_up -> ffn_norm
                    cuda_proj_bwd(
                        sess,
                        &lw.w_down,
                        d_h.ptr(),
                        act.swiglu_out.ptr(),
                        d_dswiglu.ptr(),
                        0.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.down_proj.as_ref(),
                        slots.down,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    sess.swiglu_bwd(
                        d_dswiglu.ptr(),
                        act.gate.ptr(),
                        act.up.ptr(),
                        d_dgate.ptr(),
                        d_dup.ptr(),
                        rows * hidden_dim,
                    )?;
                    cuda_proj_bwd(
                        sess,
                        &lw.w_gate,
                        d_dgate.ptr(),
                        act.xn2.ptr(),
                        d_norm_tmp.ptr(),
                        0.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.gate_proj.as_ref(),
                        slots.gate,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    cuda_proj_bwd(
                        sess,
                        &lw.w_up,
                        d_dup.ptr(),
                        act.xn2.ptr(),
                        d_norm_tmp.ptr(),
                        1.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.up_proj.as_ref(),
                        slots.up,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    sess.rmsnorm_bwd_dev(
                        d_norm_tmp.ptr(),
                        act.h_mid.ptr(),
                        lw.ffn_norm,
                        act.rstd2.ptr(),
                        d_h_next.ptr(),
                        d_dg_dummy.ptr(),
                        rows,
                        d_model,
                        false,
                    )?;
                    sess.add_inplace_dev_f32(d_h.ptr(), d_h_next.ptr(), rows * d_model)?;

                    // Attention backward: o_proj -> Flash SDPA -> RoPE -> QK-Norm -> q/k/v_proj -> attn_norm
                    cuda_proj_bwd(
                        sess,
                        &lw.o_proj,
                        d_h.ptr(),
                        act.attn_merged.ptr(),
                        d_dattn_bshd.ptr(),
                        0.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.o_proj.as_ref(),
                        slots.o,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    sess.bshd_to_bhsd_dev(
                        d_dattn_bshd.ptr(),
                        d_dattn_bhsd.ptr(),
                        micro_batch,
                        seq_len,
                        num_heads,
                        head_dim,
                    )?;
                    sess.flash_sdpa_bwd(
                        d_dattn_bhsd.ptr(),
                        act.q_bhsd.ptr(),
                        act.k_bhsd.ptr(),
                        act.v_bhsd.ptr(),
                        act.attn_bhsd.ptr(),
                        act.lse.ptr(),
                        d_sdpa_row_scratch.ptr(),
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
                    if let Some((d_cos, d_sin)) = lw.rope {
                        sess.rope(
                            d_dq_bhsd.ptr(),
                            d_cos,
                            d_sin,
                            micro_batch,
                            num_heads,
                            seq_len,
                            head_dim,
                            0,
                            true,
                        )?;
                        sess.rope(
                            d_dk_bhsd.ptr(),
                            d_cos,
                            d_sin,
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
                        d_dq_bshd.ptr(),
                        micro_batch,
                        num_heads,
                        seq_len,
                        head_dim,
                    )?;
                    sess.bhsd_to_bshd_dev(
                        d_dk_bhsd.ptr(),
                        d_dk_bshd.ptr(),
                        micro_batch,
                        num_kv_heads,
                        seq_len,
                        head_dim,
                    )?;
                    sess.bhsd_to_bshd_dev(
                        d_dv_bhsd.ptr(),
                        d_dv_bshd.ptr(),
                        micro_batch,
                        num_kv_heads,
                        seq_len,
                        head_dim,
                    )?;
                    if let (Some(qg), Some(q_pre), Some(q_rstd)) =
                        (lw.q_norm, &act.q_pre_norm, &act.q_rstd)
                    {
                        sess.rmsnorm_bwd_dev(
                            d_dq_bshd.ptr(),
                            q_pre.ptr(),
                            qg,
                            q_rstd.ptr(),
                            d_q_bshd_tmp.ptr(),
                            d_dg_dummy.ptr(),
                            rows * num_heads,
                            head_dim,
                            false,
                        )?;
                        sess.copy_f32(d_q_bshd_tmp.ptr(), d_dq_bshd.ptr(), rows * q_dim)?;
                    }
                    if let (Some(kg), Some(k_pre), Some(k_rstd)) =
                        (lw.k_norm, &act.k_pre_norm, &act.k_rstd)
                    {
                        sess.rmsnorm_bwd_dev(
                            d_dk_bshd.ptr(),
                            k_pre.ptr(),
                            kg,
                            k_rstd.ptr(),
                            d_k_bshd_tmp.ptr(),
                            d_dg_dummy.ptr(),
                            rows * num_kv_heads,
                            head_dim,
                            false,
                        )?;
                        sess.copy_f32(d_k_bshd_tmp.ptr(), d_dk_bshd.ptr(), rows * kv_dim)?;
                    }

                    cuda_proj_bwd(
                        sess,
                        &lw.q_proj,
                        d_dq_bshd.ptr(),
                        act.xn1.ptr(),
                        d_norm_tmp.ptr(),
                        0.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.q_proj.as_ref(),
                        slots.q,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    cuda_proj_bwd(
                        sess,
                        &lw.k_proj,
                        d_dk_bshd.ptr(),
                        act.xn1.ptr(),
                        d_norm_tmp.ptr(),
                        1.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.k_proj.as_ref(),
                        slots.k,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    cuda_proj_bwd(
                        sess,
                        &lw.v_proj,
                        d_dv_bshd.ptr(),
                        act.xn1.ptr(),
                        d_norm_tmp.ptr(),
                        1.0,
                        d_w_scratch.ptr(),
                        rows,
                        gemm_dtype,
                        lora_layer.v_proj.as_ref(),
                        slots.v,
                        &d_lora_params,
                        &d_lora_grads,
                        d_lora_tmp.ptr(),
                        d_lora_grad_tmp.ptr(),
                    )?;
                    sess.rmsnorm_bwd_dev(
                        d_norm_tmp.ptr(),
                        d_layer_x_in[l].ptr(),
                        lw.attn_norm,
                        act.rstd1.ptr(),
                        d_h_next.ptr(),
                        d_dg_dummy.ptr(),
                        rows,
                        d_model,
                        false,
                    )?;
                    sess.add_inplace_dev_f32(d_h.ptr(), d_h_next.ptr(), rows * d_model)?;
                }
            }

            // Read accumulated step loss and tiny LoRA gradients from VRAM
            sess.sync()?;
            let mut step_loss_arr = [0.0f32; 1];
            sess.dtoh_f32(&mut step_loss_arr, &d_step_loss)?;
            let step_loss = step_loss_arr[0] / ((rows * opts.grad_accum_steps) as f32);
            loss_history.push(step_loss);

            for (dg, hg) in d_lora_grads.iter().zip(host_grads.iter_mut()) {
                sess.dtoh_f32(hg, dg)?;
            }
            let all_finite = loss_scaler.unscale_and_check_vecs(&mut host_grads);
            loss_scaler.update(!all_finite);
            if !all_finite {
                continue;
            }
            if let Some(max_norm) = opts.grad_clip {
                clip_grad_vecs_inplace(&mut host_grads, max_norm);
            }
            optimizer.step_lora(lora, &host_grads)?;

            // Upload updated tiny LoRA adapters back to VRAM for next step
            let updated_slices = collect_lora_param_slices(lora);
            for (dp, s) in d_lora_params.iter().zip(updated_slices.iter()) {
                sess.htod_f32(dp, s)?;
            }
        }

        Ok(loss_history)
    })
}
