// OchreML Distributed Training: ZeRO-2 Optimizer/Gradient Sharding & Megatron Tensor Parallelism (*≧ω≦*)
// Uses dynamic `libnccl.so.2` collectives when multi-GPU CUDA is available, with exact CPU fallback.

use crate::error::{OchreError, OchreResult};
use crate::nn::gemm_f32::sgemm;
use crate::nn::optim::{AdamW8bit, DynamicLossScaler};
use crate::nn::simd_math::simd_adamw_step_f32;
use rayon::prelude::*;

#[inline]
fn sgemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let _ = sgemm(m, n, k, a, b, c, false, true, 1.0, 0.0);
}

#[inline]
fn sgemm_nn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let _ = sgemm(m, n, k, a, b, c, false, false, 1.0, 0.0);
}

#[inline]
fn sgemm_tn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    let _ = sgemm(m, n, k, a, b, c, true, false, 1.0, 0.0);
}

#[cfg(feature = "cuda-dynamic")]
use crate::backends::nccl;

/// Dispatches `ReduceScatter` across `gpu_ids` via NCCL when available, else exact CPU reduction.
pub fn collective_reduce_scatter(
    per_rank_inputs: &[Vec<f32>],
    gpu_ids: &[usize],
    average: bool,
) -> OchreResult<Vec<Vec<f32>>> {
    if per_rank_inputs.is_empty() {
        return Err(OchreError::EmptyData);
    }
    #[cfg(feature = "cuda-dynamic")]
    {
        let (out, _backend) =
            nccl::reduce_scatter_f32_multi_gpu(per_rank_inputs, gpu_ids, average)?;
        Ok(out)
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        let _ = gpu_ids;
        let nranks = per_rank_inputs.len();
        let total_len = per_rank_inputs[0].len();
        if !total_len.is_multiple_of(nranks) {
            return Err(OchreError::InvalidParameter(format!(
                "collective_reduce_scatter input len ({total_len}) must be divisible by nranks ({nranks}) ( >_< )"
            )));
        }
        let recv_count = total_len / nranks;
        let scale = if average {
            1.0f64 / (nranks as f64)
        } else {
            1.0f64
        };
        let outputs: Vec<Vec<f32>> = (0..nranks)
            .into_par_iter()
            .map(|r| {
                let start = r * recv_count;
                let mut shard = vec![0.0f32; recv_count];
                for i in 0..recv_count {
                    let mut sum = 0.0f64;
                    for inp in per_rank_inputs {
                        sum += inp[start + i] as f64;
                    }
                    shard[i] = (sum * scale) as f32;
                }
                shard
            })
            .collect();
        Ok(outputs)
    }
}

/// Dispatches `AllGather` across `gpu_ids` via NCCL when available, else exact CPU gather.
pub fn collective_all_gather(
    per_rank_shards: &[Vec<f32>],
    gpu_ids: &[usize],
) -> OchreResult<Vec<Vec<f32>>> {
    if per_rank_shards.is_empty() {
        return Err(OchreError::EmptyData);
    }
    #[cfg(feature = "cuda-dynamic")]
    {
        let (out, _backend) = nccl::all_gather_f32_multi_gpu(per_rank_shards, gpu_ids)?;
        Ok(out)
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        let _ = gpu_ids;
        let nranks = per_rank_shards.len();
        let send_count = per_rank_shards[0].len();
        let mut gathered = Vec::with_capacity(nranks * send_count);
        for shard in per_rank_shards {
            if shard.len() != send_count {
                return Err(OchreError::InvalidParameter(format!(
                    "collective_all_gather shard len {} != expected {send_count} ( >_< )",
                    shard.len()
                )));
            }
            gathered.extend_from_slice(shard);
        }
        Ok(vec![gathered; nranks])
    }
}

/// Dispatches `AllReduce` across `gpu_ids` via NCCL when available, else exact CPU reduction.
pub fn collective_all_reduce(
    per_rank_bufs: &mut [Vec<f32>],
    gpu_ids: &[usize],
    average: bool,
) -> OchreResult<()> {
    if per_rank_bufs.is_empty() {
        return Err(OchreError::EmptyData);
    }
    #[cfg(feature = "cuda-dynamic")]
    {
        let _ = nccl::all_reduce_f32_multi_gpu(per_rank_bufs, gpu_ids, average)?;
        Ok(())
    }
    #[cfg(not(feature = "cuda-dynamic"))]
    {
        let _ = gpu_ids;
        let nranks = per_rank_bufs.len();
        let len = per_rank_bufs[0].len();
        let scale = if average {
            1.0f64 / (nranks as f64)
        } else {
            1.0f64
        };
        let reduced: Vec<f32> = (0..len)
            .into_par_iter()
            .map(|i| {
                let mut sum = 0.0f64;
                for buf in per_rank_bufs.iter() {
                    sum += buf[i] as f64;
                }
                (sum * scale) as f32
            })
            .collect();
        for buf in per_rank_bufs.iter_mut() {
            buf.copy_from_slice(&reduced);
        }
        Ok(())
    }
}

enum Zero2RankOpt {
    Fp32 { m: Vec<f32>, v: Vec<f32> },
    Bit8(AdamW8bit),
}

impl Zero2RankOpt {
    fn state_bytes(&self) -> usize {
        match self {
            Self::Fp32 { m, v } => (m.len() + v.len()) * std::mem::size_of::<f32>(),
            Self::Bit8(opt) => opt.state_bytes(),
        }
    }
}

/// ZeRO Stage-2 sharded optimizer & gradient state across `nranks` workers (＾▽＾).
///
/// Each rank owns only `ceil(total_params / nranks)` elements of the optimizer moments (`m`, `v`)
/// and updates only its own parameter shard after `ReduceScatter`, followed by `AllGather` to
/// materialize full weights for the next forward pass.
pub struct Zero2OptimizerState {
    nranks: usize,
    total_params: usize,
    padded_total: usize,
    shard_len: usize,
    param_lens: Vec<usize>,
    rank_opts: Vec<Zero2RankOpt>,
    master_shards: Option<Vec<Vec<f32>>>,
    opt_step: usize,
}

impl Zero2OptimizerState {
    /// Initializes ZeRO-2 sharded optimizer state for `param_lens` across `nranks` workers.
    pub fn new(
        param_lens: &[usize],
        nranks: usize,
        optimizer_8bit: bool,
        keep_master_shards: bool,
        initial_params: Option<&[&[f32]]>,
        lr: f32,
        weight_decay: f32,
    ) -> OchreResult<Self> {
        if nranks == 0 {
            return Err(OchreError::InvalidParameter(
                "Zero2OptimizerState nranks must be > 0 ( >_< )".into(),
            ));
        }
        let total_params: usize = param_lens.iter().sum();
        let shard_len = total_params.div_ceil(nranks);
        let padded_total = shard_len * nranks;

        let mut rank_opts = Vec::with_capacity(nranks);
        for _ in 0..nranks {
            if optimizer_8bit {
                rank_opts.push(Zero2RankOpt::Bit8(AdamW8bit::with_lr(lr, weight_decay)?));
            } else {
                rank_opts.push(Zero2RankOpt::Fp32 {
                    m: vec![0.0f32; shard_len],
                    v: vec![0.0f32; shard_len],
                });
            }
        }

        let master_shards = if keep_master_shards {
            let mut flat = vec![0.0f32; padded_total];
            if let Some(params) = initial_params {
                let mut offset = 0usize;
                for p in params {
                    flat[offset..offset + p.len()].copy_from_slice(p);
                    offset += p.len();
                }
            }
            let shards = (0..nranks)
                .map(|r| flat[r * shard_len..(r + 1) * shard_len].to_vec())
                .collect();
            Some(shards)
        } else {
            None
        };

        Ok(Self {
            nranks,
            total_params,
            padded_total,
            shard_len,
            param_lens: param_lens.to_vec(),
            rank_opts,
            master_shards,
            opt_step: 0,
        })
    }

    /// Number of parameter elements owned by each rank's optimizer shard.
    #[inline]
    pub fn shard_len(&self) -> usize {
        self.shard_len
    }

    /// Optimizer state memory footprint in bytes on rank 0 (`~1/nranks` of standard DDP).
    pub fn state_bytes_per_rank(&self) -> usize {
        self.rank_opts.first().map_or(0, Zero2RankOpt::state_bytes)
    }

    /// Executes one ZeRO-2 step:
    /// 1. Flatten per-rank gradients -> `ReduceScatter` (average across ranks).
    /// 2. Optional `DynamicLossScaler` unscale + global L2 gradient clipping across shards.
    /// 3. Sharded `AdamW` / `AdamW8bit` step (each rank updates only its own `shard_len` slice).
    /// 4. `AllGather` updated parameter shards back into `params`.
    ///
    /// Returns `Ok(true)` if the optimizer step was applied, or `Ok(false)` if skipped due to
    /// non-finite gradients under `DynamicLossScaler`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        params: &mut [&mut [f32]],
        per_rank_grads: &[Vec<Vec<f32>>],
        gpu_ids: &[usize],
        step_lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
        loss_scaler: &mut DynamicLossScaler,
    ) -> OchreResult<bool> {
        if per_rank_grads.len() != self.nranks {
            return Err(OchreError::InvalidParameter(format!(
                "Zero2OptimizerState expected {} rank grad sets, got {} ( >_< )",
                self.nranks,
                per_rank_grads.len()
            )));
        }
        if params.len() != self.param_lens.len() {
            return Err(OchreError::LengthMismatch {
                features: params.len(),
                targets: self.param_lens.len(),
            });
        }

        // 1. Pack per-rank gradients into flat padded buffers for ReduceScatter.
        let flat_grads: Vec<Vec<f32>> = per_rank_grads
            .par_iter()
            .map(|rank_g| {
                let mut buf = vec![0.0f32; self.padded_total];
                let mut offset = 0usize;
                for g in rank_g {
                    buf[offset..offset + g.len()].copy_from_slice(g);
                    offset += g.len();
                }
                buf
            })
            .collect();

        // 2. ReduceScatter averaged gradients so each rank holds only its shard.
        let mut grad_shards = collective_reduce_scatter(&flat_grads, gpu_ids, true)?;

        // 3. Unscale + finite check across all shards.
        let all_finite = loss_scaler.unscale_and_check_vecs(&mut grad_shards);
        loss_scaler.update(!all_finite);
        if !all_finite {
            return Ok(false);
        }

        // 4. Global L2 norm clip computed over the sharded gradients.
        if let Some(max_norm) = grad_clip
            && max_norm > 0.0
        {
            let mut sum_sq = 0.0f64;
            for (r, shard) in grad_shards.iter().enumerate() {
                let start = r * self.shard_len;
                let valid = self.total_params.saturating_sub(start).min(self.shard_len);
                for &g in &shard[..valid] {
                    sum_sq += (g as f64) * (g as f64);
                }
            }
            let norm = sum_sq.sqrt() as f32;
            if norm > max_norm && norm > 0.0 {
                let scale = max_norm / norm;
                for shard in &mut grad_shards {
                    for g in shard.iter_mut() {
                        *g *= scale;
                    }
                }
            }
        }

        // 5. Extract parameter shards (or use persistent FP32 master shards) and run sharded update.
        self.opt_step = self.opt_step.saturating_add(1);
        let opt_step = self.opt_step;
        let mut param_shards: Vec<Vec<f32>> = if let Some(ref mut masters) = self.master_shards {
            std::mem::take(masters)
        } else {
            let mut flat_p = vec![0.0f32; self.padded_total];
            let mut offset = 0usize;
            for p in params.iter() {
                flat_p[offset..offset + p.len()].copy_from_slice(p);
                offset += p.len();
            }
            (0..self.nranks)
                .map(|r| flat_p[r * self.shard_len..(r + 1) * self.shard_len].to_vec())
                .collect()
        };

        let results: Vec<OchreResult<()>> = param_shards
            .par_iter_mut()
            .zip(grad_shards.par_iter())
            .zip(self.rank_opts.par_iter_mut())
            .map(|((p_shard, g_shard), opt)| match opt {
                Zero2RankOpt::Fp32 { m, v } => {
                    simd_adamw_step_f32(
                        p_shard,
                        g_shard,
                        m,
                        v,
                        step_lr,
                        0.9,
                        0.999,
                        1e-8,
                        weight_decay,
                        opt_step,
                    );
                    Ok(())
                }
                Zero2RankOpt::Bit8(opt8) => {
                    opt8.set_lr(step_lr);
                    let mut p_slices = [p_shard.as_mut_slice()];
                    let g_slices = [g_shard.as_slice()];
                    opt8.step_slices(&mut p_slices, &g_slices)
                }
            })
            .collect();
        for res in results {
            res?;
        }

        // 6. AllGather updated parameter shards across ranks and scatter back into model weights.
        let gathered = collective_all_gather(&param_shards, gpu_ids)?;
        if self.master_shards.is_some() {
            self.master_shards = Some(param_shards);
        }
        let full_updated = &gathered[0];
        let mut offset = 0usize;
        for p in params.iter_mut() {
            let len = p.len();
            p.copy_from_slice(&full_updated[offset..offset + len]);
            offset += len;
        }

        Ok(true)
    }
}

/// Return type for [`ColumnParallelLinear::backward`]: `(d_x, d_W_shards, Option<d_b_shards>)`.
pub type ColumnParallelBackward = (Vec<f32>, Vec<Vec<f32>>, Option<Vec<Vec<f32>>>);

/// Return type for [`RowParallelLinear::backward`]: `(d_x_shards, d_W_shards, Option<d_b>)`.
pub type RowParallelBackward = (Vec<Vec<f32>>, Vec<Vec<f32>>, Option<Vec<f32>>);

type RankBackwardTuple = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);

/// Megatron-LM Column-Parallel Linear projection (`W` sharded along `out_features`) (＾▽＾).
///
/// Each rank `r` stores `W_r` of shape `[out_per_rank, in_features]` and optional `b_r` of shape
/// `[out_per_rank]`. Forward requires zero communication; backward sums `d_x` via `AllReduce`.
#[derive(Clone, Debug)]
pub struct ColumnParallelLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub out_per_rank: usize,
    pub nranks: usize,
    pub gpu_ids: Vec<usize>,
    /// Per-rank sharded weight `[out_per_rank, in_features]`.
    pub weight_shards: Vec<Vec<f32>>,
    /// Optional per-rank sharded bias `[out_per_rank]`.
    pub bias_shards: Option<Vec<Vec<f32>>>,
}

impl ColumnParallelLinear {
    /// Shards a full row-major weight `[out_features, in_features]` across `nranks`.
    pub fn from_full_weights(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_features: usize,
        in_features: usize,
        nranks: usize,
        gpu_ids: Vec<usize>,
    ) -> OchreResult<Self> {
        if nranks == 0 || !out_features.is_multiple_of(nranks) {
            return Err(OchreError::InvalidParameter(format!(
                "ColumnParallelLinear out_features ({out_features}) must be divisible by nranks ({nranks}) ( >_< )"
            )));
        }
        if weight.len() != out_features * in_features {
            return Err(OchreError::InvalidParameter(format!(
                "ColumnParallelLinear weight len {} != {}*{} ( >_< )",
                weight.len(),
                out_features,
                in_features
            )));
        }
        let out_per_rank = out_features / nranks;
        let shard_elems = out_per_rank * in_features;
        let weight_shards: Vec<Vec<f32>> = (0..nranks)
            .map(|r| weight[r * shard_elems..(r + 1) * shard_elems].to_vec())
            .collect();
        let bias_shards = match bias {
            Some(b) => {
                if b.len() != out_features {
                    return Err(OchreError::InvalidParameter(format!(
                        "ColumnParallelLinear bias len {} != {out_features} ( >_< )",
                        b.len()
                    )));
                }
                Some(
                    (0..nranks)
                        .map(|r| b[r * out_per_rank..(r + 1) * out_per_rank].to_vec())
                        .collect(),
                )
            }
            None => None,
        };
        Ok(Self {
            in_features,
            out_features,
            out_per_rank,
            nranks,
            gpu_ids,
            weight_shards,
            bias_shards,
        })
    }

    /// Forward pass returning per-rank sharded outputs `[rows, out_per_rank]` (zero communication).
    pub fn forward(&self, x: &[f32], rows: usize) -> OchreResult<Vec<Vec<f32>>> {
        if x.len() != rows * self.in_features {
            return Err(OchreError::InvalidParameter(format!(
                "ColumnParallelLinear::forward input len {} != {}*{} ( >_< )",
                x.len(),
                rows,
                self.in_features
            )));
        }
        let outputs: Vec<Vec<f32>> = (0..self.nranks)
            .into_par_iter()
            .map(|r| {
                let mut y = vec![0.0f32; rows * self.out_per_rank];
                sgemm_nt(
                    x,
                    &self.weight_shards[r],
                    &mut y,
                    rows,
                    self.in_features,
                    self.out_per_rank,
                );
                if let Some(ref bs) = self.bias_shards {
                    let b = &bs[r];
                    for row in 0..rows {
                        let base = row * self.out_per_rank;
                        for j in 0..self.out_per_rank {
                            y[base + j] += b[j];
                        }
                    }
                }
                y
            })
            .collect();
        Ok(outputs)
    }

    /// Backward pass: computes local `(d_W_r, d_b_r)` per rank and `AllReduce`-sums `d_x`.
    pub fn backward(
        &self,
        x: &[f32],
        d_ys: &[Vec<f32>],
        rows: usize,
    ) -> OchreResult<ColumnParallelBackward> {
        if d_ys.len() != self.nranks {
            return Err(OchreError::InvalidParameter(format!(
                "ColumnParallelLinear::backward expected {} grad shards, got {} ( >_< )",
                self.nranks,
                d_ys.len()
            )));
        }
        let mut d_x_partials: Vec<Vec<f32>> = Vec::with_capacity(self.nranks);
        let mut d_w_shards: Vec<Vec<f32>> = Vec::with_capacity(self.nranks);
        let mut d_b_shards: Option<Vec<Vec<f32>>> = self
            .bias_shards
            .as_ref()
            .map(|_| Vec::with_capacity(self.nranks));

        let per_rank: Vec<RankBackwardTuple> = (0..self.nranks)
            .into_par_iter()
            .map(|r| {
                let dy = &d_ys[r];
                let mut dx = vec![0.0f32; rows * self.in_features];
                sgemm_nn(
                    dy,
                    &self.weight_shards[r],
                    &mut dx,
                    rows,
                    self.out_per_rank,
                    self.in_features,
                );
                let mut dw = vec![0.0f32; self.out_per_rank * self.in_features];
                sgemm_tn(dy, x, &mut dw, self.out_per_rank, rows, self.in_features);
                let db = self.bias_shards.as_ref().map(|_| {
                    let mut acc = vec![0.0f32; self.out_per_rank];
                    for row in 0..rows {
                        let base = row * self.out_per_rank;
                        for j in 0..self.out_per_rank {
                            acc[j] += dy[base + j];
                        }
                    }
                    acc
                });
                (dx, dw, db)
            })
            .collect();

        for (dx, dw, db) in per_rank {
            d_x_partials.push(dx);
            d_w_shards.push(dw);
            if let (Some(dbs), Some(b)) = (d_b_shards.as_mut(), db) {
                dbs.push(b);
            }
        }
        collective_all_reduce(&mut d_x_partials, &self.gpu_ids, false)?;
        Ok((d_x_partials.swap_remove(0), d_w_shards, d_b_shards))
    }
}

/// Megatron-LM Row-Parallel Linear projection (`W` sharded along `in_features`) (＾▽＾).
///
/// Each rank `r` stores `W_r` of shape `[out_features, in_per_rank]`. Forward computes partial
/// matmuls and sums across ranks via `AllReduce`; backward requires zero communication.
#[derive(Clone, Debug)]
pub struct RowParallelLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub in_per_rank: usize,
    pub nranks: usize,
    pub gpu_ids: Vec<usize>,
    /// Per-rank sharded weight `[out_features, in_per_rank]`.
    pub weight_shards: Vec<Vec<f32>>,
    /// Optional unsharded output bias `[out_features]`.
    pub bias: Option<Vec<f32>>,
}

impl RowParallelLinear {
    /// Shards a full row-major weight `[out_features, in_features]` across `nranks` along columns.
    pub fn from_full_weights(
        weight: &[f32],
        bias: Option<&[f32]>,
        out_features: usize,
        in_features: usize,
        nranks: usize,
        gpu_ids: Vec<usize>,
    ) -> OchreResult<Self> {
        if nranks == 0 || !in_features.is_multiple_of(nranks) {
            return Err(OchreError::InvalidParameter(format!(
                "RowParallelLinear in_features ({in_features}) must be divisible by nranks ({nranks}) ( >_< )"
            )));
        }
        if weight.len() != out_features * in_features {
            return Err(OchreError::InvalidParameter(format!(
                "RowParallelLinear weight len {} != {}*{} ( >_< )",
                weight.len(),
                out_features,
                in_features
            )));
        }
        let in_per_rank = in_features / nranks;
        let weight_shards: Vec<Vec<f32>> = (0..nranks)
            .map(|r| {
                let col_start = r * in_per_rank;
                let mut shard = vec![0.0f32; out_features * in_per_rank];
                for o in 0..out_features {
                    let src = &weight
                        [o * in_features + col_start..o * in_features + col_start + in_per_rank];
                    shard[o * in_per_rank..(o + 1) * in_per_rank].copy_from_slice(src);
                }
                shard
            })
            .collect();
        let bias_owned = match bias {
            Some(b) => {
                if b.len() != out_features {
                    return Err(OchreError::InvalidParameter(format!(
                        "RowParallelLinear bias len {} != {out_features} ( >_< )",
                        b.len()
                    )));
                }
                Some(b.to_vec())
            }
            None => None,
        };
        Ok(Self {
            in_features,
            out_features,
            in_per_rank,
            nranks,
            gpu_ids,
            weight_shards,
            bias: bias_owned,
        })
    }

    /// Forward pass: takes per-rank sharded inputs `[rows, in_per_rank]` and returns `AllReduce`-summed
    /// output `[rows, out_features]`.
    pub fn forward(&self, x_shards: &[Vec<f32>], rows: usize) -> OchreResult<Vec<f32>> {
        if x_shards.len() != self.nranks {
            return Err(OchreError::InvalidParameter(format!(
                "RowParallelLinear::forward expected {} input shards, got {} ( >_< )",
                self.nranks,
                x_shards.len()
            )));
        }
        let mut partials: Vec<Vec<f32>> = (0..self.nranks)
            .into_par_iter()
            .map(|r| {
                let mut y = vec![0.0f32; rows * self.out_features];
                sgemm_nt(
                    &x_shards[r],
                    &self.weight_shards[r],
                    &mut y,
                    rows,
                    self.in_per_rank,
                    self.out_features,
                );
                y
            })
            .collect();
        collective_all_reduce(&mut partials, &self.gpu_ids, false)?;
        let mut out = partials.swap_remove(0);
        if let Some(ref b) = self.bias {
            for row in 0..rows {
                let base = row * self.out_features;
                for j in 0..self.out_features {
                    out[base + j] += b[j];
                }
            }
        }
        Ok(out)
    }

    /// Backward pass: computes local `(d_x_r, d_W_r)` per rank (zero communication) and `d_b`.
    pub fn backward(
        &self,
        x_shards: &[Vec<f32>],
        d_y: &[f32],
        rows: usize,
    ) -> OchreResult<RowParallelBackward> {
        if x_shards.len() != self.nranks {
            return Err(OchreError::InvalidParameter(format!(
                "RowParallelLinear::backward expected {} input shards, got {} ( >_< )",
                self.nranks,
                x_shards.len()
            )));
        }
        let per_rank: Vec<(Vec<f32>, Vec<f32>)> = (0..self.nranks)
            .into_par_iter()
            .map(|r| {
                let mut dx = vec![0.0f32; rows * self.in_per_rank];
                sgemm_nn(
                    d_y,
                    &self.weight_shards[r],
                    &mut dx,
                    rows,
                    self.out_features,
                    self.in_per_rank,
                );
                let mut dw = vec![0.0f32; self.out_features * self.in_per_rank];
                sgemm_tn(
                    d_y,
                    &x_shards[r],
                    &mut dw,
                    self.out_features,
                    rows,
                    self.in_per_rank,
                );
                (dx, dw)
            })
            .collect();
        let (d_x_shards, d_w_shards): (Vec<_>, Vec<_>) = per_rank.into_iter().unzip();
        let d_b = self.bias.as_ref().map(|_| {
            let mut acc = vec![0.0f32; self.out_features];
            for row in 0..rows {
                let base = row * self.out_features;
                for j in 0..self.out_features {
                    acc[j] += d_y[base + j];
                }
            }
            acc
        });
        Ok((d_x_shards, d_w_shards, d_b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero2_matches_ddp_and_shards_optimizer_memory() {
        let nranks = 4usize;
        let mut p_ddp_a = vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9];
        let mut p_ddp_b = vec![-0.15f32, 0.25, -0.35, 0.45, -0.55];
        let mut p_z2_a = p_ddp_a.clone();
        let mut p_z2_b = p_ddp_b.clone();

        let mut m_a = vec![0.0f32; p_ddp_a.len()];
        let mut v_a = vec![0.0f32; p_ddp_a.len()];
        let mut m_b = vec![0.0f32; p_ddp_b.len()];
        let mut v_b = vec![0.0f32; p_ddp_b.len()];

        let mut z2 = Zero2OptimizerState::new(
            &[p_z2_a.len(), p_z2_b.len()],
            nranks,
            false,
            false,
            None,
            0.01,
            0.02,
        )
        .unwrap();
        let full_opt_bytes = (p_ddp_a.len() + p_ddp_b.len()) * 2 * std::mem::size_of::<f32>();
        assert!(
            z2.state_bytes_per_rank() <= (full_opt_bytes / nranks) + 16,
            "ZeRO-2 per-rank optimizer bytes {} should be ~1/{nranks} of full {full_opt_bytes}",
            z2.state_bytes_per_rank()
        );

        let mut scaler = DynamicLossScaler::disabled();
        for step in 1..=5 {
            let per_rank_grads: Vec<Vec<Vec<f32>>> = (0..nranks)
                .map(|r| {
                    let ga: Vec<f32> = (0..p_ddp_a.len())
                        .map(|i| ((i + r + step) as f32 * 0.03).sin())
                        .collect();
                    let gb: Vec<f32> = (0..p_ddp_b.len())
                        .map(|i| ((i * 2 + r + step) as f32 * 0.05).cos())
                        .collect();
                    vec![ga, gb]
                })
                .collect();

            // Reference standard DDP average + AdamW.
            let mut avg_a = vec![0.0f32; p_ddp_a.len()];
            let mut avg_b = vec![0.0f32; p_ddp_b.len()];
            for r in 0..nranks {
                for i in 0..avg_a.len() {
                    avg_a[i] += per_rank_grads[r][0][i] / (nranks as f32);
                }
                for i in 0..avg_b.len() {
                    avg_b[i] += per_rank_grads[r][1][i] / (nranks as f32);
                }
            }
            simd_adamw_step_f32(
                &mut p_ddp_a,
                &avg_a,
                &mut m_a,
                &mut v_a,
                0.01,
                0.9,
                0.999,
                1e-8,
                0.02,
                step,
            );
            simd_adamw_step_f32(
                &mut p_ddp_b,
                &avg_b,
                &mut m_b,
                &mut v_b,
                0.01,
                0.9,
                0.999,
                1e-8,
                0.02,
                step,
            );

            let mut z2_slices = [p_z2_a.as_mut_slice(), p_z2_b.as_mut_slice()];
            let applied = z2
                .step(
                    &mut z2_slices,
                    &per_rank_grads,
                    &[],
                    0.01,
                    0.02,
                    None,
                    &mut scaler,
                )
                .unwrap();
            assert!(applied);
        }

        for (&a, &b) in p_ddp_a.iter().zip(p_z2_a.iter()) {
            assert!((a - b).abs() < 1e-5, "ZeRO-2 param A mismatch: {a} vs {b}");
        }
        for (&a, &b) in p_ddp_b.iter().zip(p_z2_b.iter()) {
            assert!((a - b).abs() < 1e-5, "ZeRO-2 param B mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_megatron_tp_column_and_row_parallel_mlp_parity() {
        let rows = 4usize;
        let d_in = 8usize;
        let d_hid = 16usize;
        let d_out = 6usize;
        let nranks = 4usize;

        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let w1: Vec<f32> = (0..d_hid * d_in)
            .map(|i| ((i as f32) * 0.17).cos() * 0.3)
            .collect();
        let b1: Vec<f32> = (0..d_hid).map(|i| (i as f32) * 0.01 - 0.05).collect();
        let w2: Vec<f32> = (0..d_out * d_hid)
            .map(|i| ((i as f32) * 0.23).sin() * 0.3)
            .collect();
        let b2: Vec<f32> = (0..d_out).map(|i| (i as f32) * 0.02 - 0.04).collect();
        let d_out_grad: Vec<f32> = (0..rows * d_out)
            .map(|i| ((i as f32) * 0.19).cos())
            .collect();

        // Unsharded reference: y1 = relu(x @ w1^T + b1), y2 = y1 @ w2^T + b2.
        let mut h_ref = vec![0.0f32; rows * d_hid];
        sgemm_nt(&x, &w1, &mut h_ref, rows, d_in, d_hid);
        for r in 0..rows {
            for j in 0..d_hid {
                let v = h_ref[r * d_hid + j] + b1[j];
                h_ref[r * d_hid + j] = v.max(0.0);
            }
        }
        let mut y_ref = vec![0.0f32; rows * d_out];
        sgemm_nt(&h_ref, &w2, &mut y_ref, rows, d_hid, d_out);
        for r in 0..rows {
            for j in 0..d_out {
                y_ref[r * d_out + j] += b2[j];
            }
        }
        let mut dh_ref = vec![0.0f32; rows * d_hid];
        sgemm_nn(&d_out_grad, &w2, &mut dh_ref, rows, d_out, d_hid);
        for i in 0..dh_ref.len() {
            if h_ref[i] <= 0.0 {
                dh_ref[i] = 0.0;
            }
        }
        let mut dx_ref = vec![0.0f32; rows * d_in];
        sgemm_nn(&dh_ref, &w1, &mut dx_ref, rows, d_hid, d_in);

        // Megatron TP: ColumnParallelLinear -> ReLU -> RowParallelLinear
        let col =
            ColumnParallelLinear::from_full_weights(&w1, Some(&b1), d_hid, d_in, nranks, vec![])
                .unwrap();
        let row =
            RowParallelLinear::from_full_weights(&w2, Some(&b2), d_out, d_hid, nranks, vec![])
                .unwrap();

        let mut h_shards = col.forward(&x, rows).unwrap();
        for shard in &mut h_shards {
            for v in shard.iter_mut() {
                *v = v.max(0.0);
            }
        }
        let y_tp = row.forward(&h_shards, rows).unwrap();
        for (&a, &b) in y_ref.iter().zip(y_tp.iter()) {
            assert!((a - b).abs() < 1e-4, "TP forward mismatch: {a} vs {b}");
        }

        let (mut dh_shards, _dw2, _db2) = row.backward(&h_shards, &d_out_grad, rows).unwrap();
        for (dh, h) in dh_shards.iter_mut().zip(h_shards.iter()) {
            for (g, &a) in dh.iter_mut().zip(h.iter()) {
                if a <= 0.0 {
                    *g = 0.0;
                }
            }
        }
        let (dx_tp, _dw1, _db1) = col.backward(&x, &dh_shards, rows).unwrap();
        for (&a, &b) in dx_ref.iter().zip(dx_tp.iter()) {
            assert!((a - b).abs() < 1e-4, "TP backward dx mismatch: {a} vs {b}");
        }
    }
}
