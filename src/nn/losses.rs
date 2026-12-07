// OchreML Loss Functions Module (*≧ω≦*)
// Provides MSELoss, fused CrossEntropyLoss, and ChunkedLinearCrossEntropy for memory-bounded LM training.

use crate::backend::get_backend;
use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::autograd::{AutogradTape, Op};
use crate::nn::dtype::DType;
use crate::nn::gemm_f32::sgemm;
use crate::nn::quant::QuantizedMatrix;
use crate::nn::simd_math::exp_f32_scalar;
use crate::nn::tensor::Tensor;
use rayon::prelude::*;

/// Loss reduction mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Mean,
    Sum,
    None,
}

/// Mean Squared Error loss with forward/backward raw slices and autograd `Tensor` interface.
#[derive(Clone, Copy, Debug)]
pub struct MSELoss {
    pub reduction: Reduction,
}

impl Default for MSELoss {
    fn default() -> Self {
        Self::new(Reduction::Mean)
    }
}

impl MSELoss {
    /// Creates an `MSELoss` with the requested `reduction`.
    pub fn new(reduction: Reduction) -> Self {
        Self { reduction }
    }

    /// Computes `(loss_value, d_pred)` for flat `pred` and `target` slices.
    pub fn forward(&self, pred: &[f32], target: &[f32]) -> OchreResult<(f32, Vec<f32>)> {
        let mut d_pred = vec![0.0f32; pred.len()];
        let loss = self.forward_into(pred, target, &mut d_pred)?;
        Ok((loss, d_pred))
    }

    /// Zero-allocation MSE forward+backward writing `d_pred` into a pre-allocated slice.
    pub fn forward_into(
        &self,
        pred: &[f32],
        target: &[f32],
        d_pred: &mut [f32],
    ) -> OchreResult<f32> {
        if pred.is_empty() {
            return Err(OchreError::EmptyData);
        }
        if pred.len() != target.len() || pred.len() != d_pred.len() {
            return Err(OchreError::DimensionMismatch {
                expected_rows: 1,
                expected_cols: pred.len(),
                actual_rows: 1,
                actual_cols: target.len(),
            });
        }
        let scale = match self.reduction {
            Reduction::Mean => 2.0f32 / (pred.len() as f32),
            Reduction::Sum | Reduction::None => 2.0f32,
        };
        let mut sum_sq = 0.0f32;
        for ((dst, &p), &t) in d_pred.iter_mut().zip(pred.iter()).zip(target.iter()) {
            let diff = p - t;
            sum_sq += diff * diff;
            *dst = scale * diff;
        }
        let loss = match self.reduction {
            Reduction::Mean => sum_sq / (pred.len() as f32),
            Reduction::Sum | Reduction::None => sum_sq,
        };
        Ok(loss)
    }

    /// Autograd-compatible `MSELoss` returning a scalar `[1]` `Tensor` (or elementwise for `Reduction::None`).
    pub fn forward_tensor(&self, pred: &Tensor, target: &Tensor) -> OchreResult<Tensor> {
        if pred.shape != target.shape {
            return Err(OchreError::InvalidParameter(format!(
                "MSELoss shape mismatch: pred {:?} vs target {:?} ( >_< )",
                pred.shape, target.shape
            )));
        }
        if pred.data.is_empty() {
            return Err(OchreError::EmptyData);
        }

        if self.reduction == Reduction::None {
            let diff = pred.sub(target)?;
            return diff.mul(&diff);
        }

        let n = pred.data.len() as f32;
        let scale = match self.reduction {
            Reduction::Mean => 2.0 / n,
            Reduction::Sum | Reduction::None => 2.0,
        };
        let mut diff = Vec::with_capacity(pred.data.len());
        let mut sum_sq = 0.0f32;
        for (&p, &t) in pred.data.iter().zip(target.data.iter()) {
            let d = p - t;
            sum_sq += d * d;
            diff.push(d);
        }
        let loss = match self.reduction {
            Reduction::Mean => sum_sq / n,
            Reduction::Sum | Reduction::None => sum_sq,
        };

        let grad_active = AutogradTape::is_grad_enabled() && pred.requires_grad;
        let node_id = if grad_active {
            Some(AutogradTape::record(Op::MSE {
                pred_id: pred.node_id,
                diff,
                scale,
            }))
        } else {
            None
        };

        Ok(Tensor {
            shape: vec![1],
            strides: vec![1],
            data: vec![loss],
            dtype: DType::F32,
            device: pred.device.clone(),
            requires_grad: grad_active,
            node_id,
        })
    }
}

/// Fused Cross-Entropy Loss backed by `Backend::cross_entropy_grad_f32` (N9 kernel).
#[derive(Clone, Copy, Debug)]
pub struct CrossEntropyLoss {
    pub label_smoothing: f32,
    pub ignore_index: Option<usize>,
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self {
            label_smoothing: 0.0,
            ignore_index: None,
        }
    }
}

impl CrossEntropyLoss {
    /// Creates a `CrossEntropyLoss` validating `0.0 <= label_smoothing < 1.0`.
    pub fn new(label_smoothing: f32, ignore_index: Option<usize>) -> OchreResult<Self> {
        if !label_smoothing.is_finite() || !(0.0..1.0).contains(&label_smoothing) {
            return Err(OchreError::InvalidParameter(format!(
                "label_smoothing={label_smoothing} must be in [0.0, 1.0) ( >_< )"
            )));
        }
        Ok(Self {
            label_smoothing,
            ignore_index,
        })
    }

    /// Computes `(mean_loss, d_logits)` via `Backend::cross_entropy_grad_f32`.
    pub fn forward(
        &self,
        logits: &[f32],
        targets: &[usize],
        rows: usize,
        cols: usize,
        device: &DeviceType,
    ) -> OchreResult<(f32, Vec<f32>)> {
        get_backend(device).cross_entropy_grad_f32(
            logits,
            targets,
            rows,
            cols,
            self.label_smoothing,
            self.ignore_index,
        )
    }

    /// Autograd-compatible `CrossEntropyLoss` returning a scalar `[1]` `Tensor`.
    pub fn forward_tensor(&self, logits: &Tensor, targets: &[usize]) -> OchreResult<Tensor> {
        if logits.shape.len() < 2 {
            return Err(OchreError::InvalidParameter(format!(
                "CrossEntropyLoss expects logits rank >= 2, got {:?} ( >_< )",
                logits.shape
            )));
        }
        let cols = logits.shape[logits.shape.len() - 1];
        let rows: usize = logits.shape[..logits.shape.len() - 1]
            .iter()
            .copied()
            .product();
        if targets.len() != rows {
            return Err(OchreError::LengthMismatch {
                features: rows,
                targets: targets.len(),
            });
        }

        let (loss, d_logits) = get_backend(&logits.device).cross_entropy_grad_f32(
            &logits.data,
            targets,
            rows,
            cols,
            self.label_smoothing,
            self.ignore_index,
        )?;

        let grad_active = AutogradTape::is_grad_enabled() && logits.requires_grad;
        let node_id = if grad_active {
            Some(AutogradTape::record(Op::CrossEntropy {
                logits_id: logits.node_id,
                d_logits,
            }))
        } else {
            None
        };

        Ok(Tensor {
            shape: vec![1],
            strides: vec![1],
            data: vec![loss],
            dtype: DType::F32,
            device: logits.device.clone(),
            requires_grad: grad_active,
            node_id,
        })
    }
}

/// Memory-bounded Chunked Linear + Cross-Entropy Loss (`hidden @ weight^T -> CE`) (＾ω＾).
///
/// Processes `chunk_tokens` tokens at a time using a single reusable `[chunk_tokens, vocab_size]`
/// logits buffer and in-place softmax gradient, keeping peak activation memory tiny even for
/// large vocabularies (e.g. `49152` or `151936`).
#[derive(Clone, Copy, Debug)]
pub struct ChunkedLinearCrossEntropy {
    pub chunk_tokens: usize,
    pub label_smoothing: f32,
    pub ignore_index: Option<usize>,
}

impl Default for ChunkedLinearCrossEntropy {
    fn default() -> Self {
        Self {
            chunk_tokens: 64,
            label_smoothing: 0.0,
            ignore_index: None,
        }
    }
}

impl ChunkedLinearCrossEntropy {
    /// Creates a `ChunkedLinearCrossEntropy` validating `chunk_tokens > 0` and `0.0 <= label_smoothing < 1.0`.
    pub fn new(
        chunk_tokens: usize,
        label_smoothing: f32,
        ignore_index: Option<usize>,
    ) -> OchreResult<Self> {
        if chunk_tokens == 0 {
            return Err(OchreError::InvalidParameter(
                "chunk_tokens must be > 0 ( >_< )".to_string(),
            ));
        }
        if !label_smoothing.is_finite() || !(0.0..1.0).contains(&label_smoothing) {
            return Err(OchreError::InvalidParameter(format!(
                "label_smoothing={label_smoothing} must be in [0.0, 1.0) ( >_< )"
            )));
        }
        Ok(Self {
            chunk_tokens,
            label_smoothing,
            ignore_index,
        })
    }

    fn validate_common(
        &self,
        hidden: &[f32],
        targets: &[usize],
        dims: (usize, usize, usize),
        d_hidden_out: &[f32],
        loss_scale: f32,
    ) -> OchreResult<usize> {
        let (rows, d_model, vocab_size) = dims;
        if self.chunk_tokens == 0 {
            return Err(OchreError::InvalidParameter(
                "ChunkedLinearCrossEntropy chunk_tokens must be > 0 ( >_< )".to_string(),
            ));
        }
        if !self.label_smoothing.is_finite() || !(0.0..1.0).contains(&self.label_smoothing) {
            return Err(OchreError::InvalidParameter(format!(
                "label_smoothing={} must be in [0.0, 1.0) ( >_< )",
                self.label_smoothing
            )));
        }
        if !loss_scale.is_finite() {
            return Err(OchreError::InvalidParameter(format!(
                "loss_scale={loss_scale} must be finite ( >_< )"
            )));
        }
        if rows == 0 || d_model == 0 || vocab_size == 0 {
            return Err(OchreError::EmptyData);
        }
        let hidden_elems = rows.checked_mul(d_model).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ChunkedLinearCrossEntropy hidden size overflow ( >_< )".to_string(),
            )
        })?;
        if hidden.len() != hidden_elems || d_hidden_out.len() != hidden_elems {
            return Err(OchreError::InvalidParameter(format!(
                "hidden ({}) and d_hidden_out ({}) must have length rows*d_model ({hidden_elems}) ( >_< )",
                hidden.len(),
                d_hidden_out.len()
            )));
        }
        if targets.len() != rows {
            return Err(OchreError::LengthMismatch {
                features: rows,
                targets: targets.len(),
            });
        }
        let mut valid_tokens = 0usize;
        for &t in targets {
            if Some(t) == self.ignore_index {
                continue;
            }
            if t >= vocab_size {
                return Err(OchreError::InvalidParameter(format!(
                    "Target class index {t} out of range for {vocab_size} classes ( >_< )"
                )));
            }
            valid_tokens += 1;
        }
        Ok(valid_tokens)
    }

    /// Computes exact chunked linear cross-entropy forward loss and backward gradients for an `f32`
    /// LM head `weight` (`[vocab_size, d_model]`), writing `d_hidden_out` (`[rows, d_model]`) and
    /// optionally accumulating into `d_weight_accum` (`[vocab_size, d_model]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_f32(
        &self,
        hidden: &[f32],
        weight: &[f32],
        targets: &[usize],
        rows: usize,
        d_model: usize,
        vocab_size: usize,
        d_hidden_out: &mut [f32],
        mut d_weight_accum: Option<&mut [f32]>,
        loss_scale: f32,
    ) -> OchreResult<f32> {
        let valid_tokens = self.validate_common(
            hidden,
            targets,
            (rows, d_model, vocab_size),
            d_hidden_out,
            loss_scale,
        )?;
        let weight_elems = vocab_size.checked_mul(d_model).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ChunkedLinearCrossEntropy weight size overflow ( >_< )".to_string(),
            )
        })?;
        if weight.len() != weight_elems {
            return Err(OchreError::InvalidParameter(format!(
                "weight length {} must equal vocab_size*d_model ({weight_elems}) ( >_< )",
                weight.len()
            )));
        }
        if let Some(ref dw) = d_weight_accum
            && dw.len() != weight_elems
        {
            return Err(OchreError::InvalidParameter(format!(
                "d_weight_accum length {} must equal vocab_size*d_model ({weight_elems}) ( >_< )",
                dw.len()
            )));
        }
        if valid_tokens == 0 {
            d_hidden_out.fill(0.0);
            return Ok(0.0);
        }

        let c_max = self.chunk_tokens.min(rows);
        let buf_elems = c_max.checked_mul(vocab_size).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ChunkedLinearCrossEntropy logits buffer overflow ( >_< )".to_string(),
            )
        })?;
        let mut logits_chunk = vec![0.0f32; buf_elems];

        let inv_valid = (loss_scale as f64) / (valid_tokens as f64);
        let inv_loss_count = 1.0f64 / (valid_tokens as f64);
        let mut total_loss = 0.0f64;

        let mut start = 0usize;
        while start < rows {
            let c = (rows - start).min(c_max);
            let hidden_c = &hidden[start * d_model..(start + c) * d_model];
            let d_hidden_c = &mut d_hidden_out[start * d_model..(start + c) * d_model];
            let targets_c = &targets[start..start + c];
            let logits_c = &mut logits_chunk[..c * vocab_size];

            sgemm(
                c, vocab_size, d_model, hidden_c, weight, logits_c, false, true, 1.0, 0.0,
            )?;
            total_loss += inplace_ce_grad_chunk(
                logits_c,
                targets_c,
                vocab_size,
                self.label_smoothing,
                self.ignore_index,
                inv_valid,
            );
            sgemm(
                c, d_model, vocab_size, logits_c, weight, d_hidden_c, false, false, 1.0, 0.0,
            )?;
            if let Some(dw) = d_weight_accum.as_deref_mut() {
                sgemm(
                    vocab_size, d_model, c, logits_c, hidden_c, dw, true, false, 1.0, 1.0,
                )?;
            }
            start += c;
        }

        Ok((total_loss * inv_loss_count) as f32)
    }

    /// Computes exact chunked linear cross-entropy forward loss and `d_hidden_out` for a frozen
    /// quantized LM head `weight` (`QuantizedMatrix`, `[vocab_size, d_model]`) (＾▽＾).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_quant(
        &self,
        hidden: &[f32],
        weight: &QuantizedMatrix,
        targets: &[usize],
        rows: usize,
        d_hidden_out: &mut [f32],
        device: &DeviceType,
        loss_scale: f32,
    ) -> OchreResult<f32> {
        let vocab_size = weight.rows;
        let d_model = weight.cols;
        let valid_tokens = self.validate_common(
            hidden,
            targets,
            (rows, d_model, vocab_size),
            d_hidden_out,
            loss_scale,
        )?;
        if valid_tokens == 0 {
            d_hidden_out.fill(0.0);
            return Ok(0.0);
        }

        let c_max = self.chunk_tokens.min(rows);
        let buf_elems = c_max.checked_mul(vocab_size).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ChunkedLinearCrossEntropy logits buffer overflow ( >_< )".to_string(),
            )
        })?;
        let mut logits_chunk = vec![0.0f32; buf_elems];

        let inv_valid = (loss_scale as f64) / (valid_tokens as f64);
        let inv_loss_count = 1.0f64 / (valid_tokens as f64);
        let mut total_loss = 0.0f64;

        let mut start = 0usize;
        while start < rows {
            let c = (rows - start).min(c_max);
            let hidden_c = &hidden[start * d_model..(start + c) * d_model];
            let d_hidden_c = &mut d_hidden_out[start * d_model..(start + c) * d_model];
            let targets_c = &targets[start..start + c];
            let logits_c = &mut logits_chunk[..c * vocab_size];

            weight.matmul_nt_f32(hidden_c, c, logits_c, device)?;
            total_loss += inplace_ce_grad_chunk(
                logits_c,
                targets_c,
                vocab_size,
                self.label_smoothing,
                self.ignore_index,
                inv_valid,
            );
            weight.matmul_nn_f32(logits_c, c, d_hidden_c, 0.0, device)?;
            start += c;
        }

        Ok((total_loss * inv_loss_count) as f32)
    }
}

fn inplace_ce_grad_row(
    row: &mut [f32],
    tgt: usize,
    vocab_size: usize,
    label_smoothing: f32,
    ignore_index: Option<usize>,
    inv_grad_scale: f64,
) -> f64 {
    if Some(tgt) == ignore_index {
        row.fill(0.0);
        return 0.0;
    }
    let target_logit = row[tgt];
    let mut max_v = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max_v {
            max_v = v;
        }
    }

    let mut sum_exp = 0.0f64;
    if label_smoothing == 0.0 {
        for v in row.iter_mut() {
            let e = exp_f32_scalar(*v - max_v);
            *v = e;
            sum_exp += e as f64;
        }
        let log_z_sub_max = sum_exp.ln();
        let inv_sum_exp = 1.0 / sum_exp;
        let scale = (inv_sum_exp * inv_grad_scale) as f32;
        for g in row.iter_mut() {
            *g *= scale;
        }
        row[tgt] -= inv_grad_scale as f32;
        log_z_sub_max - ((target_logit as f64) - (max_v as f64))
    } else {
        let mut sum_shifted = 0.0f64;
        for v in row.iter_mut() {
            let shifted = *v - max_v;
            sum_shifted += shifted as f64;
            let e = exp_f32_scalar(shifted);
            *v = e;
            sum_exp += e as f64;
        }
        let log_z_sub_max = sum_exp.ln();
        let inv_sum_exp = 1.0 / sum_exp;
        let ls = label_smoothing as f64;
        let smooth_base = ls / (vocab_size as f64);
        let one_minus_ls = 1.0 - ls;

        let scale = (inv_sum_exp * inv_grad_scale) as f32;
        let smooth_shift = (smooth_base * inv_grad_scale) as f32;
        let tgt_shift = (one_minus_ls * inv_grad_scale) as f32;
        for g in row.iter_mut() {
            *g = (*g) * scale - smooth_shift;
        }
        row[tgt] -= tgt_shift;

        log_z_sub_max
            - one_minus_ls * ((target_logit as f64) - (max_v as f64))
            - ls * (sum_shifted / (vocab_size as f64))
    }
}

fn inplace_ce_grad_chunk(
    logits_c: &mut [f32],
    targets_c: &[usize],
    vocab_size: usize,
    label_smoothing: f32,
    ignore_index: Option<usize>,
    inv_grad_scale: f64,
) -> f64 {
    const PAR_ELEMS_THRESHOLD: usize = 16_384;
    if targets_c.len() > 1 && logits_c.len() >= PAR_ELEMS_THRESHOLD {
        logits_c
            .par_chunks_mut(vocab_size)
            .zip(targets_c.par_iter())
            .map(|(row, &tgt)| {
                inplace_ce_grad_row(
                    row,
                    tgt,
                    vocab_size,
                    label_smoothing,
                    ignore_index,
                    inv_grad_scale,
                )
            })
            .sum()
    } else {
        let mut loss_acc = 0.0f64;
        for (row, &tgt) in logits_c.chunks_exact_mut(vocab_size).zip(targets_c.iter()) {
            loss_acc += inplace_ce_grad_row(
                row,
                tgt,
                vocab_size,
                label_smoothing,
                ignore_index,
                inv_grad_scale,
            );
        }
        loss_acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::quant::QuantType;

    #[test]
    fn test_mse_loss_forward_and_backward() {
        AutogradTape::clear();
        let mse = MSELoss::new(Reduction::Mean);
        let pred =
            Tensor::parameter(vec![2.0, 0.0, -1.0], vec![3], DType::F32, DeviceType::Cpu).unwrap();
        let target = Tensor::new(
            vec![1.0, 1.0, 1.0],
            vec![3],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();
        let loss = mse.forward_tensor(&pred, &target).unwrap();
        // ((1)^2 + (-1)^2 + (-2)^2) / 3 = 6/3 = 2.0
        assert!((loss.data[0] - 2.0).abs() < 1e-6);

        let grads = loss.backward().unwrap();
        let dp = grads.get(pred.node_id.unwrap()).unwrap();
        // d/dp = 2/3 * (p - t) = [2/3, -2/3, -4/3]
        assert!((dp[0] - 2.0 / 3.0).abs() < 1e-5);
        assert!((dp[1] + 2.0 / 3.0).abs() < 1e-5);
        assert!((dp[2] + 4.0 / 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_cross_entropy_loss_tensor_backward() {
        AutogradTape::clear();
        let ce = CrossEntropyLoss::new(0.0, None).unwrap();
        let logits = Tensor::parameter(
            vec![2.0, 0.0, -1.0, 0.1, 1.5, -0.5],
            vec![2, 3],
            DType::F32,
            DeviceType::Cpu,
        )
        .unwrap();
        let targets = [0usize, 1usize];
        let loss = ce.forward_tensor(&logits, &targets).unwrap();
        assert!(loss.data[0] > 0.0);

        let grads = loss.backward().unwrap();
        let dl = grads.get(logits.node_id.unwrap()).unwrap();
        assert_eq!(dl.len(), 6);
        // Sum of gradients across each row should be ~0 for standard cross-entropy
        assert!((dl[0] + dl[1] + dl[2]).abs() < 1e-5);
        assert!((dl[3] + dl[4] + dl[5]).abs() < 1e-5);
    }

    #[test]
    fn test_chunked_linear_cross_entropy_f32_parity() {
        let rows = 10;
        let d_model = 16;
        let vocab_size = 24;
        let hidden: Vec<f32> = (0..rows * d_model)
            .map(|i| ((i as f32) * 0.21).sin() * 0.8)
            .collect();
        let weight: Vec<f32> = (0..vocab_size * d_model)
            .map(|i| ((i as f32) * 0.37).cos() * 0.5)
            .collect();
        let targets = vec![0, 5, 999, 12, 23, 999, 7, 1, 18, 4];

        for &(label_smoothing, loss_scale) in &[(0.0f32, 1.0f32), (0.1f32, 4.0f32)] {
            // Full reference path: logits = hidden @ weight^T, CrossEntropyLoss, d_hidden, d_weight
            let mut full_logits = vec![0.0f32; rows * vocab_size];
            sgemm(
                rows,
                vocab_size,
                d_model,
                &hidden,
                &weight,
                &mut full_logits,
                false,
                true,
                1.0,
                0.0,
            )
            .unwrap();
            let ce = CrossEntropyLoss::new(label_smoothing, Some(999)).unwrap();
            let (ref_loss, mut ref_d_logits) = ce
                .forward(&full_logits, &targets, rows, vocab_size, &DeviceType::Cpu)
                .unwrap();
            for g in &mut ref_d_logits {
                *g *= loss_scale;
            }
            let mut ref_d_hidden = vec![0.0f32; rows * d_model];
            sgemm(
                rows,
                d_model,
                vocab_size,
                &ref_d_logits,
                &weight,
                &mut ref_d_hidden,
                false,
                false,
                1.0,
                0.0,
            )
            .unwrap();
            let mut ref_d_weight = vec![0.25f32; vocab_size * d_model];
            sgemm(
                vocab_size,
                d_model,
                rows,
                &ref_d_logits,
                &hidden,
                &mut ref_d_weight,
                true,
                false,
                1.0,
                1.0,
            )
            .unwrap();

            // Chunked path with chunk_tokens = 3 (tests multiple chunks + remainder row)
            let chunked = ChunkedLinearCrossEntropy::new(3, label_smoothing, Some(999)).unwrap();
            let mut got_d_hidden = vec![0.0f32; rows * d_model];
            let mut got_d_weight = vec![0.25f32; vocab_size * d_model];
            let got_loss = chunked
                .forward_backward_f32(
                    &hidden,
                    &weight,
                    &targets,
                    rows,
                    d_model,
                    vocab_size,
                    &mut got_d_hidden,
                    Some(&mut got_d_weight),
                    loss_scale,
                )
                .unwrap();

            assert!(
                (got_loss - ref_loss).abs() < 1e-4,
                "loss mismatch (ls={label_smoothing}, scale={loss_scale}): got={got_loss}, ref={ref_loss}"
            );
            for (i, (&g, &r)) in got_d_hidden.iter().zip(ref_d_hidden.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "d_hidden mismatch at {i}: got={g}, ref={r}"
                );
            }
            for (i, (&g, &r)) in got_d_weight.iter().zip(ref_d_weight.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "d_weight mismatch at {i}: got={g}, ref={r}"
                );
            }
        }
    }

    #[test]
    fn test_chunked_linear_cross_entropy_quant_parity() {
        let rows = 9;
        let d_model = 64;
        let vocab_size = 40;
        let hidden: Vec<f32> = (0..rows * d_model)
            .map(|i| ((i as f32) * 0.19).sin() * 0.6)
            .collect();
        let weight_f32: Vec<f32> = (0..vocab_size * d_model)
            .map(|i| ((i as f32) * 0.43).cos() * 0.4)
            .collect();
        let targets = vec![3, 15, 999, 27, 0, 39, 11, 22, 5];

        for qtype in [QuantType::NF4, QuantType::Q8_0] {
            let qweight =
                QuantizedMatrix::quantize_from_f32(&weight_f32, vocab_size, d_model, qtype)
                    .unwrap();
            let mut w_deq = vec![0.0f32; vocab_size * d_model];
            qweight
                .dequantize_row_slice(0, vocab_size, &mut w_deq)
                .unwrap();

            let chunked = ChunkedLinearCrossEntropy::new(4, 0.05, Some(999)).unwrap();
            let mut ref_d_hidden = vec![0.0f32; rows * d_model];
            let ref_loss = chunked
                .forward_backward_f32(
                    &hidden,
                    &w_deq,
                    &targets,
                    rows,
                    d_model,
                    vocab_size,
                    &mut ref_d_hidden,
                    None,
                    2.0,
                )
                .unwrap();

            let mut got_d_hidden = vec![0.0f32; rows * d_model];
            let got_loss = chunked
                .forward_backward_quant(
                    &hidden,
                    &qweight,
                    &targets,
                    rows,
                    &mut got_d_hidden,
                    &DeviceType::Cpu,
                    2.0,
                )
                .unwrap();

            assert!(
                (got_loss - ref_loss).abs() < 1e-4,
                "quant loss mismatch for {qtype}: got={got_loss}, ref={ref_loss}"
            );
            for (i, (&g, &r)) in got_d_hidden.iter().zip(ref_d_hidden.iter()).enumerate() {
                assert!(
                    (g - r).abs() < 1e-4,
                    "quant d_hidden mismatch for {qtype} at {i}: got={g}, ref={r}"
                );
            }
        }
    }
}
