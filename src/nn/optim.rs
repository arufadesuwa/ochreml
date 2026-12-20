// OchreML Optimizers & LR Schedulers Module (＾▽＾)
// Implements SGD, Adam, fused AdamW (with f32 master weights for BF16/F16), grad clipping, and schedulers.

use crate::backend::get_backend;
use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::autograd::GradStore;
use crate::nn::dtype::{DType, TensorStorage};
use crate::nn::tensor::Tensor;

fn quantize_inplace(data: &mut [f32], dtype: DType) {
    if dtype != DType::F32 {
        let q = TensorStorage::from_f32_slice(data, dtype).to_f32_vec();
        data.copy_from_slice(&q);
    }
}

/// Stochastic Gradient Descent optimizer with momentum, Nesterov, and weight decay.
#[derive(Clone, Debug)]
pub struct SGD {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub weight_decay: f32,
    pub dampening: f32,
    velocities: Vec<Vec<f32>>,
    master_weights: Vec<Option<Vec<f32>>>,
}

impl SGD {
    /// Creates an `SGD` optimizer.
    pub fn new(lr: f32, momentum: f32, nesterov: bool, weight_decay: f32) -> OchreResult<Self> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "SGD lr={lr} must be non-negative and finite ( >_< )"
            )));
        }
        if !momentum.is_finite() || momentum < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "SGD momentum={momentum} must be non-negative and finite ( >_< )"
            )));
        }
        if nesterov && momentum <= 0.0 {
            return Err(OchreError::InvalidParameter(
                "SGD Nesterov momentum requires momentum > 0 ( >_< )".to_string(),
            ));
        }
        Ok(Self {
            lr,
            momentum,
            nesterov,
            weight_decay,
            dampening: 0.0,
            velocities: Vec::new(),
            master_weights: Vec::new(),
        })
    }

    fn ensure_state(&mut self, n_params: usize, lengths: &[usize], params: &[&Tensor]) {
        if self.velocities.len() < n_params {
            self.velocities.resize_with(n_params, Vec::new);
            self.master_weights.resize_with(n_params, || None);
        }
        for i in 0..n_params {
            if self.momentum > 0.0 && self.velocities[i].len() != lengths[i] {
                self.velocities[i] = vec![0.0f32; lengths[i]];
            }
            if params[i].dtype != DType::F32 && self.master_weights[i].is_none() {
                self.master_weights[i] = Some(params[i].data.clone());
            }
        }
    }

    /// Updates `params` in-place using gradients stored in `grads`.
    pub fn step(&mut self, params: &mut [&mut Tensor], grads: &GradStore) -> OchreResult<()> {
        let lengths: Vec<usize> = params.iter().map(|p| p.data.len()).collect();
        let immut: Vec<&Tensor> = params.iter().map(|p| &**p).collect();
        self.ensure_state(params.len(), &lengths, &immut);

        for (i, param) in params.iter_mut().enumerate() {
            let Some(node_id) = param.node_id else {
                continue;
            };
            let Some(grad) = grads.get(node_id) else {
                continue;
            };
            if grad.len() != param.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: param.data.len(),
                    actual_rows: 1,
                    actual_cols: grad.len(),
                });
            }

            let target_slice: &mut [f32] = if let Some(ref mut master) = self.master_weights[i] {
                master.as_mut_slice()
            } else {
                param.data.as_mut_slice()
            };

            sgd_update_slice(
                target_slice,
                grad,
                if self.momentum > 0.0 {
                    Some(self.velocities[i].as_mut_slice())
                } else {
                    None
                },
                self.lr,
                self.momentum,
                self.dampening,
                self.nesterov,
                self.weight_decay,
            );

            if let Some(ref master) = self.master_weights[i] {
                param.data.copy_from_slice(master);
                quantize_inplace(&mut param.data, param.dtype);
            }
        }
        Ok(())
    }

    /// Zero-allocation slice update for `Sequential::fit`.
    pub fn step_slices(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]]) -> OchreResult<()> {
        if params.len() != grads.len() {
            return Err(OchreError::LengthMismatch {
                features: params.len(),
                targets: grads.len(),
            });
        }
        if self.velocities.len() < params.len() {
            self.velocities.resize_with(params.len(), Vec::new);
        }
        for (i, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            if p.len() != g.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: p.len(),
                    actual_rows: 1,
                    actual_cols: g.len(),
                });
            }
            if self.momentum > 0.0 && self.velocities[i].len() != p.len() {
                self.velocities[i] = vec![0.0f32; p.len()];
            }
            sgd_update_slice(
                p,
                g,
                if self.momentum > 0.0 {
                    Some(self.velocities[i].as_mut_slice())
                } else {
                    None
                },
                self.lr,
                self.momentum,
                self.dampening,
                self.nesterov,
                self.weight_decay,
            );
        }
        Ok(())
    }

    /// Exports internal velocity buffers for persistent optimizer state.
    pub(crate) fn export_state(&self) -> Vec<Vec<f32>> {
        self.velocities.clone()
    }

    /// Restores velocity buffers when lengths match.
    pub(crate) fn restore_state(&mut self, velocities: &[Vec<f32>]) {
        self.velocities = velocities.to_vec();
    }
}

#[allow(clippy::too_many_arguments)]
fn sgd_update_slice(
    param: &mut [f32],
    grad: &[f32],
    mut velocity: Option<&mut [f32]>,
    lr: f32,
    momentum: f32,
    dampening: f32,
    nesterov: bool,
    weight_decay: f32,
) {
    for j in 0..param.len() {
        let mut g = grad[j];
        if weight_decay != 0.0 {
            g += weight_decay * param[j];
        }
        let step_dir = if let Some(ref mut buf) = velocity {
            let v = buf[j] * momentum + (1.0 - dampening) * g;
            buf[j] = v;
            if nesterov { g + momentum * v } else { v }
        } else {
            g
        };
        param[j] -= lr * step_dir;
    }
}

/// Adam optimizer (coupled L2 weight decay) with master `f32` weights for `BF16`/`F16`.
#[derive(Clone, Debug)]
pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    master_weights: Vec<Option<Vec<f32>>>,
}

impl Adam {
    /// Creates an `Adam` optimizer.
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> OchreResult<Self> {
        validate_adam_params(lr, beta1, beta2, eps, weight_decay)?;
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            m: Vec::new(),
            v: Vec::new(),
            master_weights: Vec::new(),
        })
    }

    /// Creates an `Adam` optimizer with standard PyTorch defaults (`beta1=0.9, beta2=0.999, eps=1e-8`).
    pub fn with_lr(lr: f32, weight_decay: f32) -> OchreResult<Self> {
        Self::new(lr, 0.9, 0.999, 1e-8, weight_decay)
    }

    /// Updates `params` in-place using gradients stored in `grads`.
    pub fn step(&mut self, params: &mut [&mut Tensor], grads: &GradStore) -> OchreResult<()> {
        self.step_count = self.step_count.saturating_add(1);
        if self.m.len() < params.len() {
            self.m.resize_with(params.len(), Vec::new);
            self.v.resize_with(params.len(), Vec::new);
            self.master_weights.resize_with(params.len(), || None);
        }
        let bc1 = 1.0f32 - self.beta1.powi(self.step_count as i32);
        let bc2 = 1.0f32 - self.beta2.powi(self.step_count as i32);

        for (i, param) in params.iter_mut().enumerate() {
            let Some(node_id) = param.node_id else {
                continue;
            };
            let Some(grad) = grads.get(node_id) else {
                continue;
            };
            if grad.len() != param.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: param.data.len(),
                    actual_rows: 1,
                    actual_cols: grad.len(),
                });
            }
            if self.m[i].len() != param.data.len() {
                self.m[i] = vec![0.0f32; param.data.len()];
                self.v[i] = vec![0.0f32; param.data.len()];
            }
            if param.dtype != DType::F32 && self.master_weights[i].is_none() {
                self.master_weights[i] = Some(param.data.clone());
            }

            let target: &mut [f32] = if let Some(ref mut master) = self.master_weights[i] {
                master.as_mut_slice()
            } else {
                param.data.as_mut_slice()
            };
            adam_update_slice(
                target,
                grad,
                &mut self.m[i],
                &mut self.v[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                bc1,
                bc2,
            );
            if let Some(ref master) = self.master_weights[i] {
                param.data.copy_from_slice(master);
                quantize_inplace(&mut param.data, param.dtype);
            }
        }
        Ok(())
    }

    /// Zero-allocation slice update for `Sequential::fit`.
    pub fn step_slices(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]]) -> OchreResult<()> {
        if params.len() != grads.len() {
            return Err(OchreError::LengthMismatch {
                features: params.len(),
                targets: grads.len(),
            });
        }
        self.step_count = self.step_count.saturating_add(1);
        if self.m.len() < params.len() {
            self.m.resize_with(params.len(), Vec::new);
            self.v.resize_with(params.len(), Vec::new);
        }
        let bc1 = 1.0f32 - self.beta1.powi(self.step_count as i32);
        let bc2 = 1.0f32 - self.beta2.powi(self.step_count as i32);

        for (i, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            if p.len() != g.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: p.len(),
                    actual_rows: 1,
                    actual_cols: g.len(),
                });
            }
            if self.m[i].len() != p.len() {
                self.m[i] = vec![0.0f32; p.len()];
                self.v[i] = vec![0.0f32; p.len()];
            }
            adam_update_slice(
                p,
                g,
                &mut self.m[i],
                &mut self.v[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                bc1,
                bc2,
            );
        }
        Ok(())
    }

    /// Exports internal `(step_count, m, v)` state for persistent optimizer sessions.
    pub(crate) fn export_state(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        (self.step_count, self.m.clone(), self.v.clone())
    }

    /// Restores internal `(step_count, m, v)` state.
    pub(crate) fn restore_state(&mut self, step_count: usize, m: &[Vec<f32>], v: &[Vec<f32>]) {
        self.step_count = step_count;
        self.m = m.to_vec();
        self.v = v.to_vec();
    }
}

#[allow(clippy::too_many_arguments)]
fn adam_update_slice(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32,
    bc2: f32,
) {
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    for j in 0..param.len() {
        let mut g = grad[j];
        if weight_decay != 0.0 {
            g += weight_decay * param[j];
        }
        m[j] = beta1 * m[j] + one_m_b1 * g;
        v[j] = beta2 * v[j] + one_m_b2 * g * g;
        let m_hat = m[j] / bc1;
        let v_hat = v[j] / bc2;
        param[j] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Fused AdamW optimizer calling `Backend::adamw_step_f32` (N9) with `f32` master weights for `BF16`/`F16`.
#[derive(Clone, Debug)]
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: usize,
    pub device: DeviceType,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    master_weights: Vec<Option<Vec<f32>>>,
}

impl AdamW {
    /// Creates an `AdamW` optimizer targeting `device`.
    pub fn new(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        device: DeviceType,
    ) -> OchreResult<Self> {
        validate_adam_params(lr, beta1, beta2, eps, weight_decay)?;
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            device,
            m: Vec::new(),
            v: Vec::new(),
            master_weights: Vec::new(),
        })
    }

    /// Creates an `AdamW` optimizer with standard defaults (`beta1=0.9, beta2=0.999, eps=1e-8`).
    pub fn with_lr(lr: f32, weight_decay: f32, device: DeviceType) -> OchreResult<Self> {
        Self::new(lr, 0.9, 0.999, 1e-8, weight_decay, device)
    }

    /// Returns the stored `f32` master weight slice for parameter index `idx`, if mixed-precision is active.
    pub fn master_weight(&self, idx: usize) -> Option<&[f32]> {
        self.master_weights.get(idx).and_then(|o| o.as_deref())
    }

    /// Updates `params` using `Backend::adamw_step_f32` and master `f32` weights for `BF16`/`F16`.
    pub fn step(&mut self, params: &mut [&mut Tensor], grads: &GradStore) -> OchreResult<()> {
        self.step_count = self.step_count.saturating_add(1);
        if self.m.len() < params.len() {
            self.m.resize_with(params.len(), Vec::new);
            self.v.resize_with(params.len(), Vec::new);
            self.master_weights.resize_with(params.len(), || None);
        }
        let backend = get_backend(&self.device);

        for (i, param) in params.iter_mut().enumerate() {
            let Some(node_id) = param.node_id else {
                continue;
            };
            let Some(grad) = grads.get(node_id) else {
                continue;
            };
            if grad.len() != param.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: param.data.len(),
                    actual_rows: 1,
                    actual_cols: grad.len(),
                });
            }
            if self.m[i].len() != param.data.len() {
                self.m[i] = vec![0.0f32; param.data.len()];
                self.v[i] = vec![0.0f32; param.data.len()];
            }
            if param.dtype != DType::F32 && self.master_weights[i].is_none() {
                self.master_weights[i] = Some(param.data.clone());
            }

            let target: &mut [f32] = if let Some(ref mut master) = self.master_weights[i] {
                master.as_mut_slice()
            } else {
                param.data.as_mut_slice()
            };

            backend.adamw_step_f32(
                target,
                grad,
                &mut self.m[i],
                &mut self.v[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                self.step_count,
            )?;

            if let Some(ref master) = self.master_weights[i] {
                param.data.copy_from_slice(master);
                quantize_inplace(&mut param.data, param.dtype);
            }
        }
        Ok(())
    }

    /// Zero-allocation slice update using `Backend::adamw_step_f32` for `Sequential::fit`.
    pub fn step_slices(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]]) -> OchreResult<()> {
        if params.len() != grads.len() {
            return Err(OchreError::LengthMismatch {
                features: params.len(),
                targets: grads.len(),
            });
        }
        self.step_count = self.step_count.saturating_add(1);
        if self.m.len() < params.len() {
            self.m.resize_with(params.len(), Vec::new);
            self.v.resize_with(params.len(), Vec::new);
        }
        let backend = get_backend(&self.device);

        for (i, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            if self.m[i].len() != p.len() {
                self.m[i] = vec![0.0f32; p.len()];
                self.v[i] = vec![0.0f32; p.len()];
            }
            backend.adamw_step_f32(
                p,
                g,
                &mut self.m[i],
                &mut self.v[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                self.step_count,
            )?;
        }
        Ok(())
    }

    /// Exports internal `(step_count, m, v)` state for persistent optimizer sessions.
    pub(crate) fn export_state(&self) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        (self.step_count, self.m.clone(), self.v.clone())
    }

    /// Restores internal `(step_count, m, v)` state.
    pub(crate) fn restore_state(&mut self, step_count: usize, m: &[Vec<f32>], v: &[Vec<f32>]) {
        self.step_count = step_count;
        self.m = m.to_vec();
        self.v = v.to_vec();
    }
}

fn validate_adam_params(
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> OchreResult<()> {
    if !lr.is_finite() || lr < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "Adam lr={lr} must be non-negative and finite ( >_< )"
        )));
    }
    if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
        return Err(OchreError::InvalidParameter(format!(
            "Adam betas ({beta1}, {beta2}) must be in [0.0, 1.0) ( >_< )"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "Adam eps={eps} must be strictly positive ( >_< )"
        )));
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "Adam weight_decay={weight_decay} must be non-negative ( >_< )"
        )));
    }
    Ok(())
}

/// Clips global L2 gradient norm across `grads` slices in-place and returns the pre-clip norm.
pub fn clip_grad_norm_(grads: &mut [&mut [f32]], max_norm: f32) -> f32 {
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
    total_norm
}

/// Clips global L2 gradient norm inside a `GradStore` for the given `node_ids`.
pub fn clip_grad_store_norm_(grads: &mut GradStore, node_ids: &[usize], max_norm: f32) -> f32 {
    let mut sum_sq = 0.0f64;
    for &id in node_ids {
        if let Some(g) = grads.get(id) {
            for &v in g {
                let vf = v as f64;
                sum_sq += vf * vf;
            }
        }
    }
    let total_norm = sum_sq.sqrt() as f32;
    if max_norm > 0.0 && total_norm > max_norm {
        let scale = max_norm / (total_norm + 1e-6);
        for &id in node_ids {
            if let Some(g) = grads.get_mut(id) {
                for v in g.iter_mut() {
                    *v *= scale;
                }
            }
        }
    }
    total_norm
}

/// Decays learning rate by `gamma` every `step_size` epochs.
#[derive(Clone, Debug)]
pub struct StepLR {
    pub base_lr: f32,
    pub step_size: usize,
    pub gamma: f32,
    pub current_epoch: usize,
}

impl StepLR {
    pub fn new(base_lr: f32, step_size: usize, gamma: f32) -> OchreResult<Self> {
        if step_size == 0 {
            return Err(OchreError::InvalidParameter(
                "StepLR step_size must be > 0 ( >_< )".to_string(),
            ));
        }
        Ok(Self {
            base_lr,
            step_size,
            gamma,
            current_epoch: 0,
        })
    }

    pub fn get_lr(&self) -> f32 {
        let exp = (self.current_epoch / self.step_size) as i32;
        self.base_lr * self.gamma.powi(exp)
    }

    pub fn step(&mut self) -> f32 {
        self.current_epoch += 1;
        self.get_lr()
    }
}

/// Cosine annealing learning rate schedule from `base_lr` down to `eta_min`.
#[derive(Clone, Debug)]
pub struct CosineAnnealingLR {
    pub base_lr: f32,
    pub t_max: usize,
    pub eta_min: f32,
    pub current_epoch: usize,
}

impl CosineAnnealingLR {
    pub fn new(base_lr: f32, t_max: usize, eta_min: f32) -> OchreResult<Self> {
        if t_max == 0 {
            return Err(OchreError::InvalidParameter(
                "CosineAnnealingLR t_max must be > 0 ( >_< )".to_string(),
            ));
        }
        Ok(Self {
            base_lr,
            t_max,
            eta_min,
            current_epoch: 0,
        })
    }

    pub fn get_lr(&self) -> f32 {
        let t = self.current_epoch.min(self.t_max) as f32;
        let tmax = self.t_max as f32;
        self.eta_min
            + 0.5 * (self.base_lr - self.eta_min) * (1.0 + (std::f32::consts::PI * t / tmax).cos())
    }

    pub fn step(&mut self) -> f32 {
        self.current_epoch += 1;
        self.get_lr()
    }
}

/// Linear warmup followed by cosine decay down to `min_lr`.
#[derive(Clone, Debug)]
pub struct WarmupCosineLR {
    pub base_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
    pub min_lr: f32,
    pub current_step: usize,
}

impl WarmupCosineLR {
    pub fn new(
        base_lr: f32,
        warmup_steps: usize,
        total_steps: usize,
        min_lr: f32,
    ) -> OchreResult<Self> {
        if total_steps == 0 {
            return Err(OchreError::InvalidParameter(
                "WarmupCosineLR total_steps must be > 0 ( >_< )".to_string(),
            ));
        }
        Ok(Self {
            base_lr,
            warmup_steps,
            total_steps,
            min_lr,
            current_step: 0,
        })
    }

    pub fn get_lr(&self) -> f32 {
        if self.warmup_steps > 0 && self.current_step < self.warmup_steps {
            return self.base_lr * ((self.current_step + 1) as f32 / self.warmup_steps as f32);
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1) as f32;
        let progress = ((self.current_step.saturating_sub(self.warmup_steps)) as f32 / decay_steps)
            .clamp(0.0, 1.0);
        self.min_lr
            + 0.5 * (self.base_lr - self.min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
    }

    pub fn step(&mut self) -> f32 {
        self.current_step += 1;
        self.get_lr()
    }
}

/// Dynamic loss scaler for mixed-precision (`FP16`/`BF16`) training with overflow detection (＾▽＾).
#[derive(Clone, Debug)]
pub struct DynamicLossScaler {
    pub scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: usize,
    pub min_scale: f32,
    pub max_scale: f32,
    pub steps_since_overflow: usize,
    pub enabled: bool,
}

impl Default for DynamicLossScaler {
    fn default() -> Self {
        Self::default_enabled()
    }
}

impl DynamicLossScaler {
    /// Creates a `DynamicLossScaler` with custom scaling parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scale: f32,
        growth_factor: f32,
        backoff_factor: f32,
        growth_interval: usize,
        min_scale: f32,
        max_scale: f32,
        enabled: bool,
    ) -> OchreResult<Self> {
        if !min_scale.is_finite() || min_scale <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "DynamicLossScaler min_scale={min_scale} must be finite and > 0 ( >_< )"
            )));
        }
        if !max_scale.is_finite() || max_scale < min_scale {
            return Err(OchreError::InvalidParameter(format!(
                "DynamicLossScaler max_scale={max_scale} must be finite and >= min_scale={min_scale} ( >_< )"
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "DynamicLossScaler scale={scale} must be finite and > 0 ( >_< )"
            )));
        }
        if !growth_factor.is_finite() || growth_factor < 1.0 {
            return Err(OchreError::InvalidParameter(format!(
                "DynamicLossScaler growth_factor={growth_factor} must be finite and >= 1.0 ( >_< )"
            )));
        }
        if !backoff_factor.is_finite() || backoff_factor <= 0.0 || backoff_factor >= 1.0 {
            return Err(OchreError::InvalidParameter(format!(
                "DynamicLossScaler backoff_factor={backoff_factor} must be in (0.0, 1.0) ( >_< )"
            )));
        }
        if growth_interval == 0 {
            return Err(OchreError::InvalidParameter(
                "DynamicLossScaler growth_interval must be > 0 ( >_< )".to_string(),
            ));
        }
        Ok(Self {
            scale: scale.clamp(min_scale, max_scale),
            growth_factor,
            backoff_factor,
            growth_interval,
            min_scale,
            max_scale,
            steps_since_overflow: 0,
            enabled,
        })
    }

    /// Creates an enabled `DynamicLossScaler` with standard FP16 defaults (`scale = 65536.0`).
    pub fn default_enabled() -> Self {
        Self {
            scale: 65_536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            steps_since_overflow: 0,
            enabled: true,
        }
    }

    /// Creates a disabled `DynamicLossScaler` (`current_scale() == 1.0`).
    pub fn disabled() -> Self {
        Self {
            scale: 1.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            steps_since_overflow: 0,
            enabled: false,
        }
    }

    /// Returns the active loss scale (`1.0` when disabled).
    #[inline]
    pub fn current_scale(&self) -> f32 {
        if self.enabled { self.scale } else { 1.0 }
    }

    /// Multiplies every gradient by `1.0 / scale` (when enabled) and returns `true` iff all
    /// resulting values are finite (`false` on any `NaN` or `Inf`).
    pub fn unscale_and_check_vecs(&self, grads: &mut [Vec<f32>]) -> bool {
        if !self.enabled {
            return grads.iter().all(|g| g.iter().all(|v| v.is_finite()));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return false;
        }
        let inv_scale = 1.0f32 / self.scale;
        let mut all_finite = true;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= inv_scale;
                if !v.is_finite() {
                    all_finite = false;
                }
            }
        }
        all_finite
    }

    /// Updates the loss scale based on whether an overflow (`!finite`) occurred this step.
    pub fn update(&mut self, found_overflow: bool) {
        if !self.enabled {
            return;
        }
        if found_overflow {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.steps_since_overflow = 0;
        } else {
            self.steps_since_overflow = self.steps_since_overflow.saturating_add(1);
            if self.steps_since_overflow >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.steps_since_overflow = 0;
            }
        }
    }
}

/// Block size for blockwise 8-bit optimizer quantization (`AdamW8bit`).
pub const BLOCK_SIZE: usize = 256;

/// Blockwise 8-bit `AdamW` optimizer (~4x state memory reduction) with `sqrt(v)` quantization
/// for numerical stability across zero-initialized LoRA adapters and wide gradient ranges (*≧ω≦*).
#[derive(Clone, Debug)]
pub struct AdamW8bit {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: usize,
    m_q: Vec<Vec<i8>>,
    m_scale: Vec<Vec<f32>>,
    v_q: Vec<Vec<u8>>,
    v_scale: Vec<Vec<f32>>,
    master_weights: Vec<Option<Vec<f32>>>,
}

impl AdamW8bit {
    /// Creates an `AdamW8bit` optimizer.
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> OchreResult<Self> {
        validate_adam_params(lr, beta1, beta2, eps, weight_decay)?;
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            m_q: Vec::new(),
            m_scale: Vec::new(),
            v_q: Vec::new(),
            v_scale: Vec::new(),
            master_weights: Vec::new(),
        })
    }

    /// Creates an `AdamW8bit` optimizer with standard defaults (`beta1=0.9, beta2=0.999, eps=1e-8`).
    pub fn with_lr(lr: f32, weight_decay: f32) -> OchreResult<Self> {
        Self::new(lr, 0.9, 0.999, 1e-8, weight_decay)
    }

    /// Returns the current learning rate.
    #[inline]
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// Sets the learning rate.
    #[inline]
    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    /// Returns total bytes occupied by quantized 8-bit optimizer state (`m_q`, `m_scale`, `v_q`, `v_scale`).
    pub fn state_bytes(&self) -> usize {
        let mq: usize = self
            .m_q
            .iter()
            .map(|v| v.len() * std::mem::size_of::<i8>())
            .sum();
        let ms: usize = self
            .m_scale
            .iter()
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum();
        let vq: usize = self
            .v_q
            .iter()
            .map(|v| v.len() * std::mem::size_of::<u8>())
            .sum();
        let vs: usize = self
            .v_scale
            .iter()
            .map(|v| v.len() * std::mem::size_of::<f32>())
            .sum();
        mq + ms + vq + vs
    }

    fn ensure_slot(&mut self, idx: usize, len: usize) {
        let num_blocks = len.div_ceil(BLOCK_SIZE);
        if self.m_q[idx].len() != len {
            self.m_q[idx] = vec![0i8; len];
            self.m_scale[idx] = vec![0.0f32; num_blocks];
            self.v_q[idx] = vec![0u8; len];
            // Floor >= 1e-12 prevents division/collapse on tiny initial gradients.
            self.v_scale[idx] = vec![1e-12f32; num_blocks];
        }
    }

    /// Updates `params` in-place using gradients stored in `grads`.
    pub fn step(&mut self, params: &mut [&mut Tensor], grads: &GradStore) -> OchreResult<()> {
        self.step_count = self.step_count.saturating_add(1);
        if self.m_q.len() < params.len() {
            self.m_q.resize_with(params.len(), Vec::new);
            self.m_scale.resize_with(params.len(), Vec::new);
            self.v_q.resize_with(params.len(), Vec::new);
            self.v_scale.resize_with(params.len(), Vec::new);
            self.master_weights.resize_with(params.len(), || None);
        }

        for (i, param) in params.iter_mut().enumerate() {
            let Some(node_id) = param.node_id else {
                continue;
            };
            let Some(grad) = grads.get(node_id) else {
                continue;
            };
            if grad.len() != param.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: param.data.len(),
                    actual_rows: 1,
                    actual_cols: grad.len(),
                });
            }
            self.ensure_slot(i, param.data.len());
            if param.dtype != DType::F32 && self.master_weights[i].is_none() {
                self.master_weights[i] = Some(param.data.clone());
            }

            let target: &mut [f32] = if let Some(ref mut master) = self.master_weights[i] {
                master.as_mut_slice()
            } else {
                param.data.as_mut_slice()
            };

            adamw8bit_update_slice(
                target,
                grad,
                &mut self.m_q[i],
                &mut self.m_scale[i],
                &mut self.v_q[i],
                &mut self.v_scale[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                self.step_count,
            );

            if let Some(ref master) = self.master_weights[i] {
                param.data.copy_from_slice(master);
                quantize_inplace(&mut param.data, param.dtype);
            }
        }
        Ok(())
    }

    /// Updates raw parameter slices in-place using matching gradient slices.
    pub fn step_slices(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]]) -> OchreResult<()> {
        if params.len() != grads.len() {
            return Err(OchreError::LengthMismatch {
                features: params.len(),
                targets: grads.len(),
            });
        }
        self.step_count = self.step_count.saturating_add(1);
        if self.m_q.len() < params.len() {
            self.m_q.resize_with(params.len(), Vec::new);
            self.m_scale.resize_with(params.len(), Vec::new);
            self.v_q.resize_with(params.len(), Vec::new);
            self.v_scale.resize_with(params.len(), Vec::new);
        }

        for (i, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            if p.len() != g.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: p.len(),
                    actual_rows: 1,
                    actual_cols: g.len(),
                });
            }
            self.ensure_slot(i, p.len());
            adamw8bit_update_slice(
                p,
                g,
                &mut self.m_q[i],
                &mut self.m_scale[i],
                &mut self.v_q[i],
                &mut self.v_scale[i],
                self.lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                self.step_count,
            );
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw8bit_update_slice(
    param: &mut [f32],
    grad: &[f32],
    m_q: &mut [i8],
    m_scale: &mut [f32],
    v_q: &mut [u8],
    v_scale: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: usize,
) {
    let n = param.len();
    if n == 0 || step == 0 {
        return;
    }
    let step_i32 = step.min(i32::MAX as usize) as i32;
    let bc1 = 1.0f64 - (beta1 as f64).powi(step_i32);
    let bc2 = 1.0f64 - (beta2 as f64).powi(step_i32);
    let inv_bc1 = (1.0 / bc1) as f32;
    let inv_sqrt_bc2 = (1.0 / bc2.sqrt()) as f32;
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    let decay = 1.0 - lr * weight_decay;

    let mut m_buf = [0.0f32; BLOCK_SIZE];
    let mut sv_buf = [0.0f32; BLOCK_SIZE];

    for (b_idx, start) in (0..n).step_by(BLOCK_SIZE).enumerate() {
        let end = (start + BLOCK_SIZE).min(n);
        let len = end - start;
        let ms = m_scale[b_idx];
        let vs = v_scale[b_idx];
        let mut amax = 0.0f32;
        let mut max_sv = 0.0f32;

        for j in 0..len {
            let idx = start + j;
            let g = grad[idx];
            let m_prev = (m_q[idx] as f32) * ms;
            let sv_prev = (v_q[idx] as f32) * vs;
            let v_prev = sv_prev * sv_prev;

            let m_new = beta1 * m_prev + one_m_b1 * g;
            let v_new = (beta2 * v_prev + one_m_b2 * g * g).max(0.0);
            let sv_new = v_new.sqrt();

            let m_hat = m_new * inv_bc1;
            let sv_hat = sv_new * inv_sqrt_bc2;
            param[idx] = param[idx] * decay - lr * m_hat / (sv_hat + eps);

            m_buf[j] = m_new;
            sv_buf[j] = sv_new;
            amax = amax.max(m_new.abs());
            max_sv = max_sv.max(sv_new);
        }

        if amax > 0.0 {
            let new_ms = amax / 127.0;
            m_scale[b_idx] = new_ms;
            let inv_ms = 127.0 / amax;
            for j in 0..len {
                m_q[start + j] = (m_buf[j] * inv_ms).round().clamp(-127.0, 127.0) as i8;
            }
        } else {
            m_scale[b_idx] = 0.0;
            m_q[start..end].fill(0);
        }

        if max_sv > 0.0 {
            let new_vs = (max_sv / 255.0).max(1e-12);
            v_scale[b_idx] = new_vs;
            let inv_vs = 1.0 / new_vs;
            for j in 0..len {
                let sv = sv_buf[j];
                // Keep non-zero sqrt(v) from underflowing to q=0 when a block mixes 1e-5 and 1e-1 grads.
                v_q[start + j] = if sv > 0.0 {
                    (sv * inv_vs).round().clamp(1.0, 255.0) as u8
                } else {
                    0
                };
            }
        } else {
            v_scale[b_idx] = 1e-12;
            v_q[start..end].fill(0);
        }
    }
}

/// Muon optimizer (MomentUm Orthogonalized by Newton-schulz) for 2D matrices with
/// automatic AdamW fallback for 1D/non-matrix parameters (＾▽＾).
#[derive(Clone, Debug)]
pub struct Muon {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub weight_decay: f32,
    pub adamw_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub step_count: usize,
    momentum_bufs: Vec<Vec<f32>>,
    adam_m: Vec<Vec<f32>>,
    adam_v: Vec<Vec<f32>>,
    master_weights: Vec<Option<Vec<f32>>>,
}

impl Default for Muon {
    fn default() -> Self {
        Self {
            lr: 0.02,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 0.01,
            adamw_lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            step_count: 0,
            momentum_bufs: Vec::new(),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            master_weights: Vec::new(),
        }
    }
}

impl Muon {
    /// Creates a `Muon` optimizer with explicit hyperparameters for 2D Muon and 1D AdamW fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lr: f32,
        momentum: f32,
        nesterov: bool,
        ns_steps: usize,
        weight_decay: f32,
        adamw_lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    ) -> OchreResult<Self> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "Muon lr={lr} must be non-negative and finite ( >_< )"
            )));
        }
        if !momentum.is_finite() || !(0.0..1.0).contains(&momentum) {
            return Err(OchreError::InvalidParameter(format!(
                "Muon momentum={momentum} must be in [0.0, 1.0) ( >_< )"
            )));
        }
        if ns_steps == 0 {
            return Err(OchreError::InvalidParameter(
                "Muon ns_steps must be >= 1 ( >_< )".to_string(),
            ));
        }
        validate_adam_params(adamw_lr, beta1, beta2, eps, weight_decay)?;
        Ok(Self {
            lr,
            momentum,
            nesterov,
            ns_steps,
            weight_decay,
            adamw_lr,
            beta1,
            beta2,
            eps,
            step_count: 0,
            momentum_bufs: Vec::new(),
            adam_m: Vec::new(),
            adam_v: Vec::new(),
            master_weights: Vec::new(),
        })
    }

    /// Creates a `Muon` optimizer with standard defaults (`momentum=0.95, nesterov=true, ns_steps=5`).
    pub fn with_lr(lr: f32, weight_decay: f32) -> OchreResult<Self> {
        Self::new(lr, 0.95, true, 5, weight_decay, 1e-3, 0.9, 0.999, 1e-8)
    }

    /// Returns the current 2D Muon learning rate.
    #[inline]
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// Sets the 2D Muon learning rate.
    #[inline]
    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn ensure_slots(&mut self, n_params: usize, with_master: bool) {
        if self.momentum_bufs.len() < n_params {
            self.momentum_bufs.resize_with(n_params, Vec::new);
            self.adam_m.resize_with(n_params, Vec::new);
            self.adam_v.resize_with(n_params, Vec::new);
        }
        if with_master && self.master_weights.len() < n_params {
            self.master_weights.resize_with(n_params, || None);
        }
    }

    fn update_one_param(
        &mut self,
        idx: usize,
        param: &mut [f32],
        shape: &[usize],
        grad: &[f32],
        bc1: f32,
        bc2: f32,
    ) -> OchreResult<()> {
        if shape.len() == 2 && shape[0] > 0 && shape[1] > 0 {
            let (rows, cols) = (shape[0], shape[1]);
            if self.momentum_bufs[idx].len() != param.len() {
                self.momentum_bufs[idx] = vec![0.0f32; param.len()];
            }
            let buf = &mut self.momentum_bufs[idx];
            let mut g_orth_in = vec![0.0f32; param.len()];
            for j in 0..param.len() {
                let v = buf[j] * self.momentum + grad[j];
                buf[j] = v;
                g_orth_in[j] = if self.nesterov {
                    grad[j] + self.momentum * v
                } else {
                    v
                };
            }
            let orth = newton_schulz_quintic(&g_orth_in, rows, cols, self.ns_steps)?;
            let rms_scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
            let decay = 1.0 - self.lr * self.weight_decay;
            for j in 0..param.len() {
                param[j] = param[j] * decay - self.lr * rms_scale * orth[j];
            }
        } else {
            if self.adam_m[idx].len() != param.len() {
                self.adam_m[idx] = vec![0.0f32; param.len()];
                self.adam_v[idx] = vec![0.0f32; param.len()];
            }
            adamw_decoupled_slice(
                param,
                grad,
                &mut self.adam_m[idx],
                &mut self.adam_v[idx],
                self.adamw_lr,
                self.beta1,
                self.beta2,
                self.eps,
                self.weight_decay,
                bc1,
                bc2,
            );
        }
        Ok(())
    }

    /// Updates `params` in-place using gradients stored in `grads`.
    pub fn step(&mut self, params: &mut [&mut Tensor], grads: &GradStore) -> OchreResult<()> {
        self.step_count = self.step_count.saturating_add(1);
        self.ensure_slots(params.len(), true);
        let step_i32 = self.step_count.min(i32::MAX as usize) as i32;
        let bc1 = 1.0f32 - self.beta1.powi(step_i32);
        let bc2 = 1.0f32 - self.beta2.powi(step_i32);

        for (i, param) in params.iter_mut().enumerate() {
            let Some(node_id) = param.node_id else {
                continue;
            };
            let Some(grad) = grads.get(node_id) else {
                continue;
            };
            if grad.len() != param.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: param.data.len(),
                    actual_rows: 1,
                    actual_cols: grad.len(),
                });
            }
            if param.dtype != DType::F32 && self.master_weights[i].is_none() {
                self.master_weights[i] = Some(param.data.clone());
            }

            let shape = param.shape.clone();
            if let Some(mut master) = self.master_weights[i].take() {
                let res = self.update_one_param(i, &mut master, &shape, grad, bc1, bc2);
                param.data.copy_from_slice(&master);
                quantize_inplace(&mut param.data, param.dtype);
                self.master_weights[i] = Some(master);
                res?;
            } else {
                let mut data = std::mem::take(&mut param.data);
                let res = self.update_one_param(i, &mut data, &shape, grad, bc1, bc2);
                param.data = data;
                res?;
            }
        }
        Ok(())
    }

    /// Updates raw parameter slices in-place using explicit tensor `shapes` and `grads`.
    pub fn step_slices_with_shapes(
        &mut self,
        params: &mut [&mut [f32]],
        shapes: &[&[usize]],
        grads: &[&[f32]],
    ) -> OchreResult<()> {
        if params.len() != grads.len() {
            return Err(OchreError::LengthMismatch {
                features: params.len(),
                targets: grads.len(),
            });
        }
        if params.len() != shapes.len() {
            return Err(OchreError::InvalidParameter(format!(
                "Muon params len ({}) != shapes len ({}) ( >_< )",
                params.len(),
                shapes.len()
            )));
        }
        for (i, ((p, shape), g)) in params
            .iter()
            .zip(shapes.iter())
            .zip(grads.iter())
            .enumerate()
        {
            if p.len() != g.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: p.len(),
                    actual_rows: 1,
                    actual_cols: g.len(),
                });
            }
            let expected_numel: usize = shape.iter().product();
            if expected_numel != p.len() {
                return Err(OchreError::InvalidParameter(format!(
                    "Muon param[{i}] len ({}) != shape {:?} product ({expected_numel}) ( >_< )",
                    p.len(),
                    shape
                )));
            }
        }

        self.step_count = self.step_count.saturating_add(1);
        self.ensure_slots(params.len(), false);
        let step_i32 = self.step_count.min(i32::MAX as usize) as i32;
        let bc1 = 1.0f32 - self.beta1.powi(step_i32);
        let bc2 = 1.0f32 - self.beta2.powi(step_i32);

        for i in 0..params.len() {
            self.update_one_param(i, params[i], shapes[i], grads[i], bc1, bc2)?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_decoupled_slice(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    bc1: f32,
    bc2: f32,
) {
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    let decay = 1.0 - lr * weight_decay;
    for j in 0..param.len() {
        let g = grad[j];
        m[j] = beta1 * m[j] + one_m_b1 * g;
        v[j] = beta2 * v[j] + one_m_b2 * g * g;
        let m_hat = m[j] / bc1;
        let v_hat = v[j] / bc2;
        param[j] = param[j] * decay - lr * m_hat / (v_hat.sqrt() + eps);
    }
}

/// Runs `ns_steps` of quintic Newton-Schulz orthogonalization on a 2D `[rows, cols]` matrix.
/// Transposes tall matrices (`rows > cols`) so `X @ X^T` stays `min(rows, cols) x min(rows, cols)`.
pub fn newton_schulz_quintic(
    g: &[f32],
    rows: usize,
    cols: usize,
    ns_steps: usize,
) -> OchreResult<Vec<f32>> {
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let norm_sq: f64 = g.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = norm_sq.sqrt() as f32;
    if norm == 0.0 || !norm.is_finite() {
        return Ok(vec![0.0f32; rows * cols]);
    }
    let inv_norm = 1.0f32 / (norm + 1e-7);

    let transposed = rows > cols;
    let (m, n) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let mut x = if transposed {
        let mut xt = vec![0.0f32; m * n];
        for r in 0..rows {
            for c in 0..cols {
                xt[c * rows + r] = g[r * cols + c] * inv_norm;
            }
        }
        xt
    } else {
        g.iter().map(|&v| v * inv_norm).collect()
    };

    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;

    let mut gram = vec![0.0f32; m * m];
    let mut gram2 = vec![0.0f32; m * m];
    let mut b_mat = vec![0.0f32; m * m];
    let mut x_next = vec![0.0f32; m * n];

    for _ in 0..ns_steps {
        crate::nn::gemm_f32::sgemm(m, m, n, &x, &x, &mut gram, false, true, 1.0, 0.0)?;
        crate::nn::gemm_f32::sgemm(m, m, m, &gram, &gram, &mut gram2, false, false, 1.0, 0.0)?;
        for i in 0..(m * m) {
            b_mat[i] = B * gram[i] + C * gram2[i];
        }
        x_next.copy_from_slice(&x);
        crate::nn::gemm_f32::sgemm(m, n, m, &b_mat, &x, &mut x_next, false, false, 1.0, A)?;
        std::mem::swap(&mut x, &mut x_next);
    }

    if transposed {
        let mut out = vec![0.0f32; rows * cols];
        for c in 0..cols {
            for r in 0..rows {
                out[r * cols + c] = x[c * rows + r];
            }
        }
        Ok(out)
    } else {
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgd_and_clip_grad_norm() {
        let mut p =
            Tensor::parameter(vec![2.0, -4.0], vec![2], DType::F32, DeviceType::Cpu).unwrap();
        let mut g_buf = vec![3.0f32, 4.0f32];
        let norm = clip_grad_norm_(&mut [g_buf.as_mut_slice()], 2.5);
        assert!((norm - 5.0).abs() < 1e-5);
        assert!((g_buf[0] - 1.5).abs() < 1e-4);

        let mut store = GradStore::new();
        store.insert(p.node_id.unwrap(), g_buf);

        let mut sgd = SGD::new(0.1, 0.9, true, 0.0).unwrap();
        sgd.step(&mut [&mut p], &store).unwrap();
        assert!(p.data[0] < 2.0);
        assert!(p.data[1] < -4.0);
    }

    #[test]
    fn test_adamw_bf16_master_weights() {
        let mut p =
            Tensor::parameter(vec![1.0, -1.0], vec![2], DType::BF16, DeviceType::Cpu).unwrap();
        let mut store = GradStore::new();
        store.insert(p.node_id.unwrap(), vec![0.01, -0.01]);

        let mut adamw = AdamW::with_lr(1e-3, 0.01, DeviceType::Cpu).unwrap();
        for _ in 0..5 {
            adamw.step(&mut [&mut p], &store).unwrap();
        }
        let master = adamw.master_weight(0).unwrap();
        assert!((master[0] - 1.0).abs() > 1e-4);
        assert!(master[0] < 1.0);
    }

    #[test]
    fn test_lr_schedulers() {
        let mut step = StepLR::new(0.1, 2, 0.5).unwrap();
        assert!((step.get_lr() - 0.1).abs() < 1e-6);
        step.step();
        assert!((step.get_lr() - 0.1).abs() < 1e-6);
        step.step();
        assert!((step.get_lr() - 0.05).abs() < 1e-6);

        let mut cos = CosineAnnealingLR::new(0.1, 10, 0.0).unwrap();
        for _ in 0..10 {
            cos.step();
        }
        assert!(cos.get_lr() < 1e-6);

        let mut wcos = WarmupCosineLR::new(0.1, 2, 10, 0.001).unwrap();
        assert!((wcos.get_lr() - 0.05).abs() < 1e-6);
        wcos.step();
        assert!((wcos.get_lr() - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_dynamic_loss_scaler_overflow_backoff_and_growth() {
        let mut disabled = DynamicLossScaler::disabled();
        assert_eq!(disabled.current_scale(), 1.0);
        let mut g_dis = vec![vec![2.0, -4.0]];
        assert!(disabled.unscale_and_check_vecs(&mut g_dis));
        assert_eq!(g_dis[0], vec![2.0, -4.0]);
        disabled.update(true);
        assert_eq!(disabled.current_scale(), 1.0);

        let mut scaler = DynamicLossScaler::new(64.0, 2.0, 0.5, 3, 1.0, 128.0, true).unwrap();
        assert_eq!(scaler.current_scale(), 64.0);

        let mut grads = vec![vec![64.0, -128.0], vec![32.0]];
        assert!(scaler.unscale_and_check_vecs(&mut grads));
        assert!((grads[0][0] - 1.0).abs() < 1e-6);
        assert!((grads[0][1] + 2.0).abs() < 1e-6);
        assert!((grads[1][0] - 0.5).abs() < 1e-6);

        // Step 1 & 2 without overflow -> no growth yet.
        scaler.update(false);
        scaler.update(false);
        assert_eq!(scaler.current_scale(), 64.0);
        assert_eq!(scaler.steps_since_overflow, 2);

        // Overflow resets counter and halves scale.
        let mut bad_grads = vec![vec![64.0, f32::INFINITY]];
        assert!(!scaler.unscale_and_check_vecs(&mut bad_grads));
        scaler.update(true);
        assert_eq!(scaler.current_scale(), 32.0);
        assert_eq!(scaler.steps_since_overflow, 0);

        // NaN also triggers non-finite detection.
        let mut nan_grads = vec![vec![f32::NAN]];
        assert!(!scaler.unscale_and_check_vecs(&mut nan_grads));

        // 3 clean steps double scale: 32 -> 64, then 3 more -> 128, then clamp at 128.
        for _ in 0..3 {
            scaler.update(false);
        }
        assert_eq!(scaler.current_scale(), 64.0);
        for _ in 0..3 {
            scaler.update(false);
        }
        assert_eq!(scaler.current_scale(), 128.0);
        for _ in 0..3 {
            scaler.update(false);
        }
        assert_eq!(scaler.current_scale(), 128.0);

        // Repeated overflows clamp at min_scale = 1.0.
        for _ in 0..10 {
            scaler.update(true);
        }
        assert_eq!(scaler.current_scale(), 1.0);
    }

    #[test]
    fn test_adamw8bit_parity_and_state_bytes() {
        let n = 4096usize;
        let target: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let mut w32 = vec![0.0f32; n];
        let mut w8 = vec![0.0f32; n];

        let mut opt32 = AdamW::with_lr(5e-2, 0.01, DeviceType::Cpu).unwrap();
        let mut opt8 = AdamW8bit::with_lr(5e-2, 0.01).unwrap();
        assert!((opt8.lr() - 5e-2).abs() < 1e-7);

        for step in 0..120 {
            let g32: Vec<f32> = w32.iter().zip(target.iter()).map(|(w, t)| w - t).collect();
            let g8: Vec<f32> = w8.iter().zip(target.iter()).map(|(w, t)| w - t).collect();
            opt32.step_slices(&mut [&mut w32], &[&g32]).unwrap();
            opt8.step_slices(&mut [&mut w8], &[&g8]).unwrap();
            if step == 60 {
                opt32.lr = 2.5e-2;
                opt8.set_lr(2.5e-2);
                assert!((opt8.lr() - 2.5e-2).abs() < 1e-7);
            }
        }

        let loss32: f32 = w32
            .iter()
            .zip(target.iter())
            .map(|(w, t)| (w - t) * (w - t))
            .sum::<f32>()
            / (n as f32);
        let loss8: f32 = w8
            .iter()
            .zip(target.iter())
            .map(|(w, t)| (w - t) * (w - t))
            .sum::<f32>()
            / (n as f32);
        assert!(loss32 < 1e-4, "FP32 AdamW loss={loss32}");
        assert!(
            loss8 < 5e-4,
            "AdamW8bit loss={loss8} too high vs FP32 {loss32}"
        );

        let max_param_diff = w32
            .iter()
            .zip(w8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_param_diff < 5e-2,
            "AdamW8bit vs FP32 max_param_diff={max_param_diff}"
        );

        let fp32_state_bytes = 2 * n * std::mem::size_of::<f32>();
        let q8_state_bytes = opt8.state_bytes();
        let ratio = (fp32_state_bytes as f32) / (q8_state_bytes as f32);
        assert!(
            (3.5..=4.1).contains(&ratio),
            "Expected ~3.5-4x state memory reduction, got {ratio:.3}x ({q8_state_bytes} vs {fp32_state_bytes})"
        );
    }

    #[test]
    fn test_adamw8bit_zero_init_wide_gradient_range_stability() {
        // Simulates zero-initialized lora_b mixed with tiny (1e-5) and large (1e-1) grads in one block.
        let n = 256usize;
        let mut w = vec![0.0f32; n];
        let scales: Vec<f32> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    1e-1
                } else if i % 4 == 1 {
                    1e-3
                } else if i % 4 == 2 {
                    1e-5
                } else {
                    0.0
                }
            })
            .collect();
        let target: Vec<f32> = (0..n)
            .map(|i| {
                if i % 4 == 3 {
                    0.0
                } else {
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    sign * 0.05 * ((i % 5) as f32 + 1.0)
                }
            })
            .collect();

        let lr = 1e-2f32;
        let mut opt = AdamW8bit::with_lr(lr, 0.0).unwrap();

        let mut prev_w = w.clone();
        for step in 0..80 {
            let mut grad = vec![0.0f32; n];
            for i in 0..n {
                // Element 3 stays zero on step 0, then switches on at step 1 (like lora_b -> lora_a).
                if i % 4 == 3 && step > 0 {
                    grad[i] = 1e-5 * (w[i] - 0.02).signum();
                } else {
                    grad[i] = scales[i] * (w[i] - target[i]);
                }
            }
            opt.step_slices(&mut [&mut w], &[&grad]).unwrap();
            for j in 0..n {
                assert!(w[j].is_finite(), "Non-finite weight at step={step}, j={j}");
                let delta = (w[j] - prev_w[j]).abs();
                // Theoretical Adam bound |m_hat / sqrt(v_hat)| is <= ~4.4x lr; a v=0 collapse spike would be >> 10x lr.
                assert!(
                    delta <= lr * 5.0,
                    "Spike detected at step={step}, j={j}: delta={delta} > {}",
                    lr * 5.0
                );
            }
            prev_w.copy_from_slice(&w);
        }

        // Verify v_scale floor >= 1e-12 and non-zero tiny gradients produced non-zero quantized v_q.
        assert!(opt.v_scale[0][0] >= 1e-12);
        assert!(
            opt.v_q[0][2] >= 1,
            "Tiny 1e-5 grad element collapsed to v_q=0"
        );
        // Verify tiny and large elements both moved strictly toward their targets.
        assert!((w[0] - target[0]).abs() < (0.0 - target[0]).abs());
        assert!((w[2] - target[2]).abs() < (0.0 - target[2]).abs());

        // Also test Tensor + GradStore path with BF16 master weights.
        let mut t =
            Tensor::parameter(vec![0.0; 8], vec![2, 4], DType::BF16, DeviceType::Cpu).unwrap();
        let mut store = GradStore::new();
        store.insert(
            t.node_id.unwrap(),
            vec![1e-1, 1e-5, -1e-1, -1e-5, 0.0, 1e-3, -1e-3, 1e-5],
        );
        let mut opt_t = AdamW8bit::with_lr(1e-2, 0.01).unwrap();
        for _ in 0..5 {
            opt_t.step(&mut [&mut t], &store).unwrap();
        }
        assert!(t.data.iter().all(|v| v.is_finite()));
        assert!(t.data[0] < 0.0 && t.data[2] > 0.0);
    }

    #[test]
    fn test_muon_newton_schulz_orthogonality_and_thin_lora_convergence() {
        use crate::nn::tensor::FastRng;

        let mut rng = FastRng::new(42);
        // Test wide [8, 576] and tall [576, 8] shapes.
        let g_wide: Vec<f32> = (0..8 * 576).map(|_| rng.next_normal_pair().0).collect();
        let x_wide = newton_schulz_quintic(&g_wide, 8, 576, 5).unwrap();
        assert_eq!(x_wide.len(), 8 * 576);
        assert!(x_wide.iter().all(|v| v.is_finite()));

        // Check X @ X^T ~ I_8 (Muon quintic polynomial converges singular values near ~0.85..1.15).
        let mut gram = vec![0.0f32; 8 * 8];
        crate::nn::gemm_f32::sgemm(
            8, 8, 576, &x_wide, &x_wide, &mut gram, false, true, 1.0, 0.0,
        )
        .unwrap();
        for i in 0..8 {
            for j in 0..8 {
                let val = gram[i * 8 + j];
                if i == j {
                    assert!(
                        (0.55..=1.35).contains(&val),
                        "Wide NS diagonal [{i},{i}] = {val} out of expected range"
                    );
                } else {
                    assert!(
                        val.abs() < 0.25,
                        "Wide NS off-diagonal [{i},{j}] = {val} too large"
                    );
                }
            }
        }

        // Tall [576, 8] should equal transpose of wide when input is transposed.
        let mut g_tall = vec![0.0f32; 576 * 8];
        for r in 0..8 {
            for c in 0..576 {
                g_tall[c * 8 + r] = g_wide[r * 576 + c];
            }
        }
        let x_tall = newton_schulz_quintic(&g_tall, 576, 8, 5).unwrap();
        let mut max_sym_err = 0.0f32;
        for r in 0..8 {
            for c in 0..576 {
                max_sym_err = max_sym_err.max((x_wide[r * 576 + c] - x_tall[c * 8 + r]).abs());
            }
        }
        assert!(
            max_sym_err < 1e-5,
            "Tall vs wide transpose symmetry error={max_sym_err}"
        );

        // Zero gradient edge case.
        let z = newton_schulz_quintic(&vec![0.0; 8 * 576], 8, 576, 5).unwrap();
        assert!(z.iter().all(|&v| v == 0.0));

        // Convergence test on thin LoRA shapes [8, 576] and [576, 8] + 1D [64] AdamW fallback.
        let mut a = vec![0.0f32; 8 * 576];
        let mut b = vec![0.0f32; 576 * 8];
        let mut bias = vec![0.0f32; 64];
        let target_a: Vec<f32> = (0..8 * 576)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.01)
            .collect();
        let target_b: Vec<f32> = (0..576 * 8)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.01)
            .collect();
        let target_bias: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.02).collect();

        let mut muon = Muon::new(0.03, 0.95, true, 5, 0.0, 0.02, 0.9, 0.999, 1e-8).unwrap();
        let compute_loss = |av: &[f32], bv: &[f32], biasv: &[f32]| -> (f32, f32, f32) {
            let la = av
                .iter()
                .zip(target_a.iter())
                .map(|(x, t)| (x - t).powi(2))
                .sum::<f32>();
            let lb = bv
                .iter()
                .zip(target_b.iter())
                .map(|(x, t)| (x - t).powi(2))
                .sum::<f32>();
            let l_bias = biasv
                .iter()
                .zip(target_bias.iter())
                .map(|(x, t)| (x - t).powi(2))
                .sum::<f32>();
            (la, lb, l_bias)
        };
        let (la0, lb0, l_bias0) = compute_loss(&a, &b, &bias);

        let shapes: [&[usize]; 3] = [&[8, 576], &[576, 8], &[64]];
        for _ in 0..80 {
            let ga: Vec<f32> = a.iter().zip(target_a.iter()).map(|(x, t)| x - t).collect();
            let gb: Vec<f32> = b.iter().zip(target_b.iter()).map(|(x, t)| x - t).collect();
            let gbias: Vec<f32> = bias
                .iter()
                .zip(target_bias.iter())
                .map(|(x, t)| x - t)
                .collect();
            muon.step_slices_with_shapes(
                &mut [&mut a, &mut b, &mut bias],
                &shapes,
                &[&ga, &gb, &gbias],
            )
            .unwrap();
        }
        let (la1, lb1, l_bias1) = compute_loss(&a, &b, &bias);
        assert!(
            la1 < la0 * 0.1,
            "Muon [8,576] did not converge: {la0} -> {la1}"
        );
        assert!(
            lb1 < lb0 * 0.1,
            "Muon [576,8] did not converge: {lb0} -> {lb1}"
        );
        assert!(
            l_bias1 < l_bias0 * 0.1,
            "Muon 1D AdamW fallback did not converge: {l_bias0} -> {l_bias1}"
        );

        // Also test Tensor + GradStore path (2D + 1D).
        let mut t2d =
            Tensor::parameter(vec![1.0; 16], vec![4, 4], DType::F32, DeviceType::Cpu).unwrap();
        let mut t1d =
            Tensor::parameter(vec![1.0; 4], vec![4], DType::F32, DeviceType::Cpu).unwrap();
        let mut store = GradStore::new();
        store.insert(t2d.node_id.unwrap(), vec![0.5; 16]);
        store.insert(t1d.node_id.unwrap(), vec![0.5; 4]);
        let mut muon_t = Muon::default();
        muon_t.step(&mut [&mut t2d, &mut t1d], &store).unwrap();
        assert!(t2d.data.iter().all(|&v| v.is_finite() && v < 1.0));
        assert!(t1d.data.iter().all(|&v| v.is_finite() && v < 1.0));
    }
}
