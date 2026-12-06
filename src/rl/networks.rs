// OchreML Reinforcement Learning Networks, Normalizer & Distributions (*≧ω≦*)
// Welford ObsNormalizer, RlMlp, DuelingQNet with analytical gradients, Polyak updates, and policy math.

use crate::device::DeviceType;
use crate::dit_io::{
    ByteReader, write_bool, write_f32, write_f32_vec, write_f64_vec, write_u8, write_usize,
    write_usize_vec,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::dtype::DType;
use crate::nn::layers::Linear;
use crate::nn::optim::{Adam, clip_grad_norm_};
use crate::nn::tensor::{FastRng, Tensor};

const SQUASHED_JACOBIAN_EPS: f64 = 1e-6;

/// Hidden-layer activation functions supported by RL neural networks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Tanh,
}

impl Activation {
    /// Converts activation to its compact `.dit` binary tag.
    #[inline]
    pub const fn to_tag(self) -> u8 {
        match self {
            Activation::Relu => 0,
            Activation::Tanh => 1,
        }
    }

    /// Decodes an activation from its `.dit` binary tag.
    pub fn from_tag(tag: u8) -> OchreResult<Self> {
        match tag {
            0 => Ok(Activation::Relu),
            1 => Ok(Activation::Tanh),
            _ => Err(OchreError::InvalidParameter(format!(
                "Unknown RL activation tag {tag} in .dit stream ( >_< )"
            ))),
        }
    }

    /// Parses an activation name (`"relu"` or `"tanh"`).
    pub fn from_name(name: &str) -> OchreResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "relu" => Ok(Activation::Relu),
            "tanh" => Ok(Activation::Tanh),
            _ => Err(OchreError::InvalidParameter(format!(
                "Unsupported RL activation '{name}'; expected 'relu' or 'tanh' ( >_< )"
            ))),
        }
    }

    /// Canonical lowercase name of this activation.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Activation::Relu => "relu",
            Activation::Tanh => "tanh",
        }
    }

    #[inline]
    fn apply_into(self, pre: &[f32], post: &mut [f32]) {
        match self {
            Activation::Relu => {
                for (dst, &v) in post.iter_mut().zip(pre.iter()) {
                    *dst = v.max(0.0);
                }
            }
            Activation::Tanh => {
                for (dst, &v) in post.iter_mut().zip(pre.iter()) {
                    *dst = v.tanh();
                }
            }
        }
    }

    #[inline]
    fn apply_inplace(self, buf: &mut [f32]) {
        match self {
            Activation::Relu => {
                for v in buf.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            Activation::Tanh => {
                for v in buf.iter_mut() {
                    *v = v.tanh();
                }
            }
        }
    }

    #[inline]
    fn backward_inplace(self, pre: &[f32], post: &[f32], grad: &mut [f32]) {
        match self {
            Activation::Relu => {
                for (g, &x) in grad.iter_mut().zip(pre.iter()) {
                    if x <= 0.0 {
                        *g = 0.0;
                    }
                }
            }
            Activation::Tanh => {
                for (g, &y) in grad.iter_mut().zip(post.iter()) {
                    *g *= 1.0 - y * y;
                }
            }
        }
    }
}

/// Online Welford running mean/variance observation normalizer with symmetric clipping (＾▽＾).
#[derive(Clone, Debug)]
pub struct ObsNormalizer {
    obs_dim: usize,
    clip_obs: f32,
    eps: f32,
    enabled: bool,
    count: u64,
    mean: Vec<f64>,
    m2: Vec<f64>,
    var: Vec<f64>,
}

impl ObsNormalizer {
    /// Creates an active `ObsNormalizer` tracking running mean and variance across `obs_dim` features.
    pub fn new(obs_dim: usize, clip_obs: f32, eps: f32) -> OchreResult<Self> {
        if obs_dim == 0 {
            return Err(OchreError::InvalidParameter(
                "ObsNormalizer obs_dim must be > 0 ( >_< )".to_string(),
            ));
        }
        if !clip_obs.is_finite() || clip_obs <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "ObsNormalizer clip_obs={clip_obs} must be finite and > 0 ( >_< )"
            )));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "ObsNormalizer eps={eps} must be finite and > 0 ( >_< )"
            )));
        }
        Ok(Self {
            obs_dim,
            clip_obs,
            eps,
            enabled: true,
            count: 0,
            mean: vec![0.0f64; obs_dim],
            m2: vec![0.0f64; obs_dim],
            var: vec![1.0f64; obs_dim],
        })
    }

    /// Creates a pass-through (disabled) `ObsNormalizer` that returns observations untouched.
    pub fn disabled(obs_dim: usize) -> Self {
        Self {
            obs_dim,
            clip_obs: 10.0,
            eps: 1e-8,
            enabled: false,
            count: 0,
            mean: vec![0.0f64; obs_dim],
            m2: vec![0.0f64; obs_dim],
            var: vec![1.0f64; obs_dim],
        }
    }

    /// Whether observation normalization is active.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Observation dimension.
    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Symmetric clipping bound applied to normalized features.
    #[inline]
    pub fn clip_obs(&self) -> f32 {
        self.clip_obs
    }

    /// Numerical stability epsilon added to variance before square root.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Total number of observation samples incorporated so far.
    #[inline]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Running feature-wise mean.
    #[inline]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Running feature-wise population variance (`1.0` prior to the first update).
    #[inline]
    pub fn var(&self) -> &[f64] {
        &self.var
    }

    /// Updates running Welford statistics with a single observation vector of length `obs_dim`.
    pub fn update(&mut self, obs: &[f32]) -> OchreResult<()> {
        if obs.len() != self.obs_dim {
            return Err(OchreError::InvalidParameter(format!(
                "ObsNormalizer obs length {} does not match obs_dim={} ( >_< )",
                obs.len(),
                self.obs_dim
            )));
        }
        if !self.enabled {
            return Ok(());
        }
        self.count = self.count.saturating_add(1);
        let inv_n = 1.0 / (self.count as f64);
        for (i, &val) in obs.iter().enumerate() {
            let x = val as f64;
            let delta = x - self.mean[i];
            self.mean[i] += delta * inv_n;
            let delta2 = x - self.mean[i];
            self.m2[i] += delta * delta2;
            self.var[i] = (self.m2[i] * inv_n).max(0.0);
        }
        Ok(())
    }

    /// Updates running Welford statistics with a flat batch `[batch * obs_dim]`.
    pub fn update_batch(&mut self, obs: &[f32], batch: usize) -> OchreResult<()> {
        let expected = batch.checked_mul(self.obs_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ObsNormalizer batch * obs_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        if obs.len() != expected {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: self.obs_dim,
                actual_rows: obs.len(),
                actual_cols: 1,
            });
        }
        if !self.enabled || batch == 0 {
            return Ok(());
        }
        for row in obs.chunks_exact(self.obs_dim) {
            self.count = self.count.saturating_add(1);
            let inv_n = 1.0 / (self.count as f64);
            for (i, &val) in row.iter().enumerate() {
                let x = val as f64;
                let delta = x - self.mean[i];
                self.mean[i] += delta * inv_n;
                let delta2 = x - self.mean[i];
                self.m2[i] += delta * delta2;
            }
        }
        let inv_n = 1.0 / (self.count as f64);
        for i in 0..self.obs_dim {
            self.var[i] = (self.m2[i] * inv_n).max(0.0);
        }
        Ok(())
    }

    /// Normalizes a single observation into `[-clip_obs, clip_obs]` (identity when disabled).
    pub fn normalize(&self, obs: &[f32]) -> Vec<f32> {
        if !self.enabled {
            return obs.to_vec();
        }
        let eps = self.eps as f64;
        let clip = self.clip_obs;
        let mut out = Vec::with_capacity(obs.len());
        for (i, &x) in obs.iter().enumerate() {
            if i < self.obs_dim {
                let norm = ((x as f64) - self.mean[i]) / (self.var[i] + eps).sqrt();
                out.push((norm as f32).clamp(-clip, clip));
            } else {
                out.push(x);
            }
        }
        out
    }

    /// Normalizes a flat batch `[batch * obs_dim]` (identity when disabled).
    pub fn normalize_batch(&self, obs: &[f32], batch: usize) -> Vec<f32> {
        if !self.enabled || batch == 0 || self.obs_dim == 0 {
            return obs.to_vec();
        }
        let eps = self.eps as f64;
        let clip = self.clip_obs;
        let inv_std: Vec<f64> = self.var.iter().map(|&v| 1.0 / (v + eps).sqrt()).collect();
        let mut out = Vec::with_capacity(obs.len());
        for (idx, &x) in obs.iter().enumerate() {
            let col = idx % self.obs_dim;
            let norm = ((x as f64) - self.mean[col]) * inv_std[col];
            out.push((norm as f32).clamp(-clip, clip));
        }
        out
    }

    /// Serializes `ObsNormalizer` state into a `.dit` byte buffer.
    pub fn write_dit(&self, buf: &mut Vec<u8>) {
        write_bool(buf, self.enabled);
        write_usize(buf, self.obs_dim);
        write_f32(buf, self.clip_obs);
        write_f32(buf, self.eps);
        buf.extend_from_slice(&self.count.to_le_bytes());
        write_f64_vec(buf, &self.mean);
        write_f64_vec(buf, &self.m2);
    }

    /// Deserializes `ObsNormalizer` state from a `.dit` `ByteReader`.
    pub fn read_dit(cur: &mut ByteReader<'_>) -> OchreResult<Self> {
        let enabled = cur.read_bool()?;
        let obs_dim = cur.read_usize()?;
        let clip_obs = cur.read_f32()?;
        let eps = cur.read_f32()?;
        let count_bytes = cur.read_exact(8)?;
        let mut count_arr = [0u8; 8];
        count_arr.copy_from_slice(count_bytes);
        let count = u64::from_le_bytes(count_arr);
        let mean = cur.read_f64_vec()?;
        let m2 = cur.read_f64_vec()?;

        if mean.len() != obs_dim || m2.len() != obs_dim {
            return Err(OchreError::CorruptedDitFile);
        }
        if !clip_obs.is_finite() || clip_obs <= 0.0 || !eps.is_finite() || eps <= 0.0 {
            return Err(OchreError::CorruptedDitFile);
        }
        let var = if count == 0 {
            vec![1.0f64; obs_dim]
        } else {
            let inv_n = 1.0 / (count as f64);
            m2.iter().map(|&s| (s * inv_n).max(0.0)).collect()
        };
        Ok(Self {
            obs_dim,
            clip_obs,
            eps,
            enabled,
            count,
            mean,
            m2,
            var,
        })
    }
}

/// Cached activations from `RlMlp::forward_batch` required for `backward_batch`.
#[derive(Clone, Debug)]
pub struct MlpCache {
    pub batch: usize,
    pub inputs: Vec<Vec<f32>>,
    pub pre_acts: Vec<Vec<f32>>,
    pub post_acts: Vec<Vec<f32>>,
    pub output: Vec<f32>,
}

/// Analytical gradients computed by `RlMlp::backward_batch`.
#[derive(Clone, Debug)]
pub struct MlpGrads {
    pub dx: Vec<f32>,
    pub d_weights: Vec<Vec<f32>>,
    pub d_biases: Vec<Vec<f32>>,
}

impl MlpGrads {
    /// Scales every weight, bias, and input gradient in-place by `factor`.
    pub fn scale(&mut self, factor: f32) {
        for v in &mut self.dx {
            *v *= factor;
        }
        for dw in &mut self.d_weights {
            for v in dw.iter_mut() {
                *v *= factor;
            }
        }
        for db in &mut self.d_biases {
            for v in db.iter_mut() {
                *v *= factor;
            }
        }
    }

    /// Accumulates `other` parameter gradients into `self` in-place.
    pub fn add_assign(&mut self, other: &Self) -> OchreResult<()> {
        if self.d_weights.len() != other.d_weights.len()
            || self.d_biases.len() != other.d_biases.len()
        {
            return Err(OchreError::LengthMismatch {
                features: self.d_weights.len(),
                targets: other.d_weights.len(),
            });
        }
        for (dst, src) in self.d_weights.iter_mut().zip(other.d_weights.iter()) {
            if dst.len() != src.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: dst.len(),
                    actual_rows: 1,
                    actual_cols: src.len(),
                });
            }
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        }
        for (dst, src) in self.d_biases.iter_mut().zip(other.d_biases.iter()) {
            if dst.len() != src.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: dst.len(),
                    actual_rows: 1,
                    actual_cols: src.len(),
                });
            }
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a += b;
            }
        }
        if self.dx.len() == other.dx.len() {
            for (a, &b) in self.dx.iter_mut().zip(other.dx.iter()) {
                *a += b;
            }
        }
        Ok(())
    }
}

/// Multi-layer perceptron for RL policies and value functions built over `ochreml::nn::layers::Linear`.
#[derive(Clone, Debug)]
pub struct RlMlp {
    in_dim: usize,
    out_dim: usize,
    hidden_sizes: Vec<usize>,
    activation: Activation,
    device: DeviceType,
    layers: Vec<Linear>,
}

impl RlMlp {
    /// Constructs an `RlMlp` with Xavier-initialized `Linear` layers, hidden `activation`, and linear output.
    pub fn new(
        in_dim: usize,
        hidden_sizes: &[usize],
        out_dim: usize,
        activation: Activation,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        if in_dim == 0 || out_dim == 0 {
            return Err(OchreError::InvalidParameter(
                "RlMlp in_dim and out_dim must be > 0 ( >_< )".to_string(),
            ));
        }
        if hidden_sizes.contains(&0) {
            return Err(OchreError::InvalidParameter(
                "RlMlp hidden_sizes entries must all be > 0 ( >_< )".to_string(),
            ));
        }

        let mut rng = FastRng::new(seed);
        let mut layers = Vec::with_capacity(hidden_sizes.len() + 1);
        let mut prev_dim = in_dim;
        for &h in hidden_sizes {
            let layer_seed = rng.next_u64();
            layers.push(Linear::new_xavier(
                prev_dim,
                h,
                true,
                DType::F32,
                device.clone(),
                layer_seed,
            )?);
            prev_dim = h;
        }
        let out_seed = rng.next_u64();
        layers.push(Linear::new_xavier(
            prev_dim,
            out_dim,
            true,
            DType::F32,
            device.clone(),
            out_seed,
        )?);

        Ok(Self {
            in_dim,
            out_dim,
            hidden_sizes: hidden_sizes.to_vec(),
            activation,
            device,
            layers,
        })
    }

    #[inline]
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    #[inline]
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    #[inline]
    pub fn hidden_sizes(&self) -> &[usize] {
        &self.hidden_sizes
    }

    #[inline]
    pub fn activation(&self) -> Activation {
        self.activation
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.device
    }

    /// Read-only view of the underlying `Linear` layers.
    #[inline]
    pub fn layers(&self) -> &[Linear] {
        &self.layers
    }

    /// Mutable view of the underlying `Linear` layers (e.g., for custom last-layer scaling).
    #[inline]
    pub fn layers_mut(&mut self) -> &mut [Linear] {
        &mut self.layers
    }

    /// Forward pass returning `MlpCache` (with `cache.output` of shape `[batch, out_dim]`) for backprop.
    pub fn forward_batch(&self, x: &[f32], batch: usize) -> OchreResult<MlpCache> {
        if batch == 0 {
            return Err(OchreError::InvalidParameter(
                "RlMlp forward_batch requires batch > 0 ( >_< )".to_string(),
            ));
        }
        let expected = batch * self.in_dim;
        if x.len() != expected {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: self.in_dim,
                actual_rows: x.len(),
                actual_cols: 1,
            });
        }

        let n_layers = self.layers.len();
        let mut inputs = Vec::with_capacity(n_layers);
        let mut pre_acts = Vec::with_capacity(n_layers.saturating_sub(1));
        let mut post_acts = Vec::with_capacity(n_layers.saturating_sub(1));

        let mut current = x.to_vec();
        for (l, layer) in self.layers.iter().enumerate() {
            let mut lin_out = vec![0.0f32; batch * layer.out_features];
            layer.forward_raw(&current, batch, &mut lin_out)?;
            inputs.push(current);

            if l + 1 < n_layers {
                let mut act_out = vec![0.0f32; lin_out.len()];
                self.activation.apply_into(&lin_out, &mut act_out);
                pre_acts.push(lin_out);
                post_acts.push(act_out.clone());
                current = act_out;
            } else {
                current = lin_out;
            }
        }

        Ok(MlpCache {
            batch,
            inputs,
            pre_acts,
            post_acts,
            output: current,
        })
    }

    /// Inference-only forward pass without retaining intermediate activation caches.
    pub fn forward_no_grad(&self, x: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        if batch == 0 {
            return Err(OchreError::InvalidParameter(
                "RlMlp forward_no_grad requires batch > 0 ( >_< )".to_string(),
            ));
        }
        let expected = batch * self.in_dim;
        if x.len() != expected {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: self.in_dim,
                actual_rows: x.len(),
                actual_cols: 1,
            });
        }

        let n_layers = self.layers.len();
        let mut cur = x.to_vec();
        for (l, layer) in self.layers.iter().enumerate() {
            let mut next = vec![0.0f32; batch * layer.out_features];
            layer.forward_raw(&cur, batch, &mut next)?;
            if l + 1 < n_layers {
                self.activation.apply_inplace(&mut next);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Analytical backward pass computing `dx`, `d_weights`, and `d_biases` for all layers.
    pub fn backward_batch(&self, cache: &MlpCache, d_out: &[f32]) -> OchreResult<MlpGrads> {
        let n_layers = self.layers.len();
        if cache.inputs.len() != n_layers
            || cache.pre_acts.len() != n_layers.saturating_sub(1)
            || cache.post_acts.len() != n_layers.saturating_sub(1)
        {
            return Err(OchreError::InvalidParameter(
                "MlpCache does not match RlMlp layer count ( >_< )".to_string(),
            ));
        }
        if d_out.len() != cache.batch * self.out_dim {
            return Err(OchreError::DimensionMismatch {
                expected_rows: cache.batch,
                expected_cols: self.out_dim,
                actual_rows: d_out.len(),
                actual_cols: 1,
            });
        }

        let mut d_weights = vec![Vec::new(); n_layers];
        let mut d_biases = vec![Vec::new(); n_layers];
        let mut grad = d_out.to_vec();

        for l in (0..n_layers).rev() {
            let layer = &self.layers[l];
            let mut dw = vec![0.0f32; layer.weight.data.len()];
            let mut db = vec![0.0f32; layer.out_features];
            let mut dx = vec![0.0f32; cache.batch * layer.in_features];

            layer.backward_raw(
                &cache.inputs[l],
                &grad,
                cache.batch,
                Some(&mut dx),
                &mut dw,
                Some(&mut db),
            )?;
            d_weights[l] = dw;
            d_biases[l] = db;

            if l > 0 {
                self.activation.backward_inplace(
                    &cache.pre_acts[l - 1],
                    &cache.post_acts[l - 1],
                    &mut dx,
                );
            }
            grad = dx;
        }

        Ok(MlpGrads {
            dx: grad,
            d_weights,
            d_biases,
        })
    }

    /// Applies an `Adam` optimizer step with optional global L2 gradient clipping, returning pre-clip grad norm.
    pub fn apply_adam(
        &mut self,
        opt: &mut Adam,
        grads: &MlpGrads,
        max_grad_norm: Option<f32>,
    ) -> OchreResult<f32> {
        if grads.d_weights.len() != self.layers.len() || grads.d_biases.len() != self.layers.len() {
            return Err(OchreError::LengthMismatch {
                features: self.layers.len(),
                targets: grads.d_weights.len(),
            });
        }
        let clip_val = validate_max_grad_norm(max_grad_norm)?;

        let mut owned_grads: Vec<Vec<f32>> = Vec::with_capacity(self.layers.len() * 2);
        for (l, layer) in self.layers.iter().enumerate() {
            owned_grads.push(grads.d_weights[l].clone());
            if layer.bias.is_some() {
                owned_grads.push(grads.d_biases[l].clone());
            }
        }

        let grad_norm = {
            let mut mut_slices: Vec<&mut [f32]> =
                owned_grads.iter_mut().map(|g| g.as_mut_slice()).collect();
            clip_grad_norm_(&mut mut_slices, clip_val)
        };

        let mut param_slices: Vec<&mut [f32]> = Vec::with_capacity(owned_grads.len());
        for layer in &mut self.layers {
            param_slices.push(layer.weight.data.as_mut_slice());
            if let Some(ref mut bias) = layer.bias {
                param_slices.push(bias.data.as_mut_slice());
            }
        }
        let grad_refs: Vec<&[f32]> = owned_grads.iter().map(|g| g.as_slice()).collect();
        opt.step_slices(&mut param_slices, &grad_refs)?;
        Ok(grad_norm)
    }

    /// Hard-copies all weights and biases from `other` into `self`.
    pub fn copy_from(&mut self, other: &Self) -> OchreResult<()> {
        self.ensure_same_arch(other)?;
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            copy_linear(dst, src)?;
        }
        Ok(())
    }

    /// Polyak soft target update: `self = (1 - tau) * self + tau * other`.
    pub fn soft_update_from(&mut self, other: &Self, tau: f32) -> OchreResult<()> {
        validate_tau(tau)?;
        self.ensure_same_arch(other)?;
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            soft_update_linear(dst, src, tau)?;
        }
        Ok(())
    }

    /// Serializes architecture and parameters into a `.dit` byte buffer.
    pub fn write_dit(&self, buf: &mut Vec<u8>) {
        write_usize(buf, self.in_dim);
        write_usize(buf, self.out_dim);
        write_usize_vec(buf, &self.hidden_sizes);
        write_u8(buf, self.activation.to_tag());
        write_usize(buf, self.layers.len());
        for layer in &self.layers {
            write_linear_dit(buf, layer);
        }
    }

    /// Deserializes an `RlMlp` from a `.dit` `ByteReader`, binding weights onto `device`.
    pub fn read_dit(cur: &mut ByteReader<'_>, device: DeviceType) -> OchreResult<Self> {
        let in_dim = cur.read_usize()?;
        let out_dim = cur.read_usize()?;
        let hidden_sizes = cur.read_usize_vec()?;
        let activation = Activation::from_tag(cur.read_u8()?)?;
        let n_layers = cur.read_usize()?;

        if in_dim == 0 || out_dim == 0 || n_layers != hidden_sizes.len() + 1 {
            return Err(OchreError::CorruptedDitFile);
        }
        let mut layers = Vec::with_capacity(n_layers);
        let mut expected_in = in_dim;
        for l in 0..n_layers {
            let layer = read_linear_dit(cur, &device)?;
            let expected_out = if l < hidden_sizes.len() {
                hidden_sizes[l]
            } else {
                out_dim
            };
            if layer.in_features != expected_in || layer.out_features != expected_out {
                return Err(OchreError::CorruptedDitFile);
            }
            expected_in = expected_out;
            layers.push(layer);
        }

        Ok(Self {
            in_dim,
            out_dim,
            hidden_sizes,
            activation,
            device,
            layers,
        })
    }

    fn ensure_same_arch(&self, other: &Self) -> OchreResult<()> {
        if self.in_dim != other.in_dim
            || self.out_dim != other.out_dim
            || self.hidden_sizes != other.hidden_sizes
            || self.layers.len() != other.layers.len()
        {
            return Err(OchreError::InvalidParameter(format!(
                "RlMlp architecture mismatch: ({}, {:?}, {}) vs ({}, {:?}, {}) ( >_< )",
                self.in_dim,
                self.hidden_sizes,
                self.out_dim,
                other.in_dim,
                other.hidden_sizes,
                other.out_dim
            )));
        }
        Ok(())
    }
}

/// Cached activations from `DuelingQNet::forward_batch`.
#[derive(Clone, Debug)]
pub struct DuelingCache {
    pub batch: usize,
    pub trunk_cache: MlpCache,
    pub trunk_feat: Vec<f32>,
    pub values: Vec<f32>,
    pub advantages: Vec<f32>,
    pub output: Vec<f32>,
}

/// Analytical gradients computed by `DuelingQNet::backward_batch`.
#[derive(Clone, Debug)]
pub struct DuelingGrads {
    pub dx: Vec<f32>,
    pub trunk: MlpGrads,
    pub d_value_weight: Vec<f32>,
    pub d_value_bias: Vec<f32>,
    pub d_adv_weight: Vec<f32>,
    pub d_adv_bias: Vec<f32>,
}

/// Dueling DQN architecture (Wang et al., 2016): shared trunk -> `V(s)` + `A(s, a)` with `Q = V + (A - mean(A))`.
#[derive(Clone, Debug)]
pub struct DuelingQNet {
    in_dim: usize,
    n_actions: usize,
    hidden_sizes: Vec<usize>,
    activation: Activation,
    device: DeviceType,
    trunk: RlMlp,
    value_head: Linear,
    adv_head: Linear,
}

impl DuelingQNet {
    /// Creates a `DuelingQNet` with a shared activated trunk (`hidden_sizes` must be non-empty) and two linear heads.
    pub fn new(
        in_dim: usize,
        hidden_sizes: &[usize],
        n_actions: usize,
        activation: Activation,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        if in_dim == 0 || n_actions == 0 {
            return Err(OchreError::InvalidParameter(
                "DuelingQNet in_dim and n_actions must be > 0 ( >_< )".to_string(),
            ));
        }
        if hidden_sizes.is_empty() || hidden_sizes.contains(&0) {
            return Err(OchreError::InvalidParameter(
                "DuelingQNet requires at least one positive hidden layer size ( >_< )".to_string(),
            ));
        }

        let mut rng = FastRng::new(seed);
        let trunk_seed = rng.next_u64();
        let val_seed = rng.next_u64();
        let adv_seed = rng.next_u64();

        let feat_dim = hidden_sizes[hidden_sizes.len() - 1];
        let trunk_hidden = &hidden_sizes[..hidden_sizes.len() - 1];
        let trunk = RlMlp::new(
            in_dim,
            trunk_hidden,
            feat_dim,
            activation,
            trunk_seed,
            device.clone(),
        )?;
        let value_head =
            Linear::new_xavier(feat_dim, 1, true, DType::F32, device.clone(), val_seed)?;
        let adv_head = Linear::new_xavier(
            feat_dim,
            n_actions,
            true,
            DType::F32,
            device.clone(),
            adv_seed,
        )?;

        Ok(Self {
            in_dim,
            n_actions,
            hidden_sizes: hidden_sizes.to_vec(),
            activation,
            device,
            trunk,
            value_head,
            adv_head,
        })
    }

    #[inline]
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    #[inline]
    pub fn n_actions(&self) -> usize {
        self.n_actions
    }

    #[inline]
    pub fn hidden_sizes(&self) -> &[usize] {
        &self.hidden_sizes
    }

    #[inline]
    pub fn activation(&self) -> Activation {
        self.activation
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.device
    }

    /// Forward pass returning `DuelingCache` with `output` of shape `[batch, n_actions]`.
    pub fn forward_batch(&self, x: &[f32], batch: usize) -> OchreResult<DuelingCache> {
        let trunk_cache = self.trunk.forward_batch(x, batch)?;
        let mut trunk_feat = vec![0.0f32; trunk_cache.output.len()];
        self.activation
            .apply_into(&trunk_cache.output, &mut trunk_feat);

        let mut values = vec![0.0f32; batch];
        let mut advantages = vec![0.0f32; batch * self.n_actions];
        self.value_head
            .forward_raw(&trunk_feat, batch, &mut values)?;
        self.adv_head
            .forward_raw(&trunk_feat, batch, &mut advantages)?;

        let output = combine_dueling_q(&values, &advantages, batch, self.n_actions);
        Ok(DuelingCache {
            batch,
            trunk_cache,
            trunk_feat,
            values,
            advantages,
            output,
        })
    }

    /// Inference-only forward pass returning flat Q-values `[batch * n_actions]`.
    pub fn forward_no_grad(&self, x: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        let mut trunk_feat = self.trunk.forward_no_grad(x, batch)?;
        self.activation.apply_inplace(&mut trunk_feat);

        let mut values = vec![0.0f32; batch];
        let mut advantages = vec![0.0f32; batch * self.n_actions];
        self.value_head
            .forward_raw(&trunk_feat, batch, &mut values)?;
        self.adv_head
            .forward_raw(&trunk_feat, batch, &mut advantages)?;

        Ok(combine_dueling_q(
            &values,
            &advantages,
            batch,
            self.n_actions,
        ))
    }

    /// Exact analytical backward pass through `Q = V + (A - mean(A))`, both heads, and shared trunk.
    pub fn backward_batch(&self, cache: &DuelingCache, d_out: &[f32]) -> OchreResult<DuelingGrads> {
        let batch = cache.batch;
        let k = self.n_actions;
        if d_out.len() != batch * k {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: k,
                actual_rows: d_out.len(),
                actual_cols: 1,
            });
        }

        // For each sample b:
        //   dL/dV_b     = sum_j dL/dQ_{b,j}
        //   dL/dA_{b,i} = dL/dQ_{b,i} - (1/K) * sum_j dL/dQ_{b,j}
        let inv_k = 1.0f32 / (k as f32);
        let mut d_val = vec![0.0f32; batch];
        let mut d_adv = vec![0.0f32; batch * k];
        for b in 0..batch {
            let row = &d_out[b * k..(b + 1) * k];
            let sum_g: f32 = row.iter().copied().sum();
            let mean_g = sum_g * inv_k;
            d_val[b] = sum_g;
            let dst = &mut d_adv[b * k..(b + 1) * k];
            for (d, &g) in dst.iter_mut().zip(row.iter()) {
                *d = g - mean_g;
            }
        }

        let feat_dim = self.trunk.out_dim();
        let mut dx_val = vec![0.0f32; batch * feat_dim];
        let mut d_value_weight = vec![0.0f32; self.value_head.weight.data.len()];
        let mut d_value_bias = vec![0.0f32; self.value_head.out_features];
        self.value_head.backward_raw(
            &cache.trunk_feat,
            &d_val,
            batch,
            Some(&mut dx_val),
            &mut d_value_weight,
            Some(&mut d_value_bias),
        )?;

        let mut dx_adv = vec![0.0f32; batch * feat_dim];
        let mut d_adv_weight = vec![0.0f32; self.adv_head.weight.data.len()];
        let mut d_adv_bias = vec![0.0f32; self.adv_head.out_features];
        self.adv_head.backward_raw(
            &cache.trunk_feat,
            &d_adv,
            batch,
            Some(&mut dx_adv),
            &mut d_adv_weight,
            Some(&mut d_adv_bias),
        )?;

        // Merge value & advantage gradients into shared trunk output and backprop through activation.
        for (a, &b) in dx_val.iter_mut().zip(dx_adv.iter()) {
            *a += b;
        }
        self.activation
            .backward_inplace(&cache.trunk_cache.output, &cache.trunk_feat, &mut dx_val);

        let trunk_grads = self.trunk.backward_batch(&cache.trunk_cache, &dx_val)?;
        let dx = trunk_grads.dx.clone();

        Ok(DuelingGrads {
            dx,
            trunk: trunk_grads,
            d_value_weight,
            d_value_bias,
            d_adv_weight,
            d_adv_bias,
        })
    }

    /// Applies an `Adam` update across trunk + value head + advantage head with optional global grad clipping.
    pub fn apply_adam(
        &mut self,
        opt: &mut Adam,
        grads: &DuelingGrads,
        max_grad_norm: Option<f32>,
    ) -> OchreResult<f32> {
        if grads.trunk.d_weights.len() != self.trunk.layers.len()
            || grads.trunk.d_biases.len() != self.trunk.layers.len()
        {
            return Err(OchreError::LengthMismatch {
                features: self.trunk.layers.len(),
                targets: grads.trunk.d_weights.len(),
            });
        }
        let clip_val = validate_max_grad_norm(max_grad_norm)?;

        let mut owned_grads: Vec<Vec<f32>> = Vec::with_capacity(self.trunk.layers.len() * 2 + 4);
        for (l, layer) in self.trunk.layers.iter().enumerate() {
            owned_grads.push(grads.trunk.d_weights[l].clone());
            if layer.bias.is_some() {
                owned_grads.push(grads.trunk.d_biases[l].clone());
            }
        }
        owned_grads.push(grads.d_value_weight.clone());
        if self.value_head.bias.is_some() {
            owned_grads.push(grads.d_value_bias.clone());
        }
        owned_grads.push(grads.d_adv_weight.clone());
        if self.adv_head.bias.is_some() {
            owned_grads.push(grads.d_adv_bias.clone());
        }

        let grad_norm = {
            let mut mut_slices: Vec<&mut [f32]> =
                owned_grads.iter_mut().map(|g| g.as_mut_slice()).collect();
            clip_grad_norm_(&mut mut_slices, clip_val)
        };

        let mut param_slices: Vec<&mut [f32]> = Vec::with_capacity(owned_grads.len());
        for layer in &mut self.trunk.layers {
            param_slices.push(layer.weight.data.as_mut_slice());
            if let Some(ref mut bias) = layer.bias {
                param_slices.push(bias.data.as_mut_slice());
            }
        }
        param_slices.push(self.value_head.weight.data.as_mut_slice());
        if let Some(ref mut bias) = self.value_head.bias {
            param_slices.push(bias.data.as_mut_slice());
        }
        param_slices.push(self.adv_head.weight.data.as_mut_slice());
        if let Some(ref mut bias) = self.adv_head.bias {
            param_slices.push(bias.data.as_mut_slice());
        }

        let grad_refs: Vec<&[f32]> = owned_grads.iter().map(|g| g.as_slice()).collect();
        opt.step_slices(&mut param_slices, &grad_refs)?;
        Ok(grad_norm)
    }

    /// Hard-copies all parameters from `other` into `self`.
    pub fn copy_from(&mut self, other: &Self) -> OchreResult<()> {
        self.ensure_same_arch(other)?;
        self.trunk.copy_from(&other.trunk)?;
        copy_linear(&mut self.value_head, &other.value_head)?;
        copy_linear(&mut self.adv_head, &other.adv_head)?;
        Ok(())
    }

    /// Polyak soft target update: `self = (1 - tau) * self + tau * other`.
    pub fn soft_update_from(&mut self, other: &Self, tau: f32) -> OchreResult<()> {
        validate_tau(tau)?;
        self.ensure_same_arch(other)?;
        self.trunk.soft_update_from(&other.trunk, tau)?;
        soft_update_linear(&mut self.value_head, &other.value_head, tau)?;
        soft_update_linear(&mut self.adv_head, &other.adv_head, tau)?;
        Ok(())
    }

    /// Serializes `DuelingQNet` into a `.dit` byte buffer.
    pub fn write_dit(&self, buf: &mut Vec<u8>) {
        write_usize(buf, self.in_dim);
        write_usize(buf, self.n_actions);
        write_usize_vec(buf, &self.hidden_sizes);
        write_u8(buf, self.activation.to_tag());
        self.trunk.write_dit(buf);
        write_linear_dit(buf, &self.value_head);
        write_linear_dit(buf, &self.adv_head);
    }

    /// Deserializes `DuelingQNet` from a `.dit` `ByteReader`, binding weights onto `device`.
    pub fn read_dit(cur: &mut ByteReader<'_>, device: DeviceType) -> OchreResult<Self> {
        let in_dim = cur.read_usize()?;
        let n_actions = cur.read_usize()?;
        let hidden_sizes = cur.read_usize_vec()?;
        let activation = Activation::from_tag(cur.read_u8()?)?;
        if in_dim == 0 || n_actions == 0 || hidden_sizes.is_empty() {
            return Err(OchreError::CorruptedDitFile);
        }
        let trunk = RlMlp::read_dit(cur, device.clone())?;
        let value_head = read_linear_dit(cur, &device)?;
        let adv_head = read_linear_dit(cur, &device)?;

        let feat_dim = hidden_sizes[hidden_sizes.len() - 1];
        if trunk.in_dim() != in_dim
            || trunk.out_dim() != feat_dim
            || value_head.in_features != feat_dim
            || value_head.out_features != 1
            || adv_head.in_features != feat_dim
            || adv_head.out_features != n_actions
        {
            return Err(OchreError::CorruptedDitFile);
        }

        Ok(Self {
            in_dim,
            n_actions,
            hidden_sizes,
            activation,
            device,
            trunk,
            value_head,
            adv_head,
        })
    }

    fn ensure_same_arch(&self, other: &Self) -> OchreResult<()> {
        if self.in_dim != other.in_dim
            || self.n_actions != other.n_actions
            || self.hidden_sizes != other.hidden_sizes
        {
            return Err(OchreError::InvalidParameter(format!(
                "DuelingQNet architecture mismatch: ({}, {:?}, {}) vs ({}, {:?}, {}) ( >_< )",
                self.in_dim,
                self.hidden_sizes,
                self.n_actions,
                other.in_dim,
                other.hidden_sizes,
                other.n_actions
            )));
        }
        Ok(())
    }
}

fn combine_dueling_q(
    values: &[f32],
    advantages: &[f32],
    batch: usize,
    n_actions: usize,
) -> Vec<f32> {
    let inv_k = 1.0f32 / (n_actions as f32);
    let mut q = vec![0.0f32; batch * n_actions];
    for b in 0..batch {
        let v = values[b];
        let a_row = &advantages[b * n_actions..(b + 1) * n_actions];
        let mean_a = a_row.iter().copied().sum::<f32>() * inv_k;
        let q_row = &mut q[b * n_actions..(b + 1) * n_actions];
        for (dst, &a) in q_row.iter_mut().zip(a_row.iter()) {
            *dst = v + (a - mean_a);
        }
    }
    q
}

// =========================================================================
// Policy Distribution Math Helpers (pure Rust, numerically stable) (＾▽＾)
// =========================================================================

/// Numerically stable row-wise softmax over `[batch, n_actions]` logits.
pub fn softmax_batch(logits: &[f32], batch: usize, n_actions: usize) -> Vec<f32> {
    if batch == 0 || n_actions == 0 {
        return Vec::new();
    }
    let total = batch * n_actions;
    let mut out = vec![0.0f32; total];
    for b in 0..batch {
        let start = b * n_actions;
        let end = (start + n_actions).min(logits.len());
        if start >= end {
            break;
        }
        let row = &logits[start..end];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f64;
        for (j, &v) in row.iter().enumerate() {
            let e = ((v - max_v) as f64).exp();
            out[start + j] = e as f32;
            sum += e;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for j in 0..row.len() {
            out[start + j] = ((out[start + j] as f64) * inv_sum) as f32;
        }
    }
    out
}

/// Numerically stable row-wise log-softmax over `[batch, n_actions]` logits.
pub fn log_softmax_batch(logits: &[f32], batch: usize, n_actions: usize) -> Vec<f32> {
    if batch == 0 || n_actions == 0 {
        return Vec::new();
    }
    let total = batch * n_actions;
    let mut out = vec![0.0f32; total];
    for b in 0..batch {
        let start = b * n_actions;
        let end = (start + n_actions).min(logits.len());
        if start >= end {
            break;
        }
        let row = &logits[start..end];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_exp: f64 = row.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
        let lse = max_v + sum_exp.max(1e-300).ln();
        for (j, &v) in row.iter().enumerate() {
            out[start + j] = ((v as f64) - lse) as f32;
        }
    }
    out
}

/// Categorical Shannon entropy `H(p) = -sum_a p_a log(p_a)` for each row in `[batch, n_actions]`.
pub fn categorical_entropy(
    probs: &[f32],
    log_probs: &[f32],
    batch: usize,
    n_actions: usize,
) -> Vec<f32> {
    if batch == 0 || n_actions == 0 {
        return Vec::new();
    }
    let mut ent = vec![0.0f32; batch];
    for (b, slot) in ent.iter_mut().enumerate() {
        let start = b * n_actions;
        let end = (start + n_actions).min(probs.len()).min(log_probs.len());
        if start >= end {
            break;
        }
        let mut h = 0.0f64;
        for i in start..end {
            let p = probs[i] as f64;
            if p > 0.0 {
                h -= p * (log_probs[i] as f64);
            }
        }
        *slot = h as f32;
    }
    ent
}

/// Samples a discrete action index from a probability vector `probs_row`.
pub fn sample_categorical(probs_row: &[f32], rng: &mut FastRng) -> usize {
    if probs_row.is_empty() {
        return 0;
    }
    let u = rng.next_f32();
    let mut cdf = 0.0f32;
    for (idx, &p) in probs_row.iter().enumerate() {
        cdf += p.max(0.0);
        if u < cdf {
            return idx;
        }
    }
    probs_row.len() - 1
}

/// Diagonal Gaussian log-probability summed across `act_dim` for each row in `batch`.
///
/// Accepts either per-sample `log_stds` of length `batch * act_dim` (e.g. SAC) or shared
/// state-independent `log_stds` of length `act_dim` (e.g. PPO).
pub fn gaussian_log_prob(
    actions: &[f32],
    means: &[f32],
    log_stds: &[f32],
    batch: usize,
    act_dim: usize,
) -> Vec<f32> {
    if batch == 0 || act_dim == 0 {
        return Vec::new();
    }
    let shared_std = log_stds.len() == act_dim;
    let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut out = vec![0.0f32; batch];

    for (b, slot) in out.iter_mut().enumerate() {
        let base = b * act_dim;
        let mut lp = 0.0f64;
        for d in 0..act_dim {
            let idx = base + d;
            if idx >= actions.len() || idx >= means.len() {
                break;
            }
            let ls_idx = if shared_std { d } else { idx };
            if ls_idx >= log_stds.len() {
                break;
            }
            let ls = log_stds[ls_idx] as f64;
            let std = ls.exp().max(1e-30);
            let z = ((actions[idx] as f64) - (means[idx] as f64)) / std;
            lp += -0.5 * z * z - ls - half_log_2pi;
        }
        *slot = lp as f32;
    }
    out
}

/// Differential entropy of a diagonal Gaussian (`sum_d [0.5 * ln(2 * pi * e) + log_std_d]`).
///
/// If `log_stds` contains multiple rows (`batch * act_dim`), returns the mean entropy across the batch.
pub fn gaussian_entropy(log_stds: &[f32], act_dim: usize) -> f32 {
    if act_dim == 0 || log_stds.is_empty() {
        return 0.0;
    }
    let half_log_2pi_e = 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln();
    let n_rows = (log_stds.len() / act_dim).max(1);
    let count = (n_rows * act_dim).min(log_stds.len());
    let mut sum = 0.0f64;
    for &ls in &log_stds[..count] {
        sum += half_log_2pi_e + (ls as f64);
    }
    (sum / (n_rows as f64)) as f32
}

/// Samples a continuous action `a = mean + exp(log_std) * eps` where `eps ~ N(0, I)`.
pub fn sample_gaussian(mean_row: &[f32], log_std_row: &[f32], rng: &mut FastRng) -> Vec<f32> {
    let dim = mean_row.len().min(log_std_row.len());
    let mut out = Vec::with_capacity(dim);
    let mut i = 0;
    while i < dim {
        let (z0, z1) = rng.next_normal_pair();
        out.push(mean_row[i] + log_std_row[i].exp() * z0);
        if i + 1 < dim {
            out.push(mean_row[i + 1] + log_std_row[i + 1].exp() * z1);
        }
        i += 2;
    }
    out
}

/// Reparameterized tanh-squashed Gaussian sample for SAC.
///
/// Returns `(squashed_tanh, raw_u, eps, log_prob)` where:
/// `u = mean + exp(log_std) * eps`, `y = tanh(u)`, and
/// `log_prob = sum_d [ log N(u_d | mean_d, std_d^2) - log(1 - tanh(u_d)^2 + 1e-6) ]`.
pub fn sample_squashed_gaussian(
    mean_row: &[f32],
    log_std_row: &[f32],
    rng: &mut FastRng,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32) {
    let dim = mean_row.len().min(log_std_row.len());
    let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();

    let mut squashed = Vec::with_capacity(dim);
    let mut raw_u = Vec::with_capacity(dim);
    let mut eps_vec = Vec::with_capacity(dim);
    let mut log_prob = 0.0f64;

    let mut i = 0;
    while i < dim {
        let (z0, z1) = rng.next_normal_pair();
        let pair = [z0, z1];
        for (offset, &e) in pair.iter().enumerate() {
            let d = i + offset;
            if d >= dim {
                break;
            }
            let mean = mean_row[d] as f64;
            let ls = log_std_row[d] as f64;
            let std = ls.exp();
            let e_f = e as f64;
            let u = mean + std * e_f;
            let y = u.tanh();
            let lp_gauss = -0.5 * e_f * e_f - ls - half_log_2pi;
            let jacobian = (1.0 - y * y + SQUASHED_JACOBIAN_EPS).ln();
            log_prob += lp_gauss - jacobian;

            squashed.push(y as f32);
            raw_u.push(u as f32);
            eps_vec.push(e);
        }
        i += 2;
    }

    (squashed, raw_u, eps_vec, log_prob as f32)
}

/// Affinely scales a `[-1, 1]` squashed action into `[low, high]`.
pub fn scale_action(squashed: &[f32], low: &[f32], high: &[f32]) -> Vec<f32> {
    let dim = squashed.len().min(low.len()).min(high.len());
    let mut out = Vec::with_capacity(dim);
    for i in 0..dim {
        let half = 0.5 * (high[i] - low[i]);
        let mid = 0.5 * (high[i] + low[i]);
        out.push(mid + half * squashed[i]);
    }
    out
}

/// Inverse of `scale_action`: maps an environment action in `[low, high]` back to `[-1, 1]`.
pub fn unscale_action(action: &[f32], low: &[f32], high: &[f32]) -> Vec<f32> {
    let dim = action.len().min(low.len()).min(high.len());
    let mut out = Vec::with_capacity(dim);
    for i in 0..dim {
        let half = 0.5 * (high[i] - low[i]);
        let mid = 0.5 * (high[i] + low[i]);
        if half.abs() < 1e-12 {
            out.push(0.0);
        } else {
            out.push((action[i] - mid) / half);
        }
    }
    out
}

// =========================================================================
// Internal Helpers
// =========================================================================

fn validate_max_grad_norm(max_grad_norm: Option<f32>) -> OchreResult<f32> {
    match max_grad_norm {
        None => Ok(0.0),
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(OchreError::InvalidParameter(format!(
                    "max_grad_norm={v} must be finite and > 0 ( >_< )"
                )));
            }
            Ok(v)
        }
    }
}

fn validate_tau(tau: f32) -> OchreResult<()> {
    if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
        return Err(OchreError::InvalidParameter(format!(
            "Polyak soft-update tau={tau} must be in [0.0, 1.0] ( >_< )"
        )));
    }
    Ok(())
}

fn copy_linear(dst: &mut Linear, src: &Linear) -> OchreResult<()> {
    if dst.weight.data.len() != src.weight.data.len() {
        return Err(OchreError::DimensionMismatch {
            expected_rows: dst.out_features,
            expected_cols: dst.in_features,
            actual_rows: src.out_features,
            actual_cols: src.in_features,
        });
    }
    dst.weight.data.copy_from_slice(&src.weight.data);
    match (&mut dst.bias, &src.bias) {
        (Some(db), Some(sb)) => {
            if db.data.len() != sb.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: db.data.len(),
                    actual_rows: 1,
                    actual_cols: sb.data.len(),
                });
            }
            db.data.copy_from_slice(&sb.data);
        }
        (None, None) => {}
        _ => {
            return Err(OchreError::InvalidParameter(
                "Linear bias presence mismatch during copy_from ( >_< )".to_string(),
            ));
        }
    }
    Ok(())
}

fn soft_update_linear(dst: &mut Linear, src: &Linear, tau: f32) -> OchreResult<()> {
    if dst.weight.data.len() != src.weight.data.len() {
        return Err(OchreError::DimensionMismatch {
            expected_rows: dst.out_features,
            expected_cols: dst.in_features,
            actual_rows: src.out_features,
            actual_cols: src.in_features,
        });
    }
    let one_minus_tau = 1.0 - tau;
    for (d, &s) in dst.weight.data.iter_mut().zip(src.weight.data.iter()) {
        *d = one_minus_tau * (*d) + tau * s;
    }
    match (&mut dst.bias, &src.bias) {
        (Some(db), Some(sb)) => {
            if db.data.len() != sb.data.len() {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: 1,
                    expected_cols: db.data.len(),
                    actual_rows: 1,
                    actual_cols: sb.data.len(),
                });
            }
            for (d, &s) in db.data.iter_mut().zip(sb.data.iter()) {
                *d = one_minus_tau * (*d) + tau * s;
            }
        }
        (None, None) => {}
        _ => {
            return Err(OchreError::InvalidParameter(
                "Linear bias presence mismatch during soft_update_from ( >_< )".to_string(),
            ));
        }
    }
    Ok(())
}

fn write_linear_dit(buf: &mut Vec<u8>, layer: &Linear) {
    write_usize(buf, layer.in_features);
    write_usize(buf, layer.out_features);
    write_f32_vec(buf, &layer.weight.data);
    match &layer.bias {
        Some(b) => {
            write_bool(buf, true);
            write_f32_vec(buf, &b.data);
        }
        None => write_bool(buf, false),
    }
}

fn read_linear_dit(cur: &mut ByteReader<'_>, device: &DeviceType) -> OchreResult<Linear> {
    let in_features = cur.read_usize()?;
    let out_features = cur.read_usize()?;
    let w_data = cur.read_f32_vec()?;
    let has_bias = cur.read_bool()?;
    let bias = if has_bias {
        let b_data = cur.read_f32_vec()?;
        Some(Tensor::new(
            b_data,
            vec![out_features],
            DType::F32,
            device.clone(),
            true,
        )?)
    } else {
        None
    };
    let weight = Tensor::new(
        w_data,
        vec![out_features, in_features],
        DType::F32,
        device.clone(),
        true,
    )?;
    Linear::from_weights(weight, bias)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_obs_normalizer_welford_accuracy_and_dit_roundtrip() {
        let mut norm = ObsNormalizer::new(3, 5.0, 1e-8).unwrap();
        assert!(norm.is_enabled());
        assert_eq!(norm.count(), 0);

        let samples = [
            [1.0f32, 10.0, -4.0],
            [2.0, 20.0, -2.0],
            [3.0, 30.0, 0.0],
            [4.0, 40.0, 2.0],
            [5.0, 50.0, 4.0],
        ];
        // Update first two individually and last three as a batch.
        norm.update(&samples[0]).unwrap();
        norm.update(&samples[1]).unwrap();
        let flat_rest: Vec<f32> = samples[2..].iter().flatten().copied().collect();
        norm.update_batch(&flat_rest, 3).unwrap();

        assert_eq!(norm.count(), 5);
        // Exact means: [3.0, 30.0, 0.0]; population variances: [2.0, 200.0, 8.0]
        assert!((norm.mean()[0] - 3.0).abs() < 1e-12);
        assert!((norm.mean()[1] - 30.0).abs() < 1e-12);
        assert!((norm.mean()[2] - 0.0).abs() < 1e-12);
        assert!((norm.var()[0] - 2.0).abs() < 1e-12);
        assert!((norm.var()[1] - 200.0).abs() < 1e-12);
        assert!((norm.var()[2] - 8.0).abs() < 1e-12);

        // Normalize mean vector -> zeros; extreme outlier clips to [-5, 5].
        let n_mid = norm.normalize(&[3.0, 30.0, 0.0]);
        for v in n_mid {
            assert!(v.abs() < 1e-6);
        }
        let n_clip = norm.normalize(&[1000.0, -1000.0, 0.0]);
        assert!((n_clip[0] - 5.0).abs() < 1e-6);
        assert!((n_clip[1] + 5.0).abs() < 1e-6);

        // Batch normalization matches single normalization.
        let batch_in = [1.0f32, 10.0, -4.0, 5.0, 50.0, 4.0];
        let batch_out = norm.normalize_batch(&batch_in, 2);
        let row0 = norm.normalize(&batch_in[..3]);
        let row1 = norm.normalize(&batch_in[3..]);
        for (a, b) in batch_out[..3].iter().zip(row0.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in batch_out[3..].iter().zip(row1.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // .dit roundtrip
        let mut buf = Vec::new();
        norm.write_dit(&mut buf);
        let mut cur = ByteReader::new(&buf);
        let loaded = ObsNormalizer::read_dit(&mut cur).unwrap();
        assert_eq!(loaded.is_enabled(), norm.is_enabled());
        assert_eq!(loaded.count(), norm.count());
        assert_eq!(loaded.mean(), norm.mean());
        assert_eq!(loaded.var(), norm.var());

        // Disabled normalizer is strict identity.
        let off = ObsNormalizer::disabled(3);
        assert!(!off.is_enabled());
        assert_eq!(off.normalize(&[42.0, -7.0, 3.5]), vec![42.0, -7.0, 3.5]);
    }

    #[test]
    fn test_rl_mlp_finite_difference_gradients_and_soft_update() {
        let mut mlp = RlMlp::new(3, &[5, 4], 2, Activation::Tanh, 123, DeviceType::Cpu).unwrap();
        let x = vec![0.4f32, -0.7, 1.2, -0.3, 0.8, -0.5];
        let batch = 2;
        let target = [0.5f32, -0.2, -0.4, 0.9];

        let eval_loss = |net: &RlMlp, inp: &[f32]| -> f32 {
            let y = net.forward_no_grad(inp, batch).unwrap();
            y.iter()
                .zip(target.iter())
                .map(|(&a, &b)| 0.5 * (a - b) * (a - b))
                .sum()
        };

        let cache = mlp.forward_batch(&x, batch).unwrap();
        let d_out: Vec<f32> = cache
            .output
            .iter()
            .zip(target.iter())
            .map(|(&y, &t)| y - t)
            .collect();
        let grads = mlp.backward_batch(&cache, &d_out).unwrap();

        let eps = 1e-3f32;
        // Check input gradient dx
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&mlp, &xp) - eval_loss(&mlp, &xm)) / (2.0 * eps);
            assert!(
                (grads.dx[i] - num).abs() < 2e-3,
                "dx[{i}]: analytical={}, numerical={num}",
                grads.dx[i]
            );
        }

        // Check every layer weight and bias gradient
        for l in 0..mlp.layers.len() {
            for j in 0..mlp.layers[l].weight.data.len() {
                let orig = mlp.layers[l].weight.data[j];
                mlp.layers[l].weight.data[j] = orig + eps;
                let lp = eval_loss(&mlp, &x);
                mlp.layers[l].weight.data[j] = orig - eps;
                let lm = eval_loss(&mlp, &x);
                mlp.layers[l].weight.data[j] = orig;
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (grads.d_weights[l][j] - num).abs() < 2e-3,
                    "layer {l} dw[{j}]: analytical={}, numerical={num}",
                    grads.d_weights[l][j]
                );
            }
            let b_len = mlp.layers[l].bias.as_ref().unwrap().data.len();
            for j in 0..b_len {
                let orig = mlp.layers[l].bias.as_ref().unwrap().data[j];
                mlp.layers[l].bias.as_mut().unwrap().data[j] = orig + eps;
                let lp = eval_loss(&mlp, &x);
                mlp.layers[l].bias.as_mut().unwrap().data[j] = orig - eps;
                let lm = eval_loss(&mlp, &x);
                mlp.layers[l].bias.as_mut().unwrap().data[j] = orig;
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (grads.d_biases[l][j] - num).abs() < 2e-3,
                    "layer {l} db[{j}]: analytical={}, numerical={num}",
                    grads.d_biases[l][j]
                );
            }
        }

        // Verify Adam reduces loss
        let initial_loss = eval_loss(&mlp, &x);
        let mut opt = Adam::with_lr(1e-2, 0.0).unwrap();
        for _ in 0..20 {
            let c = mlp.forward_batch(&x, batch).unwrap();
            let g_out: Vec<f32> = c
                .output
                .iter()
                .zip(target.iter())
                .map(|(&y, &t)| y - t)
                .collect();
            let g = mlp.backward_batch(&c, &g_out).unwrap();
            let norm = mlp.apply_adam(&mut opt, &g, Some(1.0)).unwrap();
            assert!(norm.is_finite() && norm >= 0.0);
        }
        assert!(eval_loss(&mlp, &x) < initial_loss * 0.5);

        // Verify Polyak soft update and .dit roundtrip
        let mut target_net =
            RlMlp::new(3, &[5, 4], 2, Activation::Tanh, 999, DeviceType::Cpu).unwrap();
        let w_before = target_net.layers[0].weight.data[0];
        let w_src = mlp.layers[0].weight.data[0];
        let tau = 0.25f32;
        target_net.soft_update_from(&mlp, tau).unwrap();
        let expected_w = (1.0 - tau) * w_before + tau * w_src;
        assert!((target_net.layers[0].weight.data[0] - expected_w).abs() < 1e-6);

        let mut buf = Vec::new();
        target_net.write_dit(&mut buf);
        let mut cur = ByteReader::new(&buf);
        let loaded = RlMlp::read_dit(&mut cur, DeviceType::Cpu).unwrap();
        let y_orig = target_net.forward_no_grad(&x, batch).unwrap();
        let y_load = loaded.forward_no_grad(&x, batch).unwrap();
        for (a, b) in y_orig.iter().zip(y_load.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_dueling_qnet_finite_difference_gradients_and_dit_roundtrip() {
        let mut net =
            DuelingQNet::new(3, &[6, 4], 4, Activation::Tanh, 321, DeviceType::Cpu).unwrap();
        let x = vec![0.2f32, -0.6, 0.9, -0.8, 0.4, 0.1];
        let batch = 2;
        let target = [1.0f32, -0.5, 0.2, 0.8, -0.3, 0.6, 0.1, -0.9];

        let eval_loss = |qnet: &DuelingQNet, inp: &[f32]| -> f32 {
            let q = qnet.forward_no_grad(inp, batch).unwrap();
            q.iter()
                .zip(target.iter())
                .map(|(&a, &b)| 0.5 * (a - b) * (a - b))
                .sum()
        };

        let cache = net.forward_batch(&x, batch).unwrap();
        let d_out: Vec<f32> = cache
            .output
            .iter()
            .zip(target.iter())
            .map(|(&y, &t)| y - t)
            .collect();
        let grads = net.backward_batch(&cache, &d_out).unwrap();

        let eps = 1e-3f32;
        // Check input gradient dx
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = (eval_loss(&net, &xp) - eval_loss(&net, &xm)) / (2.0 * eps);
            assert!(
                (grads.dx[i] - num).abs() < 2e-3,
                "dueling dx[{i}]: analytical={}, numerical={num}",
                grads.dx[i]
            );
        }

        // Check value head gradients
        for j in 0..net.value_head.weight.data.len() {
            let orig = net.value_head.weight.data[j];
            net.value_head.weight.data[j] = orig + eps;
            let lp = eval_loss(&net, &x);
            net.value_head.weight.data[j] = orig - eps;
            let lm = eval_loss(&net, &x);
            net.value_head.weight.data[j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((grads.d_value_weight[j] - num).abs() < 2e-3);
        }
        {
            let orig = net.value_head.bias.as_ref().unwrap().data[0];
            net.value_head.bias.as_mut().unwrap().data[0] = orig + eps;
            let lp = eval_loss(&net, &x);
            net.value_head.bias.as_mut().unwrap().data[0] = orig - eps;
            let lm = eval_loss(&net, &x);
            net.value_head.bias.as_mut().unwrap().data[0] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((grads.d_value_bias[0] - num).abs() < 2e-3);
        }

        // Check advantage head gradients (exercises mean-subtraction Jacobian!)
        for j in 0..net.adv_head.weight.data.len() {
            let orig = net.adv_head.weight.data[j];
            net.adv_head.weight.data[j] = orig + eps;
            let lp = eval_loss(&net, &x);
            net.adv_head.weight.data[j] = orig - eps;
            let lm = eval_loss(&net, &x);
            net.adv_head.weight.data[j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (grads.d_adv_weight[j] - num).abs() < 2e-3,
                "adv dw[{j}]: analytical={}, numerical={num}",
                grads.d_adv_weight[j]
            );
        }
        for j in 0..net.adv_head.bias.as_ref().unwrap().data.len() {
            let orig = net.adv_head.bias.as_ref().unwrap().data[j];
            net.adv_head.bias.as_mut().unwrap().data[j] = orig + eps;
            let lp = eval_loss(&net, &x);
            net.adv_head.bias.as_mut().unwrap().data[j] = orig - eps;
            let lm = eval_loss(&net, &x);
            net.adv_head.bias.as_mut().unwrap().data[j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (grads.d_adv_bias[j] - num).abs() < 2e-3,
                "adv db[{j}]: analytical={}, numerical={num}",
                grads.d_adv_bias[j]
            );
        }

        // Check trunk first-layer weight gradients
        for j in 0..net.trunk.layers[0].weight.data.len() {
            let orig = net.trunk.layers[0].weight.data[j];
            net.trunk.layers[0].weight.data[j] = orig + eps;
            let lp = eval_loss(&net, &x);
            net.trunk.layers[0].weight.data[j] = orig - eps;
            let lm = eval_loss(&net, &x);
            net.trunk.layers[0].weight.data[j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((grads.trunk.d_weights[0][j] - num).abs() < 2e-3);
        }

        // Adam step & .dit roundtrip
        let loss_before = eval_loss(&net, &x);
        let mut opt = Adam::with_lr(1e-2, 0.0).unwrap();
        for _ in 0..15 {
            let c = net.forward_batch(&x, batch).unwrap();
            let g_out: Vec<f32> = c
                .output
                .iter()
                .zip(target.iter())
                .map(|(&y, &t)| y - t)
                .collect();
            let g = net.backward_batch(&c, &g_out).unwrap();
            net.apply_adam(&mut opt, &g, Some(1.0)).unwrap();
        }
        assert!(eval_loss(&net, &x) < loss_before * 0.5);

        let mut buf = Vec::new();
        net.write_dit(&mut buf);
        let mut cur = ByteReader::new(&buf);
        let loaded = DuelingQNet::read_dit(&mut cur, DeviceType::Cpu).unwrap();
        let q_orig = net.forward_no_grad(&x, batch).unwrap();
        let q_load = loaded.forward_no_grad(&x, batch).unwrap();
        for (a, b) in q_orig.iter().zip(q_load.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Verify Polyak soft update and hard copy on DuelingQNet
        let mut target_q =
            DuelingQNet::new(3, &[6, 4], 4, Activation::Tanh, 888, DeviceType::Cpu).unwrap();
        let w_before = target_q.adv_head.weight.data[0];
        let w_src = net.adv_head.weight.data[0];
        target_q.soft_update_from(&net, 0.2).unwrap();
        assert!((target_q.adv_head.weight.data[0] - (0.8 * w_before + 0.2 * w_src)).abs() < 1e-6);
        target_q.copy_from(&net).unwrap();
        assert_eq!(target_q.forward_no_grad(&x, batch).unwrap(), q_orig);
    }

    #[test]
    fn test_rl_mlp_relu_and_zero_hidden_layer() {
        let mlp = RlMlp::new(3, &[4], 2, Activation::Relu, 55, DeviceType::Cpu).unwrap();
        let x = [0.5f32, -0.3, 0.9];
        let cache = mlp.forward_batch(&x, 1).unwrap();
        let y = mlp.forward_no_grad(&x, 1).unwrap();
        assert_eq!(cache.output, y);
        let grads = mlp.backward_batch(&cache, &[1.0, -1.0]).unwrap();
        assert_eq!(grads.dx.len(), 3);

        // Zero hidden layers -> single linear projection
        let lin = RlMlp::new(3, &[], 2, Activation::Relu, 77, DeviceType::Cpu).unwrap();
        assert_eq!(lin.layers().len(), 1);
        let c = lin.forward_batch(&x, 1).unwrap();
        let g = lin.backward_batch(&c, &[0.5, -0.5]).unwrap();
        assert_eq!(g.d_weights.len(), 1);
        assert_eq!(g.d_biases.len(), 1);
    }

    #[test]
    fn test_policy_distribution_helpers_and_squashed_gaussian() {
        // Softmax / log-softmax stability on large logits
        let logits = [1000.0f32, 1000.0, 1000.0, 0.0, 10.0, -10.0];
        let probs = softmax_batch(&logits, 2, 3);
        let log_probs = log_softmax_batch(&logits, 2, 3);
        for j in 0..3 {
            assert!((probs[j] - 1.0 / 3.0).abs() < 1e-5);
            assert!((log_probs[j] - (1.0f32 / 3.0).ln()).abs() < 1e-5);
        }
        let ent = categorical_entropy(&probs, &log_probs, 2, 3);
        assert!((ent[0] - (3.0f32).ln()).abs() < 1e-5);
        assert!(ent[1] >= 0.0 && ent[1] < 0.01);

        // Categorical sampling distribution
        let mut rng = FastRng::new(77);
        let p_row = [0.1f32, 0.7, 0.2];
        let mut hist = [0usize; 3];
        for _ in 0..2000 {
            hist[sample_categorical(&p_row, &mut rng)] += 1;
        }
        assert!(hist[1] > hist[2] && hist[2] > hist[0]);

        // Gaussian log-prob & entropy exact check
        let lp = gaussian_log_prob(&[0.5, -0.5], &[0.5, -0.5], &[0.0, 0.0], 1, 2);
        let expected_lp = -((2.0 * std::f32::consts::PI).ln());
        assert!((lp[0] - expected_lp).abs() < 1e-5);
        let g_ent = gaussian_entropy(&[0.0, 0.0], 2);
        let expected_ent = (2.0 * std::f32::consts::PI * std::f32::consts::E).ln();
        assert!((g_ent - expected_ent).abs() < 1e-5);

        // Squashed Gaussian log-prob exact consistency check
        let mean = [0.25f32, -0.4];
        let log_std = [-0.5f32, 0.1];
        let (squashed, raw_u, eps, lp_sq) = sample_squashed_gaussian(&mean, &log_std, &mut rng);
        assert_eq!(squashed.len(), 2);
        assert_eq!(raw_u.len(), 2);
        assert_eq!(eps.len(), 2);
        for d in 0..2 {
            assert!(squashed[d] > -1.0 && squashed[d] < 1.0);
            let recon_u = mean[d] + log_std[d].exp() * eps[d];
            assert!((raw_u[d] - recon_u).abs() < 1e-5);
            assert!((squashed[d] - raw_u[d].tanh()).abs() < 1e-5);
        }
        let lp_gauss = gaussian_log_prob(&raw_u, &mean, &log_std, 1, 2)[0];
        let jac: f32 = squashed.iter().map(|&y| (1.0 - y * y + 1e-6).ln()).sum();
        assert!((lp_sq - (lp_gauss - jac)).abs() < 1e-4);

        // Action scaling roundtrip
        let low = [-2.0f32, 0.0];
        let high = [2.0f32, 10.0];
        let scaled = scale_action(&squashed, &low, &high);
        let unscaled = unscale_action(&scaled, &low, &high);
        for d in 0..2 {
            assert!(scaled[d] >= low[d] && scaled[d] <= high[d]);
            assert!((unscaled[d] - squashed[d]).abs() < 1e-5);
        }
    }
}
