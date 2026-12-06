// OchreML Policy Gradient Deep Reinforcement Learning Module (*≧ω≦*)
// Implements REINFORCE (TAG 119), A2C (TAG 120), and PPO (TAG 121)
// supporting both discrete and continuous action spaces, GAE via RolloutBuffer,
// Welford ObsNormalizer, analytical gradients, zero-GIL RustEnv training, and .dit persistence.

use crate::device::DeviceType;
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_f32, write_f32_vec, write_header,
    write_usize, write_usize_vec,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::optim::{Adam, clip_grad_norm_};
use crate::nn::tensor::FastRng;
use crate::rl::buffers::RolloutBuffer;
use crate::rl::envs::RustEnv;
use crate::rl::networks::{
    Activation, MlpCache, ObsNormalizer, RlMlp, categorical_entropy, gaussian_entropy,
    gaussian_log_prob, log_softmax_batch, sample_categorical, sample_gaussian, softmax_batch,
};
use crate::rl::{TAG_RL_A2C, TAG_RL_PPO, TAG_RL_REINFORCE};

const DEFAULT_HIDDEN_SIZES: [usize; 2] = [64, 64];
const OBS_NORM_CLIP: f32 = 10.0;
const OBS_NORM_EPS: f32 = 1e-8;
const LOG_STD_MIN: f32 = -5.0;
const LOG_STD_MAX: f32 = 2.0;

// ============================================================================
// Internal Serialization & Math Helpers
// ============================================================================

#[inline]
fn argmax_f32(values: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

#[inline]
fn write_opt_f32(buf: &mut Vec<u8>, v: Option<f32>) {
    match v {
        Some(val) => {
            write_bool(buf, true);
            write_f32(buf, val);
        }
        None => write_bool(buf, false),
    }
}

fn read_opt_f32(cur: &mut ByteReader<'_>) -> OchreResult<Option<f32>> {
    if cur.read_bool()? {
        Ok(Some(cur.read_f32()?))
    } else {
        Ok(None)
    }
}

fn write_opt_f32_vec(buf: &mut Vec<u8>, v: &Option<Vec<f32>>) {
    match v {
        Some(vec) => {
            write_bool(buf, true);
            write_f32_vec(buf, vec);
        }
        None => write_bool(buf, false),
    }
}

fn read_opt_f32_vec(cur: &mut ByteReader<'_>) -> OchreResult<Option<Vec<f32>>> {
    if cur.read_bool()? {
        Ok(Some(cur.read_f32_vec()?))
    } else {
        Ok(None)
    }
}

fn read_u64(cur: &mut ByteReader<'_>) -> OchreResult<u64> {
    let bytes = cur.read_exact(8)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Ok(u64::from_le_bytes(arr))
}

#[allow(clippy::too_many_arguments)]
fn validate_common_policy_params(
    algo: &str,
    obs_dim: usize,
    act_dim: usize,
    is_discrete: bool,
    hidden_sizes: &[usize],
    lr: f32,
    gamma: f32,
    ent_coef: f32,
    max_grad_norm: Option<f32>,
    action_low: &Option<Vec<f32>>,
    action_high: &Option<Vec<f32>>,
) -> OchreResult<()> {
    if obs_dim == 0 || act_dim == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} requires obs_dim >= 1 and act_dim >= 1 ( >_< )"
        )));
    }
    if hidden_sizes.contains(&0) {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} hidden_sizes entries must all be >= 1 ( >_< )"
        )));
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} lr ({lr}) must be finite and > 0 ( >_< )"
        )));
    }
    if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} gamma ({gamma}) must be finite and in [0.0, 1.0] ( >_< )"
        )));
    }
    if !ent_coef.is_finite() || ent_coef < 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} ent_coef ({ent_coef}) must be finite and >= 0 ( >_< )"
        )));
    }
    if let Some(norm) = max_grad_norm
        && (!norm.is_finite() || norm <= 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} max_grad_norm ({norm}) must be finite and > 0 ( >_< )"
        )));
    }
    match (action_low, action_high) {
        (Some(_), None) | (None, Some(_)) => {
            return Err(OchreError::InvalidParameter(format!(
                "{algo} action_low and action_high must either both be Some or both be None ( >_< )"
            )));
        }
        (Some(low), Some(high)) => {
            if !is_discrete {
                if low.len() != act_dim || high.len() != act_dim {
                    return Err(OchreError::InvalidParameter(format!(
                        "{algo} action bounds lengths ({}, {}) must match act_dim={act_dim} ( >_< )",
                        low.len(),
                        high.len()
                    )));
                }
                for d in 0..act_dim {
                    if !low[d].is_finite() || !high[d].is_finite() || low[d] >= high[d] {
                        return Err(OchreError::InvalidParameter(format!(
                            "{algo} action bounds at dim {d} ([{}, {}]) must be finite with low < high ( >_< )",
                            low[d], high[d]
                        )));
                    }
                }
            }
        }
        (None, None) => {}
    }
    Ok(())
}

// ============================================================================
// Shared PolicyCore (Discrete Categorical & Continuous Diagonal Gaussian) (＾▽＾)
// ============================================================================

struct PolicyEval {
    batch: usize,
    cache: MlpCache,
    log_probs: Vec<f32>,
    probs: Vec<f32>,
    all_log_probs: Vec<f32>,
    entropies: Vec<f32>,
    mean_entropy: f32,
}

#[derive(Clone, Debug)]
struct PolicyCore {
    obs_dim: usize,
    act_dim: usize,
    is_discrete: bool,
    hidden_sizes: Vec<usize>,
    lr: f32,
    max_grad_norm: Option<f32>,
    normalize_obs: bool,
    action_low: Option<Vec<f32>>,
    action_high: Option<Vec<f32>>,
    device: DeviceType,
    actor: RlMlp,
    log_std: Vec<f32>,
    actor_opt: Adam,
    obs_norm: ObsNormalizer,
    rng: FastRng,
}

impl PolicyCore {
    #[allow(clippy::too_many_arguments)]
    fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Vec<usize>,
        lr: f32,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let mut rng = FastRng::new(seed);
        let actor_seed = rng.next_u64();

        let actor = RlMlp::new(
            obs_dim,
            &hidden_sizes,
            act_dim,
            Activation::Tanh,
            actor_seed,
            device.clone(),
        )?;
        let log_std = if is_discrete {
            Vec::new()
        } else {
            vec![0.0f32; act_dim]
        };
        let actor_opt = Adam::with_lr(lr, 0.0)?;
        let obs_norm = if normalize_obs {
            ObsNormalizer::new(obs_dim, OBS_NORM_CLIP, OBS_NORM_EPS)?
        } else {
            ObsNormalizer::disabled(obs_dim)
        };

        let (action_low, action_high) = if is_discrete {
            (None, None)
        } else {
            (action_low, action_high)
        };

        Ok(Self {
            obs_dim,
            act_dim,
            is_discrete,
            hidden_sizes,
            lr,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            device,
            actor,
            log_std,
            actor_opt,
            obs_norm,
            rng,
        })
    }

    #[inline]
    fn stored_act_dim(&self) -> usize {
        if self.is_discrete { 1 } else { self.act_dim }
    }

    fn validate_obs(&self, obs: &[f32]) -> OchreResult<()> {
        if obs.len() != self.obs_dim {
            return Err(OchreError::FeatureCountMismatch {
                features: obs.len(),
                expected: self.obs_dim,
            });
        }
        Ok(())
    }

    fn validate_action(&self, algo: &str, action: &[f32]) -> OchreResult<()> {
        let expected = self.stored_act_dim();
        if action.len() != expected {
            return Err(OchreError::InvalidParameter(format!(
                "{algo} action length {} does not match expected stored_act_dim={expected} ( >_< )",
                action.len()
            )));
        }
        if self.is_discrete {
            let a = action[0];
            if !a.is_finite() || a < -0.5 || (a.round() as usize) >= self.act_dim {
                return Err(OchreError::InvalidParameter(format!(
                    "{algo} discrete action {a} out of bounds for act_dim={} ( >_< )",
                    self.act_dim
                )));
            }
        } else {
            for (d, &v) in action.iter().enumerate() {
                if !v.is_finite() {
                    return Err(OchreError::InvalidParameter(format!(
                        "{algo} continuous action[{d}]={v} must be finite ( >_< )"
                    )));
                }
            }
        }
        Ok(())
    }

    fn clamp_continuous_inplace(&self, action: &mut [f32]) {
        if let (Some(low), Some(high)) = (&self.action_low, &self.action_high) {
            for ((v, &lo), &hi) in action.iter_mut().zip(low.iter()).zip(high.iter()) {
                *v = v.clamp(lo, hi);
            }
        }
    }

    fn select_action_from_norm(
        &mut self,
        norm_obs: &[f32],
        deterministic: bool,
    ) -> OchreResult<(Vec<f32>, f32)> {
        let raw = self.actor.forward_no_grad(norm_obs, 1)?;
        if self.is_discrete {
            let probs = softmax_batch(&raw, 1, self.act_dim);
            let log_probs = log_softmax_batch(&raw, 1, self.act_dim);
            let act = if deterministic {
                argmax_f32(&raw)
            } else {
                sample_categorical(&probs, &mut self.rng)
            };
            Ok((vec![act as f32], log_probs[act]))
        } else {
            let mut act = if deterministic {
                raw.clone()
            } else {
                sample_gaussian(&raw, &self.log_std, &mut self.rng)
            };
            self.clamp_continuous_inplace(&mut act);
            let lp = gaussian_log_prob(&act, &raw, &self.log_std, 1, self.act_dim)[0];
            Ok((act, lp))
        }
    }

    fn select_action(&mut self, obs: &[f32], deterministic: bool) -> OchreResult<(Vec<f32>, f32)> {
        self.validate_obs(obs)?;
        let norm_obs = self.obs_norm.normalize(obs);
        self.select_action_from_norm(&norm_obs, deterministic)
    }

    fn predict_batch(&self, algo: &str, obs: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        if batch == 0 {
            if obs.is_empty() {
                return Ok(Vec::new());
            }
            return Err(OchreError::DimensionMismatch {
                expected_rows: 0,
                expected_cols: self.obs_dim,
                actual_rows: obs.len(),
                actual_cols: 1,
            });
        }
        let expected = batch.checked_mul(self.obs_dim).ok_or_else(|| {
            OchreError::InvalidParameter(format!(
                "{algo} predict_batch batch * obs_dim overflowed usize ( >_< )"
            ))
        })?;
        if obs.len() != expected {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: self.obs_dim,
                actual_rows: obs.len(),
                actual_cols: 1,
            });
        }

        let norm_obs = self.obs_norm.normalize_batch(obs, batch);
        let raw = self.actor.forward_no_grad(&norm_obs, batch)?;
        if self.is_discrete {
            let mut out = Vec::with_capacity(batch);
            for row in raw.chunks_exact(self.act_dim) {
                out.push(argmax_f32(row) as f32);
            }
            Ok(out)
        } else {
            let mut out = raw;
            if let (Some(low), Some(high)) = (&self.action_low, &self.action_high) {
                for row in out.chunks_exact_mut(self.act_dim) {
                    for ((v, &lo), &hi) in row.iter_mut().zip(low.iter()).zip(high.iter()) {
                        *v = v.clamp(lo, hi);
                    }
                }
            }
            Ok(out)
        }
    }

    fn forward_policy(
        &self,
        norm_obs: &[f32],
        actions: &[f32],
        batch: usize,
    ) -> OchreResult<PolicyEval> {
        let cache = self.actor.forward_batch(norm_obs, batch)?;
        if self.is_discrete {
            let k = self.act_dim;
            let probs = softmax_batch(&cache.output, batch, k);
            let all_log_probs = log_softmax_batch(&cache.output, batch, k);
            let entropies = categorical_entropy(&probs, &all_log_probs, batch, k);
            let mut log_probs = Vec::with_capacity(batch);
            for (b, &a_raw) in actions.iter().enumerate().take(batch) {
                let a = (a_raw.round() as usize).min(k - 1);
                log_probs.push(all_log_probs[b * k + a]);
            }
            let mean_entropy =
                (entropies.iter().map(|&e| e as f64).sum::<f64>() / (batch as f64)) as f32;
            Ok(PolicyEval {
                batch,
                cache,
                log_probs,
                probs,
                all_log_probs,
                entropies,
                mean_entropy,
            })
        } else {
            let log_probs =
                gaussian_log_prob(actions, &cache.output, &self.log_std, batch, self.act_dim);
            let mean_entropy = gaussian_entropy(&self.log_std, self.act_dim);
            Ok(PolicyEval {
                batch,
                cache,
                log_probs,
                probs: Vec::new(),
                all_log_probs: Vec::new(),
                entropies: Vec::new(),
                mean_entropy,
            })
        }
    }

    /// Computes exact analytical actor gradients for `L = mean_b(coeffs[b] * log_pi_b - ent_coef * H_b)`
    /// and updates actor layers (plus learnable `log_std` for continuous policies) via Adam.
    fn backward_and_step(
        &mut self,
        eval: &PolicyEval,
        actions: &[f32],
        coeffs: &[f32],
        ent_coef: f32,
    ) -> OchreResult<f32> {
        let batch = eval.batch;
        let inv_b = 1.0f32 / (batch as f32);

        if self.is_discrete {
            let k = self.act_dim;
            let mut d_logits = vec![0.0f32; batch * k];
            for b in 0..batch {
                let a = (actions[b].round() as usize).min(k - 1);
                let c_b = coeffs[b];
                let h_b = eval.entropies[b];
                let base = b * k;
                for j in 0..k {
                    let idx = base + j;
                    let p_j = eval.probs[idx];
                    let lp_j = eval.all_log_probs[idx];
                    let indicator = if j == a { 1.0f32 } else { 0.0f32 };
                    // d/dz_j [ c_b * log_pi_a - ent_coef * H ]
                    //   = c_b * (1[j==a] - p_j) + ent_coef * p_j * (log_p_j + H)
                    let g_pg = c_b * (indicator - p_j);
                    let g_ent = if ent_coef != 0.0 && p_j > 0.0 {
                        ent_coef * p_j * (lp_j + h_b)
                    } else {
                        0.0
                    };
                    d_logits[idx] = (g_pg + g_ent) * inv_b;
                }
            }
            let grads = self.actor.backward_batch(&eval.cache, &d_logits)?;
            self.actor
                .apply_adam(&mut self.actor_opt, &grads, self.max_grad_norm)
        } else {
            let d_dim = self.act_dim;
            let mut d_means = vec![0.0f32; batch * d_dim];
            let mut d_log_std = vec![0.0f32; d_dim];
            let inv_std: Vec<f32> = self
                .log_std
                .iter()
                .map(|&ls| (-ls).exp().min(1e15))
                .collect();
            let inv_var: Vec<f32> = inv_std.iter().map(|&is| is * is).collect();

            for (b, &c_b) in coeffs.iter().enumerate().take(batch) {
                let base = b * d_dim;
                for d in 0..d_dim {
                    let idx = base + d;
                    let diff = actions[idx] - eval.cache.output[idx];
                    let z = diff * inv_std[d];
                    // d/dmu [ c_b * log N(a|mu, sigma^2) ] = c_b * (a - mu) / sigma^2
                    d_means[idx] = c_b * diff * inv_var[d] * inv_b;
                    // d/d(log_std) [ c_b * log N - ent_coef * H ] = c_b * (z^2 - 1) - ent_coef
                    d_log_std[d] += (c_b * (z * z - 1.0) - ent_coef) * inv_b;
                }
            }

            let grads = self.actor.backward_batch(&eval.cache, &d_means)?;
            let clip_val = self.max_grad_norm.unwrap_or(0.0);

            let n_layers = self.actor.layers().len();
            let mut owned_grads: Vec<Vec<f32>> = Vec::with_capacity(n_layers * 2 + 1);
            for (l, layer) in self.actor.layers().iter().enumerate() {
                owned_grads.push(grads.d_weights[l].clone());
                if layer.bias.is_some() {
                    owned_grads.push(grads.d_biases[l].clone());
                }
            }
            owned_grads.push(d_log_std);

            let grad_norm = {
                let mut mut_slices: Vec<&mut [f32]> =
                    owned_grads.iter_mut().map(|g| g.as_mut_slice()).collect();
                clip_grad_norm_(&mut mut_slices, clip_val)
            };

            let mut param_slices: Vec<&mut [f32]> = Vec::with_capacity(owned_grads.len());
            for layer in self.actor.layers_mut() {
                param_slices.push(layer.weight.data.as_mut_slice());
                if let Some(ref mut bias) = layer.bias {
                    param_slices.push(bias.data.as_mut_slice());
                }
            }
            param_slices.push(self.log_std.as_mut_slice());
            let grad_refs: Vec<&[f32]> = owned_grads.iter().map(|g| g.as_slice()).collect();
            self.actor_opt.step_slices(&mut param_slices, &grad_refs)?;

            for ls in &mut self.log_std {
                *ls = ls.clamp(LOG_STD_MIN, LOG_STD_MAX);
            }
            Ok(grad_norm)
        }
    }

    fn validate_rust_env<E: RustEnv>(&self, algo: &str, env: &E) -> OchreResult<()> {
        if env.is_discrete() != self.is_discrete {
            return Err(OchreError::InvalidParameter(format!(
                "{algo} is_discrete={} does not match RustEnv is_discrete={} ( >_< )",
                self.is_discrete,
                env.is_discrete()
            )));
        }
        if env.obs_dim() != self.obs_dim || env.act_dim() != self.act_dim {
            return Err(OchreError::InvalidParameter(format!(
                "{algo} dimensions (obs={}, act={}) do not match RustEnv (obs={}, act={}) ( >_< )",
                self.obs_dim,
                self.act_dim,
                env.obs_dim(),
                env.act_dim()
            )));
        }
        Ok(())
    }

    fn step_rust_env<E: RustEnv>(
        &self,
        env: &mut E,
        action: &[f32],
    ) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        if self.is_discrete {
            env.step_discrete(action[0].round() as usize)
        } else {
            env.step_continuous(action)
        }
    }

    fn write_dit(&self, buf: &mut Vec<u8>) {
        write_usize(buf, self.obs_dim);
        write_usize(buf, self.act_dim);
        write_bool(buf, self.is_discrete);
        write_usize_vec(buf, &self.hidden_sizes);
        write_f32(buf, self.lr);
        write_opt_f32(buf, self.max_grad_norm);
        write_bool(buf, self.normalize_obs);
        write_opt_f32_vec(buf, &self.action_low);
        write_opt_f32_vec(buf, &self.action_high);
        write_f32_vec(buf, &self.log_std);
        self.obs_norm.write_dit(buf);
        self.actor.write_dit(buf);
    }

    fn read_dit(cur: &mut ByteReader<'_>, seed: u64, device: DeviceType) -> OchreResult<Self> {
        let obs_dim = cur.read_usize()?;
        let act_dim = cur.read_usize()?;
        let is_discrete = cur.read_bool()?;
        let hidden_sizes = cur.read_usize_vec()?;
        let lr = cur.read_f32()?;
        let max_grad_norm = read_opt_f32(cur)?;
        let normalize_obs = cur.read_bool()?;
        let action_low = read_opt_f32_vec(cur)?;
        let action_high = read_opt_f32_vec(cur)?;
        let log_std = cur.read_f32_vec()?;
        let obs_norm = ObsNormalizer::read_dit(cur)?;
        let actor = RlMlp::read_dit(cur, device.clone())?;

        if obs_dim == 0
            || act_dim == 0
            || !lr.is_finite()
            || lr <= 0.0
            || obs_norm.obs_dim() != obs_dim
            || actor.in_dim() != obs_dim
            || actor.out_dim() != act_dim
        {
            return Err(OchreError::CorruptedDitFile);
        }
        let expected_ls_len = if is_discrete { 0 } else { act_dim };
        if log_std.len() != expected_ls_len {
            return Err(OchreError::CorruptedDitFile);
        }
        let actor_opt = Adam::with_lr(lr, 0.0)?;
        let rng = FastRng::new(seed);

        Ok(Self {
            obs_dim,
            act_dim,
            is_discrete,
            hidden_sizes,
            lr,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            device,
            actor,
            log_std,
            actor_opt,
            obs_norm,
            rng,
        })
    }
}

// ============================================================================
// Shared CriticNet Helper (A2C, PPO, and REINFORCE Value Baseline)
// ============================================================================

#[derive(Clone, Debug)]
struct CriticNet {
    net: RlMlp,
    opt: Adam,
}

impl CriticNet {
    fn new(
        obs_dim: usize,
        hidden_sizes: &[usize],
        lr: f32,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let net = RlMlp::new(obs_dim, hidden_sizes, 1, Activation::Tanh, seed, device)?;
        let opt = Adam::with_lr(lr, 0.0)?;
        Ok(Self { net, opt })
    }

    fn value(&self, norm_obs: &[f32]) -> OchreResult<f32> {
        let out = self.net.forward_no_grad(norm_obs, 1)?;
        Ok(out[0])
    }

    fn update_batch(
        &mut self,
        norm_obs: &[f32],
        returns: &[f32],
        batch: usize,
        vf_coef: f32,
        max_grad_norm: Option<f32>,
    ) -> OchreResult<f32> {
        let cache = self.net.forward_batch(norm_obs, batch)?;
        let inv_b = 1.0f32 / (batch as f32);
        let mut d_out = Vec::with_capacity(batch);
        let mut loss_sum = 0.0f64;

        for (&v, &ret) in cache.output.iter().zip(returns.iter()).take(batch) {
            let err = v - ret;
            loss_sum += 0.5 * (err as f64) * (err as f64);
            d_out.push(vf_coef * err * inv_b);
        }

        let grads = self.net.backward_batch(&cache, &d_out)?;
        self.net.apply_adam(&mut self.opt, &grads, max_grad_norm)?;
        Ok((loss_sum / (batch as f64)) as f32)
    }

    fn write_dit(&self, buf: &mut Vec<u8>) {
        self.net.write_dit(buf);
    }

    fn read_dit(cur: &mut ByteReader<'_>, lr: f32, device: DeviceType) -> OchreResult<Self> {
        let net = RlMlp::read_dit(cur, device)?;
        if net.out_dim() != 1 {
            return Err(OchreError::CorruptedDitFile);
        }
        let opt = Adam::with_lr(lr, 0.0)?;
        Ok(Self { net, opt })
    }
}

// ============================================================================
// REINFORCE (TAG 119) — Monte-Carlo Policy Gradient (＾▽＾)
// ============================================================================

/// Monte-Carlo Policy Gradient (Williams, 1992) with optional learned value baseline,
/// advantage normalization, entropy bonus, discrete/continuous actions, and `.dit` persistence (TAG 119) (＾▽＾).
#[derive(Clone, Debug)]
pub struct REINFORCE {
    policy: PolicyCore,
    baseline: Option<CriticNet>,
    gamma: f32,
    ent_coef: f32,
    use_baseline: bool,
    seed: u64,
    total_steps: usize,
    ep_obs: Vec<f32>,
    ep_actions: Vec<f32>,
    ep_rewards: Vec<f32>,
    ep_dones: Vec<bool>,
    ep_log_probs: Vec<f32>,
}

impl REINFORCE {
    /// Constructs a new `REINFORCE` agent supporting discrete (`is_discrete = true`) or continuous policies.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Vec<usize>,
        lr: f32,
        gamma: f32,
        ent_coef: f32,
        use_baseline: bool,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let hidden_sizes = if hidden_sizes.is_empty() {
            DEFAULT_HIDDEN_SIZES.to_vec()
        } else {
            hidden_sizes
        };
        validate_common_policy_params(
            "REINFORCE",
            obs_dim,
            act_dim,
            is_discrete,
            &hidden_sizes,
            lr,
            gamma,
            ent_coef,
            max_grad_norm,
            &action_low,
            &action_high,
        )?;

        let mut seed_rng = FastRng::new(seed);
        let policy_seed = seed_rng.next_u64();
        let baseline_seed = seed_rng.next_u64();

        let policy = PolicyCore::new(
            obs_dim,
            act_dim,
            is_discrete,
            hidden_sizes.clone(),
            lr,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            policy_seed,
            device.clone(),
        )?;
        let baseline = if use_baseline {
            Some(CriticNet::new(
                obs_dim,
                &hidden_sizes,
                lr,
                baseline_seed,
                device,
            )?)
        } else {
            None
        };

        Ok(Self {
            policy,
            baseline,
            gamma,
            ent_coef,
            use_baseline,
            seed,
            total_steps: 0,
            ep_obs: Vec::new(),
            ep_actions: Vec::new(),
            ep_rewards: Vec::new(),
            ep_dones: Vec::new(),
            ep_log_probs: Vec::new(),
        })
    }

    /// Samples an action from the current policy (or greedy/mean action when `deterministic` is `true`).
    ///
    /// Returns `(action_vec, log_prob)` where `action_vec` has length 1 for discrete policies and `act_dim` for continuous.
    pub fn select_action(
        &mut self,
        obs: &[f32],
        deterministic: bool,
    ) -> OchreResult<(Vec<f32>, f32)> {
        self.policy.select_action(obs, deterministic)
    }

    /// Deterministic batch inference applying `ObsNormalizer` if enabled.
    pub fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        self.policy.predict_batch("REINFORCE", obs, batch)
    }

    /// Records one trajectory step into the episode buffer and updates `ObsNormalizer` statistics.
    pub fn store_step(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        done: bool,
        log_prob: f32,
    ) -> OchreResult<()> {
        self.policy.validate_obs(obs)?;
        self.policy.validate_action("REINFORCE", action)?;
        if !reward.is_finite() || !log_prob.is_finite() {
            return Err(OchreError::InvalidParameter(
                "REINFORCE reward and log_prob must be finite ( >_< )".to_string(),
            ));
        }

        let norm_obs = self.policy.obs_norm.normalize(obs);
        if self.policy.obs_norm.is_enabled() {
            self.policy.obs_norm.update(obs)?;
        }

        self.ep_obs.extend_from_slice(&norm_obs);
        self.ep_actions.extend_from_slice(action);
        self.ep_rewards.push(reward);
        self.ep_dones.push(done);
        self.ep_log_probs.push(log_prob);
        self.total_steps = self.total_steps.saturating_add(1);
        Ok(())
    }

    /// Performs one Monte-Carlo policy gradient update over stored trajectory steps and clears the episode buffer.
    ///
    /// Returns the scalar policy gradient loss `mean_t(-A_t * log_pi(a_t | s_t))`.
    pub fn update_episode(&mut self) -> OchreResult<f32> {
        let n = self.ep_rewards.len();
        if n == 0 {
            return Err(OchreError::EmptyData);
        }

        // Compute discounted Monte-Carlo rewards-to-go G_t (resetting across done boundaries).
        let mut returns = vec![0.0f32; n];
        let mut g = 0.0f64;
        for t in (0..n).rev() {
            if self.ep_dones[t] {
                g = 0.0;
            }
            g = (self.ep_rewards[t] as f64) + (self.gamma as f64) * g;
            returns[t] = g as f32;
        }

        // Compute advantages (optionally subtracting learned value baseline) and standardize.
        let mut advantages = if let Some(ref mut base) = self.baseline {
            let v_preds = base.net.forward_no_grad(&self.ep_obs, n)?;
            let adv: Vec<f32> = returns
                .iter()
                .zip(v_preds.iter())
                .map(|(&ret, &v)| ret - v)
                .collect();
            let _ = base.update_batch(&self.ep_obs, &returns, n, 1.0, self.policy.max_grad_norm)?;
            adv
        } else {
            returns.clone()
        };

        if n > 1 {
            let mean = advantages.iter().map(|&a| a as f64).sum::<f64>() / (n as f64);
            let var = advantages
                .iter()
                .map(|&a| {
                    let d = (a as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                / (n as f64);
            let inv_std = 1.0 / (var.sqrt() + 1e-8);
            for a in &mut advantages {
                *a = (((*a as f64) - mean) * inv_std) as f32;
            }
        }

        let eval = self
            .policy
            .forward_policy(&self.ep_obs, &self.ep_actions, n)?;
        let coeffs: Vec<f32> = advantages.iter().map(|&a| -a).collect();
        let policy_loss = (coeffs
            .iter()
            .zip(eval.log_probs.iter())
            .map(|(&c, &lp)| (c as f64) * (lp as f64))
            .sum::<f64>()
            / (n as f64)) as f32;

        self.policy
            .backward_and_step(&eval, &self.ep_actions, &coeffs, self.ent_coef)?;

        self.ep_obs.clear();
        self.ep_actions.clear();
        self.ep_rewards.clear();
        self.ep_dones.clear();
        self.ep_log_probs.clear();

        Ok(policy_loss)
    }

    /// Trains directly on any matching `RustEnv` without Python/GIL overhead, returning completed episode rewards.
    pub fn learn_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
    ) -> OchreResult<Vec<f64>> {
        self.policy.validate_rust_env("REINFORCE", env)?;
        if total_timesteps == 0 {
            return Ok(Vec::new());
        }

        let mut obs = env.reset(None);
        let mut ep_reward = 0.0f64;
        let mut episode_rewards = Vec::new();

        for _ in 0..total_timesteps {
            let (action, log_prob) = self.select_action(&obs, false)?;
            let (next_obs, reward, terminated, truncated) =
                self.policy.step_rust_env(env, &action)?;
            let done = terminated || truncated;
            self.store_step(&obs, &action, reward as f32, done, log_prob)?;
            ep_reward += reward;

            if done {
                let _ = self.update_episode()?;
                episode_rewards.push(ep_reward);
                ep_reward = 0.0;
                obs = env.reset(None);
            } else {
                obs = next_obs;
            }
        }

        if !self.ep_rewards.is_empty() {
            let _ = self.update_episode()?;
        }

        Ok(episode_rewards)
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.policy.obs_dim
    }

    #[inline]
    pub fn act_dim(&self) -> usize {
        self.policy.act_dim
    }

    #[inline]
    pub fn is_discrete(&self) -> bool {
        self.policy.is_discrete
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[inline]
    pub fn normalize_obs(&self) -> bool {
        self.policy.normalize_obs
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.policy.device
    }

    /// Serializes actor, optional baseline critic, hyperparameters, and `ObsNormalizer` into `DIT\x01` format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_REINFORCE);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.ent_coef);
        write_bool(&mut buf, self.use_baseline);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        write_usize(&mut buf, self.total_steps);
        self.policy.write_dit(&mut buf);
        match &self.baseline {
            Some(base) => {
                write_bool(&mut buf, true);
                base.write_dit(&mut buf);
            }
            None => write_bool(&mut buf, false),
        }
        buf
    }

    /// Deserializes a `REINFORCE` agent from `DIT\x01` bytes onto `device`.
    pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, TAG_RL_REINFORCE)?;

        let gamma = cur.read_f32()?;
        let ent_coef = cur.read_f32()?;
        let use_baseline = cur.read_bool()?;
        let seed = read_u64(&mut cur)?;
        let total_steps = cur.read_usize()?;

        let mut seed_rng = FastRng::new(seed);
        let policy_seed = seed_rng.next_u64();
        let policy = PolicyCore::read_dit(&mut cur, policy_seed, device.clone())?;
        validate_common_policy_params(
            "REINFORCE",
            policy.obs_dim,
            policy.act_dim,
            policy.is_discrete,
            &policy.hidden_sizes,
            policy.lr,
            gamma,
            ent_coef,
            policy.max_grad_norm,
            &policy.action_low,
            &policy.action_high,
        )?;

        let has_baseline = cur.read_bool()?;
        let baseline = if has_baseline {
            let critic = CriticNet::read_dit(&mut cur, policy.lr, device)?;
            if critic.net.in_dim() != policy.obs_dim {
                return Err(OchreError::CorruptedDitFile);
            }
            Some(critic)
        } else {
            None
        };

        Ok(Self {
            policy,
            baseline,
            gamma,
            ent_coef,
            use_baseline,
            seed,
            total_steps,
            ep_obs: Vec::new(),
            ep_actions: Vec::new(),
            ep_rewards: Vec::new(),
            ep_dones: Vec::new(),
            ep_log_probs: Vec::new(),
        })
    }
}

// ============================================================================
// A2C (TAG 120) — Synchronous Advantage Actor-Critic (*≧ω≦*)
// ============================================================================

/// Synchronous Advantage Actor-Critic (Mnih et al., 2016) with GAE via `RolloutBuffer`,
/// separate actor & critic `RlMlp` + `Adam`, discrete/continuous actions, and `.dit` persistence (TAG 120) (*≧ω≦*).
#[derive(Clone, Debug)]
pub struct A2C {
    policy: PolicyCore,
    critic: CriticNet,
    rollout: RolloutBuffer,
    gamma: f32,
    gae_lambda: f32,
    n_steps: usize,
    vf_coef: f32,
    ent_coef: f32,
    seed: u64,
    total_steps: usize,
}

impl A2C {
    /// Constructs a new `A2C` agent with validated hyperparameters and deterministic `seed`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Vec<usize>,
        lr: f32,
        gamma: f32,
        gae_lambda: f32,
        n_steps: usize,
        vf_coef: f32,
        ent_coef: f32,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let hidden_sizes = if hidden_sizes.is_empty() {
            DEFAULT_HIDDEN_SIZES.to_vec()
        } else {
            hidden_sizes
        };
        validate_common_policy_params(
            "A2C",
            obs_dim,
            act_dim,
            is_discrete,
            &hidden_sizes,
            lr,
            gamma,
            ent_coef,
            max_grad_norm,
            &action_low,
            &action_high,
        )?;
        if !gae_lambda.is_finite() || !(0.0..=1.0).contains(&gae_lambda) {
            return Err(OchreError::InvalidParameter(format!(
                "A2C gae_lambda ({gae_lambda}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if n_steps == 0 {
            return Err(OchreError::InvalidParameter(
                "A2C n_steps must be >= 1 ( >_< )".to_string(),
            ));
        }
        if !vf_coef.is_finite() || vf_coef < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "A2C vf_coef ({vf_coef}) must be finite and >= 0 ( >_< )"
            )));
        }

        let mut seed_rng = FastRng::new(seed);
        let policy_seed = seed_rng.next_u64();
        let critic_seed = seed_rng.next_u64();

        let policy = PolicyCore::new(
            obs_dim,
            act_dim,
            is_discrete,
            hidden_sizes.clone(),
            lr,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            policy_seed,
            device.clone(),
        )?;
        let critic = CriticNet::new(obs_dim, &hidden_sizes, lr, critic_seed, device)?;
        let rollout = RolloutBuffer::new(n_steps, obs_dim, policy.stored_act_dim())?;

        Ok(Self {
            policy,
            critic,
            rollout,
            gamma,
            gae_lambda,
            n_steps,
            vf_coef,
            ent_coef,
            seed,
            total_steps: 0,
        })
    }

    /// Selects an action and estimates `V(s)` in a single normalized observation pass.
    ///
    /// Returns `(action_vec, log_prob, value)`.
    pub fn select_action_and_value(
        &mut self,
        obs: &[f32],
        deterministic: bool,
    ) -> OchreResult<(Vec<f32>, f32, f32)> {
        self.policy.validate_obs(obs)?;
        let norm_obs = self.policy.obs_norm.normalize(obs);
        let (action, log_prob) = self
            .policy
            .select_action_from_norm(&norm_obs, deterministic)?;
        let value = self.critic.value(&norm_obs)?;
        Ok((action, log_prob, value))
    }

    /// Deterministic batch action prediction applying `ObsNormalizer` if enabled.
    pub fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        self.policy.predict_batch("A2C", obs, batch)
    }

    /// Appends one on-policy step into the `RolloutBuffer` and updates `ObsNormalizer` statistics.
    pub fn store_rollout_step(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        done: bool,
        value: f32,
        log_prob: f32,
    ) -> OchreResult<()> {
        self.policy.validate_obs(obs)?;
        self.policy.validate_action("A2C", action)?;
        if !reward.is_finite() || !value.is_finite() || !log_prob.is_finite() {
            return Err(OchreError::InvalidParameter(
                "A2C reward, value, and log_prob must be finite ( >_< )".to_string(),
            ));
        }

        let norm_obs = self.policy.obs_norm.normalize(obs);
        if self.policy.obs_norm.is_enabled() {
            self.policy.obs_norm.update(obs)?;
        }
        self.rollout
            .push(&norm_obs, action, reward, done, value, log_prob)?;
        self.total_steps = self.total_steps.saturating_add(1);
        Ok(())
    }

    /// Computes GAE advantages/returns, updates actor and critic on the collected rollout, and clears the buffer.
    ///
    /// Returns `(policy_loss, value_loss, entropy)`.
    pub fn update_rollout(
        &mut self,
        last_obs: &[f32],
        last_done: bool,
    ) -> OchreResult<(f32, f32, f32)> {
        if self.rollout.is_empty() {
            return Err(OchreError::EmptyData);
        }
        self.policy.validate_obs(last_obs)?;
        let norm_last = self.policy.obs_norm.normalize(last_obs);
        let last_value = if last_done {
            0.0
        } else {
            self.critic.value(&norm_last)?
        };

        self.rollout.compute_returns_and_advantages(
            last_value,
            last_done,
            self.gamma,
            self.gae_lambda,
            true,
        )?;

        let n = self.rollout.len();
        let obs_batch = self.rollout.obs().to_vec();
        let act_batch = self.rollout.actions().to_vec();
        let returns = self.rollout.returns().to_vec();
        let advantages = self.rollout.advantages().to_vec();

        let eval = self.policy.forward_policy(&obs_batch, &act_batch, n)?;
        let coeffs: Vec<f32> = advantages.iter().map(|&a| -a).collect();
        let policy_loss = (coeffs
            .iter()
            .zip(eval.log_probs.iter())
            .map(|(&c, &lp)| (c as f64) * (lp as f64))
            .sum::<f64>()
            / (n as f64)) as f32;
        let entropy = eval.mean_entropy;

        self.policy
            .backward_and_step(&eval, &act_batch, &coeffs, self.ent_coef)?;
        let value_loss = self.critic.update_batch(
            &obs_batch,
            &returns,
            n,
            self.vf_coef,
            self.policy.max_grad_norm,
        )?;

        self.rollout.clear();
        Ok((policy_loss, value_loss, entropy))
    }

    /// Trains directly on any matching `RustEnv` without Python/GIL overhead, returning completed episode rewards.
    pub fn learn_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
    ) -> OchreResult<Vec<f64>> {
        self.policy.validate_rust_env("A2C", env)?;
        if total_timesteps == 0 {
            return Ok(Vec::new());
        }

        let mut obs = env.reset(None);
        let mut ep_reward = 0.0f64;
        let mut episode_rewards = Vec::new();
        let mut last_done = false;

        for _ in 0..total_timesteps {
            let (action, log_prob, value) = self.select_action_and_value(&obs, false)?;
            let (next_obs, reward, terminated, truncated) =
                self.policy.step_rust_env(env, &action)?;

            // Bootstrap time-limit truncations cleanly without bleeding GAE across episodes.
            let mut step_reward = reward as f32;
            if truncated && !terminated {
                let norm_next = self.policy.obs_norm.normalize(&next_obs);
                step_reward += self.gamma * self.critic.value(&norm_next)?;
            }
            let done = terminated || truncated;
            self.store_rollout_step(&obs, &action, step_reward, done, value, log_prob)?;
            ep_reward += reward;
            last_done = done;

            if self.rollout.is_full() {
                let _ = self.update_rollout(&next_obs, done)?;
            }

            if done {
                episode_rewards.push(ep_reward);
                ep_reward = 0.0;
                obs = env.reset(None);
            } else {
                obs = next_obs;
            }
        }

        if !self.rollout.is_empty() {
            let _ = self.update_rollout(&obs, last_done)?;
        }

        Ok(episode_rewards)
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.policy.obs_dim
    }

    #[inline]
    pub fn act_dim(&self) -> usize {
        self.policy.act_dim
    }

    #[inline]
    pub fn is_discrete(&self) -> bool {
        self.policy.is_discrete
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.n_steps
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[inline]
    pub fn normalize_obs(&self) -> bool {
        self.policy.normalize_obs
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.policy.device
    }

    /// Serializes actor, critic, hyperparameters, and `ObsNormalizer` into `DIT\x01` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_A2C);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.gae_lambda);
        write_usize(&mut buf, self.n_steps);
        write_f32(&mut buf, self.vf_coef);
        write_f32(&mut buf, self.ent_coef);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        write_usize(&mut buf, self.total_steps);
        self.policy.write_dit(&mut buf);
        self.critic.write_dit(&mut buf);
        buf
    }

    /// Deserializes an `A2C` agent from `DIT\x01` bytes onto `device`.
    pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, TAG_RL_A2C)?;

        let gamma = cur.read_f32()?;
        let gae_lambda = cur.read_f32()?;
        let n_steps = cur.read_usize()?;
        let vf_coef = cur.read_f32()?;
        let ent_coef = cur.read_f32()?;
        let seed = read_u64(&mut cur)?;
        let total_steps = cur.read_usize()?;

        let mut seed_rng = FastRng::new(seed);
        let policy_seed = seed_rng.next_u64();
        let policy = PolicyCore::read_dit(&mut cur, policy_seed, device.clone())?;
        validate_common_policy_params(
            "A2C",
            policy.obs_dim,
            policy.act_dim,
            policy.is_discrete,
            &policy.hidden_sizes,
            policy.lr,
            gamma,
            ent_coef,
            policy.max_grad_norm,
            &policy.action_low,
            &policy.action_high,
        )?;
        if !gae_lambda.is_finite()
            || !(0.0..=1.0).contains(&gae_lambda)
            || n_steps == 0
            || !vf_coef.is_finite()
            || vf_coef < 0.0
        {
            return Err(OchreError::CorruptedDitFile);
        }

        let critic = CriticNet::read_dit(&mut cur, policy.lr, device)?;
        if critic.net.in_dim() != policy.obs_dim {
            return Err(OchreError::CorruptedDitFile);
        }
        let rollout = RolloutBuffer::new(n_steps, policy.obs_dim, policy.stored_act_dim())?;

        Ok(Self {
            policy,
            critic,
            rollout,
            gamma,
            gae_lambda,
            n_steps,
            vf_coef,
            ent_coef,
            seed,
            total_steps,
        })
    }
}

// ============================================================================
// PPO (TAG 121) — Proximal Policy Optimization (＾▽＾)
// ============================================================================

/// Proximal Policy Optimization (Schulman et al., 2017) with clipped surrogate objective,
/// GAE via `RolloutBuffer`, multi-epoch shuffled minibatches, optional `target_kl` early stopping,
/// discrete/continuous actions, `ObsNormalizer`, and `.dit` persistence (TAG 121) (＾▽＾).
#[derive(Clone, Debug)]
pub struct PPO {
    policy: PolicyCore,
    critic: CriticNet,
    rollout: RolloutBuffer,
    gamma: f32,
    gae_lambda: f32,
    n_steps: usize,
    batch_size: usize,
    n_epochs: usize,
    clip_range: f32,
    vf_coef: f32,
    ent_coef: f32,
    target_kl: Option<f32>,
    seed: u64,
    total_steps: usize,
    shuffle_rng: FastRng,
}

impl PPO {
    /// Constructs a new `PPO` agent with validated hyperparameters and deterministic `seed`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Vec<usize>,
        lr: f32,
        gamma: f32,
        gae_lambda: f32,
        n_steps: usize,
        batch_size: usize,
        n_epochs: usize,
        clip_range: f32,
        vf_coef: f32,
        ent_coef: f32,
        target_kl: Option<f32>,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let hidden_sizes = if hidden_sizes.is_empty() {
            DEFAULT_HIDDEN_SIZES.to_vec()
        } else {
            hidden_sizes
        };
        validate_common_policy_params(
            "PPO",
            obs_dim,
            act_dim,
            is_discrete,
            &hidden_sizes,
            lr,
            gamma,
            ent_coef,
            max_grad_norm,
            &action_low,
            &action_high,
        )?;
        if !gae_lambda.is_finite() || !(0.0..=1.0).contains(&gae_lambda) {
            return Err(OchreError::InvalidParameter(format!(
                "PPO gae_lambda ({gae_lambda}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if n_steps == 0 || batch_size == 0 || n_epochs == 0 {
            return Err(OchreError::InvalidParameter(
                "PPO requires n_steps >= 1, batch_size >= 1, and n_epochs >= 1 ( >_< )".to_string(),
            ));
        }
        if !clip_range.is_finite() || clip_range <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "PPO clip_range ({clip_range}) must be finite and > 0 ( >_< )"
            )));
        }
        if !vf_coef.is_finite() || vf_coef < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "PPO vf_coef ({vf_coef}) must be finite and >= 0 ( >_< )"
            )));
        }
        if let Some(kl) = target_kl
            && (!kl.is_finite() || kl <= 0.0)
        {
            return Err(OchreError::InvalidParameter(format!(
                "PPO target_kl ({kl}) must be finite and > 0 ( >_< )"
            )));
        }

        let mut seed_rng = FastRng::new(seed);
        let policy_seed = seed_rng.next_u64();
        let critic_seed = seed_rng.next_u64();
        let shuffle_seed = seed_rng.next_u64();

        let policy = PolicyCore::new(
            obs_dim,
            act_dim,
            is_discrete,
            hidden_sizes.clone(),
            lr,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            policy_seed,
            device.clone(),
        )?;
        let critic = CriticNet::new(obs_dim, &hidden_sizes, lr, critic_seed, device)?;
        let rollout = RolloutBuffer::new(n_steps, obs_dim, policy.stored_act_dim())?;

        Ok(Self {
            policy,
            critic,
            rollout,
            gamma,
            gae_lambda,
            n_steps,
            batch_size,
            n_epochs,
            clip_range,
            vf_coef,
            ent_coef,
            target_kl,
            seed,
            total_steps: 0,
            shuffle_rng: FastRng::new(shuffle_seed),
        })
    }

    /// Selects an action and estimates `V(s)` in a single normalized observation pass.
    ///
    /// Returns `(action_vec, log_prob, value)`.
    pub fn select_action_and_value(
        &mut self,
        obs: &[f32],
        deterministic: bool,
    ) -> OchreResult<(Vec<f32>, f32, f32)> {
        self.policy.validate_obs(obs)?;
        let norm_obs = self.policy.obs_norm.normalize(obs);
        let (action, log_prob) = self
            .policy
            .select_action_from_norm(&norm_obs, deterministic)?;
        let value = self.critic.value(&norm_obs)?;
        Ok((action, log_prob, value))
    }

    /// Deterministic batch action prediction applying `ObsNormalizer` if enabled.
    pub fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        self.policy.predict_batch("PPO", obs, batch)
    }

    /// Appends one on-policy step into the `RolloutBuffer` and updates `ObsNormalizer` statistics.
    pub fn store_rollout_step(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        done: bool,
        value: f32,
        log_prob: f32,
    ) -> OchreResult<()> {
        self.policy.validate_obs(obs)?;
        self.policy.validate_action("PPO", action)?;
        if !reward.is_finite() || !value.is_finite() || !log_prob.is_finite() {
            return Err(OchreError::InvalidParameter(
                "PPO reward, value, and log_prob must be finite ( >_< )".to_string(),
            ));
        }

        let norm_obs = self.policy.obs_norm.normalize(obs);
        if self.policy.obs_norm.is_enabled() {
            self.policy.obs_norm.update(obs)?;
        }
        self.rollout
            .push(&norm_obs, action, reward, done, value, log_prob)?;
        self.total_steps = self.total_steps.saturating_add(1);
        Ok(())
    }

    /// Runs `n_epochs` of clipped-surrogate minibatch updates with optional `target_kl` early stopping.
    ///
    /// Returns mean `(policy_loss, value_loss, entropy)` across all executed minibatch updates.
    pub fn update_rollout(
        &mut self,
        last_obs: &[f32],
        last_done: bool,
    ) -> OchreResult<(f32, f32, f32)> {
        if self.rollout.is_empty() {
            return Err(OchreError::EmptyData);
        }
        self.policy.validate_obs(last_obs)?;
        let norm_last = self.policy.obs_norm.normalize(last_obs);
        let last_value = if last_done {
            0.0
        } else {
            self.critic.value(&norm_last)?
        };

        self.rollout.compute_returns_and_advantages(
            last_value,
            last_done,
            self.gamma,
            self.gae_lambda,
            true,
        )?;

        let lo_clip = 1.0 - self.clip_range;
        let hi_clip = 1.0 + self.clip_range;

        let mut total_pg_loss = 0.0f64;
        let mut total_vf_loss = 0.0f64;
        let mut total_ent = 0.0f64;
        let mut n_updates = 0usize;

        'epochs: for _ in 0..self.n_epochs {
            let batches = self
                .rollout
                .minibatches(self.batch_size, &mut self.shuffle_rng)?;
            let mut epoch_kl_sum = 0.0f64;
            let mut epoch_batches = 0usize;

            for mb in batches {
                let bs = mb.batch_size;
                let eval = self.policy.forward_policy(&mb.obs, &mb.actions, bs)?;

                let mut coeffs = vec![0.0f32; bs];
                let mut pg_loss_sum = 0.0f64;
                let mut kl_sum = 0.0f64;

                for (b, coeff_slot) in coeffs.iter_mut().enumerate().take(bs) {
                    let log_ratio = (eval.log_probs[b] - mb.log_probs[b]).clamp(-20.0, 20.0);
                    let ratio = log_ratio.exp();
                    let adv = mb.advantages[b];

                    let surr1 = ratio * adv;
                    let clipped_ratio = ratio.clamp(lo_clip, hi_clip);
                    let surr2 = clipped_ratio * adv;

                    // Minimize -min(surr1, surr2); gradient is active iff unclipped branch is minimum
                    // or ratio lies within the unclipped interval [1 - eps, 1 + eps].
                    let (loss_b, coeff_b) = if surr1 <= surr2 {
                        (-surr1, -ratio * adv)
                    } else {
                        (-surr2, 0.0)
                    };
                    pg_loss_sum += loss_b as f64;
                    *coeff_slot = coeff_b;

                    // Unbiased non-negative KL approximation: (r - 1) - log(r).
                    kl_sum += ((ratio - 1.0) - log_ratio) as f64;
                }

                let mb_kl = (kl_sum / (bs as f64)) as f32;
                let mb_pg_loss = (pg_loss_sum / (bs as f64)) as f32;

                self.policy
                    .backward_and_step(&eval, &mb.actions, &coeffs, self.ent_coef)?;
                let mb_vf_loss = self.critic.update_batch(
                    &mb.obs,
                    &mb.returns,
                    bs,
                    self.vf_coef,
                    self.policy.max_grad_norm,
                )?;

                total_pg_loss += mb_pg_loss as f64;
                total_vf_loss += mb_vf_loss as f64;
                total_ent += eval.mean_entropy as f64;
                n_updates += 1;
                epoch_kl_sum += mb_kl as f64;
                epoch_batches += 1;

                if let Some(tkl) = self.target_kl
                    && mb_kl > 1.5 * tkl
                {
                    break 'epochs;
                }
            }

            if let Some(tkl) = self.target_kl
                && epoch_batches > 0
                && (epoch_kl_sum / (epoch_batches as f64)) as f32 > tkl
            {
                break 'epochs;
            }
        }

        self.rollout.clear();
        let denom = (n_updates.max(1)) as f64;
        Ok((
            (total_pg_loss / denom) as f32,
            (total_vf_loss / denom) as f32,
            (total_ent / denom) as f32,
        ))
    }

    /// Trains directly on any matching `RustEnv` without Python/GIL overhead, returning completed episode rewards.
    pub fn learn_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
    ) -> OchreResult<Vec<f64>> {
        self.policy.validate_rust_env("PPO", env)?;
        if total_timesteps == 0 {
            return Ok(Vec::new());
        }

        let mut obs = env.reset(None);
        let mut ep_reward = 0.0f64;
        let mut episode_rewards = Vec::new();
        let mut last_done = false;

        for _ in 0..total_timesteps {
            let (action, log_prob, value) = self.select_action_and_value(&obs, false)?;
            let (next_obs, reward, terminated, truncated) =
                self.policy.step_rust_env(env, &action)?;

            let mut step_reward = reward as f32;
            if truncated && !terminated {
                let norm_next = self.policy.obs_norm.normalize(&next_obs);
                step_reward += self.gamma * self.critic.value(&norm_next)?;
            }
            let done = terminated || truncated;
            self.store_rollout_step(&obs, &action, step_reward, done, value, log_prob)?;
            ep_reward += reward;
            last_done = done;

            if self.rollout.is_full() {
                let _ = self.update_rollout(&next_obs, done)?;
            }

            if done {
                episode_rewards.push(ep_reward);
                ep_reward = 0.0;
                obs = env.reset(None);
            } else {
                obs = next_obs;
            }
        }

        if !self.rollout.is_empty() {
            let _ = self.update_rollout(&obs, last_done)?;
        }

        Ok(episode_rewards)
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.policy.obs_dim
    }

    #[inline]
    pub fn act_dim(&self) -> usize {
        self.policy.act_dim
    }

    #[inline]
    pub fn is_discrete(&self) -> bool {
        self.policy.is_discrete
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.n_steps
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    #[inline]
    pub fn n_epochs(&self) -> usize {
        self.n_epochs
    }

    #[inline]
    pub fn clip_range(&self) -> f32 {
        self.clip_range
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[inline]
    pub fn normalize_obs(&self) -> bool {
        self.policy.normalize_obs
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.policy.device
    }

    /// Serializes actor, critic, hyperparameters, and `ObsNormalizer` into `DIT\x01` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_PPO);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.gae_lambda);
        write_usize(&mut buf, self.n_steps);
        write_usize(&mut buf, self.batch_size);
        write_usize(&mut buf, self.n_epochs);
        write_f32(&mut buf, self.clip_range);
        write_f32(&mut buf, self.vf_coef);
        write_f32(&mut buf, self.ent_coef);
        write_opt_f32(&mut buf, self.target_kl);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        write_usize(&mut buf, self.total_steps);
        self.policy.write_dit(&mut buf);
        self.critic.write_dit(&mut buf);
        buf
    }

    /// Deserializes a `PPO` agent from `DIT\x01` bytes onto `device`.
    pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, TAG_RL_PPO)?;

        let gamma = cur.read_f32()?;
        let gae_lambda = cur.read_f32()?;
        let n_steps = cur.read_usize()?;
        let batch_size = cur.read_usize()?;
        let n_epochs = cur.read_usize()?;
        let clip_range = cur.read_f32()?;
        let vf_coef = cur.read_f32()?;
        let ent_coef = cur.read_f32()?;
        let target_kl = read_opt_f32(&mut cur)?;
        let seed = read_u64(&mut cur)?;
        let total_steps = cur.read_usize()?;

        let mut seed_rng = FastRng::new(seed);
        let policy_seed = seed_rng.next_u64();
        let _critic_seed = seed_rng.next_u64();
        let shuffle_seed = seed_rng.next_u64();

        let policy = PolicyCore::read_dit(&mut cur, policy_seed, device.clone())?;
        validate_common_policy_params(
            "PPO",
            policy.obs_dim,
            policy.act_dim,
            policy.is_discrete,
            &policy.hidden_sizes,
            policy.lr,
            gamma,
            ent_coef,
            policy.max_grad_norm,
            &policy.action_low,
            &policy.action_high,
        )?;
        if !gae_lambda.is_finite()
            || !(0.0..=1.0).contains(&gae_lambda)
            || n_steps == 0
            || batch_size == 0
            || n_epochs == 0
            || !clip_range.is_finite()
            || clip_range <= 0.0
            || !vf_coef.is_finite()
            || vf_coef < 0.0
        {
            return Err(OchreError::CorruptedDitFile);
        }
        if let Some(kl) = target_kl
            && (!kl.is_finite() || kl <= 0.0)
        {
            return Err(OchreError::CorruptedDitFile);
        }

        let critic = CriticNet::read_dit(&mut cur, policy.lr, device)?;
        if critic.net.in_dim() != policy.obs_dim {
            return Err(OchreError::CorruptedDitFile);
        }
        let rollout = RolloutBuffer::new(n_steps, policy.obs_dim, policy.stored_act_dim())?;

        Ok(Self {
            policy,
            critic,
            rollout,
            gamma,
            gae_lambda,
            n_steps,
            batch_size,
            n_epochs,
            clip_range,
            vf_coef,
            ent_coef,
            target_kl,
            seed,
            total_steps,
            shuffle_rng: FastRng::new(shuffle_seed),
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::envs::{CartPole, Pendulum};

    #[test]
    fn test_policy_core_finite_difference_gradients_discrete_and_continuous() {
        // 1. Discrete categorical policy gradient + entropy bonus finite difference check
        let core_disc = PolicyCore::new(
            3,
            4,
            true,
            vec![5],
            1e-3,
            None,
            false,
            None,
            None,
            42,
            DeviceType::Cpu,
        )
        .unwrap();
        let obs = [0.4f32, -0.5, 0.9, -0.2, 0.7, -0.3];
        let actions = [1.0f32, 3.0];
        let coeffs = [-1.2f32, 0.8];
        let ent_coef = 0.05f32;

        let eval_disc_loss = |logits: &[f32]| -> f32 {
            let probs = softmax_batch(logits, 2, 4);
            let lps = log_softmax_batch(logits, 2, 4);
            let ents = categorical_entropy(&probs, &lps, 2, 4);
            let l0 = coeffs[0] * lps[1] - ent_coef * ents[0];
            let l1 = coeffs[1] * lps[4 + 3] - ent_coef * ents[1];
            0.5 * (l0 + l1)
        };

        let eval = core_disc.forward_policy(&obs, &actions, 2).unwrap();
        let mut d_logits = [0.0f32; 8];
        for (b, &c_b) in coeffs.iter().enumerate() {
            let a = actions[b] as usize;
            for j in 0..4 {
                let idx = b * 4 + j;
                let p = eval.probs[idx];
                let lp = eval.all_log_probs[idx];
                let ind = if j == a { 1.0 } else { 0.0 };
                d_logits[idx] = 0.5 * (c_b * (ind - p) + ent_coef * p * (lp + eval.entropies[b]));
            }
        }
        let eps = 1e-3f32;
        for i in 0..8 {
            let mut lp = eval.cache.output.clone();
            let mut lm = eval.cache.output.clone();
            lp[i] += eps;
            lm[i] -= eps;
            let num = (eval_disc_loss(&lp) - eval_disc_loss(&lm)) / (2.0 * eps);
            assert!(
                (d_logits[i] - num).abs() < 2e-3,
                "discrete grad[{i}]: analytical={}, numerical={num}",
                d_logits[i]
            );
        }

        // 2. Continuous Gaussian mean & log_std finite difference check
        let mut core_cont = PolicyCore::new(
            3,
            2,
            false,
            vec![5],
            1e-3,
            None,
            false,
            Some(vec![-2.0, -2.0]),
            Some(vec![2.0, 2.0]),
            99,
            DeviceType::Cpu,
        )
        .unwrap();
        core_cont.log_std = vec![-0.3, 0.2];
        let cont_actions = [0.6f32, -0.4, -0.8, 0.5];
        let eval_c = core_cont.forward_policy(&obs, &cont_actions, 2).unwrap();

        let eval_cont_loss = |means: &[f32], ls: &[f32]| -> f32 {
            let lps = gaussian_log_prob(&cont_actions, means, ls, 2, 2);
            let ent = gaussian_entropy(ls, 2);
            0.5 * (coeffs[0] * lps[0] + coeffs[1] * lps[1]) - ent_coef * ent
        };

        let inv_std: Vec<f32> = core_cont.log_std.iter().map(|&l| (-l).exp()).collect();
        let inv_var: Vec<f32> = inv_std.iter().map(|&s| s * s).collect();
        let mut d_means = [0.0f32; 4];
        let mut d_ls = [0.0f32; 2];
        for (b, &c_b) in coeffs.iter().enumerate() {
            for d in 0..2 {
                let idx = b * 2 + d;
                let diff = cont_actions[idx] - eval_c.cache.output[idx];
                let z = diff * inv_std[d];
                d_means[idx] = 0.5 * c_b * diff * inv_var[d];
                d_ls[d] += 0.5 * (c_b * (z * z - 1.0) - ent_coef);
            }
        }
        for i in 0..4 {
            let mut mp = eval_c.cache.output.clone();
            let mut mm = eval_c.cache.output.clone();
            mp[i] += eps;
            mm[i] -= eps;
            let num = (eval_cont_loss(&mp, &core_cont.log_std)
                - eval_cont_loss(&mm, &core_cont.log_std))
                / (2.0 * eps);
            assert!(
                (d_means[i] - num).abs() < 2e-3,
                "continuous d_mean[{i}]: analytical={}, numerical={num}",
                d_means[i]
            );
        }
        for d in 0..2 {
            let mut lsp = core_cont.log_std.clone();
            let mut lsm = core_cont.log_std.clone();
            lsp[d] += eps;
            lsm[d] -= eps;
            let num = (eval_cont_loss(&eval_c.cache.output, &lsp)
                - eval_cont_loss(&eval_c.cache.output, &lsm))
                / (2.0 * eps);
            assert!(
                (d_ls[d] - num).abs() < 2e-3,
                "continuous d_log_std[{d}]: analytical={}, numerical={num}",
                d_ls[d]
            );
        }
    }

    #[test]
    fn test_reinforce_discrete_and_continuous_smoke_and_dit_roundtrip() {
        // Discrete CartPole
        let mut cp = CartPole::new(500, 1, 11).unwrap();
        let mut agent = REINFORCE::new(
            4,
            2,
            true,
            vec![32, 32],
            3e-3,
            0.99,
            0.01,
            true,
            Some(0.5),
            true,
            None,
            None,
            11,
            DeviceType::Cpu,
        )
        .unwrap();

        let rewards = agent.learn_rust_env(&mut cp, 600).unwrap();
        assert!(!rewards.is_empty());
        assert_eq!(agent.total_steps(), 600);
        assert!(agent.is_discrete());
        assert!(agent.normalize_obs());

        let probe = [0.01f32, -0.1, 0.02, 0.1, -0.05, 0.2, -0.04, -0.2];
        let preds_before = agent.predict_batch(&probe, 2).unwrap();
        let bytes = agent.to_bytes();
        assert_eq!(bytes[4], TAG_RL_REINFORCE);
        let loaded = REINFORCE::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.predict_batch(&probe, 2).unwrap(), preds_before);
        assert!(A2C::from_bytes(&bytes, DeviceType::Cpu).is_err());

        // Continuous Pendulum
        let mut pend = Pendulum::new(200, 1, 22).unwrap();
        let (low, high) = pend.action_bounds().unwrap();
        let mut cont_agent = REINFORCE::new(
            3,
            1,
            false,
            vec![32, 32],
            1e-3,
            0.99,
            0.01,
            true,
            Some(0.5),
            true,
            Some(low),
            Some(high),
            22,
            DeviceType::Cpu,
        )
        .unwrap();

        let cont_rewards = cont_agent.learn_rust_env(&mut pend, 400).unwrap();
        assert_eq!(cont_rewards.len(), 2);
        assert!(!cont_agent.is_discrete());
        let p_probe = [1.0f32, 0.0, 0.5, 0.0, 1.0, -1.0];
        let p_before = cont_agent.predict_batch(&p_probe, 2).unwrap();
        assert_eq!(p_before.len(), 2);
        for &a in &p_before {
            assert!((-2.0..=2.0).contains(&a));
        }
        let c_bytes = cont_agent.to_bytes();
        let c_loaded = REINFORCE::from_bytes(&c_bytes, DeviceType::Cpu).unwrap();
        let p_after = c_loaded.predict_batch(&p_probe, 2).unwrap();
        for (a, b) in p_before.iter().zip(p_after.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_a2c_discrete_and_continuous_smoke_and_dit_roundtrip() {
        // Discrete CartPole
        let mut cp = CartPole::new(500, 1, 33).unwrap();
        let mut agent = A2C::new(
            4,
            2,
            true,
            vec![32, 32],
            3e-3,
            0.99,
            0.95,
            32,
            0.5,
            0.01,
            Some(0.5),
            true,
            None,
            None,
            33,
            DeviceType::Cpu,
        )
        .unwrap();

        let rewards = agent.learn_rust_env(&mut cp, 640).unwrap();
        assert!(!rewards.is_empty());
        assert_eq!(agent.total_steps(), 640);
        assert_eq!(agent.n_steps(), 32);

        let probe = [0.02f32, 0.1, -0.03, 0.05, -0.1, -0.2, 0.04, 0.3];
        let preds_before = agent.predict_batch(&probe, 2).unwrap();
        let bytes = agent.to_bytes();
        assert_eq!(bytes[4], TAG_RL_A2C);
        let loaded = A2C::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.predict_batch(&probe, 2).unwrap(), preds_before);
        assert_eq!(loaded.total_steps(), agent.total_steps());

        // Continuous Pendulum
        let mut pend = Pendulum::new(200, 1, 44).unwrap();
        let (low, high) = pend.action_bounds().unwrap();
        let mut cont_agent = A2C::new(
            3,
            1,
            false,
            vec![32, 32],
            1e-3,
            0.99,
            0.95,
            64,
            0.5,
            0.005,
            Some(0.5),
            true,
            Some(low),
            Some(high),
            44,
            DeviceType::Cpu,
        )
        .unwrap();

        let cont_rewards = cont_agent.learn_rust_env(&mut pend, 400).unwrap();
        assert_eq!(cont_rewards.len(), 2);
        let p_probe = [0.5f32, 0.866, -0.5, -1.0, 0.0, 1.2];
        let p_before = cont_agent.predict_batch(&p_probe, 2).unwrap();
        let c_bytes = cont_agent.to_bytes();
        let c_loaded = A2C::from_bytes(&c_bytes, DeviceType::Cpu).unwrap();
        let p_after = c_loaded.predict_batch(&p_probe, 2).unwrap();
        for (a, b) in p_before.iter().zip(p_after.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_ppo_cartpole_reward_improvement_continuous_pendulum_and_dit_roundtrip() {
        // Discrete CartPole reward improvement check
        let mut cp = CartPole::new(500, 1, 42).unwrap();
        let mut ppo = PPO::new(
            4,
            2,
            true,
            vec![64, 64],
            3e-3,
            0.99,
            0.95,
            128,
            32,
            6,
            0.2,
            0.5,
            0.01,
            Some(0.05),
            Some(0.5),
            true,
            None,
            None,
            42,
            DeviceType::Cpu,
        )
        .unwrap();

        let rewards = ppo.learn_rust_env(&mut cp, 6_000).unwrap();
        assert!(
            rewards.len() >= 10,
            "expected at least 10 episodes, got {}",
            rewards.len()
        );
        let k = 5.min(rewards.len() / 2);
        let early_mean: f64 = rewards[..k].iter().sum::<f64>() / (k as f64);
        let late_mean: f64 = rewards[rewards.len() - k..].iter().sum::<f64>() / (k as f64);
        assert!(
            late_mean > early_mean + 20.0,
            "PPO should improve CartPole reward: early_mean={early_mean:.1}, late_mean={late_mean:.1}"
        );

        // .dit roundtrip parity on PPO with ObsNormalizer enabled
        let probe = [0.0f32, 0.0, 0.05, 0.2, 0.0, 0.0, -0.05, -0.2];
        let preds_before = ppo.predict_batch(&probe, 2).unwrap();
        let bytes = ppo.to_bytes();
        assert_eq!(bytes[4], TAG_RL_PPO);
        let loaded = PPO::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.predict_batch(&probe, 2).unwrap(), preds_before);
        assert_eq!(loaded.clip_range(), ppo.clip_range());
        assert_eq!(loaded.n_epochs(), ppo.n_epochs());
        assert_eq!(loaded.batch_size(), ppo.batch_size());

        // Continuous Pendulum smoke + .dit roundtrip
        let mut pend = Pendulum::new(200, 1, 77).unwrap();
        let (low, high) = pend.action_bounds().unwrap();
        let mut ppo_cont = PPO::new(
            3,
            1,
            false,
            vec![32, 32],
            1e-3,
            0.99,
            0.95,
            128,
            32,
            4,
            0.2,
            0.5,
            0.005,
            Some(0.05),
            Some(0.5),
            true,
            Some(low),
            Some(high),
            77,
            DeviceType::Cpu,
        )
        .unwrap();

        let cont_rewards = ppo_cont.learn_rust_env(&mut pend, 600).unwrap();
        assert_eq!(cont_rewards.len(), 3);
        for &r in &cont_rewards {
            assert!(r.is_finite());
        }
        let p_probe = [1.0f32, 0.0, 0.0, -1.0, 0.0, 2.0];
        let p_before = ppo_cont.predict_batch(&p_probe, 2).unwrap();
        for &a in &p_before {
            assert!((-2.0..=2.0).contains(&a));
        }
        let c_bytes = ppo_cont.to_bytes();
        assert_eq!(c_bytes[4], TAG_RL_PPO);
        let c_loaded = PPO::from_bytes(&c_bytes, DeviceType::Cpu).unwrap();
        let p_after = c_loaded.predict_batch(&p_probe, 2).unwrap();
        for (a, b) in p_before.iter().zip(p_after.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
