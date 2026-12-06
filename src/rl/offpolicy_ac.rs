// OchreML Off-Policy Actor-Critic Deep RL Module (*≧ω≦*)
// Implements SAC (TAG 122) and TD3 (TAG 123) for continuous action spaces
// with twin Q-critics, Polyak targets, exact analytical backprop, Welford obs normalization,
// and .dit persistence.

use crate::device::DeviceType;
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_f32, write_f32_vec, write_header,
    write_usize, write_usize_vec,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::optim::Adam;
use crate::nn::tensor::FastRng;
use crate::rl::buffers::ReplayBuffer;
use crate::rl::envs::RustEnv;
use crate::rl::networks::{
    Activation, ObsNormalizer, RlMlp, sample_squashed_gaussian, scale_action,
};
use crate::rl::{TAG_RL_SAC, TAG_RL_TD3};

const SAC_LOG_STD_MIN: f32 = -20.0;
const SAC_LOG_STD_MAX: f32 = 2.0;
const SAC_LOG_ALPHA_MIN: f32 = -20.0;
const SAC_LOG_ALPHA_MAX: f32 = 10.0;
const SQUASHED_JACOBIAN_EPS: f64 = 1e-6;
const DEFAULT_OBS_CLIP: f32 = 10.0;
const DEFAULT_OBS_EPS: f32 = 1e-8;

// ============================================================================
// Shared Off-Policy Actor-Critic Helpers (＾▽＾)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn validate_common_config(
    algo: &str,
    obs_dim: usize,
    act_dim: usize,
    action_low: &[f32],
    action_high: &[f32],
    hidden_sizes: &[usize],
    actor_lr: f32,
    critic_lr: f32,
    gamma: f32,
    tau: f32,
    buffer_size: usize,
    batch_size: usize,
    max_grad_norm: Option<f32>,
) -> OchreResult<()> {
    if obs_dim == 0 || act_dim == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} requires obs_dim >= 1 and act_dim >= 1 ( >_< )"
        )));
    }
    if action_low.len() != act_dim || action_high.len() != act_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} action_low ({}) and action_high ({}) lengths must equal act_dim ({act_dim}) ( >_< )",
            action_low.len(),
            action_high.len()
        )));
    }
    for (i, (&lo, &hi)) in action_low.iter().zip(action_high.iter()).enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(OchreError::InvalidParameter(format!(
                "{algo} action bounds at dim {i} ([{lo}, {hi}]) must be finite with low < high ( >_< )"
            )));
        }
    }
    if hidden_sizes.contains(&0) {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} hidden_sizes entries must all be > 0 ( >_< )"
        )));
    }
    if !actor_lr.is_finite() || actor_lr <= 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} actor_lr={actor_lr} must be finite and > 0 ( >_< )"
        )));
    }
    if !critic_lr.is_finite() || critic_lr <= 0.0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} critic_lr={critic_lr} must be finite and > 0 ( >_< )"
        )));
    }
    if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} gamma={gamma} must be finite and in [0.0, 1.0] ( >_< )"
        )));
    }
    if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} tau={tau} must be finite and in [0.0, 1.0] ( >_< )"
        )));
    }
    if buffer_size == 0 || batch_size == 0 || batch_size > buffer_size {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} requires 1 <= batch_size ({batch_size}) <= buffer_size ({buffer_size}) ( >_< )"
        )));
    }
    if let Some(norm) = max_grad_norm
        && (!norm.is_finite() || norm <= 0.0)
    {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} max_grad_norm={norm} must be finite and > 0 ( >_< )"
        )));
    }
    Ok(())
}

fn validate_obs_slice(algo: &str, obs: &[f32], obs_dim: usize) -> OchreResult<()> {
    if obs.len() != obs_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} obs length {} does not match obs_dim={obs_dim} ( >_< )",
            obs.len()
        )));
    }
    Ok(())
}

fn validate_obs_batch(algo: &str, obs: &[f32], batch: usize, obs_dim: usize) -> OchreResult<()> {
    if batch == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} predict_batch requires batch > 0 ( >_< )"
        )));
    }
    let expected = batch.checked_mul(obs_dim).ok_or_else(|| {
        OchreError::InvalidParameter(format!("{algo} batch * obs_dim overflowed usize ( >_< )"))
    })?;
    if obs.len() != expected {
        return Err(OchreError::DimensionMismatch {
            expected_rows: batch,
            expected_cols: obs_dim,
            actual_rows: obs.len(),
            actual_cols: 1,
        });
    }
    Ok(())
}

fn validate_transition(
    algo: &str,
    obs: &[f32],
    action: &[f32],
    reward: f32,
    next_obs: &[f32],
    obs_dim: usize,
    act_dim: usize,
) -> OchreResult<()> {
    validate_obs_slice(algo, obs, obs_dim)?;
    if action.len() != act_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} action length {} does not match act_dim={act_dim} ( >_< )",
            action.len()
        )));
    }
    if next_obs.len() != obs_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} next_obs length {} does not match obs_dim={obs_dim} ( >_< )",
            next_obs.len()
        )));
    }
    if !reward.is_finite() {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} reward={reward} must be finite ( >_< )"
        )));
    }
    Ok(())
}

fn validate_continuous_env<E: RustEnv>(
    algo: &str,
    env: &E,
    obs_dim: usize,
    act_dim: usize,
) -> OchreResult<()> {
    if env.is_discrete() {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} requires a continuous-action RustEnv, but got a discrete environment ( >_< )"
        )));
    }
    if env.obs_dim() != obs_dim || env.act_dim() != act_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{algo} dimensions (obs={obs_dim}, act={act_dim}) do not match env (obs={}, act={}) ( >_< )",
            env.obs_dim(),
            env.act_dim()
        )));
    }
    Ok(())
}

fn build_obs_normalizer(obs_dim: usize, normalize_obs: bool) -> OchreResult<ObsNormalizer> {
    if normalize_obs {
        ObsNormalizer::new(obs_dim, DEFAULT_OBS_CLIP, DEFAULT_OBS_EPS)
    } else {
        Ok(ObsNormalizer::disabled(obs_dim))
    }
}

#[inline]
fn scale_and_clamp(squashed: &[f32], low: &[f32], high: &[f32]) -> Vec<f32> {
    let mut scaled = scale_action(squashed, low, high);
    for (a, (&lo, &hi)) in scaled.iter_mut().zip(low.iter().zip(high.iter())) {
        *a = a.clamp(lo, hi);
    }
    scaled
}

fn sample_uniform_action(low: &[f32], high: &[f32], rng: &mut FastRng) -> Vec<f32> {
    low.iter()
        .zip(high.iter())
        .map(|(&lo, &hi)| rng.uniform_f32(lo, hi).clamp(lo, hi))
        .collect()
}

fn concat_obs_actions(
    obs: &[f32],
    actions: &[f32],
    batch: usize,
    obs_dim: usize,
    act_dim: usize,
) -> Vec<f32> {
    let row_len = obs_dim + act_dim;
    let mut out = Vec::with_capacity(batch * row_len);
    for b in 0..batch {
        out.extend_from_slice(&obs[b * obs_dim..(b + 1) * obs_dim]);
        out.extend_from_slice(&actions[b * act_dim..(b + 1) * act_dim]);
    }
    out
}

/// Runs one MSE gradient step on a Q-critic network and returns the scalar MSE loss.
fn update_critic_mse(
    critic: &mut RlMlp,
    opt: &mut Adam,
    sa_inputs: &[f32],
    batch_size: usize,
    targets: &[f32],
    max_grad_norm: Option<f32>,
) -> OchreResult<f32> {
    let cache = critic.forward_batch(sa_inputs, batch_size)?;
    let inv_b = 1.0f64 / (batch_size as f64);
    let grad_scale = (2.0 * inv_b) as f32;
    let mut loss_sum = 0.0f64;
    let mut d_out = Vec::with_capacity(batch_size);
    for (&q, &target) in cache.output.iter().zip(targets.iter()) {
        let diff = (q as f64) - (target as f64);
        loss_sum += diff * diff;
        d_out.push((diff as f32) * grad_scale);
    }
    let grads = critic.backward_batch(&cache, &d_out)?;
    let _ = critic.apply_adam(opt, &grads, max_grad_norm)?;
    Ok((loss_sum * inv_b) as f32)
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u64(cur: &mut ByteReader<'_>) -> OchreResult<u64> {
    let bytes = cur.read_exact(8)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Ok(u64::from_le_bytes(arr))
}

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

/// Computes exact SAC reparameterized actor output gradients `dL/d(mean, raw_log_std)`.
#[allow(clippy::too_many_arguments)]
fn compute_sac_actor_d_out(
    q1_dx: &[f32],
    q2_dx: &[f32],
    squashed_all: &[f32],
    std_all: &[f32],
    eps_all: &[f32],
    clamp_mask: &[bool],
    action_low: &[f32],
    action_high: &[f32],
    obs_dim: usize,
    act_dim: usize,
    bs: usize,
    alpha: f32,
) -> Vec<f32> {
    let stride = act_dim * 2;
    let sa_stride = obs_dim + act_dim;
    let alpha_over_b = (alpha as f64) / (bs as f64);
    let mut d_actor_out = vec![0.0f32; bs * stride];

    for b in 0..bs {
        let sa_base = b * sa_stride + obs_dim;
        let act_base = b * act_dim;
        let out_base = b * stride;

        for d in 0..act_dim {
            let dx_a = (q1_dx[sa_base + d] + q2_dx[sa_base + d]) as f64;
            let half = 0.5 * ((action_high[d] - action_low[d]) as f64);
            let y = squashed_all[act_base + d] as f64;
            let one_minus_y2 = 1.0 - y * y;

            // d(-min(Q)/B)/du = dx_a * half * (1 - y^2)
            let dq_du = dx_a * half * one_minus_y2;

            // d(log_prob)/du = d(-ln(1 - y^2 + eps))/du = 2 * y * (1 - y^2) / (1 - y^2 + eps)
            let dlp_du = (2.0 * y * one_minus_y2) / (one_minus_y2 + SQUASHED_JACOBIAN_EPS);
            let d_total_du = dq_du + alpha_over_b * dlp_du;

            // u = mean + exp(log_std) * eps -> du/dmean = 1, du/dlog_std = std * eps
            // Plus direct Gaussian entropy term: d(alpha/B * (-log_std))/dlog_std = -alpha/B
            let d_mean = d_total_du;
            let d_log_std = if clamp_mask[act_base + d] {
                let std_eps = (std_all[act_base + d] as f64) * (eps_all[act_base + d] as f64);
                d_total_du * std_eps - alpha_over_b
            } else {
                0.0
            };

            d_actor_out[out_base + d] = d_mean as f32;
            d_actor_out[out_base + act_dim + d] = d_log_std as f32;
        }
    }

    d_actor_out
}

/// Computes exact TD3 deterministic policy output gradients `d(-Q1/B)/dz` through `scale_action(tanh(z))`.
fn compute_td3_actor_d_out(
    q1_dx: &[f32],
    squashed_all: &[f32],
    action_low: &[f32],
    action_high: &[f32],
    obs_dim: usize,
    act_dim: usize,
    bs: usize,
) -> Vec<f32> {
    let sa_stride = obs_dim + act_dim;
    let mut d_actor_out = vec![0.0f32; bs * act_dim];
    for b in 0..bs {
        let sa_base = b * sa_stride + obs_dim;
        let act_base = b * act_dim;
        for d in 0..act_dim {
            let d_a = q1_dx[sa_base + d] as f64;
            let half = 0.5 * ((action_high[d] - action_low[d]) as f64);
            let y = squashed_all[act_base + d] as f64;
            d_actor_out[act_base + d] = (d_a * half * (1.0 - y * y)) as f32;
        }
    }
    d_actor_out
}

fn verify_mlp_dims(net: &RlMlp, expected_in: usize, expected_out: usize) -> OchreResult<()> {
    if net.in_dim() != expected_in || net.out_dim() != expected_out {
        return Err(OchreError::CorruptedDitFile);
    }
    Ok(())
}

// ============================================================================
// SAC: Soft Actor-Critic (TAG_RL_SAC = 122) (＾▽＾)
// ============================================================================

/// Soft Actor-Critic (Haarnoja et al., 2018) for continuous action spaces (*≧ω≦*).
///
/// Features a tanh-squashed Gaussian actor with exact reparameterized policy gradients,
/// clipped twin Q-critics with Polyak target networks, optional automatic entropy
/// temperature tuning (`auto_alpha`), Welford observation normalization, and `.dit` persistence.
#[derive(Clone, Debug)]
pub struct SAC {
    obs_dim: usize,
    act_dim: usize,
    action_low: Vec<f32>,
    action_high: Vec<f32>,
    hidden_sizes: Vec<usize>,
    actor_lr: f32,
    critic_lr: f32,
    alpha_lr: f32,
    gamma: f32,
    tau: f32,
    alpha: f32,
    log_alpha: f32,
    target_entropy: f32,
    auto_alpha: bool,
    buffer_size: usize,
    batch_size: usize,
    learning_starts: usize,
    max_grad_norm: Option<f32>,
    normalize_obs: bool,
    seed: u64,
    device: DeviceType,
    total_steps: usize,
    actor: RlMlp,
    q1: RlMlp,
    q2: RlMlp,
    q1_target: RlMlp,
    q2_target: RlMlp,
    actor_opt: Adam,
    q1_opt: Adam,
    q2_opt: Adam,
    alpha_opt: Adam,
    replay_buffer: ReplayBuffer,
    obs_normalizer: ObsNormalizer,
    rng: FastRng,
}

impl SAC {
    /// Creates a new `SAC` agent with validated hyperparameters and twin Q-critics.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        action_low: Vec<f32>,
        action_high: Vec<f32>,
        hidden_sizes: Vec<usize>,
        actor_lr: f32,
        critic_lr: f32,
        alpha_lr: f32,
        gamma: f32,
        tau: f32,
        alpha: f32,
        auto_alpha: bool,
        buffer_size: usize,
        batch_size: usize,
        learning_starts: usize,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        validate_common_config(
            "SAC",
            obs_dim,
            act_dim,
            &action_low,
            &action_high,
            &hidden_sizes,
            actor_lr,
            critic_lr,
            gamma,
            tau,
            buffer_size,
            batch_size,
            max_grad_norm,
        )?;
        if !alpha.is_finite() || (auto_alpha && alpha <= 0.0) || (!auto_alpha && alpha < 0.0) {
            return Err(OchreError::InvalidParameter(format!(
                "SAC alpha={alpha} must be finite and {} ( >_< )",
                if auto_alpha { "> 0" } else { ">= 0" }
            )));
        }
        if !alpha_lr.is_finite()
            || (auto_alpha && alpha_lr <= 0.0)
            || (!auto_alpha && alpha_lr < 0.0)
        {
            return Err(OchreError::InvalidParameter(format!(
                "SAC alpha_lr={alpha_lr} must be finite and {} ( >_< )",
                if auto_alpha { "> 0" } else { ">= 0" }
            )));
        }

        let actor_out_dim = act_dim.checked_mul(2).ok_or_else(|| {
            OchreError::InvalidParameter("SAC 2 * act_dim overflowed usize ( >_< )".to_string())
        })?;
        let critic_in_dim = obs_dim.checked_add(act_dim).ok_or_else(|| {
            OchreError::InvalidParameter("SAC obs_dim + act_dim overflowed usize ( >_< )".into())
        })?;

        let mut rng = FastRng::new(seed);
        let actor = RlMlp::new(
            obs_dim,
            &hidden_sizes,
            actor_out_dim,
            Activation::Relu,
            rng.next_u64(),
            device.clone(),
        )?;
        let q1 = RlMlp::new(
            critic_in_dim,
            &hidden_sizes,
            1,
            Activation::Relu,
            rng.next_u64(),
            device.clone(),
        )?;
        let q2 = RlMlp::new(
            critic_in_dim,
            &hidden_sizes,
            1,
            Activation::Relu,
            rng.next_u64(),
            device.clone(),
        )?;
        let q1_target = q1.clone();
        let q2_target = q2.clone();

        let actor_opt = Adam::with_lr(actor_lr, 0.0)?;
        let q1_opt = Adam::with_lr(critic_lr, 0.0)?;
        let q2_opt = Adam::with_lr(critic_lr, 0.0)?;
        let alpha_opt = Adam::with_lr(alpha_lr, 0.0)?;

        let replay_buffer =
            ReplayBuffer::new(buffer_size, obs_dim, act_dim, false, rng.next_u64())?;
        let obs_normalizer = build_obs_normalizer(obs_dim, normalize_obs)?;

        let log_alpha = if alpha > 0.0 {
            alpha.ln().clamp(SAC_LOG_ALPHA_MIN, SAC_LOG_ALPHA_MAX)
        } else {
            SAC_LOG_ALPHA_MIN
        };
        let target_entropy = -(act_dim as f32);

        Ok(Self {
            obs_dim,
            act_dim,
            action_low,
            action_high,
            hidden_sizes,
            actor_lr,
            critic_lr,
            alpha_lr,
            gamma,
            tau,
            alpha,
            log_alpha,
            target_entropy,
            auto_alpha,
            buffer_size,
            batch_size,
            learning_starts,
            max_grad_norm,
            normalize_obs,
            seed,
            device,
            total_steps: 0,
            actor,
            q1,
            q2,
            q1_target,
            q2_target,
            actor_opt,
            q1_opt,
            q2_opt,
            alpha_opt,
            replay_buffer,
            obs_normalizer,
            rng,
        })
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    #[inline]
    pub fn act_dim(&self) -> usize {
        self.act_dim
    }

    #[inline]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[inline]
    pub fn normalize_obs(&self) -> bool {
        self.normalize_obs
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.device
    }

    #[inline]
    pub fn action_low(&self) -> &[f32] {
        &self.action_low
    }

    #[inline]
    pub fn action_high(&self) -> &[f32] {
        &self.action_high
    }

    /// Selects a continuous action strictly within `[action_low, action_high]`.
    pub fn select_action(&mut self, obs: &[f32], deterministic: bool) -> OchreResult<Vec<f32>> {
        validate_obs_slice("SAC", obs, self.obs_dim)?;
        let obs_norm = self.obs_normalizer.normalize(obs);
        let out = self.actor.forward_no_grad(&obs_norm, 1)?;
        let mean = &out[..self.act_dim];
        if deterministic {
            let squashed: Vec<f32> = mean.iter().map(|&m| m.tanh()).collect();
            return Ok(scale_and_clamp(
                &squashed,
                &self.action_low,
                &self.action_high,
            ));
        }
        let clamped_log_std: Vec<f32> = out[self.act_dim..]
            .iter()
            .map(|&ls| ls.clamp(SAC_LOG_STD_MIN, SAC_LOG_STD_MAX))
            .collect();
        let (squashed, _raw_u, _eps, _lp) =
            sample_squashed_gaussian(mean, &clamped_log_std, &mut self.rng);
        Ok(scale_and_clamp(
            &squashed,
            &self.action_low,
            &self.action_high,
        ))
    }

    /// Deterministic batch inference returning scaled `tanh(mean)` actions `[batch * act_dim]`.
    pub fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        validate_obs_batch("SAC", obs, batch, self.obs_dim)?;
        let obs_norm = self.obs_normalizer.normalize_batch(obs, batch);
        let out = self.actor.forward_no_grad(&obs_norm, batch)?;
        let stride = self.act_dim * 2;
        let mut actions = Vec::with_capacity(batch * self.act_dim);
        let mut squashed_row = vec![0.0f32; self.act_dim];
        for b in 0..batch {
            let mean = &out[b * stride..b * stride + self.act_dim];
            for (dst, &m) in squashed_row.iter_mut().zip(mean.iter()) {
                *dst = m.tanh();
            }
            let scaled = scale_and_clamp(&squashed_row, &self.action_low, &self.action_high);
            actions.extend_from_slice(&scaled);
        }
        Ok(actions)
    }

    /// Stores a single environment transition in the replay buffer and updates `ObsNormalizer`.
    pub fn store_transition(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        next_obs: &[f32],
        done: bool,
    ) -> OchreResult<()> {
        validate_transition(
            "SAC",
            obs,
            action,
            reward,
            next_obs,
            self.obs_dim,
            self.act_dim,
        )?;
        self.replay_buffer
            .push(obs, action, reward, next_obs, done)?;
        self.obs_normalizer.update(obs)?;
        self.total_steps = self.total_steps.saturating_add(1);
        Ok(())
    }

    /// Performs one off-policy SAC update returning `Some((critic_loss, actor_loss, alpha))`
    /// once `replay_buffer.len() >= batch_size` and `total_steps >= learning_starts`.
    pub fn train_step(&mut self) -> OchreResult<Option<(f32, f32, f32)>> {
        if self.replay_buffer.len() < self.batch_size || self.total_steps < self.learning_starts {
            return Ok(None);
        }

        let batch = self.replay_buffer.sample(self.batch_size)?;
        let bs = batch.batch_size;
        let obs_norm = self.obs_normalizer.normalize_batch(&batch.obs, bs);
        let next_obs_norm = self.obs_normalizer.normalize_batch(&batch.next_obs, bs);

        // 1. Compute clipped double-Q soft Bellman targets for next states.
        let next_actor_out = self.actor.forward_no_grad(&next_obs_norm, bs)?;
        let stride = self.act_dim * 2;
        let mut next_actions = Vec::with_capacity(bs * self.act_dim);
        let mut next_log_probs = Vec::with_capacity(bs);
        let mut clamped_ls_buf = vec![0.0f32; self.act_dim];
        for b in 0..bs {
            let row = &next_actor_out[b * stride..(b + 1) * stride];
            let mean = &row[..self.act_dim];
            for (dst, &ls) in clamped_ls_buf.iter_mut().zip(row[self.act_dim..].iter()) {
                *dst = ls.clamp(SAC_LOG_STD_MIN, SAC_LOG_STD_MAX);
            }
            let (squashed, _u, _eps, lp) =
                sample_squashed_gaussian(mean, &clamped_ls_buf, &mut self.rng);
            let scaled = scale_and_clamp(&squashed, &self.action_low, &self.action_high);
            next_actions.extend_from_slice(&scaled);
            next_log_probs.push(lp);
        }

        let next_sa = concat_obs_actions(
            &next_obs_norm,
            &next_actions,
            bs,
            self.obs_dim,
            self.act_dim,
        );
        let q1_next = self.q1_target.forward_no_grad(&next_sa, bs)?;
        let q2_next = self.q2_target.forward_no_grad(&next_sa, bs)?;

        let mut targets = Vec::with_capacity(bs);
        for b in 0..bs {
            let min_q_next = q1_next[b].min(q2_next[b]);
            let soft_v_next = min_q_next - self.alpha * next_log_probs[b];
            let target = batch.rewards[b] + self.gamma * (1.0 - batch.dones[b]) * soft_v_next;
            targets.push(target);
        }

        // 2. Update twin Q-critics against soft Bellman targets.
        let sa = concat_obs_actions(&obs_norm, &batch.actions, bs, self.obs_dim, self.act_dim);
        let q1_loss = update_critic_mse(
            &mut self.q1,
            &mut self.q1_opt,
            &sa,
            bs,
            &targets,
            self.max_grad_norm,
        )?;
        let q2_loss = update_critic_mse(
            &mut self.q2,
            &mut self.q2_opt,
            &sa,
            bs,
            &targets,
            self.max_grad_norm,
        )?;
        let critic_loss = 0.5 * (q1_loss + q2_loss);

        // 3. Exact reparameterized actor update through min(Q1, Q2) and alpha * log_prob.
        let (actor_loss, log_probs) = self.update_actor_batch(&obs_norm, bs)?;

        // 4. Optional automatic entropy temperature tuning.
        if self.auto_alpha {
            let inv_b = 1.0f64 / (bs as f64);
            let mean_lp_plus_target: f64 = log_probs
                .iter()
                .map(|&lp| (lp as f64) + (self.target_entropy as f64))
                .sum::<f64>()
                * inv_b;
            let d_log_alpha = [(-mean_lp_plus_target) as f32];
            let mut log_alpha_param = [self.log_alpha];
            self.alpha_opt
                .step_slices(&mut [&mut log_alpha_param[..]], &[&d_log_alpha[..]])?;
            self.log_alpha = log_alpha_param[0].clamp(SAC_LOG_ALPHA_MIN, SAC_LOG_ALPHA_MAX);
            self.alpha = self.log_alpha.exp();
        }

        // 5. Polyak soft target critic updates.
        self.q1_target.soft_update_from(&self.q1, self.tau)?;
        self.q2_target.soft_update_from(&self.q2, self.tau)?;

        Ok(Some((critic_loss, actor_loss, self.alpha)))
    }

    /// Computes exact reparameterized actor gradients through `min(Q1(s, a), Q2(s, a))`
    /// and `alpha * log_prob` w.r.t. `(mean, log_std)`, updates actor via Adam, and returns `(actor_loss, log_probs)`.
    fn update_actor_batch(&mut self, obs_norm: &[f32], bs: usize) -> OchreResult<(f32, Vec<f32>)> {
        let actor_cache = self.actor.forward_batch(obs_norm, bs)?;
        let stride = self.act_dim * 2;
        let total_act = bs * self.act_dim;

        let mut squashed_all = Vec::with_capacity(total_act);
        let mut scaled_all = Vec::with_capacity(total_act);
        let mut eps_all = Vec::with_capacity(total_act);
        let mut std_all = Vec::with_capacity(total_act);
        let mut clamp_mask = Vec::with_capacity(total_act);
        let mut log_probs = Vec::with_capacity(bs);
        let mut clamped_ls_buf = vec![0.0f32; self.act_dim];

        for b in 0..bs {
            let row = &actor_cache.output[b * stride..(b + 1) * stride];
            let mean = &row[..self.act_dim];
            let raw_ls = &row[self.act_dim..];
            for d in 0..self.act_dim {
                let raw = raw_ls[d];
                let clamped = raw.clamp(SAC_LOG_STD_MIN, SAC_LOG_STD_MAX);
                clamped_ls_buf[d] = clamped;
                std_all.push(clamped.exp());
                clamp_mask.push((SAC_LOG_STD_MIN..=SAC_LOG_STD_MAX).contains(&raw));
            }
            let (squashed, _raw_u, eps, lp) =
                sample_squashed_gaussian(mean, &clamped_ls_buf, &mut self.rng);
            let scaled = scale_and_clamp(&squashed, &self.action_low, &self.action_high);
            squashed_all.extend_from_slice(&squashed);
            scaled_all.extend_from_slice(&scaled);
            eps_all.extend_from_slice(&eps);
            log_probs.push(lp);
        }

        let sa_actor = concat_obs_actions(obs_norm, &scaled_all, bs, self.obs_dim, self.act_dim);
        let q1_cache = self.q1.forward_batch(&sa_actor, bs)?;
        let q2_cache = self.q2.forward_batch(&sa_actor, bs)?;

        let inv_b = 1.0f64 / (bs as f64);
        let neg_inv_b = -inv_b as f32;
        let mut d_q1 = vec![0.0f32; bs];
        let mut d_q2 = vec![0.0f32; bs];
        let mut actor_loss_sum = 0.0f64;

        for b in 0..bs {
            let q1_val = q1_cache.output[b];
            let q2_val = q2_cache.output[b];
            let min_q = if q1_val <= q2_val {
                d_q1[b] = neg_inv_b;
                q1_val
            } else {
                d_q2[b] = neg_inv_b;
                q2_val
            };
            actor_loss_sum += (self.alpha as f64) * (log_probs[b] as f64) - (min_q as f64);
        }

        // Backprop through frozen critics solely to obtain d(-min(Q1, Q2)/B)/da.
        let q1_grads = self.q1.backward_batch(&q1_cache, &d_q1)?;
        let q2_grads = self.q2.backward_batch(&q2_cache, &d_q2)?;

        let d_actor_out = compute_sac_actor_d_out(
            &q1_grads.dx,
            &q2_grads.dx,
            &squashed_all,
            &std_all,
            &eps_all,
            &clamp_mask,
            &self.action_low,
            &self.action_high,
            self.obs_dim,
            self.act_dim,
            bs,
            self.alpha,
        );

        let actor_grads = self.actor.backward_batch(&actor_cache, &d_actor_out)?;
        let _ = self
            .actor
            .apply_adam(&mut self.actor_opt, &actor_grads, self.max_grad_norm)?;

        Ok(((actor_loss_sum * inv_b) as f32, log_probs))
    }

    /// Trains `SAC` directly against a continuous `RustEnv` for `total_timesteps` environment steps,
    /// returning completed episode returns.
    pub fn learn_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
    ) -> OchreResult<Vec<f64>> {
        validate_continuous_env("SAC", env, self.obs_dim, self.act_dim)?;
        if total_timesteps == 0 {
            return Ok(Vec::new());
        }

        let mut obs = env.reset(None);
        let mut ep_return = 0.0f64;
        let mut episode_returns = Vec::new();

        for _ in 0..total_timesteps {
            let action = if self.total_steps < self.learning_starts {
                sample_uniform_action(&self.action_low, &self.action_high, &mut self.rng)
            } else {
                self.select_action(&obs, false)?
            };
            let (next_obs, reward, terminated, truncated) = env.step_continuous(&action)?;
            // Pass `terminated` (not `truncated`) so time-limit truncations still bootstrap.
            self.store_transition(&obs, &action, reward as f32, &next_obs, terminated)?;
            let _ = self.train_step()?;

            ep_return += reward;
            if terminated || truncated {
                episode_returns.push(ep_return);
                ep_return = 0.0;
                obs = env.reset(None);
            } else {
                obs = next_obs;
            }
        }

        Ok(episode_returns)
    }

    /// Serializes `SAC` (actor, twin critics + targets, alpha, action bounds, and `ObsNormalizer`) into `.dit` bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_SAC);
        write_usize(&mut buf, self.obs_dim);
        write_usize(&mut buf, self.act_dim);
        write_f32_vec(&mut buf, &self.action_low);
        write_f32_vec(&mut buf, &self.action_high);
        write_usize_vec(&mut buf, &self.hidden_sizes);
        write_f32(&mut buf, self.actor_lr);
        write_f32(&mut buf, self.critic_lr);
        write_f32(&mut buf, self.alpha_lr);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.tau);
        write_f32(&mut buf, self.alpha);
        write_f32(&mut buf, self.log_alpha);
        write_f32(&mut buf, self.target_entropy);
        write_bool(&mut buf, self.auto_alpha);
        write_usize(&mut buf, self.buffer_size);
        write_usize(&mut buf, self.batch_size);
        write_usize(&mut buf, self.learning_starts);
        write_opt_f32(&mut buf, self.max_grad_norm);
        write_bool(&mut buf, self.normalize_obs);
        write_u64(&mut buf, self.seed);
        write_usize(&mut buf, self.total_steps);

        self.actor.write_dit(&mut buf);
        self.q1.write_dit(&mut buf);
        self.q2.write_dit(&mut buf);
        self.q1_target.write_dit(&mut buf);
        self.q2_target.write_dit(&mut buf);
        self.obs_normalizer.write_dit(&mut buf);
        buf
    }

    /// Deserializes `SAC` from `.dit` bytes (`TAG_RL_SAC = 122`), binding networks onto `device`.
    pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, TAG_RL_SAC)?;

        let obs_dim = cur.read_usize()?;
        let act_dim = cur.read_usize()?;
        let action_low = cur.read_f32_vec()?;
        let action_high = cur.read_f32_vec()?;
        let hidden_sizes = cur.read_usize_vec()?;
        let actor_lr = cur.read_f32()?;
        let critic_lr = cur.read_f32()?;
        let alpha_lr = cur.read_f32()?;
        let gamma = cur.read_f32()?;
        let tau = cur.read_f32()?;
        let alpha = cur.read_f32()?;
        let log_alpha = cur.read_f32()?;
        let target_entropy = cur.read_f32()?;
        let auto_alpha = cur.read_bool()?;
        let buffer_size = cur.read_usize()?;
        let batch_size = cur.read_usize()?;
        let learning_starts = cur.read_usize()?;
        let max_grad_norm = read_opt_f32(&mut cur)?;
        let normalize_obs = cur.read_bool()?;
        let seed = read_u64(&mut cur)?;
        let total_steps = cur.read_usize()?;

        validate_common_config(
            "SAC",
            obs_dim,
            act_dim,
            &action_low,
            &action_high,
            &hidden_sizes,
            actor_lr,
            critic_lr,
            gamma,
            tau,
            buffer_size,
            batch_size,
            max_grad_norm,
        )
        .map_err(|_| OchreError::CorruptedDitFile)?;
        if !alpha.is_finite()
            || !log_alpha.is_finite()
            || !target_entropy.is_finite()
            || alpha < 0.0
            || !alpha_lr.is_finite()
            || alpha_lr < 0.0
        {
            return Err(OchreError::CorruptedDitFile);
        }

        let actor_out_dim = act_dim.checked_mul(2).ok_or(OchreError::CorruptedDitFile)?;
        let critic_in_dim = obs_dim
            .checked_add(act_dim)
            .ok_or(OchreError::CorruptedDitFile)?;

        let actor = RlMlp::read_dit(&mut cur, device.clone())?;
        let q1 = RlMlp::read_dit(&mut cur, device.clone())?;
        let q2 = RlMlp::read_dit(&mut cur, device.clone())?;
        let q1_target = RlMlp::read_dit(&mut cur, device.clone())?;
        let q2_target = RlMlp::read_dit(&mut cur, device.clone())?;
        let obs_normalizer = ObsNormalizer::read_dit(&mut cur)?;

        verify_mlp_dims(&actor, obs_dim, actor_out_dim)?;
        verify_mlp_dims(&q1, critic_in_dim, 1)?;
        verify_mlp_dims(&q2, critic_in_dim, 1)?;
        verify_mlp_dims(&q1_target, critic_in_dim, 1)?;
        verify_mlp_dims(&q2_target, critic_in_dim, 1)?;
        if obs_normalizer.obs_dim() != obs_dim {
            return Err(OchreError::CorruptedDitFile);
        }

        let mut rng = FastRng::new(seed);
        let replay_buffer =
            ReplayBuffer::new(buffer_size, obs_dim, act_dim, false, rng.next_u64())?;

        Ok(Self {
            obs_dim,
            act_dim,
            action_low,
            action_high,
            hidden_sizes,
            actor_lr,
            critic_lr,
            alpha_lr,
            gamma,
            tau,
            alpha,
            log_alpha,
            target_entropy,
            auto_alpha,
            buffer_size,
            batch_size,
            learning_starts,
            max_grad_norm,
            normalize_obs,
            seed,
            device,
            total_steps,
            actor,
            q1,
            q2,
            q1_target,
            q2_target,
            actor_opt: Adam::with_lr(actor_lr, 0.0)?,
            q1_opt: Adam::with_lr(critic_lr, 0.0)?,
            q2_opt: Adam::with_lr(critic_lr, 0.0)?,
            alpha_opt: Adam::with_lr(alpha_lr, 0.0)?,
            replay_buffer,
            obs_normalizer,
            rng,
        })
    }
}

// ============================================================================
// TD3: Twin Delayed Deep Deterministic Policy Gradient (TAG_RL_TD3 = 123)
// ============================================================================

/// Twin Delayed Deep Deterministic Policy Gradient (Fujimoto et al., 2018) (*≧ω≦*).
///
/// Features a deterministic `tanh`-squashed actor and target actor, clipped twin Q-critics
/// with target critics, target policy smoothing, delayed actor/target updates (`policy_delay`),
/// Gaussian exploration noise, Welford observation normalization, and `.dit` persistence.
#[derive(Clone, Debug)]
pub struct TD3 {
    obs_dim: usize,
    act_dim: usize,
    action_low: Vec<f32>,
    action_high: Vec<f32>,
    hidden_sizes: Vec<usize>,
    actor_lr: f32,
    critic_lr: f32,
    gamma: f32,
    tau: f32,
    policy_noise: f32,
    noise_clip: f32,
    exploration_noise: f32,
    policy_delay: usize,
    buffer_size: usize,
    batch_size: usize,
    learning_starts: usize,
    max_grad_norm: Option<f32>,
    normalize_obs: bool,
    seed: u64,
    device: DeviceType,
    total_steps: usize,
    update_count: usize,
    actor: RlMlp,
    actor_target: RlMlp,
    q1: RlMlp,
    q2: RlMlp,
    q1_target: RlMlp,
    q2_target: RlMlp,
    actor_opt: Adam,
    q1_opt: Adam,
    q2_opt: Adam,
    replay_buffer: ReplayBuffer,
    obs_normalizer: ObsNormalizer,
    rng: FastRng,
}

impl TD3 {
    /// Creates a new `TD3` agent with validated hyperparameters, deterministic actor, and twin Q-critics.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        act_dim: usize,
        action_low: Vec<f32>,
        action_high: Vec<f32>,
        hidden_sizes: Vec<usize>,
        actor_lr: f32,
        critic_lr: f32,
        gamma: f32,
        tau: f32,
        policy_noise: f32,
        noise_clip: f32,
        exploration_noise: f32,
        policy_delay: usize,
        buffer_size: usize,
        batch_size: usize,
        learning_starts: usize,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        validate_common_config(
            "TD3",
            obs_dim,
            act_dim,
            &action_low,
            &action_high,
            &hidden_sizes,
            actor_lr,
            critic_lr,
            gamma,
            tau,
            buffer_size,
            batch_size,
            max_grad_norm,
        )?;
        if !policy_noise.is_finite() || policy_noise < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "TD3 policy_noise={policy_noise} must be finite and >= 0 ( >_< )"
            )));
        }
        if !noise_clip.is_finite() || noise_clip < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "TD3 noise_clip={noise_clip} must be finite and >= 0 ( >_< )"
            )));
        }
        if !exploration_noise.is_finite() || exploration_noise < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "TD3 exploration_noise={exploration_noise} must be finite and >= 0 ( >_< )"
            )));
        }
        if policy_delay == 0 {
            return Err(OchreError::InvalidParameter(
                "TD3 policy_delay must be >= 1 ( >_< )".to_string(),
            ));
        }

        let critic_in_dim = obs_dim.checked_add(act_dim).ok_or_else(|| {
            OchreError::InvalidParameter("TD3 obs_dim + act_dim overflowed usize ( >_< )".into())
        })?;

        let mut rng = FastRng::new(seed);
        let actor = RlMlp::new(
            obs_dim,
            &hidden_sizes,
            act_dim,
            Activation::Relu,
            rng.next_u64(),
            device.clone(),
        )?;
        let actor_target = actor.clone();
        let q1 = RlMlp::new(
            critic_in_dim,
            &hidden_sizes,
            1,
            Activation::Relu,
            rng.next_u64(),
            device.clone(),
        )?;
        let q2 = RlMlp::new(
            critic_in_dim,
            &hidden_sizes,
            1,
            Activation::Relu,
            rng.next_u64(),
            device.clone(),
        )?;
        let q1_target = q1.clone();
        let q2_target = q2.clone();

        let replay_buffer =
            ReplayBuffer::new(buffer_size, obs_dim, act_dim, false, rng.next_u64())?;
        let obs_normalizer = build_obs_normalizer(obs_dim, normalize_obs)?;

        Ok(Self {
            obs_dim,
            act_dim,
            action_low,
            action_high,
            hidden_sizes,
            actor_lr,
            critic_lr,
            gamma,
            tau,
            policy_noise,
            noise_clip,
            exploration_noise,
            policy_delay,
            buffer_size,
            batch_size,
            learning_starts,
            max_grad_norm,
            normalize_obs,
            seed,
            device,
            total_steps: 0,
            update_count: 0,
            actor,
            actor_target,
            q1,
            q2,
            q1_target,
            q2_target,
            actor_opt: Adam::with_lr(actor_lr, 0.0)?,
            q1_opt: Adam::with_lr(critic_lr, 0.0)?,
            q2_opt: Adam::with_lr(critic_lr, 0.0)?,
            replay_buffer,
            obs_normalizer,
            rng,
        })
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    #[inline]
    pub fn act_dim(&self) -> usize {
        self.act_dim
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[inline]
    pub fn normalize_obs(&self) -> bool {
        self.normalize_obs
    }

    #[inline]
    pub fn device(&self) -> &DeviceType {
        &self.device
    }

    #[inline]
    pub fn action_low(&self) -> &[f32] {
        &self.action_low
    }

    #[inline]
    pub fn action_high(&self) -> &[f32] {
        &self.action_high
    }

    /// Selects a continuous action strictly within `[action_low, action_high]`,
    /// adding Gaussian exploration noise in normalized `[-1, 1]` space when `deterministic == false`.
    pub fn select_action(&mut self, obs: &[f32], deterministic: bool) -> OchreResult<Vec<f32>> {
        validate_obs_slice("TD3", obs, self.obs_dim)?;
        let obs_norm = self.obs_normalizer.normalize(obs);
        let raw = self.actor.forward_no_grad(&obs_norm, 1)?;
        let mut squashed: Vec<f32> = raw.iter().map(|&z| z.tanh()).collect();
        if !deterministic && self.exploration_noise > 0.0 {
            let mut i = 0;
            while i < self.act_dim {
                let (n0, n1) = self.rng.next_normal_pair();
                squashed[i] = (squashed[i] + n0 * self.exploration_noise).clamp(-1.0, 1.0);
                if i + 1 < self.act_dim {
                    squashed[i + 1] =
                        (squashed[i + 1] + n1 * self.exploration_noise).clamp(-1.0, 1.0);
                }
                i += 2;
            }
        }
        Ok(scale_and_clamp(
            &squashed,
            &self.action_low,
            &self.action_high,
        ))
    }

    /// Deterministic batch inference returning scaled `tanh(actor(obs))` actions `[batch * act_dim]`.
    pub fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        validate_obs_batch("TD3", obs, batch, self.obs_dim)?;
        let obs_norm = self.obs_normalizer.normalize_batch(obs, batch);
        let raw = self.actor.forward_no_grad(&obs_norm, batch)?;
        let mut actions = Vec::with_capacity(batch * self.act_dim);
        let mut squashed_row = vec![0.0f32; self.act_dim];
        for b in 0..batch {
            let row = &raw[b * self.act_dim..(b + 1) * self.act_dim];
            for (dst, &z) in squashed_row.iter_mut().zip(row.iter()) {
                *dst = z.tanh();
            }
            let scaled = scale_and_clamp(&squashed_row, &self.action_low, &self.action_high);
            actions.extend_from_slice(&scaled);
        }
        Ok(actions)
    }

    /// Stores a single environment transition in the replay buffer and updates `ObsNormalizer`.
    pub fn store_transition(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        next_obs: &[f32],
        done: bool,
    ) -> OchreResult<()> {
        validate_transition(
            "TD3",
            obs,
            action,
            reward,
            next_obs,
            self.obs_dim,
            self.act_dim,
        )?;
        self.replay_buffer
            .push(obs, action, reward, next_obs, done)?;
        self.obs_normalizer.update(obs)?;
        self.total_steps = self.total_steps.saturating_add(1);
        Ok(())
    }

    /// Performs one off-policy TD3 update returning `Some((critic_loss, optional_actor_loss))`
    /// once `replay_buffer.len() >= batch_size` and `total_steps >= learning_starts`.
    ///
    /// Actor and target networks update every `policy_delay` critic updates.
    pub fn train_step(&mut self) -> OchreResult<Option<(f32, Option<f32>)>> {
        if self.replay_buffer.len() < self.batch_size || self.total_steps < self.learning_starts {
            return Ok(None);
        }

        let batch = self.replay_buffer.sample(self.batch_size)?;
        let bs = batch.batch_size;
        let obs_norm = self.obs_normalizer.normalize_batch(&batch.obs, bs);
        let next_obs_norm = self.obs_normalizer.normalize_batch(&batch.next_obs, bs);

        // 1. Target policy smoothing + clipped double-Q Bellman targets.
        let next_raw = self.actor_target.forward_no_grad(&next_obs_norm, bs)?;
        let mut next_actions = Vec::with_capacity(bs * self.act_dim);
        let mut smoothed_row = vec![0.0f32; self.act_dim];
        for b in 0..bs {
            let row = &next_raw[b * self.act_dim..(b + 1) * self.act_dim];
            let mut d = 0;
            while d < self.act_dim {
                let (n0, n1) = self.rng.next_normal_pair();
                let eps0 = (n0 * self.policy_noise).clamp(-self.noise_clip, self.noise_clip);
                smoothed_row[d] = (row[d].tanh() + eps0).clamp(-1.0, 1.0);
                if d + 1 < self.act_dim {
                    let eps1 = (n1 * self.policy_noise).clamp(-self.noise_clip, self.noise_clip);
                    smoothed_row[d + 1] = (row[d + 1].tanh() + eps1).clamp(-1.0, 1.0);
                }
                d += 2;
            }
            let scaled = scale_and_clamp(&smoothed_row, &self.action_low, &self.action_high);
            next_actions.extend_from_slice(&scaled);
        }

        let next_sa = concat_obs_actions(
            &next_obs_norm,
            &next_actions,
            bs,
            self.obs_dim,
            self.act_dim,
        );
        let q1_next = self.q1_target.forward_no_grad(&next_sa, bs)?;
        let q2_next = self.q2_target.forward_no_grad(&next_sa, bs)?;

        let mut targets = Vec::with_capacity(bs);
        for b in 0..bs {
            let min_q_next = q1_next[b].min(q2_next[b]);
            targets.push(batch.rewards[b] + self.gamma * (1.0 - batch.dones[b]) * min_q_next);
        }

        // 2. Update twin Q-critics.
        let sa = concat_obs_actions(&obs_norm, &batch.actions, bs, self.obs_dim, self.act_dim);
        let q1_loss = update_critic_mse(
            &mut self.q1,
            &mut self.q1_opt,
            &sa,
            bs,
            &targets,
            self.max_grad_norm,
        )?;
        let q2_loss = update_critic_mse(
            &mut self.q2,
            &mut self.q2_opt,
            &sa,
            bs,
            &targets,
            self.max_grad_norm,
        )?;
        let critic_loss = 0.5 * (q1_loss + q2_loss);

        self.update_count = self.update_count.saturating_add(1);

        // 3. Delayed deterministic policy gradient + Polyak target updates.
        let actor_loss = if self.update_count.is_multiple_of(self.policy_delay) {
            let loss = self.update_actor_batch(&obs_norm, bs)?;
            self.actor_target.soft_update_from(&self.actor, self.tau)?;
            self.q1_target.soft_update_from(&self.q1, self.tau)?;
            self.q2_target.soft_update_from(&self.q2, self.tau)?;
            Some(loss)
        } else {
            None
        };

        Ok(Some((critic_loss, actor_loss)))
    }

    /// Backpropagates `-mean(Q1(s, mu(s)))` through `q1`'s action slice, action scaling,
    /// `d(tanh(z))/dz = 1 - tanh(z)^2`, and updates `self.actor` via Adam.
    fn update_actor_batch(&mut self, obs_norm: &[f32], bs: usize) -> OchreResult<f32> {
        let actor_cache = self.actor.forward_batch(obs_norm, bs)?;
        let total_act = bs * self.act_dim;
        let mut squashed_all = Vec::with_capacity(total_act);
        let mut scaled_all = Vec::with_capacity(total_act);
        let mut squashed_row = vec![0.0f32; self.act_dim];

        for b in 0..bs {
            let row = &actor_cache.output[b * self.act_dim..(b + 1) * self.act_dim];
            for (dst, &z) in squashed_row.iter_mut().zip(row.iter()) {
                *dst = z.tanh();
            }
            let scaled = scale_and_clamp(&squashed_row, &self.action_low, &self.action_high);
            squashed_all.extend_from_slice(&squashed_row);
            scaled_all.extend_from_slice(&scaled);
        }

        let sa_actor = concat_obs_actions(obs_norm, &scaled_all, bs, self.obs_dim, self.act_dim);
        let q1_cache = self.q1.forward_batch(&sa_actor, bs)?;

        let inv_b = 1.0f64 / (bs as f64);
        let actor_loss = (-q1_cache.output.iter().map(|&q| q as f64).sum::<f64>() * inv_b) as f32;
        let d_q1 = vec![(-inv_b) as f32; bs];
        // Backprop through frozen q1 solely for dx w.r.t. action slice.
        let q1_grads = self.q1.backward_batch(&q1_cache, &d_q1)?;

        let d_actor_out = compute_td3_actor_d_out(
            &q1_grads.dx,
            &squashed_all,
            &self.action_low,
            &self.action_high,
            self.obs_dim,
            self.act_dim,
            bs,
        );

        let actor_grads = self.actor.backward_batch(&actor_cache, &d_actor_out)?;
        let _ = self
            .actor
            .apply_adam(&mut self.actor_opt, &actor_grads, self.max_grad_norm)?;
        Ok(actor_loss)
    }

    /// Trains `TD3` directly against a continuous `RustEnv` for `total_timesteps` environment steps,
    /// returning completed episode returns.
    pub fn learn_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
    ) -> OchreResult<Vec<f64>> {
        validate_continuous_env("TD3", env, self.obs_dim, self.act_dim)?;
        if total_timesteps == 0 {
            return Ok(Vec::new());
        }

        let mut obs = env.reset(None);
        let mut ep_return = 0.0f64;
        let mut episode_returns = Vec::new();

        for _ in 0..total_timesteps {
            let action = if self.total_steps < self.learning_starts {
                sample_uniform_action(&self.action_low, &self.action_high, &mut self.rng)
            } else {
                self.select_action(&obs, false)?
            };
            let (next_obs, reward, terminated, truncated) = env.step_continuous(&action)?;
            self.store_transition(&obs, &action, reward as f32, &next_obs, terminated)?;
            let _ = self.train_step()?;

            ep_return += reward;
            if terminated || truncated {
                episode_returns.push(ep_return);
                ep_return = 0.0;
                obs = env.reset(None);
            } else {
                obs = next_obs;
            }
        }

        Ok(episode_returns)
    }

    /// Serializes `TD3` (actor + target, twin critics + targets, action bounds, and `ObsNormalizer`) into `.dit` bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RL_TD3);
        write_usize(&mut buf, self.obs_dim);
        write_usize(&mut buf, self.act_dim);
        write_f32_vec(&mut buf, &self.action_low);
        write_f32_vec(&mut buf, &self.action_high);
        write_usize_vec(&mut buf, &self.hidden_sizes);
        write_f32(&mut buf, self.actor_lr);
        write_f32(&mut buf, self.critic_lr);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.tau);
        write_f32(&mut buf, self.policy_noise);
        write_f32(&mut buf, self.noise_clip);
        write_f32(&mut buf, self.exploration_noise);
        write_usize(&mut buf, self.policy_delay);
        write_usize(&mut buf, self.buffer_size);
        write_usize(&mut buf, self.batch_size);
        write_usize(&mut buf, self.learning_starts);
        write_opt_f32(&mut buf, self.max_grad_norm);
        write_bool(&mut buf, self.normalize_obs);
        write_u64(&mut buf, self.seed);
        write_usize(&mut buf, self.total_steps);
        write_usize(&mut buf, self.update_count);

        self.actor.write_dit(&mut buf);
        self.actor_target.write_dit(&mut buf);
        self.q1.write_dit(&mut buf);
        self.q2.write_dit(&mut buf);
        self.q1_target.write_dit(&mut buf);
        self.q2_target.write_dit(&mut buf);
        self.obs_normalizer.write_dit(&mut buf);
        buf
    }

    /// Deserializes `TD3` from `.dit` bytes (`TAG_RL_TD3 = 123`), binding networks onto `device`.
    pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, TAG_RL_TD3)?;

        let obs_dim = cur.read_usize()?;
        let act_dim = cur.read_usize()?;
        let action_low = cur.read_f32_vec()?;
        let action_high = cur.read_f32_vec()?;
        let hidden_sizes = cur.read_usize_vec()?;
        let actor_lr = cur.read_f32()?;
        let critic_lr = cur.read_f32()?;
        let gamma = cur.read_f32()?;
        let tau = cur.read_f32()?;
        let policy_noise = cur.read_f32()?;
        let noise_clip = cur.read_f32()?;
        let exploration_noise = cur.read_f32()?;
        let policy_delay = cur.read_usize()?;
        let buffer_size = cur.read_usize()?;
        let batch_size = cur.read_usize()?;
        let learning_starts = cur.read_usize()?;
        let max_grad_norm = read_opt_f32(&mut cur)?;
        let normalize_obs = cur.read_bool()?;
        let seed = read_u64(&mut cur)?;
        let total_steps = cur.read_usize()?;
        let update_count = cur.read_usize()?;

        validate_common_config(
            "TD3",
            obs_dim,
            act_dim,
            &action_low,
            &action_high,
            &hidden_sizes,
            actor_lr,
            critic_lr,
            gamma,
            tau,
            buffer_size,
            batch_size,
            max_grad_norm,
        )
        .map_err(|_| OchreError::CorruptedDitFile)?;
        if !policy_noise.is_finite()
            || policy_noise < 0.0
            || !noise_clip.is_finite()
            || noise_clip < 0.0
            || !exploration_noise.is_finite()
            || exploration_noise < 0.0
            || policy_delay == 0
        {
            return Err(OchreError::CorruptedDitFile);
        }

        let critic_in_dim = obs_dim
            .checked_add(act_dim)
            .ok_or(OchreError::CorruptedDitFile)?;

        let actor = RlMlp::read_dit(&mut cur, device.clone())?;
        let actor_target = RlMlp::read_dit(&mut cur, device.clone())?;
        let q1 = RlMlp::read_dit(&mut cur, device.clone())?;
        let q2 = RlMlp::read_dit(&mut cur, device.clone())?;
        let q1_target = RlMlp::read_dit(&mut cur, device.clone())?;
        let q2_target = RlMlp::read_dit(&mut cur, device.clone())?;
        let obs_normalizer = ObsNormalizer::read_dit(&mut cur)?;

        verify_mlp_dims(&actor, obs_dim, act_dim)?;
        verify_mlp_dims(&actor_target, obs_dim, act_dim)?;
        verify_mlp_dims(&q1, critic_in_dim, 1)?;
        verify_mlp_dims(&q2, critic_in_dim, 1)?;
        verify_mlp_dims(&q1_target, critic_in_dim, 1)?;
        verify_mlp_dims(&q2_target, critic_in_dim, 1)?;
        if obs_normalizer.obs_dim() != obs_dim {
            return Err(OchreError::CorruptedDitFile);
        }

        let mut rng = FastRng::new(seed);
        let replay_buffer =
            ReplayBuffer::new(buffer_size, obs_dim, act_dim, false, rng.next_u64())?;

        Ok(Self {
            obs_dim,
            act_dim,
            action_low,
            action_high,
            hidden_sizes,
            actor_lr,
            critic_lr,
            gamma,
            tau,
            policy_noise,
            noise_clip,
            exploration_noise,
            policy_delay,
            buffer_size,
            batch_size,
            learning_starts,
            max_grad_norm,
            normalize_obs,
            seed,
            device,
            total_steps,
            update_count,
            actor,
            actor_target,
            q1,
            q2,
            q1_target,
            q2_target,
            actor_opt: Adam::with_lr(actor_lr, 0.0)?,
            q1_opt: Adam::with_lr(critic_lr, 0.0)?,
            q2_opt: Adam::with_lr(critic_lr, 0.0)?,
            replay_buffer,
            obs_normalizer,
            rng,
        })
    }
}

// ============================================================================
// Unit Tests (＾▽＾)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::envs::{CartPole, Pendulum};
    use crate::rl::networks::unscale_action;

    fn assert_actions_in_bounds(actions: &[f32], low: &[f32], high: &[f32]) {
        let act_dim = low.len();
        assert_eq!(actions.len() % act_dim, 0);
        for row in actions.chunks_exact(act_dim) {
            for d in 0..act_dim {
                assert!(row[d].is_finite(), "action[{d}] must be finite");
                assert!(
                    row[d] >= low[d] && row[d] <= high[d],
                    "action[{d}]={} outside [{}, {}]",
                    row[d],
                    low[d],
                    high[d]
                );
            }
        }
    }

    #[test]
    fn test_sac_fixed_alpha_pendulum_smoke_and_bounds() {
        let mut env = Pendulum::new(100, 1, 42).unwrap();
        let (low, high) = env.action_bounds().unwrap();
        let mut sac = SAC::new(
            env.obs_dim(),
            env.act_dim(),
            low.clone(),
            high.clone(),
            vec![32, 32],
            3e-4,
            3e-4,
            3e-4,
            0.99,
            0.005,
            0.2,
            false,
            1000,
            16,
            24,
            Some(5.0),
            false,
            7,
            DeviceType::Cpu,
        )
        .unwrap();

        assert_eq!(sac.obs_dim(), 3);
        assert_eq!(sac.act_dim(), 1);
        assert!((sac.alpha() - 0.2).abs() < 1e-6);
        assert_eq!(sac.total_steps(), 0);
        assert!(!sac.normalize_obs());
        assert_eq!(sac.device(), &DeviceType::Cpu);
        assert_eq!(sac.action_low(), low.as_slice());
        assert_eq!(sac.action_high(), high.as_slice());

        // Before learning_starts, train_step returns Ok(None).
        let obs = env.reset(Some(42));
        let act = sac.select_action(&obs, false).unwrap();
        assert_actions_in_bounds(&act, &low, &high);
        let unscaled = unscale_action(&act, &low, &high);
        assert!(unscaled[0] >= -1.0001 && unscaled[0] <= 1.0001);
        assert!(sac.train_step().unwrap().is_none());

        let returns = sac.learn_rust_env(&mut env, 250).unwrap();
        assert_eq!(returns.len(), 2);
        assert!(returns.iter().all(|r| r.is_finite()));
        assert_eq!(sac.total_steps(), 250);
        // Fixed alpha must not change.
        assert!((sac.alpha() - 0.2).abs() < 1e-6);

        // Additional explicit train_step produces finite losses.
        let (critic_loss, actor_loss, alpha) = sac.train_step().unwrap().unwrap();
        assert!(critic_loss.is_finite() && critic_loss >= 0.0);
        assert!(actor_loss.is_finite());
        assert!((alpha - 0.2).abs() < 1e-6);

        // Deterministic & stochastic actions remain strictly within [-2.0, 2.0].
        for _ in 0..32 {
            let det = sac.select_action(&obs, true).unwrap();
            let sto = sac.select_action(&obs, false).unwrap();
            assert_actions_in_bounds(&det, &low, &high);
            assert_actions_in_bounds(&sto, &low, &high);
        }
        let batch_obs = vec![1.0, 0.0, 0.0, -1.0, 0.0, 2.5, 0.0, 1.0, -3.0];
        let preds = sac.predict_batch(&batch_obs, 3).unwrap();
        assert_eq!(preds.len(), 3);
        assert_actions_in_bounds(&preds, &low, &high);
    }

    #[test]
    fn test_sac_auto_alpha_adapts_and_dit_roundtrip_with_normalizer() {
        let mut env = Pendulum::new(50, 1, 99).unwrap();
        let (low, high) = env.action_bounds().unwrap();
        let init_alpha = 0.5f32;
        let mut sac = SAC::new(
            3,
            1,
            low.clone(),
            high.clone(),
            vec![24, 24],
            1e-3,
            1e-3,
            5e-3,
            0.99,
            0.01,
            init_alpha,
            true,
            500,
            16,
            20,
            Some(10.0),
            true,
            123,
            DeviceType::Cpu,
        )
        .unwrap();

        assert!(sac.normalize_obs());
        let returns = sac.learn_rust_env(&mut env, 120).unwrap();
        assert_eq!(returns.len(), 2);
        assert!(sac.alpha().is_finite() && sac.alpha() > 0.0);
        assert!(
            (sac.alpha() - init_alpha).abs() > 1e-4,
            "auto_alpha should adapt from {init_alpha}, got {}",
            sac.alpha()
        );

        let test_obs = vec![0.6, 0.8, -1.2, -0.5, 0.866, 3.1, 0.0, -1.0, 0.4];
        let before = sac.predict_batch(&test_obs, 3).unwrap();
        assert_actions_in_bounds(&before, &low, &high);

        let bytes = sac.to_bytes();
        assert_eq!(&bytes[..4], b"DIT\x01");
        assert_eq!(bytes[4], TAG_RL_SAC);

        let restored = SAC::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(restored.obs_dim(), sac.obs_dim());
        assert_eq!(restored.act_dim(), sac.act_dim());
        assert_eq!(restored.total_steps(), sac.total_steps());
        assert_eq!(restored.normalize_obs(), sac.normalize_obs());
        assert!((restored.alpha() - sac.alpha()).abs() < 1e-7);
        assert_eq!(restored.action_low(), sac.action_low());
        assert_eq!(restored.action_high(), sac.action_high());

        let after = restored.predict_batch(&test_obs, 3).unwrap();
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(after.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "SAC .dit roundtrip mismatch: {a} vs {b}"
            );
        }

        // Wrong tag must fail cleanly.
        assert!(TD3::from_bytes(&bytes, DeviceType::Cpu).is_err());
    }

    #[test]
    fn test_sac_reparameterized_actor_gradient_matches_finite_diff() {
        let obs_dim = 3;
        let act_dim = 2;
        let low = vec![-2.0, 0.0];
        let high = vec![2.0, 4.0];
        let alpha = 0.35f32;
        let sac = SAC::new(
            obs_dim,
            act_dim,
            low.clone(),
            high.clone(),
            vec![8],
            1e-3,
            1e-3,
            1e-3,
            0.99,
            0.005,
            alpha,
            false,
            64,
            4,
            4,
            None,
            false,
            55,
            DeviceType::Cpu,
        )
        .unwrap();

        let obs = vec![0.4f32, -0.7, 1.1, -0.2, 0.9, -0.5];
        let bs = 2usize;
        let eps_fixed = vec![0.35f32, -0.62, -0.18, 0.84];

        let eval_loss = |actor_out: &[f32]| -> f64 {
            let stride = act_dim * 2;
            let mut scaled_all = Vec::with_capacity(bs * act_dim);
            let mut lps = Vec::with_capacity(bs);
            let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
            for b in 0..bs {
                let mut lp = 0.0f64;
                for d in 0..act_dim {
                    let mean = actor_out[b * stride + d] as f64;
                    let ls = actor_out[b * stride + act_dim + d]
                        .clamp(SAC_LOG_STD_MIN, SAC_LOG_STD_MAX)
                        as f64;
                    let e = eps_fixed[b * act_dim + d] as f64;
                    let u = mean + ls.exp() * e;
                    let y = u.tanh();
                    let half = 0.5 * ((high[d] - low[d]) as f64);
                    let mid = 0.5 * ((high[d] + low[d]) as f64);
                    scaled_all.push((mid + half * y) as f32);
                    lp += -0.5 * e * e
                        - ls
                        - half_log_2pi
                        - (1.0 - y * y + SQUASHED_JACOBIAN_EPS).ln();
                }
                lps.push(lp);
            }
            let sa = concat_obs_actions(&obs, &scaled_all, bs, obs_dim, act_dim);
            let q1 = sac.q1.forward_no_grad(&sa, bs).unwrap();
            let q2 = sac.q2.forward_no_grad(&sa, bs).unwrap();
            let mut sum = 0.0f64;
            for b in 0..bs {
                sum += (alpha as f64) * lps[b] - (q1[b].min(q2[b]) as f64);
            }
            sum / (bs as f64)
        };

        let actor_cache = sac.actor.forward_batch(&obs, bs).unwrap();
        let actor_out = actor_cache.output.clone();

        // Analytical d_actor_out matching SAC::update_actor_batch
        let stride = act_dim * 2;
        let mut squashed_all = Vec::new();
        let mut scaled_all = Vec::new();
        let mut std_all = Vec::new();
        for b in 0..bs {
            for d in 0..act_dim {
                let mean = actor_out[b * stride + d] as f64;
                let ls = actor_out[b * stride + act_dim + d].clamp(SAC_LOG_STD_MIN, SAC_LOG_STD_MAX)
                    as f64;
                let std = ls.exp();
                let e = eps_fixed[b * act_dim + d] as f64;
                let y = (mean + std * e).tanh();
                let half = 0.5 * ((high[d] - low[d]) as f64);
                let mid = 0.5 * ((high[d] + low[d]) as f64);
                std_all.push(std as f32);
                squashed_all.push(y as f32);
                scaled_all.push((mid + half * y) as f32);
            }
        }
        let sa = concat_obs_actions(&obs, &scaled_all, bs, obs_dim, act_dim);
        let q1_cache = sac.q1.forward_batch(&sa, bs).unwrap();
        let q2_cache = sac.q2.forward_batch(&sa, bs).unwrap();
        let mut d_q1 = vec![0.0f32; bs];
        let mut d_q2 = vec![0.0f32; bs];
        for b in 0..bs {
            if q1_cache.output[b] <= q2_cache.output[b] {
                d_q1[b] = -1.0 / (bs as f32);
            } else {
                d_q2[b] = -1.0 / (bs as f32);
            }
        }
        let g1 = sac.q1.backward_batch(&q1_cache, &d_q1).unwrap();
        let g2 = sac.q2.backward_batch(&q2_cache, &d_q2).unwrap();
        let clamp_mask = vec![true; bs * act_dim];
        let analytic = compute_sac_actor_d_out(
            &g1.dx,
            &g2.dx,
            &squashed_all,
            &std_all,
            &eps_fixed,
            &clamp_mask,
            &low,
            &high,
            obs_dim,
            act_dim,
            bs,
            alpha,
        );

        let eps_fd = 1e-3f32;
        for i in 0..actor_out.len() {
            let mut plus = actor_out.clone();
            let mut minus = actor_out.clone();
            plus[i] += eps_fd;
            minus[i] -= eps_fd;
            let fd = ((eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps_fd as f64)) as f32;
            let diff = (analytic[i] - fd).abs();
            assert!(
                diff < 2e-3,
                "SAC actor grad mismatch at idx {i}: analytic={} vs fd={fd} (diff={diff})",
                analytic[i]
            );
        }
    }

    #[test]
    fn test_td3_deterministic_actor_gradient_matches_finite_diff() {
        let obs_dim = 3;
        let act_dim = 2;
        let low = vec![-2.0, -1.0];
        let high = vec![2.0, 5.0];
        let td3 = TD3::new(
            obs_dim,
            act_dim,
            low.clone(),
            high.clone(),
            vec![8],
            1e-3,
            1e-3,
            0.99,
            0.005,
            0.2,
            0.5,
            0.1,
            2,
            64,
            4,
            4,
            None,
            false,
            88,
            DeviceType::Cpu,
        )
        .unwrap();

        let obs = vec![0.3f32, -0.5, 0.9, -0.8, 0.2, -0.4];
        let bs = 2usize;
        let actor_cache = td3.actor.forward_batch(&obs, bs).unwrap();
        let z = actor_cache.output.clone();

        let eval_loss = |raw_z: &[f32]| -> f64 {
            let mut scaled = Vec::with_capacity(bs * act_dim);
            for b in 0..bs {
                let row: Vec<f32> = raw_z[b * act_dim..(b + 1) * act_dim]
                    .iter()
                    .map(|&v| v.tanh())
                    .collect();
                scaled.extend_from_slice(&scale_and_clamp(&row, &low, &high));
            }
            let sa = concat_obs_actions(&obs, &scaled, bs, obs_dim, act_dim);
            let q1 = td3.q1.forward_no_grad(&sa, bs).unwrap();
            -q1.iter().map(|&v| v as f64).sum::<f64>() / (bs as f64)
        };

        let squashed: Vec<f32> = z.iter().map(|&v| v.tanh()).collect();
        let mut scaled = Vec::with_capacity(bs * act_dim);
        for b in 0..bs {
            scaled.extend_from_slice(&scale_and_clamp(
                &squashed[b * act_dim..(b + 1) * act_dim],
                &low,
                &high,
            ));
        }
        let sa = concat_obs_actions(&obs, &scaled, bs, obs_dim, act_dim);
        let q1_cache = td3.q1.forward_batch(&sa, bs).unwrap();
        let d_q1 = vec![-1.0 / (bs as f32); bs];
        let q1_grads = td3.q1.backward_batch(&q1_cache, &d_q1).unwrap();
        let analytic =
            compute_td3_actor_d_out(&q1_grads.dx, &squashed, &low, &high, obs_dim, act_dim, bs);

        let eps_fd = 1e-3f32;
        for i in 0..z.len() {
            let mut plus = z.clone();
            let mut minus = z.clone();
            plus[i] += eps_fd;
            minus[i] -= eps_fd;
            let fd = ((eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps_fd as f64)) as f32;
            let diff = (analytic[i] - fd).abs();
            assert!(
                diff < 2e-3,
                "TD3 actor grad mismatch at idx {i}: analytic={} vs fd={fd} (diff={diff})",
                analytic[i]
            );
        }
    }

    #[test]
    fn test_td3_pendulum_delayed_updates_bounds_and_dit_roundtrip() {
        let mut env = Pendulum::new(50, 1, 17).unwrap();
        let (low, high) = env.action_bounds().unwrap();
        let mut td3 = TD3::new(
            3,
            1,
            low.clone(),
            high.clone(),
            vec![24, 24],
            1e-3,
            1e-3,
            0.99,
            0.005,
            0.2,
            0.5,
            0.1,
            2,
            500,
            16,
            20,
            Some(5.0),
            true,
            77,
            DeviceType::Cpu,
        )
        .unwrap();

        assert_eq!(td3.obs_dim(), 3);
        assert_eq!(td3.act_dim(), 1);
        assert_eq!(td3.total_steps(), 0);
        assert!(td3.normalize_obs());
        assert_eq!(td3.device(), &DeviceType::Cpu);
        assert_eq!(td3.action_low(), low.as_slice());
        assert_eq!(td3.action_high(), high.as_slice());

        // Populate buffer to learning_starts and verify delayed actor update schedule (policy_delay = 2).
        let mut obs = env.reset(Some(17));
        for _ in 0..20 {
            let act = td3.select_action(&obs, false).unwrap();
            assert_actions_in_bounds(&act, &low, &high);
            let (next_obs, reward, terminated, _truncated) = env.step_continuous(&act).unwrap();
            td3.store_transition(&obs, &act, reward as f32, &next_obs, terminated)
                .unwrap();
            obs = next_obs;
        }
        assert_eq!(td3.total_steps(), 20);

        let (c1, a1) = td3.train_step().unwrap().unwrap();
        assert!(c1.is_finite() && c1 >= 0.0);
        assert!(a1.is_none(), "actor must NOT update on odd critic step 1");

        let (c2, a2) = td3.train_step().unwrap().unwrap();
        assert!(c2.is_finite() && c2 >= 0.0);
        assert!(
            a2.is_some_and(f32::is_finite),
            "actor MUST update on even critic step 2"
        );

        let (c3, a3) = td3.train_step().unwrap().unwrap();
        assert!(c3.is_finite() && c3 >= 0.0);
        assert!(a3.is_none(), "actor must NOT update on odd critic step 3");

        let (c4, a4) = td3.train_step().unwrap().unwrap();
        assert!(c4.is_finite() && c4 >= 0.0);
        assert!(
            a4.is_some_and(f32::is_finite),
            "actor MUST update on even critic step 4"
        );

        // Full Pendulum training loop
        let returns = td3.learn_rust_env(&mut env, 120).unwrap();
        assert!(returns.len() >= 2);
        assert!(returns.iter().all(|r| r.is_finite()));
        assert_eq!(td3.total_steps(), 140);

        // Strict bounds check on batch and single predictions
        let test_obs = vec![1.0, 0.0, 0.5, -0.7, 0.714, -2.5, 0.2, -0.98, 4.0];
        let before = td3.predict_batch(&test_obs, 3).unwrap();
        assert_actions_in_bounds(&before, &low, &high);

        // .dit roundtrip parity with ObsNormalizer enabled
        let bytes = td3.to_bytes();
        assert_eq!(&bytes[..4], b"DIT\x01");
        assert_eq!(bytes[4], TAG_RL_TD3);

        let restored = TD3::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(restored.obs_dim(), td3.obs_dim());
        assert_eq!(restored.act_dim(), td3.act_dim());
        assert_eq!(restored.total_steps(), td3.total_steps());
        assert_eq!(restored.normalize_obs(), td3.normalize_obs());
        assert_eq!(restored.action_low(), td3.action_low());
        assert_eq!(restored.action_high(), td3.action_high());

        let after = restored.predict_batch(&test_obs, 3).unwrap();
        for (a, b) in before.iter().zip(after.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "TD3 .dit roundtrip mismatch: {a} vs {b}"
            );
        }

        // Cross-tag mismatch must fail cleanly.
        assert!(SAC::from_bytes(&bytes, DeviceType::Cpu).is_err());
    }

    #[test]
    fn test_validation_rejects_bad_configs_and_discrete_envs() {
        assert!(
            SAC::new(
                3,
                1,
                vec![2.0],
                vec![-2.0],
                vec![16],
                3e-4,
                3e-4,
                3e-4,
                0.99,
                0.005,
                0.2,
                true,
                100,
                16,
                16,
                None,
                false,
                1,
                DeviceType::Cpu,
            )
            .is_err()
        );
        assert!(
            TD3::new(
                3,
                1,
                vec![-2.0],
                vec![2.0],
                vec![16],
                3e-4,
                3e-4,
                0.99,
                0.005,
                0.2,
                0.5,
                0.1,
                0,
                100,
                16,
                16,
                None,
                false,
                1,
                DeviceType::Cpu,
            )
            .is_err()
        );

        let mut cartpole = CartPole::new(100, 1, 1).unwrap();
        let mut sac = SAC::new(
            4,
            2,
            vec![-1.0, -1.0],
            vec![1.0, 1.0],
            vec![16],
            3e-4,
            3e-4,
            3e-4,
            0.99,
            0.005,
            0.2,
            false,
            100,
            8,
            8,
            None,
            false,
            1,
            DeviceType::Cpu,
        )
        .unwrap();
        assert!(sac.learn_rust_env(&mut cartpole, 10).is_err());
    }
}
