// OchreML Value-Based Deep Reinforcement Learning Module (＾▽＾)
// Implements DQN (TAG 116), DoubleDQN (TAG 117), and DuelingDQN (TAG 118)
// over a shared DRY core supporting Huber/MSE loss, PER, Polyak/hard target updates,
// Welford ObsNormalizer, zero-GIL RustEnv training, and .dit persistence.

use crate::device::DeviceType;
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_f32, write_header, write_usize,
    write_usize_vec,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::optim::Adam;
use crate::nn::tensor::FastRng;
use crate::rl::buffers::{PrioritizedReplayBuffer, ReplayBuffer};
use crate::rl::envs::{RustEnv, next_usize};
use crate::rl::networks::{Activation, DuelingCache, DuelingQNet, MlpCache, ObsNormalizer, RlMlp};
use crate::rl::{TAG_RL_DOUBLE_DQN, TAG_RL_DQN, TAG_RL_DUELING_DQN};

const DEFAULT_HIDDEN_SIZES: [usize; 2] = [64, 64];
const OBS_NORM_CLIP: f32 = 10.0;
const OBS_NORM_EPS: f32 = 1e-8;
const PER_BETA_ANNEAL_STEPS: f64 = 10_000.0;

/// DQN architectural and target-computation variant (*≧ω≦*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DqnVariant {
    /// Vanilla DQN (Mnih et al., 2015) with `RlMlp` and standard target maximization.
    Standard,
    /// Double DQN (van Hasselt et al., 2016) decoupling action selection (online) from evaluation (target).
    Double,
    /// Dueling DQN (Wang et al., 2016) with `DuelingQNet` value/advantage streams and Double-Q targets.
    Dueling,
}

impl DqnVariant {
    #[inline]
    const fn name(self) -> &'static str {
        match self {
            Self::Standard => "DQN",
            Self::Double => "DoubleDQN",
            Self::Dueling => "DuelingDQN",
        }
    }

    #[inline]
    const fn dit_tag(self) -> u8 {
        match self {
            Self::Standard => TAG_RL_DQN,
            Self::Double => TAG_RL_DOUBLE_DQN,
            Self::Dueling => TAG_RL_DUELING_DQN,
        }
    }

    #[inline]
    const fn is_dueling(self) -> bool {
        matches!(self, Self::Dueling)
    }

    #[inline]
    const fn uses_double_target(self) -> bool {
        matches!(self, Self::Double | Self::Dueling)
    }
}

// ============================================================================
// Internal Q-Network & Replay Buffer Abstractions
// ============================================================================

enum QNetCache {
    Mlp(MlpCache),
    Dueling(DuelingCache),
}

impl QNetCache {
    #[inline]
    fn output(&self) -> &[f32] {
        match self {
            Self::Mlp(c) => &c.output,
            Self::Dueling(c) => &c.output,
        }
    }
}

#[derive(Clone, Debug)]
enum QNetwork {
    Mlp(RlMlp),
    Dueling(Box<DuelingQNet>),
}

impl QNetwork {
    fn new(
        is_dueling: bool,
        obs_dim: usize,
        hidden_sizes: &[usize],
        n_actions: usize,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        if is_dueling {
            Ok(Self::Dueling(Box::new(DuelingQNet::new(
                obs_dim,
                hidden_sizes,
                n_actions,
                Activation::Relu,
                seed,
                device,
            )?)))
        } else {
            Ok(Self::Mlp(RlMlp::new(
                obs_dim,
                hidden_sizes,
                n_actions,
                Activation::Relu,
                seed,
                device,
            )?))
        }
    }

    fn forward_batch(&self, x: &[f32], batch: usize) -> OchreResult<QNetCache> {
        match self {
            Self::Mlp(net) => Ok(QNetCache::Mlp(net.forward_batch(x, batch)?)),
            Self::Dueling(net) => Ok(QNetCache::Dueling(net.forward_batch(x, batch)?)),
        }
    }

    fn forward_no_grad(&self, x: &[f32], batch: usize) -> OchreResult<Vec<f32>> {
        match self {
            Self::Mlp(net) => net.forward_no_grad(x, batch),
            Self::Dueling(net) => net.forward_no_grad(x, batch),
        }
    }

    fn backward_and_apply(
        &mut self,
        opt: &mut Adam,
        cache: &QNetCache,
        d_out: &[f32],
        max_grad_norm: Option<f32>,
    ) -> OchreResult<f32> {
        match (self, cache) {
            (Self::Mlp(net), QNetCache::Mlp(c)) => {
                let grads = net.backward_batch(c, d_out)?;
                net.apply_adam(opt, &grads, max_grad_norm)
            }
            (Self::Dueling(net), QNetCache::Dueling(c)) => {
                let grads = net.backward_batch(c, d_out)?;
                net.apply_adam(opt, &grads, max_grad_norm)
            }
            _ => Err(OchreError::InvalidParameter(
                "QNetwork cache variant mismatch during backward pass ( >_< )".to_string(),
            )),
        }
    }

    fn copy_from(&mut self, other: &Self) -> OchreResult<()> {
        match (self, other) {
            (Self::Mlp(dst), Self::Mlp(src)) => dst.copy_from(src),
            (Self::Dueling(dst), Self::Dueling(src)) => dst.copy_from(src),
            _ => Err(OchreError::InvalidParameter(
                "QNetwork variant mismatch during hard target copy ( >_< )".to_string(),
            )),
        }
    }

    fn soft_update_from(&mut self, other: &Self, tau: f32) -> OchreResult<()> {
        match (self, other) {
            (Self::Mlp(dst), Self::Mlp(src)) => dst.soft_update_from(src, tau),
            (Self::Dueling(dst), Self::Dueling(src)) => dst.soft_update_from(src, tau),
            _ => Err(OchreError::InvalidParameter(
                "QNetwork variant mismatch during Polyak soft update ( >_< )".to_string(),
            )),
        }
    }

    fn write_dit(&self, buf: &mut Vec<u8>) {
        match self {
            Self::Mlp(net) => net.write_dit(buf),
            Self::Dueling(net) => net.write_dit(buf),
        }
    }

    fn read_dit(
        cur: &mut ByteReader<'_>,
        is_dueling: bool,
        device: DeviceType,
    ) -> OchreResult<Self> {
        if is_dueling {
            Ok(Self::Dueling(Box::new(DuelingQNet::read_dit(cur, device)?)))
        } else {
            Ok(Self::Mlp(RlMlp::read_dit(cur, device)?))
        }
    }

    fn dims(&self) -> (usize, usize) {
        match self {
            Self::Mlp(net) => (net.in_dim(), net.out_dim()),
            Self::Dueling(net) => (net.in_dim(), net.n_actions()),
        }
    }
}

#[derive(Clone, Debug)]
enum DqnReplay {
    Uniform(ReplayBuffer),
    Prioritized(PrioritizedReplayBuffer),
}

impl DqnReplay {
    fn new(
        prioritized: bool,
        capacity: usize,
        obs_dim: usize,
        per_alpha: f32,
        per_beta: f32,
        seed: u64,
    ) -> OchreResult<Self> {
        if prioritized {
            let beta_inc = if per_beta < 1.0 {
                (1.0 - (per_beta as f64)) / PER_BETA_ANNEAL_STEPS
            } else {
                0.0
            };
            Ok(Self::Prioritized(PrioritizedReplayBuffer::new(
                capacity,
                obs_dim,
                1,
                true,
                per_alpha as f64,
                per_beta as f64,
                beta_inc,
                seed,
            )?))
        } else {
            Ok(Self::Uniform(ReplayBuffer::new(
                capacity, obs_dim, 1, true, seed,
            )?))
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Uniform(b) => b.len(),
            Self::Prioritized(b) => b.len(),
        }
    }

    fn push(
        &mut self,
        obs: &[f32],
        action: usize,
        reward: f32,
        next_obs: &[f32],
        done: bool,
    ) -> OchreResult<()> {
        let act = [action as f32];
        match self {
            Self::Uniform(b) => b.push(obs, &act, reward, next_obs, done),
            Self::Prioritized(b) => b.push(obs, &act, reward, next_obs, done),
        }
    }
}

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

fn read_u64(cur: &mut ByteReader<'_>) -> OchreResult<u64> {
    let bytes = cur.read_exact(8)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Ok(u64::from_le_bytes(arr))
}

// ============================================================================
// Shared Internal DQN Core (*≧ω≦*)
// ============================================================================

#[derive(Clone, Debug)]
struct DqnCore {
    variant: DqnVariant,
    obs_dim: usize,
    n_actions: usize,
    hidden_sizes: Vec<usize>,
    lr: f32,
    gamma: f32,
    epsilon: f32,
    epsilon_min: f32,
    epsilon_decay: f32,
    buffer_size: usize,
    batch_size: usize,
    learning_starts: usize,
    target_update_freq: usize,
    tau: f32,
    use_huber: bool,
    prioritized: bool,
    per_alpha: f32,
    per_beta: f32,
    max_grad_norm: Option<f32>,
    normalize_obs: bool,
    seed: u64,
    device: DeviceType,
    total_steps: usize,
    train_updates: usize,
    obs_norm: ObsNormalizer,
    q_net: QNetwork,
    target_net: QNetwork,
    optimizer: Adam,
    replay: DqnReplay,
    rng: FastRng,
}

impl DqnCore {
    #[allow(clippy::too_many_arguments)]
    fn validate_hyperparams(
        variant: DqnVariant,
        obs_dim: usize,
        n_actions: usize,
        hidden_sizes: &[usize],
        lr: f32,
        gamma: f32,
        epsilon: f32,
        epsilon_min: f32,
        epsilon_decay: f32,
        buffer_size: usize,
        batch_size: usize,
        target_update_freq: usize,
        tau: f32,
        per_alpha: f32,
        per_beta: f32,
        max_grad_norm: Option<f32>,
    ) -> OchreResult<()> {
        let name = variant.name();
        if obs_dim == 0 || n_actions == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "{name} requires obs_dim >= 1 and n_actions >= 1 ( >_< )"
            )));
        }
        if hidden_sizes.contains(&0) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} hidden_sizes entries must all be >= 1 ( >_< )"
            )));
        }
        if !lr.is_finite() || lr <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "{name} lr ({lr}) must be finite and > 0 ( >_< )"
            )));
        }
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} gamma ({gamma}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if !epsilon.is_finite() || !(0.0..=1.0).contains(&epsilon) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} epsilon ({epsilon}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if !epsilon_min.is_finite() || !(0.0..=1.0).contains(&epsilon_min) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} epsilon_min ({epsilon_min}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if !epsilon_decay.is_finite() || !(0.0 < epsilon_decay && epsilon_decay <= 1.0) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} epsilon_decay ({epsilon_decay}) must be finite and in (0.0, 1.0] ( >_< )"
            )));
        }
        if buffer_size == 0 || batch_size == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "{name} requires buffer_size >= 1 and batch_size >= 1 ( >_< )"
            )));
        }
        if batch_size > buffer_size {
            return Err(OchreError::InvalidParameter(format!(
                "{name} batch_size ({batch_size}) cannot exceed buffer_size ({buffer_size}) ( >_< )"
            )));
        }
        if target_update_freq == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "{name} target_update_freq must be >= 1 ( >_< )"
            )));
        }
        if !tau.is_finite() || !(0.0 < tau && tau <= 1.0) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} tau ({tau}) must be finite and in (0.0, 1.0] ( >_< )"
            )));
        }
        if !per_alpha.is_finite() || per_alpha < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "{name} per_alpha ({per_alpha}) must be finite and >= 0 ( >_< )"
            )));
        }
        if !per_beta.is_finite() || !(0.0..=1.0).contains(&per_beta) {
            return Err(OchreError::InvalidParameter(format!(
                "{name} per_beta ({per_beta}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if let Some(norm) = max_grad_norm
            && (!norm.is_finite() || norm <= 0.0)
        {
            return Err(OchreError::InvalidParameter(format!(
                "{name} max_grad_norm ({norm}) must be finite and > 0 ( >_< )"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        variant: DqnVariant,
        obs_dim: usize,
        n_actions: usize,
        hidden_sizes: Vec<usize>,
        lr: f32,
        gamma: f32,
        epsilon: f32,
        epsilon_min: f32,
        epsilon_decay: f32,
        buffer_size: usize,
        batch_size: usize,
        learning_starts: usize,
        target_update_freq: usize,
        tau: f32,
        use_huber: bool,
        prioritized: bool,
        per_alpha: f32,
        per_beta: f32,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        seed: u64,
        device: DeviceType,
    ) -> OchreResult<Self> {
        let hidden_sizes = if hidden_sizes.is_empty() {
            DEFAULT_HIDDEN_SIZES.to_vec()
        } else {
            hidden_sizes
        };
        Self::validate_hyperparams(
            variant,
            obs_dim,
            n_actions,
            &hidden_sizes,
            lr,
            gamma,
            epsilon,
            epsilon_min,
            epsilon_decay,
            buffer_size,
            batch_size,
            target_update_freq,
            tau,
            per_alpha,
            per_beta,
            max_grad_norm,
        )?;

        let mut rng = FastRng::new(seed);
        let net_seed = rng.next_u64();
        let buf_seed = rng.next_u64();

        let q_net = QNetwork::new(
            variant.is_dueling(),
            obs_dim,
            &hidden_sizes,
            n_actions,
            net_seed,
            device.clone(),
        )?;
        let target_net = q_net.clone();
        let optimizer = Adam::with_lr(lr, 0.0)?;
        let replay = DqnReplay::new(
            prioritized,
            buffer_size,
            obs_dim,
            per_alpha,
            per_beta,
            buf_seed,
        )?;
        let obs_norm = if normalize_obs {
            ObsNormalizer::new(obs_dim, OBS_NORM_CLIP, OBS_NORM_EPS)?
        } else {
            ObsNormalizer::disabled(obs_dim)
        };

        Ok(Self {
            variant,
            obs_dim,
            n_actions,
            hidden_sizes,
            lr,
            gamma,
            epsilon,
            epsilon_min,
            epsilon_decay,
            buffer_size,
            batch_size,
            learning_starts,
            target_update_freq,
            tau,
            use_huber,
            prioritized,
            per_alpha,
            per_beta,
            max_grad_norm,
            normalize_obs,
            seed,
            device,
            total_steps: 0,
            train_updates: 0,
            obs_norm,
            q_net,
            target_net,
            optimizer,
            replay,
            rng,
        })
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

    fn q_values(&self, obs: &[f32]) -> OchreResult<Vec<f32>> {
        self.validate_obs(obs)?;
        let norm_obs = self.obs_norm.normalize(obs);
        self.q_net.forward_no_grad(&norm_obs, 1)
    }

    fn select_action(&mut self, obs: &[f32], deterministic: bool) -> OchreResult<usize> {
        self.validate_obs(obs)?;
        if !deterministic && self.rng.next_f32() < self.epsilon {
            return Ok(next_usize(&mut self.rng, self.n_actions));
        }
        let q = self.q_values(obs)?;
        Ok(argmax_f32(&q))
    }

    fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<usize>> {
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
                "{} predict_batch batch * obs_dim overflowed usize ( >_< )",
                self.variant.name()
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
        let q_all = self.q_net.forward_no_grad(&norm_obs, batch)?;
        let mut actions = Vec::with_capacity(batch);
        for row in q_all.chunks_exact(self.n_actions) {
            actions.push(argmax_f32(row));
        }
        Ok(actions)
    }

    fn store_transition(
        &mut self,
        obs: &[f32],
        action: usize,
        reward: f32,
        next_obs: &[f32],
        done: bool,
    ) -> OchreResult<()> {
        self.validate_obs(obs)?;
        self.validate_obs(next_obs)?;
        if action >= self.n_actions {
            return Err(OchreError::InvalidParameter(format!(
                "{} action {action} out of bounds for n_actions={} ( >_< )",
                self.variant.name(),
                self.n_actions
            )));
        }
        if !reward.is_finite() {
            return Err(OchreError::InvalidParameter(format!(
                "{} reward ({reward}) must be finite ( >_< )",
                self.variant.name()
            )));
        }
        if self.obs_norm.is_enabled() {
            self.obs_norm.update(obs)?;
        }
        self.replay.push(obs, action, reward, next_obs, done)?;
        self.total_steps = self.total_steps.saturating_add(1);
        Ok(())
    }

    fn train_step(&mut self) -> OchreResult<Option<f32>> {
        let min_ready = self.batch_size.max(self.learning_starts);
        if self.replay.len() < min_ready {
            return Ok(None);
        }

        let (batch, per_indices, weights) = match &mut self.replay {
            DqnReplay::Uniform(buf) => {
                let b = buf.sample(self.batch_size)?;
                let w = vec![1.0f32; b.batch_size];
                (b, None, w)
            }
            DqnReplay::Prioritized(buf) => {
                let pb = buf.sample(self.batch_size)?;
                (pb.batch, Some(pb.indices), pb.weights)
            }
        };

        let bs = batch.batch_size;
        let k = self.n_actions;
        let norm_obs = self.obs_norm.normalize_batch(&batch.obs, bs);
        let norm_next_obs = self.obs_norm.normalize_batch(&batch.next_obs, bs);

        let cache = self.q_net.forward_batch(&norm_obs, bs)?;
        let target_next_q = self.target_net.forward_no_grad(&norm_next_obs, bs)?;
        let online_next_q = if self.variant.uses_double_target() {
            Some(self.q_net.forward_no_grad(&norm_next_obs, bs)?)
        } else {
            None
        };

        let inv_bs = 1.0f32 / (bs as f32);
        let mut d_out = vec![0.0f32; bs * k];
        let mut td_errors = Vec::with_capacity(bs);
        let mut loss_sum = 0.0f64;

        for b in 0..bs {
            let act_idx = (batch.actions[b].round() as usize).min(k - 1);
            let q_sa = cache.output()[b * k + act_idx];

            let target_row = &target_next_q[b * k..(b + 1) * k];
            let next_q_val = if let Some(ref online_q) = online_next_q {
                let online_row = &online_q[b * k..(b + 1) * k];
                let best_a = argmax_f32(online_row);
                target_row[best_a]
            } else {
                target_row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            };

            let non_terminal = 1.0 - batch.dones[b];
            let td_target = batch.rewards[b] + self.gamma * non_terminal * next_q_val;
            let td = q_sa - td_target;
            td_errors.push(td);

            let (sample_loss, d_loss_dq) = if self.use_huber {
                let abs_td = td.abs();
                if abs_td <= 1.0 {
                    (0.5 * td * td, td)
                } else {
                    (abs_td - 0.5, td.signum())
                }
            } else {
                (0.5 * td * td, td)
            };

            let w = weights[b];
            loss_sum += (w as f64) * (sample_loss as f64);
            d_out[b * k + act_idx] = w * d_loss_dq * inv_bs;
        }

        self.q_net
            .backward_and_apply(&mut self.optimizer, &cache, &d_out, self.max_grad_norm)?;

        if let (DqnReplay::Prioritized(buf), Some(indices)) = (&mut self.replay, per_indices) {
            buf.update_priorities(&indices, &td_errors)?;
        }

        self.train_updates = self.train_updates.saturating_add(1);
        if self.train_updates.is_multiple_of(self.target_update_freq) {
            if self.tau < 1.0 {
                self.target_net.soft_update_from(&self.q_net, self.tau)?;
            } else {
                self.target_net.copy_from(&self.q_net)?;
            }
        }

        self.epsilon = (self.epsilon * self.epsilon_decay).max(self.epsilon_min);

        Ok(Some((loss_sum / (bs as f64)) as f32))
    }

    fn learn_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
    ) -> OchreResult<Vec<f64>> {
        if !env.is_discrete() {
            return Err(OchreError::InvalidParameter(format!(
                "{} requires a discrete RustEnv ( >_< )",
                self.variant.name()
            )));
        }
        if env.obs_dim() != self.obs_dim || env.act_dim() != self.n_actions {
            return Err(OchreError::InvalidParameter(format!(
                "{} dimensions (obs={}, actions={}) do not match env (obs={}, actions={}) ( >_< )",
                self.variant.name(),
                self.obs_dim,
                self.n_actions,
                env.obs_dim(),
                env.act_dim()
            )));
        }
        if total_timesteps == 0 {
            return Ok(Vec::new());
        }

        let mut obs = env.reset(None);
        let mut ep_reward = 0.0f64;
        let mut episode_rewards = Vec::new();

        for _ in 0..total_timesteps {
            let action = self.select_action(&obs, false)?;
            let (next_obs, reward, terminated, truncated) = env.step_discrete(action)?;
            self.store_transition(&obs, action, reward as f32, &next_obs, terminated)?;
            let _ = self.train_step()?;
            ep_reward += reward;

            if terminated || truncated {
                episode_rewards.push(ep_reward);
                ep_reward = 0.0;
                obs = env.reset(None);
            } else {
                obs = next_obs;
            }
        }

        Ok(episode_rewards)
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(self.variant.dit_tag());
        write_usize(&mut buf, self.obs_dim);
        write_usize(&mut buf, self.n_actions);
        write_usize_vec(&mut buf, &self.hidden_sizes);
        write_f32(&mut buf, self.lr);
        write_f32(&mut buf, self.gamma);
        write_f32(&mut buf, self.epsilon);
        write_f32(&mut buf, self.epsilon_min);
        write_f32(&mut buf, self.epsilon_decay);
        write_usize(&mut buf, self.buffer_size);
        write_usize(&mut buf, self.batch_size);
        write_usize(&mut buf, self.learning_starts);
        write_usize(&mut buf, self.target_update_freq);
        write_f32(&mut buf, self.tau);
        write_bool(&mut buf, self.use_huber);
        write_bool(&mut buf, self.prioritized);
        write_f32(&mut buf, self.per_alpha);
        write_f32(&mut buf, self.per_beta);
        write_opt_f32(&mut buf, self.max_grad_norm);
        write_bool(&mut buf, self.normalize_obs);
        buf.extend_from_slice(&self.seed.to_le_bytes());
        write_usize(&mut buf, self.total_steps);
        write_usize(&mut buf, self.train_updates);
        self.obs_norm.write_dit(&mut buf);
        self.q_net.write_dit(&mut buf);
        self.target_net.write_dit(&mut buf);
        buf
    }

    fn from_bytes(variant: DqnVariant, data: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut cur = ByteReader::new(data);
        check_magic_and_tag(&mut cur, variant.dit_tag())?;

        let obs_dim = cur.read_usize()?;
        let n_actions = cur.read_usize()?;
        let hidden_sizes = cur.read_usize_vec()?;
        let lr = cur.read_f32()?;
        let gamma = cur.read_f32()?;
        let epsilon = cur.read_f32()?;
        let epsilon_min = cur.read_f32()?;
        let epsilon_decay = cur.read_f32()?;
        let buffer_size = cur.read_usize()?;
        let batch_size = cur.read_usize()?;
        let learning_starts = cur.read_usize()?;
        let target_update_freq = cur.read_usize()?;
        let tau = cur.read_f32()?;
        let use_huber = cur.read_bool()?;
        let prioritized = cur.read_bool()?;
        let per_alpha = cur.read_f32()?;
        let per_beta = cur.read_f32()?;
        let max_grad_norm = read_opt_f32(&mut cur)?;
        let normalize_obs = cur.read_bool()?;
        let seed = read_u64(&mut cur)?;
        let total_steps = cur.read_usize()?;
        let train_updates = cur.read_usize()?;

        Self::validate_hyperparams(
            variant,
            obs_dim,
            n_actions,
            &hidden_sizes,
            lr,
            gamma,
            epsilon,
            epsilon_min,
            epsilon_decay,
            buffer_size,
            batch_size,
            target_update_freq,
            tau,
            per_alpha,
            per_beta,
            max_grad_norm,
        )?;

        let obs_norm = ObsNormalizer::read_dit(&mut cur)?;
        let q_net = QNetwork::read_dit(&mut cur, variant.is_dueling(), device.clone())?;
        let target_net = QNetwork::read_dit(&mut cur, variant.is_dueling(), device.clone())?;

        if obs_norm.obs_dim() != obs_dim
            || q_net.dims() != (obs_dim, n_actions)
            || target_net.dims() != (obs_dim, n_actions)
        {
            return Err(OchreError::CorruptedDitFile);
        }

        let mut rng = FastRng::new(seed);
        let _ = rng.next_u64();
        let buf_seed = rng.next_u64();
        let optimizer = Adam::with_lr(lr, 0.0)?;
        let replay = DqnReplay::new(
            prioritized,
            buffer_size,
            obs_dim,
            per_alpha,
            per_beta,
            buf_seed,
        )?;

        Ok(Self {
            variant,
            obs_dim,
            n_actions,
            hidden_sizes,
            lr,
            gamma,
            epsilon,
            epsilon_min,
            epsilon_decay,
            buffer_size,
            batch_size,
            learning_starts,
            target_update_freq,
            tau,
            use_huber,
            prioritized,
            per_alpha,
            per_beta,
            max_grad_norm,
            normalize_obs,
            seed,
            device,
            total_steps,
            train_updates,
            obs_norm,
            q_net,
            target_net,
            optimizer,
            replay,
            rng,
        })
    }
}

// ============================================================================
// Macro Generating Public DQN, DoubleDQN, DuelingDQN Wrappers (＾▽＾)
// ============================================================================

macro_rules! impl_dqn_agent {
    (
        $(#[$meta:meta])*
        pub struct $Name:ident, $variant:expr
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        pub struct $Name {
            core: DqnCore,
        }

        impl $Name {
            /// Constructs a new value-based RL agent with validated hyperparameters and deterministic `seed`.
            #[allow(clippy::too_many_arguments)]
            pub fn new(
                obs_dim: usize,
                n_actions: usize,
                hidden_sizes: Vec<usize>,
                lr: f32,
                gamma: f32,
                epsilon: f32,
                epsilon_min: f32,
                epsilon_decay: f32,
                buffer_size: usize,
                batch_size: usize,
                learning_starts: usize,
                target_update_freq: usize,
                tau: f32,
                use_huber: bool,
                prioritized: bool,
                per_alpha: f32,
                per_beta: f32,
                max_grad_norm: Option<f32>,
                normalize_obs: bool,
                seed: u64,
                device: DeviceType,
            ) -> OchreResult<Self> {
                Ok(Self {
                    core: DqnCore::new(
                        $variant,
                        obs_dim,
                        n_actions,
                        hidden_sizes,
                        lr,
                        gamma,
                        epsilon,
                        epsilon_min,
                        epsilon_decay,
                        buffer_size,
                        batch_size,
                        learning_starts,
                        target_update_freq,
                        tau,
                        use_huber,
                        prioritized,
                        per_alpha,
                        per_beta,
                        max_grad_norm,
                        normalize_obs,
                        seed,
                        device,
                    )?,
                })
            }

            /// Epsilon-greedy action selection (pure greedy when `deterministic` is `true`).
            pub fn select_action(&mut self, obs: &[f32], deterministic: bool) -> OchreResult<usize> {
                self.core.select_action(obs, deterministic)
            }

            /// Deterministic greedy action prediction over a flat observation batch `[batch * obs_dim]`.
            pub fn predict_batch(&self, obs: &[f32], batch: usize) -> OchreResult<Vec<usize>> {
                self.core.predict_batch(obs, batch)
            }

            /// Evaluates Q-values for every action given a single observation vector.
            pub fn q_values(&self, obs: &[f32]) -> OchreResult<Vec<f32>> {
                self.core.q_values(obs)
            }

            /// Records a single transition `(obs, action, reward, next_obs, done)` into the replay buffer.
            pub fn store_transition(
                &mut self,
                obs: &[f32],
                action: usize,
                reward: f32,
                next_obs: &[f32],
                done: bool,
            ) -> OchreResult<()> {
                self.core.store_transition(obs, action, reward, next_obs, done)
            }

            /// Runs one TD gradient update if the replay buffer has at least `max(batch_size, learning_starts)` transitions.
            pub fn train_step(&mut self) -> OchreResult<Option<f32>> {
                self.core.train_step()
            }

            /// Trains directly against any discrete `RustEnv` without Python/GIL overhead, returning episode rewards.
            pub fn learn_rust_env<E: RustEnv>(
                &mut self,
                env: &mut E,
                total_timesteps: usize,
            ) -> OchreResult<Vec<f64>> {
                self.core.learn_rust_env(env, total_timesteps)
            }

            /// Observation vector dimensionality.
            #[inline]
            pub fn obs_dim(&self) -> usize {
                self.core.obs_dim
            }

            /// Number of discrete actions.
            #[inline]
            pub fn n_actions(&self) -> usize {
                self.core.n_actions
            }

            /// Current epsilon exploration probability.
            #[inline]
            pub fn epsilon(&self) -> f32 {
                self.core.epsilon
            }

            /// Total environment transitions stored so far.
            #[inline]
            pub fn total_steps(&self) -> usize {
                self.core.total_steps
            }

            /// Whether Welford observation normalization is enabled.
            #[inline]
            pub fn normalize_obs(&self) -> bool {
                self.core.normalize_obs
            }

            /// Target compute device for network parameters.
            #[inline]
            pub fn device(&self) -> &DeviceType {
                &self.core.device
            }

            /// Underlying architectural variant of this agent.
            #[inline]
            pub fn variant(&self) -> DqnVariant {
                self.core.variant
            }

            /// Serializes weights, hyperparameters, and `ObsNormalizer` state into `DIT\x01` binary format.
            pub fn to_bytes(&self) -> Vec<u8> {
                self.core.to_bytes()
            }

            /// Deserializes an agent from `DIT\x01` bytes onto `device`.
            pub fn from_bytes(data: &[u8], device: DeviceType) -> OchreResult<Self> {
                Ok(Self {
                    core: DqnCore::from_bytes($variant, data, device)?,
                })
            }
        }
    };
}

impl_dqn_agent!(
    /// Deep Q-Network (Mnih et al., 2015) with replay buffer, target network, and `.dit` persistence (TAG 116) (＾▽＾).
    pub struct DQN,
    DqnVariant::Standard
);

impl_dqn_agent!(
    /// Double Deep Q-Network (van Hasselt et al., 2016) decoupling greedy action selection and target valuation (TAG 117) (*≧ω≦*).
    pub struct DoubleDQN,
    DqnVariant::Double
);

impl_dqn_agent!(
    /// Dueling Deep Q-Network (Wang et al., 2016) combining `DuelingQNet` value/advantage streams with Double-Q targets (TAG 118) (＾▽＾).
    pub struct DuelingDQN,
    DqnVariant::Dueling
);

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::envs::{CartPole, GridWorld};

    #[test]
    fn test_dqn_smoke_cartpole_and_dit_roundtrip_with_obs_norm() {
        let mut env = CartPole::new(500, 1, 42).unwrap();
        let mut agent = DQN::new(
            4,
            2,
            vec![32, 32],
            1e-3,
            0.99,
            1.0,
            0.05,
            0.995,
            2_000,
            32,
            64,
            50,
            1.0,
            true,
            false,
            0.6,
            0.4,
            Some(10.0),
            true,
            7,
            DeviceType::Cpu,
        )
        .unwrap();

        let ep_rewards = agent.learn_rust_env(&mut env, 400).unwrap();
        assert!(!ep_rewards.is_empty());
        assert_eq!(agent.total_steps(), 400);
        assert!(agent.epsilon() < 1.0);
        assert!(agent.normalize_obs());
        assert_eq!(agent.obs_dim(), 4);
        assert_eq!(agent.n_actions(), 2);
        assert_eq!(agent.device(), &DeviceType::Cpu);

        // One explicit train_step produces a finite non-negative loss.
        let loss = agent.train_step().unwrap().unwrap();
        assert!(loss.is_finite() && loss >= 0.0, "unexpected loss: {loss}");

        // Verify .dit roundtrip preserves exact Q-values and batch predictions with ObsNormalizer active.
        let probe_batch = [
            0.01f32, -0.2, 0.04, 0.15, -0.3, 0.5, -0.02, -0.4, 0.1, 0.0, 0.08, -0.1,
        ];
        let preds_before = agent.predict_batch(&probe_batch, 3).unwrap();
        let q_before = agent.q_values(&probe_batch[..4]).unwrap();

        let bytes = agent.to_bytes();
        assert_eq!(bytes[4], TAG_RL_DQN);
        let loaded = DQN::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.total_steps(), agent.total_steps());
        assert_eq!(loaded.normalize_obs(), agent.normalize_obs());
        assert!((loaded.epsilon() - agent.epsilon()).abs() < 1e-7);

        let preds_after = loaded.predict_batch(&probe_batch, 3).unwrap();
        let q_after = loaded.q_values(&probe_batch[..4]).unwrap();
        assert_eq!(preds_before, preds_after);
        for (a, b) in q_before.iter().zip(q_after.iter()) {
            assert!((a - b).abs() < 1e-6, "q mismatch: {a} vs {b}");
        }

        // Cross-tag mismatch must error cleanly.
        assert!(DoubleDQN::from_bytes(&bytes, DeviceType::Cpu).is_err());
    }

    #[test]
    fn test_double_dqn_polyak_mse_and_dit_roundtrip() {
        let mut env = GridWorld::new(3, 3, 0, 8, vec![4], -0.1, 5.0, 25, 1, 11).unwrap();
        let mut agent = DoubleDQN::new(
            9,
            4,
            vec![32, 32],
            2e-3,
            0.95,
            1.0,
            0.05,
            0.99,
            1_000,
            16,
            32,
            1,
            0.05,
            false,
            false,
            0.6,
            0.4,
            Some(5.0),
            true,
            123,
            DeviceType::Cpu,
        )
        .unwrap();

        let ep_rewards = agent.learn_rust_env(&mut env, 300).unwrap();
        assert!(!ep_rewards.is_empty());
        let loss = agent.train_step().unwrap().unwrap();
        assert!(loss.is_finite() && loss >= 0.0);

        let probe = env.state_to_one_hot(0);
        let q_before = agent.q_values(&probe).unwrap();
        let act_before = agent.predict_batch(&probe, 1).unwrap();

        let bytes = agent.to_bytes();
        assert_eq!(bytes[4], TAG_RL_DOUBLE_DQN);
        let loaded = DoubleDQN::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.predict_batch(&probe, 1).unwrap(), act_before);
        for (a, b) in q_before.iter().zip(loaded.q_values(&probe).unwrap().iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_dueling_dqn_prioritized_replay_and_dit_roundtrip() {
        let mut env = CartPole::new(500, 1, 99).unwrap();
        let mut agent = DuelingDQN::new(
            4,
            2,
            vec![32, 32],
            1e-3,
            0.99,
            0.9,
            0.05,
            0.995,
            2_000,
            32,
            64,
            20,
            0.1,
            true,
            true,
            0.6,
            0.4,
            Some(10.0),
            true,
            777,
            DeviceType::Cpu,
        )
        .unwrap();

        // Before learning_starts is met, train_step returns None.
        let s0 = env.reset(Some(99));
        agent.store_transition(&s0, 0, 1.0, &s0, false).unwrap();
        assert!(agent.train_step().unwrap().is_none());

        let ep_rewards = agent.learn_rust_env(&mut env, 350).unwrap();
        assert!(!ep_rewards.is_empty());
        let loss = agent.train_step().unwrap().unwrap();
        assert!(loss.is_finite() && loss >= 0.0);

        let probe = [0.02f32, -0.1, 0.03, 0.2, -0.05, 0.3, -0.04, -0.1];
        let preds_before = agent.predict_batch(&probe, 2).unwrap();
        let q_before = agent.q_values(&probe[..4]).unwrap();

        let bytes = agent.to_bytes();
        assert_eq!(bytes[4], TAG_RL_DUELING_DQN);
        let loaded = DuelingDQN::from_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.predict_batch(&probe, 2).unwrap(), preds_before);
        for (a, b) in q_before
            .iter()
            .zip(loaded.q_values(&probe[..4]).unwrap().iter())
        {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_dqn_validation_errors() {
        assert!(
            DQN::new(
                0,
                2,
                vec![32],
                1e-3,
                0.99,
                1.0,
                0.05,
                0.99,
                100,
                16,
                16,
                10,
                1.0,
                true,
                false,
                0.6,
                0.4,
                None,
                false,
                1,
                DeviceType::Cpu,
            )
            .is_err()
        );
        let mut agent = DQN::new(
            4,
            2,
            vec![],
            1e-3,
            0.99,
            0.5,
            0.05,
            0.99,
            100,
            16,
            16,
            10,
            1.0,
            true,
            false,
            0.6,
            0.4,
            None,
            false,
            1,
            DeviceType::Cpu,
        )
        .unwrap();
        assert!(agent.select_action(&[0.0, 0.0], true).is_err());
        assert!(
            agent
                .store_transition(&[0.0; 4], 2, 1.0, &[0.0; 4], false)
                .is_err()
        );
        assert!(
            agent
                .store_transition(&[0.0; 4], 0, f32::NAN, &[0.0; 4], false)
                .is_err()
        );
    }
}
