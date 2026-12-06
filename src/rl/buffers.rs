// OchreML Reinforcement Learning Experience Buffers (＾▽＾)
// Zero-allocation ring ReplayBuffer, SumTree/MinTree PrioritizedReplayBuffer, and GAE RolloutBuffer.

use crate::error::{OchreError, OchreResult};
use crate::nn::tensor::FastRng;

const PRIORITIZED_DEFAULT_EPS: f64 = 1e-6;

/// Uniformly sampled off-policy mini-batch of transitions.
#[derive(Clone, Debug)]
pub struct ReplayBatch {
    pub obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub rewards: Vec<f32>,
    pub next_obs: Vec<f32>,
    pub dones: Vec<f32>,
    pub batch_size: usize,
}

/// Flat contiguous ring buffer for off-policy experience replay (DQN, SAC, TD3).
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    capacity: usize,
    obs_dim: usize,
    act_dim: usize,
    is_discrete: bool,
    obs: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    next_obs: Vec<f32>,
    dones: Vec<f32>,
    pos: usize,
    size: usize,
    rng: FastRng,
}

impl ReplayBuffer {
    /// Creates a pre-allocated ring `ReplayBuffer` with deterministic `seed`.
    pub fn new(
        capacity: usize,
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        seed: u64,
    ) -> OchreResult<Self> {
        validate_buffer_dims("ReplayBuffer", capacity, obs_dim, act_dim)?;
        let obs_total = capacity.checked_mul(obs_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ReplayBuffer capacity * obs_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        let act_total = capacity.checked_mul(act_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "ReplayBuffer capacity * act_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        Ok(Self {
            capacity,
            obs_dim,
            act_dim,
            is_discrete,
            obs: vec![0.0f32; obs_total],
            actions: vec![0.0f32; act_total],
            rewards: vec![0.0f32; capacity],
            next_obs: vec![0.0f32; obs_total],
            dones: vec![0.0f32; capacity],
            pos: 0,
            size: 0,
            rng: FastRng::new(seed),
        })
    }

    /// Number of valid transitions currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.size
    }

    /// Returns `true` if no transitions have been pushed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Maximum ring buffer capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Observation vector dimension.
    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Action vector dimension (1 for scalar discrete actions).
    #[inline]
    pub fn act_dim(&self) -> usize {
        self.act_dim
    }

    /// Whether the buffer stores discrete actions.
    #[inline]
    pub fn is_discrete(&self) -> bool {
        self.is_discrete
    }

    /// Resets buffer occupancy to empty without freeing pre-allocated storage.
    pub fn clear(&mut self) {
        self.pos = 0;
        self.size = 0;
    }

    /// Appends one transition `(obs, action, reward, next_obs, done)`, overwriting the oldest entry when full.
    pub fn push(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        next_obs: &[f32],
        done: bool,
    ) -> OchreResult<()> {
        validate_transition_slices(
            "ReplayBuffer",
            obs,
            action,
            next_obs,
            self.obs_dim,
            self.act_dim,
        )?;
        let o_start = self.pos * self.obs_dim;
        let o_end = o_start + self.obs_dim;
        let a_start = self.pos * self.act_dim;
        let a_end = a_start + self.act_dim;

        self.obs[o_start..o_end].copy_from_slice(obs);
        self.actions[a_start..a_end].copy_from_slice(action);
        self.rewards[self.pos] = reward;
        self.next_obs[o_start..o_end].copy_from_slice(next_obs);
        self.dones[self.pos] = if done { 1.0 } else { 0.0 };

        self.pos += 1;
        if self.pos >= self.capacity {
            self.pos = 0;
        }
        if self.size < self.capacity {
            self.size += 1;
        }
        Ok(())
    }

    /// Uniformly samples `batch_size` transitions with replacement.
    pub fn sample(&mut self, batch_size: usize) -> OchreResult<ReplayBatch> {
        if batch_size == 0 {
            return Err(OchreError::InvalidParameter(
                "ReplayBuffer sample batch_size must be > 0 ( >_< )".to_string(),
            ));
        }
        if self.size < batch_size {
            return Err(OchreError::InvalidParameter(format!(
                "ReplayBuffer has {} transitions, cannot sample batch_size={} ( >_< )",
                self.size, batch_size
            )));
        }

        let mut obs = Vec::with_capacity(batch_size * self.obs_dim);
        let mut actions = Vec::with_capacity(batch_size * self.act_dim);
        let mut rewards = Vec::with_capacity(batch_size);
        let mut next_obs = Vec::with_capacity(batch_size * self.obs_dim);
        let mut dones = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            let idx = (self.rng.next_u64() as usize) % self.size;
            let o_start = idx * self.obs_dim;
            let a_start = idx * self.act_dim;
            obs.extend_from_slice(&self.obs[o_start..o_start + self.obs_dim]);
            actions.extend_from_slice(&self.actions[a_start..a_start + self.act_dim]);
            rewards.push(self.rewards[idx]);
            next_obs.extend_from_slice(&self.next_obs[o_start..o_start + self.obs_dim]);
            dones.push(self.dones[idx]);
        }

        Ok(ReplayBatch {
            obs,
            actions,
            rewards,
            next_obs,
            dones,
            batch_size,
        })
    }
}

/// Prioritized replay batch containing sampled transitions, leaf indices, and normalized IS weights.
#[derive(Clone, Debug)]
pub struct PrioritizedBatch {
    pub batch: ReplayBatch,
    pub indices: Vec<usize>,
    pub weights: Vec<f32>,
}

/// Proportional Prioritized Experience Replay (Schaul et al., 2015) backed by SumTree + MinTree (*≧ω≦*).
#[derive(Clone, Debug)]
pub struct PrioritizedReplayBuffer {
    capacity: usize,
    obs_dim: usize,
    act_dim: usize,
    is_discrete: bool,
    alpha: f64,
    beta: f64,
    beta_increment: f64,
    eps: f64,
    max_priority: f64,
    tree_cap: usize,
    sum_tree: Vec<f64>,
    min_tree: Vec<f64>,
    obs: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    next_obs: Vec<f32>,
    dones: Vec<f32>,
    pos: usize,
    size: usize,
    rng: FastRng,
}

impl PrioritizedReplayBuffer {
    /// Creates a `PrioritizedReplayBuffer` with default priority offset `eps = 1e-6` and `max_priority = 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        capacity: usize,
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        alpha: f64,
        beta: f64,
        beta_increment: f64,
        seed: u64,
    ) -> OchreResult<Self> {
        validate_buffer_dims("PrioritizedReplayBuffer", capacity, obs_dim, act_dim)?;
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "PrioritizedReplayBuffer alpha={alpha} must be finite and >= 0 ( >_< )"
            )));
        }
        if !beta.is_finite() || !(0.0..=1.0).contains(&beta) {
            return Err(OchreError::InvalidParameter(format!(
                "PrioritizedReplayBuffer beta={beta} must be in [0.0, 1.0] ( >_< )"
            )));
        }
        if !beta_increment.is_finite() || beta_increment < 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "PrioritizedReplayBuffer beta_increment={beta_increment} must be finite and >= 0 ( >_< )"
            )));
        }
        let obs_total = capacity.checked_mul(obs_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "PrioritizedReplayBuffer capacity * obs_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        let act_total = capacity.checked_mul(act_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "PrioritizedReplayBuffer capacity * act_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        let tree_cap = capacity.next_power_of_two();
        let tree_len = tree_cap.checked_mul(2).ok_or_else(|| {
            OchreError::InvalidParameter(
                "PrioritizedReplayBuffer tree size overflowed usize ( >_< )".to_string(),
            )
        })?;

        Ok(Self {
            capacity,
            obs_dim,
            act_dim,
            is_discrete,
            alpha,
            beta,
            beta_increment,
            eps: PRIORITIZED_DEFAULT_EPS,
            max_priority: 1.0,
            tree_cap,
            sum_tree: vec![0.0f64; tree_len],
            min_tree: vec![f64::INFINITY; tree_len],
            obs: vec![0.0f32; obs_total],
            actions: vec![0.0f32; act_total],
            rewards: vec![0.0f32; capacity],
            next_obs: vec![0.0f32; obs_total],
            dones: vec![0.0f32; capacity],
            pos: 0,
            size: 0,
            rng: FastRng::new(seed),
        })
    }

    /// Overrides the small positive priority floor `eps` (default `1e-6`).
    pub fn with_eps(mut self, eps: f64) -> OchreResult<Self> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "PrioritizedReplayBuffer eps={eps} must be finite and > 0 ( >_< )"
            )));
        }
        self.eps = eps;
        Ok(self)
    }

    /// Number of valid transitions currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.size
    }

    /// Returns `true` if no transitions have been pushed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Maximum ring buffer capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Observation dimension.
    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Action dimension.
    #[inline]
    pub fn act_dim(&self) -> usize {
        self.act_dim
    }

    /// Whether actions are discrete.
    #[inline]
    pub fn is_discrete(&self) -> bool {
        self.is_discrete
    }

    /// Current importance-sampling exponent `beta`.
    #[inline]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Current maximum unexponentiated priority assigned to newly pushed transitions.
    #[inline]
    pub fn max_priority(&self) -> f64 {
        self.max_priority
    }

    /// Total priority mass `sum_i p_i^alpha` at the SumTree root.
    #[inline]
    pub fn total_priority(&self) -> f64 {
        self.sum_tree[1]
    }

    /// Minimum active priority `min_i p_i^alpha` at the MinTree root.
    #[inline]
    pub fn min_priority(&self) -> f64 {
        self.min_tree[1]
    }

    /// Resets the buffer and clears both segment trees.
    pub fn clear(&mut self) {
        self.pos = 0;
        self.size = 0;
        self.max_priority = 1.0;
        self.sum_tree.fill(0.0);
        self.min_tree.fill(f64::INFINITY);
    }

    /// Inserts a transition with current `max_priority` so every new experience is sampled at least once.
    pub fn push(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        next_obs: &[f32],
        done: bool,
    ) -> OchreResult<()> {
        validate_transition_slices(
            "PrioritizedReplayBuffer",
            obs,
            action,
            next_obs,
            self.obs_dim,
            self.act_dim,
        )?;
        let idx = self.pos;
        let o_start = idx * self.obs_dim;
        let a_start = idx * self.act_dim;

        self.obs[o_start..o_start + self.obs_dim].copy_from_slice(obs);
        self.actions[a_start..a_start + self.act_dim].copy_from_slice(action);
        self.rewards[idx] = reward;
        self.next_obs[o_start..o_start + self.obs_dim].copy_from_slice(next_obs);
        self.dones[idx] = if done { 1.0 } else { 0.0 };

        let leaf_priority = self.max_priority.powf(self.alpha);
        self.set_leaf(idx, leaf_priority);

        self.pos += 1;
        if self.pos >= self.capacity {
            self.pos = 0;
        }
        if self.size < self.capacity {
            self.size += 1;
        }
        Ok(())
    }

    /// Stratified priority sampling returning transitions, indices, and normalized IS weights in `(0, 1]`.
    pub fn sample(&mut self, batch_size: usize) -> OchreResult<PrioritizedBatch> {
        if batch_size == 0 {
            return Err(OchreError::InvalidParameter(
                "PrioritizedReplayBuffer sample batch_size must be > 0 ( >_< )".to_string(),
            ));
        }
        if self.size < batch_size {
            return Err(OchreError::InvalidParameter(format!(
                "PrioritizedReplayBuffer has {} transitions, cannot sample batch_size={} ( >_< )",
                self.size, batch_size
            )));
        }

        let total_p = self.sum_tree[1];
        if !total_p.is_finite() || total_p <= 0.0 {
            return Err(OchreError::InvalidParameter(
                "PrioritizedReplayBuffer total priority must be strictly positive ( >_< )"
                    .to_string(),
            ));
        }
        let min_p = self.min_tree[1];
        let segment = total_p / (batch_size as f64);

        let mut obs = Vec::with_capacity(batch_size * self.obs_dim);
        let mut actions = Vec::with_capacity(batch_size * self.act_dim);
        let mut rewards = Vec::with_capacity(batch_size);
        let mut next_obs = Vec::with_capacity(batch_size * self.obs_dim);
        let mut dones = Vec::with_capacity(batch_size);
        let mut indices = Vec::with_capacity(batch_size);
        let mut weights = Vec::with_capacity(batch_size);

        for k in 0..batch_size {
            let lo = segment * (k as f64);
            let hi = segment * ((k + 1) as f64);
            let u = next_unit_f64(&mut self.rng);
            let mass = lo + (hi - lo) * u;
            let idx = self.find_prefix_sum(mass);

            let leaf_p = self.sum_tree[self.tree_cap + idx];
            // Normalized IS weight:
            // ((N * p_i)^(-beta)) / ((N * p_min)^(-beta)) == (min_leaf / leaf_i)^beta
            let weight = if self.beta == 0.0 || leaf_p <= 0.0 {
                1.0f32
            } else {
                (min_p / leaf_p).clamp(0.0, 1.0).powf(self.beta) as f32
            };

            let o_start = idx * self.obs_dim;
            let a_start = idx * self.act_dim;
            obs.extend_from_slice(&self.obs[o_start..o_start + self.obs_dim]);
            actions.extend_from_slice(&self.actions[a_start..a_start + self.act_dim]);
            rewards.push(self.rewards[idx]);
            next_obs.extend_from_slice(&self.next_obs[o_start..o_start + self.obs_dim]);
            dones.push(self.dones[idx]);
            indices.push(idx);
            weights.push(weight);
        }

        self.beta = (self.beta + self.beta_increment).min(1.0);

        Ok(PrioritizedBatch {
            batch: ReplayBatch {
                obs,
                actions,
                rewards,
                next_obs,
                dones,
                batch_size,
            },
            indices,
            weights,
        })
    }

    /// Updates leaf priorities from absolute TD errors: `p_i = (|td_error| + eps)^alpha`.
    pub fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> OchreResult<()> {
        if indices.len() != td_errors.len() {
            return Err(OchreError::LengthMismatch {
                features: indices.len(),
                targets: td_errors.len(),
            });
        }
        for (&idx, &td) in indices.iter().zip(td_errors.iter()) {
            if idx >= self.size {
                return Err(OchreError::InvalidParameter(format!(
                    "PrioritizedReplayBuffer index {idx} out of bounds for size {} ( >_< )",
                    self.size
                )));
            }
            if !td.is_finite() {
                return Err(OchreError::InvalidParameter(format!(
                    "PrioritizedReplayBuffer td_error={td} must be finite ( >_< )"
                )));
            }
            let p = (td.abs() as f64) + self.eps;
            if p > self.max_priority {
                self.max_priority = p;
            }
            self.set_leaf(idx, p.powf(self.alpha));
        }
        Ok(())
    }

    #[inline]
    fn set_leaf(&mut self, data_idx: usize, priority_alpha: f64) {
        let mut node = self.tree_cap + data_idx;
        self.sum_tree[node] = priority_alpha;
        self.min_tree[node] = priority_alpha;
        while node > 1 {
            node >>= 1;
            let left = node << 1;
            let right = left | 1;
            self.sum_tree[node] = self.sum_tree[left] + self.sum_tree[right];
            self.min_tree[node] = self.min_tree[left].min(self.min_tree[right]);
        }
    }

    #[inline]
    fn find_prefix_sum(&self, mut mass: f64) -> usize {
        let mut node = 1usize;
        while node < self.tree_cap {
            let left = node << 1;
            let right = left | 1;
            let left_val = self.sum_tree[left];
            if (mass <= left_val && left_val > 0.0) || self.sum_tree[right] <= 0.0 {
                node = left;
            } else {
                mass -= left_val;
                node = right;
            }
        }
        (node - self.tree_cap).min(self.size.saturating_sub(1))
    }
}

/// Shuffled on-policy mini-batch extracted from a `RolloutBuffer`.
#[derive(Clone, Debug)]
pub struct RolloutBatch {
    pub obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub log_probs: Vec<f32>,
    pub values: Vec<f32>,
    pub returns: Vec<f32>,
    pub advantages: Vec<f32>,
    pub batch_size: usize,
}

/// On-policy trajectory buffer with Generalized Advantage Estimation (GAE-lambda) for A2C / PPO (＾▽＾).
#[derive(Clone, Debug)]
pub struct RolloutBuffer {
    capacity: usize,
    obs_dim: usize,
    act_dim: usize,
    obs: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<bool>,
    values: Vec<f32>,
    log_probs: Vec<f32>,
    returns: Vec<f32>,
    advantages: Vec<f32>,
    pos: usize,
}

impl RolloutBuffer {
    /// Creates a pre-allocated `RolloutBuffer` holding up to `capacity` on-policy steps.
    pub fn new(capacity: usize, obs_dim: usize, act_dim: usize) -> OchreResult<Self> {
        validate_buffer_dims("RolloutBuffer", capacity, obs_dim, act_dim)?;
        let obs_total = capacity.checked_mul(obs_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "RolloutBuffer capacity * obs_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        let act_total = capacity.checked_mul(act_dim).ok_or_else(|| {
            OchreError::InvalidParameter(
                "RolloutBuffer capacity * act_dim overflowed usize ( >_< )".to_string(),
            )
        })?;
        Ok(Self {
            capacity,
            obs_dim,
            act_dim,
            obs: vec![0.0f32; obs_total],
            actions: vec![0.0f32; act_total],
            rewards: vec![0.0f32; capacity],
            dones: vec![false; capacity],
            values: vec![0.0f32; capacity],
            log_probs: vec![0.0f32; capacity],
            returns: vec![0.0f32; capacity],
            advantages: vec![0.0f32; capacity],
            pos: 0,
        })
    }

    /// Number of transitions currently recorded in the rollout.
    #[inline]
    pub fn len(&self) -> usize {
        self.pos
    }

    /// Returns `true` if no transitions are currently recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }

    /// Returns `true` when `len() == capacity()`.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.pos >= self.capacity
    }

    /// Maximum number of steps this rollout buffer holds.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Observation vector dimension.
    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.obs_dim
    }

    /// Action vector dimension.
    #[inline]
    pub fn act_dim(&self) -> usize {
        self.act_dim
    }

    /// Resets the rollout buffer for the next collection phase.
    pub fn clear(&mut self) {
        self.pos = 0;
    }

    /// Appends one on-policy step `(obs, action, reward, done, value, log_prob)`.
    ///
    /// Here `done` indicates whether taking `action` in `obs` terminated/truncated the episode.
    pub fn push(
        &mut self,
        obs: &[f32],
        action: &[f32],
        reward: f32,
        done: bool,
        value: f32,
        log_prob: f32,
    ) -> OchreResult<()> {
        if self.pos >= self.capacity {
            return Err(OchreError::InvalidParameter(format!(
                "RolloutBuffer is full (capacity={}); call clear() before pushing more steps ( >_< )",
                self.capacity
            )));
        }
        if obs.len() != self.obs_dim {
            return Err(OchreError::InvalidParameter(format!(
                "RolloutBuffer obs length {} does not match obs_dim={} ( >_< )",
                obs.len(),
                self.obs_dim
            )));
        }
        if action.len() != self.act_dim {
            return Err(OchreError::InvalidParameter(format!(
                "RolloutBuffer action length {} does not match act_dim={} ( >_< )",
                action.len(),
                self.act_dim
            )));
        }
        let o_start = self.pos * self.obs_dim;
        let a_start = self.pos * self.act_dim;
        self.obs[o_start..o_start + self.obs_dim].copy_from_slice(obs);
        self.actions[a_start..a_start + self.act_dim].copy_from_slice(action);
        self.rewards[self.pos] = reward;
        self.dones[self.pos] = done;
        self.values[self.pos] = value;
        self.log_probs[self.pos] = log_prob;
        self.pos += 1;
        Ok(())
    }

    /// Computes GAE(`gamma`, `gae_lambda`) advantages and bootstrapped value returns `R_t = A_t + V(s_t)`.
    ///
    /// When `normalize_advantages` is `true` and `len() > 1`, advantages are standardized to zero mean
    /// and unit variance while preserving unnormalized `returns` as critic regression targets.
    pub fn compute_returns_and_advantages(
        &mut self,
        last_value: f32,
        last_done: bool,
        gamma: f32,
        gae_lambda: f32,
        normalize_advantages: bool,
    ) -> OchreResult<()> {
        if self.pos == 0 {
            return Err(OchreError::EmptyData);
        }
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(OchreError::InvalidParameter(format!(
                "RolloutBuffer gamma={gamma} must be in [0.0, 1.0] ( >_< )"
            )));
        }
        if !gae_lambda.is_finite() || !(0.0..=1.0).contains(&gae_lambda) {
            return Err(OchreError::InvalidParameter(format!(
                "RolloutBuffer gae_lambda={gae_lambda} must be in [0.0, 1.0] ( >_< )"
            )));
        }

        let n = self.pos;
        let gamma_f = gamma as f64;
        let lambda_f = gae_lambda as f64;
        let mut last_gae = 0.0f64;

        for t in (0..n).rev() {
            let (next_non_terminal, next_value) = if t + 1 == n {
                let nt = if self.dones[t] || last_done { 0.0 } else { 1.0 };
                (nt, last_value as f64)
            } else {
                let nt = if self.dones[t] { 0.0 } else { 1.0 };
                (nt, self.values[t + 1] as f64)
            };

            let v_t = self.values[t] as f64;
            let r_t = self.rewards[t] as f64;
            let delta = r_t + gamma_f * next_value * next_non_terminal - v_t;
            last_gae = delta + gamma_f * lambda_f * next_non_terminal * last_gae;

            self.advantages[t] = last_gae as f32;
            self.returns[t] = (last_gae + v_t) as f32;
        }

        if normalize_advantages && n > 1 {
            let mean = self.advantages[..n].iter().map(|&a| a as f64).sum::<f64>() / (n as f64);
            let var = self.advantages[..n]
                .iter()
                .map(|&a| {
                    let d = (a as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                / (n as f64);
            let inv_std = 1.0 / (var.sqrt() + 1e-8);
            for a in &mut self.advantages[..n] {
                *a = (((*a as f64) - mean) * inv_std) as f32;
            }
        }

        Ok(())
    }

    /// Shuffles recorded rollout steps with `rng` and yields contiguous `RolloutBatch` chunks of size `batch_size`.
    pub fn minibatches(
        &mut self,
        batch_size: usize,
        rng: &mut FastRng,
    ) -> OchreResult<Vec<RolloutBatch>> {
        if self.pos == 0 {
            return Err(OchreError::EmptyData);
        }
        if batch_size == 0 {
            return Err(OchreError::InvalidParameter(
                "RolloutBuffer minibatch batch_size must be > 0 ( >_< )".to_string(),
            ));
        }

        let n = self.pos;
        let mut indices: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut indices);

        let mut batches = Vec::with_capacity(n.div_ceil(batch_size));
        for chunk in indices.chunks(batch_size) {
            let bs = chunk.len();
            let mut obs = Vec::with_capacity(bs * self.obs_dim);
            let mut actions = Vec::with_capacity(bs * self.act_dim);
            let mut log_probs = Vec::with_capacity(bs);
            let mut values = Vec::with_capacity(bs);
            let mut returns = Vec::with_capacity(bs);
            let mut advantages = Vec::with_capacity(bs);

            for &idx in chunk {
                let o_start = idx * self.obs_dim;
                let a_start = idx * self.act_dim;
                obs.extend_from_slice(&self.obs[o_start..o_start + self.obs_dim]);
                actions.extend_from_slice(&self.actions[a_start..a_start + self.act_dim]);
                log_probs.push(self.log_probs[idx]);
                values.push(self.values[idx]);
                returns.push(self.returns[idx]);
                advantages.push(self.advantages[idx]);
            }

            batches.push(RolloutBatch {
                obs,
                actions,
                log_probs,
                values,
                returns,
                advantages,
                batch_size: bs,
            });
        }

        Ok(batches)
    }

    /// Computed returns slice `R_t` for the active `[0..len()]` rollout.
    #[inline]
    pub fn returns(&self) -> &[f32] {
        &self.returns[..self.pos]
    }

    /// Computed advantages slice `A_t` for the active `[0..len()]` rollout.
    #[inline]
    pub fn advantages(&self) -> &[f32] {
        &self.advantages[..self.pos]
    }

    /// Active flat observations slice `[len() * obs_dim]`.
    #[inline]
    pub fn obs(&self) -> &[f32] {
        &self.obs[..self.pos * self.obs_dim]
    }

    /// Active flat actions slice `[len() * act_dim]`.
    #[inline]
    pub fn actions(&self) -> &[f32] {
        &self.actions[..self.pos * self.act_dim]
    }

    /// Active log-probabilities slice `[len()]`.
    #[inline]
    pub fn log_probs(&self) -> &[f32] {
        &self.log_probs[..self.pos]
    }

    /// Active value estimates slice `[len()]`.
    #[inline]
    pub fn values(&self) -> &[f32] {
        &self.values[..self.pos]
    }
}

#[inline]
fn next_unit_f64(rng: &mut FastRng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn validate_buffer_dims(
    name: &str,
    capacity: usize,
    obs_dim: usize,
    act_dim: usize,
) -> OchreResult<()> {
    if capacity == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{name} capacity must be > 0 ( >_< )"
        )));
    }
    if obs_dim == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{name} obs_dim must be > 0 ( >_< )"
        )));
    }
    if act_dim == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{name} act_dim must be > 0 ( >_< )"
        )));
    }
    Ok(())
}

fn validate_transition_slices(
    name: &str,
    obs: &[f32],
    action: &[f32],
    next_obs: &[f32],
    obs_dim: usize,
    act_dim: usize,
) -> OchreResult<()> {
    if obs.len() != obs_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{name} obs length {} does not match obs_dim={obs_dim} ( >_< )",
            obs.len()
        )));
    }
    if next_obs.len() != obs_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{name} next_obs length {} does not match obs_dim={obs_dim} ( >_< )",
            next_obs.len()
        )));
    }
    if action.len() != act_dim {
        return Err(OchreError::InvalidParameter(format!(
            "{name} action length {} does not match act_dim={act_dim} ( >_< )",
            action.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_replay_buffer_wrap_around_and_sample() {
        let mut buf = ReplayBuffer::new(4, 2, 1, true, 42).unwrap();
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 4);
        assert_eq!(buf.obs_dim(), 2);
        assert_eq!(buf.act_dim(), 1);
        assert!(buf.sample(1).is_err());

        // Push 7 transitions into capacity 4 -> buffer should retain steps 3, 4, 5, 6.
        for i in 0..7 {
            let v = i as f32;
            buf.push(
                &[v, v + 0.5],
                &[v],
                v * 10.0,
                &[v + 1.0, v + 1.5],
                i % 2 == 1,
            )
            .unwrap();
        }
        assert_eq!(buf.len(), 4);
        assert!(!buf.is_empty());

        assert!(buf.sample(5).is_err());

        for _ in 0..16 {
            let batch = buf.sample(4).unwrap();
            assert_eq!(batch.batch_size, 4);
            assert_eq!(batch.obs.len(), 8);
            assert_eq!(batch.actions.len(), 4);
            assert_eq!(batch.rewards.len(), 4);
            assert_eq!(batch.next_obs.len(), 8);
            assert_eq!(batch.dones.len(), 4);

            for b in 0..batch.batch_size {
                let step = batch.obs[b * 2];
                assert!(
                    (3.0..=6.0).contains(&step),
                    "expected overwritten entries to be gone, got step={step}"
                );
                assert!((batch.obs[b * 2 + 1] - (step + 0.5)).abs() < 1e-6);
                assert!((batch.actions[b] - step).abs() < 1e-6);
                assert!((batch.rewards[b] - step * 10.0).abs() < 1e-6);
                assert!((batch.next_obs[b * 2] - (step + 1.0)).abs() < 1e-6);
                let expected_done = if (step as usize) % 2 == 1 { 1.0 } else { 0.0 };
                assert!((batch.dones[b] - expected_done).abs() < 1e-6);
            }
        }

        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
    }

    #[test]
    fn test_prioritized_replay_buffer_sumtree_invariants_and_is_weights() {
        let alpha = 0.6;
        let beta = 0.4;
        let mut per = PrioritizedReplayBuffer::new(5, 2, 1, true, alpha, beta, 0.1, 7).unwrap();

        for i in 0..5 {
            let v = i as f32;
            per.push(&[v, -v], &[v], v, &[v + 1.0, -(v + 1.0)], false)
                .unwrap();
        }
        assert_eq!(per.len(), 5);
        // Initially every leaf has max_priority^alpha == 1.0 -> total == 5.0, min == 1.0.
        assert!((per.total_priority() - 5.0).abs() < 1e-12);
        assert!((per.min_priority() - 1.0).abs() < 1e-12);

        // Update priorities with distinct TD errors.
        let tds = [0.1f32, 0.5, 2.0, 5.0, 10.0];
        per.update_priorities(&[0, 1, 2, 3, 4], &tds).unwrap();

        let expected_leaves: Vec<f64> = tds
            .iter()
            .map(|&td| ((td as f64) + PRIORITIZED_DEFAULT_EPS).powf(alpha))
            .collect();
        let expected_sum: f64 = expected_leaves.iter().sum();
        let expected_min: f64 = expected_leaves
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);

        assert!((per.total_priority() - expected_sum).abs() < 1e-9);
        assert!((per.min_priority() - expected_min).abs() < 1e-9);

        // Sample and verify IS weights match (min_leaf / leaf_i)^beta_before_anneal.
        let pb = per.sample(4).unwrap();
        assert_eq!(pb.batch.batch_size, 4);
        assert_eq!(pb.indices.len(), 4);
        assert_eq!(pb.weights.len(), 4);
        assert!((per.beta() - 0.5).abs() < 1e-12);

        for (&idx, &w) in pb.indices.iter().zip(pb.weights.iter()) {
            assert!(idx < 5);
            let expected_w = (expected_min / expected_leaves[idx]).powf(beta) as f32;
            assert!(
                (w - expected_w).abs() < 1e-5,
                "idx={idx}: got weight={w}, expected={expected_w}"
            );
            assert!(w > 0.0 && w <= 1.0 + 1e-6);
        }

        // High-priority leaf (idx=4) should be sampled far more often than lowest (idx=0).
        let mut counts = [0usize; 5];
        for _ in 0..200 {
            let s = per.sample(5).unwrap();
            for idx in s.indices {
                counts[idx] += 1;
            }
        }
        assert!(
            counts[4] > counts[0] * 3,
            "expected high-TD transition to dominate sampling, counts={counts:?}"
        );
        // Beta must clamp cleanly at 1.0.
        assert!((per.beta() - 1.0).abs() < 1e-12);

        // Overwrite slot 0 via wrap-around and confirm SumTree updates cleanly to max_priority^alpha.
        per.push(&[99.0, -99.0], &[1.0], 42.0, &[100.0, -100.0], true)
            .unwrap();
        assert_eq!(per.len(), 5);
        let new_leaf0 = per.max_priority().powf(alpha);
        let expected_wrapped_sum = new_leaf0 + expected_leaves[1..].iter().sum::<f64>();
        assert!((per.total_priority() - expected_wrapped_sum).abs() < 1e-9);
        assert!((per.min_priority() - expected_leaves[1]).abs() < 1e-9);
    }

    #[test]
    fn test_rollout_buffer_exact_gae_and_minibatches() {
        let mut rb = RolloutBuffer::new(4, 2, 1).unwrap();
        // Episode 1: steps 0..=1 (terminal at t=1)
        // Episode 2: steps 2..=3 (continues past rollout with last_value=0.6)
        rb.push(&[0.0, 1.0], &[0.0], 1.0, false, 0.5, -0.7).unwrap();
        rb.push(&[1.0, 2.0], &[1.0], 2.0, true, 0.8, -0.5).unwrap();
        rb.push(&[2.0, 3.0], &[0.0], 3.0, false, 0.3, -0.6).unwrap();
        rb.push(&[3.0, 4.0], &[1.0], 4.0, false, 0.4, -0.4).unwrap();
        assert!(rb.is_full());
        assert!(rb.push(&[0.0, 0.0], &[0.0], 0.0, false, 0.0, 0.0).is_err());

        let gamma = 0.99f32;
        let lam = 0.95f32;
        let last_value = 0.6f32;
        rb.compute_returns_and_advantages(last_value, false, gamma, lam, false)
            .unwrap();

        // Exact manual GAE calculation:
        // t=3: delta3 = 4.0 + 0.99*0.6 - 0.4 = 4.194; adv3 = 4.194; ret3 = 4.594
        // t=2: delta2 = 3.0 + 0.99*0.4 - 0.3 = 3.096; adv2 = 3.096 + 0.99*0.95*4.194
        // t=1 (done=true): delta1 = 2.0 - 0.8 = 1.2; adv1 = 1.2; ret1 = 2.0
        // t=0: delta0 = 1.0 + 0.99*0.8 - 0.5 = 1.292; adv0 = 1.292 + 0.99*0.95*1.2
        let adv3 = 4.0 + 0.99 * 0.6 - 0.4;
        let adv2 = (3.0 + 0.99 * 0.4 - 0.3) + 0.99 * 0.95 * adv3;
        let adv1 = 2.0 - 0.8;
        let adv0 = (1.0 + 0.99 * 0.8 - 0.5) + 0.99 * 0.95 * adv1;
        let expected_adv = [adv0, adv1, adv2, adv3];
        let expected_ret = [adv0 + 0.5, adv1 + 0.8, adv2 + 0.3, adv3 + 0.4];

        for t in 0..4 {
            assert!(
                (rb.advantages()[t] - expected_adv[t]).abs() < 1e-4,
                "t={t}: got adv={}, expected={}",
                rb.advantages()[t],
                expected_adv[t]
            );
            assert!(
                (rb.returns()[t] - expected_ret[t]).abs() < 1e-4,
                "t={t}: got ret={}, expected={}",
                rb.returns()[t],
                expected_ret[t]
            );
        }

        // Recompute with advantage normalization: mean ~ 0, std ~ 1, returns unchanged.
        rb.compute_returns_and_advantages(last_value, false, gamma, lam, true)
            .unwrap();
        let mean: f32 = rb.advantages().iter().sum::<f32>() / 4.0;
        let var: f32 = rb
            .advantages()
            .iter()
            .map(|&a| (a - mean).powi(2))
            .sum::<f32>()
            / 4.0;
        assert!(mean.abs() < 1e-5);
        assert!((var.sqrt() - 1.0).abs() < 1e-4);
        for (t, &exp_r) in expected_ret.iter().enumerate() {
            assert!((rb.returns()[t] - exp_r).abs() < 1e-4);
        }

        // Minibatches cover every sample exactly once.
        let mut rng = FastRng::new(99);
        let batches = rb.minibatches(3, &mut rng).unwrap();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].batch_size, 3);
        assert_eq!(batches[1].batch_size, 1);
        let mut seen = Vec::new();
        for b in &batches {
            for r in 0..b.batch_size {
                seen.push(b.obs[r * 2] as usize);
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3]);
    }
}
