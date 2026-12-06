// OchreML Reinforcement Learning Environments Module (＾▽＾)
// Pure-Rust deterministic environments: BanditEnv, GridWorld, CartPole-v1, and Pendulum-v1
// with both single-environment and vectorized batch stepping plus the RustEnv trait.

use crate::error::{OchreError, OchreResult};
use crate::nn::tensor::FastRng;
use std::f64::consts::PI;

// ============================================================================
// Shared Deterministic PRNG Helpers (backed by crate::nn::tensor::FastRng)
// ============================================================================

/// Returns a uniform `f64` in `[0.0, 1.0)` using 53 bits of entropy from `FastRng`.
#[inline]
pub(crate) fn next_f64(rng: &mut FastRng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Returns a uniform `f64` in `[low, high)`.
#[inline]
pub(crate) fn uniform_f64(rng: &mut FastRng, low: f64, high: f64) -> f64 {
    low + (high - low) * next_f64(rng)
}

/// Returns a standard normal `N(0, 1)` `f64` sample via Box-Muller transform.
#[inline]
pub(crate) fn next_normal_f64(rng: &mut FastRng) -> f64 {
    let u1 = next_f64(rng).max(1e-15);
    let u2 = next_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Returns a uniform `usize` in `0..upper` (requires `upper > 0`).
#[inline]
pub(crate) fn next_usize(rng: &mut FastRng, upper: usize) -> usize {
    if upper <= 1 {
        0
    } else {
        (rng.next_u64() as usize) % upper
    }
}

/// Derives a deterministic child seed for sub-environment `idx`.
#[inline]
fn derive_env_seed(seed: u64, idx: usize) -> u64 {
    seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

// ============================================================================
// RustEnv Trait (*≧ω≦*)
// ============================================================================

/// Return tuple `(obs, reward, terminated, truncated)` for a single `RustEnv` step.
pub type StepResult = (Vec<f32>, f64, bool, bool);

/// Vectorized batch step tuple `(next_states, rewards, terminated, truncated)` for discrete state spaces.
pub type DiscreteBatchStep = (Vec<usize>, Vec<f64>, Vec<bool>, Vec<bool>);

/// Vectorized batch step tuple `(flat_obs, rewards, terminated, truncated)` for continuous observation vectors.
pub type VecEnvBatchStep = (Vec<f32>, Vec<f64>, Vec<bool>, Vec<bool>);

/// Zero-GIL Rust environment trait consumed directly by OchreML RL trainers.
pub trait RustEnv {
    /// Dimensionality of flat observation vectors returned by `reset` and `step_*`.
    fn obs_dim(&self) -> usize;

    /// Number of discrete actions (when `is_discrete() == true`) or continuous action dimension.
    fn act_dim(&self) -> usize;

    /// Returns `true` if the environment expects discrete action indices, `false` for continuous vectors.
    fn is_discrete(&self) -> bool;

    /// Optional `(low, high)` bounds for continuous action spaces; `None` for discrete spaces.
    fn action_bounds(&self) -> Option<(Vec<f32>, Vec<f32>)>;

    /// Resets the environment (optionally re-seeding) and returns the initial observation.
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32>;

    /// Advances the environment by one discrete action, returning `(obs, reward, terminated, truncated)`.
    fn step_discrete(&mut self, action: usize) -> OchreResult<(Vec<f32>, f64, bool, bool)>;

    /// Advances the environment by one continuous action, returning `(obs, reward, terminated, truncated)`.
    fn step_continuous(&mut self, action: &[f32]) -> OchreResult<(Vec<f32>, f64, bool, bool)>;
}

// ============================================================================
// BanditEnv: K-Armed Bernoulli / Gaussian Multi-Armed Bandit
// ============================================================================

/// Reward distribution family for `BanditEnv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BanditRewardKind {
    Bernoulli,
    Gaussian,
}

impl BanditRewardKind {
    fn parse(s: &str) -> OchreResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bernoulli" => Ok(Self::Bernoulli),
            "gaussian" => Ok(Self::Gaussian),
            other => Err(OchreError::InvalidParameter(format!(
                "BanditEnv reward_type must be 'bernoulli' or 'gaussian', got '{other}' ( >_< )"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Bernoulli => "bernoulli",
            Self::Gaussian => "gaussian",
        }
    }
}

/// K-armed Bernoulli or Gaussian multi-armed bandit environment (＾▽＾)
#[derive(Clone, Debug)]
pub struct BanditEnv {
    n_arms: usize,
    reward_kind: BanditRewardKind,
    means: Vec<f64>,
    stds: Vec<f64>,
    num_envs: usize,
    seed: u64,
    rngs: Vec<FastRng>,
}

impl BanditEnv {
    /// Creates a new K-armed `BanditEnv`.
    ///
    /// - `reward_type`: `"bernoulli"` (means in `[0, 1]`) or `"gaussian"` (arbitrary finite means & non-negative stds).
    /// - `stds`: optional per-arm standard deviations; defaults to `0.0` for Bernoulli and `1.0` for Gaussian.
    pub fn new(
        n_arms: usize,
        reward_type: &str,
        means: Vec<f64>,
        stds: Option<Vec<f64>>,
        num_envs: usize,
        seed: u64,
    ) -> OchreResult<Self> {
        if n_arms == 0 {
            return Err(OchreError::InvalidParameter(
                "BanditEnv requires n_arms >= 1 ( >_< )".to_string(),
            ));
        }
        if num_envs == 0 {
            return Err(OchreError::InvalidParameter(
                "BanditEnv requires num_envs >= 1 ( >_< )".to_string(),
            ));
        }
        let reward_kind = BanditRewardKind::parse(reward_type)?;

        if means.len() != n_arms {
            return Err(OchreError::InvalidParameter(format!(
                "BanditEnv means length ({}) must equal n_arms ({n_arms}) ( >_< )",
                means.len()
            )));
        }
        for (i, &m) in means.iter().enumerate() {
            if !m.is_finite() {
                return Err(OchreError::InvalidParameter(format!(
                    "BanditEnv mean at arm {i} must be finite ( >_< )"
                )));
            }
            if reward_kind == BanditRewardKind::Bernoulli && !(0.0..=1.0).contains(&m) {
                return Err(OchreError::InvalidParameter(format!(
                    "Bernoulli BanditEnv probability at arm {i} ({m}) must be in [0.0, 1.0] ( >_< )"
                )));
            }
        }

        let stds = match stds {
            Some(s) => {
                if s.len() != n_arms {
                    return Err(OchreError::InvalidParameter(format!(
                        "BanditEnv stds length ({}) must equal n_arms ({n_arms}) ( >_< )",
                        s.len()
                    )));
                }
                for (i, &sd) in s.iter().enumerate() {
                    if !sd.is_finite() || sd < 0.0 {
                        return Err(OchreError::InvalidParameter(format!(
                            "BanditEnv std at arm {i} ({sd}) must be finite and >= 0.0 ( >_< )"
                        )));
                    }
                }
                s
            }
            None => match reward_kind {
                BanditRewardKind::Bernoulli => vec![0.0; n_arms],
                BanditRewardKind::Gaussian => vec![1.0; n_arms],
            },
        };

        let rngs = (0..num_envs)
            .map(|i| FastRng::new(derive_env_seed(seed, i)))
            .collect();

        Ok(Self {
            n_arms,
            reward_kind,
            means,
            stds,
            num_envs,
            seed,
            rngs,
        })
    }

    pub fn n_arms(&self) -> usize {
        self.n_arms
    }

    pub fn reward_type(&self) -> &str {
        self.reward_kind.as_str()
    }

    pub fn means(&self) -> &[f64] {
        &self.means
    }

    pub fn stds(&self) -> &[f64] {
        &self.stds
    }

    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the index of the arm with the highest true expected reward.
    pub fn optimal_arm(&self) -> usize {
        let mut best_idx = 0usize;
        let mut best_val = self.means[0];
        for (i, &m) in self.means.iter().enumerate().skip(1) {
            if m > best_val {
                best_val = m;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Resets PRNG state (re-seeding if `seed` is provided) and returns a 1D placeholder observation.
    pub fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        if let Some(s) = seed {
            self.seed = s;
            self.rngs[0] = FastRng::new(derive_env_seed(s, 0));
        }
        vec![0.0f32]
    }

    /// Resets all vectorized bandit instances and returns flat `[num_envs]` placeholder observations.
    pub fn reset_batch(&mut self, seed: Option<u64>) -> Vec<f32> {
        if let Some(s) = seed {
            self.seed = s;
            for (i, rng) in self.rngs.iter_mut().enumerate() {
                *rng = FastRng::new(derive_env_seed(s, i));
            }
        }
        vec![0.0f32; self.num_envs]
    }

    #[inline]
    fn sample_arm(&mut self, env_idx: usize, arm: usize) -> OchreResult<f64> {
        if arm >= self.n_arms {
            return Err(OchreError::InvalidParameter(format!(
                "Bandit arm {arm} out of bounds for n_arms={} ( >_< )",
                self.n_arms
            )));
        }
        let rng = &mut self.rngs[env_idx];
        let reward = match self.reward_kind {
            BanditRewardKind::Bernoulli => {
                if next_f64(rng) < self.means[arm] {
                    1.0
                } else {
                    0.0
                }
            }
            BanditRewardKind::Gaussian => self.means[arm] + self.stds[arm] * next_normal_f64(rng),
        };
        Ok(reward)
    }

    /// Pulls a single arm on sub-environment 0 and returns the sampled reward.
    pub fn step(&mut self, arm: usize) -> OchreResult<f64> {
        self.sample_arm(0, arm)
    }

    /// Pulls one arm per vectorized sub-environment and returns a reward vector of length `num_envs`.
    pub fn step_batch(&mut self, arms: &[usize]) -> OchreResult<Vec<f64>> {
        if arms.len() != self.num_envs {
            return Err(OchreError::InvalidParameter(format!(
                "BanditEnv::step_batch expected {} arms, got {} ( >_< )",
                self.num_envs,
                arms.len()
            )));
        }
        let mut rewards = Vec::with_capacity(self.num_envs);
        for (i, &arm) in arms.iter().enumerate() {
            rewards.push(self.sample_arm(i, arm)?);
        }
        Ok(rewards)
    }
}

impl RustEnv for BanditEnv {
    fn obs_dim(&self) -> usize {
        1
    }

    fn act_dim(&self) -> usize {
        self.n_arms
    }

    fn is_discrete(&self) -> bool {
        true
    }

    fn action_bounds(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        None
    }

    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        BanditEnv::reset(self, seed)
    }

    fn step_discrete(&mut self, action: usize) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        let reward = self.step(action)?;
        Ok((vec![0.0f32], reward, false, false))
    }

    fn step_continuous(&mut self, _action: &[f32]) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        Err(OchreError::InvalidParameter(
            "BanditEnv uses discrete arm indices; call step_discrete() instead ( >_< )".to_string(),
        ))
    }
}

// ============================================================================
// GridWorld: Discrete 2D Grid Navigation Environment (*≧ω≦*)
// ============================================================================

/// Discrete 2D GridWorld with obstacles, goal reward, step penalty, and vectorized stepping.
///
/// Actions: `0 = Up`, `1 = Down`, `2 = Left`, `3 = Right`.
/// Discrete states are encoded in row-major order `row * cols + col` in `0..rows*cols`.
#[derive(Clone, Debug)]
pub struct GridWorld {
    rows: usize,
    cols: usize,
    start: usize,
    goal: usize,
    obstacles: Vec<usize>,
    obstacle_mask: Vec<bool>,
    step_penalty: f64,
    goal_reward: f64,
    max_steps: usize,
    num_envs: usize,
    seed: u64,
    states: Vec<usize>,
    env_steps: Vec<usize>,
}

impl GridWorld {
    /// Creates a new `GridWorld` environment with validated geometry and rewards.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rows: usize,
        cols: usize,
        start: usize,
        goal: usize,
        obstacles: Vec<usize>,
        step_penalty: f64,
        goal_reward: f64,
        max_steps: usize,
        num_envs: usize,
        seed: u64,
    ) -> OchreResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(OchreError::InvalidParameter(
                "GridWorld requires rows >= 1 and cols >= 1 ( >_< )".to_string(),
            ));
        }
        let n_states = rows.checked_mul(cols).ok_or_else(|| {
            OchreError::InvalidParameter("GridWorld rows * cols overflowed usize ( >_< )".into())
        })?;
        if start >= n_states {
            return Err(OchreError::InvalidParameter(format!(
                "GridWorld start state {start} out of bounds for {n_states} states ( >_< )"
            )));
        }
        if goal >= n_states {
            return Err(OchreError::InvalidParameter(format!(
                "GridWorld goal state {goal} out of bounds for {n_states} states ( >_< )"
            )));
        }
        if !step_penalty.is_finite() || !goal_reward.is_finite() {
            return Err(OchreError::InvalidParameter(
                "GridWorld step_penalty and goal_reward must be finite numbers ( >_< )".to_string(),
            ));
        }
        if max_steps == 0 {
            return Err(OchreError::InvalidParameter(
                "GridWorld requires max_steps >= 1 ( >_< )".to_string(),
            ));
        }
        if num_envs == 0 {
            return Err(OchreError::InvalidParameter(
                "GridWorld requires num_envs >= 1 ( >_< )".to_string(),
            ));
        }

        let mut obstacle_mask = vec![false; n_states];
        let mut clean_obstacles = Vec::with_capacity(obstacles.len());
        for &cell in &obstacles {
            if cell >= n_states {
                return Err(OchreError::InvalidParameter(format!(
                    "GridWorld obstacle cell {cell} out of bounds for {n_states} states ( >_< )"
                )));
            }
            if cell == start || cell == goal {
                return Err(OchreError::InvalidParameter(format!(
                    "GridWorld obstacle cell {cell} cannot overlap start ({start}) or goal ({goal}) ( >_< )"
                )));
            }
            if !obstacle_mask[cell] {
                obstacle_mask[cell] = true;
                clean_obstacles.push(cell);
            }
        }

        Ok(Self {
            rows,
            cols,
            start,
            goal,
            obstacles: clean_obstacles,
            obstacle_mask,
            step_penalty,
            goal_reward,
            max_steps,
            num_envs,
            seed,
            states: vec![start; num_envs],
            env_steps: vec![0; num_envs],
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn n_states(&self) -> usize {
        self.rows * self.cols
    }

    pub fn n_actions(&self) -> usize {
        4
    }

    pub fn start(&self) -> usize {
        self.start
    }

    pub fn goal(&self) -> usize {
        self.goal
    }

    pub fn obstacles(&self) -> &[usize] {
        &self.obstacles
    }

    pub fn step_penalty(&self) -> f64 {
        self.step_penalty
    }

    pub fn goal_reward(&self) -> f64 {
        self.goal_reward
    }

    pub fn max_steps(&self) -> usize {
        self.max_steps
    }

    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the current discrete state index of sub-environment 0.
    pub fn state(&self) -> usize {
        self.states[0]
    }

    /// Converts a discrete state index into `(row, col)` coordinates.
    pub fn state_to_coords(&self, state: usize) -> (usize, usize) {
        (state / self.cols, state % self.cols)
    }

    /// Encodes a discrete state index as a one-hot `f32` vector of length `rows * cols`.
    pub fn state_to_one_hot(&self, state: usize) -> Vec<f32> {
        let mut obs = vec![0.0f32; self.n_states()];
        if state < obs.len() {
            obs[state] = 1.0;
        }
        obs
    }

    /// Resets sub-environment 0 to `start` and returns the discrete start state.
    pub fn reset(&mut self, seed: Option<u64>) -> usize {
        if let Some(s) = seed {
            self.seed = s;
        }
        self.states[0] = self.start;
        self.env_steps[0] = 0;
        self.start
    }

    /// Resets all vectorized sub-environments to `start` and returns their discrete states.
    pub fn reset_batch(&mut self, seed: Option<u64>) -> Vec<usize> {
        if let Some(s) = seed {
            self.seed = s;
        }
        self.states.fill(self.start);
        self.env_steps.fill(0);
        self.states.clone()
    }

    fn step_inner(
        &mut self,
        env_idx: usize,
        action: usize,
    ) -> OchreResult<(usize, f64, bool, bool)> {
        if action >= 4 {
            return Err(OchreError::InvalidParameter(format!(
                "GridWorld action {action} out of bounds; expected 0 (Up), 1 (Down), 2 (Left), or 3 (Right) ( >_< )"
            )));
        }

        let cur = self.states[env_idx];
        let r = cur / self.cols;
        let c = cur % self.cols;

        let (nr, nc) = match action {
            0 => (r.saturating_sub(1), c),
            1 => ((r + 1).min(self.rows - 1), c),
            2 => (r, c.saturating_sub(1)),
            3 => (r, (c + 1).min(self.cols - 1)),
            _ => unreachable!(),
        };

        let candidate = nr * self.cols + nc;
        let next_state = if self.obstacle_mask[candidate] {
            cur
        } else {
            candidate
        };

        self.states[env_idx] = next_state;
        self.env_steps[env_idx] += 1;

        let terminated = next_state == self.goal;
        let truncated = !terminated && self.env_steps[env_idx] >= self.max_steps;
        let reward = if terminated {
            self.goal_reward
        } else {
            self.step_penalty
        };

        Ok((next_state, reward, terminated, truncated))
    }

    /// Steps sub-environment 0 with `action`, returning `(next_state, reward, terminated, truncated)`.
    pub fn step(&mut self, action: usize) -> OchreResult<(usize, f64, bool, bool)> {
        self.step_inner(0, action)
    }

    /// Vectorized step across all `num_envs` sub-environments with same-step auto-reset on done envs.
    ///
    /// Returns `(next_states, rewards, terminated, truncated)`.
    pub fn step_batch(&mut self, actions: &[usize]) -> OchreResult<DiscreteBatchStep> {
        if actions.len() != self.num_envs {
            return Err(OchreError::InvalidParameter(format!(
                "GridWorld::step_batch expected {} actions, got {} ( >_< )",
                self.num_envs,
                actions.len()
            )));
        }
        let mut next_states = Vec::with_capacity(self.num_envs);
        let mut rewards = Vec::with_capacity(self.num_envs);
        let mut terminated = Vec::with_capacity(self.num_envs);
        let mut truncated = Vec::with_capacity(self.num_envs);

        for (i, &act) in actions.iter().enumerate() {
            let (mut s, r, term, trunc) = self.step_inner(i, act)?;
            if term || trunc {
                self.states[i] = self.start;
                self.env_steps[i] = 0;
                s = self.start;
            }
            next_states.push(s);
            rewards.push(r);
            terminated.push(term);
            truncated.push(trunc);
        }

        Ok((next_states, rewards, terminated, truncated))
    }
}

impl RustEnv for GridWorld {
    fn obs_dim(&self) -> usize {
        self.n_states()
    }

    fn act_dim(&self) -> usize {
        4
    }

    fn is_discrete(&self) -> bool {
        true
    }

    fn action_bounds(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        None
    }

    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        let s = GridWorld::reset(self, seed);
        self.state_to_one_hot(s)
    }

    fn step_discrete(&mut self, action: usize) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        let (s, r, term, trunc) = self.step(action)?;
        Ok((self.state_to_one_hot(s), r, term, trunc))
    }

    fn step_continuous(&mut self, _action: &[f32]) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        Err(OchreError::InvalidParameter(
            "GridWorld uses discrete actions (0..4); call step_discrete() instead ( >_< )"
                .to_string(),
        ))
    }
}

// ============================================================================
// CartPole: Classic CartPole-v1 Physics Environment (＾▽＾)
// ============================================================================

const CARTPOLE_GRAVITY: f64 = 9.8;
const CARTPOLE_MASSCART: f64 = 1.0;
const CARTPOLE_MASSPOLE: f64 = 0.1;
const CARTPOLE_TOTAL_MASS: f64 = CARTPOLE_MASSPOLE + CARTPOLE_MASSCART;
const CARTPOLE_LENGTH: f64 = 0.5;
const CARTPOLE_POLEMASS_LENGTH: f64 = CARTPOLE_MASSPOLE * CARTPOLE_LENGTH;
const CARTPOLE_FORCE_MAG: f64 = 10.0;
const CARTPOLE_TAU: f64 = 0.02;
const CARTPOLE_THETA_THRESHOLD_RADIANS: f64 = 12.0 * 2.0 * PI / 360.0;
const CARTPOLE_X_THRESHOLD: f64 = 2.4;

/// Classic CartPole-v1 control environment with 4D observation `[x, x_dot, theta, theta_dot]`
/// and 2 discrete actions (`0 = Push Left`, `1 = Push Right`).
#[derive(Clone, Debug)]
pub struct CartPole {
    max_steps: usize,
    num_envs: usize,
    seed: u64,
    /// Per-env `[x, x_dot, theta, theta_dot]` in `f64` for exact physics integration.
    states: Vec<[f64; 4]>,
    env_steps: Vec<usize>,
    already_terminated: Vec<bool>,
    rngs: Vec<FastRng>,
}

impl CartPole {
    /// Creates a new `CartPole` environment (default Gymnasium `max_steps = 500`).
    pub fn new(max_steps: usize, num_envs: usize, seed: u64) -> OchreResult<Self> {
        if max_steps == 0 {
            return Err(OchreError::InvalidParameter(
                "CartPole requires max_steps >= 1 ( >_< )".to_string(),
            ));
        }
        if num_envs == 0 {
            return Err(OchreError::InvalidParameter(
                "CartPole requires num_envs >= 1 ( >_< )".to_string(),
            ));
        }

        let mut env = Self {
            max_steps,
            num_envs,
            seed,
            states: vec![[0.0; 4]; num_envs],
            env_steps: vec![0; num_envs],
            already_terminated: vec![false; num_envs],
            rngs: (0..num_envs)
                .map(|i| FastRng::new(derive_env_seed(seed, i)))
                .collect(),
        };
        let _ = env.reset_batch(None);
        Ok(env)
    }

    pub fn max_steps(&self) -> usize {
        self.max_steps
    }

    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the current 4D state of sub-environment 0.
    pub fn state(&self) -> [f64; 4] {
        self.states[0]
    }

    #[inline]
    fn reset_single(&mut self, env_idx: usize) -> [f32; 4] {
        let rng = &mut self.rngs[env_idx];
        let s = [
            uniform_f64(rng, -0.05, 0.05),
            uniform_f64(rng, -0.05, 0.05),
            uniform_f64(rng, -0.05, 0.05),
            uniform_f64(rng, -0.05, 0.05),
        ];
        self.states[env_idx] = s;
        self.env_steps[env_idx] = 0;
        self.already_terminated[env_idx] = false;
        [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32]
    }

    /// Resets sub-environment 0 and returns `[x, x_dot, theta, theta_dot]`.
    pub fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        if let Some(s) = seed {
            self.seed = s;
            self.rngs[0] = FastRng::new(derive_env_seed(s, 0));
        }
        self.reset_single(0).to_vec()
    }

    /// Resets all `num_envs` sub-environments and returns flat `[num_envs * 4]` observations.
    pub fn reset_batch(&mut self, seed: Option<u64>) -> Vec<f32> {
        if let Some(s) = seed {
            self.seed = s;
            for (i, rng) in self.rngs.iter_mut().enumerate() {
                *rng = FastRng::new(derive_env_seed(s, i));
            }
        }
        let mut obs = Vec::with_capacity(self.num_envs * 4);
        for i in 0..self.num_envs {
            obs.extend_from_slice(&self.reset_single(i));
        }
        obs
    }

    fn step_inner(
        &mut self,
        env_idx: usize,
        action: usize,
    ) -> OchreResult<([f32; 4], f64, bool, bool)> {
        if action >= 2 {
            return Err(OchreError::InvalidParameter(format!(
                "CartPole action {action} out of bounds; expected 0 (Left) or 1 (Right) ( >_< )"
            )));
        }

        let [x, x_dot, theta, theta_dot] = self.states[env_idx];
        let force = if action == 1 {
            CARTPOLE_FORCE_MAG
        } else {
            -CARTPOLE_FORCE_MAG
        };

        let costheta = theta.cos();
        let sintheta = theta.sin();

        let temp = (force + CARTPOLE_POLEMASS_LENGTH * theta_dot * theta_dot * sintheta)
            / CARTPOLE_TOTAL_MASS;
        let thetaacc = (CARTPOLE_GRAVITY * sintheta - costheta * temp)
            / (CARTPOLE_LENGTH
                * (4.0 / 3.0 - CARTPOLE_MASSPOLE * costheta * costheta / CARTPOLE_TOTAL_MASS));
        let xacc = temp - CARTPOLE_POLEMASS_LENGTH * thetaacc * costheta / CARTPOLE_TOTAL_MASS;

        let new_x = x + CARTPOLE_TAU * x_dot;
        let new_x_dot = x_dot + CARTPOLE_TAU * xacc;
        let new_theta = theta + CARTPOLE_TAU * theta_dot;
        let new_theta_dot = theta_dot + CARTPOLE_TAU * thetaacc;

        self.states[env_idx] = [new_x, new_x_dot, new_theta, new_theta_dot];
        self.env_steps[env_idx] += 1;

        let terminated = new_x < -CARTPOLE_X_THRESHOLD
            || new_x > CARTPOLE_X_THRESHOLD
            || new_theta < -CARTPOLE_THETA_THRESHOLD_RADIANS
            || new_theta > CARTPOLE_THETA_THRESHOLD_RADIANS;
        let truncated = !terminated && self.env_steps[env_idx] >= self.max_steps;

        let reward = if !terminated {
            1.0
        } else if !self.already_terminated[env_idx] {
            self.already_terminated[env_idx] = true;
            1.0
        } else {
            0.0
        };

        Ok((
            [
                new_x as f32,
                new_x_dot as f32,
                new_theta as f32,
                new_theta_dot as f32,
            ],
            reward,
            terminated,
            truncated,
        ))
    }

    /// Steps sub-environment 0 with `action` (`0` or `1`), returning `(obs, reward, terminated, truncated)`.
    pub fn step(&mut self, action: usize) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        let (obs, reward, terminated, truncated) = self.step_inner(0, action)?;
        Ok((obs.to_vec(), reward, terminated, truncated))
    }

    /// Vectorized step across all `num_envs` sub-environments with same-step auto-reset on done envs.
    ///
    /// Returns `(flat_obs, rewards, terminated, truncated)` where `flat_obs` has length `num_envs * 4`.
    pub fn step_batch(&mut self, actions: &[usize]) -> OchreResult<VecEnvBatchStep> {
        if actions.len() != self.num_envs {
            return Err(OchreError::InvalidParameter(format!(
                "CartPole::step_batch expected {} actions, got {} ( >_< )",
                self.num_envs,
                actions.len()
            )));
        }

        let mut flat_obs = Vec::with_capacity(self.num_envs * 4);
        let mut rewards = Vec::with_capacity(self.num_envs);
        let mut terminated = Vec::with_capacity(self.num_envs);
        let mut truncated = Vec::with_capacity(self.num_envs);

        for (i, &act) in actions.iter().enumerate() {
            let (mut obs, r, term, trunc) = self.step_inner(i, act)?;
            if term || trunc {
                obs = self.reset_single(i);
            }
            flat_obs.extend_from_slice(&obs);
            rewards.push(r);
            terminated.push(term);
            truncated.push(trunc);
        }

        Ok((flat_obs, rewards, terminated, truncated))
    }
}

impl RustEnv for CartPole {
    fn obs_dim(&self) -> usize {
        4
    }

    fn act_dim(&self) -> usize {
        2
    }

    fn is_discrete(&self) -> bool {
        true
    }

    fn action_bounds(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        None
    }

    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        CartPole::reset(self, seed)
    }

    fn step_discrete(&mut self, action: usize) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        self.step(action)
    }

    fn step_continuous(&mut self, _action: &[f32]) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        Err(OchreError::InvalidParameter(
            "CartPole uses discrete actions (0 or 1); call step_discrete() instead ( >_< )"
                .to_string(),
        ))
    }
}

// ============================================================================
// Pendulum: Classic Pendulum-v1 Continuous Control Environment (*≧ω≦*)
// ============================================================================

const PENDULUM_MAX_SPEED: f64 = 8.0;
const PENDULUM_MAX_TORQUE: f64 = 2.0;
const PENDULUM_DT: f64 = 0.05;
const PENDULUM_G: f64 = 10.0;
const PENDULUM_M: f64 = 1.0;
const PENDULUM_L: f64 = 1.0;

#[inline]
fn angle_normalize(x: f64) -> f64 {
    ((x + PI).rem_euclid(2.0 * PI)) - PI
}

/// Classic Pendulum-v1 continuous control environment with 3D observation `[cos(theta), sin(theta), theta_dot]`
/// and 1D continuous torque action in `[-2.0, 2.0]`.
#[derive(Clone, Debug)]
pub struct Pendulum {
    max_steps: usize,
    num_envs: usize,
    seed: u64,
    /// Per-env `(theta, theta_dot)` in `f64` for exact physics integration.
    states: Vec<[f64; 2]>,
    env_steps: Vec<usize>,
    rngs: Vec<FastRng>,
}

impl Pendulum {
    /// Creates a new `Pendulum` environment (default Gymnasium `max_steps = 200`).
    pub fn new(max_steps: usize, num_envs: usize, seed: u64) -> OchreResult<Self> {
        if max_steps == 0 {
            return Err(OchreError::InvalidParameter(
                "Pendulum requires max_steps >= 1 ( >_< )".to_string(),
            ));
        }
        if num_envs == 0 {
            return Err(OchreError::InvalidParameter(
                "Pendulum requires num_envs >= 1 ( >_< )".to_string(),
            ));
        }

        let mut env = Self {
            max_steps,
            num_envs,
            seed,
            states: vec![[0.0; 2]; num_envs],
            env_steps: vec![0; num_envs],
            rngs: (0..num_envs)
                .map(|i| FastRng::new(derive_env_seed(seed, i)))
                .collect(),
        };
        let _ = env.reset_batch(None);
        Ok(env)
    }

    pub fn max_steps(&self) -> usize {
        self.max_steps
    }

    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the internal `(theta, theta_dot)` state of sub-environment 0.
    pub fn state(&self) -> [f64; 2] {
        self.states[0]
    }

    #[inline]
    fn obs_from_state(s: [f64; 2]) -> [f32; 3] {
        [s[0].cos() as f32, s[0].sin() as f32, s[1] as f32]
    }

    #[inline]
    fn reset_single(&mut self, env_idx: usize) -> [f32; 3] {
        let rng = &mut self.rngs[env_idx];
        let th = uniform_f64(rng, -PI, PI);
        let thdot = uniform_f64(rng, -1.0, 1.0);
        self.states[env_idx] = [th, thdot];
        self.env_steps[env_idx] = 0;
        Self::obs_from_state([th, thdot])
    }

    /// Resets sub-environment 0 and returns `[cos(theta), sin(theta), theta_dot]`.
    pub fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        if let Some(s) = seed {
            self.seed = s;
            self.rngs[0] = FastRng::new(derive_env_seed(s, 0));
        }
        self.reset_single(0).to_vec()
    }

    /// Resets all `num_envs` sub-environments and returns flat `[num_envs * 3]` observations.
    pub fn reset_batch(&mut self, seed: Option<u64>) -> Vec<f32> {
        if let Some(s) = seed {
            self.seed = s;
            for (i, rng) in self.rngs.iter_mut().enumerate() {
                *rng = FastRng::new(derive_env_seed(s, i));
            }
        }
        let mut obs = Vec::with_capacity(self.num_envs * 3);
        for i in 0..self.num_envs {
            obs.extend_from_slice(&self.reset_single(i));
        }
        obs
    }

    fn step_inner(
        &mut self,
        env_idx: usize,
        torque: f32,
    ) -> OchreResult<([f32; 3], f64, bool, bool)> {
        if !torque.is_finite() {
            return Err(OchreError::InvalidParameter(
                "Pendulum torque action must be a finite number ( >_< )".to_string(),
            ));
        }
        let [th, thdot] = self.states[env_idx];
        let u = (torque as f64).clamp(-PENDULUM_MAX_TORQUE, PENDULUM_MAX_TORQUE);

        let norm_th = angle_normalize(th);
        let costs = norm_th * norm_th + 0.1 * thdot * thdot + 0.001 * u * u;
        let reward = -costs;

        let newthdot = (thdot
            + (3.0 * PENDULUM_G / (2.0 * PENDULUM_L) * th.sin()
                + 3.0 / (PENDULUM_M * PENDULUM_L * PENDULUM_L) * u)
                * PENDULUM_DT)
            .clamp(-PENDULUM_MAX_SPEED, PENDULUM_MAX_SPEED);
        let newth = th + newthdot * PENDULUM_DT;

        self.states[env_idx] = [newth, newthdot];
        self.env_steps[env_idx] += 1;

        let terminated = false;
        let truncated = self.env_steps[env_idx] >= self.max_steps;

        Ok((
            Self::obs_from_state([newth, newthdot]),
            reward,
            terminated,
            truncated,
        ))
    }

    /// Steps sub-environment 0 with continuous torque `action` (`len == 1`), returning `(obs, reward, terminated, truncated)`.
    pub fn step(&mut self, action: &[f32]) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        if action.len() != 1 {
            return Err(OchreError::InvalidParameter(format!(
                "Pendulum::step expected 1D action slice, got len={} ( >_< )",
                action.len()
            )));
        }
        let (obs, reward, terminated, truncated) = self.step_inner(0, action[0])?;
        Ok((obs.to_vec(), reward, terminated, truncated))
    }

    /// Vectorized step across all `num_envs` sub-environments with same-step auto-reset on truncated envs.
    ///
    /// Expects `actions` of length `num_envs` (1 torque scalar per sub-environment).
    /// Returns `(flat_obs, rewards, terminated, truncated)` where `flat_obs` has length `num_envs * 3`.
    pub fn step_batch(&mut self, actions: &[f32]) -> OchreResult<VecEnvBatchStep> {
        if actions.len() != self.num_envs {
            return Err(OchreError::InvalidParameter(format!(
                "Pendulum::step_batch expected {} actions, got {} ( >_< )",
                self.num_envs,
                actions.len()
            )));
        }

        let mut flat_obs = Vec::with_capacity(self.num_envs * 3);
        let mut rewards = Vec::with_capacity(self.num_envs);
        let mut terminated = Vec::with_capacity(self.num_envs);
        let mut truncated = Vec::with_capacity(self.num_envs);

        for (i, &torque) in actions.iter().enumerate() {
            let (mut obs, r, term, trunc) = self.step_inner(i, torque)?;
            if term || trunc {
                obs = self.reset_single(i);
            }
            flat_obs.extend_from_slice(&obs);
            rewards.push(r);
            terminated.push(term);
            truncated.push(trunc);
        }

        Ok((flat_obs, rewards, terminated, truncated))
    }
}

impl RustEnv for Pendulum {
    fn obs_dim(&self) -> usize {
        3
    }

    fn act_dim(&self) -> usize {
        1
    }

    fn is_discrete(&self) -> bool {
        false
    }

    fn action_bounds(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        Some((
            vec![-(PENDULUM_MAX_TORQUE as f32)],
            vec![PENDULUM_MAX_TORQUE as f32],
        ))
    }

    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        Pendulum::reset(self, seed)
    }

    fn step_discrete(&mut self, _action: usize) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        Err(OchreError::InvalidParameter(
            "Pendulum uses continuous torque actions in [-2.0, 2.0]; call step_continuous() instead ( >_< )"
                .to_string(),
        ))
    }

    fn step_continuous(&mut self, action: &[f32]) -> OchreResult<(Vec<f32>, f64, bool, bool)> {
        self.step(action)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bandit_env_bernoulli_and_gaussian() {
        let mut bern = BanditEnv::new(3, "bernoulli", vec![0.1, 0.9, 0.4], None, 4, 42).unwrap();
        assert_eq!(bern.optimal_arm(), 1);
        assert_eq!(bern.obs_dim(), 1);
        assert_eq!(bern.act_dim(), 3);
        assert!(bern.is_discrete());
        assert_eq!(bern.action_bounds(), None);

        let mut hits = 0.0;
        for _ in 0..2000 {
            let r = bern.step(1).unwrap();
            assert!(r == 0.0 || r == 1.0);
            hits += r;
        }
        let emp_p = hits / 2000.0;
        assert!((emp_p - 0.9).abs() < 0.04, "expected ~0.9, got {emp_p}");

        let batch = bern.step_batch(&[0, 1, 2, 1]).unwrap();
        assert_eq!(batch.len(), 4);
        assert!(bern.step(3).is_err());
        assert!(bern.step_batch(&[0, 1]).is_err());

        let mut gauss = BanditEnv::new(
            2,
            "gaussian",
            vec![-2.0, 3.5],
            Some(vec![0.5, 0.25]),
            2,
            123,
        )
        .unwrap();
        let mut sum = 0.0;
        for _ in 0..4000 {
            sum += gauss.step(1).unwrap();
        }
        let emp_mean = sum / 4000.0;
        assert!(
            (emp_mean - 3.5).abs() < 0.05,
            "expected ~3.5, got {emp_mean}"
        );
    }

    #[test]
    fn test_gridworld_navigation_obstacles_and_batch() {
        // 3x3 grid: start=0 (0,0), goal=8 (2,2), obstacle at 1 (0,1)
        let mut gw = GridWorld::new(3, 3, 0, 8, vec![1], -0.1, 10.0, 20, 2, 7).unwrap();
        assert_eq!(gw.reset(None), 0);

        // Moving right from 0 hits obstacle at 1 -> stays at 0
        let (s, r, term, trunc) = gw.step(3).unwrap();
        assert_eq!(s, 0);
        assert!((r + 0.1).abs() < 1e-12);
        assert!(!term && !trunc);

        // Moving up from 0 hits top boundary -> stays at 0
        let (s, _, _, _) = gw.step(0).unwrap();
        assert_eq!(s, 0);

        // Path: Down (3) -> Down (6) -> Right (7) -> Right (8 = goal)
        assert_eq!(gw.step(1).unwrap().0, 3);
        assert_eq!(gw.step(1).unwrap().0, 6);
        assert_eq!(gw.step(3).unwrap().0, 7);
        let (s, r, term, trunc) = gw.step(3).unwrap();
        assert_eq!(s, 8);
        assert!((r - 10.0).abs() < 1e-12);
        assert!(term && !trunc);

        // RustEnv one-hot check
        let obs = RustEnv::reset(&mut gw, None);
        assert_eq!(obs.len(), 9);
        assert_eq!(obs[0], 1.0);
        let (obs2, _, _, _) = gw.step_discrete(1).unwrap();
        assert_eq!(obs2[3], 1.0);
        assert!(gw.step_continuous(&[0.0]).is_err());

        // Vectorized batch check with auto-reset
        let init_states = gw.reset_batch(None);
        assert_eq!(init_states, vec![0, 0]);
        let (s_b, _, _, _) = gw.step_batch(&[1, 3]).unwrap();
        assert_eq!(s_b, vec![3, 0]); // env0 moved down, env1 blocked by obstacle 1
    }

    #[test]
    fn test_cartpole_physics_and_vectorized_batch() {
        let mut env = CartPole::new(500, 4, 42).unwrap();
        assert_eq!(env.obs_dim(), 4);
        assert_eq!(env.act_dim(), 2);
        assert!(env.is_discrete());
        assert_eq!(env.action_bounds(), None);

        let obs = env.reset(Some(42));
        assert_eq!(obs.len(), 4);
        for &v in &obs {
            assert!((-0.05..=0.05).contains(&v));
        }

        // Pushing constantly in one direction must eventually terminate via angle or position limit
        let mut terminated = false;
        let mut steps = 0usize;
        while steps < 500 {
            let (next_obs, reward, term, trunc) = env.step(1).unwrap();
            assert_eq!(next_obs.len(), 4);
            assert!((reward - 1.0).abs() < 1e-12);
            steps += 1;
            if term {
                terminated = true;
                assert!(!trunc);
                assert!(
                    next_obs[0].abs() > CARTPOLE_X_THRESHOLD as f32
                        || next_obs[2].abs() > CARTPOLE_THETA_THRESHOLD_RADIANS as f32
                );
                break;
            }
        }
        assert!(terminated, "CartPole should fall when always pushing right");
        assert!(
            steps < 50,
            "CartPole should fall quickly, took {steps} steps"
        );

        // Vectorized batch test: runs past termination cleanly via auto-reset
        let init_batch = env.reset_batch(Some(99));
        assert_eq!(init_batch.len(), 16);
        let mut saw_done = false;
        for _ in 0..60 {
            let (b_obs, b_rew, b_term, b_trunc) = env.step_batch(&[1, 0, 1, 0]).unwrap();
            assert_eq!(b_obs.len(), 16);
            assert_eq!(b_rew.len(), 4);
            assert_eq!(b_term.len(), 4);
            assert_eq!(b_trunc.len(), 4);
            for (i, (&t, &tr)) in b_term.iter().zip(b_trunc.iter()).enumerate() {
                if t || tr {
                    saw_done = true;
                    // Auto-reset puts obs back within [-0.05, 0.05]
                    for k in 0..4 {
                        assert!(b_obs[i * 4 + k].abs() <= 0.0501);
                    }
                }
            }
        }
        assert!(saw_done);
        assert!(env.step(2).is_err());
        assert!(env.step_continuous(&[0.0]).is_err());
    }

    #[test]
    fn test_pendulum_physics_and_vectorized_batch() {
        let mut env = Pendulum::new(200, 3, 7).unwrap();
        assert_eq!(env.obs_dim(), 3);
        assert_eq!(env.act_dim(), 1);
        assert!(!env.is_discrete());
        assert_eq!(env.action_bounds(), Some((vec![-2.0], vec![2.0])));

        let obs = env.reset(Some(7));
        assert_eq!(obs.len(), 3);
        // cos^2 + sin^2 == 1
        let norm_sq = obs[0] * obs[0] + obs[1] * obs[1];
        assert!((norm_sq - 1.0).abs() < 1e-5);

        // Run full 200-step episode -> truncates exactly at step 200, never terminates early
        for step_idx in 1..=200 {
            let (next_obs, reward, term, trunc) = env.step(&[1.5]).unwrap();
            assert_eq!(next_obs.len(), 3);
            assert!(reward <= 0.0 && reward.is_finite());
            assert!(!term);
            assert_eq!(trunc, step_idx == 200);
            assert!(next_obs[2].abs() <= (PENDULUM_MAX_SPEED as f32) + 1e-5);
        }

        // Vectorized batch truncation + auto-reset at step 200
        let batch_obs = env.reset_batch(Some(123));
        assert_eq!(batch_obs.len(), 9);
        for step_idx in 1..=205 {
            let (b_obs, b_rew, b_term, b_trunc) = env.step_batch(&[-2.0, 0.0, 2.0]).unwrap();
            assert_eq!(b_obs.len(), 9);
            assert_eq!(b_rew.len(), 3);
            assert!(b_term.iter().all(|&t| !t));
            if step_idx == 200 {
                assert!(b_trunc.iter().all(|&tr| tr));
            } else {
                assert!(b_trunc.iter().all(|&tr| !tr));
            }
        }
        assert!(env.step(&[1.0, 2.0]).is_err());
        assert!(env.step(&[f32::NAN]).is_err());
        assert!(env.step_discrete(0).is_err());
    }
}
