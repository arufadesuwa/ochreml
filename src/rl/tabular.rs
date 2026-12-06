// OchreML Tabular Reinforcement Learning Module (＾▽＾)
// Implements QLearning (TAG 113), SARSA (TAG 114), and ExpectedSARSA (TAG 115)
// over a shared DRY tabular Q-table core with .dit persistence and zero-GIL GridWorld training.

use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_f64, write_f64_vec, write_header, write_i64, write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::tensor::FastRng;
use crate::rl::envs::{GridWorld, next_f64, next_usize};

/// Binary serialization tag for `QLearning` in `.dit` files.
pub const TAG_RL_Q_LEARNING: u8 = 113;
/// Binary serialization tag for `SARSA` in `.dit` files.
pub const TAG_RL_SARSA: u8 = 114;
/// Binary serialization tag for `ExpectedSARSA` in `.dit` files.
pub const TAG_RL_EXPECTED_SARSA: u8 = 115;

// ============================================================================
// Shared Internal Tabular Q-Table Core (*≧ω≦*)
// ============================================================================

#[derive(Clone, Debug)]
struct TabularCore {
    n_states: usize,
    n_actions: usize,
    lr: f64,
    gamma: f64,
    epsilon: f64,
    epsilon_decay: f64,
    min_epsilon: f64,
    seed: u64,
    q_table: Vec<f64>,
    total_steps: usize,
    rng: FastRng,
}

impl TabularCore {
    #[allow(clippy::too_many_arguments)]
    fn new(
        algo_name: &str,
        n_states: usize,
        n_actions: usize,
        lr: f64,
        gamma: f64,
        epsilon: f64,
        epsilon_decay: f64,
        min_epsilon: f64,
        seed: u64,
    ) -> OchreResult<Self> {
        if n_states == 0 || n_actions == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} requires n_states >= 1 and n_actions >= 1 ( >_< )"
            )));
        }
        let table_len = n_states.checked_mul(n_actions).ok_or_else(|| {
            OchreError::InvalidParameter(format!(
                "{algo_name} n_states * n_actions overflowed usize ( >_< )"
            ))
        })?;
        if !lr.is_finite() || !(0.0 < lr && lr <= 1.0) {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} lr ({lr}) must be finite and in (0.0, 1.0] ( >_< )"
            )));
        }
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} gamma ({gamma}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if !epsilon.is_finite() || !(0.0..=1.0).contains(&epsilon) {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} epsilon ({epsilon}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }
        if !epsilon_decay.is_finite() || !(0.0 < epsilon_decay && epsilon_decay <= 1.0) {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} epsilon_decay ({epsilon_decay}) must be finite and in (0.0, 1.0] ( >_< )"
            )));
        }
        if !min_epsilon.is_finite() || !(0.0..=1.0).contains(&min_epsilon) {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} min_epsilon ({min_epsilon}) must be finite and in [0.0, 1.0] ( >_< )"
            )));
        }

        Ok(Self {
            n_states,
            n_actions,
            lr,
            gamma,
            epsilon,
            epsilon_decay,
            min_epsilon,
            seed,
            q_table: vec![0.0; table_len],
            total_steps: 0,
            rng: FastRng::new(seed),
        })
    }

    #[inline]
    fn validate_state(&self, state: usize) -> OchreResult<()> {
        if state >= self.n_states {
            return Err(OchreError::InvalidParameter(format!(
                "State {state} out of bounds for n_states={} ( >_< )",
                self.n_states
            )));
        }
        Ok(())
    }

    #[inline]
    fn validate_action(&self, action: usize) -> OchreResult<()> {
        if action >= self.n_actions {
            return Err(OchreError::InvalidParameter(format!(
                "Action {action} out of bounds for n_actions={} ( >_< )",
                self.n_actions
            )));
        }
        Ok(())
    }

    #[inline]
    fn validate_gridworld(&self, algo_name: &str, env: &GridWorld) -> OchreResult<()> {
        if env.n_states() != self.n_states || env.n_actions() != self.n_actions {
            return Err(OchreError::InvalidParameter(format!(
                "{algo_name} shape ({}x{}) does not match GridWorld ({}x{}) ( >_< )",
                self.n_states,
                self.n_actions,
                env.n_states(),
                env.n_actions()
            )));
        }
        Ok(())
    }

    #[inline]
    fn row(&self, state: usize) -> &[f64] {
        let start = state * self.n_actions;
        &self.q_table[start..start + self.n_actions]
    }

    fn predict(&self, state: usize) -> OchreResult<usize> {
        self.validate_state(state)?;
        let row = self.row(state);
        let mut best_a = 0usize;
        let mut best_q = f64::NEG_INFINITY;
        for (a, &q) in row.iter().enumerate() {
            if q > best_q {
                best_q = q;
                best_a = a;
            }
        }
        Ok(best_a)
    }

    fn select_action(&mut self, state: usize, deterministic: bool) -> OchreResult<usize> {
        self.validate_state(state)?;
        if deterministic {
            return self.predict(state);
        }
        if next_f64(&mut self.rng) < self.epsilon {
            return Ok(next_usize(&mut self.rng, self.n_actions));
        }
        let start = state * self.n_actions;
        let mut best_a = 0usize;
        let mut best_q = f64::NEG_INFINITY;
        let mut tie_count = 0usize;
        for a in 0..self.n_actions {
            let q = self.q_table[start + a];
            if q > best_q + 1e-12 {
                best_q = q;
                best_a = a;
                tie_count = 1;
            } else if (q - best_q).abs() <= 1e-12 {
                tie_count += 1;
                if next_usize(&mut self.rng, tie_count) == 0 {
                    best_a = a;
                }
            }
        }
        Ok(best_a)
    }

    fn q_values(&self, state: usize) -> OchreResult<Vec<f64>> {
        self.validate_state(state)?;
        Ok(self.row(state).to_vec())
    }

    fn max_q(&self, state: usize) -> f64 {
        let mut best = f64::NEG_INFINITY;
        for &q in self.row(state) {
            if q > best {
                best = q;
            }
        }
        best
    }

    fn expected_q(&self, state: usize) -> f64 {
        let row = self.row(state);
        let max_val = self.max_q(state);
        let mut best_count = 0usize;
        for &q in row {
            if (q - max_val).abs() <= 1e-12 {
                best_count += 1;
            }
        }
        let n_act = self.n_actions as f64;
        let base_prob = self.epsilon / n_act;
        let greedy_bonus = (1.0 - self.epsilon) / (best_count.max(1) as f64);

        let mut expected = 0.0;
        for &q in row {
            let prob = if (q - max_val).abs() <= 1e-12 {
                base_prob + greedy_bonus
            } else {
                base_prob
            };
            expected += prob * q;
        }
        expected
    }

    fn apply_td_update(&mut self, state: usize, action: usize, target: f64) -> f64 {
        let idx = state * self.n_actions + action;
        let td_error = target - self.q_table[idx];
        self.q_table[idx] += self.lr * td_error;
        self.total_steps += 1;
        td_error
    }

    fn decay_epsilon(&mut self) {
        self.epsilon = (self.epsilon * self.epsilon_decay).max(self.min_epsilon);
    }

    fn to_bytes(&self, tag: u8) -> Vec<u8> {
        let mut buf = write_header(tag);
        write_usize(&mut buf, self.n_states);
        write_usize(&mut buf, self.n_actions);
        write_f64(&mut buf, self.lr);
        write_f64(&mut buf, self.gamma);
        write_f64(&mut buf, self.epsilon);
        write_f64(&mut buf, self.epsilon_decay);
        write_f64(&mut buf, self.min_epsilon);
        write_i64(&mut buf, self.seed as i64);
        write_f64_vec(&mut buf, &self.q_table);
        write_usize(&mut buf, self.total_steps);
        buf
    }

    fn from_bytes(bytes: &[u8], expected_tag: u8, algo_name: &str) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        check_magic_and_tag(&mut r, expected_tag)?;
        let n_states = r.read_usize()?;
        let n_actions = r.read_usize()?;
        let lr = r.read_f64()?;
        let gamma = r.read_f64()?;
        let epsilon = r.read_f64()?;
        let epsilon_decay = r.read_f64()?;
        let min_epsilon = r.read_f64()?;
        let seed = r.read_i64()? as u64;
        let q_table = r.read_f64_vec()?;
        let total_steps = r.read_usize()?;

        let mut core = Self::new(
            algo_name,
            n_states,
            n_actions,
            lr,
            gamma,
            epsilon,
            epsilon_decay,
            min_epsilon,
            seed,
        )?;
        if q_table.len() != core.q_table.len() || q_table.iter().any(|v| !v.is_finite()) {
            return Err(OchreError::CorruptedDitFile);
        }
        core.q_table = q_table;
        core.total_steps = total_steps;
        core.rng = FastRng::new(seed.wrapping_add(total_steps as u64));
        Ok(core)
    }
}

// ============================================================================
// QLearning: Off-Policy TD Control (TAG 113) (＾▽＾)
// ============================================================================

/// Tabular off-policy Q-Learning agent (`Q(s, a) <- Q(s, a) + lr * [r + gamma * max_a' Q(s', a') - Q(s, a)]`).
#[derive(Clone, Debug)]
pub struct QLearning {
    core: TabularCore,
}

impl QLearning {
    /// Creates a new tabular `QLearning` agent.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_states: usize,
        n_actions: usize,
        lr: f64,
        gamma: f64,
        epsilon: f64,
        epsilon_decay: f64,
        min_epsilon: f64,
        seed: u64,
    ) -> OchreResult<Self> {
        Ok(Self {
            core: TabularCore::new(
                "QLearning",
                n_states,
                n_actions,
                lr,
                gamma,
                epsilon,
                epsilon_decay,
                min_epsilon,
                seed,
            )?,
        })
    }

    pub fn n_states(&self) -> usize {
        self.core.n_states
    }

    pub fn n_actions(&self) -> usize {
        self.core.n_actions
    }

    pub fn lr(&self) -> f64 {
        self.core.lr
    }

    pub fn gamma(&self) -> f64 {
        self.core.gamma
    }

    pub fn epsilon(&self) -> f64 {
        self.core.epsilon
    }

    pub fn epsilon_decay(&self) -> f64 {
        self.core.epsilon_decay
    }

    pub fn min_epsilon(&self) -> f64 {
        self.core.min_epsilon
    }

    pub fn seed(&self) -> u64 {
        self.core.seed
    }

    pub fn total_steps(&self) -> usize {
        self.core.total_steps
    }

    pub fn q_table(&self) -> &[f64] {
        &self.core.q_table
    }

    pub fn q_values(&self, state: usize) -> OchreResult<Vec<f64>> {
        self.core.q_values(state)
    }

    pub fn predict(&self, state: usize) -> OchreResult<usize> {
        self.core.predict(state)
    }

    pub fn select_action(&mut self, state: usize, deterministic: bool) -> OchreResult<usize> {
        self.core.select_action(state, deterministic)
    }

    pub fn decay_epsilon(&mut self) {
        self.core.decay_epsilon();
    }

    /// Performs one off-policy Q-Learning update and returns the TD error.
    pub fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f64,
        next_state: usize,
        done: bool,
    ) -> OchreResult<f64> {
        self.core.validate_state(state)?;
        self.core.validate_action(action)?;
        self.core.validate_state(next_state)?;
        if !reward.is_finite() {
            return Err(OchreError::InvalidParameter(
                "QLearning reward must be a finite number ( >_< )".to_string(),
            ));
        }
        let target = if done {
            reward
        } else {
            reward + self.core.gamma * self.core.max_q(next_state)
        };
        Ok(self.core.apply_td_update(state, action, target))
    }

    /// Trains directly on a Rust `GridWorld` for `episodes` episodes and returns per-episode total rewards.
    pub fn train_gridworld(
        &mut self,
        env: &mut GridWorld,
        episodes: usize,
    ) -> OchreResult<Vec<f64>> {
        self.core.validate_gridworld("QLearning", env)?;
        let mut episode_rewards = Vec::with_capacity(episodes);
        for _ in 0..episodes {
            let mut state = env.reset(None);
            let mut ep_reward = 0.0;
            loop {
                let action = self.select_action(state, false)?;
                let (next_state, reward, terminated, truncated) = env.step(action)?;
                self.update(state, action, reward, next_state, terminated)?;
                ep_reward += reward;
                state = next_state;
                if terminated || truncated {
                    break;
                }
            }
            self.decay_epsilon();
            episode_rewards.push(ep_reward);
        }
        Ok(episode_rewards)
    }

    /// Serializes the agent to OchreML `.dit` binary format (`TAG_RL_Q_LEARNING = 113`).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.core.to_bytes(TAG_RL_Q_LEARNING)
    }

    /// Deserializes a `QLearning` agent from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        Ok(Self {
            core: TabularCore::from_bytes(bytes, TAG_RL_Q_LEARNING, "QLearning")?,
        })
    }
}

// ============================================================================
// SARSA: On-Policy TD Control (TAG 114) (*≧ω≦*)
// ============================================================================

/// Tabular on-policy SARSA agent (`Q(s, a) <- Q(s, a) + lr * [r + gamma * Q(s', a') - Q(s, a)]`).
#[derive(Clone, Debug)]
pub struct SARSA {
    core: TabularCore,
}

impl SARSA {
    /// Creates a new tabular `SARSA` agent.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_states: usize,
        n_actions: usize,
        lr: f64,
        gamma: f64,
        epsilon: f64,
        epsilon_decay: f64,
        min_epsilon: f64,
        seed: u64,
    ) -> OchreResult<Self> {
        Ok(Self {
            core: TabularCore::new(
                "SARSA",
                n_states,
                n_actions,
                lr,
                gamma,
                epsilon,
                epsilon_decay,
                min_epsilon,
                seed,
            )?,
        })
    }

    pub fn n_states(&self) -> usize {
        self.core.n_states
    }

    pub fn n_actions(&self) -> usize {
        self.core.n_actions
    }

    pub fn lr(&self) -> f64 {
        self.core.lr
    }

    pub fn gamma(&self) -> f64 {
        self.core.gamma
    }

    pub fn epsilon(&self) -> f64 {
        self.core.epsilon
    }

    pub fn epsilon_decay(&self) -> f64 {
        self.core.epsilon_decay
    }

    pub fn min_epsilon(&self) -> f64 {
        self.core.min_epsilon
    }

    pub fn seed(&self) -> u64 {
        self.core.seed
    }

    pub fn total_steps(&self) -> usize {
        self.core.total_steps
    }

    pub fn q_table(&self) -> &[f64] {
        &self.core.q_table
    }

    pub fn q_values(&self, state: usize) -> OchreResult<Vec<f64>> {
        self.core.q_values(state)
    }

    pub fn predict(&self, state: usize) -> OchreResult<usize> {
        self.core.predict(state)
    }

    pub fn select_action(&mut self, state: usize, deterministic: bool) -> OchreResult<usize> {
        self.core.select_action(state, deterministic)
    }

    pub fn decay_epsilon(&mut self) {
        self.core.decay_epsilon();
    }

    /// Performs one on-policy SARSA update using `(s, a, r, s', a', done)` and returns the TD error.
    pub fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f64,
        next_state: usize,
        next_action: usize,
        done: bool,
    ) -> OchreResult<f64> {
        self.core.validate_state(state)?;
        self.core.validate_action(action)?;
        self.core.validate_state(next_state)?;
        self.core.validate_action(next_action)?;
        if !reward.is_finite() {
            return Err(OchreError::InvalidParameter(
                "SARSA reward must be a finite number ( >_< )".to_string(),
            ));
        }
        let target = if done {
            reward
        } else {
            let next_q = self.core.q_table[next_state * self.core.n_actions + next_action];
            reward + self.core.gamma * next_q
        };
        Ok(self.core.apply_td_update(state, action, target))
    }

    /// Trains directly on a Rust `GridWorld` for `episodes` episodes and returns per-episode total rewards.
    pub fn train_gridworld(
        &mut self,
        env: &mut GridWorld,
        episodes: usize,
    ) -> OchreResult<Vec<f64>> {
        self.core.validate_gridworld("SARSA", env)?;
        let mut episode_rewards = Vec::with_capacity(episodes);
        for _ in 0..episodes {
            let mut state = env.reset(None);
            let mut action = self.select_action(state, false)?;
            let mut ep_reward = 0.0;
            loop {
                let (next_state, reward, terminated, truncated) = env.step(action)?;
                let next_action = self.select_action(next_state, false)?;
                self.update(state, action, reward, next_state, next_action, terminated)?;
                ep_reward += reward;
                state = next_state;
                action = next_action;
                if terminated || truncated {
                    break;
                }
            }
            self.decay_epsilon();
            episode_rewards.push(ep_reward);
        }
        Ok(episode_rewards)
    }

    /// Serializes the agent to OchreML `.dit` binary format (`TAG_RL_SARSA = 114`).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.core.to_bytes(TAG_RL_SARSA)
    }

    /// Deserializes a `SARSA` agent from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        Ok(Self {
            core: TabularCore::from_bytes(bytes, TAG_RL_SARSA, "SARSA")?,
        })
    }
}

// ============================================================================
// ExpectedSARSA: Expected Value TD Control (TAG 115) (＾▽＾)
// ============================================================================

/// Tabular Expected SARSA agent using the exact expectation under the current epsilon-greedy policy.
#[derive(Clone, Debug)]
pub struct ExpectedSARSA {
    core: TabularCore,
}

impl ExpectedSARSA {
    /// Creates a new tabular `ExpectedSARSA` agent.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_states: usize,
        n_actions: usize,
        lr: f64,
        gamma: f64,
        epsilon: f64,
        epsilon_decay: f64,
        min_epsilon: f64,
        seed: u64,
    ) -> OchreResult<Self> {
        Ok(Self {
            core: TabularCore::new(
                "ExpectedSARSA",
                n_states,
                n_actions,
                lr,
                gamma,
                epsilon,
                epsilon_decay,
                min_epsilon,
                seed,
            )?,
        })
    }

    pub fn n_states(&self) -> usize {
        self.core.n_states
    }

    pub fn n_actions(&self) -> usize {
        self.core.n_actions
    }

    pub fn lr(&self) -> f64 {
        self.core.lr
    }

    pub fn gamma(&self) -> f64 {
        self.core.gamma
    }

    pub fn epsilon(&self) -> f64 {
        self.core.epsilon
    }

    pub fn epsilon_decay(&self) -> f64 {
        self.core.epsilon_decay
    }

    pub fn min_epsilon(&self) -> f64 {
        self.core.min_epsilon
    }

    pub fn seed(&self) -> u64 {
        self.core.seed
    }

    pub fn total_steps(&self) -> usize {
        self.core.total_steps
    }

    pub fn q_table(&self) -> &[f64] {
        &self.core.q_table
    }

    pub fn q_values(&self, state: usize) -> OchreResult<Vec<f64>> {
        self.core.q_values(state)
    }

    pub fn predict(&self, state: usize) -> OchreResult<usize> {
        self.core.predict(state)
    }

    pub fn select_action(&mut self, state: usize, deterministic: bool) -> OchreResult<usize> {
        self.core.select_action(state, deterministic)
    }

    pub fn decay_epsilon(&mut self) {
        self.core.decay_epsilon();
    }

    /// Performs one Expected SARSA update using `E_{a' ~ pi}[Q(s', a')]` and returns the TD error.
    pub fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f64,
        next_state: usize,
        done: bool,
    ) -> OchreResult<f64> {
        self.core.validate_state(state)?;
        self.core.validate_action(action)?;
        self.core.validate_state(next_state)?;
        if !reward.is_finite() {
            return Err(OchreError::InvalidParameter(
                "ExpectedSARSA reward must be a finite number ( >_< )".to_string(),
            ));
        }
        let target = if done {
            reward
        } else {
            reward + self.core.gamma * self.core.expected_q(next_state)
        };
        Ok(self.core.apply_td_update(state, action, target))
    }

    /// Trains directly on a Rust `GridWorld` for `episodes` episodes and returns per-episode total rewards.
    pub fn train_gridworld(
        &mut self,
        env: &mut GridWorld,
        episodes: usize,
    ) -> OchreResult<Vec<f64>> {
        self.core.validate_gridworld("ExpectedSARSA", env)?;
        let mut episode_rewards = Vec::with_capacity(episodes);
        for _ in 0..episodes {
            let mut state = env.reset(None);
            let mut ep_reward = 0.0;
            loop {
                let action = self.select_action(state, false)?;
                let (next_state, reward, terminated, truncated) = env.step(action)?;
                self.update(state, action, reward, next_state, terminated)?;
                ep_reward += reward;
                state = next_state;
                if terminated || truncated {
                    break;
                }
            }
            self.decay_epsilon();
            episode_rewards.push(ep_reward);
        }
        Ok(episode_rewards)
    }

    /// Serializes the agent to OchreML `.dit` binary format (`TAG_RL_EXPECTED_SARSA = 115`).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.core.to_bytes(TAG_RL_EXPECTED_SARSA)
    }

    /// Deserializes an `ExpectedSARSA` agent from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        Ok(Self {
            core: TabularCore::from_bytes(bytes, TAG_RL_EXPECTED_SARSA, "ExpectedSARSA")?,
        })
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_grid() -> GridWorld {
        // 4x4 grid with wall at (1,1)=5 and (2,1)=9; start=0 (0,0), goal=15 (3,3)
        // Optimal Manhattan shortest path length is 6 steps (reward = 5*(-0.05) + 1.0 = 0.75)
        GridWorld::new(4, 4, 0, 15, vec![5, 9], -0.05, 1.0, 50, 1, 42).unwrap()
    }

    fn eval_greedy_steps<F: Fn(usize) -> OchreResult<usize>>(
        env: &mut GridWorld,
        predict_fn: F,
    ) -> (usize, bool) {
        let mut s = env.reset(None);
        for step in 1..=20 {
            let a = predict_fn(s).unwrap();
            let (ns, _, term, trunc) = env.step(a).unwrap();
            s = ns;
            if term {
                return (step, true);
            }
            if trunc {
                return (step, false);
            }
        }
        (20, false)
    }

    #[test]
    fn test_q_learning_gridworld_convergence_and_dit_roundtrip() {
        let mut env = make_test_grid();
        let mut agent = QLearning::new(16, 4, 0.2, 0.95, 1.0, 0.99, 0.05, 42).unwrap();

        let rewards = agent.train_gridworld(&mut env, 500).unwrap();
        assert_eq!(rewards.len(), 500);
        assert!(agent.total_steps() > 0);

        let (steps, reached) = eval_greedy_steps(&mut env, |s| agent.predict(s));
        assert!(reached, "QLearning should reach goal");
        assert_eq!(steps, 6, "QLearning should learn optimal 6-step path");

        let bytes = agent.to_bytes();
        let restored = QLearning::from_bytes(&bytes).unwrap();
        assert_eq!(restored.q_table(), agent.q_table());
        assert_eq!(restored.total_steps(), agent.total_steps());
        assert!((restored.epsilon() - agent.epsilon()).abs() < 1e-12);
        for s in 0..16 {
            assert_eq!(restored.predict(s).unwrap(), agent.predict(s).unwrap());
        }
        assert!(SARSA::from_bytes(&bytes).is_err());
    }

    #[test]
    fn test_sarsa_gridworld_convergence_and_dit_roundtrip() {
        let mut env = make_test_grid();
        let mut agent = SARSA::new(16, 4, 0.2, 0.95, 1.0, 0.99, 0.05, 123).unwrap();

        let rewards = agent.train_gridworld(&mut env, 600).unwrap();
        assert_eq!(rewards.len(), 600);

        let (steps, reached) = eval_greedy_steps(&mut env, |s| agent.predict(s));
        assert!(reached, "SARSA should reach goal");
        assert_eq!(steps, 6, "SARSA should learn optimal 6-step path");

        let bytes = agent.to_bytes();
        let restored = SARSA::from_bytes(&bytes).unwrap();
        assert_eq!(restored.q_table(), agent.q_table());
        assert_eq!(restored.total_steps(), agent.total_steps());
        assert!(ExpectedSARSA::from_bytes(&bytes).is_err());
    }

    #[test]
    fn test_expected_sarsa_gridworld_convergence_and_dit_roundtrip() {
        let mut env = make_test_grid();
        let mut agent = ExpectedSARSA::new(16, 4, 0.2, 0.95, 1.0, 0.99, 0.05, 777).unwrap();

        let rewards = agent.train_gridworld(&mut env, 500).unwrap();
        assert_eq!(rewards.len(), 500);

        let (steps, reached) = eval_greedy_steps(&mut env, |s| agent.predict(s));
        assert!(reached, "ExpectedSARSA should reach goal");
        assert_eq!(steps, 6, "ExpectedSARSA should learn optimal 6-step path");

        let bytes = agent.to_bytes();
        let restored = ExpectedSARSA::from_bytes(&bytes).unwrap();
        assert_eq!(restored.q_table(), agent.q_table());
        assert_eq!(restored.total_steps(), agent.total_steps());
        assert!(QLearning::from_bytes(&bytes).is_err());
    }

    #[test]
    fn test_expected_sarsa_exact_expectation_math() {
        let mut agent = ExpectedSARSA::new(2, 2, 1.0, 0.5, 0.2, 1.0, 0.2, 1).unwrap();
        // Set state 1 Q-values to [10.0, 2.0] via terminal updates
        agent.update(1, 0, 10.0, 1, true).unwrap();
        agent.update(1, 1, 2.0, 1, true).unwrap();
        // At state 1 with eps=0.2, n_actions=2:
        // prob(a=0) = 0.2/2 + 0.8 = 0.9, prob(a=1) = 0.2/2 = 0.1
        // E[Q(1, .)] = 0.9 * 10.0 + 0.1 * 2.0 = 9.2
        // Target for (s=0, a=0, r=1.0, s'=1, done=false) = 1.0 + 0.5 * 9.2 = 5.6
        let td = agent.update(0, 0, 1.0, 1, false).unwrap();
        assert!((td - 5.6).abs() < 1e-12);
        assert!((agent.q_values(0).unwrap()[0] - 5.6).abs() < 1e-12);
    }
}
