// OchreML PyO3 Bindings for Reinforcement Learning (_ochreml.rl) (*≧ω≦*)
// Exposes pure-Rust environments, bandits, tabular TD agents, buffers, normalizer, and deep RL agents.

use crate::device::parse_device;
use crate::nn::tensor::FastRng;
use crate::rl::bandits::{EpsilonGreedy, ThompsonSampling, UCB1};
use crate::rl::buffers::{PrioritizedReplayBuffer, ReplayBuffer, RolloutBuffer};
use crate::rl::envs::{BanditEnv, CartPole, GridWorld, Pendulum};
use crate::rl::networks::ObsNormalizer;
use crate::rl::offpolicy_ac::{SAC, TD3};
use crate::rl::policy_gradient::{A2C, PPO, REINFORCE};
use crate::rl::spatial_ppo::SpatialPPO;
use crate::rl::tabular::{ExpectedSARSA, QLearning, SARSA};
use crate::rl::value_based::{DQN, DoubleDQN, DuelingDQN};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::f64::consts::SQRT_2;

type ReplayBatchPy = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize);
type PrioritizedBatchPy = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<usize>,
    usize,
);
type RolloutBatchPy = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    usize,
);
type DiscreteBatchStepPy = (Vec<usize>, Vec<f64>, Vec<bool>, Vec<bool>);
type VecEnvBatchStepPy = (Vec<f32>, Vec<f64>, Vec<bool>, Vec<bool>);

// ============================================================================
// Pure-Rust RL Environments (＾▽＾)
// ============================================================================

/// PyO3 wrapper for `BanditEnv` (Bernoulli / Gaussian multi-armed bandit).
#[pyclass(name = "BanditEnv")]
pub struct PyBanditEnv {
    pub(crate) inner: BanditEnv,
}

#[pymethods]
impl PyBanditEnv {
    #[new]
    #[pyo3(signature = (n_arms=4, reward_type="bernoulli", means=None, stds=None, num_envs=1, seed=42))]
    fn new(
        n_arms: usize,
        reward_type: &str,
        means: Option<Vec<f64>>,
        stds: Option<Vec<f64>>,
        num_envs: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let resolved_means = match means {
            Some(m) => m,
            None => {
                if n_arms == 0 {
                    Vec::new()
                } else {
                    (0..n_arms)
                        .map(|i| (i as f64 + 1.0) / (n_arms as f64 + 1.0))
                        .collect()
                }
            }
        };
        let inner = BanditEnv::new(n_arms, reward_type, resolved_means, stds, num_envs, seed)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_arms(&self) -> usize {
        self.inner.n_arms()
    }

    #[getter]
    fn reward_type(&self) -> &str {
        self.inner.reward_type()
    }

    #[getter]
    fn means(&self) -> Vec<f64> {
        self.inner.means().to_vec()
    }

    #[getter]
    fn stds(&self) -> Vec<f64> {
        self.inner.stds().to_vec()
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn optimal_arm(&self) -> usize {
        self.inner.optimal_arm()
    }

    #[pyo3(signature = (seed=None))]
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        self.inner.reset(seed)
    }

    #[pyo3(signature = (seed=None))]
    fn reset_batch(&mut self, seed: Option<u64>) -> Vec<f32> {
        self.inner.reset_batch(seed)
    }

    fn step(&mut self, arm: usize) -> PyResult<f64> {
        Ok(self.inner.step(arm)?)
    }

    fn step_batch(&mut self, arms: Vec<usize>) -> PyResult<Vec<f64>> {
        Ok(self.inner.step_batch(&arms)?)
    }
}

/// PyO3 wrapper for `GridWorld` (discrete 2D grid navigation environment).
#[pyclass(name = "GridWorld")]
pub struct PyGridWorld {
    pub(crate) inner: GridWorld,
}

#[pymethods]
impl PyGridWorld {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rows=5, cols=5, start=0, goal=None, obstacles=None, step_penalty=-0.04, goal_reward=1.0, max_steps=100, num_envs=1, seed=42))]
    fn new(
        rows: usize,
        cols: usize,
        start: usize,
        goal: Option<usize>,
        obstacles: Option<Vec<usize>>,
        step_penalty: f64,
        goal_reward: f64,
        max_steps: usize,
        num_envs: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let resolved_goal = goal.unwrap_or_else(|| rows.saturating_mul(cols).saturating_sub(1));
        let inner = GridWorld::new(
            rows,
            cols,
            start,
            resolved_goal,
            obstacles.unwrap_or_default(),
            step_penalty,
            goal_reward,
            max_steps,
            num_envs,
            seed,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols()
    }

    #[getter]
    fn n_states(&self) -> usize {
        self.inner.n_states()
    }

    #[getter]
    fn n_actions(&self) -> usize {
        self.inner.n_actions()
    }

    #[getter]
    fn start(&self) -> usize {
        self.inner.start()
    }

    #[getter]
    fn goal(&self) -> usize {
        self.inner.goal()
    }

    #[getter]
    fn obstacles(&self) -> Vec<usize> {
        self.inner.obstacles().to_vec()
    }

    #[getter]
    fn step_penalty(&self) -> f64 {
        self.inner.step_penalty()
    }

    #[getter]
    fn goal_reward(&self) -> f64 {
        self.inner.goal_reward()
    }

    #[getter]
    fn max_steps(&self) -> usize {
        self.inner.max_steps()
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn state(&self) -> usize {
        self.inner.state()
    }

    fn state_to_coords(&self, state: usize) -> (usize, usize) {
        self.inner.state_to_coords(state)
    }

    fn state_to_one_hot(&self, state: usize) -> Vec<f32> {
        self.inner.state_to_one_hot(state)
    }

    #[pyo3(signature = (seed=None))]
    fn reset(&mut self, seed: Option<u64>) -> usize {
        self.inner.reset(seed)
    }

    #[pyo3(signature = (seed=None))]
    fn reset_batch(&mut self, seed: Option<u64>) -> Vec<usize> {
        self.inner.reset_batch(seed)
    }

    fn step(&mut self, action: usize) -> PyResult<(usize, f64, bool, bool)> {
        Ok(self.inner.step(action)?)
    }

    fn step_batch(&mut self, actions: Vec<usize>) -> PyResult<DiscreteBatchStepPy> {
        Ok(self.inner.step_batch(&actions)?)
    }
}

/// PyO3 wrapper for `CartPole` (classic 4D continuous-state, 2-action control environment).
#[pyclass(name = "CartPole")]
pub struct PyCartPole {
    pub(crate) inner: CartPole,
}

#[pymethods]
impl PyCartPole {
    #[new]
    #[pyo3(signature = (max_steps=500, num_envs=1, seed=42))]
    fn new(max_steps: usize, num_envs: usize, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: CartPole::new(max_steps, num_envs, seed)?,
        })
    }

    #[getter]
    fn max_steps(&self) -> usize {
        self.inner.max_steps()
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        4
    }

    #[getter]
    fn act_dim(&self) -> usize {
        2
    }

    #[getter]
    fn state(&self) -> Vec<f64> {
        self.inner.state().to_vec()
    }

    #[pyo3(signature = (seed=None))]
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        self.inner.reset(seed)
    }

    #[pyo3(signature = (seed=None))]
    fn reset_batch(&mut self, seed: Option<u64>) -> Vec<f32> {
        self.inner.reset_batch(seed)
    }

    fn step(&mut self, action: usize) -> PyResult<(Vec<f32>, f64, bool, bool)> {
        Ok(self.inner.step(action)?)
    }

    fn step_batch(&mut self, actions: Vec<usize>) -> PyResult<VecEnvBatchStepPy> {
        Ok(self.inner.step_batch(&actions)?)
    }
}

/// PyO3 wrapper for `Pendulum` (classic 3D continuous-state, 1D torque control environment).
#[pyclass(name = "Pendulum")]
pub struct PyPendulum {
    pub(crate) inner: Pendulum,
}

#[pymethods]
impl PyPendulum {
    #[new]
    #[pyo3(signature = (max_steps=200, num_envs=1, seed=42))]
    fn new(max_steps: usize, num_envs: usize, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: Pendulum::new(max_steps, num_envs, seed)?,
        })
    }

    #[getter]
    fn max_steps(&self) -> usize {
        self.inner.max_steps()
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        3
    }

    #[getter]
    fn act_dim(&self) -> usize {
        1
    }

    #[getter]
    fn state(&self) -> Vec<f64> {
        self.inner.state().to_vec()
    }

    #[pyo3(signature = (seed=None))]
    fn reset(&mut self, seed: Option<u64>) -> Vec<f32> {
        self.inner.reset(seed)
    }

    #[pyo3(signature = (seed=None))]
    fn reset_batch(&mut self, seed: Option<u64>) -> Vec<f32> {
        self.inner.reset_batch(seed)
    }

    fn step(&mut self, action: Vec<f32>) -> PyResult<(Vec<f32>, f64, bool, bool)> {
        Ok(self.inner.step(&action)?)
    }

    fn step_batch(&mut self, actions: Vec<f32>) -> PyResult<VecEnvBatchStepPy> {
        Ok(self.inner.step_batch(&actions)?)
    }
}

// ============================================================================
// Multi-Armed Bandits (TAG 110-112) (o´∀｀o)
// ============================================================================

/// PyO3 wrapper for `EpsilonGreedy` bandit agent (`TAG 110`).
#[pyclass(name = "EpsilonGreedy")]
pub struct PyEpsilonGreedy {
    inner: EpsilonGreedy,
}

#[pymethods]
impl PyEpsilonGreedy {
    #[new]
    #[pyo3(signature = (n_arms, epsilon=0.1, epsilon_decay=1.0, min_epsilon=0.01, seed=42))]
    fn new(
        n_arms: usize,
        epsilon: f64,
        epsilon_decay: f64,
        min_epsilon: f64,
        seed: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: EpsilonGreedy::new(n_arms, epsilon, epsilon_decay, min_epsilon, seed)?,
        })
    }

    #[getter]
    fn n_arms(&self) -> usize {
        self.inner.n_arms()
    }

    #[getter]
    fn epsilon(&self) -> f64 {
        self.inner.epsilon()
    }

    #[getter]
    fn epsilon_decay(&self) -> f64 {
        self.inner.epsilon_decay()
    }

    #[getter]
    fn min_epsilon(&self) -> f64 {
        self.inner.min_epsilon()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    fn q_values(&self) -> Vec<f64> {
        self.inner.q_values().to_vec()
    }

    fn counts(&self) -> Vec<usize> {
        self.inner.counts().to_vec()
    }

    fn select_action(&mut self) -> usize {
        self.inner.select_action()
    }

    fn predict(&self) -> usize {
        self.inner.predict()
    }

    fn update(&mut self, arm: usize, reward: f64) -> PyResult<()> {
        Ok(self.inner.update(arm, reward)?)
    }

    fn fit_env(&mut self, py: Python<'_>, env: &mut PyBanditEnv, steps: usize) -> PyResult<f64> {
        let agent = &mut self.inner;
        let bandit_env = &mut env.inner;
        Ok(py.detach(|| agent.fit_env(bandit_env, steps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: EpsilonGreedy::from_bytes(data)?,
        })
    }
}

/// PyO3 wrapper for `UCB1` bandit agent (`TAG 111`).
#[pyclass(name = "UCB1")]
pub struct PyUCB1 {
    inner: UCB1,
}

#[pymethods]
impl PyUCB1 {
    #[new]
    #[pyo3(signature = (n_arms, c=SQRT_2))]
    fn new(n_arms: usize, c: f64) -> PyResult<Self> {
        Ok(Self {
            inner: UCB1::new(n_arms, c)?,
        })
    }

    #[getter]
    fn n_arms(&self) -> usize {
        self.inner.n_arms()
    }

    #[getter]
    fn c(&self) -> f64 {
        self.inner.c()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    fn q_values(&self) -> Vec<f64> {
        self.inner.q_values().to_vec()
    }

    fn counts(&self) -> Vec<usize> {
        self.inner.counts().to_vec()
    }

    fn select_action(&mut self) -> usize {
        self.inner.select_action()
    }

    fn predict(&self) -> usize {
        self.inner.predict()
    }

    fn update(&mut self, arm: usize, reward: f64) -> PyResult<()> {
        Ok(self.inner.update(arm, reward)?)
    }

    fn fit_env(&mut self, py: Python<'_>, env: &mut PyBanditEnv, steps: usize) -> PyResult<f64> {
        let agent = &mut self.inner;
        let bandit_env = &mut env.inner;
        Ok(py.detach(|| agent.fit_env(bandit_env, steps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: UCB1::from_bytes(data)?,
        })
    }
}

/// PyO3 wrapper for `ThompsonSampling` bandit agent (`TAG 112`).
#[pyclass(name = "ThompsonSampling")]
pub struct PyThompsonSampling {
    inner: ThompsonSampling,
}

#[pymethods]
impl PyThompsonSampling {
    #[new]
    #[pyo3(signature = (n_arms, mode="bernoulli", seed=42))]
    fn new(n_arms: usize, mode: &str, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: ThompsonSampling::new(n_arms, mode, seed)?,
        })
    }

    #[getter]
    fn n_arms(&self) -> usize {
        self.inner.n_arms()
    }

    #[getter]
    fn mode(&self) -> &str {
        self.inner.mode()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    fn q_values(&self) -> Vec<f64> {
        self.inner.q_values().to_vec()
    }

    fn counts(&self) -> Vec<usize> {
        self.inner.counts().to_vec()
    }

    fn alphas(&self) -> Vec<f64> {
        self.inner.alphas().to_vec()
    }

    fn betas(&self) -> Vec<f64> {
        self.inner.betas().to_vec()
    }

    fn select_action(&mut self) -> usize {
        self.inner.select_action()
    }

    fn predict(&self) -> usize {
        self.inner.predict()
    }

    fn update(&mut self, arm: usize, reward: f64) -> PyResult<()> {
        Ok(self.inner.update(arm, reward)?)
    }

    fn fit_env(&mut self, py: Python<'_>, env: &mut PyBanditEnv, steps: usize) -> PyResult<f64> {
        let agent = &mut self.inner;
        let bandit_env = &mut env.inner;
        Ok(py.detach(|| agent.fit_env(bandit_env, steps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: ThompsonSampling::from_bytes(data)?,
        })
    }
}

// ============================================================================
// Tabular TD Agents (TAG 113-115) (＾▽＾)
// ============================================================================

macro_rules! impl_py_tabular_common {
    ($PyName:ident, $Inner:ty, $py_name:literal, { $($extra:tt)* }) => {
        #[pyclass(name = $py_name)]
        pub struct $PyName {
            inner: $Inner,
        }

        #[pymethods]
        impl $PyName {
            #[new]
            #[allow(clippy::too_many_arguments)]
            #[pyo3(signature = (n_states, n_actions, lr=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.05, seed=42))]
            fn new(
                n_states: usize,
                n_actions: usize,
                lr: f64,
                gamma: f64,
                epsilon: f64,
                epsilon_decay: f64,
                min_epsilon: f64,
                seed: u64,
            ) -> PyResult<Self> {
                Ok(Self {
                    inner: <$Inner>::new(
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

            #[getter]
            fn n_states(&self) -> usize {
                self.inner.n_states()
            }

            #[getter]
            fn n_actions(&self) -> usize {
                self.inner.n_actions()
            }

            #[getter]
            fn lr(&self) -> f64 {
                self.inner.lr()
            }

            #[getter]
            fn gamma(&self) -> f64 {
                self.inner.gamma()
            }

            #[getter]
            fn epsilon(&self) -> f64 {
                self.inner.epsilon()
            }

            #[getter]
            fn epsilon_decay(&self) -> f64 {
                self.inner.epsilon_decay()
            }

            #[getter]
            fn min_epsilon(&self) -> f64 {
                self.inner.min_epsilon()
            }

            #[getter]
            fn seed(&self) -> u64 {
                self.inner.seed()
            }

            #[getter]
            fn total_steps(&self) -> usize {
                self.inner.total_steps()
            }

            fn q_table(&self) -> Vec<f64> {
                self.inner.q_table().to_vec()
            }

            fn q_values(&self, state: usize) -> PyResult<Vec<f64>> {
                Ok(self.inner.q_values(state)?)
            }

            fn predict(&self, state: usize) -> PyResult<usize> {
                Ok(self.inner.predict(state)?)
            }

            #[pyo3(signature = (state, deterministic=false))]
            fn select_action(&mut self, state: usize, deterministic: bool) -> PyResult<usize> {
                Ok(self.inner.select_action(state, deterministic)?)
            }

            fn decay_epsilon(&mut self) {
                self.inner.decay_epsilon();
            }

            fn train_gridworld(
                &mut self,
                py: Python<'_>,
                env: &mut PyGridWorld,
                episodes: usize,
            ) -> PyResult<Vec<f64>> {
                let agent = &mut self.inner;
                let gw = &mut env.inner;
                Ok(py.detach(|| agent.train_gridworld(gw, episodes))?)
            }

            fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                PyBytes::new(py, &self.inner.to_bytes())
            }

            #[staticmethod]
            fn from_bytes(data: &[u8]) -> PyResult<Self> {
                Ok(Self {
                    inner: <$Inner>::from_bytes(data)?,
                })
            }

            $($extra)*
        }
    };
}

impl_py_tabular_common!(PyQLearning, QLearning, "QLearning", {
    fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f64,
        next_state: usize,
        done: bool,
    ) -> PyResult<f64> {
        Ok(self.inner.update(state, action, reward, next_state, done)?)
    }

    fn learn_gridworld(
        &mut self,
        py: Python<'_>,
        env: &mut PyGridWorld,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let gw = &mut env.inner;
        Ok(py.detach(|| -> crate::error::OchreResult<Vec<f64>> {
            let mut ep_rewards = Vec::new();
            let mut state = gw.reset(None);
            let mut ep_ret = 0.0;
            for _ in 0..total_timesteps {
                let action = agent.select_action(state, false)?;
                let (next_state, reward, terminated, truncated) = gw.step(action)?;
                agent.update(state, action, reward, next_state, terminated)?;
                ep_ret += reward;
                if terminated || truncated {
                    ep_rewards.push(ep_ret);
                    ep_ret = 0.0;
                    agent.decay_epsilon();
                    state = gw.reset(None);
                } else {
                    state = next_state;
                }
            }
            Ok(ep_rewards)
        })?)
    }
});

impl_py_tabular_common!(PySARSA, SARSA, "SARSA", {
    fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f64,
        next_state: usize,
        next_action: usize,
        done: bool,
    ) -> PyResult<f64> {
        Ok(self
            .inner
            .update(state, action, reward, next_state, next_action, done)?)
    }

    fn learn_gridworld(
        &mut self,
        py: Python<'_>,
        env: &mut PyGridWorld,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let gw = &mut env.inner;
        Ok(py.detach(|| -> crate::error::OchreResult<Vec<f64>> {
            let mut ep_rewards = Vec::new();
            let mut state = gw.reset(None);
            let mut action = agent.select_action(state, false)?;
            let mut ep_ret = 0.0;
            for _ in 0..total_timesteps {
                let (next_state, reward, terminated, truncated) = gw.step(action)?;
                let next_action = agent.select_action(next_state, false)?;
                agent.update(state, action, reward, next_state, next_action, terminated)?;
                ep_ret += reward;
                if terminated || truncated {
                    ep_rewards.push(ep_ret);
                    ep_ret = 0.0;
                    agent.decay_epsilon();
                    state = gw.reset(None);
                    action = agent.select_action(state, false)?;
                } else {
                    state = next_state;
                    action = next_action;
                }
            }
            Ok(ep_rewards)
        })?)
    }
});

impl_py_tabular_common!(PyExpectedSARSA, ExpectedSARSA, "ExpectedSARSA", {
    fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f64,
        next_state: usize,
        done: bool,
    ) -> PyResult<f64> {
        Ok(self.inner.update(state, action, reward, next_state, done)?)
    }

    fn learn_gridworld(
        &mut self,
        py: Python<'_>,
        env: &mut PyGridWorld,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let gw = &mut env.inner;
        Ok(py.detach(|| -> crate::error::OchreResult<Vec<f64>> {
            let mut ep_rewards = Vec::new();
            let mut state = gw.reset(None);
            let mut ep_ret = 0.0;
            for _ in 0..total_timesteps {
                let action = agent.select_action(state, false)?;
                let (next_state, reward, terminated, truncated) = gw.step(action)?;
                agent.update(state, action, reward, next_state, terminated)?;
                ep_ret += reward;
                if terminated || truncated {
                    ep_rewards.push(ep_ret);
                    ep_ret = 0.0;
                    agent.decay_epsilon();
                    state = gw.reset(None);
                } else {
                    state = next_state;
                }
            }
            Ok(ep_rewards)
        })?)
    }
});

// ============================================================================
// Experience Buffers & ObsNormalizer (*≧ω≦*)
// ============================================================================

/// PyO3 wrapper for `ReplayBuffer`.
#[pyclass(name = "ReplayBuffer")]
pub struct PyReplayBuffer {
    inner: ReplayBuffer,
}

#[pymethods]
impl PyReplayBuffer {
    #[new]
    #[pyo3(signature = (capacity, obs_dim, act_dim=1, is_discrete=true, seed=42))]
    fn new(
        capacity: usize,
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        seed: u64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ReplayBuffer::new(capacity, obs_dim, act_dim, is_discrete, seed)?,
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn is_discrete(&self) -> bool {
        self.inner.is_discrete()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn push(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        next_obs: Vec<f32>,
        done: bool,
    ) -> PyResult<()> {
        Ok(self.inner.push(&obs, &action, reward, &next_obs, done)?)
    }

    fn sample(&mut self, batch_size: usize) -> PyResult<ReplayBatchPy> {
        let b = self.inner.sample(batch_size)?;
        Ok((
            b.obs,
            b.actions,
            b.rewards,
            b.next_obs,
            b.dones,
            b.batch_size,
        ))
    }
}

/// PyO3 wrapper for `PrioritizedReplayBuffer` (SumTree + MinTree PER).
#[pyclass(name = "PrioritizedReplayBuffer")]
pub struct PyPrioritizedReplayBuffer {
    inner: PrioritizedReplayBuffer,
}

#[pymethods]
impl PyPrioritizedReplayBuffer {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (capacity, obs_dim, act_dim=1, is_discrete=true, alpha=0.6, beta=0.4, beta_increment=1e-4, eps=1e-6, seed=42))]
    fn new(
        capacity: usize,
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        alpha: f64,
        beta: f64,
        beta_increment: f64,
        eps: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let buf = PrioritizedReplayBuffer::new(
            capacity,
            obs_dim,
            act_dim,
            is_discrete,
            alpha,
            beta,
            beta_increment,
            seed,
        )?
        .with_eps(eps)?;
        Ok(Self { inner: buf })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn is_discrete(&self) -> bool {
        self.inner.is_discrete()
    }

    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta()
    }

    #[getter]
    fn max_priority(&self) -> f64 {
        self.inner.max_priority()
    }

    #[getter]
    fn total_priority(&self) -> f64 {
        self.inner.total_priority()
    }

    #[getter]
    fn min_priority(&self) -> f64 {
        self.inner.min_priority()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn push(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        next_obs: Vec<f32>,
        done: bool,
    ) -> PyResult<()> {
        Ok(self.inner.push(&obs, &action, reward, &next_obs, done)?)
    }

    fn sample(&mut self, batch_size: usize) -> PyResult<PrioritizedBatchPy> {
        let b = self.inner.sample(batch_size)?;
        Ok((
            b.batch.obs,
            b.batch.actions,
            b.batch.rewards,
            b.batch.next_obs,
            b.batch.dones,
            b.weights,
            b.indices,
            b.batch.batch_size,
        ))
    }

    fn update_priorities(&mut self, indices: Vec<usize>, td_errors: Vec<f32>) -> PyResult<()> {
        Ok(self.inner.update_priorities(&indices, &td_errors)?)
    }
}

/// PyO3 wrapper for `RolloutBuffer` (on-policy GAE trajectory buffer).
#[pyclass(name = "RolloutBuffer")]
pub struct PyRolloutBuffer {
    inner: RolloutBuffer,
    rng: FastRng,
}

#[pymethods]
impl PyRolloutBuffer {
    #[new]
    #[pyo3(signature = (capacity, obs_dim, act_dim=1, seed=42))]
    fn new(capacity: usize, obs_dim: usize, act_dim: usize, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: RolloutBuffer::new(capacity, obs_dim, act_dim)?,
            rng: FastRng::new(seed),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn is_full(&self) -> bool {
        self.inner.is_full()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn push(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        done: bool,
        value: f32,
        log_prob: f32,
    ) -> PyResult<()> {
        Ok(self
            .inner
            .push(&obs, &action, reward, done, value, log_prob)?)
    }

    #[pyo3(signature = (last_value, last_done, gamma=0.99, gae_lambda=0.95, normalize_advantages=true))]
    fn compute_returns_and_advantages(
        &mut self,
        last_value: f32,
        last_done: bool,
        gamma: f32,
        gae_lambda: f32,
        normalize_advantages: bool,
    ) -> PyResult<()> {
        Ok(self.inner.compute_returns_and_advantages(
            last_value,
            last_done,
            gamma,
            gae_lambda,
            normalize_advantages,
        )?)
    }

    fn minibatches(&mut self, batch_size: usize) -> PyResult<Vec<RolloutBatchPy>> {
        let batches = self.inner.minibatches(batch_size, &mut self.rng)?;
        Ok(batches
            .into_iter()
            .map(|b| {
                (
                    b.obs,
                    b.actions,
                    b.log_probs,
                    b.values,
                    b.returns,
                    b.advantages,
                    b.batch_size,
                )
            })
            .collect())
    }

    fn returns(&self) -> Vec<f32> {
        self.inner.returns().to_vec()
    }

    fn advantages(&self) -> Vec<f32> {
        self.inner.advantages().to_vec()
    }

    fn obs(&self) -> Vec<f32> {
        self.inner.obs().to_vec()
    }

    fn actions(&self) -> Vec<f32> {
        self.inner.actions().to_vec()
    }

    fn log_probs(&self) -> Vec<f32> {
        self.inner.log_probs().to_vec()
    }

    fn values(&self) -> Vec<f32> {
        self.inner.values().to_vec()
    }
}

/// PyO3 wrapper for `ObsNormalizer` (Welford online observation normalizer).
#[pyclass(name = "ObsNormalizer")]
pub struct PyObsNormalizer {
    inner: ObsNormalizer,
}

#[pymethods]
impl PyObsNormalizer {
    #[new]
    #[pyo3(signature = (obs_dim, clip_obs=10.0, eps=1e-8))]
    fn new(obs_dim: usize, clip_obs: f32, eps: f32) -> PyResult<Self> {
        Ok(Self {
            inner: ObsNormalizer::new(obs_dim, clip_obs, eps)?,
        })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn clip_obs(&self) -> f32 {
        self.inner.clip_obs()
    }

    #[getter]
    fn eps(&self) -> f32 {
        self.inner.eps()
    }

    #[getter]
    fn count(&self) -> u64 {
        self.inner.count()
    }

    #[getter]
    fn is_enabled(&self) -> bool {
        self.inner.is_enabled()
    }

    #[getter]
    fn mean(&self) -> Vec<f64> {
        self.inner.mean().to_vec()
    }

    #[getter]
    fn var(&self) -> Vec<f64> {
        self.inner.var().to_vec()
    }

    fn update(&mut self, obs: Vec<f32>) -> PyResult<()> {
        Ok(self.inner.update(&obs)?)
    }

    fn update_batch(&mut self, obs: Vec<f32>, batch: usize) -> PyResult<()> {
        Ok(self.inner.update_batch(&obs, batch)?)
    }

    fn normalize(&self, obs: Vec<f32>) -> Vec<f32> {
        self.inner.normalize(&obs)
    }

    fn normalize_batch(&self, obs: Vec<f32>, batch: usize) -> Vec<f32> {
        self.inner.normalize_batch(&obs, batch)
    }
}

// ============================================================================
// Value-Based Deep RL: DQN, DoubleDQN, DuelingDQN (TAG 116-118) (*≧ω≦*)
// ============================================================================

macro_rules! impl_py_dqn {
    ($PyName:ident, $Inner:ty, $py_name:literal) => {
        #[pyclass(name = $py_name)]
        pub struct $PyName {
            inner: $Inner,
        }

        #[pymethods]
        impl $PyName {
            #[new]
            #[allow(clippy::too_many_arguments)]
            #[pyo3(signature = (obs_dim, n_actions, hidden_sizes=None, lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, buffer_size=20000, batch_size=64, learning_starts=100, target_update_freq=200, tau=1.0, use_huber=true, prioritized=false, per_alpha=0.6, per_beta=0.4, max_grad_norm=Some(10.0), normalize_obs=false, seed=42, device="auto"))]
            fn new(
                obs_dim: usize,
                n_actions: usize,
                hidden_sizes: Option<Vec<usize>>,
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
                device: &str,
            ) -> PyResult<Self> {
                let dev = parse_device(Some(device))?;
                let hs = hidden_sizes.unwrap_or_else(|| vec![64, 64]);
                let inner = <$Inner>::new(
                    obs_dim,
                    n_actions,
                    hs,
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
                    dev,
                )?;
                Ok(Self { inner })
            }

            #[getter]
            fn obs_dim(&self) -> usize {
                self.inner.obs_dim()
            }

            #[getter]
            fn n_actions(&self) -> usize {
                self.inner.n_actions()
            }

            #[getter]
            fn epsilon(&self) -> f32 {
                self.inner.epsilon()
            }

            #[getter]
            fn total_steps(&self) -> usize {
                self.inner.total_steps()
            }

            #[getter]
            fn normalize_obs(&self) -> bool {
                self.inner.normalize_obs()
            }

            #[getter]
            fn device(&self) -> String {
                self.inner.device().to_string()
            }

            #[pyo3(signature = (obs, deterministic=false))]
            fn select_action(&mut self, obs: Vec<f32>, deterministic: bool) -> PyResult<usize> {
                Ok(self.inner.select_action(&obs, deterministic)?)
            }

            fn predict_batch(&self, obs: Vec<f32>, batch: usize) -> PyResult<Vec<usize>> {
                Ok(self.inner.predict_batch(&obs, batch)?)
            }

            fn q_values(&self, obs: Vec<f32>) -> PyResult<Vec<f32>> {
                Ok(self.inner.q_values(&obs)?)
            }

            fn store_transition(
                &mut self,
                obs: Vec<f32>,
                action: usize,
                reward: f32,
                next_obs: Vec<f32>,
                done: bool,
            ) -> PyResult<()> {
                Ok(self
                    .inner
                    .store_transition(&obs, action, reward, &next_obs, done)?)
            }

            fn train_step(&mut self) -> PyResult<Option<f32>> {
                Ok(self.inner.train_step()?)
            }

            fn learn_cartpole(
                &mut self,
                py: Python<'_>,
                env: &mut PyCartPole,
                total_timesteps: usize,
            ) -> PyResult<Vec<f64>> {
                let agent = &mut self.inner;
                let cp = &mut env.inner;
                Ok(py.detach(|| agent.learn_rust_env(cp, total_timesteps))?)
            }

            fn learn_gridworld(
                &mut self,
                py: Python<'_>,
                env: &mut PyGridWorld,
                total_timesteps: usize,
            ) -> PyResult<Vec<f64>> {
                let agent = &mut self.inner;
                let gw = &mut env.inner;
                Ok(py.detach(|| agent.learn_rust_env(gw, total_timesteps))?)
            }

            fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                PyBytes::new(py, &self.inner.to_bytes())
            }

            #[staticmethod]
            #[pyo3(signature = (data, device="auto"))]
            fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
                let dev = parse_device(Some(device))?;
                Ok(Self {
                    inner: <$Inner>::from_bytes(data, dev)?,
                })
            }
        }
    };
}

impl_py_dqn!(PyDQN, DQN, "DQN");
impl_py_dqn!(PyDoubleDQN, DoubleDQN, "DoubleDQN");
impl_py_dqn!(PyDuelingDQN, DuelingDQN, "DuelingDQN");

// ============================================================================
// Policy Gradient & On-Policy Actor-Critic (TAG 119-121) (＾▽＾)
// ============================================================================

/// PyO3 wrapper for `REINFORCE` (`TAG 119`).
#[pyclass(name = "REINFORCE")]
pub struct PyREINFORCE {
    inner: REINFORCE,
}

#[pymethods]
impl PyREINFORCE {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        obs_dim,
        act_dim,
        is_discrete=true,
        hidden_sizes=None,
        lr=1e-3,
        gamma=0.99,
        ent_coef=0.01,
        use_baseline=true,
        max_grad_norm=Some(0.5),
        normalize_obs=false,
        action_low=None,
        action_high=None,
        seed=42,
        device="auto",
    ))]
    fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Option<Vec<usize>>,
        lr: f32,
        gamma: f32,
        ent_coef: f32,
        use_baseline: bool,
        max_grad_norm: Option<f32>,
        normalize_obs: bool,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        seed: u64,
        device: &str,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        let hs = hidden_sizes.unwrap_or_else(|| vec![64, 64]);
        let inner = REINFORCE::new(
            obs_dim,
            act_dim,
            is_discrete,
            hs,
            lr,
            gamma,
            ent_coef,
            use_baseline,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            seed,
            dev,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn is_discrete(&self) -> bool {
        self.inner.is_discrete()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    #[getter]
    fn normalize_obs(&self) -> bool {
        self.inner.normalize_obs()
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }

    #[pyo3(signature = (obs, deterministic=false))]
    fn select_action(&mut self, obs: Vec<f32>, deterministic: bool) -> PyResult<(Vec<f32>, f32)> {
        Ok(self.inner.select_action(&obs, deterministic)?)
    }

    fn predict_batch(&self, obs: Vec<f32>, batch: usize) -> PyResult<Vec<f32>> {
        Ok(self.inner.predict_batch(&obs, batch)?)
    }

    fn store_step(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        done: bool,
        log_prob: f32,
    ) -> PyResult<()> {
        Ok(self
            .inner
            .store_step(&obs, &action, reward, done, log_prob)?)
    }

    fn update_episode(&mut self) -> PyResult<f32> {
        Ok(self.inner.update_episode()?)
    }

    fn learn_cartpole(
        &mut self,
        py: Python<'_>,
        env: &mut PyCartPole,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let cp = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(cp, total_timesteps))?)
    }

    fn learn_pendulum(
        &mut self,
        py: Python<'_>,
        env: &mut PyPendulum,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let pd = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(pd, total_timesteps))?)
    }

    fn learn_gridworld(
        &mut self,
        py: Python<'_>,
        env: &mut PyGridWorld,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let gw = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(gw, total_timesteps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device="auto"))]
    fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        Ok(Self {
            inner: REINFORCE::from_bytes(data, dev)?,
        })
    }
}

/// PyO3 wrapper for `A2C` (`TAG 120`).
#[pyclass(name = "A2C")]
pub struct PyA2C {
    inner: A2C,
}

#[pymethods]
impl PyA2C {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        obs_dim,
        act_dim,
        is_discrete=true,
        hidden_sizes=None,
        lr=7e-4,
        gamma=0.99,
        gae_lambda=0.95,
        n_steps=32,
        vf_coef=0.5,
        ent_coef=0.01,
        max_grad_norm=Some(0.5),
        normalize_obs=false,
        action_low=None,
        action_high=None,
        seed=42,
        device="auto",
    ))]
    fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Option<Vec<usize>>,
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
        device: &str,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        let hs = hidden_sizes.unwrap_or_else(|| vec![64, 64]);
        let inner = A2C::new(
            obs_dim,
            act_dim,
            is_discrete,
            hs,
            lr,
            gamma,
            gae_lambda,
            n_steps,
            vf_coef,
            ent_coef,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            seed,
            dev,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn is_discrete(&self) -> bool {
        self.inner.is_discrete()
    }

    #[getter]
    fn n_steps(&self) -> usize {
        self.inner.n_steps()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    #[getter]
    fn normalize_obs(&self) -> bool {
        self.inner.normalize_obs()
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }

    #[pyo3(signature = (obs, deterministic=false))]
    fn select_action_and_value(
        &mut self,
        obs: Vec<f32>,
        deterministic: bool,
    ) -> PyResult<(Vec<f32>, f32, f32)> {
        Ok(self.inner.select_action_and_value(&obs, deterministic)?)
    }

    fn predict_batch(&self, obs: Vec<f32>, batch: usize) -> PyResult<Vec<f32>> {
        Ok(self.inner.predict_batch(&obs, batch)?)
    }

    fn store_rollout_step(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        done: bool,
        value: f32,
        log_prob: f32,
    ) -> PyResult<()> {
        Ok(self
            .inner
            .store_rollout_step(&obs, &action, reward, done, value, log_prob)?)
    }

    fn update_rollout(&mut self, last_obs: Vec<f32>, last_done: bool) -> PyResult<(f32, f32, f32)> {
        Ok(self.inner.update_rollout(&last_obs, last_done)?)
    }

    fn learn_cartpole(
        &mut self,
        py: Python<'_>,
        env: &mut PyCartPole,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let cp = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(cp, total_timesteps))?)
    }

    fn learn_pendulum(
        &mut self,
        py: Python<'_>,
        env: &mut PyPendulum,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let pd = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(pd, total_timesteps))?)
    }

    fn learn_gridworld(
        &mut self,
        py: Python<'_>,
        env: &mut PyGridWorld,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let gw = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(gw, total_timesteps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device="auto"))]
    fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        Ok(Self {
            inner: A2C::from_bytes(data, dev)?,
        })
    }
}

/// PyO3 wrapper for `PPO` (`TAG 121`).
#[pyclass(name = "PPO")]
pub struct PyPPO {
    inner: PPO,
}

#[pymethods]
impl PyPPO {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        obs_dim,
        act_dim,
        is_discrete=true,
        hidden_sizes=None,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        n_steps=256,
        batch_size=64,
        n_epochs=4,
        clip_range=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        target_kl=None,
        max_grad_norm=Some(0.5),
        normalize_obs=false,
        action_low=None,
        action_high=None,
        seed=42,
        device="auto",
    ))]
    fn new(
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
        hidden_sizes: Option<Vec<usize>>,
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
        device: &str,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        let hs = hidden_sizes.unwrap_or_else(|| vec![64, 64]);
        let inner = PPO::new(
            obs_dim,
            act_dim,
            is_discrete,
            hs,
            lr,
            gamma,
            gae_lambda,
            n_steps,
            batch_size,
            n_epochs,
            clip_range,
            vf_coef,
            ent_coef,
            target_kl,
            max_grad_norm,
            normalize_obs,
            action_low,
            action_high,
            seed,
            dev,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn is_discrete(&self) -> bool {
        self.inner.is_discrete()
    }

    #[getter]
    fn n_steps(&self) -> usize {
        self.inner.n_steps()
    }

    #[getter]
    fn batch_size(&self) -> usize {
        self.inner.batch_size()
    }

    #[getter]
    fn n_epochs(&self) -> usize {
        self.inner.n_epochs()
    }

    #[getter]
    fn clip_range(&self) -> f32 {
        self.inner.clip_range()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    #[getter]
    fn normalize_obs(&self) -> bool {
        self.inner.normalize_obs()
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }

    #[pyo3(signature = (obs, deterministic=false))]
    fn select_action_and_value(
        &mut self,
        obs: Vec<f32>,
        deterministic: bool,
    ) -> PyResult<(Vec<f32>, f32, f32)> {
        Ok(self.inner.select_action_and_value(&obs, deterministic)?)
    }

    fn predict_batch(&self, obs: Vec<f32>, batch: usize) -> PyResult<Vec<f32>> {
        Ok(self.inner.predict_batch(&obs, batch)?)
    }

    fn store_rollout_step(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        done: bool,
        value: f32,
        log_prob: f32,
    ) -> PyResult<()> {
        Ok(self
            .inner
            .store_rollout_step(&obs, &action, reward, done, value, log_prob)?)
    }

    fn update_rollout(&mut self, last_obs: Vec<f32>, last_done: bool) -> PyResult<(f32, f32, f32)> {
        Ok(self.inner.update_rollout(&last_obs, last_done)?)
    }

    fn learn_cartpole(
        &mut self,
        py: Python<'_>,
        env: &mut PyCartPole,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let cp = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(cp, total_timesteps))?)
    }

    fn learn_pendulum(
        &mut self,
        py: Python<'_>,
        env: &mut PyPendulum,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let pd = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(pd, total_timesteps))?)
    }

    fn learn_gridworld(
        &mut self,
        py: Python<'_>,
        env: &mut PyGridWorld,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let gw = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(gw, total_timesteps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device="auto"))]
    fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        Ok(Self {
            inner: PPO::from_bytes(data, dev)?,
        })
    }
}

// ============================================================================
// Off-Policy Continuous Actor-Critic: SAC & TD3 (TAG 122-123) (*≧ω≦*)
// ============================================================================

/// PyO3 wrapper for `SAC` (`TAG 122`).
#[pyclass(name = "SAC")]
pub struct PySAC {
    inner: SAC,
}

#[pymethods]
impl PySAC {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        obs_dim,
        act_dim,
        action_low=None,
        action_high=None,
        hidden_sizes=None,
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        auto_alpha=true,
        buffer_size=50000,
        batch_size=64,
        learning_starts=256,
        max_grad_norm=Some(1.0),
        normalize_obs=false,
        seed=42,
        device="auto",
    ))]
    fn new(
        obs_dim: usize,
        act_dim: usize,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        hidden_sizes: Option<Vec<usize>>,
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
        device: &str,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        let low = action_low.unwrap_or_else(|| vec![-1.0; act_dim]);
        let high = action_high.unwrap_or_else(|| vec![1.0; act_dim]);
        let hs = hidden_sizes.unwrap_or_else(|| vec![64, 64]);
        let inner = SAC::new(
            obs_dim,
            act_dim,
            low,
            high,
            hs,
            actor_lr,
            critic_lr,
            alpha_lr,
            gamma,
            tau,
            alpha,
            auto_alpha,
            buffer_size,
            batch_size,
            learning_starts,
            max_grad_norm,
            normalize_obs,
            seed,
            dev,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn alpha(&self) -> f32 {
        self.inner.alpha()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    #[getter]
    fn normalize_obs(&self) -> bool {
        self.inner.normalize_obs()
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }

    #[getter]
    fn action_low(&self) -> Vec<f32> {
        self.inner.action_low().to_vec()
    }

    #[getter]
    fn action_high(&self) -> Vec<f32> {
        self.inner.action_high().to_vec()
    }

    #[pyo3(signature = (obs, deterministic=false))]
    fn select_action(&mut self, obs: Vec<f32>, deterministic: bool) -> PyResult<Vec<f32>> {
        Ok(self.inner.select_action(&obs, deterministic)?)
    }

    fn predict_batch(&self, obs: Vec<f32>, batch: usize) -> PyResult<Vec<f32>> {
        Ok(self.inner.predict_batch(&obs, batch)?)
    }

    fn store_transition(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        next_obs: Vec<f32>,
        done: bool,
    ) -> PyResult<()> {
        Ok(self
            .inner
            .store_transition(&obs, &action, reward, &next_obs, done)?)
    }

    fn train_step(&mut self) -> PyResult<Option<(f32, f32, f32)>> {
        Ok(self.inner.train_step()?)
    }

    fn learn_pendulum(
        &mut self,
        py: Python<'_>,
        env: &mut PyPendulum,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let pd = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(pd, total_timesteps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device="auto"))]
    fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        Ok(Self {
            inner: SAC::from_bytes(data, dev)?,
        })
    }
}

/// PyO3 wrapper for `TD3` (`TAG 123`).
#[pyclass(name = "TD3")]
pub struct PyTD3 {
    inner: TD3,
}

#[pymethods]
impl PyTD3 {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        obs_dim,
        act_dim,
        action_low=None,
        action_high=None,
        hidden_sizes=None,
        actor_lr=3e-4,
        critic_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        exploration_noise=0.1,
        policy_delay=2,
        buffer_size=50000,
        batch_size=64,
        learning_starts=256,
        max_grad_norm=Some(1.0),
        normalize_obs=false,
        seed=42,
        device="auto",
    ))]
    fn new(
        obs_dim: usize,
        act_dim: usize,
        action_low: Option<Vec<f32>>,
        action_high: Option<Vec<f32>>,
        hidden_sizes: Option<Vec<usize>>,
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
        device: &str,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        let low = action_low.unwrap_or_else(|| vec![-1.0; act_dim]);
        let high = action_high.unwrap_or_else(|| vec![1.0; act_dim]);
        let hs = hidden_sizes.unwrap_or_else(|| vec![64, 64]);
        let inner = TD3::new(
            obs_dim,
            act_dim,
            low,
            high,
            hs,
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
            dev,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim()
    }

    #[getter]
    fn act_dim(&self) -> usize {
        self.inner.act_dim()
    }

    #[getter]
    fn total_steps(&self) -> usize {
        self.inner.total_steps()
    }

    #[getter]
    fn normalize_obs(&self) -> bool {
        self.inner.normalize_obs()
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.device().to_string()
    }

    #[getter]
    fn action_low(&self) -> Vec<f32> {
        self.inner.action_low().to_vec()
    }

    #[getter]
    fn action_high(&self) -> Vec<f32> {
        self.inner.action_high().to_vec()
    }

    #[pyo3(signature = (obs, deterministic=false))]
    fn select_action(&mut self, obs: Vec<f32>, deterministic: bool) -> PyResult<Vec<f32>> {
        Ok(self.inner.select_action(&obs, deterministic)?)
    }

    fn predict_batch(&self, obs: Vec<f32>, batch: usize) -> PyResult<Vec<f32>> {
        Ok(self.inner.predict_batch(&obs, batch)?)
    }

    fn store_transition(
        &mut self,
        obs: Vec<f32>,
        action: Vec<f32>,
        reward: f32,
        next_obs: Vec<f32>,
        done: bool,
    ) -> PyResult<()> {
        Ok(self
            .inner
            .store_transition(&obs, &action, reward, &next_obs, done)?)
    }

    fn train_step(&mut self) -> PyResult<Option<(f32, Option<f32>)>> {
        Ok(self.inner.train_step()?)
    }

    fn learn_pendulum(
        &mut self,
        py: Python<'_>,
        env: &mut PyPendulum,
        total_timesteps: usize,
    ) -> PyResult<Vec<f64>> {
        let agent = &mut self.inner;
        let pd = &mut env.inner;
        Ok(py.detach(|| agent.learn_rust_env(pd, total_timesteps))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device="auto"))]
    fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        Ok(Self {
            inner: TD3::from_bytes(data, dev)?,
        })
    }
}

type SpatialActBatchPy = (Vec<usize>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>);
type SpatialMetricsPy = (f32, f32, f32, f32, f32);

/// PyO3 wrapper for `SpatialPPO` (3-scale ResNet-UNet with Factored Masked Spatial Policy, TAG 124).
#[pyclass(name = "SpatialPPO")]
pub struct PySpatialPPO {
    inner: SpatialPPO,
}

#[pymethods]
impl PySpatialPPO {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        in_channels,
        grid_size,
        scalar_dim,
        num_actions,
        num_spatial_slots,
        base_channels=48,
        lr=3e-4,
        weight_decay=1e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        vf_coef=0.5,
        ent_type_coef=0.02,
        ent_xy_coef=0.0025,
        max_grad_norm=0.5,
        n_epochs=4,
        batch_size=128,
        seed=42,
        device="auto"
    ))]
    fn new(
        in_channels: usize,
        grid_size: usize,
        scalar_dim: usize,
        num_actions: usize,
        num_spatial_slots: usize,
        base_channels: usize,
        lr: f32,
        weight_decay: f32,
        gamma: f32,
        gae_lambda: f32,
        clip_range: f32,
        vf_coef: f32,
        ent_type_coef: f32,
        ent_xy_coef: f32,
        max_grad_norm: f32,
        n_epochs: usize,
        batch_size: usize,
        seed: u64,
        device: &str,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        let inner = SpatialPPO::new(
            in_channels,
            grid_size,
            scalar_dim,
            num_actions,
            num_spatial_slots,
            base_channels,
            lr,
            weight_decay,
            gamma,
            gae_lambda,
            clip_range,
            vf_coef,
            ent_type_coef,
            ent_xy_coef,
            max_grad_norm,
            n_epochs,
            batch_size,
            seed,
            dev,
        )?;
        Ok(Self { inner })
    }

    #[getter]
    fn in_channels(&self) -> usize {
        self.inner.net.in_channels
    }

    #[getter]
    fn grid_size(&self) -> usize {
        self.inner.net.grid_size
    }

    #[getter]
    fn scalar_dim(&self) -> usize {
        self.inner.net.scalar_dim
    }

    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.net.num_actions
    }

    #[getter]
    fn num_spatial_slots(&self) -> usize {
        self.inner.net.num_spatial_slots
    }

    #[getter]
    fn base_channels(&self) -> usize {
        self.inner.net.base_ch
    }

    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[getter]
    fn total_updates(&self) -> usize {
        self.inner.total_updates
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.net.device.to_string()
    }

    fn param_count(&self) -> usize {
        self.inner.net.param_count()
    }

    fn set_lr(&mut self, lr: f32) -> PyResult<()> {
        Ok(self.inner.set_lr(lr)?)
    }

    fn set_entropy_coefs(&mut self, ent_type_coef: f32, ent_xy_coef: f32) -> PyResult<()> {
        Ok(self.inner.set_entropy_coefs(ent_type_coef, ent_xy_coef)?)
    }

    fn predict_values(
        &self,
        py: Python<'_>,
        grids_u8: &[u8],
        scalars: Vec<f32>,
        batch: usize,
    ) -> PyResult<Vec<f32>> {
        let agent = &self.inner;
        let grids_owned = grids_u8.to_vec();
        Ok(py.detach(|| agent.predict_values(&grids_owned, &scalars, batch))?)
    }

    #[pyo3(signature = (grids_u8, scalars, type_masks_u8, spatial_masks_u8, batch, deterministic=false))]
    fn act_batch(
        &mut self,
        py: Python<'_>,
        grids_u8: &[u8],
        scalars: Vec<f32>,
        type_masks_u8: &[u8],
        spatial_masks_u8: &[u8],
        batch: usize,
        deterministic: bool,
    ) -> PyResult<SpatialActBatchPy> {
        let grids_owned = grids_u8.to_vec();
        let t_masks: Vec<bool> = type_masks_u8.iter().map(|&v| v != 0).collect();
        let s_masks: Vec<bool> = spatial_masks_u8.iter().map(|&v| v != 0).collect();
        let agent = &mut self.inner;
        let out = py.detach(|| {
            agent.act_batch(
                &grids_owned,
                &scalars,
                &t_masks,
                &s_masks,
                batch,
                deterministic,
            )
        })?;
        Ok((
            out.act_types,
            out.xy_flats,
            out.log_probs,
            out.values,
            out.heatmaps,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn update_rollout(
        &mut self,
        py: Python<'_>,
        grids_u8: &[u8],
        scalars: Vec<f32>,
        type_masks_u8: &[u8],
        spatial_masks_u8: &[u8],
        act_types: Vec<usize>,
        xy_flats: Vec<usize>,
        old_log_probs: Vec<f32>,
        rewards: Vec<f32>,
        dones: Vec<f32>,
        values: Vec<f32>,
        last_values: Vec<f32>,
        n_steps: usize,
        n_envs: usize,
    ) -> PyResult<SpatialMetricsPy> {
        let grids_owned = grids_u8.to_vec();
        let t_masks: Vec<bool> = type_masks_u8.iter().map(|&v| v != 0).collect();
        let s_masks: Vec<bool> = spatial_masks_u8.iter().map(|&v| v != 0).collect();
        let agent = &mut self.inner;
        let m = py.detach(|| {
            agent.update_rollout(
                &grids_owned,
                &scalars,
                &t_masks,
                &s_masks,
                &act_types,
                &xy_flats,
                &old_log_probs,
                &rewards,
                &dones,
                &values,
                &last_values,
                n_steps,
                n_envs,
            )
        })?;
        Ok((m.pi_loss, m.vf_loss, m.ent_type, m.ent_xy, m.approx_kl))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (grids_u8, scalars, type_masks_u8, spatial_masks_u8, target_act_types, target_xy_flats, target_values=None, n_epochs=4, spatial_loss_weight=1.0, value_loss_weight=0.5))]
    fn bc_update(
        &mut self,
        py: Python<'_>,
        grids_u8: &[u8],
        scalars: Vec<f32>,
        type_masks_u8: &[u8],
        spatial_masks_u8: &[u8],
        target_act_types: Vec<usize>,
        target_xy_flats: Vec<usize>,
        target_values: Option<Vec<f32>>,
        n_epochs: usize,
        spatial_loss_weight: f32,
        value_loss_weight: f32,
    ) -> PyResult<(f32, f32, f32, f32, f32)> {
        let grids_owned = grids_u8.to_vec();
        let t_masks: Vec<bool> = type_masks_u8.iter().map(|&v| v != 0).collect();
        let s_masks: Vec<bool> = spatial_masks_u8.iter().map(|&v| v != 0).collect();
        let agent = &mut self.inner;
        let m = py.detach(|| {
            agent.bc_update(
                &grids_owned,
                &scalars,
                &t_masks,
                &s_masks,
                &target_act_types,
                &target_xy_flats,
                target_values.as_deref(),
                n_epochs,
                spatial_loss_weight,
                value_loss_weight,
            )
        })?;
        Ok((m.type_loss, m.xy_loss, m.vf_loss, m.type_acc, m.xy_acc))
    }

    fn named_params(&self) -> Vec<(String, Vec<f32>)> {
        self.inner
            .net
            .named_params()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_vec()))
            .collect()
    }

    fn load_named_params(&mut self, items: Vec<(String, Vec<f32>)>) -> PyResult<usize> {
        Ok(self.inner.net.load_named_params(&items)?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device="auto"))]
    fn from_bytes(data: &[u8], device: &str) -> PyResult<Self> {
        let dev = parse_device(Some(device))?;
        Ok(Self {
            inner: SpatialPPO::from_bytes(data, dev)?,
        })
    }
}

// ============================================================================
// Submodule Registration (＾▽＾)
// ============================================================================

/// Registers all OchreML Reinforcement Learning classes on `_ochreml.rl`.
pub fn register_rl_submodule(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Environments
    m.add_class::<PyBanditEnv>()?;
    m.add_class::<PyGridWorld>()?;
    m.add_class::<PyCartPole>()?;
    m.add_class::<PyPendulum>()?;
    // Bandits (TAG 110-112)
    m.add_class::<PyEpsilonGreedy>()?;
    m.add_class::<PyUCB1>()?;
    m.add_class::<PyThompsonSampling>()?;
    // Tabular RL (TAG 113-115)
    m.add_class::<PyQLearning>()?;
    m.add_class::<PySARSA>()?;
    m.add_class::<PyExpectedSARSA>()?;
    // Buffers & ObsNormalizer
    m.add_class::<PyReplayBuffer>()?;
    m.add_class::<PyPrioritizedReplayBuffer>()?;
    m.add_class::<PyRolloutBuffer>()?;
    m.add_class::<PyObsNormalizer>()?;
    // Value-Based Deep RL (TAG 116-118)
    m.add_class::<PyDQN>()?;
    m.add_class::<PyDoubleDQN>()?;
    m.add_class::<PyDuelingDQN>()?;
    // Policy Gradient & On-Policy Actor-Critic (TAG 119-121, 124)
    m.add_class::<PyREINFORCE>()?;
    m.add_class::<PyA2C>()?;
    m.add_class::<PyPPO>()?;
    m.add_class::<PySpatialPPO>()?;
    // Off-Policy Continuous Actor-Critic (TAG 122-123)
    m.add_class::<PySAC>()?;
    m.add_class::<PyTD3>()?;
    Ok(())
}
