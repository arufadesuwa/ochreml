"""
OchreML Deep Reinforcement Learning Agents (TAG 116-123) (*≧ω≦*)
DQN, DoubleDQN, DuelingDQN, REINFORCE, A2C, PPO, SAC, and TD3 with zero-GIL Rust fast-paths,
Gymnasium/Gym duck-typing, bundled ObsNormalizer, and .dit binary persistence.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import ochreml
from .. import _ochreml
from .envs import (
    CartPole,
    GridWorld,
    Pendulum,
    _as_f32_array,
    env_reset,
    env_step,
    save_dit_bytes,
    to_batch_obs,
    to_float_list,
)

_rl_ext = _ochreml.rl


def _resolve_device(device: Optional[str]) -> str:
    return ochreml.get_default_device() if device is None else str(device)


def _obs_for_env(env: Any, raw_obs: Any) -> List[float]:
    """Convert raw environment obs into a flat float32-compatible list (handling GridWorld int states)."""
    if isinstance(env, GridWorld) and isinstance(raw_obs, int):
        return to_float_list(env.state_to_one_hot(raw_obs))
    return to_float_list(raw_obs)


# ============================================================================
# Value-Based Deep RL: DQN, DoubleDQN, DuelingDQN (TAG 116-118)
# ============================================================================


class _BaseDQN:
    """Shared Python wrapper for DQN, DoubleDQN, and DuelingDQN (＾▽＾)."""

    _rust_cls: Any
    _inner: Any

    def __init__(
        self,
        obs_dim: int,
        act_dim: Optional[int] = None,
        *,
        n_actions: Optional[int] = None,
        hidden_sizes: Sequence[int] = (64, 64),
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: Optional[float] = None,
        epsilon_start: Optional[float] = None,
        epsilon_min: Optional[float] = None,
        epsilon_end: Optional[float] = None,
        epsilon_decay: float = 0.995,
        buffer_size: int = 20_000,
        batch_size: int = 64,
        learning_starts: int = 100,
        target_update_freq: int = 200,
        tau: float = 1.0,
        use_huber: bool = True,
        prioritized: bool = False,
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        max_grad_norm: Optional[float] = 10.0,
        normalize_obs: bool = False,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        resolved_actions = act_dim if act_dim is not None else n_actions
        if resolved_actions is None:
            raise ValueError(
                f"{type(self).__name__} requires `act_dim` (or `n_actions`) ( >_< )"
            )
        eps_init = 1.0 if (epsilon is None and epsilon_start is None) else float(
            epsilon if epsilon is not None else epsilon_start
        )
        eps_floor = 0.05 if (epsilon_min is None and epsilon_end is None) else float(
            epsilon_min if epsilon_min is not None else epsilon_end
        )
        self._inner = self._rust_cls(
            obs_dim=int(obs_dim),
            n_actions=int(resolved_actions),
            hidden_sizes=[int(h) for h in hidden_sizes],
            lr=float(lr),
            gamma=float(gamma),
            epsilon=eps_init,
            epsilon_min=eps_floor,
            epsilon_decay=float(epsilon_decay),
            buffer_size=int(buffer_size),
            batch_size=int(batch_size),
            learning_starts=int(learning_starts),
            target_update_freq=int(target_update_freq),
            tau=float(tau),
            use_huber=bool(use_huber),
            prioritized=bool(prioritized),
            per_alpha=float(per_alpha),
            per_beta=float(per_beta),
            max_grad_norm=None if max_grad_norm is None else float(max_grad_norm),
            normalize_obs=bool(normalize_obs),
            seed=int(seed),
            device=_resolve_device(device),
        )

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def n_actions(self) -> int:
        return int(self._inner.n_actions)

    @property
    def act_dim(self) -> int:
        return int(self._inner.n_actions)

    @property
    def is_discrete(self) -> bool:
        return True

    @property
    def epsilon(self) -> float:
        return float(self._inner.epsilon)

    @property
    def total_steps(self) -> int:
        return int(self._inner.total_steps)

    @property
    def normalize_obs(self) -> bool:
        return bool(self._inner.normalize_obs)

    @property
    def device(self) -> str:
        return str(self._inner.device)

    @property
    def device_(self) -> str:
        return str(self._inner.device)

    def select_action(self, obs: Any, deterministic: bool = False) -> int:
        """Select an epsilon-greedy discrete action (or greedy when `deterministic=True`)."""
        flat, _, is_single = to_batch_obs(obs, self.obs_dim)
        if not is_single:
            raise ValueError("select_action() expects a single 1D observation vector ( >_< )")
        return int(self._inner.select_action(flat, bool(deterministic)))

    def predict(self, obs: Any, deterministic: bool = True) -> Union[int, List[int]]:
        """
        Predict discrete action(s) for a 1D observation or 2D batch `(batch, obs_dim)`.
        Automatically applies the bundled `ObsNormalizer` when enabled.
        """
        flat, batch, is_single = to_batch_obs(obs, self.obs_dim)
        if is_single:
            return int(self._inner.select_action(flat, bool(deterministic)))
        if deterministic:
            return [int(a) for a in self._inner.predict_batch(flat, batch)]
        stride = self.obs_dim
        return [
            int(self._inner.select_action(flat[i * stride : (i + 1) * stride], False))
            for i in range(batch)
        ]

    def q_values(self, obs: Any) -> List[float]:
        """Evaluate Q-values for all actions given a single observation."""
        flat, _, is_single = to_batch_obs(obs, self.obs_dim)
        if not is_single:
            raise ValueError("q_values() expects a single 1D observation vector ( >_< )")
        return list(self._inner.q_values(flat))

    def store_transition(
        self,
        obs: Any,
        action: int,
        reward: float,
        next_obs: Any,
        done: bool,
    ) -> None:
        """Store a transition `(obs, action, reward, next_obs, done)` in replay memory."""
        self._inner.store_transition(
            to_float_list(obs),
            int(action),
            float(reward),
            to_float_list(next_obs),
            bool(done),
        )

    def train_step(self) -> Optional[float]:
        """Run one off-policy replay update step and return TD loss if buffer is ready."""
        loss = self._inner.train_step()
        return None if loss is None else float(loss)

    def learn(self, env: Any, total_timesteps: int = 10_000) -> List[float]:
        """
        Train the DQN agent for `total_timesteps` environment steps and return episode returns (*≧ω≦*).

        Uses zero-GIL Rust fast-paths for `CartPole` and `GridWorld`, and duck-typed Gymnasium/Gym
        loops for any external Python environment.
        """
        steps = int(total_timesteps)
        if steps <= 0:
            return []
        if isinstance(env, CartPole):
            return list(self._inner.learn_cartpole(env._inner, steps))
        if isinstance(env, GridWorld):
            return list(self._inner.learn_gridworld(env._inner, steps))

        obs_raw, _ = env_reset(env)
        obs = _obs_for_env(env, obs_raw)
        ep_reward = 0.0
        episode_rewards: List[float] = []

        for _ in range(steps):
            action = int(self._inner.select_action(obs, False))
            next_raw, reward, terminated, truncated, _ = env_step(env, action)
            next_obs = _obs_for_env(env, next_raw)
            self._inner.store_transition(obs, action, float(reward), next_obs, bool(terminated))
            self._inner.train_step()
            ep_reward += reward
            if terminated or truncated:
                episode_rewards.append(ep_reward)
                ep_reward = 0.0
                obs_raw, _ = env_reset(env)
                obs = _obs_for_env(env, obs_raw)
            else:
                obs = next_obs
        return episode_rewards

    def to_bytes(self) -> bytes:
        """Serialize Q-networks, hyperparameters, and `ObsNormalizer` to `DIT\\x01` bytes."""
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save agent to a self-contained `.dit` binary artifact (*≧ω≦*)."""
        save_dit_bytes(self.to_bytes(), path)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> Any:
        """Deserialize agent from `DIT\\x01` bytes onto `device`."""
        obj = cls.__new__(cls)
        obj._inner = cls._rust_cls.from_bytes(bytes(data), _resolve_device(device))
        return obj


class DQN(_BaseDQN):
    """Deep Q-Network (`TAG 116`) with replay buffer, target network, and optional PER (＾▽＾)."""

    _rust_cls = _rl_ext.DQN


class DoubleDQN(_BaseDQN):
    """Double Deep Q-Network (`TAG 117`) decoupling action selection and target evaluation (＾▽＾)."""

    _rust_cls = _rl_ext.DoubleDQN


class DuelingDQN(_BaseDQN):
    """Dueling Deep Q-Network (`TAG 118`) decomposing Q(s, a) = V(s) + (A(s, a) - mean(A)) (*≧ω≦*)."""

    _rust_cls = _rl_ext.DuelingDQN


# ============================================================================
# Policy Gradient & On-Policy Actor-Critic (TAG 119-121)
# ============================================================================


def _format_pg_action(action_vec: List[float], is_discrete: bool) -> Any:
    if is_discrete:
        return int(round(action_vec[0]))
    return _as_f32_array(action_vec)


def _format_pg_batch(flat_actions: List[float], batch: int, act_dim: int, is_discrete: bool) -> Any:
    if is_discrete:
        return [int(round(a)) for a in flat_actions]
    return _as_f32_array(flat_actions, (batch, act_dim))


class REINFORCE:
    """
    Monte-Carlo Policy Gradient (`REINFORCE`, `TAG 119`) for discrete & continuous control (＾▽＾).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        is_discrete: bool = True,
        hidden_sizes: Sequence[int] = (64, 64),
        lr: float = 1e-3,
        gamma: float = 0.99,
        ent_coef: float = 0.01,
        use_baseline: bool = True,
        max_grad_norm: Optional[float] = 0.5,
        normalize_obs: bool = False,
        action_low: Optional[Sequence[float]] = None,
        action_high: Optional[Sequence[float]] = None,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self._inner = _rl_ext.REINFORCE(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            is_discrete=bool(is_discrete),
            hidden_sizes=[int(h) for h in hidden_sizes],
            lr=float(lr),
            gamma=float(gamma),
            ent_coef=float(ent_coef),
            use_baseline=bool(use_baseline),
            max_grad_norm=None if max_grad_norm is None else float(max_grad_norm),
            normalize_obs=bool(normalize_obs),
            action_low=None if action_low is None else [float(v) for v in action_low],
            action_high=None if action_high is None else [float(v) for v in action_high],
            seed=int(seed),
            device=_resolve_device(device),
        )

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def act_dim(self) -> int:
        return int(self._inner.act_dim)

    @property
    def is_discrete(self) -> bool:
        return bool(self._inner.is_discrete)

    @property
    def total_steps(self) -> int:
        return int(self._inner.total_steps)

    @property
    def normalize_obs(self) -> bool:
        return bool(self._inner.normalize_obs)

    @property
    def device(self) -> str:
        return str(self._inner.device)

    @property
    def device_(self) -> str:
        return str(self._inner.device)

    def select_action(self, obs: Any, deterministic: bool = False) -> Tuple[Any, float]:
        """Sample (or take greedy/mean) action and return `(action, log_prob)`."""
        flat, _, is_single = to_batch_obs(obs, self.obs_dim)
        if not is_single:
            raise ValueError("select_action() expects a single 1D observation vector ( >_< )")
        act_vec, log_prob = self._inner.select_action(flat, bool(deterministic))
        return _format_pg_action(act_vec, self.is_discrete), float(log_prob)

    def predict(self, obs: Any, deterministic: bool = True) -> Any:
        """Predict action(s) for a 1D observation or 2D batch `(batch, obs_dim)`."""
        flat, batch, is_single = to_batch_obs(obs, self.obs_dim)
        if is_single:
            act_vec, _ = self._inner.select_action(flat, bool(deterministic))
            return _format_pg_action(act_vec, self.is_discrete)
        if deterministic:
            raw = self._inner.predict_batch(flat, batch)
            return _format_pg_batch(raw, batch, self.act_dim, self.is_discrete)
        stride = self.obs_dim
        sampled: List[float] = []
        for i in range(batch):
            av, _ = self._inner.select_action(flat[i * stride : (i + 1) * stride], False)
            sampled.extend(av)
        return _format_pg_batch(sampled, batch, self.act_dim, self.is_discrete)

    def store_step(self, obs: Any, action: Any, reward: float, done: bool, log_prob: float) -> None:
        """Record one step of the current episode."""
        self._inner.store_step(
            to_float_list(obs),
            to_float_list(action),
            float(reward),
            bool(done),
            float(log_prob),
        )

    def update_episode(self) -> float:
        """Apply Monte-Carlo policy gradient update on the buffered episode."""
        return float(self._inner.update_episode())

    def learn(self, env: Any, total_timesteps: int = 10_000) -> List[float]:
        """Train `REINFORCE` for `total_timesteps` steps and return completed episode returns."""
        steps = int(total_timesteps)
        if steps <= 0:
            return []
        if isinstance(env, CartPole):
            return list(self._inner.learn_cartpole(env._inner, steps))
        if isinstance(env, Pendulum):
            return list(self._inner.learn_pendulum(env._inner, steps))
        if isinstance(env, GridWorld):
            return list(self._inner.learn_gridworld(env._inner, steps))

        obs_raw, _ = env_reset(env)
        obs = _obs_for_env(env, obs_raw)
        ep_reward = 0.0
        episode_rewards: List[float] = []
        has_steps = False

        for _ in range(steps):
            act_vec, log_prob = self._inner.select_action(obs, False)
            env_act = _format_pg_action(act_vec, self.is_discrete)
            next_raw, reward, terminated, truncated, _ = env_step(env, env_act)
            done = bool(terminated or truncated)
            self._inner.store_step(obs, act_vec, float(reward), done, float(log_prob))
            has_steps = True
            ep_reward += reward
            if done:
                self._inner.update_episode()
                has_steps = False
                episode_rewards.append(ep_reward)
                ep_reward = 0.0
                obs_raw, _ = env_reset(env)
                obs = _obs_for_env(env, obs_raw)
            else:
                obs = _obs_for_env(env, next_raw)

        if has_steps:
            self._inner.update_episode()
        return episode_rewards

    def to_bytes(self) -> bytes:
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save `REINFORCE` policy and bundled `ObsNormalizer` to `.dit` (`TAG 119`)."""
        save_dit_bytes(self.to_bytes(), path)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> "REINFORCE":
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.REINFORCE.from_bytes(bytes(data), _resolve_device(device))
        return obj


class _BaseOnPolicyAC:
    """Shared rollout loop, prediction, and `.dit` persistence for `A2C` and `PPO`."""

    _rust_cls: Any
    _inner: Any

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def act_dim(self) -> int:
        return int(self._inner.act_dim)

    @property
    def is_discrete(self) -> bool:
        return bool(self._inner.is_discrete)

    @property
    def n_steps(self) -> int:
        return int(self._inner.n_steps)

    @property
    def total_steps(self) -> int:
        return int(self._inner.total_steps)

    @property
    def normalize_obs(self) -> bool:
        return bool(self._inner.normalize_obs)

    @property
    def device(self) -> str:
        return str(self._inner.device)

    @property
    def device_(self) -> str:
        return str(self._inner.device)

    def select_action_and_value(
        self, obs: Any, deterministic: bool = False
    ) -> Tuple[Any, float, float]:
        """Return `(action, log_prob, value_estimate)` for a single observation."""
        flat, _, is_single = to_batch_obs(obs, self.obs_dim)
        if not is_single:
            raise ValueError("select_action_and_value() expects a single 1D observation ( >_< )")
        act_vec, log_prob, val = self._inner.select_action_and_value(flat, bool(deterministic))
        return _format_pg_action(act_vec, self.is_discrete), float(log_prob), float(val)

    def predict(self, obs: Any, deterministic: bool = True) -> Any:
        """Predict action(s) for a 1D observation or 2D batch `(batch, obs_dim)`."""
        flat, batch, is_single = to_batch_obs(obs, self.obs_dim)
        if is_single:
            act_vec, _, _ = self._inner.select_action_and_value(flat, bool(deterministic))
            return _format_pg_action(act_vec, self.is_discrete)
        if deterministic:
            raw = self._inner.predict_batch(flat, batch)
            return _format_pg_batch(raw, batch, self.act_dim, self.is_discrete)
        stride = self.obs_dim
        sampled: List[float] = []
        for i in range(batch):
            av, _, _ = self._inner.select_action_and_value(flat[i * stride : (i + 1) * stride], False)
            sampled.extend(av)
        return _format_pg_batch(sampled, batch, self.act_dim, self.is_discrete)

    def store_rollout_step(
        self,
        obs: Any,
        action: Any,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ) -> None:
        """Append one rollout step to the internal `RolloutBuffer`."""
        self._inner.store_rollout_step(
            to_float_list(obs),
            to_float_list(action),
            float(reward),
            bool(done),
            float(value),
            float(log_prob),
        )

    def update_rollout(self, last_obs: Any, last_done: bool) -> Tuple[float, float, float]:
        """Compute GAE and update actor + critic; returns `(policy_loss, value_loss, entropy)`."""
        pl, vl, ent = self._inner.update_rollout(to_float_list(last_obs), bool(last_done))
        return float(pl), float(vl), float(ent)

    def learn(self, env: Any, total_timesteps: int = 10_000) -> List[float]:
        """
        Train on-policy actor-critic agent for `total_timesteps` steps (*≧ω≦*).

        Uses zero-GIL Rust fast-paths for `CartPole`, `Pendulum`, and `GridWorld`, and
        accepts any duck-typed Gymnasium/Gym environment.
        """
        steps = int(total_timesteps)
        if steps <= 0:
            return []
        if isinstance(env, CartPole):
            return list(self._inner.learn_cartpole(env._inner, steps))
        if isinstance(env, Pendulum):
            return list(self._inner.learn_pendulum(env._inner, steps))
        if isinstance(env, GridWorld):
            return list(self._inner.learn_gridworld(env._inner, steps))

        obs_raw, _ = env_reset(env)
        obs = _obs_for_env(env, obs_raw)
        ep_reward = 0.0
        episode_rewards: List[float] = []
        rollout_count = 0
        last_done = False

        for _ in range(steps):
            act_vec, log_prob, value = self._inner.select_action_and_value(obs, False)
            env_act = _format_pg_action(act_vec, self.is_discrete)
            next_raw, reward, terminated, truncated, _ = env_step(env, env_act)
            done = bool(terminated or truncated)
            self._inner.store_rollout_step(
                obs, act_vec, float(reward), done, float(value), float(log_prob)
            )
            rollout_count += 1
            ep_reward += reward
            last_done = done

            if done:
                episode_rewards.append(ep_reward)
                ep_reward = 0.0
                obs_raw, _ = env_reset(env)
                obs = _obs_for_env(env, obs_raw)
            else:
                obs = _obs_for_env(env, next_raw)

            if rollout_count >= self.n_steps:
                self._inner.update_rollout(obs, last_done)
                rollout_count = 0

        if rollout_count > 0:
            self._inner.update_rollout(obs, last_done)
        return episode_rewards

    def to_bytes(self) -> bytes:
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save actor, critic, hyperparameters, and `ObsNormalizer` to `.dit` (*≧ω≦*)."""
        save_dit_bytes(self.to_bytes(), path)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> Any:
        obj = cls.__new__(cls)
        obj._inner = cls._rust_cls.from_bytes(bytes(data), _resolve_device(device))
        return obj


class A2C(_BaseOnPolicyAC):
    """
    Synchronous Advantage Actor-Critic (`A2C`, `TAG 120`) with GAE for discrete & continuous control (＾▽＾).
    """

    _rust_cls = _rl_ext.A2C

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        is_discrete: bool = True,
        hidden_sizes: Sequence[int] = (64, 64),
        lr: float = 7e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        n_steps: int = 32,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: Optional[float] = 0.5,
        normalize_obs: bool = False,
        action_low: Optional[Sequence[float]] = None,
        action_high: Optional[Sequence[float]] = None,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self._inner = _rl_ext.A2C(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            is_discrete=bool(is_discrete),
            hidden_sizes=[int(h) for h in hidden_sizes],
            lr=float(lr),
            gamma=float(gamma),
            gae_lambda=float(gae_lambda),
            n_steps=int(n_steps),
            vf_coef=float(vf_coef),
            ent_coef=float(ent_coef),
            max_grad_norm=None if max_grad_norm is None else float(max_grad_norm),
            normalize_obs=bool(normalize_obs),
            action_low=None if action_low is None else [float(v) for v in action_low],
            action_high=None if action_high is None else [float(v) for v in action_high],
            seed=int(seed),
            device=_resolve_device(device),
        )


class PPO(_BaseOnPolicyAC):
    """
    Proximal Policy Optimization (`PPO`, `TAG 121`) with clipped surrogate, GAE, and optional target KL (*≧ω≦*).
    """

    _rust_cls = _rl_ext.PPO

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        is_discrete: bool = True,
        hidden_sizes: Sequence[int] = (64, 64),
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        n_steps: int = 256,
        batch_size: int = 64,
        n_epochs: int = 4,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        target_kl: Optional[float] = None,
        max_grad_norm: Optional[float] = 0.5,
        normalize_obs: bool = False,
        action_low: Optional[Sequence[float]] = None,
        action_high: Optional[Sequence[float]] = None,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self._inner = _rl_ext.PPO(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            is_discrete=bool(is_discrete),
            hidden_sizes=[int(h) for h in hidden_sizes],
            lr=float(lr),
            gamma=float(gamma),
            gae_lambda=float(gae_lambda),
            n_steps=int(n_steps),
            batch_size=int(batch_size),
            n_epochs=int(n_epochs),
            clip_range=float(clip_range),
            vf_coef=float(vf_coef),
            ent_coef=float(ent_coef),
            target_kl=None if target_kl is None else float(target_kl),
            max_grad_norm=None if max_grad_norm is None else float(max_grad_norm),
            normalize_obs=bool(normalize_obs),
            action_low=None if action_low is None else [float(v) for v in action_low],
            action_high=None if action_high is None else [float(v) for v in action_high],
            seed=int(seed),
            device=_resolve_device(device),
        )

    @property
    def batch_size(self) -> int:
        return int(self._inner.batch_size)

    @property
    def n_epochs(self) -> int:
        return int(self._inner.n_epochs)

    @property
    def clip_range(self) -> float:
        return float(self._inner.clip_range)


# ============================================================================
# Off-Policy Continuous Actor-Critic: SAC & TD3 (TAG 122-123)
# ============================================================================


class _BaseOffPolicyAC:
    """Shared continuous-control wrapper for `SAC` and `TD3` (＾▽＾)."""

    _rust_cls: Any
    _inner: Any

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def act_dim(self) -> int:
        return int(self._inner.act_dim)

    @property
    def is_discrete(self) -> bool:
        return False

    @property
    def total_steps(self) -> int:
        return int(self._inner.total_steps)

    @property
    def normalize_obs(self) -> bool:
        return bool(self._inner.normalize_obs)

    @property
    def device(self) -> str:
        return str(self._inner.device)

    @property
    def device_(self) -> str:
        return str(self._inner.device)

    @property
    def action_low(self) -> List[float]:
        return list(self._inner.action_low)

    @property
    def action_high(self) -> List[float]:
        return list(self._inner.action_high)

    def select_action(self, obs: Any, deterministic: bool = False) -> Any:
        """Select a continuous action within `[action_low, action_high]`."""
        flat, _, is_single = to_batch_obs(obs, self.obs_dim)
        if not is_single:
            raise ValueError("select_action() expects a single 1D observation vector ( >_< )")
        return _as_f32_array(self._inner.select_action(flat, bool(deterministic)))

    def predict(self, obs: Any, deterministic: bool = True) -> Any:
        """Predict continuous action(s) for a 1D observation or 2D batch `(batch, obs_dim)`."""
        flat, batch, is_single = to_batch_obs(obs, self.obs_dim)
        if is_single:
            return _as_f32_array(self._inner.select_action(flat, bool(deterministic)))
        if deterministic:
            raw = self._inner.predict_batch(flat, batch)
            return _as_f32_array(raw, (batch, self.act_dim))
        stride = self.obs_dim
        out: List[float] = []
        for i in range(batch):
            out.extend(self._inner.select_action(flat[i * stride : (i + 1) * stride], False))
        return _as_f32_array(out, (batch, self.act_dim))

    def store_transition(
        self,
        obs: Any,
        action: Any,
        reward: float,
        next_obs: Any,
        done: bool,
    ) -> None:
        """Record one continuous-control transition into the replay buffer."""
        self._inner.store_transition(
            to_float_list(obs),
            to_float_list(action),
            float(reward),
            to_float_list(next_obs),
            bool(done),
        )

    def train_step(self) -> Any:
        """Perform one off-policy actor-critic update step if replay buffer is warm."""
        return self._inner.train_step()

    def learn(self, env: Any, total_timesteps: int = 10_000) -> List[float]:
        """
        Train continuous off-policy agent for `total_timesteps` steps (*≧ω≦*).

        Uses zero-GIL Rust fast-path for `Pendulum`, and duck-typed Gymnasium/Gym loops
        for any external continuous Python environment.
        """
        steps = int(total_timesteps)
        if steps <= 0:
            return []
        if isinstance(env, Pendulum):
            return list(self._inner.learn_pendulum(env._inner, steps))

        obs_raw, _ = env_reset(env)
        obs = to_float_list(obs_raw)
        ep_reward = 0.0
        episode_rewards: List[float] = []

        for _ in range(steps):
            act_vec = self._inner.select_action(obs, False)
            env_act = _as_f32_array(act_vec)
            next_raw, reward, terminated, truncated, _ = env_step(env, env_act)
            next_obs = to_float_list(next_raw)
            self._inner.store_transition(obs, act_vec, float(reward), next_obs, bool(terminated))
            self._inner.train_step()
            ep_reward += reward
            if terminated or truncated:
                episode_rewards.append(ep_reward)
                ep_reward = 0.0
                obs_raw, _ = env_reset(env)
                obs = to_float_list(obs_raw)
            else:
                obs = next_obs
        return episode_rewards

    def to_bytes(self) -> bytes:
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save actor, twin critics, bounds, and `ObsNormalizer` to `.dit` (*≧ω≦*)."""
        save_dit_bytes(self.to_bytes(), path)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> Any:
        obj = cls.__new__(cls)
        obj._inner = cls._rust_cls.from_bytes(bytes(data), _resolve_device(device))
        return obj


class SAC(_BaseOffPolicyAC):
    """
    Soft Actor-Critic (`SAC`, `TAG 122`) with squashed Gaussian actor, twin Q-critics,
    and automatic entropy temperature tuning (*≧ω≦*).
    """

    _rust_cls = _rl_ext.SAC

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_low: Optional[Sequence[float]] = None,
        action_high: Optional[Sequence[float]] = None,
        hidden_sizes: Sequence[int] = (64, 64),
        *,
        lr: Optional[float] = None,
        actor_lr: Optional[float] = None,
        critic_lr: Optional[float] = None,
        alpha_lr: Optional[float] = None,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        auto_alpha: Optional[bool] = None,
        auto_entropy: Optional[bool] = None,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        learning_starts: int = 256,
        max_grad_norm: Optional[float] = 1.0,
        normalize_obs: bool = False,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        base_lr = 3e-4 if lr is None else float(lr)
        resolved_auto = (
            True
            if (auto_alpha is None and auto_entropy is None)
            else bool(auto_alpha if auto_alpha is not None else auto_entropy)
        )
        self._inner = _rl_ext.SAC(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            action_low=None if action_low is None else [float(v) for v in action_low],
            action_high=None if action_high is None else [float(v) for v in action_high],
            hidden_sizes=[int(h) for h in hidden_sizes],
            actor_lr=base_lr if actor_lr is None else float(actor_lr),
            critic_lr=base_lr if critic_lr is None else float(critic_lr),
            alpha_lr=base_lr if alpha_lr is None else float(alpha_lr),
            gamma=float(gamma),
            tau=float(tau),
            alpha=float(alpha),
            auto_alpha=resolved_auto,
            buffer_size=int(buffer_size),
            batch_size=int(batch_size),
            learning_starts=int(learning_starts),
            max_grad_norm=None if max_grad_norm is None else float(max_grad_norm),
            normalize_obs=bool(normalize_obs),
            seed=int(seed),
            device=_resolve_device(device),
        )

    @property
    def alpha(self) -> float:
        return float(self._inner.alpha)


class TD3(_BaseOffPolicyAC):
    """
    Twin Delayed Deep Deterministic Policy Gradient (`TD3`, `TAG 123`) for continuous control (*≧ω≦*).
    """

    _rust_cls = _rl_ext.TD3

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_low: Optional[Sequence[float]] = None,
        action_high: Optional[Sequence[float]] = None,
        hidden_sizes: Sequence[int] = (64, 64),
        *,
        lr: Optional[float] = None,
        actor_lr: Optional[float] = None,
        critic_lr: Optional[float] = None,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: Optional[float] = None,
        target_noise: Optional[float] = None,
        noise_clip: float = 0.5,
        exploration_noise: float = 0.1,
        policy_delay: int = 2,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        learning_starts: int = 256,
        max_grad_norm: Optional[float] = 1.0,
        normalize_obs: bool = False,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        base_lr = 3e-4 if lr is None else float(lr)
        resolved_noise = (
            0.2
            if (policy_noise is None and target_noise is None)
            else float(policy_noise if policy_noise is not None else target_noise)
        )
        self._inner = _rl_ext.TD3(
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            action_low=None if action_low is None else [float(v) for v in action_low],
            action_high=None if action_high is None else [float(v) for v in action_high],
            hidden_sizes=[int(h) for h in hidden_sizes],
            actor_lr=base_lr if actor_lr is None else float(actor_lr),
            critic_lr=base_lr if critic_lr is None else float(critic_lr),
            gamma=float(gamma),
            tau=float(tau),
            policy_noise=resolved_noise,
            noise_clip=float(noise_clip),
            exploration_noise=float(exploration_noise),
            policy_delay=int(policy_delay),
            buffer_size=int(buffer_size),
            batch_size=int(batch_size),
            learning_starts=int(learning_starts),
            max_grad_norm=None if max_grad_norm is None else float(max_grad_norm),
            normalize_obs=bool(normalize_obs),
            seed=int(seed),
            device=_resolve_device(device),
        )



def _to_u8_bytes(arr: Any) -> bytes:
    """Convert numpy array, bytes, bytearray, memoryview, or nested sequence into flat uint8 bytes."""
    if isinstance(arr, (bytes, bytearray, memoryview)):
        return bytes(arr)
    if hasattr(arr, "astype") and hasattr(arr, "tobytes"):
        return bytes(arr.astype("uint8", copy=False).tobytes(order="C"))
    return bytes(int(bool(v)) if isinstance(v, bool) else int(v) for v in _flatten_seq(arr))


def _flatten_seq(seq: Any) -> List[Any]:
    out: List[Any] = []
    for item in seq:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten_seq(item))
        else:
            out.append(item)
    return out


class SpatialPPO:
    """
    Pure-Rust 3-Scale ResNet-UNet Spatial PPO Agent (TAG 124) (*≧ω≦*).

    Combines a multi-scale 2D convolutional encoder-decoder (`GroupNorm + SiLU + ResBlock`)
    with scalar conditioning, a masked discrete action-type policy head, a masked per-slot 2D
    spatial coordinate heatmap head, a global value critic, GAE, AdamW, and `.dit` persistence.
    """

    def __init__(
        self,
        in_channels: int,
        grid_size: int,
        scalar_dim: int,
        num_actions: int,
        num_spatial_slots: int,
        *,
        base_channels: int = 48,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        ent_type_coef: float = 0.02,
        ent_xy_coef: float = 0.0025,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        batch_size: int = 128,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self._inner = _rl_ext.SpatialPPO(
            in_channels=int(in_channels),
            grid_size=int(grid_size),
            scalar_dim=int(scalar_dim),
            num_actions=int(num_actions),
            num_spatial_slots=int(num_spatial_slots),
            base_channels=int(base_channels),
            lr=float(lr),
            weight_decay=float(weight_decay),
            gamma=float(gamma),
            gae_lambda=float(gae_lambda),
            clip_range=float(clip_range),
            vf_coef=float(vf_coef),
            ent_type_coef=float(ent_type_coef),
            ent_xy_coef=float(ent_xy_coef),
            max_grad_norm=float(max_grad_norm),
            n_epochs=int(n_epochs),
            batch_size=int(batch_size),
            seed=int(seed),
            device=_resolve_device(device),
        )

    @property
    def in_channels(self) -> int:
        return int(self._inner.in_channels)

    @property
    def grid_size(self) -> int:
        return int(self._inner.grid_size)

    @property
    def scalar_dim(self) -> int:
        return int(self._inner.scalar_dim)

    @property
    def num_actions(self) -> int:
        return int(self._inner.num_actions)

    @property
    def num_spatial_slots(self) -> int:
        return int(self._inner.num_spatial_slots)

    @property
    def base_channels(self) -> int:
        return int(self._inner.base_channels)

    @property
    def lr(self) -> float:
        return float(self._inner.lr)

    @property
    def total_updates(self) -> int:
        return int(self._inner.total_updates)

    @property
    def device(self) -> str:
        return str(self._inner.device)

    @property
    def device_(self) -> str:
        return str(self._inner.device)

    def param_count(self) -> int:
        """Return total number of trainable float32 parameters in the SpatialUNet (＾▽＾)."""
        return int(self._inner.param_count())

    def set_lr(self, lr: float) -> None:
        """Update optimizer learning rate in-place."""
        self._inner.set_lr(float(lr))

    def set_entropy_coefs(self, ent_type_coef: float, ent_xy_coef: float) -> None:
        """Update action-type and spatial-coordinate entropy regularization coefficients."""
        self._inner.set_entropy_coefs(float(ent_type_coef), float(ent_xy_coef))

    def predict_values(
        self, grids_u8: Any, scalars: Any, batch: Optional[int] = None
    ) -> List[float]:
        """Evaluate critic state values `V(s)` for a batch of uint8 grids and scalar vectors."""
        g_bytes = _to_u8_bytes(grids_u8)
        sc_flat = to_float_list(scalars)
        b = len(sc_flat) // self.scalar_dim if batch is None else int(batch)
        return list(self._inner.predict_values(g_bytes, sc_flat, b))

    def act_batch(
        self,
        grids_u8: Any,
        scalars: Any,
        type_masks: Any,
        spatial_masks: Any,
        *,
        batch: Optional[int] = None,
        deterministic: bool = False,
    ) -> Tuple[List[int], List[int], List[float], List[float], List[float]]:
        """Select masked `(act_types, xy_flats, log_probs, values, heatmaps)` for a batch (*≧ω≦*)."""
        g_bytes = _to_u8_bytes(grids_u8)
        sc_flat = to_float_list(scalars)
        tm_bytes = _to_u8_bytes(type_masks)
        sm_bytes = _to_u8_bytes(spatial_masks)
        b = len(sc_flat) // self.scalar_dim if batch is None else int(batch)
        return self._inner.act_batch(g_bytes, sc_flat, tm_bytes, sm_bytes, b, bool(deterministic))

    def update_rollout(
        self,
        grids_u8: Any,
        scalars: Any,
        type_masks: Any,
        spatial_masks: Any,
        act_types: Any,
        xy_flats: Any,
        old_log_probs: Any,
        rewards: Any,
        dones: Any,
        values: Any,
        last_values: Any,
        n_steps: int,
        n_envs: int,
    ) -> dict[str, float]:
        """Run GAE + multi-epoch clipped PPO updates with GIL released in Rust (＾▽＾)."""
        at_list = (
            [int(v) for v in _flatten_seq(act_types)]
            if isinstance(act_types, (list, tuple))
            else [int(v) for v in act_types.reshape(-1).tolist()]
        )
        xy_list = (
            [int(v) for v in _flatten_seq(xy_flats)]
            if isinstance(xy_flats, (list, tuple))
            else [int(v) for v in xy_flats.reshape(-1).tolist()]
        )
        pi_loss, vf_loss, ent_type, ent_xy, approx_kl = self._inner.update_rollout(
            _to_u8_bytes(grids_u8),
            to_float_list(scalars),
            _to_u8_bytes(type_masks),
            _to_u8_bytes(spatial_masks),
            at_list,
            xy_list,
            to_float_list(old_log_probs),
            to_float_list(rewards),
            to_float_list(dones),
            to_float_list(values),
            to_float_list(last_values),
            int(n_steps),
            int(n_envs),
        )
        return {
            "pi_loss": float(pi_loss),
            "vf_loss": float(vf_loss),
            "ent_type": float(ent_type),
            "ent_xy": float(ent_xy),
            "kl": float(approx_kl),
        }

    def bc_update(
        self,
        grids_u8: Any,
        scalars: Any,
        type_masks: Any,
        spatial_masks: Any,
        target_act_types: Any,
        target_xy_flats: Any,
        target_values: Optional[Any] = None,
        n_epochs: int = 4,
        spatial_loss_weight: float = 1.0,
        value_loss_weight: float = 0.5,
    ) -> dict[str, float]:
        """Run supervised Behavioral Cloning (masked CE + optional critic MSE) on CPU/CUDA (＾▽＾)."""
        at_list = (
            [int(v) for v in _flatten_seq(target_act_types)]
            if isinstance(target_act_types, (list, tuple))
            else [int(v) for v in target_act_types.reshape(-1).tolist()]
        )
        xy_list = (
            [int(v) for v in _flatten_seq(target_xy_flats)]
            if isinstance(target_xy_flats, (list, tuple))
            else [int(v) for v in target_xy_flats.reshape(-1).tolist()]
        )
        tv_list = None if target_values is None else to_float_list(target_values)
        t_loss, xy_loss, vf_loss, t_acc, xy_acc = self._inner.bc_update(
            _to_u8_bytes(grids_u8),
            to_float_list(scalars),
            _to_u8_bytes(type_masks),
            _to_u8_bytes(spatial_masks),
            at_list,
            xy_list,
            tv_list,
            int(n_epochs),
            float(spatial_loss_weight),
            float(value_loss_weight),
        )
        return {
            "type_loss": float(t_loss),
            "xy_loss": float(xy_loss),
            "vf_loss": float(vf_loss),
            "type_acc": float(t_acc),
            "xy_acc": float(xy_acc),
        }

    def state_dict(self) -> dict[str, List[float]]:
        """Export ordered parameter dictionary keyed by canonical layer names."""
        return {k: list(v) for k, v in self._inner.named_params()}

    def load_state_dict(self, state: dict[str, Any]) -> int:
        """Load matching named parameter tensors into the SpatialUNet and return count loaded."""
        items = [(str(k), to_float_list(v)) for k, v in state.items()]
        return int(self._inner.load_named_params(items))

    def to_bytes(self) -> bytes:
        """Serialize `SpatialPPO` weights and hyperparameters into `DIT\\x01` bytes."""
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save `SpatialPPO` agent to a self-contained `.dit` binary artifact (*≧ω≦*)."""
        save_dit_bytes(self.to_bytes(), path)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> "SpatialPPO":
        """Deserialize `SpatialPPO` from `DIT\\x01` bytes onto `device`."""
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.SpatialPPO.from_bytes(bytes(data), _resolve_device(device))
        return obj
