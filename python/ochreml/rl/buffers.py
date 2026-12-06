"""
OchreML Zero-Copy Rust Experience Buffers & Welford ObsNormalizer (*≧ω≦*)
Exposes ReplayBuffer, PrioritizedReplayBuffer (SumTree/MinTree), RolloutBuffer (GAE), and ObsNormalizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence

from .. import _ochreml
from .envs import _as_f32_array, _as_int_array, to_batch_obs, to_float_list

_rl_ext = _ochreml.rl


@dataclass
class ReplayBatch:
    """Uniformly sampled off-policy experience batch."""

    obs: Any
    actions: Any
    rewards: Any
    next_obs: Any
    dones: Any
    batch_size: int


@dataclass
class PrioritizedBatch:
    """Importance-weighted prioritized experience replay batch."""

    obs: Any
    actions: Any
    rewards: Any
    next_obs: Any
    dones: Any
    weights: Any
    indices: Any
    batch_size: int


@dataclass
class RolloutBatch:
    """Shuffled on-policy minibatch with GAE advantages and bootstrapped returns."""

    obs: Any
    actions: Any
    log_probs: Any
    values: Any
    returns: Any
    advantages: Any
    batch_size: int


class ReplayBuffer:
    """
    Flat contiguous Rust ring buffer for off-policy experience replay (＾▽＾).
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int = 1,
        is_discrete: bool = True,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.ReplayBuffer(
            capacity=int(capacity),
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            is_discrete=bool(is_discrete),
            seed=int(seed),
        )

    def __len__(self) -> int:
        return len(self._inner)

    @property
    def capacity(self) -> int:
        return int(self._inner.capacity)

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def act_dim(self) -> int:
        return int(self._inner.act_dim)

    @property
    def is_discrete(self) -> bool:
        return bool(self._inner.is_discrete)

    def is_empty(self) -> bool:
        return bool(self._inner.is_empty())

    def clear(self) -> None:
        """Reset buffer length and write pointer to zero."""
        self._inner.clear()

    def push(
        self,
        obs: Any,
        action: Any,
        reward: float,
        next_obs: Any,
        done: bool,
    ) -> None:
        """Append one transition `(obs, action, reward, next_obs, done)` in O(1)."""
        self._inner.push(
            to_float_list(obs),
            to_float_list(action),
            float(reward),
            to_float_list(next_obs),
            bool(done),
        )

    def sample(self, batch_size: int) -> ReplayBatch:
        """Sample a uniform mini-batch of transitions."""
        obs, actions, rewards, next_obs, dones, bs = self._inner.sample(int(batch_size))
        return ReplayBatch(
            obs=_as_f32_array(obs, (bs, self.obs_dim)),
            actions=_as_f32_array(actions, (bs, self.act_dim)),
            rewards=_as_f32_array(rewards),
            next_obs=_as_f32_array(next_obs, (bs, self.obs_dim)),
            dones=_as_f32_array(dones),
            batch_size=int(bs),
        )


class PrioritizedReplayBuffer:
    """
    Proportional Prioritized Experience Replay backed by Rust SumTree + MinTree (*≧ω≦*).
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int = 1,
        is_discrete: bool = True,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 1e-4,
        eps: float = 1e-6,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.PrioritizedReplayBuffer(
            capacity=int(capacity),
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            is_discrete=bool(is_discrete),
            alpha=float(alpha),
            beta=float(beta),
            beta_increment=float(beta_increment),
            eps=float(eps),
            seed=int(seed),
        )

    def __len__(self) -> int:
        return len(self._inner)

    @property
    def capacity(self) -> int:
        return int(self._inner.capacity)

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
    def beta(self) -> float:
        return float(self._inner.beta)

    @property
    def max_priority(self) -> float:
        return float(self._inner.max_priority)

    @property
    def total_priority(self) -> float:
        return float(self._inner.total_priority)

    @property
    def min_priority(self) -> float:
        return float(self._inner.min_priority)

    def is_empty(self) -> bool:
        return bool(self._inner.is_empty())

    def clear(self) -> None:
        """Reset all stored transitions and tree priorities."""
        self._inner.clear()

    def push(
        self,
        obs: Any,
        action: Any,
        reward: float,
        next_obs: Any,
        done: bool,
    ) -> None:
        """Insert a transition with current maximum priority."""
        self._inner.push(
            to_float_list(obs),
            to_float_list(action),
            float(reward),
            to_float_list(next_obs),
            bool(done),
        )

    def sample(self, batch_size: int) -> PrioritizedBatch:
        """Stratified proportional sampling with normalized importance-sampling weights."""
        obs, actions, rewards, next_obs, dones, weights, indices, bs = self._inner.sample(
            int(batch_size)
        )
        return PrioritizedBatch(
            obs=_as_f32_array(obs, (bs, self.obs_dim)),
            actions=_as_f32_array(actions, (bs, self.act_dim)),
            rewards=_as_f32_array(rewards),
            next_obs=_as_f32_array(next_obs, (bs, self.obs_dim)),
            dones=_as_f32_array(dones),
            weights=_as_f32_array(weights),
            indices=_as_int_array(indices),
            batch_size=int(bs),
        )

    def update_priorities(self, indices: Sequence[int], td_errors: Any) -> None:
        """Update SumTree/MinTree priorities from new TD errors in O(log N) per item."""
        idx_list = [int(i) for i in (indices.tolist() if hasattr(indices, "tolist") else indices)]
        err_list = to_float_list(td_errors)
        self._inner.update_priorities(idx_list, err_list)


class RolloutBuffer:
    """
    Contiguous on-policy rollout buffer with Generalized Advantage Estimation (GAE) (＾▽＾).
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int = 1,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.RolloutBuffer(
            capacity=int(capacity),
            obs_dim=int(obs_dim),
            act_dim=int(act_dim),
            seed=int(seed),
        )

    def __len__(self) -> int:
        return len(self._inner)

    @property
    def capacity(self) -> int:
        return int(self._inner.capacity)

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def act_dim(self) -> int:
        return int(self._inner.act_dim)

    def is_empty(self) -> bool:
        return bool(self._inner.is_empty())

    def is_full(self) -> bool:
        return bool(self._inner.is_full())

    def clear(self) -> None:
        """Clear recorded rollout trajectory."""
        self._inner.clear()

    def push(
        self,
        obs: Any,
        action: Any,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ) -> None:
        """Record one on-policy rollout step."""
        self._inner.push(
            to_float_list(obs),
            to_float_list(action),
            float(reward),
            bool(done),
            float(value),
            float(log_prob),
        )

    def compute_returns_and_advantages(
        self,
        last_value: float,
        last_done: bool,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize_advantages: bool = True,
    ) -> None:
        """Compute GAE advantages and bootstrapped critic returns in a single reverse pass."""
        self._inner.compute_returns_and_advantages(
            float(last_value),
            bool(last_done),
            float(gamma),
            float(gae_lambda),
            bool(normalize_advantages),
        )

    def minibatches(self, batch_size: int) -> List[RolloutBatch]:
        """Return shuffled `RolloutBatch` slices of size `batch_size`."""
        raw_batches = self._inner.minibatches(int(batch_size))
        out: List[RolloutBatch] = []
        for obs, actions, log_probs, values, returns, advantages, bs in raw_batches:
            out.append(
                RolloutBatch(
                    obs=_as_f32_array(obs, (bs, self.obs_dim)),
                    actions=_as_f32_array(actions, (bs, self.act_dim)),
                    log_probs=_as_f32_array(log_probs),
                    values=_as_f32_array(values),
                    returns=_as_f32_array(returns),
                    advantages=_as_f32_array(advantages),
                    batch_size=int(bs),
                )
            )
        return out

    def returns(self) -> Any:
        return _as_f32_array(self._inner.returns())

    def advantages(self) -> Any:
        return _as_f32_array(self._inner.advantages())


class ObsNormalizer:
    """
    Welford online running mean/variance observation normalizer (o´∀｀o).
    """

    def __init__(self, obs_dim: int, clip_obs: float = 10.0, eps: float = 1e-8) -> None:
        self._inner = _rl_ext.ObsNormalizer(
            obs_dim=int(obs_dim),
            clip_obs=float(clip_obs),
            eps=float(eps),
        )

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def clip_obs(self) -> float:
        return float(self._inner.clip_obs)

    @property
    def eps(self) -> float:
        return float(self._inner.eps)

    @property
    def count(self) -> int:
        return int(self._inner.count)

    @property
    def mean(self) -> List[float]:
        return list(self._inner.mean)

    @property
    def var(self) -> List[float]:
        return list(self._inner.var)

    def update(self, obs: Any) -> None:
        """Update running statistics with a single observation vector or 2D batch."""
        flat, batch, is_single = to_batch_obs(obs, self.obs_dim)
        if is_single:
            self._inner.update(flat)
        else:
            self._inner.update_batch(flat, batch)

    def update_batch(self, obs: Any) -> None:
        """Update running statistics with a 2D observation batch `(batch, obs_dim)`."""
        flat, batch, _ = to_batch_obs(obs, self.obs_dim)
        self._inner.update_batch(flat, batch)

    def normalize(self, obs: Any) -> Any:
        """Normalize and clip a single observation vector or 2D batch."""
        flat, batch, is_single = to_batch_obs(obs, self.obs_dim)
        if is_single:
            return _as_f32_array(self._inner.normalize(flat))
        return _as_f32_array(self._inner.normalize_batch(flat, batch), (batch, self.obs_dim))

    def normalize_batch(self, obs: Any) -> Any:
        """Normalize and clip a 2D observation batch `(batch, obs_dim)`."""
        flat, batch, _ = to_batch_obs(obs, self.obs_dim)
        return _as_f32_array(self._inner.normalize_batch(flat, batch), (batch, self.obs_dim))
