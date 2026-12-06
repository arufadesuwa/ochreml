"""
OchreML Multi-Armed Bandit Agents (TAG 110-112) (o´∀｀o)
EpsilonGreedy, UCB1, and ThompsonSampling backed by Rust with .dit binary persistence.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Union

from .. import _ochreml
from .envs import BanditEnv, save_dit_bytes

_rl_ext = _ochreml.rl


class _BaseBandit:
    """Shared lifecycle, persistence, and duck-typed training loop for bandit agents."""

    _inner: Any

    @property
    def n_arms(self) -> int:
        return int(self._inner.n_arms)

    @property
    def act_dim(self) -> int:
        return int(self._inner.n_arms)

    @property
    def is_discrete(self) -> bool:
        return True

    @property
    def total_steps(self) -> int:
        return int(self._inner.total_steps)

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def device_(self) -> str:
        return "cpu"

    def q_values(self) -> List[float]:
        """Return current per-arm empirical value estimates."""
        return list(self._inner.q_values())

    def counts(self) -> List[int]:
        """Return per-arm pull counts."""
        return list(self._inner.counts())

    def select_action(self) -> int:
        """Select an arm according to the bandit exploration strategy."""
        return int(self._inner.select_action())

    def update(self, arm: int, reward: float) -> None:
        """Update posterior / empirical estimate for `arm` given observed `reward`."""
        self._inner.update(int(arm), float(reward))

    def predict(self, obs: Any = None, deterministic: bool = True) -> Union[int, List[int]]:
        """
        Return the greedy best arm (`deterministic=True`) or explore (`deterministic=False`).
        If a 2D batch of observations is provided (e.g. from `ochreml serve`), returns one arm per row.
        """
        if obs is not None:
            is_batch = False
            n_rows = 0
            if hasattr(obs, "ndim") and int(obs.ndim) == 2:
                is_batch = True
                n_rows = int(obs.shape[0])
            elif isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], (list, tuple)):
                is_batch = True
                n_rows = len(obs)
            if is_batch:
                if deterministic:
                    arm = int(self._inner.predict())
                    return [arm for _ in range(n_rows)]
                return [int(self._inner.select_action()) for _ in range(n_rows)]
        return int(self._inner.predict()) if deterministic else int(self._inner.select_action())

    def learn(self, env: Any, total_timesteps: int = 1000) -> float:
        """
        Train the bandit agent for `total_timesteps` pulls and return mean reward (*≧ω≦*).

        Uses the zero-GIL Rust fast-path when `env` is a built-in `ochreml.rl.BanditEnv`,
        and seamlessly falls back to a duck-typed Python step loop for custom environments.
        """
        steps = int(total_timesteps)
        if steps <= 0:
            return 0.0
        if isinstance(env, BanditEnv):
            return float(self._inner.fit_env(env._inner, steps)) / steps
        total_reward = 0.0
        for _ in range(steps):
            arm = self.select_action()
            res = env.step(arm)
            if isinstance(res, tuple):
                reward = float(res[1])
            else:
                reward = float(res)
            self.update(arm, reward)
            total_reward += reward
        return total_reward / steps

    def fit_env(self, env: Any, steps: int = 1000) -> float:
        """Alias for `learn(env, total_timesteps=steps)`."""
        return self.learn(env, total_timesteps=steps)

    def to_bytes(self) -> bytes:
        """Serialize agent state to compact `DIT\\x01` binary bytes."""
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save bandit agent to a `.dit` binary file (*≧ω≦*)."""
        save_dit_bytes(self.to_bytes(), path)


class EpsilonGreedy(_BaseBandit):
    """
    Epsilon-Greedy multi-armed bandit with exponential epsilon decay (`TAG 110`) (＾▽＾).

    Parameters
    ----------
    n_arms : int
        Number of discrete arms.
    epsilon : float, default=0.1
        Initial uniform exploration probability.
    epsilon_decay : float, default=1.0
        Multiplicative decay applied to `epsilon` after each update.
    min_epsilon : float, default=0.01
        Lower bound on `epsilon`.
    seed : int, default=42
        Deterministic Rust PRNG seed.
    """

    def __init__(
        self,
        n_arms: int,
        epsilon: float = 0.1,
        epsilon_decay: float = 1.0,
        min_epsilon: float = 0.01,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.EpsilonGreedy(
            n_arms=int(n_arms),
            epsilon=float(epsilon),
            epsilon_decay=float(epsilon_decay),
            min_epsilon=float(min_epsilon),
            seed=int(seed),
        )

    @property
    def epsilon(self) -> float:
        return float(self._inner.epsilon)

    @property
    def epsilon_decay(self) -> float:
        return float(self._inner.epsilon_decay)

    @property
    def min_epsilon(self) -> float:
        return float(self._inner.min_epsilon)

    @property
    def seed(self) -> int:
        return int(self._inner.seed)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: str = "cpu") -> "EpsilonGreedy":
        """Deserialize `EpsilonGreedy` from `DIT\\x01` bytes (`TAG 110`)."""
        del device
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.EpsilonGreedy.from_bytes(bytes(data))
        return obj


class UCB1(_BaseBandit):
    """
    Upper Confidence Bound (UCB1) multi-armed bandit (`TAG 111`) (＾▽＾).

    Parameters
    ----------
    n_arms : int
        Number of discrete arms.
    c : float, default=sqrt(2)
        Exploration confidence multiplier.
    """

    def __init__(self, n_arms: int, c: float = math.sqrt(2.0)) -> None:
        self._inner = _rl_ext.UCB1(n_arms=int(n_arms), c=float(c))

    @property
    def c(self) -> float:
        return float(self._inner.c)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: str = "cpu") -> "UCB1":
        """Deserialize `UCB1` from `DIT\\x01` bytes (`TAG 111`)."""
        del device
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.UCB1.from_bytes(bytes(data))
        return obj


class ThompsonSampling(_BaseBandit):
    """
    Bayesian Thompson Sampling multi-armed bandit (`TAG 112`) (*≧ω≦*).

    Supports `'bernoulli'` (exact Marsaglia-Tsang Beta posterior) and `'gaussian'`
    (conjugate Normal-Inverse-Gamma posterior).

    Parameters
    ----------
    n_arms : int
        Number of discrete arms.
    mode : {'bernoulli', 'gaussian'}, default='bernoulli'
        Posterior family.
    seed : int, default=42
        Deterministic Rust PRNG seed.
    """

    def __init__(self, n_arms: int, mode: str = "bernoulli", seed: int = 42) -> None:
        self._inner = _rl_ext.ThompsonSampling(
            n_arms=int(n_arms),
            mode=str(mode),
            seed=int(seed),
        )

    @property
    def mode(self) -> str:
        return str(self._inner.mode)

    @property
    def seed(self) -> int:
        return int(self._inner.seed)

    def alphas(self) -> List[float]:
        """Return Beta posterior alpha parameters (Bernoulli mode)."""
        return list(self._inner.alphas())

    def betas(self) -> List[float]:
        """Return Beta posterior beta parameters (Bernoulli mode)."""
        return list(self._inner.betas())

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: str = "cpu") -> "ThompsonSampling":
        """Deserialize `ThompsonSampling` from `DIT\\x01` bytes (`TAG 112`)."""
        del device
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.ThompsonSampling.from_bytes(bytes(data))
        return obj
