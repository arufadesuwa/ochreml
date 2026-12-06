"""
OchreML Pure-Rust Reinforcement Learning Environments & Gymnasium Interop (＾▽＾)
Provides BanditEnv, GridWorld, CartPole, and Pendulum with zero external dependencies (*≧ω≦*).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:
    _np = None

import ochreml
from .. import _ochreml

_rl_ext = _ochreml.rl


def _as_f32_array(values: Sequence[float], shape: Optional[Tuple[int, ...]] = None) -> Any:
    """Return a float32 NumPy array when NumPy is available, otherwise a nested Python list."""
    if _np is not None:
        arr = _np.asarray(values, dtype=_np.float32)
        return arr.reshape(shape) if shape is not None else arr
    flat = [float(v) for v in values]
    if shape is None or len(shape) <= 1:
        return flat
    rows, cols = shape
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def _as_f64_array(values: Sequence[float]) -> Any:
    if _np is not None:
        return _np.asarray(values, dtype=_np.float64)
    return [float(v) for v in values]


def _as_bool_array(values: Sequence[bool]) -> Any:
    if _np is not None:
        return _np.asarray(values, dtype=bool)
    return [bool(v) for v in values]


def _as_int_array(values: Sequence[int]) -> Any:
    if _np is not None:
        return _np.asarray(values, dtype=_np.int64)
    return [int(v) for v in values]


def to_float_list(value: Any) -> List[float]:
    """Convert scalar, sequence, or NumPy array into a flat Python list of floats."""
    if isinstance(value, (int, float)):
        return [float(value)]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [float(value)]
    out: List[float] = []
    for item in value:
        if isinstance(item, (list, tuple)):
            out.extend(to_float_list(item))
        else:
            out.append(float(item))
    return out


def to_batch_obs(obs: Any, obs_dim: int) -> Tuple[List[float], int, bool]:
    """
    Normalize 1D single observation `(obs_dim,)` or 2D batch `(batch, obs_dim)`
    into `(flat_floats, batch_size, is_single)`.
    """
    if isinstance(obs, (int, float)):
        if obs_dim == 1:
            return [float(obs)], 1, True
        raise ValueError(
            f"Scalar observation received, expected vector of length obs_dim={obs_dim} ( >_< )"
        )

    if hasattr(obs, "ndim") and hasattr(obs, "tolist"):
        ndim = int(obs.ndim)
        if ndim == 1:
            vals = [float(v) for v in obs.tolist()]
            if len(vals) != obs_dim:
                raise ValueError(
                    f"Observation length {len(vals)} does not match obs_dim={obs_dim} ( >_< )"
                )
            return vals, 1, True
        if ndim == 2:
            rows = obs.tolist()
            batch = len(rows)
            if batch == 0:
                raise ValueError("Observation batch cannot be empty ( >_< )")
            flat: List[float] = []
            for idx, row in enumerate(rows):
                if len(row) != obs_dim:
                    raise ValueError(
                        f"Row {idx} length {len(row)} does not match obs_dim={obs_dim} ( >_< )"
                    )
                flat.extend(float(v) for v in row)
            return flat, batch, False
        raise ValueError(f"Expected 1D or 2D observation array, got {ndim}D ( >_< )")

    if isinstance(obs, (list, tuple)):
        if not obs:
            raise ValueError("Observation cannot be empty ( >_< )")
        first = obs[0]
        if isinstance(first, (list, tuple)) or hasattr(first, "tolist"):
            batch = len(obs)
            flat = []
            for idx, row in enumerate(obs):
                row_vals = to_float_list(row)
                if len(row_vals) != obs_dim:
                    raise ValueError(
                        f"Row {idx} length {len(row_vals)} does not match obs_dim={obs_dim} ( >_< )"
                    )
                flat.extend(row_vals)
            return flat, batch, False
        vals = [float(v) for v in obs]
        if len(vals) != obs_dim:
            raise ValueError(
                f"Observation length {len(vals)} does not match obs_dim={obs_dim} ( >_< )"
            )
        return vals, 1, True

    raise TypeError(f"Unsupported observation type {type(obs).__name__} ( >_< )")


def env_reset(env: Any, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
    """Duck-typed reset supporting both Gymnasium `(obs, info)` and legacy Gym `obs`."""
    try:
        res = env.reset(seed=seed) if seed is not None else env.reset()
    except TypeError:
        res = env.reset()
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
        return res[0], res[1]
    return res, {}


def env_step(env: Any, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
    """
    Duck-typed step supporting both Gymnasium 5-tuple
    `(obs, reward, terminated, truncated, info)` and legacy Gym 4-tuple
    `(obs, reward, done, info)`.
    """
    res = env.step(action)
    if not isinstance(res, tuple):
        raise ValueError(
            f"Environment step() must return a 4-tuple or 5-tuple, got {type(res).__name__} ( >_< )"
        )
    if len(res) == 5:
        obs, reward, terminated, truncated, info = res
        return obs, float(reward), bool(terminated), bool(truncated), info if isinstance(info, dict) else {}
    if len(res) == 4:
        obs, reward, done, info = res
        return obs, float(reward), bool(done), False, info if isinstance(info, dict) else {}
    raise ValueError(
        f"Environment step() returned {len(res)}-tuple; expected 4-tuple (Gym) or 5-tuple (Gymnasium) ( >_< )"
    )


def save_dit_bytes(data: bytes, path: str) -> None:
    """Validate `.dit` extension and write binary model bytes cleanly (＾▽＾)."""
    path_str = ochreml._validate_dit_path(path)
    p = Path(path_str)
    if p.parent and str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


class DiscreteSpace:
    """Lightweight Gymnasium-compatible discrete action/observation space descriptor (o´∀｀o)."""

    def __init__(self, n: int) -> None:
        self.n = int(n)
        self.shape: Tuple[int, ...] = ()
        self.dtype = "int64"

    def sample(self, seed: Optional[int] = None) -> int:
        rng = random.Random(seed)
        return rng.randrange(self.n)

    def contains(self, x: Any) -> bool:
        return isinstance(x, int) and 0 <= x < self.n

    def __repr__(self) -> str:
        return f"DiscreteSpace(n={self.n})"


class BoxSpace:
    """Lightweight Gymnasium-compatible continuous box space descriptor (o´∀｀o)."""

    def __init__(self, low: Sequence[float], high: Sequence[float], shape: Tuple[int, ...]) -> None:
        self.low = _as_f32_array(low)
        self.high = _as_f32_array(high)
        self.shape = tuple(shape)
        self.dtype = "float32"

    def sample(self, seed: Optional[int] = None) -> Any:
        rng = random.Random(seed)
        low_list = to_float_list(self.low)
        high_list = to_float_list(self.high)
        vals = []
        for lo, hi in zip(low_list, high_list):
            if math.isfinite(lo) and math.isfinite(hi):
                vals.append(rng.uniform(lo, hi))
            else:
                vals.append(rng.gauss(0.0, 1.0))
        return _as_f32_array(vals, self.shape)

    def __repr__(self) -> str:
        return f"BoxSpace(shape={self.shape}, dtype='{self.dtype}')"


class BanditEnv:
    """
    Pure-Rust multi-armed bandit environment supporting Bernoulli & Gaussian rewards (＾▽＾).

    Parameters
    ----------
    n_arms : int, default=4
        Number of discrete arms.
    reward_type : {'bernoulli', 'gaussian'}, default='bernoulli'
        Reward distribution family.
    means : sequence of float, optional
        Per-arm expected rewards. Defaults to evenly spaced values in `(0, 1)`.
    stds : sequence of float, optional
        Per-arm standard deviations (used for Gaussian bandits; defaults to `1.0`).
    num_envs : int, default=1
        Number of parallel bandit instances for `reset_batch()` / `step_batch()`.
    seed : int, default=42
        Deterministic Rust PRNG seed.
    """

    def __init__(
        self,
        n_arms: int = 4,
        reward_type: str = "bernoulli",
        means: Optional[Sequence[float]] = None,
        stds: Optional[Sequence[float]] = None,
        num_envs: int = 1,
        seed: int = 42,
    ) -> None:
        means_list = [float(v) for v in means] if means is not None else None
        stds_list = [float(v) for v in stds] if stds is not None else None
        self._inner = _rl_ext.BanditEnv(
            n_arms=int(n_arms),
            reward_type=str(reward_type),
            means=means_list,
            stds=stds_list,
            num_envs=int(num_envs),
            seed=int(seed),
        )
        self.observation_space = BoxSpace([0.0], [0.0], (1,))
        self.action_space = DiscreteSpace(self._inner.n_arms)

    @property
    def n_arms(self) -> int:
        return int(self._inner.n_arms)

    @property
    def reward_type(self) -> str:
        return str(self._inner.reward_type)

    @property
    def means(self) -> List[float]:
        return list(self._inner.means)

    @property
    def stds(self) -> List[float]:
        return list(self._inner.stds)

    @property
    def num_envs(self) -> int:
        return int(self._inner.num_envs)

    @property
    def seed(self) -> int:
        return int(self._inner.seed)

    @property
    def optimal_arm(self) -> int:
        return int(self._inner.optimal_arm)

    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        """Reset bandit state and return `(obs, info)` (Gymnasium-compatible)."""
        obs = self._inner.reset(None if seed is None else int(seed))
        return _as_f32_array(obs), {"optimal_arm": self.optimal_arm}

    def reset_batch(self, seed: Optional[int] = None) -> Any:
        """Reset all `num_envs` parallel bandit environments."""
        obs = self._inner.reset_batch(None if seed is None else int(seed))
        return _as_f32_array(obs, (self.num_envs, 1))

    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Pull `action` arm and return `(obs, reward, terminated=True, truncated=False, info)`."""
        arm = int(action)
        reward = float(self._inner.step(arm))
        return _as_f32_array([0.0]), reward, True, False, {"optimal_arm": self.optimal_arm}

    def step_batch(self, actions: Sequence[int]) -> Any:
        """Pull one arm per parallel environment and return batch rewards."""
        arms = [int(a) for a in (actions.tolist() if hasattr(actions, "tolist") else actions)]
        rewards = self._inner.step_batch(arms)
        return _as_f64_array(rewards)

    def close(self) -> None:
        """No-op Gymnasium lifecycle hook."""


class GridWorld:
    """
    Pure-Rust 2D GridWorld discrete MDP environment (＾▽＾).

    Actions: `0=Up`, `1=Down`, `2=Left`, `3=Right`.
    """

    def __init__(
        self,
        rows: int = 5,
        cols: int = 5,
        start: int = 0,
        goal: Optional[int] = None,
        obstacles: Optional[Sequence[int]] = None,
        step_penalty: float = -0.04,
        goal_reward: float = 1.0,
        max_steps: int = 100,
        num_envs: int = 1,
        seed: int = 42,
    ) -> None:
        obs_list = [int(x) for x in obstacles] if obstacles is not None else None
        self._inner = _rl_ext.GridWorld(
            rows=int(rows),
            cols=int(cols),
            start=int(start),
            goal=None if goal is None else int(goal),
            obstacles=obs_list,
            step_penalty=float(step_penalty),
            goal_reward=float(goal_reward),
            max_steps=int(max_steps),
            num_envs=int(num_envs),
            seed=int(seed),
        )
        self.observation_space = DiscreteSpace(self._inner.n_states)
        self.action_space = DiscreteSpace(self._inner.n_actions)

    @property
    def rows(self) -> int:
        return int(self._inner.rows)

    @property
    def cols(self) -> int:
        return int(self._inner.cols)

    @property
    def n_states(self) -> int:
        return int(self._inner.n_states)

    @property
    def n_actions(self) -> int:
        return int(self._inner.n_actions)

    @property
    def start(self) -> int:
        return int(self._inner.start)

    @property
    def goal(self) -> int:
        return int(self._inner.goal)

    @property
    def obstacles(self) -> List[int]:
        return list(self._inner.obstacles)

    @property
    def step_penalty(self) -> float:
        return float(self._inner.step_penalty)

    @property
    def goal_reward(self) -> float:
        return float(self._inner.goal_reward)

    @property
    def max_steps(self) -> int:
        return int(self._inner.max_steps)

    @property
    def num_envs(self) -> int:
        return int(self._inner.num_envs)

    @property
    def seed(self) -> int:
        return int(self._inner.seed)

    @property
    def state(self) -> int:
        return int(self._inner.state)

    def state_to_coords(self, state: int) -> Tuple[int, int]:
        return tuple(self._inner.state_to_coords(int(state)))

    def state_to_one_hot(self, state: int) -> Any:
        return _as_f32_array(self._inner.state_to_one_hot(int(state)))

    def reset(self, seed: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        """Reset GridWorld to `start` and return `(state, info)`."""
        state = int(self._inner.reset(None if seed is None else int(seed)))
        return state, {"coords": self.state_to_coords(state)}

    def reset_batch(self, seed: Optional[int] = None) -> Any:
        """Reset all `num_envs` parallel GridWorld instances."""
        states = self._inner.reset_batch(None if seed is None else int(seed))
        return _as_int_array(states)

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """Step GridWorld by one discrete action and return `(state, reward, terminated, truncated, info)`."""
        state, reward, terminated, truncated = self._inner.step(int(action))
        return int(state), float(reward), bool(terminated), bool(truncated), {
            "coords": self.state_to_coords(state)
        }

    def step_batch(self, actions: Sequence[int]) -> Tuple[Any, Any, Any, Any]:
        """Step all `num_envs` parallel GridWorld instances with auto-reset on done."""
        acts = [int(a) for a in (actions.tolist() if hasattr(actions, "tolist") else actions)]
        states, rewards, terminateds, truncateds = self._inner.step_batch(acts)
        return (
            _as_int_array(states),
            _as_f64_array(rewards),
            _as_bool_array(terminateds),
            _as_bool_array(truncateds),
        )

    def close(self) -> None:
        """No-op Gymnasium lifecycle hook."""


class CartPole:
    """
    Pure-Rust CartPole-v1 continuous-state, 2-action control environment (＾▽＾).

    Observation: `[x, x_dot, theta, theta_dot]` (`obs_dim = 4`).
    Actions: `0` (push left) or `1` (push right).
    """

    def __init__(self, max_steps: int = 500, num_envs: int = 1, seed: int = 42) -> None:
        self._inner = _rl_ext.CartPole(
            max_steps=int(max_steps),
            num_envs=int(num_envs),
            seed=int(seed),
        )
        theta_lim = 24.0 * math.pi / 180.0
        self.observation_space = BoxSpace(
            [-4.8, -math.inf, -theta_lim, -math.inf],
            [4.8, math.inf, theta_lim, math.inf],
            (4,),
        )
        self.action_space = DiscreteSpace(2)

    @property
    def obs_dim(self) -> int:
        return 4

    @property
    def act_dim(self) -> int:
        return 2

    @property
    def max_steps(self) -> int:
        return int(self._inner.max_steps)

    @property
    def num_envs(self) -> int:
        return int(self._inner.num_envs)

    @property
    def seed(self) -> int:
        return int(self._inner.seed)

    @property
    def state(self) -> List[float]:
        return list(self._inner.state)

    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        """Reset CartPole to a small random upright perturbation and return `(obs, info)`."""
        obs = self._inner.reset(None if seed is None else int(seed))
        return _as_f32_array(obs), {}

    def reset_batch(self, seed: Optional[int] = None) -> Any:
        """Reset all `num_envs` parallel CartPole instances, returning shape `(num_envs, 4)`."""
        obs = self._inner.reset_batch(None if seed is None else int(seed))
        return _as_f32_array(obs, (self.num_envs, 4))

    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Step CartPole physics and return `(obs, reward, terminated, truncated, info)`."""
        obs, reward, terminated, truncated = self._inner.step(int(action))
        return _as_f32_array(obs), float(reward), bool(terminated), bool(truncated), {}

    def step_batch(self, actions: Sequence[int]) -> Tuple[Any, Any, Any, Any]:
        """Step all `num_envs` parallel CartPole instances with auto-reset on done."""
        acts = [int(a) for a in (actions.tolist() if hasattr(actions, "tolist") else actions)]
        obs, rewards, terminateds, truncateds = self._inner.step_batch(acts)
        return (
            _as_f32_array(obs, (self.num_envs, 4)),
            _as_f64_array(rewards),
            _as_bool_array(terminateds),
            _as_bool_array(truncateds),
        )

    def close(self) -> None:
        """No-op Gymnasium lifecycle hook."""


class Pendulum:
    """
    Pure-Rust Pendulum-v1 continuous-control swing-up environment (＾▽＾).

    Observation: `[cos(theta), sin(theta), theta_dot]` (`obs_dim = 3`).
    Action: 1D continuous torque clipped to `[-2.0, 2.0]`.
    """

    def __init__(self, max_steps: int = 200, num_envs: int = 1, seed: int = 42) -> None:
        self._inner = _rl_ext.Pendulum(
            max_steps=int(max_steps),
            num_envs=int(num_envs),
            seed=int(seed),
        )
        self.observation_space = BoxSpace([-1.0, -1.0, -8.0], [1.0, 1.0, 8.0], (3,))
        self.action_space = BoxSpace([-2.0], [2.0], (1,))

    @property
    def obs_dim(self) -> int:
        return 3

    @property
    def act_dim(self) -> int:
        return 1

    @property
    def max_steps(self) -> int:
        return int(self._inner.max_steps)

    @property
    def num_envs(self) -> int:
        return int(self._inner.num_envs)

    @property
    def seed(self) -> int:
        return int(self._inner.seed)

    @property
    def state(self) -> List[float]:
        return list(self._inner.state)

    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        """Reset Pendulum angle/velocity and return `(obs, info)`."""
        obs = self._inner.reset(None if seed is None else int(seed))
        return _as_f32_array(obs), {}

    def reset_batch(self, seed: Optional[int] = None) -> Any:
        """Reset all `num_envs` parallel Pendulum instances, returning shape `(num_envs, 3)`."""
        obs = self._inner.reset_batch(None if seed is None else int(seed))
        return _as_f32_array(obs, (self.num_envs, 3))

    def step(self, action: Union[float, Sequence[float], Any]) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Step Pendulum torque dynamics and return `(obs, reward, terminated, truncated, info)`."""
        act_vec = to_float_list(action)
        obs, reward, terminated, truncated = self._inner.step(act_vec)
        return _as_f32_array(obs), float(reward), bool(terminated), bool(truncated), {}

    def step_batch(self, actions: Any) -> Tuple[Any, Any, Any, Any]:
        """Step all `num_envs` parallel Pendulum instances with auto-reset on done."""
        act_flat = to_float_list(actions)
        obs, rewards, terminateds, truncateds = self._inner.step_batch(act_flat)
        return (
            _as_f32_array(obs, (self.num_envs, 3)),
            _as_f64_array(rewards),
            _as_bool_array(terminateds),
            _as_bool_array(truncateds),
        )

    def close(self) -> None:
        """No-op Gymnasium lifecycle hook."""
