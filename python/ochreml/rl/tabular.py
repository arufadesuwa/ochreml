"""
OchreML Tabular Temporal-Difference Agents (TAG 113-115) (＾▽＾)
QLearning, SARSA, and ExpectedSARSA with zero-GIL GridWorld training and .dit persistence.
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

from .. import _ochreml
from .envs import GridWorld, env_reset, env_step, save_dit_bytes, to_float_list

_rl_ext = _ochreml.rl


def _resolve_state_index(obs: Any, n_states: int) -> int:
    """Resolve an integer state, 1-element vector `[s]`, or one-hot vector into a state index."""
    if isinstance(obs, (int, float)):
        return int(obs)
    vals = to_float_list(obs)
    if len(vals) == 1:
        return int(round(vals[0]))
    if len(vals) == n_states:
        return max(range(n_states), key=lambda i: vals[i])
    raise ValueError(
        f"Tabular state must be an integer, length-1 vector, or length-{n_states} one-hot vector ( >_< )"
    )


class _BaseTabular:
    """Shared Q-table lifecycle, prediction, and `.dit` persistence for tabular TD agents."""

    _inner: Any
    _is_sarsa: bool = False

    @property
    def n_states(self) -> int:
        return int(self._inner.n_states)

    @property
    def n_actions(self) -> int:
        return int(self._inner.n_actions)

    @property
    def obs_dim(self) -> int:
        return 1

    @property
    def act_dim(self) -> int:
        return int(self._inner.n_actions)

    @property
    def is_discrete(self) -> bool:
        return True

    @property
    def lr(self) -> float:
        return float(self._inner.lr)

    @property
    def gamma(self) -> float:
        return float(self._inner.gamma)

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

    @property
    def total_steps(self) -> int:
        return int(self._inner.total_steps)

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def device_(self) -> str:
        return "cpu"

    def q_values(self, state: Any) -> List[float]:
        """Return learned Q-values for `state`."""
        s = _resolve_state_index(state, self.n_states)
        return list(self._inner.q_values(s))

    def q_table(self) -> List[List[float]]:
        """Return full `[n_states, n_actions]` Q-table as a 2D list."""
        flat = list(self._inner.q_table())
        na = self.n_actions
        return [flat[i * na : (i + 1) * na] for i in range(self.n_states)]

    def select_action(self, state: Any, deterministic: bool = False) -> int:
        """Select epsilon-greedy action (or greedy when `deterministic=True`)."""
        s = _resolve_state_index(state, self.n_states)
        return int(self._inner.select_action(s, bool(deterministic)))

    def predict(self, obs: Any, deterministic: bool = True) -> Union[int, List[int]]:
        """
        Predict action for a single state or a 2D batch of states (compatible with `ochreml serve`).
        """
        is_batch = False
        rows: List[Any] = []
        if hasattr(obs, "ndim") and int(obs.ndim) == 2:
            is_batch = True
            rows = obs.tolist()
        elif isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], (list, tuple)):
            is_batch = True
            rows = list(obs)

        if is_batch:
            return [
                int(self._inner.predict(_resolve_state_index(r, self.n_states)))
                if deterministic
                else int(self._inner.select_action(_resolve_state_index(r, self.n_states), False))
                for r in rows
            ]

        s = _resolve_state_index(obs, self.n_states)
        return int(self._inner.predict(s)) if deterministic else int(self._inner.select_action(s, False))

    def decay_epsilon(self) -> None:
        """Apply one multiplicative epsilon decay step down to `min_epsilon`."""
        self._inner.decay_epsilon()

    def train_gridworld(self, env: GridWorld, episodes: int) -> List[float]:
        """Run zero-GIL Rust episode training directly on `ochreml.rl.GridWorld` (*≧ω≦*)."""
        if not isinstance(env, GridWorld):
            raise TypeError("train_gridworld() requires an ochreml.rl.GridWorld instance ( >_< )")
        return list(self._inner.train_gridworld(env._inner, int(episodes)))

    def learn(
        self,
        env: Any,
        total_timesteps: int = 10_000,
        episodes: Optional[int] = None,
    ) -> List[float]:
        """
        Train tabular TD agent and return completed episode returns (＾▽＾).

        Uses the zero-GIL Rust fast-path when `env` is `ochreml.rl.GridWorld`, and
        automatically falls back to a duck-typed Gymnasium/Gym loop for custom environments.
        """
        if isinstance(env, GridWorld):
            if episodes is not None:
                return list(self._inner.train_gridworld(env._inner, int(episodes)))
            return list(self._inner.learn_gridworld(env._inner, int(total_timesteps)))

        steps_budget = int(total_timesteps)
        ep_rewards: List[float] = []
        obs, _ = env_reset(env)
        state = _resolve_state_index(obs, self.n_states)
        ep_ret = 0.0

        if self._is_sarsa:
            action = self.select_action(state, deterministic=False)
            for _ in range(steps_budget):
                next_obs, reward, terminated, truncated, _ = env_step(env, action)
                next_state = _resolve_state_index(next_obs, self.n_states)
                next_action = self.select_action(next_state, deterministic=False)
                self._inner.update(state, action, reward, next_state, next_action, terminated)
                ep_ret += reward
                if terminated or truncated:
                    ep_rewards.append(ep_ret)
                    ep_ret = 0.0
                    self.decay_epsilon()
                    obs, _ = env_reset(env)
                    state = _resolve_state_index(obs, self.n_states)
                    action = self.select_action(state, deterministic=False)
                else:
                    state = next_state
                    action = next_action
        else:
            for _ in range(steps_budget):
                action = self.select_action(state, deterministic=False)
                next_obs, reward, terminated, truncated, _ = env_step(env, action)
                next_state = _resolve_state_index(next_obs, self.n_states)
                self._inner.update(state, action, reward, next_state, terminated)
                ep_ret += reward
                if terminated or truncated:
                    ep_rewards.append(ep_ret)
                    ep_ret = 0.0
                    self.decay_epsilon()
                    obs, _ = env_reset(env)
                    state = _resolve_state_index(obs, self.n_states)
                else:
                    state = next_state

        return ep_rewards

    def to_bytes(self) -> bytes:
        """Serialize Q-table and hyperparameters to `DIT\\x01` binary bytes."""
        return bytes(self._inner.to_bytes())

    def save(self, path: str) -> None:
        """Save tabular agent to a `.dit` binary file (*≧ω≦*)."""
        save_dit_bytes(self.to_bytes(), path)


class QLearning(_BaseTabular):
    """
    Off-policy Tabular Q-Learning agent (`TAG 113`) (＾▽＾).
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.QLearning(
            n_states=int(n_states),
            n_actions=int(n_actions),
            lr=float(lr),
            gamma=float(gamma),
            epsilon=float(epsilon),
            epsilon_decay=float(epsilon_decay),
            min_epsilon=float(min_epsilon),
            seed=int(seed),
        )

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """Apply one off-policy Q-Learning TD update and return the TD error."""
        return float(
            self._inner.update(int(state), int(action), float(reward), int(next_state), bool(done))
        )

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: str = "cpu") -> "QLearning":
        """Deserialize `QLearning` from `DIT\\x01` bytes (`TAG 113`)."""
        del device
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.QLearning.from_bytes(bytes(data))
        return obj


class SARSA(_BaseTabular):
    """
    On-policy Tabular SARSA agent (`TAG 114`) (＾▽＾).
    """

    _is_sarsa = True

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.SARSA(
            n_states=int(n_states),
            n_actions=int(n_actions),
            lr=float(lr),
            gamma=float(gamma),
            epsilon=float(epsilon),
            epsilon_decay=float(epsilon_decay),
            min_epsilon=float(min_epsilon),
            seed=int(seed),
        )

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int,
        done: bool,
    ) -> float:
        """Apply one on-policy SARSA TD update and return the TD error."""
        return float(
            self._inner.update(
                int(state),
                int(action),
                float(reward),
                int(next_state),
                int(next_action),
                bool(done),
            )
        )

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: str = "cpu") -> "SARSA":
        """Deserialize `SARSA` from `DIT\\x01` bytes (`TAG 114`)."""
        del device
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.SARSA.from_bytes(bytes(data))
        return obj


class ExpectedSARSA(_BaseTabular):
    """
    Expected SARSA tabular TD agent (`TAG 115`) (＾▽＾).
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        lr: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
        seed: int = 42,
    ) -> None:
        self._inner = _rl_ext.ExpectedSARSA(
            n_states=int(n_states),
            n_actions=int(n_actions),
            lr=float(lr),
            gamma=float(gamma),
            epsilon=float(epsilon),
            epsilon_decay=float(epsilon_decay),
            min_epsilon=float(min_epsilon),
            seed=int(seed),
        )

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """Apply one Expected SARSA TD update and return the TD error."""
        return float(
            self._inner.update(int(state), int(action), float(reward), int(next_state), bool(done))
        )

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: str = "cpu") -> "ExpectedSARSA":
        """Deserialize `ExpectedSARSA` from `DIT\\x01` bytes (`TAG 115`)."""
        del device
        obj = cls.__new__(cls)
        obj._inner = _rl_ext.ExpectedSARSA.from_bytes(bytes(data))
        return obj
