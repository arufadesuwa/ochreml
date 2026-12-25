"""
OchreML Reinforcement Learning (`ochreml.rl`) (＾▽＾)
Self-contained Rust environments, bandits, tabular TD control, zero-copy experience buffers,
Welford observation normalization, and deep RL agents with .dit binary persistence (*≧ω≦*).
"""

from .agents import A2C, DQN, PPO, REINFORCE, SAC, TD3, DoubleDQN, DuelingDQN, SpatialPPO
from .bandits import UCB1, EpsilonGreedy, ThompsonSampling
from .buffers import (
    ObsNormalizer,
    PrioritizedBatch,
    PrioritizedReplayBuffer,
    ReplayBatch,
    ReplayBuffer,
    RolloutBatch,
    RolloutBuffer,
)
from .envs import BanditEnv, BoxSpace, CartPole, DiscreteSpace, GridWorld, Pendulum
from .tabular import SARSA, ExpectedSARSA, QLearning

__all__ = [
    # Environments & spaces
    "BanditEnv",
    "GridWorld",
    "CartPole",
    "Pendulum",
    "DiscreteSpace",
    "BoxSpace",
    # Multi-armed bandits (TAG 110-112)
    "EpsilonGreedy",
    "UCB1",
    "ThompsonSampling",
    # Tabular RL (TAG 113-115)
    "QLearning",
    "SARSA",
    "ExpectedSARSA",
    # Experience buffers & observation normalization
    "ReplayBuffer",
    "PrioritizedReplayBuffer",
    "RolloutBuffer",
    "ReplayBatch",
    "PrioritizedBatch",
    "RolloutBatch",
    "ObsNormalizer",
    # Value-based deep RL (TAG 116-118)
    "DQN",
    "DoubleDQN",
    "DuelingDQN",
    # Policy gradient & actor-critic (TAG 119-124)
    "REINFORCE",
    "A2C",
    "PPO",
    "SpatialPPO",
    "SAC",
    "TD3",
]
