"""
Comprehensive End-to-End Tests for `ochreml.rl` (v0.3.8b1) (*≧ω≦*)
Covers lazy imports, Rust envs (single + vectorized), bandits (TAG 110-112), tabular RL (TAG 113-115),
buffers/normalizer, all 8 Deep RL agents (TAG 116-123), Gymnasium/Gym duck-typing, CLI ops, and MCP catalog.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest

import ochreml
from ochreml import _mcp, _ops, rl


# ============================================================================
# Duck-Typed Custom Environments (5-tuple Gymnasium & 4-tuple Legacy Gym)
# ============================================================================


class DuckGymnasiumDiscreteEnv:
    """Custom 5-tuple Gymnasium-style discrete environment (no gymnasium dependency)."""

    def __init__(self) -> None:
        self.pos = 0.0
        self.steps = 0

    def reset(self, seed=None):
        del seed
        self.pos = 0.0
        self.steps = 0
        return [self.pos, 0.0], {}

    def step(self, action: int) -> Tuple[List[float], float, bool, bool, dict]:
        self.steps += 1
        delta = 0.25 if int(action) == 1 else -0.25
        self.pos += delta
        terminated = abs(self.pos) >= 1.0
        truncated = self.steps >= 25
        reward = 1.0 if self.pos >= 1.0 else (-0.5 if self.pos <= -1.0 else -0.01)
        return [self.pos, float(self.steps) / 25.0], reward, terminated, truncated, {}


class DuckLegacyGymContinuousEnv:
    """Custom 4-tuple legacy Gym-style continuous environment."""

    def __init__(self) -> None:
        self.x = 0.5
        self.steps = 0

    def reset(self):
        self.x = 0.5
        self.steps = 0
        return [self.x, 0.0]

    def step(self, action: Any) -> Tuple[List[float], float, bool, dict]:
        self.steps += 1
        u = float(action[0]) if hasattr(action, "__len__") else float(action)
        u = max(-1.0, min(1.0, u))
        self.x = max(-2.0, min(2.0, self.x + 0.1 * u))
        reward = -(self.x * self.x) - 0.01 * (u * u)
        done = self.steps >= 20
        return [self.x, u], reward, done, {}


# ============================================================================
# 1. Version & PEP 562 Lazy Import Hygiene
# ============================================================================


def test_version_and_lazy_import_rl():
    assert isinstance(ochreml.__version__, str) and len(ochreml.__version__) > 0

    # Fresh `import ochreml` must NOT eagerly import ochreml.rl
    proc1 = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, ochreml; "
            "print(json.dumps(sorted(m for m in sys.modules if m == 'ochreml' or m.startswith('ochreml.'))))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded_bare = set(json.loads(proc1.stdout.strip()))
    assert "ochreml.rl" not in loaded_bare

    # `import ochreml.rl` must NOT eagerly load unrelated classical ML or internal CLI/MCP modules
    proc2 = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, ochreml.rl; "
            "print(json.dumps(sorted(m for m in sys.modules if m == 'ochreml' or m.startswith('ochreml.'))))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded_rl = set(json.loads(proc2.stdout.strip()))
    assert "ochreml.rl" in loaded_rl
    for forbidden in ("ochreml.ensemble", "ochreml.svm", "ochreml._ops", "ochreml._cli", "ochreml._mcp"):
        assert forbidden not in loaded_rl


# ============================================================================
# 2. Pure-Rust Environments (Single & Vectorized)
# ============================================================================


def test_builtin_envs_single_and_vectorized():
    # BanditEnv (Bernoulli & Gaussian)
    b_env = rl.BanditEnv(n_arms=4, reward_type="bernoulli", means=[0.1, 0.2, 0.85, 0.3], num_envs=4, seed=42)
    assert b_env.optimal_arm == 2
    obs, info = b_env.reset(seed=7)
    assert info["optimal_arm"] == 2
    _, rew, term, trunc, _ = b_env.step(2)
    assert rew in (0.0, 1.0)
    assert term is True and trunc is False
    b_obs = b_env.reset_batch(seed=7)
    assert len(b_obs) == 4
    b_rews = b_env.step_batch([0, 1, 2, 3])
    assert len(b_rews) == 4

    g_env = rl.BanditEnv(n_arms=3, reward_type="gaussian", means=[0.0, 2.5, -1.0], stds=[0.5, 0.5, 0.5], seed=11)
    assert g_env.optimal_arm == 1
    _, g_rew, _, _, _ = g_env.step(1)
    assert isinstance(g_rew, float)

    # GridWorld
    gw = rl.GridWorld(rows=4, cols=4, start=0, goal=15, obstacles=[5, 6], num_envs=3, seed=42)
    state, gw_info = gw.reset(seed=1)
    assert state == 0 and gw_info["coords"] == (0, 0)
    ns, r, term, trunc, _ = gw.step(3)  # Right -> cell 1
    assert ns == 1 and term is False and trunc is False
    assert len(gw.state_to_one_hot(ns)) == 16
    gw_states = gw.reset_batch()
    assert len(gw_states) == 3
    s_b, r_b, t_b, tr_b = gw.step_batch([1, 3, 1])
    assert len(s_b) == len(r_b) == len(t_b) == len(tr_b) == 3

    # CartPole
    cp = rl.CartPole(max_steps=500, num_envs=4, seed=42)
    cp_obs, _ = cp.reset(seed=42)
    assert len(cp_obs) == 4
    n_obs, r, term, trunc, _ = cp.step(1)
    assert len(n_obs) == 4 and r == 1.0
    cp_batch = cp.reset_batch()
    assert len(cp_batch) == 4
    n_b, r_b, t_b, tr_b = cp.step_batch([0, 1, 0, 1])
    assert len(n_b) == len(r_b) == len(t_b) == len(tr_b) == 4

    # Pendulum
    pd = rl.Pendulum(max_steps=200, num_envs=4, seed=42)
    pd_obs, _ = pd.reset(seed=42)
    assert len(pd_obs) == 3
    n_obs, r, term, trunc, _ = pd.step([0.5])
    assert len(n_obs) == 3 and r <= 0.0 and term is False
    pd_batch = pd.reset_batch()
    assert len(pd_batch) == 4
    n_b, r_b, t_b, tr_b = pd.step_batch([[0.2], [-0.5], [1.0], [-1.5]])
    assert len(n_b) == len(r_b) == len(t_b) == len(tr_b) == 4


# ============================================================================
# 3. Multi-Armed Bandits (TAG 110-112)
# ============================================================================


def test_bandits_convergence_and_dit_roundtrip(tmp_path: Path):
    env = rl.BanditEnv(n_arms=4, reward_type="bernoulli", means=[0.1, 0.35, 0.85, 0.25], seed=42)

    agents = [
        ("eg.dit", 110, rl.EpsilonGreedy(n_arms=4, epsilon=0.3, epsilon_decay=0.995, min_epsilon=0.01, seed=42)),
        ("ucb.dit", 111, rl.UCB1(n_arms=4, c=1.41421356237)),
        ("ts.dit", 112, rl.ThompsonSampling(n_arms=4, mode="bernoulli", seed=42)),
    ]

    for fname, expected_tag, agent in agents:
        mean_r = agent.learn(env, total_timesteps=2_000)
        assert mean_r > 0.55
        assert agent.predict(None, deterministic=True) == 2
        assert agent.total_steps == 2_000

        path = tmp_path / fname
        ochreml.save(agent, str(path))
        insp = _ops.op_inspect_dit(str(path))
        assert insp["tag"] == expected_tag
        assert insp["category"] == "rl"
        assert _ops.op_verify_dit(str(path))["valid"] is True

        loaded = ochreml.load(str(path), device="cpu")
        assert loaded.predict(None, deterministic=True) == 2
        assert loaded.q_values() == pytest.approx(agent.q_values())

    # Gaussian ThompsonSampling smoke
    g_env = rl.BanditEnv(n_arms=3, reward_type="gaussian", means=[0.0, 3.0, -1.0], stds=[0.5, 0.5, 0.5], seed=9)
    ts_g = rl.ThompsonSampling(n_arms=3, mode="gaussian", seed=9)
    ts_g.learn(g_env, total_timesteps=500)
    assert ts_g.predict() == 1


# ============================================================================
# 4. Tabular RL (TAG 113-115)
# ============================================================================


def test_tabular_gridworld_convergence_and_dit_roundtrip(tmp_path: Path):
    gw = rl.GridWorld(
        rows=4,
        cols=4,
        start=0,
        goal=15,
        obstacles=[5, 6],
        step_penalty=-0.04,
        goal_reward=1.0,
        max_steps=50,
        seed=42,
    )

    agents = [
        ("q.dit", 113, rl.QLearning(16, 4, lr=0.15, gamma=0.99, epsilon=1.0, epsilon_decay=0.99, min_epsilon=0.05, seed=42)),
        ("sarsa.dit", 114, rl.SARSA(16, 4, lr=0.15, gamma=0.99, epsilon=1.0, epsilon_decay=0.99, min_epsilon=0.05, seed=42)),
        ("esarsa.dit", 115, rl.ExpectedSARSA(16, 4, lr=0.15, gamma=0.99, epsilon=1.0, epsilon_decay=0.99, min_epsilon=0.05, seed=42)),
    ]

    for fname, expected_tag, agent in agents:
        ep_rets = agent.learn(gw, total_timesteps=12_000)
        assert len(ep_rets) > 20

        # Greedy rollout must reach goal (15) cleanly
        obs, _ = gw.reset(seed=7)
        reached_goal = False
        for _ in range(20):
            act = agent.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = gw.step(act)
            if term:
                reached_goal = True
                break
            if trunc:
                break
        assert reached_goal, f"{type(agent).__name__} failed to reach GridWorld goal"

        path = tmp_path / fname
        agent.save(str(path))
        insp = _ops.op_inspect_dit(str(path))
        assert insp["tag"] == expected_tag
        assert insp["category"] == "rl"
        assert insp["metadata"]["n_states"] == 16
        assert insp["metadata"]["n_actions"] == 4

        loaded = ochreml.load(str(path), device="cpu")
        assert loaded.predict(0, deterministic=True) == agent.predict(0, deterministic=True)
        assert loaded.q_values(0) == pytest.approx(agent.q_values(0))
        assert len(loaded.q_table()) == 16


# ============================================================================
# 5. Buffers & ObsNormalizer
# ============================================================================


def test_buffers_gae_and_obs_normalizer():
    # ReplayBuffer
    rb = rl.ReplayBuffer(capacity=10, obs_dim=4, act_dim=1, is_discrete=True, seed=42)
    for i in range(12):
        rb.push([float(i)] * 4, i % 2, 1.0, [float(i + 1)] * 4, i % 4 == 3)
    assert len(rb) == 10
    batch = rb.sample(4)
    assert batch.batch_size == 4
    assert len(batch.obs) == 4

    # PrioritizedReplayBuffer
    per = rl.PrioritizedReplayBuffer(capacity=16, obs_dim=4, act_dim=1, alpha=0.6, beta=0.4, beta_increment=1e-3, seed=42)
    for i in range(8):
        per.push([float(i)] * 4, i % 2, 0.5, [float(i + 1)] * 4, False)
    pb = per.sample(4)
    assert pb.batch_size == 4
    assert len(pb.indices) == 4
    per.update_priorities(pb.indices, [0.1, 2.0, 0.5, 1.5])
    assert per.max_priority >= 2.0

    # RolloutBuffer + GAE
    ro = rl.RolloutBuffer(capacity=8, obs_dim=4, act_dim=1, seed=42)
    for i in range(6):
        ro.push([0.1 * i] * 4, i % 2, reward=1.0, done=(i == 5), value=0.5, log_prob=-0.69)
    ro.compute_returns_and_advantages(last_value=0.0, last_done=True, gamma=0.99, gae_lambda=0.95, normalize_advantages=True)
    mbs = ro.minibatches(batch_size=3)
    assert len(mbs) == 2
    assert sum(mb.batch_size for mb in mbs) == 6

    # ObsNormalizer
    norm = rl.ObsNormalizer(obs_dim=3, clip_obs=5.0, eps=1e-8)
    for row in ([1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]):
        norm.update(row)
    assert norm.count == 3
    assert norm.mean == pytest.approx([3.0, 4.0, 5.0], abs=1e-6)
    scaled = norm.normalize([3.0, 4.0, 5.0])
    assert list(scaled) == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)


# ============================================================================
# 6. All 8 Deep RL Agents (TAG 116-123) + .dit Roundtrip + Duck-Typed Envs
# ============================================================================


def test_dqn_family_cartpole_and_dit_roundtrip(tmp_path: Path):
    cp = rl.CartPole(seed=42)
    obs_probe = [0.02, -0.1, 0.03, 0.2]

    configs = [
        ("dqn.dit", 116, rl.DQN(obs_dim=4, act_dim=2, hidden_sizes=[32, 32], lr=1e-3, buffer_size=500, batch_size=32, learning_starts=32, epsilon_start=1.0, epsilon_end=0.05, normalize_obs=True, seed=42, device="cpu")),
        ("ddqn.dit", 117, rl.DoubleDQN(obs_dim=4, act_dim=2, hidden_sizes=[32, 32], lr=1e-3, buffer_size=500, batch_size=32, learning_starts=32, tau=0.05, normalize_obs=True, seed=42, device="cpu")),
        ("dueling.dit", 118, rl.DuelingDQN(obs_dim=4, act_dim=2, hidden_sizes=[32, 32], lr=1e-3, buffer_size=500, batch_size=32, learning_starts=32, prioritized=True, normalize_obs=True, seed=42, device="cpu")),
    ]

    for fname, expected_tag, agent in configs:
        agent.learn(cp, total_timesteps=200)
        assert agent.total_steps >= 200
        q_before = agent.q_values(obs_probe)
        act_before = agent.predict(obs_probe, deterministic=True)
        assert act_before in (0, 1)

        path = tmp_path / fname
        agent.save(str(path))
        insp = _ops.op_inspect_dit(str(path))
        assert insp["tag"] == expected_tag
        assert insp["category"] == "rl"
        assert insp["metadata"]["normalize_obs"] is True

        reloaded = ochreml.load(str(path), device="cpu")
        assert reloaded.q_values(obs_probe) == pytest.approx(q_before, abs=1e-5)
        assert reloaded.predict(obs_probe, deterministic=True) == act_before

        # Serve-style 2D batch prediction
        batch_preds = _ops._predict_model(reloaded, [obs_probe, [0.0, 0.0, 0.0, 0.0]])
        assert len(batch_preds) == 2
        assert batch_preds[0] == float(act_before)


def test_policy_gradient_discrete_and_continuous_with_dit(tmp_path: Path):
    cp = rl.CartPole(seed=42)
    pd = rl.Pendulum(seed=42)
    cp_probe = [0.01, -0.05, 0.02, 0.1]
    pd_probe = [0.85, 0.52, -0.30]

    # Discrete REINFORCE, A2C, PPO
    disc_agents = [
        ("reinforce_d.dit", 119, rl.REINFORCE(4, 2, is_discrete=True, hidden_sizes=[32, 32], normalize_obs=True, seed=42, device="cpu")),
        ("a2c_d.dit", 120, rl.A2C(4, 2, is_discrete=True, hidden_sizes=[32, 32], n_steps=32, normalize_obs=True, seed=42, device="cpu")),
        ("ppo_d.dit", 121, rl.PPO(4, 2, is_discrete=True, hidden_sizes=[32, 32], n_steps=64, batch_size=32, n_epochs=2, normalize_obs=True, seed=42, device="cpu")),
    ]
    for fname, expected_tag, agent in disc_agents:
        agent.learn(cp, total_timesteps=160)
        act_before = agent.predict(cp_probe, deterministic=True)
        assert act_before in (0, 1)

        path = tmp_path / fname
        ochreml.save(agent, str(path))
        insp = _ops.op_inspect_dit(str(path))
        assert insp["tag"] == expected_tag
        assert insp["category"] == "rl"
        assert insp["metadata"]["is_discrete"] is True

        reloaded = ochreml.load(str(path), device="cpu")
        assert reloaded.predict(cp_probe, deterministic=True) == act_before

    # Continuous REINFORCE, A2C, PPO
    cont_agents = [
        ("reinforce_c.dit", 119, rl.REINFORCE(3, 1, is_discrete=False, action_low=[-2.0], action_high=[2.0], hidden_sizes=[32, 32], normalize_obs=True, seed=42, device="cpu")),
        ("a2c_c.dit", 120, rl.A2C(3, 1, is_discrete=False, action_low=[-2.0], action_high=[2.0], hidden_sizes=[32, 32], n_steps=32, normalize_obs=True, seed=42, device="cpu")),
        ("ppo_c.dit", 121, rl.PPO(3, 1, is_discrete=False, action_low=[-2.0], action_high=[2.0], hidden_sizes=[32, 32], n_steps=64, batch_size=32, n_epochs=2, normalize_obs=True, seed=42, device="cpu")),
    ]
    for fname, expected_tag, agent in cont_agents:
        agent.learn(pd, total_timesteps=160)
        act_before = list(agent.predict(pd_probe, deterministic=True))
        assert len(act_before) == 1
        assert -2.0 <= act_before[0] <= 2.0

        path = tmp_path / fname
        agent.save(str(path))
        insp = _ops.op_inspect_dit(str(path))
        assert insp["tag"] == expected_tag
        assert insp["category"] == "rl"
        assert insp["metadata"]["is_discrete"] is False
        assert insp["metadata"]["normalize_obs"] is True

        reloaded = ochreml.load(str(path), device="cpu")
        assert list(reloaded.predict(pd_probe, deterministic=True)) == pytest.approx(act_before, abs=1e-5)

        # Serve-style 2D batch prediction
        preds = _ops._predict_model(reloaded, [pd_probe, [1.0, 0.0, 0.0]])
        assert len(preds) == 2
        assert preds[0] == pytest.approx(act_before[0], abs=1e-5)


def test_sac_and_td3_pendulum_bounds_and_dit_roundtrip(tmp_path: Path):
    pd = rl.Pendulum(seed=42)
    pd_probe = [0.85, 0.52, -0.30]

    # Test doc aliases: lr=, auto_entropy=, target_noise=
    sac = rl.SAC(
        obs_dim=3,
        act_dim=1,
        action_low=[-2.0],
        action_high=[2.0],
        hidden_sizes=[32, 32],
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        buffer_size=1000,
        batch_size=32,
        learning_starts=40,
        auto_entropy=True,
        normalize_obs=True,
        seed=42,
        device="cpu",
    )
    sac.learn(pd, total_timesteps=120)
    sac_act = list(sac.predict(pd_probe, deterministic=True))
    assert len(sac_act) == 1 and -2.0 <= sac_act[0] <= 2.0

    sac_path = tmp_path / "sac.dit"
    sac.save(str(sac_path))
    sac_insp = _ops.op_inspect_dit(str(sac_path))
    assert sac_insp["tag"] == 122
    assert sac_insp["category"] == "rl"
    sac_loaded = ochreml.load(str(sac_path), device="cpu")
    assert list(sac_loaded.predict(pd_probe, deterministic=True)) == pytest.approx(sac_act, abs=1e-5)

    td3 = rl.TD3(
        obs_dim=3,
        act_dim=1,
        action_low=[-2.0],
        action_high=[2.0],
        hidden_sizes=[32, 32],
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        policy_delay=2,
        target_noise=0.2,
        noise_clip=0.5,
        buffer_size=1000,
        batch_size=32,
        learning_starts=40,
        normalize_obs=True,
        seed=42,
        device="cpu",
    )
    td3.learn(pd, total_timesteps=120)
    td3_act = list(td3.predict(pd_probe, deterministic=True))
    assert len(td3_act) == 1 and -2.0 <= td3_act[0] <= 2.0

    td3_path = tmp_path / "td3.dit"
    td3.save(str(td3_path))
    td3_insp = _ops.op_inspect_dit(str(td3_path))
    assert td3_insp["tag"] == 123
    assert td3_insp["category"] == "rl"
    td3_loaded = ochreml.load(str(td3_path), device="cpu")
    assert list(td3_loaded.predict(pd_probe, deterministic=True)) == pytest.approx(td3_act, abs=1e-5)


def test_duck_typed_gymnasium_and_legacy_gym_envs():
    # 5-tuple Gymnasium-style discrete env with DQN and PPO
    gym5 = DuckGymnasiumDiscreteEnv()
    dqn = rl.DQN(obs_dim=2, act_dim=2, hidden_sizes=[16, 16], buffer_size=200, batch_size=16, learning_starts=20, seed=42, device="cpu")
    dqn.learn(gym5, total_timesteps=80)
    assert dqn.predict([0.25, 0.1], deterministic=True) in (0, 1)

    ppo = rl.PPO(obs_dim=2, act_dim=2, is_discrete=True, hidden_sizes=[16, 16], n_steps=32, batch_size=16, n_epochs=2, seed=42, device="cpu")
    ppo.learn(gym5, total_timesteps=80)
    assert ppo.predict([0.25, 0.1], deterministic=True) in (0, 1)

    # 4-tuple legacy Gym-style continuous env with SAC
    gym4 = DuckLegacyGymContinuousEnv()
    sac = rl.SAC(
        obs_dim=2,
        act_dim=1,
        action_low=[-1.0],
        action_high=[1.0],
        hidden_sizes=[16, 16],
        buffer_size=200,
        batch_size=16,
        learning_starts=20,
        seed=42,
        device="cpu",
    )
    sac.learn(gym4, total_timesteps=80)
    act = list(sac.predict([0.5, 0.0], deterministic=True))
    assert len(act) == 1 and -1.0 <= act[0] <= 1.0


# ============================================================================
# 7. Catalog & MCP Resource Integration
# ============================================================================


def test_catalog_and_mcp_rl_resources(tmp_path: Path):
    cat = _ops.op_catalog()
    assert "rl" in cat
    rl_cat = cat["rl"]
    assert {e["name"] for e in rl_cat["envs"]} == {"BanditEnv", "GridWorld", "CartPole", "Pendulum"}
    assert {b["name"] for b in rl_cat["bandits"]} == {"EpsilonGreedy", "UCB1", "ThompsonSampling"}
    assert {t["name"] for t in rl_cat["tabular"]} == {"QLearning", "SARSA", "ExpectedSARSA"}
    assert {b["name"] for b in rl_cat["buffers"]} == {
        "ReplayBuffer",
        "PrioritizedReplayBuffer",
        "RolloutBuffer",
        "ObsNormalizer",
    }
    assert {a["name"] for a in rl_cat["deep_rl"]} == {
        "DQN",
        "DoubleDQN",
        "DuelingDQN",
        "REINFORCE",
        "A2C",
        "PPO",
        "SAC",
        "TD3",
    }

    server = _mcp.OchreMCPServer(root_dir=str(tmp_path))
    resp_full = server.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "ochreml://catalog"}}
    )
    assert resp_full is not None
    full_payload = json.loads(resp_full["result"]["contents"][0]["text"])
    assert "rl" in full_payload and "estimators" in full_payload and "nn" in full_payload

    resp_rl = server.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "ochreml://catalog/rl"}}
    )
    assert resp_rl is not None
    rl_payload = json.loads(resp_rl["result"]["contents"][0]["text"])
    assert "deep_rl" in rl_payload["rl"]
