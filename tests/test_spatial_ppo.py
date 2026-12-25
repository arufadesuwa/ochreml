"""Tests for OchreML pure-Rust SpatialPPO (TAG 124) (＾▽＾)."""

from pathlib import Path
import numpy as np
import pytest

import ochreml
import ochreml.rl as rl


def test_spatial_ppo_act_update_state_dict_and_dit(tmp_path: Path) -> None:
    agent = rl.SpatialPPO(
        in_channels=4,
        grid_size=8,
        scalar_dim=6,
        num_actions=5,
        num_spatial_slots=3,
        base_channels=8,
        lr=3e-4,
        n_epochs=2,
        batch_size=4,
        seed=42,
        device="cpu",
    )
    assert agent.param_count() > 0
    assert agent.grid_size == 8
    assert agent.num_actions == 5

    n_steps, n_envs = 4, 2
    total = n_steps * n_envs
    rng = np.random.default_rng(7)
    grids = rng.integers(0, 256, size=(n_steps, n_envs, 4, 8, 8), dtype=np.uint8)
    scalars = rng.standard_normal((n_steps, n_envs, 6)).astype(np.float32)

    type_masks = np.zeros((n_steps, n_envs, 5), dtype=bool)
    type_masks[..., [0, 2, 4]] = True
    spatial_masks = np.zeros((n_steps, n_envs, 3, 8, 8), dtype=bool)
    spatial_masks[..., 0, 1, 2] = True
    spatial_masks[..., 0, 5, 6] = True
    spatial_masks[..., 2, 3, 4] = True

    act_types, xy_flats, logps, values, heatmaps = agent.act_batch(
        grids.reshape(total, 4, 8, 8),
        scalars.reshape(total, 6),
        type_masks.reshape(total, 5),
        spatial_masks.reshape(total, 3, 8, 8),
        deterministic=False,
    )
    assert len(act_types) == total
    assert len(heatmaps) == total * 64
    for b in range(total):
        assert type_masks.reshape(total, 5)[b, act_types[b]]
        if act_types[b] >= 2:
            slot = act_types[b] - 2
            assert spatial_masks.reshape(total, 3, 64)[b, slot, xy_flats[b]]

    last_vals = agent.predict_values(grids[-1], scalars[-1])
    assert len(last_vals) == n_envs

    metrics = agent.update_rollout(
        grids,
        scalars,
        type_masks,
        spatial_masks,
        np.asarray(act_types, dtype=np.int64),
        np.asarray(xy_flats, dtype=np.int64),
        np.asarray(logps, dtype=np.float32),
        np.ones((n_steps, n_envs), dtype=np.float32),
        np.zeros((n_steps, n_envs), dtype=np.float32),
        np.asarray(values, dtype=np.float32),
        np.asarray(last_vals, dtype=np.float32),
        n_steps=n_steps,
        n_envs=n_envs,
    )
    assert agent.total_updates == 1
    assert np.isfinite(metrics["pi_loss"])
    assert np.isfinite(metrics["vf_loss"])

    # Test set_lr, set_entropy_coefs, state_dict round-trip, and .dit persistence
    agent.set_lr(1e-4)
    assert agent.lr == pytest.approx(1e-4)
    agent.set_entropy_coefs(0.01, 0.001)

    sd = agent.state_dict()
    assert "stem.0.weight" in sd and "spatial_head.weight" in sd
    clone = rl.SpatialPPO(4, 8, 6, 5, 3, base_channels=8, seed=99, device="cpu")
    loaded_n = clone.load_state_dict(sd)
    assert loaded_n == len(sd)

    dit_path = tmp_path / "spatial_test.dit"
    agent.save(str(dit_path))
    reloaded = ochreml.load(str(dit_path), device="cpu")
    assert isinstance(reloaded, rl.SpatialPPO)
    assert reloaded.total_updates == 1

    o1 = agent.act_batch(grids[0], scalars[0], type_masks[0], spatial_masks[0], deterministic=True)
    o2 = reloaded.act_batch(grids[0], scalars[0], type_masks[0], spatial_masks[0], deterministic=True)
    o3 = clone.act_batch(grids[0], scalars[0], type_masks[0], spatial_masks[0], deterministic=True)
    assert o1[0] == o2[0] == o3[0]
    assert o1[1] == o2[1] == o3[1]
    assert np.allclose(o1[3], o2[3], atol=1e-6)
    assert np.allclose(o1[3], o3[3], atol=1e-6)
