"""Tests for OchreML v1.0.1a1 nn additions: CReLU, SCReLU, Tensor.clamp, EmbeddingBag,
uint8/uint16/bool ingestion, cosine LR schedule, and persistent optimizer state."""

import numpy as np
import pytest

import ochreml
from ochreml import nn


def test_version_tag_sync():
    assert ochreml.__version__ == "1.0.1a4"


def test_tensor_clamp_crelu_screlu_autograd():
    vals = np.array([-0.8, -0.1, 0.25, 0.6, 0.9, 1.5], dtype=np.float32)
    upstream = np.array([0.5, -0.3, 1.4, -0.7, 0.8, 1.1], dtype=np.float32)
    eps = 1e-3

    # clamp
    x = nn.Tensor(vals, device="cpu", requires_grad=True)
    y = x.clamp(-0.5, 0.8)
    np.testing.assert_allclose(y.numpy(), np.clip(vals, -0.5, 0.8), atol=1e-6)
    loss = (y * nn.Tensor(upstream, device="cpu")).sum()
    loss.backward()
    num = ((np.clip(vals + eps, -0.5, 0.8) - np.clip(vals - eps, -0.5, 0.8)) * upstream) / (2 * eps)
    np.testing.assert_allclose(x.grad.numpy(), num, atol=2e-3)

    # CReLU
    x = nn.Tensor(vals, device="cpu", requires_grad=True)
    y = nn.CReLU()(x)
    np.testing.assert_allclose(y.numpy(), np.clip(vals, 0.0, 1.0), atol=1e-6)
    (y * nn.Tensor(upstream, device="cpu")).sum().backward()
    num = ((np.clip(vals + eps, 0.0, 1.0) - np.clip(vals - eps, 0.0, 1.0)) * upstream) / (2 * eps)
    np.testing.assert_allclose(x.grad.numpy(), num, atol=2e-3)

    # SCReLU
    x = nn.Tensor(vals, device="cpu", requires_grad=True)
    y = nn.SCReLU()(x)
    np.testing.assert_allclose(y.numpy(), np.clip(vals, 0.0, 1.0) ** 2, atol=1e-6)
    (y * nn.Tensor(upstream, device="cpu")).sum().backward()
    num = (
        (np.clip(vals + eps, 0.0, 1.0) ** 2 - np.clip(vals - eps, 0.0, 1.0) ** 2) * upstream
    ) / (2 * eps)
    np.testing.assert_allclose(x.grad.numpy(), num, atol=2e-3)


def test_embedding_bag_module_sum_mean_padding_bias():
    eb = nn.EmbeddingBag(
        num_embeddings=10,
        embedding_dim=4,
        mode="sum",
        padding_idx=0,
        bias=True,
        device="cpu",
        seed=17,
    )
    bags = np.array([[1, 3, 0, -1], [3, 3, 2, 0]], dtype=np.int32)
    out = eb(bags)
    assert out.shape == (2, 4)

    w = eb.weight.numpy()
    b = eb.bias.numpy()
    expected = np.stack([w[1] + w[3] + b, 2 * w[3] + w[2] + b], axis=0)
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)

    out.sum().backward()
    dw = eb.weight.grad.numpy()
    db = eb.bias.grad.numpy()
    np.testing.assert_allclose(dw[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(dw[1], 1.0, atol=1e-6)
    np.testing.assert_allclose(dw[2], 1.0, atol=1e-6)
    np.testing.assert_allclose(dw[3], 3.0, atol=1e-6)
    np.testing.assert_allclose(db, 2.0, atol=1e-6)

    # Mean mode with uint16 input buffer
    eb_mean = nn.EmbeddingBag(
        num_embeddings=10,
        embedding_dim=4,
        mode="mean",
        padding_idx=0,
        bias=False,
        device="cpu",
        seed=18,
    )
    bags_u16 = np.array([[1, 3, 0, 0], [2, 3, 4, 0]], dtype=np.uint16)
    out_m = eb_mean(bags_u16)
    wm = eb_mean.weight.numpy()
    expected_m = np.stack([(wm[1] + wm[3]) / 2.0, (wm[2] + wm[3] + wm[4]) / 3.0], axis=0)
    np.testing.assert_allclose(out_m.numpy(), expected_m, atol=1e-5)


def test_uint8_and_bool_buffer_ingestion():
    arr_u8 = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.uint8)
    t_u8 = nn.Tensor(arr_u8, device="cpu")
    assert t_u8.shape == (2, 4)
    np.testing.assert_allclose(t_u8.numpy(), arr_u8.astype(np.float32), atol=1e-6)

    arr_bool = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
    t_bool = nn.Tensor(arr_bool, device="cpu")
    assert t_bool.shape == (2, 3)
    np.testing.assert_allclose(t_bool.numpy(), arr_bool.astype(np.float32), atol=1e-6)

    # Feed uint8 binary indicators directly into Sequential.fit & predict
    rng = np.random.default_rng(7)
    x_u8 = rng.integers(0, 2, size=(128, 16), dtype=np.uint8)
    weights = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
    y = np.tanh((x_u8.astype(np.float32) @ weights)[:, None]).astype(np.float32)

    model = nn.Sequential(
        nn.Linear(16, 24),
        nn.SCReLU(),
        nn.Linear(24, 1),
        nn.Tanh(),
        device="cpu",
    )
    hist = model.fit(
        x_u8,
        y,
        epochs=20,
        batch_size=32,
        lr=0.02,
        optimizer="adamw",
        loss="mse",
        lr_schedule="cosine",
        min_lr=0.002,
    )
    assert len(hist) == 20
    assert hist[-1] < hist[0]
    preds = model.predict(x_u8)
    assert preds.shape == (128, 1)


def test_sequential_embedding_bag_cosine_persistent_and_dit_roundtrip():
    rng = np.random.default_rng(42)
    n_samples = 96
    bag_len = 6
    x_bags = rng.integers(1, 32, size=(n_samples, bag_len), dtype=np.uint16)
    x_bags[:, -1] = 0  # padding_idx
    y = ((x_bags[:, :-1].sum(axis=1) / 100.0) - 0.8)[:, None].astype(np.float32)

    model = nn.Sequential(
        nn.EmbeddingBag(32, 16, mode="sum", padding_idx=0, bias=True),
        nn.SCReLU(),
        nn.Linear(16, 8),
        nn.CReLU(),
        nn.Linear(8, 1),
        device="cpu",
    )

    # Shard 1 with cosine schedule
    h1 = model.fit(
        x_bags[:48],
        y[:48],
        epochs=15,
        batch_size=16,
        lr=0.02,
        optimizer="adamw",
        loss="mse",
        lr_schedule="cosine",
        min_lr=0.004,
        reset_optimizer=True,
    )
    # Shard 2 keeping optimizer moments intact
    h2 = model.fit(
        x_bags[48:],
        y[48:],
        epochs=10,
        batch_size=16,
        lr=0.01,
        optimizer="adamw",
        loss="mse",
        reset_optimizer=False,
    )
    assert len(h1) == 15 and len(h2) == 10
    assert h1[-1] < h1[0]
    assert np.isfinite(h2[-1])

    model.reset_optimizer_state()

    # .dit serialization roundtrip
    preds_before = model.predict(x_bags)
    dit_bytes = model.to_dit_bytes()
    restored = nn.Sequential.from_dit_bytes(dit_bytes, device="cpu")
    preds_after = restored.predict(x_bags)
    np.testing.assert_allclose(preds_before, preds_after, atol=1e-6)


def test_grouped_embedding_bag_and_routed_linear_autograd():
    geb = nn.GroupedEmbeddingBag(
        num_embeddings=12,
        embedding_dim=4,
        num_groups=2,
        mode="sum",
        padding_idx=0,
        bias=True,
        device="cpu",
        seed=31,
    )
    bags = np.array([[1, 2, 0, 3, 4, 0], [2, 0, 0, 1, 3, 5]], dtype=np.uint16)
    out = geb(bags)
    assert out.shape == (2, 8)
    w = geb.weight.numpy()
    b = geb.bias.numpy()
    expected = np.stack(
        [
            np.concatenate([w[1] + w[2] + b, w[3] + w[4] + b]),
            np.concatenate([w[2] + b, w[1] + w[3] + w[5] + b]),
        ],
        axis=0,
    )
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-5)

    # RoutedLinear forward & finite-difference gradient check
    rl = nn.RoutedLinear(in_features=8, out_features=2, num_routes=3, bias=True, device="cpu", seed=32)
    routes = np.array([0, 2], dtype=np.uint8)
    x_np = np.linspace(-0.6, 0.8, 16, dtype=np.float32).reshape(2, 8)
    x = nn.Tensor(x_np, device="cpu", requires_grad=True)
    y = rl(x, route_ids=routes)
    assert y.shape == (2, 2)

    rw = rl.weight.numpy()
    rb = rl.bias.numpy()
    expected_y = np.stack(
        [x_np[0] @ rw[0].T + rb[0], x_np[1] @ rw[2].T + rb[2]],
        axis=0,
    )
    np.testing.assert_allclose(y.numpy(), expected_y, atol=1e-5)

    upstream = np.array([[1.2, -0.5], [0.7, 0.9]], dtype=np.float32)
    (y * nn.Tensor(upstream, device="cpu")).sum().backward()
    assert rl.weight.grad is not None and rl.bias.grad is not None and x.grad is not None
    # Route 1 was inactive -> zero gradient
    np.testing.assert_allclose(rl.weight.grad.numpy()[1], 0.0, atol=1e-6)
    np.testing.assert_allclose(rl.bias.grad.numpy()[1], 0.0, atol=1e-6)
    # Route 0 and 2 exact analytical gradients
    np.testing.assert_allclose(rl.bias.grad.numpy()[0], upstream[0], atol=1e-5)
    np.testing.assert_allclose(rl.bias.grad.numpy()[2], upstream[1], atol=1e-5)
    np.testing.assert_allclose(
        x.grad.numpy(),
        np.stack([upstream[0] @ rw[0], upstream[1] @ rw[2]], axis=0),
        atol=1e-5,
    )


def test_sequential_grouped_eb_routed_linear_and_bce_dit_roundtrip():
    rng = np.random.default_rng(123)
    n_samples = 96
    bag_len = 8  # 2 groups of 4
    x_bags = rng.integers(1, 20, size=(n_samples, bag_len), dtype=np.uint16)
    x_bags[:, 3] = 0
    x_bags[:, 7] = 0
    routes = rng.integers(0, 4, size=(n_samples,), dtype=np.uint8)
    raw = (
        x_bags[:, :3].astype(np.float32).sum(axis=1)
        - x_bags[:, 4:7].astype(np.float32).sum(axis=1)
    ) / 30.0
    sign = np.where((routes % 2) == 0, 1.0, -1.0)
    y = (1.0 / (1.0 + np.exp(-raw * sign)))[:, None].astype(np.float32)

    # 1. Probability-target MSE with Sigmoid + GroupedEmbeddingBag + RoutedLinear
    model_mse = nn.Sequential(
        nn.GroupedEmbeddingBag(20, 8, num_groups=2, mode="sum", padding_idx=0, bias=True),
        nn.SCReLU(),
        nn.RoutedLinear(16, 1, num_routes=4, bias=True),
        nn.Sigmoid(),
        device="cpu",
    )
    h_mse = model_mse.fit(
        x_bags,
        y,
        epochs=20,
        batch_size=16,
        lr=0.03,
        optimizer="adamw",
        loss="mse",
        lr_schedule="cosine",
        min_lr=0.003,
        route_ids=routes,
    )
    assert len(h_mse) == 20 and h_mse[-1] < h_mse[0]

    preds_before = model_mse.predict(x_bags, route_ids=routes)
    restored = nn.Sequential.from_dit_bytes(model_mse.to_dit_bytes(), device="cpu")
    preds_after = restored.predict(x_bags, route_ids=routes)
    np.testing.assert_allclose(preds_before, preds_after, atol=1e-6)

    # 2. BCEWithLogits training convergence
    model_bce = nn.Sequential(
        nn.GroupedEmbeddingBag(20, 8, num_groups=2, mode="sum", padding_idx=0, bias=True),
        nn.SCReLU(),
        nn.RoutedLinear(16, 1, num_routes=4, bias=True),
        device="cpu",
    )
    h_bce = model_bce.fit(
        x_bags,
        y,
        epochs=15,
        batch_size=16,
        lr=0.03,
        optimizer="adamw",
        loss="bce_with_logits",
        route_ids=routes,
    )
    assert len(h_bce) == 15 and h_bce[-1] < h_bce[0]
