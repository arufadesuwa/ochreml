# OchreML GaussianProcessRegressor Scikit-Learn Parity Tests (＾▽＾)
# Verifies default LML hyperparameter optimization parity vs scikit-learn,
# optimizer=None / composite kernel descriptors, Cholesky jitter fallback,
# and .dit persistence roundtrips (*≧ω≦*).

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.gaussian_process import GaussianProcessRegressor as SkGaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from ochreml.gaussian_process import GaussianProcessRegressor


def test_gpr_default_tpu_benchmark_8d_parity():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((300, 8)).astype(np.float64)
    w = rng.uniform(-2.0, 2.0, size=8)
    y = X @ w + 0.5 + rng.normal(0.0, 0.2, size=300)
    X_tr, y_tr, X_te, y_te = X[:240], y[:240], X[240:], y[240:]

    sk = SkGaussianProcessRegressor(alpha=1e-2, random_state=42).fit(X_tr, y_tr)
    oc = GaussianProcessRegressor(alpha=1e-2, random_state=42, device="cpu").fit(X_tr, y_tr)

    r2_sk = r2_score(y_te, sk.predict(X_te))
    r2_oc = r2_score(y_te, oc.predict(X_te))

    assert oc.optimize_hyperparams is True
    assert abs(r2_oc - r2_sk) < 1e-3, f"R2 mismatch: ochre={r2_oc:.6f} vs sklearn={r2_sk:.6f}"
    assert r2_oc > 0.98
    assert oc.log_marginal_likelihood() == pytest.approx(
        sk.log_marginal_likelihood_value_, rel=1e-4
    )


def test_gpr_default_make_regression_and_nonlinear_parity():
    # make_regression with large target scale (constant_value ~ 4e4)
    X_mr, y_mr = make_regression(n_samples=200, n_features=8, noise=5.0, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X_mr, y_mr, test_size=0.2, random_state=42)

    for kwargs in (
        {"alpha": 1e-2},
        {"alpha": 1.0},
        {"alpha": 1e-2, "normalize_y": True},
    ):
        sk = SkGaussianProcessRegressor(random_state=42, **kwargs).fit(X_tr, y_tr)
        oc = GaussianProcessRegressor(random_state=42, device="cpu", **kwargs).fit(X_tr, y_tr)
        r2_sk = r2_score(y_te, sk.predict(X_te))
        r2_oc = r2_score(y_te, oc.predict(X_te))
        assert abs(r2_oc - r2_sk) < 0.01, (
            f"make_regression {kwargs}: ochre={r2_oc:.6f} vs sklearn={r2_sk:.6f}"
        )

    # Smooth 1D nonlinear function
    X1 = np.linspace(0.0, 10.0, 80).reshape(-1, 1)
    y1 = np.sin(X1[:, 0]) * X1[:, 0] + 0.1 * np.random.RandomState(0).randn(80)
    X_tr, X_te, y_tr, y_te = train_test_split(X1, y1, test_size=0.25, random_state=0)

    sk1 = SkGaussianProcessRegressor(alpha=1e-2, random_state=0).fit(X_tr, y_tr)
    oc1 = GaussianProcessRegressor(alpha=1e-2, random_state=0, device="cpu").fit(X_tr, y_tr)
    r2_sk1 = r2_score(y_te, sk1.predict(X_te))
    r2_oc1 = r2_score(y_te, oc1.predict(X_te))
    assert abs(r2_oc1 - r2_sk1) < 1e-3, f"1D nonlinear: ochre={r2_oc1:.6f} vs sklearn={r2_sk1:.6f}"


def test_gpr_large_target_bound_projection_parity():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((150, 5))
    y = 1000.0 * (X @ np.array([1.0, -2.0, 0.5, 0.3, -1.0])) + rng.normal(0.0, 10.0, 150)
    X_tr, y_tr, X_te, y_te = X[:120], y[:120], X[120:], y[120:]

    sk = SkGaussianProcessRegressor(alpha=100.0, random_state=7).fit(X_tr, y_tr)
    oc = GaussianProcessRegressor(alpha=100.0, random_state=7, device="cpu").fit(X_tr, y_tr)

    r2_sk = r2_score(y_te, sk.predict(X_te))
    r2_oc = r2_score(y_te, oc.predict(X_te))
    assert abs(r2_oc - r2_sk) < 0.01, f"large_y: ochre={r2_oc:.6f} vs sklearn={r2_sk:.6f}"
    assert oc.log_marginal_likelihood() == pytest.approx(
        sk.log_marginal_likelihood_value_, rel=1e-3
    )


def test_gpr_optimizer_none_and_sklearn_composite_kernels(tmp_path):
    rng = np.random.RandomState(11)
    X_tr = np.linspace(0.0, 5.0, 30).reshape(-1, 1)
    y_tr = np.sin(X_tr[:, 0]) + 0.05 * rng.randn(30)
    X_te = np.linspace(0.2, 4.8, 12).reshape(-1, 1)

    # optimizer=None disables optimization even with default kernel=None
    sk_noopt = SkGaussianProcessRegressor(alpha=1e-2, optimizer=None).fit(X_tr, y_tr)
    oc_noopt = GaussianProcessRegressor(alpha=1e-2, optimizer=None, device="cpu").fit(X_tr, y_tr)
    assert oc_noopt.optimize_hyperparams is False
    np.testing.assert_allclose(oc_noopt.predict(X_te), sk_noopt.predict(X_te), rtol=1e-6, atol=1e-6)

    # Fixed composite sklearn kernel C * RBF
    k_fixed = C(1.5, "fixed") * RBF(1.2, "fixed")
    sk_fix = SkGaussianProcessRegressor(kernel=k_fixed, alpha=1e-2).fit(X_tr, y_tr)
    oc_fix = GaussianProcessRegressor(kernel=k_fixed, alpha=1e-2, device="cpu").fit(X_tr, y_tr)
    assert oc_fix.optimize_hyperparams is False
    np.testing.assert_allclose(oc_fix.predict(X_te), sk_fix.predict(X_te), rtol=1e-6, atol=1e-6)

    # Free composite sklearn kernel C * RBF + WhiteKernel
    k_rw = C(1.0) * RBF(1.0) + WhiteKernel(0.05)
    oc_rw = GaussianProcessRegressor(kernel=k_rw, alpha=1e-6, device="cpu").fit(X_tr, y_tr)
    assert oc_rw.optimize_hyperparams is True
    assert oc_rw.score(X_tr, y_tr) > 0.95

    # .dit roundtrip preserves optimized hyperparameters and predictions
    dit_path = tmp_path / "gpr_opt.dit"
    oc_rw.save(str(dit_path))
    oc_loaded = GaussianProcessRegressor.load(str(dit_path), device="cpu")
    np.testing.assert_allclose(oc_loaded.predict(X_te), oc_rw.predict(X_te), atol=1e-12)
    assert oc_loaded.length_scale_ == pytest.approx(oc_rw.length_scale_, rel=1e-12)
    assert oc_loaded.constant_value_ == pytest.approx(oc_rw.constant_value_, rel=1e-12)

    with pytest.raises(ValueError):
        GaussianProcessRegressor(optimizer="unsupported_opt")


def test_gpr_cholesky_jitter_fallback_duplicate_rows():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([0.0, 0.0, 1.0, 2.0])

    gpr = GaussianProcessRegressor(alpha=0.0, device="cpu").fit(X, y)
    mean, std = gpr.predict(X, return_std=True)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(std))
    assert np.all(std >= 0.0)
    np.testing.assert_allclose(mean, y, atol=1e-3)
