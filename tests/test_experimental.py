"""
Comprehensive tests for `ochreml.experimental` (v1.0.1a5 exclusive) (＾▽＾).
Covers ResoHD v3.2 (Classifier & Regressor) and EntroSketch (Classifier & AnomalyDetector):
  - High-order 2-way & 3-way XOR discovery
  - Schema-free nested JSON / sets / raw bytes / text / 1D waveforms
  - Simultaneous X-outlier (1e5) + y-outlier (+-50 sigma) Huber IRLS resilience
  - Pure-noise guards (ResoHD n_stages_ == 0, EntroSketch signal_detected_ == False)
  - Online streaming partial_fit() concept drift adaptation
  - Localized byte-injection anomaly detection (ROC-AUC > 0.99)
  - Native .dit save/load roundtrip via ochreml.save() / ochreml.load()
  - Zero third-party runtime import purity & PEP 562 lazy import isolation
"""

import ast
import math
import os
import random
import subprocess
import sys

import numpy as np
import pytest

import ochreml
from ochreml.experimental import (
    EntroSketchAnomalyDetector,
    EntroSketchClassifier,
    ResoHDClassifier,
    ResoHDRegressor,
    encode_signal_to_bytes,
)


def _roc_auc(y_true, scores) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


# ============================================================================
# ResoHD v3.2 Tests
# ============================================================================


def test_resohd_classifier_cracks_2way_and_3way_xor_and_dit_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(2400, 12))
    y = ((X[:, 1] * X[:, 5] * X[:, 9]) > 0).astype(np.float64)

    clf = ResoHDClassifier(
        n_stages=5,
        probe_dim=128,
        probe_dim_3rd=256,
        stage_dim=128,
        seed=42,
        device="cpu",
    )
    clf.fit(X[:1800], y[:1800])
    assert clf.signal_detected_ is True
    assert clf.n_stages_ >= 1
    acc = clf.score(X[1800:], y[1800:])
    assert acc > 0.85, f"3-way XOR accuracy too low: {acc:.4f}"

    top_keys = [k for k, _, _, _ in clf.top_resonant_keys(5)]
    assert len({"f1", "f5", "f9"} & set(top_keys)) >= 2

    proba = clf.predict_proba(X[1800:1810])
    assert proba.shape == (10, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    dit_path = str(tmp_path / "resohd_clf.dit")
    ochreml.save(clf, dit_path)
    loaded = ochreml.load(dit_path, device="cpu")
    assert isinstance(loaded, ResoHDClassifier)
    np.testing.assert_allclose(loaded.predict(X[1800:]), clf.predict(X[1800:]))


def test_resohd_classifier_schema_free_nested_json_sets_and_bytes():
    rng = random.Random(123)
    records = []
    labels = []
    for _ in range(400):
        a = rng.choice([0, 1])
        b = rng.choice([0, 1])
        y = float(a ^ b)
        tags = {"alpha"} if a == 1 else set()
        if b == 1:
            tags.add("beta")
        tags.add(f"noise_{rng.randint(0, 15)}")
        rec = {
            "meta": {"region": "us" if a else "eu", "score": rng.gauss(0.0, 1.0)},
            "tags": tags,
            "payload": (b"\xaa\x55" if y == 1.0 else b"\x11\x22") + os.urandom(12),
            "note": "payment settled fast" if y == 1.0 else "timeout retry failed",
        }
        records.append(rec)
        labels.append(y)

    clf = ResoHDClassifier(n_stages=4, probe_dim=128, stage_dim=128, seed=7, device="cpu")
    clf.fit(records[:300], labels[:300])
    assert clf.signal_detected_ is True
    acc = clf.score(records[300:], labels[300:])
    assert acc > 0.90, f"Schema-free nested JSON accuracy too low: {acc:.4f}"


def test_resohd_regressor_huber_survives_xy_outliers_and_dit_roundtrip(tmp_path):
    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, size=(1400, 14))
    y = 2.0 * X[:, 1] * X[:, 4] + 1.2 * np.sin(1.8 * X[:, 7]) + rng.normal(0.0, 0.2, size=1400)

    X_tr = X[:1000].copy()
    y_tr = y[:1000].copy()
    # Corrupt 5% of training rows with simultaneous 1e5 X spikes and +-100 y spikes
    X_tr[:50, 1] += 1e5
    X_tr[:50, 4] -= 1e5
    y_tr[:50] += np.where(np.arange(50) % 2 == 0, 100.0, -100.0)

    reg = ResoHDRegressor(
        loss="huber",
        n_stages=5,
        probe_dim=128,
        stage_dim=128,
        seed=42,
        device="cpu",
    )
    reg.fit(X_tr, y_tr)
    r2 = reg.score(X[1000:], y[1000:])
    assert r2 > 0.78, f"Huber ResoHD R^2 under X+y outliers too low: {r2:.4f}"

    dit_path = str(tmp_path / "resohd_reg.dit")
    ochreml.save(reg, dit_path)
    loaded = ochreml.load(dit_path, device="cpu")
    assert isinstance(loaded, ResoHDRegressor)
    np.testing.assert_allclose(loaded.predict(X[1000:]), reg.predict(X[1000:]))


def test_resohd_pure_noise_guard_and_partial_fit_drift():
    rng = np.random.default_rng(42)
    X_noise = rng.normal(0.0, 1.0, size=(1200, 20))
    y_noise_clf = rng.integers(0, 2, size=1200).astype(np.float64)
    y_noise_reg = rng.normal(0.0, 1.0, size=1200)

    clf_n = ResoHDClassifier(n_stages=4, probe_dim=128, stage_dim=128, seed=42, device="cpu")
    clf_n.fit(X_noise, y_noise_clf)
    assert clf_n.signal_detected_ is False
    assert clf_n.n_stages_ == 0

    reg_n = ResoHDRegressor(loss="huber", n_stages=4, probe_dim=128, stage_dim=128, seed=42, device="cpu")
    reg_n.fit(X_noise, y_noise_reg)
    assert reg_n.signal_detected_ is False
    assert reg_n.n_stages_ == 0

    # Concept drift online partial_fit test: sign flips after drift!
    X = rng.normal(0.0, 1.0, size=(1200, 8))
    y_phase1 = (X[:, 0] * X[:, 2] > 0).astype(np.float64)
    y_phase2 = 1.0 - y_phase1

    clf = ResoHDClassifier(n_stages=3, probe_dim=128, stage_dim=128, seed=42, device="cpu")
    clf.fit(X[:600], y_phase1[:600])
    assert clf.score(X[600:900], y_phase1[600:900]) > 0.85

    clf.partial_fit(X[600:900], y_phase2[600:900], forgetting_factor=0.15)
    acc_after = clf.score(X[900:], y_phase2[900:])
    assert acc_after > 0.80, f"partial_fit failed to adapt to concept drift: {acc_after:.4f}"


# ============================================================================
# EntroSketch Tests
# ============================================================================


def test_entrosketch_raw_bytes_and_text_and_dit_roundtrip(tmp_path):
    rng = random.Random(42)
    docs = []
    y = []
    for i in range(260):
        cls = i % 2
        if cls == 0:
            payload = b"\xaa\x55PKT_AUTH\x00" + bytes(rng.choice(b"abcdef01") for _ in range(48))
        else:
            payload = b"\xde\xadPKT_DATA\xff" + bytes(rng.choice(b"mnopqr89") for _ in range(48))
        docs.append(payload)
        y.append(float(cls))

    clf = EntroSketchClassifier(max_order=4, sketch_bits=14)
    clf.fit(docs[:200], y[:200])
    assert clf.signal_detected_ is True
    assert clf.mdl_z_score_ > 2.5
    acc = clf.score(docs[200:], y[200:])
    assert acc > 0.98, f"Raw binary accuracy too low: {acc:.4f}"

    dit_path = str(tmp_path / "entrosketch_clf.dit")
    ochreml.save(clf, dit_path)
    loaded = ochreml.load(dit_path)
    assert isinstance(loaded, EntroSketchClassifier)
    np.testing.assert_allclose(loaded.predict(docs[200:]), clf.predict(docs[200:]))

    # Streaming partial_fit on additional docs
    loaded.partial_fit(docs[200:220], y[200:220])
    assert loaded.score(docs[220:], y[220:]) > 0.98


def test_entrosketch_1d_signals_and_numeric_dual_grid_and_dicts(tmp_path):
    # 1. 1D continuous waveforms via Delta-Bytes
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 4.0 * math.pi, 96)
    sigs = []
    ys = []
    for i in range(160):
        cls = i % 2
        freq = 1.0 if cls == 0 else 4.0
        sig = np.sin(freq * t + rng.uniform(0, 2 * math.pi)) + rng.normal(0.0, 0.08, size=len(t))
        sigs.append(("signal", sig))
        ys.append(float(cls))
    assert len(encode_signal_to_bytes(sigs[0][1])) == 96 * 3

    clf_sig = EntroSketchClassifier(max_order=4, sketch_bits=14)
    clf_sig.fit(sigs[:120], ys[:120])
    assert clf_sig.score(sigs[120:], ys[120:]) > 0.95

    # 2. Tabular Dual-Grid Quantile Byte Codec
    X_tab = np.vstack(
        [
            rng.normal(-1.5, 0.7, size=(120, 6)),
            rng.normal(+1.5, 0.7, size=(120, 6)),
        ]
    )
    y_tab = np.array([0.0] * 120 + [1.0] * 120)
    perm = rng.permutation(240)
    X_tab, y_tab = X_tab[perm], y_tab[perm]

    clf_tab = EntroSketchClassifier(max_order=4, sketch_bits=14, numeric_aware=True)
    clf_tab.fit(X_tab[:180], y_tab[:180])
    assert clf_tab.score(X_tab[180:], y_tab[180:]) > 0.92

    # 3. Nested JSON dict records + .dit persistence of atom codecs
    dicts = [
        {"sensor": {"temp": float(X_tab[i, 0]), "volt": float(X_tab[i, 1])}, "ok": bool(y_tab[i] > 0.5)}
        for i in range(240)
    ]
    clf_dict = EntroSketchClassifier(max_order=4, sketch_bits=14, numeric_aware=True)
    clf_dict.fit(dicts[:180], y_tab[:180])
    p1 = clf_dict.predict(dicts[180:])
    assert clf_dict.score(dicts[180:], y_tab[180:]) > 0.95

    dit_path = str(tmp_path / "entrosketch_dict.dit")
    ochreml.save(clf_dict, dit_path)
    loaded_dict = ochreml.load(dit_path)
    np.testing.assert_allclose(loaded_dict.predict(dicts[180:]), p1)


def test_entrosketch_pure_noise_guard_and_localized_anomaly_detector(tmp_path):
    # Pure random bytes must trigger MDL noise guard
    rng = random.Random(999)
    noise_docs = [bytes(rng.getrandbits(8) for _ in range(48)) for _ in range(180)]
    noise_y = [float(i % 2) for i in range(180)]
    clf = EntroSketchClassifier(max_order=4, sketch_bits=14)
    clf.fit(noise_docs, noise_y)
    assert clf.signal_detected_ is False

    # Localized byte-injection anomaly detection (ROC-AUC > 0.99)
    normal = [
        f"2026-12-24T10:{i % 60:02d}:00Z INFO svc=api status=200 ms=14 user=u{i % 25:03d}".encode()
        for i in range(200)
    ]
    det = EntroSketchAnomalyDetector(max_order=4, sketch_bits=14, window_size=16)
    det.fit(normal)

    test_norm = [
        f"2026-12-24T10:{i % 60:02d}:00Z INFO svc=api status=200 ms=14 user=u{i % 25:03d}".encode()
        for i in range(40)
    ]
    test_anom = [
        (
            f"2026-12-24T10:{i % 60:02d}:00Z INFO svc=api "
            + f"status=200 \xff\xfe\x00DROP_TBL_{i:02d}\xde\xad ms=14 user=u{i % 25:03d}"
        ).encode("latin1")
        for i in range(40)
    ]
    scores = det.score_samples(test_norm + test_anom)
    auc = _roc_auc([0] * 40 + [1] * 40, scores)
    assert auc > 0.99, f"Localized anomaly ROC-AUC too low: {auc:.4f}"

    dit_path = str(tmp_path / "entrosketch_anom.dit")
    ochreml.save(det, dit_path)
    loaded = ochreml.load(dit_path)
    assert isinstance(loaded, EntroSketchAnomalyDetector)
    np.testing.assert_allclose(loaded.score_samples(test_norm + test_anom), scores)


def test_experimental_zero_third_party_imports_and_lazy_isolation():
    exp_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "python",
        "ochreml",
        "experimental.py",
    )
    with open(exp_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=exp_path)

    forbidden = {"scipy", "sklearn", "pandas", "torch", "joblib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden import {root} in experimental.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden, f"Forbidden import-from {root} in experimental.py"

    # Verify PEP 562 lazy import: plain `import ochreml` does NOT eagerly import ochreml.experimental
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, ochreml; print('ochreml.experimental' in sys.modules); "
            "print(ochreml.__version__)",
        ],
        text=True,
    ).splitlines()
    assert out[0] == "False"
    assert out[1] == "1.0.1a5"
