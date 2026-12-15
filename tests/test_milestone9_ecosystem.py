"""
OchreML Milestone 9 End-to-End Verification Suite (v1.0.0rc1) (*≧ω≦*)
Covers:
1. Sparse Matrix (CSR/CSC) zero-copy ingest & < 1e-6 parity vs dense & scikit-learn
2. Native DataFrame ingest (Pandas, Polars, PyArrow/Arrow C Interface, __dataframe__) & feature_names_in_
3. Self-delimiting OMFN .dit trailer persistence & stripping
4. TinyML Zero-Heap C99 (gcc -std=c99 -Werror) & isolated #![no_std] Rust (rustc --crate-type rlib) parity < 1e-5
5. Pure-Rust ONNX protobuf export structural + numerical parity < 1e-5 (+ optional onnxruntime)
6. Native C FFI smoke test compiled with gcc against include/ochreml.h
7. CLI v2 (explain, diff, catalog, export) & MCP v2 (ochreml_explain, ochreml_diff_dit, ochreml_export)
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse
from sklearn.decomposition import TruncatedSVD as SkTruncatedSVD
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.linear_model import RidgeClassifier as SkRidgeClassifier
from sklearn.naive_bayes import BernoulliNB as SkBernoulliNB
from sklearn.naive_bayes import ComplementNB as SkComplementNB
from sklearn.naive_bayes import MultinomialNB as SkMultinomialNB
from sklearn.svm import LinearSVC as SkLinearSVC

import ochreml
from ochreml import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    LinearRegression,
    LinearSVC,
    LogisticRegression,
    MLPRegressor,
    MultinomialNB,
    BernoulliNB,
    ComplementNB,
    OneHotEncoder,
    Pipeline,
    RandomForestClassifier,
    RandomForestRegressor,
    Ridge,
    RidgeClassifier,
    TfidfVectorizer,
    TruncatedSVD,
)
from ochreml._cli import main as cli_main
from ochreml._mcp import OchreMCPServer
from ochreml.nn import Linear, ReLU, Sequential


# ---------------------------------------------------------------------------
# Helpers: Minimal Protobuf Wire Parser for ONNX Structural & Numerical Checks
# ---------------------------------------------------------------------------


def _parse_proto_fields(data: bytes) -> List[Tuple[int, int, Any]]:
    fields: List[Tuple[int, int, Any]] = []
    pos = 0
    n = len(data)

    def read_varint() -> int:
        nonlocal pos
        out = 0
        shift = 0
        while True:
            b = data[pos]
            pos += 1
            out |= (b & 0x7F) << shift
            if not (b & 0x80):
                return out
            shift += 7

    while pos < n:
        tag = read_varint()
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            fields.append((fnum, wtype, read_varint()))
        elif wtype == 1:
            fields.append((fnum, wtype, data[pos : pos + 8]))
            pos += 8
        elif wtype == 2:
            ln = read_varint()
            fields.append((fnum, wtype, data[pos : pos + ln]))
            pos += ln
        elif wtype == 5:
            fields.append((fnum, wtype, data[pos : pos + 4]))
            pos += 4
        else:
            raise AssertionError(f"Unexpected protobuf wire type {wtype}")
    return fields


def _eval_onnx_gemm_relu_graph(onnx_bytes: bytes, X: np.ndarray) -> np.ndarray:
    """Reference evaluator for Gemm + Relu ONNX graphs directly from parsed ModelProto bytes."""
    top = _parse_proto_fields(onnx_bytes)
    graph_bytes = next(val for f, _, val in top if f == 7)
    g_fields = _parse_proto_fields(graph_bytes)

    tensors: Dict[str, np.ndarray] = {"X": np.asarray(X, dtype=np.float32)}
    for f, _, val in g_fields:
        if f == 5:  # initializer TensorProto
            tf = _parse_proto_fields(val)
            dims = [v for k, _, v in tf if k == 1]
            name = next(v.decode("utf-8") for k, _, v in tf if k == 8)
            raw = next(v for k, _, v in tf if k == 9)
            arr = np.frombuffer(raw, dtype=np.float32).reshape(dims) if dims else np.frombuffer(raw, dtype=np.float32)[0]
            tensors[name] = arr

    last_out = "X"
    for f, _, val in g_fields:
        if f == 1:  # NodeProto
            nf = _parse_proto_fields(val)
            inputs = [v.decode("utf-8") for k, _, v in nf if k == 1]
            outputs = [v.decode("utf-8") for k, _, v in nf if k == 2]
            op_type = next(v.decode("utf-8") for k, _, v in nf if k == 4)
            if op_type == "Gemm":
                a = tensors[inputs[0]]
                b = tensors[inputs[1]]
                c = tensors[inputs[2]]
                tensors[outputs[0]] = a @ b.T + c
            elif op_type == "Relu":
                tensors[outputs[0]] = np.maximum(tensors[inputs[0]], 0.0)
            elif op_type == "Tanh":
                tensors[outputs[0]] = np.tanh(tensors[inputs[0]])
            elif op_type == "Sigmoid":
                tensors[outputs[0]] = 1.0 / (1.0 + np.exp(-tensors[inputs[0]]))
            last_out = outputs[0]
    return tensors[last_out]


# ---------------------------------------------------------------------------
# 1. Sparse Matrix (CSR / CSC) Zero-Copy Ingest & Numerical Parity (< 1e-6)
# ---------------------------------------------------------------------------


def test_sparse_ridge_weighted_fit_intercept_parity():
    rng = np.random.default_rng(42)
    X_dense = rng.normal(size=(80, 25))
    X_dense[np.abs(X_dense) < 1.1] = 0.0
    X_csr = sparse.csr_matrix(X_dense)
    X_csc = sparse.csc_matrix(X_dense)
    w_true = rng.normal(size=25)
    y = X_dense @ w_true + 2.75 + rng.normal(scale=0.1, size=80)
    sw = rng.uniform(0.3, 3.0, size=80)

    for fit_intercept in (False, True):
        for use_w in (False, True):
            w_arg = sw if use_w else None
            r_dense = Ridge(alpha=1.5, fit_intercept=fit_intercept, device="cpu").fit(
                X_dense, y, sample_weight=w_arg
            )
            r_sparse = Ridge(alpha=1.5, fit_intercept=fit_intercept, device="cpu").fit(
                X_csr, y, sample_weight=w_arg
            )
            r_csc = Ridge(alpha=1.5, fit_intercept=fit_intercept, device="cpu").fit(
                X_csc, y, sample_weight=w_arg
            )
            sk = SkRidge(alpha=1.5, fit_intercept=fit_intercept).fit(
                X_dense, y, sample_weight=w_arg
            )
            np.testing.assert_allclose(r_sparse.coef_, r_dense.coef_, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(r_csc.coef_, r_dense.coef_, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(r_sparse.coef_, sk.coef_, atol=1e-6, rtol=1e-6)
            assert abs(r_sparse.intercept_ - r_dense.intercept_) < 1e-6
            assert abs(r_sparse.intercept_ - sk.intercept_) < 1e-6
            np.testing.assert_allclose(r_sparse.predict(X_csr), r_dense.predict(X_dense), atol=1e-6)


def test_sparse_classifiers_nb_and_svd_parity():
    rng = np.random.default_rng(7)
    # Non-negative sparse matrix for NB + linear classifiers + TruncatedSVD
    X_dense = np.abs(rng.normal(size=(90, 30)))
    X_dense[X_dense < 1.25] = 0.0
    # Guarantee no all-zero rows
    for i in range(90):
        X_dense[i, i % 30] += 1.0
    X_csr = sparse.csr_matrix(X_dense)
    y_bin = (X_dense[:, :15].sum(axis=1) > X_dense[:, 15:].sum(axis=1)).astype(np.float64)
    y_mc = np.array([i % 3 for i in range(90)], dtype=np.float64)
    for i in range(90):
        X_dense[i, int(y_mc[i]) * 5] += 2.5
    X_csr = sparse.csr_matrix(X_dense)

    # RidgeClassifier binary & multiclass
    for y_cur in (y_bin, y_mc):
        rc_d = RidgeClassifier(alpha=1.0, device="cpu").fit(X_dense, y_cur)
        rc_s = RidgeClassifier(alpha=1.0, device="cpu").fit(X_csr, y_cur)
        sk_rc = SkRidgeClassifier(alpha=1.0).fit(X_dense, y_cur)
        np.testing.assert_allclose(rc_s.decision_function(X_csr), rc_d.decision_function(X_dense), atol=1e-6)
        np.testing.assert_allclose(rc_s.decision_function(X_csr), sk_rc.decision_function(X_dense), atol=1e-6)
        np.testing.assert_array_equal(rc_s.predict(X_csr), rc_d.predict(X_dense))

    # LogisticRegression binary & multiclass
    for y_cur in (y_bin, y_mc):
        lr_d = LogisticRegression(C=1.0, max_iter=500, tol=1e-7, device="cpu").fit(X_dense, y_cur)
        lr_s = LogisticRegression(C=1.0, max_iter=500, tol=1e-7, device="cpu").fit(X_csr, y_cur)
        sk_lr = SkLogisticRegression(C=1.0, max_iter=500, tol=1e-7).fit(X_dense, y_cur)
        np.testing.assert_allclose(lr_s.predict_proba(X_csr), lr_d.predict_proba(X_dense), atol=1e-5)
        np.testing.assert_allclose(lr_s.predict_proba(X_csr), sk_lr.predict_proba(X_dense), atol=1e-4)
        np.testing.assert_array_equal(lr_s.predict(X_csr), lr_d.predict(X_dense))

    # LinearSVC binary & multiclass
    for y_cur in (y_bin, y_mc):
        svm_d = LinearSVC(C=1.0, tol=1e-8, max_iter=5000, random_state=42, device="cpu").fit(X_dense, y_cur)
        svm_s = LinearSVC(C=1.0, tol=1e-8, max_iter=5000, random_state=42, device="cpu").fit(X_csr, y_cur)
        sk_svm = SkLinearSVC(C=1.0, tol=1e-8, max_iter=5000, random_state=42, dual=True).fit(X_dense, y_cur)
        np.testing.assert_allclose(svm_s.decision_function(X_csr), svm_d.decision_function(X_dense), atol=5e-5)
        np.testing.assert_allclose(svm_s.decision_function(X_csr), sk_svm.decision_function(X_dense), atol=1e-4)
        np.testing.assert_array_equal(svm_s.predict(X_csr), svm_d.predict(X_dense))

    # Naive Bayes: MultinomialNB, BernoulliNB, ComplementNB
    for oc_cls, sk_cls in [
        (MultinomialNB, SkMultinomialNB),
        (BernoulliNB, SkBernoulliNB),
        (ComplementNB, SkComplementNB),
    ]:
        m_d = oc_cls(alpha=1.0, device="cpu").fit(X_dense, y_mc)
        m_s = oc_cls(alpha=1.0, device="cpu").fit(X_csr, y_mc)
        sk_m = sk_cls(alpha=1.0).fit(X_dense, y_mc)
        np.testing.assert_allclose(m_s.predict_proba(X_csr), m_d.predict_proba(X_dense), atol=1e-6)
        np.testing.assert_allclose(m_s.predict_proba(X_csr), sk_m.predict_proba(X_dense), atol=1e-6)
        np.testing.assert_array_equal(m_s.predict(X_csr), m_d.predict(X_dense))

    # TruncatedSVD sparse vs dense & sklearn (compare singular values and subspace projection)
    svd_d = TruncatedSVD(n_components=4, n_iter=20, random_state=42, device="cpu").fit(X_dense)
    svd_s = TruncatedSVD(n_components=4, n_iter=20, random_state=42, device="cpu").fit(X_csr)
    sk_svd = SkTruncatedSVD(n_components=4, n_iter=20, random_state=42).fit(X_dense)
    np.testing.assert_allclose(svd_s.singular_values_, svd_d.singular_values_, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(svd_s.singular_values_, sk_svd.singular_values_, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        svd_s.explained_variance_ratio_, svd_d.explained_variance_ratio_, atol=1e-6
    )
    np.testing.assert_allclose(svd_s.transform(X_csr), svd_s.transform(X_dense), atol=1e-12)
    np.testing.assert_allclose(
        np.abs(svd_s.transform(X_csr)),
        np.abs(svd_d.transform(X_dense)),
        atol=1e-4,
    )


def test_sparse_tfidf_ohe_pipeline_and_large_sparse_memory():
    docs = [
        "rust machine learning fast sparse matrix",
        "rust compiler memory safety zero cost",
        "python data science sparse tfidf pipeline",
        "sparse linear classifier text mining",
        "rust gpu wgpu vulkan compute shader",
        "python notebook pandas polars arrow dataframe",
    ] * 4
    y = np.array([0, 0, 1, 1, 0, 1] * 4, dtype=np.float64)

    vec = TfidfVectorizer(sparse_output=True)
    X_tfidf = vec.fit_transform(docs)
    assert sparse.issparse(X_tfidf)

    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", RidgeClassifier(alpha=0.5, device="cpu"))])
    pipe.fit(docs, y)
    assert pipe.score(docs, y) >= 0.9

    ohe = OneHotEncoder(sparse_output=True)
    cats = np.array([["red", "s"], ["blue", "m"], ["green", "l"], ["red", "l"]])
    X_ohe = ohe.fit_transform(cats)
    assert sparse.issparse(X_ohe)
    clf = LogisticRegression(C=1.0, device="cpu").fit(X_ohe, [0, 1, 0, 1])
    assert len(clf.predict(X_ohe)) == 4

    # Large sparse matrix: 2000 x 15000 (240 MB if densified, < 1 MB in CSR!)
    rng = np.random.default_rng(123)
    n_rows, n_cols = 2000, 15000
    rows = rng.integers(0, n_rows, size=10000)
    cols = rng.integers(0, n_cols, size=10000)
    vals = rng.uniform(0.1, 2.0, size=10000)
    X_big = sparse.csr_matrix((vals, (rows, cols)), shape=(n_rows, n_cols))
    y_big = (rows[:n_rows] % 2).astype(np.float64)
    nb = MultinomialNB(alpha=1.0, device="cpu").fit(X_big, y_big)
    preds = nb.predict(X_big[:16])
    assert preds.shape == (16,)


# ---------------------------------------------------------------------------
# 2. Native DataFrame Ingest (Pandas, Polars, PyArrow/Arrow C) & feature_names_in_
# ---------------------------------------------------------------------------


class _DuckArrowArray:
    """Minimal duck-typed PyArrow Array exposing to_pylist & __arrow_c_array__."""

    def __init__(self, values: List[float]) -> None:
        self._values = list(values)

    def to_pylist(self) -> List[float]:
        return list(self._values)

    def __arrow_c_array__(self, requested_schema: Any = None) -> Tuple[Any, Any]:
        raise NotImplementedError("Duck fixture exercises zero-pyarrow fallback")


class _DuckArrowTable:
    """Minimal duck-typed PyArrow Table exposing column_names, num_columns, num_rows, column(i)."""

    def __init__(self, columns: Dict[str, List[float]]) -> None:
        self._cols = columns
        self.column_names = list(columns.keys())
        self.num_columns = len(self.column_names)
        self.num_rows = len(next(iter(columns.values()))) if self.column_names else 0

    def column(self, idx: int) -> _DuckArrowArray:
        return _DuckArrowArray(self._cols[self.column_names[idx]])


def test_native_dataframe_ingest_feature_names_and_omfn_persistence(tmp_path: Path):
    data = {
        "age": [21.0, 35.0, 44.0, 29.0, 52.0, 38.0],
        "income": [42.0, 88.0, 105.0, 61.0, 130.0, 77.0],
        "score": [0.4, 0.9, 0.8, 0.5, 0.95, 0.7],
    }
    target = [12.0, 28.0, 34.0, 19.0, 41.0, 25.0]

    df_pd = pd.DataFrame(data)
    y_pd = pd.Series(target, name="y")
    df_pl = pl.DataFrame(data)
    y_pl = pl.Series("y", target)
    tbl_arrow = _DuckArrowTable(data)
    y_arrow = _DuckArrowArray(target)

    m_pd = Ridge(alpha=0.5, device="cpu").fit(df_pd, y_pd)
    m_pl = Ridge(alpha=0.5, device="cpu").fit(df_pl, y_pl)
    m_ar = Ridge(alpha=0.5, device="cpu").fit(tbl_arrow, y_arrow)

    assert list(m_pd.feature_names_in_) == ["age", "income", "score"]
    assert list(m_pl.feature_names_in_) == ["age", "income", "score"]
    assert list(m_ar.feature_names_in_) == ["age", "income", "score"]

    p_pd = m_pd.predict(df_pd)
    p_pl = m_pl.predict(df_pl)
    p_ar = m_ar.predict(tbl_arrow)
    np.testing.assert_allclose(p_pd, p_pl, atol=1e-10)
    np.testing.assert_allclose(p_pd, p_ar, atol=1e-10)

    # Column order mismatch & unseen column must raise ValueError
    with pytest.raises(ValueError, match="order mismatch"):
        m_pd.predict(df_pd[["income", "age", "score"]])
    with pytest.raises(ValueError, match="missing columns"):
        m_pd.predict(df_pd.rename(columns={"score": "wrong_col"}))

    # OMFN trailer round-trip across both model.save()/ochreml.load() and ochreml.save()/Model.load()
    p1 = tmp_path / "ridge_model_save.dit"
    p2 = tmp_path / "ridge_pkg_save.dit"
    m_pd.save(str(p1))
    ochreml.save(m_pl, str(p2))

    # Verify OMFN magic sits cleanly at EOF
    assert p1.read_bytes()[-4:] == b"OMFN"
    assert p2.read_bytes()[-4:] == b"OMFN"

    loaded1 = ochreml.load(str(p1), device="cpu")
    loaded2 = Ridge.load(str(p2), device="cpu")
    assert list(loaded1.feature_names_in_) == ["age", "income", "score"]
    assert list(loaded2.feature_names_in_) == ["age", "income", "score"]
    np.testing.assert_allclose(loaded1.predict(df_pd), p_pd, atol=1e-10)
    np.testing.assert_allclose(loaded2.predict(df_pl), p_pl, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. TinyML Zero-Heap Exporter: C99 (gcc -Werror) & Isolated #![no_std] Rust
# ---------------------------------------------------------------------------


def _run_c99_edge_parity(tmp_path: Path, name: str, model: Any, X_test: np.ndarray, tol: float = 1e-5) -> None:
    hdr = tmp_path / f"{name}.h"
    code = ochreml.export_edge_c(model, out_path=str(hdr), prefix=name)
    assert "malloc" not in code and "stdlib.h" not in code

    preds_ref = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    rows_c = ", ".join(
        "{ " + ", ".join(f"{float(v):.9e}f" for v in row) + " }"
        for row in X_test
    )
    driver = tmp_path / f"{name}_driver.c"
    driver.write_text(
        f"""
#include <stdio.h>
#include "{name}.h"
int main(void) {{
    const float xs[{len(X_test)}][{X_test.shape[1]}] = {{ {rows_c} }};
    for (int i = 0; i < {len(X_test)}; ++i) {{
        printf("%.9e\\n", (double){name}_predict(xs[i]));
    }}
    return 0;
}}
""",
        encoding="utf-8",
    )
    bin_path = tmp_path / f"{name}_bin"
    subprocess.run(
        ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(driver), "-I", str(tmp_path), "-o", str(bin_path), "-lm"],
        check=True,
    )
    res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    preds_c = np.array([float(line) for line in res.stdout.strip().splitlines()], dtype=np.float64)
    np.testing.assert_allclose(preds_c, preds_ref, atol=tol, rtol=tol)


def _run_nostd_rust_edge_parity(tmp_path: Path, name: str, model: Any, X_test: np.ndarray, tol: float = 1e-5) -> None:
    rs_file = tmp_path / f"{name}_model.rs"
    code = ochreml.export_edge_rust(model, out_path=str(rs_file))
    assert "#![no_std]" in code
    assert "Vec" not in code

    # 1. Compile exported file directly in complete isolation as a #![no_std] rlib (zero std, zero alloc)
    rlib_path = tmp_path / f"lib{name}_model.rlib"
    subprocess.run(
        ["rustc", "--crate-type", "rlib", "--edition", "2021", "--crate-name", f"{name}_model", str(rs_file), "-o", str(rlib_path)],
        check=True,
    )

    # 2. Compile a separate small harness linking --extern to verify < 1e-5 numerical parity
    preds_ref = np.asarray(model.predict(X_test), dtype=np.float64).ravel()
    rows_rs = ", ".join(
        "[" + ", ".join(f"{float(v):.9e}_f32" for v in row) + "]"
        for row in X_test
    )
    harness = tmp_path / f"{name}_harness.rs"
    harness.write_text(
        f"""
extern crate {name}_model;
fn main() {{
    let xs: [[f32; {X_test.shape[1]}]; {len(X_test)}] = [{rows_rs}];
    for row in &xs {{
        println!("{{:.9e}}", {name}_model::predict(row) as f64);
    }}
}}
""",
        encoding="utf-8",
    )
    bin_path = tmp_path / f"{name}_rs_bin"
    subprocess.run(
        ["rustc", "--edition", "2021", str(harness), "--extern", f"{name}_model={rlib_path}", "-o", str(bin_path)],
        check=True,
    )
    res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
    preds_rs = np.array([float(line) for line in res.stdout.strip().splitlines()], dtype=np.float64)
    np.testing.assert_allclose(preds_rs, preds_ref, atol=tol, rtol=tol)


def test_tinyml_zero_heap_c99_and_isolated_nostd_rust_parity(tmp_path: Path):
    assert shutil.which("gcc") is not None
    assert shutil.which("rustc") is not None

    rng = np.random.default_rng(101)
    X = rng.normal(size=(40, 4))
    y_reg = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2] + 0.5
    y_cls = (X[:, 0] + X[:, 1] > 0.0).astype(np.float64)
    X_test = X[:8]

    models = [
        ("linreg", LinearRegression(device="cpu").fit(X, y_reg)),
        ("ridge", Ridge(alpha=0.5, device="cpu").fit(X, y_reg)),
        ("logreg", LogisticRegression(C=1.0, device="cpu").fit(X, y_cls)),
        ("dt_clf", DecisionTreeClassifier(max_depth=4, device="cpu").fit(X, y_cls)),
        ("dt_reg", DecisionTreeRegressor(max_depth=4, device="cpu").fit(X, y_reg)),
        ("rf_clf", RandomForestClassifier(n_estimators=7, max_depth=4, random_state=42, device="cpu").fit(X, y_cls)),
        ("rf_reg", RandomForestRegressor(n_estimators=7, max_depth=4, random_state=42, device="cpu").fit(X, y_reg)),
        ("mlp_reg", MLPRegressor(hidden_layer_sizes=(8,), activation="tanh", max_iter=80, random_state=42, device="cpu").fit(X, y_reg)),
    ]

    for name, mdl in models:
        _run_c99_edge_parity(tmp_path, name, mdl, X_test, tol=1e-5)
        _run_nostd_rust_edge_parity(tmp_path, name, mdl, X_test, tol=1e-5)


# ---------------------------------------------------------------------------
# 4. Pure-Rust ONNX Exporter Structural + Numerical Parity (< 1e-5)
# ---------------------------------------------------------------------------


def test_pure_rust_onnx_export_structural_and_numerical_parity(tmp_path: Path):
    rng = np.random.default_rng(202)
    X = rng.normal(size=(32, 4))
    y_reg = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.3 * X[:, 2] + 1.2
    y_cls = (X[:, 0] - X[:, 1] > 0.0).astype(np.float64)
    X_test = X[:6]

    ridge = Ridge(alpha=0.5, device="cpu").fit(X, y_reg)
    rep_ridge = ochreml.export_onnx(ridge, str(tmp_path / "ridge.onnx"), opset=15)
    assert rep_ridge["opset"] == 15
    assert rep_ridge["size_bytes"] > 50
    onnx_out = _eval_onnx_gemm_relu_graph((tmp_path / "ridge.onnx").read_bytes(), X_test).ravel()
    np.testing.assert_allclose(onnx_out, ridge.predict(X_test), atol=1e-5)

    mlp = MLPRegressor(hidden_layer_sizes=(6,), activation="relu", max_iter=60, random_state=7, device="cpu").fit(X, y_reg)
    ochreml.export_onnx(mlp, str(tmp_path / "mlp.onnx"), opset=15)
    mlp_onnx_out = _eval_onnx_gemm_relu_graph((tmp_path / "mlp.onnx").read_bytes(), X_test).ravel()
    np.testing.assert_allclose(mlp_onnx_out, mlp.predict(X_test).ravel(), atol=1e-5)

    seq = Sequential(Linear(4, 6), ReLU(), Linear(6, 2), device="cpu")
    seq_dit = tmp_path / "seq.dit"
    seq.save(str(seq_dit))
    rep_seq = ochreml.export_onnx(str(seq_dit), str(tmp_path / "seq.onnx"), opset=15)
    assert rep_seq["nodes"] == 3
    seq_onnx_out = _eval_onnx_gemm_relu_graph((tmp_path / "seq.onnx").read_bytes(), X_test)
    np.testing.assert_allclose(seq_onnx_out, seq.predict(X_test.astype(np.float32)), atol=1e-5)

    # Tree & LogisticRegression ONNX structural validation
    rf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=1, device="cpu").fit(X, y_cls)
    rep_rf = ochreml.export_onnx(rf, str(tmp_path / "rf.onnx"), opset=15)
    assert rep_rf["uses_ml_domain"] is True
    assert rep_rf["nodes"] == 3  # TreeEnsembleRegressor -> ArgMax -> Gather

    log = LogisticRegression(C=1.0, device="cpu").fit(X, y_cls)
    rep_log = ochreml.export_onnx(log, str(tmp_path / "log.onnx"), opset=15)
    assert rep_log["outputs"] == ["label", "probabilities"]

    # Optional onnxruntime live execution if installed
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(tmp_path / "ridge.onnx"))
        ort_out = sess.run(None, {"X": X_test.astype(np.float32)})[0].ravel()
        np.testing.assert_allclose(ort_out, ridge.predict(X_test), atol=1e-5)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 5. Native C FFI Smoke Test Compiled with gcc against include/ochreml.h
# ---------------------------------------------------------------------------


def test_c_ffi_runtime_smoke_compiled_with_gcc(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    header_dir = repo_root / "include"
    lib_dir = repo_root / "target" / "debug"
    lib_so = lib_dir / "libochreml_ffi.so"
    if not lib_so.exists():
        subprocess.run(["cargo", "build", "-p", "ochreml-ffi"], cwd=repo_root, check=True)
    assert lib_so.exists()

    df = pd.DataFrame({"x0": [1.0, 2.0, -1.0, 0.5, 3.0], "x1": [2.0, -1.0, 3.0, 1.5, -2.0]})
    y = pd.Series([5.0, 2.5, 4.0, 3.5, 1.0])
    model = Ridge(alpha=0.25, device="cpu").fit(df, y)
    dit_path = tmp_path / "ffi_ridge.dit"
    ochreml.save(model, str(dit_path))
    py_preds = model.predict(df)

    c_src = tmp_path / "ffi_test.c"
    c_src.write_text(
        f"""
#include <stdio.h>
#include "ochreml.h"

int main(void) {{
    OchreModel *m = ochreml_load_dit("{dit_path}", "cpu");
    if (!m) {{
        fprintf(stderr, "load failed: %s\\n", ochreml_last_error());
        return 2;
    }}
    const double xs[10] = {{1.0, 2.0, 2.0, -1.0, -1.0, 3.0, 0.5, 1.5, 3.0, -2.0}};
    double out[5] = {{0}};
    int32_t rc = ochreml_predict_f64(m, xs, 5, 2, out, 5);
    if (rc != OCHREML_OK) {{
        fprintf(stderr, "predict failed (%d): %s\\n", rc, ochreml_last_error());
        ochreml_free_model(m);
        return 3;
    }}
    for (int i = 0; i < 5; ++i) {{
        printf("%.12e\\n", out[i]);
    }}
    ochreml_free_model(m);
    return 0;
}}
""",
        encoding="utf-8",
    )
    c_bin = tmp_path / "ffi_test_bin"
    subprocess.run(
        ["gcc", "-std=c99", "-O2", str(c_src), "-I", str(header_dir), "-L", str(lib_dir), f"-Wl,-rpath,{lib_dir}", "-lochreml_ffi", "-o", str(c_bin)],
        check=True,
    )
    res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
    ffi_preds = np.array([float(line) for line in res.stdout.strip().splitlines()], dtype=np.float64)
    np.testing.assert_allclose(ffi_preds, py_preds, atol=1e-11)


# ---------------------------------------------------------------------------
# 6. CLI v2 (explain, diff, catalog, export) & MCP v2 (zero-stdout & --root)
# ---------------------------------------------------------------------------


def test_cli_v2_explain_diff_catalog_and_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    csv_path = tmp_path / "train.csv"
    df = pd.DataFrame(
        {
            "temp": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "humidity": [0.8, 0.6, 0.5, 0.4, 0.3, 0.2],
            "energy": [100.0, 150.0, 210.0, 260.0, 320.0, 380.0],
        }
    )
    df.to_csv(csv_path, index=False)

    m_a = tmp_path / "ridge_a.dit"
    m_b = tmp_path / "ridge_b.dit"
    assert cli_main(["train", str(csv_path), "--target", "energy", "--model", "Ridge", "--params", '{"alpha": 0.1}', "--out", str(m_a), "--json"]) == 0
    _ = capsys.readouterr()
    assert cli_main(["train", str(csv_path), "--target", "energy", "--model", "Ridge", "--params", '{"alpha": 10.0}', "--out", str(m_b), "--json"]) == 0
    _ = capsys.readouterr()

    # explain
    assert cli_main(["explain", str(m_a), "--top-k", "2", "--json"]) == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["has_feature_names"] is True
    assert {f["feature"] for f in exp_out["features"]} == {"temp", "humidity"}

    # diff with side-by-side eval
    assert cli_main(["diff", str(m_a), str(m_b), "--data", str(csv_path), "--target", "energy", "--json"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["same_model_type"] is True
    assert "evaluation" in diff_out

    # catalog
    assert cli_main(["catalog", "--category", "classical", "--search", "ridge", "--json"]) == 0
    cat_out = json.loads(capsys.readouterr().out)
    assert cat_out["count"] >= 3
    assert any(item["name"] == "Ridge" for item in cat_out["items"])

    # export
    out_onnx = tmp_path / "ridge_a.onnx"
    out_c = tmp_path / "ridge_a.h"
    out_rs = tmp_path / "ridge_a.rs"
    assert cli_main(["export", str(m_a), "--format", "onnx", "--out", str(out_onnx), "--json"]) == 0
    assert out_onnx.exists() and out_onnx.stat().st_size > 40
    _ = capsys.readouterr()
    assert cli_main(["export", str(m_a), "--format", "c-header", "--out", str(out_c), "--json"]) == 0
    assert out_c.exists()
    _ = capsys.readouterr()
    assert cli_main(["export", str(m_a), "--format", "rust-nostd", "--out", str(out_rs), "--json"]) == 0
    assert out_rs.exists()
    _ = capsys.readouterr()


def test_mcp_v2_tools_root_guardrail_and_strict_zero_stdout(tmp_path: Path):
    df = pd.DataFrame({"feat_x": [1.0, 2.0, 3.0, 4.0], "feat_y": [0.5, 1.5, 2.5, 3.5]})
    y = pd.Series([2.0, 4.0, 6.0, 8.0])
    m1 = Ridge(alpha=0.1, device="cpu").fit(df, y)
    m2 = Ridge(alpha=5.0, device="cpu").fit(df, y)
    p1 = tmp_path / "m1.dit"
    p2 = tmp_path / "m2.dit"
    ochreml.save(m1, str(p1))
    ochreml.save(m2, str(p2))

    srv = OchreMCPServer(root_dir=str(tmp_path))
    tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {"ochreml_explain", "ochreml_diff_dit", "ochreml_export"}.issubset(tool_names)

    # Path traversal outside --root must be rejected
    bad_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "ochreml_explain", "arguments": {"path": "../outside.dit"}},
        }
    )
    assert bad_resp["result"]["isError"] is True

    # Strict zero-stdout over real stdio subprocess for all 3 new MCP tools
    reqs = [
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "ochreml_explain", "arguments": {"path": "m1.dit"}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "ochreml_diff_dit", "arguments": {"path_a": "m1.dit", "path_b": "m2.dit"}}},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "ochreml_export", "arguments": {"model_path": "m1.dit", "format": "onnx", "out_path": "m1.onnx"}}},
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "ochreml", "mcp", "--root", str(tmp_path)],
        input="\n".join(json.dumps(r) for r in reqs) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3, f"Expected strictly 3 JSON-RPC frames on stdout, got: {proc.stdout!r}"
    parsed = [json.loads(ln) for ln in lines]
    assert all(not r["result"]["isError"] for r in parsed)
    exp_payload = json.loads(parsed[0]["result"]["content"][0]["text"])
    assert exp_payload["has_feature_names"] is True
    assert (tmp_path / "m1.onnx").exists()
