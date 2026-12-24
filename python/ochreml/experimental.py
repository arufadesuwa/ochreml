"""
OchreML Experimental Algorithms Submodule (`ochreml.experimental`) (＾▽＾)

.. warning::
   **Experimental — Exclusive to OchreML `v1.0.1a5`.**
   The estimators in this module (`ResoHDClassifier`, `ResoHDRegressor`,
   `EntroSketchClassifier`, and `EntroSketchAnomalyDetector`) are experimental
   research algorithms shipped exclusively in OchreML `v1.0.1a5`. APIs,
   hyperparameters, and `.dit` binary tags (`130..133`) are experimental and
   may not be present in subsequent releases.

Powered by native pure-Rust cores with Rayon parallelism, zero required Python
dependencies, and native `.dit` persistence (*≧ω≦*).
"""

from __future__ import annotations

import array as _array
import math
import re
from typing import Any, List, Optional, Sequence, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None

from ._ochreml import experimental as _rust_exp
from ._utils import (
    attach_feature_names,
    read_dit_stripped,
    record_feature_names,
    save_dit_with_metadata,
    to_target_vector,
)

__all__ = [
    "ResoHDClassifier",
    "ResoHDRegressor",
    "EntroSketchClassifier",
    "EntroSketchAnomalyDetector",
    "encode_signal_to_bytes",
]

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _get_default_device() -> str:
    from . import get_default_device

    return get_default_device()


def _validate_dit_path(path: str) -> str:
    path_str = str(path)
    if not path_str.strip().lower().endswith(".dit"):
        raise ValueError(
            f"Invalid file extension for '{path_str}'. Model files must use the '.dit' extension ( >_< )"
        )
    return path_str


def _to_output_array(values: Any) -> Any:
    if _np is not None:
        return _np.asarray(values, dtype=_np.float64)
    return values


def _is_numeric_scalar(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    if _np is not None and isinstance(v, (_np.integer, _np.floating)):
        return True
    return False


def _try_tabular_buffer(X: Any) -> Optional[Tuple[Any, int, int]]:
    """
    Detect 2D numeric tabular inputs (NumPy 2D numeric array, DataFrame, or 2D list of numbers)
    and return `(contiguous_f64_buffer, n_rows, n_cols)`, or `None` for schema-free inputs (o´∀｀o).
    """
    if _np is not None and isinstance(X, _np.ndarray):
        if X.ndim == 2 and _np.issubdtype(X.dtype, _np.number):
            arr = _np.ascontiguousarray(X, dtype=_np.float64)
            return arr, int(arr.shape[0]), int(arr.shape[1])
        return None

    # Pandas / Polars / PyArrow DataFrames
    if hasattr(X, "to_numpy") and hasattr(X, "columns"):
        if _np is not None:
            arr = _np.ascontiguousarray(X.to_numpy(dtype=_np.float64), dtype=_np.float64)
            if arr.ndim == 2:
                return arr, int(arr.shape[0]), int(arr.shape[1])

    if isinstance(X, (list, tuple)) and len(X) > 0:
        first = X[0]
        if isinstance(first, (list, tuple)) and len(first) > 0 and all(_is_numeric_scalar(v) for v in first):
            cols = len(first)
            if all(isinstance(row, (list, tuple)) and len(row) == cols and all(_is_numeric_scalar(v) for v in row) for row in X):
                rows = len(X)
                if _np is not None:
                    arr = _np.asarray(X, dtype=_np.float64)
                    return _np.ascontiguousarray(arr), rows, cols
                flat = _array.array("d", (float(v) for row in X for v in row))
                return flat, rows, cols
    return None


def _extract_atoms_v31(
    obj: Any,
    prefix: str,
    out: List[Tuple[str, bool, float, str]],
) -> None:
    """Schema-free recursive atom extraction for ResoHD v3.2 (zero external deps)."""
    if obj is None:
        return
    if isinstance(obj, bool):
        out.append((prefix, False, 0.0, "T" if obj else "F"))
        return
    if _is_numeric_scalar(obj):
        v = float(obj)
        if math.isfinite(v):
            out.append((prefix, True, v, ""))
        return
    if isinstance(obj, (bytes, bytearray)):
        n = len(obj)
        out.append((f"{prefix}#len", True, float(n), ""))
        step = max(1, n // 64)
        seen = set()
        for i in range(0, max(0, n - 2), step):
            sh = bytes(obj[i : i + 3]).hex()
            if sh not in seen:
                seen.add(sh)
                out.append((f"{prefix}[b3={sh}]", False, 0.0, "1"))
        return
    if isinstance(obj, str):
        if len(obj) <= 32 and " " not in obj and "\n" not in obj:
            out.append((prefix, False, 0.0, obj))
        else:
            tokens = _WORD_RE.findall(obj.lower())[:512]
            out.append((f"{prefix}#wlen", True, float(len(tokens)), ""))
            for tok in set(tokens):
                out.append((f"{prefix}[w1={tok}]", False, 0.0, "1"))
            seen_bg = set()
            for i in range(min(len(tokens) - 1, 256)):
                bg = f"{tokens[i]}_{tokens[i + 1]}"
                if bg not in seen_bg:
                    seen_bg.add(bg)
                    out.append((f"{prefix}[w2={bg}]", False, 0.0, "1"))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            child = f"{prefix}.{k}" if prefix else str(k)
            _extract_atoms_v31(v, child, out)
        return
    if isinstance(obj, (set, frozenset)):
        out.append((f"{prefix}#slen", True, float(len(obj)), ""))
        for e in obj:
            if isinstance(e, (str, int, bool)):
                out.append((f"{prefix}{{{e}}}", False, 0.0, "1"))
            else:
                _extract_atoms_v31(e, f"{prefix}{{}}", out)
        return
    if _np is not None and isinstance(obj, _np.ndarray):
        flat = obj.ravel()
        for idx, v in enumerate(flat):
            fv = float(v)
            if math.isfinite(fv):
                k = f"{prefix}[{idx}]" if prefix else f"f{idx}"
                out.append((k, True, fv, ""))
        return
    if isinstance(obj, (list, tuple)):
        n = len(obj)
        out.append((f"{prefix}#len", True, float(n), ""))
        if n == 0:
            return
        if all(_is_numeric_scalar(x) for x in obj):
            vals = [float(x) for x in obj if math.isfinite(float(x))]
            if vals:
                if prefix == "":
                    for idx, x in enumerate(obj):
                        fv = float(x)
                        if math.isfinite(fv):
                            out.append((f"f{idx}", True, fv, ""))
                else:
                    mean_v = sum(vals) / len(vals)
                    var_v = sum((x - mean_v) ** 2 for x in vals) / len(vals)
                    out.append((f"{prefix}#mean", True, mean_v, ""))
                    out.append((f"{prefix}#std", True, math.sqrt(var_v), ""))
                    out.append((f"{prefix}#min", True, min(vals), ""))
                    out.append((f"{prefix}#max", True, max(vals), ""))
                    if len(vals) >= 2:
                        out.append((f"{prefix}#diff", True, vals[-1] - vals[0], ""))
            return
        limit = min(n, 64)
        seen_t = set()
        seen_b = set()
        for i in range(limit):
            e = obj[i]
            if isinstance(e, (str, int, bool)):
                if e not in seen_t:
                    seen_t.add(e)
                    out.append((f"{prefix}[tok={e}]", False, 0.0, "1"))
                if i + 1 < limit and isinstance(obj[i + 1], (str, int, bool)):
                    bg = f"{e}->{obj[i + 1]}"
                    if bg not in seen_b:
                        seen_b.add(bg)
                        out.append((f"{prefix}[bg={bg}]", False, 0.0, "1"))
            else:
                _extract_atoms_v31(e, f"{prefix}[{i}]", out)
        return
    out.append((prefix, False, 0.0, str(obj)))


def _samples_to_resohd_atoms(X: Sequence[Any]) -> List[List[Tuple[str, bool, float, str]]]:
    records: List[List[Tuple[str, bool, float, str]]] = []
    for sample in X:
        atoms: List[Tuple[str, bool, float, str]] = []
        _extract_atoms_v31(sample, "", atoms)
        records.append(atoms)
    return records


def _extract_entrosketch_dict_atoms(
    obj: Any,
    prefix: str,
    out: List[Tuple[str, bool, float, str]],
) -> None:
    """Deterministic key-sorted atom extraction for EntroSketch nested dict/JSON records."""
    if obj is None:
        return
    if isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            child = f"{prefix}.{k}" if prefix else str(k)
            _extract_entrosketch_dict_atoms(obj[k], child, out)
        return
    if isinstance(obj, bool):
        out.append((prefix, False, 0.0, "T" if obj else "F"))
        return
    if _is_numeric_scalar(obj):
        fv = float(obj)
        if math.isfinite(fv):
            out.append((prefix, True, fv, ""))
        return
    if isinstance(obj, (bytes, bytearray)):
        out.append((prefix, False, 0.0, bytes(obj).hex()))
        return
    if isinstance(obj, str):
        out.append((prefix, False, 0.0, obj))
        return
    if isinstance(obj, (set, frozenset)):
        for item in sorted(obj, key=str)[:64]:
            _extract_entrosketch_dict_atoms(item, prefix, out)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj[:64]:
            _extract_entrosketch_dict_atoms(item, prefix, out)
        return
    out.append((prefix, False, 0.0, str(obj)))


def encode_signal_to_bytes(signal: Sequence[float]) -> bytes:
    """
    Encode a 1D continuous waveform into interleaved Delta-Bytes (amplitude, d1, d2) (o´∀｀o).

    .. warning::
       Experimental helper available exclusively in OchreML `v1.0.1a5`.
    """
    vals = [float(v) for v in signal]
    return bytes(_rust_exp.py_encode_signal_to_bytes(vals))


def _prepare_entrosketch_input(X: Any, max_bytes: int) -> Tuple[str, Any]:
    """
    Classify input into one of 3 native Rust fast-paths:
      - `("buffer", (buf, rows, cols))` for 2D numeric tabular matrices
      - `("atoms", records)` for sequences of dicts/JSON records
      - `("bytes", docs)` for raw bytes, raw str, 1D waveforms, or `("signal", arr)`
    """
    tab = _try_tabular_buffer(X)
    if tab is not None:
        return "buffer", tab

    seq = list(X)
    if len(seq) > 0 and isinstance(seq[0], dict):
        records: List[List[Tuple[str, bool, float, str]]] = []
        for rec in seq:
            atoms: List[Tuple[str, bool, float, str]] = []
            _extract_entrosketch_dict_atoms(rec, "", atoms)
            records.append(atoms)
        return "atoms", records

    docs: List[bytes] = []
    for item in seq:
        if isinstance(item, (bytes, bytearray)):
            docs.append(bytes(item[:max_bytes]))
        elif isinstance(item, str):
            docs.append(item.encode("utf-8", errors="ignore")[:max_bytes])
        elif isinstance(item, tuple) and len(item) == 2 and item[0] == "signal":
            docs.append(encode_signal_to_bytes(item[1])[:max_bytes])
        elif _np is not None and isinstance(item, _np.ndarray) and item.ndim == 1:
            docs.append(encode_signal_to_bytes(item.tolist())[:max_bytes])
        elif isinstance(item, (list, tuple)) and len(item) > 0 and all(_is_numeric_scalar(v) for v in item):
            docs.append(encode_signal_to_bytes(item)[:max_bytes])
        else:
            docs.append(str(item).encode("utf-8", errors="ignore")[:max_bytes])
    return "bytes", docs


# ============================================================================
# ResoHDClassifier & ResoHDRegressor (v3.2) (*≧ω≦*)
# ============================================================================


class ResoHDClassifier:
    """
    Resonant Boosted Hyperdimensional Classifier (`ResoHD v3.2`) (*≧ω≦*).

    .. warning::
       **Experimental — Exclusive to OchreML `v1.0.1a5`.**
       This estimator is an experimental research algorithm shipped only in
       OchreML `v1.0.1a5`.

    Accepts both dense 2D numeric tabular arrays and schema-free records
    (nested JSON dicts, sets, raw bytes, text, variable-length lists) with
    64-knot Quantile-Normal X-outlier immunity, adaptive 1st/2nd/3rd-order
    Leave-One-Out Holographic Interaction Resonance (LOO-HIR), exact Hat-Matrix
    LOO-CV, pure-noise rejection (`n_stages_ == 0`), online `partial_fit`, and
    native `.dit` persistence (＾▽＾).
    """

    def __init__(
        self,
        n_stages: int = 8,
        probe_dim: int = 256,
        probe_dim_3rd: int = 512,
        stage_dim: int = 256,
        z_threshold: float = 2.0,
        bonferroni_scale: float = 1.20,
        enable_3rd_order: bool = True,
        top_k_keys: Optional[int] = None,
        use_nonlinear_mix: bool = True,
        use_linear_skip: bool = True,
        max_skip_keys: int = 64,
        max_probe_samples: int = 4096,
        max_loo_samples: int = 12000,
        chunk_size: int = 8192,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.n_stages = n_stages
        self.probe_dim = probe_dim
        self.probe_dim_3rd = probe_dim_3rd
        self.stage_dim = stage_dim
        self.z_threshold = z_threshold
        self.bonferroni_scale = bonferroni_scale
        self.enable_3rd_order = enable_3rd_order
        self.top_k_keys = top_k_keys
        self.use_nonlinear_mix = use_nonlinear_mix
        self.use_linear_skip = use_linear_skip
        self.max_skip_keys = max_skip_keys
        self.max_probe_samples = max_probe_samples
        self.max_loo_samples = max_loo_samples
        self.chunk_size = chunk_size
        self.seed = seed
        self.device = device or _get_default_device()
        self._model = _rust_exp.ResoHDClassifier(
            n_stages=n_stages,
            probe_dim=probe_dim,
            probe_dim_3rd=probe_dim_3rd,
            stage_dim=stage_dim,
            z_threshold=z_threshold,
            bonferroni_scale=bonferroni_scale,
            enable_3rd_order=enable_3rd_order,
            top_k_keys=top_k_keys,
            use_nonlinear_mix=use_nonlinear_mix,
            use_linear_skip=use_linear_skip,
            max_skip_keys=max_skip_keys,
            max_probe_samples=max_probe_samples,
            max_loo_samples=max_loo_samples,
            chunk_size=chunk_size,
            seed=seed,
            device=self.device,
        )

    def fit(self, X: Any, y: Any) -> "ResoHDClassifier":
        """Fit `ResoHDClassifier` on tabular numeric arrays or arbitrary schema-free records (＾▽＾)."""
        y_vec = [float(v) for v in to_target_vector(y)]
        tab = _try_tabular_buffer(X)
        if tab is not None:
            record_feature_names(self, X)
            buf, rows, cols = tab
            self._model.fit_buffer(buf, rows, cols, y_vec)
        else:
            atoms = _samples_to_resohd_atoms(X)
            self._model.fit_atoms(atoms, y_vec)
        return self

    def partial_fit(self, X: Any, y: Any, forgetting_factor: float = 0.75) -> "ResoHDClassifier":
        """Online exponential-forgetting update for concept drift adaptation (o´∀｀o)."""
        y_vec = [float(v) for v in to_target_vector(y)]
        tab = _try_tabular_buffer(X)
        if tab is not None:
            buf, rows, cols = tab
            self._model.partial_fit_buffer(buf, rows, cols, y_vec, float(forgetting_factor))
        else:
            atoms = _samples_to_resohd_atoms(X)
            self._model.partial_fit_atoms(atoms, y_vec, float(forgetting_factor))
        return self

    def predict_proba(self, X: Any) -> Any:
        """Predict class probabilities `(n_samples, n_classes)`."""
        tab = _try_tabular_buffer(X)
        if tab is not None:
            buf, rows, cols = tab
            res = self._model.predict_proba_buffer(buf, rows, cols)
        else:
            res = self._model.predict_proba_atoms(_samples_to_resohd_atoms(X))
        return _to_output_array(res)

    def predict(self, X: Any) -> Any:
        """Predict class labels."""
        tab = _try_tabular_buffer(X)
        if tab is not None:
            buf, rows, cols = tab
            res = self._model.predict_buffer(buf, rows, cols)
        else:
            res = self._model.predict_atoms(_samples_to_resohd_atoms(X))
        return _to_output_array(res)

    def score(self, X: Any, y: Any) -> float:
        """Return classification accuracy on `(X, y)`."""
        preds = list(self.predict(X))
        y_true = [float(v) for v in to_target_vector(y)]
        if not y_true:
            return 0.0
        correct = sum(1 for a, b in zip(preds, y_true) if abs(float(a) - b) < 1e-9)
        return correct / len(y_true)

    def top_resonant_keys(self, k: int = 8) -> List[Tuple[str, float, float, float]]:
        """Return top-`k` resonant keys as `(key, z1, z2, z3)` tuples."""
        return list(self._model.top_resonant_keys(int(k)))

    def to(self, device: str) -> "ResoHDClassifier":
        self.device = device
        self._model.set_device(device)
        return self

    def to_dit_bytes(self) -> bytes:
        return bytes(self._model.to_bytes())

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self.to_dit_bytes(), self)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> "ResoHDClassifier":
        target_dev = device or _get_default_device()
        obj = cls.__new__(cls)
        obj.device = target_dev
        obj._model = _rust_exp.ResoHDClassifier.from_bytes(bytes(data), target_dev)
        return obj

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "ResoHDClassifier":
        data, names = read_dit_stripped(_validate_dit_path(path))
        obj = cls.from_dit_bytes(data, device=device)
        return attach_feature_names(obj, names)

    @property
    def classes_(self) -> Any:
        return _to_output_array(self._model.classes_)

    @property
    def n_stages_(self) -> int:
        return int(self._model.n_stages_)

    @property
    def signal_detected_(self) -> bool:
        return bool(self._model.signal_detected_)

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_


class ResoHDRegressor:
    """
    Resonant Boosted Hyperdimensional Regressor (`ResoHD v3.2`) (*≧ω≦*).

    .. warning::
       **Experimental — Exclusive to OchreML `v1.0.1a5`.**
       This estimator is an experimental research algorithm shipped only in
       OchreML `v1.0.1a5`.

    Defaults to `loss="huber"` (median baseline, MAD scaling, Huber-clipped HIR,
    weighted IRLS normal equation, and exact weighted Hat-Matrix LOO Huber loss)
    for simultaneous X-outlier and y-outlier immunity, with `loss="mse"` also
    supported (＾▽＾).
    """

    def __init__(
        self,
        loss: str = "huber",
        huber_k: float = 1.35,
        loo_min_rel_gain: float = 2e-3,
        n_stages: int = 8,
        probe_dim: int = 256,
        probe_dim_3rd: int = 512,
        stage_dim: int = 256,
        z_threshold: float = 2.0,
        bonferroni_scale: float = 1.20,
        enable_3rd_order: bool = True,
        top_k_keys: Optional[int] = None,
        use_nonlinear_mix: bool = True,
        use_linear_skip: bool = True,
        max_skip_keys: int = 64,
        max_probe_samples: int = 4096,
        max_loo_samples: int = 12000,
        chunk_size: int = 8192,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.loss = loss
        self.huber_k = huber_k
        self.loo_min_rel_gain = loo_min_rel_gain
        self.n_stages = n_stages
        self.probe_dim = probe_dim
        self.probe_dim_3rd = probe_dim_3rd
        self.stage_dim = stage_dim
        self.z_threshold = z_threshold
        self.bonferroni_scale = bonferroni_scale
        self.enable_3rd_order = enable_3rd_order
        self.top_k_keys = top_k_keys
        self.use_nonlinear_mix = use_nonlinear_mix
        self.use_linear_skip = use_linear_skip
        self.max_skip_keys = max_skip_keys
        self.max_probe_samples = max_probe_samples
        self.max_loo_samples = max_loo_samples
        self.chunk_size = chunk_size
        self.seed = seed
        self.device = device or _get_default_device()
        self._model = _rust_exp.ResoHDRegressor(
            loss=loss,
            huber_k=huber_k,
            loo_min_rel_gain=loo_min_rel_gain,
            n_stages=n_stages,
            probe_dim=probe_dim,
            probe_dim_3rd=probe_dim_3rd,
            stage_dim=stage_dim,
            z_threshold=z_threshold,
            bonferroni_scale=bonferroni_scale,
            enable_3rd_order=enable_3rd_order,
            top_k_keys=top_k_keys,
            use_nonlinear_mix=use_nonlinear_mix,
            use_linear_skip=use_linear_skip,
            max_skip_keys=max_skip_keys,
            max_probe_samples=max_probe_samples,
            max_loo_samples=max_loo_samples,
            chunk_size=chunk_size,
            seed=seed,
            device=self.device,
        )

    def fit(self, X: Any, y: Any) -> "ResoHDRegressor":
        """Fit `ResoHDRegressor` on tabular numeric arrays or schema-free records (＾▽＾)."""
        y_vec = [float(v) for v in to_target_vector(y)]
        tab = _try_tabular_buffer(X)
        if tab is not None:
            record_feature_names(self, X)
            buf, rows, cols = tab
            self._model.fit_buffer(buf, rows, cols, y_vec)
        else:
            atoms = _samples_to_resohd_atoms(X)
            self._model.fit_atoms(atoms, y_vec)
        return self

    def partial_fit(self, X: Any, y: Any, forgetting_factor: float = 0.75) -> "ResoHDRegressor":
        """Online exponential-forgetting update for concept drift adaptation (o´∀｀o)."""
        y_vec = [float(v) for v in to_target_vector(y)]
        tab = _try_tabular_buffer(X)
        if tab is not None:
            buf, rows, cols = tab
            self._model.partial_fit_buffer(buf, rows, cols, y_vec, float(forgetting_factor))
        else:
            atoms = _samples_to_resohd_atoms(X)
            self._model.partial_fit_atoms(atoms, y_vec, float(forgetting_factor))
        return self

    def predict(self, X: Any) -> Any:
        """Predict continuous target values."""
        tab = _try_tabular_buffer(X)
        if tab is not None:
            buf, rows, cols = tab
            res = self._model.predict_buffer(buf, rows, cols)
        else:
            res = self._model.predict_atoms(_samples_to_resohd_atoms(X))
        return _to_output_array(res)

    def score(self, X: Any, y: Any) -> float:
        """Return coefficient of determination R^2 on `(X, y)`."""
        preds = [float(v) for v in self.predict(X)]
        y_true = [float(v) for v in to_target_vector(y)]
        if not y_true:
            return 0.0
        mean_y = sum(y_true) / len(y_true)
        ss_res = sum((a - b) ** 2 for a, b in zip(y_true, preds))
        ss_tot = sum((a - mean_y) ** 2 for a in y_true)
        if ss_tot <= 1e-18:
            return 1.0 if ss_res <= 1e-18 else 0.0
        return 1.0 - ss_res / ss_tot

    def top_resonant_keys(self, k: int = 8) -> List[Tuple[str, float, float, float]]:
        """Return top-`k` resonant keys as `(key, z1, z2, z3)` tuples."""
        return list(self._model.top_resonant_keys(int(k)))

    def to(self, device: str) -> "ResoHDRegressor":
        self.device = device
        self._model.set_device(device)
        return self

    def to_dit_bytes(self) -> bytes:
        return bytes(self._model.to_bytes())

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self.to_dit_bytes(), self)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> "ResoHDRegressor":
        target_dev = device or _get_default_device()
        obj = cls.__new__(cls)
        obj.device = target_dev
        obj._model = _rust_exp.ResoHDRegressor.from_bytes(bytes(data), target_dev)
        obj.loss = obj._model.loss
        return obj

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "ResoHDRegressor":
        data, names = read_dit_stripped(_validate_dit_path(path))
        obj = cls.from_dit_bytes(data, device=device)
        return attach_feature_names(obj, names)

    @property
    def n_stages_(self) -> int:
        return int(self._model.n_stages_)

    @property
    def signal_detected_(self) -> bool:
        return bool(self._model.signal_detected_)

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_


# ============================================================================
# EntroSketchClassifier & EntroSketchAnomalyDetector (*≧ω≦*)
# ============================================================================


class EntroSketchClassifier:
    """
    Linear-Time Multi-Order Byte/Entropy Context-Sketch Classifier (`EntroSketch`) (*≧ω≦*).

    .. warning::
       **Experimental — Exclusive to OchreML `v1.0.1a5`.**
       This estimator is an experimental research algorithm shipped only in
       OchreML `v1.0.1a5`.

    Replaces `O(N^2)` compression-based kNN (`gzip+kNN`) with an `O(N)` fixed-memory
    2-Hash Count-Min Multi-Order PPM sketch per class, exact document-level LOO
    calibration, unbiased class-vs-other Shannon MDL pure-noise rejection, Dual-Grid
    Quantile Byte Coding for continuous numeric/JSON fields, Delta-Bytes for 1D
    waveforms, and built-in unsupervised `anomaly_score()` (＾▽＾).
    """

    def __init__(
        self,
        max_order: int = 5,
        sketch_bits: int = 18,
        numeric_aware: bool = True,
        max_bytes: int = 8192,
        calibrate: bool = True,
        mdl_z_threshold: float = 2.5,
        device: Optional[str] = None,
    ) -> None:
        self.max_order = max_order
        self.sketch_bits = sketch_bits
        self.numeric_aware = numeric_aware
        self.max_bytes = max_bytes
        self.calibrate = calibrate
        self.mdl_z_threshold = mdl_z_threshold
        self.device = device or _get_default_device()
        self._model = _rust_exp.EntroSketchClassifier(
            max_order=max_order,
            sketch_bits=sketch_bits,
            numeric_aware=numeric_aware,
            max_bytes=max_bytes,
            calibrate=calibrate,
            mdl_z_threshold=mdl_z_threshold,
            device=self.device,
        )

    def fit(self, X: Any, y: Any) -> "EntroSketchClassifier":
        """Fit `EntroSketchClassifier` on raw bytes, text, 1D waveforms, dicts/JSON, or 2D arrays (＾▽＾)."""
        y_vec = [float(v) for v in to_target_vector(y)]
        mode, payload = _prepare_entrosketch_input(X, self.max_bytes)
        if mode == "buffer":
            record_feature_names(self, X)
            buf, rows, cols = payload
            self._model.fit_buffer(buf, rows, cols, y_vec)
        elif mode == "atoms":
            self._model.fit_atoms(payload, y_vec)
        else:
            self._model.fit_bytes(payload, y_vec)
        return self

    def partial_fit(self, X: Any, y: Any) -> "EntroSketchClassifier":
        """Single-pass `O(bytes)` online streaming sketch update (o´∀｀o)."""
        y_vec = [float(v) for v in to_target_vector(y)]
        mode, payload = _prepare_entrosketch_input(X, self.max_bytes)
        if mode == "buffer":
            buf, rows, cols = payload
            self._model.partial_fit_buffer(buf, rows, cols, y_vec)
        elif mode == "atoms":
            self._model.partial_fit_atoms(payload, y_vec)
        else:
            self._model.partial_fit_bytes(payload, y_vec)
        return self

    def predict_proba(self, X: Any) -> Any:
        """Predict class probabilities `(n_samples, n_classes)`."""
        mode, payload = _prepare_entrosketch_input(X, self.max_bytes)
        if mode == "buffer":
            buf, rows, cols = payload
            res = self._model.predict_proba_buffer(buf, rows, cols)
        elif mode == "atoms":
            res = self._model.predict_proba_atoms(payload)
        else:
            res = self._model.predict_proba_bytes(payload)
        return _to_output_array(res)

    def predict(self, X: Any) -> Any:
        """Predict class labels."""
        mode, payload = _prepare_entrosketch_input(X, self.max_bytes)
        if mode == "buffer":
            buf, rows, cols = payload
            res = self._model.predict_buffer(buf, rows, cols)
        elif mode == "atoms":
            res = self._model.predict_atoms(payload)
        else:
            res = self._model.predict_bytes(payload)
        return _to_output_array(res)

    def score(self, X: Any, y: Any) -> float:
        """Return classification accuracy on `(X, y)`."""
        preds = list(self.predict(X))
        y_true = [float(v) for v in to_target_vector(y)]
        if not y_true:
            return 0.0
        correct = sum(1 for a, b in zip(preds, y_true) if abs(float(a) - b) < 1e-9)
        return correct / len(y_true)

    def anomaly_score(self, X: Any, window_size: int = 16) -> Any:
        """Compute unsupervised combined global + local surprise Bits-Per-Byte score."""
        mode, payload = _prepare_entrosketch_input(X, self.max_bytes)
        w = int(window_size)
        if mode == "buffer":
            buf, rows, cols = payload
            res = self._model.anomaly_score_buffer(buf, rows, cols, w)
        elif mode == "atoms":
            res = self._model.anomaly_score_atoms(payload, w)
        else:
            res = self._model.anomaly_score_bytes(payload, w)
        return _to_output_array(res)

    def to(self, device: str) -> "EntroSketchClassifier":
        self.device = device
        self._model.set_device(device)
        return self

    def to_dit_bytes(self) -> bytes:
        return bytes(self._model.to_bytes())

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self.to_dit_bytes(), self)

    @classmethod
    def from_dit_bytes(cls, data: bytes, device: Optional[str] = None) -> "EntroSketchClassifier":
        target_dev = device or _get_default_device()
        obj = cls.__new__(cls)
        obj.device = target_dev
        obj._model = _rust_exp.EntroSketchClassifier.from_bytes(bytes(data), target_dev)
        obj.max_bytes = int(obj._model.max_bytes)
        return obj

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "EntroSketchClassifier":
        data, names = read_dit_stripped(_validate_dit_path(path))
        obj = cls.from_dit_bytes(data, device=device)
        return attach_feature_names(obj, names)

    @property
    def classes_(self) -> Any:
        return _to_output_array(self._model.classes_)

    @property
    def signal_detected_(self) -> bool:
        return bool(self._model.signal_detected_)

    @property
    def mdl_bit_gain_(self) -> float:
        return float(self._model.mdl_bit_gain_)

    @property
    def mdl_z_score_(self) -> float:
        return float(self._model.mdl_z_score_)

    @property
    def mean_bg_bpb_(self) -> float:
        return float(self._model.mean_bg_bpb_)

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_


class EntroSketchAnomalyDetector:
    """
    Unsupervised Linear-Time Byte/Entropy Anomaly Detector (`EntroSketch`) (*≧ω≦*).

    .. warning::
       **Experimental — Exclusive to OchreML `v1.0.1a5`.**
       This estimator is an experimental research algorithm shipped only in
       OchreML `v1.0.1a5`.

    Fit exclusively on normal records (logs, binary packets, JSON, 1D waveforms,
    or tabular arrays). `score_samples(X)` returns combined global + sliding
    local-surprise Bits-Per-Byte scores where higher values indicate stronger
    anomalies (＾▽＾).
    """

    def __init__(
        self,
        max_order: int = 5,
        sketch_bits: int = 18,
        numeric_aware: bool = True,
        max_bytes: int = 8192,
        window_size: int = 16,
    ) -> None:
        self.max_order = max_order
        self.sketch_bits = sketch_bits
        self.numeric_aware = numeric_aware
        self.max_bytes = max_bytes
        self.window_size = window_size
        self._model = _rust_exp.EntroSketchAnomalyDetector(
            max_order=max_order,
            sketch_bits=sketch_bits,
            numeric_aware=numeric_aware,
            max_bytes=max_bytes,
            window_size=window_size,
        )

    def fit(self, X_normal: Any, y: Any = None) -> "EntroSketchAnomalyDetector":
        """Fit unsupervised byte-context sketch on normal samples (＾▽＾)."""
        mode, payload = _prepare_entrosketch_input(X_normal, self.max_bytes)
        if mode == "buffer":
            record_feature_names(self, X_normal)
            buf, rows, cols = payload
            self._model.fit_buffer(buf, rows, cols)
        elif mode == "atoms":
            self._model.fit_atoms(payload)
        else:
            self._model.fit_bytes(payload)
        return self

    def score_samples(self, X: Any) -> Any:
        """Return surprise Bits-Per-Byte anomaly scores (higher = more anomalous)."""
        mode, payload = _prepare_entrosketch_input(X, self.max_bytes)
        if mode == "buffer":
            buf, rows, cols = payload
            res = self._model.score_samples_buffer(buf, rows, cols)
        elif mode == "atoms":
            res = self._model.score_samples_atoms(payload)
        else:
            res = self._model.score_samples_bytes(payload)
        return _to_output_array(res)

    def to_dit_bytes(self) -> bytes:
        return bytes(self._model.to_bytes())

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self.to_dit_bytes(), self)

    @classmethod
    def from_dit_bytes(
        cls, data: bytes, device: Optional[str] = None
    ) -> "EntroSketchAnomalyDetector":
        _ = device
        obj = cls.__new__(cls)
        obj._model = _rust_exp.EntroSketchAnomalyDetector.from_bytes(bytes(data))
        obj.max_bytes = int(obj._model.max_bytes)
        return obj

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "EntroSketchAnomalyDetector":
        data, names = read_dit_stripped(_validate_dit_path(path))
        obj = cls.from_dit_bytes(data, device=device)
        return attach_feature_names(obj, names)

    @property
    def normal_mean_bpb_(self) -> float:
        return float(self._model.normal_mean_bpb_)

    @property
    def normal_std_bpb_(self) -> float:
        return float(self._model.normal_std_bpb_)

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_
