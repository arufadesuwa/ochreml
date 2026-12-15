"""
OchreML Shared Core Operations Engine (`ochreml._ops`) (＾▽＾)
Zero-external-dependency operations shared by `ochreml` CLI and `ochreml mcp` (*≧ω≦*).
Uses only Python stdlib + `ochreml` (with optional Parquet support when pyarrow/polars/pandas is present).
"""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import ochreml

_MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "inf", "-inf"})


# ---------------------------------------------------------------------------
# Internal System & Tabular Helpers
# ---------------------------------------------------------------------------


def _read_memory_mb() -> Tuple[Optional[float], Optional[float]]:
    """Read total and available host RAM in MB without external dependencies (o´∀｀o)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total_kb: Optional[int] = None
        avail_kb: Optional[int] = None
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            if total_kb is not None:
                total_mb = round(total_kb / 1024.0, 1)
                avail_mb = round(avail_kb / 1024.0, 1) if avail_kb is not None else None
                return total_mb, avail_mb
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024.0 * 1024.0), 1), None
    except Exception:
        pass
    return None, None


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float):
        return math.isnan(val) or math.isinf(val)
    if isinstance(val, str):
        return val.strip().lower() in _MISSING_TOKENS
    return False


def _try_float(val: Any) -> Optional[float]:
    if _is_missing(val):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    try:
        f = float(str(val).strip())
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return "parquet"
    if suffix == ".tsv":
        return "tsv"
    return "csv"


def _read_parquet_rows(path: Path, max_rows: Optional[int] = None) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Read Parquet rows using optional pyarrow, polars, or pandas if installed (＾▽＾)."""
    for loader in ("pyarrow", "polars", "pandas"):
        try:
            if loader == "pyarrow":
                import pyarrow.parquet as pq  # type: ignore

                table = pq.read_table(str(path))
                if max_rows is not None:
                    table = table.slice(0, max_rows)
                cols = list(table.column_names)
                py_dict = table.to_pydict()
                n = len(py_dict[cols[0]]) if cols else 0
                rows = [{c: py_dict[c][i] for c in cols} for i in range(n)]
                return cols, rows
            if loader == "polars":
                import polars as pl  # type: ignore

                df = pl.read_parquet(str(path), n_rows=max_rows)
                return list(df.columns), df.to_dicts()
            if loader == "pandas":
                import pandas as pd  # type: ignore

                df = pd.read_parquet(str(path))
                if max_rows is not None:
                    df = df.iloc[:max_rows]
                return list(df.columns), df.to_dict(orient="records")
        except ImportError:
            continue
    raise RuntimeError(
        "Parquet support requires optional 'pyarrow', 'polars', or 'pandas'. "
        "Install one of them or convert the dataset to CSV ( >_< )"
    )


def _iter_csv_dicts(path: Path) -> Tuple[List[str], Iterable[Dict[str, Any]]]:
    delimiter = "\t" if _detect_format(path) == "tsv" else ","
    f = open(path, "r", encoding="utf-8", newline="")
    reader = csv.DictReader(f, delimiter=delimiter)
    fieldnames = list(reader.fieldnames or [])
    if not fieldnames:
        f.close()
        raise ValueError(f"Dataset '{path}' has no header columns ( >_< )")

    def _gen() -> Iterable[Dict[str, Any]]:
        try:
            for row in reader:
                yield row
        finally:
            f.close()

    return fieldnames, _gen()


def _load_tabular(
    path: str,
    target: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> Tuple[List[str], List[List[float]], Optional[List[float]], Optional[Dict[str, int]]]:
    """Load CSV/TSV/Parquet into numeric feature matrix X and optional target vector y (＾▽＾)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: '{path}' (´；ω；`)")

    fmt = _detect_format(p)
    if fmt == "parquet":
        cols, raw_rows = _read_parquet_rows(p, max_rows=max_rows)
    else:
        cols, row_iter = _iter_csv_dicts(p)
        raw_rows = []
        for idx, row in enumerate(row_iter):
            if max_rows is not None and idx >= max_rows:
                break
            raw_rows.append(row)

    if not raw_rows:
        raise ValueError(f"Dataset '{path}' contains zero data rows ( >_< )")

    if target is not None and target not in cols:
        raise ValueError(
            f"Target column '{target}' not found in dataset columns {cols} ( >_< )"
        )

    feature_cols = [c for c in cols if c != target]
    if not feature_cols:
        raise ValueError("Dataset must contain at least one feature column ( >_< )")

    # Parse feature columns (numeric with mean imputation; categorical via deterministic ordinal map)
    n_rows = len(raw_rows)
    col_values: List[List[float]] = []
    for col in feature_cols:
        parsed_floats: List[Optional[float]] = []
        numeric_ok = True
        for row in raw_rows:
            val = row.get(col)
            if _is_missing(val):
                parsed_floats.append(None)
                continue
            f = _try_float(val)
            if f is None:
                numeric_ok = False
                break
            parsed_floats.append(f)

        if numeric_ok:
            valid = [v for v in parsed_floats if v is not None]
            fill = sum(valid) / len(valid) if valid else 0.0
            col_values.append([fill if v is None else v for v in parsed_floats])
        else:
            cats = sorted({str(row.get(col)).strip() for row in raw_rows if not _is_missing(row.get(col))})
            cat_map = {k: float(i) for i, k in enumerate(cats)}
            col_values.append(
                [cat_map.get(str(row.get(col)).strip(), -1.0) if not _is_missing(row.get(col)) else -1.0 for row in raw_rows]
            )

    X = [[col_values[j][i] for j in range(len(feature_cols))] for i in range(n_rows)]

    if target is None:
        return feature_cols, X, None, None

    # Parse target column
    raw_y = [row.get(target) for row in raw_rows]
    if any(_is_missing(v) for v in raw_y):
        raise ValueError(f"Target column '{target}' contains missing values ( >_< )")

    y_floats = [_try_float(v) for v in raw_y]
    if all(v is not None for v in y_floats):
        y = [float(v) for v in y_floats if v is not None]
        return feature_cols, X, y, None

    labels = sorted({str(v).strip() for v in raw_y})
    label_map = {lbl: idx for idx, lbl in enumerate(labels)}
    y = [float(label_map[str(v).strip()]) for v in raw_y]
    return feature_cols, X, y, label_map


def _infer_task(y: Sequence[float], label_map: Optional[Dict[str, int]] = None) -> str:
    if label_map is not None:
        return "classification"
    unique_vals = set(y)
    n_unique = len(unique_vals)
    all_int = all(float(v).is_integer() for v in unique_vals)
    if all_int and n_unique <= min(20, max(2, int(len(y) * 0.2))):
        return "classification"
    return "regression"


def _to_flat_floats(preds: Any) -> List[float]:
    if hasattr(preds, "tolist"):
        vals = preds.tolist()
    else:
        vals = list(preds)
    out: List[float] = []
    for v in vals:
        if isinstance(v, (list, tuple)):
            out.append(float(v[0]))
        else:
            out.append(float(v))
    return out


# ---------------------------------------------------------------------------
# Pure-Python Metrics (zero external dependency)
# ---------------------------------------------------------------------------


def _classification_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    y_proba: Optional[Any] = None,
) -> Dict[str, float]:
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot evaluate on empty dataset ( >_< )")

    yt = [round(float(v), 6) for v in y_true]
    yp = [round(float(v), 6) for v in y_pred]
    correct = sum(1 for a, b in zip(yt, yp) if a == b)
    accuracy = correct / n

    classes = sorted(set(yt) | set(yp))
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for cls in classes:
        tp = sum(1 for a, b in zip(yt, yp) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(yt, yp) if a != cls and b == cls)
        fn = sum(1 for a, b in zip(yt, yp) if a == cls and b != cls)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    metrics: Dict[str, float] = {
        "accuracy": round(accuracy, 6),
        "f1_macro": round(sum(f1s) / len(f1s), 6) if f1s else 0.0,
        "precision_macro": round(sum(precisions) / len(precisions), 6) if precisions else 0.0,
        "recall_macro": round(sum(recalls) / len(recalls), 6) if recalls else 0.0,
    }

    if y_proba is not None:
        try:
            probs = y_proba.tolist() if hasattr(y_proba, "tolist") else list(y_proba)
            sorted_cls = sorted(set(yt))
            cls_to_idx = {c: i for i, c in enumerate(sorted_cls)}
            eps = 1e-15
            total_loss = 0.0
            for y_val, row_p in zip(yt, probs):
                idx = cls_to_idx.get(y_val, 0)
                if isinstance(row_p, (list, tuple)) and idx < len(row_p):
                    prob = max(eps, min(1.0 - eps, float(row_p[idx])))
                    total_loss -= math.log(prob)
            metrics["log_loss"] = round(total_loss / n, 6)
        except Exception:
            pass

    return metrics


def _regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot evaluate on empty dataset ( >_< )")

    y_mean = sum(y_true) / n
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ss_tot = sum((a - y_mean) ** 2 for a in y_true)
    mse = ss_res / n
    rmse = math.sqrt(mse)
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n
    if ss_tot <= 1e-12:
        r2 = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)
    return {
        "r2": round(r2, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "mse": round(mse, 6),
    }


# ---------------------------------------------------------------------------
# Public Core Operations (Shared by CLI & MCP)
# ---------------------------------------------------------------------------


def op_device_info() -> Dict[str, Any]:
    """Return OchreML version, host CPU/RAM, and detected accelerator metadata (＾▽＾)."""
    total_mb, avail_mb = _read_memory_mb()
    optional: Dict[str, bool] = {}
    for pkg in ("numpy", "pyarrow", "polars", "pandas"):
        try:
            importlib.import_module(pkg)
            optional[pkg] = True
        except ImportError:
            optional[pkg] = False

    return {
        "version": ochreml.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_total_mb": total_mb,
        "ram_available_mb": avail_mb,
        "default_device": ochreml.get_default_device(),
        "available_devices": ochreml.get_available_devices(),
        "hardware": ochreml.get_device_info(),
        "optional_packages": optional,
    }


def op_dataset_profile(
    path: str,
    target: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Profile a CSV/TSV/Parquet dataset: shape, column types, missingness, target stats (o´∀｀o)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: '{path}' (´；ω；`)")

    fmt = _detect_format(p)
    truncated = False
    if fmt == "parquet":
        cols, rows_iter = _read_parquet_rows(p, max_rows=max_rows)
        if max_rows is not None and len(rows_iter) >= max_rows:
            truncated = True
    else:
        cols, raw_iter = _iter_csv_dicts(p)
        rows_iter = []
        for idx, row in enumerate(raw_iter):
            if max_rows is not None and idx >= max_rows:
                truncated = True
                break
            rows_iter.append(row)

    n_rows = len(rows_iter)
    col_profiles: List[Dict[str, Any]] = []
    for col in cols:
        missing = 0
        num_vals: List[float] = []
        raw_vals: List[str] = []
        numeric_ok = True
        for row in rows_iter:
            v = row.get(col)
            if _is_missing(v):
                missing += 1
                continue
            raw_vals.append(str(v).strip())
            if numeric_ok:
                f = _try_float(v)
                if f is None:
                    numeric_ok = False
                else:
                    num_vals.append(f)

        non_missing = n_rows - missing
        missing_pct = round((missing / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
        entry: Dict[str, Any] = {
            "name": col,
            "missing_count": missing,
            "missing_pct": missing_pct,
            "n_unique": len(set(raw_vals)),
        }
        if non_missing == 0:
            entry["dtype"] = "empty"
        elif numeric_ok:
            mean_v = sum(num_vals) / len(num_vals)
            var_v = sum((x - mean_v) ** 2 for x in num_vals) / len(num_vals)
            entry["dtype"] = "numeric"
            entry["min"] = round(min(num_vals), 6)
            entry["max"] = round(max(num_vals), 6)
            entry["mean"] = round(mean_v, 6)
            entry["std"] = round(math.sqrt(var_v), 6)
        else:
            entry["dtype"] = "categorical"
            top = Counter(raw_vals).most_common(5)
            entry["top_values"] = {k: int(cnt) for k, cnt in top}
        col_profiles.append(entry)

    result: Dict[str, Any] = {
        "path": str(p),
        "format": fmt,
        "size_bytes": p.stat().st_size,
        "n_rows": n_rows,
        "n_cols": len(cols),
        "truncated": truncated,
        "columns": col_profiles,
    }

    if target is not None:
        if target not in cols:
            raise ValueError(
                f"Target column '{target}' not found in dataset columns {cols} ( >_< )"
            )
        t_profile = next(c for c in col_profiles if c["name"] == target)
        raw_t = [str(row.get(target)).strip() for row in rows_iter if not _is_missing(row.get(target))]
        if t_profile["dtype"] == "numeric":
            t_floats = [float(x) for x in raw_t]
            inferred = _infer_task(t_floats)
        else:
            inferred = "classification"
        target_summary: Dict[str, Any] = {
            "column": target,
            "inferred_task": inferred,
            "dtype": t_profile["dtype"],
            "missing_count": t_profile["missing_count"],
            "n_unique": t_profile["n_unique"],
        }
        if inferred == "classification":
            counts = Counter(raw_t).most_common(20)
            target_summary["class_distribution"] = {k: int(cnt) for k, cnt in counts}
        else:
            target_summary["min"] = t_profile.get("min")
            target_summary["max"] = t_profile.get("max")
            target_summary["mean"] = t_profile.get("mean")
            target_summary["std"] = t_profile.get("std")
        result["target_summary"] = target_summary

    return result


def _extract_model_metadata(model: Any) -> Dict[str, Any]:
    """Extract safe JSON-serializable metadata from a loaded OchreML model (＾▽＾)."""
    meta: Dict[str, Any] = {"class_name": type(model).__name__}
    for attr in (
        "n_features_in_",
        "device_",
        "device",
        "alpha",
        "fit_intercept",
        "max_depth",
        "criterion",
        "n_estimators",
        "max_iter",
        "n_clusters",
        "n_components",
        "kernel",
        "C",
        "obs_dim",
        "act_dim",
        "n_arms",
        "n_states",
        "n_actions",
        "is_discrete",
        "normalize_obs",
        "total_steps",
        "vocab_size",
        "d_model",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "ffn_hidden_dim",
        "max_seq_len",
        "tie_word_embeddings",
        "dtype",
    ):
        if hasattr(model, attr):
            val = getattr(model, attr)
            if isinstance(val, (int, float, str, bool)) or val is None:
                meta[attr] = val
    for method_name, meta_key in (
        ("weight_bytes", "weight_bytes"),
        ("quant_summary", "quant_summary"),
    ):
        if hasattr(model, method_name):
            try:
                meta[meta_key] = getattr(model, method_name)()
            except Exception:
                pass
    if hasattr(model, "classes_"):
        try:
            cls_val = getattr(model, "classes_")
            if cls_val is not None:
                meta["classes"] = cls_val.tolist() if hasattr(cls_val, "tolist") else list(cls_val)
        except Exception:
            pass
    if hasattr(model, "coef_"):
        try:
            coef = getattr(model, "coef_")
            if coef is not None:
                if hasattr(coef, "shape"):
                    meta["coef_shape"] = list(coef.shape)
                elif isinstance(coef, list):
                    meta["coef_len"] = len(coef)
        except Exception:
            pass
    return meta


def op_inspect_dit(path: str) -> Dict[str, Any]:
    """Inspect a '.dit' binary header, model tag, file size, and loaded metadata (＾▽＾)."""
    path_str = ochreml._validate_dit_path(path)
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: '{path_str}' (´；ω；`)")

    size_bytes = p.stat().st_size
    with open(p, "rb") as f:
        header = f.read(5)
    info: Dict[str, Any] = {
        "path": str(p),
        "size_bytes": size_bytes,
        "format": "unknown",
        "tag": None,
        "model_type": None,
        "category": None,
    }

    if len(header) >= 5 and header.startswith(ochreml._DIT_MAGIC) and size_bytes >= 5:
        tag = int(header[4])
        info["format"] = "DIT\\x01"
        info["tag"] = tag
        entry = ochreml._DIT_TAG_REGISTRY.get(tag)
        if entry is not None:
            mod_path, py_cls_name, _ = entry
            info["model_type"] = py_cls_name
            info["module"] = f"ochreml{mod_path}"
            if 110 <= tag <= 139:
                info["category"] = "rl"
            elif 100 <= tag < 110:
                info["category"] = "nn"
            elif 7 <= tag <= 37:
                info["category"] = "preprocessing"
            else:
                info["category"] = "classical_ml"
    else:
        info["format"] = "archive_fallback"

    model = ochreml.load(path_str, device="cpu")
    info["metadata"] = _extract_model_metadata(model)
    if info["model_type"] is None:
        info["model_type"] = type(model).__name__
    return info


def op_verify_dit(path: str) -> Dict[str, Any]:
    """Verify that a '.dit' file has valid extension, header, and deserializes cleanly (*≧ω≦*)."""
    try:
        info = op_inspect_dit(path)
        return {
            "valid": True,
            "path": info["path"],
            "format": info["format"],
            "tag": info["tag"],
            "model_type": info["model_type"],
            "size_bytes": info["size_bytes"],
        }
    except Exception as exc:
        return {
            "valid": False,
            "path": str(path),
            "error": str(exc),
        }


def _build_estimator(model_name: str, device: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """Instantiate a Classical ML estimator by name with optional kwargs (＾▽＾)."""
    kwargs = dict(params or {})
    if model_name not in ochreml._LAZY_IMPORTS:
        raise ValueError(
            f"Unknown OchreML estimator '{model_name}'. Call op_catalog() to list valid estimators ( >_< )"
        )
    cls = getattr(ochreml, model_name)
    if "device" not in kwargs:
        try:
            return cls(device=device, **kwargs)
        except TypeError:
            return cls(**kwargs)
    return cls(**kwargs)


def _train_nn_sequential(
    X: List[List[float]],
    y: List[float],
    task: str,
    device: str,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, float]:
    """Train a basic ochreml.nn.Sequential MLP and return (model, train_score) (*≧ω≦*)."""
    nn = ochreml.nn
    cfg = dict(params or {})
    n_features = len(X[0])
    hidden = int(cfg.get("hidden_dim", 32))
    epochs = int(cfg.get("epochs", 30))
    lr = float(cfg.get("lr", 0.01))
    batch_size = int(cfg.get("batch_size", min(64, max(1, len(X)))))

    if task == "classification":
        classes = sorted(set(y))
        n_out = max(2, len(classes))
        cls_map = {c: i for i, c in enumerate(classes)}
        y_enc = [cls_map[v] for v in y]
        model = nn.Sequential(
            nn.Linear(n_features, hidden, device=device),
            nn.ReLU(),
            nn.Linear(hidden, n_out, device=device),
        )
        model.fit(X, y_enc, epochs=epochs, batch_size=batch_size, lr=lr, loss="cross_entropy")
        logits = model.predict(X)
        preds = [float(classes[int(max(range(len(row)), key=lambda i: row[i]))]) for row in logits.tolist()]
        score = _classification_metrics(y, preds)["accuracy"]
        return model, score

    model = nn.Sequential(
        nn.Linear(n_features, hidden, device=device),
        nn.ReLU(),
        nn.Linear(hidden, 1, device=device),
    )
    y_col = [[v] for v in y]
    model.fit(X, y_col, epochs=epochs, batch_size=batch_size, lr=lr, loss="mse")
    preds = _to_flat_floats(model.predict(X))
    score = _regression_metrics(y, preds)["r2"]
    return model, score


def _stream_train_csv(
    data_path: str,
    target: str,
    model_name: str,
    device: str,
    task: str,
    params: Optional[Dict[str, Any]],
    chunk_size: int = 2048,
) -> Tuple[Any, List[str], int, str]:
    """Stream CSV in constant-RAM chunks using partial_fit (o´∀｀o)."""
    p = Path(data_path)
    if _detect_format(p) == "parquet":
        raise ValueError("Streaming mode (--stream) currently supports CSV/TSV files ( >_< )")

    model = _build_estimator(model_name, device, params)
    if not hasattr(model, "partial_fit"):
        raise ValueError(
            f"Estimator '{model_name}' does not support streaming partial_fit(). "
            "Use GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, MLPClassifier, MLPRegressor, or omit --stream ( >_< )"
        )

    # First lightweight pass: discover classes for classification if needed
    cols, row_iter = _iter_csv_dicts(p)
    if target not in cols:
        raise ValueError(f"Target column '{target}' not found in dataset columns {cols} ( >_< )")
    feature_cols = [c for c in cols if c != target]

    classes_list: Optional[List[float]] = None
    inferred_task = task
    if inferred_task == "auto":
        inferred_task = "classification" if "Classifier" in model_name or model_name.endswith("NB") else "regression"

    if inferred_task == "classification":
        seen = set()
        for row in row_iter:
            v = _try_float(row.get(target))
            if v is not None:
                seen.add(v)
        classes_list = sorted(seen)
        cols, row_iter = _iter_csv_dicts(p)

    n_total = 0
    chunk_x: List[List[float]] = []
    chunk_y: List[float] = []
    first_chunk = True

    def _flush() -> None:
        nonlocal first_chunk
        if not chunk_x:
            return
        if inferred_task == "classification" and first_chunk and classes_list is not None:
            model.partial_fit(chunk_x, chunk_y, classes=classes_list)
        else:
            model.partial_fit(chunk_x, chunk_y)
        first_chunk = False
        chunk_x.clear()
        chunk_y.clear()

    for row in row_iter:
        yv = _try_float(row.get(target))
        if yv is None:
            continue
        xv = [_try_float(row.get(c)) or 0.0 for c in feature_cols]
        chunk_x.append(xv)
        chunk_y.append(yv)
        n_total += 1
        if len(chunk_x) >= chunk_size:
            _flush()
    _flush()

    if n_total == 0:
        raise ValueError(f"No valid numeric rows streamed from '{data_path}' ( >_< )")
    return model, feature_cols, n_total, inferred_task


def op_train(
    data_path: str,
    target: str,
    model_name: str,
    out_path: str,
    device: str = "auto",
    task: str = "auto",
    params: Optional[Dict[str, Any]] = None,
    stream: bool = False,
) -> Dict[str, Any]:
    """Train a Classical ML estimator (or basic nn.Sequential) and save to '.dit' (*≧ω≦*)."""
    out_str = ochreml._validate_dit_path(out_path)
    t0 = time.perf_counter()

    if stream:
        model, feature_cols, n_samples, resolved_task = _stream_train_csv(
            data_path=data_path,
            target=target,
            model_name=model_name,
            device=device,
            task=task,
            params=params,
        )
        train_score: Optional[float] = None
        n_features = len(feature_cols)
    else:
        feature_cols, X, y, label_map = _load_tabular(data_path, target=target)
        assert y is not None
        resolved_task = _infer_task(y, label_map) if task == "auto" else task
        n_samples = len(X)
        n_features = len(feature_cols)

        if model_name in ("Sequential", "nn.Sequential"):
            model, train_score = _train_nn_sequential(X, y, resolved_task, device, params)
        else:
            model = _build_estimator(model_name, device, params)
            model.fit(X, y)
            preds = _to_flat_floats(model.predict(X))
            if resolved_task == "classification":
                train_score = _classification_metrics(y, preds)["accuracy"]
            else:
                train_score = _regression_metrics(y, preds)["r2"]

    Path(out_str).parent.mkdir(parents=True, exist_ok=True)
    if feature_cols:
        from ._utils import attach_feature_names

        attach_feature_names(model, feature_cols)
    ochreml.save(model, out_str)
    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "model_name": model_name,
        "task": resolved_task,
        "device": getattr(model, "device_", None) or device,
        "stream": bool(stream),
        "n_samples": n_samples,
        "n_features": n_features,
        "feature_names": feature_cols,
        "target": target,
        "train_score": train_score,
        "train_time_sec": elapsed,
        "out_path": out_str,
        "size_bytes": Path(out_str).stat().st_size,
    }


def _predict_model(model: Any, X: List[List[float]]) -> List[Any]:
    is_rl_model = "ochreml.rl" in type(model).__module__
    if is_rl_model:
        raw = model.predict(X, deterministic=True)
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)):
            return [float(raw)]
        if raw and isinstance(raw[0], (list, tuple)):
            if len(raw[0]) == 1:
                return [float(r[0]) for r in raw]
            return [[float(v) for v in r] for r in raw]
        return [float(v) for v in raw]

    raw = model.predict(X)
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if raw and isinstance(raw[0], (list, tuple)) and len(raw[0]) > 1:
        return [float(max(range(len(r)), key=lambda i: r[i])) for r in raw]
    return _to_flat_floats(raw)


def _resource_stats(wall_start: float, cpu_start: float) -> Dict[str, Optional[float]]:
    """Collect wall time, process CPU time, and peak RSS (MB) using stdlib only."""
    wall_sec = round(time.perf_counter() - wall_start, 4)
    cpu_sec = round(time.process_time() - cpu_start, 4)
    peak_rss_mb: Optional[float] = None
    try:
        import sys

        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/status", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            peak_rss_mb = round(float(line.split()[1]) / 1024.0, 2)
                            break
            except OSError:
                peak_rss_mb = None

        if peak_rss_mb is None:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports KiB, macOS reports bytes
            peak_rss_mb = round(
                rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0, 2
            )
    except Exception:
        peak_rss_mb = None
    return {
        "total_time_sec": wall_sec,
        "cpu_time_sec": cpu_sec,
        "peak_rss_mb": peak_rss_mb,
    }


def _read_selected_columns(path: Path, columns: List[str]) -> List[List[Any]]:
    """Read specific raw columns from CSV/Parquet in row order for prediction output."""
    if not columns:
        return []
    if _detect_format(path) == "parquet":
        all_cols, rows_iter = _read_parquet_rows(path)
    else:
        all_cols, rows_iter = _iter_csv_dicts(path)
    missing = [c for c in columns if c not in all_cols]
    if missing:
        raise ValueError(f"Requested include_columns not found in dataset: {missing} ( >_< )")
    return [[row.get(c, "") for c in columns] for row in rows_iter]


def op_predict(
    model_path: str,
    data_path: str,
    out_path: Optional[str] = None,
    target: Optional[str] = None,
    id_column: Optional[str] = None,
    include_columns: Optional[List[str]] = None,
    pred_col: str = "prediction",
    as_int: bool = False,
) -> Dict[str, Any]:
    """Run predictions from a '.dit' model on a dataset and optionally write CSV/JSON (＾▽＾)."""
    wall_t0 = time.perf_counter()
    cpu_t0 = time.process_time()

    model_str = ochreml._validate_dit_path(model_path)
    t_load0 = time.perf_counter()
    model = ochreml.load(model_str)

    # Ignore target column if present in the input file
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: '{data_path}' (´；ω；`)")
    drop_target = target
    if drop_target is not None:
        if _detect_format(p) != "parquet":
            cols, _ = _iter_csv_dicts(p)
            if drop_target not in cols:
                drop_target = None

    _, X, _, _ = _load_tabular(data_path, target=drop_target)
    load_time_sec = round(time.perf_counter() - t_load0, 4)

    t_pred0 = time.perf_counter()
    preds = _predict_model(model, X)
    predict_time_sec = round(time.perf_counter() - t_pred0, 4)

    formatted_preds: List[Any] = [int(round(v)) for v in preds] if as_int else list(preds)

    extra_cols: List[str] = []
    if id_column is not None:
        extra_cols.append(id_column)
    if include_columns:
        for c in include_columns:
            if c not in extra_cols:
                extra_cols.append(c)

    written_path: Optional[str] = None
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        extra_rows = _read_selected_columns(p, extra_cols) if extra_cols else []
        if out_p.suffix.lower() == ".json":
            payload: Dict[str, Any] = {pred_col: formatted_preds}
            if extra_cols:
                payload["records"] = [
                    {**dict(zip(extra_cols, extra_rows[i])), pred_col: formatted_preds[i]}
                    for i in range(len(formatted_preds))
                ]
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            with open(out_p, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([*extra_cols, pred_col])
                for i, val in enumerate(formatted_preds):
                    prefix = extra_rows[i] if extra_rows else []
                    writer.writerow([*prefix, val])
        written_path = str(out_p)

    stats = _resource_stats(wall_t0, cpu_t0)
    result: Dict[str, Any] = {
        "model_path": model_str,
        "model_type": type(model).__name__,
        "n_samples": len(formatted_preds),
        "out_path": written_path,
        "pred_col": pred_col,
        "include_columns": extra_cols,
        "load_time_sec": load_time_sec,
        "predict_time_sec": predict_time_sec,
        "total_time_sec": stats["total_time_sec"],
        "resources": stats,
        "predictions_preview": formatted_preds[:20],
    }
    if out_path is None and len(formatted_preds) <= 500:
        result["predictions"] = formatted_preds
    return result


def op_eval(
    model_path: str,
    data_path: str,
    target: str,
    task: str = "auto",
) -> Dict[str, Any]:
    """Evaluate a saved '.dit' model on labeled data (classification or regression) (*^▽^*)."""
    model_str = ochreml._validate_dit_path(model_path)
    model = ochreml.load(model_str)
    feature_cols, X, y, label_map = _load_tabular(data_path, target=target)
    assert y is not None

    if task == "auto":
        cls_name = type(model).__name__
        if hasattr(model, "classes_") or "Classifier" in cls_name or cls_name.endswith(("NB", "SVC")):
            resolved_task = "classification"
        elif "Regressor" in cls_name or cls_name in ("LinearRegression", "Ridge", "RidgeCV", "Lasso", "ElasticNet", "SVR", "KernelRidge"):
            resolved_task = "regression"
        else:
            resolved_task = _infer_task(y, label_map)
    else:
        resolved_task = task

    preds = _predict_model(model, X)
    if resolved_task == "classification":
        y_proba = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X)
            except Exception:
                y_proba = None
        metrics = _classification_metrics(y, preds, y_proba=y_proba)
    else:
        metrics = _regression_metrics(y, preds)

    return {
        "model_path": model_str,
        "model_type": type(model).__name__,
        "task": resolved_task,
        "n_samples": len(y),
        "metrics": metrics,
    }


def _kfold_indices(n_samples: int, cv: int, seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)
    folds: List[List[int]] = [indices[i::cv] for i in range(cv)]
    splits: List[Tuple[List[int], List[int]]] = []
    for k in range(cv):
        val_idx = folds[k]
        train_idx = [idx for j, fold in enumerate(folds) if j != k for idx in fold]
        splits.append((train_idx, val_idx))
    return splits


def op_compare(
    data_path: str,
    target: str,
    task: str = "auto",
    device: str = "auto",
    cv: int = 3,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Lightweight AutoML: compare top OchreML estimators with CV and optionally save winner (*≧ω≦*)."""
    wall_t0 = time.perf_counter()
    cpu_t0 = time.process_time()
    if out_path is not None:
        ochreml._validate_dit_path(out_path)
    if cv < 2:
        raise ValueError(f"cv must be >= 2, got {cv} ( >_< )")

    feature_cols, X, y, label_map = _load_tabular(data_path, target=target)
    assert y is not None
    n_samples = len(X)
    if n_samples < cv:
        raise ValueError(f"Dataset has {n_samples} rows, fewer than cv={cv} folds ( >_< )")

    resolved_task = _infer_task(y, label_map) if task == "auto" else task
    metric_name = "accuracy" if resolved_task == "classification" else "r2"

    if resolved_task == "classification":
        candidates = [
            ("LogisticRegression", {}),
            ("RidgeClassifier", {}),
            ("DecisionTreeClassifier", {"max_depth": 8}),
            ("RandomForestClassifier", {"n_estimators": 20, "max_depth": 8}),
            ("ExtraTreesClassifier", {"n_estimators": 20, "max_depth": 8}),
            ("HistGradientBoostingClassifier", {"max_iter": 30}),
            ("GaussianNB", {}),
        ]
    else:
        candidates = [
            ("LinearRegression", {}),
            ("Ridge", {"alpha": 1.0}),
            ("DecisionTreeRegressor", {"max_depth": 8}),
            ("RandomForestRegressor", {"n_estimators": 20, "max_depth": 8}),
            ("ExtraTreesRegressor", {"n_estimators": 20, "max_depth": 8}),
            ("HistGradientBoostingRegressor", {"max_iter": 30}),
        ]

    splits = _kfold_indices(n_samples, cv=cv)
    leaderboard: List[Dict[str, Any]] = []

    for name, params in candidates:
        t0 = time.perf_counter()
        fold_scores: List[float] = []
        error_msg: Optional[str] = None
        try:
            for train_idx, val_idx in splits:
                X_tr = [X[i] for i in train_idx]
                y_tr = [y[i] for i in train_idx]
                X_va = [X[i] for i in val_idx]
                y_va = [y[i] for i in val_idx]
                est = _build_estimator(name, device, params)
                est.fit(X_tr, y_tr)
                preds = _predict_model(est, X_va)
                if resolved_task == "classification":
                    fold_scores.append(_classification_metrics(y_va, preds)["accuracy"])
                else:
                    fold_scores.append(_regression_metrics(y_va, preds)["r2"])
        except Exception as exc:
            error_msg = str(exc)

        elapsed = round(time.perf_counter() - t0, 4)
        if error_msg is None and fold_scores:
            mean_s = sum(fold_scores) / len(fold_scores)
            var_s = sum((s - mean_s) ** 2 for s in fold_scores) / len(fold_scores)
            leaderboard.append(
                {
                    "model": name,
                    "mean_score": round(mean_s, 6),
                    "std_score": round(math.sqrt(var_s), 6),
                    "cv_time_sec": elapsed,
                    "status": "ok",
                }
            )
        else:
            leaderboard.append(
                {
                    "model": name,
                    "mean_score": None,
                    "std_score": None,
                    "cv_time_sec": elapsed,
                    "status": "error",
                    "error": error_msg,
                }
            )

    ok_entries = [e for e in leaderboard if e["status"] == "ok"]
    err_entries = [e for e in leaderboard if e["status"] != "ok"]
    ok_entries.sort(key=lambda e: e["mean_score"], reverse=True)
    leaderboard = ok_entries + err_entries

    best_model_name = ok_entries[0]["model"] if ok_entries else None
    best_score = ok_entries[0]["mean_score"] if ok_entries else None

    saved_path: Optional[str] = None
    if out_path is not None and best_model_name is not None:
        best_params = dict(next(p for n, p in candidates if n == best_model_name))
        winner = _build_estimator(best_model_name, device, best_params)
        winner.fit(X, y)
        if feature_cols:
            from ._utils import attach_feature_names

            attach_feature_names(winner, feature_cols)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        ochreml.save(winner, out_path)
        saved_path = out_path

    stats = _resource_stats(wall_t0, cpu_t0)
    return {
        "task": resolved_task,
        "metric": metric_name,
        "cv": cv,
        "device": device,
        "n_samples": n_samples,
        "n_features": len(X[0]),
        "best_model": best_model_name,
        "best_score": best_score,
        "out_path": saved_path,
        "total_time_sec": stats["total_time_sec"],
        "resources": stats,
        "leaderboard": leaderboard,
    }


def op_load_llm(
    model_ref: str,
    tokenizer_path: Optional[str] = None,
    device: str = "auto",
    dtype: str = "bf16",
    quant: Optional[str] = None,
    max_seq_len: Optional[int] = None,
    kv_dtype: str = "f16",
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
    lora_path: Optional[str] = None,
) -> Any:
    """Load a `CausalLM` from `.dit`, `.gguf`, local HF SafeTensors dir, or HF repo ID (zero stdout) (＾▽＾)."""
    nn = ochreml.nn
    ref_str = str(model_ref)
    low = ref_str.strip().lower()

    if low.endswith(".dit"):
        model = ochreml.load(ref_str, device=device)
        if not isinstance(model, nn.CausalLM):
            raise TypeError(
                f"Expected CausalLM in '{ref_str}', got {type(model).__name__} ( >_< )"
            )
    elif low.endswith(".gguf"):
        model = nn.CausalLM.from_gguf(
            ref_str,
            device=device,
            max_seq_len=max_seq_len,
            kv_dtype=kv_dtype,
        )
    else:
        model = nn.CausalLM.from_pretrained(
            ref_str,
            device=device,
            dtype=dtype,
            quant=quant,
            max_seq_len=max_seq_len if max_seq_len is not None else 2048,
            kv_dtype=kv_dtype,
            cache_dir=cache_dir,
            token=token,
        )

    if tokenizer_path is not None:
        tok_str = str(tokenizer_path)
        if tok_str.strip().lower().endswith(".gguf"):
            model.tokenizer = nn.BpeTokenizer.from_gguf(tok_str)
        else:
            model.tokenizer = nn.BpeTokenizer.from_file(tok_str)
    elif model.tokenizer is None:
        ref_path = Path(ref_str).expanduser()
        cand_dir = ref_path if ref_path.is_dir() else ref_path.parent
        tok_file = cand_dir / "tokenizer.json"
        if tok_file.is_file():
            model.tokenizer = nn.BpeTokenizer.from_file(str(tok_file))

    if lora_path is not None:
        model.load_lora(lora_path)

    return model


def _prepare_llm_prompt_ids(
    tokenizer: Any,
    prompt: Optional[str] = None,
    messages: Optional[Sequence[Dict[str, str]]] = None,
    system: Optional[str] = None,
    use_chat_template: bool = True,
) -> Tuple[List[int], str]:
    """Encode prompt or chat messages into `(prompt_ids, rendered_prompt)` cleanly (＾▽＾)."""
    if messages is not None and len(messages) > 0:
        msg_list = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in messages
        ]
        if system and msg_list[0]["role"] != "system":
            msg_list.insert(0, {"role": "system", "content": str(system)})
        rendered = tokenizer.apply_chat_template(msg_list, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
    elif prompt is not None:
        if use_chat_template or system is not None:
            msg_list = []
            if system:
                msg_list.append({"role": "system", "content": str(system)})
            msg_list.append({"role": "user", "content": str(prompt)})
            rendered = tokenizer.apply_chat_template(msg_list, add_generation_prompt=True)
            ids = tokenizer.encode(rendered, add_special_tokens=False)
        else:
            rendered = str(prompt)
            ids = tokenizer.encode(rendered, add_special_tokens=True)
    else:
        raise ValueError("Provide either 'prompt' or non-empty 'messages' for LLM generation ( >_< )")

    if not ids:
        raise ValueError("Encoded prompt produced zero tokens ( >_< )")
    return ids, rendered


def op_llm_generate(
    model_ref: str,
    prompt: Optional[str] = None,
    messages: Optional[Sequence[Dict[str, str]]] = None,
    tokenizer_path: Optional[str] = None,
    device: str = "auto",
    dtype: str = "bf16",
    quant: Optional[str] = None,
    max_seq_len: Optional[int] = None,
    max_tokens: int = 64,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    kv_dtype: str = "f16",
    seed: int = 42,
    system: Optional[str] = None,
    use_chat_template: bool = True,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run zero-stdout LLM generation over a `.dit`, `.gguf`, or HF model (*≧ω≦*)."""
    loaded = (
        model
        if model is not None
        else op_load_llm(
            model_ref=model_ref,
            tokenizer_path=tokenizer_path,
            device=device,
            dtype=dtype,
            quant=quant,
            max_seq_len=max_seq_len,
            kv_dtype=kv_dtype,
        )
    )
    tok = loaded.tokenizer
    if tok is None:
        raise ValueError(
            "Model has no embedded tokenizer; provide 'tokenizer_path' pointing to tokenizer.json ( >_< )"
        )

    prompt_ids, _ = _prepare_llm_prompt_ids(
        tok,
        prompt=prompt,
        messages=messages,
        system=system,
        use_chat_template=use_chat_template,
    )
    decoder = tok.stream_decoder(skip_special_tokens=True)
    gen_ids: List[int] = []
    chunks: List[str] = []
    for tok_id in loaded.generate_stream(
        prompt_ids,
        max_new_tokens=int(max_tokens),
        temperature=float(temperature),
        top_k=int(top_k),
        top_p=float(top_p),
        kv_dtype=kv_dtype,
        seed=int(seed),
    ):
        gen_ids.append(tok_id)
        piece = decoder.push(tok_id)
        if piece:
            chunks.append(piece)
    tail = decoder.flush()
    if tail:
        chunks.append(tail)

    stats = loaded.last_generation_stats or {}
    stop_set = set(tok.stop_token_ids)
    finish_reason = "stop" if (gen_ids and gen_ids[-1] in stop_set) else "length"

    return {
        "model": model_ref,
        "text": "".join(chunks),
        "finish_reason": finish_reason,
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "quant_summary": loaded.quant_summary(),
        "weight_bytes": loaded.weight_bytes(),
        "stats": stats,
    }


def _finetune_step_lr(
    base_lr: float,
    min_lr: Optional[float],
    warmup_steps: int,
    total_steps: int,
    step: int,
) -> float:
    if warmup_steps == 0 and min_lr is None:
        return float(base_lr)
    floor = float(min_lr) if min_lr is not None else 0.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr) * ((step + 1) / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    return floor + 0.5 * (float(base_lr) - floor) * (1.0 + math.cos(math.pi * progress))


def op_llm_finetune(
    model_ref: str,
    data_path: str,
    out_path: str,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    target_modules: Optional[Sequence[str]] = None,
    quant: Optional[str] = "nf4",
    dtype: str = "bf16",
    optimizer: str = "adamw8bit",
    lr: float = 2e-4,
    min_lr: Optional[float] = None,
    warmup_steps: int = 0,
    weight_decay: float = 0.01,
    grad_clip: Optional[float] = 1.0,
    checkpoint: bool = True,
    grad_accum_steps: int = 1,
    chunk_tokens: int = 64,
    use_loss_scaler: bool = False,
    seq_len: int = 256,
    batch_size: int = 1,
    steps: int = 50,
    tokenizer_path: Optional[str] = None,
    device: str = "auto",
    max_seq_len: Optional[int] = None,
    text_field: Optional[str] = None,
    bin_dtype: str = "u16",
    shuffle: bool = True,
    seed: int = 42,
    save_safetensors: Optional[str] = None,
    save_safetensors_lora_only: bool = True,
    progress_cb: Optional[Callable[[int, int, float, Optional[float]], None]] = None,
) -> Dict[str, Any]:
    """Run zero-stdout QLoRA fine-tuning over a streaming `TokenDataset` and save `.dit` adapter (*≧ω≦*)."""
    wall_t0 = time.perf_counter()
    cpu_t0 = time.process_time()
    out_str = ochreml._validate_dit_path(out_path)
    data_file = Path(data_path)
    if not data_file.is_file():
        raise FileNotFoundError(f"Training dataset not found: '{data_path}' (´；ω；`)")
    if int(steps) <= 0:
        raise ValueError(f"steps must be > 0, got {steps} ( >_< )")
    if int(seq_len) <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len} ( >_< )")

    quant_arg = None if (quant is None or str(quant).strip().lower() in ("", "none")) else str(quant)
    nn = ochreml.nn
    model = op_load_llm(
        model_ref=model_ref,
        tokenizer_path=tokenizer_path,
        device=device,
        dtype=dtype,
        quant=quant_arg,
        max_seq_len=max_seq_len,
    )
    model.attach_lora(
        rank=int(lora_rank),
        alpha=float(lora_alpha),
        target_modules=list(target_modules) if target_modules is not None else None,
        seed=int(seed),
    )

    eff_seq_len = min(int(seq_len), int(model.max_seq_len))
    data_low = str(data_path).strip().lower()
    if data_low.endswith(".bin"):
        dataset = nn.TokenDataset.from_bin(
            str(data_file),
            dtype=str(bin_dtype),
            seq_len=eff_seq_len,
            batch_size=int(batch_size),
            shuffle=bool(shuffle),
            seed=int(seed),
        )
    else:
        tok = model.tokenizer
        if tok is None:
            raise ValueError(
                "Model has no embedded tokenizer; provide 'tokenizer_path' pointing to tokenizer.json ( >_< )"
            )
        if data_low.endswith(".jsonl"):
            dataset = nn.TokenDataset.from_jsonl(
                str(data_file),
                tok,
                seq_len=eff_seq_len,
                batch_size=int(batch_size),
                text_field=text_field,
                shuffle=bool(shuffle),
                seed=int(seed),
            )
        else:
            dataset = nn.TokenDataset.from_text(
                str(data_file),
                tok,
                seq_len=eff_seq_len,
                batch_size=int(batch_size),
                shuffle=bool(shuffle),
                seed=int(seed),
            )

    total_steps = int(steps)
    loss_history: List[float] = []
    if dataset.num_batches() == 1 and progress_cb is None:
        batch = dataset.next_batch()
        assert batch is not None
        loss_history = model.train_lora_steps(
            batch["input_ids"],
            batch["targets"],
            batch=batch["batch"],
            seq_len=batch["seq_len"],
            steps=total_steps,
            lr=float(lr),
            min_lr=float(min_lr) if min_lr is not None else None,
            warmup_steps=int(warmup_steps),
            weight_decay=float(weight_decay),
            grad_clip=float(grad_clip) if grad_clip is not None else None,
            checkpoint=bool(checkpoint),
            grad_accum_steps=int(grad_accum_steps),
            chunk_tokens=int(chunk_tokens),
            optimizer=str(optimizer),
            use_loss_scaler=bool(use_loss_scaler),
        )
    else:
        for step_idx in range(total_steps):
            batch = dataset.next_batch()
            if batch is None:
                dataset.reset()
                batch = dataset.next_batch()
            assert batch is not None
            step_lr = _finetune_step_lr(float(lr), min_lr, int(warmup_steps), total_steps, step_idx)
            step_losses = model.train_lora_steps(
                batch["input_ids"],
                batch["targets"],
                batch=batch["batch"],
                seq_len=batch["seq_len"],
                steps=1,
                lr=step_lr,
                min_lr=step_lr,
                warmup_steps=0,
                weight_decay=float(weight_decay),
                grad_clip=float(grad_clip) if grad_clip is not None else None,
                checkpoint=bool(checkpoint),
                grad_accum_steps=int(grad_accum_steps),
                chunk_tokens=int(chunk_tokens),
                optimizer=str(optimizer),
                use_loss_scaler=bool(use_loss_scaler),
            )
            loss_val = float(step_losses[-1])
            loss_history.append(loss_val)
            if progress_cb is not None:
                rss = _resource_stats(wall_t0, cpu_t0)["peak_rss_mb"]
                progress_cb(step_idx + 1, total_steps, loss_val, rss)

    Path(out_str).parent.mkdir(parents=True, exist_ok=True)
    model.save_lora(out_str)

    safetensors_out: Optional[str] = None
    if save_safetensors is not None:
        st_path = Path(save_safetensors)
        st_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_safetensors(str(st_path), lora_only=bool(save_safetensors_lora_only))
        safetensors_out = str(st_path)

    stats = _resource_stats(wall_t0, cpu_t0)
    return {
        "out_path": out_str,
        "initial_loss": round(float(loss_history[0]), 6),
        "final_loss": round(float(loss_history[-1]), 6),
        "loss_history": [round(float(v), 6) for v in loss_history],
        "steps": total_steps,
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_params": int(model.lora_num_parameters),
        "optimizer": str(optimizer),
        "quant_summary": model.quant_summary(),
        "peak_rss_mb": stats["peak_rss_mb"],
        "elapsed_sec": stats["total_time_sec"],
        "safetensors_path": safetensors_out,
    }


def op_bench(device: str = "auto") -> Dict[str, Any]:
    """Run a quick (~1-3s) synthetic benchmark across core OchreML workloads (＾▽＾)."""
    rng = random.Random(42)

    def _make_reg(n: int, p: int) -> Tuple[List[List[float]], List[float]]:
        w = [rng.uniform(-2.0, 2.0) for _ in range(p)]
        X = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n)]
        y = [sum(a * b for a, b in zip(row, w)) + rng.gauss(0.0, 0.1) for row in X]
        return X, y

    def _make_clf(n: int, p: int) -> Tuple[List[List[float]], List[float]]:
        X, y_cont = _make_reg(n, p)
        y = [1.0 if v >= 0.0 else 0.0 for v in y_cont]
        return X, y

    X_reg, y_reg = _make_reg(2000, 16)
    X_clf, y_clf = _make_clf(1000, 12)

    workloads: List[Tuple[str, Any, List[List[float]], Optional[List[float]]]] = [
        ("LinearRegression (2000x16)", _build_estimator("LinearRegression", device), X_reg, y_reg),
        ("Ridge (2000x16)", _build_estimator("Ridge", device, {"alpha": 1.0}), X_reg, y_reg),
        (
            "RandomForestClassifier (1000x12, 15 trees)",
            _build_estimator("RandomForestClassifier", device, {"n_estimators": 15, "max_depth": 6}),
            X_clf,
            y_clf,
        ),
        (
            "HistGradientBoostingRegressor (2000x16, 20 iters)",
            _build_estimator("HistGradientBoostingRegressor", device, {"max_iter": 20}),
            X_reg,
            y_reg,
        ),
        (
            "KMeans (1000x12, k=4)",
            _build_estimator("KMeans", device, {"n_clusters": 4, "max_iter": 30}),
            X_clf,
            None,
        ),
    ]

    results: List[Dict[str, Any]] = []
    t_total = time.perf_counter()
    for label, est, X_data, y_data in workloads:
        t0 = time.perf_counter()
        if y_data is not None:
            est.fit(X_data, y_data)
        else:
            est.fit(X_data)
        fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        est.predict(X_data)
        pred_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        results.append(
            {
                "workload": label,
                "device": getattr(est, "device_", None) or device,
                "n_samples": len(X_data),
                "n_features": len(X_data[0]),
                "fit_ms": fit_ms,
                "predict_ms": pred_ms,
            }
        )

    return {
        "version": ochreml.__version__,
        "requested_device": device,
        "available_devices": ochreml.get_available_devices(),
        "total_time_sec": round(time.perf_counter() - t_total, 3),
        "benchmarks": results,
    }


def op_catalog() -> Dict[str, Any]:
    """Return concise structured catalog of Classical ML estimators & ochreml.nn modules (o´∀｀o)."""
    estimators = {
        "linear_model": [
            {"name": "LinearRegression", "params": ["fit_intercept=True", "device=None"]},
            {"name": "Ridge", "params": ["alpha=1.0", "fit_intercept=True", "device=None"]},
            {"name": "RidgeClassifier", "params": ["alpha=1.0", "fit_intercept=True", "device=None"]},
            {"name": "RidgeCV", "params": ["alphas=(0.1, 1.0, 10.0)", "fit_intercept=True", "cv=None", "device=None"]},
            {"name": "LogisticRegression", "params": ["C=1.0", "max_iter=100", "fit_intercept=True", "device=None"]},
            {"name": "Lasso", "params": ["alpha=1.0", "max_iter=1000", "fit_intercept=True", "device=None"]},
            {"name": "ElasticNet", "params": ["alpha=1.0", "l1_ratio=0.5", "max_iter=1000", "device=None"]},
            {"name": "SGDClassifier", "params": ["loss='hinge'", "alpha=0.0001", "max_iter=1000", "device=None"]},
            {"name": "SGDRegressor", "params": ["loss='squared_error'", "alpha=0.0001", "max_iter=1000", "device=None"]},
        ],
        "glm": [
            {"name": "HuberRegressor", "params": ["epsilon=1.35", "alpha=0.0001", "max_iter=100", "device=None"]},
            {"name": "QuantileRegressor", "params": ["quantile=0.5", "alpha=1.0", "device=None"]},
            {"name": "PoissonRegressor", "params": ["alpha=1.0", "max_iter=100", "device=None"]},
            {"name": "GammaRegressor", "params": ["alpha=1.0", "max_iter=100", "device=None"]},
            {"name": "TweedieRegressor", "params": ["power=0.0", "alpha=1.0", "max_iter=100", "device=None"]},
        ],
        "tree": [
            {"name": "DecisionTreeClassifier", "params": ["criterion='gini'", "max_depth=None", "min_samples_split=2", "min_samples_leaf=1"]},
            {"name": "DecisionTreeRegressor", "params": ["criterion='squared_error'", "max_depth=None", "min_samples_split=2", "min_samples_leaf=1"]},
        ],
        "ensemble": [
            {"name": "RandomForestClassifier", "params": ["n_estimators=100", "max_depth=None", "device=None"]},
            {"name": "RandomForestRegressor", "params": ["n_estimators=100", "max_depth=None", "device=None"]},
            {"name": "ExtraTreesClassifier", "params": ["n_estimators=100", "max_depth=None", "device=None"]},
            {"name": "ExtraTreesRegressor", "params": ["n_estimators=100", "max_depth=None", "device=None"]},
            {"name": "GradientBoostingClassifier", "params": ["n_estimators=100", "learning_rate=0.1", "max_depth=3"]},
            {"name": "GradientBoostingRegressor", "params": ["n_estimators=100", "learning_rate=0.1", "max_depth=3"]},
            {"name": "HistGradientBoostingClassifier", "params": ["max_iter=100", "learning_rate=0.1", "max_leaf_nodes=31", "device=None"]},
            {"name": "HistGradientBoostingRegressor", "params": ["max_iter=100", "learning_rate=0.1", "max_leaf_nodes=31", "device=None"]},
            {"name": "AdaBoostClassifier", "params": ["n_estimators=50", "learning_rate=1.0"]},
            {"name": "AdaBoostRegressor", "params": ["n_estimators=50", "learning_rate=1.0"]},
            {"name": "IsolationForest", "params": ["n_estimators=100", "contamination='auto'"]},
            {"name": "BaggingClassifier", "params": ["estimator=None", "n_estimators=10"]},
            {"name": "BaggingRegressor", "params": ["estimator=None", "n_estimators=10"]},
            {"name": "VotingClassifier", "params": ["estimators", "voting='hard'"]},
            {"name": "StackingClassifier", "params": ["estimators", "final_estimator=None", "cv=5"]},
        ],
        "svm": [
            {"name": "LinearSVC", "params": ["C=1.0", "max_iter=1000", "device=None"]},
            {"name": "LinearSVR", "params": ["C=1.0", "epsilon=0.0", "max_iter=1000", "device=None"]},
            {"name": "SVC", "params": ["C=1.0", "kernel='rbf'", "gamma='scale'", "device=None"]},
            {"name": "SVR", "params": ["C=1.0", "kernel='rbf'", "epsilon=0.1", "device=None"]},
            {"name": "OneClassSVM", "params": ["kernel='rbf'", "nu=0.5", "device=None"]},
        ],
        "neighbors": [
            {"name": "KNeighborsClassifier", "params": ["n_neighbors=5", "weights='uniform'", "device=None"]},
            {"name": "KNeighborsRegressor", "params": ["n_neighbors=5", "weights='uniform'", "device=None"]},
            {"name": "RadiusNeighborsClassifier", "params": ["radius=1.0", "weights='uniform'", "device=None"]},
            {"name": "RadiusNeighborsRegressor", "params": ["radius=1.0", "weights='uniform'", "device=None"]},
        ],
        "naive_bayes": [
            {"name": "GaussianNB", "params": ["var_smoothing=1e-9"], "supports_stream": True},
            {"name": "MultinomialNB", "params": ["alpha=1.0"], "supports_stream": True},
            {"name": "BernoulliNB", "params": ["alpha=1.0", "binarize=0.0"], "supports_stream": True},
            {"name": "ComplementNB", "params": ["alpha=1.0"], "supports_stream": True},
        ],
        "cluster_and_mixture": [
            {"name": "KMeans", "params": ["n_clusters=8", "max_iter=300", "device=None"]},
            {"name": "MiniBatchKMeans", "params": ["n_clusters=8", "batch_size=1024", "device=None"], "supports_stream": True},
            {"name": "GaussianMixture", "params": ["n_components=1", "covariance_type='full'", "device=None"]},
            {"name": "DBSCAN", "params": ["eps=0.5", "min_samples=5", "device=None"]},
            {"name": "OPTICS", "params": ["min_samples=5", "device=None"]},
            {"name": "SpectralClustering", "params": ["n_clusters=8", "device=None"]},
            {"name": "AgglomerativeClustering", "params": ["n_clusters=2", "linkage='ward'"]},
            {"name": "LocalOutlierFactor", "params": ["n_neighbors=20", "contamination='auto'"]},
        ],
        "decomposition_and_manifold": [
            {"name": "PCA", "params": ["n_components=None", "device=None"]},
            {"name": "TruncatedSVD", "params": ["n_components=2", "device=None"]},
            {"name": "KernelPCA", "params": ["n_components=None", "kernel='linear'", "device=None"]},
            {"name": "NMF", "params": ["n_components=None", "max_iter=200", "device=None"]},
            {"name": "CCA", "params": ["n_components=2", "device=None"]},
            {"name": "PLSRegression", "params": ["n_components=2", "device=None"]},
            {"name": "LinearDiscriminantAnalysis", "params": ["n_components=None", "device=None"]},
            {"name": "QuadraticDiscriminantAnalysis", "params": ["reg_param=0.0", "device=None"]},
            {"name": "TSNE", "params": ["n_components=2", "perplexity=30.0", "device=None"]},
            {"name": "MDS", "params": ["n_components=2", "device=None"]},
        ],
        "kernel_neural_gp": [
            {"name": "KernelRidge", "params": ["alpha=1.0", "kernel='linear'", "device=None"]},
            {"name": "MLPClassifier", "params": ["hidden_layer_sizes=(100,)", "max_iter=200", "device=None"], "supports_stream": True},
            {"name": "MLPRegressor", "params": ["hidden_layer_sizes=(100,)", "max_iter=200", "device=None"], "supports_stream": True},
            {"name": "GaussianProcessRegressor", "params": ["alpha=1e-10", "device=None"]},
            {"name": "GaussianProcessClassifier", "params": ["max_iter_predict=100", "device=None"]},
        ],
        "preprocessing_and_utilities": [
            "StandardScaler",
            "MinMaxScaler",
            "MaxAbsScaler",
            "RobustScaler",
            "Normalizer",
            "OneHotEncoder",
            "OrdinalEncoder",
            "TargetEncoder",
            "LabelEncoder",
            "SimpleImputer",
            "KNNImputer",
            "IterativeImputer",
            "TfidfVectorizer",
            "CountVectorizer",
            "ColumnTransformer",
            "Pipeline",
            "GridSearchCV",
            "RandomizedSearchCV",
            "SelectKBest",
            "VarianceThreshold",
        ],
    }

    nn_catalog = {
        "core": [
            {"name": "Tensor", "params": ["data", "requires_grad=False", "dtype='float32'", "device=None"]},
            {"name": "Parameter", "params": ["data", "dtype='float32'", "device=None"]},
            {"name": "Module", "methods": ["forward", "parameters", "train", "eval", "to", "zero_grad"]},
            {"name": "ModuleList", "params": ["modules=None"]},
            {"name": "Sequential", "params": ["*layers"], "methods": ["fit", "predict", "save", "from_dit_bytes"]},
        ],
        "layers_and_activations": [
            {"name": "Linear", "params": ["in_features", "out_features", "bias=True", "device=None"]},
            {"name": "Conv2d", "params": ["in_channels", "out_channels", "kernel_size", "stride=1", "padding=0"]},
            {"name": "DepthwiseConv2d", "params": ["channels", "kernel_size", "stride=1", "padding=0"]},
            {"name": "MaxPool2d", "params": ["kernel_size", "stride=None", "padding=0"]},
            {"name": "AvgPool2d", "params": ["kernel_size", "stride=None", "padding=0"]},
            {"name": "GlobalAvgPool2d", "params": []},
            {"name": "BatchNorm2d", "params": ["num_features", "eps=1e-5", "momentum=0.1"]},
            {"name": "Flatten", "params": ["start_dim=1"]},
            {"name": "ResidualBlock", "params": ["in_channels", "out_channels", "stride=1"]},
            {"name": "RNN", "params": ["input_size", "hidden_size", "nonlinearity='tanh'"]},
            {"name": "GRU", "params": ["input_size", "hidden_size"]},
            {"name": "LSTM", "params": ["input_size", "hidden_size"]},
            {"name": "Embedding", "params": ["num_embeddings", "embedding_dim"]},
            {"name": "LayerNorm", "params": ["normalized_shape", "eps=1e-5"]},
            {"name": "RMSNorm", "params": ["normalized_shape", "eps=1e-6"]},
            {"name": "Dropout", "params": ["p=0.5"]},
            {"name": "ReLU", "params": []},
            {"name": "Sigmoid", "params": []},
            {"name": "Tanh", "params": []},
            {"name": "GELU", "params": []},
            {"name": "SiLU", "params": []},
        ],
        "transformer_and_lora": [
            {"name": "PositionalEncoding", "params": ["d_model", "max_len=5000"]},
            {"name": "RoPE", "params": ["head_dim", "max_seq_len=2048", "theta=10000.0"]},
            {"name": "ScaledDotProductAttention", "params": ["is_causal=False"]},
            {"name": "KVCache", "params": ["batch", "num_kv_heads", "max_seq_len", "head_dim", "dtype='f32'"], "methods": ["reset", "cur_len", "byte_len"]},
            {"name": "MultiHeadAttention", "params": ["d_model", "num_heads", "num_kv_heads=None"]},
            {"name": "SwiGLU", "params": ["d_model", "hidden_dim"]},
            {"name": "FeedForward", "params": ["d_model", "d_ff"]},
            {"name": "TransformerEncoder", "params": ["num_layers", "d_model", "num_heads", "d_ff"]},
            {"name": "TransformerDecoder", "params": ["num_layers", "d_model", "num_heads", "d_ff"]},
            {"name": "BpeTokenizer", "methods": ["from_file", "from_json", "from_gguf", "encode", "decode", "apply_chat_template"]},
            {"name": "StreamDecoder", "params": ["tokenizer", "skip_special_tokens=True"], "methods": ["push", "flush", "reset"]},
            {"name": "TokenDataset", "methods": ["from_bin", "from_jsonl", "from_text", "next_batch", "checkpoint_offset", "seek", "reset", "num_batches"]},
            {"name": "CausalLM", "tag": [101, 103], "params": ["vocab_size", "d_model", "num_layers", "num_heads", "max_seq_len=2048", "quant=['nf4', 'q4_k', 'q8_0', 'bf16', 'f16', 'f32']"], "methods": ["from_pretrained", "from_gguf", "generate", "generate_stream", "train_steps", "attach_lora", "train_lora_steps", "save_lora", "load_lora", "save_safetensors", "save", "load", "weight_bytes", "quant_summary"]},
            {"name": "LoRALinear", "params": ["base_linear", "rank=4", "alpha=1.0"]},
            {"name": "LoRAAdapterState", "tag": 102, "methods": ["save", "from_dit_bytes"]},
        ],
        "losses_and_optimizers": [
            {"name": "MSELoss", "params": []},
            {"name": "CrossEntropyLoss", "params": []},
            {"name": "SGD", "params": ["params", "lr=0.01", "momentum=0.0", "weight_decay=0.0"]},
            {"name": "Adam", "params": ["params", "lr=0.001", "betas=(0.9, 0.999)", "weight_decay=0.0"]},
            {"name": "AdamW", "params": ["params", "lr=0.001", "betas=(0.9, 0.999)", "weight_decay=0.01"]},
            {"name": "AdamW8bit", "params": ["params", "lr=0.001", "betas=(0.9, 0.999)", "weight_decay=0.01"], "methods": ["step", "zero_grad", "state_bytes"]},
            {"name": "Muon", "params": ["params", "lr=0.02", "momentum=0.95", "nesterov=True", "ns_steps=5", "weight_decay=0.01", "adamw_lr=0.001"]},
            {"name": "StepLR", "params": ["optimizer", "step_size", "gamma=0.1"]},
            {"name": "CosineAnnealingLR", "params": ["optimizer", "t_max", "eta_min=0.0"]},
            {"name": "WarmupCosineLR", "params": ["optimizer", "warmup_steps", "total_steps"]},
        ],
    }

    rl_catalog = {
        "envs": [
            {"name": "BanditEnv", "params": ["n_arms=4", "reward_type='bernoulli'", "means=None", "stds=None", "num_envs=1", "seed=42"]},
            {"name": "GridWorld", "params": ["rows=5", "cols=5", "start=0", "goal=None", "obstacles=None", "step_penalty=-0.04", "goal_reward=1.0", "max_steps=100", "num_envs=1", "seed=42"]},
            {"name": "CartPole", "params": ["max_steps=500", "num_envs=1", "seed=42"]},
            {"name": "Pendulum", "params": ["max_steps=200", "num_envs=1", "seed=42"]},
        ],
        "bandits": [
            {"name": "EpsilonGreedy", "tag": 110, "params": ["n_arms", "epsilon=0.1", "epsilon_decay=1.0", "min_epsilon=0.01", "seed=42"]},
            {"name": "UCB1", "tag": 111, "params": ["n_arms", "c=1.41421356"]},
            {"name": "ThompsonSampling", "tag": 112, "params": ["n_arms", "mode='bernoulli'", "seed=42"]},
        ],
        "tabular": [
            {"name": "QLearning", "tag": 113, "params": ["n_states", "n_actions", "lr=0.1", "gamma=0.99", "epsilon=1.0", "epsilon_decay=0.995", "min_epsilon=0.05", "seed=42"]},
            {"name": "SARSA", "tag": 114, "params": ["n_states", "n_actions", "lr=0.1", "gamma=0.99", "epsilon=1.0", "epsilon_decay=0.995", "min_epsilon=0.05", "seed=42"]},
            {"name": "ExpectedSARSA", "tag": 115, "params": ["n_states", "n_actions", "lr=0.1", "gamma=0.99", "epsilon=1.0", "epsilon_decay=0.995", "min_epsilon=0.05", "seed=42"]},
        ],
        "buffers": [
            {"name": "ReplayBuffer", "params": ["capacity", "obs_dim", "act_dim=1", "is_discrete=True", "seed=42"]},
            {"name": "PrioritizedReplayBuffer", "params": ["capacity", "obs_dim", "act_dim=1", "is_discrete=True", "alpha=0.6", "beta=0.4", "beta_increment=1e-4", "seed=42"]},
            {"name": "RolloutBuffer", "params": ["capacity", "obs_dim", "act_dim=1", "seed=42"]},
            {"name": "ObsNormalizer", "params": ["obs_dim", "clip_obs=10.0", "eps=1e-8"]},
        ],
        "deep_rl": [
            {"name": "DQN", "tag": 116, "params": ["obs_dim", "act_dim", "hidden_sizes=(64, 64)", "lr=1e-3", "gamma=0.99", "prioritized=False", "normalize_obs=False", "device=None"]},
            {"name": "DoubleDQN", "tag": 117, "params": ["obs_dim", "act_dim", "hidden_sizes=(64, 64)", "lr=1e-3", "gamma=0.99", "prioritized=False", "normalize_obs=False", "device=None"]},
            {"name": "DuelingDQN", "tag": 118, "params": ["obs_dim", "act_dim", "hidden_sizes=(64, 64)", "lr=1e-3", "gamma=0.99", "prioritized=False", "normalize_obs=False", "device=None"]},
            {"name": "REINFORCE", "tag": 119, "params": ["obs_dim", "act_dim", "is_discrete=True", "hidden_sizes=(64, 64)", "lr=1e-3", "gamma=0.99", "normalize_obs=False", "device=None"]},
            {"name": "A2C", "tag": 120, "params": ["obs_dim", "act_dim", "is_discrete=True", "hidden_sizes=(64, 64)", "lr=7e-4", "gamma=0.99", "gae_lambda=0.95", "n_steps=32", "normalize_obs=False", "device=None"]},
            {"name": "PPO", "tag": 121, "params": ["obs_dim", "act_dim", "is_discrete=True", "hidden_sizes=(64, 64)", "lr=3e-4", "gamma=0.99", "gae_lambda=0.95", "clip_range=0.2", "normalize_obs=False", "device=None"]},
            {"name": "SAC", "tag": 122, "params": ["obs_dim", "act_dim", "action_low=None", "action_high=None", "hidden_sizes=(64, 64)", "lr=3e-4", "gamma=0.99", "tau=0.005", "auto_alpha=True", "normalize_obs=False", "device=None"]},
            {"name": "TD3", "tag": 123, "params": ["obs_dim", "act_dim", "action_low=None", "action_high=None", "hidden_sizes=(64, 64)", "lr=3e-4", "gamma=0.99", "tau=0.005", "policy_delay=2", "normalize_obs=False", "device=None"]},
        ],
    }

    return {
        "version": ochreml.__version__,
        "persistence": {"extension": ".dit", "magic": "DIT\\x01"},
        "estimators": estimators,
        "nn": nn_catalog,
        "rl": rl_catalog,
    }


def op_catalog_filtered(
    category: Optional[str] = None,
    search: Optional[str] = None,
) -> Dict[str, Any]:
    """Return filtered OchreML API catalog by category (`classical|nn|rl|all`) and optional query (＾▽＾)."""
    full = op_catalog()
    cat = (category or "all").strip().lower()
    if cat not in ("all", "classical", "nn", "rl"):
        raise ValueError(
            f"Invalid catalog category '{category}'. Expected one of: all, classical, nn, rl ( >_< )"
        )

    q = (search or "").strip().lower()
    items: List[Dict[str, Any]] = []

    def _collect(cat_label: str, groups: Dict[str, Any]) -> None:
        for group, entries in groups.items():
            for raw in entries:
                entry = {"name": raw, "params": []} if isinstance(raw, str) else raw
                name = str(entry.get("name", ""))
                if not q or q in name.lower() or q in group.lower():
                    items.append({"category": cat_label, "group": group, **entry})

    if cat in ("all", "classical"):
        _collect("classical", full["estimators"])

    if cat in ("all", "nn"):
        _collect("nn", full["nn"])

    if cat in ("all", "rl"):
        _collect("rl", full["rl"])

    return {
        "version": full["version"],
        "category": cat,
        "search": search,
        "count": len(items),
        "items": items,
    }


def op_explain(model_path: str, top_k: Optional[int] = None) -> Dict[str, Any]:
    """
    Explain a fitted `.dit` model by extracting ranked feature importances or coefficients (*≧ω≦*).
    Automatically resolves original column names from `feature_names_in_` (OMFN trailer) when present.
    """
    info = op_inspect_dit(model_path)
    model = ochreml.load(model_path, device="cpu")
    model_type = info.get("model_type") or type(model).__name__

    raw_names = getattr(model, "feature_names_in_", None)
    feature_names: Optional[List[str]] = (
        [str(c) for c in list(raw_names)] if raw_names is not None else None
    )

    fi = getattr(model, "feature_importances_", None)
    coef = getattr(model, "coef_", None)

    method: str
    ranked: List[Dict[str, Any]] = []

    if fi is not None:
        method = "feature_importances"
        vals = [float(v) for v in list(fi)]
        n_feat = len(vals)
        names = (
            feature_names
            if (feature_names is not None and len(feature_names) == n_feat)
            else [f"f{i}" for i in range(n_feat)]
        )
        pairs = sorted(
            [(names[i], vals[i], i) for i in range(n_feat)],
            key=lambda t: abs(t[1]),
            reverse=True,
        )
        for rank, (fname, imp, idx) in enumerate(pairs, start=1):
            ranked.append(
                {
                    "rank": rank,
                    "feature": fname,
                    "index": idx,
                    "importance": round(imp, 8),
                }
            )
    elif coef is not None:
        method = "coefficients"
        coef_list = coef.tolist() if hasattr(coef, "tolist") else list(coef)
        if coef_list and isinstance(coef_list[0], (list, tuple)):
            # 2D coef matrix (n_classes_or_targets, n_features)
            n_feat = len(coef_list[0])
            names = (
                feature_names
                if (feature_names is not None and len(feature_names) == n_feat)
                else [f"f{i}" for i in range(n_feat)]
            )
            mags = []
            for j in range(n_feat):
                col_vals = [float(row[j]) for row in coef_list]
                l2 = math.sqrt(sum(v * v for v in col_vals) / max(len(col_vals), 1))
                mean_signed = sum(col_vals) / max(len(col_vals), 1)
                mags.append((names[j], l2, mean_signed, j))
            mags.sort(key=lambda t: t[1], reverse=True)
            for rank, (fname, mag, signed, idx) in enumerate(mags, start=1):
                ranked.append(
                    {
                        "rank": rank,
                        "feature": fname,
                        "index": idx,
                        "importance": round(mag, 8),
                        "coefficient": round(signed, 8),
                    }
                )
        else:
            vals = [float(v) for v in coef_list]
            n_feat = len(vals)
            names = (
                feature_names
                if (feature_names is not None and len(feature_names) == n_feat)
                else [f"f{i}" for i in range(n_feat)]
            )
            pairs = sorted(
                [(names[i], abs(vals[i]), vals[i], i) for i in range(n_feat)],
                key=lambda t: t[1],
                reverse=True,
            )
            for rank, (fname, mag, signed, idx) in enumerate(pairs, start=1):
                ranked.append(
                    {
                        "rank": rank,
                        "feature": fname,
                        "index": idx,
                        "importance": round(mag, 8),
                        "coefficient": round(signed, 8),
                    }
                )
    else:
        raise ValueError(
            f"Model '{model_type}' does not expose 'feature_importances_' or 'coef_' for explanation ( >_< )"
        )

    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1 ( >_< )")
        ranked = ranked[: int(top_k)]

    return {
        "path": str(model_path),
        "model_type": model_type,
        "method": method,
        "n_features": getattr(model, "n_features_in_", len(ranked)),
        "has_feature_names": feature_names is not None,
        "features": ranked,
    }


def op_diff_dit(
    path_a: str,
    path_b: str,
    data_path: Optional[str] = None,
    target: Optional[str] = None,
    task: str = "auto",
) -> Dict[str, Any]:
    """
    Compare two `.dit` models across tag, size, metadata/hyperparameters, and optional eval metrics (＾▽＾).
    """
    info_a = op_inspect_dit(path_a)
    info_b = op_inspect_dit(path_b)

    meta_a = info_a.get("metadata") or {}
    meta_b = info_b.get("metadata") or {}
    all_keys = sorted(set(meta_a.keys()) | set(meta_b.keys()))

    changed: Dict[str, Dict[str, Any]] = {}
    only_in_a: Dict[str, Any] = {}
    only_in_b: Dict[str, Any] = {}
    for k in all_keys:
        if k not in meta_b:
            only_in_a[k] = meta_a[k]
        elif k not in meta_a:
            only_in_b[k] = meta_b[k]
        elif meta_a[k] != meta_b[k]:
            changed[k] = {"a": meta_a[k], "b": meta_b[k]}

    report: Dict[str, Any] = {
        "model_a": {
            "path": info_a["path"],
            "model_type": info_a["model_type"],
            "tag": info_a["tag"],
            "size_bytes": info_a["size_bytes"],
        },
        "model_b": {
            "path": info_b["path"],
            "model_type": info_b["model_type"],
            "tag": info_b["tag"],
            "size_bytes": info_b["size_bytes"],
        },
        "same_model_type": info_a["model_type"] == info_b["model_type"],
        "same_tag": info_a["tag"] == info_b["tag"],
        "size_delta_bytes": int(info_b["size_bytes"]) - int(info_a["size_bytes"]),
        "metadata_diff": {
            "changed": changed,
            "only_in_a": only_in_a,
            "only_in_b": only_in_b,
        },
    }

    if data_path is not None:
        if not target:
            raise ValueError("--target is required when --data is provided for diff evaluation ( >_< )")
        eval_a = op_eval(path_a, data_path, target=target, task=task)
        eval_b = op_eval(path_b, data_path, target=target, task=task)
        metric_deltas: Dict[str, float] = {}
        for k, va in eval_a.get("metrics", {}).items():
            vb = eval_b.get("metrics", {}).get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                metric_deltas[k] = round(float(vb) - float(va), 6)
        report["evaluation"] = {
            "data_path": str(data_path),
            "target": target,
            "model_a_metrics": eval_a.get("metrics", {}),
            "model_b_metrics": eval_b.get("metrics", {}),
            "metric_deltas_b_minus_a": metric_deltas,
        }

    return report


def op_export(
    model_path: str,
    fmt: str,
    out_path: str,
    opset: int = 15,
    prefix: str = "ochreml",
) -> Dict[str, Any]:
    """Export a `.dit` model to ONNX (`onnx`), zero-heap C99 (`c-header`), or `#![no_std]` Rust (`rust-nostd`) (*≧ω≦*)."""
    src = ochreml._validate_dit_path(model_path)
    p_src = Path(src)
    if not p_src.exists():
        raise FileNotFoundError(f"Model file not found: '{src}' (´；ω；`)")

    norm_fmt = fmt.strip().lower()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    info = op_inspect_dit(src)

    if norm_fmt == "onnx":
        rep = ochreml.export_onnx(src, str(out_p), opset=int(opset))
        return {
            "format": "onnx",
            "source": str(p_src),
            "model_type": info.get("model_type"),
            **rep,
        }
    if norm_fmt in ("c-header", "c", "c99"):
        code = ochreml.export_edge_c(src, out_path=str(out_p), prefix=prefix)
        return {
            "format": "c-header",
            "source": str(p_src),
            "model_type": info.get("model_type"),
            "out_path": str(out_p),
            "size_bytes": len(code.encode("utf-8")),
            "prefix": prefix,
        }
    if norm_fmt in ("rust-nostd", "rust", "nostd"):
        code = ochreml.export_edge_rust(src, out_path=str(out_p))
        return {
            "format": "rust-nostd",
            "source": str(p_src),
            "model_type": info.get("model_type"),
            "out_path": str(out_p),
            "size_bytes": len(code.encode("utf-8")),
        }

    raise ValueError(
        f"Unsupported export format '{fmt}'. Expected one of: onnx, c-header, rust-nostd ( >_< )"
    )
