# OchreML utility module (＾▽＾)
# Data format converters, Zero-Copy Buffer Protocol, Sparse CSR/CSC, Native DataFrame Ingest,
# feature_names_in_ tracking, and OMFN self-delimiting .dit metadata helpers (*≧ω≦*).
# Supports: NumPy ndarray, SciPy sparse (CSR/CSC), Pandas, Polars, PyArrow / Arrow C Data Interface,
# DataFrame Interchange (__dataframe__), and Python Lists — with ZERO required external dependencies.

from __future__ import annotations

import json
import struct
from typing import Any, List, Optional, Tuple

try:
    import numpy as _np
except ImportError:
    _np = None

_OMFN_MAGIC = b"OMFN"


# ---------------------------------------------------------------------------
# Self-Delimiting OMFN Trailer Helpers for feature_names_in_ Persistence
# Layout: [original_payload][utf8_json_array][u32_le json_len][b"OMFN"]
# ---------------------------------------------------------------------------


def append_omfn_trailer(payload: bytes, feature_names: Optional[Any]) -> bytes:
    """Append a self-delimiting OMFN trailer carrying feature_names_in_ to a .dit payload (＾▽＾)."""
    clean_payload, _ = strip_omfn_trailer(payload)
    if feature_names is None:
        return clean_payload
    names = [str(c) for c in list(feature_names)]
    if not names:
        return clean_payload
    json_bytes = json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return clean_payload + json_bytes + struct.pack("<I", len(json_bytes)) + _OMFN_MAGIC


def strip_omfn_trailer(raw: bytes) -> Tuple[bytes, Optional[List[str]]]:
    """Always strip any self-delimiting OMFN trailer before passing bytes to from_bytes() (*≧ω≦*)."""
    if len(raw) < 8 or raw[-4:] != _OMFN_MAGIC:
        return raw, None
    (json_len,) = struct.unpack("<I", raw[-8:-4])
    if json_len > len(raw) - 8:
        return raw, None
    json_start = len(raw) - 8 - json_len
    try:
        parsed = json.loads(raw[json_start : len(raw) - 8].decode("utf-8"))
        if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
            return raw[:json_start], parsed
    except Exception:
        pass
    return raw, None


def attach_feature_names(estimator: Any, names: Optional[List[str]]) -> Any:
    """Attach loaded feature_names_in_ onto an estimator if present (o´∀｀o)."""
    if names is not None and len(names) > 0:
        try:
            estimator.feature_names_in_ = (
                _np.asarray(names, dtype=object) if _np is not None else list(names)
            )
        except Exception:
            pass
    return estimator


def save_dit_with_metadata(path: str, payload: bytes, estimator: Any) -> None:
    """Write a .dit payload to disk, appending OMFN trailer when feature_names_in_ is present (＾▽＾)."""
    names = getattr(estimator, "feature_names_in_", None)
    final_bytes = append_omfn_trailer(payload, names)
    with open(path, "wb") as f:
        f.write(final_bytes)


def read_dit_stripped(path: str) -> Tuple[bytes, Optional[List[str]]]:
    """Read a .dit file and strip any OMFN metadata trailer before binary decoding (*≧ω≦*)."""
    with open(path, "rb") as f:
        raw = f.read()
    return strip_omfn_trailer(raw)


# ---------------------------------------------------------------------------
# Zero-Copy SciPy Sparse Matrix Helpers (Duck-Typed, Zero scipy Import)
# ---------------------------------------------------------------------------


def is_sparse_matrix(X: Any) -> bool:
    """Detect SciPy-compatible sparse matrices/arrays via duck-typing without importing scipy (＾▽＾)."""
    return (
        X is not None
        and hasattr(X, "format")
        and hasattr(X, "shape")
        and hasattr(X, "nnz")
        and (hasattr(X, "tocsr") or (hasattr(X, "data") and hasattr(X, "indices") and hasattr(X, "indptr")))
    )


def extract_sparse_csr(X: Any) -> Tuple[Any, Any, Any, int, int]:
    """Extract contiguous CSR buffers `(data, indices, indptr, n_rows, n_cols)` without densification (*≧ω≦*)."""
    if not is_sparse_matrix(X):
        raise TypeError(f"Expected a sparse matrix, got {type(X)} ( >_< )")

    shape = getattr(X, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError(f"Sparse input X must be 2D (n_samples, n_features), got shape {shape} ( >_< )")

    csr = X if getattr(X, "format", None) == "csr" else X.tocsr()
    if hasattr(csr, "has_canonical_format") and not csr.has_canonical_format:
        csr.sum_duplicates()

    n_rows, n_cols = int(csr.shape[0]), int(csr.shape[1])
    if _np is not None:
        data = csr.data
        if not (isinstance(data, _np.ndarray) and data.dtype == _np.float64 and data.flags.c_contiguous):
            data = _np.ascontiguousarray(data, dtype=_np.float64)
        indices = csr.indices
        if not (
            isinstance(indices, _np.ndarray)
            and indices.dtype in (_np.int32, _np.int64)
            and indices.flags.c_contiguous
        ):
            indices = _np.ascontiguousarray(indices, dtype=_np.int64)
        indptr = csr.indptr
        if not (
            isinstance(indptr, _np.ndarray)
            and indptr.dtype in (_np.int32, _np.int64)
            and indptr.flags.c_contiguous
        ):
            indptr = _np.ascontiguousarray(indptr, dtype=_np.int64)
    else:
        import array

        data = array.array("d", (float(v) for v in csr.data))
        indices = array.array("q", (int(v) for v in csr.indices))
        indptr = array.array("q", (int(v) for v in csr.indptr))

    return data, indices, indptr, n_rows, n_cols


# ---------------------------------------------------------------------------
# Native DataFrame Ingest & feature_names_in_ Tracking (Zero Dependencies)
# ---------------------------------------------------------------------------


def extract_feature_names(X: Any) -> Optional[List[str]]:
    """Extract column names from Pandas, Polars, PyArrow, or __dataframe__ objects (o´∀｀o)."""
    if X is None or is_sparse_matrix(X):
        return None
    if _np is not None and type(X) is _np.ndarray:
        if X.dtype.names:
            return [str(n) for n in X.dtype.names]
        return None

    # PyArrow Table / RecordBatch (or duck-typed equivalent)
    if hasattr(X, "column_names") and hasattr(X, "num_columns"):
        try:
            cols = X.column_names
            if not callable(cols):
                return [str(c) for c in cols]
        except Exception:
            pass

    # Pandas / Polars DataFrame
    if hasattr(X, "columns"):
        cols = getattr(X, "columns")
        if not callable(cols):
            try:
                return [str(c) for c in list(cols)]
            except Exception:
                pass

    # Generic DataFrame Interchange Protocol (__dataframe__)
    if hasattr(X, "__dataframe__") and callable(X.__dataframe__):
        try:
            df_ix = X.__dataframe__()
            return [str(c) for c in df_ix.column_names()]
        except Exception:
            pass

    return None


def record_feature_names(estimator: Any, X: Any) -> None:
    """Store feature_names_in_ on estimator during fit() if X exposes column names (＾▽＾)."""
    if estimator is None:
        return
    names = extract_feature_names(X)
    if names is not None and len(names) > 0:
        estimator.feature_names_in_ = (
            _np.asarray(names, dtype=object) if _np is not None else list(names)
        )
    elif hasattr(estimator, "feature_names_in_"):
        try:
            delattr(estimator, "feature_names_in_")
        except Exception:
            estimator.feature_names_in_ = None


def validate_feature_names(estimator: Any, X: Any) -> None:
    """Validate incoming DataFrame/Table column names & order against fitted feature_names_in_ (・`ω´・)."""
    if estimator is None:
        return
    expected_raw = getattr(estimator, "feature_names_in_", None)
    if expected_raw is None:
        return
    incoming = extract_feature_names(X)
    if incoming is None:
        return
    expected = [str(c) for c in list(expected_raw)]
    if incoming == expected:
        return

    expected_set = set(expected)
    incoming_set = set(incoming)
    missing = [c for c in expected if c not in incoming_set]
    unseen = [c for c in incoming if c not in expected_set]

    details: List[str] = []
    if len(incoming) != len(expected):
        details.append(f"expected {len(expected)} columns, got {len(incoming)}")
    if missing:
        details.append(f"missing columns: {missing[:5]}")
    if unseen:
        details.append(f"unseen columns: {unseen[:5]}")
    if not missing and not unseen and len(incoming) == len(expected):
        details.append(f"column order mismatch: expected {expected[:5]}, got {incoming[:5]}")
    raise ValueError(
        "Feature names seen at predict/transform time do not match those passed during fit: "
        + "; ".join(details)
        + " ( >_< )"
    )


def _arrow_column_to_1d(col: Any) -> Any:
    """Convert a PyArrow Array/ChunkedArray or Arrow C Data Interface column to 1D float64 array."""
    if _np is not None:
        if hasattr(col, "to_numpy") and callable(col.to_numpy):
            try:
                return _np.asarray(col.to_numpy(zero_copy_only=False), dtype=_np.float64).ravel()
            except TypeError:
                return _np.asarray(col.to_numpy(), dtype=_np.float64).ravel()
        if hasattr(col, "__arrow_c_array__"):
            try:
                import pyarrow as pa  # type: ignore

                return _np.asarray(pa.array(col).to_numpy(zero_copy_only=False), dtype=_np.float64).ravel()
            except Exception:
                pass
        if hasattr(col, "to_pylist") and callable(col.to_pylist):
            return _np.asarray(col.to_pylist(), dtype=_np.float64).ravel()
        return _np.asarray(col, dtype=_np.float64).ravel()

    if hasattr(col, "to_pylist") and callable(col.to_pylist):
        return [float(v) for v in col.to_pylist()]
    return [float(v) for v in list(col)]


def _try_dataframe_to_2d(X: Any) -> Optional[Tuple[bool, Any]]:
    """Convert Pandas, Polars, PyArrow, Arrow C Data Interface, or __dataframe__ table to 2D float64."""
    type_name = type(X).__name__
    module_name = type(X).__module__

    # 1. PyArrow Table / RecordBatch (or duck-typed columnar table)
    if hasattr(X, "num_columns") and hasattr(X, "column"):
        n_cols = int(X.num_columns)
        n_rows = int(getattr(X, "num_rows", 0))
        if n_rows == 0 or n_cols == 0:
            raise ValueError("Feature matrix X cannot be empty (´-ω-`)")
        cols = [_arrow_column_to_1d(X.column(j)) for j in range(n_cols)]
        if _np is not None:
            arr = _np.empty((n_rows, n_cols), dtype=_np.float64)
            for j, col_arr in enumerate(cols):
                arr[:, j] = col_arr
            return True, arr
        return False, [[float(cols[j][r]) for j in range(n_cols)] for r in range(n_rows)]

    # 2. Arrow C Stream (__arrow_c_stream__) when pyarrow is available or to_pydict exists
    if hasattr(X, "__arrow_c_stream__") and not hasattr(X, "to_numpy"):
        try:
            import pyarrow as pa  # type: ignore

            tbl = pa.table(X)
            return _try_dataframe_to_2d(tbl)
        except Exception:
            if hasattr(X, "to_pydict") and callable(X.to_pydict):
                d = X.to_pydict()
                keys = list(d.keys())
                n_cols = len(keys)
                n_rows = len(d[keys[0]]) if keys else 0
                if n_rows == 0 or n_cols == 0:
                    raise ValueError("Feature matrix X cannot be empty (´-ω-`)")
                if _np is not None:
                    arr = _np.empty((n_rows, n_cols), dtype=_np.float64)
                    for j, k in enumerate(keys):
                        arr[:, j] = _np.asarray(d[k], dtype=_np.float64)
                    return True, arr
                return False, [[float(d[k][r]) for k in keys] for r in range(n_rows)]

    # 3. Pandas DataFrame, Polars DataFrame, NumPy array-like, or generic .to_numpy()
    if (
        hasattr(X, "__array__")
        or type_name == "ndarray"
        or "pandas" in module_name
        or "polars" in module_name
        or hasattr(X, "to_numpy")
    ):
        if _np is not None:
            if hasattr(X, "to_numpy"):
                try:
                    arr = X.to_numpy(dtype=_np.float64, copy=False)
                except TypeError:
                    arr = X.to_numpy()
            else:
                arr = _np.asarray(X)
            arr = _np.ascontiguousarray(arr, dtype=_np.float64)
            if arr.ndim == 1:
                raise ValueError(
                    "Feature matrix X must be a 2D array (n_samples, n_features) ( >_< )\n"
                    "Tip: Use X.reshape(-1, 1) if data has only 1 feature."
                )
            if arr.ndim != 2:
                raise ValueError(
                    f"Feature matrix dimension ({arr.ndim}D) is not supported. Must be 2D matrix (・`ω´・)"
                )
            return True, arr

    # 4. Generic DataFrame Interchange Protocol (__dataframe__)
    if hasattr(X, "__dataframe__") and callable(X.__dataframe__):
        df_ix = X.__dataframe__()
        col_names = list(df_ix.column_names())
        n_rows = int(df_ix.num_rows())
        n_cols = len(col_names)
        if n_rows == 0 or n_cols == 0:
            raise ValueError("Feature matrix X cannot be empty (´-ω-`)")
        if hasattr(X, "to_pydict") and callable(X.to_pydict):
            d = X.to_pydict()
            if _np is not None:
                arr = _np.empty((n_rows, n_cols), dtype=_np.float64)
                for j, k in enumerate(col_names):
                    arr[:, j] = _np.asarray(d[k], dtype=_np.float64)
                return True, arr
            return False, [[float(d[k][r]) for k in col_names] for r in range(n_rows)]
        cols_data = []
        for name in col_names:
            col_obj = df_ix.get_column_by_name(name)
            cols_data.append(_arrow_column_to_1d(col_obj))
        if _np is not None:
            arr = _np.empty((n_rows, n_cols), dtype=_np.float64)
            for j, c_arr in enumerate(cols_data):
                arr[:, j] = c_arr
            return True, arr
        return False, [[float(cols_data[j][r]) for j in range(n_cols)] for r in range(n_rows)]

    return None


def process_features(
    X: Any,
    *,
    estimator: Optional[Any] = None,
    reset: bool = False,
) -> Tuple[bool, Any]:
    """
    Process feature matrix X for Zero-Copy Buffer Protocol or Python fallback (*≧ω≦*).
    Supports NumPy, Pandas, Polars, PyArrow, Arrow C Data Interface, __dataframe__, and lists.
    When `estimator` is passed, records (`reset=True`) or validates (`reset=False`) `feature_names_in_`.
    Returns `(is_buffer, processed_data)`.
    """
    if X is None:
        raise ValueError("Feature matrix X cannot be None (´；ω；`)")

    if estimator is not None:
        if reset:
            record_feature_names(estimator, X)
        else:
            validate_feature_names(estimator, X)

    if _np is not None and type(X) is _np.ndarray:
        if X.ndim == 2 and X.dtype == _np.float64 and X.flags.c_contiguous:
            return True, X
        if X.ndim == 1:
            raise ValueError(
                "Feature matrix X must be a 2D array (n_samples, n_features) ( >_< )\n"
                "Tip: Use X.reshape(-1, 1) if data has only 1 feature."
            )
        if X.ndim != 2:
            raise ValueError(
                f"Feature matrix dimension ({X.ndim}D) is not supported. Must be 2D matrix (・`ω´・)"
            )
        return True, _np.ascontiguousarray(X, dtype=_np.float64)

    # Native DataFrame / Arrow / array-like conversion
    df_res = _try_dataframe_to_2d(X)
    if df_res is not None:
        return df_res

    # Python nested lists / tuples
    if isinstance(X, (list, tuple)):
        if len(X) == 0:
            raise ValueError("Feature matrix X cannot be empty (´-ω-`)")
        first = X[0]
        if not isinstance(first, (list, tuple)):
            raise ValueError(
                "Feature matrix X must be a nested list [[x1, x2], ...] instead of a 1D list ( >_< )"
            )
        if _np is not None:
            try:
                arr = _np.ascontiguousarray(X, dtype=_np.float64)
                if arr.ndim != 2:
                    raise ValueError("Feature matrix X must be a 2D array ( >_< )")
                return True, arr
            except ValueError as e:
                if "Feature matrix" in str(e):
                    raise
            except Exception:
                pass
        matrix = []
        expected_cols = len(first)
        for idx, row in enumerate(X):
            if not isinstance(row, (list, tuple)):
                raise ValueError(
                    f"Element at row {idx} must be a list or tuple (・`ω´・)"
                )
            if len(row) != expected_cols:
                raise ValueError(
                    f"Row {idx} column count ({len(row)}) differs from first row ({expected_cols}) (´；д；`)"
                )
            matrix.append([float(val) for val in row])
        return False, matrix

    raise TypeError(
        f"Data format {type(X)} is not supported. Please use List, NumPy, SciPy sparse, Pandas, Polars, or PyArrow (T_T)"
    )


def _try_1d_sequence(y: Any) -> Optional[Tuple[bool, Any]]:
    """Convert Pandas Series, Polars Series, PyArrow Array/ChunkedArray, or __arrow_c_array__ to 1D float64."""
    type_name = type(y).__name__
    module_name = type(y).__module__

    if (
        hasattr(y, "__arrow_c_array__")
        or (hasattr(y, "to_pylist") and callable(y.to_pylist) and not isinstance(y, (list, tuple)))
        or hasattr(y, "__array__")
        or type_name == "ndarray"
        or "pandas" in module_name
        or "polars" in module_name
        or "pyarrow" in module_name
        or hasattr(y, "to_numpy")
    ):
        arr = _arrow_column_to_1d(y)
        if _np is not None and isinstance(arr, _np.ndarray):
            return True, _np.ascontiguousarray(arr, dtype=_np.float64).ravel()
        return False, [float(v) for v in arr]
    return None


def process_target(y: Any) -> Tuple[bool, Any]:
    """
    Process target vector y for Zero-Copy Buffer Protocol or Python fallback (o´∀｀o)
    Supports List, NumPy, Pandas Series, Polars Series, and PyArrow Array/ChunkedArray.
    Returns `(is_buffer, processed_data)`.
    """
    if y is None:
        raise ValueError("Target vector y cannot be None (´；ω；`)")

    if _np is not None and type(y) is _np.ndarray:
        if y.ndim == 1 and y.dtype == _np.float64 and y.flags.c_contiguous:
            return True, y
        return True, _np.ascontiguousarray(y, dtype=_np.float64).ravel()

    res_1d = _try_1d_sequence(y)
    if res_1d is not None:
        return res_1d

    if isinstance(y, (list, tuple)):
        if _np is not None:
            try:
                arr = _np.ascontiguousarray(y, dtype=_np.float64).ravel()
                return True, arr
            except Exception:
                pass
        return False, [float(v) for v in y]

    raise TypeError(
        f"Target format ({type(y)}) is not supported. Please use List, NumPy, Pandas, Polars, or PyArrow (・`ω´・)"
    )


def to_feature_matrix(X: Any) -> List[List[float]]:
    """
    Convert feature input X to a 2D matrix list[list[float]] (*≧ω≦*)
    Supports Python nested lists, NumPy, Pandas, Polars, and PyArrow.
    """
    is_buf, data = process_features(X)
    if is_buf:
        return data.tolist()
    return data


def to_target_vector(y: Any) -> List[float]:
    """
    Convert target y to a 1D vector list[float] (o´∀｀o)
    Supports Python lists, NumPy, Pandas Series, Polars Series, and PyArrow Arrays.
    """
    is_buf, data = process_target(y)
    if is_buf:
        return data.tolist()
    return data


def process_target_multi(y: Any) -> Tuple[bool, Any, bool]:
    """
    Process 1D or 2D multi-output target y for Zero-Copy Buffer Protocol or Python fallback (*≧ω≦*)
    Returns `(is_buffer, processed_data, is_2d)`.
    """
    if y is None:
        raise ValueError("Target y cannot be None (´；ω；`)")

    if _np is not None and type(y) is _np.ndarray:
        if y.dtype == _np.float64 and y.flags.c_contiguous:
            if y.ndim == 1:
                return True, y, False
            if y.ndim == 2:
                return True, y, True
        arr = _np.ascontiguousarray(y, dtype=_np.float64)
        if arr.ndim == 1:
            return True, arr, False
        if arr.ndim == 2:
            return True, arr, True
        raise ValueError(
            f"Target dimension ({arr.ndim}D) is not supported. Must be 1D or 2D (・`ω´・)"
        )

    # 2D Table (PyArrow / Pandas / Polars DataFrame)
    if hasattr(y, "num_columns") and hasattr(y, "column"):
        is_buf, data = _try_dataframe_to_2d(y)  # type: ignore[misc]
        if is_buf and data.shape[1] == 1:
            return True, _np.ascontiguousarray(data[:, 0], dtype=_np.float64), False
        return is_buf, data, True

    type_name = type(y).__name__
    module_name = type(y).__module__
    if (
        hasattr(y, "__array__")
        or type_name == "ndarray"
        or "pandas" in module_name
        or "polars" in module_name
        or "pyarrow" in module_name
        or hasattr(y, "__arrow_c_array__")
        or hasattr(y, "to_numpy")
        or (hasattr(y, "to_pylist") and callable(y.to_pylist) and not isinstance(y, (list, tuple)))
    ):
        if _np is not None:
            if hasattr(y, "to_numpy"):
                try:
                    arr = y.to_numpy(zero_copy_only=False)
                except TypeError:
                    arr = y.to_numpy()
            elif hasattr(y, "to_pylist") and callable(y.to_pylist):
                arr = _np.asarray(y.to_pylist())
            else:
                arr = _np.asarray(y)
            arr = _np.ascontiguousarray(arr, dtype=_np.float64)
            if arr.ndim == 1:
                return True, arr, False
            if arr.ndim == 2:
                return True, arr, True
            raise ValueError(
                f"Target dimension ({arr.ndim}D) is not supported. Must be 1D or 2D (・`ω´・)"
            )

    if isinstance(y, (list, tuple)):
        if len(y) == 0:
            raise ValueError("Target y cannot be empty (´-ω-`)")
        is_2d = isinstance(y[0], (list, tuple))
        if _np is not None:
            try:
                arr = _np.ascontiguousarray(y, dtype=_np.float64)
                if arr.ndim == 1:
                    return True, arr, False
                if arr.ndim == 2:
                    return True, arr, True
                raise ValueError("Target y must be 1D or 2D ( >_< )")
            except ValueError as e:
                if "Target y" in str(e):
                    raise
            except Exception:
                pass
        if is_2d:
            return False, [[float(v) for v in row] for row in y], True
        return False, [float(v) for v in y], False

    raise TypeError(
        f"Target format ({type(y)}) is not supported. Please use List, NumPy, Pandas, Polars, or PyArrow (・`ω´・)"
    )


def process_sample_weight(sample_weight: Any) -> Tuple[bool, Any]:
    """
    Process optional sample_weight for Zero-Copy Buffer Protocol or Python fallback (＾▽＾)
    Returns `(is_buffer, processed_data)`.
    """
    if sample_weight is None:
        return True, None

    if _np is not None and type(sample_weight) is _np.ndarray:
        arr = _np.ascontiguousarray(sample_weight, dtype=_np.float64)
        if arr.ndim != 1:
            raise ValueError(
                f"sample_weight must be a 1D array (n_samples,), got {arr.ndim}D ( >_< )"
            )
        return True, arr

    if not isinstance(sample_weight, (list, tuple)):
        res_1d = _try_1d_sequence(sample_weight)
        if res_1d is not None:
            return res_1d

    if isinstance(sample_weight, (list, tuple)):
        if len(sample_weight) > 0 and isinstance(sample_weight[0], (list, tuple)):
            raise ValueError("sample_weight must be a 1D array ( >_< )")
        if _np is not None:
            try:
                arr = _np.ascontiguousarray(sample_weight, dtype=_np.float64)
                if arr.ndim != 1:
                    raise ValueError(
                        f"sample_weight must be a 1D array (n_samples,), got {arr.ndim}D ( >_< )"
                    )
                return True, arr
            except ValueError as e:
                if "sample_weight" in str(e):
                    raise
            except Exception:
                pass
        return False, [float(v) for v in sample_weight]

    raise TypeError(
        f"sample_weight format ({type(sample_weight)}) is not supported. Please use 1D List, NumPy, Pandas, Polars, or PyArrow (・`ω´・)"
    )
