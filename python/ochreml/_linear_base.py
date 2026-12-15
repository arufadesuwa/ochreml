"""
OchreML Core Linear Estimators (OLS, Ridge, RidgeClassifier, RidgeCV) (＾▽＾)
Extracted from __init__.py to enable minimal-startup PEP 562 lazy imports.
"""

from typing import Any, Optional

from ._ochreml import (
    LinearRegression as _RustLinearRegression,
    Ridge as _RustRidge,
    RidgeCV as _RustRidgeCV,
    RidgeClassifier as _RustRidgeClassifier,
)
from ._utils import (
    attach_feature_names,
    extract_sparse_csr,
    is_sparse_matrix,
    process_features,
    process_sample_weight,
    process_target,
    process_target_multi,
    read_dit_stripped,
    record_feature_names,
    save_dit_with_metadata,
    to_feature_matrix,
    to_target_vector,
    validate_feature_names,
)


def _get_default_device() -> str:
    from . import get_default_device

    return get_default_device()


def _validate_dit_path(path: str) -> str:
    from . import _validate_dit_path as _pkg_validate

    return _pkg_validate(path)


def _fast_linear_predict_1d(X_data: Any, w: Any, b: float) -> Any:
    """L1/L2-tiled GEMV + in-place bias addition without OpenBLAS/Rayon thread-pool collision (＾▽＾)."""
    import numpy as np

    n = X_data.shape[0]
    step = 4096
    if n <= step:
        out = np.dot(X_data, w)
        if b != 0.0:
            out += b
        return out
    out = np.empty(n, dtype=np.float64)
    for i in range(0, n, step):
        sl = out[i : i + step]
        np.dot(X_data[i : i + step], w, out=sl)
        if b != 0.0:
            sl += b
    return out


def _fast_linear_predict_2d(X_data: Any, w_t: Any, b: Any) -> Any:
    """L1/L2-tiled GEMM + in-place bias addition without OpenBLAS/Rayon thread-pool collision (＾▽＾)."""
    import numpy as np

    n = X_data.shape[0]
    step = 2048
    if n <= step:
        out = np.dot(X_data, w_t)
        out += b
        return out
    out = np.empty((n, w_t.shape[1]), dtype=np.float64)
    for i in range(0, n, step):
        sl = out[i : i + step]
        np.dot(X_data[i : i + step], w_t, out=sl)
        sl += b
    return out


class _BaseLinearEstimator:
    """Shared Python wrapper infrastructure for linear regression estimators (＾▽＾)."""

    _rust_cls: Any = None

    def _sync_cache(self) -> None:
        try:
            import numpy as np

            if self._model.is_multi_target_:
                if self._model.coef_multi_ is not None:
                    self._coef_arr = np.asarray(self._model.coef_multi_, dtype=np.float64)
                    self._coef_arr_t = np.ascontiguousarray(self._coef_arr.T)
                else:
                    self._coef_arr = None
                    self._coef_arr_t = None
                if self._model.intercept_multi_ is not None:
                    self._intercept_val = np.asarray(self._model.intercept_multi_, dtype=np.float64)
                else:
                    self._intercept_val = np.zeros(self._model.n_targets_, dtype=np.float64)
            else:
                if self._model.coef_ is not None:
                    self._coef_arr = np.asarray(self._model.coef_, dtype=np.float64)
                else:
                    self._coef_arr = None
                self._coef_arr_t = None
                self._intercept_val = float(self._model.intercept_ or 0.0)
        except Exception:
            self._coef_arr = None
            self._coef_arr_t = None
            if self._model.is_multi_target_:
                self._intercept_val = self._model.intercept_multi_
            else:
                self._intercept_val = float(self._model.intercept_ or 0.0)

    def fit(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> Any:
        """
        Fit linear model with optional sample_weight, sparse CSR/CSC, and multi-output target support (*≧ω≦*)
        """
        if is_sparse_matrix(X) and hasattr(self._model, "fit_sparse"):
            record_feature_names(self, X)
            data, indices, indptr, n_rows, n_cols = extract_sparse_csr(X)
            _, y_data = process_target(y)
            _, sw_data = process_sample_weight(sample_weight)
            self._model.fit_sparse(data, indices, indptr, n_rows, n_cols, y_data, sw_data)
            self._sync_cache()
            return self

        is_buf_x, X_data = process_features(X, estimator=self, reset=True)
        is_buf_y, y_data, is_2d = process_target_multi(y)
        is_buf_sw, sw_data = process_sample_weight(sample_weight)

        if is_buf_x and is_buf_y and is_buf_sw:
            self._model.fit_buffer(X_data, y_data, sw_data)
        else:
            X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
            sw_list = sw_data.tolist() if (is_buf_sw and sw_data is not None) else sw_data
            if is_2d:
                y_mat = y_data.tolist() if is_buf_y else y_data
                self._model.fit_multi(X_mat, y_mat, sw_list)
            else:
                y_vec = y_data.tolist() if is_buf_y else y_data
                self._model.fit(X_mat, y_vec, sw_list)

        self._sync_cache()
        return self

    def predict(self, X: Any) -> Any:
        """
        Predict using the linear model (＾▽＾)
        """
        if is_sparse_matrix(X) and hasattr(self._model, "predict_sparse"):
            data, indices, indptr, n_rows, n_cols = extract_sparse_csr(X)
            preds = self._model.predict_sparse(data, indices, indptr, n_rows, n_cols)
            try:
                import numpy as np

                return np.asarray(preds, dtype=np.float64)
            except ImportError:
                return preds

        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        if is_buf_x:
            try:
                import numpy as np

                if self._coef_arr is not None:
                    if self._model.is_multi_target_:
                        if X_data.shape[1] != self._coef_arr.shape[1]:
                            raise ValueError(
                                f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._coef_arr.shape[1]}) (・`ω´・)"
                            )
                        w_t = getattr(self, "_coef_arr_t", None)
                        if w_t is None:
                            w_t = np.ascontiguousarray(self._coef_arr.T)
                        return _fast_linear_predict_2d(X_data, w_t, self._intercept_val)
                    else:
                        if X_data.shape[1] != self._coef_arr.shape[0]:
                            raise ValueError(
                                f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._coef_arr.shape[0]}) (・`ω´・)"
                            )
                        return _fast_linear_predict_1d(X_data, self._coef_arr, self._intercept_val)
            except ValueError:
                raise
            except Exception:
                pass
            if self._model.is_multi_target_:
                X_mat = X_data.tolist()
                preds = self._model.predict_multi(X_mat)
            else:
                preds = self._model.predict_buffer(X_data)
        else:
            if self._model.is_multi_target_:
                preds = self._model.predict_multi(X_data)
            else:
                preds = self._model.predict(X_data)
        try:
            import numpy as np

            return np.asarray(preds)
        except ImportError:
            return preds

    def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
        """
        Return the coefficient of determination R^2 of the prediction (*^▽^*)
        Supports single-output, multi-output (uniform_average), and sample_weight.
        """
        try:
            import numpy as np

            preds = self.predict(X)
            _, y_data, _ = process_target_multi(y)
            y_arr = np.asarray(y_data, dtype=np.float64)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 1)
            if preds.ndim == 1:
                preds = preds.reshape(-1, 1)
            if y_arr.shape != preds.shape:
                raise ValueError(
                    f"Target shape {y_arr.shape} does not match prediction shape {preds.shape} ( >_< )"
                )

            if sample_weight is not None:
                _, sw_data = process_sample_weight(sample_weight)
                sw = np.asarray(sw_data, dtype=np.float64).ravel()
                if sw.shape[0] != y_arr.shape[0]:
                    raise ValueError(
                        f"Sample weight length ({sw.shape[0]}) must match test sample count ({y_arr.shape[0]}) ( >_< )"
                    )
                if np.any(sw < 0.0) or np.any(np.isnan(sw)):
                    raise ValueError("Sample weights must be non-negative valid numbers (・`ω´・)")
                sw_sum = np.sum(sw)
                if sw_sum <= 0.0:
                    raise ValueError("Sum of sample weights must be strictly positive (´；ω；`)")
                sw_col = sw[:, None]
                y_mean = np.sum(sw_col * y_arr, axis=0) / sw_sum
                u = np.sum(sw_col * ((y_arr - preds) ** 2), axis=0)
                v = np.sum(sw_col * ((y_arr - y_mean) ** 2), axis=0)
            else:
                y_mean = np.mean(y_arr, axis=0)
                u = np.sum((y_arr - preds) ** 2, axis=0)
                v = np.sum((y_arr - y_mean) ** 2, axis=0)

            r2_cols = np.where(v <= 1e-12, np.where(u <= 1e-12, 1.0, 0.0), 1.0 - u / v)
            return float(np.mean(r2_cols))
        except ValueError:
            raise
        except Exception:
            is_buf_x, X_data = process_features(X)
            is_buf_y, y_data, is_2d = process_target_multi(y)
            is_buf_sw, sw_data = process_sample_weight(sample_weight)
            if is_buf_x and is_buf_y and is_buf_sw:
                return self._model.score_buffer(X_data, y_data, sw_data)
            X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
            sw_list = sw_data.tolist() if (is_buf_sw and sw_data is not None) else sw_data
            if is_2d:
                y_mat = y_data.tolist() if is_buf_y else y_data
                return self._model.score_multi(X_mat, y_mat, sw_list)
            y_vec = y_data.tolist() if is_buf_y else y_data
            return self._model.score(X_mat, y_vec, sw_list)

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self._model.to_bytes(), self)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> Any:
        target_dev = device or _get_default_device()
        raw, feature_names = read_dit_stripped(_validate_dit_path(path))
        rust_model = cls._rust_cls.from_bytes(raw, target_dev)
        return attach_feature_names(cls._from_rust(rust_model, target_dev), feature_names)

    def to(self, device: str) -> Any:
        self._model.set_device(device)
        self.device = self._model.device_ or device
        return self

    def __getstate__(self) -> bytes:
        return self._model.to_bytes()

    @property
    def coef_(self) -> Optional[Any]:
        if self._coef_arr is not None:
            return self._coef_arr
        if self._model.is_multi_target_:
            return self._model.coef_multi_
        return self._model.coef_

    @property
    def intercept_(self) -> Optional[Any]:
        if self._model.is_multi_target_:
            if self._coef_arr is not None:
                return self._intercept_val
            return self._model.intercept_multi_
        return self._model.intercept_

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_


class LinearRegression(_BaseLinearEstimator):
    """
    Ordinary Least Squares (OLS) Linear Regression model (＾▽＾)

    Solves linear regression using the Normal Equation: (X^T * X)^(-1) * X^T * y
    equipped with automated Cholesky decomposition, Tikhonov regularization,
    and Zero-Copy Buffer Protocol acceleration (*≧ω≦*).
    """

    _rust_cls = _RustLinearRegression

    def __init__(self, fit_intercept: bool = True, device: Optional[str] = None):
        self.fit_intercept = fit_intercept
        self.device = device or _get_default_device()
        self._model = _RustLinearRegression(
            fit_intercept=fit_intercept,
            device=self.device,
        )
        self._coef_arr: Optional[Any] = None
        self._intercept_val: Any = 0.0

    @classmethod
    def _from_rust(cls, rust_model: _RustLinearRegression, device: str) -> "LinearRegression":
        inst = cls.__new__(cls)
        inst._model = rust_model
        inst.fit_intercept = rust_model.fit_intercept
        inst.device = rust_model.device_ or device
        inst._coef_arr = None
        inst._intercept_val = 0.0
        inst._sync_cache()
        return inst

    def __setstate__(self, state: bytes) -> None:
        target_dev = _get_default_device()
        self._model = _RustLinearRegression.from_bytes(state, target_dev)
        self.fit_intercept = self._model.fit_intercept
        self.device = self._model.device_ or target_dev
        self._coef_arr = None
        self._intercept_val = 0.0
        self._classes_arr = None
        self._sync_cache()

    def __repr__(self) -> str:
        return f"LinearRegression(fit_intercept={self.fit_intercept}, device='{self.device}') (＾▽＾)"


class Ridge(_BaseLinearEstimator):
    """
    Linear least squares with L2 (Tikhonov) regularization (*≧ω≦*)
    """

    _rust_cls = _RustRidge

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        device: Optional[str] = None,
    ):
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.device = device or _get_default_device()
        self._model = _RustRidge(
            alpha=self.alpha,
            fit_intercept=fit_intercept,
            device=self.device,
        )
        self._coef_arr: Optional[Any] = None
        self._intercept_val: Any = 0.0

    @classmethod
    def _from_rust(cls, rust_model: _RustRidge, device: str) -> "Ridge":
        inst = cls.__new__(cls)
        inst._model = rust_model
        inst.alpha = rust_model.alpha
        inst.fit_intercept = rust_model.fit_intercept
        inst.device = rust_model.device_ or device
        inst._coef_arr = None
        inst._intercept_val = 0.0
        inst._sync_cache()
        return inst

    def __setstate__(self, state: bytes) -> None:
        target_dev = _get_default_device()
        self._model = _RustRidge.from_bytes(state, target_dev)
        self.alpha = self._model.alpha
        self.fit_intercept = self._model.fit_intercept
        self.device = self._model.device_ or target_dev
        self._coef_arr = None
        self._intercept_val = 0.0
        self._classes_arr = None
        self._sync_cache()

    def __repr__(self) -> str:
        return (
            f"Ridge(alpha={self.alpha}, fit_intercept={self.fit_intercept}, "
            f"device='{self.device}') (*≧ω≦*)"
        )


class RidgeClassifier:
    """
    Classifier using Ridge regression (o´∀｀o)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        device: Optional[str] = None,
    ):
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.device = device or _get_default_device()
        self._model = _RustRidgeClassifier(
            alpha=self.alpha,
            fit_intercept=fit_intercept,
            device=self.device,
        )
        self._coef_arr: Optional[Any] = None
        self._coef_arr_t: Optional[Any] = None
        self._intercept_val: Any = 0.0
        self._classes_arr: Optional[Any] = None

    def _sync_cache(self) -> None:
        try:
            import numpy as np

            self._classes_arr = (
                np.asarray(self._model.classes_, dtype=np.float64)
                if self._model.classes_
                else None
            )
            if self._model.is_multiclass_:
                if self._model.coef_multi_ is not None:
                    self._coef_arr = np.asarray(self._model.coef_multi_, dtype=np.float64)
                    self._coef_arr_t = np.ascontiguousarray(self._coef_arr.T)
                else:
                    self._coef_arr = None
                    self._coef_arr_t = None
                if self._model.intercept_multi_ is not None:
                    self._intercept_val = np.asarray(self._model.intercept_multi_, dtype=np.float64)
                else:
                    self._intercept_val = np.zeros(len(self._model.classes_), dtype=np.float64)
            else:
                if self._model.coef_ is not None:
                    self._coef_arr = np.asarray(self._model.coef_, dtype=np.float64)
                else:
                    self._coef_arr = None
                self._coef_arr_t = None
                self._intercept_val = float(self._model.intercept_ or 0.0)
        except Exception:
            self._coef_arr = None
            self._coef_arr_t = None
            self._classes_arr = None
            if self._model.is_multiclass_:
                self._intercept_val = self._model.intercept_multi_
            else:
                self._intercept_val = float(self._model.intercept_ or 0.0)

    @classmethod
    def _from_rust(cls, rust_model: _RustRidgeClassifier, device: str) -> "RidgeClassifier":
        inst = cls.__new__(cls)
        inst._model = rust_model
        inst.alpha = rust_model.alpha
        inst.fit_intercept = rust_model.fit_intercept
        inst.device = rust_model.device_ or device
        inst._coef_arr = None
        inst._coef_arr_t = None
        inst._intercept_val = 0.0
        inst._classes_arr = None
        inst._sync_cache()
        return inst

    def fit(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> "RidgeClassifier":
        """Fit Ridge classifier model with dense or sparse CSR/CSC input (＾▽＾)."""
        if is_sparse_matrix(X):
            record_feature_names(self, X)
            data, indices, indptr, n_rows, n_cols = extract_sparse_csr(X)
            _, y_data = process_target(y)
            _, sw_data = process_sample_weight(sample_weight)
            self._model.fit_sparse(data, indices, indptr, n_rows, n_cols, y_data, sw_data)
            self._sync_cache()
            return self

        is_buf_x, X_data = process_features(X, estimator=self, reset=True)
        is_buf_y, y_data = process_target(y)
        is_buf_sw, sw_data = process_sample_weight(sample_weight)

        if is_buf_x and is_buf_y and is_buf_sw:
            self._model.fit_buffer(X_data, y_data, sw_data)
        else:
            X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
            y_vec = to_target_vector(y_data) if is_buf_y else y_data
            sw_list = sw_data.tolist() if (is_buf_sw and sw_data is not None) else sw_data
            self._model.fit(X_mat, y_vec, sw_list)

        self._sync_cache()
        return self

    def decision_function(self, X: Any) -> Any:
        """Predict confidence scores for samples (o´∀｀o)."""
        if is_sparse_matrix(X):
            data, indices, indptr, n_rows, n_cols = extract_sparse_csr(X)
            if self._model.is_multiclass_:
                scores = self._model.decision_function_multi_sparse(data, indices, indptr, n_rows, n_cols)
            else:
                scores = self._model.decision_function_sparse(data, indices, indptr, n_rows, n_cols)
            try:
                import numpy as np

                return np.asarray(scores, dtype=np.float64)
            except ImportError:
                return scores

        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        if is_buf_x:
            try:
                import numpy as np

                if self._coef_arr is not None:
                    if self._model.is_multiclass_:
                        if X_data.shape[1] != self._coef_arr.shape[1]:
                            raise ValueError(
                                f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._coef_arr.shape[1]}) (・`ω´・)"
                            )
                        w_t = getattr(self, "_coef_arr_t", None)
                        if w_t is None:
                            w_t = np.ascontiguousarray(self._coef_arr.T)
                        return _fast_linear_predict_2d(X_data, w_t, self._intercept_val)
                    else:
                        if X_data.shape[1] != self._coef_arr.shape[0]:
                            raise ValueError(
                                f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._coef_arr.shape[0]}) (・`ω´・)"
                            )
                        return _fast_linear_predict_1d(X_data, self._coef_arr, self._intercept_val)
            except ValueError:
                raise
            except Exception:
                pass
            if self._model.is_multiclass_:
                scores = self._model.decision_function_multi_buffer(X_data)
            else:
                scores = self._model.decision_function_buffer(X_data)
        else:
            if self._model.is_multiclass_:
                scores = self._model.decision_function_multi(X_data)
            else:
                scores = self._model.decision_function(X_data)
        try:
            import numpy as np

            return np.asarray(scores)
        except ImportError:
            return scores

    def predict(self, X: Any) -> Any:
        """Predict class labels for samples in X (＾▽＾)."""
        if is_sparse_matrix(X):
            data, indices, indptr, n_rows, n_cols = extract_sparse_csr(X)
            preds = self._model.predict_sparse(data, indices, indptr, n_rows, n_cols)
            try:
                import numpy as np

                return np.asarray(preds, dtype=np.float64)
            except ImportError:
                return preds

        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        if is_buf_x:
            try:
                import numpy as np

                if self._classes_arr is not None:
                    if len(self._classes_arr) == 1:
                        if X_data.shape[1] != self._model.n_features_in_:
                            raise ValueError(
                                f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._model.n_features_in_}) (・`ω´・)"
                            )
                        return np.full(X_data.shape[0], self._classes_arr[0], dtype=np.float64)
                    if self._coef_arr is not None:
                        if self._model.is_multiclass_:
                            if X_data.shape[1] != self._coef_arr.shape[1]:
                                raise ValueError(
                                    f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._coef_arr.shape[1]}) (・`ω´・)"
                                )
                            w_t = getattr(self, "_coef_arr_t", None)
                            if w_t is None:
                                w_t = np.ascontiguousarray(self._coef_arr.T)
                            n = X_data.shape[0]
                            step = 2048
                            if n <= step:
                                scores = np.dot(X_data, w_t)
                                scores += self._intercept_val
                                return self._classes_arr[np.argmax(scores, axis=1)]
                            out = np.empty(n, dtype=self._classes_arr.dtype)
                            buf = np.empty((step, w_t.shape[1]), dtype=np.float64)
                            for i in range(0, n, step):
                                end = min(i + step, n)
                                sl = buf[: end - i]
                                np.dot(X_data[i:end], w_t, out=sl)
                                sl += self._intercept_val
                                out[i:end] = self._classes_arr[np.argmax(sl, axis=1)]
                            return out
                        else:
                            if X_data.shape[1] != self._coef_arr.shape[0]:
                                raise ValueError(
                                    f"Number of features in test data ({X_data.shape[1]}) does not match model ({self._coef_arr.shape[0]}) (・`ω´・)"
                                )
                            scores = _fast_linear_predict_1d(
                                X_data, self._coef_arr, self._intercept_val
                            )
                            return np.where(scores > 0.0, self._classes_arr[1], self._classes_arr[0])
            except ValueError:
                raise
            except Exception:
                pass
            preds = self._model.predict_buffer(X_data)
        else:
            preds = self._model.predict(X_data)
        try:
            import numpy as np

            return np.asarray(preds)
        except ImportError:
            return preds

    def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
        """Return the mean accuracy on the given test data and labels (*^▽^*)."""
        if is_sparse_matrix(X):
            preds = self.predict(X)
            _, y_data = process_target(y)
            _, sw_data = process_sample_weight(sample_weight)
            import numpy as np

            y_arr = np.asarray(y_data, dtype=np.float64)
            correct = (np.abs(np.asarray(preds, dtype=np.float64) - y_arr) < 1e-9).astype(np.float64)
            if sw_data is not None:
                sw = np.asarray(sw_data, dtype=np.float64)
                return float(np.sum(correct * sw) / np.sum(sw))
            return float(np.mean(correct))

        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        is_buf_y, y_data = process_target(y)
        is_buf_sw, sw_data = process_sample_weight(sample_weight)
        if is_buf_x and is_buf_y and is_buf_sw:
            return self._model.score_buffer(X_data, y_data, sw_data)
        X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
        y_vec = to_target_vector(y_data) if is_buf_y else y_data
        sw_list = sw_data.tolist() if (is_buf_sw and sw_data is not None) else sw_data
        return self._model.score(X_mat, y_vec, sw_list)

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self._model.to_bytes(), self)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "RidgeClassifier":
        target_dev = device or _get_default_device()
        raw, feature_names = read_dit_stripped(_validate_dit_path(path))
        rust_model = _RustRidgeClassifier.from_bytes(raw, target_dev)
        return attach_feature_names(cls._from_rust(rust_model, target_dev), feature_names)

    def to(self, device: str) -> "RidgeClassifier":
        self._model.set_device(device)
        self.device = self._model.device_ or device
        return self

    def __getstate__(self) -> bytes:
        return self._model.to_bytes()

    def __setstate__(self, state: bytes) -> None:
        target_dev = _get_default_device()
        self._model = _RustRidgeClassifier.from_bytes(state, target_dev)
        self.alpha = self._model.alpha
        self.fit_intercept = self._model.fit_intercept
        self.device = self._model.device_ or target_dev
        self._coef_arr = None
        self._intercept_val = 0.0
        self._classes_arr = None
        self._sync_cache()

    @property
    def classes_(self) -> Any:
        try:
            import numpy as np

            return np.asarray(self._model.classes_, dtype=np.float64)
        except ImportError:
            return self._model.classes_

    @property
    def coef_(self) -> Optional[Any]:
        if self._coef_arr is not None:
            return self._coef_arr
        if self._model.is_multiclass_:
            return self._model.coef_multi_
        return self._model.coef_

    @property
    def intercept_(self) -> Optional[Any]:
        if self._model.is_multiclass_:
            if self._coef_arr is not None:
                return self._intercept_val
            return self._model.intercept_multi_
        return self._model.intercept_

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_

    def __repr__(self) -> str:
        return (
            f"RidgeClassifier(alpha={self.alpha}, fit_intercept={self.fit_intercept}, "
            f"device='{self.device}') (o´∀｀o)"
        )


class RidgeCV(_BaseLinearEstimator):
    """
    Ridge regression with built-in cross-validation (*^▽^*)
    """

    _rust_cls = _RustRidgeCV

    def __init__(
        self,
        alphas: Any = (0.1, 1.0, 10.0),
        fit_intercept: bool = True,
        cv: Optional[int] = None,
        device: Optional[str] = None,
    ):
        try:
            alpha_list = [float(a) for a in alphas]
        except TypeError:
            alpha_list = [float(alphas)]
        self.alphas = tuple(alpha_list)
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.device = device or _get_default_device()
        self._model = _RustRidgeCV(
            alphas=alpha_list,
            fit_intercept=fit_intercept,
            cv=cv,
            device=self.device,
        )
        self._coef_arr: Optional[Any] = None
        self._intercept_val: Any = 0.0

    @classmethod
    def _from_rust(cls, rust_model: _RustRidgeCV, device: str) -> "RidgeCV":
        inst = cls.__new__(cls)
        inst._model = rust_model
        inst.alphas = tuple(rust_model.alphas)
        inst.fit_intercept = rust_model.fit_intercept
        inst.cv = rust_model.cv
        inst.device = rust_model.device_ or device
        inst._coef_arr = None
        inst._intercept_val = 0.0
        inst._sync_cache()
        return inst

    def __setstate__(self, state: bytes) -> None:
        target_dev = _get_default_device()
        self._model = _RustRidgeCV.from_bytes(state, target_dev)
        self.alphas = tuple(self._model.alphas)
        self.fit_intercept = self._model.fit_intercept
        self.cv = self._model.cv
        self.device = self._model.device_ or target_dev
        self._coef_arr = None
        self._intercept_val = 0.0
        self._classes_arr = None
        self._sync_cache()

    @property
    def alpha_(self) -> Optional[float]:
        return self._model.alpha_

    @property
    def best_score_(self) -> Optional[float]:
        return self._model.best_score_

    def __repr__(self) -> str:
        return (
            f"RidgeCV(alphas={self.alphas}, fit_intercept={self.fit_intercept}, "
            f"cv={self.cv}, device='{self.device}') (*^▽^*)"
        )
