"""
OchreML Decision Tree Submodule (＾▽＾)
Provides Scikit-Learn-compatible DecisionTreeClassifier and DecisionTreeRegressor
backed by Rayon-parallel Rust (*≧ω≦*).
"""

from typing import Any, List, Optional

from ._ochreml import (
    DecisionTreeClassifier as _RustDecisionTreeClassifier,
    DecisionTreeRegressor as _RustDecisionTreeRegressor,
)
from ._utils import (
    attach_feature_names,
    process_features,
    process_target,
    read_dit_stripped,
    save_dit_with_metadata,
    to_feature_matrix,
    to_target_vector,
)


def _get_default_device() -> str:
    from . import get_default_device

    return get_default_device()


def _validate_dit_path(path: str) -> str:
    from . import _validate_dit_path as _pkg_validate

    return _pkg_validate(path)


class DecisionTreeClassifier:
    """
    Decision Tree Classifier model (*≧ω≦*)

    Builds a classification tree using Gini Impurity or Entropy criteria,
    equipped with Zero-Copy Buffer Protocol and Rayon parallelization.
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        device: Optional[str] = None,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.device = device or _get_default_device()
        self._model = _RustDecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            device=self.device,
        )

    @classmethod
    def _from_rust(
        cls, rust_model: _RustDecisionTreeClassifier, device: str
    ) -> "DecisionTreeClassifier":
        inst = cls.__new__(cls)
        inst._model = rust_model
        inst.criterion = rust_model.criterion
        inst.max_depth = rust_model.max_depth
        inst.min_samples_split = rust_model.min_samples_split
        inst.min_samples_leaf = rust_model.min_samples_leaf
        inst.device = rust_model.device_ or device
        return inst

    def fit(self, X: Any, y: Any) -> "DecisionTreeClassifier":
        """Build a decision tree classifier from the training set (X, y) (o´∀｀o)."""
        is_buf_x, X_data = process_features(X, estimator=self, reset=True)
        is_buf_y, y_data = process_target(y)
        if is_buf_x and is_buf_y:
            self._model.fit_buffer(X_data, y_data)
        else:
            X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
            y_vec = to_target_vector(y_data) if is_buf_y else y_data
            self._model.fit(X_mat, y_vec)
        return self

    def predict(self, X: Any) -> Any:
        """Predict class value for X (＾▽＾)."""
        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        if is_buf_x:
            preds = self._model.predict_buffer(X_data)
        else:
            preds = self._model.predict(X_data)
        try:
            import numpy as np

            return np.asarray(preds)
        except ImportError:
            return preds

    def score(self, X: Any, y: Any) -> float:
        """Return the mean accuracy on the given test data and labels (*^▽^*)."""
        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        is_buf_y, y_data = process_target(y)
        if is_buf_x and is_buf_y:
            return self._model.score_buffer(X_data, y_data)
        X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
        y_vec = to_target_vector(y_data) if is_buf_y else y_data
        return self._model.score(X_mat, y_vec)

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self._model.to_bytes(), self)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "DecisionTreeClassifier":
        target_dev = device or _get_default_device()
        raw, feature_names = read_dit_stripped(_validate_dit_path(path))
        rust_model = _RustDecisionTreeClassifier.from_bytes(raw, target_dev)
        return attach_feature_names(cls._from_rust(rust_model, target_dev), feature_names)

    def to(self, device: str) -> "DecisionTreeClassifier":
        self._model.set_device(device)
        self.device = self._model.device_ or device
        return self

    def __getstate__(self) -> bytes:
        return self._model.to_bytes()

    def __setstate__(self, state: bytes) -> None:
        target_dev = _get_default_device()
        self._model = _RustDecisionTreeClassifier.from_bytes(state, target_dev)
        self.criterion = self._model.criterion
        self.max_depth = self._model.max_depth
        self.min_samples_split = self._model.min_samples_split
        self.min_samples_leaf = self._model.min_samples_leaf
        self.device = self._model.device_ or target_dev

    @property
    def classes_(self) -> List[float]:
        return self._model.classes_

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_

    def __repr__(self) -> str:
        return (
            f"DecisionTreeClassifier(criterion='{self.criterion}', "
            f"max_depth={self.max_depth}, device='{self.device}') (*≧ω≦*)"
        )


class DecisionTreeRegressor:
    """
    Decision Tree Regressor model (o´∀｀o)

    Builds a non-linear regression tree by minimizing Mean Squared Error (MSE),
    equipped with Zero-Copy Buffer Protocol and Rayon parallelization.
    """

    def __init__(
        self,
        criterion: str = "squared_error",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        device: Optional[str] = None,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.device = device or _get_default_device()
        self._model = _RustDecisionTreeRegressor(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            device=self.device,
        )

    @classmethod
    def _from_rust(
        cls, rust_model: _RustDecisionTreeRegressor, device: str
    ) -> "DecisionTreeRegressor":
        inst = cls.__new__(cls)
        inst._model = rust_model
        inst.criterion = rust_model.criterion
        inst.max_depth = rust_model.max_depth
        inst.min_samples_split = rust_model.min_samples_split
        inst.min_samples_leaf = rust_model.min_samples_leaf
        inst.device = rust_model.device_ or device
        return inst

    def fit(self, X: Any, y: Any) -> "DecisionTreeRegressor":
        """Build a decision tree regressor from the training set (X, y) (*≧ω≦*)."""
        is_buf_x, X_data = process_features(X, estimator=self, reset=True)
        is_buf_y, y_data = process_target(y)
        if is_buf_x and is_buf_y:
            self._model.fit_buffer(X_data, y_data)
        else:
            X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
            y_vec = to_target_vector(y_data) if is_buf_y else y_data
            self._model.fit(X_mat, y_vec)
        return self

    def predict(self, X: Any) -> Any:
        """Predict continuous target values for X (＾▽＾)."""
        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        if is_buf_x:
            preds = self._model.predict_buffer(X_data)
        else:
            preds = self._model.predict(X_data)
        try:
            import numpy as np

            return np.asarray(preds)
        except ImportError:
            return preds

    def score(self, X: Any, y: Any) -> float:
        """Return the coefficient of determination R^2 of the prediction (*^▽^*)."""
        is_buf_x, X_data = process_features(X, estimator=self, reset=False)
        is_buf_y, y_data = process_target(y)
        if is_buf_x and is_buf_y:
            return self._model.score_buffer(X_data, y_data)
        X_mat = to_feature_matrix(X_data) if is_buf_x else X_data
        y_vec = to_target_vector(y_data) if is_buf_y else y_data
        return self._model.score(X_mat, y_vec)

    def save(self, path: str) -> None:
        save_dit_with_metadata(_validate_dit_path(path), self._model.to_bytes(), self)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "DecisionTreeRegressor":
        target_dev = device or _get_default_device()
        raw, feature_names = read_dit_stripped(_validate_dit_path(path))
        rust_model = _RustDecisionTreeRegressor.from_bytes(raw, target_dev)
        return attach_feature_names(cls._from_rust(rust_model, target_dev), feature_names)

    def to(self, device: str) -> "DecisionTreeRegressor":
        self._model.set_device(device)
        self.device = self._model.device_ or device
        return self

    def __getstate__(self) -> bytes:
        return self._model.to_bytes()

    def __setstate__(self, state: bytes) -> None:
        target_dev = _get_default_device()
        self._model = _RustDecisionTreeRegressor.from_bytes(state, target_dev)
        self.criterion = self._model.criterion
        self.max_depth = self._model.max_depth
        self.min_samples_split = self._model.min_samples_split
        self.min_samples_leaf = self._model.min_samples_leaf
        self.device = self._model.device_ or target_dev

    @property
    def n_features_in_(self) -> Optional[int]:
        return self._model.n_features_in_

    @property
    def device_(self) -> Optional[str]:
        return self._model.device_

    def __repr__(self) -> str:
        return (
            f"DecisionTreeRegressor(criterion='{self.criterion}', "
            f"max_depth={self.max_depth}, device='{self.device}') (o´∀｀o)"
        )


__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor"]
