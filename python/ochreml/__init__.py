"""
OchreML: Classical Machine Learning & Deep Learning library in Rust with PyO3 bindings (＾▽＾)
Hardware accelerated for CPU, GPU, Multi-GPU, and TPU (*≧ω≦*)
Equipped with Zero-Copy Python Buffer Protocol, SIMD / Rayon solvers, and PEP 562 lazy imports (o´∀｀o)
"""

import importlib as _importlib
import os as _os
from typing import Any, Dict, List, Optional, Tuple

# Auto-discover Python-packaged libtpu.so (e.g., Google Colab / Kaggle TPU v6e-1) before loading _ochreml
if "TPU_LIBRARY_PATH" not in _os.environ and "PJRT_PLUGIN_LIBRARY_PATH" not in _os.environ:
    try:
        import libtpu as _libtpu  # type: ignore

        _tpu_lib = _libtpu.get_library_path()
        if _tpu_lib and _os.path.exists(_tpu_lib):
            _os.environ["TPU_LIBRARY_PATH"] = _tpu_lib
    except Exception:
        pass

__version__ = "1.0.1a10"

_DEFAULT_DEVICE: str = "auto"
_DIT_MAGIC = b"DIT\x01"

# Submodules exposed lazily via PEP 562 (never includes _ops, _cli, or _mcp)
_LAZY_SUBMODULES = frozenset(
    {
        "nn",
        "rl",
        "experimental",
        "linear_model",
        "tree",
        "preprocessing",
        "impute",
        "feature_extraction",
        "compose",
        "decomposition",
        "discriminant_analysis",
        "cluster",
        "cluster_advanced",
        "cross_decomposition",
        "glm",
        "manifold",
        "svm",
        "neighbors",
        "naive_bayes",
        "mixture",
        "ensemble",
        "kernel_ridge",
        "neural_network",
        "gaussian_process",
        "metrics",
        "model_selection",
        "feature_selection",
        "kernel_approximation",
        "pipeline",
        "multiclass",
        "multioutput",
    }
)

# Public classes and functions resolved lazily: attr_name -> (relative_module, attr_name)
_LAZY_IMPORTS: Dict[str, Tuple[str, str]] = {
    # Core linear & tree estimators
    "LinearRegression": ("._linear_base", "LinearRegression"),
    "Ridge": ("._linear_base", "Ridge"),
    "RidgeClassifier": ("._linear_base", "RidgeClassifier"),
    "RidgeCV": ("._linear_base", "RidgeCV"),
    "LogisticRegression": (".linear_model", "LogisticRegression"),
    "Lasso": (".linear_model", "Lasso"),
    "ElasticNet": (".linear_model", "ElasticNet"),
    "SGDClassifier": (".linear_model", "SGDClassifier"),
    "SGDRegressor": (".linear_model", "SGDRegressor"),
    "DecisionTreeClassifier": (".tree", "DecisionTreeClassifier"),
    "DecisionTreeRegressor": (".tree", "DecisionTreeRegressor"),
    # Preprocessing
    "StandardScaler": (".preprocessing", "StandardScaler"),
    "MinMaxScaler": (".preprocessing", "MinMaxScaler"),
    "MaxAbsScaler": (".preprocessing", "MaxAbsScaler"),
    "RobustScaler": (".preprocessing", "RobustScaler"),
    "Normalizer": (".preprocessing", "Normalizer"),
    "OneHotEncoder": (".preprocessing", "OneHotEncoder"),
    "OrdinalEncoder": (".preprocessing", "OrdinalEncoder"),
    "TargetEncoder": (".preprocessing", "TargetEncoder"),
    "LabelEncoder": (".preprocessing", "LabelEncoder"),
    "LabelBinarizer": (".preprocessing", "LabelBinarizer"),
    "MultiLabelBinarizer": (".preprocessing", "MultiLabelBinarizer"),
    "PowerTransformer": (".preprocessing", "PowerTransformer"),
    "QuantileTransformer": (".preprocessing", "QuantileTransformer"),
    "FunctionTransformer": (".preprocessing", "FunctionTransformer"),
    "KBinsDiscretizer": (".preprocessing", "KBinsDiscretizer"),
    "Binarizer": (".preprocessing", "Binarizer"),
    "PolynomialFeatures": (".preprocessing", "PolynomialFeatures"),
    "SplineTransformer": (".preprocessing", "SplineTransformer"),
    "KernelCenterer": (".preprocessing", "KernelCenterer"),
    # Impute
    "SimpleImputer": (".impute", "SimpleImputer"),
    "MissingIndicator": (".impute", "MissingIndicator"),
    "KNNImputer": (".impute", "KNNImputer"),
    "IterativeImputer": (".impute", "IterativeImputer"),
    # Feature extraction
    "DictVectorizer": (".feature_extraction", "DictVectorizer"),
    "FeatureHasher": (".feature_extraction", "FeatureHasher"),
    "CountVectorizer": (".feature_extraction.text", "CountVectorizer"),
    "TfidfTransformer": (".feature_extraction.text", "TfidfTransformer"),
    "TfidfVectorizer": (".feature_extraction.text", "TfidfVectorizer"),
    "HashingVectorizer": (".feature_extraction.text", "HashingVectorizer"),
    # Compose
    "ColumnTransformer": (".compose", "ColumnTransformer"),
    "TransformedTargetRegressor": (".compose", "TransformedTargetRegressor"),
    "make_column_transformer": (".compose", "make_column_transformer"),
    "make_column_selector": (".compose", "make_column_selector"),
    # Decomposition, discriminant, cluster, manifold, cross-decomposition
    "PCA": (".decomposition", "PCA"),
    "TruncatedSVD": (".decomposition", "TruncatedSVD"),
    "KernelPCA": (".decomposition", "KernelPCA"),
    "LinearDiscriminantAnalysis": (".discriminant_analysis", "LinearDiscriminantAnalysis"),
    "QuadraticDiscriminantAnalysis": (".discriminant_analysis", "QuadraticDiscriminantAnalysis"),
    "KMeans": (".cluster", "KMeans"),
    "MiniBatchKMeans": (".cluster", "MiniBatchKMeans"),
    "DBSCAN": (".cluster_advanced", "DBSCAN"),
    "OPTICS": (".cluster_advanced", "OPTICS"),
    "SpectralClustering": (".cluster_advanced", "SpectralClustering"),
    "AgglomerativeClustering": (".cluster_advanced", "AgglomerativeClustering"),
    "LocalOutlierFactor": (".cluster_advanced", "LocalOutlierFactor"),
    "NMF": (".cross_decomposition", "NMF"),
    "CCA": (".cross_decomposition", "CCA"),
    "PLSRegression": (".cross_decomposition", "PLSRegression"),
    "TSNE": (".manifold", "TSNE"),
    "MDS": (".manifold", "MDS"),
    # GLM & SVM
    "HuberRegressor": (".glm", "HuberRegressor"),
    "QuantileRegressor": (".glm", "QuantileRegressor"),
    "PoissonRegressor": (".glm", "PoissonRegressor"),
    "GammaRegressor": (".glm", "GammaRegressor"),
    "TweedieRegressor": (".glm", "TweedieRegressor"),
    "LinearSVC": (".svm", "LinearSVC"),
    "LinearSVR": (".svm", "LinearSVR"),
    "SVC": (".svm", "SVC"),
    "SVR": (".svm", "SVR"),
    "OneClassSVM": (".svm", "OneClassSVM"),
    # Neighbors, Naive Bayes, Mixture
    "KNeighborsClassifier": (".neighbors", "KNeighborsClassifier"),
    "KNeighborsRegressor": (".neighbors", "KNeighborsRegressor"),
    "RadiusNeighborsClassifier": (".neighbors", "RadiusNeighborsClassifier"),
    "RadiusNeighborsRegressor": (".neighbors", "RadiusNeighborsRegressor"),
    "GaussianNB": (".naive_bayes", "GaussianNB"),
    "MultinomialNB": (".naive_bayes", "MultinomialNB"),
    "BernoulliNB": (".naive_bayes", "BernoulliNB"),
    "ComplementNB": (".naive_bayes", "ComplementNB"),
    "GaussianMixture": (".mixture", "GaussianMixture"),
    # Ensemble
    "HistGradientBoostingClassifier": (".ensemble", "HistGradientBoostingClassifier"),
    "HistGradientBoostingRegressor": (".ensemble", "HistGradientBoostingRegressor"),
    "RandomForestClassifier": (".ensemble", "RandomForestClassifier"),
    "RandomForestRegressor": (".ensemble", "RandomForestRegressor"),
    "ExtraTreesClassifier": (".ensemble", "ExtraTreesClassifier"),
    "ExtraTreesRegressor": (".ensemble", "ExtraTreesRegressor"),
    "GradientBoostingClassifier": (".ensemble", "GradientBoostingClassifier"),
    "GradientBoostingRegressor": (".ensemble", "GradientBoostingRegressor"),
    "AdaBoostClassifier": (".ensemble", "AdaBoostClassifier"),
    "AdaBoostRegressor": (".ensemble", "AdaBoostRegressor"),
    "IsolationForest": (".ensemble", "IsolationForest"),
    "BaggingClassifier": (".ensemble", "BaggingClassifier"),
    "BaggingRegressor": (".ensemble", "BaggingRegressor"),
    "VotingClassifier": (".ensemble", "VotingClassifier"),
    "StackingClassifier": (".ensemble", "StackingClassifier"),
    # Kernel Ridge, Classical MLP, Gaussian Process
    "KernelRidge": (".kernel_ridge", "KernelRidge"),
    "MLPClassifier": (".neural_network", "MLPClassifier"),
    "MLPRegressor": (".neural_network", "MLPRegressor"),
    "GaussianProcessRegressor": (".gaussian_process", "GaussianProcessRegressor"),
    "GaussianProcessClassifier": (".gaussian_process", "GaussianProcessClassifier"),
    # Kernel approximation & feature selection
    "RBFSampler": (".kernel_approximation", "RBFSampler"),
    "VarianceThreshold": (".feature_selection", "VarianceThreshold"),
    "SelectKBest": (".feature_selection", "SelectKBest"),
    "SelectPercentile": (".feature_selection", "SelectPercentile"),
    "f_regression": (".feature_selection", "f_regression"),
    "f_classif": (".feature_selection", "f_classif"),
    "chi2": (".feature_selection", "chi2"),
    "RFE": (".feature_selection", "RFE"),
    "SelectFromModel": (".feature_selection", "SelectFromModel"),
    # Model selection, pipeline, multiclass, multioutput
    "train_test_split": (".model_selection", "train_test_split"),
    "KFold": (".model_selection", "KFold"),
    "StratifiedKFold": (".model_selection", "StratifiedKFold"),
    "GroupKFold": (".model_selection", "GroupKFold"),
    "TimeSeriesSplit": (".model_selection", "TimeSeriesSplit"),
    "GridSearchCV": (".model_selection", "GridSearchCV"),
    "RandomizedSearchCV": (".model_selection", "RandomizedSearchCV"),
    "cross_val_score": (".model_selection", "cross_val_score"),
    "Pipeline": (".pipeline", "Pipeline"),
    "make_pipeline": (".pipeline", "make_pipeline"),
    "OneVsRestClassifier": (".multiclass", "OneVsRestClassifier"),
    "MultiOutputRegressor": (".multioutput", "MultiOutputRegressor"),
}

# Additive DIT\x01 binary tag dispatch: tag -> (relative_module, py_cls_name, loader_mode_or_rust_cls)
# loader_mode: Rust class name in _ochreml, "__load__" for cls.load(), or "__nn__" for cls.from_dit_bytes()
_DIT_TAG_REGISTRY: Dict[int, Tuple[str, str, str]] = {
    1: ("._linear_base", "LinearRegression", "LinearRegression"),
    2: (".tree", "DecisionTreeClassifier", "DecisionTreeClassifier"),
    3: (".tree", "DecisionTreeRegressor", "DecisionTreeRegressor"),
    4: ("._linear_base", "Ridge", "Ridge"),
    5: ("._linear_base", "RidgeClassifier", "RidgeClassifier"),
    6: ("._linear_base", "RidgeCV", "RidgeCV"),
    7: (".preprocessing", "StandardScaler", "StandardScaler"),
    8: (".preprocessing", "MinMaxScaler", "MinMaxScaler"),
    9: (".preprocessing", "MaxAbsScaler", "MaxAbsScaler"),
    10: (".preprocessing", "RobustScaler", "RobustScaler"),
    11: (".preprocessing", "Normalizer", "Normalizer"),
    12: (".preprocessing", "Binarizer", "Binarizer"),
    13: (".preprocessing", "KernelCenterer", "KernelCenterer"),
    14: (".preprocessing", "PolynomialFeatures", "PolynomialFeatures"),
    15: (".preprocessing", "KBinsDiscretizer", "KBinsDiscretizer"),
    16: (".preprocessing", "PowerTransformer", "PowerTransformer"),
    17: (".preprocessing", "QuantileTransformer", "QuantileTransformer"),
    18: (".preprocessing", "SplineTransformer", "SplineTransformer"),
    19: (".preprocessing", "OneHotEncoder", "OneHotEncoder"),
    20: (".preprocessing", "OrdinalEncoder", "OrdinalEncoder"),
    21: (".preprocessing", "LabelEncoder", "LabelEncoder"),
    22: (".preprocessing", "LabelBinarizer", "LabelBinarizer"),
    23: (".preprocessing", "MultiLabelBinarizer", "MultiLabelBinarizer"),
    24: (".preprocessing", "TargetEncoder", "TargetEncoder"),
    25: (".impute", "SimpleImputer", "SimpleImputer"),
    26: (".impute", "MissingIndicator", "MissingIndicator"),
    27: (".impute", "KNNImputer", "KNNImputer"),
    28: (".feature_extraction", "DictVectorizer", "DictVectorizer"),
    29: (".feature_extraction", "FeatureHasher", "FeatureHasher"),
    30: (".feature_extraction.text", "CountVectorizer", "CountVectorizer"),
    31: (".feature_extraction.text", "TfidfTransformer", "TfidfTransformer"),
    32: (".feature_extraction.text", "TfidfVectorizer", "__load__"),
    33: (".feature_extraction.text", "HashingVectorizer", "HashingVectorizer"),
    34: (".impute", "IterativeImputer", "__load__"),
    35: (".preprocessing", "FunctionTransformer", "__load__"),
    36: (".compose", "ColumnTransformer", "__load__"),
    37: (".compose", "TransformedTargetRegressor", "__load__"),
    38: (".linear_model", "LogisticRegression", "LogisticRegression"),
    39: (".linear_model", "Lasso", "Lasso"),
    40: (".linear_model", "ElasticNet", "ElasticNet"),
    41: (".linear_model", "SGDClassifier", "SGDClassifier"),
    42: (".linear_model", "SGDRegressor", "SGDRegressor"),
    43: (".decomposition", "PCA", "PCA"),
    44: (".decomposition", "TruncatedSVD", "TruncatedSVD"),
    45: (".discriminant_analysis", "LinearDiscriminantAnalysis", "LinearDiscriminantAnalysis"),
    46: (".discriminant_analysis", "QuadraticDiscriminantAnalysis", "QuadraticDiscriminantAnalysis"),
    47: (".cluster", "KMeans", "KMeans"),
    48: (".cluster", "MiniBatchKMeans", "MiniBatchKMeans"),
    49: (".glm", "HuberRegressor", "HuberRegressor"),
    50: (".glm", "QuantileRegressor", "QuantileRegressor"),
    51: (".glm", "PoissonRegressor", "PoissonRegressor"),
    52: (".glm", "GammaRegressor", "GammaRegressor"),
    53: (".glm", "TweedieRegressor", "TweedieRegressor"),
    54: (".svm", "LinearSVC", "LinearSVC"),
    55: (".svm", "LinearSVR", "LinearSVR"),
    56: (".neighbors", "KNeighborsClassifier", "KNeighborsClassifier"),
    57: (".neighbors", "KNeighborsRegressor", "KNeighborsRegressor"),
    58: (".neighbors", "RadiusNeighborsClassifier", "RadiusNeighborsClassifier"),
    59: (".neighbors", "RadiusNeighborsRegressor", "RadiusNeighborsRegressor"),
    60: (".naive_bayes", "GaussianNB", "GaussianNB"),
    61: (".naive_bayes", "MultinomialNB", "MultinomialNB"),
    62: (".naive_bayes", "BernoulliNB", "BernoulliNB"),
    63: (".naive_bayes", "ComplementNB", "ComplementNB"),
    64: (".mixture", "GaussianMixture", "GaussianMixture"),
    65: (".ensemble", "HistGradientBoostingClassifier", "HistGradientBoostingClassifier"),
    66: (".ensemble", "HistGradientBoostingRegressor", "HistGradientBoostingRegressor"),
    67: (".ensemble", "RandomForestClassifier", "RandomForestClassifier"),
    68: (".ensemble", "RandomForestRegressor", "RandomForestRegressor"),
    69: (".ensemble", "ExtraTreesClassifier", "ExtraTreesClassifier"),
    70: (".ensemble", "ExtraTreesRegressor", "ExtraTreesRegressor"),
    71: (".ensemble", "GradientBoostingClassifier", "GradientBoostingClassifier"),
    72: (".ensemble", "GradientBoostingRegressor", "GradientBoostingRegressor"),
    73: (".ensemble", "AdaBoostClassifier", "AdaBoostClassifier"),
    74: (".ensemble", "AdaBoostRegressor", "AdaBoostRegressor"),
    75: (".ensemble", "IsolationForest", "IsolationForest"),
    76: (".svm", "SVC", "SVC"),
    77: (".svm", "SVR", "SVR"),
    78: (".svm", "OneClassSVM", "OneClassSVM"),
    79: (".kernel_ridge", "KernelRidge", "KernelRidge"),
    80: (".decomposition", "KernelPCA", "KernelPCA"),
    81: (".neural_network", "MLPClassifier", "MLPClassifier"),
    82: (".neural_network", "MLPRegressor", "MLPRegressor"),
    83: (".gaussian_process", "GaussianProcessRegressor", "GaussianProcessRegressor"),
    84: (".gaussian_process", "GaussianProcessClassifier", "GaussianProcessClassifier"),
    85: (".cluster_advanced", "DBSCAN", "DBSCAN"),
    86: (".cluster_advanced", "OPTICS", "OPTICS"),
    87: (".cluster_advanced", "SpectralClustering", "SpectralClustering"),
    88: (".cluster_advanced", "AgglomerativeClustering", "AgglomerativeClustering"),
    89: (".cluster_advanced", "LocalOutlierFactor", "LocalOutlierFactor"),
    90: (".cross_decomposition", "NMF", "NMF"),
    91: (".cross_decomposition", "CCA", "CCA"),
    92: (".cross_decomposition", "PLSRegression", "PLSRegression"),
    93: (".manifold", "TSNE", "TSNE"),
    94: (".manifold", "MDS", "MDS"),
    95: (".kernel_approximation", "RBFSampler", "RBFSampler"),
    96: (".feature_selection", "VarianceThreshold", "VarianceThreshold"),
    97: (".feature_selection", "SelectKBest", "SelectKBest"),
    98: (".feature_selection", "SelectPercentile", "SelectPercentile"),
    100: (".nn", "Sequential", "__nn__"),
    101: (".nn", "CausalLM", "__load__"),
    102: (".nn", "LoRAAdapterState", "__nn__"),
    103: (".nn", "CausalLM", "__load__"),
    110: (".rl", "EpsilonGreedy", "__rl__"),
    111: (".rl", "UCB1", "__rl__"),
    112: (".rl", "ThompsonSampling", "__rl__"),
    113: (".rl", "QLearning", "__rl__"),
    114: (".rl", "SARSA", "__rl__"),
    115: (".rl", "ExpectedSARSA", "__rl__"),
    116: (".rl", "DQN", "__rl__"),
    117: (".rl", "DoubleDQN", "__rl__"),
    118: (".rl", "DuelingDQN", "__rl__"),
    119: (".rl", "REINFORCE", "__rl__"),
    120: (".rl", "A2C", "__rl__"),
    121: (".rl", "PPO", "__rl__"),
    122: (".rl", "SAC", "__rl__"),
    123: (".rl", "TD3", "__rl__"),
    124: (".rl", "SpatialPPO", "__rl__"),
    130: (".experimental", "ResoHDClassifier", "__experimental__"),
    131: (".experimental", "ResoHDRegressor", "__experimental__"),
    132: (".experimental", "EntroSketchClassifier", "__experimental__"),
    133: (".experimental", "EntroSketchAnomalyDetector", "__experimental__"),
}

__all__ = [
    "nn",
    "rl",
    "experimental",
    "LinearRegression",
    "Ridge",
    "RidgeClassifier",
    "RidgeCV",
    "LogisticRegression",
    "Lasso",
    "ElasticNet",
    "SGDClassifier",
    "SGDRegressor",
    "linear_model",
    "tree",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "save",
    "load",
    "export_edge_c",
    "export_edge_rust",
    "export_onnx",
    "get_available_devices",
    "get_device_info",
    "get_default_device",
    "set_default_device",
    "preprocessing",
    "impute",
    "feature_extraction",
    "compose",
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "Normalizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "TargetEncoder",
    "LabelEncoder",
    "LabelBinarizer",
    "MultiLabelBinarizer",
    "PowerTransformer",
    "QuantileTransformer",
    "FunctionTransformer",
    "KBinsDiscretizer",
    "Binarizer",
    "PolynomialFeatures",
    "SplineTransformer",
    "KernelCenterer",
    "SimpleImputer",
    "MissingIndicator",
    "KNNImputer",
    "IterativeImputer",
    "DictVectorizer",
    "FeatureHasher",
    "CountVectorizer",
    "TfidfTransformer",
    "TfidfVectorizer",
    "HashingVectorizer",
    "ColumnTransformer",
    "TransformedTargetRegressor",
    "make_column_transformer",
    "make_column_selector",
    "decomposition",
    "discriminant_analysis",
    "cluster",
    "PCA",
    "TruncatedSVD",
    "LinearDiscriminantAnalysis",
    "QuadraticDiscriminantAnalysis",
    "KMeans",
    "MiniBatchKMeans",
    "svm",
    "HuberRegressor",
    "QuantileRegressor",
    "PoissonRegressor",
    "GammaRegressor",
    "TweedieRegressor",
    "LinearSVC",
    "LinearSVR",
    "neighbors",
    "naive_bayes",
    "mixture",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "RadiusNeighborsClassifier",
    "RadiusNeighborsRegressor",
    "GaussianNB",
    "MultinomialNB",
    "BernoulliNB",
    "ComplementNB",
    "GaussianMixture",
    "ensemble",
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "ExtraTreesClassifier",
    "ExtraTreesRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "AdaBoostClassifier",
    "AdaBoostRegressor",
    "IsolationForest",
    "kernel_ridge",
    "neural_network",
    "gaussian_process",
    "SVC",
    "SVR",
    "OneClassSVM",
    "KernelRidge",
    "KernelPCA",
    "MLPClassifier",
    "MLPRegressor",
    "GaussianProcessRegressor",
    "GaussianProcessClassifier",
    "DBSCAN",
    "OPTICS",
    "SpectralClustering",
    "AgglomerativeClustering",
    "LocalOutlierFactor",
    "NMF",
    "CCA",
    "PLSRegression",
    "TSNE",
    "MDS",
    "RBFSampler",
    "VarianceThreshold",
    "SelectKBest",
    "SelectPercentile",
    "f_regression",
    "f_classif",
    "chi2",
    "RFE",
    "SelectFromModel",
    "train_test_split",
    "KFold",
    "StratifiedKFold",
    "GroupKFold",
    "TimeSeriesSplit",
    "GridSearchCV",
    "RandomizedSearchCV",
    "cross_val_score",
    "Pipeline",
    "make_pipeline",
    "OneVsRestClassifier",
    "MultiOutputRegressor",
    "BaggingClassifier",
    "BaggingRegressor",
    "VotingClassifier",
    "StackingClassifier",
    "metrics",
    "model_selection",
    "feature_selection",
    "kernel_approximation",
    "pipeline",
    "multiclass",
    "multioutput",
]


def _validate_dit_path(path: str) -> str:
    path_str = str(path)
    if not path_str.strip().lower().endswith(".dit"):
        raise ValueError(
            f"Invalid file extension for '{path_str}'. Model files must use the '.dit' extension ( >_< )"
        )
    return path_str


def get_default_device() -> str:
    """Return current global default hardware device (defaults to 'auto') (*^▽^*)."""
    return _DEFAULT_DEVICE


def set_default_device(device: str) -> None:
    """
    Set the global default hardware device for all OchreML estimators (*≧ω≦*).

    Parameters
    ----------
    device : str
        Target device identifier: 'auto', 'cpu', 'cuda:0', 'cuda:all', 'wgpu', or 'tpu'.
    """
    global _DEFAULT_DEVICE
    _DEFAULT_DEVICE = device


def get_available_devices() -> List[str]:
    """
    Return list of discovered hardware accelerators on host system (o´∀｀o).

    Returns
    -------
    devices : list of str
        List containing detected devices, e.g. ['cpu', 'cuda:0', 'tpu:0'].
    """
    from ._ochreml import get_available_devices as _get_available_devices

    return _get_available_devices()


def get_device_info() -> Dict[str, str]:
    """
    Return diagnostic metadata for host CPU, GPU, and TPU hardware (＾▽＾).

    Returns
    -------
    info : dict of str to str
        Hardware capabilities dictionary.
    """
    from ._ochreml import get_device_info as _get_device_info

    return _get_device_info()


def save(model: Any, path: str) -> None:
    """
    Save any OchreML model into a compact binary '.dit' file (*≧ω≦*).
    Automatically preserves `feature_names_in_` via a self-delimiting OMFN trailer when present.
    """
    from ._utils import append_omfn_trailer

    path_str = _validate_dit_path(path)
    if hasattr(model, "save"):
        model.save(path_str)
    else:
        raise TypeError(
            f"Object of type {type(model).__name__} is not a valid OchreML model ( >_< )"
        )

    names = getattr(model, "feature_names_in_", None)
    if names is not None and len(names) > 0:
        with open(path_str, "rb") as f:
            raw = f.read()
        wrapped = append_omfn_trailer(raw, names)
        if wrapped != raw:
            with open(path_str, "wb") as f:
                f.write(wrapped)


def load(path: str, device: Optional[str] = None) -> Any:
    """
    Load an OchreML model from a '.dit' file and automatically configure its target device (＾▽＾).
    Supports both native '.dit' binary files and joblib/pickle '.dit' archives, stripping any
    self-delimiting OMFN feature-names trailer before binary decoding.
    """
    import io
    from ._utils import attach_feature_names, read_dit_stripped

    path_str = _validate_dit_path(path)
    data, feature_names = read_dit_stripped(path_str)

    if len(data) >= 5 and data[:4] == _DIT_MAGIC:
        tag = data[4]
        target_dev = device or get_default_device()
        entry = _DIT_TAG_REGISTRY.get(tag)
        if entry is None:
            raise ValueError(f"Unknown model tag ({tag}) in .dit file (・`ω´・)")
        mod_path, py_cls_name, mode = entry
        mod = _importlib.import_module(mod_path, __name__)
        py_cls = getattr(mod, py_cls_name)
        if mode == "__load__":
            obj = py_cls.load(path_str, target_dev)
            return attach_feature_names(obj, feature_names)
        if mode in ("__nn__", "__rl__", "__experimental__"):
            obj = py_cls.from_dit_bytes(data, device=target_dev)
            return attach_feature_names(obj, feature_names)
        from . import _ochreml

        rust_cls = getattr(_ochreml, mode)
        obj = py_cls._from_rust(rust_cls.from_bytes(data, target_dev), target_dev)
        return attach_feature_names(obj, feature_names)

    # Fallback if the .dit file was written via joblib.dump or pickle.dump
    try:
        import joblib

        obj = joblib.load(io.BytesIO(data))
    except Exception:
        import pickle

        obj = pickle.loads(data)

    if device is not None and hasattr(obj, "to"):
        obj.to(device)
    return attach_feature_names(obj, feature_names)


def _model_or_path_to_dit_bytes(model_or_path: Any) -> bytes:
    """Resolve a `.dit` file path or fitted OchreML estimator into raw `.dit` bytes (＾▽＾)."""
    if isinstance(model_or_path, (str, _os.PathLike)):
        path_str = _validate_dit_path(str(model_or_path))
        with open(path_str, "rb") as f:
            return f.read()
    if hasattr(model_or_path, "to_dit_bytes") and callable(model_or_path.to_dit_bytes):
        return bytes(model_or_path.to_dit_bytes())
    if hasattr(model_or_path, "_model") and hasattr(model_or_path._model, "to_bytes"):
        return bytes(model_or_path._model.to_bytes())
    if hasattr(model_or_path, "to_bytes") and callable(model_or_path.to_bytes):
        return bytes(model_or_path.to_bytes())
    raise TypeError(
        f"Expected a '.dit' file path or fitted OchreML model, got {type(model_or_path).__name__} ( >_< )"
    )


def export_edge_c(
    model_or_path: Any,
    out_path: Optional[str] = None,
    prefix: str = "ochreml",
) -> str:
    """
    Export a fitted OchreML model (or '.dit' path) to a zero-heap C99 header (*≧ω≦*).

    Parameters
    ----------
    model_or_path : str, PathLike, or OchreML estimator
        Fitted model or path to a `.dit` file.
    out_path : str or None, default=None
        Optional destination path (e.g. `"model.h"`). If provided, writes the generated header.
    prefix : str, default="ochreml"
        C symbol and macro prefix (e.g. `"ochreml"` -> `ochreml_predict`).

    Returns
    -------
    code : str
        Generated self-contained C99 header source code.
    """
    from ._ochreml import _export_edge_c_bytes

    dit_bytes = _model_or_path_to_dit_bytes(model_or_path)
    code = _export_edge_c_bytes(dit_bytes, prefix=str(prefix))
    if out_path is not None:
        with open(str(out_path), "w", encoding="utf-8") as f:
            f.write(code)
    return code


def export_edge_rust(
    model_or_path: Any,
    out_path: Optional[str] = None,
) -> str:
    """
    Export a fitted OchreML model (or '.dit' path) to a zero-heap `#![no_std]` Rust file (＾▽＾).

    Parameters
    ----------
    model_or_path : str, PathLike, or OchreML estimator
        Fitted model or path to a `.dit` file.
    out_path : str or None, default=None
        Optional destination path (e.g. `"model.rs"`). If provided, writes the generated Rust code.

    Returns
    -------
    code : str
        Generated self-contained `#![no_std]` Rust source code.
    """
    from ._ochreml import _export_edge_rust_bytes

    dit_bytes = _model_or_path_to_dit_bytes(model_or_path)
    code = _export_edge_rust_bytes(dit_bytes)
    if out_path is not None:
        with open(str(out_path), "w", encoding="utf-8") as f:
            f.write(code)
    return code


def export_onnx(
    model_or_path: Any,
    out_path: str,
    opset: int = 15,
) -> Dict[str, Any]:
    """
    Export a fitted OchreML model (or '.dit' path) to a standard ONNX protobuf file (o´∀｀o).
    Pure-Rust zero-dependency encoder supporting opset 15+ and `ai.onnx.ml` opset 3.

    Parameters
    ----------
    model_or_path : str, PathLike, or OchreML estimator
        Fitted model or path to a `.dit` file.
    out_path : str
        Destination `.onnx` file path.
    opset : int, default=15
        Target default ONNX opset version (>= 15).

    Returns
    -------
    report : dict
        Export summary (`out_path`, `size_bytes`, `opset`, `uses_ml_domain`, `nodes`, `inputs`, `outputs`).
    """
    from ._ochreml import _export_onnx_bytes

    dit_bytes = _model_or_path_to_dit_bytes(model_or_path)
    onnx_bytes, used_opset, uses_ml, node_count, inputs, outputs = _export_onnx_bytes(
        dit_bytes, opset=int(opset)
    )
    out_str = str(out_path)
    with open(out_str, "wb") as f:
        f.write(onnx_bytes)
    return {
        "out_path": out_str,
        "size_bytes": len(onnx_bytes),
        "opset": int(used_opset),
        "uses_ml_domain": bool(uses_ml),
        "nodes": int(node_count),
        "inputs": list(inputs),
        "outputs": list(outputs),
    }


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute resolver for submodules and public estimators (＾▽＾)."""
    if name in _LAZY_SUBMODULES:
        mod = _importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    target = _LAZY_IMPORTS.get(name)
    if target is not None:
        mod_path, attr_name = target
        mod = _importlib.import_module(mod_path, __name__)
        obj = getattr(mod, attr_name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r} ( >_< )")


def __dir__() -> List[str]:
    """Return all public and already-loaded attributes for tab-completion and dir() (o´∀｀o)."""
    return sorted(set(globals().keys()) | set(__all__))
