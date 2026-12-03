# OchreML (*≧ω≦*)

**Heavyweight ML, without the weight.**  
*63 Scikit-Learn compatible estimators, Rust autograd in `ochreml.nn`, a zero-Python CLI, and a pure-stdlib MCP server — compiled into one ~21.8 MB wheel with zero required Python dependencies.*

[Documentation](https://ochreml.takataka.tech) · [Benchmarks](https://ochreml.takataka.tech/docs/core/explanation/benchmarks) · [CLI Guide](https://ochreml.takataka.tech/docs/cli) · [MCP Server](https://ochreml.takataka.tech/docs/mcp) · [Support on Trakteer](https://trakteer.id/arufafa/tip)

---

## Why OchreML? (＾▽＾)

- **Tiny Wheel, Zero Dependencies:** One **~21.8 MB** wheel with **0 required Python runtime packages** — no bundled 2.5 GB CUDA toolkits, cuDNN, or LLVM.
- **Instant Startup (PEP 562 Lazy Imports):** `import ochreml` takes **0.61 ms** (`1,618x` faster than `scikit-learn`, `2,455x` faster than `torch`).
- **4 Hardware Backends, 1 API (`device="auto"`):**
  - **CPU Rayon (`f64`)** — multi-core native execution & automatic graceful fallback
  - **NVIDIA CUDA + cuBLAS (`cuda:0`, `cuda:all`)** — dynamically loaded (`libloading`), native FP64, multi-GPU sharding
  - **Cross-Platform GPU (`wgpu`)** — Vulkan, Metal (Apple Silicon), and DirectX 12 with zero SDK installs
  - **Google Cloud TPU (`tpu:0`)** — dynamically loaded OpenXLA PJRT C API + StableHLO MLIR
- **Safe `.dit` Binary Persistence (`DIT\x01`):** 102 additive model tags, cross-device save/load, and **zero `pickle` arbitrary code execution (RCE) surface**.

---

## Installation (o´∀｀o)

```bash
# Recommended (uv)
uv add ochreml

# Or pip
pip install ochreml
```

Requires Python `>= 3.9`. Prebuilt wheels are published for Linux (`x86_64`, `aarch64`), Windows (`x64`), and macOS (`x86_64`, `arm64`).

---

## Quickstart (＾▽＾)

### 1. Classical ML — 1-Line Scikit-Learn Migration

```python
import ochreml
from ochreml.linear_model import Ridge

model = Ridge(alpha=1.0, device="auto").fit(X_train, y_train)
preds = model.predict(X_test)
ochreml.save(model, "ridge.dit")
```

Supports Python lists, NumPy arrays, Pandas DataFrames, and Polars DataFrames via the zero-copy Python Buffer Protocol, plus out-of-core `partial_fit` streaming up to 100M rows in constant RAM.

### 2. Deep Learning — `ochreml.nn` (Zero-GIL Rust Autograd)

```python
from ochreml import nn

model = nn.Sequential(
    nn.Linear(32, 64),
    nn.GELU(),
    nn.Linear(64, 2),
)
model.fit(X_train, y_train, epochs=20, batch_size=64, lr=1e-3, device="auto")
```

Includes `Tensor` (`f32`/`bf16`/`fp16`), `Conv2d` (im2col GEMM without cuDNN), `BatchNorm2d`, `RNN`/`GRU`/`LSTM`, `MultiHeadAttention` (RoPE, GQA, KV-Cache, FlashSDPA), `SwiGLU`, `CausalLM`, and `LoRA` adapters.

### 3. Zero-Python CLI (`ochreml`)

```bash
# Inspect detected hardware (CPU / CUDA / wgpu / TPU)
ochreml info

# Run cross-validated AutoML on CSV/Parquet and save winner to .dit
ochreml compare housing.csv --target price --out best.dit

# Verify .dit integrity and serve lightweight HTTP /predict
ochreml verify best.dit
ochreml serve best.dit --port 8080
```

### 4. AI Agent MCP Server (`ochreml mcp`)

Zero-dependency JSON-RPC 2.0 server over `stdio` for Claude Desktop, Cursor, Windsurf, Codex, and Antigravity:

```bash
ochreml mcp --root ./workspace
# Or without pre-installing:
uvx --from ochreml ochreml mcp --root ./workspace
```

Exposes **9 ML tools** (`ochreml_device_info`, `ochreml_dataset_profile`, `ochreml_compare`, `ochreml_train`, `ochreml_predict`, `ochreml_eval`, `ochreml_inspect_dit`, `ochreml_verify_dit`, `ochreml_bench`) and **2 live API catalogs** (`ochreml://catalog/estimators`, `ochreml://catalog/nn`) with strict `--root` path containment.

---

## Verified Benchmarks (`v0.3.7`) (*≧ω≦*)

Measured on CPU 4-core and 2x NVIDIA T4 GPU (`cuda:all`) with exact numerical parity:

| Benchmark | OchreML | Baseline | Result |
| :--- | :---: | :---: | :---: |
| **Cold Import (`import ochreml`)** | **0.61 ms** | 987.5 ms (`sklearn`) / 1,497.9 ms (`torch`) | **1,618x faster** |
| **Classical ML Suite (62 estimators, CPU 4c)** | **62 / 62 wins** | `scikit-learn 1.6.1` | **4.03x median · 103.0x peak** |
| **`OPTICS().fit(X)` (CPU 4c)** | **3.67 ms** | 378.55 ms (`scikit-learn`) | **103.0x faster** |
| **`GammaRegressor().fit(X, y)` (CPU 4c)** | **0.79 ms** | 70.71 ms (`scikit-learn`) | **89.0x faster** |
| **`IsolationForest().fit(X)` (CPU 4c)** | **1.83 ms** | 102.40 ms (`scikit-learn`) | **55.9x faster** |
| **`nn.Sequential` MLP `.fit()` (CPU 4c)** | **7.34 ms** (`0.19 MB` RAM) | 6,755.95 ms (`86.23 MB` RAM, `PyTorch`) | **920.9x faster · 454x less RAM** |
| **`nn.Conv2d+BN+Pool` (CUDA 2xT4)** | **49.2 ms** | 3,943 ms (`PyTorch`) | **80.2x faster** |
| **Wheel Footprint** | **~21.8 MB · 0 deps** | ~2.5 GB (`PyTorch` + CUDA) | **~115x smaller** |

Full methodology and hardware sweeps: https://ochreml.takataka.tech/docs/core/explanation/benchmarks

---

## What's Inside (63 Estimators + Deep Learning + Utilities)

- **Linear, Regularized, Robust, GLM & Linear SVM (16):** `LinearRegression`, `Ridge`, `RidgeClassifier`, `RidgeCV`, `Lasso`, `ElasticNet`, `LogisticRegression`, `SGDClassifier`, `SGDRegressor`, `HuberRegressor`, `QuantileRegressor`, `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`, `LinearSVC`, `LinearSVR`
- **Decomposition, Discriminant & Manifold (10):** `PCA`, `TruncatedSVD`, `LDA`, `QDA`, `KernelPCA`, `NMF`, `CCA`, `PLSRegression`, `TSNE`, `MDS`
- **Clustering, Mixture, Neighbors & Naive Bayes (16):** `KMeans`, `MiniBatchKMeans`, `GaussianMixture`, `DBSCAN`, `OPTICS`, `SpectralClustering`, `AgglomerativeClustering`, `LocalOutlierFactor`, `KNeighborsClassifier`, `KNeighborsRegressor`, `RadiusNeighborsClassifier`, `RadiusNeighborsRegressor`, `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB`
- **Trees, Ensembles, Boosting & Anomaly (13):** `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, `ExtraTreesRegressor`, `GradientBoostingClassifier`, `GradientBoostingRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `AdaBoostClassifier`, `AdaBoostRegressor`, `IsolationForest`
- **Kernel Methods, Classical MLP & Gaussian Processes (8):** `SVC`, `SVR`, `OneClassSVM`, `KernelRidge`, `MLPClassifier`, `MLPRegressor`, `GaussianProcessRegressor`, `GaussianProcessClassifier`
- **Utilities:** 20 Rust metrics, 5 CV splitters, `GridSearchCV` / `RandomizedSearchCV`, `Pipeline` / `ColumnTransformer`, scalers/encoders/imputers/text feature extraction, and `.dit` persistence.

---

## Building From Source & Testing (o´∀｀o)

```bash
git clone https://github.com/arufadesuwa/ochreml.git
cd ochreml

# Rust unit tests
cargo test

# Build & install Python extension locally
maturin develop --release

# Python integration test suite
pytest tests/
```

---

## License & Support

Dual-licensed under **MIT OR Apache-2.0**.  
If OchreML saves you compute time or dependencies, consider supporting development on [Trakteer](https://trakteer.id/arufafa/tip) (＾▽＾)
