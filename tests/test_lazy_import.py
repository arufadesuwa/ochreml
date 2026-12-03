"""
Tests for PEP 562 Lazy Imports in `ochreml` (＾▽＾).
Runs isolated Python subprocesses to verify minimal module loading and 100% __all__ compatibility.
"""

import json
import subprocess
import sys


def _run_py(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_import_nn_does_not_load_classical_or_internal_modules():
    out = _run_py(
        "import json, sys, ochreml.nn; "
        "print(json.dumps(sorted(m for m in sys.modules if m == 'ochreml' or m.startswith('ochreml.'))))"
    )
    loaded = set(json.loads(out))
    forbidden = {
        "ochreml.cluster",
        "ochreml.cluster_advanced",
        "ochreml.ensemble",
        "ochreml.svm",
        "ochreml.preprocessing",
        "ochreml.impute",
        "ochreml.gaussian_process",
        "ochreml.linear_model",
        "ochreml.tree",
        "ochreml._ops",
        "ochreml._cli",
        "ochreml._mcp",
    }
    overlap = loaded & forbidden
    assert not overlap, f"Unexpected modules loaded on `import ochreml.nn`: {sorted(overlap)}"


def test_import_linear_model_ridge_does_not_load_nn_or_unrelated():
    out = _run_py(
        "import json, sys; from ochreml.linear_model import Ridge; "
        "print(json.dumps(sorted(m for m in sys.modules if m == 'ochreml' or m.startswith('ochreml.'))))"
    )
    loaded = set(json.loads(out))
    forbidden = {
        "ochreml.nn",
        "ochreml.ensemble",
        "ochreml.cluster",
        "ochreml.svm",
        "ochreml.preprocessing",
        "ochreml.gaussian_process",
        "ochreml._ops",
        "ochreml._cli",
        "ochreml._mcp",
    }
    overlap = loaded & forbidden
    assert not overlap, f"Unexpected modules loaded on `from ochreml.linear_model import Ridge`: {sorted(overlap)}"


def test_import_ochreml_is_minimal():
    out = _run_py(
        "import json, sys, ochreml; "
        "print(json.dumps(sorted(m for m in sys.modules if m == 'ochreml' or m.startswith('ochreml.'))))"
    )
    loaded = set(json.loads(out))
    assert "ochreml" in loaded
    for forbidden in (
        "ochreml.nn",
        "ochreml.cluster",
        "ochreml.ensemble",
        "ochreml.svm",
        "ochreml.preprocessing",
        "ochreml._ops",
        "ochreml._cli",
        "ochreml._mcp",
    ):
        assert forbidden not in loaded, f"Unexpected eager load of {forbidden}"


def test_all_exports_accessible_and_backward_compatible():
    out = _run_py(
        "import ochreml; "
        "assert isinstance(ochreml.__version__, str); "
        "assert callable(ochreml.save) and callable(ochreml.load); "
        "assert callable(ochreml.get_available_devices) and callable(ochreml.get_device_info); "
        "missing = [name for name in ochreml.__all__ if getattr(ochreml, name, None) is None]; "
        "assert not missing, f'Missing exports: {missing}'; "
        "d = set(dir(ochreml)); "
        "assert set(ochreml.__all__).issubset(d); "
        "print(len(ochreml.__all__))"
    )
    assert int(out) >= 150


def test_unknown_attribute_raises_attribute_error():
    proc = subprocess.run(
        [sys.executable, "-c", "import ochreml; ochreml.NoSuchEstimatorXYZ"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "AttributeError" in proc.stderr
