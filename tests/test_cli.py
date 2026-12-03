"""
End-to-end tests for `ochreml` CLI (`python -m ochreml`) (*≧ω≦*).
"""

import csv
import json
import subprocess
import sys
from pathlib import Path


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "ochreml", *args],
        capture_output=True,
        text=True,
    )


def _write_regression_csv(path: Path, n: int = 40) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "y"])
        for i in range(n):
            x1 = float(i) * 0.25
            x2 = float((i * 3) % 7) * 0.5
            y = 2.0 * x1 - 1.5 * x2 + 3.0
            w.writerow([x1, x2, round(y, 6)])


def _write_classification_csv(path: Path, n: int = 48) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["f1", "f2", "label"])
        for i in range(n):
            if i % 2 == 0:
                w.writerow([1.0 + (i % 5) * 0.1, 1.0 + (i % 3) * 0.1, 0])
            else:
                w.writerow([-1.0 - (i % 5) * 0.1, -1.0 - (i % 3) * 0.1, 1])


def test_cli_info_and_doctor():
    p_info = _run_cli("info", "--json")
    assert p_info.returncode == 0, p_info.stderr
    info = json.loads(p_info.stdout)
    assert "version" in info
    assert "cpu" in info["available_devices"]

    p_doc = _run_cli("doctor", "--json")
    assert p_doc.returncode == 0, p_doc.stderr
    doc = json.loads(p_doc.stdout)
    assert doc["status"] == "ok"
    assert doc["checks"]["cpu_available"] is True


def test_cli_profile_train_inspect_verify_predict_eval_regression(tmp_path: Path):
    data_csv = tmp_path / "reg.csv"
    model_dit = tmp_path / "ridge.dit"
    preds_csv = tmp_path / "preds.csv"
    _write_regression_csv(data_csv)

    # profile
    p_prof = _run_cli("profile", str(data_csv), "--target", "y", "--json")
    assert p_prof.returncode == 0, p_prof.stderr
    prof = json.loads(p_prof.stdout)
    assert prof["n_rows"] == 40
    assert prof["n_cols"] == 3
    assert prof["target_summary"]["inferred_task"] == "regression"

    # train
    p_train = _run_cli(
        "train",
        str(data_csv),
        "--target",
        "y",
        "--model",
        "Ridge",
        "--out",
        str(model_dit),
        "--device",
        "cpu",
        "--json",
    )
    assert p_train.returncode == 0, p_train.stderr
    tr = json.loads(p_train.stdout)
    assert tr["model_name"] == "Ridge"
    assert tr["train_score"] > 0.95
    assert model_dit.exists()

    # inspect
    p_insp = _run_cli("inspect", str(model_dit), "--json")
    assert p_insp.returncode == 0, p_insp.stderr
    insp = json.loads(p_insp.stdout)
    assert insp["tag"] == 4
    assert insp["model_type"] == "Ridge"

    # verify
    p_ver = _run_cli("verify", str(model_dit), "--json")
    assert p_ver.returncode == 0, p_ver.stderr
    ver = json.loads(p_ver.stdout)
    assert ver["valid"] is True

    # predict
    p_pred = _run_cli(
        "predict",
        str(model_dit),
        str(data_csv),
        "--target",
        "y",
        "--out",
        str(preds_csv),
        "--json",
    )
    assert p_pred.returncode == 0, p_pred.stderr
    pr = json.loads(p_pred.stdout)
    assert pr["n_samples"] == 40
    assert preds_csv.exists()

    # eval
    p_eval = _run_cli("eval", str(model_dit), str(data_csv), "--target", "y", "--json")
    assert p_eval.returncode == 0, p_eval.stderr
    ev = json.loads(p_eval.stdout)
    assert ev["task"] == "regression"
    assert ev["metrics"]["r2"] > 0.95


def test_cli_compare_and_stream_and_error_handling(tmp_path: Path):
    clf_csv = tmp_path / "clf.csv"
    best_dit = tmp_path / "best.dit"
    stream_dit = tmp_path / "sgd_stream.dit"
    _write_classification_csv(clf_csv)

    # compare
    p_cmp = _run_cli(
        "compare",
        str(clf_csv),
        "--target",
        "label",
        "--cv",
        "3",
        "--device",
        "cpu",
        "--out",
        str(best_dit),
        "--json",
    )
    assert p_cmp.returncode == 0, p_cmp.stderr
    cmp_res = json.loads(p_cmp.stdout)
    assert cmp_res["task"] == "classification"
    assert len(cmp_res["leaderboard"]) >= 5
    assert cmp_res["best_score"] >= 0.9
    assert best_dit.exists()

    # streaming train
    p_stream = _run_cli(
        "train",
        str(clf_csv),
        "--target",
        "label",
        "--model",
        "GaussianNB",
        "--out",
        str(stream_dit),
        "--device",
        "cpu",
        "--stream",
        "--json",
    )
    assert p_stream.returncode == 0, p_stream.stderr
    assert json.loads(p_stream.stdout)["stream"] is True
    assert stream_dit.exists()

    # reject non-.dit extension
    p_bad_ext = _run_cli(
        "train",
        str(clf_csv),
        "--target",
        "label",
        "--model",
        "RidgeClassifier",
        "--out",
        str(tmp_path / "bad.pkl"),
        "--json",
    )
    assert p_bad_ext.returncode != 0
    assert ".dit" in p_bad_ext.stderr

    # verify corrupt .dit fails cleanly with non-zero exit
    corrupt_dit = tmp_path / "corrupt.dit"
    corrupt_dit.write_bytes(b"DIT\x01\xffbroken")
    p_corrupt = _run_cli("verify", str(corrupt_dit), "--json")
    assert p_corrupt.returncode == 1
    assert json.loads(p_corrupt.stdout)["valid"] is False
