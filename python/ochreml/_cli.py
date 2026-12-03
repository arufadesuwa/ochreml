"""
OchreML Command-Line Interface (`ochreml._cli`) (＾▽＾)
Zero-external-dependency CLI backed by `ochreml._ops` (*≧ω≦*).
Supports `ochreml <subcommand>` and `python -m ochreml <subcommand>`.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional, Sequence

from . import _ops


def _emit(payload: Dict[str, Any], as_json: bool, title: Optional[str] = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    if title:
        print(f"=== {title} ===")
    for key, val in payload.items():
        if isinstance(val, dict):
            print(f"{key}:")
            for k2, v2 in val.items():
                print(f"  {k2}: {v2}")
        elif isinstance(val, list):
            print(f"{key}: ({len(val)} items)")
            for item in val[:20]:
                if isinstance(item, dict):
                    summary = ", ".join(f"{k}={v}" for k, v in item.items())
                    print(f"  - {summary}")
                else:
                    print(f"  - {item}")
            if len(val) > 20:
                print(f"  ... ({len(val) - 20} more)")
        else:
            print(f"{key}: {val}")


def _cmd_info(args: argparse.Namespace) -> int:
    info = _ops.op_device_info()
    _emit(info, args.json, title="OchreML Environment & Hardware Info (＾▽＾)")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    info = _ops.op_device_info()
    checks = {
        "rust_extension_loaded": True,
        "cpu_available": "cpu" in info["available_devices"],
        "accelerators_detected": [d for d in info["available_devices"] if d != "cpu"],
        "parquet_ready": any(
            info["optional_packages"].get(p, False) for p in ("pyarrow", "polars", "pandas")
        ),
        "numpy_installed": info["optional_packages"].get("numpy", False),
    }
    report = {"status": "ok", "checks": checks, "environment": info}
    _emit(report, args.json, title="OchreML Doctor Diagnostics (*≧ω≦*)")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    res = _ops.op_bench(device=args.device)
    _emit(res, args.json, title="OchreML Mini Benchmark (o´∀｀o)")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    res = _ops.op_dataset_profile(args.data, target=args.target, max_rows=args.max_rows)
    _emit(res, args.json, title="OchreML Dataset Profile (＾▽＾)")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    res = _ops.op_inspect_dit(args.model)
    _emit(res, args.json, title="OchreML .dit Model Inspector (o´∀｀o)")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    res = _ops.op_verify_dit(args.model)
    _emit(res, args.json, title="OchreML .dit Model Verification (*≧ω≦*)")
    return 0 if res.get("valid") else 1


def _cmd_train(args: argparse.Namespace) -> int:
    params: Optional[Dict[str, Any]] = None
    if args.params:
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ValueError("--params must be a JSON object, e.g. '{\"alpha\": 0.5}' ( >_< )")
    res = _ops.op_train(
        data_path=args.data,
        target=args.target,
        model_name=args.model,
        out_path=args.out,
        device=args.device,
        task=args.task,
        params=params,
        stream=args.stream,
    )
    _emit(res, args.json, title="OchreML Training Complete (*≧ω≦*)")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    res = _ops.op_predict(
        model_path=args.model,
        data_path=args.data,
        out_path=args.out,
        target=args.target,
    )
    _emit(res, args.json, title="OchreML Predictions (＾▽＾)")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    res = _ops.op_eval(
        model_path=args.model,
        data_path=args.data,
        target=args.target,
        task=args.task,
    )
    _emit(res, args.json, title="OchreML Model Evaluation (*^▽^*)")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    res = _ops.op_compare(
        data_path=args.data,
        target=args.target,
        task=args.task,
        device=args.device,
        cv=args.cv,
        out_path=args.out,
    )
    _emit(res, args.json, title="OchreML AutoML Leaderboard (*≧ω≦*)")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Serve a '.dit' model over lightweight stdlib HTTP (GET /health, POST /predict) (＾▽＾)."""
    import ochreml

    model_path = ochreml._validate_dit_path(args.model)
    model = ochreml.load(model_path, device=args.device)
    model_type = type(model).__name__

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_type": model_type,
                        "model_path": model_path,
                        "version": ochreml.__version__,
                    },
                )
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/predict":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                rows = payload.get("inputs", payload.get("X"))
                if not isinstance(rows, list) or not rows:
                    raise ValueError("Request JSON must include non-empty list 'inputs' or 'X'")
                preds = _ops._predict_model(model, rows)
                self._send_json(200, {"predictions": preds, "model_type": model_type})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *log_args: Any) -> None:
            # Keep server stdout clean; log only when OCHREML_DEBUG=1
            import os

            if os.environ.get("OCHREML_DEBUG") == "1":
                sys.stderr.write(f"[ochreml serve] {format % log_args}\n")

    server = HTTPServer((args.host, args.port), _Handler)
    print(f"OchreML serving {model_type} from {model_path} at http://{args.host}:{args.port} (＾▽＾)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from ._mcp import run_stdio_server

    return run_stdio_server(root_dir=args.root)


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit structured JSON output",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse CLI parser for `ochreml` (＾▽＾)."""
    parser = argparse.ArgumentParser(
        prog="ochreml",
        description="OchreML CLI — Classical ML, Deep Learning & MCP Server (＾▽＾)",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit structured JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version, CPU, RAM, and hardware accelerator info")
    _add_json_flag(p_info)
    p_info.set_defaults(func=_cmd_info)

    p_doc = sub.add_parser("doctor", help="Run environment and hardware diagnostics")
    _add_json_flag(p_doc)
    p_doc.set_defaults(func=_cmd_doctor)

    p_bench = sub.add_parser("bench", help="Run a quick (~2s) benchmark across core workloads")
    p_bench.add_argument("--device", default="auto", help="Target device (auto, cpu, cuda:0, wgpu, tpu)")
    _add_json_flag(p_bench)
    p_bench.set_defaults(func=_cmd_bench)

    p_prof = sub.add_parser("profile", help="Profile a CSV/TSV/Parquet dataset")
    p_prof.add_argument("data", help="Path to dataset file")
    p_prof.add_argument("--target", default=None, help="Optional target column name")
    p_prof.add_argument("--max-rows", type=int, default=None, help="Optional row limit")
    _add_json_flag(p_prof)
    p_prof.set_defaults(func=_cmd_profile)

    p_insp = sub.add_parser("inspect", help="Inspect a .dit binary model header and metadata")
    p_insp.add_argument("model", help="Path to .dit model file")
    _add_json_flag(p_insp)
    p_insp.set_defaults(func=_cmd_inspect)

    p_ver = sub.add_parser("verify", help="Verify integrity of a .dit model file")
    p_ver.add_argument("model", help="Path to .dit model file")
    _add_json_flag(p_ver)
    p_ver.set_defaults(func=_cmd_verify)

    p_train = sub.add_parser("train", help="Train an OchreML model and save to .dit")
    p_train.add_argument("data", help="Path to training dataset (CSV/Parquet)")
    p_train.add_argument("--target", required=True, help="Target column name")
    p_train.add_argument("--model", required=True, help="Estimator name (e.g. Ridge, RandomForestClassifier, Sequential)")
    p_train.add_argument("--out", required=True, help="Output .dit model path")
    p_train.add_argument("--device", default="auto", help="Target device")
    p_train.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    p_train.add_argument("--params", default=None, help="Optional JSON object of estimator hyperparameters")
    p_train.add_argument("--stream", action="store_true", help="Stream CSV in constant RAM via partial_fit")
    _add_json_flag(p_train)
    p_train.set_defaults(func=_cmd_train)

    p_pred = sub.add_parser("predict", help="Run predictions from a .dit model")
    p_pred.add_argument("model", help="Path to .dit model file")
    p_pred.add_argument("data", help="Path to input dataset")
    p_pred.add_argument("--out", default=None, help="Optional output file (.csv or .json)")
    p_pred.add_argument("--target", default=None, help="Optional target column to drop if present")
    _add_json_flag(p_pred)
    p_pred.set_defaults(func=_cmd_predict)

    p_eval = sub.add_parser("eval", help="Evaluate a .dit model on labeled data")
    p_eval.add_argument("model", help="Path to .dit model file")
    p_eval.add_argument("data", help="Path to labeled dataset")
    p_eval.add_argument("--target", required=True, help="Target column name")
    p_eval.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    _add_json_flag(p_eval)
    p_eval.set_defaults(func=_cmd_eval)

    p_cmp = sub.add_parser("compare", help="Compare top OchreML estimators with cross-validation")
    p_cmp.add_argument("data", help="Path to dataset")
    p_cmp.add_argument("--target", required=True, help="Target column name")
    p_cmp.add_argument("--cv", type=int, default=3, help="Number of CV folds (default: 3)")
    p_cmp.add_argument("--device", default="auto", help="Target device")
    p_cmp.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    p_cmp.add_argument("--out", default=None, help="Optional .dit path to save winning model")
    _add_json_flag(p_cmp)
    p_cmp.set_defaults(func=_cmd_compare)

    p_srv = sub.add_parser("serve", help="Serve a .dit model over lightweight HTTP")
    p_srv.add_argument("model", help="Path to .dit model file")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_srv.add_argument("--device", default="auto", help="Target device")
    p_srv.set_defaults(func=_cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Start zero-dependency OchreML MCP server over stdio")
    p_mcp.add_argument("--root", default=None, help="Allowed root directory for file operations")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the `ochreml` CLI (o´∀｀o)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "json"):
        args.json = False
    try:
        return int(args.func(args))
    except Exception as exc:
        if getattr(args, "json", False):
            sys.stderr.write(json.dumps({"error": str(exc)}) + "\n")
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
