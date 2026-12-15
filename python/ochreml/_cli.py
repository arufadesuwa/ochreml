"""
OchreML Command-Line Interface (`ochreml._cli`) (＾▽＾)
Zero-external-dependency CLI backed by `ochreml._ops` (*≧ω≦*).
Supports `ochreml <subcommand>` and `python -m ochreml <subcommand>`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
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


def _cmd_explain(args: argparse.Namespace) -> int:
    res = _ops.op_explain(args.model, top_k=args.top_k)
    _emit(res, args.json, title="OchreML Model Explainability (＾▽＾)")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    res = _ops.op_diff_dit(
        args.model_a,
        args.model_b,
        data_path=args.data,
        target=args.target,
        task=args.task,
    )
    _emit(res, args.json, title="OchreML .dit Model Diff (o´∀｀o)")
    return 0


def _cmd_catalog(args: argparse.Namespace) -> int:
    res = _ops.op_catalog_filtered(category=args.category, search=args.search)
    _emit(res, args.json, title="OchreML API Catalog (*≧ω≦*)")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    res = _ops.op_export(
        model_path=args.model,
        fmt=args.format,
        out_path=args.out,
        opset=args.opset,
        prefix=args.prefix,
    )
    _emit(res, args.json, title="OchreML Model Export Complete (*^▽^*)")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    """Interactive REPL or one-shot chat with a `.dit`, `.gguf`, or HuggingFace LLM (＾▽＾)."""
    model = _ops.op_load_llm(
        model_ref=args.model,
        tokenizer_path=args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        quant=args.quant,
        max_seq_len=args.max_seq_len,
        kv_dtype=args.kv_dtype,
        lora_path=getattr(args, "lora", None),
    )
    tok = model.tokenizer
    if tok is None:
        raise ValueError(
            "Model has no embedded tokenizer; pass '--tokenizer /path/to/tokenizer.json' ( >_< )"
        )

    if args.prompt is not None:
        if args.json:
            res = _ops.op_llm_generate(
                model_ref=args.model,
                prompt=args.prompt,
                system=args.system,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                kv_dtype=args.kv_dtype,
                seed=args.seed,
                model=model,
            )
            _emit(res, True)
            return 0

        prompt_ids, _ = _ops._prepare_llm_prompt_ids(
            tok, prompt=args.prompt, system=args.system, use_chat_template=True
        )
        decoder = tok.stream_decoder(skip_special_tokens=True)
        for tok_id in model.generate_stream(
            prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            kv_dtype=args.kv_dtype,
            seed=args.seed,
        ):
            piece = decoder.push(tok_id)
            if piece:
                sys.stdout.write(piece)
                sys.stdout.flush()
        tail = decoder.flush()
        if tail:
            sys.stdout.write(tail)
        sys.stdout.write("\n")
        sys.stdout.flush()
        stats = model.last_generation_stats or {}
        if stats:
            sys.stderr.write(
                f"[{stats.get('tokens', 0)} tok | {stats.get('tok_per_s', 0)} tok/s | "
                f"RSS {stats.get('peak_rss_mb', 0)} MB]\n"
            )
            sys.stderr.flush()
        return 0

    # Interactive multi-turn REPL
    weight_mb = round(model.weight_bytes() / (1024.0 * 1024.0), 2)
    print(
        f"OchreML Chat ({args.model}) | {model.quant_summary()} | "
        f"{weight_mb} MB | kv={args.kv_dtype} (＾▽＾)"
    )
    print("Commands: /reset, /stats, /quit")
    history: List[Dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    while True:
        try:
            user_text = input("\n>>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd = user_text.strip()
        if not cmd:
            continue
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/reset":
            history.clear()
            if args.system:
                history.append({"role": "system", "content": args.system})
            print("[conversation reset]")
            continue
        if cmd == "/stats":
            print(
                json.dumps(
                    {
                        "quant_summary": model.quant_summary(),
                        "weight_mb": weight_mb,
                        "last_generation": model.last_generation_stats,
                    },
                    indent=2,
                )
            )
            continue

        history.append({"role": "user", "content": user_text})
        prompt_ids, _ = _ops._prepare_llm_prompt_ids(tok, messages=history)
        decoder = tok.stream_decoder(skip_special_tokens=True)
        chunks: List[str] = []
        for tok_id in model.generate_stream(
            prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            kv_dtype=args.kv_dtype,
            seed=args.seed,
        ):
            piece = decoder.push(tok_id)
            if piece:
                chunks.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
        tail = decoder.flush()
        if tail:
            chunks.append(tail)
            sys.stdout.write(tail)
        sys.stdout.write("\n")
        sys.stdout.flush()
        history.append({"role": "assistant", "content": "".join(chunks)})
        stats = model.last_generation_stats or {}
        if stats:
            print(
                f"[{stats.get('tokens', 0)} tok | {stats.get('tok_per_s', 0)} tok/s | "
                f"RSS {stats.get('peak_rss_mb', 0)} MB]"
            )
    return 0


def _cmd_finetune(args: argparse.Namespace) -> int:
    """Fine-tune a CausalLM with QLoRA adapters and save `.dit` (and optional `.safetensors`) (＾▽＾)."""
    target_modules: Optional[List[str]] = None
    if args.target_modules:
        target_modules = [m.strip() for m in str(args.target_modules).split(",") if m.strip()]

    def _on_step(step: int, total: int, loss: float, peak_rss_mb: Optional[float]) -> None:
        rss_str = f"{peak_rss_mb:.1f}" if peak_rss_mb is not None else "n/a"
        sys.stderr.write(f"[step {step}/{total}] loss={loss:.4f} | Peak RSS={rss_str} MB\n")
        sys.stderr.flush()

    res = _ops.op_llm_finetune(
        model_ref=args.model,
        data_path=args.data,
        out_path=args.out,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        quant=args.quant,
        dtype=args.dtype,
        optimizer=args.optimizer,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        checkpoint=args.checkpoint,
        grad_accum_steps=args.grad_accum,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        tokenizer_path=args.tokenizer,
        device=args.device,
        save_safetensors=args.save_safetensors,
        bin_dtype=args.bin_dtype,
        text_field=args.text_field,
        seed=args.seed,
        progress_cb=None if args.json else _on_step,
    )
    _emit(res, args.json, title="OchreML QLoRA Fine-Tuning Complete (*≧ω≦*)")
    return 0


def _is_disconnected(exc: BaseException) -> bool:
    return isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError))


def _cmd_serve(args: argparse.Namespace) -> int:
    """Serve a Classical ML `.dit` or OpenAI-compatible CausalLM over threaded HTTP (＾▽＾)."""
    import ochreml

    ref_low = str(args.model).strip().lower()
    use_llm = bool(args.openai) or not ref_low.endswith(".dit")
    if not use_llm:
        model_path = ochreml._validate_dit_path(args.model)
        model = ochreml.load(model_path, device=args.device)
        if isinstance(model, ochreml.nn.CausalLM):
            use_llm = True
            if args.tokenizer:
                model.tokenizer = (
                    ochreml.nn.BpeTokenizer.from_gguf(args.tokenizer)
                    if args.tokenizer.lower().endswith(".gguf")
                    else ochreml.nn.BpeTokenizer.from_file(args.tokenizer)
                )
    else:
        model = _ops.op_load_llm(
            model_ref=args.model,
            tokenizer_path=args.tokenizer,
            device=args.device,
            dtype=args.dtype,
            quant=args.quant,
            max_seq_len=args.max_seq_len,
            kv_dtype=args.kv_dtype,
        )

    model_type = type(model).__name__
    model_id = Path(args.model).name or str(args.model)
    decode_lock = threading.Lock()
    created_ts = int(time.time())

    class _ThreadingServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    class _Handler(BaseHTTPRequestHandler):
        def _write_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self._write_cors_headers()
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
            except Exception as exc:
                if _is_disconnected(exc):
                    return
                raise

        def _send_sse_event(self, payload_str: str) -> None:
            self.wfile.write(f"data: {payload_str}\n\n".encode("utf-8"))
            self.wfile.flush()

        def do_OPTIONS(self) -> None:
            try:
                self.send_response(204)
                self._write_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()
            except Exception as exc:
                if not _is_disconnected(exc):
                    raise

        def do_GET(self) -> None:
            if self.path == "/health":
                payload: Dict[str, Any] = {
                    "status": "ok",
                    "model_type": model_type,
                    "model_path": str(args.model),
                    "version": ochreml.__version__,
                }
                if use_llm and hasattr(model, "quant_summary"):
                    payload["quant_summary"] = model.quant_summary()
                self._send_json(200, payload)
            elif use_llm and self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": created_ts,
                                "owned_by": "ochreml",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "Not found"})

        def _handle_chat_completions(self, payload: Dict[str, Any]) -> None:
            tok = getattr(model, "tokenizer", None)
            if tok is None:
                self._send_json(
                    400,
                    {
                        "error": {
                            "message": "Model has no tokenizer; pass --tokenizer when starting serve",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return

            messages = payload.get("messages")
            prompt = payload.get("prompt")
            max_tokens = int(payload.get("max_tokens", 64))
            temperature = float(payload.get("temperature", 0.7))
            top_k = int(payload.get("top_k", 40))
            top_p = float(payload.get("top_p", 0.9))
            stream = bool(payload.get("stream", False))
            seed = int(payload.get("seed", 42))
            req_model = str(payload.get("model") or model_id)
            kv_dt = str(payload.get("kv_dtype") or args.kv_dtype)

            prompt_ids, _ = _ops._prepare_llm_prompt_ids(
                tok,
                prompt=prompt,
                messages=messages,
                use_chat_template=messages is not None,
            )
            chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            ts = int(time.time())
            stop_set = set(tok.stop_token_ids)

            if not stream:
                with decode_lock:
                    gen_ids: List[int] = []
                    decoder = tok.stream_decoder(skip_special_tokens=True)
                    pieces: List[str] = []
                    for tok_id in model.generate_stream(
                        prompt_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        kv_dtype=kv_dt,
                        seed=seed,
                    ):
                        gen_ids.append(tok_id)
                        piece = decoder.push(tok_id)
                        if piece:
                            pieces.append(piece)
                    tail = decoder.flush()
                    if tail:
                        pieces.append(tail)
                finish_reason = "stop" if (gen_ids and gen_ids[-1] in stop_set) else "length"
                self._send_json(
                    200,
                    {
                        "id": chat_id,
                        "object": "chat.completion",
                        "created": ts,
                        "model": req_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(pieces)},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                        },
                    },
                )
                return

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._write_cors_headers()
                self.end_headers()
                self.wfile.flush()
            except Exception as exc:
                if _is_disconnected(exc):
                    return
                raise

            with decode_lock:
                decoder = tok.stream_decoder(skip_special_tokens=True)
                gen_ids = []
                sent_role = False
                try:
                    for tok_id in model.generate_stream(
                        prompt_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        kv_dtype=kv_dt,
                        seed=seed,
                    ):
                        gen_ids.append(tok_id)
                        piece = decoder.push(tok_id)
                        if piece:
                            delta: Dict[str, Any] = {"content": piece}
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            chunk = {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": ts,
                                "model": req_model,
                                "choices": [
                                    {"index": 0, "delta": delta, "finish_reason": None}
                                ],
                            }
                            self._send_sse_event(json.dumps(chunk))

                    tail = decoder.flush()
                    if tail:
                        delta = {"content": tail}
                        if not sent_role:
                            delta["role"] = "assistant"
                        chunk = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": ts,
                            "model": req_model,
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": None}
                            ],
                        }
                        self._send_sse_event(json.dumps(chunk))

                    finish_reason = (
                        "stop" if (gen_ids and gen_ids[-1] in stop_set) else "length"
                    )
                    done_chunk = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": ts,
                        "model": req_model,
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": finish_reason}
                        ],
                    }
                    self._send_sse_event(json.dumps(done_chunk))
                    self._send_sse_event("[DONE]")
                except Exception as exc:
                    if _is_disconnected(exc):
                        return
                    raise

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
                return

            if use_llm and self.path == "/v1/chat/completions":
                try:
                    self._handle_chat_completions(payload)
                except Exception as exc:
                    if not _is_disconnected(exc):
                        self._send_json(400, {"error": str(exc)})
                return

            if not use_llm and self.path == "/predict":
                try:
                    rows = payload.get("inputs", payload.get("X"))
                    if not isinstance(rows, list) or not rows:
                        raise ValueError("Request JSON must include non-empty list 'inputs' or 'X'")
                    preds = _ops._predict_model(model, rows)
                    self._send_json(200, {"predictions": preds, "model_type": model_type})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            self._send_json(404, {"error": "Not found"})

        def log_message(self, format: str, *log_args: Any) -> None:
            if os.environ.get("OCHREML_DEBUG") == "1":
                sys.stderr.write(f"[ochreml serve] {format % log_args}\n")

    server = _ThreadingServer((args.host, args.port), _Handler)
    bound_host, bound_port = server.server_address[:2]
    print(
        f"OchreML serving {model_type} from {args.model} at http://{bound_host}:{bound_port} (＾▽＾)",
        flush=True,
    )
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

    p_chat = sub.add_parser("chat", help="Chat with a .dit, .gguf, or HuggingFace LLM")
    p_chat.add_argument("model", help="Path to .dit/.gguf/dir or HuggingFace repo ID")
    p_chat.add_argument("--lora", default=None, help="Optional .dit LoRA adapter path to load")
    p_chat.add_argument("--tokenizer", default=None, help="Optional tokenizer.json path")
    p_chat.add_argument("--device", default="auto", help="Target device")
    p_chat.add_argument("--dtype", default="bf16", help="Load dtype for HF SafeTensors (bf16, f16, f32)")
    p_chat.add_argument("--quant", default=None, help="Optional weight quantization (nf4, f16, bf16, q8_0, q4_0, q4_k, q6_k)")
    p_chat.add_argument("--kv-dtype", default="f16", choices=["f32", "f16", "q8_0"], help="KV cache storage dtype")
    p_chat.add_argument("--max-seq-len", type=int, default=None, help="Override maximum sequence length")
    p_chat.add_argument("--max-tokens", type=int, default=64, help="Maximum generated tokens per turn")
    p_chat.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    p_chat.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff")
    p_chat.add_argument("--top-p", type=float, default=0.9, help="Nucleus top-p sampling cutoff")
    p_chat.add_argument("--system", default=None, help="Optional system prompt")
    p_chat.add_argument("--prompt", default=None, help="Non-interactive single-turn prompt")
    p_chat.add_argument("--seed", type=int, default=42, help="Sampling PRNG seed")
    _add_json_flag(p_chat)
    p_chat.set_defaults(func=_cmd_chat)

    p_ft = sub.add_parser("finetune", help="Fine-tune a CausalLM with QLoRA and save a .dit adapter")
    p_ft.add_argument("model", help="Path to .dit/.gguf/dir or HuggingFace repo ID")
    p_ft.add_argument("--data", required=True, help="Path to training dataset (.jsonl, .txt, or .bin)")
    p_ft.add_argument("--out", required=True, help="Output .dit LoRA adapter path")
    p_ft.add_argument("--lora-rank", type=int, default=8, help="LoRA adapter rank (default: 8)")
    p_ft.add_argument("--lora-alpha", type=float, default=16.0, help="LoRA scaling alpha (default: 16.0)")
    p_ft.add_argument("--target-modules", default=None, help="Comma-separated LoRA target projections")
    p_ft.add_argument("--quant", default="nf4", help="Base weight quantization (nf4, bf16, f16, f32, q8_0, q4_0, q4_k, q6_k, none)")
    p_ft.add_argument("--dtype", default="bf16", help="Load dtype for HF SafeTensors (bf16, f16, f32)")
    p_ft.add_argument("--optimizer", default="adamw8bit", choices=["adamw8bit", "adamw", "muon"], help="LoRA optimizer")
    p_ft.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate (default: 2e-4)")
    p_ft.add_argument("--min-lr", type=float, default=None, help="Optional minimum cosine decay LR")
    p_ft.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup steps")
    p_ft.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    p_ft.add_argument("--grad-clip", type=float, default=1.0, help="Global L2 grad norm clip (default: 1.0)")
    p_ft.add_argument("--checkpoint", dest="checkpoint", action="store_true", default=True, help="Enable activation checkpointing")
    p_ft.add_argument("--no-checkpoint", dest="checkpoint", action="store_false", help="Disable activation checkpointing")
    p_ft.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1)")
    p_ft.add_argument("--seq-len", type=int, default=256, help="Training sequence length (default: 256)")
    p_ft.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1)")
    p_ft.add_argument("--steps", type=int, default=50, help="Total optimization steps (default: 50)")
    p_ft.add_argument("--tokenizer", default=None, help="Optional tokenizer.json path")
    p_ft.add_argument("--device", default="auto", help="Target device")
    p_ft.add_argument("--save-safetensors", default=None, help="Optional .safetensors LoRA export path")
    p_ft.add_argument("--bin-dtype", default="u16", choices=["u16", "u32"], help="Token width for .bin datasets")
    p_ft.add_argument("--text-field", default=None, help="JSONL text field override")
    p_ft.add_argument("--seed", type=int, default=42, help="Random seed")
    _add_json_flag(p_ft)
    p_ft.set_defaults(func=_cmd_finetune)

    p_srv = sub.add_parser("serve", help="Serve a .dit/.gguf/HF model over lightweight HTTP")
    p_srv.add_argument("model", help="Path to .dit/.gguf/dir or HuggingFace repo ID")
    p_srv.add_argument("--openai", action="store_true", help="Enable OpenAI-compatible /v1/models and /v1/chat/completions")
    p_srv.add_argument("--tokenizer", default=None, help="Optional tokenizer.json path for OpenAI chat mode")
    p_srv.add_argument("--dtype", default="bf16", help="Load dtype for HF SafeTensors")
    p_srv.add_argument("--quant", default=None, help="Optional weight quantization for HF SafeTensors")
    p_srv.add_argument("--kv-dtype", default="f16", choices=["f32", "f16", "q8_0"], help="KV cache storage dtype")
    p_srv.add_argument("--max-seq-len", type=int, default=None, help="Override maximum sequence length")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_srv.add_argument("--device", default="auto", help="Target device")
    p_srv.set_defaults(func=_cmd_serve)

    p_mcp = sub.add_parser("mcp", help="Start zero-dependency OchreML MCP server over stdio")
    p_mcp.add_argument("--root", default=None, help="Allowed root directory for file operations")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_exp = sub.add_parser("explain", help="Explain a .dit model via feature importances or coefficients")
    p_exp.add_argument("model", help="Path to .dit model file")
    p_exp.add_argument("--top-k", type=int, default=None, help="Limit output to top-K features")
    _add_json_flag(p_exp)
    p_exp.set_defaults(func=_cmd_explain)

    p_diff = sub.add_parser("diff", help="Compare two .dit model files (metadata, size, and optional eval)")
    p_diff.add_argument("model_a", help="Path to first .dit model file")
    p_diff.add_argument("model_b", help="Path to second .dit model file")
    p_diff.add_argument("--data", default=None, help="Optional labeled dataset for side-by-side evaluation")
    p_diff.add_argument("--target", default=None, help="Target column name when --data is provided")
    p_diff.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    _add_json_flag(p_diff)
    p_diff.set_defaults(func=_cmd_diff)

    p_cat = sub.add_parser("catalog", help="Browse OchreML Classical ML, NN, and RL catalog")
    p_cat.add_argument(
        "--category",
        default="all",
        choices=["all", "classical", "nn", "rl"],
        help="Filter by category (default: all)",
    )
    p_cat.add_argument("--search", default=None, help="Optional case-insensitive substring filter")
    _add_json_flag(p_cat)
    p_cat.set_defaults(func=_cmd_catalog)

    p_export = sub.add_parser("export", help="Export a .dit model to ONNX, C99 header, or #![no_std] Rust")
    p_export.add_argument("model", help="Path to .dit model file")
    p_export.add_argument(
        "--format",
        required=True,
        choices=["onnx", "c-header", "rust-nostd"],
        help="Target export format",
    )
    p_export.add_argument("--out", required=True, help="Output file path (.onnx, .h, or .rs)")
    p_export.add_argument("--opset", type=int, default=15, help="ONNX opset version (default: 15)")
    p_export.add_argument("--prefix", default="ochreml", help="C symbol prefix for c-header export")
    _add_json_flag(p_export)
    p_export.set_defaults(func=_cmd_export)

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
