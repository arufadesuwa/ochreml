"""
OchreML Zero-Dependency Model Context Protocol (MCP) Server (`ochreml._mcp`) (＾▽＾)
Implements JSON-RPC 2.0 over stdio using Python stdlib only, backed by `ochreml._ops` (*≧ω≦*).
Stdout is strictly reserved for JSON-RPC frames; diagnostic logs go to stderr when OCHREML_DEBUG=1.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import ochreml
from . import _ops

_PROTOCOL_VERSION = "2024-11-05"

_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "ochreml_device_info",
        "description": "Probe host CPU, RAM, CUDA/Multi-GPU, wgpu, and TPU PJRT hardware capabilities.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "ochreml_dataset_profile",
        "description": "Profile a CSV/TSV/Parquet dataset: rows, columns, types, missing values, and target distribution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to dataset file"},
                "target": {"type": "string", "description": "Optional target column name"},
                "max_rows": {"type": "integer", "description": "Optional maximum rows to scan"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "ochreml_inspect_dit",
        "description": "Inspect a .dit binary model header (DIT\\x01), model tag, size, and parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to .dit model file"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "ochreml_verify_dit",
        "description": "Verify that a .dit model file is valid, non-corrupt, and loads cleanly.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to .dit model file"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "ochreml_train",
        "description": "Train an OchreML Classical ML estimator (or nn.Sequential) and save to a .dit file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "data_path": {"type": "string", "description": "Path to training dataset"},
                "target": {"type": "string", "description": "Target column name"},
                "model_name": {"type": "string", "description": "Estimator name (e.g. Ridge, RandomForestClassifier, Sequential)"},
                "out_path": {"type": "string", "description": "Output .dit model file path"},
                "device": {"type": "string", "default": "auto"},
                "task": {"type": "string", "enum": ["auto", "classification", "regression"], "default": "auto"},
                "params": {"type": "object", "description": "Optional estimator hyperparameters"},
                "stream": {"type": "boolean", "default": False},
            },
            "required": ["data_path", "target", "model_name", "out_path"],
        },
    },
    {
        "name": "ochreml_predict",
        "description": "Run predictions using a saved .dit model on a CSV/Parquet dataset.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string", "description": "Path to .dit model file"},
                "data_path": {"type": "string", "description": "Path to input dataset"},
                "out_path": {"type": "string", "description": "Optional output CSV/JSON path"},
                "target": {"type": "string", "description": "Optional target column to exclude if present"},
                "id_column": {"type": "string", "description": "Optional ID column from input dataset to include in output CSV/JSON"},
                "include_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of input columns to carry over to output CSV/JSON",
                },
                "pred_col": {"type": "string", "default": "prediction", "description": "Name of the prediction column in output CSV/JSON"},
                "as_int": {"type": "boolean", "default": False, "description": "Format predictions as integers (useful for classification submissions)"},
            },
            "required": ["model_path", "data_path"],
        },
    },
    {
        "name": "ochreml_eval",
        "description": "Evaluate a saved .dit model on labeled data (accuracy/f1/logloss or r2/rmse/mae).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string", "description": "Path to .dit model file"},
                "data_path": {"type": "string", "description": "Path to labeled dataset"},
                "target": {"type": "string", "description": "Target column name"},
                "task": {"type": "string", "enum": ["auto", "classification", "regression"], "default": "auto"},
            },
            "required": ["model_path", "data_path", "target"],
        },
    },
    {
        "name": "ochreml_compare",
        "description": "Lightweight AutoML: cross-validate top OchreML estimators and optionally save the winner to .dit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "data_path": {"type": "string", "description": "Path to dataset"},
                "target": {"type": "string", "description": "Target column name"},
                "task": {"type": "string", "enum": ["auto", "classification", "regression"], "default": "auto"},
                "device": {"type": "string", "default": "auto"},
                "cv": {"type": "integer", "default": 3},
                "out_path": {"type": "string", "description": "Optional .dit path for winning model"},
            },
            "required": ["data_path", "target"],
        },
    },
    {
        "name": "ochreml_bench",
        "description": "Run a fast synthetic benchmark across core OchreML workloads on the selected device.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "default": "auto"},
            },
        },
    },
    {
        "name": "ochreml_llm_generate",
        "description": "Generate text from a .dit, .gguf, or local SafeTensors CausalLM directory contained within --root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Path to .dit/.gguf file or SafeTensors directory inside --root"},
                "prompt": {"type": "string", "description": "User prompt text (required if messages is omitted)"},
                "messages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["role", "content"],
                    },
                    "description": "Optional list of chat messages",
                },
                "tokenizer_path": {"type": "string", "description": "Optional path to tokenizer.json inside --root"},
                "system": {"type": "string", "description": "Optional system prompt"},
                "device": {"type": "string", "default": "auto"},
                "dtype": {"type": "string", "default": "bf16"},
                "quant": {"type": "string", "description": "Optional weight quantization (nf4, f16, bf16, q8_0, q4_0, q4_k, q6_k)"},
                "kv_dtype": {"type": "string", "enum": ["f32", "f16", "q8_0"], "default": "f16"},
                "max_seq_len": {"type": "integer"},
                "max_tokens": {"type": "integer", "default": 64},
                "temperature": {"type": "number", "default": 0.7},
                "top_k": {"type": "integer", "default": 40},
                "top_p": {"type": "number", "default": 0.9},
                "seed": {"type": "integer", "default": 42},
            },
            "required": ["model"],
        },
    },
    {
        "name": "ochreml_llm_finetune",
        "description": "Fine-tune a .dit, .gguf, or local SafeTensors CausalLM with QLoRA and save a .dit adapter inside --root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Path to .dit/.gguf file or SafeTensors directory inside --root"},
                "data_path": {"type": "string", "description": "Path to .jsonl, .txt, or .bin corpus inside --root"},
                "out_path": {"type": "string", "description": "Output .dit LoRA adapter path inside --root"},
                "lora_rank": {"type": "integer", "default": 8},
                "lora_alpha": {"type": "number", "default": 16.0},
                "target_modules": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of target projection names",
                },
                "quant": {"type": "string", "default": "nf4", "description": "Weight quantization (nf4, bf16, f16, f32, q8_0, q4_0, q4_k, q6_k, none)"},
                "dtype": {"type": "string", "default": "bf16"},
                "optimizer": {"type": "string", "enum": ["adamw8bit", "adamw", "muon"], "default": "adamw8bit"},
                "lr": {"type": "number", "default": 2e-4},
                "min_lr": {"type": "number"},
                "warmup_steps": {"type": "integer", "default": 0},
                "weight_decay": {"type": "number", "default": 0.01},
                "grad_clip": {"type": "number", "default": 1.0},
                "checkpoint": {"type": "boolean", "default": True},
                "grad_accum_steps": {"type": "integer", "default": 1},
                "seq_len": {"type": "integer", "default": 256},
                "batch_size": {"type": "integer", "default": 1},
                "steps": {"type": "integer", "default": 50},
                "tokenizer_path": {"type": "string", "description": "Optional path to tokenizer.json inside --root"},
                "device": {"type": "string", "default": "auto"},
                "max_seq_len": {"type": "integer"},
                "text_field": {"type": "string"},
                "bin_dtype": {"type": "string", "enum": ["u16", "u32"], "default": "u16"},
                "seed": {"type": "integer", "default": 42},
                "save_safetensors": {"type": "string", "description": "Optional .safetensors export path inside --root"},
            },
            "required": ["model", "data_path", "out_path"],
        },
    },
    {
        "name": "ochreml_explain",
        "description": "Explain a fitted .dit model by returning ranked feature importances or coefficients (using feature_names_in_ when available).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to .dit model file inside --root"},
                "top_k": {"type": "integer", "description": "Optional limit on number of top features returned"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "ochreml_diff_dit",
        "description": "Compare two .dit models across model type, tag, size, metadata/hyperparameters, and optional side-by-side dataset evaluation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path_a": {"type": "string", "description": "Path to first .dit model inside --root"},
                "path_b": {"type": "string", "description": "Path to second .dit model inside --root"},
                "data_path": {"type": "string", "description": "Optional labeled dataset path inside --root"},
                "target": {"type": "string", "description": "Optional target column name (required with data_path)"},
                "task": {"type": "string", "enum": ["auto", "classification", "regression"], "default": "auto"},
            },
            "required": ["path_a", "path_b"],
        },
    },
    {
        "name": "ochreml_export",
        "description": "Export a .dit model to ONNX (.onnx), zero-heap C99 header (c-header), or #![no_std] Rust (rust-nostd) inside --root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string", "description": "Path to source .dit model inside --root"},
                "format": {"type": "string", "enum": ["onnx", "c-header", "rust-nostd"]},
                "out_path": {"type": "string", "description": "Destination output file path inside --root"},
                "opset": {"type": "integer", "default": 15},
                "prefix": {"type": "string", "default": "ochreml"},
            },
            "required": ["model_path", "format", "out_path"],
        },
    },
]

_RESOURCES_LIST: List[Dict[str, Any]] = [
    {
        "uri": "ochreml://catalog",
        "name": "OchreML Full API Catalog",
        "description": "Complete catalog of OchreML Classical ML estimators, ochreml.nn deep learning modules, and ochreml.rl reinforcement learning agents (TAG 110-123).",
        "mimeType": "application/json",
    },
    {
        "uri": "ochreml://catalog/estimators",
        "name": "OchreML Classical ML Estimators Catalog",
        "description": "Concise catalog of all OchreML Classical ML estimators, categories, and core parameters.",
        "mimeType": "application/json",
    },
    {
        "uri": "ochreml://catalog/nn",
        "name": "OchreML Deep Learning (ochreml.nn) Catalog",
        "description": "Concise catalog of ochreml.nn modules, activations, optimizers, Transformer/LLM, and LoRA APIs.",
        "mimeType": "application/json",
    },
    {
        "uri": "ochreml://catalog/rl",
        "name": "OchreML Reinforcement Learning (ochreml.rl) Catalog",
        "description": "Concise catalog of ochreml.rl environments, bandits, tabular TD agents, experience buffers, and deep RL agents (DQN/PPO/SAC/TD3).",
        "mimeType": "application/json",
    },
]


def _debug(msg: str) -> None:
    if os.environ.get("OCHREML_DEBUG") == "1":
        sys.stderr.write(f"[ochreml mcp] {msg}\n")
        sys.stderr.flush()


class OchreMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 server with path containment & .dit guardrails (o´∀｀o)."""

    def __init__(self, root_dir: Optional[str] = None) -> None:
        raw_root = root_dir or os.environ.get("OCHREML_MCP_ROOT") or os.getcwd()
        self.root = Path(raw_root).resolve()

    def _resolve_contained(self, raw_path: str, require_dit: bool = False) -> str:
        """Resolve a path within self.root and reject any path traversal outside root ( >_< )."""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Path must be a non-empty string ( >_< )")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError:
            raise PermissionError(
                f"Access denied: path '{raw_path}' escapes allowed MCP root '{self.root}' ( >_< )"
            )
        resolved_str = str(resolved)
        if require_dit:
            ochreml._validate_dit_path(resolved_str)
        return resolved_str

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "ochreml_device_info":
            return _ops.op_device_info()

        if name == "ochreml_dataset_profile":
            path = self._resolve_contained(args["path"])
            return _ops.op_dataset_profile(
                path=path,
                target=args.get("target"),
                max_rows=args.get("max_rows"),
            )

        if name == "ochreml_inspect_dit":
            path = self._resolve_contained(args["path"], require_dit=True)
            return _ops.op_inspect_dit(path)

        if name == "ochreml_verify_dit":
            path = self._resolve_contained(args["path"], require_dit=True)
            return _ops.op_verify_dit(path)

        if name == "ochreml_train":
            data_path = self._resolve_contained(args["data_path"])
            out_path = self._resolve_contained(args["out_path"], require_dit=True)
            return _ops.op_train(
                data_path=data_path,
                target=args["target"],
                model_name=args["model_name"],
                out_path=out_path,
                device=args.get("device", "auto"),
                task=args.get("task", "auto"),
                params=args.get("params"),
                stream=bool(args.get("stream", False)),
            )

        if name == "ochreml_predict":
            model_path = self._resolve_contained(args["model_path"], require_dit=True)
            data_path = self._resolve_contained(args["data_path"])
            out_path = (
                self._resolve_contained(args["out_path"])
                if args.get("out_path") is not None
                else None
            )
            return _ops.op_predict(
                model_path=model_path,
                data_path=data_path,
                out_path=out_path,
                target=args.get("target"),
                id_column=args.get("id_column"),
                include_columns=args.get("include_columns"),
                pred_col=args.get("pred_col", "prediction"),
                as_int=bool(args.get("as_int", False)),
            )

        if name == "ochreml_eval":
            model_path = self._resolve_contained(args["model_path"], require_dit=True)
            data_path = self._resolve_contained(args["data_path"])
            return _ops.op_eval(
                model_path=model_path,
                data_path=data_path,
                target=args["target"],
                task=args.get("task", "auto"),
            )

        if name == "ochreml_compare":
            data_path = self._resolve_contained(args["data_path"])
            out_path = (
                self._resolve_contained(args["out_path"], require_dit=True)
                if args.get("out_path") is not None
                else None
            )
            return _ops.op_compare(
                data_path=data_path,
                target=args["target"],
                task=args.get("task", "auto"),
                device=args.get("device", "auto"),
                cv=int(args.get("cv", 3)),
                out_path=out_path,
            )

        if name == "ochreml_bench":
            return _ops.op_bench(device=args.get("device", "auto"))

        if name == "ochreml_llm_generate":
            model_path = self._resolve_contained(args["model"])
            tok_path = (
                self._resolve_contained(args["tokenizer_path"])
                if args.get("tokenizer_path") is not None
                else None
            )
            return _ops.op_llm_generate(
                model_ref=model_path,
                prompt=args.get("prompt"),
                messages=args.get("messages"),
                tokenizer_path=tok_path,
                device=args.get("device", "auto"),
                dtype=args.get("dtype", "bf16"),
                quant=args.get("quant"),
                max_seq_len=args.get("max_seq_len"),
                max_tokens=int(args.get("max_tokens", 64)),
                temperature=float(args.get("temperature", 0.7)),
                top_k=int(args.get("top_k", 40)),
                top_p=float(args.get("top_p", 0.9)),
                kv_dtype=args.get("kv_dtype", "f16"),
                seed=int(args.get("seed", 42)),
                system=args.get("system"),
            )

        if name == "ochreml_llm_finetune":
            model_path = self._resolve_contained(args["model"])
            data_path = self._resolve_contained(args["data_path"])
            out_path = self._resolve_contained(args["out_path"], require_dit=True)
            tok_path = (
                self._resolve_contained(args["tokenizer_path"])
                if args.get("tokenizer_path") is not None
                else None
            )
            st_path = (
                self._resolve_contained(args["save_safetensors"])
                if args.get("save_safetensors") is not None
                else None
            )
            return _ops.op_llm_finetune(
                model_ref=model_path,
                data_path=data_path,
                out_path=out_path,
                lora_rank=int(args.get("lora_rank", 8)),
                lora_alpha=float(args.get("lora_alpha", 16.0)),
                target_modules=args.get("target_modules"),
                quant=args.get("quant", "nf4"),
                dtype=args.get("dtype", "bf16"),
                optimizer=args.get("optimizer", "adamw8bit"),
                lr=float(args.get("lr", 2e-4)),
                min_lr=args.get("min_lr"),
                warmup_steps=int(args.get("warmup_steps", 0)),
                weight_decay=float(args.get("weight_decay", 0.01)),
                grad_clip=args.get("grad_clip", 1.0),
                checkpoint=bool(args.get("checkpoint", True)),
                grad_accum_steps=int(args.get("grad_accum_steps", 1)),
                seq_len=int(args.get("seq_len", 256)),
                batch_size=int(args.get("batch_size", 1)),
                steps=int(args.get("steps", 50)),
                tokenizer_path=tok_path,
                device=args.get("device", "auto"),
                max_seq_len=args.get("max_seq_len"),
                text_field=args.get("text_field"),
                bin_dtype=args.get("bin_dtype", "u16"),
                seed=int(args.get("seed", 42)),
                save_safetensors=st_path,
                progress_cb=None,
            )

        if name == "ochreml_explain":
            model_path = self._resolve_contained(args["path"], require_dit=True)
            top_k = int(args["top_k"]) if args.get("top_k") is not None else None
            return _ops.op_explain(model_path, top_k=top_k)

        if name == "ochreml_diff_dit":
            path_a = self._resolve_contained(args["path_a"], require_dit=True)
            path_b = self._resolve_contained(args["path_b"], require_dit=True)
            data_path = (
                self._resolve_contained(args["data_path"])
                if args.get("data_path") is not None
                else None
            )
            return _ops.op_diff_dit(
                path_a=path_a,
                path_b=path_b,
                data_path=data_path,
                target=args.get("target"),
                task=args.get("task", "auto"),
            )

        if name == "ochreml_export":
            model_path = self._resolve_contained(args["model_path"], require_dit=True)
            out_path = self._resolve_contained(args["out_path"])
            return _ops.op_export(
                model_path=model_path,
                fmt=args["format"],
                out_path=out_path,
                opset=int(args.get("opset", 15)),
                prefix=str(args.get("prefix", "ochreml")),
            )

        raise ValueError(f"Unknown MCP tool '{name}' ( >_< )")

    def handle_request(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 request dict and return a response dict (or None for notifications)."""
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        # Notifications carry no id and expect no reply
        if method == "notifications/initialized" or (req_id is None and isinstance(method, str) and method.startswith("notifications/")):
            _debug(f"Received notification: {method}")
            return None

        if not isinstance(method, str):
            return self._err(req_id, -32600, "Invalid Request: missing 'method'")

        try:
            if method == "initialize":
                return self._ok(
                    req_id,
                    {
                        "protocolVersion": _PROTOCOL_VERSION,
                        "capabilities": {"tools": {}, "resources": {}},
                        "serverInfo": {"name": "ochreml-mcp", "version": ochreml.__version__},
                    },
                )

            if method == "ping":
                return self._ok(req_id, {})

            if method == "tools/list":
                return self._ok(req_id, {"tools": _TOOLS_SCHEMA})

            if method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments") or {}
                if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                    return self._err(req_id, -32602, "Invalid params for tools/call")
                try:
                    result = self._dispatch_tool(tool_name, tool_args)
                    return self._ok(
                        req_id,
                        {
                            "content": [{"type": "text", "text": json.dumps(result, default=str)}],
                            "isError": False,
                        },
                    )
                except Exception as exc:
                    _debug(f"Tool '{tool_name}' failed: {exc}")
                    return self._ok(
                        req_id,
                        {
                            "content": [
                                {"type": "text", "text": json.dumps({"error": str(exc)})}
                            ],
                            "isError": True,
                        },
                    )

            if method == "resources/list":
                return self._ok(req_id, {"resources": _RESOURCES_LIST})

            if method == "resources/read":
                uri = params.get("uri")
                catalog = _ops.op_catalog()
                if uri == "ochreml://catalog":
                    payload = catalog
                elif uri == "ochreml://catalog/estimators":
                    payload = {
                        "version": catalog["version"],
                        "persistence": catalog["persistence"],
                        "estimators": catalog["estimators"],
                    }
                elif uri == "ochreml://catalog/nn":
                    payload = {
                        "version": catalog["version"],
                        "persistence": catalog["persistence"],
                        "nn": catalog["nn"],
                    }
                elif uri == "ochreml://catalog/rl":
                    payload = {
                        "version": catalog["version"],
                        "persistence": catalog["persistence"],
                        "rl": catalog["rl"],
                    }
                else:
                    return self._err(req_id, -32602, f"Unknown resource URI: {uri!r}")
                return self._ok(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(payload),
                            }
                        ]
                    },
                )

            return self._err(req_id, -32601, f"Method not found: {method!r}")
        except Exception as exc:
            _debug(f"Unhandled error in '{method}': {exc}")
            return self._err(req_id, -32603, f"Internal error: {exc}")

    @staticmethod
    def _ok(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def run_stdio_server(root_dir: Optional[str] = None) -> int:
    """Run the OchreML MCP server over stdin/stdout line-delimited JSON-RPC 2.0 (＾▽＾)."""
    server = OchreMCPServer(root_dir=root_dir)
    _debug(f"Started OchreML MCP server (root={server.root})")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                resp: Optional[Dict[str, Any]] = server._err(None, -32600, "Invalid Request: expected JSON object")
            else:
                resp = server.handle_request(req)
        except json.JSONDecodeError as exc:
            resp = server._err(None, -32700, f"Parse error: {exc}")
        except Exception as exc:
            resp = server._err(None, -32603, f"Internal error: {exc}")

        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":"), default=str) + "\n")
            sys.stdout.flush()

    _debug("EOF on stdin, shutting down OchreML MCP server")
    return 0
