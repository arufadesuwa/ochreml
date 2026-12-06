"""
End-to-end JSON-RPC 2.0 roundtrip tests for `ochreml mcp` over stdio (＾▽＾).
"""

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def _write_clf_csv(path: Path, n: int = 36) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "target"])
        for i in range(n):
            if i % 2 == 0:
                w.writerow([2.0 + (i % 4) * 0.1, 1.5 + (i % 3) * 0.1, 0])
            else:
                w.writerow([-2.0 - (i % 4) * 0.1, -1.5 - (i % 3) * 0.1, 1])


def _run_mcp_session(root: Path, messages: List[Any]) -> List[Dict[str, Any]]:
    """Send newline-delimited JSON-RPC messages to `python -m ochreml mcp` and parse stdout."""
    payload_lines = [
        m if isinstance(m, str) else json.dumps(m)
        for m in messages
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "ochreml", "mcp", "--root", str(root)],
        input="\n".join(payload_lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    # Stdout must be 100% sterile JSON-RPC lines
    responses: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        responses.append(json.loads(line))
    return responses


def test_mcp_full_roundtrip_and_guardrails(tmp_path: Path):
    data_csv = tmp_path / "data.csv"
    _write_clf_csv(data_csv)

    messages: List[Any] = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "ochreml_device_info", "arguments": {}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "ochreml_dataset_profile",
                "arguments": {"path": "data.csv", "target": "target"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "ochreml_train",
                "arguments": {
                    "data_path": "data.csv",
                    "target": "target",
                    "model_name": "LogisticRegression",
                    "out_path": "model.dit",
                    "device": "cpu",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "ochreml_inspect_dit", "arguments": {"path": "model.dit"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "ochreml_verify_dit", "arguments": {"path": "model.dit"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "ochreml_predict",
                "arguments": {"model_path": "model.dit", "data_path": "data.csv", "target": "target"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "ochreml_eval",
                "arguments": {"model_path": "model.dit", "data_path": "data.csv", "target": "target"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "ochreml_compare",
                "arguments": {
                    "data_path": "data.csv",
                    "target": "target",
                    "cv": 3,
                    "device": "cpu",
                    "out_path": "winner.dit",
                },
            },
        },
        {"jsonrpc": "2.0", "id": 12, "method": "resources/list"},
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "resources/read",
            "params": {"uri": "ochreml://catalog/estimators"},
        },
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "resources/read",
            "params": {"uri": "ochreml://catalog/nn"},
        },
        # Guardrail 1: Path traversal outside --root must be rejected with isError=True
        {
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {"name": "ochreml_dataset_profile", "arguments": {"path": "../../etc/passwd"}},
        },
        # Guardrail 2: Non-.dit extension must be rejected with isError=True
        {
            "jsonrpc": "2.0",
            "id": 16,
            "method": "tools/call",
            "params": {
                "name": "ochreml_train",
                "arguments": {
                    "data_path": "data.csv",
                    "target": "target",
                    "model_name": "LogisticRegression",
                    "out_path": "model.pkl",
                },
            },
        },
        # Guardrail 3: Malformed JSON must not crash server
        "{not valid json",
        {"jsonrpc": "2.0", "id": 17, "method": "ping"},
    ]

    responses = _run_mcp_session(tmp_path, messages)
    by_id = {r["id"]: r for r in responses if r.get("id") is not None}

    # 1. initialize
    init_res = by_id[1]["result"]
    assert init_res["protocolVersion"] == "2024-11-05"
    assert "tools" in init_res["capabilities"]
    assert "resources" in init_res["capabilities"]
    assert init_res["serverInfo"]["name"] == "ochreml-mcp"

    # 2. ping
    assert by_id[2]["result"] == {}

    # 3. tools/list
    tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
    expected_tools = {
        "ochreml_device_info",
        "ochreml_dataset_profile",
        "ochreml_inspect_dit",
        "ochreml_verify_dit",
        "ochreml_train",
        "ochreml_predict",
        "ochreml_eval",
        "ochreml_compare",
        "ochreml_bench",
    }
    assert expected_tools.issubset(tool_names)

    # 4-11. tools/call results
    def _tool_payload(req_id: int) -> Dict[str, Any]:
        res = by_id[req_id]["result"]
        assert res["isError"] is False, f"Tool id={req_id} returned error: {res}"
        return json.loads(res["content"][0]["text"])

    assert "cpu" in _tool_payload(4)["available_devices"]
    assert _tool_payload(5)["n_rows"] == 36
    assert _tool_payload(6)["model_name"] == "LogisticRegression"
    assert _tool_payload(7)["tag"] == 38
    assert _tool_payload(8)["valid"] is True
    assert _tool_payload(9)["n_samples"] == 36
    assert _tool_payload(10)["metrics"]["accuracy"] >= 0.9
    cmp_payload = _tool_payload(11)
    assert cmp_payload["best_score"] >= 0.9
    assert (tmp_path / "winner.dit").exists()

    # 12-14. resources
    res_uris = {r["uri"] for r in by_id[12]["result"]["resources"]}
    assert res_uris == {
        "ochreml://catalog",
        "ochreml://catalog/estimators",
        "ochreml://catalog/nn",
        "ochreml://catalog/rl",
    }
    est_cat = json.loads(by_id[13]["result"]["contents"][0]["text"])
    assert "linear_model" in est_cat["estimators"]
    nn_cat = json.loads(by_id[14]["result"]["contents"][0]["text"])
    assert "transformer_and_lora" in nn_cat["nn"]

    # 15. Path traversal rejected cleanly
    assert by_id[15]["result"]["isError"] is True
    assert "escapes allowed MCP root" in by_id[15]["result"]["content"][0]["text"]

    # 16. Non-.dit extension rejected cleanly
    assert by_id[16]["result"]["isError"] is True
    assert ".dit" in by_id[16]["result"]["content"][0]["text"]

    # Parse error emitted for malformed JSON, and server stayed alive for id=17 ping
    parse_errors = [r for r in responses if r.get("id") is None and r.get("error", {}).get("code") == -32700]
    assert len(parse_errors) == 1
    assert by_id[17]["result"] == {}
