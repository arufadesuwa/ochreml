"""
Comprehensive end-to-end tests for OchreML LLM Inference, Quantization, Tokenization,
SafeTensors, GGUF v3, Streaming TAG 103 .dit, CLI `chat`, OpenAI `serve`, and MCP (＾▽＾).
"""

from __future__ import annotations

import http.client
import json
import math
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

import ochreml
from ochreml import _ops, nn


# ---------------------------------------------------------------------------
# Pure-Python Binary Builders for Synthetic SafeTensors & GGUF v3 Fixtures
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16) & 0xFFFF


def _encode_bf16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(_f32_to_bf16_u16(v) for v in vals))


def _encode_f16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *(float(v) for v in vals))


def _encode_f32_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))


def _det_values(n: int, seed: int = 1, scale: float = 0.08) -> List[float]:
    return [scale * math.sin((i + 1) * 0.17 + seed * 0.73) for i in range(n)]


def _write_safetensors_file(
    path: Path, tensors: Sequence[Tuple[str, str, Sequence[int], bytes]]
) -> None:
    header: Dict[str, Any] = {}
    offset = 0
    chunks: List[bytes] = []
    for name, dtype, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def _encode_q8_0_bytes(vals: Sequence[float]) -> bytes:
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i : i + 32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0 if amax > 0.0 else 0.0
        out += struct.pack("<e", d)
        if d == 0.0:
            out += b"\x00" * 32
        else:
            inv = 1.0 / d
            quants = [max(-127, min(127, int(round(x * inv)))) for x in blk]
            out += struct.pack("<32b", *quants)
    return bytes(out)


def _encode_q4_0_bytes(vals: Sequence[float]) -> bytes:
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i : i + 32]
        amax = max(abs(x) for x in blk)
        d = amax / 7.0 if amax > 0.0 else 0.0
        out += struct.pack("<e", d)
        if d == 0.0:
            out += b"\x88" * 16
        else:
            inv = 1.0 / d
            qs = bytearray(16)
            for j in range(16):
                q0 = max(0, min(15, int(round(blk[j] * inv)) + 8))
                q1 = max(0, min(15, int(round(blk[j + 16] * inv)) + 8))
                qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            out += qs
    return bytes(out)


def _encode_q4_k_zero_bytes(n_elems: int) -> bytes:
    assert n_elems % 256 == 0
    n_blocks = n_elems // 256
    block = struct.pack("<ee", 0.01, 0.0) + b"\x00" * 12 + b"\x11" * 128
    return block * n_blocks


def _encode_q6_k_zero_bytes(n_elems: int) -> bytes:
    assert n_elems % 256 == 0
    n_blocks = n_elems // 256
    block = b"\x11" * 128 + b"\x00" * 64 + b"\x01" * 16 + struct.pack("<e", 0.01)
    return block * n_blocks


def _write_bytelevel_tokenizer_json(path: Path, vocab_size: int = 320) -> None:
    """Create a valid GPT-2/ChatML byte-level tokenizer.json covering all 256 bytes."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs)}

    vocab: Dict[str, int] = {}
    for b in range(256):
        vocab[byte_to_char[b]] = b
    merges: List[str] = []
    # Add a few common merges: 'h'+'e' -> 'he', 'l'+'l' -> 'll', 'he'+'ll' -> 'hell', 'hell'+'o' -> 'hello'
    idx = 256
    for a, b_tok, merged in [
        ("h", "e", "he"),
        ("l", "l", "ll"),
        ("he", "ll", "hell"),
        ("hell", "o", "hello"),
    ]:
        vocab[merged] = idx
        merges.append(f"{a} {b_tok}")
        idx += 1

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    added_tokens = []
    for sp in specials:
        vocab[sp] = idx
        added_tokens.append({"id": idx, "content": sp, "special": True})
        idx += 1
    while idx < vocab_size:
        vocab[f"<pad_{idx}>"] = idx
        idx += 1

    tok_obj = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
    }
    path.write_text(json.dumps(tok_obj), encoding="utf-8")


def _build_hf_safetensors_dir(
    out_dir: Path,
    *,
    vocab_size: int = 320,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: Optional[int] = None,
    intermediate_size: int = 128,
    dtype_str: str = "BF16",
    tie_word_embeddings: bool = True,
    qkv_bias: bool = False,
    qk_norm: bool = False,
    rope_scaling: Optional[Dict[str, Any]] = None,
    sharded: bool = False,
    with_tokenizer: bool = True,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_head_dim = head_dim if head_dim is not None else (hidden_size // num_heads)
    q_out_dim = num_heads * eff_head_dim
    kv_out_dim = num_kv_heads * eff_head_dim

    cfg: Dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": 256,
        "rope_theta": 500000.0 if rope_scaling else 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": tie_word_embeddings,
        "attention_bias": qkv_bias,
        "eos_token_id": [vocab_size - 1] if with_tokenizer else 2,
    }
    if head_dim is not None:
        cfg["head_dim"] = head_dim
    if rope_scaling is not None:
        cfg["rope_scaling"] = rope_scaling
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    if with_tokenizer:
        _write_bytelevel_tokenizer_json(out_dir / "tokenizer.json", vocab_size=vocab_size)

    enc = _encode_bf16_bytes if dtype_str == "BF16" else _encode_f16_bytes
    tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        (
            "model.embed_tokens.weight",
            dtype_str,
            [vocab_size, hidden_size],
            enc(_det_values(vocab_size * hidden_size, seed=1)),
        )
    ]
    for l in range(num_layers):
        p = f"model.layers.{l}"
        tensors.append((f"{p}.input_layernorm.weight", dtype_str, [hidden_size], enc([1.0] * hidden_size)))
        tensors.append(
            (
                f"{p}.self_attn.q_proj.weight",
                dtype_str,
                [q_out_dim, hidden_size],
                enc(_det_values(q_out_dim * hidden_size, seed=10 + l)),
            )
        )
        tensors.append(
            (
                f"{p}.self_attn.k_proj.weight",
                dtype_str,
                [kv_out_dim, hidden_size],
                enc(_det_values(kv_out_dim * hidden_size, seed=20 + l)),
            )
        )
        tensors.append(
            (
                f"{p}.self_attn.v_proj.weight",
                dtype_str,
                [kv_out_dim, hidden_size],
                enc(_det_values(kv_out_dim * hidden_size, seed=30 + l)),
            )
        )
        tensors.append(
            (
                f"{p}.self_attn.o_proj.weight",
                dtype_str,
                [hidden_size, q_out_dim],
                enc(_det_values(hidden_size * q_out_dim, seed=40 + l)),
            )
        )
        if qkv_bias:
            tensors.append((f"{p}.self_attn.q_proj.bias", dtype_str, [q_out_dim], enc(_det_values(q_out_dim, seed=50 + l))))
            tensors.append((f"{p}.self_attn.k_proj.bias", dtype_str, [kv_out_dim], enc(_det_values(kv_out_dim, seed=51 + l))))
            tensors.append((f"{p}.self_attn.v_proj.bias", dtype_str, [kv_out_dim], enc(_det_values(kv_out_dim, seed=52 + l))))
        if qk_norm:
            tensors.append((f"{p}.self_attn.q_norm.weight", dtype_str, [eff_head_dim], enc([1.0] * eff_head_dim)))
            tensors.append((f"{p}.self_attn.k_norm.weight", dtype_str, [eff_head_dim], enc([1.0] * eff_head_dim)))
        tensors.append((f"{p}.post_attention_layernorm.weight", dtype_str, [hidden_size], enc([1.0] * hidden_size)))
        tensors.append(
            (
                f"{p}.mlp.gate_proj.weight",
                dtype_str,
                [intermediate_size, hidden_size],
                enc(_det_values(intermediate_size * hidden_size, seed=60 + l)),
            )
        )
        tensors.append(
            (
                f"{p}.mlp.up_proj.weight",
                dtype_str,
                [intermediate_size, hidden_size],
                enc(_det_values(intermediate_size * hidden_size, seed=70 + l)),
            )
        )
        tensors.append(
            (
                f"{p}.mlp.down_proj.weight",
                dtype_str,
                [hidden_size, intermediate_size],
                enc(_det_values(hidden_size * intermediate_size, seed=80 + l)),
            )
        )

    tensors.append(("model.norm.weight", dtype_str, [hidden_size], enc([1.0] * hidden_size)))
    if not tie_word_embeddings:
        tensors.append(
            (
                "lm_head.weight",
                dtype_str,
                [vocab_size, hidden_size],
                enc(_det_values(vocab_size * hidden_size, seed=99)),
            )
        )

    if not sharded:
        _write_safetensors_file(out_dir / "model.safetensors", tensors)
    else:
        mid = len(tensors) // 2
        s1 = "model-00001-of-00002.safetensors"
        s2 = "model-00002-of-00002.safetensors"
        _write_safetensors_file(out_dir / s1, tensors[:mid])
        _write_safetensors_file(out_dir / s2, tensors[mid:])
        weight_map = {t[0]: s1 for t in tensors[:mid]}
        weight_map.update({t[0]: s2 for t in tensors[mid:]})
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}),
            encoding="utf-8",
        )
    return out_dir


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_kv(key: str, val_type: int, val_bytes: bytes) -> bytes:
    return _pack_gguf_str(key) + struct.pack("<I", val_type) + val_bytes


def _write_synthetic_gguf_v3(
    path: Path,
    *,
    matrix_ggml_type: int,
    arch: str = "llama",
    vocab_size: int = 280,
    d_model: int = 256,
    ffn_hidden_dim: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 1,
) -> None:
    """Write a valid GGUF v3 file with embedded tokenizer and quantized tensors."""
    # GGUF KV value type codes: 4=u32, 6=f32, 8=str, 9=array
    tokens = [chr(0x2581) + f"t{i}" if i >= 4 else ["<unk>", "<s>", "</s>", "hello"][i] for i in range(vocab_size)]
    tokens[4] = chr(0x2581) + "world"
    tokens[5] = "<0x0A>"
    tokens[6] = "hi"

    kvs: List[bytes] = [
        _pack_gguf_kv("general.architecture", 8, _pack_gguf_str(arch)),
        _pack_gguf_kv("general.alignment", 4, struct.pack("<I", 32)),
        _pack_gguf_kv(f"{arch}.embedding_length", 4, struct.pack("<I", d_model)),
        _pack_gguf_kv(f"{arch}.block_count", 4, struct.pack("<I", num_layers)),
        _pack_gguf_kv(f"{arch}.attention.head_count", 4, struct.pack("<I", num_heads)),
        _pack_gguf_kv(f"{arch}.attention.head_count_kv", 4, struct.pack("<I", num_kv_heads)),
        _pack_gguf_kv(f"{arch}.feed_forward_length", 4, struct.pack("<I", ffn_hidden_dim)),
        _pack_gguf_kv(f"{arch}.context_length", 4, struct.pack("<I", 128)),
        _pack_gguf_kv(f"{arch}.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        _pack_gguf_kv(f"{arch}.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        _pack_gguf_kv("tokenizer.ggml.model", 8, _pack_gguf_str("llama")),
        _pack_gguf_kv(
            "tokenizer.ggml.tokens",
            9,
            struct.pack("<IQ", 8, len(tokens)) + b"".join(_pack_gguf_str(t) for t in tokens),
        ),
        _pack_gguf_kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
        _pack_gguf_kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        _pack_gguf_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]

    def _encode_mat(rows: int, cols: int, seed: int) -> bytes:
        n = rows * cols
        if matrix_ggml_type == 1:  # F16
            return _encode_f16_bytes(_det_values(n, seed=seed))
        if matrix_ggml_type == 8:  # Q8_0
            return _encode_q8_0_bytes(_det_values(n, seed=seed))
        if matrix_ggml_type == 2:  # Q4_0
            return _encode_q4_0_bytes(_det_values(n, seed=seed))
        if matrix_ggml_type == 12:  # Q4_K
            return _encode_q4_k_zero_bytes(n)
        if matrix_ggml_type == 14:  # Q6_K
            return _encode_q6_k_zero_bytes(n)
        return _encode_f32_bytes(_det_values(n, seed=seed))

    head_dim = d_model // num_heads
    kv_dim = num_kv_heads * head_dim
    # GGUF dims are [cols, rows] (ne0, ne1)
    tensors: List[Tuple[str, Sequence[int], int, bytes]] = [
        ("token_embd.weight", [d_model, vocab_size], 1, _encode_f16_bytes(_det_values(vocab_size * d_model, seed=1))),
    ]
    for l in range(num_layers):
        p = f"blk.{l}"
        tensors.extend(
            [
                (f"{p}.attn_norm.weight", [d_model], 0, _encode_f32_bytes([1.0] * d_model)),
                (f"{p}.attn_q.weight", [d_model, d_model], matrix_ggml_type, _encode_mat(d_model, d_model, 10 + l)),
                (f"{p}.attn_k.weight", [d_model, kv_dim], matrix_ggml_type, _encode_mat(kv_dim, d_model, 20 + l)),
                (f"{p}.attn_v.weight", [d_model, kv_dim], matrix_ggml_type, _encode_mat(kv_dim, d_model, 30 + l)),
                (f"{p}.attn_output.weight", [d_model, d_model], matrix_ggml_type, _encode_mat(d_model, d_model, 40 + l)),
                (f"{p}.ffn_norm.weight", [d_model], 0, _encode_f32_bytes([1.0] * d_model)),
                (f"{p}.ffn_gate.weight", [d_model, ffn_hidden_dim], matrix_ggml_type, _encode_mat(ffn_hidden_dim, d_model, 50 + l)),
                (f"{p}.ffn_up.weight", [d_model, ffn_hidden_dim], matrix_ggml_type, _encode_mat(ffn_hidden_dim, d_model, 60 + l)),
                (f"{p}.ffn_down.weight", [ffn_hidden_dim, d_model], matrix_ggml_type, _encode_mat(d_model, ffn_hidden_dim, 70 + l)),
            ]
        )
    tensors.append(("output_norm.weight", [d_model], 0, _encode_f32_bytes([1.0] * d_model)))

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    tensor_infos = bytearray()
    data_blob = bytearray()
    for name, dims, ggml_type, raw in tensors:
        pad = (-len(data_blob)) % 32
        data_blob += b"\x00" * pad
        rel_off = len(data_blob)
        data_blob += raw
        tensor_infos += _pack_gguf_str(name)
        tensor_infos += struct.pack("<I", len(dims))
        for d in dims:
            tensor_infos += struct.pack("<Q", d)
        tensor_infos += struct.pack("<IQ", ggml_type, rel_off)

    header += tensor_infos
    pad_data = (-len(header)) % 32
    header += b"\x00" * pad_data
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(data_blob)


# ---------------------------------------------------------------------------
# 1. SafeTensors (BF16/F16, Tied, Qwen2 Bias, Qwen3 QK-Norm, Llama3, Sharded, Quant Fallback)
# ---------------------------------------------------------------------------


def test_safetensors_variants_sharded_and_quant_fallback(tmp_path: Path, capsys):
    # (a) SmolLM2-like BF16 tied embeddings + sharded safetensors + zero stdout
    sharded_dir = _build_hf_safetensors_dir(
        tmp_path / "sharded_bf16",
        vocab_size=320,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
        dtype_str="BF16",
        tie_word_embeddings=True,
        sharded=True,
    )
    lm = nn.CausalLM.from_pretrained(str(sharded_dir), dtype="bf16", kv_dtype="f16", device="cpu")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert lm.tie_word_embeddings is True
    assert lm.tokenizer is not None
    out = lm.generate([1, 2, 3], max_new_tokens=4, temperature=0.0, seed=7)
    assert len(out) == 7

    # (b) Qwen2.5 F16 + QKV bias + untied lm_head
    qwen2_dir = _build_hf_safetensors_dir(
        tmp_path / "qwen2_f16",
        dtype_str="F16",
        tie_word_embeddings=False,
        qkv_bias=True,
    )
    lm_q2 = nn.CausalLM.from_pretrained(str(qwen2_dir), dtype="f16", device="cpu")
    assert lm_q2.tie_word_embeddings is False
    assert len(lm_q2.generate([1, 2], max_new_tokens=3, temperature=0.0)) == 5

    # (c) Qwen3 QK-Norm + custom head_dim (num_heads * head_dim = 4 * 24 = 96 != hidden_size 64)
    qwen3_dir = _build_hf_safetensors_dir(
        tmp_path / "qwen3_qknorm",
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        head_dim=24,
        intermediate_size=128,
        dtype_str="BF16",
        qk_norm=True,
    )
    lm_q3 = nn.CausalLM.from_pretrained(str(qwen3_dir), dtype="bf16", device="cpu")
    assert lm_q3.head_dim == 24
    assert len(lm_q3.generate([4, 5], max_new_tokens=3, temperature=0.0)) == 5

    # (d) Llama-3 RoPE scaling
    llama3_dir = _build_hf_safetensors_dir(
        tmp_path / "llama3_rope",
        rope_scaling={
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    )
    lm_l3 = nn.CausalLM.from_pretrained(str(llama3_dir), dtype="bf16", device="cpu")
    assert len(lm_l3.generate([1, 2, 3], max_new_tokens=3, temperature=0.0)) == 6

    # (e) Quantization (q4_0, q8_0, q4_k) + non-256-aligned cols auto-fallback
    non256_dir = _build_hf_safetensors_dir(
        tmp_path / "non256_quant",
        hidden_size=64,
        intermediate_size=96,  # 96 % 256 != 0, 96 % 32 == 0 -> auto-fallback to q8_0!
        dtype_str="BF16",
    )
    for req_q in ("q4_0", "q8_0", "q4_k"):
        lm_q = nn.CausalLM.from_pretrained(str(non256_dir), dtype="bf16", quant=req_q, device="cpu")
        assert len(lm_q.generate([1, 2], max_new_tokens=2, temperature=0.0)) == 4
        if req_q == "q4_k":
            assert "q8_0" in lm_q.quant_summary()


# ---------------------------------------------------------------------------
# 2. GGUF v3 (F16 / Q8_0 / Q4_0 / Q4_K / Q6_K + Embedded Tokenizer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ggml_type,expected_qname", [
    (1, "f16"),
    (8, "q8_0"),
    (2, "q4_0"),
    (12, "q4_k"),
    (14, "q6_k"),
])
def test_gguf_v3_quants_and_embedded_tokenizer(tmp_path: Path, capsys, ggml_type: int, expected_qname: str):
    gguf_path = tmp_path / f"model_{expected_qname}.gguf"
    _write_synthetic_gguf_v3(gguf_path, matrix_ggml_type=ggml_type)

    lm = nn.CausalLM.from_gguf(str(gguf_path), device="cpu", kv_dtype="q8_0")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert lm.tokenizer is not None
    assert expected_qname in lm.quant_summary()

    prompt_ids = lm.tokenizer.encode("hello", add_special_tokens=True)
    assert len(prompt_ids) >= 1
    out = list(lm.generate_stream(prompt_ids, max_new_tokens=4, temperature=0.0, kv_dtype="q8_0"))
    assert len(out) <= 4
    assert lm.last_generation_stats is not None
    assert lm.last_generation_stats["tokens"] == len(out)


# ---------------------------------------------------------------------------
# 3. BpeTokenizer, StreamDecoder UTF-8, & Chat Templates
# ---------------------------------------------------------------------------


def test_bpe_tokenizer_stream_decoder_utf8_and_templates(tmp_path: Path):
    tok_path = tmp_path / "tokenizer.json"
    _write_bytelevel_tokenizer_json(tok_path, vocab_size=300)
    tok = nn.BpeTokenizer.from_file(str(tok_path))

    # Multi-byte UTF-8 sequence split across token boundaries
    sample = "hello \u3042\u3044\u00e9"
    ids = tok.encode(sample, add_special_tokens=False)
    assert tok.decode(ids, skip_special_tokens=True) == sample

    dec = nn.StreamDecoder(tok, skip_special_tokens=True)
    streamed = "".join(dec.push(tid) for tid in ids) + dec.flush()
    assert streamed == sample

    # ChatML template
    rendered = tok.apply_chat_template(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        add_generation_prompt=True,
    )
    assert "<|im_start|>system\nsys<|im_end|>" in rendered
    assert "<|im_start|>assistant\n" in rendered


# ---------------------------------------------------------------------------
# 4. KVCache F16/Q8_0 byte_len, Parity & TAG 103 Streaming Save/Load
# ---------------------------------------------------------------------------


def test_kv_cache_dtypes_and_tag103_streaming_roundtrip(tmp_path: Path):
    c32 = nn.KVCache(2, 2, 64, 64, dtype="f32")
    c16 = nn.KVCache(2, 2, 64, 64, dtype="f16")
    c8 = nn.KVCache(2, 2, 64, 64, dtype="q8_0")
    assert c16.dtype == "f16"
    assert c8.dtype == "q8_0"
    assert c16.byte_len() == c32.byte_len() // 2
    assert c8.byte_len() < c16.byte_len()

    model_dir = _build_hf_safetensors_dir(tmp_path / "tag103_src", dtype_str="BF16")
    dit_path = tmp_path / "compact.dit"
    lm = nn.CausalLM.from_pretrained(str(model_dir), dtype="bf16", quant="q8_0", save_dit=str(dit_path), device="cpu")
    assert dit_path.exists()

    # Check TAG 103 header + op_inspect_dit
    with open(dit_path, "rb") as f:
        assert f.read(5) == b"DIT\x01\x67"
    insp = _ops.op_inspect_dit(str(dit_path))
    assert insp["tag"] == 103
    assert insp["model_type"] == "CausalLM"
    assert insp["category"] == "nn"

    # Streaming ochreml.load() restores embedded tokenizer and matches greedy decode
    loaded = ochreml.load(str(dit_path), device="cpu")
    assert isinstance(loaded, nn.CausalLM)
    assert loaded.tokenizer is not None
    assert loaded.weight_bytes() == lm.weight_bytes()

    g32 = lm.generate([1, 5, 9], max_new_tokens=5, temperature=0.0, kv_dtype="f32", seed=12)
    g16 = loaded.generate([1, 5, 9], max_new_tokens=5, temperature=0.0, kv_dtype="f16", seed=12)
    g8 = loaded.generate([1, 5, 9], max_new_tokens=5, temperature=0.0, kv_dtype="q8_0", seed=12)
    assert g32 == g16
    assert len(g8) == len(g32)


# ---------------------------------------------------------------------------
# 5. CLI `ochreml chat --prompt ... --json`
# ---------------------------------------------------------------------------


def test_cli_chat_one_shot_json(tmp_path: Path):
    model_dir = _build_hf_safetensors_dir(tmp_path / "cli_chat_model", dtype_str="BF16")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ochreml",
            "chat",
            str(model_dir),
            "--device",
            "cpu",
            "--dtype",
            "bf16",
            "--kv-dtype",
            "f16",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--temperature",
            "0.0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert "text" in payload
    assert payload["completion_tokens"] <= 4
    assert payload["stats"]["tokens"] == payload["completion_tokens"]
    assert payload["weight_bytes"] > 0


# ---------------------------------------------------------------------------
# 6. Live HTTP Smoke Test for `ochreml serve <model> --openai --port 0`
# ---------------------------------------------------------------------------


def test_cli_serve_openai_http_and_disconnect_resilience(tmp_path: Path):
    gguf_path = tmp_path / "serve.gguf"
    _write_synthetic_gguf_v3(gguf_path, matrix_ggml_type=8, d_model=64, ffn_hidden_dim=64)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ochreml",
            "serve",
            str(gguf_path),
            "--openai",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--device",
            "cpu",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        banner = proc.stdout.readline()
        assert "http://127.0.0.1:" in banner, f"Unexpected banner: {banner!r}"
        port_str = banner.split("http://127.0.0.1:")[1].split()[0]
        port = int(port_str)

        # GET /health
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        assert resp.status == 200
        health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        conn.close()

        # GET /v1/models
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        assert resp.status == 200
        models = json.loads(resp.read().decode("utf-8"))
        assert models["object"] == "list"
        assert len(models["data"]) == 1
        conn.close()

        # POST /v1/chat/completions (stream=False)
        body = json.dumps(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        comp = json.loads(resp.read().decode("utf-8"))
        assert comp["object"] == "chat.completion"
        assert comp["choices"][0]["message"]["role"] == "assistant"
        conn.close()

        # POST /v1/chat/completions (stream=True SSE ending in [DONE])
        sse_body = json.dumps(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 5,
                "temperature": 0.0,
                "stream": True,
            }
        )
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=sse_body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in (resp.getheader("Content-Type") or "")
        sse_text = resp.read().decode("utf-8")
        assert "data: [DONE]\n\n" in sse_text
        conn.close()

        # Client disconnect mid-SSE resilience: close raw socket after first chunk
        disc_body = json.dumps(
            {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
            }
        ).encode("utf-8")
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(disc_body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + disc_body
            sock.sendall(req)
            sock.recv(128)
        time.sleep(0.1)

        # Server must remain healthy after mid-stream client disconnect
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/health")
        assert conn.getresponse().status == 200
        conn.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


# ---------------------------------------------------------------------------
# 7. MCP `ochreml_llm_generate` Stdout Cleanliness & Path Containment
# ---------------------------------------------------------------------------


def test_mcp_llm_generate_and_stdout_cleanliness(tmp_path: Path):
    model_dir = _build_hf_safetensors_dir(tmp_path / "mcp_llm", dtype_str="BF16")
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ochreml_llm_generate",
                "arguments": {
                    "model": "mcp_llm",
                    "prompt": "hello",
                    "device": "cpu",
                    "dtype": "bf16",
                    "max_tokens": 3,
                    "temperature": 0.0,
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ochreml_llm_generate",
                "arguments": {"model": "../../etc/passwd", "prompt": "hi"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "ochreml://catalog/nn"},
        },
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "ochreml", "mcp", "--root", str(tmp_path)],
        input="\n".join(json.dumps(m) for m in messages) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses}
    assert any(t["name"] == "ochreml_llm_generate" for t in by_id[2]["result"]["tools"])
    gen_res = by_id[3]["result"]
    assert gen_res["isError"] is False
    gen_payload = json.loads(gen_res["content"][0]["text"])
    assert gen_payload["completion_tokens"] <= 3
    assert by_id[4]["result"]["isError"] is True
    assert "escapes allowed MCP root" in by_id[4]["result"]["content"][0]["text"]
    nn_cat = json.loads(by_id[5]["result"]["contents"][0]["text"])
    assert any(x["name"] == "BpeTokenizer" for x in nn_cat["nn"]["transformer_and_lora"])


# ---------------------------------------------------------------------------
# 8. 135M-Parameter Memory Check (SmolLM2-135M Geometry: BF16 Tied & Q4_K)
# ---------------------------------------------------------------------------


def _build_smollm2_135m_safetensors(out_dir: Path) -> Path:
    """Create a synthetic SmolLM2-135M BF16 tied-embedding SafeTensors directory rapidly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = 49152
    d_model = 576
    layers = 30
    heads = 9
    kv_heads = 3
    head_dim = 64
    ffn = 1536
    kv_dim = kv_heads * head_dim

    cfg = {
        "vocab_size": vocab,
        "hidden_size": d_model,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "intermediate_size": ffn,
        "max_position_embeddings": 256,
        "rope_theta": 100000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Constant BF16 1.0 (0x3F80) / 0.015625 (0x3C80) bytes allow instant streaming file creation
    bf16_one_d = b"\x80\x3f" * d_model
    bf16_small = b"\x80\x3c"

    specs: List[Tuple[str, Sequence[int], bytes]] = [
        ("model.embed_tokens.weight", [vocab, d_model], bf16_small * (vocab * d_model)),
    ]
    q_chunk = bf16_small * (d_model * d_model)
    kv_chunk = bf16_small * (kv_dim * d_model)
    ffn_chunk = bf16_small * (ffn * d_model)
    for l in range(layers):
        p = f"model.layers.{l}"
        specs.extend(
            [
                (f"{p}.input_layernorm.weight", [d_model], bf16_one_d),
                (f"{p}.self_attn.q_proj.weight", [d_model, d_model], q_chunk),
                (f"{p}.self_attn.k_proj.weight", [kv_dim, d_model], kv_chunk),
                (f"{p}.self_attn.v_proj.weight", [kv_dim, d_model], kv_chunk),
                (f"{p}.self_attn.o_proj.weight", [d_model, d_model], q_chunk),
                (f"{p}.post_attention_layernorm.weight", [d_model], bf16_one_d),
                (f"{p}.mlp.gate_proj.weight", [ffn, d_model], ffn_chunk),
                (f"{p}.mlp.up_proj.weight", [ffn, d_model], ffn_chunk),
                (f"{p}.mlp.down_proj.weight", [d_model, ffn], ffn_chunk),
            ]
        )
    specs.append(("model.norm.weight", [d_model], bf16_one_d))

    header: Dict[str, Any] = {}
    offset = 0
    for name, shape, raw in specs:
        end = offset + len(raw)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)

    with open(out_dir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, raw in specs:
            f.write(raw)
    return out_dir


def test_smollm2_135m_memory_footprint_bf16_and_q4k(tmp_path: Path):
    model_dir = _build_smollm2_135m_safetensors(tmp_path / "smollm2_135m")

    def _probe(quant_arg: Optional[str]) -> Dict[str, Any]:
        code = (
            "import json, os, resource, sys; "
            "from ochreml.nn import CausalLM; "
            f"m = CausalLM.from_pretrained({str(model_dir)!r}, device='cpu', dtype='bf16', "
            f"quant={quant_arg!r}, max_seq_len=128, kv_dtype='f16'); "
            "peak_mb = None\n"
            "if sys.platform.startswith('linux') and os.path.exists('/proc/self/status'):\n"
            "    for line in open('/proc/self/status'):\n"
            "        if line.startswith('VmHWM:'):\n"
            "            peak_mb = float(line.split()[1]) / 1024.0; break\n"
            "if peak_mb is None:\n"
            "    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; "
            "    peak_mb = rss / (1048576.0 if sys.platform == 'darwin' else 1024.0)\n"
            "print(json.dumps({'weight_mb': m.weight_bytes() / 1048576.0, 'peak_rss_mb': peak_mb, 'tie': m.tie_word_embeddings}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    bf16_stats = _probe(None)
    assert bf16_stats["tie"] is True
    assert bf16_stats["weight_mb"] < 300.0
    assert bf16_stats["peak_rss_mb"] < 350.0, f"BF16 Peak RSS too high: {bf16_stats}"

    q4k_stats = _probe("q4_k")
    assert q4k_stats["tie"] is True
    assert q4k_stats["weight_mb"] < 150.0
    assert q4k_stats["peak_rss_mb"] < 180.0, f"Q4_K Peak RSS too high: {q4k_stats}"
