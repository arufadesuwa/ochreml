"""
Comprehensive Milestone 8B tests for OchreML LLM Training & QLoRA Fine-Tuning (＾▽＾).
Covers AdamW8bit, Muon, TokenDataset (.bin u16/u32, .jsonl, .txt, seek/checkpoint),
CausalLM.train_steps (checkpointing, grad_accum, chunked CE, WarmupCosineLR, DynamicLossScaler),
CausalLM QLoRA (nf4/bf16/q4_k, tie_word_embeddings, qkv_bias, qk_norm), TAG 102 save/load,
SafeTensors export, CLI `finetune` / `chat --lora`, and MCP `ochreml_llm_finetune`.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from ochreml import _ops, nn


# ---------------------------------------------------------------------------
# Helpers for Synthetic HF SafeTensors & Tokenizers
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16) & 0xFFFF


def _encode_bf16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(_f32_to_bf16_u16(v) for v in vals))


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


def _read_safetensors_header(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr_bytes = f.read(hdr_len)
    return json.loads(hdr_bytes.decode("utf-8").strip())


def _write_bytelevel_tokenizer_json(path: Path, vocab_size: int = 320) -> None:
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

    vocab: Dict[str, int] = {byte_to_char[b]: b for b in range(256)}
    merges: List[str] = []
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
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }
    path.write_text(json.dumps(tok_obj), encoding="utf-8")


def _build_qwen3_safetensors_dir(
    out_dir: Path,
    *,
    vocab_size: int = 320,
    hidden_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    intermediate_size: int = 256,
    tie_word_embeddings: bool = True,
    qkv_bias: bool = True,
    qk_norm: bool = True,
) -> Path:
    """Create a synthetic Qwen3-style BF16 SafeTensors directory (supports NF4 and Q4_K)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q_out_dim = num_heads * head_dim
    kv_out_dim = num_kv_heads * head_dim

    cfg: Dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": 256,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": tie_word_embeddings,
        "attention_bias": qkv_bias,
        "eos_token_id": [vocab_size - 1],
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_bytelevel_tokenizer_json(out_dir / "tokenizer.json", vocab_size=vocab_size)

    tensors: List[Tuple[str, str, Sequence[int], bytes]] = [
        (
            "model.embed_tokens.weight",
            "BF16",
            [vocab_size, hidden_size],
            _encode_bf16_bytes(_det_values(vocab_size * hidden_size, seed=1)),
        )
    ]
    for l in range(num_layers):
        p = f"model.layers.{l}"
        tensors.extend(
            [
                (f"{p}.input_layernorm.weight", "BF16", [hidden_size], _encode_bf16_bytes([1.0] * hidden_size)),
                (
                    f"{p}.self_attn.q_proj.weight",
                    "BF16",
                    [q_out_dim, hidden_size],
                    _encode_bf16_bytes(_det_values(q_out_dim * hidden_size, seed=10 + l)),
                ),
                (
                    f"{p}.self_attn.k_proj.weight",
                    "BF16",
                    [kv_out_dim, hidden_size],
                    _encode_bf16_bytes(_det_values(kv_out_dim * hidden_size, seed=20 + l)),
                ),
                (
                    f"{p}.self_attn.v_proj.weight",
                    "BF16",
                    [kv_out_dim, hidden_size],
                    _encode_bf16_bytes(_det_values(kv_out_dim * hidden_size, seed=30 + l)),
                ),
                (
                    f"{p}.self_attn.o_proj.weight",
                    "BF16",
                    [hidden_size, q_out_dim],
                    _encode_bf16_bytes(_det_values(hidden_size * q_out_dim, seed=40 + l)),
                ),
            ]
        )
        if qkv_bias:
            tensors.extend(
                [
                    (f"{p}.self_attn.q_proj.bias", "BF16", [q_out_dim], _encode_bf16_bytes(_det_values(q_out_dim, seed=50 + l))),
                    (f"{p}.self_attn.k_proj.bias", "BF16", [kv_out_dim], _encode_bf16_bytes(_det_values(kv_out_dim, seed=51 + l))),
                    (f"{p}.self_attn.v_proj.bias", "BF16", [kv_out_dim], _encode_bf16_bytes(_det_values(kv_out_dim, seed=52 + l))),
                ]
            )
        if qk_norm:
            tensors.extend(
                [
                    (f"{p}.self_attn.q_norm.weight", "BF16", [head_dim], _encode_bf16_bytes([1.0] * head_dim)),
                    (f"{p}.self_attn.k_norm.weight", "BF16", [head_dim], _encode_bf16_bytes([1.0] * head_dim)),
                ]
            )
        tensors.extend(
            [
                (f"{p}.post_attention_layernorm.weight", "BF16", [hidden_size], _encode_bf16_bytes([1.0] * hidden_size)),
                (
                    f"{p}.mlp.gate_proj.weight",
                    "BF16",
                    [intermediate_size, hidden_size],
                    _encode_bf16_bytes(_det_values(intermediate_size * hidden_size, seed=60 + l)),
                ),
                (
                    f"{p}.mlp.up_proj.weight",
                    "BF16",
                    [intermediate_size, hidden_size],
                    _encode_bf16_bytes(_det_values(intermediate_size * hidden_size, seed=70 + l)),
                ),
                (
                    f"{p}.mlp.down_proj.weight",
                    "BF16",
                    [hidden_size, intermediate_size],
                    _encode_bf16_bytes(_det_values(hidden_size * intermediate_size, seed=80 + l)),
                ),
            ]
        )

    tensors.append(("model.norm.weight", "BF16", [hidden_size], _encode_bf16_bytes([1.0] * hidden_size)))
    if not tie_word_embeddings:
        tensors.append(
            (
                "lm_head.weight",
                "BF16",
                [vocab_size, hidden_size],
                _encode_bf16_bytes(_det_values(vocab_size * hidden_size, seed=99)),
            )
        )
    _write_safetensors_file(out_dir / "model.safetensors", tensors)
    return out_dir


# ---------------------------------------------------------------------------
# 1. Optimizers: AdamW8bit & Muon
# ---------------------------------------------------------------------------


def test_adamw8bit_convergence_and_state_bytes():
    layer = nn.Linear(32, 16, bias=True, device="cpu", seed=7)
    x = nn.Tensor.randn((8, 32), seed=11, device="cpu")
    target = nn.Tensor.randn((8, 16), seed=12, device="cpu")
    mse = nn.MSELoss()

    opt = nn.AdamW8bit(layer.parameters(), lr=0.05, weight_decay=0.01)
    assert opt.state_bytes() == 0

    losses: List[float] = []
    for _ in range(25):
        opt.zero_grad()
        pred = layer(x)
        loss = mse(pred, target)
        losses.append(loss.item())
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0] * 0.25, f"AdamW8bit failed to converge: {losses[0]} -> {losses[-1]}"

    # Compare 8-bit state memory against full f32 m+v (8 bytes/param)
    n_params = sum(p.numel for p in layer.parameters())
    fp32_mv_bytes = n_params * 8
    assert 0 < opt.state_bytes() < fp32_mv_bytes * 0.4


def test_muon_2d_and_1d_fallback_convergence():
    model = nn.Sequential(
        nn.Linear(12, 16, bias=True, device="cpu", seed=3),
        nn.ReLU(),
        nn.Linear(16, 4, bias=True, device="cpu", seed=4),
    )
    x = nn.Tensor.randn((10, 12), seed=21, device="cpu")
    target = nn.Tensor.randn((10, 4), seed=22, device="cpu")
    mse = nn.MSELoss()

    opt = nn.Muon(model.parameters(), lr=0.05, adamw_lr=0.02, weight_decay=0.0)
    bias_before = model.parameters()[1].numpy().copy()
    weight_before = model.parameters()[0].numpy().copy()

    losses: List[float] = []
    for _ in range(20):
        opt.zero_grad()
        loss = mse(model(x), target)
        losses.append(loss.item())
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0] * 0.35, f"Muon failed to converge: {losses[0]} -> {losses[-1]}"
    assert not np.allclose(model.parameters()[0].numpy(), weight_before)
    assert not np.allclose(model.parameters()[1].numpy(), bias_before)


# ---------------------------------------------------------------------------
# 2. TokenDataset (.bin u16/u32, .jsonl, .txt, deterministic shuffle & seek)
# ---------------------------------------------------------------------------


def test_token_dataset_bin_jsonl_txt_shuffle_and_seek(tmp_path: Path):
    # .bin u16
    bin_u16 = tmp_path / "tokens_u16.bin"
    bin_u16.write_bytes(struct.pack("<13H", *range(13)))
    ds_u16 = nn.TokenDataset.from_bin(str(bin_u16), dtype="u16", seq_len=3, batch_size=2, shuffle=False, seed=42)
    assert len(ds_u16) == 3
    assert ds_u16.num_batches() == 2
    assert ds_u16.checkpoint_offset() == 0

    b0 = ds_u16.next_batch()
    assert b0 == {"input_ids": [0, 1, 2, 4, 5, 6], "targets": [1, 2, 3, 5, 6, 7], "batch": 2, "seq_len": 3}
    assert ds_u16.checkpoint_offset() == 1
    b1 = ds_u16.next_batch()
    assert b1 == {"input_ids": [8, 9, 10], "targets": [9, 10, 11], "batch": 1, "seq_len": 3}
    assert ds_u16.next_batch() is None

    # seek + reset replay
    ds_u16.seek(1)
    assert ds_u16.next_batch() == b1
    ds_u16.reset()
    assert ds_u16.checkpoint_offset() == 0
    assert ds_u16.next_batch() == b0

    # .bin u32 with deterministic shuffle
    bin_u32 = tmp_path / "tokens_u32.bin"
    bin_u32.write_bytes(struct.pack("<20I", *range(100, 120)))
    ds_a = nn.TokenDataset.from_bin(str(bin_u32), dtype="u32", seq_len=4, batch_size=2, shuffle=True, seed=99)
    ds_b = nn.TokenDataset.from_bin(str(bin_u32), dtype="u32", seq_len=4, batch_size=2, shuffle=True, seed=99)
    assert len(ds_a) == 4
    assert ds_a.next_batch() == ds_b.next_batch()
    assert ds_a.next_batch() == ds_b.next_batch()

    # Tokenizer for .jsonl & .txt
    tok_path = tmp_path / "tokenizer.json"
    _write_bytelevel_tokenizer_json(tok_path, vocab_size=320)
    tok = nn.BpeTokenizer.from_file(str(tok_path))

    # .jsonl (text & messages)
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text(
        json.dumps({"text": "hello world"}) + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}) + "\n",
        encoding="utf-8",
    )
    ds_jsonl = nn.TokenDataset.from_jsonl(str(jsonl_path), tok, seq_len=8, batch_size=2, shuffle=False, seed=7)
    assert len(ds_jsonl) == 2
    assert ds_jsonl.num_batches() == 1
    jb = ds_jsonl.next_batch()
    assert jb is not None and jb["batch"] == 2 and jb["seq_len"] == 8
    assert len(jb["input_ids"]) == 16 and len(jb["targets"]) == 16
    assert ds_jsonl.next_batch() is None

    # Custom text_field
    jsonl_custom = tmp_path / "custom.jsonl"
    jsonl_custom.write_text(json.dumps({"body": "hello"}) + "\n", encoding="utf-8")
    ds_custom = nn.TokenDataset.from_jsonl(
        str(jsonl_custom), tok, seq_len=4, batch_size=1, text_field="body", shuffle=False
    )
    assert ds_custom.next_batch() is not None

    # .txt
    txt_path = tmp_path / "corpus.txt"
    txt_path.write_text("hello world\nocherml rocks\n", encoding="utf-8")
    ds_txt = nn.TokenDataset.from_text(str(txt_path), tok, seq_len=6, batch_size=2, shuffle=True, seed=5)
    assert len(ds_txt) == 2
    tb = ds_txt.next_batch()
    assert tb is not None and tb["batch"] == 2 and tb["seq_len"] == 6


# ---------------------------------------------------------------------------
# 3. CausalLM.train_steps (checkpointing, grad_accum, chunked CE)
# ---------------------------------------------------------------------------


def test_causal_lm_train_steps_checkpoint_grad_accum_and_chunked_ce():
    def _make_lm() -> nn.CausalLM:
        return nn.CausalLM(
            vocab_size=24,
            d_model=16,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            ffn_hidden_dim=32,
            max_seq_len=16,
            device="cpu",
            seed=42,
        )

    inputs = [[1, 2, 3, 4], [5, 6, 7, 8]]
    targets = [2, 3, 4, 5, 6, 7, 8, 9]

    lm_plain = _make_lm()
    lm_ckpt = _make_lm()
    lm_accum = _make_lm()

    l_plain = lm_plain.train_steps(
        inputs,
        targets,
        steps=5,
        lr=0.01,
        grad_clip=1.0,
        checkpoint=False,
        grad_accum_steps=1,
        warmup_steps=1,
        min_lr=1e-3,
        chunk_tokens=2,
        use_loss_scaler=True,
    )
    l_ckpt = lm_ckpt.train_steps(
        inputs,
        targets,
        steps=5,
        lr=0.01,
        grad_clip=1.0,
        checkpoint=True,
        grad_accum_steps=1,
        warmup_steps=1,
        min_lr=1e-3,
        chunk_tokens=2,
        use_loss_scaler=True,
    )
    l_accum = lm_accum.train_steps(
        inputs,
        targets,
        steps=5,
        lr=0.01,
        grad_clip=1.0,
        checkpoint=True,
        grad_accum_steps=2,
        warmup_steps=1,
        min_lr=1e-3,
        chunk_tokens=2,
        use_loss_scaler=True,
    )

    assert l_plain[-1] < l_plain[0]
    assert np.allclose(l_plain, l_ckpt, atol=1e-4)
    assert np.allclose(l_plain, l_accum, atol=1e-4)

    # 8-bit AdamW optimizer path reduces loss cleanly
    lm_opt8 = _make_lm()
    l_opt8 = lm_opt8.train_steps(
        inputs,
        targets,
        steps=5,
        lr=0.01,
        grad_clip=1.0,
        checkpoint=True,
        chunk_tokens=2,
        optimizer_8bit=True,
        zero_stage=0,
    )
    assert all(math.isfinite(v) for v in l_opt8)
    assert l_opt8[-1] < l_opt8[0]

    # Invalid zero_stage rejected cleanly
    with pytest.raises(ValueError, match="zero_stage"):
        lm_opt8.train_steps(inputs, targets, steps=1, lr=0.01, zero_stage=1)


# ---------------------------------------------------------------------------
# 4. QLoRA on Compact (nf4, bf16, q4_k), TAG 102, generate() & SafeTensors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quant_mode", ["nf4", "bf16", "q4_k"])
def test_qlora_compact_models_with_qkv_bias_qk_norm_and_tied_embeddings(quant_mode: str):
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        model_dir = _build_qwen3_safetensors_dir(
            Path(td) / f"qwen3_{quant_mode}",
            tie_word_embeddings=True,
            qkv_bias=True,
            qk_norm=True,
        )
        lm = nn.CausalLM.from_pretrained(
            str(model_dir),
            device="cpu",
            dtype="bf16",
            quant=quant_mode,
            max_seq_len=64,
        )
        assert lm.tie_word_embeddings is True
        assert lm.head_dim == 32
        assert not lm.has_lora
        assert lm.lora_num_parameters == 0
        assert quant_mode in lm.quant_summary()

        lm.attach_lora(rank=4, alpha=8.0, seed=42)
        assert lm.has_lora
        assert lm.lora_num_parameters > 0

        input_ids = [[1, 5, 9, 13, 17], [2, 6, 10, 14, 18]]
        targets = [5, 9, 13, 17, 21, 6, 10, 14, 18, 22]
        losses = lm.train_lora_steps(
            input_ids,
            targets,
            steps=10,
            lr=1.5e-2,
            min_lr=2e-3,
            warmup_steps=2,
            checkpoint=True,
            chunk_tokens=3,
            optimizer="adamw8bit",
        )
        assert len(losses) == 10
        assert all(math.isfinite(v) for v in losses)
        assert losses[-1] < losses[0], f"{quant_mode} QLoRA loss did not drop: {losses[0]} -> {losses[-1]}"


def test_qlora_save_load_tag102_generate_changes_and_safetensors_export(tmp_path: Path):
    model_dir = _build_qwen3_safetensors_dir(
        tmp_path / "qwen3_nf4",
        tie_word_embeddings=True,
        qkv_bias=True,
        qk_norm=True,
    )
    base_lm = nn.CausalLM.from_pretrained(str(model_dir), device="cpu", dtype="bf16", quant="nf4", max_seq_len=64)
    prompt = [10, 20, 30]
    base_gen = base_lm.generate(prompt, max_new_tokens=6, temperature=0.0, seed=42)

    # Fine-tune LoRA to force a strong target-token shift
    ft_lm = nn.CausalLM.from_pretrained(str(model_dir), device="cpu", dtype="bf16", quant="nf4", max_seq_len=64)
    ft_lm.attach_lora(rank=8, alpha=32.0, seed=7)
    train_in = [[10, 20, 30, 42, 42, 42]]
    train_tgt = [20, 30, 42, 42, 42, 42]
    losses = ft_lm.train_lora_steps(
        train_in,
        train_tgt,
        steps=18,
        lr=3e-2,
        checkpoint=True,
        optimizer="muon",
    )
    assert losses[-1] < losses[0]

    ft_gen = ft_lm.generate(prompt, max_new_tokens=6, temperature=0.0, seed=42)
    assert ft_gen != base_gen, "generate() output should reflect LoRA adapter weights"

    # Save TAG 102 .dit adapter and verify magic + tag byte (102 == 0x66)
    adapter_dit = tmp_path / "adapter.dit"
    ft_lm.save_lora(str(adapter_dit))
    raw = adapter_dit.read_bytes()
    assert raw[:4] == b"DIT\x01"
    assert raw[4] == 102

    with pytest.raises(ValueError, match="\\.dit"):
        ft_lm.save_lora(str(tmp_path / "adapter.bin"))

    # Load into fresh NF4 base model and verify exact generate() parity
    reloaded = nn.CausalLM.from_pretrained(str(model_dir), device="cpu", dtype="bf16", quant="nf4", max_seq_len=64)
    reloaded.load_lora(str(adapter_dit))
    assert reloaded.has_lora
    assert reloaded.lora_num_parameters == ft_lm.lora_num_parameters
    assert reloaded.generate(prompt, max_new_tokens=6, temperature=0.0, seed=42) == ft_gen

    # SafeTensors export (lora_only=True & lora_only=False)
    st_lora = tmp_path / "lora_only.safetensors"
    ft_lm.save_safetensors(str(st_lora), lora_only=True)
    hdr_lora = _read_safetensors_header(st_lora)
    assert "model.layers.0.self_attn.q_proj.lora_A.weight" in hdr_lora
    assert "model.embed_tokens.weight" not in hdr_lora

    st_merged = tmp_path / "merged.safetensors"
    ft_lm.save_safetensors(str(st_merged), lora_only=False)
    hdr_merged = _read_safetensors_header(st_merged)
    assert "model.embed_tokens.weight" in hdr_merged
    assert "model.layers.0.self_attn.q_proj.weight" in hdr_merged


# ---------------------------------------------------------------------------
# 5. CLI `finetune` & `chat --lora` and MCP `ochreml_llm_finetune`
# ---------------------------------------------------------------------------


def test_cli_finetune_and_chat_with_lora(tmp_path: Path):
    model_dir = _build_qwen3_safetensors_dir(tmp_path / "cli_qwen3")
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({"text": "hello hello hello"}) + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello"}]}) + "\n",
        encoding="utf-8",
    )
    adapter_dit = tmp_path / "cli_adapter.dit"
    adapter_st = tmp_path / "cli_adapter.safetensors"

    # Non-JSON mode streams loss & Peak RSS to stderr
    proc_txt = subprocess.run(
        [
            sys.executable,
            "-m",
            "ochreml",
            "finetune",
            str(model_dir),
            "--data",
            str(train_jsonl),
            "--out",
            str(adapter_dit),
            "--lora-rank",
            "4",
            "--lora-alpha",
            "16.0",
            "--quant",
            "nf4",
            "--optimizer",
            "adamw8bit",
            "--lr",
            "0.02",
            "--seq-len",
            "12",
            "--batch-size",
            "1",
            "--steps",
            "4",
            "--device",
            "cpu",
            "--save-safetensors",
            str(adapter_st),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Peak RSS=" in proc_txt.stderr
    assert "loss=" in proc_txt.stderr
    assert adapter_dit.is_file()
    assert adapter_st.is_file()

    # JSON mode emits clean JSON on stdout
    adapter_json_dit = tmp_path / "cli_adapter_json.dit"
    proc_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "ochreml",
            "finetune",
            str(model_dir),
            "--data",
            str(train_jsonl),
            "--out",
            str(adapter_json_dit),
            "--quant",
            "nf4",
            "--optimizer",
            "adamw8bit",
            "--lr",
            "0.02",
            "--seq-len",
            "12",
            "--batch-size",
            "2",
            "--steps",
            "6",
            "--device",
            "cpu",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    ft_res = json.loads(proc_json.stdout)
    assert ft_res["steps"] == 6
    assert ft_res["final_loss"] < ft_res["initial_loss"]
    assert ft_res["lora_params"] > 0
    assert adapter_json_dit.is_file()

    # `ochreml chat --lora` runs end-to-end
    proc_chat = subprocess.run(
        [
            sys.executable,
            "-m",
            "ochreml",
            "chat",
            str(model_dir),
            "--lora",
            str(adapter_json_dit),
            "--quant",
            "nf4",
            "--device",
            "cpu",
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
    chat_res = json.loads(proc_chat.stdout)
    assert chat_res["completion_tokens"] <= 4


def test_mcp_llm_finetune_guardrails_and_zero_stdout(tmp_path: Path):
    model_dir = _build_qwen3_safetensors_dir(tmp_path / "mcp_qwen3")
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps({"text": "hello world hello"}) + "\n", encoding="utf-8")

    # Verify _ops.op_llm_finetune emits strictly zero stdout
    import contextlib
    import io

    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
        ops_res = _ops.op_llm_finetune(
            model_ref=str(model_dir),
            data_path=str(train_jsonl),
            out_path=str(tmp_path / "ops_adapter.dit"),
            lora_rank=4,
            lora_alpha=8.0,
            quant="nf4",
            optimizer="adamw8bit",
            lr=0.02,
            seq_len=10,
            batch_size=1,
            steps=4,
            device="cpu",
        )
    assert stdout_buf.getvalue() == ""
    assert ops_res["final_loss"] < ops_res["initial_loss"]

    # End-to-end MCP JSON-RPC session
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ochreml_llm_finetune",
                "arguments": {
                    "model": "mcp_qwen3",
                    "data_path": "train.jsonl",
                    "out_path": "mcp_adapter.dit",
                    "lora_rank": 4,
                    "lora_alpha": 8.0,
                    "quant": "nf4",
                    "optimizer": "adamw8bit",
                    "lr": 0.02,
                    "seq_len": 10,
                    "batch_size": 1,
                    "steps": 4,
                    "device": "cpu",
                    "save_safetensors": "mcp_adapter.safetensors",
                },
            },
        },
        # Traversal rejection on data_path / model
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "ochreml_llm_finetune",
                "arguments": {
                    "model": "mcp_qwen3",
                    "data_path": "../../etc/passwd",
                    "out_path": "bad.dit",
                },
            },
        },
        # Non-.dit rejection on out_path
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "ochreml_llm_finetune",
                "arguments": {
                    "model": "mcp_qwen3",
                    "data_path": "train.jsonl",
                    "out_path": "bad_ext.bin",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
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
    # Every line on stdout must be valid JSON-RPC
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses}

    assert any(t["name"] == "ochreml_llm_finetune" for t in by_id[2]["result"]["tools"])
    ft_res = by_id[3]["result"]
    assert ft_res["isError"] is False, ft_res
    ft_payload = json.loads(ft_res["content"][0]["text"])
    assert ft_payload["steps"] == 4
    assert (tmp_path / "mcp_adapter.dit").is_file()
    assert (tmp_path / "mcp_adapter.safetensors").is_file()

    assert by_id[4]["result"]["isError"] is True
    assert "escapes allowed MCP root" in by_id[4]["result"]["content"][0]["text"]

    assert by_id[5]["result"]["isError"] is True
    assert ".dit" in by_id[5]["result"]["content"][0]["text"]

    nn_cat = json.loads(by_id[6]["result"]["contents"][0]["text"])
    opt_names = {x["name"] for x in nn_cat["nn"]["losses_and_optimizers"]}
    t_names = {x["name"] for x in nn_cat["nn"]["transformer_and_lora"]}
    assert {"AdamW8bit", "Muon"}.issubset(opt_names)
    assert "TokenDataset" in t_names


def test_train_dataset_and_train_lora_dataset_persistent_streaming(tmp_path: Path):
    """Verify persistent zero-GIL `train_dataset()` and `train_lora_dataset()` over `.bin` TokenDataset."""
    vocab_size = 64
    seq_len = 8
    batch_size = 2
    # Repeating structured token stream so loss drops reliably across steps
    pattern = [i % vocab_size for i in range(1, 33)]
    tokens = (pattern * 20)[:640]
    bin_path = tmp_path / "train_u16.bin"
    bin_path.write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))

    ds = nn.TokenDataset.from_bin(
        str(bin_path),
        dtype="u16",
        seq_len=seq_len,
        batch_size=batch_size,
        shuffle=False,
        seed=42,
    )
    model = nn.CausalLM(
        vocab_size=vocab_size,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        max_seq_len=32,
        dtype="float32",
        device="cpu",
        seed=42,
    )
    losses = model.train_dataset(
        ds,
        steps=10,
        lr=1e-2,
        warmup_steps=2,
        min_lr=1e-3,
        checkpoint=True,
        grad_accum_steps=2,
        chunk_tokens=4,
    )
    assert len(losses) == 10
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0], f"train_dataset loss did not drop: {losses}"
    assert ds.checkpoint_offset() == 10

    # Persistent QLoRA streaming over TokenDataset on NF4 Compact model
    ds_lora = nn.TokenDataset.from_bin(
        str(bin_path),
        dtype="u16",
        seq_len=seq_len,
        batch_size=batch_size,
        shuffle=False,
        seed=7,
    )
    model.attach_lora(rank=4, alpha=8.0, seed=42)
    lora_losses = model.train_lora_dataset(
        ds_lora,
        steps=8,
        lr=5e-3,
        checkpoint=True,
        grad_accum_steps=1,
        chunk_tokens=4,
        optimizer="adamw8bit",
    )
    assert len(lora_losses) == 8
    assert all(math.isfinite(x) for x in lora_losses)
    assert lora_losses[-1] < lora_losses[0], f"train_lora_dataset loss did not drop: {lora_losses}"
    assert ds_lora.checkpoint_offset() == 8


def test_causallm_lazy_params_optimizer_api_and_stream_parity(tmp_path):
    """Verify lazy parameter caching (no 3x host RSS clone), optimizer_step API, and stream parity."""
    model = nn.CausalLM(
        vocab_size=64,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        max_seq_len=32,
        dtype="bf16",
        device="cpu",
        seed=42,
    )
    # Must NOT eagerly clone all Rust weights into Python on construction.
    assert model._cached_params is None
    assert model.optimizer_step() == 0

    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    tgts = [2, 3, 4, 5, 6, 7, 8, 9]
    losses = model.train_steps(ids, tgts, batch=1, seq_len=8, steps=2, lr=1e-3)
    assert len(losses) == 2
    # Still lazy after train_steps (invalidated, never eagerly re-cloned).
    assert model._cached_params is None

    # Requesting `.parameters()` lazily populates the cache with updated weights.
    params = list(model.parameters())
    assert len(params) > 0
    assert model._cached_params is not None

    # Another training step invalidates the stale cache instead of holding 2x/3x copies.
    model.train_steps(ids, tgts, batch=1, seq_len=8, steps=1, lr=1e-3)
    assert model._cached_params is None

    model.reset_optimizer_state()
    assert model.optimizer_step() == 0

    # Stream decode and generate must agree with kv_dtype="f16" and stop tokens.
    prompt = [1, 2, 3]
    gen_full = model.generate(
        prompt, max_new_tokens=6, temperature=0.0, kv_dtype="f16", seed=7
    )
    stream_toks = list(
        model.generate_stream(
            prompt, max_new_tokens=6, temperature=0.0, kv_dtype="f16", seed=7
        )
    )
    assert gen_full[len(prompt) :] == stream_toks
    assert model.last_generation_stats is not None
    assert model.last_generation_stats["tokens"] == len(stream_toks)

    if len(stream_toks) >= 2:
        stop_tok = stream_toks[1]
        stopped_gen = model.generate(
            prompt,
            max_new_tokens=6,
            temperature=0.0,
            stop_token_ids=[stop_tok],
            kv_dtype="f16",
            seed=7,
        )
        stopped_stream = list(
            model.generate_stream(
                prompt,
                max_new_tokens=6,
                temperature=0.0,
                stop_token_ids=[stop_tok],
                kv_dtype="f16",
                seed=7,
            )
        )
        assert stopped_gen[len(prompt) :] == stopped_stream == stream_toks[:1]

