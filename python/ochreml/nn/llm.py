"""
OchreML Attention, Transformer, CausalLM & LoRA Modules (＾▽＾)
Provides PositionalEncoding, RoPE, ScaledDotProductAttention, KVCache, MultiHeadAttention,
SwiGLU, FeedForward, TransformerEncoder/Decoder, CausalLM, and LoRALinear backed by Rust.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .._ochreml import nn as _rust_nn
from .._preproc_utils import validate_dit_path
from .modules import (
    Linear,
    Module,
    Parameter,
    Tensor,
    _normalize_dtype,
    _public_dtype,
    _resolve_device,
    _unwrap_tensor,
)


class PositionalEncoding(Module):
    """Sinusoidal Transformer positional encoding (＾▽＾)."""

    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.max_len = int(max_len)
        self.d_model = int(d_model)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        return Tensor._from_rust(
            _rust_nn.positional_encoding_forward(
                _unwrap_tensor(x), self.max_len, self.d_model, offset=int(offset)
            )
        )


class RoPE(Module):
    """Rotary Position Embedding (RoPE) for [B, H, S, D] tensors (*≧ω≦*)."""

    def __init__(
        self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.theta = float(theta)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        return Tensor._from_rust(
            _rust_nn.rope_forward(
                _unwrap_tensor(x),
                self.head_dim,
                self.max_seq_len,
                theta=self.theta,
                offset=int(offset),
            )
        )


class ScaledDotProductAttention(Module):
    """Tiled FlashAttention-style scaled dot-product attention with GQA/MQA support (o´∀｀o)."""

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool = False,
        kv_offset: int = 0,
    ) -> Tensor:
        return Tensor._from_rust(
            _rust_nn.sdpa_forward(
                _unwrap_tensor(q),
                _unwrap_tensor(k),
                _unwrap_tensor(v),
                causal=bool(causal),
                kv_offset=int(kv_offset),
            )
        )


class BpeTokenizer:
    """Zero-dependency Rust-backed BPE tokenizer (GPT-2 / Llama-3 / Qwen2 / Metaspace) (＾▽＾)."""

    def __init__(self, _rust_tok: _rust_nn.BpeTokenizer) -> None:
        self._rust = _rust_tok

    @classmethod
    def _from_rust(cls, rust_tok: _rust_nn.BpeTokenizer) -> "BpeTokenizer":
        return cls(rust_tok)

    @classmethod
    def from_file(cls, path: str) -> "BpeTokenizer":
        return cls(_rust_nn.BpeTokenizer.from_file(str(path)))

    @classmethod
    def from_json(cls, json_str: str) -> "BpeTokenizer":
        return cls(_rust_nn.BpeTokenizer.from_json(str(json_str)))

    @classmethod
    def from_gguf(cls, path: str) -> "BpeTokenizer":
        return cls(_rust_nn.BpeTokenizer.from_gguf(str(path)))

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return list(
            self._rust.encode(str(text), add_special_tokens=bool(add_special_tokens))
        )

    def decode(
        self, ids: Sequence[int], skip_special_tokens: bool = True
    ) -> str:
        return str(
            self._rust.decode(
                [int(i) for i in ids], skip_special_tokens=bool(skip_special_tokens)
            )
        )

    def apply_chat_template(
        self, messages: Sequence[Any], add_generation_prompt: bool = True
    ) -> str:
        return str(
            self._rust.apply_chat_template(
                list(messages), add_generation_prompt=bool(add_generation_prompt)
            )
        )

    def stream_decoder(self, skip_special_tokens: bool = True) -> "StreamDecoder":
        return StreamDecoder(self, skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self) -> int:
        return int(self._rust.vocab_size)

    @property
    def eos_token_id(self) -> Optional[int]:
        val = self._rust.eos_token_id
        return int(val) if val is not None else None

    @property
    def bos_token_id(self) -> Optional[int]:
        val = self._rust.bos_token_id
        return int(val) if val is not None else None

    @property
    def stop_token_ids(self) -> List[int]:
        return [int(t) for t in self._rust.stop_token_ids]


class StreamDecoder:
    """UTF-8-safe incremental token decoder backed by Rust `BpeTokenizer` (*≧ω≦*)."""

    def __init__(
        self, tokenizer: BpeTokenizer, skip_special_tokens: bool = True
    ) -> None:
        self._rust = _rust_nn.StreamDecoder(
            tokenizer._rust, skip_special_tokens=bool(skip_special_tokens)
        )

    def push(self, token_id: int) -> str:
        return str(self._rust.push(int(token_id)))

    def flush(self) -> str:
        return str(self._rust.flush())

    def reset(self) -> None:
        self._rust.reset()


class TokenDataset:
    """Streaming `.bin` (u16/u32), `.jsonl`, and `.txt` token dataset backed by Rust (*≧ω≦*)."""

    def __init__(self, _rust_ds: _rust_nn.TokenDataset) -> None:
        self._rust = _rust_ds

    @classmethod
    def from_bin(
        cls,
        path: str,
        dtype: str = "u16",
        seq_len: int = 512,
        batch_size: int = 4,
        shuffle: bool = True,
        seed: int = 42,
    ) -> "TokenDataset":
        """Open a little-endian `.bin` (`u16` or `u32`) token corpus for zero-RAM streaming (＾▽＾)."""
        return cls(
            _rust_nn.TokenDataset.from_bin(
                str(path),
                dtype=str(dtype),
                seq_len=int(seq_len),
                batch_size=int(batch_size),
                shuffle=bool(shuffle),
                seed=int(seed),
            )
        )

    @classmethod
    def from_jsonl(
        cls,
        path: str,
        tokenizer: BpeTokenizer,
        seq_len: int = 512,
        batch_size: int = 4,
        text_field: Optional[str] = None,
        shuffle: bool = True,
        seed: int = 42,
    ) -> "TokenDataset":
        """Open a `.jsonl` corpus (`text` / `messages` / `text_field`) with lazy offset streaming (＾▽＾)."""
        return cls(
            _rust_nn.TokenDataset.from_jsonl(
                str(path),
                tokenizer._rust,
                seq_len=int(seq_len),
                batch_size=int(batch_size),
                text_field=str(text_field) if text_field is not None else None,
                shuffle=bool(shuffle),
                seed=int(seed),
            )
        )

    @classmethod
    def from_text(
        cls,
        path: str,
        tokenizer: BpeTokenizer,
        seq_len: int = 512,
        batch_size: int = 4,
        shuffle: bool = True,
        seed: int = 42,
    ) -> "TokenDataset":
        """Open a plain-text `.txt` corpus with lazy line-offset streaming (＾▽＾)."""
        return cls(
            _rust_nn.TokenDataset.from_text(
                str(path),
                tokenizer._rust,
                seq_len=int(seq_len),
                batch_size=int(batch_size),
                shuffle=bool(shuffle),
                seed=int(seed),
            )
        )

    def next_batch(self) -> Optional[Dict[str, Any]]:
        """Load the next `(batch, seq_len)` token batch dict, or `None` at EOF (o´∀｀o)."""
        res = self._rust.next_batch()
        if res is None:
            return None
        input_ids, targets, batch, seq_len = res
        return {
            "input_ids": list(input_ids),
            "targets": list(targets),
            "batch": int(batch),
            "seq_len": int(seq_len),
        }

    def checkpoint_offset(self) -> int:
        """Return the current batch step cursor for checkpointing (＾ω＾)."""
        return int(self._rust.checkpoint_offset())

    def seek(self, step: int) -> None:
        """Seek directly to batch `step` for checkpoint resumption (＾▽＾)."""
        self._rust.seek(int(step))

    def reset(self) -> None:
        """Reset the batch cursor back to step 0 (＾ω＾)."""
        self._rust.reset()

    def num_batches(self) -> int:
        """Return the total number of batches in the dataset."""
        return int(self._rust.num_batches())

    def __len__(self) -> int:
        return int(self._rust.__len__())

    def __iter__(self) -> "TokenDataset":
        return self

    def __next__(self) -> Dict[str, Any]:
        batch = self.next_batch()
        if batch is None:
            raise StopIteration
        return batch


def _debug_log(msg: str) -> None:
    if os.environ.get("OCHREML_DEBUG") == "1":
        sys.stderr.write(f"[ochreml] {msg}\n")
        sys.stderr.flush()


def _peak_rss_mb() -> float:
    """Return true process Peak RSS in MB (prefers Linux `/proc/self/status` VmHWM over inherited fork `ru_maxrss`)."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 2)
        except OSError:
            pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(rss / divisor, 2)


def _hf_download(
    url: str,
    dst: Path,
    token: Optional[str] = None,
    optional: bool = False,
) -> bool:
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "ochreml-hub/0.3"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    tmp_path = dst.with_name(dst.name + ".part")
    _debug_log(f"Downloading {url} -> {dst}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
        os.replace(tmp_path, dst)
        return True
    except urllib.error.HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if optional and exc.code == 404:
            return False
        raise RuntimeError(f"Failed to download '{url}': HTTP {exc.code} ( >_< )") from exc
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class KVCache:
    """Pre-allocated Key-Value cache [batch, num_kv_heads, max_seq_len, head_dim] (＾▽＾)."""

    def __init__(
        self,
        batch: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: str = "f32",
    ) -> None:
        self._rust = _rust_nn.KVCache(
            int(batch),
            int(num_kv_heads),
            int(max_seq_len),
            int(head_dim),
            dtype=str(dtype),
        )

    @classmethod
    def _from_rust(cls, rust_cache: _rust_nn.KVCache) -> "KVCache":
        obj = cls.__new__(cls)
        obj._rust = rust_cache
        return obj

    def reset(self) -> None:
        self._rust.reset()

    def cur_len(self) -> int:
        return int(self._rust.cur_len())

    def byte_len(self) -> int:
        return int(self._rust.byte_len())

    @property
    def dtype(self) -> str:
        return str(self._rust.dtype)

    @property
    def max_seq_len(self) -> int:
        return int(self._rust.max_seq_len)


class MultiHeadAttention(Module):
    """MHA / GQA / MQA layer with optional RoPE and KVCache (*≧ω≦*)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        bias: bool = True,
        causal: bool = False,
        use_rope: bool = False,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads is not None else self.num_heads
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.MultiHeadAttention(
            self.d_model,
            self.num_heads,
            num_kv_heads=self.num_kv_heads,
            bias=bool(bias),
            causal=bool(causal),
            use_rope=bool(use_rope),
            max_seq_len=int(max_seq_len),
            rope_theta=float(rope_theta),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> Tensor:
        return Tensor._from_rust(
            self._rust.forward(
                _unwrap_tensor(q),
                _unwrap_tensor(k),
                _unwrap_tensor(v),
                kv_cache=kv_cache._rust if kv_cache is not None else None,
            )
        )


class SwiGLU(Module):
    """SwiGLU feed-forward block: down(silu(gate(x)) * up(x)) (＾▽＾)."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        bias: bool = False,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.SwiGLU(
            int(d_model), int(hidden_dim), bias=bool(bias), dtype=dt, device=dev, seed=int(seed)
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_rust(self._rust.forward(_unwrap_tensor(x)))


class FeedForward(Module):
    """Transformer FeedForward block: fc1 -> GELU -> fc2 (o´∀｀o)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        bias: bool = True,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.FeedForward(
            int(d_model), int(d_ff), bias=bool(bias), dtype=dt, device=dev, seed=int(seed)
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_rust(self._rust.forward(_unwrap_tensor(x)))


class TransformerEncoderLayer(Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        pre_norm: bool = True,
        bias: bool = True,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.TransformerEncoderLayer(
            int(d_model),
            int(num_heads),
            int(d_ff),
            eps=float(eps),
            pre_norm=bool(pre_norm),
            bias=bool(bias),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_rust(self._rust.forward(_unwrap_tensor(x)))


class TransformerEncoder(Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        pre_norm: bool = True,
        bias: bool = True,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.TransformerEncoder(
            int(num_layers),
            int(d_model),
            int(num_heads),
            int(d_ff),
            eps=float(eps),
            pre_norm=bool(pre_norm),
            bias=bool(bias),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_rust(self._rust.forward(_unwrap_tensor(x)))


class TransformerDecoderLayer(Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        with_cross_attn: bool = True,
        use_swiglu: bool = False,
        pre_norm: bool = True,
        bias: bool = True,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.TransformerDecoderLayer(
            int(d_model),
            int(num_heads),
            int(d_ff),
            eps=float(eps),
            with_cross_attn=bool(with_cross_attn),
            use_swiglu=bool(use_swiglu),
            pre_norm=bool(pre_norm),
            bias=bool(bias),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(
        self,
        x: Tensor,
        memory: Optional[Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> Tensor:
        return Tensor._from_rust(
            self._rust.forward(
                _unwrap_tensor(x),
                memory=_unwrap_tensor(memory) if memory is not None else None,
                kv_cache=kv_cache._rust if kv_cache is not None else None,
            )
        )


class TransformerDecoder(Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        eps: float = 1e-5,
        with_cross_attn: bool = True,
        use_swiglu: bool = False,
        pre_norm: bool = True,
        bias: bool = True,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.TransformerDecoder(
            int(num_layers),
            int(d_model),
            int(num_heads),
            int(d_ff),
            eps=float(eps),
            with_cross_attn=bool(with_cross_attn),
            use_swiglu=bool(use_swiglu),
            pre_norm=bool(pre_norm),
            bias=bool(bias),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def forward(
        self,
        x: Tensor,
        memory: Optional[Tensor] = None,
        kv_caches: Optional[Sequence[KVCache]] = None,
    ) -> Tensor:
        raw_caches = None if kv_caches is None else [c._rust for c in kv_caches]
        return Tensor._from_rust(
            self._rust.forward(
                _unwrap_tensor(x),
                memory=_unwrap_tensor(memory) if memory is not None else None,
                kv_caches=raw_caches,
            )
        )


class CausalLM(Module):
    """
    LLaMA-style Causal Language Model with RMSNorm, GQA+RoPE, SwiGLU,
    zero-GIL `generate()`, and `.dit` Tag 101 persistence (*≧ω≦*).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: Optional[int] = None,
        ffn_hidden_dim: Optional[int] = None,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self._rust = _rust_nn.CausalLM(
            int(vocab_size),
            int(d_model),
            int(num_layers),
            int(num_heads),
            num_kv_heads=num_kv_heads,
            ffn_hidden_dim=ffn_hidden_dim,
            max_seq_len=int(max_seq_len),
            rope_theta=float(rope_theta),
            norm_eps=float(norm_eps),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._sync_from_rust()

    def _sync_from_rust(self) -> None:
        self.vocab_size = int(self._rust.vocab_size)
        self.d_model = int(self._rust.d_model)
        self.num_layers = int(self._rust.num_layers)
        self.num_heads = int(self._rust.num_heads)
        self.num_kv_heads = int(self._rust.num_kv_heads)
        self.head_dim = int(self._rust.head_dim)
        self.tie_word_embeddings = bool(self._rust.tie_word_embeddings)
        self.ffn_hidden_dim = int(self._rust.ffn_hidden_dim)
        self.max_seq_len = int(self._rust.max_seq_len)
        self.rope_theta = float(self._rust.rope_theta)
        self.norm_eps = float(self._rust.norm_eps)
        self.dtype = _public_dtype(self._rust.dtype)
        self.device = str(self._rust.device)
        rust_tok = self._rust.tokenizer()
        self._tokenizer: Optional[BpeTokenizer] = (
            BpeTokenizer._from_rust(rust_tok) if rust_tok is not None else None
        )
        self.last_generation_stats: Optional[Dict[str, Any]] = None
        # Lazy cache: avoid eagerly cloning multi-GB Rust weights into Python unless `.parameters()` is requested.
        self._cached_params: Optional[List[Parameter]] = None

    @property
    def tokenizer(self) -> Optional[BpeTokenizer]:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tok: Optional[BpeTokenizer]) -> None:
        self._tokenizer = tok

    @classmethod
    def _from_rust(
        cls, rust_lm: _rust_nn.CausalLM, device: Optional[str] = None
    ) -> "CausalLM":
        obj = cls.__new__(cls)
        Module.__init__(obj)
        obj._rust = rust_lm
        obj._sync_from_rust()
        if device is not None:
            obj.device = device
        return obj

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str,
        device: Optional[str] = None,
        dtype: str = "bf16",
        quant: Optional[str] = None,
        max_seq_len: Optional[int] = 2048,
        kv_dtype: str = "f16",
        save_dit: Optional[str] = None,
        cache_dir: Optional[str] = None,
        token: Optional[str] = None,
    ) -> "CausalLM":
        """Load a HuggingFace SafeTensors model (local path or HF repo ID) cleanly with zero stdout (＾▽＾)."""
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        raw_ref = str(repo_id_or_dir)
        local_path = Path(raw_ref).expanduser()

        if local_path.exists():
            resolved_path = local_path
        else:
            looks_local = (
                raw_ref.startswith(("/", "./", "../", "~"))
                or raw_ref.endswith((".safetensors", ".json"))
                or "/" not in raw_ref
            )
            if looks_local:
                raise FileNotFoundError(
                    f"Model path '{repo_id_or_dir}' does not exist (´；ω；`)"
                )
            hub_root = (
                Path(cache_dir).expanduser()
                if cache_dir is not None
                else Path.home() / ".cache" / "ochreml" / "hub"
            )
            repo_dir = hub_root / raw_ref.replace("/", "__")
            repo_dir.mkdir(parents=True, exist_ok=True)
            auth_token = (
                token
                or os.environ.get("HF_TOKEN")
                or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            )
            base_url = f"https://huggingface.co/{raw_ref}/resolve/main"
            _hf_download(f"{base_url}/config.json", repo_dir / "config.json", auth_token)
            _hf_download(
                f"{base_url}/tokenizer.json",
                repo_dir / "tokenizer.json",
                auth_token,
                optional=True,
            )
            single_ok = _hf_download(
                f"{base_url}/model.safetensors",
                repo_dir / "model.safetensors",
                auth_token,
                optional=True,
            )
            if not single_ok:
                idx_path = repo_dir / "model.safetensors.index.json"
                _hf_download(
                    f"{base_url}/model.safetensors.index.json",
                    idx_path,
                    auth_token,
                )
                index_obj = json.loads(idx_path.read_text(encoding="utf-8"))
                weight_map = index_obj.get("weight_map") or {}
                for shard_name in sorted(set(weight_map.values())):
                    _hf_download(
                        f"{base_url}/{shard_name}",
                        repo_dir / shard_name,
                        auth_token,
                    )
            resolved_path = repo_dir

        rust_lm = _rust_nn.CausalLM.from_safetensors(
            str(resolved_path),
            config_path=None,
            device=dev,
            dtype=dt,
            quant=quant,
            max_seq_len=int(max_seq_len) if max_seq_len is not None else None,
            kv_dtype=str(kv_dtype),
        )
        model = cls._from_rust(rust_lm, dev)
        if model._tokenizer is None:
            tok_dir = resolved_path if resolved_path.is_dir() else resolved_path.parent
            tok_file = tok_dir / "tokenizer.json"
            if tok_file.is_file():
                model._tokenizer = BpeTokenizer.from_file(str(tok_file))
        if save_dit is not None:
            model.save(save_dit)
        return model

    @classmethod
    def from_gguf(
        cls,
        path: str,
        device: Optional[str] = None,
        max_seq_len: Optional[int] = None,
        kv_dtype: str = "f16",
    ) -> "CausalLM":
        """Load a GGUF v2/v3 model and attach its embedded `BpeTokenizer` with zero stdout (*≧ω≦*)."""
        dev = _resolve_device(device)
        rust_lm, rust_tok = _rust_nn.CausalLM.from_gguf(
            str(path),
            device=dev,
            max_seq_len=int(max_seq_len) if max_seq_len is not None else None,
            kv_dtype=str(kv_dtype),
        )
        model = cls._from_rust(rust_lm, dev)
        if rust_tok is not None:
            model._tokenizer = BpeTokenizer._from_rust(rust_tok)
        return model

    def _resolve_stop_tokens(
        self,
        eos_token_id: Optional[int],
        stop_token_ids: Optional[Sequence[int]],
    ) -> List[int]:
        if stop_token_ids is not None:
            return [int(t) for t in stop_token_ids]
        if eos_token_id is not None:
            return [int(eos_token_id)]
        if self._tokenizer is not None:
            return list(self._tokenizer.stop_token_ids)
        return []

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        kv_dtype: Optional[str] = "f16",
        seed: int = 42,
    ) -> Iterator[int]:
        """Yield generated token IDs one-by-one via zero-GIL Rust `DecodeSession` (＾▽＾)."""
        stops = self._resolve_stop_tokens(eos_token_id, stop_token_ids)
        session = self._rust.begin_decode(
            [int(t) for t in prompt_ids],
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            stop_token_ids=stops,
            kv_dtype=str(kv_dtype) if kv_dtype is not None else None,
            seed=int(seed),
        )
        t0 = time.perf_counter()
        tokens_generated = 0
        try:
            while True:
                tok = session.next_token()
                if tok is None:
                    break
                tokens_generated += 1
                yield int(tok)
        finally:
            elapsed = max(time.perf_counter() - t0, 1e-9)
            self.last_generation_stats = {
                "tokens": tokens_generated,
                "elapsed_s": round(elapsed, 4),
                "tok_per_s": round(tokens_generated / elapsed, 2),
                "peak_rss_mb": _peak_rss_mb(),
            }

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    def new_kv_caches(self, batch: int = 1) -> List[KVCache]:
        return [KVCache._from_rust(c) for c in self._rust.new_kv_caches(int(batch))]

    def forward(
        self,
        input_ids: Any,
        batch: Optional[int] = None,
        seq_len: Optional[int] = None,
        kv_caches: Optional[Sequence[KVCache]] = None,
    ) -> Tensor:
        raw_caches = None if kv_caches is None else [c._rust for c in kv_caches]
        return Tensor._from_rust(
            self._rust.forward(
                input_ids, batch=batch, seq_len=seq_len, kv_caches=raw_caches
            )
        )

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 42,
        eos_token_id: Optional[int] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        kv_dtype: Optional[str] = None,
    ) -> List[int]:
        """Generate tokens zero-GIL in Rust using pre-allocated KVCaches (＾▽＾)."""
        stops = self._resolve_stop_tokens(eos_token_id, stop_token_ids)
        return list(
            self._rust.generate(
                [int(t) for t in prompt_ids],
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                stop_token_ids=stops,
                kv_dtype=str(kv_dtype) if kv_dtype is not None else None,
                seed=int(seed),
            )
        )

    def weight_bytes(self) -> int:
        return int(self._rust.weight_bytes())

    def optimizer_step(self) -> int:
        """Return the AdamW step count persisted on the accelerator (``0`` if none) (＾▽＾).

        On CUDA, AdamW moments stay in VRAM between ``train_steps`` / ``train_dataset``
        calls, so chunked training loops continue the same optimizer trajectory.
        """
        return int(self._rust.optimizer_step())

    def reset_optimizer_state(self) -> None:
        """Drop persisted AdamW moments and free their VRAM (＾▽＾).

        Call this after a throwaway benchmark run, before switching datasets, or before
        inference when VRAM is tight. The next training call restarts AdamW at ``t = 0``.
        """
        self._rust.reset_optimizer_state()

    def quant_summary(self) -> str:
        return str(self._rust.quant_summary())

    def train_steps(
        self,
        input_ids: Any,
        targets: Any,
        batch: Optional[int] = None,
        seq_len: Optional[int] = None,
        steps: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        grad_clip: Optional[float] = None,
        checkpoint: bool = False,
        grad_accum_steps: int = 1,
        warmup_steps: int = 0,
        min_lr: Optional[float] = None,
        chunk_tokens: int = 64,
        use_loss_scaler: bool = False,
        optimizer_8bit: bool = False,
        use_muon: bool = False,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        zero_stage: int = 0,
    ) -> List[float]:
        """Run zero-GIL multi-step AdamW / 8-bit AdamW / Muon + Chunked CrossEntropy training in Rust (＾▽＾)."""
        losses = list(
            self._rust.train_steps(
                input_ids,
                targets,
                batch=int(batch) if batch is not None else None,
                seq_len=int(seq_len) if seq_len is not None else None,
                steps=int(steps),
                lr=float(lr),
                weight_decay=float(weight_decay),
                grad_clip=float(grad_clip) if grad_clip is not None else None,
                checkpoint=bool(checkpoint),
                grad_accum_steps=int(grad_accum_steps),
                warmup_steps=int(warmup_steps),
                min_lr=float(min_lr) if min_lr is not None else None,
                chunk_tokens=int(chunk_tokens),
                use_loss_scaler=bool(use_loss_scaler),
                optimizer_8bit=bool(optimizer_8bit),
                use_muon=bool(use_muon),
                muon_lr=float(muon_lr),
                muon_momentum=float(muon_momentum),
                muon_ns_steps=int(muon_ns_steps),
                zero_stage=int(zero_stage),
            )
        )
        self._cached_params = None
        return losses

    def train_dataset(
        self,
        dataset: TokenDataset,
        steps: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        grad_clip: Optional[float] = None,
        checkpoint: bool = False,
        grad_accum_steps: int = 1,
        warmup_steps: int = 0,
        min_lr: Optional[float] = None,
        chunk_tokens: int = 64,
        use_loss_scaler: bool = False,
        optimizer_8bit: bool = False,
        use_muon: bool = False,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        zero_stage: int = 0,
    ) -> List[float]:
        """Run persistent zero-GIL multi-step AdamW / 8-bit AdamW / Muon training over a streaming `TokenDataset` (*≧ω≦*).

        On CUDA GPUs, model weights and optimizer states (AdamW, 8-bit AdamW, or GPU-resident Muon)
        remain resident in VRAM across all `steps` batches without per-step host<->GPU weight round-trips.
        """
        losses = list(
            self._rust.train_dataset(
                dataset._rust,
                steps=int(steps),
                lr=float(lr),
                weight_decay=float(weight_decay),
                grad_clip=float(grad_clip) if grad_clip is not None else None,
                checkpoint=bool(checkpoint),
                grad_accum_steps=int(grad_accum_steps),
                warmup_steps=int(warmup_steps),
                min_lr=float(min_lr) if min_lr is not None else None,
                chunk_tokens=int(chunk_tokens),
                use_loss_scaler=bool(use_loss_scaler),
                optimizer_8bit=bool(optimizer_8bit),
                use_muon=bool(use_muon),
                muon_lr=float(muon_lr),
                muon_momentum=float(muon_momentum),
                muon_ns_steps=int(muon_ns_steps),
                zero_stage=int(zero_stage),
            )
        )
        self._cached_params = None
        return losses

    def attach_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> None:
        """Attach zero-initialized LoRA adapters to target linear projections (＾▽＾)."""
        targets = [str(m) for m in target_modules] if target_modules is not None else None
        self._rust.attach_lora(
            rank=int(rank),
            alpha=float(alpha),
            target_modules=targets,
            seed=int(seed),
        )

    def train_lora_steps(
        self,
        input_ids: Any,
        targets: Any,
        batch: Optional[int] = None,
        seq_len: Optional[int] = None,
        steps: int = 1,
        lr: float = 2e-4,
        min_lr: Optional[float] = None,
        warmup_steps: int = 0,
        weight_decay: float = 0.01,
        grad_clip: Optional[float] = 1.0,
        checkpoint: bool = True,
        grad_accum_steps: int = 1,
        chunk_tokens: int = 64,
        optimizer: str = "adamw8bit",
        use_loss_scaler: bool = False,
    ) -> List[float]:
        """Run zero-GIL QLoRA fine-tuning on attached LoRA adapters while keeping base weights frozen (*≧ω≦*)."""
        return list(
            self._rust.train_lora_steps(
                input_ids,
                targets,
                batch=int(batch) if batch is not None else None,
                seq_len=int(seq_len) if seq_len is not None else None,
                steps=int(steps),
                lr=float(lr),
                min_lr=float(min_lr) if min_lr is not None else None,
                warmup_steps=int(warmup_steps),
                weight_decay=float(weight_decay),
                grad_clip=float(grad_clip) if grad_clip is not None else None,
                checkpoint=bool(checkpoint),
                grad_accum_steps=int(grad_accum_steps),
                chunk_tokens=int(chunk_tokens),
                optimizer=str(optimizer),
                use_loss_scaler=bool(use_loss_scaler),
            )
        )

    def train_lora_dataset(
        self,
        dataset: TokenDataset,
        steps: int = 1,
        lr: float = 2e-4,
        min_lr: Optional[float] = None,
        warmup_steps: int = 0,
        weight_decay: float = 0.01,
        grad_clip: Optional[float] = 1.0,
        checkpoint: bool = True,
        grad_accum_steps: int = 1,
        chunk_tokens: int = 64,
        optimizer: str = "adamw8bit",
        use_loss_scaler: bool = False,
    ) -> List[float]:
        """Run persistent zero-GIL QLoRA fine-tuning directly over a streaming `TokenDataset` (*≧ω≦*).

        On CUDA GPUs, compact frozen base weights (`NF4`/`Q4_0`/`Q4_K`/`Q8_0`/`BF16`/`F16`) and
        trainable LoRA adapters remain resident in VRAM across all `steps` batches.
        """
        return list(
            self._rust.train_lora_dataset(
                dataset._rust,
                steps=int(steps),
                lr=float(lr),
                min_lr=float(min_lr) if min_lr is not None else None,
                warmup_steps=int(warmup_steps),
                weight_decay=float(weight_decay),
                grad_clip=float(grad_clip) if grad_clip is not None else None,
                checkpoint=bool(checkpoint),
                grad_accum_steps=int(grad_accum_steps),
                chunk_tokens=int(chunk_tokens),
                optimizer=str(optimizer),
                use_loss_scaler=bool(use_loss_scaler),
            )
        )

    def save_lora(self, path: str) -> None:
        """Save attached LoRA adapters to a `.dit` (`TAG 102`) file (＾ω＾)."""
        self._rust.save_lora(validate_dit_path(path))

    def load_lora(self, path: str) -> None:
        """Load and attach LoRA adapters from a `.dit` (`TAG 102`) file (＾▽＾)."""
        self._rust.load_lora(validate_dit_path(path))

    def save_safetensors(self, path: str, lora_only: bool = False) -> None:
        """Export attached LoRA adapters or full merged model weights to `.safetensors` (*≧ω≦*)."""
        self._rust.save_safetensors(str(path), lora_only=bool(lora_only))

    @property
    def has_lora(self) -> bool:
        """Return `True` when LoRA adapters are attached to this model."""
        return bool(self._rust.has_lora)

    @property
    def lora_num_parameters(self) -> int:
        """Return total number of trainable scalar LoRA parameters (`0` if unattached)."""
        return int(self._rust.lora_num_parameters)

    def num_parameters(self) -> int:
        return int(self._rust.num_parameters())

    def to_dit_bytes(self) -> bytes:
        return bytes(self._rust.to_dit_bytes())

    @classmethod
    def from_dit_bytes(
        cls, data: bytes, device: Optional[str] = None
    ) -> "CausalLM":
        dev = _resolve_device(device)
        return cls._from_rust(_rust_nn.CausalLM.from_dit_bytes(data, dev), dev)

    def save(self, path: str) -> None:
        self._rust.save(validate_dit_path(path))

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "CausalLM":
        dev = _resolve_device(device)
        return cls._from_rust(_rust_nn.CausalLM.load(validate_dit_path(path), dev), dev)


class LoRALinear(Module):
    """Low-Rank Adaptation wrapper around a frozen Linear layer (o´∀｀o)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 8.0,
        bias: bool = True,
        dtype: str = "float32",
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        dt = _normalize_dtype(dtype)
        dev = _resolve_device(device)
        self.dtype = _public_dtype(dt)
        self.device = dev
        self._rust = _rust_nn.LoRALinear(
            int(in_features),
            int(out_features),
            rank=int(rank),
            alpha=float(alpha),
            bias=bool(bias),
            dtype=dt,
            device=dev,
            seed=int(seed),
        )
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    @classmethod
    def from_linear(
        cls,
        linear: Linear,
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 42,
    ) -> "LoRALinear":
        obj = cls.__new__(cls)
        Module.__init__(obj)
        obj.dtype = linear.dtype
        obj.device = linear.device
        obj._rust = _rust_nn.LoRALinear.from_linear(
            linear.weight._tensor,
            bias=linear.bias._tensor if linear.bias is not None else None,
            rank=int(rank),
            alpha=float(alpha),
            seed=int(seed),
        )
        obj._cached_params = [Parameter._from_rust(p) for p in obj._rust.parameters()]
        return obj

    def _rust_owned_parameters(self) -> List[Parameter]:
        if self._cached_params is None:
            self._cached_params = [
                Parameter._from_rust(p) for p in self._rust.parameters()
            ]
        return self._cached_params

    @property
    def lora_a(self) -> Parameter:
        return self._cached_params[0]

    @property
    def lora_b(self) -> Parameter:
        return self._cached_params[1]

    @property
    def merged(self) -> bool:
        return bool(self._rust.merged)

    @property
    def rank(self) -> int:
        return int(self._rust.rank)

    @property
    def alpha(self) -> float:
        return float(self._rust.alpha)

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_rust(self._rust.forward(_unwrap_tensor(x)))

    def merge_weights(self) -> None:
        self._rust.merge_weights()

    def unmerge_weights(self) -> None:
        self._rust.unmerge_weights()

    def save_adapter_bytes(self, name: str = "default") -> bytes:
        return bytes(self._rust.save_adapter_bytes(name=name))

    def load_adapter_bytes(self, data: bytes, name: str = "default") -> None:
        self._rust.load_adapter_bytes(data, name=name)
        self._cached_params = [Parameter._from_rust(p) for p in self._rust.parameters()]

    def save_adapter(self, path: str, name: str = "default") -> None:
        with open(validate_dit_path(path), "wb") as f:
            f.write(self.save_adapter_bytes(name=name))

    def load_adapter(self, path: str, name: str = "default") -> None:
        with open(validate_dit_path(path), "rb") as f:
            self.load_adapter_bytes(f.read(), name=name)


class LoRAAdapterState:
    """Named LoRA adapter state dictionary persisted via `.dit` Tag 102 (*≧ω≦*)."""

    def __init__(self) -> None:
        self._rust = _rust_nn.LoRAAdapterState()

    @classmethod
    def _from_rust(
        cls, rust_state: _rust_nn.LoRAAdapterState, device: Optional[str] = None
    ) -> "LoRAAdapterState":
        obj = cls.__new__(cls)
        obj._rust = rust_state
        return obj

    def insert(self, name: str, layer: LoRALinear) -> None:
        self._rust.insert(name, layer._rust)

    def apply_to(self, name: str, target: LoRALinear) -> None:
        self._rust.apply_to(name, target._rust)
        target._cached_params = [Parameter._from_rust(p) for p in target._rust.parameters()]

    def names(self) -> List[str]:
        return list(self._rust.names())

    def to_dit_bytes(self) -> bytes:
        return bytes(self._rust.to_dit_bytes())

    @classmethod
    def from_dit_bytes(
        cls, data: bytes, device: Optional[str] = None
    ) -> "LoRAAdapterState":
        dev = _resolve_device(device)
        return cls._from_rust(_rust_nn.LoRAAdapterState.from_dit_bytes(data, dev), dev)

    def save(self, path: str) -> None:
        self._rust.save(validate_dit_path(path))

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LoRAAdapterState":
        dev = _resolve_device(device)
        return cls._from_rust(
            _rust_nn.LoRAAdapterState.load(validate_dit_path(path), dev), dev
        )
