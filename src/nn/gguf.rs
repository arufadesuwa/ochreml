// OchreML Native Rust GGUF v2/v3 Streaming Loader (*≧ω≦*)
// Parses GGUF v2/v3 metadata (all 13 KV types), streams F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K
// tensors directly into QuantizedMatrix without f32 expansion, and extracts embedded BpeTokenizer.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::attention::{KVCacheDType, RoPE, RopeScaling};
use crate::nn::dtype::DType;
use crate::nn::quant::{QuantType, QuantizedMatrix};
use crate::nn::tokenizer::BpeTokenizer;
use crate::nn::transformer::{CausalLM, CausalLMConfig, CompactBlock, CompactWeights};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_GGUF_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: usize = 2_000_000;
const MAX_GGUF_KV_COUNT: usize = 1_000_000;
const MAX_GGUF_TENSOR_COUNT: usize = 200_000;

/// Value stored inside GGUF metadata key-value pairs (all 13 spec types) (＾ω＾)
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    /// Returns `&str` if this value is `GgufValue::String`.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns a `u64` if this value is an unsigned or non-negative signed integer variant.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::UInt8(v) => Some(*v as u64),
            GgufValue::Int8(v) if *v >= 0 => Some(*v as u64),
            GgufValue::UInt16(v) => Some(*v as u64),
            GgufValue::Int16(v) if *v >= 0 => Some(*v as u64),
            GgufValue::UInt32(v) => Some(*v as u64),
            GgufValue::Int32(v) if *v >= 0 => Some(*v as u64),
            GgufValue::UInt64(v) => Some(*v),
            GgufValue::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// Returns an `i64` if this value is an integer variant fitting in `i64`.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::UInt8(v) => Some(*v as i64),
            GgufValue::Int8(v) => Some(*v as i64),
            GgufValue::UInt16(v) => Some(*v as i64),
            GgufValue::Int16(v) => Some(*v as i64),
            GgufValue::UInt32(v) => Some(*v as i64),
            GgufValue::Int32(v) => Some(*v as i64),
            GgufValue::UInt64(v) => i64::try_from(*v).ok(),
            GgufValue::Int64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns a `usize` if this value is a non-negative integer fitting in `usize`.
    #[inline]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    /// Returns an `f32` if this value is numeric (float or integer).
    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::Float32(v) => Some(*v),
            GgufValue::Float64(v) => Some(*v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }

    /// Returns a `bool` if this value is `GgufValue::Bool`.
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Converts a `GgufValue::Array` of `String` elements into `Vec<String>`.
    pub fn as_str_vec(&self) -> Option<Vec<String>> {
        let GgufValue::Array(items) = self else {
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let s = item.as_str()?;
            out.push(s.to_owned());
        }
        Some(out)
    }

    fn type_tag(&self) -> u32 {
        match self {
            GgufValue::UInt8(_) => 0,
            GgufValue::Int8(_) => 1,
            GgufValue::UInt16(_) => 2,
            GgufValue::Int16(_) => 3,
            GgufValue::UInt32(_) => 4,
            GgufValue::Int32(_) => 5,
            GgufValue::Float32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::String(_) => 8,
            GgufValue::Array(_) => 9,
            GgufValue::UInt64(_) => 10,
            GgufValue::Int64(_) => 11,
            GgufValue::Float64(_) => 12,
        }
    }
}

/// Tensor metadata entry parsed from a GGUF file header (＾ω＾)
#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    /// GGML dimensions `[ne0, ne1, ...]` where `ne0` is the innermost contiguous row length.
    pub dims: Vec<usize>,
    pub qtype: QuantType,
    pub offset: u64,
}

/// Streaming GGUF v2/v3 file reader (*≧ω≦*)
#[derive(Debug)]
pub struct GgufFile {
    path: std::path::PathBuf,
    file_len: u64,
    pub version: u32,
    pub alignment: u64,
    pub tensor_data_offset: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensorInfo>,
}

impl GgufFile {
    /// Opens and parses the GGUF v2/v3 header, KV metadata table, and tensor directory (＾ω＾)
    pub fn open(path: &Path) -> OchreResult<Self> {
        let file = File::open(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to open GGUF file '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?;
        let file_len = file
            .metadata()
            .map_err(|err| {
                OchreError::General(format!(
                    "Failed to stat GGUF file '{}': {err} (´；ω；`)",
                    path.display()
                ))
            })?
            .len();

        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic).map_err(|err| {
            OchreError::General(format!("Failed to read GGUF magic: {err} (´；ω；`)"))
        })?;
        if &magic != GGUF_MAGIC {
            return Err(OchreError::InvalidParameter(format!(
                "Invalid GGUF magic in '{}'",
                path.display()
            )));
        }

        let version = read_u32(&mut reader)?;
        if version != 2 && version != 3 {
            return Err(OchreError::InvalidParameter(format!(
                "Unsupported GGUF version {version}; expected 2 or 3"
            )));
        }

        let tensor_count = usize::try_from(read_u64(&mut reader)?)
            .map_err(|_| OchreError::InvalidParameter("GGUF tensor_count overflow".into()))?;
        let kv_count = usize::try_from(read_u64(&mut reader)?)
            .map_err(|_| OchreError::InvalidParameter("GGUF metadata_kv_count overflow".into()))?;
        if kv_count > MAX_GGUF_KV_COUNT || tensor_count > MAX_GGUF_TENSOR_COUNT {
            return Err(OchreError::InvalidParameter(format!(
                "GGUF header counts exceed safety limits (kv={kv_count}, tensors={tensor_count})"
            )));
        }

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = read_gguf_string(&mut reader)?;
            let val_type = read_u32(&mut reader)?;
            let val = read_gguf_value(&mut reader, val_type, 0)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_gguf_string(&mut reader)?;
            let n_dims = read_u32(&mut reader)? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(OchreError::InvalidParameter(format!(
                    "GGUF tensor '{name}' has invalid n_dims={n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = usize::try_from(read_u64(&mut reader)?).map_err(|_| {
                    OchreError::InvalidParameter(format!("GGUF tensor '{name}' dim overflow"))
                })?;
                dims.push(d);
            }
            let ggml_type = read_u32(&mut reader)?;
            let qtype = ggml_type_to_quant(ggml_type, &name)?;
            let offset = read_u64(&mut reader)?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    qtype,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .filter(|&a| a > 0)
            .unwrap_or(32);

        let header_end = reader.stream_position().map_err(|err| {
            OchreError::General(format!(
                "Failed to query GGUF stream position: {err} (´；ω；`)"
            ))
        })?;
        let tensor_data_offset = align_up(header_end, alignment)?;
        if tensor_data_offset > file_len {
            return Err(OchreError::InvalidParameter(format!(
                "GGUF tensor_data_offset ({tensor_data_offset}) exceeds file size ({file_len})"
            )));
        }

        Ok(Self {
            path: path.to_path_buf(),
            file_len,
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
        })
    }

    /// Looks up a metadata entry by exact key.
    #[inline]
    pub fn kv(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Returns `true` if `name` is present in the tensor directory.
    #[inline]
    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns tensor metadata for `name` if present.
    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    /// Streams a 1D tensor (norm weights or biases) into a `Vec<f32>` via `File::seek` + `read_exact`.
    pub fn read_f32_vec(&self, name: &str) -> OchreResult<Vec<f32>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| OchreError::InvalidParameter(format!("Missing GGUF tensor '{name}'")))?;
        let len: usize = info
            .dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OchreError::InvalidParameter("GGUF 1D tensor length overflow".into()))?;
        let row_bytes = info.qtype.row_bytes(len)?;
        let abs_offset = self
            .tensor_data_offset
            .checked_add(info.offset)
            .ok_or_else(|| OchreError::InvalidParameter("GGUF tensor offset overflow".into()))?;
        let abs_end = abs_offset.checked_add(row_bytes as u64).ok_or_else(|| {
            OchreError::InvalidParameter("GGUF tensor end offset overflow".into())
        })?;
        if abs_end > self.file_len {
            return Err(OchreError::InvalidParameter(format!(
                "GGUF tensor '{name}' payload ({abs_end}) exceeds file size ({})",
                self.file_len
            )));
        }

        let mut file = File::open(&self.path).map_err(|err| {
            OchreError::General(format!("Failed to open GGUF file: {err} (´；ω；`)"))
        })?;
        file.seek(SeekFrom::Start(abs_offset)).map_err(|err| {
            OchreError::General(format!("Failed to seek GGUF tensor: {err} (´；ω；`)"))
        })?;
        let mut raw = vec![0u8; row_bytes];
        file.read_exact(&mut raw).map_err(|err| {
            OchreError::General(format!(
                "Failed to read GGUF tensor '{name}': {err} (´；ω；`)"
            ))
        })?;

        let qm = QuantizedMatrix::from_raw(1, len, info.qtype, raw)?;
        let mut out = vec![0.0f32; len];
        qm.gather_row_f32(0, &mut out)?;
        Ok(out)
    }

    /// Streams a 2D GGML tensor `[ne0, ne1]` directly into row-major `QuantizedMatrix [rows=ne1, cols=ne0]`
    /// with zero `f32` expansion and zero block transposing (＾▽＾)
    pub fn read_quantized_matrix(&self, name: &str) -> OchreResult<QuantizedMatrix> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| OchreError::InvalidParameter(format!("Missing GGUF tensor '{name}'")))?;
        if info.dims.len() != 2 || info.dims[0] == 0 || info.dims[1] == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "GGUF tensor '{name}' must be a non-empty 2D tensor, got dims {:?}",
                info.dims
            )));
        }
        // GGML stores ne0 contiguously per row across ne1 rows -> row-major [rows = ne1, cols = ne0].
        let cols = info.dims[0];
        let rows = info.dims[1];
        let row_bytes = info.qtype.row_bytes(cols)?;
        let byte_len = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| OchreError::InvalidParameter("GGUF matrix byte size overflow".into()))?;

        let abs_offset = self
            .tensor_data_offset
            .checked_add(info.offset)
            .ok_or_else(|| OchreError::InvalidParameter("GGUF tensor offset overflow".into()))?;
        let abs_end = abs_offset.checked_add(byte_len as u64).ok_or_else(|| {
            OchreError::InvalidParameter("GGUF tensor end offset overflow".into())
        })?;
        if abs_end > self.file_len {
            return Err(OchreError::InvalidParameter(format!(
                "GGUF tensor '{name}' payload ({abs_end}) exceeds file size ({})",
                self.file_len
            )));
        }

        let mut file = File::open(&self.path).map_err(|err| {
            OchreError::General(format!("Failed to open GGUF file: {err} (´；ω；`)"))
        })?;
        file.seek(SeekFrom::Start(abs_offset)).map_err(|err| {
            OchreError::General(format!("Failed to seek GGUF tensor: {err} (´；ω；`)"))
        })?;
        let mut raw = vec![0u8; byte_len];
        file.read_exact(&mut raw).map_err(|err| {
            OchreError::General(format!(
                "Failed to read GGUF tensor '{name}': {err} (´；ω；`)"
            ))
        })?;

        QuantizedMatrix::from_raw(rows, cols, info.qtype, raw)
    }

    /// Extracts an embedded [`BpeTokenizer`] from `tokenizer.ggml.*` metadata if present.
    pub fn extract_tokenizer(&self) -> OchreResult<Option<BpeTokenizer>> {
        let Some(tokens) = self
            .kv("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_vec())
        else {
            return Ok(None);
        };
        let model_type = self
            .kv("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let pre_type = self.kv("tokenizer.ggml.pre").and_then(|v| v.as_str());
        let merges = self
            .kv("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_vec())
            .unwrap_or_default();
        let bos_id = self
            .kv("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize());
        let eos_id = self
            .kv("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize());
        let chat_template = self
            .kv("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(str::to_owned);

        let tok = BpeTokenizer::from_gguf_metadata(
            model_type,
            pre_type,
            tokens,
            merges,
            bos_id,
            eos_id,
            chat_template,
        )?;
        Ok(Some(tok))
    }
}

/// Loads a `CausalLM` and optional embedded `BpeTokenizer` from a GGUF v2/v3 file (*≧ω≦*)
pub fn load_causal_lm_from_gguf(
    path: &Path,
    device: DeviceType,
    max_seq_len_opt: Option<usize>,
    kv_dtype: KVCacheDType,
) -> OchreResult<(CausalLM, Option<BpeTokenizer>)> {
    let gguf = GgufFile::open(path)?;
    let arch = gguf
        .kv("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama")
        .to_ascii_lowercase();

    let arch_usize = |suffix: &str| -> Option<usize> {
        let key = format!("{arch}.{suffix}");
        gguf.kv(&key).and_then(|v| v.as_usize())
    };
    let arch_f32 = |suffix: &str| -> Option<f32> {
        let key = format!("{arch}.{suffix}");
        gguf.kv(&key).and_then(|v| v.as_f32())
    };
    let arch_str = |suffix: &str| -> Option<&str> {
        let key = format!("{arch}.{suffix}");
        gguf.kv(&key).and_then(|v| v.as_str())
    };

    let d_model = arch_usize("embedding_length").ok_or_else(|| {
        OchreError::InvalidParameter(format!("GGUF missing '{arch}.embedding_length'"))
    })?;
    let num_layers = arch_usize("block_count").ok_or_else(|| {
        OchreError::InvalidParameter(format!("GGUF missing '{arch}.block_count'"))
    })?;
    let num_heads = arch_usize("attention.head_count").ok_or_else(|| {
        OchreError::InvalidParameter(format!("GGUF missing '{arch}.attention.head_count'"))
    })?;
    let num_kv_heads = arch_usize("attention.head_count_kv").unwrap_or(num_heads);
    let default_head_dim = d_model.checked_div(num_heads).unwrap_or(0);
    let head_dim = arch_usize("attention.key_length")
        .or_else(|| arch_usize("rope.dimension_count"))
        .unwrap_or(default_head_dim);
    let ffn_hidden_dim = arch_usize("feed_forward_length").ok_or_else(|| {
        OchreError::InvalidParameter(format!("GGUF missing '{arch}.feed_forward_length'"))
    })?;
    let max_seq_len =
        max_seq_len_opt.unwrap_or_else(|| arch_usize("context_length").unwrap_or(2048));
    let rope_theta = arch_f32("rope.freq_base").unwrap_or(10_000.0);
    let norm_eps = arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);

    let tok_embd_info = gguf
        .tensor_info("token_embd.weight")
        .ok_or_else(|| OchreError::InvalidParameter("GGUF missing 'token_embd.weight'".into()))?;
    let emb_rows = tok_embd_info.dims.get(1).copied().unwrap_or(0);

    let embedded_tokenizer = gguf.extract_tokenizer()?;
    let vocab_size = arch_usize("vocab_size")
        .or_else(|| embedded_tokenizer.as_ref().map(|t| t.vocab_size()))
        .unwrap_or(emb_rows);

    let tie_word_embeddings = !gguf.contains_tensor("output.weight");
    let qkv_bias = gguf.contains_tensor("blk.0.attn_q.bias");
    let qk_norm = gguf.contains_tensor("blk.0.attn_q_norm.weight")
        && gguf.contains_tensor("blk.0.attn_k_norm.weight");

    // GGUF llama/mistral models store interleaved RoPE pairs; qwen2/qwen3 store split-half pairs.
    let rope_interleaved = !matches!(arch.as_str(), "qwen2" | "qwen3");

    let rope_scaling = parse_gguf_rope_scaling(&arch_str, &arch_f32, &arch_usize)?;

    let q_info = gguf
        .tensor_info("blk.0.attn_q.weight")
        .unwrap_or(tok_embd_info);
    let dtype = match q_info.qtype {
        QuantType::F32 => DType::F32,
        QuantType::BF16 => DType::BF16,
        _ => DType::F16,
    };

    let config = CausalLMConfig {
        vocab_size,
        d_model,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        ffn_hidden_dim,
        max_seq_len,
        rope_theta,
        norm_eps,
        dtype,
        tie_word_embeddings,
        qkv_bias,
        qk_norm,
        rope_scaling: rope_scaling.clone(),
        rope_interleaved,
        kv_dtype,
    };
    config.validate()?;

    let tok_embeddings = gguf.read_quantized_matrix("token_embd.weight")?;
    let mut layers = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let prefix = format!("blk.{layer_idx}");
        let attn_norm = gguf.read_f32_vec(&format!("{prefix}.attn_norm.weight"))?;
        let q_proj = gguf.read_quantized_matrix(&format!("{prefix}.attn_q.weight"))?;
        let k_proj = gguf.read_quantized_matrix(&format!("{prefix}.attn_k.weight"))?;
        let v_proj = gguf.read_quantized_matrix(&format!("{prefix}.attn_v.weight"))?;
        let o_proj = gguf.read_quantized_matrix(&format!("{prefix}.attn_output.weight"))?;

        let q_bias = read_opt_gguf_vec(&gguf, &format!("{prefix}.attn_q.bias"))?;
        let k_bias = read_opt_gguf_vec(&gguf, &format!("{prefix}.attn_k.bias"))?;
        let v_bias = read_opt_gguf_vec(&gguf, &format!("{prefix}.attn_v.bias"))?;
        let o_bias = read_opt_gguf_vec(&gguf, &format!("{prefix}.attn_output.bias"))?;

        let q_norm = read_opt_gguf_vec(&gguf, &format!("{prefix}.attn_q_norm.weight"))?;
        let k_norm = read_opt_gguf_vec(&gguf, &format!("{prefix}.attn_k_norm.weight"))?;

        let ffn_norm = gguf.read_f32_vec(&format!("{prefix}.ffn_norm.weight"))?;
        let w_gate = gguf.read_quantized_matrix(&format!("{prefix}.ffn_gate.weight"))?;
        let w_up = gguf.read_quantized_matrix(&format!("{prefix}.ffn_up.weight"))?;
        let w_down = gguf.read_quantized_matrix(&format!("{prefix}.ffn_down.weight"))?;

        layers.push(CompactBlock {
            attn_norm,
            q_proj,
            q_bias,
            k_proj,
            k_bias,
            v_proj,
            v_bias,
            o_proj,
            o_bias,
            q_norm,
            k_norm,
            ffn_norm,
            w_gate,
            w_up,
            w_down,
        });
    }

    let final_norm = gguf.read_f32_vec("output_norm.weight")?;
    let lm_head = if tie_word_embeddings {
        None
    } else {
        Some(gguf.read_quantized_matrix("output.weight")?)
    };

    let rope = RoPE::new_with_options(
        config.head_dim,
        config.max_seq_len,
        config.rope_theta,
        config.rope_scaling.clone(),
        config.rope_interleaved,
    )?;

    let compact = CompactWeights {
        tok_embeddings,
        layers,
        final_norm,
        lm_head,
        rope,
    };

    let model = CausalLM::from_compact(config, compact, device, embedded_tokenizer.clone())?;
    Ok((model, embedded_tokenizer))
}

fn read_opt_gguf_vec(gguf: &GgufFile, name: &str) -> OchreResult<Option<Vec<f32>>> {
    if gguf.contains_tensor(name) {
        Ok(Some(gguf.read_f32_vec(name)?))
    } else {
        Ok(None)
    }
}

fn parse_gguf_rope_scaling<'a>(
    arch_str: &dyn Fn(&str) -> Option<&'a str>,
    arch_f32: &dyn Fn(&str) -> Option<f32>,
    arch_usize: &dyn Fn(&str) -> Option<usize>,
) -> OchreResult<RopeScaling> {
    let scaling_type = arch_str("rope.scaling.type")
        .unwrap_or("none")
        .to_ascii_lowercase();
    match scaling_type.as_str() {
        "none" | "" => {
            if let Some(linear) = arch_f32("rope.scale_linear")
                && (linear - 1.0).abs() > 1e-6
            {
                return Ok(RopeScaling::Linear { factor: linear });
            }
            Ok(RopeScaling::None)
        }
        "linear" => {
            let factor = arch_f32("rope.scaling.factor")
                .or_else(|| arch_f32("rope.scale_linear"))
                .ok_or_else(|| {
                    OchreError::InvalidParameter("GGUF linear rope.scaling missing factor".into())
                })?;
            Ok(RopeScaling::Linear { factor })
        }
        "llama3" => {
            let factor = arch_f32("rope.scaling.factor").ok_or_else(|| {
                OchreError::InvalidParameter("GGUF llama3 rope.scaling missing factor".into())
            })?;
            let low_freq_factor = arch_f32("rope.scaling.low_freq_factor").unwrap_or(1.0);
            let high_freq_factor = arch_f32("rope.scaling.high_freq_factor").unwrap_or(4.0);
            let original_max_position_embeddings =
                arch_usize("rope.scaling.original_context_length").unwrap_or(8192);
            Ok(RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            })
        }
        _ => Ok(RopeScaling::None),
    }
}

fn ggml_type_to_quant(ggml_type: u32, tensor_name: &str) -> OchreResult<QuantType> {
    match ggml_type {
        0 => Ok(QuantType::F32),
        1 => Ok(QuantType::F16),
        2 => Ok(QuantType::Q4_0),
        6 => Ok(QuantType::Q5_0),
        8 => Ok(QuantType::Q8_0),
        12 => Ok(QuantType::Q4_K),
        13 => Ok(QuantType::Q5_K),
        14 => Ok(QuantType::Q6_K),
        30 => Ok(QuantType::BF16),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported GGML tensor type {other} for '{tensor_name}'; supported: F32(0), F16(1), Q4_0(2), Q5_0(6), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14), BF16(30)"
        ))),
    }
}

fn quant_to_ggml_type(qtype: QuantType) -> OchreResult<u32> {
    match qtype {
        QuantType::F32 => Ok(0),
        QuantType::F16 => Ok(1),
        QuantType::Q4_0 => Ok(2),
        QuantType::Q5_0 => Ok(6),
        QuantType::Q8_0 => Ok(8),
        QuantType::Q4_K => Ok(12),
        QuantType::Q5_K => Ok(13),
        QuantType::Q6_K => Ok(14),
        QuantType::BF16 => Ok(30),
        QuantType::NF4 => Err(OchreError::InvalidParameter(
            "QuantType::NF4 has no standard GGUF GGML tensor type ( >_< )".to_string(),
        )),
    }
}

#[inline]
fn align_up(offset: u64, alignment: u64) -> OchreResult<u64> {
    if alignment == 0 {
        return Ok(offset);
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| OchreError::InvalidParameter("GGUF alignment offset overflow".into()))
    }
}

fn read_u8<R: Read>(r: &mut R) -> OchreResult<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|err| {
        OchreError::General(format!("Unexpected EOF reading GGUF u8: {err} (´；ω；`)"))
    })?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> OchreResult<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|err| {
        OchreError::General(format!("Unexpected EOF reading GGUF u16: {err} (´；ω；`)"))
    })?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> OchreResult<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|err| {
        OchreError::General(format!("Unexpected EOF reading GGUF u32: {err} (´；ω；`)"))
    })?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> OchreResult<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|err| {
        OchreError::General(format!("Unexpected EOF reading GGUF u64: {err} (´；ω；`)"))
    })?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> OchreResult<String> {
    let len = usize::try_from(read_u64(r)?)
        .map_err(|_| OchreError::InvalidParameter("GGUF string length overflow".into()))?;
    if len > MAX_GGUF_STR_BYTES {
        return Err(OchreError::InvalidParameter(format!(
            "GGUF string length {len} exceeds maximum {MAX_GGUF_STR_BYTES}"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|err| {
        OchreError::General(format!(
            "Unexpected EOF reading GGUF string: {err} (´；ω；`)"
        ))
    })?;
    String::from_utf8(buf)
        .map_err(|_| OchreError::InvalidParameter("Invalid UTF-8 in GGUF string".into()))
}

fn read_gguf_value<R: Read>(r: &mut R, val_type: u32, depth: usize) -> OchreResult<GgufValue> {
    if depth > 16 {
        return Err(OchreError::InvalidParameter(
            "GGUF array nesting exceeds maximum depth".into(),
        ));
    }
    match val_type {
        0 => Ok(GgufValue::UInt8(read_u8(r)?)),
        1 => Ok(GgufValue::Int8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::UInt16(read_u16(r)?)),
        3 => Ok(GgufValue::Int16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::UInt32(read_u32(r)?)),
        5 => Ok(GgufValue::Int32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::Float32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let len = usize::try_from(read_u64(r)?)
                .map_err(|_| OchreError::InvalidParameter("GGUF array length overflow".into()))?;
            if len > MAX_GGUF_ARRAY_LEN {
                return Err(OchreError::InvalidParameter(format!(
                    "GGUF array length {len} exceeds maximum {MAX_GGUF_ARRAY_LEN}"
                )));
            }
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_gguf_value(r, elem_type, depth + 1)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::UInt64(read_u64(r)?)),
        11 => Ok(GgufValue::Int64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::Float64(f64::from_bits(read_u64(r)?))),
        other => Err(OchreError::InvalidParameter(format!(
            "Unknown GGUF metadata value type {other}"
        ))),
    }
}

/// Writes a GGUF v3 file from `(key, GgufValue)` metadata and `(name, QuantType, dims, raw_bytes)` tensors (＾▽＾)
pub fn write_gguf_v3(
    path: &Path,
    kvs: &[(&str, GgufValue)],
    tensors: &[(&str, QuantType, &[usize], &[u8])],
) -> OchreResult<()> {
    let alignment = kvs
        .iter()
        .find(|(k, _)| *k == "general.alignment")
        .and_then(|(_, v)| v.as_u64())
        .filter(|&a| a > 0)
        .unwrap_or(32);

    let mut hdr = Vec::with_capacity(4096);
    hdr.extend_from_slice(GGUF_MAGIC);
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (key, val) in kvs {
        write_gguf_string(&mut hdr, key);
        hdr.extend_from_slice(&val.type_tag().to_le_bytes());
        write_gguf_value(&mut hdr, val)?;
    }

    let mut rel_offset = 0u64;
    for &(name, qtype, dims, data) in tensors {
        rel_offset = align_up(rel_offset, alignment)?;
        write_gguf_string(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&quant_to_ggml_type(qtype)?.to_le_bytes());
        hdr.extend_from_slice(&rel_offset.to_le_bytes());
        rel_offset = rel_offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| OchreError::InvalidParameter("GGUF tensor size overflow".into()))?;
    }

    let aligned_hdr_len = align_up(hdr.len() as u64, alignment)? as usize;
    hdr.resize(aligned_hdr_len, 0);

    let mut file = File::create(path).map_err(|err| {
        OchreError::General(format!(
            "Failed to create GGUF file '{}': {err} (´；ω；`)",
            path.display()
        ))
    })?;
    file.write_all(&hdr).map_err(|err| {
        OchreError::General(format!("Failed to write GGUF header: {err} (´；ω；`)"))
    })?;

    let mut written = 0u64;
    for &(_, _, _, data) in tensors {
        let target = align_up(written, alignment)?;
        if target > written {
            let pad = vec![0u8; (target - written) as usize];
            file.write_all(&pad).map_err(|err| {
                OchreError::General(format!("Failed to pad GGUF payload: {err} (´；ω；`)"))
            })?;
            written = target;
        }
        file.write_all(data).map_err(|err| {
            OchreError::General(format!("Failed to write GGUF tensor: {err} (´；ω；`)"))
        })?;
        written += data.len() as u64;
    }
    Ok(())
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_gguf_value(buf: &mut Vec<u8>, val: &GgufValue) -> OchreResult<()> {
    match val {
        GgufValue::UInt8(v) => buf.push(*v),
        GgufValue::Int8(v) => buf.push(*v as u8),
        GgufValue::UInt16(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Int16(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::UInt32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Int32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Float32(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Bool(v) => buf.push(u8::from(*v)),
        GgufValue::String(s) => write_gguf_string(buf, s),
        GgufValue::Array(items) => {
            let elem_tag = items.first().map_or(8, GgufValue::type_tag);
            buf.extend_from_slice(&elem_tag.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                if item.type_tag() != elem_tag {
                    return Err(OchreError::InvalidParameter(
                        "GGUF array elements must have uniform type".into(),
                    ));
                }
                write_gguf_value(buf, item)?;
            }
        }
        GgufValue::UInt64(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Int64(v) => buf.extend_from_slice(&v.to_le_bytes()),
        GgufValue::Float64(v) => buf.extend_from_slice(&v.to_le_bytes()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_gguf_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "ochreml_gguf_{tag}_{}_{nanos}.gguf",
            std::process::id()
        ))
    }

    fn det_vec(len: usize, scale: f32, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i * 37 + seed * 13 + 7) % 97) as f32 / 97.0 - 0.5;
                x * scale
            })
            .collect()
    }

    fn pack_f32(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn build_synthetic_gguf(path: &Path, weight_qtype: QuantType, arch: &str) {
        // Dimensions: vocab=16, d_model=256 (multiple of 256 so Q4_K/Q6_K/Q8_0/Q4_0 all work),
        // num_heads=4, num_kv_heads=2, head_dim=64, ffn_hidden=256.
        let vocab = 16usize;
        let d_model = 256usize;
        let ffn_hidden = 256usize;

        let emb = QuantizedMatrix::quantize_from_f32(
            &det_vec(vocab * d_model, 0.5, 1),
            vocab,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let norm = vec![1.0f32; d_model];
        let q_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(d_model * d_model, 0.2, 2),
            d_model,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let kv_rows = 128usize;
        let k_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(kv_rows * d_model, 0.2, 3),
            kv_rows,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let v_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(kv_rows * d_model, 0.2, 4),
            kv_rows,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let o_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(d_model * d_model, 0.2, 5),
            d_model,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let gate_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(ffn_hidden * d_model, 0.2, 6),
            ffn_hidden,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let up_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(ffn_hidden * d_model, 0.2, 7),
            ffn_hidden,
            d_model,
            weight_qtype,
        )
        .unwrap();
        let down_w = QuantizedMatrix::quantize_from_f32(
            &det_vec(d_model * ffn_hidden, 0.2, 8),
            d_model,
            ffn_hidden,
            weight_qtype,
        )
        .unwrap();

        let k_emb = format!("{arch}.embedding_length");
        let k_blk = format!("{arch}.block_count");
        let k_hd = format!("{arch}.attention.head_count");
        let k_kv = format!("{arch}.attention.head_count_kv");
        let k_ffn = format!("{arch}.feed_forward_length");
        let k_ctx = format!("{arch}.context_length");
        let k_theta = format!("{arch}.rope.freq_base");
        let k_eps = format!("{arch}.attention.layer_norm_rms_epsilon");

        let kv_owned: Vec<(&str, GgufValue)> = vec![
            ("general.architecture", GgufValue::String(arch.to_owned())),
            ("general.alignment", GgufValue::UInt32(32)),
            (&k_emb, GgufValue::UInt32(d_model as u32)),
            (&k_blk, GgufValue::UInt32(1)),
            (&k_hd, GgufValue::UInt32(4)),
            (&k_kv, GgufValue::UInt32(2)),
            (&k_ffn, GgufValue::UInt32(ffn_hidden as u32)),
            (&k_ctx, GgufValue::UInt32(64)),
            (&k_theta, GgufValue::Float32(10_000.0)),
            (&k_eps, GgufValue::Float32(1e-5)),
            (
                "tokenizer.ggml.model",
                GgufValue::String("llama".to_owned()),
            ),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(
                    (0..vocab)
                        .map(|i| {
                            let s = match i {
                                0 => "<unk>".to_owned(),
                                1 => "<s>".to_owned(),
                                2 => "</s>".to_owned(),
                                3 => "\u{2581}hi".to_owned(),
                                _ => format!("t{i}"),
                            };
                            GgufValue::String(s)
                        })
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.bos_token_id", GgufValue::UInt32(1)),
            ("tokenizer.ggml.eos_token_id", GgufValue::UInt32(2)),
        ];

        let norm_bytes = pack_f32(&norm);
        let d_emb = [d_model, vocab];
        let d_1d = [d_model];
        let d_sq = [d_model, d_model];
        let d_kv = [d_model, kv_rows];
        let d_gate = [d_model, ffn_hidden];
        let d_down = [ffn_hidden, d_model];
        let tensors = vec![
            (
                "token_embd.weight",
                weight_qtype,
                &d_emb[..],
                emb.data.as_slice(),
            ),
            (
                "blk.0.attn_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
            (
                "blk.0.attn_q.weight",
                weight_qtype,
                &d_sq[..],
                q_w.data.as_slice(),
            ),
            (
                "blk.0.attn_k.weight",
                weight_qtype,
                &d_kv[..],
                k_w.data.as_slice(),
            ),
            (
                "blk.0.attn_v.weight",
                weight_qtype,
                &d_kv[..],
                v_w.data.as_slice(),
            ),
            (
                "blk.0.attn_output.weight",
                weight_qtype,
                &d_sq[..],
                o_w.data.as_slice(),
            ),
            (
                "blk.0.ffn_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
            (
                "blk.0.ffn_gate.weight",
                weight_qtype,
                &d_gate[..],
                gate_w.data.as_slice(),
            ),
            (
                "blk.0.ffn_up.weight",
                weight_qtype,
                &d_gate[..],
                up_w.data.as_slice(),
            ),
            (
                "blk.0.ffn_down.weight",
                weight_qtype,
                &d_down[..],
                down_w.data.as_slice(),
            ),
            (
                "output_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
        ];

        write_gguf_v3(path, &kv_owned, &tensors).unwrap();
    }

    #[test]
    fn test_gguf_quant_types_tokenizer_and_forward_parity() {
        let p_f32 = temp_gguf_path("f32");
        build_synthetic_gguf(&p_f32, QuantType::F32, "llama");
        let (ref_model, ref_tok) =
            load_causal_lm_from_gguf(&p_f32, DeviceType::Cpu, None, KVCacheDType::F32).unwrap();
        assert!(ref_model.config.rope_interleaved);
        assert!(ref_model.config.tie_word_embeddings);
        let tok = ref_tok.expect("expected embedded tokenizer");
        assert_eq!(tok.vocab_size(), 16);
        assert_eq!(tok.encode("hi", true), vec![1, 3]);

        let ref_ids = ref_model.generate(&[1, 3], 3, 0.0, 1, 1.0, 42).unwrap();

        for qtype in [
            QuantType::F16,
            QuantType::Q8_0,
            QuantType::Q4_0,
            QuantType::Q5_0,
            QuantType::Q4_K,
            QuantType::Q5_K,
            QuantType::Q6_K,
        ] {
            let p_q = temp_gguf_path(&format!("{qtype}"));
            build_synthetic_gguf(&p_q, qtype, "llama");
            let (q_model, q_tok) =
                load_causal_lm_from_gguf(&p_q, DeviceType::Cpu, None, KVCacheDType::Q8_0).unwrap();
            assert!(q_tok.is_some());
            assert!(q_model.weight_bytes() < ref_model.weight_bytes());

            let q_ids = q_model.generate(&[1, 3], 3, 0.0, 1, 1.0, 42).unwrap();
            if matches!(qtype, QuantType::F16 | QuantType::Q8_0) {
                assert_eq!(q_ids, ref_ids, "greedy decode parity failed for {qtype}");
            } else {
                assert_eq!(q_ids.len(), 5);
            }
            let _ = std::fs::remove_file(&p_q);
        }

        // Verify qwen2 sets rope_interleaved = false.
        let p_qwen = temp_gguf_path("qwen2");
        build_synthetic_gguf(&p_qwen, QuantType::F16, "qwen2");
        let (qwen_model, _) =
            load_causal_lm_from_gguf(&p_qwen, DeviceType::Cpu, None, KVCacheDType::F16).unwrap();
        assert!(!qwen_model.config.rope_interleaved);

        let _ = std::fs::remove_file(&p_f32);
        let _ = std::fs::remove_file(&p_qwen);
    }
}
