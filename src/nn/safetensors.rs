// OchreML Zero-Dependency Streaming SafeTensors Loader (*≧ω≦*)
// Supports single-file and sharded (.index.json) HuggingFace models (SmolLM2, Qwen2.5, Qwen3,
// Llama-3, Mistral) with zero-expansion streaming copy and row-chunked quantization.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::attention::{KVCacheDType, RoPE, RopeScaling};
use crate::nn::dtype::{DType, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::nn::json_lite::{JsonValue, parse_json};
use crate::nn::quant::{QuantType, QuantizedMatrix, resolve_tensor_quant};
use crate::nn::tokenizer::BpeTokenizer;
use crate::nn::transformer::{CausalLM, CausalLMConfig, CompactBlock, CompactWeights};

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const STREAM_CHUNK_ROWS: usize = 256;

/// Scalar element dtype stored inside a `.safetensors` shard (＾ω＾)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeTensorDType {
    F32,
    BF16,
    F16,
}

impl SafeTensorDType {
    fn from_hf_str(s: &str) -> OchreResult<Self> {
        match s {
            "F32" => Ok(SafeTensorDType::F32),
            "BF16" => Ok(SafeTensorDType::BF16),
            "F16" => Ok(SafeTensorDType::F16),
            other => Err(OchreError::InvalidParameter(format!(
                "Unsupported SafeTensors tensor dtype '{other}'; expected F32, BF16, or F16"
            ))),
        }
    }

    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            SafeTensorDType::F32 => 4,
            SafeTensorDType::BF16 | SafeTensorDType::F16 => 2,
        }
    }

    /// Returns the HuggingFace SafeTensors dtype string (`"F32"`, `"BF16"`, or `"F16"`).
    #[inline]
    pub const fn as_hf_str(self) -> &'static str {
        match self {
            SafeTensorDType::F32 => "F32",
            SafeTensorDType::BF16 => "BF16",
            SafeTensorDType::F16 => "F16",
        }
    }

    /// Converts an OchreML [`DType`] to the corresponding [`SafeTensorDType`].
    #[inline]
    pub const fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F32 => SafeTensorDType::F32,
            DType::BF16 => SafeTensorDType::BF16,
            DType::F16 => SafeTensorDType::F16,
        }
    }

    #[inline]
    const fn matches_quant(self, q: QuantType) -> bool {
        matches!(
            (self, q),
            (SafeTensorDType::F32, QuantType::F32)
                | (SafeTensorDType::BF16, QuantType::BF16)
                | (SafeTensorDType::F16, QuantType::F16)
        )
    }
}

/// Tensor descriptor inside a [`SafeTensorsArchive`] (＾ω＾)
#[derive(Clone, Debug)]
pub struct SafeTensorMeta {
    pub shard_idx: usize,
    pub dtype: SafeTensorDType,
    pub shape: Vec<usize>,
    pub abs_offset: u64,
    pub byte_len: usize,
}

/// Streaming reader across single or sharded `.safetensors` files (*≧ω≦*)
#[derive(Debug)]
pub struct SafeTensorsArchive {
    shard_paths: Vec<PathBuf>,
    tensors: HashMap<String, SafeTensorMeta>,
}

impl SafeTensorsArchive {
    /// Opens a `.safetensors` file, `model.safetensors.index.json`, or directory containing either (＾ω＾)
    pub fn open(path_or_dir: &Path) -> OchreResult<Self> {
        if path_or_dir.is_dir() {
            let single = path_or_dir.join("model.safetensors");
            if single.is_file() {
                return Self::open_single(&single);
            }
            let index = path_or_dir.join("model.safetensors.index.json");
            if index.is_file() {
                return Self::open_index(&index);
            }
            return Err(OchreError::InvalidParameter(format!(
                "Directory '{}' contains neither model.safetensors nor model.safetensors.index.json",
                path_or_dir.display()
            )));
        }

        let name = path_or_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if name.ends_with(".index.json") || name.ends_with(".json") {
            Self::open_index(path_or_dir)
        } else {
            Self::open_single(path_or_dir)
        }
    }

    fn open_single(path: &Path) -> OchreResult<Self> {
        let mut tensors = HashMap::new();
        parse_safetensors_shard(path, 0, None, &mut tensors)?;
        Ok(Self {
            shard_paths: vec![path.to_path_buf()],
            tensors,
        })
    }

    fn open_index(index_path: &Path) -> OchreResult<Self> {
        let json = std::fs::read_to_string(index_path).map_err(|err| {
            OchreError::General(format!(
                "Failed to read safetensors index '{}': {err} (´；ω；`)",
                index_path.display()
            ))
        })?;
        let root = parse_json(&json)?;
        let weight_map = root
            .get_field("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                OchreError::InvalidParameter(
                    "safetensors index JSON missing 'weight_map' object".into(),
                )
            })?;

        let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
        let mut shard_names = BTreeSet::new();
        let mut tensor_to_shard = HashMap::with_capacity(weight_map.len());
        for (tensor_name, shard_val) in weight_map {
            let shard_file = shard_val.as_str().ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "Non-string shard filename for '{tensor_name}' in weight_map"
                ))
            })?;
            if shard_file.is_empty() || shard_file.contains("..") {
                return Err(OchreError::InvalidParameter(format!(
                    "Invalid shard path '{shard_file}' in weight_map"
                )));
            }
            shard_names.insert(shard_file.to_owned());
            tensor_to_shard.insert(tensor_name.as_str(), shard_file.to_owned());
        }

        let shard_list: Vec<String> = shard_names.into_iter().collect();
        let mut shard_paths = Vec::with_capacity(shard_list.len());
        let mut tensors = HashMap::with_capacity(weight_map.len());

        for (shard_idx, shard_rel) in shard_list.iter().enumerate() {
            let shard_path = parent.join(shard_rel);
            shard_paths.push(shard_path.clone());
            parse_safetensors_shard(&shard_path, shard_idx, Some(shard_rel), &mut tensors)?;
        }

        for (tensor_name, expected_rel) in tensor_to_shard {
            let Some(meta) = tensors.get(tensor_name) else {
                return Err(OchreError::InvalidParameter(format!(
                    "Tensor '{tensor_name}' listed in index for '{expected_rel}' was not found"
                )));
            };
            if shard_list[meta.shard_idx] != expected_rel {
                return Err(OchreError::InvalidParameter(format!(
                    "Tensor '{tensor_name}' mapped to '{expected_rel}' but loaded from '{}'",
                    shard_list[meta.shard_idx]
                )));
            }
        }

        Ok(Self {
            shard_paths,
            tensors,
        })
    }

    /// Returns `true` if `name` is present in the archive.
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns metadata for `name` if present.
    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&SafeTensorMeta> {
        self.tensors.get(name)
    }

    /// Streams a 1D (or flat) tensor into a `Vec<f32>` via `File::seek` + `read_exact`.
    pub fn read_f32_vec(&self, name: &str) -> OchreResult<Vec<f32>> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            OchreError::InvalidParameter(format!("Missing tensor '{name}' in safetensors archive"))
        })?;
        let elem_count: usize = meta
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OchreError::InvalidParameter("Tensor element count overflow".into()))?;

        let mut file = File::open(&self.shard_paths[meta.shard_idx]).map_err(|err| {
            OchreError::General(format!("Failed to open safetensors shard: {err} (´；ω；`)"))
        })?;
        file.seek(SeekFrom::Start(meta.abs_offset)).map_err(|err| {
            OchreError::General(format!(
                "Failed to seek safetensors tensor: {err} (´；ω；`)"
            ))
        })?;

        let mut raw = vec![0u8; meta.byte_len];
        file.read_exact(&mut raw).map_err(|err| {
            OchreError::General(format!(
                "Failed to read tensor '{name}' bytes: {err} (´；ω；`)"
            ))
        })?;

        let mut out = vec![0.0f32; elem_count];
        decode_raw_to_f32(meta.dtype, &raw, &mut out);
        Ok(out)
    }

    /// Streams a 2D weight matrix `[rows, cols]` into [`QuantizedMatrix`] with zero-copy raw transfer
    /// when `source_dtype == target_dtype`, or 256-row chunked conversion/quantization otherwise (＾▽＾)
    pub fn read_quantized_matrix(
        &self,
        name: &str,
        target_dtype: DType,
        quant_opt: Option<QuantType>,
    ) -> OchreResult<QuantizedMatrix> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            OchreError::InvalidParameter(format!("Missing tensor '{name}' in safetensors archive"))
        })?;
        if meta.shape.len() != 2 || meta.shape[0] == 0 || meta.shape[1] == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "Tensor '{name}' must be a non-empty 2D matrix, got shape {:?}",
                meta.shape
            )));
        }
        let rows = meta.shape[0];
        let cols = meta.shape[1];

        let target_qtype = match quant_opt {
            Some(req) => resolve_tensor_quant(req, cols),
            None => dtype_to_quant_type(target_dtype),
        };

        let mut file = File::open(&self.shard_paths[meta.shard_idx]).map_err(|err| {
            OchreError::General(format!("Failed to open safetensors shard: {err} (´；ω；`)"))
        })?;
        file.seek(SeekFrom::Start(meta.abs_offset)).map_err(|err| {
            OchreError::General(format!(
                "Failed to seek safetensors tensor: {err} (´；ω；`)"
            ))
        })?;

        // Fast path: exact dtype match copies raw bytes straight into QuantizedMatrix with zero f32 buffer.
        if meta.dtype.matches_quant(target_qtype) {
            let mut raw = vec![0u8; meta.byte_len];
            file.read_exact(&mut raw).map_err(|err| {
                OchreError::General(format!(
                    "Failed to read tensor '{name}' bytes: {err} (´；ω；`)"
                ))
            })?;
            return QuantizedMatrix::from_raw(rows, cols, target_qtype, raw);
        }

        // Row-chunked streaming conversion/quantization (bounds peak temporary buffer to <= 256 rows).
        let src_row_bytes = cols
            .checked_mul(meta.dtype.size_bytes())
            .ok_or_else(|| OchreError::InvalidParameter("Source row byte overflow".into()))?;
        let dst_row_bytes = target_qtype.row_bytes(cols)?;
        let total_dst_bytes = rows
            .checked_mul(dst_row_bytes)
            .ok_or_else(|| OchreError::InvalidParameter("Destination matrix overflow".into()))?;

        let max_chunk = rows.min(STREAM_CHUNK_ROWS);
        let mut src_buf = vec![0u8; max_chunk * src_row_bytes];
        let mut f32_buf = vec![0.0f32; max_chunk * cols];
        let mut packed = vec![0u8; total_dst_bytes];

        let mut row = 0usize;
        while row < rows {
            let chunk_rows = (rows - row).min(STREAM_CHUNK_ROWS);
            let chunk_src_bytes = chunk_rows * src_row_bytes;
            let chunk_elems = chunk_rows * cols;

            file.read_exact(&mut src_buf[..chunk_src_bytes])
                .map_err(|err| {
                    OchreError::General(format!(
                        "Failed to stream chunk of '{name}': {err} (´；ω；`)"
                    ))
                })?;

            decode_raw_to_f32(
                meta.dtype,
                &src_buf[..chunk_src_bytes],
                &mut f32_buf[..chunk_elems],
            );

            let chunk_qm = QuantizedMatrix::quantize_from_f32(
                &f32_buf[..chunk_elems],
                chunk_rows,
                cols,
                target_qtype,
            )?;
            let dst_start = row * dst_row_bytes;
            let dst_end = dst_start + chunk_qm.data.len();
            packed[dst_start..dst_end].copy_from_slice(&chunk_qm.data);
            row += chunk_rows;
        }

        QuantizedMatrix::from_raw(rows, cols, target_qtype, packed)
    }
}

fn parse_safetensors_shard(
    path: &Path,
    shard_idx: usize,
    shard_label: Option<&str>,
    out_tensors: &mut HashMap<String, SafeTensorMeta>,
) -> OchreResult<()> {
    let mut file = File::open(path).map_err(|err| {
        OchreError::General(format!(
            "Failed to open safetensors file '{}': {err} (´；ω；`)",
            path.display()
        ))
    })?;
    let file_len = file
        .metadata()
        .map_err(|err| {
            OchreError::General(format!(
                "Failed to stat safetensors file '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?
        .len();
    if file_len < 8 {
        return Err(OchreError::InvalidParameter(format!(
            "SafeTensors file '{}' is truncated (< 8 bytes)",
            path.display()
        )));
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|err| {
        OchreError::General(format!(
            "Failed to read safetensors header length: {err} (´；ω；`)"
        ))
    })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(OchreError::InvalidParameter(format!(
            "Invalid SafeTensors header length {header_len} (must be 1..={MAX_SAFETENSORS_HEADER_BYTES})"
        )));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| OchreError::InvalidParameter("SafeTensors header offset overflow".into()))?;
    if data_start > file_len {
        return Err(OchreError::InvalidParameter(format!(
            "SafeTensors header ({data_start} bytes) exceeds file size ({file_len} bytes)"
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes).map_err(|err| {
        OchreError::General(format!(
            "Failed to read safetensors metadata header: {err} (´；ω；`)"
        ))
    })?;
    let header_str = std::str::from_utf8(&header_bytes).map_err(|_| {
        OchreError::InvalidParameter("SafeTensors metadata header is not valid UTF-8".into())
    })?;
    let root = parse_json(header_str)?;
    let obj = root.as_object().ok_or_else(|| {
        OchreError::InvalidParameter("SafeTensors metadata header must be a JSON object".into())
    })?;

    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = val
            .get_field("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "SafeTensors tensor '{name}' missing string 'dtype'"
                ))
            })?;
        let dtype = SafeTensorDType::from_hf_str(dtype_str)?;

        let shape_arr = val
            .get_field("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "SafeTensors tensor '{name}' missing 'shape' array"
                ))
            })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elem_count = 1usize;
        for dim_v in shape_arr {
            let dim = dim_v.as_usize().ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "SafeTensors tensor '{name}' has invalid dimension in shape"
                ))
            })?;
            elem_count = elem_count.checked_mul(dim).ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "SafeTensors tensor '{name}' shape overflows usize"
                ))
            })?;
            shape.push(dim);
        }

        let offsets_arr = val
            .get_field("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "SafeTensors tensor '{name}' missing 'data_offsets'"
                ))
            })?;
        if offsets_arr.len() != 2 {
            return Err(OchreError::InvalidParameter(format!(
                "SafeTensors tensor '{name}' data_offsets must have length 2"
            )));
        }
        let rel_begin = offsets_arr[0].as_u64().ok_or_else(|| {
            OchreError::InvalidParameter(format!("Invalid start offset for tensor '{name}'"))
        })?;
        let rel_end = offsets_arr[1].as_u64().ok_or_else(|| {
            OchreError::InvalidParameter(format!("Invalid end offset for tensor '{name}'"))
        })?;
        if rel_end < rel_begin {
            return Err(OchreError::InvalidParameter(format!(
                "SafeTensors tensor '{name}' has inverted data_offsets [{rel_begin}, {rel_end}]"
            )));
        }
        let byte_len_u64 = rel_end - rel_begin;
        let expected_bytes = elem_count
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| OchreError::InvalidParameter("Tensor byte size overflow".into()))?;
        if byte_len_u64 != expected_bytes as u64 {
            return Err(OchreError::InvalidParameter(format!(
                "SafeTensors tensor '{name}' byte length {byte_len_u64} mismatches shape {:?} * {}",
                shape,
                dtype.size_bytes()
            )));
        }
        let abs_offset = data_start.checked_add(rel_begin).ok_or_else(|| {
            OchreError::InvalidParameter("SafeTensors absolute offset overflow".into())
        })?;
        let abs_end = data_start.checked_add(rel_end).ok_or_else(|| {
            OchreError::InvalidParameter("SafeTensors absolute end offset overflow".into())
        })?;
        if abs_end > file_len {
            let label = shard_label.unwrap_or("shard");
            return Err(OchreError::InvalidParameter(format!(
                "SafeTensors tensor '{name}' in {label} exceeds file size ({abs_end} > {file_len})"
            )));
        }

        out_tensors.insert(
            name.clone(),
            SafeTensorMeta {
                shard_idx,
                dtype,
                shape,
                abs_offset,
                byte_len: expected_bytes,
            },
        );
    }
    Ok(())
}

fn decode_raw_to_f32(dtype: SafeTensorDType, raw: &[u8], out: &mut [f32]) {
    match dtype {
        SafeTensorDType::F32 => {
            let (chunks, _) = raw.as_chunks::<4>();
            for (dst, &b) in out.iter_mut().zip(chunks.iter()) {
                *dst = f32::from_le_bytes(b);
            }
        }
        SafeTensorDType::BF16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            for (dst, &b) in out.iter_mut().zip(chunks.iter()) {
                *dst = bf16_to_f32(u16::from_le_bytes(b));
            }
        }
        SafeTensorDType::F16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            for (dst, &b) in out.iter_mut().zip(chunks.iter()) {
                *dst = f16_to_f32(u16::from_le_bytes(b));
            }
        }
    }
}

#[inline]
const fn dtype_to_quant_type(dtype: DType) -> QuantType {
    match dtype {
        DType::F32 => QuantType::F32,
        DType::BF16 => QuantType::BF16,
        DType::F16 => QuantType::F16,
    }
}

/// Parsed HuggingFace `config.json` parameters mapped to OchreML [`CausalLMConfig`] (＾ω＾)
#[derive(Clone, Debug)]
pub struct HfConfigMapper {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub rope_scaling: RopeScaling,
    pub bos_token_ids: Vec<usize>,
    pub eos_token_ids: Vec<usize>,
}

impl HfConfigMapper {
    /// Reads and parses a HuggingFace `config.json` file.
    pub fn from_file(path: &Path) -> OchreResult<Self> {
        let json = std::fs::read_to_string(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to read config.json '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?;
        Self::from_json_str(&json)
    }

    /// Parses HuggingFace `config.json` JSON text into [`HfConfigMapper`].
    pub fn from_json_str(json: &str) -> OchreResult<Self> {
        let root = parse_json(json)?;
        let vocab_size = req_usize(&root, "vocab_size")?;
        let hidden_size = req_usize(&root, "hidden_size")?;
        let num_hidden_layers = req_usize(&root, "num_hidden_layers")?;
        let num_attention_heads = req_usize(&root, "num_attention_heads")?;
        let num_key_value_heads = root
            .get_field("num_key_value_heads")
            .and_then(|v| v.as_usize())
            .unwrap_or(num_attention_heads);
        let default_head_dim = hidden_size.checked_div(num_attention_heads).unwrap_or(0);
        let head_dim = root
            .get_field("head_dim")
            .and_then(|v| v.as_usize())
            .unwrap_or(default_head_dim);
        let intermediate_size = req_usize(&root, "intermediate_size")?;
        let max_position_embeddings = root
            .get_field("max_position_embeddings")
            .and_then(|v| v.as_usize())
            .unwrap_or(2048);
        let rope_theta = root
            .get_field("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                root.get_field("rope_parameters")
                    .and_then(|rp| rp.get_field("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(10_000.0) as f32;
        let rms_norm_eps = root
            .get_field("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .or_else(|| root.get_field("layer_norm_eps").and_then(|v| v.as_f64()))
            .unwrap_or(1e-5) as f32;
        let tie_word_embeddings = root
            .get_field("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let attention_bias = root
            .get_field("attention_bias")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let rope_scaling = parse_hf_rope_scaling(&root)?;
        let bos_token_ids = parse_token_id_list(root.get_field("bos_token_id"));
        let eos_token_ids = parse_token_id_list(root.get_field("eos_token_id"));

        Ok(Self {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            max_position_embeddings,
            rope_theta,
            rms_norm_eps,
            tie_word_embeddings,
            attention_bias,
            rope_scaling,
            bos_token_ids,
            eos_token_ids,
        })
    }
}

fn req_usize(root: &JsonValue, key: &str) -> OchreResult<usize> {
    root.get_field(key)
        .and_then(|v| v.as_usize())
        .ok_or_else(|| OchreError::InvalidParameter(format!("config.json missing '{key}'")))
}

fn parse_token_id_list(val: Option<&JsonValue>) -> Vec<usize> {
    let Some(v) = val else {
        return Vec::new();
    };
    if let Some(id) = v.as_usize() {
        return vec![id];
    }
    if let Some(arr) = v.as_array() {
        return arr.iter().filter_map(|item| item.as_usize()).collect();
    }
    Vec::new()
}

fn parse_hf_rope_scaling(root: &JsonValue) -> OchreResult<RopeScaling> {
    let Some(rs) = root.get_field("rope_scaling") else {
        return Ok(RopeScaling::None);
    };
    if rs.is_null() {
        return Ok(RopeScaling::None);
    }
    let ty = rs
        .get_field("rope_type")
        .or_else(|| rs.get_field("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_ascii_lowercase();

    match ty.as_str() {
        "default" | "none" => Ok(RopeScaling::None),
        "linear" => {
            let factor = rs
                .get_field("factor")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    OchreError::InvalidParameter("rope_scaling 'linear' missing 'factor'".into())
                })? as f32;
            Ok(RopeScaling::Linear { factor })
        }
        "llama3" => {
            let factor = rs
                .get_field("factor")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| {
                    OchreError::InvalidParameter("rope_scaling 'llama3' missing 'factor'".into())
                })? as f32;
            let low_freq_factor = rs
                .get_field("low_freq_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let high_freq_factor = rs
                .get_field("high_freq_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(4.0) as f32;
            let original_max_position_embeddings = rs
                .get_field("original_max_position_embeddings")
                .and_then(|v| v.as_usize())
                .unwrap_or(8192);
            Ok(RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            })
        }
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported rope_scaling type '{other}'; supported: linear, llama3"
        ))),
    }
}

/// Loads a HuggingFace Llama/Mistral/Qwen2.5/Qwen3/SmolLM2 `CausalLM` from `.safetensors` (*≧ω≦*)
pub fn load_causal_lm_from_safetensors(
    path_or_dir: &Path,
    config_path_opt: Option<&Path>,
    device: DeviceType,
    dtype: DType,
    quant_opt: Option<QuantType>,
    max_seq_len_opt: Option<usize>,
    kv_dtype: KVCacheDType,
) -> OchreResult<CausalLM> {
    let base_dir = if path_or_dir.is_dir() {
        path_or_dir
    } else {
        path_or_dir.parent().unwrap_or_else(|| Path::new("."))
    };
    let config_path = config_path_opt
        .map(Path::to_path_buf)
        .unwrap_or_else(|| base_dir.join("config.json"));

    let archive = SafeTensorsArchive::open(path_or_dir)?;
    let hf = HfConfigMapper::from_file(&config_path)?;

    let has_lm_head = archive.contains("lm_head.weight");
    let tie_word_embeddings = hf.tie_word_embeddings || !has_lm_head;
    let qkv_bias = hf.attention_bias || archive.contains("model.layers.0.self_attn.q_proj.bias");
    let qk_norm = archive.contains("model.layers.0.self_attn.q_norm.weight")
        && archive.contains("model.layers.0.self_attn.k_norm.weight");
    let max_seq_len = max_seq_len_opt.unwrap_or(hf.max_position_embeddings);

    let config = CausalLMConfig {
        vocab_size: hf.vocab_size,
        d_model: hf.hidden_size,
        num_layers: hf.num_hidden_layers,
        num_heads: hf.num_attention_heads,
        num_kv_heads: hf.num_key_value_heads,
        head_dim: hf.head_dim,
        ffn_hidden_dim: hf.intermediate_size,
        max_seq_len,
        rope_theta: hf.rope_theta,
        norm_eps: hf.rms_norm_eps,
        dtype,
        tie_word_embeddings,
        qkv_bias,
        qk_norm,
        rope_scaling: hf.rope_scaling.clone(),
        rope_interleaved: false,
        kv_dtype,
    };
    config.validate()?;

    let emb_name = if archive.contains("model.embed_tokens.weight") {
        "model.embed_tokens.weight"
    } else {
        "embed_tokens.weight"
    };
    let tok_embeddings = archive.read_quantized_matrix(emb_name, dtype, quant_opt)?;

    let mut layers = Vec::with_capacity(config.num_layers);
    for layer_idx in 0..config.num_layers {
        let prefix = format!("model.layers.{layer_idx}");
        let attn_norm = archive.read_f32_vec(&format!("{prefix}.input_layernorm.weight"))?;
        let q_proj = archive.read_quantized_matrix(
            &format!("{prefix}.self_attn.q_proj.weight"),
            dtype,
            quant_opt,
        )?;
        let k_proj = archive.read_quantized_matrix(
            &format!("{prefix}.self_attn.k_proj.weight"),
            dtype,
            quant_opt,
        )?;
        let v_proj = archive.read_quantized_matrix(
            &format!("{prefix}.self_attn.v_proj.weight"),
            dtype,
            quant_opt,
        )?;
        let o_proj = archive.read_quantized_matrix(
            &format!("{prefix}.self_attn.o_proj.weight"),
            dtype,
            quant_opt,
        )?;

        let q_bias = read_opt_vec(&archive, &format!("{prefix}.self_attn.q_proj.bias"))?;
        let k_bias = read_opt_vec(&archive, &format!("{prefix}.self_attn.k_proj.bias"))?;
        let v_bias = read_opt_vec(&archive, &format!("{prefix}.self_attn.v_proj.bias"))?;
        let o_bias = read_opt_vec(&archive, &format!("{prefix}.self_attn.o_proj.bias"))?;

        let q_norm = read_opt_vec(&archive, &format!("{prefix}.self_attn.q_norm.weight"))?;
        let k_norm = read_opt_vec(&archive, &format!("{prefix}.self_attn.k_norm.weight"))?;

        let ffn_norm =
            archive.read_f32_vec(&format!("{prefix}.post_attention_layernorm.weight"))?;
        let w_gate = archive.read_quantized_matrix(
            &format!("{prefix}.mlp.gate_proj.weight"),
            dtype,
            quant_opt,
        )?;
        let w_up = archive.read_quantized_matrix(
            &format!("{prefix}.mlp.up_proj.weight"),
            dtype,
            quant_opt,
        )?;
        let w_down = archive.read_quantized_matrix(
            &format!("{prefix}.mlp.down_proj.weight"),
            dtype,
            quant_opt,
        )?;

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

    let final_norm_name = if archive.contains("model.norm.weight") {
        "model.norm.weight"
    } else {
        "norm.weight"
    };
    let final_norm = archive.read_f32_vec(final_norm_name)?;

    let lm_head = if tie_word_embeddings {
        None
    } else {
        Some(archive.read_quantized_matrix("lm_head.weight", dtype, quant_opt)?)
    };

    let rope = RoPE::new_with_options(
        config.head_dim,
        config.max_seq_len,
        config.rope_theta,
        config.rope_scaling.clone(),
        false,
    )?;

    let tok_path = base_dir.join("tokenizer.json");
    let embedded_tokenizer = if tok_path.is_file() {
        let mut tok = BpeTokenizer::from_file(&tok_path)?;
        merge_hf_special_ids(&mut tok, &hf);
        Some(tok)
    } else {
        None
    };

    let compact = CompactWeights {
        tok_embeddings,
        layers,
        final_norm,
        lm_head,
        rope,
    };

    CausalLM::from_compact(config, compact, device, embedded_tokenizer)
}

fn read_opt_vec(archive: &SafeTensorsArchive, name: &str) -> OchreResult<Option<Vec<f32>>> {
    if archive.contains(name) {
        Ok(Some(archive.read_f32_vec(name)?))
    } else {
        Ok(None)
    }
}

fn merge_hf_special_ids(tok: &mut BpeTokenizer, hf: &HfConfigMapper) {
    if tok.bos_token_id.is_none()
        && let Some(&bos) = hf.bos_token_ids.first()
        && bos < tok.vocab_size()
    {
        tok.bos_token_id = Some(bos);
    }
    if tok.eos_token_id.is_none()
        && let Some(&eos) = hf.eos_token_ids.first()
        && eos < tok.vocab_size()
    {
        tok.eos_token_id = Some(eos);
    }
    for &eos in &hf.eos_token_ids {
        if eos < tok.vocab_size() && !tok.stop_token_ids.contains(&eos) {
            tok.stop_token_ids.push(eos);
        }
    }
}

/// Writes a `.safetensors` file from `(name, dtype_str, shape, raw_bytes)` entries (test/export helper) (＾▽＾)
pub fn write_safetensors(
    path: &Path,
    tensors: &[(&str, &str, &[usize], &[u8])],
) -> OchreResult<()> {
    let mut header_entries = Vec::with_capacity(tensors.len());
    let mut offset = 0usize;
    for &(name, dtype_str, shape, data) in tensors {
        let start = offset;
        let end = start + data.len();
        offset = end;
        let shape_json: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            escape_json_key(name),
            dtype_str,
            shape_json.join(","),
            start,
            end
        ));
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut file = File::create(path).map_err(|err| {
        OchreError::General(format!(
            "Failed to create safetensors file '{}': {err} (´；ω；`)",
            path.display()
        ))
    })?;
    file.write_all(&header_len.to_le_bytes())
        .and_then(|_| file.write_all(header_bytes))
        .map_err(|err| {
            OchreError::General(format!(
                "Failed to write safetensors header: {err} (´；ω；`)"
            ))
        })?;
    for &(_, _, _, data) in tensors {
        file.write_all(data).map_err(|err| {
            OchreError::General(format!(
                "Failed to write safetensors payload: {err} (´；ω；`)"
            ))
        })?;
    }
    Ok(())
}

/// Tensor specification passed to [`SafeTensorsStreamWriter`] or [`write_safetensors_streaming`] (＾ω＾).
#[derive(Clone, Debug)]
pub struct SafeTensorWriteSpec<'a> {
    pub name: &'a str,
    pub dtype: SafeTensorDType,
    pub shape: &'a [usize],
}

impl<'a> SafeTensorWriteSpec<'a> {
    /// Creates a new tensor write descriptor.
    #[inline]
    pub const fn new(name: &'a str, dtype: SafeTensorDType, shape: &'a [usize]) -> Self {
        Self { name, dtype, shape }
    }
}

#[derive(Debug)]
struct TensorWriteSlot {
    name: String,
    dtype: SafeTensorDType,
    shape: Vec<usize>,
    expected_bytes: usize,
}

/// Streaming `.safetensors` writer that writes the JSON header first and streams tensor chunks
/// directly to a buffered `File` without holding an entire model in RAM (*≧ω≦*).
#[derive(Debug)]
pub struct SafeTensorsStreamWriter {
    writer: BufWriter<File>,
    slots: Vec<TensorWriteSlot>,
    current_idx: usize,
    current_written: usize,
    scratch: Vec<u8>,
}

impl SafeTensorsStreamWriter {
    /// Creates `path`, validates `specs`, writes the 8-byte header length + JSON header, and
    /// prepares to stream tensor payloads in the exact order of `specs` (＾▽＾).
    pub fn begin(path: &Path, specs: &[SafeTensorWriteSpec<'_>]) -> OchreResult<Self> {
        let mut seen = HashSet::with_capacity(specs.len());
        let mut slots = Vec::with_capacity(specs.len());
        let mut header_entries = Vec::with_capacity(specs.len());
        let mut offset = 0u64;

        for spec in specs {
            if !seen.insert(spec.name) {
                return Err(OchreError::InvalidParameter(format!(
                    "Duplicate tensor name '{}' in SafeTensorsStreamWriter ( >_< )",
                    spec.name
                )));
            }
            let elems = spec
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    OchreError::InvalidParameter(format!(
                        "Tensor '{}' shape overflows element count ( >_< )",
                        spec.name
                    ))
                })?;
            let expected_bytes = elems.checked_mul(spec.dtype.size_bytes()).ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "Tensor '{}' byte size overflows usize ( >_< )",
                    spec.name
                ))
            })?;
            let start = offset;
            let end = start.checked_add(expected_bytes as u64).ok_or_else(|| {
                OchreError::InvalidParameter("SafeTensors data offset overflow ( >_< )".to_string())
            })?;
            offset = end;

            let shape_json: Vec<String> = spec.shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                escape_json_key(spec.name),
                spec.dtype.as_hf_str(),
                shape_json.join(","),
                start,
                end
            ));
            slots.push(TensorWriteSlot {
                name: spec.name.to_string(),
                dtype: spec.dtype,
                shape: spec.shape.to_vec(),
                expected_bytes,
            });
        }

        let header_json = format!("{{{}}}", header_entries.join(","));
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;
        if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(OchreError::InvalidParameter(format!(
                "SafeTensors header length {header_len} exceeds valid range 1..={MAX_SAFETENSORS_HEADER_BYTES} ( >_< )"
            )));
        }

        let file = File::create(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to create safetensors file '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        writer
            .write_all(&header_len.to_le_bytes())
            .and_then(|_| writer.write_all(header_bytes))
            .map_err(|err| {
                OchreError::General(format!(
                    "Failed to write safetensors header: {err} (´；ω；`)"
                ))
            })?;

        Ok(Self {
            writer,
            slots,
            current_idx: 0,
            current_written: 0,
            scratch: Vec::new(),
        })
    }

    fn advance_empty_slots(&mut self) {
        while self.current_idx < self.slots.len()
            && self.current_written == self.slots[self.current_idx].expected_bytes
        {
            self.current_idx += 1;
            self.current_written = 0;
        }
    }

    /// Streams raw pre-encoded bytes into the current tensor slot.
    pub fn write_tensor_chunk(&mut self, bytes: &[u8]) -> OchreResult<()> {
        self.advance_empty_slots();
        let slot = self.slots.get(self.current_idx).ok_or_else(|| {
            OchreError::InvalidParameter(
                "SafeTensorsStreamWriter has no remaining tensor slots ( >_< )".to_string(),
            )
        })?;
        let remaining = slot.expected_bytes - self.current_written;
        if bytes.len() > remaining {
            return Err(OchreError::InvalidParameter(format!(
                "Chunk of {} bytes exceeds remaining {remaining} bytes for tensor '{}' ( >_< )",
                bytes.len(),
                slot.name
            )));
        }
        self.writer.write_all(bytes).map_err(|err| {
            OchreError::General(format!(
                "Failed to stream chunk for '{}': {err} (´；ω；`)",
                slot.name
            ))
        })?;
        self.current_written += bytes.len();
        if self.current_written == slot.expected_bytes {
            self.current_idx += 1;
            self.current_written = 0;
            self.advance_empty_slots();
        }
        Ok(())
    }

    /// Encodes `vals` (`f32`) into the current tensor's target [`SafeTensorDType`] and streams
    /// the resulting bytes in bounded chunks directly to the file.
    pub fn write_f32_chunk(&mut self, vals: &[f32]) -> OchreResult<()> {
        self.advance_empty_slots();
        let slot = self.slots.get(self.current_idx).ok_or_else(|| {
            OchreError::InvalidParameter(
                "SafeTensorsStreamWriter has no remaining tensor slots ( >_< )".to_string(),
            )
        })?;
        let elem_bytes = slot.dtype.size_bytes();
        let chunk_bytes = vals.len().checked_mul(elem_bytes).ok_or_else(|| {
            OchreError::InvalidParameter("write_f32_chunk byte length overflow ( >_< )".to_string())
        })?;
        let remaining = slot.expected_bytes - self.current_written;
        if chunk_bytes > remaining {
            return Err(OchreError::InvalidParameter(format!(
                "f32 chunk ({chunk_bytes} bytes) exceeds remaining {remaining} bytes for tensor '{}' ( >_< )",
                slot.name
            )));
        }

        const MAX_ENCODE_ELEMS: usize = 4096;
        let dtype = slot.dtype;
        let slot_name = slot.name.clone();
        for piece in vals.chunks(MAX_ENCODE_ELEMS) {
            let need = piece.len() * elem_bytes;
            self.scratch.resize(need, 0);
            encode_f32_to_raw(dtype, piece, &mut self.scratch[..need]);
            self.writer
                .write_all(&self.scratch[..need])
                .map_err(|err| {
                    OchreError::General(format!(
                        "Failed to stream encoded chunk for '{slot_name}': {err} (´；ω；`)"
                    ))
                })?;
        }

        self.current_written += chunk_bytes;
        if self.current_written == self.slots[self.current_idx].expected_bytes {
            self.current_idx += 1;
            self.current_written = 0;
            self.advance_empty_slots();
        }
        Ok(())
    }

    /// Writes a complete `f32` tensor matching the current tensor slot's exact expected element count.
    pub fn write_f32_slice(&mut self, vals: &[f32]) -> OchreResult<()> {
        self.advance_empty_slots();
        let slot = self.slots.get(self.current_idx).ok_or_else(|| {
            OchreError::InvalidParameter(
                "SafeTensorsStreamWriter has no remaining tensor slots ( >_< )".to_string(),
            )
        })?;
        if self.current_written != 0 {
            return Err(OchreError::InvalidParameter(format!(
                "Tensor '{}' already has {} partial bytes written ( >_< )",
                slot.name, self.current_written
            )));
        }
        let expected_elems = slot.expected_bytes / slot.dtype.size_bytes();
        if vals.len() != expected_elems {
            return Err(OchreError::InvalidParameter(format!(
                "Tensor '{}' expected {expected_elems} f32 elements, got {} ( >_< )",
                slot.name,
                vals.len()
            )));
        }
        self.write_f32_chunk(vals)
    }

    /// Streams a 2D [`QuantizedMatrix`] into the current tensor slot using bounded row chunks
    /// (`STREAM_CHUNK_ROWS`), transferring raw bytes directly when `dtype` already matches (＾▽＾).
    pub fn write_quantized_matrix(&mut self, qm: &QuantizedMatrix) -> OchreResult<()> {
        self.advance_empty_slots();
        let slot = self.slots.get(self.current_idx).ok_or_else(|| {
            OchreError::InvalidParameter(
                "SafeTensorsStreamWriter has no remaining tensor slots ( >_< )".to_string(),
            )
        })?;
        if self.current_written != 0 {
            return Err(OchreError::InvalidParameter(format!(
                "Tensor '{}' already has {} partial bytes written ( >_< )",
                slot.name, self.current_written
            )));
        }
        if slot.shape != [qm.rows, qm.cols] {
            return Err(OchreError::InvalidParameter(format!(
                "Tensor '{}' expected shape {:?}, got [{}, {}] ( >_< )",
                slot.name, slot.shape, qm.rows, qm.cols
            )));
        }

        if slot.dtype.matches_quant(qm.qtype) {
            return self.write_tensor_chunk(&qm.data);
        }

        let max_chunk = qm.rows.min(STREAM_CHUNK_ROWS);
        let mut f32_buf = vec![0.0f32; max_chunk * qm.cols];
        let mut row = 0usize;
        while row < qm.rows {
            let chunk_rows = (qm.rows - row).min(STREAM_CHUNK_ROWS);
            let chunk_elems = chunk_rows * qm.cols;
            qm.dequantize_row_slice(row, chunk_rows, &mut f32_buf[..chunk_elems])?;
            self.write_f32_chunk(&f32_buf[..chunk_elems])?;
            row += chunk_rows;
        }
        Ok(())
    }

    /// Verifies that every declared tensor has been completely streamed and flushes the file.
    pub fn finish(mut self) -> OchreResult<()> {
        self.advance_empty_slots();
        if self.current_idx < self.slots.len() {
            let slot = &self.slots[self.current_idx];
            return Err(OchreError::InvalidParameter(format!(
                "SafeTensorsStreamWriter finished early at tensor '{}' ({}/{} bytes written) ( >_< )",
                slot.name, self.current_written, slot.expected_bytes
            )));
        }
        self.writer.flush().map_err(|err| {
            OchreError::General(format!("Failed to flush safetensors file: {err} (´；ω；`)"))
        })
    }
}

/// Writes a `.safetensors` file by streaming tensors via `stream_fn` without buffering an entire
/// model in memory (＾▽＾).
pub fn write_safetensors_streaming<F>(
    path: &Path,
    specs: &[SafeTensorWriteSpec<'_>],
    stream_fn: F,
) -> OchreResult<()>
where
    F: FnOnce(&mut SafeTensorsStreamWriter) -> OchreResult<()>,
{
    let mut writer = SafeTensorsStreamWriter::begin(path, specs)?;
    stream_fn(&mut writer)?;
    writer.finish()
}

fn encode_f32_to_raw(dtype: SafeTensorDType, src: &[f32], out: &mut [u8]) {
    match dtype {
        SafeTensorDType::F32 => {
            for (dst, &val) in out.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
                *dst = val.to_le_bytes();
            }
        }
        SafeTensorDType::BF16 => {
            for (dst, &val) in out.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *dst = f32_to_bf16(val).to_le_bytes();
            }
        }
        SafeTensorDType::F16 => {
            for (dst, &val) in out.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *dst = f32_to_f16(val).to_le_bytes();
            }
        }
    }
}

fn escape_json_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::dtype::{f32_to_bf16, f32_to_f16};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f32_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn test_hf_config_mapper_qwen3_and_llama3() {
        let qwen3_cfg = r#"{
            "vocab_size": 151936,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 3072,
            "max_position_embeddings": 32768,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "attention_bias": false,
            "eos_token_id": [151645, 151643]
        }"#;
        let mapped = HfConfigMapper::from_json_str(qwen3_cfg).unwrap();
        assert_eq!(mapped.head_dim, 128);
        assert_eq!(mapped.num_attention_heads, 16);
        assert_eq!(mapped.num_key_value_heads, 8);
        assert!(mapped.tie_word_embeddings);
        assert_eq!(mapped.eos_token_ids, vec![151645, 151643]);

        let llama3_cfg = r#"{
            "vocab_size": 128256,
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 8192,
            "max_position_embeddings": 131072,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            }
        }"#;
        let l3 = HfConfigMapper::from_json_str(llama3_cfg).unwrap();
        assert_eq!(l3.head_dim, 64);
        assert_eq!(
            l3.rope_scaling,
            RopeScaling::Llama3 {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192,
            }
        );
    }

    #[test]
    fn test_safetensors_single_sharded_and_quant_fallback() {
        let dir = temp_dir("ochreml_st_unit");
        let w_bf16 = f32_to_bf16_bytes(&vec![0.25; 6 * 64]); // cols=64: Q4_K -> Q8_0 (div by 32, not 256)
        let w_f16 = f32_to_f16_bytes(&vec![-0.5; 4 * 20]); // cols=20: Q8_0 -> F16 fallback
        let w_k = f32_to_f16_bytes(&vec![0.125; 2 * 256]); // cols=256: Q4_K -> Q4_K
        let v_f32 = f32_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]);

        let shard1 = dir.join("model-00001-of-00002.safetensors");
        let shard2 = dir.join("model-00002-of-00002.safetensors");
        write_safetensors(&shard1, &[("a.weight", "BF16", &[6, 64], &w_bf16)]).unwrap();
        write_safetensors(
            &shard2,
            &[
                ("b.weight", "F16", &[4, 20], &w_f16),
                ("c.weight", "F16", &[2, 256], &w_k),
                ("norm.weight", "F32", &[4], &v_f32),
            ],
        )
        .unwrap();

        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            r#"{
                "weight_map": {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.weight": "model-00002-of-00002.safetensors",
                    "c.weight": "model-00002-of-00002.safetensors",
                    "norm.weight": "model-00002-of-00002.safetensors"
                }
            }"#,
        )
        .unwrap();

        let archive = SafeTensorsArchive::open(&dir).unwrap();
        assert_eq!(
            archive.read_f32_vec("norm.weight").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        // Direct raw copy BF16 -> BF16
        let raw_bf16 = archive
            .read_quantized_matrix("a.weight", DType::BF16, None)
            .unwrap();
        assert_eq!(raw_bf16.qtype, QuantType::BF16);
        assert_eq!(raw_bf16.data, w_bf16);

        // Auto-fallback: Q4_K on cols=64 -> Q8_0; Q8_0 on cols=20 -> F16; Q4_K on cols=256 -> Q4_K.
        let q_a = archive
            .read_quantized_matrix("a.weight", DType::F16, Some(QuantType::Q4_K))
            .unwrap();
        assert_eq!(q_a.qtype, QuantType::Q8_0);
        let q_b = archive
            .read_quantized_matrix("b.weight", DType::F16, Some(QuantType::Q8_0))
            .unwrap();
        assert_eq!(q_b.qtype, QuantType::F16);
        let q_c = archive
            .read_quantized_matrix("c.weight", DType::F16, Some(QuantType::Q4_K))
            .unwrap();
        assert_eq!(q_c.qtype, QuantType::Q4_K);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_causal_lm_qwen3_qkv_bias_tied_and_tokenizer() {
        let dir = temp_dir("ochreml_st_qwen3");
        // Test Qwen3-style config: d_model=16, num_heads=2, num_kv_heads=1, head_dim=16 (custom head_dim != 8!)
        let cfg = r#"{
            "vocab_size": 8,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 32,
            "max_position_embeddings": 64,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "attention_bias": true,
            "eos_token_id": 2
        }"#;
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let tok_json = r#"{
            "added_tokens": [{"id": 2, "content": "<|im_end|>", "special": true}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "<|im_end|>": 2}, "merges": []}
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();

        let emb = f32_to_bf16_bytes(&vec![0.1; 8 * 16]);
        let norm16 = f32_to_f32_bytes(&[1.0; 16]);
        let q_proj = f32_to_bf16_bytes(&vec![0.05; 32 * 16]); // num_heads * head_dim = 2 * 16 = 32
        let k_proj = f32_to_bf16_bytes(&vec![0.05; 16 * 16]); // num_kv_heads * head_dim = 1 * 16 = 16
        let v_proj = f32_to_bf16_bytes(&vec![0.05; 16 * 16]);
        let o_proj = f32_to_bf16_bytes(&vec![0.05; 16 * 32]);
        let q_bias = f32_to_f32_bytes(&[0.0; 32]);
        let k_bias = f32_to_f32_bytes(&[0.0; 16]);
        let v_bias = f32_to_f32_bytes(&[0.0; 16]);
        let qk_norm = f32_to_f32_bytes(&[1.0; 16]);
        let gate = f32_to_bf16_bytes(&vec![0.02; 32 * 16]);
        let up = f32_to_bf16_bytes(&vec![0.02; 32 * 16]);
        let down = f32_to_bf16_bytes(&vec![0.02; 16 * 32]);

        write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", "BF16", &[8, 16], &emb),
                (
                    "model.layers.0.input_layernorm.weight",
                    "F32",
                    &[16],
                    &norm16,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    &[32, 16],
                    &q_proj,
                ),
                (
                    "model.layers.0.self_attn.q_proj.bias",
                    "F32",
                    &[32],
                    &q_bias,
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    "BF16",
                    &[16, 16],
                    &k_proj,
                ),
                (
                    "model.layers.0.self_attn.k_proj.bias",
                    "F32",
                    &[16],
                    &k_bias,
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight",
                    "BF16",
                    &[16, 16],
                    &v_proj,
                ),
                (
                    "model.layers.0.self_attn.v_proj.bias",
                    "F32",
                    &[16],
                    &v_bias,
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    "BF16",
                    &[16, 32],
                    &o_proj,
                ),
                (
                    "model.layers.0.self_attn.q_norm.weight",
                    "F32",
                    &[16],
                    &qk_norm,
                ),
                (
                    "model.layers.0.self_attn.k_norm.weight",
                    "F32",
                    &[16],
                    &qk_norm,
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight",
                    "F32",
                    &[16],
                    &norm16,
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    "BF16",
                    &[32, 16],
                    &gate,
                ),
                ("model.layers.0.mlp.up_proj.weight", "BF16", &[32, 16], &up),
                (
                    "model.layers.0.mlp.down_proj.weight",
                    "BF16",
                    &[16, 32],
                    &down,
                ),
                ("model.norm.weight", "F32", &[16], &norm16),
            ],
        )
        .unwrap();

        let model = load_causal_lm_from_safetensors(
            &dir,
            None,
            DeviceType::Cpu,
            DType::BF16,
            None,
            None,
            KVCacheDType::F16,
        )
        .unwrap();
        assert_eq!(model.config.head_dim, 16);
        assert!(model.config.tie_word_embeddings);
        assert!(model.config.qkv_bias);
        assert!(model.config.qk_norm);
        assert!(model.embedded_tokenizer.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_safetensors_streaming_writer_roundtrip() {
        let dir = temp_dir("ochreml_st_stream");
        let out_path = dir.join("streamed.safetensors");

        let rows = 300; // > STREAM_CHUNK_ROWS (256) to exercise multi-chunk dequantize_row_slice streaming
        let cols = 64;
        let nf4_src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.17).sin() * 0.7)
            .collect();
        let qm_nf4 =
            QuantizedMatrix::quantize_from_f32(&nf4_src, rows, cols, QuantType::NF4).unwrap();
        let mut expected_nf4 = vec![0.0f32; rows * cols];
        qm_nf4
            .dequantize_row_slice(0, rows, &mut expected_nf4)
            .unwrap();

        let bf16_src: Vec<f32> = (0..4 * 16)
            .map(|i| ((i as f32) * 0.23).cos() * 0.5)
            .collect();
        let qm_bf16 =
            QuantizedMatrix::quantize_from_f32(&bf16_src, 4, 16, QuantType::BF16).unwrap();

        let norm_vec = vec![1.0f32, 0.5, -0.25, 2.0];

        let nf4_shape = [rows, cols];
        let specs = [
            SafeTensorWriteSpec::new("layer.nf4_as_bf16", SafeTensorDType::BF16, &nf4_shape),
            SafeTensorWriteSpec::new("layer.bf16_raw", SafeTensorDType::BF16, &[4, 16]),
            SafeTensorWriteSpec::new("norm.weight", SafeTensorDType::F32, &[4]),
        ];

        write_safetensors_streaming(&out_path, &specs, |w| {
            w.write_quantized_matrix(&qm_nf4)?;
            w.write_quantized_matrix(&qm_bf16)?;
            w.write_f32_slice(&norm_vec)
        })
        .unwrap();

        let archive = SafeTensorsArchive::open(&out_path).unwrap();
        let read_nf4 = archive.read_f32_vec("layer.nf4_as_bf16").unwrap();
        assert_eq!(read_nf4.len(), expected_nf4.len());
        for (i, (&got, &exp)) in read_nf4.iter().zip(expected_nf4.iter()).enumerate() {
            assert!(
                (got - exp).abs() <= 0.01,
                "streamed NF4->BF16 mismatch at {i}: got={got}, exp={exp}"
            );
        }

        let read_bf16 = archive
            .read_quantized_matrix("layer.bf16_raw", DType::BF16, None)
            .unwrap();
        assert_eq!(read_bf16.data, qm_bf16.data);
        assert_eq!(archive.read_f32_vec("norm.weight").unwrap(), norm_vec);

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn f32_to_f32_bytes(vals: &[f32]) -> Vec<u8> {
        f32_to_le_bytes(vals)
    }
}
