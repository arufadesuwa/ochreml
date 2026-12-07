// OchreML Streaming Token Dataset Loader (*≧ω≦*)
// Memory-mapped/seek-streamed `.bin` (u16/u32), `.jsonl` (text & chat messages), and `.txt`
// loaders with deterministic shuffling, checkpoint seek/resume, and Rayon parallel batch assembly.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::error::{OchreError, OchreResult};
use crate::nn::json_lite::{JsonValue, parse_json};
use crate::nn::tensor::FastRng;
use crate::nn::tokenizer::BpeTokenizer;

/// Element integer width stored in binary token files (little-endian) (＾ω＾)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenBinDType {
    /// Unsigned 16-bit little-endian token IDs (`u16`).
    U16,
    /// Unsigned 32-bit little-endian token IDs (`u32`).
    U32,
}

impl TokenBinDType {
    #[inline]
    fn byte_width(self) -> usize {
        match self {
            TokenBinDType::U16 => 2,
            TokenBinDType::U32 => 4,
        }
    }
}

/// Contiguous batch of next-token-prediction inputs and shifted targets `(batch, seq_len)` (＾▽＾)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenBatch {
    /// Flattened input token IDs of shape `[batch, seq_len]`.
    pub input_ids: Vec<usize>,
    /// Flattened next-token target IDs of shape `[batch, seq_len]`.
    pub targets: Vec<usize>,
    /// Number of sequences in this batch (may be `< batch_size` on the final batch).
    pub batch: usize,
    /// Sequence length of each sample in tokens.
    pub seq_len: usize,
}

enum DatasetSource {
    Bin {
        dtype: TokenBinDType,
    },
    Jsonl {
        tokenizer: BpeTokenizer,
        line_offsets: Vec<u64>,
        text_field: Option<String>,
        pad_id: usize,
    },
    Text {
        tokenizer: BpeTokenizer,
        line_offsets: Vec<u64>,
        pad_id: usize,
    },
}

/// Streaming token dataset supporting `.bin`, `.jsonl`, and `.txt` corpora without full-RAM loading (*≧ω≦*)
pub struct TokenDataset {
    path: PathBuf,
    source: DatasetSource,
    seq_len: usize,
    batch_size: usize,
    shuffle: bool,
    seed: u64,
    order: Vec<usize>,
    current_step: usize,
}

impl TokenDataset {
    /// Opens a binary token file (`.bin`) of `u16` or `u32` little-endian token IDs (＾ω＾)
    ///
    /// Computes non-overlapping `(seq_len + 1)` token windows from the file byte length without
    /// reading the corpus into RAM; batches are streamed via `File::seek` + `read_exact`.
    pub fn from_bin(
        path: &Path,
        dtype: TokenBinDType,
        seq_len: usize,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
    ) -> OchreResult<Self> {
        validate_dims(seq_len, batch_size)?;

        let meta = std::fs::metadata(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to inspect binary dataset '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?;
        let file_len = meta.len();
        if file_len == 0 {
            return Err(OchreError::EmptyData);
        }

        let elem_bytes = dtype.byte_width() as u64;
        if !file_len.is_multiple_of(elem_bytes) {
            return Err(OchreError::InvalidParameter(format!(
                "Binary token file '{}' length ({file_len} bytes) is not a multiple of {elem_bytes} ( >_< )",
                path.display()
            )));
        }

        let total_tokens = usize::try_from(file_len / elem_bytes).map_err(|_| {
            OchreError::InvalidParameter(
                "Binary dataset token count overflows usize ( >_< )".into(),
            )
        })?;
        let window_len = seq_len
            .checked_add(1)
            .ok_or_else(|| OchreError::InvalidParameter("seq_len overflow ( >_< )".into()))?;
        let num_windows = total_tokens / window_len;
        if num_windows == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "Binary token file '{}' has {total_tokens} tokens, fewer than window size {window_len} ( >_< )",
                path.display()
            )));
        }

        let order = build_order(num_windows, shuffle, seed);
        Ok(Self {
            path: path.to_path_buf(),
            source: DatasetSource::Bin { dtype },
            seq_len,
            batch_size,
            shuffle,
            seed,
            order,
            current_step: 0,
        })
    }

    /// Opens a JSONL corpus (`.jsonl`), scanning only line byte offsets into RAM (＾ω＾)
    ///
    /// During `next_batch()`, each record is parsed via `parse_json`, extracting `text_field`
    /// (defaulting to `"text"` or `"messages"` formatted via `apply_chat_template`), tokenized
    /// with `BpeTokenizer`, and padded/truncated to `(seq_len + 1)` tokens.
    pub fn from_jsonl(
        path: &Path,
        tokenizer: BpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        text_field: Option<&str>,
        shuffle: bool,
        seed: u64,
    ) -> OchreResult<Self> {
        validate_dims(seq_len, batch_size)?;
        let line_offsets = scan_line_offsets(path)?;
        let pad_id = resolve_pad_id(&tokenizer);
        let order = build_order(line_offsets.len(), shuffle, seed);
        Ok(Self {
            path: path.to_path_buf(),
            source: DatasetSource::Jsonl {
                tokenizer,
                line_offsets,
                text_field: text_field.map(str::to_owned),
                pad_id,
            },
            seq_len,
            batch_size,
            shuffle,
            seed,
            order,
            current_step: 0,
        })
    }

    /// Opens a plain-text corpus (`.txt`), scanning only line byte offsets into RAM (＾ω＾)
    ///
    /// During `next_batch()`, each line is read on-the-fly, tokenized with `BpeTokenizer`, and
    /// padded/truncated to `(seq_len + 1)` tokens.
    pub fn from_text(
        path: &Path,
        tokenizer: BpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
    ) -> OchreResult<Self> {
        validate_dims(seq_len, batch_size)?;
        let line_offsets = scan_line_offsets(path)?;
        let pad_id = resolve_pad_id(&tokenizer);
        let order = build_order(line_offsets.len(), shuffle, seed);
        Ok(Self {
            path: path.to_path_buf(),
            source: DatasetSource::Text {
                tokenizer,
                line_offsets,
                pad_id,
            },
            seq_len,
            batch_size,
            shuffle,
            seed,
            order,
            current_step: 0,
        })
    }

    /// Loads and returns the next batch using Rayon parallel I/O + tokenization, or `None` at EOF (*≧ω≦*)
    pub fn next_batch(&mut self) -> OchreResult<Option<TokenBatch>> {
        let total_batches = self.num_batches();
        if self.current_step >= total_batches {
            return Ok(None);
        }

        let start = self.current_step * self.batch_size;
        let end = (start + self.batch_size).min(self.len());
        let indices = &self.order[start..end];
        let window_len = self.seq_len + 1;

        let windows: Vec<Vec<usize>> = match &self.source {
            DatasetSource::Bin { dtype } => {
                let path = &self.path;
                let dtype = *dtype;
                let elem_bytes = dtype.byte_width();
                let window_bytes = window_len * elem_bytes;

                indices
                    .par_iter()
                    .map_init(
                        || File::open(path),
                        |file_res, &window_idx| {
                            let file = file_res.as_mut().map_err(|err| {
                                OchreError::General(format!(
                                    "Failed to open binary dataset '{}': {err} (´；ω；`)",
                                    path.display()
                                ))
                            })?;
                            read_bin_window(file, dtype, window_idx, window_len, window_bytes)
                        },
                    )
                    .collect::<OchreResult<Vec<Vec<usize>>>>()?
            }
            DatasetSource::Jsonl {
                tokenizer,
                line_offsets,
                text_field,
                pad_id,
            } => {
                let path = &self.path;
                let pad_id = *pad_id;
                let field_ref = text_field.as_deref();

                indices
                    .par_iter()
                    .map_init(
                        || File::open(path).map(|f| (BufReader::new(f), Vec::<u8>::new())),
                        |reader_res, &sample_idx| {
                            let (reader, line_buf) = reader_res.as_mut().map_err(|err| {
                                OchreError::General(format!(
                                    "Failed to open JSONL dataset '{}': {err} (´；ω；`)",
                                    path.display()
                                ))
                            })?;
                            let offset = line_offsets[sample_idx];
                            let line = read_line_at_offset(reader, offset, line_buf)?;
                            let tokens = tokenize_jsonl_line(line, tokenizer, field_ref)?;
                            Ok(fit_window(tokens, window_len, pad_id))
                        },
                    )
                    .collect::<OchreResult<Vec<Vec<usize>>>>()?
            }
            DatasetSource::Text {
                tokenizer,
                line_offsets,
                pad_id,
            } => {
                let path = &self.path;
                let pad_id = *pad_id;

                indices
                    .par_iter()
                    .map_init(
                        || File::open(path).map(|f| (BufReader::new(f), Vec::<u8>::new())),
                        |reader_res, &sample_idx| {
                            let (reader, line_buf) = reader_res.as_mut().map_err(|err| {
                                OchreError::General(format!(
                                    "Failed to open text dataset '{}': {err} (´；ω；`)",
                                    path.display()
                                ))
                            })?;
                            let offset = line_offsets[sample_idx];
                            let line = read_line_at_offset(reader, offset, line_buf)?;
                            let tokens = tokenizer.encode(line, true);
                            Ok(fit_window(tokens, window_len, pad_id))
                        },
                    )
                    .collect::<OchreResult<Vec<Vec<usize>>>>()?
            }
        };

        let actual_batch = windows.len();
        let mut input_ids = Vec::with_capacity(actual_batch * self.seq_len);
        let mut targets = Vec::with_capacity(actual_batch * self.seq_len);
        for w in windows {
            input_ids.extend_from_slice(&w[..self.seq_len]);
            targets.extend_from_slice(&w[1..window_len]);
        }

        self.current_step += 1;
        Ok(Some(TokenBatch {
            input_ids,
            targets,
            batch: actual_batch,
            seq_len: self.seq_len,
        }))
    }

    /// Returns the current batch step index for checkpoint saving (＾ω＾)
    #[inline]
    pub fn checkpoint_offset(&self) -> usize {
        self.current_step
    }

    /// Seeks directly to batch `step` (clamped to `num_batches()`) for checkpoint resumption (＾▽＾)
    #[inline]
    pub fn seek(&mut self, step: usize) {
        self.current_step = step.min(self.num_batches());
    }

    /// Resets the batch cursor back to step `0` while keeping the deterministic sample order.
    #[inline]
    pub fn reset(&mut self) {
        self.current_step = 0;
    }

    /// Returns the total number of `(seq_len + 1)` sample windows in the dataset.
    #[inline]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Returns `true` when the dataset contains zero sample windows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Returns the total number of batches (`ceil(len / batch_size)`).
    #[inline]
    pub fn num_batches(&self) -> usize {
        self.order.len().div_ceil(self.batch_size)
    }

    /// Returns the configured sequence length.
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns the configured batch size.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Returns whether deterministic shuffling is enabled and its seed.
    #[inline]
    pub fn shuffle_config(&self) -> (bool, u64) {
        (self.shuffle, self.seed)
    }
}

fn validate_dims(seq_len: usize, batch_size: usize) -> OchreResult<()> {
    if seq_len == 0 {
        return Err(OchreError::InvalidParameter(
            "TokenDataset seq_len must be > 0 ( >_< )".into(),
        ));
    }
    if batch_size == 0 {
        return Err(OchreError::InvalidParameter(
            "TokenDataset batch_size must be > 0 ( >_< )".into(),
        ));
    }
    Ok(())
}

fn build_order(len: usize, shuffle: bool, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    if shuffle && len > 1 {
        FastRng::new(seed).shuffle(&mut order);
    }
    order
}

#[inline]
fn resolve_pad_id(tokenizer: &BpeTokenizer) -> usize {
    tokenizer
        .eos_token_id
        .or(tokenizer.bos_token_id)
        .unwrap_or(0)
}

fn scan_line_offsets(path: &Path) -> OchreResult<Vec<u64>> {
    let file = File::open(path).map_err(|err| {
        OchreError::General(format!(
            "Failed to open dataset file '{}': {err} (´；ω；`)",
            path.display()
        ))
    })?;
    let mut reader = BufReader::new(file);
    let mut offsets = Vec::new();
    let mut line_buf = Vec::new();
    let mut byte_offset: u64 = 0;

    loop {
        line_buf.clear();
        let bytes_read = reader.read_until(b'\n', &mut line_buf).map_err(|err| {
            OchreError::General(format!(
                "Failed scanning line offsets in '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?;
        if bytes_read == 0 {
            break;
        }
        if !line_buf.iter().all(|b| b.is_ascii_whitespace()) {
            offsets.push(byte_offset);
        }
        byte_offset = byte_offset.saturating_add(bytes_read as u64);
    }

    if offsets.is_empty() {
        return Err(OchreError::EmptyData);
    }
    Ok(offsets)
}

fn read_bin_window(
    file: &mut File,
    dtype: TokenBinDType,
    window_idx: usize,
    window_len: usize,
    window_bytes: usize,
) -> OchreResult<Vec<usize>> {
    let byte_offset = (window_idx as u64)
        .checked_mul(window_bytes as u64)
        .ok_or_else(|| {
            OchreError::InvalidParameter("Binary window offset overflow ( >_< )".into())
        })?;
    file.seek(SeekFrom::Start(byte_offset)).map_err(|err| {
        OchreError::General(format!(
            "Failed to seek binary dataset window: {err} (´；ω；`)"
        ))
    })?;

    let mut raw = vec![0u8; window_bytes];
    file.read_exact(&mut raw).map_err(|err| {
        OchreError::General(format!(
            "Failed to read binary dataset window: {err} (´；ω；`)"
        ))
    })?;

    let mut out = Vec::with_capacity(window_len);
    match dtype {
        TokenBinDType::U16 => {
            for chunk in raw.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes(*chunk) as usize);
            }
        }
        TokenBinDType::U32 => {
            for chunk in raw.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(*chunk) as usize);
            }
        }
    }
    Ok(out)
}

fn read_line_at_offset<'a>(
    reader: &mut BufReader<File>,
    offset: u64,
    line_buf: &'a mut Vec<u8>,
) -> OchreResult<&'a str> {
    reader.seek(SeekFrom::Start(offset)).map_err(|err| {
        OchreError::General(format!(
            "Failed to seek dataset line offset {offset}: {err} (´；ω；`)"
        ))
    })?;
    line_buf.clear();
    let n = reader.read_until(b'\n', line_buf).map_err(|err| {
        OchreError::General(format!(
            "Failed to read dataset line at offset {offset}: {err} (´；ω；`)"
        ))
    })?;
    if n == 0 {
        return Err(OchreError::InvalidParameter(format!(
            "Unexpected EOF reading dataset offset {offset} ( >_< )"
        )));
    }
    let text = std::str::from_utf8(line_buf).map_err(|err| {
        OchreError::InvalidParameter(format!(
            "Invalid UTF-8 in dataset line at offset {offset}: {err} ( >_< )"
        ))
    })?;
    Ok(text.trim_end_matches(['\r', '\n']))
}

fn tokenize_jsonl_line(
    line: &str,
    tokenizer: &BpeTokenizer,
    text_field: Option<&str>,
) -> OchreResult<Vec<usize>> {
    let val = parse_json(line)?;
    if let Some(field) = text_field {
        let Some(field_val) = val.get_field(field) else {
            return Err(OchreError::InvalidParameter(format!(
                "JSONL record is missing field '{field}' ( >_< )"
            )));
        };
        return encode_json_field(field_val, tokenizer, field);
    }

    if let Some(text_val) = val.get_field("text") {
        return encode_json_field(text_val, tokenizer, "text");
    }
    if let Some(msgs_val) = val.get_field("messages") {
        return encode_json_field(msgs_val, tokenizer, "messages");
    }
    Err(OchreError::InvalidParameter(
        "JSONL record must contain 'text', 'messages', or the configured text_field ( >_< )".into(),
    ))
}

fn encode_json_field(
    field_val: &JsonValue,
    tokenizer: &BpeTokenizer,
    field_name: &str,
) -> OchreResult<Vec<usize>> {
    if let Some(text) = field_val.as_str() {
        return Ok(tokenizer.encode(text, true));
    }
    if let Some(arr) = field_val.as_array() {
        let mut messages = Vec::with_capacity(arr.len());
        for item in arr {
            let role = item
                .get_field("role")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    OchreError::InvalidParameter(format!(
                        "JSONL '{field_name}' item missing string 'role' ( >_< )"
                    ))
                })?;
            let content = item
                .get_field("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    OchreError::InvalidParameter(format!(
                        "JSONL '{field_name}' item missing string 'content' ( >_< )"
                    ))
                })?;
            messages.push((role.to_owned(), content.to_owned()));
        }
        let formatted = tokenizer.apply_chat_template(&messages, false);
        return Ok(tokenizer.encode(&formatted, true));
    }
    Err(OchreError::InvalidParameter(format!(
        "JSONL field '{field_name}' must be a string or array of chat messages ( >_< )"
    )))
}

fn fit_window(mut tokens: Vec<usize>, window_len: usize, pad_id: usize) -> Vec<usize> {
    if tokens.len() > window_len {
        tokens.truncate(window_len);
    } else if tokens.len() < window_len {
        tokens.resize(window_len, pad_id);
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempFileGuard {
        path: PathBuf,
    }

    impl TempFileGuard {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tid = format!("{:?}", std::thread::current().id());
            let clean_tid: String = tid.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
            let path = std::env::temp_dir().join(format!(
                "ochreml_dataset_{name}_{}_{}_{}.tmp",
                std::process::id(),
                clean_tid,
                nanos
            ));
            Self { path }
        }
    }

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn make_test_tokenizer() -> BpeTokenizer {
        let json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "special": true},
                {"id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|im_start|>": 0,
                    "<|im_end|>": 1,
                    "a": 2,
                    "b": 3,
                    "c": 4,
                    "d": 5,
                    "e": 6,
                    "f": 7,
                    "h": 8,
                    "i": 9,
                    "u": 10,
                    "s": 11,
                    "r": 12,
                    "n": 13,
                    "t": 14,
                    "Ġ": 15,
                    "Ċ": 16
                },
                "merges": []
            },
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false}
        }"#;
        BpeTokenizer::from_json_str(json).expect("valid test tokenizer")
    }

    #[test]
    fn test_bin_dataset_u16_and_u32_streaming_and_seek() {
        let guard_u16 = TempFileGuard::new("u16");
        {
            let mut f = File::create(&guard_u16.path).unwrap();
            // 13 tokens -> with seq_len=3 (window=4), yields 3 windows: [0..4], [4..8], [8..12]
            for v in 0u16..13u16 {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }

        let mut ds = TokenDataset::from_bin(&guard_u16.path, TokenBinDType::U16, 3, 2, false, 42)
            .expect("from_bin u16");
        assert_eq!(ds.len(), 3);
        assert_eq!(ds.num_batches(), 2);
        assert_eq!(ds.checkpoint_offset(), 0);

        let b0 = ds.next_batch().unwrap().unwrap();
        assert_eq!(b0.batch, 2);
        assert_eq!(b0.seq_len, 3);
        assert_eq!(b0.input_ids, vec![0, 1, 2, 4, 5, 6]);
        assert_eq!(b0.targets, vec![1, 2, 3, 5, 6, 7]);
        assert_eq!(ds.checkpoint_offset(), 1);

        let b1 = ds.next_batch().unwrap().unwrap();
        assert_eq!(b1.batch, 1);
        assert_eq!(b1.input_ids, vec![8, 9, 10]);
        assert_eq!(b1.targets, vec![9, 10, 11]);
        assert_eq!(ds.checkpoint_offset(), 2);
        assert!(ds.next_batch().unwrap().is_none());

        // Seek back to step 1 and verify exact replay
        ds.seek(1);
        let b1_replay = ds.next_batch().unwrap().unwrap();
        assert_eq!(b1_replay, b1);

        // Reset and verify step 0
        ds.reset();
        assert_eq!(ds.checkpoint_offset(), 0);
        assert_eq!(ds.next_batch().unwrap().unwrap(), b0);

        // U32 with deterministic shuffle
        let guard_u32 = TempFileGuard::new("u32");
        {
            let mut f = File::create(&guard_u32.path).unwrap();
            for v in 100u32..120u32 {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let mut ds_a =
            TokenDataset::from_bin(&guard_u32.path, TokenBinDType::U32, 4, 2, true, 1234).unwrap();
        let mut ds_b =
            TokenDataset::from_bin(&guard_u32.path, TokenBinDType::U32, 4, 2, true, 1234).unwrap();
        assert_eq!(ds_a.len(), 4);
        assert_eq!(ds_a.next_batch().unwrap(), ds_b.next_batch().unwrap());
        assert_eq!(ds_a.next_batch().unwrap(), ds_b.next_batch().unwrap());
    }

    #[test]
    fn test_jsonl_text_and_messages_datasets() {
        let tok = make_test_tokenizer();
        let guard_jsonl = TempFileGuard::new("jsonl");
        {
            let mut f = File::create(&guard_jsonl.path).unwrap();
            writeln!(f, r#"{{"text": "abcdef"}}"#).unwrap();
            writeln!(f).unwrap();
            writeln!(
                f,
                r#"{{"messages": [{{"role": "user", "content": "hi"}}, {{"role": "assistant", "content": "ab"}}]}}"#
            )
            .unwrap();
        }

        let mut ds = TokenDataset::from_jsonl(&guard_jsonl.path, tok.clone(), 4, 2, None, false, 7)
            .expect("from_jsonl");
        assert_eq!(ds.len(), 2);
        assert_eq!(ds.num_batches(), 1);
        let batch = ds.next_batch().unwrap().unwrap();
        assert_eq!(batch.batch, 2);
        assert_eq!(batch.seq_len, 4);
        assert_eq!(batch.input_ids.len(), 8);
        assert_eq!(batch.targets.len(), 8);
        assert!(batch.input_ids.iter().all(|&id| id < tok.vocab_size()));
        assert!(batch.targets.iter().all(|&id| id < tok.vocab_size()));
        assert!(ds.next_batch().unwrap().is_none());

        // Plain text dataset
        let guard_txt = TempFileGuard::new("txt");
        {
            let mut f = File::create(&guard_txt.path).unwrap();
            writeln!(f, "abc").unwrap();
            writeln!(f, "defabc").unwrap();
            writeln!(f, "hi").unwrap();
        }
        let mut txt_ds = TokenDataset::from_text(&guard_txt.path, tok.clone(), 3, 2, true, 99)
            .expect("from_text");
        assert_eq!(txt_ds.len(), 3);
        assert_eq!(txt_ds.num_batches(), 2);
        let tb0 = txt_ds.next_batch().unwrap().unwrap();
        let tb1 = txt_ds.next_batch().unwrap().unwrap();
        assert_eq!(tb0.batch, 2);
        assert_eq!(tb1.batch, 1);
        assert!(txt_ds.next_batch().unwrap().is_none());
    }
}
