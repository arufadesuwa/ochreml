// OchreML Pure-Rust BPE & SentencePiece Tokenizer (*≧ω≦*)
// Supports Byte-level BPE (SmolLM2, Qwen2.5, Qwen3, Llama-3) and Metaspace/SentencePiece
// (Mistral, GGUF) with zero regex/serde dependencies and incremental UTF-8 streaming decode.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

use crate::dit_io::{
    ByteReader, write_bool, write_opt_str, write_opt_usize, write_str_vec, write_u8, write_usize,
    write_usize_vec,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::json_lite::{JsonValue, parse_json};

const OTOK_MAGIC: &[u8; 5] = b"OTOK\x01";

/// Pre-tokenization strategy controlling word, digit, and whitespace segmentation (＾ω＾)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// Classic GPT-2 byte-level BPE regex (` ?\p{L}+`, ` ?\p{N}+`, whitespace lookahead).
    Gpt2,
    /// Llama-3 / Qwen2 / Qwen3 / SmolLM2 regex (1-3 digit chunks, `[^\r\n\p{L}\p{N}]?\p{L}+`, `\s*[\r\n]+`).
    Llama3Qwen2,
    /// SentencePiece / Mistral metaspace (`▁` space replacement + `<0xXX>` byte fallback).
    Metaspace,
}

#[derive(Clone, Debug)]
struct AddedToken {
    id: usize,
    content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    special: bool,
}

/// Incremental UTF-8 stream decoder holding trailing incomplete multi-byte sequences across tokens (＾▽＾)
#[derive(Clone, Debug, Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
    emitted_any: bool,
    strip_first_space: bool,
}

impl StreamDecoder {
    /// Creates a new `StreamDecoder` with an empty byte buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `StreamDecoder` configured for a specific [`BpeTokenizer`] (handles Metaspace leading space).
    pub fn for_tokenizer(tokenizer: &BpeTokenizer) -> Self {
        Self {
            pending: Vec::new(),
            emitted_any: false,
            strip_first_space: tokenizer.kind == PreTokenizerKind::Metaspace
                && tokenizer.add_prefix_space,
        }
    }

    /// Appends raw decoded bytes and returns all complete valid UTF-8 characters available so far.
    /// Incomplete trailing multi-byte UTF-8 sequences are retained until subsequent calls complete them.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();

        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(valid);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        // Incomplete multi-byte UTF-8 sequence at buffer tail: wait for next token.
                        None => break,
                        // Genuinely invalid byte(s): emit replacement char and advance past them.
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            let drain_len = bad_len.min(self.pending.len());
                            self.pending.drain(..drain_len);
                        }
                    }
                }
            }
        }

        out
    }

    /// Decodes a single token ID from `tokenizer` incrementally without U+FFFD glitches on split UTF-8.
    pub fn push_token(
        &mut self,
        tokenizer: &BpeTokenizer,
        id: usize,
        skip_special_tokens: bool,
    ) -> String {
        if id >= tokenizer.id_to_token.len() {
            return String::new();
        }
        if skip_special_tokens && tokenizer.special_ids.contains(&id) {
            return String::new();
        }
        let mut raw = Vec::new();
        tokenizer.append_token_bytes(id, &mut raw);
        let mut text = self.push_bytes(&raw);
        if !text.is_empty() {
            if !self.emitted_any
                && (self.strip_first_space
                    || (tokenizer.kind == PreTokenizerKind::Metaspace
                        && tokenizer.add_prefix_space))
                && text.starts_with(' ')
            {
                text.remove(0);
            }
            self.emitted_any = true;
        }
        text
    }

    /// Flushes any remaining incomplete bytes at end-of-stream using lossy UTF-8 conversion.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }

    /// Resets internal buffer state for a fresh generation stream.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.emitted_any = false;
    }
}

/// Pure-Rust Byte-Level BPE and SentencePiece/Metaspace tokenizer (*≧ω≦*)
#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    /// Beginning-of-sequence token ID, if present.
    pub bos_token_id: Option<usize>,
    /// End-of-sequence token ID, if present.
    pub eos_token_id: Option<usize>,
    /// All recognized stop / end-of-turn token IDs.
    pub stop_token_ids: Vec<usize>,
    kind: PreTokenizerKind,
    add_prefix_space: bool,
    prepend_bos_on_encode: bool,
    unk_token_id: Option<usize>,
    chat_template: Option<String>,
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    added_tokens: Vec<AddedToken>,
    added_by_first_byte: [Vec<usize>; 256],
    special_ids: HashSet<usize>,
    added_ids: HashSet<usize>,
    byte_to_char: [char; 256],
    char_to_byte: [Option<u8>; 324],
}

impl BpeTokenizer {
    /// Loads a `BpeTokenizer` from a HuggingFace `tokenizer.json` file (＾ω＾)
    pub fn from_file(path: &Path) -> OchreResult<Self> {
        let json = std::fs::read_to_string(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to read tokenizer file '{}': {err} (´；ω；`)",
                path.display()
            ))
        })?;
        Self::from_json_str(&json)
    }

    /// Parses a `BpeTokenizer` from the JSON text of a HuggingFace `tokenizer.json` file (＾ω＾)
    pub fn from_json_str(json: &str) -> OchreResult<Self> {
        let root = parse_json(json)?;
        let model = root
            .get_field("model")
            .ok_or_else(|| OchreError::InvalidParameter("tokenizer.json missing 'model'".into()))?;

        let vocab_obj = model
            .get_field("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                OchreError::InvalidParameter("tokenizer.json missing 'model.vocab' object".into())
            })?;

        let mut max_id: Option<usize> = None;
        for id_val in vocab_obj.values() {
            let id = id_val.as_usize().ok_or_else(|| {
                OchreError::InvalidParameter("tokenizer.json vocab ID must be non-negative".into())
            })?;
            max_id = Some(max_id.map_or(id, |m| m.max(id)));
        }

        let mut parsed_added = Vec::new();
        if let Some(arr) = root.get_field("added_tokens").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(id) = item.get_field("id").and_then(|v| v.as_usize()) else {
                    continue;
                };
                let Some(content) = item.get_field("content").and_then(|v| v.as_str()) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                max_id = Some(max_id.map_or(id, |m| m.max(id)));
                parsed_added.push(AddedToken {
                    id,
                    content: content.to_owned(),
                    single_word: item
                        .get_field("single_word")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    lstrip: item
                        .get_field("lstrip")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    rstrip: item
                        .get_field("rstrip")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    special: item
                        .get_field("special")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                });
            }
        }

        let vocab_len = max_id.map_or(0, |m| m + 1);
        if vocab_len == 0 {
            return Err(OchreError::InvalidParameter(
                "tokenizer.json vocabulary is empty".into(),
            ));
        }

        let mut id_to_token = vec![String::new(); vocab_len];
        let mut token_to_id = HashMap::with_capacity(vocab_len);
        for (tok, id_val) in vocab_obj {
            if let Some(id) = id_val.as_usize() {
                id_to_token[id] = tok.clone();
                token_to_id.insert(tok.clone(), id as u32);
            }
        }
        for tok in &parsed_added {
            id_to_token[tok.id] = tok.content.clone();
            token_to_id.insert(tok.content.clone(), tok.id as u32);
        }

        let mut merges = HashMap::new();
        if let Some(merge_arr) = model.get_field("merges").and_then(|v| v.as_array()) {
            merges.reserve(merge_arr.len());
            for (rank, entry) in merge_arr.iter().enumerate() {
                let pair = match entry {
                    JsonValue::Str(s) => s.split_once(' '),
                    JsonValue::Array(parts) if parts.len() == 2 => {
                        match (parts[0].as_str(), parts[1].as_str()) {
                            (Some(l), Some(r)) => Some((l, r)),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some((left_str, right_str)) = pair
                    && let (Some(&left_id), Some(&right_id)) =
                        (token_to_id.get(left_str), token_to_id.get(right_str))
                {
                    let mut merged_str = String::with_capacity(left_str.len() + right_str.len());
                    merged_str.push_str(left_str);
                    merged_str.push_str(right_str);
                    if let Some(&merged_id) = token_to_id.get(&merged_str) {
                        merges
                            .entry((left_id, right_id))
                            .or_insert((rank as u32, merged_id));
                    }
                }
            }
        }

        let (kind, add_prefix_space) = detect_json_pretokenizer(&root, &token_to_id);

        let unk_token_id = model
            .get_field("unk_token")
            .and_then(|v| v.as_str())
            .and_then(|s| token_to_id.get(s).map(|&id| id as usize))
            .or_else(|| token_to_id.get("<unk>").map(|&id| id as usize));

        let (bos_token_id, prepend_bos_on_encode) =
            detect_json_bos(&root, &token_to_id, &parsed_added);
        let (eos_token_id, stop_token_ids) = detect_eos_and_stops(None, &token_to_id);

        Ok(Self::assemble(
            kind,
            add_prefix_space,
            prepend_bos_on_encode,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            stop_token_ids,
            None,
            id_to_token,
            token_to_id,
            merges,
            parsed_added,
        ))
    }

    /// Constructs a `BpeTokenizer` from extracted GGUF metadata arrays (＾ω＾)
    pub fn from_gguf_metadata(
        model_type: &str,
        pre_type: Option<&str>,
        tokens: Vec<String>,
        merges: Vec<String>,
        bos_id: Option<usize>,
        eos_id: Option<usize>,
        chat_template: Option<String>,
    ) -> OchreResult<Self> {
        if tokens.is_empty() {
            return Err(OchreError::InvalidParameter(
                "GGUF tokenizer vocabulary cannot be empty".into(),
            ));
        }

        let vocab_len = tokens.len();
        let mut token_to_id = HashMap::with_capacity(vocab_len);
        for (id, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(id as u32);
        }

        let kind = detect_gguf_pretokenizer(model_type, pre_type, &token_to_id);
        let add_prefix_space = kind == PreTokenizerKind::Metaspace;

        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.iter().enumerate() {
            if let Some((left_str, right_str)) = line.split_once(' ')
                && let (Some(&left_id), Some(&right_id)) =
                    (token_to_id.get(left_str), token_to_id.get(right_str))
            {
                let mut merged_str = String::with_capacity(left_str.len() + right_str.len());
                merged_str.push_str(left_str);
                merged_str.push_str(right_str);
                if let Some(&merged_id) = token_to_id.get(&merged_str) {
                    merge_map
                        .entry((left_id, right_id))
                        .or_insert((rank as u32, merged_id));
                }
            }
        }

        let mut added_tokens = Vec::new();
        for (id, tok) in tokens.iter().enumerate() {
            let is_explicit_special = bos_id == Some(id) || eos_id == Some(id);
            if is_explicit_special || is_gguf_control_token(tok) {
                added_tokens.push(AddedToken {
                    id,
                    content: tok.clone(),
                    single_word: false,
                    lstrip: false,
                    rstrip: false,
                    special: true,
                });
            }
        }

        let unk_token_id = token_to_id.get("<unk>").map(|&id| id as usize);
        let valid_bos = bos_id.filter(|&id| id < vocab_len);
        let valid_eos = eos_id.filter(|&id| id < vocab_len);
        let (detected_eos, stop_token_ids) = detect_eos_and_stops(valid_eos, &token_to_id);

        Ok(Self::assemble(
            kind,
            add_prefix_space,
            valid_bos.is_some(),
            valid_bos,
            detected_eos,
            unk_token_id,
            stop_token_ids,
            chat_template,
            tokens,
            token_to_id,
            merge_map,
            added_tokens,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        kind: PreTokenizerKind,
        add_prefix_space: bool,
        prepend_bos_on_encode: bool,
        bos_token_id: Option<usize>,
        eos_token_id: Option<usize>,
        unk_token_id: Option<usize>,
        stop_token_ids: Vec<usize>,
        chat_template: Option<String>,
        id_to_token: Vec<String>,
        token_to_id: HashMap<String, u32>,
        merges: HashMap<(u32, u32), (u32, u32)>,
        mut added_tokens: Vec<AddedToken>,
    ) -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        added_tokens.sort_by_key(|tok| Reverse(tok.content.len()));

        let mut added_by_first_byte: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
        let mut special_ids = HashSet::new();
        let mut added_ids = HashSet::new();
        for (idx, tok) in added_tokens.iter().enumerate() {
            if let Some(&first_b) = tok.content.as_bytes().first() {
                added_by_first_byte[first_b as usize].push(idx);
            }
            added_ids.insert(tok.id);
            if tok.special {
                special_ids.insert(tok.id);
            }
        }
        if let Some(bos) = bos_token_id {
            special_ids.insert(bos);
        }
        if let Some(eos) = eos_token_id {
            special_ids.insert(eos);
        }

        Self {
            bos_token_id,
            eos_token_id,
            stop_token_ids,
            kind,
            add_prefix_space,
            prepend_bos_on_encode,
            unk_token_id,
            chat_template,
            id_to_token,
            token_to_id,
            merges,
            added_tokens,
            added_by_first_byte,
            special_ids,
            added_ids,
            byte_to_char,
            char_to_byte,
        }
    }

    /// Returns the total vocabulary size.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Returns the detected [`PreTokenizerKind`] for this tokenizer.
    #[inline]
    pub fn pre_tokenizer_kind(&self) -> PreTokenizerKind {
        self.kind
    }

    /// Encodes `text` into token IDs, optionally prepending BOS when `add_special_tokens` is `true` (*≧ω≦*)
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if text.is_empty() {
            if add_special_tokens
                && self.prepend_bos_on_encode
                && let Some(bos) = self.bos_token_id
            {
                out.push(bos);
            }
            return out;
        }

        let segments = self.split_added_tokens(text);
        let mut is_first_text_segment = true;
        for seg in segments {
            match seg {
                TextSegment::Added(id) => {
                    out.push(id);
                    is_first_text_segment = false;
                }
                TextSegment::Normal(slice) => {
                    match self.kind {
                        PreTokenizerKind::Gpt2 | PreTokenizerKind::Llama3Qwen2 => {
                            for chunk in pre_tokenize_segment(self.kind, slice) {
                                self.encode_byte_level_chunk(chunk, &mut out);
                            }
                        }
                        PreTokenizerKind::Metaspace => {
                            let prepend = self.add_prefix_space && is_first_text_segment;
                            for chunk in pre_tokenize_metaspace(slice, prepend) {
                                self.encode_metaspace_chunk(&chunk, &mut out);
                            }
                        }
                    }
                    is_first_text_segment = false;
                }
            }
        }

        if add_special_tokens
            && self.prepend_bos_on_encode
            && let Some(bos) = self.bos_token_id
            && out.first() != Some(&bos)
        {
            out.insert(0, bos);
        }
        out
    }

    /// Decodes token IDs back to a UTF-8 `String`, optionally skipping special tokens (＾ω＾)
    pub fn decode(&self, ids: &[usize], skip_special_tokens: bool) -> String {
        let mut raw_bytes = Vec::new();
        let mut seen_non_special = false;
        let mut strip_space_idx: Option<usize> = None;

        for &id in ids {
            if id >= self.id_to_token.len() {
                continue;
            }
            let is_special = self.special_ids.contains(&id);
            if skip_special_tokens && is_special {
                continue;
            }
            if !is_special && !seen_non_special {
                seen_non_special = true;
                if self.kind == PreTokenizerKind::Metaspace
                    && self.add_prefix_space
                    && self.id_to_token[id].starts_with('\u{2581}')
                {
                    strip_space_idx = Some(raw_bytes.len());
                }
            }
            self.append_token_bytes(id, &mut raw_bytes);
        }

        if let Some(idx) = strip_space_idx
            && raw_bytes.get(idx) == Some(&b' ')
        {
            raw_bytes.remove(idx);
        }
        String::from_utf8_lossy(&raw_bytes).into_owned()
    }

    fn append_token_bytes(&self, id: usize, out: &mut Vec<u8>) {
        let tok = &self.id_to_token[id];
        if self.added_ids.contains(&id) || self.special_ids.contains(&id) {
            out.extend_from_slice(tok.as_bytes());
            return;
        }
        match self.kind {
            PreTokenizerKind::Gpt2 | PreTokenizerKind::Llama3Qwen2 => {
                let mut utf8_buf = [0u8; 4];
                for ch in tok.chars() {
                    let code = ch as usize;
                    if code < self.char_to_byte.len()
                        && let Some(b) = self.char_to_byte[code]
                    {
                        out.push(b);
                        continue;
                    }
                    out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                }
            }
            PreTokenizerKind::Metaspace => {
                if let Some(byte) = parse_byte_fallback_token(tok) {
                    out.push(byte);
                    return;
                }
                let mut utf8_buf = [0u8; 4];
                for ch in tok.chars() {
                    if ch == '\u{2581}' {
                        out.push(b' ');
                    } else {
                        out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                    }
                }
            }
        }
    }

    /// Formats `(role, content)` chat messages using ChatML, Llama-3, Mistral, or Raw templates (＾▽＾)
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> String {
        let style = self.detect_chat_template_style();
        let mut out = String::new();

        match style {
            ChatTemplateStyle::ChatMl => {
                for (role, content) in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
                if add_generation_prompt {
                    out.push_str("<|im_start|>assistant\n");
                }
            }
            ChatTemplateStyle::Llama3 => {
                if self.token_to_id.contains_key("<|begin_of_text|>") {
                    out.push_str("<|begin_of_text|>");
                }
                for (role, content) in messages {
                    out.push_str("<|start_header_id|>");
                    out.push_str(role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(content);
                    out.push_str("<|eot_id|>");
                }
                if add_generation_prompt {
                    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            }
            ChatTemplateStyle::Mistral => {
                if self.token_to_id.contains_key("<s>") {
                    out.push_str("<s>");
                }
                let mut pending_system: Option<&str> = None;
                for (idx, (role, content)) in messages.iter().enumerate() {
                    if idx == 0 && role == "system" {
                        pending_system = Some(content.as_str());
                        continue;
                    }
                    if role == "user" {
                        out.push_str("[INST] ");
                        if let Some(sys) = pending_system.take() {
                            out.push_str(sys);
                            out.push_str("\n\n");
                        }
                        out.push_str(content);
                        out.push_str(" [/INST]");
                    } else if role == "assistant" {
                        out.push(' ');
                        out.push_str(content);
                        out.push_str("</s>");
                    } else {
                        out.push_str("[INST] ");
                        out.push_str(role);
                        out.push_str(": ");
                        out.push_str(content);
                        out.push_str(" [/INST]");
                    }
                }
                if let Some(sys) = pending_system {
                    out.push_str("[INST] ");
                    out.push_str(sys);
                    out.push_str(" [/INST]");
                }
            }
            ChatTemplateStyle::Raw => {
                for (role, content) in messages {
                    out.push_str(role);
                    out.push_str(": ");
                    out.push_str(content);
                    out.push('\n');
                }
                if add_generation_prompt {
                    out.push_str("assistant: ");
                }
            }
        }

        out
    }

    fn detect_chat_template_style(&self) -> ChatTemplateStyle {
        if let Some(tmpl) = &self.chat_template {
            if tmpl.contains("<|im_start|>") {
                return ChatTemplateStyle::ChatMl;
            }
            if tmpl.contains("<|start_header_id|>") {
                return ChatTemplateStyle::Llama3;
            }
            if tmpl.contains("[INST]") {
                return ChatTemplateStyle::Mistral;
            }
        }
        if self.token_to_id.contains_key("<|im_start|>")
            && self.token_to_id.contains_key("<|im_end|>")
        {
            return ChatTemplateStyle::ChatMl;
        }
        if self.token_to_id.contains_key("<|start_header_id|>")
            && self.token_to_id.contains_key("<|end_header_id|>")
            && self.token_to_id.contains_key("<|eot_id|>")
        {
            return ChatTemplateStyle::Llama3;
        }
        if self.token_to_id.contains_key("[INST]") && self.token_to_id.contains_key("[/INST]") {
            return ChatTemplateStyle::Mistral;
        }
        ChatTemplateStyle::Raw
    }

    /// Serializes this tokenizer into a compact binary byte blob for `.dit` embedding (o´∀｀o)
    pub fn to_compact_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.id_to_token.len() * 16 + self.merges.len() * 16 + 64);
        buf.extend_from_slice(OTOK_MAGIC);
        let kind_tag = match self.kind {
            PreTokenizerKind::Gpt2 => 0u8,
            PreTokenizerKind::Llama3Qwen2 => 1u8,
            PreTokenizerKind::Metaspace => 2u8,
        };
        write_u8(&mut buf, kind_tag);
        write_bool(&mut buf, self.add_prefix_space);
        write_bool(&mut buf, self.prepend_bos_on_encode);
        write_opt_usize(&mut buf, self.bos_token_id);
        write_opt_usize(&mut buf, self.eos_token_id);
        write_opt_usize(&mut buf, self.unk_token_id);
        write_usize_vec(&mut buf, &self.stop_token_ids);
        write_opt_str(&mut buf, &self.chat_template);
        write_str_vec(&mut buf, &self.id_to_token);

        let mut special_sorted: Vec<usize> = self.special_ids.iter().copied().collect();
        special_sorted.sort_unstable();
        write_usize_vec(&mut buf, &special_sorted);

        let mut added_sorted: Vec<usize> = self.added_ids.iter().copied().collect();
        added_sorted.sort_unstable();
        write_usize_vec(&mut buf, &added_sorted);

        let mut merge_entries: Vec<(u32, u32, u32, u32)> = self
            .merges
            .iter()
            .map(|(&(l, r), &(rank, merged))| (rank, l, r, merged))
            .collect();
        merge_entries.sort_unstable();
        write_usize(&mut buf, merge_entries.len());
        for (rank, l, r, merged) in merge_entries {
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&r.to_le_bytes());
            buf.extend_from_slice(&rank.to_le_bytes());
            buf.extend_from_slice(&merged.to_le_bytes());
        }
        buf
    }

    /// Deserializes a `BpeTokenizer` from compact binary bytes created by [`Self::to_compact_bytes`] (o´∀｀o)
    pub fn from_compact_bytes(bytes: &[u8]) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_exact(OTOK_MAGIC.len())?;
        if magic != OTOK_MAGIC {
            return Err(OchreError::CorruptedDitFile);
        }
        let kind = match r.read_u8()? {
            0 => PreTokenizerKind::Gpt2,
            1 => PreTokenizerKind::Llama3Qwen2,
            2 => PreTokenizerKind::Metaspace,
            _ => return Err(OchreError::CorruptedDitFile),
        };
        let add_prefix_space = r.read_bool()?;
        let prepend_bos_on_encode = r.read_bool()?;
        let bos_token_id = r.read_opt_usize()?;
        let eos_token_id = r.read_opt_usize()?;
        let unk_token_id = r.read_opt_usize()?;
        let stop_token_ids = r.read_usize_vec()?;
        let chat_template = r.read_opt_str()?;
        let id_to_token = r.read_str_vec()?;
        let special_list = r.read_usize_vec()?;
        let added_list = r.read_usize_vec()?;

        let vocab_len = id_to_token.len();
        if vocab_len == 0 {
            return Err(OchreError::CorruptedDitFile);
        }
        for id in [bos_token_id, eos_token_id, unk_token_id]
            .into_iter()
            .flatten()
            .chain(stop_token_ids.iter().copied())
            .chain(special_list.iter().copied())
            .chain(added_list.iter().copied())
        {
            if id >= vocab_len {
                return Err(OchreError::CorruptedDitFile);
            }
        }

        let mut token_to_id = HashMap::with_capacity(vocab_len);
        for (id, tok) in id_to_token.iter().enumerate() {
            if !tok.is_empty() {
                token_to_id.entry(tok.clone()).or_insert(id as u32);
            }
        }

        let special_set: HashSet<usize> = special_list.into_iter().collect();
        let added_set: HashSet<usize> = added_list.into_iter().collect();
        let mut all_added_ids: Vec<usize> = added_set.union(&special_set).copied().collect();
        all_added_ids.sort_unstable();
        let mut added_tokens = Vec::with_capacity(all_added_ids.len());
        for id in all_added_ids {
            let content = &id_to_token[id];
            if !content.is_empty() {
                added_tokens.push(AddedToken {
                    id,
                    content: content.clone(),
                    single_word: false,
                    lstrip: false,
                    rstrip: false,
                    special: special_set.contains(&id),
                });
            }
        }

        let merge_count = r.read_usize()?;
        let byte_len = merge_count
            .checked_mul(16)
            .ok_or(OchreError::CorruptedDitFile)?;
        let merge_bytes = r.read_exact(byte_len)?;
        let mut merges = HashMap::with_capacity(merge_count);
        let (chunks, _) = merge_bytes.as_chunks::<16>();
        for chunk in chunks {
            let l = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let right = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let rank = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            let merged = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
            if l as usize >= vocab_len
                || right as usize >= vocab_len
                || merged as usize >= vocab_len
            {
                return Err(OchreError::CorruptedDitFile);
            }
            merges.insert((l, right), (rank, merged));
        }

        Ok(Self::assemble(
            kind,
            add_prefix_space,
            prepend_bos_on_encode,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            stop_token_ids,
            chat_template,
            id_to_token,
            token_to_id,
            merges,
            added_tokens,
        ))
    }

    fn split_added_tokens<'a>(&self, text: &'a str) -> Vec<TextSegment<'a>> {
        if self.added_tokens.is_empty() {
            return vec![TextSegment::Normal(text)];
        }
        let bytes = text.as_bytes();
        let mut out: Vec<TextSegment<'a>> = Vec::new();
        let mut pos = 0usize;
        let mut normal_start = 0usize;

        while pos < bytes.len() {
            let candidates = &self.added_by_first_byte[bytes[pos] as usize];
            let mut matched: Option<&AddedToken> = None;

            for &idx in candidates {
                let tok = &self.added_tokens[idx];
                if !text[pos..].starts_with(&tok.content) {
                    continue;
                }
                if tok.single_word && !is_word_boundary(text, pos, pos + tok.content.len()) {
                    continue;
                }
                matched = Some(tok);
                break;
            }

            if let Some(tok) = matched {
                let mut normal_slice = &text[normal_start..pos];
                if tok.lstrip {
                    normal_slice = normal_slice.trim_end();
                }
                if !normal_slice.is_empty() {
                    out.push(TextSegment::Normal(normal_slice));
                }
                out.push(TextSegment::Added(tok.id));
                pos += tok.content.len();
                if tok.rstrip {
                    while pos < bytes.len() {
                        let ch = text[pos..].chars().next().unwrap_or('\0');
                        if ch.is_whitespace() {
                            pos += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                normal_start = pos;
            } else {
                let ch_len = text[pos..].chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }

        if normal_start < text.len() {
            out.push(TextSegment::Normal(&text[normal_start..]));
        }
        out
    }

    fn encode_byte_level_chunk(&self, chunk: &str, out: &mut Vec<usize>) {
        if chunk.is_empty() {
            return;
        }
        if let Some(&id) = self.token_to_id.get(chunk)
            && chunk
                .bytes()
                .all(|b| self.byte_to_char[b as usize] as u32 == b as u32)
        {
            out.push(id as usize);
            return;
        }

        let mut mapped = String::with_capacity(chunk.len() * 2);
        for &b in chunk.as_bytes() {
            mapped.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.token_to_id.get(&mapped) {
            out.push(id as usize);
            return;
        }

        let mut ids = Vec::with_capacity(chunk.len());
        let mut char_buf = [0u8; 4];
        for &b in chunk.as_bytes() {
            let ch = self.byte_to_char[b as usize];
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            } else if let Some(unk) = self.unk_token_id {
                ids.push(unk as u32);
            }
        }
        self.apply_bpe_merges(&mut ids);
        out.extend(ids.into_iter().map(|id| id as usize));
    }

    fn encode_metaspace_chunk(&self, chunk: &str, out: &mut Vec<usize>) {
        if chunk.is_empty() {
            return;
        }
        if let Some(&id) = self.token_to_id.get(chunk) {
            out.push(id as usize);
            return;
        }

        let mut ids = Vec::with_capacity(chunk.len());
        if self.merges.is_empty() {
            // SentencePiece GGUF models may omit explicit merge rules: match longest vocab pieces greedily.
            self.encode_greedy_vocab(chunk, &mut ids);
            out.extend(ids.into_iter().map(|id| id as usize));
            return;
        }

        let mut char_buf = [0u8; 4];
        for ch in chunk.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            } else {
                self.push_byte_fallback_tokens(s.as_bytes(), &mut ids);
            }
        }
        self.apply_bpe_merges(&mut ids);
        out.extend(ids.into_iter().map(|id| id as usize));
    }

    fn encode_greedy_vocab(&self, chunk: &str, ids: &mut Vec<u32>) {
        let mut pos = 0usize;
        while pos < chunk.len() {
            let tail = &chunk[pos..];
            let mut matched_len = 0usize;
            let mut matched_id = None;

            for (end, _) in tail.char_indices().skip(1) {
                if let Some(&id) = self.token_to_id.get(&tail[..end]) {
                    matched_len = end;
                    matched_id = Some(id);
                }
            }
            if let Some(&id) = self.token_to_id.get(tail) {
                matched_len = tail.len();
                matched_id = Some(id);
            }

            if let Some(id) = matched_id {
                ids.push(id);
                pos += matched_len;
            } else {
                let ch = tail.chars().next().unwrap_or('\0');
                let ch_len = ch.len_utf8();
                self.push_byte_fallback_tokens(&tail.as_bytes()[..ch_len], ids);
                pos += ch_len;
            }
        }
    }

    fn push_byte_fallback_tokens(&self, bytes: &[u8], ids: &mut Vec<u32>) {
        for &b in bytes {
            let mut tag = String::with_capacity(6);
            tag.push_str("<0x");
            tag.push(HEX_UPPER[(b >> 4) as usize]);
            tag.push(HEX_UPPER[(b & 0x0F) as usize]);
            tag.push('>');
            if let Some(&id) = self.token_to_id.get(&tag) {
                ids.push(id);
            } else if let Some(unk) = self.unk_token_id {
                ids.push(unk as u32);
            }
        }
    }

    fn apply_bpe_merges(&self, ids: &mut Vec<u32>) {
        let n = ids.len();
        if n < 2 || self.merges.is_empty() {
            return;
        }

        if n <= 32 {
            // Fast linear scan avoids heap overhead for typical word-length chunks.
            loop {
                let mut best: Option<(usize, u32, u32)> = None;
                for i in 0..ids.len().saturating_sub(1) {
                    if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1]))
                        && best.is_none_or(|(_, br, _)| rank < br)
                    {
                        best = Some((i, rank, merged));
                    }
                }
                let Some((idx, _, merged)) = best else {
                    break;
                };
                ids[idx] = merged;
                ids.remove(idx + 1);
                if ids.len() < 2 {
                    break;
                }
            }
            return;
        }

        // Indexed doubly-linked list + min-heap for O(N log N) BPE on long chunks.
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as isize } else { -1 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);

        for i in 0..(n - 1) {
            if let Some(&(rank, _)) = self.merges.get(&(ids[i], ids[i + 1])) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((rank, left))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right_idx = next[left];
            if right_idx < 0 {
                continue;
            }
            let right = right_idx as usize;
            if !alive[right] {
                continue;
            }
            let Some(&(cur_rank, merged)) = self.merges.get(&(ids[left], ids[right])) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }

            ids[left] = merged;
            alive[right] = false;
            let after_right = next[right];
            next[left] = after_right;
            if after_right >= 0 {
                prev[after_right as usize] = left as isize;
            }

            if prev[left] >= 0 {
                let p = prev[left] as usize;
                if let Some(&(r_prev, _)) = self.merges.get(&(ids[p], ids[left])) {
                    heap.push(Reverse((r_prev, p)));
                }
            }
            if after_right >= 0 {
                let rr = after_right as usize;
                if let Some(&(r_next, _)) = self.merges.get(&(ids[left], ids[rr])) {
                    heap.push(Reverse((r_next, left)));
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        let mut cur: isize = 0;
        while cur >= 0 {
            let idx = cur as usize;
            if alive[idx] {
                out.push(ids[idx]);
            }
            cur = next[idx];
        }
        *ids = out;
    }
}

enum TextSegment<'a> {
    Normal(&'a str),
    Added(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChatTemplateStyle {
    ChatMl,
    Llama3,
    Mistral,
    Raw,
}

const HEX_UPPER: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F',
];

fn build_gpt2_byte_tables() -> ([char; 256], [Option<u8>; 324]) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = [None; 324];
    let mut next_extra = 256u32;

    for b in 0u16..=255 {
        let is_direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let code = if is_direct {
            b as u32
        } else {
            let cp = next_extra;
            next_extra += 1;
            cp
        };
        let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
        byte_to_char[b as usize] = ch;
        if (code as usize) < char_to_byte.len() {
            char_to_byte[code as usize] = Some(b as u8);
        }
    }
    (byte_to_char, char_to_byte)
}

fn parse_byte_fallback_token(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() == 6 && &b[0..3] == b"<0x" && b[5] == b'>' {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let left_ok = text[..start]
        .chars()
        .next_back()
        .is_none_or(|c| !c.is_alphanumeric() && c != '_');
    let right_ok = text[end..]
        .chars()
        .next()
        .is_none_or(|c| !c.is_alphanumeric() && c != '_');
    left_ok && right_ok
}

fn is_gguf_control_token(tok: &str) -> bool {
    if parse_byte_fallback_token(tok).is_some() {
        return false;
    }
    if tok.starts_with("<|") && tok.ends_with("|>") && tok.len() >= 4 {
        return true;
    }
    matches!(
        tok,
        "<s>"
            | "</s>"
            | "<unk>"
            | "<pad>"
            | "<bos>"
            | "<eos>"
            | "[INST]"
            | "[/INST]"
            | "<think>"
            | "</think>"
    )
}

fn detect_json_pretokenizer(
    root: &JsonValue,
    token_to_id: &HashMap<String, u32>,
) -> (PreTokenizerKind, bool) {
    let mut add_prefix_space = true;
    let mut detected: Option<PreTokenizerKind> = None;

    if let Some(pre) = root.get_field("pre_tokenizer")
        && !pre.is_null()
    {
        inspect_pretokenizer_node(pre, &mut detected, &mut add_prefix_space);
    }

    if let Some(norm) = root.get_field("normalizer")
        && !norm.is_null()
    {
        inspect_normalizer_node(norm, &mut detected, &mut add_prefix_space);
    }

    if let Some(kind) = detected {
        return (kind, add_prefix_space);
    }

    if token_to_id.contains_key("<0x0A>") && !token_to_id.contains_key("\u{0120}") {
        return (PreTokenizerKind::Metaspace, add_prefix_space);
    }
    if token_to_id.contains_key("<|start_header_id|>") || token_to_id.contains_key("<|im_start|>") {
        return (PreTokenizerKind::Llama3Qwen2, false);
    }
    (PreTokenizerKind::Gpt2, false)
}

fn inspect_pretokenizer_node(
    node: &JsonValue,
    detected: &mut Option<PreTokenizerKind>,
    add_prefix_space: &mut bool,
) {
    let ty = node
        .get_field("type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    match ty {
        "Sequence" => {
            if let Some(items) = node.get_field("pretokenizers").and_then(|v| v.as_array()) {
                for item in items {
                    inspect_pretokenizer_node(item, detected, add_prefix_space);
                }
            }
        }
        "Split" => {
            let regex = node
                .get_field("pattern")
                .and_then(|p| p.get_field("Regex"))
                .and_then(|r| r.as_str())
                .unwrap_or("");
            if regex.contains("{1,3}") || regex.contains("?i:") || regex.contains(r"[^\r\n\p{L}") {
                *detected = Some(PreTokenizerKind::Llama3Qwen2);
            } else if !regex.is_empty() && detected.is_none() {
                *detected = Some(PreTokenizerKind::Gpt2);
            }
        }
        "ByteLevel" => {
            if detected.is_none() {
                *detected = Some(PreTokenizerKind::Gpt2);
            }
            if let Some(aps) = node.get_field("add_prefix_space").and_then(|v| v.as_bool()) {
                *add_prefix_space = aps;
            }
        }
        "Metaspace" => {
            *detected = Some(PreTokenizerKind::Metaspace);
            if let Some(scheme) = node.get_field("prepend_scheme").and_then(|v| v.as_str()) {
                *add_prefix_space = scheme != "never";
            } else if let Some(aps) = node.get_field("add_prefix_space").and_then(|v| v.as_bool()) {
                *add_prefix_space = aps;
            }
        }
        _ => {}
    }
}

fn inspect_normalizer_node(
    node: &JsonValue,
    detected: &mut Option<PreTokenizerKind>,
    add_prefix_space: &mut bool,
) {
    let ty = node
        .get_field("type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    match ty {
        "Sequence" => {
            if let Some(items) = node.get_field("normalizers").and_then(|v| v.as_array()) {
                for item in items {
                    inspect_normalizer_node(item, detected, add_prefix_space);
                }
            }
        }
        "Prepend" => {
            if node.get_field("prepend").and_then(|v| v.as_str()) == Some("\u{2581}") {
                if detected.is_none() {
                    *detected = Some(PreTokenizerKind::Metaspace);
                }
                *add_prefix_space = true;
            }
        }
        "Replace"
            if node.get_field("content").and_then(|v| v.as_str()) == Some("\u{2581}")
                && detected.is_none() =>
        {
            *detected = Some(PreTokenizerKind::Metaspace);
        }
        _ => {}
    }
}

fn detect_gguf_pretokenizer(
    model_type: &str,
    pre_type: Option<&str>,
    token_to_id: &HashMap<String, u32>,
) -> PreTokenizerKind {
    if let Some(pre) = pre_type {
        let p = pre.to_ascii_lowercase();
        if matches!(
            p.as_str(),
            "llama3"
                | "llama-v3"
                | "llama-bpe"
                | "qwen2"
                | "qwen3"
                | "smollm"
                | "deepseek-r1-qwen"
                | "deepseek-llm"
                | "command-r"
                | "dbrx"
                | "tekken"
        ) {
            return PreTokenizerKind::Llama3Qwen2;
        }
        if matches!(
            p.as_str(),
            "gpt2" | "gpt-2" | "mpt" | "refact" | "starcoder" | "falcon" | "bloom"
        ) {
            return PreTokenizerKind::Gpt2;
        }
        if matches!(p.as_str(), "spm" | "sentencepiece" | "llama" | "mistral") {
            return PreTokenizerKind::Metaspace;
        }
    }

    let m = model_type.to_ascii_lowercase();
    if matches!(m.as_str(), "llama" | "spm" | "t5" | "mistral") {
        return PreTokenizerKind::Metaspace;
    }
    if token_to_id.contains_key("<0x0A>") && !token_to_id.contains_key("\u{0120}") {
        return PreTokenizerKind::Metaspace;
    }
    if token_to_id.contains_key("<|start_header_id|>") || token_to_id.contains_key("<|im_start|>") {
        return PreTokenizerKind::Llama3Qwen2;
    }
    PreTokenizerKind::Gpt2
}

fn detect_json_bos(
    root: &JsonValue,
    token_to_id: &HashMap<String, u32>,
    added_tokens: &[AddedToken],
) -> (Option<usize>, bool) {
    if let Some(post) = root.get_field("post_processor")
        && !post.is_null()
    {
        if let Some(bos_from_pp) = extract_template_bos(post, token_to_id) {
            return (Some(bos_from_pp), true);
        }
        if post.get_field("type").and_then(|v| v.as_str()) == Some("ByteLevel") {
            return (None, false);
        }
    }

    for cand in ["<|begin_of_text|>", "<s>", "<bos>", "<|startoftext|>"] {
        if let Some(&id) = token_to_id.get(cand) {
            let is_special = added_tokens
                .iter()
                .any(|t| t.id == id as usize && t.special);
            return (Some(id as usize), is_special || cand == "<s>");
        }
    }
    (None, false)
}

fn extract_template_bos(node: &JsonValue, token_to_id: &HashMap<String, u32>) -> Option<usize> {
    let ty = node.get_field("type").and_then(|v| v.as_str())?;
    match ty {
        "Sequence" => {
            let procs = node.get_field("processors")?.as_array()?;
            for proc_node in procs {
                if let Some(id) = extract_template_bos(proc_node, token_to_id) {
                    return Some(id);
                }
            }
            None
        }
        "TemplateProcessing" => {
            let single = node.get_field("single")?.as_array()?;
            let first = single.first()?;
            let sp = first.get_field("SpecialToken")?;
            let id_key = sp.get_field("id").and_then(|v| v.as_str())?;
            if let Some(special_map) = node.get_field("special_tokens")
                && let Some(entry) = special_map.get_field(id_key)
                && let Some(ids) = entry.get_field("ids").and_then(|v| v.as_array())
                && let Some(id) = ids.first().and_then(|v| v.as_usize())
            {
                return Some(id);
            }
            token_to_id.get(id_key).map(|&id| id as usize)
        }
        _ => None,
    }
}

fn detect_eos_and_stops(
    explicit_eos: Option<usize>,
    token_to_id: &HashMap<String, u32>,
) -> (Option<usize>, Vec<usize>) {
    let stop_candidates = [
        "<|im_end|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|endoftext|>",
        "</s>",
        "<eos>",
        "<|end_of_turn|>",
        "<|end|>",
    ];

    let eos_id = explicit_eos.or_else(|| {
        stop_candidates
            .iter()
            .find_map(|cand| token_to_id.get(*cand).map(|&id| id as usize))
    });

    let mut stops = Vec::new();
    if let Some(id) = eos_id {
        stops.push(id);
    }
    for cand in stop_candidates {
        if let Some(&id) = token_to_id.get(cand) {
            let uid = id as usize;
            if !stops.contains(&uid) {
                stops.push(uid);
            }
        }
    }
    (eos_id, stops)
}

/// Splits a normal (non-special) text segment into pre-tokenized chunks using the state machine (＾ω＾)
pub fn pre_tokenize_segment(kind: PreTokenizerKind, text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let len = next_pre_token_len(kind, &text[pos..]);
        chunks.push(&text[pos..pos + len]);
        pos += len;
    }
    chunks
}

fn pre_tokenize_metaspace(text: &str, prepend_space: bool) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut replaced = String::with_capacity(text.len() + 3);
    if prepend_space && !text.starts_with('\u{2581}') {
        replaced.push('\u{2581}');
    }
    for ch in text.chars() {
        if ch == ' ' {
            replaced.push('\u{2581}');
        } else {
            replaced.push(ch);
        }
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in replaced.char_indices() {
        if idx > start && ch == '\u{2581}' {
            chunks.push(replaced[start..idx].to_owned());
            start = idx;
        }
    }
    if start < replaced.len() {
        chunks.push(replaced[start..].to_owned());
    }
    chunks
}

fn next_pre_token_len(kind: PreTokenizerKind, s: &str) -> usize {
    let bytes = s.as_bytes();
    let Some(first_ch) = s.chars().next() else {
        return 0;
    };
    let first_len = first_ch.len_utf8();

    // 1. Case-insensitive English contractions ('s, 't, 're, 've, 'm, 'll, 'd).
    if bytes[0] == b'\'' {
        let rest = &bytes[1..];
        if rest.len() >= 2
            && (rest[..2].eq_ignore_ascii_case(b"re")
                || rest[..2].eq_ignore_ascii_case(b"ve")
                || rest[..2].eq_ignore_ascii_case(b"ll"))
        {
            return 3;
        }
        if !rest.is_empty()
            && (rest[0].eq_ignore_ascii_case(&b's')
                || rest[0].eq_ignore_ascii_case(&b't')
                || rest[0].eq_ignore_ascii_case(&b'm')
                || rest[0].eq_ignore_ascii_case(&b'd'))
        {
            return 2;
        }
    }

    // 2. Optional single leading non-letter/non-number char + 1+ Unicode letters.
    if first_ch.is_alphabetic() {
        return take_while_len(s, 0, char::is_alphabetic);
    }
    let allows_prefix = match kind {
        PreTokenizerKind::Llama3Qwen2 => {
            first_ch != '\r' && first_ch != '\n' && !first_ch.is_numeric()
        }
        PreTokenizerKind::Gpt2 | PreTokenizerKind::Metaspace => first_ch == ' ',
    };
    if allows_prefix
        && let Some(next_ch) = s[first_len..].chars().next()
        && next_ch.is_alphabetic()
    {
        return first_len + take_while_len(&s[first_len..], 0, char::is_alphabetic);
    }

    // 3. Digits: 1-3 per chunk in Llama3Qwen2, full digit run (with optional ' ') in Gpt2.
    match kind {
        PreTokenizerKind::Llama3Qwen2 => {
            if first_ch.is_numeric() {
                return take_up_to_n_len(s, 3, char::is_numeric);
            }
        }
        PreTokenizerKind::Gpt2 | PreTokenizerKind::Metaspace => {
            if first_ch.is_numeric() {
                return take_while_len(s, 0, char::is_numeric);
            }
            if first_ch == ' '
                && let Some(next_ch) = s[1..].chars().next()
                && next_ch.is_numeric()
            {
                return 1 + take_while_len(&s[1..], 0, char::is_numeric);
            }
        }
    }

    // 4. Optional single space + 1+ punctuation/symbols + optional [\r\n]*.
    let is_punct_or_sym = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let punct_start = if is_punct_or_sym(first_ch) {
        Some(0usize)
    } else if first_ch == ' ' && s[1..].chars().next().is_some_and(is_punct_or_sym) {
        Some(1usize)
    } else {
        None
    };
    if let Some(p_start) = punct_start {
        let mut end = p_start + take_while_len(&s[p_start..], 0, is_punct_or_sym);
        if kind == PreTokenizerKind::Llama3Qwen2 {
            while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
                end += 1;
            }
        }
        return end;
    }

    // 5. Newline sequences \s*[\r\n]+ and 6. Whitespace lookahead \s+(?!\S) | \s+.
    if first_ch.is_whitespace() {
        let mut ws_end = 0usize;
        let mut ws_count = 0usize;
        let mut prev_ws_end = 0usize;
        let mut last_nl_end: Option<usize> = None;

        for (idx, ch) in s.char_indices() {
            if !ch.is_whitespace() {
                break;
            }
            prev_ws_end = idx;
            ws_end = idx + ch.len_utf8();
            ws_count += 1;
            if ch == '\r' || ch == '\n' {
                last_nl_end = Some(ws_end);
            }
        }

        if kind == PreTokenizerKind::Llama3Qwen2
            && let Some(nl_end) = last_nl_end
        {
            return nl_end;
        }
        if ws_end < s.len() && ws_count > 1 {
            return prev_ws_end;
        }
        return ws_end;
    }

    first_len
}

fn take_while_len<F: Fn(char) -> bool>(s: &str, start: usize, pred: F) -> usize {
    let mut end = start;
    for (idx, ch) in s[start..].char_indices() {
        if !pred(ch) {
            return start + idx;
        }
        end = start + idx + ch.len_utf8();
    }
    end
}

fn take_up_to_n_len<F: Fn(char) -> bool>(s: &str, max_chars: usize, pred: F) -> usize {
    let mut end = 0usize;
    for (count, (idx, ch)) in s.char_indices().enumerate() {
        if count >= max_chars || !pred(ch) {
            return idx;
        }
        end = idx + ch.len_utf8();
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_byte_level_test_json() -> String {
        let (b2c, _) = build_gpt2_byte_tables();
        let mut vocab_entries = Vec::new();
        let mut id = 0usize;

        for b in 0u16..=255 {
            let ch = b2c[b as usize];
            let escaped = match ch {
                '"' => "\\\"".to_owned(),
                '\\' => "\\\\".to_owned(),
                _ => ch.to_string(),
            };
            vocab_entries.push(format!("\"{escaped}\": {id}"));
            id += 1;
        }

        // Add merged tokens used in roundtrip tests.
        let extra = [
            "he",
            "ll",
            "llo",
            "hello",
            "\u{0120}w",
            "\u{0120}wo",
            "\u{0120}wor",
            "\u{0120}worl",
            "\u{0120}world",
        ];
        for tok in extra {
            vocab_entries.push(format!("\"{tok}\": {id}"));
            id += 1;
        }
        let im_start_id = id;
        let im_end_id = id + 1;
        let bos_id = id + 2;

        format!(
            r#"{{
  "added_tokens": [
    {{"id": {im_start_id}, "content": "<|im_start|>", "special": true}},
    {{"id": {im_end_id}, "content": "<|im_end|>", "special": true}},
    {{"id": {bos_id}, "content": "<|begin_of_text|>", "special": true}}
  ],
  "pre_tokenizer": {{
    "type": "Sequence",
    "pretokenizers": [
      {{
        "type": "Split",
        "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}{{1,3}}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}
      }},
      {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}
    ]
  }},
  "post_processor": {{
    "type": "ByteLevel",
    "add_prefix_space": false
  }},
  "model": {{
    "type": "BPE",
    "vocab": {{{vocab}}},
    "merges": [
      "h e",
      "l l",
      "ll o",
      "he llo",
      "\u0120 w",
      "\u0120w o",
      "\u0120wo r",
      "\u0120wor l",
      "\u0120worl d"
    ]
  }}
}}"#,
            vocab = vocab_entries.join(", ")
        )
    }

    #[test]
    fn test_pre_tokenizer_llama3_qwen2_cases() {
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Llama3Qwen2, "I'm don't WE'LL He'S"),
            vec!["I", "'m", " don", "'t", " WE", "'LL", " He", "'S"]
        );
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Llama3Qwen2, "2026 1234567"),
            vec!["202", "6", " ", "123", "456", "7"]
        );
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Llama3Qwen2, "  hello"),
            vec![" ", " hello"]
        );
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Llama3Qwen2, "hello!\n\n  world"),
            vec!["hello", "!\n\n", " ", " world"]
        );
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Llama3Qwen2, "  \n  hello"),
            vec!["  \n", " ", " hello"]
        );
        assert_eq!(
            pre_tokenize_segment(
                PreTokenizerKind::Llama3Qwen2,
                "caf\u{00E9} \u{65E5}\u{672C}\u{8A9E}"
            ),
            vec!["caf\u{00E9}", " \u{65E5}\u{672C}\u{8A9E}"]
        );
    }

    #[test]
    fn test_pre_tokenizer_gpt2_cases() {
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Gpt2, " 2026 1234567"),
            vec![" 2026", " 1234567"]
        );
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Gpt2, "  hello"),
            vec![" ", " hello"]
        );
        assert_eq!(
            pre_tokenize_segment(PreTokenizerKind::Gpt2, "It's   fine!"),
            vec!["It", "'s", "  ", " fine", "!"]
        );
    }

    #[test]
    fn test_byte_level_bpe_encode_decode_and_added_tokens() {
        let json = build_byte_level_test_json();
        let tok = BpeTokenizer::from_json_str(&json).unwrap();
        assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::Llama3Qwen2);

        let text = "<|im_start|>hello world 2026 \u{1F680}<|im_end|>";
        let ids = tok.encode(text, false);
        assert_eq!(
            ids.first().copied(),
            tok.token_to_id.get("<|im_start|>").map(|&x| x as usize)
        );
        assert_eq!(
            ids.last().copied(),
            tok.token_to_id.get("<|im_end|>").map(|&x| x as usize)
        );
        assert_eq!(tok.decode(&ids, false), text);
        assert_eq!(tok.decode(&ids, true), "hello world 2026 \u{1F680}");
    }

    #[test]
    fn test_metaspace_byte_fallback_and_gguf() {
        let tokens = vec![
            "<unk>".to_owned(),
            "<s>".to_owned(),
            "</s>".to_owned(),
            "\u{2581}".to_owned(),
            "h".to_owned(),
            "i".to_owned(),
            "\u{2581}h".to_owned(),
            "\u{2581}hi".to_owned(),
            "<0xF0>".to_owned(),
            "<0x9F>".to_owned(),
            "<0x9A>".to_owned(),
            "<0x80>".to_owned(),
        ];
        let merges = vec!["\u{2581} h".to_owned(), "\u{2581}h i".to_owned()];
        let tok =
            BpeTokenizer::from_gguf_metadata("llama", None, tokens, merges, Some(1), Some(2), None)
                .unwrap();
        assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::Metaspace);

        let ids = tok.encode("hi \u{1F680}", true);
        assert_eq!(ids[0], 1); // BOS <s>
        assert!(ids.contains(&7)); // \u{2581}hi
        assert!(ids.contains(&8)); // <0xF0>
        assert_eq!(tok.decode(&ids, true), "hi \u{1F680}");
        assert_eq!(tok.decode(&ids, false), "<s>hi \u{1F680}");
    }

    #[test]
    fn test_stream_decoder_multibyte_utf8() {
        let mut decoder = StreamDecoder::new();
        // 4-byte emoji U+1F680 = [0xF0, 0x9F, 0x9A, 0x80], 3-byte CJK U+4E2D = [0xE4, 0xB8, 0xAD].
        assert_eq!(decoder.push_bytes(b"hi "), "hi ");
        assert_eq!(decoder.push_bytes(&[0xF0, 0x9F]), "");
        assert_eq!(decoder.push_bytes(&[0x9A]), "");
        assert_eq!(decoder.push_bytes(&[0x80, 0xE4, 0xB8]), "\u{1F680}");
        assert_eq!(decoder.push_bytes(&[0xAD, b'!']), "\u{4E2D}!");
        assert_eq!(decoder.flush(), "");
    }

    #[test]
    fn test_chat_templates() {
        let msgs = vec![
            ("system".to_owned(), "Be brief.".to_owned()),
            ("user".to_owned(), "Hi".to_owned()),
        ];

        // ChatML
        let chatml_tok = BpeTokenizer::from_gguf_metadata(
            "gpt2",
            Some("qwen2"),
            vec!["a".into(), "<|im_start|>".into(), "<|im_end|>".into()],
            vec![],
            None,
            Some(2),
            None,
        )
        .unwrap();
        let chatml = chatml_tok.apply_chat_template(&msgs, true);
        assert_eq!(
            chatml,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );

        // Llama-3
        let llama3_tok = BpeTokenizer::from_gguf_metadata(
            "gpt2",
            Some("llama3"),
            vec![
                "a".into(),
                "<|begin_of_text|>".into(),
                "<|start_header_id|>".into(),
                "<|end_header_id|>".into(),
                "<|eot_id|>".into(),
            ],
            vec![],
            Some(1),
            Some(4),
            None,
        )
        .unwrap();
        let l3 = llama3_tok.apply_chat_template(&msgs, true);
        assert!(l3.starts_with(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
        ));
        assert!(l3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

        // Mistral
        let mistral_tok = BpeTokenizer::from_gguf_metadata(
            "llama",
            None,
            vec![
                "<unk>".into(),
                "<s>".into(),
                "</s>".into(),
                "[INST]".into(),
                "[/INST]".into(),
            ],
            vec![],
            Some(1),
            Some(2),
            None,
        )
        .unwrap();
        let mis = mistral_tok.apply_chat_template(&msgs, true);
        assert_eq!(mis, "<s>[INST] Be brief.\n\nHi [/INST]");
    }

    #[test]
    fn test_compact_bytes_roundtrip() {
        let json = build_byte_level_test_json();
        let tok = BpeTokenizer::from_json_str(&json).unwrap();
        let bytes = tok.to_compact_bytes();
        let loaded = BpeTokenizer::from_compact_bytes(&bytes).unwrap();

        assert_eq!(loaded.vocab_size(), tok.vocab_size());
        assert_eq!(loaded.pre_tokenizer_kind(), tok.pre_tokenizer_kind());
        assert_eq!(loaded.bos_token_id, tok.bos_token_id);
        assert_eq!(loaded.eos_token_id, tok.eos_token_id);
        assert_eq!(loaded.stop_token_ids, tok.stop_token_ids);

        let sample = "<|im_start|>hello world!<|im_end|>";
        assert_eq!(loaded.encode(sample, false), tok.encode(sample, false));
        assert_eq!(loaded.decode(&loaded.encode(sample, false), false), sample);

        assert!(BpeTokenizer::from_compact_bytes(b"BAD!").is_err());
    }

    #[test]
    fn test_long_chunk_heap_bpe_and_array_merges() {
        let json = r#"{
  "added_tokens": [
    {"id": 10, "content": "<|im|>", "special": true},
    {"id": 11, "content": "<|im_start|>", "special": true}
  ],
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "aa": 2, "ab": 3, "aba": 4},
    "merges": [["a", "b"], ["ab", "a"], ["a", "a"]]
  }
}"#;
        let tok = BpeTokenizer::from_json_str(json).unwrap();
        assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::Gpt2);

        // Longest-match added token should pick <|im_start|> (11) over <|im|> (10).
        let ids = tok.encode("<|im_start|><|im|>", false);
        assert_eq!(ids, vec![11, 10]);

        // > 32 chars triggers BinaryHeap BPE path cleanly.
        let long_a = "a".repeat(40);
        let long_ids = tok.encode(&long_a, false);
        assert_eq!(long_ids, vec![2; 20]);
        assert_eq!(tok.decode(&long_ids, true), long_a);
    }

    #[test]
    fn test_stream_decoder_push_token_split_utf8() {
        let json = build_byte_level_test_json();
        let tok = BpeTokenizer::from_json_str(&json).unwrap();
        let rocket_ids = tok.encode("\u{1F680}", false);
        assert_eq!(rocket_ids.len(), 4);

        let mut dec = StreamDecoder::for_tokenizer(&tok);
        assert_eq!(dec.push_token(&tok, rocket_ids[0], true), "");
        assert_eq!(dec.push_token(&tok, rocket_ids[1], true), "");
        assert_eq!(dec.push_token(&tok, rocket_ids[2], true), "");
        assert_eq!(dec.push_token(&tok, rocket_ids[3], true), "\u{1F680}");
        assert_eq!(dec.flush(), "");
    }
}
