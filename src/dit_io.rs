// OchreML Binary Serialization Helpers for .dit Persistence (*≧ω≦*)
// Shared cursor reader/writer for DIT\x01 model and preprocessor formats.

use crate::error::{OchreError, OchreResult};
use crate::matrix::Matrix;

pub const DIT_MAGIC: &[u8; 4] = b"DIT\x01";

pub fn validate_dit_path(path: &str) -> OchreResult<()> {
    if !path.trim().to_lowercase().ends_with(".dit") {
        return Err(OchreError::InvalidModelExtension(path.to_string()));
    }
    Ok(())
}

pub fn write_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

pub fn write_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn write_bool(buf: &mut Vec<u8>, v: bool) {
    buf.push(u8::from(v));
}

pub fn write_usize(buf: &mut Vec<u8>, v: usize) {
    buf.extend_from_slice(&(v as u64).to_le_bytes());
}

pub fn write_i64(buf: &mut Vec<u8>, v: i64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn write_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    write_usize(buf, bytes.len());
    buf.extend_from_slice(bytes);
}

pub fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_usize(buf, s.len());
    buf.extend_from_slice(s.as_bytes());
}

pub fn write_opt_str(buf: &mut Vec<u8>, s: &Option<String>) {
    match s {
        Some(val) => {
            write_u8(buf, 1);
            write_str(buf, val);
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_opt_usize(buf: &mut Vec<u8>, v: Option<usize>) {
    match v {
        Some(val) => {
            write_u8(buf, 1);
            write_usize(buf, val);
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_opt_u64(buf: &mut Vec<u8>, v: Option<u64>) {
    match v {
        Some(val) => {
            write_u8(buf, 1);
            buf.extend_from_slice(&val.to_le_bytes());
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_opt_f64(buf: &mut Vec<u8>, v: Option<f64>) {
    match v {
        Some(val) => {
            write_u8(buf, 1);
            write_f64(buf, val);
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_f32_vec(buf: &mut Vec<u8>, v: &[f32]) {
    write_usize(buf, v.len());
    for &x in v {
        write_f32(buf, x);
    }
}

pub fn write_u16_vec(buf: &mut Vec<u8>, v: &[u16]) {
    write_usize(buf, v.len());
    for &x in v {
        write_u16(buf, x);
    }
}

pub fn write_f64_vec(buf: &mut Vec<u8>, v: &[f64]) {
    write_usize(buf, v.len());
    for &x in v {
        write_f64(buf, x);
    }
}

pub fn write_usize_vec(buf: &mut Vec<u8>, v: &[usize]) {
    write_usize(buf, v.len());
    for &x in v {
        write_usize(buf, x);
    }
}

pub fn write_opt_f64_vec(buf: &mut Vec<u8>, v: &Option<Vec<f64>>) {
    match v {
        Some(vec) => {
            write_u8(buf, 1);
            write_f64_vec(buf, vec);
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_opt_usize_vec(buf: &mut Vec<u8>, v: &Option<Vec<usize>>) {
    match v {
        Some(vec) => {
            write_u8(buf, 1);
            write_usize_vec(buf, vec);
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_str_vec(buf: &mut Vec<u8>, v: &[String]) {
    write_usize(buf, v.len());
    for s in v {
        write_str(buf, s);
    }
}

pub fn write_matrix(buf: &mut Vec<u8>, mat: &Matrix) {
    write_usize(buf, mat.rows);
    write_usize(buf, mat.cols);
    write_f64_vec(buf, &mat.data);
}

pub fn write_opt_matrix(buf: &mut Vec<u8>, m: &Option<Matrix>) {
    match m {
        Some(mat) => {
            write_u8(buf, 1);
            write_matrix(buf, mat);
        }
        None => write_u8(buf, 0),
    }
}

pub fn write_header(tag: u8) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(DIT_MAGIC);
    write_u8(&mut buf, tag);
    buf
}

pub struct ByteReader<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> ByteReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn read_exact(&mut self, len: usize) -> OchreResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(OchreError::CorruptedDitFile)?;
        if end > self.data.len() {
            return Err(OchreError::CorruptedDitFile);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> OchreResult<u8> {
        Ok(self.read_exact(1)?[0])
    }

    pub fn read_u16(&mut self) -> OchreResult<u16> {
        let b = self.read_exact(2)?;
        let mut arr = [0u8; 2];
        arr.copy_from_slice(b);
        Ok(u16::from_le_bytes(arr))
    }

    pub fn read_bool(&mut self) -> OchreResult<bool> {
        Ok(self.read_u8()? != 0)
    }

    pub fn read_usize(&mut self) -> OchreResult<usize> {
        let b = self.read_exact(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(b);
        Ok(u64::from_le_bytes(arr) as usize)
    }

    pub fn read_i64(&mut self) -> OchreResult<i64> {
        let b = self.read_exact(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(b);
        Ok(i64::from_le_bytes(arr))
    }

    pub fn read_f32(&mut self) -> OchreResult<f32> {
        let b = self.read_exact(4)?;
        let mut arr = [0u8; 4];
        arr.copy_from_slice(b);
        Ok(f32::from_le_bytes(arr))
    }

    pub fn read_f64(&mut self) -> OchreResult<f64> {
        let b = self.read_exact(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(b);
        Ok(f64::from_le_bytes(arr))
    }

    pub fn read_bytes(&mut self) -> OchreResult<Vec<u8>> {
        let len = self.read_usize()?;
        Ok(self.read_exact(len)?.to_vec())
    }

    pub fn read_str(&mut self) -> OchreResult<String> {
        let len = self.read_usize()?;
        let b = self.read_exact(len)?;
        String::from_utf8(b.to_vec()).map_err(|_| OchreError::InvalidUtf8InDit)
    }

    pub fn read_opt_str(&mut self) -> OchreResult<Option<String>> {
        if self.read_bool()? {
            Ok(Some(self.read_str()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_opt_usize(&mut self) -> OchreResult<Option<usize>> {
        if self.read_bool()? {
            Ok(Some(self.read_usize()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_opt_u64(&mut self) -> OchreResult<Option<u64>> {
        if self.read_bool()? {
            let b = self.read_exact(8)?;
            let mut arr = [0u8; 8];
            arr.copy_from_slice(b);
            Ok(Some(u64::from_le_bytes(arr)))
        } else {
            Ok(None)
        }
    }

    pub fn read_opt_f64(&mut self) -> OchreResult<Option<f64>> {
        if self.read_bool()? {
            Ok(Some(self.read_f64()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_f32_vec(&mut self) -> OchreResult<Vec<f32>> {
        let len = self.read_usize()?;
        let byte_len = len.checked_mul(4).ok_or(OchreError::CorruptedDitFile)?;
        let bytes = self.read_exact(byte_len)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        let mut vec = Vec::with_capacity(len);
        for &chunk in chunks {
            vec.push(f32::from_le_bytes(chunk));
        }
        Ok(vec)
    }

    pub fn read_u16_vec(&mut self) -> OchreResult<Vec<u16>> {
        let len = self.read_usize()?;
        let byte_len = len.checked_mul(2).ok_or(OchreError::CorruptedDitFile)?;
        let bytes = self.read_exact(byte_len)?;
        let (chunks, _) = bytes.as_chunks::<2>();
        let mut vec = Vec::with_capacity(len);
        for &chunk in chunks {
            vec.push(u16::from_le_bytes(chunk));
        }
        Ok(vec)
    }

    pub fn read_f64_vec(&mut self) -> OchreResult<Vec<f64>> {
        let len = self.read_usize()?;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            vec.push(self.read_f64()?);
        }
        Ok(vec)
    }

    pub fn read_usize_vec(&mut self) -> OchreResult<Vec<usize>> {
        let len = self.read_usize()?;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            vec.push(self.read_usize()?);
        }
        Ok(vec)
    }

    pub fn read_opt_f64_vec(&mut self) -> OchreResult<Option<Vec<f64>>> {
        if self.read_bool()? {
            Ok(Some(self.read_f64_vec()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_opt_usize_vec(&mut self) -> OchreResult<Option<Vec<usize>>> {
        if self.read_bool()? {
            Ok(Some(self.read_usize_vec()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_str_vec(&mut self) -> OchreResult<Vec<String>> {
        let len = self.read_usize()?;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            vec.push(self.read_str()?);
        }
        Ok(vec)
    }

    pub fn read_matrix(&mut self) -> OchreResult<Matrix> {
        let rows = self.read_usize()?;
        let cols = self.read_usize()?;
        let data = self.read_f64_vec()?;
        Matrix::from_vec(rows, cols, data)
    }

    pub fn read_opt_matrix(&mut self) -> OchreResult<Option<Matrix>> {
        if self.read_bool()? {
            Ok(Some(self.read_matrix()?))
        } else {
            Ok(None)
        }
    }
}

pub fn check_magic_and_tag(reader: &mut ByteReader<'_>, expected_tag: u8) -> OchreResult<()> {
    let magic = reader.read_exact(4)?;
    if magic != DIT_MAGIC {
        return Err(OchreError::InvalidDitHeader);
    }
    let tag = reader.read_u8()?;
    if tag != expected_tag {
        return Err(OchreError::DitTagMismatch {
            expected: expected_tag,
            actual: tag,
        });
    }
    Ok(())
}

const STREAM_BUF_BYTES: usize = 1024 * 1024;
const STREAM_CHUNK_ALLOC_CAP: usize = 16 * 1024 * 1024;

fn map_write_err(err: std::io::Error) -> OchreError {
    OchreError::General(format!("Failed to write .dit stream: {err} (´；ω；`)"))
}

fn map_read_err(err: std::io::Error) -> OchreError {
    if err.kind() == std::io::ErrorKind::UnexpectedEof {
        OchreError::CorruptedDitFile
    } else {
        OchreError::General(format!("Failed to read .dit stream: {err} (´；ω；`)"))
    }
}

/// Buffered streaming writer for `DIT\x01` model persistence without full-model memory copies (*≧ω≦*).
pub struct StreamWriter<W: std::io::Write> {
    writer: std::io::BufWriter<W>,
}

impl StreamWriter<std::fs::File> {
    /// Creates a `.dit` file at `path` wrapped in a 1 MiB `BufWriter`.
    pub fn from_file_create(path: &str) -> OchreResult<StreamWriter<std::fs::File>> {
        validate_dit_path(path)?;
        let file = std::fs::File::create(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to create .dit file '{path}': {err} (´；ω；`)"
            ))
        })?;
        Ok(Self::new(file))
    }
}

impl<W: std::io::Write> StreamWriter<W> {
    /// Wraps any `std::io::Write` sink in a 1 MiB `BufWriter`.
    pub fn new(writer: W) -> Self {
        Self {
            writer: std::io::BufWriter::with_capacity(STREAM_BUF_BYTES, writer),
        }
    }

    /// Writes the 4-byte `DIT\x01` magic header followed by the model type `tag`.
    pub fn write_header(&mut self, tag: u8) -> OchreResult<()> {
        use std::io::Write;
        self.writer.write_all(DIT_MAGIC).map_err(map_write_err)?;
        self.write_u8(tag)
    }

    /// Writes a single `u8`.
    pub fn write_u8(&mut self, v: u8) -> OchreResult<()> {
        use std::io::Write;
        self.writer.write_all(&[v]).map_err(map_write_err)
    }

    /// Writes a little-endian `u16`.
    pub fn write_u16(&mut self, v: u16) -> OchreResult<()> {
        use std::io::Write;
        self.writer
            .write_all(&v.to_le_bytes())
            .map_err(map_write_err)
    }

    /// Writes a boolean encoded as `0u8` or `1u8`.
    pub fn write_bool(&mut self, v: bool) -> OchreResult<()> {
        self.write_u8(u8::from(v))
    }

    /// Writes a `usize` as a little-endian `u64` for cross-platform parity.
    pub fn write_usize(&mut self, v: usize) -> OchreResult<()> {
        use std::io::Write;
        self.writer
            .write_all(&(v as u64).to_le_bytes())
            .map_err(map_write_err)
    }

    /// Writes a little-endian `f32`.
    pub fn write_f32(&mut self, v: f32) -> OchreResult<()> {
        use std::io::Write;
        self.writer
            .write_all(&v.to_le_bytes())
            .map_err(map_write_err)
    }

    /// Writes a length-prefixed byte slice.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> OchreResult<()> {
        self.write_usize(bytes.len())?;
        self.write_raw_bytes(bytes)
    }

    /// Writes a length-prefixed UTF-8 string.
    pub fn write_str(&mut self, s: &str) -> OchreResult<()> {
        self.write_bytes(s.as_bytes())
    }

    /// Writes a length-prefixed `&[f32]` slice in little-endian order.
    pub fn write_f32_slice(&mut self, v: &[f32]) -> OchreResult<()> {
        use std::io::Write;
        self.write_usize(v.len())?;
        let mut chunk = [0u8; 4096];
        for floats in v.chunks(1024) {
            let mut byte_len = 0;
            for &x in floats {
                chunk[byte_len..byte_len + 4].copy_from_slice(&x.to_le_bytes());
                byte_len += 4;
            }
            self.writer
                .write_all(&chunk[..byte_len])
                .map_err(map_write_err)?;
        }
        Ok(())
    }

    /// Writes raw bytes directly without a length prefix.
    pub fn write_raw_bytes(&mut self, bytes: &[u8]) -> OchreResult<()> {
        use std::io::Write;
        self.writer.write_all(bytes).map_err(map_write_err)
    }

    /// Flushes all buffered bytes to the underlying writer.
    pub fn flush(&mut self) -> OchreResult<()> {
        use std::io::Write;
        self.writer.flush().map_err(map_write_err)
    }

    /// Flushes and returns the underlying writer.
    pub fn into_inner(self) -> OchreResult<W> {
        self.writer
            .into_inner()
            .map_err(|err| map_write_err(err.into_error()))
    }
}

/// Buffered streaming reader for `DIT\x01` model persistence (*≧ω≦*).
pub struct StreamReader<R: std::io::Read> {
    reader: std::io::BufReader<R>,
}

impl StreamReader<std::fs::File> {
    /// Opens an existing `.dit` file at `path` wrapped in a 1 MiB `BufReader`.
    pub fn from_file_open(path: &str) -> OchreResult<StreamReader<std::fs::File>> {
        validate_dit_path(path)?;
        let file = std::fs::File::open(path).map_err(|err| {
            OchreError::General(format!(
                "Failed to open .dit file '{path}': {err} (´；ω；`)"
            ))
        })?;
        Ok(Self::new(file))
    }
}

impl<R: std::io::Read> StreamReader<R> {
    /// Wraps any `std::io::Read` source in a 1 MiB `BufReader`.
    pub fn new(reader: R) -> Self {
        Self {
            reader: std::io::BufReader::with_capacity(STREAM_BUF_BYTES, reader),
        }
    }

    /// Reads and validates the `DIT\x01` magic header, returning the model type `tag`.
    pub fn read_magic_and_tag(&mut self) -> OchreResult<u8> {
        use std::io::Read;
        let mut magic = [0u8; 4];
        self.reader
            .read_exact(&mut magic)
            .map_err(|_| OchreError::InvalidDitHeader)?;
        if &magic != DIT_MAGIC {
            return Err(OchreError::InvalidDitHeader);
        }
        self.read_u8()
    }

    /// Validates the `DIT\x01` magic header and checks that the tag matches `expected`.
    pub fn check_magic_and_tag(&mut self, expected: u8) -> OchreResult<()> {
        let actual = self.read_magic_and_tag()?;
        if actual != expected {
            return Err(OchreError::DitTagMismatch { expected, actual });
        }
        Ok(())
    }

    /// Reads a single `u8`.
    pub fn read_u8(&mut self) -> OchreResult<u8> {
        use std::io::Read;
        let mut b = [0u8; 1];
        self.reader.read_exact(&mut b).map_err(map_read_err)?;
        Ok(b[0])
    }

    /// Reads a little-endian `u16`.
    pub fn read_u16(&mut self) -> OchreResult<u16> {
        use std::io::Read;
        let mut b = [0u8; 2];
        self.reader.read_exact(&mut b).map_err(map_read_err)?;
        Ok(u16::from_le_bytes(b))
    }

    /// Reads a boolean encoded as `u8 != 0`.
    pub fn read_bool(&mut self) -> OchreResult<bool> {
        Ok(self.read_u8()? != 0)
    }

    /// Reads a little-endian `u64` and converts it to `usize`.
    pub fn read_usize(&mut self) -> OchreResult<usize> {
        use std::io::Read;
        let mut b = [0u8; 8];
        self.reader.read_exact(&mut b).map_err(map_read_err)?;
        let val = u64::from_le_bytes(b);
        usize::try_from(val).map_err(|_| OchreError::CorruptedDitFile)
    }

    /// Reads a little-endian `f32`.
    pub fn read_f32(&mut self) -> OchreResult<f32> {
        use std::io::Read;
        let mut b = [0u8; 4];
        self.reader.read_exact(&mut b).map_err(map_read_err)?;
        Ok(f32::from_le_bytes(b))
    }

    /// Reads a length-prefixed byte vector.
    pub fn read_bytes(&mut self) -> OchreResult<Vec<u8>> {
        let len = self.read_usize()?;
        self.read_exact_vec(len)
    }

    /// Reads a length-prefixed UTF-8 string.
    pub fn read_str(&mut self) -> OchreResult<String> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes).map_err(|_| OchreError::InvalidUtf8InDit)
    }

    /// Reads a length-prefixed `Vec<f32>`.
    pub fn read_f32_vec(&mut self) -> OchreResult<Vec<f32>> {
        let len = self.read_usize()?;
        let byte_len = len.checked_mul(4).ok_or(OchreError::CorruptedDitFile)?;
        let bytes = self.read_exact_vec(byte_len)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        let mut vec = Vec::with_capacity(len);
        for &chunk in chunks {
            vec.push(f32::from_le_bytes(chunk));
        }
        Ok(vec)
    }

    /// Reads exactly `len` raw bytes into a `Vec<u8>`.
    pub fn read_exact_vec(&mut self, len: usize) -> OchreResult<Vec<u8>> {
        use std::io::Read;
        if len <= STREAM_CHUNK_ALLOC_CAP {
            let mut buf = vec![0u8; len];
            self.reader.read_exact(&mut buf).map_err(map_read_err)?;
            return Ok(buf);
        }
        // Guard against OOM on corrupted huge length headers by streaming in bounded chunks.
        let mut buf = Vec::with_capacity(STREAM_BUF_BYTES);
        let mut remaining = len;
        let mut scratch = vec![0u8; STREAM_BUF_BYTES];
        while remaining > 0 {
            let to_read = remaining.min(scratch.len());
            self.reader
                .read_exact(&mut scratch[..to_read])
                .map_err(map_read_err)?;
            buf.extend_from_slice(&scratch[..to_read]);
            remaining -= to_read;
        }
        Ok(buf)
    }
}

/// Trailing magic bytes for self-delimiting OchreML feature names metadata (`OMFN`) (＾ω＾).
/// Layout at EOF: `[original_payload][utf8_json_array][u32_le json_len][b"OMFN"]`.
pub const OMFN_MAGIC: &[u8; 4] = b"OMFN";

fn encode_json_str_array(names: &[String]) -> Vec<u8> {
    let mut out = String::from("[");
    for (idx, s) in names.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }
    out.push(']');
    out.into_bytes()
}

fn decode_json_str_array(raw: &str) -> Option<Vec<String>> {
    let bytes = raw.as_bytes();
    let mut i = 0;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    skip_ws(&mut i);
    if i >= bytes.len() || bytes[i] != b'[' {
        return None;
    }
    i += 1;
    let mut result = Vec::new();
    skip_ws(&mut i);
    if i < bytes.len() && bytes[i] == b']' {
        return Some(result);
    }
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b'"' {
            return None;
        }
        i += 1;
        let mut s = String::new();
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                i += 1;
                break;
            }
            if b == b'\\' {
                i += 1;
                if i >= bytes.len() {
                    return None;
                }
                match bytes[i] {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        if i + 4 >= bytes.len() {
                            return None;
                        }
                        let hex = std::str::from_utf8(&bytes[i + 1..i + 5]).ok()?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        s.push(char::from_u32(code)?);
                        i += 4;
                    }
                    _ => return None,
                }
                i += 1;
            } else {
                let ch = raw[i..].chars().next()?;
                s.push(ch);
                i += ch.len_utf8();
            }
        }
        result.push(s);
        skip_ws(&mut i);
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
        } else if bytes[i] == b']' {
            i += 1;
            skip_ws(&mut i);
            if i == bytes.len() {
                return Some(result);
            }
            return None;
        } else {
            return None;
        }
    }
}

/// Appends a self-delimiting `OMFN` feature-name trailer to a `.dit` payload (＾▽＾).
pub fn append_omfn_trailer(payload: &[u8], feature_names: &[String]) -> Vec<u8> {
    let (clean_payload, _) = strip_omfn_trailer(payload);
    let json_bytes = encode_json_str_array(feature_names);
    let mut out = Vec::with_capacity(clean_payload.len() + json_bytes.len() + 8);
    out.extend_from_slice(clean_payload);
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(OMFN_MAGIC);
    out
}

/// Strips a self-delimiting `OMFN` trailer from `.dit` bytes before passing to `from_bytes` (*≧ω≦*).
/// Always returns `(clean_payload, Option<feature_names>)`.
pub fn strip_omfn_trailer(bytes: &[u8]) -> (&[u8], Option<Vec<String>>) {
    if bytes.len() < 8 || &bytes[bytes.len() - 4..] != OMFN_MAGIC {
        return (bytes, None);
    }
    let len_offset = bytes.len() - 8;
    let mut len_arr = [0u8; 4];
    len_arr.copy_from_slice(&bytes[len_offset..len_offset + 4]);
    let json_len = u32::from_le_bytes(len_arr) as usize;
    if json_len > len_offset {
        return (bytes, None);
    }
    let json_start = len_offset - json_len;
    let Ok(json_str) = std::str::from_utf8(&bytes[json_start..len_offset]) else {
        return (bytes, None);
    };
    match decode_json_str_array(json_str) {
        Some(names) => (&bytes[..json_start], Some(names)),
        None => (bytes, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dit_io_f32_and_u16_roundtrip() {
        let mut buf = write_header(100);
        write_f32(&mut buf, -3.25);
        write_f32_vec(&mut buf, &[0.0, 1.5, -2.75, 42.125]);
        write_u16_vec(&mut buf, &[0x3c00, 0x3f80, 0xffff]);

        let mut r = ByteReader::new(&buf);
        check_magic_and_tag(&mut r, 100).unwrap();
        assert!((r.read_f32().unwrap() + 3.25).abs() < 1e-6);
        assert_eq!(r.read_f32_vec().unwrap(), vec![0.0, 1.5, -2.75, 42.125]);
        assert_eq!(r.read_u16_vec().unwrap(), vec![0x3c00, 0x3f80, 0xffff]);
    }

    #[test]
    fn test_stream_writer_reader_roundtrip_memory_and_cross_compat() {
        let mut writer = StreamWriter::new(Vec::new());
        writer.write_header(103).unwrap();
        writer.write_u8(7).unwrap();
        writer.write_u16(0xABCD).unwrap();
        writer.write_bool(true).unwrap();
        writer.write_bool(false).unwrap();
        writer.write_usize(123_456).unwrap();
        writer.write_f32(-9.125).unwrap();
        writer.write_bytes(&[1, 2, 3, 4, 5]).unwrap();
        writer.write_str("ochreml-quant-stream").unwrap();
        let floats: Vec<f32> = (0..1500).map(|i| (i as f32) * 0.25 - 100.0).collect();
        writer.write_f32_slice(&floats).unwrap();
        writer.write_raw_bytes(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        writer.flush().unwrap();
        let buf = writer.into_inner().unwrap();

        // Read back with StreamReader
        let mut reader = StreamReader::new(buf.as_slice());
        assert_eq!(reader.read_magic_and_tag().unwrap(), 103);
        assert_eq!(reader.read_u8().unwrap(), 7);
        assert_eq!(reader.read_u16().unwrap(), 0xABCD);
        assert!(reader.read_bool().unwrap());
        assert!(!reader.read_bool().unwrap());
        assert_eq!(reader.read_usize().unwrap(), 123_456);
        assert!((reader.read_f32().unwrap() + 9.125).abs() < 1e-6);
        assert_eq!(reader.read_bytes().unwrap(), vec![1, 2, 3, 4, 5]);
        assert_eq!(reader.read_str().unwrap(), "ochreml-quant-stream");
        assert_eq!(reader.read_f32_vec().unwrap(), floats);
        assert_eq!(
            reader.read_exact_vec(4).unwrap(),
            vec![0xDE, 0xAD, 0xBE, 0xEF]
        );

        // Cross-compat: ByteReader reading StreamWriter output
        let mut br = ByteReader::new(&buf);
        check_magic_and_tag(&mut br, 103).unwrap();
        assert_eq!(br.read_u8().unwrap(), 7);
        assert_eq!(br.read_u16().unwrap(), 0xABCD);
        assert!(br.read_bool().unwrap());
        assert!(!br.read_bool().unwrap());
        assert_eq!(br.read_usize().unwrap(), 123_456);
        assert!((br.read_f32().unwrap() + 9.125).abs() < 1e-6);
        assert_eq!(br.read_bytes().unwrap(), vec![1, 2, 3, 4, 5]);
        assert_eq!(br.read_str().unwrap(), "ochreml-quant-stream");
        assert_eq!(br.read_f32_vec().unwrap(), floats);
        assert_eq!(br.read_exact(4).unwrap(), &[0xDE, 0xAD, 0xBE, 0xEF]);
    }

    #[test]
    fn test_stream_writer_reader_file_roundtrip_and_errors() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "ochreml_stream_test_{}_{}.dit",
            std::process::id(),
            0x5A5Au32
        ));
        let path_str = path.to_string_lossy().to_string();

        {
            let mut w = StreamWriter::from_file_create(&path_str).unwrap();
            w.write_header(103).unwrap();
            w.write_str("file-payload").unwrap();
            w.write_f32_slice(&[1.0, -2.0, 3.5]).unwrap();
            w.flush().unwrap();
        }

        {
            let mut r = StreamReader::from_file_open(&path_str).unwrap();
            r.check_magic_and_tag(103).unwrap();
            assert_eq!(r.read_str().unwrap(), "file-payload");
            assert_eq!(r.read_f32_vec().unwrap(), vec![1.0, -2.0, 3.5]);
            assert!(matches!(r.read_u8(), Err(OchreError::CorruptedDitFile)));
        }

        // Tag mismatch and invalid header checks
        let file_bytes = std::fs::read(&path_str).unwrap();
        let mut bad_tag_reader = StreamReader::new(file_bytes.as_slice());
        assert!(matches!(
            bad_tag_reader.check_magic_and_tag(99),
            Err(OchreError::DitTagMismatch {
                expected: 99,
                actual: 103
            })
        ));
        let mut bad_magic = StreamReader::new(b"BAD\x01\x01".as_slice());
        assert!(matches!(
            bad_magic.read_magic_and_tag(),
            Err(OchreError::InvalidDitHeader)
        ));

        // Non-.dit extension rejected
        assert!(matches!(
            StreamWriter::from_file_create("/tmp/not_a_model.bin"),
            Err(OchreError::InvalidModelExtension(_))
        ));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_omfn_trailer_append_and_strip_roundtrip() {
        let base = b"DIT\x01\x01payload-bytes-123";
        let names = vec![
            "age".to_string(),
            "income \"usd\"".to_string(),
            "city\\code".to_string(),
        ];
        let wrapped = append_omfn_trailer(base, &names);
        let (stripped, parsed) = strip_omfn_trailer(&wrapped);
        assert_eq!(stripped, base);
        assert_eq!(parsed, Some(names));

        // Legacy payload without trailer passes through unchanged
        let (legacy_stripped, legacy_names) = strip_omfn_trailer(base);
        assert_eq!(legacy_stripped, base);
        assert_eq!(legacy_names, None);
    }
}
