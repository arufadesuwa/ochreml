// OchreML Minimal Protobuf Wire Format Encoder & Inspector (*≧ω≦*)
// Zero external crate dependencies; powers pure-Rust ONNX ModelProto serialization.

/// Wire types defined by the Protocol Buffers binary encoding specification.
pub const WIRE_VARINT: u32 = 0;
pub const WIRE_64BIT: u32 = 1;
pub const WIRE_LEN: u32 = 2;
pub const WIRE_32BIT: u32 = 5;

/// Minimal zero-dependency Protocol Buffers binary encoder (＾▽＾).
#[derive(Default, Clone, Debug)]
pub struct ProtoWriter {
    buf: Vec<u8>,
}

impl ProtoWriter {
    /// Creates an empty protobuf byte buffer.
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Consumes the writer and returns the encoded bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Borrows the encoded byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    fn write_varint_u64(&mut self, mut v: u64) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.buf.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    #[inline]
    fn write_tag(&mut self, field_number: u32, wire_type: u32) {
        self.write_varint_u64(((field_number as u64) << 3) | (wire_type as u64));
    }

    /// Writes an `int64` / `enum` varint field.
    pub fn write_int64(&mut self, field: u32, val: i64) {
        self.write_tag(field, WIRE_VARINT);
        self.write_varint_u64(val as u64);
    }

    /// Writes an `int32` / `enum` varint field.
    pub fn write_int32(&mut self, field: u32, val: i32) {
        self.write_tag(field, WIRE_VARINT);
        self.write_varint_u64(val as i64 as u64);
    }

    /// Writes a 32-bit IEEE-754 `float` field.
    pub fn write_float(&mut self, field: u32, val: f32) {
        self.write_tag(field, WIRE_32BIT);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Writes a UTF-8 `string` field.
    pub fn write_string(&mut self, field: u32, s: &str) {
        self.write_bytes(field, s.as_bytes());
    }

    /// Writes a length-delimited `bytes` field.
    pub fn write_bytes(&mut self, field: u32, data: &[u8]) {
        self.write_tag(field, WIRE_LEN);
        self.write_varint_u64(data.len() as u64);
        self.buf.extend_from_slice(data);
    }

    /// Writes a length-delimited nested protobuf message field.
    pub fn write_message(&mut self, field: u32, msg: &ProtoWriter) {
        self.write_bytes(field, msg.as_bytes());
    }

    /// Writes a packed repeated `int64` field.
    pub fn write_packed_int64(&mut self, field: u32, vals: &[i64]) {
        if vals.is_empty() {
            return;
        }
        let mut inner = ProtoWriter::new();
        for &v in vals {
            inner.write_varint_u64(v as u64);
        }
        self.write_bytes(field, inner.as_bytes());
    }

    /// Writes a packed repeated `float` field.
    pub fn write_packed_float(&mut self, field: u32, vals: &[f32]) {
        if vals.is_empty() {
            return;
        }
        self.write_tag(field, WIRE_LEN);
        self.write_varint_u64((vals.len() * 4) as u64);
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Writes raw `f32` tensor data as little-endian `raw_data` bytes.
    pub fn write_f32_raw_bytes(&mut self, field: u32, vals: &[f32]) {
        self.write_tag(field, WIRE_LEN);
        self.write_varint_u64((vals.len() * 4) as u64);
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Writes raw `i64` tensor data as little-endian `raw_data` bytes.
    pub fn write_i64_raw_bytes(&mut self, field: u32, vals: &[i64]) {
        self.write_tag(field, WIRE_LEN);
        self.write_varint_u64((vals.len() * 8) as u64);
        for &v in vals {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Decoded wire-level field entry for structural validation of protobuf payloads.
#[derive(Debug, Clone)]
pub enum WireValue<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// Parses all top-level wire fields of a protobuf message, rejecting truncated/corrupt input.
pub fn parse_wire_fields(data: &[u8]) -> Result<Vec<(u32, WireValue<'_>)>, String> {
    let mut fields = Vec::new();
    let mut pos = 0usize;
    let read_varint = |p: &mut usize| -> Result<u64, String> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            if *p >= data.len() {
                return Err("Unexpected EOF while reading protobuf varint".to_string());
            }
            let b = data[*p];
            *p += 1;
            if shift >= 64 {
                return Err("Protobuf varint overflow".to_string());
            }
            out |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    };

    while pos < data.len() {
        let tag = read_varint(&mut pos)?;
        let field_num = (tag >> 3) as u32;
        let wire_type = (tag & 0x07) as u32;
        if field_num == 0 {
            return Err("Invalid protobuf field number 0".to_string());
        }
        let val = match wire_type {
            WIRE_VARINT => WireValue::Varint(read_varint(&mut pos)?),
            WIRE_64BIT => {
                if pos + 8 > data.len() {
                    return Err("Unexpected EOF in fixed64".to_string());
                }
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&data[pos..pos + 8]);
                pos += 8;
                WireValue::Fixed64(u64::from_le_bytes(arr))
            }
            WIRE_LEN => {
                let len = read_varint(&mut pos)? as usize;
                if pos + len > data.len() {
                    return Err("Unexpected EOF in length-delimited field".to_string());
                }
                let slice = &data[pos..pos + len];
                pos += len;
                WireValue::Bytes(slice)
            }
            WIRE_32BIT => {
                if pos + 4 > data.len() {
                    return Err("Unexpected EOF in fixed32".to_string());
                }
                let mut arr = [0u8; 4];
                arr.copy_from_slice(&data[pos..pos + 4]);
                pos += 4;
                WireValue::Fixed32(u32::from_le_bytes(arr))
            }
            other => return Err(format!("Unsupported protobuf wire type {other}")),
        };
        fields.push((field_num, val));
    }
    Ok(fields)
}
