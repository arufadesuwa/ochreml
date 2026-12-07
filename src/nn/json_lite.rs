// OchreML Lightweight RFC 8259 JSON Parser (*≧ω≦*)
// Pure-Rust zero-dependency JSON parser for tokenizer.json and HuggingFace config.json.

use std::collections::HashMap;

use crate::error::{OchreError, OchreResult};

const MAX_JSON_DEPTH: usize = 512;

/// Dynamically typed JSON value adhering to RFC 8259 (＾ω＾)
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(HashMap<String, JsonValue>),
}

impl JsonValue {
    /// Returns `true` if the value is `JsonValue::Null`.
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }

    /// Returns the underlying object map if this value is `JsonValue::Object`.
    #[inline]
    pub fn as_object(&self) -> Option<&HashMap<String, JsonValue>> {
        match self {
            JsonValue::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Returns the underlying slice if this value is `JsonValue::Array`.
    #[inline]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr),
            _ => None,
        }
    }

    /// Returns the underlying string slice if this value is `JsonValue::Str`.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns an `i64` if this value is `JsonValue::Int`.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns a non-negative `u64` if this value is a non-negative `JsonValue::Int`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    /// Returns a `usize` if this value is a non-negative `JsonValue::Int` fitting in `usize`.
    #[inline]
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            JsonValue::Int(n) if *n >= 0 => usize::try_from(*n).ok(),
            _ => None,
        }
    }

    /// Returns an `f64` if this value is `JsonValue::Float` or `JsonValue::Int`.
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Float(f) => Some(*f),
            JsonValue::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    /// Returns a `bool` if this value is `JsonValue::Bool`.
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Looks up `key` if this value is `JsonValue::Object`.
    #[inline]
    pub fn get_field(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|map| map.get(key))
    }
}

/// Parses an RFC 8259 JSON string into a [`JsonValue`] tree (*≧ω≦*)
pub fn parse_json(input: &str) -> OchreResult<JsonValue> {
    let mut parser = JsonParser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(parser.err("Unexpected trailing characters after JSON root value"));
    }
    Ok(value)
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn err(&self, msg: &str) -> OchreError {
        OchreError::InvalidParameter(format!("JSON parse error at byte {}: {msg}", self.pos))
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> OchreResult<JsonValue> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.err("Unexpected end of JSON input"));
        };
        match b {
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(&format!("Unexpected byte '{}'", b as char))),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> OchreResult<()> {
        let end = self.pos + lit.len();
        if end > self.bytes.len() || &self.bytes[self.pos..end] != lit {
            return Err(self.err("Invalid JSON literal"));
        }
        self.pos = end;
        Ok(())
    }

    fn parse_string(&mut self) -> OchreResult<String> {
        if self.peek() != Some(b'"') {
            return Err(self.err("Expected '\"'"));
        }
        self.pos += 1;
        let mut chunk_start = self.pos;
        let mut out: Option<String> = None;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let tail = &self.src[chunk_start..self.pos];
                self.pos += 1;
                return match out {
                    Some(mut s) => {
                        s.push_str(tail);
                        Ok(s)
                    }
                    None => Ok(tail.to_owned()),
                };
            }
            if b < 0x20 {
                return Err(self.err("Unescaped control character in JSON string"));
            }
            if b == b'\\' {
                let buf = out.get_or_insert_with(String::new);
                buf.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                self.parse_escape(buf)?;
                chunk_start = self.pos;
                continue;
            }
            self.pos += 1;
        }
        Err(self.err("Unterminated JSON string"))
    }

    fn parse_escape(&mut self, out: &mut String) -> OchreResult<()> {
        let Some(esc) = self.peek() else {
            return Err(self.err("Unterminated escape sequence in JSON string"));
        };
        self.pos += 1;
        match esc {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{0008}'),
            b'f' => out.push('\u{000C}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let code = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    // High UTF-16 surrogate must be followed immediately by a low surrogate \uXXXX.
                    if self.pos + 2 > self.bytes.len()
                        || self.bytes[self.pos] != b'\\'
                        || self.bytes[self.pos + 1] != b'u'
                    {
                        return Err(self.err("Unpaired high UTF-16 surrogate in JSON string"));
                    }
                    self.pos += 2;
                    let low = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(self.err("Invalid low UTF-16 surrogate in JSON string"));
                    }
                    let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                    let ch = char::from_u32(cp)
                        .ok_or_else(|| self.err("Invalid Unicode surrogate pair code point"))?;
                    out.push(ch);
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    return Err(self.err("Unpaired low UTF-16 surrogate in JSON string"));
                } else {
                    let ch = char::from_u32(code as u32)
                        .ok_or_else(|| self.err("Invalid Unicode code point"))?;
                    out.push(ch);
                }
            }
            _ => return Err(self.err("Invalid escape character in JSON string")),
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> OchreResult<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("Truncated \\uXXXX escape in JSON string"));
        }
        let mut val: u16 = 0;
        for i in 0..4 {
            let b = self.bytes[self.pos + i];
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(self.err("Invalid hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | (digit as u16);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> OchreResult<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("Leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("Invalid JSON number")),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("Expected digit after decimal point in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("Expected digit in exponent of JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = &self.src[start..self.pos];
        if !is_float && let Ok(n) = slice.parse::<i64>() {
            return Ok(JsonValue::Int(n));
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| self.err("Failed to parse JSON number"))?;
        if !f.is_finite() {
            return Err(self.err("JSON number overflows finite f64 range"));
        }
        Ok(JsonValue::Float(f))
    }

    fn parse_array(&mut self) -> OchreResult<JsonValue> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self.err("Exceeded maximum JSON nesting depth"));
        }
        self.pos += 1; // consume '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("Expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self) -> OchreResult<JsonValue> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self.err("Exceeded maximum JSON nesting depth"));
        }
        self.pos += 1; // consume '{'
        self.skip_ws();
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("Expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("Expected ':' after key in JSON object"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("Expected ',' or '}' in JSON object")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_primitives_and_typed_helpers() {
        assert_eq!(parse_json("null").unwrap(), JsonValue::Null);
        assert!(parse_json("  null \n\t").unwrap().is_null());
        assert_eq!(parse_json("true").unwrap().as_bool(), Some(true));
        assert_eq!(parse_json("false").unwrap().as_bool(), Some(false));

        let int_v = parse_json("-42").unwrap();
        assert_eq!(int_v.as_i64(), Some(-42));
        assert_eq!(int_v.as_u64(), None);
        assert_eq!(int_v.as_usize(), None);
        assert_eq!(int_v.as_f64(), Some(-42.0));

        let pos_v = parse_json("128").unwrap();
        assert_eq!(pos_v.as_i64(), Some(128));
        assert_eq!(pos_v.as_u64(), Some(128));
        assert_eq!(pos_v.as_usize(), Some(128));
        assert_eq!(pos_v.as_f64(), Some(128.0));

        let neg_zero = parse_json("-0").unwrap();
        assert_eq!(neg_zero.as_i64(), Some(0));

        let flt = parse_json("1.25e-2").unwrap();
        assert!((flt.as_f64().unwrap() - 0.0125).abs() < 1e-12);
        assert_eq!(flt.as_i64(), None);

        let s = parse_json("\"hello\"").unwrap();
        assert_eq!(s.as_str(), Some("hello"));
    }

    #[test]
    fn test_escapes_and_surrogate_pairs() {
        let raw = r#""\"\\\/\b\f\n\r\t \u4E2D \uD83D\uDE80 \uD83E\uDD80""#;
        let parsed = parse_json(raw).unwrap();
        let expected = "\"\\/\u{0008}\u{000C}\n\r\t \u{4E2D} \u{1F680} \u{1F980}";
        assert_eq!(parsed.as_str(), Some(expected));
    }

    #[test]
    fn test_nested_structures() {
        let src = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"hello": 0, "world": 1},
                "merges": ["h e", "l l", ["o", "!"]],
                "flags": [true, false, null, 3.5]
            }
        }"#;
        let root = parse_json(src).unwrap();
        let model = root.get_field("model").unwrap();
        assert_eq!(
            model.get_field("type").and_then(|v| v.as_str()),
            Some("BPE")
        );
        let vocab = model
            .get_field("vocab")
            .and_then(|v| v.as_object())
            .unwrap();
        assert_eq!(vocab.get("hello").and_then(|v| v.as_usize()), Some(0));
        assert_eq!(vocab.get("world").and_then(|v| v.as_usize()), Some(1));
        let merges = model
            .get_field("merges")
            .and_then(|v| v.as_array())
            .unwrap();
        assert_eq!(merges.len(), 3);
        assert_eq!(merges[2].as_array().unwrap()[0].as_str(), Some("o"));
        let flags = model.get_field("flags").and_then(|v| v.as_array()).unwrap();
        assert!(flags[2].is_null());
        assert_eq!(flags[3].as_f64(), Some(3.5));
    }

    #[test]
    fn test_malformed_json_errors() {
        let cases = [
            "",
            "   ",
            "true false",
            "{",
            "[1, 2,]",
            "{\"a\": 1,}",
            "{1: 2}",
            "{\"a\" 1}",
            "\"unterminated",
            "\"bad\ncontrol\"",
            "\"\\x\"",
            "\"\\u123\"",
            "\"\\uZZZZ\"",
            "\"\\uD83D\"",
            "\"\\uD83Dabc\"",
            "\"\\uD83D\\u0041\"",
            "\"\\uDE80\"",
            "01",
            "-01",
            "+1",
            "1.",
            ".5",
            "1e",
            "1e+",
            "NaN",
            "Infinity",
        ];
        for bad in cases {
            assert!(
                parse_json(bad).is_err(),
                "expected error for malformed JSON: {bad:?}"
            );
        }
    }
}
