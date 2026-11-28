//! Minimal JSON parser and serializer. Enough for the HTTP API and WASM replies.
//! Objects keep insertion order. Duplicate keys: the last one wins on lookup.

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn obj(pairs: Vec<(&str, Json)>) -> Self {
        Json::Object(
            pairs
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    pub fn num(x: f64) -> Self {
        if x.is_finite() {
            Json::Number(x)
        } else {
            Json::Null
        }
    }

    pub fn str(s: impl Into<String>) -> Self {
        Json::String(s.into())
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(pairs) => pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        let x = self.as_f64()?;
        if x.is_finite() && x >= 0.0 && x <= u64::MAX as f64 && x == (x as u64) as f64 {
            Some(x as u64)
        } else {
            None
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn stringify(&self) -> String {
        let mut s = String::new();
        write_json(&mut s, self);
        s
    }
}

pub fn parse(input: &str) -> Result<Json, String> {
    let mut p = Parser {
        b: input.as_bytes(),
        i: 0,
    };
    p.skip();
    if p.eof() {
        return Err("empty json".into());
    }
    let v = p.value()?;
    p.skip();
    if !p.eof() {
        return Err("trailing json".into());
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn eof(&self) -> bool {
        self.i >= self.b.len()
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn bump(&mut self) -> Result<u8, String> {
        let c = self.peek().ok_or_else(|| "truncated json".to_string())?;
        self.i += 1;
        Ok(c)
    }
    fn skip(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.i += 1;
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.skip();
        match self.peek() {
            Some(b'n') => self.lit(b"null", Json::Null),
            Some(b't') => self.lit(b"true", Json::Bool(true)),
            Some(b'f') => self.lit(b"false", Json::Bool(false)),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'[') => self.array(),
            Some(b'{') => self.object(),
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            Some(c) => Err(format!("bad json byte {c}")),
            None => Err("truncated json".into()),
        }
    }
    fn lit(&mut self, s: &[u8], v: Json) -> Result<Json, String> {
        for &c in s {
            if self.bump()? != c {
                return Err(format!("expected {}", std::str::from_utf8(s).unwrap_or("?")));
            }
        }
        Ok(v)
    }
    fn string(&mut self) -> Result<String, String> {
        if self.bump()? != b'"' {
            return Err("expected string".into());
        }
        let mut out = String::new();
        loop {
            match self.bump()? {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = self.bump()?;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut hex = [0u8; 4];
                            for h in &mut hex {
                                *h = self.bump()?;
                            }
                            let s = std::str::from_utf8(&hex).map_err(|_| "bad unicode escape".to_string())?;
                            let cp = u32::from_str_radix(s, 16).map_err(|_| "bad unicode escape".to_string())?;
                            out.push(char::from_u32(cp).ok_or_else(|| "bad unicode escape".to_string())?);
                        }
                        _ => return Err("bad string escape".into()),
                    }
                }
                c if c < 0x80 => out.push(c as char),
                c => {
                    let width = if c & 0xE0 == 0xC0 {
                        2
                    } else if c & 0xF0 == 0xE0 {
                        3
                    } else if c & 0xF8 == 0xF0 {
                        4
                    } else {
                        return Err("bad utf-8 in string".into());
                    };
                    let mut buf = [0u8; 4];
                    buf[0] = c;
                    for i in 1..width {
                        let n = self.bump()?;
                        if n & 0xC0 != 0x80 {
                            return Err("bad utf-8 in string".into());
                        }
                        buf[i] = n;
                    }
                    let s = std::str::from_utf8(&buf[..width]).map_err(|_| "bad utf-8 in string".to_string())?;
                    out.push_str(s);
                }
            }
        }
    }
    fn number(&mut self) -> Result<Json, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        if self.peek() == Some(b'0') {
            self.i += 1;
        } else if matches!(self.peek(), Some(b'1'..=b'9')) {
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        } else {
            return Err("bad number".into());
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("bad number".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("bad number".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        let text = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number".to_string())?;
        let x: f64 = text.parse().map_err(|_| format!("bad number '{text}'"))?;
        if !x.is_finite() {
            return Err("non-finite number".into());
        }
        Ok(Json::Number(x))
    }
    fn array(&mut self) -> Result<Json, String> {
        self.bump()?;
        let mut xs = Vec::new();
        self.skip();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Array(xs));
        }
        loop {
            xs.push(self.value()?);
            self.skip();
            match self.bump()? {
                b']' => return Ok(Json::Array(xs)),
                b',' => continue,
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }
    fn object(&mut self) -> Result<Json, String> {
        self.bump()?;
        let mut xs = Vec::new();
        self.skip();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Object(xs));
        }
        loop {
            self.skip();
            if self.peek() != Some(b'"') {
                return Err("expected object key".into());
            }
            let k = self.string()?;
            self.skip();
            if self.bump()? != b':' {
                return Err("expected ':'".into());
            }
            let v = self.value()?;
            xs.push((k, v));
            self.skip();
            match self.bump()? {
                b'}' => return Ok(Json::Object(xs)),
                b',' => continue,
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
}

fn write_json(out: &mut String, v: &Json) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Number(x) => push_num(out, *x),
        Json::String(s) => push_str(out, s),
        Json::Array(xs) => {
            out.push('[');
            for (i, x) in xs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(out, x);
            }
            out.push(']');
        }
        Json::Object(xs) => {
            out.push('{');
            for (i, (k, x)) in xs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_str(out, k);
                out.push(':');
                write_json(out, x);
            }
            out.push('}');
        }
    }
}

fn push_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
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

/// Shortest-enough decimal. Integers stay integers. Enough digits for 1e-4 parity.
fn push_num(out: &mut String, x: f64) {
    if !x.is_finite() {
        out.push_str("null");
        return;
    }
    if x == 0.0 {
        out.push('0');
        return;
    }
    let ax = x.abs();
    if ax >= 1e-6 && ax < 1e15 && x == (x as i64) as f64 {
        out.push_str(&format!("{}", x as i64));
        return;
    }
    let s = format!("{x:.8}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        out.push('0');
    } else {
        out.push_str(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_object() {
        let j = parse(r#"{"a":1,"b":"x\"y","c":[true,null,7.5],"d":false}"#).unwrap();
        assert_eq!(j.get("a").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(j.get("b").and_then(|v| v.as_str()), Some("x\"y"));
        assert_eq!(j.get("c").and_then(|v| v.as_array()).map(|a| a.len()), Some(3));
        assert!((j.get("c").unwrap().as_array().unwrap()[2].as_f64().unwrap() - 7.5).abs() < 1e-9);
        let again = parse(&j.stringify()).unwrap();
        assert_eq!(again.get("d").and_then(|v| v.as_bool()), Some(false));
    }

    #[test]
    fn rejects_trailing() {
        assert!(parse("1 2").is_err());
        assert!(parse("").is_err());
    }
}
