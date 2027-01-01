//! A byte replica of `json.dump(..., ensure_ascii=True, allow_nan=False,
//! separators=(',',':'))` over `serde_json::Value` (parsed with
//! `preserve_order`, so object insertion order survives the round trip).

use std::fmt::Write;

use serde_json::Value;

use crate::pyfloat::push_repr;

pub fn dumps(v: &Value) -> String {
    let mut out = String::new();
    write_value(v, &mut out);
    out
}

/// `json.dumps(v, indent=2, ensure_ascii=False)`, for text that needs no
/// escapes beyond the common ones.
pub(crate) fn pretty(v: &Value) -> String {
    fn block(v: &Value, pad: usize, out: &mut String) {
        let (open, close, len) = match v {
            Value::Array(items) => ('[', ']', items.len()),
            Value::Object(map) => ('{', '}', map.len()),
            Value::String(s) => return out.push_str(&Value::from(s.as_str()).to_string()),
            _ => return write_value(v, out),
        };
        out.push(open);
        for i in 0..len {
            out.push_str(if i > 0 { ",\n" } else { "\n" });
            out.extend(std::iter::repeat_n(' ', pad + 2));
            match v {
                Value::Object(map) => {
                    let (key, item) = map.iter().nth(i).expect("within its length");
                    out.push_str(&Value::from(key.as_str()).to_string());
                    out.push_str(": ");
                    block(item, pad + 2, out);
                }
                _ => block(&v[i], pad + 2, out),
            }
        }
        if len > 0 {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', pad));
        }
        out.push(close);
    }
    let mut out = String::new();
    block(v, 0, &mut out);
    out
}

fn write_value(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                write!(out, "{i}").expect("a string takes any text");
            } else if let Some(u) = n.as_u64() {
                write!(out, "{u}").expect("a string takes any text");
            } else {
                push_repr(n.as_f64().expect("number is f64"), out);
            }
        }
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(k, out);
                out.push(':');
                write_value(item, out);
            }
            out.push('}');
        }
    }
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if (c as u32) > 0x7e => {
                // ensure_ascii: BMP as \uXXXX, astral as a surrogate pair.
                let cp = c as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{:04x}", cp));
                } else {
                    let v = cp - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::dumps;
    use serde_json::json;

    #[test]
    fn compact_and_ordered() {
        let v = json!({"duration": 4.0, "poses": [[1.0, -0.0]], "controller": "walk"});
        assert_eq!(
            dumps(&v),
            r#"{"duration":4.0,"poses":[[1.0,-0.0]],"controller":"walk"}"#
        );
    }

    #[test]
    fn ensure_ascii_and_small_floats() {
        let v = json!({"s": "hi\u{e9}\u{1f600}", "x": 2e-6});
        assert_eq!(dumps(&v), r#"{"s":"hi\u00e9\ud83d\ude00","x":2e-06}"#);
    }
}
