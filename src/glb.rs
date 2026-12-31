//! The part of glTF 2.0 a VRM file needs: the GLB container and whole-accessor
//! reads. A span that leaves its buffer view is an error, never a guess.

use crate::format::AjianError;
use serde_json::Value;

pub struct Glb {
    pub json: Value,
    pub bin: Vec<u8>,
}

/// A decoded accessor, row-major. Integers are exact; f32 and normalized
/// integers (divided in f32, floored at -1) are widened.
pub struct Samples {
    pub components: usize,
    pub values: Vec<f64>,
}

impl Samples {
    pub fn count(&self) -> usize {
        self.values.len() / self.components
    }

    /// Row `i`; panics past [`Samples::count`].
    pub fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.components..][..self.components]
    }
}

fn bad(why: String) -> AjianError {
    AjianError::Message(format!("malformed glTF document: {why}"))
}

fn uint(v: &Value, key: &str) -> Result<usize, AjianError> {
    let n = v.get(key).and_then(Value::as_u64);
    n.and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| bad(format!("missing or non-integer {key:?}")))
}

fn uint_or_zero(v: &Value, key: &str) -> Result<usize, AjianError> {
    v.get(key).map_or(Ok(0), |_| uint(v, key))
}

fn component_size(code: usize) -> Result<usize, AjianError> {
    match code {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err(bad(format!("unknown componentType {code}"))),
    }
}

fn component(code: usize, b: &[u8]) -> f64 {
    match code {
        5120 => f64::from(b[0] as i8),
        5121 => f64::from(b[0]),
        5122 => f64::from(i16::from_le_bytes([b[0], b[1]])),
        5123 => f64::from(u16::from_le_bytes([b[0], b[1]])),
        5125 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        _ => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
    }
}

fn word(bytes: &[u8], at: usize) -> Option<usize> {
    let b = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
}

impl Glb {
    /// `None` when the bytes are not a whole glTF 2 container.
    pub fn parse(bytes: &[u8]) -> Option<Glb> {
        let total = word(bytes, 8)?;
        if !bytes.starts_with(b"glTF\x02\0\0\0") || total > bytes.len() {
            return None;
        }
        let (mut json, mut bin) = (None, Vec::new());
        let mut at = 12;
        while at + 8 <= total {
            let (len, kind) = (word(bytes, at)?, &bytes[at + 4..at + 8]);
            let end = (at + 8).checked_add(len).filter(|end| *end <= total)?;
            let data = &bytes[at + 8..end];
            match kind {
                b"JSON" => {
                    // Padded with spaces, by some writers with zeros.
                    let pad = data.iter().rev().take_while(|b| matches!(b, 0 | 32));
                    let text = &data[..data.len() - pad.count()];
                    json = Some(serde_json::from_slice(text).ok()?);
                }
                b"BIN\0" => bin = data.to_vec(),
                _ => {}
            }
            at = end;
        }
        Some(Glb { json: json?, bin })
    }

    /// `count` rows of `width` components from a view.
    fn rows(
        &self,
        view: usize,
        offset: usize,
        code: usize,
        width: usize,
        count: usize,
    ) -> Result<Vec<f64>, AjianError> {
        let size = component_size(code)? * width;
        let entry = self.json.get("bufferViews").and_then(|v| v.get(view));
        let entry = entry.ok_or_else(|| bad(format!("bufferView {view} out of range")))?;
        if uint(entry, "buffer")? != 0 {
            return Err(bad(format!("bufferView {view}: not the GLB buffer")));
        }
        let start = uint_or_zero(entry, "byteOffset")?;
        let bytes = start
            .checked_add(uint(entry, "byteLength")?)
            .and_then(|end| self.bin.get(start..end))
            .ok_or_else(|| bad(format!("bufferView {view} exceeds the BIN chunk")))?;
        let stride = match entry.get("byteStride") {
            Some(_) => uint(entry, "byteStride")?,
            None => size,
        };
        let fits = count == 0
            || (count - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(offset)?.checked_add(size))
                .is_some_and(|end| end <= bytes.len());
        if !fits {
            return Err(bad(format!("accessor data exceeds bufferView {view}")));
        }
        let mut out = Vec::with_capacity(count * width);
        for i in 0..count {
            let row = &bytes[offset + i * stride..][..size];
            out.extend(row.chunks_exact(size / width).map(|c| component(code, c)));
        }
        Ok(out)
    }

    /// Accessor `index` in full: every component type, `normalized`,
    /// interleaved views and sparse overlays.
    pub fn samples(&self, index: usize) -> Result<Samples, AjianError> {
        let accessor = self.json.get("accessors").and_then(|a| a.get(index));
        let accessor = accessor.ok_or_else(|| bad(format!("accessor {index} out of range")))?;
        let components = match accessor.get("type").and_then(Value::as_str) {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            Some("MAT4") => 16,
            other => return Err(bad(format!("accessor {index}: type {other:?}"))),
        };
        let code = uint(accessor, "componentType")?;
        component_size(code)?;
        let count = uint(accessor, "count")?;
        let mut values = if accessor.get("bufferView").is_some() {
            let (view, offset) = (
                uint(accessor, "bufferView")?,
                uint_or_zero(accessor, "byteOffset")?,
            );
            self.rows(view, offset, code, components, count)?
        } else {
            // Zeros by definition; the BIN chunk does not bound this count.
            let mut zeros = Vec::new();
            count
                .checked_mul(components)
                .and_then(|n| zeros.try_reserve_exact(n).ok().map(|()| n))
                .map(|n| zeros.resize(n, 0.0))
                .ok_or_else(|| bad(format!("accessor {index}: size overflow")))?;
            zeros
        };
        if let Some(sparse) = accessor.get("sparse") {
            let n = uint(sparse, "count")?;
            let part = |key: &str, code, width| {
                let p = &sparse[key];
                let (view, offset) = (uint(p, "bufferView")?, uint_or_zero(p, "byteOffset")?);
                self.rows(view, offset, code, width, n)
            };
            let at = part("indices", uint(&sparse["indices"], "componentType")?, 1)?;
            let new = part("values", code, components)?;
            for (i, row) in at.iter().zip(new.chunks_exact(components)) {
                let i = *i as usize;
                if i >= count {
                    return Err(bad(format!("accessor {index}: sparse index {i}")));
                }
                values[i * components..][..components].copy_from_slice(row);
            }
        }
        if accessor.get("normalized") == Some(&Value::Bool(true)) {
            let max = match code {
                5120 => 127.0f32,
                5121 => 255.0,
                5122 => 32767.0,
                5123 => 65535.0,
                _ => return Err(bad(format!("accessor {index}: normalized {code}"))),
            };
            for v in &mut values {
                *v = f64::from((*v as f32 / max).max(-1.0));
            }
        }
        Ok(Samples { components, values })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn glb(accessor: Value) -> Glb {
        // View 0: two rows of (u8 x2, pad x2); view 1: u16 index 1; view 2: i8 pair.
        let json = json!({
            "accessors": [accessor],
            "bufferViews": [
                {"buffer": 0, "byteLength": 8, "byteStride": 4},
                {"buffer": 0, "byteOffset": 8, "byteLength": 2},
                {"buffer": 0, "byteOffset": 10, "byteLength": 2},
            ],
        });
        let bin = vec![0, 255, 9, 9, 51, 102, 9, 9, 1, 0, 0x80, 127];
        Glb { json, bin }
    }

    #[test]
    fn strided_and_normalized() {
        let g = glb(
            json!({"bufferView": 0, "componentType": 5121, "count": 2, "type": "VEC2", "normalized": true}),
        );
        let s = g.samples(0).unwrap();
        assert_eq!(s.row(1), [f64::from(0.2f32), f64::from(0.4f32)]);
    }

    #[test]
    fn sparse_over_zeros() {
        let g = glb(
            json!({"componentType": 5120, "count": 3, "type": "VEC2", "normalized": true, "sparse": {
            "count": 1, "indices": {"bufferView": 1, "componentType": 5123}, "values": {"bufferView": 2}}}),
        );
        let s = g.samples(0).unwrap();
        assert_eq!(s.values, [0.0, 0.0, -1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn spans_are_checked() {
        for (count, offset) in [(3, 0), (2, 3), (usize::MAX, 0)] {
            let g = glb(
                json!({"bufferView": 0, "byteOffset": offset, "componentType": 5121, "count": count, "type": "VEC2"}),
            );
            assert!(g.samples(0).is_err(), "{count} rows at {offset}");
        }
        let g = glb(json!({"componentType": 5126, "count": u64::MAX, "type": "MAT4"}));
        assert!(g.samples(0).is_err());
    }

    #[test]
    fn damaged_containers_are_refused() {
        let mut whole = b"glTF\x02\0\0\0\x18\0\0\0\x04\0\0\0JSON{} \0".to_vec();
        assert_eq!(Glb::parse(&whole).unwrap().json, json!({}));
        for cut in 0..whole.len() {
            assert!(Glb::parse(&whole[..cut]).is_none(), "{cut} bytes");
        }
        whole[12] = 0xff;
        assert!(Glb::parse(&whole).is_none());
    }
}
