//! The 6.3 phase network — an exact port of `runtime/sparse.js`
//! PhaseNetwork. All activations are computed in f64 but STORED into
//! Float32 semantics at the same points the JS writes them (weights and
//! layer buffers), because the reference engine rounds at those boundaries.

use crate::v8_math;

pub struct PhaseNetwork {
    w: BTreeMap<String, (usize, usize)>, // name -> (offset, len)
    floats: Vec<f32>,
}

use std::collections::BTreeMap;

impl PhaseNetwork {
    /// Load from model/synthetic.json {names: [[key, offset, n]...],
    /// weights: base64, count}.
    pub fn load(model_json: &[u8]) -> Self {
        use serde_json::Value;
        let p: Value = serde_json::from_slice(model_json).expect("model json");
        let count = p["count"].as_u64().expect("count") as usize;
        let weights_b64 = p["weights"].as_str().expect("weights");
        let raw = base64_decode(weights_b64);
        assert_eq!(raw.len(), count * 4, "Incomplete model");
        let floats: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut w = BTreeMap::new();
        for row in p["names"].as_array().expect("names") {
            let arr = row.as_array().expect("name row");
            let key = arr[0].as_str().expect("key").to_string();
            let off = arr[1].as_u64().expect("offset") as usize;
            let n = arr[2].as_u64().expect("len") as usize;
            w.insert(key, (off, n));
        }
        PhaseNetwork { w, floats }
    }

    fn get(&self, tag: &str) -> &[f32] {
        let (off, n) = self.w[tag];
        &self.floats[off..off + n]
    }

    /// `lin` — y = x @ A.T + b (rows x k in, k x out), optional silu.
    fn lin(&self, x: &[f32], tag: &str, rows: usize, silu: bool) -> Vec<f32> {
        let a = self.get(&format!("{}.weight", tag));
        let b = self.get(&format!("{}.bias", tag));
        let k = a.len() / b.len();
        assert_eq!(k * rows, x.len(), "Bad weight {}", tag);
        let mut r = vec![0.0f32; rows * b.len()];
        let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
        let mut block = vec![[0.0f64; OUTPUTS]; k];
        for first in (0..b.len()).step_by(OUTPUTS) {
            let count = OUTPUTS.min(b.len() - first);
            let mut bias = [0.0f64; OUTPUTS];
            for i in 0..count {
                bias[i] = b[first + i] as f64;
                let row = &a[(first + i) * k..(first + i + 1) * k];
                for (column, v) in block.iter_mut().zip(row) {
                    column[i] = *v as f64;
                }
            }
            for (x, r) in x.chunks_exact(k).zip(r.chunks_exact_mut(b.len())) {
                let sums = weighted(bias, &block, x);
                for (r, s) in r[first..first + count].iter_mut().zip(sums) {
                    let out = if silu {
                        s / (1.0 + v8_math::exp(-s))
                    } else {
                        s
                    };
                    *r = out as f32;
                }
            }
        }
        r
    }

    /// `normalize` — LayerNorm over c channels with temporal-shift samples
    /// for the first two quarter-channel bands, plus the pad replication.
    fn normalize(&self, x: &[f32], tag: &str, d: usize, c: usize) -> Vec<f32> {
        let mat = self.get(&format!("{}.weight", tag));
        let bias = self.get(&format!("{}.bias", tag));
        let rows = x.len() / c;
        let mut y = vec![0.0f32; x.len()];
        for t in 0..rows {
            let mut m = 0.0f64;
            for j in 0..c {
                m += x[t * c + j] as f64;
            }
            m /= c as f64;
            let mut s = 0.0f64;
            for j in 0..c {
                let v = x[t * c + j] as f64 - m;
                s += v * v;
            }
            let r = 1.0 / (s / c as f64 + 1e-5).sqrt();
            for j in 0..c {
                let sample = if j < c / 4 {
                    t as i64 - d as i64
                } else if j < c / 2 {
                    t as i64 + d as i64
                } else {
                    t as i64
                };
                if sample < 0 || sample as usize >= rows {
                    continue;
                }
                y[sample as usize * c + j] =
                    ((x[t * c + j] as f64 - m) * r * (mat[j] as f64) + bias[j] as f64) as f32;
            }
        }
        if d > 0 {
            // Padded temporal shifts replicate the closest normalized value.
            for t in 0..d {
                for j in c / 4..c / 2 {
                    y[t * c + j] = y[d * c + j];
                }
            }
            for t in (rows - d)..rows {
                for j in 0..c / 4 {
                    y[t * c + j] = y[(rows - 1 - d) * c + j];
                }
            }
        }
        y
    }

    /// `predict` — obs (41x27), keys (grid), seconds. Returns 41x27 f64.
    pub fn predict(&self, obs: &[Vec<f64>], keys: &[usize], sec: f64) -> Vec<Vec<f64>> {
        let max = keys.len() - 1;
        let scale = self.get("scale");
        let center = self.get("center");
        let mut channels = vec![0.0f32; 176 * 41];
        let mut glue: Vec<Glue> = Vec::with_capacity(41);
        let mut j = 0usize;
        for t in 0..41usize {
            if j < max - 1 && t >= keys[j + 1] {
                j += 1;
            }
            let l = &obs[j];
            let r = &obs[j + 1];
            let (a, b) = (keys[j], keys[j + 1]);
            let f = (t - a) as f64 / (b - a) as f64;
            let q = t as f64 / 40.0;
            let off = t * 176;
            let dur = (b - a) as f64 / 40.0;
            let dl = (t - a) as f64 / 40.0;
            let dr = (b - t) as f64 / 40.0;
            let mut base = Vec::with_capacity(27);
            for z in 0..27 {
                let d = r[z] - l[z];
                let mu = l[z] + d * f;
                let v = d / scale[z] as f64;
                base.push(mu);
                channels[off + z] = ((mu - center[z] as f64) / (2.0 * scale[z] as f64)) as f32;
                channels[off + 27 + z] = ((mu - obs[0][z]) / scale[z] as f64) as f32;
                channels[off + 54 + z] = v as f32;
                channels[off + 81 + z] = (v / (0.55 + dur * sec)) as f32;
                channels[off + 108 + z] =
                    ((l[z] - center[z] as f64) / (2.0 * scale[z] as f64)) as f32;
                channels[off + 135 + z] = ((obs[max][z] - obs[0][z]) / scale[z] as f64) as f32;
            }
            let extras = [
                f,
                1.0 - f,
                4.0 * f * (1.0 - f),
                dl,
                dr,
                q,
                1.0 - q,
                dur,
                dl * sec,
                dr * sec,
                v8_math::sin(f * 3.14159),
                v8_math::cos(f * 3.14159),
                v8_math::sin(q * 3.14159),
                v8_math::cos(q * 3.14159),
            ];
            for (i, e) in extras.iter().enumerate() {
                channels[off + 162 + i] = *e as f32;
            }
            glue.push(Glue { a, b, f, base });
        }
        let c = self.w["first.bias"].1;
        let mut y = self.lin(&channels, "first", 41, false);
        let dilations = [1usize, 2, 4, 8, 12, 6, 3, 1, 1];
        for (i, d) in dilations.iter().enumerate() {
            let name = format!("blocks.{}.", i);
            let normed = self.normalize(&y, &format!("{}n", name), *d, c);
            let h = self.lin(&normed, &format!("{}l", name), 41, true);
            let o = self.lin(&h, &format!("{}r", name), 41, false);
            for k in 0..y.len() {
                y[k] = (y[k] as f64 + 0.52 * o[k] as f64) as f32;
            }
        }
        let n0 = self.normalize(&y, "last.0", 0, c);
        let h1 = self.lin(&n0, "last.1", 41, true);
        y = self.lin(&h1, "last.3", 41, false);
        // ac accumulation in f64; raw/corr are JS arrays of f64.
        let mut ac = vec![0.0f64; 27];
        let raw: Vec<Vec<f64>> = (0..41)
            .map(|t| {
                (0..27)
                    .map(|z| {
                        ac[z] += 0.09 * y[54 * t + z] as f64;
                        ac[z] + 0.19 * y[54 * t + 27 + z] as f64
                    })
                    .collect()
            })
            .collect();
        let corr: Vec<Vec<f64>> = (0..41)
            .map(|t| {
                if t == 0 || t == 40 {
                    raw[t].clone()
                } else {
                    (0..27)
                        .map(|z| 0.25 * (raw[t - 1][z] + 2.0 * raw[t][z] + raw[t + 1][z]))
                        .collect()
                }
            })
            .collect();
        glue.iter()
            .enumerate()
            .map(|(t, g)| {
                (0..27)
                    .map(|z| {
                        g.base[z]
                            + scale[z] as f64
                                * (corr[t][z] - (1.0 - g.f) * corr[g.a][z] - g.f * corr[g.b][z])
                    })
                    .collect()
            })
            .collect()
    }
}

/// Outputs `lin` works out side by side.
const OUTPUTS: usize = 8;

/// `s + block.T @ x`. Each output adds its products four at a time, in the
/// reference engine's order: any other grouping rounds differently.
#[inline]
fn weighted(mut s: [f64; OUTPUTS], block: &[[f64; OUTPUTS]], x: &[f64]) -> [f64; OUTPUTS] {
    let ((block, block_rest), (x, x_rest)) = (block.as_chunks::<4>(), x.as_chunks::<4>());
    for (a, x) in block.iter().zip(x) {
        for i in 0..OUTPUTS {
            s[i] += a[0][i] * x[0] + a[1][i] * x[1] + a[2][i] * x[2] + a[3][i] * x[3];
        }
    }
    for (a, x) in block_rest.iter().zip(x_rest) {
        for i in 0..OUTPUTS {
            s[i] += a[i] * x;
        }
    }
    s
}

struct Glue {
    a: usize,
    b: usize,
    f: f64,
    base: Vec<f64>,
}

fn base64_decode(s: &str) -> Vec<u8> {
    const INVALID: u8 = 0xff;
    const VALUES: [u8; 256] = {
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut table = [INVALID; 256];
        let mut i = 0;
        while i < alphabet.len() {
            table[alphabet[i] as usize] = i as u8;
            i += 1;
        }
        table
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for ch in s.bytes().take_while(|c| *c != b'=') {
        let v = VALUES[ch as usize];
        assert!(v != INVALID, "base64 char");
        buf = (buf << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round() {
        let enc = "aGVsbG8=";
        assert_eq!(base64_decode(enc), b"hello");
    }
}
