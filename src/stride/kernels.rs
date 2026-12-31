//! The dense loops of the stride engine. Rounding differs from numpy's in the
//! last bits, which this engine's six-decimal output does not see.

/// `a * b + c`, fused where that is one instruction.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut lanes = [0.0; 16];
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            lanes[i] = fma(a[i], b[i], lanes[i]);
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    lanes.iter().sum::<f64>() + rest
}

/// `out += sum(w[k] * rows[k])`.
fn add_rows<const K: usize>(w: [f64; K], rows: [&[f64]; K], out: &mut [f64]) {
    let n = out.len();
    let rows = rows.map(|r| &r[..n]);
    for i in 0..n {
        let mut sum = out[i];
        for k in 0..K {
            sum = fma(w[k], rows[k][i], sum);
        }
        out[i] = sum;
    }
}

/// `weights @ table`, the table row-major with one row per weight.
pub fn combine(weights: &[f64], table: &[f64]) -> Vec<f64> {
    let width = table.len() / weights.len();
    let mut out = vec![0.0; width];
    combine_into(weights, table, &mut out);
    out
}

/// `combine`, added to `out`.
pub fn combine_into(weights: &[f64], table: &[f64], out: &mut [f64]) {
    let width = out.len();
    let (fours, rest) = weights.as_chunks::<4>();
    let mut at = 0;
    for w in fours {
        let row = |k: usize| &table[at + k * width..at + (k + 1) * width];
        add_rows(*w, [row(0), row(1), row(2), row(3)], out);
        at += 4 * width;
    }
    for w in rest {
        add_rows([*w], [&table[at..at + width]], out);
        at += width;
    }
}

/// The last answer of a pure function of one number: a steady gait asks for
/// the same speed on every frame.
pub struct Held<T> {
    at: Option<f64>,
    value: T,
}

impl<T: Default> Held<T> {
    pub fn new() -> Self {
        Held {
            at: None,
            value: T::default(),
        }
    }

    pub fn get(&mut self, at: f64, make: impl FnOnce(f64) -> T) -> &T {
        if self.at != Some(at) {
            (self.at, self.value) = (Some(at), make(at));
        }
        &self.value
    }
}

/// Lanes per update; a stored column is padded to whole blocks of it.
const LANES: usize = 8;

/// A symmetric positive definite band matrix's lower half, `width` entries per
/// column: entry `(c + k, c)` is `at(k, c)`.
#[derive(Clone)]
pub struct Band {
    width: usize,
    stride: usize,
    data: Vec<f64>,
}

impl Band {
    pub fn new(n: usize, width: usize) -> Self {
        // One spare block, so that a column shifted by `k` stays readable.
        let stride = width.next_multiple_of(LANES) + LANES;
        Band {
            width,
            stride,
            data: vec![0.0; n * stride],
        }
    }

    #[inline(always)]
    pub fn at(&mut self, k: usize, c: usize) -> &mut f64 {
        &mut self.data[c * self.stride + k]
    }

    /// `solveh_banded(lower=True)`: Cholesky, then the two substitutions.
    pub fn solve(mut self, mut b: Vec<f64>) -> Vec<f64> {
        let (n, w, stride) = (b.len(), self.width, self.stride);
        for c in 0..n {
            let reach = w.min(n - c);
            let (head, tail) = self.data[c * stride..].split_at_mut(stride);
            let pivot = head[0].sqrt();
            head[0] = pivot;
            for l in &mut head[1..reach] {
                *l /= pivot;
            }
            b[c] /= pivot;
            for k in 1..reach {
                let l = head[k];
                b[c + k] -= l * b[c];
                if l == 0.0 {
                    continue;
                }
                let target = &mut tail[(k - 1) * stride..k * stride];
                let blocks = (reach - k).div_ceil(LANES) * LANES;
                let (target, _) = target[..blocks].as_chunks_mut::<LANES>();
                let (source, _) = head[k..k + blocks].as_chunks::<LANES>();
                for (t, h) in target.iter_mut().zip(source) {
                    for i in 0..LANES {
                        t[i] = fma(-l, h[i], t[i]);
                    }
                }
            }
        }
        for c in (0..n).rev() {
            let reach = w.min(n - c);
            let column = &self.data[c * stride..c * stride + reach];
            b[c] = (b[c] - dot(&column[1..], &b[c + 1..c + reach])) / column[0];
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_the_plain_loops() {
        let v = |n: usize, k: f64| -> Vec<f64> { (0..n).map(|i| (i as f64 * k).sin()).collect() };
        for n in [0, 1, 15, 16, 17, 50, 193] {
            let (a, b) = (v(n, 0.7), v(n, 1.3));
            let plain: f64 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
            assert!((dot(&a, &b) - plain).abs() < 1e-12);
        }
        for rows in 1..10 {
            let (w, table) = (v(rows, 0.9), v(rows * 7, 0.31));
            for (c, x) in combine(&w, &table).iter().enumerate() {
                let plain: f64 = (0..rows).map(|r| w[r] * table[r * 7 + c]).sum();
                assert!((x - plain).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn the_band_solver_inverts() {
        for (n, width) in [(1, 3), (2, 3), (9, 3), (30, 21), (64, 21), (40, 8)] {
            let mut m = Band::new(n, width);
            for c in 0..n {
                *m.at(0, c) = 9.0 + (c % 5) as f64;
                for k in 1..width.min(n - c) {
                    *m.at(k, c) = ((c * 7 + k * 3) as f64).sin() * 0.3;
                }
            }
            let want: Vec<f64> = (0..n).map(|i| (i as f64).cos()).collect();
            let mut b = vec![0.0; n];
            for c in 0..n {
                b[c] += *m.at(0, c) * want[c];
                for k in 1..width.min(n - c) {
                    let v = *m.at(k, c);
                    b[c + k] += v * want[c];
                    b[c] += v * want[c + k];
                }
            }
            for (x, want) in m.solve(b).iter().zip(&want) {
                assert!((x - want).abs() < 1e-12, "{n} {width}");
            }
        }
    }
}
