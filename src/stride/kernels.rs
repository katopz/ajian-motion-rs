//! The dense loops of the stride engine. `affine` rounds as numpy does, since
//! event times are written in full; the others may differ in the last bits.

/// `a * b + c`, fused where that is one instruction.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Lanes per step of a loop.
const LANES: usize = 8;

/// `a @ x` for `K` rows at once.
#[inline(always)]
fn dots<const K: usize>(rows: [&[f64]; K], x: &[f64]) -> [f64; K] {
    let (blocks, x_rest) = x.as_chunks::<LANES>();
    let rows = rows.map(|r| r[..x.len()].as_chunks::<LANES>());
    let mut sums = [[0.0; LANES]; K];
    for (at, x) in blocks.iter().enumerate() {
        for k in 0..K {
            let row = &rows[k].0[at];
            for i in 0..LANES {
                sums[k][i] = fma(row[i], x[i], sums[k][i]);
            }
        }
    }
    let mut out = [0.0; K];
    for k in 0..K {
        let s = &sums[k];
        out[k] = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        for (a, x) in rows[k].1.iter().zip(x_rest) {
            out[k] = fma(*a, *x, out[k]);
        }
    }
    out
}

/// Rows per step of `affine`: enough chains to keep the multipliers busy.
const ROWS: usize = 16;

/// `a @ x` for `K` rows at once, every row summed strictly in order, as BLAS
/// does in a matrix product.
#[inline(always)]
fn ordered<const K: usize>(rows: [&[f64]; K], x: &[f64]) -> [f64; K] {
    let rows = rows.map(|r| &r[..x.len()]);
    let mut sums = [0.0; K];
    for (i, x) in x.iter().enumerate() {
        for k in 0..K {
            sums[k] = fma(rows[k][i], *x, sums[k]);
        }
    }
    sums
}

/// `matrix @ x + bias`, the matrix row-major with one row per bias.
pub fn affine(matrix: &[f64], x: &[f64], bias: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = bias.to_vec();
    let (blocks, rest) = out.as_chunks_mut::<ROWS>();
    let (tables, last) = matrix.split_at(blocks.len() * ROWS * n);
    for (out, rows) in blocks.iter_mut().zip(tables.chunks_exact(ROWS * n)) {
        let sums = ordered(
            std::array::from_fn::<_, ROWS, _>(|k| &rows[k * n..(k + 1) * n]),
            x,
        );
        for (o, s) in out.iter_mut().zip(sums) {
            *o += s;
        }
    }
    for (o, row) in rest.iter_mut().zip(last.chunks_exact(n)) {
        *o += ordered([row], x)[0];
    }
    out
}

/// `out += sum(w[k] * rows[k])`.
pub fn add_rows<const K: usize>(w: [f64; K], rows: [&[f64]; K], out: &mut [f64]) {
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
            let (done, open) = self.data.split_at_mut(c * stride);
            let column = &mut open[..stride];
            for (block, target) in column.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
                // Column `c - k` holds this block's rows from entry `at + k` on.
                let at = block * LANES;
                let steps = (w - 1).saturating_sub(at).min(c);
                let source = |k: usize| {
                    let from = (c - k) * stride + k;
                    let (lines, _) = done[from + at..].as_chunks::<LANES>();
                    (-done[from], &lines[0])
                };
                // Four independent sums keep the multipliers busy.
                let mut sums = [[0.0; LANES]; 4];
                sums[0] = *target;
                let mut k = 1;
                while k + 3 <= steps {
                    for (j, sum) in sums.iter_mut().enumerate() {
                        let (l, line) = source(k + j);
                        for i in 0..LANES {
                            sum[i] = fma(l, line[i], sum[i]);
                        }
                    }
                    k += 4;
                }
                for k in k..=steps {
                    let (l, line) = source(k);
                    for i in 0..LANES {
                        sums[0][i] = fma(l, line[i], sums[0][i]);
                    }
                }
                for i in 0..LANES {
                    target[i] = (sums[0][i] + sums[1][i]) + (sums[2][i] + sums[3][i]);
                }
            }
            let pivot = column[0].sqrt();
            column[0] = pivot;
            for l in &mut column[1..] {
                *l /= pivot;
            }
            let solved = b[c] / pivot;
            b[c] = solved;
            for (b, l) in b[c + 1..].iter_mut().zip(&column[1..w]) {
                *b = fma(-l, solved, *b);
            }
        }
        for c in (0..n).rev() {
            let reach = w.min(n - c);
            let column = &self.data[c * stride..c * stride + reach];
            b[c] = (b[c] - dots([&column[1..]], &b[c + 1..c + reach])[0]) / column[0];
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
        for n in [1, 15, 16, 17, 50, 193] {
            let (a, b) = (v(n, 0.7), v(n, 1.3));
            let plain: f64 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
            let rows = [&a[..], &b, &a, &a, &a].concat();
            let sums = affine(&rows, &b, &[0.0, 0.0, 0.0, 0.0, 1.0]);
            assert!((sums[0] - plain).abs() < 1e-12);
            assert!((sums[4] - plain - 1.0).abs() < 1e-12);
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
