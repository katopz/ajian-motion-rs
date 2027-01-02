//! The signal helpers of `movement/stride/phase.py`, and the scipy/numpy
//! interpolation shapes the stride modules need.

use super::vectors::PI2;
use crate::fma::Fused;
use crate::linalg::{solve_tridiagonal, Vec3};
use crate::rng::Generator;
use crate::scipy_interp::{cubic_spline_not_a_knot, ppoly, Pchip};

/// `harmonics(phase, h)`: `[1, cos.., sin..]`.
pub fn harmonics(phase: f64, h: usize) -> Vec<f64> {
    let mut row = vec![1.0; 2 * h + 1];
    for k in 1..=h {
        let (s, c) = (phase * PI2 * k as f64).sin_cos();
        row[k] = c;
        row[h + k] = s;
    }
    row
}

/// `phase_terms`: cosines of a clock held inside [0, 1].
#[cfg(any(
    feature = "skills-seating",
    feature = "skills-yard",
    feature = "skills-daily",
    feature = "skills-solo"
))]
pub(super) fn phase_terms(t: f64, n: usize) -> Vec<f64> {
    let half_turn = t.clamp(0., 1.) * 0.5 * PI2;
    (0..n).map(|k| (half_turn * k as f64).cos()).collect()
}

/// `time_noise(x, keys, grain, sd, offset)`: a not-a-knot spline through
/// clipped normals, one per grid cell. Draws advance `keys`, so call order matters.
pub fn time_noise(x: &[f64], keys: &mut Generator, grain: f64, sd: f64, offset: f64) -> Vec<f64> {
    let x: Vec<f64> = x.iter().map(|v| v / grain + offset).collect();
    let lo = x.iter().copied().fold(f64::INFINITY, f64::min).floor() - 2.0;
    let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max).ceil() + 3.0;
    let grid: Vec<f64> = (0..(hi - lo) as usize).map(|i| lo + i as f64).collect();
    let z: Vec<f64> = keys
        .normals(grid.len())
        .iter()
        .map(|v| v.clamp(-2.0, 2.0))
        .collect();
    let spline = cubic_spline_not_a_knot(&grid, &z);
    x.iter().map(|v| spline.eval(*v) * sd).collect()
}

/// `scipy.fft.idct(terms, n=n, axis=0, norm='ortho')` of a row-major table with
/// one row of `width` columns per cosine; cosines past the table are zero.
#[cfg(any(
    feature = "skills-ways",
    feature = "skills-freight",
    feature = "skills-solo"
))]
pub(super) fn idct(terms: &[f64], width: usize, n: usize) -> Vec<Vec<f64>> {
    let size = n as f64;
    (0..n)
        .map(|x| {
            let wave = |m: usize| match m {
                0 => 1. / size.sqrt(),
                _ => {
                    let turn = (m * (2 * x + 1)) as f64 / (2. * size);
                    (2. / size).sqrt() * (std::f64::consts::PI * turn).cos()
                }
            };
            let mut row = vec![0.; width];
            for (m, term) in terms.chunks_exact(width).enumerate() {
                let w = wave(m);
                for (out, term) in row.iter_mut().zip(term) {
                    *out += w * term;
                }
            }
            row
        })
        .collect()
}

/// `np.interp(x, xp, fp)` at one point.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    // `<`, not `<=`: on a repeated first knot numpy reads the last repeat.
    if x.is_nan() || x < xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    let j = xp.partition_point(|k| *k <= x) - 1;
    // numpy's C loop is contracted on this arch.
    ((fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])).fused(x - xp[j], fp[j])
}

/// `sample(x, v, t)` for one column over many points.
pub fn sample(x: &[f64], v: &[f64], t: &[f64]) -> Vec<f64> {
    t.iter().map(|t| interp(*t, x, v)).collect()
}

pub fn sample3(x: &[f64], v: &[Vec3], t: &[f64]) -> Vec<Vec3> {
    t.iter().map(|t| interp3(*t, x, v)).collect()
}

pub fn interp3(t: f64, x: &[f64], v: &[Vec3]) -> Vec3 {
    let n = x.len();
    if t.is_nan() || t < x[0] {
        return v[0];
    }
    if t >= x[n - 1] {
        return v[n - 1];
    }
    let j = x.partition_point(|k| *k <= t) - 1;
    std::array::from_fn(|c| ((v[j + 1][c] - v[j][c]) / (x[j + 1] - x[j])).fused(t - x[j], v[j][c]))
}

/// `cumulative_trapezoid(v, x=t, initial=0)`.
pub fn integrate(v: &[f64], t: &[f64]) -> Vec<f64> {
    let mut sum = 0.0;
    let mut out = vec![0.0; v.len()];
    for i in 1..v.len() {
        sum += (t[i] - t[i - 1]) * (v[i] + v[i - 1]) / 2.0;
        out[i] = sum;
    }
    out
}

/// `np.gradient(y, x)` with a coordinate array.
pub fn gradient(y: &[f64], x: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![0.0; n];
    for i in 1..n - 1 {
        let (a, b) = (x[i] - x[i - 1], x[i + 1] - x[i]);
        out[i] =
            -b / (a * (a + b)) * y[i - 1] + (b - a) / (a * b) * y[i] + a / (b * (a + b)) * y[i + 1];
    }
    out[0] = (y[1] - y[0]) / (x[1] - x[0]);
    out[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
    out
}

/// `np.gradient(y, step)`.
pub fn gradient_step(y: &[f64], step: f64) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![0.0; n];
    for i in 1..n - 1 {
        out[i] = (y[i + 1] - y[i - 1]) / (2.0 * step);
    }
    out[0] = (y[1] - y[0]) / step;
    out[n - 1] = (y[n - 1] - y[n - 2]) / step;
    out
}

/// `interpolate(t, knots, value)`: PCHIP through `(time, value)` pairs, held
/// at both ends; the constant `value` without knots.
pub fn interpolate(t: &[f64], knots: &[[f64; 2]], value: f64) -> Vec<f64> {
    if knots.is_empty() {
        return vec![value; t.len()];
    }
    let x: Vec<f64> = knots.iter().map(|k| k[0]).collect();
    let y: Vec<f64> = knots.iter().map(|k| k[1]).collect();
    let (lo, hi) = (x[0], x[x.len() - 1]);
    let curve = Pchip::new(&x, &y);
    t.iter().map(|t| curve.eval(t.clamp(lo, hi))).collect()
}

#[derive(Clone, Copy)]
pub enum Ends {
    NotAKnot,
    Natural,
}

/// `CubicSpline(x, y, axis=0)` over a table: `y` is row-major, one row per knot.
/// Extrapolates with the end segments, as scipy does.
pub struct Spline {
    x: Vec<f64>,
    y: Vec<f64>,
    slope: Vec<f64>,
    width: usize,
}

impl Spline {
    pub fn new(x: &[f64], y: &[f64], ends: Ends) -> Self {
        let (n, width) = (x.len(), y.len() / x.len());
        assert!(n >= 4, "spline tables have four knots or more");
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let (mut lower, mut upper, mut diag) = (vec![0.0; n - 1], vec![0.0; n - 1], vec![0.0; n]);
        for i in 1..n - 1 {
            lower[i - 1] = h[i];
            diag[i] = 2.0 * (h[i - 1] + h[i]);
            upper[i] = h[i - 1];
        }
        let (d0, d1) = (x[2] - x[0], x[n - 1] - x[n - 3]);
        match ends {
            Ends::NotAKnot => {
                (diag[0], upper[0]) = (h[1], d0);
                (diag[n - 1], lower[n - 2]) = (h[n - 3], d1);
            }
            Ends::Natural => {
                (diag[0], upper[0]) = (2.0 * h[0], h[0]);
                (diag[n - 1], lower[n - 2]) = (2.0 * h[n - 2], h[n - 2]);
            }
        }
        let mut slope = vec![0.0; y.len()];
        for c in 0..width {
            let m: Vec<f64> = (0..n - 1)
                .map(|i| (y[(i + 1) * width + c] - y[i * width + c]) / h[i])
                .collect();
            let mut rhs = vec![0.0; n];
            for i in 1..n - 1 {
                rhs[i] = 3.0 * (h[i] * m[i - 1] + h[i - 1] * m[i]);
            }
            match ends {
                Ends::NotAKnot => {
                    rhs[0] = ((h[0] + 2.0 * d0) * h[1] * m[0] + h[0] * h[0] * m[1]) / d0;
                    rhs[n - 1] = (h[n - 2] * h[n - 2] * m[n - 3]
                        + (2.0 * d1 + h[n - 2]) * h[n - 3] * m[n - 2])
                        / d1;
                }
                Ends::Natural => {
                    rhs[0] = 3.0 * (y[width + c] - y[c]);
                    rhs[n - 1] = 3.0 * (y[(n - 1) * width + c] - y[(n - 2) * width + c]);
                }
            }
            for (i, s) in solve_tridiagonal(lower.clone(), diag.clone(), upper.clone(), rhs)
                .into_iter()
                .enumerate()
            {
                slope[i * width + c] = s;
            }
        }
        Spline {
            x: x.to_vec(),
            y: y.to_vec(),
            slope,
            width,
        }
    }

    /// The segment `i` of `v`, and its weights for the values at `i` and
    /// `i + 1`, then for the slopes there.
    pub fn segment(&self, v: f64) -> (usize, [f64; 4]) {
        let n = self.x.len();
        let i = self
            .x
            .partition_point(|k| *k <= v)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.x[i + 1] - self.x[i];
        let s = v - self.x[i];
        // The Hermite basis of the segment.
        let u = s / h;
        let (u2, v) = (u * u, 1.0 - u);
        let rise = u2 * (3.0 - 2.0 * u);
        (i, [1.0 - rise, rise, s * v * v, -s * u * v])
    }

    /// The slopes at knot `i`.
    pub fn slope(&self, i: usize) -> &[f64] {
        &self.slope[i * self.width..][..self.width]
    }

    /// Every column at `v`, in scipy's own terms and order, to the last bit.
    pub fn eval(&self, v: f64) -> Vec<f64> {
        let (i, _) = self.segment(v);
        let h = self.x[i + 1] - self.x[i];
        let s = v - self.x[i];
        let row = |i: usize| &self.y[i * self.width..][..self.width];
        let (y0, y1, s0, s1) = (row(i), row(i + 1), self.slope(i), self.slope(i + 1));
        (0..self.width)
            .map(|c| {
                let rise = (y1[c] - y0[c]) / h;
                let t = (s0[c] + s1[c] - 2.0 * rise) / h;
                ppoly([t / h, (rise - s0[c]) / h - t, s0[c], y0[c]], s)
            })
            .collect()
    }
}

/// `PchipInterpolator(x, y, axis=0)` over a row-major table.
pub struct PchipTable(Vec<Pchip>);

impl PchipTable {
    pub fn new(x: &[f64], y: &[f64]) -> Self {
        let width = y.len() / x.len();
        PchipTable(
            (0..width)
                .map(|c| {
                    Pchip::new(
                        x,
                        &y.iter().skip(c).step_by(width).copied().collect::<Vec<_>>(),
                    )
                })
                .collect(),
        )
    }

    pub fn eval(&self, v: f64) -> Vec<f64> {
        self.0.iter().map(|p| p.eval(v)).collect()
    }
}

#[cfg(feature = "skills-move")]
pub(super) fn maximum_filter(out: &[f64], radius: usize) -> Vec<f64> {
    let mut peaks = std::collections::VecDeque::<usize>::new();
    let mut right = 0;
    (0..out.len())
        .map(|i| {
            while right < (i + radius + 1).min(out.len()) {
                while peaks.back().is_some_and(|&j| out[j] <= out[right]) {
                    peaks.pop_back();
                }
                peaks.push_back(right);
                right += 1;
            }
            while peaks[0] + radius < i {
                peaks.pop_front();
            }
            out[peaks[0]]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of `scipy.interpolate.CubicSpline`, bit for bit: event times are
    /// written unrounded, so a last digit here shows in the output.
    #[test]
    fn the_spline_equals_scipy_to_the_last_bit() {
        let x = [0.1, 0.35, 0.9, 1.3, 2.2];
        let y = [0.3, -1.1, 0.7, 0.2, 0.1, 0.9, -0.4, 0.35, 0.6, -0.7];
        let at = |ends| -> Vec<f64> {
            let spline = Spline::new(&x, &y, ends);
            [0.2, 0.77, 1.9].map(|v| spline.eval(v)).concat()
        };
        let free = [
            0.5418317177075799,
            -0.48742055100072335,
            0.31615465914315555,
            0.9365841087774294,
            -0.18156241459689815,
            -0.6577199180130218,
        ];
        let natural = [
            0.49708046654698257,
            -0.5342744463508509,
            0.337507022587203,
            0.9591669172403452,
            0.05773183264548076,
            -0.3989988936953884,
        ];
        assert_eq!(at(Ends::NotAKnot), free);
        assert_eq!(at(Ends::Natural), natural);
    }
}
