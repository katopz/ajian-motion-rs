//! scipy.interpolate replicas: PchipInterpolator (Fritsch–Carlson with
//! scipy's edge cases), CubicSpline with clamped and given-first-derivative
//! boundary conditions (the only forms the engine uses), and the clamped
//! cubic B-spline basis (`dense.basis`).

/// Pchip derivative selection (`_cubic.py::PchipInterpolator._find_derivatives`).
pub struct Pchip {
    x: Vec<f64>,
    y: Vec<f64>,
    dk: Vec<f64>,
}

impl Pchip {
    pub fn new(x: &[f64], y: &[f64]) -> Self {
        let n = x.len();
        let hk: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
        let mk: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / hk[i]).collect();
        let mut dk = vec![0.0f64; n];
        if n == 2 {
            dk[0] = mk[0];
            dk[1] = mk[0];
        } else {
            // interior: harmonic mean with sign condition
            for k in 1..n - 1 {
                let smk0 = mk[k - 1].signum();
                let smk1 = mk[k].signum();
                let condition = smk1 != smk0 || mk[k] == 0.0 || mk[k - 1] == 0.0;
                if condition {
                    dk[k] = 0.0;
                } else {
                    let w1 = 2.0 * hk[k] + hk[k - 1];
                    let w2 = hk[k] + 2.0 * hk[k - 1];
                    let whmean = (w1 / mk[k - 1] + w2 / mk[k]) / (w1 + w2);
                    dk[k] = 1.0 / whmean;
                }
            }
            dk[0] = edge_case(hk[0], hk[1], mk[0], mk[1]);
            dk[n - 1] = edge_case(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
        }
        Pchip {
            x: x.to_vec(),
            y: y.to_vec(),
            dk,
        }
    }

    /// CubicHermiteSpline evaluation (PPoly power basis on each segment).
    pub fn eval(&self, v: f64) -> f64 {
        let n = self.x.len();
        // PPoly: find interval via searchsorted semantics — v in [x[i], x[i+1]) ;
        // v == last knot -> last interval.
        let mut i = match self
            .x
            .binary_search_by(|probe| probe.partial_cmp(&v).unwrap())
        {
            Ok(pos) => {
                if pos == n - 1 {
                    n - 2
                } else {
                    pos
                }
            }
            Err(pos) => pos.saturating_sub(1).min(n - 2),
        };
        i = i.clamp(0, n - 2);
        // CubicHermiteSpline coefficients (from _cubic.py):
        //   slope = (y[i+1]-y[i])/h
        //   t = (dydx[i] + dydx[i+1] - 2*slope)/h
        //   c0 = t/h, c1 = (slope - dydx[i])/h - t, c2 = dydx[i], c3 = y[i]
        let h = self.x[i + 1] - self.x[i];
        let slope = (self.y[i + 1] - self.y[i]) / h;
        let t = (self.dk[i] + self.dk[i + 1] - 2.0 * slope) / h;
        let c0 = t / h;
        let c1 = (slope - self.dk[i]) / h - t;
        let s = v - self.x[i];
        ppoly([c0, c1, self.dk[i], self.y[i]], s)
    }
}

/// scipy `evaluate_poly1`: ascending powers, not Horner.
pub(crate) fn ppoly(c: [f64; 4], s: f64) -> f64 {
    let s2 = s * s;
    c[3] + c[2] * s + c[1] * s2 + c[0] * (s2 * s)
}

fn edge_case(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    // one-sided three-point estimate for the derivative
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    let mask = d.signum() != m0.signum();
    let mask2 = (m0.signum() != m1.signum()) && (d.abs() > 3.0 * m0.abs());
    let mmm = !mask && mask2;
    if mask {
        d = 0.0;
    }
    if mmm {
        d = 3.0 * m0;
    }
    d
}

/// CubicSpline with bc_type 'clamped' ((1, 0), (1, 0)) or explicit
/// first-derivative values ((1, sl), (1, sr)). Matches scipy's banded
/// system layout and solve order (dgtsv with partial pivoting; our dense
/// LU path is value-equivalent to well under a float ULP of the spline
/// coefficients at 6-decimal output granularity).
pub struct CubicSpline {
    x: Vec<f64>,
    c: Vec<[f64; 4]>, // per segment, power basis (x - x[i])^3..1
}

pub fn cubic_spline_clamped(x: &[f64], y: &[f64]) -> CubicSpline {
    cubic_spline_bc(x, y, 0.0, 0.0)
}

pub fn cubic_spline_bc(x: &[f64], y: &[f64], sl: f64, sr: f64) -> CubicSpline {
    let n = x.len();
    let (dx, slope, mut lower, mut diag, mut upper, mut rhs) = spline_system(x, y);
    // (1, sl) and (1, sr): the end derivatives are given.
    diag[0] = 1.0;
    upper[0] = 0.0;
    rhs[0] = sl;
    diag[n - 1] = 1.0;
    lower[n - 2] = 0.0;
    rhs[n - 1] = sr;
    let s = crate::linalg::solve_tridiagonal(lower, diag, upper, rhs);
    spline_from_derivatives(x, y, &dx, &slope, &s)
}

/// `CubicSpline(x, y)` — scipy's default `not-a-knot` ends (n >= 4).
pub fn cubic_spline_not_a_knot(x: &[f64], y: &[f64]) -> CubicSpline {
    let n = x.len();
    assert!(n >= 4, "not-a-knot needs four knots");
    let (dx, slope, mut lower, mut diag, mut upper, mut rhs) = spline_system(x, y);
    diag[0] = dx[1];
    let d = x[2] - x[0];
    upper[0] = d;
    rhs[0] = ((dx[0] + 2.0 * d) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / d;
    diag[n - 1] = dx[n - 3];
    let d = x[n - 1] - x[n - 3];
    lower[n - 2] = d;
    rhs[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3]
        + (2.0 * d + dx[n - 2]) * dx[n - 3] * slope[n - 2])
        / d;
    let s = crate::linalg::solve_tridiagonal(lower, diag, upper, rhs);
    spline_from_derivatives(x, y, &dx, &slope, &s)
}

type SplineSystem = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// The interior C2 rows for the knot derivatives:
/// `(dx, slope, lower, diag, upper, rhs)`; the caller fills both end rows.
fn spline_system(x: &[f64], y: &[f64]) -> SplineSystem {
    let n = x.len();
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / dx[i]).collect();
    let (mut lower, mut upper) = (vec![0.0f64; n - 1], vec![0.0f64; n - 1]);
    let (mut diag, mut rhs) = (vec![0.0f64; n], vec![0.0f64; n]);
    for i in 1..n - 1 {
        lower[i - 1] = dx[i];
        diag[i] = 2.0 * (dx[i - 1] + dx[i]);
        upper[i] = dx[i - 1];
        rhs[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
    }
    (dx, slope, lower, diag, upper, rhs)
}

/// `CubicHermiteSpline` coefficients from the solved knot derivatives.
fn spline_from_derivatives(
    x: &[f64],
    y: &[f64],
    dx: &[f64],
    slope: &[f64],
    s: &[f64],
) -> CubicSpline {
    let c = (0..x.len() - 1)
        .map(|i| {
            let t = (s[i] + s[i + 1] - 2.0 * slope[i]) / dx[i];
            [t / dx[i], (slope[i] - s[i]) / dx[i] - t, s[i], y[i]]
        })
        .collect();
    CubicSpline { x: x.to_vec(), c }
}

impl CubicSpline {
    pub fn eval(&self, v: f64) -> f64 {
        let n = self.x.len();
        let mut i = match self
            .x
            .binary_search_by(|probe| probe.partial_cmp(&v).unwrap())
        {
            Ok(pos) => {
                if pos == n - 1 {
                    n - 2
                } else {
                    pos
                }
            }
            Err(pos) => pos.saturating_sub(1).min(n - 2),
        };
        i = i.clamp(0, n - 2);
        let s = v - self.x[i];
        let [c0, c1, c2, c3] = self.c[i];
        ppoly([c0, c1, c2, c3], s)
    }
}

/// `dense.basis` — clamped cubic B-spline basis over knots
/// [0,0,0, linspace(0,1,n-2), 1,1,1] with identity coefficients: returns
/// the n basis values at v (a partition of unity).
pub fn bspline_basis_row(n: usize, v: f64) -> Vec<f64> {
    let mut t = vec![0.0f64; 3];
    for i in 0..n - 2 {
        let frac = if n <= 3 {
            0.0
        } else {
            i as f64 / (n - 3) as f64
        };
        t.push(frac);
    }
    t.extend(std::iter::repeat_n(1.0, 3));
    let degree = 3usize;
    let nb = t.len() - degree - 1; // == n
    let mut out = vec![0.0f64; nb];
    if v >= 1.0 {
        // Clamped end: the only nonzero basis is the last one.
        out[nb - 1] = 1.0;
        return out;
    }
    // Cox–de Boor recursion over all functions.
    let mut level = vec![0.0f64; nb + degree];
    for (i, slot) in level.iter_mut().enumerate() {
        *slot = if t[i] <= v && v < t[i + 1] { 1.0 } else { 0.0 };
    }
    for d in 1..=degree {
        let mut next = vec![0.0f64; nb + degree - d];
        for i in 0..next.len() {
            let left = if t[i + d] > t[i] {
                (v - t[i]) / (t[i + d] - t[i]) * level[i]
            } else {
                0.0
            };
            let right = if t[i + d + 1] > t[i + 1] {
                (t[i + d + 1] - v) / (t[i + d + 1] - t[i + 1]) * level[i + 1]
            } else {
                0.0
            };
            next[i] = left + right;
        }
        level = next;
    }
    out.copy_from_slice(&level[..nb]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pchip_through_knots() {
        let p = Pchip::new(&[0.0, 1.0, 2.0], &[0.0, 1.0, 0.0]);
        assert!((p.eval(1.0) - 1.0).abs() < 1e-12);
        assert!((p.eval(0.0) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn cubic_clamped_through_knots() {
        let s = cubic_spline_clamped(&[0.0, 1.0, 2.0, 3.0], &[0.0, 2.0, 1.0, 3.0]);
        for (i, y) in [0.0, 2.0, 1.0, 3.0].iter().enumerate() {
            assert!((s.eval(i as f64) - y).abs() < 1e-12);
        }
    }

    #[test]
    fn basis_partition_of_unity() {
        for &v in &[0.0, 0.1, 0.37, 0.5, 0.83, 1.0] {
            let row = bspline_basis_row(11, v);
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "v={} sum={}", v, sum);
        }
    }
}
