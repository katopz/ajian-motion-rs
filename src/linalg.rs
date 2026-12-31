//! Numeric kernels the Python engine leans on numpy/scipy for: dense LU
//! solve (np.linalg.solve), banded solve (solve_banded/dgtsv), np.unwrap,
//! np.gradient (edge_order 1), np.interp over integer knots, numpy
//! logaddexp, Cephes ndtr, scipy expit, a 4x4 symmetric Jacobi eigensolver
//! (scipy Rotation.mean), a one-sided Jacobi SVD (np.linalg.svd), median,
//! and numpy's scale-rint-divide rounding.

use crate::fma::Fused;

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

// ---- rounding laws ---------------------------------------------------------
// Each kernel names ONE numpy call shape; every law was pinned on >= 900 random
// products against numpy 2.4.6 + Accelerate on this arch. All of them end by
// adding +0.0: numpy accumulates onto a zeroed output, so -0.0 never survives.

/// libm `sin`/`cos` as numpy calls them: one at a time. LLVM would merge a pair
/// on the same argument into `__sincos_stret`, which rounds differently.
pub trait NumpyTrig {
    fn np_sin(self) -> f64;
    fn np_cos(self) -> f64;
}

impl NumpyTrig for f64 {
    #[inline(never)]
    fn np_sin(self) -> f64 {
        self.sin()
    }

    #[inline(never)]
    fn np_cos(self) -> f64 {
        self.cos()
    }
}

/// `x ** 2` on a Python or numpy scalar: the C `pow`, which on this libm is not
/// always `x * x` (one input in ~700 differs in the last bit). Arrays square by
/// multiplying. The opaque exponent keeps LLVM from folding the call.
pub fn scalar_square(x: f64) -> f64 {
    x.powf(std::hint::black_box(2.0))
}

#[inline]
fn dot_gemm(a: Vec3, b: Vec3) -> f64 {
    a[2].fused(b[2], a[1].fused(b[1], a[0] * b[0])) + 0.0
}

#[inline]
fn col(m: &Mat3, j: usize) -> Vec3 {
    [m[0][j], m[1][j], m[2][j]]
}

/// `a @ b` (dgemm).
pub fn mul_mat(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = dot_gemm(a[i], col(b, j));
        }
    }
    o
}

/// `a @ b.swapaxes(-1, -2)` — the transposed-B dgemm kernel takes rows in
/// pairs; the odd last row accumulates without fusing.
pub fn mul_mat_bt(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = if i < 2 {
                dot_gemm(a[i], b[j])
            } else {
                dot3(a[i], b[j]) + 0.0
            };
        }
    }
    o
}

pub fn tr(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// `np.einsum('...ij,...j->...i', a, v)` over a contiguous matrix: the
/// two-lane SIMD reduction (lane 0 fuses columns 0 and 2).
pub fn mv(a: &Mat3, v: Vec3) -> Vec3 {
    a.map(|r| r[2].fused(v[2], r[0] * v[0]) + r[1] * v[1] + 0.0)
}

/// `np.einsum` over `tr(a)`: the strided scalar loop.
pub fn mv_tr(a: &Mat3, v: Vec3) -> Vec3 {
    [
        dot_gemm(col(a, 0), v),
        dot_gemm(col(a, 1), v),
        dot_gemm(col(a, 2), v),
    ]
}

/// `a @ v` / `(a @ v[..., None])[..., 0]` — unfused.
pub fn mat_vec(a: &Mat3, v: Vec3) -> Vec3 {
    a.map(|r| dot3(r, v) + 0.0)
}

pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `np.add.reduce` over a contiguous f64 run: pairwise, 8-way unrolled leaves.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        // numpy seeds the short loop with -0.0; +0.0 here only changes -0.0 sums.
        return a.iter().fold(-0.0, |s, v| s + v);
    }
    if n <= 128 {
        let mut r: [f64; 8] = std::array::from_fn(|i| a[i]);
        let mut i = 8;
        while i + 8 <= n {
            for (k, slot) in r.iter_mut().enumerate() {
                *slot += a[i + k];
            }
            i += 8;
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[i..].iter().fold(head, |s, v| s + v);
    }
    let mut half = n / 2;
    half -= half % 8;
    np_sum(&a[..half]) + np_sum(&a[half..])
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

/// rig.unit: divide by max(norm, 1e-10).
pub fn unit(a: Vec3) -> Vec3 {
    let n = norm(a).max(1e-10);
    [a[0] / n, a[1] / n, a[2] / n]
}

pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

/// numpy `np.round(x, n)`: multiply by 10**n, rint (ties to even), divide.
pub fn np_round(x: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (x * scale).round_ties_even() / scale
}

/// Dense LU solve with partial pivoting (LAPACK dgesv shape of algorithm).
pub fn solve(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        m.swap(col, piv);
        x.swap(col, piv);
        let d = m[col][col];
        for r in col + 1..n {
            let f = m[r][col] / d;
            if f != 0.0 {
                for c in col..n {
                    m[r][c] -= f * m[col][c];
                }
                x[r] -= f * x[col];
            }
        }
    }
    for r in (0..n).rev() {
        let mut s = x[r];
        for c in r + 1..n {
            s -= m[r][c] * x[c];
        }
        x[r] = s / m[r][r];
    }
    x
}

/// LAPACK `dgtsv` (what `solve_banded((1, 1), ..)` calls): Gaussian
/// elimination with partial pivoting on a tridiagonal system, every update fused.
pub fn solve_tridiagonal(
    mut dl: Vec<f64>,
    mut d: Vec<f64>,
    mut du: Vec<f64>,
    mut b: Vec<f64>,
) -> Vec<f64> {
    let n = d.len();
    for i in 0..n - 1 {
        if d[i].abs() >= dl[i].abs() {
            let fact = dl[i] / d[i];
            d[i + 1] = (-fact).fused(du[i], d[i + 1]);
            b[i + 1] = (-fact).fused(b[i], b[i + 1]);
            dl[i] = 0.0;
        } else {
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let next = d[i + 1];
            d[i + 1] = (-fact).fused(next, du[i]);
            // `dl[i]` now holds the second superdiagonal fill-in.
            if i + 1 < n - 1 {
                dl[i] = du[i + 1];
                du[i + 1] = -fact * dl[i];
            }
            du[i] = next;
            b.swap(i, i + 1);
            b[i + 1] = (-fact).fused(b[i], b[i + 1]);
        }
    }
    b[n - 1] /= d[n - 1];
    if n > 1 {
        b[n - 2] = (-du[n - 2]).fused(b[n - 1], b[n - 2]) / d[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        b[i] = (-dl[i]).fused(b[i + 2], (-du[i]).fused(b[i + 1], b[i])) / d[i];
    }
    b
}

/// np.unwrap along axis 0, period 2*pi, discont pi.
pub fn unwrap_axis0(x: &mut [f64]) {
    let n = x.len();
    if n < 2 {
        return;
    }
    let two_pi = std::f64::consts::PI * 2.0;
    let pi = std::f64::consts::PI;
    let mut corr = vec![0.0; n - 1];
    for i in 0..n - 1 {
        let dd = x[i + 1] - x[i];
        let mut ddmod = (dd + pi).rem_euclid(two_pi) - pi;
        if ddmod == -pi && dd > 0.0 {
            ddmod = pi;
        }
        let mut ph = ddmod - dd;
        if dd.abs() < pi {
            ph = 0.0;
        }
        corr[i] = ph;
    }
    let mut acc = 0.0;
    for i in 1..n {
        acc += corr[i - 1];
        x[i] += acc;
    }
}

/// np.gradient along axis 0 of a row-major (n, cols) block, edge_order 1.
pub fn gradient_axis0(y: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = y.len();
    let cols = if n > 0 { y[0].len() } else { 0 };
    let mut g = vec![vec![0.0; cols]; n];
    for j in 0..cols {
        for i in 0..n {
            g[i][j] = if i == 0 {
                y[1][j] - y[0][j]
            } else if i == n - 1 {
                y[n - 1][j] - y[n - 2][j]
            } else {
                (y[i + 1][j] - y[i - 1][j]) / 2.0
            };
        }
    }
    g
}

/// np.interp(v, arange(n), fp) — integer knots.
pub fn interp_int_knots(v: f64, fp: &[f64]) -> f64 {
    let n = fp.len();
    if n == 1 || v <= 0.0 {
        return fp[0];
    }
    if v >= (n - 1) as f64 {
        return fp[n - 1];
    }
    let j = v as usize; // floor for v in [0, n-1)
    let slope = fp[j + 1] - fp[j];
    // numpy's C loop is contracted on this arch.
    slope.fused(v - j as f64, fp[j])
}

/// numpy logaddexp (npy_logaddexp).
pub fn logaddexp(x: f64, y: f64) -> f64 {
    const LN2: f64 = std::f64::consts::LN_2;
    if x == y {
        return x + LN2;
    }
    let tmp = x - y;
    // The smaller term is below half a unit in the last place.
    if tmp.abs() > 40.0 && x.max(y).abs() >= 1.0 {
        return x.max(y);
    }
    if tmp > 0.0 {
        x + (-tmp).exp().ln_1p()
    } else {
        y + tmp.exp().ln_1p()
    }
}

/// scipy.special.expit for doubles: 1 / (1 + exp(-x)).
pub fn expit(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    1.0 / (1.0 + (-x).exp())
}

/// 4x4 symmetric Jacobi eigensolver: returns eigenvalues ascending and
/// eigenvector columns (scipy Rotation.mean consumes the largest one).
pub fn eigh4(k: &[[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut a = *k;
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..64 {
        // largest off-diagonal magnitude
        let (mut p, mut q) = (0usize, 1usize);
        let mut off = 0.0f64;
        for i in 0..4 {
            for j in i + 1..4 {
                if a[i][j].abs() > off {
                    off = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if off < 1e-30 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let theta = (aqq - app) / (2.0 * apq);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for i in 0..4 {
            let (aip, aiq) = (a[i][p], a[i][q]);
            a[i][p] = c * aip - s * aiq;
            a[i][q] = s * aip + c * aiq;
        }
        for j in 0..4 {
            let (apj, aqj) = (a[p][j], a[q][j]);
            a[p][j] = c * apj - s * aqj;
            a[q][j] = s * apj + c * aqj;
        }
        for i in 0..4 {
            let (vip, viq) = (v[i][p], v[i][q]);
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    // ascending sort
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&i, &j| a[i][i].partial_cmp(&a[j][j]).unwrap());
    let mut vals = [0.0; 4];
    let mut vecs = [[0.0f64; 4]; 4];
    for (slot, &src) in idx.iter().enumerate() {
        vals[slot] = a[src][src];
        for r in 0..4 {
            vecs[r][slot] = v[r][src];
        }
    }
    (vals, vecs)
}

/// One-sided Jacobi SVD of an (rows x cols) matrix, singular values
/// descending, as `(U, S, Vt)`. LAPACK may negate a U column together with its
/// Vt row; both factorisations are equally valid.
pub fn svd_jacobi(a: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let rows = a.len();
    let cols = if rows > 0 { a[0].len() } else { 0 };
    let mut u = a.to_vec();
    let mut v = vec![vec![0.0; cols]; cols];
    for i in 0..cols {
        v[i][i] = 1.0;
    }
    for _ in 0..60 {
        let mut settled = true;
        for p in 0..cols {
            for q in p + 1..cols {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for r in 0..rows {
                    let up = u[r][p];
                    let uq = u[r][q];
                    alpha += up * up;
                    beta += uq * uq;
                    gamma += up * uq;
                }
                // Rotating columns already orthogonal to rounding only adds noise.
                if gamma.abs() > 1e-17 * (alpha * beta).sqrt() {
                    settled = false;
                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = zeta.signum() / (zeta.abs() + (zeta * zeta + 1.0).sqrt());
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = c * t;
                    for r in 0..rows {
                        let (up, uq) = (u[r][p], u[r][q]);
                        u[r][p] = c * up - s * uq;
                        u[r][q] = s * up + c * uq;
                    }
                    for r in 0..cols {
                        let (vp, vq) = (v[r][p], v[r][q]);
                        v[r][p] = c * vp - s * vq;
                        v[r][q] = s * vp + c * vq;
                    }
                }
            }
        }
        if settled {
            break;
        }
    }
    // Singular values = column norms of u; normalize columns.
    let mut sv: Vec<(f64, usize)> = (0..cols)
        .map(|j| {
            let n: f64 = (0..rows).map(|r| u[r][j] * u[r][j]).sum::<f64>().sqrt();
            (n, j)
        })
        .collect();
    // descending, stable on ties (first occurrence first)
    sv.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
    let mut s = vec![0.0; cols];
    let mut uu = vec![vec![0.0; cols]; rows];
    let mut vt = vec![vec![0.0; cols]; cols];
    for (slot, &(val, j)) in sv.iter().enumerate() {
        s[slot] = val;
        if val > 0.0 {
            for r in 0..rows {
                uu[r][slot] = u[r][j] / val;
            }
        }
        for r in 0..cols {
            vt[slot][r] = v[r][j];
        }
    }
    (uu, s, vt)
}

/// np.median along axis 0 (odd n -> middle element after sort).
pub fn median_axis0(vals: &[Vec<f64>]) -> Vec<f64> {
    let cols = vals[0].len();
    let mut out = vec![0.0; cols];
    let mut col: Vec<f64> = Vec::with_capacity(vals.len());
    for j in 0..cols {
        col.clear();
        col.extend(vals.iter().map(|r| r[j]));
        col.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = col.len();
        out[j] = if n % 2 == 1 {
            col[n / 2]
        } else {
            (col[n / 2 - 1] + col[n / 2]) / 2.0
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_matches_numpy_scale_rint_divide() {
        // np.round(0.15*10**? ...) — banker's rounding at the .5 boundary.
        assert_eq!(np_round(2.5e-6, 6), 2e-6); // 2.5 rint -> 2 (ties even)
        assert_eq!(np_round(3.5e-6, 6), 4e-6); // 3.5 rint -> 4
        assert_eq!(np_round(-2.5e-6, 6), -2e-6);
    }

    #[test]
    fn solve_small() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let x = solve(&a, &[3.0, 5.0]);
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
    }
}
