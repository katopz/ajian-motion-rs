//! `movement/stride/vectors.py`: scalar easing, 3-vectors and 3x3 frames.
//! Upstream works on whole columns; here every function is per frame, except
//! the filters.

use crate::linalg::{cross, dot3, mul_mat, mul_mat_bt, mv, tr, Mat3, Vec3};
use crate::rig::{self, Rig};
use crate::scipy_rot;
use std::f64::consts::PI;
use std::sync::OnceLock;

pub const PI2: f64 = 2.0 * PI;
pub const RAD: f64 = PI / 180.0;
pub const EX: Vec3 = [1.0, 0.0, 0.0];
pub const EY: Vec3 = [0.0, 1.0, 0.0];
pub const EZ: Vec3 = [0.0, 0.0, 1.0];

/// World joint frames of one frame, indexed by rig row. Row 0 is the identity.
pub type World = Vec<[Mat3; 87]>;

pub fn body() -> &'static Rig {
    static RIG: OnceLock<Rig> = OnceLock::new();
    RIG.get_or_init(rig::build)
}

/// Rest offset of joint `j` from its parent (`L[j]`).
pub fn bone(j: usize) -> Vec3 {
    rig::vec(body(), j)
}

/// Rest position of joint `j` (`T[j]`).
pub fn rest(j: usize) -> Vec3 {
    body().t[j]
}

/// Thigh plus shin.
pub fn leg() -> f64 {
    length(bone(70)) + length(bone(71))
}

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: Vec3, k: f64) -> Vec3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

pub fn length(a: Vec3) -> f64 {
    dot3(a, a).max(0.0).sqrt()
}

pub fn unit(a: Vec3) -> Vec3 {
    let n = length(a).max(1e-9);
    [a[0] / n, a[1] / n, a[2] / n]
}

pub fn mix(a: f64, b: f64, u: f64) -> f64 {
    a + (b - a) * u
}

pub fn mix3(a: Vec3, b: Vec3, u: f64) -> Vec3 {
    [mix(a[0], b[0], u), mix(a[1], b[1], u), mix(a[2], b[2], u)]
}

pub fn lin(x: f64, a: f64, b: f64) -> f64 {
    ((x - a) / (b - a)).clamp(0.0, 1.0)
}

pub fn ease(x: f64, a: f64, b: f64) -> f64 {
    let t = lin(x, a, b);
    t * t * (3.0 - 2.0 * t)
}

/// `smoother(x, a, b)`; upstream's defaults are `a = 0, b = 1`.
pub fn smoother(x: f64, a: f64, b: f64) -> f64 {
    let t = lin(x, a, b);
    t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
}

/// `np.logaddexp(0, x)`.
pub fn softplus(x: f64) -> f64 {
    crate::linalg::logaddexp(0.0, x)
}

/// `phase.limit`: a two-sided soft clamp (upstream's default `soft` is 0.015).
pub fn limit(v: f64, lo: f64, hi: f64, soft: f64) -> f64 {
    let u = lo + soft * softplus((v - lo) / soft);
    hi - soft * softplus((hi - u) / soft)
}

/// `gaussian_filter1d(v, s, mode='nearest')`, skipped for tiny `s`.
pub fn smooth(v: &[f64], s: f64) -> Vec<f64> {
    if s > 0.01 {
        rig::smooth(v, s)
    } else {
        v.to_vec()
    }
}

pub fn smooth3(v: &[Vec3], s: f64) -> Vec<Vec3> {
    let c: [Vec<f64>; 3] =
        std::array::from_fn(|k| smooth(&v.iter().map(|p| p[k]).collect::<Vec<_>>(), s));
    (0..v.len()).map(|f| [c[0][f], c[1][f], c[2][f]]).collect()
}

/// Every column of a row-major table, filtered.
pub fn smooth_rows(v: &[Vec<f64>], s: f64) -> Vec<Vec<f64>> {
    let width = v.first().map_or(0, Vec::len);
    let columns: Vec<Vec<f64>> = (0..width)
        .map(|c| smooth(&v.iter().map(|r| r[c]).collect::<Vec<_>>(), s))
        .collect();
    (0..v.len())
        .map(|f| columns.iter().map(|c| c[f]).collect())
        .collect()
}

pub fn rotvec(r: &Mat3) -> Vec3 {
    scipy_rot::as_rotvec(scipy_rot::from_matrix(*r))
}

pub fn expv(v: Vec3) -> Mat3 {
    scipy_rot::as_matrix(scipy_rot::from_rotvec(v))
}

/// `Rotation.from_euler('xyz', ..)`, radians: extrinsic, so `Rz * Ry * Rx`.
pub fn xyz(x: f64, y: f64, z: f64) -> Mat3 {
    let ((sx, cx), (sy, cy), (sz, cz)) = (x.sin_cos(), y.sin_cos(), z.sin_cos());
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

pub fn degrees(x: f64, y: f64, z: f64) -> Mat3 {
    xyz(x * RAD, y * RAD, z * RAD)
}

pub fn ry(y: f64) -> Mat3 {
    let (s, c) = y.sin_cos();
    // kin12 builds its zero column from the cosine. The sign survives
    // yaw-only prop tracks when the hinge turns past a right angle.
    let z = 0.0_f64.copysign(c);
    [[c, z, s], [z, 1.0, z], [-s, z, c]]
}

/// `r @ expv(rotvec(tr(r) @ s) * a)`.
pub fn blend(r: &Mat3, s: &Mat3, a: f64) -> Mat3 {
    mul_mat(r, &expv(scale(rotvec(&mul_mat(&tr(r), s)), a)))
}

pub fn angle(u: Vec3, v: Vec3) -> f64 {
    dot3(unit(u), unit(v)).clamp(-1.0, 1.0).acos()
}

/// The shortest rotation from `a` to `b`.
pub fn align(a: Vec3, b: Vec3) -> Mat3 {
    let (a, b) = (unit(a), unit(b));
    let c = dot3(a, b);
    let v = cross(a, b);
    let q = if c < -0.99999999 {
        // np.argmin: the first smallest component.
        let k = (1..3).fold(0, |k, i| if a[i].abs() < a[k].abs() { i } else { k });
        let h = unit(cross(a, [EX, EY, EZ][k]));
        [h[0], h[1], h[2], 0.0]
    } else {
        [v[0], v[1], v[2], 1.0 + c]
    };
    scipy_rot::as_matrix(scipy_rot::from_quat(q))
}

/// Columns `x, y, z` with `z` kept and `x` square to `hint`.
pub fn frame(z: Vec3, hint: Vec3) -> Mat3 {
    let z = unit(z);
    let x = unit(cross(hint, z));
    let y = cross(z, x);
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

pub fn basis(u: Vec3, v: Vec3, x: Vec3, y: Vec3) -> Mat3 {
    mul_mat_bt(&frame(x, y), &frame(u, v))
}

/// Offset in a rotated frame: `mv(r, V(x, y, z))`.
pub fn turned(r: &Mat3, x: f64, y: f64, z: f64) -> Vec3 {
    mv(r, [x, y, z])
}
