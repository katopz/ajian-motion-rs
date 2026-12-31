//! The portable 51-joint A-pose (`movement/neutral.py` + `rig.py` +
//! `support.py`): 87-row parent/rest tables (finger rows included; 51
//! exported ids), bind = identity, and the per-frame matrix helpers every
//! lane shares. All formulas mirror the Python scalar sequences.

use crate::linalg::{
    cross, dot3, mul_mat, mul_mat_bt, mv, np_round, tr, unit, unwrap_axis0, Mat3, Vec3,
};
use crate::scipy_rot;

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
pub const RAD: f64 = std::f64::consts::PI / 180.0;

pub struct Rig {
    /// Exported joint ids in serialization order (51).
    pub ids: [usize; 51],
    /// Parent per 87-row node (-1 = none).
    pub par: [i32; 87],
    /// Rest offsets, metres, 87 rows.
    pub t: [Vec3; 87],
    /// Names per exported id, ids order (51).
    pub names: Vec<String>,
}

struct BuildRig {
    exported: [bool; 87],
    labels: Vec<String>,
    par: [i32; 87],
    t: [Vec3; 87],
}

fn joint(i: usize, parent: i32, name: String, offset: Vec3, b: &mut BuildRig) {
    b.exported[i] = true;
    b.labels[i] = name;
    b.par[i] = parent;
    let p = if parent < 0 {
        [0.0; 3]
    } else {
        b.t[parent as usize]
    };
    b.t[i] = [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
}

/// `neutral.build()`.
pub fn build() -> Rig {
    let mut b = BuildRig {
        exported: [false; 87],
        labels: vec![String::new(); 87],
        par: [-1i32; 87],
        t: [[0.0; 3]; 87],
    };
    let j = |i: usize, parent: i32, name: String, o: Vec3, b: &mut BuildRig| {
        joint(i, parent, name, o, b)
    };
    j(1, 0, "hips".into(), [0.0, 0.91, 0.0], &mut b);
    j(2, 1, "spine".into(), [0.0, 0.155, 0.008], &mut b);
    j(3, 2, "chest".into(), [0.0, 0.13, 0.009], &mut b);
    j(4, 3, "neck".into(), [0.0, 0.148, 0.0], &mut b);
    j(5, 4, "head".into(), [0.0, 0.105, 0.0], &mut b);
    for (s, base, side) in [(-1.0f64, 6usize, "left"), (1.0, 32, "right")] {
        j(
            base,
            3,
            format!("{side}Shoulder"),
            [s * 0.024, 0.115, 0.0],
            &mut b,
        );
        j(
            base + 1,
            base as i32,
            format!("{side}UpperArm"),
            [s * 0.092, -0.029, 0.0],
            &mut b,
        );
        j(
            base + 2,
            (base + 1) as i32,
            format!("{side}LowerArm"),
            [s * 0.108, -0.207, 0.0],
            &mut b,
        );
        j(
            base + 3,
            (base + 2) as i32,
            format!("{side}Hand"),
            [s * 0.13, -0.155, 0.002],
            &mut b,
        );
        for f in 0..5usize {
            let digit = ["Index", "Middle", "Ring", "Little", "Thumb"][f];
            let k = base + 4 + 3 * f;
            let origin: Vec3 = if f < 4 {
                [s * 0.044, -0.051, 0.029 - 0.017 * f as f64]
            } else {
                [s * 0.002, -0.032, 0.03]
            };
            j(
                k,
                (base + 3) as i32,
                format!(
                    "{side}{digit}{}",
                    if f < 4 { "Proximal" } else { "Metacarpal" }
                ),
                origin,
                &mut b,
            );
            let o2: Vec3 = if f < 4 {
                [s * 0.025, -0.032, 0.002]
            } else {
                [s * 0.017, -0.026, 0.019]
            };
            j(
                k + 1,
                k as i32,
                format!(
                    "{side}{digit}{}",
                    if f < 4 { "Intermediate" } else { "Proximal" }
                ),
                o2,
                &mut b,
            );
            let o3: Vec3 = if f < 4 {
                [s * 0.015, -0.018, 0.002]
            } else {
                [s * 0.012, -0.018, 0.011]
            };
            j(
                k + 2,
                (k + 1) as i32,
                format!("{side}{digit}Distal"),
                o3,
                &mut b,
            );
        }
    }
    for (s, base, side) in [(-1.0f64, 69usize, "left"), (1.0, 83, "right")] {
        j(
            base,
            1,
            format!("{side}UpperLeg"),
            [s * 0.078, 0.0, 0.01],
            &mut b,
        );
        j(
            base + 1,
            base as i32,
            format!("{side}LowerLeg"),
            [s * 0.007, -0.415, 0.028],
            &mut b,
        );
        j(
            base + 2,
            (base + 1) as i32,
            format!("{side}Foot"),
            [s * 0.005, -0.42, -0.038],
            &mut b,
        );
        j(
            base + 3,
            (base + 2) as i32,
            format!("{side}Toes"),
            [s * 0.006, -0.05, 0.104],
            &mut b,
        );
    }
    let mut ids = [0usize; 51];
    let mut n = 0;
    for i in 0..87 {
        if b.exported[i] {
            ids[n] = i;
            n += 1;
        }
    }
    assert_eq!(n, 51, "the export set is 51 joints");
    let names = ids.iter().map(|&i| b.labels[i].clone()).collect();
    Rig {
        ids,
        par: b.par,
        t: b.t,
        names,
    }
}

/// `rig.vec(k)`: `T[k] - T[par[k]]`.
pub fn vec(rig: &Rig, k: usize) -> Vec3 {
    let h = rig.par[k] as usize;
    [
        rig.t[k][0] - rig.t[h][0],
        rig.t[k][1] - rig.t[h][1],
        rig.t[k][2] - rig.t[h][2],
    ]
}

/// support.unit for a single vector.
pub fn unit_vec(v: Vec3) -> Vec3 {
    crate::linalg::unit(v)
}

/// support.unit over an axis constant (identity basis rows).
pub fn unit_axis(v: Vec3) -> Vec3 {
    crate::linalg::unit(v)
}

/// Per-frame world skeleton over the exported joints (+ node 0 identity).
/// Only ids rows are populated — the Python dicts never carry more.
#[derive(Clone)]
pub struct Frames {
    pub p: Vec<[Vec3; 87]>,
    pub d: Vec<[Mat3; 87]>,
}

impl Frames {
    pub fn n(&self) -> usize {
        self.p.len()
    }
}

/// `rig.unpack(body, q)` — body (n x 3), q frames x 51 x 4 over ids.
pub fn unpack(rig: &Rig, body: &[[f64; 3]], q: &[[f64; 4]]) -> Frames {
    let n = body.len();
    let mut p = vec![[[0.0; 3]; 87]; n];
    let mut d = vec![[IDENTITY; 87]; n];
    for f in 0..n {
        p[f][1] = body[f];
        d[f][1] = scipy_rot::as_matrix(scipy_rot::from_quat(q[f]));
    }
    for f in 0..n {
        for (col, &k) in rig.ids.iter().enumerate() {
            let h = rig.par[k] as usize;
            // B is identity: D[k] = D[h] @ Q[:,j].
            d[f][k] = mul_mat(
                &d[f][h],
                &scipy_rot::as_matrix(scipy_rot::from_quat(q[f * 51 + col])),
            );
            if k != 1 {
                let off = mv(
                    &d[f][h],
                    [
                        rig.t[k][0] - rig.t[h][0],
                        rig.t[k][1] - rig.t[h][1],
                        rig.t[k][2] - rig.t[h][2],
                    ],
                );
                p[f][k] = [
                    p[f][h][0] + off[0],
                    p[f][h][1] + off[1],
                    p[f][h][2] + off[2],
                ];
            }
        }
    }
    Frames { p, d }
}

/// `rig.chain(body, D)` — positions from per-node rotations, `ids[1:]` only.
pub fn chain(rig: &Rig, body: &[[f64; 3]], d: &[[Mat3; 87]]) -> Vec<[Vec3; 87]> {
    let n = body.len();
    let mut p = vec![[[0.0; 3]; 87]; n];
    for f in 0..n {
        p[f][1] = body[f];
        for &k in rig.ids.iter().skip(1) {
            let h = rig.par[k] as usize;
            let off = mv(
                &d[f][h],
                [
                    rig.t[k][0] - rig.t[h][0],
                    rig.t[k][1] - rig.t[h][1],
                    rig.t[k][2] - rig.t[h][2],
                ],
            );
            p[f][k] = [
                p[f][h][0] + off[0],
                p[f][h][1] + off[1],
                p[f][h][2] + off[2],
            ];
        }
    }
    p
}

/// `rig.pack(D, n)` — local bind-space quaternions per exported id with
/// per-frame sign continuity. `as_quat()` carries no canonicalization
/// (scipy 1.17 default `canonical=False`).
pub fn pack(rig: &Rig, d: &[[Mat3; 87]]) -> Vec<Vec<[f64; 4]>> {
    let n = d.len();
    let mut q = vec![vec![[0.0f64; 4]; 51]; n];
    for f in 0..n {
        for (col, &k) in rig.ids.iter().enumerate() {
            let h = rig.par[k] as usize;
            // A = tr(B[par]) @ tr(D[par]) @ D[k] @ B[k]; B identity.
            // (the products leave no -0.0 behind, so dropping the identities is exact.)
            let a = mul_mat(&tr(&d[f][h]), &d[f][k]);
            q[f][col] = scipy_rot::from_matrix(a);
        }
    }
    // q[1:] *= where(dot(q[1:], q[:-1]) < 0, -1, 1).cumprod(0)[:, :, None]:
    // numpy takes every dot on the rows as they were before the multiply.
    for col in 0..51 {
        let (mut previous, mut sign) = (q[0][col], 1.0);
        for row in &mut q[1..] {
            let raw = row[col];
            let dot: f64 = (0..4).map(|c| previous[c] * raw[c]).sum();
            if dot < 0.0 {
                sign = -sign;
            }
            row[col] = raw.map(|v| v * sign);
            previous = raw;
        }
    }
    q
}

/// `rig.carry_digits` — rotate all 15 world-space digit frames by the same
/// change of palm, so their local curl survives a late wrist edit.
pub fn carry_digits(world: &mut [Mat3; 87], hand: usize, previous: &Mat3) {
    let change = mul_mat_bt(&world[hand], previous);
    for digit in &mut world[hand + 1..hand + 16] {
        *digit = mul_mat(&change, digit);
    }
}

// ---- rig.py / support.py helpers -------------------------------------------

/// `rig.smooth` — gaussian_filter1d(x, s, axis=0, mode='nearest').
pub fn smooth(x: &[f64], s: f64) -> Vec<f64> {
    crate::scipy_ndimage::gaussian_filter1d_nearest(x, s)
}

pub fn aim(x: f64, y: f64, z: f64) -> Vec3 {
    [x, y, z]
}

/// `rig.turn(x=0, y=0, z=0)` — aim(y, z, x) then from_euler('YZX', deg):
/// scipy YZX [y, z, x]; our from_euler_yzx_deg(A, B, C) is YZX [B, C, A],
/// so the argument mapping is the identity.
pub fn turn(x: f64, y: f64, z: f64) -> Mat3 {
    scipy_rot::from_euler_yzx_deg(x, y, z)
}

/// `rig.spin(x, deg)` — rotation matrix of `deg` degrees about axis x.
pub fn spin(x: Vec3, deg: f64) -> Mat3 {
    let u = unit(x);
    let a = [deg * u[0] * RAD, deg * u[1] * RAD, deg * u[2] * RAD];
    scipy_rot::as_matrix(scipy_rot::from_rotvec(a))
}

/// `rig.align(x, y)` per frame. The antiparallel fallback is a GLOBAL check
/// over frames: when any row has 1+c < 1e-8, its `v[:3]` becomes
/// unit(cross(x_row, e_argmin)) while `v[3]` stays ~0 (a 180-degree quat).
pub fn align_frames(x: &[Vec3], y: &[Vec3]) -> Vec<Mat3> {
    let n = x.len();
    let xu: Vec<Vec3> = x.iter().map(|v| unit(*v)).collect();
    let yu: Vec<Vec3> = y.iter().map(|v| unit(*v)).collect();
    let mut v = vec![[0.0f64; 4]; n];
    let mut any_bad = false;
    for f in 0..n {
        let a = cross(xu[f], yu[f]);
        let c = dot3(xu[f], yu[f]);
        v[f] = [a[0], a[1], a[2], 1.0 + c];
        if 1.0 + c < 1e-8 {
            any_bad = true;
        }
    }
    if any_bad {
        for f in 0..n {
            if v[f][3] < 1e-8 {
                let alt = xu[f];
                let axis = argmin3_abs(alt);
                let e = match axis {
                    0 => [1.0, 0.0, 0.0],
                    1 => [0.0, 1.0, 0.0],
                    _ => [0.0, 0.0, 1.0],
                };
                let u = unit(cross(alt, e));
                v[f][0] = u[0];
                v[f][1] = u[1];
                v[f][2] = u[2];
            }
        }
    }
    v.iter()
        .map(|q| scipy_rot::as_matrix(scipy_rot::from_quat(*q)))
        .collect()
}

/// single-frame convenience wrapper.
pub fn align(x: Vec3, y: Vec3) -> Mat3 {
    align_frames(&[x], &[y])[0]
}

fn argmin3_abs(x: Vec3) -> usize {
    let ax = [x[0].abs(), x[1].abs(), x[2].abs()];
    if ax[0] <= ax[1] && ax[0] <= ax[2] {
        0
    } else if ax[1] <= ax[2] {
        1
    } else {
        2
    }
}

/// `rig.basis(z, hint)` — columns [x, y, z].
pub fn basis(z: Vec3, hint: Vec3) -> Mat3 {
    let z = unit(z);
    let hz = dot3(hint, z);
    let y = unit([
        hint[0] - hz * z[0],
        hint[1] - hz * z[1],
        hint[2] - hz * z[2],
    ]);
    let x = cross(y, z);
    // Python np.stack([x, y, z], axis=-1) stores the vectors as COLUMNS:
    // m[i][j] = vec_j[i]. swing() is invariant under the transpose, but
    // mv(basis, v) is not (world-vector vs basis-coordinates).
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

/// `rig.swing(a, b, c, d)` = basis(c, d) @ tr(basis(a, b)).
pub fn swing(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Mat3 {
    mul_mat_bt(&basis(c, d), &basis(a, b))
}

/// `rig.blend(a, b, w)` per frame: a and b are (n,3,3) stacks, w (n,) or a
/// scalar broadcast. Ported elementwise: rotvec(tr(a)@b) * w -> a @ mat.
pub fn blend_frames(a: &[Mat3], b: &[Mat3], w: &[f64]) -> Vec<Mat3> {
    let n = a.len();
    let mut out = Vec::with_capacity(n);
    for f in 0..n {
        let wf = if w.len() == 1 { w[0] } else { w[f] };
        let r = mul_mat(&tr(&a[f]), &b[f]);
        let q = scipy_rot::from_matrix(r);
        let mut rv = scipy_rot::as_rotvec(q);
        for c in rv.iter_mut() {
            *c *= wf;
        }
        out.push(mul_mat(
            &a[f],
            &scipy_rot::as_matrix(scipy_rot::from_rotvec(rv)),
        ));
    }
    out
}

/// `rig.yaw(A)` — np.unwrap(arctan2(A[...,0,2], A[...,2,2]))/rad.
pub fn yaw(a: &[Mat3]) -> Vec<f64> {
    let mut v: Vec<f64> = a.iter().map(|m| m[0][2].atan2(m[2][2])).collect();
    unwrap_axis0(&mut v);
    v.iter().map(|x| x / RAD).collect()
}

/// `rig.pitch(A)` — degrees.
pub fn pitch(a: &Mat3) -> f64 {
    -a[1][2].clamp(-1.0, 1.0).asin() / RAD
}

/// `rig.side(A)` — degrees.
pub fn side(a: &Mat3) -> f64 {
    a[1][0].clamp(-1.0, 1.0).asin() / RAD
}

/// `rig.flex(p, k)` — interior angle at k.
pub fn flex(p: &[Vec3; 87], k: usize) -> f64 {
    let u = unit([
        p[k][0] - p[k - 1][0],
        p[k][1] - p[k - 1][1],
        p[k][2] - p[k - 1][2],
    ]);
    let v = unit([
        p[k + 1][0] - p[k][0],
        p[k + 1][1] - p[k][1],
        p[k + 1][2] - p[k][2],
    ]);
    dot3(u, v).clamp(-1.0, 1.0).acos() / RAD
}

/// `rig.palm(p, w)`.
pub fn palm(p: &[Vec3; 87], w: usize) -> Vec3 {
    let mut o = [0.0; 3];
    for c in 0..3 {
        o[c] = p[w][c] * 0.27
            + 0.73 * ((p[w + 1][c] + p[w + 4][c] + p[w + 7][c] + p[w + 10][c]) * 0.25);
    }
    o
}

/// `rig.sole(p, D, w)` — heel + lateral ball proxies (2 rows).
pub fn sole(p: &[Vec3; 87], d: &[Mat3; 87], w: usize, rig: &Rig) -> [Vec3; 2] {
    let heel = mv(&d[w], [0.0, -rig.t[w][1] + 0.002, -0.028]);
    let ball = mv(&d[w + 1], [0.0, -rig.t[w + 1][1] + 0.002, 0.012]);
    [
        [p[w][0] + heel[0], p[w][1] + heel[1], p[w][2] + heel[2]],
        [
            p[w + 1][0] + ball[0],
            p[w + 1][1] + ball[1],
            p[w + 1][2] + ball[2],
        ],
    ]
}

/// `actor.mass_estimate` — visual balance diagnostic.
pub fn mass_estimate(p: &[Vec3; 87], d: &[Mat3; 87]) -> Vec3 {
    let pelvis = p[1];
    let shoulder = [
        (p[6][0] + p[32][0]) * 0.5,
        (p[6][1] + p[32][1]) * 0.5,
        (p[6][2] + p[32][2]) * 0.5,
    ];
    let head_off = mv(&d[5], [0.0, 0.051, 0.021]);
    let head = [
        p[5][0] + head_off[0],
        p[5][1] + head_off[1],
        p[5][2] + head_off[2],
    ];
    let mut total = [0.0; 3];
    for c in 0..3 {
        total[c] = (0.55 * pelvis[c] + 0.45 * shoulder[c]) * 0.47 + 0.075 * head[c];
    }
    for (w, k) in [(9usize, 69usize), (35, 83)] {
        let a = p[w - 2];
        let b = p[w - 1];
        let c = p[w];
        let f6 = p[w + 6];
        for i in 0..3 {
            total[i] += 0.026 * (0.57 * a[i] + 0.43 * b[i])
                + 0.016 * (0.57 * b[i] + 0.43 * c[i])
                + 0.006 * (c[i] * 0.38 + f6[i] * 0.62);
        }
        let pk = p[k];
        let pk1 = p[k + 1];
        let pk2 = p[k + 2];
        let pk3 = p[k + 3];
        for i in 0..3 {
            let leg = 0.66 * (0.58 * pk[i] + 0.42 * pk1[i])
                + 0.27 * (0.57 * pk1[i] + 0.43 * pk2[i])
                + 0.07 * ((pk2[i] + pk3[i]) * 0.5);
            total[i] += 0.1795 * leg;
        }
    }
    total
}

/// `actor.arch(t, start, end)`.
pub fn arch(t: f64, start: f64, end: f64) -> f64 {
    let u = ((t - start) / (end - start)).clamp(0.0, 1.0);
    64.0 * u.powf(3.0) * (1.0 - u).powf(3.0)
}

/// `support.val(key, x)` = 2*key + .9*bound(x).
pub fn val(key: f64, x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|v| 2.0 * key + 0.9 * v.clamp(0.0, 1.0))
        .collect()
}

/// `format.rows` — np.round(x, 6).
pub fn rows_round6(vals: &[Vec<f64>]) -> Vec<Vec<f64>> {
    vals.iter()
        .map(|r| r.iter().map(|x| np_round(*x, 6)).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matches_the_table_upstream_ships() {
        let shipped: serde_json::Value =
            serde_json::from_slice(include_bytes!("../assets/rig.json")).unwrap();
        let rig = build();
        assert_eq!(shipped["ids"], json!(rig.ids.to_vec()));
        assert_eq!(shipped["parent"], json!(rig.par.to_vec()));
        let rest = rig.t.map(|p| p.map(|c| np_round(c, 6)));
        assert_eq!(shipped["rest"], json!(rest.to_vec()));
        assert_eq!(shipped["names"], json!(rig.names));
        assert_eq!(shipped["bind"], json!(vec![[0.0, 0.0, 0.0, 1.0]; 87]));
    }
}
