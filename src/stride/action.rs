//! Shared world-space controls for contact, redirection and recovery.
use super::{
    feet, phase, pose,
    signal::{interp, interp3, interpolate, maximum_filter},
    skill_walk,
    state::{Col, Foot},
    vectors::*,
};
use crate::{
    format::AjianError,
    linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3},
    rig,
};
use serde_json::json;

pub(super) fn envelope(x: &[f64], width: f64, eps: f64) -> Col {
    let ramp: Col = x.iter().map(|a| eps * softplus(a / eps)).collect();
    let dec = smooth(
        &maximum_filter(&ramp, ((0.743 * width).round_ties_even() as usize).max(1)),
        width * 0.517,
    );
    let k = 0.41 * eps;
    dec.iter()
        .zip(x)
        .map(|(v, a)| v + k * softplus((a - v) / k))
        .collect()
}
pub(super) fn knot(t: &[f64], pairs: &[(f64, f64)], sigma: f64) -> Col {
    let p: Vec<_> = pairs.iter().map(|&(x, y)| [x, y]).collect();
    smooth(&interpolate(t, &p, 0.), sigma)
}
fn at(x: &[f64], i: usize) -> f64 {
    if x.len() == 1 {
        x[0]
    } else {
        x[i]
    }
}
pub(super) fn combine_rot(a: &[Mat3], b: &[Mat3], w: &[f64]) -> Vec<Mat3> {
    let mut prev = [0.; 3];
    let mut high = false;
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(i, (x, y))| {
            let mut d = rotvec(&mul_mat(&tr(x), y));
            let near = length(d) > std::f64::consts::PI - 1.05;
            if near && high {
                let alt = sub(d, scale(unit(d), PI2));
                if length(sub(alt, prev)) < length(sub(d, prev)) {
                    d = alt
                }
            }
            high = near;
            prev = d;
            mul_mat(x, &expv(scale(d, at(w, i))))
        })
        .collect()
}
pub(super) fn soften(r: &[Mat3], sigma: f64) -> Vec<Mat3> {
    if sigma < 0.075 {
        return r.to_vec();
    }
    let rows: [Vec<Vec3>; 3] =
        std::array::from_fn(|j| smooth3(&r.iter().map(|m| m[j]).collect::<Vec<_>>(), sigma));
    r.iter()
        .enumerate()
        .map(|(i, m)| {
            let q = mul_mat(&tr(m), &[rows[0][i], rows[1][i], rows[2][i]]);
            mul_mat(
                m,
                &expv(scale(
                    [q[2][1] - q[1][2], q[0][2] - q[2][0], q[1][0] - q[0][1]],
                    0.5,
                )),
            )
        })
        .collect()
}
#[allow(clippy::too_many_arguments)]
pub(super) fn spine(
    h: f64,
    pitch: f64,
    hip_pitch: f64,
    hip_yaw: f64,
    twist: f64,
    hip_roll: f64,
    shoulders: f64,
    side: f64,
    view: f64,
    gaze: f64,
    head_roll: f64,
    arch: f64,
) -> [Mat3; 87] {
    let mut r = [rig::IDENTITY; 87];
    let bend = limit(
        (pitch - 0.522 * hip_pitch - 0.052) / 0.478,
        -0.723,
        1.252,
        0.028,
    );
    let rib = pitch * 0.723 + 0.075 + arch;
    let s = limit((-side - 0.515 * hip_roll) / 0.485, -0.612, 0.612, 0.021);
    let rot = |yaw, p, z| mul_mat(&ry(yaw), &xyz(p, 0., z));
    r[1] = rot(h + hip_yaw, hip_pitch, hip_roll);
    r[2] = rot(h + mix(hip_yaw, twist, 0.54), bend, s);
    r[3] = rot(h + twist * 0.942, rib, shoulders * 0.76 - side * 0.18);
    r[4] = rot(
        h + gaze * 0.66 + 0.20 * twist,
        0.47 * view + 0.33 * rib + 0.028,
        shoulders * 0.241 + head_roll * 0.41,
    );
    r[5] = rot(h + gaze, view, head_roll);
    for (sign, j) in [(-1., 6), (1., 32)] {
        r[j] = rot(h + twist - sign * 0.014, rib, shoulders);
    }
    r
}
#[allow(clippy::too_many_arguments)]
pub(super) fn arm_vectors(
    r: &mut World,
    s: f64,
    h: &[f64],
    upper: &[Vec3],
    lower: &[Vec3],
    wrist_flex: &[f64],
    twist: &[f64],
    curl: &[f64],
    clavicle: &[f64],
    clav_lift: &[f64],
) {
    let j = if s < 0. { 7 } else { 33 };
    let a = pose::ray(0., s * 0.147);
    let b = pose::ray(0.339, s * 0.158);
    let u = pose::arm_axis(a, bone(j + 1), 0., s, 0.19);
    let v = pose::arm_axis(b, bone(j + 2), 0.339, s, 0.262);
    let hand = pose::hand_basis(s, 0.270, 0.121, -0.081);
    let mut turn = Col::with_capacity(r.len());
    for (i, row) in r.iter_mut().enumerate() {
        let up = unit(upper[i]);
        let lo = unit(lower[i]);
        row[j] = mul_mat(&align(a, up), &u);
        row[j + 1] = mul_mat(&align(b, lo), &v);
        let axis = unit(up);
        let project = |x| sub(x, scale(axis, dot3(x, axis)));
        let needed = project(lo);
        let adjacent = project(mv(&mul_mat(&row[j], &tr(&u)), b));
        let yaw = dot3(axis, cross(adjacent, needed)).atan2(dot3(adjacent, needed));
        turn.push(0.776 * (yaw / 0.95).tanh() * ease(length(needed), 0.14, 0.45));
    }
    let turn = smooth(&turn, 1.8);
    for (i, row) in r.iter_mut().enumerate() {
        let heading = ry(at(h, i));
        row[j] = mul_mat(
            &heading,
            &mul_mat(&expv(scale(unit(upper[i]), turn[i])), &row[j]),
        );
        row[j + 1] = mul_mat(
            &heading,
            &mul_mat(&expv(scale(unit(lower[i]), -s * at(twist, i))), &row[j + 1]),
        );
        row[j + 2] = mul_mat(
            &mul_mat(&mul_mat(&row[j + 1], &tr(&v)), &hand),
            &xyz(-at(wrist_flex, i), 0., 0.),
        );
        row[j - 1] = mul_mat(
            &row[j - 1],
            &xyz(0., -s * at(clavicle, i), s * at(clav_lift, i)),
        );
    }
    let grip: Col = (0..r.len()).map(|i| at(curl, i)).collect();
    pose::fingers(r, j + 2, s, &grip);
}
#[derive(Clone, Default)]
pub(super) struct Anchor {
    pub ank: Vec<Vec3>,
    pub p: Col,
    pub toe: Col,
    pub yaw: Col,
    pub pole: Col,
    pub custom_pole: Option<Vec<Vec3>>,
}
#[cfg(feature = "skills-interaction")]
impl Anchor {
    /// The part of a solved foot that the leg solver reads again.
    pub fn from_foot(f: &Foot, window: std::ops::Range<usize>) -> Self {
        let col = |x: &Col| x[window.clone()].to_vec();
        Self {
            ank: f.ank[window.clone()].to_vec(),
            p: col(&f.p),
            toe: col(&f.toe),
            yaw: col(&f.yaw),
            pole: col(&f.pole),
            custom_pole: None,
        }
    }
}
pub(super) fn legs_from_anchors(
    root: &mut [Vec3],
    r: &mut World,
    feet: &[Anchor; 2],
    hz: f64,
    min_angle: f64,
    soft: f64,
    heading: Option<&[f64]>,
) -> Col {
    let caps = [69, 83].map(|j| {
        let a = length(bone(j + 1));
        let b = length(bone(j + 2));
        a * a + b * b + 2. * a * b * min_angle.cos()
    });
    let bounds: Col = root
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let slack = [0, 1].map(|k| {
                let d = sub(add(p, mv(&r[i][1], bone(69 + 14 * k))), feet[k].ank[i]);
                (caps[k] - d[0] * d[0] - d[2] * d[2]).max(0.015).sqrt() - d[1]
            });
            -feet::smoother_min(&slack, 0.0016)
        })
        .collect();
    let pay = envelope(&bounds, hz * soft, 0.0022);
    for (i, row) in r.iter_mut().enumerate() {
        root[i][1] -= pay[i];
        let h = heading.map_or(0., |v| at(v, i));
        for (j, f) in [69, 83].into_iter().zip(feet) {
            let hip = add(root[i], mv(&row[1], bone(j)));
            let hint = f
                .custom_pole
                .as_ref()
                .map_or_else(|| mv(&ry(h + f.pole[i]), EZ), |v| v[i]);
            feet::place_leg(
                row, j, hip, hint, h, f.ank[i], f.pole[i], f.yaw[i], f.p[i], f.toe[i],
            );
        }
    }
    pay
}
pub(super) fn fk(rows: &[Vec<f64>]) -> (Vec<[Vec3; 87]>, World) {
    let roots: Vec<Vec3> = rows.iter().map(|x| [x[0], x[1], x[2]]).collect();
    let qs: Vec<_> = rows
        .iter()
        .flat_map(|x| x[3..].as_chunks::<4>().0.iter().copied())
        .collect();
    let f = rig::unpack(body(), &roots, &qs);
    (f.p, f.d)
}
pub(super) fn from_world(root: &[Vec3], r: &World) -> Vec<Vec<f64>> {
    root.iter()
        .zip(rig::pack(body(), r))
        .map(|(p, q)| p.iter().chain(q.iter().flatten()).copied().collect())
        .collect()
}
pub(super) fn mirror(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (_, mut r) = fk(rows);
    let roots: Vec<_> = rows.iter().map(|x| [-x[0], x[1], x[2]]).collect();
    for row in &mut r {
        for i in 6..25 {
            row.swap(i, i + 26);
        }
        for i in 69..73 {
            row.swap(i, i + 14);
        }
        for m in row {
            for j in 1..3 {
                m[0][j] *= -1.;
                m[j][0] *= -1.;
            }
        }
    }
    from_world(&roots, &r)
}
#[derive(Clone)]
pub(super) struct Stride {
    pub root: Vec<Vec3>,
    pub p: Vec<[Vec3; 87]>,
    pub r: World,
    pub feet: [StrideFoot; 2],
    pub path: Vec<Vec3>,
    pub phase: Col,
    pub h: Col,
    pub rate: Col,
}
#[derive(Clone)]
pub(super) struct StrideFoot {
    #[cfg(feature = "skills-air")]
    pub phase: Col,
    pub p: Col,
    pub toe: Col,
    pub yaw: Col,
    pub pole: Col,
    pub lift: Col,
    pub lock: Col,
}
pub(super) fn from_solved(
    solved: pose::Solved,
    feet: [Foot; 2],
    offset: Vec3,
    phase0: f64,
) -> Stride {
    let mut rows = solved.rows();
    let a = solved.a;
    let w = a.window;
    let root = rows
        .iter_mut()
        .map(|x| {
            let p = add([x[0], x[1], x[2]], offset);
            x[..3].copy_from_slice(&p);
            p
        })
        .collect();
    let (p, r) = fk(&rows);
    let path = a.path[w.clone()].iter().map(|&x| add(x, offset)).collect();
    let phase = a.phi[w.clone()].iter().map(|x| x - phase0).collect();
    let col = |x: Col| x[w.clone()].to_vec();
    let feet = feet.map(|f| StrideFoot {
        #[cfg(feature = "skills-air")]
        phase: col(f.phase),
        p: col(f.p),
        toe: col(f.toe),
        yaw: col(f.yaw),
        pole: col(f.pole),
        lift: col(f.lift),
        lock: col(f.lock),
    });
    Stride {
        root,
        p,
        r,
        feet,
        path,
        phase,
        h: col(a.h),
        rate: col(a.v),
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn stride_at(
    t: &[f64],
    phase: f64,
    speed: f64,
    hz: f64,
    seed: u64,
    angular: &[[f64; 2]],
    rates: &[[f64; 2]],
    arm: f64,
    life: f64,
    cadence: &[[f64; 2]],
) -> Result<Stride, AjianError> {
    let shift = |pairs: &[[f64; 2]]| {
        pairs
            .iter()
            .map(|x| [x[0] - t[0], x[1]])
            .collect::<Vec<_>>()
    };
    let cfg = json!({"seconds":t[t.len()-1]-t[0],"speed":speed,"phase":0.,"seed":seed,"arm":arm,"life":life,"version":"D_multi","hz":hz,"gait":"mix","angles":shift(angular),"speeds":shift(rates)});
    let mut g = skill_walk::gait(&cfg)?;
    let intervals = shift(cadence);
    let first = phase::timeline_at(g.clone(), &intervals)?;
    g.phase = (phase - interp(0., t, &first.phi[first.window])).rem_euclid(1.);
    let (solved, feet) = pose::render_with_feet(phase::timeline_at(g, &intervals)?);
    let offset = scale(interp3(0., t, &solved.a.path[solved.a.window.clone()]), -1.);
    Ok(from_solved(solved, feet, offset, 0.))
}

#[cfg(feature = "skills-air")]
pub(super) fn near_rotation(m: Mat3) -> Mat3 {
    let (u, _, v) = crate::linalg::svd_jacobi(&m.map(|row| row.to_vec()));
    let mut out: Mat3 =
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| u[i][k] * v[k][j]).sum()));
    if dot3(out[0], cross(out[1], out[2])) < 0. {
        for (row, left) in out.iter_mut().zip(u) {
            for (x, right) in row.iter_mut().zip(&v[2]) {
                *x -= 2. * left[2] * right;
            }
        }
    }
    out
}

#[cfg(feature = "skills-air")]
#[allow(clippy::too_many_arguments)]
pub(super) fn rung_stride(
    t: &[f64],
    phase: f64,
    speed: f64,
    hz: f64,
    seed: u64,
    origin: Vec3,
    angular: &[[f64; 2]],
    rates: &[[f64; 2]],
    arm: f64,
    life: f64,
    mixed: bool,
) -> Result<Stride, AjianError> {
    let shift = |keys: &[[f64; 2]]| keys.iter().map(|[x, y]| [x - t[0], *y]).collect::<Vec<_>>();
    let style = if mixed {
        "mix"
    } else if speed > 1.84 {
        "run"
    } else {
        "walk"
    };
    let mut g = skill_walk::gait(
        &json!({"seconds":t[t.len()-1]-t[0],"speed":speed,"phase":0.,"seed":seed,"arm":arm,"life":life,"version":"D_multi","hz":hz,"gait":style,"angles":shift(angular),"speeds":shift(rates)}),
    )?;
    let first = phase::timeline_at(g.clone(), &[])?;
    g.phase = (phase - interp(0., t, &first.phi[first.window])).rem_euclid(1.);
    let (solved, feet) = pose::render_with_feet(phase::timeline_at(g, &[])?);
    let offset = sub(
        origin,
        interp3(0., t, &solved.a.path[solved.a.window.clone()]),
    );
    Ok(from_solved(solved, feet, offset, 0.))
}
