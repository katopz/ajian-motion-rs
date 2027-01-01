//! `movement/stride/balance.py`: one banded least-squares correction of pelvis,
//! rolling ankles and both knees, with every instant tied to its neighbours.

use super::feet::rocker;
use super::kernels::Band;
use super::state::{Col, Foot, Gait, State};
use super::vectors::{
    add, body, bone, ease, length, limit, mix, rest, ry, scale, smooth, smoother, softplus, sub,
    turned, unit, World, EY, EZ,
};
use crate::linalg::{dot3, mv, Mat3, Vec3};
use crate::rig;

/// Unknowns per frame: root up and forward, then a (left, right) pair each of
/// foot roll, ankle lift, ankle step and knee bend.
const D: usize = 10;

/// The smoothness prior: unit weight, plus first and second differences.
fn normal_matrix(n: usize, hz: f64) -> Band {
    const SLOPE: [f64; D] = [
        0.051, 0.064, 0.047, 0.047, 0.034, 0.034, 0.044, 0.044, 0.050, 0.050,
    ];
    const CURVE: [f64; D] = [
        0.038, 0.052, 0.038, 0.038, 0.029, 0.029, 0.031, 0.031, 0.049, 0.049,
    ];
    smoothness(n, hz, SLOPE, CURVE)
}

pub(super) fn smoothness<const N: usize>(
    n: usize,
    hz: f64,
    slope: [f64; N],
    curve: [f64; N],
) -> Band {
    let mut bands = Band::new(n * N, 2 * N + 1);
    for c in 0..n * N {
        *bands.at(0, c) = 1.0;
    }
    for (scales, stencil) in [(slope, &[1.0, -1.0][..]), (curve, &[1.0, -2.0, 1.0][..])] {
        let order = stencil.len() - 1;
        for (i, v) in stencil.iter().enumerate() {
            for (j, u) in stencil.iter().enumerate().skip(i) {
                for c in 0..(n - order) * N {
                    let weight = (scales[c % N] * hz).powi(2 * order as i32);
                    *bands.at((j - i) * N, i * N + c) += weight * v * u;
                }
            }
        }
    }
    bands
}

/// One foot's fixed inputs. The `d*` columns are metres or radians per unit
/// of coefficient.
struct Limb {
    hip: Vec<Vec3>,
    a: f64,
    b: f64,
    da: Col,
    db: Col,
    dz: Col,
    dy: Col,
    dk: Col,
    fwd: Vec<Vec3>,
    h: Col,
    z: Col,
    raw: Vec<Vec3>,
    p: Col,
    toe: Col,
    knee: Col,
}

fn prepare(a: &State, f: &Foot, hip: &[Mat3], j: usize) -> Limb {
    let v = &a.runs;
    let runs = a.p.kinetic() && v.iter().any(|v| *v > 0.0);
    // A lifted foot may roll more easily than one flat on the floor.
    let release = a.col(|i| ease(f.phase[i], 0.37 - 0.12 * v[i], 0.535 - 0.205 * v[i]));
    let contact = &f.p;
    #[cfg(feature = "skills-move")]
    let contact = f.terrain.as_ref().map_or(contact, |g| &g.relative_pitch);
    let da = a.col(|i| {
        let flex = ease(contact[i], 0.007, 0.205) * release[i];
        (0.26 * (1.0 - f.lock[i]) + 0.97 * flex) * (0.126 + 0.047 * v[i])
            + ease(-contact[i], 0.01, 0.229) * 0.049
    });
    let db = a.col(|i| {
        let late = ease(f.phase[i], 0.543 - 0.184 * v[i], 0.678 - 0.161 * v[i]);
        let hinge = 1.0 - release[i] * (1.0 - late) * ease(contact[i], 0.05, 0.265);
        da[i] * if runs { mix(hinge, 1.0, v[i]) } else { hinge }
    });
    let mut limb = Limb {
        hip: hip.iter().map(|h| mv(h, bone(j))).collect(),
        a: length(bone(j + 1)),
        b: length(bone(j + 2)),
        da,
        db,
        dz: a.col(|i| (0.016 + 0.055 * v[i]) * (1.0 - f.lock[i])),
        dy: a.col(|i| {
            let free = 0.20 * (1.0 - f.lock[i]) + 0.80 * ease(f.lift[i], 0.002, 0.045);
            (0.014 + 0.044 * v[i]) * free
        }),
        dk: a.col(|i| (0.050 + 0.022 * v[i]) * (0.76 + 0.35 * (1.0 - f.lock[i]))),
        fwd: f.yaw.iter().map(|y| mv(&ry(*y), EZ)).collect(),
        h: vec![],
        z: vec![],
        raw: f.ank.clone(),
        p: f.p.clone(),
        toe: f.toe.clone(),
        knee: f.bend.clone(),
    };
    (limb.h, limb.z) = (0..a.n()).map(|i| rocker(&a.p, f.p[i], f.toe[i])).unzip();
    // Near a route's terminal footprint the knee absorbs the residual.
    if let Some(explicit) = &f.explicit {
        let free = smooth(
            &a.col(|i| explicit[i] * ease(f.lift[i], 0.002, 0.024)),
            0.047 * a.p.hz,
        );
        for i in 0..a.n() {
            limb.dy[i] *= 1.0 - 0.624 * free[i];
            limb.dk[i] *= 1.0 + 0.73 * free[i];
            limb.dz[i] *= 1.0 - 0.33 * free[i];
        }
    }
    #[cfg(feature = "skills-move")]
    if let Some(ground) = &f.terrain {
        for i in 0..a.n() {
            let delta = ground.roughness[i];
            limb.da[i] *= 0.49 - 0.23 * delta;
            limb.db[i] *= 0.49 - 0.23 * delta;
            limb.dk[i] *= 1.0 + 0.65 * delta;
            limb.dk[i] *= 1.0 - 0.68 * ground.flexion_keep[i];
            limb.fwd[i][1] = ground.gradient[i];
        }
    }
    limb
}

/// `(foot pitch, toe pitch, ankle, knee)` of side `idx` under coefficients `x`.
fn patch(gait: &Gait, d: &Limb, i: usize, x: &[f64], idx: usize) -> (f64, f64, Vec3, f64) {
    let (ang, up, step, bend) = (x[2 + idx], x[4 + idx], x[6 + idx], x[8 + idx]);
    let p = d.p[i] + d.da[i] * ang;
    let b = d.toe[i] + d.db[i] * ang;
    let (h, z) = rocker(gait, p, b);
    let th = (h - d.h[i]) + up * d.dy[i];
    let tz = (z - d.z[i]) + step * d.dz[i];
    let ank = add(add(d.raw[i], scale(EY, th)), scale(d.fwd[i], tz));
    (p, b, ank, d.knee[i] + d.dk[i] * bend)
}

/// Hip to ankle distance at a knee flexion.
fn span(a: f64, b: f64, knee: f64) -> f64 {
    (a * a + b * b + 2.0 * a * b * knee.cos()).sqrt()
}

pub fn joint_solve(a: &mut State, feet: &mut [Foot; 2], hip: &[Mat3]) {
    let n = a.n();
    let v = a.runs.clone();
    let up: Vec<Vec3> = v.iter().map(|v| scale(EY, 0.0075 + 0.005 * v)).collect();
    let ahead: Vec<Vec3> = (0..n)
        .map(|i| scale(mv(&a.r[i], EZ), 0.0065 + 0.008 * v[i]))
        .collect();
    let base: Vec<Vec3> = (0..n)
        .map(|i| {
            let b = add(a.path[i], turned(&a.r[i], a.sway[i], 0.0, a.depth[i]));
            [b[0], a.desired[i] + a.path[i][1], b[2]]
        })
        .collect();
    let limbs = [prepare(a, &feet[0], hip, 69), prepare(a, &feet[1], hip, 83)];
    let prior = normal_matrix(n, a.p.hz);
    let mut x = vec![0.0; n * D];
    let root_at = |x: &[f64], i: usize| {
        add(
            add(base[i], scale(up[i], x[i * D])),
            scale(ahead[i], x[i * D + 1]),
        )
    };
    for pass in 0..5 {
        let mut lhs = prior.clone();
        let mut rhs = vec![0.0; n * D];
        for i in 0..n {
            let xi = &x[i * D..(i + 1) * D];
            let root = root_at(&x, i);
            let tol = 0.00073 + 0.0006 * v[i];
            for (k, u) in limbs.iter().enumerate() {
                let (p, b, ank, knee) = patch(&a.p, u, i, xi, k);
                let limb = sub(sub(ank, root), u.hip[i]);
                let direction = unit(limb);
                let real = span(u.a, u.b, knee);
                let err = length(limb) - real;
                let forward = dot3(direction, u.fwd[i]);
                let eps = 0.00025;
                let (h1, z1) = rocker(&a.p, p + u.da[i] * eps, b + u.db[i] * eps);
                let (h0, z0) = rocker(&a.p, p - u.da[i] * eps, b - u.db[i] * eps);
                let mut row = [0.0; D];
                row[0] = -dot3(direction, up[i]);
                row[1] = -dot3(direction, ahead[i]);
                row[2 + k] = ((h1 - h0) * direction[1] + (z1 - z0) * forward) / (2.0 * eps);
                row[4 + k] = u.dy[i] * direction[1];
                row[6 + k] = u.dz[i] * forward;
                row[8 + k] = u.a * u.b * knee.sin() / real * u.dk[i];
                let value = row.iter().zip(xi).map(|(a, x)| a * x).sum::<f64>() - err;
                let row = row.map(|r| r / tol);
                for c in 0..D {
                    rhs[i * D + c] += row[c] * (value / tol);
                    for d in c..D {
                        *lhs.at(d - c, i * D + c) += row[c] * row[d];
                    }
                }
            }
        }
        let y = lhs.solve(rhs);
        let rate = if pass < 2 { 0.72 } else { 0.87 };
        for (x, y) in x.iter_mut().zip(y) {
            *x = mix(*x, y, rate);
        }
    }
    let mut root: Vec<Vec3> = (0..n).map(|i| root_at(&x, i)).collect();
    let mut floor = vec![f64::NEG_INFINITY; n];
    for (k, (f, u)) in feet.iter_mut().zip(&limbs).enumerate() {
        for i in 0..n {
            let (p, b, ank, knee) = patch(&a.p, u, i, &x[i * D..(i + 1) * D], k);
            // What is left of the support error resolves along the whole leg.
            let knee = limit(knee, 0.113 + 0.054 * v[i], 2.64, 0.026);
            let top = add(root[i], u.hip[i]);
            // Upstream measures the direction before adding the hip back.
            let direction = unit(sub(sub(ank, root[i]), u.hip[i]));
            f.ank[i] = add(top, scale(direction, span(u.a, u.b, knee)));
            f.p[i] = p;
            f.toe[i] = b;
            let height = rocker(&a.p, p, b).0;
            #[cfg(feature = "skills-move")]
            let height = if let Some(ground) = &mut f.terrain {
                ground.newbend[i] = knee;
                height + ground.y_under[i]
            } else {
                height
            };
            floor[i] = floor[i].max(height - f.ank[i][1]);
        }
    }
    let rise: Col = floor
        .iter()
        .map(|f| 0.0011 * softplus(f / 0.0011))
        .collect();
    let rise = smooth(&rise, a.p.hz * 0.026);
    for i in 0..n {
        root[i][1] += rise[i];
        feet[0].ank[i][1] += rise[i];
        feet[1].ank[i][1] += rise[i];
    }
    a.root = root;
}

/// Share a small vertical correction between the takeoff and landing frames of
/// a sprint, whose mass centre can otherwise crest too abruptly.
pub fn flight_height(root: &[Vec3], r: &World, power: &[f64], hz: f64) -> Col {
    let rig = body();
    let n = root.len();
    let p = rig::chain(rig, root, r);
    let mut height = vec![0.0; n];
    let mut sigma = vec![0.0; n];
    for i in 0..n {
        height[i] = rig::mass_estimate(&p[i], &r[i])[1];
        let mut clearance = f64::INFINITY;
        for ankle in [71, 85] {
            let toe = ankle + 1;
            let tip = p[i][toe][1] + mv(&r[i][toe], [0.0, 0.002 - rest(toe)[1], 0.06])[1];
            let sole = rig::sole(&p[i], &r[i], ankle, rig);
            clearance = clearance.min(sole[0][1]).min(sole[1][1]).min(tip);
        }
        sigma[i] = 0.0002 + 0.0038 * smoother(clearance, 0.002, 0.017);
    }
    let damping = (0.021 * hz) * (0.021 * hz);
    // One row per interior frame: `diff(x, 2)` weights and targets.
    let (mut curvature, mut rhs) = (vec![0.0; n - 2], vec![0.0; n - 2]);
    for i in 0..n - 2 {
        let q = hz * hz * sigma[i + 1] / 3.4;
        let inertial = q * q * power[i + 1];
        curvature[i] = inertial + damping * damping;
        let bend = (height[i + 2] - height[i + 1]) - (height[i + 1] - height[i]);
        rhs[i] = inertial * (-9.81 / (hz * hz) - bend);
    }
    let mut band = Band::new(n, 3);
    let mut b = vec![0.0; n];
    for i in 0..n {
        let hold = 0.004 / sigma[i];
        *band.at(0, i) += hold * hold;
        if i + 1 < n {
            *band.at(0, i + 1) += damping;
            *band.at(0, i) += damping;
            *band.at(1, i) -= damping;
        }
    }
    for (i, c) in curvature.iter().enumerate() {
        *band.at(0, i) += c;
        *band.at(0, i + 1) += 4.0 * c;
        *band.at(0, i + 2) += c;
        *band.at(1, i) -= 2.0 * c;
        *band.at(1, i + 1) -= 2.0 * c;
        *band.at(2, i) += c;
        // `np.diff(np.pad(rhs, 2), 2)`: the transposed second difference.
        b[i] += rhs[i];
        b[i + 1] -= 2.0 * rhs[i];
        b[i + 2] += rhs[i];
    }
    band.solve(b)
        .iter()
        .map(|c| 0.014 * (c / 0.014).tanh())
        .collect()
}
