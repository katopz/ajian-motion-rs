//! `movement/stride/arms.py`: the running-specific elbow, forearm and palm
//! response, regressed on the arm swing.

use super::signal::{gradient, Ends, Spline};
use super::state::{Col, State};
use super::vectors::{
    add, align, angle, basis, blend, bone, ease, expv, leg, length, limit, mix, ry, scale, smooth,
    smooth_rows, sub, unit, World, EX, PI2,
};
use super::weights::group;
use super::Detail;
use crate::linalg::{cross, dot3, mul_mat, mul_mat_bt, mv, Mat3, Vec3};
use std::sync::OnceLock;

/// The regressors of one frame shared by both fits.
#[derive(Clone, Copy, Default)]
struct Swing {
    v: f64,
    up: f64,
    low: f64,
    lean: f64,
    pc: f64,
    d_arm: f64,
    d_fore: f64,
    rate: f64,
    stance: f64,
}

/// Added by the palm fit.
struct Reach {
    ua: f64,
    la: f64,
    elbow: f64,
    chain: Vec3,
    dz: f64,
}

fn flat_features(d: &Swing) -> Vec<f64> {
    let v = (d.v - 3.52) / 1.44;
    let u = d.up + 0.37;
    let b = d.low - 1.03;
    let z = d.lean - 0.121;
    let y = d.pc;
    let (du, db) = (d.d_arm, d.d_fore);
    vec![
        v,
        u,
        b,
        z,
        y,
        du,
        db,
        d.rate,
        d.stance,
        v * v,
        u * u,
        b * b,
        du * du,
        db * db,
        u * v,
        b * v,
        z * u,
        y * u,
        y * b,
        y * db,
        u * du,
        b * db,
        v * db,
        u * b,
        d.low.cos(),
        d.low.sin(),
    ]
}

fn all_features(d: &Swing, e: &Reach) -> Vec<f64> {
    let mut x = flat_features(d);
    x.extend([
        e.ua,
        e.la,
        e.elbow,
        e.chain[2],
        e.chain[0],
        e.chain[1],
        e.dz,
        e.la * e.la,
        e.la * d.low,
        e.la * d.up,
        e.chain[1] * d.up,
        e.ua * d.up,
    ]);
    x
}

/// `regression(x, fit)`: standardised, clipped inputs and an intercept.
fn regression(x: &[f64], fit: [&[f64]; 3]) -> Vec<f64> {
    let [centre, spread, weight] = fit;
    let width = weight.len() / (x.len() + 1);
    let mut out = weight[x.len() * width..].to_vec();
    for (i, x) in x.iter().enumerate() {
        let z = ((x - centre[i]) / spread[i]).clamp(-3.2, 3.2);
        for (o, w) in out.iter_mut().zip(&weight[i * width..]) {
            *o += z * w;
        }
    }
    out
}

fn fit(name: &str) -> [&'static [f64]; 3] {
    let g = group("arms");
    ["xc", "xs", "weight"].map(|k| g.vec(&format!("{name}{k}")))
}

/// Shaft and palm normal of the rest hand.
fn anchors(s: f64) -> (Vec3, Vec3) {
    let w = if s < 0.0 { 9 } else { 35 };
    let shaft = unit(add(bone(w + 4), bone(w + 7)));
    let wide = unit(sub(bone(w + 1), bone(w + 10)));
    (shaft, scale(unit(cross(wide, shaft)), -s))
}

fn medial_up(side: f64, fore: Vec3) -> (Vec3, Vec3) {
    let d = scale(EX, -side);
    let lead = unit(sub(d, scale(fore, dot3(fore, d))));
    (lead, scale(unit(cross(lead, fore)), side))
}

/// Two bend axes and an axial roll.
fn wrist_frame(side: f64, lower: Vec3, inward: f64, upward: f64, spin: f64) -> Mat3 {
    let (d, up) = medial_up(side, lower);
    let (a, b) = (inward.sin(), upward.sin());
    let forward = (1.0 - a * a - b * b).max(0.02).sqrt();
    let along = unit(add(add(scale(d, a), scale(up, b)), scale(lower, forward)));
    let center = unit(sub(d, scale(along, dot3(d, along))));
    let n = unit(add(
        scale(center, spin.cos()),
        scale(cross(center, along), side * spin.sin()),
    ));
    let (shaft, normal) = anchors(side);
    basis(shaft, normal, along, n)
}

/// Local rotation vectors of the 15 digit bones at one grip.
fn digit_response(curl: f64, s: f64) -> [Vec3; 15] {
    static TABLE: OnceLock<Spline> = OnceLock::new();
    let g = group("arms");
    let nodes = g.vec("digits");
    let table = TABLE.get_or_init(|| Spline::new(nodes, g.vec("digit_rot"), Ends::NotAKnot));
    let w = table.eval(limit(curl, nodes[0], nodes[nodes.len() - 1], 0.057));
    std::array::from_fn(|i| [w[3 * i], w[3 * i + 1] * s, w[3 * i + 2] * s])
}

/// Phase rate of one swing, radians per second.
fn swing_rate(v: f64) -> f64 {
    PI2 * (1.045 + v * 0.15).clamp(0.95, 2.14)
}

/// Time derivative of the filtered column in units of the swing rate.
fn swing_speed(a: &State, x: &[f64], sigma: f64) -> Col {
    let d = gradient(&smooth(x, sigma * a.p.hz), &a.t);
    a.col(|i| d[i] / swing_rate(a.pace_v[i]))
}

/// Fore-aft ankle separation, right minus left.
fn stance(a: &State) -> Col {
    let (right, left, leg) = (a.side(1.0, "az"), a.side(-1.0, "az"), leg());
    a.col(|i| (right[i] - left[i]) * leg * a.ratio[i])
}

/// Predict the lateral component before the arm solves. At high and forward
/// reach a natural hand can pass inside the shoulder line.
pub fn pump_response(
    a: &State,
    s: f64,
    angle0: &[f64],
    fore: &[f64],
    side: &[f64],
    side_low: &[f64],
) -> (Col, Col) {
    let (d_arm, d_fore) = (swing_speed(a, angle0, 0.033), swing_speed(a, fore, 0.033));
    let (pitch, chest, stance) = (&a.y["pitch"], &a.y["chest_yaw"], stance(a));
    let plane = fit("plane");
    let rows: Vec<Vec<f64>> = (0..a.n())
        .map(|i| {
            let d = Swing {
                v: a.pace_v[i],
                up: angle0[i],
                low: fore[i],
                lean: pitch[i],
                pc: (chest[i] + a.pose_lead[i]) * s,
                d_arm: d_arm[i],
                d_fore: d_fore[i],
                rate: a.heading_speed[i] * s,
                stance: stance[i] * s,
            };
            regression(&flat_features(&d), plane)
        })
        .collect();
    let trained = smooth_rows(&rows, 0.025 * a.p.hz);
    (
        a.col(|i| {
            let xu = limit(trained[i][0], 0.098, 0.498, 0.018);
            mix(side[i], xu - 0.042, a.runs[i] * 0.53)
        }),
        a.col(|i| {
            let xl = limit(trained[i][1], -0.61, 0.462, 0.02);
            mix(side_low[i], xl, a.runs[i] * 0.61)
        }),
    )
}

/// The palm fit's rows, and the forearm direction in the body frame.
fn palm_values(
    a: &State,
    reference: &[Mat3],
    r: &World,
    j: usize,
    s: f64,
    arm: &[Vec3],
    low: &[Vec3],
) -> (Vec<Vec<f64>>, Vec<Vec3>) {
    let n = a.n();
    let (mut swings, mut reaches) = (vec![Swing::default(); n], Vec::with_capacity(n));
    let mut lower = Vec::with_capacity(n);
    let (chest, stance) = (&a.y["chest_yaw"], stance(a));
    for i in 0..n {
        let local = ry(-a.h[i]);
        let frame = mul_mat(&local, &reference[i]);
        let bodied = |bone_frame: usize, k: usize| mv(&mul_mat(&local, &r[i][bone_frame]), bone(k));
        let (top, fore) = (mv(&frame, arm[i]), mv(&frame, low[i]));
        let spine = add(bodied(1, 2), bodied(2, 3));
        let shoulder = add(bodied(3, j - 1), bodied(j - 1, j));
        let limb = add(
            scale(top, length(bone(j + 1))),
            scale(fore, length(bone(j + 2))),
        );
        swings[i] = Swing {
            v: a.pace_v[i],
            up: top[2].atan2(-top[1]),
            low: fore[2].atan2(-fore[1]),
            lean: spine[2].atan2(spine[1]),
            pc: (chest[i] + a.pose_lead[i]) * s,
            rate: a.heading_speed[i] * s,
            stance: stance[i] * s,
            ..Swing::default()
        };
        let chain = add(add(shoulder, spine), limb);
        reaches.push(Reach {
            ua: top[0] * s,
            la: fore[0] * s,
            elbow: angle(top, fore),
            chain: [chain[0] * s, chain[1], chain[2]],
            dz: 0.0,
        });
        lower.push(fore);
    }
    let d_arm = swing_speed(a, &a.col(|i| swings[i].up), 0.033);
    let d_fore = swing_speed(a, &a.col(|i| swings[i].low), 0.033);
    let dz = swing_speed(a, &a.col(|i| reaches[i].chain[2]), 0.04);
    let palm = fit("palm");
    let rows = (0..n)
        .map(|i| {
            (swings[i].d_arm, swings[i].d_fore, reaches[i].dz) = (d_arm[i], d_fore[i], dz[i]);
            regression(&all_features(&swings[i], &reaches[i]), palm)
        })
        .collect();
    (rows, lower)
}

/// Blend the learned forearm and palm into `r[j + 1]`, `r[j + 2]` and return
/// the local digit rotations of the learned grip.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    a: &State,
    r: &mut World,
    j: usize,
    s: f64,
    arm: &[Vec3],
    low: &[Vec3],
    reference: &[Mat3],
    amount: &[f64],
) -> Vec<[Mat3; 15]> {
    let hz = a.p.hz;
    let (mut values, lower) = palm_values(a, reference, r, j, s, arm, low);
    if a.power.is_some() {
        values = super::sprint::hands(a, s > 0.0, values);
    }
    let values = smooth_rows(&values, 0.031 * hz);
    let lim = |x: f64, rad: f64| 0.5 * rad * (x * 2.0 / rad).tanh();
    for i in 0..a.n() {
        let [a0, b, spin, qx, qy, qz, _] = values[i][..] else {
            panic!("seven palm outputs");
        };
        let a0 = lim(a0 * 0.81, 0.65);
        let b = lim(b - 0.021, 0.6);
        let spin = limit(spin, -0.975, -0.084, 0.052);
        let rot = mul_mat(&a.r[i], &wrist_frame(s, lower[i], a0, b, spin));
        // Pronation belongs to the lower arm, not wholly to the wrist.
        let local = expv([qx * 0.9, s * qy * 0.91, s * qz * 0.78]);
        let ref0 = mul_mat_bt(&rot, &local);
        let swing = align(mv(&ref0, bone(j + 2)), mv(&a.r[i], lower[i]));
        let forearm = mul_mat(&swing, &ref0);
        r[i][j + 1] = blend(&r[i][j + 1], &forearm, amount[i]);
        r[i][j + 2] = blend(&r[i][j + 2], &rot, amount[i]);
    }
    if a.detail == Detail::Body {
        return vec![];
    }
    let curl = a.col(|i| values[i][6]);
    let mean = smooth(&curl, 0.24 * hz);
    let stretch = a.p.fist;
    let floor = if a.power.is_some() { 0.24 } else { 0.31 };
    (0..a.n())
        .map(|i| {
            let mut target = (mean[i] * 0.7 + curl[i] * 0.3)
                + 0.104
                + 0.13 * ease(a.pace_v[i], 2.5, 5.25)
                + 0.47 * stretch;
            if let Some(power) = &a.power {
                target = mix(target, 0.51 * curl[i] + 0.137 + 0.48 * stretch, power[i]);
            }
            digit_response(limit(target, floor, 1.06, 0.056), s).map(expv)
        })
        .collect()
}
