//! `movement/stride/feet.py`: the contact-aware lower-body solve. Positive foot
//! pitch rolls off the toes; side `s = -1` is the anatomical left.

use super::state::{world, Col, Foot, Gait, State};
use super::vectors::{
    add, align, bone, ease, leg, length, limit, mix, rest, ry, scale, smooth, smooth3, smoother,
    softplus, sub, turned, unit, xyz, World, EZ,
};
use crate::linalg::{dot3, logaddexp, mul_mat, mv, Mat3, Vec3};

/// Hip joints of the left and right leg chains.
const HIPS: [usize; 2] = [69, 83];

pub(super) fn smoother_min(z: &[f64], r: f64) -> f64 {
    -r * z.iter().map(|z| -z / r).reduce(logaddexp).expect("a row")
}

/// Foot pitch and toe pitch to ankle height and rolling forward offset.
pub fn rocker(gait: &Gait, p: f64, toe: f64) -> (f64, f64) {
    let ((si, co), (sb, cb)) = (p.sin_cos(), toe.sin_cos());
    // Skills use fixed sole landmarks. The stride generator derives its
    // contact points from the rest rig instead.
    let (y0, dy, dz, toe_base, tip, heel_z, toe_z) = if gait.is_skill() {
        (0.0742, 0.0537, 0.09666, 0.0195, 0.0152, 0.025, 0.001)
    } else {
        let base = rest(72)[1] - 0.002;
        (
            rest(71)[1] - 0.001,
            -bone(72)[1],
            bone(72)[2],
            base,
            base - 0.003,
            0.028,
            0.012,
        )
    };
    // The heel, the ball, the toe base and the toe tip; the lowest one carries.
    let h = [
        y0 * co - heel_z * si,
        y0 * co + 0.04 * si,
        dy * co + dz * si + toe_base * cb + toe_z * sb,
        dy * co + dz * si + tip * cb + 0.055 * sb,
    ];
    let y = 0.001 - smoother_min(&h.map(|h| -h), 0.00145);
    let heel = -heel_z * (1.0 - co) + y0 * si;
    let ball = dz * (1.0 - co) + dy * si + 0.055 * (1.0 - cb) + tip * sb;
    (y, mix(heel, ball, ease(p, -0.09, 0.07)))
}

pub fn foot_plan(a: &State, s: f64) -> Foot {
    let r = &a.runs;
    let hz = a.p.hz;
    let leg = leg();
    let side = |k: &str| a.side(s, k);
    // A unique support interval surrounds the current ankle's stationary patch.
    let u = a.col(|i| a.phi[i] + if s < 0.0 { 0.5 } else { 0.0 });
    let phase = a.col(|i| (u[i] + 0.23).rem_euclid(1.0) - 0.23);
    let origin = a.col(|i| a.phi[i] - phase[i]);
    let ahead = |d: f64| a.col(|i| origin[i] + d);
    let contact = a.col(|i| 0.178 + 0.012 * r[i]);
    let support = a.col(|i| origin[i] + contact[i]);
    let rawp = side("footp");
    let p = a.col(|i| rawp[i] * (1.0 - 0.46 * (1.0 - ease(rawp[i].abs(), 0.008, 0.069))));
    let mut b = a.col(|i| {
        let free = if phase[i] < 0.0 {
            1.0
        } else {
            ease(phase[i], 0.49 - 0.144 * r[i], 0.664 - 0.144 * r[i])
        };
        p[i] - limit(p[i], -0.015, 1.32, 0.028)
            * (1.0 - free)
            * ease(phase[i], 0.28 - 0.095 * r[i], 0.453 - 0.115 * r[i])
    });
    if a.p.kinetic() && r.iter().any(|r| *r > 0.0) {
        b = super::running::release(a, &phase, &p, &b);
    }
    let (h, z): (Col, Col) = (0..a.n()).map(|i| rocker(&a.p, p[i], b[i])).unzip();
    let footy = side("footy");
    let free_yaw = a.col(|i| a.h[i] + s * limit(0.77 * footy[i], -0.098, 0.245, 0.015));
    let fixed = a.at(&free_yaw, &ahead(0.21));
    // A tighter curve keeps the support bearing through toe-off.
    let bend = if a.p.is_skill() {
        vec![0.0; a.n()]
    } else {
        let (late, early) = (a.at(&a.h, &ahead(0.53)), a.at(&a.h, &ahead(-0.072)));
        a.col(|i| ease((late[i] - early[i]).abs(), 0.008, 0.218) * (1.0 - ease(a.v[i], 3.15, 4.15)))
    };
    let yaw = a.col(|i| {
        let (f, r) = (phase[i], r[i]);
        let locked = ease(f, -0.096 + 0.06 * r, -0.001 + 0.105 * r)
            * (1.0 - ease(f, 0.457 - 0.168 * r, 0.627 - 0.147 * r));
        let turn = ease(f, -0.114 + 0.039 * r, -0.046 + 0.086 * r)
            * (1.0 - ease(f, 0.516 - 0.168 * r, 0.666 - 0.147 * r));
        mix(free_yaw[i], fixed[i], mix(locked, turn, bend[i]))
    });
    let (az, ax, ay) = (side("az"), side("ax"), side("ay"));
    // The ankle path without the rolling contact offset.
    let curve: Vec<Vec3> = (0..a.n())
        .map(|i| {
            let raw = add(
                a.root[i],
                turned(&a.r[i], ax[i] * s * leg, 0.0, az[i] * leg * a.ratio[i]),
            );
            sub(raw, turned(&ry(yaw[i]), 0.0, 0.0, z[i]))
        })
        .collect();
    let mut off = a.at3(&curve, &support);
    let (h_at, path_at) = (a.at(&a.h, &support), a.at3(&a.path, &support));
    for i in 0..a.n() {
        let old = mv(&ry(-h_at[i]), sub(off[i], path_at[i]))[0] * s;
        let target = limit(old, 0.032, 0.075, 0.006) * a.p.stride_width;
        off[i] = add(off[i], turned(&ry(h_at[i]), (target - old) * s, 0.0, 0.0));
    }
    if a.outside.is_some() {
        let push = super::banking::modify_support(a, &origin, &contact);
        for (o, d) in off.iter_mut().zip(push) {
            *o = add(*o, d);
        }
    }
    // Follow the measured swing, then settle to a fixed whole-foot placement.
    let snap = a.col(|i| {
        let (f, r) = (phase[i], r[i]);
        let snap = ease(f, -0.087 + 0.065 * r, 0.011 + 0.091 * r)
            * (1.0 - ease(f, 0.511 - 0.193 * r, 0.636 - 0.164 * r));
        let turn = ease(f, -0.1075 + 0.065 * r, -0.022 + 0.091 * r)
            * (1.0 - ease(f, 0.526 - 0.193 * r, 0.6465 - 0.164 * r));
        mix(snap, turn, bend[i])
    });
    let midrap = a.col(|i| ease(phase[i], 0.35, 0.57) * (1.0 - ease(phase[i], 0.59, 0.77)));
    let lateral = |i: usize| [a.r[i][0][0], a.r[i][1][0], a.r[i][2][0]];
    let mut goal: Vec<Vec3> = (0..a.n())
        .map(|i| {
            let mut shift = turned(
                &a.r[i],
                s * (0.051 - 0.009 * r[i]) * (a.p.stride_width - 1.0),
                0.0,
                0.0,
            );
            if let Some(outside) = &a.outside {
                // Let the free ankle come through near its own hip.
                shift = sub(
                    shift,
                    scale(lateral(i), outside[i] * (0.89 - 0.47 * midrap[i])),
                );
            }
            let corrected = add(
                scale(add(curve[i], shift), 1.0 - snap[i]),
                scale(off[i], snap[i]),
            );
            add(corrected, turned(&ry(yaw[i]), 0.0, 0.0, z[i]))
        })
        .collect();
    // Clearance above the contact piece, against a floor that drifts between strides.
    let phase2 = a.col(|i| (u[i] - 0.158).rem_euclid(1.0));
    let left = a.col(|i| a.phi[i] - phase2[i]);
    let height = &a.y["height"];
    let yraw = a.col(|i| (ay[i] + height[i]) * leg);
    let (y0, y1) = (a.at(&yraw, &left), a.at(&yraw, &a.col(|i| left[i] + 1.0)));
    let release = a.col(|i| ease(phase[i], 0.505 - 0.219 * r[i], 0.631 - 0.193 * r[i]));
    let strike = a.col(|i| 1.0 - ease(phase[i], -0.071 + 0.067 * r[i], 0.012 + 0.107 * r[i]));
    let ankle_height = if a.p.is_skill() { 0.075 } else { rest(71)[1] };
    let lift = a.col(|i| {
        let baseline = mix(y0[i], y1[i], smoother(phase2[i], 0.0, 1.0));
        let dy = yraw[i] - baseline + ankle_height - h[i];
        0.0026 * softplus(dy / 0.0026) * (release[i] + strike[i])
    });
    for i in 0..a.n() {
        goal[i][1] = h[i] + lift[i];
    }
    if let (Some(_), Some(outside)) = (&a.applied_bank, &a.outside) {
        // A folded heel swings on the plane of its own hip and support foot.
        for i in 0..a.n() {
            let recovery = limit(lift[i] / 0.46, 0.0, 1.0, 0.013);
            let carry = ease(lift[i], 0.018, 0.115) * (0.105 + 0.464 * recovery);
            let k = outside[i] * (carry - 0.47 * midrap[i]) * (1.0 - snap[i]);
            goal[i] = add(goal[i], scale(lateral(i), k));
        }
    }
    let pole = side("pole");
    Foot {
        ank: smooth3(&goal, 0.012 * hz),
        toe: b,
        yaw,
        anchor: off,
        lock: snap,
        lift,
        bend: side("knee").clone(),
        pole: a.col(|i| s * limit(pole[i], -0.245, 0.32, 0.015)),
        p,
        phase,
        explicit: None,
        #[cfg(feature = "skills-move")]
        terrain: None,
    }
}

/// Pelvis pitch is separate from the upper trunk response.
pub fn straight_hip(a: &State) -> Vec<Mat3> {
    let (yaw, roll) = (&a.y["hip_yaw"], &a.y["hip_roll"]);
    (0..a.n())
        .map(|i| {
            let pre = -0.042 + 0.146 * a.runs[i] + a.add_hip_pitch[i];
            mul_mat(
                &ry(a.h[i] + yaw[i] + a.extra_yaw[i]),
                &xyz(pre, 0.0, roll[i] + a.extra_roll[i]),
            )
        })
        .collect()
}

/// A time-symmetric soft maximum, without a hard clamp at peak reach.
pub(super) fn soft_envelope(x: &[f64], sigma: f64, soft: f64) -> Col {
    let c = smooth(x, sigma * 1.5);
    let exp: Col = x
        .iter()
        .zip(&c)
        .map(|(x, c)| ((x - c) / soft).clamp(-48.0, 48.0).exp())
        .collect();
    smooth(&exp, sigma)
        .iter()
        .zip(&c)
        .map(|(e, c)| e.max(1.0e-22).ln() * soft + c)
        .collect()
}

/// Pelvis height from the measured knee flexion of the loaded legs, under the
/// highest pelvis both legs can reach.
pub fn vertical(a: &mut State, feet: &[Foot; 2], hip: &[Mat3]) -> Col {
    let n = a.n();
    let (mut top, mut level, mut load) = (vec![[0.0; 2]; n], vec![0.0; n], vec![0.0; n]);
    for (k, (j, f)) in HIPS.into_iter().zip(feet).enumerate() {
        let (la, lb) = (length(bone(j + 1)), length(bone(j + 2)));
        for i in 0..n {
            let diff = sub(sub(f.ank[i], a.root[i]), mv(&hip[i], bone(j)));
            let horizontal = diff[0] * diff[0] + diff[2] * diff[2];
            let l2 = la * la + lb * lb + 2.0 * la * lb * f.bend[i].cos();
            let y = diff[1] + (l2 - horizontal).max(0.078).sqrt();
            let tuck = f.lift[i] / 0.025;
            let w = (-(tuck * tuck)).exp() * f.lock[i].clamp(0.005, 1.0);
            level[i] += (y - a.vertical[i]) * w;
            load[i] += w;
            let reach = la + lb - (0.00092 + 0.0018 * a.runs[i]);
            top[i][k] = diff[1] + (reach * reach - horizontal).max(0.07).sqrt();
        }
    }
    let run = crate::linalg::np_sum(&a.runs) / n as f64;
    let s = (0.29 - 0.119 * run) * a.p.hz;
    let (level, load) = (smooth(&level, s), smooth(&load, s));
    a.desired = a.col(|i| level[i] / load[i].max(0.0001) + a.vertical[i] + a.bias[i]);
    let difference = a.col(|i| a.desired[i] - smoother_min(&top[i], 0.0032));
    let reach = soft_envelope(&difference, 0.052 * a.p.hz, 0.0045);
    for i in 0..n {
        let down = 0.0031 * softplus(reach[i] / 0.0031);
        let extra = 0.0009 * softplus((difference[i] - down) / 0.0009);
        a.root[i][1] += a.desired[i] - down - extra;
    }
    difference
}

/// Knee and ankle of a two-bone chain toward `goal`, the knee toward `hint`.
pub(super) fn bend_chain(hip: Vec3, goal: Vec3, hint: Vec3, a: f64, b: f64) -> (Vec3, Vec3) {
    let delta = sub(goal, hip);
    let s = length(delta).clamp((a - b).abs() + 0.00016, a + b - 0.00016);
    let ori = unit(delta);
    let pole = unit(sub(hint, scale(ori, dot3(ori, hint))));
    let along = (a * a - b * b + s * s) / (2.0 * s);
    let h = (a * a - along * along).max(0.0).sqrt();
    (
        add(add(hip, scale(ori, along)), scale(pole, h)),
        add(hip, scale(ori, s)),
    )
}

/// Knee flexion that reaches the planned ankle from a pelvis at `height`.
#[cfg(any(
    feature = "skills-ways",
    feature = "skills-freight",
    feature = "skills-solo"
))]
pub(super) fn knee_at(
    a: &State,
    f: &Foot,
    hip: &[Mat3],
    j: usize,
    height: &[f64],
    [lo, hi]: [f64; 2],
) -> Col {
    let (up, low) = (length(bone(j + 1)), length(bone(j + 2)));
    a.col(|i| {
        let pelvis = [a.root[i][0], height[i], a.root[i][2]];
        let d = sub(f.ank[i], add(pelvis, mv(&hip[i], bone(j))));
        ((dot3(d, d) - up * up - low * low) / (2. * up * low))
            .clamp(lo, hi)
            .acos()
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn place_leg(
    row: &mut [Mat3; 87],
    j: usize,
    hip: Vec3,
    hint: Vec3,
    h: f64,
    ank: Vec3,
    pole: f64,
    yaw: f64,
    p: f64,
    toe: f64,
) {
    let (upper, lower) = (bone(j + 1), bone(j + 2));
    let (knee, sole) = bend_chain(hip, ank, hint, length(upper), length(lower));
    let twist = ry(h + pole * 0.71);
    row[j] = mul_mat(&align(mv(&twist, upper), sub(knee, hip)), &twist);
    row[j + 1] = mul_mat(&align(mv(&twist, lower), sub(sole, knee)), &twist);
    let yaw = ry(yaw);
    row[j + 2] = mul_mat(&yaw, &xyz(p, 0.0, 0.0));
    row[j + 3] = mul_mat(&yaw, &xyz(toe, 0.0, 0.0));
}
pub fn solve_legs(a: &State, feet: &[Foot; 2], r: &mut World) {
    for (j, f) in HIPS.into_iter().zip(feet) {
        for i in 0..a.n() {
            let hip = add(a.root[i], mv(&r[i][1], bone(j)));
            let hint = mv(&ry(a.h[i] + f.pole[i]), EZ);
            place_leg(
                &mut r[i], j, hip, hint, a.h[i], f.ank[i], f.pole[i], f.yaw[i], f.p[i], f.toe[i],
            );
        }
    }
}

pub fn legs(a: &mut State) -> (World, [Foot; 2]) {
    adjusted_legs(a, |_, _| {})
}
pub(super) fn adjusted_legs(
    a: &mut State,
    adjust: impl FnOnce(&State, &mut [Foot; 2]),
) -> (World, [Foot; 2]) {
    let mut feet = [foot_plan(a, -1.0), foot_plan(a, 1.0)];
    let hip = straight_hip(a);
    adjust(a, &mut feet);
    vertical(a, &feet, &hip);
    super::balance::joint_solve(a, &mut feet, &hip);
    let mut r = world(a.n());
    for (row, hip) in r.iter_mut().zip(&hip) {
        row[1] = *hip;
    }
    solve_legs(a, &feet, &mut r);
    (r, feet)
}
