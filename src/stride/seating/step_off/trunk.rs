//! The body above the two feet: pelvis, trunk, knees and the freed arms.
use super::*;
use crate::{linalg::tr, stride::skill_gaze::wrap};

fn lateral_yaw(r: &Mat3) -> f64 {
    let v = mv(r, EX);
    (-v[2]).atan2(v[0])
}

/// Turn the landing shoe a little inside the line of departure. The full turn
/// waits until its heel comes free.
pub(super) fn ease_shoe(c: &mut StepOff, late: f64) {
    let s = c.a.exit;
    let wide = c.turn.abs();
    let extra = 0.004 + 0.047 * ease(wide, 0.91, 1.61);
    let delta = (0.191 * wide).clamp(0.145, 0.255);
    let foot = &mut c.feet[c.stand];
    for (i, &u) in c.u.iter().enumerate() {
        let old = foot.yaw[i];
        let fade = smoother(u, -0.961, -0.768) * (1. - smoother(u, 0.77, 1.32));
        let tuck = smoother(u, -0.657, -0.324) * (1. - smoother(u, -0.234, 0.008));
        let next = mix(
            0.058 * s,
            c.turn + s * (0.076 - delta),
            smoother(u, -0.662, -0.039),
        );
        let aim = mix(old, next, late * fade * (1. - smoother(u, 0.769, 1.20)));
        // Keep the forefoot pivot while the heel unloads.
        let (_, roll) = rocker(foot.p[i], foot.toe[i]);
        let pivot = scale(sub(mv(&ry(aim), EZ), mv(&ry(old), EZ)), roll);
        let clear = [
            -s * (0.046 + 0.23 * extra) * tuck,
            0.013 * tuck,
            (0.041 + extra * 0.146) * tuck,
        ];
        foot.yaw[i] = aim;
        foot.ank[i] = add(foot.ank[i], add(pivot, scale(clear, late)));
    }
}

/// Approach the landing at an angle; the walking path takes charge gradually
/// instead of pulling towards a second stop. The turn is distributed over
/// head, ribs and pelvis.
pub(super) fn lead_out(c: &mut StepOff) {
    const ADVANCE: f64 = 0.916;
    let (s, learn, delta) = (c.a.exit, c.learn, c.turn.abs());
    let n = c.u.len();
    let gain = c.touch[0].abs() / 0.414;
    let base: Col = c.b.root.iter().map(|v| v[1]).collect();
    let wait = interp(-0.814, &c.u, &base);
    let band = ((0.899 - wait) / 0.071).clamp(0.506, 1.734);
    let cols = || Col::with_capacity(n);
    let (mut hip, mut rib, mut head, mut turn, mut chest) =
        (cols(), cols(), cols(), cols(), cols());
    for i in 0..n {
        let u = c.u[i];
        let law = |k: &str| c.law[k][i];
        let root = &mut c.b.root[i];
        let enter = smoother(u, -1.1, -0.415) * (1. - smoother(u, 0.41, 1.11)) * learn;
        let x = root[0] * (1. - (1. - gain) * smoother(u, -0.91, -0.031));
        let z = root[2] + 0.025 * smoother(u, -0.607, 0.291);
        let dx = s * limit(law("X"), -0.035, 0.518, 0.023);
        let dz = limit(law("Z"), -0.112, 0.18, 0.018);
        let level = [mix(x, dx, enter * 0.763), root[1], mix(z, dz, enter * 0.59)];
        let w = smoother(u, 0.119, 0.995);
        let gone = c.gone.root[i];
        *root = mix3(level, gone, w);
        let height = mix(
            base[i],
            wait + limit(law("Y"), -0.03, 0.143, 0.006) * band,
            enter * 0.67,
        );
        root[1] = mix(height, gone[1], smoother(u, 0.034, 0.982)) - 0.015 * 4. * w * (1. - w);
        // A dropped foot is no signal to face the outgoing path at once.
        let row = &c.b.r[i];
        let h = c.b.h[i];
        let (y, eye) = (lateral_yaw(&row[3]), lateral_yaw(&row[5]));
        let load = smoother(u, -1.163, -0.487) * (1. - smoother(u, 0.533, 1.304)) * learn;
        let go = smoother(u, -0.33, 1.116);
        let low = limit(law("yaw") * RAD, -0.22, delta + 0.095, 0.06);
        let mid = limit(law("rack") * RAD, -0.31, delta + 0.176, 0.069);
        let high = limit(law("head") * RAD, -0.61, delta + 0.173, 0.067);
        let push = ADVANCE * smoother(u, -0.452, -0.024) * (1. - smoother(u, 0.187, 0.596));
        let lean = limit(law("lean") * RAD - c.b.pitch[i], -0.202, 0.166, 0.028);
        hip.push(wrap(s * low - h) * 0.774 * load);
        rib.push(wrap(s * mid - y) * 0.811 * load + s * 0.153 * push);
        head.push(wrap(s * high - eye) * 0.787 * load + s * 0.141 * push);
        turn.push(lean * load * 0.851 + 0.041 * 4. * go * (1. - go) * ADVANCE - 0.064 * push);
        chest.push(y);
    }
    for (i, h) in c.b.h.iter_mut().enumerate() {
        *h = mix(*h + hip[i], c.gone.h[i], smoother(c.u[i], 0.433, 1.236));
    }
    for &j in body().ids.iter().filter(|j| **j < 69) {
        // Share of the lean, and when the walk takes over.
        let (bend, begin, end) = match j {
            1 => (0.396, 0.433, 1.236),
            2 => (0.983, 0.288, 1.273),
            4 => (0.35, 0.636, 1.483),
            5 => (0.095, 0.636, 1.483),
            3 | 6 | 32 => (1., 0.298, 1.163),
            _ if (j >= 33) == (s > 0.) => (-0.142, 0.263, 1.284),
            _ => (0.42, 0.263, 1.284),
        };
        let bent: Vec<_> = (0..n)
            .map(|i| {
                let angle = match j {
                    1 => hip[i],
                    2 => mix(hip[i], rib[i], 0.538),
                    3 | 6 | 32 => rib[i],
                    4 => mix(rib[i], head[i], 0.68),
                    5 => head[i],
                    _ => rib[i] * 0.72 + hip[i] * 0.28,
                };
                let lean = mul_mat(
                    &ry(angle + chest[i]),
                    &mul_mat(&xyz(turn[i] * bend, 0., 0.), &ry(-chest[i])),
                );
                mul_mat(&lean, &c.b.r[i][j])
            })
            .collect();
        let over: Col = c.u.iter().map(|&u| smoother(u, begin, end)).collect();
        let track = combine_rot(&bent, &column(&c.gone.r, j), &over);
        put(&mut c.b.r, j, track);
    }
    for ((foot, gone), s) in c.feet.iter_mut().zip(&c.gone.feet).zip([-1., 1.]) {
        for (i, &u) in c.u.iter().enumerate() {
            let pole = limit(wrap(foot.yaw[i] - c.b.h[i]), -1.152, 1.152, 0.056) * 0.691
                + s * (0.055 + 0.127 * c.b.level[i]);
            let next = mix(pole, gone.pole[i], smoother(u, 0.496, 1.094));
            foot.pole[i] = mix(foot.pole[i], next, smoother(u, -0.964, -0.742));
        }
    }
}

/// Where the knee points over an ankle, fitted over side steps off a seat.
/// `p` is hip to ankle, mirrored to the right side.
fn fitted_pole(p: Vec3, face: f64, angle: f64, h: f64, phase: f64) -> f64 {
    let t = phase.clamp(-0.93, 1.09);
    let x = (p[0] / 0.152).clamp(-1.7, 1.81);
    let y = ((p[1] + 0.65) / 0.219).clamp(-1.42, 1.31);
    let z = (p[2] / 0.252).clamp(-1.31, 1.41);
    let f = (face / 1.17).clamp(-1.31, 1.26);
    let a = ((angle - 86.) / 31.).clamp(-1.31, 1.26);
    let terms = [
        1.,
        f,
        x,
        y,
        z,
        h,
        t,
        t * t,
        h * t,
        h * f,
        h * x,
        h * y,
        z * f,
        y * f,
        a,
        h * a,
        t * t * t,
        h * t * t,
        t * z,
        t * x,
        t * f,
        f * x,
        f * f,
        x * z,
        y * z,
    ];
    let fit = group("knee_pole").vec("coefs");
    terms.iter().zip(fit).map(|(x, k)| x * k).sum()
}

/// The knee above a resting foot can move without sliding the ankle. Once the
/// weight lands, the near leg keeps its loaded relation.
pub(super) fn aim_knees(c: &mut StepOff, float: bool) {
    let (gain, bias) = if float {
        (0.743, 0.088)
    } else {
        (0.972, 0.057)
    };
    let p = &c.a.p;
    for ((foot, j), s) in c.feet.iter_mut().zip([69, 83]).zip([-1., 1.]) {
        let near = s == c.a.exit;
        let pelvis: Col = c.b.r.iter().map(|row| lateral_yaw(&row[1])).collect();
        let goal: Col = (0..c.u.len())
            .map(|i| {
                let h = pelvis[i];
                let shoe = mul_mat(&ry(foot.yaw[i]), &xyz(foot.p[i], 0., 0.));
                let face = wrap(lateral_yaw(&shoe) - h);
                if !float {
                    return limit(face * 0.561 + 0.042 * s, -0.96, 1., 0.041);
                }
                let hip = add(c.b.root[i], mv(&c.b.r[i][1], bone(j)));
                let mut leg = mv(&ry(-h), sub(foot.ank[i], hip));
                leg[0] *= s;
                let role = if near { 1. } else { -1. };
                let fit = fitted_pole(leg, s * face, p.yaw, role, c.u[i]);
                limit(fit, -0.614, 0.811, 0.065)
            })
            .collect();
        let goal = if float {
            smooth(&goal, 0.046 * p.hz).iter().map(|g| s * g).collect()
        } else {
            goal
        };
        for (i, &u) in c.u.iter().enumerate() {
            let begin = if p.action == Action::Both {
                smoother(u, -1.686, -1.019)
            } else {
                1.
            };
            let (held, off) = if near {
                (smoother(u, -0.208, 0.057), smoother(u, 0.168, 0.611))
            } else {
                (smoother(u, 0.427, 0.913), smoother(u, 0.34, 0.872))
            };
            let aim = goal[i] + wrap(pelvis[i] - c.b.h[i]);
            foot.pole[i] =
                mix(foot.pole[i], aim, begin * (1. - held) * gain) - s * bias * begin * (1. - off);
        }
    }
}

/// The eye starts the turn and the upper trunk catches it as the foot goes
/// down. The arms are released gradually.
pub(super) fn free_arms(c: &mut StepOff, weight: f64) {
    let s = c.a.exit;
    let loose = c.a.p.hands == stool::Hands::Loose;
    for (i, &u) in c.u.iter().enumerate() {
        let f = smoother(u, -0.893, -0.272) * (1. - smoother(u, 0.297, 0.913)) * weight;
        let lead = smoother(u, -0.824, -0.33) * (1. - smoother(u, 0.067, 0.381)) * weight;
        let row = &mut c.b.r[i];
        for (j, angle) in [
            (2, 0.174 * 0.477 * f),
            (3, 0.174 * f),
            (4, 0.174 * 0.622 * f),
            (5, 0.132 * lead),
            (6, 0.174 * 0.938 * f),
            (32, 0.174 * 0.938 * f),
        ] {
            row[j] = mul_mat(&ry(s * angle), &row[j]);
        }
        let axis = ry(c.b.h[i]);
        let release = if loose {
            1.
        } else {
            smoother(u, -0.496, 0.271)
        };
        let active =
            smoother(u, -0.878, -0.326) * (1. - smoother(u, 0.614, 1.339)) * release * weight;
        let pulse = |a, b| 4. * smoother(u, a, b) * (1. - smoother(u, a, b));
        let (heel, step) = (pulse(-0.537, 0.267), pulse(0.014, 1.377));
        for (arm, first) in [(-1., 7), (1., 33)] {
            let (send, shove, spread) = if arm == s {
                (0.21 * heel - 0.195 * step, 0.148, -0.084)
            } else {
                (-0.152 * heel - 0.159 * step, 0.186, 0.026 + 0.12 * step)
            };
            let swing = |pitch| {
                let local = mul_mat(
                    &mul_mat(&axis, &xyz(pitch, 0., active * arm * spread)),
                    &tr(&axis),
                );
                mul_mat(&ry(s * 0.107 * f * release), &local)
            };
            let upper = swing(-send * active);
            let lower = swing(-send * active - shove * active);
            row[first] = mul_mat(&upper, &row[first]);
            for rot in &mut row[first + 1..first + 18] {
                *rot = mul_mat(&lower, rot);
            }
        }
    }
}
