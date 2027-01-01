//! Upper body response to the latch and the inertial load from a gate.
use super::*;
use std::sync::OnceLock;

struct ResponseCurve {
    lean: Col,
    roll: Col,
    waist: Col,
    look: Col,
    forward: Col,
}

// Orthonormal inverse DCT-II. Only eleven input coefficients and five
// response channels contribute to the pose, on a shared 64-sample grid.
fn response(d: &Door) -> ResponseCurve {
    const N: usize = 64;
    const K: usize = 11;
    static BASIS: OnceLock<[[f64; K]; N]> = OnceLock::new();
    let basis = BASIS.get_or_init(|| {
        std::array::from_fn(|i| {
            std::array::from_fn(|k| {
                if k == 0 {
                    1. / (N as f64).sqrt()
                } else {
                    (2. / N as f64).sqrt() * (PI * (i as f64 + 0.5) * k as f64 / N as f64).cos()
                }
            })
        })
    });
    let b = &d.body;
    let row = &b.pre[d.index];
    let ahead = reach::joint_offset(row, 85)[2] - reach::joint_offset(row, 71)[2];
    let a = (ahead * d.side / 0.469).clamp(-1., 1.);
    let y = (d.speed - 1.428) / 0.72;
    let h = f64::from(d.lever);
    let c = d.crossing;
    let features = [
        1.,
        c,
        h,
        0.,
        a,
        y,
        0.64 * a * a,
        0.6 * c * h,
        0.,
        0.,
        0.6 * h * a,
        0.,
        0.52 * a * c,
        0.46 * y * h,
        0.38 * y * c,
    ];
    let coef = crate::stride::kernels::combine(&features, group("door").vec("coef"));
    let grid: [f64; N] =
        std::array::from_fn(|i| -0.748 + i as f64 * ((1.237 + 0.748) / (N - 1) as f64));
    let sample = |channel: usize| -> Col {
        let values: [f64; N] = std::array::from_fn(|i| {
            basis[i]
                .iter()
                .enumerate()
                .map(|(k, w)| w * coef[k * 14 + channel])
                .sum()
        });
        let spline = cubic_spline_not_a_knot(&grid, &values);
        b.t.iter()
            .map(|&t| spline.eval(((t - d.contact) * d.rate).clamp(-0.748, 1.237)))
            .collect()
    };
    ResponseCurve {
        lean: sample(1),
        roll: sample(2),
        waist: sample(3),
        look: sample(5),
        forward: sample(7),
    }
}
fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(PI2) - PI
}
fn bearing(r: &Mat3) -> f64 {
    let axis = mv(r, EX);
    (-axis[2]).atan2(axis[0])
}
fn torso(d: &mut Door, f: &ResponseCurve) {
    let a = &mut d.body;
    let n = a.t.len();
    let s = d.side;
    let dy = 1. - d.high;
    let low = if d.lever {
        ease(1.086 - d.high, 0.056, 0.237)
    } else {
        1. - ease(d.high, 1.077, 1.226)
    };
    let mut weights = Vec::with_capacity(n);
    let mut attention = Vec::with_capacity(n);
    let mut waist = Vec::with_capacity(n);
    let mut head: [Vec<Mat3>; 2] = std::array::from_fn(|_| Vec::with_capacity(n));
    for (i, &t) in a.t.iter().enumerate() {
        let u = (t - d.contact) * d.rate;
        let v = (t - d.end) * d.rate;
        let h = a.heading[i];
        let pre = &a.pre[i];
        let r = &mut a.r[i];
        let guide = mv(&pre[5], EZ);
        let gaze = wrap(guide[0].atan2(guide[2]) - h);
        let over = smoother(u, -0.933, -0.488) * (1. - smoother(v, -0.281, 0.196));
        let focus = mv(&tr(&a.axes[i]), sub(d.goal[i], a.root[i]));
        let head_turn = limit(focus[0].atan2(focus[2].max(0.424)), -0.761, 0.761, 0.047);
        let eyes = limit(
            (1.441 - focus[1]).atan2(focus[0].hypot(focus[2]).max(0.526)),
            -0.517,
            0.783,
            0.032,
        );
        let z0 = (-guide[1]).clamp(-1., 1.).asin();
        let watch = over * (1. - smoother(u, -0.044, 0.257));
        let face = mix(gaze, head_turn, watch * 0.786 + 0.148 * over);
        let elev = mix(
            z0,
            0.62 * eyes + 0.38 * limit(f.look[i], -0.12, 0.594, 0.015),
            0.847 * watch + 0.087 * over,
        );
        let active = smoother(u, -0.644, -0.096) * (1. - smoother(v, 0.073, 0.591));
        let go = smoother(u, -0.51, 0.054) * (1. - smoother(v, -0.055, 0.382));
        let roll = mv(&pre[3], EX)[1].clamp(-1., 1.).asin();
        let bend = (-mv(&pre[3], EZ)[1]).clamp(-1., 1.).asin();
        let old = wrap(bearing(&pre[3]) - h);
        let hip = wrap(bearing(&pre[1]) - h);
        let gap = limit(f.waist[i], 0.075, 0.626, 0.053);
        let wish = limit(
            gap * 0.553 + 0.107 + 0.127 * d.crossing + 0.029 * f64::from(d.lever),
            0.16,
            0.549,
            0.038,
        );
        let yaw = (0.23 * hip + 0.142 * old - s * wish) * active + old * (1. - active);
        let lean = limit(
            0.562 * f.lean[i] + 0.086 + dy * 0.814 + 0.061 * d.crossing,
            0.036,
            0.41,
            0.057,
        );
        let tilt = mix(bend, 0.678 * lean + 0.322 * bend + 0.113 * low, active);
        let bank = limit(s * (0.512 * f.roll[i] - 0.262 * dy), -0.205, 0.212, 0.036);
        let roll = mix(roll, bank * 0.787 + 0.213 * roll, active);
        let extra = go * d.crossing * ease(1.022 - d.high, 0.016, 0.152) * f64::from(d.lever);
        let top = mul_mat(
            &ry(-s * 0.196 * extra),
            &mul_mat(&ry(h + yaw), &xyz(tilt, 0., roll)),
        );
        waist.push(mul_mat(
            &ry(h + 0.462 * yaw + 0.538 * hip),
            &xyz(0.69 * tilt, 0., 0.487 * roll + s * 0.294 * extra),
        ));
        weights.push(active);
        attention.push(over.max(active));
        r[3] = top;
        for (part, k) in head.iter_mut().zip([0.52, 1.]) {
            part.push(mul_mat(
                &ry(h + mix(yaw, face, k)),
                &xyz(mix(tilt, elev, k), 0., 0.312 * roll),
            ));
        }
        let chest = mul_mat(&top, &tr(&pre[3]));
        for side in [-1., 1.] {
            let j = wrist(side) - 3;
            let (protract, lift) = if side == s {
                (
                    0.251 * go,
                    (0.651 * limit(d.high - 1.029, -0.173, 0.227, 0.015) - 0.159 * low) * go,
                )
            } else {
                (-0.025 * active, 0.)
            };
            r[j] = mul_mat(
                &mul_mat(&chest, &pre[j]),
                &xyz(0., -side * protract, side * (lift - 0.132 * extra)),
            );
        }
        let free = wrist(-s) - 2;
        let rot = expv(mv(&a.axes[i], [0.152 * go, 0., -s * 0.113 * go]));
        for j in free..free + 18 {
            r[j] = mul_mat(&rot, &pre[j]);
        }
    }
    for (j, target) in [(2, &waist), (4, &head[0]), (5, &head[1])] {
        let original: Vec<_> = a.pre.iter().map(|r| r[j]).collect();
        let mut next = combine_rot(
            &original,
            target,
            if j == 2 { &weights } else { &attention },
        );
        if j != 2 {
            next = soften(&next, a.hz * 0.036);
        }
        for (r, q) in a.r.iter_mut().zip(next) {
            r[j] = q;
        }
    }
}

fn load(d: &mut Door, effort: f64) {
    let a = &mut d.body;
    let s = d.side;
    let gain = effort * (1. - 0.264 * d.crossing) * (0.697 + 0.303 * ease(d.high, 0.881, 1.218));
    for (i, &t) in a.t.iter().enumerate() {
        let u = (t - d.contact) * d.rate;
        let v = (t - d.end) * d.rate;
        let w = gain * smoother(u, -0.358, 0.153) * (1. - smoother(v, -0.054, 0.443));
        let loaded = w * (1. - smoother(u, 0.118, 0.297));
        let after = w * smoother(u, 0.081, 0.33);
        let angle = 0.133 * w + 0.021 * loaded;
        let cant = s * (-0.027 * w + 0.009 * after);
        let r = &mut a.r[i];
        let rotate = |x, z| mul_mat(&mul_mat(&a.axes[i], &xyz(x, 0., z)), &tr(&a.axes[i]));
        for (j, k) in [
            (2, 0.63),
            (3, 1.),
            (4, 0.538),
            (5, 0.191),
            (6, 0.98),
            (32, 0.98),
        ] {
            r[j] = mul_mat(&rotate(angle * k, cant * k), &r[j]);
        }
        let j = wrist(s) - 3;
        r[j] = mul_mat(
            &r[j],
            &xyz(
                0.044 * loaded,
                s * (0.155 * loaded - 0.098 * after),
                s * (-0.134 * loaded - 0.062 * after),
            ),
        );
        let delta = rotate(0.116 * w, -0.041 * s * w);
        for m in &mut r[wrist(-s) - 2..wrist(-s) + 16] {
            *m = mul_mat(&delta, m);
        }
    }
}
pub(super) fn animate(d: &mut Door, effort: f64) {
    let f = response(d);
    torso(d, &f);
    if effort > 0. {
        load(d, effort);
    }
    let a = &mut d.body;
    let n = a.t.len();
    let s = d.side;
    let base = |i: usize| mv(&tr(&a.axes[i]), sub(d.goal[i], a.root[i]));
    let origin = base(d.index);
    let leave = base((d.end * a.hz).round_ties_even() as usize);
    let mut goals = Vec::with_capacity(n);
    let mut guide = Vec::with_capacity(n);
    let mut engage = Vec::with_capacity(n);
    let mut grip = Vec::with_capacity(n);
    let mut keep = Vec::with_capacity(n);
    let relax = 1.
        + (0.19 + 0.229 * d.crossing)
            * if d.lever { 0.365 } else { 1. }
            * (0.46 + 0.54 * ease(d.speed, 1.06, 1.76));
    for (i, &t) in a.t.iter().enumerate() {
        let u = (t - d.contact) * d.rate;
        let v = (t - d.end) * d.rate;
        let before = smoother(u, -0.499, -0.025);
        let release = v / relax;
        let after = 1. - smoother(release, 0.025, 0.66);
        engage.push(smoother(u, -0.678 - 0.112 * d.crossing, -0.039) * after);
        let gate = smoother(u, -0.143, -0.006) * (1. - smoother(v, -0.056, 0.141));
        let x = s * limit(
            0.166 + 0.33 * before - 0.32 * before.powi(2),
            0.115,
            0.254,
            0.04,
        );
        let lift = -0.025
            + (d.high - 0.787) * smoother(u, -0.588 - 0.101 * d.crossing, -0.089)
            + 0.064 * (-((u + 0.165) / 0.156).powi(2)).exp() * f64::from(d.lever);
        let enter = [
            mix(
                x,
                origin[0],
                smoother(u, -0.481 - 0.19 * d.crossing, -0.062),
            ),
            0.812 + lift - a.root[i][1],
            0.141
                + 0.036 * f.forward[i]
                + (origin[2] - 0.126) * smoother(u, -0.535 - 0.128 * d.crossing, -0.141),
        ];
        let exit = [
            mix(leave[0], s * 0.202, smoother(release, -0.094, 0.476)),
            d.high - a.root[i][1] + 0.027 - (d.high - 0.846) * smoother(release, 0.054, 0.519),
            leave[2] - (leave[2] - 0.083) * smoother(release, 0.006, 0.549),
        ];
        let local = mix3(
            mix3(enter, base(i), smoother(u, -0.103, 0.028)),
            exit,
            smoother(v, -0.023, 0.208),
        );
        let mut goal = add(a.root[i], mv(&a.axes[i], local));
        if !d.lever {
            goal = sub(
                goal,
                scale(
                    mv(&d.turn[i], EZ),
                    0.014 * (-((u - 0.009) / 0.046).powi(2)).exp(),
                ),
            );
        }
        goals.push(goal);
        guide.push(mv(
            &a.axes[i],
            [
                s * (0.226 + 0.107 * gate + 0.134 * d.crossing),
                -0.961 + 0.11 * gate,
                -0.351 - 0.174 * d.crossing,
            ],
        ));
        keep.push(before * (1. - smoother(release, -0.018, 0.335)));
        grip.push(if d.lever {
            smoother(u, -0.162, 0.122) * (1. - smoother(v, -0.107, 0.092))
        } else {
            gate
        });
    }
    let desired = combine_rot(&a.axes, if d.lever { &d.bar } else { &d.turn }, &keep);
    if d.lever {
        let axis: Vec<_> = desired.iter().map(|m| scale(mv(m, EX), -s)).collect();
        let inward: Vec<_> = desired
            .iter()
            .zip(&grip)
            .map(|(m, &held)| mv(m, unit([-s * 0.119, -1., 0.246 - 0.148 * held])))
            .collect();
        skill_force::bar_pose(
            s, &a.root, &mut a.r, &goals, &axis, &inward, &guide, &engage, &grip, d.index, a.hz,
            0.248, 0.036,
        );
    } else {
        let normal: Vec<_> = desired.iter().map(|m| mv(m, EZ)).collect();
        let forward: Vec<_> = a
            .axes
            .iter()
            .map(|m| mv(m, unit([-s * 0.316, 1., 0.065])))
            .collect();
        skill_force::push_pose(
            s,
            &a.root,
            &mut a.r,
            &goals,
            &normal,
            &forward,
            &guide,
            &engage,
            &grip,
            d.index,
            a.hz,
            0.251,
            0.035,
            [0.361, 0.568, 0.226],
        );
    }
}
