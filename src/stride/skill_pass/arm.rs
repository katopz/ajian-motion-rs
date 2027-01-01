//! Blend the reach through one quaternion hemisphere, centred at the handoff.
use super::*;
use crate::scipy_rot;
use skill_grip::{bend_pose, holding_point, orient_grip, shape_at, shape_transition};

pub(in crate::stride) fn track_blend(
    seed: &[Mat3],
    want: &[Mat3],
    amount: &[f64],
    center: usize,
) -> Vec<Mat3> {
    let mut last = [0.; 4];
    let q: Vec<_> = seed
        .iter()
        .zip(want)
        .map(|(a, b)| {
            let d = scipy_rot::from_matrix(mul_mat(&tr(a), b));
            let flip = d.iter().zip(last).map(|(x, y)| x * y).sum::<f64>() < 0.;
            last = if flip { d.map(|x| -x) } else { d };
            last
        })
        .collect();
    let sign = if q[center][3] < 0. { -1. } else { 1. };
    seed.iter()
        .zip(q)
        .zip(amount)
        .map(|((r, d), w)| {
            let v = scale([d[0], d[1], d[2]], sign);
            let phi = 2. * length(v).atan2(sign * d[3]);
            mul_mat(r, &expv(scale(unit(v), w * phi)))
        })
        .collect()
}

struct Intercept {
    goal: Vec3,
    palm: Mat3,
    guide: Vec3,
    weight: f64,
    bend: f64,
}
fn targets(a: &Body, g: &Goal) -> Vec<Intercept> {
    let (s, j) = (g.s, arm_joint(g.s));
    let ramp = g.run;
    let lead = &group("pass").vec("path")[6..9];
    let early = mix(0.231, 0.06 + lead[0] - lead[1], ramp);
    let late = mix(0.165, -lead[2] * 0.716, ramp);
    let x0 = mv(&tr(&a.axes[g.i]), sub(g.point, a.root[g.i]));
    let lift = 0.036 + 0.061 * ease(g.h, 0.812, 1.31);
    let bend = 0.341 + (g.res[g.i][11] * 0.411).clamp(-0.112, 0.158) * a.skill;
    g.dt.iter()
        .enumerate()
        .map(|(i, &u)| {
            let axes = &a.axes[i];
            let local = tr(axes);
            let sh = add(a.root[i], reach::joint_offset(&a.r[i], j));
            let x = mv(&local, sub(g.point, a.root[i]));
            let sweep = (u / (0.216 - 0.083 * ramp)).tanh();
            let ahead = (-sweep).max(0.);
            let behind = sweep.max(0.);
            let dz = -sweep * mix(early, late, ease(u, -0.05, 0.147));
            let trail = (g.res[i][13] - g.res[g.i][13]).clamp(-0.112, 0.112) * a.skill;
            let lateral = 0.112 * ahead.powi(2) + 0.212 * behind.powi(2);
            let outward =
                s * x0[0] + 0.314 * (s * x[0] - s * x0[0]) - 0.008 - 0.017 * ramp - lateral;
            let base_x = s * mv(&local, sub(sh, a.root[i]))[0];
            let minimum = mix(0.127 + base_x, 0.131, ease(g.depth, 0.42, 0.994));
            let sx = s * limit(outward, minimum, 0.782, 0.031);
            let sz = x0[2] + dz + 0.184 * trail;
            let ht = g.h
                + 0.004
                + 0.123 * g.depth * sweep.powi(2)
                + lift * ahead.powi(2)
                + 0.058 * behind.powi(2);
            let goal = add(a.root[i], mv(axes, [sx, ht - a.root[i][1], sz]));
            let d = mv(&local, sub(goal, sh));
            let horizontal = horiz(d).max(0.08);
            let az = limit(d[0] * s, 0.071, 0.887, 0.041).atan2(d[2]);
            let arc = mix(
                limit(az, -0.336, 2.082, 0.142),
                0.883,
                ease(0.231 - horizontal, 0., 0.163),
            );
            let tilt = limit(d[1].atan2(horizontal) - 0.144, -1.12, 0.415, 0.117);
            let frame = mul_mat(axes, &mul_mat(&ry(arc * s), &xyz(-tilt, 0., 0.)));
            let roll = 0.055 + 0.469 * behind + 0.215 * ahead;
            let palm = reach::hand_orientation(
                s,
                mv(&frame, EZ),
                mv(&frame, [-s * roll.sin(), -roll.cos(), 0.]),
            );
            let rear = behind * ease(g.h, 0.343, 0.746);
            let guide = mv(
                axes,
                unit([
                    s * (0.046 + 0.182 * g.depth - 0.223 * rear),
                    -0.532 + 0.382 * g.depth,
                    -0.92 + 0.093 * behind - 0.027 * ramp - 0.214 * g.low,
                ]),
            );
            let weight = window(u, -g.attack - 0.107, -0.087, 0.012, g.leave + 0.105);
            Intercept {
                goal,
                palm,
                guide,
                weight,
                bend: bend + (0.438 + 0.504 * g.run) * smoother(u, -0.018, 0.286),
            }
        })
        .collect()
}

fn moving_elbow(a: &mut Body, g: &Goal, profile: &Shape) {
    let s = g.s;
    let j = arm_joint(s);
    let target = targets(a, g);
    let n = target.len();
    let mut prev_u = column(&a.r, j);
    let mut prev_l = column(&a.r, j + 1);
    let mut next_u = Vec::with_capacity(n);
    let mut next_l = Vec::with_capacity(n);
    let mut prev_rel = Vec::with_capacity(n);
    let mut next_rel = Vec::with_capacity(n);
    let mut warmth = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let gain = limit(
        0.166 + 0.523 * (g.run + smoother(g.speed, 1.42, 2.774) * 0.28),
        0.,
        0.826,
        0.032,
    );
    for (i, m) in target.iter().enumerate() {
        let sh = add(a.root[i], reach::joint_offset(&a.r[i], j));
        let mut hand = m.palm;
        let (mut high, mut low) = (EX, EX);
        for _ in 0..4 {
            let req = sub(m.goal, mv(&hand, profile.origin));
            (high, low, _, _) = reach::aim_joint(sh, req, m.guide, s, m.bend, 2.342, 0.021);
            hand = reach::wrist_cap(s, low, m.palm, 0.372, 0.401, 0.174);
        }
        let u = g.dt[i];
        let lag = window(u, -0.035, 0.236, 0.283, 0.796);
        let warm = window(u, -g.attack - 0.314, -g.attack + 0.033, -0.249, -0.024);
        warmth.push(gain * (lag + 0.47 * warm));
        let hi = unit(mv(
            &a.axes[i],
            [s * (0.181 + 0.052 * g.run), -0.952, -0.178 - 0.139 * g.run],
        ));
        let lo = unit(mv(
            &a.axes[i],
            [s * 0.086, -0.762 + 0.501 * g.run, 0.489 + 0.476 * g.run],
        ));
        upper.push(mul_mat(&align(mv(&prev_u[i], bone(j + 1)), hi), &prev_u[i]));
        lower.push(mul_mat(&align(mv(&prev_l[i], bone(j + 2)), lo), &prev_l[i]));
        prev_rel.push(mul_mat(&tr(&prev_l[i]), &a.r[i][j + 2]));
        next_u.push(high);
        let fore = mul_mat(&align(mv(&hand, bone(j + 2)), low), &hand);
        next_l.push(fore);
        next_rel.push(mul_mat(&tr(&fore), &hand));
    }
    prev_u = combine_rot(&prev_u, &upper, &warmth);
    prev_l = combine_rot(&prev_l, &lower, &warmth);
    for (m, (u, &axis)) in upper.iter_mut().zip(prev_u.iter().zip(&next_u)) {
        *m = mul_mat(&align(mv(u, bone(j + 1)), axis), u);
    }
    let k = a.hz * (0.05 - 0.002 * g.run);
    let weight: Col = target.iter().map(|x| x.weight).collect();
    let up = soften(&track_blend(&prev_u, &upper, &weight, g.i), k);
    let lo = soften(&track_blend(&prev_l, &next_l, &weight, g.i), k);
    let rel = soften(
        &combine_rot(&prev_rel, &next_rel, &weight),
        k + 0.003 * a.hz,
    );
    let hands: Vec<_> = lo
        .iter()
        .zip(rel)
        .map(|(l, r)| {
            reach::wrist_cap(
                s,
                unit(mv(l, bone(j + 2))),
                mul_mat(l, &r),
                0.397,
                0.419,
                0.195,
            )
        })
        .collect();
    for (k, next) in [(j, up), (j + 1, lo), (j + 2, hands)] {
        let result = track_blend(&column(&a.r, k), &next, &g.live, g.i);
        for (r, m) in a.r.iter_mut().zip(result) {
            r[k] = m;
        }
    }
}

pub(super) fn reach(a: &mut Body, g: &mut Goal) {
    let profile = shape_at(g.s, "fruit", g.p.radius, 0.);
    let old = a.r.clone();
    moving_elbow(a, g, &profile);
    g.actual = holding_point(&a.r, &a.root, g.s, &[profile]);
    g.touch = if g.abort || g.late {
        g.i
    } else {
        nearest(a.t.len(), |i| {
            if g.dt[i].abs() > 0.187 {
                f64::INFINITY
            } else {
                length(sub(g.actual[i], g.point)) + g.dt[i].abs() * 0.104
            }
        })
    };
    g.tolerance = 0.135 + 0.067 * g.run + 0.038 * g.depth;
    g.success =
        !(g.outer || g.abort || g.late) && length(sub(g.actual[g.touch], g.point)) <= g.tolerance;
    let mut close = Vec::with_capacity(a.t.len());
    let mut flex = Vec::with_capacity(a.t.len());
    for (i, &u) in g.dt.iter().enumerate() {
        let delta = a.t[i] - a.t[g.touch];
        let c = if g.success {
            ease(delta, -0.096 + 0.039 * g.run, 0.066 - 0.021 * g.run)
                * (1. - ease(delta, 0.317, 0.579))
        } else {
            ease(u, -0.111, 0.089) * 0.273 * (1. - ease(u, 0.13, 0.362))
        };
        let f = window(u, -g.attack, -0.099, 0.181, g.leave + 0.212) * g.live[i];
        close.push(c);
        flex.push(if g.success {
            f.max(0.91 * c * g.live[i])
        } else {
            f
        });
    }
    shape_transition(&mut a.r, g.s, &[profile], &old, &flex, &close);
}

pub(in crate::stride) fn keep_bottle(a: &mut Body, s: f64) -> Vec<Shape> {
    let n = a.t.len();
    let mut center = Vec::with_capacity(n);
    let mut guide = Vec::with_capacity(n);
    let mut shapes = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);
    for (i, &t) in a.t.iter().enumerate() {
        let axes = &a.axes[i];
        let tilt = 0.186 + 0.067 * (t * 8.4 + 0.826).sin();
        let inward = mv(
            &mul_mat(axes, &ry(-s * (0.517 + 0.081 * (t * 6.62).cos()))),
            scale(EX, -s),
        );
        let (profile, r) = orient_grip(s, "vessel", 0.033, tilt, EY, inward);
        shapes.push(profile);
        rotations.push(r);
        let local = [
            s * (0.188 + 0.018 * (t * 5.1).cos()),
            0.169 + 0.017 * (t * 6. + 0.31).sin(),
            0.249 + 0.019 * (t * 7.32).sin(),
        ];
        center.push(add(a.root[i], mv(axes, local)));
        guide.push(mv(axes, unit([0.335 * s, -0.747, -0.458])));
    }
    let vertical = smooth(&center.iter().map(|c| c[1]).collect::<Col>(), 0.091 * a.hz);
    for (p, h) in center.iter_mut().zip(vertical) {
        p[1] = mix(p[1], h, 0.556);
    }
    let old = a.r.clone();
    let on = vec![1.; n];
    let hold = bend_pose(
        &mut a.r, &a.root, s, &center, &rotations, &guide, &shapes, &on, a.hz, 0.236, 0.031,
    );
    shape_transition(&mut a.r, s, &shapes, &old, &on, &on);
    let rotation: Vec<_> = hold
        .axis
        .iter()
        .map(|&axis| expv(scale(rotvec(&align(EY, axis)), 0.436)))
        .collect();
    let blocks = skill_object::stand_object("bottle", 0.033, 0.177);
    a.objects.push(skill_object::object_motion(
        "随身水瓶",
        &a.t,
        &hold.point,
        &rotation,
        blocks,
        None,
        None,
    ));
    shapes
}
