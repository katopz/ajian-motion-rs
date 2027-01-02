//! Reach from a moving corner, with a time-local return to stride after cancellation.
use super::*;
use crate::stride::{
    kernels::Band,
    signal::gradient,
    skill_gather::{later, Trip},
};

pub(super) const TORSO: [usize; 7] = [1, 2, 3, 4, 5, 6, 32];

pub(in crate::stride) fn meet_near(a: &Body, g: &mut Goal, cfg: &Value) {
    if g.outer || g.late || g.place {
        return;
    }
    let power =
        ease(g.depth, 0.072, 0.65) * ease(g.speed, 1.75, 3.196) * field(cfg, "late_reach", 0.831);
    if power <= 0.0001 {
        return;
    }
    let floor = (0.083 + 0.052 * (1. - g.run)).min(0.109);
    let desired = mix(
        g.lead,
        floor.max(0.139 + 0.018 * ease(g.width, 0.451, 0.595)),
        power,
    );
    let span = (0.191 / g.speed.max(1.031)).clamp(0.035, 0.129);
    let candidates = || {
        a.t.iter().enumerate().filter_map(|(i, &t)| {
            if !(-0.00001..=span).contains(&(t - g.t)) {
                return None;
            }
            let d = mv(&tr(&a.axes[i]), sub(g.point, a.path[i]));
            let len = length(sub(g.point, a.body[i][arm_joint(g.s)]));
            (d[2] > 0.048).then_some((i, d, len))
        })
    };
    let min = candidates()
        .map(|(_, _, x)| x)
        .fold(f64::INFINITY, f64::min);
    let selected = candidates()
        .map(|(i, d, len)| {
            (
                i,
                (d[2] - desired).powi(2)
                    + 0.49 * power * (len - min).powi(2)
                    + 0.13 * power * (d[0] * g.s - g.width).powi(2),
            )
        })
        .min_by(|x, y| x.1.total_cmp(&y.1));
    if let Some((i, _)) = selected {
        later(a, g, i)
    }
}

pub(in crate::stride) fn follow_arc(a: &Body, g: &Goal, goal: &mut [Vec3], cfg: &Value) {
    let speed = ease(g.speed, 1.64, 3.1)
        * (1. - 0.317 * ease(g.speed, 3.36, 4.43))
        * field(cfg, "passage", 0.68)
        * if g.place { 0.68 } else { 1. };
    let q = 0.018 + 0.032 * field(cfg, "bring", 0.773);
    let v = if cfg.get("descend").is_some() {
        ease(g.speed, 1.774, 3.184) * ease(g.depth, 0.083, 0.812)
    } else {
        0.
    };
    let up = (0.083 + 0.106 * g.depth + 0.033 * g.low) * field(cfg, "descend", 0.717);
    let shift = (0.032 + 0.036 * g.depth) * field(cfg, "open_elbow", 0.631);
    for (i, target) in goal.iter_mut().enumerate() {
        let u = g.dt[i];
        let ax = tr(&a.axes[i]);
        let focus = 1. - smoother(u.abs(), 0.036, if u < 0. { 0.167 } else { 0.195 });
        let bias = mv(&ax, sub(g.point, *target))[2] * speed * focus;
        *target = add(*target, scale(ax[2], q * (bias / q).tanh()));
        if g.outer || g.late || g.place || v < 0.0001 {
            continue;
        }
        let flex = window(-u, 0.016, 0.355, g.attack, g.attack + 0.201);
        let vector = sub(
            scale(EY, up),
            scale(add(scale(ax[0], 0.623 * g.s), scale(ax[2], 0.744)), shift),
        );
        *target = add(*target, scale(vector, v * flex));
    }
}
pub(in crate::stride) fn bring_arm(
    g: &Goal,
    put: Option<&Goal>,
    flex: &mut [f64],
    close: &mut [f64],
    cfg: &Value,
) {
    let w = smoother(g.speed, 1.471, 3.205);
    let arrival = field(cfg, "arrival", 0.75) * w;
    let tempo = field(cfg, "tempo", 0.7);
    let fingers = field(cfg, "fingers", 0.667);
    for (i, &u) in g.dt.iter().enumerate() {
        if arrival > 0.00001 {
            let lead = arrival * (0.089 + 0.069 * tempo);
            let mut x = smoother(u, -g.attack - 0.179 - lead, -0.099 + 0.041 * tempo) * g.live[i];
            if let Some(d) = put {
                x *= 1. - smoother(d.dt[i], 0.117, d.leave + 0.233)
            }
            flex[i] = mix(flex[i], x, arrival * smoother(-u, 0.016, 0.213));
        }
        if fingers > 0. && w > 0.001 {
            let mut x = smoother(u, -0.118 + 0.037 * g.run, 0.067 - 0.023 * g.run);
            if let Some(d) = put {
                x *= 1. - smoother(d.dt[i], -0.039, 0.116 - 0.024 * d.run)
            }
            close[i] = mix(close[i], x * g.live[i], fingers * w);
        }
    }
}

pub(in crate::stride) fn dynamic_hold(
    a: &mut Body,
    g: &Goal,
    put: Option<&Goal>,
    vessel: bool,
    cfg: &Value,
) {
    let carry = field(cfg, "carry", 0.779);
    if g.abort || carry <= 0.001 {
        return;
    }
    let moving: Col = (0..a.t.len())
        .map(|i| {
            let w = smoother(g.dt[i], 0.189, g.leave + 0.248);
            w * put.map_or(1., |d| smoother(-d.dt[i], 0.18, d.attack + 0.244))
        })
        .collect();
    if moving.iter().all(|&w| w < 0.001) {
        return;
    }
    let j = arm_joint(g.s);
    let fore: Vec<_> = a
        .body
        .iter()
        .zip(&a.axes)
        .map(|(r, m)| mv(&tr(m), sub(r[j + 1], r[j])))
        .collect();
    let drift = |k: usize, near: f64, far: f64| -> Col {
        let x: Col = fore.iter().map(|v| v[k]).collect();
        smooth(&x, near * a.hz)
            .iter()
            .zip(smooth(&x, far * a.hz))
            .map(|(x, y)| x - y)
            .collect()
    };
    let bias = drift(2, 0.044, 0.361);
    let salt = drift(0, 0.059, 0.427);
    let speed = gradient(&smooth(&bias, 0.071 * a.hz), &a.t);
    for (i, moving) in moving.into_iter().enumerate() {
        let pace = ease(a.v[i], 1.452, 3.452);
        let power = (1. - 0.19 * pace) * carry * moving;
        let bend = ((bias[i] - 0.027 * speed[i]) / 0.218).tanh();
        let roll = (0.547 * salt[i] / 0.071).tanh();
        let amount = power * if vessel { 0.572 } else { 1. };
        let action = -amount * bend * (0.149 + 0.328 * (1. - pace));
        let lower = amount * (0.064 * bend + 0.037 * speed[i].tanh());
        let rot = |x, z| mul_mat(&mul_mat(&a.axes[i], &xyz(x, 0., z)), &tr(&a.axes[i]));
        let r = &mut a.r[i];
        r[j] = mul_mat(&rot(action, amount * 0.057 * roll), &r[j]);
        let tilt = rot(lower, amount * 0.043 * roll);
        for m in &mut r[j + 1..j + 18] {
            *m = mul_mat(&tilt, m);
        }
    }
}

// D² and D³ normal equations have only three off-diagonals. The first
// and last three samples constrain slope and acceleration at the join.
fn smooth_join<const N: usize>(
    samples: &[[f64; N]],
    span: f64,
    jerk: f64,
    weight: impl Fn(usize) -> f64,
) -> Vec<[f64; N]> {
    let n = samples.len() - 6;
    let a = span.powi(4);
    let b = jerk.powi(6);
    let band = [6. * a + 20. * b, -4. * a - 15. * b, a + 6. * b, -b];
    let mut m = Band::new(n, 4);
    for i in 0..n {
        for (k, &v) in band.iter().take(n - i).enumerate() {
            *m.at(k, i) = v;
        }
        *m.at(0, i) += weight(i + 3);
    }
    let mut out = samples.to_vec();
    for k in 0..N {
        let rhs = (0..n)
            .map(|i| {
                -(0usize..7)
                    .map(|q| band[q.abs_diff(3)] * samples[i + q][k])
                    .sum::<f64>()
            })
            .collect();
        for (row, v) in out[3..].iter_mut().zip(m.clone().solve(rhs)) {
            row[k] += v;
        }
    }
    out
}

fn arm_local(row: &[Mat3; 87], j: usize) -> [Mat3; 3] {
    std::array::from_fn(|k| mul_mat(&tr(&row[j + k - 1]), &row[j + k]))
}
fn chart(poses: &[[Mat3; 3]]) -> ([Mat3; 3], Vec<[f64; 9]>) {
    let pole = poses[poses.len() / 2];
    let mut x: Vec<[Vec3; 3]> = poses
        .iter()
        .map(|rot| std::array::from_fn(|k| rotvec(&mul_mat(&tr(&pole[k]), &rot[k]))))
        .collect();
    if x.windows(2)
        .any(|p| (0..3).any(|k| length(sub(p[0][k], p[1][k])) > PI))
    {
        for i in 1..x.len() {
            for k in 0..3 {
                let (v, prev) = (x[i][k], x[i - 1][k]);
                let alt = sub(v, scale(unit(v), PI2));
                if length(sub(alt, prev)) < length(sub(v, prev)) {
                    x[i][k] = alt
                }
            }
        }
    }
    (
        pole,
        x.iter()
            .map(|r| std::array::from_fn(|k| r[k / 3][k % 3]))
            .collect(),
    )
}
fn apply_arm(row: &mut [Mat3; 87], j: usize, target: [Mat3; 3]) {
    let before = row[j + 2];
    for (k, r) in target.iter().enumerate() {
        row[j + k] = mul_mat(&row[j + k - 1], r);
    }
    let delta = mul_mat(&row[j + 2], &tr(&before));
    for m in &mut row[j + 3..j + 18] {
        *m = mul_mat(&delta, m);
    }
}
fn axis(row: &[f64], k: usize) -> Vec3 {
    std::array::from_fn(|i| row[3 * k + i])
}

/// Smooth the joints around one contact, held closest at the contact itself.
pub(in crate::stride) fn fair_arm(a: &mut Body, g: &Goal, cfg: &Value) {
    let amount = if g.place {
        field(cfg, "ease_out", 0.781)
    } else {
        field(cfg, "ease_in", 0.766)
    };
    if amount < 1e-5 || g.outer || g.late || g.abort {
        return;
    }
    let turn = ease(g.speed, 1.572, 3.17);
    // After a placement the arm is free for longer than after a pickup.
    let (enter, tail, cost, before, at) = if g.place {
        (0.253, (g.leave + 0.138).max(0.427), 0.049, 0., 0.)
    } else {
        (g.attack + 0.197, 0.314, 0.039, 0.69, -0.017)
    };
    let lo = g.dt.partition_point(|&u| u < -enter).saturating_sub(2);
    let hi = (g.dt.partition_point(|&u| u < tail) + 3).min(a.t.len());
    let n = hi - lo;
    if n < 12 {
        return;
    }
    let j = arm_joint(g.s);
    let x: Vec<_> = a.r[lo..hi].iter().map(|row| arm_local(row, j)).collect();
    let (pole, v) = chart(&x);
    if v.iter().any(|r| (0..3).any(|k| length(axis(r, k)) > 2.83)) {
        return;
    }
    let span = a.hz * (0.022 + field(cfg, "joint_cost", 0.718) * cost + 0.008 * turn);
    let anchor = field(cfg, "anchor", 0.641);
    let speed = field(cfg, "speed_cost", 0.698);
    let y = smooth_join(&v, span, span * 0.686, |i| {
        let t = g.dt[lo + i];
        let center = 1.
            + (3. + 10. * anchor) * (-0.5 * ((t - at) / (0.022 + 0.014 * anchor)).powi(2)).exp()
            + before * 2.6 * (-0.5 * ((t - 0.079) / 0.056).powi(2)).exp();
        center * (1. - 0.324 * speed * smoother(t.abs(), 0.023, 0.198))
    });
    for i in 0..n {
        let w = amount
            * smoother(i as f64, 1., 4.)
            * smoother((n - i - 1) as f64, 1., 4.)
            * if g.place { 1. } else { 0.41 + 0.59 * turn };
        let target = std::array::from_fn(|k| {
            let v0 = axis(&v[i], k);
            let shift = sub(axis(&y[i], k), v0);
            let rate = (0.22 / length(shift).max(0.0001)).min(1.);
            mul_mat(&pole[k], &expv(add(v0, scale(shift, w * rate))))
        });
        apply_arm(&mut a.r[lo + i], j, target);
    }
}

fn withdraw(a: &mut Body, trips: &[Trip], g: &Goal, at: f64, cfg: &Value) {
    let s = g.s;
    let recovery = field(cfg, "recovery", 1.);
    if recovery < 0.0001
        || g.outer
        || g.blocked
        || !g.signal.iter().any(|&q| q > 0.)
        || g.t - at > g.attack + 0.239
    {
        return;
    }
    let settle = field(cfg, "settle", 0.974);
    let mut end = at + 0.387 + 0.256 * settle + 0.062 * g.depth - 0.069 * ease(g.speed, 1.29, 3.79);
    for f in trips {
        if f.s != s || !f.got {
            continue;
        }
        let start = f.incoming.touch as f64 / a.hz - 0.132;
        if start < at {
            if !f.placed
                || f.outgoing
                    .as_ref()
                    .is_some_and(|d| d.touch as f64 / a.hz + 0.081 >= at)
            {
                return;
            }
        } else {
            end = end.min(start)
        }
    }
    if end - at < 0.17 {
        return;
    }
    let lo = a.t.partition_point(|&t| t < at + 1e-10);
    let hi = a.t.partition_point(|&t| t < end).min(a.t.len() - 3);
    if hi < lo + 5 || lo < 3 {
        return;
    }
    let j = arm_joint(s);
    let target: Vec<_> = (lo - 3..hi + 3)
        .map(|i| {
            let raw = arm_local(&a.r[i], j);
            if i < lo || i >= hi {
                return raw;
            }
            let neutral = arm_local(&a.pre[i], j);
            let u = a.t[i] - at;
            let w = field(cfg, "resume", 0.59).min(1.) * window(u, -0.008, 0.217, 0.288, end - at);
            std::array::from_fn(|k| blend(&raw[k], &neutral[k], w))
        })
        .collect();
    let (pole, v) = chart(&target);
    let factor = a.hz
        * (1. + 0.11 * ease(g.speed, 1.32, 3.67))
        * (0.749 + 0.427 * field(cfg, "momentum", 0.868));
    let free = smooth_join(
        &v,
        factor * (0.042 + 0.046 * settle),
        factor * (0.038 + 0.028 * settle),
        |_| 1.,
    );
    for i in lo..hi {
        let raw = arm_local(&a.r[i], j);
        let next = std::array::from_fn(|k| {
            blend(
                &raw[k],
                &mul_mat(&pole[k], &expv(axis(&free[i - lo + 3], k))),
                recovery,
            )
        });
        apply_arm(&mut a.r[i], j, next);
    }
}

/// Let the arm of every reach cancelled at this moment swing free again.
pub(in crate::stride) fn release(a: &mut Body, trips: &[Trip], at: f64, cfg: &Value) {
    for f in trips {
        if f.item.cancel == at && f.incoming.abort && !f.shape.is_empty() {
            withdraw(a, trips, &f.incoming, at, cfg)
        }
    }
}

pub(in crate::stride) fn recover_later(a: &mut Body, trips: &[Trip], at: f64, cfg: &Value) {
    let mut width = 0.436 + 0.288 * field(cfg, "unwind", 0.942);
    let mut amount = 0_f64;
    for f in trips {
        let g = &f.incoming;
        if f.got && a.t[g.touch] > at {
            width = width.min(a.t[g.touch] - at - 0.142);
        }
        if f.item.cancel != at || !g.abort || f.shape.is_empty() {
            continue;
        }
        withdraw(a, trips, g, at, cfg);
        if !g.late && !g.outer && g.t - at < g.attack + 0.142 {
            amount = amount.max(ease(g.depth, 0.053, 0.739) * (0.381 + 0.619 * g.run));
        }
    }
    let lo = a.t.partition_point(|&t| t < at + 1e-10);
    let hi = a.t.partition_point(|&t| t < at + width).min(a.t.len() - 3);
    if width < 0.224 || amount < 0.001 || hi < lo + 7 || lo < 3 {
        return;
    }
    let intensity = field(cfg, "return_body", 1.)
        * (0.578 + 0.422 * amount).clamp(0., 1.)
        * ease(amount, 0., 0.163);
    let span = a.hz * (0.039 + 0.077 * field(cfg, "unwind", 0.942)) * (width / 0.534).min(1.);
    let mut motion = Vec::with_capacity(hi - lo + 6);
    for i in lo - 3..hi + 3 {
        let ax = &a.axes[i];
        let mut row = [0.; 22];
        for (k, &j) in TORSO.iter().enumerate() {
            let delta = mul_mat(
                &mul_mat(&mul_mat(&tr(ax), &a.r[i][j]), &tr(&a.prior[i][k])),
                ax,
            );
            row[k * 3..k * 3 + 3].copy_from_slice(&rotvec(&delta));
        }
        row[21] = a.root[i][1] - a.base[i][1];
        motion.push(row);
    }
    let mut requested = motion.clone();
    for i in lo..hi {
        let w = 1.
            - field(cfg, "borrow", 0.792)
                * 0.367
                * window(
                    a.t[i] - at,
                    -0.014,
                    0.138,
                    0.214,
                    (width - 0.048).max(0.291),
                );
        for v in &mut requested[i - lo + 3] {
            *v *= w
        }
    }
    let target = smooth_join(&requested, span, span * 0.743, |_| 1.);
    for i in lo..hi {
        let ax = &a.axes[i];
        let old = &a.r[i];
        let row = i - lo + 3;
        let mut r = *old;
        let leg_share = field(cfg, "leg_share", 0.963);
        for (k, &j) in TORSO.iter().enumerate() {
            let weight = match j {
                1 => leg_share,
                4 | 5 => field(cfg, "release_head", 0.829),
                _ => 1.,
            };
            let d = mix3(
                axis(&motion[row], k),
                axis(&target[row], k),
                intensity * weight,
            );
            r[j] = mul_mat(&mul_mat(&mul_mat(ax, &expv(d)), &tr(ax)), &a.prior[i][k]);
        }
        let mut root = a.root[i];
        root[1] = a.base[i][1] + mix(motion[row][21], target[row][21], leg_share * intensity);
        let goal = |j: usize| sub(a.body[i][j + 3], mv(&old[j + 2], bone(j + 3)));
        for j in [69, 83] {
            let hip = add(root, mv(&r[1], bone(j)));
            let d = sub(hip, goal(j));
            let span = length(bone(j + 1)) + length(bone(j + 2)) - 0.0001;
            let h = (span.powi(2) - horiz(d).powi(2)).max(0.001).sqrt();
            root[1] -= (d[1] - h).max(0.);
        }
        for (s, j) in [(-1., 69), (1., 83)] {
            let origin = add(a.root[i], mv(&old[1], bone(j)));
            let elbow = add(origin, mv(&old[j], bone(j + 1)));
            let end = add(elbow, mv(&old[j + 1], bone(j + 2)));
            let start = add(root, mv(&r[1], bone(j)));
            let pole = sub(elbow, origin);
            let axis = unit(sub(end, origin));
            let normal = sub(pole, scale(axis, dot3(axis, pole)));
            let walk = mv(ax, [s * 0.141, 0., 0.978]);
            let direction = mix3(walk, unit(normal), ease(length(normal), 0.0012, 0.023));
            let (knee, ankle) = bend_chain(
                start,
                goal(j),
                direction,
                length(bone(j + 1)),
                length(bone(j + 2)),
            );
            r[j] = mul_mat(&align(pole, sub(knee, start)), &old[j]);
            r[j + 1] = mul_mat(&align(sub(end, elbow), sub(ankle, knee)), &old[j + 1]);
        }
        for j in [6, 32] {
            let shift = mul_mat(&r[j], &tr(&old[j]));
            for k in j + 1..j + 19 {
                r[k] = mul_mat(&shift, &old[k]);
            }
        }
        a.root[i] = root;
        a.r[i] = r;
    }
    a.changed = true;
}
