//! Trunk, arms and knees of a planted turn.
use super::{
    super::{
        action::spine,
        feet::{bend_chain, solve_legs},
        pose::Swing,
        state::{Foot, State},
        vectors::*,
    },
    Cut, Tuning,
};
use crate::linalg::{dot3, mv, Vec3};

/// The ribs lead the pelvis through the turn, and the head leads the ribs.
pub(in crate::stride) fn shoulders(a: &State, d: &Cut, r: &mut World) {
    let y = |k: &str| &a.y[k];
    let (hip_roll, hip_yaw) = (y("hip_roll"), y("hip_yaw"));
    let (chest_yaw, chest_roll) = (y("chest_yaw"), y("chest_roll"));
    for (i, row) in r.iter_mut().enumerate() {
        let side = d.lateral[i];
        let nod = 0.242 * d.forward[i] + 0.035 + 0.017 * (12. * d.u[i]).sin();
        let target = spine(
            a.h[i],
            d.forward[i],
            d.incline[i],
            0.392 * hip_yaw[i],
            d.rib[i] - a.h[i] + 0.421 * chest_yaw[i],
            -0.34 * side + 0.33 * hip_roll[i],
            d.roll[i] + 0.302 * chest_roll[i],
            side,
            limit(nod, -0.148, 0.216, 0.018),
            d.neck[i] - a.h[i],
            -0.285 * side,
            0.,
        );
        for j in [2, 3, 4, 5, 6, 32] {
            row[j] = blend(&row[j], &target[j], d.active[i]);
        }
    }
}

/// The outer arm swings back against the turn while the inner one drives.
pub(in crate::stride) fn pump(a: &mut State, d: &Cut) {
    for (k, s) in [("l_", -1.), ("r_", 1.)] {
        let outer = s != d.side;
        let aim = &d.elbows[usize::from(!outer)];
        let throw = if outer { -1. } else { 1. };
        let (upper, fore) = (format!("{k}up_arm"), format!("{k}fore"));
        let high = a.y[&upper].clone();
        let fresh = a.col(|i| {
            let pulse = (-((d.u[i] + 0.103) / 0.25).powi(2)).exp();
            0.743 * high[i] - 0.098 - 0.16 * d.sharp + 0.262 * throw * pulse
        });
        a.y.edit(&upper, |i, v| mix(v, fresh[i], d.body[i]));
        a.y.edit(&fore, |i, low| {
            let elbow = limit(0.674 * (low - high[i]) + 0.326 * aim[i], 1.04, 1.927, 0.076);
            mix(low, fresh[i] + elbow, d.body[i])
        });
    }
}

/// Widen the arms for balance while the turn is loaded.
pub(in crate::stride) fn guard(d: &Cut, s: f64, swing: &mut Swing) {
    let side = if s == d.side { -1. } else { 1. };
    for (i, &u) in d.u.iter().enumerate() {
        let w = d.body[i] * d.load;
        let press = smoother(u, -0.64, -0.231) * (1. - smoother(u, -0.024, 0.291));
        let widen = side * press * 0.108 + 0.117 * w;
        swing.side[i] += 0.165 * w + widen * w;
        swing.low[i] += 0.134 * w - 0.092 * press * w * side;
    }
}

/// Knee and ankle of both legs with the knee poles turned by `q`.
fn shins(a: &State, feet: &[Foot; 2], r: &World, i: usize, q: [f64; 2]) -> [(Vec3, Vec3); 2] {
    [(69, 0), (83, 1)].map(|(l, k)| {
        let hip = add(a.root[i], mv(&r[i][1], bone(l)));
        let hint = mv(&ry(a.h[i] + feet[k].pole[i] + q[k]), EZ);
        let (upper, lower) = (length(bone(l + 1)), length(bone(l + 2)));
        bend_chain(hip, feet[k].ank[i], hint, upper, lower)
    })
}

/// The nearest points of two shins, as parts of each, and the span between them.
pub(in crate::stride) fn near_gap(left: (Vec3, Vec3), right: (Vec3, Vec3)) -> (f64, f64, Vec3) {
    let (u, v) = (sub(left.1, left.0), sub(right.1, right.0));
    let r = sub(right.0, left.0);
    let (a, b, c) = (dot3(u, u), dot3(u, v), dot3(v, v));
    let (d, e) = (dot3(u, r), dot3(v, r));
    let x = ((c * d - b * e) / (a * c - b * b).max(0.00000001)).clamp(0., 1.);
    let y = ((b * x - e) / c).clamp(0., 1.);
    let x = ((b * y + d) / a).clamp(0., 1.);
    (x, y, sub(add(r, scale(v, y)), scale(u, x)))
}

/// Let the hip turn the free knee away from the loaded one.
pub(in crate::stride) fn knees_before_exit(
    a: &State,
    d: &Cut,
    b: &Tuning,
    feet: &mut [Foot; 2],
    r: &mut World,
) {
    const ROTATE: f64 = 0.29;
    let width = b.separation + 0.004 * d.fast;
    let mut q = vec![[0.; 2]; a.n()];
    let widest = |q: &[[f64; 2]]| q.iter().flatten().fold(0_f64, |m, x| m.max(x.abs()));
    for _ in 0..2 {
        let near: Vec<_> = (0..a.n())
            .map(|i| {
                let legs = shins(a, feet, r, i, q[i]);
                let (x, y, span) = near_gap(legs[0], legs[1]);
                // More room is reserved at the knees than at the ankles.
                let close = width - 0.042 * (0.5 * (x + y)).min(1.);
                (legs, x, y, span, close)
            })
            .collect();
        if near.iter().all(|(.., span, close)| length(*span) > *close) {
            break;
        }
        let next: Vec<[f64; 2]> = near
            .into_iter()
            .enumerate()
            .map(|(i, (legs, x, y, span, close))| {
                let sep = length(span);
                let lateral = [a.r[i][0][0], a.r[i][1][0], a.r[i][2][0]];
                let fixed = 0.012 * softplus((0.59 * close - dot3(span, lateral)) / 0.012);
                let force = mix(
                    (close - sep).max(0.),
                    fixed,
                    0.72 * (1. - smoother(sep, close * 0.9, close * 1.31)),
                ) * (1. - smoother(sep, close * 0.87, close * 1.37))
                    * d.active[i];
                // The linearized change of separation at each hip.
                let moved = shins(a, feet, r, i, [q[i][0] + 0.001, q[i][1] + 0.001]);
                let way = unit(add(scale(unit(span), 0.52), scale(lateral, 0.74)));
                let gain: [f64; 2] = std::array::from_fn(|k| {
                    let change = scale(sub(moved[k].0, legs[k].0), 1000.);
                    dot3(change, way) * [-(1. - x), 1. - y][k]
                });
                let weight: [f64; 2] = std::array::from_fn(|k| {
                    let free = 1. - feet[k].lock[i].clamp(0., 1.);
                    (0.61 + 0.39 * free).powi(2)
                });
                let power = gain[0] * gain[0] * weight[0] + gain[1] * gain[1] * weight[1];
                let limits = [(-ROTATE, 0.027), (-0.027, ROTATE)];
                std::array::from_fn(|k| {
                    let shift = gain[k] * weight[k] * (force / power.max(0.0062));
                    let turn = shift.clamp(limits[k].0, limits[k].1);
                    (q[i][k] + turn * 0.976).clamp(-ROTATE, ROTATE)
                })
            })
            .collect();
        let soft = [0, 1].map(|k: usize| {
            smooth(
                &next.iter().map(|q| q[k]).collect::<Vec<_>>(),
                0.048 * a.p.hz,
            )
        });
        q = (0..a.n()).map(|i| [soft[0][i], soft[1][i]]).collect();
        if widest(&q) < 0.0005 {
            break;
        }
    }
    if widest(&q) < 0.0002 {
        return;
    }
    for (k, f) in feet.iter_mut().enumerate() {
        for (pole, q) in f.pole.iter_mut().zip(&q) {
            *pole += q[k];
        }
    }
    solve_legs(a, feet, r);
}
