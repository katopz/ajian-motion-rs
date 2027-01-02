//! The box in the hands: where it goes, and how far the trunk goes with it.
use super::Carry;
use crate::linalg::{mul_mat, mv, tr, Vec3};
use crate::stride::{
    action::{envelope, legs_from_anchors},
    reach::joint_offset,
    signal::{gradient, interp},
    skill_grip::wrist,
    state::Col,
    vectors::*,
};

pub(super) fn nearest(x: impl Iterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, v) in x.enumerate() {
        if v.abs() < best.1 {
            best = (i, v.abs());
        }
    }
    best.0
}

pub(super) fn box_path(a: &mut Carry) {
    let (p, t, hz, n) = (&a.p, &a.t, a.hz, a.n());
    let load = p.load;
    // The load moves in the phase of the torso, but the peaks of its yaw and
    // of its vertical response trail each step.
    let held_depth =
        0.265 + 0.51 * (p.depth - 0.265) + 0.038 * ease(p.width, 0.372, 0.487) - 0.014 * load;
    let held_height = a.settle.carry_height.clamp(0.943, 1.086) + 0.27 * (p.size - 0.274);
    let mut yaw = smooth(&a.col(|i| a.h[i] + 0.48 * a.spin[i]), 0.072 * hz);
    let speed = gradient(&yaw, t);
    for (y, v) in yaw.iter_mut().zip(&speed) {
        *y -= 0.074 * v;
    }
    let axis = |k: usize| gradient(&a.root.iter().map(|p| p[k]).collect::<Col>(), t);
    let [dx, dy, dz] = [0, 1, 2].map(axis);
    let der: Vec<Vec3> = (0..n)
        .map(|i| mv(&ry(-a.h[i]), [dx[i], dy[i], dz[i]]))
        .collect();
    let slip = smooth(&a.col(|i| der[i][0]), 0.076 * hz);
    let heave = smooth(&a.col(|i| der[i][1]), 0.069 * hz);
    let mut center = Vec::with_capacity(n);
    let mut tip = Col::with_capacity(n);
    let mut roll = Col::with_capacity(n);
    for i in 0..n {
        let (bob, offer) = (a.bob[i], a.offer[i]);
        let heel = limit(0.016 * heave[i], -0.022, 0.022, 0.002);
        let fz = held_depth + 0.006 * (3.0 * t[i]).sin() + offer * 0.226;
        let iy = held_height + offer * (1.057 - held_height);
        let fore = [
            -0.032 * slip[i] + 0.005 * bob,
            iy - 0.906 - heel + 0.003 * bob,
            fz,
        ];
        center.push(add(a.root[i], mv(&ry(yaw[i]), fore)));
        tip.push(0.001 + 0.048 * load + 0.011 * bob - 0.019 * (t[i] * 3.22).sin());
        roll.push(-0.034 * speed[i] + 0.0081 * bob);
    }
    for b in &a.stations {
        for i in 0..n {
            let (v, f) = (b.u[i], b.f.at[i]);
            // The box stays on its support until the load has transferred.
            let phi = 1. - smoother(v, 0.531, 1.168);
            let reach = 1. - smoother(v, 0.016, 0.295 + 0.151 * b.high);
            let up = smoother(v, -0.014, 0.175);
            let pull = smoother(v, 0.071, 0.519 + 0.125 * b.high);
            let mut y = b.height + (f.hand - b.f.touch.hand);
            if b.height < 0.925 {
                y = limit(y, b.height - 0.001, 1.462, 0.004);
            }
            if b.height > 0.538 {
                // Clear a shelf that is taller than the final carry.
                let cap = smoother(v, 0.01, 0.384) * (1. - smoother(v, 0.393, 0.846));
                y += cap * (0.018 + 0.037 * ease(b.height, 0.834, 1.151));
            }
            let recovery = f.distance + 0.43 * (p.depth - 0.266) * pull;
            let gap = mix(
                recovery,
                f.distance * 0.33 + 0.67 * b.f.end.distance,
                pull * 0.54,
            );
            let rel = mv(&tr(&b.ori), sub(a.root[i], b.anchor));
            let mut local = [
                rel[0] * smoother(v, 0.057, 0.58) * 0.77,
                y - b.height,
                rel[2] + gap,
            ];
            // The lower edge goes around the knees on the way up.
            let clear = smoother(v, 0.037, 0.228) * (1. - smoother(v, 0.274, 0.638));
            local[2] += (0.043 + 0.225 * (p.depth - 0.25)) * b.low * clear;
            let mut route = mix3(b.anchor, add(b.anchor, mv(&b.ori, local)), up);
            for k in [0, 2] {
                route[k] = mix(b.anchor[k], route[k], 1. - reach);
            }
            center[i] = mix3(center[i], route, phi);
            yaw[i] = mix(yaw[i], b.face, phi * (0.758 + 0.242 * reach));
            roll[i] = mix(roll[i], 0.006 * a.bob[i] * up, phi);
            tip[i] = mix(tip[i], up * (0.048 + 0.051 * load) * (v * 3.81).sin(), phi);
        }
    }
    if a.give() {
        // The receiver takes over and continues the movement of the box.
        let k = nearest((0..n).map(|i| a.released(i)));
        let direction = mv(&ry(a.h[n - 1]), EZ);
        let drift = add(scale(direction, 0.639), scale(EY, 0.117));
        let (from, facing) = (center[k], yaw[k]);
        for i in 0..n {
            let u = a.released(i);
            let moved = add(from, scale(drift, u.max(0.)));
            center[i] = mix3(center[i], moved, smoother(u, -0.02, 0.178));
            yaw[i] = mix(yaw[i], facing, smoother(u, -0.041, 0.159));
        }
    }
    a.item = center;
    a.item_rotation = (0..n)
        .map(|i| mul_mat(&ry(yaw[i]), &xyz(tip[i], 0., roll[i])))
        .collect();
}

/// Pay for a far reach with the trunk before the hands arrive, and with the
/// path of the box while it is in the air.
pub(super) fn reach_limits(a: &mut Carry) {
    let (hz, n) = (a.hz, a.n());
    let give = a.give();
    for _ in 0..4 {
        let mut debt = Col::with_capacity(n);
        let mut between = Vec::with_capacity(n);
        for i in 0..n {
            let plate = mv(&a.item_rotation[i], EX);
            let [left, right] = [-1., 1.].map(|s| {
                let shoulder = add(a.root[i], joint_offset(&a.r[i], wrist(s) - 2));
                let hand = add(a.item[i], scale(plate, s * (0.5 * a.p.width + 0.033)));
                let u = sub(hand, shoulder);
                let depth = length(u);
                (
                    depth - 0.454 + 0.005 * a.p.load,
                    scale(u, 1. / depth.max(0.02)),
                )
            });
            debt.push(left.0.max(right.0));
            between.push(unit(add(left.1, right.1)));
        }
        // A free approach of the palms never pulls the pelvis down.
        let (times, valid): (Col, Col) = (0..n)
            .filter(|&i| a.t[i] >= a.c && a.t[i] <= a.u)
            .map(|i| (a.t[i], debt[i]))
            .unzip();
        let held = a.col(|i| interp(a.t[i], &times, &valid));
        let cost = envelope(&held, hz * 0.062, 0.002);
        for i in 0..n {
            let (u, v) = (a.taken(i), a.released(i));
            let reach = smoother(u, -0.298, -0.045) * (1. - smoother(v, 0.028, 0.268));
            let mut pulling = smoother(u, 0.053, 0.315) * (1. - smoother(v, -0.339, -0.069));
            if give {
                pulling = pulling.max(a.offer[i] * 0.367);
            }
            let change = scale(between[i], reach * cost[i] * 0.872);
            a.root[i] = add(a.root[i], scale(change, 1. - pulling));
            a.item[i] = sub(a.item[i], scale(change, pulling));
        }
        legs_from_anchors(&mut a.root, &mut a.r, &a.feet, hz, 0.161, 0.075, None);
    }
}
