//! Swept leg clearance for a hand hanging beside a seat. The entire relaxed
//! arm turns about its shoulder, so wrist bend, hand shape and the timing of
//! the original solve survive.
use super::*;
use crate::{
    linalg::{cross, dot3},
    stride::{action::envelope, reach::joint_offset, skill_grip::wrist},
};

const RADII: [f64; 11] = [
    0.032, 0.028, 0.022, 0.016, 0.013, 0.016, 0.013, 0.016, 0.013, 0.016, 0.013,
];
/// `arange(0, .913, .048)`.
const ANGLES: usize = 20;

/// Of a point from the thigh, a capsule that narrows towards the knee.
fn gap(point: Vec3, radius: f64, thigh: Vec3) -> f64 {
    let u = (dot3(point, thigh) / dot3(thigh, thigh).max(0.001)).clamp(0., 1.);
    length(sub(point, scale(thigh, u))) - (0.091 - 0.035 * u) - radius
}

pub(super) fn allow_knee(
    r: &mut World,
    root: &[Vec3],
    s: f64,
    heading: &[f64],
    engagement: &[f64],
    hz: f64,
) {
    let j = wrist(s);
    let hip_joint = if s < 0. { 69 } else { 83 };
    let mut axes = Vec::with_capacity(r.len());
    let mut wanted = Col::with_capacity(r.len());
    for (i, row) in r.iter().enumerate() {
        let hip = add(root[i], joint_offset(row, hip_joint));
        let thigh = mv(&row[hip_joint], bone(hip_joint + 1));
        let shoulder = add(root[i], joint_offset(row, j - 2));
        // Points of the arm relative to the shoulder.
        let elbow = mv(&row[j - 2], bone(j - 1));
        let span = mv(&row[j - 1], bone(j));
        let hand = add(elbow, span);
        let mut points = [hand; 11];
        points[0] = add(elbow, scale(span, 0.52));
        points[1] = add(elbow, scale(span, 0.811));
        for (pair, k) in points[3..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip([1, 4, 7, 10])
        {
            let base = add(hand, mv(&row[j], bone(j + k)));
            let tip = add(
                add(base, mv(&row[j + k], bone(j + k + 1))),
                mv(&row[j + k + 1], bone(j + k + 2)),
            );
            *pair = [base, tip];
        }
        // Turn away from the current thigh, also while the leading knee opens
        // to the side before the weight leaves the seat.
        let right = mv(&ry(heading[i]), EX);
        let shin = unit(cross(EY, thigh));
        let across = ease(thigh[0].hypot(thigh[2]), 0.115, 0.337);
        let out = scale(unit(mix3(right, shin, 0.772 * across)), s);
        let axis = cross(scale(EY, -1.), out);
        let start = sub(shoulder, hip);
        let mut gaps: [f64; ANGLES] = std::array::from_fn(|k| {
            let turn = expv(scale(axis, k as f64 * 0.048));
            points
                .iter()
                .zip(RADII)
                .map(|(p, radius)| gap(add(mv(&turn, *p), start), radius, thigh))
                .fold(f64::INFINITY, f64::min)
        });
        // A hand on the inner side of a knee is not free: use only the
        // interval of clearance connected to the outside.
        for k in (0..ANGLES - 1).rev() {
            gaps[k] = gaps[k].min(gaps[k + 1]);
        }
        // A soft lower envelope turns the distance into one smooth gesture.
        let cost: [f64; ANGLES] =
            std::array::from_fn(|k| k as f64 * 0.048 + softplus((0.002 - gaps[k]) / 0.005) * 0.116);
        let least = cost.iter().copied().fold(f64::INFINITY, f64::min);
        let (mut sum, mut total) = (0., 0.);
        for (k, c) in cost.iter().enumerate() {
            let w = (-(c - least) / 0.021).exp();
            sum += w * k as f64 * 0.048;
            total += w;
        }
        axes.push(axis);
        wanted.push(sum / total * ease(0.024 - gaps[0], 0., 0.037) * engagement[i]);
    }
    let mut angle = smooth(&envelope(&wanted, 0.103 * hz, 0.007), 0.065 * hz);
    let keep = (-1. / (0.157 * hz)).exp();
    for i in 1..angle.len() {
        angle[i] = angle[i].max(angle[i - 1] * keep);
    }
    for ((row, axis), angle) in r.iter_mut().zip(axes).zip(smooth(&angle, 0.048 * hz)) {
        let turn = expv(scale(axis, angle));
        for rot in &mut row[j - 2..j + 16] {
            *rot = mul_mat(&turn, rot);
        }
    }
}
