//! Loaded hand contact. Keep the elbow on a continuous branch across the
//! contact frame and resolve the wrist offset in the moving grip frame.
use super::{
    reach::{basis_xz, joint_offset, perpendicular, wrist_cap, ArmReach},
    skill_grip::{blend_arm, orient_grip, transition_hand, wrist, Shape},
    skill_pass::track_blend,
    vectors::*,
    weights::group,
};
use crate::linalg::{dot3, mul_mat, mv, tr, Mat3, Vec3};

#[allow(clippy::too_many_arguments)]
pub(super) fn rot_arm(
    s: f64,
    r: &mut World,
    up: &[Vec3],
    fore: &[Vec3],
    hand: &[Mat3],
    profile: &[Shape],
    on: &[f64],
    closure: &[f64],
    at: usize,
    hz: f64,
    caps: [f64; 3],
    soft: f64,
) {
    let prior = blend_arm(
        r,
        s,
        up,
        fore,
        hand,
        on,
        hz,
        soft,
        caps,
        0.006,
        |a, b, w| track_blend(a, b, w, at),
    );
    // The arm solve leaves the fingers intact. Copy only this hand while
    // reattaching it, using the wrist frames already gathered by blend_arm.
    let w = wrist(s);
    for (i, row) in r.iter_mut().enumerate() {
        let mut old: [Mat3; 16] = row[w..w + 16].try_into().unwrap();
        old[0] = prior[i];
        transition_hand(
            row,
            w,
            &old,
            &profile[i % profile.len()],
            on[i % on.len()],
            closure[i % closure.len()],
        );
    }
}

fn shoulders(s: f64, root: &[Vec3], r: &World) -> Vec<Vec3> {
    let k = wrist(s) - 2;
    r.iter()
        .zip(root)
        .map(|(row, &p)| add(p, joint_offset(row, k)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bar_pose(
    s: f64,
    root: &[Vec3],
    r: &mut World,
    goal: &[Vec3],
    axis: &[Vec3],
    inward: &[Vec3],
    pole: &[Vec3],
    on: &[f64],
    grasp: &[f64],
    at: usize,
    hz: f64,
    straight: f64,
    soft: f64,
) {
    let caps = [0.404, 0.416, 0.218];
    let arm = ArmReach::new(s, straight, 2.327, 0.019);
    let start = shoulders(s, root, r);
    let n = start.len();
    let bar: Vec<_> = axis.iter().copied().map(unit).collect();
    let mut tilt: Vec<_> = (0..n)
        .map(|i| {
            dot3(unit(sub(goal[i], start[i])), bar[i])
                .clamp(-0.56, 0.56)
                .asin()
        })
        .collect();
    let prepare = |i: usize, t: f64| orient_grip(s, "shaft", 0.026, t, bar[i], inward[i]);
    let (mut profile, mut ideal): (Vec<_>, Vec<_>) =
        tilt.iter().enumerate().map(|(i, &t)| prepare(i, t)).unzip();
    let mut hand = ideal.clone();
    let mut up = vec![[0.; 3]; n];
    let mut fore = up.clone();
    // Four coupled tilt updates, then two passes with the final grip.
    for pass in 0..6 {
        for i in 0..n {
            let target = sub(goal[i], mv(&hand[i], profile[i].origin));
            (up[i], fore[i], _, _) = arm.aim(start[i], target, pole[i]);
            if pass < 4 {
                let slope = dot3(fore[i], bar[i]).clamp(-0.835, 0.835).asin();
                tilt[i] = limit(mix(tilt[i], slope, 0.651), -0.742, 0.742, 0.062);
            }
        }
        if pass < 4 {
            for (i, t) in smooth(&tilt, hz * 0.041).into_iter().enumerate() {
                (profile[i], ideal[i]) = prepare(i, t);
            }
        }
        for i in 0..n {
            hand[i] = wrist_cap(s, fore[i], ideal[i], caps[0], caps[1], caps[2]);
        }
    }
    rot_arm(
        s, r, &up, &fore, &hand, &profile, on, grasp, at, hz, caps, soft,
    );
}

/// The calibrated flat hand and the frame of its contact plane.
pub(super) fn support_plane(s: f64) -> (Shape, Mat3) {
    let m = group("flats");
    let field = |a, b| m.vec(if s < 0. { a } else { b });
    let vectors = |data: &[f64], i: usize| data[3 * i..3 * i + 3].try_into().unwrap();
    let frame: Mat3 = std::array::from_fn(|i| vectors(field("9frame", "35frame"), i));
    let digits = field("9digits", "35digits");
    let spread = field("9spread", "35spread");
    (
        Shape {
            origin: vectors(field("9origin", "35origin"), 0),
            axis: tr(&frame)[2],
            digits: std::array::from_fn(|i| vectors(digits, i)),
            spread: std::array::from_fn(|i| vectors(spread, i)),
        },
        frame,
    )
}

/// The same hand pushing with the heel of the palm.
fn palm(s: f64) -> (Shape, Mat3) {
    let (mut shape, frame) = support_plane(s);
    let [long, _, normal] = tr(&frame);
    shape.origin = add(scale(long, 0.029), scale(normal, 0.033));
    (shape, frame)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_pose(
    s: f64,
    root: &[Vec3],
    r: &mut World,
    goal: &[Vec3],
    normal: &[Vec3],
    forward: &[Vec3],
    pole: &[Vec3],
    on: &[f64],
    close: &[f64],
    at: usize,
    hz: f64,
    straight: f64,
    soft: f64,
    caps: [f64; 3],
) {
    let arm = ArmReach::new(s, straight, 2.327, 0.011);
    let start = shoulders(s, root, r);
    let (basis, frame) = palm(s);
    let inv = tr(&frame);
    let n = start.len();
    let mut up = vec![[0.; 3]; n];
    let mut fore = up.clone();
    let mut hand = Vec::with_capacity(n);
    let mut profile = vec![basis; n];
    for i in 0..n {
        let normal = unit(normal[i]);
        let direction = unit(perpendicular(forward[i], normal));
        let ideal = mul_mat(&basis_xz(direction, normal), &inv);
        let mut pose = ideal;
        for _ in 0..7 {
            let target = sub(goal[i], mv(&pose, profile[i].origin));
            (up[i], fore[i], _, _) = arm.aim(start[i], target, pole[i]);
            pose = wrist_cap(s, fore[i], ideal, caps[0], caps[1], caps[2]);
            // Account for the finger pad and heel as the wrist rolls.
            let relative = mv(&tr(&pose), normal);
            let [x, y, _] = mv(&inv, relative);
            let allowance = 0.071 * limit(x, 0., 1., 0.023) + 0.025 * (y * y + 0.002).sqrt();
            profile[i].origin = add(basis.origin, scale(relative, allowance));
        }
        hand.push(pose);
    }
    rot_arm(
        s, r, &up, &fore, &hand, &profile, on, close, at, hz, caps, soft,
    );
}
