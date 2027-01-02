//! Calibrated hand shape and contact on the AC02 arm chains.
use super::{
    action::{combine_rot, soften},
    reach::{aim_joint, joint_offset, wrist_cap},
    vectors::*,
    weights::group,
};
use crate::linalg::{cross, mul_mat, mv, tr, Mat3, Vec3};

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub origin: Vec3,
    pub axis: Vec3,
    pub digits: [Vec3; 15],
    pub spread: [Vec3; 15],
}

pub(super) fn wrist(s: f64) -> usize {
    if s < 0. {
        9
    } else {
        35
    }
}
/// The interval of `x` in a table, and how far it is through.
pub(super) fn cell(x: f64, t: &[f64]) -> (usize, f64) {
    let k = t.partition_point(|v| *v < x).clamp(1, t.len() - 1) - 1;
    (k, ((x - t[k]) / (t[k + 1] - t[k])).clamp(0., 1.))
}

pub(super) fn shape_at(s: f64, kind: &str, radius: f64, tilt: f64) -> Shape {
    let m = group("hands");
    let field = |left, right| m.vec(if s < 0. { left } else { right });
    let (i, u) = cell(radius.clamp(0.026, 0.046), field("9-r", "35-r"));
    let knots = field("9-tilt", "35-tilt");
    let table = field("9-cup", "35-cup");
    let (j, v) = cell(if kind == "vessel" { tilt } else { 0. }, knots);
    let cup = |k: usize| {
        let row = |a: usize| {
            let x = a * 96 + k;
            let y = x + knots.len() * 96;
            mix(table[x], table[y], u)
        };
        mix(row(i * knots.len() + j), row(i * knots.len() + j + 1), v)
    };
    let fruit = field("9-fruit", "35-fruit");
    #[cfg(feature = "skills-interaction")]
    let shaft = (kind == "shaft").then(|| {
        let (a, t) = cell(tilt, field("9-shaft-tilt", "35-shaft-tilt"));
        (&field("9-shaft", "35-shaft")[51 * a..], t)
    });
    let grip = |k| match kind {
        #[cfg(feature = "skills-interaction")]
        "shaft" => {
            let (row, t) = shaft.unwrap();
            mix(row[k], row[51 + k], t)
        }
        "fruit" => mix(fruit[i * 51 + k], fruit[(i + 1) * 51 + k], u),
        "vessel" => cup(k),
        _ => unreachable!("unsupported built-in grip"),
    };
    let vec3 = |k| [grip(k), grip(k + 1), grip(k + 2)];
    Shape {
        origin: vec3(0),
        axis: unit(vec3(3)),
        digits: std::array::from_fn(|j| vec3(6 + 3 * j)),
        spread: std::array::from_fn(|j| std::array::from_fn(|k| cup(51 + 3 * j + k))),
    }
}

fn around(normal: Vec3, axis: Vec3) -> Mat3 {
    let y = unit(axis);
    let t = unit(cross(y, normal));
    tr(&[t, y, cross(t, y)])
}
pub(super) fn align_shape(s: f64, shape: &Shape, direction: Vec3, inward: Vec3) -> Mat3 {
    let b = group("hands").vec(if s < 0. { "9-basis" } else { "35-basis" });
    mul_mat(
        &around(inward, direction),
        &tr(&around([b[2], b[5], b[8]], shape.axis)),
    )
}
pub(super) fn orient_grip(
    s: f64,
    kind: &str,
    radius: f64,
    tilt: f64,
    direction: Vec3,
    inward: Vec3,
) -> (Shape, Mat3) {
    let shape = shape_at(s, kind, radius, tilt);
    (shape, align_shape(s, &shape, direction, inward))
}

/// Rebuild fingers in parent order, keeping the old local articulation as the
/// open pose even when the grasp has already moved the wrist.
pub(super) fn shape_transition(
    r: &mut World,
    s: f64,
    shape: &[Shape],
    old: &World,
    active: &[f64],
    grip: &[f64],
) {
    let w = wrist(s);
    for (i, row) in r.iter_mut().enumerate() {
        transition_hand(
            row,
            w,
            &old[i][w..w + 16],
            &shape[i % shape.len()],
            active[i % active.len()],
            grip[i % grip.len()],
        );
    }
}

pub(super) fn transition_hand(
    row: &mut [Mat3; 87],
    w: usize,
    old: &[Mat3],
    profile: &Shape,
    active: f64,
    grip: f64,
) {
    for k in 0..15 {
        let j = w + 1 + k;
        let p = body().par[j] as usize;
        let local = mul_mat(&tr(&old[p - w]), &old[k + 1]);
        let close = expv(mix3(profile.spread[k], profile.digits[k], grip));
        row[j] = mul_mat(&row[p], &blend(&local, &close, active));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn muscle_arm(
    r: &mut World,
    s: f64,
    up: &[Vec3],
    fore: &[Vec3],
    hand: &[Mat3],
    wgt: &[f64],
    hz: f64,
    soft: f64,
) {
    blend_arm(
        r,
        s,
        up,
        fore,
        hand,
        wgt,
        hz,
        soft,
        [0.391, 0.448, 0.215],
        0.005,
        combine_rot,
    );
}

/// Both free reaches and loaded contacts use the same local wrist solve.
/// The latter keep a continuous rotation branch through the contact frame.
#[allow(clippy::too_many_arguments)]
pub(super) fn blend_arm(
    r: &mut World,
    s: f64,
    up: &[Vec3],
    fore: &[Vec3],
    hand: &[Mat3],
    wgt: &[f64],
    hz: f64,
    soft: f64,
    caps: [f64; 3],
    wrist_delay: f64,
    turn_track: impl Fn(&[Mat3], &[Mat3], &[f64]) -> Vec<Mat3>,
) -> Vec<Mat3> {
    let w = wrist(s);
    let j = w - 2;
    let column = |k: usize| r.iter().map(|row| row[k]).collect::<Vec<_>>();
    let [upper, lower, prior] = [j, j + 1, w].map(column);
    let turn = |frames: &[Mat3], k, target: &[Vec3]| {
        frames
            .iter()
            .zip(target)
            .map(|(rot, &d)| mul_mat(&align(unit(mv(rot, bone(k))), d), rot))
            .collect::<Vec<_>>()
    };
    let arm = turn(&upper, j + 1, up);
    let matched = turn(hand, w, fore);
    let relative = |a: &[Mat3], b: &[Mat3]| {
        a.iter()
            .zip(b)
            .map(|(u, v)| mul_mat(&tr(u), v))
            .collect::<Vec<_>>()
    };
    let local = combine_rot(&relative(&lower, &prior), &relative(&matched, hand), wgt);
    let local = soften(&local, hz * (soft + wrist_delay));
    let high = soften(&turn_track(&upper, &arm, wgt), hz * soft);
    let low = soften(&turn_track(&lower, &matched, wgt), hz * (soft + 0.002));
    for (i, row) in r.iter_mut().enumerate() {
        row[j] = high[i];
        row[j + 1] = low[i];
        row[w] = wrist_cap(
            s,
            unit(mv(&low[i], bone(w))),
            mul_mat(&low[i], &local[i]),
            caps[0],
            caps[1],
            caps[2],
        );
    }
    prior
}

pub(super) struct Hold {
    pub point: Vec<Vec3>,
    pub axis: Vec<Vec3>,
}
pub(super) fn holding_point(r: &World, root: &[Vec3], s: f64, shape: &[Shape]) -> Vec<Vec3> {
    let w = wrist(s);
    r.iter()
        .enumerate()
        .map(|(i, row)| {
            add(
                add(root[i], joint_offset(row, w)),
                mv(&row[w], shape[i % shape.len()].origin),
            )
        })
        .collect()
}
#[allow(clippy::too_many_arguments)]
pub(super) fn bend_pose(
    r: &mut World,
    root: &[Vec3],
    s: f64,
    goal: &[Vec3],
    rotation: &[Mat3],
    guide: &[Vec3],
    shape: &[Shape],
    on: &[f64],
    hz: f64,
    bend: f64,
    soft: f64,
) -> Hold {
    let w = wrist(s);
    let n = r.len();
    let [mut up, mut fore] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut hand = Vec::with_capacity(n);
    for (i, row) in r.iter().enumerate() {
        let start = add(root[i], joint_offset(row, w - 2));
        let init = rotation[i];
        let mut rot = init;
        let mut solve = || {
            let dest = sub(goal[i], mv(&rot, shape[i % shape.len()].origin));
            let result = aim_joint(start, dest, guide[i], s, bend, 2.385, 0.013);
            rot = wrist_cap(s, result.1, init, 0.382, 0.427, 0.206);
            result
        };
        for _ in 0..3 {
            solve();
        }
        let (u, f, _, _) = solve();
        up.push(u);
        fore.push(f);
        hand.push(rot);
    }
    muscle_arm(r, s, &up, &fore, &hand, on, hz, soft);
    let point = holding_point(r, root, s, shape);
    let axis = r
        .iter()
        .enumerate()
        .map(|(i, row)| mv(&row[w], shape[i % shape.len()].axis))
        .collect();
    Hold { point, axis }
}
