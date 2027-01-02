//! Power grips on a rigid shaft. The tool owns both grip points, the task
//! chooses the thumb directions, and the roll of the forearm follows the grip.
use super::limit3;
use crate::linalg::{cross, dot3, mv, tr, unwrap_axis0, Mat3, Vec3};
use crate::stride::{
    reach::{joint_offset, perpendicular, wrist_cap, ArmReach},
    skill_force::rot_arm,
    skill_grip::{align_shape, cell, orient_grip, shape_at, wrist, Shape},
    state::Col,
    vectors::*,
    weights::group,
};

/// One hand on a bar.
#[derive(Clone)]
pub(in crate::stride) struct Request {
    pub center: Vec<Vec3>,
    /// Along the bar, towards the thumb.
    pub axis: Vec<Vec3>,
    /// Where the palm presses, and where the elbow points.
    pub inward: Vec<Vec3>,
    pub guide: Vec<Vec3>,
    /// The elbow stays bent by this angle at least.
    pub bend: f64,
    pub smooth: f64,
    /// First guess of the angle between the fingers and the bar.
    pub tilt: f64,
}

/// An arm that reaches for its request, not applied yet.
pub(in crate::stride) struct Reach {
    profile: Vec<Shape>,
    up: Vec<Vec3>,
    fore: Vec<Vec3>,
    hand: Vec<Mat3>,
    /// What the arm is short of, in world axes.
    pub excess: Vec<Vec3>,
}

/// The finger shape on a shaft that the fingers cross at an angle.
fn sleeve(s: f64, tilt: f64) -> Shape {
    let m = group("handrail");
    let field = |l, r| m.vec(if s < 0. { l } else { r });
    let (row, u) = cell(tilt, field("9-grid", "35-grid"));
    let table = &field("9-shape", "35-shape")[51 * row..];
    let vec3 = |k: usize| std::array::from_fn(|j| mix(table[k + j], table[k + j + 51], u));
    Shape {
        origin: vec3(0),
        axis: unit(vec3(3)),
        digits: std::array::from_fn(|j| vec3(6 + 3 * j)),
        spread: shape_at(s, "shaft", 0.026, 0.).spread,
    }
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    0.5 * (v[(n - 1) / 2] + v[n / 2])
}

const CAPS: [f64; 3] = [0.372, 0.402, 0.206];

/// Find a continuous elbow bend and a signed twist around the bar together.
pub(in crate::stride) fn reach_grip(
    s: f64,
    root: &[Vec3],
    r: &World,
    request: &Request,
    hz: f64,
) -> Reach {
    let n = root.len();
    let start: Vec<Vec3> = r
        .iter()
        .zip(root)
        .map(|(row, &p)| add(p, joint_offset(row, wrist(s) - 2)))
        .collect();
    let base = &request.axis;
    let first: Vec<Vec3> = (0..n)
        .map(|i| unit(perpendicular(request.inward[i], base[i])))
        .collect();
    let desired = |i: usize, tilt: f64, steer: Vec3| {
        let profile = sleeve(s, tilt);
        let hand = align_shape(s, &profile, base[i], steer);
        (profile, hand)
    };
    let mut tilt: Col = (0..n)
        .map(|i| {
            let natural = unit(sub(request.center[i], start[i]));
            let lean = dot3(natural, base[i]).clamp(-0.96, 0.96).asin();
            limit(lean + 0.065, -0.728, 0.72, 0.059)
        })
        .collect();
    let (mut profile, mut hand): (Vec<Shape>, Vec<Mat3>) =
        (0..n).map(|i| desired(i, tilt[i], first[i])).unzip();
    let mut omega = vec![0.; n];
    let arm = ArmReach::new(s, request.bend, 2.384, 0.011);
    let cap = |fore: Vec3, ideal: Mat3| wrist_cap(s, fore, ideal, CAPS[0], CAPS[1], CAPS[2]);
    let mut ideal = hand.clone();
    for _ in 0..6 {
        let mut fore = Vec::with_capacity(n);
        let mut pitch = Col::with_capacity(n);
        let mut twist = Col::with_capacity(n);
        let mut weight = Col::with_capacity(n);
        for i in 0..n {
            let need = sub(request.center[i], mv(&hand[i], profile[i].origin));
            let (_, f, _, _) = arm.aim(start[i], need, request.guide[i]);
            let along = dot3(f, base[i]).clamp(-0.956, 0.956).asin();
            pitch.push(limit(along + 0.058, -0.728, 0.713, 0.048));
            // Avoid a change of branch when the hand and the shaft are
            // nearly coaxial.
            let across = cross(base[i], f);
            let comfortable = scale(unit(across), -s);
            twist.push(
                dot3(cross(first[i], comfortable), base[i]).atan2(dot3(first[i], comfortable)),
            );
            weight.push(ease(length(across), 0.286, 0.583));
            fore.push(f);
        }
        unwrap_axis0(&mut twist);
        let turns = PI2 * (median(&twist) / PI2).round_ties_even();
        let correction: Col = twist
            .iter()
            .zip(&weight)
            .map(|(d, w)| limit(d - turns, -1.064, 1.064, 0.077) * 0.659 * w)
            .collect();
        let correction = smooth(&correction, 0.047 * hz);
        // Keep the grasp through repeated strokes: the forearm takes the fast
        // changes, and only slow ones alter the angle on the shaft.
        let local = smooth(&pitch, 0.118 * hz);
        let level = median(&local);
        for i in 0..n {
            omega[i] = mix(omega[i], correction[i], 0.471);
            tilt[i] = mix(tilt[i], mix(local[i], level, 0.478), 0.64);
            let steer = mv(&expv(scale(base[i], omega[i])), first[i]);
            (profile[i], ideal[i]) = desired(i, tilt[i], steer);
            hand[i] = cap(fore[i], ideal[i]);
        }
    }
    // Measure what is left under the final contact, fingers included.
    let arm = ArmReach::new(s, request.bend, 2.384, 0.008);
    let mut up = Vec::with_capacity(n);
    let mut fore = Vec::with_capacity(n);
    let mut excess = Vec::with_capacity(n);
    for i in 0..n {
        let need = sub(request.center[i], mv(&hand[i], profile[i].origin));
        let (u, f, _, tip) = arm.aim(start[i], need, request.guide[i]);
        hand[i] = cap(f, ideal[i]);
        up.push(u);
        fore.push(f);
        excess.push(sub(need, tip));
    }
    Reach {
        profile,
        up,
        fore,
        hand,
        excess,
    }
}

pub(in crate::stride) fn take_grip(
    s: f64,
    root: &[Vec3],
    r: &mut World,
    request: &Request,
    hz: f64,
) {
    let arm = reach_grip(s, root, r, request, hz);
    rot_arm(
        s,
        r,
        &arm.up,
        &arm.fore,
        &arm.hand,
        &arm.profile,
        &vec![1.; root.len()],
        &[0.983],
        (root.len() as f64 * 0.491) as usize,
        hz,
        [0.371, 0.403, 0.216],
        request.smooth,
    );
}

/// One step back from the grip points to the wrists. They condition the
/// trunk, in place of the arms that are solved last.
pub(in crate::stride) fn guesses(requests: &[Request; 2]) -> [Vec<Vec3>; 2] {
    [0, 1].map(|k| {
        let (s, c) = ([-1., 1.][k], &requests[k]);
        (0..c.center.len())
            .map(|i| {
                let (shape, hand) = orient_grip(s, "shaft", 0.026, c.tilt, c.axis[i], c.inward[i]);
                sub(c.center[i], mv(&hand, shape.origin))
            })
            .collect()
    })
}

/// What both shoulders are short of, in the frame of the stance.
pub(in crate::stride) struct Shortfall {
    /// Mean, weighted towards the worse side.
    pub offset: Vec<Vec3>,
    pub left: Vec<Vec3>,
    pub right: Vec<Vec3>,
}

pub(in crate::stride) fn shortfall(
    root: &[Vec3],
    r: &World,
    requests: &[Request; 2],
    axes: &[Mat3],
    hz: f64,
) -> Shortfall {
    let [left, right] = [0, 1].map(|k| {
        let arm = reach_grip([-1., 1.][k], root, r, &requests[k], hz);
        let local: Vec<Vec3> = arm
            .excess
            .iter()
            .zip(axes)
            .map(|(e, a)| limit3(mv(&tr(a), *e), [-0.154; 3], [0.154; 3], 0.019))
            .collect();
        smooth3(&local, 0.061 * hz)
    });
    Shortfall {
        offset: lean_to_worse(&left, &right, 0.0001),
        left,
        right,
    }
}

pub(in crate::stride) fn lean_to_worse(left: &[Vec3], right: &[Vec3], floor: f64) -> Vec<Vec3> {
    left.iter()
        .zip(right)
        .map(|(&l, &r)| {
            let total = (length(l) + length(r)).max(floor);
            mix3(r, l, length(l) / total)
        })
        .collect()
}
