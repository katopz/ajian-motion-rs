//! `stable_arm.py`: a reach for grips close to the shoulder. The forearm and the
//! hand offset act as one virtual segment, so the elbow plane follows the grip
//! and never the unstable wrist. `qualities` tells when the plain reach needs it.
use super::{stats::percentile, HZ};
use crate::{
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
    stride::{
        reach::{joint_offset, safeaxis, wrist_cap},
        skill_grip::{holding_point, muscle_arm, wrist, Shape},
        vectors::*,
    },
};

/// Everything that one arm solve needs to know about its contact.
pub struct Contact<'a> {
    /// -1 is the left hand.
    pub s: f64,
    pub root: &'a [Vec3],
    pub rotation: &'a [Mat3],
    pub pole: &'a [Vec3],
    pub shape: &'a [Shape],
    pub on: &'a [f64],
}

impl Contact<'_> {
    pub fn shape(&self, i: usize) -> &Shape {
        &self.shape[i % self.shape.len()]
    }
    /// Shoulder positions.
    pub fn shoulders(&self, r: &World) -> Vec<Vec3> {
        let j = wrist(self.s) - 2;
        r.iter()
            .zip(self.root)
            .map(|(row, &p)| add(p, joint_offset(row, j)))
            .collect()
    }
}

/// Bends the arm towards `goal` and returns where the grip point ended.
pub fn close_reach(r: &mut World, c: &Contact, goal: &[Vec3]) -> Vec<Vec3> {
    const CAPS: [f64; 3] = [0.382, 0.427, 0.206];
    const BEND: f64 = 0.218;
    let s = c.s;
    let w = wrist(s);
    let (a, b) = (length(bone(w - 1)), length(bone(w)));
    let start = c.shoulders(r);
    let n = r.len();
    let [mut up, mut low] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut hands = Vec::with_capacity(n);
    for (i, row) in r.iter().enumerate() {
        let target = sub(goal[i], start[i]);
        let radius = length(target);
        // A grip almost on the shoulder keeps a default direction and may miss.
        let ahead = unit(mv(&row[3], EZ));
        let d = unit(add(
            target,
            scale(ahead, (1. - ease(radius, 0.013, 0.122)) * 0.102),
        ));
        let hint = mv(&row[3], [s * 0.797, 0.109, -0.205]);
        let plane = safeaxis(c.pole[i], d, hint);
        let cap = |fore| wrist_cap(s, fore, c.rotation[i], CAPS[0], CAPS[1], CAPS[2]);
        let (mut upper, mut fore) = (d, d);
        let mut hand = cap(fore);
        let mut adjust = 0.;
        for _ in 0..6 {
            let shift = mv(&hand, c.shape(i).origin);
            let effective = length(add(scale(fore, b), shift));
            let theta = f64::clamp(BEND + adjust, 0.059, 0.56);
            let flex = f64::clamp(2.385 + adjust, 1.995, 2.743);
            let reach_at =
                |t: f64| (a * a + effective * effective + 2. * a * effective * t.cos()).sqrt();
            let span = limit(radius, reach_at(flex), reach_at(theta), 0.009);
            let gap = (a * a - effective * effective + span * span) / (2. * span);
            let elbow = add(
                scale(d, gap),
                scale(plane, (a * a - gap * gap).max(1e-8).sqrt()),
            );
            upper = unit(elbow);
            let q = unit(sub(scale(d, span), elbow));
            fore = unit(sub(scale(q, effective), shift));
            hand = cap(fore);
            adjust = angle(upper, q) - angle(upper, fore);
        }
        up.push(upper);
        low.push(fore);
        hands.push(hand);
    }
    muscle_arm(r, s, &up, &low, &hands, c.on, HZ, 0.021);
    holding_point(r, c.root, s, c.shape)
}

/// Largest joint step in degrees, its largest change, and the miss in contact.
pub fn qualities(r: &World, s: f64, miss: &[f64], on: &[f64]) -> [f64; 3] {
    let j = wrist(s) - 2;
    let steps: Vec<[Vec3; 3]> = r
        .windows(2)
        .map(|w| {
            std::array::from_fn(|k| {
                let local = |row: &[Mat3; 87]| mul_mat(&tr(&row[j + k - 1]), &row[j + k]);
                scale(
                    rotvec(&mul_mat(&tr(&local(&w[0])), &local(&w[1]))),
                    1. / RAD,
                )
            })
        })
        .collect();
    let largest = |v: &mut dyn Iterator<Item = Vec3>| v.map(length).fold(0., f64::max);
    let peak = largest(&mut steps.iter().flatten().copied());
    let change = largest(
        &mut steps
            .windows(2)
            .flat_map(|w| (0..3).map(move |k| sub(w[1][k], w[0][k]))),
    );
    let held: Vec<f64> = miss
        .iter()
        .zip(on)
        .filter(|(_, &on)| on > 0.94)
        .map(|(&m, _)| m)
        .collect();
    let miss = if held.is_empty() {
        0.
    } else {
        percentile(held, 95.)
    };
    [peak, change, miss]
}
