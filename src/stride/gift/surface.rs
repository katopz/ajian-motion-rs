//! `surface.py`: a palm flat on a shelf, a panel or another hand. The fingers may
//! turn within the surface, so that turn and the elbow angle are searched
//! together before the wrist limits apply.
use super::{
    stable_arm::Contact,
    stats::{cheapest_path, linspace, unwrap},
    HZ,
};
use crate::{
    linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3},
    stride::{
        reach::{aim_joint, palm_directions, safeaxis, wrist_cap},
        skill_force::{rot_arm, support_plane},
        skill_grip::{holding_point, wrist},
        vectors::*,
    },
};

const CAPS: [f64; 3] = [0.453, 0.896, 0.283];

/// The palm normal of a hand frame.
fn facing(s: f64, hand: &Mat3) -> Vec3 {
    mv(hand, tr(&support_plane(s).1)[2])
}

fn elbow_hint(s: f64, yaw: f64) -> Vec3 {
    mv(&ry(yaw), [s * 0.71, -0.63, -0.316])
}

/// The effort of one frame for each finger turn and, inside it, each elbow angle.
struct Frame<'a> {
    s: f64,
    /// From the shoulder to the contact.
    ray: Vec3,
    base: &'a Mat3,
    guide: Vec3,
    origin: Vec3,
    yaw: f64,
}

impl Frame<'_> {
    fn score(&self, delta: &[f64], omega: &[f64]) -> Vec<Vec<f64>> {
        let s = self.s;
        let j = wrist(s);
        let (a, b) = (length(bone(j - 1)), length(bone(j)));
        let reach_at = |t: f64| (a * a + b * b + 2. * a * b * t.cos()).sqrt();
        let (near, far) = (reach_at(2.373), reach_at(0.198));
        let normal = facing(s, self.base);
        let hint = elbow_hint(s, self.yaw);
        let outer = mv(&ry(self.yaw), EX);
        let square = |x: f64| x * x;
        delta
            .iter()
            .map(|&turn| {
                let hand = mul_mat(&expv(scale(normal, turn)), self.base);
                let ray = sub(self.ray, mv(&hand, self.origin));
                let (d, t) = (unit(ray), length(ray));
                let span = limit(t, near, far, 0.012);
                let forward = safeaxis(self.guide, d, hint);
                let right = cross(d, forward);
                let gap = (a * a - b * b + span * span) / (2. * span);
                let height = (a * a - gap * gap).max(0.00023).sqrt();
                let (long, palm) = palm_directions(s, &hand);
                let thumb = scale(unit(cross(palm, long)), s);
                omega
                    .iter()
                    .map(|&w| {
                        let out = add(scale(forward, w.cos()), scale(right, w.sin()));
                        let elbow = add(scale(d, gap), scale(out, height));
                        let fore = unit(sub(scale(d, span), elbow));
                        let along = dot3(long, fore);
                        let extension = dot3(palm, fore).atan2(along.max(0.041));
                        let deviation = dot3(thumb, fore).atan2(along.max(0.041));
                        let flex = (-extension - CAPS[0] + 0.033).max(0.);
                        let ext = (extension - CAPS[1] + 0.022).max(0.);
                        let dev = (deviation.abs() - CAPS[2] + 0.01).max(0.);
                        let outward = dot3(elbow, outer) * s;
                        let raised = elbow[1] - 0.51 * self.ray[1];
                        1.86 * square(along.min(0.17) - 0.17)
                            + 2.73 * square(flex)
                            + 3.71 * square(ext)
                            + 3.28 * square(dev)
                            + 0.047 * square(extension)
                            + 0.087 * square(deviation)
                            + 620. * square(t - span)
                            + 42. * square((raised - 0.047).max(0.))
                            + 338. * square((outward + 0.037).min(0.))
                            + 0.081 * square(turn)
                            + 0.051 * square(w)
                    })
                    .collect()
            })
            .collect()
    }
}

fn smallest(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(f64::INFINITY, f64::min)
}

/// Hand frames and elbow guides along the calmest path.
fn find_plane(c: &Contact, start: &[Vec3], goal: &[Vec3], yaw: &[f64]) -> (Vec<Mat3>, Vec<Vec3>) {
    let n = goal.len();
    let (turns, elbows) = (linspace(-0.998, 0.998, 17), linspace(-1.291, 1.291, 21));
    let origin = |i: usize| c.shape(i).origin;
    let grids: Vec<Vec<Vec<f64>>> = (0..n)
        .map(|i| {
            let frame = Frame {
                s: c.s,
                ray: sub(goal[i], start[i]),
                base: &c.rotation[i],
                guide: c.pole[i],
                origin: origin(i),
                yaw: yaw[i],
            };
            let weight = 0.035 + 0.965 * (c.on[i] * c.on[i]);
            let mut grid = frame.score(&turns, &elbows);
            grid.iter_mut().flatten().for_each(|x| *x *= weight);
            grid
        })
        .collect();
    let by_turn: Vec<Vec<f64>> = grids
        .iter()
        .map(|g| g.iter().map(|row| smallest(row.iter().copied())).collect())
        .collect();
    let phi = cheapest_path(&by_turn, &turns, 26.);
    let by_elbow: Vec<Vec<f64>> = grids
        .iter()
        .zip(&phi)
        .map(|(g, phi)| {
            (0..elbows.len())
                .map(|k| {
                    smallest(g.iter().zip(&turns).map(|(row, t)| {
                        let off = t - phi;
                        row[k] + 1.44 * (off * off)
                    }))
                })
                .collect()
        })
        .collect();
    let psi = cheapest_path(&by_elbow, &elbows, 18.);
    (0..n)
        .map(|i| {
            let normal = facing(c.s, &c.rotation[i]);
            let hand = mul_mat(&expv(scale(normal, phi[i])), &c.rotation[i]);
            let d = unit(sub(sub(goal[i], mv(&hand, origin(i))), start[i]));
            let guide = safeaxis(c.pole[i], d, elbow_hint(c.s, yaw[i]));
            (hand, mv(&expv(scale(d, psi[i])), guide))
        })
        .unzip()
}

/// Bends the arm towards `goal` and returns where the palm ended.
pub fn pad_pose(r: &mut World, c: &Contact, goal: &[Vec3]) -> Vec<Vec3> {
    let s = c.s;
    let yaw = unwrap(
        r.iter()
            .map(|row| row[1][0][2].atan2(row[1][2][2]))
            .collect(),
    );
    let start = c.shoulders(r);
    let (desired, pole) = find_plane(c, &start, goal, &yaw);
    let n = goal.len();
    let [mut up, mut low] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut hands = Vec::with_capacity(n);
    for i in 0..n {
        let mut hand = desired[i];
        let (mut upper, mut fore) = (EX, EX);
        for _ in 0..5 {
            let dest = sub(goal[i], mv(&hand, c.shape(i).origin));
            (upper, fore, _, _) = aim_joint(start[i], dest, pole[i], s, 0.198, 2.373, 0.011);
            hand = wrist_cap(s, fore, desired[i], CAPS[0], CAPS[1], CAPS[2]);
        }
        up.push(upper);
        low.push(fore);
        hands.push(hand);
    }
    let most = c.on.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let held: Vec<usize> = (0..n).filter(|&i| c.on[i] >= most * 0.85).collect();
    let center = held.iter().sum::<usize>() / held.len();
    rot_arm(
        s, r, &up, &low, &hands, c.shape, c.on, c.on, center, HZ, CAPS, 0.021,
    );
    holding_point(r, c.root, s, c.shape)
}
