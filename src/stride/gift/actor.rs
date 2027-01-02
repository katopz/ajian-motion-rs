//! `control.Actor` over `am.Body`: one body that is edited in order, feet and
//! torso first, then the eyes and the hands. World frames, 60 per second.
use super::{
    grip::{Grip, Reach},
    stats::{median, runs, unwrap},
    support_band::{support_height, Leg},
    track::{Curve, Points, Track, Turns},
    HZ,
};
use crate::{
    linalg::{dot3, mul_mat, mv, tr, Mat3, Vec3},
    stride::{
        action::{fk, from_world},
        feet::bend_chain,
        reach::joint_offset,
        skill_grip::{wrist, Shape},
        vectors::*,
    },
};
use std::f64::consts::PI;

pub struct Actor {
    pub root: Vec<Vec3>,
    pub r: World,
    /// Where the pelvis faces, and a calm version of it for task frames. Radians.
    heading: Vec<f64>,
    pub travel_yaw: Curve,
    /// Grip point in the wrist frame, for the last contact of each hand.
    contacts: [Option<Vec<Vec3>>; 2],
}

/// Pelvis edit for `support`, in metres and degrees.
pub struct Support {
    pub down: Curve,
    pub back: Curve,
    pub side: Curve,
    pub pitch: Curve,
    pub twist: Curve,
    pub roll: Curve,
    pub spread: Curve,
}

/// How the head follows a target. Seconds and degrees.
pub struct Gaze {
    pub lead: f64,
    pub horizontal: f64,
    pub vertical: f64,
    pub rate: f64,
    pub response: f64,
}

/// Turns joint `j` in world space to `new`, with everything that hangs on it.
fn carry(row: &mut [Mat3; 87], j: usize, new: Mat3) {
    let change = mul_mat(&new, &tr(&row[j]));
    let rig = body();
    let mut moved = [false; 87];
    for &k in &rig.ids {
        if k == j || moved[rig.par[k] as usize] {
            moved[k] = true;
            row[k] = mul_mat(&change, &row[k]);
        }
    }
}

/// `shift_time`: a look ahead in seconds, held at the ends.
fn ahead(track: &Points, n: usize, lead: f64) -> Points {
    (0..n)
        .map(|i| {
            let k = (i as f64 + lead * HZ).clamp(0., (n - 1) as f64);
            let left = (k as usize).min(n - 2);
            mix3(track.at(left), track.at(left + 1), k - left as f64)
        })
        .collect()
}

/// Bounds the slope from both sides.
fn soft_rate(v: &[f64], per_second: f64) -> Vec<f64> {
    let n = v.len();
    let pace = per_second / HZ;
    // `sign` -1 gives the upper envelope, +1 the lower one.
    let envelope = |sign: f64| {
        let pass = |order: &mut dyn Iterator<Item = usize>, slope: f64| {
            let mut out = vec![0.; n];
            let mut best = f64::NEG_INFINITY;
            for i in order {
                let k = i as f64 * pace * slope;
                best = best.max(sign * v[i] + k);
                out[i] = best - k;
            }
            out
        };
        let forward = pass(&mut (0..n), 1.);
        let backward = pass(&mut (0..n).rev(), -1.);
        (0..n)
            .map(|i| sign * forward[i].max(backward[i]))
            .collect::<Vec<_>>()
    };
    let (lo, hi) = (envelope(1.), envelope(-1.));
    lo.iter().zip(hi).map(|(a, b)| 0.5 * (a + b)).collect()
}

/// Head yaw towards the target. Each separate request picks its own winding, so
/// that a target behind is approached on one side only.
fn aim_angle(local: &[Vec3], active: &[f64], limit: f64) -> Vec<f64> {
    let mut out = vec![0.; local.len()];
    for run in runs(active.iter().map(|&w| w > 1e-6)) {
        let angle = unwrap(
            local[run.clone()]
                .iter()
                .map(|v| v[0].atan2(v[2]))
                .collect(),
        );
        let weight = &active[run.clone()];
        let most = weight.iter().copied().fold(0., f64::max);
        let center = median(
            angle
                .iter()
                .zip(weight)
                .filter(|(_, &w)| w > most * 0.64)
                .map(|(&a, _)| a)
                .collect(),
        );
        let turns = 2. * PI * (center / (2. * PI)).round_ties_even();
        for (o, a) in out[run].iter_mut().zip(angle) {
            *o = (a - turns).clamp(-limit, limit);
        }
    }
    out
}

impl Actor {
    /// Starts from the rows of a body controller.
    pub fn new(rows: &[Vec<f64>]) -> Self {
        let (p, r) = fk(rows);
        let heading: Vec<f64> = r.iter().map(facing).collect();
        Actor {
            root: p.iter().map(|p| p[1]).collect(),
            travel_yaw: Curve(smooth(&unwrap(heading.clone()), 0.18 * HZ)),
            heading,
            r,
            contacts: [None, None],
        }
    }

    pub fn frames(&self) -> usize {
        self.root.len()
    }

    pub fn finish(&self) -> Vec<Vec<f64>> {
        from_world(&self.root, &self.r)
    }

    /// World position of a joint.
    pub fn at(&self, j: usize) -> Points {
        self.r
            .iter()
            .zip(&self.root)
            .map(|(row, &p)| add(p, joint_offset(row, j)))
            .collect()
    }

    /// World rotation of a joint.
    pub fn turn(&self, j: usize) -> Turns {
        self.r.iter().map(|row| row[j]).collect()
    }

    /// Replaces the world rotation of a joint. What hangs on it keeps its own.
    pub fn set_turn(&mut self, j: usize, turn: &Turns) {
        for (i, row) in self.r.iter_mut().enumerate() {
            row[j] = turn.at(i);
        }
    }

    /// Where the last contact of a hand ended up.
    pub fn held(&self, s: f64) -> Option<Points> {
        let origin = self.contacts[usize::from(s > 0.)].as_ref()?;
        let w = wrist(s);
        let hand = self.at(w);
        Some(
            (0..self.frames())
                .map(|i| add(hand.at(i), mv(&self.r[i][w], origin[i])))
                .collect(),
        )
    }

    /// Leans the chest over the pelvis, degrees. The head keeps part of its frame.
    pub fn torso(&mut self, bend: &Curve, twist: &Curve, roll: &Curve, head_retain: f64) {
        for (i, row) in self.r.iter_mut().enumerate() {
            let angles = [bend, twist, roll].map(|c| c.at(i) * RAD);
            let axis = ry(self.heading[i]);
            let old = row[5];
            for (j, w) in [(2, 0.62), (3, 0.38)] {
                let [x, y, z] = angles.map(|a| a * w);
                let d = mul_mat(&mul_mat(&axis, &xyz(x, y, z)), &tr(&axis));
                carry(row, j, mul_mat(&d, &row[j]));
            }
            row[5] = blend(&row[5], &old, head_retain);
        }
    }

    /// Moves and tilts the pelvis. The chest keeps its world frame and the shoes
    /// stay where they are.
    pub fn support(&mut self, by: &Support) {
        const LEGS: [usize; 2] = [69, 83];
        let n = self.frames();
        let joints = |a: &Actor| LEGS.map(|j| [a.at(j), a.at(j + 1), a.at(j + 2)]);
        let before = joints(self);
        for i in 0..n {
            let axis = ry(self.travel_yaw.at(i));
            let d = [by.side.at(i), -by.down.at(i), -by.back.at(i)];
            self.root[i] = add(self.root[i], mv(&axis, d));
            let [x, y, z] = [&by.pitch, &by.twist, &by.roll].map(|c| c.at(i) * RAD);
            let tilt = mul_mat(&mul_mat(&axis, &xyz(x, y, z)), &tr(&axis));
            self.r[i][1] = mul_mat(&tilt, &self.r[i][1]);
        }
        let legs = [0, 1].map(|k| {
            let j = LEGS[k];
            let hip = self.at(j);
            let gap = &hip - &before[k][2];
            Leg {
                height: gap.axis(1).0,
                flat: gap.0.iter().map(|v| v[0] * v[0] + v[2] * v[2]).collect(),
                thigh: length(bone(j + 1)),
                shin: length(bone(j + 2)),
                moved: (&hip - &before[k][0]).length().0,
            }
        });
        for (p, drop) in self.root.iter_mut().zip(support_height(&legs)) {
            p[1] -= drop;
        }
        for ((j, s), [hip0, knee0, ankle]) in LEGS.into_iter().zip([-1., 1.]).zip(&before) {
            let (a, b) = (length(bone(j + 1)), length(bone(j + 2)));
            let hips = self.at(j);
            for i in 0..n {
                let (from, to) = (hips.at(i), ankle.at(i));
                let line = unit(sub(to, hip0.at(i)));
                let bend = sub(knee0.at(i), hip0.at(i));
                let bend = sub(bend, scale(line, dot3(bend, line)));
                let open = by.twist.at(i) * RAD + s * (by.spread.at(i) * RAD);
                let hint = mv(&ry(self.travel_yaw.at(i) + s * 0.10), EZ);
                let pole = add(mv(&ry(open), bend), scale(hint, 0.004));
                let (knee, foot) = bend_chain(from, to, pole, a, b);
                let row = &mut self.r[i];
                for (k, bone_to) in [(j, sub(knee, from)), (j + 1, sub(foot, knee))] {
                    row[k] = mul_mat(&align(mv(&row[k], bone(k + 1)), bone_to), &row[k]);
                }
            }
        }
        self.heading = self.r.iter().map(facing).collect();
    }

    /// Turns neck and head towards `target`, as far as `on` and the limits allow.
    pub fn look_at(&mut self, target: &Points, on: &Curve, by: &Gaze) {
        let n = self.frames();
        let head = self.at(5);
        let to = ahead(target, n, by.lead);
        let (mut local, mut weight) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let d = sub(to.at(i), head.at(i));
            local.push(mv(&tr(&self.r[i][5]), unit(d)));
            weight.push(if length(d) > 0.035 {
                on.at(i).clamp(0., 1.)
            } else {
                0.
            });
        }
        let clean = |angle: &[f64]| -> Vec<f64> {
            let wanted: Vec<f64> = angle.iter().zip(&weight).map(|(a, w)| a * w).collect();
            smooth(&soft_rate(&wanted, by.rate * RAD), by.response * HZ)
                .iter()
                .zip(&weight)
                .map(|(x, &w)| x * smoother(w, 0., 0.038))
                .collect()
        };
        let yaw = clean(&aim_angle(&local, &weight, by.horizontal * RAD));
        let cap = by.vertical * RAD;
        let pitch: Vec<f64> = local
            .iter()
            .map(|v| -v[1].atan2(v[0].hypot(v[2])).clamp(-cap, cap))
            .collect();
        let pitch = clean(&pitch);
        for (i, row) in self.r.iter_mut().enumerate() {
            let head = row[5];
            for (j, share) in [(4, 0.36), (5, 1.)] {
                let turn = mul_mat(&head, &xyz(pitch[i] * share, yaw[i] * share, 0.));
                row[j] = mul_mat(&mul_mat(&turn, &tr(&head)), &row[j]);
            }
        }
    }

    /// Puts a hand on `goal`. Frames where `on` is zero keep their exact pose.
    pub fn hold(
        &mut self,
        s: f64,
        goal: &[Vec3],
        axis: &Points,
        inward: &Points,
        pole: &Points,
        how: &Grip,
    ) -> Result<(), &'static str> {
        const MARGIN: usize = 8;
        let n = self.frames();
        let sampled = |c: &Curve| (0..n).map(|i| c.at(i).clamp(0., 1.)).collect::<Vec<_>>();
        let on = sampled(&how.on);
        let close = how.close.as_ref().map_or_else(|| on.clone(), sampled);
        let Some(first) = on.iter().position(|&w| w > 0.) else {
            return Ok(());
        };
        if goal.iter().flatten().any(|x| !x.is_finite()) {
            return Err("A hand target is not finite");
        }
        let last = on.iter().rposition(|&w| w > 0.).expect("an active frame");
        let part = first.saturating_sub(MARGIN)..(last + MARGIN + 1).min(n);
        let cut = |p: &Points| part.clone().map(|i| p.at(i)).collect::<Vec<_>>();
        let (mut axis, mut inward) = (cut(axis), cut(inward));
        face_the_grip(&mut axis, &mut inward, &on[part.clone()])?;
        let mut r = self.r[part.clone()].to_vec();
        let shape: Vec<Shape> = Reach {
            s,
            root: &self.root[part.clone()],
            heading: &self.heading[part.clone()],
            goal: &goal[part.clone()],
            axis,
            inward,
            pole: cut(pole),
            on: &on[part.clone()],
            close: &close[part.clone()],
            how,
        }
        .solve(&mut r)?;
        let mut origin = vec![[0.; 3]; n];
        let arm = wrist(s) - 2;
        for (k, (i, row)) in part.zip(&r).enumerate() {
            origin[i] = shape[k % shape.len()].origin;
            if on[i] > 0. {
                self.r[i][arm..arm + 18].copy_from_slice(&row[arm..arm + 18]);
            }
        }
        self.contacts[usize::from(s > 0.)] = Some(origin);
        Ok(())
    }
}

/// Heading of a pelvis frame.
fn facing(row: &[Mat3; 87]) -> f64 {
    let v = mv(&row[1], EZ);
    v[0].atan2(v[2])
}

/// A palm direction along the axis is only allowed before the contact: it then
/// takes the next sound frame.
fn face_the_grip(axis: &mut [Vec3], inward: &mut [Vec3], on: &[f64]) -> Result<(), &'static str> {
    use crate::linalg::cross;
    let good: Vec<usize> = (0..on.len())
        .filter(|&i| length(cross(axis[i], inward[i])) >= 1e-6)
        .collect();
    for i in 0..on.len() {
        let k = good.partition_point(|&g| g < i);
        if good.get(k) == Some(&i) {
            continue;
        }
        if on[i] > 0.02 || good.is_empty() {
            return Err("The palm direction is parallel to the grip axis");
        }
        let from = good[k.min(good.len() - 1)];
        (axis[i], inward[i]) = (axis[from], inward[from]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rate_limit_shares_a_jump_between_both_sides() {
        let jump = [0., 0., 0., 3., 3., 3.];
        let out = soft_rate(&jump, HZ);
        assert_eq!(out, [0., 0.5, 1., 2., 2.5, 3.]);
    }

    #[test]
    fn a_target_behind_keeps_one_side() {
        // Crossing the back of the head must not swing the neck around.
        let local = [[0.1, 0., -1.], [-0.1, 0., -1.], [0.1, 0., -1.]];
        let angle = aim_angle(&local, &[1.; 3], 1.);
        assert!(angle.iter().all(|a| *a == angle[0]), "{angle:?}");
    }
}
