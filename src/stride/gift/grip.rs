//! `Body.grip` of `am.py`: one hand on one contact for a stretch of frames.
//! `Grip` is how a scene asks for it, `Reach::solve` how the body answers.
use super::{
    bar_grasp::Bar,
    stable_arm::{close_reach, qualities, Contact},
    stats::{bridge, percentile, runs},
    surface::pad_pose,
    track::{Curve, Points},
    HZ,
};
use crate::{
    linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3},
    stride::{
        reach::{aim_joint, basis_xz, palm_directions, perpendicular},
        skill_force::support_plane,
        skill_grip::{align_shape, bend_pose, shape_at, shape_transition, Shape},
        vectors::*,
    },
};

/// What the fingers close around.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Form {
    Shaft,
    Vessel,
    Fruit,
    /// An open palm. The axis is where the fingers point.
    Flat,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Form::Shaft => "shaft",
            Form::Vessel => "vessel",
            Form::Fruit => "fruit",
            Form::Flat => unreachable!("a flat hand has its own calibration"),
        }
    }
}

/// How the hand may turn around the axis of a round handle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Either end of a shaft may point to the thumb: the easier one is taken.
    Auto,
    Directed,
    /// The palm follows the forearm around the axis.
    Swivel,
    Power,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Solver {
    /// The classic reach, or the offset one where that is clearly calmer.
    Auto,
    Classic,
    Offset,
    /// The surface search. Flat hands only.
    Plane,
}

/// A hand contact, with the defaults that the scenes rely on.
#[derive(Clone, Debug)]
pub struct Grip {
    pub(super) axis: Points,
    pub(super) inward: Option<Points>,
    pub(super) form: Form,
    pub(super) on: Curve,
    pub(super) close: Option<Curve>,
    pub(super) radius: f64,
    pub(super) pole: Option<Points>,
    pub(super) mode: Mode,
    pub(super) solver: Solver,
    pub(super) refine: usize,
    pub(super) at: Vec3,
    pub(super) follow: Curve,
}

/// A hand around `axis`, as a shaft unless `form` says otherwise.
pub fn grip(axis: impl Into<Points>) -> Grip {
    Grip {
        axis: axis.into(),
        inward: None,
        form: Form::Shaft,
        on: 1.0.into(),
        close: None,
        radius: 0.032,
        pole: None,
        mode: Mode::Auto,
        solver: Solver::Auto,
        refine: 2,
        at: [0.; 3],
        follow: 1.0.into(),
    }
}

/// An open palm: where the fingers point, and where the palm faces.
pub fn flat(fingers: impl Into<Points>, normal: impl Into<Points>) -> Grip {
    grip(fingers).inward(normal).form(Form::Flat)
}

impl Grip {
    /// Where the palm faces. Without it, towards the body's middle.
    pub fn inward(mut self, normal: impl Into<Points>) -> Self {
        self.inward = Some(normal.into());
        self
    }
    pub fn form(mut self, form: Form) -> Self {
        self.form = form;
        self
    }
    pub fn fruit(self) -> Self {
        self.form(Form::Fruit)
    }
    pub fn vessel(self) -> Self {
        self.form(Form::Vessel)
    }
    /// How much the arm takes part, 0 to 1.
    pub fn on(mut self, weight: impl Into<Curve>) -> Self {
        self.on = weight.into();
        self
    }
    /// How far the fingers close. Without it, as much as `on`.
    pub fn close(mut self, closure: impl Into<Curve>) -> Self {
        self.close = Some(closure.into());
        self
    }
    pub fn r(mut self, radius: f64) -> Self {
        self.radius = radius;
        self
    }
    /// Where the elbow goes, in world axes.
    pub fn pole(mut self, pole: impl Into<Points>) -> Self {
        self.pole = Some(pole.into());
        self
    }
    pub fn mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
    pub fn power(self) -> Self {
        self.mode(Mode::Power)
    }
    pub fn solver(mut self, solver: Solver) -> Self {
        self.solver = solver;
        self
    }
    pub fn plane(self) -> Self {
        self.solver(Solver::Plane)
    }
    pub fn refine(mut self, passes: usize) -> Self {
        self.refine = passes;
        self
    }
    /// `grip=` of a tool: the contact in the tool's own frame.
    pub fn at(mut self, local: Vec3) -> Self {
        self.at = local;
        self
    }
    /// How much a tool gives way to the hand that was really reached.
    pub fn follow(mut self, share: impl Into<Curve>) -> Self {
        self.follow = share.into();
        self
    }
}

/// One contact over its active frames. Every track has the same length.
pub(super) struct Reach<'a> {
    /// -1 is the left hand.
    pub s: f64,
    pub root: &'a [Vec3],
    pub heading: &'a [f64],
    pub goal: &'a [Vec3],
    pub axis: Vec<Vec3>,
    pub inward: Vec<Vec3>,
    pub pole: Vec<Vec3>,
    pub on: &'a [f64],
    pub close: &'a [f64],
    pub how: &'a Grip,
}

impl Reach<'_> {
    /// Poses the arm and the fingers in `r`. Returns the hand profile per frame,
    /// or one for all frames.
    pub fn solve(mut self, r: &mut World) -> Result<Vec<Shape>, &'static str> {
        let (s, n) = (self.s, r.len());
        for i in 0..n {
            self.axis[i] = unit(self.axis[i]);
            self.inward[i] = unit(perpendicular(self.inward[i], self.axis[i]));
            if length(self.inward[i]) < 0.99 {
                return Err("The palm direction is parallel to the grip axis");
            }
        }
        let shoulder = Contact {
            s,
            root: self.root,
            rotation: &[],
            pole: &[],
            shape: &[],
            on: self.on,
        }
        .shoulders(r);
        let (shape, rotation) = self.profile(&shoulder)?;
        let contact = Contact {
            s,
            root: self.root,
            rotation: &rotation,
            pole: &self.pole,
            shape: &shape,
            on: self.on,
        };
        let solve = |solver: Solver| {
            let mut guess = self.goal.to_vec();
            let mut pass = || {
                let mut pose = r.clone();
                let point = match solver {
                    Solver::Plane => pad_pose(&mut pose, &contact, &guess),
                    Solver::Offset => close_reach(&mut pose, &contact, &guess),
                    _ => {
                        bend_pose(
                            &mut pose, self.root, s, &guess, &rotation, &self.pole, &shape,
                            self.on, HZ, 0.218, 0.021,
                        )
                        .point
                    }
                };
                let miss: Vec<Vec3> = (0..n).map(|i| sub(self.goal[i], point[i])).collect();
                for i in 0..n {
                    let delta = length(sub(guess[i], point[i]));
                    let weight = self.on[i] * self.on[i];
                    let step = (0.024 / delta.max(1e-7)).min(1.) * (weight * weight);
                    guess[i] = add(guess[i], scale(miss[i], step));
                }
                (pose, miss)
            };
            let mut last = pass();
            for _ in 0..self.how.refine {
                last = pass();
            }
            last
        };
        let solver = self.how.solver;
        let (mut pose, miss) = solve(solver);
        if solver == Solver::Auto {
            let grade = |pose: &World, miss: &[Vec3]| {
                let miss: Vec<f64> = miss.iter().copied().map(length).collect();
                qualities(pose, s, &miss, self.on)
            };
            let first = grade(&pose, &miss);
            // The elbow can turn unstable near the shoulder. Compare whole
            // solutions, never frame by frame.
            if first[0] > 17. || first[1] > 14. || first[2] > 0.044 {
                let (other, miss) = solve(Solver::Offset);
                let cost = |[peak, change, miss]: [f64; 3]| {
                    (peak - 13.).max(0.) + 0.58 * (change - 8.).max(0.) + 42. * miss
                };
                if cost(grade(&other, &miss)) + 0.1 < cost(first) {
                    pose = other;
                }
            }
        }
        shape_transition(&mut pose, s, &shape, r, self.on, self.close);
        *r = pose;
        Ok(shape)
    }

    /// The finger profile and the wanted hand frame. May settle the axis, the
    /// palm direction and the elbow guide on the way.
    fn profile(&mut self, shoulder: &[Vec3]) -> Result<(Vec<Shape>, Vec<Mat3>), &'static str> {
        let (s, n) = (self.s, self.goal.len());
        let Grip {
            form, mode, radius, ..
        } = *self.how;
        if form == Form::Flat {
            let (shape, frame) = support_plane(s);
            let inv = tr(&frame);
            let hands = (0..n)
                .map(|i| {
                    let fingers = unit(perpendicular(self.axis[i], self.inward[i]));
                    mul_mat(&basis_xz(fingers, self.inward[i]), &inv)
                })
                .collect();
            return Ok((vec![shape], hands));
        }
        if self.how.solver == Solver::Plane {
            return Err("The surface search needs a flat hand");
        }
        if mode == Mode::Power {
            if form == Form::Fruit {
                return Err("A power grip needs a round handle");
            }
            let out = Bar {
                s,
                shoulder,
                goal: self.goal,
                axis: &self.axis,
                inward: &self.inward,
                guide: &self.pole,
                on: self.on,
                yaw: self.heading,
                shaft: form == Form::Shaft,
                radius,
            }
            .power();
            self.pole = out.pole;
            return Ok((out.profile, out.hand));
        }
        let shape = shape_at(s, form.name(), radius, 0.);
        if form == Form::Shaft {
            match mode {
                Mode::Swivel => self.swivel(shoulder),
                Mode::Auto => {
                    let sign = self.shaft_sign(shoulder, &shape);
                    for (axis, sign) in self.axis.iter_mut().zip(sign) {
                        *axis = scale(*axis, sign);
                    }
                }
                _ => {}
            }
        }
        let hands = (0..n)
            .map(|i| align_shape(s, &shape, self.axis[i], self.inward[i]))
            .collect();
        Ok((vec![shape], hands))
    }

    /// Turns the palm with the forearm around a handle that may spin.
    fn swivel(&mut self, shoulder: &[Vec3]) {
        let n = self.goal.len();
        let fore: Vec<Vec3> = (0..n)
            .map(|i| {
                aim_joint(
                    shoulder[i],
                    self.goal[i],
                    self.pole[i],
                    self.s,
                    0.245,
                    2.325,
                    0.017,
                )
                .1
            })
            .collect();
        let v: Vec<Vec3> = smooth3(&fore, 2.31)
            .iter()
            .zip(&self.axis)
            .map(|(&fore, &axis)| scale(cross(fore, axis), self.s))
            .collect();
        let active: Vec<bool> = (0..n)
            .map(|i| length(v[i]) > 0.26 && self.on[i] > 0.01)
            .collect();
        if !active.contains(&true) {
            return;
        }
        // Bridge the instants where the forearm runs along the axis.
        for (i, v) in smooth3(&bridge(&v, &active), 2.72).into_iter().enumerate() {
            let v = unit(perpendicular(v, self.axis[i]));
            if length(v) > 0.9 {
                self.inward[i] = v;
            }
        }
    }

    /// Which end of a shaft points to the thumb: once per contact, by the wrist
    /// that each choice would need.
    fn shaft_sign(&self, shoulder: &[Vec3], shape: &Shape) -> Vec<f64> {
        let (s, n) = (self.s, self.goal.len());
        let penalty = |sign: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let hand = align_shape(s, shape, scale(self.axis[i], sign), self.inward[i]);
                    let (fingers, _) = palm_directions(s, &hand);
                    let wrist = sub(self.goal[i], mv(&hand, shape.origin));
                    let (_, fore, _, tip) =
                        aim_joint(shoulder[i], wrist, self.pole[i], s, 0.218, 2.385, 0.013);
                    let along = dot3(fingers, fore).clamp(-1., 1.);
                    let back = (-along).max(0.);
                    1. - along + 3. * (back * back) + length(sub(tip, wrist)) * 3.
                })
                .collect()
        };
        let options = [penalty(1.), penalty(-1.)];
        let touching = |i: usize| self.on[i] > 0.00001;
        let mut sign = vec![1.; n];
        let contacts = runs((0..n).map(touching));
        for run in &contacts {
            let cost = options.each_ref().map(|p| {
                let weight = |i: usize| self.on[i].powi(3);
                let total: f64 = run.clone().map(weight).sum();
                let mean = run.clone().map(|i| p[i] * weight(i)).sum::<f64>() / total;
                mean + 0.17 * percentile(p[run.clone()].to_vec(), 97.)
            });
            if cost[1] + 0.06 < cost[0] {
                sign[run.clone()].fill(-1.);
            }
        }
        // Free frames take the sign of the nearest contact, so that no later
        // filter sees it flip.
        let held: Vec<usize> = contacts.into_iter().flatten().collect();
        if held.is_empty() {
            return sign;
        }
        (0..n)
            .map(|i| {
                let k = held.partition_point(|&h| h <= i);
                let before = held[k.saturating_sub(1)];
                let after = held[held.partition_point(|&h| h < i).min(held.len() - 1)];
                let closer = (i as i64 - before as i64) < (after as i64 - i as i64);
                sign[if closer { before } else { after }]
            })
            .collect()
    }
}
