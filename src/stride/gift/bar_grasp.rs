//! `bar_grasp.py`: a power grip on a round bar. The elbow angle around the
//! shoulder-to-grip line is chosen over all frames at once, then the fingers and
//! the palm roll are fitted to the slope of the bar.
use super::{
    stats::{bridge, cheapest_path, linspace, median, unwrap},
    HZ,
};
use crate::{
    linalg::{cross, dot3, mv, Mat3, Vec3},
    stride::{
        reach::{aim_joint, safeaxis, wrist_cap},
        skill_grip::{align_shape, shape_at, wrist, Shape},
        vectors::*,
        weights::group,
    },
};
use std::f64::consts::PI;

pub struct Bar<'a> {
    /// -1 is the left hand.
    pub s: f64,
    pub shoulder: &'a [Vec3],
    pub goal: &'a [Vec3],
    /// Unit vector from the little finger towards the thumb.
    pub axis: &'a [Vec3],
    /// Unit palm normal, square to `axis`.
    pub inward: &'a [Vec3],
    pub guide: &'a [Vec3],
    pub on: &'a [f64],
    pub yaw: &'a [f64],
    /// A thin bar. Otherwise a vessel of `radius`.
    pub shaft: bool,
    pub radius: f64,
}

pub struct Power {
    pub profile: Vec<Shape>,
    pub pole: Vec<Vec3>,
    pub hand: Vec<Mat3>,
}

/// `work_grip12.sleeve`: the dense finger profile of a slanted thin bar.
fn sleeve(s: f64, tilt: f64) -> Shape {
    let m = group("handrail");
    let field = |left, right| m.vec(if s < 0. { left } else { right });
    let (x, table) = (field("9-grid", "35-grid"), field("9-shape", "35-shape"));
    let k = x.partition_point(|v| *v < tilt).clamp(1, x.len() - 1) - 1;
    let u = ((tilt - x[k]) / (x[k + 1] - x[k])).clamp(0., 1.);
    let v3 = |c: usize| {
        std::array::from_fn(|i| mix(table[51 * k + c + i], table[51 * (k + 1) + c + i], u))
    };
    Shape {
        origin: v3(0),
        axis: unit(v3(3)),
        digits: std::array::from_fn(|j| v3(6 + 3 * j)),
        spread: shape_at(s, "shaft", 0.026, 0.).spread,
    }
}

impl Bar<'_> {
    fn side(&self, i: usize) -> Vec3 {
        mv(&ry(self.yaw[i]), EX)
    }

    fn bend_plane(&self) -> Vec<Vec3> {
        let s = self.s;
        let j = wrist(s);
        let (a, b) = (length(bone(j - 1)), length(bone(j)) + 0.053);
        let reach_at = |t: f64| (a * a + b * b + 2. * a * b * t.cos()).sqrt();
        let (lo, hi) = (reach_at(2.294), reach_at(0.23));
        let grid = linspace(-1.396, 1.396, 39);
        let mut planes = Vec::with_capacity(self.goal.len());
        let mut cost = Vec::with_capacity(self.goal.len());
        for i in 0..self.goal.len() {
            let (bar, inward) = (self.axis[i], self.inward[i]);
            let ray = sub(self.goal[i], self.shoulder[i]);
            let line = unit(ray);
            let hint = mv(&ry(self.yaw[i]), [s * 0.87, -0.32, -0.17]);
            let base = safeaxis(self.guide[i], line, hint);
            let base = safeaxis(base, line, [s, -0.06, 0.]);
            let twist = cross(line, base);
            let reach = limit(length(ray), lo, hi, 0.01);
            let d = (a * a - b * b + reach * reach) / (2. * reach);
            let out = (a * a - d * d).max(1e-6).sqrt();
            let outward = self.side(i);
            let row = grid.iter().map(|&g| {
                let pole = add(scale(base, g.cos()), scale(twist, g.sin()));
                let u = add(scale(line, d), scale(pole, out));
                let fore = unit(sub(scale(line, reach), u));
                let tilt = dot3(fore, bar).clamp(-0.9999, 0.9999).asin();
                let normal = unit(scale(cross(fore, bar), s));
                let palm = dot3(normal, inward);
                // The elbow may not fold through the torso, and it stays low
                // when the reach is low.
                let side = (s * dot3(u, outward) + 0.041).min(0.);
                let height = (u[1] - 0.46 * ray[1] - 0.028).max(0.);
                let elbow = 365. * side * side + 84. * height * height;
                let steep = (tilt.abs() - 0.649).max(0.);
                let loss = 0.22 * (tilt * tilt)
                    + 6.75 * (steep * steep)
                    + 0.107 * ((1. - palm) * (1. - palm))
                    + elbow;
                loss * (0.062 + 0.938 * (self.on[i] * self.on[i])) + 0.159 * (g * g)
            });
            cost.push(row.collect());
            planes.push((base, twist));
        }
        cheapest_path(&cost, &grid, 164.)
            .iter()
            .zip(planes)
            .map(|(g, (base, twist))| unit(add(scale(base, g.cos()), scale(twist, g.sin()))))
            .collect()
    }

    /// The palm normal that suits the forearm, on one branch of roll.
    fn palm_normal(&self, fore: &[Vec3]) -> Vec<Vec3> {
        let (s, bar) = (self.s, self.axis);
        let n = bar.len();
        let mut v: Vec<Vec3> = (0..n).map(|i| scale(cross(fore[i], bar[i]), s)).collect();
        let reliable: Vec<bool> = (0..n)
            .map(|i| length(v[i]) > 0.27 && self.on[i] > 0.06)
            .collect();
        if reliable.contains(&true) {
            v = bridge(&v, &reliable);
        }
        let v = smooth3(&v, 0.034 * HZ);
        let mut roll = unwrap(
            (0..n)
                .map(|i| {
                    let v = unit(sub(v[i], scale(bar[i], dot3(v[i], bar[i]))));
                    dot3(cross(self.inward[i], v), bar[i]).atan2(dot3(self.inward[i], v))
                })
                .collect(),
        );
        let held: Vec<f64> = (0..n)
            .filter(|&i| self.on[i] > 0.04)
            .map(|i| roll[i])
            .collect();
        let turns = if held.is_empty() {
            0.
        } else {
            2. * PI * (median(held) / (2. * PI)).round_ties_even()
        };
        for x in &mut roll {
            *x = limit(*x - turns, -1.962, 1.962, 0.12) * 0.86;
        }
        smooth(&roll, 1.69)
            .iter()
            .enumerate()
            .map(|(i, &x)| mv(&expv(scale(bar[i], x)), self.inward[i]))
            .collect()
    }

    pub fn power(&self) -> Power {
        let s = self.s;
        let n = self.goal.len();
        let pole = self.bend_plane();
        // The first pass aims the forearm at the grip itself.
        let mut before = self.goal.to_vec();
        let mut normal: Vec<Vec3> = vec![];
        let mut tilt: Vec<f64> = vec![];
        let (mut profile, mut ideal) = (vec![], vec![]);
        for pass in 0..5 {
            let fore: Vec<Vec3> = (0..n)
                .map(|i| aim_joint(self.shoulder[i], before[i], pole[i], s, 0.224, 2.367, 0.011).1)
                .collect();
            let wanted = self.palm_normal(&fore);
            let slope: Vec<f64> = (0..n)
                .map(|i| dot3(fore[i], self.axis[i]).clamp(-0.991, 0.991).asin())
                .collect();
            let hi = if self.shaft { 0.776 } else { 0.464 };
            let lo = if self.shaft { -0.776 } else { -0.747 };
            let pitch: Vec<f64> = smooth(&slope, 1.637)
                .iter()
                .map(|&x| limit(x, lo, hi, 0.038))
                .collect();
            if pass == 0 {
                (tilt, normal) = (pitch, wanted);
            } else {
                for i in 0..n {
                    tilt[i] = mix(tilt[i], pitch[i], 0.67);
                    normal[i] = unit(mix3(normal[i], wanted[i], 0.61));
                }
            }
            profile = tilt
                .iter()
                .map(|&t| {
                    if self.shaft {
                        sleeve(s, t)
                    } else {
                        shape_at(s, "vessel", self.radius, t)
                    }
                })
                .collect();
            ideal = (0..n)
                .map(|i| align_shape(s, &profile[i], self.axis[i], normal[i]))
                .collect::<Vec<_>>();
            for i in 0..n {
                let hand = wrist_cap(s, fore[i], ideal[i], 0.382, 0.427, 0.206);
                before[i] = sub(self.goal[i], mv(&hand, profile[i].origin));
            }
        }
        if self.shaft {
            for digit in 0..15 {
                let track: Vec<Vec3> = profile.iter().map(|p| p.digits[digit]).collect();
                for (p, d) in profile.iter_mut().zip(smooth3(&track, 1.53)) {
                    p.digits[digit] = d;
                }
            }
        }
        Power {
            profile,
            pole,
            hand: ideal,
        }
    }
}
