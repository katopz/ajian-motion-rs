//! The trunk over a long tool. Both arms pay for their reach with it.
use super::{
    component, free_arms,
    grip::{shortfall, take_grip, Request},
    stance::Stance,
};
use crate::linalg::{mul_mat, mv, Vec3};
use crate::stride::{
    action::{legs_from_anchors, spine},
    skill_gaze::{angle_look, Look},
    state::Col,
    vectors::*,
};

pub(in crate::stride) struct Trunk {
    pub nominal: Vec<Vec3>,
    pub pitch: Col,
    pub hip_pitch: Col,
    pub turn: Col,
    pub twist: Col,
    pub roll: Col,
    pub side: Col,
    pub hip_roll: Col,
    /// What the eyes follow.
    pub target: Vec<Vec3>,
}

pub(in crate::stride) struct Task<'a> {
    pub t: &'a [f64],
    pub hz: f64,
    pub seed: u64,
    /// 1 with the left foot in front.
    pub sign: f64,
    pub stance: &'a Stance,
    /// The bearing of the work from the stance.
    pub lane: &'a [f64],
    pub chest: &'a [f64],
    pub requests: &'a [Request; 2],
}

struct Correction {
    shift: Vec<Vec3>,
    bend: Col,
    wind: Col,
}

impl Trunk {
    pub fn empty(n: usize) -> Self {
        let col = || Col::with_capacity(n);
        Self {
            nominal: Vec::with_capacity(n),
            pitch: col(),
            hip_pitch: col(),
            turn: col(),
            twist: col(),
            roll: col(),
            side: col(),
            hip_roll: col(),
            target: vec![],
        }
    }

    fn pose(&self, a: &Task, c: &Correction) -> (Vec<Vec3>, World) {
        let n = a.t.len();
        let (stance, h) = (a.stance, &a.stance.h);
        let mut root: Vec<Vec3> = (0..n)
            .map(|i| add(self.nominal[i], mv(&stance.axes[i], c.shift[i])))
            .collect();
        let mut r: World = (0..n)
            .map(|i| {
                let chest = a.chest[i];
                let mut r = spine(
                    h[i],
                    self.pitch[i] + c.bend[i],
                    self.hip_pitch[i] + 0.689 * c.bend[i],
                    self.turn[i] + 0.318 * c.wind[i],
                    self.twist[i] + c.wind[i],
                    self.hip_roll[i],
                    self.roll[i],
                    self.side[i],
                    0.608 + 0.21 * chest,
                    a.lane[i] * 0.39,
                    self.roll[i] * 0.19,
                    0.,
                );
                for (s, j) in [(-1., 6), (1., 32)] {
                    let forward = if s == -a.sign {
                        0.207 + 0.116 * chest
                    } else {
                        -0.056 + 0.121 * chest
                    };
                    r[j] = mul_mat(&r[j], &xyz(0., -s * forward, s * (-0.111 - 0.049 * chest)));
                }
                r
            })
            .collect();
        legs_from_anchors(&mut root, &mut r, &stance.feet, a.hz, 0.152, 0.071, Some(h));
        (root, r)
    }

    /// Settle the trunk between both grips, then close the hands.
    pub fn balance(&self, a: &Task) -> (Vec<Vec3>, World) {
        let n = a.t.len();
        let mut c = Correction {
            shift: vec![[0.; 3]; n],
            bend: vec![0.; n],
            wind: vec![0.; n],
        };
        for _ in 0..4 {
            let (root, r) = self.pose(a, &c);
            let err = shortfall(&root, &r, a.requests, &a.stance.axes, a.hz);
            let part: Vec<Vec3> = err
                .offset
                .iter()
                .map(|d| [0.762 * d[0], 0.762 * d[1] * 0.687, 0.762 * d[2]])
                .collect();
            let part = smooth3(&part, 0.062 * a.hz);
            let uneven: Vec<Vec3> = (0..n).map(|i| sub(err.left[i], err.right[i])).collect();
            let (y, z) = (component(&uneven, 1), component(&uneven, 2));
            let lean: Col = (0..n).map(|i| (z[i] - 0.42 * y[i]) * 0.649).collect();
            let lean = smooth(&lean, 0.042 * a.hz);
            for i in 0..n {
                let d = err.offset[i];
                let charge = limit(0.989 * d[2] - 0.794 * d[1], -0.098, 0.118, 0.011);
                let [x, y, z] = add(c.shift[i], part[i]);
                c.shift[i] = [
                    limit(x, -0.093, 0.093, 0.013),
                    limit(y, -0.132, 0.047, 0.008),
                    limit(z, -0.117, 0.117, 0.013),
                ];
                c.bend[i] = limit(c.bend[i] + 0.714 * charge, -0.16, 0.285, 0.012);
                c.wind[i] = limit(c.wind[i] + lean[i], -0.233, 0.239, 0.018);
            }
        }
        let (root, mut r) = self.pose(a, &c);
        free_arms(&mut r, &a.stance.h, [0.22, 0.29], [0.832, 0.02], 0.36);
        let pre = r.clone();
        angle_look(
            &mut r,
            &pre,
            &root,
            &Look {
                t: a.t,
                hz: a.hz,
                seed: a.seed as f64,
                aim: &self.target,
                weight: &vec![0.834; n],
                prior: &vec![0.; n],
                span: 1.135,
                limit_down: 1.138,
            },
        );
        for (s, request) in [-1., 1.].into_iter().zip(a.requests) {
            take_grip(s, &root, &mut r, request, a.hz);
        }
        (root, r)
    }
}
