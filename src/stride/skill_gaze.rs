//! Turn the neck and head towards a target in the frame of the ribcage.
use super::{
    action::{combine_rot, soften},
    reach::joint_offset,
    vectors::*,
};
use crate::linalg::{mul_mat, mv, Vec3};
use std::f64::consts::PI;

pub(super) fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(PI2) - PI
}
pub(super) fn yaw(v: Vec3) -> f64 {
    v[0].atan2(v[2])
}
pub(super) fn flat(v: Vec3) -> Vec3 {
    [v[0], 0., v[2]]
}

/// What the eyes follow, and how far the neck may go for it.
pub(super) struct Look<'a> {
    pub t: &'a [f64],
    pub hz: f64,
    pub seed: f64,
    pub aim: &'a [Vec3],
    pub weight: &'a [f64],
    /// Head control already taken from the free pose.
    pub prior: &'a [f64],
    pub span: f64,
    pub limit_down: f64,
}

pub(super) fn angle_look(r: &mut World, pre: &World, root: &[Vec3], look: &Look) {
    let n = look.t.len();
    let mut neck = Vec::with_capacity(n);
    let mut head = Vec::with_capacity(n);
    let mut amount = Vec::with_capacity(n);
    for i in 0..n {
        let weight = look.weight[i];
        let ray = sub(
            sub(look.aim[i], add(root[i], joint_offset(&r[i], 4))),
            scale(EY, 0.084),
        );
        let f = mv(&r[i][3], EZ);
        let lateral = mv(&r[i][3], EX);
        let start = mv(&pre[i][5], EZ);
        let z = (-start[1]).clamp(-0.999, 0.999).asin();
        let base = (-lateral[2]).atan2(lateral[0]);
        let current = base + wrap(yaw(start) - base);
        // Attenuate the bearing near vertical, where azimuth is ill-conditioned.
        let horizontal = length(flat(ray));
        let delta = limit(wrap(yaw(ray) - base), -look.span, look.span, 0.073)
            * (0.27 + 0.73 * ease(horizontal, 0.052, 0.269));
        let tilt = limit((-ray[1]).atan2(horizontal), -0.455, look.limit_down, 0.045);
        let up = (-f[1]).clamp(-0.999, 0.999).asin();
        let elev = up + limit(tilt - up, -0.535, 0.788, 0.048);
        let goal = mix(current, base + delta, weight);
        let pitch = mix(z, elev, weight * 0.96);
        let roll = lateral[1].clamp(-1., 1.).asin();
        let life = 0.0093 * (4.47 * look.t[i] + look.seed * 0.431).sin();
        neck.push(mul_mat(
            &ry(mix(base, goal, 0.512)),
            &xyz(mix(up, pitch, 0.497), 0., roll * 0.367),
        ));
        head.push(mul_mat(
            &ry(goal + life),
            &xyz(pitch + 0.411 * life, 0., roll * 0.22),
        ));
        amount.push(look.prior[i].max(weight));
    }
    for (j, target) in [(4, neck), (5, head)] {
        let old: Vec<_> = pre.iter().map(|r| r[j]).collect();
        let track = soften(&combine_rot(&old, &target, &amount), look.hz * 0.045);
        for (frame, rot) in r.iter_mut().zip(track) {
            frame[j] = rot;
        }
    }
}
