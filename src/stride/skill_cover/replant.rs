//! When the body leans out past the edge, the rear foot leaves the floor and
//! comes after the load. It steps back before the body hides again.
use super::{arms, legs::ankle, Motion};
use crate::{
    format::AjianError,
    linalg::{mul_mat, Vec3},
    scipy_rot,
    stride::{
        action::{self, Anchor},
        refuse,
        state::{Col, Gait},
        vectors::*,
    },
};
use std::f64::consts::PI;

/// When the foot leaves and lands on the way out, then on the way back.
struct Beats {
    off: f64,
    down: f64,
    back: f64,
    home: f64,
}

impl Beats {
    fn new(a: &Motion, watch: f64, done: f64) -> Result<Self, AjianError> {
        let w = a.out - watch;
        let cross = |from: f64, to: f64, loaded: &dyn Fn(f64) -> bool| {
            a.t.iter()
                .zip(&a.frames)
                .map(|(t, f)| ((t - from) / (to - from), f.hips))
                .find(|&(u, hips)| u > 0. && u < 1. && loaded(hips))
                .map(|(u, _)| u)
        };
        let (Some(load), Some(unload)) = (
            cross(watch, a.out, &|hips| hips > 0.62),
            cross(a.hide, done, &|hips| 1. - hips > 0.238),
        ) else {
            return refuse("The body never loads the front foot");
        };
        let centre = watch + (load + 0.088).clamp(0.431, 0.635) * w;
        let recover = a.hide + (unload - 0.001).clamp(0.209, 0.415) * w;
        let span = (0.421 * w).clamp(0.281, 0.389);
        Ok(Self {
            off: centre - 0.51 * span,
            down: centre + 0.49 * span,
            back: recover - 0.523 * span,
            home: recover + 0.477 * span,
        })
    }
}

/// Plant the rear foot again. Returns its events.
pub(super) fn step(
    a: &mut Motion,
    rows: &mut [Col],
    [mut lead, mut rear]: [Anchor; 2],
    gait: &Gait,
) -> Result<Vec<(&'static str, f64)>, AjianError> {
    let n = a.t.len();
    let duration = 1.014 / a.p.tempo;
    let b = Beats::new(a, a.out - duration, a.hide + duration)?;
    let Beats {
        off,
        down,
        back,
        home,
    } = b;
    let base = |f: &Anchor, i: usize| sub(f.ank[i], ankle(gait, f.p[i], f.toe[i], f.yaw[i]));
    let gap = sub(base(&lead, n - 1), base(&rear, n - 1));
    let delta: Vec3 = [
        (0.345 * gap[0] + 0.035).clamp(0.146, 0.241),
        0.,
        (0.196 * gap[2]).clamp(0.045, 0.093),
    ];
    let orient = (rear.yaw[n - 1] - lead.yaw[n - 1]).clamp(0.158, 0.755) * 0.489 + 0.031;
    for i in 0..n {
        let t = a.t[i];
        let (out, home_way) = (lin(t, off, down), lin(t, back, home));
        let hold = smoother(out, 0., 1.) - 0.725 * smoother(home_way, 0., 1.);
        let b0 = (PI * out).sin().powi(2);
        let b1 = (PI * home_way).sin().powi(2);
        let mut ground = add(base(&rear, i), scale(delta, hold));
        ground = add(
            ground,
            [
                0.006 * b0 - 0.003 * b1,
                0.033 * b0 + 0.026 * b1,
                -0.017 * b0 - 0.011 * b1,
            ],
        );
        // Turn to the new facing only while the sole is light.
        rear.yaw[i] -= orient * hold;
        let early = smoother(t, off - 0.084, down - 0.047)
            - 0.725 * smoother(t, back - 0.033, home - 0.066);
        rear.pole[i] += 0.079 * b0 + 0.058 * b1 - orient * (0.82 * hold + 0.18 * early);
        // The heel peels, the toes push off and meet the floor first.
        let lifted = smoother(t, off - 0.147, off + 0.042);
        let mut p = mix(rear.p[i], 0.465, lifted);
        p = mix(
            p,
            0.321 + 0.014 * a.sway[i][4],
            smoother(t, down - 0.131, down + 0.123),
        );
        p = mix(p, 0.428, smoother(t, back - 0.134, back + 0.018));
        p = mix(p, 0.247, smoother(t, home - 0.109, home + 0.128));
        rear.p[i] = p;
        rear.toe[i] = mix(rear.toe[i], 0.187 * p, lifted) + 0.022 * b0 + 0.042 * b1;
        rear.ank[i] = add(ground, ankle(gait, p, rear.toe[i], rear.yaw[i]));
        // The front hip carries the change: it shifts before the rear toes
        // leave and gives way after they land.
        let ready = smoother(t, off - 0.319, off - 0.101);
        let pulse = |at: f64, width: f64| (-((t - at) / width).powi(2)).exp() * ready;
        let take = pulse(off + 0.031, 0.181);
        let send = pulse(back + 0.052, 0.174);
        let land = pulse(down + 0.058, 0.111);
        let settle = pulse(home + 0.061, 0.119);
        let bias =
            smoother(t, off - 0.157, down - 0.023) - 0.78 * smoother(t, back - 0.083, home + 0.076);
        let rise = 0.007
            * smoother(t, down - 0.05, down + 0.28)
            * (1. - smoother(t, back - 0.13, back + 0.23));
        a.root[i] = add(
            a.root[i],
            [
                0.019 * take + 0.013 * send - 0.012 * land - 0.010 * settle - 0.022 * bias,
                0.008 * take - 0.014 * land + 0.006 * send - 0.013 * settle + 0.034 * bias + rise,
                0.019 * take + 0.017 * send - 0.005 * land - 0.007 * settle - 0.003 * bias,
            ],
        );
        let turn = -0.225 * bias + 0.016 * land + 0.026 * settle;
        let lean = 0.024 * take + 0.024 * send - 0.017 * land - 0.009 * settle;
        lead.pole[i] += 0.193 * turn;
        for (j, k) in [
            (1, 1.),
            (2, 0.49),
            (3, 0.22),
            (4, 0.08),
            (6, 0.12),
            (32, 0.12),
        ] {
            let spin = mul_mat(&ry(k * turn), &xyz(0., 0., -k * lean));
            a.r[i][j] = mul_mat(&spin, &a.r[i][j]);
        }
    }
    let before_legs = a.root.clone();
    action::legs_from_anchors(
        &mut a.root,
        &mut a.r,
        &[lead, rear],
        a.p.hz,
        0.163,
        0.072,
        None,
    );
    for ((root, old), t) in a.root.iter_mut().zip(before_legs).zip(&a.t) {
        if *t < off - 0.292 {
            *root = old;
        }
    }
    arms::place(a);
    let adapted = action::from_world(&a.root, &a.r);
    let begin = ((off - 0.298) * a.p.hz).round_ties_even() as usize;
    let ramp = (0.088 * a.p.hz).round_ties_even();
    if begin == 0 || a.t[begin] <= a.cut + 0.673 {
        return refuse("The body leans out before it has settled");
    }
    // Both solutions share the contacts before this moment.
    for i in begin..n {
        let w = smoother(i as f64, begin as f64, begin as f64 + ramp);
        let (old, new) = (rows[i].clone(), &adapted[i]);
        for c in 0..3 {
            rows[i][c] = mix(old[c], new[c], w);
        }
        for k in (3..old.len()).step_by(4) {
            let mat = |row: &[f64]| {
                let q = [row[k], row[k + 1], row[k + 2], row[k + 3]];
                scipy_rot::as_matrix(scipy_rot::from_quat(q))
            };
            let q = scipy_rot::from_matrix(blend(&mat(&old), &mat(new), w));
            let last: f64 = q.iter().zip(&rows[i - 1][k..]).map(|(a, b)| a * b).sum();
            for (x, v) in rows[i][k..k + 4].iter_mut().zip(q) {
                *x = if last < 0. { -v } else { v };
            }
        }
    }
    let names = if a.p.left {
        ["左脚离地", "左脚跟进", "撤步", "重新承重"]
    } else {
        ["右脚离地", "右脚跟进", "撤步", "重新承重"]
    };
    Ok(names.into_iter().zip([off, down, back, home]).collect())
}
