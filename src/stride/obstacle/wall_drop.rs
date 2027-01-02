//! Moderate the last part of knee extension when a foot leaves a high rest.
use super::{
    cues,
    wall_walk::{leave, lowest, sole, WallStart},
};
use crate::linalg::{dot3, mul_mat};
use crate::{format::AjianError, stride};
use serde_json::Value;
use stride::{
    action::{fk, from_world},
    feet::bend_chain,
    refuse,
    signal::interp,
    skill_stairs::steps::environment,
    skills::Response,
    state::Col,
    vectors::*,
};

/// Column of joint `j`'s quaternion in a row.
pub(super) fn slot(j: usize) -> usize {
    3 + 4 * body()
        .ids
        .iter()
        .position(|&k| k == j)
        .expect("a rig joint")
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let power = stride::field(cfg, "soften", f64::NAN);
    if !(0. ..=1.).contains(&power) {
        return refuse("Choose soften between 0 and 1");
    }
    let mut wall = leave(cfg)?;
    if wall.raised && power > 0. {
        untuck(&mut wall, power);
    }
    Ok(Response {
        rows: wall.rows,
        events: cues(&wall.cues),
        props: environment(wall.blocks),
    })
}

fn untuck(w: &mut WallStart, power: f64) {
    let duration = w.arrive - w.depart;
    if duration < 0.22 {
        return;
    }
    let (p, mut r) = fk(&w.rows);
    let (hip, knee, ankle) = (w.ankle - 2, w.ankle - 1, w.ankle);
    let flex: Col = p
        .iter()
        .map(|p| angle(sub(p[ankle], p[knee]), sub(p[knee], p[hip])))
        .collect();
    let f: Col = w.t.iter().map(|t| (t - w.depart) / duration).collect();
    let start = interp(0.018, &f, &flex);
    let last = f
        .iter()
        .zip(&flex)
        .filter(|(f, _)| (0.646..1.05).contains(*f))
        .map(|(_, x)| *x)
        .fold(f64::INFINITY, f64::min);
    let relaxed = smooth(&flex, 0.159 * duration * w.hz);
    let (a, b) = (length(bone(knee)), length(bone(ankle)));
    // Move the ankle only vertically. The forward travel and the time of the
    // plant stay those of the gait. Keep clear of the floor while it drops.
    let shift: Col = (0..f.len())
        .map(|i| {
            let desired = last + (start - last) * (1. - smoother(f[i], -0.035, 0.938));
            let goal = 0.42 * relaxed[i] + 0.58 * desired;
            let amount =
                smoother(f[i], -0.008, 0.297) * (1. - smoother(f[i], 0.735, 1.014)) * power;
            let target = mix(flex[i], goal, amount);
            let d = sub(p[i][ankle], p[i][hip]);
            let flat = d[0] * d[0] + d[2] * d[2];
            let drop = (a * a + b * b + 2. * a * b * target.cos() - flat)
                .max(0.003)
                .sqrt();
            let offset = (p[i][hip][1] - drop) - p[i][ankle][1];
            let barrier = (lowest(&sole(&p[i], &r[i], ankle)) - 0.021).max(0.);
            let e = 0.005;
            -barrier + e * softplus((offset + barrier) / e) - e * softplus(-barrier / e)
        })
        .collect();
    for (i, shift) in smooth(&shift, 0.021 * w.hz).into_iter().enumerate() {
        let p = &p[i];
        let mut foot = p[ankle];
        foot[1] += shift * smoother(f[i], -0.012, 0.117) * (1. - smoother(f[i], 0.817, 1.));
        let (thigh, shin) = (sub(p[knee], p[hip]), sub(p[ankle], p[knee]));
        let axis = unit(sub(p[ankle], p[hip]));
        let hint = unit(sub(thigh, scale(axis, dot3(axis, thigh))));
        let (k, end) = bend_chain(p[hip], foot, hint, a, b);
        let r = &mut r[i];
        r[hip] = mul_mat(&align(thigh, sub(k, p[hip])), &r[hip]);
        r[knee] = mul_mat(&align(shin, sub(end, k)), &r[knee]);
    }
    let roots: Vec<_> = w.rows.iter().map(|x| [x[0], x[1], x[2]]).collect();
    let solved = from_world(&roots, &r);
    for (i, row) in w.rows.iter_mut().enumerate() {
        if f[i] > -0.012 && f[i] < 1. {
            for s in [hip, knee, ankle].map(slot) {
                row[s..s + 4].copy_from_slice(&solved[i][s..s + 4]);
            }
        }
    }
}
