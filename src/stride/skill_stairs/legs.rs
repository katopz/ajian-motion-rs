//! Cadence and contact corrections for stairs.
use super::super::signal::time_noise;
use super::super::state::{world, Channels, Col, State};
use super::super::vectors::{
    add, bone, ease, length, limit, mix, ry, scale, smooth, softplus, sub, World,
};
use super::super::{balance, feet, pose, skill_hike, skill_route};
use super::clock::Clock;
#[cfg(feature = "skills-steps")]
use super::posture;
use super::{envelope, step_clearance};
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, tr};

/// Phase the learned unloading impulse before the next support transition.
pub(super) fn descending(
    c: &mut Clock,
    v: &Channels,
    preload: &mut [f64],
    tau: f64,
    height: &[f64],
    unload: f64,
) {
    if unload == 0. || c.sign > 0. || height.is_empty() {
        return;
    }
    let a = &mut c.a;
    let (run, hz) = (c.run, a.p.hz);
    let short = ease(c.n as f64, 2., 5.);
    let amplitude = a.col(|i| unload * c.stair[i] * short);
    if amplitude.iter().all(|&v| v == 0.) {
        return;
    }
    let wave = |x: &[f64]| {
        let low = smooth(x, tau * 0.62 * hz);
        let residual: Col = x.iter().zip(low).map(|(x, y)| x - y).collect();
        smooth(&residual, tau * 0.088 * hz)
    };
    let y = wave(&v["height"]);
    let power = smooth(&a.col(|i| y[i] * y[i]), tau * hz * 0.91);
    let req = a.col(|i| {
        let rms = (power[i] + 0.000022).sqrt();
        let target = limit(height[i], 0.039, 0.083, 0.004) * 0.243 * (0.92 - 0.046 * run);
        (y[i] / (1.53 * rms)).tanh() * target * 1.703
    });
    let phased = a.shift(&req, 0.174 * tau);
    let low = smooth(preload, hz * tau * 0.57);
    for i in 0..a.n() {
        let factor = (0.80 - 0.16 * run) * amplitude[i];
        let base = preload[i] - low[i];
        let guide = limit(
            factor * (phased[i] - base - 0.0035) * 1.88,
            -0.038,
            0.036,
            0.004,
        ) * amplitude[i].powf(0.34);
        preload[i] += guide;
        a.vertical[i] += guide * 0.63;
    }
    let mut noise = time_noise(&a.t, &mut a.seed, tau * 1.96, 0.57, 0.);
    for x in &mut noise {
        *x *= a.p.life;
    }
    let fix = a.col(|i| amplitude[i] * (0.2 + 0.8 * (1. - run)));
    for (l, r) in [("l_up_arm", "r_up_arm"), ("l_fore", "r_fore")] {
        let adjust = a.col(|i| {
            let swing = 0.5 * (a.y[l][i] - a.y[r][i]);
            fix[i] * (0.197 + 0.078 * noise[i]) * swing
        });
        a.y.edit(l, |i, x| x + adjust[i]);
        a.y.edit(r, |i, x| x - adjust[i]);
    }
    let bend = wave(&v["side_bend"]);
    let head = wave(&v["head_pitch"]);
    let eyes = a.shift(
        &a.col(|i| amplitude[i] * (0.04 * noise[i] + 0.49 * head[i])),
        0.137,
    );
    let gaze = time_noise(&a.t, &mut a.seed, 1.18, 0.035, 0.);
    for i in 0..a.n() {
        a.extra_side[i] +=
            amplitude[i] * (bend[i] * 0.612 + v["sway"][i] * 0.49 + 0.009 * noise[i]);
        a.extra_lean[i] += amplitude[i] * noise[i] * 0.026;
        a.eyes[i] += eyes[i];
        a.gaze_lead[i] += amplitude[i] * gaze[i] * a.p.life;
        a.pose_lead[i] += fix[i] * v["chest_yaw"][i] * 0.17;
    }
}

/// Keep the palm and fingers outside the lifted thigh in the moving pelvis frame.
fn guard_shin(a: &State, r: &World, j: usize, s: f64, w: &mut pose::Swing) {
    let fem = if s < 0. { 69 } else { 83 };
    let (upper_len, fore_len) = (length(bone(j + 1)), length(bone(j + 2)));
    let hold = a.col(|i| {
        let q = tr(&a.r[i]);
        let upper = add(
            add(
                add(mv(&r[i][1], bone(2)), mv(&r[i][2], bone(3))),
                mv(&r[i][3], bone(j - 1)),
            ),
            mv(&r[i][j - 1], bone(j)),
        );
        let hip = mv(&r[i][1], bone(fem));
        let thigh = mv(&mul_mat(&q, &r[i][fem]), bone(fem + 1));
        let arm = pose::ray(w.angle[i], w.side[i] * s);
        let fore = pose::ray(w.fore[i], w.low[i] * s);
        let turn = ry(a.arms_turn.as_ref().map_or(0., |angles| angles[i]));
        let p0 = add(
            mv(&q, sub(upper, hip)),
            mv(&turn, add(scale(arm, upper_len), scale(fore, fore_len))),
        );
        let dir = mv(&turn, fore);
        let norm = (thigh[1] * thigh[1] + thigh[2] * thigh[2]).max(0.024);
        let mut need = f64::NEG_INFINITY;
        for k in [0., 0.058, 0.104] {
            let point = add(p0, scale(dir, k));
            let tc = ((point[1] * thigh[1] + point[2] * thigh[2]) / norm).clamp(0., 0.80);
            let err = sub(point, scale(thigh, tc));
            let ell = (err[1] * err[1] + (err[2] * 0.886).powi(2)).sqrt();
            let wish = (0.117 - 0.024 * tc) * (1. - (ell / 0.163).powi(2)).max(0.002).sqrt();
            need = need.max(wish - err[0] * s);
        }
        0.006 * softplus(need / 0.006)
    });
    let impulse = smooth(&a.col(|i| hold[i].min(0.055)), a.p.hz * 0.057);
    let sustained = smooth(&hold, a.p.hz * 0.106);
    let amount = a.col(|i| 0.67 * impulse[i] + 0.40 * sustained[i]);
    let upper = a.shift(&amount, 0.027);
    let lower = a.shift(&amount, -0.009);
    for i in 0..a.n() {
        w.side[i] += upper[i] * 0.46 / upper_len;
        w.low[i] += lower[i] * 0.57 / fore_len;
    }
}

pub(super) fn render(
    mut c: Clock,
    swings: [skill_route::Swing; 2],
    preload: Col,
) -> Result<Vec<Vec<f64>>, AjianError> {
    let (r, _) = lower(&mut c, swings, preload);
    finish(&mut c, r, |_, _| Ok(()))
}
#[cfg(feature = "skills-terrain")]
pub(super) fn free_rows(
    c: &mut Clock,
    swings: [skill_route::Swing; 2],
    preload: Col,
    follow: &posture::Follow,
) -> Result<Vec<Vec<f64>>, AjianError> {
    let (r, _) = lower(c, swings, preload);
    finish(c, r, |c, r| posture::adjust(&c.a, r, &c.ground(), follow))
}
fn lower(
    c: &mut Clock,
    mut swings: [skill_route::Swing; 2],
    preload: Col,
) -> (World, [super::super::state::Foot; 2]) {
    let hip = feet::straight_hip(&c.a);
    skill_route::separate(&c.a, &mut swings);
    let mut feet = swings.map(|s| s.foot);
    let distance = feet::vertical(&mut c.a, &feet, &hip);
    let a = &mut c.a;
    let overflow = a.col(|i| {
        let target = mix(a.desired[i], preload[i], 0.763 * c.stair[i]);
        let top = a.desired[i] - distance[i];
        target - top + 0.008
    });
    let adjust = envelope(&overflow, a.dt, 0.122);
    for i in 0..a.n() {
        a.desired[i] = mix(a.desired[i], preload[i], 0.763 * c.stair[i]) - 0.83 * adjust[i];
    }
    balance::joint_solve(a, &mut feet, &hip);
    for (root, y) in a.root.iter_mut().zip(&c.yhop) {
        root[1] += y;
    }
    for f in &mut feet {
        for (ank, y) in f.ank.iter_mut().zip(&c.yhop) {
            ank[1] += y;
        }
        let margin = c.a.col(|i| {
            step_clearance(c, f.ank[i], f.yaw[i], f.p[i], f.toe[i], 0.) - f.ank[i][1] + 0.00057
        });
        let adjust = envelope(&margin, c.a.dt, 0.061);
        for (ank, y) in f.ank.iter_mut().zip(adjust) {
            ank[1] += y;
        }
    }
    let a = &mut c.a;
    skill_hike::settle_reach(a, &feet, &hip);
    let mut r = world(a.n());
    for (row, pelvis) in r.iter_mut().zip(hip) {
        row[1] = pelvis;
    }
    feet::solve_legs(a, &feet, &mut r);
    (r, feet)
}
#[cfg(feature = "skills-steps")]
pub(super) fn step_rows(
    c: &mut Clock,
    mut swings: [skill_route::Swing; 2],
    mut preload: Col,
    cfg: &serde_json::Value,
    mode: &str,
) -> Result<Vec<Vec<f64>>, AjianError> {
    let fast = !matches!(mode, "StairAngle" | "StairSingle");
    if matches!(mode, "StairAngle" | "StairTurn") {
        super::corner::drift(c, &mut swings, cfg);
    }
    if fast && c.sign < 0. {
        super::landing::light(c, &mut swings, &mut preload, cfg);
    }
    let (mut r, mut feet) = lower(c, swings, preload);
    if mode == "StairAngle" {
        super::corner::refine(c, &mut feet, &mut r, cfg);
    }
    if fast && c.sign < 0. {
        super::landing::accept(c, &mut feet, &mut r, cfg, mode);
    }
    finish(c, r, |c, r| {
        if mode != "StairAngle" {
            let follow = posture::Follow::response(if fast { 0.838 } else { 1. });
            posture::adjust(&c.a, r, &c.ground(), &follow)?;
        }
        if fast {
            super::energy::linked(c, r, cfg);
        }
        Ok(())
    })
}
fn finish(
    c: &mut Clock,
    mut r: World,
    adjust: impl FnOnce(&Clock, &mut World) -> Result<(), AjianError>,
) -> Result<Vec<Vec<f64>>, AjianError> {
    pose::torso(&mut c.a, &mut r);
    pose::place_arms(&mut c.a, &mut r, guard_shin);
    adjust(c, &mut r)?;
    let rows = pose::Solved::pack_rows(&c.a, &r);
    if rows.iter().flatten().any(|x| !x.is_finite()) {
        return Err(AjianError::Arithmetic("Invalid stair output"));
    }
    Ok(rows)
}
