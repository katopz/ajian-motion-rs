//! Non-periodic movements anchored to a stance, including weight transfer.
mod pivot;
#[cfg(feature = "skills-interaction")]
pub(super) use pivot::timings;
#[cfg(any(feature = "skills-labor", feature = "skills-freight"))]
pub(super) use pivot::turned_body;
mod response;
mod side;
#[cfg(feature = "skills-terrain")]
pub(super) use side::step_aside;

use super::feet::{rocker, smoother_min, soft_envelope, solve_legs, straight_hip, vertical};
use super::signal::{gradient, gradient_step, interp, interpolate, Ends, PchipTable, Spline};
use super::skill_walk::profile as knots;
use super::stand::{apply_stand, stance_signal};
use super::state::{world, Channels, Col, Foot, Gait, Runner, State};
use super::vectors::{
    add, bone, ease, length, limit, mix, ry, scale, smooth, smooth3, smooth_rows, smoother,
    softplus, sub, turned, World, RAD,
};
use super::weights::group;
use super::{balance, field as param, phase, pose, refuse};
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, tr, Mat3};
use crate::rng::Generator;
use serde_json::Value;
use std::f64::consts::PI;

type Rows = Vec<Vec<f64>>;

pub(super) fn station(mode: &str, cfg: &Value) -> Result<Rows, AjianError> {
    match mode {
        "Idle" => idle(cfg),
        "Side" => side::lateral(cfg),
        "Pivot" => pivot::pivot(cfg),
        _ => refuse("Unknown station controller"),
    }
}

fn lateral_clearance(a: &State, r: &World, j: usize, s: f64, w: &mut pose::Swing) {
    // Clear the opening knee before it reaches the hand. The wrist lags behind.
    let leg = if s < 0.0 { 69 } else { 83 };
    let out = a.col(|i| {
        let thigh = mv(&mul_mat(&tr(&a.r[i]), &r[i][leg]), bone(leg + 1));
        0.010 * softplus((s * thigh[0] - 0.015) / 0.010)
    });
    let out = smooth(&out, a.p.hz * 0.083);
    let keep = a.col(|i| 0.032 * (out[i] / 0.057).tanh() + 0.11 * out[i]);
    let upper = a.shift(&keep, 0.078);
    let lower = a.shift(&keep, -0.025);
    let speed = a.shift(&gradient_step(&out, a.dt), -0.075);

    let (upper_len, lower_len) = (length(bone(j + 1)), length(bone(j + 2)));
    for i in 0..a.n() {
        w.side[i] += upper[i] * 0.67 / upper_len;
        w.low[i] += lower[i] * 0.55 / lower_len;
        w.fore[i] -= s * speed[i] * 0.081;
    }
}

fn seed(cfg: &Value) -> Result<u64, AjianError> {
    match cfg.get("seed") {
        None => Ok(244),
        Some(v) => super::seed_value(v.as_u64().map(i128::from)),
    }
}

fn still(cfg: &Value, seconds: f64, life: f64) -> Result<State, AjianError> {
    let hz = match cfg.get("hz") {
        None => 60.,
        Some(value) => match value.as_u64() {
            Some(rate @ 24..=120) => rate as f64,
            _ => return refuse("Use an integer frame rate from 24 to 120"),
        },
    };
    if !(0.3..=120.).contains(&seconds) {
        return refuse("Frame rate or duration out of range");
    }
    let mut a = phase::clock(Gait {
        seconds,
        hz,
        pad: 0.,
        seed: seed(cfg)?,
        life,
        heading: param(cfg, "heading", 0.),
        arm: param(cfg, "arm", 1.),
        skill: true,
        runner: Runner::Raw,
        predict: false,
        ..Gait::default()
    });
    a.h.fill(a.p.heading * RAD);
    a.r.fill(ry(a.p.heading * RAD));
    for key in group("walk").text("channels") {
        a.y.set(key, vec![0.; a.n()]);
    }
    Ok(a)
}

#[derive(Clone, Copy, PartialEq)]
enum Support {
    Quiet,
    Lateral,
    Pivot,
}

fn finish(a: State, feet: [Foot; 2], support: Support) -> Rows {
    solve_stance(a, feet, support).0.rows()
}

fn solve_stance(mut a: State, mut feet: [Foot; 2], support: Support) -> (pose::Solved, [Foot; 2]) {
    let hip = straight_hip(&a);
    if support == Support::Quiet {
        standing_height(&mut a, &feet, &hip);
    } else {
        vertical(&mut a, &feet, &hip);
        balance::joint_solve(&mut a, &mut feet, &hip);
    }
    let mut r = world(a.n());
    for (row, pelvis) in r.iter_mut().zip(hip) {
        row[1] = pelvis;
    }
    solve_legs(&a, &feet, &mut r);
    pose::torso(&mut a, &mut r);
    if support == Support::Lateral {
        pose::place_arms(&mut a, &mut r, lateral_clearance);
    } else {
        pose::arms(&mut a, &mut r);
    }
    (pose::Solved { a, r }, feet)
}

fn standing_height(a: &mut State, feet: &[Foot; 2], hip: &[Mat3]) {
    let mut top = vec![[0.; 2]; a.n()];
    let mut desired = vec![0.; a.n()];
    for (k, (f, j)) in feet.iter().zip([69, 83]).enumerate() {
        let (la, lb) = (length(bone(j + 1)), length(bone(j + 2)));
        for i in 0..a.n() {
            let d = sub(sub(f.ank[i], a.root[i]), mv(&hip[i], bone(j)));
            let horizontal = d[0] * d[0] + d[2] * d[2];
            let base = a.root[i][1] + d[1];
            top[i][k] = base + ((la + lb - 0.00146).powi(2) - horizontal).max(0.07).sqrt();
            desired[i] += base
                + (la * la + lb * lb + 2. * la * lb * f.bend[i].cos() - horizontal)
                    .max(0.07)
                    .sqrt();
        }
    }
    let cap = a.col(|i| smoother_min(&top[i], 0.0012));
    let target = a.col(|i| mix(a.root[i][1], desired[i] * 0.5, 0.74));
    let diff = soft_envelope(&a.col(|i| target[i] - cap[i]), a.p.hz * 0.096, 0.002);
    for i in 0..a.n() {
        let h = target[i] - 0.0016 * softplus(diff[i] / 0.0016);
        a.root[i][1] = h - 0.0006 * softplus((h - cap[i]) / 0.0006);
        a.vertical[i] = a.root[i][1] - 0.903;
    }
}

pub(super) fn idle(cfg: &Value) -> Result<Rows, AjianError> {
    Ok(standing(cfg)?.0.rows())
}

pub(super) fn standing(cfg: &Value) -> Result<(pose::Solved, [Foot; 2]), AjianError> {
    let stance = param(cfg, "stance", 0.184);
    let stagger = param(cfg, "stagger", 0.073);
    if !(0.13..=0.32).contains(&stance) || stagger.abs() > 0.24 {
        return refuse("Stance or stagger outside range");
    }
    let mut a = still(cfg, param(cfg, "seconds", 7.2), param(cfg, "life", 0.90))?;
    let transfer = knots(cfg, "transfer")?;
    let mut target = interpolate(&a.t, &transfer, param(cfg, "support", -0.025));
    for v in &mut target {
        *v = v.clamp(-0.067, 0.067);
    }
    let mut rest = stance_signal(
        &a.t,
        a.p.seed,
        stance,
        &vec![stagger; a.n()],
        &target,
        a.p.life,
    );
    a.gaze_lead = interpolate(&a.t, &knots(cfg, "gaze")?, 0.)
        .iter()
        .map(|v| v * RAD)
        .collect();
    if !transfer.is_empty() {
        let lag = a.col(|i| target[i] - interp(a.t[i] - 0.186, &a.t, &target));
        let turn = gradient(&a.gaze_lead, &a.t);
        let hip = smooth(&gradient(&target, &a.t), a.p.hz * 0.079);
        let twist: Col = smooth(&turn, a.p.hz * 0.106)
            .iter()
            .map(|v| v * 0.052)
            .collect();
        let late = a.shift(&lag, -0.107);
        for (s, tag) in [(-1., "l_"), (1., "r_")] {
            let fore = a.shift(
                &a.col(|i| s * (twist[i] * 1.4 - 0.263 * hip[i]) + 0.10 * hip[i]),
                -0.084,
            );
            rest.edit(&format!("{tag}ua"), |i, v| {
                v + (s * (twist[i] - 0.117 * hip[i]) + 0.087 * hip[i])
            });
            rest.edit(&format!("{tag}fore"), |i, v| v + fore[i]);
            rest.edit(&format!("{tag}out"), |i, v| {
                v - s * (lag[i] * 1.22 - 0.26 * target[i])
            });
            rest.edit(&format!("{tag}spread"), |i, v| {
                v - s * (late[i] * 2.13 - 0.38 * target[i])
            });
        }
        rest.edit("hip_yaw", |i, v| v - twist[i] * 0.46);
        rest.edit("chest_yaw", |i, v| v + twist[i] * 0.85);
    }
    a.sway = rest["weight"].clone();
    a.depth = a.col(|i| rest["depth"][i] - 0.043);
    let n = a.n();
    let zero = || vec![0.; n];
    let h = rocker(&a.p, 0., 0.).0;
    let sign = if stagger == 0. { 0. } else { stagger.signum() };
    let feet = [-1., 1.].map(|s| Foot {
        p: zero(),
        toe: zero(),
        yaw: a.col(|i| a.h[i] + (0.115 * s - 0.026 * sign)),
        pole: vec![0.094 * s + 0.012 * sign; n],
        ank: a
            .r
            .iter()
            .map(|r| turned(r, s * stance * 0.5, h, -0.043 + 0.5 * s * stagger))
            .collect(),
        bend: rest[if s < 0. { "l_knee" } else { "r_knee" }].clone(),
        ..Foot::default()
    });
    a.walkweight.fill(0.);
    a.armlife.fill(0.);
    a.armrest = Some(vec![1.; n]);
    apply_stand(&mut a, rest, &vec![1.; n], vec![1.; n]);
    for i in 0..n {
        a.root[i] = turned(&a.r[i], a.sway[i], 0.903 + a.bias[i], a.depth[i]);
    }
    Ok(solve_stance(a, feet, Support::Quiet))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reject_invalid_stance_and_support_before_solving() {
        for (mode, spec) in [
            ("Idle", json!({"stance":0.1})),
            ("Idle", json!({"hz":60.5})),
            ("Idle", json!({"gaze":[[0,1],[0,2]]})),
            ("Side", json!({"distance":0.4,"count":3})),
            ("Side", json!({"distance":1.2,"count":1})),
            ("Pivot", json!({"angle":15})),
            ("Pivot", json!({"lead":"left"})),
        ] {
            assert!(station(mode, &spec).is_err(), "{mode} {spec}");
        }
    }

    #[test]
    fn a_second_side_step_continues_in_the_same_direction() {
        let rows = station("Side", &json!({"distance":-0.9,"count":2,"hz":30})).unwrap();
        let x = |i: usize| rows[i][0];
        let mid = rows.len() / 2;
        assert!(x(0) > x(mid) && x(mid) > x(rows.len() - 1));
        assert!(x(0) - x(rows.len() - 1) > 0.8);
        assert!(rows
            .iter()
            .all(|r| r.len() == 207 && r.iter().all(|v| v.is_finite())));
    }
}
