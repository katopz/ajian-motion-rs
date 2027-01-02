//! Supported flight over a rail. Takeoff and palm contacts come from the
//! vault solver. The two landing feet transfer onto a separate stride clock.
mod guard;
mod load;
mod raise;
mod support;

use super::{
    action::{self, combine_rot, envelope, knot, Stride},
    feet::bend_chain,
    reach::joint_offset,
    signal::{gradient, interp},
    skill_air::{
        flight::{drive, effort},
        hermite, runner, timebase, Jump,
    },
    skill_low::rocker,
    skill_stairs::steps::{environment, platforms},
    skill_vault::{self as vault, Plan},
    skills::Response,
    state::Col,
    vectors::*,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, np_round, Mat3, Vec3},
};
use serde_json::{json, Value};

pub(super) struct Rail {
    pub plan: Plan,
    pub stream: Stride,
    pub lag: f64,
    pub drop: f64,
    pub onset: f64,
    pub landing: f64,
    pub second: f64,
    pub halt: f64,
    pub lead: f64,
    pub steady: f64,
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    solve_rail(cfg, false).map(|(response, _)| response)
}

pub(super) fn solve_with_stop(cfg: &Value) -> Result<(Response, Rail), AjianError> {
    solve_rail(cfg, true)
}

/// The clip together with both stride clocks, for a longer course.
#[cfg(feature = "skills-ways")]
pub(super) fn solve_on_course(cfg: &Value) -> Result<(Response, Rail), AjianError> {
    solve_rail(cfg, false)
}

fn window(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(t, a, b) * (1. - smoother(t, c, d))
}

fn solve_rail(cfg: &Value, stop: bool) -> Result<(Response, Rail), AjianError> {
    let q = serde_json::from_value(cfg.clone()).map_err(|e| AjianError::Message(e.to_string()))?;
    let mut a = vault::schedule(q)?;
    let drop = cfg["drop"].as_f64().unwrap_or_default();
    let power = cfg["drive"].as_f64().unwrap_or(-1.);
    let p = &a.p;
    let jump = Jump {
        speed: p.speed,
        exit_speed: p.exit_speed,
        before: p.before,
        after: p.after,
        arm: p.arm,
        energy: p.energy,
        life: p.life,
        seed: p.seed,
        hz: p.hz,
        approach_keys: p.approach_keys.clone(),
        depart_keys: p.depart_keys.clone(),
        ..Default::default()
    };
    raise::edge(&mut a);
    drive(
        &jump,
        effort(jump.speed, power),
        &a.t,
        a.i,
        a.i,
        &mut a.early,
        0.,
        false,
        0.,
    )?;
    vault::curve_root(&mut a);
    vault::prepare_pose(&mut a);
    raise::pressure(&mut a);
    vault::solve_clearance(&mut a);
    let remaining = raise::ledge(&mut a, &jump, drop);
    let p = &a.p;
    let lag = [0.175, 0.146, 0.128][a.idx]
        + 0.022 * ease(a.catch, 1.83, 4.23)
        + 0.014 * (p.height - 0.833)
        - if p.exchange { 0.012 } else { 0. }
        + 0.008 * (1. - p.energy)
        + 0.005 * p.life * a.rng.standard_normal().tanh();
    let phase = 0.564 - (interp(a.d + lag, &a.t, &a.late.phase) - a.late.phase[a.j]);
    let mut stream = runner(&jump, &a.t, a.j, phase, a.catch, a.travel, true)?;
    let hit = a.j + (p.hz * lag).round_ties_even() as usize;
    let speed = if p.exit_speed == 0. {
        p.speed
    } else {
        p.exit_speed
    };
    drive(
        &jump,
        effort(speed, power),
        &a.t,
        a.j,
        hit,
        &mut stream,
        a.travel,
        true,
        0.,
    )?;
    let onset = a.t[a.i] - a.t[0];
    let landing = a.t[a.j] - a.t[0];
    let mut rail = Rail {
        plan: a,
        stream,
        lag,
        drop,
        onset,
        landing,
        second: landing + lag,
        halt: 0.,
        lead: 0.,
        steady: 0.,
    };
    if stop {
        super::skill_landing::plan_exit(&mut rail, cfg)?;
    }
    let heading = load::response(&mut rail);
    for (p, h) in rail.plan.root.iter_mut().zip(remaining) {
        p[1] += h;
    }
    support::finish(&mut rail, &heading);
    let a = &mut rail.plan;
    for p in &mut a.root {
        p[1] -= drop;
    }
    std::mem::swap(&mut rail.stream, &mut a.late);
    for p in &mut a.late.root {
        p[1] -= drop;
    }
    vault::hands(a);
    let mut rows = vault::end(a, [0.459, 0.649]);
    std::mem::swap(&mut rail.stream, &mut a.late);
    let origin = a.t[0];
    for t in &mut a.t {
        *t -= origin;
    }
    // The running sequence measures the stage before recovery. A planned
    // stop includes the settling motion in the measured floor extent.
    let running = (!stop).then(|| scene(a, drop, &rows));
    load::recover(&mut rows, a, landing);
    guard::guard(&mut rows, &a.t, onset, a.p.hz);
    let props = running.unwrap_or_else(|| scene(a, drop, &rows));
    let events = timeline(&rail);
    Ok((
        Response {
            rows,
            events,
            props,
        },
        rail,
    ))
}

fn timeline(rail: &Rail) -> Value {
    let a = &rail.plan;
    let mut events = Vec::with_capacity(6);
    let mut mark = |name: &str, t: f64| events.push(json!([name, np_round(t, 5)]));
    mark("离地", rail.onset);
    mark(
        ["单手借力", "双手借力", "侧身过墙"][a.idx],
        rail.onset + [0.472, 0.298, 0.389][a.idx] * a.d,
    );
    if a.p.exchange {
        mark("换手", rail.onset + 0.613 * a.d);
    }
    mark("第一脚落地", rail.landing);
    mark("第二脚接跑", rail.second);
    mark(
        if a.p.departure.abs() > 18. {
            "出弯"
        } else {
            "继续跑"
        },
        (rail.landing + 0.898).min(a.t[a.t.len() - 1] - 0.017),
    );
    Value::Array(events)
}

fn scene(a: &Plan, drop: f64, rows: &[Col]) -> Value {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    let mut width = 2.84f64;
    for row in rows {
        low = low.min(row[2] - 1.32);
        high = high.max(row[2] + 1.38);
        width = width.max(2. * row[0].abs() + 1.68);
    }
    let base = vault::court(a.p.height, a.z, a.p.depth, low, high, width);
    if drop == 0. {
        return environment(base);
    }
    let mut deck = platforms(
        &[a.z + 0.5 * a.p.depth],
        &[0., -drop],
        low,
        high,
        width,
        None,
        None,
        true,
    );
    deck.extend_from_slice(&base[base.len() - 4..]);
    environment(deck)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_and_exchanging_hands_have_distinct_support_clocks() {
        for (key, frames, parts, events) in [
            (
                "flight/RailMiddle",
                244,
                34,
                json!([
                    ["离地", 1.51667],
                    ["单手借力", 1.8628],
                    ["第一脚落地", 2.25],
                    ["第二脚接跑", 2.44409],
                    ["出弯", 3.148]
                ]),
            ),
            (
                "flight/RailSwap",
                240,
                42,
                json!([
                    ["离地", 1.45],
                    ["侧身过墙", 1.77417],
                    ["换手", 1.96083],
                    ["第一脚落地", 2.28333],
                    ["第二脚接跑", 2.40748],
                    ["出弯", 3.18133]
                ]),
            ),
        ] {
            let preset = crate::presets::move_preset(key).unwrap();
            let response = solve(&preset["params"]).unwrap();
            assert_eq!(response.rows.len(), frames, "{key}");
            assert_eq!(response.events, events, "{key}");
            assert_eq!(
                response.props["environment"]["parts"]
                    .as_array()
                    .unwrap()
                    .len(),
                parts,
                "{key}"
            );
        }
    }
}
