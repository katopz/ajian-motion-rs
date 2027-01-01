//! Cadence-conditioned descending arm excursion and elbow motion.
mod predict;
mod rotate;
use super::Clock;
use crate::{
    format::AjianError,
    linalg::{cross, mul_mat, mv, tr, unwrap_axis0, Mat3, Vec3},
    stride::{action::fk, feet::bend_chain, field, pose::ray, refuse, state::Col, vectors::*},
};
use serde_json::{json, Value};
use std::f64::consts::PI;

type Points = [Vec3; 87];
enum Start {
    Flat,
    Platform,
    Turn,
}
pub(super) struct Plan {
    hz: f64,
    ticks: Col,
    dt: f64,
    first: f64,
    run: f64,
    step: f64,
    rise: f64,
    down: bool,
    start: Start,
    heading: f64,
    track: Col,
}
fn median(mut x: Col) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    (x[(x.len() - 1) / 2] + x[x.len() / 2]) * 0.5
}
fn span(mut x: Col) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    let q = |p: f64| {
        let u = p * (x.len() - 1) as f64;
        mix(x[u.floor() as usize], x[u.ceil() as usize], u.fract())
    };
    q(0.95) - q(0.05)
}
fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(PI2) - PI
}
fn pitch(v: Vec3) -> f64 {
    v[2].atan2(-v[1])
}
fn horizontal(v: Vec3) -> f64 {
    (-v[2]).atan2(v[0])
}
fn interval(c: &Clock, start: Start, from: usize, heading: f64, delta: f64, mirror: f64) -> Plan {
    let zero = c.k.partition_point(|&x| x < 0.);
    let i = zero + from;
    let end = zero + c.n;
    let ticks: Col = c.times[i..=end].iter().map(|t| t + delta).collect();
    let dt = median(ticks.windows(2).map(|w| w[1] - w[0]).collect());
    let rise = median(c.y[i..=end].windows(2).map(|w| w[1] - w[0]).collect());
    let mut track = if matches!(start, Start::Turn) {
        vec![]
    } else {
        c.a.heading[c.a.window.clone()].to_vec()
    };
    unwrap_axis0(&mut track);
    for v in &mut track {
        *v = heading + 0.92 * wrap(*v - heading);
    }
    Plan {
        hz: c.a.p.hz,
        ticks,
        dt,
        first: c.foot[i] * mirror,
        run: c.run,
        step: median(c.widths[i + 1..=end].to_vec()),
        rise,
        down: c.y[end] < c.y[i],
        start,
        heading,
        track,
    }
}
pub(super) fn single_plan(c: &Clock) -> Plan {
    interval(c, Start::Flat, 0, 0., 0., 1.)
}
pub(super) fn corner_plan(c: &Clock, _cfg: &Value) -> Plan {
    interval(
        c,
        Start::Platform,
        c.landing,
        *c.head.last().unwrap(),
        0.,
        1.,
    )
}
pub(super) fn turn_plan(_up: &Clock, down: &Clock, cfg: &Value, finish: f64, down_at: f64) -> Plan {
    let mirror = if cfg["turn"] == "left" { -1. } else { 1. };
    interval(
        down,
        Start::Turn,
        field(cfg, "extra", 7.) as usize + 1,
        mirror * PI,
        finish - down_at,
        mirror,
    )
}
pub(super) fn single_cues(c: &Clock) -> Value {
    let p = single_plan(c);
    let end = p.ticks[c.n];
    json!([
        ["进入楼梯", p.ticks[0]],
        [
            if p.down {
                "沿阶向下"
            } else {
                "沿阶向上"
            },
            p.ticks[1]
        ],
        ["末级承重", end],
        ["离梯", (end + p.dt).min(c.a.t[c.a.window.end - 1])]
    ])
}
impl Plan {
    fn gate(&self, t: f64) -> f64 {
        let (a, b, d) = (self.ticks[0], *self.ticks.last().unwrap(), self.dt);
        let (enter, leave) = match self.start {
            Start::Turn => (
                smoother(t, a - 0.022, a + 1.487 * d),
                smoother(t, b + 0.05 * d, b + 3.48 * d),
            ),
            Start::Platform => (
                smoother(t, a - 2.046 * d, a + 0.91 * d),
                smoother(t, b + 0.05 * d, b + 3.48 * d),
            ),
            Start::Flat => (
                smoother(t, a - 1.92 * d, a + 0.924 * d),
                smoother(t, b - 0.016 * d, b + 1.899 * d),
            ),
        };
        enter * (1. - leave)
    }
}
fn excursion(rows: &[Col], t: &[f64], p: &Plan) -> f64 {
    let (pos, _) = fk(rows);
    let f = ry(-p.heading);
    let hand: Vec<_> = pos
        .iter()
        .map(|v| [9, 35].map(|j| mv(&f, sub(v[j], v[1]))[2]))
        .collect();
    let mut parts = vec![];
    for w in p.ticks.windows(3) {
        let i = t.partition_point(|x| *x < w[0]);
        let j = t.partition_point(|x| *x < w[2]);
        if j - i >= 3 {
            parts.push(
                (0..2)
                    .map(|k| span(hand[i..j].iter().map(|x| x[k]).collect()))
                    .sum::<f64>()
                    * 0.5,
            );
        }
    }
    if !parts.is_empty() {
        return median(parts);
    }
    let i = t.partition_point(|x| *x < p.ticks[0]);
    let j = t.partition_point(|x| *x <= *p.ticks.last().unwrap());
    (0..2)
        .map(|k| {
            let v = hand[i..j].iter().map(|x| x[k]);
            v.clone().fold(f64::NEG_INFINITY, f64::max) - v.fold(f64::INFINITY, f64::min)
        })
        .sum::<f64>()
        * 0.5
}
// Only the torso, clavicles, arms and palms change. Preserve quaternion signs.
fn restrict(rows: &mut [Col], world: &World, gate: &[f64]) {
    for (i, (row, w)) in rows.iter_mut().zip(world).enumerate() {
        if gate[i] <= 1e-8 {
            continue;
        }
        for (dst, &j) in row[3..].as_chunks_mut::<4>().0.iter_mut().zip(&body().ids) {
            if !matches!(j,2..=9|32..=35) {
                continue;
            }
            let q = crate::scipy_rot::from_matrix(mul_mat(&tr(&w[body().par[j] as usize]), &w[j]));
            let negative = dst.iter().zip(q).map(|(x, y)| x * y).sum::<f64>() < 0.;
            dst.copy_from_slice(&if negative { q.map(|x| -x) } else { q });
        }
    }
}
pub(super) fn regulate(rows: &mut [Col], p: &Plan, cfg: &Value) -> Result<(), AjianError> {
    let strength = field(cfg, "arm_level", 1.);
    let margin = field(cfg, "allowance", 1.215);
    if !(0.0..=1.).contains(&strength) || !(0.85..=1.69).contains(&margin) {
        return refuse("arm_level or allowance out of range");
    }
    if !p.down || strength == 0. {
        return Ok(());
    }
    let t: Col = (0..rows.len()).map(|i| i as f64 / p.hz).collect();
    let gate: Col = t.iter().map(|&x| p.gate(x)).collect();
    let facing: Vec<_> = (0..rows.len())
        .map(|i| ry(p.track.get(i).copied().unwrap_or(p.heading)))
        .collect();
    let pred = predict::targets(p, &t);
    let motion = excursion(rows, &t, p);
    let freedom = 1. - 0.83 * smoother(p.dt, 0.303, 0.439);
    let severity = (motion - (pred.expected * margin).clamp(0.101, 0.252)) / motion.max(0.078);
    let reduction = freedom * 0.581 * (severity.max(0.) / 0.563).tanh();
    let amount = 1. + strength * ((1. - reduction) - 1.);
    if amount < 0.999 {
        rotate::attenuate(rows, p, &gate, &facing, amount);
    }
    let guide = strength * (freedom * (0.078 + 0.196 * ease(severity, -0.019, 0.49)));
    let g: Col = gate.iter().map(|x| x * guide).collect();
    if g.iter().any(|&x| x >= 0.001) {
        rotate::response(rows, p, &g, &facing, &pred);
    }
    rotate::supple(rows, p, &gate, &t, &pred, 0.81 * strength);
    Ok(())
}
