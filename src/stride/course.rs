//! `movement/stride/course.py`: a continuous clock for pace changes, stops,
//! re-launches and turns. Holds are the time after reaching a pace; the
//! controller adds the ramps.

use super::phase::{begin, check_turn_rate, decode, phase_model};
use super::pose::Solved;
use super::signal::{gradient, integrate, interp, interp3, interpolate, sample, time_noise};
use super::sprint::request;
use super::state::{Channels, Col, Course, Gait, GaitKind, Ramp, State, Stop};
use super::vectors::{ease, mix, smooth, smoother, RAD};
use super::weights::{group, Group};
use super::Detail;
use crate::format::AjianError;

pub fn tables() -> &'static Group {
    group("transition")
}

/// `fetch(arr, knots, value)`: linear between table rows, held at the ends.
fn fetch(table: &[f64], knots: &[f64], value: f64) -> Vec<f64> {
    let w = table.len() / knots.len();
    let below = knots.partition_point(|k| *k < value);
    let i = below.saturating_sub(1).min(knots.len() - 2);
    let c = ((value - knots[i]) / (knots[i + 1] - knots[i])).clamp(0.0, 1.0);
    (0..w)
        .map(|j| mix(table[i * w + j], table[(i + 1) * w + j], c))
        .collect()
}

fn rows(flat: &[f64], width: usize) -> Vec<Vec<f64>> {
    flat.chunks_exact(width).map(<[f64]>::to_vec).collect()
}

/// Rows of a table read at `x` as named columns.
pub fn read_rows(names: &[String], knots: &[f64], table: &[Vec<f64>], x: &[f64]) -> Channels {
    let mut out = Channels::default();
    for (j, name) in names.iter().enumerate() {
        let column: Col = table.iter().map(|r| r[j]).collect();
        out.set(name, sample(knots, &column, x));
    }
    out
}

pub(super) fn ramp(c: &Course, start: f64, stop: f64, t0: f64) -> Ramp {
    let way = if stop > start { 1.0 } else { -1.0 };
    let (lo, hi) = (start.min(stop), start.max(stop));
    let table = tables();
    let half = usize::from(way < 0.0);
    let val = |tag: &str| {
        fetch(
            &fetch(table.arr(tag).row(half), table.vec("speed"), hi),
            table.vec("low"),
            lo,
        )
    };
    let timing = val("timing");
    // Limit extrapolation outside the measured sustained running interval.
    let mid = ease(hi, 1.29, 2.54);
    let rate = 0.65 + 0.35 * ease((hi - lo) / hi, 0.02, 0.59);
    let length = (1.23 - 0.38 * c.sharp) * rate * if way > 0.0 { c.pickup } else { c.brake };
    let dt = mix(0.60, timing[0], mid) * length;
    Ramp {
        way,
        lo,
        hi,
        v0: start,
        v1: stop,
        t1: t0 + 2.0 * dt,
        tc: t0 + dt,
        lag: timing[1],
        dt,
        curve: rows(&val("pulse"), table.text("keys").len()),
        raw: rows(
            &fetch(table.arr("phase").row(half), table.vec("speed"), hi),
            table.text("body").len(),
        ),
        drive: mid,
        ..Ramp::default()
    }
}

/// The timed plan: total seconds and effort nodes in the gait, ramps, stops.
pub fn schedule(p: &Gait) -> Result<(Gait, Vec<Ramp>, Vec<Stop>), AjianError> {
    schedule_levels(p, &[])
}

pub(super) fn schedule_levels(
    p: &Gait,
    power_by_level: &[Option<f64>],
) -> Result<(Gait, Vec<Ramp>, Vec<Stop>), AjianError> {
    let c = p.course.as_ref().expect("a course");
    if c.levels.len() < 2 {
        return Err(AjianError::Message(
            "Provide at least two speed levels".into(),
        ));
    }
    let (mut ramps, mut stops): (Vec<Ramp>, Vec<Stop>) = (vec![], vec![]);
    let mut nodes: Vec<[f64; 2]> = vec![];
    let (mut last, mut now) = (0.0f64, 0.0f64);
    for (i, &[v, dwell]) in c.levels.iter().enumerate() {
        let power = power_by_level
            .get(i)
            .copied()
            .flatten()
            .unwrap_or_else(|| 0.98 * ease(v, 4.20, 5.34));
        if i > 0 {
            if (last - v).abs() <= 0.026 {
                return Err(AjianError::Message(
                    "Combine adjacent levels at the same speed".into(),
                ));
            }
            let event = ramp(c, last, v, now);
            now = event.t1;
            ramps.push(event);
        }
        let arriving = ramps.len().checked_sub(1);
        if v == 0.0 {
            stops.push(Stop {
                before: arriving,
                at: now + dwell * 0.5,
                ..Stop::default()
            });
        }
        if i > 0 && last == 0.0 {
            stops.last_mut().expect("the stop being left").after = arriving;
        }
        if nodes.last().is_none_or(|n| now - n[0] > 0.0001) {
            nodes.push([now, power]);
        }
        if dwell > 0.0001 {
            nodes.push([now + dwell, power]);
        }
        last = v;
        now += dwell;
    }
    let bursts = nodes.iter().any(|n| n[1] > 0.001);
    let timed = Gait {
        seconds: now,
        burst: if bursts { nodes } else { vec![] },
        ..p.clone()
    };
    Ok((timed, ramps, stops))
}

pub(super) fn pace(a: &mut State) -> Result<(), AjianError> {
    let c = a.p.course.clone().expect("a course");
    let table = tables();
    let hz = a.p.hz;
    let mut v = vec![c.levels[0][0]; a.n()];
    for cmd in &mut a.ramps {
        let z = table.vec("time");
        let x: Col = a.t.iter().map(|t| (t - cmd.tc) / cmd.dt).collect();
        let first: Col = cmd.curve.iter().map(|r| r[0]).collect();
        for (v, &x) in v.iter_mut().zip(&x) {
            // Envelope roots and tails are flat for arbitrary sequences.
            let ramp = cmd.drive * interp(x, z, &first)
                + (1.0 - cmd.drive) * ease(cmd.way * x, -0.84, 0.84);
            let ramp = if cmd.way > 0.0 { ramp } else { 1.0 - ramp };
            let full = interp(x, &[-1.0, 1.0], &[0.0, 1.0]);
            let ramp = ramp * ease(full, 0.0, 0.112) + (1.0 - ramp) * ease(full, 0.89, 1.0);
            *v += (cmd.v1 - cmd.v0) * ramp;
        }
        cmd.gate = x
            .iter()
            .map(|&x| ease(x, -1.05, -0.38) * (1.0 - ease(x, 0.36, 1.12)))
            .collect();
        cmd.p = read_rows(table.text("keys"), z, &cmd.curve, &x);
    }
    a.v = smooth(&v, 0.027 * hz).iter().map(|v| v.max(0.0)).collect();
    a.s = integrate(&a.v, &a.t);
    let start = a.s[a.pad];
    a.route_length = a.s[a.window.end - 1] - start;
    let along: Col =
        a.s.iter()
            .map(|s| (s - start) / a.route_length.max(0.001))
            .collect();
    a.heading = interpolate(&along, &c.turns, a.p.heading)
        .iter()
        .map(|h| h * RAD)
        .collect();
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, 0.092 * hz);
    let east = integrate(&a.col(|i| a.v[i] * a.heading[i].sin()), &a.t);
    let north = integrate(&a.col(|i| a.v[i] * a.heading[i].cos()), &a.t);
    let (e0, n0) = (east[a.pad], north[a.pad]);
    a.path = east
        .iter()
        .zip(&north)
        .map(|(e, n)| [e - e0, 0.0, n - n0])
        .collect();
    // Only the public stride recipe limits turn rate. The skill controller
    // also handles short redirects across adjacent stops.
    if !a.p.is_skill() {
        check_turn_rate(a)?;
    }
    for s in &mut a.stops {
        s.pos = interp3(s.at, &a.t, &a.path);
        s.h = interp(s.at, &a.t, &a.heading_slow);
        s.travel = interp(s.at, &a.t, &a.s);
        let gap: Col = a.s.iter().map(|x| (x - s.travel).abs()).collect();
        for event in [s.before, s.after].into_iter().flatten() {
            let event = &mut a.ramps[event];
            // Find the push/brace footprint by remaining travel, not clip time.
            let area = if event.way > 0.0 {
                0.27 + 0.11 * event.drive + 0.048 * ease(event.hi, 3.1, 5.11)
            } else {
                0.242 + 0.071 * event.drive + 0.064 * ease(event.hi, 3.16, 5.17)
            };
            let area = area.min(interp(event.tc, &a.t, &gap) + 0.128);
            let time = interp(s.travel + area * event.way, &a.s, &a.t);
            let timing = event.tc + event.lag;
            event.tm = mix(
                time,
                timing.clamp(time - 0.043, time + 0.043),
                event.drive * 0.63,
            );
            event.stopped = true;
        }
    }
    Ok(())
}

pub(super) fn step_clock(a: &mut State) -> Result<(), AjianError> {
    let hz = a.p.hz;
    let (life, tempo) = (a.p.life, a.p.tempo);
    let n = a.n();
    // Entering and outgoing steps anticipate a faster gait without restarting
    // a cycle or reaching run cadence while stationary.
    let v0 = a.shift(&a.v, -0.19);
    let v1 = a.shift(&a.v, 0.19);
    a.pace_v = a.col(|i| (0.62 * a.v[i] + 0.38 * v0[i].max(v1[i])).max(0.81));
    a.runs = smooth(
        &a.col(|i| ease(0.8 * a.pace_v[i] + 0.2 * v1[i], 1.52, 2.46)),
        0.071 * hz,
    );
    let mut freq = vec![0.0; n];
    for running in [false, true] {
        let m = phase_model(running);
        let (lo, hi) = (m.v[0], m.v[m.v.len() - 1]);
        for i in 0..n {
            let weight = if running { a.runs[i] } else { 1.0 - a.runs[i] };
            freq[i] += weight * m.tempo(a.pace_v[i].clamp(lo, hi));
        }
    }
    if !a.p.burst.is_empty() {
        let effort = request(&a.p, &a.t, &a.v);
        for i in 0..n {
            let goal = interp(
                a.pace_v[i],
                &[2.65, 3.65, 4.5, 5.45, 6.54],
                &[179.0, 193.0, 201.0, 208.0, 218.0],
            );
            freq[i] = mix(freq[i], goal, 0.44 * effort[i]);
        }
    }
    let slow = time_noise(&a.t, &mut a.seed, 0.92, 0.007, 0.0);
    let quick = time_noise(&a.t, &mut a.seed, 1.69, 0.01, 0.0);
    let mut rate = a.col(|i| freq[i] * tempo / 60.0 * (1.0 + life * (slow[i] + quick[i])));
    let nodes: Vec<usize> = a
        .stops
        .iter()
        .flat_map(|s| [s.before, s.after])
        .flatten()
        .collect();
    // A braking support lasts long enough to take weight without slowing the
    // short recovery step after it into a walk.
    for &k in &nodes {
        let ev = &a.ramps[k];
        let target = mix(1.68, 3.05, ev.drive) * tempo;
        for (rate, t) in rate.iter_mut().zip(&a.t) {
            let shift = ev.way * (t - ev.tm);
            let active = ease(shift, -0.64, -0.285) * (1.0 - ease(shift, 0.054, 0.41));
            *rate = mix(*rate, target, active * 0.87);
        }
    }
    let raw = integrate(&smooth(&rate, 0.067 * hz), &a.t);
    a.tau = if nodes.is_empty() {
        raw.iter()
            .map(|x| x - raw[a.pad] + 2.0 * a.p.phase)
            .collect()
    } else {
        let u: Vec<f64> = nodes
            .iter()
            .map(|k| interp(a.ramps[*k].tm, &a.t, &raw))
            .collect();
        let mut tau: Col = raw.iter().map(|x| x - u[0]).collect();
        // A whole number of alternating footsteps between supports.
        for (j, pair) in nodes.windows(2).enumerate() {
            let (left, right) = (&a.ramps[pair[0]], &a.ramps[pair[1]]);
            let delta = u[j + 1] - u[j];
            let mut steps = delta.round_ties_even().max(2.0);
            if left.way < 0.0 {
                steps = steps.max(3.0);
                // Push with the rear foot after the prior braking stride.
                if steps % 2.0 == 0.0 {
                    steps += if delta > steps { 1.0 } else { -1.0 };
                }
            }
            for (tau, t) in tau.iter_mut().zip(&a.t) {
                let inv = (t - left.tm) / (right.tm - left.tm);
                *tau += (steps - delta) * mix(inv.clamp(0.0, 1.0), ease(inv, 0.0, 1.0), 0.812);
            }
        }
        tau
    };
    a.cad = gradient(&a.tau, &a.t).iter().map(|g| g * 60.0).collect();
    if a.cad.iter().copied().fold(f64::INFINITY, f64::min) < 0.05 {
        return Err(AjianError::Message(
            "infeasible sequence of full stops".into(),
        ));
    }
    let lead = if a.p.left_lead { -1.0 } else { 1.0 };
    for &k in &nodes {
        let event = &mut a.ramps[k];
        event.k = interp(event.tm, &a.t, &a.tau).round_ties_even();
        event.s = lead * if event.k % 2.0 != 0.0 { -1.0 } else { 1.0 };
    }
    let c = a.p.course.clone().expect("a course");
    for s in &mut a.stops {
        let before = s.before.map(|k| &a.ramps[k]);
        let after = s.after.map(|k| &a.ramps[k]);
        let landing = before.map_or(0.0, |b| b.drive);
        s.sign = before.map_or_else(|| -after.expect("a stop touches a ramp").s, |b| b.s);
        s.width = c.stance * (1.0 + 0.106 * landing);
        s.bias = if before.is_some() {
            0.063 + 0.092 * landing
        } else {
            0.068
        };
        let (Some(i), Some(j)) = (before, after) else {
            continue;
        };
        // Very short pauses are transfers of support, not separate standing
        // commands. Blend attention through the change of course.
        s.warm = (1.0 - smoother(j.tm - i.tm, 1.0, 1.926)) * i.drive.min(j.drive) * c.readiness;
        s.width += 0.098 * s.warm;
        s.bias += 0.096 * s.warm;
        let heading = |t: f64| interp(t, &a.t, &a.heading);
        s.redirect = (heading(j.tm + 0.077) - heading(i.tm - 0.089)).clamp(-1.98, 1.98);
        let left = heading(i.tm - 0.073);
        let right = left + s.redirect;
        for (slow, &t) in a.heading_slow.iter_mut().zip(&a.t) {
            let z = ease(t, i.tm - 0.132, s.at) * (1.0 - ease(t, s.at, j.tm + 0.153));
            let ang = mix(left, right, smoother(t, i.tm - 0.283, j.tm + 0.143));
            *slow = mix(*slow, ang, 0.795 * s.warm * z);
        }
    }
    let half = if a.p.left_lead { 0.5 } else { 0.0 };
    a.phi = a.tau.iter().map(|x| x * 0.50 + half).collect();
    Ok(())
}

/// `CourseTime(p)`.
pub fn course_time(p: &Gait) -> Result<State, AjianError> {
    let (timed, ramps, stops) = schedule(p)?;
    timeline(timed, ramps, stops)
}

#[cfg(feature = "skills-move")]
pub(super) fn skill_time(p: &Gait, powers: &[Option<f64>]) -> Result<State, AjianError> {
    let (timed, ramps, stops) = schedule_levels(p, powers)?;
    timeline(timed, ramps, stops)
}

pub(super) fn timeline(
    timed: Gait,
    ramps: Vec<Ramp>,
    stops: Vec<Stop>,
) -> Result<State, AjianError> {
    let mut a = begin(timed)?;
    a.ramps = ramps;
    a.stops = stops;
    pace(&mut a)?;
    step_clock(&mut a)?;
    decode(&mut a);
    super::changes::coordinate(&mut a);
    Ok(a)
}

/// `course(profile)`, solved.
pub fn course(p: &Gait, detail: Detail) -> Result<Solved, AjianError> {
    let mut a = course_time(p)?;
    a.detail = detail;
    Ok(super::changes::finish(a))
}

impl Course {
    /// Upstream's `Course(levels, turns, left_lead, seed, sharp)` as a gait.
    pub fn gait(
        levels: Vec<[f64; 2]>,
        turns: Vec<[f64; 2]>,
        left_lead: bool,
        seed: u64,
        sharp: f64,
    ) -> Gait {
        let course = Course {
            levels,
            turns,
            sharp,
            stance: 0.182,
            pickup: 1.0,
            brake: 1.0,
            readiness: 1.0,
        };
        Gait {
            gait: GaitKind::Mix,
            left_lead,
            seed,
            course: Some(course),
            ..Gait::default()
        }
    }
}
