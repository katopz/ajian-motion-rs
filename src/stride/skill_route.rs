//! Distance and pace controllers for the 6.5 movement family. Both finish
//! through the shared stride model, support solver and skeleton.
use super::signal::{gradient, integrate, interp, interp3, interpolate, sample, time_noise};
use super::skill_walk::profile;
use super::state::{walk_event, world, Channels, Col, Course, Foot, Gait, GaitKind, State};
use super::vectors::{
    add, ease, leg, length, limit, mix, mix3, ry, scale, smooth, smooth3, smoother, softplus, sub,
    turned, EX, EZ, RAD,
};
use super::{balance, changes, course, feet, phase, pose, refuse, skill_walk, stand, steering};
use crate::format::AjianError;
use crate::linalg::{dot3, mv, np_sum, Vec3};
use crate::rng::Generator;
use serde_json::{json, Value};
use std::f64::consts::PI;

pub(super) fn route(mode: &str, cfg: &Value) -> Result<Vec<Vec<f64>>, AjianError> {
    match mode {
        "Travel" => Ok(travel(cfg)?.rows()),
        "Course" => Ok(changes::finish(course_state(cfg)?).rows()),
        _ => refuse("Unknown route controller"),
    }
}

pub(super) fn field(
    cfg: &Value,
    key: &str,
    default: f64,
    lo: f64,
    hi: f64,
) -> Result<f64, AjianError> {
    match cfg.get(key) {
        None => Ok(default),
        Some(v) => super::number(v, lo, hi, key),
    }
}

pub(super) fn course_state(cfg: &Value) -> Result<State, AjianError> {
    let (p, powers) = course_plan(cfg)?;
    course::skill_time(&p, &powers)
}

/// The settings of a course, and the effort each level asks for.
pub(super) fn course_plan(cfg: &Value) -> Result<(Gait, Vec<Option<f64>>), AjianError> {
    let mut spec = cfg.clone();
    let Some(obj) = spec.as_object_mut() else {
        return refuse("Expected course parameters");
    };
    obj.entry("version").or_insert(json!("D_multi"));
    obj.entry("gait").or_insert(json!("mix"));
    let mut p = skill_walk::gait(&spec)?;
    let default = json!([[0.0, 0.36], [3.25, 1.45], [0.0, 0.62]]);
    let Some(rows) = cfg.get("levels").unwrap_or(&default).as_array() else {
        return refuse("Expected course levels");
    };
    let mut levels = Vec::with_capacity(rows.len());
    let mut powers = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(values) = row.as_array().filter(|v| matches!(v.len(), 2 | 3)) else {
            return refuse("Expected a speed, duration and optional effort");
        };
        let v = super::number(&values[0], 0.0, 6.6, "Speed")?;
        if v != 0.0 && v <= 0.5 {
            return refuse("Moving course levels require a speed above 0.5");
        }
        let hold = super::number(&values[1], 0.0, 90.0, "Hold")?;
        levels.push([v, hold]);
        powers.push(
            values
                .get(2)
                .map(|v| super::number(v, 0.0, 1.0, "Effort"))
                .transpose()?,
        );
    }
    p.course = Some(Course {
        levels,
        turns: profile(cfg, "turns")?,
        stance: field(cfg, "stance", 0.182, 0.105, 0.32)?,
        sharp: field(cfg, "sharp", 0.5, 0.0, 1.0)?,
        brake: field(cfg, "brake", 1.0, 0.54, 1.55)?,
        pickup: field(cfg, "pickup", 1.0, 0.54, 1.55)?,
        readiness: field(cfg, "readiness", 1.0, 0.0, 1.15)?,
    });
    Ok((p, powers))
}

struct Travel {
    gait: Gait,
    distance: f64,
    pace: Vec<[f64; 2]>,
    bearing: Vec<[f64; 2]>,
    steps: usize,
    wait: f64,
    settle: f64,
    stance: f64,
    stop_bias: f64,
}

impl Travel {
    fn parse(cfg: &Value) -> Result<Self, AjianError> {
        let gait = skill_walk::gait(cfg)?;
        let pace = profile(cfg, "pace_profile")?;
        if (pace.is_empty() && gait.speed <= 0.0) || pace.iter().any(|k| k[1] <= 0.0) {
            return refuse("Travel requires positive pace");
        }
        let steps = match cfg.get("steps") {
            None => 0,
            Some(v) => v
                .as_u64()
                .filter(|&n| n <= 1024)
                .ok_or_else(|| AjianError::Message("Invalid travel step count".into()))?
                as usize,
        };
        Ok(Self {
            gait,
            pace,
            steps,
            distance: field(cfg, "distance", 4.65, 0.28, f64::MAX)?,
            bearing: profile(cfg, "bearing_profile")?,
            wait: field(cfg, "wait", 0.38, 0.0, 90.0)?,
            settle: field(cfg, "settle", 0.77, 0.0, 90.0)?,
            stance: field(cfg, "stance", 0.176, 0.12, 0.31)?,
            stop_bias: field(cfg, "stop_bias", 0.021, f64::MIN, f64::MAX)?,
        })
    }

    fn running(&self, speed: f64) -> f64 {
        match self.gait.gait {
            GaitKind::Walk => 0.0,
            GaitKind::Run | GaitKind::Sprint => 1.0,
            GaitKind::Mix => ease(speed, 1.71, 2.35),
        }
    }

    // Fit the acceleration and braking area independently. The two bounds
    // represent the wider footprints at the ends of a walk.
    fn guide(&self, steps: usize, grain: usize) -> Result<Guide, AjianError> {
        if steps > 1024 {
            return refuse("Travel exceeds the supported duration");
        }
        let k = steps as f64;
        let count = (steps * grain) + 13 * grain / 2;
        let tau: Col = (0..=count)
            .map(|i| -3.0 + i as f64 * (1.0 / grain as f64))
            .collect();
        let along: Col = tau
            .iter()
            .map(|u| ((u + 0.31) / (k + 0.91)).clamp(0.0, 1.0))
            .collect();
        let base = interpolate(&along, &self.pace, self.gait.speed);
        let on = walk_event(false, base[0], &tau);
        let tail: Col = tau.iter().map(|u| u - k).collect();
        let off = walk_event(true, base[count], &tail);
        let noise = time_noise(
            &tau,
            &mut Generator::from_seed(self.gait.seed),
            2.12,
            0.014,
            0.0,
        );
        let walk = phase::phase_model(false);
        let run = phase::phase_model(true);
        let pace: Col = base
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let r = self.running(v);
                let cad = ((1.0 - r) * walk.tempo(walk.clip(v)) + r * run.tempo(run.clip(v)))
                    * self.gait.tempo
                    * (1.0 + noise[i] * self.gait.life);
                let a = (tau[i] + 0.12) / 1.04;
                let b = (tail[i] - 0.52) / 1.12;
                (60.0 / cad)
                    * (1.0
                        + (0.056 + 0.13 * r) * (-a * a).exp()
                        + (0.139 + 0.21 * r) * (-b * b).exp())
            })
            .collect();
        let mut time = integrate(&pace, &tau);
        let origin = interp(-1.53, &tau, &time);
        for t in &mut time {
            *t -= origin;
        }
        let lateral_shift = |start: bool, curve: Col, cap: f64| {
            let range = if start {
                0..=3 * grain
            } else {
                (steps + 3) * grain..=count
            };
            let at = |i: usize, delta: f64| {
                interp(tau[i] + if start { -delta } else { delta }, &tau, &curve)
            };
            let (mut lo, mut hi) = (0.0, 1.35);
            for _ in 0..11 {
                let d = 0.5 * (lo + hi);
                let v = |i: usize| base[i] * at(i, d);
                let area: f64 = range
                    .clone()
                    .skip(1)
                    .map(|i| (time[i] - time[i - 1]) * (v(i) + v(i - 1)) * 0.5)
                    .sum();
                if area > cap {
                    lo = d;
                } else {
                    hi = d;
                }
            }
            (0..=count).map(|i| at(i, hi)).collect::<Col>()
        };
        let start = lateral_shift(
            true,
            tau.iter()
                .enumerate()
                .map(|(i, &u)| mix(on["v"][i], ease(u, -1.33, 0.64), 0.19))
                .collect(),
            0.286 + 0.033 * self.running(base[0]),
        );
        let end = lateral_shift(
            false,
            tail.iter()
                .enumerate()
                .map(|(i, &u)| mix(off["v"][i], 1.0 - ease(u, -0.70, 1.32), 0.16))
                .collect(),
            0.294 + 0.069 * self.running(base[count]),
        );
        let speed: Col = (0..=count).map(|i| base[i] * start[i] * end[i]).collect();
        // `np.trapz`, with numpy's order of summation.
        let parts: Col = (1..=count)
            .map(|i| (time[i] - time[i - 1]) * (speed[i] + speed[i - 1]) / 2.0)
            .collect();
        let total = np_sum(&parts);
        if !total.is_finite() || total <= 0.0 {
            return refuse("No travel distance at this pace");
        }
        Ok(Guide {
            k,
            tau,
            time,
            base,
            speed,
            total,
        })
    }

    fn plan(&self) -> Result<Guide, AjianError> {
        if self.steps != 0 {
            return self.guide(self.steps - 1, 60);
        }
        let mut guess = 5;
        for _ in 0..3 {
            let expected = self.guide(guess, 32)?.total;
            guess =
                (((guess + 1) as f64 * self.distance / expected) - 1.0).round_ties_even() as usize;
        }
        let mut best = self.guide(guess.saturating_sub(1), 60)?;
        let cost = |g: &Guide| (g.total / self.distance).ln().abs();
        for n in guess.max(1)..=guess + 1 {
            let trial = self.guide(n, 60)?;
            if cost(&trial) < cost(&best) {
                best = trial;
            }
        }
        Ok(best)
    }
}

struct Guide {
    k: f64,
    tau: Col,
    time: Col,
    base: Col,
    speed: Col,
    total: f64,
}

pub(super) struct Ends {
    pub(super) k: f64,
    pub(super) first: f64,
    pub(super) last: f64,
    pub(super) on: Channels,
    pub(super) off: Channels,
}

fn extend(t: f64, x: &[f64], y: &[f64]) -> f64 {
    let last = x.len() - 1;
    let (end, i) = if t < x[0] {
        (0, 0)
    } else if t > x[last] {
        (last, last - 1)
    } else {
        return interp(t, x, y);
    };
    y[end] + (t - x[end]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i])
}

pub(super) fn travel(cfg: &Value) -> Result<pose::Solved, AjianError> {
    Ok(journey(cfg)?.solved)
}

/// `travel(cfg, True)`: the solved walk with its feet and its two ends.
pub(super) struct Journey {
    pub(super) solved: pose::Solved,
    #[cfg_attr(not(feature = "skills-obstacle"), allow(dead_code))]
    pub(super) feet: [Foot; 2],
    /// The number of full steps.
    #[cfg_attr(not(feature = "skills-obstacle"), allow(dead_code))]
    pub(super) steps: f64,
}

pub(super) fn journey(cfg: &Value) -> Result<Journey, AjianError> {
    let p = Travel::parse(cfg)?;
    let mut g = p.plan()?;
    let scale = p.distance / g.total.max(0.01);
    let stretch = scale.powf(0.54).clamp(0.919, 1.097);
    for t in &mut g.time {
        *t *= stretch;
    }
    for v in &mut g.speed {
        *v = *v * scale / stretch;
    }
    let seconds = p.wait + interp(g.k + 1.96, &g.tau, &g.time) + p.settle;
    for t in &mut g.time {
        *t += p.wait;
    }
    let mut a = phase::begin(Gait {
        seconds,
        ..p.gait.clone()
    })?;
    a.tau = a.col(|i| extend(a.t[i], &g.time, &g.tau));
    a.v = sample(&g.time, &g.speed, &a.t);
    let total = integrate(&a.v, &a.t)[a.n() - 1];
    if !total.is_finite() || total <= 0.0 {
        return refuse("Invalid travel duration");
    }
    for v in &mut a.v {
        *v = *v * p.distance / total;
    }
    a.s = integrate(&a.v, &a.t);
    a.pace_v = sample(&g.time, &g.base, &a.t);
    a.heading = interpolate(&a.col(|i| a.s[i] / p.distance), &p.bearing, a.p.heading);
    for h in &mut a.heading {
        *h *= RAD;
    }
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, 0.092 * a.p.hz);
    let x = integrate(&a.col(|i| a.v[i] * a.heading[i].sin()), &a.t);
    let z = integrate(&a.col(|i| a.v[i] * a.heading[i].cos()), &a.t);
    a.path = x.into_iter().zip(z).map(|(x, z)| [x, 0.0, z]).collect();
    let first = if a.p.left_lead { -1.0 } else { 1.0 };
    let ends = Ends {
        k: g.k,
        first,
        last: if g.k % 2.0 == 0.0 { first } else { -first },
        on: walk_event(false, a.pace_v[0], &a.tau),
        off: walk_event(true, a.pace_v[a.n() - 1], &a.col(|i| a.tau[i] - g.k)),
    };
    a.runs = a.col(|i| p.running(a.pace_v[i]));
    a.cad = gradient(&a.tau, &a.t)
        .into_iter()
        .map(|d| d * 60.0)
        .collect();
    a.phi = a.col(|i| a.tau[i] * 0.5 + if a.p.left_lead { 0.5 } else { 0.0 });
    phase::decode(&mut a);
    prepare(&mut a, &p, &ends);
    let mut swings = [-1.0, 1.0].map(|s| swing(&a, &ends, s, p.stance));
    separate(&a, &mut swings);
    let mut feet = swings.map(|s| s.foot);
    let hip = feet::straight_hip(&a);
    let mut r = world(a.n());
    for (r, hip) in r.iter_mut().zip(&hip) {
        r[1] = *hip;
    }
    feet::vertical(&mut a, &feet, &hip);
    balance::joint_solve(&mut a, &mut feet, &hip);
    feet::solve_legs(&a, &feet, &mut r);
    pose::torso(&mut a, &mut r);
    pose::travel_arms(&mut a, &mut r, &ends);
    Ok(Journey {
        solved: pose::Solved { a, r },
        feet,
        steps: ends.k,
    })
}

fn prepare(a: &mut State, p: &Travel, e: &Ends) {
    let (s, end) = (e.first, e.last);
    a.walkweight =
        a.col(|i| ease(a.tau[i], -1.30, 0.76) * (1.0 - ease(a.tau[i] - e.k, -0.115, 1.46)));
    a.armlife = a.col(|i| ease(a.tau[i], -0.89, 1.32) * (1.0 - ease(a.tau[i] - e.k, 0.075, 1.75)));
    for r in &mut a.ratio {
        *r = limit(*r, 0.84, 1.087, 0.012);
    }
    steering::learned_turn(a);
    let side = a.col(|i| mix(s, end, ease(a.tau[i], -0.56, e.k + 0.31)));
    let top = a.col(|i| {
        smoother(a.tau[i] - e.k, -0.61, 0.18) * (1.0 - smoother(a.tau[i] - e.k, 0.48, 1.65))
    });
    for i in 0..a.n() {
        let (t, u, d) = (a.t[i], a.tau[i], a.tau[i] - e.k);
        let (w, idle) = (a.walkweight[i], 1.0 - a.walkweight[i]);
        let sway = (0.011 * (1.58 * t + 0.26).sin() + 0.0029 * (2.52 * t - 0.9).sin()) * a.p.life;
        let sw = mix(
            s * p.stop_bias * 0.57 + sway,
            s * e.on["sway"][i] * 0.75,
            smoother(u, -1.87, -0.72),
        );
        let sw = mix(sw, a.sway[i], smoother(u, -0.21, 0.74));
        let sw = mix(sw, end * e.off["sway"][i] * 0.72, smoother(d, -0.52, 0.22));
        let sw = mix(sw, -end * p.stop_bias + sway * 0.65, smoother(d, 1.0, 2.13));
        a.sway[i] = sw;
        let hard = ease(u, -0.66, 0.47) * (1.0 - ease(d, -0.31, 0.96));
        a.depth[i] = a.depth[i] * hard + 0.002 * idle * (1.92 * t).sin();
        a.root[i] = add(a.path[i], turned(&a.r[i], sw, 0.0, a.depth[i]));
        a.vertical[i] *= w;
        let b = smoother(u, -1.48, -0.65) * (1.0 - smoother(u, -0.08, 0.84));
        let f = top[i];
        a.extra_lean[i] += b * (2.9 * RAD + e.on["pitch"][i] * 0.71)
            + f * (-1.2 * RAD + e.off["pitch"][i] * 0.42)
            + 2.64 * RAD * smoother(u, -0.24, 0.35) * (1.0 - smoother(u, 0.50, 1.84));
        a.pose_lead[i] += e.on["chest"][i] * s * b * 0.31 + end * f * e.off["chest"][i] * 0.31;
        a.gaze_lead[i] += RAD * (1.74 * s * b - 2.3 * end * f);
        a.extra_side[i] -= sw * 1.07 * idle;
        a.bias[i] += 0.0016 * idle * (1.85 * t).sin();
        a.eyes[i] += RAD * (1.31 * b + 0.9 * f);
    }
    let w = &a.walkweight;
    let yaw = a.col(|i| side[i] * 0.041 + (1.83 * a.t[i]).sin() * 0.013);
    a.y.edit("hip_yaw", |i, v| {
        w[i] * v + (1.0 - w[i]) * yaw[i] - 0.034 * side[i] * top[i]
    });
    a.y.edit("chest_yaw", |i, v| {
        w[i] * v + (1.0 - w[i]) * (yaw[i] * 0.54 + 0.026 * (1.22 * a.t[i] + 0.62).sin())
            - 0.032 * end * (-((a.tau[i] - e.k - 0.59) / 0.34).powi(2)).exp()
    });
    a.y.edit("hip_roll", |i, v| {
        w[i] * v + (1.0 - w[i]) * a.sway[i] * 1.29
    });
    a.y.edit("chest_roll", |i, v| {
        w[i] * v - (1.0 - w[i]) * a.sway[i] * 0.76
    });
    for name in ["side_bend", "neckx"] {
        a.y.edit(name, |i, v| w[i] * v);
    }
    a.y.edit("pitch", |i, v| {
        mix(-0.024 + 0.009 * (1.68 * a.t[i]).sin(), v, w[i])
    });
    let quiet =
        a.col(|i| 1.0 - smoother(a.tau[i], -1.85, -0.48) + smoother(a.tau[i] - e.k, 0.93, 2.29));
    let offset = a.col(|i| {
        mix(
            -0.046 * s,
            0.114 * end,
            smoother(a.tau[i], 0.22, e.k + 0.56),
        )
    });
    let weight = a.col(|i| {
        mix(
            0.031 * s,
            -0.034 * end,
            smoother(a.tau[i], 0.22, e.k + 0.56),
        )
    });
    let signal = stand::stance_signal(&a.t, a.p.seed, p.stance, &offset, &weight, a.p.life * 0.84);
    for (i, &q) in quiet.iter().enumerate() {
        let old = a.sway[i];
        a.sway[i] = mix(old, signal["weight"][i], q);
        a.root[i] = add(
            a.root[i],
            turned(
                &a.r[i],
                a.sway[i] - old,
                0.0,
                (signal["depth"][i] - 0.040) * q,
            ),
        );
    }
    let look =
        a.col(|i| 1.0 - smoother(a.tau[i], -2.1, -0.98) + smoother(a.tau[i] - e.k, 0.5, 1.92));
    a.armrest =
        Some(a.col(|i| {
            1.0 - smoother(a.tau[i], -1.33, -0.16) + smoother(a.tau[i] - e.k, 0.62, 1.69)
        }));
    stand::apply_stand(a, signal, &quiet, look);
}

pub(super) struct Swing {
    pub(super) foot: Foot,
    pub(super) progress: Col,
    pub(super) step: Col,
}

// Table entry zero is the starting stance, the last is the settled stance.
fn footprints(a: &State, e: &Ends, s: f64, stance: f64) -> Vec<(Vec3, f64)> {
    let ax = a.side(s, "ax");
    let az = a.side(s, "az");
    let roll = a.side(s, "footy");
    let x = a.col(|i| ax[i] * leg() * s + a.sway[i]);
    let z = a.col(|i| az[i] * leg() * a.ratio[i] + a.depth[i]);
    let mut table = Vec::with_capacity(e.k as usize + 2);
    let start = turned(
        &ry(a.h[0]),
        stance * 0.5 * s,
        0.0,
        -0.039 - 0.023 * e.first * s,
    );
    table.push((add(a.path[0], start), a.h[0] + s * 0.129 + e.first * 0.037));
    for k in 0..e.k as usize {
        let moment = k as f64 + 0.365;
        let at = |y: &Col| interp(moment, &a.tau, y);
        let base = interp3(moment, &a.tau, &a.path);
        let width = limit(s * at(&x), 0.037, 0.067, 0.008) * a.p.stride_width
            + (0.012 * at(&a.heading_speed).abs()).min(0.023);
        let h = at(&a.h);
        let lateral = s * width - a.outside.as_ref().map_or(0.0, at);
        let pos = add(
            base,
            turned(&ry(h), lateral, 0.0, limit(at(&z), -0.087, 0.124, 0.015)),
        );
        table.push((pos, h + limit(at(roll), -0.02, 0.19, 0.015) * s * 0.79));
    }
    let i = a.n() - 1;
    let end = turned(
        &ry(a.h[i]),
        stance * 0.50 * s,
        0.0,
        -0.043 + 0.057 * e.last * s,
    );
    table.push((add(a.path[i], end), a.h[i] + s * 0.116 - 0.052 * e.last));
    table
}

fn swing(a: &State, e: &Ends, s: f64, stance: f64) -> Swing {
    let mut f = feet::foot_plan(a, s);
    let (lead, finish) = (s == e.first, s == e.last);
    let offset = if lead { 0.0 } else { 1.0 };
    let step = a.col(|i| 2.0 * ((a.tau[i] - offset) * 0.5 - 0.18).floor() + offset);
    let table = footprints(a, e, s, stance);
    let anchor = |k: f64| table[((k + 1.0) as usize).min(table.len() - 1)];
    let (on, off) = (&e.on, &e.off);
    let first = a.col(|i| {
        1.0 - ease(
            a.tau[i],
            if lead { 0.02 } else { -0.30 },
            if lead { 0.30 } else { 0.31 },
        )
    });
    let last = a.col(|i| {
        if finish {
            ease(a.tau[i] - e.k, -0.26, 0.066)
        } else {
            ease(a.tau[i] - e.k, -0.12, 0.19)
        }
    });
    let az = a.side(s, "az");
    let depth = &a.y["depth"];
    let mut local = Vec::with_capacity(a.n());
    let mut rocker = Vec::with_capacity(a.n());
    for i in 0..a.n() {
        let (u, d) = (a.tau[i], a.tau[i] - e.k);
        let p0 = if lead {
            on["rtoe"][i] * smoother(u, -1.14, -0.78) * (1.0 - ease(u, 0.0, 0.22))
        } else {
            on["ltoe"][i] * smoother(u, -0.50, 0.11)
        };
        let p1 = if finish {
            off["rtoe"][i] * (1.0 - ease(d, -0.09, 0.15))
        } else {
            off["ltoe"][i] * (1.0 - ease(d, 0.54, 1.01))
        };
        f.p[i] = mix(mix(f.p[i], p0, first[i]), p1, last[i]);
        f.toe[i] = mix(
            mix(f.toe[i], p0 * if lead { 0.42 } else { 0.09 }, first[i]),
            p1 * if finish { 1.0 } else { 0.42 },
            last[i],
        );
        let shoe = feet::rocker(&a.p, f.p[i], f.toe[i]);
        rocker.push(shoe);
        let distance = a.pace_v[i] * 120.0 / a.cad[i].max(55.0);
        local.push((az[i] * leg() * a.ratio[i] + depth[i] * leg() - shoe.1) / distance);
    }
    let rest = &a.rest_signal.as_ref().expect("prepared stance")
        [if s > 0.0 { "r_knee" } else { "l_knee" }];
    let mut progress = Vec::with_capacity(a.n());
    for i in 0..a.n() {
        let (u, d, r, k) = (a.tau[i], a.tau[i] - e.k, a.runs[i], step[i]);
        let (p0, h0) = anchor(k);
        let (p1, h1) = anchor(k + 2.0);
        let w = (u - k) * 0.5;
        let advance = (w - 0.1825 + local[i] - interp(k + 0.365, &a.tau, &local)).clamp(0.0, 1.0);
        let free = ease(w, 0.515 - 0.189 * r, 0.65 - 0.167 * r);
        let arrive = ease(w, 0.915 + 0.044 * r, 1.012 + 0.094 * r);
        let mut g = advance * free * (1.0 - arrive) + arrive;
        if lead && k == -2.0 {
            g = on["progress"][i];
        }
        if !finish && k == e.k - 1.0 {
            g = off["progress"][i];
        }
        let active = k >= -2.0 && k < e.k;
        let depart = active && k < 0.0;
        let land = active && k + 2.0 >= e.k;
        if !active {
            g = 0.0;
        }
        if depart {
            g *= ease(g, 0.003, 0.116);
        }
        if land {
            g = mix(
                g,
                1.0,
                if finish {
                    ease(d, -0.19, 0.027 + 0.017 * r)
                } else {
                    ease(d, 0.64, 0.987)
                },
            );
        }
        progress.push(g);
        let lift0 = if lead {
            on["flight"][i]
        } else {
            (on["lift_l"][i] - 0.006).max(0.0) * ease(u, -0.06, 0.28)
        };
        let lift1 = if finish {
            (off["lift_r"][i] - 0.005).max(0.0) * (1.0 - ease(d, -0.12, 0.02))
        } else {
            off["flight"][i]
        };
        let mut lift = mix(mix(f.lift[i], lift0, first[i]), lift1, last[i]);
        let dist = length(sub(p1, p0));
        let margin = g * (1.0 - g) * dist;
        if depart || land {
            let low = 0.022 * ease(margin, 0.0, 0.068);
            lift += 0.0019 * softplus((low - lift) / 0.0019) * ease(margin, 0.0, 0.018);
        }
        let flex = 4.0 * g * (1.0 - g);
        let dir = mix(h0, h1, ease(g, 0.0, 1.0));
        let arc = dist / 5.0 * (h1 - h0).clamp(-1.33, 1.33).sin() * flex;
        let mid = mix3(p0, p1, g);
        let yaw = dir + flex * s * 0.052;
        let (floor, roll) = rocker[i];
        let goal = add(mid, turned(&ry(dir), s * 0.022 * flex - arc, 0.0, 0.0));
        f.ank[i] = add(goal, turned(&ry(yaw), 0.0, 0.0, roll));
        f.ank[i][1] = floor + lift;
        f.yaw[i] = yaw;
        f.lift[i] = lift;
        f.lock[i] = 1.0 - ease(flex, 0.012, 0.19);
        f.anchor[i] = mid;
        f.pole[i] = s * limit(f.pole[i] * s, -0.24, 0.32, 0.015) * a.walkweight[i]
            + 0.078 * s * (1.0 - a.walkweight[i]);
        let idle =
            0.217 + 0.042 * (-s) * a.sway[i] / 0.045 + 0.011 * (a.t[i] * 1.29 + 0.45 * s).cos();
        let k0 = if lead {
            mix(idle, on["rknee"][i], smoother(u, -1.31, -0.71))
        } else {
            mix(idle, on["lknee"][i], smoother(u, -1.16, -0.32))
        };
        let k1 = mix(
            off[if finish { "rknee" } else { "lknee" }][i],
            idle,
            smoother(d, 0.59, 1.46),
        );
        let bend = limit(
            mix(mix(f.bend[i], k0, first[i]), k1, last[i]),
            0.109,
            2.5,
            0.015,
        );
        f.bend[i] = mix(
            bend,
            rest[i],
            1.0 - smoother(u, -1.76, -0.84) + smoother(d, 1.01, 1.90),
        );
    }
    f.ank = smooth3(&f.ank, 0.014 * a.p.hz);
    Swing {
        foot: f,
        step,
        progress,
    }
}

// Apply a single clearance amplitude per swing, leaving planted feet alone.
pub(super) fn separate(a: &State, feet: &mut [Swing; 2]) {
    for _ in 0..2 {
        let delta = |i| sub(feet[1].foot.ank[i], feet[0].foot.ank[i]);
        let z = a.col(|i| dot3(delta(i), mv(&a.r[i], EZ)));
        let need = a.col(|i| {
            let x = dot3(delta(i), mv(&a.r[i], EX));
            let target = (0.104 + 0.007 * a.runs[i]) * (-(z[i] / 0.262).powi(4)).exp();
            0.005 * softplus((target - x) / 0.005) * (-(z[i] / 0.378).powi(4)).exp()
        });
        if need[a.window.clone()].iter().all(|&n| n < 0.004) {
            break;
        }
        for (s, f) in [-1.0, 1.0].into_iter().zip(feet.iter_mut()) {
            let mut correction = a.col(|i| (PI * f.progress[i]).sin().powi(2));
            let mut first = 0;
            for block in f.step.chunk_by(|x, y| x == y) {
                let last = first + block.len();
                let mut mag = 0.0_f64;
                if correction[first..last].iter().any(|&v| v > 0.18) {
                    for i in first..last {
                        if z[i].abs() < 0.215 && correction[i] > 0.17 {
                            mag = mag.max(need[i] / correction[i].max(0.5));
                        }
                    }
                }
                for v in &mut correction[first..last] {
                    *v *= mag.min(0.148);
                }
                first = last;
            }
            for (i, d) in smooth(&correction, 0.032 * a.p.hz).into_iter().enumerate() {
                f.foot.ank[i] = add(f.foot.ank[i], scale(mv(&a.r[i], EX), s * d));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_travel_profiles_fail_before_sampling() {
        for spec in [
            json!({"pace_profile":[[0,1.1],[1,0.0]]}),
            json!({"bearing_profile":[[0.2,10],[0.2,20]]}),
            json!({"steps":-1}),
            json!({"distance":0.1}),
        ] {
            assert!(Travel::parse(&spec).is_err(), "{spec}");
        }
    }

    #[test]
    fn course_requires_distinct_levels_and_bounded_effort() {
        for levels in [
            json!([[0, 1], [0, 1]]),
            json!([[0, 1], [2.2, 0.3, 1.1]]),
            json!([[0, 1], [0.5, 1]]),
        ] {
            assert!(course_state(&json!({"levels":levels})).is_err(), "{levels}");
        }
    }
}
