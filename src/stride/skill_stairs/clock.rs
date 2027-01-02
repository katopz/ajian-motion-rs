//! Alternating support contacts and the continuous clock of a stair flight.
use super::super::{
    phase, refuse,
    signal::{gradient, gradient_step, integrate, sample},
    skill_route::field,
    skill_walk,
    state::{Col, Gait, GaitKind, State},
    steering,
    vectors::{add, ease, limit, mix, ry, smooth, smoother, turned, RAD},
};
use super::model;
use crate::{
    format::AjianError,
    linalg::Vec3,
    rng::Generator,
    scipy_interp::{cubic_spline_not_a_knot, Pchip},
};
use serde_json::{json, Value};

#[cfg(feature = "skills-steps")]
pub(super) mod schedule;

pub(super) struct Clock {
    #[cfg(feature = "skills-steps")]
    pub(super) times: Col,
    #[cfg(feature = "skills-steps")]
    pub(super) widths: Col,
    #[cfg(feature = "skills-steps")]
    pub(super) center: Vec<Vec3>,
    #[cfg(feature = "skills-steps")]
    pub(super) y: Col,
    #[cfg(feature = "skills-steps")]
    pub(super) head: Col,
    #[cfg(feature = "skills-steps")]
    pub(super) top: usize,
    #[cfg(feature = "skills-steps")]
    pub(super) landing: usize,

    pub(super) a: State,
    pub(super) k: Col,
    pub(super) n: usize,
    pub(super) foot: Col,
    pub(super) anchor: Vec<Vec3>,
    pub(super) roll: Col,
    pub(super) at_time: Col,
    pub(super) direction: Col,
    pub(super) ds: Col,
    pub(super) rs: Col,
    pub(super) run: f64,
    pub(super) phase: Vec<Vec<f64>>,
    pub(super) pass: Col,
    pub(super) stair: Col,
    pub(super) surround: Col,
    pub(super) yhop: Col,
    pub(super) levels: Col,
    pub(super) tread: f64,
    pub(super) sign: f64,
}

struct Flight {
    gait: Gait,
    count: usize,
    before: usize,
    after: usize,
    skip: usize,
    turn: f64,
    tread: f64,
    sport: f64,
    period: f64,
    response: f64,
    levels: Col,
    median: f64,
}

impl Flight {
    fn parse(cfg: &Value) -> Result<Self, AjianError> {
        let mut spec = cfg.clone();
        let Some(obj) = spec.as_object_mut() else {
            return refuse("Expected stair parameters");
        };
        obj.entry("speed").or_insert(json!(1.154));
        obj.entry("version").or_insert(json!("D_multi"));
        obj.entry("left_lead").or_insert(json!(true));
        let gait = skill_walk::gait(&spec)?;
        let valid = match gait.gait {
            GaitKind::Walk => (0.688..=1.59).contains(&gait.speed),
            GaitKind::Run => (1.74..=3.15).contains(&gait.speed),
            _ => false,
        };
        if !valid || !gait.angles.is_empty() || !gait.burst.is_empty() {
            return refuse("Invalid stair gait or speed");
        }
        let integer = |key, default, min, max| {
            let v = field(cfg, key, default, min, max)?;
            if v.fract() != 0.0 {
                return refuse(format!("Expected an integer in {key}"));
            }
            Ok(v as usize)
        };
        let count = integer("count", 9.0, 1.0, 36.0)?;
        let skip = integer("skip", 1.0, 1.0, 2.0)?;
        let before = integer("before", 4.0, 1.0, 444.0)?;
        let after = integer("after", 6.0, 2.0, 444.0)?;
        let tread = field(
            cfg,
            "tread",
            0.31,
            0.249,
            if skip == 1 { 0.463 } else { 0.341 },
        )?;
        let turn = field(cfg, "turn", 0.0, -99.0, 99.0)? * RAD;
        let sport = field(cfg, "assertive", 0.71, 0.0, 1.0)?;
        let period = field(cfg, "period", 0.0, 0.0, 0.86)?;
        if period != 0.0 && period < 0.224 {
            return refuse("Stair period below 0.224");
        }
        let response = field(cfg, "response", 1.0, 0.0, 1.0)?;
        field(cfg, "emphasis", 1.0, 0.0, 1.3)?;
        field(cfg, "unload", 1.0, 0.0, 1.23)?;
        let mut heights = match cfg.get("elevation") {
            None => vec![],
            Some(Value::Array(v)) if v.len() == count || v.is_empty() => v
                .iter()
                .map(|x| super::super::number(x, -0.232, 0.232, "elevation"))
                .collect::<Result<Col, _>>()?,
            _ => return refuse("Expected one elevation per tread"),
        };
        if heights.is_empty() {
            heights.resize(count, field(cfg, "rise", 0.176, -0.232, 0.232)?);
        }
        if heights.iter().any(|h| {
            h.abs() <= 0.065 || (skip > 1 && h.abs() > 0.194) || h.signum() != heights[0].signum()
        }) {
            return refuse("Invalid or inconsistent stair rise");
        }
        let mut levels = Vec::with_capacity(count + 1);
        levels.push(0.0);
        for (i, h) in heights.iter().enumerate() {
            levels.push(levels[i] + h);
        }
        heights.sort_by(f64::total_cmp);
        let median = (heights[(count - 1) / 2] + heights[count / 2]) * 0.5;
        Ok(Self {
            gait,
            count,
            before,
            after,
            skip,
            turn,
            tread,
            sport,
            period,
            response,
            levels,
            median,
        })
    }
}

struct Schedule {
    k: Col,
    n: usize,
    foot: Col,
    anchor: Vec<Vec3>,
    roll: Col,
    at_time: Col,
    direction: Col,
    ds: Col,
    rs: Col,
    run: f64,
    phase: Vec<Col>,
    amount: Col,
    y: Col,
    center: Vec<Vec3>,
    h: Col,
    times: Col,
    #[cfg(feature = "skills-steps")]
    widths: Col,
    #[cfg(feature = "skills-steps")]
    landing: usize,
}

pub(super) fn clock(cfg: &Value) -> Result<Clock, AjianError> {
    let f = Flight::parse(cfg)?;
    let g = base(&f)?;
    decode(f, g, false)
}

#[cfg(feature = "skills-steps")]
pub(super) fn flight(path: &Value, cfg: &Value, corner: bool) -> Result<Clock, AjianError> {
    let f = Flight::parse(path)?;
    let mut g = base(&f)?;
    g.adjust(&f, cfg, corner)?;
    decode(f, g, !corner)
}

fn base(f: &Flight) -> Result<Schedule, AjianError> {
    let mut rng = Generator::from_seed(
        f.gait
            .seed
            .checked_add(6729)
            .ok_or_else(|| AjianError::Message("Invalid stair seed".into()))?,
    );
    let run = if f.gait.gait == GaitKind::Run {
        1.0
    } else {
        0.0
    };
    let n = f.count.div_ceil(f.skip);
    let end = n as f64;
    let first = f.before + 19;
    let size = first + n + f.after + 20;
    let k: Col = (0..size).map(|i| i as f64 - first as f64).collect();
    let foot: Col = k
        .iter()
        .map(|&u| {
            if (u % 2.0 == 0.0) == f.gait.left_lead {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    let index: Vec<_> = k
        .iter()
        .map(|&u| (u as usize * f.skip).min(f.count))
        .collect();
    let y: Col = index.iter().map(|&j| f.levels[j]).collect();
    let gait = phase::phase_model(run > 0.0);
    let duration = 60.0 / gait.tempo(gait.clip(f.gait.speed));
    let pace = f.gait.speed * duration;
    let full = f.tread * f.skip as f64;
    let turns = 2.35 + 1.71 * f.turn.abs() + run * 0.95;
    let h: Col = k
        .iter()
        .map(|&u| f.turn * smoother(u, end - 0.84, end + turns - 0.63))
        .collect();
    let dh = gradient_step(&h, 1.0);
    let turning: Col = dh.iter().map(|d| ease(d.abs(), 0.075, 0.43)).collect();
    let mut amount = Vec::with_capacity(size);
    let mut widths = Vec::with_capacity(size);
    let mut center = Vec::with_capacity(size);
    let mut height = Vec::with_capacity(size);
    let mut direction = Vec::with_capacity(size);
    let (mut x, mut z) = (0.0, 0.0);
    for (i, &u) in k.iter().enumerate() {
        let track = f.turn * smoother(u, end + 0.02, end + turns + 0.06);
        let alpha = ease(u, -2.44, 0.83) * (1.0 - ease(u, end, end + 2.76));
        let mut width = mix(
            pace * (1.0 - turning[i] * (0.215 + 0.116 * run)),
            full,
            alpha,
        );
        if u >= 1.0 && u <= end {
            width = (index[i] - index[i - 1]) as f64 * f.tread;
        }
        if i == first {
            width = width.min(full + 0.137 + 0.121 * run);
        }
        widths.push(width);
        x += track.sin() * width;
        z += track.cos() * width;
        center.push([x, 0.0, z]);
        let step = y[i] - y[i.saturating_sub(1)];
        height.push(step);
        direction.push((step.abs() / 0.051).min(1.0));
        amount.push(ease(u, -1.65, 0.774) * (1.0 - ease(u, end - 0.67, end + 1.74)));
    }
    let origin = center[first];
    for pos in &mut center {
        pos[0] -= origin[0];
        pos[2] -= origin[2];
        pos[2] += -0.5 * f.tread - 0.055;
    }
    let noise = smooth(&rng.normals(size), 0.86);
    let mut ds = Vec::with_capacity(size);
    let mut rs = Vec::with_capacity(size);
    let mut durations = Vec::with_capacity(size);
    let mut times = Vec::with_capacity(size);
    let mut t = 0.0;
    for (i, &u) in k.iter().enumerate() {
        let j = (i + 1) % size;
        let count = direction[i] + direction[j];
        let rise = (height[i] + height[j]) / count.max(1.0);
        let r = if rise.abs() > 0.01 {
            rise
        } else {
            f.median * f.skip as f64
        };
        let d = if count > 0.0 {
            (widths[i] * direction[i] + widths[j] * direction[j]) / count.max(1.0)
        } else {
            full
        }
        .clamp(0.218, 0.71);
        ds.push(d);
        rs.push(r);
        let period = if f.period == 0.0 {
            model::period(d, r, run, f.sport)
        } else {
            f.period
        };
        let short = (widths[i] / (pace + 0.01)).min(1.0);
        let mut dt = mix(
            duration * (0.92 + 0.08 * short),
            period,
            ease(u, -2.1, 0.86) * (1.0 - ease(u, end, end + 2.16)),
        );
        dt *= 1.0 + turning[i] * (0.036 + 0.047 * run);
        dt = limit(
            dt * (1.0 + f.gait.life * noise[i] * 0.034) / f.gait.tempo,
            0.203,
            0.879,
            0.012,
        );
        durations.push(dt);
        t += dt;
        times.push(t);
    }
    let t0 = times[first - f.before];
    for t in &mut times {
        *t -= t0;
    }

    let mut at_time = Vec::with_capacity(size);
    let mut phase = Vec::with_capacity(size);
    let mut roll = Vec::with_capacity(size);
    let mut anchor = Vec::with_capacity(size);
    let noise = smooth(&rng.normals(size), 0.43);
    for i in 0..size {
        let dt = (durations[i] + durations[(i + 1) % size]) * 0.5;
        at_time.push(dt);
        let row = model::evaluate(ds[i], rs[i], dt, run, dh[i] * foot[i], f.sport);
        let mut side = mix(
            0.058 - 0.0035 * run,
            limit(model::get(&row, 30, "width"), 0.048, 0.088, 0.007),
            amount[i],
        );
        side += 0.014 * turning[i] + 0.006 * amount[i] + noise[i] * 0.0044 * f.gait.life;
        side = limit(side * f.gait.stride_width, 0.051, 0.111, 0.005);
        let toe = foot[i] * limit(model::get(&row, 30, "r_footy") * 0.68, -0.054, 0.169, 0.035);
        roll.push(h[i] + toe);
        let mut point = add(center[i], turned(&ry(h[i]), side * foot[i], 0.0, 0.0));
        point[1] = y[i];
        anchor.push(point);
        phase.push(row);
    }
    Ok(Schedule {
        k,
        n,
        foot,
        anchor,
        roll,
        at_time,
        direction,
        ds,
        rs,
        run,
        phase,
        amount,
        y,
        center,
        h,
        times,
        #[cfg(feature = "skills-steps")]
        widths,
        #[cfg(feature = "skills-steps")]
        landing: 0,
    })
}

fn decode(f: Flight, g: Schedule, energy: bool) -> Result<Clock, AjianError> {
    let Schedule {
        k,
        n,
        foot,
        anchor,
        roll,
        at_time,
        direction,
        ds,
        rs,
        run,
        phase,
        amount,
        y,
        center,
        h,
        times,
        #[cfg(feature = "skills-steps")]
        widths,
        #[cfg(feature = "skills-steps")]
        landing,
    } = g;
    let seconds = times[times.len() - 20];
    let mut a = phase::begin(Gait { seconds, ..f.gait })?;
    let hz = a.p.hz;
    let spline = Pchip::new(&times, &k);
    let pass = a.col(|i| spline.eval(a.t[i]));
    let rate = smooth(&gradient(&pass, &a.t), 0.048 * hz);
    let surround = smooth(&sample(&k, &amount, &pass), 0.075 * hz);
    let stair = a.col(|i| surround[i] * f.response);
    let yhop = smooth(&sample(&k, &y, &pass), 0.085 * hz);
    let project = |values: &[f64]| {
        let spline = cubic_spline_not_a_knot(&k, values);
        a.col(|i| spline.eval(pass[i]))
    };
    let [x, z] = [0, 2].map(|axis| project(&center.iter().map(|p| p[axis]).collect::<Col>()));
    let heading = project(&h);
    a.path = x.iter().zip(&z).map(|(&x, &z)| [x, 0.0, z]).collect();
    a.heading = heading;
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, hz * 0.052);
    let [dx, dz] = [x, z].map(|axis| gradient(&smooth(&axis, hz * 0.094), &a.t));
    a.v = a.col(|i| (dx[i] * dx[i] + dz[i] * dz[i]).sqrt());
    a.s = integrate(&a.v, &a.t);
    let start = a.s[a.pad];
    for s in &mut a.s {
        *s -= start;
    }
    a.pace_v = a.col(|i| limit(a.v[i], 0.632 + 1.44 * run, 2.1 + 1.53 * run, 0.061));
    if energy {
        a.pace_v = a.col(|i| limit(a.v[i], 1.795, 5.56, 0.063));
    }
    a.runs = vec![run; a.n()];
    a.phi =
        a.col(|i| (pass[i] + 0.526 - 0.056 * run + if a.p.left_lead { 0.0 } else { 1.0 }) * 0.5);
    a.cad = a.col(|i| 60.0 * rate[i]);
    phase::decode(&mut a);
    for r in &mut a.ratio {
        *r = limit(*r, 0.35, 1.27, 0.022);
    }
    steering::learned_turn(&mut a);
    Ok(Clock {
        #[cfg(feature = "skills-steps")]
        times,
        #[cfg(feature = "skills-steps")]
        widths,
        #[cfg(feature = "skills-steps")]
        center,
        #[cfg(feature = "skills-steps")]
        y,
        #[cfg(feature = "skills-steps")]
        head: h,
        #[cfg(feature = "skills-steps")]
        top: f.count.div_ceil(f.skip),
        #[cfg(feature = "skills-steps")]
        landing,

        a,
        k,
        n,
        foot,
        anchor,
        roll,
        at_time,
        direction,
        ds,
        rs,
        run,
        phase,
        pass,
        stair,
        surround,
        yhop,
        sign: f.levels[f.count].signum(),
        levels: f.levels,
        tread: f.tread,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_rise_accumulates_platform_height() {
        let f = Flight::parse(&json!({"count":4,"elevation":[-0.11,-0.17,-0.14,-0.21]})).unwrap();
        assert!((f.median + 0.155).abs() < 1e-12);
        assert!((f.levels[4] + 0.63).abs() < 1e-12);
    }

    #[test]
    fn reject_reversals_and_unreachable_double_steps() {
        for cfg in [
            json!({"count":2,"elevation":[0.12,-0.14]}),
            json!({"skip":2,"tread":0.42}),
            json!({"skip":2,"rise":-0.21}),
            json!({"before":0}),
            json!({"count":1.5}),
        ] {
            assert!(Flight::parse(&cfg).is_err(), "{cfg}");
        }
    }
}
