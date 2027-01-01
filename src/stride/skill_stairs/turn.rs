//! Join two independent stair flights in the same world and time base.
mod hands;
mod lower;
mod motion;
mod path;
use super::{field, step_clearance, Branch, Clock};
use crate::{
    format::AjianError,
    linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3},
    scipy_interp::cubic_spline_not_a_knot,
    stride::{
        action::{self, combine_rot, knot},
        feet,
        kernels::combine,
        pose,
        signal::gradient,
        skills::{normalize, Response},
        state::{Channels, Col},
        vectors::*,
        weights::group,
    },
};
use serde_json::{json, Value};
use std::f64::consts::PI;

struct Turn {
    t: Col,
    hz: f64,
    here: Vec3,
    tread: f64,
    rise: f64,
    lat: f64,
    double: bool,
    brake: Option<f64>,
    fast: bool,
}
fn pulse(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(t, a, b) * (1. - smoother(t, c, d))
}
fn bump(t: f64, center: f64, width: f64) -> f64 {
    (-((t - center) / width).powi(2)).exp()
}
fn nearest(t: &[f64], q: f64) -> usize {
    (0..t.len())
        .min_by(|&i, &j| (t[i] - q).abs().total_cmp(&(t[j] - q).abs()))
        .unwrap()
}
fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(PI2) - PI
}
struct Pass {
    p: Vec<[Vec3; 87]>,
    r: World,
}
impl Pass {
    fn sample(
        branch: &mut Branch,
        t: &[f64],
        offset: Vec3,
        reverse: bool,
    ) -> Result<Self, AjianError> {
        normalize(&mut branch.rows)?;
        let x = &branch.t;
        let mut rows = vec![vec![0.; 207]; t.len()];
        for j in 0..207 {
            let values: Col = branch.rows.iter().map(|r| r[j]).collect();
            let spline = cubic_spline_not_a_knot(x, &values);
            for (&u, row) in t.iter().zip(&mut rows) {
                row[j] = spline.eval(u.clamp(x[0], x[x.len() - 1]));
            }
        }
        normalize(&mut rows)?;
        let (mut p, mut r) = action::fk(&rows);
        for (pos, frame) in p.iter_mut().zip(&mut r) {
            if reverse {
                for m in &mut frame[1..] {
                    *m = mul_mat(&ry(PI), m);
                }
            }
            for v in pos {
                if reverse {
                    *v = mv(&ry(PI), *v);
                }
                *v = add(*v, offset);
            }
        }
        Ok(Self { p, r })
    }
}
pub(super) fn run(cfg: &Value, mut up: Branch, mut down: Branch) -> Result<Response, AjianError> {
    let get = |k, d| field(cfg, k, d);
    let w = get("turn_time", 0.987);
    let wait = get("wait", 0.075);
    let hz = get("hz", 60.);
    let phase = 0.438 * w + wait;
    let duration = up.at + phase + down.t[down.t.len() - 1] - down.at;
    let time: Col = (0..=(hz * duration).round_ties_even() as usize)
        .map(|i| i as f64 / hz)
        .collect();
    let mut out_time = Col::with_capacity(time.len());
    let mut t = Col::with_capacity(time.len());
    for &u in &time {
        let dt = u - up.at;
        out_time.push(dt - phase + down.at);
        let v = dt / w;
        let half = wait / (2. * w);
        t.push(v - half * (1. + ((v - 0.138 - half) / (0.109 + 0.46 * half)).tanh()));
    }
    let high = get("highest", 10.);
    let count = high + get("extra", 7.);
    let rise = get("rise", 0.153);
    let tread = get("tread", 0.317);
    let lat = get("exit", 0.206) * 0.5;
    let a = Turn {
        t,
        hz,
        here: [0., high * rise, (high - 0.5) * tread],
        tread,
        rise,
        lat,
        double: get("stride", 2.) == 2.,
        brake: cfg["brake"].as_f64(),
        fast: get("approach", 0.) != 0.,
    };
    let start = Pass::sample(&mut up, &time, [-lat, 0., 0.], false)?;
    let end = Pass::sample(
        &mut down,
        &out_time,
        [lat, rise * count, (count - 1.) * tread],
        true,
    )?;
    let (mut root, mut r, h) = a.motion(&start, &end);
    if a.fast {
        a.continuous_path(&mut root);
    }
    if let Some(brake) = a.brake {
        a.finish_clock(&mut root, brake);
    }
    a.apply_lower(&mut root, &mut r, &h, [&start, &end], &up.clock);
    if a.fast {
        a.free_hands(&mut r, &root, &h);
    }
    let mut rows = action::from_world(&root, &r);
    normalize(&mut rows)?;
    if cfg["turn"] == "left" {
        rows = action::mirror(&rows);
    }
    let finish = up.at + phase;
    let events = json!([
        ["踏上楼梯", up.clock.times[(1. - up.clock.k[0]) as usize]],
        ["转肩刹步", up.at - 0.139],
        ["重心换向", up.at + 0.139 * w + wait * 0.5],
        ["沿阶向下", finish],
        [
            "冲出梯段",
            finish + down.clock.times[(down.clock.n as f64 - down.clock.k[0]) as usize] - down.at
        ]
    ]);
    let lo = start
        .p
        .iter()
        .chain(&end.p)
        .map(|row| row[1][2] - 1.91)
        .fold(-2., f64::min);
    Ok(Response {
        rows,
        events,
        props: super::steps::turn_props(cfg, lo),
    })
}
