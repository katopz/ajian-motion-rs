//! Transitions between standing, low support and forward movement.
pub(super) mod arms;
mod crouch;
mod fields;
mod rise;
mod support;

use super::action::{
    arm_vectors, combine_rot, envelope, fk, from_world, knot, legs_from_anchors, mirror, soften,
    spine, stride_at, Anchor, Stride,
};
use super::reach::{contact_arm, hand_orientation, joint_offset, palm_directions, wrist_cap};
use super::signal::{gradient, interp};
use super::state::{Channels, Col, Foot, Gait};
use super::vectors::{
    add, align, body, bone, ease, length, limit, mix, mix3, ry, scale, smooth, smooth3, smoother,
    sub, turned, unit, xyz, World, EX, EY, EZ, RAD,
};
use super::{field, pose, refuse, skill_station, skills::Response};
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, tr, Mat3, Vec3};
use crate::rng::Generator;
pub(super) use fields::sway_low;
use fields::{query, soft_shape};
use serde_json::{json, Value};
use std::f64::consts::PI;

const BACK: [usize; 7] = [1, 2, 3, 4, 5, 6, 32];
const LEGS: [usize; 8] = [69, 70, 71, 72, 83, 84, 85, 86];
fn blend(x: f64, y: f64, t: f64) -> f64 {
    (1. - t) * x + t * y
}
fn blend3(x: Vec3, y: Vec3, t: f64) -> Vec3 {
    add(scale(x, 1. - t), scale(y, t))
}
fn lin(x: f64, l: f64, h: f64) -> f64 {
    ((x - l) / (h - l)).clamp(0., 1.)
}
fn bell(x: f64, width: f64) -> f64 {
    (-(x / width).powi(2)).exp()
}
fn shifted(t: &[f64], x: &[f64], delay: f64) -> Col {
    t.iter().map(|v| interp(v - delay, t, x)).collect()
}
fn nearest(t: &[f64], goal: f64) -> usize {
    (0..t.len())
        .min_by(|&a, &b| (t[a] - goal).abs().total_cmp(&(t[b] - goal).abs()))
        .expect("nonempty clock")
}
fn clock(duration: f64, hz: f64) -> Col {
    (0..=(duration * hz).round_ties_even() as usize)
        .map(|i| i as f64 / hz)
        .collect()
}
fn xyz_at(row: &[f64], j: usize) -> Vec3 {
    [row[j], row[j + 1], row[j + 2]]
}
fn joint(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|row| row[j]).collect()
}
fn place(r: &mut World, j: usize, q: Vec<Mat3>) {
    for (row, m) in r.iter_mut().zip(q) {
        row[j] = m
    }
}
fn local(r: &World, j: usize) -> Vec<Mat3> {
    let parent = body().par[j] as usize;
    r.iter()
        .map(|row| mul_mat(&tr(&row[parent]), &row[j]))
        .collect()
}
fn attach(r: &mut World, j: usize, q: Vec<Mat3>) {
    let parent = body().par[j] as usize;
    for (row, m) in r.iter_mut().zip(q) {
        row[j] = mul_mat(&row[parent], &m)
    }
}
fn empty_anchor(n: usize) -> Anchor {
    Anchor {
        ank: vec![[0.; 3]; n],
        p: vec![0.; n],
        toe: vec![0.; n],
        yaw: vec![0.; n],
        pole: vec![0.; n],
        custom_pole: None,
    }
}
pub(super) fn rocker(p: f64, toe: f64) -> (f64, f64) {
    static GAIT: std::sync::OnceLock<Gait> = std::sync::OnceLock::new();
    super::feet::rocker(
        GAIT.get_or_init(|| Gait {
            skill: true,
            ..Gait::default()
        }),
        p,
        toe,
    )
}
fn rolling(p: f64, toe: f64, yaw: f64) -> Vec3 {
    let (h, d) = rocker(p, toe);
    [yaw.sin() * d, h, yaw.cos() * d]
}
fn style(rng: &mut Generator, scale: f64, life: f64) -> [f64; 5] {
    std::array::from_fn(|_| rng.standard_normal().tanh() * scale * life)
}

struct Lower<'a> {
    cfg: &'a Value,
    knee: bool,
    hands: &'a str,
    level: f64,
    width: f64,
    shoulder: f64,
    life: f64,
    seed: u64,
    hz: f64,
    effort: f64,
    t: Col,
    u: Col,
    v: Col,
    higher: Col,
    load: Col,
    weight: Col,
    start: f64,
    stop: f64,
    rise: f64,
    ascent: f64,
    f: Channels,
    breath: Vec<Col>,
    events: Vec<Value>,
}

impl<'a> Lower<'a> {
    fn new(cfg: &'a Value) -> Result<Self, AjianError> {
        let p = |key, d| field(cfg, key, d);
        let kind = cfg["mode"].as_str().unwrap_or("knee");
        let knee = kind == "knee";
        let act = cfg["sequence"].as_str().unwrap_or("both");
        let level = p("level", 0.395);
        let life = p("life", 0.9);
        let tempo = p("tempo", 1.);
        let seed = cfg["seed"].as_u64().unwrap_or(667);
        let hz = p("hz", 60.);
        let effort = ease(0.908 - level, 0.195, 0.613);
        let down_span = if knee { 0.604 } else { 0.399 + 0.209 * effort } / tempo;
        let up_span = if knee { 0.537 } else { 0.366 + 0.168 * effort } / tempo;
        let (descent, ascent) = (down_span * 2.064, up_span * 2.064);
        let before = p("before", 0.82);
        let after = p("after", 1.029);
        let start = if act == "up" { -2. * descent } else { before };
        let stop = start + descent;
        let rise = match act {
            "up" => before,
            "down" => stop + after + ascent,
            _ => stop + p("pause", 1.18),
        };
        let top = rise + ascent;
        let duration = if act == "down" { stop } else { top } + after;
        if !(0.3..=120.).contains(&duration) || !(30.0..=120.0).contains(&hz) {
            return refuse("Invalid support clock");
        }
        let t = clock(duration, hz);
        let u: Col = t.iter().map(|&x| lin(x, start, stop)).collect();
        let v: Col = t.iter().map(|&x| lin(x, rise, top)).collect();
        let hands = cfg["hands"].as_str().unwrap_or("brace");
        let task = fields::Task::Stationary {
            knee,
            ahead: hands == "ahead",
        };
        let latent = style(&mut Generator::from_seed(seed + 299), 0.247, life);
        let mut f = query(task, false, level, down_span, &u, &latent);
        let lift = query(task, true, level, up_span, &v, &latent);
        let mut events = vec![];
        let lower = if act == "up" {
            vec![1.; t.len()]
        } else {
            events.extend([json!(["下沉", start]), json!(["低位", stop])]);
            soft_shape(&f["progress"], &u, false, hz)
        };
        let higher = if act == "down" {
            vec![0.; t.len()]
        } else {
            events.extend([json!(["起身", rise]), json!(["站稳", top])]);
            soft_shape(&lift["progress"], &v, true, hz)
        };
        let load = lower
            .iter()
            .zip(&higher)
            .map(|(l, h)| l * (1. - h))
            .collect();
        let conn: Col = t
            .iter()
            .map(|&x| smoother(x, stop - 0.22 * descent, rise + 0.152 * ascent))
            .collect();
        for name in fields::FIELDS {
            f.edit(name, |i, x| blend(x, lift[name][i], conn[i]));
        }
        let weight = u
            .iter()
            .zip(&v)
            .map(|(&u, &v)| smoother(u, 0.018, 0.482) * (1. - smoother(v, 0.593, 0.98)))
            .collect();
        let low = p("low_life", 0.);
        let mut breath = if low > 0. {
            sway_low(&t, seed, life)
        } else {
            vec![vec![0.; 21]; t.len()]
        };
        if low > 0. {
            for (i, row) in breath.iter_mut().enumerate() {
                let w =
                    life * low * smoother(u[i], 0.326, 0.953) * (1. - smoother(v[i], 0.146, 0.659));
                for x in row {
                    *x *= w
                }
            }
        }
        Ok(Self {
            cfg,
            knee,
            hands,
            level,
            width: p("width", 0.239),
            shoulder: p("shoulder", 1.),
            life,
            seed,
            hz,
            effort,
            t,
            u,
            v,
            higher,
            load,
            weight,
            start,
            stop,
            rise,
            ascent,
            f,
            breath,
            events,
        })
    }
    fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }
    fn shift(&self, x: &[f64], delay: f64) -> Col {
        shifted(&self.t, x, delay)
    }

    fn trunk(&self, r: &mut World) {
        let p = self.cfg;
        let f = &self.f;
        let turning = field(p, "gaze", 0.) * if p["lead_right"] == true { -1. } else { 1. } * RAD;
        let head = (self.stop - 0.03).max(0.);
        let end = (head + 0.583).min((head + 0.335).max(self.rise + 0.061));
        let lift = self.shift(&self.load, -0.142);
        let low: World = (0..r.len())
            .map(|i| {
                let (u, v, t, y) = (self.u[i], self.v[i], self.t[i], self.load[i]);
                let eyes = if p["gaze_at"] == "hold" {
                    smoother(t, head, end) * (1. - smoother(v, 0.179, 0.784))
                } else {
                    smoother(t, self.start - 0.25, self.start + 0.319)
                        * (1. - smoother(v, 0.334, 0.809))
                };
                let scan = turning * eyes;
                let early = bell(u - 0.377, 0.181);
                let press = bell(v - 0.247, 0.185);
                let prior = limit(f["fore"][i], 0.121, 0.985, 0.015);
                let pitch = if self.knee {
                    0.524 * prior
                        + 0.476 * (0.144 + 0.358 * lift[i] + 0.117 * early + 0.354 * press)
                        + 0.044 * press
                } else {
                    let lean = match self.hands {
                        "brace" => 0.768,
                        "ahead" => 0.535,
                        _ => 0.632,
                    };
                    (0.445 * prior
                        + 0.555
                            * (lean * (0.694 + 0.286 * lift[i]) + 0.233 * early + 0.209 * press))
                        * (0.806 + 0.194 * (0.38 + 0.62 * self.effort))
                };
                let pitch = limit(pitch, 0.074, 0.958, 0.015)
                    + 0.009 * self.life * (3.25 * t + self.seed as f64 * 0.714).sin();
                let cap = if self.knee { 0.348 } else { 0.283 };
                let mut side = limit(f["side"][i] * 0.668, -cap, cap, 0.015);
                let mut roll = limit(f["roll"][i] * 0.764, -0.226, 0.226, 0.015);
                let mut yaw1 = limit(f["pelvis"][i] * 0.68, -0.264, 0.264, 0.015);
                let mut yaw2 = limit(f["turn"][i] * 0.64, -0.294, 0.294, 0.015) + scan * 0.264;
                let mut shoulder = limit(f["chest"][i] * 0.46, -0.227, 0.227, 0.015);
                if self.knee {
                    let w = smoother(u, 0., 0.27) * (1. - smoother(u, 0.224, 0.708));
                    let starter = smoother(v, 0.13, 0.602) * (1. - smoother(v, 0.601, 0.991));
                    side += 0.124 * w - 0.103 * starter - 0.036 * y;
                    yaw1 += 0.119 * y + 0.085 * w;
                    yaw2 -= 0.114 * w + 0.067 * starter;
                    roll += 0.049 * starter - 0.041 * w - 0.035 * y;
                    shoulder += 0.039 * y;
                } else {
                    side += 0.029 * (4. * t).sin() * y * self.life
                }
                let hip = limit(pitch * 0.779 + 0.012 - 0.075 * press, -0.07, 0.885, 0.015);
                let look = field(p, "look_down", 0.69)
                    * limit(
                        0.323 * f["look"][i] + 0.482 * pitch + 0.091,
                        0.086,
                        0.957,
                        0.015,
                    );
                let seek = scan + 0.393 * f["gaze"][i] - 0.039 * y;
                let b = &self.breath[i];
                side += b[4];
                spine(
                    0.,
                    pitch + b[3],
                    hip,
                    yaw1,
                    yaw2 + b[6],
                    roll,
                    shoulder + b[5],
                    side,
                    look + 0.627 * b[8],
                    seek + 0.523 * b[7],
                    -0.212 * side,
                    0.,
                )
            })
            .collect();
        for j in BACK {
            let alpha = self.col(|i| {
                let eye = smoother(self.t[i], self.start - 0.291, self.start + 0.299)
                    * (1. - smoother(self.v[i], 0.389, 0.815));
                match j {
                    1 => {
                        smoother(self.u[i], 0.052, 0.434) * (1. - smoother(self.v[i], 0.596, 0.936))
                    }
                    4 | 5 => blend(self.weight[i], eye, if j == 5 { 0.65 } else { 0.434 }),
                    _ => self.weight[i],
                }
            });
            let blended = combine_rot(&joint(r, j), &joint(&low, j), &alpha);
            place(r, j, soften(&blended, self.hz * 0.025));
        }
    }
}

pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    if mode == "CrouchMove" {
        return crouch::solve(cfg);
    }
    if mode != "Lower" && mode != "RiseGo" {
        return refuse("Unsupported low movement controller");
    }
    let mut a = Lower::new(cfg)?;
    let (idle, feet) = skill_station::standing(&json!({
        "seconds":a.t[a.t.len()-1],"stance":a.width.min(0.32),"stagger":field(cfg,"stagger",0.042),
        "seed":a.seed,"life":a.life,"hz":a.hz as u64,"support":(if a.knee{0.018}else{0.}),"arm":a.shoulder
    }))?;
    let link = fk(&idle.rows()).1;
    let mut r = link.clone();
    let mut root = idle.a.root;
    a.trunk(&mut r);
    let anchors = support::solve(&a, &mut root, &mut r, &feet);
    arms::solve(&a, &root, &mut r, &link);
    if mode == "RiseGo" {
        rise::forward(&mut a, &mut root, &mut r, anchors)?
    }

    let rows = from_world(&root, &r);
    let rows = if cfg["lead_right"] == true {
        mirror(&rows)
    } else {
        rows
    };
    Ok(Response {
        rows,
        events: Value::Array(a.events),
        props: json!({}),
    })
}
