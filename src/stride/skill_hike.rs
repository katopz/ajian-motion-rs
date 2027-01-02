//! Terrain-aware walking over a height profile, lane, camber and ridges.
mod hill_model;
mod surface;

use super::signal::{gradient, integrate, interp, interp3, interpolate, sample, time_noise};
use super::state::{world, Channels, Col, Foot, Gait, GaitKind, GroundContact, State};
use super::vectors::{
    add, bone, ease, leg, length, limit, mix, mix3, ry, scale, smooth, smooth3, softplus, sub,
    turned, xyz, EZ, RAD,
};
use super::weights::group;
use super::{balance, bounded, feet, field, phase, pose, refuse, skill_walk, steering};
use crate::format::AjianError;
use crate::linalg::{dot3, mul_mat, mv, Mat3, Vec3};
use serde_json::Value;
use std::f64::consts::PI;
use surface::Surface;

/// Heel, ball, toe base and tip, plus both edges of the supporting patches.
pub(super) fn toe_patches(p: f64, toe: f64, roll: f64) -> [Vec3; 8] {
    let heel = xyz(p, 0., roll);
    let fore = xyz(toe, 0., roll);
    let front = mv(&heel, [0., -0.0537, 0.09666]);
    let rear = mv(&heel, [0., -0.0742, -0.025]);
    let base = add(front, mv(&fore, [0., -0.0195, 0.001]));
    let edge = |m: &Mat3, x| mv(m, [x, 0., 0.]);
    [
        rear,
        mv(&heel, [0., -0.0742, 0.04]),
        base,
        add(front, mv(&fore, [0., -0.0152, 0.055])),
        add(rear, edge(&heel, -0.027)),
        add(base, edge(&fore, -0.027)),
        add(rear, edge(&heel, 0.027)),
        add(base, edge(&fore, 0.027)),
    ]
}

fn reach_squared(j: usize, angle: f64) -> f64 {
    let (a, b) = (length(bone(j + 1)), length(bone(j + 2)));
    a * a + b * b + 2. * a * b * angle.cos()
}

/// Keep a small knee bend as support passes between legs.
pub(super) fn settle_reach(a: &mut State, feet: &[Foot; 2], hip: &[Mat3]) {
    let diff = a.col(|i| {
        let bounds = [0, 1].map(|k| {
            let j = [69, 83][k];
            let [x, y, z] = sub(sub(feet[k].ank[i], a.root[i]), mv(&hip[i], bone(j)));
            y + (reach_squared(j, 0.134) - (x * x + z * z)).max(0.01).sqrt()
        });
        -feet::smoother_min(&bounds, 0.00176)
    });
    let tone = feet::soft_envelope(&diff, a.p.hz * 0.061, 0.0032);
    for ((root, d), t) in a.root.iter_mut().zip(diff).zip(tone) {
        let reserve = 0.00195 * softplus(t / 0.00195);
        root[1] -= reserve + 0.00064 * softplus((d - reserve) / 0.00064);
    }
}

struct Config {
    surface: Surface,
    distance: f64,
    footing: f64,
    adaptive: f64,
    caution: f64,
    coordination: f64,
    energy: f64,
    arm: f64,
    descend: f64,
}

struct Path {
    grade: Col,
    care: Col,
    floor: Col,
    clock: Col,
}

fn timeline(mut gait: Gait, c: &Config) -> Result<(State, Path), AjianError> {
    let surface = &c.surface;
    let count = ((10. + c.distance) * 103.) as usize;
    let z: Col = (0..=count)
        .map(|i| -5. + i as f64 * ((c.distance + 10.) / count as f64))
        .collect();
    let x: Col = z.iter().map(|&v| surface.center(v)).collect();
    let angle: Col = gradient(&x, &z).into_iter().map(f64::atan).collect();
    let normalized: Col = z.iter().map(|v| v / c.distance).collect();
    let speed = interpolate(&normalized, &gait.speeds, gait.speed);
    if speed.iter().any(|v| !(0.343..=1.99).contains(v)) {
        return refuse("invalid hike speed");
    }
    let rate: Col = angle
        .iter()
        .zip(&speed)
        .map(|(h, v)| 1. / (h.cos() * v))
        .collect();
    let mut time = integrate(&rate, &z);
    let start = interp(0., &z, &time);
    for t in &mut time {
        *t -= start
    }
    gait.seconds = interp(c.distance, &z, &time);
    let hz = gait.hz;
    let mut a = phase::begin(gait)?;
    a.v = sample(&time, &speed, &a.t);
    a.pace_v = a.v.clone();
    a.path = sample(&time, &z, &a.t)
        .into_iter()
        .map(|z| [surface.center(z), 0., z])
        .collect();
    let distance = integrate(&a.v, &a.t);
    a.s = a.col(|i| distance[i] - distance[a.pad]);
    a.heading = smooth(&sample(&time, &angle, &a.t), hz * 0.064);
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, hz * 0.082);
    let grade = smooth(
        &a.col(|i| {
            let dc = 0.34 + 0.22 * ease(a.v[i], 0.6, 1.42);
            let delta = scale(mv(&ry(a.heading[i]), EZ), dc);
            (surface.height(add(a.path[i], delta)) - surface.height(sub(a.path[i], delta)))
                / (2. * dc)
        }),
        0.12 * hz,
    );
    let cross = smooth(
        &a.col(|i| surface.camber(a.path[i], a.heading[i])),
        0.147 * hz,
    );
    let floor = a.col(|i| surface.height(a.path[i]));
    let baseline = smooth(&floor, 0.208 * hz);
    let variance = smooth(&a.col(|i| (floor[i] - baseline[i]).powi(2)), 0.158 * hz);
    let tilt = smooth(&a.col(|i| grade[i].abs()), 0.133 * hz);
    let care = a.col(|i| {
        ease(
            tilt[i] * 0.54 + cross[i].abs() * 0.17 + variance[i].sqrt() * 4.,
            0.01,
            0.206,
        )
    });

    let model = phase::phase_model(false);
    let dv = hill_model::response((0..a.n()).map(|i| (a.v[i], grade[i], 0., 1.)), c.arm);
    let cadence = a.col(|i| {
        let speed = a.v[i];
        let d0 = mix(
            model.tempo(model.clip(speed)),
            35. + 56. * speed,
            0.64 * (1. - ease(speed, 0.35, 0.85)),
        );
        let d1 = speed * 60. / d0 + limit(dv["step"][i] * leg(), -0.19, 0.058, 0.010);
        let raised = mix(speed / d1.max(0.269), d0 / 60. + dv["freq"][i], 0.38);
        let raised = limit(raised, 1.11 + 0.14 * ease(speed, 0.41, 1.), 2.23, 0.064);
        let onset = ease(grade[i].abs() + cross[i].abs() * 0.44, 0.012, 0.109);
        mix(d0, raised * 60., c.adaptive * onset)
    });
    let fast = time_noise(&a.t, &mut a.seed, 1.383, 0.014, 0.);
    let slow = time_noise(&a.t, &mut a.seed, 2., 0.009, 0.);
    let cadence = smooth(&cadence, 0.184 * hz);
    a.cad = a.col(|i| cadence[i] * a.p.tempo * (1. + a.p.life * (fast[i] + slow[i])));
    let phase = integrate(&a.col(|i| a.cad[i] / 120.), &a.t);
    let lead = if a.p.left_lead { 0.5 } else { 0. };
    a.phi = a.col(|i| phase[i] - phase[a.pad] + a.p.phase + lead);
    phase::decode(&mut a);
    steering::learned_turn(&mut a);
    for r in &mut a.ratio {
        *r = limit(*r, 0.46, 1.118, 0.012)
    }
    let clock = a.col(|i| a.phi[i] * 2.);
    Ok((
        a,
        Path {
            grade,
            care,
            floor,
            clock,
        },
    ))
}

#[derive(Default)]
struct Step {
    side: f64,
    speed: f64,
    shift: Vec3,
    target: Vec3,
    level: f64,
    pitch: f64,
    roll: f64,
    grade: f64,
    high: f64,
    gain: f64,
}

struct Support {
    first: f64,
    steps: Vec<Step>,
    response: Channels,
}

fn foothold(surface: &Surface, raw: Vec3, yaw: f64, heading: f64, side: f64, spread: f64) -> Vec3 {
    let choices: [[f64; 2]; 12] = [
        [0., 0.],
        [0.047, 0.],
        [-0.026, 0.],
        [0.091, 0.],
        [0.04, 0.073],
        [0.025, -0.078],
        [-0.013, 0.074],
        [-0.012, -0.057],
        [0.087, 0.057],
        [0.076, -0.046],
        [0., 0.04],
        [0., -0.04],
    ];
    let rotation = ry(yaw);
    let candidates = choices.map(|[x, z]| {
        let local = [side * (x + 0.022 * spread), 0., z];
        let (dz, dx, err) = surface.slope(add(raw, mv(&rotation, local)), heading);
        let score = 0.69 * (x / 0.082).powi(2)
            + 0.42 * (z / 0.075).powi(2)
            + 1.19 * ((dx.abs() - 0.142).max(0.) / 0.203).powi(2)
            + 0.72 * ((dz.abs() - 0.24).max(0.) / 0.239).powi(2)
            + (err / 0.0094).powi(2);
        (score, local)
    });
    let best = candidates.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let mut offset = [0.; 3];
    let mut weight = 0.;
    for (score, local) in candidates {
        let w = (-(score - best) / 0.185).exp();
        offset = add(offset, scale(local, w));
        weight += w;
    }
    mv(&rotation, scale(offset, 1. / weight))
}

fn locations(a: &State, c: &Config, path: &Path, feet: &[Foot; 2]) -> Support {
    let first = path.clock[0].floor() - 3.;
    let last = path.clock[a.n() - 1].ceil() + 3.;
    let mut steps: Vec<_> = (first as i64..=last as i64)
        .map(|id| {
            let time = interp(id as f64 + 0.356, &path.clock, &a.t);
            let side = if id % 2 == 0 { 1. } else { -1. };
            let foot = &feet[usize::from(side > 0.)];
            let mut raw = interp3(time, &a.t, &foot.anchor);
            raw[1] = 0.;
            let heading = interp(time, &a.t, &foot.yaw);
            let yaw = interp(time, &a.t, &a.h);
            let spread = interp(time, &a.t, &path.care);
            let shift = scale(
                foothold(&c.surface, raw, yaw, heading, side, spread),
                c.footing * c.adaptive,
            );
            let target = add(raw, shift);
            let (dz, dx, _) = c.surface.slope(target, heading);
            Step {
                side,
                speed: interp(time, &a.t, &a.v),
                shift: sub(target, raw),
                target,
                pitch: -0.462 * (dz.atan() / 0.475).tanh(),
                roll: 0.282 * (dx.atan() / 0.295).tanh(),
                level: c.surface.height(target),
                ..Default::default()
            }
        })
        .collect();
    let n = steps.len();
    for i in 0..n {
        let prev = &steps[(i + n - 1) % n];
        let next = &steps[(i + 1) % n];
        let mid = &steps[i];
        let prior = length(sub(mid.target, prev.target));
        let following = length(sub(next.target, mid.target));
        let total = length(sub(next.target, prev.target));
        let rise = next.level - prev.level;
        let high = (mid.level - prev.level - rise * prior / (prior + following).max(0.12)) / leg();
        steps[i].grade = rise / total.max(0.237);
        steps[i].high = high;
        steps[i].gain = if total < 0.38 { 0. } else { c.adaptive };
    }
    let response = hill_model::response(
        steps.iter().map(|s| (s.speed, s.grade, s.high, s.gain)),
        c.arm,
    );
    Support {
        first,
        steps,
        response,
    }
}

impl Support {
    fn sample(&self, clock: &[f64], offset: f64, f: impl Fn(&Step) -> f64) -> Col {
        let ids: Col = (0..self.steps.len())
            .map(|j| self.first + j as f64 + 0.356)
            .collect();
        let data: Col = self.steps.iter().map(f).collect();
        clock
            .iter()
            .map(|v| interp(v + offset, &ids, &data))
            .collect()
    }
}

fn adapt(a: &mut State, c: &Config, path: &Path, s: &Support) -> (Col, Col) {
    let hz = a.p.hz;
    let wave = |key: &str, offset: f64, width: f64, signed: bool| {
        let values = &s.response[key];
        let ids: Col = (0..values.len())
            .map(|i| s.first + 0.356 + i as f64)
            .collect();
        let values: Col = values
            .iter()
            .zip(&s.steps)
            .map(|(x, step)| if signed { x * step.side } else { *x })
            .collect();
        let samples: Col = path
            .clock
            .iter()
            .map(|u| interp(u + offset, &ids, &values))
            .collect();
        smooth(&samples, width * hz)
    };
    let section = |key: &str| wave(key, 0., 0.078, false);
    let side = |key: &str| wave(key, 0., 0.078, true);
    let z = smooth(&s.sample(&path.clock, 0., |v| v.level), 0.078 * hz);
    let y = smooth(&path.floor, 0.129 * hz);
    let ground = a.col(|i| 0.38 * y[i] + 0.62 * z[i]);
    let q = a.col(|i| path.care[i] * c.adaptive);
    let context = smooth(&s.sample(&path.clock, 0.41, |v| v.grade), 0.114 * hz);
    let lean = smooth(&section("lean0"), 0.169 * hz);
    let ahead = wave("ahead", 0.36, 0.131, false);
    let tilt =
        a.col(|i| (0.83 * limit(mix(lean[i], ahead[i], 0.29), -7., 18., 0.46) + 1.75 * q[i]) * RAD);
    let pelvis = side("pelvis");
    let twist = side("twist");
    let shoulder = side("shoulder");
    let lateral = side("side");
    let hip = side("hipSide");
    let bias = section("hipKinematic");
    let neck = wave("neck", 0.69, 0.136, false);
    for i in 0..a.n() {
        a.add_hip_pitch[i] += 0.58 * tilt[i] - 0.092 * ease(-context[i], 0.041, 0.36) * c.adaptive;
        a.extra_lean[i] += tilt[i];
        a.extra_roll[i] += pelvis[i] * RAD * 0.64;
        a.pose_lead[i] += twist[i] * RAD * 0.50;
        a.tilt_corr[i] += shoulder[i] * RAD * 0.58;
        a.extra_side[i] += lateral[i] * RAD * 0.74;
        a.sway[i] += hip[i] * leg() * 0.43;
        a.root[i] = add(a.path[i], turned(&a.r[i], a.sway[i], 0., a.depth[i]));
        a.bias[i] += limit(bias[i] * leg(), -0.085, 0.027, 0.005) * 0.40;
        a.eyes[i] += q[i] * 0.079 + limit(neck[i], -6., 16., 1.) * 0.6 * RAD;
    }
    a.y.edit("chest_yaw", |i, x| x * (1. + 0.089 * q[i]));
    let pump = section("pump");
    let span = section("armSpan");
    let high = smooth(
        &s.sample(&path.clock, 0.23, |v| v.high * v.side),
        0.151 * hz,
    );
    for (name, side) in [("l", -1.), ("r", 1.)] {
        a.y.edit(&format!("{name}_up_arm"), |i, x| {
            x + 0.208 * (x + 0.10) * limit(pump[i] * RAD, -0.117, 0.273, 0.016)
                - 0.33 * tilt[i]
                - 0.066 * c.caution * q[i]
        });
        a.y.edit(&format!("{name}_fore"), |i, x| {
            x + 0.168 * c.caution * q[i] - 0.17 * tilt[i]
        });
        let out = a.col(|i| {
            span[i] * 0.32
                + c.caution * q[i] * 0.042
                + (side * high[i] * 7.7).tanh() * 0.038 * c.adaptive
        });
        a.y.edit(&format!("{name}_out_arm"), |i, x| x + out[i]);
        a.y.edit(&format!("{name}_out_fore"), |i, x| x + out[i] * 0.68);
    }
    if c.coordination != 0. && c.adaptive != 0. {
        hill_model::coordinate(a, c, path, s)
    }
    let grade = smooth(&path.grade, 0.189 * hz);
    let mut down = smooth(
        &a.col(|i| ease(-grade[i], 0.133, 0.307) * path.care[i]),
        0.098 * hz,
    );
    for (d, bias) in down.iter_mut().zip(&mut a.bias) {
        *d *= c.descend * c.adaptive;
        *bias *= 1. - 0.956 * *d;
    }
    let knee = section("knee");
    let unload = a.col(|i| limit(knee[i] * RAD, 0., 0.537, 0.026) * down[i]);
    for name in ["l", "r"] {
        for (key, gain) in [("up_arm", 0.144), ("fore", 0.083), ("out_arm", -0.023)] {
            a.y.edit(&format!("{name}_{key}"), |i, x| {
                x + down[i] * c.coordination * gain
            });
        }
    }
    (ground, unload)
}

struct Passage<'a> {
    config: &'a Config,
    path: &'a Path,
    support: &'a Support,
    ground: Col,
    unload: Col,
}

impl Passage<'_> {
    fn lift(&self, a: &State, f: &mut Foot, side: f64) -> Col {
        let d = &self.support.response;
        let offset = if side > 0. { 0. } else { 1. };
        let zero = || vec![0.; a.n()];
        let mut ground = GroundContact {
            relative_pitch: f.p.clone(),
            roughness: zero(),
            gradient: zero(),
            flexion_keep: zero(),
            y_under: zero(),
            newbend: zero(),
        };
        let mut roll = zero();
        let mut gate = zero();
        let mut sole = zero();
        for i in 0..a.n() {
            let u = self.path.clock[i];
            let current = 2. * ((u - offset) * 0.5 - 0.17).floor() + offset;
            let idx = (current - self.support.first) as usize;
            let swing = idx + 1;
            let w = (u - current) * 0.5;
            let free = ease(w, 0.505, 0.635) * (1. - ease(w, 0.903, 1.006));
            gate[i] = free;
            let land = ease(w, 0.473, 0.99);
            let (first, last) = (&self.support.steps[idx], &self.support.steps[idx + 2]);
            let shift = mix3(first.shift, last.shift, land);
            let pitch = mix(first.pitch, last.pitch, land);
            let focus = ease(w, 0.498, 0.747) * (1. - ease(w, 0.78, 0.997));
            roll[i] = mix(first.roll, last.roll, land) * (1. - 0.82 * focus);
            let (_, z0) = feet::rocker(&a.p, f.p[i], f.toe[i]);
            f.p[i] += pitch * (0.92 - 0.792 * focus);
            f.toe[i] += pitch * (0.945 - 0.767 * focus);
            let (h, z) = feet::rocker(&a.p, f.p[i], f.toe[i]);
            let ank = add(add(f.ank[i], shift), turned(&ry(f.yaw[i]), 0., 0., z - z0));
            f.ank[i] = ank;
            let chord = sub(last.target, first.target);
            let ratio =
                (dot3(sub(ank, first.target), chord) / dot3(chord, chord).max(0.04)).clamp(0., 1.);
            let alt = mix(first.level, last.level, ratio);
            let rise = last.level - first.level;
            sole[i] = self
                .config
                .surface
                .need_y(ank, f.yaw[i], f.p[i], f.toe[i], roll[i]);
            let under = sole[i] - h;
            let peak = (0.697 + 0.137 * d["apex"][swing] + 0.043 * ease(rise, 0., 0.15))
                .clamp(0.651, 0.798);
            let mid = (w - peak)
                / if w < peak {
                    (peak - 0.50).max(0.10)
                } else {
                    (1.006 - peak).max(0.124)
                };
            let bell = (mid.clamp(-1., 1.) * PI * 0.5).cos().powi(2);
            let hpos = limit(
                0.70 * d["clearance"][swing] * leg() + 0.008 * ease(rise.abs(), 0.015, 0.22),
                -0.025,
                0.136,
                0.004,
            );
            let hneg = limit(0.38 * d["toe"][swing] * leg(), -0.025, 0.071, 0.003);
            let extra = (0.714 * hpos + 0.286 * hneg) * bell;
            let care = self.path.care[i];
            let loft = f.lift[i] + extra + (alt - under) * free;
            let margin = (0.021 + 0.025 * care) * free;
            f.lift[i] = loft + 0.005 * softplus((margin - loft) / 0.005) * free;
            ground.y_under[i] = under - self.ground[i];
            ground.roughness[i] = ease(pitch.abs() + roll[i].abs() + care * 0.06, 0., 0.135);
            ground.gradient[i] = -pitch.tan() * (1. - free);
            let stance = mix(d["knee"][idx], d["knee"][idx + 2], land) * RAD;
            f.bend[i] += stance * (1. - free) * 0.78 + d["freeKnee"][swing] * RAD * bell * 0.84;
            f.pole[i] += side * 0.058 * bell * care;
        }
        f.lift = smooth(&f.lift, 0.022 * a.p.hz);
        f.bend = smooth(&f.bend, 0.025 * a.p.hz);
        for i in 0..a.n() {
            f.ank[i][1] = sole[i] - self.ground[i] + f.lift[i];
            let bend = limit(f.bend[i], 0.112, 2.28, 0.018);
            f.bend[i] =
                bend - ease(bend, 0.18, 0.69) * self.unload[i] * (0.88 - 0.30 * gate[i]) * 0.595;
            gate[i] *= 0.71;
        }
        f.ank = smooth3(&f.ank, 0.012 * a.p.hz);
        f.explicit = Some(gate);
        f.terrain = Some(ground);
        roll
    }
}

fn prebalance(a: &mut State, path: &Path, feet: &mut [Foot; 2], hip: &[Mat3]) {
    let mut diff = vec![0.; a.n()];
    for i in 0..a.n() {
        let incoming = ease(-path.grade[i], 0.025, 0.297);
        let safe = 0.154 + (0.098 + 0.143 * incoming) * path.care[i];
        let bounds = [0, 1].map(|k| {
            let j = [69, 83][k];
            let f = &mut feet[k];
            let relative = sub(f.ank[i], mv(&hip[i], bone(j)));
            let dx = relative[0] - a.root[i][0];
            let dz = relative[2] - a.root[i][2];
            let minimum = limit(f.bend[i] * 0.712, 0.124, safe, 0.014);
            let approach = ease(f.phase[i], -0.22, -0.118) * (1. - ease(f.phase[i], 0.104, 0.227));
            f.terrain.as_mut().expect("lifted foot").flexion_keep[i] =
                path.care[i] * (0.19 + 0.58 * approach);
            relative[1]
                + (reach_squared(j, minimum) - (dx * dx + dz * dz))
                    .max(0.013)
                    .sqrt()
        });
        diff[i] = a.desired[i] - feet::smoother_min(&bounds, 0.0028);
    }
    let mut lower = feet::soft_envelope(&diff, 0.081 * a.p.hz, 0.008);
    for x in &mut lower {
        *x = 0.0031 * softplus(*x / 0.0031)
    }
    for (y, d) in a.desired.iter_mut().zip(smooth(&lower, 0.044 * a.p.hz)) {
        *y -= d * 0.91
    }
}

fn render(mut a: State, p: Passage<'_>, mut feet: [Foot; 2]) -> pose::Solved {
    let rolls = [p.lift(&a, &mut feet[0], -1.), p.lift(&a, &mut feet[1], 1.)];
    let hip = feet::straight_hip(&a);
    feet::vertical(&mut a, &feet, &hip);
    prebalance(&mut a, p.path, &mut feet, &hip);
    balance::joint_solve(&mut a, &mut feet, &hip);
    for (root, h) in a.root.iter_mut().zip(&p.ground) {
        root[1] += h
    }
    for (f, roll) in feet.iter_mut().zip(&rolls) {
        for (ank, h) in f.ank.iter_mut().zip(&p.ground) {
            ank[1] += h
        }
        let knee = &f.terrain.as_ref().expect("lifted foot").newbend;
        let offset = a.col(|i| {
            let dy = p
                .config
                .surface
                .need_y(f.ank[i], f.yaw[i], f.p[i], f.toe[i], roll[i])
                - f.ank[i][1];
            let support = 1. - ease(f.lift[i], 0.002, 0.035);
            let seed = ease(knee[i], 0.145, 0.63) * ease(f.lock[i], 0.33, 0.97);
            mix(0.0015 * softplus(dy / 0.0015), dy, 0.62 * support * seed)
        });
        for (ank, h) in f.ank.iter_mut().zip(smooth(&offset, 0.029 * a.p.hz)) {
            ank[1] += h
        }
    }
    settle_reach(&mut a, &feet, &hip);
    let mut r = world(a.n());
    for (row, h) in r.iter_mut().zip(hip) {
        row[1] = h
    }
    feet::solve_legs(&a, &feet, &mut r);
    for ((j, f), roll) in [71, 85].into_iter().zip(&feet).zip(&rolls) {
        for i in 0..a.n() {
            let yaw = ry(f.yaw[i]);
            r[i][j] = mul_mat(&yaw, &xyz(f.p[i], 0., roll[i]));
            r[i][j + 1] = mul_mat(&yaw, &xyz(f.toe[i], 0., roll[i]));
        }
    }
    pose::torso(&mut a, &mut r);
    pose::arms(&mut a, &mut r);
    pose::Solved { a, r }
}

pub(super) fn hike(cfg: &Value) -> Result<Vec<Vec<f64>>, AjianError> {
    Ok(trail(cfg)?.0.rows())
}
/// The same walk with a freely following upper body, and its ground.
#[cfg(feature = "skills-terrain")]
pub(super) fn free(
    cfg: &Value,
    follow: &super::skill_stairs::posture::Follow,
) -> Result<(Vec<Vec<f64>>, Value), AjianError> {
    use super::skill_stairs::posture::{adjust, Ground};
    let (mut out, path, surface) = trail(cfg)?;
    let (grade, care) = (&path.grade, &path.care);
    adjust(&out.a, &mut out.r, &Ground::Trail { grade, care }, follow)?;
    Ok((out.rows(), surface.relief()))
}
fn trail(cfg: &Value) -> Result<(pose::Solved, Path, Surface), AjianError> {
    let gait = skill_walk::gait(cfg)?;
    if gait.gait != GaitKind::Walk || !gait.burst.is_empty() || !gait.angles.is_empty() {
        return refuse("Hike requires walking with terrain steering");
    }
    bounded(gait.speed, 0.348, 1.98, "speed")?;
    let distance = field(cfg, "distance", 6.8);
    if !(1.8..55.).contains(&distance) {
        return refuse("Invalid hike distance");
    }
    let check = |key: &str, d, hi| bounded(field(cfg, key, d), 0., hi, key);
    let config = Config {
        distance,
        surface: Surface::new(cfg, gait.seed, distance)?,
        footing: check("footing", 1., 1.)?,
        adaptive: check("adaptive", 1., 1.3)?,
        caution: check("caution", 0.67, 1.)?,
        coordination: check("coordination", 1., 1.28)?,
        energy: field(cfg, "energy", 1.),
        arm: 35. + 53. * check("arms_in", 0., 1.)?,
        descend: check("descend", 1., 1.)?,
    };
    let (mut a, path) = timeline(gait, &config)?;
    let feet = [feet::foot_plan(&a, -1.), feet::foot_plan(&a, 1.)];
    let support = locations(&a, &config, &path, &feet);
    let (ground, unload) = adapt(&mut a, &config, &path, &support);
    let passage = Passage {
        config: &config,
        path: &path,
        support: &support,
        ground,
        unload,
    };
    let out = render(a, passage, feet);
    Ok((out, path, config.surface))
}
