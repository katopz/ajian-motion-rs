//! `movement/stride/changes.py`: non-periodic conditioning of one locomotion
//! solve. The steady generators run at either end of a speed ramp; onset and
//! braking adjust foot support, torso and the arm envelope on separate clocks.

use super::balance::{flight_height, joint_solve};
use super::course::{read_rows, tables};
use super::feet::{foot_plan, rocker, solve_legs, straight_hip, vertical};
use super::pose::{arms, torso, Solved};
use super::signal::{interp, interp3};
use super::stand::{apply_stand, stance_signal};
use super::state::{walk_event, world, Col, Foot, Ramp, State, Stop};
use super::vectors::{
    add, blend, ease, limit, mix, mix3, ry, scale, smooth, smooth3, smoother, softplus, sub, turned,
};
use super::vectors::{xyz, World, RAD};
use crate::linalg::{mul_mat, mv, Mat3, Vec3};

/// `phase.limit` at its default softness.
fn bounded(v: f64, lo: f64, hi: f64) -> f64 {
    limit(v, lo, hi, 0.015)
}

fn peak(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn side_name(s: f64) -> &'static str {
    if s > 0.0 {
        "r_"
    } else {
        "l_"
    }
}

/// `a.<name> = a.<name> + f(i)`, column by column.
fn grow(column: &mut Col, f: impl Fn(usize) -> f64) {
    for (i, v) in column.iter_mut().enumerate() {
        *v += f(i);
    }
}

fn blend_to(column: &mut Col, f: impl Fn(usize) -> (f64, f64)) {
    for (i, v) in column.iter_mut().enumerate() {
        let (goal, w) = f(i);
        *v = mix(*v, goal, w);
    }
}

pub fn coordinate(a: &mut State) {
    let (n, hz) = (a.n(), a.p.hz);
    a.ratio = a
        .ratio
        .iter()
        .map(|v| limit(*v, 0.765, 1.135, 0.02))
        .collect();
    let mut amplitude = vec![1.0; n];
    let mut armsgain = vec![1.0; n];
    let (mut rest, mut look, mut armrest) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut weights, mut stagger) = (vec![0.0; n], vec![0.0; n]);
    // Stance and recovery clocks share a single world-space support point.
    for s in &mut a.stops {
        let clock = |k: Option<usize>, idle: f64| -> Col {
            a.tau
                .iter()
                .map(|u| k.map_or(idle, |k| u - a.ramps[k].k))
                .collect()
        };
        s.breakin = clock(s.before, 50.0);
        s.launch = clock(s.after, -50.0);
        let landing = s.before.map_or(0.0, |k| a.ramps[k].drive);
        let leaving = s.after.map_or(0.0, |k| a.ramps[k].drive);
        for i in 0..n {
            let (d, g) = (s.breakin[i], s.launch[i]);
            let idle = ease(d, -0.19, 1.41) * (1.0 - ease(g, -1.41, 0.38));
            let arm_idle = ease(d, -0.29 + 0.43 * landing, 1.71 + 0.53 * landing)
                * (1.0 - ease(g, -1.23 - 0.388 * leaving, 0.49 - 0.563 * leaving));
            amplitude[i] *= 1.0 - idle;
            armsgain[i] *= 1.0 - arm_idle;
            rest[i] += smoother(d, 0.57, 1.84) * (1.0 - smoother(g, -1.72, -0.51));
            armrest[i] += smoother(d, 0.64 + 0.377 * landing, 1.87 + 0.38 * landing)
                * (1.0 - smoother(g, -1.32 - 0.26 * leaving, -0.47 - 0.28 * leaving));
            look[i] += smoother(d, 0.57, 1.82) * (1.0 - smoother(g, -2.11, -1.15));
            weights[i] += -s.sign * 0.022 * ease(d, -1.0, 0.11) * (1.0 - ease(g, 0.21, 1.06));
            stagger[i] += s.sign * s.bias * ease(d, -0.95, 0.16) * (1.0 - ease(g, 0.34, 1.08));
        }
        // Reactions reach their extrema around maximum foot separation.
        for k in [s.before, s.after].into_iter().flatten() {
            let rib = &mut a.ramps[k];
            let since: Col = a.t.iter().map(|t| t - rib.tm).collect();
            rib.m = read_rows(
                tables().text("body"),
                tables().vec("offset"),
                &rib.raw,
                &since,
            );
            rib.d = a.tau.iter().map(|u| u - rib.k).collect();
            rib.walk = walk_event(rib.way < 0.0, rib.hi.min(1.68), &rib.d);
        }
    }
    let idle: Col = amplitude.iter().map(|v| 1.0 - v).collect();
    a.y.edit("hip_yaw", |i, v| {
        amplitude[i] * v + 0.36 * stagger[i] * idle[i]
    });
    a.y.edit("chest_yaw", |i, v| {
        amplitude[i] * v + 0.13 * stagger[i] * idle[i]
    });
    a.y.edit("hip_roll", |i, v| {
        amplitude[i] * v + weights[i] * 1.1 * idle[i]
    });
    a.y.edit("chest_roll", |i, v| {
        amplitude[i] * v - weights[i] * 0.74 * idle[i]
    });
    a.y.edit("side_bend", |i, v| {
        amplitude[i] * v - weights[i] * 0.84 * idle[i]
    });
    a.y.edit("neckx", |i, v| amplitude[i] * v);
    a.y.edit("pitch", |i, v| {
        mix(-0.018 + 0.01 * (1.545 * a.t[i]).sin(), v, amplitude[i])
    });
    if !a.stops.is_empty() {
        let stance = a.p.course.as_ref().expect("a course").stance;
        let signal = stance_signal(&a.t, a.p.seed, stance, &stagger, &weights, a.p.life * 0.87);
        blend_to(&mut a.sway, |i| (signal["weight"][i], idle[i]));
        blend_to(&mut a.depth, |i| (signal["depth"][i] - 0.04, idle[i]));
        apply_stand(a, signal, &rest, look);
    }
    a.vertical = a.col(|i| a.vertical[i] * amplitude[i]);
    a.bias = a.col(|i| a.bias[i] * amplitude[i]);
    a.walkweight = amplitude;
    a.armlife = armsgain;
    a.armrest = Some(armrest);
    for column in [
        &mut a.lean_w,
        &mut a.lean_f,
        &mut a.lean_rib,
        &mut a.low_hip,
        &mut a.forward_support,
    ] {
        *column = vec![0.0; n];
    }
    let ramps = std::mem::take(&mut a.ramps);
    for r in &ramps {
        react(a, r);
    }
    for i in 0..n {
        let w = a.lean_w[i].max(0.0001);
        a.lean_f[i] /= w;
        a.lean_rib[i] /= w;
        a.lean_w[i] = a.lean_w[i].min(1.0);
    }
    let mut stops = std::mem::take(&mut a.stops);
    for st in stops.iter_mut().filter(|st| st.warm > 0.0001) {
        carry(a, st, &ramps);
    }
    a.forward_support = smooth(&a.forward_support, hz * 0.069);
    // The skills controller keeps the measured rebound through braking.
    if !a.p.is_skill() {
        // Dissipate the short rebound at the last support, pelvis only: timing,
        // travel and support centres stay independent of the upper body.
        let mut braking = vec![0.0f64; n];
        for before in stops.iter().filter_map(|s| s.before) {
            let before = &ramps[before];
            for (b, t) in braking.iter_mut().zip(&a.t) {
                let age = t - before.tm;
                *b = b.max(
                    ease(age, -0.682, -0.211) * (1.0 - ease(age, 0.119, 0.531)) * before.drive,
                );
            }
        }
        if braking.iter().any(|b| *b != 0.0) {
            for column in [&mut a.depth, &mut a.sway] {
                let calm = smooth(column, 0.18 * hz);
                blend_to(column, |i| (calm[i], braking[i]));
            }
        }
    }
    a.ramps = ramps;
    a.stops = stops;
    a.root = (0..n)
        .map(|i| add(a.path[i], turned(&a.r[i], a.sway[i], 0.0, a.depth[i])))
        .collect();
}

/// One ramp's body reaction. For walking the established measured limits stay;
/// slowdowns that keep the gait mode carry less.
fn react(a: &mut State, r: &Ramp) {
    let n = a.n();
    let f = r.drive;
    let sharp = a.p.course.as_ref().expect("a course").sharp;
    let gain = ease(r.hi - r.lo, 0.32, 1.89) * (0.79 + 0.29 * sharp);
    let (mut active, mut target, mut rib, mut hp) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    if r.stopped {
        let (w, init) = (&r.m, r.way > 0.0);
        let mut reaction = vec![0.0; n];
        for i in 0..n {
            let d = r.d[i];
            let gate = ease(d, -1.96, -0.58) * (1.0 - ease(d, 0.6, 2.22));
            active[i] = gate * f * gain;
            let bell = |centre: f64, width: f64| {
                (-(((d - centre) / width) * ((d - centre) / width))).exp()
            };
            let (shift, base);
            if init {
                shift = -r.s * 0.044 * bell(-0.995, 0.44) + r.s * 0.018 * bell(0.22, 0.54);
                reaction[i] = ease(d, -1.48, -0.46) * (1.0 - ease(d, 0.36, 1.45));
                base = 2.42 * RAD + 0.56 * r.walk["pitch"][i];
                target[i] = limit(0.89 * w["pitch"][i] + 0.067, 0.028, 0.696, 0.013);
                rib[i] = bounded(0.71 * w["rib_pitch"][i] + 0.047, 0.118, 0.889);
                hp[i] = 0.83 * w["hip_pitch"][i] + 0.021;
                let early = ease(d, -1.20, -0.45) * (1.0 - ease(d, -0.09, 0.49));
                a.bias[i] -= 0.008 * early * f;
                a.eyes[i] += 0.021 * reaction[i];
            } else {
                shift = r.s * 0.031 * bell(0.39, 0.54) - r.s * 0.018 * bell(1.32, 0.53);
                reaction[i] = ease(d, -0.92, -0.23) * (1.0 - ease(d, 0.35, 1.52));
                base = -1.43 * RAD + 0.45 * r.walk["pitch"][i];
                target[i] = bounded(0.92 * w["pitch"][i] + 0.011, -0.226, 0.33);
                rib[i] = bounded(0.64 * w["rib_pitch"][i] + 0.024, -0.141, 0.495);
                hp[i] = 0.84 * w["hip_pitch"][i];
                // Seat the hips as the front foot takes load. The following
                // step is a catch, not a restart of the walking cycle.
                let pressure = ease(d, -1.52, -0.34) * (1.0 - ease(d, 0.28, 1.49));
                a.bias[i] -= 0.014 * pressure * f;
                a.eyes[i] += 0.048 * pressure;
            }
            a.sway[i] += shift * mix(0.91, 0.76, f);
            a.extra_lean[i] += base * reaction[i] * (1.0 - f);
            a.pose_lead[i] += 0.31 * r.s * r.walk["chest"][i] * reaction[i] * (1.0 - f);
            a.forward_support[i] += f * gate * limit(w["az0"][i] + 0.105 * f, -0.139, 0.23, 0.022);
            a.low_hip[i] += active[i] * limit(0.878 - w["hipY"][i], 0.004, 0.168, 0.009);
            a.upper_swing[i] -= 0.073 * reaction[i] * f * r.way;
        }
        // Let the arm opposing the leading leg prepare first. Keep phase
        // timing on through-strides.
        for s in [-1.0, 1.0] {
            let (own, source) = (side_name(s), if s == r.s { "r_" } else { "l_" });
            for key in ["up_arm", "fore", "out_arm", "out_fore"] {
                let measured = w.get(&format!("{source}{key}"));
                a.y.edit(&format!("{own}{key}"), |i, v| {
                    let d = r.d[i];
                    let onset = if init {
                        ease(d, -1.54, -0.83) * (1.0 - ease(d, 0.115, 1.038)) * f * 0.604
                    } else {
                        ease(d, -0.64, 0.04) * (1.0 - ease(d, 0.838, 1.82)) * f * 0.573
                    };
                    mix(v, measured.map_or(v * 0.86, |m| m[i]), onset * gain)
                });
            }
        }
    } else {
        // Continuous walk/run or burst crossover. The mean response lives on
        // the pace clock; this change has no foot phase.
        let w = &r.p;
        let keep = 1.0 - 0.36 * ease(r.lo, 1.93, 3.62);
        for i in 0..n {
            target[i] = bounded(0.854 * w["pitch"][i] + 0.038, -0.168, 0.605);
            hp[i] = 0.82 * w["hip_pitch"][i];
            rib[i] = bounded(0.70 * w["rib_pitch"][i] + 0.037, -0.17, 0.82);
            active[i] = r.gate[i] * keep * gain * f;
            a.forward_support[i] +=
                active[i] * limit(w["az0"][i] + 0.091, -0.115, 0.16, 0.018) * 0.64;
            a.low_hip[i] += active[i] * 0.61 * bounded(0.864 - w["hipY"][i], 0.0, 0.137);
        }
    }
    for i in 0..n {
        let active = limit(active[i], 0.0, 1.0, 0.011) * ease(active[i], 0.0, 0.072);
        let hip0 = -0.042 + 0.146 * a.runs[i] + a.add_hip_pitch[i];
        a.add_hip_pitch[i] += active * (hp[i] - hip0);
        a.lean_f[i] += active * target[i];
        a.lean_rib[i] += active * rib[i];
        a.lean_w[i] += active;
    }
}

/// Readiness over a short stop, conditioned on the next action in the plan.
fn carry(a: &mut State, s: &mut Stop, ramps: &[Ramp]) {
    let (i, j) = (
        &ramps[s.before.expect("warm stop")],
        &ramps[s.after.expect("warm stop")],
    );
    let t = a.t.clone();
    let z: Col = t
        .iter()
        .map(|&t| smoother(t, i.tm - 0.025, j.tm + 0.012))
        .collect();
    let gate: Col = t
        .iter()
        .map(|&t| {
            ease(t, i.tm - 0.013, i.tm + 0.273)
                * (1.0 - ease(t, j.tm - 0.25, j.tm + 0.032))
                * s.warm
        })
        .collect();
    // A neutral ready pose between the catch and the load.
    let gap = |key: &str| {
        let prev = interp(i.tm + 0.216, &t, &i.m[key]);
        let next = interp(j.tm - 0.227, &t, &j.m[key]);
        move |z: f64| mix(prev, next, 0.26 + 0.58 * z)
    };
    let (pitch, rib, hip, height) = (
        gap("pitch"),
        gap("rib_pitch"),
        gap("hip_pitch"),
        gap("hipY"),
    );
    blend_to(&mut a.lean_f, |k| {
        (bounded(pitch(z[k]) + 0.033, 0.092, 0.404), gate[k])
    });
    blend_to(&mut a.lean_rib, |k| {
        (bounded(rib(z[k]) * 0.625 + 0.022, 0.158, 0.588), gate[k])
    });
    blend_to(&mut a.lean_w, |k| (1.0, gate[k]));
    blend_to(&mut a.add_hip_pitch, |k| {
        (0.042 + hip(z[k]) * 0.84, gate[k])
    });
    blend_to(&mut a.low_hip, |k| {
        (bounded(0.920 - height(z[k]), 0.067, 0.144), gate[k])
    });
    grow(&mut a.bias, |k| -0.025 * gate[k]);
    let swing = s.redirect;
    let look: Col = t
        .iter()
        .map(|&t| ease(t, i.tm - 0.133, s.at + 0.03) * (1.0 - ease(t, s.at, j.tm + 0.155)))
        .collect();
    grow(&mut a.gaze_lead, |k| 0.335 * s.warm * swing * look[k]);
    grow(&mut a.pose_lead, |k| 0.164 * s.warm * swing * look[k]);
    grow(&mut a.extra_yaw, |k| 0.063 * s.warm * swing * look[k]);
    let armrest = a.armrest.as_mut().expect("set by coordinate");
    for (k, v) in armrest.iter_mut().enumerate() {
        *v *= 1.0 - gate[k] * 0.943;
    }
    for (k, v) in a.head_idle.iter_mut().enumerate() {
        *v *= 1.0 - gate[k] * 0.872;
    }
    blend_to(&mut a.armlife, |k| (0.943, gate[k]));
    grow(&mut a.eyes, |k| gate[k] * 0.046);
    grow(&mut a.sway, |k| gate[k] * i.s * 0.032 * (1.0 - z[k] * 1.82));
    grow(&mut a.depth, |k| gate[k] * 0.033 * (z[k] - 0.63));
    grow(&mut a.pose_lead, |k| {
        i.s * gate[k] * 0.111 * (1.0 - 1.74 * z[k])
    });
    grow(&mut a.extra_roll, |k| i.s * gate[k] * 0.048 * (z[k] - 0.52));
    for side in [-1.0, 1.0] {
        let q0 = if side == i.s { "r_" } else { "l_" };
        let q1 = if side == j.s { "r_" } else { "l_" };
        for stage in ["up_arm", "fore", "out_arm"] {
            let before = interp(i.tm + 0.243, &t, &i.m[&format!("{q0}{stage}")]);
            let after = interp(j.tm - 0.34, &t, &j.m[&format!("{q1}{stage}")]);
            a.y.edit(&format!("{}{stage}", side_name(side)), |k, v| {
                let (t, z) = (t[k], z[k]);
                let src = mix(before, after, smoother(t, i.tm + 0.073, j.tm - 0.208));
                let src = match stage {
                    "up_arm" => {
                        src - (0.067 + 0.103 * ease(t, i.tm + 0.03, s.at + 0.13))
                            - i.s * side * 0.255 * (1.0 - 1.81 * z)
                            + side * 0.123 * look[k] * swing
                    }
                    "fore" => {
                        src * 0.872
                            + 0.115
                            + side * 0.105 * look[k] * swing
                            + 0.076 * (std::f64::consts::PI * z).sin()
                            - i.s * side * (0.291 - 0.619 * z)
                    }
                    _ => bounded(src + 0.114 * (look[k] * swing).abs() + 0.094, 0.236, 0.521),
                };
                mix(v, src, gate[k] * 0.965)
            });
        }
    }
    s.engage = Some(gate);
}

/// The lumbar and neck contribution of a ramp once the pelvis lean is known.
fn response(a: &State, r: &mut World) {
    if peak(&a.lean_w) < 1.0e-4 {
        return;
    }
    for (i, r) in r.iter_mut().enumerate() {
        let (w, h) = (a.lean_w[i], a.h[i]);
        let hip = -0.042 + 0.146 * a.runs[i] + a.add_hip_pitch[i];
        let offset = limit(
            (a.lean_f[i] - 0.055 - 0.55 * hip) / 0.45,
            -0.43,
            1.00,
            0.023,
        );
        let twist = a.y["chest_yaw"][i] + a.pose_lead[i];
        let left = a.y["hip_yaw"][i] + a.extra_yaw[i];
        let z = a.y["hip_roll"][i] + a.extra_roll[i];
        let lean = 0.84 * a.y["side_bend"][i] + a.extra_side[i];
        let roll = a.y["chest_roll"][i] + a.tilt_corr[i];
        let rib = a.lean_rib[i];
        let toward = |yaw: f64, x: f64, z: f64| mul_mat(&ry(yaw), &xyz(x, 0.0, z));
        let back = toward(
            h + mix(left, twist, 0.61),
            offset,
            bounded((-lean - 0.49 * z) / 0.51, -0.48, 0.48),
        );
        r[2] = blend(&r[2], &back, w * 0.92);
        r[3] = blend(
            &r[3],
            &toward(h + 0.94 * twist, rib, 0.74 * roll - 0.18 * lean),
            w * 0.83,
        );
        for (j, s) in [(6, -1.0), (32, 1.0)] {
            r[j] = blend(&r[j], &toward(h + twist - 0.015 * s, rib, roll), w * 0.83);
        }
        // Keep attention on the continuation of the path and soften the neck at lift.
        let neck = toward(
            h + 0.89 * a.gaze_lead[i] + twist * 0.25,
            0.45 * rib + 0.018,
            0.34 * roll,
        );
        r[4] = blend(&r[4], &neck, w * 0.75);
    }
}

/// Replace the stance shoe and its neighbouring free swing in one solve.
#[allow(clippy::too_many_arguments)]
fn blend_stance(
    a: &State,
    f: &mut Foot,
    event: &Ramp,
    spot: Vec3,
    yaw0: f64,
    mask: &[f64],
    s: f64,
) {
    let first = s == event.s;
    let init = event.way > 0.0;
    let high = event.drive;
    let (act, walk) = (&event.m, &event.walk);
    // The first free step and last short follow step have a single fixed
    // neighbouring contact, on one clock for either lead.
    let free = init == first;
    let moment = event.k + if init { 0.39 } else { -0.615 };
    let anchor = interp3(moment, &a.tau, &f.anchor);
    let heading1 = interp(moment, &a.tau, &f.yaw);
    let explicit = f.explicit.as_mut().expect("set by shoe");
    for i in 0..a.n() {
        let d = event.d[i];
        let (mixw, roll, toe, lift);
        let (mut heading, mut grounded, mut goal) = (yaw0, 1.0, spot);
        if free {
            let (x, loft, transit);
            if init {
                let measured = smoother(d, -1.035 + 0.081 * high, -0.044 + 0.134 * high);
                let progress = mix(walk["progress"][i], measured, high);
                let progress = limit(progress, 0.0, 1.0, 0.005) * ease(progress, 0.0, 0.052);
                x = mix(progress, 1.0, ease(d, -0.113, 0.1));
                mixw = mask[i] * (1.0 - ease(d, 0.167, 0.452));
                let swing = ease(d, -1.28, -0.66) * (1.0 - ease(d, -0.08, 0.177));
                roll = mix(walk["rtoe"][i], act["r_footp"][i], high) * swing;
                toe = roll * (0.49 + 0.13 * high);
                loft = mix(walk["flight"][i], act["r_h"][i], high) * swing;
                transit = 0.082;
            } else {
                let measured = smoother(d, -0.188 + 0.018 * high, 0.968 - 0.016 * high);
                let progress = mix(walk["progress"][i], measured, high);
                let progress = progress * ease(progress, 0.0, 0.052);
                let progress = mix(progress, 1.0, ease(progress, 0.82, 0.992));
                x = 1.0 - mix(progress, 1.0, ease(d, 0.64, 1.04));
                mixw = mask[i] * ease(d, -0.69, -0.39);
                let swing = ease(d, -0.47, -0.027) * (1.0 - ease(d, 0.64, 1.14));
                roll = mix(walk["ltoe"][i], act["l_footp"][i] * 0.843, high) * swing;
                toe = roll * (0.62 + 0.12 * high);
                loft = mix(walk["flight"][i], act["l_h"][i], high) * swing;
                transit = 0.059;
            }
            let travel = scale(sub(anchor, spot), x);
            let flex = 4.0 * x * (1.0 - x);
            let loft = limit(loft, 0.0, 0.13, 0.003) * ease(flex, 0.0, 0.124);
            let raised = (0.022 * flex).max(mix(loft, transit * flex, 0.43 * high));
            let clearance = (0.016 + high * 0.008) * ease(flex, 0.011, 0.231);
            lift =
                raised + 0.0032 * softplus((clearance - raised) / 0.0032) * ease(flex, 0.0, 0.022);
            heading = mix(yaw0, heading1, x) + 0.034 * s * flex;
            grounded = 1.0 - ease(flex, 0.012, 0.192);
            goal = add(
                goal,
                add(travel, turned(&ry(heading), s * 0.025 * flex, 0.0, 0.0)),
            );
        } else if init {
            // The rear support rotates over its ball. Wait until the loaded shoe
            // has rolled forward to hand it to the first free running swing.
            let late = 1.0 - high;
            mixw = mask[i] * (1.0 - ease(d, -0.094 + 0.12 * late, 0.591 + 0.126 * late));
            roll = mix(walk["ltoe"][i], act["l_footp"][i], high) * ease(d, -0.899, -0.11);
            toe = roll * (0.109 + 0.205 * ease(d, -0.25, 0.16));
            lift = mix(walk["lift_l"][i], act["l_h"][i], high).max(0.0) * ease(d, -0.134, 0.242);
        } else {
            // The front braking shoe moves into a fixed support and stays there
            // through the brief recovery. A backward pitch contacts at the heel.
            mixw = mask[i] * ease(d, -0.615, -0.018);
            roll = mix(walk["rtoe"][i], act["r_footp"][i], high) * (1.0 - ease(d, 0.006, 0.246));
            toe = roll * 0.82;
            lift = mix(walk["lift_r"][i], act["r_h"][i], high).max(0.0)
                * (1.0 - ease(d, -0.42, -0.016));
        }
        let (h, z) = rocker(&a.p, roll, toe);
        let mut ank = add(goal, turned(&ry(heading), 0.0, 0.0, z));
        ank[1] = lift + h;
        f.ank[i] = mix3(f.ank[i], ank, mixw);
        explicit[i] = explicit[i].max(mixw);
        for (column, value) in [
            (&mut f.p, roll),
            (&mut f.toe, toe),
            (&mut f.yaw, heading),
            (&mut f.lift, lift),
            (&mut f.lock, grounded),
            (&mut f.pole, 0.091 * s),
        ] {
            column[i] = mix(column[i], value, mixw);
        }
    }
}

fn shoe(a: &State, s: f64) -> Foot {
    let hz = a.p.hz;
    let mut f = foot_plan(a, s);
    f.explicit = Some(vec![0.0; a.n()]);
    // Adjust swing and contact together. A planted foot uses one constant
    // spatial correction evaluated at its own load centre.
    let stamp = a.col(|i| a.phi[i] - f.phase[i] + 0.18);
    let shift: Vec<Vec3> = (0..a.n())
        .map(|i| turned(&a.r[i], 0.0, 0.0, a.forward_support[i]))
        .collect();
    let fixed = a.at3(&shift, &stamp);
    for i in 0..a.n() {
        f.ank[i] = add(f.ank[i], mix3(shift[i], fixed[i], f.lock[i]));
        f.anchor[i] = add(f.anchor[i], fixed[i]);
        f.anchor[i][1] = 0.0;
    }
    for st in &a.stops {
        let spot = [
            s * 0.5 * st.width,
            0.0,
            -0.038 + s * st.sign * 0.5 * st.bias,
        ];
        let mark = add(st.pos, mv(&ry(st.h), spot));
        let yaw0 = st.h + 0.111 * s - 0.038 * st.sign;
        // The two operators overlap only while both are exactly the shared
        // footprint; any residual of the old cycle would be a ghost step.
        if let Some(e) = st.before {
            let body = a.col(|i| 1.0 - ease(st.launch[i], -1.49, -1.15));
            blend_stance(a, &mut f, &a.ramps[e], mark, yaw0, &body, s);
        }
        if let Some(e) = st.after {
            let rear = a.col(|i| ease(st.breakin[i], 1.04, 1.407));
            blend_stance(a, &mut f, &a.ramps[e], mark, yaw0, &rear, s);
        }
        // Before leaving, and once settled, use the stance field that
        // generated the quiet body.
        let quiet = &a.rest_signal.as_ref().expect("a stop stands")
            [if s > 0.0 { "r_knee" } else { "l_knee" }];
        for i in 0..a.n() {
            let (d, g) = (st.breakin[i], st.launch[i]);
            let inside = ease(d, -0.96, 1.22) * (1.0 - ease(g, -1.18, 0.63));
            let mut knee = quiet[i];
            if let Some(engage) = &st.engage {
                let ready = 0.924 + 0.196 * s * st.sign * (1.0 - 2.0 * ease(d, 0.51, 2.52));
                knee = mix(knee, ready, engage[i]);
            }
            f.bend[i] = mix(f.bend[i], knee, inside);
        }
        for e in [st.before, st.after]
            .into_iter()
            .flatten()
            .map(|k| &a.ramps[k])
        {
            let i = if e.s == s { "r" } else { "l" };
            let (walk, act) = (&e.walk[&format!("{i}knee")], &e.m[&format!("{i}_knee")]);
            let onset = e.way > 0.0;
            let w0 = if e.drive > 0.5 { 0.80 } else { 0.93 };
            for (k, bend) in f.bend.iter_mut().enumerate() {
                let v = e.d[k];
                let m = if onset {
                    ease(v, -1.46, -0.73) * (1.0 - ease(v, 0.21, 1.24))
                } else {
                    ease(v, -1.63, -0.68) * (1.0 - ease(v, 0.63, 1.63))
                };
                *bend = mix(*bend, mix(walk[k], act[k], e.drive), m * w0);
            }
        }
    }
    f.ank = smooth3(&f.ank, 0.014 * hz);
    f.p = smooth(&f.p, 0.011 * hz);
    f.toe = smooth(&f.toe, 0.012 * hz);
    f.bend = smooth(&f.bend, 0.014 * hz);
    f
}

pub fn finish(a: State) -> Solved {
    finish_with_feet(a).0
}

pub(super) fn finish_with_feet(a: State) -> (Solved, [Foot; 2]) {
    finish_around(a, |_, _| {}, |a, feet, hip, _| joint_solve(a, feet, hip))
}

/// `finish` with its own swing and height: `swing` edits the planned feet, and
/// `load` settles `a.desired` and the knees under the highest reachable pelvis.
pub(super) fn finish_around(
    mut a: State,
    swing: impl FnOnce(&State, &mut [Foot; 2]),
    load: impl FnOnce(&mut State, &mut [Foot; 2], &[Mat3], &[f64]),
) -> (Solved, [Foot; 2]) {
    let mut feet = [shoe(&a, -1.0), shoe(&a, 1.0)];
    swing(&a, &mut feet);
    let hip = straight_hip(&a);
    let mut r = world(a.n());
    for (r, hip) in r.iter_mut().zip(&hip) {
        r[1] = *hip;
    }
    let over = vertical(&mut a, &feet, &hip);
    let top = a.col(|i| a.desired[i] - over[i]);
    // Bias the mean, keep the phase-dependent compression and flight.
    let mean = smooth(&a.desired, a.p.hz * 0.108);
    a.desired = a.col(|i| {
        let aim = 0.885 - a.low_hip[i];
        a.desired[i] + a.lean_w[i] * limit(aim - mean[i], -0.089, 0.082, 0.016) * 0.63
    });
    load(&mut a, &mut feet, &hip, &top);
    solve_legs(&a, &feet, &mut r);
    torso(&mut a, &mut r);
    response(&a, &mut r);
    arms(&mut a, &mut r);
    if let Some(power) = a.power.as_ref().filter(|_| !a.p.is_skill()) {
        let rise = flight_height(&a.root, &r, power, a.p.hz);
        for (root, rise) in a.root.iter_mut().zip(rise) {
            root[1] += rise;
        }
    }
    (Solved { a, r }, feet)
}
