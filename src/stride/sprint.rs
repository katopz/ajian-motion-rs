//! `movement/stride/sprint.py`: the forward-driving stride, a family of its
//! own next to a relaxed fast run, on the shared stride clock.

use super::kernels::combine;
use super::running::Sheet;
use super::signal::{harmonics, interpolate, time_noise};
use super::state::{Channels, Col, Gait, GaitKind, State};
use super::vectors::{ease, leg, limit, mix, smoother};
use super::weights::group;
use crate::rng::Generator;

/// How much of the sprint family is asked for at each time.
pub fn request(p: &Gait, t: &[f64], v: &[f64]) -> Col {
    let base = if p.gait == GaitKind::Sprint { 1.0 } else { 0.0 };
    interpolate(t, &p.burst, base)
        .iter()
        .zip(v)
        .map(|(u, v)| u.clamp(0.0, 1.0) * smoother(*v, 0.64, 2.85))
        .collect()
}

pub(super) fn template(v: &[f64], drive: &[f64], phi: &[f64]) -> Channels {
    let d = group("sprint");
    let data = d.arr("data");
    let h = (data.shape[2] - 1) / 2;
    let mut sheet = Sheet::new(d.vec("speed"), d.vec("drive"), &data.data);
    let rows: Vec<Col> = (0..v.len())
        .map(|i| combine(&harmonics(phi[i], h), &sheet.at(v[i], drive[i])))
        .collect();
    Channels::from_rows(d.text("names"), &rows)
}

pub fn stride(a: &mut State) {
    let v = a.pace_v.clone();
    let mut rng = Generator::from_seed(99117 + a.p.seed);
    let ask = request(&a.p, &a.t, &a.v);
    let driven = a.col(|i| a.runs[i] * ask[i]);
    let noise = time_noise(&a.t, &mut rng, 0.68, 0.122, 0.0);
    let energy =
        a.col(|i| 0.99 + 0.33 * smoother(v[i], 3.7, 5.72) + a.p.effort + noise[i] * a.p.life);
    let sample = template(&v, &energy, &a.phi);
    let old = &mut a.y;
    for (key, weight) in [
        ("hip_yaw", 0.79),
        ("hip_roll", 0.84),
        ("chest_yaw", 0.84),
        ("chest_roll", 0.94),
        ("side_bend", 0.89),
        ("neckx", 0.77),
    ] {
        let new = &sample[key];
        old.edit(key, |i, y| mix(y, new[i], driven[i] * weight));
    }
    let leg = leg();
    for l in ["l_", "r_"] {
        let name = |k: &str| format!("{l}{k}");
        for (k, weight) in [
            ("knee", 0.807),
            ("footp", 0.63),
            ("pole", 0.47),
            ("az", 0.32),
            ("ay", 0.54),
            ("alpha", 0.6),
            ("hip_knee", 0.7),
        ] {
            let (new, base) = (&sample[&name(k)], &sample["base"]);
            old.edit(&name(k), |i, y| {
                let goal = match k {
                    "pole" => limit(new[i], -0.166, 0.307, 0.041),
                    // Floor and hip heights are the recorded actor's: take
                    // only the change in clearance.
                    "ay" => new[i] - (base[i] - 0.81) / leg * 0.15,
                    _ => new[i],
                };
                mix(y, goal, driven[i] * weight)
            });
        }
        let (ua, fore) = (&sample[&name("up_arm")], &sample[&name("fore")]);
        // The shoulder and elbow drive the backward extension; the elbow
        // never inverts when the forearm drops behind the waist.
        const MEAN: f64 = -0.717;
        let arms = |i: usize| {
            let squeeze = limit(1.105 + 0.077 * (energy[i] - 0.9), 0.89, 1.18, 0.015);
            let push = limit(MEAN + (ua[i] - MEAN) * squeeze, -2.04, 0.684, 0.065);
            let recover = limit(0.69 + (fore[i] - 0.69) * squeeze, push + 0.43, 2.454, 0.057);
            (push, recover)
        };
        old.edit(&name("up_arm"), |i, y| mix(y, arms(i).0, driven[i] * 0.955));
        old.edit(&name("fore"), |i, y| mix(y, arms(i).1, driven[i] * 0.947));
        let out = &sample[&name("out_arm")];
        old.edit(&name("out_arm"), |i, y| {
            mix(y, out[i] * 0.89 + 0.017, driven[i] * 0.73)
        });
        for (k, weight) in [("out_fore", 0.81), ("bend", 0.822)] {
            let new = &sample[&name(k)];
            old.edit(&name(k), |i, y| mix(y, new[i], driven[i] * weight));
        }
    }
    a.power = Some(driven);
    a.sprint = sample;
    a.strength = energy;
    if a.p.power_gain > 0.0 {
        push_off(a);
    }
}

pub fn align_trunk(a: &mut State) {
    let Some(r) = a.power.clone() else { return };
    // The pelvis shares the pitch with the lumbar chain, or only the
    // shoulders would bring the hands forward.
    let hip = &a.sprint["hip_pitch"];
    let pitch = a.col(|i| a.add_hip_pitch[i] + (limit(hip[i], 0.155, 0.57, 0.013) - 0.104) * r[i]);
    let bias = a.col(|i| a.bias[i] - 0.008 * r[i]);
    let height = &a.sprint["height"];
    let leg = leg();
    let vertical = a.col(|i| mix(a.vertical[i], height[i] * leg, 0.54 * r[i]));
    (a.add_hip_pitch, a.bias, a.vertical) = (pitch, bias, vertical);
}

/// `upper`: forward lean spread over both spine links, as `[fwd, mid, chest]`.
/// Only for a state with `power`.
pub fn upper(a: &State, fwd: Col, mid: Col, chest: Col) -> [Col; 3] {
    let y = &a.sprint;
    let w = a.power.as_ref().expect("a sprint");
    let mut out = [fwd, mid, chest];
    for i in 0..a.n() {
        let hp = -0.042 + 0.146 * a.runs[i] + a.add_hip_pitch[i];
        let mass = limit(y["pitch"][i] + 0.015, 0.276, 0.675, 0.031);
        let lean = a.extra_lean[i];
        let target = (mass - 0.055 - 0.553 * hp) / 0.447;
        let rib = 0.877 * y["rib_pitch"][i] + 0.097 * y["pitch"][i] + 0.45 * lean;
        out[0][i] = mix(out[0][i], mass + 0.65 * lean, w[i]);
        out[1][i] = mix(
            out[1][i],
            limit(target + lean * 1.32, 0.205, 1.08, 0.03),
            w[i],
        );
        out[2][i] = mix(out[2][i], limit(rib, 0.265, 0.91, 0.025), w[i]);
    }
    out
}

/// Rows of the seven palm values, blended to the sprint's own.
pub fn hands(a: &State, right: bool, values: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let side = if right { "r_" } else { "l_" };
    let learned = ["medial", "dorsal", "pronation", "wx", "wy", "wz", "curl"]
        .map(|k| &a.sprint[&format!("{side}{k}")]);
    let power = a.power.as_ref().expect("a sprint");
    let blend = |(i, row): (usize, Vec<f64>)| {
        row.iter()
            .zip(&learned)
            .map(|(p, l)| mix(*p, l[i], power[i] * 0.916))
            .collect()
    };
    values.into_iter().enumerate().map(blend).collect()
}

/// Stronger excursions at high exertion; the phase stays free.
fn push_off(a: &mut State) {
    let (d, g) = (group("push"), group("sprint"));
    let v = a.pace_v.clone();
    let drive = &a.strength;
    let n = a.n();
    let rows = |knots: [&[f64]; 2], x: [&[f64]; 2], table: &[f64]| -> Vec<Col> {
        let mut sheet = Sheet::new(knots[0], knots[1], table);
        (0..n).map(|i| sheet.at(x[0][i], x[1][i])).collect()
    };
    let effort = vec![a.p.effort; n];
    let targets = rows(
        [d.vec("speed"), d.vec("taste")],
        [&v, &effort],
        d.vec("limits"),
    );
    let origin = rows([g.vec("speed"), g.vec("drive")], [&v, drive], d.vec("base"));
    let keys = d.text("names");
    let gain = a.p.power_gain;
    let power = a.power.as_ref().expect("a sprint");
    let mask: Col = power.iter().map(|p| p * gain).collect();
    let adjust = |signal: &[f64], key: &str, neg: f64, pos: f64, radius: f64| -> Col {
        let k = keys.iter().position(|n| n == key).expect("push channel");
        (0..n)
            .map(|i| {
                let (u, v) = (origin[i][2 * k], origin[i][2 * k + 1]);
                let w = limit((signal[i] - u) / (v - u).max(0.025), 0.0, 1.0, 0.022);
                let lower = radius * ((targets[i][2 * k] - u) / radius).tanh();
                let upper = radius * ((targets[i][2 * k + 1] - v) / radius).tanh();
                (1.0 - w) * (1.0 - w) * lower * neg + w * w * upper * pos
            })
            .collect()
    };
    let (y, f) = (&mut a.sprint, &mut a.y);
    for (key, k) in [("chest_roll", 0.73), ("side_bend", 0.28)] {
        let change = adjust(&y[key], key, k, k, 0.15);
        f.edit(key, |i, x| x + mask[i] * change[i]);
    }
    for (key, neg, pos, radius) in [
        ("hip_pitch", 0.31, 0.24, 0.112),
        ("rib_pitch", 0.24, 0.66, 0.23),
    ] {
        let change = adjust(&y[key], key, neg, pos, radius);
        y.edit(key, |i, x| x + gain * change[i]);
    }
    for (offset, prefix) in [(0.50, "l_"), (0.0, "r_")] {
        let name = |k: &str| format!("{prefix}{k}");
        let phi: Col = a
            .phi
            .iter()
            .map(|p| (p + offset - 0.146).rem_euclid(1.0) + 0.146)
            .collect();
        let rising: Col = phi
            .iter()
            .map(|p| smoother(*p, 0.276, 0.472) * (1.0 - smoother(*p, 0.777, 1.047)))
            .collect();
        let early: Col = phi
            .iter()
            .map(|p| smoother(*p, 0.268, 0.38) * (1.0 - smoother(*p, 0.465, 0.616)))
            .collect();
        let (thigh, knee) = (name("hip_knee"), name("knee"));
        // Thigh and shin change independently, and only on the free leg.
        let hip_change = adjust(&y[&thigh], "r_hip_knee", 1.27, 1.06, 0.228);
        let flex = adjust(&y[&knee], "r_knee", 1.0, 1.45, 0.216);
        let mut reach = vec![[0.0; 2]; n];
        for i in 0..n {
            let (th0, kn0) = (f[&thigh][i], f[&knee][i]);
            let th = th0 + hip_change[i] * mask[i] * rising[i];
            let kn =
                kn0 + mask[i] * (flex[i] * mix(early[i], rising[i], ease(y[&knee][i], 0.59, 1.51)));
            let (v0, v1) = (th0 - kn0, th - kn);
            reach[i] = [
                0.5 * (th.sin() + v1.sin() - th0.sin() - v0.sin()),
                0.5 * (th0.cos() + v0.cos() - th.cos() - v1.cos()),
            ];
        }
        f.edit(&name("az"), |i, x| x + reach[i][0] * 1.34);
        f.edit(&name("ay"), |i, x| x + reach[i][1] * 1.14);
        f.edit(&thigh, |i, x| x + hip_change[i] * mask[i] * rising[i]);
        let bent = &y[&knee];
        f.edit(&knee, |i, x| {
            x + mask[i] * (flex[i] * mix(early[i], rising[i], ease(bent[i], 0.59, 1.51)))
        });
        let ankle = adjust(&y[&name("footp")], "r_footp", 0.087, 1.186, 0.516);
        f.edit(&name("footp"), |i, x| x + mask[i] * ankle[i] * rising[i]);
        // More elbow drive at high exertion, without folding the wrist.
        let arc = adjust(&y[&name("fore")], "r_fore", 0.05, 0.64, 0.255);
        let lift = adjust(&y[&name("up_arm")], "r_up_arm", 0.456, 0.174, 0.191);
        let activity: Col = (0..n).map(|i| mask[i] * ease(v[i], 3.34, 5.42)).collect();
        f.edit(&name("fore"), |i, x| {
            x + arc[i] * mask[i] + activity[i] * ease(x, 0.241, 1.47) * 0.134
        });
        f.edit(&name("up_arm"), |i, x| x + activity[i] * lift[i]);
    }
}
