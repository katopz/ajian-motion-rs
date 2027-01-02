//! Match the carriage of the approach to the changing support phase.
use super::super::{
    signal::{gradient, harmonics, time_noise},
    sprint,
    vectors::*,
    weights::group,
};
use super::{clock::schedule::planned, field, Channels, Clock, Col, Value};
use crate::rng::Generator;

fn learned(c: &Clock, cfg: &Value) -> Channels {
    let a = &c.a;
    let m = group("run_carriage");
    let keys = m.text("keys");
    let width = keys.len();
    let h = &m.vec("beta")[usize::from(c.sign > 0.) * 21 * width..];
    let skip = if c.sign > 0. {
        field(cfg, "stride", 2.)
    } else {
        1.
    };
    let length = ((c.tread * skip - 0.46) / 0.20).clamp(-1.3, 1.3);
    let phase = a.col(|i| (c.pass[i] + if a.p.left_lead { 0. } else { 1. }) * 0.5);
    let jitter = time_noise(
        &phase,
        &mut Generator::from_seed(a.p.seed + 836),
        1.068,
        0.91,
        0.,
    );
    let rows: Vec<_> = (0..a.n())
        .map(|i| {
            let tau = 1. / (a.cad[i] / 60.).max(0.5);
            let basis = harmonics(phase[i] + 0.0084 * jitter[i] * a.p.life, 3);
            let mut row = vec![0.; width];
            for (j, b) in [1., length, ((tau - 0.26) / 0.059).clamp(-1.4, 1.5)]
                .iter()
                .enumerate()
            {
                for (k, x) in basis.iter().enumerate() {
                    for (y, w) in row.iter_mut().zip(&h[(j * 7 + k) * width..]) {
                        *y += x * b * w;
                    }
                }
            }
            row
        })
        .collect();
    Channels::from_rows(keys, &rows)
}

pub(super) fn tune(c: &mut Clock, cfg: &Value) {
    let g = learned(c, cfg);
    let a = &mut c.a;
    let hz = a.p.hz;
    let up = c.sign > 0.;
    let load = smooth(&a.shift(&c.surround, 0.068), 0.074 * hz);
    let drive =
        a.col(|i| (1. - load[i]) * ease(a.pace_v[i], 2.39, 4.37) * field(cfg, "strength", 1.));
    let powered = sprint::template(
        &a.col(|i| a.pace_v[i].clamp(3.584, 5.26)),
        &a.col(|i| 1.189 + 0.22 * drive[i]),
        &a.phi,
    );
    let strength = smooth(&a.shift(&c.surround, 0.061), 0.084 * hz);
    let wave = time_noise(
        &a.t,
        &mut Generator::from_seed(a.p.seed + 7038),
        0.627,
        0.055,
        0.,
    );
    let accel = smooth(&gradient(&a.pace_v, &a.t), 0.164 * hz);
    for (name, k, av, amp) in [
        ("chest_yaw", "shoulder", 0.547, 1.26),
        ("chest_roll", "lateral", 0.61, 1.52),
        ("hip_yaw", "hip", 0.288, 1.),
        ("hip_roll", "pelvis", 0.245, 1.),
    ] {
        a.y.edit(name, |i, x| {
            mix(
                mix(x, g[k][i] * amp, strength[i] * av),
                powered[name][i],
                drive[i] * 0.616,
            )
        });
    }
    for i in 0..a.n() {
        let u = (accel[i] * 0.387).tanh();
        let tilt = a.y["pitch"][i] * 0.73 + 0.031 + a.extra_lean[i];
        let step = limit(
            g["spine"][i],
            if up { 0.261 } else { 0.147 },
            if up { 0.477 } else { 0.347 },
            0.032,
        );
        let amp = limit(powered["pitch"][i], 0.271, 0.61, 0.036);
        let delta = mix(
            mix(tilt, step, 0.532 * strength[i]),
            amp + 0.047 * u + 0.212 * wave[i] * a.p.life,
            0.866 * drive[i],
        ) - tilt;
        a.extra_lean[i] += delta;
        a.add_hip_pitch[i] += 0.67 * delta;
        a.eyes[i] = mix(
            mix(
                a.eyes[i],
                0.882 * limit(g["eye"][i], 0.152, 0.522, 0.015),
                0.366 * strength[i],
            ),
            0.13 + 0.041 * u,
            0.584 * drive[i],
        );
        a.gaze_lead[i] += strength[i] * 0.247 * g["look"][i];
    }
    for (s, name) in [(-1., "l_"), (1., "r_")] {
        let motion = a.col(|i| {
            0.13 * s * (0.413 + a.t[i] * 1.741 + a.p.seed as f64 * 0.731).sin()
                + wave[i] * a.p.life * 0.816
        });
        let fore = format!("{name}fore");
        for (word, weight) in [
            ("up_arm", 0.758),
            ("fore", 0.795),
            ("out_arm", 0.686),
            ("out_fore", 0.752),
        ] {
            let k = format!("{name}{word}");
            let avg = smooth(&g[&k], hz * 0.193);
            a.y.edit(&k, |i, x| {
                let mut src = g[&k][i];
                let mut target = powered[&k][i];
                if matches!(word, "up_arm" | "fore") {
                    src =
                        avg[i] + (0.958 + motion[i] - if up { 0. } else { 0.072 }) * (src - avg[i]);
                    if !up {
                        src += if word == "fore" { 0.104 } else { -0.081 }
                            + 0.096 * (PI2 * a.phi[i] + 0.277).sin() * s;
                    }
                    let pivot = if word == "up_arm" { -0.751 } else { 0.693 };
                    target = pivot + (target - pivot) * (0.879 + motion[i] * 0.331);
                } else if word == "out_fore" {
                    src -= 0.747 * 0.112 * ease(g[&fore][i], 0.45, 1.67);
                }
                mix(
                    mix(x, src, strength[i] * weight),
                    target,
                    drive[i] * if word == "out_arm" { 0.637 } else { 0.833 },
                )
            });
        }
        for word in ["knee", "ay", "az", "alpha", "hip_knee"] {
            let k = format!("{name}{word}");
            a.y.edit(&k, |i, x| {
                mix(
                    x,
                    powered[&k][i]
                        - if word == "ay" {
                            0.138 * (powered["base"][i] - 0.82) / leg()
                        } else {
                            0.
                        },
                    drive[i] * if word == "knee" { 0.554 } else { 0.387 },
                )
            });
        }
    }
    a.y.set("rapid", drive);
    if planned(cfg) {
        power(c, cfg);
    }
    respond(c, cfg);
}

fn power(c: &mut Clock, q: &Value) {
    let a = &mut c.a;
    let hz = a.p.hz;
    if c.sign > 0. {
        let fwd = smooth(
            &a.col(|i| a.y["pitch"][i] * 0.73 + 0.031 + a.extra_lean[i]),
            0.103 * hz,
        );
        let w = a.col(|i| {
            smoother(c.pass[i], -3.89, -1.77)
                * (1. - smoother(c.pass[i], -0.74, 1.32))
                * field(q, "carry_in", 1.)
        });
        for i in 0..a.n() {
            let d = 0.908 * w[i] * (0.437 + 0.019 * smoother(c.pass[i], -1.92, 0.69) - fwd[i]);
            a.add_hip_pitch[i] += d * 0.779;
            a.extra_lean[i] += d;
            a.eyes[i] += 0.029 * w[i];
        }
        a.y.edit("chest_yaw", |i, x| x * (1. + 0.084 * w[i]));
        return;
    }
    let n = field(q, "small_steps", 2.);
    let drive = field(q, "drive_out", 1.);
    let mut w = vec![0.; a.n()];
    for (i, b) in w.iter_mut().enumerate() {
        let u = c.pass[i] - c.n as f64;
        *b = smoother(u, -0.36, n - 0.21)
            * (1. - smoother(u, n + 0.877, n + 3.29))
            * drive
            * ease(field(q, "runout", 4.), 2.6, 4.23);
        let mut shift =
            -0.055 * smoother(u, -0.49, 1.16) * (1. - smoother(u, n - 0.92, n + 1.59)) * drive;
        let prep =
            (-((u - n + 0.185) / 1.23).powi(2)).exp() * (1. - smoother(u, n + 0.18, n + 0.978));
        let extra = (0.065 * prep - 0.028 * smoother(u, n + 0.24, n + 1.17)) * *b;
        a.add_hip_pitch[i] += *b * 0.069 + 0.66 * extra;
        a.extra_lean[i] += *b * 0.091 + extra;
        a.eyes[i] -= *b * 0.038 + 0.47 * extra;
        if n >= 3. {
            let weight = field(q, "release_gain", 1.) * drive;
            shift -= 0.027 * smoother(u, 0.54, 1.575) * (1. - smoother(u, 1.575, 2.67)) * weight;
            let pre = (-((u - 1.51) / 0.871).powi(2)).exp() * weight;
            a.extra_lean[i] += 0.022 * pre;
            a.add_hip_pitch[i] += 0.014 * pre;
            a.eyes[i] -= 0.007 * pre;
        }
        a.depth[i] += shift;
        a.root[i][2] += shift;
    }
    a.y.edit("chest_yaw", |i, x| x * (1. + 0.169 * w[i]));
    for side in ["l_", "r_"] {
        for (part, amt) in [("up_arm", 0.138), ("fore", 0.126)] {
            let k = format!("{side}{part}");
            let mean = smooth(&a.y[&k], 0.211 * hz);
            a.y.edit(&k, |i, x| x + amt * w[i] * (x - mean[i]));
        }
    }
}

fn respond(c: &mut Clock, q: &Value) {
    let a = &mut c.a;
    let hz = a.p.hz;
    let brake = if c.sign > 0. { 0.31 } else { 1. };
    let load = a.shift(&c.surround, 0.068);
    let anticipation = a.col(|i| (1. - load[i]) * smoother(a.v[i], 2., 4.06));
    let u = gradient(&smooth(&a.v, hz * 0.143), &a.t);
    let exits = a.col(|i| {
        if c.sign > 0. {
            0.
        } else {
            smoother(c.pass[i], c.n as f64 - 0.751, c.n as f64 + 2.)
        }
    });
    let amp = a.col(|i| field(q, "ease_arm", 1.) * c.surround[i] * brake);
    for (s, label) in [(-1., "l_"), (1., "r_")] {
        let high = format!("{label}up_arm");
        let low = format!("{label}fore");
        let residual = |key: &str, width| -> Col {
            let mean = smooth(&a.y[key], hz * width);
            a.col(|i| a.y[key][i] - mean[i])
        };
        let x = residual(&high, 0.283);
        let y = residual(&low, 0.284);
        let motion = a.col(|i| 0.45 * x[i] + 0.55 * y[i]);
        let swing = a.col(|i| (3.63 * motion[i]).tanh());
        let vel = gradient(&smooth(&motion, hz * 0.029), &a.t);
        let ve = a.col(|i| (vel[i] * 0.293).tanh());
        let ahead = a.shift(&x, 0.026);
        let follow = a.shift(&y, -0.042);
        let relax = a.col(|i| {
            0.213 * swing[i] - 0.174 * ve[i] + 0.046 * (a.t[i] * 5.3 + s * 0.789).sin() - 0.023
        });
        let h = a.col(|i| {
            a.y[&high][i]
                + amp[i]
                    * (-0.336 * relax[i]
                        + 0.146 * motion[i]
                        + 0.079 * swing[i]
                        + 0.611 * (ahead[i] - x[i]))
        });
        let l = a.col(|i| {
            a.y[&low][i]
                + amp[i]
                    * (0.734 * relax[i] + 1.256 * 0.146 * motion[i] - 0.023 * swing[i]
                        + 0.548 * (follow[i] - y[i]))
        });
        for (name, values, w, f) in [(high, h, 0.266, 0.021), (low, l, 0.24, 0.023)] {
            let core = smooth(&values, hz * w);
            let dropped = a.col(|i| {
                mix(
                    core[i],
                    values[i],
                    1. - 0.112 * anticipation[i] - 0.116 * exits[i],
                )
            });
            a.y.set(&name, smooth(&dropped, hz * f));
        }
        a.y.edit(&format!("{label}out_arm"), |i, x| {
            x + amp[i] * (0.014 * ve[i] - 0.033 * swing[i])
        });
        a.y.edit(&format!("{label}out_fore"), |i, x| {
            x + amp[i] * (0.025 - 0.079 * swing[i])
        });
    }
    a.y.edit("chest_yaw", |i, x| {
        x + brake * c.surround[i] * (0.213 * x + 0.029 * (PI2 * a.phi[i] + 0.17).sin())
    });
    a.y.edit("chest_roll", |i, x| {
        x + c.surround[i] * (0.148 + 0.266 * brake) * x
            + 0.031 * brake * c.surround[i] * (PI2 * a.phi[i] - 0.629).sin()
    });
    let eye = a.shift(&c.surround, 0.088);
    for i in 0..a.n() {
        a.extra_lean[i] +=
            0.019 * (u[i] * 0.34).tanh() * anticipation[i] - 0.049 * exits[i] * anticipation[i];
        a.eyes[i] -= 0.032 * brake * eye[i];
    }
}

pub(super) fn linked(c: &Clock, r: &mut World, q: &Value) {
    use crate::linalg::{mul_mat, mv, tr};
    let a = &c.a;
    let hz = a.p.hz;
    let up = c.sign > 0.;
    let mean = smooth(&a.col(|i| a.root[i][1]), 0.196 * hz);
    let load = gradient(
        &smooth(&a.col(|i| a.root[i][1] - mean[i]), hz * 0.031),
        &a.t,
    );
    for (i, row) in r.iter_mut().enumerate() {
        let yaw = &a.r[i];
        let inv = tr(yaw);
        let pitch = |j: usize| {
            let v = mv(&mul_mat(&inv, &row[j]), EY);
            v[2].atan2(v[1])
        };
        let uncurl = limit(pitch(3) + 0.066, 0.128, 0.717, 0.03);
        let neck = (uncurl - pitch(4)) * a.y["rapid"][i] * 0.88;
        let mut rotate = |j: usize, x, z| {
            row[j] = mul_mat(&mul_mat(&mul_mat(yaw, &xyz(x, 0., z)), &inv), &row[j]);
        };
        rotate(4, neck, 0.);
        let t = c.pass[i] - c.n as f64;
        let w = if up {
            smoother(c.pass[i], -1.78, 0.511)
        } else {
            1. - smoother(t, -0.329, 2.439)
        };
        let arrival = if up {
            0.
        } else {
            (-((t - 0.03) / 0.807).powi(2)).exp()
        };
        let f = field(q, "carriage", 0.951) * w;
        let pressure = -(3.48 * load[i]).tanh();
        let lean = (if up { 0.058 } else { 0.041 }) * f + 0.053 * arrival + 0.022 * f * pressure;
        for (j, k) in [
            (2, 0.861),
            (3, 1.),
            (4, 0.697),
            (5, 0.347),
            (6, 0.816),
            (32, 0.816),
        ] {
            rotate(j, k * lean, 0.);
        }
        for (s, j) in [(-1., 6), (1., 32)] {
            rotate(
                j,
                0.,
                s * (0.041 * arrival
                    + 0.035 * f * pressure
                    + 0.054 * f * (PI2 * a.phi[i] + 0.474).sin() * s),
            );
        }
    }
}
