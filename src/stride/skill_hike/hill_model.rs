//! Learned terrain deltas over one neutral stride.
use super::super::kernels::combine;
use super::*;

fn fields(speed: f64, grade: f64, cross: f64, arm: f64) -> [f64; 13] {
    let v = ((speed - 1.02) / 0.55).clamp(-1.52, 1.87);
    let e = ((arm - 55.) / 45.).clamp(-1., 1.24);
    let q = (grade / 0.309).clamp(-1.81, 1.81);
    let s = (cross / 0.125).clamp(-1.29, 1.29);
    let (y, h) = (q.abs(), s.abs());
    [
        q,
        y,
        q * v,
        y * v,
        q * e,
        y * e,
        q * y,
        y * y,
        s,
        h,
        s * v,
        s * q,
        h * y,
    ]
}

pub(super) fn response(inputs: impl Iterator<Item = (f64, f64, f64, f64)>, arm: f64) -> Channels {
    let table = group("terrain");
    let labels = table.text("labels");
    let rows: Vec<_> = inputs
        .map(|(speed, grade, cross, gain)| {
            let mut row = combine(
                &fields(speed, grade, cross, arm),
                &table.vec("beta")[10 * labels.len()..],
            );
            for x in &mut row {
                *x *= gain
            }
            row
        })
        .collect();
    Channels::from_rows(labels, &rows)
}

fn interpolate_steps(a: &State, c: &Config, path: &Path, s: &Support) -> Channels {
    let table = group("wave");
    let keys = table.text("keys");
    let width = keys.len();
    let n = table.vec("s").len();
    let odd = ["hip", "chest", "pelvisR", "shoulderR", "side", "cervical"];
    let swap: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let opposite = match name.as_bytes()[0] {
                b'r' => "l",
                b'l' => "r",
                _ => return i,
            };
            let other = format!("{}{}", opposite, &name[1..]);
            keys.iter()
                .position(|v| v == &other)
                .expect("paired wave channels")
        })
        .collect();
    let waves: Vec<_> = s
        .steps
        .iter()
        .map(|step| {
            let x = fields(step.speed, step.grade, step.high, c.arm);
            let weights = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12].map(|i| x[i]);
            let mut wave = combine(&weights, &table.vec("coef")[8 * n * width..]);
            if step.side < 0. {
                for row in wave.chunks_exact_mut(width) {
                    for (j, name) in keys.iter().enumerate() {
                        if odd.contains(&name.as_str()) {
                            row[j] *= -1.
                        }
                        if j < swap[j] {
                            row.swap(j, swap[j])
                        }
                    }
                }
            }
            wave
        })
        .collect();
    let at = |i: usize, f: f64, k: usize| {
        let u = (f + 1.) * 0.5 * (n - 1) as f64;
        let j = (u.floor() as usize).min(n - 2);
        let row = &waves[i];
        mix(row[j * width + k], row[(j + 1) * width + k], u - j as f64)
    };
    let mut channels = Channels::default();
    for (k, name) in keys.iter().enumerate() {
        let values = a.col(|i| {
            let u = path.clock[i] - 0.531 - s.first;
            let j = u.floor() as usize;
            let f = u - j as f64;
            mix(
                at(j, f, k),
                at(j + 1, f - 1., k),
                0.5 - 0.5 * (f * PI).cos(),
            )
        });
        let mut wave = smooth(&values, 0.047 * a.p.hz);
        for v in &mut wave {
            *v *= c.adaptive * c.coordination
        }
        channels.set(name, wave);
    }
    channels
}

pub(super) fn coordinate(a: &mut State, c: &Config, path: &Path, s: &Support) {
    let w = interpolate_steps(a, c, path, s);
    let grip = a.col(|i| path.care[i] * c.adaptive * c.coordination);
    let up = a.col(|i| ease(path.grade[i], 0.02, 0.27));
    let bend = &w["pitch"];
    let low = smooth(bend, a.p.hz * 0.26);
    let gaze = a.shift(&w["gaze"], 0.181);
    for i in 0..a.n() {
        a.extra_roll[i] += w["pelvisR"][i] * 0.955;
        a.tilt_corr[i] += w["shoulderR"][i] * 1.24;
        a.extra_side[i] += w["side"][i] * 0.77;
        a.extra_yaw[i] += w["hip"][i] * 0.706;
        a.pose_lead[i] += w["chest"][i] * 1.32;
        a.eyes[i] += 0.14 * gaze[i];
        let down = ease(-path.grade[i], 0.045, 0.39);
        let x = 0.37 * limit(bend[i], -0.158, 0.352, 0.015)
            - c.adaptive * c.coordination * RAD * (6.18 * down + 0.35 * up[i])
            + 1.093 * (bend[i] - low[i]);
        a.extra_lean[i] += x;
        a.add_hip_pitch[i] += x * 0.46;
    }
    for (side, other) in [("l", "r"), ("r", "l")] {
        let pair = |key: &str| (&w[&format!("{side}{key}")], &w[&format!("{other}{key}")]);
        let (r, l) = pair("arm");
        a.y.edit(&format!("{side}_up_arm"), |i, x| {
            x + 0.595 * (r[i] + l[i]) * 0.5 + (1.37 + 0.222 * up[i]) * (r[i] - l[i]) * 0.5
        });
        let (r, l) = pair("fore");
        a.y.edit(&format!("{side}_fore"), |i, x| {
            x + 0.447 * (r[i] + l[i]) * 0.5 + 1.174 * (r[i] - l[i]) * 0.5 + 0.023 * grip[i]
        });
        let (spread, _) = pair("spread");
        a.y.edit(&format!("{side}_out_fore"), |i, x| x + 0.50 * spread[i]);
        a.y.edit(&format!("{side}_out_arm"), |i, x| x + 0.029 * grip[i]);
    }
    if c.energy != 0. {
        energy(a, c, path, s)
    }
}

fn energy(a: &mut State, c: &Config, path: &Path, s: &Support) {
    let table = group("strength");
    let center = table.arr("center");
    let hz = a.p.hz;
    let uneven = s.sample(&path.clock, 0., |s| s.high.abs());
    let b = smooth(
        &a.col(|i| ease(uneven[i], 0.021, center.row(3)[2])),
        0.23 * hz,
    );
    let weights: Vec<_> = path
        .grade
        .iter()
        .zip(&b)
        .map(|(&g, &b)| {
            let up = ease(g, 0.02, center.row(1)[1]);
            let down = ease(-g, 0.02, -center.row(2)[1]);
            [
                (1. - up - down) * (1. - b),
                up * (1. - b),
                down * (1. - b),
                b,
            ]
        })
        .collect();
    let mut cad = a.cad.clone();
    cad.sort_unstable_by(f64::total_cmp);
    let full = 120. / ((cad[cad.len() / 2] + cad[(cad.len() - 1) / 2]) * 0.5) * hz;
    let weight = smooth(&a.col(|i| path.care[i].max(0.71 * b[i])), hz * 0.139);
    let adjust = |x: &[f64], name: &str, relative: f64, target: f64, bias: f64| {
        let j = table
            .text("labels")
            .iter()
            .position(|v| v == name)
            .expect("strength channel");
        let anchor = smooth(x, 0.368 * full);
        let wave: Col = x.iter().zip(&anchor).map(|(x, y)| x - y).collect();
        let power = smooth(&wave.iter().map(|v| v * v).collect::<Col>(), full * 0.316);
        let values = table.arr("values");
        let means = table.arr("means");
        weights
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let wanted = (0..4).map(|k| w[k] * values.row(k)[j]).sum::<f64>();
                let mean = (0..4).map(|k| w[k] * means.row(k)[j]).sum::<f64>();
                let amplitude = 2.72 * (power[i] + 1e-7).sqrt();
                let jitter = limit(wanted * target / amplitude.max(0.015), 0.77, 2.16, 0.091);
                (wave[i] * relative * (jitter - 1.)
                    + bias * limit(mean - anchor[i], -0.092, 0.092, 0.018))
                    * weight[i]
                    * c.adaptive
                    * c.coordination
                    * c.energy
            })
            .collect::<Col>()
    };
    for (ch, amp, dest, name, r, t) in [
        ("hip_roll", 1., &mut a.extra_roll, "pelvisR", 0.815, 1.),
        ("chest_roll", 1., &mut a.tilt_corr, "shoulderR", 0.79, 1.12),
        ("side_bend", 0.84, &mut a.extra_side, "side", 0.77, 1.),
        ("chest_yaw", 1., &mut a.pose_lead, "chest", 0.895, 1.174),
    ] {
        let x: Col = dest
            .iter()
            .zip(&a.y[ch])
            .map(|(x, v)| x + amp * v)
            .collect();
        for (v, k) in dest.iter_mut().zip(adjust(&x, name, r, t, 0.)) {
            *v += k
        }
    }
    let pitch = a.col(|i| a.y["pitch"][i] * 0.73 + 0.029 + a.extra_lean[i]);
    for (i, k) in adjust(&pitch, "pitch", 0.72, 1., 0.386)
        .into_iter()
        .enumerate()
    {
        a.extra_lean[i] += k;
        a.add_hip_pitch[i] += k * 0.41;
    }
    for side in ["r", "l"] {
        for (label, name, r, t, bias) in [
            ("up_arm", "rarm", 0.758, 1.155, 0.189),
            ("fore", "rfore", 0.683, 1.08, 0.214),
        ] {
            let key = format!("{side}_{label}");
            let delta = adjust(&a.y[&key], name, r, t, bias);
            a.y.edit(&key, |i, x| x + delta[i]);
        }
    }
}
