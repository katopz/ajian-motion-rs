//! Learned approach and look curves. Each body region tracks the same
//! observation window with its own anticipation and release time.
use super::*;
use crate::{
    rng::Generator,
    stride::{
        kernels::{combine, combine_into},
        weights::group,
    },
};

fn terms<const N: usize>(u: f64) -> [f64; N] {
    let x = u.clamp(0.0, 1.0) * PI;
    std::array::from_fn(|j| (x * j as f64).cos())
}

pub(super) fn contact(a: &mut Motion, watch: f64, duration: f64) {
    if a.p.look == "none" {
        return;
    }
    let event = group("cover_event");
    let (on, off) = if a.low {
        ("over-False", "over-True")
    } else {
        ("around-False", "around-True")
    };
    let curve = |name: &str| {
        let table = event.vec(name);
        let eval = move |u| {
            let mut row = [0.0; 4];
            combine_into(&terms::<10>(u), table, &mut row);
            row
        };
        let (start, end) = (eval(0.0), eval(1.0));
        move |u: f64, j: usize| {
            if u <= 0.0 {
                return 0.0;
            }
            if u >= 1.0 {
                return 1.0;
            }
            let value = (eval(u)[j] - start[j]) / (end[j] - start[j]).max(0.138);
            let v = value.clamp(-0.049, 1.092) * smoother(u, 0.0, 0.104);
            v + smoother(u, 0.876, 1.0) * (1.0 - v)
        }
    };
    let (on, off) = (curve(on), curve(off));
    for (&t, f) in a.t.iter().zip(&mut a.frames) {
        let channel = |d: f64, j| {
            let phase = |start| (t - d - start) * a.p.tempo / duration;
            on(phase(watch), j) * (1.0 - off(phase(a.hide), j))
        };
        f.palm = channel(0.018, 3);
        f.eyes = channel(-0.074, 0);
        f.spine = channel(0.022, 2);
        f.peek = channel(0.004, 0);
        f.early = channel(-0.148, 0);
        f.hips = 0.47 * channel(0.0, 1) + 0.53 * f.peek;
    }
}

pub(super) fn guard(a: &mut Motion) {
    if a.p.look == "none" {
        return;
    }
    a.quiet = if a.p.brace {
        1.0 - ease(a.p.speed, 1.355, 2.632)
    } else {
        1.0
    };
    if a.quiet <= 0.0 {
        return;
    }
    let model = group("cover_guard");
    let label = if a.low { "low" } else { "stand" };
    let basis = model.vec(&format!("{label}-modes"));
    let band = model.vec(&format!("{label}-band"));
    let amp = model.vec(&format!("{label}-amp"));
    let mut rng = Generator::from_seed(a.p.seed + 802);
    let phase: [f64; 33] = std::array::from_fn(|_| rng.uniform(-PI, PI));
    let freq: [f64; 33] = std::array::from_fn(|i| {
        band[i / 11] * [0.622, 0.922, 1.387][i / 11] + rng.uniform(-0.071, 0.071)
    });
    for (i, &t) in a.t.iter().enumerate() {
        let coeff: [f64; 11] = std::array::from_fn(|j| {
            [0.782, 0.549, 0.412]
                .into_iter()
                .enumerate()
                .map(|(b, w)| {
                    let k = b * 11 + j;
                    w * (t * 2.0 * PI * freq[k] + phase[k]).cos()
                })
                .sum()
        });
        let mut y = [0.0; 21];
        combine_into(&coeff, basis, &mut y);
        let quiet = a.quiet
            * if a.p.speed > 0.0 {
                smoother(t - a.cut, 0.094, 0.721)
            } else {
                1.0
            };
        a.frames[i].ease = quiet;
        for (j, x) in a.sway[i].iter_mut().enumerate() {
            let sigma = amp[j] * 1.68 + 0.0001;
            let response = (1.38 * y[j] / sigma).tanh() * sigma * a.p.life;
            let weight = quiet
                * [0.4, 0.45, 0.46, 0.73, 0.73, 0.64, 0.67, 0.98, 0.96]
                    .get(j)
                    .copied()
                    .unwrap_or(0.963);
            *x = *x * (1.0 - 0.421 * weight) + response * weight;
        }
    }
}

pub(super) fn settle(a: &mut Motion, level: f64) {
    let (p, low, k) = (&a.p, a.low, a.tilt);
    let go = if low { 0.808_f64 } else { 1.247 };
    let v = ((a.speed - 3.844) / 1.54).clamp(-1.31, 1.26);
    let y = ((level - 0.6) / 0.24).clamp(-1.159, 1.26);
    let h = (go.abs() / 1.619).clamp(0.0, 1.285);
    let response = combine(
        &[1.0, v, y, h, v * y, v * h, y * h],
        group("cover_response").vec("arrive"),
    );
    let mut targets = Vec::with_capacity(a.t.len());
    for (i, f) in a.frames.iter_mut().enumerate() {
        let dt = a.t[i] - a.cut;
        let mut signal = [0.0; 10];
        combine_into(&terms::<11>(lin(dt, -0.697, 0.817)), &response, &mut signal);
        let convert = smoother(dt, -0.481, 0.087);
        let hold = smoother(dt, -0.036, 0.467);
        let reference = limit(signal[3], 0.0, 1.0, 0.021);
        let body =
            0.576 * smoother(dt, -0.389, 0.284) + 0.424 * reference * smoother(dt, -0.564, -0.168);
        let body = mix(body, 1.0, smoother(dt, 0.164, 0.63));
        let pulse = |t, l, m, n, r| smoother(t, l, m) * (1.0 - smoother(t, n, r));
        f.catch = pulse(dt, -0.219, 0.141, 0.201, 0.803);
        let close = pulse(dt, -0.328, 0.167, 0.174, 0.627);
        let s = &a.sway[i];
        let root = &mut a.root[i];
        let y0 = level + 0.043 * s[4] + s[1];
        let pred = limit(signal[1], -0.163, 0.246, 0.015);
        if low {
            let lower = smoother(dt, -0.462 - 0.083 * k, 0.397 + 0.064 * k);
            let y1 = y0 - 0.027 * (-((dt - 0.422) / 0.163).powi(2)).exp();
            let lift = ((p.height + 0.107 - (level + 0.46)).clamp(0.117, 0.266) * p.lean)
                .min(0.801 - level);
            root[1] = mix(root[1], y1, lower) + lift * f.hips + 0.054 * pred * close;
        } else {
            let y1 = y0 + 0.736 * pred * convert - 0.027 * close;
            root[1] = mix(root[1], y1, smoother(dt, -0.472, 0.021)) - 0.044 * f.hips;
        }
        let roll = pulse(dt - 0.012, -0.215, 0.214, 0.224, 0.623);
        root[2] += (0.041 + 0.048 * k) * roll;
        root[2] += hold * (s[2] + if low { 0.073 } else { -0.008 } * f.hips);
        root[0] += hold * (s[0] + if low { 0.027 } else { 0.138 } * f.hips * p.lean);
        root[0] -= (0.036 + 0.027 * k) * (-((dt + 0.144) / 0.177).powi(2)).exp();
        root[0] += 0.041 * roll;
        f.heading = a.h[i] * (1.0 - convert) + go * body + (0.13 + 0.117 * k) * f.catch;
        let strength = if p.speed > 0.0 {
            0.363 + 0.637 * k
        } else {
            0.0
        };
        f.give = strength * pulse(dt, 0.071, 0.434, 0.431, 1.246);
        f.load = strength * pulse(dt, 0.49, 0.918, 1.017, 1.774);
        f.rest = strength * smoother(dt, 0.492, 1.517) * (1.0 - smoother(f.early, 0.0, 0.894));
        f.withdraw = if p.release && p.brace {
            smoother(dt, 0.749, 1.573)
        } else {
            0.0
        };
        if low {
            root[2] += 0.017 * f.give - 0.021 * f.load;
            root[0] -= 0.018 * f.give - 0.012 * f.load;
        } else {
            root[1] -= 0.037 * f.give + 0.023 * f.load;
            root[2] += 0.014 * f.give - 0.048 * f.load - 0.016 * f.rest;
            root[0] -= 0.041 * f.give + 0.032 * f.rest;
        }
        let rise = f.spine;
        let (mut pitch, mut facing) = if low {
            let base = 0.876 + 0.231 * ease(1.212 - p.height, 0.0, 0.267);
            let desired = base - (base - 0.412 - 0.037 * (1.0 - p.lean)) * rise + 0.046 * close;
            let lean = limit(signal[2], 0.096, 0.966, 0.015);
            (
                mix(0.445 + lean * 0.287, desired, smoother(dt, -0.282, 0.404)) + 0.052 * f.load
                    - 0.047 * f.give,
                0.113 + 0.132 * ease(1.224 - p.height, 0.0, 0.245) + 0.207 * s[4],
            )
        } else {
            (
                0.434 + 0.035 * k - 0.173 * close
                    + 0.417 * rise * p.lean
                    + 0.039 * s[4]
                    + 0.141 * f.load
                    + 0.118 * f.rest
                    - 0.088 * f.give,
                0.008 + 0.168 * rise,
            )
        };
        pitch += s[3];
        let pelvis = limit(0.789 * pitch - 0.047, 0.045, 0.784, 0.015);
        let tilt = 0.059 + 0.054 * roll - 0.041 * rise + 0.458 * s[4];
        let shoulder = 0.104 - 0.162 * rise + 0.029 * roll + s[5];
        let waist = 0.038 + if low { -0.077 } else { 0.067 } * rise - 0.118 * close
            + 0.093 * f.give
            - 0.092 * f.load;
        let mut spin = (0.256 * close - 0.197 + if low { -0.293 } else { 0.067 } * rise)
            * if low { 0.746 } else { 1.0 }
            + s[6];
        if !low {
            spin += (p.eye * RAD + 0.117).min(0.0) * 0.527 * rise;
            spin += 0.224 * f.give - 0.115 * f.load - 0.136 * f.rest - 0.323 * rise;
            facing += 0.171 * rise - 0.068 * f.give;
        }
        let first =
            0.372 + 0.682 * body - 0.69 * hold + 0.346 * close + 0.487 * f.give + 0.132 * f.load
                - 0.126 * f.rest;
        let seek = mix(first + if low { 0.019 } else { 0.302 }, p.eye * RAD, f.eyes) + 0.39 * s[7];
        let mut neck = 0.117 + 0.158 * f.catch - 0.158 * f.eyes + 0.563 * s[8] + 0.076 * f.load
            - 0.083 * f.give;
        if low {
            neck += 0.169 * (1.0 - f.eyes);
        }
        let side = facing - 0.014 * f.catch;
        let pose = action::spine(
            f.heading,
            pitch,
            pelvis,
            waist,
            spin,
            tilt,
            shoulder,
            side,
            neck,
            seek - f.heading,
            -0.352 * side + 0.06 * f.eyes,
            0.0,
        );
        targets.push([1, 2, 3, 4, 5, 6, 32].map(|k| pose[k]));
    }
    let weight = a.col(|i| smoother(a.t[i] - a.cut, -0.533, 0.096));
    let head = a.delay(&weight, -0.108);
    let thorax = a.delay(&weight, -0.047);
    let sigma = 0.026 * a.p.hz;
    for (index, j) in [1, 2, 3, 4, 5, 6, 32].into_iter().enumerate() {
        let w = match j {
            5 => &head,
            3 | 4 | 6 | 32 => &thorax,
            _ => &weight,
        };
        a.blend(
            j,
            &targets.iter().map(|v| v[index]).collect::<Vec<_>>(),
            w,
            sigma,
        );
    }
}
