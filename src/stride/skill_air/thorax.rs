//! Transfer the incoming and outgoing running strides through flight.
use super::*;
use crate::stride::signal::{interp3, time_noise};

fn bell(x: f64) -> f64 {
    (-x.powi(2)).exp()
}
fn window(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(t, a, b) * (1. - smoother(t, c, d))
}

pub(super) fn pelvis(a: &mut Air) {
    let (p, t, d, m) = (&a.p, &a.t, a.d, &a.m);
    let mut pre = -0.092 - 0.031 * ease(p.speed, 2.31, 4.63);
    let mut y0 = (0.85 + 0.31 * (m["height"][a.i] - 0.819)).clamp(0.821, 0.873);
    let y1 = (0.816 + 0.292 * (m["height"][a.j] - 0.788)).clamp(0.778, 0.85);
    let mut push = (0.81 - 0.028 * p.energy - 0.025 * ease(a.vt, 1.39, 2.78)).clamp(0.696, 0.819);
    if a.descent {
        y0 = 0.792 + 0.018 * ease(p.speed, 2.66, 4.45);
        push = 0.758 + 0.017 * ease(p.speed, 3.07, 4.4);
        pre = -0.127;
    }
    let vz = a.dist / d;
    let vy0 = (y1 - y0 - p.drop) / d + 4.905 * d;
    let hit = d + a.bottom;
    let recover = 0.832 + 0.019 * ease(a.end, 2.3, 4.);
    let lo = (0.8 * a.recoil + 0.2 * (0.731 - 0.035 * (a.fall - 1.6).max(0.))).clamp(0.58, 0.768);
    let y = hermite(
        t,
        &[-0.4, -0.289, pre, 0., d, hit, hit + 0.215, hit + 0.371],
        &[
            0.865,
            0.894,
            push,
            y0,
            y1 - p.drop,
            lo - p.drop,
            recover - p.drop,
            0.86 - p.drop,
        ],
        &[0., -0.087, 0., vy0, vy0 - 9.81 * d, 0., 0.344, 0.],
    );
    let com = &m["Coff"];
    let adjust: Col = t
        .iter()
        .enumerate()
        .map(|(i, &s)| com[i] - interp(s, &[0., d], &[com[a.i], com[a.j]]))
        .collect();
    let shift = smooth(&adjust, 0.038 * p.hz);
    let (e, l) = (&a.early.root, &a.late.root);
    let (left, right) = (-0.333, hit + 0.238);
    let ml = interp3(left, t, e)[2];
    let mr = interp3(right, t, l)[2];
    let z = hermite(
        t,
        &[left, 0., d, right],
        &[ml, 0., a.dist, mr],
        &[p.speed, vz, vz, a.end],
    );
    let x0 = interp3(-0.045, t, e)[0];
    let x1 = interp3(d + 0.046, t, l)[0];
    let x = hermite(
        t,
        &[-0.362, pre, 0., d, hit, hit + 0.29],
        &[0., 0.028, x0, x1, -0.029, 0.],
        &[0.; 6],
    );
    a.root = t
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let base = if s < d * 0.5 { e[i] } else { l[i] };
            let edge = window(s, -0.16, 0.086, d - 0.086, d + 0.153);
            let dip = -0.03 * bell((s - pre) / 0.113) + 0.029 * bell((s - (d + 0.026)) / 0.133);
            [
                mix(
                    base[0],
                    x[i] + 0.279 * limit(m["sway"][i], -0.062, 0.062, 0.009),
                    window(s, -0.258, pre, hit, hit + 0.223),
                ),
                mix(
                    base[1],
                    y[i] + 0.59 * shift[i] * edge,
                    window(s, -0.318, -0.135, hit + 0.014, hit + 0.249),
                ),
                mix(
                    base[2],
                    z[i] + dip,
                    window(s, left, -0.176, hit + 0.021, right),
                ),
            ]
        })
        .collect();
    a.pre = pre;
    a.hit = hit;
}

fn arm(a: &Air, r: &mut World, reset: &[f64], s: f64) {
    let (p, f) = (&a.p, &a.m);
    let prefix = if s < 0. { "l_" } else { "r_" };
    let field = |key: &str| &f[&format!("{prefix}{key}")];
    let [ux, uy, uz, wx, wy, wz, bend] = [
        "upperX", "upperY", "upperZ", "lowerX", "lowerY", "lowerZ", "bend",
    ]
    .map(field);
    let short = if a.descent {
        0.
    } else {
        (1. - ease(p.height, 0.132, 0.234)) * (1. - ease(p.speed, 2.83, 3.52))
    };
    let lateral: Col = ux.iter().map(|&x| limit(x, 0.051, 0.968, 0.052)).collect();
    let (high, low): (Vec<_>, Vec<_>) =
        a.t.iter()
            .enumerate()
            .map(|(i, &t)| {
                let k = short * ease(t, -0.17, a.d * 0.445) * (1. - ease(t, a.d, a.d + 0.155));
                let mut h = unit([lateral[i] * s, uy[i] + 0.327 * (p.arm - 1.), uz[i] * p.arm]);
                let mut l = unit([wx[i] * s, wy[i] + 0.207 * (p.arm - 1.), wz[i] * p.arm]);
                if short > 0. {
                    h = unit(add(h, scale([-0.112 * h[0], -0.31, 0.027 * s], k)));
                    l = unit(add(l, scale([-0.134 * l[0], -0.193, 0.071 * s], k)));
                }
                (h, l)
            })
            .unzip();
    let mut high: Vec<_> = smooth3(&high, p.hz * 0.052).into_iter().map(unit).collect();
    let mut low = smooth3(&low, p.hz * 0.055);
    for (i, (h, l)) in high.iter().copied().zip(&mut low).enumerate() {
        let v = unit(*l);
        let guide = sub(v, scale(h, dot3(v, h)));
        let cue = add(
            scale(sub([0., 0., 1.], scale(h, h[2])), 0.135),
            scale(sub([0., 1., 0.], scale(h, h[1])), 0.053),
        );
        let desired = mix(angle(h, v), limit(bend[i], 0.15, 1.99, 0.015), 0.43);
        *l = unit(add(
            scale(h, desired.cos()),
            scale(unit(add(guide, cue)), desired.sin()),
        ));
    }
    let mut low = smooth3(&low, p.hz * 0.021);
    let mut controls: [Col; 5] = std::array::from_fn(|_| Col::with_capacity(high.len()));
    for (i, (h, l)) in high.iter_mut().zip(&mut low).enumerate() {
        *l = unit(*l);
        let sweep = ease(h[2], -0.46, 0.88);
        let spread = ease(h[0].abs(), 0.21, 0.86);
        let passby = ease(-h[1], -0.06, 0.812) * (1. - ease((h[2] + l[2]).abs(), 0.18, 1.17));
        let delta = 0.024 * softplus((0.307 - (lateral[i] + wx[i])) / 0.024) * passby;
        *l = unit(add(*l, [s * 0.641 * delta, 0., 0.]));
        *h = unit(add(*h, [s * 0.458 * delta, 0., 0.]));
        controls[0].push(0.103 * (a.u[i] * PI * 1.23 + 0.318 * s).sin());
        controls[1].push(limit(0.145 * sweep - 0.084 * spread, -0.16, 0.17, 0.015));
        controls[2].push(0.235 + 0.185 * reset[i]);
        controls[3].push(0.172 * h[2]);
        controls[4].push(0.118 * ease(h[1], -0.69, 0.385) + 0.041 * spread);
    }
    let [flex, rot, curl, clavicle, lift] = controls;
    action::arm_vectors(
        r,
        s,
        &[0.],
        &high,
        &low,
        &flex,
        &rot,
        &curl,
        &clavicle,
        &lift,
    );
}

pub(super) fn thorax(a: &mut Air) {
    let (p, t, d, f) = (&a.p, &a.t, a.d, &a.m);
    let reset: Col = t
        .iter()
        .map(|&s| window(s, d - 0.056, a.hit, a.hit + 0.046, a.hit + 0.270))
        .collect();
    let noise = time_noise(t, &mut a.seed, 1.14, 0.016, 0.);
    let mut r: World = t
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let bound = |k: &str, lo, hi| limit(f[k][i], lo, hi, 0.015);
            let lean = mix(bound("pitch", 0.075, 0.64), a.lean, 0.662 * reset[i])
                + 0.064 * (p.energy - 1.)
                + 0.035 * bell((s - a.pre) / 0.148);
            let pitch = lean - 0.037 * ((s / d).clamp(0., 1.) * PI).sin();
            let nod = limit(
                f["head_pitch"][i] * 0.63 + 0.147 * lean,
                -0.118,
                0.51,
                0.015,
            );
            let gaze = bound("head_yaw", -0.287, 0.287) * 0.36 + noise[i] * p.life;
            action::spine(
                0.,
                pitch,
                limit(
                    0.64 * f["hip_pitch"][i] + 0.142 * pitch,
                    -0.165,
                    0.474,
                    0.015,
                ),
                bound("hip_yaw", -0.356, 0.356) * 0.794,
                bound("chest_yaw", -0.513, 0.513) * 0.668,
                bound("hip_roll", -0.263, 0.263) * 0.775,
                bound("chest_roll", -0.308, 0.308) * 0.80,
                bound("side_bend", -0.24, 0.24) * 0.73,
                nod - 0.057 * ease(s, d - 0.08, d + 0.19),
                gaze,
                bound("head_roll", -0.273, 0.273) * 0.72,
                0.,
            )
        })
        .collect();
    for s in [-1., 1.] {
        arm(a, &mut r, &reset, s);
    }
    for (i, row) in r.iter_mut().enumerate() {
        row[0] = a.early.r[i][0];
    }
    for k in (1..=24).chain(32..=50) {
        let target: Vec<_> = r.iter().map(|row| row[k]).collect();
        let base: Vec<_> = t
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if s < d * 0.5 {
                    a.early.r[i][k]
                } else {
                    a.late.r[i][k]
                }
            })
            .collect();
        let w: Col = t
            .iter()
            .map(|&s| match k {
                1 => window(s, -0.259, -0.086, d + 0.048, d + 0.291),
                4 | 5 => window(s, -0.538, -0.208, d + 0.07, d + 0.389),
                _ if a.descent => window(s, -0.384, -0.062, d + 0.103, d + 0.502),
                _ => window(s, -0.406, -0.124, d + 0.138, d + 0.48),
            })
            .collect();
        let combined = action::combine_rot(&base, &target, &w);
        for (row, m) in r.iter_mut().zip(action::soften(&combined, 0.014 * p.hz)) {
            row[k] = m;
        }
    }
    a.r = r;
}
