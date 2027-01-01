//! Recovery arc of the trailing foot between its first two contacts.
use super::*;
use crate::{linalg::cross, stride::signal::PchipTable};

fn trajectory(d: f64, duration: f64, v0: f64, v1: f64, y0: f64, y1: f64) -> PchipTable {
    let v = (v0 - 2.) / 1.62;
    let coast = (v1 - v0 + 0.6) / 1.21;
    let a = (d - 1.1) / 0.75;
    let b = (duration - 0.417) / 0.111;
    let c = (y0 - 0.124) / 0.057;
    let e = (y1 - 0.088) / 0.026;
    let mean = (d / duration.max(0.14) - 2.672) / 2.41;
    let features = [
        a,
        b,
        v,
        coast,
        c,
        e,
        mean,
        v * b,
        mean * b,
        mean * c,
        c * e,
        a * a,
        v * v,
        coast * mean,
    ]
    .map(|x| x.clamp(-3., 3.));
    let mut y = predict("swing", features.to_vec(), "sd", "w", "lo", "hi", 3.15);
    let mut prev = 0_f64;
    for row in y.as_chunks_mut::<5>().0 {
        prev = prev.max(row[0].min(1.));
        row[0] = prev;
    }
    y[..3].fill(0.);
    y[80..83].copy_from_slice(&[1., 0., 0.]);
    let knots: [f64; 17] = std::array::from_fn(|k| k as f64 / 16.);
    PchipTable::new(&knots, &y)
}

pub(super) fn repair(rows: &mut [Col], a: &Rail, t: &[f64], power: f64) -> Result<(), AjianError> {
    let (p, mut r) = fk(rows);
    let hz = a.plan.p.hz;
    let j = if a.plan.p.left { 71 } else { 85 };
    let (windows, low) = contact(&p, &r, j, t, hz, -a.drop);
    let &[(first, i), (n, _), ..] = windows.as_slice() else {
        return Ok(());
    };
    if t[first] <= -0.062
        || t[first] >= 0.141
        || t[i] <= 0.049
        || t[i] >= 0.286
        || t[n] <= 0.244
        || t[n] >= 0.926
        || ((n - i) as f64) < (0.128 * hz).max(4.)
    {
        return Ok(());
    }
    let duration = t[n] - t[i];
    let mut delta = sub(p[n][j], p[i][j]);
    delta[1] = 0.;
    let d = length(delta);
    let weight = ease(d, 0.89, 1.316) * power;
    if weight <= 0. {
        return Ok(());
    }
    let f = unit(delta);
    let side = scale(cross(EY, f), if j == 71 { -1. } else { 1. });
    let base = smooth3(
        &p.iter().map(|v| mix3(v[1], v[3], 0.21)).collect::<Vec<_>>(),
        hz * 0.046,
    );
    let speed = |lo: f64, hi: f64| {
        let range = t.partition_point(|&u| u <= lo)..t.partition_point(|&u| u < hi);
        let count = range.len();
        range
            .map(|k| {
                let (l, h) = (k.saturating_sub(1), (k + 1).min(t.len() - 1));
                dot3(sub(base[h], base[l]), f) / (t[h] - t[l])
            })
            .sum::<f64>()
            / count as f64
    };
    let v0 = speed(t[i] - 0.097, t[i] + 0.049);
    let v1 = speed(t[n] - 0.035, t[n] + 0.117);
    let curve = trajectory(
        d,
        duration,
        v0,
        v1,
        p[i][j][1] + a.drop,
        p[n][j][1] + a.drop,
    );
    let mut wanted = Vec::with_capacity(t.len());
    let mut floor = Vec::with_capacity(t.len());
    let mut mask = Vec::with_capacity(t.len());
    for (k, &time) in t.iter().enumerate() {
        let u = (time - t[i]) / duration;
        let phase = curve.eval(u.clamp(0., 1.));
        let mut aim = add(p[i][j], add(scale(delta, phase[0]), scale(side, phase[1])));
        aim[1] = mix(p[i][j][1], p[n][j][1], u.clamp(0., 1.)) + phase[2];
        let blend = smoother(u, -0.073, 0.211) * (1. - smoother(u, 0.738, 1.061));
        mask.push(blend);
        wanted.push(mix3(p[k][j], aim, 0.76 * blend));
        floor.push(p[k][j][1] - low[k] + 0.0022);
    }
    let clear = |points: &[Vec3], width, eps| {
        envelope(
            &points
                .iter()
                .zip(&floor)
                .map(|(v, y)| y - v[1])
                .collect::<Vec<_>>(),
            width,
            eps,
        )
    };
    let lift = clear(&wanted, 0.027 * hz, 0.002);
    let (l, b) = (length(bone(j - 1)), length(bone(j)));
    let (sum, twice) = (l * l + b * b, 2. * l * b);
    let mut angles = Vec::with_capacity(t.len());
    for (k, v) in wanted.iter_mut().enumerate() {
        v[1] += lift[k] * mask[k];
        let reach = length(sub(*v, p[k][j - 2])).clamp(0.16, leg() - 0.00028);
        angles.push(((reach * reach - sum) / twice).clamp(-1., 1.).acos());
    }
    let lo = t[i] - 0.029 - 0.056 * ease(v0, 1.85, 3.448);
    let smoothed = smooth(&angles, hz * 0.042);
    for (k, v) in wanted.iter_mut().enumerate() {
        mask[k] =
            smoother(t[k], lo, t[i] + 0.079) * (1. - smoother(t[k], t[n] - 0.079, t[n] + 0.037));
        let angle = mix(angles[k], smoothed[k], 0.85 * mask[k]);
        let hip = p[k][j - 2];
        *v = add(
            hip,
            scale(
                unit(sub(*v, hip)),
                (sum + twice * angle.cos()).max(0.001).sqrt(),
            ),
        );
    }
    let lift = clear(&wanted, 0.015 * hz, 0.0018);
    for (k, v) in wanted.iter_mut().enumerate() {
        v[1] += lift[k];
        *v = scale(sub(*v, p[k][j]), mask[k]);
    }
    let prior = rows.to_vec();
    rephase(rows, &p, &mut r, j, &wanted, |k| mask[k] > 0.)?;
    blend_motion(rows, &prior, |_| weight)
}
