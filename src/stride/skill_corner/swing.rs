//! Use the passing ankles to estimate clearance, then share a touchdown
//! correction between the incoming swing and its next support.
use super::*;

pub(in crate::stride) fn repair(a: &State, feet: &mut [Foot; 2]) {
    let hz = a.p.hz;
    let z = smooth(
        &a.col(|i| mv(&tr(&a.r[i]), sub(feet[1].ank[i], feet[0].ank[i]))[2]),
        0.019 * hz,
    );
    for (f, s) in feet.iter_mut().zip([-1., 1.]) {
        let (profile, band) = passage(a, &z, s);
        let mut roll = Vec::with_capacity(a.n());
        let mut height = Vec::with_capacity(a.n());
        for i in 0..a.n() {
            let (h, z) = feet::rocker(&a.p, f.p[i], f.toe[i]);
            height.push(f.ank[i][1] - h);
            roll.push(sub(f.ank[i], scale(mv(&ry(f.yaw[i]), EZ), z)));
        }
        let path = derivative(&smooth3(&roll, 0.024 * hz), &a.t);
        let mut activity = Vec::with_capacity(a.n());
        let mut lifted = Vec::with_capacity(a.n());
        let mut guard = Vec::with_capacity(a.n());
        for i in 0..a.n() {
            let air = smoother(mv(&tr(&a.r[i]), path[i])[2], 0.542, 1.414);
            let unbound =
                smoother(f.lift[i], 0.0007, 0.014).max(air * smoother(band[i], 0.001, 0.61));
            let active = (1. - smoother(f.lock[i], 0.007, 0.373)) * unbound;
            let lower = (0.0219 + 0.0053 * smoother(a.v[i], 0.57, 1.18)) * band[i];
            let predicted = (0.926 * profile[i] + 0.0023 * band[i])
                .min((0.035 + 0.035 * smoother(a.v[i], 2.12, 3.35)) * band[i]);
            let diff = lower.max(predicted) - height[i];
            guard.push(0.891 * active * band[i] * (1. - smoother(-diff, 0.009, 0.067)));
            lifted.push((0.0028 * logaddexp(0., diff / 0.0028)).min(0.048) * unbound * band[i]);
            activity.push(active);
        }
        let explicit = f.explicit.get_or_insert_with(|| vec![0.; a.n()]);
        for (i, g) in smooth(&guard, 0.014 * hz).into_iter().enumerate() {
            explicit[i] = explicit[i].max(g);
        }
        for (i, x) in smooth(&lifted, 0.025 * hz).into_iter().enumerate() {
            let d = x * activity[i];
            f.ank[i][1] += d;
            f.lift[i] += d;
        }
        patch(a, f);
    }
}

fn passage(a: &State, z: &[f64], sign: f64) -> (Col, Col) {
    let m = group("turn_lift");
    let bins = m.vec("speed");
    let times = m.vec("times");
    let y = m.arr("passage");
    let mut target = vec![0.; times.len()];
    let mut profile = vec![0f64; a.n()];
    let mut window = profile.clone();
    for (k, x) in z.windows(2).enumerate() {
        if x[0] * sign >= 0. || x[1] * sign < 0. {
            continue;
        }
        let at = a.t[k] - x[0] / (x[1] - x[0]) / a.p.hz;
        let speed = interp(at, &a.t, &a.v);
        let lo = a.t.partition_point(|&t| t <= at - 0.16);
        let hi = a.t.partition_point(|&t| t < at + 0.16);
        if speed < 0.49 || phase::span(&z[lo..hi]) < 0.25 {
            continue;
        }
        let j = bins
            .partition_point(|&v| v < speed)
            .clamp(1, bins.len() - 1);
        let alpha = lin(speed, bins[j - 1], bins[j]);
        let (left, right) = (y.row(j - 1), y.row(j));
        for (i, v) in target.iter_mut().enumerate() {
            *v = mix(left[i * 5 + 1], right[i * 5 + 1], alpha);
        }
        let span = (0.311 - 0.023 * speed).clamp(0.167, 0.276);
        for i in a.t.partition_point(|&t| t <= at - 0.171)..a.t.partition_point(|&t| t < at + span)
        {
            let u = a.t[i] - at;
            let band = smoother(u, -0.171, -0.074) * (1. - smoother(u, 0.115, span));
            profile[i] = profile[i].max(band * interp(u, times, &target));
            window[i] = window[i].max(band);
        }
    }
    (profile, window)
}

fn patch(a: &State, f: &mut Foot) {
    let t = &a.t;
    let hz = a.p.hz;
    let mut ground = Vec::with_capacity(a.n());
    let mut floor = Vec::with_capacity(a.n());
    for i in 0..a.n() {
        let (h, z) = feet::rocker(&a.p, f.p[i], f.toe[i]);
        let mut p = sub(f.ank[i], mv(&ry(f.yaw[i]), [0., h, z]));
        floor.push(p[1]);
        p[1] = 0.;
        ground.push(p);
    }
    let delta = derivative(&smooth3(&ground, 0.017 * hz), t);
    let mut plant = vec![[0.; 3]; a.n()];
    let mut advance = plant.clone();
    let on: Vec<_> = f.lock.iter().map(|&u| u > 0.935).collect();
    for (ix, end) in intervals(&on) {
        let last = end - 1;
        let speed = a.v[ix];
        if (ix as f64) < 0.232 * hz || ((last - ix) as f64) < 0.031 * hz || speed < 0.59 {
            continue;
        }
        let at = t[ix - 1]
            + (t[ix] - t[ix - 1]) * (0.935 - f.lock[ix - 1])
                / (f.lock[ix] - f.lock[ix - 1]).max(1e-7);
        let v0 = ground[last.min(ix + (0.025 * hz) as usize)];
        let active =
            t.partition_point(|&v| v - at <= -0.136)..t.partition_point(|&v| v - at < -0.011);
        if active.len() < 2 {
            continue;
        }
        let (mut sum, mut total, mut risk, mut weight) = (0., 0., 0f64, 0.);
        let mut back = [0.; 3];
        for i in active {
            let u = t[i] - at;
            let near = (-0.5 * ((u + 0.05) / 0.036).powi(2)).exp();
            let v = length(delta[i]);
            let slip = (1. - smoother(floor[i], 0.003, 0.027)) * smoother(v, 0.55, 2.09);
            sum += near * slip;
            total += near;
            let w = (0.11 + slip) * near;
            weight += w;
            let gap = sub(ground[i], v0);
            back = add(back, scale(add(gap, scale(delta[i], -u * 0.59)), w));
            risk = risk.max(
                (1. - smoother(floor[i], 0.006, 0.020))
                    * smoother(length(gap), 0.017, 0.103)
                    * smoother(v, 0.914, 2.41),
            );
        }
        let strength = smoother(
            sum / total * (1. - 0.65 * ease(speed, 2.91, 4.2)),
            0.043,
            0.457,
        ) * smoother(speed, 1.19, 2.03)
            * smoother(risk, 0.123, 0.714);
        if strength < 0.002 {
            continue;
        }
        let [x, _, z] = scale(mv(&tr(&a.r[ix]), scale(back, 1. / weight)), 0.84);
        let shift = scale(
            mv(
                &a.r[ix],
                [x.clamp(-0.042, 0.042), 0., z.clamp(-0.056, 0.056)],
            ),
            0.879 * strength,
        );
        let cap = 0.043 + speed * 0.0026;
        for i in
            t.partition_point(|&v| v <= at - 0.163)..t.partition_point(|&v| v < t[last] + 0.151)
        {
            let u = t[i] - at;
            let d = scale(
                shift,
                smoother(u, -0.093, 0.006)
                    * (1. - smoother(t[i], t[last] + 0.016, t[last] + 0.151)),
            );
            plant[i] = add(plant[i], d);
            let early = smoother(u, -0.163, -0.009) * (1. - smoother(u, -0.012, 0.046));
            let proposal = scale(sub(add(v0, shift), add(ground[i], d)), early * strength);
            let len = length(proposal);
            advance[i] = add(
                advance[i],
                scale(proposal, (len / cap).tanh() * cap / len.max(1e-7)),
            );
        }
    }
    for (i, p) in plant.into_iter().enumerate() {
        advance[i] = add(advance[i], p);
        f.anchor[i] = add(f.anchor[i], p);
    }
    for (ank, d) in f.ank.iter_mut().zip(smooth3(&advance, hz * 0.022)) {
        *ank = add(*ank, d);
    }
}
