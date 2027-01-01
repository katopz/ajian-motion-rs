//! Decelerate the incident gait without resetting its incoming step phase.
use super::super::{
    changes, course, phase,
    signal::{gradient, interpolate, sample},
    state::{Course, Runner},
};
use super::*;
use skill_misstep::Trip;

fn impulse(v: f64, c: f64, loss: f64, air: f64) -> Col {
    let m = group("impulse");
    let v = v.clamp(0.89, 5.8);
    let pace = (v - 2.36) / 1.31;
    let quick = ((v - 1.48) / 1.16).clamp(0., 1.);
    let heavy = ((v - 3.27) / 1.52).clamp(0., 1.);
    let mut x = [
        pace,
        quick,
        heavy,
        c,
        pace * c,
        loss,
        loss * quick,
        air,
        air * quick,
    ];
    for (i, u) in x.iter_mut().enumerate() {
        *u = (*u - m.vec("avg")[i]) / m.vec("spread")[i];
    }
    let mut y = m.vec("base").to_vec();
    combine_into(&x, m.vec("W"), &mut y);
    for (i, u) in y.iter_mut().enumerate() {
        *u = u.clamp(m.vec("min")[i], m.vec("max")[i]);
    }
    // Separate the two halves of a monotone speed profile at the midpoint.
    let b = &mut y[13..34];
    let mut prev = 1_f64;
    for u in &mut *b {
        prev = prev.min(u.max(0.));
        *u = prev;
    }
    let (first, mid, last) = (b[0], b[10], b[20]);
    for (i, u) in b.iter_mut().enumerate() {
        *u = if i < 10 {
            0.5 + 0.5 * ((*u - mid) / (first - mid).max(0.07)).clamp(0., 1.)
        } else {
            0.5 * ((*u - last) / (mid - last).max(0.07)).clamp(0., 1.)
        };
    }
    y
}

pub(super) fn stop(cfg: &Value, trip: &mut Trip) -> Result<(f64, f64), AjianError> {
    let get = |k, d| field(cfg, k, d);
    let v = get("speed", 1.58);

    let force = get("force", 0.84);
    let drift = get("drift", 0.103).abs();

    let driver = ease(v, 1.7, 3.65);
    let loss = (0.371 + 0.461 * force + 0.247 * drift / 0.382).clamp(0., 1.);
    let moment = trip.peak
        + get("pace", 1.) * (0.194 + 0.067 * driver + 0.069 * force + 0.027 * loss)
        + 0.106 * driver;
    let target = if cfg["right"].as_bool() == Some(true) {
        -1.
    } else {
        1.
    } * get("turn", 0.)
        * RAD;
    let t = &trip.t;
    let old = &trip.q;

    let heading: Col = old
        .h
        .iter()
        .zip(t)
        .map(|(&h, &u)| mix(h, target, smoother(u, trip.peak * 0.31, moment + 0.086)))
        .collect();
    let mut middle: Col = heading
        .iter()
        .zip(t)
        .filter(|&(_, &u)| u > -0.02 && u < moment)
        .map(|(&h, _)| h)
        .collect();
    middle.sort_unstable_by(f64::total_cmp);
    let mid = middle.len() / 2;
    let side = ((0.5 * (middle[mid] + middle[(middle.len() - 1) / 2]) - target).abs() / 0.873
        + 0.46 * drift)
        .min(1.);
    let result = course_stop(
        cfg,
        Stop {
            speed: v,
            side,
            loss,
            air: 0.,
            moment,
            t,
            phase: &old.phase,
            rate: &old.rate,
            heading: &heading,
            origin: [0.; 3],
            binding: None,
        },
    )?;
    trip.q = result.stride;
    Ok((result.anchor, result.rear))
}

pub(in crate::stride) struct Stop<'a> {
    pub speed: f64,
    pub side: f64,
    pub loss: f64,
    pub air: f64,
    pub moment: f64,
    pub t: &'a [f64],
    pub phase: &'a [f64],
    pub rate: &'a [f64],
    pub heading: &'a [f64],
    pub origin: Vec3,
    pub binding: Option<Binding>,
}
#[derive(Clone, Copy)]
pub(in crate::stride) struct Binding {
    pub touch: f64,
    pub plant: f64,
    pub steps: usize,
}
pub(in crate::stride) struct Braked {
    pub stride: Stride,
    pub anchor: f64,
    pub rear: f64,
    #[cfg(feature = "skills-traversal")]
    pub steady: f64,
}
pub(in crate::stride) fn course_stop(cfg: &Value, input: Stop<'_>) -> Result<Braked, AjianError> {
    let Stop {
        speed: v,
        side,
        loss,
        air,
        moment,
        t,
        phase: ph,
        rate,
        heading,
        origin,
        binding,
    } = input;
    let get = |k, d| field(cfg, k, d);
    let hz = get("hz", 60.);
    let gain = get("support", 1.);
    let n = t.len();
    let pred = impulse(v, side, loss, air);
    let tc: Col = t.iter().map(|u| u - t[0]).collect();
    let at = moment - t[0];
    let duration = tc[n - 1];
    let mut gait = Course::gait(
        vec![],
        vec![],
        false,
        get("seed", 44.) as u64,
        (0.466 + 0.224 * loss + 0.117 * air).clamp(0.16, 0.973),
    );
    gait.hz = hz;
    gait.arm = get("arm", 1.);
    gait.life = get("life", 0.91);
    gait.skill = true;
    gait.predict = true;
    gait.runner = Runner::Kinetic;
    let c = gait.course.as_mut().unwrap();
    c.stance = 0.177 + 0.04 * loss + 0.032 * air;
    c.brake = 0.942 - 0.067 * loss;
    let span = |c: &Course| course::ramp(c, v, 0., 0.).dt;
    let pulse = pred[0] + pred[1];
    let half = mix(span(c), (0.971 * pulse).clamp(0.411, 0.864), 0.724 * gain)
        .min(at - 0.029)
        .min(duration - at - 0.058);
    if half < 0.265 {
        return refuse("Too little time for a complete braking stride");
    }
    let width = (mix(c.stance, pred[3].clamp(0.145, 0.335), 0.722 * gain) * get("space", 1.))
        .clamp(0.126, 0.358);
    let split = mix(
        0.062 + 0.091 * ease(v, 1.28, 2.57),
        pred[4].clamp(0.048, 0.312),
        0.81 * gain,
    );
    c.stance = width.clamp(0.131, 0.297);
    c.brake = 1.;
    c.brake = (half / span(c)).clamp(0.55, 1.54);
    let half = span(c);
    if at <= half + 0.001 || at >= duration - half - 0.01 {
        return refuse("Insufficient time to stop");
    }
    c.levels = vec![[v, at - half], [0., duration - at - half]];
    let (timed, ramps, stops) = course::schedule_levels(&gait, &[Some(0.), None])?;
    let mut a = phase::begin(timed)?;
    a.ramps = ramps;
    a.stops = stops;
    course::pace(&mut a)?;
    if a.window.len() != n {
        return refuse("Unexpected recovery grid size");
    }
    let sigma = a.col(|i| (a.t[i] - at) / half);
    let bias = ((pred[1] - pred[0]) / pulse).clamp(-0.282, 0.287);
    let knots: Vec<_> = pred[13..34]
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let x = i as f64 * 0.1 - 1.;
            [x + bias * x.abs() * (1. - x.abs()), y]
        })
        .collect();
    let speed = smooth(&interpolate(&sigma, &knots, 0.), 0.063 * hz);
    let raw = smooth(&sample(&tc, rate, &a.t), 0.025 * hz);
    a.v = a.col(|i| (raw[i] * mix(a.v[i] / v, speed[i], gain * 0.753).clamp(0., 1.)).max(0.));
    a.s = integrate(&a.v, &a.t);
    a.route_length = a.s[a.window.end - 1] - a.s[a.pad];
    a.heading = sample(&tc, heading, &a.t);
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, 0.048 * hz);
    let dx = integrate(&a.col(|i| a.v[i] * a.heading[i].sin()), &a.t);
    let dz = integrate(&a.col(|i| a.v[i] * a.heading[i].cos()), &a.t);
    a.path = (0..a.n())
        .map(|i| [dx[i] - dx[a.pad], 0., dz[i] - dz[a.pad]])
        .collect();
    let end = a.n() - 1;
    let travel = a.s[end];
    a.stops[0].pos = a.path[end];
    a.stops[0].h = a.heading_slow[end];
    a.stops[0].travel = travel;
    let drive = a.ramps[0].drive;
    let dist = (0.253 + 0.079 * drive + 0.024 * ease(v, 3., 4.6))
        .min(travel - interp(a.ramps[0].tc, &a.t, &a.s) + 0.104);
    let dist = if gain == 0. {
        dist
    } else {
        mix(dist, pred[2] + 0.047, gain * (0.34 + 0.09 * loss)).clamp(0.132, 0.42)
    };
    let anchor = interp(travel - dist, &a.s, &a.t).clamp(at - 0.264, at + 0.201);
    let anchor = binding.map_or(anchor, |b| b.plant);
    a.ramps[0].tm = anchor;
    course::step_clock(&mut a)?;
    let offset = if let Some(b) = binding {
        // A vault fixes the landing foot and the number of transfers.
        if b.steps > 0 {
            let phase = interp(b.touch, &a.t, &a.tau);
            if phase > -0.034 {
                return refuse("Unavailable landing time");
            }
            let ratio = (-(b.steps as f64 - 0.128) / phase).clamp(0.756, 1.214);
            for (u, tau) in a.t.iter().zip(&mut a.tau) {
                let fade = smoother(*u, b.touch - 0.374, b.touch - 0.031)
                    * (1. - smoother(*u, anchor + 0.04, anchor + 0.247));
                *tau *= 1. + fade * (ratio - 1.);
            }
        }
        ((b.steps + 1) % 2) as f64
    } else {
        let reach = a.col(|i| a.t[i] - anchor);
        let original = a.col(|i| {
            let u = a.t[i];
            2. * (interp(u, &tc, ph)
                + u.min(0.) * (ph[2] - ph[0]) / tc[2]
                + (u - duration).max(0.) * (ph[n - 1] - ph[n - 3]) / (duration - tc[n - 3]))
        });
        let offset = interp(-0.214, &reach, &a.col(|i| original[i] - a.tau[i])).round_ties_even();
        let mut time = a.col(|i| {
            mix(
                original[i] - offset,
                a.tau[i],
                smoother(reach[i], -0.798, 0.081),
            )
        });
        if gradient(&time, &a.t).iter().any(|v| *v < 0.411) {
            time = a.col(|i| mix(original[i] - offset, a.tau[i], ease(reach[i], -1.075, 0.19)));
        }
        let zero = interp(0., &reach, &time);
        a.tau = a.col(|i| {
            time[i] - zero * smoother(reach[i], -0.281, 0.) * (1. - smoother(reach[i], 0., 0.245))
        });
        offset
    };
    a.cad = gradient(&a.tau, &a.t)
        .into_iter()
        .map(|x| x * 60.)
        .collect();
    if a.cad.iter().any(|x| *x < 1.) {
        return refuse("Non-positive stop cadence");
    }
    let parity = offset.rem_euclid(2.);
    a.p.left_lead = parity != 0.;
    a.ramps[0].s = if a.p.left_lead { -1. } else { 1. };
    a.ramps[0].k = 0.;
    a.stops[0].sign = a.ramps[0].s;
    a.stops[0].bias = split;
    a.stops[0].width = width;
    a.phi = a.col(|i| (a.tau[i] + parity) * 0.5);
    phase::decode(&mut a);
    changes::coordinate(&mut a);
    let bend = (pred[6] - 0.041 - 0.039 * drive).clamp(-0.008, 0.116);
    let fold = ((pred[9] - 0.47 * pred[5]) * RAD).clamp(-0.078, 0.198);
    for (i, &u) in sigma.iter().enumerate() {
        let curve = smoother(u, -0.86, -0.142) * (1. - smoother(u, 0.407, 1.516));
        let more = curve * gain * (0.22 + 0.28 * air + 0.13 * loss);
        a.low_hip[i] += more * bend;
        a.bias[i] -= more * 0.013;
        a.lean_f[i] += fold * more;
        a.extra_lean[i] += fold * more * (1. - a.lean_w[i]);
        a.lean_rib[i] += fold * more;
        a.armlife[i] *= 1. - 0.071 * gain * curve * loss;
    }
    let rear = interp(0.92, &a.tau, &a.t);
    #[cfg(feature = "skills-traversal")]
    let steady = interp(1.26, &a.tau, &a.t);
    let (solved, feet) = changes::finish_with_feet(a);
    let a = &solved.a;
    let shift = sub(origin, interp3(0., t, &a.path[a.window.clone()]));
    let initial = (a.phi[a.window.start] - ph[0]).round_ties_even();
    Ok(Braked {
        stride: from_solved(solved, feet, shift, initial),
        anchor: anchor + t[0],
        rear,
        #[cfg(feature = "skills-traversal")]
        steady,
    })
}
