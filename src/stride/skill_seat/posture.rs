//! Weight transfer, the trunk above it and the gaze. Foot spacing, the seated
//! pelvis and the hand supports are geometric constraints; the fitted field
//! supplies coordinated phases on both sides of contact.
use super::*;
use crate::stride::{action::soften, signal::interp};

fn bell(x: f64, width: f64) -> f64 {
    (-(x / width).powi(2)).exp()
}

/// Fit both ends of the hip travel on the task clock, keeping its measured
/// asymmetry, and suppress the ringing at rest.
fn normalize(stamp: &[f64], y: &[f64]) -> Col {
    let stand = interp(-1.34, stamp, y);
    let seated = interp(1.34, stamp, y);
    stamp
        .iter()
        .zip(y)
        .map(|(&x, y)| {
            let low = limit((y - stand) / (seated - stand), 0., 1., 0.009);
            mix(low * ease(x, -1.24, -0.57), 1., smoother(x, 0.586, 1.19))
        })
        .collect()
}

pub(super) fn support(a: &mut Sit) {
    let down = normalize(&a.u, &a.lower["level"]);
    let up = normalize(&a.v, &a.raise["level"]);
    a.level = a.col(|i| down[i] * (1. - up[i]));
    a.act = a.col(|i| smoother(a.u[i], -1.674, -0.682) * (1. - smoother(a.v[i], 0.592, 1.723)));
    a.rest = a.col(|i| smoother(a.u[i], 0.544, 1.602) * (1. - smoother(a.v[i], -1.58, -0.456)));
    a.energy = a.col(|i| 4. * a.level[i] * (1. - a.level[i]));
    let (life, seed, height) = (a.p.life, a.p.seed as f64, a.p.height);
    let sofa = f64::from(a.p.style == Style::Sofa);
    let delta = 0.456 - height;
    let anchor = a.p.lean * RAD;
    let hips = -0.313 + anchor * 0.546;
    let pad = field::support_height(height, a.depth, a.p.width, a.p.stagger, hips);
    let sink = if sofa > 0. { 0.004 } else { 0.0009 };
    let n = a.st.t.len();
    let mut sag = Col::with_capacity(n);
    let (mut breath, mut tilt) = (Col::with_capacity(n), Col::with_capacity(n));
    let (mut pitch, mut back) = (Col::with_capacity(n), Col::with_capacity(n));
    for i in 0..n {
        let (t, u, v) = (a.st.t[i], a.u[i], a.v[i]);
        let (m, w, pause, exertion) = (a.level[i], a.act[i], a.rest[i], a.energy[i]);
        let glance = (t * 1.75 + seed * 0.16).sin();
        let rot = 0.0093 * glance * life;
        let effort = mix(1., 1. + delta * 1.243, ease(exertion, 0., 0.411));
        // The measured tilts of pelvis and rib cage are separate cues. Extra
        // transfer reaches its peak before standing upright.
        let takeoff = smoother(t, a.sit + 0.31 * a.down, a.rise - 0.61 * a.up);
        let weight = exertion * (0.037 + 0.052 * takeoff);
        let aim = limit(a.signal(i, "hips", hips), -0.44, 0.442, 0.038)
            + weight * 1.108
            + 0.027 * exertion
            + 0.059 * delta * exertion
            + 0.009 * glance * pause * life;
        // The contact plane varies a little as the pelvis rolls on it.
        let seat = height + pad + 0.0047 * (aim - hips) - sink;
        let impact = bell(u - 0.85, 0.164) * (0.0079 + 0.024 * delta + 0.007 * sofa);
        let bounce = 0.00272 * ((u - 0.893) * 6.48).sin() * bell(u - 1.252, 0.46);
        let relax = 0.0017 * (3.573 * t + 0.717 * seed).sin() * pause * life;
        // Start and end travel with the gait even while a foot takes off.
        let advance = limit(a.signal(i, "advance", 0.) / a.depth, 0., 1., 0.023);
        let natural = mix(1. - m, advance, 0.424);
        let settled = mix(limit(1. - natural, 0., 1., 0.024) * w, 1., pause);
        let sway = a.s * (0.024 * bell(u + 0.18, 0.608) - 0.024 * bell(v + 0.17, 0.589))
            + 0.048 * a.signal(i, "lateral", 0.)
            + 0.0058 * (t * 1.49 + seed * 0.38).sin() * pause * life;
        let lean = limit(
            a.signal(i, "lean", anchor) * effort + 0.072 * exertion + weight + pause * rot,
            -0.246,
            0.946,
            0.032,
        );
        let curve = limit(
            a.signal(i, "back", 0.142 + anchor * 0.86) * effort
                + 0.029 * exertion
                + 0.78 * weight
                + pause * rot,
            -0.209,
            1.123,
            0.041,
        );
        let root = &mut a.st.root[i];
        root[0] = mix(root[0], a.chair[0] + sway, 0.92 * w);
        root[1] = mix(root[1], seat, m) - impact + bounce + relax;
        root[2] = mix(root[2], a.chair[2], settled)
            + 0.0042 * life * pause * (1.73 * t + seed * 0.06).sin();
        sag.push(settled);
        breath.push(rot);
        tilt.push(aim);
        pitch.push(lean);
        back.push(limit(curve, lean - 0.081, lean + 0.322, 0.046));
    }
    (a.breath, a.tilt, a.pitch, a.back) = (breath, tilt, pitch, back);
    depart::carry_root(a, &sag);
}

pub(super) fn axial(a: &mut Sit) {
    let p = &a.p;
    let (life, seed, s) = (p.life, p.seed as f64, a.s);
    let (walk_in, walk_out) = (p.start == Limit::Walk, p.end == Limit::Walk);
    let wind = if walk_in { -0.21 * p.entry * RAD } else { 0. };
    let turned_early = a.opening.as_ref().map_or(0., |o| o.delta);
    let out = if walk_out {
        p.exit * RAD - turned_early
    } else {
        0.
    };
    let incoming = if walk_in { p.entry.signum() } else { -s };
    let outgoing = if walk_out && p.exit.abs() > 0.1 {
        p.exit.signum()
    } else {
        s
    };
    let n = a.st.t.len();
    let mut spin = Col::with_capacity(n);
    let mut goals: [Vec<Mat3>; 7] = std::array::from_fn(|_| Vec::with_capacity(n));
    for i in 0..n {
        let (t, u, v, h) = (a.st.t[i], a.u[i], a.v[i], a.st.h[i]);
        let (pause, effort, level) = (a.rest[i], a.energy[i], a.level[i]);
        let (lead, backlag, cue) = a
            .opening
            .as_ref()
            .map_or((0., 0., 0.), |o| (o.lead[i], o.backlag[i], o.cue[i]));
        // Lateral transfer is separate from which hand will be used.
        let pre = &a.st.pre[i];
        let hips = wrap(lateral_yaw(&pre[1]) - h);
        let chest = wrap(lateral_yaw(&pre[3]) - h);
        let room = a.breath[i] + 0.015 * (t * 3.83 + seed * 0.76).cos() * life;
        let leave = smoother(v, -0.66, 0.483) * (1. - smoother(v, 0.651, 1.67));
        let greet = bell(u + 1.141, 0.486);
        let glance_aside =
            p.look * RAD * smoother(u, 0.61, 1.472) * (1. - smoother(v, -1.315, -0.33));
        let direction = s * limit(a.signal(i, "yaw", 0.063) * 0.55, -0.102, 0.152, 0.022);
        let forward = mix(0.41 * hips, 0.023 * s + 0.76 * room, pause);
        let turn = mix(
            0.24 * chest + 0.56 * direction,
            0.04 * s + room + 0.134 * glance_aside,
            pause,
        ) + 0.102 * out * leave
            + wind * greet * 0.37
            + 0.772 * backlag;
        let offset = s * (0.062 * effort + 0.037 * pause) + a.breath[i];
        let change = smoother(t, a.sit + 0.28 * a.down, a.rise - 0.45 * a.up);
        let side = mix(incoming, outgoing, change);
        // As pressure moves onto the outside foot the opposite shoulder
        // catches up later and the spine untwists on the next step.
        let balance = limit(side * a.signal(i, "balance", 0.042), -0.154, 0.154, 0.017);
        let lean_out = 0.051 * outgoing * bell(v + 0.251, 0.62)
            + 0.032 * s * bell(u + 0.167, 0.692)
            + 0.012 * life * (2.79 * t + 0.04 * seed).sin();
        let bend_line = limit(balance + lean_out, -0.192, 0.192, 0.018);
        let hip_line = limit(side * a.signal(i, "tilt", 0.014), -0.117, 0.117, 0.013);
        let shoulder_line = limit(side * a.signal(i, "shoulder", -0.051), -0.196, 0.196, 0.018);
        let rot = |yaw, x, z| mul_mat(&ry(yaw), &xyz(x, 0., z));
        // Distribute flexion, leaving a small posterior tilt in the seat.
        let tilt = a.tilt[i];
        let bend = limit(
            (0.411 * a.pitch[i] - 0.154 * tilt - 0.135 * a.back[i] - 0.013) / 0.122,
            -0.43,
            0.973,
            0.035,
        );
        let bend = limit(bend, tilt - 0.357, tilt + 0.594, 0.028);
        let rib = limit(a.back[i], bend - 0.496, bend + 0.573, 0.034);
        let top = rot(
            h + turn,
            rib,
            offset * 0.133 - 0.424 * bend_line + 0.829 * shoulder_line,
        );
        // Look into the outgoing path before the step. Looking down at the
        // knees is a brief cue; once seated, look ahead.
        let glance = (0.685 + 0.315 * effort.clamp(0., 1.))
            * limit(a.signal(i, "pitch", 0.093), -0.161, 0.868, 0.04);
        let mut face = mix(yaw(mv(&pre[5], EZ)), h, 0.785)
            + 0.69 * turn
            + 0.672 * glance_aside
            + 0.042 * s
            + 0.637 * room;
        if walk_in {
            face += 0.285 * wind * greet;
        }
        if walk_out {
            face += 0.302 * out * (1. - smoother(v, 0.365, 1.628)) * smoother(v, -1.031, 0.342);
        }
        face += lead - 0.68 * turn * cue;
        let collar = |side: f64| {
            mul_mat(
                &top,
                &xyz(0., -side * (0.075 + 0.133 * level), side * -0.074 * level),
            )
        };
        let frames = [
            rot(h + forward, tilt, -offset * 0.32 + 0.56 * hip_line),
            rot(
                h + mix(forward, turn, 0.53),
                bend,
                offset * 0.18 - 1.15 * bend_line,
            ),
            top,
            rot(
                mix(face, h + turn, 0.484),
                mix(glance, rib, 0.49),
                offset * 0.387 - 0.608 * bend_line,
            ),
            rot(
                face,
                glance + 0.33 * room,
                offset * 0.232 - 0.363 * bend_line,
            ),
            collar(-1.),
            collar(1.),
        ];
        for (goal, frame) in goals.iter_mut().zip(frames) {
            goal.push(frame);
        }
        spin.push(forward);
    }
    for (j, goal) in [1, 2, 3, 4, 5, 6, 32].into_iter().zip(&goals) {
        let mut track = combine_rot(&joint(&a.st.pre, j), goal, &a.act);
        if matches!(j, 4 | 5) {
            track = soften(&track, 0.043 * a.st.hz);
        }
        for (row, rot) in a.st.r.iter_mut().zip(track) {
            row[j] = rot;
        }
    }
    // Grounded feet keep the anchors of the previous step. Seat height never
    // adjusts the legs by pushing the ankles through the ground.
    for (foot, s) in a.st.feet.iter_mut().zip([-1., 1.]) {
        for (pole, level) in foot.pole.iter_mut().zip(&a.level) {
            *pole = mix(*pole, s * (0.042 + a.p.width * 0.9), *level);
        }
    }
    plant(&mut a.st, &a.act, &spin);
}
