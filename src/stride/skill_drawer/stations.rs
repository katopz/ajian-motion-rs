//! Coordinate two stationary tasks and the walk between them on one clock.
use crate::stride::{
    action::{combine_rot, legs_from_anchors, soften, Anchor},
    changes, course,
    feet::rocker,
    field, phase,
    reach::{hand_orientation, joint_offset, wrist_cap, ArmReach},
    signal::{gradient, integrate, interp, interp3},
    skill_force::rot_arm,
    skill_grip::{holding_point, shape_at, wrist},
    skill_station::timings,
    state::{Col, Course, Gait, Runner, State},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{cross, mul_mat, mv, Mat3, Vec3},
};
use serde_json::Value;
use std::f64::consts::PI;

/// Solved locomotion around a stop, on the clip's own frames.
pub(in crate::stride) struct Station {
    pub t: Col,
    pub h: Col,
    pub hz: f64,
    pub c: f64,
    pub depart: f64,
    pub step: f64,
    pub dest: f64,
    pub swing: f64,
    pub target_angle: f64,
    pub r: World,
    pub pre: World,
    pub root: Vec<Vec3>,
    pub axes: Vec<Mat3>,
    pub first: Vec3,
    pub last: Vec3,
    pub(in crate::stride) feet: [Anchor; 2],
    pivot_angle: f64,
    gait: Gait,
}

// A nearly stationary pelvis cannot give enough warning of the turn.
// Time heading against the departure step and shorten only that stride.
fn redirect(a: &mut State, turn: f64, lead: f64) {
    let leave = &a.ramps[1];
    let (x, y) = (leave.tc - leave.dt, leave.tm);
    let d = turn.abs() / PI;
    a.heading = a.col(|i| {
        let t = a.t[i];
        let f = smoother(t, x - (0.102 + 0.193 * d), y + 0.266);
        let g = smoother(t, x - 0.336, y + 0.426);
        let outside = lead * (1. - smoother(t, y + 0.064, y + 1.059));
        (turn + outside) * (0.74 * f + 0.26 * g)
    });
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, 0.094 * a.p.hz);
    let need = ease(turn.abs() / RAD, 67., 123.);
    let along = a.col(|i| {
        let t = a.t[i];
        let takeup = ease(t, x - 0.143, x + 0.213) * (1. - smoother(t, y + 0.021, y + 0.44));
        a.v[i] - (0.101 + 0.428 * need) * takeup * a.v[i]
    });
    let east = integrate(&a.col(|i| along[i] * a.heading[i].sin()), &a.t);
    let north = integrate(&a.col(|i| along[i] * a.heading[i].cos()), &a.t);
    for (i, p) in a.path.iter_mut().enumerate() {
        *p = [east[i] - east[a.pad], 0., north[i] - north[a.pad]];
    }
    for (i, stop) in a.stops.iter_mut().enumerate() {
        stop.pos = interp3(stop.at, &a.t, &a.path);
        stop.h = if i == 0 { 0. } else { turn };
    }
}

pub(super) fn errand(
    cfg: &Value,
    delay: f64,
    turn: f64,
    finish_wait: f64,
    foot: f64,
    spacing: f64,
) -> Result<Station, AjianError> {
    let get = |k, d| field(cfg, k, d);
    let v = get("speed", 1.19);
    let approach = get("approach", 1.084);
    let mut gait = Course::gait(vec![], vec![], foot > 0., get("seed", 1707.) as u64, 0.875);
    gait.hz = get("hz", 60.);
    gait.speed = v;
    gait.life = get("life", 0.877);
    gait.arm = 0.931;
    gait.skill = true;
    gait.predict = true;
    gait.runner = Runner::Kinetic;
    let q = gait.course.as_mut().unwrap();
    q.stance = spacing;
    q.readiness = 0.36;
    q.brake = 0.956;
    q.pickup = 0.879;
    let brake = course::ramp(q, v, 0., 0.).t1;
    let c = approach + brake * 0.677;
    let rest = (delay - (brake + approach - c)).max(0.168);
    q.levels = vec![
        [v, approach],
        [0., rest],
        [get("pace", 1.187), get("crossing", 0.87)],
        [0., finish_wait],
    ];
    let deg = turn.abs() / RAD;
    let lead = turn.signum() * (101. - deg) * RAD * (1. - ease(deg, 77., 90.));
    let (mut a, clock) = stop_and_go(&gait, turn, lead, |_| {}, |_| Ok(()))?;
    let stop = &clock.ramps[2];
    let end_start = stop.tc - stop.dt;
    a.c = c;
    a.dest = end_start + 0.682 * (stop.t1 - end_start);
    Ok(a)
}

/// A walk up to a first stop and off again along `turn`, solved as one gait.
/// `path` may bend the route and `clock` the step phase before the body is
/// solved on them. The pieces about a task (`c`, `dest`) stay zero.
pub(in crate::stride) fn stop_and_go(
    gait: &Gait,
    turn: f64,
    lead: f64,
    path: impl FnOnce(&mut State),
    clock: impl FnOnce(&mut State) -> Result<(), AjianError>,
) -> Result<(Station, State), AjianError> {
    let (timed, ramps, stops) = course::schedule(gait)?;
    let mut a = phase::begin(timed)?;
    a.ramps = ramps;
    a.stops = stops;
    course::pace(&mut a)?;
    redirect(&mut a, turn, lead);
    path(&mut a);
    course::step_clock(&mut a)?;
    clock(&mut a)?;
    phase::decode(&mut a);
    changes::coordinate(&mut a);
    let (solved, feet) = changes::finish_with_feet(a);
    let a = solved.a;
    let w = a.window.clone();
    let pre = solved.r[w.clone()].to_vec();
    let h = a.h[w.clone()].to_vec();
    let axes = h.iter().copied().map(ry).collect();
    let leave = &a.ramps[1];
    let station = Station {
        t: a.t[w.clone()].to_vec(),
        h,
        hz: gait.hz,
        c: 0.,
        depart: leave.tc - leave.dt,
        step: leave.tm,
        dest: 0.,
        swing: leave.s,
        target_angle: turn,
        pivot_angle: turn + lead,
        first: a.stops[0].pos,
        last: a.stops[a.stops.len() - 1].pos,
        axes,
        r: pre.clone(),
        pre,
        root: a.root[w.clone()].to_vec(),
        feet: feet.map(|f| Anchor {
            ank: f.ank[w.clone()].to_vec(),
            p: f.p[w.clone()].to_vec(),
            toe: f.toe[w.clone()].to_vec(),
            yaw: f.yaw[w.clone()].to_vec(),
            pole: f.pole[w.clone()].to_vec(),
            custom_pole: None,
        }),
        gait: gait.clone(),
    };
    Ok((station, a))
}

pub(in crate::stride) fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(PI2) - PI
}
pub(in crate::stride) fn yaw(v: Vec3) -> f64 {
    v[0].atan2(v[2])
}
pub(in crate::stride) fn flat(v: Vec3) -> Vec3 {
    [v[0], 0., v[2]]
}

// Pivot around the loaded forefoot, keeping the ankle height from the
// rocker profile and restoring the unmodified swing after toe-off.
fn rolling_support(a: &mut Station) {
    let turn = a.pivot_angle;
    let deg = turn.abs() / RAD;
    let fraction = ease(deg, 34., 84.);
    if fraction <= 0. {
        return;
    }
    let (fit, timing) = timings(deg, 1);
    let grid = group("pivot").vec("grid");
    let mut trend = smooth(&fit["laz"], 1.16);
    for i in 1..trend.len() {
        trend[i] = trend[i].max(trend[i - 1]);
    }
    let span = a.step - a.depart;
    let mid = a.depart + span * 0.536;
    let idx = usize::from(a.swing < 0.);
    let foot = &mut a.feet[idx];
    let same = interp(a.depart, &a.t, &foot.yaw);
    let sign = turn.signum();
    let diff: Col =
        a.t.iter()
            .zip(&foot.yaw)
            .map(|(&t, &old)| {
                let u = (t - a.depart) / span;
                let seconds = (t - mid) / (0.872 * mix(timing[0], timing[1], ease(u, 0.23, 0.86)));
                let swivel = turn * (0.859 + 0.107 * fraction) * interp(seconds, grid, &trend);
                let active = smoother(u, 0.054, 0.486) * (1. - smoother(u, 1.026, 1.718));
                sign * active * limit(sign * (same + swivel - old), 0., 2.31, 0.019)
            })
            .collect();
    let joint = [72, 86][idx];
    let contact = |heading, pitch, tip| {
        let fore = mv(&xyz(pitch, 0., 0.), bone(joint));
        let end = mv(&xyz(tip, 0., 0.), [0., -rest(joint)[1] + 0.005, 0.048]);
        flat(mv(&ry(heading), add(fore, end)))
    };
    for (i, delta) in smooth(&diff, 0.039 * a.hz).into_iter().enumerate() {
        let u = (a.t[i] - a.depart) / span;
        let extra = smoother(u, -0.037, 0.591)
            * (1. - smoother(u, 0.699, 1.158))
            * (0.148 + 0.151 * fraction);
        let (p, toe, old) = (foot.p[i], foot.toe[i], foot.yaw[i]);
        let (pitch, z, axis) = (p + extra, toe + 0.116 * extra, old + delta);
        let dh = rocker(&a.gait, pitch, z).0 - rocker(&a.gait, p, toe).0;
        let corr = sub(contact(old, p, toe), contact(axis, pitch, z));
        foot.ank[i] = add(
            foot.ank[i],
            add(scale(corr, 1. - smoother(u, 0.998, 1.555)), scale(EY, dh)),
        );
        foot.p[i] = pitch;
        foot.toe[i] = z;
        foot.yaw[i] = axis;
    }
}

pub(super) fn anchors(a: &mut Station) {
    legs_from_anchors(
        &mut a.root,
        &mut a.r,
        &a.feet,
        a.hz,
        0.095,
        0.052,
        Some(&a.h),
    );
}

/// Settle the shoes after the turn, then pull both legs onto them.
pub(in crate::stride) fn plant(a: &mut Station, engage: &[f64], spin: &[f64]) {
    rolling_support(a);
    for (foot, s) in a.feet.iter_mut().zip([-1., 1.]) {
        for (i, pole) in foot.pole.iter_mut().enumerate() {
            let d = limit(wrap(foot.yaw[i] - a.h[i]), -1.74, 1.74, 0.03);
            let w = ease(d.abs(), 0.233, 1.103);
            *pole = mix(*pole, d * 0.68 + 0.24 * spin[i] + 0.068 * s, w)
                + 0.26 * engage[i] * spin[i] * (1. - w);
        }
    }
    anchors(a);
}

pub(super) fn angle_look(
    a: &mut Station,
    aim: &[Vec3],
    weight: &[f64],
    prior: &[f64],
    span: f64,
    limit_down: f64,
) {
    let n = a.t.len();
    let mut neck = Vec::with_capacity(n);
    let mut head = Vec::with_capacity(n);
    let mut amount = Vec::with_capacity(n);
    for i in 0..n {
        let ray = sub(
            sub(aim[i], add(a.root[i], joint_offset(&a.r[i], 4))),
            scale(EY, 0.084),
        );
        let f = mv(&a.r[i][3], EZ);
        let lateral = mv(&a.r[i][3], EX);
        let start = mv(&a.pre[i][5], EZ);
        let z = (-start[1]).clamp(-0.999, 0.999).asin();
        let base = (-lateral[2]).atan2(lateral[0]);
        let current = base + wrap(yaw(start) - base);
        // Attenuate the bearing near vertical, where azimuth is ill-conditioned.
        let horizontal = length(flat(ray));
        let delta = limit(wrap(yaw(ray) - base), -span, span, 0.073)
            * (0.27 + 0.73 * ease(horizontal, 0.052, 0.269));
        let tilt = limit((-ray[1]).atan2(horizontal), -0.455, limit_down, 0.045);
        let up = (-f[1]).clamp(-0.999, 0.999).asin();
        let elev = up + limit(tilt - up, -0.535, 0.788, 0.048);
        let goal = mix(current, base + delta, weight[i]);
        let pitch = mix(z, elev, weight[i] * 0.96);
        let roll = lateral[1].clamp(-1., 1.).asin();
        let life = 0.0093 * (4.47 * a.t[i] + a.gait.seed as f64 * 0.431).sin();
        neck.push(mul_mat(
            &ry(mix(base, goal, 0.512)),
            &xyz(mix(up, pitch, 0.497), 0., roll * 0.367),
        ));
        head.push(mul_mat(
            &ry(goal + life),
            &xyz(pitch + 0.411 * life, 0., roll * 0.22),
        ));
        amount.push(prior[i].max(weight[i]));
    }
    for (j, target) in [(4, neck), (5, head)] {
        let old: Vec<_> = a.pre.iter().map(|r| r[j]).collect();
        let track = soften(&combine_rot(&old, &target, &amount), a.hz * 0.045);
        for (frame, rot) in a.r.iter_mut().zip(track) {
            frame[j] = rot;
        }
    }
}

// Couple the spherical grip to the solved forearm rather than locking the
// palm in world space. Each iteration preserves the wrist's angular limits.
#[allow(clippy::too_many_arguments)]
pub(super) fn overhand(
    s: f64,
    root: &[Vec3],
    r: &mut World,
    goal: &[Vec3],
    pole: &[Vec3],
    direction: &[Vec3],
    openness: &[f64],
    on: &[f64],
    closure: &[f64],
    at: usize,
    hz: f64,
    radius: f64,
    soft: f64,
) -> (Vec<Vec3>, Vec<Mat3>) {
    let n = root.len();
    let reach = ArmReach::new(s, 0.239, 2.306, 0.017);
    let k = wrist(s);
    let shape = shape_at(s, "fruit", radius, 0.);
    let caps = [0.407, 0.464, 0.193];
    let cap = |fore, hand| wrist_cap(s, fore, hand, caps[0], caps[1], caps[2]);
    let mut upper = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut hands = Vec::with_capacity(n);
    for i in 0..n {
        let start = add(root[i], joint_offset(&r[i], k - 2));
        let side = unit(flat(direction[i]));
        let azimuth = yaw(side);
        let mut basis = side;
        let mut tilt = limit(goal[i][1] - start[1], -0.936, 0.241, 0.085) * 1.27;
        let (sin, cos) = openness[i].sin_cos();
        let mut fore = [0.; 3];
        for step in 0..6 {
            let forward = unit(add(scale(basis, tilt.cos()), scale(EY, tilt.sin())));
            let lateral = unit(cross(EY, basis));
            let toward = unit(cross(lateral, forward));
            let normal = sub(scale(toward, cos), scale(lateral, s * sin));
            let mut ideal = hand_orientation(s, forward, normal);
            if step > 0 {
                ideal = cap(fore, ideal);
            }
            let target = sub(goal[i], mv(&ideal, shape.origin));
            let (up, next, _, _) = reach.aim(start, target, pole[i]);
            fore = next;
            if step == 5 {
                upper.push(up);
                lower.push(fore);
                hands.push(cap(fore, ideal));
                break;
            }
            let out = unit(flat(fore));
            let spin = limit(wrap(yaw(out) - azimuth), -0.859, 0.859, 0.055)
                * ease(length(flat(fore)), 0.063, 0.419);
            basis = mv(&ry(spin * 0.819), side);
            let slope = fore[1].clamp(-0.97, 0.96).asin();
            tilt = mix(tilt, limit(slope - 0.137, -1.334, 0.635, 0.031), 0.692);
        }
    }
    let profile = vec![shape; n];
    rot_arm(
        s, r, &upper, &lower, &hands, &profile, on, closure, at, hz, caps, soft,
    );
    (
        holding_point(r, root, s, &profile),
        r.iter().map(|row| row[k]).collect(),
    )
}
