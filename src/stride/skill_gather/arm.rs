//! Move the palm through interception, transport and release as one trajectory.
//! The release retains the elbow plane while its target recedes behind the hip.
use super::*;

struct Target {
    goal: Vec3,
    yaw: f64,
    tip: f64,
    pole: Vec3,
    tight: f64,
    strong: f64,
    load: f64,
}
struct Command {
    flex: Col,
    close: Col,
    upper: Vec<Vec3>,
    fore: Vec<Vec3>,
    rotation: Vec<Mat3>,
    shape: Vec<Shape>,
}

fn intercept(a: &Body, g: &Goal, vessel: bool, targets: &mut [Target], cfg: &Value) {
    let s = g.s;
    let sign = if g.place { -1. } else { 1. };
    let rate = ease(g.speed, 1.584, 4.46);
    let peak = mv(&tr(&a.axes[g.i]), sub(g.point, a.root[g.i]));
    let mut path = Vec::with_capacity(a.t.len());
    let mut weights = Vec::with_capacity(a.t.len());
    for (i, target) in targets.iter_mut().enumerate() {
        let u = g.dt[i];
        let raw = mv(&tr(&a.axes[i]), sub(g.point, a.root[i]));
        let overtake = if u < 0. {
            0.222 - 0.048 * g.run
        } else {
            0.191 - 0.056 * g.run
        };
        let lock = peak[2] + overtake * ((raw[2] - peak[2]) / overtake).tanh();
        let travel = (u / (0.171 - 0.065 * g.run)).tanh();
        let lateral = peak[0]
            + 0.121 * ((raw[0] - peak[0]) / 0.123).tanh()
            + s * (if sign * travel < 0. { 0.045 } else { 0.014 }) * squared(travel);
        let lift = 0.072 + 0.063 * g.depth + 0.025 * g.low;
        let height = g.h
            + (0.057 + 0.017 * g.high) * squared(travel)
            + (lift - 0.048) * smoother(sign * u, 0.016, 0.172 - 0.03 * g.run);
        let palm = add(
            a.root[i],
            turned(&a.axes[i], lateral, height - a.root[i][1], lock),
        );
        let [x, y, z] = mv(&tr(&a.axes[i]), sub(palm, shoulder(a, i, s)));
        let enter = limit((s * x).atan2(z.max(0.042)), -0.31, 1.364, 0.099);
        let tilt = y.atan2((x * x + z * z).sqrt().max(0.121));
        let facing = 0.702 * enter + 0.075 + 0.068 * travel;
        let pitch = (tilt * 0.692 + if vessel { 0.087 } else { 0. }).clamp(-1.224, 0.476);
        let guide = unit([
            0.313 + 0.097 * g.depth + 0.034 * g.run,
            -0.632 + 0.351 * g.depth + 0.18 * g.low,
            -0.73 + 0.201 * g.depth + 0.163 * g.high + 0.082 * travel,
        ]);
        let envelope = smoother(u, -g.attack - 0.058, -0.103)
            * (1. - smoother(u, 0.076, g.leave - 0.011 + 0.036));
        let wave =
            smoother(u, -g.attack - 0.091, -0.047) * (1. - smoother(u, 0.074, g.leave + 0.041));
        let w = mix(envelope * g.live[i], wave * g.live[i], rate);
        path.push(add(
            a.root[i],
            turned(
                &a.axes[i],
                lateral,
                height - a.root[i][1],
                lock + 0.535 * rate * (peak[2] - lock),
            ),
        ));
        weights.push(w);
        target.yaw = mix(target.yaw, facing, w);
        target.tip = mix(target.tip, pitch, w);
        target.pole = unit(mix3(target.pole, guide, w));
        target.strong = target
            .strong
            .max(smoother(u, -0.313, -0.036) * (1. - smoother(u, 0.057, 0.312)));
        target.load = target.load.max(w);
    }
    if is_flowing(cfg) {
        along::follow_arc(a, g, &mut path, cfg)
    }
    for ((v, p), w) in targets.iter_mut().zip(path).zip(weights) {
        v.goal = mix3(v.goal, p, w)
    }
}

fn directions(
    a: &Body,
    s: f64,
    vessel: bool,
    radius: f64,
    targets: &[Target],
    flex: Col,
    close: Col,
) -> Command {
    let n = a.t.len();
    let mut out = Command {
        flex,
        close,
        upper: Vec::with_capacity(n),
        fore: Vec::with_capacity(n),
        rotation: Vec::with_capacity(n),
        shape: Vec::with_capacity(n),
    };
    let build = |i: usize, yaw: f64, tip: f64| {
        let t = &targets[i];
        let direction = mul_mat(&a.axes[i], &ry(yaw * s));
        let (shape, att) = if vessel {
            let normal = turned(&direction, -s, 0., 0.);
            skill_grip::orient_grip(s, "vessel", radius, tip.clamp(-0.73, 0.444), EY, normal)
        } else {
            let shape = skill_grip::shape_at(s, "fruit", radius, 0.);
            let r = mul_mat(&direction, &xyz(-tip, 0., 0.));
            let roll = 0.16 + 0.939 * t.tight * (1. - t.load);
            let normal = turned(&r, -s * roll.sin(), -roll.cos(), 0.);
            (shape, reach::hand_orientation(s, mv(&r, EZ), normal))
        };
        let bend = 0.347 + 0.191 * t.tight * (1. - t.strong);
        let aim = move |rotation: &Mat3, fade| {
            reach::aim_joint(
                shoulder(a, i, s),
                sub(t.goal, mv(rotation, shape.origin)),
                t.pole,
                s,
                bend,
                2.306,
                fade,
            )
        };
        (shape, att, aim)
    };
    let mut yaw = Vec::with_capacity(n);
    let mut tip = Vec::with_capacity(n);
    for (i, target) in targets.iter().enumerate() {
        let (mut phase, mut pitch) = (target.yaw, target.tip);
        for _ in 0..5 {
            let (_, att, aim) = build(i, phase, pitch);
            let (_, fore, _, _) = aim(&att, 0.016);
            let [x, y, z] = mv(&tr(&a.axes[i]), fore);
            let change = (s * x.atan2(z) - phase + PI).rem_euclid(PI2) - PI;
            let bias = ease((x * x + z * z).sqrt(), 0.126, 0.643);
            phase = limit(
                phase + change.clamp(-0.741, 0.741) * 0.563 * bias + 0.094 * (target.yaw - phase),
                -1.159,
                1.705,
                0.037,
            );
            let p = y.clamp(-0.994, 0.983).asin();
            pitch = mix(
                pitch,
                if vessel {
                    (p * 0.966).clamp(-0.726, 0.444)
                } else {
                    (p - 0.08).clamp(-1.252, 0.762)
                },
                0.626,
            );
        }
        yaw.push(phase);
        tip.push(pitch);
    }
    let yaw = smooth(&yaw, 0.032 * a.hz);
    let tip = smooth(&tip, 0.033 * a.hz);
    for i in 0..n {
        let (shape, att, aim) = build(i, yaw[i], tip[i]);
        let (mut upper, mut fore, _, _) = aim(&att, 0.016);
        let mut angle = att;
        for _ in 0..3 {
            angle = reach::wrist_cap(s, fore, att, 0.354, 0.391, 0.204);
            (upper, fore, _, _) = aim(&angle, 0.013);
        }
        out.upper.push(upper);
        out.fore.push(fore);
        out.rotation.push(angle);
        out.shape.push(shape);
    }
    out
}

fn prepare_swing(a: &mut Body, f: &Trip) {
    let mut level = vec![0.; a.t.len()];
    for g in std::iter::once(&f.incoming)
        .chain(f.outgoing.iter())
        .filter(|g| usable(g))
    {
        let power = 0.841 * ease(g.speed, 1.864, 4.617);
        for (i, v) in level.iter_mut().enumerate() {
            let t = g.dt[i];
            let adjust = if g.place {
                smoother(t, 0.091, 0.313) * (1. - smoother(t, g.leave + 0.014, g.leave + 0.59))
            } else {
                smoother(t, -g.attack - 0.423, -g.attack + 0.013)
                    * (1. - smoother(t, -0.183, 0.034))
            };
            *v += power * adjust * g.live[i];
        }
    }
    if !level.iter().any(|v| *v > 0.0001) {
        return;
    }
    let w = wrist(f.s);
    let pre = a.r.clone();
    for j in [w - 2, w - 1] {
        let local: Vec<_> =
            a.r.iter()
                .zip(&a.axes)
                .map(|(r, axis)| mul_mat(&tr(axis), &r[j]))
                .collect();
        let shape = soften(&local, a.hz * 0.129);
        for (i, r) in a.r.iter_mut().enumerate() {
            r[j] = mul_mat(
                &a.axes[i],
                &blend(&local[i], &shape[i], level[i].clamp(0., 0.987)),
            );
        }
    }
    for (r, old) in a.r.iter_mut().zip(pre) {
        for j in w..w + 16 {
            let parent = body().par[j] as usize;
            r[j] = mul_mat(&r[parent], &mul_mat(&tr(&old[parent]), &old[j]));
        }
    }
}

fn after_touch(a: &Body, f: &Trip, d: &Goal, c: &mut Command) {
    let i = d.i;
    let s = f.s;
    let vessel = f.item.vessel();
    let run = ease(d.speed, 1.06, 4.616);
    let duration = 0.246 - 0.05 * run;
    let w = wrist(s);
    let (l1, l2) = (length(bone(w - 1)), length(bone(w)));
    let start = tr(&a.axes[i]);
    let upper = mv(&start, c.upper[i]);
    let fore = mv(&start, c.fore[i]);
    let span = add(scale(upper, l1), scale(fore, l2));
    let old = unit(span);
    let plane = unit(sub(upper, scale(old, dot3(upper, old))));
    let hand_rel = mul_mat(&start, &c.rotation[i]);
    let baseline = mv(&start, sub(d.point, shoulder(a, i, s)));
    let reach = ((0.118 + span[2]) * 0.897).clamp(0.146, 0.243);
    let drift = ((span[0] * s - 0.093) * 0.817).clamp(0.062, 0.201);
    let radius = |theta: f64| (l1 * l1 + l2 * l2 + 2. * l1 * l2 * theta.cos()).sqrt();
    let near = ease(length(span), 0.326, 0.416);
    let previous = angle(upper, fore);
    let flex = c.flex[i];
    for (k, &u) in d.dt.iter().enumerate() {
        let delta = sub(
            mv(&tr(&a.axes[k]), sub(d.point, shoulder(a, k, s))),
            baseline,
        );
        let active = smoother(u, -0.018, duration * 0.826);
        let extended = smoother(u, 0.066, duration * 1.327);
        let follow = -(1. - 0.28 * run) * delta[2];
        let mut along =
            reach * ((follow + if vessel { 0.095 } else { 0.025 } * active) / reach).tanh();
        if vessel {
            along += 0.037
                * smoother(u, -0.019, 0.075)
                * (1. - smoother(u, 0.077, 0.193))
                * (1. - 0.816 * run)
        }
        along -= 0.056 * extended;
        let point = [
            span[0] - s * (drift * active + 0.059 * (-s * delta[0] / 0.059).tanh()),
            span[1]
                + 0.045 * (delta[1] / 0.045).tanh()
                + (if vessel { 0.054 } else { 0.094 }) * (1. - 0.69 * d.high) * active
                - 0.054 * extended,
            span[2] - along,
        ];
        let direction = unit(point);
        let normal = mv(&align(old, direction), plane);
        let distance = length(point).clamp(radius(2.123), radius(0.238));
        let turn = ((distance * distance - l1 * l1 - l2 * l2) / (2. * l1 * l2))
            .clamp(-1., 1.)
            .acos();
        let rate = 0.274 + 0.726 * smoother(u, -0.028, 0.142 - 0.017 * run);
        let distance = radius(mix(previous, turn, mix(rate, 1., 0.277 * (1. - near))));
        let gap = (l1 * l1 - l2 * l2 + distance * distance) / (2. * distance);
        let high = (l1 * l1 - gap * gap).max(0.0001).sqrt();
        let next_u = unit(add(scale(direction, gap), scale(normal, high)));
        let next_f = unit(sub(scale(direction, distance), scale(next_u, l1)));
        let hand = mul_mat(&align(fore, next_f), &hand_rel);
        let release = smoother(u, -0.022, 0.043);
        c.upper[k] = unit(mix3(c.upper[k], mv(&a.axes[k], next_u), release));
        c.fore[k] = unit(mix3(c.fore[k], mv(&a.axes[k], next_f), release));
        c.rotation[k] = blend(&c.rotation[k], &mul_mat(&a.axes[k], &hand), release);
        c.close[k] *= 1. - smoother(u, -0.071, 0.079 - 0.017 * run);
        if u >= 0. {
            c.flex[k] = flex * (1. - smoother(u, 0.121 - 0.039 * run, 0.617 - 0.133 * run))
        }
    }
}

fn apply(a: &mut Body, s: f64, run: f64, c: Command, soft: f64) -> Vec<Shape> {
    let w = wrist(s);
    let pre = a.r.clone();
    skill_grip::muscle_arm(
        &mut a.r,
        s,
        &c.upper,
        &c.fore,
        &c.rotation,
        &c.flex,
        a.hz,
        0.033 - 0.009 * run,
    );
    let gate: Col = c.flex.iter().map(|&u| smoother(u, 0., 0.134)).collect();
    let relative = |r: &[Mat3; 87]| mul_mat(&tr(&r[w - 1]), &r[w]);
    let hands: Vec<_> = pre
        .iter()
        .zip(&a.r)
        .zip(&gate)
        .map(|((old, r), &u)| blend(&relative(old), &relative(r), u))
        .collect();
    for j in [w - 2, w - 1] {
        let merged: Vec<_> = pre
            .iter()
            .zip(&a.r)
            .zip(&gate)
            .map(|((old, r), &u)| blend(&old[j], &r[j], u))
            .collect();
        let parts = combine_rot(&merged, &soften(&merged, a.hz * soft), &gate);
        for (r, m) in a.r.iter_mut().zip(parts) {
            r[j] = m
        }
    }
    for (r, m) in a.r.iter_mut().zip(hands) {
        r[w] = mul_mat(&r[w - 1], &m)
    }
    skill_grip::shape_transition(&mut a.r, s, &c.shape, &pre, &c.flex, &c.close);
    c.shape
}

pub(super) fn reach_for(a: &mut Body, f: &mut Trip, cfg: &Value) {
    let g = &f.incoming;
    if !usable(g) {
        return;
    }
    let s = f.s;
    let vessel = f.item.vessel();
    let d = f.outgoing.as_ref().filter(|g| usable(g));
    let level = load::held_center(a, s, vessel, field(cfg, "support", 1.));
    let mut flex = Vec::with_capacity(a.t.len());
    let mut close = Vec::with_capacity(a.t.len());
    let mut targets: Vec<_> = level
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let mut tight = ease(a.t[i], g.t - 0.307, g.t - 0.056);
            let mut on = smoother(g.dt[i], -g.attack - 0.179, -0.114);
            let mut grip = smoother(g.dt[i], -0.079 + 0.016 * g.run, 0.072 - 0.022 * g.run);
            if let Some(d) = d {
                tight *= 1. - ease(a.t[i], d.t + 0.061, d.t + 0.333);
                on *= 1. - smoother(d.dt[i], 0.117, d.leave + 0.233);
                grip *= 1. - smoother(d.dt[i], -0.039, 0.116 - 0.024 * d.run);
            }
            flex.push(on * g.live[i]);
            close.push(grip * g.live[i]);
            let pole = unit([
                0.284 + 0.082 * l.step + l.ex * 5.54,
                -0.783 + l.elbow * 4.28,
                -0.753 + 0.05 * l.step + l.ez * 5.276,
            ]);
            Target {
                goal: l.center,
                yaw: l.yaw,
                tip: l.tip,
                pole,
                tight,
                strong: 0.,
                load: 0.,
            }
        })
        .collect();
    for event in std::iter::once(g).chain(d) {
        intercept(a, event, vessel, &mut targets, cfg)
    }
    for (t, axis) in targets.iter_mut().zip(&a.axes) {
        t.pole[0] *= s;
        t.pole = mv(axis, t.pole)
    }
    let mut c = directions(a, s, vessel, f.item.radius, &targets, flex, close);
    if let Some(d) = d {
        after_touch(a, f, d, &mut c)
    }
    prepare_swing(a, f);
    if is_flowing(cfg) {
        along::bring_arm(g, d, &mut c.flex, &mut c.close, cfg)
    }
    let pace = g.speed.max(d.map_or(0., |g| g.speed));
    f.shape = apply(a, s, g.run, c, 0.014 + 0.043 * ease(pace, 2.071, 4.167));
    if is_flowing(cfg) {
        along::dynamic_hold(a, g, d, vessel, cfg);
        along::fair_arm(a, g, cfg);
        if let Some(d) = d {
            along::fair_arm(a, d, cfg)
        }
    }
}

pub(super) fn occupied(a: &mut Body, s: f64, cfg: &Value) -> Vec<Shape> {
    let n = a.t.len();
    let mut speeds = a.v.clone();
    speeds.sort_by(f64::total_cmp);
    let run = ease((speeds[n / 2] + speeds[(n - 1) / 2]) * 0.5, 1.7, 3.621);
    let level = load::held_center(a, s, true, field(cfg, "support", 1.));
    let j = wrist(s) - 2;
    let shift: Vec<_> = (0..n)
        .map(|i| {
            let delta = sub(joint_offset(&a.r[i], j), sub(a.body[i][j], a.body[i][1]));
            mv(&tr(&a.axes[i]), delta)
        })
        .collect();
    let mut shift = smooth3(&shift, 0.066 * a.hz);
    let targets: Vec<_> = level
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let v = &mut shift[i];
            v[0] *= 0.59;
            v[1] *= 0.566;
            v[2] *= 0.725;
            let mut front = add(mv(&tr(&a.axes[i]), sub(l.center, a.root[i])), *v);
            front[0] = s * (s * front[0]).max(0.168);
            let goal = add(a.root[i], mv(&a.axes[i], front));
            let pole = mv(
                &a.axes[i],
                unit([
                    s * (0.284 + 0.082 * l.step + l.ex * 5.54),
                    -0.751 + 4.28 * l.elbow,
                    -0.752 + 0.05 * l.step + l.ez * 5.276,
                ]),
            );
            Target {
                goal,
                yaw: l.yaw,
                tip: l.tip,
                pole,
                tight: 1.,
                strong: 0.,
                load: 0.,
            }
        })
        .collect();
    let c = directions(a, s, true, 0.033, &targets, vec![1.; n], vec![1.; n]);
    apply(a, s, run, c, 0.033)
}
