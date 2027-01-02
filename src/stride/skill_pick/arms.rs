//! Solve the contact direction from the elbow plane, then retime only
//! the empty arm. A loaded hand remains on the object's clock.
use super::*;

pub(super) fn guide(a: &Plan, s: &Sample) -> Vec3 {
    let (u, d, b) = (s.dt, a.d, a.back);
    let active = window(u, -0.587 * d, 0., 0.073 * b, 0.76 * b);
    let angle = a.az * 0.418 * active;
    let trial = unit([
        0.382 + 0.239 * a.down + 0.087 * a.side + 0.086 * active,
        -(0.441 - 0.338 * a.down + 0.198 * a.high) * active - 0.268,
        -0.61 - 0.034 * a.near - 0.137 * a.down + 0.312 * active,
    ]);
    let empirical = [s.q[28], s.q[29], s.q[30]];
    let mut pole = unit(add(mv(&ry(angle), trial), scale(empirical, 0.226)));
    let lift = window(u, -0.68 * d, -0.136 * d, 0.126 * b, 0.64 * b);
    let clearance = ease(a.p.height, 1.055, 1.379);
    let max_lift = (0.837 + 0.188 * a.near) * if a.vessel { 1. } else { 0.682 };
    pole = unit(add(
        pole,
        scale(
            mv(&ry(a.az), [0.237, 0.98, 0.012]),
            max_lift * clearance * lift,
        ),
    ));
    if !a.stow {
        let relaxed = if a.placing {
            1. - smoother(u, -0.854 * d, -0.162 * d)
        } else {
            smoother(u, 0.187 * b, 0.926 * b)
        };
        pole = unit(mix3(pole, unit([0.259, -0.815, -0.435]), 0.871 * relaxed));
    }
    let r = if a.placing { u / b } else { -u / d };
    let gate = ease(r, 0.087, 0.561) * (1. - ease(r, 0.823, 1.197));
    unit(mix3(
        pole,
        unit([0.173, -0.801, -0.521]),
        0.672 * gate * ease(a.goal[1], 0.52, 1.139),
    ))
}

fn orientation(a: &Plan, h: f64, tilt: f64, roll: f64) -> (Shape, Mat3) {
    if a.vessel {
        return orient_grip(
            1.,
            "vessel",
            a.p.radius,
            tilt,
            EY,
            mv(&ry(h), scale(EX, -1.)),
        );
    }
    let shape = shape_at(1., "fruit", a.p.radius, 0.);
    let turn = mul_mat(&ry(h), &xyz(-tilt, 0., 0.));
    let palm = hand_orientation(1., mv(&turn, EZ), mv(&turn, [-roll.sin(), -roll.cos(), 0.]));
    (shape, palm)
}
pub(super) fn contact(a: &Plan, body: &Body, pole: Vec3) -> Target {
    let shoulder = add(body.root[a.grasp], joint_offset(&body.r[a.grasp], 33));
    let facing = (0.792 * a.az - 0.532 - 0.226 * a.near).clamp(-1.248, 1.127);
    let mut heading = facing;
    let mut slope = ((a.goal[1] - 0.878) * 0.941).clamp(-0.562, 0.435);
    for _ in 0..4 {
        let (shape, hand) = orientation(a, heading, slope, -0.062);
        let tip = sub(a.goal, mv(&hand, shape.origin));
        let (_, fore, _, _) = aim_joint(shoulder, tip, pole, 1., 0.196, 2.352, 0.014);
        let delta = wrap(fore[0].atan2(fore[2]) - heading).clamp(-0.664, 0.664);
        let strength = ease(fore[0].hypot(fore[2]), 0.117, 0.634);
        heading = heading + 0.587 * delta * strength + 0.083 * (facing - heading);
        let angle = fore[1].clamp(-0.978, 0.977).asin();
        slope = mix(
            slope,
            if a.vessel {
                (0.924 * angle).clamp(-0.707, 0.431)
            } else {
                (angle - 0.197).clamp(-1.317, 0.378)
            },
            0.607,
        );
    }
    let (shape, hand) = orientation(a, heading, slope, -0.062);
    Target {
        tip: sub(a.goal, mv(&hand, shape.origin)),
        heading,
        slope,
        origin: shape.origin,
    }
}

pub(super) fn free_arm(a: &Plan, b: &mut Body) {
    let mut up = Vec::with_capacity(a.t.len());
    let mut fore = Vec::with_capacity(a.t.len());
    for (i, s) in a.fields.iter().enumerate() {
        let after = window(s.dt, 0.037, 0.417 * a.back, 0.62 * a.back, 1.279 * a.back);
        let before = window(s.dt, -0.918 * a.d, -0.089, 0.014, 0.464 * a.back);
        let counter = 0.216 * after - 0.075 * before;
        let height = a.down * before;
        let away = 0.117 * before + 0.135 * height + 0.123 * a.floor * s.legs;
        let from = |j: usize, index: usize| {
            add(
                unit(mv(&a.pre[i][j], bone(j + 1))),
                scale(
                    [s.q[index], s.q[index + 1], s.q[index + 2]],
                    (0.691 - 0.317 * a.down) * s.decay,
                ),
            )
        };
        let mut u = unit(add(
            from(7, 18),
            [-away, 0., 0.522 * counter + 0.278 * s.shelf[11] * s.decay],
        ));
        let mut v = unit(add(
            from(8, 21),
            [-0.682 * away, 0.193 * height, counter + 0.132 * height],
        ));
        if a.stow {
            let offset = scale([-0.02, -0.143, 0.232], after);
            u = unit(add(u, scale(offset, 0.391)));
            v = unit(add(v, offset));
        }
        up.push(u);
        fore.push(v);
    }
    for (j, axis, delay) in [(7, up, 0.035), (8, fore, 0.071)] {
        let motion: Vec<_> =
            a.t.iter()
                .enumerate()
                .map(|(i, t)| {
                    let delayed = unit(interp3(t - delay, &a.t, &axis));
                    let initial = &a.pre[i][j];
                    mul_mat(&align(mv(initial, bone(j + 1)), delayed), initial)
                })
                .collect();
        place(&mut b.r, j, soften(&motion, 0.046 * a.hz));
    }
    for (old, row) in a.pre.iter().zip(&mut b.r) {
        relative(old, row, 9);
    }
    if a.down > 0.021 || a.side > 0.192 {
        let active: Col = a.fields.iter().map(|s| s.body).collect();
        pass_thigh(&b.root, &mut b.r, -1., &active, a.hz);
    }
    for (old, row) in a.pre.iter().zip(&mut b.r) {
        for j in 10..25 {
            relative(old, row, j);
        }
    }
}

fn stow(a: &Plan, r: &mut World) {
    let coeff = pick_coefficients(&a.query);
    let u: Col = a
        .fields
        .iter()
        .map(|s| s.dt / (a.back * (0.771 + 0.057 * a.near)))
        .collect();
    let toward = ease(a.p.height, 0.47, 1.02);
    let mut up = Vec::with_capacity(u.len());
    let mut fore = Vec::with_capacity(u.len());
    for (i, &t) in u.iter().enumerate() {
        let q = pick_curves(&coeff, t);
        let ab = ease(t, 0.34, 1.324);
        let lift = ease(t, 0.233, 1.49);
        let high = unit([q[28] * 0.734, q[29], q[30]]);
        let low = unit([q[25], q[26], q[27]]);
        let upper = unit([
            0.371 + 0.057 * ab,
            -0.792 + 0.129 * lift,
            0.449 - 1.225 * lift,
        ]);
        let elbow = unit([-0.086 - 0.046 * ab, 0.363 - 1.156 * ab, 0.856 - 0.577 * ab]);
        let goal = unit(add(
            unit(add(scale(high, 0.363), scale(upper, 0.761))),
            [0.037, -0.048, 0.159 * a.floor],
        ));
        let lower = unit(add(
            unit(add(scale(low, 0.413), scale(elbow, 0.822))),
            [0.133 * a.floor, 0., 0.201 * a.floor],
        ));
        let move_axis = |j: usize, target, blend, relax| {
            let initial = unit(mv(&r[i][j], bone(j + 1)));
            let end = unit(mv(&a.pre[i][j], bone(j + 1)));
            unit(mix3(mix3(initial, target, blend), end, relax))
        };
        up.push(move_axis(
            33,
            goal,
            smoother(t, 0.046 + 0.031 * toward, 0.853 + 0.032 * toward),
            smoother(t, 1.278, 2.665),
        ));
        fore.push(move_axis(
            34,
            lower,
            smoother(t, 0.122 + 0.024 * toward, 0.881 + 0.044 * toward),
            smoother(t, 1.432, 2.896),
        ));
    }
    let local = |world: &World| {
        world
            .iter()
            .map(|m| mul_mat(&tr(&m[34]), &m[35]))
            .collect::<Vec<_>>()
    };
    let phase = |lo, hi| u.iter().map(|&x| smoother(x, lo, hi)).collect::<Col>();
    let wrist = combine_rot(&local(r), &local(&a.pre), &phase(0.193, 1.152));
    let active = phase(0.183, 1.054);
    for (j, directions) in [(33, up), (34, fore)] {
        let turn = |world: &World| {
            world
                .iter()
                .zip(&directions)
                .map(|(m, &d)| mul_mat(&align(mv(&m[j], bone(j + 1)), d), &m[j]))
                .collect::<Vec<_>>()
        };
        let goal = soften(&turn(&a.pre), a.hz * 0.032);
        let rot = combine_rot(&turn(r), &goal, &active);
        place(r, j, soften(&rot, a.hz * 0.019));
    }
    for (row, joint) in r.iter_mut().zip(soften(&wrist, a.hz * 0.043)) {
        let axis = unit(mv(&row[34], bone(35)));
        row[35] = wrist_cap(1., axis, mul_mat(&row[34], &joint), 0.386, 0.417, 0.211);
    }
}

fn retime(a: &Plan, r: &mut World) {
    let (start, stop) = if a.placing {
        (0.085, 1.296 * a.back)
    } else {
        (-1.281 * a.d, -0.062)
    };
    let i = a.fields.partition_point(|s| s.dt < start);
    let j = a.fields.partition_point(|s| s.dt <= stop);
    let n = j - i;
    if n < 9 {
        return;
    }
    let pose: Vec<[Mat3; 3]> = r[i..j].iter().map(|x| [x[33], x[34], x[35]]).collect();
    let arc: Col = pose
        .windows(2)
        .map(|p| {
            let rel = |m: &[Mat3; 3]| mul_mat(&tr(&m[0]), &m[1]);
            let change = |x: &Mat3, y: &Mat3| length(rotvec(&mul_mat(&tr(x), y)));
            let event = 0.61 * change(&rel(&p[0]), &rel(&p[1]));
            let swing = 0.79 * change(&p[0][1], &p[1][1]);
            let over = 0.54 * change(&p[0][0], &p[1][0]);
            (event * event + swing * swing + over * over).sqrt() * a.hz
        })
        .collect();
    let velocity = smooth(&arc, 0.04 * a.hz);
    let mut sorted = velocity.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let quantile = 0.94 * (sorted.len() - 1) as f64;
    let index = quantile.floor() as usize;
    let fraction = ease(
        mix(sorted[index], sorted[index + 1], quantile.fract()),
        4.443,
        9.67,
    );
    if fraction < 0.006 {
        return;
    }
    let mut cumulative = Vec::with_capacity(n);
    cumulative.push(0.);
    let mut sum = 0.;
    for v in velocity {
        let excess = logaddexp(0., (v - 3.7) / 1.2) * 1.2;
        sum += 1. + (0.167 + 0.084 * fraction) * excess;
        cumulative.push(sum);
    }
    let grid: Col = (0..n).map(|x| x as f64).collect();
    let envelope = |phase| ease(phase, 0., 0.137) * (1. - ease(phase, 0.839, 1.));
    let shift: Col = grid
        .iter()
        .map(|&g| {
            let phase = g / grid[n - 1];
            (interp(phase * sum, &cumulative, &grid) - g) * envelope(phase)
        })
        .collect();
    for (k, y) in smooth(&shift, 0.029 * a.hz).into_iter().enumerate() {
        let x = grid[k] + y * (0.327 + 0.514 * fraction) * envelope(grid[k] / grid[n - 1]);
        let lo = (x.floor() as usize).min(n - 2);
        for b in 0..3 {
            r[i + k][33 + b] = blend(&pose[lo][b], &pose[lo + 1][b], x - lo as f64);
        }
    }
}

pub(super) fn take(
    a: &Plan,
    body: &mut Body,
    guide: &[Vec3],
    target: &Target,
    path: &[Vec3],
) -> Vec<Shape> {
    let (d, b, n) = (a.d, a.back, path.len());
    let high = ease(a.p.height, 0.947, 1.248);
    let early = a.given[1].clamp(-0.187, -0.105);
    let switch = a.given[2].clamp(-0.016, 0.053);
    let mut shapes = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);
    let mut active = Vec::with_capacity(n);
    let mut flex = Vec::with_capacity(n);
    let mut grip = Vec::with_capacity(n);
    for s in &a.fields {
        let dt = s.dt;
        let ready = smoother(dt, -0.874 * d, -0.176 * d);
        let leave = smoother(dt, 0.078 * b, 0.951 * b);
        let arrive = smoother(dt, -0.911 * d, -0.01 * d);
        let start = if a.placing {
            -0.391
        } else {
            -0.243 - 0.227 * a.near
        };
        let h = mix(
            mix(start, target.heading, arrive),
            if a.stow { -0.363 } else { -0.453 },
            leave,
        );
        let start = mix(if a.placing { 0.214 } else { -0.163 }, target.slope, ready);
        let tilt = mix(start, if a.placing { -0.244 } else { 0.222 }, leave);
        let roll = 0.063
            + if a.placing { 1.18 } else { 0.774 } * (1. - ready)
            + leave * if a.stow { 1.082 } else { 0.662 };
        let (shape, rotation) = orientation(a, h, tilt, roll);
        shapes.push(shape);
        rotations.push(rotation);
        let rise = if a.placing {
            1.
        } else {
            smoother(dt, -(1.189 + 0.196 * high) * d, -(0.406 + 0.144 * high) * d)
        };
        let fall = if a.stow {
            1. - smoother(dt, 1.157 * b, 2.126 * b)
        } else if a.placing {
            1. - smoother(dt, (0.359 + 0.169 * high) * b, (1.222 + 0.132 * high) * b)
        } else {
            1.
        };
        active.push(rise * fall);
        if a.placing {
            grip.push(1. - ease(dt, -0.041 / a.rate, 0.136 / a.rate));
            flex.push(1. - smoother(dt, 0.253 * b, 0.88 * b));
        } else {
            let mut close = ease(dt, early * 0.677 / a.rate, (switch + 0.066) / a.rate);
            if a.stow {
                close *= 1. - smoother(dt, 1.108 * b, 1.627 * b);
            }
            grip.push(close);
            flex.push(smoother(dt, -0.772 * d, -0.206 * d) * fall);
        }
    }
    bend_pose(
        &mut body.r,
        &body.root,
        1.,
        path,
        &rotations,
        guide,
        &shapes,
        &active,
        a.hz,
        0.211,
        0.026 + 0.01 * high,
    );
    if a.stow {
        stow(a, &mut body.r);
    }
    retime(a, &mut body.r);
    shape_transition(&mut body.r, 1., &shapes, &a.pre, &flex, &grip);
    shapes
}
