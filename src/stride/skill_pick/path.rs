//! Sweep the grip over the shelf lip. While held, reconstruct the object's
//! rigid frame from the solved hand instead of the desired wrist position.
use super::*;

pub(super) fn trajectory(a: &Plan, body: &Body, target: &Target) -> Vec<Vec3> {
    let goal = a.goal;
    let (d, b) = (a.d, a.back);
    let surface = ry(a.az.clamp(-0.944, 1.506));
    let normal = mv(&surface, EZ);
    let perpendicular = mv(&ry(0.628 * a.az), EX);
    let clearance = a.p.height + a.offset + 0.055 - 0.907;
    let inset = a.inset();
    let q0 = a.fields[0].q[31];
    let amplitude = (a.fields[a.grasp].q[31] - q0).max(0.308);
    let mut track = Vec::with_capacity(a.t.len());
    for (i, s) in a.fields.iter().enumerate() {
        let dt = s.dt;
        let t = a.t[i];
        let r = &body.r[i];
        let root = body.root[i];
        let loose = add(add(root, joint_offset(r, 35)), mv(&r[35], target.origin));
        let neutral = add(add(root, joint_offset(r, 33)), [0.132, -0.417, 0.069]);
        let relaxed = mix3(loose, neutral, 0.245);
        let mut carry = add(
            root,
            [
                0.184 - 0.026 * a.near,
                0.162 + 0.067 * a.high + 0.026 * s.hips,
                0.291 + 0.025 * a.side,
            ],
        );
        carry = add(
            carry,
            scale(
                [
                    0.011 * (t * 3.655 + 0.49).sin(),
                    0.008 * (t * 4.25 + 0.75).sin(),
                    0.009 * (t * 3.479 + 0.859).cos(),
                ],
                a.p.life,
            ),
        );
        let rise = inset + a.p.radius + 0.041 + dot3(sub(carry, goal), normal);
        let excess = ease(rise, -0.021, 0.065) * (1. - ease(clearance, 0.179, 0.337));
        carry[1] += excess * limit(clearance - (carry[1] - 0.907), 0., 0.133, 0.005);
        let press = dot3(sub(carry, goal), normal) + inset + a.p.radius + 0.039;
        let tight = ease(goal[1] - carry[1], -0.084, 0.049);
        carry = sub(carry, scale(normal, tight * limit(press, 0., 0.204, 0.01)));
        let u0 = lin(dt, -0.982 * d, 0.);
        let computed = ease(u0, 0., 0.996);
        let guided = if a.placing {
            mix(
                computed,
                limit(s.shelf[9], 0., 1., 0.018),
                0.45 * window(u0, 0.177, 0.422, 0.73, 0.988),
            )
        } else {
            mix(
                computed,
                limit((s.q[31] - q0) / amplitude, 0., 1., 0.028),
                0.53 * window(u0, 0.085, 0.328, 0.711, 0.997),
            )
        };
        let u1 = lin(dt, 0., b);
        let withdraw = if a.stow {
            ease(u1, 0., 0.989)
        } else if a.placing {
            ease(u1, 0.038, 0.967)
        } else {
            ease(1. - (1. - u1).powf(1.361), 0., 0.871)
        };
        let advance = 1. - withdraw;
        let engage = if dt < 0. { guided } else { advance };
        let arch_in = (PI * guided).sin().powi(2);
        let arch_out = (PI * withdraw).sin().powi(2);
        let base = if (dt < 0.) != a.placing {
            relaxed
        } else if a.stow {
            add(root, [0.25, 0.157, 0.243])
        } else {
            carry
        };
        let mut point = mix3(base, goal, engage);
        let factor = if dt < 0. {
            ease(dt, -1.134 * d, -0.28 * d)
        } else {
            1. - ease(dt, 0.315 * b, 1.114 * b)
        };
        let need = ease(goal[1] - base[1], 0.058, 0.341);
        point[1] = mix(point[1], mix(base[1], goal[1], factor), 0.837 * need);
        let progress = if dt < 0. {
            mix(guided, ease(u0, 0.376, 0.994), need * 0.685)
        } else {
            mix(advance, 1. - ease(u1, 0.026, 0.58), need * 0.881)
        };
        point = add(
            point,
            scale(normal, dot3(sub(goal, base), normal) * (progress - engage)),
        );
        let deviation = s.q[32].clamp(-0.087, 0.113);
        let lateral = (0.063 * a.near + 0.036 - 0.066 * a.side + 0.519 * deviation) * arch_in
            + (0.073 + 0.032 * f64::from(a.placing) + 0.059 * f64::from(a.stow)) * arch_out;
        point = add(point, scale(perpendicular, lateral));
        point[1] += s.q[33].clamp(0., 0.091) * arch_in * 0.57;
        point[1] += (0.071 + 0.133 * (goal[1] - 1.).max(0.) - 0.059 * a.floor) * arch_in;
        point[1] += (0.086 + 0.074 * f64::from(a.placing) + 0.078 * f64::from(a.stow)
            - 0.033 * a.floor)
            * arch_out;
        if a.stow {
            point[1] += 0.046 * arch_out;
            point[0] -= 0.113 * arch_out;
            point[2] += 0.12 * a.side * arch_out;
            let up = ease(u1, 0.026, 0.327) * (1. - ease(u1, 0.352, 0.694));
            point = add(
                point,
                scale(
                    sub(scale(EY, 0.036), scale(normal, 0.032)),
                    ease(a.p.height, 0.321, 0.741) * up,
                ),
            );
        }
        let depth = dot3(sub(point, goal), normal);
        let gap = dot3(sub(point, goal), mv(&surface, EX)).abs();
        let high = ease(depth, -inset - 0.136, -inset - 0.047)
            * (1. - ease(gap, 0.311, 0.441))
            * if dt < 0. {
                ease(u0, 0.088, 0.61)
            } else {
                1. - ease(u1, 0.446, 0.978)
            };
        let bottom = a.p.height
            + a.offset
            + (0.044 + 0.027 * f64::from(a.vessel)) * ease(dt.abs(), 0., 0.221);
        point[1] += (bottom - point[1]).max(0.) * high;
        track.push(point);
    }
    let mut path = smooth3(&track, a.hz * if a.stow { 0.047 } else { 0.038 });
    let shift = sub(goal, path[a.grasp]);
    let sweep = (0.012 + 0.017 * ease(a.height, 0.11, 0.19)) * a.p.radius / 0.034;
    let direction = mv(&ry(target.heading), EX);
    for (pos, s) in path.iter_mut().zip(&a.fields) {
        *pos = add(
            *pos,
            scale(shift, (-(s.dt / (0.131 + 0.051 * a.floor)).powi(2)).exp()),
        );
        if a.vessel {
            let phase = if a.placing { s.dt / b } else { -s.dt / d }.clamp(0., 1.);
            let corridor = ease(phase, 0., 0.242) * (1. - ease(phase, 0.287, 0.639));
            *pos = add(*pos, scale(direction, corridor * sweep));
        }
    }
    path
}

pub(super) fn objects(a: &Plan, body: &Body, shapes: &[Shape]) -> Value {
    let carry: Col = a
        .fields
        .iter()
        .map(|s| {
            if a.placing {
                1. - smoother(s.dt, -0.085, 0.015)
            } else {
                smoother(s.dt, -0.029, 0.089)
            }
        })
        .collect();
    let mut centers = holding_point(&body.r, &body.root, 1., shapes);
    for (pos, &w) in centers.iter_mut().zip(&carry) {
        *pos = mix3(a.goal, *pos, w);
        pos[1] = pos[1].max(a.offset * 0.971);
        pos[0] *= a.sign;
    }
    let mut rotations = if a.vessel {
        body.r
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let tilt = align(EY, mv(&row[35], shapes[i].axis));
                expv(scale(
                    scale(rotvec(&tilt), limit(carry[i], 0., 1., 0.003)),
                    0.417,
                ))
            })
            .collect()
    } else {
        let initial = tr(&body.r[a.grasp][35]);
        let turn: Vec<_> = body.r.iter().map(|m| mul_mat(&m[35], &initial)).collect();
        combine_rot(&vec![crate::rig::IDENTITY; turn.len()], &turn, &carry)
    };
    if a.sign < 0. {
        for row in &mut rotations {
            for j in 1..3 {
                row[0][j] *= -1.;
                row[j][0] *= -1.;
            }
        }
    }
    let gone = a.stow.then_some(a.c + 1.047 * a.back);
    let parts = stand_object(&a.p.item, a.p.radius, a.height);
    let item = object_motion("拾取物", &a.t, &centers, &rotations, parts, None, gone);
    let axis = a.sign * a.az.clamp(-0.944, 1.506);
    let center = add(
        [a.p.x, 0., a.p.z],
        scale(mv(&ry(axis), EZ), 0.211 - a.inset()),
    );
    let mut blocks = flat_room(-2.1, 3., 5.);
    blocks.extend(stand_table(center, a.p.height, axis, 0.683, 0.422));
    object_tracks(&[item], blocks, a.hz, a.t.len())
}
