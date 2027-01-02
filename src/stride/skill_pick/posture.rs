//! Transfer the fitted shelf response to the standing footprint, with one
//! supporting step when the target is out of arm's reach.
use super::*;

fn anchors(a: &Plan) -> [Anchor; 2] {
    let stride = a.az.clamp(-0.528, 1.56);
    let strength = ease(a.step, 0.011, 0.171);
    let mut start = a.root[0];
    start[1] = 0.;
    let mut delta = scale(mv(&ry((0.821 * a.az).clamp(-0.414, 1.42)), EZ), a.step);
    delta[0] += 0.032 * strength;
    if a.step >= 0.041 {
        delta[0] += 0.061 * a.floor;
    }
    let rise = 0.277 * a.far + 0.184 * ease(a.step, 0.274, 0.463) + 0.233 * a.floor;
    std::array::from_fn(|k| {
        let f = &a.feet[k];
        let mut foot = Anchor {
            ank: f.ank.clone(),
            yaw: f.yaw.clone(),
            pole: f.pole.clone(),
            p: f.p.clone(),
            toe: f.toe.clone(),
            custom_pole: None,
        };
        for (i, s) in a.fields.iter().enumerate() {
            let (h, offset) = rocker(f.p[i], f.toe[i]);
            let mut base = sub(sub(f.ank[i], start), turned(&ry(f.yaw[i]), 0., h, offset));
            if k == 1 {
                // Free the working foot early; the other one stays down
                // until the pelvis has crossed it.
                let (v, end) = a.swing(s.dt);
                let plant = smoother(v, 0., 1.) * (1. - smoother(end, 0., 1.));
                let air = (PI * v).sin().powi(2) + (PI * end).sin().powi(2);
                base = add(base, scale(delta, plant));
                base[0] += 0.037 * air * strength;
                base[1] += air * (0.029 + 0.026 * a.far) * strength;
                base[2] -= 0.015 * air * strength;
                foot.p[i] += 0.198
                    * strength
                    * ((PI * 2. * v).sin() + 0.82 * (PI * 2. * end).sin())
                    * air.clamp(0., 1.);
                foot.toe[i] += 0.437 * foot.p[i];
                foot.yaw[i] += (0.711 * stride + 0.126 * a.floor) * plant * strength;
                foot.pole[i] += (0.811 * stride + 0.233 * a.floor + 0.131 * a.down) * s.legs;
            } else {
                foot.p[i] += rise * s.hips;
                foot.toe[i] += 0.27 * foot.p[i];
                foot.pole[i] += (0.251 * stride - 0.214 * a.floor) * s.legs;
            }
            let (h, offset) = rocker(foot.p[i], foot.toe[i]);
            foot.ank[i] = add(base, turned(&ry(foot.yaw[i]), 0., h, offset));
        }
        foot
    })
}

/// One frame of the trunk, as offsets the reach can still adjust.
#[derive(Clone, Copy, Default)]
struct Trunk {
    root: Vec3,
    h: f64,
    pitch: f64,
    tilt: f64,
    waist: f64,
    spin: f64,
    roll: f64,
    shoulders: f64,
}

fn nominal(a: &Plan) -> Vec<Trunk> {
    let f = &a.fields[a.grasp];
    let (q, v) = (&f.q, &f.shelf);
    let (side, high, d, b) = (a.side, a.high, a.d, a.back);
    let (down, floor, far) = (a.down, a.floor, a.far);
    let bearing = a.az.clamp(-0.715, 1.59);
    let lr = v[0].clamp(0.02, 1.123);
    let dip = ((0.73 * lr + 0.18 * q[4] + 0.141 * down + 0.044 * (1. - a.near))
        .clamp(0.066, 1.211)
        + 0.202 * floor
        - 0.147 * high)
        .max(0.018);
    let shift = (0.5 * q[0] + 0.54 * v[5]).clamp(-0.078, 0.088);
    let aim = (0.413 * a.step + 0.351 * (0.797 * a.given[7]).clamp(0., 0.193)).clamp(0., 0.336);
    let mut horizontal = add(
        scale(mv(&ry(a.az), EZ), aim - (0.063 * floor + 0.031 * down)),
        scale(EX, 0.024 + shift * 0.29),
    );
    if a.step < 0.02 {
        horizontal = horizontal.map(|v| v.clamp(-0.12, 0.12));
    }
    let elevation = (0.31 * q[1] + 0.533 * (v[4] - 0.906)).clamp(-0.128, 0.017);
    let drop = 0.041 * down + 0.284 * floor + 0.017 * far + 0.016 * (1. - a.near) - 0.014 * high;
    let pred = q[5].clamp(-0.941, 0.483);
    let twist = (1. - side) * (0.464 * pred + 0.287 * v[2].clamp(-0.7, -0.109)) + 0.262 * side;
    let twist =
        (twist - 0.142 * far + 0.151 * high - 0.085 * f64::from(a.vessel)).clamp(-0.746, 0.426);
    let yaw_goal = twist + a.az.clamp(-0.637, 1.84) * 0.57;
    let hip_turn = 0.62 * bearing + 0.364 * twist;
    let roll = (0.48 * q[6] + 0.264 * v[3] - 0.155 * down + 0.134 * high).clamp(-0.371, 0.435);
    let strength = ease(a.step, 0.011, 0.171);
    let mut trunk = Vec::with_capacity(a.fields.len());
    for (i, s) in a.fields.iter().enumerate() {
        let (dt, chest, decay) = (s.dt, s.chest, s.decay);
        let adjust = |k: usize, x: f64| {
            let ends = a.fields[0].q[k] * (1. - ease(s.u, -0.87, -0.04))
                + a.fields[a.fields.len() - 1].q[k] * ease(s.u, 0.817, 2.916);
            (s.q[k] - ends - q[k] * x) * 0.846
        };
        let lagged = Sample::drive(dt, d, b, 0.061 * b, 1.113, 1.143);
        let residual = [adjust(0, lagged), adjust(1, s.legs), adjust(2, s.hips)];
        let mut pos = sub(a.root[i], [a.root[0][0], 0., a.root[0][2]]);
        pos = add(pos, scale(residual, decay * 0.522));
        pos[0] += horizontal[0] * lagged;
        pos[2] += horizontal[2] * s.hips;
        pos[1] += (elevation - drop) * s.legs;
        let h = 0.726 * bearing * chest + 0.123 * side * s.hips;
        let mut spin = yaw_goal * chest - h + 0.531 * adjust(5, chest) * decay;
        let mut waist = hip_turn * lagged - h + 0.028 * s.active;
        let tilt = (0.031 + 0.054 * far + 0.13 * side + 0.023 * down)
            * Sample::drive(dt, d, b, 0.041 * b, 1.097, 1.07)
            + 0.319 * adjust(3, chest).clamp(-0.177, 0.193) * decay;
        let mut pitch = dip * chest
            + 0.493 * (s.shelf[0] - lr * chest).clamp(-0.21, 0.202) * decay
            + 0.244 * adjust(4, chest) * decay;
        let mut shoulders = roll * chest + 0.257 * adjust(6, chest) * decay;
        if high > 0.02 {
            let lead = window(dt, -1.238 * d, -0.422 * d, -0.27 * d, 0.152 * b);
            pos = add(
                pos,
                scale(
                    add(scale(mv(&ry(a.az), EZ), 0.026), scale(EX, 0.012)),
                    lead * high,
                ),
            );
            spin -= 0.141 * high * (1. - 0.57 * side) * lead;
            pitch += 0.061 * high * lead;
            shoulders += 0.109 * high * lead;
        }
        if a.stow {
            let follow = window(dt, 0.018 * b, 1.076 * b, 1.042 * b, 1.914 * b);
            spin += 0.218 * follow;
            waist += 0.071 * follow;
            shoulders -= 0.043 * follow;
            pos[0] += 0.021 * follow;
            pos[2] -= 0.013 * follow;
        }
        trunk.push(Trunk {
            root: pos,
            h,
            pitch,
            tilt,
            waist,
            spin,
            roll: -0.023 * s.legs + 0.031 * side * chest,
            shoulders,
        });
    }
    let y = a.goal[1];
    if 0.041 < y && y < 0.777 {
        // Between the floor and the waist, hinge at the hips instead of
        // sinking the whole pelvis.
        let w = ease(y, 0.041, 0.246)
            * (1. - ease(y, 0.394, 0.777))
            * (1. - 0.35 * side)
            * a.p.hip_hinge;
        let at = trunk[a.grasp];
        let raise = (v[4] - at.root[1]).clamp(0., 0.239);
        let lean = (v[0] * 1.245 - at.pitch).clamp(0.042, 0.413);
        let open = (v[3] - at.shoulders).clamp(-0.2, 0.167) * 0.41;
        for (x, s) in trunk.iter_mut().zip(&a.fields) {
            x.root[1] += s.legs * w * raise;
            x.root[2] -= s.hips * w * (0.043 + 0.041 * a.near);
            x.pitch += w * lean * s.chest;
            x.shoulders += w * s.chest * open;
        }
    }
    if a.step > 0.04 {
        for (x, s) in trunk.iter_mut().zip(&a.fields) {
            let (v, end) = a.swing(s.dt);
            x.root[0] -=
                strength * (0.054 * (PI * v).sin().powi(2) + 0.041 * (PI * end).sin().powi(2));
        }
    }
    trunk
}

fn pose(a: &Plan, trunk: &[Trunk], change: &[Trunk], feet: &[Anchor; 2]) -> Body {
    const TRUNK: [usize; 5] = [1, 2, 3, 6, 32];
    let mut root = Vec::with_capacity(trunk.len());
    let mut torso: [Vec<Mat3>; TRUNK.len()] =
        std::array::from_fn(|_| Vec::with_capacity(trunk.len()));
    for (x, c) in trunk.iter().zip(change) {
        let pitch = x.pitch + c.pitch;
        let level = limit(0.737 * pitch - 0.034, -0.062, 1.094, 0.025);
        let pose = spine(
            x.h,
            pitch,
            level,
            x.waist,
            x.spin + c.spin,
            x.roll,
            x.shoulders + c.shoulders,
            x.tilt + c.tilt,
            0.,
            0.,
            0.,
            0.,
        );
        for (column, j) in torso.iter_mut().zip(TRUNK) {
            column.push(pose[j]);
        }
        root.push(add(x.root, c.root));
    }
    let active: Col = a.fields.iter().map(|s| s.body).collect();
    let mut world = a.pre.clone();
    for (j, goal) in TRUNK.into_iter().zip(torso) {
        place(
            &mut world,
            j,
            combine_rot(&joint(&a.pre, j), &goal, &active),
        );
    }
    for (row, s) in world.iter_mut().zip(&a.fields) {
        let lift = (0.124 * a.high - 0.048 * a.down + 0.082 * (1. - a.near)) * s.chest;
        let pro = (0.125 + 0.139 * (1. - a.near)) * (1. - 0.476 * a.side) * s.chest;
        row[32] = mul_mat(&row[32], &xyz(0., -pro, lift));
        row[6] = mul_mat(&row[6], &xyz(0., -0.038 * s.chest, -0.027 * s.chest));
    }
    legs_from_anchors(&mut root, &mut world, feet, a.hz, 0.184, 0.085, None);
    Body { root, r: world }
}

/// Move the body, not the wrist, until the arm covers the distance with a
/// plausible bend.
pub(super) fn reach(a: &Plan, guide: Vec3) -> (Body, Target) {
    let feet = anchors(a);
    let trunk = nominal(a);
    let mut change = vec![Trunk::default(); trunk.len()];
    let mut body = pose(a, &trunk, &change, &feet);
    let mut target = arms::contact(a, &body, guide);
    let i = a.grasp;
    let (upper, fore) = (length(bone(34)), length(bone(35)));
    let relaxed = a.given[5].clamp(0.38, 1.523);
    let cap =
        (upper * upper + fore * fore + 2. * upper * fore * (0.293 + 0.327 * relaxed).cos()).sqrt();
    let lower = 0.206
        + 0.167 * ease(a.reach, 0.393, 0.61)
        + 0.016 * ease(a.goal[0].hypot(a.goal[2]), 0.51, 0.643)
        - 0.079 * a.down;
    let axes = ry(trunk[i].h);
    let (forward, right) = (mv(&axes, EZ), mv(&axes, EX));
    for turn in 0..6 {
        if turn > 0 {
            target = arms::contact(a, &body, guide);
        }
        let arm = sub(target.tip, add(body.root[i], joint_offset(&body.r[i], 33)));
        let span = length(arm);
        let need = span - span.max(lower.min(cap - 0.004)).min(cap);
        if need.abs() < 0.0016 {
            break;
        }
        let v = unit(arm);
        let pitch = trunk[i].pitch + change[i].pitch;
        let rise = if v[1] < 0. { 0.816 } else { 0.311 } * if need < 0. { 0.219 } else { 1. };
        let push = [0.79 * v[0], rise * v[1], 0.79 * v[2]];
        let ahead = dot3(v, forward);
        let lean = ahead * pitch.cos() - v[1] * pitch.sin();
        for (c, s) in change.iter_mut().zip(&a.fields) {
            let hold = window(
                s.dt,
                -0.874 * a.d,
                -0.144 * a.d,
                0.024 * a.back,
                0.837 * a.back,
            ) * need;
            let root = add(c.root, scale(push, hold));
            c.root = [
                limit(root[0], -0.182, 0.156, 0.016),
                limit(root[1], -0.392, 0.063, 0.004),
                limit(root[2], -0.142, 0.217, 0.016),
            ];
            c.pitch = (c.pitch + hold * lean * 0.927).clamp(-0.331, 0.331);
            c.tilt = (c.tilt + hold * dot3(v, right) * 0.871).clamp(-0.19, 0.19);
            c.shoulders = (c.shoulders + hold * v[1] * 0.662).clamp(-0.167, 0.167);
            c.spin = (c.spin - hold * ahead * 0.885).clamp(-0.21, 0.21);
        }
        body = pose(a, &trunk, &change, &feet);
    }
    (body, target)
}

pub(super) fn attention(a: &Plan, body: &mut Body, path: &[Vec3]) {
    let dwell = if a.placing {
        0.379
    } else if a.stow {
        0.272 - 0.145 * a.side
    } else {
        0.897
    };
    let on = a.on - 0.024 - 0.119 * a.high;
    let off = a.c + dwell;
    let mut necks = Vec::with_capacity(path.len());
    let mut heads = Vec::with_capacity(path.len());
    let mut weights = Vec::with_capacity(path.len());
    for (i, s) in a.fields.iter().enumerate() {
        let t = a.t[i];
        let focus = if a.placing {
            a.goal
        } else {
            mix3(
                a.goal,
                path[i],
                smoother(s.dt, 0.016, 0.456) * (1. - 0.54 * f64::from(a.stow)),
            )
        };
        let mut d = sub(focus, add(body.root[i], joint_offset(&body.r[i], 4)));
        d[1] -= 0.067;
        let flat = d[0].hypot(d[2]);
        let tilt = limit(
            (-d[1]).atan2((flat - 0.048).max(0.022)),
            -0.611,
            1.438,
            0.046,
        );
        let angle = limit(d[0].atan2(d[2]), -1.626, 1.758, 0.049)
            * (0.32 + 0.68 * ease(flat, 0.064, 0.272));
        let gaze = window(t, on - 0.234, on + 0.167, off, off + 0.489);
        let natural = mv(&a.pre[i][5], EZ);
        let face = mix(natural[0].atan2(natural[2]), angle, gaze * 0.927);
        let neck = mix((-natural[1]).asin(), tilt, gaze * 0.972);
        let trunk = mv(&body.r[i][3], EZ);
        let forward = limit(trunk[0].atan2(trunk[2]), -1.87, 1.86, 0.062);
        let rib = (-trunk[1]).clamp(-1., 1.).asin();
        let face = forward + limit(wrap(face - forward), -1.064, 1.064, 0.067);
        let neck = rib + limit(wrap(neck - rib), -0.678, 0.693, 0.052);
        let shoulder = mv(&body.r[i][3], EX)[1].clamp(-1., 1.).asin();
        let life = 0.0062 * a.p.life * (4.37 * t + 0.51 * a.p.seed as f64).sin();
        heads.push(mul_mat(
            &ry(face + life),
            &xyz(neck, -life, shoulder * 0.251 + 0.012 * s.chest),
        ));
        necks.push(mul_mat(
            &ry(mix(forward, face, 0.534)),
            &xyz(mix(rib, neck, 0.548), 0., shoulder * 0.41),
        ));
        weights.push(s.body.max(gaze));
    }
    for (j, target) in [(4, necks), (5, heads)] {
        let motion = combine_rot(&joint(&a.pre, j), &target, &weights);
        place(&mut body.r, j, soften(&motion, a.hz * 0.052));
    }
}
