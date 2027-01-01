//! Bend into a reach on the existing gait without moving the planted toe.
use super::*;

fn rotate(axes: &Mat3, movement: Vec3, pre: &Mat3) -> Mat3 {
    mul_mat(&mul_mat(&mul_mat(axes, &expv(movement)), &tr(axes)), pre)
}
pub(in crate::stride) fn low_step(a: &mut Body, planned: Option<&[Col; 2]>) {
    let n = a.t.len();
    let mut pitch = vec![[0.; 3]; n];
    a.drop.clear();
    for (i, angle) in pitch.iter_mut().enumerate() {
        let mut total = 0.;
        for g in &a.goals {
            if g.outer {
                continue;
            }
            let up = window(g.dt[i], -g.attack - 0.236, -0.017, 0.018, g.leave + 0.306) * g.live[i];
            total += up * (0.132 * g.depth + 0.223 * g.low);
            angle[0] += up * (0.293 * g.depth + 0.462 * g.low);
            angle[2] -= up * g.s * (0.069 * g.depth + 0.117 * g.low);
        }
        a.drop
            .push((0.452 - softplus((0.452 - total) / 0.019) * 0.019) * ease(total, 0., 0.024));
    }
    a.changed = a.drop.iter().any(|&d| d > 1e-6);
    if !a.changed {
        return;
    }
    for (i, &angle) in pitch.iter().enumerate() {
        a.root[i][1] -= a.drop[i];
        a.r[i][1] = rotate(&a.axes[i], angle, &a.pre[i][1]);
    }
    for (s, j) in [(-1., 69), (1., 83)] {
        let k = side(s);
        let heel = j + 2;
        let thigh = length(bone(j + 1));
        let shin = length(bone(heel));
        struct Leg {
            prior: Vec3,
            lower: Vec3,
            toe: Vec3,
            pole: Vec3,
            hip: Vec3,
            forward: Vec3,
            pitch: f64,
            knee: Vec3,
            ankle: Vec3,
        }
        let mut legs: Vec<_> = (0..n)
            .map(|i| {
                let r = &a.pre[i];
                let d = a.drop[i];
                let oldhip = add(a.base[i], reach::joint_offset(r, j));
                let oldknee = add(oldhip, mv(&r[j], bone(j + 1)));
                let end = add(oldknee, mv(&r[j + 1], bone(heel)));
                let axis = unit(sub(end, oldhip));
                let prior = sub(oldknee, oldhip);
                let plane = sub(prior, scale(axis, dot3(prior, axis)));
                let bias = unit(mv(&a.axes[i], [0.18 * s, 0., 0.973]));
                let pole = add(
                    plane,
                    scale(
                        bias,
                        0.096 * ease(d, 0., 0.124) + 0.079 * ease(d, 0.103, 0.302),
                    ),
                );
                let hip = add(a.root[i], mv(&a.r[i][1], bone(j)));
                let (knee, ankle) = bend_chain(hip, end, pole, thigh, shin);
                let z = mv(&r[heel], EZ);
                Leg {
                    prior,
                    lower: sub(end, oldknee),
                    toe: add(end, mv(&r[heel], bone(heel + 1))),
                    pole,
                    hip,
                    forward: mv(&ry(z[0].atan2(z[2])), EZ),
                    pitch: (-z[1]).atan2(horiz(z)),
                    knee,
                    ankle,
                }
            })
            .collect();
        let mut lift = vec![0.; n];
        let passes = if planned.is_some() {
            1
        } else if a.drop.iter().any(|&d| ease(d, 0.035, 0.165) > 0.002) {
            3
        } else {
            0
        };
        for _ in 0..passes {
            if let Some(existing) = planned {
                lift.clone_from(&existing[k]);
            } else {
                let ideal: Col = legs
                    .iter()
                    .zip(&a.drop)
                    .map(|(b, &d)| {
                        let direction = sub(b.knee, b.ankle);
                        let tilt = dot3(direction, b.forward).atan2(direction[1]);
                        limit(tilt - b.pitch - 0.416, 0., 0.924, 0.072)
                            * ease(d, 0.035, 0.165)
                            * ease(tilt, 0.368, 0.689)
                    })
                    .collect();
                for ((v, target), &d) in lift
                    .iter_mut()
                    .zip(smooth(&ideal, 0.073 * a.hz))
                    .zip(&a.drop)
                {
                    *v = (0.333 * *v + 0.667 * target) * ease(d, 0., 0.069);
                }
            }
            for (i, b) in legs.iter_mut().enumerate() {
                let r = mul_mat(&a.pre[i][heel], &xyz(lift[i], 0., 0.));
                a.r[i][heel] = r;
                let foot = sub(b.toe, mv(&r, bone(heel + 1)));
                (b.knee, b.ankle) = bend_chain(b.hip, foot, b.pole, thigh, shin);
            }
        }
        a.heels[k] = lift;
        for (i, b) in legs.iter().enumerate() {
            a.r[i][j] = mul_mat(&align(b.prior, sub(b.knee, b.hip)), &a.pre[i][j]);
            a.r[i][j + 1] = mul_mat(&align(b.lower, sub(b.ankle, b.knee)), &a.pre[i][j + 1]);
        }
    }
}

pub(in crate::stride) fn anchor_torso(a: &mut Body) {
    a.counter = (0..a.t.len())
        .map(|i| {
            let load = a
                .goals
                .iter()
                .map(|g| {
                    window(g.dt[i], -g.attack - 0.199, -0.126, 0.128, g.leave + 0.29)
                        * (0.141 + 0.593 * g.run + 0.183 * ease(g.speed, 3.28, 5.47))
                        * g.live[i]
                })
                .sum::<f64>();
            limit(load, 0., 0.986, 0.009) * ease(load, 0., 0.158)
        })
        .collect();
    if !a.counter.iter().any(|&x| x >= 0.0001) {
        return;
    }
    for j in [2, 3, 4, 5, 6, 32] {
        let local: Vec<_> = a
            .axes
            .iter()
            .zip(&a.pre)
            .map(|(ax, r)| mul_mat(&tr(ax), &r[j]))
            .collect();
        let rate = if j == 4 || j == 5 {
            [0.614, 0.648, 0.625]
        } else {
            [0.385, 0.547, 0.715]
        };
        for (i, soft) in soften(&local, 0.137 * a.hz).iter().enumerate() {
            let v = rotvec(&mul_mat(soft, &tr(&local[i])));
            let delta = std::array::from_fn(|k| a.counter[i] * v[k] * rate[k]);
            a.pre[i][j] = mul_mat(&mul_mat(&a.axes[i], &expv(delta)), &local[i]);
        }
    }
}

pub(in crate::stride) fn raising(a: &mut Body) {
    let n = a.t.len();
    let mut up = vec![[0.; 3]; n];
    let mut waist = up.clone();
    let mut shoulder = [up.clone(), up.clone()];
    for g in &a.goals {
        let s = g.s;
        let close = ease(g.width, 0.407, 0.625);
        for (i, &u) in g.dt.iter().enumerate() {
            let q = g.res[i];
            let w = window(u, -g.attack - 0.168, -0.044, 0.048, g.leave + 0.112) * g.live[i];
            let ahead = 1. - ease(u, -g.attack * 0.72, 0.137);
            let swing = 2. * ease(u, -0.194, 0.156) - 1.;
            let lean = 0.039
                + 0.374 * g.depth
                + 0.653 * g.low
                + 0.292 * q[1].clamp(-0.132, 0.141) * a.skill;
            let incline = 0.07
                + 0.142 * close
                + 0.317 * g.depth
                + 0.155 * g.low
                + 0.524 * q[0].clamp(-0.114, 0.129) * a.skill;
            let bend = -0.023
                + 0.048 * g.depth
                + 0.027 * close
                + (0.212 - 0.087 * g.run) * swing
                + a.skill * (0.362 * q[3].clamp(-0.183, 0.183) + 0.182 * q[2].clamp(-0.138, 0.159));
            let tilt = 0.192 * g.high - 0.298 * g.depth + 0.071 * close;
            up[i] = add(up[i], scale([lean, bend * s, -s * incline], w));
            waist[i] = add(
                waist[i],
                scale([0.893 * lean, 0.384 * bend * s, -s * 0.974 * incline], w),
            );
            let sh = &mut shoulder[side(s)][i];
            *sh = add(
                *sh,
                scale(
                    [
                        0.012 + 0.131 * g.depth,
                        -s * (0.124 * ahead + 0.03),
                        s * tilt,
                    ],
                    w,
                ),
            );
        }
    }
    for pass in 0..3 {
        for i in 0..n {
            for (j, m) in [
                (2, waist[i]),
                (3, up[i]),
                (6, add(up[i], shoulder[0][i])),
                (32, add(up[i], shoulder[1][i])),
            ] {
                a.r[i][j] = rotate(&a.axes[i], m, &a.pre[i][j]);
            }
        }
        if pass == 2 {
            break;
        }
        for g in &a.goals {
            if g.outer {
                continue;
            }
            let (s, i) = (g.s, g.i);
            let span = mv(
                &tr(&a.axes[i]),
                sub(
                    g.point,
                    add(a.root[i], reach::joint_offset(&a.r[i], arm_joint(s))),
                ),
            );
            let need = limit(length(span) - (0.513 + 0.036 * g.run), 0., 0.154, 0.009);
            for (i, &u) in g.dt.iter().enumerate() {
                let gain =
                    need * window(u, -g.attack - 0.067, -0.052, 0.013, g.leave + 0.112) * g.live[i];
                let turn = gain * (span[2] * 3.21).clamp(-0.96, 1.61);
                let tilt = gain * (s * span[0] * 7.23).clamp(0., 2.93);
                let forward = gain * (-span[1] * 4.7).clamp(0., 1.93);
                let delta = [forward, -s * turn, -s * tilt];
                up[i] = add(up[i], scale(delta, 0.679));
                waist[i] = add(waist[i], scale(delta, 0.694));
                shoulder[side(s)][i][2] -= s * forward * 0.384;
            }
        }
    }
    for j in [2, 3, 6, 32] {
        let residual: Vec<_> = (0..n)
            .map(|i| {
                rotvec(&mul_mat(
                    &mul_mat(&mul_mat(&tr(&a.axes[i]), &a.r[i][j]), &tr(&a.pre[i][j])),
                    &a.axes[i],
                ))
            })
            .collect();
        for (i, v) in smooth3(&residual, 0.088 * a.hz).into_iter().enumerate() {
            a.r[i][j] = rotate(&a.axes[i], v, &a.pre[i][j]);
        }
    }
    a.up = smooth3(&up, 0.086 * a.hz);
}

pub(in crate::stride) fn aim_pass(a: &mut Body) {
    let gaze: Vec<Vec3> = (0..a.t.len())
        .map(|i| {
            let eye = add(a.root[i], reach::joint_offset(&a.pre[i], 5));
            let (mut pitch, mut yaw, mut weight) = (0., 0., 0.);
            for g in &a.goals {
                let d = mv(&tr(&a.axes[i]), sub(g.point, eye));
                let angle = (g.s * d[0]).atan2((d[2] + 0.142 + 0.236 * g.run).max(0.02));
                let phi = limit(angle, -0.782, 0.965 - 0.232 * g.run, 0.084);
                let dy = limit((-d[1]).atan2(horiz(d)), -0.422, 1.039, 0.031);
                let w = g.consider[i];
                yaw += w * g.s * (phi + 0.126 * a.skill * g.res[i][5].clamp(-0.224, 0.224));
                pitch += w * dy;
                weight += w;
            }
            [pitch / weight.max(1.), yaw / weight.max(1.), a.up[i][2]]
        })
        .collect();
    for (j, k, b) in [(4, 0.454, 0.31), (5, 0.877, 0.221)] {
        let shift: Vec<_> = gaze
            .iter()
            .map(|v| [k * v[0], k * v[1], b * v[2]])
            .collect();
        for (i, v) in smooth3(&shift, 0.092 * a.hz).into_iter().enumerate() {
            a.r[i][j] = rotate(&a.axes[i], v, &a.pre[i][j]);
        }
    }
}

pub(in crate::stride) fn opposite(a: &mut Body) {
    for s in [-1., 1.] {
        let j = arm_joint(s);
        for i in 0..a.t.len() {
            let (mut up, mut low) = ([0.; 3], [0.; 3]);
            for g in &a.goals {
                if g.s == s {
                    continue;
                }
                let w = g.signal[i];
                let q = g.res[i];
                let dz = (q[8] * 0.91).clamp(-0.084, 0.116) * a.skill;
                let x = (q[6] * 0.74).clamp(-0.044, 0.044) * a.skill;
                let lift = (q[9] * 0.481).clamp(-0.157, 0.172) * a.skill;
                let out = 0.096 + 0.252 * g.depth + 0.12 * g.low;
                up = add(
                    up,
                    scale([-0.823 * dz, 0.039 * s * w, (out - 1.23 * x) * s], w),
                );
                low = add(
                    low,
                    scale(
                        [
                            -2.39 * dz - lift,
                            0.173 * s * g.depth,
                            (out * 0.693 - x) * s,
                        ],
                        w,
                    ),
                );
            }
            for (k, delta) in [(j, up), (j + 1, low), (j + 2, low)] {
                a.r[i][k] = rotate(&a.axes[i], delta, &a.pre[i][k]);
            }
            for k in j + 3..j + 18 {
                let parent = body().par[k] as usize;
                a.r[i][k] = mul_mat(
                    &mul_mat(&a.r[i][parent], &tr(&a.pre[i][parent])),
                    &a.pre[i][k],
                );
            }
        }
    }
}
