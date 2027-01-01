use super::*;
use crate::stride::{
    pose::fingers,
    reach::{contact_with_limits, hand_orientation, wrist_cap},
};
use std::f64::consts::PI;
struct Target {
    goal: Vec3,
    hold: Mat3,
    guide: Vec3,
    contact: f64,
    arc: f64,
    high: f64,
    change: f64,
}
fn target(a: &Climb, s: f64, j: usize, i: usize, offset: f64) -> Target {
    let u = a.u[i];
    let t = a.t[i];
    let w = a.w[i];
    let first = if s < 0. { 0. } else { 1. };
    let gap = (1.331 / a.h).floor().clamp(4., 5.);
    let n = a.n as f64 + a.base;
    let load = (u + 0.055 - first + offset).clamp(if s < 0. { 0.995 } else { -1. }, n + 1.);
    let wave = (0.5 * load).ceil();
    let top = first + gap + a.base - 1. + 2. * wave;
    let grip = |k: f64| {
        if k >= n {
            (
                [
                    0.26 * s,
                    a.height + ((k - n) * a.h - 0.008).clamp(0.026, 0.613) + 0.007,
                    -0.002,
                ],
                1.,
            )
        } else {
            ([0.128 * s, k * a.h + 0.007, -0.007], 0.)
        }
    };
    let (v0, h0) = grip(top - 2.);
    let (v1, h1) = grip(top);
    let b = smoother(
        if wave == 0. {
            2.
        } else {
            load - 2. * (wave - 1.)
        },
        0.047,
        0.853,
    );
    let arc = (PI * b).sin() * ease(length(sub(v1, v0)), 0.047, 0.328);
    let goal = add(mix3(v0, v1, b), scale([0.031 * s, 0.034, -0.087], arc));
    let side = mix(h0, h1, b);
    let leads = s == a.end_leg;
    let upper = mv(&a.raw[i][j], unit(bone(j + 1)));
    let slow = a.speed <= 1.84 && a.rail;
    let reach = if s < 0. {
        smoother(t, if slow { -0.64 } else { -0.53 }, 0.09)
    } else {
        smoother(t, if slow { -0.53 } else { -0.439 }, 0.016)
    };
    if !a.rail {
        let last = n - 1.;
        let touch = first + 2. * ((last - gap - first) * 0.5).ceil() + 0.82;
        let high = smoother(u, touch - 0.852, touch + 0.134);
        let df = smoother(u, last - 2.631, last - 1.389);
        let (x, z, dz) = if leads {
            (0.234, 0.071, 0.142)
        } else {
            (0.249, 0.113, 0.087)
        };
        let lip = [
            s * (x + 0.031 * df),
            a.height + 0.017 + 0.024 * (1. - df),
            z + dz * df,
        ];
        let rise = (high * PI).sin();
        let arc = arc * (1. - smoother(u, touch - 0.712, touch - 0.216)) + 0.667 * rise;
        let goal = add(mix3(goal, lip, high), scale([0., 0.077, -0.086], rise));
        let long = unit(mix3(
            [0.018 * s, 0.8 - 0.14 * arc, 0.713],
            [0.037 * s, 0.14, 0.95],
            smoother(u, touch - 0.735, touch - 0.066),
        ));
        let down = unit(mix3(
            [0.031 * s, -0.59, 0.835],
            [0.047 * s, -0.943, -0.103],
            smoother(u, touch - 0.714, touch + 0.011),
        ));
        let hold = hand_orientation(s, long, down);
        let depart = if leads { -0.319 } else { -0.228 };
        let lift = smoother(w, depart, depart + 0.582);
        let change = smoother(w, depart + 0.21, depart + 0.644);
        let goal = mix3(goal, add(a.root[i], [s * 0.231, 0.161, 0.462]), lift);
        let contact = reach * (1. - smoother(w, depart + 0.19, depart + 0.688));
        let guide = mix3(
            mix3(
                add(scale(upper, 0.575), [0.61 * s, -0.41, -0.32]),
                [0.663 * s, -0.387, -0.948],
                high,
            ),
            [0.396 * s, -0.766, -0.477],
            lift,
        );
        return Target {
            goal,
            hold,
            guide,
            contact,
            arc: (arc + lift).clamp(0., 1.),
            high,
            change,
        };
    }
    let drop = if leads {
        smoother(w, 0.041, 0.468)
    } else {
        smoother(w, 0.129, 0.397)
    };
    let transfer = smoother(w, -0.628, -0.253);
    let end = [
        0.26 * s,
        0.746 + a.height,
        0.017 + if leads { 0.18 } else { 0.114 } * smoother(w, -0.558, -0.226),
    ];
    let off = if leads { -0.192 } else { -0.118 };
    let release = smoother(w, off, off + 0.391);
    let free = add(
        a.root[i],
        [
            0.219 * s,
            if leads { 0.25 } else { 0.232 },
            if leads { 0.435 } else { 0.34 },
        ],
    );
    let goal = add(
        mix3(mix3(goal, end, transfer), free, release),
        scale([-s * 0.019, 0.049, 0.054], (release * PI).sin()),
    );
    let arc = arc * (1. - transfer) + release * 0.737;
    let contact = reach * (1. - drop);
    let direction = unit(mix3(
        [-0.05 * s, 0.807 - 0.15 * arc, 0.697 + 0.064 * arc],
        [0.066 * s, 0.227 - 0.499 * ease(w, -0.558, 0.08), 0.91],
        side,
    ));
    let palm = unit(mix3(
        [-0.03 * s, -0.608, 0.778],
        [0.914 * s, -0.226, 0.287],
        side,
    ));
    let flat = smoother(w, -0.754, -0.252);
    let hold = hand_orientation(
        s,
        unit(mix3(direction, [0.018 * s, -0.287, 0.93], flat)),
        unit(mix3(palm, [0.234 * s, -0.937, -0.212], flat)),
    );
    let guide = mix3(
        mix3(
            add(scale(upper, 0.589), [0.578 * s, -0.472, -0.274]),
            [0.934 * s, -0.372, -0.721],
            smoother(w, -0.722, -0.386),
        ),
        [0.546 * s, -0.84, -0.44],
        smoother(w, off + 0.011, off + 0.263),
    );
    Target {
        goal,
        hold,
        guide,
        contact,
        arc,
        high: 0.,
        change: smoother(w, off + 0.011, off + 0.331),
    }
}
pub(super) fn solve(a: &mut Climb, s: f64) {
    let j = if s < 0. { 7 } else { 33 };
    let wrist = j + 2;
    let phases: Col = (0..a.n).map(|i| i as f64).collect();
    let timing: Col = a.events.iter().map(|t| t / a.period).collect();
    let targets: Vec<_> =
        a.u.iter()
            .enumerate()
            .map(|(i, &u)| {
                let offset = if a.n >= 10 {
                    (0.248 * (interp(u, &phases, &timing) - u)).clamp(-0.079, 0.083)
                        * swing(u, 0.17, 1.98, a.n as f64 - 3.71, a.n as f64 - 1.98)
                } else {
                    0.
                };
                target(a, s, j, i, offset)
            })
            .collect();
    let off = if a.rail {
        hand_orientation(s, [0.03 * s, -0.18, 0.92], [-0.618 * s, -0.787, 0.])
    } else {
        hand_orientation(s, [-s * 0.053, -0.483, 0.934], [-0.72 * s, -0.467, 0.])
    };
    let hands = combine_rot(
        &targets.iter().map(|v| v.hold).collect::<Vec<_>>(),
        &vec![off; targets.len()],
        &a.col(|i| targets[i].change),
    );
    let extension = a.col(|i| 0.637 + 0.24 * targets[i].high);
    let contact = a.col(|i| targets[i].contact);
    contact_with_limits(
        &a.root,
        &mut a.r,
        s,
        &targets.iter().map(|v| v.goal).collect::<Vec<_>>(),
        &hands,
        &targets.iter().map(|v| v.guide).collect::<Vec<_>>(),
        &contact,
        0.53,
        &extension,
        0.303,
        true,
        0.228,
        0.008,
    );
    let weights = a.col(|i| swing(a.t[i], -0.656, -0.392, a.d + 0.268, a.d + 0.501));
    for (k, span) in [(j, 0.03), (j + 1, 0.042), (wrist, 0.043)] {
        let raw: Vec<_> = a.r.iter().map(|r| r[k]).collect();
        let filtered: [Vec<Vec3>; 3] = std::array::from_fn(|axis| {
            smooth3(
                &raw.iter().map(|m| m[axis]).collect::<Vec<_>>(),
                span * a.hz,
            )
        });
        let seek: Vec<_> = (0..raw.len())
            .map(|i| near_rotation(std::array::from_fn(|axis| filtered[axis][i])))
            .collect();
        a.set(k, combine_rot(&raw, &seek, &weights))
    }
    let mut hand = world(a.t.len());
    for (i, r) in a.r.iter_mut().enumerate() {
        let lower = unit(mv(&r[j + 1], bone(wrist)));
        r[wrist] = wrist_cap(s, lower, r[wrist], 0.524, extension[i] - 0.005, 0.298);
        hand[i][wrist] = r[wrist]
    }
    let curl = a.col(|i| {
        let v = &targets[i];
        mix(
            0.207 + 0.827 * v.contact * (1. - 0.911 * v.arc),
            0.14,
            v.high * swing(a.t[i], -1., 0., a.d - 0.166, a.d + 0.243),
        )
    });
    fingers(&mut hand, wrist, s, &curl);
    let weight = a.col(|i| swing(a.t[i], -0.589, -0.178, a.d + 0.053, a.d + 0.452));
    for k in wrist + 1..wrist + 16 {
        let p = body().par[k] as usize;
        let local = |r: &[Mat3; 87]| mul_mat(&tr(&r[p]), &r[k]);
        let src: Vec<_> = (0..hand.len()).map(|i| local(a.prior(i))).collect();
        let dst: Vec<_> = hand.iter().map(local).collect();
        for (r, m) in a.r.iter_mut().zip(combine_rot(&src, &dst, &weight)) {
            r[k] = mul_mat(&r[p], &m)
        }
    }
}
