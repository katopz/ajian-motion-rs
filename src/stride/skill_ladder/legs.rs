use super::*;
use crate::{linalg::cross, stride::feet::bend_chain};
use std::f64::consts::PI;

fn markers(o: Vec3, r: &[Mat3; 87], k: usize) -> [Vec3; 4] {
    let toe = add(o, mv(&r[k], bone(k + 1)));
    let y = -rest(k)[1] + 0.001;
    let v = -rest(k + 1)[1];
    [
        add(o, mv(&r[k], [0., y, -0.025])),
        add(o, mv(&r[k], [0., y, 0.041])),
        add(toe, mv(&r[k + 1], [0., v + 0.002, 0.001])),
        add(toe, mv(&r[k + 1], [0., v + 0.005, 0.055])),
    ]
}
fn bottom(pts: &[Vec3; 4]) -> f64 {
    pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)
}
fn hip(a: &Climb, i: usize, j: usize) -> Vec3 {
    add(a.root[i], mv(&a.r[i][1], bone(j)))
}
struct Foot {
    j: usize,
    s: f64,
    ank: Vec<Vec3>,
    pole: Col,
}
fn foot(a: &mut Climb, s: f64) -> Foot {
    let first = s < 0.;
    let last = s == a.end_leg;
    let j = if first { 69 } else { 83 };
    let k = j + 2;
    let side = usize::from(!first);
    let start = side as f64;
    let end = a.n as f64 - if last { 3. } else { 2. };
    let raised = a.base != 0.;
    let entry = a.events[1];
    let mut sole = Vec::new();
    let mut pole = Vec::new();
    let mut fwd = Vec::new();
    let mut back = Vec::new();
    let mut poses = [Vec::new(), Vec::new()];
    for (i, &t) in a.t.iter().enumerate() {
        let u = a.u[i];
        let w = a.w[i];
        let next = 2. * ((u.clamp(start - 0.97, end) - start) / 2.).ceil() + start;
        let life = if next > start {
            smoother(u.min(end) - next, -0.933, -0.038)
        } else {
            0.
        };
        let level = if next > start {
            next - 2. + 2. * life
        } else {
            start
        };
        let arc = (PI * life).sin();
        let enter = if first {
            smoother(t, if a.speed < 1.84 { -0.418 } else { -0.341 }, -0.016)
        } else {
            smoother(u, 0.006, 0.974)
        };
        let (leave, unload) = if last {
            (
                smoother(w, -0.618_f64.min(a.period * 0.907 + 0.114), -0.006),
                smoother(w, -0.381, -0.128),
            )
        } else {
            (
                smoother(w, -0.024, if a.exit < 1.84 { 0.423 } else { 0.332 }),
                smoother(w, 0.105, 0.282),
            )
        };
        let yaw = ry(s * (0.104 + 0.061 * arc));
        let roll = 0.018
            + 0.173 * ease(u - level, 0.602, 1.147)
            + 0.51 * arc
            + 0.11 * (1. - enter)
            + 0.178 * (1. - leave) * unload;
        let f = if first {
            smoother(t, -0.481, -0.063)
        } else if raised {
            smoother(t, -0.093, entry - 0.083)
        } else {
            smoother(t, -0.053, entry - 0.093)
        };
        let b = if last {
            smoother(w, -0.127, 0.094)
        } else {
            smoother(w, 0.017, if a.exit < 1.84 { 0.287 } else { 0.212 })
        };
        fwd.push(f);
        back.push(b);
        let twist = ((0.293 * s).sin() + 0.06 * s * arc * arc).atan2((0.293 * s).cos());
        pole.push(mix(
            mix(a.e.feet[side].pole[i], twist, f),
            a.l.feet[side].pole[i],
            b,
        ));
        for (pose, pitch) in poses.iter_mut().zip([roll, 0.722 * roll]) {
            pose.push(mul_mat(&yaw, &xyz(pitch, 0., 0.)))
        }
        sole.push([
            s * (0.092 + 0.036 * arc),
            (level + 1. + a.base) * a.h + 0.021 * arc,
            0.012 - 0.134 * arc,
        ])
    }
    for (q, pose) in (k..=k + 1).zip(poses) {
        let column = |r: &World| r.iter().map(|row| row[q]).collect::<Vec<_>>();
        a.set(
            q,
            combine_rot(
                &combine_rot(&column(&a.e.r), &pose, &fwd),
                &column(&a.l.r),
                &back,
            ),
        )
    }
    let released = if raised {
        -0.335
    } else if a.speed > 1.84 {
        -0.195
    } else {
        -0.254
    };
    let pin = interp3(
        released,
        &a.t,
        &a.e.r
            .iter()
            .enumerate()
            .map(|(i, r)| markers(a.e.p[i][k], r, k)[2])
            .collect::<Vec<_>>(),
    );
    let z = knot(
        &a.t,
        &[
            (-0.34, -0.19),
            (-0.21, -0.458),
            (-0.085, -0.432),
            (0.016, -0.271),
            (0.57 * entry, 0.076),
            (entry, 0.261),
        ],
        0.035 * a.hz,
    );
    let y = knot(
        &a.t,
        &[
            (-0.342, -0.734),
            (-0.237, -0.68),
            (-0.124, -0.555),
            (-0.01, -0.486),
            (0.481 * entry, -0.365),
            (entry, -0.462),
        ],
        0.032 * a.hz,
    );
    let mut ank = Vec::new();
    for (i, &t) in a.t.iter().enumerate() {
        let local = markers([0.; 3], &a.r[i], k);
        let center = sub(sole[i], local[2]);
        let early = a.e.p[i][k];
        let p = if first {
            let trail = if raised {
                0.426
            } else if a.speed <= 1.84 {
                0.435
            } else {
                0.32
            };
            let b = smoother(t, -trail, -0.014);
            let lift = (PI * b).sin();
            add(
                mix3(early, center, b),
                [0.011 * s, 0.079 * lift, -0.026 * lift],
            )
        } else if raised {
            let q = smoother(t, -0.237, entry * 0.923);
            let moving = add(hip(a, i, j), [0.054 + 0.09 * (q * PI).sin(), y[i], z[i]]);
            mix3(
                mix3(early, moving, smoother(t, -0.337, -0.235)),
                center,
                smoother(t, 0.013, entry - 0.019),
            )
        } else {
            let mut stick = sub(pin, local[2]);
            stick[1] = 0.0024 - bottom(&local);
            let p = mix3(early, stick, smoother(t, released - 0.031, -0.107));
            let enter = smoother(t, -0.088, entry - 0.023);
            add(
                mix3(p, center, enter),
                scale([s * 0.06, 0.125, -0.019], (PI * enter).sin()),
            )
        };
        ank.push(p)
    }
    let late: Vec<_> = a.l.p.iter().map(|r| r[k]).collect();
    if last {
        let toe = interp3(0.114, &a.w, &late);
        let path = knot(
            &a.w,
            &[
                (-0.371, 0.139),
                (-0.23, 0.108),
                (-0.11, 0.073),
                (-0.057, 0.029),
                (0., 0.004),
                (0.141, 0.004),
            ],
            0.019 * a.hz,
        );
        let ret = knot(
            &a.w,
            &[
                (-0.65, 0.),
                (-0.465, -0.095),
                (-0.348, -0.164),
                (-0.246, -0.061),
                (-0.144, -0.004),
                (-0.074, 0.),
            ],
            0.027 * a.hz,
        );
        for (i, &w) in a.w.iter().enumerate() {
            let b = smoother(w, -a.period - 0.087, 0.014);
            let arc = (b * PI).sin().powi(2);
            let mut p = mix3(ank[i], mix3(toe, late[i], smoother(w, -0.088, 0.157)), b);
            p[1] += swing(w, -0.577, -0.276, -0.228, -0.066) * (a.height + 0.199 - p[1]).max(0.);
            p[0] += s * 0.054 * arc;
            p[2] -= 0.149 * arc;
            p[1] += (path[i] - (bottom(&markers(p, &a.r[i], k)) - a.height))
                * swing(w, -0.426, -0.197, 0.147, 0.269);
            if !a.rail {
                p[0] += s * 0.133 * swing(w, -0.652, -0.292, -0.222, 0.051);
                p[2] += ret[i];
                p[1] -= 0.143 * swing(w, -0.514, -0.367, -0.339, -0.172)
            }
            ank[i] = p
        }
    } else {
        let c = if a.exit > 1.84 { 0.317 } else { 0.328 };
        let ahead = interp3(c, &a.w, &late)[2];
        let v = interp(c, &a.w, &gradient_step(&a.col(|i| late[i][2]), 1. / a.hz));
        let anchor = interp3(-0.144, &a.w, &ank)[2];
        for (i, &w) in a.w.iter().enumerate() {
            let mut p = mix3(ank[i], late[i], smoother(w, 0.004, c));
            let z = hermite(
                w,
                [-0.148, -0.032, 0.077, c],
                [anchor, anchor - 0.039, -0.133, ahead],
                [0., -0.55, 0.74, v],
            );
            p[2] = mix(p[2], z, swing(w, -0.151, -0.086, c - 0.054, c));
            let arc = hermite(
                w,
                [-0.086, 0.043, 0.144, c + 0.015],
                [-a.h, -0.11, 0.114, 0.059],
                [0., 2.66, 0., -0.294],
            );
            p[1] += swing(w, -0.109, -0.055, 0.192, c + 0.041)
                * (arc - (bottom(&markers(p, &a.r[i], k)) - a.height));
            ank[i] = p
        }
    }
    let mut need = Vec::new();
    let mut floor = Vec::new();
    for (i, &p) in ank.iter().enumerate() {
        let pts = markers(p, &a.r[i], k);
        need.push(
            pts.iter()
                .map(|v| (a.height + 0.007 - v[1]) * smoother(v[2], 0.080, 0.109))
                .fold(f64::NEG_INFINITY, f64::max),
        );
        floor.push(0.002 - bottom(&pts))
    }
    let pay = envelope(&need, 0.046 * a.hz, 0.002);
    let ground = envelope(&floor, 0.032 * a.hz, 0.001);
    for (i, p) in ank.iter_mut().enumerate() {
        p[1] += pay[i] * smoother(a.w[i], -0.57, -0.17);
        p[1] += ground[i]
    }
    Foot { j, s, ank, pole }
}
pub(super) fn solve(a: &mut Climb) {
    let feet = [foot(a, -1.), foot(a, 1.)];
    let raw = a.col(|i| {
        feet.iter()
            .map(|f| {
                let v = sub(hip(a, i, f.j), f.ank[i]);
                let reach = length(bone(f.j + 1)) + length(bone(f.j + 2)) - 0.0061;
                v[1] - (reach * reach - length([v[0], 0., v[2]]).powi(2))
                    .max(0.082)
                    .sqrt()
            })
            .fold(f64::NEG_INFINITY, f64::max)
    });
    for (i, pay) in envelope(&raw, 0.061 * a.hz, 0.002).into_iter().enumerate() {
        a.root[i][1] -=
            pay * smoother(a.t[i], -0.508, -0.184) * (1. - smoother(a.w[i], 0.28, 0.604))
    }
    for Foot { j, s, ank, pole } in feet {
        let x = length(bone(j + 1));
        let y = length(bone(j + 2));
        for (i, &goal) in ank.iter().enumerate() {
            let o = hip(a, i, j);
            let v = sub(goal, o);
            let tip = add(
                o,
                scale(unit(v), limit(length(v), 0.241, x + y - 0.004, 0.006)),
            );
            let m = ry(pole[i]);
            let mut hint = mv(&m, EZ);
            let plane = unit(cross(unit(v), mv(&m, EX)));
            if a.base > 0. {
                hint = mix3(hint, plane, swing(a.t[i], -0.466, -0.33, 0.061, 0.194))
            }
            if !a.rail && s == a.end_leg {
                hint = unit(mix3(
                    hint,
                    unit(add(plane, [1.32 * s, 0., 0.08])),
                    swing(a.w[i], -0.787, -0.419, -0.166, 0.062),
                ))
            }
            let (knee, out) = bend_chain(o, tip, hint, x, y);
            let twist = ry(pole[i] * 0.71);
            for (k, ray) in [(j, sub(knee, o)), (j + 1, sub(out, knee))] {
                a.r[i][k] = mul_mat(&align(mv(&twist, bone(k + 1)), ray), &twist)
            }
        }
    }
}
