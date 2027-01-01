//! Sole patches, obstacle clearance and supported leg motion.
use super::*;

pub(in crate::stride) fn midpoints_from_foot(
    ank: Vec3,
    foot: &Mat3,
    toe: &Mat3,
    j: usize,
) -> [Vec3; 12] {
    let tip = add(ank, mv(foot, bone(j + 3)));
    let y = -rest(j + 2)[1] + 0.001;
    let v = -rest(j + 3)[1];
    let mid = [
        add(ank, mv(foot, [0., y, -0.025])),
        add(ank, mv(foot, [0., y, 0.041])),
        add(tip, mv(toe, [0., v + 0.002, 0.001])),
        add(tip, mv(toe, [0., v + 0.005, 0.055])),
    ];
    let mut pts = [[0.; 3]; 12];
    for (k, w) in [0.022, 0.028, 0.030, 0.022].into_iter().enumerate() {
        let edge = scale(mv(if k == 3 { toe } else { foot }, EX), w);
        pts[k] = mid[k];
        pts[k + 4] = add(mid[k], edge);
        pts[k + 8] = sub(mid[k], edge);
    }
    pts
}

fn points(a: &Plan, j: usize, ank: &[Vec3]) -> Vec<[Vec3; 12]> {
    a.r.iter()
        .zip(ank)
        .map(|(r, &p)| midpoints_from_foot(p, &r[j + 2], &r[j + 3], j))
        .collect()
}
fn low(pts: &[Vec3; 12]) -> f64 {
    pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)
}

/// Raise a foot smoothly around each edge crossing. Neighboring samples share
/// the same height envelope rather than solving the maximum independently.
fn foot_arch(a: &Plan, s: f64, pts: &[[Vec3; 12]]) -> Col {
    let hz = a.p.hz;
    let mut need = vec![0.0_f64; pts.len()];
    for j in 0..12 {
        let z = a.col(|i| pts[i][j][2]);
        let speed = gradient_step(&z, 1. / hz);
        for (i, h) in need.iter_mut().enumerate() {
            let p = pts[i][j];
            if (p[2] - a.z).abs() - 0.5 * a.p.depth < 0.009 + 0.52 / hz * speed[i].abs() {
                *h = h.max(a.p.height + 0.057 - p[1]);
            }
        }
    }
    let ids: Vec<_> = (0..pts.len()).filter(|&i| need[i] > 0.00015).collect();
    if ids.is_empty() {
        return need;
    }
    let span = 0.079 + 0.014 * a.p.depth / 0.22;
    let spread = |height: &[f64]| {
        a.col(|i| {
            ids.iter()
                .map(|&k| (-0.5 * ((a.t[i] - a.t[k]) / span).powi(2)).exp() * height[k])
                .fold(0., f64::max)
        })
    };
    let mut shape = smooth(&spread(&need), 0.032 * hz);
    for (y, &t) in shape.iter_mut().zip(&a.t) {
        *y *= 1.073;
        if s == a.take {
            *y *= smoother(t, -0.023, 0.143)
        }
        if s > 0. {
            *y *= 1. - smoother(t, a.d - 0.164, a.d + 0.024)
        }
    }
    let residual = a.col(|i| (need[i] - shape[i]).max(0.));
    let extra = smooth(&spread(&residual), 0.023 * hz);
    a.col(|i| shape[i] + extra[i] * 1.042)
}

fn turn_leg(a: &mut Plan, f: &mut Foot, ank: &mut [Vec3]) {
    let (s, j) = (f.s, f.j);
    let curve =
        |pairs: &[(f64, f64)]| knot(&a.u, pairs, a.p.hz * if s > 0. { 0.039 } else { 0.048 });
    let (control, ang, bend, side) = if s > 0. {
        (
            a.col(|i| window(a.u[i], -0.192, 0.131, 0.74, 1.023)),
            curve(&[
                (-0.198, -0.727),
                (0.0, 0.236),
                (0.115, 1.412),
                (0.202, 1.768),
                (0.339, 1.815),
                (0.507, 1.567),
                (0.759, 0.925),
                (0.893, 0.527),
                (1.03, 0.253),
            ]),
            curve(&[
                (-0.22, 1.367),
                (-0.03, 1.947),
                (0.145, 1.978),
                (0.276, 1.362),
                (0.419, 0.769),
                (0.57, 0.567),
                (0.784, 0.519),
                (1.02, 0.681),
            ]),
            curve(&[
                (-0.234, -0.013),
                (-0.043, -0.282),
                (0.112, -1.067),
                (0.19, -1.033),
                (0.292, -0.689),
                (0.464, -0.228),
                (0.66, -0.092),
                (0.91, 0.051),
                (1.1, 0.039),
            ]),
        )
    } else {
        (
            a.col(|i| window(a.u[i], -0.039, 0.298, 0.764, 1.193)),
            curve(&[
                (0.0, -0.29),
                (0.089, -0.098),
                (0.162, 0.591),
                (0.249, 1.461),
                (0.36, 1.764),
                (0.493, 1.714),
                (0.663, 1.589),
                (0.913, 0.853),
                (1.078, 0.28),
                (1.19, -0.365),
            ]),
            curve(&[
                (0.0, 0.508),
                (0.16, 1.537),
                (0.236, 1.826),
                (0.347, 1.72),
                (0.531, 0.873),
                (0.687, 0.605),
                (0.932, 1.135),
                (1.17, 1.751),
            ]),
            curve(&[
                (-0.088, -0.05),
                (0.02, -0.26),
                (0.154, -1.22),
                (0.255, -1.355),
                (0.369, -1.102),
                (0.54, -0.636),
                (0.864, -0.494),
                (1.06, -0.21),
                (1.2, -0.042),
            ]),
        )
    };
    let (x, y) = (length(bone(j + 1)), length(bone(j + 2)));
    let mut target = Vec::with_capacity(ank.len());
    for (i, p) in ank.iter_mut().enumerate() {
        let yaw = ry(side[i]);
        let forward = mv(&yaw, [0., -ang[i].cos(), ang[i].sin()]);
        let reach = (x * x + y * y + 2. * x * y * bend[i].cos()).sqrt();
        *p = mix3(*p, add(f.hip[i], scale(forward, reach)), control[i]);
        target.push(mul_mat(
            &yaw,
            &xyz(-0.733 * (ang[i] - 0.5 * bend[i]) + 0.24, 0., 0.),
        ));
        f.hinge.push(mv(&yaw, EX));
    }
    for k in [j + 2, j + 3] {
        let raw: Vec<_> = a.r.iter().map(|r| r[k]).collect();
        a.set(k, combine_rot(&raw, &target, &control));
    }
}

fn landing_roll(a: &Plan, f: &Foot, foot: &mut [Vec3]) {
    let t = a.col(|i| a.t[i] - a.d);
    let pts = points(a, f.j, foot);
    let core: Vec<_> = pts.iter().map(|p| p[2]).collect();
    let center = interp3(0.102, &t, &core);
    let reach = length(bone(f.j + 1)) + length(bone(f.j + 2)) - 0.009;
    let mut delta = Vec::with_capacity(foot.len());
    for (i, p) in foot.iter_mut().enumerate() {
        let v = t[i];
        let slope = window(
            v,
            if a.idx == 0 { -0.14 } else { -0.182 },
            -0.018,
            0.15,
            0.29,
        );
        let adjust = scale(sub(center, core[i]), slope);
        p[0] += adjust[0];
        p[2] += adjust[2];
        let g = low(&pts[i]);
        let at = window(v, -0.17, -0.082, 0.056, 0.137);
        let h = 0.0026 + 1.185 * (-v - 0.005).max(0.).powf(1.21);
        let lift = at * (h - g).max(0.);
        let [x, y, z] = sub(f.hip[i], *p);
        let excess = y - (reach * reach - (x * x + z * z)).max(0.01).sqrt();
        delta.push(lift + (excess - lift).max(0.) * (1. - smoother(v, -0.076, 0.014)) * at);
    }
    let smoothed = smooth(&delta, 0.026 * a.p.hz);
    let step = a.col(|i| {
        mix(
            smoothed[i],
            delta[i],
            window(t[i], -0.059, -0.006, 0.06, 0.127),
        )
    });
    let raise = envelope(
        &a.col(|i| 0.0025 - (low(&pts[i]) + step[i])),
        0.022 * a.p.hz,
        0.0014,
    );
    for (i, p) in foot.iter_mut().enumerate() {
        p[1] += step[i] + raise[i]
    }
}

fn leg_target(a: &mut Plan, s: f64) -> Foot {
    let j = if s < 0. { 69 } else { 83 };
    let mut f = Foot {
        j,
        s,
        ..Default::default()
    };
    let mut ank = Vec::with_capacity(a.t.len());
    for (i, r) in a.r.iter().enumerate() {
        let hip = add(a.root[i], reach::joint_offset(r, j));
        let thigh = mv(&r[j], bone(j + 1));
        let calf = mv(&r[j + 1], bone(j + 2));
        f.hip.push(hip);
        f.thigh.push(thigh);
        f.calf.push(calf);
        let k = a.idx;
        let offset = if s < 0. {
            scale(
                [-[0.047, 0.024, 0.071][k], 0.018, [0.096, 0.039, 0.169][k]],
                window(a.u[i], 0.101, 0.46, 0.646, 1.023),
            )
        } else {
            scale(
                [0.027, -[0.067, 0.048, 0.039][k], [0.081, 0.071, 0.122][k]],
                window(a.u[i], 0.391, 0.639, 0.817, 1.032),
            )
        };
        ank.push(add(add(add(hip, thigh), calf), offset))
    }
    if a.p.exchange {
        turn_leg(a, &mut f, &mut ank)
    }
    let (take, hit) = (s == a.take, s > 0.);
    for (i, p) in ank.iter_mut().enumerate() {
        let t = a.t[i];
        let f0 = if take {
            smoother(
                t,
                if a.p.exchange { -0.061 } else { -0.047 },
                if a.idx == 0 {
                    0.183
                } else if a.p.exchange {
                    0.159
                } else {
                    0.166
                },
            )
        } else {
            smoother(t, -0.255, 0.032)
        };
        let f1 = if hit {
            smoother(t, a.d - 0.175, a.d + 0.059)
        } else {
            smoother(t, a.d - 0.084, a.d + 0.241)
        };
        *p = mix3(mix3(a.early.p[i][j + 2], *p, f0), a.late.p[i][j + 2], f1);
    }
    let pts = points(a, j, &ank);
    let fence = foot_arch(a, s, &pts);
    for (i, p) in ank.iter_mut().enumerate() {
        let t = a.t[i];
        p[1] += if a.p.exchange {
            limit(fence[i], -0.09, 0.124, 0.011)
        } else {
            fence[i]
        };
        let contact = (if take {
            1. - smoother(t, -0.042, 0.076)
        } else {
            0.
        }) + (if hit {
            smoother(t, a.d - 0.072, a.d + 0.032)
        } else {
            0.
        });
        p[1] -=
            (low(&pts[i]) - 0.004) * contact * window(t, -0.138, -0.069, a.d + 0.085, a.d + 0.15);
    }
    let need: Col = points(a, j, &ank).iter().map(|p| 0.002 - low(p)).collect();
    for (p, h) in ank.iter_mut().zip(envelope(&need, 0.033 * a.p.hz, 0.00187)) {
        p[1] += h
    }
    if hit {
        landing_roll(a, &f, &mut ank)
    }
    f.sole = points(a, j, &ank).iter().map(low).collect();
    f.ank = ank;
    f
}

pub(in crate::stride) fn solve_clearance(a: &mut Plan) {
    let feet = [-1., 1.].map(|s| leg_target(a, s));
    let mut cost = vec![0.0_f64; a.t.len()];
    for f in &feet {
        let (x, y) = (length(bone(f.j + 1)), length(bone(f.j + 2)));
        let l2 = x * x + y * y + 2. * x * y * 0.186_f64.cos();
        for (i, h) in cost.iter_mut().enumerate() {
            let [x, y, z] = sub(f.hip[i], f.ank[i]);
            let above = y - (l2 - x * x - z * z).max(0.013).sqrt();
            *h = h.max(above.max(0.) * (1. - ease(f.sole[i], 0.015, 0.082)));
        }
    }
    for (root, drop) in a
        .root
        .iter_mut()
        .zip(envelope(&cost, 0.044 * a.p.hz, 0.0013))
    {
        root[1] -= drop
    }
    for f in &feet {
        place_leg(a, f)
    }
}

fn place_leg(a: &mut Plan, f: &Foot) {
    let (j, s, d, hz) = (f.j, f.s, a.d, a.p.hz);
    let (x, y) = (length(bone(j + 1)), length(bone(j + 2)));
    let hip: Vec<_> =
        a.r.iter()
            .enumerate()
            .map(|(i, row)| add(a.root[i], reach::joint_offset(row, j)))
            .collect();
    let delta: Vec<_> = hip.iter().zip(&f.ank).map(|(&p, &q)| sub(q, p)).collect();
    let mut radius = a.col(|i| limit(length(delta[i]), 0.243, x + y - 0.0039, 0.008));
    if s > 0. {
        let opening = a.col(|i| {
            ((radius[i] * radius[i] - x * x - y * y) / (2. * x * y))
                .clamp(-1., 1.)
                .acos()
        });
        let min = smooth(&opening, hz * 0.043);
        for (i, r) in radius.iter_mut().enumerate() {
            let w = window(a.t[i], d - 0.163, d - 0.099, d - 0.022, d + 0.028);
            let bend = opening[i] + 0.966 * w * (min[i] - opening[i]).max(0.);
            *r = (x * x + y * y + 2. * x * y * bend.cos()).sqrt()
        }
    }
    let guides: Vec<_> = delta
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if a.p.exchange {
                let phase = window(a.u[i], -0.264, -0.079, 1.076, 1.35);
                let hinge = unit(mix3(EX, f.hinge[i], phase));
                unit(cross(unit(v), hinge))
            } else {
                let pole = sub(unit(f.thigh[i]), unit(f.calf[i]));
                reach::safeaxis(pole, unit(v), [0.119 * s, 0., 1.])
            }
        })
        .collect();
    let guides = smooth3(&guides, 0.021 * hz);
    let mut aim: [Vec<Mat3>; 2] = Default::default();
    for (i, r) in a.r.iter_mut().enumerate() {
        let dir = unit(delta[i]);
        let target = add(hip[i], scale(dir, radius[i]));
        let (knee, out) = bend_chain(hip[i], target, guides[i], x, y);
        let thigh = sub(knee, hip[i]);
        let calf = sub(out, knee);
        r[j] = mul_mat(&align(f.thigh[i], thigh), &r[j]);
        r[j + 1] = mul_mat(&align(f.calf[i], calf), &r[j + 1]);
        if a.p.exchange {
            let axis = unit(cross(guides[i], dir));
            aim[0].push(basis(bone(j + 1), EX, thigh, axis));
            aim[1].push(basis(bone(j + 2), EX, calf, axis));
        }
    }
    if a.p.exchange {
        let w = a.col(|i| window(a.u[i], -0.256, -0.056, 1.164, 1.376));
        for (k, target) in aim.iter().enumerate() {
            let raw: Vec<_> = a.r.iter().map(|r| r[j + k]).collect();
            a.set(j + k, combine_rot(&raw, target, &w))
        }
        let lift = a.col(|i| window(a.t[i], 0., 0.104, d - 0.166, d - 0.012));
        for (k, sigma) in [(j, 0.033), (j + 1, 0.029), (j + 2, 0.026), (j + 3, 0.026)] {
            a.regularize(k, sigma, &lift)
        }
    }
}
