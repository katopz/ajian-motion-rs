//! Clear the shin before take-off, then transfer support through the palm.
use super::*;
use crate::scipy_interp::cubic_spline_not_a_knot;

pub(super) fn edge(a: &mut Plan) {
    let q = &a.p;
    let gain = match a.idx {
        0 => {
            let speed = ease(q.speed, 2.35, 4.01);
            let wall = ease(q.height, 0.719, 1.071);
            let near = 0.816 + 0.141 * wall + 0.05 * speed;
            let far = 0.516 + 0.076 * wall + 0.075 * speed;
            a.z += 0.021 * softplus((near + 0.5 * q.depth - a.z) / 0.021);
            0.018 * softplus((a.z + 0.5 * q.depth + far - a.travel) / 0.018)
        }
        2 if !q.exchange => {
            a.z = (a.travel * 0.505)
                .max(0.631 + 0.578 * q.depth)
                .min(0.541 * a.travel + 0.179);
            (a.z + 0.588 + 0.365 * q.depth - a.travel).max(0.)
        }
        _ => return,
    };
    a.travel += gain;
    for (root, points) in a.late.root.iter_mut().zip(&mut a.late.p) {
        root[2] += gain;
        for j in [71, 85] {
            points[j][2] += gain;
        }
    }
}

pub(super) fn pressure(a: &mut Plan) {
    let p = &a.p;
    if a.idx == 2 && !p.exchange {
        let turn =
            0.568 + 0.092 * ease(p.depth, 0.14, 0.324) + 0.033 * ease(p.height, 0.721, 0.943);
        for (r, &u) in a.r.iter_mut().zip(&a.u) {
            let w = window(u, 0.085, 0.308, 0.45, 0.787);
            for (j, angle) in [(83, turn), (69, -0.122)] {
                let rot = ry(angle * w);
                for m in &mut r[j..j + 4] {
                    *m = mul_mat(&rot, m);
                }
            }
        }
    }
    let (x, z) = if p.exchange {
        (0.192, a.z - 0.352 * p.depth)
    } else {
        (
            [0.272, 0.238, 0.185][a.idx],
            a.z + [-0.004, 0.022, 0.025][a.idx],
        )
    };
    let target = [x, p.height + 0.009, z];
    let (gap, at) =
        a.u.iter()
            .enumerate()
            .filter(|(_, u)| (0.155..0.625).contains(*u))
            .map(|(i, &u)| {
                (
                    length(sub(add(a.root[i], joint_offset(&a.r[i], 33)), target)),
                    u,
                )
            })
            .min_by(|l, r| l.0.total_cmp(&r.0))
            .expect("support interval");
    let ideal = [0.372, 0.348, 0.384][a.idx];
    let high = if a.idx == 1 { 0.067 } else { 0.151 };
    let reach = ((gap - ideal).max(0.) * 1.09).min(high);
    let on = (at - 0.13).min(0.2);
    let off = (at + 0.103).max(0.54);
    let (start, end) = if a.idx == 2 {
        (-0.123, 0.328)
    } else {
        (-0.173, 0.407)
    };
    for ((r, &u), root) in a.r.iter_mut().zip(&a.u).zip(&mut a.root) {
        let mut transfer = window(u, -0.211, on, off, 1.151);
        if p.exchange {
            transfer *= 1. - 0.67 * smoother(u, 0.398, 0.677);
        }
        let mut side = (0.461 * reach / 0.271).min(0.158) * transfer;
        if a.idx == 1 {
            side *= 0.22;
        }
        let pitch = side * if a.idx == 0 { 0.331 } else { 0.238 };
        for (k, c, b) in [
            (2, 1.08, 0.75),
            (3, 1.18, 1.01),
            (6, 0.65, 0.53),
            (32, 1.52, 0.94),
            (4, 0.52, 0.48),
            (5, 0.21, 0.24),
        ] {
            r[k] = mul_mat(&xyz(pitch * b, 0., -side * c), &r[k]);
        }
        let load = reach * (1. - 0.461);
        root[1] -= load * window(u, start, end, 0.53, 1.053)
            + load * 0.23 * window(u, -0.18, 0.073, 0.089, 0.38);
    }
}

// Only a drop extends the clock. Resample each world rotation at the
// warped time, then project the cubic interpolant back to SO(3).
pub(super) fn ledge(a: &mut Plan, jump: &Jump, drop: f64) -> Col {
    if drop == 0. {
        return vec![0.; a.t.len()];
    }
    let h = a.p.hz;
    let height = a.col(|i| a.root[i][1]);
    let initial = (-gradient(&smooth(&height, h * 0.027), &a.t)[a.j]).clamp(0.925, 2.776);
    let arriving = (initial * initial + 19.62 * drop).sqrt();
    let delta = ((arriving - initial) / 9.81 * h).round_ties_even().max(1.) / h;
    let (t, d, i, j) = timebase(jump, a.d + delta);
    let start = a.d * [0.554, 0.53, if a.p.exchange { 0.612 } else { 0.562 }][a.idx];
    let diff = d - a.d;
    let u: Col = t.iter().map(|&s| ease(s, start, d)).collect();
    let warp: Col = t
        .iter()
        .zip(&u)
        .map(|(&s, &w)| (s - diff * w).clamp(a.t[0], a.t[a.t.len() - 1]))
        .collect();
    let curve = |y: &[f64]| cubic_spline_not_a_knot(&a.t, y);
    let mut world = vec![[crate::rig::IDENTITY; 87]; t.len()];
    for &k in &body().ids {
        for y in 0..3 {
            for x in 0..3 {
                let f = curve(&a.col(|i| a.r[i][k][y][x]));
                for (row, &v) in world.iter_mut().zip(&warp) {
                    row[k][y][x] = f.eval(v);
                }
            }
        }
        for row in &mut world {
            row[k] = action::near_rotation(row[k]);
        }
    }
    let extra = (a.travel / a.d * 0.57 + 0.43 * a.catch) * diff;
    let coords = [0, 1, 2].map(|k| curve(&a.col(|i| a.root[i][k])));
    a.root = warp
        .iter()
        .zip(&u)
        .map(|(&w, &s)| {
            [
                coords[0].eval(w),
                coords[1].eval(w),
                coords[2].eval(w) + extra * s,
            ]
        })
        .collect();
    a.u = warp.iter().map(|&w| interp(w, &a.t, &a.u)).collect();
    a.r = world;
    a.early.root.resize(t.len(), *a.early.root.last().unwrap());
    a.early.r.resize(t.len(), *a.early.r.last().unwrap());
    let mut phase = vec![a.late.phase[0]; j - a.j];
    phase.append(&mut a.late.phase);
    a.late.phase = phase;
    a.travel += extra;
    (a.t, a.d, a.i, a.j) = (t, d, i, j);
    let gain = arriving - initial;
    let handover = (0.0278 * gain).min(0.044).min(drop * 0.249);
    let tail = (2.94 * handover / gain.max(0.0001)).min(0.097);
    let down = gain.min(2.87 * (drop - handover) / (d - start));
    hermite(
        &a.t,
        &[start, d, d + tail],
        &[drop, handover, 0.],
        &[0., -down, 0.],
    )
    .into_iter()
    .map(|x| x.clamp(0., drop))
    .collect()
}
