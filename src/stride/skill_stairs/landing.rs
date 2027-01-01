//! Unload the final descending swing, then restore support and clear the
//! landing before solving both legs against the same pelvis height.
use super::{envelope, field, foot::indices, step_clearance, Clock};
use crate::stride::{
    feet::{rocker, solve_legs},
    skill_hike::settle_reach,
    skill_route::Swing,
    state::{Col, Foot},
    vectors::*,
};
use serde_json::Value;
use std::f64::consts::PI;

fn window(u: f64, [a, b, c, d]: [f64; 4]) -> f64 {
    smoother(u, a, b) * (1. - smoother(u, c, d))
}

fn trailing(c: &Clock, f: &mut Foot, side: f64, softness: f64) {
    let a = &c.a;
    let h = (c.levels[1] - c.levels[0]).abs();
    let ground = c.y[c.n + (-c.k[0]) as usize];
    let hz = a.p.hz;
    let mut z = Col::with_capacity(a.n());
    let mut y = Vec::with_capacity(a.n());
    let mut risk = Col::with_capacity(a.n());
    for (i, (mid, u)) in indices(c, side).enumerate() {
        let idx = c.k[mid] - c.n as f64;
        let load = |active: bool, bounds| {
            if active {
                window(u, bounds) * softness
            } else {
                0.
            }
        };
        let m = load(idx == 0., [-0.891, -0.472, 0.593, 0.955]);
        let interior = load(idx < 0., [-0.85, -0.41, 0.484, 0.864]);
        let low = load(idx == 0., [-0.559, -0.292, 0.284, 0.702]);
        let ordinary = load(idx == 1., [-0.887, -0.404, 0.35, 0.844]);
        let floor = f.ank[i][1] + c.yhop[i];
        let (old, z0) = rocker(&a.p, f.p[i], f.toe[i]);
        let amount = 1. - 0.317 * m - 0.171 * interior - 0.258 * ordinary;
        f.p[i] *= amount;
        f.toe[i] *= amount;
        let (new, z1) = rocker(&a.p, f.p[i], f.toe[i]);
        let mut pos = f.ank[i];
        pos[2] -= 0.549 * (z0 - z1);
        z.push(pos[2]);
        let mut v = floor - old + new;
        v -= interior * (0.214 * h).min(0.039) * window(u, [-0.354, 0.014, 0.232, 0.604]);
        let rise = h * (1. - smoother(u, -0.489, 0.297)).clamp(0., 1.);
        let air = (0.026 + 0.011 * (u * 4.1).sin()) * (u.clamp(-1., 1.) * PI * 0.5).cos().powi(2);
        v = mix(v, rise + new + air + ground, m) - ordinary * 0.018;
        y.push((v, floor, old, new, c.k[mid] >= 1. && idx <= 2.));
        let edge = step_clearance(c, pos, f.yaw[i], f.p[i], f.toe[i], 0.004);
        risk.push(edge + 0.001 - v);
        f.bend[i] -= RAD * (24. * low + 7.8 * interior + 7.6 * ordinary);
    }
    let offsets = envelope(&risk, a.dt, 0.048);
    let delta = a.col(|i| {
        let (v, floor, _, _, active) = y[i];
        if active {
            v + offsets[i] - floor
        } else {
            0.
        }
    });
    let z = smooth(&z, 0.009 * hz);
    for (i, d) in smooth(&delta, 0.018 * hz).into_iter().enumerate() {
        let (_, _, old, new, _) = y[i];
        f.ank[i][1] += d;
        f.ank[i][2] = z[i];
        f.lift[i] = (f.lift[i] + d + old - new).max(0.);
    }
    if let Some(t) = &mut f.terrain {
        t.relative_pitch.clone_from(&f.p);
    }
}
pub(super) fn light(c: &mut Clock, swings: &mut [Swing; 2], preload: &mut [f64], cfg: &Value) {
    if c.sign > 0. {
        return;
    }
    let softness = field(cfg, "softness", 1.);
    for (s, f) in [-1., 1.].into_iter().zip(swings) {
        trailing(c, &mut f.foot, s, softness);
    }
    let a = &mut c.a;
    for (i, v) in preload.iter_mut().enumerate() {
        let phase = c.pass[i] - c.n as f64;
        let hold = window(phase, [-1.37, -0.113, 1.282, 3.266]);
        a.root[i][2] += softness * hold * (0.059 - a.depth[i]);
        *v += 0.018 * c.stair[i] * softness * (1. - smoother(phase, -1.11, -0.135));
        *v -= 0.012 * (-((phase - 0.04) / 0.36).powi(2)).exp();
        a.vertical[i] *= 1. - 0.231 * hold;
    }
}

fn float_to_step(c: &Clock, side: f64, f: &mut Foot, cfg: &Value) {
    let steps = field(cfg, "small_steps", 3.);
    if steps < 3. {
        return;
    }
    let active = field(cfg, "drive_out", 1.) * field(cfg, "release_gain", 1.);
    let missing: Col = indices(c, side)
        .enumerate()
        .map(|(i, (mid, u))| {
            if c.k[mid] != c.n as f64 + steps - 1. {
                return 0.;
            }
            let floor = rocker(&c.a.p, f.p[i], f.toe[i]).0 + c.y.last().unwrap();
            let lift = (f.ank[i][1] - floor).clamp(0., 0.12);
            0.003 * softplus((0.034 - lift) / 0.003) * window(u, [-0.28, 0.171, 0.24, 0.745])
        })
        .collect();
    for (v, d) in f.ank.iter_mut().zip(smooth(&missing, 0.021 * c.a.p.hz)) {
        v[1] += d * active;
    }
}

pub(super) fn accept(c: &mut Clock, feet: &mut [Foot; 2], r: &mut World, cfg: &Value, mode: &str) {
    if c.sign > 0. {
        return;
    }
    let unload = field(cfg, "softness", 1.);
    let n = c.n as f64;
    let phase = c.a.col(|i| c.pass[i] - n);
    for (side, f) in [-1., 1.].into_iter().zip(feet.iter_mut()) {
        let offsets: Vec<_> = indices(c, side)
            .enumerate()
            .map(|(i, (mid, u))| {
                let index = if u < 0. { mid - 1 } else { mid + 1 };
                let age = c.pass[i] - c.k[index];
                let hold = window(age, [-0.493, -0.254, 0.196, 0.536])
                    * unload
                    * window(phase[i], [-1.05, -0.51, 1.85, 3.18]);
                let (h, depth) = rocker(&c.a.p, f.p[i], f.toe[i]);
                let aim = add(
                    c.anchor[index],
                    turned(&ry(f.yaw[i]), 0., h + 0.0013, depth),
                );
                scale(sub(aim, f.ank[i]), hold)
            })
            .collect();
        let offsets = smooth3(&offsets, 0.018 * c.a.p.hz);
        let mut risk = Col::with_capacity(f.ank.len());
        for (i, (mid, u)) in indices(c, side).enumerate() {
            let v = &mut f.ank[i];
            *v = add(*v, offsets[i]);
            if c.k[mid] - n == 1. {
                let free = window(u, [-0.68, -0.352, 0.354, 0.723]);
                v[1] += 0.034 * free * (1. - u.abs()).max(0.).powf(0.52);
                let depth = rocker(&c.a.p, f.p[i], f.toe[i]).1;
                let desired = mix(
                    c.anchor[mid - 1][2],
                    c.anchor[mid + 1][2],
                    smoother(u, -0.636, 0.668),
                ) + 0.541 * depth;
                v[2] += free * 0.476 * (desired - v[2]);
            }
            risk.push(step_clearance(c, *v, f.yaw[i], f.p[i], f.toe[i], 0.004) - v[1] + 0.0012);
        }
        for (i, d) in envelope(&risk, c.a.dt, 0.047).into_iter().enumerate() {
            f.ank[i][1] += d * smoother(phase[i], -2.1, -1.28);
        }
        if mode == "CompactRecovery" {
            float_to_step(c, side, f, cfg);
        }
    }
    let hip: Vec<_> = r.iter().map(|w| w[1]).collect();
    settle_reach(&mut c.a, feet, &hip);
    solve_legs(&c.a, feet, r);
}
