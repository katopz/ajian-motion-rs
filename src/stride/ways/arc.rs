//! A running half circle with a true speed trough: one support clock per
//! candidate, footprints held in the world, and room for the free leg.
use super::{
    super::{
        balance::joint_solve,
        feet::{foot_plan, knee_at, rocker, solve_legs, straight_hip, vertical},
        phase, pose,
        signal::{gradient, integrate},
        skill_corner::{score, select, swing, Bend, Prior, Request},
        skill_landing::intervals,
        skill_walk,
        skills::normalize,
        state::{world, Col, Foot, Gait, GaitKind, State},
        vectors::*,
    },
    load::Posed,
};
use crate::{
    format::AjianError,
    linalg::{mv, tr, Mat3, Vec3},
};
use serde_json::Value;

pub(super) struct Sweep {
    pub path: Request,
    pub tightness: f64,
    pub effort: f64,
}

impl Sweep {
    pub fn centre(&self) -> f64 {
        self.path.before + 0.5 * self.path.width
    }

    /// 23 knots sampled from an analytic heading and speed field.
    fn gait(&self, cfg: &Value) -> Result<Gait, AjianError> {
        let (q, view) = (&self.path, self.centre());
        let u: Col = (0..23).map(|i| -1. + i as f64 * (2. / 22.)).collect();
        let strength = 0.22 + 0.20 * self.tightness;
        let power: Col = u
            .iter()
            .map(|u| {
                let peak = (-0.5 * (u / (0.411 - 0.167 * self.tightness)).powi(2)).exp();
                (1. - smoother(u.abs(), 0.85 - 0.781 * strength, 1.))
                    * (1. + self.tightness.max(0.) * 4. * peak)
            })
            .collect();
        let yaw = integrate(&power, &u);
        let heading = super::field(cfg, "heading", 0.);
        let mut gait = skill_walk::gait(cfg)?;
        gait.seconds = q.before + q.width + q.after;
        gait.angles = u
            .iter()
            .zip(&yaw)
            .map(|(x, y)| [view + 0.5 * x * q.width, heading + q.turn * (y / yaw[22])])
            .collect();
        gait.speeds = u
            .iter()
            .map(|&x| {
                let goal = if x <= 0. { q.enter } else { q.exit };
                let shift = mix(
                    smoother(x.abs(), 0., 1.),
                    (x.abs() * 1.253).min(1.),
                    0.38 + 0.2 * self.tightness,
                );
                [view + x * 0.538 * q.width, mix(q.apex, goal, shift)]
            })
            .collect();
        if gait.speeds.iter().any(|v| v[1] >= 3.48) {
            let drive = 0.7 + 0.3 * self.effort;
            let burst = |&[t, v]: &[f64; 2]| [t, ease(v, 3.095, 4.863) * drive];
            gait.burst = gait.speeds.iter().map(burst).collect();
        }
        // A runner who slows for a single stance is still running.
        if q.enter.min(q.exit) >= 2.031 && q.apex >= 1.21 {
            gait.gait = GaitKind::Run;
        }
        Ok(gait)
    }

    pub fn solve(&self, cfg: &Value) -> Result<Posed, AjianError> {
        let q = Bend {
            centre: self.centre(),
            width: self.path.width,
            turn: self.path.turn,
            apex: self.path.apex,
        };
        let gait = self.gait(cfg)?;
        let mut prior = None;
        let first = phase::with_phase(gait.clone(), &[], |a| prior = Some(Prior::measure(a, &q)))?;
        let prior = prior.expect("initialized clock");
        let again = |shift: f64| {
            phase::with_phase(gait.clone(), &[], |a| {
                a.phi.iter_mut().for_each(|v| *v += shift);
            })
        };
        select(first, &prior, &q, 0.014, again, |mut a, shift, trust| {
            calm_lean(&mut a);
            prior.upper(&mut a, &q, trust);
            self.out_of_bend(&mut a);
            let (r, feet) = self.footwork(&mut a);
            let mut rows = pose::Solved::pack_rows(&a, &r);
            normalize(&mut rows)?;
            let cost = score::risk(&a, &q, &prior, &feet, &rows, shift);
            Ok((cost, Posed { a, r, feet }))
        })
    }

    /// Prepare trunk and arms for the exit while the inside foot still pushes.
    fn out_of_bend(&self, a: &mut State) {
        let (q, hz) = (&self.path, a.p.hz);
        let load = ease(q.enter.max(q.exit), 1.98, 4.18) * self.effort;
        if load <= 0. {
            return;
        }
        let sign = q.turn.signum();
        let rate = gradient(&smooth(&a.v, 0.08 * hz), &a.t);
        let effort = a.col(|i| ease(rate[i], -0.07, 2.89));
        let pressure = smooth(&a.col(|i| a.heading_speed[i].abs() * a.v[i]), 0.063 * hz);
        let w = a.col(|i| {
            let d = (a.t[i] - self.centre()).abs();
            load * (1. - smoother(d, 0.14 * q.width, 0.65 * q.width))
        });
        for i in 0..a.n() {
            let lean = sign * (pressure[i] / 9.8).clamp(0., 0.744);
            let w = w[i];
            a.extra_side[i] += 0.142 * w * lean;
            a.extra_roll[i] -= 0.064 * w * lean;
            a.tilt_corr[i] -= 0.074 * w * lean;
            a.extra_lean[i] += w * (0.057 + 0.157 * effort[i]);
            a.bias[i] -= w * (0.024 + 0.026 * ease(pressure[i], 2.61, 6.98));
            a.upper_swing[i] += w * (0.037 - 0.213 * effort[i]);
            a.eyes[i] += 0.034 * w;
        }
        for s in [-1., 1.] {
            let k = if s < 0. { "l_" } else { "r_" };
            // The arm on the inside is balanced against knee clearance.
            let side = if sign == s { 1. } else { -1. };
            let mut add = |name: &str, f: &dyn Fn(f64) -> f64| {
                a.y.edit(&format!("{k}{name}"), |i, v| v + w[i] * f(effort[i]));
            };
            add("out_arm", &|_| 0.091 - 0.042 * side);
            add("out_fore", &|_| 0.049 + 0.057 * side);
            add("up_arm", &|e| side * 0.062 - 0.081 * e);
            add("fore", &|e| side * 0.101 + 0.103 * e - 0.113 * (1. - e));
        }
    }

    fn footwork(&self, a: &mut State) -> (World, [Foot; 2]) {
        let mut feet = [foot_plan(a, -1.), foot_plan(a, 1.)];
        let hip = straight_hip(a);
        swing::repair(a, &mut feet);
        let active = a.col(|i| {
            let (t, q) = (a.t[i], &self.path);
            smoother(t, q.before - 0.641, q.before - 0.119)
                * (1. - smoother(t, q.before + q.width + 0.075, q.before + q.width + 0.672))
                * (0.253 + 0.747 * ease(a.runs[i], 0.11, 0.948))
        });
        let contacts = [(-1., 69), (1., 83)].map(|(s, j)| {
            let f = &mut feet[usize::from(s > 0.)];
            anchor(a, f, s, j, &hip, &active)
        });
        clear(a, &mut feet, &contacts);
        recover(a, &mut feet, &hip, &active);
        let mut r = world(a.n());
        for (row, hip) in r.iter_mut().zip(hip) {
            row[1] = hip;
        }
        solve_legs(a, &feet, &mut r);
        pose::torso(a, &mut r);
        pose::arms(a, &mut r);
        (r, feet)
    }
}

/// The lean through the trough follows the slow part of the path only.
fn calm_lean(a: &mut State) {
    let Some(raw) = a.outside.take() else { return };
    let slow = smooth(&raw, 0.118 * a.p.hz);
    a.outside = Some(a.col(|i| {
        let cap = 0.119 + 0.085 * ease(a.v[i], 1.65, 3.04);
        cap * (mix(raw[i], slow[i], 0.91) / cap).tanh()
    }));
}

/// Hold each loaded sole still and carry the shift through the next swing.
/// Returns the frames of every support.
fn anchor(
    a: &State,
    f: &mut Foot,
    s: f64,
    j: usize,
    hip: &[Mat3],
    active: &[f64],
) -> Vec<(usize, usize)> {
    let (hz, u) = (a.p.hz, &a.t);
    let rolling: Vec<(f64, f64)> = (0..a.n()).map(|i| rocker(&a.p, f.p[i], f.toe[i])).collect();
    let base: Vec<Vec3> = (0..a.n())
        .map(|i| {
            sub(
                f.ank[i],
                turned(&ry(f.yaw[i]), 0., rolling[i].0, rolling[i].1),
            )
        })
        .collect();
    let mut soles = base.clone();
    let mut track = f.yaw.clone();
    let flat: Vec<bool> = f.lock.iter().map(|&v| v > 0.836).collect();
    let mut supports = vec![];
    for (i, end) in intervals(&flat) {
        let last = end - 1;
        if (last - i) as f64 <= 0.036 * hz {
            continue;
        }
        let k = (i + last) / 2;
        let (mut mark, mut total) = ([0.; 3], 0.);
        for n in i..end {
            let w = 0.5 + 0.5 * smoother(f.lock[n], 0.86, 0.992);
            mark = add(mark, scale(base[n], w));
            total += w;
        }
        mark = scale(mark, 1. / total);
        mark[1] = 0.;
        let run = a.runs[i..end].iter().sum::<f64>() / (end - i) as f64;
        // Wider only where the foot crosses under the body.
        let load = run * ease(a.heading_speed[k].abs(), 0.285, 1.898);
        let mut goal = add(mark, turned(&a.r[k], s * 0.022 * load, 0., 0.));
        let gap = |n: usize| sub(goal, add(a.root[n], mv(&hip[n], bone(j))));
        let (mut worst, mut at) = (f64::NEG_INFINITY, i);
        for n in i..end {
            let d = gap(n);
            let centre = a.root[n][1] + mv(&hip[n], bone(j))[1];
            let rise = 0.822 - 0.009 * a.runs[n] + centre - f.ank[n][1];
            let cap = ((leg() - 0.014).powi(2) - rise * rise).max(0.056).sqrt();
            let miss = d[0].hypot(d[2]) - cap;
            if miss > worst {
                (worst, at) = (miss, n);
            }
        }
        if worst > 0. {
            let d = gap(at);
            goal = sub(
                goal,
                scale(unit([d[0], 0., d[2]]), (worst * 0.629).min(0.104)),
            );
        }
        let spot = add(mark, scale(sub(goal, mark), 0.871));
        let yaw = median(&f.yaw[i..end]);
        for n in i..end {
            soles[n] = [spot[0], base[n][1], spot[2]];
            track[n] = yaw;
        }
        supports.push((i, last));
    }
    for pair in supports.windows(2) {
        let (i, j) = (pair[0].1, pair[1].0);
        let (from, to) = (sub(soles[i], base[i]), sub(soles[j], base[j]));
        for n in i + 1..j {
            let w = (n - i) as f64 / (j - i) as f64;
            let left = 1. - smoother(u[n], u[i] - 0.013, u[i] + 0.121);
            let right = smoother(u[n], u[j] - 0.129, u[j] + 0.014);
            let offset = mix3(from, to, smoother(w, 0., 1.));
            // The toe is already moving before it is fully clear: keep only
            // the mismatch at either boundary.
            let lock0 = sub(sub(soles[i], base[n]), offset);
            let lock1 = sub(sub(soles[j], base[n]), offset);
            let hold = add(scale(lock0, left), scale(lock1, right));
            let moved = add(
                add(base[n], offset),
                scale(hold, mix(0.52, 0.746, a.runs[n])),
            );
            soles[n] = [moved[0], base[n][1], moved[2]];
            let yaw = f.yaw[n];
            track[n] = yaw + 0.68 * (left * (track[i] - yaw) + right * (track[j] - yaw));
        }
    }
    let change: Vec<Vec3> = soles.iter().zip(&base).map(|(a, b)| sub(*a, *b)).collect();
    let change = smooth3(&change, hz * 0.017);
    let spin = smooth(&a.col(|i| track[i] - f.yaw[i]), hz * 0.019);
    for i in 0..a.n() {
        let yaw = f.yaw[i] + spin[i] * 0.867 * active[i];
        let (h, z) = rolling[i];
        f.ank[i] = add(
            add(base[i], scale(change[i], active[i] * 0.867)),
            turned(&ry(yaw), 0., h, z),
        );
        f.yaw[i] = yaw;
    }
    supports
}

pub(super) fn median(x: &[f64]) -> f64 {
    let mut x = x.to_vec();
    x.sort_unstable_by(f64::total_cmp);
    let n = x.len();
    0.5 * (x[(n - 1) / 2] + x[n / 2])
}

/// Move only a flying ankle aside, by one amplitude per swing.
fn clear(a: &State, feet: &mut [Foot; 2], contacts: &[Vec<(usize, usize)>; 2]) {
    let hz = a.p.hz;
    for _ in 0..2 {
        let need = a.col(|i| {
            let d = mv(&tr(&a.r[i]), sub(feet[1].ank[i], feet[0].ank[i]));
            let width = 0.149 + 0.017 * ease(a.heading_speed[i].abs(), 0.72, 2.863);
            let danger =
                (-0.5 * ((d[2] - 0.025) / 0.199).powi(2) - 0.5 * (d[1] / 0.207).powi(2)).exp();
            0.014 * softplus((width - d[0]) / 0.014) * danger
        });
        if need[a.window.clone()].iter().all(|&v| v < 0.003) {
            break;
        }
        for ((f, supports), s) in feet.iter_mut().zip(contacts).zip([-1., 1.]) {
            let mut correction = vec![0.; a.n()];
            for pair in supports.windows(2) {
                let (i, j) = (pair[0].1, pair[1].0);
                if j <= i + 1 {
                    continue;
                }
                let part = |n: usize| (n - i) as f64 / (j - i) as f64;
                let motion = |n: usize| (std::f64::consts::PI * part(n)).sin().powi(2);
                let (mut most, mut at) = (f64::NEG_INFINITY, i);
                for n in i..=j {
                    let p = need[n] * motion(n).powf(0.25);
                    if p > most {
                        (most, at) = (p, n);
                    }
                }
                if most < 0.003 {
                    continue;
                }
                let profile: Col = (i..=j)
                    .map(|n| motion(n) * (-0.5 * ((part(n) - part(at)) / 0.236).powi(2)).exp())
                    .collect();
                let amount = (most * 0.91).min(0.133) / phase::peak(&profile).max(0.723);
                for (c, p) in correction[i..=j].iter_mut().zip(profile) {
                    *c = amount * p;
                }
            }
            let explicit = f.explicit.as_mut().expect("set by the swing repair");
            for (i, c) in smooth(&correction, hz * 0.027).into_iter().enumerate() {
                let c = c * (1. - f.lock[i] * 0.986) * s;
                f.ank[i] = add(f.ank[i], turned(&a.r[i], c, 0., 0.));
                explicit[i] = explicit[i].max(ease(c.abs(), 0.01, 0.066));
            }
        }
    }
}

/// Agree the pelvis and leg-length requests before the final solve.
fn recover(a: &mut State, feet: &mut [Foot; 2], hip: &[Mat3], active: &[f64]) {
    let n = a.p.hz;
    let difference = vertical(a, feet, hip);
    let top = a.col(|i| a.desired[i] - difference[i]);
    let extra = smooth(
        &a.col(|i| 0.013 * softplus((a.desired[i] - top[i] + 0.012) / 0.013)),
        n * 0.032,
    );
    let target = a.col(|i| a.desired[i] - active[i] * extra[i] * 0.686);
    let calm = smooth(&target, n * 0.032);
    a.desired = a.col(|i| mix(target[i], calm[i], active[i] * 0.769));
    for (j, f) in [69, 83].into_iter().zip(feet.iter_mut()) {
        let knee = knee_at(a, f, hip, j, &a.desired, [-0.97, 0.982]);
        let soft = smooth(&knee, n * 0.029);
        let explicit = f.explicit.as_mut().expect("set by the swing repair");
        for i in 0..a.n() {
            let turn = ease(a.heading_speed[i].abs(), 0.525, 1.744);
            let goal = 0.611 * knee[i] + 0.389 * soft[i];
            let gain = (0.732 + 0.225 * turn) * 0.68;
            f.bend[i] = mix(f.bend[i], goal, active[i] * gain);
            explicit[i] = explicit[i].max(active[i] * 0.602);
        }
    }
    joint_solve(a, feet, hip);
}
