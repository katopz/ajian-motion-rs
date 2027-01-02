//! What the free leg does around a planted turn.
use super::{
    super::{
        skill_recover::directed::derivative,
        state::{Col, State},
        vectors::*,
    },
    bell,
    plant::{clear_swing, push, soles},
    Cut, Redirect, Step, Tuning,
};
use crate::linalg::{dot3, mv, tr, Mat3, Vec3};
use std::f64::consts::PI;

fn hip_joint(s: f64) -> usize {
    if s < 0. {
        69
    } else {
        83
    }
}

/// Shift every support by its own vector and spread the change over the swings.
/// `bow` sees the two shifts' swing, its frame, its part and the moved point.
fn restep(
    f: &Step,
    points: &mut [Vec3],
    shifts: &[Vec3],
    bow: impl Fn(usize, usize, f64, Vec3, [Vec3; 2]) -> Vec3,
) {
    for (stamp, shift) in f.stamps.iter().zip(shifts) {
        for p in &mut points[stamp.i..=stamp.j] {
            *p = add(*p, *shift);
        }
    }
    for (k, pair) in f.stamps.windows(2).enumerate() {
        let (i, j) = (pair[0].j, pair[1].i);
        let ends = [points[i], points[j]];
        for n in i + 1..j {
            let x = (n - i) as f64 / (j - i) as f64;
            let moved = mix3(shifts[k], shifts[k + 1], smoother(x, 0., 1.));
            points[n] = bow(k, n, x, add(points[n], moved), ends);
        }
    }
}

fn set_soles(f: &mut Step, points: &[Vec3], offsets: &[Vec3]) {
    for (ank, (p, o)) in f.foot.ank.iter_mut().zip(points.iter().zip(offsets)) {
        *ank = add(*p, *o);
    }
    for x in &mut f.release {
        *x = x.clamp(0., 1.);
    }
}

/// The outside foot brakes: aim it into the change of momentum and let the
/// other foot return behind it.
pub(super) fn relieve(a: &State, q: &Redirect, d: &Cut, f: &mut Step) {
    let axis = push(q, d);
    let main = f.s == d.land;
    let (mut points, offsets) = soles(a, &f.foot);
    let shifts: Vec<Vec3> = f
        .stamps
        .iter()
        .map(|p| {
            let amount = if main {
                let near = 1. - smoother((p.at + 0.072).abs(), 0.077, 0.302);
                let goal = (0.208 + 0.064 * d.sharp + (0.146 + 0.083 * d.sharp) * d.fast)
                    * (0.947 + 0.049 * q.drive)
                    * d.steer;
                (goal - dot3(sub(p.spot, a.path[p.mid]), axis)) * near * 0.89
            } else {
                (0.107 + 0.048 * d.sharp)
                    * (0.74 + 0.26 * d.fast)
                    * 0.721
                    * bell(p.at, 0.075, 0.251)
            };
            scale(axis, amount * p.power)
        })
        .collect();
    restep(f, &mut points, &shifts, |k, n, x, point, _| {
        if main || !(f.stamps[k].at < 0. && f.stamps[k + 1].at > 0.) {
            return point;
        }
        // Recover the back foot while the body turns over the other foot.
        let w = (PI * x).sin().powi(2);
        let demand = (0.069 + 0.157 * d.sharp + 0.059 * d.fast) * 0.687 * w;
        let post = (0.027 + 0.051 * d.sharp) * 0.57 * w;
        add(
            add(point, scale(axis, demand)),
            turned(&a.r[n], 0., 0., -post),
        )
    });
    set_soles(f, &points, &offsets);
}

/// The inside foot steps into the curve and the other one passes behind it.
pub(super) fn step_through(a: &State, q: &Redirect, d: &Cut, b: &Tuning, f: &mut Step) {
    let axis = push(q, d);
    let (side, fast) = (d.side, d.fast);
    let main = f.s == d.land;
    let (mut points, offsets) = soles(a, &f.foot);
    let shifts: Vec<Vec3> = f
        .stamps
        .iter()
        .map(|p| {
            let shift = if main && p.at.abs() < 0.24 {
                let ahead = (0.497 + 0.503 * fast) * (b.force_forward + 0.055 * d.sharp) * d.steer;
                let sideways = 0.067 + 0.055 * d.sharp;
                let lead = (0.061 + 0.127 * fast) * d.curve.abs().sin();
                let goal = add(
                    [-side * sideways, 0., ahead],
                    turned(&ry(a.h[p.mid]), 0., 0., lead),
                );
                let gate = 0.874 + 0.061 * fast;
                scale(sub(goal, sub(p.spot, a.path[p.mid])), gate)
            } else if !main && p.at.abs() < 0.484 {
                let goal = if p.at < 0. {
                    [-0.031 * side, 0., 0.058]
                } else {
                    add([-0.034 * side, 0., 0.], scale(axis, 0.073))
                };
                scale(goal, 0.8 + 0.2 * fast)
            } else {
                [0.; 3]
            };
            [shift[0], 0., shift[2]]
        })
        .collect();
    restep(f, &mut points, &shifts, |k, n, x, point, [start, end]| {
        if main || !(f.stamps[k].at < 0. && f.stamps[k + 1].at > 0.) {
            return point;
        }
        // A rounded inner arc, offset sideways for knee clearance.
        let arch = (PI * x).sin().powi(2);
        let reach = (length(sub(end, start)) * 0.196).clamp(0.083, 0.242);
        let route = mix3(start, end, ease(x, 0.106, 0.967));
        let mut via = add(
            add(route, scale(axis, reach * arch)),
            turned(&a.r[n], -side * 0.089 * arch, 0., 0.),
        );
        via[1] = point[1];
        mix3(point, via, b.outer_recovery * arch)
    });
    set_soles(f, &points, &offsets);
}

/// Bring a footprint back within reach of the hip over the whole support.
pub(super) fn settle_ankle(a: &State, d: &Cut, hip: &[Mat3], f: &mut Step) {
    let n = a.p.hz;
    let side = hip_joint(f.s);
    let longest = leg() * (0.5_f64 * 0.49).cos();
    let gap = |i: usize| {
        let mut root = add(a.root[i], mv(&hip[i], bone(side)));
        root[1] += 0.841 - 0.038 * d.fast - d.dip[i];
        sub(f.foot.ank[i], root)
    };
    let fixes: Vec<Vec3> = f
        .stamps
        .iter()
        .map(|p| {
            if p.power < 0.005 {
                return [0.; 3];
            }
            // One heel roll on each side of the stationary section.
            let first = p.i.saturating_sub((0.019 * n + 0.5) as usize);
            let last = (p.j + 1 + (0.026 * n + 0.5) as usize).min(a.n());
            let reach: Vec<(Vec3, f64)> = (first..last)
                .map(|i| {
                    let e = gap(i);
                    let cap = (longest * longest - e[1] * e[1]).max(0.041).sqrt();
                    ([e[0], 0., e[2]], cap)
                })
                .collect();
            let mut adjust = [0.; 3];
            for _ in 0..4 {
                let (mut most, mut at) = (f64::NEG_INFINITY, [0.; 3]);
                for (e, cap) in &reach {
                    let e = add(*e, adjust);
                    let over = length(e) - cap;
                    if over > most {
                        (most, at) = (over, e);
                    }
                }
                if most <= 0. {
                    break;
                }
                adjust = sub(adjust, scale(unit(at), most * 0.82));
            }
            let cap = 0.14 - 0.029 * d.sharp * f64::from(u8::from(f.s == d.land));
            let keep = (cap / length(adjust).max(0.00001)).min(1.);
            scale(adjust, keep * 0.923 * p.power)
        })
        .collect();
    let mut points = std::mem::take(&mut f.foot.ank);
    restep(f, &mut points, &fixes, |_, _, _, point, _| point);
    f.foot.ank = points;
}

/// Shorten the airborne leg smoothly and lift it in the middle of its swing.
pub(super) fn relieve_air(a: &State, d: &Cut, hip: &[Mat3], f: &mut Step) {
    let n = a.p.hz;
    let j = hip_joint(f.s);
    let (mut free, mut raise) = (vec![0.; a.n()], vec![0.; a.n()]);
    for pair in f.stamps.windows(2) {
        let (i, j) = (pair[0].j, pair[1].i);
        for k in i..=j {
            let x = (a.t[k] - a.t[i]) / (a.t[j] - a.t[i]).max(0.0001);
            free[k] = smoother(x, 0., 0.355) * (1. - smoother(x, 0.673, 1.));
            raise[k] = (PI * x).sin().powi(2);
        }
    }
    let foot = &mut f.foot;
    let speed = derivative(&foot.ank, &a.t);
    let delta: Vec<Vec3> = (0..a.n())
        .map(|i| sub(sub(foot.ank[i], a.root[i]), mv(&hip[i], bone(j))))
        .collect();
    let excess = a.col(|i| {
        let goal = 0.842 - 0.038 * d.fast - d.dip[i];
        let needed = (goal + 0.002 - delta[i][1]).max(0.);
        let radius = ((leg() - 0.023).powi(2) - needed * needed)
            .max(0.046)
            .sqrt();
        let radial = delta[i][0].hypot(delta[i][2]);
        0.019 * softplus((radial - radius + 0.023) / 0.019)
    });
    let wide = smooth(&excess, n * 0.037);
    let fade = smooth(&free, n * 0.018);
    let aim = a.col(|i| {
        let move_ = speed[i][0].hypot(speed[i][2]);
        0.021 * ease(move_, 1.056, 3.182) * d.active[i] * (1. - ease(foot.lift[i], 0.026, 0.162))
    });
    let amount = smooth(&aim, n * 0.038);
    for i in 0..a.n() {
        let short = (wide[i] + 0.16 * excess[i]).min(0.174) * 0.662;
        let fade = fade[i] * (1. - 0.98 * smoother(foot.lock[i], 0.62, 1.));
        let back = unit([delta[i][0], 0., delta[i][2]]);
        foot.ank[i] = sub(foot.ank[i], scale(back, short * d.active[i] * fade));
        let up = amount[i] * raise[i];
        foot.ank[i][1] += up;
        foot.lift[i] += up;
    }
}

/// Clear the supporting leg once per swing, without instantaneous kicks.
pub(super) fn line_of_support(a: &State, d: &Cut, b: &Tuning, feet: &mut [Step; 2]) {
    let response = a.col(|i| {
        let delta = mv(&tr(&a.r[i]), sub(feet[1].foot.ank[i], feet[0].foot.ank[i]));
        let gap = 0.147 - 0.175 * smoother(delta[2].abs(), 0.12, 0.392) - delta[0];
        let danger = 1. - smoother(delta[1].abs(), 0.142, 0.364);
        (0.024 * softplus(gap / 0.024)).min(0.29) * d.active[i] * danger
    });
    for f in feet.iter_mut() {
        let mut corr = vec![0.; a.n()];
        for pair in f.stamps.windows(2) {
            let (i, j) = (pair[0].j, pair[1].i);
            if j <= i + 1 {
                continue;
            }
            let part = |k: usize| (k - i) as f64 / (j - i) as f64;
            let arch = |k: usize| (PI * part(k)).sin().powi(2);
            let (mut most, mut at) = (f64::NEG_INFINITY, 0.);
            for k in i..=j {
                let high = response[k] * arch(k).powf(0.31);
                if high > most {
                    (most, at) = (high, part(k));
                }
            }
            if most < 0.002 {
                continue;
            }
            let peaked: Col = (i..=j).map(|k| arch(k) * bell(part(k), at, 0.28)).collect();
            let gain = (most + 0.017) / peaked.iter().copied().fold(0.67, f64::max);
            for (c, p) in corr[i..=j].iter_mut().zip(peaked) {
                *c = gain * p;
            }
        }
        for (i, c) in corr.into_iter().enumerate() {
            let x = turned(&a.r[i], c * b.sweep * f.s, 0., 0.);
            f.foot.ank[i] = add(f.foot.ank[i], x);
        }
    }
    clear_swing(a, d, feet);
}
