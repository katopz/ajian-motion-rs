//! Pelvis, trunk and feet under the load, from the hands backwards.
use super::{
    field::{gait_support, lift_motion, GaitSupport},
    wrap, Carry, Passage,
};
use crate::linalg::{mul_mat, mv, tr, Mat3, Vec3};
use crate::stride::{
    action::{combine_rot, legs_from_anchors, spine},
    skill_low::rocker,
    state::Col,
    vectors::*,
};
use std::f64::consts::PI;

fn squared_sine(x: f64) -> f64 {
    let s = (x * PI).sin();
    s * s
}

/// One lift, or the same law backwards for a set-down. Steps the feet too.
fn passage(a: &mut Carry, put: bool) -> Passage {
    let n = a.n();
    let idx = if put { n - 1 } else { 0 };
    let sign = if put { -1. } else { 1. };
    let (c, y) = if put { (a.u, a.goal) } else { (a.c, a.lift) };
    let effort = a.p.load * if put { 0.686 } else { 1. };
    let low = 1. - ease(y, 0.251, 0.751);
    let high = ease(y, 0.893, 1.29);
    let u = a.col(|i| {
        let u = (a.t[i] - c) * sign * a.fast;
        // Slower near the surface before the release, and a faster rise.
        u * if put {
            0.918 + 0.197 * smoother(u, -0.42, 0.319)
        } else {
            1.
        }
    });
    let f = lift_motion(&u, y, effort);
    let face = a.h[idx];
    let ori = ry(face);
    let inverse = tr(&ori);
    let mut hand_base =
        0.44 + 0.067 * ease(y, 0.55, 0.93) + 0.047 * high - 0.03 * low * (1. - effort);
    hand_base += 0.24 * (a.p.depth - 0.272) + 0.007 * low;
    let foot0 = scale(add(a.feet[0].ank[idx], a.feet[1].ank[idx]), 0.5);
    let fz = mv(&inverse, sub(foot0, a.root[idx]))[2];
    let forward = (fz + 0.034).clamp(-0.068, 0.044);
    let anchor = add(
        [foot0[0], 0., foot0[2]],
        mv(&ori, [0., y, hand_base + 0.052 - forward]),
    );
    // A change of support begins before the hands leave the carrying pose.
    let travels = a.p.travel != 0. || a.p.turn != 0.;
    let lead = a.left * if put && a.p.turn != 0. { -1. } else { 1. };
    let body_shift = 0.318 * (1. - low) + 0.131 * low;
    let max_lean = 1.532 - 0.258 * effort;
    let mut out = Passage {
        put,
        face,
        ori,
        anchor,
        height: y,
        active: Col::with_capacity(n),
        low,
        high,
        root: Vec::with_capacity(n),
        bend: Col::with_capacity(n),
        az: Col::with_capacity(n),
        yaw: Col::with_capacity(n),
        side: Col::with_capacity(n),
        u,
        f,
    };
    for i in 0..n {
        let (u, f) = (out.u[i], out.f.at[i]);
        let incycle = lin(u, -0.887, -0.315 + 0.038 * low);
        let outcycle = if travels {
            lin(u, 0.452 + 0.146 * low, 0.846 + 0.137 * low)
        } else {
            lin(u, 0.541 + 0.11 * low, 0.989 + 0.109 * low)
        };
        let active = smoother(u, -0.811, -0.397) * (1. - smoother(u, 0.823, 1.358));
        let plant = smoother(incycle, 0., 1.) * (1. - smoother(outcycle, 0., 1.));
        let (under, back) = (squared_sine(incycle), squared_sine(outcycle));
        let kick = under + back;
        for (s, b) in [-1., 1.].into_iter().zip(&mut a.feet) {
            let yaw = b.yaw[i];
            let (q, o) = rocker(b.p[i], b.toe[i]);
            let mut toe = sub(b.ank[i], [o * yaw.sin(), q, o * yaw.cos()]);
            let mut turn = s * (0.042 + low * 0.13) * plant;
            let mut pitch = 0.;
            if lead == s {
                let step = body_shift - if put { 0.008 } else { 0.032 };
                toe = add(
                    toe,
                    mv(
                        &ori,
                        [
                            s * (0.016 * plant + 0.032 * kick + 0.079 * low * plant),
                            kick * (0.039 + 0.021 * (1. - low)),
                            step * plant,
                        ],
                    ),
                );
                pitch += 0.223 * kick * ((incycle * 2. * PI).sin() + (outcycle * 2. * PI).sin());
                pitch += 0.164 * low * ease(f.lower, 0.236, 0.438) * plant;
            } else {
                turn *= 0.18;
                pitch += (0.462 * low + 0.136 * (1. - low)) * ease(f.lower, 0.075, 0.441) * active;
            }
            let yaw = yaw + turn;
            b.p[i] += pitch;
            b.toe[i] += pitch * 0.31;
            let (y0, rr) = rocker(b.p[i], b.toe[i]);
            b.ank[i] = add(toe, [rr * yaw.sin(), y0, rr * yaw.cos()]);
            b.yaw[i] = yaw;
            b.pole[i] +=
                s * active * (0.163 + 0.212 * low + 0.224 * low * ease(f.lower, 0.16, 0.334));
        }
        let depth = limit(f.trail - out.f.touch.trail, -0.19, 0.19, 0.0042);
        let distance = out.f.touch.distance.clamp(0.352, 0.512) - depth;
        let desired = sub(anchor, mv(&ori, [0., 0., distance]));
        let offset = mv(&inverse, sub(desired, a.root[i]));
        let pin = -lead * (under * 0.056 + back * 0.058)
            + lead * (plant * 0.021 + 0.008 * effort * active);
        let az = lead * (-0.061 + 0.008 * low) * plant;
        let toward = active * (0.64 + 0.36 * plant);
        let mut root = mv(
            &ori,
            [pin, 0., offset[2] * toward + 0.019 * (1. - low) * plant],
        );
        // Bend the legs as the hands descend, and let the pelvis keep
        // settling after the first contact.
        let drop = limit(f.lower, 0., 0.458, 0.008);
        let bend = limit(f.lean, -0.268, max_lean, 0.071);
        let delta = limit(f.lean - bend, 0., 0.233, 0.062);
        let flex = drop + 0.162 * delta + 0.009 * low * ease(f.lower, 0.06, 0.23);
        root[1] -= flex * active;
        out.active.push(active);
        out.root.push(root);
        out.bend.push(bend);
        out.az.push(az);
        out.yaw.push(-az * 0.325);
        out.side.push(0.035 * pin / 0.058);
    }
    out
}

fn azimuth(v: Vec3) -> f64 {
    (-v[2]).atan2(v[0])
}

pub(super) fn supports(a: &mut Carry) {
    let mut stations = vec![];
    if a.pick {
        stations.push(passage(a, false));
    }
    if a.put() {
        stations.push(passage(a, true));
    }
    let e = a.p.load;
    let give = if a.give() { 1. } else { 0. };
    // The weight leaves the arms first and then the hips.
    a.weight = a.col(|i| {
        let take = smoother(a.taken(i), -0.085, 0.416);
        take * (1. - smoother(a.released(i), -0.042, 0.285))
    });
    a.press = a.col(|i| {
        smoother(a.taken(i), -0.193, -0.001) * (1. - smoother(a.released(i), -0.004, 0.195))
    });
    a.offer = a.col(|i| {
        let u = a.released(i);
        smoother(u, -0.789, -0.032) * (1. - smoother(u, 0., 0.572)) * give
    });
    a.bob = a.col(|i| (3.258 * a.t[i] + 0.314 * a.p.seed as f64).sin() * a.p.life);
    let step = if a.p.travel != 0. {
        gait_support(&a.before, &a.h, &a.feet, &a.weight, e, a.hz)
    } else {
        vec![GaitSupport::default(); a.n()]
    };
    let mut posed = a.pre.clone();
    for i in 0..a.n() {
        let (h, reference) = (a.h[i], &a.pre[i]);
        let (load, offer, bob) = (a.weight[i], a.offer[i], a.bob[i]);
        let cost = (0.006 + 0.005 * e) * load;
        let payoff = offer * (0.37 + 0.63 * e);
        let mut q = add(
            a.root[i],
            mv(
                &ry(h),
                [
                    0.0033 * bob * load,
                    -cost + 0.003 * bob * load - 0.05 * payoff,
                    -0.013 * e * load + 0.082 * payoff,
                ],
            ),
        );
        // Keep the walk or the turn but limit the counter-swing: a carried
        // load is not fixed to the ribcage.
        let front = mv(&reference[1], EX);
        let across = mv(&reference[3], EX);
        let spin = wrap(azimuth(across) - h);
        let pre = (-mv(&reference[3], EZ)[1]).clamp(-1., 1.).asin();
        let mut lean = load * (0.824 * a.settle.carry_tilt + 0.019 + 0.48 * pre + 0.006 * bob)
            + offer * (0.206 + 0.068 * e);
        let mut hip_roll = front[1].clamp(-1., 1.).asin();
        let mut chest_roll = across[1].clamp(-1., 1.).asin();
        let mut yaw0 = wrap(azimuth(front) - h);
        let mut twist = spin * (1. - 0.32 * load);
        let mut side = -0.43 * chest_roll - 0.19 * hip_roll;
        let step = step[i];
        q[1] += step.w * limit(step.height - q[1], -0.055, 0.011, 0.006) * 0.762;
        lean += step.w * (step.tip - 0.032 - lean) * 0.843;
        chest_roll += step.w * (step.roll - 0.44 * chest_roll) * 0.738;
        side += step.w * (step.sway - 0.51 * side) * 0.597;
        yaw0 += step.w * (twist - yaw0) * 0.278;
        let mut adjacent = (load + offer).min(1.);
        let (mut high, mut low) = (0., 0.);
        for b in &stations {
            let w = b.active[i];
            q = add(q, b.root[i]);
            lean = mix(lean, b.bend[i], w);
            twist = mix(twist, b.yaw[i], w);
            yaw0 = mix(yaw0, b.az[i], w);
            side = mix(side, 0.031 * b.side[i], w);
            hip_roll = mix(hip_roll, -0.038 * b.side[i], w);
            chest_roll = mix(chest_roll, -0.069 * b.side[i], w);
            high += b.high * w;
            low += b.low * w;
            adjacent += (1. - adjacent) * w;
        }
        // Recover the gross spine direction from pitch even in a deep squat.
        let hip = limit(0.86 * lean - 0.085, -0.285, 1.273, 0.015);
        let mut r = spine(
            h,
            lean,
            hip,
            yaw0,
            twist,
            hip_roll,
            chest_roll,
            side,
            0.,
            0.,
            0.,
            0.149 * lean,
        );
        r[2] = mul_mat(
            &ry(h + 0.52 * yaw0 + 0.48 * twist),
            &xyz(
                lean + (lean - hip) * 0.57 - 0.081,
                0.,
                -side - 0.5 * hip_roll,
            ),
        );
        r[3] = mul_mat(
            &ry(h + twist),
            &xyz(
                lean + 0.045 + 0.093 * ease(lean, 0.11, 1.06),
                0.,
                chest_roll,
            ),
        );
        for (j, s) in [(6, -1.), (32, 1.)] {
            r[j] = mul_mat(
                &r[3],
                &xyz(
                    0.,
                    -s * (0.214 + 0.119 * offer + 0.083 * high),
                    s * (0.183 * high - 0.041 * low + 0.052 * e * a.press[i]),
                ),
            );
        }
        posed[i] = r;
        a.root[i] = q;
        a.adjacent.push(adjacent);
        a.spin.push(twist);
    }
    for j in [1, 2, 3, 6, 32] {
        let track = |r: &World| r.iter().map(|row| row[j]).collect::<Vec<Mat3>>();
        let joint = combine_rot(&track(&a.pre), &track(&posed), &a.adjacent);
        for (row, m) in a.r.iter_mut().zip(joint) {
            row[j] = m;
        }
    }
    legs_from_anchors(&mut a.root, &mut a.r, &a.feet, a.hz, 0.163, 0.079, None);
    a.stations = stations;
}
