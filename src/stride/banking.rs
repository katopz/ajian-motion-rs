//! `movement/stride/banking.py`: the lean of a runner on a curved path.

use super::kernels::combine;
use super::phase::peak;
use super::signal::gradient;
use super::state::{Col, State};
use super::vectors::{ease, limit, mix, ry, smooth, smooth_rows, turned};
use super::weights::group;
use crate::linalg::Vec3;

/// Both acceleration and signed curvature, capped so that a sharp corner at
/// sprint speed does not extrapolate.
fn describe(a: &State) -> Vec<Col> {
    let theta = smooth(&a.h, 0.076 / (a.t[1] - a.t[0]));
    let past = a.shift(&theta, -0.355);
    let next = a.shift(&theta, 0.34);
    let rate = gradient(&theta, &a.t);
    (0..a.n())
        .map(|i| {
            let (history, preview) = (theta[i] - past[i], next[i] - theta[i]);
            let line = rate[i] * a.v[i];
            let q = ((a.v[i] - 2.43) * 0.85).tanh();
            vec![
                line * 0.22,
                rate[i] * 0.4,
                history,
                preview,
                (line * 0.28).tanh(),
                (rate[i] * 0.55).tanh(),
                q * history,
                q * preview,
            ]
        })
        .collect()
}

pub fn response(a: &mut State) {
    let coeff = group("corner").vec("coeff");
    let targets: Vec<Col> = describe(a).iter().map(|x| combine(x, coeff)).collect();
    let targets = smooth_rows(&targets, 0.067 * a.p.hz);
    let sight = a.shift(&a.h, 0.215);
    let soft = |x: f64, cap: f64| (x / cap).tanh() * cap;
    let load = a.col(|i| a.runs[i] * ease(a.v[i], 1.35, 2.34));
    // The small tilt acts over the whole step, the air phase included.
    a.outside = Some(a.col(|i| load[i] * soft(targets[i][0], 0.124)));
    for i in 0..a.n() {
        let [_, lean, roll, gaze] = [0, 1, 2, 3].map(|c| targets[i][c]);
        let w = load[i];
        let demand = 0.61 * soft(lean, 0.223) + 0.39 * a.extra_side[i];
        let side = mix(a.extra_side[i], demand, w);
        a.extra_side[i] = side;
        a.extra_roll[i] = mix(a.extra_roll[i], -0.50 * side, w);
        a.tilt_corr[i] = mix(a.tilt_corr[i], 0.47 * soft(roll, 0.212) - 0.57 * side, w);
        let look = 0.25 * gaze + 0.46 * (sight[i] - a.h[i]) + 0.29 * a.gaze_lead[i];
        a.gaze_lead[i] = mix(a.gaze_lead[i], soft(look, 0.604), w);
    }
    bank_balance(a);
}

/// Offset of each planted foot from the path, away from the inside.
pub fn modify_support(a: &State, origin: &[f64], contact: &[f64]) -> Vec<Vec3> {
    let load = a.col(|i| origin[i] + contact[i]);
    let h0 = a.at(&a.h, &load);
    let x = a.at(a.outside.as_ref().expect("a banked run"), &load);
    (0..a.n())
        .map(|i| turned(&ry(h0[i]), -x[i], 0.0, 0.0))
        .collect()
}

/// Balance against the path's own angular acceleration.
fn bank_balance(a: &mut State) {
    let w = a.col(|i| a.runs[i] * ease(a.v[i], 1.45, 2.23) * a.p.bank);
    if peak(&w) < 0.01 {
        return;
    }
    let rate = gradient(&smooth(&a.h, 0.128 * a.p.hz), &a.t);
    let soon = a.shift(&rate, 0.12);
    let (past, next) = (a.shift(&a.h, -0.19), a.shift(&a.h, 0.19));
    let beta = group("bank").vec("beta");
    let rows: Vec<Col> = (0..a.n())
        .map(|i| {
            let v = a.v[i];
            let incoming = (a.h[i] - past[i]) / 0.19;
            let outgoing = (next[i] - a.h[i]) / 0.19;
            // Smoothed across stance and read a fraction of a step ahead, so
            // a reversal never flips the bank in one frame.
            let steer = 0.82 * rate[i] + 0.18 * soon[i];
            let theta = limit((v * steer).atan2(9.81), -0.509, 0.509, 0.062);
            let x = [
                theta,
                theta * (v.clamp(0.75, 5.2) - 3.23) * 0.57,
                theta * (steer.abs() - 1.0),
                (outgoing - incoming) * 0.18,
            ];
            combine(&x, beta)
        })
        .collect();
    let pred = smooth_rows(&rows, 0.068 * a.p.hz);
    let mut outside = a.outside.take().expect("set by response");
    for i in 0..a.n() {
        let [lean, overall, leg, waist, roll] = [0, 1, 2, 3, 4].map(|c| pred[i][c]);
        let w = w[i];
        // The foot line holds a planted and a flexed leg: move the load,
        // prescribe no shoe rotation.
        let step = limit(leg.sin() * 0.635, -0.301, 0.301, 0.023);
        outside[i] = mix(outside[i], step, 0.84 * w);
        a.extra_side[i] = mix(a.extra_side[i], lean, 0.917 * w);
        a.extra_roll[i] = mix(a.extra_roll[i], waist, 0.855 * w);
        a.tilt_corr[i] = mix(a.tilt_corr[i], roll, 0.78 * w);
        a.eyes[i] += 0.014 * overall.abs() * w;
    }
    a.outside = Some(outside);
    a.applied_bank = Some(a.col(|i| w[i] * pred[i][1]));
    a.arm_bank = Some(a.col(|i| 0.655 * w[i] * pred[i][0]));
}
