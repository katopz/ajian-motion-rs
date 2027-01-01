//! `movement/stride/steering.py`: the body leads the path into a turn.

use super::kernels::combine;
use super::phase::{peak, span};
use super::signal::gradient;
use super::state::{Col, State};
use super::vectors::{ease, smooth_rows};
use super::weights::group;

pub fn learned_turn(a: &mut State) {
    let g = group("steer");
    let (h, v, r) = (a.h.clone(), a.v.clone(), a.runs.clone());
    let ahead: Vec<Col> = g.vec("delays").iter().map(|k| a.shift(&h, *k)).collect();
    let acc: Col = gradient(&h, &a.t)
        .iter()
        .zip(&v)
        .map(|(d, v)| d * v)
        .collect();
    let rows: Vec<Col> = (0..a.n())
        .map(|i| {
            let fast = ((v[i] - 1.43) / 1.95).clamp(-0.5, 1.6);
            let lead = ahead.iter().map(|x| x[i] - h[i]);
            let x: Col = lead
                .clone()
                .chain(lead.map(|x| x * fast))
                .chain([acc[i]])
                .collect();
            combine(&x, g.vec("coeff"))
        })
        .collect();
    let result = smooth_rows(&rows, 0.061 * a.p.hz);
    let soft = |x: f64, cap: f64| (x / cap).tanh() * cap;
    let near = a.shift(&h, 0.083);
    let far = a.shift(&h, 0.237);
    for i in 0..a.n() {
        let [hip, chest, eye, lean] = [0, 1, 2, 3].map(|c| result[i][c]);
        // Less extrapolation on sharp bends and at a standstill.
        let load = ease(v[i], 0.10, 0.72);
        a.extra_yaw[i] = load * soft(0.58 * hip, 0.128);
        a.pose_lead[i] = load
            * soft(
                (0.83 - 0.26 * r[i]) * chest + (0.17 + 0.26 * r[i]) * (near[i] - h[i]),
                0.249,
            );
        a.gaze_lead[i] = soft(0.81 * eye + 0.19 * (far[i] - h[i]), 0.627);
        let bank = load * soft(0.79 * lean + 0.21 * acc[i] * 0.062, 0.258);
        a.extra_side[i] = bank;
        a.extra_roll[i] = -0.52 * bank;
        a.tilt_corr[i] = -0.85 * bank;
        a.extra_lean[i] = (a.propel[i] * 0.43).tanh() * 0.023;
    }
    a.arms_turn = Some(a.col(|i| a.pose_lead[i] * 0.67 + a.extra_yaw[i] * 0.13));
    if a.p.kinetic() && peak(&r) > 0.001 && span(&h) > 0.001 {
        super::banking::response(a);
    }
}
