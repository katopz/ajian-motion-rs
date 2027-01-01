//! Raise the sole during the transfer between two settled contacts.
use super::super::signal::gradient;
use super::*;
use crate::{scipy_interp::Pchip, scipy_ndimage::gaussian_filter1d_reflect};

fn profile(d: f64, v0: f64, v1: f64) -> Pchip {
    let prediction = placement(d, v0, v1);
    let mut curve = [0.; 9];
    // The model includes both contacts. Force their clearance to ground level.
    for (y, &value) in curve[1..8].iter_mut().zip(&prediction[2..9]) {
        *y = value.max(0.);
    }
    let phase: [f64; 9] = std::array::from_fn(|i| i as f64 / 8.);
    Pchip::new(&phase, &curve)
}

pub(super) fn fit_ground(rows: &mut [Col], a: &Rail, amount: f64) -> Result<(), AjianError> {
    let hz = a.plan.p.hz;
    let t: Col = a.plan.t.iter().map(|s| s - a.landing).collect();
    let (p, mut r) = fk(rows);
    let mut velocity = None;
    for j in [71, 85] {
        let (windows, height) = contact(&p, &r, j, &t, hz, -a.drop);
        let mut delta = vec![[0_f64; 3]; t.len()];
        for pair in windows.windows(2) {
            let (start, i) = pair[0];
            let n = pair[1].0;
            let duration = t[n] - t[i];
            if t[start] < -0.048 || t[i] > 0.689 || t[i] < 0.074 || duration < 0.136 {
                continue;
            }
            let mut step = sub(p[n][j], p[i][j]);
            step[1] = 0.;
            let d = length(step);
            if d < 0.436 {
                continue;
            }
            let f = unit(step);
            let [vx, vz] = velocity.get_or_insert_with(|| {
                [0, 2].map(|axis| {
                    let x: Col = rows.iter().map(|row| row[axis]).collect();
                    gradient(&smooth(&x, 0.044 * hz), &t)
                })
            });
            let speed: Col = vx
                .iter()
                .zip(vz.iter())
                .map(|(x, z)| x * f[0] + z * f[2])
                .collect();
            let curve = profile(
                d,
                interp(t[i] - 0.018, &t, &speed),
                interp(t[n] + 0.042, &t, &speed),
            );
            let phase = |k: usize| (t[k] - t[i]) / duration;
            let required: Col = height
                .iter()
                .enumerate()
                .map(|(k, y)| curve.eval(phase(k).clamp(0., 1.)) + 0.003 - y)
                .collect();
            // Suppress a second pulse due to sole pitch while retaining short impacts.
            let positive: Col = required.iter().map(|y| y.max(0.)).collect();
            let impact = gaussian_filter1d_reflect(&positive, hz * 0.032);
            let peak = envelope(&required, hz * 0.029, 0.0024);
            for k in i + 1..n {
                let u = phase(k);
                let free = smoother(u, 0., 0.221) * (1. - smoother(u, 0.76, 1.));
                let rise = (0.78 * impact[k] + 0.22 * peak[k]).clamp(0., 0.074);
                delta[k][1] = delta[k][1].max(amount * free * rise);
            }
        }
        if delta.iter().any(|v| v[1] >= 0.0011) {
            rephase(rows, &p, &mut r, j, &delta, |i| delta[i][1] > 0.000001)?;
        }
    }
    Ok(())
}

#[test]
fn replant_profile_matches_slowing_transfer() {
    // move_after13.placement + profile, sampled between the learned knots.
    let curve = profile(1.25, 2.82, 1.32);
    for (u, expected) in [
        (0., 0.),
        (0.19, 0.03493479368930906),
        (0.56, 0.03939462701697028),
        (0.88, 0.012175469568181788),
        (1., 0.),
    ] {
        assert!((curve.eval(u) - expected).abs() < 1e-11);
    }
}
