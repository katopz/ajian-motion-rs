//! Share a change of distance between stride length and cadence. Flights,
//! contacts with the obstacles and landings keep their timing.
use super::{line::Course, reach::Fit, tape};
use crate::{
    format::AjianError,
    linalg::np_round,
    scipy_interp::cubic_spline_not_a_knot,
    stride::{refuse, signal::interp, state::Col, vectors::*},
};

const RHYTHM: f64 = 0.764;

pub(super) fn retime(rows: Vec<Col>, a: &mut Course, fits: &[Fit]) -> Result<Vec<Col>, AjianError> {
    let n = rows.len();
    let mut extra = vec![0.; n];
    let mut bias = 0;
    // All intervals are on the clock before this edit.
    let runs: Vec<_> = (0..fits.len()).map(|k| a.run(k)).collect();
    for (k, (fit, (on, off))) in fits.iter().zip(runs).enumerate() {
        const RAMP: f64 = 0.273;
        let tight = fit.tight;
        let next = &mut a.packets[k + 1];
        let quiet = if next.sheltered() { 0.361 } else { 0.17 };
        let quiet = (quiet - 0.097 * tight).max(0.067);
        let start = on + 0.101 - 0.056 * tight;
        let act: Col =
            a.t.windows(2)
                .map(|t| {
                    let age = (t[0] + t[1]) * 0.5;
                    smoother(age, start, start + RAMP)
                        * (1. - smoother(age, off - quiet - RAMP, off - quiet + 0.014))
                })
                .collect();
        let total: f64 = act.iter().sum();
        if total <= 1. {
            return refuse("The run is too short to change its cadence");
        }
        let change = (RHYTHM * fit.scale).clamp(-0.086 - 0.051 * tight, 0.085 + 0.028 * tight);
        let least = -((0.096 + 0.052 * tight) * total).trunc();
        let most = ((0.096 + 0.026 * tight) * total).trunc();
        let frames = (total * change).round_ties_even().clamp(least, most);
        let mut sum = 0.;
        for (x, w) in extra[1..].iter_mut().zip(act) {
            sum += w;
            *x += sum * frames / total;
        }
        bias += frames as isize;
        next.start += bias;
        next.stop += bias;
    }
    if extra.iter().all(|x| *x == 0.) {
        return Ok(rows);
    }
    let time: Col = (0..n).map(|i| i as f64).collect();
    let grid: Col = time.iter().zip(&extra).map(|(t, x)| t + x).collect();
    if grid.windows(2).any(|g| g[1] - g[0] <= 0.844) {
        return refuse("The run is too short to change its cadence");
    }
    let goal: Col = (0..n as isize + bias).map(|i| i as f64).collect();
    let back = cubic_spline_not_a_knot(&grid, &time);
    let at: Col = goal.iter().map(|t| back.eval(*t)).collect();
    let mut out = tape::sample(&rows, &at);
    for (row, t) in out.iter_mut().zip(&at) {
        let i = t.round_ties_even();
        if (i - t).abs() < 1e-7 {
            row.clone_from(&rows[i as usize]);
        }
    }
    for (_, t) in &mut a.events {
        *t = np_round(interp(*t * a.hz, &time, &grid) / a.hz, 5);
    }
    for seam in &mut a.seams {
        seam.joint = grid[seam.joint].round_ties_even() as usize;
    }
    a.t = goal.iter().map(|t| t / a.hz).collect();
    tape::steady(&mut out);
    Ok(out)
}
