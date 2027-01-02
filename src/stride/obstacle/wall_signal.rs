//! Fitted basis functions for the transition out of back support. The inputs
//! are the wall stance and whether a foot rests on the wall.
use crate::{scipy_interp::Pchip, stride};
use stride::{
    signal::{interp, sample},
    state::Col,
    vectors::smooth,
    weights::group,
};

const KNOTS: usize = 12;
/// The columns of the table that the controller reads, by position.
const TRAVEL: usize = 0;

/// One curve per channel over the phase of the weight transfer.
pub(super) struct Release {
    pub travel: Col,
    pub hip_tilt: Col,
    pub spine: Col,
    pub chest: Col,
    pub base_x: Col,
    pub height: Col,
    pub arm: Col,
    pub prep_height: Col,
}

fn grid(lo: f64, hi: f64, n: usize) -> Col {
    (0..n)
        .map(|i| lo + i as f64 * (hi - lo) / (n - 1) as f64)
        .collect()
}

/// `lookup`: the channels at one phase, from Gaussian weights that sum to one.
fn profile(phase: f64, horizon: &[f64]) -> Col {
    let ph = phase.clamp(horizon[0], horizon[KNOTS - 1]);
    let raw: Col = horizon
        .iter()
        .map(|h| (-0.5 * ((ph - h) / 0.162).powi(2)).exp())
        .collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|v| v / total).collect()
}

pub(super) fn decode(phase: &[f64], depth: f64, raised: bool) -> Release {
    let z = ((depth - 0.155) / 0.087).clamp(-0.98, 1.43);
    let s = f64::from(raised) - 0.375;
    let conditions = [1., s, z, s * z, z * z - 0.35];
    let beta = group("wall_release").arr("beta");
    let value = |w: usize, h: usize| -> f64 {
        (0..5)
            .map(|c| conditions[c] * beta.data[(c * KNOTS + w) * KNOTS + h])
            .sum()
    };
    let horizon = grid(-1.22, 1.09, KNOTS);
    let table = grid(-1.28, 1.14, 121);
    let basis: Vec<Col> = table.iter().map(|&x| profile(x, &horizon)).collect();
    let curve = |h: usize| {
        let knots: Col = (0..KNOTS).map(|w| value(w, h)).collect();
        let mut y: Col = basis
            .iter()
            .map(|row| row.iter().zip(&knots).map(|(a, b)| a * b).sum())
            .collect();
        if h == TRAVEL {
            // Weight never returns to the wall.
            y = smooth(&running_max(&y), 2.3);
            let (a, b) = (interp(-0.84, &table, &y), interp(0.66, &table, &y));
            for v in &mut y {
                *v = ((*v - a) / (b - a).max(0.036)).clamp(0., 1.);
            }
        }
        let fit = Pchip::new(&table, &y);
        phase
            .iter()
            .map(|p| fit.eval(p.clamp(table[0], table[120])))
            .collect::<Col>()
    };
    Release {
        travel: curve(TRAVEL),
        hip_tilt: curve(1),
        spine: curve(2),
        chest: curve(3),
        base_x: curve(6),
        height: curve(9),
        arm: curve(10),
        prep_height: curve(11),
    }
}

/// `np.maximum.accumulate`.
pub(super) fn running_max(x: &[f64]) -> Col {
    x.iter()
        .scan(f64::NEG_INFINITY, |top, v| {
            *top = top.max(*v);
            Some(*top)
        })
        .collect()
}

/// A curve read at other times of the same clock.
pub(super) fn shifted(t: &[f64], x: &[f64], by: f64) -> Col {
    sample(t, x, &t.iter().map(|t| t + by).collect::<Col>())
}
