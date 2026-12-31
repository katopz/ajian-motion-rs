//! scipy-flavored scalar helpers used across the engine: np.interp-based
//! delay, np.gradient diff, the ndtr phase, scipy expit, and numpy
//! logaddexp re-exports (the latter live in `linalg`).

use crate::linalg::{gradient_axis0, interp_int_knots};

/// `motor.delay`: np.interp(arange(len(x)) - s*30, arange(len(x)), x).
pub fn delay(x: &[f64], s: f64) -> Vec<f64> {
    (0..x.len())
        .map(|i| interp_int_knots(i as f64 - s * 30.0, x))
        .collect()
}

/// `motor.diff`: np.gradient(e, axis=0) * 30 (edge_order 1).
pub fn diff(e: &[f64]) -> Vec<f64> {
    gradient_axis0(&e.iter().map(|x| vec![*x]).collect::<Vec<_>>())
        .into_iter()
        .map(|r| r[0] * 30.0)
        .collect()
}

/// scipy.special.expit.
pub fn expit(x: f64) -> f64 {
    crate::linalg::expit(x)
}

/// numpy logaddexp re-export.
pub fn logaddexp(a: f64, b: f64) -> f64 {
    crate::linalg::logaddexp(a, b)
}
