//! `support_band.py`: how far the pelvis must sink so that both planted ankles
//! stay in reach. Near a straight knee the switch from one leg to the other is
//! spread out, which keeps the knee angle from snapping.
use crate::stride::{
    signal::maximum_filter,
    vectors::{smooth, smoother, RAD},
};

/// One hip over its ankle.
pub struct Leg {
    pub height: Vec<f64>,
    /// Squared horizontal distance.
    pub flat: Vec<f64>,
    pub thigh: f64,
    pub shin: f64,
    /// How far this hip was moved by the current edit.
    pub moved: Vec<f64>,
}

impl Leg {
    fn knee(&self, i: usize, drop: f64, cap: f64) -> f64 {
        let (a, b) = (self.thigh, self.shin);
        let h = self.height[i] - drop;
        ((h * h + self.flat[i] - a * a - b * b) / (2. * a * b))
            .clamp(-cap, cap)
            .acos()
    }
}

fn second_difference(x: &[f64]) -> Vec<f64> {
    x.windows(3)
        .map(|w| (w[2] - w[1]) - (w[1] - w[0]))
        .collect()
}

/// The larger of both knees' angular accelerations.
fn curvature(legs: &[Leg; 2], drop: &[f64]) -> Vec<f64> {
    let mut out = vec![0f64; drop.len()];
    for leg in legs {
        let angle: Vec<f64> = (0..drop.len()).map(|i| leg.knee(i, drop[i], 1.)).collect();
        for (o, x) in out[1..].iter_mut().zip(second_difference(&angle)) {
            *o = o.max(x.abs());
        }
    }
    out
}

/// Solves a symmetric positive system with two lower diagonals (`dpbsv`).
fn solve_banded(d0: &[f64], d1: &[f64], d2: &[f64], mut x: Vec<f64>) -> Vec<f64> {
    let n = d0.len();
    let (mut l0, mut l1, mut l2) = (vec![0.; n], vec![0.; n], vec![0.; n]);
    for i in 0..n {
        if i > 1 {
            l2[i] = d2[i - 2] / l0[i - 2];
        }
        if i > 0 {
            l1[i] = (d1[i - 1] - l2[i] * if i > 1 { l1[i - 1] } else { 0. }) / l0[i - 1];
        }
        l0[i] = (d0[i] - l1[i] * l1[i] - l2[i] * l2[i]).sqrt();
    }
    for i in 0..n {
        if i > 0 {
            x[i] -= l1[i] * x[i - 1];
        }
        if i > 1 {
            x[i] -= l2[i] * x[i - 2];
        }
        x[i] /= l0[i];
    }
    for i in (0..n).rev() {
        if i + 1 < n {
            x[i] -= l1[i + 1] * x[i + 1];
        }
        if i + 2 < n {
            x[i] -= l2[i + 2] * x[i + 2];
        }
        x[i] /= l0[i];
    }
    x
}

/// `_energy`: a few Gauss-Newton steps on the knee curvature, sinking only.
fn relax(legs: &[Leg; 2], hard: &[f64]) -> Vec<f64> {
    const RATE: f64 = 0.116;
    let n = hard.len();
    let stiff = {
        let x = 0.039 / RATE;
        x * x
    };
    let mut shift = vec![0.; n];
    for _ in 0..4 {
        let (mut d0, mut d1, mut d2) = (vec![1.; n], vec![0.; n - 1], vec![0.; n - 2]);
        let mut b = shift.clone();
        for leg in legs {
            let drop = |i: usize| hard[i] + shift[i];
            let angle: Vec<f64> = (0..n).map(|i| leg.knee(i, drop(i), 0.9999)).collect();
            let gradient: Vec<f64> = (0..n)
                .map(|i| {
                    (leg.height[i] - drop(i)) / (leg.thigh * leg.shin * angle[i].sin().max(0.043))
                })
                .collect();
            // The weight fades out as the knee bends.
            let weight = |i: usize| {
                if (2..=n - 1).contains(&i) {
                    let straight = 1. - (angle[i - 1] / 0.734).clamp(0., 1.);
                    RATE * RATE * (straight * 1.67).min(1.)
                } else {
                    0.
                }
            };
            let w: Vec<f64> = (0..n + 2).map(weight).collect();
            let q = second_difference(&angle);
            let pull = |i: usize| if w[i] == 0. { 0. } else { w[i] * q[i - 2] };
            let pull: Vec<f64> = (0..n + 2).map(pull).collect();
            for i in 0..n {
                d0[i] += (w[i] + 4. * w[i + 1] + w[i + 2]) * (gradient[i] * gradient[i]);
                b[i] += gradient[i] * (pull[i] - 2. * pull[i + 1] + pull[i + 2]);
            }
            for i in 0..n - 1 {
                d1[i] += -2. * (w[i + 1] + w[i + 2]) * gradient[i + 1] * gradient[i];
            }
            for i in 0..n - 2 {
                d2[i] += w[i + 2] * gradient[i + 2] * gradient[i];
            }
        }
        let slope: Vec<f64> = shift.windows(2).map(|w| w[1] - w[0]).collect();
        for i in 0..n {
            let edge = if i == 0 || i == n - 1 { 1. } else { 2. };
            d0[i] += edge * stiff;
            let before = if i > 0 { slope[i - 1] } else { 0. };
            let after = if i < n - 1 { slope[i] } else { 0. };
            b[i] += before * stiff - after * stiff;
        }
        for d in &mut d1 {
            *d -= stiff;
        }
        let step = solve_banded(&d0, &d1, &d2, b.into_iter().map(|x| -x).collect());
        for (s, d) in shift.iter_mut().zip(step) {
            *s = (*s + d * 0.912).clamp(0., 0.019);
        }
    }
    hard.iter().zip(shift).map(|(h, s)| h + s).collect()
}

/// The drop of the pelvis per frame, never negative.
pub fn support_height(legs: &[Leg; 2]) -> Vec<f64> {
    let n = legs[0].height.len();
    let need = |leg: &Leg, i: usize| {
        let reach = leg.thigh + leg.shin - 0.0003;
        leg.height[i] - (reach * reach - leg.flat[i]).max(0.001).sqrt()
    };
    let hard: Vec<f64> = (0..n)
        .map(|i| need(&legs[0], i).max(need(&legs[1], i)).max(0.))
        .collect();
    if n < 6 {
        return hard;
    }
    let effort: Vec<f64> = (0..n)
        .map(|i| smoother(legs[0].moved[i].max(legs[1].moved[i]), 0., 0.008))
        .collect();
    let most = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let baseline = curvature(legs, &hard);
    let active: Vec<f64> = baseline.iter().zip(&effort).map(|(b, e)| b * e).collect();
    if most(&active) < 1.04 * RAD {
        return hard;
    }
    let near: Vec<f64> = maximum_filter(&baseline, 3)
        .iter()
        .map(|x| smoother(x / RAD, 1.04, 3.22))
        .collect();
    let near = smooth(&near, 1.95);
    let relaxed = relax(legs, &hard);
    // A short solve can trade one impulse for a larger one beside it.
    let cost = |v: &[f64]| {
        let sum: f64 = v
            .iter()
            .map(|x| (x - 1.12 * RAD).max(0.))
            .map(|x| x * x)
            .sum();
        most(v) + 0.15 * sum.sqrt()
    };
    for fraction in [1., 0.49] {
        let drop: Vec<f64> = (0..n)
            .map(|i| hard[i] + effort[i] * near[i] * (relaxed[i] - hard[i]) * fraction)
            .collect();
        let new = curvature(legs, &drop);
        if most(&new) <= most(&baseline) + 0.012 * RAD && cost(&new) < cost(&baseline) - 0.014 * RAD
        {
            return drop;
        }
    }
    hard
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banded_solution_satisfies_the_system() {
        let (d0, d1, d2) = ([4., 5., 6., 7.], [1., -1., 0.5], [0.3, -0.2]);
        let want = [1., -2., 3., 0.5];
        let a = |i: usize, j: usize| match i.abs_diff(j) {
            0 => d0[i],
            1 => d1[i.min(j)],
            2 => d2[i.min(j)],
            _ => 0.,
        };
        let b = (0..4)
            .map(|i| (0..4).map(|j| a(i, j) * want[j]).sum())
            .collect();
        for (x, y) in solve_banded(&d0, &d1, &d2, b).iter().zip(want) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
