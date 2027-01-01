//! Let the free arm lag the pushing arm on release, retaining the grip and
//! the hand shape through the support interval.
use super::*;
use crate::stride::{
    signal::{Ends, Spline},
    skill_recover::directed::{reserve, slot},
};

pub(super) fn after_release(rows: &mut [Col], a: &Rail, weight: f64) -> Result<(), AjianError> {
    if weight <= 0.0 {
        return Ok(());
    }
    let plan = &a.plan;
    let hz = plan.p.hz;
    let t: Col = plan.t.iter().map(|v| v - a.landing).collect();
    let speed = ease(plan.catch, 2.12, 3.82);
    for j in [7, 33] {
        let main = (j == 7) == plan.p.left;
        let (open, onset) = if main {
            (0.0, -0.106)
        } else if plan.idx == 1 {
            (0.33, -0.127)
        } else {
            (0.9, -0.212)
        };
        let coast = 0.021 + 0.013 * speed + 0.038 * open;
        let near: Col = t
            .iter()
            .map(|&x| smoother(x, onset - 0.012, 0.039) * (1. - smoother(x, 0.205, 0.778)))
            .collect();
        let blend: Col = t
            .iter()
            .map(|&x| {
                (0.75 + 0.208 * speed)
                    * weight
                    * smoother(x, onset, onset + 0.176)
                    * (1. - smoother(x, 0.67, 1.124))
            })
            .collect();
        for elbow in [0, 1] {
            let k = slot(j + elbow);
            let source: Col = rows
                .iter()
                .flat_map(|r| r[k..k + 4].iter().copied())
                .collect();
            let spline = Spline::new(&t, &source, Ends::NotAKnot);
            let lag = coast + 0.008 * elbow as f64;
            let sent: Vec<_> = t
                .iter()
                .zip(&near)
                .map(|(&x, &f)| spline.eval(x - f * lag))
                .collect();
            let sigma = 0.064 + 0.025 * speed + 0.007 * elbow as f64 + 0.009 * open;
            let delayed = smooth_rows(&sent, hz * sigma);
            for ((row, q), &w) in rows.iter_mut().zip(delayed).zip(&blend) {
                let old = &mut row[k..k + 4];
                let reverse = old.iter().zip(&q).map(|(x, y)| x * y).sum::<f64>() < 0.;
                let length = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
                let divisor = if reverse { -length } else { length };
                for (x, y) in old.iter_mut().zip(q) {
                    *x = mix(*x, y / divisor, w);
                }
            }
        }
    }
    normalize(rows)?;
    reserve(rows, hz, |i| {
        0.099 * smoother(t[i], -0.057, 0.087) * (1. - smoother(t[i], 0.815, 1.022))
    });
    normalize(rows)
}
