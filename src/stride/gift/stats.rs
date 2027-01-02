//! The few numpy reductions and smooth searches that the solvers share.
use super::HZ;
use crate::{
    linalg::{unwrap_axis0, Vec3},
    stride::{signal::interp, vectors::smooth},
};

/// `np.percentile(v, q)`, linear between ranks.
pub fn percentile(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let at = q / 100. * (v.len() - 1) as f64;
    let i = at as usize;
    let (a, b) = (v[i], v[(i + 1).min(v.len() - 1)]);
    let t = at - i as f64;
    // numpy steps from the nearer rank.
    if t >= 0.5 {
        b - (b - a) * (1. - t)
    } else {
        a + (b - a) * t
    }
}

pub fn median(v: Vec<f64>) -> f64 {
    percentile(v, 50.)
}

pub fn unwrap(mut v: Vec<f64>) -> Vec<f64> {
    unwrap_axis0(&mut v);
    v
}

/// `np.linspace`
pub fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let step = (hi - lo) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { hi } else { i as f64 * step + lo })
        .collect()
}

/// The runs of neighbouring frames where `mask` holds.
pub fn runs(mask: impl Iterator<Item = bool>) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = vec![];
    for (i, _) in mask.enumerate().filter(|(_, on)| *on) {
        match out.last_mut() {
            Some(run) if run.end == i => run.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

/// Replaces the frames that are not `good` by interpolation between good ones.
pub fn bridge(v: &[Vec3], good: &[bool]) -> Vec<Vec3> {
    let x: Vec<usize> = (0..v.len()).filter(|&i| good[i]).collect();
    let at: Vec<f64> = x.iter().map(|&i| i as f64).collect();
    let column = |k: usize| x.iter().map(|&i| v[i][k]).collect::<Vec<_>>();
    let columns = [0, 1, 2].map(column);
    (0..v.len())
        .map(|i| [0, 1, 2].map(|k| interp(i as f64, &at, &columns[k])))
        .collect()
}

/// `_track`: the cheapest path through a grid of angles, where a step costs
/// `rate` per squared radian. `cost` is one row per frame.
pub fn cheapest_path(cost: &[Vec<f64>], grid: &[f64], rate: f64) -> Vec<f64> {
    let first_min = |v: &mut dyn Iterator<Item = f64>| {
        let (i, x) = v.enumerate().fold(
            (0, f64::INFINITY),
            |best, (i, x)| {
                if x < best.1 {
                    (i, x)
                } else {
                    best
                }
            },
        );
        (i, x)
    };
    let mut total = cost[0].clone();
    let mut from: Vec<Vec<usize>> = vec![vec![]];
    for row in &cost[1..] {
        let best: Vec<(usize, f64)> = grid
            .iter()
            .map(|&to| {
                first_min(&mut grid.iter().zip(&total).map(|(&g, &sum)| {
                    let d = g - to;
                    sum + d * d * rate
                }))
            })
            .collect();
        total = best.iter().zip(row).map(|((_, sum), c)| sum + c).collect();
        from.push(best.into_iter().map(|(i, _)| i).collect());
    }
    let mut at = first_min(&mut total.iter().copied()).0;
    let mut path = vec![0.; cost.len()];
    for i in (0..cost.len()).rev() {
        path[i] = grid[at];
        if i > 0 {
            at = from[i][at];
        }
    }
    smooth(&path, 0.076 * HZ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_prefers_small_steps_over_local_minima() {
        // One noisy frame asks for the far end of the grid.
        let mut cost = vec![vec![0., 1., 2.]; 9];
        cost[4] = vec![1., 1., 0.];
        let grid = [-1., 0., 1.];
        assert!(cheapest_path(&cost, &grid, 164.).iter().all(|&x| x == -1.));
        assert_eq!(cheapest_path(&cost, &grid, 0.)[4], {
            let free: Vec<f64> = (0..9).map(|i| if i == 4 { 1. } else { -1. }).collect();
            smooth(&free, 0.076 * HZ)[4]
        });
    }

    #[test]
    fn percentile_is_linear_between_ranks() {
        assert_eq!(percentile(vec![4., 1., 2., 3.], 95.), 3.849_999_999_999_999_6);
        assert_eq!(median(vec![3., 1., 2.]), 2.);
        assert_eq!(runs([true, false, true, true].into_iter()), [0..1, 2..4]);
    }
}
