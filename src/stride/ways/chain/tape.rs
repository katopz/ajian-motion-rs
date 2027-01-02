//! Editing rows of root position and local joint quaternions.
use crate::{
    linalg::{mul_mat, tr, Mat3, Vec3},
    scipy_rot,
    stride::{
        signal::{Ends, Spline},
        state::Col,
        vectors::*,
    },
};

pub(super) const JOINTS: usize = 51;

/// Where joint `j` is stored in a row of 51 joints.
pub(super) fn slot(j: usize) -> usize {
    body()
        .ids
        .iter()
        .position(|&k| k == j)
        .expect("exported joint")
}

pub(super) fn roots(rows: &[Col]) -> Vec<Vec3> {
    rows.iter().map(|x| [x[0], x[1], x[2]]).collect()
}

pub(super) fn quat(row: &[f64], k: usize) -> [f64; 4] {
    std::array::from_fn(|c| row[3 + 4 * k + c])
}

pub(super) fn put(row: &mut [f64], k: usize, q: [f64; 4]) {
    row[3 + 4 * k..7 + 4 * k].copy_from_slice(&q);
}

pub(super) fn local(row: &[f64], k: usize) -> Mat3 {
    scipy_rot::as_matrix(scipy_rot::from_quat(quat(row, k)))
}

/// Unit quaternions that never change sign from one row to the next.
pub(super) fn steady(rows: &mut [Col]) {
    for k in 0..JOINTS {
        let mut last = [0.; 4];
        for (i, row) in rows.iter_mut().enumerate() {
            let q = quat(row, k);
            let n = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
            let mut q = q.map(|v| v / n);
            if i > 0 && q.iter().zip(last).map(|(a, b)| a * b).sum::<f64>() < 0. {
                q = q.map(|v| -v);
            }
            put(row, k, q);
            last = q;
        }
    }
}

/// Move a clip onto the course: turn about the origin, then shift.
pub(super) fn place(rows: &[Col], turn: f64, offset: Vec3) -> Vec<Col> {
    let h = ry(turn);
    let mut out = rows.to_vec();
    for row in &mut out {
        let p = add(turned(&h, row[0], row[1], row[2]), offset);
        row[..3].copy_from_slice(&p);
        let q = scipy_rot::from_matrix(mul_mat(&h, &local(row, 0)));
        put(row, 0, q);
    }
    steady(&mut out);
    out
}

/// Rows on another clock, `at` in frames of the original.
pub(super) fn sample(rows: &[Col], at: &[f64]) -> Vec<Col> {
    let mut source = rows.to_vec();
    steady(&mut source);
    let grid: Col = (0..rows.len()).map(|i| i as f64).collect();
    let spline = Spline::new(&grid, &source.concat(), Ends::NotAKnot);
    let last = grid[grid.len() - 1];
    let mut out: Vec<_> = at.iter().map(|t| spline.eval(t.clamp(0., last))).collect();
    steady(&mut out);
    out
}

/// Blend every joint of two poses by one weight, and the root as well.
pub(super) fn fade(a: &[Col], b: &[Col], weight: f64) -> Vec<Col> {
    let mut out: Vec<Col> = a
        .iter()
        .zip(b)
        .map(|(a, b)| {
            let mut row: Col = a[..3]
                .iter()
                .zip(b)
                .map(|(a, b)| mix(*a, *b, weight))
                .collect();
            for k in 0..JOINTS {
                let m = blend(&local(a, k), &local(b, k), weight);
                row.extend(scipy_rot::from_matrix(m));
            }
            row
        })
        .collect();
    steady(&mut out);
    out
}

pub(super) fn relative(a: &Mat3, b: &Mat3) -> Vec3 {
    rotvec(&mul_mat(&tr(a), b))
}

pub(super) fn wrap(x: f64) -> f64 {
    (x + std::f64::consts::PI).rem_euclid(PI2) - std::f64::consts::PI
}
