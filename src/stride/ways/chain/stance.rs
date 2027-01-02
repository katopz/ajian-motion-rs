//! Hold the soles around a cut. Only the correction of the hip and knee is
//! smoothed, never the pose or the length of a step.
use super::{
    line::Course,
    reach::nudge,
    tape::{self, JOINTS},
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, tr, Vec3},
    scipy_rot,
    stride::{
        action::{self, envelope},
        refuse,
        sole_field::soles,
        state::Col,
        vectors::*,
    },
};

/// Keep the part of an edit of the legs that is calm enough to be a stride.
pub(super) fn trim(source: &[Col], new: &[Col], hz: f64, sigma: f64, cap: f64) -> Vec<Col> {
    let n = source.len();
    let (_, r) = action::fk(source);
    let (_, mut s) = action::fk(new);
    let ramp = (0.062 * hz).max(2.);
    let edge: Col = (0..n)
        .map(|i| {
            let w = |i: usize| smoother(lin(i as f64, 0., ramp), 0., 1.);
            w(i) * w(n - 1 - i)
        })
        .collect();
    let pay: Col = source.iter().zip(new).map(|(a, b)| a[1] - b[1]).collect();
    let pay = smooth(&pay, sigma * hz);
    for j in [69, 70, 83, 84] {
        let change: Vec<Vec3> = r
            .iter()
            .zip(&s)
            .map(|(r, s)| {
                let d = tape::relative(&r[j], &s[j]);
                scale(d, (cap / length(d).max(0.0001)).min(1.))
            })
            .collect();
        for (i, d) in smooth3(&change, sigma * hz).into_iter().enumerate() {
            s[i][j] = mul_mat(&r[i][j], &expv(scale(d, edge[i])));
        }
    }
    let mut out = source.to_vec();
    for (i, row) in out.iter_mut().enumerate() {
        row[1] -= pay[i] * edge[i];
        for k in 0..JOINTS {
            tape::put(row, k, scipy_rot::from_matrix(tape::local(&source[i], k)));
        }
        for j in [69, 70, 71, 83, 84, 85] {
            let parent = body().par[j] as usize;
            let above = if matches!(j, 69 | 83) { &r } else { &s };
            let m = mul_mat(&tr(&above[i][parent]), &s[i][j]);
            tape::put(row, tape::slot(j), scipy_rot::from_matrix(m));
        }
    }
    tape::steady(&mut out);
    for i in [0, n - 1] {
        out[i].clone_from(&source[i]);
    }
    out
}

/// Largest speed, acceleration and jolt that an edit adds to the legs.
pub(super) fn effort(source: &[Col], target: &[Col], hz: f64) -> [f64; 3] {
    let legs = [69, 70, 71, 83, 84, 85].map(tape::slot);
    let mut out = [0_f64; 3];
    for k in legs {
        let spin = |rows: &[Col]| {
            rows.windows(2)
                .map(|w| {
                    let d = tape::relative(&tape::local(&w[0], k), &tape::local(&w[1], k));
                    scale(d, hz / RAD)
                })
                .collect::<Vec<_>>()
        };
        let mut rate: Vec<Vec3> = spin(target)
            .into_iter()
            .zip(spin(source))
            .map(|(b, a)| sub(b, a))
            .collect();
        for peak in &mut out {
            *peak = rate.iter().map(|&v| length(v)).fold(*peak, f64::max);
            rate = rate
                .windows(2)
                .map(|w| scale(sub(w[1], w[0]), hz))
                .collect();
        }
    }
    out
}

/// Solve a symmetric positive system with two bands below the diagonal.
fn solve_banded([d, e, f]: [Col; 3], rhs: &mut [[f64; 2]]) {
    let n = d.len();
    // The factor `L D L'`, band by band.
    let (mut p, mut l1, mut l2) = (d, e, f);
    for i in 0..n {
        if i > 1 {
            p[i] -= l2[i - 2] * l2[i - 2] * p[i - 2];
        }
        if i > 0 {
            p[i] -= l1[i - 1] * l1[i - 1] * p[i - 1];
            l1[i] -= l2[i - 1] * l1[i - 1] * p[i - 1];
        }
        if i + 1 < n {
            l1[i] /= p[i];
        }
        if i + 2 < n {
            l2[i] /= p[i];
        }
    }
    for c in 0..2 {
        for i in 0..n {
            if i > 0 {
                rhs[i][c] -= l1[i - 1] * rhs[i - 1][c];
            }
            if i > 1 {
                rhs[i][c] -= l2[i - 2] * rhs[i - 2][c];
            }
        }
        for i in (0..n).rev() {
            rhs[i][c] /= p[i];
            if i + 1 < n {
                rhs[i][c] -= l1[i] * rhs[i + 1][c];
            }
            if i + 2 < n {
                rhs[i][c] -= l2[i] * rhs[i + 2][c];
            }
        }
    }
}

/// The small shift over the floor that stops a loaded sole from sliding.
fn hold(points: &[[Vec3; 4]], hz: f64, level: f64) -> Vec<[f64; 2]> {
    const SLOPE: f64 = 0.0136;
    const STICK: f64 = 1.36;
    const PENALTY: f64 = 45.;
    const STRONG: f64 = 0.0084;
    let n = points.len();
    let mut bands = [vec![PENALTY; n], vec![0.; n], vec![0.; n]];
    let mut rhs = vec![[0.; 2]; n];
    for (i, pair) in points.windows(2).enumerate() {
        // Follow one patch over an interval while the foot rolls.
        let motion: [Vec3; 4] = std::array::from_fn(|k| scale(sub(pair[1][k], pair[0][k]), hz));
        let y: [f64; 4] = std::array::from_fn(|k| 0.5 * (pair[0][k][1] + pair[1][k][1]) - level);
        let low = y.iter().copied().fold(f64::INFINITY, f64::min);
        let share: [f64; 4] = std::array::from_fn(|k| {
            (-(y[k] - low) / 0.0023).exp() * (-motion[k][1].abs() * 0.416).exp()
        });
        let sum = share.iter().sum::<f64>().max(0.0001);
        let rate = (0..4).fold([0.; 3], |s, k| add(s, scale(motion[k], share[k] / sum)));
        let speed = rate[0].hypot(rate[2]);
        let firm =
            (1. - smoother(low, STRONG, 0.017)) * (1. - 0.929 * smoother(speed, 0.601, 1.78));
        let w = firm * STICK;
        let tie = hz * hz * (w + 0.0117);
        bands[0][i] += tie;
        bands[0][i + 1] += tie;
        bands[1][i] -= tie;
        for (c, v) in [rate[0], rate[2]].into_iter().enumerate() {
            rhs[i][c] += hz * w * v;
            rhs[i + 1][c] -= hz * w * v;
        }
    }
    let bend = SLOPE * SLOPE * hz.powi(4);
    for i in 0..n - 2 {
        bands[0][i] += bend;
        bands[0][i + 1] += 4. * bend;
        bands[0][i + 2] += bend;
        bands[1][i] -= 2. * bend;
        bands[1][i + 1] -= 2. * bend;
        bands[2][i] += bend;
    }
    solve_banded(bands, &mut rhs);
    rhs
}

fn footing(rows: &[Col], hz: f64, floor: f64, window: &[f64]) -> Vec<Col> {
    const ACTIVE: f64 = 0.976;
    let (p, r) = action::fk(rows);
    let offsets = [71, 85].map(|k| {
        let sole = soles(&p, &r, k);
        let slide = hold(&sole, hz, floor);
        let under: Col = sole
            .iter()
            .map(|s| {
                let low = s.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                (floor + 0.00145 - low).max(0.)
            })
            .collect();
        envelope(&under, hz * 0.031, 0.00019)
            .into_iter()
            .zip(slide)
            .zip(window)
            .map(|((y, d), w)| {
                let [x, z] = d.map(|v| 0.037 * (v / 0.037).tanh());
                scale([x, y, z], ACTIVE * w)
            })
            .collect()
    });
    nudge(rows, &tape::roots(rows), &offsets, hz, window)
}

pub(super) fn settle(rows: &[Col], a: &Course) -> Result<Vec<Col>, AjianError> {
    let hz = a.hz;
    let n = rows.len();
    let mut raw = rows.to_vec();
    for (k, seam) in a.seams.iter().enumerate() {
        let (on, off) = a.run(k);
        let at = seam.joint as f64 / hz;
        let lo = (on + 0.072).max(at - 0.694);
        let hi = (off - 0.07).min(at + 0.694);
        if hi - lo <= 0.58 {
            return refuse("The run is too short to settle its steps");
        }
        let start = ((lo * hz).floor() as usize).saturating_sub(1);
        let end = ((hi * hz).ceil() as usize + 2).min(n);
        let mask: Col = a.t[start..end]
            .iter()
            .map(|&t| smoother(t, lo, lo + 0.246) * (1. - smoother(t, hi - 0.217, hi)))
            .collect();
        let part = footing(&raw[start..end], hz, seam.level, &mask);
        raw[start..end].clone_from_slice(&part);
    }
    tape::steady(&mut raw);
    let mut out = rows.to_vec();
    for seam in &a.seams {
        let reach = hz * 0.754;
        let span = seam.joint.saturating_sub(reach.floor() as usize)
            ..(seam.joint + reach.ceil() as usize + 1).min(n);
        let (base, goal) = (&rows[span.clone()], &raw[span.clone()]);
        let mut part = trim(base, goal, hz, 0.024, 0.163);
        let [v, a, j] = effort(base, &part, hz);
        let rate = (124. / (v + 0.0001))
            .min(4950. / (a + 0.0001))
            .min(253000. / (j + 0.0001));
        if rate < 1. {
            part = tape::fade(base, &part, rate);
        }
        out[span].clone_from_slice(&part);
    }
    tape::steady(&mut out);
    Ok(out)
}
