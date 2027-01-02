//! Lift a low foot that passes the floor close to a cut. A standing foot,
//! the heading of the ankle and the pelvis stay as they are.
use super::{
    line::Course,
    reach::nudge,
    stance::{effort, trim},
    tape,
};
use crate::{
    linalg::Vec3,
    stride::{
        action,
        sole_field::{infer, observe, soles},
        state::Col,
        vectors::*,
    },
};

fn clearance(points: &[[Vec3; 4]], root: &[Vec3], t: &[f64], floor: f64, hz: f64) -> Col {
    let pass = observe(points, root, t, hz);
    let height: Col = pass.height.iter().map(|y| y - floor).collect();
    // A foot may be low without dragging through the whole step: count the
    // ground it covers just above the surface.
    let skim: Col = height
        .iter()
        .zip(&pass.advance)
        .map(|(&y, &v)| (1. - smoother(y, 0.011, 0.026)) * (v - 1.23).max(0.))
        .collect();
    let sustained = smooth(&skim, hz * 0.047);
    let activity = smoother(skim.iter().sum::<f64>() / hz, 0.026, 0.098);
    let demand: Col = (0..t.len())
        .map(|i| {
            let (speed, advance) = (pass.speed[i], pass.advance[i]);
            let usual = infer(speed, advance, pass.rise[i]).clamp(0., 0.054);
            (usual - height[i]).max(0.)
                * smoother(advance, 1.165, 2.814)
                * smoother(speed, 1.716, 2.627)
                * smoother(sustained[i], 0.068, 0.595)
        })
        .collect();
    smooth(&demand, hz * 0.032)
        .into_iter()
        .map(|v| v.min(0.032) * activity)
        .collect()
}

fn lift(rows: &[Col], hz: f64, window: &[f64], floor: f64) -> Option<Vec<Col>> {
    let t: Col = (0..rows.len()).map(|i| i as f64 / hz).collect();
    let (p, r) = action::fk(rows);
    let root = tape::roots(rows);
    let lifts = [71, 85].map(|j| {
        clearance(&soles(&p, &r, j), &root, &t, floor, hz)
            .into_iter()
            .zip(window)
            .map(|(z, w)| [0., z * w * 0.976, 0.])
            .collect::<Vec<Vec3>>()
    });
    if lifts.iter().flatten().all(|v| v[1] < 0.0008) {
        return None;
    }
    let raw = nudge(rows, &root, &lifts, hz, window);
    let mut out = trim(rows, &raw, hz, 0.026, 0.163);
    // The leg that carries must not move to pay for a wide swing.
    let [v, a, j] = effort(rows, &out, hz);
    let rate = (114. / (v + 0.01))
        .min(4580. / (a + 0.1))
        .min(224100. / (j + 0.1));
    if rate < 1. {
        out = tape::fade(rows, &out, rate);
    }
    for (row, old) in out.iter_mut().zip(rows) {
        row[..3].copy_from_slice(&old[..3]);
        for (side, lift) in lifts.iter().enumerate() {
            if lift.iter().all(|v| v[1] == 0.) {
                for j in 69 + 14 * side..73 + 14 * side {
                    let k = tape::slot(j);
                    tape::put(row, k, tape::quat(old, k));
                }
            }
        }
    }
    Some(out)
}

pub(super) fn clear(rows: &[Col], a: &Course) -> Vec<Col> {
    let hz = a.hz;
    let mut out = rows.to_vec();
    for (k, seam) in a.seams.iter().enumerate() {
        let (on, off) = a.run(k);
        let half = (hz * 0.925).round_ties_even() as usize;
        let start = seam
            .joint
            .saturating_sub(half)
            .max((hz * on).ceil() as usize + 1);
        let end = (seam.joint + half + 1)
            .min(rows.len())
            .min((hz * off).floor() as usize);
        let at = seam.joint as f64 / hz;
        let left = (on + 0.057).max(at - 0.846);
        let right = (off - 0.079).min(at + 0.846);
        let gate: Col = a.t[start..end]
            .iter()
            .map(|&t| {
                smoother(t, left, (left + 0.191).min(at - 0.254))
                    * (1. - smoother(t, (right - 0.208).max(at + 0.252), right))
            })
            .collect();
        if let Some(part) = lift(&rows[start..end], hz, &gate, seam.level) {
            out[start..end].clone_from_slice(&part);
        }
    }
    tape::steady(&mut out);
    out
}
