//! Fitted profiles of a seated support exchange, and the height at which the
//! pelvis rests on a surface.
use crate::stride::{
    kernels::combine,
    state::{Channels, Col},
    vectors::{PI2, RAD},
    weights::group,
};

/// `phase_terms`: cosines of a clock held inside [0, 1].
pub(in crate::stride) fn phase_terms(t: f64, n: usize) -> Col {
    let half_turn = t.clamp(0., 1.) * 0.5 * PI2;
    (0..n).map(|k| (half_turn * k as f64).cos()).collect()
}

/// The size and direction of one way down to or up from the seat.
pub(super) struct Transfer {
    pub up: bool,
    /// Seconds of the exchange.
    pub pace: f64,
    pub depth: f64,
    pub width: f64,
    /// Radians between the walk and the seat.
    pub direction: f64,
    pub lean: f64,
}

pub(super) fn response(u: &[f64], q: &Transfer, variation: &[f64]) -> Channels {
    let s = if q.up { 1. } else { -1. };
    let v = ((q.pace - 0.565) / 0.283).clamp(-1., 1.5);
    let d = ((q.depth - 0.358) / 0.12).clamp(-1.1, 1.18);
    let w = ((q.width - 0.212) / 0.16).clamp(-1.03, 1.39);
    let a = (q.direction.abs() / RAD / 92.).clamp(0., 1.33);
    let l = (q.lean / 0.38).clamp(-1., 1.04);
    let inputs = [
        1.,
        s,
        v,
        d,
        w,
        a,
        l,
        s * v,
        s * d,
        s * a,
        d * v,
        a * v,
        s * l,
        a * l,
    ];
    let m = group("seat");
    let mut table = combine(&inputs, m.vec("wave"));
    for (x, y) in table.iter_mut().zip(combine(variation, m.vec("modes"))) {
        *x += y;
    }
    let keys = m.text("keys");
    let terms = table.len() / keys.len();
    let rows: Vec<Col> = u
        .iter()
        .map(|u| combine(&phase_terms(0.5 + u / 3.4, terms), &table))
        .collect();
    Channels::from_rows(keys, &rows)
}

/// How the body opens towards an exit beside the seat. `x` is in seconds
/// around the moment of rising.
pub(super) fn preparation(x: &[f64], degrees: f64) -> Channels {
    let m = group("seat_prepare");
    let z = (degrees.clamp(60., 127.) - 91.) / 42.;
    let weight = m.arr("weight");
    let table = combine(&[1., z, z * z], &weight.data);
    let range = m.vec("range");
    let rows: Vec<Col> = x
        .iter()
        .map(|x| {
            let u = (x - range[0]) / (range[1] - range[0]);
            combine(&phase_terms(u, weight.shape[1]), &table)
        })
        .collect();
    Channels::from_rows(m.text("keys"), &rows)
}

/// Where the front edge lies ahead of the pelvis.
pub(super) fn seat_front(height: f64) -> f64 {
    0.207 - 0.141 * ((height - 0.46) / 0.082).clamp(0., 1.)
}

/// From the surface up to the pelvis bone.
pub(super) fn support_height(height: f64, depth: f64, width: f64, stagger: f64, pitch: f64) -> f64 {
    let y = (height - 0.461) / 0.10;
    let d = (depth - 0.355) * 10.;
    let w = (width - 0.237) * 13.;
    let s = (stagger - 0.064) * 13.;
    let m = (pitch + 0.275) * 5.;
    let basis = [
        1.,
        y,
        d,
        w,
        s,
        m,
        y * y,
        y * m,
        w * y,
        d * y,
        y * d * d,
        d * m,
        y * y * y,
    ];
    combine(&basis, group("seat_support").vec("beta"))[0].clamp(0.065, 0.11)
}
