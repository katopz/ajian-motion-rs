//! Fitted response of pelvis, trunk and load path to a two-handed lift, and of
//! the gait to the weight. Heights are at the hands, not at the shelf.
use super::super::{
    action::Anchor,
    kernels::combine,
    signal::{gradient_step, Ends, Spline},
    state::Col,
    vectors::*,
    weights::group,
};
use crate::linalg::{dot3, mv, Vec3};
use std::f64::consts::PI;

const PHASES: usize = 75;
const MODES: usize = 12;
const FIELDS: usize = 14;
const AHEAD: f64 = 0.738;
pub(super) const SETTLE: f64 = 1.412;

/// The fitted channels that the solver reads, at one moment.
#[derive(Clone, Copy)]
pub(in crate::stride) struct Posture {
    pub lean: f64,
    pub lower: f64,
    pub trail: f64,
    pub hand: f64,
    pub distance: f64,
    pub carry_height: f64,
    pub carry_tilt: f64,
}

pub(in crate::stride) struct Lift {
    pub at: Vec<Posture>,
    pub touch: Posture,
    pub end: Posture,
}

fn basis(height: f64, load: f64) -> [f64; 8] {
    let h = height.clamp(0.172, 1.276);
    let u = 2. * load - 1.;
    let lo = ease(0.758 - h, 0., 0.542);
    let x = (h - 0.706) / 0.55;
    // Height drives a nonlinear transition from squatting to a waist lift.
    [
        1.,
        x,
        lo * 0.96,
        0.69 * x * x,
        0.41 * u,
        0.47 * u * lo,
        0.33 * u * x,
        0.27 * (x * PI).cos(),
    ]
}

pub(in crate::stride) fn lift_motion(t: &[f64], height: f64, load: f64) -> Lift {
    let v = combine(&basis(height, load), group("lift").vec("coef"));
    let n = PHASES as f64;
    // `idct(v, n=75, norm='ortho')`
    let table: Col = (0..PHASES)
        .flat_map(|i| {
            let phase = PI * (2. * i as f64 + 1.) / (2. * n);
            let waves: [f64; MODES] = std::array::from_fn(|k| {
                (phase * k as f64).cos() * (if k == 0 { 1. } else { 2. } / n).sqrt()
            });
            combine(&waves, &v)
        })
        .collect();
    debug_assert_eq!(table.len(), PHASES * FIELDS);
    let step = (SETTLE + AHEAD) / (n - 1.);
    let mut grid: Col = (0..PHASES).map(|i| i as f64 * step - AHEAD).collect();
    grid[PHASES - 1] = SETTLE;
    let curve = Spline::new(&grid, &table, Ends::NotAKnot);
    let at = |u: f64| {
        let x = curve.eval(u);
        Posture {
            lean: x[0],
            lower: x[1],
            trail: x[2],
            hand: x[3],
            distance: x[4],
            carry_height: x[10],
            carry_tilt: x[12],
        }
    };
    Lift {
        at: t.iter().map(|u| at(u.clamp(-AHEAD, SETTLE))).collect(),
        touch: at(0.),
        end: at(SETTLE),
    }
}

/// What the weight asks of a walking trunk, and how much of it applies.
#[derive(Clone, Copy, Default)]
pub(in crate::stride) struct GaitSupport {
    pub w: f64,
    pub tip: f64,
    pub roll: f64,
    pub sway: f64,
    pub height: f64,
}

/// Read the step angle from the ankles' relative depth and speed.
pub(in crate::stride) fn gait_support(
    before: &[Vec3],
    h: &[f64],
    feet: &[Anchor; 2],
    weight: &[f64],
    load: f64,
    hz: f64,
) -> Vec<GaitSupport> {
    let n = h.len();
    let fore: Vec<Vec3> = h.iter().map(|&h| mv(&ry(h), EZ)).collect();
    let axis = |k: usize| gradient_step(&before.iter().map(|p| p[k]).collect::<Col>(), 1.);
    let [dx, dy, dz] = [0, 1, 2].map(axis);
    let v: Col = (0..n)
        .map(|i| dot3([dx[i], dy[i], dz[i]], fore[i]) * hz)
        .collect();
    let v = smooth(&v, hz * 0.136);
    let apart: Col = (0..n)
        .map(|i| dot3(sub(feet[1].ank[i], feet[0].ank[i]), fore[i]))
        .collect();
    let d = smooth(&apart, 0.062 * hz);
    let speed: Col = gradient_step(&d, 1.).iter().map(|v| v * hz).collect();
    let m = group("burden");
    let (limits, coef) = (m.vec("speed"), m.arr("coef"));
    let mut out = Vec::with_capacity(n);
    let mut active = Vec::with_capacity(n);
    for i in 0..n {
        let side = -speed[i] / 5.22;
        let (u, amplitude) = (side.atan2(d[i]), (speed[i] / 5.22).hypot(d[i]));
        let waves = [1., u.sin(), u.cos(), (u * 2.).sin(), (u * 2.).cos()];
        let (slow, quick) = (combine(&waves, coef.row(0)), combine(&waves, coef.row(1)));
        let k = ease(v[i], limits[0], limits[1]);
        out.push((0..5).map(|j| mix(slow[j], quick[j], k)).collect::<Col>());
        active.push(ease(amplitude, 0.01, 0.184) * ease(v[i], 0.072, 0.569));
    }
    let active = smooth(&active, 0.092 * hz);
    smooth_rows(&out, 0.033 * hz)
        .iter()
        .enumerate()
        .map(|(i, y)| GaitSupport {
            w: active[i] * weight[i] * load,
            tip: y[0],
            roll: y[1],
            sway: y[2],
            height: y[4],
        })
        .collect()
}
