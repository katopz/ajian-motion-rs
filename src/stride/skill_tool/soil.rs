//! Shovelling as a lever: the upper hand drives the handle, the lower one
//! lifts from below. The blade goes in, carries, tips over and comes back.
use super::{
    ahead, ahead3,
    clock::{Clock, Pace},
    cues,
    grip::{guesses, Request},
    mean, or, soil_scene,
    stance::{plant, Plan, Stance},
    support::body_response,
    trunk::{Task, Trunk},
    within, Side, Source,
};
use crate::format::AjianError;
use crate::linalg::{cross, mul_mat, mv, tr, Mat3, Vec3};
use crate::scipy_interp::Pchip;
use crate::stride::{
    refuse, signal::interp, skills::Response, state::Col, vectors::*, weights::group,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::stride) enum Kind {
    Dig,
    Snow,
}

/// Metres and degrees. A zero `spacing` takes the default of the tool.
#[derive(Clone, Deserialize)]
pub(in crate::stride) struct Earthwork {
    pub kind: Kind,
    pub front: Side,
    pub cycles: usize,
    pub throw: f64,
    pub reach: f64,
    pub load: f64,
    pub width: f64,
    pub stagger: f64,
    pub spacing: f64,
    pub handle: f64,
    pub turn: f64,
    #[serde(rename = "move")]
    pub distance: f64,
    pub tempo: f64,
    pub life: f64,
    pub seed: u64,
    pub hz: f64,
    /// How much of the slower, safer return applies.
    pub recovery: f64,
}

impl Earthwork {
    pub fn check(&self, widest_throw: f64) -> Result<(), AjianError> {
        let p = self;
        let ok = within(p.recovery, 0., 1.)
            && (1..=8).contains(&p.cycles)
            && within(p.distance, -0.192, 0.204)
            && p.turn.abs() <= 43.
            && (p.cycles > 1 || p.turn == 0. && p.distance == 0.)
            && within(p.throw, 16., widest_throw)
            && within(p.reach, 0.76, 1.125)
            && within(p.load, 0.14, 1.1)
            && within(p.width, 0.231, 0.368)
            && within(p.stagger, 0.26, 0.469)
            && within(p.tempo, 0.73, 1.354)
            && (p.spacing == 0. || within(p.spacing, 0.353, 0.469))
            && within(p.handle, 0.956, 1.116)
            && within(p.life, 0., 1.3)
            && within(p.hz, 30., 120.);
        if ok {
            Ok(())
        } else {
            refuse("Shovel setting outside range")
        }
    }
    pub fn snow(&self) -> bool {
        self.kind == Kind::Snow
    }
    /// The stroke before which the feet move.
    fn step(&self) -> usize {
        if self.turn.abs() + self.distance.abs() > 0.006 {
            self.cycles.div_ceil(2)
        } else {
            0
        }
    }
}

pub(in crate::stride) struct Digging {
    pub p: Earthwork,
    pub clock: Clock,
    pub stance: Stance,
    /// 1 with the left foot in front.
    pub sign: f64,
    pub spacing: f64,
    height: f64,
    bend: f64,
    /// Scoops done. The drive into the soil keeps its pace, while the lift
    /// and the return share the rest of the time.
    pub phase: Col,
    knots: [f64; 10],
    chest: Col,
    hips: Col,
    heel: Col,
}

/// `longer` stretches the two half strokes around a step of the feet.
fn stand(p: &Earthwork, clock: &Clock, sign: f64, heel: &[f64], longer: [f64; 2]) -> Stance {
    let step = p.step();
    let around = (step > 0 && step < clock.n).then(|| {
        let own = [clock.period[2 * step - 1], clock.period[2 * step]];
        let open = [0.868, 0.704];
        [0, 1].map(|k| mix(own[k], open[k] / p.tempo, p.recovery) * longer[k])
    });
    plant(
        clock,
        &clock.t,
        &Plan {
            sign,
            width: p.width,
            stagger: p.stagger,
            heel,
            step,
            around,
            turn: p.turn * RAD,
            distance: p.distance,
            outward: 0.17,
        },
    )
}

impl Digging {
    pub fn new(p: Earthwork) -> Self {
        let snow = p.snow();
        let fitted = group("earth").arr("calibration").row(usize::from(snow));
        let [period, hand, height, bend] = [0, 1, 2, 3].map(|k| fitted[k]);
        let share = if snow { 0.571 } else { 0.517 };
        let time = period * (0.917 + 0.138 * p.load);
        let extra = p.recovery * if snow { 0.115 } else { 0.251 };
        let clock = Clock::new(&Pace {
            tool: None,
            count: p.cycles,
            hz: p.hz,
            tempo: p.tempo,
            life: p.life,
            seed: p.seed,
            step: p.step(),
            change: 0.89,
            strokes: Some([time * share, time * (1. - share) + extra]),
            start: 0.265,
            end: 0.38,
        });
        let eased = Pchip::new(
            &[0., 0.38, 0.5, 0.61, 0.741, 0.898, 1.],
            &[0., 0.38, 0.5, 0.621, 0.783, 0.918, 1.],
        );
        let weight = p.recovery * if snow { 0.73 } else { 1. };
        let phase = clock.col(|i| {
            let phase = 0.5 * (clock.i[i] as f64 + clock.u[i]);
            let whole = phase.floor();
            mix(phase, whole + eased.eval(phase - whole), weight)
        });
        let sign = if p.front == Side::Left { 1. } else { -1. };
        let mut knots = [
            0., 0.092, 0.241, 0.384, 0.481, 0.632, 0.739, 0.812, 0.927, 1.,
        ];
        knots[8] += 0.022 * p.recovery;
        let stance = stand(&p, &clock, sign, &vec![0.; clock.len()], [1.; 2]);
        let mut a = Self {
            sign,
            spacing: or(p.spacing, hand),
            height,
            bend: limit(bend, 42., 66., 1.),
            phase,
            knots,
            chest: vec![],
            hips: vec![],
            heel: vec![],
            stance,
            clock,
            p,
        };
        a.chest = a.wave(
            [
                0.055, 0., 0.345, 0.917, 1., 0.641, 0.28, 0.131, 0.107, 0.055,
            ],
            0.055,
        );
        a.hips = a.wave(
            [
                0.164, 0.11, 0.526, 0.861, 1., 0.614, 0.248, 0.093, 0.081, 0.164,
            ],
            0.102,
        );
        let heel: Col = a.hips.iter().map(|v| 0.172 * v).collect();
        a.heel = smooth(&heel, 0.052 * a.p.hz);
        a.plant_again([1.; 2]);
        a
    }

    pub fn plant_again(&mut self, longer: [f64; 2]) {
        self.stance = stand(&self.p, &self.clock, self.sign, &self.heel, longer);
    }

    /// A curve through ten values per scoop, read `dt` seconds early.
    fn wave(&self, values: [f64; 10], dt: f64) -> Col {
        let n = self.clock.n;
        let mut grid = vec![-0.21];
        let mut y = vec![values[0]];
        for k in 0..n {
            grid.extend(self.knots[..9].iter().map(|v| v + k as f64));
            y.extend(&values[..9]);
        }
        grid.extend([n as f64, n as f64 + 0.19]);
        y.extend([values[9]; 2]);
        let curve = Pchip::new(&grid, &y);
        let track: Col = self.phase.iter().map(|&p| curve.eval(p)).collect();
        ahead(&track, self.p.hz, dt, 0.037)
    }

    /// The frame nearest to a phase of one scoop.
    pub fn frame_of(&self, scoop: usize, u: f64) -> usize {
        let mut best = (0, f64::INFINITY);
        for (i, p) in self.phase.iter().enumerate() {
            let gap = (p - scoop as f64 - u).abs();
            if gap < best.1 {
                best = (i, gap);
            }
        }
        best.0
    }
}

/// The path of the shovel, and the hands on it.
pub(in crate::stride) struct Spade {
    pub top: Vec<Vec3>,
    pub base: Vec<Vec3>,
    pub rot: Vec<Mat3>,
    pub axis: Vec<Vec3>,
    /// 0 over the soil, 1 at the throw.
    pub swing: Col,
    pub lane: Col,
    pub requests: [Request; 2],
}

pub(in crate::stride) fn handle(a: &Digging) -> Spade {
    let (p, s, snow, long) = (&a.p, a.sign, a.p.snow(), a.p.handle);
    let n = a.clock.len();
    let wave = |v| a.wave(v, 0.);
    let swing = wave([0., 0.036, 0.012, -0.051, -0.086, 0.118, 0.72, 1., 0.19, 0.]);
    let tip = wave([
        0.008, 0.021, 0.041, 0., -0.027, 0.065, 0.277, 0.912, 0.302, 0.008,
    ]);
    let aside = wave([
        0.186, 0.181, 0.202, 0.216, 0.224, 0.215, 0.16, 0.165, 0.194, 0.186,
    ]);
    let (alpha, mut forward, level) = if snow {
        (
            wave([40., 41., 37., 32., 30., 24., 11., 6., 29., 40.]),
            wave([
                0.136, 0.089, 0.236, 0.454, 0.481, 0.246, 0.16, 0.178, 0.159, 0.136,
            ]),
            wave([
                0.818, 0.846, 0.769, 0.678, 0.634, 0.693, 0.854, 1.024, 0.843, 0.818,
            ]),
        )
    } else {
        (
            wave([58., 62., 56., 43., 32., 23., 11., 7., 37., 58.]),
            wave([
                0.268, 0.271, 0.296, 0.298, 0.207, 0.116, 0.133, 0.162, 0.215, 0.268,
            ]),
            wave([
                1.097, 1.182, 1.046, 0.819, 0.635, 0.761, 0.91, 1.056, 1.037, 1.097,
            ]),
        )
    };
    // The snow blade runs along the ground before it rises.
    let touch = wave([0.02, 0., 0.823, 1., 1., 0.017, 0., 0., 0., 0.02]);
    if !snow {
        // Room for the upper hand to lower the shaft while the chest pitches
        // forward. In a short stance a long handle would fold the elbow.
        let room = limit(
            0.072 + 0.427 * (long - 1.035) + 0.178 * (0.954 - p.reach),
            0.055,
            0.118,
            0.005,
        );
        let when = wave([0., 0.16, 0.927, 0.972, 0.467, 0.037, 0., 0., 0., 0.]);
        for (f, w) in forward.iter_mut().zip(when) {
            *f += room * w;
        }
    }
    let (aim, wide, lift) = (
        a.clock.vary(0, 0.),
        a.clock.vary(1, 0.),
        a.clock.vary(3, 0.),
    );
    let hand = || Request {
        center: Vec::with_capacity(n),
        axis: Vec::with_capacity(n),
        inward: Vec::with_capacity(n),
        guide: Vec::with_capacity(n),
        bend: 0.256,
        smooth: 0.023,
        tilt: -0.345,
    };
    let mut out = Spade {
        top: vec![],
        base: vec![],
        rot: vec![],
        axis: vec![],
        swing,
        lane: vec![],
        requests: [hand(), hand()],
    };
    let half = if snow { 0.194 } else { 0.112 };
    let corners = [
        [-half, -0.223, 0.039],
        [-half, -0.005, -0.012],
        [half, -0.223, 0.039],
        [half, -0.005, -0.012],
    ];
    for i in 0..n {
        let g = a.chest[i];
        let (h, axes) = (a.stance.h[i], &a.stance.axes[i]);
        let reach = p.reach * (1. + 0.025 * wide[i]);
        let tilt = if snow { tip[i] * 0.81 } else { tip[i] };
        let beta = (-0.043 + 0.749 * p.load * 0.07) * g;
        let bearing = (-31. - 4.1 * g - p.throw * out.swing[i] + 1.832 * aim[i]) * RAD * s;
        let turn = ry(h + bearing);
        let shaft = limit(alpha[i] * RAD + beta, 0.082, 1.21, 0.02);
        let up = mv(&turn, [0., shaft.sin(), -shaft.cos()]);
        let rack = mv(&turn, EX);
        let frame = tr(&[rack, up, unit(cross(rack, up))]);
        let rot = mul_mat(&frame, &ry(-s * tilt));
        // The lowest corner of the blade meets the floor: heel and tip touch
        // at different times as the load tips.
        let floor = corners
            .map(|c| -mv(&rot, c)[1])
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
            + 0.003;
        let needed = floor + long * up[1];
        let mut y = level[i] + 0.014 * lift[i] * (0.92 - g) + 0.075 * a.stance.hop[i];
        if snow {
            y = mix(y, needed - 0.031, touch[i]);
        }
        y = needed + 0.012 * softplus((y - needed) / 0.012);
        let top = add(
            a.stance.moved[i],
            mv(axes, [s * aside[i], y, forward[i] * reach]),
        );
        let lane = bearing + 32. * RAD * s;
        for (side, c) in [-1., 1.].into_iter().zip(&mut out.requests) {
            if side == -s {
                // From below, thumb towards the blade.
                let away = ry(h + 0.611 * lane);
                c.center.push(sub(top, scale(up, a.spacing)));
                c.axis.push(unit(scale(up, -1.)));
                c.inward.push(mv(&away, [-0.613 * side, 0.824, 0.13]));
                c.guide
                    .push(mv(&away, [0.921 * side, -0.707 - 0.094 * g, -0.83]));
            } else {
                // On the crossbar at the end of the handle.
                c.center.push(top);
                c.axis.push(unit(scale(mv(&rot, EX), -side)));
                c.inward
                    .push(mv(&ry(h - 0.244 * s), [-0.32 * side, -0.823, -0.337]));
                c.guide
                    .push(mv(axes, [0.865 * side, -0.321 - 0.21 * g, -1.031]));
            }
        }
        out.top.push(top);
        out.base.push(sub(top, scale(up, long)));
        out.rot.push(rot);
        out.axis.push(up);
        out.lane.push(lane);
    }
    out
}

pub(in crate::stride) fn posture(a: &Digging, spade: &Spade) -> Trunk {
    let (p, s, snow, hz) = (&a.p, a.sign, a.p.snow(), a.p.hz);
    let (t, n) = (&a.clock.t, a.clock.len());
    let u = body_response(
        &guesses(&spade.requests),
        &a.stance.feet,
        &a.stance.h,
        hz,
        Source::Trained,
    );
    let term = |x: &Col, d: f64| -> Col {
        let level = mean(x);
        x.iter()
            .map(|x| limit(x - level, -d, d, 0.081 * d))
            .collect()
    };
    let (shift, lower, advance) = (
        term(&u.shift, 0.074),
        term(&u.lower, 0.092),
        term(&u.advance, 0.094),
    );
    let (lean, lean_hips) = (term(&u.lean, 16.), term(&u.lean, 18.));
    let (pelvis, twist) = (term(&u.pelvis, 24.), term(&u.twist, 22.));
    let (slope, side) = (term(&u.slope, 9.1), term(&u.side, 11.));
    let throw = ahead(&spade.swing, hz, 0.124, 0.071);
    let bias = a.stance.bias(t, 0.081);
    let scale_load = 0.69 + 0.31 * p.load;
    let drop = a.height * (0.712 + 0.235 * p.load);
    let mut out = Trunk::empty(n);
    for i in 0..n {
        let (g, k, throw) = (a.chest[i], a.hips[i], throw[i]);
        let breathe =
            (0.7 * (t[i] * 3.24).sin() + 0.3 * (2.4 * t[i] + 0.5 * p.seed as f64).cos()) * p.life;
        let mut z = (-0.024 + 0.113 * k) + 0.424 * advance[i];
        if snow {
            z += 0.059 * k;
        }
        let local = [
            s * (0.017 - 0.056 * k - 0.043 * throw) + 0.428 * shift[i],
            0.871 - drop * k - 0.173 * lower[i] + 0.004 * breathe,
            z,
        ];
        let stood = add(a.stance.moved[i], mv(&a.stance.axes[i], local));
        out.nominal.push(add(stood, scale(bias[i], p.recovery)));
        let pitch =
            (21. + (0.775 * a.bend - 5.2) * g * scale_load + 2.13 * breathe + 0.313 * lean[i]
                - 4.55 * throw)
                * RAD;
        out.pitch.push(if snow { pitch + 0.079 } else { pitch });
        out.hip_pitch
            .push(RAD * (10.6 + 26. * k + 0.184 * lean_hips[i] - 5.21 * throw));
        out.turn
            .push(RAD * (s * (17. + 3. * k - 0.515 * throw * p.throw) + 0.396 * pelvis[i]));
        out.twist
            .push(RAD * (s * (28. - 3. * g - 0.911 * throw * p.throw) + 0.39 * twist[i]));
        out.roll
            .push(RAD * (s * (8.1 + 9.7 * g - 7.521 * throw) + 0.21 * slope[i] + 1.02 * breathe));
        out.hip_roll
            .push(RAD * s * (3.6 + 1.8 * k - 3.7 * throw) + 0.004 * breathe);
        out.side
            .push(RAD * (-s * (4.4 + 1.8 * k + 6.1 * throw) + 0.411 * side[i]));
    }
    let target: Vec<Vec3> = spade
        .base
        .iter()
        .zip(&spade.axis)
        .map(|(&b, &axis)| add(b, scale(axis, 0.06)))
        .collect();
    out.target = ahead3(&target, hz, 0.129, 0.147);
    for p in &mut out.target {
        p[1] += 0.164;
    }
    out
}

pub(in crate::stride) fn balance(a: &Digging, spade: &Spade, trunk: &Trunk) -> (Vec<Vec3>, World) {
    trunk.balance(&Task {
        t: &a.clock.t,
        hz: a.p.hz,
        seed: a.p.seed,
        sign: a.sign,
        stance: &a.stance,
        lane: &spade.lane,
        chest: &a.chest,
        requests: &spade.requests,
    })
}

pub(in crate::stride) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Earthwork::deserialize(cfg).map_err(|e| AjianError::Message(e.to_string()))?;
    p.check(48.)?;
    let a = Digging::new(p);
    let spade = handle(&a);
    let (root, r) = balance(&a, &spade, &posture(&a, &spade));
    let first = if a.p.snow() { "前推" } else { "入地" };
    let events = (0..a.clock.n).flat_map(|k| {
        [(0.39, first), (0.62, "提起"), (0.788, "转腕卸下")]
            .map(|(u, name)| (name.to_owned(), interp(k as f64 + u, &a.phase, &a.clock.t)))
    });
    let events = cues(events);
    let scene = soil_scene::stage(&a, &spade);
    Ok(super::respond(&root, &r, a.p.hz, events, scene))
}
