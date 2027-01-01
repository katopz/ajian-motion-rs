//! `movement/stride/phase.py`: the stride clock, and the fitted harmonic
//! tables read at a real-valued speed.

use super::kernels::{combine, Held};
use super::signal::{
    gradient, harmonics, integrate, interpolate, time_noise, Ends, PchipTable, Spline,
};
use super::state::{Col, Gait, GaitKind, State};
use super::vectors::{add, ease, leg, mix, ry, smooth, sub, turned, RAD};
use super::weights::group;
use super::Detail;
use super::{inference, running, sprint, steering, variation};
use crate::format::AjianError;
use crate::linalg::Vec3;
use crate::rng::Generator;
use crate::scipy_interp::Pchip;
use std::sync::OnceLock;

pub struct PhaseModel {
    /// Speed knots, m/s.
    pub v: Vec<f64>,
    tempo: Pchip,
    /// Harmonic coefficients, one flat `(2h + 1) x channels` row per speed.
    mean: Spline,
    stats: PchipTable,
    pub channels: &'static [String],
    modes: &'static [f64],
    mode_count: usize,
    harmonics: usize,
    softness: Vec<f64>,
}

/// How much of the shared random fluctuation a channel accepts.
fn softness(key: &str) -> f64 {
    const STIFF: [&str; 9] = [
        "_az", "_ay", "_knee", "_alpha", "_side", "_footp", "_footy", "_ax", "_pole",
    ];
    if STIFF.iter().any(|end| key.ends_with(end)) {
        0.07
    } else if ["depth", "height", "sway"].contains(&key) {
        0.16
    } else {
        0.82
    }
}

pub fn phase_model(running: bool) -> &'static PhaseModel {
    static MODELS: [OnceLock<PhaseModel>; 2] = [OnceLock::new(), OnceLock::new()];
    MODELS[running as usize].get_or_init(|| {
        let d = group(if running { "run" } else { "walk" });
        let v = d.vec("velocity").to_vec();
        let natural = d.arr("natural");
        let first: Vec<f64> = (0..v.len()).map(|i| natural.row(i)[0]).collect();
        let channels = d.text("channels");
        let modes = d.arr("modes");
        PhaseModel {
            tempo: Pchip::new(&v, &first),
            mean: Spline::new(&v, d.vec("coeff"), Ends::Natural),
            stats: PchipTable::new(&v, &natural.data),
            channels,
            modes: &modes.data,
            mode_count: modes.len0(),
            harmonics: (d.arr("coeff").shape[1] - 1) / 2,
            softness: channels.iter().map(|k| softness(k)).collect(),
            v,
        }
    })
}

impl PhaseModel {
    pub fn clip(&self, v: f64) -> f64 {
        v.clamp(self.v[0], self.v[self.v.len() - 1])
    }

    /// Steps per minute. The caller clips `v`.
    pub fn tempo(&self, v: f64) -> f64 {
        self.tempo.eval(v)
    }

    /// The fitted mean of every channel, frame by frame.
    pub fn average(&self, v: &[f64], phase: &[f64]) -> Vec<Col> {
        let mut held = Held::new();
        v.iter()
            .zip(phase)
            .map(|(v, phase)| {
                let table = held.get(self.clip(*v), |v| self.mean.eval(v));
                combine(&harmonics(*phase, self.harmonics), table)
            })
            .collect()
    }

    /// `evaluate`: rows of channels, and rows of step statistics.
    fn evaluate(
        &self,
        velocity: &[f64],
        phase: &[f64],
        seq: &mut Generator,
        variation: f64,
    ) -> (Vec<Col>, Vec<Col>) {
        // Multi-step fluctuations couple the shoulders, arms and trunk.
        let modes: Vec<Col> = (0..self.mode_count)
            .map(|k| {
                let grain = 1.27 + 0.33 * (k % 4) as f64;
                time_noise(phase, seq, grain, 0.64, 0.33 * k as f64)
            })
            .collect();
        let mut held = Held::new();
        (0..phase.len())
            .map(|f| {
                let (table, stats): &(Col, Col) = held.get(self.clip(velocity[f]), |v| {
                    (self.mean.eval(v), self.stats.eval(v))
                });
                let mut row = combine(&harmonics(phase[f], self.harmonics), table);
                if variation != 0.0 {
                    let h = harmonics(phase[f], 3);
                    let w: Col = modes
                        .iter()
                        .flat_map(|m| h.iter().map(|h| h * m[f]))
                        .collect();
                    let dv = combine(&w, self.modes);
                    for (j, x) in row.iter_mut().enumerate() {
                        *x += dv[j] * self.softness[j] * variation;
                    }
                }
                (row, stats.clone())
            })
            .unzip()
    }
}

fn refuse<T>(text: &str) -> Result<T, AjianError> {
    Err(AjianError::Message(text.into()))
}

/// `Gait.checked` and the clock of `Timeline.__init__`; every movement
/// column starts at zero.
pub fn begin(p: Gait) -> Result<State, AjianError> {
    if !(0.45..=90.0).contains(&p.seconds) {
        return refuse("Choose a valid gait and duration");
    }
    if !(24.0..=180.0).contains(&p.hz) || !(0.82..=1.23).contains(&p.tempo) {
        return refuse("Frame rate or cadence out of range");
    }
    if p.course
        .as_ref()
        .is_some_and(|c| !(0.0..=1.0).contains(&c.sharp))
    {
        return refuse("Sharpness must be in [0,1]");
    }
    Ok(clock(p))
}

/// Allocate a clock after the controller has validated its own duration.
pub(super) fn clock(p: Gait) -> State {
    let pad = (p.pad * p.hz) as usize;
    let last = (p.seconds * p.hz).round_ties_even() as i64 + pad as i64;
    let t: Col = (-(pad as i64)..=last).map(|i| i as f64 / p.hz).collect();
    let n = t.len();
    let zero = || vec![0.0; n];
    State {
        detail: Detail::Full,
        seed: Generator::from_seed(p.seed),
        dt: 1.0 / p.hz,
        pad,
        window: pad..n - pad,
        v: interpolate(&t, &p.speeds, p.speed),
        s: zero(),
        heading: zero(),
        heading_speed: zero(),
        heading_slow: zero(),
        path: vec![[0.0; 3]; n],
        runs: zero(),
        pace_v: zero(),
        cad: zero(),
        phi: zero(),
        tau: zero(),
        route_length: 0.0,
        stats: vec![],
        y: Default::default(),
        ratio: zero(),
        prediction_shift: vec![],
        power: None,
        sprint: Default::default(),
        strength: zero(),
        h: zero(),
        r: vec![crate::rig::IDENTITY; n],
        sway: zero(),
        depth: zero(),
        vertical: zero(),
        root: vec![[0.0; 3]; n],
        propel: zero(),
        walkweight: vec![1.0; n],
        armlife: vec![1.0; n],
        armrest: None,
        extra_lean: zero(),
        extra_side: zero(),
        extra_yaw: zero(),
        extra_roll: zero(),
        pose_lead: zero(),
        gaze_lead: zero(),
        bias: zero(),
        add_hip_pitch: zero(),
        tilt_corr: zero(),
        upper_swing: zero(),
        eyes: zero(),
        arms_turn: None,
        outside: None,
        applied_bank: None,
        arm_bank: None,
        rest_signal: None,
        head_idle: zero(),
        desired: zero(),
        ramps: vec![],
        stops: vec![],
        lean_w: zero(),
        lean_f: zero(),
        lean_rib: zero(),
        low_hip: zero(),
        forward_support: zero(),
        t,
        p,
    }
}

/// `Timeline(settings)`: one gait at a smooth pace, turning along `angles`.
pub fn timeline(p: Gait) -> Result<State, AjianError> {
    timeline_at(p, &[])
}
pub(super) fn timeline_at(p: Gait, cadence: &[[f64; 2]]) -> Result<State, AjianError> {
    with_phase(p, cadence, |_| {})
}
pub(super) fn with_phase(
    p: Gait,
    cadence: &[[f64; 2]],
    adjust: impl FnOnce(&mut State),
) -> Result<State, AjianError> {
    let mut a = begin(p)?;
    angular(&mut a);
    phase_profile(&mut a, cadence);
    adjust(&mut a);
    decode(&mut a);
    if !a.p.angles.is_empty() && span(&a.heading) > 1.0e-6 {
        if !a.p.is_skill() {
            check_turn_rate(&a)?;
        }
        steering::learned_turn(&mut a);
    }
    Ok(a)
}

/// `np.ptp`.
pub fn span(x: &[f64]) -> f64 {
    peak(x) - x.iter().copied().fold(f64::INFINITY, f64::min)
}

/// `np.max`.
pub fn peak(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn angular(a: &mut State) {
    let turns = interpolate(&a.t, &a.p.angles, a.p.heading);
    a.heading = turns.iter().map(|h| h * RAD).collect();
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, 0.095 * a.p.hz);
    let x = integrate(&a.col(|i| a.v[i] * a.heading[i].sin()), &a.t);
    let z = integrate(&a.col(|i| a.v[i] * a.heading[i].cos()), &a.t);
    let origin: Vec3 = [x[a.pad], 0.0, z[a.pad]];
    a.path = (0..a.n()).map(|i| sub([x[i], 0.0, z[i]], origin)).collect();
    let s = integrate(&a.v, &a.t);
    a.s = s.iter().map(|v| v - s[a.pad]).collect();
}

/// The two models with their blend weight, walking first; an unused one is
/// skipped (and draws no noise).
fn active_models(runs: &[f64]) -> impl Iterator<Item = (&'static PhaseModel, Col)> {
    let walk: Col = runs.iter().map(|r| 1.0 - r).collect();
    [(false, walk), (true, runs.to_vec())]
        .into_iter()
        .filter(|(_, w)| peak(w) >= 1e-8)
        .map(|(f, w)| (phase_model(f), w))
}

fn phase_profile(a: &mut State, cadence: &[[f64; 2]]) {
    a.runs = match a.p.gait {
        GaitKind::Walk => vec![0.0; a.n()],
        GaitKind::Run | GaitKind::Sprint => vec![1.0; a.n()],
        GaitKind::Mix => a.col(|i| ease(a.v[i], 1.73, 2.29)),
    };
    a.pace_v = a.col(|i| a.v[i].max(0.63));
    let mut c = vec![0.0; a.n()];
    for (m, w) in active_models(&a.runs) {
        for i in 0..c.len() {
            c[i] += m.tempo(m.clip(a.pace_v[i])) * w[i];
        }
    }
    if a.p.gait == GaitKind::Sprint || !a.p.burst.is_empty() {
        let ask = sprint::request(&a.p, &a.t, &a.v);
        for i in 0..c.len() {
            c[i] = mix(c[i], sprint_cadence(a.pace_v[i]), 0.44 * ask[i]);
        }
    }
    let fast = time_noise(&a.t, &mut a.seed, 0.93, 0.009, 0.0);
    let slow = time_noise(&a.t, &mut a.seed, 2.12, 0.007, 0.0);
    a.cad = a.col(|i| c[i] * a.p.tempo * (1.0 + a.p.life * (fast[i] + slow[i])));
    if !cadence.is_empty() {
        for (x, k) in a
            .cad
            .iter_mut()
            .zip(super::signal::interpolate(&a.t, cadence, 1.))
        {
            *x *= k;
        }
    }
    let phi = integrate(&a.col(|i| a.cad[i] / 120.0), &a.t);
    let lead = if a.p.left_lead { 0.5 } else { 0.0 };
    a.phi = a.col(|i| phi[i] - phi[a.pad] + a.p.phase + lead);
}

/// Steps per minute of a steady, noiseless `p` at tempo 1: `phase_profile`
/// for one constant speed.
pub fn cadence(p: &Gait) -> f64 {
    let v = p.speed.max(0.63);
    let model = phase_model(p.gait != GaitKind::Walk);
    let steps = model.tempo(model.clip(v));
    match p.gait {
        GaitKind::Sprint => {
            let ask = sprint::request(p, &[0.0], &[p.speed])[0];
            mix(steps, sprint_cadence(v), 0.44 * ask)
        }
        _ => steps,
    }
}

/// Steps per minute of a committed sprint.
pub fn sprint_cadence(v: f64) -> f64 {
    super::signal::interp(
        v,
        &[2.65, 3.65, 4.5, 5.45, 6.54],
        &[179.0, 193.0, 201.0, 208.0, 218.0],
    )
}

/// `Timeline.decode`: every channel of the current clock, then `prepare`.
pub fn decode(a: &mut State) {
    let (n, width) = (a.n(), phase_model(false).channels.len());
    let mut features = vec![vec![0.0; width]; n];
    let mut stats = vec![vec![0.0; 8]; n];
    for (m, w) in active_models(&a.runs) {
        let (x, s) = m.evaluate(&a.pace_v, &a.phi, &mut a.seed, a.p.life);
        for i in 0..n {
            for (o, x) in features[i].iter_mut().zip(&x[i]) {
                *o += w[i] * x;
            }
            for (o, s) in stats[i].iter_mut().zip(&s[i]) {
                *o += w[i] * s;
            }
        }
    }
    a.y = super::state::Channels::from_rows(phase_model(false).channels, &features);
    a.ratio = a.col(|i| a.pace_v[i] * 120.0 / a.cad[i] / leg() / stats[i][5].max(0.15));
    a.stats = stats;
    if a.p.predict {
        inference::prediction(a);
    }
    if a.p.kinetic() && peak(&a.runs) > 0.0 {
        running::kinetic(a);
    }
    let driven = a.p.gait == GaitKind::Sprint || !a.p.burst.is_empty();
    if driven {
        sprint::stride(a);
    }
    if driven || a.p.variation.is_some() {
        variation::sample(a);
    }
    prepare(a);
    if a.p.course.is_some() {
        steering::learned_turn(a);
    }
    if driven {
        sprint::align_trunk(a);
    }
}

pub(super) fn prepare(a: &mut State) {
    let leg = leg();
    a.h = a.heading_slow.clone();
    a.r = a.h.iter().map(|h| ry(*h)).collect();
    a.sway = a.col(|i| a.y["sway"][i] * leg);
    a.depth = a.col(|i| a.y["depth"][i] * leg);
    a.vertical = a.col(|i| a.y["height"][i] * leg);
    a.root = (0..a.n())
        .map(|i| add(a.path[i], turned(&a.r[i], a.sway[i], 0.0, a.depth[i])))
        .collect();
    a.propel = gradient(&a.v, &a.t);
    let n = a.n();
    a.walkweight = vec![1.0; n];
    a.armlife = vec![1.0; n];
    for column in [
        &mut a.extra_lean,
        &mut a.extra_side,
        &mut a.extra_yaw,
        &mut a.extra_roll,
        &mut a.pose_lead,
        &mut a.gaze_lead,
        &mut a.bias,
        &mut a.add_hip_pitch,
        &mut a.tilt_corr,
        &mut a.upper_swing,
        &mut a.eyes,
    ] {
        *column = vec![0.0; n];
    }
}

/// Refuse near-instant changes of direction: the body needs a fraction of a
/// stride to move its weight before the next planted step.
pub fn check_turn_rate(a: &State) -> Result<(), AjianError> {
    let fast = a.window.clone().any(|i| {
        let rate = a.heading_speed[i].abs();
        rate > 3.13 || rate * a.v[i] > 9.3
    });
    if fast {
        return refuse("Spread this turn over more distance, reduce the angle, or slow down.");
    }
    Ok(())
}
