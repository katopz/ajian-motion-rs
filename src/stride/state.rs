//! The one mutable bag every stride module reads and writes: upstream's
//! `Timeline` / `CourseTime` instance. An attribute upstream probes with
//! `hasattr` is an `Option` here. Columns are `Vec<f64>` over the padded
//! clock (two seconds before and after the clip).

use super::events::Event;
use super::vectors::World;
use super::Detail;
use crate::linalg::{Mat3, Vec3};
use crate::rng::Generator;
use std::collections::HashMap;
use std::ops::Range;

pub type Col = Vec<f64>;

/// Named columns: `a.y`, `a.sprint`, `a.rest_signal`, a ramp's `M`/`P`.
#[derive(Clone, Default)]
pub struct Channels(HashMap<String, Col>);

impl Channels {
    /// `dict(zip(names, table.T))` from row-major rows.
    pub fn from_rows(names: &[String], rows: &[Vec<f64>]) -> Self {
        Channels(
            names
                .iter()
                .enumerate()
                .map(|(j, k)| (k.clone(), rows.iter().map(|r| r[j]).collect()))
                .collect(),
        )
    }

    pub fn get(&self, key: &str) -> Option<&Col> {
        self.0.get(key)
    }

    pub fn set(&mut self, key: &str, value: Col) {
        self.0.insert(key.to_string(), value);
    }

    /// Replace every value of `key` by `f(frame, old)`.
    pub fn edit(&mut self, key: &str, f: impl Fn(usize, f64) -> f64) {
        let column = self
            .0
            .get_mut(key)
            .unwrap_or_else(|| panic!("no channel {key}"));
        for (i, v) in column.iter_mut().enumerate() {
            *v = f(i, *v);
        }
    }
}

impl std::ops::Index<&str> for Channels {
    type Output = Col;
    fn index(&self, key: &str) -> &Col {
        self.0
            .get(key)
            .unwrap_or_else(|| panic!("no channel {key}"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GaitKind {
    Walk,
    Run,
    Sprint,
    Mix,
}

/// Which learned channels to add to the phase tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Runner {
    #[cfg(feature = "skills-move")]
    Raw,
    #[cfg(feature = "skills-move")]
    Field,
    Kinetic,
}

/// `phase.Gait`, with the extra fields of `course.Course` in `course`.
#[derive(Clone, Debug)]
pub struct Gait {
    pub runner: Runner,
    pub predict: bool,
    #[cfg(feature = "skills-move")]
    pub skill: bool,
    pub seconds: f64,
    pub speed: f64,
    pub hz: f64,
    /// Seconds solved before and after the clip, where the filters settle.
    pub pad: f64,
    pub gait: GaitKind,
    pub seed: u64,
    pub life: f64,
    pub tempo: f64,
    pub phase: f64,
    pub left_lead: bool,
    pub arm: f64,
    pub stride_width: f64,
    pub heading: f64,
    pub speeds: Vec<[f64; 2]>,
    pub angles: Vec<[f64; 2]>,
    pub effort: f64,
    pub burst: Vec<[f64; 2]>,
    pub power_gain: f64,
    pub variation: Option<f64>,
    pub bank: f64,
    pub fist: f64,
    pub course: Option<Course>,
}

#[derive(Clone, Debug)]
pub struct Course {
    /// `(target pace, hold time)`.
    pub levels: Vec<[f64; 2]>,
    /// `(path fraction, heading in degrees)`.
    pub turns: Vec<[f64; 2]>,
    pub sharp: f64,
    pub stance: f64,
    pub pickup: f64,
    pub brake: f64,
    pub readiness: f64,
}

impl Gait {
    pub fn is_skill(&self) -> bool {
        #[cfg(feature = "skills-move")]
        {
            self.skill
        }
        #[cfg(not(feature = "skills-move"))]
        {
            false
        }
    }

    pub fn kinetic(&self) -> bool {
        matches!(self.runner, Runner::Kinetic)
    }

    pub fn arm_field(&self) -> bool {
        #[cfg(feature = "skills-move")]
        {
            self.runner != Runner::Raw
        }
        #[cfg(not(feature = "skills-move"))]
        {
            true
        }
    }
}

impl Default for Gait {
    fn default() -> Self {
        Gait {
            runner: Runner::Kinetic,
            predict: true,
            #[cfg(feature = "skills-move")]
            skill: false,
            seconds: 5.0,
            speed: 1.18,
            hz: 60.0,
            pad: 2.0,
            gait: GaitKind::Walk,
            seed: 244,
            life: 0.85,
            tempo: 1.0,
            phase: 0.12,
            left_lead: false,
            arm: 1.0,
            stride_width: 1.0,
            heading: 0.0,
            speeds: vec![],
            angles: vec![],
            effort: 0.0,
            burst: vec![],
            power_gain: 1.0,
            variation: None,
            bank: 1.0,
            fist: 0.0,
            course: None,
        }
    }
}

/// `course.ramp`'s namespace plus what later passes hang on it. Fields below
/// the marker exist once a stop owns the ramp (`hasattr(r, "tm")`).
#[derive(Clone, Default)]
pub struct Ramp {
    pub way: f64,
    pub lo: f64,
    pub hi: f64,
    pub v0: f64,
    pub v1: f64,
    pub t1: f64,
    pub tc: f64,
    pub lag: f64,
    pub dt: f64,
    /// 69 rows of 8.
    pub curve: Vec<Vec<f64>>,
    /// 47 rows of 21.
    pub raw: Vec<Vec<f64>>,
    pub drive: f64,
    pub gate: Col,
    pub p: Channels,
    // -- owned by a stop --
    /// `hasattr(r, "tm")`.
    pub stopped: bool,
    pub tm: f64,
    pub k: f64,
    /// Support side, -1 left or 1 right.
    pub s: f64,
    pub m: Channels,
    pub d: Col,
    pub walk: Channels,
}

/// `before` and `after` index `State::ramps`.
#[derive(Clone, Default)]
pub struct Stop {
    pub before: Option<usize>,
    pub after: Option<usize>,
    pub at: f64,
    pub pos: Vec3,
    pub h: f64,
    pub travel: f64,
    pub sign: f64,
    pub width: f64,
    pub bias: f64,
    pub warm: f64,
    pub redirect: f64,
    pub breakin: Col,
    pub launch: Col,
    pub engage: Option<Col>,
}

/// `foot_plan`'s dict, one per side.
#[derive(Clone, Default)]
pub struct Foot {
    pub ank: Vec<Vec3>,
    pub p: Col,
    pub toe: Col,
    pub yaw: Col,
    pub anchor: Vec<Vec3>,
    pub phase: Col,
    pub lock: Col,
    pub lift: Col,
    pub bend: Col,
    pub pole: Col,
    /// Set by a route's `shoe`.
    pub explicit: Option<Col>,
    #[cfg(feature = "skills-move")]
    pub terrain: Option<GroundContact>,
}

/// The part of an ankle's support that changes with the local ground plane.
#[cfg(feature = "skills-move")]
#[derive(Clone, Default)]
pub struct GroundContact {
    pub relative_pitch: Col,
    pub roughness: Col,
    pub gradient: Col,
    pub flexion_keep: Col,
    pub y_under: Col,
    pub newbend: Col,
}

pub struct State {
    pub p: Gait,
    pub detail: Detail,
    /// `a.seed`: one generator, drawn from in call order across all modules.
    pub seed: Generator,
    pub dt: f64,
    pub pad: usize,
    pub window: Range<usize>,
    pub t: Col,
    pub v: Col,
    pub s: Col,
    /// Radians.
    pub heading: Col,
    pub heading_speed: Col,
    pub heading_slow: Col,
    pub path: Vec<Vec3>,
    pub runs: Col,
    pub pace_v: Col,
    pub cad: Col,
    pub phi: Col,
    pub tau: Col,
    pub route_length: f64,
    /// 8 regressed step statistics per frame.
    pub stats: Vec<Vec<f64>>,
    pub y: Channels,
    pub ratio: Col,
    /// Rows of 50, in `walk/channels` order.
    pub prediction_shift: Vec<Vec<f64>>,
    /// `a.power`: present for a sprint or a burst.
    pub power: Option<Col>,
    pub sprint: Channels,
    pub strength: Col,
    pub h: Col,
    pub r: Vec<Mat3>,
    pub sway: Col,
    pub depth: Col,
    pub vertical: Col,
    pub root: Vec<Vec3>,
    pub propel: Col,
    pub walkweight: Col,
    pub armlife: Col,
    pub armrest: Option<Col>,
    pub extra_lean: Col,
    pub extra_side: Col,
    pub extra_yaw: Col,
    pub extra_roll: Col,
    pub pose_lead: Col,
    pub gaze_lead: Col,
    pub bias: Col,
    pub add_hip_pitch: Col,
    pub tilt_corr: Col,
    pub upper_swing: Col,
    pub eyes: Col,
    pub arms_turn: Option<Col>,
    pub outside: Option<Col>,
    pub applied_bank: Option<Col>,
    pub arm_bank: Option<Col>,
    pub rest_signal: Option<Channels>,
    pub head_idle: Col,
    /// `y_info["desired"]`.
    pub desired: Col,
    // -- routes only --
    pub ramps: Vec<Ramp>,
    pub stops: Vec<Stop>,
    pub lean_w: Col,
    pub lean_f: Col,
    pub lean_rib: Col,
    pub low_hip: Col,
    pub forward_support: Col,
}

impl State {
    pub fn n(&self) -> usize {
        self.t.len()
    }

    /// `a.get(s, k)`: channel `k` of the right (`s > 0`) or left side.
    pub fn side(&self, s: f64, k: &str) -> &Col {
        &self.y[&format!("{}{k}", if s > 0.0 { "r_" } else { "l_" })]
    }

    /// `a.shift(x, d)`: `x` read `d` seconds later.
    pub fn shift(&self, x: &[f64], d: f64) -> Col {
        self.t
            .iter()
            .map(|t| super::signal::interp(t + d, &self.t, x))
            .collect()
    }

    /// `a.at(value, phase)`.
    pub fn at(&self, value: &[f64], phase: &[f64]) -> Col {
        super::signal::sample(&self.phi, value, phase)
    }

    pub fn at3(&self, value: &[Vec3], phase: &[f64]) -> Vec<Vec3> {
        super::signal::sample3(&self.phi, value, phase)
    }

    /// One column from a per-frame expression.
    pub fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.n()).map(f).collect()
    }
}

/// Upstream's `r` dict, all joints of every frame, starting at the identity.
pub fn world(n: usize) -> World {
    vec![[crate::rig::IDENTITY; 87]; n]
}

/// `events.Event(...).sample(...)`, re-exported for the ramp fields.
pub fn walk_event(stop: bool, v: f64, s: &[f64]) -> Channels {
    Event::new(stop, v).sample(s)
}
