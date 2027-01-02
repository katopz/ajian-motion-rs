//! Two-handed lifting, carrying, handing over and setting down. The box, its
//! support and the journey set one continuous clock for the whole body.
mod arms;
mod field;
mod path;
mod plan;
mod scene;
mod support;

use super::{
    action::{from_world, Anchor},
    refuse,
    skill_gaze::{wrap, yaw},
    skill_object::object_tracks,
    skills::Response,
    state::Col,
    vectors::World,
};
use crate::{
    format::AjianError,
    linalg::{Mat3, Vec3},
};
use field::{Lift, Posture};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Finish {
    Hold,
    Give,
    Put,
}

/// Positions are in metres. `load` is an effort from 0 to 1, not a mass.
#[derive(Clone, Deserialize)]
pub(super) struct Crate {
    /// Height of the support. A negative one starts with the box in the hands.
    pub height: f64,
    pub finish: Finish,
    pub destination: f64,
    pub load: f64,
    pub width: f64,
    pub depth: f64,
    pub size: f64,
    /// Where the hands hold, as a fraction of `size` above the bottom.
    pub grip: f64,
    pub turn: f64,
    /// Seconds at cruising speed.
    pub travel: f64,
    pub speed: f64,
    pub pace: f64,
    pub lead: String,
    pub before: f64,
    pub after: f64,
    pub life: f64,
    pub hz: f64,
    pub seed: u64,
}

impl Crate {
    fn closed(self) -> Result<Self, AjianError> {
        let p = &self;
        let put = p.finish == Finish::Put;
        let within = |v: f64, lo: f64, hi: f64| (lo..=hi).contains(&v);
        let top = p.height.max(if put { p.destination } else { 0. }) + p.size * p.grip;
        let sizes = within(p.load, 0., 1.)
            && within(p.width, 0.235, 0.515)
            && within(p.depth, 0.16, 0.379)
            && within(p.size, 0.149, 0.415)
            && within(p.grip, 0.41, 0.72)
            && p.size * p.grip > 0.111
            && within(p.destination, 0., 1.16)
            && p.height <= 1.16
            && top <= 1.317;
        let widest = if p.travel != 0. { 126. } else { 176. };
        let journey = within(p.travel, 0., 28.)
            && within(p.speed, 0.61, 1.62)
            && (p.turn == 0. || within(p.turn.abs(), 28., widest));
        let clock = within(p.life, 0., 1.25)
            && within(p.pace, 0.716, 1.316)
            && within(p.hz, 30., 120.)
            && within(p.before, 0.25, 9.)
            && within(p.after, 0.434, 9.)
            && matches!(p.lead.as_str(), "auto" | "left" | "right");
        if !(sizes && journey && clock) {
            return refuse("Box, journey or timing outside range");
        }
        if p.travel != 0. && p.height > 0. {
            return refuse("Start a travelling carry with the box in hand or on the ground");
        }
        let on_the_spot = put && p.travel == 0. && p.height >= 0. && p.turn.abs() < 59.;
        if on_the_spot && (p.height - p.destination).abs() >= 0.001 {
            return refuse("Turn further to put the box down at another height");
        }
        Ok(self)
    }
}

/// One lift or one set-down: the trunk over its anchor in time.
pub(super) struct Passage {
    pub put: bool,
    pub face: f64,
    pub ori: Mat3,
    pub anchor: Vec3,
    /// Height of the grip on the support.
    pub height: f64,
    pub u: Col,
    pub f: Lift,
    pub active: Col,
    pub low: f64,
    pub high: f64,
    root: Vec<Vec3>,
    bend: Col,
    az: Col,
    yaw: Col,
    side: Col,
}

pub(super) struct Carry {
    pub p: Crate,
    pub t: Col,
    pub h: Col,
    pub hz: f64,
    /// The side that steps first.
    pub left: f64,
    pub before: Vec<Vec3>,
    pub pre: World,
    pub r: World,
    pub root: Vec<Vec3>,
    pub feet: [Anchor; 2],
    /// When the hands take the load, and when they let go of it.
    pub c: f64,
    pub u: f64,
    pub pick: bool,
    pub offset: f64,
    pub lift: f64,
    pub goal: f64,
    pub fast: f64,
    pub go: f64,
    pub mid: f64,
    pub arrive: f64,
    pub stations: Vec<Passage>,
    pub offer: Col,
    pub press: Col,
    pub weight: Col,
    pub bob: Col,
    /// The posture that the lift settles in.
    pub settle: Posture,
    pub adjacent: Col,
    pub spin: Col,
    pub item: Vec<Vec3>,
    pub item_rotation: Vec<Mat3>,
}

impl Carry {
    pub fn n(&self) -> usize {
        self.t.len()
    }
    pub fn put(&self) -> bool {
        self.p.finish == Finish::Put
    }
    pub fn give(&self) -> bool {
        self.p.finish == Finish::Give
    }
    pub fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.n()).map(f).collect()
    }
    /// Seconds after the take, in the pace of the task.
    pub fn taken(&self, i: usize) -> f64 {
        (self.t[i] - self.c) * self.fast
    }
    /// The same after the release.
    pub fn released(&self, i: usize) -> f64 {
        (self.t[i] - self.u) * self.fast
    }
}

/// Everything of a carry, for the controllers that build on one.
pub(super) fn carry(p: Crate) -> Result<Carry, AjianError> {
    let mut a = plan::lift_clock(p.closed()?)?;
    support::supports(&mut a);
    path::box_path(&mut a);
    path::reach_limits(&mut a);
    arms::posture(&mut a);
    arms::brace_arms(&mut a);
    Ok(a)
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Crate::deserialize(cfg).map_err(|e| AjianError::Message(e.to_string()))?;
    let a = carry(p)?;
    let (objects, blocks) = scene::stage(&a);
    Ok(Response {
        rows: from_world(&a.root, &a.r),
        events: json!(scene::events(&a)),
        props: object_tracks(&objects, blocks, a.hz, a.n()),
    })
}
