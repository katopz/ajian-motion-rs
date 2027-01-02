//! Walk to a seat, settle the weight on it and stand into another step. One
//! gait clock carries both walks; the seated interval lives between its two
//! ramps. The height of a seat is its surface, not the pelvis bone.
mod arms;
mod clearance;
mod depart;
pub(super) mod field;
mod posture;
mod scene;

use super::{
    action::{combine_rot, from_world},
    course,
    signal::{gradient, integrate, interp3},
    skill_drawer::stations::{plant, stop_and_go, Station},
    skill_gaze::{wrap, yaw},
    skill_stairs::steps::environment,
    skills::Response,
    state::{Channels, Col, Course, Gait, Runner, State},
    vectors::*,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, np_round, Mat3, Vec3},
    rng::Generator,
};
use depart::{turn_on_rising, Opening};
use field::{response, Transfer};
use serde::Deserialize;
use serde_json::{json, Value};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Style {
    Chair,
    Sofa,
    Bench,
    Box,
}

/// How the shot begins or ends.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Limit {
    Stand,
    Walk,
    Sit,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Hands {
    Thighs,
    Loose,
    Edge,
    /// The left hand on the edge, the right one on the thigh.
    One,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Departure {
    Auto,
    Forward,
    Side,
}

/// Lengths in metres, times in seconds, angles in degrees.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub(super) struct Seat {
    pub height: f64,
    pub style: Style,
    pub start: Limit,
    pub end: Limit,
    pub hands: Hands,
    pub departure: Departure,
    pub entry: f64,
    pub exit: f64,
    pub wait: f64,
    pub before: f64,
    pub after: f64,
    pub speed: f64,
    pub pace: f64,
    pub scale: f64,
    pub lean: f64,
    pub width: f64,
    /// Zero takes the depth that suits the height.
    pub depth: f64,
    pub stagger: f64,
    pub look: f64,
    pub life: f64,
    pub seed: u64,
    pub hz: f64,
}

impl Default for Seat {
    fn default() -> Self {
        Seat {
            height: 0.461,
            style: Style::Chair,
            start: Limit::Stand,
            end: Limit::Stand,
            hands: Hands::Thighs,
            departure: Departure::Auto,
            entry: 93.,
            exit: -64.,
            wait: 0.94,
            before: 1.24,
            after: 1.55,
            speed: 1.128,
            pace: 1.19,
            scale: 1.,
            lean: 5.,
            width: 0.218,
            depth: 0.,
            stagger: 0.066,
            look: 0.,
            life: 0.836,
            seed: 725,
            hz: 60.,
        }
    }
}

impl Seat {
    fn closed(&self) -> bool {
        let within = |v: f64, lo: f64, hi: f64| (lo..=hi).contains(&v);
        (self.start != Limit::Sit || self.end != Limit::Sit)
            && within(self.height, 0.324, 0.565)
            && within(self.width, 0.165, 0.32)
            && within(self.stagger, 0.004, 0.163)
            && (self.depth == 0. || within(self.depth, 0.254, 0.417))
            && (self.start != Limit::Walk || within(self.entry.abs(), 61., 129.))
            && self.exit.abs() <= 126.
            && self.before.min(self.after) >= 0.73
            && within(self.wait, 0.159, 6.83)
            && within(self.speed, 0.8, 1.448)
            && within(self.pace, 0.8, 1.448)
            && within(self.scale, 0.783, 1.29)
            && within(self.lean, -9., 16.)
            && self.look.abs() <= 49.
            && within(self.life, 0., 1.18)
            && within(self.hz, 30., 120.)
    }
}

/// A solved seat. Its frames also cover what `keep` leaves out.
pub(super) struct Sit {
    pub p: Seat,
    pub st: Station,
    pub keep: Range<usize>,
    /// Seconds of going down and of coming up, and the moments of both.
    pub down: f64,
    pub up: f64,
    pub sit: f64,
    pub rise: f64,
    /// Where the walk stops, and the point of the floor below the pelvis.
    pub stop: Vec3,
    pub chair: Vec3,
    pub depth: f64,
    turn_in: f64,
    /// The side that brakes the walk.
    s: f64,
    u: Col,
    v: Col,
    lower: Channels,
    raise: Channels,
    opening: Option<Opening>,
    /// How far the seat holds the body, and how much this solve owns it.
    level: Col,
    act: Col,
    rest: Col,
    energy: Col,
    breath: Col,
    tilt: Col,
    pitch: Col,
    back: Col,
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Seat::deserialize(cfg)
        .map_err(|e| AjianError::Message(format!("Invalid seat settings: {e}")))?;
    let a = seat(p)?;
    Ok(Response {
        rows: a.rows(),
        events: json!(a.events()),
        props: environment(a.room()),
    })
}

pub(super) fn seat(p: Seat) -> Result<Sit, AjianError> {
    let mut a = clock(p)?;
    posture::support(&mut a);
    posture::axial(&mut a);
    arms::solve(&mut a);
    Ok(a)
}

/// The walk approaches beside the seat and turns its back on it: the shoulders
/// may align before the ankles point straight at the landing mark.
fn approach(a: &mut State, entry: f64, hz: f64) {
    let tm = a.ramps[0].tm;
    let amount = entry * RAD;
    let tangent = amount.signum() * 96. * RAD;
    let (mut x, mut z) = (Col::with_capacity(a.n()), Col::with_capacity(a.n()));
    for (i, &t) in a.t.iter().enumerate() {
        let around = mix(amount, tangent, smoother(t, tm - 0.971, tm - 0.221));
        let path = around * (1. - smoother(t, tm + 0.019, tm + 0.692));
        x.push(path.sin() * a.v[i]);
        z.push((path.cos() - 1.) * a.v[i]);
        a.heading[i] += around * (1. - smoother(t, tm - 0.689, tm + 0.417));
    }
    let (x, z) = (integrate(&x, &a.t), integrate(&z, &a.t));
    for (i, p) in a.path.iter_mut().enumerate() {
        p[0] += x[i] - x[a.pad];
        p[2] += z[i] - z[a.pad];
    }
    a.heading_speed = gradient(&a.heading, &a.t);
    a.heading_slow = smooth(&a.heading, 0.095 * hz);
    let stop = &mut a.stops[0];
    stop.pos = interp3(stop.at, &a.t, &a.path);
    stop.h = 0.;
}

/// The first outbound swing need not be opposite the braking foot: the seat
/// carries the weight, so half a stride passes while both feet rest.
fn swap_feet(a: &mut State) -> Result<(), AjianError> {
    let (k0, k1) = (a.ramps[0].k, a.ramps[1].k);
    if k1 - k0 < 5. {
        return Err(AjianError::Message(
            "The seated rest is too short to change feet".into(),
        ));
    }
    for (tau, phi) in a.tau.iter_mut().zip(&mut a.phi) {
        let delta = smoother(*tau, k0 + 1.82, k1 - 1.75);
        *tau += delta;
        *phi += delta * 0.5;
    }
    a.cad = gradient(&a.tau, &a.t).iter().map(|g| g * 60.).collect();
    a.ramps[1].k += 1.;
    a.ramps[1].s *= -1.;
    Ok(())
}

fn clock(p: Seat) -> Result<Sit, AjianError> {
    if !p.closed() {
        return Err(AjianError::Message("Seat settings out of range".into()));
    }
    let hz = p.hz;
    let (front, away) = (p.start == Limit::Walk, p.end == Limit::Walk);
    let lead_left = if front { p.entry <= 0. } else { p.exit > 0. };
    let mut gait = Gait {
        hz,
        speed: p.speed,
        life: p.life,
        arm: 0.94,
        skill: true,
        predict: true,
        runner: Runner::Kinetic,
        ..Course::gait(vec![], vec![], lead_left, p.seed, 0.863)
    };
    let q = gait.course.as_mut().expect("a course");
    q.stance = p.width;
    q.readiness = 0.27;
    q.pickup = 0.921;
    q.brake = 1.017;
    let arrival = if front { p.before } else { 0.509 };
    let travel = if away { p.after } else { 0.758 };
    let depth0 = 0.453 - p.height;
    let down = (0.626 + 0.352 * depth0) / p.scale;
    let up = (0.488 + 0.378 * depth0) / p.scale;
    let early = arrival + course::ramp(q, p.speed, 0., 0.).t1;
    let sit = early
        + if front {
            0.21 + 0.126 * p.entry.abs() / 90.
        } else {
            p.before + 1.41 * down + 0.183
        };
    let longer = if p.start == Limit::Sit { p.before } else { 0. }
        + if p.end == Limit::Sit { p.after } else { 0. };
    let rise = sit + down * 1.283 + up * 1.275 + p.wait + longer;
    let open = turn_on_rising(&p);
    let departure = rise
        + if away {
            (if open != 0. { -0.227 } else { 0.679 }) * up
        } else {
            up * 1.313 + p.after + 0.427
        };
    q.levels = vec![
        [p.speed, arrival],
        [0., departure - early],
        [p.pace, travel],
    ];
    let turn = if away { p.exit * RAD - open } else { 0. };
    let (mut st, course) = stop_and_go(
        &gait,
        turn,
        0.,
        |a| {
            if front {
                approach(a, p.entry, hz);
            }
        },
        |a| {
            a.stops[0].bias = p.stagger;
            let side = if open != 0. { -1. } else { 1. };
            if away && p.exit.abs() > 16. && a.ramps[1].s * p.exit * side < 0. {
                swap_feet(a)?;
            }
            Ok(())
        },
    )?;
    st.depart = departure;
    // The invisible walk in and out gives seated starts and standing shots the
    // same support conditions. Crop at exact samples.
    let first = match p.start {
        Limit::Walk => 0.,
        Limit::Sit => rise - up * 1.32 - p.before,
        Limit::Stand => sit - down * 1.31 - p.before,
    };
    let last = match p.end {
        Limit::Walk => st.t[st.t.len() - 1],
        Limit::Sit => sit + 1.319 * down + p.after,
        Limit::Stand => rise + 1.239 * up + p.after,
    };
    let frame = |t: f64| (hz * t).round_ties_even() as usize;
    let keep = frame(first)..(frame(last) + 1).min(st.t.len());
    let depth = if p.depth != 0. {
        p.depth
    } else {
        let soft = if p.style == Style::Sofa { 0.039 } else { 0. };
        0.361 - 0.13 * (p.height - 0.459) + soft
    };
    let u: Col = st.t.iter().map(|t| (t - sit) / down).collect();
    let v: Col = st.t.iter().map(|t| (t - rise) / up).collect();
    let latent: Col = Generator::from_seed(p.seed + 3362)
        .normals(7)
        .iter()
        .map(|z| z.clamp(-1.7, 1.7) * p.life * 0.135)
        .collect();
    let mut exchange = Transfer {
        up: false,
        pace: down,
        depth,
        width: p.width,
        direction: if front { p.entry } else { 0. } * RAD,
        lean: p.lean * RAD,
    };
    let lower = response(&u, &exchange, &latent);
    exchange.up = true;
    exchange.pace = up;
    exchange.direction = if away { p.exit } else { 0. } * RAD;
    let raise = response(&v, &exchange, &latent);
    let stop = st.first;
    let mut a = Sit {
        keep,
        down,
        up,
        sit,
        rise,
        stop,
        chair: sub(stop, scale(EZ, 0.038 + depth)),
        depth,
        turn_in: course.ramps[0].tm,
        s: course.stops[0].sign,
        u,
        v,
        lower,
        raise,
        opening: None,
        level: vec![],
        act: vec![],
        rest: vec![],
        energy: vec![],
        breath: vec![],
        tilt: vec![],
        pitch: vec![],
        back: vec![],
        p,
        st,
    };
    if open != 0. {
        a.opening = Some(depart::open(&mut a, open));
    }
    Ok(a)
}

impl Sit {
    /// A fitted signal through both exchanges, `settled` while at rest.
    fn signal(&self, i: usize, key: &str, settled: f64) -> f64 {
        let t = self.st.t[i];
        let handover = smoother(t, self.sit + self.down * 0.65, self.rise - self.up * 0.65);
        let moving = mix(self.lower[key][i], self.raise[key][i], handover);
        mix(moving, settled, self.rest[i])
    }

    fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.st.t.len()).map(f).collect()
    }

    pub(super) fn rows(&self) -> Vec<Vec<f64>> {
        // Packing follows each quaternion from the first hidden frame on.
        from_world(&self.st.root, &self.st.r)
            .drain(self.keep.clone())
            .collect()
    }

    pub(super) fn events(&self) -> Vec<(&'static str, f64)> {
        let (sit, rise, down, up) = (self.sit, self.rise, self.down, self.up);
        let mut marks = vec![
            ("脚步朝前", self.turn_in),
            ("重心后送", sit - down * 0.51),
            ("落座", sit + 0.732 * down),
            ("移向双脚", rise - 0.59 * up),
            ("离开椅面", rise - 0.411 * up),
            ("接步", self.st.step),
        ];
        if let Some(o) = &self.opening {
            marks.push(("开步转向", o.at));
        }
        marks.sort_by(|a, b| a.1.total_cmp(&b.1));
        let (from, to) = (self.st.t[self.keep.start], self.st.t[self.keep.end - 1]);
        // The duration is added back, as upstream does.
        let end = from + (to - from);
        marks.retain(|(_, t)| (from..=end).contains(t));
        marks
            .into_iter()
            .map(|(name, t)| (name, np_round(t - from, 4)))
            .collect()
    }

    /// The seat on its floor.
    pub(super) fn room(&self) -> Vec<Value> {
        scene::room(self)
    }
}

/// One joint of every frame.
fn joint(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|row| row[j]).collect()
}

fn lateral_yaw(r: &Mat3) -> f64 {
    let v = mv(r, EX);
    (-v[2]).atan2(v[0])
}
