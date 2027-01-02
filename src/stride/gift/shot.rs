//! `art_support.Shot`: the stage manager that the scenes are written against.
//! Order matters as it does upstream: body, then eyes and hands, then whatever
//! follows the hands.
use super::{
    actor::{Actor, Gaze, Support},
    grip::Grip,
    parts, refuse,
    stage::{tall, Rigid, Stage},
    track::*,
    HZ,
};
use crate::{
    format::AjianError,
    linalg::{cross, np_round, Mat3, Vec3},
    rig::IDENTITY,
    stride::{
        skill_seat::{self, Hands, Limit, Seat, Style},
        skill_station,
        vectors::*,
    },
};
use serde_json::{json, Value};

pub const LEFT: f64 = -1.;
pub const RIGHT: f64 = 1.;
pub const PAIR: [f64; 2] = [LEFT, RIGHT];

/// The settings of a resident preset.
#[derive(Clone, Copy)]
pub struct Take {
    pub seed: u64,
    pub tempo: f64,
}

pub struct Shot {
    pub a: Actor,
    /// Seconds.
    pub t: Curve,
    /// 0 to 1 over the clip.
    pub u: Curve,
    /// The clip's length in seconds.
    pub d: f64,
    pub n: usize,
    /// The pelvis before any edit.
    pub rest: Points,
    pub face: Turns,
    pub sitting: bool,
    pub stage: Stage,
    /// The first hand that could not be solved.
    fault: Option<&'static str>,
}

impl Shot {
    /// On both feet in the usual stance.
    pub fn standing(seconds: f64, take: Take) -> Result<Self, AjianError> {
        Self::stance(seconds, take, 0.246, -0.106)
    }

    pub fn stance(seconds: f64, take: Take, width: f64, stagger: f64) -> Result<Self, AjianError> {
        check(seconds)?;
        let rows = skill_station::idle(&json!({
            "seconds": seconds, "seed": take.seed, "stance": width, "stagger": stagger, "life": 0.738
        }))?;
        Ok(Self::from_rows(&rows, false, vec![]))
    }

    /// On a bench, for the whole clip.
    pub fn seated(seconds: f64, take: Take) -> Result<Self, AjianError> {
        /// The seat's own clock needs this much lead-in.
        const SKIP: usize = 8;
        check(seconds)?;
        let sit = skill_seat::seat(Seat {
            start: Limit::Sit,
            before: seconds + 0.48,
            height: 0.448,
            width: 0.217,
            hands: Hands::Loose,
            style: Style::Bench,
            seed: take.seed,
            ..Seat::default()
        })?;
        let last = SKIP + np_round(seconds * HZ, 0) as usize;
        Ok(Self::from_rows(&sit.rows()[SKIP..=last], true, sit.room()))
    }

    /// Over the rows of any body controller, with the scenery that it brings.
    pub fn from_rows(rows: &[Vec<f64>], sitting: bool, blocks: Vec<Value>) -> Self {
        let a = Actor::new(rows);
        let n = a.frames();
        let t: Curve = (0..n).map(|i| i as f64 / HZ).collect();
        let d = t.last();
        Shot {
            u: &t / d,
            d,
            n,
            rest: Points(a.root.clone()),
            face: yawed(&a.travel_yaw),
            stage: Stage::new(blocks),
            t,
            a,
            sitting,
            fault: None,
        }
    }

    /// A curve through `(part of the clip, value)`.
    pub fn curve(&self, keys: &[(f64, f64)]) -> Curve {
        draw_curve(&self.u, keys)
    }

    /// A path through `(part of the clip, point)`.
    pub fn path(&self, keys: &[(f64, Vec3)]) -> Points {
        draw_path(&self.u, keys)
    }

    /// Cues at parts of the clip.
    pub fn mark(&mut self, cues: &[(&str, f64)]) {
        for (name, at) in cues {
            self.stage.label(name, (at * self.d).max(0.).min(self.d));
        }
    }

    /// A point in the frame of a joint, in the world.
    pub fn on_joint(&self, j: usize, local: impl Track<Item = Vec3>) -> Points {
        self.a.at(j)
            + zip::<_, _, _, Points>(&self.a.turn(j), local, |r: Mat3, p| {
                crate::linalg::mv(&r, p)
            })
    }

    /// `s.body(dip, side, back, lean, twist, roll)`, metres and degrees.
    pub fn body(
        &mut self,
        dip: impl Into<Curve>,
        side: impl Into<Curve>,
        back: impl Into<Curve>,
        lean: impl Into<Curve>,
        twist: impl Into<Curve>,
        roll: impl Into<Curve>,
    ) {
        let (lean, twist, roll) = (lean.into(), twist.into(), roll.into());
        self.move_body(
            [dip.into(), side.into(), back.into()],
            [lean, twist, roll],
            0.36,
        );
    }

    /// `s.body(lean=.., twist=.., roll=..)`
    pub fn lean(
        &mut self,
        lean: impl Into<Curve>,
        twist: impl Into<Curve>,
        roll: impl Into<Curve>,
    ) {
        self.body(0., 0., 0., lean, twist, roll);
    }

    /// `[dip, side, back]`, `[lean, twist, roll]` and the share of the twist that
    /// the hips take. A seated body only bends at the waist.
    pub fn move_body(&mut self, place: [Curve; 3], turn: [Curve; 3], hips: f64) {
        let [lean, twist, roll] = turn;
        if !self.sitting {
            let [down, side, back] = place;
            self.a.support(&Support {
                spread: down.max(0.) * 39.,
                down,
                back,
                side,
                pitch: &lean * 0.17,
                twist: &twist * hips,
                roll: &roll * 0.22,
            });
        }
        self.a.torso(&lean, &twist, &roll, 0.46);
    }

    /// `s.eyes(target, amount)`
    pub fn eyes(&mut self, target: impl Into<Points>, amount: impl Into<Curve>) {
        self.eyes_lead(target, amount, 0.071);
    }

    /// `s.eyes(target, amount, lead)`
    pub fn eyes_lead(&mut self, target: impl Into<Points>, amount: impl Into<Curve>, lead: f64) {
        let by = Gaze {
            lead,
            horizontal: 58.,
            vertical: 43.,
            rate: 211.,
            response: 0.073,
        };
        self.a.look_at(&target.into(), &amount.into(), &by);
    }

    pub fn scenery(&mut self, parts: impl IntoIterator<Item = Value>) {
        self.stage.put(parts);
    }

    pub fn prop(
        &mut self,
        name: &str,
        parts: Vec<Value>,
        center: impl Into<Points>,
        turn: impl Into<Turns>,
    ) -> Rigid {
        let object = Rigid {
            center: center.into(),
            turn: turn.into(),
        };
        self.stage.add(name, &object, parts, self.n);
        object
    }

    /// Stretches the last prop along its Y axis.
    pub fn tall(&mut self, length: &Curve) {
        self.stage.stretch(tall(length));
    }

    /// A cord between two points that move on their own, with 9 facets.
    pub fn rope(
        &mut self,
        name: &str,
        start: impl Into<Points>,
        end: impl Into<Points>,
        r: f64,
        tone: Vec3,
    ) -> Rigid {
        self.rope_n(name, [start.into(), end.into()], r, tone, 9)
    }

    pub fn rope_n(
        &mut self,
        name: &str,
        [start, end]: [Points; 2],
        r: f64,
        tone: Vec3,
        facets: usize,
    ) -> Rigid {
        let (start, end) = (start.over(self.n), end.over(self.n));
        let d = &end - &start;
        let across: f64 = d.unit().0.iter().map(|v| v[0].abs()).sum::<f64>() / self.n as f64;
        let hint = if across < 0.75 { EX } else { EZ };
        let turn: Turns = d.0.iter().map(|&d| along(d, hint)).collect();
        let parts = vec![parts::cylinder_n([0, 0, 0], r, 1., tone, None, facets)];
        let object = self.prop(name, parts, (end + start) * 0.5, turn);
        self.tall(&d.length().map(|x| np_round(x, 6)));
        object
    }

    /// Puts a hand on `target`. Returns where the contact really ended.
    pub fn hand(&mut self, s: f64, target: impl Into<Points>, how: Grip) -> Points {
        let target = target.into().over(self.n);
        let axis = how.axis.unit().over(self.n);
        let mut inward = how
            .inward
            .clone()
            .unwrap_or_else(|| [-s, 0., 0.].into())
            .over(self.n);
        keep_off_axis(&axis, &mut inward);
        let pole = how.pole.clone().unwrap_or_else(|| {
            let lift = wave(target.axis(1), 1.13, 1.67);
            vec3(s * (0.43 + 0.36 * &lift), -0.898 + 0.76 * lift, -0.62)
        });
        if let Err(fault) = self.a.hold(s, &target.0, &axis, &inward, &pole, &how) {
            self.fault.get_or_insert(fault);
        }
        self.a.held(s).unwrap_or(target)
    }

    /// An object in one hand. It gives way to where the hand really got.
    pub fn tool(
        &mut self,
        s: f64,
        name: &str,
        parts: Vec<Value>,
        center: impl Into<Points>,
        turn: impl Into<Turns>,
        how: Grip,
    ) -> Rigid {
        let mut object = Rigid {
            center: center.into(),
            turn: turn.into(),
        };
        let (at, follow) = (how.at, how.follow.clone());
        let goal = object.point(at);
        let axis = object.direction(&how.axis);
        let point = self.hand(s, &goal, Grip { axis, ..how });
        object.center = &object.center + (point - goal) * follow;
        self.stage.add(name, &object, parts, self.n);
        object
    }

    /// An object between both hands, held at `spots`. The palms face each other
    /// unless the grip says otherwise; upstream's default is down, `-EY`.
    pub fn two(
        &mut self,
        name: &str,
        parts: Vec<Value>,
        center: impl Into<Points>,
        turn: impl Into<Turns>,
        spots: [Vec3; 2],
        how: Grip,
    ) -> Rigid {
        let mut object = Rigid {
            center: center.into(),
            turn: turn.into(),
        };
        let mut error: Points = [0.; 3].into();
        for (s, spot) in PAIR.into_iter().zip(spots) {
            let goal = object.point(spot);
            let axis = object.direction(&how.axis);
            let hit = self.hand(
                s,
                &goal,
                Grip {
                    axis,
                    ..how.clone()
                },
            );
            error = error + (hit - goal) * 0.5;
        }
        object.center = &object.center + error;
        self.stage.add(name, &object, parts, self.n);
        object
    }

    /// `s.table(h)` in its usual place and size.
    pub fn table(&mut self, h: f64) {
        self.table_at(h, 0.552, 1.04, 0.558, 0.);
    }

    /// `s.table(h, z, w, d, x)`
    pub fn table_at(&mut self, h: f64, z: f64, w: f64, d: f64, x: f64) {
        self.stage
            .put_at(parts::table(w, d, h), [x, 0., z], IDENTITY);
    }

    pub fn done(mut self) -> Result<Stage, AjianError> {
        if let Some(fault) = self.fault {
            return refuse(fault);
        }
        self.stage.finish(&self.a);
        Ok(self.stage)
    }
}

fn check(seconds: f64) -> Result<(), AjianError> {
    if (1.1..=24.).contains(&seconds) {
        return Ok(());
    }
    refuse("Use a shot from 1.1 to 24 seconds")
}

/// Where the palm would face along the axis, blend in another direction.
fn keep_off_axis(axis: &Points, palm: &mut Points) {
    let gap: Vec<f64> = palm
        .0
        .iter()
        .zip(&axis.0)
        .map(|(&p, &a)| length(cross(p, a)))
        .collect();
    let upright: Vec<f64> = gap
        .iter()
        .zip(&axis.0)
        .filter(|(&gap, _)| gap < 0.028)
        .map(|(_, a)| a[1].abs())
        .collect();
    if upright.is_empty() {
        return;
    }
    let other = if super::stats::median(upright) < 0.77 {
        EY
    } else {
        EZ
    };
    for (p, gap) in palm.0.iter_mut().zip(gap) {
        let x = gap / 0.17;
        *p = add(*p, scale(other, (-(x * x)).exp()));
    }
}
