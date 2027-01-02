//! Mops, brooms and rakes: one rigid shaft, two grips on it, a work lane and
//! a rhythm. Turning or moving on exchanges the feet during a return stroke.
use super::{
    ahead, ahead3,
    clock::{Clock, Pace},
    cues,
    grip::{guesses, Request},
    mean, or,
    scene::{head, shaft},
    stance::{plant, Plan, Stance},
    support::{body_response, Support},
    trunk::{Task, Trunk},
    within, Scene, Side, Source,
};
use crate::format::AjianError;
use crate::linalg::{cross, mv, np_round, tr, Mat3, Vec3};
use crate::stride::{
    refuse,
    skill_object::{flat_room, object_motion},
    skills::Response,
    state::Col,
    vectors::*,
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::stride) enum Kind {
    Mop,
    Sweep,
    Push,
    Rake,
}

/// Metres and degrees. A zero takes the default of the tool.
#[derive(Deserialize)]
pub(in crate::stride) struct Yardwork {
    pub kind: Kind,
    pub cycles: usize,
    pub front: Side,
    pub turn: f64,
    #[serde(rename = "move")]
    pub distance: f64,
    pub change: usize,
    pub range: f64,
    pub tempo: f64,
    pub width: f64,
    pub stagger: f64,
    pub spacing: f64,
    pub handle: f64,
    pub fan: f64,
    pub life: f64,
    pub mode: Source,
    pub seed: u64,
    pub hz: f64,
}

impl Yardwork {
    fn check(&self) -> Result<(), AjianError> {
        let p = self;
        let or_within = |v: f64, lo, hi| v == 0. || within(v, lo, hi);
        let ok = (1..=12).contains(&p.cycles)
            && p.change < p.cycles
            && within(p.tempo, 0.72, 1.369)
            && within(p.range, 0.68, 1.174)
            && within(p.life, 0., 1.32)
            && within(p.fan, 0., 15.)
            && or_within(p.width, 0.197, 0.374)
            && or_within(p.stagger, 0.075, 0.486)
            && or_within(p.spacing, 0.249, 0.404)
            && or_within(p.handle, 1.002, 1.237)
            && p.turn.abs() <= 52.
            && within(p.distance, -0.22, 0.27)
            && (p.cycles > 1 || p.turn.abs() <= 15. && p.distance == 0.)
            && within(p.hz, 30., 120.);
        if ok {
            Ok(())
        } else {
            refuse("Yard work setting outside range")
        }
    }
}

/// The defaults of a tool.
struct Build {
    name: &'static str,
    width: f64,
    stagger: f64,
    handle: f64,
    spacing: f64,
    outward: f64,
    heel: f64,
}

impl Kind {
    fn build(self) -> Build {
        let (name, [width, stagger, handle, spacing, outward, heel]) = match self {
            Kind::Mop => ("mop", [0.267, 0.403, 1.131, 0.347, 0.125, 0.208]),
            Kind::Sweep => ("sweep", [0.242, 0.109, 1.132, 0.316, 0.108, 0.027]),
            Kind::Push => ("push", [0.282, 0.359, 1.073, 0.331, 0.114, 0.153]),
            Kind::Rake => ("rake", [0.302, 0.329, 1.136, 0.345, 0.182, 0.174]),
        };
        Build {
            name,
            width,
            stagger,
            handle,
            spacing,
            outward,
            heel,
        }
    }
}

struct Yard<'a> {
    p: &'a Yardwork,
    clock: Clock,
    stance: Stance,
    sign: f64,
    handle: f64,
    spacing: f64,
    work: Col,
    chest: Col,
    hips: Col,
    /// The bearing of the work from the stance.
    lane: Col,
}

fn plan(p: &Yardwork) -> Yard<'_> {
    let b = p.kind.build();
    let sign = if p.front == Side::Left { 1. } else { -1. };
    let moves = p.turn.abs() > 15. || p.distance.abs() > 0.012;
    let step = match (moves, p.change) {
        (false, _) => 0,
        (true, 0) => p.cycles.div_ceil(2),
        (true, k) => k,
    };
    let clock = Clock::new(&Pace {
        tool: Some(b.name),
        count: p.cycles,
        hz: p.hz,
        tempo: p.tempo,
        life: p.life,
        seed: p.seed,
        step,
        change: if moves { 1. } else { 0. },
        strokes: None,
        start: 0.283,
        end: 0.474,
    });
    let (chest, hips) = if p.kind == Kind::Sweep {
        (0.025, 0.048)
    } else {
        (0.046, 0.083)
    };
    let work = clock.work(0.026);
    let heel: Col = work
        .iter()
        .map(|v| ease(*v, 0.05, 0.985) * b.heel * p.range)
        .collect();
    let stance = plant(
        &clock,
        &clock.t,
        &Plan {
            sign,
            width: or(p.width, b.width),
            stagger: or(p.stagger, b.stagger),
            heel: &heel,
            step,
            around: None,
            turn: p.turn * RAD,
            distance: p.distance,
            outward: b.outward,
        },
    );
    // Pelvis and thorax drive a standing fan. Crossing its boundary starts a
    // foot exchange during the return stroke.
    let yaw: Col = (0..p.cycles)
        .map(|k| {
            let lane = (0.921 + k as f64 * 2.113).cos();
            sign * (p.fan * lane + 0.861 * clock.rand[0][k]) * RAD
        })
        .collect();
    let (at, period) = (&clock.at, &clock.period);
    let lane = clock.col(|i| {
        let t = clock.t[i];
        let mut v = if p.cycles > 1 { yaw[0] } else { 0. };
        for j in 1..p.cycles {
            let tm = at[2 * j];
            v += (yaw[j] - yaw[j - 1])
                * smoother(t, tm - 0.61 * period[2 * j - 1], tm + 0.28 * period[2 * j]);
        }
        if !moves {
            v += p.turn * RAD * smoother(t, at[0], at[2 * p.cycles]);
        }
        v
    });
    Yard {
        p,
        sign,
        handle: or(p.handle, b.handle),
        spacing: or(p.spacing, b.spacing),
        work,
        chest: clock.drive(chest),
        hips: clock.drive(hips),
        lane,
        stance,
        clock,
    }
}

/// The shaft, and the head under it.
struct Shaft {
    axis: Vec<Vec3>,
    base: Vec<Vec3>,
    face: Col,
}

fn implement(a: &Yard) -> (Shaft, [Request; 2]) {
    let (p, clock, sg) = (a.p, &a.clock, a.sign);
    let n = clock.len();
    let seed = p.seed as f64;
    let (wide, tilt) = (clock.vary(1, 0.), clock.vary(2, 0.));
    let mut shaft = Shaft {
        axis: vec![],
        base: vec![],
        face: vec![],
    };
    let hand = |tilt_guess| Request {
        center: Vec::with_capacity(n),
        axis: Vec::with_capacity(n),
        inward: Vec::with_capacity(n),
        guide: Vec::with_capacity(n),
        bend: 0.263,
        smooth: if p.kind == Kind::Sweep { 0.019 } else { 0.024 },
        tilt: tilt_guess,
    };
    let mut requests = [hand(-0.479), hand(-0.479)];
    for i in 0..n {
        let (t, g, act) = (clock.t[i], a.work[i], a.stance.hop[i]);
        let range = p.range * (1. + 0.044 * wide[i]);
        let f = g * range;
        let wobble = (0.61 * (3.488 * t + 0.162 * seed).sin()
            + 0.39 * (1.28 * t + seed * 0.32).cos())
            * p.life;
        // The high hand goes back to the abdomen on the pull. The lower one
        // cannot slide down the shaft on its own.
        let (mut high, angle, floor) = match p.kind {
            Kind::Mop => (
                [
                    0.116 - 0.052 * f + 0.008 * wobble,
                    1.046 - 0.107 * f + 0.009 * wobble,
                    0.156 + 0.418 * f + 0.01 * act,
                ],
                -29.4 + 7.1 * g + 1.2 * tilt[i],
                0.046 + 0.053 * act,
            ),
            // A low, short arc with a lighter return.
            Kind::Sweep => {
                let f = (g - 0.5) * range;
                (
                    [
                        0.068 + 0.053 * f + 0.008 * wobble,
                        1.133 + 0.017 * clock.crest(i) - 0.016 * f,
                        0.31 + 0.068 * f + 0.009 * wobble,
                    ],
                    -19. - 98. * f + 1.133 * tilt[i],
                    0.116 + 0.037 * clock.back(i) * clock.crest(i) + 0.047 * act,
                )
            }
            Kind::Push => (
                [
                    0.208 - 0.148 * f + 0.01 * wobble,
                    0.994 - 0.057 * f + 0.006 * wobble,
                    0.177 + 0.345 * f,
                ],
                -24. + 3. * g + 2.3 * tilt[i],
                0.071 + 0.015 * clock.back(i) * clock.crest(i) + 0.042 * act,
            ),
            // Clear of the ground outwards, the tines drag on the way in.
            Kind::Rake => (
                [
                    0.206 - 0.13 * f + 0.006 * wobble,
                    0.987 - 0.044 * f + 0.011 * wobble,
                    0.128 + 0.342 * f,
                ],
                -26. + 4.447 * g + 1.64 * tilt[i],
                0.062 + 0.094 * (1. - clock.back(i)) * clock.crest(i) + 0.042 * act,
            ),
        };
        high[0] *= sg;
        // A soft limit on the height: a vertical shaft would flip through the
        // face on a short handle.
        high[1] = limit(
            high[1],
            floor + 0.512 * a.handle,
            floor + 0.963 * a.handle,
            0.028,
        );
        let lane = a.lane[i];
        let swing = ry(a.stance.h[i] + lane);
        let direction = ry(angle * RAD * sg + (a.stance.h[i] + lane));
        let top = add(a.stance.moved[i], mv(&swing, high));
        let axial = (top[1] - floor) / a.handle;
        let axis = mv(
            &direction,
            [0., axial, -(1. - axial * axial).max(0.0001).sqrt()],
        );
        for (s, c) in [-1., 1.].into_iter().zip(&mut requests) {
            let (center, pressure, pole) = if s == -sg {
                (
                    sub(top, scale(axis, a.spacing)),
                    [-0.53 * s, -0.894, -0.287],
                    [1.176 * s, -0.372, -0.527],
                )
            } else {
                let out = if matches!(p.kind, Kind::Rake | Kind::Push) {
                    0.327
                } else {
                    0.543
                };
                (
                    top,
                    [-s, -0.167, -0.416],
                    [out * s, -0.318 - 0.131 * g, -1.217],
                )
            };
            c.center.push(center);
            c.axis.push(unit(axis));
            c.inward.push(mv(&swing, pressure));
            c.guide.push(mv(&swing, pole));
        }
        shaft.axis.push(axis);
        shaft.base.push(sub(top, scale(axis, a.handle)));
        shaft
            .face
            .push(a.stance.h[i] + 0.718 * lane + sg * (0.043 - 0.082 * g));
    }
    (shaft, requests)
}

/// Degrees and metres of the trunk over the tool, before the fitted parts.
struct Base {
    x: f64,
    y: f64,
    z: f64,
    pitch: f64,
    hip: f64,
    twist: f64,
    turn: f64,
    roll: f64,
}

fn base(kind: Kind, g: f64, q: f64, range: f64) -> Base {
    match kind {
        Kind::Mop => Base {
            x: 0.024 - 0.093 * q,
            y: 0.847 - 0.027 * q,
            z: -0.055 + 0.195 * q * range,
            pitch: 22.6 + 24.5 * g * range,
            hip: 12.1 + 19.5 * q,
            twist: 31. - 9.13 * g,
            turn: 12. + 5.6 * q,
            roll: 11.4 + 4.5 * g,
        },
        Kind::Push => Base {
            x: 0.033 - 0.094 * q,
            y: 0.842 - 0.026 * q,
            z: -0.048 + 0.151 * q * range,
            pitch: 38.2 + 14.6 * g * range,
            hip: 22. + 11.5 * q,
            twist: 28.7 - 14.8 * g,
            turn: 14. + 3.3 * q,
            roll: 13.2 + 2.66 * g,
        },
        Kind::Rake => Base {
            x: 0.018 - 0.086 * q,
            y: 0.842 - 0.031 * q,
            z: -0.067 + 0.162 * q * range,
            pitch: 29.1 + 16.5 * g * range,
            hip: 18. + 14.3 * q,
            twist: 36. - 15. * g,
            turn: 13. + 7.3 * q,
            roll: 11.4 + 4.5 * g,
        },
        Kind::Sweep => Base {
            x: 0.019 - 0.037 * q,
            y: 0.881 - 0.006 * q,
            z: 0.031 - 0.024 * q,
            pitch: 19.7 + 3.7 * g,
            hip: 7.8 + 3.4 * q,
            twist: 14.2 - 12.9 * g,
            turn: 3.4 - 3.7 * q,
            roll: 4.6 + 1.08 * g,
        },
    }
}

fn posture(a: &Yard, shaft: &Shaft, u: &Support) -> Trunk {
    let (p, clock, sg, hz) = (a.p, &a.clock, a.sign, a.p.hz);
    let n = clock.len();
    let weight = if p.mode == Source::Kinematic { 0. } else { 1. };
    let law = |x: &Col, span: f64| -> Col {
        let level = mean(x);
        x.iter()
            .map(|x| weight * limit(x - level, -span, span, 0.055 * span))
            .collect()
    };
    let level =
        |x: f64, middle: f64, band: f64| weight * limit(x - middle, -band, band, 0.062 * band);
    let (shift, advance) = (law(&u.shift, 0.059), law(&u.advance, 0.081));
    let (lean, lean_hips) = (law(&u.lean, 15.), law(&u.lean, 16.));
    let (pelvis, twist) = (law(&u.pelvis, 27.), law(&u.twist, 18.));
    let (slope, side, roll) = (law(&u.slope, 13.), law(&u.side, 9.), law(&u.roll, 5.));
    let b = clock.history();
    let [bx, by, bz] = ["body_x", "height", "body_z"].map(&b);
    let [blean, bhip, bheading] = ["lean", "hip", "heading"].map(&b);
    let [btwist, bslant, bbend] = ["twist", "slant", "bend"].map(&b);
    let (lane_hips, lane_chest) = (
        ahead(&a.lane, hz, 0.127, 0.034),
        ahead(&a.lane, hz, 0.079, 0.034),
    );
    let bias = a.stance.bias(&clock.t, 0.047);
    let seed = p.seed as f64;
    let mut out = Trunk::empty(n);
    for i in 0..n {
        let (g, q) = (a.chest[i], a.hips[i]);
        let c = base(p.kind, g, q, p.range);
        let noise = p.life
            * (0.62 * (3.81 * clock.t[i] + seed * 0.16).sin()
                + 0.38 * (1.67 * clock.t[i] + 0.21 * seed).cos());
        let local = [
            sg * (c.x + 0.343 * bx[i]) + 0.37 * shift[i] + 0.03 * a.lane[i],
            c.y + 0.21 * by[i] - 0.169 * level(u.lower[i], 0.082, 0.089) + 0.004 * noise,
            c.z + 0.33 * bz[i] + 0.253 * advance[i],
        ];
        let stood = add(a.stance.moved[i], mv(&a.stance.axes[i], local));
        out.nominal.push(add(stood, bias[i]));
        out.pitch.push(
            (c.pitch
                + 0.392 * blean[i]
                + 0.31 * lean[i]
                + 0.13 * level(u.lean[i], 29., 15.)
                + 1.46 * noise)
                * RAD,
        );
        out.hip_pitch
            .push((c.hip + 0.42 * bhip[i] + 0.134 * lean_hips[i] + 0.827 * noise) * RAD);
        out.turn.push(
            sg * (c.turn + 0.39 * bheading[i]) * RAD
                + 0.483 * lane_hips[i]
                + 0.212 * pelvis[i] * RAD,
        );
        out.twist.push(
            sg * (c.twist + 0.241 * btwist[i]) * RAD
                + 0.93 * lane_chest[i]
                + 0.291 * twist[i] * RAD,
        );
        out.roll
            .push((sg * (c.roll + 0.209 * bslant[i]) + 0.165 * slope[i] + 0.66 * noise) * RAD);
        out.side
            .push((-sg * (3.146 + 2.63 * g) + 0.341 * side[i] + 0.141 * bbend[i]) * RAD);
        out.hip_roll
            .push(sg * (3.3 + 0.83 * g) * RAD + 0.31 * roll[i] * RAD);
    }
    out.target = ahead3(&shaft.base, hz, 0.153, 0.135);
    for p in &mut out.target {
        p[1] += 0.137;
    }
    out
}

pub(in crate::stride) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Yardwork::deserialize(cfg).map_err(|e| AjianError::Message(e.to_string()))?;
    p.check()?;
    let a = plan(&p);
    let (shaft, requests) = implement(&a);
    let policy = body_response(
        &guesses(&requests),
        &a.stance.feet,
        &a.stance.h,
        p.hz,
        p.mode,
    );
    let (root, r) = posture(&a, &shaft, &policy).balance(&Task {
        t: &a.clock.t,
        hz: p.hz,
        seed: p.seed,
        sign: a.sign,
        stance: &a.stance,
        lane: &a.lane,
        chest: &a.chest,
        requests: &requests,
    });
    let scene = stage(&a, &shaft);
    Ok(super::respond(&root, &r, p.hz, cues(marks(&a)), scene))
}

/// Cues closer than 0.145 s to the one before are dropped.
fn marks(a: &Yard) -> Vec<(String, f64)> {
    let names = match a.p.kind {
        Kind::Mop => ["送到前方", "收回身前"],
        Kind::Sweep => ["向侧面扫", "扫回"],
        Kind::Push => ["向外推", "收回"],
        Kind::Rake => ["移耙", "回拉"],
    };
    let mut all: Vec<_> = super::bench::stroke_cues(&a.clock, names).collect();
    if let Some(e) = &a.stance.exchange {
        let steps = ["换向迈步", "后脚跟上", "换好站位"];
        all.extend(steps.map(str::to_owned).into_iter().zip(e.at));
    }
    all.sort_by(|x, y| x.1.total_cmp(&y.1));
    let mut kept: Vec<(String, f64)> = vec![];
    for (name, t) in all {
        if kept.last().is_none_or(|k| t - k.1 >= 0.145) {
            kept.push((name, np_round(t, 4)));
        }
    }
    kept
}

fn stage(a: &Yard, shaft_track: &Shaft) -> Scene {
    let turn: Vec<Mat3> = shaft_track.face.iter().copied().map(ry).collect();
    let frame: Vec<Mat3> = turn
        .iter()
        .zip(&shaft_track.axis)
        .map(|(turn, &pole)| {
            let forward = unit(cross(mv(turn, EX), pole));
            tr(&[unit(cross(pole, forward)), pole, forward])
        })
        .collect();
    let object = |name, rot: &[Mat3], parts| {
        object_motion(name, &a.clock.t, &shaft_track.base, rot, parts, None, None)
    };
    Scene {
        objects: vec![
            object("握杆", &frame, shaft(a.handle, a.spacing)),
            object("工具头", &turn, head(a.p.kind)),
        ],
        blocks: flat_room(-2.369, 2.99, 5.676),
    }
}
