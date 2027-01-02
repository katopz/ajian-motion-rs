//! One hand steadies a tray or a pot while the other wipes or stirs. Each
//! hand is solved from its own target in every frame.
use super::{
    ahead, ahead3,
    bench::{stroke_cues, Drive, Stoop},
    clock::{Clock, Pace},
    component, cues, free_arms,
    grip::*,
    limit3, mean,
    scene::{room, tube, COTTON, LINE, ORANGE},
    stance::{plant, Plan, Stance},
    support::{body_response, Support},
    within, Scene, Side, Source,
};
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, tr, Mat3, Vec3};
use crate::stride::{
    kernels::combine,
    reach::{aim_joint, joint_offset},
    refuse,
    skill_force::push_pose,
    skill_gaze::{angle_look, Look},
    skill_grip::wrist,
    skill_object::*,
    skills::Response,
    state::Col,
    vectors::*,
    weights::group,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::stride) enum Kind {
    Wipe,
    Stir,
}

#[derive(Clone, Deserialize)]
pub(in crate::stride) struct Fixture {
    pub kind: Kind,
    /// The hand that works.
    pub active: Side,
    pub height: f64,
    pub offset: f64,
    pub depth: f64,
    pub orientation: f64,
    pub rounds: usize,
    pub radius: f64,
    pub pressure: f64,
    pub tempo: f64,
    pub width: f64,
    pub life: f64,
    pub direction: f64,
    pub mode: Source,
    pub seed: u64,
    pub hz: f64,
}

impl Fixture {
    pub fn check(&self) -> Result<(), AjianError> {
        let p = self;
        let ok = p.direction.abs() == 1.
            && within(p.height, 0.69, 0.886)
            && within(p.depth, 0.398, 0.59)
            && p.orientation.abs() <= 23.
            && p.offset.abs() <= 0.141
            && within(p.width, 0.208, 0.393)
            && within(p.tempo, 0.718, 1.34)
            && within(p.radius, 0.713, 1.09)
            && within(p.life, 0., 1.21)
            && (2..=10).contains(&p.rounds)
            && within(p.pressure, 0., 1.)
            && within(p.hz, 30., 120.);
        if ok {
            Ok(())
        } else {
            refuse("Fixture setting outside range")
        }
    }
    fn wipes(&self) -> bool {
        self.kind == Kind::Wipe
    }
    pub fn place(&self) -> Vec3 {
        [self.offset, 0., self.depth]
    }
    pub fn rotation(&self) -> Mat3 {
        ry(self.orientation * RAD)
    }
}

/// The working rhythm in front of the fixture.
pub(in crate::stride) struct Station {
    pub p: Fixture,
    pub clock: Clock,
    pub stance: Stance,
    /// 1 if the right hand works.
    pub sign: f64,
    pub gate: Col,
    /// Strokes done, in turns and in radians.
    motion: Col,
    theta: Col,
    rate: Col,
    advance: Col,
    pub drive: Drive,
    pub breath: Col,
    pub heel: Col,
}

pub(in crate::stride) fn station(p: Fixture) -> Station {
    let wipe = p.wipes();
    let sign = if p.active == Side::Right { 1. } else { -1. };
    let cloth = group("cloth").arr("cloth");
    let m: Col = cloth
        .row(0)
        .iter()
        .zip(cloth.row(1))
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let clock = Clock::new(&Pace {
        tool: None,
        count: p.rounds,
        hz: p.hz,
        tempo: p.tempo,
        life: p.life,
        seed: p.seed,
        step: 0,
        change: 0.,
        strokes: Some(if wipe {
            [m[1] + 0.081, m[1] - 0.037]
        } else {
            [0.548, 0.498]
        }),
        start: 0.456,
        end: 0.612,
    });
    let (hz, t, at) = (p.hz, &clock.t, &clock.at);
    let (first, last, end) = (at[0], at[at.len() - 1], t[t.len() - 1]);
    let gate = clock.col(|i| {
        smoother(t[i], 0.04, first + 0.12) * (1. - smoother(t[i], last - 0.06, end - 0.061))
    });
    // Progress never stops inside the working interval, or each half stroke
    // would halt at its boundary.
    let motion = smooth(
        &clock.col(|i| 0.5 * (clock.i[i] as f64 + clock.u[i])),
        0.072 * hz,
    );
    let theta: Col = motion.iter().map(|u| PI2 * u).collect();
    let rate: Col = theta
        .iter()
        .map(|x| x + 0.067 * (2. * x).sin() * p.life)
        .collect();
    let advance = clock.col(|i| {
        let u = clock.u[i];
        let waves = [1., 2., 3.].map(|k| (PI * u * k).sin());
        let w = limit(u + combine(&waves, &m[2..])[0], 0., 1., 0.026);
        if clock.i[i].is_multiple_of(2) {
            w
        } else {
            1. - w
        }
    });
    let advance = smooth(&advance, 0.025 * hz);
    let press = if wipe {
        advance.clone()
    } else {
        rate.iter().map(|x| 0.5 - 0.5 * x.cos()).collect()
    };
    let drive = Drive {
        stern: ahead(&press, hz, 0.054, 0.044),
        dynamics: ahead(&press, hz, 0.027, 0.041),
        step: ahead(&press, hz, 0.092, 0.074),
        press,
    };
    let seed = p.seed as f64;
    let breath = clock.col(|i| {
        (0.66 * (t[i] * 3.46 + seed * 0.033).sin() + 0.34 * (t[i] * 2.54 - seed * 0.17).cos())
            * p.life
    });
    let lifted = if wipe { 0.088 } else { 0.031 };
    let heel: Col = drive.step.iter().map(|v| lifted * v).collect();
    let stance = plant(
        &clock,
        t,
        &Plan {
            sign: -sign,
            width: p.width,
            stagger: if wipe { 0.186 } else { 0.117 },
            heel: &heel,
            step: 0,
            around: None,
            turn: 0.,
            distance: 0.,
            outward: 0.182,
        },
    );
    Station {
        p,
        sign,
        gate,
        motion,
        theta,
        rate,
        advance,
        drive,
        breath,
        heel,
        stance,
        clock,
    }
}

pub(in crate::stride) struct Cloth {
    pub center: Vec<Vec3>,
    pub yaw: Col,
}

pub(in crate::stride) struct Spoon {
    tip: Vec<Vec3>,
    rotation: Vec<Mat3>,
    bowl: Vec3,
    request: Request,
}

pub(in crate::stride) enum Tool {
    Cloth(Cloth),
    Spoon(Spoon),
}

/// The targets of both hands.
pub(in crate::stride) struct Layout {
    /// The steadying hand.
    pub anchor: Request,
    pub anchor_signal: Vec<Vec3>,
    /// The working hand: its contact, a first guess of the wrist, its elbow.
    pub goal: Vec<Vec3>,
    pub signal: Vec<Vec3>,
    pub guide: Vec<Vec3>,
    pub watch: Vec<Vec3>,
    pub tool: Tool,
}

pub(in crate::stride) fn place(a: &Station) -> Layout {
    let (p, clock, k, n) = (&a.p, &a.clock, a.sign, a.clock.len());
    let (pos, rot, h, wipe) = (p.place(), p.rotation(), p.height, p.wipes());
    let at = |v: Vec3| add(pos, mv(&rot, [v[0], h + v[1], v[2]]));
    let turn = |v: Vec3| mv(&rot, v);
    // The other hand holds a low wooden cross handle in both tasks.
    let stay = at(if wipe {
        [-k * 0.235, 0.106, -0.054]
    } else {
        [-k * 0.235, 0.121, -0.013]
    });
    let anchor = Request {
        center: vec![stay; n],
        axis: vec![unit(turn([k, 0., 0.])); n],
        inward: vec![turn([k * 0.14, -1., -0.366]); n],
        guide: vec![turn([-k * 0.854, -0.53, -1.04]); n],
        bend: 0.291,
        smooth: 0.032,
        tilt: -0.257,
    };
    let anchor_signal = vec![add(stay, turn([-k * 0.012, 0.017, -0.065])); n];
    let (wide, fore, angle) = (clock.vary(0, 0.), clock.vary(1, 0.), clock.vary(2, 0.));
    if wipe {
        let lane = clock.vary(3, 0.);
        let mut out = Layout {
            anchor,
            anchor_signal,
            goal: vec![],
            signal: vec![],
            guide: vec![],
            watch: vec![],
            tool: Tool::Cloth(Cloth {
                center: vec![],
                yaw: vec![],
            }),
        };
        let mut cloth = Cloth {
            center: vec![],
            yaw: vec![],
        };
        for i in 0..n {
            // Neighbouring swaths overlap. The hand changes lanes without
            // reversing in both axes at once.
            let sweep = (PI * (a.motion[i] / clock.n as f64 - 0.5)).sin();
            let x = k
                * (0.116
                    + 0.119 * p.direction * sweep
                    + 0.048 * (a.theta[i] + 0.177).sin()
                    + 0.01 * lane[i]);
            let r = p.radius * (1. + 0.066 * wide[i]);
            let z = (a.advance[i] - 0.5) * 0.248 * r + 0.009 * fore[i];
            let yaw =
                p.orientation * RAD + k * (-0.337 + 0.109 * a.theta[i].cos() + 0.095 * angle[i]);
            // Stop the outer corners at the rim, not the centre.
            let (sin, cos) = (yaw - p.orientation * RAD).sin_cos();
            let margin = 0.339 - 0.0675 * cos - 0.072 * sin.abs();
            let edge = 0.258 - 0.072 * cos - 0.0675 * sin.abs();
            let center = at([
                limit(x, -margin, margin, 0.016),
                0.046,
                limit(z, -edge, edge, 0.009),
            ]);
            let finger = mv(&ry(yaw), EZ);
            let goal = wipe_contact(center, finger);
            out.goal.push(goal);
            out.signal
                .push(add(sub(goal, scale(finger, 0.043)), scale(EY, 0.071)));
            out.guide.push(turn([
                k * (0.73 + 0.152 * a.drive.press[i]),
                -0.372,
                -0.836,
            ]));
            out.watch.push(add(center, scale(finger, 0.073)));
            cloth.center.push(center);
            cloth.yaw.push(yaw);
        }
        out.tool = Tool::Cloth(cloth);
        return out;
    }
    let (last, end) = (clock.at[2 * clock.n], clock.t[n - 1]);
    let bowl = at([0.019 * k, 0., 0.]);
    let mut spoon = Spoon {
        tip: vec![],
        rotation: vec![],
        bowl,
        request: Request {
            center: vec![],
            axis: vec![],
            inward: vec![turn([-k, -0.169, -0.397]); n],
            guide: vec![turn([k * 0.747, -0.583, -0.829]); n],
            bend: 0.349,
            smooth: 0.031,
            tilt: -0.428,
        },
    };
    let (mut signal, mut watch) = (vec![], vec![]);
    for i in 0..n {
        // The tip stays on a smaller circle than the hand, and inside the
        // bowl until the spoon is clear of the far rim.
        let (sin, cos) = (a.rate[i].sin() * k * p.direction, a.rate[i].cos());
        let release = smoother(clock.t[i], last - 0.08, end - 0.071);
        let initial = 1. - smoother(clock.t[i], 0., clock.at[0] + 0.042);
        let u = 1. - 0.44 * release - 0.414 * initial;
        let span = 0.083 * u * p.radius * (1. + 0.063 * wide[i]);
        let height = 0.048 + 0.014 * (a.theta[i] - 0.42).sin() + 0.098 * release + 0.049 * initial;
        let mut tip = add(bowl, turn([span * sin, height, -span * cos]));
        let axis = unit(turn([
            k * (0.297 + 0.049 * angle[i]) + 0.094 * sin,
            1.,
            -0.253 - 0.127 * cos,
        ]));
        tip = add(tip, turn([-k * 0.008, 0., 0.011]));
        // Give way at the rim, where the inclined shaft needs room.
        let rise = (h + 0.162 - tip[1]) / axis[1];
        let mut out = sub(add(tip, scale(axis, rise)), bowl);
        out[1] = 0.;
        let over = 0.006 * softplus((length(out) - 0.137) / 0.006);
        tip = sub(tip, scale(unit(out), over));
        let goal = add(tip, scale(axis, 0.236));
        spoon.tip.push(tip);
        spoon
            .rotation
            .push(mul_mat(&align(EY, axis), &ry(a.rate[i] * 0.17)));
        spoon.request.center.push(goal);
        spoon.request.axis.push(unit(axis));
        signal.push(add(goal, turn([0.016 * k, -0.014, -0.078])));
        // The reference reuses the name of the span here, so the eyes follow a
        // circle that grows with the height of the handle.
        watch.push(add(
            bowl,
            turn([0.48 * rise * sin, 0.069, -0.3 * rise * cos]),
        ));
    }
    Layout {
        anchor,
        anchor_signal,
        goal: spoon.request.center.clone(),
        signal,
        guide: vec![],
        watch,
        tool: Tool::Spoon(spoon),
    }
}

/// Where the palm pushes on the folded cloth.
pub(in crate::stride) fn wipe_contact(center: Vec3, finger: Vec3) -> Vec3 {
    sub(add(center, scale(EY, 0.012)), scale(finger, 0.024))
}

/// The pulse of a station, possibly on another time line.
pub(in crate::stride) struct Flow<'a> {
    pub hz: f64,
    /// The working side per frame.
    pub sign: &'a [f64],
    pub gate: &'a [f64],
    pub drive: &'a Drive,
    pub breath: &'a [f64],
    pub goal: &'a [Vec3],
}

pub(in crate::stride) fn follow(p: &Fixture, a: &Flow, u: &Support) -> Stoop {
    let n = a.sign.len();
    let cue = |x: &Col, span: f64| -> Col {
        let level = mean(x);
        x.iter()
            .map(|x| limit(x - level, -span, span, 0.15 * span))
            .collect()
    };
    let target = ahead(&component(a.goal, 0), a.hz, 0.082, 0.092);
    let middle = mean(&target);
    let work = ahead(a.gate, a.hz, 0.132, 0.104);
    let (h, dz) = ((0.783 - p.height) / 0.11, (p.depth - 0.484) / 0.118);
    let angle = p.orientation * RAD;
    let (shift, lower, advance) = (
        cue(&u.shift, 0.061),
        cue(&u.lower, 0.049),
        cue(&u.advance, 0.062),
    );
    let (lean, lean_hips) = (cue(&u.lean, 13.), cue(&u.lean, 15.));
    let (pelvis, twist) = (cue(&u.pelvis, 17.), cue(&u.twist, 19.));
    let (slope, side) = (cue(&u.slope, 9.1), cue(&u.side, 7.));
    let mut out = Stoop::empty(n);
    for i in 0..n {
        let (g, q, k, breath) = (a.drive.stern[i], a.drive.step[i], a.sign[i], a.breath[i]);
        let drift = target[i] - middle;
        let (pitch, y, hips, z, yaw, roll) = if p.wipes() {
            (
                27.1 + 11.6 * h + 4.3 * dz + 12.4 * g + 4.9 * p.pressure * work[i],
                0.864 - 0.028 * h - 0.023 * q,
                11. + 6.2 * h + 9.4 * q,
                0.061 + 0.069 * q + 0.042 * dz,
                0.069 + 0.187 * g,
                0.039 + 0.069 * g + 0.033 * work[i],
            )
        } else {
            (
                15.3 + 6.5 * h + 2.2 * dz + 4.4 * g + 2.4 * work[i],
                0.883 - 0.017 * h - 0.008 * q,
                4.9 + 3.2 * h + 3.33 * q,
                0.029 + 0.028 * q + 0.038 * dz,
                0.017 + 0.074 * g,
                0.016 + 0.033 * g,
            )
        };
        out.nominal.push([
            0.317 * p.offset + 0.187 * drift + 0.25 * shift[i] - k * 0.012,
            y - 0.145 * lower[i] + 0.0032 * breath,
            z + 0.37 * advance[i] + 0.008 * work[i],
        ]);
        out.pitch
            .push((pitch + 1.24 * breath + 0.219 * lean[i]) * RAD);
        out.hip_pitch.push((hips + 0.15 * lean_hips[i]) * RAD);
        out.turn.push(
            0.291 * angle - 0.28 * k * yaw
                + 0.247 * drift
                + 0.11 * p.offset
                + 0.202 * RAD * pelvis[i],
        );
        out.twist.push(
            0.518 * angle - k * yaw + 0.56 * drift + 0.68 * p.offset + 0.317 * RAD * twist[i],
        );
        let roll = -k * roll + 0.106 * slope[i] * RAD + 0.011 * breath;
        out.roll.push(roll);
        out.side
            .push(0.515 * p.offset + 0.403 * drift + 0.016 * k + 0.223 * side[i] * RAD);
        out.hip_roll.push(roll * 0.277 + 0.005 * breath);
    }
    out
}

/// What a flat hand on the cloth is short of, before the palm is solved.
pub(in crate::stride) fn reach_flat(
    s: f64,
    root: &[Vec3],
    r: &World,
    signal: &[Vec3],
    guide: &[Vec3],
) -> Vec<Vec3> {
    (0..root.len())
        .map(|i| {
            let origin = add(root[i], joint_offset(&r[i], wrist(s) - 2));
            let (.., tip) = aim_joint(origin, signal[i], guide[i], s, 0.262, 2.321, 0.022);
            sub(signal[i], tip)
        })
        .collect()
}

/// The palm and all fingers on the cloth.
pub(in crate::stride) fn wipe_hand(
    s: f64,
    root: &[Vec3],
    r: &mut World,
    goal: &[Vec3],
    finger: &[Vec3],
    guide: &[Vec3],
    hz: f64,
) {
    let n = root.len();
    push_pose(
        s,
        root,
        r,
        goal,
        &vec![[0., -1., 0.]; n],
        finger,
        guide,
        &vec![1.; n],
        &vec![0.13; n],
        n / 2,
        hz,
        0.252,
        0.025,
        [0.376, 0.417, 0.215],
    );
}

impl Stoop {
    pub(super) fn empty(n: usize) -> Self {
        let col = || Col::with_capacity(n);
        Self {
            nominal: Vec::with_capacity(n),
            pitch: col(),
            hip_pitch: col(),
            turn: col(),
            twist: col(),
            roll: col(),
            side: col(),
            hip_roll: col(),
            offset: vec![[0.; 3]; n],
            bend: vec![0.; n],
            wind: vec![0.; n],
        }
    }

    /// Move the trunk by a part of what the left and the right arm miss.
    pub(in crate::stride) fn give(&mut self, left: &[Vec3], right: &[Vec3], part: f64, hz: f64) {
        let bias = lean_to_worse(left, right, 0.001);
        let share: Vec<Vec3> = bias.iter().map(|&v| scale(v, part)).collect();
        let d = smooth3(&share, 0.074 * hz);
        let uneven: Col = left
            .iter()
            .zip(right)
            .map(|(l, r)| l[2] - r[2] - 0.37 * (l[1] - r[1]))
            .collect();
        let uneven = smooth(&uneven, 0.048 * hz);
        for i in 0..bias.len() {
            self.offset[i] = limit3(
                add(self.offset[i], d[i]),
                [-0.124, -0.148, -0.121],
                [0.124, 0.063, 0.139],
                0.013,
            );
            let pull = 0.652 * (bias[i][2] - 0.77 * bias[i][1]);
            self.bend[i] = limit(self.bend[i] + pull, -0.195, 0.293, 0.026);
            self.wind[i] = limit(self.wind[i] + 0.841 * uneven[i], -0.314, 0.31, 0.015);
        }
    }
}

/// Free arms and the gaze on the work. Returns the pose before the gaze.
pub(in crate::stride) fn look_at_work(
    r: &mut World,
    root: &[Vec3],
    h: &[f64],
    look: &Look,
) -> World {
    free_arms(r, h, [0.142, 0.28], [0.856, 0.072], 0.263);
    let pre = r.clone();
    angle_look(r, &pre, root, look);
    pre
}

pub(in crate::stride) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Fixture::deserialize(cfg).map_err(|e| AjianError::Message(e.to_string()))?;
    p.check()?;
    let a = station(p);
    let (p, hz, n) = (&a.p, a.p.hz, a.clock.len());
    let m = place(&a);
    let (h, feet) = (&a.stance.h, &a.stance.feet);
    let right = a.sign > 0.;
    let wrists = if right {
        [m.anchor_signal.clone(), m.signal.clone()]
    } else {
        [m.signal.clone(), m.anchor_signal.clone()]
    };
    let policy = body_response(&wrists, feet, h, hz, p.mode);
    let flow = Flow {
        hz,
        sign: &vec![a.sign; n],
        gate: &a.gate,
        drive: &a.drive,
        breath: &a.breath,
        goal: &m.goal,
    };
    let mut body = follow(p, &flow, &policy);
    for _ in 0..5 {
        let (root, r) = body.pose(h, feet, &a.drive, hz);
        let held = reach_grip(-a.sign, &root, &r, &m.anchor, hz).excess;
        let busy = match &m.tool {
            Tool::Cloth(_) => reach_flat(a.sign, &root, &r, &m.signal, &m.guide),
            Tool::Spoon(x) => reach_grip(a.sign, &root, &r, &x.request, hz).excess,
        };
        let (left, right) = if right {
            (&held, &busy)
        } else {
            (&busy, &held)
        };
        body.give(left, right, 0.761, hz);
    }
    let (root, mut r) = body.pose(h, feet, &a.drive, hz);
    look_at_work(
        &mut r,
        &root,
        h,
        &Look {
            t: &a.clock.t,
            hz,
            seed: p.seed as f64,
            aim: &ahead3(&m.watch, hz, 0.127, 0.159),
            weight: &vec![0.831; n],
            prior: &vec![0.; n],
            span: 0.918,
            limit_down: 1.302,
        },
    );
    for s in [-1., 1.] {
        match &m.tool {
            _ if s != a.sign => take_grip(s, &root, &mut r, &m.anchor, hz),
            Tool::Spoon(x) => take_grip(s, &root, &mut r, &x.request, hz),
            Tool::Cloth(x) => {
                let finger: Vec<Vec3> = x.yaw.iter().map(|&y| mv(&ry(y), EZ)).collect();
                wipe_hand(s, &root, &mut r, &m.goal, &finger, &m.guide, hz);
            }
        }
    }
    let wipe = p.wipes();
    let (first, strokes, last) = if wipe {
        ("压稳托盘", ["向前擦", "顺弧线收回"], "收力")
    } else {
        ("扶稳锅柄", ["搅过远端", "转回身前"], "提勺")
    };
    let mut events = vec![(first.to_owned(), a.clock.at[0])];
    events.extend(stroke_cues(&a.clock, strokes));
    events.push((last.to_owned(), a.clock.t[n - 1] - 0.058));
    let scene = geometry(p, &a.clock.t, m.anchor.center[0], &m.tool);
    Ok(super::respond(&root, &r, hz, cues(events), scene))
}

/// A cross handle on two posts of this length, around its own middle.
pub(in crate::stride) fn cross_handle(c: Vec3, bottom: f64) -> [Value; 3] {
    let [x, y, z] = c;
    let post = |s: f64| {
        let x = x + 0.07 * s;
        tube([x, y, z], [x, bottom, z], 0.0087, DEEP)
    };
    [
        tube([x - 0.073, y, z], [x + 0.073, y, z], 0.0128, WOOD),
        post(-1.),
        post(1.),
    ]
}

pub(in crate::stride) fn geometry(p: &Fixture, t: &[f64], stay: Vec3, tool: &Tool) -> Scene {
    let mut room = room();
    let (pos, rot) = (p.place(), p.rotation());
    room.blocks.extend(stand_table(
        pos,
        p.height,
        p.orientation * RAD,
        1.038,
        0.634,
    ));
    let station = add(pos, scale(EY, p.height));
    let at = |v: Vec3| mv(&tr(&rot), sub(v, station));
    let [x, y, z] = at(stay);
    let bottom = match tool {
        Tool::Cloth(_) => 0.034,
        Tool::Spoon(_) => 0.079,
    };
    let mut parts = cross_handle([x, y, z], bottom).to_vec();
    match tool {
        Tool::Cloth(cloth) => {
            parts.push(box_part([0., 0.012, 0.], [0.702, 0.024, 0.534], GREEN));
            parts.push(box_part([0., 0.026, 0.], [0.681, 0.009, 0.512], GLAZE));
            for j in [-1., 1.] {
                parts.push(box_part(
                    [0.348 * j, 0.031, 0.],
                    [0.008, 0.027, 0.538],
                    DEEP,
                ));
                parts.push(box_part(
                    [0., 0.031, 0.264 * j],
                    [0.696, 0.027, 0.008],
                    DEEP,
                ));
            }
            let pad = vec![
                box_part([0.; 3], [0.135, 0.027, 0.144], ORANGE),
                box_part([0., 0.008, 0.], [0.122, 0.014, 0.133], COTTON),
                box_part([-0.046, 0.016, 0.], [0.006, 0.002, 0.132], LINE),
            ];
            let turn: Vec<Mat3> = cloth.yaw.iter().copied().map(ry).collect();
            room.objects.push(object_motion(
                "折叠布巾",
                t,
                &cloth.center,
                &turn,
                pad,
                None,
                None,
            ));
        }
        Tool::Spoon(spoon) => {
            let c = at(spoon.bowl);
            let bowl = json!([
                [0., 0.],
                [0., 0.129],
                [0.018, 0.144],
                [0.071, 0.158],
                [0.154, 0.165],
                [0.157, 0.164, GOLD],
                [0.161, 0.16],
                [0.16, 0.153, GLAZE],
                [0.027, 0.134, GLAZE],
                [0.027, 0.]
            ]);
            parts.push(turned_part(c, bowl, GREEN, 44));
            parts.push(cylinder(
                [c[0], 0.079, c[2]],
                0.146,
                0.008,
                [0.904, 0.635, 0.239],
                None,
                44,
            ));
            parts.push(tube(
                [x - 0.081, 0.081, z],
                [x + 0.081, 0.081, z],
                0.018,
                DEEP,
            ));
            parts.push(tube([x, 0.078, z], [c[0], 0.078, 0.], 0.016, DEEP));
            let ring =
                |y: f64, r: f64, long: f64, tone| cylinder([0., y, 0.], r, long, tone, None, 26);
            let shaft = vec![
                ring(0.186, 0.0115, 0.302, WOOD),
                ring(0.299, 0.0125, 0.068, ORANGE),
                sphere([0., 0.028, 0.], 0.026, 1.732, WOOD),
                ring(0.337, 0.012, 0.005, GOLD),
            ];
            room.objects.push(object_motion(
                "长柄木勺",
                t,
                &spoon.tip,
                &spoon.rotation,
                shaft,
                None,
                None,
            ));
        }
    }
    room.blocks.extend(place_parts(station, rot, parts));
    room
}
