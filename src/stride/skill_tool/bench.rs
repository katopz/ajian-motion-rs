//! A vertical press under a foot pump, and rolling dough on a table. The
//! mechanism sets the path of a rigid bar that both hands hold from above.
use super::{
    ahead, ahead3,
    clock::{Clock, Pace},
    component, cues, free_arms,
    grip::*,
    limit3, mean, or,
    scene::{room, tube, whole_center, FLAX, LEVEL, LINE, ORANGE, STEEL},
    stance::{plant, Plan, Stance},
    support::{body_response, Support},
    within, Scene, Side, Source,
};
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, Mat3, Vec3};
use crate::rig::IDENTITY;
use crate::stride::{
    action::{legs_from_anchors, spine, Anchor},
    refuse,
    skill_gaze::{angle_look, Look},
    skill_object::*,
    skills::Response,
    state::Col,
    vectors::*,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::f64::consts::PI;

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::stride) enum Kind {
    Pump,
    Roll,
}

/// Metres and degrees. A zero takes the default of the mechanism.
#[derive(Deserialize)]
pub(in crate::stride) struct Worktop {
    pub kind: Kind,
    pub cycles: usize,
    pub lead: Side,
    pub height: f64,
    pub handle: f64,
    pub width: f64,
    pub grip: f64,
    pub range: f64,
    pub offset: f64,
    pub tempo: f64,
    pub load: f64,
    pub life: f64,
    pub yaw: f64,
    pub mode: Source,
    pub seed: u64,
    pub hz: f64,
}

impl Worktop {
    fn check(&self) -> Result<(), AjianError> {
        let p = self;
        let pump = p.kind == Kind::Pump;
        let (low, high, aside) = if pump {
            (0.585, 0.749, 0.07)
        } else {
            (0.668, 0.908, 0.179)
        };
        let ok = (1..=14).contains(&p.cycles)
            && within(p.range, 0.68, 1.129)
            && (p.height == 0. || within(p.height, low, high))
            && (p.handle == 0. || within(p.handle, 0.296, 0.482))
            && within(p.width, 0.196, 0.337)
            && (p.grip == 0. || within(p.grip, 0.162, 0.348))
            && p.offset.abs() <= aside
            && p.yaw.abs() <= 22.
            && within(p.tempo, 0.723, 1.324)
            && within(p.life, 0., 1.31)
            && within(p.load, 0., 1.11)
            && within(p.hz, 30., 120.);
        if ok {
            Ok(())
        } else {
            refuse("Worktop setting outside range")
        }
    }
}

/// How the trunk leans over the work, and what the reach adds to it.
pub(in crate::stride) struct Stoop {
    pub nominal: Vec<Vec3>,
    pub pitch: Col,
    pub hip_pitch: Col,
    pub turn: Col,
    pub twist: Col,
    pub roll: Col,
    pub side: Col,
    pub hip_roll: Col,
    pub offset: Vec<Vec3>,
    pub bend: Col,
    pub wind: Col,
}

/// The pulse at the chest, the shoulders and the hands.
pub(in crate::stride) struct Drive {
    pub press: Col,
    pub stern: Col,
    pub dynamics: Col,
    pub step: Col,
}

impl Stoop {
    pub fn pose(
        &self,
        h: &[f64],
        feet: &[Anchor; 2],
        drive: &Drive,
        hz: f64,
    ) -> (Vec<Vec3>, World) {
        let n = h.len();
        let mut root: Vec<Vec3> = (0..n)
            .map(|i| add(self.nominal[i], self.offset[i]))
            .collect();
        let mut r: World = (0..n)
            .map(|i| {
                let twist = self.twist[i] + self.wind[i];
                let mut r = spine(
                    h[i],
                    self.pitch[i] + self.bend[i],
                    self.hip_pitch[i] + 0.716 * self.bend[i],
                    self.turn[i],
                    twist,
                    self.hip_roll[i],
                    self.roll[i],
                    self.side[i],
                    0.751 + 0.191 * drive.dynamics[i],
                    self.twist[i] * 0.45,
                    self.roll[i] * 0.36,
                    0.,
                );
                for (s, j) in [(-1., 6), (1., 32)] {
                    let clavicle = xyz(
                        0.,
                        -s * (0.187 + 0.06 * drive.press[i]),
                        -s * (0.083 + 0.066 * drive.stern[i]),
                    );
                    r[j] = mul_mat(&r[j], &clavicle);
                }
                r
            })
            .collect();
        legs_from_anchors(&mut root, &mut r, feet, hz, 0.154, 0.064, None);
        (root, r)
    }
}

struct Bench<'a> {
    p: &'a Worktop,
    clock: Clock,
    stance: Stance,
    drive: Drive,
    breath: Col,
    /// 1 with the left side in front.
    sign: f64,
    width: f64,
    surface: f64,
    plate: f64,
}

/// The bar, and what it is part of.
struct Mechanism {
    center: Vec<Vec3>,
    yaw: Col,
    watch: Vec<Vec3>,
    /// How far the bar goes.
    reach: f64,
    place: Vec3,
    plate: Vec3,
    spin: Col,
}

const BEAM: f64 = 0.042;

fn program(p: &Worktop) -> Bench<'_> {
    let pump = p.kind == Kind::Pump;
    let strokes = if pump {
        [0.436 + 0.137 * p.load, 0.389 + 0.046 * p.load]
    } else {
        [0.516 + 0.127 * p.load, 0.484 + 0.045 * p.load]
    };
    let clock = Clock::new(&Pace {
        tool: None,
        count: p.cycles,
        hz: p.hz,
        tempo: p.tempo,
        life: p.life,
        seed: p.seed,
        step: 0,
        change: 0.,
        strokes: Some(strokes),
        start: 0.323,
        end: 0.476,
    });
    let sign = if p.lead == Side::Left { 1. } else { -1. };
    let drive = Drive {
        press: clock.work(0.019),
        stern: clock.drive(0.049),
        step: clock.drive(0.091),
        dynamics: clock.drive(0.029),
    };
    let lifted = if pump { 0.046 } else { 0.086 };
    let heel: Col = drive.step.iter().map(|v| lifted * v).collect();
    let mut stance = plant(
        &clock,
        &clock.t,
        &Plan {
            sign,
            width: p.width,
            stagger: if pump { 0.225 } else { 0.206 },
            heel: &heel,
            step: 0,
            around: None,
            turn: 0.,
            distance: 0.,
            outward: 0.181,
        },
    );
    let plate = if pump { 0.028 } else { 0. };
    if pump {
        let foot = &mut stance.feet[usize::from(sign < 0.)];
        for p in &mut foot.ank {
            p[1] += plate;
        }
    }
    let seed = p.seed as f64;
    let breath = clock.col(|i| {
        0.63 * (clock.t[i] * 3.816 + seed * 0.471).sin()
            + 0.37 * (clock.t[i] * 2.674 - seed * 0.02).cos()
    });
    Bench {
        p,
        sign,
        width: or(p.grip, if pump { 0.226 } else { 0.314 }),
        surface: or(p.height, if pump { 0.616 } else { 0.793 }),
        plate,
        clock,
        stance,
        drive,
        breath,
    }
}

fn mechanism(a: &Bench) -> Mechanism {
    let (p, clock, g) = (a.p, &a.clock, &a.drive.press);
    let n = clock.len();
    match p.kind {
        // One rigid handle on a guided stem. The offset moves the whole pump
        // under the shoe that stays on its plate.
        Kind::Pump => {
            let h = a.surface;
            let reach = ((h + 0.452).min(1.142) - h) * p.range;
            let place = [p.offset, 0., or(p.handle, 0.397)];
            let center: Vec<Vec3> = (0..n)
                .map(|i| {
                    // A stronger press takes longer to slow down.
                    let brake = 0.027 * (0.42 + p.load) * (PI * g[i]).sin().powi(2);
                    add(place, [0., h + (1. - g[i] + brake) * reach, 0.])
                })
                .collect();
            Mechanism {
                watch: center
                    .iter()
                    .map(|&c| add(c, [-a.sign * 0.014, -0.115, 0.051]))
                    .collect(),
                center,
                yaw: vec![p.yaw * RAD; n],
                reach,
                place,
                plate: [-a.sign * p.width * 0.5, 0., 0.117],
                spin: vec![],
            }
        }
        Kind::Roll => {
            let reach = 0.289 * p.range;
            let place = [p.offset, a.surface, or(p.handle, 0.36) + 0.135];
            let (swing, drift, wander) =
                (clock.vary(1, 0.), clock.vary(3, 0.033), clock.vary(2, 0.));
            let step = clock.col(|i| reach * g[i] * (1. + 0.036 * swing[i]));
            let yaw = clock.col(|i| p.yaw * RAD + 0.028 * a.breath[i] + 0.024 * drift[i]);
            let (center, watch) = (0..n)
                .map(|i| {
                    let lateral = 0.016 * wander[i] + 0.009 * p.life * (2.14 * clock.t[i]).sin();
                    let squash = 0.0043 * (PI * g[i]).sin().powi(2);
                    let height = 0.029 + 0.023 + BEAM - squash;
                    let turn = ry(yaw[i]);
                    let center = add(place, mv(&turn, [lateral, height, step[i] - 0.123]));
                    (center, add(center, mv(&turn, [lateral, 0., 0.077])))
                })
                .unzip();
            Mechanism {
                center,
                yaw,
                watch,
                reach,
                place,
                plate: [0.; 3],
                spin: step.iter().map(|v| v / BEAM).collect(),
            }
        }
    }
}

/// Thumbs to the middle, palms down.
fn hands(a: &Bench, m: &Mechanism) -> [Request; 2] {
    let pump = a.p.kind == Kind::Pump;
    let (pitch, more, out) = if pump {
        (0.173, 0.073, 0.946)
    } else {
        (0.166, 0.233, 0.776)
    };
    [-1., 1.].map(|s| {
        let track = |f: &dyn Fn(usize, &Mat3) -> Vec3| -> Vec<Vec3> {
            (0..m.center.len()).map(|i| f(i, &ry(m.yaw[i]))).collect()
        };
        let g = &a.drive.press;
        Request {
            center: track(&|i, turn| add(m.center[i], scale(mv(turn, EX), s * (0.5 * a.width)))),
            axis: track(&|_, turn| unit(scale(mv(turn, EX), -s))),
            inward: track(&|i, turn| mv(turn, [0.04 * s, -0.99, -(pitch + more * g[i])])),
            guide: track(&|i, turn| {
                mv(
                    turn,
                    [s * (out + 0.193 * g[i]), -0.592 - 0.092 * g[i], -0.87],
                )
            }),
            bend: 0.238,
            smooth: 0.024,
            tilt: -0.134,
        }
    })
}

fn stoop(a: &Bench, m: &Mechanism, u: &Support) -> Stoop {
    let (p, clock, sg, power) = (a.p, &a.clock, a.sign, a.p.load);
    let n = clock.len();
    let varying = |x: &Col, span: f64| -> Col {
        let level = mean(x);
        x.iter()
            .map(|x| limit(x - level, -span, span, 0.045 * span))
            .collect()
    };
    let route = ahead(&component(&m.center, 0), p.hz, 0.114, 0.079);
    let far = ahead(&component(&m.center, 2), p.hz, 0.08, 0.081);
    let (shift, lower, advance) = (
        varying(&u.shift, 0.052),
        varying(&u.lower, 0.071),
        varying(&u.advance, 0.067),
    );
    let (lean, pelvis, twist) = (
        varying(&u.lean, 17.),
        varying(&u.pelvis, 19.),
        varying(&u.twist, 18.),
    );
    let (slope, side) = (varying(&u.slope, 6.), varying(&u.side, 7.));
    let phase = clock.vary(1, 0.043);
    let mut out = Stoop {
        nominal: Vec::with_capacity(n),
        pitch: vec![],
        hip_pitch: vec![],
        turn: vec![],
        twist: vec![],
        roll: vec![],
        side: vec![],
        hip_roll: vec![],
        offset: vec![[0.; 3]; n],
        bend: vec![0.; n],
        wind: vec![0.; n],
    };
    for i in 0..n {
        let (g, load) = (a.drive.stern[i], a.drive.step[i]);
        let life = a.breath[i] * p.life;
        let (x, y, z, bend, hips, roll, torque);
        match p.kind {
            // With one foot on the base, the pelvis goes forward and down
            // before full compression. The upper back returns last.
            Kind::Pump => {
                let high = 0.891 - 0.159 * (1.006 - a.surface - m.reach).max(0.);
                let effort = (0.642 - a.surface) / 0.12;
                x = sg * (-0.012 - 0.028 * load);
                z = 0.014 + (0.064 + 0.031 * power) * load;
                y = high - (0.061 + 0.039 * power + 0.031 * effort) * load;
                bend = 13. + (0.59 + 0.41 * power) * (29. + 6.1 * effort) * g;
                hips = 4. + (0.83 + 0.19 * power) * (20. + 4.1 * effort) * load;
                roll = sg * (0.015 + 0.019 * load);
                torque = 0.018 * sg + 0.03 * sg * load;
            }
            Kind::Roll => {
                let deficit = (0.793 - a.surface) / 0.117;
                x = 0.011 * sg - 0.019 * sg * load;
                z = 0.017 + (0.079 + 0.022 * power) * load + 0.27 * (far[i] - 0.52);
                y = 0.872 - 0.023 * load - 0.032 * deficit;
                bend = 19. + 13. * deficit + (0.85 + 0.15 * power) * g * 19. * p.range;
                hips = 8. + 5.2 * deficit + 15. * load * p.range;
                roll = sg * (0.026 + 0.024 * load);
                torque = sg * (0.017 + 0.044 * load);
            }
        }
        let effort = 0.67 + 0.33 * a.drive.dynamics[i];
        out.nominal.push([
            x + 0.354 * route[i] + 0.3 * shift[i],
            y - 0.185 * lower[i] + 0.0042 * life,
            z + 0.34 * advance[i] + 0.0047 * 0.074 * phase[i],
        ]);
        out.pitch.push(limit(
            (bend + 0.437 * lean[i] + 1.73 * life) * RAD,
            0.061,
            1.174,
            0.049,
        ));
        out.hip_pitch
            .push((hips + 0.123 * lean[i] + 0.61 * life) * RAD);
        out.turn.push(
            0.231 * m.yaw[i] + 0.242 * pelvis[i] * RAD + 0.042 * sg * effort + 0.127 * route[i],
        );
        out.twist
            .push(0.597 * m.yaw[i] + 0.431 * twist[i] * RAD + torque + 0.593 * route[i]);
        out.roll.push(roll + 0.178 * slope[i] * RAD + 0.014 * life);
        out.side
            .push(0.496 * route[i] + 0.209 * side[i] * RAD - 0.27 * roll);
        out.hip_roll
            .push(0.22 * roll + sg * a.plate * 0.431 - 0.012 * sg * load + 0.005 * life);
    }
    out
}

pub(in crate::stride) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Worktop::deserialize(cfg).map_err(|e| AjianError::Message(e.to_string()))?;
    p.check()?;
    let (a, hz) = (program(&p), p.hz);
    let m = mechanism(&a);
    let requests = hands(&a, &m);
    let (h, feet) = (&a.stance.h, &a.stance.feet);
    let policy = body_response(&guesses(&requests), feet, h, hz, p.mode);
    let mut body = stoop(&a, &m, &policy);
    // One envelope for both hands, so that reach never stops the handle.
    for _ in 0..4 {
        let (root, r) = body.pose(h, feet, &a.drive, hz);
        let q = shortfall(&root, &r, &requests, &a.stance.axes, hz);
        let part: Vec<Vec3> = q.offset.iter().map(|&v| scale(v, 0.714)).collect();
        let d = smooth3(&part, 0.063 * hz);
        for i in 0..h.len() {
            let step = [d[i][0] * 1.13, d[i][1] * 0.922, d[i][2]];
            body.offset[i] = limit3(
                add(body.offset[i], step),
                [-0.115, -0.136, -0.109],
                [0.115, 0.06, 0.164],
                0.011,
            );
            let v = q.offset[i];
            let impulse = 0.97 * v[2] - 0.61 * v[1];
            body.bend[i] = limit(body.bend[i] + 0.67 * impulse, -0.19, 0.237, 0.017);
            let uneven = sub(q.left[i], q.right[i]);
            body.wind[i] = limit(
                body.wind[i] + 0.83 * (uneven[2] - 0.32 * uneven[1]),
                -0.241,
                0.241,
                0.013,
            );
        }
    }
    let (root, mut r) = body.pose(h, feet, &a.drive, hz);
    free_arms(&mut r, h, [0.061, 0.277], [0.923, 0.06], 0.384);
    let n = h.len();
    let pre = r.clone();
    angle_look(
        &mut r,
        &pre,
        &root,
        &Look {
            t: &a.clock.t,
            hz,
            seed: p.seed as f64,
            aim: &ahead3(&m.watch, hz, 0.088, 0.158),
            weight: &vec![0.768; n],
            prior: &vec![0.; n],
            span: 0.802,
            limit_down: 1.224,
        },
    );
    for (s, request) in [-1., 1.].into_iter().zip(&requests) {
        take_grip(s, &root, &mut r, request, hz);
    }
    let names = match p.kind {
        Kind::Pump => ["压到底", "提起"],
        Kind::Roll => ["向外滚", "擀回"],
    };
    let scene = match p.kind {
        Kind::Pump => pump_scene(&a, &m),
        Kind::Roll => roll_scene(&a, &m),
    };
    Ok(super::respond(
        &root,
        &r,
        hz,
        cues(stroke_cues(&a.clock, names)),
        scene,
    ))
}

/// The ends of the first two strokes and of the last one.
pub(super) fn stroke_cues<'a>(
    clock: &'a Clock,
    names: [&'static str; 2],
) -> impl Iterator<Item = (String, f64)> + 'a {
    (0..clock.n)
        .filter(|i| *i < 2 || i + 1 == clock.n)
        .flat_map(move |i| [1, 2].map(|j| (names[j - 1].to_owned(), clock.at[2 * i + j])))
}

fn pump_scene(a: &Bench, m: &Mechanism) -> Scene {
    let mut room = room();
    let (h, c, plate, w) = (a.surface - 0.098, m.place, m.plate, 0.5 * a.width);
    let base = &mut room.blocks;
    base.push(box_part(
        [plate[0], 0.014, plate[2] + 0.062],
        [0.155, 0.028, 0.319],
        DEEP,
    ));
    base.push(box_part([c[0], 0.023, c[2]], [0.213, 0.046, 0.103], DEEP));
    for s in [-1., 1.] {
        base.push(tube(
            [c[0] + 0.042 * s, 0.022, c[2]],
            [plate[0] + 0.054 * s, 0.014, plate[2] + 0.09],
            0.014,
            STEEL,
        ));
    }
    let ring = |y: f64, r: f64, long: f64, tone| cylinder([0., y, 0.], r, long, tone, None, 26);
    base.extend(place_parts(
        c,
        IDENTITY,
        vec![
            ring(h * 0.5, 0.028, h, GREEN),
            ring(0.061, 0.035, 0.039, STEEL),
            ring(0.092, 0.029, 0.019, GOLD),
            ring(h - 0.012, 0.032, 0.038, DEEP),
            ring(h - 0.045, 0.029, 0.013, GOLD),
            ring(h + 0.006, 0.025, 0.011, STEEL),
        ],
    ));
    let start = add(c, [0.024, 0.054, 0.]);
    let hose: Vec<Vec3> = (0..13)
        .map(|i| {
            let q = i as f64 * (1. / 12.);
            add(
                start,
                [
                    0.288 * q,
                    0.042 * (q * 3.5).sin() - 0.051 * q,
                    0.391 * q * q - 0.013 * (5. * q).sin(),
                ],
            )
        })
        .collect();
    base.extend(hose.windows(2).map(|x| tube(x[0], x[1], 0.007, STEEL)));
    base.push(tube(hose[11], hose[12], 0.012, ORANGE));
    // The rod is as long as this stroke needs.
    let level = component(&m.center, 1);
    let top = level.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let bottom = level.iter().copied().fold(f64::INFINITY, f64::min);
    let rod = (top - h + 0.012).min(bottom - 0.011);
    let mut parts = vec![
        ring(-0.5 * rod, 0.0105, rod, [0.624, 0.695, 0.693]),
        whole_center(cylinder(
            [0.; 3],
            0.011,
            2. * (w + 0.05),
            STEEL,
            Some(LEVEL),
            26,
        )),
        ring(-0.018, 0.019, 0.057, GREEN),
        ring(-0.054, 0.013, 0.016, GOLD),
    ];
    for s in [-1., 1.] {
        let band = |x: f64, r: f64, long: f64, tone| {
            cylinder([s * x, 0., 0.], r, long, tone, Some(LEVEL), 26)
        };
        parts.push(band(w, 0.0128, 0.116, DEEP));
        parts.push(band(w + 0.055, 0.0148, 0.009, GOLD));
        parts.push(band(w - 0.055, 0.014, 0.008, GOLD));
    }
    let turn: Vec<Mat3> = m.yaw.iter().copied().map(ry).collect();
    room.objects.push(object_motion(
        "打气筒把手和活塞",
        &a.clock.t,
        &m.center,
        &turn,
        parts,
        None,
        None,
    ));
    room
}

fn roll_scene(a: &Bench, m: &Mechanism) -> Scene {
    let mut room = room();
    let (c, w) = (m.place, 0.5 * a.width);
    room.blocks.extend(stand_table(
        [c[0], 0., c[2] + 0.046],
        a.surface,
        0.,
        1.18,
        0.684,
    ));
    let dough = json!([
        [0., 0.],
        [0., 0.144],
        [0.009, 0.157],
        [0.017, 0.145],
        [0.023, 0.111],
        [0.023, 0.]
    ]);
    room.blocks.extend(place_parts(
        c,
        ry(a.p.yaw * RAD),
        vec![
            box_part([0., 0.014, 0.], [0.571, 0.028, 0.497], LINE),
            box_part([0., 0.024, 0.], [0.568, 0.01, 0.489], BROWN),
            turned_part([0., 0.029, 0.], dough, [0.971, 0.836, 0.571], 44),
        ],
    ));
    let band =
        |x: f64, r: f64, long: f64, tone, n| cylinder([x, 0., 0.], r, long, tone, Some(LEVEL), n);
    let mut stem = vec![whole_center(band(0., 0.0128, 2. * w + 0.105, BROWN, 26))];
    for s in [-1., 1.] {
        stem.push(band(s * w, 0.0128, 0.112, LINE, 26));
        stem.push(band(s * (w + 0.051), 0.015, 0.013, FLAX, 26));
    }
    let (half, b) = ((w - 0.059).max(0.064), BEAM);
    let profile = json!([
        [-half, 0],
        [-half, 0.84 * b],
        [-half + 0.007, b],
        [half - 0.007, b],
        [half, b * 0.84],
        [half, 0.]
    ]);
    let mut barrel = turned_part([0.; 3], profile, WOOD, 32);
    barrel["rot"] = json!(LEVEL.as_flattened());
    let mut roller = vec![barrel];
    for s in [-1., 1.] {
        roller.push(band(s * (half - 0.019), b + 0.0005, 0.009, LINE, 26));
        roller.push(box_part(
            [s * (half - 0.018), b, 0.],
            [0.016, 0.002, 0.011],
            GOLD,
        ));
    }
    let align: Vec<Mat3> = m.yaw.iter().copied().map(ry).collect();
    let rolling: Vec<Mat3> = align
        .iter()
        .zip(&m.spin)
        .map(|(a, &s)| mul_mat(a, &xyz(s, 0., 0.)))
        .collect();
    for (name, turn, parts) in [
        ("擀面杖握柄", &align, stem),
        ("擀面杖滚筒", &rolling, roller),
    ] {
        room.objects.push(object_motion(
            name, &a.clock.t, &m.center, turn, parts, None, None,
        ));
    }
    room
}
