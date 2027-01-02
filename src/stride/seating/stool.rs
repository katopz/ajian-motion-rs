//! Side-load and leave a high seat, pivoting over its footbar. The two fitted
//! transfers run on different clocks: the second is no reversal of the first.
use crate::{
    format::AjianError,
    linalg::{cross, mv, np_round, Vec3},
    rng::Generator,
    stride::{
        action::{arm_vectors, from_world, legs_from_anchors, soften, spine, Anchor},
        kernels::combine,
        pose::ray,
        reach::joint_offset,
        refuse,
        skill_force::push_pose,
        skill_gaze::wrap,
        skill_low::rocker,
        skill_object::{box_part, cylinder, flat_room, BROWN, DEEP, GOLD, LEG, WOOD},
        skill_seat::field::phase_terms,
        skill_stairs::steps::environment,
        skills::Response,
        state::{Channels, Col},
        vectors::*,
        weights::group,
    },
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{f64::consts::PI, ops::Range};

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Side {
    Left,
    Right,
}

impl Side {
    fn sign(self) -> f64 {
        match self {
            Side::Left => -1.,
            Side::Right => 1.,
        }
    }

    pub fn other(self) -> Side {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Action {
    Enter,
    Leave,
    Both,
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Hands {
    Thighs,
    Loose,
}

/// Lengths in metres, times in seconds, angles in degrees.
#[derive(Clone, Deserialize)]
#[serde(default)]
pub(super) struct Stool {
    pub height: f64,
    pub footbar: f64,
    pub first: Side,
    pub leave: Side,
    pub action: Action,
    pub tempo: f64,
    pub hold: f64,
    pub before: f64,
    pub after: f64,
    pub width: f64,
    pub yaw: f64,
    pub look: f64,
    pub lean: f64,
    pub hands: Hands,
    pub life: f64,
    pub seed: u64,
    pub hz: f64,
}

impl Default for Stool {
    fn default() -> Self {
        Stool {
            height: 0.751,
            footbar: 0.249,
            first: Side::Right,
            leave: Side::Right,
            action: Action::Both,
            tempo: 1.,
            hold: 1.171,
            before: 0.682,
            after: 0.623,
            width: 0.202,
            yaw: 77.,
            look: -7.,
            lean: 6.,
            hands: Hands::Thighs,
            life: 0.95,
            seed: 595,
            hz: 60.,
        }
    }
}

impl Stool {
    pub fn closed(&self) -> bool {
        let within = |v: f64, lo: f64, hi: f64| (lo..=hi).contains(&v);
        within(self.height, 0.66, 0.789)
            && within(self.footbar, 0.13, 0.327)
            && within(self.height - self.footbar, 0.403, 0.56)
            && within(self.tempo, 0.78, 1.275)
            && within(self.hold, 0.376, 6.)
            && within(self.before, 0.43, 4.)
            && within(self.after, 0.43, 4.)
            && within(self.width, 0.177, 0.261)
            && within(self.yaw, 53., 94.)
            && within(self.look, -42., 42.)
            && within(self.lean, 0., 17.)
            && within(self.hz, 30., 120.)
            && within(self.life, 0., 1.18)
    }
}

pub(super) struct Plan {
    pub p: Stool,
    pub t: Col,
    pub keep: Range<usize>,
    /// Clocks of the two transfers, in their own durations.
    pub u: Col,
    pub v: Col,
    pub enter: Channels,
    pub leave: Channels,
    pub rest: Col,
    pub lap: f64,
    pub stand: f64,
    pub sit: f64,
    pub rise: f64,
    /// Signs of the side it comes from and of the side it leaves to.
    pub first: f64,
    pub exit: f64,
    pub lag: f64,
}

/// The seated body, before its arms are placed.
pub(super) struct Body {
    pub root: Vec<Vec3>,
    pub r: World,
    pub h: Col,
    pub pitch: Col,
    pub level: Col,
    pub lateral: Col,
    pub wave: Col,
}

/// Where the feet rest, ahead of the seat.
pub(super) fn bar_depth(p: &Stool) -> f64 {
    0.212 + 0.064 * (p.height - p.footbar - 0.5)
}

pub(super) fn bell(x: f64, width: f64) -> f64 {
    (-(x / width).powi(2)).exp()
}

fn response(u: &[f64], up: usize) -> Channels {
    let m = group("footbar");
    let beta = m.arr("beta");
    let (terms, keys) = (beta.shape[1], beta.shape[2]);
    let table = &beta.data[up * terms * keys..][..terms * keys];
    let rows: Vec<Col> = u
        .iter()
        .map(|u| combine(&phase_terms((u + 0.65) / 2.3, terms), table))
        .collect();
    Channels::from_rows(m.text("names"), &rows)
}

pub(super) fn plan(p: Stool) -> Plan {
    let hz = p.hz;
    let noise: Col = Generator::from_seed(p.seed)
        .normals(4)
        .iter()
        .map(|z| z.clamp(-1.4, 1.4) * p.life)
        .collect();
    let lap = (1.221 + 0.058 * noise[0]) / p.tempo;
    let stand = (0.941 + 0.035 * noise[1]) / p.tempo;
    let sit = p.before + 0.624 * lap;
    let rise = sit + lap * 1.495 + p.hold + 0.585 * stand;
    let frame = |t: f64| (t * hz).round_ties_even() as usize;
    let n = frame(rise + stand * 1.716 + p.after) + 1;
    let t: Col = (0..n).map(|i| i as f64 / hz).collect();
    let u: Col = t.iter().map(|t| (t - sit) / lap).collect();
    let v: Col = t.iter().map(|t| (t - rise) / stand).collect();
    let keep = match p.action {
        Action::Enter => 0..(1 + frame(rise - 0.617 * stand)).min(n),
        Action::Leave => frame(sit + 1.508 * lap)..n,
        Action::Both => 0..n,
    };
    Plan {
        enter: response(&u, 0),
        leave: response(&v, 1),
        rest: u
            .iter()
            .zip(&v)
            .map(|(&u, &v)| smoother(u, 1.128, 1.64) * (1. - smoother(v, -0.737, -0.357)))
            .collect(),
        first: p.first.sign(),
        exit: p.leave.sign(),
        lag: noise[3],
        p,
        t,
        keep,
        u,
        v,
        lap,
        stand,
        sit,
        rise,
    }
}

/// A signal is handed from its start to the fitted way up, a rest, the fitted
/// way down and its end.
struct Handover {
    begin: f64,
    settle: f64,
    leave: f64,
    stop: f64,
}

impl Handover {
    fn blend(&self, [start, up, rest, down, end]: [f64; 5]) -> f64 {
        let seated = mix(mix(start, up, self.begin), rest, self.settle);
        mix(mix(seated, down, self.leave), end, self.stop)
    }
}

fn body(a: &Plan) -> Body {
    let p = &a.p;
    let n = a.t.len();
    let (di, dout) = (a.first, a.exit);
    let side_drop = ease(p.height, 0.746, 0.789) * (1. - ease(p.yaw, 56., 87.));
    let goal = p.height + 0.0945 + 0.091 * (p.height - p.footbar - 0.495);
    let cols = || Col::with_capacity(n);
    let mut b = Body {
        root: Vec::with_capacity(n),
        r: Vec::with_capacity(n),
        h: cols(),
        pitch: cols(),
        level: cols(),
        lateral: cols(),
        wave: cols(),
    };
    for i in 0..n {
        let (t, u, v, rest) = (a.t[i], a.u[i], a.v[i], a.rest[i]);
        let phi = 2. * PI * (t * 0.451 + p.seed as f64 * 0.0701);
        let extra = (0.66 * phi.sin() + 0.34 * (1.399 * phi).cos()) * p.life;
        let w = Handover {
            begin: smoother(u, -0.638, -0.181),
            settle: smoother(u, 1.105, 1.712),
            leave: smoother(v, -0.711, -0.224),
            stop: smoother(v, 1.066, 1.579),
        };
        let cue =
            |k: &str, start, rest, end| w.blend([start, a.enter[k][i], rest, a.leave[k][i], end]);
        // Fitted for the right side.
        let sided = |k: &str, start, rest, end| {
            w.blend([start, a.enter[k][i] * di, rest, a.leave[k][i] * dout, end])
        };
        // Hip drift follows the measured transfer, towards the side of the
        // narrow stool that stays clear.
        let lateral = sided("body", -di * 0.318, 0., dout * 0.411)
            + 0.012 * extra * mix(1., 0.48, rest)
            + dout * 0.045 * side_drop * bell(v - 0.167, 0.296);
        let depth = cue("depth", 0.069, 0., 0.127)
            + 0.026 * smoother(u, -0.151, 0.254) * (1. - smoother(u, 0.402, 1.022));
        let level = smoother(u, 0.275, 1.087) * (1. - smoother(v, 0.136, 0.849));
        let low = cue("height", 0.892, 0.851, 0.89);
        let y = mix(low + (goal - 0.853) * level, goal, rest)
            + (0.0024 * extra - 0.0043 * bell(u - 0.969, 0.133))
            - 0.011 * side_drop * bell(v - 0.156, 0.282);
        // The eyes move first, and the thorax may lag behind the head while
        // the free hand comes around the front edge.
        let glance = mix(
            mix(di * 9., a.enter["face"][i] * di, w.begin),
            p.look,
            w.settle,
        );
        let early = smoother(v, -1.112, -0.184);
        let gaze = mix(
            mix(glance, dout * a.leave["face"][i], early),
            dout * p.yaw,
            w.stop,
        );
        let adjust = (p.yaw / 81. - 1.) * w.leave * (1. - w.stop);
        let hip = sided("heading", di * 13., 0., dout * p.yaw) * (1. + adjust);
        let rib = sided("ribs", di * 13., p.look * 0.17, dout * p.yaw) * (1. + adjust);
        let gaze = gaze * (1. + 0.655 * adjust);
        let h = (hip + 0.65 * extra) * RAD;
        let pitch = cue("lean", 3.4, p.lean, 4.) * RAD + 0.029 * extra;
        let shift = sided("side", 0.8 * di, 1.13 * di, -0.68 * dout) * RAD;
        let shift = limit(shift, -0.223, 0.223, 0.027);
        let look_down = 0.15 + 0.311 * bell(u - 0.159, 0.461) + 0.173 * bell(v - 0.084, 0.446)
            - 0.086 * rest
            + 0.016 * extra;
        b.r.push(spine(
            h,
            pitch,
            0.415 * pitch - 0.29 * level,
            0.,
            limit((rib - hip) * RAD, -0.244, 0.244, 0.023),
            -0.325 * shift + 0.009 * extra,
            -0.926 * shift,
            shift,
            look_down,
            limit((gaze - hip) * RAD, -0.883, 0.883, 0.047),
            -0.418 * shift + 0.009 * extra,
            0.,
        ));
        b.root.push([lateral, y, depth]);
        b.h.push(h);
        b.pitch.push(pitch);
        b.level.push(level);
        b.lateral.push(shift);
        b.wave.push(extra);
    }
    let head: Vec<_> = b.r.iter().map(|row| row[5]).collect();
    for (row, rot) in b.r.iter_mut().zip(soften(&head, 0.057 * p.hz)) {
        row[5] = rot;
    }
    b
}

fn foot(a: &Plan, b: &Body, s: f64) -> Anchor {
    let p = &a.p;
    let (di, dout) = (a.first, a.exit);
    let (lead, near) = (s == di, s == dout);
    let rad = dout * p.yaw * RAD;
    let pick = |on: bool, yes: f64, no: f64| if on { yes } else { no };
    let depart = add(
        [dout * 0.411, 0., 0.127],
        turned(&ry(rad), 0.109 * s, 0., -0.038 * dout * s),
    );
    let arrival = [-di * 0.334 + s * 0.076, 0., 0.081 - s * di * 0.039];
    let support = [s * 0.5 * p.width, p.footbar, bar_depth(p) + 0.013 * s];
    let first = if lead {
        [-0.279, 0.449]
    } else {
        [0.797, 1.339]
    };
    let last = if near {
        [-0.434, 0.213]
    } else {
        [0.526, 1.248]
    };
    let mut foot = Anchor::default();
    for (i, (&u, &v)) in a.u.iter().zip(&a.v).enumerate() {
        let go = smoother(u, first[0] + pick(lead, 0.131, 0.05), first[1] + 0.041);
        let quit = smoother(v, last[0] - 0.018, last[1] - 0.047);
        let rise = smoother(
            u,
            first[0] - pick(lead, 0.128, 0.022),
            first[1] - pick(lead, 0.304, 0.251),
        );
        let loaded = rise * (1. - smoother(v, last[0] + 0.262, last[1] + 0.061));
        let (up, down) = (4. * go * (1. - go), 4. * quit * (1. - quit));
        let mut pos = mix3(mix3(arrival, support, go), depart, quit);
        // Approach the rest from just outside the crossbar.
        pos[2] += up * pick(lead, 0.139, 0.107) + down * pick(near, 0.102, 0.174);
        pos[0] += s * (up * 0.026 + down * 0.016);
        // Roll the unloaded heel on its forefoot. A weight shift onto a high
        // seat still needs a smooth release and a level foot at rest.
        let press = if lead {
            0.
        } else {
            smoother(u, 0.264, 0.78) * (1. - smoother(u, 0.877, 1.234))
        };
        let transfer = if near {
            smoother(v, 0.833, 1.147) * (1. - smoother(v, 1.18, 1.55))
        } else {
            0.
        };
        let tilt = 0.211 * press + 0.131 * transfer - 0.128 * up + 0.143 * down;
        let toe = 0.052 * press + 0.037 * transfer - 0.087 * up + 0.079 * down;
        let yaw = mix(
            mix(di * 0.226 + s * 0.084, 0.058 * s, go),
            rad + 0.08 * s,
            quit,
        );
        let (y, z) = rocker(tilt, toe);
        pos[1] = y + p.footbar * loaded + 0.084 * up + 0.069 * down;
        foot.ank.push(add(pos, turned(&ry(yaw), 0., 0., z)));
        foot.p.push(tilt);
        foot.toe.push(toe);
        foot.yaw.push(yaw);
        foot.pole.push(
            0.607 * limit(wrap(yaw - b.h[i]), -1.11, 1.11, 0.042)
                + s * (0.064 + 0.118 * b.level[i]),
        );
    }
    foot
}

fn arm(a: &Plan, b: &mut Body, s: f64) {
    let p = &a.p;
    let n = a.t.len();
    let lag = (0.064 * s * a.first + 0.012 * a.lag) * p.life;
    let anchor: Col = (0..n)
        .map(|i| {
            smoother(a.u[i], 0.382 + lag, 1.369 + lag)
                * (1. - smoother(a.v[i], -0.33 + lag, 0.52 + lag))
        })
        .collect();
    let sweep: Col =
        a.u.iter()
            .map(|u| (0.64 + 0.25 * s * a.first) * bell(u - 0.41, 0.467))
            .collect();
    let (mut upper, mut fore) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (hold, sweep, wave) = (anchor[i], sweep[i], b.wave[i]);
        let recover = (0.66 - 0.27 * s * a.exit) * bell(a.v[i] - 0.571, 0.479);
        upper.push(ray(
            -0.102 + 0.251 * sweep + 0.187 * recover + 0.078 * hold + 0.026 * wave,
            s * (0.198 + 0.159 * sweep + 0.146 * recover + 0.067 * b.level[i])
                + 0.212 * b.lateral[i],
        ));
        fore.push(ray(
            0.291 + 0.63 * sweep + 0.583 * recover + 0.579 * hold + 0.015 * wave,
            s * (0.105 + 0.141 * sweep + 0.074 * recover - 0.058 * hold),
        ));
    }
    let scaled = |k: f64| anchor.iter().map(|w| k * w).collect::<Col>();
    let curl: Col = anchor.iter().map(|w| 0.247 - 0.058 * w).collect();
    arm_vectors(
        &mut b.r,
        s,
        &b.h,
        &upper,
        &fore,
        &scaled(0.035),
        &scaled(0.127),
        &curl,
        &[0.],
        &[0.],
    );
    if p.hands == Hands::Loose {
        return;
    }
    let hip_joint = if s < 0. { 69 } else { 83 };
    let rows = || Vec::with_capacity(n);
    let (mut goal, mut normal, mut forward, mut pole) = (rows(), rows(), rows(), rows());
    for i in 0..n {
        let (row, axes) = (&b.r[i], ry(b.h[i]));
        let hip = add(b.root[i], joint_offset(row, hip_joint));
        let knee = add(b.root[i], joint_offset(row, hip_joint + 1));
        let thigh = unit(sub(knee, hip));
        let above = unit(cross(mv(&axes, EX), thigh));
        let face = unit(mix3(scale(EY, -1.), above, 0.638 * anchor[i]));
        let along = 0.572 + 0.042 * s * a.first + 0.026 * b.wave[i];
        goal.push(add(
            sub(mix3(hip, knee, along), scale(face, 0.081)),
            turned(&axes, s * 0.017, 0.006, 0.),
        ));
        normal.push(face);
        forward.push(unit(add(
            scale(thigh, 0.211),
            scale(turned(&axes, -s * 0.226, 0., 1.), 0.789),
        )));
        pole.push(turned(&axes, s * (0.531 + 0.126 * sweep[i]), -0.423, -1.));
    }
    push_pose(
        s,
        &b.root,
        &mut b.r,
        &goal,
        &normal,
        &forward,
        &pole,
        &anchor,
        &scaled(0.168),
        ((a.sit + a.rise) * 0.5 * p.hz).round_ties_even() as usize,
        p.hz,
        0.289,
        0.053,
        [0.381, 0.413, 0.224],
    );
}

pub(super) fn room(p: &Stool) -> Vec<Value> {
    let (h, l, f, z) = (p.height, p.footbar, bar_depth(p), -0.124);
    let disc =
        |y: f64, radius, length, tone, n| cylinder([0., y, z], radius, length, tone, None, n);
    let mut blocks = flat_room(-2., 2.57, 4.912);
    blocks.extend([
        disc(h - 0.027, 0.203, 0.054, WOOD, 40),
        disc(h - 0.061, 0.198, 0.016, GOLD, 40),
        disc(h - 0.096, 0.142, 0.067, LEG, 32),
        disc((h - 0.104) * 0.5, 0.049, h - 0.104, DEEP, 24),
        disc(0.022, 0.226, 0.044, LEG, 40),
        disc(0.052, 0.068, 0.028, GOLD, 32),
        box_part([0., l - 0.028, f + 0.097], [0.358, 0.056, 0.118], WOOD),
        box_part([0., l - 0.055, f + 0.097], [0.361, 0.016, 0.121], BROWN),
    ]);
    blocks.extend([-1., 1.].map(|s| {
        box_part(
            [s * 0.028, l - 0.062, (f + 0.05 + z) * 0.5],
            [0.028, 0.028, f + 0.068 - z],
            DEEP,
        )
    }));
    blocks
}

fn events(a: &Plan) -> Value {
    let (sit, rise, lap, stand) = (a.sit, a.rise, a.lap, a.stand);
    let (from, to) = (a.t[a.keep.start], a.t[a.keep.end - 1]);
    json!([
        ("踏上横杆", sit + 0.437 * lap),
        ("重量落向座面", sit + 0.78 * lap),
        ("另一脚跟上", sit + 1.293 * lap),
        ("侧身看向出口", rise - 0.32 * stand),
        ("一脚踩地", rise + 0.224 * stand),
        ("离开座面", rise + 0.41 * stand),
        ("双脚落稳", rise + 1.23 * stand),
    ]
    .into_iter()
    .filter(|(_, t)| (from..=to).contains(t))
    .map(|(name, t)| (name, np_round(t - from, 4)))
    .collect::<Vec<_>>())
}

/// The whole body on and off the seat, and the anchors of its feet.
pub(super) fn seated(a: &Plan) -> (Body, [Anchor; 2]) {
    let mut b = body(a);
    let feet = [-1., 1.].map(|s| foot(a, &b, s));
    legs_from_anchors(
        &mut b.root,
        &mut b.r,
        &feet,
        a.p.hz,
        0.092,
        0.075,
        Some(&b.h),
    );
    for s in [-1., 1.] {
        arm(a, &mut b, s);
    }
    (b, feet)
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = Stool::deserialize(cfg)
        .map_err(|e| AjianError::Message(format!("Invalid stool settings: {e}")))?;
    if !p.closed() {
        return refuse("Stool settings out of range");
    }
    let a = plan(p);
    let (b, _) = seated(&a);
    let mut rows = from_world(&b.root, &b.r);
    Ok(Response {
        rows: rows.drain(a.keep.clone()).collect(),
        events: events(&a),
        props: environment(room(&a.p)),
    })
}
