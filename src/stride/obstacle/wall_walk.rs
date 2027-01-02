//! Wind down support against a rear wall before returning to ordinary gait.
//! Timing measured from wall releases gates the change in support. The feet
//! use the same leg geometry as normal walking.
use super::{
    wall_signal::{decode, running_max, shifted, Release},
    wrap, Cue,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
    stride,
};
use serde_json::{json, Value};
use stride::{
    action::{fk, from_world},
    feet::bend_chain,
    field, refuse,
    signal::interp,
    skill_route::journey,
    skill_stairs::steps::{block, platforms},
    state::Col,
    vectors::*,
};

/// Left and right hip joints. The ankle is two further down each chain.
const HIPS: [usize; 2] = [69, 83];

struct Settings {
    hz: f64,
    seed: f64,
    speed: f64,
    stance: f64,
    left_lead: bool,
    depth: f64,
    /// Height of an ankle resting on the wall, zero for both feet on the floor.
    raised: f64,
    part: f64,
    scale: f64,
    drive: f64,
    mood: f64,
    freedom: f64,
    momentum: f64,
}

impl Settings {
    fn parse(cfg: &Value) -> Result<Self, AjianError> {
        let f = |key, default| field(cfg, key, default);
        let q = Settings {
            hz: f("hz", 60.),
            seed: f("seed", 244.),
            speed: f("speed", 1.18),
            stance: f("stance", 0.176),
            left_lead: cfg["left_lead"].as_bool().unwrap_or(false),
            depth: f("depth", 0.177),
            raised: f("raised", 0.),
            part: f("part", 1.),
            scale: f("scale", 1.),
            drive: f("drive", 1.),
            mood: f("mood", 1.),
            freedom: f("freedom", 1.),
            momentum: f("momentum", 1.),
        };
        let curved = cfg["bearing_profile"]
            .as_array()
            .is_some_and(|k| !k.is_empty());
        if cfg["gait"].as_str().unwrap_or("walk") != "walk"
            || cfg["version"].as_str().unwrap_or("D_multi") != "D_multi"
            || curved
            || f("heading", 0.).abs() > 1e-5
        {
            return refuse("Wall start currently requires a forward walk");
        }
        if !(0.10..=0.271).contains(&q.depth)
            || !(q.raised == 0. || (0.32..=0.618).contains(&q.raised))
        {
            return refuse("Use depth .10–.271 m. Raised ankle 0 or .32–.618 m");
        }
        if !(0.69..=1.715).contains(&q.speed)
            || !(1.4..=14.).contains(&f("distance", 4.65))
            || !(0.12..=0.246).contains(&q.stance)
        {
            return refuse("Speed .69–1.715 m/s, distance 1.4–14 m, stance .12–.246 m");
        }
        if !(0.78..=1.38).contains(&q.scale)
            || !(0. ..=1.).contains(&q.part)
            || !(0. ..=1.31).contains(&q.drive)
            || !(0. ..=1.).contains(&q.mood)
            || !(0. ..=1.27).contains(&q.freedom)
            || !(0. ..=1.12).contains(&q.momentum)
        {
            return refuse("Invalid wall response settings");
        }
        Ok(q)
    }
}

/// The passage, and what the controllers built on it read.
pub(super) struct WallStart {
    pub rows: Vec<Vec<f64>>,
    pub cues: Vec<Cue>,
    pub blocks: Vec<Value>,
    pub t: Col,
    pub hz: f64,
    /// A foot starts on the wall.
    pub raised: bool,
    /// Ankle of the first stepping leg.
    pub ankle: usize,
    pub depart: f64,
    pub arrive: f64,
}

struct Plan {
    q: Settings,
    /// The plain walk under the transition.
    rows: Vec<Vec<f64>>,
    p: Vec<[Vec3; 87]>,
    walk: World,
    t: Col,
    /// The walk's step clock, and the clock of the weight transfer.
    u: Col,
    phase: Col,
    heading: Col,
    poles: [Col; 2],
    steps: f64,
    depart: f64,
    first_lift: f64,
    arrive: f64,
    transfer: f64,
    span: f64,
    s: f64,
    /// Ankles of the stepping and the standing leg.
    free: usize,
    bearing: usize,
    root: Vec<Vec3>,
    r: World,
    early: Col,
    pre: Col,
    resume: Col,
    impulse: Col,
    energy: f64,
    base_z: f64,
    signal: Option<Release>,
}

impl Plan {
    fn at(&self, k: f64) -> f64 {
        interp(k, &self.u, &self.t)
    }

    /// The fitted channel over `base`, by `amount` and the `part` setting.
    fn target(&self, i: usize, pick: fn(&Release) -> &Col, base: f64, amount: f64) -> f64 {
        match &self.signal {
            Some(y) => mix(base, pick(y)[i], amount * self.q.part),
            None => base,
        }
    }

    fn prop(&self) -> f64 {
        f64::from(self.q.raised != 0.)
    }

    fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }
}

/// Heel, ball, toe base and toe tip under the ankle `j`.
pub(super) fn sole(p: &[Vec3; 87], r: &[Mat3; 87], j: usize) -> [f64; 4] {
    let (foot, toe) = (rest(j)[1], rest(j + 1)[1]);
    [
        p[j][1] + turned(&r[j], 0., -foot + 0.001, -0.025)[1],
        p[j][1] + turned(&r[j], 0., -foot + 0.001, 0.041)[1],
        p[j + 1][1] + turned(&r[j + 1], 0., -toe + 0.002, 0.001)[1],
        p[j + 1][1] + turned(&r[j + 1], 0., -toe + 0.005, 0.055)[1],
    ]
}

pub(super) fn lowest(points: &[f64]) -> f64 {
    points.iter().copied().fold(f64::INFINITY, f64::min)
}

fn plan(q: Settings, cfg: &Value) -> Result<Plan, AjianError> {
    let prop = f64::from(q.raised != 0.);
    let pause = 0.538 + q.depth * 0.525 + 0.087 * prop;
    let span = pause * q.scale * (1.269 - 0.216 * q.speed.min(1.7));
    let mut route = cfg.clone();
    route["wait"] = json!(field(cfg, "wait", 0.38) + span * (0.711 + 0.107 * prop));
    let trip = journey(&route)?;
    let rows = trip.solved.rows();
    let a = &trip.solved.a;
    let w = a.window.clone();
    let (t, u) = (a.t[w.clone()].to_vec(), a.tau[w.clone()].to_vec());
    let n = t.len();
    let (p, walk) = fk(&rows);
    let depart = interp(-1.108, &u, &t);
    let transfer = depart - 0.078 * span;
    let phase: Col = t.iter().map(|t| (t - transfer) / span).collect();
    let (s, free) = if q.left_lead { (-1., 71) } else { (1., 85) };
    let bearing = 156 - free;
    // The first true swing of the plain walk.
    let lead = |i: usize| p[i][free][2];
    let Some(lift) = (0..n).find(|&i| (lead(i) - lead(0)).abs() > 0.045) else {
        return refuse("The walk never leaves the wall");
    };
    let arrive = (0..n)
        .find(|&i| lowest(&sole(&p[i], &walk[i], free)) < 0.012 && u[i] > -0.663)
        .map_or_else(|| interp(-0.23, &u, &t), |i| t[i]);
    let mut plan = Plan {
        signal: (q.part > 0.).then(|| decode(&phase, q.depth, q.raised != 0.)),
        root: rows.iter().map(|x| [x[0], x[1], x[2]]).collect(),
        r: walk.clone(),
        first_lift: t[lift],
        base_z: p[0][bearing][2],
        energy: (0.66 + 0.267 * q.speed) * (q.depth / 0.162).clamp(0.78, 1.432),
        heading: a.h[w.clone()].to_vec(),
        poles: [0, 1].map(|k| trip.feet[k].pole[w.clone()].to_vec()),
        steps: trip.steps,
        early: vec![],
        pre: vec![],
        resume: vec![],
        impulse: vec![],
        q,
        rows,
        p,
        walk,
        t,
        u,
        phase,
        depart,
        arrive,
        transfer,
        span,
        s,
        free,
        bearing,
    };
    shift_weight(&mut plan);
    Ok(plan)
}

/// Pelvis path from the wall to the walk.
fn shift_weight(g: &mut Plan) {
    let (q, prop, s) = (&g.q, g.prop(), g.s);
    let amp = g.col(|i| smoother(g.phase[i], -1.27, -0.163));
    let progress = g.col(|i| {
        let own = smoother(g.phase[i], -0.589, 0.568);
        g.target(i, |y| &y.travel, own, 0.767)
    });
    let early: Col = smooth(&progress, q.hz * 0.03)
        .iter()
        .map(|x| 1. - x)
        .collect();
    // Moving to the supporting side begins before lifting the unloaded heel.
    let pre = g.col(|i| 1. - smoother(g.u[i], -1.198, -0.369));
    let mut resume = g.col(|i| 1. - smoother(g.u[i], -0.866, 0.165));
    let mut impulse = g.col(|i| q.drive * amp[i] * (1. - smoother(g.phase[i], 0.13, 0.831)));
    let side = if q.raised != 0. {
        0.033 + 0.09 * q.stance
    } else {
        0.051 + 0.18 * q.stance
    };
    let narrow = if q.raised != 0. { 0.013 } else { 0.041 };
    let normal = 0.904 - 0.075 * (q.depth - 0.110) / 0.235;
    let (start, foot) = (g.rows[0][2], g.p[0][g.bearing]);
    let mut root = g.root.clone();
    for (i, root) in root.iter_mut().enumerate() {
        root[2] -= (q.depth + start - g.base_z) * early[i];
        let want = g
            .target(i, |y| &y.base_x, side, 0.528)
            .clamp(narrow, 0.225 * q.stance + 0.064);
        let shift = 1. - smoother(g.phase[i], -0.485, 0.438);
        root[0] = mix(
            root[0],
            foot[0] + s * want,
            shift * 0.836 + 0.104 * early[i],
        );
        root[0] -= s * (0.011 + 0.006 * prop) * impulse[i];
        let height = g.target(i, |y| &y.height, normal, 0.62);
        root[1] -= early[i] * (0.911 - height).clamp(0.008, 0.087);
        root[1] -= 0.0065 * impulse[i];
    }
    if q.momentum != 0. {
        // The shoulders return as the trunk travels over the support foot. A
        // slow walk gets more time to uncurl, even with the same wall pose.
        let travelled: Col = root.iter().map(|p| p[2] - g.base_z + q.depth).collect();
        let travelled = smooth(&running_max(&travelled), q.hz * 0.058);
        let cue = (q.momentum * (0.318 + 0.682 * prop)).clamp(0., 1.);
        for i in 0..root.len() {
            let loaded = amp[i] * (1. - smoother(travelled[i], 0.058, 0.418 + 0.17 * prop));
            impulse[i] = mix(impulse[i], q.drive * loaded, cue);
            resume[i] = mix(resume[i], 1. - smoother(g.u[i], -0.726, 0.482), cue);
        }
    }
    (g.root, g.early, g.pre, g.resume, g.impulse) = (root, early, pre, resume, impulse);
}

/// Pitch joint `j` toward a filtered `goal`, by the weight `active`.
fn lean(g: &mut Plan, j: usize, goal: Col, lo: f64, hi: f64, active: impl Fn(usize) -> f64) {
    let goal: Col = goal.iter().map(|v| v.clamp(lo, hi)).collect();
    for (i, goal) in smooth(&goal, 0.039 * g.q.hz).into_iter().enumerate() {
        let r = &g.r[i][j];
        let now = r[2][1].atan2(r[1][1]);
        g.r[i][j] = mul_mat(&xyz(active(i) * wrap(goal - now), 0., 0.), r);
    }
}

fn release_torso(g: &mut Plan) {
    let prop = g.prop();
    let (freedom, mood) = (g.q.freedom, g.q.mood);
    let effort = g.col(|i| g.impulse[i] * g.energy);
    // A moving exit needs more forward launch than returning to standing.
    let add = g.col(|i| effort[i] * (0.129 + 0.115 * prop + 0.029 * freedom * (0.64 + prop)));
    let breathe = g.col(|i| {
        mood * (0.011 * (3.26 * g.t[i] + g.q.seed * 0.004).sin()
            + 0.006 * (5.84 * g.t[i] + 0.89).sin())
    });
    let active = g.resume.clone();
    let hips = g.col(|i| {
        g.target(i, |y| &y.hip_tilt, -0.131 - 0.038 * prop, 0.768)
            + 0.58 * add[i]
            + breathe[i] * 0.46
    });
    let waist = g.col(|i| {
        g.target(i, |y| &y.spine, -0.111 + 0.058 * prop, 0.79) + 1.43 * add[i] + breathe[i]
    });
    let chest = g.col(|i| {
        g.target(i, |y| &y.chest, 0.118 + 0.063 * prop, 0.76) + 0.71 * add[i] + breathe[i]
    });
    lean(g, 1, hips, -0.29, 0.175, |i| active[i]);
    lean(g, 2, waist, -0.294, 0.496, |i| active[i]);
    lean(g, 3, chest, -0.032, 0.573, |i| active[i]);
    // Keep the character attending to the route.
    let ahead = shifted(&g.t, &g.impulse, 0.089);
    let neck = g.col(|i| mix(0.094, 0.191, prop) + 0.273 * effort[i] + breathe[i]);
    let head =
        g.col(|i| 0.063 + 0.051 * prop + 0.138 * effort[i] - 0.096 * ahead[i] + breathe[i] * 0.72);
    lean(g, 4, neck, -0.038, 0.48, |i| active[i] * 0.849);
    lean(g, 5, head, -0.058, 0.251, |i| active[i] * 0.917);
    for i in 0..g.t.len() {
        let (phase, u, early, impulse) = (g.phase[i], g.u[i], g.early[i], g.impulse[i]);
        let soft = 0.67 * g.target(i, |y| &y.arm, 0.002, 1.) * (0.5 + 0.5 * mood);
        let shift = 1. - smoother(phase, 0.018, 0.842);
        let look = g.s * (0.058 * early - 0.116 * ahead[i]) * mood;
        let release = smoother(phase, -0.263, 0.512) * (1. - smoother(u, -0.693, 0.));
        let arm_turn = smoother(phase, -0.46, 0.415) * (1. - smoother(u, -0.381, 0.16));
        let bias = freedom * (0.045 * shift - 0.137 * release);
        let r = &mut g.r[i];
        r[4] = mul_mat(&ry(0.46 * look), &r[4]);
        r[5] = mul_mat(&ry(look), &r[5]);
        r[3] = mul_mat(&ry(g.s * (0.034 * shift - 0.041 * impulse + bias)), &r[3]);
        r[2] = mul_mat(&ry(g.s * bias * 0.64), &r[2]);
        let carry = mul_mat(&r[3], &tr(&g.walk[i][3]));
        for (s, j) in [(-1., 7), (1., 33)] {
            let side = s * g.s;
            r[j - 1] = mul_mat(&carry, &r[j - 1]);
            let load = (0.076 + 0.05 * prop) * early;
            let swing = add[i] * 0.4;
            let lead = active[i] * (soft + 0.038 * side + 0.12 * prop * f64::max(0., side));
            // A slight forward carriage keeps the elbows clear of the wall.
            // The hand on the swing side leaves the thigh slightly before the
            // foot drops, and the free arm counters the incoming step.
            let release_arm = side * arm_turn * (0.143 + 0.033 * prop);
            let mut high = -(load + lead + 0.62 * swing) + side * 0.031 * impulse;
            let mut form = -(0.154 + 0.04 * prop) * early - 0.86 * lead + 0.081 * side * effort[i];
            let settle = (0.065 + 0.080 * prop) * f64::max(0., side);
            form -= freedom * (settle + 0.135) * early;
            high += freedom * (0.053 * shift + 0.73 * release_arm);
            form += freedom * (release_arm - 0.035 * effort[i]);
            let wide = freedom * 0.079 * release;
            let top = xyz(high, 0., s * ((0.026 + 0.064 * prop) * early + wide));
            let low = xyz(form, 0., s * ((0.018 + 0.044 * prop) * early + 0.41 * wide));
            r[j] = mul_mat(&top, &r[j]);
            // The hand and its digits ride the forearm.
            for m in &mut r[j + 1..j + 18] {
                *m = mul_mat(&low, m);
            }
        }
    }
}

/// The ankle height that keeps every part of the sole above the floor.
fn floor_under(j: usize, foot: &Mat3, toe: &Mat3) -> f64 {
    let hinge = mv(foot, bone(j + 1))[1];
    let (a, b) = (-rest(j)[1], -rest(j + 1)[1]);
    0.0015
        - lowest(&[
            turned(foot, 0., a + 0.001, -0.025)[1],
            turned(foot, 0., a + 0.001, 0.041)[1],
            hinge + turned(toe, 0., b + 0.002, 0.001)[1],
            hinge + turned(toe, 0., b + 0.005, 0.055)[1],
        ])
}

/// Move the stepping foot off the wall, then solve both legs. Returns the
/// depth of the wall plane.
fn clear_legs(g: &mut Plan) -> f64 {
    let n = g.t.len();
    let (j, s, hz) = (g.free, g.s, g.q.hz);
    let mut feet: [Vec<Vec3>; 2] = HIPS.map(|k| g.p.iter().map(|p| p[k + 2]).collect());
    let free = usize::from(j == 85);
    let start = g.p[0][j];
    // The wall touches the back of the pelvis or the shoulder blades.
    let r = &g.r[0];
    let chest = add(add(g.root[0], mv(&r[1], bone(2))), mv(&r[2], bone(3)));
    let blade = |k: usize| add(add(chest, mv(&r[3], bone(k))), mv(&r[k], bone(k + 1)))[2];
    let wall = ((blade(6) + blade(32)) * 0.5 - 0.067).min(g.root[0][2] - 0.095);
    let time = g.col(|i| (g.t[i] - g.depart) / (g.arrive - g.depart).max(0.225));
    if g.q.raised != 0. {
        let pitch = 1.389 + 0.125 * ease(g.q.raised, 0.352, 0.605);
        let foot = mul_mat(&ry(0.069 * s), &xyz(pitch, 0., -0.088 * s));
        let toe = mul_mat(&ry(0.053 * s), &xyz(pitch - 0.176, 0., -0.073 * s));
        let heel_z = turned(&foot, 0., -0.074, -0.025)[2];
        let toe_z = add(mv(&foot, bone(j + 1)), turned(&toe, 0., -0.015, 0.055))[2];
        let behind = wall - heel_z.min(toe_z) + 0.001;
        let load = g.col(|i| {
            let own = 1. - smoother(time[i], -0.063, 0.841);
            let fall = g.target(i, |y| &y.prep_height, own, 0.67);
            let pos = mix(own, fall, 0.63);
            mix(1., pos, smoother(time[i], -0.13, 0.055)).clamp(0., 1.)
                * (1. - smoother(time[i], 0.536, 0.842))
        });
        let load = smooth(&load, 0.026 * hz);
        for i in 0..n {
            let off = 1. - smoother(time[i], -0.093, 0.657);
            let alpha = 1. - smoother(time[i], -0.136, 0.839);
            let r = &mut g.r[i];
            r[j] = blend(&r[j], &foot, alpha);
            r[j + 1] = blend(&r[j + 1], &toe, alpha);
            let a = &mut feet[free][i];
            a[0] = mix(a[0], g.p[0][g.bearing][0] + s * 0.125, off);
            a[2] += (behind - start[2]) * off;
            a[1] += load[i] * (g.q.raised - start[1]);
            let low = floor_under(j, &r[j], &r[j + 1]);
            a[1] += 0.0028 * softplus((low - a[1]) / 0.0028) * (1. - smoother(time[i], 0.77, 1.));
        }
    } else {
        let trail = (g.q.depth * 0.65).min(0.159);
        for (a, &time) in feet[free].iter_mut().zip(&time) {
            a[2] += (g.base_z - trail - start[2]) * (1. - smoother(time, -0.025, 0.729));
        }
    }
    // A newly tilted pelvis also moves the top of the thigh. Share any lack of
    // reach between the hips before solving both legs.
    let reach = (leg() - 0.0038).powi(2);
    let overflow = g.col(|i| {
        let top = [0, 1].map(|k| {
            let line = mv(&g.r[i][1], bone(HIPS[k]));
            let d = sub(add(g.root[i], line), feet[k][i]);
            (reach - d[0] * d[0] - d[2] * d[2]).max(0.036).sqrt() + feet[k][i][1] - line[1]
        });
        0.0031 * softplus((g.root[i][1] - top[0].min(top[1])) / 0.0031) * g.resume[i]
    });
    for (i, soft) in smooth(&overflow, 0.042 * hz).into_iter().enumerate() {
        g.root[i][1] -= soft.max(overflow[i] * 0.98);
    }
    for (side, k) in HIPS.into_iter().enumerate() {
        let s = if side == 0 { -1. } else { 1. };
        let bent = s * (0.104 + 0.076 * f64::from(k + 2 == j) + 0.043 * g.prop());
        for i in 0..n {
            let pole = mix(g.poles[side][i], bent, g.pre[i]);
            let hip = add(g.root[i], mv(&g.r[i][1], bone(k)));
            let hint = mv(&ry(g.heading[i] + pole), EZ);
            let (upper, lower) = (bone(k + 1), bone(k + 2));
            let (knee, ankle) = bend_chain(hip, feet[side][i], hint, length(upper), length(lower));
            let twist = ry(g.heading[i] + pole * 0.71);
            let bone = |v, axis| mul_mat(&align(mv(&twist, v), axis), &twist);
            g.r[i][k] = bone(upper, sub(knee, hip));
            g.r[i][k + 1] = bone(lower, sub(ankle, knee));
        }
    }
    wall
}

fn panel(wall: f64, far: f64) -> Vec<Value> {
    let mut blocks = platforms(&[], &[0.], wall - 0.216, far, 3.2, None, None, true);
    for (c, size, rgb) in [
        (
            [0., 1.051, wall - 0.074],
            [3.14, 2.102, 0.148],
            [0.622, 0.734, 0.707],
        ),
        (
            [0., 0.068, wall - 0.011],
            [3.12, 0.136, 0.028],
            [0.333, 0.475, 0.46],
        ),
        (
            [0., 2.117, wall - 0.074],
            [3.184, 0.036, 0.178],
            [0.809, 0.772, 0.669],
        ),
    ] {
        blocks.push(block(c, size, rgb));
    }
    blocks
}

pub(super) fn leave(cfg: &Value) -> Result<WallStart, AjianError> {
    let mut g = plan(Settings::parse(cfg)?, cfg)?;
    release_torso(&mut g);
    let wall = clear_legs(&mut g);
    let mut rows = from_world(&g.root, &g.r);
    // Return to the walk without changing its foot clock.
    for (i, (x, walk)) in rows.iter_mut().zip(&g.rows).enumerate() {
        let w = 1. - smoother(g.u[i], -0.188, 0.588);
        if w == 0. {
            x.copy_from_slice(walk);
            continue;
        }
        for c in 0..3 {
            x[c] = mix(walk[c], x[c], w);
        }
        blend_rows(walk, x, |_| w);
    }
    let far = rows.iter().map(|x| x[2]).fold(f64::NEG_INFINITY, f64::max) + 1.41;
    Ok(WallStart {
        cues: vec![
            ("准备离墙", g.transfer - 0.814 * g.span),
            ("转移重心", g.transfer),
            ("迈步", g.first_lift),
            ("第一步落地", g.arrive),
            ("接回行走", g.at(0.281)),
            ("临近终点", g.at(g.steps - 0.5)),
        ],
        blocks: panel(wall, far),
        rows,
        hz: g.q.hz,
        raised: g.q.raised != 0.,
        ankle: g.free,
        depart: g.depart,
        arrive: g.arrive,
        t: g.t,
    })
}

/// Move the quaternions of `to` back toward `from`: `weight` 1 keeps `to`.
pub(super) fn blend_rows(from: &[f64], to: &mut [f64], weight: impl Fn(usize) -> f64) {
    let joints = from[3..].as_chunks::<4>().0.iter();
    for (k, (a, b)) in joints.zip(to[3..].as_chunks_mut::<4>().0).enumerate() {
        let sign = if (0..4).map(|c| a[c] * b[c]).sum::<f64>() < 0. {
            -1.
        } else {
            1.
        };
        let q: [f64; 4] = std::array::from_fn(|c| mix(a[c], sign * b[c], weight(k)));
        let size = q.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
        *b = q.map(|v| v / size);
    }
}
