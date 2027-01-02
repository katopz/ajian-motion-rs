//! Collect items on a continuous gait. A notice or cancellation changes only
//! the portion of the reach after the decision, preserving prior foot contact.
use super::{
    action::{combine_rot, from_world, soften},
    feet::bend_chain,
    field, phase, pose, reach,
    skill_grip::{self, Shape},
    skill_object::{self, Object},
    skill_walk,
    skills::{normalize, Response},
    state::Col,
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{dot3, mul_mat, mv, tr, Mat3, Vec3},
};
use serde_json::{json, Value};
use std::f64::consts::PI;

pub(super) mod along;
mod arm;
#[cfg(feature = "skills-interaction")]
pub(super) use arm::track_blend;
mod torso;

use arm::keep_bottle;
pub(super) use torso::{aim_pass, anchor_torso, low_step, opposite, raising};

#[derive(Clone, Default)]
pub(super) struct Find {
    pub alongside: f64,
    pub side: f64,
    pub height: f64,
    pub cancel: f64,
    pub notice: f64,
    pub item: String,
    pub radius: f64,
    pub x: Option<f64>,
    pub z: Option<f64>,
}

#[derive(Clone, Default)]
pub(super) struct Goal {
    pub place: bool,
    pub fruit: bool,
    pub busy: bool,
    pub lean: f64,
    pub roll: f64,
    pub p: Find,
    pub s: f64,
    pub point: Vec3,
    pub near: usize,
    pub i: usize,
    pub t: f64,
    pub dt: Col,
    pub width: f64,
    pub depth: f64,
    pub high: f64,
    pub low: f64,
    pub h: f64,
    pub lead: f64,
    pub speed: f64,
    pub run: f64,
    pub outer: bool,
    pub blocked: bool,
    pub attack: f64,
    pub leave: f64,
    pub open: Col,
    pub cancel: Col,
    pub live: Col,
    pub abort: bool,
    pub late: bool,
    pub enter: f64,
    pub recover: f64,
    pub lift: Col,
    pub focus: Col,
    pub signal: Col,
    pub consider: Col,
    pub expected: Vec<[f64; 15]>,
    pub res: Vec<[f64; 15]>,
    pub actual: Vec<Vec3>,
    pub touch: usize,
    pub success: bool,
    pub tolerance: f64,
}
#[derive(Clone, Default)]
pub(super) struct Body {
    prior: Vec<[Mat3; 7]>,
    pub body: Vec<[Vec3; 87]>,
    pub root: Vec<Vec3>,
    pub base: Vec<Vec3>,
    pub t: Col,
    pub heading: Col,
    pub v: Col,
    pub axes: Vec<Mat3>,
    pub path: Vec<Vec3>,
    pub pre: World,
    pub r: World,
    pub goals: Vec<Goal>,
    pub hz: f64,
    pub skill: f64,
    pub occupied: String,
    pub drop: Col,
    pub heels: [Col; 2],
    pub changed: bool,
    pub up: Vec<Vec3>,
    pub counter: Col,
    pub objects: Vec<Object>,
    pub cues: Value,
}

impl Body {
    pub(super) fn new(cfg: &Value) -> Result<(Self, Vec<Col>), AjianError> {
        let hz = field(cfg, "hz", 60.);
        let errand = cfg.get("parcels").is_some();
        let (rows, v, heading, mut path, cues, world, t) = if field(cfg, "angle", 0.) != 0. {
            let c = super::skill_corner::solve(cfg)?;
            (c.rows, c.v, c.heading, c.path, json!(c.events), None, None)
        } else {
            let speed = field(cfg, "speed", 1.34);
            let gait = match cfg["gait"].as_str().unwrap_or("auto") {
                "auto" if cfg["speeds"].as_array().is_some_and(|s| !s.is_empty()) => "mix",
                "auto" if speed >= 4.5 => "sprint",
                "auto" if speed >= 2.158 => "run",
                "auto" => "walk",
                name => name,
            };
            let p = json!({"seconds":cfg["seconds"],"speed":speed,"hz":hz,"gait":gait,"seed":cfg["seed"],
                 "life":cfg["life"],"phase":cfg["phase"],"angles":cfg["angles"],"speeds":cfg["speeds"],"version":"D_multi"});
            let solved = pose::render(phase::timeline(skill_walk::gait(&p)?)?);
            let rows = solved.rows();
            let w = solved.a.window.clone();
            let a = &solved.a;
            let cues = if cfg["angles"].as_array().is_some_and(|v| v.len() > 2) {
                json!([["开始转向", cfg["angles"][1][0]]])
            } else {
                json!([])
            };
            (
                rows,
                a.v[w.clone()].to_vec(),
                a.heading[w.clone()].to_vec(),
                a.path[w.clone()].to_vec(),
                cues,
                (!errand).then(|| solved.r[w.clone()].to_vec()),
                (!errand).then(|| a.t[w].to_vec()),
            )
        };
        if errand {
            for point in &mut path {
                point[1] = 0.;
            }
        }
        let root: Vec<Vec3> = rows.iter().map(|r| [r[0], r[1], r[2]]).collect();
        let (body, pre) = if let Some(r) = world {
            (vec![], r)
        } else {
            super::action::fk(&rows)
        };
        let n = rows.len();
        let t = t.unwrap_or_else(|| (0..n).map(|i| i as f64 / hz).collect());
        let axes = heading.iter().copied().map(ry).collect();
        let prior = if cfg.get("late_reach").is_some() {
            pre.iter().map(|r| along::TORSO.map(|j| r[j])).collect()
        } else {
            vec![]
        };
        let a = Body {
            prior,
            root: root.clone(),
            base: root,
            pre: pre.clone(),
            r: pre,
            body,
            t,
            axes,
            v,
            heading,
            path,
            hz,
            cues,
            skill: field(cfg, "skill", 1.),
            occupied: cfg["occupied"].as_str().unwrap_or("none").to_string(),
            heels: std::array::from_fn(|_| vec![0.; n]),
            ..Body::default()
        };
        Ok((a, rows))
    }
}
fn side(s: f64) -> usize {
    usize::from(s > 0.)
}
fn arm_joint(s: f64) -> usize {
    if s < 0. {
        7
    } else {
        33
    }
}
fn horiz(v: Vec3) -> f64 {
    (v[0] * v[0] + v[2] * v[2]).sqrt()
}
fn nearest(n: usize, cost: impl Fn(usize) -> f64) -> usize {
    let mut best = 0;
    let mut low = f64::INFINITY;
    for i in 0..n {
        let c = cost(i);
        if c < low {
            best = i;
            low = c;
        }
    }
    best
}
fn window(x: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(x, a, b) * (1. - smoother(x, c, d))
}
fn column(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|x| x[j]).collect()
}

pub(super) fn project(a: &Body, p: Find) -> Goal {
    let n = a.t.len();
    let guess = ((p.alongside * a.hz).round_ties_even() as usize).min(n - 1);
    let mut point = add(a.path[guess], scale(tr(&a.axes[guess])[0], p.side));
    if let (Some(x), Some(z)) = (p.x, p.z) {
        point = [x, 0., z];
    }
    let h = p.height + p.radius;
    point[1] = h;
    let near = nearest(n, |j| {
        horiz(sub(point, a.path[j])) + 0.004 * (a.t[j] - p.alongside).abs()
    });
    let delta = sub(point, a.path[near]);
    let direction = dot3(delta, tr(&a.axes[near])[0]);
    let s = if direction >= 0. { 1. } else { -1. };
    let speed = a.v[near];
    let run = ease(speed, 1.34, 3.517);
    let layer = group("pass");
    let lead = mix(0.175, layer.vec("path")[1], run) + 0.042 * ease(0.623 - h, 0., 0.46);
    let time = a.t[near] - lead / speed;
    let i = nearest(n, |j| (a.t[j] - time).abs());
    let t = a.t[i];
    let width = direction.abs();
    let depth = ease(0.942 - h, 0., 0.478);
    let low = ease(0.597 - h, 0., 0.568);
    let high = ease(h, 1.103, 1.414);
    let blocked = a.occupied == if s > 0. { "right" } else { "left" };
    let outer = horiz(delta) > 0.81
        || !(0.243..=0.75).contains(&width)
        || (h < 0.309 && speed > 3.85)
        || (h < 0.17 && speed > 2.05)
        || blocked;
    let attack = layer.vec("onset")[0] * (0.984 + 0.483 * (1. - run))
        + 0.061 * high
        + 0.108 * depth
        + 0.246 * low;
    let leave = 0.412 + 0.152 * (1. - run) + 0.181 * low + 0.081 * depth;
    Goal {
        p,
        s,
        point,
        near,
        i,
        t,
        dt: a.t.iter().map(|v| v - t).collect(),
        width,
        depth,
        high,
        low,
        h,
        lead,
        speed,
        run,
        outer,
        blocked,
        attack,
        leave,
        ..Goal::default()
    }
}

/// Project once onto the response curves, then sample on the local clock.
fn response(a: &Body, g: &mut Goal) {
    let (i, s) = (g.i, g.s);
    let j = if s < 0. { 69 } else { 83 };
    let pre = &a.pre[i];
    let forward = tr(&a.axes[i])[2];
    let thigh = unit(mv(&pre[j], bone(j + 1)));
    let pitch = dot3(thigh, forward).atan2(-thigh[1]);
    let abd = dot3(thigh, scale(tr(&a.axes[i])[0], s));
    let step = 0.5
        * dot3(
            sub(
                reach::joint_offset(pre, j + 2),
                reach::joint_offset(pre, 154 - j),
            ),
            forward,
        );
    let sp = ((g.speed - 2.15) / 1.72).clamp(-1.04, 1.48);
    let th = (pitch / 0.531).clamp(-1.32, 1.26);
    let open = ((abd - 0.035) / 0.122).clamp(-1.33, 1.4);
    let stagger = (step / 0.359).clamp(-1.44, 1.39);
    let out = ((g.width - 0.324) / 0.137).clamp(-1.12, 1.48);
    let high = ((g.h - a.root[i][1] - 0.019) / 0.193).clamp(-1.307, 1.42);
    let lead = (g.lead / 0.248).clamp(-1.34, 1.47);
    let terms = [
        1.,
        sp,
        th,
        open,
        stagger,
        sp * th,
        sp * stagger,
        out,
        high,
        lead,
        out * high,
        high * lead,
        lead * th,
        sp * out,
        sp * high,
        lead * stagger,
    ];
    let m = group("pass");
    let values = super::kernels::combine(&terms, m.vec("weights"));
    let baseline = super::kernels::combine(&terms[..7], m.vec("base"));
    g.expected.resize(a.t.len(), [0.; 15]);
    g.res.resize(a.t.len(), [0.; 15]);
    for ((mean, res), dt) in g.expected.iter_mut().zip(&mut g.res).zip(&g.dt) {
        let t = (0.5 + dt * (0.83 + 0.251 * g.run) / 0.6).clamp(0., 1.) * PI;
        let phase: [f64; 8] = std::array::from_fn(|k| (t * k as f64).cos());
        mean.fill(0.);
        res.fill(0.);
        super::kernels::combine_into(&phase, &values, mean);
        super::kernels::combine_into(&phase, &baseline, res);
        for (r, v) in res.iter_mut().zip(mean) {
            *r = *v - *r;
        }
    }
}
pub(super) fn schedule_goal(a: &Body, g: &mut Goal) {
    let p = &g.p;
    let col =
        |operation: &dyn Fn(f64) -> f64| -> Col { a.t.iter().copied().map(operation).collect() };
    g.open = col(&|t| {
        if p.notice < 0. {
            1.
        } else {
            smoother(t, p.notice, p.notice + 0.176 + 0.047 * g.run)
        }
    });
    g.cancel = col(&|t| {
        if p.cancel < 0. {
            0.
        } else {
            smoother(t, p.cancel, p.cancel + 0.353 + 0.093 * (1. - g.run))
        }
    });
    g.live = g
        .open
        .iter()
        .zip(&g.cancel)
        .map(|(o, c)| if g.outer { 0. } else { o * (1. - c) })
        .collect();
    g.abort = p.cancel >= 0.;
    g.late = p.notice >= 0. && p.notice > g.t - 0.168;
    g.enter = -g.attack;
    g.recover = g.leave;
    g.lift =
        g.dt.iter()
            .map(|&u| window(u, g.enter - 0.069, -0.029, 0.031, g.recover + 0.075))
            .collect();
    g.focus =
        g.dt.iter()
            .map(|&u| {
                window(
                    u,
                    g.enter - 0.442,
                    g.enter - 0.065,
                    -0.169 - 0.091 * g.run,
                    0.394 - 0.047 * g.run,
                )
            })
            .collect();
    response(a, g);
    g.signal = g.live.iter().zip(&g.lift).map(|(x, y)| x * y).collect();
    g.consider = g
        .focus
        .iter()
        .zip(&g.open)
        .zip(&g.cancel)
        .map(|((x, o), c)| x * o * (1. - c))
        .collect();
}
impl Find {
    fn uncancelled(&self) -> Self {
        Self {
            cancel: -1.,
            ..self.clone()
        }
    }
    fn parse(row: &Value) -> Self {
        let get = |i: usize, key: &str| if row.is_array() { &row[i] } else { &row[key] };
        Self {
            alongside: get(0, "alongside").as_f64().unwrap_or(1.78),
            side: get(1, "side").as_f64().unwrap_or(0.527),
            height: get(2, "height").as_f64().unwrap_or(0.917),
            cancel: get(3, "cancel").as_f64().unwrap_or(-1.),
            notice: get(4, "notice").as_f64().unwrap_or(-1.),
            item: get(5, "item").as_str().unwrap_or("orange").to_owned(),
            radius: get(6, "radius").as_f64().unwrap_or(0.035),
            x: get(7, "x").as_f64(),
            z: get(8, "z").as_f64(),
        }
    }
}

fn occupied(a: &Body) -> f64 {
    if a.occupied == "right" {
        1.
    } else {
        -1.
    }
}

fn plan_layer(base: &Body, items: &[Find]) -> Body {
    let mut a = base.clone();
    let mut goals: Vec<_> = items
        .iter()
        .map(|p| {
            let mut g = project(&a, p.clone());
            schedule_goal(&a, &mut g);
            g
        })
        .collect();
    a.goals = goals;
    low_step(&mut a, None);
    anchor_torso(&mut a);
    raising(&mut a);
    aim_pass(&mut a);
    opposite(&mut a);
    goals = std::mem::take(&mut a.goals);
    for g in &mut goals {
        arm::reach(&mut a, g);
    }
    a.goals = goals;
    if a.occupied != "none" {
        let s = occupied(&a);
        keep_bottle(&mut a, s);
    }
    a
}

/// Each new decision reuses the original path and leg clock. Blend only the
/// affected reach, carrying forward the already committed heel lift.
fn history(base: &Body, items: Vec<Find>) -> Body {
    let end = base.t[base.t.len() - 1];
    // What is known so far, in the order of the items. An item joins once it
    // is noticed, and learns of its cancellation only when that happens.
    let mut current: Vec<Option<Find>> = Vec::with_capacity(items.len());
    let mut cues = Vec::new();
    for p in &items {
        let known = p.notice < 0.;
        current.push(known.then(|| p.uncancelled()));
        if !known {
            cues.push(p.notice);
        }
        if 0. <= p.cancel && p.cancel < end {
            cues.push(p.cancel);
        }
    }
    let plan = |current: &[Option<Find>]| {
        let known: Vec<_> = current.iter().flatten().cloned().collect();
        plan_layer(base, &known)
    };
    let mut active = plan(&current);
    if cues.is_empty() {
        return active;
    }
    cues.sort_by(f64::total_cmp);
    cues.dedup();
    for at in cues {
        let before = current.clone();
        let mut changed = false;
        for (slot, p) in current.iter_mut().zip(&items) {
            if p.notice == at {
                *slot = Some(p.uncancelled());
                changed = true;
            }
        }
        let mut goals = active.goals.iter();
        for ((slot, p), was) in current.iter_mut().zip(&items).zip(&before) {
            let goal = was.as_ref().and_then(|_| goals.next());
            if p.cancel != at {
                continue;
            }
            // An item already in the hand cannot be cancelled.
            if goal.is_some_and(|g| g.success && base.t[g.touch] <= at) {
                continue;
            }
            *slot = Some(p.clone());
            changed = true;
        }
        if !changed {
            continue;
        }
        let mut revised = plan(&current);
        let alpha: Col = base
            .t
            .iter()
            .map(|&t| smoother(t, at, at + 0.201))
            .collect();
        if revised.changed {
            let planned = std::array::from_fn(|k| {
                active.heels[k]
                    .iter()
                    .zip(&revised.heels[k])
                    .zip(&alpha)
                    .map(|((&x, &y), &w)| mix(x, y, w))
                    .collect()
            });
            revised.root.clone_from(&base.root);
            low_step(&mut revised, Some(&planned));
        }
        // Keep the committed prefix bit-identical. Recomputing even a zero
        // heel lift can round the shin rotation differently on the second solve.
        let past = base.t.partition_point(|&t| t <= at);
        for j in (2..25).chain(32..51) {
            let r = combine_rot(&column(&active.r, j), &column(&revised.r, j), &alpha);
            for (row, &m) in revised.r[past..].iter_mut().zip(&r[past..]) {
                row[j] = m;
            }
        }
        revised.r[..past].copy_from_slice(&active.r[..past]);
        revised.root[..past].copy_from_slice(&active.root[..past]);
        active = revised;
    }
    for g in &mut active.goals {
        let profile = skill_grip::shape_at(g.s, "fruit", g.p.radius, 0.);
        g.actual = skill_grip::holding_point(&active.r, &active.root, g.s, &[profile]);
        g.success &= length(sub(g.actual[g.touch], g.point)) <= g.tolerance;
    }
    active
}

fn scene(a: &mut Body, cfg: &Value) -> (Value, Value) {
    use skill_object::{flat_room, object_motion, object_tracks, stand_object, stand_table};
    let (mut width, mut lo, mut hi) = (5_f64, -1_f64, f64::NEG_INFINITY);
    for p in &a.path {
        width = width.max(2. * p[0].abs() + 3.);
        lo = lo.min(p[2]);
        hi = hi.max(p[2]);
    }
    let mut blocks = flat_room(lo - 1.2, hi + 2.5, width);
    let mut events = Vec::new();
    let t = &a.t;
    for (k, g) in a.goals.iter().enumerate() {
        let angle = a.heading[g.near] + g.s * PI * 0.5;
        let pos = sub(
            add(g.point, scale(mv(&ry(angle), EZ), 0.142)),
            scale(EY, g.h),
        );
        if g.p.height > 0.021 {
            blocks.extend(stand_table(pos, g.p.height, angle, 0.661, 0.421));
        }
        let prop = stand_object(&g.p.item, g.p.radius, 2. * g.p.radius);
        let mut gone = None;
        let mut center = vec![g.point; t.len()];
        if g.success {
            let touch = t[g.touch];
            let join = 0.047 - 0.018 * g.run;
            for (i, p) in center.iter_mut().enumerate() {
                *p = mix3(*p, g.actual[i], smoother(t[i] - touch, 0., join));
            }
            gone = Some(touch + 0.221 - 0.073 * g.run);
            events.push(("拿到", touch));
        } else if g.abort {
            events.push(("取消", g.p.cancel));
        } else if g.blocked {
            events.push(("手上有东西", g.t));
        } else {
            events.push(("错过", g.t));
        }
        if !g.outer && !g.late {
            events.push(("转头", (g.t - g.attack - 0.271).max(0.).max(g.p.notice)));
            if !g.abort || g.p.cancel > g.t - g.attack {
                events.push(("伸手", (g.t - g.attack).max(0.).max(g.p.notice)));
                events.push((
                    "回到摆臂",
                    t[t.len() - 1].min(if g.abort {
                        g.p.cancel + 0.329
                    } else {
                        g.t + g.leave
                    }),
                ));
            }
        }
        a.objects.push(object_motion(
            &format!("拾取物{}", k + 1),
            t,
            &center,
            &[crate::rig::IDENTITY],
            prop,
            None,
            gone,
        ));
    }
    if let Some(at) = cfg["angles"][1][0].as_f64() {
        events.push(("转向", at));
    }
    events.sort_by(|a, b| a.1.total_cmp(&b.1));
    (
        json!(events),
        object_tracks(&a.objects, blocks, a.hz, t.len()),
    )
}

pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    if mode == "SideCatch" {
        return super::skill_gather::solve(cfg);
    }
    let (base, original) = Body::new(cfg)?;
    let items = cfg["targets"]
        .as_array()
        .ok_or(AjianError::Arithmetic("Missing reach targets"))?
        .iter()
        .map(Find::parse)
        .collect();
    let mut a = history(&base, items);
    let (events, props) = scene(&mut a, cfg);
    let rows = finalize(&a, &original)?;
    Ok(Response {
        rows,
        events,
        props,
    })
}

/// Keep the unmodified ground trajectory and restore the original local
/// leg rotations whenever the reach did not need to lower the hips.
pub(super) fn finalize(a: &Body, reference: &[Col]) -> Result<Vec<Col>, AjianError> {
    let mut rows = from_world(&a.root, &a.r);
    normalize(&mut rows)?;
    for (row, was) in rows.iter_mut().zip(reference) {
        row[0] = was[0];
        row[2] = was[2];
        if !a.changed {
            for (slot, &j) in body().ids.iter().enumerate() {
                if matches!(j,1|69..=72|83..=86) {
                    let start = 3 + 4 * slot;
                    row[start..start + 4].copy_from_slice(&was[start..start + 4]);
                }
            }
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn later_targets_do_not_rewrite_the_first_reach() {
        let preset = crate::presets::move_preset("pass/Triplet").unwrap();
        let cfg = &preset["params"];
        let (base, _) = Body::new(cfg).unwrap();
        let items: Vec<_> = cfg["targets"]
            .as_array()
            .unwrap()
            .iter()
            .map(Find::parse)
            .collect();
        let first = plan_layer(&base, &items[..1]);
        let known = base.t.partition_point(|&t| t <= items[1].notice);
        let full = history(&base, items);
        assert_eq!(full.goals.len(), 3);
        assert!(full.goals.iter().all(|g| g.success));
        assert_eq!(full.goals[0].touch, first.goals[0].touch);
        assert_eq!(&full.root[..known], &first.root[..known]);
        for (i, (actual, expected)) in full.r[..known].iter().zip(&first.r).enumerate() {
            for j in 0..87 {
                assert_eq!(actual[j], expected[j], "frame {i}, joint {j}");
            }
        }
    }

    #[test]
    fn cancellation_keeps_the_first_item_on_the_table() {
        let preset = crate::presets::move_preset("along/BlueSwap14").unwrap();
        let clip = solve("SideCatch", &preset["params"]).unwrap();
        let first = clip.props["第一件"]["xyz_xyzw"].as_array().unwrap();
        let second = clip.props["第二件"]["xyz_xyzw"].as_array().unwrap();
        assert_eq!(first.len(), clip.rows.len());
        assert_eq!(second.len(), clip.rows.len());
        assert!(first.iter().all(|r| r == &first[0]));
        let pickup = clip
            .events
            .as_array()
            .unwrap()
            .iter()
            .find(|cue| cue[0] == "右手拿起")
            .expect("second pickup");
        let touch = (pickup[1].as_f64().unwrap() * preset["params"]["hz"].as_f64().unwrap())
            .round_ties_even() as usize;
        assert!(second[..touch].iter().all(|r| r == &second[0]));
        assert_ne!(second.last(), second.first());
    }

    #[test]
    fn a_cancelled_reach_is_not_seen_coming() {
        let preset = crate::presets::move_preset("pass/Abort").unwrap();
        let cfg = &preset["params"];
        let (base, _) = Body::new(cfg).unwrap();
        let item = Find::parse(&cfg["targets"][0]);
        let known = base.t.partition_point(|&t| t <= item.cancel);
        let taken = plan_layer(&base, &[item.uncancelled()]);
        let dropped = history(&base, vec![item]);
        assert!(taken.goals[0].success && !dropped.goals[0].success);
        assert!(dropped.r[..known] == taken.r[..known]);
        assert!(dropped.r[known..] != taken.r[known..]);

        let clip = solve("PassBy", cfg).unwrap();
        let track = clip.props["拾取物1"]["xyz_xyzw"].as_array().unwrap();
        assert!(track.iter().all(|row| row == &track[0]));
    }

    #[test]
    fn an_item_already_in_the_hand_cannot_be_cancelled() {
        let preset = crate::presets::move_preset("pass/Abort").unwrap();
        let (base, _) = Body::new(&preset["params"]).unwrap();
        let mut item = Find::parse(&preset["params"]["targets"][0]);
        let taken = plan_layer(&base, &[item.uncancelled()]);
        item.cancel = base.t[taken.goals[0].touch] + 0.1;
        let kept = history(&base, vec![item]);
        assert!(kept.goals[0].success && !kept.goals[0].abort);
        assert!(kept.r == taken.r);
    }
}
