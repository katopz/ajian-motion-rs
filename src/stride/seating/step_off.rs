//! From the footbar of a high seat straight into a walk. One foot takes the
//! floor beside the seat while the body is still supported, the other leaves
//! the bar and swings through into the first stride.
mod trunk;

use super::stool::{self, bar_depth, bell, Action, Body, Plan, Side, Stool};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, np_round, Mat3, Vec3},
    stride::{
        action::{combine_rot, fk, from_world, legs_from_anchors, Anchor},
        changes, course,
        kernels::combine,
        phase, refuse,
        signal::{integrate, interp},
        skill_gaze::flat,
        skill_low::rocker,
        skill_seat::field::phase_terms,
        skill_stairs::steps::environment,
        skills::Response,
        state::{Channels, Col, Course, Gait, Runner, State},
        vectors::*,
        weights::group,
    },
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Route {
    First,
    Through,
    Soft,
    Release,
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Knee {
    Simple,
    Float,
}

/// Where the character waits before mounting. `first` names the mounting
/// foot, and that is the one away from this side.
#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Entry {
    Auto,
    Left,
    Right,
    Opposite,
    Return,
}

/// What is set besides the seat itself.
#[derive(Deserialize)]
struct Walk {
    speed: f64,
    path: Route,
    knee: Knee,
    /// How much of the fitted transfer is used.
    transfer: f64,
    entry_side: Entry,
}

/// How the last foot leaves the bar.
struct Swing {
    drive: f64,
    lift: f64,
    descent: f64,
    flex: f64,
    delay: f64,
    /// Seconds from the release of the seat to the walk, in its own clock.
    offset: f64,
    /// Share of the walking speed in the first step, which is also a step down.
    pace: f64,
}

const RELEASE: Swing = Swing {
    drive: 0.85,
    lift: 0.96,
    descent: 0.78,
    flex: 0.836,
    delay: 0.,
    offset: 0.402,
    pace: 0.736,
};
const SOFT: Swing = Swing {
    drive: 0.916,
    lift: 0.63,
    descent: 0.831,
    flex: 1.19,
    delay: -0.021,
    offset: 0.424,
    pace: 0.775,
};

/// The walk, already turned to the exit and moved to its first footprint.
struct Gone {
    root: Vec<Vec3>,
    r: World,
    h: Col,
    feet: [Anchor; 2],
}

struct StepOff {
    a: Plan,
    b: Body,
    feet: [Anchor; 2],
    gone: Gone,
    speed: f64,
    depart: f64,
    step: f64,
    /// Radians of the exit, towards its side.
    turn: f64,
    /// The foot that takes the floor first.
    stand: usize,
    /// Between the two floor contacts, 0 to 1.
    u: Col,
    law: Channels,
    learn: f64,
    touch: Vec3,
}

fn check(ok: bool, text: &str) -> Result<(), AjianError> {
    if ok {
        Ok(())
    } else {
        refuse(text)
    }
}

fn running_max(x: impl Iterator<Item = f64>) -> Col {
    x.scan(f64::NEG_INFINITY, |top, v| {
        *top = top.max(v);
        Some(*top)
    })
    .collect()
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let fail = |e| AjianError::Message(format!("Invalid seat settings: {e}"));
    let mut p = Stool::deserialize(cfg).map_err(fail)?;
    let w = Walk::deserialize(cfg).map_err(fail)?;
    check(
        p.yaw >= 0. || p.leave == Side::Left,
        "Negative yaw indicates a left exit. Choose leave=left or a positive yaw.",
    )?;
    p.yaw = p.yaw.abs();
    check(p.closed(), "Stool settings out of range")?;
    check(
        p.action != Action::Enter,
        "Start on the seat or include both actions for a walk-out.",
    )?;
    check(
        (0. ..=1.).contains(&w.transfer),
        "transfer must be in [0,1] and knee must be simple or float",
    )?;
    check(
        (0.801..=1.52).contains(&w.speed),
        "High seat walking settings exceed the support range",
    )?;
    check(
        w.entry_side == Entry::Auto || p.action == Action::Both,
        "Entry side only applies to a full on-and-off action",
    )?;
    match w.entry_side {
        Entry::Auto => {}
        Entry::Left => p.first = Side::Right,
        Entry::Right => p.first = Side::Left,
        Entry::Opposite => p.first = p.leave,
        Entry::Return => p.first = p.leave.other(),
    }
    let swing = match w.path {
        Route::First => {
            return refuse("The path 'first' is not ported. Choose through, release or soft")
        }
        Route::Soft => &SOFT,
        Route::Release | Route::Through => &RELEASE,
    };
    let mut c = plan(p, &w, swing)?;
    take_foot(&mut c);
    if w.path == Route::Through {
        exit_foot(&mut c);
    } else {
        drop_path(&mut c, swing);
    }
    let float = w.knee == Knee::Float;
    trunk::ease_shoe(&mut c, if float { 0.92 } else { 1. });
    trunk::lead_out(&mut c);
    if w.path != Route::Through {
        ease_rear(&mut c, swing.flex);
    }
    trunk::aim_knees(&mut c, float);
    trunk::free_arms(&mut c, if float { 0.973 } else { 0.86 });
    finish(c, w.path != Route::Through)
}

/// The outgoing walk on its own frames, with a shorter first step.
fn launch(
    p: &Stool,
    start: f64,
    speed: f64,
    first: f64,
) -> Result<(State, World, [Anchor; 2]), AjianError> {
    let lead_left = p.leave == Side::Right;
    let mut gait = Gait {
        hz: p.hz,
        speed,
        life: p.life,
        arm: 0.954,
        skill: true,
        predict: true,
        runner: Runner::Kinetic,
        ..Course::gait(
            vec![[0., start], [speed, p.after]],
            vec![],
            lead_left,
            p.seed,
            0.878,
        )
    };
    let q = gait.course.as_mut().expect("a course");
    q.stance = 0.207;
    q.readiness = 0.45;
    q.pickup = 0.974;
    let (timed, ramps, stops) = course::schedule(&gait)?;
    let mut a = phase::begin(timed)?;
    a.ramps = ramps;
    a.stops = stops;
    course::pace(&mut a)?;
    let tm = a.ramps[0].tm;
    for (v, &t) in a.v.iter_mut().zip(&a.t) {
        *v *= mix(first, 1., smoother(t, tm - 0.174, tm + 0.681));
    }
    a.s = integrate(&a.v, &a.t);
    let origin = a.s[a.pad];
    a.route_length = a.s[a.window.end - 1] - origin;
    a.path = a.s.iter().map(|s| [0., 0., s - origin]).collect();
    a.stops[0].pos = a.path[a.pad];
    a.stops[0].travel = origin;
    course::step_clock(&mut a)?;
    phase::decode(&mut a);
    changes::coordinate(&mut a);
    let (solved, feet) = changes::finish_with_feet(a);
    let feet = feet.map(|f| Anchor {
        ank: f.ank,
        p: f.p,
        toe: f.toe,
        yaw: f.yaw,
        pole: f.pole,
        custom_pole: None,
    });
    Ok((solved.a, solved.r, feet))
}

fn plan(mut p: Stool, w: &Walk, swing: &Swing) -> Result<StepOff, AjianError> {
    let mut a = stool::plan(p.clone());
    let depart = a.rise + swing.offset * a.stand;
    let (walk, r, feet) = launch(&p, depart, w.speed, swing.pace)?;
    let count = walk.window.len();
    if count > a.t.len() {
        p.after += (count - a.t.len() + 1) as f64 / p.hz;
        a = stool::plan(p);
    }
    a.keep.end = count;
    // Frames of the whole clip, also the seated part that a leave-only shot
    // hides, so the swing foot is right before its release.
    let index = |i: usize| (i + walk.window.start).min(walk.t.len() - 1);
    let n = a.t.len();
    let turn = a.exit * a.p.yaw * RAD;
    let face = ry(turn);
    let col = |x: &[f64]| (0..n).map(|i| x[index(i)]).collect::<Col>();
    let rows = |x: &[Vec3]| (0..n).map(|i| mv(&face, x[index(i)])).collect::<Vec<_>>();
    let raised = |x: Col| x.iter().map(|y| y + turn).collect::<Col>();
    let gone = Gone {
        root: rows(&walk.root),
        r: (0..n)
            .map(|i| {
                let mut row = r[index(i)];
                for rot in &mut row[1..] {
                    *rot = mul_mat(&face, rot);
                }
                row
            })
            .collect(),
        h: raised(col(&walk.h)),
        feet: feet.map(|f| Anchor {
            ank: rows(&f.ank),
            p: col(&f.p),
            toe: col(&f.toe),
            yaw: raised(col(&f.yaw)),
            pole: col(&f.pole),
            custom_pole: None,
        }),
    };
    let (b, feet) = stool::seated(&a);
    let step = walk.ramps[0].tm;
    let contact = a.rise + 0.225 * a.stand;
    let span = step - contact;
    let u: Col = a.t.iter().map(|t| (t - contact) / span).collect();
    Ok(StepOff {
        law: response(&u, a.p.yaw, a.p.footbar, span),
        stand: usize::from(a.exit > 0.),
        speed: w.speed,
        learn: w.transfer,
        touch: [0.; 3],
        a,
        b,
        feet,
        gone,
        depart,
        step,
        turn,
        u,
    })
}

/// The fitted transfer for an exit angle, a bar height and a step time.
fn response(u: &[f64], angle: f64, bar: f64, step: f64) -> Channels {
    let m = group("transfer");
    let q = [
        1.,
        ((angle - 89.) / 34.).clamp(-1.24, 1.39),
        ((bar - 0.218) / 0.068).clamp(-1.15, 1.23),
        ((step - 0.933) / 0.34).clamp(-1.26, 1.46),
    ];
    let weights = m.arr("weights");
    let table = combine(&q, &weights.data);
    let domain = m.vec("domain");
    let rows: Vec<Col> = u
        .iter()
        .map(|u| {
            combine(
                &phase_terms((u - domain[0]) / domain[1], weights.shape[1]),
                &table,
            )
        })
        .collect();
    Channels::from_rows(m.text("keys"), &rows)
}

/// A foot on the bar, seen from above.
fn on_bar(p: &Stool, s: f64) -> Vec3 {
    [s * 0.5 * p.width, 0., bar_depth(p) + 0.013 * s]
}

/// First support. The toe clears the side, descends and receives the weight.
fn take_foot(c: &mut StepOff) {
    let (p, s, k, learn) = (&c.a.p, c.a.exit, c.stand, c.learn);
    let at = |name: &str, u: f64| interp(u, &c.u, &c.law[name]);
    // Keep a gap outside the rail, not a wide straddle exit.
    let side = mix(
        0.222 + p.width * 0.419,
        at("fx", 0.267).clamp(0.251, 0.355),
        learn * 0.779,
    ) + 0.013
        + 0.034 * ease(p.yaw, 77., 98.)
        + 0.027 * ease(c.speed, 1.09, 1.5);
    // A wider exit direction leaves the shoe less forward.
    let ahead = mix(0.092, at("fz", 0.241).clamp(-0.017, 0.148), 0.511 * learn)
        + 0.045 * (1. - ease(p.yaw, 57., 91.));
    let target = [
        s * (side - 0.023).clamp(0.245, 0.399),
        0.,
        ahead.clamp(0.032, 0.162),
    ];
    c.touch = target;
    let idx = ((c.depart - 0.092) * p.hz).round_ties_even() as usize;
    let offset = flat(sub(target, c.gone.feet[k].ank[idx]));
    for v in &mut c.gone.root {
        *v = add(*v, offset);
    }
    for v in c.gone.feet.iter_mut().flat_map(|f| &mut f.ank) {
        *v = add(*v, offset);
    }
    let low = running_max(c.law["foot"].iter().map(|f| (1. - f).clamp(0., 1.)));
    let shift: Col = c.u.iter().map(|&u| smoother(u, -0.462, 0.034)).collect();
    let loaded = running_max(c.u.iter().enumerate().map(|(i, &u)| {
        let load = smoother(u, -0.564, -0.306) * smoother(0.127 - u, 0., 0.263);
        mix(shift[i], low[i], load)
    }));
    let stance = on_bar(p, s);
    let want = &c.gone.feet[k];
    let yaw_end = want.yaw[idx];
    let wide = 0.024 + 0.016 * ease(c.turn * s, 1.1, 1.53);
    let old = &mut c.feet[k];
    for (i, &u) in c.u.iter().enumerate() {
        let go = smoother(u, -0.812, -0.043);
        let along = smoother(u, -0.727, -0.012);
        let tuck = 4. * go * (1. - go);
        let shift = mix(shift[i], loaded[i], learn * 0.48);
        let yaw = mix(s * 0.058, yaw_end, smoother(u, -0.811, -0.044));
        let heel =
            0.124 * tuck + 0.126 * smoother(u, -0.346, -0.049) * (1. - smoother(u, 0., 0.335));
        let toe = heel * 0.527;
        let (rise, roll) = rocker(heel, toe);
        let pos = [
            mix(stance[0], target[0], go) + s * wide * tuck,
            rise + p.footbar * (1. - shift) + 0.056 * tuck,
            mix(stance[2], target[2], along) + 0.061 * tuck,
        ];
        let pos = add(pos, turned(&ry(yaw), 0., 0., roll));
        let middle = smoother(u, -1.04, -0.811);
        let capture = smoother(u, 0.03, 0.338);
        hand_on(old, want, i, [heel, toe, yaw], pos, capture, middle);
    }
}

/// Replace a seated foot by `pose`, and that by the walk once it has landed.
fn hand_on(
    old: &mut Anchor,
    want: &Anchor,
    i: usize,
    [heel, toe, yaw]: [f64; 3],
    pos: Vec3,
    landed: f64,
    on: f64,
) {
    old.ank[i] = mix3(old.ank[i], mix3(pos, want.ank[i], landed), on);
    old.yaw[i] = mix(old.yaw[i], mix(yaw, want.yaw[i], landed), on);
    old.p[i] = mix(old.p[i], mix(heel, want.p[i], landed), on);
    old.toe[i] = mix(old.toe[i], mix(toe, want.toe[i], landed), on);
}

/// The other foot comes through in one arc, from the bar to the first walking
/// footprint, without a second pause beside the support.
fn exit_foot(c: &mut StepOff) {
    const MARK: f64 = 0.233;
    let (p, s, k) = (&c.a.p, -c.a.exit, 1 - c.stand);
    let (old, new) = (&mut c.feet[k], &c.gone.feet[k]);
    let start = on_bar(p, s);
    let idx = (((c.step + 0.111) * p.hz).round_ties_even() as usize).min(c.u.len() - 1);
    let end = new.ank[idx];
    let push = (0.056 + 0.11 * length(flat(sub(end, start)))).clamp(0.09, 0.178);
    for (i, &u) in c.u.iter().enumerate() {
        let progress = smoother(u, MARK, 1.072);
        let touch = smoother(u, 0.531, 1.036);
        let lift =
            smoother(u, MARK - 0.054, MARK + 0.203) * (1. - smoother(u, MARK + 0.257, 0.877));
        let bow = 4. * progress * (1. - progress);
        // Free the toe before cutting across the front edge.
        let lead = smoother(u, MARK - 0.042, MARK + 0.186) * (1. - smoother(u, MARK + 0.266, 0.84));
        let yaw = mix(0.058 * s, new.yaw[idx], smoother(u, MARK + 0.023, 0.936));
        let heel = 0.165 * lift - 0.136 * bell(u - 0.923, 0.132);
        let toe = 0.641 * heel;
        let (rise, roll) = rocker(heel, toe);
        let mut pos = mix3(start, flat(end), progress);
        pos[1] = rise + p.footbar * (1. - touch) + 0.032 * lift;
        let nose = [0.024 * s * bow, 0., push * (0.536 * lead + 0.464 * bow)];
        let pos = add(pos, add(nose, turned(&ry(yaw), 0., 0., roll)));
        // A shared landing anchor avoids drift from an orientation blend.
        let take = smoother(u, 0.884, 1.164);
        let on = smoother(u, MARK - 0.321, MARK - 0.113);
        hand_on(old, new, i, [heel, toe, yaw], pos, take, on);
    }
}

/// The same foot with a softer end of its descent. It eases away from the
/// plank and advances across the front before the knee opens.
fn drop_path(c: &mut StepOff, q: &Swing) {
    let (p, s, k) = (&c.a.p, -c.a.exit, 1 - c.stand);
    let (old, new) = (&mut c.feet[k], &c.gone.feet[k]);
    let origin = on_bar(p, s);
    let idx = (((c.step + 0.123) * p.hz).round_ties_even() as usize).min(c.u.len() - 1);
    let target = new.ank[idx];
    let high = ease(p.footbar, 0.134, 0.325);
    let off = 0.227 - 0.083 * q.drive + q.delay;
    // Clear the rim of the rail before lifting the knee much farther. A step
    // returning towards the stool needs a longer sweep.
    let rim = bar_depth(p) + 0.097 + 0.059 + 0.093 + 0.027 * high;
    let through = (rim - (origin[2] + 0.319 * (target[2] - origin[2]))).clamp(0., 0.311);
    let start = 0.467 - 0.164 * q.descent + 0.48 * q.delay;
    for (i, &u) in c.u.iter().enumerate() {
        let progress = mix(smoother(u, off - 0.048, 1.119), ease(u, off, 1.021), 0.704);
        let scoop =
            smoother(u, off - 0.045, 0.461 + q.delay) * (1. - smoother(u, 0.49 + q.delay, 0.991));
        let arc = 4. * progress * (1. - progress);
        let yaw = mix(s * 0.058, new.yaw[idx], smoother(u, off + 0.006, 0.968));
        let light = smoother(u, off - 0.073, off + 0.178) * (1. - smoother(u, off + 0.242, 0.646));
        let tip = 0.145 * light - 0.116 * bell(u - 0.888, 0.117);
        let toe = 0.637 * tip;
        let (rise, roll) = rocker(tip, toe);
        let drop = mix(
            ease(u, start + 0.065, 1.029),
            smoother(u, start - 0.065, 1.057),
            0.745,
        );
        let mut pos = mix3(origin, flat(target), progress);
        pos[0] += s * (0.017 * arc - 0.024 * scoop);
        pos[1] = rise + p.footbar * (1. - drop) + (0.015 + 0.009 * high) * light * q.lift;
        pos[2] += through * scoop + 0.031 * arc;
        let pos = add(pos, turned(&ry(yaw), 0., 0., roll));
        let release = smoother(u, 0.889, 1.151);
        let on = smoother(u, off - 0.29, off - 0.083);
        hand_on(old, new, i, [tip, toe, yaw], pos, release, on);
    }
}

/// Keep some bend of the knee through the transfer: lower the pelvis where
/// the rear leg would otherwise straighten, smoothly and on a fixed support.
fn ease_rear(c: &mut StepOff, flex: f64) {
    let hz = c.a.p.hz;
    let j = if c.a.exit > 0. { 69 } else { 83 };
    let foot = &c.feet[1 - c.stand];
    let (l1, l2) = (length(bone(j + 1)), length(bone(j + 2)));
    let pay: Col = (0..c.u.len())
        .map(|i| {
            let u = c.u[i];
            let hip = add(c.b.root[i], mv(&c.b.r[i][1], bone(j)));
            let leg = sub(hip, foot.ank[i]);
            let fall = mix(smoother(u, 0.267, 1.159), ease(u, 0.261, 1.11), 0.632);
            let knee = (1. - fall) * 1.14 + 0.254;
            let across = length(flat(leg));
            let reach = l1 * l1 + l2 * l2 + 2. * l1 * l2 * knee.cos() - across * across;
            (leg[1] - reach.max(0.027).sqrt()).clamp(0., 0.034)
                * smoother(u, 0.449, 0.756)
                * (1. - smoother(u, 1.079, 1.329))
        })
        .collect();
    // An even window reaches one frame farther back, as in scipy.
    let size = ((0.133 * hz) as usize).max(1);
    let (back, ahead) = (size / 2, size - size / 2);
    let pad: Col = (0..pay.len())
        .map(|i| {
            pay[i.saturating_sub(back)..(i + ahead).min(pay.len())]
                .iter()
                .copied()
                .fold(0., f64::max)
        })
        .collect();
    for (root, drop) in c.b.root.iter_mut().zip(smooth(&pad, 0.066 * hz)) {
        root[1] -= drop * flex;
    }
}

fn column(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|row| row[j]).collect()
}

fn put(r: &mut World, j: usize, track: Vec<Mat3>) {
    for (row, rot) in r.iter_mut().zip(track) {
        row[j] = rot;
    }
}

/// The first frame at which a shoe rests on the floor, after the seat begins
/// to release the body.
fn floor_contact(
    c: &StepOff,
    p: &[[Vec3; 87]],
    r: &World,
    ankle: usize,
) -> Result<f64, AjianError> {
    let toe = ankle + 1;
    let points = [
        (ankle, [0., -rest(ankle)[1] + 0.001, -0.025]),
        (ankle, [0., -rest(ankle)[1] + 0.001, 0.041]),
        (toe, [0., -rest(toe)[1] + 0.002, 0.001]),
        (toe, [0., -rest(toe)[1] + 0.005, 0.055]),
    ];
    c.a.t[c.a.keep.clone()]
        .iter()
        .enumerate()
        .find(|(i, t)| {
            **t > c.a.rise - 0.071 * c.a.stand
                && points
                    .iter()
                    .any(|(j, v)| p[*i][*j][1] + mv(&r[*i][*j], *v)[1] < 0.0097)
        })
        .map(|(_, t)| *t)
        .ok_or_else(|| AjianError::Message("No floor contact".into()))
}

fn finish(mut c: StepOff, mark_swing: bool) -> Result<Response, AjianError> {
    legs_from_anchors(
        &mut c.b.root,
        &mut c.b.r,
        &c.feet,
        c.a.p.hz,
        0.092,
        0.067,
        Some(&c.b.h),
    );
    // Keep the solved walk from the second stance on, with its leg twist and
    // the natural roll of the heel.
    let mask: Col =
        c.a.t
            .iter()
            .map(|t| smoother(t - c.step, 0.03, 0.436))
            .collect();
    for (i, w) in mask.iter().enumerate() {
        c.b.root[i] = mix3(c.b.root[i], c.gone.root[i], *w);
    }
    for &j in &body().ids {
        let track = combine_rot(&column(&c.b.r, j), &column(&c.gone.r, j), &mask);
        put(&mut c.b.r, j, track);
    }
    let keep = c.a.keep.clone();
    let rows: Vec<_> = from_world(&c.b.root, &c.b.r).drain(keep.clone()).collect();
    let (p, r) = fk(&rows);
    let (exit, both) = (c.a.exit, c.a.p.action == Action::Both);
    let first = if exit < 0. { 71 } else { 85 };
    let drops = [
        floor_contact(&c, &p, &r, first)?,
        floor_contact(&c, &p, &r, 156 - first)?,
    ];
    let (start, end) = (rows[0][0], rows[rows.len() - 1][0]);
    check(
        !both || ((end > 0.) == (exit > 0.) && (start > 0.) == (c.a.first < 0.)),
        "Resolved exit side conflicts with world positions",
    )?;
    // The whole way out stays on the same still floor.
    let mut blocks = stool::room(&c.a.p);
    let (mut side, mut along) = (0f64, 0f64);
    for v in &c.b.root[keep.clone()] {
        side = side.max(v[0].abs());
        along = along.max((v[2] - 0.285).abs());
    }
    blocks[0]["size"][0] = json!((2. * (side + 3.21)).max(12.));
    blocks[0]["size"][2] = json!((2. * (along + 3.21)).max(10.));
    Ok(Response {
        events: json!(events(&c, &p, drops, mark_swing)),
        rows,
        props: environment(blocks),
    })
}

fn events(
    c: &StepOff,
    p: &[[Vec3; 87]],
    drops: [f64; 2],
    mark_swing: bool,
) -> Vec<(&'static str, f64)> {
    let a = &c.a;
    let t = &a.t[a.keep.clone()];
    let (from, to) = (t[0], t[t.len() - 1]);
    let (landing, rear) = if a.exit < 0. {
        ("左脚落地", 85)
    } else {
        ("右脚落地", 71)
    };
    const LEAVE_BAR: &str = "脚踏上的脚迈出";
    let mut marks: Vec<_> = [
        ("踩上脚踏", a.sit + 0.437 * a.lap),
        ("坐上高凳", a.sit + 0.78 * a.lap),
        ("双脚放好", a.sit + 1.293 * a.lap),
        ("转头看向出口", a.rise - 0.34 * a.stand),
        (landing, drops[0]),
        ("重心离开座面", a.rise + 0.409 * a.stand),
        (LEAVE_BAR, a.rise + 0.548 * a.stand),
        ("第一步踩实", drops[1]),
        ("顺势走开", c.step + 0.46),
    ]
    .into_iter()
    .filter(|(_, t)| (from..=to).contains(t))
    .map(|(name, t)| (name, np_round(t - from, 4)))
    .collect();
    marks.sort_by(|a, b| a.1.total_cmp(&b.1));
    if mark_swing {
        // When the rear ankle really leaves a small envelope around its rest.
        let t: Col = t.iter().map(|t| t - from).collect();
        let [lo, hi] = drops.map(|t| t - from);
        let begin = t.partition_point(|t| *t < lo);
        let moved = (begin..t.len())
            .take_while(|i| t[*i] < hi)
            .find(|i| length(sub(p[*i][rear], p[begin][rear])) >= 0.024);
        if let Some(i) = moved {
            for mark in marks.iter_mut().filter(|m| m.0 == LEAVE_BAR) {
                *mark = ("后脚迈出", np_round(t[i], 4));
            }
            marks.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
    }
    marks
}
