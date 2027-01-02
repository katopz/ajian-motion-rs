//! The clock of a carry, and the body that stands, turns or walks under it.
use super::{field::lift_motion, Anchor, Carry, Crate, Finish};
use crate::format::AjianError;
use crate::linalg::{mv, Vec3};
use crate::stride::{
    changes,
    skill_low::rocker,
    skill_route::course_state,
    skill_station::{standing, turned_body},
    state::{Col, Foot},
    vectors::*,
};
use serde_json::json;

/// The unloaded body: `free` is filled for a turn on the spot only.
struct Base {
    t: Col,
    h: Col,
    root: Vec<Vec3>,
    world: World,
    feet: [Anchor; 2],
    free: Option<[Col; 2]>,
    go: f64,
    mid: f64,
    arrive: f64,
    decision: f64,
}

fn window(
    solved: super::super::pose::Solved,
    feet: [Foot; 2],
) -> (Col, Col, Vec<Vec3>, World, [Anchor; 2]) {
    let a = solved.a;
    let w = a.window;
    (
        a.t[w.clone()].to_vec(),
        a.h[w.clone()].to_vec(),
        a.root[w.clone()].to_vec(),
        solved.r[w.clone()].to_vec(),
        feet.map(|f| Anchor::from_foot(&f, w.clone())),
    )
}

/// Limit how far the planted foot trails a turn: it rolls about its ball. The
/// free one goes around the other leg instead of widening both footprints.
fn follow_turn(feet: &mut [Anchor; 2], free: &[Col; 2], h: &[f64], turn: f64, hz: f64) {
    let swing = ease(turn.abs(), 53., 129.);
    for ((f, free), s) in feet.iter_mut().zip(free).zip([-1., 1.]) {
        for i in 0..h.len() {
            let progress = h[i] / (turn * RAD);
            let amount = (0.283 + 0.233 * swing)
                * smoother(progress, 0.004, 0.21)
                * (1. - smoother(progress, 0.806, 0.998));
            let (y, pitch, toe) = (f.yaw[i], f.p[i], f.toe[i]);
            let more = amount * super::wrap(h[i] + 0.115 * s - y);
            let bent = (more * more + 0.018 * 0.018).sqrt() - 0.018;
            let heel = limit(bent, 0., 0.389, 0.002) * 0.288;
            let (npitch, ntoe) = (pitch + heel, toe + 0.239 * heel);
            let (q, z0) = rocker(pitch, toe);
            let (v, z1) = rocker(npitch, ntoe);
            let base = add(f.ank[i], turned(&ry(y), 0., -q, 0.121 - z0));
            f.ank[i] = add(base, turned(&ry(y + more), 0., v, z1 - 0.121));
            f.p[i] = npitch;
            f.toe[i] = ntoe;
            f.yaw[i] = y + more;
            f.pole[i] += 0.357 * more;
        }
        if turn.abs() > 76. {
            let q = smoother(turn.abs(), 76., 144.);
            let free: Col = free.iter().map(|v| v.clamp(0., 1.)).collect();
            let arc = smooth(&free, hz * 0.028);
            for i in 0..h.len() {
                let travel = mv(
                    &ry(h[i]),
                    [(0.012 + 0.019 * q) * s, 0.018 + 0.011 * q, 0.018 * q],
                );
                let amount = arc[i] * smoother(free[i], 0.002, 0.164);
                f.ank[i] = add(f.ank[i], scale(travel, amount * q));
            }
        }
    }
}

pub(super) fn lift_clock(p: Crate) -> Result<Carry, AjianError> {
    let pick = p.height >= 0.;
    let (put, give) = (p.finish == Finish::Put, p.finish == Finish::Give);
    let off = p.size * p.grip;
    let start = if pick { p.height.max(0.) } else { 0. } + off;
    let (load, hz) = (p.load, p.hz);
    let fast = p.pace * (1.02 - 0.066 * load);
    let t0 = (0.796 + 0.151 * ease(start, 0.796, 1.26) + 0.051 * load) / fast;
    let d = 1. / fast;
    let c = if pick {
        ((p.before + t0) * hz).round_ties_even() / hz
    } else {
        -20.
    };
    // The next action starts while the box still settles against the trunk.
    let wait = if pick { c + 0.817 * d } else { p.before };
    let tail = match p.finish {
        Finish::Put => 1.14 * d,
        Finish::Give => 0.917 * d,
        Finish::Hold => 0.,
    };
    let end_pad = p.after + tail;
    let (life, stance) = (p.life * 0.859, 0.216 + 0.016 * load);
    let left = match p.lead.as_str() {
        "auto" if p.turn < 0. => -1.,
        "auto" => 1.,
        "left" => -1.,
        _ => 1.,
    };
    let base = if p.travel > 0. {
        let out = if pick { c + 1.044 * d } else { p.before };
        let angles = if p.turn == 0. {
            json!([])
        } else {
            json!([
                [0., 0.],
                [0.22, 0.072 * p.turn],
                [0.86, 0.977 * p.turn],
                [1., p.turn]
            ])
        };
        let mut cfg = json!({
            "hz": hz as u32, "life": life, "seed": p.seed, "stance": stance,
            "levels": [[0., out], [p.speed, p.travel], [0., end_pad]],
            "readiness": 0.77, "pickup": 0.984, "brake": 0.98,
            "stride_width": 1. + 0.227 * load,
        });
        if p.turn != 0. {
            cfg["turns"] = angles;
        }
        let (solved, feet) = changes::finish_with_feet(course_state(&cfg)?);
        let arrive = solved.a.ramps[solved.a.ramps.len() - 1].t1;
        let w = solved.a.window.clone();
        let heading = &solved.a.heading[w.clone()];
        let gap = |i: usize| (heading[i] - p.turn * RAD * 0.5).abs();
        let half = (0..heading.len()).fold(0, |k, i| if gap(i) < gap(k) { i } else { k });
        let mid = solved.a.t[w.start + half];
        let (t, h, root, world, feet) = window(solved, feet);
        Base {
            t,
            h,
            root,
            world,
            feet,
            free: None,
            go: out,
            mid,
            arrive,
            decision: arrive - 0.51 * d,
        }
    } else if p.turn != 0. {
        let b = turned_body(&json!({
            "hz": hz as u32, "life": life, "seed": p.seed, "stance": stance, "angle": p.turn,
            "tempo": (fast * (0.994 - 0.086 * load)).clamp(0.705, 1.42),
            "wait": wait, "settle": end_pad, "stagger": left * 0.052, "response": 0.81,
        }))?;
        let (t, h, root, world, feet) = window(b.solved, b.feet);
        let arrive = t[t.len() - 1] - end_pad;
        Base {
            t,
            h,
            root,
            world,
            feet,
            free: Some(b.free),
            go: wait,
            mid: b.midpoint,
            arrive,
            decision: arrive - 0.453 * d,
        }
    } else {
        let arrive = wait + 0.259 * d;
        let (solved, feet) = standing(&json!({
            "hz": hz as u32, "life": life, "seed": p.seed, "stance": stance,
            "seconds": arrive + end_pad, "stagger": left * 0.052, "support": -left * 0.012,
        }))?;
        let (t, h, root, world, feet) = window(solved, feet);
        Base {
            t,
            h,
            root,
            world,
            feet,
            free: None,
            go: wait,
            mid: wait,
            arrive,
            decision: arrive,
        }
    };
    let depart = base.decision + if put { 0.866 } else { 0.691 } * d;
    let leave = if give || put {
        (hz * depart).round_ties_even() / hz
    } else {
        base.t[base.t.len() - 1] + 27.
    };
    let mut feet = base.feet;
    for f in &mut feet {
        for (pole, h) in f.pole.iter_mut().zip(&base.h) {
            *pole += h;
        }
    }
    if let Some(free) = &base.free {
        follow_turn(&mut feet, free, &base.h, p.turn, hz);
    }
    Ok(Carry {
        hz,
        left,
        before: base.root.clone(),
        r: base.world.clone(),
        pre: base.world,
        root: base.root,
        feet,
        t: base.t,
        h: base.h,
        c,
        u: leave,
        pick,
        offset: off,
        lift: start,
        goal: p.destination + off,
        fast,
        go: base.go,
        mid: base.mid,
        arrive: base.arrive,
        settle: lift_motion(&[], start, load).end,
        stations: vec![],
        offer: vec![],
        press: vec![],
        weight: vec![],
        bob: vec![],
        adjacent: vec![],
        spin: vec![],
        item: vec![],
        item_rotation: vec![],
        p,
    })
}
