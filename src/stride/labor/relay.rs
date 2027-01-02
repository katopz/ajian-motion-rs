//! Wipe a tray, then change hands: the free hand takes one handle before the
//! other hand lets go of its own and picks up the cloth.
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, tr, Vec3};
use crate::stride::{
    reach::joint_offset,
    refuse,
    signal::{sample, sample3},
    skill_gaze::Look,
    skill_grip::wrist,
    skill_object::place_parts,
    skill_tool::{
        ahead3,
        bench::Drive,
        counter::*,
        cues,
        grip::{reach_grip, take_grip, Request},
        respond,
        stance::{plant, Plan},
        support::body_response,
        within, Side,
    },
    skills::Response,
    state::Col,
    vectors::*,
};
use serde::Deserialize;
use serde_json::Value;
use std::f64::consts::PI;

#[derive(Deserialize)]
struct Handover {
    /// After how many rounds the hands change.
    change: usize,
    #[serde(rename = "handover")]
    seconds: f64,
    lift: f64,
    /// How much the two grips overlap.
    #[serde(default)]
    relay: f64,
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let bad = |e: serde_json::Error| AjianError::Message(e.to_string());
    let o = Handover::deserialize(cfg).map_err(bad)?;
    let p = Fixture::deserialize(cfg).map_err(bad)?;
    if !within(o.relay, 0., 1.) {
        return refuse("relay ranges from 0 to 1");
    }
    p.check()?;
    let between = p.kind == Kind::Wipe && o.change > 0 && o.change < p.rounds;
    if !(between && within(o.seconds, 0.82, 1.85) && within(o.lift, 0.035, 0.119)) {
        return refuse("The handoff must be between wiping strokes");
    }
    let (secure, release) = (0.45 + 0.038 * o.relay, 0.544 - 0.032 * o.relay);
    // One station per working hand, the left one first.
    let tables = [Side::Left, Side::Right].map(|active| {
        let a = station(Fixture {
            active,
            ..p.clone()
        });
        let m = place(&a);
        (a, m)
    });
    let starts = usize::from(p.active == Side::Right);
    let side = [-1., 1.];
    let (st, hz) = (side[starts], p.hz);
    let a = &tables[starts].0;
    let before = &a.clock.t;
    let cut = a.clock.at[2 * o.change];
    let extra = (o.seconds * hz / p.tempo).round_ties_even();
    let seconds = extra / hz;
    let n = before.len() + extra as usize;
    let t: Col = (0..n).map(|i| i as f64 / hz).collect();
    let u: Col = t.iter().map(|t| (t - cut) / seconds).collect();
    // The cloth stops on the tray while the body and the gaze go on.
    let old: Col = t
        .iter()
        .map(|&t| if t < cut { t } else { cut.max(t - seconds) })
        .collect();
    let col = |v: &[f64]| sample(before, v, &old);
    let track = |v: &[Vec3]| sample3(before, v, &old);
    let drive = Drive {
        press: col(&a.drive.press),
        stern: col(&a.drive.stern),
        dynamics: col(&a.drive.dynamics),
        step: col(&a.drive.step),
    };
    let heel: Col = col(&a.heel).iter().map(|v| v * 0.64).collect();
    let seed = p.seed as f64;
    let breath: Col = t
        .iter()
        .map(|t| 0.66 * (t * 3.46 + seed * 0.033).sin() + 0.34 * (t * 2.54 - seed * 0.17).cos())
        .collect();
    let stance = plant(
        &a.clock,
        &t,
        &Plan {
            sign: -st,
            width: p.width,
            stagger: 0.099,
            heel: &heel,
            step: 0,
            around: None,
            turn: 0.,
            distance: 0.,
            outward: 0.139,
        },
    );
    let (pos, rot) = (p.place(), p.rotation());
    let cloth = |k: usize| match &tables[k].1.tool {
        Tool::Cloth(c) => (track(&c.center), col(&c.yaw)),
        Tool::Spoon(_) => unreachable!("both stations wipe"),
    };
    let ((c0, y0), (c1, y1)) = (cloth(starts), cloth(1 - starts));
    let dock = add(pos, mv(&rot, [0., p.height + 0.046, -0.065]));
    let mut moved = Cloth {
        center: vec![],
        yaw: vec![],
    };
    let (mut finger, mut goal, mut watch) = (vec![], vec![], vec![]);
    for i in 0..n {
        let rest = smoother(t[i], cut - 0.437 / p.tempo, cut - 0.027).min(smoother(
            t[i],
            cut + seconds + 0.431 / p.tempo,
            cut + seconds + 0.015,
        ));
        let (c, y) = if u[i] < 0.5 {
            (c0[i], y0[i])
        } else {
            (c1[i], y1[i])
        };
        let (c, y) = (mix3(c, dock, rest), mix(y, p.orientation * RAD, rest));
        let f = mv(&ry(y), EZ);
        let aside = st * 0.142 * (PI * (u[i] * 2.).clamp(0., 1.)).sin();
        watch.push(add(add(c, scale(f, 0.073)), mv(&rot, [aside, 0., 0.])));
        goal.push(wipe_contact(c, f));
        finger.push(f);
        moved.center.push(c);
        moved.yaw.push(y);
    }
    // 1 while a hand holds its handle.
    let hold = [0, 1].map(|k| -> Col {
        u.iter()
            .map(|&u| {
                if k == starts {
                    smoother(u, 0.022, secure)
                } else {
                    1. - smoother(u, release, 0.976)
                }
            })
            .collect()
    });
    let anchors = [0, 1].map(|k| {
        let r = &tables[1 - k].1.anchor;
        Request {
            center: track(&r.center),
            axis: track(&r.axis),
            inward: track(&r.inward),
            guide: track(&r.guide),
            ..*r
        }
    });
    let signals = [0, 1].map(|k| -> Vec<Vec3> {
        let held = track(&tables[1 - k].1.anchor_signal);
        (0..n)
            .map(|i| {
                let w = hold[k][i];
                let busy = add(sub(goal[i], scale(finger[i], 0.043)), scale(EY, 0.068));
                let up = (w * PI).sin() * o.lift;
                add(mix3(busy, held[i], w), scale(EY, up))
            })
            .collect()
    });
    let (h, feet) = (&stance.h, &stance.feet);
    let policy = body_response(&signals, feet, h, hz, p.mode);
    let sign: Col = u
        .iter()
        .map(|&u| st * (1. - 2. * smoother(u, -0.16, 1.088)))
        .collect();
    let flow = Flow {
        hz,
        sign: &sign,
        gate: &col(&a.gate),
        drive: &drive,
        breath: &breath,
        goal: &goal,
    };
    let mut body = follow(&p, &flow, &policy);
    for i in 0..n {
        let u = u[i].clamp(0., 1.);
        let free = (PI * u).sin().powi(2);
        body.pitch[i] -= 0.095 * free;
        body.nominal[i][0] -= 0.025 * st * (2. * PI * u).sin() * free;
        body.nominal[i][1] += 0.012 * free;
    }
    for _ in 0..5 {
        let (root, r) = body.pose(h, feet, &drive, hz);
        let [left, right] = [0, 1].map(|k| -> Vec<Vec3> {
            let held = reach_grip(side[k], &root, &r, &anchors[k], hz).excess;
            let guide = vec![mv(&rot, [side[k] * 0.79, -0.38, -0.837]); n];
            let busy = reach_flat(side[k], &root, &r, &signals[k], &guide);
            (0..n).map(|i| mix3(busy[i], held[i], hold[k][i])).collect()
        });
        body.give(&left, &right, 0.76, hz);
    }
    let (root, mut r) = body.pose(h, feet, &drive, hz);
    look_at_work(
        &mut r,
        &root,
        h,
        &Look {
            t: &t,
            hz,
            seed,
            aim: &ahead3(&watch, hz, 0.13, 0.151),
            weight: &vec![0.831; n],
            prior: &vec![0.; n],
            span: 0.918,
            limit_down: 1.302,
        },
    );
    for k in 0..2 {
        let (s, j) = (side[k], wrist(side[k]));
        let mut held = r.clone();
        take_grip(s, &root, &mut held, &anchors[k], hz);
        let mut busy = r.clone();
        let guide: Vec<Vec3> = drive
            .press
            .iter()
            .map(|g| mv(&rot, [s * (0.73 + 0.152 * g), -0.372, -0.836]))
            .collect();
        wipe_hand(s, &root, &mut busy, &goal, &finger, &guide, hz);
        // Both solutions share the trunk. Interpolate inside the chain from
        // shoulder to fingers, then arc the open palm upwards.
        for (i, row) in r.iter_mut().enumerate() {
            let hold = hold[k][i];
            for jj in j - 2..j + 16 {
                let parent = body_parent(jj);
                let local = |x: &World| mul_mat(&tr(&x[i][parent]), &x[i][jj]);
                let turn = blend(&local(&busy), &local(&held), hold);
                row[jj] = mul_mat(&row[parent], &turn);
            }
            let shoulder = add(root[i], joint_offset(row, j - 2));
            let hand = add(root[i], joint_offset(row, j));
            let arc = scale([0.021 * s, o.lift, -0.014], (PI * hold).sin());
            let corr = align(sub(hand, shoulder), sub(add(hand, arc), shoulder));
            for m in &mut row[j - 2..j + 16] {
                *m = mul_mat(&corr, m);
            }
        }
    }
    let mut scene = geometry(&p, &t, anchors[1 - starts].center[0], &Tool::Cloth(moved));
    let second = cross_handle([0.; 3], -0.072).to_vec();
    let point = anchors[starts].center[0];
    scene.blocks.extend(place_parts(point, rot, second));
    let hands = ["左手", "右手"];
    let (one, other) = (hands[starts], hands[1 - starts]);
    let events = [
        (format!("{one}擦拭"), a.clock.at[0]),
        ("布巾停在盘中".to_owned(), cut),
        (format!("{one}扶好托盘"), cut + seconds * secure),
        (format!("{other}松开把手"), cut + seconds * release),
        (format!("{other}接手擦拭"), cut + seconds * 0.976),
        ("收力".to_owned(), t[n - 1] - 0.12),
    ];
    Ok(respond(&root, &r, hz, cues(events), scene))
}

fn body_parent(j: usize) -> usize {
    body().par[j] as usize
}
