//! Carry one or more parcels on a shared gait. Plan world-space contacts
//! first, then resolve hands, applying any change only from its request time.
use super::{
    action::{combine_rot, soften},
    feet::bend_chain,
    field,
    reach::{self, joint_offset},
    signal::gradient,
    skill_grip::{self, wrist, Shape},
    skill_object as object,
    skill_pass::{self as pass, along, schedule_goal, Body, Find, Goal},
    skill_pick as pick,
    skills::Response,
    state::Col,
    vectors::*,
};
use crate::rig::IDENTITY;
use crate::{
    format::AjianError,
    linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::f64::consts::PI;

mod arm;
mod delivery;
mod load;
mod plan;
mod support;

#[derive(Clone, Deserialize)]
pub(super) struct Parcel {
    pub start: Vec3,
    pub finish: Option<Vec3>,
    pub kind: String,
    pub radius: f64,
    pub size: f64,
    pub notice: f64,
    pub cancel: f64,
    pub name: String,
}
impl Parcel {
    pub(super) fn vessel(&self) -> bool {
        matches!(self.kind.as_str(), "cup" | "bottle")
    }
    fn size_m(&self) -> f64 {
        if !self.vessel() {
            self.radius * 2.
        } else if self.size != 0. {
            self.size
        } else if self.kind == "bottle" {
            0.175
        } else {
            0.107
        }
    }
}

#[derive(Deserialize)]
struct Change {
    index: usize,
    at: f64,
    finish: Option<Vec3>,
}

pub(super) struct Trip {
    pub idx: usize,
    pub item: Parcel,
    pub incoming: Goal,
    pub outgoing: Option<Goal>,
    pub got: bool,
    pub placed: bool,
    pub s: f64,
    pub shape: Vec<Shape>,
    actual: Vec<Vec3>,
    vertical: Vec<Vec3>,
}

struct Journey {
    body: Body,
    trips: Vec<Trip>,
    carry: Vec<Shape>,
}

fn usable(g: &Goal) -> bool {
    !g.outer && !g.late
}
/// The arm flows through the contact instead of stopping at a point.
fn is_flowing(cfg: &Value) -> bool {
    cfg.get("ease_out").is_some()
}
/// As above, with a deeper lean for low items taken at a run.
fn is_along(cfg: &Value) -> bool {
    cfg.get("late_reach").is_some()
}
fn shoulder(a: &Body, i: usize, s: f64) -> Vec3 {
    add(a.root[i], joint_offset(&a.r[i], wrist(s) - 2))
}
fn squared(x: f64) -> f64 {
    x * x
}
fn closest(n: usize, cost: impl Fn(usize) -> f64) -> usize {
    (0..n)
        .map(|i| (i, cost(i)))
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .map_or(0, |x| x.0)
}

pub(super) fn later(a: &Body, g: &mut Goal, i: usize) {
    let i = i.clamp(g.i, a.t.len() - 1);
    if i != g.i {
        plan::retime(a, g, i);
        schedule_goal(a, g)
    }
}

/// Express shallow turns as continuous heading and speed keys on a walk.
fn narrow(cfg: &Value) -> Value {
    let angle = field(cfg, "angle", 0.);
    let mut p = cfg.clone();
    if angle != 0. && angle.abs() < 9. {
        let t = field(cfg, "turn_at", 2.91);
        let w = field(cfg, "duration", 1.287);
        let speed = field(cfg, "speed", 1.34);
        let pace = |key| {
            let x = field(cfg, key, 0.);
            if x == 0. {
                speed
            } else {
                x
            }
        };
        p["angle"] = json!(0.);
        p["angles"] = json!([
            [t - 0.5 * w, 0.],
            [t - 0.31 * w, 0.106 * angle],
            [t, 0.5 * angle],
            [t + 0.31 * w, 0.894 * angle],
            [t + 0.5 * w, angle]
        ]);
        p["speeds"] = json!([
            [(t - 0.70 * w).max(0.), speed],
            [t - 0.048 * w, pace("apex")],
            [
                (t + 0.65 * w).min(field(cfg, "seconds", 5.793)),
                pace("exit")
            ]
        ]);
    }
    p
}

fn registration(a: &Body, g: &mut Goal, actual: &[Vec3], vessel: bool) -> bool {
    g.touch = g.i;
    if actual.is_empty() || !usable(g) || (g.abort && !g.place) {
        return false;
    }
    let gap = |i| length(sub(actual[i], g.point));
    g.touch = closest(a.t.len(), |i| {
        let phase = (a.t[i] - g.t).abs();
        if phase > 0.132 {
            f64::INFINITY
        } else {
            gap(i) + phase * 0.077
        }
    });
    let threshold = if vessel {
        0.091 + 0.041 * g.run + 0.021 * g.depth
    } else {
        0.129 + 0.062 * g.run + 0.033 * g.depth
    };
    gap(g.touch) <= threshold
}

fn hands(j: &mut Journey) {
    let a = &j.body;
    for f in &mut j.trips {
        if !f.shape.is_empty() {
            f.actual = skill_grip::holding_point(&a.r, &a.root, f.s, &f.shape);
            f.vertical =
                a.r.iter()
                    .zip(&f.shape)
                    .map(|(r, v)| mv(&r[wrist(f.s)], v.axis))
                    .collect();
        }
        let vessel = f.item.vessel();
        f.got = registration(a, &mut f.incoming, &f.actual, vessel);
        f.placed = f
            .outgoing
            .as_mut()
            .is_some_and(|g| registration(a, g, &f.actual, vessel))
            && f.got;
    }
}

/// A missed pickup invalidates its placement. A missed placement only
/// invalidates that target and the parcel stays in the hand.
fn resolve(base: &Body, cfg: &Value, jobs: &[(usize, Parcel)]) -> Result<Journey, AjianError> {
    let mut denied = Vec::new();
    for _ in 0..=2 * jobs.len() {
        let mut j = plan::guide_body(base, cfg, jobs, &denied);
        for f in &mut j.trips {
            arm::reach_for(&mut j.body, f, cfg)
        }
        if base.occupied != "none" {
            let s = if base.occupied == "right" { 1. } else { -1. };
            j.carry = arm::occupied(&mut j.body, s, cfg);
        }
        hands(&mut j);
        let failed = j.trips.iter().find_map(|f| {
            if !usable(&f.incoming) || f.incoming.abort {
                return None;
            }
            if !f.got {
                return Some((f.idx, false));
            }
            (f.outgoing.as_ref().is_some_and(usable) && !f.placed).then_some((f.idx, true))
        });
        let Some(key) = failed else { return Ok(j) };
        if denied.contains(&key) {
            return Err(AjianError::Arithmetic(
                "Unresolved conflicting parcel requests",
            ));
        }
        denied.push(key);
    }
    Err(AjianError::Arithmetic("Too many conflicting requests"))
}

fn journey(base: &Body, cfg: &Value, parcels: &[Parcel]) -> Result<Journey, AjianError> {
    let mut jobs = Vec::new();
    let mut future = Vec::new();
    let end = base.t[base.t.len() - 1];
    for (k, v) in parcels.iter().enumerate() {
        if v.notice < 0. {
            let mut item = v.clone();
            item.cancel = -1.;
            jobs.push((k, item))
        } else if v.notice < end {
            future.push((v.notice, false, k))
        }
        if v.cancel >= 0. && v.cancel < end {
            future.push((v.cancel, true, k))
        }
    }
    future.sort_by(|a, b| a.partial_cmp(b).expect("finite preset timestamps"));
    let mut current = resolve(base, cfg, &jobs)?;
    for batch in future.chunk_by(|a, b| a.0 == b.0) {
        let at = batch[0].0;
        let mut changed = false;
        for &(_, cancel, k) in batch {
            let mut item = parcels[k].clone();
            if cancel {
                if current
                    .trips
                    .iter()
                    .any(|f| f.idx == k && f.got && base.t[f.incoming.touch] <= at)
                {
                    continue;
                }
            } else {
                item.cancel = -1.
            }
            if let Some((_, v)) = jobs.iter_mut().find(|(idx, _)| *idx == k) {
                *v = item
            } else {
                jobs.push((k, item))
            }
            changed = true;
        }
        if changed {
            let mut next = resolve(base, cfg, &jobs)?;
            let fade = next
                .trips
                .iter()
                .filter(|f| f.item.notice == at && usable(&f.incoming))
                .map(|f| f.incoming.t - at)
                .reduce(f64::min)
                .map_or(0.233, |d| (d * 0.93).clamp(0.216, 0.294));
            support::transition(&current, &mut next, at, fade);
            if is_along(cfg) {
                along::recover_later(&mut next.body, &next.trips, at, cfg);
                hands(&mut next);
            } else if is_flowing(cfg) {
                along::release(&mut next.body, &next.trips, at, cfg);
                hands(&mut next);
            }
            current = next;
        }
    }
    Ok(current)
}

fn visible(j: &Journey, f: &Trip, at: f64) -> (bool, bool) {
    (
        f.got && j.body.t[f.incoming.touch] <= at,
        f.placed && f.outgoing.as_ref().is_some_and(|g| j.body.t[g.touch] <= at),
    )
}
fn same_past(old: &Journey, new: &Journey, at: f64) -> bool {
    old.trips.len() == new.trips.len()
        && old.trips.iter().all(|f| {
            new.trips
                .iter()
                .any(|g| f.idx == g.idx && visible(old, f, at) == visible(new, g, at))
        })
}

fn towards(old: &Journey, new: &mut Journey, order: &Change) -> Result<&'static str, &'static str> {
    let f = old
        .trips
        .iter()
        .find(|f| f.idx == order.index)
        .ok_or("物品尚未在手")?;
    let g = new
        .trips
        .iter()
        .find(|g| g.idx == order.index)
        .ok_or("保留原计划")?;
    let at = order.at;
    let old_end = f
        .outgoing
        .as_ref()
        .filter(|_| f.placed)
        .map(|d| old.body.t[d.touch]);
    if old_end.is_some_and(|u| u <= at) {
        return Err("已经放下");
    }
    if !f.got || old.body.t[f.incoming.touch] > at - 0.058 {
        return Err("物品尚未在手");
    }
    if old_end.is_some_and(|u| u - at < 0.115) {
        return Err("即将放下");
    }
    if !g.got || !same_past(old, new, at) {
        return Err("保留原计划");
    }
    let mut width = 0.349;
    if let Some(d) = f.outgoing.as_ref().filter(|_| f.placed) {
        width += 0.051 * ease(d.depth, 0.15, 0.8)
    }
    if order.finish.is_some() {
        let d = g
            .outgoing
            .as_ref()
            .filter(|_| g.placed)
            .ok_or("新位置够不到")?;
        let span = new.body.t[d.touch] - at;
        if span < 0.339 {
            return Err("新位置来不及");
        }
        width = width.min(0.887 * span);
    }
    support::transition(old, new, at, width);
    if !same_past(old, new, at) {
        return Err("保持原动作");
    }
    if !new.trips.iter().any(|f| f.idx == order.index && f.got) {
        return Err("保留原计划");
    }
    Ok(if order.finish.is_some() {
        "换一个位置"
    } else {
        "继续拿着"
    })
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let parse = |e: serde_json::Error| AjianError::Message(e.to_string());
    let mut parcels: Vec<Parcel> = serde_json::from_value(cfg["parcels"].clone()).map_err(parse)?;
    let mut orders: Vec<Change> = serde_json::from_value(cfg["changes"].clone()).map_err(parse)?;
    orders.sort_by(|x, y| x.at.total_cmp(&y.at));
    let (base, reference) = Body::new(&narrow(cfg))?;
    let mut current = journey(&base, cfg, &parcels)?;
    let mut timeline = delivery::events(&current);
    let mut revisions = Vec::new();
    let mut tables = Vec::new();
    for order in orders {
        let mut items = parcels.clone();
        items[order.index].finish = order.finish;
        let mut next = journey(&base, cfg, &items)?;
        let result = towards(&current, &mut next, &order);
        let message = match result {
            Ok(message) => {
                std::mem::swap(&mut next, &mut current);
                parcels = items;
                timeline.retain(|(_, t)| *t <= order.at);
                timeline.extend(
                    delivery::events(&current)
                        .into_iter()
                        .filter(|(_, t)| *t > order.at),
                );
                message
            }
            Err(message) => message,
        };
        for f in next.trips {
            if let Some(d) = f.outgoing {
                tables.push((d, f.item.finish.expect("placement mark")[2]));
            }
        }
        revisions.push((message.to_owned(), delivery::stamp(order.at)));
    }
    timeline.extend(revisions);
    timeline.sort_by(|x, y| x.1.total_cmp(&y.1));
    let props = delivery::scene(&current, tables, is_flowing(cfg));
    let rows = pass::finalize(&current.body, &reference)?;
    Ok(Response {
        rows,
        props,
        events: json!(timeline),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preset(key: &str) -> Response {
        let cfg = &crate::presets::move_preset(key).unwrap()["params"];
        solve(cfg).unwrap()
    }

    #[test]
    fn a_cancelled_reach_leaves_its_cup_on_the_table() {
        let clip = preset("gather/ErrandReconsider");
        assert_eq!(clip.rows.len(), 370);
        assert_eq!(clip.events[2], json!(["取消", 1.651]));
        assert_eq!(clip.events[3], json!(["视线转向", 1.651]));
        assert_eq!(clip.events[6], json!(["左手拿起", 2.35]));
        let cup = clip.props["茶杯1"]["xyz_xyzw"].as_array().unwrap();
        let orange = clip.props["橙子2"]["xyz_xyzw"].as_array().unwrap();
        assert_eq!(cup.len(), clip.rows.len());
        assert!(cup.iter().all(|p| p == &cup[0]));
        assert_ne!(orange.first(), orange.last());
    }

    #[test]
    fn a_late_cancellation_cannot_undo_a_pickup() {
        let clip = preset("gather/ErrandCommit");
        assert_eq!(
            clip.events,
            json!([
                ["视线转向", 1.09052],
                ["伸手", 1.47352],
                ["左手拿起", 2.01667]
            ])
        );
        let bottle = clip.props["水瓶1"]["xyz_xyzw"].as_array().unwrap();
        assert_eq!(bottle.len(), clip.rows.len());
        assert_ne!(bottle.first(), bottle.last());
    }
}
