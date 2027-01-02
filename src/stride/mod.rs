//! `movement/stride`: offline locomotion for the public skeleton (upstream
//! 6.4.0). `generate` is one continuous passage at one pace, `route` a sequence
//! of speeds with starts, stops and turns. Both run on one stride clock.
//!
//! Output is rounded to six decimals, so unlike the older lanes this one does
//! not copy how numpy's kernels round: errors stay near 1e-13.

mod arms;
mod balance;
mod banking;
mod changes;
mod course;
#[cfg(feature = "skills-daily")]
mod daily;
mod events;
mod feet;
#[cfg(feature = "skills-freight")]
mod freight;
#[cfg(any(feature = "skills-daily", feature = "skills-solo"))]
mod gift;
mod inference;
mod kernels;
#[cfg(feature = "skills-labor")]
mod labor;
#[cfg(feature = "skills-obstacle")]
mod obstacle;
mod phase;
mod pose;
mod running;
#[cfg(feature = "skills-seating")]
mod seating;
mod signal;
#[cfg(feature = "skills-air")]
mod skill_air;
#[cfg(any(
    feature = "skills-ways",
    feature = "skills-freight",
    feature = "skills-solo"
))]
mod skill_cut;
#[cfg(feature = "skills-interaction")]
mod skill_door;
#[cfg(feature = "skills-interaction")]
mod skill_drawer;
#[cfg(feature = "skills-move")]
mod skill_exit;
#[cfg(feature = "skills-interaction")]
mod skill_force;
#[cfg(feature = "skills-interaction")]
mod skill_gaze;
#[cfg(feature = "skills-move")]
mod skill_hike;
#[cfg(feature = "skills-air")]
mod skill_ladder;
#[cfg(feature = "skills-traversal")]
mod skill_landing;
#[cfg(any(feature = "skills-labor", feature = "skills-freight"))]
// Freight alone does not use all of it.
#[cfg_attr(not(feature = "skills-labor"), allow(dead_code))]
mod skill_load;
#[cfg(feature = "skills-move")]
mod skill_route;
// Other groups call parts of it; only the seating group uses all.
#[cfg(any(
    feature = "skills-seating",
    feature = "skills-daily",
    feature = "skills-solo"
))]
#[cfg_attr(not(feature = "skills-seating"), allow(dead_code))]
mod skill_seat;
#[cfg(feature = "skills-move")]
mod skill_stairs;
#[cfg(feature = "skills-move")]
mod skill_station;
#[cfg(feature = "skills-yard")]
mod skill_tool;
#[cfg(feature = "skills-move")]
mod skill_walk;
#[cfg(feature = "skills-move")]
mod skills;
#[cfg(feature = "skills-solo")]
mod solo;
#[cfg(feature = "skills-sports")]
mod sports;
#[cfg(feature = "skills-terrain")]
mod terrain;
#[cfg(feature = "skills-ways")]
mod ways;
#[cfg(feature = "skills-move")]
pub(crate) use skills::render_move;
#[cfg(feature = "skills-move")]
pub use skills::{generate_move, MoveClip};
#[cfg(feature = "skills-move")]
fn field(cfg: &serde_json::Value, key: &str, default: f64) -> f64 {
    cfg.get(key)
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(default)
}

#[cfg(any(
    feature = "skills-ways",
    feature = "skills-freight",
    feature = "skills-solo"
))]
#[cfg_attr(not(feature = "skills-ways"), allow(dead_code))]
mod sole_field;
mod sprint;
mod stand;
mod state;
mod steering;
mod variation;
mod vectors;
mod weights;

use crate::format::AjianError;
use crate::linalg::np_round;
use crate::motion::Motion;
use serde_json::{json, Map, Value};
use state::{Course, Gait, GaitKind};

fn refuse<T>(text: impl Into<String>) -> Result<T, AjianError> {
    Err(AjianError::Message(text.into()))
}

fn bounded(v: f64, lo: f64, hi: f64, label: &str) -> Result<f64, AjianError> {
    if (lo..=hi).contains(&v) {
        return Ok(v);
    }
    refuse(format!("{label} must be a number between {lo} and {hi}"))
}

/// `bounded` over JSON: a boolean or a numeric string is not a number.
fn number(v: &Value, lo: f64, hi: f64, label: &str) -> Result<f64, AjianError> {
    bounded(v.as_f64().unwrap_or(f64::NAN), lo, hi, label)
}

fn seed_value(v: Option<i128>) -> Result<u64, AjianError> {
    match v {
        Some(v @ 0..=0xffff_ffff) => Ok(v as u64),
        _ => refuse("Seed must be an integer between 0 and 4294967295"),
    }
}

fn clip(
    rows: &[Vec<f64>],
    duration: f64,
    controller: &str,
    recipe: Value,
) -> Result<Value, AjianError> {
    let frames = (duration * 60.0).round_ties_even() as usize + 1;
    if rows.len() != frames || rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(AjianError::Arithmetic("Invalid locomotion output"));
    }
    let mut stride = Map::new();
    stride.insert("version".into(), json!(1));
    if let Value::Object(recipe) = recipe {
        stride.extend(recipe);
    }
    // `+ 0.0` drops the sign of a rounded-away negative, as upstream does.
    let poses: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|v| np_round(*v, 6) + 0.0).collect())
        .collect();
    Ok(json!({ "duration": duration, "poses": poses, "controller": controller, "stride": stride }))
}

/// How much of the body to solve.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Detail {
    Full,
    /// Digits stay in the rest pose. Everything above the wrist is `Full`'s.
    Body,
}

/// The gait, its speed range and its default speed.
fn paces(kind: &str) -> Result<(GaitKind, f64, f64, f64), AjianError> {
    Ok(match kind {
        "walk" => (GaitKind::Walk, 0.85, 1.48, 1.18),
        "run" => (GaitKind::Run, 1.92, 4.05, 3.42),
        "sprint" => (GaitKind::Sprint, 4.1, 6.2, 5.48),
        _ => return refuse("Use walk, run or sprint"),
    })
}

/// The settings behind `generate`, and the turn they make in degrees.
fn steady(
    kind: &str,
    speed: Option<f64>,
    seconds: Option<f64>,
    turn: f64,
    seed: i128,
) -> Result<(Gait, f64), AjianError> {
    let (gait, lo, hi, pace) = paces(kind)?;
    let t = bounded(
        seconds.unwrap_or(if gait == GaitKind::Sprint { 5.4 } else { 4.0 }),
        1.5,
        9.0,
        "Seconds",
    )?;
    let v = bounded(speed.unwrap_or(pace), lo, hi, "Speed (m/s)")?;
    let angle = bounded(turn, -180.0, 180.0, "Turn in degrees")?;
    // The requested sprint pace is the cruising speed after the initial drive.
    let speeds = match gait {
        GaitKind::Sprint => vec![
            [0.0, (v * 0.75).min(3.58)],
            [(t * 0.39).min(1.15), v],
            [t, v],
        ],
        _ => vec![],
    };
    let angles = if angle == 0.0 {
        vec![]
    } else {
        // Part of the approach prepares the turn, and the torso leaves it early.
        // A short clip needs more of its time for a wide bend.
        let bend = angle.to_radians().abs() * 1.61 * (1.0f64 / 2.8).max(v / 8.75) / t;
        let lead = ((1.0 - bend) * 0.5).clamp(0.035, 0.22);
        vec![
            [0.0, 0.0],
            [lead * t, 0.0],
            [(1.0 - lead) * t, angle],
            [t, angle],
        ]
    };
    let seed = seed_value(Some(seed))?;
    let spec = Gait {
        seconds: t,
        speed: v,
        gait,
        seed,
        speeds,
        angles,
        ..Gait::default()
    };
    Ok((spec, angle))
}

/// A walk, run or accelerating sprint. A positive `turn` goes right, degrees.
pub fn generate(
    kind: &str,
    speed: Option<f64>,
    seconds: Option<f64>,
    turn: f64,
    seed: i128,
) -> Result<Value, AjianError> {
    let (spec, angle) = steady(kind, speed, seconds, turn, seed)?;
    let (t, v, seed) = (spec.seconds, spec.speed, spec.seed);
    let rows = pose::render(phase::timeline(spec)?).rows();
    let controller = if kind == "run" {
        "coordinated-run"
    } else {
        kind
    };
    let recipe = json!({ "kind": kind, "speed": v, "seconds": t, "turn": angle, "seed": seed });
    clip(&rows, t, controller, recipe)
}

fn passage(spec: Gait, detail: Detail) -> Result<Motion, AjianError> {
    let mut a = phase::timeline(spec)?;
    a.detail = detail;
    pose::render(a).motion()
}

/// `generate` as numbers: the same solve without the JSON and its rounding.
pub fn motion(
    kind: &str,
    speed: Option<f64>,
    seconds: Option<f64>,
    turn: f64,
    seed: i128,
    detail: Detail,
) -> Result<Motion, AjianError> {
    let (spec, _) = steady(kind, speed, seconds, turn, seed)?;
    passage(spec, detail)
}

/// One seamless stride at a constant speed: the last frame is the first one,
/// moved ahead by the distance travelled. Upstream has no such mode. The noise
/// is off, and the cadence is nudged (by 2 % at most) to a whole, even number
/// of 60 Hz frames, so that a 30 fps bake also hits the seam.
pub fn cycle(kind: &str, speed: Option<f64>, detail: Detail) -> Result<Motion, AjianError> {
    let (gait, lo, hi, pace) = paces(kind)?;
    let speed = bounded(speed.unwrap_or(pace), lo, hi, "Speed (m/s)")?;
    let mut spec = Gait {
        speed,
        gait,
        life: 0.0,
        // Without noise the filters settle to 3 um and 1e-5 (quaternion) in one
        // second; upstream's two would cost another third of the time.
        pad: 1.0,
        ..Gait::default()
    };
    // Steps per minute, two steps to a stride.
    let natural = 7200.0 / phase::cadence(&spec);
    let frames = (natural / 2.0).round() * 2.0;
    spec.tempo = natural / frames;
    spec.seconds = frames / spec.hz;
    passage(spec, detail)
}

fn pairs<'a>(
    src: &'a Value,
    label: &str,
    lo: usize,
    hi: usize,
) -> Result<Vec<[&'a Value; 2]>, AjianError> {
    let Some(list) = src
        .as_array()
        .filter(|list| (lo..=hi).contains(&list.len()))
    else {
        return refuse(format!("{label} expects {lo} to {hi} pairs"));
    };
    let pair = |v: &'a Value| match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => Ok([a, b]),
        _ => refuse(format!("{label} must be a list of pairs")),
    };
    list.iter().map(pair).collect()
}

/// A JSON route: `levels` of `[m/s, seconds after reaching it]`, `turns` of
/// `[path fraction, heading]`, and optional `seed`, `lead`, `sharpness`.
/// `seed` overrides the recipe's.
pub fn route(recipe: &Value, seed: Option<i128>) -> Result<Value, AjianError> {
    let spec = itinerary(recipe, seed)?;
    let rows = course::course(&spec, Detail::Full)?.rows();
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(AjianError::Arithmetic("non-finite pose"));
    }
    let mut echo = recipe.as_object().cloned().unwrap_or_default();
    echo.insert("seed".into(), json!(spec.seed));
    clip(
        &rows,
        (rows.len() - 1) as f64 / 60.0,
        "route",
        json!({ "kind": "route", "route": echo }),
    )
}

/// `route` as numbers.
pub fn route_motion(
    recipe: &Value,
    seed: Option<i128>,
    detail: Detail,
) -> Result<Motion, AjianError> {
    course::course(&itinerary(recipe, seed)?, detail)?.motion()
}

/// A checked recipe's settings.
fn itinerary(recipe: &Value, seed: Option<i128>) -> Result<Gait, AjianError> {
    let Some((recipe, raw)) = recipe.as_object().and_then(|r| Some((r, r.get("levels")?))) else {
        return refuse("A route must be a JSON object with levels");
    };
    let known = ["levels", "turns", "seed", "lead", "sharpness"];
    let mut unknown: Vec<&str> = recipe
        .keys()
        .map(String::as_str)
        .filter(|k| !known.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return refuse(format!("Unknown route setting: {}", unknown.join(", ")));
    }
    let mut levels: Vec<[f64; 2]> = vec![];
    for [v, dt] in pairs(raw, "levels", 2, 16)? {
        let v = number(v, 0.0, 6.2, "Speed in m/s")?;
        if 0.0 < v && v < 0.8 {
            return refuse("Choose 0 for a stop or a speed of at least 0.8 m/s");
        }
        if levels
            .last()
            .is_some_and(|last| (v - last[0]).abs() <= 0.026)
        {
            return refuse("Combine adjacent levels at the same speed");
        }
        levels.push([v, number(dt, 0.0, 24.0, "Hold in seconds")?]);
    }
    let mut turns: Vec<[f64; 2]> = vec![];
    for [fraction, angle] in pairs(recipe.get("turns").unwrap_or(&json!([])), "turns", 0, 24)? {
        let a = number(fraction, 0.0, 1.0, "Route fraction")?;
        let h = number(angle, -720.0, 720.0, "Heading")?;
        if turns.last().is_some_and(|last| last[0] >= a) {
            return refuse("Turn fractions must increase strictly");
        }
        turns.push([a, h]);
    }
    if turns.len() == 1 {
        return refuse("Define at least two headings or omit turns");
    }
    let sharp = number(
        recipe.get("sharpness").unwrap_or(&json!(0.66)),
        0.0,
        1.0,
        "Sharpness",
    )?;
    let left = match recipe.get("lead").unwrap_or(&json!("right")).as_str() {
        Some("left") => true,
        Some("right") => false,
        _ => return refuse("Use left or right for lead"),
    };
    let own = recipe
        .get("seed")
        .map_or(Some(244), |v| v.as_i64().map(i128::from));
    let seed = seed_value(seed.or(own))?;
    let spec = Course::gait(levels, turns, left, seed, sharp);
    let duration = course::schedule(&spec)?.0.seconds;
    if !(1.5..=30.0).contains(&duration) {
        return refuse("Including ramps, the route must last 1.5 to 30 s");
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(recipe: Value, seed: Option<i128>) -> String {
        route(&recipe, seed).expect_err("refused").uncaught_line()
    }

    #[test]
    fn hostile_routes_are_refused_with_upstream_text() {
        let two = json!([[1, 1], [3, 2]]);
        for (recipe, text) in [
            (json!(null), "A route must be a JSON object with levels"),
            (
                json!({"levels": two, "zeta": 1, "b": 2}),
                "Unknown route setting: b, zeta",
            ),
            (
                json!({"levels": [[true, 1], [3, 2]]}),
                "Speed in m/s must be a number between 0 and 6.2",
            ),
            (
                json!({"levels": [[0, 0], [0, 2]]}),
                "Combine adjacent levels at the same speed",
            ),
            (
                json!({"levels": two, "turns": [[0.5, 9]]}),
                "Define at least two headings or omit turns",
            ),
            (
                json!({"levels": two, "seed": 2.0}),
                "Seed must be an integer between 0 and 4294967295",
            ),
            (
                json!({"levels": two, "lead": []}),
                "Use left or right for lead",
            ),
            (
                json!({"levels": [[1, 0], [1.5, 0]]}),
                "Including ramps, the route must last 1.5 to 30 s",
            ),
            (
                json!({"levels": two, "turns": [[0.5, 0], [0.505, 180]]}),
                "Spread this turn over more distance, reduce the angle, or slow down.",
            ),
        ] {
            assert_eq!(said(recipe, None), format!("ValueError: {text}"));
        }
        assert!(said(json!({"levels": two}), Some(-1)).contains("Seed must be"));
    }

    #[test]
    fn a_route_echoes_its_recipe_in_order() {
        let recipe = json!({"lead": "left", "seed": 7, "levels": [[0, 0.3], [3, 1], [0, 0.5]]});
        let clip = route(&recipe, Some(9)).expect("a valid route");
        let echo = json!({"lead": "left", "seed": 9, "levels": [[0, 0.3], [3, 1], [0, 0.5]]});
        assert_eq!(clip["stride"]["route"].to_string(), echo.to_string());
        assert_eq!(clip["poses"][0].as_array().map(Vec::len), Some(207));
    }
}

#[cfg(feature = "skills-actions")]
mod action;
#[cfg(feature = "skills-actions")]
mod reach;
#[cfg(feature = "skills-actions")]
mod skill_cover;
#[cfg(feature = "skills-actions")]
mod skill_low;
#[cfg(feature = "skills-actions")]
mod skill_misstep;
#[cfg(feature = "skills-actions")]
mod skill_recover;

#[cfg(feature = "skills-traversal")]
mod skill_rail;
#[cfg(feature = "skills-traversal")]
mod skill_vault;

#[cfg(feature = "skills-pickup")]
mod skill_corner;
#[cfg(feature = "skills-pickup")]
mod skill_gather;
#[cfg(feature = "skills-pickup")]
mod skill_grip;
#[cfg(feature = "skills-pickup")]
mod skill_object;
#[cfg(feature = "skills-pickup")]
mod skill_pass;
#[cfg(feature = "skills-pickup")]
mod skill_pick;
