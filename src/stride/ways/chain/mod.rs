//! Several obstacles in one run. Every action is generated on its own, on
//! both lead sides, then cut and joined where the steps agree.
mod actors;
mod align;
mod deck;
mod join;
mod line;
mod overstep;
mod reach;
mod rhythm;
mod stance;
mod tape;
mod track;

use super::super::{refuse, signal::interp, skills::Response};
use crate::format::AjianError;
use actors::{kind, Shared};
use line::Course;
use serde_json::{json, Value};
use track::{arc, Track};

/// The request: the parts and the distance to run between them.
struct Line {
    parts: Vec<Value>,
    spacing: Vec<f64>,
    shared: Shared,
    width: f64,
}

impl Line {
    fn parse(cfg: &Value) -> Result<Self, AjianError> {
        let number = |key: &str, default: f64| match &cfg[key] {
            Value::Null => Ok(default),
            v => v
                .as_f64()
                .ok_or_else(|| AjianError::Message(format!("expected a number in {key}"))),
        };
        let strategy = cfg["strategy"].as_str().unwrap_or("coupled");
        if strategy != "coupled" {
            return refuse(format!("the joining strategy {strategy} is not ported"));
        }
        let parts = cfg["parts"].as_array().cloned().unwrap_or_default();
        let spacing: Vec<f64> = cfg["spacing"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        if !(2..=20).contains(&parts.len()) || spacing.len() != parts.len() - 1 {
            return refuse("supply one fewer spacing than tasks");
        }
        let (width, hz) = (number("width", 3.61)?, number("hz", 60.)?);
        if !(2.41..=6.82).contains(&width) || !(30. ..=120.).contains(&hz) {
            return refuse("width or sampling rate");
        }
        let pace = number("pace", 1.)?;
        if !(0.79..=1.19).contains(&pace) {
            return refuse("pace outside range");
        }
        if spacing.iter().any(|d| !(1.27..=24.13).contains(d)) {
            return refuse("runway too short or too long");
        }
        let seed = match &cfg["seed"] {
            Value::Null => Some(612789),
            v => v.as_u64(),
        };
        let Some(seed) = seed.filter(|_| hz.fract() == 0.) else {
            return refuse("expected a nonnegative seed and an integer sampling rate");
        };
        for p in &parts {
            kind(p)?;
            let long = |key: &str| p[key].as_f64().is_some_and(|v| v > 18.);
            if long("before") || long("after") {
                return refuse("running handles too long");
            }
        }
        Ok(Self {
            parts,
            spacing,
            shared: Shared { seed, hz, pace },
            width,
        })
    }

    /// Run far enough on both sides of a gap to offer several cuts that keep
    /// the support.
    fn reserve(&mut self) -> Result<(), AjianError> {
        for (i, gap) in self.spacing.iter().enumerate() {
            let speed = |p: &Value, keys: &[&str], default: f64| {
                let named = keys
                    .iter()
                    .filter_map(|k| p[*k].as_f64())
                    .find(|v| *v != 0.);
                (named.unwrap_or(default) * self.shared.pace).max(0.4)
            };
            let va = speed(&self.parts[i], &["exit_speed", "speed"], 3.68);
            let vb = speed(&self.parts[i + 1], &["speed"], 3.64);
            let budget = (gap + 0.59) / (va + vb);
            let strides = |spare: f64, least: f64| {
                json!(((budget + spare) * 3.42)
                    .round_ties_even()
                    .clamp(least, 16.))
            };
            let after = match kind(&self.parts[i])? {
                "Treads" => strides(1.12, 10.),
                _ => json!((budget + 0.957).clamp(2.416, 9.42)),
            };
            let (key, before) = match kind(&self.parts[i + 1])? {
                "Shelter" => ("run_in", json!((budget + 1.05).clamp(2.48, 9.68))),
                "Treads" => ("before", strides(0.98, 9.)),
                _ => ("before", json!((budget + 0.916).clamp(2.267, 9.53))),
            };
            for (part, key, value) in [(i, "after", after), (i + 1, key, before)] {
                if self.parts[part][key].is_null() {
                    self.parts[part][key] = value;
                }
            }
        }
        Ok(())
    }

    fn tracks(&self) -> Result<Vec<Vec<Track>>, AjianError> {
        let last = self.parts.len() - 1;
        self.parts
            .iter()
            .enumerate()
            .map(|(k, p)| actors::tracks(p, k, k == last, &self.shared))
            .collect()
    }
}

/// Refuse a distance that the strides could not reach.
fn check_distance(a: &Course, root: &[crate::linalg::Vec3]) -> Result<(), AjianError> {
    let path = arc(root, a.hz);
    for (k, seam) in a.seams.iter().enumerate() {
        let (on, off) = a.run(k);
        let actual = interp(off, &a.t, &path) - interp(on, &a.t, &path);
        if (actual - seam.goal).abs() > (0.0167 * seam.goal).max(0.058) {
            return refuse(format!(
                "section {}: {:.2} m would disturb the stride (safest available {actual:.2} m). Change the distance or unlock the lead side.",
                k + 1,
                seam.goal
            ));
        }
    }
    Ok(())
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let mut line = Line::parse(cfg)?;
    line.reserve()?;
    let mut sets = line.tracks()?;
    let (sides, cuts) = join::decide(&sets, &line.spacing)?;
    let chosen = sets
        .iter_mut()
        .zip(sides)
        .map(|(set, side)| set.swap_remove(side))
        .collect();
    let (raw, mut course) = line::compose(chosen, &cuts)?;
    let (mut rows, fits) = reach::regulate(&raw, &mut course)?;
    reach::relax(&raw, &mut rows, &course);
    let rows = rhythm::retime(rows, &mut course, &fits)?;
    let rows = stance::settle(&rows, &course)?;
    check_distance(&course, &tape::roots(&rows))?;
    let rows = overstep::clear(&rows, &course);
    Ok(Response {
        props: deck::roof(&rows, &course, line.width),
        events: json!(course.events),
        rows,
    })
}
