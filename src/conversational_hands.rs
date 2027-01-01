//! `movement/conversational_hands.py` — plans hand cues for one speaker.
//!
//! [`plan`] resolves cues into one [`Decision`] each, in time order.
//! [`Decision::sample`] gives blend weights and directions in the speaker's
//! frame (+X right, +Y up, +Z forward). No skeleton is involved.

use crate::fma::Fused;
use crate::format::AjianError;
use crate::linalg::{scalar_square, NumpyTrig, Vec3};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

const FORMS: &[&str] = &[
    "auto", "point", "extent", "palm", "handle", "path", "landmark", "beat", "hold",
];
const PURPOSES: &[&str] = &[
    "inform",
    "quiet",
    "reason",
    "ask",
    "offer",
    "contrast",
    "correct",
    "emphasize",
    "repair",
    "confirm",
    "search",
];
/// The event fields a cue may carry besides `kind at duration`.
pub const FIELDS: &str =
    "form purpose side locus visibility knowledge referent feature range emphasis";

/// Index into every per-hand pair.
pub type Side = usize;
pub const LEFT: Side = 0;
pub const RIGHT: Side = 1;

/// A hand held by something else: `(side, start, stop)` in seconds.
pub type Reservation = (Side, f64, f64);

struct Cue {
    form: &'static str,
    purpose: &'static str,
    side: &'static str,
    locus: &'static str,
    visibility: &'static str,
    knowledge: &'static str,
    referent: String,
    feature: String,
    range: f64,
    emphasis: f64,
    at: f64,
    duration: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Choice {
    Quiet,
    Launch,
    Hold,
    Blocked,
}

/// An arm direction, a palm normal and normalized finger demands.
#[derive(Clone, Copy)]
pub struct Target {
    pub upper: Vec3,
    pub lower: Vec3,
    pub palm: Vec3,
    /// Index, middle, ring, little.
    pub curl: [f64; 4],
    pub spread: f64,
    pub emphasis: f64,
}

pub struct Decision {
    pub at: f64,
    pub duration: f64,
    pub until: f64,
    pub choice: Choice,
    pub reason: &'static str,
    /// `at` as the caller wrote it.
    pub at_text: String,
    form: &'static str,
    locus: &'static str,
    lead: Side,
    /// Per side; empty unless the choice is `Launch`.
    pub hands: [Option<Target>; 2],
    referent: String,
    feature: String,
}

/// One hand at one time. Each blend weight runs from rest (0) to target (1).
pub struct Sample {
    pub target: Target,
    pub upper: f64,
    pub lower: f64,
    pub wrist: f64,
    pub digits: f64,
    pub stress: f64,
}

fn refuse<T>(text: impl Into<String>) -> Result<T, AjianError> {
    Err(AjianError::Message(text.into()))
}

/// `value` must be a JSON number (a boolean is not one).
fn number(value: Option<&Value>, name: &str) -> Result<f64, AjianError> {
    value
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| AjianError::Message(format!("{name} must be a finite number")))
}

/// Python's `str.isspace` adds the four separators U+001C..U+001F.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Equal exactly when Python's `casefold` results are equal.
pub(crate) fn casefold(text: &str) -> String {
    text.chars()
        .flat_map(|c| match c {
            'ı' => vec![c],
            'ẞ' => vec!['s', 's'],
            _ => c.to_uppercase().flat_map(char::to_lowercase).collect(),
        })
        .collect()
}

impl Cue {
    fn read(raw: &Value) -> Result<Cue, AjianError> {
        let map = raw
            .as_object()
            .filter(|m| m.get("kind").is_none_or(|k| k == "gesture"))
            .ok_or_else(|| AjianError::Message("Expected a gesture cue".into()))?;
        let mut extra: Vec<&str> = map
            .keys()
            .map(String::as_str)
            .filter(|k| {
                !["kind", "at", "duration"].contains(k) && !FIELDS.split(' ').any(|f| f == *k)
            })
            .collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            return refuse(format!(
                "Unknown gesture fields {}",
                quoted(&extra, "[", "]")
            ));
        }
        let option = |key: &str, values: &'static [&'static str]| match map.get(key) {
            None => Ok(values[0]),
            Some(v) => values
                .iter()
                .find(|known| v == **known)
                .copied()
                .ok_or_else(|| {
                    AjianError::Message(format!(
                        "{key} must be one of {}",
                        quoted(values, "(", ")")
                    ))
                }),
        };
        let text = |key: &str| {
            let text = map.get(key).map_or(Some("-"), Value::as_str);
            text.filter(|t| !t.chars().all(is_space) && t.chars().count() <= 48)
                .map(|t| {
                    let folded = casefold(t);
                    let words: Vec<&str> =
                        folded.split(is_space).filter(|w| !w.is_empty()).collect();
                    words.join(" ")
                })
                .ok_or_else(|| AjianError::Message(format!("{key} needs 1 to 48 characters")))
        };
        let unit = |key: &str, default: f64| {
            let v = map.get(key).map_or(Ok(default), |v| number(Some(v), key))?;
            if (0.0..=1.0).contains(&v) {
                Ok(v)
            } else {
                refuse(format!("{key} must be in [0,1]"))
            }
        };
        // Fields are read in the order upstream refuses them.
        let cue = Cue {
            form: option("form", FORMS)?,
            purpose: option("purpose", PURPOSES)?,
            side: option("side", &["auto", "left", "right"])?,
            locus: option("locus", &["unknown", "left", "right", "center"])?,
            visibility: option("visibility", &["unknown", "visible", "hidden"])?,
            knowledge: option("knowledge", &["unknown", "new", "shared", "disputed"])?,
            referent: text("referent")?,
            feature: text("feature")?,
            range: unit("range", 0.5)?,
            emphasis: unit("emphasis", 0.0)?,
            at: number(map.get("at"), "at")?,
            duration: number(map.get("duration"), "duration")?,
        };
        let stop = cue.at + cue.duration;
        if cue.at < 0.0 || cue.duration < 0.86 || !stop.is_finite() || stop <= cue.at {
            return refuse("A gesture needs a nonnegative start and at least 0.86 seconds");
        }
        Ok(cue)
    }

    /// The hand shape to use, or `None` to stay quiet, and why.
    fn form(&self, known: bool) -> (Option<&'static str>, &'static str) {
        let located = self.visibility == "visible" && self.locus != "unknown";
        match self.purpose {
            "quiet" | "confirm" => return (None, "no new stroke requested"),
            "search" => return (Some("hold"), "keep an existing reference"),
            _ => {}
        }
        if self.form == "point" && !located {
            return (
                None,
                "a point needs a visible target and an established direction",
            );
        }
        if self.form != "auto" {
            return (Some(self.form), "explicit form");
        }
        match self.purpose {
            "inform" if self.knowledge == "shared" || (known && self.knowledge == "unknown") => {
                (None, "feature already established")
            }
            "correct" | "contrast" | "repair" if located => {
                (Some("point"), "revisit a visible reference")
            }
            "reason" if self.locus != "unknown" => (Some("path"), "trace a direction"),
            "emphasize" => (Some("beat"), "independent emphasis"),
            _ => (Some("palm"), "present an idea"),
        }
    }

    /// `_target` — resolve one hand of a stroke.
    fn target(&self, form: &str, side: Side, lead: Side) -> Target {
        let sign = if side == RIGHT { 1.0 } else { -1.0 };
        let mut offset = sign
            * match self.locus {
                "left" => -1.0,
                "right" => 1.0,
                _ => 0.0,
            };
        let anchor = form == "landmark" && side != lead;
        let breadth = self.range;
        let mut scale = 0.58 + 0.28 * breadth;
        if form == "point" {
            scale += 0.08;
        } else if form == "beat" || anchor {
            scale -= 0.13;
        } else if form == "handle" {
            scale -= 0.06;
        }
        let mut forward = 0.025 + 0.63 * scalar_square(scale);
        let up = -1.0 + 0.38 * scalar_square(scale);
        let (outward, azimuth, pitch, roll, curl, spread);
        if matches!(form, "point" | "path" | "landmark") && !anchor {
            let ray = form == "point";
            let cross = f64::max(0.0, -offset);
            outward = 0.24 + (if ray { 0.16 } else { 0.27 }) * offset - 0.08 * cross;
            forward += 0.18 + 0.15 * cross;
            azimuth = (0.56 * offset - 0.22).atan2(if ray { 0.73 } else { 0.55 });
            pitch = 0.02 + 0.16 * breadth + if form == "landmark" { 0.17 } else { 0.0 };
            roll = if ray { -0.80 } else { -0.31 };
            (curl, spread) = if ray {
                ([0.02, 0.76, 0.83, 0.86], 0.025)
            } else {
                ([0.21; 4], 0.09)
            };
        } else if form == "handle" {
            outward = 0.30 + 0.17 * offset;
            forward += 0.13;
            (azimuth, pitch, roll) = (-0.40 + 0.43 * offset, -0.16 + 0.16 * breadth, -0.83);
            (curl, spread) = ([0.80, 0.87, 0.89, 0.85], 0.015);
        } else if form == "extent" || anchor {
            let width = if anchor { 0.20 } else { breadth };
            if anchor {
                offset = 0.0;
            }
            outward = 0.25 + 0.22 * width + 0.09 * offset;
            azimuth = -0.41 + 0.61 * width + 0.22 * offset;
            (pitch, roll) = (-0.08 + 0.21 * width, 0.0);
            (curl, spread) = ([0.10; 4], 0.26 + 0.36 * width);
        } else if form == "palm" {
            outward = 0.34 + 0.14 * offset;
            azimuth = -0.28 + 0.43 * offset;
            (pitch, roll) = if self.purpose == "correct" {
                (0.61 + 0.15 * breadth, -0.83)
            } else {
                (0.04 + 0.17 * breadth, 0.83 + 0.26 * breadth)
            };
            (curl, spread) = ([0.07; 4], 0.36 + 0.34 * breadth);
        } else {
            // beat
            outward = 0.405 + 0.28 * scalar_square(scale) * breadth;
            (azimuth, pitch, roll) = (-0.30 + 0.09 * breadth, -0.34 + 0.30 * breadth, 0.0);
            (curl, spread) = ([0.32; 4], 0.12 + 0.12 * breadth);
        }
        let length = hypot([outward, up, forward]);
        let (a, b) = (azimuth.np_sin(), azimuth.np_cos());
        let (p, q) = (pitch.np_sin(), pitch.np_cos());
        let (x, y) = (roll.np_cos(), roll.np_sin());
        Target {
            upper: [sign * outward / length, up / length, forward / length],
            lower: [sign * a * q, p, b * q],
            palm: [-sign * (x * b + y * a * p), y * q, x * a - y * b * p],
            curl,
            spread,
            emphasis: if side == lead { self.emphasis } else { 0.0 },
        }
    }
}

/// Python's `repr` of a tuple or list of plain names.
fn quoted(names: &[&str], open: &str, close: &str) -> String {
    let names: Vec<String> = names.iter().map(|n| format!("'{n}'")).collect();
    format!("{open}{}{close}", names.join(", "))
}

/// CPython's three-argument `math.hypot`: the sum of squares in double-double,
/// then one correction of the root.
fn hypot(v: Vec3) -> f64 {
    let (mut sum, mut low) = (0.0f64, 0.0f64);
    for x in v {
        let square = x * x;
        low += x.fused(x, -square);
        let next = sum + square;
        let carried = next - sum;
        low += (sum - (next - carried)) + (square - carried);
        sum = next;
    }
    let root = (sum + low).sqrt();
    let residue = (-root).fused(root, sum) + low;
    root + residue / (2.0 * root)
}

/// Resolve one speaker's cues.
///
/// A hand must be free for the entire cue. Earlier gestures win ties in input
/// order. `hold` extends the last matching stroke through its own recovery.
/// Upstream's `preferred` hand is always the right one here.
pub fn plan(cues: &[&Value], reserved: &[Reservation]) -> Result<Vec<Decision>, AjianError> {
    let mut busy = reserved.to_vec();
    if busy.iter().any(|(_, a, b)| !(0.0 <= *a && a < b)) {
        return refuse("Invalid hand reservation");
    }
    let mut order = cues
        .iter()
        .map(|raw| Ok((Cue::read(raw)?, crate::jsonw::dumps(&raw["at"]))))
        .collect::<Result<Vec<_>, AjianError>>()?;
    order.sort_by(|a, b| a.0.at.total_cmp(&b.0.at));
    let mut decisions: Vec<Decision> = Vec::new();
    let mut strokes: Vec<usize> = Vec::new();
    let mut places: HashMap<String, (Side, &'static str)> = HashMap::new();
    let mut mentions: HashSet<(String, String)> = HashSet::new();
    let mut previous = None;
    for (mut c, at_text) in order {
        let place = places.get(&c.referent).copied();
        if c.locus == "unknown" {
            c.locus = place.map_or("unknown", |p| p.1);
        }
        let mention = (c.referent.clone(), c.feature.clone());
        let (form, reason) = c.form(mentions.contains(&mention));
        let (at, stop) = (c.at, c.at + c.duration);
        let index = decisions.len();
        decisions.push(Decision {
            at,
            duration: c.duration,
            until: stop,
            choice: Choice::Quiet,
            reason,
            at_text,
            form: form.unwrap_or(""),
            locus: c.locus,
            lead: RIGHT,
            hands: [None; 2],
            referent: c.referent.clone(),
            feature: c.feature.clone(),
        });
        let Some(form) = form else { continue };
        let available = |busy: &[Reservation], side: Side, start: f64| {
            !busy
                .iter()
                .any(|(s, lo, hi)| *s == side && *lo < stop - 1e-9 && start < hi - 1e-9)
        };
        let settle = |d: &mut Decision, choice, reason| {
            d.choice = choice;
            d.reason = reason;
        };

        if form == "hold" {
            let matching = strokes.iter().rev().copied().find(|&i| {
                let p = &decisions[i];
                p.until + 1e-9 >= at
                    && p.until < stop
                    && (c.referent == "-" || p.referent == c.referent)
                    && (c.feature == "-" || p.feature == c.feature)
                    && match c.side {
                        "left" => p.hands[LEFT].is_some(),
                        "right" => p.hands[RIGHT].is_some(),
                        _ => true,
                    }
            });
            let Some(stroke) = matching else {
                decisions[index].reason = "no matching stroke to extend";
                continue;
            };
            let until = decisions[stroke].until;
            let held: Vec<Side> = [LEFT, RIGHT]
                .into_iter()
                .filter(|s| decisions[stroke].hands[*s].is_some())
                .collect();
            if held.iter().all(|s| available(&busy, *s, until)) {
                busy.extend(held.iter().map(|s| (*s, until, stop)));
                decisions[stroke].until = stop;
                settle(
                    &mut decisions[index],
                    Choice::Hold,
                    "retain the existing hand shape",
                );
            } else {
                settle(
                    &mut decisions[index],
                    Choice::Blocked,
                    "hold would cross a reservation",
                );
            }
            continue;
        }

        let two_hands = matches!(form, "extent" | "landmark");
        let mut free: Vec<Side> = [LEFT, RIGHT]
            .into_iter()
            .filter(|s| available(&busy, *s, at))
            .collect();
        if two_hands && free.len() < 2 {
            settle(
                &mut decisions[index],
                Choice::Blocked,
                "two free hands required",
            );
            continue;
        }
        match c.side {
            "left" => free.retain(|s| *s == LEFT),
            "right" => free.retain(|s| *s == RIGHT),
            _ => {}
        }
        // The speaker's spatial reference outweighs habit. No forced alternation.
        let score = |s: Side| {
            (
                c.locus == ["left", "right"][s],
                place.is_some_and(|p| p.0 == s),
                previous == Some(s),
                s == RIGHT,
            )
        };
        // No two sides tie: the last field differs.
        let Some(lead) = free.into_iter().max_by_key(|s| score(*s)) else {
            settle(
                &mut decisions[index],
                Choice::Blocked,
                "requested hand unavailable",
            );
            continue;
        };
        let d = &mut decisions[index];
        d.choice = Choice::Launch;
        d.lead = lead;
        for side in [LEFT, RIGHT] {
            if two_hands || side == lead {
                d.hands[side] = Some(c.target(form, side, lead));
                busy.push((side, at, stop));
            }
        }
        strokes.push(index);
        previous = Some(lead);
        if c.referent != "-" && form != "beat" {
            places.insert(c.referent.clone(), (lead, c.locus));
            if c.feature != "-" {
                mentions.insert(mention);
            }
        }
    }
    Ok(decisions)
}

/// Smoothstep of order five, summed in upstream's order.
fn ease(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
}

impl Decision {
    /// Sweep the leading forearm while keeping its palm perpendicular.
    fn stroke(&self, target: &Target, side: Side, progress: f64) -> Target {
        if side != self.lead || !matches!(self.form, "path" | "landmark" | "beat") {
            return *target;
        }
        let turn: Box<dyn Fn(Vec3) -> Vec3> = if self.form == "beat" {
            // A single downward accent. Extending the hold cannot replay it.
            let angle = 0.26 * scalar_square((progress * PI).np_sin());
            let (sin, cos) = (angle.np_sin(), angle.np_cos());
            Box::new(move |[x, y, z]| [x, y * cos - z * sin, y * sin + z * cos])
        } else {
            // Reach near the middle first, then trace toward the named endpoint.
            let sweep = match self.locus {
                "left" => -1.0,
                "right" => 1.0,
                _ if side == LEFT => 1.0,
                _ => -1.0,
            };
            let angle = -0.68 * sweep * (1.0 - progress);
            let (sin, cos) = (angle.np_sin(), angle.np_cos());
            Box::new(move |[x, y, z]| [x * cos + z * sin, y, z * cos - x * sin])
        };
        Target {
            lower: turn(target.lower),
            palm: turn(target.palm),
            ..*target
        }
    }

    /// Both hands at a time strictly inside `at..until`.
    pub fn sample(&self, time: f64) -> [Option<Sample>; 2] {
        let t = time - self.at;
        let span = self.until - self.at;
        // Holds move the recovery boundary without slowing down the stroke.
        let duration = self.duration;
        let rise = f64::min(0.46, duration * 0.39);
        let fall = f64::min(0.52, duration * 0.42);
        let weight = |lag: f64| ease((t - lag) / rise) * ease((span - t) / (fall + lag));
        // Carry the accent on the lead fingers. The supporting frame stays quiet.
        let accent =
            ease(t / f64::min(0.45, 0.45 * duration)) * ease((f64::min(0.85, duration) - t) / 0.32);
        let progress = ease((t - 0.64 * rise) / f64::min(0.62, 0.42 * duration));
        std::array::from_fn(|side| {
            self.hands[side].as_ref().map(|target| Sample {
                target: self.stroke(target, side, progress),
                upper: weight(0.0),
                lower: weight(0.033),
                wrist: weight(0.055),
                digits: weight(0.075),
                stress: accent * target.emphasis,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_hold_extends_its_stroke_and_a_reserved_hand_blocks() {
        let cues = [
            json!({"at": 1, "duration": 1.0, "form": "palm", "referent": "Straße"}),
            json!({"at": 1.9, "duration": 1.2, "form": "hold", "referent": "STRASSE"}),
            json!({"at": 4.0, "duration": 1.0, "form": "extent"}),
        ];
        let cues: Vec<&Value> = cues.iter().collect();
        let plan = plan(&cues, &[(LEFT, 3.9, 4.2)]).unwrap();
        let choices: Vec<Choice> = plan.iter().map(|d| d.choice).collect();
        assert_eq!(choices, [Choice::Launch, Choice::Hold, Choice::Blocked]);
        assert_eq!(plan[0].until, 1.9 + 1.2);
        assert_eq!(plan[2].reason, "two free hands required");
    }

    #[test]
    fn refusals_name_the_field() {
        let said = |cue: Value| plan(&[&cue], &[]).err().expect("refused").to_string();
        assert_eq!(
            said(json!({"at": 1, "duration": 1, "side": "up"})),
            "side must be one of ('auto', 'left', 'right')"
        );
        assert_eq!(
            said(json!({"at": 1, "duration": 1, "b": 0, "a": 0})),
            "Unknown gesture fields ['a', 'b']"
        );
        assert_eq!(
            said(json!({"at": 1, "duration": 1, "referent": "\u{1c} "})),
            "referent needs 1 to 48 characters"
        );
    }
}
