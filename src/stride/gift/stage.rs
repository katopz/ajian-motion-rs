//! `assembly.Stage` and the packaging of `launch.py`: moving props, fixed scenery
//! and cues. Upstream rounds a prop's frames, keeps its track in single
//! precision and rounds again there, so this does too.
use super::{
    actor::Actor,
    refuse,
    track::{Curve, Points, Track, Turns},
    HZ,
};
use crate::{
    format::AjianError,
    linalg::{np_round, Mat3, Vec3},
    scipy_rot,
    stride::{skill_object::place_parts, skill_stairs::steps::environment, skills::Response},
};
use serde_json::{json, Map, Value};

/// A rigid object over time. Local points and directions go through its frame.
#[derive(Clone, Debug)]
pub struct Rigid {
    pub center: Points,
    pub turn: Turns,
}

impl Rigid {
    pub fn point(&self, local: impl Track<Item = Vec3>) -> Points {
        &self.center + self.direction(local)
    }
    pub fn direction(&self, local: impl Track<Item = Vec3>) -> Points {
        super::track::zip(&self.turn, local, |r: Mat3, v| crate::linalg::mv(&r, v))
    }
}

struct Prop {
    name: String,
    parts: Vec<Value>,
    track: Vec<[f32; 7]>,
    show: Option<f64>,
    hide: Option<f64>,
    /// XYZ factors on top of visibility.
    stretch: Option<Points>,
}

/// `np.round` of a float32 array.
fn round32(x: f32, scale: f32) -> f64 {
    f64::from((x * scale).round_ties_even() / scale)
}

/// Python's `round(x, 5)`: the nearest decimal, not a scaled one.
fn round_cue(x: f64) -> f64 {
    format!("{x:.5}").parse().expect("a number")
}

pub struct Stage {
    rows: Vec<Vec<f64>>,
    props: Vec<Prop>,
    blocks: Vec<Value>,
    events: Vec<(String, f64)>,
}

impl Stage {
    /// `blocks` is the scenery that a body controller brings along.
    pub fn new(blocks: Vec<Value>) -> Self {
        Stage {
            rows: vec![],
            props: vec![],
            blocks,
            events: vec![],
        }
    }

    pub fn add(&mut self, name: &str, object: &Rigid, parts: Vec<Value>, frames: usize) {
        debug_assert!(
            self.props.iter().all(|p| p.name != name),
            "duplicate prop {name}"
        );
        let mut last = [0.; 4];
        let track = (0..frames)
            .map(|i| {
                let p = object.center.at(i).map(|x| np_round(x, 6));
                let turn = object.turn.at(i).map(|row| row.map(|x| np_round(x, 6)));
                let q = scipy_rot::from_matrix(turn);
                let size = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                let mut q = q.map(|x| x / size);
                if q.iter().zip(last).map(|(a, b)| a * b).sum::<f64>() < 0. {
                    q = q.map(|x| -x);
                }
                last = q;
                [p[0], p[1], p[2], q[0], q[1], q[2], q[3]].map(|x| x as f32)
            })
            .collect();
        self.props.push(Prop {
            name: name.into(),
            parts,
            track,
            show: None,
            hide: None,
            stretch: None,
        });
    }

    fn last(&mut self) -> &mut Prop {
        self.props.last_mut().expect("a prop")
    }

    /// Shows the last prop from this second on.
    pub fn show(&mut self, seconds: f64) {
        self.last().show = Some(seconds);
    }

    /// Hides the last prop from this second on.
    pub fn hide(&mut self, seconds: f64) {
        self.last().hide = Some(seconds);
    }

    /// Scales the last prop along its own axes.
    pub fn stretch(&mut self, factors: Points) {
        self.last().stretch = Some(factors);
    }

    /// Fixed scenery.
    pub fn put(&mut self, parts: impl IntoIterator<Item = Value>) {
        self.blocks.extend(parts);
    }

    /// Fixed scenery that is drawn around its own origin.
    pub fn put_at(&mut self, parts: Vec<Value>, center: Vec3, turn: Mat3) {
        self.blocks.extend(place_parts(center, turn, parts));
    }

    pub fn label(&mut self, name: &str, seconds: f64) {
        self.events.push((name.into(), seconds));
    }

    pub fn finish(&mut self, actor: &Actor) {
        self.rows = actor.finish();
    }

    /// `clip_from_stage`, up to the rounding of the poses.
    pub fn package(mut self) -> Result<Response, AjianError> {
        let n = self.rows.len();
        let mut props = Map::new();
        for prop in &self.props {
            if prop.stretch.as_ref().is_some_and(|s| {
                s.0.iter()
                    .flatten()
                    .any(|x| !(0. ..f64::INFINITY).contains(x))
            }) {
                return refuse(format!(
                    "Expected non-negative XYZ scales at each frame for {}",
                    prop.name
                ));
            }
            let scales: Vec<[f64; 3]> = (0..n)
                .map(|i| {
                    let t = i as f64 / HZ;
                    let end = (n - 1) as f64 / HZ + 1.;
                    let seen = t >= prop.show.unwrap_or(-1.) && t < prop.hide.unwrap_or(end);
                    let size = prop.stretch.as_ref().map_or([1.; 3], |s| s.at(i));
                    size.map(|x| round32((f64::from(u8::from(seen)) * x) as f32, 1e5))
                })
                .collect();
            let track: Vec<[f64; 7]> = prop
                .track
                .iter()
                .map(|row| row.map(|x| round32(x, 1e6)))
                .collect();
            props.insert(
                prop.name.clone(),
                json!({"shape": "assembly", "parameter": 1, "parts": prop.parts, "xyz_xyzw": track, "scale": scales}),
            );
        }
        if !self.blocks.is_empty() {
            let mut scene = environment(self.blocks);
            props.insert("environment".into(), scene["environment"].take());
        }
        let end = (n - 1) as f64 / HZ;
        self.events.retain(|(_, t)| (0. ..=end).contains(t));
        let mut cues: Vec<(String, f64)> = self
            .events
            .into_iter()
            .map(|(name, t)| (name, round_cue(t)))
            .collect();
        cues.sort_by(|a, b| a.1.total_cmp(&b.1));
        Ok(Response {
            rows: self.rows,
            events: json!(cues),
            props: Value::Object(props),
        })
    }
}

/// A length along the part's Y axis, as `Stage::stretch` takes it.
pub fn tall(length: &Curve) -> Points {
    length.0.iter().map(|&y| [1., y, 1.]).collect()
}
