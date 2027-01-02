//! Repeated work with both hands on a tool. One clock drives the tool, its
//! path gives the wrists, and these give the trunk and the pelvis.
pub(super) mod bench;
pub(super) mod clock;
pub(super) mod counter;
pub(super) mod grip;
pub(super) mod scene;
pub(super) mod soil;
pub(super) mod soil_scene;
pub(super) mod stance;
pub(super) mod support;
mod trunk;
pub(super) mod yard;

use super::{
    action::{arm_vectors, from_world},
    pose::ray,
    signal::{interp, interp3},
    skill_object::{object_tracks, Object},
    skills::Response,
    state::Col,
    vectors::*,
};
use crate::linalg::{np_round, np_sum, Vec3};
use serde_json::{json, Value};

/// Which side leads: the left one counts as positive here.
#[derive(Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Side {
    Left,
    Right,
}

/// Where the response of the trunk comes from.
#[derive(Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Source {
    /// The table and the learned residual.
    Trained,
    /// The table alone.
    Statistics,
    /// Neither: only the task moves the trunk.
    Kinematic,
}

pub(super) fn within(v: f64, lo: f64, hi: f64) -> bool {
    (lo..=hi).contains(&v)
}

/// Zero stands for the default of the tool.
pub(super) fn or(v: f64, default: f64) -> f64 {
    if v == 0. {
        default
    } else {
        v
    }
}

fn limit3(v: Vec3, lo: Vec3, hi: Vec3, soft: f64) -> Vec3 {
    std::array::from_fn(|k| limit(v[k], lo[k], hi[k], soft))
}

pub(super) fn mean(v: &[f64]) -> f64 {
    np_sum(v) / v.len() as f64
}

fn component(v: &[Vec3], k: usize) -> Col {
    v.iter().map(|p| p[k]).collect()
}

/// The same track, read some frames later.
fn shift(v: &[f64], frames: f64) -> Col {
    let grid: Col = (0..v.len()).map(|i| i as f64).collect();
    grid.iter().map(|i| interp(i + frames, &grid, v)).collect()
}

/// Anticipate a track by `seconds` and blur it.
pub(super) fn ahead(v: &[f64], hz: f64, seconds: f64, blur: f64) -> Col {
    smooth(&shift(v, seconds * hz), blur * hz)
}

pub(super) fn ahead3(v: &[Vec3], hz: f64, seconds: f64, blur: f64) -> Vec<Vec3> {
    let grid: Col = (0..v.len()).map(|i| i as f64).collect();
    let moved: Vec<Vec3> = grid
        .iter()
        .map(|i| interp3(i + seconds * hz, &grid, v))
        .collect();
    smooth3(&moved, blur * hz)
}

/// Arms hanging free in front of the trunk: `[pitch, lateral]` of both bones.
pub(super) fn free_arms(r: &mut World, h: &[f64], upper: [f64; 2], fore: [f64; 2], curl: f64) {
    for s in [-1., 1.] {
        let track = |[pitch, side]: [f64; 2]| vec![ray(pitch, s * side); h.len()];
        let none = [0.];
        arm_vectors(
            r,
            s,
            h,
            &track(upper),
            &track(fore),
            &none,
            &none,
            &[curl],
            &none,
            &none,
        );
    }
}

pub(super) struct Scene {
    pub objects: Vec<Object>,
    pub blocks: Vec<Value>,
}

/// Times to four digits, in the order given.
pub(super) fn cues(rows: impl IntoIterator<Item = (String, f64)>) -> Value {
    rows.into_iter()
        .map(|(name, t)| json!([name, np_round(t, 4)]))
        .collect()
}

pub(super) fn respond(root: &[Vec3], r: &World, hz: f64, events: Value, scene: Scene) -> Response {
    Response {
        rows: from_world(root, r),
        events,
        props: object_tracks(&scene.objects, scene.blocks, hz, root.len()),
    }
}
