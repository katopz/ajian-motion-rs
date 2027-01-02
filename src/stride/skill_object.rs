//! Rigid props and support surfaces. Round the source frames before converting
//! to XYZW, then follow the reference's single-precision track boundary.
pub(super) use super::skill_stairs::steps::block as box_part;
use super::{
    skill_stairs::steps::{environment, platforms},
    vectors::*,
};
use crate::{
    linalg::{mul_mat, mv, np_round, Mat3, Vec3},
    scipy_rot,
};
use serde_json::{json, Value};

pub(super) const GOLD: Vec3 = [0.928, 0.667, 0.311];
pub(super) const DEEP: Vec3 = [0.056, 0.317, 0.336];
pub(super) const GLAZE: Vec3 = [0.987, 0.904, 0.766];
pub(super) const LEG: Vec3 = [0.265, 0.412, 0.397];
pub(super) const BROWN: Vec3 = [0.69, 0.444, 0.268];
pub(super) const WOOD: Vec3 = [0.864, 0.69, 0.478];
pub(super) const GREEN: Vec3 = [0.082, 0.512, 0.476];

#[cfg(feature = "skills-interaction")]
pub(super) fn cylinder(
    c: Vec3,
    radius: f64,
    length: f64,
    tone: Vec3,
    spin: Option<Mat3>,
    n: usize,
) -> Value {
    let h = 0.5 * length;
    let mut part = turned_part(
        c,
        json!([[-h, 0.], [-h, radius], [h, radius], [h, 0.]]),
        tone,
        n,
    );
    if let Some(rot) = spin {
        // A direct Euler matrix has -sin(0) at [2,0]. The reference
        // quaternion matrix writes positive zero for axial cylinders.
        part["rot"] = json!(rot
            .as_flattened()
            .iter()
            .map(|&x| if x == 0. { 0. } else { np_round(x, 7) })
            .collect::<Vec<_>>());
    }
    part
}
fn round(x: f64) -> f64 {
    np_round(x, 6)
}
pub(super) fn flat_room(lo: f64, hi: f64, width: f64) -> Vec<Value> {
    platforms(&[], &[0.], lo, hi, width, None, None, false)
}
pub(super) fn place_parts(center: Vec3, rot: Mat3, mut parts: Vec<Value>) -> Vec<Value> {
    for part in &mut parts {
        let pos = std::array::from_fn(|i| part["c"][i].as_f64().unwrap());
        let own = if let Some(r) = part["rot"].as_array() {
            std::array::from_fn(|i| std::array::from_fn(|j| r[3 * i + j].as_f64().unwrap()))
        } else {
            ry(part["turn"].as_f64().unwrap_or(0.))
        };
        part["c"] = json!(add(mv(&rot, pos), center).map(round));
        part["rot"] = json!(mul_mat(&rot, &own)
            .as_flattened()
            .iter()
            .copied()
            .map(round)
            .collect::<Vec<_>>());
    }
    parts
}
pub(super) fn stand_table(center: Vec3, h: f64, az: f64, w: f64, d: f64) -> Vec<Value> {
    let y = h - 0.029;
    let mut parts = vec![
        box_part([0., h - 0.013, 0.], [w, 0.026, d], WOOD),
        box_part([0., h - 0.032, 0.], [w - 0.007, 0.014, d - 0.007], BROWN),
        box_part([0., h - 0.041, 0.], [w - 0.033, 0.009, d - 0.033], GOLD),
    ];
    for s in [-1., 1.] {
        let u = s * (0.5 * w - 0.047);
        parts.push(box_part([u, y - 0.061, 0.], [0.052, 0.061, d - 0.051], LEG));
        for side in [-1., 1.] {
            let z = side * (d * 0.5 - 0.053);
            parts.push(box_part([u, y * 0.5, z], [0.047, y, 0.046], LEG));
            parts.push(box_part([u, 0.029, z], [0.05, 0.058, 0.049], BROWN));
        }
    }
    parts.push(box_part(
        [0., y - 0.052, d * 0.5 - 0.053],
        [w - 0.069, 0.067, 0.026],
        LEG,
    ));
    if h > 0.574 {
        parts.push(box_part(
            [0., y * 0.21, d * 0.5 - 0.054],
            [w - 0.067, 0.036, 0.033],
            LEG,
        ));
    }
    place_parts(center, ry(az), parts)
}
pub(super) fn object_offset(kind: &str, r: f64, h: f64) -> f64 {
    match kind {
        "cup" => h * 0.579,
        "bottle" => h * 0.415,
        _ => r,
    }
}

pub(super) fn turned_part(c: Vec3, profile: Value, tone: Vec3, facets: usize) -> Value {
    let rows = profile.as_array().expect("profile");
    let (mut lo, mut hi, mut radius) = (f64::INFINITY, f64::NEG_INFINITY, 0f64);
    for row in rows {
        let h = row[0].as_f64().unwrap();
        lo = lo.min(h);
        hi = hi.max(h);
        radius = radius.max(row[1].as_f64().unwrap());
    }
    let mut part = box_part(c, [2. * radius, hi - lo, 2. * radius], tone);
    part["facets"] = json!(facets);
    part["profile"] = profile;
    part
}
pub(super) fn sphere(c: Vec3, r: f64, scale: f64, tone: Vec3) -> Value {
    let rows: Vec<_> = (0..=16)
        .map(|i| {
            let q = std::f64::consts::PI * (i as f64 / 16. - 0.5);
            [round(scale * r * q.sin()), round(r * q.cos())]
        })
        .collect();
    turned_part(c, json!(rows), tone, 28)
}
/// Vessels use an integer origin in the source geometry. Round fruit
/// retains its floating-point centre.
fn vessel(profile: Value, tone: Vec3) -> Vec<Value> {
    let mut part = turned_part([0.; 3], profile, tone, 32);
    part["c"] = json!([0, 0, 0]);
    vec![part]
}

pub(super) fn stand_object(kind: &str, r: f64, h: f64) -> Vec<Value> {
    match kind {
        "cup" => {
            let t = GREEN;
            let b = -0.579 * h;
            let a = b + h;
            let profile = json!([
                [b, 0., DEEP],
                [b, 0.778 * r, DEEP],
                [b + 0.038 * h, 0.834 * r, GLAZE],
                [b + 0.057 * h, 0.90 * r, t],
                [b + 0.113 * h, 0.984 * r, t],
                [b + 0.229 * h, r, GLAZE],
                [b + 0.244 * h, r, GOLD],
                [b + 0.267 * h, r, t],
                [a - 0.097 * h, r, GOLD],
                [a - 0.08 * h, r, t],
                [a - 0.045 * h, r, GLAZE],
                [a - 0.022 * h, 1.028 * r, GLAZE],
                [a, 0.989 * r, GLAZE],
                [a, 0.904 * r, [0.842, 0.798, 0.695]],
                [a - 0.051 * h, 0.875 * r, [0.659, 0.67, 0.575]],
                [b + 0.146 * h, 0.823 * r, [0.657, 0.633, 0.539]],
                [b + 0.14 * h, 0.]
            ]);
            vessel(profile, t)
        }
        "bottle" => {
            let t = [0.19, 0.497, 0.706];
            let b = -0.415 * h;
            let a = b + h;
            let v = [0.924, 0.824, 0.646];
            let profile = json!([
                [b, 0],
                [b, 0.812 * r],
                [b + 0.026 * h, r],
                [b + 0.169 * h, r, v],
                [b + 0.19 * h, r, GOLD],
                [b + 0.209 * h, r, v],
                [b + 0.447 * h, r, t],
                [b + 0.66 * h, 0.99 * r, t],
                [b + 0.707 * h, 0.91 * r, t],
                [b + 0.802 * h, 0.49 * r, t],
                [b + 0.882 * h, 0.481 * r, DEEP],
                [b + 0.892 * h, 0.533 * r, GOLD],
                [a - 0.022 * h, 0.533 * r, GLAZE],
                [a, 0.459 * r, GLAZE],
                [a, 0]
            ]);
            vessel(profile, t)
        }
        "orange" => {
            let h = 0.5 * (r * 0.187);
            let w = r * 0.078;
            vec![
                sphere([0.; 3], r, 1., [0.996, 0.526, 0.131]),
                turned_part(
                    [0., r * 0.987, 0.],
                    json!([[-h, 0.], [-h, w], [h, w], [h, 0.]]),
                    [0.251, 0.403, 0.139],
                    12,
                ),
                sphere(
                    [0.161 * r, r * 0.987, 0.092 * r],
                    r * 0.195,
                    0.383,
                    [0.372, 0.586, 0.16],
                ),
            ]
        }
        "ball" => vec![sphere([0.; 3], r, 1., [0.879, 0.316, 0.245])],
        _ => unreachable!("unknown built-in object"),
    }
}

#[derive(Clone)]
pub(super) struct Object {
    pub name: String,
    pub blocks: Vec<Value>,
    track: Vec<[f64; 7]>,
    show: Option<f64>,
    gone: Option<f64>,
}
pub(super) fn object_motion(
    name: &str,
    t: &[f64],
    center: &[Vec3],
    rotation: &[Mat3],
    blocks: Vec<Value>,
    show: Option<f64>,
    gone: Option<f64>,
) -> Object {
    let mut prev = [0.; 4];
    let mut track = Vec::with_capacity(t.len());
    for i in 0..t.len() {
        let mat = rotation[i % rotation.len()].map(|r| r.map(round));
        let mut q = scipy_rot::from_quat(scipy_rot::from_matrix(mat));
        if q.iter().zip(prev).map(|(x, y)| x * y).sum::<f64>() < 0. {
            q = q.map(|v| -v);
        }
        prev = q;
        let [x, y, z] = center[i % center.len()].map(round);
        let [a, b, c, d] = q;
        track.push([x, y, z, a, b, c, d].map(|v| round(v as f32 as f64)));
    }
    Object {
        name: name.to_owned(),
        blocks,
        track,
        show,
        gone,
    }
}
pub(super) fn object_tracks(objects: &[Object], blocks: Vec<Value>, hz: f64, n: usize) -> Value {
    let mut props = json!({});
    for obj in objects {
        assert_eq!(obj.track.len(), n);
        let scales: Vec<_> = (0..n)
            .map(|i| {
                let t = i as f64 / hz;
                let visible = t >= obj.show.unwrap_or(-1.) && t < obj.gone.unwrap_or(f64::INFINITY);
                [if visible { 1. } else { 0. }; 3]
            })
            .collect();
        props[&obj.name] = json!({"shape":"assembly","parameter":1,"xyz_xyzw":obj.track,"parts":obj.blocks,"scale":scales});
    }
    if !blocks.is_empty() {
        props["environment"] = environment(blocks)["environment"].take();
    }
    props
}
