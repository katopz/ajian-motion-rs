//! Parts of the tools, in metres, driven by the frames of the task.
use super::{yard::Kind, Scene};
use crate::linalg::{cross, dot3, np_round, tr, Mat3, Vec3};
use crate::stride::{skill_object::*, vectors::*};
use serde_json::{json, Value};

pub(super) const FLAX: Vec3 = [0.92, 0.724, 0.422];
pub(super) const LINE: Vec3 = [0.56, 0.349, 0.219];
pub(super) const COTTON: Vec3 = [0.889, 0.952, 0.871];
pub(super) const THREAD: Vec3 = [0.51, 0.765, 0.696];
pub(super) const STEEL: Vec3 = [0.306, 0.378, 0.386];
pub(super) const ORANGE: Vec3 = [0.949, 0.438, 0.137];
/// A cylinder along X, and one along Z.
pub(super) const LEVEL: Mat3 = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]];

/// The reference writes the centre of these parts as whole numbers.
pub(super) fn whole_center(mut part: Value) -> Value {
    part["c"] = json!([0, 0, 0]);
    part
}

pub(in crate::stride) fn tube(a: Vec3, b: Vec3, r: f64, tone: Vec3) -> Value {
    let up = unit(sub(b, a));
    let other = if dot3(up, EZ).abs() < 0.84 { EZ } else { EX };
    let axis = unit(cross(up, other));
    let spin = tr(&[axis, up, cross(axis, up)]);
    let mut part = cylinder(scale(add(a, b), 0.5), r, length(sub(b, a)), tone, None, 16);
    // Unlike an axial cylinder, a cross product keeps its negative zeros.
    part["rot"] = json!(spin
        .as_flattened()
        .iter()
        .map(|&x| np_round(x, 7))
        .collect::<Vec<_>>());
    part
}

pub(super) fn room() -> Scene {
    Scene {
        objects: vec![],
        blocks: flat_room(-2.1, 3., 5.),
    }
}

/// A handle with coloured bands where the hands go.
pub(super) fn shaft(length: f64, spacing: f64) -> Vec<Value> {
    let h = length;
    let band = |y: f64, r: f64, long: f64, tone| cylinder([0., y, 0.], r, long, tone, None, 18);
    let mut parts = vec![
        band(0.5 * h + 0.023, 0.0128, h + 0.046, WOOD),
        band(0.051, 0.018, 0.084, DEEP),
        band(0.112, 0.0148, 0.023, GOLD),
        band(h + 0.036, 0.0148, 0.055, DEEP),
        band(h + 0.01, 0.0154, 0.009, GOLD),
    ];
    for y in [h - spacing, h] {
        parts.push(band(y - 0.016, 0.0131, 0.129, GREEN));
        parts.push(band(y - 0.076, 0.0138, 0.013, GOLD));
        parts.push(band(y + 0.048, 0.0132, 0.008, GOLD));
    }
    parts
}

/// `np.linspace(-end, end, n)`
fn spaced(end: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = 2. * end / (n - 1) as f64;
    (0..n).map(move |i| {
        if i == n - 1 {
            end
        } else {
            i as f64 * step - end
        }
    })
}

pub(super) fn head(kind: Kind) -> Vec<Value> {
    let mut parts = vec![];
    match kind {
        Kind::Mop => {
            parts.push(box_part([0., -0.022, 0.], [0.352, 0.018, 0.115], GREEN));
            parts.push(box_part([0., -0.033, 0.], [0.373, 0.021, 0.129], COTTON));
            parts.push(box_part([0., -0.014, 0.], [0.309, 0.007, 0.083], DEEP));
            for s in [-1., 1.] {
                parts.push(box_part(
                    [s * 0.168, -0.018, 0.],
                    [0.025, 0.017, 0.118],
                    GOLD,
                ));
                parts.push(box_part(
                    [s * 0.114, -0.024, 0.],
                    [0.017, 0.027, 0.132],
                    THREAD,
                ));
            }
            for x in spaced(0.179, 19) {
                let tone = if x.abs() > 0.151 { THREAD } else { COTTON };
                parts.push(box_part([x, -0.036, 0.], [0.009, 0.015, 0.139], tone));
            }
            parts.push(cylinder(
                [0., -0.003, 0.],
                0.021,
                0.071,
                STEEL,
                Some(LEVEL),
                16,
            ));
            parts.push(sphere([0., -0.004, 0.], 0.023, 1., GREEN));
        }
        Kind::Sweep => {
            // Bristles fan out from the binding.
            for x in spaced(1., 19) {
                let light = x.abs() > 0.87 || (x * 9.).abs() % 3. < 0.82;
                let mut part = box_part(
                    [0.059 * x, -0.064, 0.003 * (34. * x).cos()],
                    [0.009, 0.095, 0.046],
                    if light { FLAX } else { WOOD },
                );
                let (sin, cos) = (x * 0.611).sin_cos();
                part["rot"] = json!([cos, -sin, 0., sin, cos, 0., 0., 0., 1.]);
                parts.push(part);
            }
            parts.push(box_part([0., -0.015, 0.], [0.111, 0.036, 0.051], BROWN));
            parts.push(box_part([0., -0.021, 0.], [0.123, 0.012, 0.056], GOLD));
            parts.push(box_part([0., -0.006, 0.], [0.11, 0.014, 0.054], DEEP));
            parts.push(cylinder(
                [0.; 3],
                0.023,
                0.042,
                GREEN,
                Some(crate::rig::IDENTITY),
                16,
            ));
        }
        Kind::Push => {
            parts.push(box_part([0., -0.017, 0.], [0.433, 0.032, 0.084], WOOD));
            parts.push(box_part([0., -0.03, 0.], [0.44, 0.014, 0.082], DEEP));
            for x in spaced(0.208, 23) {
                let tone = if x.abs() < 0.16 { STEEL } else { GREEN };
                parts.push(box_part([x, -0.052, 0.], [0.017, 0.037, 0.085], tone));
            }
            parts.push(cylinder([0.; 3], 0.019, 0.083, DEEP, Some(LEVEL), 16));
        }
        Kind::Rake => {
            parts.push(box_part([0., -0.004, 0.], [0.374, 0.017, 0.026], DEEP));
            for x in spaced(0.176, 14) {
                parts.push(box_part([x, -0.035, -0.006], [0.008, 0.052, 0.009], STEEL));
                parts.push(box_part([x, -0.057, -0.011], [0.008, 0.009, 0.018], STEEL));
            }
            parts.push(cylinder([0.; 3], 0.022, 0.058, BROWN, Some(LEVEL), 16));
        }
    }
    parts
}
