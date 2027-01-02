//! The drawing kit of `assembly.py`: solids in object metres, as the JSON that
//! upstream writes. A centre of whole numbers, `[0, 0, 0]`, stays whole there.
use super::track::aim;
use crate::{
    linalg::{np_round, Mat3, Vec3},
    rig::IDENTITY,
    stride::vectors::*,
};
use serde_json::{json, Value};

pub const INK: Vec3 = [0.155, 0.232, 0.233];
pub const IRON: Vec3 = [0.276, 0.352, 0.355];
pub const STEEL: Vec3 = [0.589, 0.66, 0.63];
pub const BLUE: Vec3 = [0.126, 0.394, 0.527];
pub const JADE: Vec3 = [0.098, 0.479, 0.428];
pub const PINE: Vec3 = [0.092, 0.317, 0.303];
pub const LEAF: Vec3 = [0.476, 0.621, 0.305];
pub const GOLD: Vec3 = [0.874, 0.623, 0.242];
pub const SUN: Vec3 = [0.988, 0.73, 0.3];
pub const MILK: Vec3 = [0.978, 0.94, 0.83];
pub const CLAY: Vec3 = [0.789, 0.322, 0.207];
pub const LIME: Vec3 = [0.708, 0.76, 0.385];
pub const SAND: Vec3 = [0.907, 0.762, 0.527];
pub const OAK: Vec3 = [0.757, 0.538, 0.328];
pub const BARK: Vec3 = [0.484, 0.293, 0.176];
pub const PLUM: Vec3 = [0.487, 0.204, 0.212];
pub const SKY: Vec3 = [0.496, 0.754, 0.769];
pub const PEACH: Vec3 = [0.957, 0.555, 0.344];
pub const COAL: Vec3 = [0.12, 0.121, 0.129];
pub const MOSS: Vec3 = [0.418, 0.54, 0.417];
pub const RED: Vec3 = [0.827, 0.254, 0.174];
pub const CREAM: Vec3 = [0.947, 0.867, 0.654];
pub const GLASS: Vec3 = [0.44, 0.748, 0.86];
pub const PURPLE: Vec3 = [0.444, 0.375, 0.721];
pub const ICE: Vec3 = [0.751, 0.852, 0.827];
pub const DARK: Vec3 = [0.126, 0.222, 0.265];

/// The centre of a part: three floats, or three integers that stay integers.
pub trait Spot {
    fn json(self) -> Value;
}
impl Spot for Vec3 {
    fn json(self) -> Value {
        json!(self.map(|x| np_round(x, 6)))
    }
}
impl Spot for [i32; 3] {
    fn json(self) -> Value {
        json!(self)
    }
}

/// `box(center, size, tone)`
pub fn cube(c: impl Spot, size: Vec3, tone: Vec3) -> Value {
    json!({"c": c.json(), "size": size.map(|x| np_round(x, 6)), "rgb": tone})
}

/// Sets the rotation of a part, rounded as upstream does. Its zeros keep their sign.
fn spun(mut part: Value, turn: &Mat3) -> Value {
    part["rot"] = json!(turn
        .as_flattened()
        .iter()
        .map(|&x| np_round(x, 7))
        .collect::<Vec<_>>());
    part
}

/// `block(center, size, tone, basis)`
pub fn block(c: impl Spot, size: Vec3, tone: Vec3, turn: Mat3) -> Value {
    spun(cube(c, size, tone), &turn)
}

/// `turn_part`: a profile of `[height, radius]` rows around the part's Y axis.
pub fn turned(
    c: impl Spot,
    profile: Value,
    tone: Vec3,
    turn: Option<Mat3>,
    facets: usize,
) -> Value {
    let column = |k: usize| {
        let rows = profile.as_array().expect("profile rows");
        rows.iter().map(move |row| row[k].as_f64().expect("number"))
    };
    let most = |k| column(k).fold(f64::NEG_INFINITY, f64::max);
    let least = column(0).fold(f64::INFINITY, f64::min);
    let (q, h) = (most(1), most(0) - least);
    let mut part = cube(c, [2. * q, h, 2. * q], tone);
    part["facets"] = json!(facets);
    part["profile"] = profile;
    match turn {
        Some(turn) => spun(part, &turn),
        None => part,
    }
}

/// `cylinder(center, radius, length, tone)`, upright, with 26 facets.
pub fn cylinder(c: impl Spot, r: f64, length: f64, tone: Vec3) -> Value {
    cylinder_n(c, r, length, tone, None, 26)
}

pub fn cylinder_n(
    c: impl Spot,
    r: f64,
    length: f64,
    tone: Vec3,
    turn: Option<Mat3>,
    facets: usize,
) -> Value {
    let h = 0.5 * length;
    turned(
        c,
        json!([[-h, 0.], [-h, r], [h, r], [h, 0.]]),
        tone,
        turn,
        facets,
    )
}

/// `rod(a, b, r, tone)` with 14 facets.
pub fn rod(a: Vec3, b: Vec3, r: f64, tone: Vec3) -> Value {
    rod_n(a, b, r, tone, 14)
}

pub fn rod_n(a: Vec3, b: Vec3, r: f64, tone: Vec3, facets: usize) -> Value {
    let d = sub(b, a);
    let middle = scale(add(a, b), 0.5);
    cylinder_n(middle, r, length(d), tone, Some(align(EY, d)), facets)
}

/// `line(points, r, tone)`: rods from point to point, 10 facets.
pub fn line(points: &[Vec3], r: f64, tone: Vec3) -> Vec<Value> {
    points
        .windows(2)
        .map(|w| rod_n(w[0], w[1], r, tone, 10))
        .collect()
}

/// `disk(center, axis, r, depth, tone)` with 26 facets.
pub fn disk(c: impl Spot, axis: Vec3, r: f64, depth: f64, tone: Vec3) -> Value {
    cylinder_n(c, r, depth, tone, Some(align(EY, unit(axis))), 26)
}

/// `bead(at, r, tone)`: a ball with 20 facets.
pub fn bead(c: impl Spot, r: f64, tone: Vec3) -> Value {
    bead_n(c, r, tone, 1., 20, IDENTITY)
}

/// `bead(at, r, tone, vertical)`: a flattened or stretched ball.
pub fn bead_tall(c: impl Spot, r: f64, tone: Vec3, vertical: f64) -> Value {
    bead_n(c, r, tone, vertical, 20, IDENTITY)
}

pub fn bead_n(c: impl Spot, r: f64, tone: Vec3, vertical: f64, facets: usize, turn: Mat3) -> Value {
    let half = std::f64::consts::PI * 0.5;
    let rows: Vec<[f64; 2]> = super::stats::linspace(-half, half, 13)
        .iter()
        .map(|u| [vertical * r * u.sin(), r * u.cos()].map(|x| np_round(x, 6)))
        .collect();
    turned(c, json!(rows), tone, Some(turn), facets)
}

/// `loop(center, axis, radius, width, depth, tone)`: a ring with 24 facets.
pub fn ring(c: impl Spot, axis: Vec3, r: f64, width: f64, depth: f64, tone: Vec3) -> Value {
    ring_n(c, axis, [r, width, depth], tone, 24)
}

/// A ring of `[radius, width, depth]`.
pub fn ring_n(
    c: impl Spot,
    axis: Vec3,
    [r, width, depth]: [f64; 3],
    tone: Vec3,
    facets: usize,
) -> Value {
    let (i, h) = (r - width, 0.5 * depth);
    turned(
        c,
        json!([[-h, i], [-h, r], [h, r], [h, i], [-h, i]]),
        tone,
        Some(align(EY, axis)),
        facets,
    )
}

/// `vessel(r, h, tone)`
pub fn vessel(r: f64, h: f64, tone: Vec3) -> Vec<Value> {
    vec![
        cylinder([0, 0, 0], r, h, tone),
        ring([0., 0.48 * h, 0.], EY, r + 0.003, 0.006, 0.012, MILK),
    ]
}

/// `plank(a, b, w, d, tone)`: a bar with a flat top from `a` to `b`.
pub fn plank(a: Vec3, b: Vec3, w: f64, d: f64, tone: Vec3) -> Value {
    let axis = unit(sub(b, a));
    let up = if axis[1].abs() < 0.9 { EY } else { EZ };
    block(
        scale(add(a, b), 0.5),
        [w, d, length(sub(b, a))],
        tone,
        aim(axis, up),
    )
}

/// `furniture.table`, with its feet at the origin.
pub fn table(w: f64, d: f64, y: f64) -> Vec<Value> {
    let mut parts = vec![
        cube([0., y - 0.029, 0.], [w, 0.058, d], OAK),
        cube([0., y - 0.074, 0.], [w - 0.084, 0.04, d - 0.036], BARK),
    ];
    for s in [-1., 1.] {
        for v in [-1., 1.] {
            let (x, z) = (s * (w / 2. - 0.08), v * (d / 2. - 0.069));
            parts.push(cube(
                [x, 0.5 * (y - 0.068), z],
                [0.051, y - 0.068, 0.051],
                PINE,
            ));
            parts.push(cube([x, 0.041, z], [0.054, 0.046, 0.054], GOLD));
        }
    }
    parts
}
