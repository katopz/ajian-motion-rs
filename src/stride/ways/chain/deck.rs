//! The roofs under a course: one slab before and one after every obstacle,
//! turned with the route.
use super::{
    line::{Course, Packet},
    track::Stage,
};
use crate::{
    linalg::{mv, np_round, Vec3},
    stride::{
        skill_stairs::steps::{block, environment},
        state::Col,
        vectors::*,
    },
};
use serde_json::{json, Value};

const INK: Vec3 = [0.386, 0.543, 0.514];
const GOLD: Vec3 = [0.855, 0.633, 0.392];
const LINE: Vec3 = [0.719, 0.776, 0.714];
const AIR: Vec3 = [0.584, 0.685, 0.642];

/// A stretch of roof in the frame of its obstacle.
struct Slab {
    from: f64,
    to: f64,
    top: f64,
    /// Whether the near and the far side end in an open edge.
    edges: [bool; 2],
}

/// The side walls that a slab covers, and how deep it reaches.
struct Extent {
    middle: f64,
    width: f64,
    bottom: f64,
}

impl Slab {
    fn parts(&self, e: &Extent, order: usize) -> Vec<Value> {
        let (lo, hi) = (self.from, self.to);
        let (z, depth) = ((lo + hi) * 0.5, hi - lo);
        let (x, width) = (e.middle, e.width);
        let base = (self.top - e.bottom).max(0.164);
        let chalk = if order.is_multiple_of(2) {
            [0.867, 0.857, 0.79]
        } else {
            [0.853, 0.858, 0.788]
        };
        // Neighbours meet at corners: keep their faces from sharing a plane.
        let y = self.top + (order % 6) as f64 * 0.000276;
        let mut out = vec![
            block([x, y - 0.043, z], [width, 0.086, depth], chalk),
            block(
                [x, y - 0.078 - 0.053, z],
                [width - 0.027, 0.106, depth - 0.03],
                INK,
            ),
            block(
                [x, y - 0.125 - 0.5 * base, z],
                [width - 0.039, base, depth - 0.043],
                AIR,
            ),
        ];
        for (side, edge, at) in [(-1., self.edges[0], lo), (1., self.edges[1], hi)] {
            if edge {
                out.push(block(
                    [x, y + 0.001, at - side * 0.066],
                    [width - 0.021, 0.0024, 0.069],
                    GOLD,
                ));
                out.push(block(
                    [x, y - 0.036, at - side * 0.0062],
                    [width - 0.013, 0.076, 0.021],
                    GOLD,
                ));
                for u in [-1., 1.] {
                    out.push(block(
                        [x + u * (width * 0.5 - 0.186), y + 0.001, at - side * 0.152],
                        [0.042, 0.0025, 0.173],
                        GOLD,
                    ));
                }
                if base > 0.458 {
                    let first = -width * 0.5 + 0.298;
                    let count = ((width * 0.5 - 0.018 - first) / 0.822).ceil() as usize;
                    for k in 0..count {
                        out.push(block(
                            [
                                x + first + k as f64 * 0.822,
                                y - 0.163 - base * 0.494,
                                at - side * 0.023,
                            ],
                            [0.03, base * 0.975, 0.032],
                            INK,
                        ));
                    }
                }
            }
            out.push(block(
                [x + side * (width * 0.5 - 0.047), y + 0.00085, z],
                [0.036, 0.0018, depth - 0.003],
                LINE,
            ));
        }
        let n = (depth / 0.86).round_ties_even().max(1.) as usize;
        for k in 1..n {
            out.push(block(
                [x, y + 0.00047, lo + depth / n as f64 * k as f64],
                [width - 0.016, 0.0013, 0.006],
                LINE,
            ));
        }
        out
    }
}

fn flight(count: usize, rise: f64, tread: f64, width: f64) -> Vec<Value> {
    let bottom = (rise * count as f64).min(0.) - 0.715;
    (0..count - 1)
        .flat_map(|i| {
            let y = (i + 1) as f64 * rise;
            let z = (i as f64 + 0.5) * tread;
            let face = z - rise.signum() * (tread * 0.5 - 0.037);
            let cap = if i % 2 == 1 {
                [0.866, 0.866, 0.796]
            } else {
                [0.834, 0.849, 0.775]
            };
            [
                block(
                    [0., (y + bottom) * 0.5 - 0.03, z],
                    [width - 0.019, y - bottom - 0.061, tread - 0.0004],
                    [0.555, 0.679, 0.646],
                ),
                block([0., y - 0.031, z], [width, 0.062, tread], cap),
                block(
                    [0., y + 0.00095, face],
                    [width - 0.012, 0.002, 0.026],
                    [0.744, 0.616, 0.456],
                ),
            ]
        })
        .collect()
}

/// Turn a part with the route.
fn route(part: &Value, p: &Packet) -> Value {
    let vec = |key: &str| -> Vec3 { std::array::from_fn(|i| part[key][i].as_f64().unwrap_or(0.)) };
    let mut out = block(
        add(mv(&ry(p.turn), vec("c")), p.loc),
        vec("size"),
        vec("rgb"),
    );
    let turn = part["turn"].as_f64().unwrap_or(0.) + p.turn;
    if turn != 0. {
        out["turn"] = json!(np_round(turn, 6));
    }
    out
}

/// The slabs of one obstacle, given the path of the body around it.
fn slabs(p: &Packet, near: f64, far: f64) -> Vec<(Slab, bool)> {
    let hi = p.track.action.level;
    let (lip, end, [open_near, open_far]) = match &p.track.action.stage {
        Stage::Ridge { lip, .. } => (*lip, *lip, [false; 2]),
        Stage::Bar(_) => (0., 0., [false; 2]),
        Stage::Void(width) => (0., *width, [true; 2]),
        Stage::Drop => (0., 0., [true, false]),
        Stage::Ladder(_) => (0.132, 0.132, [false, true]),
        Stage::Wall(_) => (0., 0., [false; 2]),
        Stage::Flight { count, tread, .. } => (0., (count - 1) as f64 * tread, [hi < 0., hi > 0.]),
    };
    let level = match p.track.action.stage {
        Stage::Wall(_) => true,
        Stage::Void(_) => false,
        _ => hi == 0.,
    };
    if level {
        let slab = Slab {
            from: near,
            to: far.max(end + 1.62),
            top: 0.,
            edges: [false; 2],
        };
        return vec![(slab, true)];
    }
    let before = Slab {
        from: near,
        to: lip,
        top: 0.,
        edges: [false, open_near],
    };
    let after = Slab {
        from: end,
        to: far.max(end + 1.3),
        top: hi,
        edges: [open_far, false],
    };
    vec![(before, true), (after, false)]
}

pub(super) fn roof(rows: &[Col], a: &Course, width: f64) -> Value {
    let base = a
        .packets
        .iter()
        .map(|p| p.loc[1] + p.track.action.level.min(0.))
        .fold(f64::INFINITY, f64::min)
        - 0.79;
    let last = a.packets.len() - 1;
    let mut parts = Vec::new();
    let mut order = 0;
    for (i, p) in a.packets.iter().enumerate() {
        let from = if i == 0 { 0 } else { a.seams[i - 1].joint };
        let to = if i == last {
            rows.len() - 1
        } else {
            a.seams[i].joint
        };
        let back = ry(-p.turn);
        let path: Vec<Vec3> = rows[from..=to]
            .iter()
            .map(|x| mv(&back, sub([x[0], x[1], x[2]], p.loc)))
            .collect();
        let action = &p.track.action;
        let middle = ((0.5 * (action.begin + action.end)) * a.hz).round_ties_even() as isize
            + p.start
            - from as isize;
        let split = middle.clamp(1, path.len() as isize - 1) as usize;
        let (left, right) = path.split_at(split);
        let near = left.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min)
            - if i == 0 { 1.597 } else { 0.869 };
        let far = right.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max)
            + if i == last { 1.89 } else { 0.87 };
        let slabs = slabs(p, near, far);
        let whole = slabs.len() == 1;
        let mut items = Vec::new();
        for (slab, first) in slabs {
            let part = match (whole, first) {
                (true, _) => &path[..],
                (_, true) => left,
                _ => right,
            };
            let (lo, hi) = part
                .iter()
                .fold((0_f64, 0_f64), |r, p| (r.0.min(p[0]), r.1.max(p[0])));
            let low = (-width * 0.5).min(lo - 1.059);
            let high = (width * 0.5).max(hi + 1.059);
            let extent = Extent {
                middle: (low + high) * 0.5,
                width: high - low,
                bottom: base - p.loc[1],
            };
            items.extend(slab.parts(&extent, order));
            order += 1;
        }
        match &action.stage {
            Stage::Ladder(props) => {
                let hi = action.level;
                for x in [-1.124, 1.124] {
                    items.push(block(
                        [x, 0.5 * hi, 0.128],
                        [0.078, (hi - 0.213).max(0.2), 0.043],
                        INK,
                    ));
                }
                items.extend_from_slice(props);
            }
            Stage::Ridge { parts, .. } | Stage::Bar(parts) | Stage::Wall(parts) => {
                items.extend_from_slice(parts)
            }
            &Stage::Flight { count, rise, tread } => {
                items.extend(flight(count, rise, tread, width))
            }
            Stage::Void(_) | Stage::Drop => {}
        }
        parts.extend(items.iter().map(|part| route(part, p)));
    }
    environment(parts)
}
