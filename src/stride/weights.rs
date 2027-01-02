//! `movement/stride/weights.py`: the fitted parameters in the upstream
//! `model/stride-v1.npz`, embedded byte for byte and decoded once.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

static MODEL: &[u8] = include_bytes!("../../assets/model/stride-v1.npz");

/// A C-order array. `complex64` fields carry a trailing `[re, im]` axis.
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl Array {
    pub fn len0(&self) -> usize {
        self.shape[0]
    }

    /// Entry `i` of the first axis, flattened.
    pub fn row(&self, i: usize) -> &[f64] {
        let w = self.data.len() / self.shape[0];
        &self.data[i * w..(i + 1) * w]
    }
}

#[derive(Default)]
pub struct Group {
    arrays: HashMap<String, Array>,
    texts: HashMap<String, Vec<String>>,
}

impl Group {
    pub fn arr(&self, field: &str) -> &Array {
        self.arrays
            .get(field)
            .unwrap_or_else(|| panic!("stride weights: no array {field}"))
    }

    pub fn vec(&self, field: &str) -> &[f64] {
        &self.arr(field).data
    }

    pub fn text(&self, field: &str) -> &[String] {
        self.texts
            .get(field)
            .unwrap_or_else(|| panic!("stride weights: no names {field}"))
    }
}

/// `weights.group(name)`.
pub fn group(name: &str) -> &'static Group {
    static GROUPS: OnceLock<HashMap<String, Group>> = OnceLock::new();
    #[cfg(feature = "skills-move")]
    if let Some(table) = move_table(name) {
        return table;
    }
    let groups = GROUPS.get_or_init(|| parse(MODEL, None));
    groups
        .get(name)
        .unwrap_or_else(|| panic!("stride weights: no group {name}"))
}

fn u16le(b: &[u8], at: usize) -> usize {
    u16::from_le_bytes([b[at], b[at + 1]]) as usize
}

fn u32le(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

#[cfg(feature = "skills-move")]
fn move_table(name: &str) -> Option<&'static Group> {
    macro_rules! table {
        ($path:literal) => {{
            static TABLE: OnceLock<Group> = OnceLock::new();
            TABLE.get_or_init(|| {
                let bytes = include_bytes!(concat!("../../assets/skills65/models/", $path, ".npz"));
                parse(bytes, Some(name))
                    .remove(name)
                    .expect("embedded move table")
            })
        }};
    }
    Some(match name {
        #[cfg(feature = "skills-obstacle")]
        "wall_release" => table!("WallRelease/frame"),
        #[cfg(feature = "skills-obstacle")]
        "entry_pass" => table!("EntryGate/passing"),
        #[cfg(any(
            feature = "skills-ways",
            feature = "skills-freight",
            feature = "skills-solo"
        ))]
        "redirect" => table!("M9/transition"),
        #[cfg(any(
            feature = "skills-ways",
            feature = "skills-freight",
            feature = "skills-solo"
        ))]
        "sole_lift" => table!("Join/sole"),
        #[cfg(feature = "skills-ways")]
        "line_registration" => table!("Join/registration"),
        #[cfg(feature = "skills-ways")]
        "line_pace" => table!("Join/pace"),
        #[cfg(feature = "skills-ways")]
        "restart" => table!("M10/restart"),
        #[cfg(feature = "skills-interaction")]
        "door" => table!("I4/door"),
        #[cfg(feature = "skills-interaction")]
        "slide" => table!("I4/slide"),
        #[cfg(feature = "skills-interaction")]
        "flats" => table!("I3/flats"),
        #[cfg(any(
            feature = "skills-seating",
            feature = "skills-daily",
            feature = "skills-solo"
        ))]
        "seat" => table!("I5/seat"),
        #[cfg(any(
            feature = "skills-seating",
            feature = "skills-daily",
            feature = "skills-solo"
        ))]
        "seat_support" => table!("I5/seat_support"),
        #[cfg(any(
            feature = "skills-seating",
            feature = "skills-daily",
            feature = "skills-solo"
        ))]
        "seat_prepare" => table!("I5/prepare"),
        #[cfg(any(feature = "skills-labor", feature = "skills-freight"))]
        "lift" => table!("I3/lift"),
        #[cfg(any(feature = "skills-labor", feature = "skills-freight"))]
        "burden" => table!("I3/burden"),
        #[cfg(feature = "skills-seating")]
        "rise" => table!("Climb/drive"),
        #[cfg(feature = "skills-seating")]
        "footbar" => table!("I5/footbar"),
        #[cfg(feature = "skills-seating")]
        "transfer" => table!("I5/transfer"),
        #[cfg(feature = "skills-seating")]
        "knee_pole" => table!("I5/knee_pole"),
        #[cfg(feature = "skills-yard")]
        "strokes" => table!("I6/strokes"),
        #[cfg(feature = "skills-yard")]
        "earth" => table!("I6/earth"),
        #[cfg(any(
            feature = "skills-yard",
            feature = "skills-daily",
            feature = "skills-solo"
        ))]
        "handrail" => table!("I6/handrail"),
        #[cfg(feature = "skills-yard")]
        "whole_body" => table!("I6/whole115"),
        #[cfg(feature = "skills-yard")]
        "cloth" => table!("I7/cloth"),
        #[cfg(feature = "skills-pickup")]
        "hands" => table!("I1/hands"),
        #[cfg(feature = "skills-pickup")]
        "pick_reach" => table!("I1/reach"),
        #[cfg(feature = "skills-pickup")]
        "shelf" => table!("I1/shelf"),
        #[cfg(feature = "skills-pickup")]
        "pass" => table!("I2/response"),
        #[cfg(feature = "skills-pickup")]
        "stable" => table!("I8/stable"),
        #[cfg(feature = "skills-pickup")]
        "turn_support" => table!("M8/support"),
        #[cfg(feature = "skills-pickup")]
        "turn_upper" => table!("M8/upper"),
        #[cfg(feature = "skills-pickup")]
        "turn_lift" => table!("M8/lift"),
        #[cfg(feature = "skills-traversal")]
        "support" => table!("S3/support"),
        #[cfg(feature = "skills-traversal")]
        "replant" => table!("Settle/replant"),
        #[cfg(feature = "skills-traversal")]
        "swing" => table!("Settle/swing"),
        #[cfg(feature = "skills-air")]
        "launch" => table!("S1/launch"),
        #[cfg(feature = "skills-air")]
        "clear" => table!("S2/clear"),
        #[cfg(feature = "skills-air")]
        "rung" => table!("S4/rung"),
        "low_transfer" => table!("S6/transfer"),
        "low_hold" => table!("S6/hold"),
        "low_cycle" => table!("S6/cycle"),
        "react" => table!("S5/react"),
        "misstep" => table!("S5/misstep"),
        "free_arm" => table!("Settle/free_arm"),
        "impulse" => table!("Settle/impulse"),
        "cover_response" => table!("S7/response"),
        "cover_event" => table!("S7/event"),
        "cover_guard" => table!("S7/guard"),
        "side" => table!("M3/side"),
        "side-upper" => table!("M3/side-upper"),
        "terrain" => table!("M6/terrain"),
        "strength" => table!("M6/strength"),
        "wave" => table!("M6/wave"),
        "step-life" => table!("M7/step-life"),
        #[cfg(feature = "skills-steps")]
        "stair_carry" => table!("StairCarry/response"),
        #[cfg(feature = "skills-steps")]
        "step_reverse" => table!("M7/step-reverse"),
        #[cfg(feature = "skills-steps")]
        "run_carriage" => table!("M7/run-carriage"),
        #[cfg(feature = "skills-steps")]
        "free_posture" => table!("M7/free-posture"),
        "steps" => table!("M7/steps"),
        "pivot" => table!("M3/pivot"),
        "pivot-upper" => table!("M3/pivot-upper"),
        _ => return None,
    })
}

fn parse(zip: &[u8], group: Option<&str>) -> HashMap<String, Group> {
    let end = (0..=zip.len() - 22)
        .rev()
        .find(|&i| zip[i..].starts_with(b"PK\x05\x06"))
        .expect("zip directory");
    let mut at = u32le(zip, end + 16);
    let mut members = Vec::new();
    for _ in 0..u16le(zip, end + 10) {
        let (method, packed, size) = (
            u16le(zip, at + 10),
            u32le(zip, at + 20),
            u32le(zip, at + 24),
        );
        let (name_len, extra, comment) = (
            u16le(zip, at + 28),
            u16le(zip, at + 30),
            u16le(zip, at + 32),
        );
        let local = u32le(zip, at + 42);
        let name = std::str::from_utf8(&zip[at + 46..at + 46 + name_len]).expect("member name");
        let start = local + 30 + u16le(zip, local + 26) + u16le(zip, local + 28);
        let body = &zip[start..start + packed];
        members.push((name, method, body, size));
        at += 46 + name_len + extra + comment;
    }
    let mut groups: HashMap<String, Group> = HashMap::new();
    for ((name, ..), raw) in members.iter().zip(unpack(&members)) {
        let key = name.trim_end_matches(".npy");
        let (g, field) = match group {
            Some(g) => (g, key),
            None => key.split_once('/').expect("group/field"),
        };
        read_npy(&raw, field, groups.entry(g.to_string()).or_default());
    }
    groups
}

/// Every member's bytes, largest first over a few threads: this is most of what
/// a single clip on the command line costs.
fn unpack(members: &[(&str, usize, &[u8], usize)]) -> Vec<Vec<u8>> {
    let one = |i: usize| {
        let (name, method, body, size) = members[i];
        let raw = match method {
            0 => body.to_vec(),
            8 => crate::inflate::inflate(body, size),
            m => panic!("zip method {m}"),
        };
        assert_eq!(raw.len(), size, "member {name}");
        raw
    };
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(members[i].3));
    let next = AtomicUsize::new(0);
    let work = || {
        let mine = || order.get(next.fetch_add(1, Ordering::Relaxed));
        std::iter::from_fn(mine).map(|&i| (i, one(i))).collect()
    };
    let mut out = vec![Vec::new(); members.len()];
    std::thread::scope(|s| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
        // A platform without threads leaves all of it to this one.
        let others: Vec<_> = (1..threads)
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(s, work).ok())
            .collect();
        let mut done: Vec<(usize, Vec<u8>)> = work();
        for other in others {
            done.extend(other.join().expect("unpack"));
        }
        for (i, raw) in done {
            out[i] = raw;
        }
    });
    out
}

fn read_npy(raw: &[u8], field: &str, into: &mut Group) {
    assert!(raw.starts_with(b"\x93NUMPY\x01"), "npy v1 member");
    let body = 10 + u16le(raw, 8);
    let header = std::str::from_utf8(&raw[10..body]).expect("npy header");
    let column_major = header.contains("'fortran_order': True");
    let quoted = |key: &str| header.split_once(key).expect(key).1;
    let descr = quoted("'descr': '").split('\'').next().unwrap();
    let shape: Vec<usize> = quoted("'shape': (")
        .split(')')
        .next()
        .unwrap()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let data = &raw[body..];
    let floats = |shape: Vec<usize>, data: Vec<f64>| {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{field}");
        Array { shape, data }
    };
    let f32s = || {
        let words = data.as_chunks::<4>().0.iter();
        words
            .map(|c| f32::from_le_bytes(*c) as f64)
            .collect::<Vec<_>>()
    };
    match descr {
        "<f8" | "<f4" => {
            let mut v = if descr == "<f4" {
                f32s()
            } else {
                data.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes(*c))
                    .collect()
            };
            if column_major {
                let &[rows, cols] = shape.as_slice() else {
                    panic!("expected a two-dimensional basis")
                };
                v = (0..v.len())
                    .map(|i| v[(i % cols) * rows + i / cols])
                    .collect();
            }
            into.arrays.insert(field.into(), floats(shape, v));
        }
        "|b1" => {
            assert!(!column_major || shape.len() < 2, "expected row-major mask");
            let values = data.iter().map(|&b| f64::from(b != 0)).collect();
            into.arrays.insert(field.into(), floats(shape, values));
        }
        "<i4" => {
            let v = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f64::from(i32::from_le_bytes(*c)))
                .collect();
            into.arrays.insert(field.into(), floats(shape, v));
        }
        "<c8" => {
            let mut shape = shape;
            shape.push(2);
            into.arrays.insert(field.into(), floats(shape, f32s()));
        }
        d if d.starts_with("<U") => {
            let width: usize = d[2..].parse().expect("text width");
            let names = data
                .chunks_exact(4 * width)
                .map(|c| {
                    let letters = c.as_chunks::<4>().0.iter();
                    letters
                        .filter_map(|u| char::from_u32(u32::from_le_bytes(*u)))
                        .filter(|c| *c != '\0')
                        .collect()
                })
                .collect();
            into.texts.insert(field.into(), names);
        }
        d => panic!("dtype {d}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_group_reads_whole() {
        assert_eq!(group("walk").text("channels").len(), 50);
        assert_eq!(group("drive").arr("coeff").shape, [16, 7, 15, 36]);
        assert_eq!(group("quiet").arr("modes").shape, [10, 25, 7, 2]);
        assert_eq!(group("arms").vec("digits")[..2], [0.095, 0.185]);
        assert_eq!(group("predict").arr("detail.4.weight").shape, [750, 192]);
    }
}

#[cfg(all(test, feature = "skills-steps"))]
#[test]
fn stair_carry_reads_column_major_float32_by_row() {
    let a = group("stair_carry").arr("excursion");
    assert_eq!(a.shape, [15, 13]);
    assert_eq!(
        &a.row(0)[..3],
        &[0.2537790536880493, 0.12956063449382782, 0.12886299192905426]
    );
}
