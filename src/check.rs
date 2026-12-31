//! `movement/check.py` — measure a finished clip against the floor and
//! against gravity, and name the times to watch.
//!
//! The feet are the only support counted, so a clip that rests on a seat or a
//! hand reads as out of balance.

use crate::assets;
use crate::format::AjianError;
use crate::input;
use crate::linalg::{mul_mat, mv, np_sum, tr, unit, Mat3, Vec3};
use crate::rig::{self, Rig};
use serde_json::{json, Map, Value};
use std::f64::consts::PI;

const G: f64 = 9.81;
/// A resting sole point stays this close to the level it stands on, metres.
const TOUCH: f64 = 0.004;
// Each limit is where a line of the report starts to name a time.
/// Metres a sole point travels along the floor during one plant.
const SLIDE: f64 = 0.01;
/// Metres a sole point sinks below the level the feet stand on.
const DIP: f64 = 0.01;
/// Metres a joint sits from the path its four neighbouring frames trace.
const POP: f64 = 0.01;
/// Times the usual distance around a frame before it counts as a pop.
const ALONE: f64 = 4.0;
/// Degrees a digit joint turns from its straight rest pose.
const FOLD: f64 = 120.0;
/// Degrees a palm swings before its digit bases are compared with it.
const PALM_TURN: f64 = 20.0;
const FOLLOW_RATIO: f64 = 0.30;
/// Downward pull on the mass centre, in g.
const FALL: f64 = 1.3;
/// Body weights on the feet.
const LOAD: f64 = 5.0;
/// Friction the feet need.
const GRIP: f64 = 1.0;
/// Metres the pressure point may leave the sole points.
const LEAN: f64 = 0.05;
/// Seconds over which forces are read, and the least time out of balance.
const SPAN: f64 = 0.1;
/// Seconds without a change of contact, both ways, that count as standing.
const STILL: f64 = 0.3;
const SOLES: [&str; 6] = [
    "leftFoot heel",
    "leftFoot ball",
    "leftFoot toe",
    "rightFoot heel",
    "rightFoot ball",
    "rightFoot toe",
];
/// Heel and ball of each foot. The toe tips only widen the support.
const FIRM: [usize; 4] = [0, 1, 3, 4];
/// Left and right hand joints.
const HANDS: [usize; 2] = [9, 35];

type Run = (usize, usize);

/// `rig.sole` plus the tip of the toes, per foot.
fn soles(p: &[Vec3; 87], d: &[Mat3; 87], rig: &Rig) -> [Vec3; 6] {
    let foot = |w: usize| {
        let [heel, ball] = rig::sole(p, d, w, rig);
        let tip = [0.0, -rig.t[w + 1][1] + 0.002, 0.06];
        [heel, ball, add(p[w + 1], mv(&d[w + 1], tip))]
    };
    let ([a, b, c], [d, e, f]) = (foot(71), foot(85));
    [a, b, c, d, e, f]
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|c| a[c] + b[c])
}

/// A tracked point: a joint, or the end site past a joint without children.
struct Marker<'a> {
    name: &'a str,
    joint: usize,
    tip: Option<Vec3>,
}

/// The end sites follow the BVH export.
fn markers(rig: &Rig) -> Vec<Marker<'_>> {
    let mut out = Vec::new();
    for (name, &joint) in rig.names.iter().zip(&rig.ids) {
        out.push(Marker {
            name,
            joint,
            tip: None,
        });
        if !rig.ids.iter().any(|&i| rig.par[i] == joint as i32) {
            let tip = match joint {
                5 => [0.0, 0.14, 0.0],
                72 | 86 => [0.0, 0.0, 0.06],
                _ => unit(rig::vec(rig, joint)).map(|c| c * 0.017),
            };
            out.push(Marker {
                name,
                joint,
                tip: Some(tip),
            });
        }
    }
    out
}

/// The `[start, end)` stretches where the mask holds.
fn runs(mask: impl IntoIterator<Item = bool>) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    let mut open = false;
    for (i, on) in mask.into_iter().enumerate() {
        match (open, on) {
            (false, true) => out.push((i, i + 1)),
            (true, true) => out.last_mut().expect("an open run").1 = i + 1,
            _ => {}
        }
        open = on;
    }
    out
}

/// The first index of the largest value.
fn argmax(x: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, v) in x.into_iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0
}

fn peak(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// Python `round(x, digits)`: the decimal nearest to the exact value.
fn py_round(x: f64, digits: usize) -> f64 {
    format!("{x:.digits$}").parse().expect("a decimal")
}

/// `round(x)` for a frame count; the callers cap it at the clip length.
fn py_round_int(x: f64) -> usize {
    x.round_ties_even().min(1e9) as usize
}

/// `scipy.ndimage.median_filter` along time, odd window, edges repeated.
fn median<T: Copy>(x: &[T], radius: usize, order: impl Fn(&T, &T) -> std::cmp::Ordering) -> Vec<T> {
    let last = x.len() as isize - 1;
    let mut window = Vec::with_capacity(2 * radius + 1);
    (0..=last)
        .map(|i| {
            window.clear();
            window.extend(
                (i - radius as isize..=i + radius as isize).map(|k| x[k.clamp(0, last) as usize]),
            );
            *window.select_nth_unstable_by(radius, &order).1
        })
        .collect()
}

/// `mask` widened by `radius` frames each way.
fn near(mask: &[bool], radius: usize) -> Vec<bool> {
    let mut out = vec![false; mask.len()];
    for (i, _) in mask.iter().enumerate().filter(|(_, on)| **on) {
        out[i.saturating_sub(radius)..(i + radius + 1).min(mask.len())].fill(true);
    }
    out
}

/// `np.percentile(x, 5)`.
fn fifth_percentile(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    let at = (x.len() - 1) as f64 * (5.0 / 100.0);
    let i = at.floor() as usize;
    let (a, b) = (x[i], x[(i + 1).min(x.len() - 1)]);
    let t = at - i as f64;
    if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    }
}

/// Distance from a point to the convex outline of the corners, zero inside.
fn outside(point: [f64; 2], corners: impl Iterator<Item = [f64; 2]>) -> f64 {
    let mut corners: Vec<[f64; 2]> = corners
        .map(|c| c.map(|v| crate::linalg::np_round(v, 6)))
        .collect();
    corners.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    corners.dedup();
    let turn = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    };
    let outline = hull(&corners, turn);
    let edges: Vec<([f64; 2], [f64; 2])> = if outline.len() > 2 {
        let edges: Vec<_> = (0..outline.len())
            .map(|i| (outline[i], outline[(i + 1) % outline.len()]))
            .collect();
        if edges.iter().all(|(a, b)| turn(*a, *b, point) >= 0.0) {
            return 0.0;
        }
        edges
    } else {
        // Corners on one line are sorted along it.
        vec![(corners[0], corners[corners.len() - 1])]
    };
    edges
        .into_iter()
        .map(|(a, b)| {
            let edge = [b[0] - a[0], b[1] - a[1]];
            let reach = (point[0] - a[0]) * edge[0] + (point[1] - a[1]) * edge[1];
            let along =
                (reach / f64::max(edge[0] * edge[0] + edge[1] * edge[1], 1e-12)).clamp(0.0, 1.0);
            let gap = [
                a[0] + along * edge[0] - point[0],
                a[1] + along * edge[1] - point[1],
            ];
            (gap[0] * gap[0] + gap[1] * gap[1]).sqrt()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Counter-clockwise convex outline of sorted points; fewer than three when
/// they share a line to rounding, as Qhull judges it.
fn hull(points: &[[f64; 2]], turn: impl Fn([f64; 2], [f64; 2], [f64; 2]) -> f64) -> Vec<[f64; 2]> {
    const FLAT: f64 = 1e-15;
    let chain = |points: &mut dyn Iterator<Item = [f64; 2]>| {
        let mut out: Vec<[f64; 2]> = Vec::new();
        for p in points {
            while out.len() > 1 && turn(out[out.len() - 2], out[out.len() - 1], p) <= FLAT {
                out.pop();
            }
            out.push(p);
        }
        out.pop();
        out
    };
    let mut out = chain(&mut points.iter().copied());
    out.extend(chain(&mut points.iter().rev().copied()));
    out
}

struct Follow {
    gap: f64,
    from: usize,
    to: usize,
    palm: f64,
    digits: f64,
}

/// The most pronounced interval where this palm swings and its digits stay.
///
/// World orientations are compared over several durations; one pointing finger
/// or a purposeful curl does not count.
fn hand_follow(d: &[[Mat3; 87]], hand: usize, dt: f64) -> Option<Follow> {
    let n = d.len();
    let turned = |j: usize, i: usize, k: usize| {
        let delta = mul_mat(&tr(&d[i][j]), &d[i + k][j]);
        let trace = delta[0][0] + delta[1][1] + delta[2][2];
        ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos() * (180.0 / PI)
    };
    let mut steps: Vec<usize> = [0.12, 0.24, 0.36, 0.60, 0.90]
        .map(|s| py_round_int(s / dt).max(1))
        .to_vec();
    steps.dedup();
    let mut worst: Option<Follow> = None;
    for k in steps.into_iter().filter(|k| *k < n) {
        let mut hit: Option<Follow> = None;
        for i in 0..n - k {
            let palm = turned(hand, i, k);
            if palm < PALM_TURN {
                continue;
            }
            let mut bases = [1, 4, 7, 10, 13].map(|b| turned(hand + b, i, k));
            bases.sort_by(f64::total_cmp);
            let digits = bases[2];
            if digits <= palm * FOLLOW_RATIO && hit.as_ref().is_none_or(|h| palm - digits > h.gap) {
                hit = Some(Follow {
                    gap: palm - digits,
                    from: i,
                    to: i + k,
                    palm,
                    digits,
                });
            }
        }
        if let Some(h) = hit {
            if worst.as_ref().is_none_or(|w| h.gap > w.gap) {
                worst = Some(h);
            }
        }
    }
    worst
}

/// `savgol_filter(x, window, 3)` and its second derivative at an inner frame.
struct Savgol {
    value: Vec<f64>,
    curve: Vec<f64>,
}

impl Savgol {
    fn new(window: usize, dt: f64) -> Savgol {
        let half = (window / 2) as i64;
        let power = |p: u32| {
            (-half..=half)
                .map(|i| (i as f64).powi(p as i32))
                .sum::<f64>()
        };
        let (s0, s2, s4) = (window as f64, power(2), power(4));
        let det = s0 * s4 - s2 * s2;
        let taps = |f: &dyn Fn(f64) -> f64| (-half..=half).map(|i| f((i * i) as f64)).collect();
        Savgol {
            value: taps(&|sq| (s4 - s2 * sq) / det),
            curve: taps(&|sq| 2.0 * (s0 * sq - s2) / det / (dt * dt)),
        }
    }

    fn at(taps: &[f64], x: &[Vec3], i: usize) -> Vec3 {
        let first = i - taps.len() / 2;
        std::array::from_fn(|c| {
            taps.iter()
                .zip(&x[first..])
                .map(|(w, row)| w * row[c])
                .sum()
        })
    }
}

/// `np.polyfit(t, y, 2)[0]` over evenly spaced samples.
fn quadratic(y: &[f64], dt: f64) -> f64 {
    let n = y.len() as f64;
    let basis = |i: usize| {
        let x = i as f64 - (n - 1.0) / 2.0;
        x * x - (n * n - 1.0) / 12.0
    };
    let (mut top, mut norm) = (0.0, 0.0);
    for (i, y) in y.iter().enumerate() {
        top += basis(i) * y;
        norm += basis(i) * basis(i);
    }
    top / norm / (dt * dt)
}

/// The clip under test, and what has been found in it so far.
struct Findings {
    dt: f64,
    rows: Vec<Map<String, Value>>,
}

impl Findings {
    fn at(&self, i: usize) -> f64 {
        py_round(i as f64 * self.dt, 3)
    }

    fn note(&mut self, kind: &str, i: usize, value: f64, text: String) -> &mut Map<String, Value> {
        let row = json!({
            "kind": kind, "at": self.at(i), "value": py_round(value, 4), "text": text,
        });
        let Value::Object(row) = row else {
            unreachable!("a literal object")
        };
        self.rows.push(row);
        self.rows.last_mut().expect("just pushed")
    }
}

/// `np.asarray(track['poses'], float)` with this module's shape rule.
fn clip_rows(track: &Value) -> Result<Vec<Vec<f64>>, AjianError> {
    let refused = || AjianError::Message("Expected nine or more finite 207-value rows".into());
    match input::poses(input::field(track, "poses")?) {
        Ok(rows) if rows.len() >= 9 => Ok(rows),
        Ok(_) | Err(AjianError::ResampleShape) => Err(refused()),
        Err(e) => Err(e),
    }
}

/// `sorted(track['props'])` when it is truthy.
fn prop_names(track: &Value) -> Result<Option<Vec<String>>, AjianError> {
    let names: Option<Vec<String>> = match track.get("props") {
        None | Some(Value::Null | Value::Bool(false)) => return Ok(None),
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => return Ok(None),
        Some(Value::Object(props)) => Some(props.keys().cloned().collect()),
        Some(Value::String(s)) => Some(s.chars().map(String::from).collect()),
        Some(Value::Array(items)) => items.iter().map(|v| v.as_str().map(String::from)).collect(),
        Some(_) => None,
    };
    let mut names = names.ok_or(AjianError::WrongType("named props"))?;
    names.sort_unstable();
    Ok((!names.is_empty()).then_some(names))
}

/// `measure` — the finished track's numbers and findings, in report order.
pub fn measure(track: &Value) -> Result<Value, AjianError> {
    let x = clip_rows(track)?;
    let n = x.len();
    let seconds = input::float(input::field(track, "duration")?)?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(AjianError::Message(
            "Expected a finite positive duration".into(),
        ));
    }
    let dt = seconds / (n - 1) as f64;
    if dt <= 0.0 || !(1.0 / dt).is_finite() {
        return Err(AjianError::Message("Invalid frame duration".into()));
    }
    let rig = assets::rig();
    let body: Vec<Vec3> = x.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let quats: Vec<[f64; 4]> = x
        .iter()
        .flat_map(|r| r[3..].as_chunks::<4>().0.iter().copied())
        .collect();
    if quats.iter().any(|q| q.iter().all(|c| *c == 0.0)) {
        return Err(AjianError::ZeroQuaternion);
    }
    let rig::Frames { p, d } = rig::unpack(rig, &body, &quats);
    let sole: Vec<[Vec3; 6]> = p.iter().zip(&d).map(|(p, d)| soles(p, d, rig)).collect();
    // The toe tips pass a few millimetres under the others at push-off, so the
    // level is read from heel and ball.
    let firm_low = |s: &[Vec3; 6]| FIRM.iter().map(|&k| s[k][1]).fold(f64::INFINITY, f64::min);
    let level = fifth_percentile(sole.iter().map(firm_low).collect());
    let down: Vec<[bool; 6]> = sole
        .iter()
        .map(|s| s.map(|point| point[1] < level + TOUCH))
        .collect();
    let grounded: Vec<bool> = down.iter().map(|d| d.contains(&true)).collect();
    let mut found = Findings {
        dt,
        rows: Vec::new(),
    };

    // Floor. A planted heel or ball should neither travel nor sink.
    let travel = |i: usize, k: usize| {
        let (a, b) = (sole[i][k], sole[i + 1][k]);
        let (x, z) = (b[0] - a[0], b[2] - a[2]);
        (x * x + z * z).sqrt()
    };
    let mut plants: Vec<(f64, usize, usize, usize)> = Vec::new();
    for k in FIRM {
        for (a, b) in runs(down.iter().map(|d| d[k])) {
            let steps: Vec<f64> = (a..b - 1).map(|i| travel(i, k)).collect();
            plants.push((np_sum(&steps) + 0.0, k, a, b));
        }
    }
    plants.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then((b.1, b.2, b.3).cmp(&(a.1, a.2, a.3)))
    });
    let slide = plants.first().map_or(0.0, |p| p.0);
    for &(s, k, a, b) in plants.iter().take_while(|p| p.0 >= SLIDE) {
        let worst = a + argmax((a..b - 1).map(|i| travel(i, k)));
        let text = format!(
            "{} travels {:.1} cm along the floor while down from {:.2} to {:.2} s",
            SOLES[k],
            s * 100.0,
            a as f64 * dt,
            (b - 1) as f64 * dt
        );
        let span = json!([found.at(a), found.at(b - 1)]);
        let row = found.note("slide", worst, s, text);
        row.insert("part".into(), json!(SOLES[k]));
        row.insert("span".into(), span);
    }
    let dip = f64::max(
        0.0,
        level - sole.iter().map(firm_low).fold(f64::INFINITY, f64::min),
    );
    if dip >= DIP {
        let depths = sole.iter().flat_map(|s| FIRM.map(|k| -s[k][1]));
        let at = argmax(depths);
        let part = SOLES[FIRM[at % 4]];
        let text = format!(
            "{part} sinks {:.1} cm below the level the feet stand on",
            dip * 100.0
        );
        found
            .note("dip", at / 4, dip, text)
            .insert("part".into(), json!(part));
    }

    // Pops. How far a frame sits from the cubic through the two frames before
    // it and the two after. A landing or a push-off bends a leg's path for
    // real, so legs are left out for a twentieth of a second around a change
    // of contact that lasts.
    let markers = markers(rig);
    let mut off = vec![vec![0.0f64; n]; markers.len()];
    for (off, m) in off.iter_mut().zip(&markers) {
        let q: Vec<Vec3> = p
            .iter()
            .zip(&d)
            .map(|(p, d)| match m.tip {
                None => p[m.joint],
                Some(tip) => add(p[m.joint], mv(&d[m.joint], tip)),
            })
            .collect();
        for i in 2..n - 2 {
            let miss: Vec3 = std::array::from_fn(|c| {
                -q[i - 2][c] + 4.0 * q[i - 1][c] - 6.0 * q[i][c] + 4.0 * q[i + 1][c] - q[i + 2][c]
            });
            off[i] = (miss[0] * miss[0] + miss[1] * miss[1] + miss[2] * miss[2]).sqrt() / 6.0;
        }
    }
    let around = ((n - 1) / 2).min(py_round_int(0.125 / dt));
    let usual: Vec<Vec<f64>> = off
        .iter()
        .map(|o| median(o, around, f64::total_cmp))
        .collect();
    let lasting: Vec<Vec<bool>> = (0..6)
        .map(|k| {
            let contact: Vec<bool> = down.iter().map(|d| d[k]).collect();
            median(&contact, 2, bool::cmp)
        })
        .collect();
    let radius = ((n - 1) / 2).min(py_round_int(0.05 / dt).max(2));
    for (side, points) in [("left", 0..3), ("right", 3..6)] {
        let landing: Vec<bool> = (0..n)
            .map(|i| i > 0 && points.clone().any(|k| lasting[k][i] != lasting[k][i - 1]))
            .collect();
        let near = near(&landing, radius);
        for (off, m) in off.iter_mut().zip(&markers) {
            let part = m.name.strip_prefix(side);
            if matches!(part, Some("UpperLeg" | "LowerLeg" | "Foot" | "Toes")) {
                for (o, _) in off.iter_mut().zip(&near).filter(|(_, near)| **near) {
                    *o = 0.0;
                }
            }
        }
    }
    let alone = |i: usize, j: usize| {
        if off[j][i] >= ALONE * usual[j][i] {
            off[j][i]
        } else {
            0.0
        }
    };
    let tallest: Vec<f64> = (0..n)
        .map(|i| peak((0..markers.len()).map(|j| alone(i, j))))
        .collect();
    let pop = peak(tallest.iter().copied());
    for (a, b) in runs(tallest.iter().map(|v| *v >= POP)) {
        let i = a + argmax(tallest[a..b].iter().copied());
        let j = argmax((0..markers.len()).map(|j| alone(i, j)));
        let name = markers[j].name;
        let text = format!(
            "{name} sits {:.1} cm from the path its neighbouring frames trace",
            off[j][i] * 100.0
        );
        found
            .note("pop", i, off[j][i], text)
            .insert("part".into(), json!(name));
    }

    // Digits. Nothing folds a finger much past a right angle, so more means it
    // was left behind by the hand.
    let digits: Vec<usize> = (0..51)
        .filter(|&c| {
            ["Index", "Middle", "Ring", "Little", "Thumb"]
                .iter()
                .any(|w| rig.names[c].contains(w))
        })
        .collect();
    let folds: Vec<f64> = (0..n)
        .flat_map(|i| digits.iter().map(move |&c| 51 * i + c))
        .map(|at| {
            let [x, y, z, w] = crate::scipy_rot::from_quat(quats[at]);
            2.0 * (x * x + y * y + z * z).sqrt().atan2(w.abs()) * (180.0 / PI)
        })
        .collect();
    let at = argmax(folds.iter().copied());
    let fold = folds[at];
    if fold >= FOLD {
        let name = &rig.names[digits[at % digits.len()]];
        let text = format!("{name} turns {fold:.0} degrees from its rest pose");
        found
            .note("fingers", at / digits.len(), fold, text)
            .insert("part".into(), json!(name));
    }
    for hand in HANDS {
        let Some(f) = hand_follow(&d, hand, dt) else {
            continue;
        };
        let name = &rig.names[rig.ids.iter().position(|&i| i == hand).expect("a hand")];
        let text = format!(
            "{name} turns {:.1} degrees but its finger bases turn only {:.1} (median) \
             from {:.2} to {:.2} s",
            f.palm,
            f.digits,
            f.from as f64 * dt,
            f.to as f64 * dt
        );
        let span = json!([found.at(f.from), found.at(f.to)]);
        let row = found.note("follow", f.to, f.gap, text);
        row.insert("part".into(), json!(name));
        row.insert("span".into(), span);
        row.insert("palm".into(), json!(py_round(f.palm, 3)));
        row.insert("digits".into(), json!(py_round(f.digits, 3)));
    }

    // Gravity. The mass centre obeys the push of the floor and the pull of the
    // earth, whatever the limbs do.
    let odd = if n % 2 == 1 { n } else { n - 1 };
    let window = odd.min((2 * py_round_int(SPAN / 2.0 / dt) + 1).max(5));
    let inner = window / 2..n - window / 2;
    let centre: Vec<Vec3> = p
        .iter()
        .zip(&d)
        .map(|(p, d)| rig::mass_estimate(p, d))
        .collect();
    match dt * dt {
        f64::INFINITY => return Err(AjianError::PowOverflow),
        0.0 => return Err(AjianError::ZeroDivision),
        _ => {}
    }
    let taps = Savgol::new(window, dt);
    let acc: Vec<Vec3> = (0..n)
        .map(|i| {
            if inner.contains(&i) {
                Savgol::at(&taps.curve, &centre, i)
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let drop: Vec<f64> = acc.iter().map(|a| 0.0 - a[1] / G).collect();
    let lift: Vec<f64> = drop.iter().map(|d| 1.0 - d).collect();
    let fall = peak(drop.iter().copied());
    for (a, b) in runs(drop.iter().map(|v| *v >= FALL)) {
        let i = a + argmax(drop[a..b].iter().copied());
        let text = format!("the mass centre is pulled down at {:.1} g", drop[i]);
        found.note("fall", i, drop[i], text);
    }
    let air: Vec<Run> = runs(grounded.iter().map(|g| !g))
        .into_iter()
        .filter(|(a, b)| b - a >= 5 && *a > 0 && *b < n)
        .collect();
    let flight = (!air.is_empty()).then(|| {
        let falls: Vec<f64> = air
            .iter()
            .map(|&(a, b)| {
                let height: Vec<f64> = centre[a..b].iter().map(|c| c[1]).collect();
                -2.0 * quadratic(&height, dt) / G
            })
            .collect();
        np_sum(&falls) / falls.len() as f64
    });
    let mut held: Vec<bool> = (0..n).map(|i| grounded[i] && inner.contains(&i)).collect();
    let load = if held.contains(&true) {
        peak((0..n).filter(|&i| held[i]).map(|i| lift[i]))
    } else {
        0.0
    };
    for (a, b) in runs((0..n).map(|i| held[i] && lift[i] >= LOAD)) {
        let i = a + argmax(lift[a..b].iter().copied());
        let text = format!("the feet carry {:.1} body weights", lift[i]);
        found.note("load", i, lift[i], text);
    }
    // Read over a tenth of a second, a short stance mixes with the flight
    // beside it at its ends, so sideways forces are judged only while the feet
    // carry most of the body's weight.
    for (held, lift) in held.iter_mut().zip(&lift) {
        *held &= *lift >= 0.8;
    }
    let grips: Vec<f64> = (0..n)
        .map(|i| {
            if held[i] {
                let [x, _, z] = acc[i];
                (x * x + z * z).sqrt() / G / lift[i].max(0.8)
            } else {
                0.0
            }
        })
        .collect();
    let grip = peak(grips.iter().copied());
    for (a, b) in runs(grips.iter().map(|v| *v >= GRIP)) {
        let i = a + argmax(grips[a..b].iter().copied());
        let text = format!(
            "the feet need a friction of {:.1} to push this hard sideways",
            grips[i]
        );
        found.note("grip", i, grips[i], text);
    }
    // The point the floor pushes through, from the mass centre alone. Turning
    // momentum is left out, and so is a step, which is a fall caught in time.
    let still = py_round_int(STILL / dt);
    let change: Vec<bool> = (0..n).map(|i| i > 0 && down[i] != down[i - 1]).collect();
    let moving = near(&change, still.min(n));
    let standing: Vec<bool> = (0..n)
        .map(|i| 2 * still < n && held[i] && !moving[i])
        .collect();
    let leans: Vec<f64> = (0..n)
        .map(|i| {
            if !standing[i] {
                return 0.0;
            }
            let smooth = Savgol::at(&taps.value, &centre, i);
            let push = G * lift[i].max(0.8);
            let press = [0, 2].map(|c| smooth[c] - smooth[1] * acc[i][c] / push);
            let corners = (0..6)
                .filter(|&k| down[i][k])
                .map(|k| [sole[i][k][0], sole[i][k][2]]);
            outside(press, corners)
        })
        .collect();
    let stood = standing.iter().filter(|s| **s).count() as f64 * dt;
    let lean = peak(leans.iter().copied());
    for (a, b) in runs(leans.iter().map(|v| *v >= LEAN)) {
        if (b - a) as f64 * dt >= SPAN {
            let i = a + argmax(leans[a..b].iter().copied());
            let text = format!(
                "the weight presses {:.0} cm outside the feet from {:.2} to {:.2} s",
                leans[i] * 100.0,
                a as f64 * dt,
                (b - 1) as f64 * dt
            );
            let span = json!([found.at(a), found.at(b - 1)]);
            found
                .note("balance", i, leans[i], text)
                .insert("span".into(), span);
        }
    }

    let mut rows = found.rows;
    rows.sort_by(|a, b| number(&a["at"]).total_cmp(&number(&b["at"])));
    let four = |v: f64| py_round(v, 4);
    let mut out = json!({
        "seconds": four(seconds), "frames": n, "fps": four(py_round(1.0 / dt, 2)),
        "level": four(level), "found": rows, "plants": plants.len(), "slide": four(slide),
        "dip": four(dip), "pop": four(pop), "fold": four(fold), "fall": four(fall),
        "flights": air.len(),
    });
    if let Some(flight) = flight {
        out["flight"] = json!(four(flight));
    }
    out["load"] = json!(four(load));
    out["grip"] = json!(four(grip));
    out["stood"] = json!(four(py_round(stood, 3)));
    out["lean"] = json!(four(lean));
    // Coordinates or durations hundreds of orders of magnitude out leave
    // infinities behind, which upstream can print but not write.
    let measured = out.as_object().expect("a literal object").values();
    if measured.chain(rows_values(&out)).any(Value::is_null) {
        return Err(AjianError::Message(
            "Out of range float values are not JSON compliant".into(),
        ));
    }
    if let Some(names) = prop_names(track)? {
        out["props"] = json!(names);
    }
    Ok(out)
}

/// The `value` of every finding.
fn rows_values(m: &Value) -> impl Iterator<Item = &Value> {
    m["found"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|e| &e["value"])
}

fn number(v: &Value) -> f64 {
    v.as_f64().expect("a measured number")
}

/// C `%g`.
fn percent_g(x: f64) -> String {
    let sci = format!("{x:.5e}");
    let (digits, exp) = sci.split_once('e').expect("an exponent");
    let exp: i32 = exp.parse().expect("an exponent");
    let trim = |s: &str| match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => s.to_string(),
    };
    if (-4..6).contains(&exp) {
        trim(&format!("{x:.*}", (5 - exp) as usize))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(digits), exp.abs())
    }
}

/// `report` — the text `--check` prints for [`measure`]'s result.
pub fn report(name: &str, m: &Value) -> String {
    let get = |key: &str| number(&m[key]);
    let text = |e: &Value| e.as_str().expect("a label").to_string();
    let found = m["found"].as_array().expect("findings");
    // The largest finding of each kind, the first one on a tie.
    let mut worst: Vec<(String, &Value)> = Vec::new();
    for e in found {
        let kind = text(&e["kind"]);
        match worst.iter_mut().find(|(k, _)| *k == kind) {
            None => worst.push((kind, e)),
            Some((_, w)) if number(&e["value"]) > number(&w["value"]) => *w = e,
            _ => {}
        }
    }
    let of = |kind: &str| worst.iter().find(|(k, _)| k == kind).map(|(_, e)| *e);
    let line = |kind: &str, quiet: String| match of(kind) {
        None => format!("{kind:<8} {quiet}"),
        Some(e) => {
            let more = found.iter().filter(|f| f["kind"] == kind).count() - 1;
            let more = if more > 0 {
                format!(" | {more} more")
            } else {
                String::new()
            };
            format!(
                "{kind:<8} {} | at {:.2} s{more}",
                text(&e["text"]),
                number(&e["at"])
            )
        }
    };
    let flights = match m.get("flight") {
        Some(flight) => format!(
            " | {} flights fall at {:.2} g on average",
            m["flights"],
            number(flight)
        ),
        None => String::new(),
    };
    let mut rows = vec![
        format!(
            "{name} | {:.2} s | {} frames at {} fps",
            get("seconds"),
            m["frames"],
            percent_g(get("fps"))
        ),
        line(
            "slide",
            format!(
                "no heel or ball travels over {:.1} cm while down ({} plants, most {:.1} cm)",
                SLIDE * 100.0,
                m["plants"],
                get("slide") * 100.0
            ),
        ),
        line(
            "pop",
            format!(
                "every joint keeps to the path its neighbouring frames trace (most {:.1} cm off)",
                get("pop") * 100.0
            ),
        ),
        line(
            "fingers",
            format!(
                "no digit turns over {FOLD} degrees from rest (most {:.0})",
                get("fold")
            ),
        ),
        line(
            "fall",
            format!(
                "the mass centre drops at {:.1} g at most",
                get("fall").max(0.0)
            ),
        ) + &flights
            + " (free fall is 1 g)",
        line(
            "load",
            format!("the feet carry {:.1} body weights at most", get("load")),
        ),
        line(
            "grip",
            format!("the feet need a friction of {:.1} at most", get("grip")),
        ),
        line(
            "balance",
            if get("stood") != 0.0 {
                format!(
                    "the weight stays over the feet through {:.1} s of standing \
                     ({:.0} cm outside at most)",
                    get("stood"),
                    get("lean") * 100.0
                )
            } else {
                format!(
                    "not judged, the footing never stays the same for {:.1} s",
                    2.0 * STILL
                )
            },
        ),
    ];
    if of("follow").is_some() {
        rows.insert(4, line("follow", String::new()));
    }
    if of("dip").is_some() {
        rows.insert(2, line("dip", String::new()));
    }
    let level = get("level");
    if level.abs() >= DIP {
        rows.push(format!(
            "level    the feet stand {:.1} cm {} y = 0",
            level.abs() * 100.0,
            if level > 0.0 { "above" } else { "below" }
        ));
    }
    if let Some(props) = m["props"].as_array() {
        let names: Vec<String> = props.iter().map(text).collect();
        rows.push(format!(
            "props    {} | only the floor is counted as support",
            names.join(", ")
        ));
    }
    let mut times: Vec<(f64, &str)> = worst
        .iter()
        .map(|(kind, e)| (number(&e["at"]), kind.as_str()))
        .collect();
    times.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
    let times: Vec<String> = times.iter().map(|(t, k)| format!("{t:.2} s {k}")).collect();
    rows.push(format!(
        "watch    {}",
        if times.is_empty() {
            "nothing over the limits".to_string()
        } else {
            times.join(" | ")
        }
    ));
    rows.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scipy_rot::from_rotvec;

    /// Two seconds of the rest pose, with one fault put into it.
    fn clip(edit: impl Fn(usize, f64, &mut [f64])) -> Value {
        let poses: Vec<Vec<f64>> = (0..61)
            .map(|i| {
                let mut row = vec![0.0; 207];
                row[1] = 0.91;
                row[6..].iter_mut().step_by(4).for_each(|w| *w = 1.0);
                edit(i, i as f64 / 30.0, &mut row);
                row
            })
            .collect();
        measure(&json!({"duration": 2, "poses": poses})).expect("measured")
    }

    fn bend(row: &mut [f64], joint: &str, degrees: f64) {
        let at = assets::rig()
            .names
            .iter()
            .position(|n| n == joint)
            .expect("a joint");
        let quat = from_rotvec([degrees.to_radians(), 0.0, 0.0]);
        row[3 + 4 * at..7 + 4 * at].copy_from_slice(&quat);
    }

    fn kinds(m: &Value) -> Vec<&str> {
        let mut kinds: Vec<&str> = m["found"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["kind"].as_str().unwrap())
            .collect();
        kinds.dedup();
        kinds
    }

    /// Upstream's `tests/smoke.py` cases whose answer is known.
    #[test]
    fn known_faults_are_named() {
        let still = clip(|_, _, _| {});
        assert!(kinds(&still).is_empty());
        assert!(number(&still["stood"]) > 1.8 && (number(&still["load"]) - 1.0).abs() < 1e-6);

        let glide = clip(|_, t, row| {
            row[0] += 0.015 * (1.0 - (PI * (t - 0.5).clamp(0.0, 1.0)).cos());
        });
        assert_eq!(kinds(&glide), ["slide"]);
        assert!((number(&glide["slide"]) - 0.03).abs() < 1e-4);

        let pop = clip(|i, _, row| bend(row, "rightUpperArm", if i == 30 { 5.0 } else { 0.0 }));
        assert_eq!(kinds(&pop), ["pop"]);
        assert_eq!(pop["found"][0]["at"], 1.0);

        let folded = clip(|_, _, row| bend(row, "rightIndexProximal", 130.0));
        assert_eq!(kinds(&folded), ["fingers"]);

        let stuck = clip(|_, t, row| {
            bend(row, "rightHand", 22.5 * t);
            for finger in ["Index", "Middle", "Ring", "Little"] {
                bend(row, &format!("right{finger}Proximal"), -22.5 * t);
            }
            bend(row, "rightThumbMetacarpal", -22.5 * t);
        });
        assert!(kinds(&stuck).contains(&"follow"));

        let lifted = clip(|_, _, row| bend(row, "leftUpperLeg", -30.0));
        assert_eq!(kinds(&lifted), ["balance"]);
    }

    #[test]
    fn percent_g_matches_c() {
        for (x, want) in [
            (60.0, "60"),
            (59.94, "59.94"),
            (0.5, "0.5"),
            (123456.78, "123457"),
            (1234567.0, "1.23457e+06"),
            (1e-5, "1e-05"),
            (0.0, "0"),
        ] {
            assert_eq!(percent_g(x), want);
        }
    }
}
