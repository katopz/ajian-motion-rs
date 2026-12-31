//! The sparse reconstruction engine — exact ports of `runtime/sparse.js`
//! (`Rebuild63`: hermite, fitter, schedule) and the sparse consumer of
//! `runtime/dense.js` (`Motion62` pose/bake). JS numeric semantics are
//! preserved: f64 math over f32-stored intermediates, `Math.hypot`,
//! first-occurrence argmin, and the exact control flow.

use crate::assets;
use crate::linalg::np_round;
use crate::net::PhaseNetwork;
use crate::v8_math;
use serde_json::Value;

type V3 = [f64; 3];
type Q4 = [f64; 4];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(v: V3) -> f64 {
    dot(v, v).sqrt()
}

fn unit(v: V3) -> V3 {
    mul(v, 1.0 / (1e-7f64.max(length(v))))
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn limit(x: V3, r: f64) -> V3 {
    let f = length(x) / (1e-7f64.max(r));
    if f < 1e-6 {
        x
    } else {
        mul(x, v8_math::tanh(f) / f)
    }
}

fn spin(v: V3, x: V3) -> V3 {
    let a = length(v);
    if a < 1e-8 {
        return x;
    }
    let u = unit(v);
    add(
        add(mul(x, v8_math::cos(a)), mul(cross(u, x), v8_math::sin(a))),
        mul(u, dot(u, x) * (1.0 - v8_math::cos(a))),
    )
}

fn swing(a: V3, b: V3) -> V3 {
    let x = unit(a);
    let y = unit(b);
    let n = cross(x, y);
    mul(unit(n), v8_math::atan2(length(n), dot(x, y)))
}

fn cl(x: f64, a: f64, b: f64) -> f64 {
    x.max(a).min(b)
}

fn segment(grid: &[usize], u: usize) -> usize {
    let mut k = 0usize;
    while k + 2 < grid.len() && u >= grid[k + 1] {
        k += 1;
    }
    k
}

/// JS hermite over per-component value rows.
struct Hermite {
    times: Vec<f64>,
    y: Vec<Vec<f64>>,
    h: Vec<f64>,
    tangent: Vec<Vec<f64>>,
}

impl Hermite {
    fn new(times: &[f64], y: &[Vec<f64>], stop: f64, limit_slope: bool) -> Self {
        let n = times.len();
        let h: Vec<f64> = (0..n - 1).map(|i| times[i + 1] - times[i]).collect();
        let sl: Vec<Vec<f64>> = (0..n - 1)
            .map(|i| {
                (0..y[0].len())
                    .map(|c| (y[i + 1][c] - y[i][c]) * (1.0 / h[i]))
                    .collect()
            })
            .collect();
        let mut tangent = Vec::with_capacity(n);
        for i in 0..n {
            if i == 0 || i == n - 1 {
                let src = if i != 0 { i - 1 } else { 0 };
                tangent.push(sl[src].iter().map(|v| v * stop).collect());
            } else {
                let (a, b) = (&sl[i - 1], &sl[i]);
                let mut tv = Vec::with_capacity(a.len());
                for c in 0..a.len() {
                    let p = a[c];
                    let q = b[c];
                    let r = (h[i] * p + h[i - 1] * q) / (h[i - 1] + h[i]);
                    if !limit_slope {
                        tv.push(r);
                        continue;
                    }
                    let cap = 2.0 * p.abs().min(q.abs());
                    tv.push(if p * q <= 0.0 { 0.0 } else { cl(r, -cap, cap) });
                }
                tangent.push(tv);
            }
        }
        Hermite {
            times: times.to_vec(),
            y: y.to_vec(),
            h,
            tangent,
        }
    }

    fn eval(&self, t: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.y[0].len()];
        self.eval_into(t, &mut out);
        out
    }

    fn eval_into(&self, t: f64, out: &mut [f64]) {
        let i = self.seg(t);
        let h = self.h[i];
        let f = cl((t - self.times[i]) / h, 0.0, 1.0);
        let a = f * f * (3.0 - 2.0 * f);
        let ends = self.y[i].iter().zip(&self.y[i + 1]);
        let slopes = self.tangent[i].iter().zip(&self.tangent[i + 1]);
        for ((slot, (v, w)), (p, q)) in out.iter_mut().zip(ends).zip(slopes) {
            *slot = v + (w - v) * a + h * f * (1.0 - f) * ((1.0 - f) * p - f * q);
        }
    }

    fn seg(&self, t: f64) -> usize {
        let mut k = 0usize;
        while k + 2 < self.times.len() && t >= self.times[k + 1] {
            k += 1;
        }
        k.min(self.times.len().saturating_sub(2))
    }
}

/// JS fitter: penalized second differences, fixed keys eliminated, Cholesky.
struct Fitter {
    u: Vec<Vec<f64>>,
    fixed: Vec<usize>,
    active: Vec<usize>,
    l: Vec<Vec<f64>>,
}

impl Fitter {
    fn new(duration: f64, x: &[f64], grid: &[usize]) -> Self {
        let d = x.len();
        let mut u = vec![vec![0.0f64; d]; d];
        for (i, row) in u.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let lambda = cl(0.38 * (3.4 / duration).powi(2), 0.16, 1.1);
        for i in 0..d - 2 {
            let a = 1.0 / (40.0 * (x[i + 1] - x[i]));
            let b = 1.0 / (40.0 * (x[i + 2] - x[i + 1]));
            let term = [a, -(a + b), b];
            for (oi, &tv) in term.iter().enumerate() {
                for (oj, &tw) in term.iter().enumerate() {
                    u[i + oi][i + oj] += tv * tw * lambda;
                }
            }
        }
        for start in [0usize, d - 2] {
            let term = [-1.0f64, 1.0];
            for (oi, &tv) in term.iter().enumerate() {
                for (oj, &tw) in term.iter().enumerate() {
                    u[start + oi][start + oj] += tv * tw * 1.15;
                }
            }
        }
        let fixed = grid.to_vec();
        let active: Vec<usize> = (0..d).filter(|i| !fixed.contains(i)).collect();
        let n = active.len();
        let mut l = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut v = u[active[i]][active[j]];
                for k in 0..j {
                    v -= l[i][k] * l[j][k];
                }
                l[i][j] = if i == j { v.sqrt() } else { v / l[j][j] };
            }
        }
        Fitter {
            u,
            fixed,
            active,
            l,
        }
    }

    fn solve(&self, y: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let n = self.active.len();
        let width = y[0].len();
        let mut out = y.to_vec();
        let mut tmp = vec![0.0f64; n];
        for q in 0..width {
            for i in 0..n {
                let k = self.active[i];
                let mut v = y[k][q];
                for fix in &self.fixed {
                    v -= self.u[k][*fix] * y[*fix][q];
                }
                for j in 0..i {
                    v -= self.l[i][j] * tmp[j];
                }
                tmp[i] = v / self.l[i][i];
            }
            for i in (0..n).rev() {
                let mut v = tmp[i];
                for j in (i + 1..n).rev() {
                    v -= self.l[j][i] * out[self.active[j]][q];
                }
                out[self.active[i]][q] = v / self.l[i][i];
            }
        }
        out
    }
}

// dense.js quaternion helpers (scalar-last [x, y, z, w]).

/// V8 `Math.hypot`: max-scaled, Kahan-compensated (bit-exact vs node 26 on
/// 200k random 2- and 4-argument calls).
fn js_hypot<const N: usize>(v: [f64; N]) -> f64 {
    let max = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if max == 0.0 {
        return 0.0;
    }
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for x in v {
        let n = x.abs() / max;
        let summand = n * n - comp;
        let next = sum + summand;
        comp = (next - sum) - summand;
        sum = next;
    }
    sum.sqrt() * max
}

fn js_unit(v: V3) -> V3 {
    mul(v, 1.0 / (1e-12f64.max(js_hypot(v))))
}

fn js_conj(q: Q4) -> Q4 {
    [-q[0], -q[1], -q[2], q[3]]
}

fn js_qmul(a: Q4, b: Q4) -> Q4 {
    let cr = cross([a[0], a[1], a[2]], [b[0], b[1], b[2]]);
    let s = add(
        add(mul([b[0], b[1], b[2]], a[3]), mul([a[0], a[1], a[2]], b[3])),
        cr,
    );
    [
        s[0],
        s[1],
        s[2],
        a[3] * b[3] - dot([a[0], a[1], a[2]], [b[0], b[1], b[2]]),
    ]
}

fn js_rotate(q: Q4, x: V3) -> V3 {
    let y = mul(cross([q[0], q[1], q[2]], x), 2.0);
    add(add(x, mul(y, q[3])), cross([q[0], q[1], q[2]], y))
}

fn js_quat(q: Q4) -> Q4 {
    let v = 1.0 / js_hypot(q);
    [q[0] * v, q[1] * v, q[2] * v, q[3] * v]
}

fn js_exp(v: V3) -> Q4 {
    let t = js_hypot(v);
    let s = if t < 1e-9 {
        0.5
    } else {
        v8_math::sin(t / 2.0) / t
    };
    [v[0] * s, v[1] * s, v[2] * s, v8_math::cos(t / 2.0)]
}

fn js_from_to(a: V3, b: V3) -> Q4 {
    if dot(a, b) < -0.9999999 {
        let axis = if a[1].abs() < 0.8 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let c = js_unit(cross(a, axis));
        [c[0], c[1], c[2], 0.0]
    } else {
        let c = cross(a, b);
        js_quat([c[0], c[1], c[2], 1.0 + dot(a, b)])
    }
}

fn js_bend_distance(a: f64, b: f64, angle: f64) -> f64 {
    (0.0f64.max(a * a + b * b + 2.0 * a * b * v8_math::cos(angle))).sqrt()
}

fn js_solve_pair(a: f64, b: f64, to: V3, hint: V3) -> (V3, V3) {
    let distance = cl(js_hypot(to), (a - b).abs() + 1e-6, a + b - 1e-7);
    let u = js_unit(to);
    let proj = (a * a + distance * distance - b * b) / (2.0 * distance);
    let mut ortho = sub(hint, mul(u, dot(u, hint)));
    if js_hypot(ortho) < 1e-6 {
        ortho = cross(
            u,
            if u[1].abs() < 0.95 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            },
        );
    }
    let joint = add(
        mul(u, proj),
        mul(js_unit(ortho), (0.0f64.max(a * a - proj * proj)).sqrt()),
    );
    (js_unit(joint), js_unit(sub(mul(u, distance), joint)))
}

/// Ticks 0..=40 span the clip.
const TICKS: usize = 41;

/// Observation vectors (start columns) that pace each body area: pelvis and
/// legs, spine, head, left arm, right arm.
const PACERS: [&[usize]; 5] = [&[24, 12, 15], &[12, 15, 18], &[21, 18], &[0, 3], &[6, 9]];
const LEGS: [usize; 2] = [69, 83];
const ARMS: [usize; 2] = [7, 33];

fn number(v: &Value) -> f64 {
    v.as_f64().expect("card number")
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().expect("card row").iter().map(number).collect()
}

fn table(v: &Value) -> Vec<Vec<f64>> {
    v.as_array()
        .expect("card table")
        .iter()
        .map(numbers)
        .collect()
}

fn fixed<const N: usize>(v: &Value) -> [f64; N] {
    std::array::from_fn(|c| number(&v[c]))
}

fn at3(row: &[f64], start: usize) -> V3 {
    [row[start], row[start + 1], row[start + 2]]
}

/// Which pacer drives a field, from the joint number in its name.
fn area(name: &str) -> usize {
    let digits = name.trim_start_matches(|c: char| !c.is_ascii_digit());
    match digits.parse::<usize>().unwrap_or(0) {
        0 | 1 | 69.. => 0,
        2..=3 => 1,
        4..=5 => 2,
        6..=24 => 3,
        _ => 4,
    }
}

/// One named signal of the card and its columns in a signal row.
struct Field {
    name: String,
    start: usize,
    width: usize,
    area: usize,
    curve: Hermite,
    /// Directions interpolate as rotations away from this mean direction.
    mean: Option<V3>,
}

/// The first column of each joint's signals; `usize::MAX` when it has none.
struct Columns {
    pelvis: usize,
    /// `o{j}`: free rotation.
    orient: [usize; 87],
    /// `r{j}`: twist about the shaft.
    twist: [usize; 87],
    /// `dir{j}` / `shoulder{j}` / `guide{j}`: shaft direction or knee hint.
    aim: [usize; 87],
    /// `bend{j}`: knee angle.
    bend: [usize; 87],
}

impl Columns {
    fn new(fields: &[Field]) -> Self {
        let mut out = Columns {
            pelvis: usize::MAX,
            orient: [usize::MAX; 87],
            twist: [usize::MAX; 87],
            aim: [usize::MAX; 87],
            bend: [usize::MAX; 87],
        };
        for field in fields {
            let split = field.name.find(|c: char| c.is_ascii_digit());
            let (kind, joint) = field.name.split_at(split.unwrap_or(field.name.len()));
            let slot = match kind {
                "o" => &mut out.orient,
                "r" => &mut out.twist,
                "dir" | "shoulder" | "guide" => &mut out.aim,
                "bend" => &mut out.bend,
                _ => {
                    out.pelvis = field.start;
                    continue;
                }
            };
            slot[joint.parse::<usize>().expect("joint number")] = field.start;
        }
        out
    }
}

/// The compiled drive: one curve over whole signal rows.
struct Schedule {
    columns: Columns,
    curve: Hermite,
}

impl Schedule {
    /// `schedule(m, model)` — the drive synthesis: key poses pass through, the
    /// ticks between them follow the phase network's prediction.
    fn new(card: &Value, model: &PhaseNetwork) -> Self {
        let grid: Vec<usize> = numbers(&card["grid"]).iter().map(|g| *g as usize).collect();
        let times = numbers(&card["times"]);
        let obs = table(&card["obs"]);
        let basis = table(&card["basis"]);
        let duration = number(&card["duration"]);
        let arm_gain = number(&card["arm"]);

        let predicted = model.predict(&obs, &grid, duration);
        let to_world = |a: V3| -> V3 {
            a.iter()
                .zip(&basis)
                .fold([0.0; 3], |s, (v, axis)| add(s, mul(at3(axis, 0), *v)))
        };
        let x: Vec<f64> = (0..TICKS)
            .map(|j| {
                let k = segment(&grid, j);
                times[k]
                    + (times[k + 1] - times[k]) * (j - grid[k]) as f64
                        / (grid[k + 1] - grid[k]) as f64
            })
            .collect();

        let mut keys: Vec<Vec<f64>> = vec![Vec::new(); grid.len()];
        let mut fields: Vec<Field> = Vec::new();
        for (name, values) in card["fields"].as_object().expect("card fields") {
            // The solver reads the elbow from the two shaft directions instead.
            if name.starts_with("reach")
                || ["bend7", "bend33", "guide7", "guide33"].contains(&name.as_str())
            {
                continue;
            }
            let rows = table(values);
            let mean = name
                .starts_with("dir")
                .then(|| unit(rows.iter().fold([0.0; 3], |sum, row| add(sum, at3(row, 0)))));
            let curve = match mean {
                None => Hermite::new(&times, &rows, 0.13, true),
                Some(mean) => {
                    let angular: Vec<Vec<f64>> = rows
                        .iter()
                        .map(|row| swing(mean, at3(row, 0)).to_vec())
                        .collect();
                    Hermite::new(&times, &angular, 0.13, true)
                }
            };
            fields.push(Field {
                name: name.clone(),
                start: keys[0].len(),
                width: rows[0].len(),
                area: area(name),
                curve,
                mean,
            });
            for (key, row) in keys.iter_mut().zip(&rows) {
                key.extend(row);
            }
        }
        let columns = Columns::new(&fields);
        let observed = Hermite::new(&times, &obs, 0.13, true);

        let signals: Vec<Vec<f64>> = (0..TICKS)
            .map(|t| {
                if let Some(key) = grid.iter().position(|&g| g == t) {
                    return keys[key].clone();
                }
                let y = &predicted[t];
                let i = segment(&grid, t);
                let phase = std::array::from_fn(|area| {
                    pace(
                        area,
                        &obs[i],
                        &obs[i + 1],
                        y,
                        x[t],
                        (times[i], times[i + 1]),
                    )
                });
                let mut row = vec![0.0; keys[0].len()];
                for field in &fields {
                    let out = &mut row[field.start..field.start + field.width];
                    field.curve.eval_into(phase[field.area], out);
                    if let Some(mean) = field.mean {
                        let aimed = spin(at3(out, 0), mean);
                        out.copy_from_slice(&aimed);
                    }
                }
                correct(&mut row, &columns, y, &observed, phase, arm_gain, &to_world);
                row
            })
            .collect();
        let fitted = Fitter::new(duration, &x, &grid).solve(&signals);
        Schedule {
            columns,
            curve: Hermite::new(&x, &fitted, 0.20, false),
        }
    }
}

/// The clip time at which one body area should sample its key-pose curve: the
/// prediction `y` is projected on the move from key `a` to key `b`.
fn pace(area: usize, a: &[f64], b: &[f64], y: &[f64], x: f64, (from, to): (f64, f64)) -> f64 {
    let span = to - from;
    let l = (x - from) / span;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for &start in PACERS[area] {
        for j in start..start + 3 {
            let w = b[j] - a[j];
            num += w * (y[j] - a[j]);
            den += w * w;
        }
    }
    let target = cl((num + 0.005 * l) / (den + 0.005), 0.0, 1.0);
    let mut frac = target;
    for _ in 0..9 {
        let e = frac * frac * (3.0 - 2.0 * frac);
        let de = 6.0 * frac * (1.0 - frac);
        frac = cl(frac + (target - e) / de.max(0.3), 0.0, 1.0);
    }
    let (reach, floor) = if area >= 3 {
        (0.84, 0.033)
    } else {
        (0.70, 0.007)
    };
    let gain = reach * den / (den + floor);
    x + gain * (frac - l) * span
}

/// Pull one in-between signal row towards the predicted observation `y`.
fn correct(
    row: &mut [f64],
    columns: &Columns,
    y: &[f64],
    observed: &Hermite,
    phase: [f64; 5],
    arm_gain: f64,
    to_world: &impl Fn(V3) -> V3,
) {
    let world = |p: &[f64], start: usize| to_world(at3(p, start));
    for (arm, k) in ARMS.into_iter().zip([0, 6]) {
        let elbow = world(y, k + 3);
        let wrist = world(y, k);
        for (j, shaft) in [elbow, sub(wrist, elbow)].into_iter().enumerate() {
            let start = columns.aim[arm + j];
            let current = unit(at3(row, start));
            let confidence = cl((length(shaft) - 0.09) / 0.25, 0.0, 1.0);
            let turn = limit(swing(current, shaft), 1.12);
            let influence = confidence * (0.90 - 0.10 * j as f64);
            row[start..start + 3].copy_from_slice(&spin(mul(turn, influence), current));
        }
    }
    let up = |p: &[f64]| unit(add(world(p, 12), world(p, 15)));
    let right = |p: &[f64]| unit(sub(world(p, 15), world(p, 12)));
    let torso = observed.eval(phase[1]);
    let y_up = up(y);
    let lean = swing(up(&torso), y_up);
    let heading = dot(y_up, cross(spin(lean, right(&torso)), right(y)));
    let trunk = limit(add(lean, mul(y_up, heading)), 0.19);
    let head = limit(
        swing(world(&observed.eval(phase[2]), 21), world(y, 21)),
        0.32,
    );
    let shift = limit(
        sub(world(y, 24), world(&observed.eval(phase[0]), 24)),
        0.083,
    );
    for (slot, v) in row[columns.pelvis..].iter_mut().zip(shift) {
        *slot += 0.81 * arm_gain * v;
    }
    for (j, weight) in [0.16, 0.48, 0.78, 0.57, 0.80].into_iter().enumerate() {
        let turn = if j < 3 { trunk } else { head };
        for (slot, v) in row[columns.orient[j + 1]..].iter_mut().zip(turn) {
            *slot += weight * v;
        }
    }
    for arm in ARMS {
        let start = columns.aim[arm - 1];
        let spun = spin(mul(trunk, 0.76), at3(row, start));
        row[start..start + 3].copy_from_slice(&spun);
    }
}

/// A planted foot: ankle position and the two world rotations it holds.
struct Foot {
    anchor: V3,
    foot: Q4,
    toe: Q4,
}

pub struct Rebuild63 {
    pub duration: f64,
    schedule: Schedule,
    /// Mean world rotation of each driven joint.
    mu: [Q4; 87],
    feet: [Foot; 2],
    /// Rest offset from the parent, and its length.
    offset: [V3; 87],
    bone: [f64; 87],
    /// Mean direction of each shaft joint towards its child.
    neutral: [V3; 87],
}

impl Rebuild63 {
    /// `Rebuild63.create(architecture, card, model)`.
    pub fn create(card: &Value, model: &PhaseNetwork) -> Self {
        let rig = assets::rig();
        let mut mu = [[0.0, 0.0, 0.0, 1.0]; 87];
        for (joint, q) in card["mu"].as_object().expect("card mu") {
            mu[joint.parse::<usize>().expect("joint number")] = fixed(q);
        }
        // The JS runtime reads the rest table as upstream ships it: rounded.
        let rest = rig.t.map(|p| p.map(|c| np_round(c, 6)));
        let offset: [V3; 87] = std::array::from_fn(|j| match usize::try_from(rig.par[j]) {
            Ok(parent) => sub(rest[j], rest[parent]),
            Err(_) => [0.0; 3],
        });
        let mut neutral = [[0.0; 3]; 87];
        for j in [6, 7, 8, 32, 33, 34, 69, 70, 83, 84] {
            neutral[j] = js_unit(js_rotate(mu[j], js_unit(offset[j + 1])));
        }
        Rebuild63 {
            duration: number(&card["duration"]),
            schedule: Schedule::new(card, model),
            mu,
            feet: LEGS.map(|leg| {
                let foot = &card["feet"][leg.to_string()];
                Foot {
                    anchor: fixed(&foot["anchor"]),
                    foot: fixed(&foot["foot"]),
                    toe: fixed(&foot["toe"]),
                }
            }),
            offset,
            bone: offset.map(js_hypot),
            neutral,
        }
    }

    /// `n` evenly spaced frames: root position, then 51 local quaternions with
    /// signs continuous from frame to frame.
    pub fn bake(&self, n: usize) -> Vec<Vec<f32>> {
        assert!(n >= 2, "No motion interval");
        let mut signals = vec![0.0; self.schedule.curve.y[0].len()];
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(n);
        for j in 0..n {
            let t = j as f64 * self.duration / (n - 1) as f64;
            let at = cl(t / self.duration, 0.0, 1.0);
            self.schedule.curve.eval_into(at, &mut signals);
            let mut row = self.pose(&signals);
            if let Some(prev) = out.last() {
                let quats = row[3..].as_chunks_mut::<4>().0;
                for (q, p) in quats.iter_mut().zip(prev[3..].as_chunks::<4>().0) {
                    let d = q[0] as f64 * p[0] as f64
                        + q[1] as f64 * p[1] as f64
                        + q[2] as f64 * p[2] as f64
                        + q[3] as f64 * p[3] as f64;
                    if d < 0.0 {
                        *q = q.map(|v| -v);
                    }
                }
            }
            out.push(row);
        }
        out
    }

    /// `o{j}` applied to the joint's mean rotation.
    fn orient(&self, v: &[f64], j: usize) -> Q4 {
        js_qmul(js_exp(at3(v, self.schedule.columns.orient[j])), self.mu[j])
    }

    /// World rotation that points shaft `j` along `direction`, then twists it.
    fn shaft(&self, v: &[f64], j: usize, direction: V3) -> Q4 {
        let axis = self.neutral[j];
        let twist = v[self.schedule.columns.twist[j]];
        js_qmul(
            js_from_to(axis, js_unit(direction)),
            js_qmul(js_exp(mul(axis, twist)), self.mu[j]),
        )
    }

    /// Per leg, the pelvis height its fitted knee bend asks for and the height
    /// at which it would be fully stretched.
    fn heights(&self, v: &[f64], pelvis: Q4, root: V3) -> [(f64, f64); 2] {
        std::array::from_fn(|side| {
            let leg = LEGS[side];
            let anchor = self.feet[side].anchor;
            let hip = js_rotate(pelvis, self.offset[leg]);
            let r2 =
                (root[0] + hip[0] - anchor[0]).powi(2) + (root[2] + hip[2] - anchor[2]).powi(2);
            let (thigh, shin) = (self.bone[leg + 1], self.bone[leg + 2]);
            let reach = js_bend_distance(thigh, shin, v[self.schedule.columns.bend[leg]]);
            let above = |d2: f64| anchor[1] - hip[1] + (d2 - r2).max(0.001).sqrt();
            (
                above(reach * reach),
                above((thigh + shin - 0.000055).powi(2)),
            )
        })
    }

    fn pose(&self, v: &[f64]) -> Vec<f32> {
        let rig = assets::rig();
        let columns = &self.schedule.columns;
        let mut d: [Q4; 87] = [[0.0, 0.0, 0.0, 1.0]; 87];
        for (j, slot) in d.iter_mut().enumerate().take(6).skip(1) {
            *slot = self.orient(v, j);
        }
        // Two-point support from fitted knee bend + stance width.
        let mut root = at3(v, columns.pelvis);
        let [left, right] = self.heights(v, d[1], root);
        let flex = 0.5 * (v[columns.bend[69]].abs() + v[columns.bend[83]].abs());
        let upright = 1.0 / (1.0 + (flex / 0.31).powf(4.0));
        let across = js_rotate(d[1], sub(self.offset[83], self.offset[69]));
        let width = 0.06f64.max(across[0]);
        let roll = 0.034 * v8_math::tanh((right.0 - left.0) / (0.034 * width)) * upright;
        d[1] = js_qmul(js_exp([0.0, 0.0, roll]), d[1]);
        let [left, right] = self.heights(v, d[1], root);
        let softmin = |a: f64, b: f64| 0.5 * (a + b - js_hypot([a - b, 0.000185]));
        let keep = 0.42 * (1.0 - 0.97 * upright);
        let prefer = keep * root[1] + (1.0 - keep) * 0.5 * (left.0 + right.0);
        root[1] = softmin(prefer, softmin(left.1, right.1));
        for (leg, target) in LEGS.into_iter().zip(&self.feet) {
            let hip = add(root, js_rotate(d[1], self.offset[leg]));
            let (thigh, shin) = js_solve_pair(
                self.bone[leg + 1],
                self.bone[leg + 2],
                sub(target.anchor, hip),
                at3(v, columns.aim[leg]),
            );
            d[leg] = self.shaft(v, leg, thigh);
            d[leg + 1] = self.shaft(v, leg + 1, shin);
            d[leg + 2] = target.foot;
            d[leg + 3] = target.toe;
        }
        for arm in ARMS {
            for j in arm - 1..=arm + 1 {
                d[j] = self.shaft(v, j, at3(v, columns.aim[j]));
            }
            // The wrist and the 15 finger joints ride on their parents.
            for j in arm + 2..arm + 18 {
                d[j] = js_qmul(d[rig.par[j] as usize], self.orient(v, j));
            }
        }
        let mut row = Vec::with_capacity(207);
        row.extend(root.map(|c| c as f32));
        for &j in &rig.ids {
            let local = js_qmul(js_conj(d[rig.par[j] as usize]), d[j]);
            row.extend(js_quat(local).map(|c| c as f32));
        }
        row
    }
}
