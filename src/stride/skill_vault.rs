//! Vault mechanics in an obstacle-relative frame. The same plan also provides
//! contact poses and recovery strides for the rail controller.
mod arms;
mod legs;
use super::{
    action::{self, combine_rot, envelope, knot, near_rotation, soften, Stride},
    feet::bend_chain,
    pose::fingers,
    reach,
    signal::{gradient_step, interp, interp3},
    skill_air::{hermite, runner, timebase, Jump, Keys},
    skill_stairs::steps::{block, environment, platforms},
    skills::Response,
    state::{world, Col},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{cross, mul_mat, mv, tr, Mat3, Vec3},
    rng::Generator,
};
pub(super) use arms::hands;
pub(super) use legs::{midpoints_from_foot, solve_clearance};
use serde_json::{json, Value};

const CORE: [usize; 21] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 33, 34, 35, 69, 70, 71, 72, 83, 84, 85, 86,
];
#[derive(serde::Deserialize, Clone, Default)]
pub(super) struct Vault {
    pub height: f64,
    pub depth: f64,
    pub style: String,
    pub speed: f64,
    pub exit_speed: f64,
    pub approach: f64,
    pub departure: f64,
    pub before: f64,
    pub after: f64,
    pub left: bool,
    pub arm: f64,
    pub energy: f64,
    pub life: f64,
    pub seed: u64,
    pub hz: f64,
    pub exchange: bool,
    #[serde(skip)]
    pub approach_keys: Keys,
    #[serde(skip)]
    pub depart_keys: Keys,
}

pub(super) struct Plan {
    pub p: Vault,
    pub t: Col,
    pub d: f64,
    pub i: usize,
    pub j: usize,
    pub early: Stride,
    pub late: Stride,
    pub idx: usize,
    pub take: f64,
    pub u: Col,
    pub travel: f64,
    pub z: f64,
    pub r: World,
    pub root: Vec<Vec3>,
    pub path: Vec<Vec3>,
    pub launch: f64,
    pub catch: f64,
    pub rng: Generator,
    pub flip: f64,
}
#[derive(Default)]
struct Foot {
    pub j: usize,
    pub s: f64,
    pub hip: Vec<Vec3>,
    pub ank: Vec<Vec3>,
    pub calf: Vec<Vec3>,
    pub thigh: Vec<Vec3>,
    pub sole: Col,
    pub hinge: Vec<Vec3>,
}

impl Plan {
    pub fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }
    pub fn prior(&self, i: usize) -> &[Mat3; 87] {
        if self.t[i] < self.d * 0.5 {
            &self.early.r[i]
        } else {
            &self.late.r[i]
        }
    }
    pub fn base(&self, i: usize) -> Vec3 {
        if self.t[i] < self.d * 0.5 {
            self.early.root[i]
        } else {
            self.late.root[i]
        }
    }
    pub fn set(&mut self, j: usize, values: Vec<Mat3>) {
        for (row, m) in self.r.iter_mut().zip(values) {
            row[j] = m
        }
    }
    pub fn edge(&self, k: usize, w: &[f64]) -> Vec<Mat3> {
        let from = (0..self.t.len())
            .map(|i| self.prior(i)[k])
            .collect::<Vec<_>>();
        let to = self.r.iter().map(|r| r[k]).collect::<Vec<_>>();
        combine_rot(&from, &to, w)
    }
    fn regularize(&mut self, k: usize, width: f64, w: &[f64]) {
        let raw: Vec<_> = self.r.iter().map(|r| r[k]).collect();
        let rows: [Vec<Vec3>; 3] = std::array::from_fn(|j| {
            smooth3(
                &raw.iter().map(|m| m[j]).collect::<Vec<_>>(),
                width * self.p.hz,
            )
        });
        let seek: Vec<_> = (0..raw.len())
            .map(|i| near_rotation(std::array::from_fn(|j| rows[j][i])))
            .collect();
        self.set(k, combine_rot(&raw, &seek, w))
    }
}
fn window(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(t, a, b) * (1. - smoother(t, c, d))
}

/// Evaluate the support field once per phase from the low-rank style and
/// velocity coefficients, then project each joint back onto SO(3).
fn field(u: &[f64], mode: usize, speed: f64, life: f64, rng: &mut Generator) -> (Vec<Vec3>, World) {
    let table = group("support");
    let (b, var) = (table.arr("B"), table.arr("variation"));
    let v = ((speed - [4.69, 2.689, 2.165][mode]) / 1.48).clamp(-1., 1.);
    let mut coefficients: Vec<_> = b
        .row(mode)
        .iter()
        .zip(b.row(mode + 3))
        .map(|(&x, &y)| x + v * y)
        .collect();
    for (i, z) in rng.normals(3).into_iter().enumerate() {
        let factor = 0.138 * z.tanh() * life;
        for (c, &w) in coefficients.iter_mut().zip(var.row(i)) {
            *c += factor * w
        }
    }
    let mut r = world(u.len());
    let mut path = Vec::with_capacity(u.len());
    for (&x, row) in u.iter().zip(&mut r) {
        let theta = std::f64::consts::PI * ((x + 0.48) / 1.96).clamp(0., 1.);
        let mut pose = [0.; 192];
        for (k, block) in coefficients.as_chunks::<192>().0.iter().enumerate() {
            let w = (theta * k as f64).cos();
            for (y, &c) in pose.iter_mut().zip(block) {
                *y += c * w
            }
        }
        path.push([pose[0], pose[1], pose[2]]);
        for (k, m) in CORE.into_iter().zip(pose[3..].as_chunks::<9>().0) {
            row[k] = near_rotation(std::array::from_fn(|j| {
                std::array::from_fn(|l| m[3 * j + l])
            }));
        }
    }
    (path, r)
}

pub(super) fn schedule(mut p: Vault) -> Result<Plan, AjianError> {
    let (h, b, v) = (p.height, p.depth, p.speed);
    let idx = match p.style.as_str() {
        _ if p.exchange => 2,
        "seat" => 2,
        "double" => 1,
        "single" => 0,
        "auto" if h > 0.903 && v < 3.18 => 2,
        "auto" if v > 3.67 && b < 0.27 => 0,
        "auto" => 1,
        _ => return Err(AjianError::Message("Unknown vault style".into())),
    };
    p.style = ["single", "double", "seat"][idx].into();
    let end = if p.exit_speed == 0. { v } else { p.exit_speed };
    let clip = group("support").arr("reference").row(idx)[0];
    let drive = ((v - 2.15) / 2.85).clamp(0., 1.);
    let (lo, hi) = [(0.585, 0.722), (0.605, 0.831), (0.592, 0.815)][idx];
    let time = 0.40 * clip + 0.60 * (0.74 - 0.125 * drive) + 0.242 * (h - 1.) + 0.126 * (b - 0.156)
        - 0.073 * (p.energy - 1.)
        + [-0.031, 0.02, 0.055][idx];
    let duration = if p.exchange {
        (time + 0.063).clamp(lo, 0.881)
    } else {
        time.clamp(lo, hi)
    };
    let mut jump = Jump {
        before: p.before,
        after: p.after,
        hz: p.hz,
        seed: p.seed,
        arm: p.arm,
        life: p.life,
        ..Default::default()
    };
    let (t, d, i, j) = timebase(&jump, duration);
    let (normal, fast) = [(0.741, 0.844), (0.578, 0.663), (0.568, 0.694)][idx];
    let mut travel = d * (v * mix(normal, fast, drive)).clamp(1.566, 3.954);
    travel =
        (travel + 0.63 * (b - 0.156)).clamp([1.365, 1.123, 1.072][idx], [2.534, 1.778, 1.858][idx]);
    let z = if p.exchange {
        let span = 1.746 + 1.152 * (p.depth - 0.237) + 0.128 * ease(h, 0.821, 1.048);
        travel = (travel * 1.021).clamp(span, 2.09);
        0.523 * travel
    } else {
        [0.554, 0.428, 0.414][idx] * travel
    };
    let a0 = (v * (0.741 + 0.16 * drive)).clamp(2.018, 4.852);
    let a1 = (end * (0.708 + 0.14 * drive)).clamp(1.94, 4.64);
    let launch = (0.67 * a0 + 0.33 * travel / d).clamp(1.946, 4.65);
    let catch = (0.69 * a1 + 0.31 * travel / d).clamp(1.943, 4.65);
    let flip = if p.left { -1. } else { 1. };
    let take = if idx == 2 { -1. } else { 1. };
    p.approach_keys = (
        vec![[-1.15, flip * p.approach], [-0.284, 0.]],
        vec![
            [-1.056, v],
            [-0.635, 0.79 * v + 0.192 * a0],
            [-0.145, launch],
        ],
    );
    p.depart_keys = (
        vec![[0.306, 0.], [1.16, flip * p.departure]],
        vec![
            [0.165, catch],
            [0.643, 0.323 * catch + 0.633 * end],
            [1.037, end],
        ],
    );
    jump.approach_keys = p.approach_keys.clone();
    jump.depart_keys = p.depart_keys.clone();
    let early = runner(
        &jump,
        &t,
        i,
        if take < 0. { 0.287 + 0.5 } else { 0.287 },
        launch,
        0.,
        false,
    )?;
    let late = runner(&jump, &t, j, 0.073, catch, travel, true)?;
    let u: Col = t
        .iter()
        .map(|&x| interp(x, &[-0.347, 0., d, d + 0.347], &[-0.48, 0., 1., 1.48]))
        .collect();
    let mut rng = Generator::from_seed(p.seed + 3241);
    let (path, r) = field(&u, idx, v, p.life, &mut rng);
    Ok(Plan {
        p,
        t,
        d,
        i,
        j,
        early,
        late,
        idx,
        take,
        u,
        travel,
        z,
        r,
        path,
        root: vec![],
        launch,
        catch,
        rng,
        flip,
    })
}

pub(super) fn curve_root(a: &mut Plan) {
    let (p, t, d, k) = (&a.p, &a.t, a.d, a.idx);
    let q = ((p.height - 0.666) / 0.378).clamp(0., 1.);
    let top = if p.exchange {
        (p.height + 0.109).max(0.884)
    } else {
        (p.height + [0.332, 0.333, 0.133][k] + 0.025 * (p.energy - 1.))
            .max([1.122, 1.137, 0.983][k])
    };
    let y0 = [0.879, 0.862, 0.889][k] + 0.017 * q;
    let y1 = [0.839, 0.818, 0.816][k];
    let peak = d * [0.543, 0.494, 0.503][k];
    let pre = -0.097 - 0.019 * q;
    let catch = d + 0.114 + 0.034 * q;
    let height = hermite(
        t,
        &[
            -0.346,
            -0.213,
            pre,
            0.,
            peak,
            d,
            catch,
            catch + 0.207,
            catch + 0.34,
        ],
        &[
            0.87,
            0.843,
            0.764 - 0.027 * q,
            y0,
            top,
            y1,
            0.707 - 0.031 * q,
            0.833,
            0.856,
        ],
        &[
            0.,
            -0.456,
            0.,
            (top - y0) / peak * 1.67,
            0.,
            -((top - y1) / (d - peak) * 1.74).max(1.274),
            0.,
            0.416,
            0.,
        ],
    );
    let bias = |i: usize, j: usize| {
        a.path[i][j] - interp(t[i], &[0., d], &[a.path[a.i][j], a.path[a.j][j]])
    };
    let max_bias = (a.i..a.j).map(|i| bias(i, 1)).fold(0.16, f64::max);
    let step = a.travel / d;
    let z = hermite(
        t,
        &[-0.371, 0., d, d + 0.369],
        &[
            interp3(-0.371, t, &a.early.root)[2],
            0.,
            a.travel,
            interp3(d + 0.369, t, &a.late.root)[2],
        ],
        &[
            a.launch,
            0.42 * a.launch + 0.58 * step,
            0.53 * a.catch + 0.47 * step,
            a.catch,
        ],
    );
    let x = hermite(
        t,
        &[-0.349, pre, 0., peak, d, catch, catch + 0.273],
        &[0., 0.024 * a.take, 0.022 * a.take, -0.029, 0.019, 0.032, 0.],
        &[0.; 7],
    );
    a.root = t
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let base = a.base(i);
            let rel = interp(v, &[0., d], &[y0, y1]);
            let y = height[i]
                + 0.35
                    * window(v, -0.004, peak, peak, d)
                    * (rel + bias(i, 1) / max_bias * (top - rel) - height[i]);
            let mut y = mix(
                base[1],
                y,
                window(v, -0.306, pre - 0.017, catch + 0.012, catch + 0.241),
            );
            if k == 1 {
                y -= 0.103
                    * (1. - ease(p.height, 0.68, 0.912))
                    * (-((v - 0.067) / 0.156).powi(2)).exp()
            }
            if k == 0 {
                y -= 0.037
                    * (1. - ease(p.height, 0.68, 0.898))
                    * (-((v - 0.302) / 0.139).powi(2)).exp()
            }
            let forward = z[i]
                + 0.34
                    * limit(a.travel * bias(i, 2), -0.167, 0.153, 0.012)
                    * window(v, 0., d * 0.24, d * 0.72, d);
            let z = mix(
                base[2],
                forward,
                window(v, -0.356, -0.21, d + 0.207, d + 0.353),
            );
            let mut x = mix(
                base[0],
                x[i] + 0.673 * limit(a.path[i][0], -0.148, 0.148, 0.015),
                window(v, -0.291, pre, catch + 0.021, catch + 0.236),
            );
            if p.exchange {
                let change = (-((v / d - 0.64) / 0.19).powi(2)).exp();
                y -= 0.041 * change;
                x += 0.017 * change
            }
            [x, y, z]
        })
        .collect();
}
pub(super) fn prepare_pose(a: &mut Plan) {
    for k in CORE {
        let (pre, stop, start, post) = match k {
            69..=86 => (-0.236, 0.017, -0.017, 0.19),
            1..=5 => (-0.349, -0.064, 0.056, 0.356),
            _ => (-0.418, -0.089, 0.054, 0.412),
        };
        let w = a.col(|i| window(a.t[i], pre, stop, a.d + start, a.d + post));
        a.set(k, soften(&a.edge(k, &w), 0.025 * a.p.hz));
    }
    if a.idx == 1 {
        for (r, &t) in a.r.iter_mut().zip(&a.t) {
            let regular =
                (1. - ease(a.p.height, 0.663, 0.922)) * (-((t - 0.055) / 0.189).powi(2)).exp();
            for k in [2, 3, 4, 5, 6, 32] {
                let pitch = if k == 4 || k == 5 { 0.052 } else { 0.133 };
                r[k] = mul_mat(&xyz(pitch * regular, 0., 0.), &r[k])
            }
        }
    }
    if a.p.exchange {
        for (r, &u) in a.r.iter_mut().zip(&a.u) {
            let off = window(u, 0.198, 0.653, 0.755, 1.146);
            let look = window(u, 0.234, 0.577, 0.774, 1.18);
            for (k, z) in [
                (2, 0.495),
                (3, 0.534),
                (4, 0.342),
                (5, 0.156),
                (6, 0.612),
                (32, 0.576),
            ] {
                r[k] = mul_mat(&xyz(-0.162 * look, 0., z * off), &r[k])
            }
            for m in &mut r[1..4] {
                *m = mul_mat(&ry(0.117 * off), m)
            }
        }
    }
}
pub(super) fn end(a: &mut Plan, fade: [f64; 2]) -> Vec<Col> {
    let w = a.col(|i| window(a.t[i], -0.601, -0.363, a.d + fade[0], a.d + fade[1]));
    for (i, &weight) in w.iter().enumerate() {
        a.root[i] = mix3(a.base(i), a.root[i], weight)
    }
    for k in (1..=24).chain(32..=50).chain(69..=72).chain(83..=86) {
        a.set(k, a.edge(k, &w))
    }
    let mut rows = action::from_world(&a.root, &a.r);
    if a.p.left {
        rows = action::mirror(&rows);
        for (p, r) in a.root.iter_mut().zip(&rows) {
            p.copy_from_slice(&r[..3]);
        }
    }
    rows
}

pub(super) fn court(h: f64, z: f64, depth: f64, lo: f64, hi: f64, width: f64) -> Vec<Value> {
    let mut out = platforms(&[], &[0.], lo, hi, width, None, None, true);
    let mut pos = (lo / 0.88).ceil() * 0.88;
    while pos < hi {
        out.push(block(
            [0., 0.00051, pos],
            [width - 0.012, 0.00093, 0.0068],
            [0.726, 0.791, 0.735],
        ));
        pos += 0.88;
    }
    out.push(block(
        [0., 0.5 * h, z],
        [1.987, h - 0.018, depth],
        [0.541, 0.651, 0.61],
    ));
    out.push(block(
        [0., h - 0.009, z],
        [2., 0.022, depth + 0.013],
        [0.848, 0.699, 0.488],
    ));
    for s in [-1., 1.] {
        out.push(block(
            [s * 0.973, 0.5 * h, z],
            [0.046, h - 0.021, depth + 0.004],
            [0.416, 0.543, 0.506],
        ));
    }
    out
}
pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p: Vault =
        serde_json::from_value(cfg.clone()).map_err(|e| AjianError::Message(e.to_string()))?;
    let mut a = schedule(p)?;
    curve_root(&mut a);
    prepare_pose(&mut a);
    solve_clearance(&mut a);
    hands(&mut a);
    let rows = end(&mut a, [0.35, 0.591]);
    let lo = rows.iter().map(|r| r[2]).fold(f64::INFINITY, f64::min) - 1.32;
    let hi = rows.iter().map(|r| r[2]).fold(f64::NEG_INFINITY, f64::max) + 1.38;
    let width = (2. * rows.iter().map(|r| r[0].abs()).fold(0., f64::max) + 1.68).max(2.84);
    Ok(Response {
        rows,
        props: environment(court(a.p.height, a.z, a.p.depth, lo, hi, width)),
        events: json!([]),
    })
}
