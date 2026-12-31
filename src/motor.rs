//! `movement/motor.py` — posture and timing primitives over the neutral
//! rig, plus the `Performer` every procedural controller drives. The RNG
//! draw order is load-bearing: every `wave()` call consumes six draws and
//! the output bytes depend on the exact call sequence. `self.z` is the
//! zero vector (numpy `t*0`): adding it only normalizes `-0.0` signs, and
//! every site below reproduces those additions verbatim.

use crate::assets;
use crate::linalg::{clip, dot3, mul_mat, mv, norm, Mat3, NumpyTrig, Vec3};
use crate::np_tanh::tanh;
use crate::rig::{self, Rig, IDENTITY};
use crate::rng::Generator;
use crate::scipy_special::{delay, diff};

pub fn step(t: f64, start: f64, end: f64) -> f64 {
    let x = ((t - start) / (end - start)).clamp(0.0, 1.0);
    x * x * x * (10.0 + x * (6.0 * x - 15.0))
}

pub fn bump(t: f64, x: f64, s: f64) -> f64 {
    (-0.5 * ((t - x) / s).powi(2)).exp()
}

pub fn soften(a: f64, radius: f64) -> f64 {
    0.5 * (a + (a * a + radius * radius).sqrt())
}

pub fn softmin(x: f64, y: f64, r: f64) -> f64 {
    x - soften(x - y, r)
}

pub fn bound(s: f64) -> f64 {
    clip(s, 0.0, 1.0)
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mv_batch(m: &[Mat3], v: Vec3) -> Vec<Vec3> {
    m.iter().map(|mm| mv(mm, v)).collect()
}

fn sub_batch(a: &[Vec3], b: &[Vec3]) -> Vec<Vec3> {
    (0..a.len()).map(|i| sub3(a[i], b[i])).collect()
}

fn xz_norm_batch(a: &[Vec3]) -> Vec<f64> {
    a.iter()
        .map(|v| (v[0] * v[0] + v[2] * v[2]).sqrt())
        .collect()
}

/// Two-bone IK over frames; returns (M1, M2, mid, end).
#[allow(clippy::too_many_arguments)]
pub fn ik(
    rig: &Rig,
    j: usize,
    a_pos: &[Vec3],
    goal: &[Vec3],
    pole: &[Vec3],
    basis1: &[Mat3],
    basis2: &[Mat3],
    margin: f64,
    soft: f64,
) -> (Vec<Mat3>, Vec<Mat3>, Vec<Vec3>, Vec<Vec3>) {
    let n = a_pos.len();
    let u = rig::vec(rig, j + 1);
    let v = rig::vec(rig, j + 2);
    let a_len = norm(u);
    let b_len = norm(v);
    let mut m1 = Vec::with_capacity(n);
    let mut m2 = Vec::with_capacity(n);
    let mut mids = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);
    for f in 0..n {
        let delta = sub3(goal[f], a_pos[f]);
        let d = norm(delta);
        let x = {
            let nn = norm(delta).max(1e-10);
            [delta[0] / nn, delta[1] / nn, delta[2] / nn]
        };
        let mut span = if soft != 0.0 {
            softmin(d, a_len + b_len - margin, soft)
        } else {
            d.min(a_len + b_len - margin)
        };
        span = span.max((a_len - b_len).abs() + 0.001);
        let p = (a_len * a_len - b_len * b_len + span * span) / (2.0 * span);
        let h = (1e-12f64.max(a_len * a_len - p * p)).sqrt();
        let px = dot3(pole[f], x);
        let y = {
            let yy = sub3(pole[f], [x[0] * px, x[1] * px, x[2] * px]);
            let nn = norm(yy).max(1e-10);
            [yy[0] / nn, yy[1] / nn, yy[2] / nn]
        };
        let mid = add3(
            add3(a_pos[f], [x[0] * p, x[1] * p, x[2] * p]),
            [y[0] * h, y[1] * h, y[2] * h],
        );
        let end = add3(a_pos[f], [x[0] * span, x[1] * span, x[2] * span]);
        m1.push(mul_mat(
            &rig::align(mv(&basis1[f], u), sub3(mid, a_pos[f])),
            &basis1[f],
        ));
        m2.push(mul_mat(
            &rig::align(mv(&basis2[f], v), sub3(end, mid)),
            &basis2[f],
        ));
        mids.push(mid);
        ends.push(end);
    }
    (m1, m2, mids, ends)
}

pub fn hand_local(rig: &Rig, w: usize) -> Vec3 {
    let mut o = [0.0; 3];
    for c in 0..3 {
        o[c] = (rig.t[w + 1][c] + rig.t[w + 4][c] + rig.t[w + 7][c] + rig.t[w + 10][c]) * 0.25
            - rig.t[w][c];
    }
    o
}

pub fn hand_basis(rig: &Rig, w: usize, direction: Vec3, index: Vec3) -> Mat3 {
    rig::swing(
        hand_local(rig, w),
        sub3(rig.t[w + 1], rig.t[w + 10]),
        direction,
        index,
    )
}

/// Scalar-or-slice argument (numpy broadcast semantics).
#[derive(Clone)]
pub enum SV {
    S(f64),
    V(Vec<f64>),
}

impl SV {
    #[inline]
    pub fn at(&self, i: usize) -> f64 {
        match self {
            SV::S(v) => *v,
            SV::V(v) => v[i],
        }
    }
    pub fn shift(&self, f: f64) -> SV {
        match self {
            SV::S(a) => SV::S(a + f),
            SV::V(v) => SV::V(v.iter().map(|x| x + f).collect()),
        }
    }
    /// Broadcast to a fixed frame count.
    pub fn expand(&self, n: usize) -> Vec<f64> {
        (0..n).map(|i| self.at(i)).collect()
    }
}

pub type Ang3 = (SV, SV, SV);

pub fn sv3([x, y, z]: [Vec<f64>; 3]) -> Ang3 {
    (SV::V(x), SV::V(y), SV::V(z))
}

fn ang_shift(z: &[f64], a: &Ang3) -> [Vec<f64>; 3] {
    let n = z.len();
    let axes = [&a.0, &a.1, &a.2];
    let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for c in 0..3 {
        for i in 0..n {
            out[c][i] = z[i] + axes[c].at(i);
        }
    }
    out
}

/// The procedural performer. Mirrors `Performer` attribute-for-attribute.
pub struct Performer {
    pub hz: f64,
    pub n: usize,
    pub t: Vec<f64>,
    pub z: Vec<f64>,
    rng: Generator,
    /// Per-frame rotations for ids nodes (node 0 = identity); only ids rows
    /// are populated or read (the Python dict holds [0]+ids keys).
    pub d: Vec<[Mat3; 87]>,
    pub breath: Vec<f64>,
    pub root: Vec<Vec3>,
    /// hip/head/chest: per-frame angle arrays (z + f).
    pub hip: [Vec<f64>; 3],
    pub head: [Vec<f64>; 3],
    pub chest: [Vec<f64>; 3],
    /// Performer.p — the latest forward chain.
    pub p: Vec<[Vec3; 87]>,
}

impl Performer {
    /// The version-4 performer, the only one the engine still builds.
    pub fn new(dur: f64, seed: u64, hz: f64) -> Self {
        let n = (dur * hz).round_ties_even() as usize + 1;
        let t: Vec<f64> = (0..n).map(|i| i as f64 / hz).collect();
        let mut x = Performer {
            hz,
            n,
            t,
            z: vec![0.0; n],
            rng: Generator::from_seed(seed),
            d: vec![[IDENTITY; 87]; n],
            breath: Vec::new(),
            root: Vec::new(),
            hip: [Vec::new(), Vec::new(), Vec::new()],
            head: [Vec::new(), Vec::new(), Vec::new()],
            chest: [Vec::new(), Vec::new(), Vec::new()],
            p: Vec::new(),
        };
        // __init__ draws the chest lift wave, which no pose reads, before breath.
        x.skip_wave();
        let u = x.rng.uniform(0.0, 6.28);
        x.breath =
            x.t.iter()
                .map(|ti| (ti * 2.0 * std::f64::consts::PI / 3.81 + u).np_sin())
                .collect();
        x
    }

    /// Advance the generator past a wave upstream draws but no pose reads.
    pub fn skip_wave(&mut self) {
        for _ in 0..6 {
            self.rng.uniform(0.0, 1.0);
        }
    }

    /// Compact band-limited imperfections; six draws per call, in order.
    pub fn wave(&mut self, hz: f64) -> Vec<f64> {
        let two_pi = std::f64::consts::PI * 2.0;
        let lows = [0.32, 0.71, 1.2];
        let highs = [0.65, 1.14, 1.93];
        let mut omega = [0.0f64; 3];
        for i in 0..3 {
            omega[i] = hz * two_pi * self.rng.uniform(lows[i], highs[i]);
        }
        let mut phases = [0.0f64; 3];
        for p in phases.iter_mut() {
            *p = self.rng.uniform(0.0, 6.283);
        }
        let weights = [0.78, 0.36, 0.14];
        (0..self.n)
            .map(|i| {
                let t = self.t[i];
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += (t * omega[k] + phases[k]).np_sin() * weights[k];
                }
                acc
            })
            .collect()
    }

    /// Performer.A: turn(z + x, y, z).
    pub fn a(&self, x: &SV, y: &SV, z: &SV) -> Vec<Mat3> {
        (0..self.n)
            .map(|i| rig::turn(self.z[i] + x.at(i), y.at(i), z.at(i)))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spine(
        &mut self,
        x: SV,
        y: SV,
        z: SV,
        hip: Ang3,
        back: Ang3,
        chest: Ang3,
        head: Ang3,
        neck: Option<Ang3>,
    ) {
        let n = self.n;
        self.root = (0..n)
            .map(|i| [self.z[i] + x.at(i), y.at(i), z.at(i)])
            .collect();
        self.hip = ang_shift(&self.z, &hip);
        self.head = ang_shift(&self.z, &head);
        self.chest = ang_shift(&self.z, &chest);
        // The neck default draws wave(1.1) inside spine when None.
        let neck_arr: [Vec<f64>; 3] = match neck {
            Some(nv) => ang_shift(&self.z, &nv),
            None => {
                let w = self.wave(1.1);
                let mut out: [Vec<f64>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
                for i in 0..n {
                    out[0][i] =
                        0.58 * self.chest[0][i] + 0.28 * self.head[0][i] + 0.77 + 0.32 * w[i];
                    out[1][i] = 0.56 * self.chest[1][i] + 0.44 * self.head[1][i];
                    out[2][i] = self.chest[2][i] * 0.5 + self.head[2][i] * 0.47;
                }
                out
            }
        };
        // for j, ang in zip([1,2,3,4,5],[hip, back, chest, neck, head]) —
        // hip/head/chest were z-shifted at storage; the loop re-adds z the
        // same way Python's A(*ang) does.
        for i in 0..n {
            let z = self.z[i];
            self.d[i][1] = rig::turn(z + self.hip[0][i], self.hip[1][i], self.hip[2][i]);
            self.d[i][2] = rig::turn(z + back.0.at(i), back.1.at(i), back.2.at(i));
            self.d[i][3] = rig::turn(z + self.chest[0][i], self.chest[1][i], self.chest[2][i]);
            self.d[i][4] = rig::turn(z + neck_arr[0][i], neck_arr[1][i], neck_arr[2][i]);
            self.d[i][5] = rig::turn(z + self.head[0][i], self.head[1][i], self.head[2][i]);
        }
    }

    /// Ankle centers in m; caps pelvis elevation by the actor's exact leg
    /// reach with a smooth softmin, then solves both legs.
    pub fn feet(
        &mut self,
        left: Vec<Vec3>,
        right: Vec<Vec3>,
        angs: [(f64, f64, f64); 2],
        poles: [f64; 2],
    ) {
        let angs = angs.map(|a| (SV::S(a.0), SV::S(a.1), SV::S(a.2)));
        feet_array::feet(self, left, right, &angs, &poles.map(SV::S));
    }

    pub fn planted(&mut self, gap: f64, stagger: f64, angle: f64) {
        let n = self.n;
        let left: Vec<Vec3> = (0..n)
            .map(|i| [self.z[i] - gap / 2.0, 0.077, stagger / 2.0])
            .collect();
        let right: Vec<Vec3> = (0..n)
            .map(|i| [self.z[i] + gap / 2.0, 0.077, -stagger / 2.0])
            .collect();
        self.feet(
            left,
            right,
            [(0.0, -angle, 1.0), (0.0, angle, -1.0)],
            [-12.0, 12.0],
        );
    }

    /// Collar rotation as the shoulder girdle protracts; needs Performer.p
    /// (callers run feet()/planted() first) and redraws wave(1.35).
    pub fn shoulder(&mut self, s: f64, rise: &SV, forward: &SV) -> Vec<Vec3> {
        let rig = assets::rig();
        let j = if s == -1.0 { 7usize } else { 33usize };
        let w = self.wave(1.35);
        for i in 0..self.n {
            let ang = rig::turn(
                self.z[i],
                -s * forward.at(i),
                s * (rise.at(i) + 0.42 * self.breath[i] + 0.24 * w[i]),
            );
            self.d[i][j - 1] = mul_mat(&self.d[i][3], &ang);
        }
        // Only the arm joint moves; the rest of the chain stays as it was.
        let arm = rig::vec(rig, j);
        for i in 0..self.n {
            self.p[i][j] = add3(self.p[i][j - 1], mv(&self.d[i][j - 1], arm));
        }
        (0..self.n).map(|i| self.p[i][j]).collect()
    }

    pub fn fingers(&mut self, s: f64, curl: &SV, press: f64, open_hand: f64, flex_lag: f64) {
        let j = if s < 0.0 { 9usize } else { 35usize };
        let n = self.n;
        let c: Vec<f64> = (0..n).map(|i| bound(self.z[i] + curl.at(i))).collect();
        for i in 0..4usize {
            let a = j + 1 + 3 * i;
            let w = self.wave(1.6);
            let mut g: Vec<f64> = (0..n)
                .map(|t| (c[t] + 0.018 * w[t]) * (0.72 + i as f64 * 0.17))
                .collect();
            if flex_lag != 0.0 {
                g = delay(&g, flex_lag * (i as f64 - 1.0) * 0.013);
            }
            let f0: Vec<f64> = (0..n)
                .map(|t| -s * ((9.0 + 20.0 * g[t]) + press * 7.0 - 5.0 * open_hand))
                .collect();
            let mut f1: Vec<f64> = (0..n)
                .map(|t| -s * ((3.0 + 43.0 * g[t]) + press * 4.0 - 4.0 * open_hand))
                .collect();
            let mut f2: Vec<f64> = (0..n)
                .map(|t| -s * (1.0 + 23.0 * g[t] + press * 4.0))
                .collect();
            if flex_lag != 0.0 {
                f1 = delay(&f1, 0.024 * flex_lag);
                f2 = delay(&f2, 0.043 * flex_lag);
            }
            let twist = (i as f64 - 1.25) * (0.68 + open_hand * 2.45);
            for t in 0..n {
                self.d[t][a] = mul_mat(&self.d[t][j], &rig::turn(twist, 0.0, f0[t]));
                self.d[t][a + 1] = mul_mat(&self.d[t][a], &rig::turn(0.0, 0.0, f1[t]));
                self.d[t][a + 2] = mul_mat(&self.d[t][a + 1], &rig::turn(0.0, 0.0, f2[t]));
            }
        }
        for t in 0..n {
            self.d[t][j + 13] = mul_mat(
                &self.d[t][j],
                &rig::turn(6.0 + open_hand * 8.0, -s * 6.0, s * (4.0 - press * 11.0)),
            );
            self.d[t][j + 14] = mul_mat(
                &self.d[t][j + 13],
                &rig::turn(2.0, -s * 6.0, -s * (3.0 + 4.0 * press)),
            );
            self.d[t][j + 15] = mul_mat(
                &self.d[t][j + 14],
                &rig::turn(0.0, 0.0, -s * (5.0 + press * 3.0)),
            );
        }
    }

    /// The relaxed-stance arm; every channel may be scalar or per-frame.
    #[allow(clippy::too_many_arguments)]
    pub fn free(
        &mut self,
        s: f64,
        ang: SV,
        spread: SV,
        bend: SV,
        swivel: SV,
        lift: SV,
        forward: SV,
        bias: SV,
        hand: SV,
        curl: SV,
        weight: SV,
    ) {
        let spread = spread.shift(3.6);
        let bias = bias.shift(0.65);
        let j = if s < 0.0 { 7usize } else { 33usize };
        self.shoulder(s, &lift, &forward);
        let cy = self.chest[1].clone();
        let cy_delayed = delay(&cy, 0.113);
        let lag: Vec<f64> = (0..self.n).map(|i| cy_delayed[i] - cy[i]).collect();
        let twist: Vec<f64> = (0..self.n)
            .map(|i| (cy[i] * 0.93 + lag[i] * 0.73) * weight.at(i))
            .collect();
        // w1 = .83*wave(.82) + .27*wave(2) + .28*breath — two wave calls.
        let wa = self.wave(0.82);
        let wb = self.wave(2.0);
        let w1: Vec<f64> = (0..self.n)
            .map(|i| 0.83 * wa[i] + 0.27 * wb[i] + 0.28 * self.breath[i])
            .collect();
        let u: Vec<f64> = (0..self.n).map(|i| ang.at(i) + 0.71 * w1[i]).collect();
        let cp = self.chest[0].clone();
        let cp_delayed = delay(&cp, 0.12);
        let dcp = diff(&cp_delayed);
        let cr = self.chest[2].clone();
        let u052 = delay(&u, 0.052);
        let u094 = delay(&u, 0.094);
        let w104 = delay(&w1, 0.04);
        for i in 0..self.n {
            self.d[i][j] = rig::turn(
                self.z[i] + 5.8 + u[i] + 0.012 * dcp[i],
                twist[i] - s * (14.8 + swivel.at(i)),
                s * (-14.7 + spread.at(i) + 0.46 * w1[i]) + 0.37 * cr[i],
            );
            self.d[i][j + 1] = rig::turn(
                self.z[i] + -17.5 + u052[i] - bend.at(i) + 0.67 * w1[i],
                twist[i] - s * (31.0 + swivel.at(i) * 1.1) + lag[i] * 0.45,
                s * (-27.3 + spread.at(i) + bias.at(i)) + cr[i] * 0.28,
            );
            self.d[i][j + 2] = rig::turn(
                self.z[i] + -3.5 + u094[i] - bend.at(i) * 0.74 + hand.at(i) + w1[i],
                twist[i] - s * (22.5 + swivel.at(i)) + lag[i] * 0.68,
                s * (-24.1 + spread.at(i) + bias.at(i)) + cr[i] * 0.34,
            );
            let wrist_rest = rig::turn(
                self.z[i] + -5.3 + 2.0 * w104[i],
                -s * (3.7 + 1.05 * w1[i]),
                s * (-2.8 + 1.17 * w1[i]),
            );
            self.d[i][j + 2] = mul_mat(&self.d[i][j + 2], &wrist_rest);
        }
        // dist = .021*tanh(diff(u)/23) + .043*tanh(diff(cy)/49)*s
        let du = diff(&u);
        let dcy = diff(&cy);
        let dist: Vec<f64> = (0..self.n)
            .map(|i| 0.021 * tanh(du[i] / 23.0) + 0.043 * tanh(dcy[i] / 49.0) * s)
            .collect();
        let curl_v: Vec<f64> = (0..self.n)
            .map(|i| curl.at(i) + 0.024 * w1[i] + dist[i])
            .collect();
        self.fingers(s, &SV::V(curl_v), 0.0, 0.0, 1.0);
    }

    /// The sprint crop: Python's `crop` walks vars(x) and slices every
    /// length-n ndarray to [lo, hi). The rng survives (never redrawn after
    /// crop); z stays zeros.
    pub fn crop(&mut self, lo: usize, hi: usize) {
        let take = |v: &Vec<f64>| -> Vec<f64> { v[lo..hi].to_vec() };
        self.t = take(&self.t);
        self.root = self.root[lo..hi].to_vec();
        self.breath = take(&self.breath);
        self.d = self.d[lo..hi].to_vec();
        self.p = self.p[lo..hi].to_vec();
        self.hip = [take(&self.hip[0]), take(&self.hip[1]), take(&self.hip[2])];
        self.head = [
            take(&self.head[0]),
            take(&self.head[1]),
            take(&self.head[2]),
        ];
        self.chest = [
            take(&self.chest[0]),
            take(&self.chest[1]),
            take(&self.chest[2]),
        ];
        self.n = hi - lo;
    }

    /// World root and per-joint local quaternions of every frame.
    pub fn finish(&self) -> (Vec<Vec3>, Vec<Vec<[f64; 4]>>) {
        (self.root.clone(), rig::pack(assets::rig(), &self.d))
    }
}

/// feet() with array-valued angle/pole channels (the gait lanes' shape).
/// Lives beside Performer so both share the cap/IK structure.
#[doc(hidden)]
pub mod feet_array {
    use super::*;

    pub fn feet(
        x: &mut Performer,
        left: Vec<Vec3>,
        right: Vec<Vec3>,
        angs: &[(SV, SV, SV); 2],
        poles: &[SV; 2],
    ) {
        let rig = assets::rig();
        let goals = [left, right];
        for (idx, j) in [69usize, 83usize].into_iter().enumerate() {
            let goal = &goals[idx];
            let delta: Vec<Vec3> = x.d.iter().map(|dm| mv(&dm[1], rig::vec(rig, j))).collect();
            let lmax = norm(rig::vec(rig, j + 1)) + norm(rig::vec(rig, j + 2)) - 0.0011;
            let h: Vec<Vec3> = (0..x.n).map(|i| add3(x.root[i], delta[i])).collect();
            let flat = xz_norm_batch(&sub_batch(&h, goal));
            for i in 0..x.n {
                let ceil = goal[i][1] - delta[i][1]
                    + (1e-4f64.max(lmax * lmax - flat[i] * flat[i])).sqrt();
                x.root[i][1] = softmin(x.root[i][1], ceil, 0.0047);
            }
        }
        x.p = rig::chain(rig, &x.root, &x.d);
        let mut d = std::mem::take(&mut x.d);
        for (idx, j) in [69usize, 83usize].into_iter().enumerate() {
            let f = &angs[idx];
            let po = &poles[idx];
            let y: Vec<f64> = (0..x.n).map(|i| po.at(i) + 0.31 * x.hip[1][i]).collect();
            let basis2_y: Vec<f64> = (0..x.n).map(|i| 0.48 * y[i] + 0.52 * f.1.at(i)).collect();
            let basis1 = x.a(&SV::S(0.0), &SV::V(y), &SV::S(0.0));
            let pole = mv_batch(&basis1, [0.0, 0.0, 1.0]);
            let basis2 = x.a(&SV::S(0.0), &SV::V(basis2_y), &SV::S(0.0));
            let a_pos: Vec<Vec3> = (0..x.n).map(|i| x.p[i][j]).collect();
            let (m1, m2, _, _) = ik(
                rig,
                j,
                &a_pos,
                &goals[idx],
                &pole,
                &basis1,
                &basis2,
                0.00025,
                0.0,
            );
            let foot = x.a(&f.0, &f.1, &f.2);
            for i in 0..x.n {
                d[i][j] = m1[i];
                d[i][j + 1] = m2[i];
                d[i][j + 2] = foot[i];
                d[i][j + 3] = foot[i];
            }
        }
        x.d = d;
        x.p = rig::chain(rig, &x.root, &x.d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_shape() {
        assert_eq!(step(-1.0, 0.0, 1.0), 0.0);
        assert_eq!(step(2.0, 0.0, 1.0), 1.0);
        assert_eq!(step(0.5, 0.0, 1.0), 0.5);
    }

    #[test]
    fn performer_draw_order_deterministic() {
        // Two performers with the same seed must produce identical waves.
        let mut a = Performer::new(1.0, 7, 30.0);
        let mut b = Performer::new(1.0, 7, 30.0);
        let wa = a.wave(0.5);
        let wb = b.wave(0.5);
        assert_eq!(wa, wb);
    }
}
