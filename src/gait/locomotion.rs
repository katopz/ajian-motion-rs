//! `movement/locomotion.py` — generic neutral-rig planar gait (walk), plus
//! the shared foot-rocker machinery the run and sprint lanes reuse. Units:
//! s, m, degrees; inputs are intent, never a motion clip.

use crate::actor::{armkey, md, span, universal};
use crate::assets;
use crate::fma::Fused;
use crate::linalg::{mul_mat, mv, unit, NumpyTrig, Vec3};
use crate::motor::{step, sv3, Performer, SV};
use crate::rig::{self, RAD};
use crate::scipy_interp::{cubic_spline_clamped, CubicSpline, Pchip};
use crate::scipy_special::delay;

/// The underside of a plain foot: five support points, each a row of
/// coefficients on `[cos(pitch), sin(pitch), cos(toe), sin(toe)]`.
const SOLE: [[f64; 4]; 5] = [
    [-0.064, 0.04, 0.0, 0.0],
    [-0.075, 0.023, 0.0, 0.0],
    [-0.075, -0.09, 0.0, 0.0],
    [-0.05, -0.104, -0.025, -0.035],
    [-0.05, -0.104, -0.017, -0.062],
];

/// Rows at which Accelerate's `(n, 4) @ (4, 5)` leaves its small-matrix kernel.
const GEMM_ROWS: usize = 320;

/// `locomotion.floor_pitch` over a whole clip: the ankle height that rests the
/// rolled foot on the floor.
///
/// It takes the clip, not one frame, because the last bit of upstream's matrix
/// product depends on the row count (measured for every n in 1..=319 and on
/// samples up to 541): below [`GEMM_ROWS`] the first four columns sum two fused pairs,
/// the fifth is a fused chain and the odd last row does not fuse; from there
/// on every entry is the fused chain.
pub fn floor_pitch(pitch: &[f64], toe: &[f64]) -> Vec<f64> {
    let n = pitch.len();
    let chain = |v: &[f64; 4], c: &[f64; 4]| {
        v[3].fused(c[3], v[2].fused(c[2], v[1].fused(c[1], v[0] * c[0])))
    };
    let pairs =
        |v: &[f64; 4], c: &[f64; 4]| v[2].fused(c[2], v[0] * c[0]) + v[3].fused(c[3], v[1] * c[1]);
    let plain =
        |v: &[f64; 4], c: &[f64; 4]| (v[0] * c[0] + v[2] * c[2]) + (v[1] * c[1] + v[3] * c[3]);
    pitch
        .iter()
        .zip(toe)
        .enumerate()
        .map(|(i, (pitch, toe))| {
            let (p, q) = (RAD * pitch, RAD * toe);
            let v = [p.np_cos(), p.np_sin(), q.np_cos(), q.np_sin()];
            let lowest = SOLE
                .iter()
                .enumerate()
                .map(|(col, c)| {
                    if n >= GEMM_ROWS {
                        chain(&v, c)
                    } else if n % 2 == 1 && i == n - 1 {
                        plain(&v, c)
                    } else if col < 4 {
                        pairs(&v, c)
                    } else {
                        chain(&v, c)
                    }
                })
                .fold(f64::INFINITY, f64::min);
            -lowest + 0.00033
        })
        .collect()
}

/// How far the support point sits from the ankle as the foot rolls.
pub fn rocker(ang: f64, toe: f64) -> f64 {
    let p = RAD * ang;
    let q = RAD * toe;
    let heel = -0.019 * (1.0 - p.np_cos()) + 0.0752 * p.np_sin();
    let ball = 0.09666 * (1.0 - p.np_cos())
        + 0.05370 * p.np_sin()
        + 0.0518 * (1.0 - q.np_cos())
        + 0.0215 * q.np_sin();
    if ang < 0.0 {
        heel
    } else {
        ball
    }
}

/// Retain rigid heel / ball anchors in stance; relax the toe lever in swing.
pub fn rollweight(u: f64, r: f64) -> f64 {
    md(
        1.0 - span(u, 0.548, 0.815, 0.854, 0.965),
        1.0 - span(u, 0.346, 0.571, 0.812, 0.923),
        r,
    )
}

/// `locomotion.footart` — the hand-drawn foot curves over one stride. Each is
/// sampled inside its own knot range, as upstream's `herm` does.
pub struct FootArt {
    gain: f64,
    pitch: Pchip,
    toe: Pchip,
    toe_end: f64,
    /// Where the toe curve hands over to the pitch curve.
    relax: (f64, f64),
    lift: Pchip,
    advance: CubicSpline,
    lift_off: f64,
    flare: [f64; 4],
}

/// One frame of [`FootArt`].
pub struct FootPose {
    pub pitch: f64,
    pub toe: f64,
    pub lift: f64,
    /// Fraction of the stride the foot has swung forward.
    pub advance: f64,
    pub flare: f64,
}

impl FootArt {
    pub fn walk(step_l: f64) -> Self {
        FootArt {
            gain: (0.58 + step_l * 0.65).clamp(0.78, 1.14),
            pitch: Pchip::new(
                &[
                    0.0, 0.036, 0.102, 0.337, 0.396, 0.45, 0.486, 0.51, 0.54, 0.569, 0.625, 0.68,
                    0.731, 0.796, 0.856, 0.937, 1.0,
                ],
                &[
                    -14.4, -7.0, 0.0, 0.0, 2.0, 8.82, 19.47, 29.63, 45.0, 54.0, 59.0, 50.0, 32.0,
                    10.0, -1.3, -13.0, -14.4,
                ],
            ),
            toe: Pchip::new(
                &[0.0, 0.42, 0.48, 0.512, 0.54, 0.57, 0.592, 0.632, 0.662],
                &[0.0, 0.03, 0.92, 5.2, 15.8, 30.35, 39.0, 56.0, 58.0],
            ),
            toe_end: 0.662,
            relax: (0.632, 0.676),
            lift: Pchip::new(
                &[
                    0.0, 0.543, 0.561, 0.58, 0.60, 0.625, 0.68, 0.746, 0.802, 0.854, 0.91, 0.945,
                    0.962, 0.984, 1.0,
                ],
                &[
                    0.0, 0.0, 0.0036, 0.010, 0.017, 0.028, 0.051, 0.042, 0.022, 0.018, 0.01966,
                    0.01631, 0.01337, 0.0068, 0.0,
                ],
            ),
            advance: cubic_spline_clamped(
                &[
                    0.542, 0.598, 0.655, 0.71, 0.764, 0.814, 0.86, 0.90, 0.937, 0.972, 1.0,
                ],
                &[
                    0.0, 0.026, 0.11, 0.261, 0.470, 0.655, 0.806, 0.90794, 0.9655, 0.9958, 1.0,
                ],
            ),
            lift_off: 0.542,
            flare: [0.55, 0.734, 0.825, 0.974],
        }
    }

    pub fn run(step_l: f64) -> Self {
        let f = ((step_l - 0.716) / 0.22).clamp(0.0, 1.0);
        FootArt {
            gain: 1.0,
            pitch: Pchip::new(
                &[
                    0.0, 0.055, 0.142, 0.191, 0.25, 0.301, 0.335, 0.382, 0.48, 0.535, 0.64, 0.72,
                    0.815, 0.911, 0.967, 1.0,
                ],
                &[
                    -7.6, -0.5, 0.0, 2.7, 11.0, 24.0, 42.0, 58.0, 71.0, 74.0, 63.0, 38.0, 2.0,
                    -14.0, -12.0, -7.6,
                ],
            ),
            toe: Pchip::new(
                &[0.0, 0.21, 0.265, 0.304, 0.34, 0.382, 0.425],
                &[0.0, 0.45, 1.5, 7.0, 19.0, 40.0, 59.0],
            ),
            toe_end: 0.425,
            relax: (0.389, 0.478),
            lift: Pchip::new(
                &[
                    0.0, 0.338, 0.38, 0.43, 0.54, 0.609, 0.684, 0.782, 0.845, 0.90, 0.958, 0.987,
                    1.0,
                ],
                &[
                    0.0,
                    0.0,
                    0.027,
                    0.066,
                    0.121 + 0.055 * f,
                    0.124 + 0.044 * f,
                    0.112 + 0.022 * f,
                    0.087,
                    0.073,
                    0.0615,
                    0.0275,
                    0.006,
                    0.0,
                ],
            ),
            advance: cubic_spline_clamped(
                &[
                    0.34, 0.42, 0.508, 0.587, 0.687, 0.765, 0.85, 0.913, 0.971, 1.0,
                ],
                &[
                    0.0, 0.026, 0.094, 0.212, 0.43, 0.611, 0.82, 0.93, 0.989, 1.0,
                ],
            ),
            lift_off: 0.34,
            flare: [0.36, 0.548, 0.718, 0.948],
        }
    }

    pub fn at(&self, u: f64) -> FootPose {
        let cyclic = u.clamp(0.0, 1.0);
        let pitch = self.gain * self.pitch.eval(cyclic);
        let toe = self.gain * self.toe.eval(u.clamp(0.0, self.toe_end));
        let [a, b, c, d] = self.flare;
        FootPose {
            pitch,
            toe: pitch - (pitch - toe).max(0.0) * (1.0 - step(u, self.relax.0, self.relax.1)),
            lift: self.gain * self.lift.eval(cyclic),
            advance: self.advance.eval(u.max(self.lift_off)),
            flare: span(u, a, b, c, d),
        }
    }
}

/// Steps per second at a walking speed.
fn cadence(speed: f64) -> f64 {
    (1.89 + (if speed <= 1.2 { 0.606 } else { 1.041 }) * (speed - 1.2)).clamp(1.46, 2.21)
}

/// The planned foot channels of one leg, whichever lane planned them.
pub struct FootPath {
    pub ank: Vec<Vec3>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub yaw: Vec<f64>,
    pub pole: Vec<f64>,
}

/// `locomotion.path` — per-frame foot trajectory for one side.
fn path(x: &Performer, s: f64, beat: &[f64], offset: f64, step_l: f64) -> FootPath {
    let n = x.n;
    let cycle = 2.0 * step_l;
    let mut u = vec![0.0f64; n];
    let mut k = vec![0.0f64; n];
    for i in 0..n {
        let b = beat[i];
        u[i] = if s > 0.0 { b } else { b + 0.5 } % 1.0;
        k[i] = b - u[i];
    }
    let art = FootArt::walk(step_l);
    let mut a = vec![0.0f64; n];
    let mut ab = vec![0.0f64; n];
    let mut lift = vec![0.0f64; n];
    let mut adv = vec![0.0f64; n];
    let mut flare = vec![0.0f64; n];
    for i in 0..n {
        let foot = art.at(u[i]);
        a[i] = foot.pitch;
        ab[i] = foot.toe;
        lift[i] = foot.lift;
        adv[i] = foot.advance;
        flare[i] = foot.flare;
    }
    let mut yaw = vec![0.0f64; n];
    let mut width = vec![0.0f64; n];
    for i in 0..n {
        let k_i = k[i];
        yaw[i] = s
            * (5.27
                + 1.45 * flare[i]
                + 0.47 * md((3.27 * k_i).np_sin(), (3.27 * (k_i + 1.0)).np_sin(), adv[i]));
        width[i] =
            0.054 + 0.0017 * md((4.12 * k_i).np_cos(), (4.12 * (k_i + 1.0)).np_cos(), adv[i]);
    }
    let mut z = vec![0.0f64; n];
    let mut dx = vec![0.0f64; n];
    for i in 0..n {
        z[i] = (k[i] + adv[i] - offset) * cycle + step_l * 0.452;
        dx[i] = s * (width[i] + 0.032 * flare[i]);
    }
    let mut ank = vec![[0.0f64; 3]; n];
    let floor = floor_pitch(&a, &ab);
    for i in 0..n {
        let pivot = rocker(a[i], ab[i]) * rollweight(u[i], 0.0);
        let yaw_rad = yaw[i] * RAD;
        ank[i] = [
            x.z[i] + dx[i] + pivot * yaw_rad.np_sin(),
            floor[i] + lift[i],
            z[i] + pivot * yaw_rad.np_cos(),
        ];
    }
    let pole: Vec<f64> = (0..n)
        .map(|i| yaw[i] * 0.55 + s * (0.8 + flare[i] * 2.43))
        .collect();
    FootPath {
        ank,
        a,
        b: ab,
        yaw,
        pole,
    }
}

/// `locomotion.place` — solve both legs, then bend the toes.
pub fn place(x: &mut Performer, legs: &[FootPath; 2]) {
    let angs = [0, 1].map(|i| {
        (
            SV::V(legs[i].a.clone()),
            SV::V(legs[i].yaw.clone()),
            SV::S(0.0),
        )
    });
    let poles = [0, 1].map(|i| SV::V(legs[i].pole.clone()));
    crate::motor::feet_array::feet(x, legs[0].ank.clone(), legs[1].ank.clone(), &angs, &poles);
    for (toe, o) in [72usize, 86].into_iter().zip(legs) {
        for i in 0..x.n {
            x.d[i][toe] = rig::turn(x.z[i] + o.b[i], o.yaw[i], 0.0);
        }
    }
    x.p = rig::chain(assets::rig(), &x.root, &x.d);
}

/// `locomotion.movearms` — counter-rotation drives the shoulders; humerus
/// and wrist turn later.
fn movearms(x: &mut Performer, phi: &[f64], act: &SV, sw: &[f64], amp: f64) {
    let rig = assets::rig();
    let n = x.n;
    let pi = std::f64::consts::PI;
    for s in [-1.0f64, 1.0] {
        let j = armkey(s);
        let u: Vec<f64> = (0..n)
            .map(|i| if s > 0.0 { phi[i] } else { phi[i] + pi })
            .collect();
        let wq = x.wave(0.49);
        let q: Vec<f64> = (0..n)
            .map(|i| (1.0 + 0.043 * s + 0.038 * wq[i] + 0.036 * sw[i]) * amp)
            .collect();
        let rise: Vec<f64> = (0..n)
            .map(|i| {
                s * 0.49 * sw[i]
                    + 0.81 * (u[i] + 0.47).np_sin()
                    + 0.38 * (2.0 * u[i] - 0.44).np_cos()
            })
            .collect();
        let reach: Vec<f64> = (0..n)
            .map(|i| 2.6 - 4.24 * (u[i] - 0.246).np_cos() * q[i])
            .collect();
        let act_v = act.expand(n);
        let rise_act: Vec<f64> = rise.iter().zip(&act_v).map(|(r, a)| r * a).collect();
        let reach_act: Vec<f64> = reach.iter().zip(&act_v).map(|(r, a)| r * a).collect();
        x.free(
            s,
            SV::V(sw.iter().map(|w| 0.11 * w).collect()),
            SV::V(act_v.iter().map(|a| 0.94 + 0.86 * a).collect()),
            SV::V(sw.iter().map(|w| 0.38 * w).collect()),
            SV::S(0.0),
            SV::V(rise_act),
            SV::V(reach_act),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.32),
            SV::S(1.0),
        );
        let ua: Vec<f64> = (0..n)
            .map(|i| {
                3.97 + 14.64 * (u[i] - 0.304).np_cos() * q[i] + 0.75 * (2.0 * u[i] - 0.2).np_sin()
            })
            .collect();
        let ba: Vec<f64> = (0..n)
            .map(|i| {
                15.0 - 6.23 * (u[i] - 0.02).np_cos()
                    + 0.84 * s
                    + 1.46 * sw[i]
                    + 0.79 * (2.0 * u[i] + 0.28).np_cos()
            })
            .collect();
        let lateral: Vec<f64> = (0..n)
            .map(|i| {
                17.94
                    + 1.61 * (u[i] - 0.12).np_cos()
                    + 1.1 * (2.0 * u[i] + 0.51).np_sin()
                    + 0.28 * s
            })
            .collect();
        let fa: Vec<f64> = (0..n)
            .map(|i| {
                3.72 + 14.78 * q[i] * (u[i] - 0.502).np_cos() - ba[i]
                    + 0.72 * (2.0 * u[i] - 0.66).np_sin()
            })
            .collect();
        let ba_d = delay(&ba, 0.043 * x.hz / 30.0);
        let wa: Vec<f64> = (0..n)
            .map(|i| {
                5.94 + 14.3 * q[i] * (u[i] - 0.695).np_cos() - 0.876 * ba_d[i]
                    + 0.71 * (2.0 * u[i] - 0.8).np_sin()
            })
            .collect();
        let inward: Vec<f64> = (0..n)
            .map(|i| 3.92 - 6.4 * (u[i] - 0.372).np_cos())
            .collect();
        // arm / fore / palm / twist / U / F / idx per frame, mats via align.
        let mut m0 = Vec::with_capacity(n);
        let mut m1v = Vec::with_capacity(n);
        let mut m2v = Vec::with_capacity(n);
        for i in 0..n {
            let la = lateral[i] * RAD;
            let arm = [
                s * la.np_sin(),
                -la.np_cos() * (ua[i] * RAD).np_cos(),
                -la.np_cos() * (ua[i] * RAD).np_sin(),
            ];
            let fore = [
                s * (0.196 - 0.066 * (-fa[i] * RAD).np_sin()),
                -(fa[i] * RAD).np_cos(),
                -(fa[i] * RAD).np_sin(),
            ];
            let palm = [
                s * (0.172 - 0.099 * (-wa[i] * RAD).np_sin()),
                -(wa[i] * RAD).np_cos(),
                -(wa[i] * RAD).np_sin(),
            ];
            let twist = rig::turn(0.0, -s * inward[i], 0.0);
            let fore = mv(&twist, unit(fore));
            let palm = mv(&twist, unit(palm));
            let uu = rig::turn(ua[i], -s * 9.0, -s * 12.0);
            let ff = rig::turn(fa[i], -s * (14.0 + inward[i]), -s * 31.0);
            let idx_off = 0.28 + 0.08 * sw[i];
            let idx = [
                -s * idx_off,
                (-wa[i] * RAD).np_sin(),
                (-wa[i] * RAD).np_cos(),
            ];
            let mat0 = mul_mat(&rig::align(mv(&uu, rig::vec(rig, j + 1)), arm), &uu);
            let mat1 = mul_mat(&rig::align(mv(&ff, rig::vec(rig, j + 2)), fore), &ff);
            let mat2 = crate::motor::hand_basis(rig, j + 2, palm, idx);
            m0.push(mat0);
            m1v.push(mat1);
            m2v.push(mat2);
        }
        // D[j+i] = blend(D[j+i], m, act) — per-frame blend with act weights.
        for i in 0..n {
            let previous = x.d[i][j + 2];
            for (c, new) in [m0[i], m1v[i], m2v[i]].into_iter().enumerate() {
                x.d[i][j + c] = rig::blend_frames(&[x.d[i][j + c]], &[new], &[act_v[i]])[0];
            }
            rig::carry_digits(&mut x.d[i], j + 2, &previous);
        }
    }
    x.p = rig::chain(rig, &x.root, &x.d);
}

/// `locomotion.upper`.
fn upper(x: &mut Performer, phi: &[f64], root_z: &[f64], h: &[f64], weight: &SV) {
    let n = x.n;
    let b = x.breath.clone();
    let sw = x.wave(0.69);
    let mut hip = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut chest = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut head = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut side = vec![0.0f64; n];
    for i in 0..n {
        let p1 = 2.0 * phi[i];
        hip[0][i] = 2.47 + 0.9 * (p1 - 0.78).np_sin();
        hip[1][i] = -7.47 * (phi[i] - 0.047).np_cos() - 0.6 * (p1 + 0.3).np_sin();
        hip[2][i] = 3.05 * (phi[i] + 0.31).np_sin() - 0.29 * p1.np_sin();
        chest[0][i] = 2.41 + 0.56 * (p1 - 0.69).np_sin();
        chest[1][i] = 4.85 * (phi[i] - 0.317).np_cos() + 0.48 * (p1 + 0.25).np_sin();
        chest[2][i] = -1.825 * (phi[i] + 0.102).np_sin();
        head[0][i] = 1.2 + 0.57 * (p1 - 1.44).np_sin();
        head[1][i] = 1.24 * (phi[i] - 0.86).np_cos() + 0.91 * sw[i];
        head[2][i] = -0.89 * (phi[i] - 0.49).np_sin();
        side[i] = 0.024 * (phi[i] - 0.136).np_sin() + 0.0011 * (p1 - 0.62).np_sin();
    }
    let mut pelvis = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut chest2 = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut head2 = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let w51 = x.wave(0.51);
    for i in 0..n {
        let a = weight.at(i);
        pelvis[0][i] = md(1.6, hip[0][i], a) + 0.28 * b[i];
        pelvis[1][i] = a * hip[1][i];
        pelvis[2][i] = a * hip[2][i];
        chest2[0][i] = md(2.24, chest[0][i], a) + 0.34 * b[i];
        chest2[1][i] = a * chest[1][i] + 0.76 * sw[i];
        chest2[2][i] = a * chest[2][i];
        head2[0][i] = md(1.1, head[0][i], a) + 0.34 * b[i];
        head2[1][i] = a * head[1][i] + 1.24 * w51[i];
        head2[2][i] = a * head[2][i] + 0.64 * sw[i];
    }
    let mut back = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let ratios = [0.61, 0.445, 0.46];
    for c in 0..3 {
        for i in 0..n {
            back[c][i] = md(pelvis[c][i], chest2[c][i], ratios[c]);
        }
    }
    let side_w: Vec<f64> = (0..n)
        .map(|i| side[i] * weight.at(i) + 0.0017 * sw[i])
        .collect();
    x.spine(
        SV::V(side_w),
        SV::V(h.to_vec()),
        SV::V(root_z.to_vec()),
        sv3(pelvis),
        sv3(back),
        sv3(chest2),
        sv3(head2),
        None,
    );
}

/// `locomotion.generate` — the walk footfall engine.
pub fn generate(speed: f64, duration: f64, seed: u64, offset: f64, hz: f64) -> Performer {
    let mut x = universal(duration, seed, hz);
    let t = x.t.clone();
    let rate = cadence(speed);
    let step_l = speed / rate;
    let n = x.n;
    let mut beat = vec![0.0f64; n];
    for i in 0..n {
        beat[i] = offset
            + t[i] * rate * 0.5
            + 0.0045 * (2.3 * t[i]).np_sin()
            + 0.0032 * (4.13 * t[i]).np_sin();
    }
    let phi: Vec<f64> = beat
        .iter()
        .map(|b| b * 2.0 * std::f64::consts::PI)
        .collect();
    let legs = [
        path(&x, -1.0, &beat, offset, step_l),
        path(&x, 1.0, &beat, offset, step_l),
    ];
    let mut z = vec![0.0f64; n];
    let mut h = vec![0.0f64; n];
    for i in 0..n {
        let low_term = if step_l < 0.635 { 0.092 } else { 0.131 };
        h[i] = 0.8736 - 0.01705 * (2.0 * phi[i] - 0.25).np_cos()
            + 0.0008 * (4.0 * phi[i] - 1.04).np_sin()
            + 0.00065 * (phi[i] - 0.6).np_sin()
            - low_term * (step_l - 0.635)
            - 0.072 * (step_l - 0.635).max(0.0) * (2.0 * phi[i] - 0.012).np_cos();
        z[i] = (beat[i] - offset) * 2.0 * step_l - 0.0032 * (2.0 * phi[i] - 0.25).np_sin();
    }
    // h + .00054*breath
    let hb: Vec<f64> = h
        .iter()
        .zip(&x.breath)
        .map(|(hv, b)| hv + 0.00054 * b)
        .collect();
    let weight = SV::V((0..n).map(|i| x.z[i] + 1.0).collect());
    upper(&mut x, &phi, &z, &hb, &weight);
    place(&mut x, &legs);
    let sw = x.wave(0.74);
    let act = SV::V((0..n).map(|i| x.z[i] + 1.0).collect());
    movearms(&mut x, &phi, &act, &sw, 0.65 + 0.55 * step_l);
    x
}
