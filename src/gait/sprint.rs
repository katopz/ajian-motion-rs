//! `movement/sprint.py` — the original sprint. World +Z track, +X athlete
//! right, +Y up, metres. A continuous centre trajectory drives time-varying
//! footfalls; the free foot loops from extension through heel recovery back
//! to the next touchdown.

use crate::actor::universal;
use crate::assets;
use crate::fma::Fused;
use crate::gait::locomotion::{floor_pitch, place, FootPath};
use crate::linalg::{mul_mat, mv, norm, unit, NumpyTrig, Vec3};
use crate::motor::{hand_basis, step, sv3, Performer, SV};
use crate::rig::{self, RAD};
use crate::scipy_interp::{cubic_spline_bc, cubic_spline_not_a_knot};
use crate::scipy_special::{expit, logaddexp};
use std::f64::consts::PI;

fn ease(t: f64) -> f64 {
    expit((t - 0.29) / 0.525)
}

fn integral1(t: f64) -> f64 {
    let w = (t - 0.29) / 0.525;
    0.525 * (logaddexp(0.0, w) - logaddexp(0.0, -0.29 / 0.525))
}

fn tempo(t: f64) -> f64 {
    3.71 + 0.82 * ease(t) + 0.027 * (5.1 * t + 0.84).np_sin()
}

fn zpos(t: f64) -> f64 {
    3.16 * t + 5.30 * integral1(t) - 0.048 * (2.34 * t - 0.105).np_cos() / 2.34
}

fn step_time(t: f64) -> f64 {
    -0.04 + 3.71 * t + 0.82 * integral1(t) - 0.027 * (5.1 * t + 0.84).np_cos() / 5.1
}

fn solve_time(j: f64) -> f64 {
    let mut t = j / 4.48;
    for _ in 0..10 {
        t += (j - step_time(t)) / tempo(t);
    }
    t
}

fn support(t: f64) -> f64 {
    0.0966 + 0.058 * (1.0 - ease(t)) + 0.00058 * (t * 4.39 + 0.63).np_sin()
}

fn ready(t: f64) -> f64 {
    ((ease(t) - 0.365) / 0.635).clamp(-0.67, 1.0)
}

fn sp0(t: f64) -> f64 {
    1.0 - ready(t)
}

fn basic(t: f64) -> f64 {
    0.8595 - 0.047 * sp0(t) + 0.00071 * (t * 5.32 - 0.422).np_sin()
}

fn vertical(t: f64) -> f64 {
    // Gravity arc between successive contacts with a velocity-continuous
    // stance spring.
    let j = step_time(t).floor();
    let a = solve_time(j);
    let b = solve_time(j + 1.0);
    let span_ab = b - a;
    let ct = support(a);
    let s = (t - a) / ct;
    let flight = span_ab - ct;
    let q = t - a - ct;
    let fall = 9.81 * 0.5 * q * (flight - q);
    let depth = 0.5 * 9.81 * flight * ct / PI;
    let ground =
        -depth * (s * PI).np_sin() - (0.0033 + 0.0062 * sp0(t)) * (s * PI).np_sin().powi(2);
    basic(t) + if s < 1.0 { ground } else { fall }
}

fn build_trunk(x: &mut Performer) {
    let n = x.n;
    let t = x.t.clone();
    let cycles: Vec<f64> = t.iter().map(|ti| step_time(*ti)).collect();
    let phi: Vec<f64> = cycles.iter().map(|c| PI * c).collect();
    let mut a = vec![0.0f64; n];
    let mut hip = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut chest = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut head = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut neck = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut back = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let w48 = x.wave(0.48);
    let w65 = x.wave(0.65);
    let w90 = x.wave(0.9);
    let w63 = x.wave(0.63);
    let w66 = x.wave(0.66);
    let w61 = x.wave(0.61);
    for i in 0..n {
        let ti = t[i];
        a[i] = sp0(ti);
        let p = phi[i];
        hip[0][i] = 7.2 + 9.85 * a[i] + 0.83 * (2.0 * p + 0.14).np_sin() + 0.31 * x.breath[i];
        hip[1][i] = -8.25 * (p + 0.38).np_cos() - 0.43 * (2.0 * p + 0.38).np_sin() + 0.28 * w48[i];
        hip[2][i] = 2.81 * (p + 0.25).np_sin();
        chest[0][i] = 12.41 + 18.05 * a[i] + 1.07 * (2.0 * p - 0.39).np_sin() + 0.55 * x.breath[i];
        chest[1][i] = (11.35 + 0.97 * a[i]) * (p + 0.824).np_cos()
            - 0.82 * (2.0 * p + 0.1).np_sin()
            + 1.07 * w65[i];
        chest[2][i] = -3.5 * (p + 0.79).np_sin() + 0.31 * (2.0 * p + 0.3).np_sin();
        head[0][i] = 2.51 + 8.84 * a[i] + 0.64 * (2.0 * p - 1.14).np_sin() + 0.77 * w90[i];
        head[1][i] = 1.89 * (p + 0.34).np_cos() + 1.44 * w63[i];
        head[2][i] = -1.18 * (p + 0.16).np_sin() + 0.57 * w66[i];
        for c in 0..3 {
            neck[c][i] = 0.5 * chest[c][i] + 0.5 * head[c][i];
            back[c][i] = 0.51 * hip[c][i] + 0.49 * chest[c][i];
        }
    }
    let lateral: Vec<f64> = (0..n)
        .map(|i| {
            0.0131 * (phi[i] + 0.76).np_sin()
                + 0.0007 * (2.0 * phi[i] - 0.6).np_sin()
                + 0.0022 * w61[i]
        })
        .collect();
    let vert: Vec<f64> = t.iter().map(|ti| vertical(*ti)).collect();
    let zp: Vec<f64> = t.iter().map(|ti| zpos(*ti)).collect();
    x.spine(
        SV::V(lateral),
        SV::V(vert),
        SV::V(zp),
        sv3(hip),
        sv3(back),
        sv3(chest),
        sv3(head),
        Some(sv3(neck)),
    );
    // py build_trunk tail: x.p = chain(x.root, x.D) — every later flight/plant
    // step reads x.p.
    x.p = rig::chain(assets::rig(), &x.root, &x.d);
}

struct Plant {
    ankle: Vec<Vec3>,
    heel: Vec<f64>,
    toe: Vec<f64>,
    yaw: Vec<f64>,
}

fn plant(t: &[f64], t0: f64, side: f64) -> Plant {
    let n = t.len();
    let drive = sp0(t0);
    // Forefoot landing, tiny elastic lowering, then pronounced toe push.
    let heel_keys = [0.0, 0.10, 0.23, 0.36, 0.54, 0.69, 0.83, 1.0];
    let heel_vals = [
        9.4 + 6.0 * drive,
        5.0 + 3.0 * drive,
        3.6 + 3.0 * drive,
        5.6 + 3.0 * drive,
        13.3 + 3.0 * drive,
        29.8 + 1.8 * drive,
        54.0 + drive,
        77.8 + 1.6 * drive,
    ];
    let heel_spline = cubic_spline_not_a_knot(&heel_keys, &heel_vals);
    let toe_keys = [0.0, 0.16, 0.32, 0.56, 0.72, 0.86, 1.0];
    let toe_vals = [
        3.4 + 3.0 * drive,
        0.37,
        0.06,
        0.38,
        2.5,
        13.4,
        39.7 + 3.0 * drive,
    ];
    let toe_spline = cubic_spline_not_a_knot(&toe_keys, &toe_vals);
    let yaw = side * (3.0 + 0.33 * drive + 0.68 * (t0 * 3.63).np_sin());
    let aim_x = 0.043 + 0.0083 * drive + 0.001 * (t0 * 2.3).np_sin();
    // Placement under the accelerating COM changes from low drive to top speed.
    let aim_z = 0.2475 - 0.143 * drive + 0.0019 * (t0 * 4.23).np_sin();
    let mut ankle = vec![[0.0f64; 3]; n];
    let mut heel = vec![0.0f64; n];
    let mut toe = vec![0.0f64; n];
    let mut yaw_v = vec![0.0f64; n];
    for i in 0..n {
        let r = (t[i] - t0) / support(t0);
        heel[i] = heel_spline.eval(r);
        toe[i] = toe_spline.eval(r);
        let rocker = crate::gait::locomotion::rocker(heel[i], toe[i]);
        ankle[i] = [
            side * aim_x + rocker * (yaw * RAD).np_sin(),
            0.0,
            zpos(t0) + aim_z + rocker * (yaw * RAD).np_cos(),
        ];
        yaw_v[i] = yaw;
    }
    for (ankle, floor) in ankle.iter_mut().zip(floor_pitch(&heel, &toe)) {
        ankle[1] = floor + 0.00035;
    }
    Plant {
        ankle,
        heel,
        toe,
        yaw: yaw_v,
    }
}

#[allow(clippy::too_many_arguments)]
fn flight(
    x: &mut Performer,
    idx: &[usize],
    start: f64,
    nextstrike: f64,
    side: f64,
    j: usize,
) -> Plant {
    let rig = assets::rig();
    let n_s = idx.len();
    let off = start + support(start);
    let dur = nextstrike - off;
    let eps = 0.00012;
    let le = plant(&[off - eps, off], start, side);
    let ri = plant(&[nextstrike, nextstrike + eps], nextstrike, side);
    let drive = sp0(0.5 * (off + nextstrike));
    let tv = [
        0.079, 0.17, 0.25, 0.36, 0.48, 0.56, 0.638, 0.727, 0.794, 0.862, 0.928,
    ];
    let time: Vec<f64> = tv.iter().map(|v| off + v * dur).collect();
    let mut thigh: Vec<f64> = vec![
        -28.0, -24.0, -16.0, 3.0, 34.0, 53.0, 65.0, 69.0, 66.4, 57.0, 44.0,
    ];
    let mut knee: Vec<f64> = vec![
        40.0, 71.0, 103.0, 136.0, 144.0, 128.0, 108.0, 79.0, 58.0, 39.0, 26.0,
    ];
    let thigh_drive = [
        -3.0, -2.0, 0.0, 0.7, 1.5, 1.0, -0.5, -1.0, -1.2, -3.0, -5.65,
    ];
    let knee_drive = [4.0, 2.0, 0.0, -3.0, -6.0, -5.0, -4.0, 0.0, 3.0, 9.0, 17.0];
    for k in 0..11 {
        thigh[k] += drive * thigh_drive[k];
        knee[k] += drive * knee_drive[k];
    }
    let shin: Vec<f64> = (0..11).map(|k| thigh[k] - knee[k]).collect();
    let l1 = norm(rig::vec(rig, j + 1));
    let l2 = norm(rig::vec(rig, j + 2));
    let vert: Vec<f64> = (0..11)
        .map(|k| l1 * (thigh[k] * RAD).np_cos() + l2 * (shin[k] * RAD).np_cos())
        .collect();
    let fore: Vec<f64> = (0..11)
        .map(|k| l1 * (thigh[k] * RAD).np_sin() + l2 * (shin[k] * RAD).np_sin())
        .collect();
    // heights/steps: np.interp(time, x.t, x0[:,1]) — x0 here is the FULL
    // frame arrays indexed at time (the body column), so build the full
    // arrays first.
    let x0_y: Vec<f64> = (0..x.n).map(|i| x.p[i][j][1]).collect();
    let x0_z: Vec<f64> = (0..x.n).map(|i| x.p[i][j][2]).collect();
    let mut heights: Vec<f64> = (0..11)
        .map(|k| interp_linear(&x.t, &x0_y, time[k]))
        .collect();
    let mut steps: Vec<f64> = (0..11)
        .map(|k| interp_linear(&x.t, &x0_z, time[k]) - zpos(time[k]) + fore[k])
        .collect();
    for (height, vert) in heights.iter_mut().zip(&vert) {
        *height -= vert;
    }
    // Closed-form trunk at off-limits times during first/last stride.
    for (k, ti) in time.iter().enumerate() {
        let invalid = *ti < x.t[0] || *ti > x.t[x.n - 1];
        if invalid {
            heights[k] = vertical(*ti) + 0.002 - vert[k];
            steps[k] = fore[k] + 0.005 + 0.01 * (PI * step_time(*ti)).np_cos() * side;
        }
    }
    let width_base = [
        0.055, 0.065, 0.074, 0.082, 0.079, 0.072, 0.067, 0.059, 0.052, 0.046, 0.043,
    ];
    let mut left = le.ankle.clone();
    let mut right = ri.ankle.clone();
    // left[:,2] -= zpos(off-eps..); right[:,2] -= zpos(nextstrike..)
    left[0][2] -= zpos(off - eps);
    left[1][2] -= zpos(off);
    right[0][2] -= zpos(nextstrike);
    right[1][2] -= zpos(nextstrike + eps);
    let mid_rows: Vec<Vec<f64>> = (0..11)
        .map(|k| vec![side * (width_base[k] + 0.007 * drive), heights[k], steps[k]])
        .collect();
    // spline = CubicSpline([0, tv..., 1], vstack([left[-1], mid, right[0]]),
    //   bc=((1,(left[1]-left[0])*dur/eps),(1,(right[1]-right[0])*dur/eps)))
    // Column-wise: 3 independent splines over the same knots.
    let mut knots = vec![0.0];
    knots.extend(tv.iter());
    knots.push(1.0);
    let us = idx_u(idx, x, off, dur);
    let mut ankle = vec![[0.0f64; 3]; n_s];
    {
        for c in 0..3 {
            let mut vals = Vec::with_capacity(13);
            vals.push(left[1][c]);
            for row in &mid_rows {
                vals.push(row[c]);
            }
            vals.push(right[0][c]);
            let slope_l = (left[1][c] - left[0][c]) * dur / eps;
            let slope_r = (right[1][c] - right[0][c]) * dur / eps;
            let sp = cubic_spline_bc(&knots, &vals, slope_l, slope_r);
            for (i, &u) in us.iter().enumerate() {
                ankle[i][c] = sp.eval(u);
            }
        }
    }
    for i in 0..n_s {
        ankle[i][2] += zpos(x.t[idx[i]]);
    }
    let smooth = |ks: &[f64], v: &[f64], l: &[f64], r: &[f64]| -> Vec<f64> {
        let mut knots2 = vec![0.0];
        knots2.extend(ks.iter());
        knots2.push(1.0);
        let mut vals = Vec::with_capacity(ks.len() + 2);
        vals.push(l[1]);
        vals.extend(v.iter());
        vals.push(r[0]);
        let sl = (l[1] - l[0]) * dur / eps;
        let sr = (r[1] - r[0]) * dur / eps;
        let sp = cubic_spline_bc(&knots2, &vals, sl, sr);
        let us = idx_u(idx, x, off, dur);
        (0..n_s).map(|i| sp.eval(us[i])).collect()
    };
    let pitch = smooth(
        &[
            0.07, 0.175, 0.273, 0.377, 0.48, 0.577, 0.68, 0.756, 0.845, 0.934,
        ],
        &[92.0, 105.0, 114.0, 107.0, 81.0, 53.0, 27.0, 8.0, -7.0, -1.0],
        &le.heel,
        &ri.heel,
    );
    let toe = smooth(
        &[
            0.061, 0.15, 0.264, 0.377, 0.48, 0.58, 0.68, 0.772, 0.84, 0.928,
        ],
        &[80.0, 104.0, 113.0, 107.0, 81.0, 52.0, 27.0, 5.0, -7.0, -3.5],
        &le.toe,
        &ri.toe,
    );
    let yaw_s: Vec<f64> = (0..4).map(|k| side * [6.35, 8.91, 3.89, 2.31][k]).collect();
    let yaw = smooth(&[0.20, 0.44, 0.683, 0.86], &yaw_s, &le.yaw, &ri.yaw);
    let mut a = ankle;
    let us = idx_u(idx, x, off, dur);
    for (i, floor) in floor_pitch(&pitch, &toe).into_iter().enumerate() {
        let floor = floor + 0.00035;
        let u = us[i];
        let gap_x = (a[i][1] - floor).max(0.0);
        let gap_y = (0.012 + 0.038 * drive.max(0.0))
            * ((1.0 - u) / 0.07).min(1.0).powi(2)
            * step(u, 0.712, 0.871);
        let gap = gap_x.hypot(gap_y);
        // C1 join for the final centimetres of pre-contact.
        a[i][1] = floor
            + if gap < 0.009 {
                0.009 * (gap.max(0.0) / 0.009).powi(2) * (2.0 - gap.max(0.0) / 0.009)
            } else {
                gap
            };
    }
    Plant {
        ankle: a,
        heel: pitch,
        toe,
        yaw,
    }
}

fn idx_u(idx: &[usize], x: &Performer, off: f64, dur: f64) -> Vec<f64> {
    idx.iter().map(|&i| (x.t[i] - off) / dur).collect()
}

fn interp_linear(xs: &[f64], ys: &[f64], v: f64) -> f64 {
    // np.interp semantics with generic knots.
    if v <= xs[0] {
        return ys[0];
    }
    if v >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let j = match xs.binary_search_by(|p| p.partial_cmp(&v).unwrap()) {
        Ok(p) => p,
        Err(p) => p - 1,
    };
    let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
    // numpy's C loop is contracted on this arch.
    slope.fused(v - xs[j], ys[j])
}

fn leg(x: &mut Performer, s: f64, j: usize) -> FootPath {
    let n = x.n;
    let t = x.t.clone();
    let q: Vec<f64> = (0..n).map(|i| step_time(t[i])).collect();
    let m: Vec<i64> = q.iter().map(|c| c.floor() as i64).collect();
    let origin: Vec<i64> = (0..n)
        .map(|i| m[i] - (m[i] - (if s == 1.0 { 0 } else { 1 })).rem_euclid(2))
        .collect();
    let mut ankle = vec![[0.0f64; 3]; n];
    let mut a = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    let mut yaw = vec![0.0f64; n];
    let mut unique_origin: Vec<i64> = origin.clone();
    unique_origin.sort();
    unique_origin.dedup();
    for &k in &unique_origin {
        let start = solve_time(k as f64);
        let nxt = solve_time(k as f64 + 2.0);
        let (stance, swing): (Vec<usize>, Vec<usize>) = (0..n)
            .filter(|&i| origin[i] == k)
            .partition(|&i| t[i] < start + support(start));
        if !stance.is_empty() {
            let ts: Vec<f64> = stance.iter().map(|&i| t[i]).collect();
            let pl = plant(&ts, start, s);
            for (w, &i) in stance.iter().enumerate() {
                ankle[i] = pl.ankle[w];
                a[i] = pl.heel[w];
                b[i] = pl.toe[w];
                yaw[i] = pl.yaw[w];
            }
        }
        if !swing.is_empty() {
            let idxs: Vec<usize> = swing.clone();
            let pl = flight(x, &idxs, start, nxt, s, j);
            for (w, &i) in swing.iter().enumerate() {
                ankle[i] = pl.ankle[w];
                a[i] = pl.heel[w];
                b[i] = pl.toe[w];
                yaw[i] = pl.yaw[w];
            }
        }
    }
    let pole: Vec<f64> = (0..n)
        .map(|i| s * (3.31 + 1.53 * (q[i] * PI - 1.17).np_cos() * s) - 0.11 * x.hip[1][i])
        .collect();
    FootPath {
        ank: ankle,
        a,
        b,
        yaw,
        pole,
    }
}

fn arms(x: &mut Performer) {
    let rig = assets::rig();
    let n = x.n;
    let phi: Vec<f64> = (0..n).map(|i| PI * step_time(x.t[i])).collect();
    let drive: Vec<f64> = (0..n).map(|i| sp0(x.t[i])).collect();
    let breath = x.breath.clone();
    for s in [-1.0f64, 1.0] {
        let j = crate::actor::armkey(s);
        let u: Vec<f64> = (0..n)
            .map(|i| if s > 0.0 { phi[i] } else { phi[i] + PI })
            .collect();
        let a: Vec<f64> = (0..n).map(|i| u[i] + 1.075 - 0.053 * drive[i]).collect();
        let w64 = x.wave(0.64);
        let irregular: Vec<f64> = (0..n)
            .map(|i| 0.48 * w64[i] + 0.54 * (2.0 * a[i] + 0.2).np_sin())
            .collect();
        // Pulling the elbow back, then rotating the collar before driving
        // the hand forward.
        let reach: Vec<f64> = (0..n)
            .map(|i| 2.12 - 10.52 * (a[i] + 0.093).np_cos() + 0.45 * breath[i])
            .collect();
        let rise: Vec<f64> = (0..n)
            .map(|i| 0.97 - 1.67 * (a[i] + 0.33).np_cos() + 0.57 * irregular[i])
            .collect();
        x.free(
            s,
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::V(rise.clone()),
            SV::V(reach.clone()),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.15),
            SV::S(1.0),
        );
        // rot = (1 + .021*s + .021*wave(.43)) — one wave draw per side.
        let w43 = x.wave(0.43);
        let rot: Vec<f64> = (0..n).map(|i| 1.0 + 0.021 * s + 0.021 * w43[i]).collect();
        let ua: Vec<f64> = (0..n)
            .map(|i| {
                6.43 + 8.64 * drive[i]
                    + (49.56 + 1.68 * drive[i]) * rot[i] * a[i].np_cos()
                    + 1.44 * irregular[i]
            })
            .collect();
        let ba: Vec<f64> = (0..n)
            .map(|i| {
                87.94 + 5.84 * drive[i] - 25.6 * (a[i] - 0.043).np_cos()
                    + 4.36 * (2.0 * a[i] + 0.132).np_sin()
                    + 3.4 * irregular[i]
            })
            .collect();
        let fa: Vec<f64> = (0..n).map(|i| ua[i] - ba[i]).collect();
        let wa: Vec<f64> = (0..n)
            .map(|i| fa[i] + 0.67 + 4.1 * (a[i] - 0.32).np_sin() + 1.2 * irregular[i])
            .collect();
        let clear: Vec<f64> = (0..n)
            .map(|i| step((a[i] + 0.12).np_cos(), -0.194, 0.671) * (0.885 - 0.164 * a[i].np_sin()))
            .collect();
        let lateral: Vec<f64> = (0..n)
            .map(|i| {
                4.35 * clear[i]
                    + 18.0
                    + 3.23 * (a[i] - 0.03).np_cos()
                    + 1.55 * (a[i] + 0.5).np_sin()
                    + 0.48 * irregular[i]
            })
            .collect();
        let inward: Vec<f64> = (0..n)
            .map(|i| 7.76 - 11.6 * (a[i] - 0.22).np_cos())
            .collect();
        for i in 0..n {
            let arm = [
                s * (lateral[i] * RAD).np_sin(),
                -(lateral[i] * RAD).np_cos() * (ua[i] * RAD).np_cos(),
                -(lateral[i] * RAD).np_cos() * (ua[i] * RAD).np_sin(),
            ];
            let fore = [
                s * (0.048 + 0.165 * clear[i] - 0.044 * (-fa[i] * RAD).np_sin()),
                -(fa[i] * RAD).np_cos(),
                -(fa[i] * RAD).np_sin(),
            ];
            let palm = [
                s * (0.06 + 0.121 * clear[i] - 0.036 * (-wa[i] * RAD).np_sin()),
                -(wa[i] * RAD).np_cos(),
                -(wa[i] * RAD).np_sin(),
            ];
            let twist = rig::turn(0.0, -s * inward[i], 0.0);
            let fore = mv(&twist, unit(fore));
            let palm = mv(&twist, unit(palm));
            let uu = rig::turn(ua[i], -s * 9.0, -s * 12.0);
            let ff = rig::turn(fa[i], -s * (14.0 + inward[i]), -s * 31.0);
            let idx = mv(
                &twist,
                [
                    -s * (0.28 + 0.036 * irregular[i]),
                    (-wa[i] * RAD).np_sin(),
                    (-wa[i] * RAD).np_cos(),
                ],
            );
            let mat0 = mul_mat(&rig::align(mv(&uu, rig::vec(rig, j + 1)), arm), &uu);
            let mat1 = mul_mat(&rig::align(mv(&ff, rig::vec(rig, j + 2)), fore), &ff);
            let mat2 = hand_basis(rig, j + 2, palm, idx);
            // x.D[j+i] = m (alpha 1 — direct assignment, no blend)
            let previous = std::mem::replace(&mut x.d[i][j + 2], mat2);
            x.d[i][j] = mat0;
            x.d[i][j + 1] = mat1;
            rig::carry_digits(&mut x.d[i], j + 2, &previous);
        }
    }
    x.p = rig::chain(rig, &x.root, &x.d);
}

/// `sprint.race`.
pub fn race(hz: f64, dur: f64) -> Performer {
    let pad = 0.6;
    let mut x = universal(dur + 2.0 * pad, 18043, hz);
    for ti in x.t.iter_mut() {
        *ti -= pad;
    }
    build_trunk(&mut x);
    let legs = [leg(&mut x, -1.0, 69), leg(&mut x, 1.0, 83)];
    place(&mut x, &legs);
    arms(&mut x);
    // Discard pre-roll after the second swing can resolve its next contact.
    let lo = (pad * hz).round_ties_even() as usize;
    let hi = ((pad + dur) * hz).round_ties_even() as usize + 1;
    x.crop(lo, hi);
    let n = x.n;
    x.t = (0..n).map(|i| i as f64 / hz).collect();
    x
}
