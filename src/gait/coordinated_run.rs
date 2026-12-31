//! `movement/coordinated_run.py` — steady neutral-rig running. One
//! continuous step clock drives support and arm swing.

use crate::actor::{armkey, md, span, universal};
use crate::assets;
use crate::gait::locomotion::{floor_pitch, place, rocker, rollweight, FootArt, FootPath};
use crate::linalg::{mul_mat, mul_mat_bt, mv, mv_tr, scalar_square, Mat3, NumpyTrig, Vec3};
use crate::motor::{bound, bump, hand_basis, sv3, Performer, SV};
use crate::np_tanh::tanh;
use crate::rig::{self, RAD};
use std::f64::consts::PI;

fn _wave(t: &[f64]) -> Vec<f64> {
    // Slow, repeatable variation independent of frame rate and clip length.
    t.iter()
        .map(|ti| {
            0.68 * (2.44 * ti + 0.43).np_sin()
                + 0.26 * (4.12 * ti - 0.77).np_sin()
                + 0.117 * (6.3 * ti).np_cos()
        })
        .collect()
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Keep the landing mark fixed through support, advancing only in swing.
fn _foot(x: &mut Performer, side: f64, beat: &[f64], stance: f64, length: f64) -> FootPath {
    let n = x.n;
    let first = if side < 0.0 { 1.0 } else { 0.0 };
    let mut k = vec![0.0f64; n];
    let mut elapsed = vec![0.0f64; n];
    let mut swing = vec![0.0f64; n];
    let mut u = vec![0.0f64; n];
    for i in 0..n {
        k[i] = 2.0 * ((beat[i] - first) / 2.0).floor() + first;
        elapsed[i] = beat[i] - k[i];
        swing[i] = bound((elapsed[i] - stance) / (2.0 - stance));
        // Remap the time in support to the kit's existing foot rocker curves.
        u[i] = 0.338 * bound(elapsed[i] / stance) + 0.662 * swing[i];
    }
    let art = FootArt::run(length);
    let mut angle = vec![0.0f64; n];
    let mut toe = vec![0.0f64; n];
    let mut lift = vec![0.0f64; n];
    let mut progress = vec![0.0f64; n];
    let mut flare = vec![0.0f64; n];
    for i in 0..n {
        let foot = art.at(u[i]);
        angle[i] = foot.pitch;
        toe[i] = foot.toe;
        lift[i] = foot.lift;
        progress[i] = foot.advance;
        flare[i] = foot.flare;
    }
    for i in 0..n {
        progress[i] = bound(
            progress[i]
                - 0.018 * bump(swing[i], 0.81, 0.096) * span(swing[i], 0.48, 0.70, 0.86, 1.0),
        );
        lift[i] *= 1.0 + 0.151 * bump(swing[i], 0.433, 0.233);
    }
    // mark(i): side*(.041 + .0014*sin(1.08*i)), side*(4.04 + .49*sin(1.17*i))
    let mut x0 = vec![0.0f64; n];
    let mut x1 = vec![0.0f64; n];
    let mut yaw0 = vec![0.0f64; n];
    let mut yaw1 = vec![0.0f64; n];
    for i in 0..n {
        x0[i] = side * (0.041 + 0.0014 * (1.08 * k[i]).np_sin());
        yaw0[i] = side * (4.04 + 0.49 * (1.17 * k[i]).np_sin());
        x1[i] = side * (0.041 + 0.0014 * (1.08 * (k[i] + 2.0)).np_sin());
        yaw1[i] = side * (4.04 + 0.49 * (1.17 * (k[i] + 2.0)).np_sin());
    }
    let mut z = vec![0.0f64; n];
    let mut yaw = vec![0.0f64; n];
    let mut turn = vec![0.0f64; n];
    let mut arc = vec![0.0f64; n];
    let mut out = vec![0.0f64; n];
    let mut mid = vec![0.0f64; n];
    let mut pivot = vec![0.0f64; n];
    let mut ankle = vec![[0.0f64; 3]; n];
    let floor = floor_pitch(&angle, &toe);
    for i in 0..n {
        z[i] = (k[i] + 0.5 * stance - 0.045 - beat[0] + 2.0 * progress[i]) * length;
        yaw[i] = md(yaw0[i], yaw1[i], progress[i]) + side * 1.28 * flare[i];
        turn[i] = yaw1[i] - yaw0[i];
        arc[i] = 2.0 * length * (0.5 * RAD * turn[i]).np_sin() * progress[i] * (1.0 - progress[i]);
        out[i] = side * (0.030 + 0.019 * turn[i].abs() / 55.0) * flare[i] - 0.84 * arc[i];
        mid[i] = 0.5 * RAD * (yaw0[i] + yaw1[i]);
        pivot[i] = rocker(angle[i], toe[i]) * rollweight(u[i], 1.0);
        let yr = yaw[i] * RAD;
        ankle[i] = [
            x.z[i]
                + md(x0[i], x1[i], progress[i])
                + out[i] * mid[i].np_cos()
                + pivot[i] * yr.np_sin(),
            floor[i] + lift[i],
            z[i] - out[i] * mid[i].np_sin() + pivot[i] * yr.np_cos(),
        ];
    }
    // Performer.feet adds the remaining 31% of hip yaw.
    let pole: Vec<f64> = (0..n)
        .map(|i| 0.69 * yaw[i] + side * (1.41 + 2.14 * flare[i]))
        .collect();
    FootPath {
        ank: ankle,
        a: angle,
        b: toe,
        yaw,
        pole,
    }
}

#[allow(clippy::too_many_arguments)]
fn _body(
    x: &mut Performer,
    speed: f64,
    beat: &[f64],
    rate: f64,
    stance: f64,
    phase: &[f64],
    lead: &[f64],
    intensity: f64,
    drift: &[f64],
) {
    let n = x.n;
    // Match height and vertical velocity at both ends of the flight parabola.
    let t = x.t.clone();
    let length = speed / rate;
    let mut u = vec![0.0f64; n];
    let half_air = (1.0 - stance) / (2.0 * rate);
    let half_air_sq = scalar_square(half_air);
    let mut support = vec![0.0f64; n];
    let mut air = vec![0.0f64; n];
    let mut h = vec![0.0f64; n];
    for i in 0..n {
        u[i] = beat[i] % 1.0;
        let spring = (PI * bound(u[i] / stance)).np_sin();
        support[i] = -9.81 * half_air * stance / (rate * PI) * spring - 0.0083 * (spring * spring);
        air[i] = 0.5
            * 9.81
            * half_air_sq
            * (1.0 - 4.0 * ((u[i] - stance) / (1.0 - stance) - 0.5).powi(2));
        h[i] = 0.850 - 0.07 * (length - 1.098) + if u[i] <= stance { support[i] } else { air[i] };
        h[i] += 0.00094 * (1.56 * t[i] + 0.27).np_sin();
    }
    let mut lateral = vec![0.0f64; n];
    let mut forward = vec![0.0f64; n];
    for i in 0..n {
        lateral[i] = 0.0147 * (phase[i] + 0.406).np_sin() + 0.00184 * (2.36 * t[i]).np_sin();
        forward[i] = speed * t[i] - 0.0062 * (2.0 * phase[i] - 0.46).np_sin();
    }
    // Pelvis and chest counter-rotate. Only a fraction reaches the head.
    let wt = _wave(&(0..n).map(|i| 0.82 * t[i]).collect::<Vec<_>>());
    let mut hip = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut chest = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut head = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut back = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut neck = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for i in 0..n {
        let twice = 2.0 * phase[i];
        hip[0][i] = 7.4 + 0.96 * (twice - 0.69).np_sin() + 0.24 * x.breath[i];
        hip[1][i] = -6.96 * (phase[i] - 0.052).np_cos() - 0.73 * (twice + 0.46).np_sin();
        hip[2][i] = 3.54 * (phase[i] + 0.48).np_sin();
        chest[0][i] = 7.8 + 0.91 * (twice - 0.69).np_sin() + 0.34 * x.breath[i];
        chest[1][i] = (11.9 + 3.4 * intensity) * (phase[i] + lead[i] - 0.145).np_cos()
            - 0.91 * (twice + 0.115).np_sin()
            + 0.61 * drift[i];
        chest[2][i] = -2.91 * (phase[i] + 0.31).np_sin();
        head[0][i] = 2.34 + 0.72 * (twice - 0.76).np_sin() + 0.32 * x.breath[i];
        head[1][i] = 1.41 * (phase[i] + lead[i] - 0.54).np_cos() + 0.91 * wt[i];
        head[2][i] = -1.19 * (phase[i] - 0.24).np_sin() + 0.56 * drift[i];
        let ratios = [0.61, 0.445, 0.46];
        for c in 0..3 {
            back[c][i] = md(hip[c][i], chest[c][i], ratios[c]);
        }
        neck[0][i] = 0.58 * chest[0][i] + 0.28 * head[0][i] + 0.77 + 0.32 * drift[i];
        neck[1][i] = md(chest[1][i], head[1][i], 0.44);
        neck[2][i] = 0.5 * chest[2][i] + 0.47 * head[2][i];
    }
    let lateral_v = SV::V(lateral.clone());
    let h_v = SV::V(h.clone());
    let forward_v = SV::V(forward.clone());
    x.spine(
        lateral_v,
        h_v,
        forward_v,
        sv3(hip),
        sv3(back),
        sv3(chest),
        sv3(head),
        Some(sv3(neck)),
    );
    let feet = [
        _foot(x, -1.0, beat, stance, length),
        _foot(x, 1.0, beat, stance, length),
    ];
    place(x, &feet);
}

/// Rotate the arm as a unit near the hip, retaining the solved elbow/grip.
fn _clear_hips(x: &mut Performer, side: f64, p: &[[Vec3; 87]]) {
    let n = x.n;
    let arm = armkey(side);
    let wrist = arm + 2;
    let frame: Vec<Mat3> = (0..n)
        .map(|i| rig::turn(x.z[i], x.hip[1][i], 0.0))
        .collect();

    let gap = |j: usize, radius: f64| -> Vec<f64> {
        // lateral, height, depth = mv(tr(frame), p[wrist+j] - x.root).T
        (0..n)
            .map(|f| {
                let v = mv_tr(&frame[f], sub3(p[f][wrist + j], x.root[f]));
                let (lateral, height, depth) = (v[0], v[1], v[2]);
                0.068 + radius
                    - side * lateral
                    - 0.073 * ((depth - 0.002) / 0.143).powi(2)
                    - 0.052 * ((height - 0.003) / 0.193).powi(2)
            })
            .collect()
    };

    // Smooth maximum across wrist, thumb and fingers avoids switching
    // contact points.
    let probes = [
        (0usize, 0.136),
        (13, 0.122),
        (14, 0.117),
        (3, 0.099),
        (6, 0.097),
        (12, 0.091),
    ];
    let mut excess = vec![f64::NEG_INFINITY; n];
    {
        let mut terms: Vec<Vec<f64>> = Vec::new();
        for (j, r) in probes.iter() {
            // Python folds gap(j, r)/.014, then scales by .014.
            terms.push(gap(*j, *r).iter().map(|v| v / 0.014).collect::<Vec<f64>>());
        }
        // np.logaddexp.reduce over the probe rows, then *0.014
        for i in 0..n {
            let mut acc = terms[0][i];
            for t in terms.iter().skip(1) {
                acc = crate::linalg::logaddexp(acc, t[i]);
            }
            excess[i] = 0.014 * acc;
        }
    }

    for i in 0..n {
        excess[i] += 0.0038 * bump(p[i][wrist][1] - x.root[i][1], 0.028, 0.108);
    }
    let mut angle = vec![0.0f64; n];
    for i in 0..n {
        let lever = (0.294f64).max(p[i][arm][1] - p[i][wrist][1]);
        let lae = crate::linalg::logaddexp(0.0, excess[i] / 0.023);
        angle[i] = 10.95 * tanh(0.023 * lae / (lever * RAD * 10.95));
    }
    for i in 0..n {
        let rot = rig::turn(0.0, 0.0, side * angle[i]);
        let adjust = mul_mat_bt(&mul_mat(&frame[i], &rot), &frame[i]);
        for j in arm..wrist + 16 {
            x.d[i][j] = mul_mat(&adjust, &x.d[i][j]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn _arm(
    x: &mut Performer,
    side: f64,
    phase: &[f64],
    lead: &[f64],
    intensity: f64,
    drive: f64,
    drift: &[f64],
) {
    let rig = assets::rig();
    let n = x.n;
    let j = armkey(side);
    let t_off: Vec<f64> = (0..n).map(|i| 0.89 * x.t[i] + 0.73 * side).collect();
    let wave = _wave(&t_off);
    let theta: Vec<f64> = (0..n)
        .map(|i| {
            phase[i]
                + (if side < 0.0 { PI } else { 0.0 })
                + lead[i]
                + side * 0.032
                + 0.045 * wave[i]
        })
        .collect();
    let amplitude: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.019 * side + 0.037 * wave[i] + 0.024 * drift[i])
        .collect();
    let reach: Vec<f64> = (0..n).map(|i| -(-0.174 + theta[i]).np_cos()).collect();
    let lift: Vec<f64> = (0..n)
        .map(|i| {
            side * 0.44 * drift[i]
                + 0.9 * (theta[i] + 0.73).np_sin()
                + 0.42 * (2.0 * theta[i] - 0.14).np_cos()
                + 0.69 * reach[i]
        })
        .collect();
    for i in 0..n {
        let ang = rig::turn(
            0.0,
            -side * (1.2 + 4.76 * reach[i] * amplitude[i]),
            side * (lift[i] + 0.42 * x.breath[i] + 0.24 * wave[i]),
        );
        x.d[i][j - 1] = mul_mat(&x.d[i][3], &ang);
    }
    // Close to the ribs on the backswing, then cross inward on the forward
    // swing.
    let arm_v: Vec<f64> = (0..n)
        .map(|i| {
            16.1 + 4.6 * intensity
                + (20.1 + 15.9 * drive) * theta[i].np_cos() * amplitude[i]
                + 1.7 * (2.0 * theta[i] + 0.57).np_sin()
        })
        .collect();
    let bend: Vec<f64> = (0..n)
        .map(|i| {
            88.6 + 5.8 * intensity - (9.85 + 3.77 * drive) * (theta[i] + 0.108).np_cos()
                + 7.86 * (2.0 * theta[i] - 0.45).np_cos()
                + 2.35 * (3.0 * theta[i] + 0.55).np_sin()
                + 1.68 * drift[i]
        })
        .collect();
    let outer: Vec<f64> = (0..n)
        .map(|i| {
            RAD * (13.2 + 0.79 * intensity + 6.73 * reach[i]
                - 1.94 * (theta[i] + 0.1).np_sin()
                - 1.57 * (2.0 * theta[i] - 0.48).np_cos())
        })
        .collect();
    let lat: Vec<f64> = (0..n)
        .map(|i| {
            (-0.13 - (0.44 + 0.085 * drive) * reach[i] + 0.079 * (theta[i] - 0.17).np_sin()
                - 0.037 * (2.0 * theta[i] - 0.67).np_sin())
            .clamp(-0.74, 0.41)
        })
        .collect();
    // Solve for the forearm pitch that preserves the 3D elbow angle.
    let c: Vec<f64> = (0..n)
        .map(|i| {
            ((bend[i] * RAD).np_cos() - outer[i].np_sin() * lat[i])
                / (outer[i].np_cos() * (1.0 - lat[i] * lat[i]).sqrt())
        })
        .collect();
    let fore: Vec<f64> = (0..n)
        .map(|i| arm_v[i] - (c[i].clamp(-0.97, 0.97)).acos() / RAD)
        .collect();
    let wrist: Vec<f64> = (0..n)
        .map(|i| RAD * (fore[i] - 1.5 - 5.2 * reach[i] + 6.6 * (theta[i] - 0.34).np_sin()))
        .collect();
    let palm: Vec<f64> = (0..n)
        .map(|i| (lat[i] - 0.153 + 0.075 * (theta[i] - 0.63).np_sin()).clamp(-0.81, 0.48))
        .collect();
    // Python's direction(pitch, lateral) takes pitch IN RADIANS; the degree
    // values are converted at the call sites (arm*rad, fore*rad).
    let direction = |pitch: &[f64], lateral: &[f64]| -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let depth = (1.0 - lateral[i] * lateral[i]).sqrt();
                [
                    x.z[i] + side * lateral[i],
                    -pitch[i].np_cos() * depth,
                    -pitch[i].np_sin() * depth,
                ]
            })
            .collect()
    };
    // Python:
    //   (j, x.A(arm, -side*12, -side*13), dir(arm*rad, sin(outer)))
    //   (j+1, x.A(fore, -side*(16-21*lat), -side*30), dir(fore*rad, lat))
    let arm_rad: Vec<f64> = (0..n).map(|i| arm_v[i] * RAD).collect();
    let fore_rad: Vec<f64> = (0..n).map(|i| fore[i] * RAD).collect();
    let goal0 = direction(
        &arm_rad,
        &(0..n).map(|i| outer[i].np_sin()).collect::<Vec<_>>(),
    );
    let goal1 = direction(&fore_rad, &lat);
    let bases: [(usize, Vec<Mat3>, Vec<Vec3>); 2] = [
        (
            j,
            (0..n)
                .map(|i| rig::turn(arm_v[i], -side * 12.0, -side * 13.0))
                .collect(),
            goal0,
        ),
        (
            j + 1,
            (0..n)
                .map(|i| rig::turn(fore[i], -side * (16.0 - 21.0 * lat[i]), -side * 30.0))
                .collect(),
            goal1,
        ),
    ];
    for (k, basis, goal) in bases {
        for i in 0..n {
            let u = rig::vec(rig, k + 1);
            let m = mul_mat(&rig::align(mv(&basis[i], u), goal[i]), &basis[i]);
            x.d[i][k] = m;
        }
    }
    let index: Vec<Vec3> = (0..n)
        .map(|i| {
            [
                x.z[i] - side * (0.595 + 0.088 * drift[i] + 0.25 * (theta[i] - 0.38).np_sin()),
                -wrist[i].np_sin(),
                wrist[i].np_cos(),
            ]
        })
        .collect();
    for i in 0..n {
        let depth = (1.0 - palm[i] * palm[i]).sqrt();
        let dir = [
            x.z[i] + side * palm[i],
            -wrist[i].np_cos() * depth,
            -wrist[i].np_sin() * depth,
        ];
        x.d[i][j + 2] = hand_basis(rig, j + 2, dir, index[i]);
    }
    let curl: Vec<f64> = (0..n)
        .map(|i| 0.319 + 0.021 * (0.78 * wave[i] + 0.24 * drift[i] + 0.28 * x.breath[i]))
        .collect();
    x.fingers(side, &SV::V(curl), 0.0, 0.0, 0.0);
}

pub fn generate(speed: f64, duration: f64) -> Performer {
    let mut x = universal(duration, 342, 120.0);
    x.breath = (0..x.n).map(|i| (1.537 * x.t[i] + 0.89).np_sin()).collect();
    let n = x.n;
    let rate = 3.01 + 0.445 * (speed - 3.42); // steps per second
    let stance = 0.604 - 0.073 * (speed - 3.42);
    let beat: Vec<f64> = (0..n).map(|i| 0.155 + rate * x.t[i]).collect();
    let phase: Vec<f64> = beat.iter().map(|b| PI * b).collect();
    let drift = _wave(&x.t);
    let intensity = bound((speed - 2.75) / 1.30);
    let lead: Vec<f64> = (0..n)
        .map(|i| 0.559 + 0.086 * intensity + 0.045 * drift[i])
        .collect();
    _body(
        &mut x, speed, &beat, rate, stance, &phase, &lead, intensity, &drift,
    );
    for side in [-1.0f64, 1.0] {
        _arm(&mut x, side, &phase, &lead, intensity, speed / 3.42, &drift);
    }
    let p = rig::chain(assets::rig(), &x.root, &x.d);
    for side in [-1.0f64, 1.0] {
        _clear_hips(&mut x, side, &p);
    }
    x
}
