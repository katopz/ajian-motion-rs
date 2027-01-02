//! Free gait over stairs and trails. Follow the pelvis and the upcoming support while leaving
//! the solved legs fixed. Random draws follow the controller's channel order.
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
    rng::Generator,
    stride::{
        pose::{fingers, ray},
        refuse,
        signal::{gradient, time_noise},
        state::{Col, State},
        vectors::*,
        weights::group,
    },
};

/// What the walker is stepping over, sampled on its clock.
pub(in crate::stride) enum Ground<'a> {
    Flight {
        up: bool,
        run: bool,
        surround: &'a [f64],
    },
    #[cfg(feature = "skills-terrain")]
    Trail { grade: &'a [f64], care: &'a [f64] },
}
/// How far the upper body follows. `carry` holds it back, `focus` turns the eyes.
pub(in crate::stride) struct Follow {
    pub response: f64,
    pub carry: f64,
    pub focus: f64,
}
impl Follow {
    pub fn response(response: f64) -> Self {
        Self {
            response,
            carry: 0.,
            focus: 1.,
        }
    }
}

fn forecast(a: &State, ground: &Ground<'_>) -> (Col, [Col; 5]) {
    let net = group("free_posture");
    let coeff = net.arr("coeff");
    let column = |label: &str| {
        let j = net.text("labels").iter().position(|v| v == label);
        j.expect("posture channel")
    };
    let labels = ["delta", "neckDiff", "elbow", "dominance", "lateral"].map(column);
    match *ground {
        Ground::Flight { up, run, surround } => {
            let which = if up { 3 } else { 4 } + 2 * run as usize;
            let surround = smooth(surround, 0.167 * a.p.hz);
            let amount = |x: &f64| {
                let v = 0.598 + 0.402 * x;
                if run {
                    v * x
                } else {
                    v
                }
            };
            let channels = labels.map(|j| {
                let (base, target) = (coeff.row(0)[j], coeff.row(which)[j]);
                surround.iter().map(|&w| mix(base, target, w)).collect()
            });
            (surround.iter().map(amount).collect(), channels)
        }
        #[cfg(feature = "skills-terrain")]
        Ground::Trail { grade, care } => {
            let weights = |x: &f64| {
                let (high, low) = (ease(*x, 0.005, 0.181), ease(-x, 0.005, 0.228));
                [1. - high - low, high, low]
            };
            let channels = labels.map(|j| {
                let fit = [0, 1, 2].map(|i| coeff.row(i)[j]);
                let blend = |x| crate::linalg::dot3(weights(x), fit);
                grade.iter().map(blend).collect()
            });
            let amount = |x: &f64| 0.651 + 0.349 * x.clamp(0., 1.);
            (care.iter().map(amount).collect(), channels)
        }
    }
}
fn noise(a: &State, rng: &mut Generator, width: f64) -> Col {
    time_noise(&a.t, rng, width, 0.83, 0.)
        .into_iter()
        .map(|v| v * a.p.life)
        .collect()
}
fn extension(r: &mut Mat3, h: &Mat3, angle: f64, yaw: f64, roll: f64) {
    let local = mul_mat(
        &mul_mat(&mul_mat(&ry(yaw), h), &xyz(angle, 0., roll)),
        &tr(h),
    );
    *r = mul_mat(&local, r);
}
fn yz(v: Vec3) -> f64 {
    v[2].atan2(v[1])
}
fn pitch(v: Vec3) -> f64 {
    v[2].atan2(-v[1])
}

#[allow(clippy::approx_constant)] // Upstream uses 3.14 as a fitted slope.
pub(in crate::stride) fn adjust(
    a: &State,
    r: &mut World,
    ground: &Ground<'_>,
    follow: &Follow,
) -> Result<(), AjianError> {
    if !(0.0..=1.18).contains(&follow.response)
        || !(0.0..=1.).contains(&follow.carry)
        || !(0.0..=1.24).contains(&follow.focus)
    {
        return refuse("Free terrain response out of range");
    }
    if follow.response == 0. || follow.carry == 1. {
        return Ok(());
    }
    let mut rng = Generator::from_seed(a.p.seed.wrapping_add(5643));
    let (intensity, [delta, neck, elbow, dominance, lateral]) = forecast(a, ground);
    let amp = a.col(|i| intensity[i] * follow.response * (1. - follow.carry));
    let q = |v: &Col, d: f64| smooth(v, d * a.p.hz);
    let waist = a.col(|i| {
        let raw = add(mv(&r[i][1], bone(2)), mv(&r[i][2], bone(3)));
        yz(mv(&tr(&a.r[i]), raw)) - yz(sub(rest(3), rest(1)))
    });
    let [chest, n, head] =
        [3, 4, 5].map(|j: usize| a.col(|i| yz(mv(&tr(&a.r[i]), mv(&r[i][j], EY)))));
    let torso = q(&waist, 0.164);
    let height = a.col(|i| a.root[i][1]);
    let mean = q(&height, 0.164);
    let bob = a.col(|i| height[i] - mean[i]);
    let fall: Col = gradient(&q(&bob, 0.037), &a.t)
        .into_iter()
        .map(|v| -(v * 3.17).tanh())
        .collect();
    let breath = noise(a, &mut rng, 1.146);
    let ahead = a.shift(&q(&a.col(|i| (waist[i] - torso[i]) * 0.389), 0.041), 0.028);
    let arc = a.col(|i| ahead[i] + breath[i] * 0.011 + 0.021 * fall[i]);
    let smoothed = q(&chest, 0.137);
    let lift = a.col(|i| {
        let target = torso[i] + (delta[i] * RAD).clamp(0.052, 0.487) * (0.815 - 0.175 * a.runs[i]);
        amp[i] * 0.786 * (limit(target + arc[i], -0.056, 0.734, 0.041) - smoothed[i])
    });
    let turn = a.col(|i| {
        let x = mv(&mul_mat(&tr(&a.r[i]), &r[i][3]), EX);
        (-x[2]).atan2(x[0])
    });
    let mean = q(&turn, 0.314);
    let [twist, lean, nod, scan] = [0.712, 0.792, 0.827, 0.971].map(|w| noise(a, &mut rng, w));
    let yaw =
        a.col(|i| amp[i] * ((0.221 - 0.114 * a.runs[i]) * (turn[i] - mean[i]) + 0.013 * twist[i]));
    let tilt = a.col(|i| amp[i] * (0.113 * (waist[i] - torso[i]) + 0.011 * lean[i]));
    let ahead = a.shift(&torso, 0.087);
    let smoothed = q(&n, 0.099);
    let scout = match *ground {
        Ground::Flight { up, surround, .. } => {
            let early = a.shift(surround, 0.453);
            let late = a.shift(surround, -0.037);
            let down = if up { -0.15 } else { 1. };
            a.col(|i| 0.121 * (early[i] - late[i]) + 0.046 * down * surround[i])
        }
        #[cfg(feature = "skills-terrain")]
        Ground::Trail { grade, care } => {
            let early = a.shift(grade, 0.476);
            let mean = smooth(grade, 0.27 * a.p.hz);
            a.col(|i| -0.223 * (early[i] - mean[i]) + 0.039 * care[i])
        }
    };
    for (i, w) in r.iter_mut().enumerate() {
        let h = &a.r[i];
        extension(
            &mut w[2],
            h,
            -0.173 * lift[i] + 0.311 * tilt[i],
            0.264 * yaw[i],
            0.,
        );
        extension(&mut w[3], h, lift[i], yaw[i], tilt[i]);
        let target = ahead[i] + RAD * neck[i] + 0.045 - 0.056 * a.runs[i];
        let target = limit(
            target + (0.48 * arc[i] + 0.031 * fall[i] + 0.012 * nod[i]),
            0.106,
            0.626,
            0.049,
        );
        let movement = amp[i] * 0.916 * (target - smoothed[i]);
        extension(&mut w[4], h, movement, 0.421 * yaw[i], 0.48 * tilt[i]);
        let look = limit(head[i], -0.009, 0.418, 0.033) + scout[i];
        let aim = limit(
            look + 0.206 * movement - 0.27 * arc[i] + 0.014 * scan[i],
            -0.078,
            0.503,
            0.037,
        );
        extension(
            &mut w[5],
            h,
            follow.focus * amp[i] * (aim - head[i]),
            0.129 * yaw[i],
            0.119 * tilt[i],
        );
    }
    let dominant = if rng.uniform(0., 1.) < 0.47 { 1. } else { -1. };
    let ahead = a.shift(&arc, 0.034);
    for (s, j, leg) in [(-1., 7, 69), (1., 33, 83)] {
        let [old, ext] = [j, j + 1].map(|k: usize| {
            r.iter()
                .zip(&a.r)
                .map(|(w, h)| unit(mv(&tr(h), mv(&w[k], bone(k + 1)))))
                .collect::<Vec<_>>()
        });
        let current = a.col(|i| angle(old[i], ext[i]));
        let swing = a.col(|i| 0.51 * pitch(old[i]) + 0.49 * pitch(ext[i]));
        let center = q(&swing, 0.318);
        let momentum = q(&a.col(|i| swing[i] - center[i]), 0.039);
        let [d, e, o, b, y] = [0.872, 0.813, 0.584, 0.716, 0.644].map(|w| noise(a, &mut rng, w));
        let bend = q(&current, 0.254);
        let delay = a.shift(&momentum, -0.063);
        let mut upper = Col::with_capacity(r.len());
        let mut forward = Col::with_capacity(r.len());
        let mut outer = Col::with_capacity(r.len());
        let mut inner = Col::with_capacity(r.len());
        let mut risk = Col::with_capacity(r.len());
        for (i, w) in r.iter_mut().enumerate() {
            let m = momentum[i];
            let run = a.runs[i];
            let k = amp[i];
            let target = limit(elbow[i] * RAD, 0.37, 1.559, 0.032);
            let more = dominance[i] * (if s == dominant { 1.14 } else { -0.882 }) + 0.043 * d[i];
            let extra = m * more + 0.026 * e[i];
            let wish = limit(
                k * (0.886 - 0.31 * run) * (target - bend[i]),
                -0.434,
                0.223,
                0.032,
            );
            let rem = limit(wish, -current[i] + 0.112, 0.247, 0.027);
            let hor = k * (0.111 * m - 0.052 * (1. - run) + extra + 0.357 * ahead[i]);
            upper.push(pitch(old[i]) - 0.45 * rem + hor);
            forward.push(pitch(ext[i]) + 0.55 * rem + hor + 0.211 * k * (delay[i] - m));
            let side = k * (0.042 + 0.237 * lateral[i]) * (0.89 - 0.71 * run);
            let oppose = 0.807 * (m * 4.3).tanh();
            outer.push(
                old[i][0] * s
                    + side * (0.056 + 0.823 * oppose - 0.243 * (3.14 * m).tanh())
                    + 0.008 * k * o[i],
            );
            inner.push(
                ext[i][0] * s + side * (0.31 - 0.813 * oppose) - k * 0.0195 * (5.4 * m).tanh()
                    + 0.012 * k * b[i],
            );
            let sway = k * (-0.125 * m + 0.021 * y[i]);
            let h = &a.r[i];
            extension(
                &mut w[j - 1],
                h,
                lift[i],
                0.93 * yaw[i] - s * sway,
                tilt[i] + 0.042 * s * k,
            );
            let spine = add(mv(&w[1], bone(2)), mv(&w[2], bone(3)));
            let shoulder = add(add(spine, mv(&w[3], bone(j - 1))), mv(&w[j - 1], bone(j)));
            let start = mv(&tr(h), sub(shoulder, mv(&w[1], bone(leg))));
            let thigh = mv(&tr(h), mv(&w[leg], bone(leg + 1)));
            let high = ray(upper[i], s * outer[i]);
            let low = ray(forward[i], s * inner[i]);
            let path = add(
                add(start, scale(high, length(bone(j + 1)))),
                scale(low, length(bone(j + 2))),
            );
            risk.push(clearance(path, low, thigh, s));
        }
        let spread = q(&risk, 0.078);
        let anticipated = a.shift(&spread, 0.049);
        let lag = a.shift(&forward, -0.073);
        let [bend, spin] = [0.436, 0.98].map(|w| noise(a, &mut rng, w));
        for (i, w) in r.iter_mut().enumerate() {
            let h = &a.r[i];
            let k = amp[i];
            let high = ray(
                upper[i],
                limit(outer[i] + 1.91 * k * anticipated[i], -0.012, 0.633, 0.015) * s,
            );
            let low = ray(
                forward[i],
                limit(inner[i] + 2.98 * k * spread[i], -0.539, 0.55, 0.015) * s,
            );
            let base = align(mv(h, old[i]), mv(h, high));
            let new = align(mv(h, ext[i]), mv(h, low));
            w[j] = mul_mat(&base, &w[j]);
            w[j + 1] = mul_mat(&new, &w[j + 1]);
            let bend = k * (0.183 * (lag[i] - forward[i]) + 0.021 * bend[i]);
            let oppose = 0.807 * (momentum[i] * 4.3).tanh();
            let spin = k * (0.229 * oppose + 0.062 * spin[i]) * (1. - 0.54 * a.runs[i]);
            let roll = mul_mat(&expv(scale(mv(h, low), -s * spin)), h);
            let dif = mul_mat(&mul_mat(&mul_mat(&roll, &xyz(-bend, 0., 0.)), &tr(h)), &new);
            let palm = w[j + 2];
            let diff = mul_mat(&mul_mat(&dif, &palm), &tr(&palm));
            for joint in &mut w[j + 2..j + 18] {
                *joint = mul_mat(&diff, joint);
            }
        }
        if a.runs.iter().all(|&run| run == 0.) {
            let jitter = noise(a, &mut rng, 0.492);
            let curl = a.col(|i| {
                limit(
                    0.321
                        + 0.039 * s
                        + 0.037 * upper[i].sin()
                        + 0.026 * jitter[i]
                        + 0.013 * fall[i],
                    0.21,
                    0.538,
                    0.024,
                )
            });
            fingers(r, j + 2, s, &curl);
        }
    }
    Ok(())
}

// Sample the palm and fingers against the moving knee in the pelvis frame.
fn clearance(path: Vec3, low: Vec3, thigh: Vec3, s: f64) -> f64 {
    let denom = (thigh[1] * thigh[1] + thigh[2] * thigh[2]).max(0.025);
    let risk = [0., 0.05, 0.114]
        .into_iter()
        .map(|v| {
            let mark = add(path, scale(low, v));
            let projection = ((mark[1] * thigh[1] + mark[2] * thigh[2]) / denom).clamp(0., 0.82);
            let diff = sub(mark, scale(thigh, projection));
            let d = length([0., diff[1], diff[2]]) / 0.176;
            let gate = (0.126 - 0.031 * projection) * (1. - d * d).max(0.003).sqrt();
            gate - diff[0] * s
        })
        .fold(f64::NEG_INFINITY, f64::max);
    0.009 * softplus(risk / 0.009)
}
