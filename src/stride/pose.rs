//! `movement/stride/pose.py`: trunk, head, arms and fingers over the solved
//! legs, and the 207-value rows.

use super::signal::{gradient_step, interp, time_noise};
use super::state::{Col, State};
use super::vectors::{
    align, blend, body, bone, degrees, ease, expv, length, limit, mix, rest, ry, scale, smooth,
    softplus, sub, unit, xyz, World, PI2, RAD,
};
use super::Detail;
use crate::format::AjianError;
use crate::linalg::{cross, mul_mat, mv, tr, Mat3, Vec3};
use crate::motion::Motion;
use crate::rig;

pub(super) fn ray(pitch: f64, lateral: f64) -> Vec3 {
    let z = (1.0 - lateral * lateral).max(0.002).sqrt();
    [lateral, -z * pitch.cos(), z * pitch.sin()]
}

pub(super) fn arm_axis(v: Vec3, rest: Vec3, pitch: f64, s: f64, swivel: f64) -> Mat3 {
    let r = xyz(-pitch, -s * swivel, 0.0);
    mul_mat(&align(mv(&r, rest), v), &r)
}

pub(super) fn hand_basis(s: f64, tilt: f64, abduct: f64, twist: f64) -> Mat3 {
    let j = if s < 0.0 { 9 } else { 35 };
    let (middle, ring, index) = (bone(j + 4), bone(j + 7), bone(j + 1));
    let palm = std::array::from_fn(|c| 0.48 * middle[c] + 0.32 * ring[c] + 0.20 * index[c]);
    let rel = mul_mat(&xyz(-tilt, 0.0, 0.0), &degrees(5.0, -s * 16.0, -s * 31.0));
    let along = ray(tilt, abduct * s);
    let aimed = mul_mat(&align(mv(&rel, palm), along), &rel);
    mul_mat(&expv(scale(along, -s * twist)), &aimed)
}

/// Curl every digit of the hand at `w` by `grip`, following the palm frame.
pub(super) fn fingers(r: &mut World, w: usize, s: f64, grip: &[f64]) {
    let across = unit(sub(rest(w + 1), rest(w + 10)));
    let forward = unit(sub(rest(w + 4), rest(w)));
    let normal = scale(unit(cross(across, forward)), -s);
    let par = &body().par;
    for (row, &grip) in r.iter_mut().zip(grip) {
        for (finger, weight) in [0.74, 0.87, 1.07, 1.23].into_iter().enumerate() {
            let j = w + 1 + 3 * finger;
            let axis = unit(cross(bone(j + 1), normal));
            for (i, amp) in [0.29, 0.79, 0.58].into_iter().enumerate() {
                let angle = grip * amp * weight + if i == 0 { 0.012 } else { 0.036 };
                let mut q = expv(scale(axis, angle));
                if i == 0 {
                    let splay = (1.5 - finger as f64) * s * 0.051 * (1.0 - grip);
                    q = mul_mat(&q, &expv(scale(normal, splay)));
                }
                row[j + i] = mul_mat(&row[par[j + i] as usize], &q);
            }
        }
        for (i, amp) in [0.28, 0.34, 0.25].into_iter().enumerate() {
            let j = w + 13 + i;
            let bend = amp * grip + 0.065;
            let q = xyz(-bend * 0.55, s * bend * 0.5, -s * bend * 0.38);
            row[j] = mul_mat(&row[par[j] as usize], &q);
        }
    }
}

pub fn torso(a: &mut State, r: &mut World) {
    let life = a.p.life;
    let breath = a.col(|i| {
        ((PI2 * (a.t[i] / 3.76 + 0.15)).sin() + 0.29 * (PI2 * a.t[i] / 1.93).sin()) * life
    });
    let balance = scaled(time_noise(&a.t, &mut a.seed, 1.11, 0.96, 0.0), life);
    let wander = scaled(time_noise(&a.t, &mut a.seed, 0.74, 0.012, 0.0), life);
    let a = &*a;
    let f = |k: &str| &a.y[k];
    let (pitch, side_bend, neckx) = (f("pitch"), f("side_bend"), f("neckx"));
    let twist = a.col(|i| f("chest_yaw")[i] + a.pose_lead[i]);
    let roll = a.col(|i| f("chest_roll")[i] * 1.04 + a.tilt_corr[i]);
    let bend = a.col(|i| side_bend[i] * 0.84 + a.extra_side[i]);
    let z0 = a.col(|i| f("hip_roll")[i] + a.extra_roll[i]);
    let y0 = a.col(|i| f("hip_yaw")[i] + a.extra_yaw[i]);
    let mut fwd = a.col(|i| pitch[i] * 0.73 + RAD * (1.78 + 0.28 * breath[i]) + a.extra_lean[i]);
    // Mean displacement from pelvis through spine, then the ribcage.
    let mut mid = a.col(|i| {
        let hip = -0.042 + 0.146 * a.runs[i] + a.add_hip_pitch[i];
        limit((fwd[i] - 0.51 * hip - 0.042) / 0.49, -0.48, 0.58, 0.015)
    });
    let midroll = a.col(|i| {
        let level = limit((-bend[i] - 0.49 * z0[i]) / 0.51, -0.28, 0.28, 0.015);
        let Some(bank) = &a.applied_bank else {
            return level;
        };
        let banked = limit((-bend[i] - 0.53 * z0[i]) / 0.47, -0.49, 0.49, 0.029);
        mix(level, banked, ease(bank[i].abs(), 0.034, 0.258))
    });
    let mut chest =
        a.col(|i| fwd[i] * 0.62 + RAD * (4.25 + 0.48 * breath[i]) + 0.28 * a.extra_lean[i]);
    if a.power.is_some() {
        [fwd, mid, chest] = super::sprint::upper(a, fwd, mid, chest);
    }
    // The head responds to the route and the trunk at different frequencies.
    let slow_twist = smooth(&twist, 0.047 * a.p.hz);
    let sink = gradient_step(&a.vertical, a.dt);
    for i in 0..a.n() {
        let (h, tw, rl, ch) = (a.h[i], twist[i], roll[i], chest[i]);
        let r = &mut r[i];
        r[2] = mul_mat(&ry(h + mix(y0[i], tw, 0.61)), &xyz(mid[i], 0.0, midroll[i]));
        r[3] = mul_mat(
            &ry(h + tw * 0.91),
            &xyz(ch, 0.0, rl * 0.76 - bend[i] * 0.22),
        );
        let nx = limit(-neckx[i] * 2.51, -0.125, 0.125, 0.015);
        let turn = slow_twist[i] * 0.33 + (balance[i] * 0.88) * RAD + a.gaze_lead[i];
        let gaze = balance[i] * 1.8 * RAD + wander[i];
        let nod = fwd[i] * 0.087 + sink[i] * 0.071 - 0.009 * breath[i] + 0.008 * balance[i];
        r[4] = mul_mat(
            &ry(h + turn * 0.80 + gaze * 0.36),
            &xyz(
                0.24 * ch + nod * 0.55 + RAD * 3.8,
                0.0,
                nx * 0.8 - rl * 0.16,
            ),
        );
        r[5] = mul_mat(
            &ry(h + turn + gaze),
            &xyz(
                RAD * (1.1 + a.runs[i] * 1.88) + nod + a.eyes[i],
                0.0,
                nx * 0.26 + 0.012 * balance[i] - bend[i] * 0.12,
            ),
        );
        if let Some(power) = &a.power {
            // Preserve the direction of attention as the torso lowers.
            let d = |k: &str| a.sprint[k][i];
            let drive = limit(d("head_pitch") * 0.237 + 0.034, -0.137, 0.303, 0.025);
            let heading = h + a.gaze_lead[i] + gaze * 0.66 + 0.277 * tw + 0.18 * d("head_yaw");
            let neck = mul_mat(
                &ry(heading * 0.80 + h * 0.20),
                &xyz(0.62 * ch + nod * 0.62, 0.0, 0.51 * rl),
            );
            let head = mul_mat(
                &ry(heading),
                &xyz(
                    drive + 0.39 * nod + a.eyes[i],
                    0.0,
                    0.34 * rl + 0.22 * d("head_roll"),
                ),
            );
            r[4] = blend(&r[4], &neck, power[i]);
            r[5] = blend(&r[5], &head, power[i]);
        }
        if let Some(quiet) = &a.rest_signal {
            let q = |k: &str| quiet[k][i];
            let neck = mul_mat(
                &ry(h + 0.55 * q("head_yaw") + 0.51 * a.gaze_lead[i]),
                &xyz(q("neck_pitch") * 0.7, 0.0, q("neck_roll") * 0.83),
            );
            let head = mul_mat(
                &ry(h + 0.82 * q("head_yaw") + a.gaze_lead[i]),
                &xyz(q("head_pitch") * 0.77 + 0.019, 0.0, q("head_roll") * 0.8),
            );
            r[4] = blend(&r[4], &neck, a.head_idle[i]);
            r[5] = blend(&r[5], &head, a.head_idle[i]);
        }
        let shoulders = xyz(ch, 0.0, rl);
        r[6] = mul_mat(&ry(h + tw + 0.81 * RAD), &shoulders);
        r[32] = mul_mat(&ry(h + tw - 0.81 * RAD), &shoulders);
    }
}

fn scaled(mut x: Col, k: f64) -> Col {
    x.iter_mut().for_each(|x| *x *= k);
    x
}

/// Pitch of both bones and how far each leans out, for one arm.
pub(super) struct Swing {
    pub angle: Col,
    pub fore: Col,
    pub side: Col,
    pub low: Col,
    /// How close the arm hangs to straight, before the rest pose blends in.
    passing: Col,
}

fn swing(a: &State, s: f64, drift: &[f64], field: bool) -> Swing {
    let run = &a.runs;
    let (upper, lower) = (if s < 0.0 { 7 } else { 33 }, if s < 0.0 { 8 } else { 34 });
    let (len_up, len_low) = (length(bone(upper + 1)), length(bone(lower + 1)));
    let f = |k: &str| a.side(s, k);
    let gain = |i: usize| (a.p.arm - 1.0) * a.walkweight[i];
    let (up_arm, forearm) = (f("up_arm"), f("fore"));
    let mut w = Swing {
        angle: a.col(|i| {
            up_arm[i] + gain(i) * (up_arm[i] + 0.073 + 0.426 * run[i]) - 0.013
                + 0.32 * drift[i]
                + a.upper_swing[i] * 0.52
        }),
        fore: a.col(|i| {
            forearm[i] + gain(i) * (forearm[i] - 0.31 - 0.81 * run[i]) - 0.028
                + drift[i]
                + a.upper_swing[i]
        }),
        side: a.col(|i| limit(f("out_arm")[i] - 0.033, -0.01, 0.53, 0.015)),
        low: a.col(|i| limit(f("out_fore")[i] - 0.016, -0.50, 0.39, 0.015)),
        passing: vec![],
    };
    w.passing = a.col(|i| {
        let k = (w.angle[i] * 0.54 + w.fore[i] * 0.46) / 0.36;
        (-(k * k)).exp()
    });
    if field {
        let (mut high, mut low) =
            super::arms::pump_response(a, s, &w.angle, &w.fore, &w.side, &w.low);
        if let Some(power) = &a.power {
            for i in 0..a.n() {
                high[i] = mix(high[i], w.side[i], power[i] * 0.84);
                low[i] = mix(low[i], w.low[i], power[i] * 0.88);
            }
        }
        (w.side, w.low) = (high, low);
    }
    // Room for the ribcage and the hand sweeping beside a loaded hip.
    let need = a.col(|i| {
        let ahead = w.angle[i].sin() * len_up + w.fore[i].sin() * len_low;
        let near = (ahead - 0.008) / 0.105;
        let alongside = (-(near * near)).exp();
        let mut safe = (0.055 + 0.043 * alongside) * (1.0 - run[i])
            + (0.023 + 0.074 * (1.0 - ease(ahead, 0.004, 0.193))) * run[i];
        if field {
            safe = mix(safe, 0.096 - 0.172 * ease(ahead, 0.115, 0.316), run[i]);
        }
        let reach = w.side[i] * len_up + w.low[i] * len_low;
        0.007 * softplus((safe - reach) / 0.007)
    });
    let need = smooth(&need, 0.036 * a.p.hz);
    for i in 0..a.n() {
        w.side[i] += need[i] * 0.23 / len_up;
        w.low[i] += need[i] * 0.77 / len_low;
        // Blend into the rest configuration if a footfall sequence is stopping.
        let g = a.armlife[i];
        w.angle[i] = mix(-0.104 + 0.24 * drift[i], w.angle[i], g);
        w.fore[i] = mix(0.206 + drift[i] * 0.55, w.fore[i], g);
        w.side[i] = mix(0.184, w.side[i], g);
        w.low[i] = mix(0.182, w.low[i], g);
    }
    if let (Some(rest), Some(weight)) = (&a.rest_signal, &a.armrest) {
        let source = |k: &str| &rest[&format!("{}{k}", if s < 0.0 { "l_" } else { "r_" })];
        let (ua, fo, out, spread) = (
            source("ua"),
            source("fore"),
            source("out"),
            source("spread"),
        );
        for i in 0..a.n() {
            let g = weight[i];
            w.angle[i] = mix(w.angle[i], ua[i] - 0.027, g);
            w.fore[i] = mix(w.fore[i], fo[i] - 0.047, g);
            w.side[i] = mix(w.side[i], out[i] + 0.006, g);
            w.low[i] = mix(w.low[i], spread[i] + 0.037, g);
            let reserve = w.side[i] * len_up + w.low[i] * len_low;
            let avoid = 0.007 * softplus((0.093 - s * a.sway[i] * 0.225 - reserve) / 0.007) * g;
            w.side[i] += avoid * 0.334 / len_up;
            w.low[i] += avoid * 0.666 / len_low;
        }
    }
    if let Some(power) = a.power.as_ref().filter(|_| !a.p.is_skill()) {
        // A sudden change in the forearm plane is amplified at the fingertips.
        let filter = |x: &mut Col| {
            let soft = smooth(x, a.p.hz * 0.018);
            for i in 0..x.len() {
                x[i] = mix(x[i], soft[i], power[i]);
            }
        };
        [&mut w.angle, &mut w.fore, &mut w.side, &mut w.low]
            .into_iter()
            .for_each(filter);
    }
    w
}

pub fn arms(a: &mut State, r: &mut World) {
    place_arms(a, r, |_, _, _, _, _| {});
}

/// Blend in the initiating and braking arm strokes on the travel clock.
#[cfg(feature = "skills-move")]
pub(super) fn travel_arms(a: &mut State, r: &mut World, ends: &super::skill_route::Ends) {
    place_arms(a, r, |a, _, _, side, swing| {
        let (upper, fore) = if side == ends.first {
            ("rupper", "rfore")
        } else {
            ("lupper", "lfore")
        };
        let (start_upper, start_fore) = (&ends.on[upper], &ends.on[fore]);
        let (upper, fore) = if side == ends.last {
            ("rupper", "rfore")
        } else {
            ("lupper", "lfore")
        };
        let (stop_upper, stop_fore) = (&ends.off[upper], &ends.off[fore]);
        for (i, &u) in a.tau.iter().enumerate() {
            let d = u - ends.k;
            let strength = 0.69 - 0.30 * a.runs[i];
            let warm = ease(u, -1.25, -0.49) * (1.0 - ease(u, 0.18, 1.27)) * strength;
            let recover = ease(d, -0.34, 0.31) * (1.0 - ease(d, 1.23, 2.37)) * strength;
            swing.angle[i] = mix(
                mix(swing.angle[i], start_upper[i] - 0.024, warm),
                stop_upper[i] - 0.024,
                recover,
            );
            swing.fore[i] = mix(
                mix(swing.fore[i], start_fore[i] - 0.096, warm),
                stop_fore[i] - 0.082,
                recover,
            );
        }
    });
}

pub(super) fn place_arms(
    a: &mut State,
    r: &mut World,
    guard: impl Fn(&State, &World, usize, f64, &mut Swing),
) {
    let life = a.p.life;
    let field = a.p.arm_field() && a.runs.iter().any(|r| *r > 0.0);
    let amount = a.col(|i| {
        let quiet = a.armrest.as_ref().map_or(0.0, |w| w[i]);
        (a.runs[i] * a.armlife[i] * (1.0 - quiet)).clamp(0.0, 1.0)
    });
    // The arms share one frame, which banks and leads into a turn.
    let reference: Vec<Mat3> = (0..a.n())
        .map(|i| {
            let mut frame = a
                .arms_turn
                .as_ref()
                .map_or(a.r[i], |turn| ry(a.h[i] + turn[i]));
            if let Some(bank) = &a.arm_bank {
                let relative = mul_mat(&tr(&a.r[i]), &frame);
                frame = mul_mat(&mul_mat(&a.r[i], &xyz(0.0, 0.0, -bank[i])), &relative);
            }
            frame
        })
        .collect();
    for (s, j) in [(-1.0, 7usize), (1.0, 33)] {
        let drift = scaled(time_noise(&a.t, &mut a.seed, 0.89, 0.018, 0.0), life);
        let a = &*a;
        let mut swing = swing(a, s, &drift, field);
        guard(a, r, j, s, &mut swing);
        let Swing {
            angle,
            fore,
            side,
            low: side_low,
            passing,
        } = swing;
        let arm: Vec<Vec3> = (0..a.n()).map(|i| ray(angle[i], side[i] * s)).collect();
        let low: Vec<Vec3> = (0..a.n()).map(|i| ray(fore[i], side_low[i] * s)).collect();
        for i in 0..a.n() {
            let (run, frame) = (a.runs[i], &reference[i]);
            let upper = arm_axis(arm[i], bone(j + 1), angle[i], s, 0.19 + 0.061 * run);
            let lower = arm_axis(low[i], bone(j + 2), fore[i], s, 0.263 + 0.091 * run);
            let palm = interp(a.t[i] + (-0.024 - 0.011 * run), &a.t, &fore) - RAD * (5.8 + 0.9 * s)
                + drift[i] * 0.4;
            let twist =
                (0.13 + 0.066 * run) * fore[i].sin() - 0.106 * angle[i] - 0.428 * run - 0.075
                    + drift[i] * 1.10;
            let hand = hand_basis(s, palm, 0.67 * side_low[i] + 0.034 * passing[i], twist);
            r[i][j] = mul_mat(frame, &upper);
            r[i][j + 1] = mul_mat(frame, &lower);
            r[i][j + 2] = mul_mat(frame, &hand);
        }
        let curl = a.col(|i| {
            0.342
                + 0.482 * a.runs[i]
                + 0.028 * s * (0.5 + 1.45 * a.t[i]).sin() * life
                + 0.037 * angle[i].sin()
        });
        let digits = field.then(|| super::arms::apply(a, r, j, s, &arm, &low, &reference, &amount));
        let w = j + 2;
        if a.detail == Detail::Body {
            // Digits ride the hand: the identity in its frame.
            for row in r.iter_mut() {
                let hand = row[w];
                row[w + 1..=w + 15].fill(hand);
            }
            continue;
        }
        fingers(r, w, s, &curl);
        let Some(digits) = digits else { continue };
        let par = &body().par;
        for i in 0..a.n() {
            let parent = |b: usize| par[b] as usize;
            let local: [Mat3; 15] = std::array::from_fn(|k| {
                let b = w + 1 + k;
                let own = mul_mat(&tr(&r[i][parent(b)]), &r[i][b]);
                blend(&own, &digits[i][k], amount[i])
            });
            for (k, local) in local.iter().enumerate() {
                let b = w + 1 + k;
                r[i][b] = mul_mat(&r[i][parent(b)], local);
            }
        }
    }
}

/// The padded clip with every joint placed.
pub struct Solved {
    pub a: State,
    pub r: World,
}

impl Solved {
    /// `from_world(root, r)[window]`: root position and 51 local quaternions.
    pub fn rows(&self) -> Vec<Vec<f64>> {
        Self::pack_rows(&self.a, &self.r)
    }
    pub(super) fn pack_rows(a: &State, r: &World) -> Vec<Vec<f64>> {
        let q = rig::pack(body(), r);
        a.window
            .clone()
            .map(|i| {
                a.root[i]
                    .iter()
                    .chain(q[i].iter().flatten())
                    .copied()
                    .collect()
            })
            .collect()
    }

    pub fn motion(&self) -> Result<Motion, AjianError> {
        let window = self.a.window.clone();
        let local = rig::pack(body(), &self.r[window.clone()]);
        let motion = Motion {
            duration: (window.len() - 1) as f64 / self.a.p.hz,
            root: self.a.root[window].to_vec(),
            local: local
                .iter()
                .map(|q| std::array::from_fn(|j| q[j]))
                .collect(),
        };
        let finite = |v: &[f64]| v.iter().all(|v| v.is_finite());
        if motion.root.iter().all(|p| finite(p)) && motion.local.iter().flatten().all(|q| finite(q))
        {
            return Ok(motion);
        }
        Err(AjianError::Arithmetic("Invalid locomotion output"))
    }
}

pub fn render(a: State) -> Solved {
    render_with_feet(a).0
}
pub(super) fn render_with_feet(mut a: State) -> (Solved, [super::state::Foot; 2]) {
    let (mut r, feet) = super::feet::legs(&mut a);
    torso(&mut a, &mut r);
    arms(&mut a, &mut r);
    if let Some(power) = a.power.as_ref().filter(|_| !a.p.is_skill()) {
        let lift = super::balance::flight_height(&a.root, &r, power, a.p.hz);
        for (root, lift) in a.root.iter_mut().zip(lift) {
            root[1] += lift;
        }
    }
    (Solved { a, r }, feet)
}
