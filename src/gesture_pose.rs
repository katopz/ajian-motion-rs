//! `movement/gesture_pose.py` — conversational hand targets on the open rig.

use crate::assets;
use crate::conversational_hands::{plan, Choice, Decision, Sample, Side, Target, LEFT, RIGHT};
use crate::format::{rows, AjianError};
use crate::input;
use crate::linalg::{cross, mul_mat, mv, tr, Mat3, NumpyTrig, Vec3};
use crate::rig::{self, align_frames, blend_frames, swing, turn, Rig, RAD};
use serde_json::{json, Value};

type Touched = Vec<[bool; 87]>;

/// Reserve authored arms before assigning gestures, regardless of list order.
/// The events have passed the scene schema.
fn plan_scene(events: &[Value]) -> Result<Vec<Decision>, AjianError> {
    let (mut cues, mut occupied) = (Vec::new(), Vec::new());
    for event in events {
        let side: Side = match event["kind"].as_str() {
            Some("gesture") => {
                cues.push(event);
                continue;
            }
            Some("arm" | "wave") => usize::from(event["side"] == "right"),
            Some("rotate") => match event["joint"].as_u64() {
                Some(6..=9) => LEFT,
                Some(32..=35) => RIGHT,
                _ => continue,
            },
            _ => continue,
        };
        let time = |key| input::float(&event[key]);
        let at = time("at")?;
        occupied.push((side, at, at + time("duration")?));
    }
    plan(&cues, &occupied)
}

/// `_digits` — blend each joint in its parent's frame so the palm carries
/// every digit. Entry `k` belongs to joint `wrist + 1 + k`.
fn digits(
    rig: &Rig,
    world: &[[Mat3; 87]],
    wrist: usize,
    sign: f64,
    target: &Target,
    samples: &[Sample],
) -> Vec<Vec<Mat3>> {
    let weight: Vec<f64> = samples.iter().map(|s| s.digits).collect();
    let mut local: Vec<Vec<Mat3>> = (wrist + 1..wrist + 16)
        .map(|j| {
            let parent = rig.par[j] as usize;
            world
                .iter()
                .map(|w| mul_mat(&tr(&w[parent]), &w[j]))
                .collect()
        })
        .collect();
    for (finger, curl) in target.curl.iter().enumerate() {
        let fan = (finger as f64 - 1.5) * 5.0 * target.spread;
        for (k, amount) in [36.0, 76.0, 42.0].into_iter().enumerate() {
            let goal: Vec<Mat3> = samples
                .iter()
                .map(|s| {
                    // Preserve an extended index even when the point carries an accent.
                    let bend = curl * (1.0 + 0.12 * s.stress);
                    turn(if k == 0 { fan } else { 0.0 }, 0.0, -sign * (amount * bend))
                })
                .collect();
            let joint = &mut local[3 * finger + k];
            *joint = blend_frames(joint, &goal, &weight);
        }
    }
    let grip = target.curl.iter().sum::<f64>() / 4.0;
    let thumb = [12.0 + 22.0 * grip, 6.0 + 18.0 * grip, 5.0 + 14.0 * grip];
    for (k, angle) in thumb.into_iter().enumerate() {
        let lift = if k == 0 { 12.0 - 8.0 * grip } else { 0.0 };
        let goal = turn(lift, -sign * angle, -sign * grip * 12.0);
        let joint = &mut local[12 + k];
        *joint = blend_frames(joint, &vec![goal; samples.len()], &weight);
    }
    local
}

/// `apply` — update world rotations and mark the affected frames. Blocked cues
/// go to `warnings`.
pub fn apply(
    events: &[Value],
    times: &[f64],
    rotations: &mut [[Mat3; 87]],
    warnings: &mut Vec<String>,
) -> Result<Touched, AjianError> {
    let rig = assets::rig();
    let mut touched = vec![[false; 87]; times.len()];
    for cue in plan_scene(events)? {
        if cue.choice == Choice::Blocked {
            warnings.push(format!(
                "Gesture at {} s blocked: {}",
                cue.at_text, cue.reason
            ));
        }
        let ix: Vec<usize> = (0..times.len())
            .filter(|&i| cue.at < times[i] && times[i] < cue.until)
            .collect();
        for side in [LEFT, RIGHT] {
            let Some(target) = &cue.hands[side] else {
                continue;
            };
            let (sign, w) = if side == LEFT { (-1.0, 9) } else { (1.0, 35) };
            let samples: Vec<Sample> = ix
                .iter()
                .filter_map(|&i| cue.sample(times[i])[side].take())
                .collect();
            let world: Vec<[Mat3; 87]> = ix.iter().map(|&i| rotations[i]).collect();
            let joint = |j: usize| -> Vec<Mat3> { world.iter().map(|w| w[j]).collect() };
            let weights = |of: fn(&Sample) -> f64| -> Vec<f64> { samples.iter().map(of).collect() };
            let local = digits(rig, &world, w, sign, target, &samples);
            // Define palm orientation from the rig's metacarpals. Share roll
            // with the forearm and interpolate wrist bend in the forearm frame.
            let vec = |j: usize| rig::vec(rig, j);
            let fingers = [1, 4, 7, 10]
                .into_iter()
                .fold([0.0; 3], |sum: Vec3, i| add(sum, vec(w + i)));
            let (near, far) = (vec(w + 1), vec(w + 10));
            let inward =
                cross(fingers, std::array::from_fn(|c| near[c] - far[c])).map(|c| sign * c);
            let facing = |bone: Vec3| -> Vec<Mat3> {
                samples
                    .iter()
                    .map(|s| swing(bone, inward, s.target.lower, s.target.palm))
                    .collect()
            };
            let (fore, hand) = (facing(vec(w)), facing(fingers));
            let upper = joint(w - 2);
            let along: Vec<Vec3> = upper.iter().map(|m| mv(m, vec(w - 1))).collect();
            let aim: Vec<Mat3> = align_frames(&along, &vec![target.upper; ix.len()])
                .iter()
                .zip(&upper)
                .map(|(a, m)| mul_mat(a, m))
                .collect();
            let new_upper = blend_frames(&upper, &aim, &weights(|s| s.upper));
            let lower = joint(w - 1);
            let rest: Vec<Mat3> = world
                .iter()
                .map(|m| mul_mat(&tr(&m[w - 1]), &m[w]))
                .collect();
            let new_lower = blend_frames(&lower, &fore, &weights(|s| s.lower));
            let bend: Vec<Mat3> = fore
                .iter()
                .zip(&hand)
                .map(|(f, h)| mul_mat(&tr(f), h))
                .collect();
            let bend = blend_frames(&rest, &bend, &weights(|s| s.wrist));
            for (n, &i) in ix.iter().enumerate() {
                let pose = &mut rotations[i];
                pose[w - 2] = new_upper[n];
                pose[w - 1] = new_lower[n];
                pose[w] = mul_mat(&new_lower[n], &bend[n]);
                for (k, turns) in local.iter().enumerate() {
                    let j = w + 1 + k;
                    pose[j] = mul_mat(&pose[rig.par[j] as usize], &turns[n]);
                }
                touched[i][w - 2..w + 16].fill(true);
            }
        }
    }
    Ok(touched)
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|c| a[c] + b[c])
}

/// `overlay` — gestures at the output frame rate, independent of the body key
/// grid.
pub fn overlay(
    mut track: Value,
    events: &[Value],
    warnings: &mut Vec<String>,
) -> Result<Value, AjianError> {
    let rig = assets::rig();
    let mut poses = input::poses(input::field(&track, "poses")?)?;
    let n = poses.len();
    let duration = input::float(input::field(&track, "duration")?)?;
    let step = duration / (n - 1) as f64;
    let mut times: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    times[n - 1] = duration;
    let body: Vec<Vec3> = poses.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let quats: Vec<[f64; 4]> = poses
        .iter()
        .flat_map(|r| r[3..].as_chunks::<4>().0.iter().copied())
        .collect();
    let mut world = rig::unpack(rig, &body, &quats).d;
    let touched = apply(events, &times, &mut world, warnings)?;
    if !touched.iter().flatten().any(|t| *t) {
        return Ok(track);
    }
    // Keep the reconstructed body, reserved arms and frames outside each cue.
    let packed = rig::pack(rig, &world);
    for (f, row) in poses.iter_mut().enumerate() {
        for (c, &j) in rig.ids.iter().enumerate() {
            if touched[f][j] {
                row[3 + 4 * c..7 + 4 * c].copy_from_slice(&packed[f][c]);
            }
        }
    }
    let limit = (15.0 * RAD).np_cos();
    let mut signs = vec![[1.0f64; 51]; n];
    for f in 1..n {
        for (c, &j) in rig.ids.iter().enumerate() {
            let dot: f64 = (3 + 4 * c..7 + 4 * c)
                .map(|k| poses[f][k] * poses[f - 1][k])
                .sum();
            if (touched[f][j] || touched[f - 1][j]) && dot.abs() < limit {
                return Err(AjianError::TooFast);
            }
            signs[f][c] = signs[f - 1][c] * if dot < 0.0 { -1.0 } else { 1.0 };
        }
    }
    for (row, signs) in poses.iter_mut().zip(&signs) {
        for (quat, sign) in row[3..].as_chunks_mut::<4>().0.iter_mut().zip(signs) {
            quat.iter_mut().for_each(|c| *c *= sign);
        }
    }
    track["poses"] = json!(rows(&poses));
    Ok(track)
}
