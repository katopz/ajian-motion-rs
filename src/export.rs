//! `movement/export.py::bvh` — the 51-joint BVH writer (ZXY degrees,
//! centimetre offsets, np.savetxt %.6f motion rows) — and `export.py::transfer`,
//! the VRM retarget behind `--vrm`.

use crate::assets;
use crate::format::AjianError;
use crate::input;
use crate::npz::{self, Array};
use crate::retarget;
use crate::rig;
use crate::scipy_rot;
use crate::vrm::Avatar;
use serde_json::Value;

/// `export.transfer` — the `.npz` bytes for a clip on the VRM file `model`.
pub fn vrm_npz(track: &Value, model: &[u8]) -> Result<Vec<u8>, AjianError> {
    let rig = assets::rig();
    let x = input::poses(input::field(track, "poses")?)?;
    let duration = input::float(input::field(track, "duration")?)?;
    let body: Vec<[f64; 3]> = x.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let q: Vec<[f64; 4]> = x
        .iter()
        .flat_map(|r| r[3..].as_chunks::<4>().0.iter().copied())
        .collect();
    if q.iter().any(|q| q.iter().all(|c| *c == 0.0)) {
        return Err(AjianError::ZeroQuaternion);
    }
    let pose = rig::unpack(rig, &body, &q);
    let avatar = Avatar::read(model)?;
    let n = pose.n();
    let clearance: Vec<[f64; 2]> = (0..n)
        .map(|f| {
            [71, 85].map(|k| {
                let [heel, ball] = rig::sole(&pose.p[f], &pose.d[f], k, rig);
                heel[1].min(ball[1])
            })
        })
        .collect();
    let frames = retarget::run(&avatar, rig, &pose, &clearance)?;
    if frames.iter().any(|v| !v.is_finite()) {
        return Err(AjianError::Message("Non-finite VRM result".into()));
    }
    // np.linspace(0, duration, n)
    let step = duration / (n - 1) as f64;
    let mut seconds: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    seconds[n - 1] = duration;
    let hips = [avatar.bone("hips") as i64];
    Ok(npz::write(&[
        ("frames", Array::f32(&frames, &[n, frames.len() / n])),
        ("seconds", Array::f64(&seconds, &[n])),
        ("hips_index", Array::i64(&hips, &[])),
        ("parents", Array::i32(&avatar.par, &[avatar.par.len()])),
        ("names", Array::text(&avatar.names)),
    ]))
}

/// `export.bvh` — returns the full file text (ASCII, trailing newline).
pub fn bvh_text(track: &Value) -> Result<String, AjianError> {
    let rig = assets::rig();
    let mut output = vec!["HIERARCHY".to_string()];
    let mut order: Vec<usize> = Vec::new();
    fn emit(
        rig: &rig::Rig,
        output: &mut Vec<String>,
        order: &mut Vec<usize>,
        j: usize,
        level: usize,
    ) {
        let pre = "  ".repeat(level);
        order.push(j);
        output.push(format!(
            "{pre}{}{}",
            if level == 0 { "ROOT " } else { "JOINT " },
            rig.names[rig.ids.iter().position(|&x| x == j).unwrap()]
        ));
        output.push(format!("{pre}{{"));
        let offset: [f64; 3] = if level > 0 {
            let v = rig::vec(rig, j);
            [v[0] * 100.0, v[1] * 100.0, v[2] * 100.0]
        } else {
            [0.0; 3]
        };
        output.push(format!(
            "{pre}  OFFSET {} {} {}",
            fmt6(offset[0]),
            fmt6(offset[1]),
            fmt6(offset[2])
        ));
        let channels = if level == 0 {
            "6 Xposition Yposition Zposition ".to_string()
        } else {
            "3 ".to_string()
        };
        output.push(format!(
            "{pre}  CHANNELS {}Zrotation Xrotation Yrotation",
            channels
        ));
        let kids: Vec<usize> = (0..87).filter(|&i| rig.par[i] == j as i32).collect();
        if kids.is_empty() {
            let tip: [f64; 3] = if j == 5 {
                [0.0, 14.0, 0.0]
            } else if j == 72 || j == 86 {
                [0.0, 0.0, 6.0]
            } else {
                let v = rig::vec(rig, j);
                let n = v[0].hypot(v[1]).hypot(v[2]).max(1e-10);
                [v[0] / n * 1.7, v[1] / n * 1.7, v[2] / n * 1.7]
            };
            output.push(format!("{pre}  End Site"));
            output.push(format!("{pre}  {{"));
            output.push(format!(
                "{pre}    OFFSET {} {} {}",
                fmt5(tip[0]),
                fmt5(tip[1]),
                fmt5(tip[2])
            ));
            output.push(format!("{pre}  }}"));
        }
        for child in kids {
            emit(rig, output, order, child, level + 1);
        }
        output.push(format!("{pre}}}"));
    }
    emit(rig, &mut output, &mut order, 1, 0);

    let poses = input::poses(input::field(track, "poses")?)?;
    let duration = input::float(input::field(track, "duration")?)?;
    // r = Rotation.from_quat(q[:, 3:].reshape(-1, 4)).as_euler('ZXY') → (n, 51, 3)
    // r = Rotation.from_quat(...).as_euler('ZXY') → radians (n, 51, 3);
    // unwrap in RADIANS first, then rad2deg, then the column reorder.
    let n = poses.len();
    let mut angles = vec![vec![0.0f64; 3 * order.len()]; n];
    for (f, row) in poses.iter().enumerate() {
        for (c, j) in order.iter().enumerate() {
            let col = rig.ids.iter().position(|&x| x == *j).unwrap();
            let q = [
                row[3 + 4 * col],
                row[3 + 4 * col + 1],
                row[3 + 4 * col + 2],
                row[3 + 4 * col + 3],
            ];
            let eul = euler_zxy_rad(scipy_rot::from_quat(q));
            angles[f][3 * c..3 * c + 3].copy_from_slice(&eul);
        }
    }
    // np.unwrap along axis 0 per column, in radians.
    for col in 0..3 * order.len() {
        let mut colvals: Vec<f64> = (0..n).map(|f| angles[f][col]).collect();
        crate::linalg::unwrap_axis0(&mut colvals);
        for (f, v) in colvals.into_iter().enumerate() {
            angles[f][col] = v;
        }
    }
    for f in 0..n {
        for a in angles[f].iter_mut() {
            *a *= 180.0 / std::f64::consts::PI;
        }
    }
    let frame_time = duration / (n - 1) as f64;
    output.push("MOTION".to_string());
    output.push(format!("Frames: {}", n));
    output.push(format!("Frame Time: {:.10}", frame_time));
    let mut text = output.join("\n");
    text.push('\n');
    // np.savetxt(fmt='%.6f') on column_stack((q[:, :3] * 100, angles))
    for (f, row) in poses.iter().enumerate() {
        let mut parts = Vec::with_capacity(3 + 3 * order.len());
        for c in 0..3 {
            parts.push(fmt6(row[c] * 100.0));
        }
        parts.extend(angles[f].iter().map(|a| fmt6(*a)));
        text.push_str(&parts.join(" "));
        text.push('\n');
    }
    Ok(text)
}

fn fmt6(v: f64) -> String {
    format!("{:.6}", v)
}

fn fmt5(v: f64) -> String {
    format!("{:.5}", v)
}

/// as_euler('ZXY') in radians (no degree scaling).
fn euler_zxy_rad(q: [f64; 4]) -> [f64; 3] {
    // seq 'zxy' reversed for intrinsic: 'yxz'
    let seq = [1usize, 0, 2]; // y, x, z
    let i = seq[0];
    let j = seq[1];
    let k = seq[2];
    let symmetric = i == k;
    let k = if symmetric { 3 - i - j } else { k };
    let sign = ((i as i32 - j as i32) * (j as i32 - k as i32) * (k as i32 - i as i32)) / 2;
    let (a, b, c, d) = if symmetric {
        (q[3], q[i], q[j], q[k] * sign as f64)
    } else {
        (
            q[3] - q[j],
            q[i] + q[k] * sign as f64,
            q[j] + q[3],
            q[k] * sign as f64 - q[i],
        )
    };
    crate::scipy_rot::get_angles_public(
        false,
        symmetric,
        sign,
        std::f64::consts::PI / 2.0,
        a,
        b,
        c,
        d,
    )
}
