//! `movement/compose.py` — overlapping timed motor envelopes on the open
//! rig: scene schema validation, event compilation (look/nod/shake/bow/
//! shift/squat/walk/wave/arm/rotate/gesture), `author` (scene -> track), and
//! `motion.render_scene`.

use crate::actor::universal;
use crate::assets;
use crate::conversational_hands::FIELDS as GESTURE_FIELDS;
use crate::format::{rebuild, rows, AjianError};
use crate::gesture_pose;
use crate::input::field;
use crate::linalg::{
    cross, dot3, mat_vec, mul_mat, mul_mat_bt, norm, tr, unit, Mat3, NumpyTrig, Vec3,
};
use crate::motor::SV;
use crate::rig::{carry_digits, RAD};
use crate::scipy_ndimage::{
    gaussian_filter1d_nearest, gaussian_filter1d_reflect, gaussian_filter1d_wrap,
};
use crate::scipy_rot;
use serde_json::{json, Map, Value};
use std::f64::consts::PI;

/// `compose.step` — same polynomial as `motor.step`, summed in the other order.
fn step(t: f64, a: f64, b: f64) -> f64 {
    let u = ((t - a) / (b - a)).clamp(0.0, 1.0);
    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
}

fn spin_axis(k: usize, a: f64) -> Mat3 {
    let mut axis = [0.0f64; 3];
    axis[k] = 1.0;
    scipy_rot::as_matrix(scipy_rot::from_rotvec([
        axis[0] * a * RAD,
        axis[1] * a * RAD,
        axis[2] * a * RAD,
    ]))
}

fn orient(x: f64, y: f64, z: f64) -> Mat3 {
    mul_mat(
        &mul_mat(&spin_axis(1, y), &spin_axis(0, x)),
        &spin_axis(2, z),
    )
}

fn mix(a: &[Mat3], b: &[Mat3], w: &[f64]) -> Vec<Mat3> {
    (0..a.len())
        .map(|i| {
            let r = mul_mat(&tr(&a[i]), &b[i]);
            let q = scipy_rot::from_matrix(r);
            let mut rv = scipy_rot::as_rotvec(q);
            for c in rv.iter_mut() {
                *c *= w[i];
            }
            mul_mat(&a[i], &scipy_rot::as_matrix(scipy_rot::from_rotvec(rv)))
        })
        .collect()
}

fn side(v: &Value) -> Result<f64, AjianError> {
    match v.as_str() {
        Some("left") => Ok(-1.0),
        Some("right") => Ok(1.0),
        _ => Err(AjianError::Message("side must be left or right".into())),
    }
}

/// A non-number fails the same way an out-of-range one does.
fn bounded(x: &Value, a: f64, b: f64, k: &str) -> Result<f64, AjianError> {
    bounded_by(x, a, b, &fmt(b), k)
}

/// [`bounded`] with a computed upper limit, printed as `limit`.
fn bounded_by(x: &Value, a: f64, b: f64, limit: &str, k: &str) -> Result<f64, AjianError> {
    x.as_f64()
        .filter(|x| (a..=b).contains(x))
        .ok_or_else(|| AjianError::Message(format!("{k} must be within {}..{limit}", fmt(a))))
}

/// `bounded(ev.get(name, default), ..)`.
fn param(
    ev: &Map<String, Value>,
    k: &str,
    default: f64,
    a: f64,
    b: f64,
) -> Result<f64, AjianError> {
    ev.get(k).map_or(Ok(default), |x| bounded(x, a, b, k))
}

/// The limits are Python literals: whole ones are written as ints.
fn fmt(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        crate::pyfloat::py_repr(v)
    }
}

fn schema(x: &Map<String, Value>, allowed: &str) -> Result<(), AjianError> {
    let unknown: Vec<String> = x
        .keys()
        .filter(|key| !allowed.split_whitespace().any(|a| a == key.as_str()))
        .map(|key| format!("'{key}'"))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(AjianError::Message(format!(
        "unknown fields {{{}}}",
        unknown.join(", ")
    )))
}

pub const PARAMS: [(&str, &str); 11] = [
    ("gesture", GESTURE_FIELDS),
    ("look", "yaw pitch roll"),
    ("nod", "amount cycles"),
    ("shake", "amount cycles"),
    ("bow", "amount"),
    ("shift", "side amount"),
    ("wave", "side cycles size yaw"),
    ("arm", "side lift spread bend twist wrist roll"),
    ("squat", "depth"),
    ("walk", "count stride side"),
    ("rotate", "joint xyz"),
];

/// `retarget.SIDES` (compose imports it).
pub const SIDES: [(&str, usize, usize, f64); 2] = [("left", 6, 69, -1.0), ("right", 32, 83, 1.0)];

fn aim(u: Vec3, v: Vec3) -> Result<Mat3, AjianError> {
    let (a, b) = (unit(u), unit(v));
    let [x, y, z] = cross(a, b);
    let q = [x, y, z, dot3(a, b) + 1.0];
    if q.iter().map(|c| c * c).sum::<f64>().sqrt() < 1e-6 {
        return Err(AjianError::Antiparallel);
    }
    Ok(scipy_rot::as_matrix(scipy_rot::from_quat(q)))
}

/// `retarget.knee` — world-space two-bone solve with a guess pole.
fn knee(h: &[Vec3], f: &[Vec3], guess: &[Vec3], a: f64, b: f64) -> Result<Vec<Vec3>, AjianError> {
    let n = h.len();
    let mut lmax = f64::NEG_INFINITY;
    let mut lmin = f64::INFINITY;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let v = [f[i][0] - h[i][0], f[i][1] - h[i][1], f[i][2] - h[i][2]];
        let l = norm(v);
        lmax = lmax.max(l);
        lmin = lmin.min(l);
    }
    if lmax > a + b + 0.0001 || lmin < (a - b).abs() {
        return Err(AjianError::Message("unreachable ankle".into()));
    }
    for i in 0..n {
        let v = [f[i][0] - h[i][0], f[i][1] - h[i][1], f[i][2] - h[i][2]];
        let l = norm(v).max(1e-6);
        let d = [v[0] / l, v[1] / l, v[2] / l];
        let dg = d[0] * guess[i][0] + d[1] * guess[i][1] + d[2] * guess[i][2];
        let u = [
            guess[i][0] - dg * d[0],
            guess[i][1] - dg * d[1],
            guess[i][2] - dg * d[2],
        ];
        if norm(u) < 1e-6 {
            return Err(AjianError::Message("missing knee direction".into()));
        }
        let dy = (a * a - b * b + l * l) / (2.0 * l);
        let uu = unit(u);
        let sq = (0.0f64.max(a * a - dy * dy)).sqrt();
        out.push([
            h[i][0] + dy * d[0] + sq * uu[0],
            h[i][1] + dy * d[1] + sq * uu[1],
            h[i][2] + dy * d[2] + sq * uu[2],
        ]);
    }
    Ok(out)
}

/// `retarget.periodic` — wrap-mode smoothing plus the duplicated head.
fn periodic(x: &[f64], width: f64) -> Vec<f64> {
    let mut smoothed = gaussian_filter1d_wrap(&x[..x.len() - 1], width);
    let head = smoothed[0];
    smoothed.push(head);
    smoothed
}

pub struct RigData {
    pub rest: [Vec3; 87],
    pub ids: Vec<usize>,
    pub parent: Vec<i32>,
    pub r: Vec<[f64; 4]>,
    pub neutral: Vec<f64>,
    pub sole: [[f64; 31]; 2],
}

/// An arm gesture, with its per-frame progress and blend weight.
struct ArmEvent<'a> {
    side: f64,
    kind: &'a str,
    event: &'a Map<String, Value>,
    seconds: f64,
    progress: Vec<f64>,
    weight: Vec<f64>,
}

/// `compose.compile_motion` — the full scene compiler; one 221-channel row per
/// frame. `defer_gestures` leaves `gesture` events to [`gesture_pose::overlay`].
pub fn compile_motion(
    spec: &Value,
    rig: &RigData,
    defer_gestures: bool,
    warnings: &mut Vec<String>,
) -> Result<Vec<Vec<f64>>, AjianError> {
    let obj = spec
        .as_object()
        .ok_or(AjianError::WrongType("a scene object"))?;
    schema(obj, "label events seconds")?;
    let duration = bounded(field(spec, "seconds")?, 1.2, 18.0, "seconds")?;
    let label = field(spec, "label")?
        .as_str()
        .ok_or(AjianError::Message("plain text label needed".into()))?;
    if label.is_empty() || label.chars().count() > 32 || label.contains(['<', '>', '&', '"']) {
        return Err(AjianError::Message("plain text label needed".into()));
    }
    let n = (60.0 * duration).round_ties_even() as usize + 1;
    let dt = duration / (n - 1) as f64;
    let mut t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    t[n - 1] = duration;
    let a_rest: Vec<Vec3> = rig.rest.to_vec();
    let parents = &rig.parent;
    let ids = &rig.ids;
    let mut q: Vec<Vec<f64>> = vec![rig.neutral.clone(); n];
    let bind: Vec<Mat3> = rig
        .r
        .iter()
        .map(|r| scipy_rot::as_matrix(scipy_rot::from_quat(*r)))
        .collect();
    let mut base: Vec<Mat3> = vec![[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; 87];
    for (num, &j) in ids.iter().enumerate() {
        let pj = parents[j] as usize;
        let ql = [
            q[0][3 + 4 * num],
            q[0][3 + 4 * num + 1],
            q[0][3 + 4 * num + 2],
            q[0][3 + 4 * num + 3],
        ];
        base[j] = mul_mat(
            &mul_mat(
                &mul_mat(&base[pj], &bind[pj]),
                &scipy_rot::as_matrix(scipy_rot::from_quat(ql)),
            ),
            &tr(&bind[j]),
        );
    }
    let mut identity_table: [Mat3; 87] = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; 87];
    for (j, m) in base.iter().enumerate() {
        identity_table[j] = *m;
    }
    let mut d: Vec<[Mat3; 87]> = vec![identity_table; n];
    let zero = vec![0.0f64; n];
    let breath: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * t[i] / duration).np_sin())
        .collect();
    let sway: Vec<f64> = (0..n)
        .map(|i| (4.0 * PI * t[i] / duration).np_sin())
        .collect();
    let mut yaw = zero.clone();
    let mut pitch = zero.clone();
    let mut roll = zero.clone();
    let mut nod = zero.clone();
    let mut bow = zero.clone();
    let mut shift = zero.clone();
    let mut depth = zero.clone();
    let mut gaze = zero.clone();
    let mut blink = zero.clone();
    let mut smile = zero.clone();
    let mut tilt = zero.clone();
    let mut arms: Vec<ArmEvent> = Vec::new();
    let mut custom: Vec<(usize, [f64; 3], Vec<f64>)> = Vec::new();
    let mut walk: Option<(f64, f64, usize, f64, f64)> = None;
    let events = match field(spec, "events")? {
        Value::Array(events) if !events.is_empty() => events,
        Value::Array(_) | Value::Null | Value::Bool(false) => {
            return Err(AjianError::Message("events required".into()))
        }
        Value::String(s) if s.is_empty() => {
            return Err(AjianError::Message("events required".into()))
        }
        Value::Object(m) if m.is_empty() => {
            return Err(AjianError::Message("events required".into()))
        }
        Value::Number(n) if n.as_f64() == Some(0.0) => {
            return Err(AjianError::Message("events required".into()))
        }
        _ => return Err(AjianError::WrongType("a list of events")),
    };
    // The clip length as the scene wrote it: `8` and `8.0` print differently.
    let duration_text = crate::jsonw::dumps(&spec["seconds"]);
    for ev in events {
        let eobj = ev
            .as_object()
            .ok_or(AjianError::WrongType("an event object"))?;
        let kind = field(ev, "kind")?
            .as_str()
            .ok_or(AjianError::WrongType("an event name"))?;
        let (_, params) = PARAMS
            .iter()
            .find(|(k, _)| *k == kind)
            .ok_or_else(|| AjianError::Message(format!("unsupported event {kind}")))?;
        schema(eobj, &format!("kind at duration {params}"))?;
        let at = {
            let last = duration - 0.1;
            bounded_by(
                field(ev, "at")?,
                0.01,
                last,
                &crate::pyfloat::py_repr(last),
                "at",
            )?
        };
        let min_dur = if kind == "blink" { 0.13 } else { 0.42 };
        let ev_dur = bounded_by(
            field(ev, "duration")?,
            min_dur,
            duration,
            &duration_text,
            "duration",
        )?;
        let end = at + ev_dur;
        if end > duration - 0.009 {
            return Err(AjianError::Message(
                "leave time before the last frame".into(),
            ));
        }
        let span_len = end - at;
        let mut w = vec![0.0f64; n];
        let mut u = vec![0.0f64; n];
        for i in 0..n {
            u[i] = ((t[i] - at) / span_len).clamp(0.0, 1.0);
            w[i] = step(t[i], at, at + 0.31 * span_len) - step(t[i], end - 0.31 * span_len, end);
        }
        match kind {
            // Placed after the arms, or left to the overlay.
            "gesture" => {}
            "look" => {
                let y = param(eobj, "yaw", 25.0, -68.0, 68.0)?;
                let p = param(eobj, "pitch", 0.0, -20.0, 40.0)?;
                let tip = param(eobj, "roll", 0.0, -15.0, 15.0)?;
                let lag = -0.14f64.min(at / span_len * 0.94);
                for i in 0..n {
                    let g1 = step(t[i], at + lag * span_len, at + (0.14 + lag) * span_len)
                        - step(t[i], end - (0.14 - lag) * span_len, end + lag * span_len);
                    let g2 = step(t[i], at, at + 0.36 * span_len)
                        - step(t[i], end - 0.36 * span_len, end);
                    gaze[i] -= y / 47.0 * (g1 - 0.82 * g2);
                    yaw[i] += y * g2;
                    pitch[i] += p * w[i];
                    roll[i] += tip * w[i];
                    let lag2 = 0.072f64.min((duration - end) / span_len * 0.91);
                    let g3 = step(t[i], at + lag2 * span_len, at + (0.38 + lag2) * span_len)
                        - step(t[i], end - (0.38 - lag2) * span_len, end + lag2 * span_len);
                    tilt[i] += 0.34 * y * g3;
                }
            }
            "nod" | "shake" => {
                let cycles = param(eobj, "cycles", 1.0, 1.0, 3.0)?;
                if cycles.fract() != 0.0 {
                    return Err(AjianError::Message(
                        "nod and shake need a whole cycle count".into(),
                    ));
                }
                if cycles / span_len > 2.4 {
                    return Err(AjianError::Message("head gesture too fast".into()));
                }
                let amount = param(
                    eobj,
                    "amount",
                    if kind == "nod" { 10.0 } else { 14.0 },
                    if kind == "nod" { 2.0 } else { 3.0 },
                    if kind == "nod" { 22.0 } else { 30.0 },
                )?;
                for i in 0..n {
                    if kind == "nod" {
                        nod[i] += amount * (PI * cycles * u[i]).np_sin().powi(2);
                    } else {
                        yaw[i] += amount
                            * (2.0 * PI * cycles * u[i]).np_sin()
                            * (step(t[i], at, at + 0.23 * span_len)
                                - step(t[i], end - 0.23 * span_len, end));
                    }
                }
            }
            "bow" => {
                let amount = param(eobj, "amount", 19.0, 3.0, 36.0)?;
                for i in 0..n {
                    bow[i] += amount
                        * (step(t[i], at, at + 0.42 * span_len)
                            - step(t[i], end - 0.42 * span_len, end));
                }
            }
            "shift" => {
                let s = side(field(ev, "side")?)?;
                let amount = param(eobj, "amount", 0.035, 0.0, 0.064)?;
                for i in 0..n {
                    shift[i] += s * amount * w[i];
                }
            }
            "squat" => {
                let dv = param(eobj, "depth", 0.29, 0.05, 0.40)?;
                for i in 0..n {
                    depth[i] += dv
                        * (step(t[i], at, at + 0.415 * span_len)
                            - step(t[i], end - 0.415 * span_len, end));
                }
            }
            "smile" => {
                let amount = param(eobj, "amount", 0.34, 0.0, 0.6)?;
                for i in 0..n {
                    smile[i] += amount * w[i];
                }
            }
            "blink" => {
                let g: Vec<f64> = (0..n)
                    .map(|i| {
                        step(t[i], at, at + 0.45 * span_len)
                            - step(t[i], end - 0.45 * span_len, end)
                    })
                    .collect();
                for i in 0..n {
                    blink[i] = blink[i].max(g[i]);
                }
            }
            "walk" => {
                if walk.is_some() {
                    return Err(AjianError::Message("one walking passage per clip".into()));
                }
                let count = param(eobj, "count", 2.0, 2.0, 14.0)?;
                if count.fract() != 0.0 || !(0.42..=0.92).contains(&(span_len / count)) {
                    return Err(AjianError::Message(
                        "walk step must last 0.42..0.92 seconds".into(),
                    ));
                }
                if at < 0.24 || duration - end < 0.28 {
                    return Err(AjianError::Message(
                        "leave 0.24 s before and 0.28 s after walking".into(),
                    ));
                }
                let stride = param(eobj, "stride", 0.39, 0.15, 0.54)?;
                let s = ev.get("side").map_or(Ok(1.0), side)?;
                walk = Some((at, span_len / count, count as usize, stride, s));
            }
            "wave" | "arm" => {
                if span_len < 0.86 {
                    return Err(AjianError::Message(
                        "allow at least 0.86 seconds for an arm gesture".into(),
                    ));
                }
                let s = side(field(ev, "side")?)?;
                let g: Vec<f64> = (0..n)
                    .map(|i| {
                        step(t[i], at, at + (0.4f64.min(0.55 / span_len)) * span_len)
                            - step(t[i], end - (0.4f64.min(0.55 / span_len)) * span_len, end)
                    })
                    .collect();
                arms.push(ArmEvent {
                    side: s,
                    kind,
                    event: eobj,
                    seconds: span_len,
                    progress: u.clone(),
                    weight: g,
                });
            }
            "rotate" => {
                let refused = || AjianError::Message("unsupported joint override".into());
                let (joint, xyz) = (field(ev, "joint")?, field(ev, "xyz")?);
                let xyz: Vec<f64> = match xyz {
                    Value::Array(v) => crate::input::vector(v)?,
                    scalar if scalar.is_null() => return Err(refused()),
                    scalar => vec![crate::input::float(scalar)?],
                };
                let joint = joint
                    .as_u64()
                    .map(|j| j as usize)
                    .filter(|j| matches!(j, 2..=9 | 32..=35))
                    .ok_or_else(refused)?;
                let xyz: [f64; 3] = xyz.try_into().map_err(|_| refused())?;
                if xyz.iter().any(|v| v.abs() > 65.0) {
                    return Err(refused());
                }
                custom.push((joint, xyz, w.clone()));
            }
            _ => unreachable!(),
        }
    }
    let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if peak(&depth) > 0.405 || peak(&yaw) > 78.0 {
        return Err(AjianError::Message(
            "overlapping motions exceed range".into(),
        ));
    }
    let mut feet: [Vec<[f64; 3]>; 2] = [vec![[0.0; 3]; n], vec![[0.0; 3]; n]];
    let mut gap: [Vec<f64>; 2] = [zero.clone(), zero.clone()];
    for (i, (_, _, _, s)) in SIDES.iter().enumerate() {
        for j in 0..n {
            feet[i][j] = [*s * 0.091, 0.0, -(*s) * 0.024];
        }
    }
    let mut travel = zero.clone();
    let mut load = zero.clone();
    let mut phase = zero.clone();
    let mut bob = zero.clone();
    let mut mvch = zero.clone();
    if let Some((at, dt, count, stride, lead)) = walk {
        let mut prev: [f64; 2] = [0.0, 0.0];
        for i in 0..count {
            let s = lead * (-1.0f64).powi(i as i32);
            let beg = at + i as f64 * dt;
            let stop = beg + 0.91 * dt;
            let dest = (usize::min(i + 1, count - 1)) as f64 * stride;
            let side_i = if s == -1.0 { 0usize } else { 1usize };
            for j in 0..n {
                let progress = step(t[j], beg, stop);
                let r = ((t[j] - beg) / (stop - beg)).clamp(0.0, 1.0);
                let pulse = (PI * r).np_sin().powi(2);
                feet[side_i][j][2] += (dest - prev[side_i]) * progress;
                feet[side_i][j][0] += s * 0.008 * pulse;
                gap[side_i][j] += (if 0 < i && i < count - 1 { 0.051 } else { 0.038 }) * pulse;
                load[j] -= s
                    * 0.046
                    * (step(t[j], beg - 0.24, beg + 0.30 * dt)
                        - step(t[j], stop - 0.22, stop + 0.12));
                phase[j] +=
                    s * (dest - (if i < 2 { 0.0 } else { (i - 1) as f64 * stride })) * progress;
                bob[j] += 0.016 * pulse;
            }
            prev[side_i] = dest;
        }
        let avg: Vec<f64> = (0..n)
            .map(|j| (feet[1][j][2] + feet[0][j][2]) * 0.5)
            .collect();
        let mut tr = gaussian_filter1d_nearest(&avg, dt * 15.0);
        let t0 = tr[0];
        for v in tr.iter_mut() {
            *v -= t0;
        }
        let scale = ((count - 1) as f64 * stride) / tr[n - 1];
        for v in tr.iter_mut() {
            *v *= scale;
        }
        travel = tr;
        let mut ph = gaussian_filter1d_reflect(&phase, 0.094 * 60.0);
        for v in ph.iter_mut() {
            *v /= stride;
        }
        phase = ph;
        for j in 0..n {
            mvch[j] = step(t[j], at - 0.22, at + 0.32)
                - step(
                    t[j],
                    at + dt * count as f64 - 0.31,
                    at + dt * count as f64 + 0.24,
                );
            load[j] *= step(t[j], 0.0, 0.15) - step(t[j], duration - 0.13, duration);
            phase[j] *= mvch[j];
        }
    }
    let mut root = vec![[0.0f64; 3]; n];
    for j in 0..n {
        root[j] = [
            0.001 + 0.003 * sway[j] + shift[j] + load[j],
            0.904 + 0.0016 * breath[j] - 0.021 * mvch[j] + bob[j] - depth[j] - 0.00033 * bow[j],
            travel[j] - 0.011 - 0.0026 * bow[j] - 0.27 * depth[j],
        ];
    }
    for j in 0..n {
        d[j][1] = orient(
            1.5 + 0.23 * breath[j] + depth[j] * 43.0 + 0.32 * bow[j],
            0.2 + 0.18 * tilt[j] - 5.0 * phase[j],
            -36.0 * load[j] - 23.0 * shift[j],
        );
        d[j][3] = orient(
            2.15 + 0.42 * breath[j] + 3.6 * mvch[j] + depth[j] * 72.0 + bow[j] + 0.09 * nod[j],
            0.32 + tilt[j] + 6.0 * phase[j],
            roll[j] * 0.29 + 18.0 * shift[j] + 22.0 * load[j],
        );
        d[j][2] = mix(&[d[j][1]], &[d[j][3]], &[0.54])[0];
        d[j][5] = orient(
            1.2 + pitch[j] + nod[j] + 0.72 * bow[j] + depth[j] * 22.0 + 0.31 * breath[j],
            0.43 + yaw[j] + 1.4 * phase[j],
            roll[j] + 0.42 * sway[j],
        );
        d[j][4] = mix(&[d[j][3]], &[d[j][5]], &[0.48])[0];
    }
    // Keep ankle targets world-space; smooth the hip ceiling before knees.
    let mut limit = vec![0.0f64; n];
    for j in 0..n {
        limit[j] = root[j][1];
    }
    struct LegPlan {
        l: usize,
        s: f64,
        big_h: Vec<[f64; 3]>,
        big_f: Vec<[f64; 3]>,
        aa: f64,
        bb: f64,
    }
    let mut legs: Vec<LegPlan> = Vec::new();
    for (i, (_, _, l, s)) in SIDES.iter().enumerate() {
        let f_j = l + 2;
        let mut big_f = feet[i].clone();
        for j in 0..n {
            big_f[j][1] = rig.sole[i][30] + gap[i][j];
        }
        // H = D[:, 1] @ (a[l] - a[1])
        let off = [
            a_rest[*l][0] - a_rest[1][0],
            a_rest[*l][1] - a_rest[1][1],
            a_rest[*l][2] - a_rest[1][2],
        ];
        let big_h: Vec<[f64; 3]> = (0..n).map(|j| mat_vec(&d[j][1], off)).collect();
        let aa = norm([
            a_rest[l + 1][0] - a_rest[*l][0],
            a_rest[l + 1][1] - a_rest[*l][1],
            a_rest[l + 1][2] - a_rest[*l][2],
        ]);
        let bb = norm([
            a_rest[f_j][0] - a_rest[l + 1][0],
            a_rest[f_j][1] - a_rest[l + 1][1],
            a_rest[f_j][2] - a_rest[l + 1][2],
        ]);
        for j in 0..n {
            let xz0 = root[j][0] + big_h[j][0] - big_f[j][0];
            let xz2 = root[j][2] + big_h[j][2] - big_f[j][2];
            let cap = big_f[j][1]
                + ((aa + bb - 0.0014).powi(2) - (xz0 * xz0 + xz2 * xz2))
                    .max(0.0)
                    .sqrt()
                - big_h[j][1];
            limit[j] = limit[j].min(cap);
        }
        legs.push(LegPlan {
            l: *l,
            s: *s,
            big_h,
            big_f,
            aa,
            bb,
        });
    }
    for _ in 0..3 {
        let p = periodic(&limit, 1.45);
        for j in 0..n {
            limit[j] = limit[j].min(p[j]);
        }
    }
    for j in 0..n {
        root[j][1] = limit[j];
    }
    for leg in &legs {
        let big_x: Vec<[f64; 3]> = (0..n)
            .map(|j| {
                [
                    root[j][0] + leg.big_h[j][0],
                    root[j][1] + leg.big_h[j][1],
                    root[j][2] + leg.big_h[j][2],
                ]
            })
            .collect();
        let pole: Vec<[f64; 3]> = (0..n)
            .map(|j| [leg.s * (0.145 + depth[j] * 0.41), 0.05, 1.0])
            .collect();
        let kk = knee(&big_x, &leg.big_f, &pole, leg.aa, leg.bb)?;
        let l = leg.l;
        for j in 0..n {
            for (jj, seg) in [
                (
                    l,
                    [
                        kk[j][0] - big_x[j][0],
                        kk[j][1] - big_x[j][1],
                        kk[j][2] - big_x[j][2],
                    ],
                ),
                (
                    l + 1,
                    [
                        leg.big_f[j][0] - kk[j][0],
                        leg.big_f[j][1] - kk[j][1],
                        leg.big_f[j][2] - kk[j][2],
                    ],
                ),
            ] {
                let a0 = [
                    a_rest[jj + 1][0] - a_rest[jj][0],
                    a_rest[jj + 1][1] - a_rest[jj][1],
                    a_rest[jj + 1][2] - a_rest[jj][2],
                ];
                let rotated = mat_vec(&base[jj], a0);
                let aim_m = aim(rotated, seg)?;
                d[j][jj] = mul_mat(&aim_m, &base[jj]);
            }
        }
    }
    // arms channels
    for (_, k, _, s) in &SIDES {
        let j = k + 1;
        for jj in 0..n {
            d[jj][*k] = mul_mat(
                &d[jj][3],
                &spin_axis(2, s * (0.4 * breath[jj] + depth[jj] * 6.0)),
            );
            let lift = s * phase[jj] * 15.0 - 99.0 * depth[jj] - 0.25 * bow[jj];
            let a0 = orient(
                lift,
                -0.12 * tilt[jj],
                s * (0.7 * breath[jj] + depth[jj] * 11.0),
            );
            let a1 = orient(
                lift - 2.0 * mvch[jj] - 64.0 * depth[jj],
                -0.18 * tilt[jj],
                s * (0.82 * sway[jj] + depth[jj] * 4.0),
            );
            d[jj][j] = mul_mat(&a0, &base[j]);
            d[jj][j + 1] = mul_mat(&a1, &base[j + 1]);
            d[jj][j + 2] = mul_mat(&a1, &base[j + 2]);
            q[jj][214 + ((*s > 0.0) as usize)] = 0.071 + 0.018 * sway[jj];
        }
    }
    for ArmEvent {
        side: s,
        kind,
        event: e,
        seconds: span_len,
        progress: u,
        weight: w,
    } in &arms
    {
        let j = if *s < 0.0 { 7usize } else { 33usize };
        if *kind == "wave" {
            let size = param(e, "size", 0.64, 0.1, 1.0)?;
            let cycles = param(e, "cycles", 1.45, 0.25, 5.0)?;
            if cycles / span_len > 1.8 {
                return Err(AjianError::Message("wave too fast".into()));
            }
            let face = param(e, "yaw", 0.0, -60.0, 60.0)?;
            for jj in 0..n {
                let yv = (u[jj] - 0.18) / 0.64;
                let v = (2.0 * PI * cycles * yv).np_sin() * w[jj];
                let v2 = (2.0 * PI * (cycles * yv - 0.067)).np_sin() * w[jj];
                let lift = 22.0 + 39.0 * size + 1.55 * v;
                let z = 5.0 + 7.0 * (1.0 - size);
                let up = [
                    s * (lift * RAD).np_sin(),
                    -(lift * RAD).np_cos() * (z * RAD).np_cos(),
                    (lift * RAD).np_cos() * (z * RAD).np_sin(),
                ];
                let mut aa = orient(4.0 - 18.0 * size, 0.13 * face - s * 15.0, s * (lift - 24.5));
                let spun = spin_axis(1, 0.13 * face);
                let up2 = mat_vec(&spun, up);
                let a0 = [
                    a_rest[j + 1][0] - a_rest[j][0],
                    a_rest[j + 1][1] - a_rest[j][1],
                    a_rest[j + 1][2] - a_rest[j][2],
                ];
                let rotated = mat_vec(&aa, a0);
                let aim_m = aim(rotated, up2)?;
                aa = mul_mat(&aim_m, &aa);
                let beta = 109.0 + 45.67 * size + 1.56 * v2;
                let sw_v = 3.0 - 9.0 * size + (5.8 + 4.6 * size) * v;
                let pointing = |b: f64, e2: f64| -> [f64; 3] {
                    let spun = spin_axis(1, 0.31 * face);
                    mat_vec(
                        &spun,
                        [
                            s * (e2 * RAD).np_sin(),
                            -(e2 * RAD).np_cos() * (b * RAD).np_cos(),
                            (e2 * RAD).np_cos() * (b * RAD).np_sin(),
                        ],
                    )
                };
                let fore = pointing(beta, sw_v);
                let palm = pointing(beta + 10.0 + 4.5 * size, sw_v + 6.2 * v2 - 2.6);
                let spun2 = spin_axis(1, face * 0.77);
                let idx0 = mat_vec(&spun2, [0.0 - s, -0.136 + 0.043 * v2, 0.013]);
                let dp = dot3(idx0, palm);
                let index = unit(std::array::from_fn(|c| idx0[c] - dp * palm[c]));
                // rest matrix (the wave hand's constant twist frame)
                let rest_m: Mat3 = [
                    [s * 0.79697418, s * 0.03043705, s * 0.60324615],
                    [0.59409165, 0.14077789, -0.79198289],
                    [-0.10902934, 0.98957318, 0.0941139],
                ];
                let side_axis = cross(index, palm);
                let frame: Mat3 = std::array::from_fn(|r| [s * side_axis[r], index[r], palm[r]]);
                let hand = mul_mat_bt(&frame, &rest_m);
                let mut ff = orient(-beta, 0.31 * face - s * 11.0, -s * (37.8 - sw_v));
                let a0 = [
                    a_rest[j + 2][0] - a_rest[j + 1][0],
                    a_rest[j + 2][1] - a_rest[j + 1][1],
                    a_rest[j + 2][2] - a_rest[j + 1][2],
                ];
                let rot1 = mat_vec(&ff, a0);
                let aim1 = aim(rot1, fore)?;
                let f1 = mul_mat(&aim1, &ff);
                let rot2 = mat_vec(&hand, a0);
                let aim2 = aim(rot2, fore)?;
                let f2 = mul_mat(&aim2, &hand);
                let mixed = mix(&[f1], &[f2], &[0.39])[0];
                ff = mixed;
                q[jj][214 + ((*s > 0.0) as usize)] = 12.0 + 0.9 * (0.035 + 0.83 * w[jj]);
                let collar = orient(0.0, -s * 6.0 * w[jj], s * 3.0 * w[jj]);
                d[jj][j - 1] = mul_mat(&d[jj][j - 1], &collar);
                let rel = mul_mat(&tr(&d[jj][j + 1]), &d[jj][j + 2]);
                let dm = mix(&[d[jj][j]], &[aa], &[w[jj]])[0];
                d[jj][j] = dm;
                let df = mix(&[d[jj][j + 1]], &[ff], &[w[jj]])[0];
                d[jj][j + 1] = df;
                let rel_mix = mix(&[rel], &[mul_mat(&tr(&ff), &hand)], &[w[jj] * w[jj]])[0];
                d[jj][j + 2] = mul_mat(&d[jj][j + 1], &rel_mix);
            }
        } else {
            // arm branch
            let lift = param(e, "lift", 25.0, -30.0, 115.0)?;
            let spread = param(e, "spread", 10.0, -10.0, 70.0)?;
            let bend = param(e, "bend", 18.0, -5.0, 95.0)?;
            let twist = param(e, "twist", 0.0, -52.0, 52.0)?;
            let wrist = param(e, "wrist", 0.0, -30.0, 30.0)?;
            let roll2 = param(e, "roll", 0.0, -30.0, 30.0)?;
            for jj in 0..n {
                let aa = orient(-lift * w[jj], 0.0, s * spread * w[jj]);
                let bb = mul_mat(&aa, &orient(-bend * w[jj], -s * twist * w[jj], 0.0));
                let hh = mul_mat(&bb, &orient(-wrist * w[jj], 0.0, s * roll2 * w[jj]));
                d[jj][j] = mul_mat(&aa, &d[jj][j]);
                d[jj][j + 1] = mul_mat(&bb, &d[jj][j + 1]);
                d[jj][j + 2] = mul_mat(&hh, &d[jj][j + 2]);
            }
        }
    }
    // The digits still hold their neutral frames. Move them to the final palm
    // once, before rotate events, which move the entire descendant tree.
    for hand in [9, 35] {
        for pose in &mut d {
            carry_digits(pose, hand, &base[hand]);
        }
    }
    if !defer_gestures && events.iter().any(|ev| ev["kind"] == "gesture") {
        gesture_pose::apply(events, &t, &mut d, warnings)?;
    }
    for (joint, v, w) in &custom {
        // A null angle is a NaN, which stops at the first matrix to be squared up.
        if v.iter().any(|v| v.is_nan()) {
            return Err(AjianError::SvdDiverged);
        }
        let qq: Vec<Mat3> = w
            .iter()
            .map(|w| orient(w * v[0], w * v[1], w * v[2]))
            .collect();
        for &k in ids {
            let mut p = k;
            while p > 0 && p != *joint {
                p = parents[p] as usize;
            }
            if p == *joint {
                for jj in 0..n {
                    d[jj][k] = mul_mat(&qq[jj], &d[jj][k]);
                }
            }
        }
    }
    for j in 0..n {
        q[j][0] = root[j][0];
        q[j][1] = root[j][1];
        q[j][2] = root[j][2];
        let expr = [
            blink[j],
            blink[j] * 0.995,
            0.105 + 0.08 * gaze[j].abs(),
            gaze[j].clamp(-0.73, 0.73),
            (0.075 + pitch[j] * 0.014).clamp(-0.18, 0.72),
            0.065,
            0.315 + smile[j] + 0.012 * breath[j],
        ];
        for (c, v) in expr.iter().enumerate() {
            q[j][207 + c] = *v;
        }
    }
    let mut p: Vec<[Vec3; 87]> = vec![[[0.0; 3]; 87]; n];
    // Every exported joint hangs off another exported joint (or node 0), so the
    // 36 unused rows of the table never feed a pose.
    for &j in ids {
        let i = parents[j] as usize;
        let off: Vec3 = std::array::from_fn(|c| a_rest[j][c] - a_rest[i][c]);
        for jj in 0..n {
            p[jj][j] = if j == 1 {
                root[jj]
            } else {
                let o = mat_vec(&d[jj][i], off);
                std::array::from_fn(|c| p[jj][i][c] + o[c])
            };
        }
    }
    // local bind-space quats per exported id
    for (num, &j) in ids.iter().enumerate() {
        let i = parents[j] as usize;
        for jj in 0..n {
            let bi_t = tr(&bind[i]);
            let di_t = tr(&d[jj][i]);
            let local = mul_mat(&mul_mat(&mul_mat(&bi_t, &di_t), &d[jj][j]), &bind[j]);
            let mut x = scipy_rot::from_matrix(local);
            // sign continuity (cumprod)
            if jj > 0 {
                let prev = [
                    q[jj - 1][3 + 4 * num],
                    q[jj - 1][3 + 4 * num + 1],
                    q[jj - 1][3 + 4 * num + 2],
                    q[jj - 1][3 + 4 * num + 3],
                ];
                let dot = x[0] * prev[0] + x[1] * prev[1] + x[2] * prev[2] + x[3] * prev[3];
                if dot < 0.0 {
                    for c in 0..4 {
                        x[c] = -x[c];
                    }
                }
            }
            for c in 0..4 {
                q[jj][3 + 4 * num + c] = x[c];
            }
        }
    }
    for row in q.iter() {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(AjianError::NonFinite);
        }
    }
    // seam check
    let mut seam = 0.0f64;
    for &k in ids {
        let mut dd: Vec3 = std::array::from_fn(|c| p[n - 1][k][c] - p[0][k][c]);
        dd[2] -= travel[n - 1];
        seam = seam.max(norm(dd));
    }
    if seam > 0.00003 {
        return Err(AjianError::Seam);
    }
    // joint speed check
    for jj in 1..n {
        for c in 0..51 {
            let dot: f64 = (0..4)
                .map(|k| q[jj - 1][3 + 4 * c + k] * q[jj][3 + 4 * c + k])
                .sum();
            if dot < (15.0 * RAD).np_cos() {
                return Err(AjianError::TooFast);
            }
        }
    }
    Ok(q)
}

/// `any(ev['kind'] == kind for ev in scene['events'])`, on an unchecked scene.
pub fn has_event(scene: &Value, kind: &str) -> Result<bool, AjianError> {
    let items = match field(scene, "events")? {
        Value::Array(items) => items,
        Value::String(s) if s.is_empty() => return Ok(false),
        Value::Object(map) if map.is_empty() => return Ok(false),
        _ => return Err(AjianError::WrongType("a list of events")),
    };
    for ev in items {
        if field(ev, "kind")? == kind {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `motion.render_scene` — a finished clip from a scene. Walking scenes keep
/// their own controller; gestures go on after the body reconstruction.
pub fn render_scene(
    scene: &Value,
    keys: usize,
    warnings: &mut Vec<String>,
) -> Result<Value, AjianError> {
    if has_event(scene, "walk")? {
        let mut track = author(scene, false, warnings)?;
        track["controller"] = json!("walking-scene");
        return Ok(track);
    }
    let gestures = has_event(scene, "gesture")?;
    let body = rebuild(&author(scene, gestures, warnings)?, keys, 60.0)?;
    match scene["events"].as_array() {
        Some(events) if gestures => gesture_pose::overlay(body, events, warnings),
        _ => Ok(body),
    }
}

/// `compose.author` — scene -> neutral-rig track.
pub fn author(
    scene: &Value,
    defer_gestures: bool,
    warnings: &mut Vec<String>,
) -> Result<Value, AjianError> {
    let rig = assets::rig();
    let mut x = universal(1.0, 7, 30.0);
    x.spine(
        SV::S(0.0),
        SV::S(0.9),
        SV::S(0.0),
        (SV::S(0.0), SV::S(0.0), SV::S(0.0)),
        (SV::S(0.0), SV::S(0.0), SV::S(0.0)),
        (SV::S(0.0), SV::S(0.0), SV::S(0.0)),
        (SV::S(0.0), SV::S(0.0), SV::S(0.0)),
        None,
    );
    x.planted(0.18, 0.0, 10.0);
    for s in [-1.0f64, 1.0] {
        x.free(
            s,
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.0),
            SV::S(0.32),
            SV::S(1.0),
        );
    }
    let (_, rot) = x.finish();
    let mut neutral = vec![0.0f64, 0.9, 0.0];
    for c in 0..51 {
        for k in 0..4 {
            neutral.push(rot[0][c][k]);
        }
    }
    neutral.extend(vec![0.0; 14]);
    let rig_data = RigData {
        rest: rig.t,
        ids: rig.ids.to_vec(),
        parent: rig.par.to_vec(),
        r: vec![[0.0, 0.0, 0.0, 1.0]; rig.par.len()],
        neutral,
        sole: [[0.075; 31]; 2],
    };
    let out = compile_motion(scene, &rig_data, defer_gestures, warnings)?;
    let poses: Vec<Vec<f64>> = out.iter().map(|row| row[..207].to_vec()).collect();
    Ok(json!({
        "duration": scene["seconds"],
        "poses": rows(&poses),
    }))
}
