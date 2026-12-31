//! `movement/format.py` + `motion.py` — clip I/O, resampling with
//! quaternion sign continuation, `rig_info`, gait dispatch, the sparse
//! fitter, and the `rebuild` pipeline (fit card -> network -> bake).

use crate::assets;
use crate::dense::{self, settings};
use crate::gait::{coordinated_run, locomotion, sprint};
use crate::input;
use crate::linalg::np_round;
use crate::rebuild::Rebuild63;
use serde_json::{json, Value};

#[derive(thiserror::Error, Debug)]
pub enum AjianError {
    #[error("Expected two or more finite 207-value rows")]
    ResampleShape,
    #[error("Check quaternion norms")]
    QuaternionNorms,
    #[error("Duration must be 0.1 to 30 seconds")]
    DurationRange,
    #[error("Use 3-21 grid indices from 0 through 40, including both endpoints and at least two ticks apart")]
    BadGrid,
    #[error("Choose 7, 13 or 21")]
    KeyCount,
    #[error("moving support needs another constraint")]
    MovingSupport,
    #[error("Speed, duration and turn apply to gait examples. For a route, edit the JSON.")]
    SpeedOnNonGait,
    #[error("Seed applies only to gait examples and routes")]
    SeedOnNonGait,
    #[error("Key count applies only to planted-foot reconstructions")]
    KeysOnNonPoses,
    #[error("The explicit input grid already specifies the key count")]
    GridHasKeys,
    #[error("A walking scene runs on its own controller")]
    WalkSceneKeys,
    #[error("Run speed must be 1.92 to 4.05 m/s")]
    RunSpeed,
    #[error("Walk speed must be 0.85 to 1.48 m/s")]
    WalkSpeed,
    #[error("Seconds must be in [1.5, 9]")]
    SecondsRange,
    #[error("Sprint uses a built-in acceleration curve")]
    SprintNoSpeed,
    #[error("Select a new output file ending in .json or .bvh")]
    OutSuffix,
    #[error("Choose an unused output path")]
    OutExists,
    #[error("Found zero norm quaternions in `quat`.")]
    ZeroQuaternion,
    #[error("Non-positive determinant (left-handed or null coordinate frame) in rotation matrix")]
    NullFrame,
    #[error("{0}")]
    Json(String),
    #[error("'{0}'")]
    MissingKey(&'static str),
    #[error("expected {0}")]
    WrongType(&'static str),
    #[error("ambiguous antiparallel segment")]
    Antiparallel,
    /// A bare upstream `assert`: the pose range is outside what the fit resolves.
    #[error("")]
    Assertion,
    #[error("non-finite channel")]
    NonFinite,
    #[error("leave more rest time at start or end")]
    Seam,
    #[error("joint turns too quickly, lengthen affected event")]
    TooFast,
    /// Upstream's `ArithmeticError`, which its CLI does not catch.
    #[error("{0}")]
    Arithmetic(&'static str),
    /// C `pow` out of range, as CPython reports it.
    #[error("(34, 'Result too large')")]
    PowOverflow,
    #[error("SVD did not converge")]
    SvdDiverged,
    #[error("float division by zero")]
    ZeroDivision,
    #[error("{0}")]
    Message(String),
}

impl AjianError {
    /// The last line of the traceback upstream dies with.
    pub fn uncaught_line(&self) -> String {
        let class = match self {
            AjianError::Assertion => return "AssertionError".into(),
            AjianError::Json(_) => "json.decoder.JSONDecodeError",
            AjianError::MissingKey(_) => "KeyError",
            AjianError::WrongType(_) => "TypeError",
            AjianError::Arithmetic(_) => "ArithmeticError",
            AjianError::PowOverflow => "OverflowError",
            AjianError::SvdDiverged => "numpy.linalg.LinAlgError",
            AjianError::ZeroDivision => "ZeroDivisionError",
            _ => "ValueError",
        };
        format!("{class}: {self}")
    }

    /// Whether upstream raises this as a `ValueError` or a subclass of it.
    pub fn is_value_error(&self) -> bool {
        !matches!(
            self,
            AjianError::Assertion
                | AjianError::MissingKey(_)
                | AjianError::WrongType(_)
                | AjianError::PowOverflow
                | AjianError::ZeroDivision
        )
    }
}

pub const DEFAULT_KEYS: usize = 21;
pub const KEY_COUNTS: [usize; 3] = [7, 13, 21];

pub fn read_bytes(data: &[u8]) -> Result<Value, AjianError> {
    serde_json::from_slice(data).map_err(|e| AjianError::Json(e.to_string()))
}

pub fn dump_string(v: &Value) -> String {
    crate::jsonw::dumps(v) + "\n"
}

pub fn rows(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|r| r.iter().map(|v| np_round(*v, 6)).collect())
        .collect()
}

pub fn rig_info() -> Value {
    let sk = dense::skeleton();
    let rig = assets::rig();
    let names: Vec<String> = rig
        .ids
        .iter()
        .map(|&i| rig.names[rig.ids.iter().position(|&x| x == i).unwrap()].clone())
        .collect();
    let mut obj = sk.as_object().cloned().unwrap();
    obj.insert(
        "names".into(),
        Value::Array(names.into_iter().map(Value::String).collect()),
    );
    Value::Object(obj)
}

/// `np.linspace(0, 1, n)`: `i * step`, with the endpoint pinned.
pub fn unit_linspace(n: usize) -> Vec<f64> {
    let step = 1.0 / (n - 1) as f64;
    let mut g: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
    g[n - 1] = 1.0;
    g
}

pub fn resample(x: &[Vec<f64>], grid: &[f64]) -> Result<Vec<Vec<f64>>, AjianError> {
    let len = x.len();
    if len < 2
        || x.iter()
            .any(|row| row.len() != 207 || row.iter().any(|v| !v.is_finite()))
    {
        return Err(AjianError::ResampleShape);
    }
    for row in x {
        for c in 0..51 {
            let q = &row[3 + 4 * c..3 + 4 * c + 4];
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if (n - 1.0).abs() > 0.005 {
                return Err(AjianError::QuaternionNorms);
            }
        }
    }
    let src = x;
    let mut x = src.to_vec();
    {
        let mut sign = vec![1.0f64; 51];
        for f in 1..len {
            for c in 0..51 {
                // The dots read the ORIGINAL rows (numpy evaluates the whole
                // sign product before the in-place multiply).
                let dot: f64 = (0..4)
                    .map(|k| src[f - 1][3 + 4 * c + k] * src[f][3 + 4 * c + k])
                    .sum();
                if dot < 0.0 {
                    sign[c] = -sign[c];
                }
                for k in 0..4 {
                    x[f][3 + 4 * c + k] *= sign[c];
                }
            }
        }
    }
    let mut out = Vec::with_capacity(grid.len());
    for g in grid {
        let t = g * (len - 1) as f64;
        let a = (t as i64).clamp(0, len as i64 - 2) as usize;
        let frac = t - a as f64;
        let mut row = vec![0.0f64; 207];
        for (c, slot) in row.iter_mut().enumerate() {
            *slot = x[a][c] + frac * (x[a + 1][c] - x[a][c]);
        }
        for c in 0..51 {
            let off = 3 + 4 * c;
            let n = (row[off] * row[off]
                + row[off + 1] * row[off + 1]
                + row[off + 2] * row[off + 2]
                + row[off + 3] * row[off + 3])
                .sqrt();
            for k in 0..4 {
                row[off + k] /= n;
            }
        }
        out.push(row);
    }
    Ok(out)
}

pub fn valid_time(t: f64) -> Result<f64, AjianError> {
    if !(0.1..=30.0).contains(&t) {
        return Err(AjianError::DurationRange);
    }
    Ok(t)
}

fn flat_q(q: &[Vec<f64>]) -> Vec<Vec<f64>> {
    q.iter()
        .map(|r| {
            (0..51)
                .flat_map(|c| {
                    [
                        r[3 + 4 * c],
                        r[3 + 4 * c + 1],
                        r[3 + 4 * c + 2],
                        r[3 + 4 * c + 3],
                    ]
                })
                .collect()
        })
        .collect()
}

pub fn fit_sparse(track: &Value, count: usize) -> Result<Value, AjianError> {
    let t = valid_time(input::float(input::field(track, "duration")?)?)?;
    let rig = assets::rig();
    let (grid, q): (Vec<usize>, Vec<Vec<f64>>) = if let Some(grid) = input::grid(track)? {
        let q = resample(
            &input::poses(input::field(track, "poses")?)?,
            &unit_linspace(grid.len()),
        )?;
        (grid, q)
    } else {
        if !KEY_COUNTS.contains(&count) {
            return Err(AjianError::KeyCount);
        }
        let g41 = unit_linspace(41);
        let x = resample(&input::poses(input::field(track, "poses")?)?, &g41)?;
        let poses3: Vec<[f64; 3]> = x.iter().map(|r| [r[0], r[1], r[2]]).collect();
        let qpk: Vec<Vec<[f64; 4]>> = flat_q(&x)
            .iter()
            .map(|row| {
                (0..51)
                    .map(|c| [row[4 * c], row[4 * c + 1], row[4 * c + 2], row[4 * c + 3]])
                    .collect()
            })
            .collect();
        let y = crate::sparse::normalised(rig, &poses3, &qpk);
        // Upstream keeps the middle rhythm lane of the dynamic program.
        let [_, picked, _] = crate::sparse::optimize(&y, count);
        let q: Vec<Vec<f64>> = picked.iter().map(|&g| x[g].clone()).collect();
        (picked, q)
    };
    let poses3: Vec<[f64; 3]> = q.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let qf = flat_q(&q);
    crate::sparse::comp(&grid, &poses3, &qf, t)
}

/// `format.gait` — locomotion on the neutral skeleton, without an example clip.
pub fn gait(
    kind: &str,
    speed: Option<f64>,
    seconds: Option<f64>,
    turn: Option<f64>,
    seed: Option<i128>,
) -> Result<Value, AjianError> {
    crate::stride::generate(
        kind,
        speed,
        seconds,
        turn.unwrap_or(0.0),
        seed.unwrap_or(244),
    )
}

/// The gait dispatch of 6.3.1 and earlier. Upstream keeps the three generators
/// behind it (`movement/{coordinated_run,locomotion,sprint}.py`) but its CLI
/// no longer reaches them. The track carries no `controller`.
pub fn legacy_gait(
    kind: &str,
    speed: Option<f64>,
    seconds: Option<f64>,
) -> Result<Value, AjianError> {
    if !["run", "walk", "sprint"].contains(&kind) {
        return Err(AjianError::Message(kind.to_string()));
    }
    let s = seconds.unwrap_or(if kind == "sprint" { 5.4 } else { 4.0 });
    if !(1.5..=9.0).contains(&s) {
        return Err(AjianError::SecondsRange);
    }
    let actor = match kind {
        "run" => {
            let v = speed.unwrap_or(3.42);
            if !(1.92..=4.05).contains(&v) {
                return Err(AjianError::RunSpeed);
            }
            coordinated_run::generate(v, s)
        }
        "walk" => {
            let v = speed.unwrap_or(1.18);
            if !(0.85..=1.48).contains(&v) {
                return Err(AjianError::WalkSpeed);
            }
            locomotion::generate(v, s, 342, 0.72, 120.0)
        }
        _ => {
            if speed.is_some() {
                return Err(AjianError::SprintNoSpeed);
            }
            sprint::race(120.0, s)
        }
    };
    let (root, q) = actor.finish();
    let n_frames = (s * 60.0).round_ties_even() as usize + 1;
    let g = unit_linspace(n_frames);
    let combined: Vec<Vec<f64>> = (0..root.len())
        .map(|f| {
            let mut row = vec![root[f][0], root[f][1], root[f][2]];
            for c in 0..51 {
                row.extend(q[f][c]);
            }
            row
        })
        .collect();
    let poses = resample(&combined, &g)?;
    Ok(json!({
        "duration": s,
        "poses": rows(&poses),
    }))
}

pub fn rebuild(track: &Value, keys: usize, fps: f64) -> Result<Value, AjianError> {
    let card = fit_sparse(track, keys)?;
    let model = assets::model();
    let engine = Rebuild63::create(&card, model);
    // JS Math.round: half up.
    let n = (fps * engine.duration + 0.5).floor() as usize + 1;
    let data = engine.bake(n);
    let poses: Vec<Vec<f64>> = data
        .iter()
        // JSON.stringify(-0) is "0": the reference pipe drops the sign.
        .map(|row| row.iter().map(|v| *v as f64 + 0.0).collect())
        .collect();
    let mut result = serde_json::Map::new();
    result.insert("duration".into(), json!(card["duration"].as_f64().unwrap()));
    result.insert("poses".into(), json!(rows(&poses)));
    result.insert("controller".into(), json!("6.3"));
    result.insert("inputTicks".into(), card["grid"].clone());
    if let Some(props) = track.get("props") {
        result.insert("props".into(), props.clone());
    }
    Ok(Value::Object(result))
}

/// fit_dense — the library-only dense card (SVD signs are not pinned).
pub fn fit_dense(track: &Value) -> Result<Value, AjianError> {
    let sec = valid_time(input::float(input::field(track, "duration")?)?)?;
    let poses = input::poses(input::field(track, "poses")?)?;
    let frames = ((sec * 10.0).round_ties_even() as usize + 1).max(4);
    let grid = unit_linspace(frames);
    let data = resample(&poses, &grid)?;
    let poses3: Vec<[f64; 3]> = data.iter().map(|r| [r[0], r[1], r[2]]).collect();
    let qpk: Vec<Vec<[f64; 4]>> = flat_q(&data)
        .iter()
        .map(|row| {
            (0..51)
                .map(|c| [row[4 * c], row[4 * c + 1], row[4 * c + 2], row[4 * c + 3]])
                .collect()
        })
        .collect();
    let signals = dense::Signals::new(&poses3, &qpk).build()?;
    dense::estimate(&signals, sec, settings("main"))
}
