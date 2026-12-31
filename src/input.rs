//! Typed reads of untrusted JSON (scenes, tracks) with upstream's refusals.
//!
//! Deliberate `ValueError`s and missing keys keep upstream's text. A value of
//! the wrong JSON type, which upstream meets as whatever `TypeError` numpy or
//! CPython raises first, is refused with our own wording. Nothing here panics.

use crate::format::AjianError;
use serde_json::Value;

/// `obj[key]`.
pub fn field<'a>(obj: &'a Value, key: &'static str) -> Result<&'a Value, AjianError> {
    match obj {
        Value::Object(map) => map.get(key).ok_or(AjianError::MissingKey(key)),
        _ => Err(AjianError::WrongType("an object")),
    }
}

/// `float(x)`: numbers, booleans and numeric strings.
pub fn float(v: &Value) -> Result<f64, AjianError> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(AjianError::WrongType("a number")),
        Value::Bool(b) => Ok(f64::from(*b)),
        Value::String(s) => s
            .trim()
            .parse()
            .map_err(|_| AjianError::Message(format!("could not convert string to float: '{s}'"))),
        _ => Err(AjianError::WrongType("a number")),
    }
}

/// numpy's refusal of an array whose items differ in shape below `shape`.
fn ragged(shape: &[usize]) -> AjianError {
    let text = match shape {
        [n] => format!("({n},)"),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    AjianError::Message(format!(
        "setting an array element with a sequence. The requested array has an inhomogeneous shape \
         after {} dimensions. The detected shape was {text} + inhomogeneous part.",
        shape.len()
    ))
}

/// One value of a numpy float array, where `null` is a NaN.
fn cell(v: &Value) -> Result<f64, AjianError> {
    match v {
        Value::Null => Ok(f64::NAN),
        _ => float(v),
    }
}

/// `np.asarray(x, dtype=float)` for a flat list.
pub fn vector(items: &[Value]) -> Result<Vec<f64>, AjianError> {
    if items.iter().any(Value::is_array) && !items.iter().all(Value::is_array) {
        return Err(ragged(&[items.len()]));
    }
    items.iter().map(cell).collect()
}

/// `np.array(x, dtype=float)` for a clip: rows of 207 values, at least two.
pub fn poses(v: &Value) -> Result<Vec<Vec<f64>>, AjianError> {
    // numpy settles the shape before it converts a value.
    let Value::Array(items) = v else {
        return cell(v).and(Err(AjianError::ResampleShape));
    };
    let rows: Vec<&Vec<Value>> = items.iter().filter_map(Value::as_array).collect();
    if rows.is_empty() {
        items.iter().try_for_each(|c| cell(c).map(drop))?;
        return Err(AjianError::ResampleShape);
    }
    if rows.len() < items.len() || rows.windows(2).any(|w| w[0].len() != w[1].len()) {
        return Err(ragged(&[items.len()]));
    }
    let cells = || rows.iter().copied().flatten();
    if cells().any(Value::is_array) {
        return Err(match cells().all(Value::is_array) {
            true => AjianError::ResampleShape,
            false => ragged(&[rows.len(), rows[0].len()]),
        });
    }
    let out: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(cell).collect())
        .collect::<Result<_, _>>()?;
    if out.len() < 2 || out[0].len() != 207 || out.iter().flatten().any(|c| !c.is_finite()) {
        return Err(AjianError::ResampleShape);
    }
    Ok(out)
}

/// The explicit key grid: 3-21 integer ticks, 0 to 40, two or more apart, one
/// pose each.
pub fn grid(track: &Value) -> Result<Option<Vec<usize>>, AjianError> {
    let Some(raw) = track.get("grid") else {
        return Ok(None);
    };
    let len = match raw {
        Value::Array(ticks) => ticks.len(),
        Value::String(s) => s.chars().count(),
        Value::Object(map) => map.len(),
        _ => return Err(AjianError::WrongType("a list of grid indices")),
    };
    if !(3..=21).contains(&len) {
        return Err(AjianError::BadGrid);
    }
    let ticks = raw
        .as_array()
        .and_then(|ticks| ticks.iter().map(Value::as_u64).collect::<Option<Vec<_>>>())
        .filter(|t| t[0] == 0 && t[len - 1] == 40 && t.windows(2).all(|w| w[1] >= w[0] + 2))
        .ok_or(AjianError::BadGrid)?;
    let poses = field(track, "poses")?;
    if poses.as_array().map(Vec::len) != Some(len) {
        return Err(AjianError::BadGrid);
    }
    Ok(Some(ticks.into_iter().map(|t| t as usize).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn message<T>(r: Result<T, AjianError>) -> String {
        r.err().expect("refused").uncaught_line()
    }

    #[test]
    fn hostile_tracks_are_refused_not_panicked_on() {
        assert_eq!(
            message(field(&json!({}), "duration")),
            "KeyError: 'duration'"
        );
        assert_eq!(
            message(float(&json!("x"))),
            "ValueError: could not convert string to float: 'x'"
        );
        assert_eq!(float(&json!("2.5")).unwrap(), 2.5);
        let shape = "ValueError: Expected two or more finite 207-value rows";
        for bad in [
            json!([]),
            json!(3),
            json!([1, 2]),
            json!([[0.0], [0.0]]),
            json!(null),
        ] {
            assert_eq!(message(poses(&bad)), shape, "{bad}");
        }
        assert!(message(poses(&json!([[0.0], []]))).contains("shape was (2,) + inhomogeneous"));
        for bad in [
            json!([]),
            json!("x"),
            json!([0, 1, 40]),
            json!([0, 20.0, 40]),
            json!([0, -4, 40]),
        ] {
            assert_eq!(
                grid(&json!({ "grid": bad })).unwrap_err().to_string(),
                AjianError::BadGrid.to_string()
            );
        }
        assert_eq!(
            message(grid(&json!({"grid": [0, 20, 40]}))),
            "KeyError: 'poses'"
        );
    }
}
