//! Walk controller settings and profiles for the shared stride solver.

use super::state::{Gait, GaitKind, Runner};
use super::{bounded, field, phase, pose, refuse};
use crate::format::AjianError;
use serde::Deserialize;
use serde_json::Value;

pub(super) fn pairs(cfg: &Value, key: &str) -> Result<Vec<[f64; 2]>, AjianError> {
    let Some(data) = cfg.get(key) else {
        return Ok(Vec::new());
    };
    Vec::deserialize(data)
        .map_err(|_| AjianError::Message(format!("Expected numeric pairs in {key}")))
}

pub(super) fn profile(cfg: &Value, key: &str) -> Result<Vec<[f64; 2]>, AjianError> {
    let knots = pairs(cfg, key)?;
    if knots.len() == 1 || knots.windows(2).any(|p| p[0][0] >= p[1][0]) {
        return refuse(format!("Expected two or more increasing times in {key}"));
    }
    Ok(knots)
}

/// The same base settings are inherited by Travel and Course.
pub(super) fn gait(cfg: &Value) -> Result<Gait, AjianError> {
    let gait = match cfg["gait"].as_str().unwrap_or("walk") {
        "walk" => GaitKind::Walk,
        "run" => GaitKind::Run,
        "sprint" => GaitKind::Sprint,
        "mix" => GaitKind::Mix,
        _ => return refuse("Choose a valid gait and duration"),
    };
    let predict = match cfg["version"].as_str().unwrap_or("C") {
        "D_multi" => true,
        v if v.starts_with('D') => return refuse("Unsupported Walk prediction model"),
        _ => false,
    };
    let burst = profile(cfg, "burst")?;
    let runner = match cfg["runner"].as_str().unwrap_or("auto") {
        "auto" if predict || gait == GaitKind::Sprint || !burst.is_empty() => Runner::Kinetic,
        "auto" | "raw" => Runner::Raw,
        "field" => Runner::Field,
        "kinetic" => Runner::Kinetic,
        _ => return refuse("Expected raw, field, kinetic or auto runner"),
    };
    let checked = |key: &str, default, lo, hi| bounded(field(cfg, key, default), lo, hi, key);
    let variation = if cfg["variation"].is_null() {
        None
    } else {
        Some(checked("variation", f64::NAN, 0.0, 1.24)?)
    };
    Ok(Gait {
        skill: true,
        gait,
        predict,
        runner,
        burst,
        seconds: field(cfg, "seconds", 5.0),
        hz: field(cfg, "hz", 60.0),
        seed: cfg["seed"].as_u64().unwrap_or(244),
        speed: field(cfg, "speed", 1.18),
        speeds: profile(cfg, "speeds")?,
        angles: profile(cfg, "angles")?,
        phase: field(cfg, "phase", 0.12),
        heading: field(cfg, "heading", 0.0),
        left_lead: cfg["left_lead"]
            .as_bool()
            .unwrap_or_else(|| field(cfg, "left_lead", 0.0) != 0.0),
        life: checked("life", 0.85, 0.0, 1.6)?,
        tempo: checked("tempo", 1.0, 0.82, 1.23)?,
        arm: checked("arm", 1.0, 0.64, 1.4)?,
        stride_width: checked("stride_width", 1.0, 0.65, 1.5)?,
        effort: checked("effort", 0.0, -1.5, 1.5)?,
        power_gain: checked("power_gain", 1.0, 0.0, 1.34)?,
        variation,
        bank: checked("bank", 1.0, 0.0, 1.05)?,
        fist: checked("fist", 0.0, -1.0, 1.0)?,
        ..Gait::default()
    })
}

pub(super) fn walk(cfg: &Value) -> Result<Vec<Vec<f64>>, AjianError> {
    let timeline = phase::timeline(gait(cfg)?)?;
    Ok(pose::render(timeline).rows())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn runner_and_prediction_are_independent() {
        let raw = gait(&json!({})).unwrap();
        assert!(raw.is_skill());
        assert!(!raw.predict && !raw.arm_field() && !raw.kinetic());
        let burst = gait(&json!({"burst": [[0, 0], [1, 1]]})).unwrap();
        assert!(!burst.predict && burst.arm_field() && burst.kinetic());
        let field = gait(&json!({"version":"D_multi", "runner":"field"})).unwrap();
        assert!(field.predict && field.arm_field() && !field.kinetic());
        let stride = Gait::default();
        assert!(!stride.is_skill() && stride.predict && stride.kinetic());
    }

    #[test]
    fn invalid_controls_fail_before_sampling() {
        for cfg in [
            json!({"angles":[[0, 1], [0, 2]]}),
            json!({"speeds":[[0, 1]]}),
            json!({"burst":[[0, 1], [1, null]]}),
            json!({"arm": 1.41}),
            json!({"bank": -0.01}),
            json!({"variation": 1.25}),
        ] {
            assert!(gait(&cfg).is_err(), "{cfg}");
        }
    }
}
