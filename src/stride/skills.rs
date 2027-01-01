//! Motion controller entry points. Keep the solver output numeric until serialization.
use crate::format::AjianError;
use crate::linalg::np_round;
use crate::motion::{ClipExtras, Motion};
use serde_json::{json, Value};

pub struct MoveClip {
    pub motion: Motion,
    pub extras: ClipExtras,
}

struct Output {
    rows: Vec<Vec<f64>>,
    seconds: f64,
    settings: Value,
    events: Value,
    props: Value,
}

pub(super) fn normalize(rows: &mut [Vec<f64>]) -> Result<(), AjianError> {
    let mut prev = [[0.; 4]; 51];
    for row in rows {
        if row.len() != 207 || !row.iter().all(|v| v.is_finite()) {
            return Err(AjianError::Arithmetic("Invalid locomotion output"));
        }
        for (q, last) in row[3..].as_chunks_mut::<4>().0.iter_mut().zip(&mut prev) {
            let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            if length < 1e-9 {
                return Err(AjianError::Arithmetic("Invalid rotation"));
            }
            let flip = q.iter().zip(last.iter()).map(|(a, b)| a * b).sum::<f64>() < 0.;
            *q = q.map(|x| x / if flip { -length } else { length });
            *last = *q;
        }
    }
    Ok(())
}

fn solve(key: &str) -> Result<Output, AjianError> {
    let preset = crate::presets::move_preset(key)
        .ok_or_else(|| AjianError::Message("Unknown move preset".into()))?;
    let cfg = &preset["params"];
    let mode = preset["mode"].as_str().expect("preset mode");
    let mut rows = match mode {
        "Walk" => super::skill_walk::walk(cfg)?,
        "Hike" => super::skill_hike::hike(cfg)?,
        "Stairs" => super::skill_stairs::stairs(cfg)?,
        "Idle" | "Side" | "Pivot" => super::skill_station::station(mode, cfg)?,
        "Travel" | "Course" => super::skill_route::route(mode, cfg)?,
        _ => {
            return Err(AjianError::Message(format!(
                "Unsupported move controller: {mode}"
            )))
        }
    };
    if rows.len() < 2 {
        return Err(AjianError::ResampleShape);
    }
    normalize(&mut rows)?;
    for row in &mut rows {
        for v in row {
            *v = np_round(*v, 6);
        }
    }
    Ok(Output {
        seconds: (rows.len() - 1) as f64 / super::field(cfg, "hz", 60.),
        rows,
        settings: cfg.clone(),
        events: if matches!(mode, "Idle" | "Side" | "Pivot") {
            json!([])
        } else {
            json!({})
        },
        props: json!({}),
    })
}

/// Generate a built-in `move/<name>` preset on the public skeleton.
pub fn generate_move(key: &str) -> Result<MoveClip, AjianError> {
    let out = solve(key)?;
    Ok(MoveClip {
        motion: Motion::from_rows(out.seconds, &out.rows)?,
        extras: ClipExtras::from_clip(&json!({"events":out.events,"props":out.props}))?,
    })
}

pub(crate) fn render_move(key: &str) -> Result<Value, AjianError> {
    let out = solve(key)?;
    Ok(
        json!({"duration":out.seconds,"poses":out.rows,"controller":"skills-6.5","preset":key,"settings":out.settings,"events":out.events,"props":out.props}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_move_preserves_the_serialized_clip() {
        let clip = generate_move("move/shift").unwrap();
        let json = render_move("move/shift").unwrap();
        let decoded = Motion::from_clip(&json).unwrap();
        assert_eq!(clip.motion.root.len(), 469);
        assert_eq!(clip.motion.root, decoded.root);
        assert_eq!(clip.motion.local, decoded.local);
        assert_eq!(clip.motion.duration, decoded.duration);
        assert!(clip.extras.events.is_empty() && clip.extras.props.is_empty());
    }

    #[test]
    fn reject_non_move_keys_and_overrides() {
        assert!(generate_move("move/no-such-preset").is_err());
        assert!(generate_move("shift").is_err());
        assert!(crate::presets::render(Some("move/shift"), &["hz=0".to_string()]).is_err());
    }
}
