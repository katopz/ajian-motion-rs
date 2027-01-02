//! Chairs, stools, and getting up into a walk.
use super::{refuse, skill_seat, skills::Response};
use crate::format::AjianError;
use serde_json::Value;

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let cfg = &preset["params"];
    match preset["mode"].as_str() {
        Some("Seat") => skill_seat::solve(cfg),
        _ => refuse(format!("Unsupported controller: {key} {}", preset["mode"])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn clip(key: &str) -> Response {
        solve(key, crate::presets::move_preset(key).unwrap()).unwrap()
    }

    /// Frames, events, and the pelvis at some frames of the upstream clip.
    fn check(key: &str, frames: usize, events: Value, pelvis: &[(usize, [f64; 3])]) {
        let clip = clip(key);
        assert_eq!(clip.rows.len(), frames, "{key}");
        assert_eq!(clip.events, events, "{key}");
        for (i, want) in pelvis {
            for (got, want) in clip.rows[*i].iter().zip(want) {
                assert!((got - want).abs() < 1e-6, "{key} {i}: {got} {want}");
            }
        }
    }

    #[test]
    fn sitting_down_and_leaving_follow_upstream() {
        check(
            "sit/Side",
            443,
            json!([
                ["脚步朝前", 1.613],
                ["重心后送", 2.3636],
                ["落座", 3.0822],
                ["开步转向", 4.2],
                ["移向双脚", 4.6528],
                ["离开椅面", 4.7343],
                ["接步", 5.4834]
            ]),
            &[
                (185, [-1.972882, 0.489347, -0.154706]),
                (329, [-2.549862, 0.878053, 0.108315]),
            ],
        );
        // It starts seated, so the walk in is solved but not shown.
        check(
            "sit/Quiet",
            286,
            json!([["移向双脚", 1.5946], ["离开椅面", 1.6807], ["接步", 2.9077]]),
            &[(96, [-0.016002, 0.587138, 0.844207])],
        );
    }

    #[test]
    fn a_seat_outside_its_range_is_refused() {
        let preset = json!({"mode": "Seat", "params": {"height": 0.9}});
        assert!(solve("sit/Side", &preset).is_err());
    }
}
