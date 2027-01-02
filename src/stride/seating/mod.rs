//! Chairs, stools, and getting up into a walk.
mod step_off;
mod stool;

use super::{refuse, skill_air::rise, skill_seat, skills::Response};
use crate::format::AjianError;
use serde_json::Value;

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let cfg = &preset["params"];
    match preset["mode"].as_str() {
        Some("Seat") => skill_seat::solve(cfg),
        Some("Stool") => stool::solve(cfg),
        Some("SeatWalk") => step_off::solve(cfg),
        Some("UpStep") => rise::solve(cfg, false),
        Some("ApproachStep") => rise::solve(cfg, true),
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
    fn a_high_stool_is_left_on_its_own_clock() {
        check(
            "stool/Bar",
            446,
            json!([
                ["踏上横杆", 2.0304],
                ["重量落向座面", 2.4664],
                ["另一脚跟上", 3.1184],
                ["侧身看向出口", 4.8054],
                ["一脚踩地", 5.3376],
                ["离开座面", 5.5196],
                ["双脚落稳", 6.3219]
            ]),
            &[
                (148, [-0.10293, 0.8655, 0.056445]),
                (331, [0.152218, 0.878945, 0.054472]),
            ],
        );
    }

    #[test]
    fn a_high_seat_is_left_straight_into_a_walk() {
        check(
            "seating/SteadyLearn14",
            233,
            json!([
                ["转头看向出口", 0.7661],
                ["左脚落地", 1.2667],
                ["重心离开座面", 1.436],
                ["脚踏上的脚迈出", 1.5603],
                ["第一步踩实", 2.0833],
                ["顺势走开", 2.5842]
            ]),
            &[
                (76, [-0.055807, 0.820404, 0.046275]),
                (155, [-0.814246, 0.882029, 0.408926]),
            ],
        );
        // Here the event follows the ankle as it really leaves the bar.
        let soft = clip("seating/EasySoft14");
        assert_eq!(soft.rows.len(), 265);
        assert_eq!(soft.events[2], json!(["后脚迈出", 1.6]));
    }

    #[test]
    fn a_run_goes_up_onto_a_ledge() {
        // The last digit of an unrounded time still differs from upstream, so
        // these two are not switched on and their times have a tolerance.
        type Case = (&'static str, usize, [f64; 4], usize, [f64; 3]);
        let cases: [Case; 2] = [
            (
                "rise/UpFlat14",
                121,
                [
                    1.4666666666666666,
                    1.6246507717312366,
                    1.7333333333333332,
                    2.396333333333333,
                ],
                104,
                [-0.001741, 0.976525, 7.226132],
            ),
            (
                "rise/UpRaw14",
                229,
                [1.6333333333333333, 1.8171392279476137, 2.05, 2.713],
                123,
                [-0.017094, 1.003142, 0.643243],
            ),
        ];
        let catalog = crate::presets::catalog();
        for (key, frames, times, at, pelvis) in cases {
            let clip = solve(key, &catalog[key]).unwrap();
            assert_eq!(clip.rows.len(), frames, "{key}");
            let events = clip.events.as_array().unwrap();
            assert_eq!(events.len(), times.len(), "{key}");
            for (event, want) in events.iter().zip(times) {
                let got = event[1].as_f64().unwrap();
                assert!((got - want).abs() < 1e-12, "{key}: {event} {want}");
            }
            for (got, want) in clip.rows[at].iter().zip(pelvis) {
                assert!((got - want).abs() < 1e-6, "{key}: {got} {want}");
            }
        }
    }

    #[test]
    fn a_seat_outside_its_range_is_refused() {
        let preset = json!({"mode": "Seat", "params": {"height": 0.9}});
        assert!(solve("sit/Side", &preset).is_err());
    }
}
