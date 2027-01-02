//! The daily-life scenes of `skills65/gift`, one module per domain.
//!
//! To add a domain: port `art_<domain>.py` to `<domain>.rs` with a
//! `scene(job, action, take)`, add its `mod` and its `match` line here, and its
//! family in `presets.rs`.
use super::{
    gift::{refuse, shot::Take, stage::Stage},
    skills::Response,
};
use crate::format::AjianError;
use serde_json::Value;

mod everyday;

/// Runs `task`, `"<domain>.<job>"`, for the preset name `action`.
fn stage(task: &str, action: &str, take: Take) -> Result<Stage, AjianError> {
    let (domain, job) = task.split_once('.').unwrap_or((task, ""));
    match domain {
        "daily" => everyday::scene(job, action, take),
        _ => refuse(format!("Unknown resident scene {task}")),
    }
}

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let cfg = &preset["params"];
    let (Some(seed), Some(tempo)) = (cfg["seed"].as_u64(), cfg["tempo"].as_f64()) else {
        return refuse("A resident scene needs a seed and a tempo");
    };
    if !(0.75..=1.25).contains(&tempo) {
        return refuse("Use a tempo between 0.75 and 1.25");
    }
    let action = key.split_once('/').map_or("", |(_, name)| name);
    let task = preset["task"].as_str().unwrap_or_default();
    stage(task, action, Take { seed, tempo })?.package()
}

#[cfg(test)]
mod tests {
    use crate::stride::skills::render_move;
    use serde_json::json;

    /// Frames, cues and one prop frame, all printed by the original.
    #[test]
    fn a_selfie_is_framed_posed_and_shot() {
        let clip = render_move("daily/SelfPortrait", &[]).ok().unwrap();
        assert_eq!(clip["poses"].as_array().unwrap().len(), 267);
        assert_eq!(
            clip["events"],
            json!([["Frame", 1.3699], ["Pose", 2.3275], ["Shutter", 2.86393]])
        );
        let phone = &clip["props"]["Phone"]["xyz_xyzw"][120];
        assert_eq!(phone[1], 1.5821490287780762);
        assert_eq!(phone[6], 0.9695810079574585);
    }

    /// The check that `launch.py` makes for every resident scene.
    #[test]
    fn a_scene_keeps_to_its_tempo() {
        let said = render_move("daily/SelfPortrait", &[("tempo", json!(1.26))]).err();
        assert_eq!(
            said.unwrap().to_string(),
            "ValueError: Use a tempo between 0.75 and 1.25"
        );
    }

    /// Each hand keeps its own roll.
    #[test]
    fn a_scroll_has_two_rolls() {
        let clip = render_move("daily/StudyScroll", &[]).ok().unwrap();
        assert_eq!(clip["poses"].as_array().unwrap().len(), 260);
        assert_eq!(clip["events"][1], json!(["Advance", 2.14107]));
        let roll = &clip["props"]["Roll -1"]["xyz_xyzw"][120];
        assert_eq!(roll[1], 1.1010969877243042);
    }
}
