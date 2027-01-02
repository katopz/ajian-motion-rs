//! Free walking over stairs and trails, side-steps that return to their line,
//! and pickups on the move.
use super::{field, refuse, skill_gather, skill_hike, skill_stairs, skills::Response};
use crate::format::AjianError;
use serde_json::{json, Value};
use skill_stairs::posture::Follow;

mod aside;

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let (mode, cfg) = (&preset["mode"], &preset["params"]);
    match mode.as_str() {
        Some("FreeTerrain") => outdoors(cfg),
        Some("PassBy") => aside::solve(cfg),
        Some("ReachPass") => skill_gather::solve(cfg),
        _ => refuse(format!("Unsupported controller: {key} {mode}")),
    }
}

/// The gait and the planted feet stay as solved. Only the upper body follows
/// the slope ahead and the weight on each step.
fn outdoors(cfg: &Value) -> Result<Response, AjianError> {
    let follow = Follow {
        response: field(cfg, "response", 1.),
        carry: field(cfg, "carry", 0.),
        focus: field(cfg, "focus", 1.),
    };
    let walk = &cfg["params"];
    let (rows, props) = match cfg["surface"].as_str().unwrap_or("stairs") {
        "stairs" => skill_stairs::free(walk, &follow)?,
        "trail" => skill_hike::free(walk, &follow)?,
        _ => return refuse("Expected stairs or trail"),
    };
    Ok(Response {
        rows,
        events: json!({}),
        props,
    })
}

#[cfg(test)]
mod tests {
    use crate::stride::skills::generate_move;

    #[test]
    fn a_trail_brings_its_ground_and_a_side_step_returns_to_its_line() {
        let clip = generate_move("terrain/SoftAscent").unwrap();
        let ground = clip.extras.props.iter().find(|p| p.name == "terrain");
        assert!(ground.is_some());
        let clip = generate_move("passby/YieldRight14").unwrap();
        let (first, last) = (clip.motion.root[0], clip.motion.root.last().unwrap());
        assert!((last[0] - first[0]).abs() < 0.1 && last[2] > 3.);
    }

    #[test]
    fn a_line_too_short_to_return_to_is_refused() {
        let mut preset = crate::presets::move_preset("passby/YieldRight14")
            .unwrap()
            .clone();
        preset["params"]["forward"] = 1.6.into();
        assert!(super::solve("passby/YieldRight14", &preset).is_err());
    }
}
