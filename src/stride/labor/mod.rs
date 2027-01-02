//! Crates, worktops, tools and soil.
use super::{refuse, skill_load, skills::Response};
use crate::format::AjianError;
use serde_json::Value;

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let (mode, cfg) = (preset["mode"].as_str(), &preset["params"]);
    match mode {
        Some("Crate") => skill_load::solve(cfg),
        _ => refuse(format!("Unsupported controller: {key}")),
    }
}

#[cfg(test)]
mod tests {
    use crate::linalg::Vec3;
    use crate::stride::render_move;
    use serde_json::{json, Value};

    /// Frames, all cues, and where a prop is in one frame.
    struct Expected {
        key: &'static str,
        frames: usize,
        events: Value,
        prop: &'static str,
        at: (usize, Vec3),
    }

    fn check(rows: &[Expected]) {
        for row in rows {
            let key = row.key;
            let clip: Value = render_move(key, &[]).unwrap();
            assert_eq!(clip["poses"].as_array().unwrap().len(), row.frames, "{key}");
            assert_eq!(clip["events"], row.events, "{key}");
            let (frame, place) = row.at;
            let pose = &clip["props"][row.prop]["xyz_xyzw"][frame];
            assert_eq!(
                pose.as_array().unwrap()[..3],
                place.map(|v| json!(v)),
                "{key}"
            );
        }
    }

    #[test]
    fn a_carried_box_is_taken_and_left_on_its_supports() {
        check(&[
            Expected {
                key: "carry/FarPlace",
                frames: 384,
                events: json!([
                    ["看向物品", 0.32354713374472754],
                    ["承重", 1.3333333333333333],
                    ["收近身体", 1.8725092979284839],
                    ["转向", 3.190259359280672],
                    ["放低", 4.177624716906647],
                    ["放下", 4.766666666666667],
                    ["松手", 4.964052857944274]
                ]),
                prop: "双手承托",
                at: (286, [0.552236, 0.989405, -0.18735]),
            },
            Expected {
                key: "carry/CarryCurve",
                frames: 337,
                events: json!([
                    ["起步", 0.5710000000000001],
                    ["转向", 2.6666666666666665],
                    ["走近", 4.302072]
                ]),
                prop: "双手承托",
                at: (160, [0.622689, 1.029816, 1.978732]),
            },
        ]);
    }
}
