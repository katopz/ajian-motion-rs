//! Crates, worktops, tools and soil.
#[cfg(feature = "skills-yard")]
mod basket;
#[cfg(feature = "skills-yard")]
mod relay;

#[cfg(feature = "skills-yard")]
use super::skill_tool::{bench, counter, soil, yard};
use super::{refuse, skill_load, skills::Response};
use crate::format::AjianError;
use serde_json::Value;

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let (mode, cfg) = (preset["mode"].as_str(), &preset["params"]);
    match mode {
        Some("Crate") => skill_load::solve(cfg),
        #[cfg(feature = "skills-yard")]
        Some("Worktop") => bench::solve(cfg),
        #[cfg(feature = "skills-yard")]
        Some("Fixture") => counter::solve(cfg),
        #[cfg(feature = "skills-yard")]
        Some("Yardwork") => yard::solve(cfg),
        #[cfg(feature = "skills-yard")]
        Some("Earthwork") => soil::solve(cfg),
        #[cfg(feature = "skills-yard")]
        Some("EarthBasket") => basket::solve(cfg),
        #[cfg(feature = "skills-yard")]
        Some("TrayExchange") => relay::solve(cfg),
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

    #[cfg(feature = "skills-yard")]
    #[test]
    fn tools_meet_their_work_at_the_cues() {
        check(&[
            Expected {
                key: "bench/Quick",
                frames: 325,
                events: json!([
                    ["压到底", 0.7357],
                    ["提起", 1.0524],
                    ["压到底", 1.4707],
                    ["提起", 1.8286],
                    ["压到底", 4.5059],
                    ["提起", 4.9222]
                ]),
                prop: "打气筒把手和活塞",
                at: (44, [0., 0.617981, 0.38]),
            },
            Expected {
                key: "hands/Pot",
                frames: 267,
                events: json!([
                    ["扶稳锅柄", 0.456],
                    ["搅过远端", 1.0659],
                    ["转回身前", 1.5534],
                    ["搅过远端", 2.1234],
                    ["转回身前", 2.6779],
                    ["搅过远端", 3.2259],
                    ["转回身前", 3.8175],
                    ["提勺", 4.3753]
                ]),
                prop: "长柄木勺",
                at: (64, [0.007084, 0.846172, 0.580579]),
            },
            Expected {
                key: "shovel/Switch",
                frames: 594,
                events: json!([
                    ["前推", 2.3782],
                    ["提起", 3.435],
                    ["转腕卸下", 4.0403],
                    ["前推", 6.8721],
                    ["提起", 7.8631],
                    ["转腕卸下", 8.4811]
                ]),
                prop: "铲子",
                at: (143, [-0.280261, 0.086279, 1.193221]),
            },
            Expected {
                key: "laborFlow/BasketStep",
                frames: 401,
                events: json!([
                    ["入土", 1.3333],
                    ["提铲", 1.8167],
                    ["转向筐口", 2.1167],
                    ["卸土", 2.35],
                    ["挪步换位", 2.502],
                    ["入土", 4.35],
                    ["提铲", 4.8833],
                    ["转向筐口", 5.2167],
                    ["卸土", 5.4667]
                ]),
                prop: "铲子",
                at: (141, [-0.839729, 0.90573, 0.352175]),
            },
            Expected {
                key: "laborFlow/RelayTray17",
                frames: 356,
                events: json!([
                    ["左手擦拭", 0.456],
                    ["布巾停在盘中", 1.679],
                    ["左手扶好托盘", 2.2402],
                    ["右手松开把手", 2.2678],
                    ["右手接手擦拭", 2.8014],
                    ["收力", 5.7967]
                ]),
                prop: "折叠布巾",
                at: (134, [-0.086403, 0.864, 0.385194]),
            },
            Expected {
                key: "yard/GardenMove",
                frames: 454,
                events: json!([
                    ["移耙", 1.0452],
                    ["回拉", 1.8231],
                    ["移耙", 2.5574],
                    ["换向迈步", 3.0779],
                    ["回拉", 3.6198],
                    ["换好站位", 4.3364],
                    ["移耙", 6.1886],
                    ["回拉", 7.0659]
                ]),
                prop: "握杆",
                at: (109, [-0.154451, 0.062, 0.706852]),
            },
        ]);
    }
}
