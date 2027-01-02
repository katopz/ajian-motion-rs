//! Corners, checks and chained routes.
mod arc;
mod chain;
mod load;
mod stop;

use super::{
    field, refuse,
    skill_corner::{bend, Request},
    skill_cut::{self, Redirect},
    skill_stairs::steps,
    skills::Response,
};
use crate::format::AjianError;
use serde::Deserialize;
use serde_json::{json, Value};

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let cfg = &preset["params"];
    match preset["mode"].as_str() {
        Some("Corner") => corner(cfg),
        Some("Arc") => round(cfg),
        Some("Turn") => turn(cfg),
        Some("Check") => stop::solve(cfg),
        Some("Route") => chain::solve(cfg),
        Some("QuickReturn") => steps::solve("QuickReturn", cfg),
        mode => refuse(format!("Unsupported controller: {key} {mode:?}")),
    }
}

/// The settings of a through turn, read in one place for both controllers.
fn request(cfg: &Value) -> Result<(Request, Value), AjianError> {
    for (name, only) in [
        ("plan", json!("select")),
        ("repair", json!("adaptive")),
        ("flags", json!("mix")),
        ("entry_free", json!(true)),
        ("upper", json!(1.)),
    ] {
        if cfg.get(name).is_some_and(|v| *v != only) {
            return refuse(format!("This turn supports only {name}={only}"));
        }
    }
    let get = |key| super::number(&cfg[key], -360., 360., key);
    let p = Request {
        enter: get("enter")?,
        exit: get("exit")?,
        apex: get("apex")?,
        turn: get("turn")?,
        width: get("width")?,
        before: get("before")?,
        after: get("after")?,
    };
    let walk = json!({"gait":"mix","version":"D_multi","hz":cfg["hz"],"seed":cfg["seed"],
        "heading":cfg["start"],"phase":cfg["clock"],"arm":cfg["arm"],"life":cfg["life"],"tempo":cfg["tempo"]});
    Ok((p, walk))
}

fn corner(cfg: &Value) -> Result<Response, AjianError> {
    let (p, walk) = request(cfg)?;
    let speeds = [p.enter, p.exit, p.apex];
    if !speeds.iter().all(|v| (0.57..=5.52).contains(v))
        || !(9.0..=148.).contains(&p.turn.abs())
        || !(0.593..=3.68).contains(&p.width)
        || !(0.78..=8.).contains(&p.before)
        || !(0.78..=8.).contains(&p.after)
        || !(0.56..=1.4).contains(&field(cfg, "arm", 1.))
        || !(0.886..=1.166).contains(&field(cfg, "tempo", 1.))
    {
        return refuse("Unsupported corner request");
    }
    let c = bend(&p, &walk)?;
    Ok(Response {
        rows: c.rows,
        events: json!(c.events),
        props: json!({}),
    })
}

fn round(cfg: &Value) -> Result<Response, AjianError> {
    let (path, walk) = request(cfg)?;
    let q = arc::Sweep {
        path,
        tightness: field(cfg, "tightness", 0.348),
        effort: field(cfg, "effort", 0.66),
    };
    let p = &q.path;
    if ![p.enter, p.exit, p.apex]
        .iter()
        .all(|v| (0.57..=5.52).contains(v))
        || !(14.0..=213.).contains(&p.turn.abs())
        || !(0.91..=5.86).contains(&p.width)
        || p.turn.abs() / p.width > 151.
        || !(0.78..=8.).contains(&p.before)
        || !(0.78..=8.).contains(&p.after)
        || !(0.69..=1.36).contains(&field(cfg, "arm", 1.))
        || !(0.89..=1.15).contains(&field(cfg, "tempo", 1.))
        || !(-0.98..=0.96).contains(&q.tightness)
        || !(0.0..=1.).contains(&q.effort)
    {
        return refuse("Unsupported through turn");
    }
    let events = json!([
        ["入弯", p.before],
        ["换重心", q.centre()],
        ["出弯", q.centre() + 0.296 * p.width]
    ]);
    let posed = q.solve(&walk)?;
    let demand = q.demand(&posed.a);
    Ok(Response {
        rows: load::settle(posed, demand),
        events,
        props: json!({}),
    })
}

fn turn(cfg: &Value) -> Result<Response, AjianError> {
    let q = Redirect::deserialize(cfg)
        .map_err(|e| AjianError::Message(format!("Invalid change of direction: {e}")))?;
    let t = skill_cut::solve(&q)?;
    let demand = load::Demand::cut(&t.a, &q, &t.cut);
    let centre = q.before + 0.5 * q.pause;
    Ok(Response {
        events: json!([
            ["降重心", centre - 0.382],
            ["支撑脚着地", t.landing],
            ["变向", centre],
            ["再加速", centre + 0.381]
        ]),
        rows: load::settle(
            load::Posed {
                a: t.a,
                r: t.r,
                feet: t.feet,
            },
            demand,
        ),
        props: json!({}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames, events, and the pelvis at some frames of the upstream clip.
    fn check(key: &str, frames: usize, events: &[(&str, f64)], pelvis: &[(usize, [f64; 3])]) {
        let clip = solve(key, crate::presets::move_preset(key).unwrap()).unwrap();
        assert_eq!(clip.rows.len(), frames, "{key}");
        let got: Vec<(String, f64)> = serde_json::from_value(clip.events).unwrap();
        assert_eq!(got.len(), events.len(), "{key}");
        for ((name, at), (want, time)) in got.iter().zip(events) {
            assert_eq!(name, want, "{key}");
            assert!((at - time).abs() < 1e-9, "{key} {name}: {at} {time}");
        }
        for (i, want) in pelvis {
            for (got, want) in clip.rows[*i].iter().zip(want) {
                assert!((got - want).abs() < 1e-6, "{key} {i}: {got} {want}");
            }
        }
    }

    #[test]
    fn a_running_cut_plants_and_leaves_as_upstream() {
        check(
            "ways/CutLeft",
            265,
            &[
                ("降重心", 1.764),
                ("支撑脚着地", 2.0833333333333335),
                ("变向", 2.146),
                ("再加速", 2.527),
            ],
            &[
                (125, [-0.206271, 0.716692, 7.020148]),
                (200, [-3.725884, 0.905619, 7.656442]),
            ],
        );
    }

    #[test]
    fn bends_and_half_circles_follow_upstream() {
        check(
            "ways/RoundRight",
            259,
            &[
                ("进弯前", 1.068),
                ("开始转向", 1.37),
                ("换重心", 2.1295),
                ("出弯", 2.889),
            ],
            &[(150, [0.722188, 0.870053, 3.089118])],
        );
        check(
            "ways/SweepBack",
            304,
            &[("入弯", 1.446), ("换重心", 2.391), ("出弯", 2.95044)],
            &[(140, [0.741974, 0.772353, 8.266977])],
        );
    }

    #[test]
    fn a_short_stop_shortens_the_clip_and_leaves_again() {
        check(
            "ways/HoldDashPass",
            321,
            &[
                ("减速承重", 2.275599262033303),
                ("换重心", 2.745525075211786),
                ("再出发", 3.2561762518337845),
            ],
            &[(150, [0.05882, 0.772159, 9.33471])],
        );
    }

    #[test]
    fn a_quick_return_runs_down_the_stairs_it_came_up() {
        check(
            "step/QFast",
            493,
            &[
                ("踏上楼梯", 2.0306460303487954),
                ("转肩刹步", 3.1316759123747495),
                ("重心换向", 3.4453689123747497),
                ("沿阶向下", 3.7779819123747496),
                ("冲出梯段", 6.125374987666273),
            ],
            &[(200, [0.10576, 2.286123, 3.419705])],
        );
    }

    #[test]
    fn a_route_joins_its_obstacles_as_upstream() {
        check(
            "chain/ChainCloseBars",
            301,
            &[
                ("起跳", 1.79167),
                ("越过", 2.0349),
                ("着地", 2.3125),
                ("接步 1", 3.07434),
                ("起跳", 3.875),
                ("越过", 4.1085),
                ("着地", 4.375),
                ("继续跑", 5.273),
            ],
            &[(140, [0.135541, 0.827307, 3.565525])],
        );
    }

    #[test]
    fn a_route_that_cannot_be_laid_out_is_refused() {
        let key = "chain/ChainCloseBars";
        let preset = crate::presets::move_preset(key).unwrap();
        let wrong = |name: &str, value: Value| {
            let mut cfg = preset.clone();
            cfg["params"][name] = value;
            solve(key, &cfg).is_err()
        };
        assert!(wrong("parts", json!([])));
        assert!(wrong("spacing", json!([1, 2, 3, 4, 5])));
        assert!(wrong("strategy", json!("loose")));
    }

    #[test]
    fn requests_outside_the_controllers_are_refused() {
        let refused = |mode: &str, params: Value| {
            solve("ways/CutLeft", &json!({"mode": mode, "params": params})).is_err()
        };
        assert!(refused("Turn", json!({"degrees": 20})));
        assert!(refused("Turn", json!({"side": "in", "degrees": 170})));
        assert!(refused(
            "Check",
            json!({"levels": [[3, 1], [0, 0.1], [3, 1]], "pause_type": "wait"})
        ));
        assert!(refused(
            "Check",
            json!({"levels": [[3, 1], [1, 1]], "pause_type": "pass"})
        ));
    }
}
