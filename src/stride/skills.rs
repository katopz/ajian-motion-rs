//! Motion controller entry points. Keep the solver output numeric until serialization.
use crate::format::AjianError;
use crate::linalg::np_round;
use crate::motion::{ClipExtras, Motion};
use serde_json::{json, Value};

pub struct MoveClip {
    pub motion: Motion,
    pub extras: ClipExtras,
}

pub(super) struct Response {
    pub rows: Vec<Vec<f64>>,
    pub events: Value,
    pub props: Value,
}
#[derive(PartialEq)]
enum Layout {
    /// `skills65/solve.py`
    Engine,
    /// `skills65/gift/launch.py`: the same fields in another order.
    Program,
}
struct Output {
    layout: Layout,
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

fn solve(key: &str, changes: &[(&str, Value)]) -> Result<Output, AjianError> {
    let preset = crate::presets::move_preset(key)
        .ok_or_else(|| AjianError::Message("Unknown move preset".into()))?;
    let (settings, params) = crate::presets::change(preset, changes)?;
    let preset = &{
        let mut changed = preset.clone();
        changed["params"] = params;
        changed
    };
    let cfg = &preset["params"];
    let mode = preset["mode"].as_str().expect("preset mode");
    let Response {
        mut rows,
        events,
        props,
    } = match crate::presets::group_of(key) {
        #[cfg(feature = "skills-terrain")]
        Some("terrain") => super::terrain::solve(key, preset)?,
        #[cfg(feature = "skills-seating")]
        Some("seating") => super::seating::solve(key, preset)?,
        #[cfg(feature = "skills-labor")]
        Some("labor" | "yard") => super::labor::solve(key, preset)?,
        #[cfg(feature = "skills-ways")]
        Some("ways") => super::ways::solve(key, preset)?,
        #[cfg(feature = "skills-obstacle")]
        Some("obstacle") => super::obstacle::solve(key, preset)?,
        #[cfg(feature = "skills-freight")]
        Some("freight") => super::freight::solve(key, preset)?,
        #[cfg(feature = "skills-daily")]
        Some("daily") => super::daily::solve(key, preset)?,
        #[cfg(feature = "skills-solo")]
        Some("solo") => super::solo::solve(key, preset)?,
        #[cfg(feature = "skills-sports")]
        Some("sports") => super::sports::solve(key, preset)?,
        _ => engine(mode, cfg)?,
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
        layout: if preset.get("program").is_some() {
            Layout::Program
        } else {
            Layout::Engine
        },
        seconds: (rows.len() - 1) as f64 / rate(cfg),
        rows,
        settings,
        events,
        props,
    })
}

/// Frames per second: some controllers keep theirs one level down.
fn rate(cfg: &Value) -> f64 {
    super::field(cfg, "hz", super::field(&cfg["params"], "hz", 60.))
}

fn engine(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    Ok(match mode {
        #[cfg(feature = "skills-interaction")]
        "SwingDoor" | "PressGate" => super::skill_door::solve(mode, cfg)?,
        #[cfg(feature = "skills-interaction")]
        "Drawer" | "DrawShelf" => super::skill_drawer::solve(mode, cfg)?,
        #[cfg(feature = "skills-pickup")]
        "Acquire" => super::skill_pick::solve(cfg)?,
        #[cfg(feature = "skills-pickup")]
        "PassBy" | "SideCatch" => super::skill_pass::solve(mode, cfg)?,
        #[cfg(feature = "skills-pickup")]
        "ErrandPlus" => super::skill_gather::solve(cfg)?,
        #[cfg(feature = "skills-traversal")]
        "StepClear" => super::skill_landing::step_clear(cfg)?,
        #[cfg(feature = "skills-traversal")]
        "PressAndSettle" | "TimeToLand" => super::skill_landing::land(cfg)?,
        #[cfg(feature = "skills-traversal")]
        "Vault" => super::skill_vault::solve(cfg)?,
        #[cfg(feature = "skills-traversal")]
        "Rail" => super::skill_rail::solve(cfg)?,
        #[cfg(feature = "skills-traversal")]
        "Leap" | "StepOff" => super::skill_air::flight::solve(mode, cfg)?,
        #[cfg(feature = "skills-air")]
        "Ladder" => super::skill_ladder::solve(cfg)?,
        #[cfg(feature = "skills-air")]
        "Jump" | "Crossing" => super::skill_air::solve(mode, cfg)?,
        #[cfg(feature = "skills-steps")]
        "StairSingle" | "StairTurn" | "StairAngle" | "CompactRecovery" | "ThroughReturn" => {
            super::skill_stairs::steps::solve(mode, cfg)?
        }
        #[cfg(feature = "skills-actions")]
        "Misstep" => super::skill_misstep::solve(cfg)?,
        #[cfg(feature = "skills-actions")]
        "Shelter" => super::skill_cover::solve(mode, cfg)?,
        #[cfg(feature = "skills-actions")]
        "Recover" | "RecoverDirected" => super::skill_recover::solve(mode, cfg)?,
        #[cfg(feature = "skills-actions")]
        "Lower" | "RiseGo" | "CrouchMove" => super::skill_low::solve(mode, cfg)?,
        _ => {
            let rows = match mode {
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
            Response {
                rows,
                events: if matches!(mode, "Idle" | "Side" | "Pivot") {
                    json!([])
                } else {
                    json!({})
                },
                props: json!({}),
            }
        }
    })
}

/// Generate a built-in locomotion or enabled action preset on the public skeleton.
pub fn generate_move(key: &str) -> Result<MoveClip, AjianError> {
    let out = solve(key, &[])?;
    Ok(MoveClip {
        motion: Motion::from_rows(out.seconds, &out.rows)?,
        extras: ClipExtras::from_clip(&json!({"events":out.events,"props":out.props}))?,
    })
}

pub(crate) fn render_move(key: &str, changes: &[(&str, Value)]) -> Result<Value, AjianError> {
    let out = solve(key, changes)?;
    if out.layout == Layout::Program {
        return Ok(
            json!({"duration":out.seconds,"poses":out.rows,"events":out.events,"props":out.props,"controller":"skills-6.5","preset":key,"settings":out.settings}),
        );
    }
    Ok(
        json!({"duration":out.seconds,"poses":out.rows,"controller":"skills-6.5","preset":key,"settings":out.settings,"events":out.events,"props":out.props}),
    )
}

/// Floor and wall blocks in the same coordinates as the generated reach.
#[cfg(feature = "skills-actions")]
pub(super) fn shelter_wall(height: f64, x: f64, side: f64, z0: f64, over: bool) -> Value {
    let mut parts = vec![];
    let mut block = |c: [f64; 3], size: [f64; 3], rgb: [f64; 3]| {
        let round = |x| np_round(x, 6);
        parts.push(json!({"c":c.map(round),"size":size.map(round),"rgb":rgb}));
    };
    let lo = z0 - 1.983;
    let hi = 2.12;
    let mid = (lo + hi) * 0.5;
    block(
        [0., -0.025, mid],
        [5.4, 0.05, hi - lo],
        [0.853, 0.855, 0.795],
    );
    block(
        [0., -0.095, mid],
        [5.397, 0.09, hi - lo - 0.002],
        [0.633, 0.699, 0.668],
    );
    for j in 1..=((hi - lo) / 0.69) as usize {
        let z = lo + j as f64 * 0.69;
        if z < hi - 0.17 {
            block(
                [0., 0.00023, z],
                [5.397, 0.0007, 0.005],
                [0.746, 0.791, 0.726],
            );
        }
    }
    let w = if over { 2.27 } else { 2.62 };
    let cx = if over { 0. } else { side * (x - 0.5 * w) };
    let h = height;
    for (cy, d, col) in [
        (h * 0.5, h, [0.458, 0.542, 0.517]),
        (0.035, 0.07, [0.337, 0.412, 0.408]),
        (h - 0.036, 0.072, [0.737, 0.745, 0.647]),
    ] {
        block(
            [cx, cy, 0.086],
            [
                w + if d < 0.13 { 0.014 } else { 0. },
                d,
                0.172 + if d < 0.13 { 0.012 } else { 0. },
            ],
            col,
        );
    }
    for s in [-1., 1.] {
        block(
            [cx + s * (w * 0.5 - 0.029), h * 0.5, 0.087],
            [0.058, h - 0.145, 0.179],
            [0.387, 0.486, 0.466],
        );
    }
    for i in [0.247, 0.497, 0.747] {
        block(
            [cx + (i - 0.5) * w, h * 0.5, 0.084],
            [0.006, h - 0.145, 0.18],
            [0.369, 0.445, 0.411],
        );
    }
    json!({"environment":{"shape":"assembly","parameter":1,"parts":parts,"xyz_xyzw":[[0,0,0,0,0,0,1],[0,0,0,0,0,0,1]]}})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_move_preserves_the_serialized_clip() {
        let clip = generate_move("move/shift").unwrap();
        let json = render_move("move/shift", &[]).unwrap();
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
        assert!(crate::presets::render("move/shift", &["hz=0".to_string()]).is_err());
    }

    #[cfg(feature = "skills-actions")]
    #[test]
    fn typed_actions_include_events_and_only_shelter_carries_geometry() {
        for (key, has_props, has_events) in [
            ("cover/EyeLine", true, true),
            ("balance/TripWalk", false, false),
            ("regain/CatchSame14", false, true),
        ] {
            let clip = generate_move(key).unwrap();
            assert_eq!(!clip.extras.props.is_empty(), has_props);
            assert_eq!(!clip.extras.events.is_empty(), has_events);
            assert_eq!(clip.motion.local.len(), clip.motion.root.len());
            assert!(clip.motion.duration > 0.);
        }
    }

    #[cfg(feature = "skills-steps")]
    #[test]
    fn stair_presets_preserve_scene_and_cues() {
        for key in [
            "stairFlow/ArmCalmFree",
            "stairFlow/RampRightFree",
            "stairFlow/LastOddFree",
            "quickSteps/RollLeft",
            "sprintSteps/FlowLight",
        ] {
            let clip = generate_move(key).unwrap();
            let decoded = Motion::from_clip(&render_move(key, &[]).unwrap()).unwrap();
            assert_eq!(clip.motion.root, decoded.root);
            assert_eq!(clip.motion.local, decoded.local);
            assert!(!clip.extras.events.is_empty(), "{key}");
            assert!(!clip.extras.props.is_empty(), "{key}");
        }
    }
    #[cfg(not(feature = "skills-steps"))]
    #[test]
    fn steps_require_opt_in() {
        for key in [
            "stairFlow/ArmCalmFree",
            "quickSteps/RollLeft",
            "sprintSteps/FlowLight",
        ] {
            assert!(generate_move(key).is_err());
        }
    }

    #[cfg(not(feature = "skills-labor"))]
    #[test]
    fn labor_requires_opt_in() {
        assert!(generate_move("carry/FarPlace").is_err());
    }

    #[cfg(not(feature = "skills-yard"))]
    #[test]
    fn tools_require_opt_in() {
        assert!(generate_move("yard/Mop").is_err());
    }

    #[cfg(not(feature = "skills-actions"))]
    #[test]
    fn move_alone_excludes_actions() {
        assert!(generate_move("cover/EyeLine").is_err());
    }

    #[test]
    fn air_presets_require_opt_in_and_preserve_geometry() {
        for key in [
            "jump/Spring",
            "jump/DownHigh",
            "jump/ShortLeft",
            "cross/Creek",
            "climb/LadderWalk",
        ] {
            #[cfg(not(feature = "skills-air"))]
            assert!(generate_move(key).is_err());
            #[cfg(feature = "skills-air")]
            {
                let clip = generate_move(key).unwrap();
                let decoded = Motion::from_clip(&render_move(key, &[]).unwrap()).unwrap();
                assert_eq!(clip.motion.root, decoded.root);
                assert_eq!(clip.motion.local, decoded.local);
                assert_eq!(
                    !clip.extras.events.is_empty(),
                    key.starts_with("climb/"),
                    "{key}"
                );
                assert!(!clip.extras.props.is_empty(), "{key}");
            }
        }
    }

    #[test]
    fn traversal_presets_follow_the_feature_and_keep_contact_cues() {
        for (key, frames, events) in [
            ("vault/QuickRail", 220, 0),
            ("flight/AirFree", 245, 4),
            ("flight/EdgeHigh", 223, 4),
            ("flight/RailSwap", 240, 6),
            ("wallLand/QuickLight14", 268, 5),
            ("wallLand/StopSoft14", 280, 6),
            ("absorb/PressDrop14", 384, 6),
        ] {
            let generated = generate_move(key);
            if cfg!(feature = "skills-traversal") {
                let clip = generated.unwrap_or_else(|e| panic!("{key}: {e}"));
                assert_eq!(clip.motion.frames(), frames, "{key}");
                assert_eq!(clip.extras.events.len(), events, "{key}");
                if key == "absorb/PressDrop14" {
                    assert_eq!(clip.extras.events[5].seconds(), 4.398063507650046);
                }
                assert_eq!(
                    !clip.extras.props.is_empty(),
                    key != "wallLand/QuickLight14",
                    "{key}"
                );
            } else {
                assert!(generated.is_err(), "{key}");
            }
        }
    }

    #[test]
    fn prop_tracks_follow_the_body_clock_and_feature() {
        let pickup = [
            ("pick/Mid", 224, 6, 1),
            ("pass/Triplet", 318, 12, 3),
            ("along/BlueSwap14", 232, 10, 2),
            ("gather/ErrandMarket", 688, 16, 3),
            ("gather/ErrandAcross", 297, 10, 1),
        ];
        let interaction = [
            ("door/StopPalm", 231, 7, 1),
            ("door/FarLever", 247, 7, 2),
            ("threshold/PressGate14", 231, 7, 2),
            ("threshold/DrawSupport14", 399, 7, 2),
            ("drawer/Half", 366, 7, 2),
        ];
        for (cases, enabled) in [
            (pickup, cfg!(feature = "skills-pickup")),
            (interaction, cfg!(feature = "skills-interaction")),
        ] {
            for (key, frames, events, items) in cases {
                let generated = generate_move(key);
                if !enabled {
                    assert!(generated.is_err(), "{key}");
                    continue;
                }
                let clip = generated.unwrap_or_else(|e| panic!("{key}: {e}"));
                assert_eq!(clip.motion.frames(), frames, "{key}");
                assert_eq!(clip.extras.events.len(), events, "{key}");
                assert_eq!(clip.extras.props.len(), items + 1, "{key}");
                for prop in clip.extras.props {
                    if prop.name == "environment" {
                        assert_eq!(prop.xyz_xyzw.len(), 2);
                        assert!(prop.scale.is_none());
                    } else {
                        assert_eq!(prop.xyz_xyzw.len(), frames);
                        assert_eq!(prop.scale.unwrap().len(), frames);
                    }
                }
            }
        }
    }
}
