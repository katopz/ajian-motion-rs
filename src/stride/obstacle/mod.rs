//! Beams, doorways, walls and shelves.
use super::{refuse, skills::Response, vectors::PI2, weights::Group};
use crate::format::AjianError;
use serde_json::{json, Value};

mod gate_clear;
mod wall_drop;
mod wall_signal;
mod wall_walk;

fn wrap(x: f64) -> f64 {
    (x + PI2 / 2.).rem_euclid(PI2) - PI2 / 2.
}

/// A cue and its time in seconds.
type Cue = (&'static str, f64);

fn cues(list: &[Cue]) -> Value {
    list.iter().map(|(name, t)| json!([name, t])).collect()
}

/// `((x - mu) / sd) @ w`, one value per column of the row-major `w`.
fn regress(net: &Group, x: &[f64], [mu, sd, w]: [&str; 3]) -> Vec<f64> {
    let (mu, sd, w) = (net.vec(mu), net.vec(sd), net.vec(w));
    let width = w.len() / x.len();
    (0..width)
        .map(|c| {
            (0..x.len())
                .map(|i| (x[i] - mu[i]) / sd[i] * w[i * width + c])
                .sum()
        })
        .collect()
}

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let (mode, cfg) = (&preset["mode"], &preset["params"]);
    match mode.as_str().unwrap_or_default() {
        "WallWalk" => {
            let wall = wall_walk::leave(cfg)?;
            Ok(Response {
                events: cues(&wall.cues),
                rows: wall.rows,
                props: json!({}),
            })
        }
        "Entry" => gate_clear::solve(cfg),
        "SoftWall" => wall_drop::solve(cfg),
        _ => refuse(format!("Unsupported controller: {key} {mode}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(key: &str) -> Response {
        solve(key, crate::presets::move_preset(key).unwrap()).unwrap()
    }

    #[test]
    fn leaving_a_wall_keeps_the_original_cues() {
        let clip = clip("wallWalk/HighWall14");
        assert_eq!(clip.rows.len(), 600);
        assert_eq!(
            clip.events,
            json!([
                ["准备离墙", 0.7877709195404826],
                ["转移重心", 1.3092297648679199],
                ["迈步", 1.6],
                ["第一步落地", 2.1],
                ["接回行走", 2.385171141468501],
                ["临近终点", 3.9929062236577506]
            ])
        );
        assert_eq!(clip.props, json!({}));
    }

    #[test]
    fn a_doorway_pass_stands_in_its_own_wall() {
        let clip = clip("entry/DropHigh14");
        assert_eq!(clip.rows.len(), 600);
        assert_eq!(clip.events[2], json!(["迈步", 1.6]));
        let wall = &clip.props["environment"]["parts"][8];
        let z = wall["c"][2].as_f64().unwrap();
        assert!((z + 0.438342).abs() < 1e-6, "{z}");
    }

    #[test]
    fn an_unknown_controller_is_refused() {
        let preset = json!({"mode": "Trampoline", "params": {}});
        assert!(solve("entry/Nowhere", &preset).is_err());
    }
}
