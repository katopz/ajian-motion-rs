//! Step aside to let someone pass, then walk back to the line. The bearing is
//! planned over distance before the feet are solved.
use crate::{
    format::AjianError,
    linalg::mv,
    stride::{field, refuse, skill_exit, skill_station::step_aside, skills::Response, vectors::*},
};
use serde_json::{json, Value};

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let get = |key, default| field(cfg, key, default);
    let (distance, heading) = (get("distance", 0.48), get("heading", 0.));
    let (clear, trail) = (get("clear_after", 0.415), get("trail", 0.318));
    let forward = get("forward", 3.061);
    let cross = get("return_to", 0.) - distance;
    let span = forward - clear - trail;
    if !(1.5..=9.).contains(&forward)
        || !(0.156..=1.5).contains(&distance.abs())
        || !(0.0..=1.3).contains(&trail)
        || !(0.0..=2.4).contains(&clear)
        || trail + clear >= forward - 0.71
        || cross == 0.
        || cross.abs() > 0.44 * span
        || get("turn", 0.) != 0.
    {
        return refuse("Specify a reachable line and use turn=0. Increase forward when the return is too short.");
    }
    let (length, bearing) = line(cross, forward, clear, trail, heading);
    let (rows, peak) = step_aside(cfg)?;
    let (rows, rate) = skill_exit::join(cfg, rows, peak, length, bearing)?;
    let back = ry(-heading * RAD);
    let progress: Vec<f64> = rows
        .iter()
        .map(|row| mv(&back, [row[0], row[1], row[2]])[2])
        .collect();
    let when = |at: f64| {
        let gap = |i: usize| (progress[i] - at).abs();
        let first = (1..rows.len()).fold(0, |best, i| if gap(i) < gap(best) { i } else { best });
        first as f64 * (1. / get("hz", 60.))
    };
    let events = json!([
        ["迈向侧方", peak],
        ["让开", peak + 0.42 * rate],
        ["开始回线", when(clear)],
        ["回到原路", when(forward - trail)]
    ]);
    Ok(Response {
        rows,
        events,
        props: json!({}),
    })
}

/// Length of the curve back to the line, and its bearing over that length.
fn line(cross: f64, forward: f64, clear: f64, trail: f64, heading: f64) -> (f64, Value) {
    let f = |i: usize| {
        if i == 240 {
            forward
        } else {
            i as f64 * (forward / 240.)
        }
    };
    let part = |i| lin(f(i), clear, forward - trail);
    let x = |i| cross * smoother(part(i), 0., 1.);
    let mut dist = vec![0.; 241];
    for i in 1..241 {
        dist[i] = dist[i - 1] + (x(i) - x(i - 1)).hypot(f(i) - f(i - 1));
    }
    let bearing: Vec<[f64; 2]> = (0..241)
        .step_by(4)
        .map(|i| {
            let v: f64 = part(i);
            let slope = cross * 30. * (v * v) * ((v - 1.) * (v - 1.)) / (forward - trail - clear);
            [dist[i] / dist[240], heading + slope.atan() / RAD]
        })
        .collect();
    (dist[240], json!(bearing))
}
