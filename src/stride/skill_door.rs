//! Swing a hinged door on the unmodified gait clock. The latch and door
//! rotate about separate axes and the hand follows their world positions.
use super::{
    action::{combine_rot, from_world, soften},
    changes, course, field, reach,
    signal::interp,
    skill_force,
    skill_grip::wrist,
    skill_object,
    skill_pass::Body,
    skill_route,
    skills::{normalize, Response},
    state::{Col, Course},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
    rig::IDENTITY,
    scipy_interp::cubic_spline_not_a_knot,
};
use serde_json::{json, Value};
use std::f64::consts::PI;

mod motion;

struct Door {
    body: Body,
    width: f64,
    speed: f64,
    lever: bool,
    side: f64,
    sign: f64,
    crossing: f64,
    radius: f64,
    high: f64,
    hinge: Vec3,
    threshold: f64,
    index: usize,
    contact: f64,
    rate: f64,
    end: f64,
    brake: Option<f64>,
    start: f64,
    turn: Vec<Mat3>,
    hub: Vec<Vec3>,
    bar: Vec<Mat3>,
    goal: Vec<Vec3>,
}

fn arrive_still(cfg: &Value, c: f64) -> Result<(Body, f64), AjianError> {
    let speed = field(cfg, "speed", 1.456);
    let spec = Course {
        levels: vec![],
        turns: vec![],
        sharp: 0.5,
        stance: 0.182,
        pickup: 1.,
        brake: 1.151,
        readiness: 0.55,
    };
    let ramp = course::ramp(&spec, speed, 0., 0.);
    let dwell = c - ramp.t1 * (0.536 + 0.057 * ease(speed, 0.775, 1.478));
    let brake = ramp.t1 + dwell;
    let rest = field(cfg, "duration", 3.826) - brake;
    let mut settings = cfg.clone();
    settings["brake"] = json!(spec.brake);
    settings["readiness"] = json!(spec.readiness);
    settings["levels"] = json!([[speed, dwell], [0., rest]]);
    let solved = changes::finish(skill_route::course_state(&settings)?);
    let w = solved.a.window;
    let mut a = Body::default();
    a.hz = solved.a.p.hz;
    a.t = solved.a.t[w.clone()].to_vec();
    a.heading = solved.a.heading[w.clone()].to_vec();
    a.axes = a.heading.iter().copied().map(ry).collect();
    a.path = solved.a.path[w.clone()].to_vec();
    a.root = solved.a.root[w.clone()].to_vec();
    a.pre = solved.r[w].to_vec();
    a.r = a.pre.clone();
    Ok((a, brake))
}
fn open_clock(cfg: &Value) -> Result<Door, AjianError> {
    let hz = field(cfg, "hz", 60.);
    let index = (field(cfg, "reach_at", 1.412) * hz).round_ties_even() as usize;
    let contact = index as f64 / hz;
    let speed = field(cfg, "speed", 1.456);
    let mut rate = (0.46 + 0.366 * speed).clamp(0.74, 1.264);
    let stop = cfg["finish"] == "stop";
    let (body, brake) = if stop {
        rate *= 0.824;
        let (body, brake) = arrive_still(cfg, contact)?;
        (body, Some(brake))
    } else {
        let mut settings = cfg.clone();
        let duration = field(cfg, "duration", 3.826);
        let (entry, depart) = (field(cfg, "entry", 0.), field(cfg, "depart", 0.));
        settings["gait"] = json!("walk");
        settings["seconds"] = json!(duration);
        settings["angles"] = if entry != 0. || depart != 0. {
            json!([
                [0., entry],
                [contact - 0.833, entry],
                [contact + 0.123, 0.],
                [contact + 0.862, 0.],
                [(contact + 1.566).min(duration - 0.1), depart],
                [duration, depart]
            ])
        } else {
            json!([])
        };
        settings["speeds"] = json!([]);
        (Body::new(&settings)?.0, None)
    };
    let lever = cfg["kind"] == "lever";
    let side = if cfg["hand"] == "right" { 1. } else { -1. };
    let crossing = f64::from(cfg["latch"] == "opposite");
    let sign = side * (1. - 2. * crossing);
    let width = field(cfg, "width", 1.013);
    let height = field(cfg, "height", 0.984);
    let (radius, high, dist, mut delay, mut release) = if lever {
        let reach = 0.411 - 0.067 * (height - 0.986).abs() / 0.27 - 0.062 * crossing;
        (
            width - 0.196,
            height,
            reach + 0.087 - if stop { 0.062 + 0.027 * crossing } else { 0. },
            0.023,
            0.601 + 0.167 * crossing,
        )
    } else {
        let high = height.max(1.053);
        let reach = 0.362 - 0.06 * crossing + 0.254 * (high - 1.197);
        (
            width - 0.192,
            high,
            reach + 0.027 - if stop { 0.017 } else { 0. },
            -0.025,
            0.356,
        )
    };
    let threshold = body.path[index][2] + dist;
    let hinge = [
        body.path[index][0] + sign * field(cfg, "offset", 0.19) - sign * radius,
        0.,
        threshold,
    ];
    let t = &body.t;
    let drive = if stop {
        let left = (body.path[t.len() - 1][2] - body.path[index][2]).clamp(0.09, 0.33);
        let spare = if lever {
            0.111 - 0.056 * crossing - 0.037 * ease(1.062 - high, 0.051, 0.176)
        } else {
            0.143 - 0.033 * crossing
        };
        release = release.min((spare + left * 0.835) / radius);
        delay = if lever { 0.009 } else { 0. };
        0.674 + 0.328 * (speed - 1.14) + 0.485 * (left - 0.16)
    } else {
        speed
    };
    let ramp = if lever { 0.211 } else { 0.153 };
    let max_angle = field(cfg, "open_angle", 91.) * RAD;
    let opening: Col = t
        .iter()
        .map(|&time| {
            let travel = ((time - contact) * drive - delay) / radius;
            let v = lin(travel, -0.024, ramp - 0.024);
            let take_up = (2.5 - 3. * v + v * v) * v.powi(4) * ramp;
            let advance = take_up + (travel + 0.024 - ramp).max(0.);
            let angle = advance * 1.233 - 0.171 * softplus((advance * 1.233 - max_angle) / 0.171);
            angle.max(0.) + 0.026 * (-((travel - 1.847) / 0.29).powi(2)).exp()
        })
        .collect();
    let old_end = angle_time(release, &opening, t);
    let drop = (0.057 + 0.013 * crossing + 0.031 * (1. - speed / 1.52)).clamp(0.052, 0.077);
    let arm: Col = t
        .iter()
        .map(|&time| {
            let u = (time - contact) * rate;
            sign * (drop / 0.126).asin()
                * smoother(u, -0.046, 0.214)
                * (1. - smoother(time, old_end - 0.12 / rate, old_end + 0.158 / rate))
        })
        .collect();
    // A heavy gate lags the wrist. Invert the same delayed clock for the
    // release time, so the hand remains on the moving lever until it lets go.
    let gain = field(cfg, "resistance", 0.)
        * (1. - 0.25 * crossing)
        * (1. - 0.244 * ease(speed, 1.05, 1.74));
    let (angles, end, start) = if gain > 0. {
        let lag = if lever { 0.057 } else { 0.043 };
        let travel: Col = t
            .iter()
            .map(|&time| {
                let u = (time - contact) * rate;
                time - lag * gain * smoother(u, -0.121, 0.107) * (1. - smoother(u, 0.202, 0.749))
            })
            .collect();
        if travel.windows(2).any(|w| w[1] < w[0]) {
            return Err(AjianError::Arithmetic("Hinge delay exceeds travel"));
        }
        let angles: Col = travel.iter().map(|&x| interp(x, t, &opening)).collect();
        let start = angle_time(0.021, &angles, t);
        (angles, interp(old_end, &travel, t), start)
    } else {
        (opening, old_end, contact + 0.074 / rate)
    };
    let n = t.len();
    let mut turn = Vec::with_capacity(n);
    let mut hub = Vec::with_capacity(n);
    let mut bar = Vec::with_capacity(n);
    let mut goal = Vec::with_capacity(n);
    for (i, &time) in t.iter().enumerate() {
        let rot = ry(-sign * angles[i]);
        let pivot = add(hinge, mv(&rot, [sign * (radius + 0.126), high, -0.092]));
        let late = smoother((time - contact) * rate, 0.091, 0.32);
        let droop = if gain > 0. {
            interp(time - (end - old_end) * late, t, &arm)
        } else {
            arm[i]
        };
        let handle = mul_mat(&rot, &xyz(0., 0., droop));
        let point = if lever {
            add(pivot, mv(&handle, scale(EX, -sign * 0.126)))
        } else {
            add(hinge, mv(&rot, [sign * radius, high, -0.043]))
        };
        turn.push(rot);
        hub.push(pivot);
        bar.push(handle);
        goal.push(point);
    }
    Ok(Door {
        body,
        width,
        speed,
        lever,
        side,
        sign,
        crossing,
        radius,
        high,
        hinge,
        threshold,
        index,
        contact,
        rate,
        end,
        brake,
        start,
        turn,
        hub,
        bar,
        goal,
    })
}
fn angle_time(angle: f64, opening: &[f64], t: &[f64]) -> f64 {
    let mut high = 0_f64;
    let increasing: Col = opening
        .iter()
        .map(|&x| {
            high = high.max(x);
            high
        })
        .collect();
    interp(angle, &increasing, t)
}

fn props(d: &Door) -> Value {
    use skill_object::{
        box_part, cylinder, flat_room, object_motion, object_tracks, place_parts, BROWN, DEEP,
        GOLD, WOOD,
    };
    let (w, s) = (d.width, d.sign);
    let teal = [0.201, 0.489, 0.465];
    let mut parts = Vec::with_capacity(15);
    let panel = |x: f64, y, z, size, rgb| box_part([x * s, y, z], size, rgb);
    for x in [0.052, w - 0.052] {
        parts.push(panel(x, 1.013, 0., [0.103, 2.01, 0.052], teal));
    }
    for (y, h) in [(0.094, 0.165), (0.935, 0.104), (1.97, 0.103)] {
        parts.push(panel(0.5 * w, y, 0., [w - 0.185, h, 0.057], teal));
    }
    parts.extend([
        panel(
            0.5 * w,
            0.51,
            0.,
            [w - 0.204, 0.742, 0.043],
            [0.159, 0.412, 0.401],
        ),
        panel(0.5 * w, 0.527, -0.024, [w - 0.302, 0.618, 0.016], teal),
        panel(0.5 * w, 1.44, 0., [0.042, 0.905, 0.036], teal),
        panel(
            0.5 * w,
            1.538,
            0.,
            [w - 0.188, 0.048, 0.037],
            [0.368, 0.631, 0.572],
        ),
        panel(0.5 * w, 1.03, 0., [w - 0.188, 0.117, 0.035], teal),
    ]);
    for y in [0.216, 1.765] {
        parts.push(panel(0.041, y, 0., [0.057, 0.172, 0.079], GOLD));
    }
    if d.lever {
        let spin = Some(xyz(0.5 * PI, 0., 0.));
        parts.extend([
            panel(w - 0.07, d.high, -0.032, [0.106, 0.231, 0.014], DEEP),
            cylinder(
                [s * (w - 0.07), d.high, -0.058],
                0.034,
                0.063,
                GOLD,
                spin,
                26,
            ),
            cylinder(
                [s * (w - 0.07), d.high - 0.079, -0.042],
                0.019,
                0.018,
                GOLD,
                spin,
                26,
            ),
        ]);
    } else {
        parts.extend([
            panel(d.radius, 1.268, 0., [0.193, 0.541, 0.061], teal),
            panel(
                d.radius,
                d.high,
                -0.029,
                [0.151, 0.312, 0.026],
                [0.934, 0.686, 0.366],
            ),
        ]);
    }
    let a = &d.body;
    let mut blocks = flat_room(-1.582, a.root[a.t.len() - 1][2] + 1.586, 6.4);
    let mut outer = Vec::with_capacity(6);
    for x in [-0.048, w + 0.048] {
        outer.push(panel(x, 1.064, 0., [0.087, 2.128, 0.126], WOOD));
        outer.push(panel(x, 0.067, 0., [0.118, 0.134, 0.151], BROWN));
    }
    outer.extend([
        panel(0.5 * w, 2.093, 0., [w + 0.216, 0.099, 0.161], WOOD),
        panel(0.5 * w, 2.153, 0., [w + 0.244, 0.026, 0.173], BROWN),
    ]);
    blocks.extend(place_parts(d.hinge, IDENTITY, outer));
    let mut objects = vec![object_motion(
        "门扇",
        &a.t,
        &[d.hinge],
        &d.turn,
        parts,
        None,
        None,
    )];
    if d.lever {
        let spin = Some(xyz(0., 0., 0.5 * PI));
        let cap = vec![
            cylinder([-s * 0.091, 0., 0.], 0.016, 0.215, GOLD, spin, 26),
            cylinder([-s * 0.19, 0., 0.], 0.018, 0.028, BROWN, spin, 26),
        ];
        objects.push(object_motion("把手", &a.t, &d.hub, &d.bar, cap, None, None));
    }
    object_tracks(&objects, blocks, a.hz, a.t.len())
}
fn events(d: &Door) -> Value {
    let c = d.contact;
    let crossing = if let Some(brake) = d.brake {
        ("站稳", brake)
    } else {
        let nearest = d
            .body
            .root
            .iter()
            .enumerate()
            .min_by(|(_, x), (_, y)| {
                (x[2] - d.threshold)
                    .abs()
                    .total_cmp(&(y[2] - d.threshold).abs())
            })
            .expect("nonempty door gait")
            .0;
        ("进门", d.body.t[nearest])
    };
    let mut events = [
        ("看向门", (c - 0.763 / d.rate).max(0.)),
        ("抬手", c - 0.461 / d.rate),
        (if d.lever { "压把手" } else { "掌推" }, c),
        ("门扇转动", d.start),
        crossing,
        ("松手", d.end),
        (
            if d.brake.is_some() {
                "自然落手"
            } else {
                "恢复摆臂"
            },
            d.end + 0.536 / d.rate,
        ),
    ];
    events.sort_by(|x, y| x.1.total_cmp(&y.1));
    json!(events)
}
pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    let mut d = open_clock(cfg)?;
    let effort = if mode == "PressGate" {
        field(cfg, "lead", 0.74)
    } else {
        0.
    };
    motion::animate(&mut d, effort);
    let mut rows = from_world(&d.body.root, &d.body.r);
    normalize(&mut rows)?;
    Ok(Response {
        rows,
        props: props(&d),
        events: events(&d),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_load_delays_release_without_retiming_the_stride() {
        let preset = crate::presets::move_preset("threshold/PressGate14").unwrap();
        let mut params = preset["params"].clone();
        let loaded = open_clock(&params).unwrap();
        params["resistance"] = json!(0.);
        let free = open_clock(&params).unwrap();
        assert_eq!(free.body.root, loaded.body.root);
        assert_eq!(free.contact, loaded.contact);
        assert!(loaded.end > free.end);
        assert_eq!(loaded.end, 1.789837503295929);
        for ((&goal, hub), bar) in loaded.goal.iter().zip(&loaded.hub).zip(&loaded.bar) {
            assert!(
                length(sub(
                    sub(goal, *hub),
                    mv(bar, scale(EX, -loaded.sign * 0.126))
                )) < 1e-12
            );
        }
    }
}
