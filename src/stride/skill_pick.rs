//! Standing one-handed pickup, placement and stow on the AC02 rig.
//! Canonicalize to a right-hand task, then mirror both body and prop.
mod arms;
mod path;
mod posture;
use super::{
    action::{combine_rot, from_world, legs_from_anchors, mirror, soften, spine, Anchor},
    kernels::{combine, combine_into},
    reach::{aim_joint, hand_orientation, joint_offset, wrist_cap},
    signal::{interp, interp3},
    skill_grip::{bend_pose, holding_point, orient_grip, shape_at, shape_transition, Shape},
    skill_low::{arms::pass_thigh, rocker},
    skill_object::{
        flat_room, object_motion, object_offset, object_tracks, stand_object, stand_table,
    },
    skill_station::standing,
    skills::{normalize, Response},
    state::{Col, Foot},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{dot3, logaddexp, mul_mat, mv, tr, Mat3, Vec3},
    rng::Generator,
};
use serde_json::{json, Value};
use std::f64::consts::PI;

#[derive(serde::Deserialize)]
struct Acquire {
    item: String,
    action: String,
    x: f64,
    z: f64,
    height: f64,
    radius: f64,
    size: f64,
    hand: String,
    pace: f64,
    urgency: f64,
    width: f64,
    stagger: f64,
    before: f64,
    after: f64,
    life: f64,
    hip_hinge: f64,
    seed: u64,
    hz: u64,
}

pub(super) fn reach_coords(
    height: f64,
    lateral: f64,
    near: f64,
    urgency: f64,
    low: f64,
) -> [f64; 18] {
    let z = ((height - 0.986) / 0.678).clamp(-1.36, 1.07);
    let [s, n, u, l] = [lateral, near, urgency, low].map(|v| v.clamp(0., 1.));
    [
        1.,
        z,
        s,
        n,
        u,
        l,
        z * z,
        z * s,
        z * n,
        s * n,
        u * s,
        u * z,
        u * n,
        s * l,
        l * z,
        z * z * s,
        z * s * n,
        l * z * s,
    ]
}
pub(super) fn reach_parameters(coords: &[f64; 18]) -> Col {
    combine(coords, group("pick_reach").vec("params"))
}
pub(super) fn pick_coefficients(coords: &[f64; 18]) -> Col {
    combine(coords, group("pick_reach").vec("curve"))
}
fn synthesis<const TERMS: usize, const CHANNELS: usize>(b: &[f64], phase: f64) -> [f64; CHANNELS] {
    let theta = phase.clamp(0., 1.) * PI;
    let terms: [f64; TERMS] = std::array::from_fn(|k| (theta * k as f64).cos());
    let mut row = [0.; CHANNELS];
    combine_into(&terms, b, &mut row);
    row
}
pub(super) fn pick_curves(coefficients: &[f64], u: f64) -> [f64; 36] {
    synthesis::<18, 36>(coefficients, (u + 1.) / 4.2)
}
fn shelf(y: f64, placing: bool) -> Col {
    let z = ((1.04 - y) / 0.68).clamp(-0.78, 1.089);
    let p = f64::from(placing);
    combine(
        &[1., z, 1., p, z * z, z, p * z, p, z * z, z * z * p],
        group("shelf").vec("weight"),
    )
}

fn window(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(t, a, b) * (1. - smoother(t, c, d))
}
fn wrap(t: f64) -> f64 {
    (t + PI).rem_euclid(2. * PI) - PI
}
fn joint(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|m| m[j]).collect()
}
fn place(r: &mut World, j: usize, rot: Vec<Mat3>) {
    for (frame, m) in r.iter_mut().zip(rot) {
        frame[j] = m;
    }
}
fn relative(old: &[Mat3; 87], new: &mut [Mat3; 87], j: usize) {
    let p = body().par[j] as usize;
    new[j] = mul_mat(&mul_mat(&new[p], &tr(&old[p])), &old[j]);
}

struct Plan {
    p: Acquire,
    hz: f64,
    sign: f64,
    vessel: bool,
    placing: bool,
    stow: bool,
    height: f64,
    offset: f64,
    goal: Vec3,
    az: f64,
    high: f64,
    side: f64,
    near: f64,
    /// How far the target sits below the waist, then below the knee.
    down: f64,
    floor: f64,
    /// Length of the supporting step and its blend weight.
    step: f64,
    far: f64,
    reach: f64,
    query: [f64; 18],
    given: Col,
    t: Col,
    on: f64,
    c: f64,
    d: f64,
    back: f64,
    extra: f64,
    rate: f64,
    grasp: usize,
    fields: Vec<Sample>,
    pre: World,
    root: Vec<Vec3>,
    feet: [Foot; 2],
}
struct Sample {
    dt: f64,
    u: f64,
    q: [f64; 36],
    shelf: [f64; 15],
    active: f64,
    decay: f64,
    chest: f64,
    legs: f64,
    hips: f64,
    body: f64,
}
impl Sample {
    fn drive(dt: f64, d: f64, b: f64, lag: f64, up: f64, down: f64) -> f64 {
        window(dt - lag, -d * up, 0.092 * d, -0.024 * b, b * down)
    }
}
impl Plan {
    fn new(p: Acquire) -> Result<Self, AjianError> {
        let sign = if p.hand == "left" || p.hand == "auto" && p.x < 0. {
            -1.
        } else {
            1.
        };
        let vessel = matches!(p.item.as_str(), "cup" | "bottle");
        let height = if !vessel {
            2. * p.radius
        } else if p.size > 0. {
            p.size
        } else if p.item == "cup" {
            0.119
        } else {
            0.192
        };
        let offset = object_offset(&p.item, p.radius, height);
        let y = p.height + offset;
        let goal = [p.x * sign, y, p.z];
        let az = goal[0].atan2(goal[2]);
        let high = ease(y, 1.097, 1.513);
        let side = ease(az, 0.184, 1.43);
        let reach = (goal[0] - 0.107).hypot(goal[2] - 0.023) + 0.042 * side;
        let near = 1. - ease(reach, 0.368, 0.576);
        let down = ease(0.937 - y, 0., 0.728);
        let floor = ease(0.563 - y, 0., 0.451);
        let query = reach_coords(y.clamp(0.36, 1.61), side, near, p.urgency, 0.);
        let given = reach_parameters(&query);
        let placing = p.action == "put";
        let stow = p.action == "stow";
        let hz = p.hz as f64;
        // Nothing built in reaches the floor. There the knee has to make way
        // for the arm, so refuse rather than let them cross.
        if floor >= 0.047 {
            return Err(AjianError::Message(
                "Pickup from the floor is not ported".into(),
            ));
        }
        let dist = reach
            - (0.449 + 0.051 * down - 0.026 * high - 0.067 * floor + 0.043 * side
                - 0.009 * f64::from(vessel))
            - 0.358 * p.stagger;
        let step = (0.027 + (1.004 * dist).max(0.) + 0.268 * given[7]) * ease(dist, -0.023, 0.119)
            + 0.017 * ease(dist + 0.236 * p.urgency, 0.068, 0.282);
        let step = if step < 0.049 { 0. } else { step.min(0.483) };
        let far = ease(step, 0.04, 0.367);
        let base = 0.558
            + 0.068 * f64::from(placing)
            + 0.052 * f64::from(stow)
            + 0.176 * far
            + 0.054 * side
            + 0.183 * high
            + 0.232 * down
            + 0.371 * floor;
        let rate = p.pace * (1. + 0.257 * p.urgency);
        let back = (0.604
            + 0.224 * far
            + 0.251 * down
            + 0.258 * floor
            + 0.131 * f64::from(placing)
            + 0.169 * high)
            / rate;
        let on = (hz * p.before).round_ties_even() / hz;
        let grasp = (hz * (on + base / rate)).round_ties_even() as usize;
        let c = grasp as f64 / hz;
        let d = c - on;
        let extra = if stow { 0.932 + 0.225 * far } else { 0.217 } / rate;
        let (base, feet) = standing(
            &json!({"seconds":c+back+extra+p.after,"hz":p.hz,"seed":p.seed,
        "life":p.life*0.787,"stance":p.width,"stagger":p.stagger,"support":-0.011}),
        )?;
        let t = base.a.t;
        let mut rng = Generator::from_seed(p.seed);
        let variation: [f64; 5] =
            std::array::from_fn(|_| rng.standard_normal().clamp(-0.879, 0.879) * p.life * 0.209);
        let mut coeff = pick_coefficients(&query);
        combine_into(&variation, group("pick_reach").vec("modes"), &mut coeff);
        let level = shelf(y, placing);
        let fields = t
            .iter()
            .map(|time| {
                let dt = time - c;
                let (u, us) = if dt < 0. {
                    (dt / d, dt / (d + 0.061))
                } else {
                    (dt / (0.739 * back), dt / back)
                };
                let mut body =
                    smoother(dt, -1.337 * d, -0.811 * d) * (1. - smoother(u, 1.026, 1.977));
                if stow {
                    body = body.max(window(dt, 0., 0.469 * back, 0.982 * back, 1.964 * back));
                }
                Sample {
                    dt,
                    u,
                    q: pick_curves(&coeff, u),
                    shelf: synthesis::<16, 15>(&level, (us + 1.) / 2.51),
                    active: window(us, -1.141, -0.462, 0.287, 1.26),
                    decay: window(dt, -1.13 * d, -0.81 * d, 0.859 * back, 1.348 * back),
                    chest: Sample::drive(dt, d, back, 0.004, 1.039, 1.012),
                    legs: Sample::drive(dt, d, back, 0.012, 1.107, 1.178),
                    hips: Sample::drive(dt, d, back, 0.104 * back, 1.098, 1.103),
                    body,
                }
            })
            .collect();
        Ok(Self {
            p,
            hz,
            sign,
            vessel,
            placing,
            stow,
            height,
            offset,
            goal,
            az,
            high,
            side,
            near,
            down,
            floor,
            step,
            far,
            reach,
            query,
            given,
            t,
            on,
            c,
            d,
            back,
            extra,
            rate,
            grasp,
            fields,
            pre: base.r,
            root: base.a.root,
            feet,
        })
    }
    fn events(&self) -> Value {
        let mut events = vec![
            ("看向目标", (self.on - 0.26 - 0.12 * self.high).max(0.)),
            (
                if self.placing { "送出" } else { "伸手" },
                (self.on - 0.124 * self.high).max(0.016),
            ),
        ];
        if self.step > 0.041 {
            events.push(("补步", self.on + 0.071 * self.d));
        }
        events.push((if self.placing { "放下" } else { "拾起" }, self.c));
        events.push((
            if self.placing { "离手" } else { "回收" },
            self.c + 0.233 * self.back,
        ));
        if self.stow {
            events.push(("收到腰侧", self.c + 1.065 * self.back));
        }
        events.push(("回稳", self.c + self.back + self.extra));
        events.sort_by(|a, b| a.1.total_cmp(&b.1));
        json!(events)
    }
    /// Progress of the supporting foot, out and back.
    fn swing(&self, dt: f64) -> (f64, f64) {
        (
            lin(dt, -1.166 * self.d + 0.015, -0.224 * self.d),
            lin(dt, 0.456 * self.back, 1.157 * self.back),
        )
    }
    fn inset(&self) -> f64 {
        self.p.radius + 0.013 + 0.05 * ease(self.p.x.hypot(self.p.z), 0.367, 0.562)
    }
}

struct Body {
    root: Vec<Vec3>,
    r: World,
}
struct Target {
    /// Where the wrist has to be for the grip to meet the object.
    tip: Vec3,
    heading: f64,
    slope: f64,
    origin: Vec3,
}
pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = serde_json::from_value(cfg.clone()).map_err(|e| AjianError::Message(e.to_string()))?;
    let a = Plan::new(p)?;
    let guide: Vec<_> = a.fields.iter().map(|f| arms::guide(&a, f)).collect();
    let (mut body, target) = posture::reach(&a, guide[a.grasp]);
    arms::free_arm(&a, &mut body);
    let path = path::trajectory(&a, &body, &target);
    let shapes = arms::take(&a, &mut body, &guide, &target, &path);
    posture::attention(&a, &mut body, &path);
    let props = path::objects(&a, &body, &shapes);
    let mut rows = from_world(&body.root, &body.r);
    normalize(&mut rows)?;
    if a.sign < 0. {
        rows = mirror(&rows);
    }
    Ok(Response {
        rows,
        events: a.events(),
        props,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_tracks_contact_the_shelf_and_hide_only_after_stowing() {
        // Object centre at the transfer cue in the reference engine. The
        // blended handover deliberately permits a submillimetre displacement.
        for (key, frames, contact, goal) in [
            ("pick/Put", 191, 73, [0.108033, 1.005959, 0.42399]),
            ("pick/Upright", 181, 70, [0.133239, 0.971152, 0.250067]),
            ("pick/ReachUp", 198, 79, [-0.231104, 1.4281, 0.309724]),
            ("pick/Mid", 224, 72, [0.071212, 0.950257, 0.493685]),
            // Below the waist, and far enough to the side to need a step.
            ("pick/Low", 194, 76, [0.119093, 0.562372, 0.512792]),
            ("pick/Lateral", 234, 78, [0.642283, 1.168237, -0.085963]),
        ] {
            let cfg = &crate::presets::move_preset(key).unwrap()["params"];
            let out = solve(cfg).unwrap();
            assert_eq!(out.rows.len(), frames, "{key}");
            let cue = if cfg["action"] == "put" {
                "放下"
            } else {
                "拾起"
            };
            let at = json!([cue, contact as f64 / cfg["hz"].as_f64().unwrap()]);
            let events = out.events.as_array().unwrap();
            assert!(events.contains(&at), "{key}: {events:?}");
            let stepped = events.iter().any(|e| e[0] == "补步");
            assert_eq!(stepped, key == "pick/Lateral", "{key}");
            let item = &out.props["拾取物"];
            let positions = item["xyz_xyzw"].as_array().unwrap();
            let scale = item["scale"].as_array().unwrap();
            assert_eq!(positions.len(), frames);
            assert_eq!(scale.len(), frames);
            let pos: Vec3 = std::array::from_fn(|i| positions[contact][i].as_f64().unwrap());
            assert_eq!(pos, goal, "{key}");
            let visible = match key {
                "pick/Lateral" => 118,
                _ if cfg["action"] == "stow" => 109,
                _ => frames,
            };
            for (i, row) in scale.iter().enumerate() {
                let size = if i < visible { 1. } else { 0. };
                assert_eq!(row, &json!([size, size, size]), "{key} frame {i}");
            }
        }
    }
}
