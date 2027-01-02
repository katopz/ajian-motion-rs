//! Two-handed drawer transfer. The moving handle, fruit, grip and departure
//! share a single gait clock, so a release never resets support or arm swing.
mod hands;
mod low;
mod scene;
pub(super) mod stations;

use low::{bend_shift, lower};
use stations::{errand, overhand, plant, Station};

use super::{
    action::{combine_rot, from_world, spine},
    kernels::combine,
    reach::joint_offset,
    signal::gradient,
    skill_force::bar_pose,
    skill_gaze::{angle_look, wrap, Look},
    skill_grip::wrist,
    skill_object::*,
    skill_pick::{pick_coefficients, pick_curves, reach_coords},
    skills::{normalize, Response},
    state::Col,
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, np_round, tr, Mat3, Vec3},
    rig::IDENTITY,
    scipy_interp::Pchip,
};
use serde_json::{json, Value};
use std::f64::consts::PI;

#[derive(serde::Deserialize)]
struct Params {
    height: f64,
    offset: f64,
    slide: f64,
    inset: f64,
    reach: f64,
    hand: String,
    turn: f64,
    shelf: f64,
    bowl_side: f64,
    bowl_front: f64,
    radius: f64,
    delay: f64,
    seed: f64,
    urgency: f64,
}

struct Slide {
    span: f64,
    progress: Pchip,
    pose: [Pchip; 5],
    bounds: [f64; 2],
}
impl Slide {
    fn new(p: &Params) -> Self {
        let m = group("slide");
        let h = ((p.height - 0.824) / 0.364).clamp(-1.4, 1.14);
        let factors = [1., h, h * h];
        let span = (combine(&factors, m.vec("duration"))[0] + 0.96 * (p.slide - 0.267))
            .clamp(0.363, 0.697)
            * 0.869
            / p.urgency;
        let grid = m.vec("grid");
        let field = combine(&factors, m.vec("body"));
        // Only lean, bank, waist, down and back enter the task solve.
        let pose = std::array::from_fn(|j| {
            let channel: Col = field.iter().skip(j).step_by(10).copied().collect();
            Pchip::new(grid, &channel)
        });
        let mut speed = combine(&factors, m.vec("travel"));
        let mut distance = 0.;
        for v in &mut speed {
            distance += v.max(0.);
            *v = distance;
        }
        let mut path = Vec::with_capacity(speed.len() + 1);
        path.push(0.);
        path.extend(speed.into_iter().map(|x| x / distance));
        Self {
            span,
            progress: Pchip::new(m.vec("step"), &path),
            pose,
            bounds: [grid[0], grid[grid.len() - 1]],
        }
    }
    fn sample(&self, u: f64) -> [f64; 5] {
        std::array::from_fn(|k| self.pose[k].eval(u.clamp(self.bounds[0], self.bounds[1])))
    }
}

struct Drawer {
    station: Station,
    p: Params,
    pull: Slide,
    s: f64,
    grab: f64,
    put: f64,
    opens: Vec3,
    handle: Vec<Vec3>,
    tray: Vec<Vec3>,
    fruit: Vec3,
    target: Vec3,
    progress: Col,
    lean: Col,
}
impl std::ops::Deref for Drawer {
    type Target = Station;
    fn deref(&self) -> &Station {
        &self.station
    }
}
impl std::ops::DerefMut for Drawer {
    fn deref_mut(&mut self) -> &mut Station {
        &mut self.station
    }
}
impl Drawer {
    fn stage(cfg: &Value) -> Result<Self, AjianError> {
        let p: Params =
            serde_json::from_value(cfg.clone()).map_err(|e| AjianError::Message(e.to_string()))?;
        let s = if p.hand == "right" { 1. } else { -1. };
        let pull = Slide::new(&p);
        let pre = (0.233 + 0.44 * (p.inset - 0.122)) / p.urgency + p.delay;
        let station = errand(
            cfg,
            pull.span + pre + 0.206 / p.urgency,
            p.turn * RAD,
            0.922 / p.urgency,
            p.turn.signum(),
            0.234,
        )?;
        let grab = station.c + pull.span + pre;
        let put = station.dest + 0.05 / p.urgency;
        let opens = add(station.first, [0., p.height, p.reach]);
        let progress: Col = station
            .t
            .iter()
            .map(|&t| {
                pull.progress
                    .eval(((t - station.c) / pull.span).clamp(0., 1.))
            })
            .collect();
        let handle: Vec<_> = progress
            .iter()
            .map(|v| add(opens, [s * p.offset, 0., -p.slide * v]))
            .collect();
        let tray = handle
            .iter()
            .map(|&x| add(x, [-s * p.offset, 0., 0.055]))
            .collect();
        let fruit = add(opens, [-s * 0.084, 0.027, -p.slide + 0.055 + p.inset]);
        let target = add(
            station.last,
            mv(
                &ry(station.target_angle),
                [-s * p.bowl_side, p.shelf + 0.022 + p.radius, p.bowl_front],
            ),
        );
        let lean = Vec::with_capacity(station.t.len());
        Ok(Self {
            station,
            p,
            pull,
            s,
            grab,
            put,
            opens,
            handle,
            tray,
            fruit,
            target,
            progress,
            lean,
        })
    }
    fn events(&self) -> Value {
        let stamps = [
            ("看向抽屉", self.c - 0.78 / self.p.urgency),
            ("握把", self.c),
            ("拉开", self.c + self.pull.span),
            ("取物", self.grab),
            ("随步转向", self.depart + 0.23),
            ("接步", self.step),
            ("放入碗中", self.put),
        ];
        Value::Array(
            stamps
                .into_iter()
                .map(|(name, t)| json!([name, np_round(t, 4)]))
                .collect(),
        )
    }
}

fn window(x: f64, b: f64, e: f64, c: f64, d: f64) -> f64 {
    smoother(x, b, e) * (1. - smoother(x, c, d))
}
fn pulse(x: f64, width: f64) -> f64 {
    (-(x / width).powi(2)).exp()
}

fn torso(drawer: &mut Drawer) {
    let a = &mut drawer.station;
    let p = &drawer.p;
    let s = drawer.s;
    let n = a.t.len();
    let low = limit(0.96 - p.height, -0.174, 0.349, 0.017);
    let drop = (0.045 + 0.4 * low).clamp(0.008, 0.215);
    let low2 = limit(0.986 - drawer.target[1], -0.141, 0.344, 0.02);
    let field = pick_coefficients(&reach_coords(drawer.target[1], 0.33, 0.49, 0.56, 0.));
    let depth = ease(p.reach, 0.464, 0.544) * ease(0.926 - p.height, 0.034, 0.289);
    let offer = mv(
        &ry(a.target_angle),
        [
            -s * (0.035 + 0.21 * (p.bowl_side - 0.139)),
            0.,
            0.008 - 0.082 * low2,
        ],
    );
    let dodge = 1. - ease(p.turn.abs(), 77., 90.);
    let [mut on, mut pelvis]: [Col; 2] = std::array::from_fn(|_| Vec::with_capacity(n));
    const BACK: [usize; 5] = [1, 2, 3, 6, 32];
    let mut motion: [Vec<Mat3>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut shoulders = Vec::with_capacity(n);
    for (i, &t) in a.t.iter().enumerate() {
        let h = a.h[i];
        let u = (t - a.c) * p.urgency;
        let q = (t - drawer.grab) * p.urgency;
        let w = (t - drawer.put) * p.urgency;
        let progress = (t - a.c) / drawer.pull.span;
        let [incline, bank, waist, down, back] = drawer.pull.sample(progress);
        let initial = window(u, -0.724, -0.055, 0.072, 0.626);
        let reach = window(q, -0.597, -0.021, 0.03, 0.578);
        let work = smoother(u, -0.694, -0.082) * (1. - smoother(q, 0.034, 0.614));
        let opened = smoother(u, -0.562, -0.072) * (1. - smoother(q, -0.196, 0.222));
        let leave = smoother(q, -0.12, 0.278) * (1. - smoother(t - a.step, 0.031, 0.501));
        let handoff = window(w, -0.752, -0.047, 0.007, 0.686);
        let z = limit(0.39 * incline + 0.201 + 0.722 * low, 0.066, 0.87, 0.019);
        let pitch = limit(
            z - 0.048 * ease(progress, 0.32, 1.1) - 0.044 + 0.038 * initial,
            0.052,
            0.829,
            0.033,
        );
        let replace = pick_curves(&field, (-w / 0.726).clamp(-1., 1.64));
        let placement = limit(0.281 + 0.909 * low2 + 0.31 * replace[4], 0.084, 0.777, 0.01);
        let lean = (pitch + 0.097 * pulse(q + 0.021, 0.21) - 0.037 * ease(u, 0.184, 0.497)) * work
            + placement * handoff;
        drawer.lean.push(lean);
        let level = limit(
            0.91 - 0.78 * drop - 0.22 * (0.91 - down),
            0.691,
            0.904,
            0.013,
        );
        let dy = (level - 0.902 + 0.027 * ease(u, 0.07, 0.481) - 0.033 * reach) * work
            + handoff * (-(0.022 + 0.407 * low2).clamp(0.009, 0.172) + 0.09 * replace[1]);
        let back = limit(0.56 * back - 0.032 - 0.107 * low, -0.117, 0.025, 0.015);
        let toward = (back + 0.026 * reach + 0.037 * depth * initial) * work;
        let lateral = s * (0.023 * initial - 0.024 * reach - 0.013 * work)
            - a.swing * (0.029 + 0.023 * ease(p.turn.abs(), 75., 118.)) * leave;
        a.root[i] = add(a.root[i], add([lateral, dy, toward], scale(offer, handoff)));
        let previous = |j: usize| {
            let x = mv(&a.pre[i][j], EX);
            wrap((-x[2]).atan2(x[0]) - h)
        };
        let swing = limit(
            s * 0.055 * work - 0.095 * s * initial
                + s * 0.054 * reach
                + a.target_angle * 0.132 * leave,
            -0.341,
            0.341,
            0.015,
        );
        let upper = s * (0.48 * limit(waist, -0.47, 0.44, 0.015) - 0.099) * opened
            + s * 0.256 * reach
            + 0.133 * a.target_angle * leave
            + (-s * limit(replace[5], -0.28, 0.18, 0.015) + s * 0.113) * handoff;
        let trunk = limit(upper, -0.509, 0.509, 0.021);
        let bend = limit(lean * 0.68 - 0.021, -0.064, 0.619, 0.017);
        let bank = s * limit(bank * 0.446, -0.147, 0.097, 0.015) * initial
            + s * (0.131 + 0.224 * low) * reach
            + s * (0.077 + 0.267 * low2) * handoff;
        let side = s * (0.038 * initial - 0.028 * reach - 0.044 * handoff);
        let engaged = work.max(handoff);
        let hip = mix(
            previous(1),
            previous(1) * 0.423 + swing + s * 0.063 * handoff,
            engaged,
        );
        pelvis.push(hip);
        on.push(engaged);
        let pose = spine(
            h,
            lean,
            bend,
            hip,
            trunk + 0.19 * previous(3),
            side * 0.398,
            bank,
            side,
            0.,
            0.,
            0.,
            0.,
        );
        for (col, j) in motion.iter_mut().zip(BACK) {
            col.push(pose[j]);
        }
        shoulders.push((opened, reach, handoff));
        let tuck = dodge * window(t - a.depart, -0.173, 0.337, 0.74, 1.24);
        let delta = expv(mv(
            &a.axes[i],
            [
                0.093 * handoff + 0.13 * tuck,
                0.,
                -s * (0.069 * handoff + 0.064 * tuck),
            ],
        ));
        let first = wrist(s) - 2;
        for rot in &mut a.r[i][first..first + 18] {
            *rot = mul_mat(&delta, rot);
        }
    }
    for (j, goal) in BACK.into_iter().zip(motion) {
        let start: Vec<_> = a.pre.iter().map(|r| r[j]).collect();
        for (row, rot) in a.r.iter_mut().zip(combine_rot(&start, &goal, &on)) {
            row[j] = rot;
        }
    }
    for (row, (opened, reach, handoff)) in a.r.iter_mut().zip(shoulders) {
        for sign in [-1., 1.] {
            let j = wrist(sign) - 3;
            let (active, lift) = if sign == s {
                (opened, -(0.048 + 0.187 * low) * opened)
            } else {
                (
                    0.923 * reach + handoff,
                    -(0.043 + 0.173 * low) * reach - (0.044 + 0.146 * low2) * handoff,
                )
            };
            row[j] = mul_mat(&row[j], &xyz(0., -0.188 * sign * active, lift * sign));
        }
    }
    plant(a, &on, &pelvis);
    gaze(drawer, &on);
}

fn gaze(drawer: &mut Drawer, on: &[f64]) {
    let a = &mut drawer.station;
    let p = &drawer.p;
    let offset = sub(drawer.fruit, add(drawer.opens, scale(EZ, 0.055 - p.slide)));
    let forward = mv(&ry(a.target_angle), [0., 0.336, 1.89]);
    let mut aim = Vec::with_capacity(a.t.len());
    let mut weight = Vec::with_capacity(a.t.len());
    let yaw = |x: Vec3| x[0].atan2(x[2]);
    for (i, &t) in a.t.iter().enumerate() {
        let u = (t - a.c) * p.urgency;
        let q = (t - drawer.grab) * p.urgency;
        let w = (t - drawer.put) * p.urgency;
        let pan = smoother(q, -0.067, 0.802);
        let look = smoother(w, -1.566, -0.612);
        let now = mix3(
            drawer.handle[i],
            add(drawer.tray[i], offset),
            smoother(u, -0.177, 0.435),
        );
        let after = mix3(add(a.root[i], forward), drawer.target, look);
        let eye = add(add(a.root[i], joint_offset(&a.r[i], 4)), scale(EY, 0.084));
        let near = unit(sub(now, eye));
        let far = unit(sub(after, eye));
        let az = yaw(near) + wrap(yaw(far) - yaw(near)) * pan;
        let tilt = mix((-near[1]).asin(), (-far[1]).asin(), pan);
        aim.push(add(
            eye,
            scale(mv(&mul_mat(&ry(az), &xyz(tilt, 0., 0.)), EZ), 0.869),
        ));
        weight.push(
            smoother(u, -1.047, -0.449)
                * (1. - 0.59 * pan * (1. - look))
                * (1. - smoother(w, 0.19, 0.852)),
        );
    }
    let prior: Col = on.iter().map(|x| 0.891 * x).collect();
    angle_look(
        &mut a.r,
        &a.pre,
        &a.root,
        &Look {
            t: &a.t,
            hz: a.hz,
            seed: a.gait.seed as f64,
            aim: &aim,
            weight: &weight,
            prior: &prior,
            span: 1.026,
            limit_down: 1.21,
        },
    );
}

pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    let mut a = Drawer::stage(cfg)?;
    if mode == "DrawShelf" {
        // The built-in close grasp relies on stance and arm clearance alone.
        // Separate clock, gaze and learned-support adjustments are disabled.
        if cfg["grasp"] != "close"
            || ["weight_shift", "head", "space", "support"]
                .iter()
                .any(|&k| cfg[k].as_f64() != Some(0.))
        {
            return Err(AjianError::Message("Unsupported low shelf controls".into()));
        }
        let before = a.root.clone();
        torso(&mut a);
        lower(&mut a, cfg);
        bend_shift(&mut a, cfg, &before);
    } else {
        torso(&mut a);
    }
    hands::handle(&mut a);
    let (center, orientation) = hands::transfer(&mut a, mode == "DrawShelf");
    let props = scene::props(&a, &center, &orientation);
    let mut rows = from_world(&a.root, &a.r);
    normalize(&mut rows)?;
    Ok(Response {
        rows,
        props,
        events: a.events(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fruit_follows_the_drawer_then_settles_in_the_bowl() {
        // Bowl centres and fruit heights sampled from the upstream clips.
        for (key, mode, bowl) in [
            ("drawer/Half", "Drawer", [2.632802, 0.804, 1.944578]),
            ("drawer/Hurry", "Drawer", [-2.366135, 0.804, 1.989669]),
            ("drawer/HighPlace", "Drawer", [-2.445788, 1.023, 1.68611]),
            (
                "threshold/DrawSupport14",
                "DrawShelf",
                [-2.484559, 0.818, 1.823484],
            ),
        ] {
            let cfg = &crate::presets::move_preset(key).unwrap()["params"];
            let clip = solve(mode, cfg).unwrap();
            let tray = clip.props["drawer"]["xyz_xyzw"].as_array().unwrap();
            let fruit = clip.props["tangerine"]["xyz_xyzw"].as_array().unwrap();
            let opened =
                (clip.events[2][1].as_f64().unwrap() * cfg["hz"].as_f64().unwrap()).ceil() as usize;
            let z = |v: &Value| v[2].as_f64().unwrap();
            let inset = cfg["inset"].as_f64().unwrap();
            let slide = cfg["slide"].as_f64().unwrap();
            assert!(
                tray.windows(2).all(|w| z(&w[1]) <= z(&w[0]) + 1e-9),
                "{key}"
            );
            assert!(
                (z(&tray[0]) - z(&tray[opened]) - slide).abs() < 1e-6,
                "{key}"
            );
            for i in 0..=opened {
                assert!(
                    (z(&fruit[i]) - z(&tray[i]) - inset).abs() < 1e-6,
                    "{key} sample {i}"
                );
            }
            for frame in fruit.iter().rev().take(3) {
                for (axis, expected) in bowl.iter().enumerate() {
                    assert!(
                        (frame[axis].as_f64().unwrap() - expected).abs() < 1e-6,
                        "{key} axis {axis}"
                    );
                }
            }
        }
    }
}
