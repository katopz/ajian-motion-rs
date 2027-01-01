//! Balance responses from a standing stance or a moving gait.
pub(super) mod brake;
pub(super) mod directed;
use super::{
    action::*,
    feet::rocker,
    field,
    kernels::{combine as project, combine_into},
    pose,
    reach::*,
    refuse,
    signal::{integrate, interp, interp3},
    skill_misstep, skill_station,
    skills::Response,
    state::{world, Col, Gait},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3},
    rng::Generator,
};
use serde_json::{json, Value};
use std::f64::consts::PI;

pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    if mode == "RecoverDirected" {
        return directed::solve(cfg);
    }
    let plan = Plan::new(cfg)?;
    let (idle, feet) = skill_station::standing(&plan.idle)?;
    let rows = idle.rows();
    let (_, mut quiet) = fk(&rows);
    let mut root = Vec::with_capacity(rows.len());
    for (i, (row, r)) in rows.iter().zip(&mut quiet).enumerate() {
        let turn = ry(plan.heading[i]);
        for &j in &body().ids {
            if j != 0 {
                r[j] = mul_mat(&turn, &r[j]);
            }
        }
        root.push(add(
            turned(&turn, row[0], row[1], row[2]),
            scale(plan.goal, plan.ramp[i]),
        ));
    }
    let anchors = std::array::from_fn(|i| plan.foot(2. * i as f64 - 1., feet[i].yaw[0]));
    let mut r = world(rows.len());
    let (counter, rebound) = plan.torso(&quiet, &mut r, &mut root, &anchors);
    for (s, j) in [(-1., 7), (1., 33)] {
        plan.arm(s, j, &counter, &rebound, &quiet, &mut r);
    }
    Ok(Response {
        rows: from_world(&root, &r),
        events: json!([]),
        props: json!({}),
    })
}

fn side(s: f64) -> usize {
    usize::from(s > 0.)
}
fn bell(z: f64) -> f64 {
    (-z * z).exp()
}
fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(PI2) - PI
}
fn column(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|row| row[j]).collect()
}
fn assign(r: &mut World, j: usize, v: Vec<Mat3>) {
    for (row, m) in r.iter_mut().zip(v) {
        row[j] = m;
    }
}
fn coords([x, _, z]: Vec3, v: f64, s: f64) -> [f64; 16] {
    let t = ((v - 1.35) / 1.08).clamp(-1.07, 1.50);
    [
        1.,
        x,
        z,
        x * z * 2.,
        z * z - x * x,
        t,
        t * x,
        t * z,
        t * t,
        t * x * z * 2.,
        t * (z * z - x * x),
        s,
        x * s,
        z * s,
        t * s,
        t * z * s,
    ]
}

struct Step {
    s: f64,
    start: f64,
    stop: f64,
    delta: Vec3,
    yaw: f64,
    dist: f64,
}
struct Plan {
    idle: Value,
    t: Col,
    heading: Col,
    ramp: Col,
    goal: Vec3,
    stance: [Vec3; 2],
    steps: Vec<Step>,
    crest: Col,
    raw: Vec<Col>,
    axis: Vec3,
    hz: f64,
    tempo: f64,
    arm: f64,
    lead: f64,
    first: f64,
    last: f64,
    total: f64,
    strength: f64,
    effort: f64,
    lateral: f64,
    facing: f64,
    turn: f64,
    edge: f64,
    speed: f64,
}
impl Plan {
    fn new(cfg: &Value) -> Result<Self, AjianError> {
        let get = |key, d| field(cfg, key, d);
        let speed = get("peak", 0.924);
        let width = get("width", 0.206);
        let stagger = get("stagger", 0.051);
        let weight = get("weight", 0.);
        let contact = get("contact", 0.);
        let arm = get("arm", 1.);
        let life = get("life", 0.867);
        let tempo = get("tempo", 1.);
        let before = get("before", 0.935);
        let after = get("after", 1.44);
        let seed = get("seed", 724.) as u64;
        let hz = get("hz", 60.);
        if !(0.08..=3.12).contains(&speed)
            || !(0.147..=0.316).contains(&width)
            || weight.abs() > 0.059
            || stagger.abs() > 0.215
            || ![-1., 0., 1.].contains(&contact)
            || !(0.0..=1.17).contains(&life)
            || !(0.79..=1.21).contains(&tempo)
            || !(0.701..=1.309).contains(&arm)
            || !(0.44..=8.).contains(&before)
            || !(0.73..=10.98).contains(&after)
            || !(30.0..=120.).contains(&hz)
        {
            return refuse("Invalid recovery controls");
        }
        let theta = wrap(get("direction", 76.) * RAD);
        let axis = mv(&ry(theta), EZ);
        let [x, _, z] = axis;
        let model = group("react");
        let params = project(&coords(axis, speed, 0.), model.vec("params"));
        let lateral = ease(x.abs(), 0.44, 0.88);
        let sideways = x.abs() > 0.69;
        let inward = if x >= 0. { 1. } else { -1. };
        let stance = [-1., 1.].map(|s| [0.5 * s * width, 0., -0.043 + 0.5 * s * stagger]);
        let toe = stance
            .iter()
            .map(|q| x * (q[0] - weight) + z * (q[2] + 0.043))
            .fold(f64::NEG_INFINITY, f64::max);
        let edge = (toe + 0.029 * x.abs() + 0.086 * z.abs()).max(0.059);
        let shift = speed * (0.849_f64 / 9.81).sqrt() * 0.892;
        let k = ease(speed, 0.23, 2.66);
        let mut lead = if contact != 0. {
            contact
        } else if sideways {
            inward
        } else if dot3(axis, sub(stance[1], stance[0])) - 0.65 * weight < 0. {
            -1.
        } else {
            1.
        };
        let d = if shift < edge * 0.963 {
            0.
        } else {
            (0.953 * params[0].max(0.) + 0.21 * edge).clamp(0.131, 2.067)
        };
        if d > 0. && sideways {
            lead = inward
        }
        let n = if d == 0. {
            0
        } else {
            1 + [
                0.273 - 0.029 * lateral,
                0.735 - 0.181 * lateral,
                1.149 - 0.062 * lateral,
                1.938 + 0.048 * lateral,
            ]
            .iter()
            .filter(|&&v| d >= v)
            .count()
        };
        let facing = if z > -0.463 { theta } else { wrap(theta + PI) };
        let turn =
            facing.clamp(-1.384, 1.384) * ease(x.abs(), 0.343, 0.836) * ease(d, 0.458, 1.072);
        let yaw = if n <= 1 {
            0.
        } else {
            (0.689 * turn + 0.16 * x * ease(d, 0.218, 1.032)).clamp(-1.131, 1.131)
        };
        let gain = k * ease(d, 0.633, 1.45);
        let interval = (0.346 - 0.081 * k) * if n >= 4 { 0.902 + 0.061 * gain } else { 1. };
        let tp = (params[5] - 0.048 * (speed - 0.8)).clamp(0.218, 0.37) + 0.051;
        let first = match n {
            0 => 0.234 / tempo,
            1 => 0.396 / tempo,
            _ => (if n < 4 { tp } else { tp - 0.061 }) / tempo + 0.063 * gain / tempo,
        };
        let mut rng = Generator::from_seed(seed + 651);
        let mut hits = vec![first];
        let mut delay = 0.;
        for j in 1..n {
            delay += interval
                * (1.
                    + if j == n - 1 { 0.14 } else { -0.036 }
                    + 0.029 * rng.standard_normal().tanh() * life)
                / tempo;
            hits.push(first + delay);
        }
        let last = *hits.last().unwrap();
        let total = (last + 0.41 / tempo).max(if n == 0 { 0.67 } else { 1.08 } / tempo);
        let idle_frames = (before * hz).round_ties_even() as i32;
        let t: Col = (-idle_frames..=((total + after) * hz).round_ties_even() as i32)
            .map(|i| i as f64 / hz)
            .collect();
        let end = if n == 0 {
            0.524 / tempo
        } else {
            (last + 0.19 / tempo).clamp(0.64 / tempo, 1.73 / tempo)
        };
        let pace: Col = t
            .iter()
            .map(|&u| {
                smoother(u, 0.019 * (1. - k) / tempo, (0.243 - 0.067 * k) / tempo)
                    * (1. - smoother(u, end * (0.315 + 0.133 * k), end))
            })
            .collect();
        let mut ramp = integrate(&pace, &t);
        let norm = ramp.last().unwrap().max(0.013);
        ramp.iter_mut().for_each(|v| *v /= norm);
        let crest = t
            .iter()
            .map(|&u| {
                smoother(u, 0.021, first + 0.064)
                    * (1. - smoother(u, (first + 0.153).max(last - 0.13), total + 0.21))
            })
            .collect();
        let mut goal = scale(axis, d);
        let span = (width + 0.034 + 0.168 * k).min(0.461);
        let step = if x.abs() > 0.685 {
            0.077 + 0.089 * k
        } else {
            0.133 + 0.296 * k
        };
        let dz = if n % 2 == 1 { -lead } else { lead } * if z > -0.463 { 1. } else { -1. } * step;
        let mut dest = [-1., 1.].map(|s| {
            add(
                goal,
                turned(&ry(yaw), 0.5 * s * span, 0., -0.043 + 0.5 * s * dz),
            )
        });
        if n == 1 {
            dest = stance;
            dest[side(lead)] = add(
                add(stance[side(lead)], scale(axis, (d * 1.433).min(0.391))),
                scale(EX, lead * 0.021),
            );
            goal = add(scale(add(dest[0], dest[1]), 0.5), scale(EZ, 0.043));
        }
        let mut previous = stance;
        let mut steps = Vec::with_capacity(n);
        for j in 0..n {
            let s = if j % 2 == 0 { lead } else { -lead };
            let stop = hits[j];
            let start = if j == 0 {
                (0.043 / tempo).max(stop - (0.286 - 0.022 * k + 0.053 * gain) / tempo)
            } else {
                hits[j - 1]
                    - (0.037 + 0.019 * k + 0.053 * gain * if j == 1 { 1. } else { 0.362 }) / tempo
            };
            let mut at = dest[side(s)];
            let mut direction = yaw + 0.121 * s;
            if j + 2 < n {
                let prog = interp(stop + interval * 0.36 / tempo, &t, &ramp);
                let lane = mv(&ry(facing * ease(x.abs(), 0.335, 0.858)), EX);
                let adv = d * prog
                    + gain
                        * match j {
                            0 => 0.113 + 0.054 * lateral,
                            1 => 0.024 + 0.014 * lateral,
                            _ => 0.,
                        };
                at = sub(
                    add(
                        scale(axis, adv),
                        scale(lane, s * (0.104 + 0.053 * k + 0.052 * lateral)),
                    ),
                    scale(EZ, 0.038),
                );
                if n == 3 && lateral > 0.55 && d < 0.731 {
                    at = add(
                        dest[side(-lead)],
                        [lead * 0.188, 0., (-0.18 * z).clamp(-0.129, 0.139)],
                    );
                }
                direction = turn * if j == 0 { 0.816 } else { 1. } + 0.118 * s;
            }
            let diff = sub(at, previous[side(-s)]);
            let sep = length(diff);
            if sep < 0.186 {
                at = add(
                    at,
                    scale(unit(add(diff, scale(EX, 0.091 * s))), 0.192 - sep),
                );
            }
            let delta = sub(at, previous[side(s)]);
            steps.push(Step {
                s,
                start,
                stop,
                delta,
                yaw: direction,
                dist: length(delta),
            });
            previous[side(s)] = at;
        }
        let effort = if n < 2 {
            0.169 + 0.741 * speed.min(0.732)
        } else {
            (0.267 + 0.211 * speed + 0.298 * ease(shift, 0.095, 0.253)).min(1.08)
        };
        let mut latent = rng.normals(6);
        let factor = (1.9 / latent.iter().map(|x| x * x).sum::<f64>().sqrt().max(0.03)).min(1.)
            * 0.716
            * life;
        latent.iter_mut().for_each(|x| *x *= factor);
        let mut b = project(&coords(axis, speed, lead), model.vec("curve"));
        combine_into(&latent, model.vec("modes"), &mut b);
        let raw = t
            .iter()
            .map(|&u| {
                let phase = interp(
                    u,
                    &[
                        0.047,
                        first + 0.101,
                        (first + 0.263).max(last + 0.173),
                        total + 0.19,
                    ],
                    &[0., 0.28, 0.76, 1.],
                );
                let terms: [f64; 9] = std::array::from_fn(|i| (phase * PI * i as f64).cos());
                project(&terms, &b)
            })
            .collect();
        let idle = json!({"seconds":t[t.len()-1]-t[0],"hz":hz as u64,"stance":width,"stagger":stagger,"support":weight,"life":life,"seed":seed,"arm":arm});
        let heading = ramp.iter().map(|v| v * yaw).collect();
        Ok(Self {
            idle,
            t,
            heading,
            ramp,
            goal,
            stance,
            steps,
            crest,
            raw,
            axis,
            hz,
            tempo,
            arm,
            lead,
            first,
            last,
            total,
            strength: k,
            effort,
            lateral,
            facing,
            turn,
            edge,
            speed,
        })
    }

    fn foot(&self, s: f64, initial: f64) -> Anchor {
        let n = self.t.len();
        let mut ank = vec![self.stance[side(s)]; n];
        let mut yaw = vec![initial; n];
        let mut p = vec![0.; n];
        let mut toe = vec![0.; n];
        let mut swing = vec![0.; n];
        let normal = mv(&ry(self.facing * ease(self.lateral, 0.03, 0.75)), EX);
        for step in self.steps.iter().filter(|a| a.s == s) {
            let h = step.stop - step.start;
            let force = ease(step.dist, 0.083, 1.27);
            let u: Col = self.t.iter().map(|v| (v - step.start) / h).collect();
            let curve = knot(
                &u,
                &[
                    (-(0.118 / h).min(0.365), 0.),
                    (-0.04, 0.372),
                    (0.278, 1.),
                    (0.553, 0.527),
                    (0.856, -0.203),
                    (1., -0.141),
                    (1.24, 0.),
                ],
                0.016 * self.hz,
            );
            let peak = (0.164 + 0.73 * force) * (step.delta[2] / 0.237).tanh();
            let local = add(
                scale(normal, s * (0.036 + 0.061 * force + 0.031 * self.lateral)),
                scale(EY, 0.035 + 0.109 * force * (0.8 + 0.29 * self.strength)),
            );
            for i in 0..n {
                let motion = smoother(u[i], -0.031, 0.977);
                let arc = (PI * u[i].clamp(0., 1.)).sin().powi(2);
                ank[i] = add(add(ank[i], scale(step.delta, motion)), scale(local, arc));
                p[i] += peak * curve[i];
                toe[i] += peak * curve[i] * (0.48 + 0.412 * arc);
                swing[i] += arc;
                yaw[i] = mix(yaw[i], step.yaw, motion);
            }
        }
        let gait = Gait {
            skill: true,
            ..Gait::default()
        };
        let pole = (0..n)
            .map(|i| {
                let (h, ds) = rocker(&gait, p[i], toe[i]);
                ank[i] = add(ank[i], turned(&ry(yaw[i]), 0., h, ds));
                yaw[i] + 0.068 * s * (self.crest[i] + self.strength * swing[i])
            })
            .collect();
        Anchor {
            ank,
            p,
            toe,
            yaw,
            pole,
            custom_pole: None,
        }
    }

    fn torso(
        &self,
        quiet: &World,
        r: &mut World,
        root: &mut [Vec3],
        feet: &[Anchor; 2],
    ) -> (Col, Col) {
        let n = self.steps.len();
        let k = self.strength;
        let [x, _, z] = self.axis;
        let energy = self.effort;
        let mut counter = vec![0.; r.len()];
        let mut rebound = counter.clone();
        let mut weights = [counter.clone(), counter.clone(), counter.clone()];
        for (i, &t) in self.t.iter().enumerate() {
            let on = |a: f64, b: f64| smoother(t, a / self.tempo, b / self.tempo);
            let off = |a, b| 1. - smoother(t, self.last + a, self.total + b);
            let load = energy * on(-0.014, 0.149) * off(0.098, 0.33);
            let delay = energy * on(0.021, 0.221) * off(0.134, 0.418);
            let response = energy * on(-0.019, 0.178) * off(-0.038, 0.182);
            weights[0][i] = response;
            weights[1][i] = load;
            weights[2][i] = delay;
            let mut press = 0.;
            for step in &self.steps {
                let contact = bell((t - step.stop - 0.07) / (0.126 + 0.033 * (1. - k)));
                press += contact * (0.011 + 0.051 * ease(step.dist, 0.17, 1.17));
                counter[i] += step.s * bell((t - step.stop + 0.073) / 0.158);
                rebound[i] += step.s * contact;
            }
            let c = counter[i];
            let b = rebound[i];
            let a = &self.raw[i];
            let reach = if n == 0 {
                press = 0.018 * self.crest[i];
                self.crest[i] * (self.edge * 0.692).min(0.147 * self.speed)
            } else {
                (0.021 + 0.047 * k) * self.crest[i]
                    + 0.049 * energy * bell((t - self.last + 0.034) / 0.184)
            };
            root[i] = add(root[i], scale(self.axis, reach));
            root[i][0] += (0.012 + 0.023 * k) * response * (0.71 * b - 0.296 * c);
            root[i][1] -= load
                * (0.032 * energy + limit(0.89 - a[0], 0.001, 0.268, 0.015) * (0.685 - 0.098 * k))
                + 0.816 * press;
            let h = self.heading[i];
            let aim = smoother(t, 0.012, 0.397) * off(-0.126, 0.232);
            let mut twist = 0.24 * a[1] + 0.101 * c + 0.78 * aim * (self.turn - h);
            let react = bell((t - self.first - 0.102) / 0.193)
                - 0.409 * bell((t - self.first - 0.453) / 0.255);
            let mut chest = 0.416 * a[2] - 0.147 * c
                + 0.608 * aim * (self.turn - h)
                + 0.148 * k * self.lead * react;
            let (pitch, lurch) = if n <= 1 {
                (
                    (0.289 * z + 0.108 + 0.105 * a[3]) * (1. - 0.352 * (1. - k)),
                    0.386 * x + 0.177 * a[4] + 0.101 * c,
                )
            } else {
                let backward = ease(-z, 0.407, 0.954);
                let before = bell((t - self.first + 0.045) / (0.203 + 0.065 * k));
                let mut pitch = limit(
                    0.569 * a[3] + 0.19 * z + 0.059 + 0.096 * k,
                    -0.423,
                    0.905,
                    0.015,
                ) + k * (0.085 * z + 0.087) * react;
                let mut lurch = 0.322 * x
                    + 0.396 * a[4]
                    + 0.099 * c
                    + k * (0.179 * x + 0.215 * self.lead) * react;
                pitch -= (0.287 + 0.378 * k) * before * backward;
                pitch += 0.086 * k * backward * bell((t - self.first - 0.497) / 0.227);
                chest *= 1. - 0.246 * backward;
                if n == 2 {
                    lurch += 0.252 * x * before;
                    pitch *= 1. - 0.26 * self.lateral;
                }
                (pitch, lurch)
            };
            let mut gaze = 0.244 * x + 0.341 * a[5] - 0.028 * c;
            if n >= 3 {
                let pivot = self.lateral * (0.346 + 0.421 * k);
                gaze = mix(
                    gaze,
                    self.turn * 0.88 - h + 0.061 * c,
                    pivot * on(0.039, 0.322) * off(-0.172, 0.038),
                );
                twist -= 0.21 * pivot * (self.turn - h) * on(0.066, 0.21) * (1. - on(0.22, 0.56));
            }
            r[i] = spine(
                h,
                pitch,
                pitch * 0.706 - 0.021,
                twist,
                chest,
                0.075 * b + 0.119 * lurch,
                0.219 * lurch - 0.141 * c,
                lurch,
                0.444 * pitch + 0.392 * a[6] + 0.081,
                gaze,
                -0.649 * lurch,
                0.,
            );
        }
        for j in [1, 2, 3, 4, 5, 6, 32] {
            let w = match j {
                1 => 0,
                4 | 5 => 2,
                _ => 1,
            };
            let rotations = combine_rot(&column(quiet, j), &column(r, j), &weights[w]);
            assign(r, j, soften(&rotations, 0.031 * self.hz));
        }
        // Lower the pelvis while there is still room to keep both knees bent.
        let debt: Col = (0..r.len())
            .map(|i| {
                let excess = |j, f: &Anchor| {
                    let d = sub(add(root[i], mv(&r[i][1], bone(j))), f.ank[i]);
                    let span = length(bone(j + 1)) + length(bone(j + 2)) - 0.023;
                    d[1] - (span * span - d[0] * d[0] - d[2] * d[2]).max(0.061).sqrt()
                };
                excess(69, &feet[0]).max(excess(83, &feet[1]))
            })
            .collect();
        for ((point, &t), pay) in
            root.iter_mut()
                .zip(&self.t)
                .zip(envelope(&debt, 0.063 * self.hz, 0.006))
        {
            point[1] -= 0.82
                * pay
                * smoother(t, 0.088, 0.188)
                * (1. - smoother(t, self.last + 0.021, self.total + 0.247));
        }
        legs_from_anchors(root, r, feet, self.hz, 0.148, 0.081, None);
        (counter, rebound)
    }

    fn arm(
        &self,
        s: f64,
        j: usize,
        counter: &[f64],
        rebound: &[f64],
        quiet: &World,
        r: &mut World,
    ) {
        let w = j + 2;
        let k = self.strength;
        let hz = self.hz;
        let [x, _, z] = self.axis;
        let opening = if s == self.lead { 1. } else { 0. };
        let lead = match (self.steps.len() <= 2, s == self.lead) {
            (true, true) => 0.072,
            (true, false) => -0.059,
            (false, true) => 0.036,
            _ => -0.041,
        };
        let strength = (0.623 + 0.403 * k) * self.arm;
        let amp = limit(
            (self.effort * 0.967 + 0.138 * k) * self.arm,
            0.,
            1.018,
            0.031,
        );
        let t = &self.t;
        let mut upper = Vec::with_capacity(t.len());
        let mut lower = Vec::with_capacity(t.len());
        let mut fade = Vec::with_capacity(t.len());
        let mut normals = Vec::with_capacity(t.len());
        let mut wave = Vec::with_capacity(t.len());
        let vectors = |offset: usize| {
            self.raw
                .iter()
                .map(|v| [v[offset], v[offset + 1], v[offset + 2]])
                .collect::<Vec<_>>()
        };
        let index = if s < 0. { 7 } else { 13 };
        let high = vectors(index);
        let low = vectors(index + 3);
        for (i, &u) in t.iter().enumerate() {
            let f = interp(u + lead, t, counter);
            let fw = [
                s * (0.299 + 0.286 * k + 0.079 * s * f),
                -0.713 - 0.088 * f * s,
                -0.18 + 0.372 * f * s - 0.18 * z,
            ];
            let fl = [
                s * (0.265 + 0.29 * k + 0.165 * s * f),
                -0.245 + 0.174 * f * s,
                0.647 - 0.323 * z + 0.413 * f * s,
            ];
            let mut a = mix3(interp3(u + lead, t, &high), fw, 0.36);
            let mut b = mix3(interp3(u + lead, t, &low), fl, 0.372);
            let early = bell((u - self.first - 0.076 * opening) / 0.192);
            let relay = bell((u - self.first - 0.425) / 0.255);
            let swing = (1. - 2. * opening) * (0.13 + 0.61 * k) * early;
            let other = (2. * opening - 1.) * 0.522 * k * relay;
            let braking = bell((u - self.first - 0.159) / 0.16) * k;
            a[1] += (0.281 - 0.319 * opening) * braking
                + 0.211 * early
                + 0.188 * k * (1. - opening) * early;
            b[1] += (0.382 - 0.313 * opening) * braking + 0.32 * swing + 0.198 * k * relay;
            a[0] -= s * 0.179 * relay * k * opening;
            b[0] -= s * 0.221 * relay * k * opening;
            a[2] += swing + other;
            b[2] += (0.259 + 0.11 * opening) * relay * k + 0.304 * swing + 0.377 * other;
            b[0] += s * (0.11 + 0.268 * k) * early * (1.25 - opening);
            a[0] = s * ((s * a[0]).clamp(0.114, 0.73) + 0.052 * strength);
            a[1] += 0.247 * strength * (0.394 + f.abs()) - 0.095 * x * s;
            a[2] += 0.24 * s * f - 0.033;
            b[0] += s * 0.112 * strength;
            b[1] += 0.18 * strength * f * s - 0.056 * x * s;
            b[2] += 0.153 * f * s;
            upper.push(a);
            lower.push(b);
            normals.push(unit([
                -0.392 * s + 0.218 * x,
                -0.711 + 0.081 * f,
                0.265 - 0.18 * z + 0.173 * f * s,
            ]));
            fade.push(
                smoother(
                    u,
                    0.008 - lead * 0.162,
                    0.197 + 0.042 * (1. - k) - lead * 0.754,
                ) * (1.
                    - smoother(
                        u,
                        self.last - 0.042 - lead,
                        self.total + 0.262 - 0.9 * lead + (0.069 + 0.17 * opening) * k,
                    )),
            );
            wave.push(
                (0.146 * early + 0.133 * s * relay - 0.134 * rebound[i] * s)
                    * amp
                    * smoother(u, 0.046, 0.244)
                    * (1. - smoother(u, self.last + 0.018, self.total + 0.291)),
            );
        }
        let mut upper = smooth3(&upper, 0.052 * hz);
        let mut lower = smooth3(&lower, 0.058 * hz);
        for (a, b) in upper.iter_mut().zip(&mut lower) {
            *a = unit(*a);
            *b = unit(*b);
            let guard = safeaxis(sub(*b, scale(*a, dot3(*a, *b))), *a, [-0.335 * s, 0., 1.]);
            let ang = limit(angle(*a, *b), 0.269, 2.24, 0.068);
            *b = add(scale(*a, ang.cos()), scale(guard, ang.sin()));
        }
        let mut target = world(t.len());
        assign(&mut target, j - 1, column(r, j - 1));
        let h: Col = self.heading.iter().map(|x| x * 0.63).collect();
        arm_vectors(
            &mut target,
            s,
            &h,
            &upper,
            &lower,
            &[0.],
            &[0.],
            &[0.18],
            &[0.],
            &[0.],
        );
        let mut alt = Vec::with_capacity(t.len());
        for (row, norm) in target.iter().zip(normals) {
            let prev = unit(mv(&row[j + 1], bone(w)));
            alt.push(hand_orientation(
                s,
                unit(add(prev, [0., -0.043, 0.117])),
                norm,
            ));
        }
        let goal = combine_rot(&column(&target, w), &alt, &[0.468]);
        for (row, m) in target.iter_mut().zip(goal) {
            row[w] = wrist_cap(s, unit(mv(&row[j + 1], bone(w))), m, 0.478, 0.554, 0.286);
        }
        let lag = |d: f64| {
            t.iter()
                .map(|u| interp(u - d, t, &fade) * amp)
                .collect::<Col>()
        };
        for q in j..=j + 1 {
            let value = combine_rot(
                &column(quiet, q),
                &column(&target, q),
                &lag((q - j) as f64 * 0.034),
            );
            assign(r, q, soften(&value, 0.041 * hz));
        }
        let relative = |m: &World| {
            m.iter()
                .map(|row| mul_mat(&tr(&row[j + 1]), &row[w]))
                .collect::<Vec<_>>()
        };
        let hand = combine_rot(&relative(quiet), &relative(&target), &lag(0.067));
        let hand: Vec<_> = r
            .iter()
            .zip(hand)
            .map(|(row, m)| mul_mat(&row[j + 1], &m))
            .collect();
        for ((row, m), a) in r.iter_mut().zip(soften(&hand, 0.036 * hz)).zip(wave) {
            let dir = unit(mv(&row[j + 1], bone(w)));
            let hand = wrist_cap(s, dir, m, 0.482, 0.477, 0.274);
            let norm = palm_directions(s, &hand).1;
            row[w] = wrist_cap(
                s,
                dir,
                mul_mat(&expv(scale(unit(cross(norm, dir)), a)), &hand),
                0.48,
                0.506,
                0.298,
            );
        }
        let grip: Col = lag(0.019)
            .into_iter()
            .map(|v| mix(0.32, 0.094, v))
            .collect();
        pose::fingers(r, w, s, &grip);
    }
}
