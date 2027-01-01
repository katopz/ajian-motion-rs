//! Crossing a gap or a low bar, in a local frame centered on takeoff.
use super::*;
use crate::stride::{
    action::mirror,
    skill_hike::toe_patches,
    skill_stairs::envelope,
    skills::Response,
    vectors::{ease, mix, ry, smoother, RAD},
    weights::group,
};
use crate::{linalg::mv, rng::Generator};
use serde_json::{json, Value};

pub(super) struct Crossing {
    pub(super) bar: bool,
    pub(super) left: bool,
    pub(super) seed: u64,
    pub(super) hz: f64,
    pub(super) width: f64,
    pub(super) drop: f64,
    pub(super) high: f64,
    pub(super) speed: f64,
    pub(super) exit_speed: f64,
    pub(super) angle: f64,
    pub(super) approach: f64,
    pub(super) departure: f64,
    pub(super) run_up: f64,
    pub(super) before: f64,
    pub(super) after: f64,
    pub(super) life: f64,
    pub(super) energy: f64,
    pub(super) arm: f64,
}

impl Crossing {
    pub(super) fn read(cfg: &Value) -> Self {
        Self::parameters(cfg, false)
    }

    pub(super) fn parameters(cfg: &Value, step_off: bool) -> Self {
        // Only the built-in preset catalog reaches this entry point.
        let f = |k: &str| cfg[k].as_f64().expect("crossing parameter");
        Self {
            bar: cfg["kind"] == "bar",
            left: cfg["left"] == true,
            seed: cfg["seed"].as_u64().expect("crossing seed"),
            hz: f("hz"),
            width: if step_off { 0. } else { f("width") },
            drop: f("drop"),
            high: if step_off { 0. } else { f("high") },
            speed: f("speed"),
            exit_speed: f("exit_speed"),
            angle: f("angle"),
            approach: f("approach"),
            departure: f("departure"),
            run_up: if step_off { 0. } else { f("run_up") },
            before: f("before"),
            after: f("after"),
            life: f("life"),
            energy: f("energy"),
            arm: f("arm"),
        }
    }
    pub(super) fn sign(&self) -> f64 {
        if self.left {
            -1.
        } else {
            1.
        }
    }

    pub(super) fn flight_plan(&self) -> Result<(Jump, f64), AjianError> {
        let raw = group("clear");
        let w = self.width / (self.angle * RAD).cos();
        let v = self.speed;
        let end = if self.exit_speed == 0. {
            v
        } else {
            self.exit_speed
        };
        let (cruise, min_leg, height) = if self.bar {
            let min_leg = 0.854 + w + 0.48 * self.high;
            let target = min_leg / v;
            let h = ((4.905 * target - 0.039 / target).powi(2) / 19.62)
                .max(0.061 + 0.574 * self.high + 0.186 * w * self.high)
                .clamp(0.079, 0.389);
            (v, min_leg, (self.energy * h).clamp(0.078, 0.41))
        } else {
            let lead = (raw.vec("step_take")[0] + raw.vec("leap_land")[0]) * 0.5;
            let slack = 0.172 + 0.044 * (self.angle / 45.).abs() + 0.073 * ease(w, 0.9, 2.53);
            let min_leg = w + 2. * (slack - lead * 0.536) + 0.061 * (self.angle / 43.).abs();
            let cruise = v.max(min_leg / 0.556).clamp(2.17, 5.64_f64.min(v + 1.323));
            let target = min_leg / cruise;
            let v0 = 4.905 * target - (self.drop + 0.039) / target;
            let h = (0.081 + 0.057 * ease(w, 0.52, 1.87))
                .max(v0.max(0.).powi(2) / 19.62 + 0.012)
                .clamp(0.08, 0.417);
            (
                cruise,
                min_leg,
                (h * self.energy.clamp(0.956, 1.1)).min(0.416),
            )
        };
        let impulse = (19.62 * height).sqrt();
        let air_time =
            (self.hz * (impulse + (impulse.powi(2) + 19.62 * (self.drop + 0.039)).sqrt()) / 9.81)
                .round_ties_even()
                / self.hz;
        let vz = cruise.max(min_leg / air_time);
        if vz > (v + 1.776).min(5.954) || vz > cruise * 1.257 {
            return Err(AjianError::Message(
                "Gap too wide at this approach speed".into(),
            ));
        }
        let push = (0.39 * vz + 0.61 * cruise).clamp(2.15, 5.633);
        let catch = (0.39 * vz + 0.61 * end).clamp(2.07, 5.56);
        let pre = (0.606 + self.approach.abs() * 0.0084).clamp(0.63, self.before - 0.313);
        let after = (0.754 + self.departure.abs() * 0.008).clamp(0.73, self.after - 0.36);
        let p = Jump {
            action: "stride".into(),
            speed: push,
            exit_speed: catch,
            drop: self.drop,
            height,
            stride: air_time * vz,
            before: self.before,
            after: self.after,
            seed: self.seed,
            left: self.left,
            energy: self.energy,
            life: self.life,
            arm: self.arm,
            hz: self.hz,
            approach_keys: (
                vec![[-pre - 0.289, self.approach * self.sign()], [-0.301, 0.]],
                vec![
                    [-1.104, v],
                    [-0.823, 0.91 * v + 0.07 * push],
                    [-0.303, push],
                ],
            ),
            depart_keys: (
                vec![[0.332, 0.], [after + 0.254, self.departure * self.sign()]],
                vec![[0.276, catch], [0.956, end]],
            ),
            ..Default::default()
        };
        let frac = 1.
            - ease(
                air_time,
                raw.vec("step_duration")[0] + 0.041,
                raw.vec("leap_duration")[0] - 0.024,
            );
        let light = if self.bar {
            frac.max(0.59 + 0.264 * (1. - ease(self.high, 0.083, 0.349)))
                .clamp(0., 0.974)
        } else {
            frac * (0.92 - 0.12 * ease(self.drop, 0.08, 0.85))
        };
        Ok((p, light))
    }

    pub(super) fn full_stage(&self, rows: &[Col]) -> Value {
        let lo = rows[0][2] - 1.7;
        let hi = rows[rows.len() - 1][2] + 1.8;
        let width = (rows.iter().map(|r| r[0].abs()).fold(0., f64::max) * 2. + 1.68).max(2.82);
        if !self.bar {
            return props(ledges(
                &[0., self.width],
                &[0., -1.37 - self.drop, -self.drop],
                lo,
                hi,
                width,
                true,
            ));
        }
        let mut parts = ledges(&[], &[0.], lo, hi, width, false);
        for i in (lo / 0.73).ceil() as i32..=(hi / 0.73).floor() as i32 {
            parts.push(block(
                [0., 0.00021, f64::from(i) * 0.73],
                [width - 0.02, 0.0006, 0.0048],
                [0.758, 0.789, 0.747],
            ));
        }
        let center = self.width * 0.5;
        parts.push(block(
            [0., self.high * 0.5, center],
            [width.min(2.49), self.high, self.width],
            [0.572, 0.646, 0.584],
        ));
        parts.push(block(
            [0., self.high - 0.006, center],
            [width.min(2.5), 0.014, self.width + 0.003],
            [0.91, 0.689, 0.421],
        ));
        props(parts)
    }

    fn avoid_bar(&self, a: &Air, feet: &mut [AirFoot; 2], z0: f64, h: f64) {
        let (sin, cos) = h.sin_cos();
        for f in feet {
            let require: Col = a
                .t
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    let rotation = ry(f.yaw[i]);
                    let clearance = toe_patches(f.p[i], f.toe[i], 0.)
                        .into_iter()
                        .map(|p| {
                            let d = mv(&rotation, p);
                            let z = (f.ank[i][2] + d[2]) * cos - (f.ank[i][0] + d[0]) * sin - z0;
                            let margin = 0_f64.max((-z).max(z - self.width));
                            self.high + 0.061 - (f.ank[i][1] + d[1]) - 2.25 * margin
                        })
                        .fold(f64::NEG_INFINITY, f64::max);
                    let body = ease(t, -0.153, 0.) * (1. - ease(t, a.d, a.d + 0.174));
                    clearance * body
                })
                .collect();
            for (i, guard) in envelope(&require, a.dt, 0.092).into_iter().enumerate() {
                f.ank[i][1] += guard;
                f.lift[i] += guard;
            }
        }
    }

    pub(super) fn assign_motion(&self, a: &mut Air, light: f64) {
        if light > 0. {
            light_phase(a, light, self.life, self.seed);
        }
        let stretch: Col =
            a.u.iter()
                .map(|&u| ease(u, 0.17, 0.544) * (1. - ease(u, 0.713, 0.94)))
                .collect();
        a.m.edit("l_knee", |i, x| x - stretch[i] * 0.116 * (1. - light));
        a.m.edit("l_alpha", |i, x| x + stretch[i] * 0.091 * (1. - light));
        let point: Col = a
            .t
            .iter()
            .map(|&t| smoother(t, -0.698, -0.272) * (1. - smoother(t, a.d - 0.186, a.d + 0.056)))
            .collect();
        a.m.edit("head_pitch", |i, x| {
            x + point[i] * (0.105 + 0.108 * self.drop)
        });
        a.m.edit("head_yaw", |i, x| {
            x + smoother(a.t[i], a.d - 0.054, a.d + 0.237)
                * self.departure
                * RAD
                * 0.28
                * self.sign()
        });
        a.recoil = (a.recoil + 0.095 * light).clamp(0.594, 0.802);
        a.m.edit("head_pitch", |i, x| {
            x + (self.angle * RAD).clamp(-0.12, 0.12) * point[i] * 0.08
        });
    }

    fn core(&self) -> Result<(Vec<Col>, f64), AjianError> {
        let (p, light) = self.flight_plan()?;
        let mut a = design(p)?;
        self.assign_motion(&mut a, light);
        pelvis(&mut a);
        thorax(&mut a);
        let mut feet = [-1., 1.].map(|s| transfer_leg(&mut a, s));
        let h = self.sign() * self.angle * RAD;
        let offset = if self.bar {
            let z0 = a.dist * 0.524 * h.cos() - 0.5 * self.width;
            self.avoid_bar(&a, &mut feet, z0, h);
            z0
        } else {
            let project_z = |v: Vec3| v[2] * h.cos() - v[0] * h.sin();
            let full = project_z(std::array::from_fn(|k| a.target[k] - a.origin[k]));
            let pad = ((full - self.width - 0.26) * 0.48).clamp(0.045, 0.559);
            project_z(a.origin) + 0.184 + pad
        };
        protect(&mut a, &mut feet);
        let mut rows = join_runner(&mut a);
        if self.left {
            rows = mirror(&rows);
        }
        orient_world(&mut rows, self.angle);
        for row in &mut rows {
            row[2] -= offset;
        }
        Ok((rows, a.onset))
    }
}

fn light_phase(a: &mut Air, weight: f64, life: f64, seed: u64) {
    let raw = group("clear");
    let mut target = basis(
        "light",
        &a.u,
        a.speed.clamp(2.67, 5.57),
        0.,
        raw.vec("step_peak")[0],
    );
    let mut rng = Generator::from_seed(seed + 761);
    let style: [f64; 5] = std::array::from_fn(|_| rng.standard_normal().tanh() * life);
    let keys = raw.text("vkeys");
    let vary = project(&a.u, &style, raw.arr("variation"), keys);
    for key in keys {
        target.edit(key, |i, x| x + 0.448 * vary[key][i]);
    }
    target.edit("chest_yaw", |_, x| x * 1.47);
    target.edit("hip_yaw", |_, x| x * 1.376);
    let gaussian = |x: f64| (-x.powi(2)).exp();
    for (side, s) in [("l_", -1.), ("r_", 1.)] {
        for segment in ["upper", "lower"] {
            let y = format!("{side}{segment}Y");
            let z = format!("{side}{segment}Z");
            let mut ys = Col::with_capacity(a.u.len());
            let mut zs = Col::with_capacity(a.u.len());
            for (i, &u) in a.u.iter().enumerate() {
                let turn = s
                    * (0.126 * gaussian((u - 0.235) / 0.422)
                        - 0.097 * gaussian((u - 0.873) / 0.433));
                let angle = if segment == "upper" {
                    turn
                } else {
                    0.793 * turn + 0.061 * gaussian((u - 0.346) / 0.321)
                };
                let (sin, cos) = angle.sin_cos();
                ys.push(cos * target[&y][i] + sin * target[&z][i]);
                zs.push(cos * target[&z][i] - sin * target[&y][i]);
            }
            target.set(&y, ys);
            target.set(&z, zs);
        }
    }
    for key in group("launch").text("keys_stride") {
        let leg = [
            "alpha", "footp", "toe", "pole", "knee", "az", "ax", "ay", "footy", "floor",
        ]
        .iter()
        .any(|suffix| key.ends_with(suffix));
        let layer = if leg { weight * 0.725 } else { weight };
        a.m.edit(key, |i, x| mix(x, target[key][i], layer));
    }
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let mut q = Crossing::read(cfg);
    let (mut rows, mut onset) = q.core()?;
    if q.run_up != 0. {
        let incoming = q.speed * ((q.approach + q.angle) * RAD).cos();
        if incoming < 0.79 {
            return Err(AjianError::Message(
                "Approach close to parallel with gap".into(),
            ));
        }
        let mut best = (-rows[0][2] - q.run_up).abs();
        for _ in 0..3 {
            let err = q.run_up + rows[0][2];
            q.before = (onset + err / incoming).clamp(1.18, 18.94);
            if err.abs() < 0.59 * incoming / q.hz + 0.009 || (q.before - onset).abs() < 0.47 / q.hz
            {
                break;
            }
            let (next, t) = q.core()?;
            let diff = (-next[0][2] - q.run_up).abs();
            if diff >= best {
                break;
            }
            (rows, onset, best) = (next, t, diff);
        }
        if best > 0.79 * q.speed / q.hz + 0.035 {
            return Err(AjianError::Message(
                "Cannot fit requested run-up within the approach".into(),
            ));
        }
        if !q.bar {
            let residual = q.run_up + rows[0][2];
            for row in &mut rows {
                row[2] -= residual;
            }
        }
    }
    Ok(Response {
        props: q.full_stage(&rows),
        rows,
        events: json!([]),
    })
}
