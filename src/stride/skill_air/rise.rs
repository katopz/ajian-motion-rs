//! A running jump up onto a higher floor. The landing is set apart from the
//! approach, the height of the jump and the foot that trails.
use super::{
    flight::{drive, effort, route, Swept},
    *,
};
use crate::stride::kernels::combine;

#[derive(Clone, Copy, PartialEq, Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Intent {
    #[default]
    Jump,
    /// A running stride onto the next level.
    Bound,
}

/// What a rise has besides an ordinary jump. Its `drop` is negative.
#[derive(serde::Deserialize)]
#[serde(default)]
struct Ledge {
    angle: f64,
    approach: f64,
    departure: f64,
    drive: f64,
    /// Where the edge lies between the two footprints, and the room over it.
    point: f64,
    edge_space: f64,
    intent: Intent,
    arm_response: f64,
    leg_response: f64,
    head_response: f64,
    model_mix: f64,
}

impl Default for Ledge {
    fn default() -> Self {
        Ledge {
            angle: 0.,
            approach: 0.,
            departure: 0.,
            drive: -1.,
            point: 0.516,
            edge_space: 0.035,
            intent: Intent::Jump,
            arm_response: 0.713,
            leg_response: 0.614,
            head_response: 0.783,
            model_mix: 1.,
        }
    }
}

impl Ledge {
    /// The first rule that the settings break.
    fn broken(&self, q: &Jump) -> Option<&'static str> {
        let within = |v: f64, lo: f64, hi: f64| (lo..=hi).contains(&v);
        let (into, out) = (self.angle + self.approach, self.angle + self.departure);
        let rules = [
            (
                q.action == "stride" && within(q.drop, -0.349, -0.045),
                "Negative drop gives a rise of 4.5 to 34.9 cm",
            ),
            (
                within(q.height, -q.drop + 0.038, 0.419),
                "Provide at least 3.8 cm extra height",
            ),
            (
                within(self.point, 0.2, 0.786) && within(self.edge_space, 0., 0.089),
                "Check edge placement",
            ),
            (
                self.angle.abs() <= 39.
                    && self.approach.abs() <= 48.
                    && self.departure.abs() <= 49.
                    && into.abs().max(out.abs()) <= 66.,
                "Route is close to parallel with ledge",
            ),
            (
                q.heading.abs() <= 0.0001,
                "Use angle instead of heading when crossing the edge",
            ),
            (
                q.before >= 1.155 && q.after >= 1.182,
                "Provide an approach and exit",
            ),
            (
                self.drive == -1. || within(self.drive, 0., 1.),
                "Unknown drive",
            ),
            (within(q.speed, 2.111, 5.501), "Approach 2.12 to 5.5 m/s"),
            (
                q.exit_speed == 0. || within(q.exit_speed, 2.08, 5.52),
                "Continue at a running speed",
            ),
            (
                within(q.hz, 24., 144.)
                    && within(q.life, 0., 1.48)
                    && q.before.max(q.after) < 19.
                    && within(q.arm, 0.71, 1.26)
                    && within(q.energy, 0.64, 1.32)
                    && q.height >= 0.077,
                "Jump settings out of range",
            ),
            (
                [
                    self.arm_response,
                    self.leg_response,
                    self.head_response,
                    self.model_mix,
                ]
                .iter()
                .all(|v| within(*v, 0., 1.)),
                "Controls are 0..1",
            ),
        ];
        rules.iter().find(|(ok, _)| !ok).map(|(_, text)| *text)
    }

    fn jump(&self, q: &Jump) -> Jump {
        let side = if q.left { -1. } else { 1. };
        let end = if q.exit_speed == 0. {
            q.speed
        } else {
            q.exit_speed
        };
        let exit_speed = q.speed + (0.34 * (end - q.speed)).clamp(-0.75, 0.76);
        let turn = (0.716 + self.approach.abs() * 0.004).clamp(0.64, q.before - 0.266);
        let mut p = Jump {
            exit_speed,
            approach_keys: (
                vec![[-turn - 0.231, side * self.approach], [-0.232, 0.]],
                vec![[-1.13, q.speed], [-0.269, q.speed]],
            ),
            depart_keys: (
                vec![
                    [0.298, 0.],
                    [(q.after - 0.09).min(1.169), side * self.departure],
                ],
                vec![[0.117, exit_speed], [0.926, end]],
            ),
            ..q.clone()
        };
        if self.intent == Intent::Bound {
            // The time in the air reflects both the higher plane and the room
            // that the toe needs over the edge.
            let rise = -q.drop;
            let lift = (rise - 0.039).max(0.);
            let time = ((2. * lift / 9.81).sqrt() + 0.014)
                .max(0.243 + 0.245 * rise - 0.022 * (q.speed - 2.798))
                .max((0.66 - 0.05 * rise) / ((self.angle * RAD).cos() * q.speed));
            let velocity = 4.905 * time + (rise - 0.039) / time;
            p.height = (velocity * velocity / 19.62).clamp(rise - 0.038 + 0.003, 0.413);
        }
        p
    }
}

/// Signals of 23 channels per frame, and the pelvis heights of the contacts.
struct Fit {
    signals: Vec<Col>,
    heights: [f64; 2],
}

fn predict(a: &Air, speed: f64, rise: f64, share: f64) -> Fit {
    let m = group("rise");
    let v = speed.clamp(1.67, 5.71);
    let b = a.end.clamp(1.14, 5.73);
    let u = rise.clamp(-0.056, 0.41);
    let p = (v + b - 6.) / 3.72;
    let f = (a.d.clamp(0.09, 0.32) - 0.18) / 0.098;
    let r = u / 0.303;
    let c = ((b - v) / 1.17).clamp(-1., 1.);
    let up = (u / 0.143).clamp(0., 1.);
    let raw = [
        p,
        p * p,
        r,
        c,
        c * p,
        up,
        r * p,
        f,
        f * p,
        f * up,
        c * up,
        ((v - 3.53) / 1.61).clamp(-1., 1.),
    ];
    let inputs: Col = raw
        .iter()
        .zip(m.vec("average"))
        .zip(m.vec("spread"))
        .map(|((x, mean), sd)| ((x - mean) / sd).clamp(-2.74, 2.74))
        .collect();
    let plus = |x: Col, y: &[f64]| x.iter().zip(y).map(|(x, y)| x + y).collect::<Col>();
    let neutral = m.arr("intercept");
    let table = plus(combine(&inputs, m.vec("weights")), &neutral.data);
    let terms = neutral.shape[0];
    let (low, high) = (m.vec("low"), m.vec("high"));
    let signals =
        a.u.iter()
            .map(|u| {
                let phase = ((u.clamp(-1., 2.) + 1.) * 16. + 0.5) / 49.;
                let basis: Col = (0..terms).map(|k| (PI * phase * k as f64).cos()).collect();
                let fixed = combine(&basis, &neutral.data);
                let asked = combine(&basis, &table);
                (0..fixed.len())
                    .map(|k| mix(fixed[k], asked[k].clamp(low[k], high[k]), share))
                    .collect()
            })
            .collect();
    let rest = m.vec("continuation");
    let asked = plus(combine(&inputs, m.vec("dynamic")), rest);
    let (least, most) = (m.vec("minval"), m.vec("maxval"));
    Fit {
        signals,
        heights: std::array::from_fn(|k| mix(rest[k], asked[k].clamp(least[k], most[k]), share)),
    }
}

/// Drive one knee upward with the fitted response to a rise. Neither support
/// point moves.
fn blend_up(a: &mut Air, q: &Jump, g: &Ledge) {
    let fit = predict(a, q.speed, -q.drop, g.model_mix);
    let v = &fit.signals;
    let bound = g.intent == Intent::Bound;
    let high = ease(q.height + q.drop, 0.077, 0.252);
    let sign = if bound { 1. } else { 1. - 0.35 * high };
    let t = a.t.clone();
    let d = a.d;
    let zone: Col = t
        .iter()
        .map(|&t| smoother(t, -0.326, -0.17) * (1. - smoother(t, d + 0.136, d + 0.358)))
        .collect();
    let arms: Col = zone.iter().map(|z| g.arm_response * z * sign).collect();
    let legs: Col = zone.iter().map(|z| g.leg_response * z).collect();
    // Keep the counter-arm of the gait on short steps. The angle of the elbow
    // generalizes less than its direction and gets the lower gain.
    for (k, side) in [(0, "l_"), (7, "r_")] {
        for (f, segment, gain) in [(0, "upper", 1.), (3, "lower", 0.88)] {
            let names = ["X", "Y", "Z"].map(|axis| format!("{side}{segment}{axis}"));
            let aim: Vec<Vec3> = (0..a.n)
                .map(|i| {
                    let own = names.each_ref().map(|name| a.m[name][i]);
                    let fitted = std::array::from_fn(|c| v[i][k + f + c]);
                    unit(mix3(unit(own), unit(fitted), arms[i] * gain))
                })
                .collect();
            for (c, name) in names.iter().enumerate() {
                a.m.set(name, aim.iter().map(|v| v[c]).collect());
            }
        }
        a.m.edit(&format!("{side}bend"), |i, x| {
            mix(x, v[i][k + 6].clamp(0.33, 1.741), 0.59 * arms[i])
        });
    }
    for (k, key, gain) in [
        (14, "l_alpha", 0.737),
        (15, "l_knee", 0.737),
        (16, "r_alpha", 0.493),
        (17, "r_knee", 0.493),
        (18, "pitch", 0.5),
        (20, "hip_yaw", 0.5),
        (21, "chest_yaw", 0.5),
    ] {
        a.m.edit(key, |i, x| mix(x, v[i][k], legs[i] * gain));
    }
    a.m.edit("head_pitch", |i, x| {
        let early =
            0.05 * smoother(t[i], -0.584, -0.223) * (1. - smoother(t[i], d - 0.023, d + 0.218));
        mix(
            x,
            v[i][22].clamp(0.156, 0.56) + early,
            g.head_response * zone[i],
        )
    });
    // A higher leading knee goes with a shallower drive at the ankle and an
    // earlier receiving leg.
    let share = 0.62 + if bound { 0.23 } else { 0. };
    a.m.edit("height", |i, x| {
        mix(x, interp(t[i], &[0., d], &fit.heights), legs[i] * share)
    });
}

/// Clearance on the continuous path, also where the leading toe passes the
/// vertical edge between two frames.
fn guard_riser(a: &mut Air, feet: &mut [AirFoot; 2], q: &Jump, g: &Ledge, lip: f64, h: f64) {
    let samples = ((175. / q.hz).ceil() as usize).max(3);
    let danger = feet.each_ref().map(|foot| {
        let swept = Swept::new(a, foot, h);
        a.t.iter()
            .map(|t| {
                let mut need = f64::NEG_INFINITY;
                for k in 0..samples {
                    let part = -0.5 + k as f64 / (samples - 1) as f64;
                    for [y, z] in swept.at(t + part / q.hz) {
                        let d = z - lip;
                        let near = (-(d / 0.082).powi(2)).exp();
                        let clear = -q.drop + g.edge_space * near + d.min(0.) * 2.636;
                        need = need.max(clear.max(0.) - y);
                    }
                }
                need + 0.00031
            })
            .collect()
    });
    settle(a, feet, danger, 0.061, 0.011);
}

/// `fitted` adds the response to speed and rise to the plain jump.
pub(in crate::stride) fn solve(cfg: &Value, fitted: bool) -> Result<Response, AjianError> {
    let fail = |e: serde_json::Error| AjianError::Message(format!("Invalid rise settings: {e}"));
    let q: Jump = serde_json::from_value(cfg.clone()).map_err(fail)?;
    let g: Ledge = serde_json::from_value(cfg.clone()).map_err(fail)?;
    if let Some(text) = g.broken(&q) {
        return refuse(text);
    }
    let side = if q.left { -1. } else { 1. };
    let end = if q.exit_speed == 0. {
        q.speed
    } else {
        q.exit_speed
    };
    let mut p = g.jump(&q);
    let turn = route(&mut p, side * g.departure, q.drop, q.after, q.speed);
    let mut a = design(p)?;
    let (i, j, dist) = (a.i, a.j, a.dist);
    let push = effort(q.speed, g.drive);
    drive(&a.p, push, &a.t, i, i, &mut a.early, 0., false, 0.)?;
    let carry = effort(end, g.drive);
    drive(&a.p, carry, &a.t, j, j, &mut a.late, dist, true, q.drop)?;
    let (t, d) = (a.t.clone(), a.d);
    a.m.edit("head_pitch", |i, x| {
        let phase = smoother(t[i], -0.695, -0.28) * (1. - smoother(t[i], d - 0.208, d + 0.164));
        x + phase * (0.095 - 0.068 * q.drop.abs())
    });
    if fitted {
        blend_up(&mut a, &q, &g);
    }
    pelvis(&mut a);
    thorax(&mut a);
    let mut feet = turn.transfer(&mut a);
    let h = side * g.angle * RAD;
    let beam = |v: Vec3| v[2] * h.cos() - v[0] * h.sin();
    let (start, stop) = (beam(a.origin) + 0.182, beam(a.target) - 0.154);
    if stop < start + 0.171 {
        return refuse("No room to lift both feet");
    }
    let lip = mix(start, stop, g.point);
    guard_riser(&mut a, &mut feet, &q, &g, lip, h);
    let mut rows = join_runner(&mut a);
    if q.left {
        rows = action::mirror(&rows);
    }
    orient_world(&mut rows, g.angle);
    for row in &mut rows {
        row[2] -= lip;
    }
    let width = (rows.iter().map(|r| r[0].abs()).fold(0., f64::max) * 2. + 0.96).max(2.79);
    let along: Col = rows.iter().map(|r| r[2]).collect();
    let clock: Col = a.t.iter().map(|t| t - a.t[0]).collect();
    let land = clock[a.j];
    Ok(Response {
        events: json!([
            ["起跳", clock[a.i]],
            ["越过台沿", interp(0., &along, &clock)],
            ["落到台面", land],
            ["接跑", land + 0.663]
        ]),
        props: props(ledges(
            &[0.],
            &[0., -q.drop],
            along[0] - 1.51,
            along[a.n - 1] + 1.616,
            width,
            true,
        )),
        rows,
    })
}
