//! Phase-conditioned bends for the moving pickup controllers.
use super::{
    action::fk,
    feet, field,
    kernels::combine,
    phase, pose,
    signal::{gradient, interp},
    skill_landing::{intervals, markers},
    skill_recover::directed::derivative,
    skill_walk,
    skills::normalize,
    state::{Col, Foot, State},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{logaddexp, mv, np_sum, tr, Vec3},
    scipy_interp::cubic_spline_clamped,
};
use serde_json::{json, Value};
mod score;
mod swing;

pub(super) struct Corner {
    pub rows: Vec<Col>,
    pub heading: Col,
    pub v: Col,
    pub path: Vec<Vec3>,
    pub events: Vec<(String, f64)>,
}
struct Bend {
    centre: f64,
    width: f64,
    turn: f64,
    apex: f64,
}
struct Prior {
    request: [f64; 5],
    weights: Col,
    confidence: f64,
    guess: f64,
    old: f64,
}
fn ring(x: f64) -> f64 {
    (x + 0.5).rem_euclid(1.) - 0.5
}

fn request(a: &State, q: &Bend) -> [f64; 5] {
    let grid: [f64; 67] = std::array::from_fn(|i| i as f64 * 0.02 - 0.66);
    let sample = |x: &[f64]| grid.map(|u| interp(u + q.centre, &a.t, x));
    let h = sample(&a.heading);
    let sign = q.turn.signum();
    let angle = smooth(
        &h.map(|x| (x - h[33]) * sign),
        0.115 / (grid[32] - grid[31]),
    );
    let v = smooth(&sample(&a.v), 0.115 / (grid[32] - grid[31]));
    let avg = |x: &[f64], lo: usize, hi: usize| np_sum(&x[lo..=hi]) / (hi + 1 - lo) as f64;
    let pre = avg(&v, 3, 16);
    let post = avg(&v, 50, 63);
    let mild = (0.5 * (pre + post)).max(0.4);
    let turn = (avg(&angle, 52, 64) - avg(&angle, 2, 14)).clamp(0.15, 2.85);
    let slip = avg(&angle, 41, 48) - avg(&angle, 18, 25);
    [
        mild,
        turn,
        ((post - pre) / mild).clamp(-1.13, 1.13),
        (avg(&v, 27, 39) / mild).clamp(0.33, 1.23),
        (slip / turn).clamp(0.15, 0.98),
    ]
}
fn design([s, a, g, d, b]: [f64; 5]) -> Col {
    let z = ((s - 1.73) / 1.21).tanh();
    let angle = (a - 1.19) / 1.21;
    let walk = ((s - 1.61) / 0.36).tanh();
    let brake = ((1. - d) / 0.36).clamp(-0.55, 1.52);
    let rate = ((b - 0.5) * 2.).clamp(-0.73, 1.);
    let mut x = Vec::with_capacity(48);
    x.extend([
        1.,
        z,
        angle,
        walk,
        g,
        brake,
        rate,
        z * angle,
        z * brake,
        walk * rate,
        g * walk,
        g * g,
        rate * brake,
        g * angle,
        rate * angle,
        g * brake,
    ]);
    for speed in [0.8, 1.37, 2.01, 2.74, 3.83] {
        for arc in [0.59, 1.22, 1.84, 2.52] {
            x.push((-((s - speed).powi(2) / 0.375 + (a - arc).powi(2) / 0.431)).exp());
        }
    }
    x
}

impl Prior {
    fn measure(a: &State, q: &Bend) -> Self {
        let req = request(a, q);
        let [s, t, g, d, b] = req;
        let x = design([
            s.clamp(0.64, 3.21),
            t.clamp(0.51, 2.1),
            g.clamp(-0.42, 0.43),
            d.clamp(0.682, 1.083),
            b.clamp(0.43, 0.875),
        ]);
        let mut p = combine(&x, group("turn_support").vec("W"));
        let peak = (0..p.len()).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap();
        let best = p[peak];
        // Relative support odds around the circular phase grid.
        for v in &mut p {
            let probability = 1. / (1. + (best - *v).exp());
            *v = probability / (1. - probability);
        }
        let total = np_sum(&p);
        let (mut re, mut im) = (0., 0.);
        for (k, v) in p.iter_mut().enumerate() {
            *v /= total;
            let (sin, cos) = (PI2 * (k as f64 / 12.)).sin_cos();
            re += *v * cos;
            im += *v * sin;
        }
        let confidence = (1. - smoother(s, 1.93, 3.226))
            * (1. - 0.82 * smoother(g.abs(), 0.217, 0.62))
            * smoother(t, 0.25, 0.685)
            * (1. - 0.874 * smoother(t, 2.12, 2.89))
            * smoother(d, 0.47, 0.716)
            * smoother(re.hypot(im), 0.206, 0.621);
        let [u, v, w] = [11, 12, 13].map(|offset| p[(peak + offset) % 12].max(1e-7).ln());
        let guess =
            ((peak as f64 + (0.5 * (u - w) / (u - 2. * v + w).min(-1e-6)).clamp(-0.5, 0.5)) / 12.)
                .rem_euclid(1.);
        let old = interp(q.centre, &a.t, &a.phi).rem_euclid(1.);
        Self {
            request: req,
            weights: p,
            confidence,
            guess,
            old,
        }
    }
    fn candidates(&self, q: &Bend) -> Col {
        let mut shifts = vec![0.];
        let side = if q.turn > 0. { 0.5 } else { 0. };
        let aim = |x: f64| {
            ring(
                (x + 0.263 - 0.019 * smoother(q.apex, 1.19, 2.98) + side).rem_euclid(1.) - self.old,
            )
        };
        if self.confidence > 0.054 {
            let width = 0.054 + 0.047 * (1. - self.confidence);
            shifts.extend([
                aim(self.guess) * self.confidence,
                aim((self.guess - width).rem_euclid(1.)),
                aim((self.guess + width).rem_euclid(1.)),
            ]);
            if self.confidence < 0.64 {
                shifts.push(aim(self.guess));
            }
        } else if q.apex > 1.67 {
            shifts
                .extend([-0.131, 0.131].map(|d| aim((self.old - side - 0.254 + d).rem_euclid(1.))));
        }
        shifts
    }
    fn upper(&self, a: &mut State, q: &Bend) {
        let m = group("turn_upper");
        let req = std::array::from_fn(|i| self.request[i].clamp(m.vec("lo")[i], m.vec("hi")[i]));
        let mut x = design(req);
        let phase =
            PI2 * (interp(q.centre, &a.t, &a.phi) - if q.turn > 0. { 0.5 } else { 0. } - 0.258);
        for factor in [1., req[0] - 1.25, req[1] - 1.2, req[2], req[3] - 0.9] {
            x.extend([phase.cos() * factor, phase.sin() * factor]);
        }
        x.extend([(2. * phase).cos(), (2. * phase).sin()]);
        let raw = combine(&x, m.vec("coeff"));
        let mut knots = vec![-0.862, -0.799];
        knots.extend(m.vec("times"));
        knots.extend([0.799, 0.862]);
        let curves = [0.172, 0.103, 0.148, 0.067, 0.101]
            .into_iter()
            .enumerate()
            .map(|(k, cap)| {
                let mut values = vec![0.; knots.len()];
                for (v, y) in values[2..].iter_mut().zip(raw.iter().skip(k).step_by(5)) {
                    *v = cap * (y / cap).tanh();
                }
                cubic_spline_clamped(&knots, &values)
            })
            .collect::<Vec<_>>();
        let [s, t, g, ..] = self.request;
        let gain = (0.151 + 0.849 * (1. - smoother(s, 1.82, 3.47)))
            * smoother(t, 0.155, 0.611)
            * (0.659 + 0.341 * self.confidence)
            * (1. - 0.495 * smoother(g.abs(), 0.22, 0.59));
        for i in 0..a.n() {
            let t = a.t[i] - q.centre;
            let fade = smoother(t, -0.802, -0.603) * (1. - smoother(t, 0.603, 0.802));
            let [eyes, hip, thorax, bank, roll]: [f64; 5] = std::array::from_fn(|k| {
                curves[k].eval(t.clamp(-0.805, 0.805))
                    * (q.turn.signum() * gain * fade)
                    * m.vec("gain")[k]
            });
            a.extra_yaw[i] += hip;
            a.pose_lead[i] += thorax;
            if let Some(arms) = &mut a.arms_turn {
                arms[i] += 0.67 * thorax + 0.13 * hip;
            }
            a.gaze_lead[i] += eyes - 0.33 * thorax;
            a.extra_side[i] += bank;
            a.tilt_corr[i] += roll;
        }
    }
}

pub(super) fn solve(cfg: &Value) -> Result<Corner, AjianError> {
    let speed = field(cfg, "speed", 1.34);
    let v = |key| match field(cfg, key, 0.) {
        0. => speed,
        x => x,
    };
    let w = field(cfg, "duration", 1.287);
    let before = field(cfg, "turn_at", 2.) - 0.5 * w;
    let after = field(cfg, "seconds", 4.) - field(cfg, "turn_at", 2.) - 0.5 * w;
    let t = before + 0.5 * w;
    let turn = field(cfg, "angle", 0.);
    let apex = v("apex");
    let exit = v("exit");
    let q = Bend {
        centre: t,
        width: w,
        turn,
        apex,
    };
    let mut gait = skill_walk::gait(
        &json!({"gait":"mix","version":"D_multi","seconds":before+w+after,"hz":cfg["hz"],"speed":speed,"seed":cfg["seed"],"phase":cfg["phase"],"life":cfg["life"]}),
    )?;
    gait.angles = vec![
        [t - 0.5 * w, 0.],
        [t - 0.31 * w, 0.106 * turn],
        [t, 0.5 * turn],
        [t + 0.31 * w, 0.894 * turn],
        [t + 0.5 * w, turn],
    ];
    gait.speeds = vec![
        [t - 0.70 * w, speed],
        [t - 0.048 * w, apex],
        [t + 0.65 * w, exit],
    ];
    if speed.max(apex).max(exit) > 3.76 {
        gait.burst = gait
            .speeds
            .iter()
            .map(|&[at, v]| {
                [
                    at,
                    interp(v, &[2.81, 3.74, 4.69, 5.32], &[0., 0.096, 0.84, 1.]),
                ]
            })
            .collect();
    }
    let mut prior = None;
    let initial = phase::with_phase(gait.clone(), &[], |a| prior = Some(Prior::measure(a, &q)))?;
    let prior = prior.expect("initialized clock");
    let mut first = Some(initial);
    let mut seen = Col::new();
    let mut best = None;
    let mut low = f64::INFINITY;
    for shift in prior.candidates(&q) {
        if seen.iter().any(|&s| ring(shift - s).abs() < 0.012) {
            continue;
        }
        seen.push(shift);
        let mut a = if let Some(a) = first.take() {
            a
        } else {
            phase::with_phase(gait.clone(), &[], |a| {
                for v in &mut a.phi {
                    *v += shift;
                }
            })?
        };
        prior.upper(&mut a, &q);
        let (mut r, feet) = feet::adjusted_legs(&mut a, swing::repair);
        pose::torso(&mut a, &mut r);
        pose::arms(&mut a, &mut r);
        let mut rows = pose::Solved::pack_rows(&a, &r);
        normalize(&mut rows)?;
        let cost = score::risk(&a, &q, &prior, &feet, &rows, shift);
        if cost < low {
            low = cost;
            let w = a.window.clone();
            best = Some(Corner {
                rows,
                heading: a.heading[w.clone()].to_vec(),
                v: a.v[w.clone()].to_vec(),
                path: a.path[w].to_vec(),
                events: vec![
                    ("进弯前".into(), before - 0.302),
                    ("开始转向".into(), before),
                    ("换重心".into(), t),
                    ("出弯".into(), before + q.width),
                ],
            });
        }
    }
    best.ok_or(AjianError::Arithmetic("No finite turning trajectory"))
}
