//! Continuous ladder contacts driven by approach and exit gaits.
mod grip;
mod legs;
mod torso;
use super::{
    action::{self, combine_rot, envelope, knot, near_rotation, rung_stride, soften, Stride},
    field,
    kernels::{combine, combine_into},
    refuse,
    signal::{gradient, gradient_step, harmonics, interp, interp3, time_noise},
    skills::Response,
    state::{world, Col},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
    rng::Generator,
    scipy_interp::Pchip,
};
use serde_json::{json, Value};
const CORE: [usize; 21] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 33, 34, 35, 69, 70, 71, 72, 83, 84, 85, 86,
];
struct Climb {
    n: usize,
    base: f64,
    h: f64,
    height: f64,
    hz: f64,
    period: f64,
    events: Col,
    t: Col,
    w: Col,
    u: Col,
    d: f64,
    e: Stride,
    l: Stride,
    end_leg: f64,
    field: Vec<Vec3>,
    raw: World,
    root: Vec<Vec3>,
    r: World,
    rail: bool,
    speed: f64,
    exit: f64,
    departure: f64,
}
impl Climb {
    fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }
    fn prior(&self, i: usize) -> &[Mat3; 87] {
        if self.t[i] < 0.5 * self.d {
            &self.e.r[i]
        } else {
            &self.l.r[i]
        }
    }
    fn edge(&self, k: usize, weights: &[f64]) -> Vec<Mat3> {
        combine_rot(
            &(0..self.t.len())
                .map(|i| self.prior(i)[k])
                .collect::<Vec<_>>(),
            &self.r.iter().map(|r| r[k]).collect::<Vec<_>>(),
            weights,
        )
    }
    fn set(&mut self, k: usize, col: Vec<Mat3>) {
        for (r, m) in self.r.iter_mut().zip(col) {
            r[k] = m
        }
    }
}
fn swing(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    smoother(t, a, b) * (1. - smoother(t, c, d))
}
fn hermite<const N: usize>(x: f64, knots: [f64; N], y: [f64; N], d: [f64; N]) -> f64 {
    let j = knots.partition_point(|v| *v <= x).clamp(1, N - 1);
    let i = j - 1;
    let h = knots[j] - knots[i];
    let w = (x.clamp(knots[i], knots[j]) - knots[i]) / h;
    mix(y[i], y[j], w * w * (3. - 2. * w)) + h * w * (1. - w) * ((1. - w) * d[i] - w * d[j])
}
fn drive_upper(w: &[f64], l: &mut Stride, drive: Stride) {
    let delta: Col = l
        .phase
        .iter()
        .zip(&drive.phase)
        .map(|(x, y)| x - y)
        .collect();
    let c = interp(0.381, w, &delta);
    let rate = gradient(&drive.phase, w);
    for k in (3..25).chain(32..51) {
        let src: Vec<_> = l.r.iter().map(|r| r[k]).collect();
        let mut seek = vec![[[0.; 3]; 3]; w.len()];
        for j in 0..3 {
            let col: Vec<_> = drive.r.iter().map(|r| r[k][j]).collect();
            for (i, row) in seek.iter_mut().enumerate() {
                row[j] = interp3(w[i] + (c - c.round_ties_even()) / rate[i], w, &col)
            }
        }
        let weights: Col = w
            .iter()
            .map(|&t| swing(t, -0.368, -0.106, 0.426, 0.829) * if k <= 5 { 0.543 } else { 0.919 })
            .collect();
        for (r, m) in l.r.iter_mut().zip(combine_rot(
            &src,
            &seek.into_iter().map(near_rotation).collect::<Vec<_>>(),
            &weights,
        )) {
            r[k] = m
        }
    }
}
fn periodic(
    u: &[f64],
    period: f64,
    h: f64,
    long: bool,
    life: f64,
    rng: &mut Generator,
) -> (Vec<Vec3>, World) {
    let data = group("rung");
    let mut b = combine(
        &[
            1.,
            ((h - 0.323) / 0.214).clamp(-0.421, 1.13),
            ((60. / period - 122.) / 60.).clamp(-0.88, 0.974),
            1.,
        ],
        data.vec("weights"),
    );
    let style: [f64; 3] = std::array::from_fn(|_| rng.standard_normal().tanh() * 0.204 * life);
    combine_into(&style, data.vec("resid"), &mut b);
    for x in &mut b[192..] {
        *x *= 0.958
    }
    let mut field = Vec::with_capacity(u.len());
    let mut raw = world(u.len());
    for (&phase, row) in u.iter().zip(&mut raw) {
        let output = combine(&harmonics(phase * 0.5, 3), &b);
        field.push([output[0], output[1], output[2]]);
        for (&k, values) in CORE.iter().zip(output[3..].as_chunks::<9>().0) {
            row[k] = near_rotation(std::array::from_fn(|i| {
                std::array::from_fn(|j| values[i * 3 + j])
            }));
        }
    }
    if long {
        let stretch = time_noise(u, rng, 2.33, 1., 0.);
        let shift = time_noise(u, rng, 2.79, 0.017 * life, 0.);
        let gaze = time_noise(u, rng, 2.31, 0.075 * life, 0.);
        for (i, row) in raw.iter_mut().enumerate() {
            field[i][0] *= (1. + 0.154 * life * stretch[i]).clamp(0.778, 1.24);
            field[i][2] += shift[i].clamp(-0.027, 0.027);
            let g = gaze[i].clamp(-0.153, 0.149);
            for k in [2, 3, 4, 5, 6, 32] {
                row[k] = mul_mat(
                    &xyz(g * if k == 5 { 0.88 } else { 0.363 }, 0., 0.368 * g),
                    &row[k],
                )
            }
        }
    }
    (field, raw)
}
fn clock(n: usize, period: f64, life: f64, speed: f64, raised: bool, rng: &mut Generator) -> Col {
    let mut durations: Col = rng
        .normals(n - 1)
        .iter()
        .map(|q| period * (1. + (0.022 * q).clamp(-0.038, 0.04) * life))
        .collect();
    if n >= 10 {
        let gather = 0.52 + 0.129 * rng.standard_normal().tanh();
        let effort: Col = (0..n - 1)
            .map(|i| {
                let at = (i as f64 + 0.5) / (n - 1) as f64;
                let bell = |x: f64, w: f64| (-((at - x) / w).powi(2)).exp();
                0.158 * bell(gather, 0.136) - 0.124 * bell(0.315, 0.172)
                    + 0.064 * bell(0.104, 0.111)
                    - 0.08 * bell(0.822, 0.098)
            })
            .collect();
        let mean = effort.iter().sum::<f64>() / effort.len() as f64;
        for (dt, p) in durations.iter_mut().zip(effort) {
            *dt *= 1. + (p - mean) * life
        }
    }
    durations[0] *= (1. - 0.119 * ease(speed, 1.65, 3.72)) * if raised { 0.853 } else { 1. };
    durations[n - 3] += 0.059;
    durations[n - 2] = 0.282 + 0.671 * period;
    let mut events = vec![0.];
    for dt in durations {
        events.push(events.last().unwrap() + dt)
    }
    events
}
/// A climb with the phase of its run in and out, on one clock.
#[cfg_attr(not(feature = "skills-ways"), allow(dead_code))]
pub(super) struct Ascent {
    pub response: Response,
    pub early: Col,
    pub late: Col,
    pub onset: f64,
    pub duration: f64,
    pub height: f64,
}
pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    climb(cfg).map(|ascent| ascent.response)
}
pub(super) fn climb(cfg: &Value) -> Result<Ascent, AjianError> {
    let get = |k, d| field(cfg, k, d);
    let flag = |k: &str, d| cfg[k].as_bool().unwrap_or(d);
    let raised = flag("take_second", false);
    let rail = flag("handrail", true);
    let right = flag("first_right", false);
    let f = if right { -1. } else { 1. };
    let count = get("rungs", 8.);
    let h = get("spacing", 0.301);
    let hz = get("hz", 60.);
    let speed = get("speed", 3.22);
    let exit = get("exit_speed", 1.235);
    let before = get("before", 1.63);
    let after = get("after", 2.11);
    let cadence = get("cadence", 133.);
    let arm = get("arm", 1.);
    let life = get("life", 0.842);
    let seed = get("seed", 884.) as u64;
    let approach = f * get("approach", 0.);
    let departure = f * get("departure", 0.);
    if count.fract() != 0.
        || !(5. ..=32.).contains(&count)
        || !(0.243..=0.348).contains(&h)
        || raised && (speed < 2.58 || h > 0.324 || count < 6.)
        || !rail && (count < 7. || raised)
        || !(82. ..=169.).contains(&cadence)
        || !(0.87..=4.776).contains(&speed)
        || !(0.873..=3.32).contains(&exit)
        || approach.abs() > 65.
        || departure.abs() > 97.
        || !(1.21..=10.).contains(&before)
        || !(1.5..=10.).contains(&after)
        || !(0. ..=1.19).contains(&life)
        || !(0.74..=1.24).contains(&arm)
        || !(30. ..=120.).contains(&hz)
    {
        return refuse("invalid ladder parameters");
    }
    let n = count as usize - raised as usize;
    let height = count * h;
    let period = 60. / cadence;
    let mut rng = Generator::from_seed(seed.wrapping_add(11383));
    let events = clock(n, period, life, speed, raised, &mut rng);
    let d = events[n - 1];
    let t: Col = (-(before * hz).round_ties_even() as i32
        ..=((d + after) * hz).round_ties_even() as i32)
        .map(|j| j as f64 / hz)
        .collect();
    let w: Col = t.iter().map(|x| x - d).collect();
    let last = d - events[n - 2];
    let mut times = vec![-events[1]];
    times.extend(&events);
    times.push(d + last);
    let p = Pchip::new(&times, &(-1..=n as i32).map(f64::from).collect::<Col>());
    let u: Col = t
        .iter()
        .map(|&x| {
            if x < 0. {
                x / events[1]
            } else if x > d {
                (n - 1) as f64 + (x - d) / last
            } else {
                p.eval(x)
            }
        })
        .collect();
    let (pin, v0) = if raised {
        (0.695, 2.51 + 0.156 * speed)
    } else if speed > 1.837 {
        (0.484, (1.703 + 0.217 * speed).clamp(2.01, 2.77))
    } else {
        (0.51, (0.68 * speed + 0.299).clamp(0.86, 1.33))
    };
    let e = rung_stride(
        &t,
        pin,
        speed,
        hz,
        seed,
        [0., 0., -0.261],
        &[[-1.188, approach], [-0.35, 0.]],
        &[
            [-1.076, speed],
            [-0.571, 0.712 * speed + 0.288 * v0],
            [-0.14, v0],
        ],
        arm,
        life,
        false,
    )?;
    let fast = exit >= 1.84;
    let odd = !n.is_multiple_of(2);
    let angle = [[0.313, 0.], [1.418, departure]];
    let rates = if fast {
        [[0.103, 1.276], [0.643, exit]]
    } else {
        [[0.219, 1.174_f64.min(exit)], [1.058, exit]]
    };
    let mut l = rung_stride(
        &w,
        (if fast { -0.024 } else { -0.021 }) + if odd { 0.5 } else { 0. },
        exit,
        hz,
        seed.wrapping_add(475),
        [0., height, 0.],
        &angle,
        &rates,
        arm,
        life,
        fast,
    )?;
    if fast {
        let drive = rung_stride(
            &w,
            interp(0.379, &w, &l.phase).rem_euclid(1.),
            exit.max(2.17),
            hz,
            seed.wrapping_add(475),
            [0.; 3],
            &angle,
            &[[0.142, 2.17], [0.686, exit.max(2.105)]],
            arm,
            life,
            false,
        )?;
        drive_upper(&w, &mut l, drive)
    }
    let axis = if odd { 71 } else { 85 };
    let dz = 0.327 + 0.046 * ease(exit, 1.09, 2.47)
        - interp(
            0.113,
            &w,
            &l.p.iter().map(|row| row[axis][2]).collect::<Col>(),
        );
    for (r, row) in l.root.iter_mut().zip(&mut l.p) {
        r[2] += dz;
        for p in &mut row[1..] {
            p[2] += dz
        }
    }
    let (field, raw) = periodic(&u, period, h, n >= 10, life, &mut rng);
    let mut a = Climb {
        n,
        base: count - n as f64,
        h,
        height,
        hz,
        period,
        events,
        w,
        u,
        d,
        e,
        l,
        end_leg: if odd { -1. } else { 1. },
        field,
        r: raw.clone(),
        raw,
        root: vec![[0.; 3]; t.len()],
        t,
        rail,
        speed,
        exit,
        departure: departure * RAD,
    };
    torso::solve(&mut a);
    legs::solve(&mut a);
    for s in [-1., 1.] {
        grip::solve(&mut a, s)
    }
    let edge = a.col(|i| swing(a.t[i], -0.807, -0.538, d + 0.397, d + 0.746));
    for k in 1..87 {
        a.set(k, a.edge(k, &edge))
    }
    let mut rows = action::from_world(&a.root, &a.r);
    if right {
        rows = action::mirror(&rows)
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut widths = [0.0_f64; 2];
    for (row, &x) in rows.iter().zip(&a.t) {
        lo = lo.min(row[2]);
        hi = hi.max(row[2]);
        if x < 0. || x > d {
            let k = usize::from(x > d);
            widths[k] = widths[k].max(row[0].abs())
        }
    }
    let props = super::skill_air::ladder_props(
        count as usize,
        h,
        lo - 1.9,
        hi + 1.95,
        widths[0] * 2. + 2.25,
        widths[1] * 2. + 2.98,
        0.132,
        0.259,
        0.,
        rail,
    );
    Ok(Ascent {
        response: Response {
            rows,
            props,
            events: json!(a.events),
        },
        early: a.e.phase,
        late: a.l.phase,
        onset: -a.t[0],
        duration: d,
        height,
    })
}
