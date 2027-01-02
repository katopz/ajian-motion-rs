//! How well two clips continue each other, from seventeen landmarks on both
//! sides of a cut.
use super::{tape::wrap, track::Track};
use crate::{
    format::AjianError,
    linalg::{dot3, mv, Vec3},
    stride::{refuse, state::Col, vectors::*, weights::group},
};

/// The landmarks that describe a limb, among the seventeen.
const LIMBS: [usize; 12] = [1, 2, 4, 5, 7, 8, 10, 11, 12, 14, 15, 16];
const LAGS: [f64; 3] = [2., 5., 8.];
const TORSO: [usize; 6] = [1, 2, 3, 6, 9, 13];
const HANDS: [usize; 4] = [4, 5, 7, 8];
const LOW: [usize; 6] = [10, 11, 12, 14, 15, 16];
const FEET: [usize; 4] = [11, 12, 15, 16];
const MARKS: usize = super::track::MARKS.len();

/// One side of a cut in the frame of its own body.
struct Side {
    code: Vec<f32>,
    origin: Vec3,
    heading: f64,
    body: [Vec3; MARKS],
    /// Mean speed of each mark over the three lags.
    vel: [Vec3; MARKS],
    omega: f64,
}

fn facing(p: &[Vec3; MARKS]) -> f64 {
    let v = add(scale(sub(p[6], p[3]), 0.6), scale(sub(p[13], p[9]), 0.8));
    (-v[2]).atan2(v[0])
}

impl Side {
    /// `way` is -1 to look back from frame `at`, 1 to look ahead.
    fn new(c: &Track, at: isize, way: f64, level: f64) -> Result<Self, AjianError> {
        let last = c.marks.len() as f64 - 1.;
        let moments = LAGS.map(|lag| at as f64 + way * lag * c.hz / 30.);
        if moments.iter().any(|m| *m < -0.00001 || *m > last + 0.00001) || at < 0 {
            return refuse("Short alignment history");
        }
        let now = &c.marks[at as usize];
        let heading = facing(now);
        let turn = ry(-heading);
        let near = moments.map(|m| {
            let m = m.clamp(0., last);
            let i = m.floor() as usize;
            let (a, b) = (&c.marks[i], &c.marks[(i + 1).min(c.marks.len() - 1)]);
            std::array::from_fn::<Vec3, MARKS, _>(|k| mix3(a[k], b[k], m - i as f64))
        });
        let rate = LAGS.map(|lag| 30. * way / lag);
        let spin: [f64; 3] = std::array::from_fn(|j| wrap(facing(&near[j]) - heading) * rate[j]);
        let body = now.map(|p| mv(&turn, sub(p, now[0])));
        let lags: [[Vec3; MARKS]; 3] = std::array::from_fn(|j| {
            std::array::from_fn(|k| scale(mv(&turn, sub(near[j][k], now[k])), rate[j]))
        });
        let mut code = Vec::with_capacity(157);
        let mut push = |v: Vec3, k: f64| code.extend(v.map(|x| (x * k).clamp(-5., 5.) as f32));
        for k in LIMBS {
            push(body[k], 2.4);
        }
        for lag in &lags {
            for k in LIMBS {
                push(sub(lag[k], lag[0]), 1. / 1.65);
            }
        }
        for lag in &lags {
            push(lag[0], 0.62);
        }
        push(spin, 0.46);
        code.push(((now[0][1] - level - 0.84) * 2.8).clamp(-5., 5.) as f32);
        Ok(Self {
            code,
            origin: now[0],
            heading,
            body,
            vel: std::array::from_fn(|k| {
                let [a, b, c] = lags.map(|lag| lag[k]);
                add(add(scale(a, 0.46), scale(b, 0.39)), scale(c, 0.15))
            }),
            omega: 0.48 * spin[0] + 0.32 * spin[1] + 0.20 * spin[2],
        })
    }
}

/// Three normalized layers with residuals, then four outputs.
fn network(input: &[f32]) -> [f64; 4] {
    let net = group("line_registration");
    let mut x = input.to_vec();
    for k in 0..3 {
        let layer = |name: &str| net.vec(&format!("{name}{k}"));
        let y: Vec<f32> = layer("w")
            .chunks_exact(x.len())
            .zip(layer("b"))
            .map(|(w, b)| {
                let sum: f32 = w.iter().zip(&x).map(|(w, x)| *w as f32 * x).sum();
                sum + *b as f32
            })
            .collect();
        let n = y.len() as f32;
        let mean = y.iter().sum::<f32>() / n;
        let size = (y.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n + 1e-5).sqrt();
        x = y
            .iter()
            .zip(layer("g").iter().zip(layer("t")))
            .enumerate()
            .map(|(i, (v, (g, t)))| {
                let u = (v - mean) / size * *g as f32 + *t as f32;
                let rest = if k > 0 { 0.38 * x[i] } else { 0. };
                u / (1. + (-u).exp()) + rest
            })
            .collect();
    }
    let (w, b) = (net.vec("w3"), net.vec("b3"));
    std::array::from_fn(|i| {
        let row = &w[i * x.len()..(i + 1) * x.len()];
        b[i] + row
            .iter()
            .zip(&x)
            .map(|(w, x)| w * f64::from(*x))
            .sum::<f64>()
    })
}

struct Forecast {
    displacement: Vec3,
    turn: f64,
    fit: f64,
    base: f64,
}

/// Where the body goes over `g` removed frames at 30 Hz.
fn predict(a: &Side, b: &Side, g: f64) -> Forecast {
    let mut code = a.code.clone();
    code.extend(&b.code);
    code.extend(
        a.code[..36]
            .iter()
            .zip(&b.code)
            .map(|(a, b)| (a - b) * 1.45),
    );
    code.extend([(g / 12.) as f32, (3. / g) as f32]);
    let phi = (g + 1.) / 30.;
    let w = network(&code);
    let base = (0.5 * (a.omega + b.omega) * phi).clamp(-1.65, 1.65);
    let v = scale(add(a.vel[0], mv(&ry(base), b.vel[0])), 0.5);
    Forecast {
        displacement: [(v[0] + w[0]) * phi, 0., (v[2] + w[1]) * phi],
        turn: base + w[2] * phi / 0.41,
        fit: w[3],
        base,
    }
}

fn rms(v: impl Iterator<Item = Vec3>) -> f64 {
    let (n, sum) = v.fold((0., 0.), |(n, s), v| (n + 3., s + dot3(v, v)));
    (sum / n).sqrt()
}

/// How a foot presses on the floor, how far ahead it is, and its height.
fn stance(s: &Side, vel: &[Vec3; MARKS], foot: usize) -> [f64; 4] {
    let floor = f64::from(s.code[156]) / 2.8 + 0.84;
    let y = (s.body[foot][1] + floor - 0.076).min(s.body[foot + 1][1] + floor - 0.022);
    let speed = length(s.vel[foot]).min(length(s.vel[foot + 1]));
    let hold = (-(speed / 0.841).powi(2)).exp() * (-((y - 0.048).max(0.) / 0.14).powi(2)).exp();
    [hold, s.body[foot][2], vel[foot][2], y]
}

/// The features of a cut that the timing score reads.
fn features(a: &Side, b: &Side, pred: &Forecast, g: f64) -> Vec<f32> {
    let dt = (g + 1.) / 30.;
    let relative = |s: &Side| s.vel.map(|v| sub(v, s.vel[0]));
    // The rounded code is what the score was fitted on.
    let first = |s: &Side| {
        std::array::from_fn::<Vec3, 12, _>(|k| {
            std::array::from_fn(|c| f64::from(s.code[36 + 3 * k + c] * 1.65))
        })
    };
    let h = ry(pred.turn);
    let x1 = &a.body;
    let x2 = b.body.map(|v| mv(&h, v));
    let av = relative(a);
    let bv = relative(b).map(|v| mv(&h, v));
    let (v1, v2) = (first(a), first(b));
    let each = |f: &dyn Fn(usize) -> Vec3| std::array::from_fn::<Vec3, MARKS, _>(f);
    let slow = each(&|k| scale(add(av[k], bv[k]), 0.5));
    let d = each(&|k| sub(x2[k], x1[k]));
    let change = each(&|k| sub(bv[k], av[k]));
    let pos = each(&|k| sub(d[k], scale(slow[k], dt)));
    let (u, v) = (mv(&h, b.vel[0]), a.vel[0]);
    let dv = sub(u, v);
    let avg = scale(add(v, u), 0.5);
    let flat = |v: Vec3| v[0].hypot(v[2]);
    let pace = flat(avg);
    let (ya, yb) = (a.code[156], b.code[156]);
    let miss = sub(pred.displacement, [avg[0] * dt, 0., avg[2] * dt]);
    let mut y = vec![
        dt,
        dt * dt,
        pred.fit,
        pred.turn.abs(),
        (pred.turn - pred.base).abs(),
        (a.omega - b.omega).abs(),
        flat(dv),
        dv[1].abs(),
        pace,
        avg[1].abs(),
        f64::from((ya - yb).abs()),
        length(miss),
        f64::from(ya.min(yb)),
        f64::from(ya - yb),
    ];
    let mut limbs = |r: &[usize]| {
        let of = |v: &[Vec3; MARKS]| rms(r.iter().map(|&k| v[k]));
        let (gap, jump, drift, speed) = (of(&d), of(&change), of(&pos), of(&slow));
        let along = r.iter().map(|&k| dot3(d[k], slow[k])).sum::<f64>() / r.len() as f64;
        let reach = (speed * dt).max(0.029);
        y.extend([
            gap,
            jump,
            drift,
            speed,
            along,
            jump * dt,
            speed * dt,
            gap / reach,
        ]);
    };
    limbs(&TORSO);
    limbs(&HANDS);
    limbs(&LOW);
    limbs(&FEET);
    let quick: [Vec3; 12] = std::array::from_fn(|i| {
        let v = scale(add(v1[i], mv(&h, v2[i])), 0.5);
        sub(d[LIMBS[i]], scale(v, dt))
    });
    y.extend([
        rms(quick[..6].iter().copied()),
        rms(quick[6..].iter().copied()),
    ]);
    for k in [4, 5, 10, 11, 14, 15] {
        y.extend([length(pos[k]), length(d[k]), length(change[k])]);
    }
    let holds = [11, 15].map(|foot| {
        let [ca, za, va, ya] = stance(a, &av, foot);
        let [cb, zb, vb, yb] = stance(b, &bv, foot);
        y.extend([
            ca * cb,
            (ca - cb).abs(),
            (za - zb).abs(),
            (va - vb).abs(),
            (ya - yb).abs(),
        ]);
        (ca, cb)
    });
    y.push(holds[0].0 * holds[1].1 + holds[1].0 * holds[0].1);
    // Steps and arms swing at a cadence that grows with the speed.
    let cycle = (4.695 + 1.123 * pace).clamp(4.913, 10.916);
    for (j, k) in [(11, 15), (10, 14), (5, 8)] {
        let v = x1[j][2] - x1[k][2];
        let w = x2[j][2] - x2[k][2];
        let va = (av[j][2] - av[k][2]) / cycle;
        let vb = (bv[j][2] - bv[k][2]) / cycle;
        let e = wrap((-vb).atan2(w) - (-va).atan2(v) - cycle * (dt + 0.076));
        y.extend([e.sin(), e.cos(), e.abs(), v.hypot(va), w.hypot(vb)]);
    }
    y.iter().map(|v| *v as f32).collect()
}

fn timing(y: &[f32]) -> f64 {
    let net = group("line_pace");
    let (a, b, c) = (net.vec("A"), net.vec("b"), net.vec("c"));
    let x: Col = y
        .iter()
        .zip(net.vec("center").iter().zip(net.vec("sigma")))
        .map(|(y, (m, s))| ((f64::from(*y) - m) / s).clamp(-6., 6.))
        .collect();
    (0..b.len())
        .map(|j| {
            let sum: f64 = x
                .iter()
                .enumerate()
                .map(|(i, v)| v * a[i * b.len() + j])
                .sum();
            (sum + b[j]).tanh() * c[j]
        })
        .sum()
}

/// What the learned model thinks of cutting from `i` to `j`.
pub(super) struct Opinion {
    pub turn: f64,
    pub timing: f64,
    pub forecast: f64,
}

pub(super) fn judge(
    a: &Track,
    b: &Track,
    (i, j): (usize, usize),
    theta: f64,
) -> Result<Opinion, AjianError> {
    let mut out = Opinion {
        turn: 0.,
        timing: 0.,
        forecast: 0.,
    };
    for g in [3., 6.] {
        let gap = (((g + 1.) * a.hz / 30.).round_ties_even() as isize).max(2);
        let s = Side::new(a, i as isize - gap / 2, -1., a.level)?;
        let r = Side::new(b, j as isize + gap - gap / 2, 1., 0.)?;
        let pred = predict(&s, &r, g);
        out.timing += 0.5 * timing(&features(&s, &r, &pred, g));
        let turn = wrap(pred.turn + s.heading - r.heading);
        out.turn += 0.5 * wrap(turn - theta).abs();
        let h = ry(theta);
        let moved = sub(
            add(s.origin, mv(&ry(s.heading), pred.displacement)),
            mv(&h, r.origin),
        );
        let origin = sub(a.root(i), mv(&h, b.root(j)));
        let miss = sub(origin, moved);
        out.forecast += 0.5 * miss[0].hypot(miss[2]);
    }
    Ok(out)
}
