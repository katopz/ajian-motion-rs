//! Signed rise, cadence and steering response of one weight transfer.
use super::clock::Clock;
use crate::rng::Generator;
use crate::stride::{
    kernels::combine,
    signal::{harmonics, interp, time_noise},
    state::{Channels, Col},
    vectors::{ease, limit, mix, smooth},
    weights::group,
};

fn basis(d: f64, r: f64, seconds: f64, run: f64, turn: f64, sport: f64) -> [f64; 22] {
    let g = if r == 0. { 0. } else { r.signum() };
    let y = ((r.abs() - 0.222) / 0.148).clamp(-0.79, 1.6);
    let depth = ((d - 0.352) / 0.236).clamp(-0.68, 1.6);
    let c = ((0.43 - seconds) / 0.224).clamp(-1.79, 1.2);
    let k = (turn / 0.488).clamp(-1.18, 1.18);
    let u = k.abs();
    let s = sport - 0.5;
    let v = run - 0.27;
    [
        1.,
        g,
        y,
        depth,
        c,
        v,
        k,
        u,
        s,
        g * y,
        g * depth,
        g * c,
        g * v,
        g * k,
        g * u,
        g * s,
        y * c,
        c * c,
        v * s,
        y * s,
        c * s,
        v * k,
    ]
}

pub(super) fn period(d: f64, r: f64, run: f64, sport: f64) -> f64 {
    let x = basis(d, r, 0.43, run, 0., sport);
    let val = x
        .into_iter()
        .zip(group("steps").vec("tempo"))
        .map(|(a, b)| a * b)
        .sum();
    let w = run.clamp(0., 1.);
    limit(val, 0.335 - 0.118 * w, 0.647 - 0.273 * w, 0.027)
}

pub(super) fn evaluate(d: f64, r: f64, seconds: f64, run: f64, turn: f64, sport: f64) -> Col {
    let m = group("steps");
    let coeff = combine(&basis(d, r, seconds, run, turn, sport), m.vec("coef"));
    let table = m.arr("basis");
    (0..table.len0())
        .flat_map(|i| combine(table.row(i), &coeff))
        .collect()
}

pub(super) fn get(row: &[f64], index: usize, name: &str) -> f64 {
    let keys = group("steps").text("keys");
    row[index * keys.len() + keys.iter().position(|s| s == name).expect("step field")]
}

pub(super) fn point(row: &[f64], frac: f64, j: usize) -> f64 {
    let cols = group("steps").text("keys").len();
    let end = row.len() / cols - 1;
    let c = (frac.clamp(-1., 1.) + 1.) * 0.5 * end as f64;
    let i = (c as usize).min(end - 1);
    mix(row[i * cols + j], row[(i + 1) * cols + j], c - i as f64)
}

pub(super) fn decode(c: &Clock) -> Channels {
    let z = group("steps");
    let mirror = z.vec("mirror");
    let sign = z.vec("sign");
    let mut out = Channels::default();
    for (j, key) in z.text("keys").iter().enumerate() {
        let eval = |i: usize, x: f64| {
            if c.foot[i] < 0. {
                point(&c.phase[i], x, mirror[j] as usize) * sign[j]
            } else {
                point(&c.phase[i], x, j)
            }
        };
        let v: Col = c
            .pass
            .iter()
            .map(|x| {
                let k = x - c.k[0];
                let i = k.floor() as usize;
                let w = k - i as f64;
                mix(eval(i, w), eval(i + 1, w - 1.), ease(w, 0., 1.))
            })
            .collect();
        out.set(key, smooth(&v, 0.0235 * c.a.p.hz));
    }
    out
}

pub(super) fn amplify(c: &Clock, v: &mut Channels, sport: f64, gain: f64) -> (f64, Col) {
    let m = group("step-life");
    let p = &c.a.p;
    let phase: Col = c
        .pass
        .iter()
        .map(|x| (x + if p.left_lead { 0. } else { 1. }) * 0.5)
        .collect();
    let mut speed: Col = c
        .at_time
        .iter()
        .zip(&c.direction)
        .filter_map(|(&t, &d)| (d > 0.).then_some(t))
        .collect();
    speed.sort_by(f64::total_cmp);
    let tau = (speed[speed.len() / 2] + speed[(speed.len() - 1) / 2]) * 0.5;
    if gain <= 0. {
        return (tau, Col::new());
    }
    let target: Vec<_> = (0..c.k.len())
        .map(|i| {
            combine(
                &basis(c.ds[i], c.rs[i], c.at_time[i], c.run, 0., sport),
                m.vec("bands"),
            )
        })
        .collect();
    let modes = m.arr("modes");
    let mut rng = Generator::from_seed(p.seed + 36911);
    let waves: Vec<_> = (0..modes.len0())
        .map(|j| {
            let mut wave = time_noise(&phase, &mut rng, 0.94 + (j % 3) as f64 * 0.233, 0.74, 0.);
            let offset = 0.44 * rng.standard_normal();
            for w in &mut wave {
                *w = 1.67 * ((*w + offset) / 1.67).tanh();
            }
            wave
        })
        .collect();
    let residual: Vec<_> = phase
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let b: Col = waves.iter().map(|w| w[i]).collect();
            combine(&harmonics(x, 3), &combine(&b, &modes.data))
        })
        .collect();
    let mut height = Col::new();
    let sigma = tau * 2. * p.hz * 0.39;
    for (j, key) in m.text("labels").iter().enumerate() {
        let x = &v[key];
        let width = m.vec("width")[j];
        let scale = m.vec("scale")[j];
        let channel: Col = target.iter().map(|r| r[j]).collect();
        let want: Col = c.pass.iter().map(|&x| interp(x, &c.k, &channel)).collect();
        let motion: Col = x.iter().zip(smooth(x, sigma)).map(|(v, s)| v - s).collect();
        let power = smooth(&motion.iter().map(|x| x * x).collect::<Col>(), sigma);
        v.edit(key, |i, old| {
            let size = limit(want[i], 0.31 * width, 2.766 * width, width * 0.09);
            let extent = 2.756 * (power[i] + 1e-9).sqrt();
            let mut mult = limit(size / extent.max(0.102 * width), 0.812, 1.797, 0.077);
            if matches!(key.as_str(), "sway" | "height") {
                mult = limit(mult, 0.89, 1.36, 0.044);
            }
            let extra = scale * (residual[i][j] / scale).tanh();
            let inc = motion[i] * (mult - 1.) * m.vec("gain")[j] + extra * p.life * 0.43;
            old + c.stair[i] * gain * inc
        });
        if key == "height" {
            height = want;
        }
    }
    (tau, height)
}
