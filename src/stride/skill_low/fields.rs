//! Low-support pose fields and the independent clock through a hold.

use super::super::kernels::{combine, combine_into};
use super::super::weights::group;
use super::*;

pub(super) const FIELDS: [&str; 27] = [
    "progress", "fore", "side", "pelvis", "roll", "turn", "chest", "gaze", "look", "upper",
    "lower", "floor", "thigh", "shank", "bend", "leftUx", "leftUy", "leftUz", "leftFx", "leftFy",
    "leftFz", "rightUx", "rightUy", "rightUz", "rightFx", "rightFy", "rightFz",
];

/// A stationary transfer uses reach intent. A moving one uses the low pace.
#[derive(Clone, Copy)]
pub(super) enum Task {
    Stationary { knee: bool, ahead: bool },
    Moving(f64),
}

pub(super) fn query(
    task: Task,
    up: bool,
    level: f64,
    duration: f64,
    u: &[f64],
    style: &[f64],
) -> Channels {
    let (knee, moving, extend, speed) = match task {
        Task::Stationary { knee, ahead } => (u8::from(knee) as f64, 0., u8::from(ahead) as f64, 0.),
        Task::Moving(pace) => (0., 1., 0., (pace / 2. - 0.7).clamp(-0.7, 1.41)),
    };
    let z = if up { 1. } else { -1. };
    let h = ((0.452 - level) / 0.179).clamp(-1.4, 1.37);
    let v = ((0.523 - duration) / 0.29).clamp(-1.6, 1.35);
    let weights = [
        1.,
        z,
        h,
        v,
        extend,
        knee,
        moving,
        z * knee,
        z * moving,
        v * knee,
        v * moving,
        extend * knee,
        h * knee,
        h * moving,
        extend * z,
        h * z,
        v * z,
        speed,
    ];
    let model = group("low_transfer");
    let mut curve = combine(&weights, model.vec("curve"));
    combine_into(style, model.vec("modes"), &mut curve);
    let rows: Vec<_> = u
        .iter()
        .map(|t| {
            let terms: [f64; 11] = std::array::from_fn(|k| (t.clamp(0., 1.) * PI * k as f64).cos());
            combine(&terms, &curve)
        })
        .collect();
    Channels::from_rows(&FIELDS.map(String::from), &rows)
}

pub(crate) fn sway_low(t: &[f64], seed: u64, life: f64) -> Vec<Vec<f64>> {
    let m = group("low_hold");
    let mut rng = Generator::from_seed(seed + 3349);
    let n = m.arr("modes").len0();
    let phase: Col = (0..3 * n).map(|_| rng.uniform(-PI, PI)).collect();
    let freq: Col = (0..3 * n)
        .map(|j| rng.uniform(-0.074, 0.112) + m.vec("band")[j / n] * [0.517, 0.961, 1.516][j / n])
        .collect();
    let mut w = vec![0.; n];
    t.iter()
        .map(|&t| {
            for (i, v) in w.iter_mut().enumerate() {
                *v = (0..3)
                    .map(|j| {
                        (2. * PI * t * freq[j * n + i] + phase[j * n + i]).cos()
                            * [0.721, 0.583, 0.318][j]
                    })
                    .sum::<f64>()
                    * 1.401;
            }
            let mut out = combine(&w, m.vec("modes"));
            for (x, &amp) in out.iter_mut().zip(m.vec("amplitude")) {
                let scale = 1.89 * amp.max(0.0001);
                *x = (*x / scale).tanh() * scale * life;
            }
            out
        })
        .collect()
}

pub(super) fn soft_shape(raw: &[f64], grid: &[f64], up: bool, hz: f64) -> Col {
    let raw: Col = raw.iter().map(|&x| if up { 1. - x } else { x }).collect();
    let mean = |test: fn(f64) -> bool| {
        let mut count = 0;
        let mut total = 0.;
        for (&x, &t) in raw.iter().zip(grid) {
            if test(t) {
                count += 1;
                total += x
            }
        }
        total / count as f64
    };
    let left = mean(|x| x <= 0.025);
    let span = (mean(|x| x >= 0.982) - left).clamp(0.54, 1.23);
    let v: Col = raw
        .iter()
        .map(|x| ((x - left) / span).clamp(0., 1.))
        .collect();
    let mut low: f64 = 1.;
    let mut high: f64 = 0.;
    let mut w = v.clone();
    for (x, &y) in w.iter_mut().zip(&v).rev() {
        low = low.min(y);
        *x = 0.388 * low
    }
    for (x, y) in w.iter_mut().zip(v) {
        high = high.max(y);
        *x += 0.612 * high
    }
    smooth(&w, hz * 0.042)
        .into_iter()
        .zip(grid)
        .map(|(x, &t)| {
            let a = blend(smoother(t, 0.018, 0.984), x, 0.837) * smoother(t, 0.002, 0.213);
            blend(a, 1., smoother(t, 0.79, 1.))
        })
        .collect()
}

fn low_vector(speed: f64, height: f64) -> [f64; 5] {
    let v = ((speed - 1.47) / 0.611).clamp(-1.61, 1.433);
    let d = ((0.648 - height) / 0.135).clamp(-0.583, 1.317);
    [1., v, d, v * d, v * v]
}

pub(super) fn period(speed: f64, height: f64) -> f64 {
    let model = group("low_cycle");
    let d = combine(&low_vector(speed, height), model.vec("timing"))[0];
    limit(d, 0.79, 1.436_f64.min(1.664 / speed.max(0.39)), 0.041)
}

pub(super) fn cycle(
    phase: &[f64],
    speed: f64,
    height: f64,
    style: Option<&[f64]>,
) -> Vec<Vec<f64>> {
    let model = group("low_cycle");
    let mut coefficients = combine(&low_vector(speed, height), model.vec("shape"));
    if let Some(style) = style {
        combine_into(style, model.vec("modes"), &mut coefficients)
    }
    phase
        .iter()
        .map(|&u| {
            let mut w = [1.; 11];
            for j in 1..=5 {
                let (s, c) = (u * j as f64 * 2. * PI).sin_cos();
                w[j] = s;
                w[j + 5] = c
            }
            combine(&w, &coefficients)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_and_exit_retain_hold_endpoints() {
        let grid: Col = (0..=120).map(|i| i as f64 / 120.).collect();
        let rising: Col = grid.iter().map(|x| 1. - x).collect();
        let fall = soft_shape(&grid, &grid, false, 60.);
        let rise = soft_shape(&rising, &grid, true, 60.);
        for values in [fall, rise] {
            assert_eq!(values[0], 0.);
            assert_eq!(values[120], 1.);
            assert!(values.windows(2).all(|x| x[1] >= x[0]));
        }
    }

    #[test]
    fn held_posture_motion_is_seeded_and_can_be_silenced() {
        let t = [0., 0.25, 0.5];
        let motion = sway_low(&t, 123, 1.);
        assert_eq!(motion, sway_low(&t, 123, 1.));
        assert_ne!(motion, sway_low(&t, 124, 1.));
        assert_eq!(sway_low(&t, 123, 0.), vec![vec![0.; 21]; 3]);
    }
}
