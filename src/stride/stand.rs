//! `movement/stride/stand.py`: quiet standing, and the preparation and
//! settling around a stop.

use super::state::{Channels, Col, State};
use super::vectors::{mix, PI2};
use super::weights::group;
use crate::rng::Generator;
use std::f64::consts::PI;

pub fn stance_signal(
    t: &[f64],
    seed: u64,
    width: f64,
    stagger: &[f64],
    weight: &[f64],
    life: f64,
) -> Channels {
    let model = group("quiet");
    let mut rng = Generator::from_seed(seed + 1883);
    let response = model.arr("response");
    let modes = model.arr("modes");
    let (bands, channels, latents) = (modes.shape[0], modes.shape[1], modes.shape[2]);
    let hz = model.vec("hz");
    let freq: Vec<f64> = (0..bands * latents)
        .map(|i| hz[i / latents] + rng.uniform(-0.069, 0.069))
        .collect();
    let shift: Vec<f64> = (0..bands * latents).map(|_| rng.uniform(-PI, PI)).collect();
    let mode = |h: usize, c: usize, k: usize| {
        let at = 2 * ((h * channels + c) * latents + k);
        (modes.data[at], modes.data[at + 1])
    };
    // The modes are complex64, so upstream sums this envelope in f32.
    let cap: Vec<f32> = (0..channels)
        .map(|c| {
            let power = (0..bands).fold(0.0f32, |sum, h| {
                sum + (0..latents).fold(0.0f32, |s, k| {
                    let (re, im) = mode(h, c, k);
                    let (re, im) = ((re as f32).abs(), (im as f32).abs());
                    // numpy's complex64 `abs`.
                    let q = re.min(im) / re.max(im);
                    let size = re.max(im) * q.mul_add(q, 1.0).sqrt();
                    s + size * size
                })
            });
            2.3f32 * power.sqrt()
        })
        .collect();
    let rows: Vec<Vec<f64>> = (0..t.len())
        .map(|f| {
            let cond = [
                (width - 0.19) / 0.052,
                stagger[f] / 0.083,
                weight[f] / 0.037,
                1.0,
            ];
            let wave: Vec<(f64, f64)> = freq
                .iter()
                .zip(&shift)
                .map(|(w, a)| (PI2 * t[f] * w + a).sin_cos())
                .collect();
            (0..channels)
                .map(|c| {
                    let base: f64 = (0..4).map(|i| cond[i] * response.row(i)[c]).sum();
                    let mut d = 0.0;
                    for h in 0..bands {
                        for k in 0..latents {
                            let ((sin, cos), (re, im)) = (wave[h * latents + k], mode(h, c, k));
                            d += cos * re - sin * im;
                        }
                    }
                    let d = d * 2f64.sqrt();
                    base + life * (cap[c] as f64 * (d / cap[c].max(0.00001) as f64).tanh())
                })
                .collect()
        })
        .collect();
    Channels::from_rows(model.text("names"), &rows)
}

/// Quiet dynamics blended into the takeoff and recovery of a stop.
pub fn apply_stand(a: &mut State, s: Channels, quiet: &[f64], look: Col) {
    for key in ["hip_yaw", "hip_roll", "chest_yaw", "chest_roll", "pitch"] {
        a.y.edit(key, |i, v| mix(v, s[key][i], quiet[i]));
    }
    a.y.edit("side_bend", |i, v| mix(v, -s["tilt"][i], quiet[i]));
    a.add_hip_pitch = a.col(|i| a.add_hip_pitch[i] + (s["hip_pitch"][i] + 0.042) * quiet[i]);
    a.head_idle = look;
    a.bias = a.col(|i| a.bias[i] + quiet[i] * (s["height"][i] - 0.903));
    a.rest_signal = Some(s);
}
