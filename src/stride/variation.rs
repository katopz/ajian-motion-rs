//! `movement/stride/variation.py`: run-to-run and step-to-step coordination,
//! one latent for all limbs.

use super::phase::peak;
use super::signal::{harmonics, time_noise};
use super::state::{Col, State};
use super::vectors::{limit, mix};
use super::weights::{group, Array};
use crate::rng::Generator;

fn lift(channel: &str) -> f64 {
    let sub = channel
        .strip_prefix("l_")
        .or(channel.strip_prefix("r_"))
        .unwrap_or(channel);
    match sub {
        "knee" => 0.38,
        "hip_knee" => 0.41,
        "pole" => 0.28,
        "out_arm" => 0.54,
        "out_fore" => 0.64,
        "fore" => 0.91,
        "up_arm" => 0.96,
        "hip_yaw" => 0.65,
        "chest_yaw" => 0.77,
        "hip_roll" => 0.59,
        "chest_roll" => 0.72,
        "side_bend" => 0.54,
        "pitch" => 0.83,
        "neckx" => 0.47,
        _ => 0.8,
    }
}

pub fn sample(a: &mut State) {
    let data = group("variation");
    let act = a.power.clone().unwrap_or_else(|| vec![0.0; a.n()]);
    let gain: Col = match a.p.variation {
        None => act.iter().map(|x| x * 0.68).collect(),
        Some(g) => vec![g; a.n()],
    };
    if peak(&gain) < 1.0e-5 || a.p.life <= 0.0001 || a.runs.iter().all(|r| *r == 0.0) {
        return;
    }
    let w = a.col(|i| a.p.life * gain[i] * a.runs[i]);
    let charge = data.arr("charge");
    let (modes, order, width) = (charge.shape[0], charge.shape[1], charge.shape[2]);
    let mut rng = Generator::from_seed(a.p.seed + 18443);
    let z = rng.normals(modes);
    let f: Vec<Col> = a
        .phi
        .iter()
        .map(|p| harmonics(*p, (order - 1) / 2))
        .collect();
    let mut synth = |table: &Array| -> Vec<Col> {
        let series: Vec<Col> = (0..modes)
            .map(|i| time_noise(&a.t, &mut rng, 1.064 + 0.109 * (i % 5) as f64, 0.94, 0.0))
            .collect();
        (0..a.n())
            .map(|i| {
                let mut row = vec![0.0; width];
                for j in 0..modes {
                    let mixed = 1.68 * ((0.49 * z[j] + 0.68 * series[j][i]) / 1.68).tanh();
                    for (h, f) in f[i].iter().enumerate() {
                        let at = (j * order + h) * width;
                        for (o, x) in row.iter_mut().zip(&table.data[at..at + width]) {
                            *o += mixed * f * x;
                        }
                    }
                }
                row
            })
            .collect()
    };
    // The relaxed pass draws first.
    let relaxed = synth(data.arr("relaxed"));
    let charged = synth(charge);
    let value = |i: usize, k: usize| relaxed[i][k] * (1.0 - act[i]) + charged[i][k] * act[i];
    for (k, name) in data.text("fields").iter().enumerate() {
        let lift = lift(name);
        a.y.edit(name, |i, y| y + lift * w[i] * value(i, k));
        if name == "pitch" && a.power.is_some() {
            a.sprint.edit(name, |i, y| y + lift * w[i] * value(i, k));
        }
    }
    for side in ["l_", "r_"] {
        let up = a.y[&format!("{side}up_arm")].clone();
        let runs = &a.runs;
        a.y.edit(&format!("{side}fore"), |i, f| {
            mix(f, limit(f, up[i] + 0.34, 2.593, 0.06), runs[i])
        });
    }
}
