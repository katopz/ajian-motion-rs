//! One latent sample drives both arms and the trunk through a support exchange.
use super::*;

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let x = (sorted.len() - 1) as f64 * p;
    mix(
        sorted[x.floor() as usize],
        sorted[x.ceil() as usize],
        x.fract(),
    )
}

pub(super) fn wave(model: &str, x: f64, q: &[f64], lead: usize, seed: u64, life: f64) -> Rows {
    let data = group(model);
    let g = data.vec("grid");
    let knots = data.vec("knots");
    let value = x.clamp(knots[0], knots[knots.len() - 1]);
    let read = |key| PchipTable::new(knots, data.arr(key).row(lead)).eval(value);
    let (base, target, scales) = (read("base"), read("amplitude"), read("scales"));
    let mut profile = read("template");
    let modes = data.arr("modes");
    let mut rng = Generator::from_seed(seed + 23711);
    for (i, scale) in scales.iter().enumerate() {
        let z = 0.844 * (rng.standard_normal() / 1.087).tanh() * scale * life;
        for (v, m) in profile.iter_mut().zip(modes.row(i)) {
            *v += z * m;
        }
    }
    let width = base.len();
    for c in 0..width {
        let mut selected: Col = g
            .iter()
            .enumerate()
            .filter(|(_, t)| t.abs() < 1.34)
            .map(|(i, _)| profile[i * width + c])
            .collect();
        let mean = selected.iter().sum::<f64>() / selected.len() as f64;
        selected.sort_unstable_by(f64::total_cmp);
        let span = quantile(&selected, 0.94) - quantile(&selected, 0.06);
        let gain = limit(
            (0.76 * ((0.021 + target[c]) / (0.021 + span)).ln()).exp(),
            0.74,
            2.19,
            0.093,
        );
        for row in profile.chunks_exact_mut(width) {
            row[c] = base[c] + (row[c] - mean) * gain;
        }
    }
    let curve = Spline::new(g, &profile, Ends::NotAKnot);
    q.iter()
        .map(|v| curve.eval(v.clamp(g[0], g[g.len() - 1])))
        .collect()
}

pub(super) fn apply(a: &mut State, y: &Channels, s: f64, body: &[f64], arm: &[f64], amount: f64) {
    for i in 0..a.n() {
        let relative =
            (a.y["chest_yaw"][i] + a.pose_lead[i]) - (a.y["hip_yaw"][i] + a.extra_yaw[i]);
        let gap = limit(y["yawgap"][i] * s, -0.28, 0.28, 0.025);
        let delta = (gap - relative) * amount * body[i];
        a.pose_lead[i] += delta * 0.69;
        a.extra_yaw[i] -= delta * 0.31;
    }
    for (key, src, scale, bias, lo, hi, w) in [
        ("chest_roll", "shoulder", 1.09 * s, 0., -0.225, 0.225, 1.),
        ("hip_roll", "hiproll", s, 0., -0.158, 0.158, 0.92),
        ("side_bend", "lean", s, 0., -0.16, 0.16, 1.),
        ("pitch", "pitch", 1., -0.017, -0.138, 0.268, 0.9),
    ] {
        a.y.edit(key, |i, v| {
            mix(
                v,
                limit(scale * y[src][i] + bias, lo, hi, 0.015),
                amount * body[i] * w,
            )
        });
    }
    for (sign, tag) in [(-1., "l_"), (1., "r_")] {
        let src = if sign == s { "r" } else { "l" };
        let col = |k: &str| &y[&format!("{src}{k}")];
        let (upper, elbow, out, low) = (col("arm"), col("elbow"), col("out"), col("w"));
        let upper = a.col(|i| limit(upper[i], -0.54, 0.385, 0.018));
        let mut edit = |key: &str, weight: f64, f: &dyn Fn(usize) -> f64| {
            a.y.edit(&format!("{tag}{key}"), |i, v| {
                mix(v, f(i), amount * arm[i] * weight)
            })
        };
        edit("up_arm", 1., &|i| upper[i]);
        edit("fore", 1., &|i| {
            upper[i] + limit(elbow[i], 0.142, 0.922, 0.032) - 0.022
        });
        edit("out_arm", 0.72, &|i| {
            limit(out[i] + 0.037, 0.148, 0.392, 0.015)
        });
        edit("out_fore", 0.69, &|i| {
            limit(low[i] + 0.061, -0.117, 0.26, 0.015)
        });
    }
}
