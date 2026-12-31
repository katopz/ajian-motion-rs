//! `movement/stride/inference.py`: the context network that bends the fitted
//! harmonics. It sees five neighbouring half-strides at once and returns
//! Fourier coefficients, splined over the stride phase.

use super::kernels::{combine, dot};
use super::signal::{gradient_step, harmonics, Ends, Spline};
use super::state::{Col, State};
use super::weights::{group, Group};
use crate::rng::Generator;

/// Width of the style latent.
const Z: usize = 12;

fn dense(z: &[f64], params: &Group, layer: &str) -> Col {
    let w = params.arr(&format!("{layer}.weight"));
    let b = params.vec(&format!("{layer}.bias"));
    (0..w.len0()).map(|i| dot(z, w.row(i)) + b[i]).collect()
}

fn act(z: Col) -> Col {
    z.into_iter()
        .map(|z| z / (1.0 + (-z.clamp(-40.0, 40.0)).exp()))
        .collect()
}

fn forward(window: &[f64], style: &[f64], p: &Group) -> Col {
    let a = act(dense(window, p, "middle.0"));
    let mut latent = act(dense(&a, p, "middle.2"));
    let mut out = dense(&latent, p, "baseline");
    latent.extend_from_slice(style);
    let y = act(dense(&latent, p, "detail.0"));
    let y = act(dense(&y, p, "detail.2"));
    for (o, d) in out.iter_mut().zip(dense(&y, p, "detail.4")) {
        *o += d;
    }
    out
}

pub fn prediction(a: &mut State) {
    let params = group("predict");
    let channels = params.text("channels");
    // A route sets the control trajectory several steps around each request.
    let f = &a.phi;
    let first = f[0].floor() - 1.0;
    let count = ((f[f.len() - 1].ceil() + 2.0 - first) / 0.5).ceil() as usize;
    let knots: Col = (0..count).map(|i| first + 0.5 * i as f64).collect();
    let velocity = a.at(&a.pace_v, &knots);
    let rate = a.at(&a.cad, &knots);
    let run = a.at(&a.runs, &knots);
    let delta = gradient_step(&a.at(&a.heading, &knots), 0.5);
    let nature: Vec<Col> = [2, 3, 4, 6]
        .map(|c| a.at(&a.stats.iter().map(|s| s[c]).collect::<Col>(), &knots))
        .into();
    let (cm, cs) = (params.vec("cm"), params.vec("cs"));
    let (em, es) = (params.vec("em"), params.vec("es"));
    let encoded: Vec<Col> = (0..count)
        .map(|i| {
            let v = velocity[i];
            let mut x = [0.0; 21];
            x[0] = v / 2.0;
            x[1] = v.max(0.0).sqrt();
            x[2] = rate[i] / 142.0;
            x[3] = v * 120.0 / rate[i].max(60.0) / 1.8;
            x[4] = run[i];
            x[6] = delta[i].clamp(-0.3, 0.3);
            x[8] = 1.0;
            for k in 0..13 {
                x[k] = (x[k] - cm[k]) / cs[k];
            }
            // The fourth regressed statistic is always masked out.
            for k in 0..3 {
                x[13 + k] = (nature[k][i] - em[k]) / es[k];
                x[17 + k] = 1.0;
            }
            let e = act(dense(&x, params, "control.0"));
            act(dense(&e, params, "control.2"))
        })
        .collect();
    // One style latent, correlated over the whole passage.
    let mut z = Generator::from_seed(a.p.seed + 997).normals(count * Z);
    for i in Z..z.len() {
        z[i] = 0.924 * z[i - Z] + 0.383 * z[i];
    }
    // A steady, noiseless gait shows the network one window over and over.
    let mut last = (vec![], vec![], vec![]);
    let coeff: Vec<f64> = (0..count)
        .flat_map(|i| {
            let window: Col = [-4i64, -2, 0, 2, 4]
                .iter()
                .flat_map(|d| &encoded[(i as i64 + d).clamp(0, count as i64 - 1) as usize])
                .copied()
                .collect();
            let style: Col = z[i * Z..(i + 1) * Z]
                .iter()
                .map(|z| z.clamp(-2.0, 2.0) * (0.25 * a.p.life))
                .collect();
            if last.0 != window || last.1 != style {
                let out = forward(&window, &style, params);
                last = (window, style, out);
            }
            last.2.clone()
        })
        .collect();
    // Interpolating whole coefficient rows keeps the phase continuous.
    let scale = params.vec("scale");
    let h = (coeff.len() / count / scale.len() - 1) / 2;
    let curve = Spline::new(&knots, &coeff, Ends::NotAKnot);
    a.prediction_shift = f
        .iter()
        .map(|f| {
            let mut row = combine(&harmonics(*f, h), &curve.eval(*f));
            for (r, s) in row.iter_mut().zip(scale) {
                *r *= s;
            }
            row
        })
        .collect();
    for (j, key) in channels.iter().enumerate() {
        let shift = &a.prediction_shift;
        a.y.edit(key, |i, y| y + shift[i][j]);
    }
}
