//! `movement/stride/running.py`: the running effort response. It replaces only
//! the learned running envelope; deviations, support timing and the route
//! stay shared with the walk.

use super::kernels::{add_rows, combine, Held};
use super::phase::{peak, phase_model};
use super::signal::{gradient, harmonics, interp as lerp, time_noise, Ends, PchipTable, Spline};
use super::state::{Col, State};
use super::vectors::{ease, limit, mix, smooth, smoother};
use super::weights::group;
use crate::rng::Generator;
use std::sync::OnceLock;

/// A `speed x effort x ..` table read along two natural splines.
pub struct Sheet<'a> {
    speeds: Axis<'a>,
    efforts: Axis<'a>,
    table: &'a [f64],
    /// The table's slope at each speed knot, once a speed next to it is asked for.
    slopes: Vec<Option<Col>>,
    /// The table at the speed asked for last.
    row: Held<Col>,
}

struct Axis<'a>(&'a [f64], Spline);

impl<'a> Axis<'a> {
    fn new(knots: &'a [f64]) -> Self {
        let n = knots.len();
        let eye: Col = (0..n * n)
            .map(|i| (i % (n + 1) == 0) as u8 as f64)
            .collect();
        Axis(knots, Spline::new(knots, &eye, Ends::Natural))
    }

    /// The weight of every knot at `v`, held at the ends.
    fn weights(&self, v: f64) -> Col {
        self.1.eval(self.clip(v))
    }

    fn clip(&self, v: f64) -> f64 {
        v.clamp(self.0[0], self.0[self.0.len() - 1])
    }
}

impl<'a> Sheet<'a> {
    pub fn new(speeds: &'a [f64], efforts: &'a [f64], table: &'a [f64]) -> Self {
        Sheet {
            speeds: Axis::new(speeds),
            efforts: Axis::new(efforts),
            table,
            slopes: vec![None; speeds.len()],
            row: Held::new(),
        }
    }

    pub fn at(&mut self, speed: f64, effort: f64) -> Col {
        let row = self.row.get(speed, |v| {
            let (i, weights) = self.speeds.1.segment(self.speeds.clip(v));
            let width = self.table.len() / self.slopes.len();
            for k in [i, i + 1] {
                self.slopes[k].get_or_insert_with(|| combine(self.speeds.1.slope(k), self.table));
            }
            let value = |k: usize| &self.table[k * width..][..width];
            let slope = |k: usize| self.slopes[k].as_deref().expect("made above");
            let mut row = vec![0.0; width];
            let rows = [value(i), value(i + 1), slope(i), slope(i + 1)];
            add_rows(weights, rows, &mut row);
            row
        });
        combine(&self.efforts.weights(effort), row)
    }
}

/// How far a channel moves from the old running mean to the new one.
fn gain(channel: &str) -> f64 {
    let what = channel
        .strip_prefix("l_")
        .or(channel.strip_prefix("r_"))
        .unwrap_or(channel);
    match what {
        "pitch" => 0.91,
        "hip_yaw" => 0.86,
        "chest_yaw" => 0.68,
        "hip_roll" => 0.56,
        "chest_roll" => 0.78,
        "side_bend" => 0.56,
        "sway" => 0.36,
        "height" => 0.31,
        "neckx" => 0.48,
        "neckz" => 0.41,
        "up_arm" => 0.965,
        "fore" => 0.94,
        "out_arm" => 0.70,
        "out_fore" => 0.82,
        "bend" => 0.83,
        "handx" => 0.78,
        "handz" => 0.87,
        "knee" => 0.26,
        "pole" => 0.43,
        "footp" => 0.117,
        "hip_knee" => 0.35,
        _ => 0.2,
    }
}

pub fn kinetic(a: &mut State) {
    let v = a.pace_v.clone();
    // Effort is an athletic emphasis relative to the current speed.
    let mut g = Generator::from_seed(a.p.seed + 19171);
    let noise = time_noise(&a.t, &mut g, 1.23, 0.124, 0.0);
    let push = gradient(&smooth(&v, 0.129 * a.p.hz), &a.t);
    let energy = a.col(|i| {
        a.p.effort
            + 0.07
            + 0.94 * smoother(v[i], 2.83, 5.50)
            + noise[i] * a.p.life
            + (push[i] * 0.52).tanh() * 0.28
    });
    let m = group("drive");
    let names = m.text("names");
    let coeff = m.arr("coeff");
    let h = (coeff.shape[2] - 1) / 2;
    let mut sheet = Sheet::new(m.vec("vel"), m.vec("drive"), &coeff.data);
    let target: Vec<Col> = (0..a.n())
        .map(|i| combine(&harmonics(a.phi[i], h), &sheet.at(v[i], energy[i])))
        .collect();
    let table = phase_model(true);
    let original = table.average(&v, &a.phi);
    for (j, key) in names.iter().enumerate() {
        let i = table
            .channels
            .iter()
            .position(|c| c == key)
            .expect("running channel");
        let strength = gain(key);
        let (runs, shift) = (&a.runs, &a.prediction_shift);
        a.y.edit(key, |f, y| {
            let mut center = target[f][j];
            if key == "pitch" {
                center = (center + 0.009) / 0.868;
            }
            // Keep about a third of the contextual residual: a network
            // trained on squared error pulls wide excursions to the median.
            y + runs[f] * strength * (center - original[f][i] - 0.69 * shift[f][i])
        });
    }
    for side in ["l_", "r_"] {
        let up = a.y[&format!("{side}up_arm")].clone();
        let runs = &a.runs;
        a.y.edit(&format!("{side}fore"), |i, f| {
            mix(f, limit(f, up[i] + 0.73, 2.71, 0.073), runs[i])
        });
        a.y.edit(&format!("{side}bend"), |i, q| {
            mix(q, limit(q, 0.71, 2.32, 0.05), runs[i])
        });
    }
}

fn release_curves() -> &'static Spline {
    static CURVES: OnceLock<Spline> = OnceLock::new();
    CURVES.get_or_init(|| {
        let f = group("release");
        Spline::new(f.vec("conditions"), f.vec("curves"), Ends::NotAKnot)
    })
}

/// Toe angle with one complete, unclipped response around each toe-off.
pub fn release(a: &State, phase: &[f64], p: &[f64], b: &[f64]) -> Col {
    const LEVEL: f64 = 0.523599;
    let f = group("release");
    let (grid, x) = (f.vec("time"), f.vec("conditions"));
    let (g0, g1) = (grid[0], grid[grid.len() - 1]);
    let (t, n) = (&a.t, a.n());
    let mut active = vec![0.0; n];
    for j in 0..n - 1 {
        let crossing = p[j + 1] >= LEVEL && p[j] < LEVEL && phase[j] > 0.145 && phase[j] < 0.63;
        if !crossing || peak(&a.runs[j.saturating_sub(14)..(j + 15).min(n)]) < 1.0e-6 {
            continue;
        }
        let c = lerp(LEVEL, &p[j..j + 2], &t[j..j + 2]);
        let speed = lerp(c, t, &a.pace_v);
        let curve = release_curves().eval(speed.clamp(x[0], x[x.len() - 1]));
        let curve = PchipTable::new(grid, &curve);
        let l = t.partition_point(|t| *t < c + g0);
        let r = t.partition_point(|t| *t < c + g1);
        for i in l..r {
            let q = t[i] - c;
            active[i] +=
                smoother(q, g0, -0.072) * (1.0 - smoother(q, 0.084, g1)) * curve.eval(q)[0];
        }
    }
    // No curl under the floor while the ankle is still level.
    let toe = a.col(|i| {
        limit(active[i], 0.0, (p[i] + 0.018).max(0.01), 0.013) * ease(p[i], -0.014, 0.114)
    });
    let toe = smooth(&toe, 0.010 * a.p.hz);
    a.col(|i| mix(b[i], p[i] - toe[i], a.runs[i]))
}
