//! `movement/stride/events.py`: support timing at the ends of walking bouts.

use super::signal::PchipTable;
use super::state::Channels;
use super::weights::group;
use crate::scipy_interp::cubic_spline_not_a_knot;

pub struct Event {
    curve: PchipTable,
}

impl Event {
    pub fn new(stop: bool, v: f64) -> Self {
        let d = group("events");
        let speeds = d.vec("speeds");
        let table = d.vec(if stop { "halt" } else { "init" });
        let v = v.clamp(speeds[0], speeds[speeds.len() - 1]);
        // The step clock reaches the published event times unrounded, so this
        // keeps to scipy's own form of the polynomial.
        let width = table.len() / speeds.len();
        let curve: Vec<f64> = (0..width)
            .map(|c| {
                let y: Vec<f64> = table.iter().skip(c).step_by(width).copied().collect();
                cubic_spline_not_a_knot(speeds, &y).eval(v)
            })
            .collect();
        Event {
            curve: PchipTable::new(d.vec("grid"), &curve),
        }
    }

    pub fn sample(&self, s: &[f64]) -> Channels {
        let d = group("events");
        let grid = d.vec("grid");
        let rows: Vec<Vec<f64>> = s
            .iter()
            .map(|s| self.curve.eval(s.clamp(grid[0], grid[grid.len() - 1])))
            .collect();
        Channels::from_rows(d.text("names"), &rows)
    }
}
