//! `movement/stride/events.py`: support timing at the ends of walking bouts.

use super::signal::{Ends, PchipTable, Spline};
use super::state::Channels;
use super::weights::group;

pub struct Event {
    curve: PchipTable,
}

impl Event {
    pub fn new(stop: bool, v: f64) -> Self {
        let d = group("events");
        let speeds = d.vec("speeds");
        let table = Spline::new(
            speeds,
            d.vec(if stop { "halt" } else { "init" }),
            Ends::NotAKnot,
        );
        let curve = table.eval(v.clamp(speeds[0], speeds[speeds.len() - 1]));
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
