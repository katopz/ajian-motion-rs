//! An editable work clock. The stroke and the return can share one path while
//! they differ in duration and in speed profile.
use super::ahead;
use crate::rng::Generator;
use crate::stride::{
    action::knot,
    kernels::combine,
    signal::{interp, phase_terms},
    state::Col,
    vectors::*,
    weights::group,
};
use std::f64::consts::PI;

const TERMS: usize = 7;

pub(in crate::stride) struct Pace<'a> {
    /// The fitted tool, if the speed profile follows one.
    pub tool: Option<&'a str>,
    pub count: usize,
    pub hz: f64,
    pub tempo: f64,
    pub life: f64,
    pub seed: u64,
    /// The stroke before which the feet move, and how much longer it takes.
    pub step: usize,
    pub change: f64,
    /// Seconds of a stroke and of its return.
    pub strokes: Option<[f64; 2]>,
    pub start: f64,
    pub end: f64,
}

pub(in crate::stride) struct Clock {
    pub hz: f64,
    pub t: Col,
    /// Start of every half stroke, and the end of the last one.
    pub at: Col,
    pub period: Col,
    /// Full strokes.
    pub n: usize,
    /// The half stroke of each frame, and how far it is.
    pub i: Vec<usize>,
    pub u: Col,
    /// 0 to 1 over the stroke and back to 0.
    pub pulse: Col,
    tool: Option<usize>,
    /// Random amounts, one per stroke boundary.
    pub rand: [Col; 8],
}

fn row_of(tool: &str) -> usize {
    let keys = group("strokes").text("keys");
    keys.iter().position(|k| k == tool).expect("fitted tool")
}

/// Cosine weights of one half of the stroke: a row per term.
fn half(tool: usize, back: usize) -> &'static [f64] {
    let weight = group("strokes").arr("weight");
    let width = weight.shape[2] * weight.shape[3];
    &weight.row(tool)[back * width..(back + 1) * width]
}

impl Clock {
    pub fn new(p: &Pace) -> Self {
        let tool = p.tool.map(row_of);
        let seconds = p.strokes.unwrap_or_else(|| {
            let row = group("strokes").arr("duration").row(tool.unwrap_or(0));
            [row[0], row[1]]
        });
        let mut rng = Generator::from_seed(p.seed + 21703);
        let n = p.count;
        let mut period: Col = rng
            .normals(2 * n)
            .iter()
            .enumerate()
            .map(|(k, z)| seconds[k % 2] / p.tempo * (1. + p.life * 0.063 * z.clamp(-1.36, 1.91)))
            .collect();
        period[0] *= 1.115;
        period[2 * n - 1] *= 1.163;
        if p.step > 0 && p.step < n {
            period[2 * p.step - 1] += 0.231 * p.change / p.tempo;
            period[2 * p.step] += 0.329 * p.change / p.tempo;
        }
        let mut sum = 0.;
        let mut at = vec![p.start];
        at.extend(period.iter().map(|d| {
            sum += d;
            p.start + sum
        }));
        let frames = ((at[2 * n] + p.end) * p.hz).ceil() as usize + 1;
        let rand = std::array::from_fn(|_| {
            rng.normals(n + 1)
                .iter()
                .map(|z| z.clamp(-1.714, 1.714) * p.life)
                .collect()
        });
        let mut clock = Self {
            hz: p.hz,
            t: (0..frames).map(|i| i as f64 / p.hz).collect(),
            at,
            period,
            n,
            i: vec![],
            u: vec![],
            pulse: vec![],
            tool,
            rand,
        };
        let timed: Vec<_> = clock.t.iter().map(|&t| clock.timing(t)).collect();
        clock.i = timed.iter().map(|x| x.0).collect();
        clock.u = timed.iter().map(|x| x.1).collect();
        clock.pulse = timed.iter().map(|x| x.2).collect();
        clock
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }

    /// Is this frame in a return?
    pub fn back(&self, i: usize) -> f64 {
        (self.i[i] % 2) as f64
    }

    pub fn crest(&self, i: usize) -> f64 {
        (PI * self.pulse[i]).sin().powi(2)
    }

    fn timing(&self, t: f64) -> (usize, f64, f64) {
        let after = self.at.partition_point(|a| *a <= t);
        let i = after.saturating_sub(1).min(self.period.len() - 1);
        let u = ((t - self.at[i]) / self.period[i]).clamp(0., 1.);
        let (z, gain) = match self.tool {
            Some(tool) => {
                let table = half(tool, i % 2);
                let level = |u: f64| combine(&phase_terms(u, TERMS), table)[0];
                let (lo, hi) = (level(0.), level(1.));
                (
                    ((level(u) - lo) / (hi - lo)).clamp(0., 1.),
                    0.786 * ease(u, 0., 0.133) * ease(1. - u, 0., 0.143),
                )
            }
            None => (smoother(u, 0., 1.), 0.239),
        };
        let phase = mix(0.5 - 0.5 * (PI * u).cos(), z, gain);
        (i, u, if i % 2 == 0 { phase } else { 1. - phase })
    }

    /// The pulse as a joint sees it that leads the tool by `offset` seconds.
    pub fn drive(&self, offset: f64) -> Col {
        smooth(
            &self.col(|i| self.timing(self.t[i] + offset).2),
            0.032 * self.hz,
        )
    }

    pub fn work(&self, blur: f64) -> Col {
        ahead(&self.pulse, self.hz, 0., blur)
    }

    /// Slow variation between the strokes.
    pub fn vary(&self, index: usize, offset: f64) -> Col {
        let pairs: Vec<_> = self
            .at
            .iter()
            .step_by(2)
            .copied()
            .zip(self.rand[index].iter().copied())
            .collect();
        let t: Col = self.t.iter().map(|t| t + offset).collect();
        knot(&t, &pairs, self.hz * 0.074)
    }

    /// Fitted body signals, relative to neutral. The stroke and the return
    /// share one alternating basis, so they meet at both ends.
    pub fn history(&self) -> impl Fn(&str) -> Col + '_ {
        const GRID: usize = 81;
        let tool = self.tool.expect("a fitted tool");
        let names = group("strokes").text("signals");
        let width = names.len();
        let grid: Col = (0..GRID).map(|i| i as f64 / (GRID - 1) as f64).collect();
        let rows = |back: usize| -> Vec<Col> {
            grid.iter()
                .map(|u| combine(&phase_terms(*u, TERMS), half(tool, back)))
                .collect()
        };
        let (out, back) = (rows(0), rows(1));
        move |name| {
            let k = names.iter().position(|n| n == name).expect("signal");
            debug_assert!(k < width);
            let f: Col = out.iter().map(|r| r[k]).collect();
            let g: Col = back.iter().rev().map(|r| r[k]).collect();
            let common: Col = f.iter().zip(&g).map(|(f, g)| 0.5 * (f + g)).collect();
            let full = common[GRID - 1] - common[0];
            let closed = |x: Col| -> Col {
                let (a, b) = (x[0], x[GRID - 1]);
                x.iter()
                    .zip(&grid)
                    .map(|(x, u)| x - (a * (1. - u) + b * u))
                    .collect()
            };
            let gap = |x: &Col| -> Col { x.iter().zip(&common).map(|(x, c)| x - c).collect() };
            let halves = [closed(gap(&f)), closed(gap(&g).into_iter().rev().collect())];
            let natural = self.col(|i| {
                (self.pulse[i] - 0.5) * full + interp(self.u[i], &grid, &halves[self.i[i] % 2])
            });
            smooth(&natural, 0.068 * self.hz)
        }
    }
}
