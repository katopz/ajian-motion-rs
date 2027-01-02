//! Pick the lead side of every action and the cut between neighbours: the
//! same support phase, heading and reach over a window of time.
use super::{
    align,
    tape::wrap,
    track::{level, Track, MARKS},
};
use crate::{
    format::AjianError,
    linalg::{dot3, mv, Vec3},
    stride::{refuse, state::Col, vectors::*},
};

const JOINT: [f64; 17] = [
    0.2, 0.54, 0.34, 0.32, 0.44, 0.78, 0.32, 0.44, 0.78, 0.193, 0.98, 1.85, 0.925, 0.193, 0.98,
    1.85, 0.925,
];
/// Marks of the two soles, and the height at which each rests.
const CONTACTS: [(usize, f64); 4] = [(11, 0.076), (12, 0.021), (15, 0.076), (16, 0.021)];
/// The cost of a cut that loses its support.
const BROKEN: f64 = 1e6;

fn joint(k: usize) -> f64 {
    JOINT[k] / JOINT.iter().sum::<f64>()
}

fn flat(v: Vec3) -> f64 {
    length(level(v))
}

/// A cut from frame `i` of one action to frame `j` of the next.
#[derive(Clone)]
pub(super) struct Cut {
    pub i: usize,
    pub j: usize,
    pub yaw: f64,
    pub shift: Vec3,
    pub goal: f64,
    pub cost: f64,
}

/// What every pair of frames costs before any pose is compared.
struct Layout {
    ia: Vec<usize>,
    ib: Vec<usize>,
    /// The distance that the route asks for.
    span: f64,
    clock: bool,
    anchor: usize,
    step: Col,
    turn: Col,
    theta: Col,
    speed: Col,
    phase: Col,
    cost: Col,
}

fn argmin(v: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, x) in v.into_iter().enumerate() {
        if x < best.1 {
            best = (i, x);
        }
    }
    best.0
}

impl Layout {
    fn new(a: &Track, b: &Track, span: f64) -> Result<Self, AjianError> {
        const PAD: f64 = 0.317;
        let (p, q) = (&a.action, &b.action);
        let end = a.t[a.t.len() - 1] - PAD;
        let ia: Vec<_> = (0..a.t.len())
            .filter(|&i| a.t[i] >= p.end + p.margin[1] && a.t[i] <= end)
            .collect();
        let ib: Vec<_> = (0..b.t.len())
            .filter(|&j| b.t[j] >= PAD && b.t[j] <= q.begin - q.margin[0])
            .collect();
        if ia.is_empty() || ib.is_empty() {
            return refuse("Provide longer runs between the obstacles");
        }
        let (from, to) = (a.dist_at(p.end), b.dist_at(q.begin));
        let left: Col = ia.iter().map(|&i| a.dist[i] - from).collect();
        let right: Col = ib.iter().map(|&j| to - b.dist[j]).collect();
        if left.iter().chain(&right).any(|d| *d < -0.001) {
            return refuse("Reversed overlap window");
        }
        let range = |v: &[f64]| {
            v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |r, x| {
                (r.0.min(*x), r.1.max(*x))
            })
        };
        let ((l0, l1), (r0, r1)) = (range(&left), range(&right));
        let goal = span.max(l0 + r0).min(l1 + r1);
        let size = ia.len() * ib.len();
        let clock = p.exit.is_some() && q.entry.is_some();
        let h0 = wrap(p.leave - q.arrive);
        let yaw = |v: Vec3| v[0].atan2(v[2]);
        let mut out = Self {
            span,
            clock,
            anchor: 0,
            step: Col::with_capacity(size),
            turn: Col::with_capacity(size),
            theta: Col::with_capacity(size),
            speed: Col::with_capacity(size),
            phase: Col::with_capacity(size),
            cost: Col::with_capacity(size),
            ia,
            ib,
        };
        let mut anchor = Col::with_capacity(size);
        for (&i, &l) in out.ia.iter().zip(&left) {
            for (&j, &r) in out.ib.iter().zip(&right) {
                let step = l + r;
                let error = (step - goal).abs();
                let balance = (l - 0.51 * step).abs() / goal.max(0.81);
                let miss = wrap(yaw(a.v[i]) - yaw(b.v[j]) - h0);
                let turn = h0 + miss.clamp(-0.049, 0.049) * 0.839;
                let phase = match (&p.exit, &q.entry) {
                    (Some(x), Some(y)) => ((x[i] - y[j] + 0.5).rem_euclid(1.) - 0.5).abs(),
                    _ => 0.,
                };
                out.step.push(step);
                out.turn.push(turn);
                out.theta.push(wrap(miss + h0 - turn).abs());
                out.speed.push((a.speed[i] - b.speed[j]).abs());
                out.phase.push(phase);
                out.cost
                    .push(error / (goal * 0.129).max(0.517) + 0.287 * balance);
                anchor.push(error / (goal * 0.096).max(0.43) + 1.26 * balance);
            }
        }
        out.anchor = argmin(anchor);
        Ok(out)
    }

    /// The cuts worth a closer look.
    fn pool(&self, a: &Track, b: &Track) -> Vec<usize> {
        const GROUP: [usize; 10] = [1, 2, 4, 5, 7, 8, 10, 11, 14, 15];
        let total: f64 = GROUP.iter().map(|&k| joint(k)).sum();
        let h = ry(wrap(a.action.leave - b.action.arrive));
        let turned: Vec<_> = self
            .ib
            .iter()
            .map(|&j| GROUP.map(|k| (mv(&h, b.relative[j][k]), mv(&h, b.dv[j][k]))))
            .collect();
        let m = self.ib.len();
        let size = self.step.len();
        let (mut pose, mut still, mut rate) = (
            Col::with_capacity(size),
            Col::with_capacity(size),
            Col::with_capacity(size),
        );
        for (x, &i) in self.ia.iter().enumerate() {
            for (y, row) in turned.iter().enumerate() {
                let at = x * m + y;
                let (mut dist, mut dv) = (0., 0.);
                for (&k, (p, v)) in GROUP.iter().zip(row) {
                    let w = joint(k) / total;
                    dist += length(sub(a.relative[i][k], *p)) * w;
                    dv += length(sub(a.dv[i][k], *v)) * w;
                }
                let mid = (a.root(i)[1] - a.level - b.root(self.ib[y])[1]).abs();
                let p = dist + 0.83 * mid;
                pose.push(p);
                still.push(p + 0.043 * dv);
                rate.push(
                    p + 0.048 * dv
                        + 0.566 * self.phase[at]
                        + 0.043 * self.speed[at]
                        + 0.138 * self.theta[at]
                        + 0.051 * self.cost[at],
                );
            }
        }
        let mut out = vec![self.anchor];
        let mut lowest = |score: &dyn Fn(usize) -> f64, count: usize| {
            let mut order: Vec<(f64, usize)> = (0..size).map(|i| (score(i), i)).collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            out.extend(order.iter().take(count).map(|v| v.1));
        };
        lowest(&|i| rate[i], 35);
        lowest(&|i| still[i] + 0.092 * self.cost[i], 13);
        lowest(
            &|i| self.phase[i] + 0.013 * self.cost[i] + 0.014 * self.theta[i],
            13,
        );
        lowest(&|i| pose[i] + 0.007 * self.cost[i], 7);
        lowest(&|i| self.cost[i] + 0.12 * still[i], 9);
        // A second pass spreads out, so that near contacts survive.
        for _ in 0..13 {
            let at = argmin(rate.iter().copied());
            if !rate[at].is_finite() {
                break;
            }
            out.push(at);
            let (x, y) = (at / m, at % m);
            for u in x.saturating_sub(3)..(x + 4).min(self.ia.len()) {
                for v in y.saturating_sub(3)..(y + 4).min(m) {
                    rate[u * m + v] = f64::INFINITY;
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

struct Touch {
    snap: Vec3,
    drift: f64,
    conflict: f64,
}

/// Feet are paired in anatomical order. The better contact of a pair counts.
fn touch(now: &[[(Vec3, Vec3, Vec3, Vec3); 4]], floor: f64) -> Touch {
    let press = |p: Vec3, v: Vec3, rest: f64| {
        let high = (p[1] - rest - floor - 0.033).max(0.);
        (-(length(v) / 0.74).powi(2) - (high / 0.08).powi(2)).exp()
    };
    let (mut count, mut span, mut conflict) = (0., [0.; 3], 0.);
    let mut votes = Vec::with_capacity(now.len() * 4);
    for row in now {
        let mut worst = 0_f64;
        for ((p, q, v, w), (_, rest)) in row.iter().zip(CONTACTS) {
            let (z, y) = (press(*p, *v, rest), press(*q, *w, rest));
            let vote = (y * z).sqrt();
            let delta = sub(*p, *q);
            worst = worst.max((z - y).abs());
            count += vote;
            span = add(span, scale(delta, vote));
            votes.push((delta, vote));
        }
        conflict += worst / now.len() as f64;
    }
    let pull = (count / 3.).min(0.924) / count.max(0.055);
    let snap = [span[0], 0., span[2]].map(|v| 0.047 * (v * pull / 0.047).tanh());
    let drift = votes
        .iter()
        .map(|&(d, vote)| flat(sub(d, snap)) * vote)
        .sum::<f64>()
        / count.max(0.15);
    Touch {
        snap,
        drift,
        conflict,
    }
}

/// The best cut between two clips.
pub(super) fn fit(a: &Track, b: &Track, span: f64) -> Result<Cut, AjianError> {
    let z = Layout::new(a, b, span)?;
    let mut best: Option<Cut> = None;
    for at in z.pool(a, b) {
        let cut = score(a, b, &z, at)?;
        if best.as_ref().is_none_or(|old| cut.cost < old.cost) {
            best = Some(cut);
        }
    }
    Ok(best.expect("the pool keeps its anchor"))
}

fn score(a: &Track, b: &Track, z: &Layout, at: usize) -> Result<Cut, AjianError> {
    let (i, j) = (z.ia[at / z.ib.len()], z.ib[at % z.ib.len()]);
    let turn = z.turn[at];
    let h = ry(turn);
    // Nine moments around the cut.
    let pairs: Vec<(usize, usize)> = (0..9)
        .map(|k| {
            let d = ((-0.146 + 0.292 / 8. * f64::from(k)) * a.hz).round_ties_even() as isize;
            (i.checked_add_signed(d), j.checked_add_signed(d))
        })
        .filter_map(|(i, j)| i.zip(j))
        .filter(|&(i, j)| i < a.t.len() && j < b.t.len())
        .collect();
    if pairs.len() < 9 {
        return refuse("Provide longer runs between the obstacles");
    }
    let gaps: Vec<Vec3> = pairs
        .iter()
        .map(|&(i, j)| sub(a.marks[i][0], mv(&h, b.marks[j][0])))
        .collect();
    let mean = scale(gaps.iter().fold([0.; 3], |s, g| add(s, *g)), 1. / 9.);
    let mut offset = add(scale(mean, 0.72), scale(gaps[4], 0.28));
    offset[1] = a.level;
    let soles: Vec<_> = pairs
        .iter()
        .map(|&(i, j)| {
            CONTACTS.map(|(k, _)| {
                (
                    a.marks[i][k],
                    add(mv(&h, b.marks[j][k]), offset),
                    a.dw[i][k],
                    mv(&h, b.dw[j][k]),
                )
            })
        })
        .collect();
    let patch = touch(&soles, a.level);
    let shift = add(offset, patch.snap);
    let (mut gap, mut error_v) = (0., 0.);
    for &(i, j) in &pairs {
        for k in 0..MARKS.len() {
            let w = joint(k) / 9.;
            gap += w * length(sub(a.marks[i][k], add(mv(&h, b.marks[j][k]), shift)));
            error_v += w * length(sub(a.dw[i][k], mv(&h, b.dw[j][k])));
        }
    }
    let spread: Vec3 = std::array::from_fn(|c| {
        (gaps.iter().map(|g| (g[c] - mean[c]).powi(2)).sum::<f64>() / 9.).sqrt()
    });
    let dy = gaps.iter().map(|g| (g[1] - a.level).abs()).sum::<f64>() / 9.;
    let (heading, phase) = (z.theta[at], z.phase[at]);
    let state = gap
        + 0.43 * length(spread)
        + 0.56 * dy
        + 0.051 * error_v
        + 0.057 * z.speed[at]
        + 0.133 * heading
        + 0.171 * patch.conflict
        + 0.97 * patch.drift;
    let seen = align::judge(a, b, (i, j), turn)?;
    let forecast = 0.221 * seen.forecast.min(0.36) + 0.082 * seen.turn.min(0.61);
    let trust = if z.clock { 0.011 } else { 0.117 };
    let coupled = 0.067 * z.cost[at]
        + state
        + 0.84 * phase
        + 0.315 * forecast
        + trust * (1. - (seen.timing / 4.).tanh());
    // Preserve the support before the distance: an opposite leg must not win
    // by offering a shorter walk.
    let held = phase < 0.058 && gap < 0.224 && patch.conflict < 0.371 && heading < 0.331;
    let strain = strain(a, b, z, at, (i, j), turn, shift).abs();
    let booking =
        0.684 * strain + 10.1 * (strain - 0.077).max(0.).powi(2) + 2.7 * (strain - 0.141).max(0.);
    Ok(Cut {
        i,
        j,
        yaw: turn,
        shift,
        goal: z.span,
        cost: coupled + 0.83 * booking + if held { 0. } else { BROKEN },
    })
}

/// How much the strides between the obstacles must stretch.
fn strain(
    a: &Track,
    b: &Track,
    z: &Layout,
    at: usize,
    (i, j): (usize, usize),
    turn: f64,
    shift: Vec3,
) -> f64 {
    let (p, q) = (&a.action, &b.action);
    let h = ry(turn);
    let delta = sub(add(shift, mv(&h, b.root(j))), a.root(i));
    let way = unit(level(add(a.v[i], mv(&h, b.v[j]))));
    let length = z.step[at] + dot3(delta, way);
    let keep = if matches!(q.stage, super::track::Stage::Wall(_)) {
        0.493
    } else {
        0.29
    };
    let usable = (a.dist[i] - a.dist_at(p.end)) * (1. - 0.269 / (a.t[i] - p.end))
        + (b.dist_at(q.begin) - b.dist[j]) * (1. - keep / (q.begin - b.t[j]));
    (length - z.span) / usable.max(0.717)
}

/// The cheapest lead sides through the whole line, and the cuts between them.
pub(super) fn decide(
    sets: &[Vec<Track>],
    spacing: &[f64],
) -> Result<(Vec<usize>, Vec<Cut>), AjianError> {
    let mut paths: Vec<(f64, Vec<usize>, Vec<Cut>)> =
        (0..sets[0].len()).map(|k| (0., vec![k], vec![])).collect();
    for (pair, &span) in sets.windows(2).zip(spacing) {
        let mut next = Vec::with_capacity(pair[1].len());
        for (k, b) in pair[1].iter().enumerate() {
            let mut best: Option<(f64, usize, Cut)> = None;
            for (m, path) in paths.iter().enumerate() {
                let cut = fit(&pair[0][path.1[path.1.len() - 1]], b, span)?;
                let cost = path.0 + cut.cost;
                if best.as_ref().is_none_or(|old| cost < old.0) {
                    best = Some((cost, m, cut));
                }
            }
            let (cost, m, cut) = best.expect("a path for every side");
            let (_, sides, cuts) = &paths[m];
            next.push((cost, [&sides[..], &[k]].concat(), {
                let mut cuts = cuts.clone();
                cuts.push(cut);
                cuts
            }));
        }
        paths = next;
    }
    let at = argmin(paths.iter().map(|p| p.0));
    let (_, sides, cuts) = paths.swap_remove(at);
    match cuts.iter().position(|c| c.cost >= BROKEN) {
        Some(i) => refuse(format!(
            "section {}: no consistent foot / heading overlap. Allow another running step or reduce the directional change.",
            i + 1
        )),
        None => Ok((sides, cuts)),
    }
}
