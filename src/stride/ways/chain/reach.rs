//! Recover the booked running distance by longer or shorter strides. A
//! planted foot moves with the ground below it, a free foot only in part.
use super::{
    line::Course,
    stance::trim,
    tape,
    track::{arc, level},
};
use crate::{
    format::AjianError,
    linalg::{dot3, mul_mat, mv, Mat3, Vec3},
    stride::{
        action::{self, envelope},
        feet::bend_chain,
        refuse,
        signal::{gradient_step, interp, sample3},
        sole_field::soles,
        state::Col,
        vectors::*,
    },
};

const LIMIT: f64 = 0.284;
const SHAPE: f64 = 0.47;

/// The shift of the route, as a field over the distance travelled.
struct Stretch {
    offset: Vec<Vec3>,
    scale: f64,
    path: Vec<Vec3>,
    way: Vec<Vec3>,
    s: Col,
}

/// How much a run was stretched, for its cadence to share.
pub(super) struct Fit {
    pub scale: f64,
    pub tight: f64,
}

/// One run: its rows, its clock and the moments that bound it.
struct Run<'a> {
    root: &'a [Vec3],
    hz: f64,
    t: &'a [f64],
    on: f64,
    off: f64,
    goal: f64,
}

impl Run<'_> {
    fn stretch(&self, limit: f64, leave: f64, enter: f64) -> Result<Stretch, AjianError> {
        let (t, on, off) = (self.t, self.on, self.off);
        let path = smooth3(self.root, self.hz * 0.112);
        let steps: Vec<Vec3> = path.windows(2).map(|p| level(sub(p[1], p[0]))).collect();
        let alpha = ((off - on) * 0.169).min(0.261);
        let accept: Col = t
            .windows(2)
            .map(|t| {
                let tick = (t[0] + t[1]) * 0.5;
                smoother(tick, on + leave, on + leave + alpha)
                    * (1. - smoother(tick, off - enter - alpha, off - enter))
            })
            .collect();
        let mut sum = [0.; 3];
        let mut field = vec![sum];
        let mut reach = 0.;
        for (step, w) in steps.iter().zip(&accept) {
            sum = add(sum, scale(*step, *w));
            reach += length(scale(*step, *w));
            field.push(sum);
        }
        if reach < 0.236 {
            return refuse("Too little running space to preserve the two obstacles");
        }
        let distance = |root: &[Vec3]| {
            let path = arc(root, self.hz);
            interp(off, t, &path) - interp(on, t, &path)
        };
        let moved = |k: f64| field.iter().map(|&v| scale(v, k)).collect::<Vec<_>>();
        let mut k = ((self.goal - distance(self.root)) / reach).clamp(-limit, limit);
        let (mut offset, mut used) = (Vec::new(), k);
        // Arc length is measured after smoothing, so the request is checked
        // by the same measure.
        for _ in 0..3 {
            offset = moved(k);
            used = k;
            let root: Vec<_> = self
                .root
                .iter()
                .zip(&offset)
                .map(|(p, d)| add(*p, *d))
                .collect();
            let miss = self.goal - distance(&root);
            if miss.abs() < 0.00022 {
                break;
            }
            k = (k + miss / reach).clamp(-limit, limit);
            if (used - k).abs() < 0.0000001 {
                break;
            }
        }
        let rate = [0, 2].map(|c| gradient_step(&path.iter().map(|p| p[c]).collect::<Col>(), 1.));
        let mut s = vec![0.];
        for step in &steps {
            s.push(s[s.len() - 1] + length(*step));
        }
        Ok(Stretch {
            offset,
            scale: used,
            way: (0..path.len())
                .map(|i| unit([rate[0][i], 0., rate[1][i]]))
                .collect(),
            path,
            s,
        })
    }
}

impl Stretch {
    /// The field at a point of the sole instead of at the pelvis.
    fn at(&self, points: &[Vec3]) -> Vec<Vec3> {
        let along: Col = points
            .iter()
            .enumerate()
            .map(|(i, p)| self.s[i] + dot3(sub(*p, self.path[i]), self.way[i]))
            .collect();
        sample3(&self.s, &self.offset, &along)
    }
}

fn bend(r: &mut [Mat3; 87], j: usize, from: Vec3, to: Vec3) {
    r[j] = mul_mat(&align(from, to), &r[j]);
}

/// Move the ankles with the terrain and solve only the change of the pole.
/// Skin twist, foot pitch and toe roll stay.
pub(super) fn nudge(
    rows: &[Col],
    target: &[Vec3],
    offsets: &[Vec<Vec3>; 2],
    hz: f64,
    active: &[f64],
) -> Vec<Col> {
    let (p, mut r) = action::fk(rows);
    let legs = [(69, &offsets[0]), (83, &offsets[1])];
    let need: Col = p
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let excess = |(j, delta): (usize, &Vec<Vec3>)| {
                let d = sub(sub(p[j], p[j + 2]), delta[i]);
                let reach = length(bone(j + 1)) + length(bone(j + 2)) - 0.0033;
                let flat = length(level(d));
                d[1] - (reach * reach - flat * flat).max(0.01).sqrt()
            };
            excess(legs[0]).max(excess(legs[1]))
        })
        .collect();
    let pay = envelope(&need, 0.059 * hz, 0.00096);
    let mut origin = target.to_vec();
    for (i, root) in origin.iter_mut().enumerate() {
        root[1] -= pay[i] * active[i];
        for (j, delta) in legs {
            let u = sub(p[i][j + 1], p[i][j]);
            let v = sub(p[i][j + 2], p[i][j + 1]);
            let hip = add(*root, mv(&r[i][1], bone(j)));
            let goal = add(add(p[i][j + 2], sub(target[i], p[i][1])), delta[i]);
            let (knee, end) = bend_chain(
                hip,
                goal,
                sub(unit(u), unit(v)),
                length(bone(j + 1)),
                length(bone(j + 2)),
            );
            bend(&mut r[i], j, u, sub(knee, hip));
            bend(&mut r[i], j + 1, v, sub(end, knee));
        }
    }
    let mut out = action::from_world(&origin, &r);
    for ((row, old), &w) in out.iter_mut().zip(rows).zip(active) {
        if w == 0. {
            row[3..].copy_from_slice(&old[3..]);
        }
    }
    out
}

/// A short run with fixed lead legs may hold one more stance. Its stretch
/// then uses the whole runway, and only the flights stay as they were.
fn transition(
    rows: &[Col],
    run: &Run,
    exit: f64,
    floor: f64,
) -> Result<(Vec<Col>, Vec<Vec3>, Fit), AjianError> {
    let (t, hz) = (run.t, run.hz);
    let probe = run.stretch(0.74, 0.144, exit)?;
    let tight = smoother(probe.scale.abs(), 0.153, 0.249);
    let exit = exit - 0.103 * tight;
    let field = run.stretch(LIMIT, 0.144 - 0.091 * tight, exit)?;
    let (p, r) = action::fk(rows);
    let window: Col = t
        .iter()
        .map(|&t| {
            smoother(t, run.on + 0.024, run.on + 0.224)
                * (1. - smoother(t, run.off - exit - 0.006, run.off - 0.031))
        })
        .collect();
    let offsets = [71, 85].map(|ankle| {
        let sole = soles(&p, &r, ankle);
        // A rolling foot has a stable forefoot until the toe leaves.
        let center: Vec<Vec3> = sole
            .iter()
            .map(|s| mix3(s[0], s[2], smoother(s[0][1] - s[2][1], -0.018, 0.042)))
            .collect();
        let shift = field.at(&center);
        let path = smooth3(&center, 0.025 * hz);
        let [vx, vz] =
            [0, 2].map(|c| gradient_step(&path.iter().map(|p| p[c]).collect::<Col>(), 1.));
        let mut step: Vec<Vec3> = (0..t.len())
            .map(|i| {
                let v = (vx[i] * vx[i] + vz[i] * vz[i]).sqrt() * hz;
                let free = (0.832 * (1. - SHAPE) + 0.288 * SHAPE) * ease(v, 1.3, 6.8);
                scale(sub(shift[i], field.offset[i]), (1. - free) * window[i])
            })
            .collect();
        // At full reach a leg may be straight for a moment: a lengthened
        // shin must not lower the pelvis while the foot is unloaded.
        let limit = length(bone(ankle - 1)) + length(bone(ankle)) - 0.004;
        let response: Col = (0..t.len())
            .map(|i| {
                let reach = length(add(sub(p[i][ankle], p[i][ankle - 2]), step[i])) - limit;
                let low = sole[i].iter().map(|s| s[1]).fold(f64::INFINITY, f64::min) - floor;
                1. - smoother(low, 0.003, 0.053) * (0.752 + 0.248 * smoother(reach, -0.043, 0.013))
            })
            .collect();
        for (d, w) in step.iter_mut().zip(smooth(&response, 0.024 * hz)) {
            *d = scale(*d, w);
        }
        step
    });
    let target: Vec<_> = run
        .root
        .iter()
        .zip(&field.offset)
        .map(|(p, d)| add(*p, *d))
        .collect();
    let out = nudge(rows, &target, &offsets, hz, &window);
    let fit = Fit {
        scale: field.scale,
        tight,
    };
    Ok((out, field.offset, fit))
}

/// Fit every run to its booked distance. Shifts add up along the course and
/// are rigid on both sides of a run, so every obstacle keeps its contacts.
pub(super) fn regulate(rows: &[Col], a: &mut Course) -> Result<(Vec<Col>, Vec<Fit>), AjianError> {
    let mut out = rows.to_vec();
    let mut delta = [0.; 3];
    let mut fits = Vec::with_capacity(a.seams.len());
    let mut last = 0;
    let shift = |rows: &mut [Col], d: Vec3| {
        for row in rows {
            for (x, d) in row.iter_mut().zip(d) {
                *x += d;
            }
        }
    };
    for k in 0..a.seams.len() {
        let (on, off) = a.run(k);
        let left = a.t.partition_point(|&t| t <= on - 0.264);
        let right = a.t.partition_point(|&t| t < off + 0.264);
        // The margins may reach into a neighbouring flight. They serve the
        // derivatives, and only its rigid offset may change there.
        let emit = left.max(last);
        let next = &a.packets[k + 1];
        let exit = if next.sheltered() { 0.361 } else { 0.171 };
        let end = next.start + (next.track.action.end * a.hz + 1e-7).floor() as isize;
        let stop = right.min(end.max(0) as usize);
        if emit as f64 / a.hz > on + 0.005 || (stop as f64 / a.hz) < off {
            return refuse("Insufficient exit interval");
        }
        let part = &rows[left..right];
        let run = Run {
            root: &tape::roots(part),
            hz: a.hz,
            t: &a.t[left..right],
            on,
            off,
            goal: a.seams[k].goal,
        };
        let (body, offset, fit) = transition(part, &run, exit, a.seams[k].level)?;
        shift(&mut out[last..emit], delta);
        out[emit..stop].clone_from_slice(&body[emit - left..stop - left]);
        shift(&mut out[emit..stop], delta);
        delta = add(delta, offset[offset.len() - 1]);
        let next = &mut a.packets[k + 1];
        next.loc = add(next.loc, delta);
        fits.push(fit);
        last = stop;
    }
    shift(&mut out[last..], delta);
    tape::steady(&mut out);
    Ok((out, fits))
}

/// Soften what the stretch did to the legs between the two flights.
pub(super) fn relax(raw: &[Col], rows: &mut [Col], a: &Course) {
    for k in 0..a.seams.len() {
        let (on, off) = a.run(k);
        let span = (on * a.hz).ceil() as usize + 1..(off * a.hz).floor() as usize;
        let prior: Vec<Col> = raw[span.clone()]
            .iter()
            .zip(&rows[span.clone()])
            .map(|(old, new)| {
                let mut row = old.clone();
                (row[0], row[2]) = (new[0], new[2]);
                row
            })
            .collect();
        let eased = trim(&prior, &rows[span.clone()], a.hz, 0.021, 0.26);
        rows[span].clone_from_slice(&eased);
    }
}
