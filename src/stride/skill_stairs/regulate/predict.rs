//! Conditional Fourier coefficients and a residual from the generated legs.
use super::*;
use crate::{
    scipy_interp::Pchip,
    stride::{kernels::combine, signal::harmonics, weights::group},
};
pub(super) struct Targets {
    pub(super) expected: f64,
    pub(super) limbs: [Vec<Col>; 2],
    phase: Col,
    features: [f64; 15],
}

fn terms(p: &Plan) -> [f64; 15] {
    let up = if p.rise == 0. { 0. } else { p.rise.signum() };
    let dt = ((0.36 - p.dt) / 0.137).clamp(-1.23, 1.182);
    let step = ((p.step - 0.345) / 0.244).clamp(-0.566, 1.553);
    let riser = ((p.rise.abs() - 0.214) / 0.159).clamp(-0.733, 1.453);
    let run = p.run - 0.38;
    let source = 0.886 - 0.48;
    let rate = (step * 0.52 + riser * 0.48).clamp(-0.73, 1.36);
    [
        1.,
        up,
        dt,
        run,
        rate,
        source,
        up * dt,
        up * run,
        up * rate,
        up * source,
        dt * rate,
        run * rate,
        source * run,
        source * rate,
        dt * dt,
    ]
}
fn waves(phase: f64, params: &[f64]) -> Col {
    combine(&harmonics(phase * 0.5, 3), params)
}
pub(super) fn targets(p: &Plan, t: &[f64]) -> Targets {
    let net = group("stair_carry");
    let features = terms(p);
    let mut params = combine(&features, net.vec("weight"));
    let extent = combine(&features, net.vec("excursion"));
    let raw: Vec<_> = (0..64)
        .map(|i| waves(i as f64 / 32. - 1., &params))
        .collect();
    let mut expected = 0.;
    for (j, goal) in extent.into_iter().enumerate() {
        let width = goal.clamp(net.vec("minimum")[j], net.vec("maximum")[j]);
        if j == 8 {
            expected = leg() * width;
        }
        let amp = span(raw.iter().map(|v| v[j]).collect());
        let factor = 1. + 0.76 * ((width / amp.max(0.004)).clamp(0.672, 1.44) - 1.);
        for row in params.as_chunks_mut::<13>().0.iter_mut().skip(1) {
            row[j] *= factor;
        }
    }
    let axis: Col = (0..p.ticks.len())
        .map(|i| (i + usize::from(p.first < 0.)) as f64)
        .collect();
    let window = Pchip::new(&p.ticks, &axis);
    let clock = |t: f64| {
        let at = t.clamp(p.ticks[0], *p.ticks.last().unwrap());
        window.eval(at) + (t - at) / p.dt
    };
    let limbs = [1., 0.].map(|offset| {
        t.iter()
            .map(|t| waves(clock(t + 0.027) + offset, &params))
            .collect()
    });
    Targets {
        expected,
        limbs,
        phase: t.iter().copied().map(clock).collect(),
        features,
    }
}
fn torso_legs(v: &Points, r: &[Mat3; 87], s: f64, f: &Mat3) -> [f64; 15] {
    let hip = mv(f, sub(v[83], v[69]));
    let up = mv(&mul_mat(f, &r[1]), EY);
    let mut x = [0.; 15];
    x[..3].copy_from_slice(&[
        s * horizontal(hip),
        s * unit(hip)[1].clamp(-1., 1.).asin(),
        up[2].atan2(up[1]),
    ]);
    for (dst, side) in x[3..].as_chunks_mut::<6>().0.iter_mut().zip([s, -s]) {
        let j = if side < 0. { 69 } else { 83 };
        let foot = scale(mv(f, sub(v[j + 2], v[1])), 1. / leg());
        let thigh = mv(f, sub(v[j + 1], v[j]));
        let calf = mv(f, sub(v[j + 2], v[j + 1]));
        let toe = mv(&mul_mat(f, &r[j + 2]), EZ);
        dst.copy_from_slice(&[
            foot[0] * side,
            foot[1],
            foot[2],
            angle(thigh, calf),
            pitch(thigh),
            (-toe[1]).atan2(length([toe[0], 0., toe[2]])),
        ]);
    }
    x
}
impl Targets {
    pub(super) fn linked(
        &self,
        p: &Plan,
        points: &[Points],
        r: &World,
        heading: &[Mat3],
    ) -> [Vec<Col>; 2] {
        let net = group("stair_carry");
        let base = combine(&self.features, net.vec("expected"));
        let w = combine(
            &[1., 0.48, p.run - 0.44, (0.346 - p.dt) / 0.242],
            net.vec("respond"),
        );
        let mut out = self.limbs.clone();
        for (side, rows) in out.iter_mut().enumerate() {
            let mut delta = Vec::with_capacity(rows.len());
            for (i, &h) in heading.iter().enumerate() {
                let s = if side == 0 { -1. } else { 1. };
                let mut x = torso_legs(&points[i], &r[i], s, &tr(&h));
                let b = waves(self.phase[i] + if s < 0. { 1. } else { 0. }, &base);
                for ((v, m), width) in x.iter_mut().zip(b).zip(net.vec("range0")) {
                    *v = 3.4 * (((*v - m) / width) / 3.4).tanh();
                }
                let mut corr = combine(&x, &w);
                for (v, cap) in corr.iter_mut().zip(net.vec("span")) {
                    *v = 0.664 * cap * (*v / cap).tanh();
                }
                delta.push(corr);
            }
            let hz = 1. / (1. / p.hz);
            for ((row, fast), slow) in rows
                .iter_mut()
                .zip(smooth_rows(&delta, 0.029 * hz))
                .zip(smooth_rows(&delta, 0.297 * hz))
            {
                for ((v, x), y) in row.iter_mut().zip(fast).zip(slow) {
                    *v += x - 0.57 * y;
                }
            }
        }
        out
    }
}
