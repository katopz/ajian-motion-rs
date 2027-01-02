//! The clearance a running foot keeps over the floor, from its speed, its
//! advance and whether it rises or falls.
use super::{signal::gradient, state::Col, vectors::*, weights::group};
use crate::linalg::{dot3, expit, mv, Vec3};

/// How the patch of a sole next to the floor moves.
pub(super) struct Passage {
    pub speed: Col,
    pub advance: Col,
    pub rise: Col,
    pub height: Col,
}

/// Heel, arch, ball and toe of the foot at ankle `w`.
pub(super) fn soles(p: &[[Vec3; 87]], r: &World, w: usize) -> Vec<[Vec3; 4]> {
    let (ankle, toe) = (rest(w)[1], rest(w + 1)[1]);
    let marks = [
        (w, [0., -ankle + 0.001, -0.025]),
        (w, [0., -ankle + 0.001, 0.041]),
        (w + 1, [0., -toe + 0.002, 0.001]),
        (w + 1, [0., -toe + 0.005, 0.055]),
    ];
    p.iter()
        .zip(r)
        .map(|(p, r)| marks.map(|(j, v)| add(p[j], mv(&r[j], v))))
        .collect()
}

pub(super) fn gradient3(v: &[Vec3], t: &[f64]) -> Vec<Vec3> {
    let [x, y, z] = [0, 1, 2].map(|c| gradient(&v.iter().map(|p| p[c]).collect::<Col>(), t));
    (0..v.len()).map(|i| [x[i], y[i], z[i]]).collect()
}

pub(super) fn observe(points: &[[Vec3; 4]], root: &[Vec3], t: &[f64], hz: f64) -> Passage {
    let travel = gradient3(&smooth3(root, hz * 0.091), t);
    let rates: [Vec<Vec3>; 4] = std::array::from_fn(|k| {
        let track: Vec<_> = points.iter().map(|p| p[k]).collect();
        gradient3(&smooth3(&track, hz * 0.019), t)
    });
    let mut out = Passage {
        speed: Col::with_capacity(t.len()),
        advance: Col::with_capacity(t.len()),
        rise: Col::with_capacity(t.len()),
        height: Col::with_capacity(t.len()),
    };
    for (i, marks) in points.iter().enumerate() {
        let v = [travel[i][0], 0., travel[i][2]];
        let low = marks.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let weight = marks.map(|p| (-(p[1] - low) / 0.005).exp());
        let sum: f64 = weight.iter().sum();
        let rate = (0..4).fold([0.; 3], |s, k| add(s, scale(rates[k][i], weight[k] / sum)));
        out.speed.push(length(v));
        out.advance.push(dot3(rate, unit(v)));
        out.rise.push(rate[1]);
        out.height.push(low);
    }
    out
}

/// The lift in metres that a swinging sole usually has.
pub(super) fn infer(speed: f64, advance: f64, rise: f64) -> f64 {
    let table = group("sole_lift");
    let (knots, coef) = (table.vec("knots"), table.vec("coef"));
    let n = knots.len();
    let v = advance.clamp(knots[0], knots[n - 1]);
    let i = knots.partition_point(|k| *k < v).clamp(1, n - 1);
    let u = (v - knots[i - 1]) / (knots[i] - knots[i - 1]);
    let falling = expit(-rise / 0.186);
    let tempo = ((speed - 3.74) / 1.92).clamp(-1.25, 1.25);
    // Four banks of hat functions: rising, falling, and both again with tempo.
    let bank = |b: usize| (1. - u) * coef[b * n + i - 1] + u * coef[b * n + i];
    let plain = (1. - falling) * bank(0) + falling * bank(1);
    let paced = (1. - falling) * bank(2) + falling * bank(3);
    (plain + tempo * paced) * 0.001
}
