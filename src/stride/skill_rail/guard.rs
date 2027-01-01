//! Preserve incoming foot plants while separating passing shins.
use crate::{
    linalg::{cross, dot3, mul_mat, Vec3},
    stride::{
        action::{envelope, fk, from_world},
        vectors::*,
    },
};

fn closest([l, r]: [Vec3; 2], [a, b]: [Vec3; 2]) -> (f64, f64, Vec3) {
    let (u, v, d) = (sub(a, l), sub(b, r), sub(r, l));
    let (uu, uv, vv, ud, vd) = (dot3(u, u), dot3(u, v), dot3(v, v), dot3(u, d), dot3(v, d));
    let x = ((vv * ud - uv * vd) / (uu * vv - uv * uv).max(1e-8)).clamp(0., 1.);
    let y = ((uv * x - vd) / vv).clamp(0., 1.);
    let x = ((uv * y + ud) / uu).clamp(0., 1.);
    (x, y, sub(add(d, scale(v, y)), scale(u, x)))
}
pub(in crate::stride) fn guard(rows: &mut [Vec<f64>], t: &[f64], onset: f64, hz: f64) {
    let lo = t.partition_point(|x| *x <= onset - 0.707);
    let hi = t.partition_point(|x| *x < onset - 0.12);
    if hi - lo < 3 {
        return;
    }
    let rows = &mut rows[lo..hi];
    let (p, mut r) = fk(rows);
    let gate = |i: usize| {
        let u = t[lo + i] - onset;
        smoother(u, -0.707, -0.559) * (1. - smoother(u, -0.224, -0.12))
    };
    let mut turns = [vec![], vec![]];
    for (i, b) in p.iter().enumerate() {
        let (x, y, d) = closest([b[70], b[84]], [b[71], b[85]]);
        let gap = (0.107 - 0.0165 * (x + y) - length(d)).max(0.) * gate(i);
        let direction = unit(add(
            scale(unit(d), 0.413),
            scale(unit(sub(b[83], b[69])), 0.741),
        ));
        let w = [(69, x - 1.), (83, 1. - y)].map(|(k, f)| {
            let axis = unit(sub(b[k + 2], b[k]));
            f * dot3(cross(axis, sub(b[k + 1], b[k])), direction)
        });
        let delta = gap / (0.004 + w[0] * w[0] + w[1] * w[1]);
        for m in 0..2 {
            turns[m].push(w[m] * delta)
        }
    }
    if turns.iter().flatten().all(|&v| v == 0.) {
        return;
    }
    for (k, v) in [69, 83].into_iter().zip(turns) {
        let pos = envelope(&v, hz * 0.055, 0.000451);
        let neg = envelope(
            &v.iter().map(|x| -x).collect::<Vec<_>>(),
            hz * 0.055,
            0.000451,
        );
        for (i, b) in p.iter().enumerate() {
            let angle = 0.169 * (1.271 * (pos[i] - neg[i]) / 0.169).tanh() * gate(i);
            let rot = expv(scale(unit(sub(b[k + 2], b[k])), angle));
            for j in [k, k + 1] {
                r[i][j] = mul_mat(&rot, &r[i][j]);
            }
        }
    }
    rows.clone_from_slice(&from_world(&p.iter().map(|b| b[1]).collect::<Vec<_>>(), &r));
}
