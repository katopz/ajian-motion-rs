//! Sweep the forearm and finger tips clear of the loaded thigh.
use super::*;

fn estimate(mut p: Vec3, r: &[Mat3; 87], mut j: usize) -> Vec3 {
    while j > 1 {
        let parent = body().par[j] as usize;
        p = add(p, mv(&r[parent], bone(j)));
        j = parent;
    }
    p
}
fn sweep(root: Vec3, r: &[Mat3; 87], s: f64, h: f64) -> (Vec3, f64) {
    let (j, i) = if s < 0. { (9, 69) } else { (35, 83) };
    let hip = estimate(root, r, i);
    let delta = mv(&r[i], bone(i + 1));
    let shoulder = estimate(root, r, j - 2);
    let elbow = add(shoulder, mv(&r[j - 2], bone(j - 1)));
    let hand = add(elbow, mv(&r[j - 1], bone(j)));
    let mut points = [[0.; 3]; 11];
    points[0] = mix3(elbow, hand, 0.52);
    points[1] = mix3(elbow, hand, 0.811);
    points[2] = hand;
    for (idx, k) in [1, 4, 7, 10].into_iter().enumerate() {
        let base = add(hand, mv(&r[j], bone(j + k)));
        let tip = add(
            add(base, mv(&r[j + k], bone(j + k + 1))),
            mv(&r[j + k + 1], bone(j + k + 2)),
        );
        points[3 + 2 * idx] = base;
        points[4 + 2 * idx] = tip;
    }
    let radii = [
        0.032, 0.028, 0.022, 0.016, 0.013, 0.016, 0.013, 0.016, 0.013, 0.016, 0.013,
    ];
    let right = mv(&ry(h), EX);
    let shin = unit(cross(EY, delta));
    let v = length([delta[0], 0., delta[2]]);
    let out = scale(unit(mix3(right, shin, 0.772 * ease(v, 0.115, 0.337))), s);
    let axis = cross(scale(EY, -1.), out);
    let den = dot3(delta, delta).max(0.001);
    let src = points.map(|p| sub(p, shoulder));
    let mut gap = f64::INFINITY;
    let mut cost = [0.; 20];
    for (k, c) in cost.iter_mut().enumerate().rev() {
        let a = k as f64 * 0.048;
        let rot = expv(scale(axis, a));
        for (p, rad) in src.iter().zip(radii) {
            let d = sub(add(mv(&rot, *p), shoulder), hip);
            let u = (dot3(d, delta) / den).clamp(0., 1.);
            gap = gap.min(length(sub(d, scale(delta, u))) - (0.091 - 0.035 * u) - rad);
        }
        *c = a + softplus((0.002 - gap) / 0.005) * 0.116;
    }
    let best = cost.iter().copied().fold(f64::INFINITY, f64::min);
    let mut sum = 0.;
    let mut weights = 0.;
    for (k, c) in cost.iter().enumerate() {
        let w = (-(c - best) / 0.021).exp();
        weights += w;
        sum += w * (k as f64 * 0.048);
    }
    (axis, sum / weights * ease(0.024 - gap, 0., 0.037))
}
impl Turn {
    pub(super) fn free_hands(&self, r: &mut World, root: &[Vec3], h: &[f64]) {
        for (s, j) in [(-1., 9), (1., 35)] {
            let (axes, turn): (Vec<_>, Col) = self
                .t
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let (axis, w) = sweep(root[i], &r[i], s, h[i]);
                    (axis, w * (0.724 * pulse(x, -0.369, -0.133, 0.529, 0.721)))
                })
                .unzip();
            let mut result = smooth(
                &action::envelope(&turn, 0.103 * self.hz, 0.007),
                0.065 * self.hz,
            );
            let decay = (-1. / (0.157 * self.hz)).exp();
            for i in 1..result.len() {
                result[i] = result[i].max(result[i - 1] * decay);
            }
            for ((row, axis), angle) in r.iter_mut().zip(axes).zip(smooth(&result, 0.048 * self.hz))
            {
                let rot = expv(scale(axis, angle));
                for m in &mut row[j - 2..j + 16] {
                    *m = mul_mat(&rot, m);
                }
            }
        }
    }
}
