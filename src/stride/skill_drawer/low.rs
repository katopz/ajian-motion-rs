//! Resolve close grasps below waist level with both shoulders and both shoes.
use super::stations::anchors;
use super::*;
use crate::stride::{
    action::soften,
    field,
    signal::{interp, maximum_filter},
};
const LEGS: [usize; 8] = [69, 70, 71, 72, 83, 84, 85, 86];
const TORSO: [usize; 7] = [1, 2, 3, 6, 32, 4, 5];

struct Support {
    root: Vec<Vec3>,
    legs: Vec<[Mat3; 8]>,
}

impl Support {
    fn capture(a: &Station) -> Self {
        Self {
            root: a.root.clone(),
            legs: a.r.iter().map(|r| LEGS.map(|j| r[j])).collect(),
        }
    }
    fn resolve(self, a: &mut Station, weight: &[f64]) {
        anchors(a);
        for (i, &w) in weight.iter().enumerate() {
            a.root[i] = mix3(self.root[i], a.root[i], w);
            for (j, original) in LEGS.into_iter().zip(self.legs[i]) {
                a.r[i][j] = blend(&original, &a.r[i][j], w);
            }
        }
    }
}

// For an even window SciPy takes one more sample on the left. A second
// adjacent odd window shares all but its first and last samples.
fn peaks(v: &[f64], width: f64) -> Col {
    let n = (width as usize).max(3);
    let mut p = maximum_filter(v, (n - 1) / 2);
    if n.is_multiple_of(2) {
        for i in (1..p.len()).rev() {
            p[i] = p[i].max(p[i - 1]);
        }
    }
    p
}

pub(super) fn lower(d: &mut Drawer, cfg: &Value) {
    let height = field(cfg, "height", 0.788);
    let weight = 1. - smoother(height, 0.482, 0.712);
    if weight == 0. {
        return;
    }
    let speed = field(cfg, "urgency", 1.);
    let deficit = smoother(0.612 - height, -0.016, 0.307);
    let a = &mut d.station;
    let n = a.t.len();
    let old = Support::capture(a);
    let original: Vec<_> = a.r.iter().map(|r| TORSO.map(|j| r[j])).collect();
    let mut theta = vec![0f64; n];
    let mut used = Vec::with_capacity(n);
    let mut masks = Vec::with_capacity(n);
    for (i, &t) in a.t.iter().enumerate() {
        let (u, v) = ((t - a.c) * speed, (t - d.grab) * speed);
        let reach = smoother(u, -0.691, -0.022) * (1. - smoother(v, 0.035, 0.676));
        let work = reach * weight;
        a.root[i][2] += -0.008 * work - 0.021 * work * deficit;
        let open = smoother(u, -0.796, -0.028) * (1. - smoother(v, 0.027, 0.673));
        let enter = smoother(u, -0.19, -0.015) * (1. - smoother(v, 0., 0.129));
        let approach = window(v, -0.279, -0.01, 0., 0.109);
        masks.push((open, enter, approach, smoother(u, 0., 0.297)));
        used.push(smoother(u, -0.997, -0.675) * (1. - smoother(v, 0.64, 0.91)));
    }

    // The close-grasp controller has no learned crouch. Reserve reach for
    // the second hand, spreading each deficit over the approach.
    let mut need = vec![0.; n];
    for _ in 0..3 {
        for (i, v) in need.iter_mut().enumerate() {
            let (_, enter, approach, _) = masks[i];
            let extra = |s, target, radius: f64| {
                let shoulder = add(a.root[i], joint_offset(&a.r[i], wrist(s) - 2));
                (length(sub(shoulder, target)) - radius).max(0.)
            };
            *v = (extra(d.s, d.handle[i], 0.416) * enter)
                .max(extra(-d.s, d.fruit, 0.416 - 0.012) * approach);
        }
        let envelope = peaks(&need, 0.31 * a.hz);
        let near = smooth(&envelope, 0.101 * a.hz);
        let far = smooth(&peaks(&envelope, 0.39 * a.hz), 0.096 * a.hz);
        for i in 0..n {
            let (open, _, _, push) = masks[i];
            let spend =
                (0.65 * near[i] + 0.35 * far[i]).min(0.148) * open * (weight * 1.57).min(1.);
            theta[i] = (theta[i] + (spend * 0.769).min(0.124)).min(0.506);
            for ((j, w), start) in TORSO
                .into_iter()
                .zip([0.767, 1.014, 1.081, 1.064, 1.064, 0.614, 0.184])
                .zip(original[i])
            {
                a.r[i][j] = mul_mat(&xyz(w * theta[i], 0., 0.), &start);
            }
            a.root[i][1] -= 0.739 * spend;
            a.root[i][2] += spend * (0.156 - 0.219 * push);
        }
    }
    old.resolve(a, &used);
    for (lean, theta) in d.lean.iter_mut().zip(theta) {
        *lean += theta;
    }
}

// Retime the bend without retiming the hands or the foot contacts.
pub(super) fn bend_shift(d: &mut Drawer, cfg: &Value, before: &[Vec3]) {
    let height = field(cfg, "height", 0.788);
    let low = 1. - smoother(height, 0.352, 0.706);
    if low <= 0.001 {
        return;
    }
    let speed = field(cfg, "urgency", 1.);
    let nearest = 1.
        - smoother(
            field(cfg, "reach", 0.481) - field(cfg, "slide", 0.257),
            0.14,
            0.338,
        );
    let limit_z = smoother(0.53 - height, 0.009, 0.148);
    let back = (0.016 + 0.054 * nearest) * 0.54 * limit_z;
    let close = (0.47 + 0.53 * nearest) * limit_z * 0.62;
    let a = &mut d.station;
    let old = Support::capture(a);
    let dy: Col = a
        .root
        .iter()
        .zip(before)
        .map(|(x, y)| x[1] - y[1])
        .collect();
    let gap = (d.grab - a.c) * speed;
    let mut form = Vec::with_capacity(a.t.len());
    let mut turns = Vec::with_capacity(a.t.len());
    for (i, &t) in a.t.iter().enumerate() {
        let (u, v) = ((t - a.c) * speed, (t - d.grab) * speed);
        form.push(window(u, -1.12, -0.58, gap + 0.536, gap + 1.129));
        let early = window(u, -1.1, -0.689, -0.568, -0.054);
        let late = window(v, 0.036, 0.433, 0.617, 1.048);
        let local = t + (0.149 * early - 0.123 * late) * 0.728 * low;
        let shift = back * window(u, -0.11, 0.349, gap + 0.173, gap + 0.678);
        a.root[i][1] += interp(local, &a.t, &dy) - dy[i];
        a.root[i][2] -= shift;
        a.root[i][1] -= 0.19 * shift;
        let turn = interp(local, &a.t, &d.lean) - d.lean[i] + 0.46 * shift;
        turns.push(turn);
        for (j, w) in TORSO
            .into_iter()
            .zip([0.695, 1.014, 1.011, 1.011, 1.011, 0.649, 0.129])
        {
            a.r[i][j] = mul_mat(&xyz(w * turn, 0., 0.), &a.r[i][j]);
        }
        let free = close * window(u, -0.371, 0.214, gap + 0.11, gap + 0.52);
        let passback = close * window(v, -0.244, 0.126, 0.325, 0.677);
        a.root[i][2] -= 0.046 * passback;
        for (foot, s) in a.feet.iter_mut().zip([-1., 1.]) {
            foot.pole[i] += s * (0.293 * free + 0.163 * passback);
        }
    }
    old.resolve(a, &form);
    for (lean, turn) in d.lean.iter_mut().zip(turns) {
        *lean += turn;
    }

    let offset = sub(d.fruit, d.tray[d.tray.len() - 1]);
    let mut active = Vec::with_capacity(a.t.len());
    let mut gaze = Vec::with_capacity(a.t.len());
    for (i, &t) in a.t.iter().enumerate() {
        let u = (t - a.c) * speed;
        let intent = mix3(
            d.handle[i],
            add(d.tray[i], offset),
            smoother(u, -0.113, 0.331),
        );
        let eye = add(
            add(a.root[i], joint_offset(&a.r[i], 5)),
            mv(&a.r[i][5], [0., 0.017, 0.029]),
        );
        gaze.push(align(mv(&a.r[i][5], EZ), unit(sub(intent, eye))));
        active.push(0.79 * low.powf(0.43) * window(u, -0.603, -0.109, gap - 0.129, gap + 0.265));
    }
    for (j, w) in [(4, 0.44), (5, 0.813)] {
        let target: Vec<_> = gaze
            .iter()
            .zip(&a.r)
            .map(|(g, r)| mul_mat(g, &r[j]))
            .collect();
        for (i, q) in soften(&target, 0.079 * a.hz).iter().enumerate() {
            a.r[i][j] = blend(&a.r[i][j], q, active[i] * w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::peaks;

    #[test]
    fn even_windows_retain_the_earlier_shoulder_peak() {
        let need = [0., 0., 1., 0., 0., 0.];
        assert_eq!(peaks(&need, 3.9), [0., 1., 1., 1., 0., 0.]);
        assert_eq!(peaks(&need, 4.1), [0., 1., 1., 1., 1., 0.]);
    }
}
