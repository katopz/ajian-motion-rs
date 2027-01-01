//! Small offsets of a carrying hand relative to the current gait. The two
//! regressors consume leg and torso markers from the unmodified walk.
use super::*;
use crate::linalg::unwrap_axis0;
use crate::stride::{kernels::combine, signal::gradient_step, weights::group};

fn rhythmic(v: &[f64], h: f64) -> Col {
    smooth(v, h * 0.027)
        .into_iter()
        .zip(smooth(v, h * 0.193))
        .map(|(x, y)| x - y)
        .collect()
}

fn differential(v: &[f64], h: f64, spread: f64, scale: f64) -> Col {
    gradient_step(&smooth(v, h * spread), 1.)
        .into_iter()
        .map(|x| x * h * scale)
        .collect()
}

pub(super) struct Level {
    pub center: Vec3,
    pub yaw: f64,
    pub tip: f64,
    pub elbow: f64,
    pub ex: f64,
    pub ez: f64,
    pub step: f64,
}

fn response(a: &Body, s: f64, support: f64) -> (Vec<Col>, Vec<Col>) {
    let h = a.hz;
    let n = a.t.len();
    let body = &a.body;
    let leg = if s < 0. { 69 } else { 83 };
    let shoulder = if s < 0. { 7 } else { 33 };
    let xz =
        [0, 2].map(|k| differential(&body.iter().map(|p| p[1][k]).collect::<Col>(), h, 0.103, 1.));
    let mut angle: Col = (0..n).map(|i| xz[0][i].atan2(xz[1][i])).collect();
    unwrap_axis0(&mut angle);
    let heading = smooth(&angle, 0.107 * h);
    let turn: Col = smooth(
        &gradient_step(&heading, 1.)
            .iter()
            .map(|x| x * h * s)
            .collect::<Col>(),
        0.171 * h,
    )
    .iter()
    .map(|x| (x * 0.563).tanh())
    .collect();
    let pace: Col = (0..n).map(|i| length([xz[0][i], 0., xz[1][i]])).collect();
    let speed: Col = smooth(&pace, 0.27 * h)
        .iter()
        .map(|v| ((v - 2.62) / 2.).clamp(-1.09, 1.22))
        .collect();
    let mut leg_features: [Col; 7] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut torso: [Col; 12] = std::array::from_fn(|_| Vec::with_capacity(n));
    for (p, &theta) in body.iter().zip(&heading) {
        let r = ry(theta);
        let forward = mv(&r, EZ);
        let right = scale(mv(&r, EX), s);
        let step = sub(p[leg + 2], p[154 - leg]);
        let upper = unit(sub(p[leg + 1], p[leg]));
        let lower = unit(sub(p[leg + 2], p[leg + 1]));
        let toe = unit(sub(p[leg + 3], p[leg + 2]));
        let values = [
            dot3(step, forward),
            step[1],
            dot3(upper, forward),
            dot3(lower, forward),
            p[1][1],
            dot3(upper, right),
            dot3(toe, forward),
        ];
        for (v, z) in leg_features.iter_mut().zip(values) {
            v.push(z)
        }
        let mid = sub(scale(add(p[shoulder], p[40 - shoulder]), 0.5), p[1]);
        let half = scale(sub(p[shoulder], p[40 - shoulder]), 0.5);
        let hip = scale(sub(p[leg], p[152 - leg]), 0.5);
        let lean = sub(p[3], p[1]);
        for (block, v) in torso.chunks_mut(3).zip([mid, half, hip, lean]) {
            let [x, y, z] = mv(&tr(&r), v);
            block[0].push(s * x);
            block[1].push(y);
            block[2].push(z);
        }
    }
    let scales = [0.294, 0.096, 0.169, 0.192, 0.027, 0.057, 0.163];
    let [p, y, b, extend, height, spread, roll] = std::array::from_fn(|k| {
        rhythmic(&leg_features[k], h)
            .iter()
            .map(|x| x / scales[k])
            .collect::<Col>()
    });
    let dp = differential(&p, h, 0.053, 0.111);
    let vertical = differential(&height, h, 0.051, 0.072);
    let mut low = vec![p, dp, height, vertical, y, b, extend, spread, roll];
    for (x, y) in [(0, 1), (0, 0), (1, 1), (4, 0), (4, 1)] {
        let product: Col = low[x].iter().zip(&low[y]).map(|(u, v)| u * v).collect();
        low.push(rhythmic(&product, h));
    }
    for v in &mut low {
        *v = rhythmic(v, h)
    }
    for (v, scale) in torso.iter_mut().zip([
        0.022, 0.006, 0.021, 0.014, 0.011, 0.029, 0.015, 0.008, 0.024, 0.016, 0.008, 0.012,
    ]) {
        *v = rhythmic(v, h).iter().map(|x| x / scale).collect();
    }
    let deriv = torso.each_ref().map(|v| differential(v, h, 0.05, 0.082));
    let model = group("stable");
    let predict = |input: &[f64], coef: &str, scale: &str| {
        let mut y = combine(input, model.vec(coef));
        for (v, c) in y.iter_mut().zip(model.vec(scale)) {
            *v = c * (*v / c).tanh()
        }
        y
    };
    let mut control = Vec::with_capacity(n);
    let mut raw = Vec::with_capacity(n);
    for i in 0..n {
        let mut input = [0.; 42];
        for k in 0..14 {
            input[k] = low[k][i];
            input[14 + k] = input[k] * speed[i];
            input[28 + k] = input[k] * turn[i];
        }
        control.push(predict(&input, "coef", "scale"));
        for (v, col) in input[9..33].iter_mut().zip(torso.iter().chain(&deriv)) {
            *v = col[i]
        }
        raw.push(predict(&input[..33], "trunk_coef", "trunk_scale"));
    }
    let mut control = smooth_rows(&control, 0.024 * h);
    for row in &mut control {
        for (v, w) in row.iter_mut().zip(model.vec("admit")) {
            *v *= w
        }
    }
    let mut hand = smooth_rows(&raw, 0.022 * h);
    let caps = [0.022_f64, 0.014, 0., 0.017, 0.011, 0.014];
    for (i, row) in hand.iter_mut().enumerate() {
        let mask = support * (1. - smoother(a.v[i], 3.077, 3.926));
        for ((v, cap), gain) in row.iter_mut().zip(caps).zip(model.vec("trunk_gain")) {
            *v = mask * gain * cap * (*v / cap.max(0.001)).tanh();
        }
    }
    (control, hand)
}

pub(super) fn held_center(a: &Body, s: f64, vessel: bool, support: f64) -> Vec<Level> {
    let n = a.t.len();
    let h = a.hz;
    let ball = if vessel { 0. } else { 1. };
    let (control, hand) = response(a, s, support);
    let turn = smooth(&gradient(&a.heading, &a.t), 0.107 * h);
    let speed = smooth(&gradient(&a.v, &a.t), 0.162 * h);
    let follow: Vec<_> = (0..n)
        .map(|i| mv(&tr(&a.axes[i]), joint_offset(&a.r[i], wrist(s) - 2)))
        .collect();
    let slow = smooth3(&follow, h * 0.205);
    let step: Col = a.v.iter().map(|&v| ease(v, 1.4, 3.842)).collect();
    let up: Col = (0..n)
        .map(|i| 0.165 + 0.034 * step[i] - 0.024 * ball + a.root[i][1])
        .collect();
    let sy = smooth(&up, 0.099 * h);
    (0..n)
        .map(|i| {
            let gait = step[i];
            let corner = (turn[i] * 0.732).tanh() * s;
            let swing = sub(follow[i], slow[i]);
            let confidence = support * (1. - smoother(a.v[i], 3.38, 4.061));
            let x = 0.199 + 0.039 * gait + 0.023 * ball - 0.018 * corner + 0.359 * s * swing[0];
            let z = 0.251 - 0.012 * ball - 0.023 * gait
                + 0.021 * corner
                + (0.474 * swing[2] - 0.023 * corner + 0.011 * speed[i]);
            let y = mix(up[i], sy[i], 0.624 - 0.136 * gait) + 0.66 * confidence * control[i][1];
            let center = add(a.root[i], turned(&a.axes[i], s * x, y - a.root[i][1], z));
            Level {
                center: add(
                    center,
                    turned(&a.axes[i], s * hand[i][0], hand[i][1], hand[i][2]),
                ),
                yaw: -0.394 - 0.074 * gait + 0.053 * corner,
                tip: 0.224 + 0.141 * gait - 0.059 * ball + 0.046 * corner,
                step: gait,
                elbow: 0.48 * confidence * control[i][4] + hand[i][4],
                ex: hand[i][3],
                ez: hand[i][5],
            }
        })
        .collect()
}
