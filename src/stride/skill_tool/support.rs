//! Fitted statistics of two-handed work, with a small learned residual. Only
//! the intended wrists and the two ankles go in; the trunk comes out.
use super::{component, shift, Source};
use crate::linalg::{mv, Vec3};
use crate::np_tanh::tanh;
use crate::stride::{
    action::Anchor,
    kernels::combine,
    signal::gradient_step,
    state::Col,
    vectors::*,
    weights::{group, Group},
};

const INPUTS: usize = 10;
const AXES: usize = 5;
const OUTPUTS: usize = 11;
type Row = [f64; OUTPUTS];

const SCALE: Row = [0.079, 0.086, 0.112, 15., 8., 15., 7., 13., 6., 0.155, 0.155];
const LOWEST: Row = [
    -0.36, -0.07, -0.46, -24., -40., -64., -29., -51., -25., -0.34, -0.34,
];
const HIGHEST: Row = [0.36, 0.47, 0.48, 79., 40., 64., 29., 51., 25., 0.525, 0.525];
const MIRROR_IN: [f64; INPUTS] = [-1., 1., 1., 1., -1., -1., 1., -1., -1., 1.];
const MIRROR_OUT: Row = [-1., 1., 1., 1., -1., -1., -1., -1., -1., 1., 1.];

/// Metres for the first three, then degrees.
pub(in crate::stride) struct Support {
    pub shift: Col,
    pub lower: Col,
    pub advance: Col,
    pub lean: Col,
    pub side: Col,
    pub twist: Col,
    pub slope: Col,
    pub pelvis: Col,
    pub roll: Col,
}

impl Support {
    fn none(n: usize) -> Self {
        let col = || vec![0.; n];
        Self {
            shift: col(),
            lower: col(),
            advance: col(),
            lean: col(),
            side: col(),
            twist: col(),
            slope: col(),
            pelvis: col(),
            roll: col(),
        }
    }
}

fn mirror(y: Row) -> Row {
    let mut z: Row = std::array::from_fn(|k| y[k] * MIRROR_OUT[k]);
    z.swap(OUTPUTS - 2, OUTPUTS - 1);
    z
}

/// Linear interpolation of the table over its five axes, in the single
/// precision of the table.
fn statistics(net: &Group, x: &[f64]) -> Row {
    const START: [f64; AXES] = [-1.25, -2., -0.25, -0.6, -1.32];
    const STEP: [f64; AXES] = [0.205, 0.2, 0.184, 0.277, 0.284];
    let grid = net.arr("grid");
    let mut low = [0; AXES];
    let mut part = [0.; AXES];
    for k in 0..AXES {
        let last = (grid.shape[k] - 1) as f64;
        let c = ((x[k] - START[k]) / STEP[k]).clamp(0., last);
        low[k] = c.floor() as usize;
        part[k] = c - c.floor();
    }
    let mut sum = [0.; OUTPUTS];
    for corner in 0..1 << AXES {
        let (mut at, mut weight) = (0, 1.);
        for k in 0..AXES {
            let up = corner >> (AXES - 1 - k) & 1;
            at = at * grid.shape[k] + (low[k] + up).min(grid.shape[k] - 1);
            weight *= if up == 1 { part[k] } else { 1. - part[k] };
        }
        let cell = &grid.data[at * OUTPUTS..(at + 1) * OUTPUTS];
        for (s, v) in sum.iter_mut().zip(cell) {
            *s += v * weight;
        }
    }
    sum.map(|v| f64::from(v as f32))
}

fn policy(net: &Group, x: &[[f64; INPUTS]], hz: f64) -> Vec<(Row, Row)> {
    let last = x.len() - 1;
    let leads = [2. / 15., 5. / 15.].map(|s: f64| ((s * hz).round_ties_even() as usize).max(1));
    let layer = |x: &[f64], w: &str, b: &str| -> Col {
        combine(x, net.vec(w))
            .iter()
            .zip(net.vec(b))
            .map(|(x, b)| x + b)
            .collect()
    };
    let (mean, spread) = (net.vec("u"), net.vec("s"));
    (0..x.len())
        .map(|i| {
            let mut a = x[i].to_vec();
            for k in leads {
                let (fore, rear) = (&x[(i + k).min(last)], &x[i.saturating_sub(k)]);
                a.extend((0..INPUTS).map(|j| 0.5 * (fore[j] - rear[j])));
                a.extend((0..INPUTS).map(|j| 0.5 * (fore[j] + rear[j]) - x[i][j]));
            }
            for (j, a) in a.iter_mut().enumerate() {
                *a = ((*a - mean[j]) / spread[j]).clamp(-3.8, 3.8);
            }
            let p: Col = layer(&a, "w0", "b0").into_iter().map(tanh).collect();
            let p: Col = layer(&p, "w1", "b1").into_iter().map(tanh).collect();
            let residual = layer(&p, "w2", "b2");
            (
                statistics(net, &x[i]),
                residual.try_into().expect("one value per control"),
            )
        })
        .collect()
}

/// Average the answer with that for the mirrored task.
fn estimate(x: &[[f64; INPUTS]], hz: f64, source: Source) -> Vec<Row> {
    let net = group("whole_body");
    let flipped: Vec<[f64; INPUTS]> = x
        .iter()
        .map(|x| std::array::from_fn(|k| x[k] * MIRROR_IN[k]))
        .collect();
    policy(net, x, hz)
        .into_iter()
        .zip(policy(net, &flipped, hz))
        .map(|((b, p), (r, q))| {
            let (r, q) = (mirror(r), mirror(q));
            std::array::from_fn(|k| {
                let middle = 0.5 * (b[k] + r[k]);
                if source == Source::Trained {
                    (middle + 0.5 * SCALE[k] * (p[k] + q[k])).clamp(LOWEST[k], HIGHEST[k])
                } else {
                    middle
                }
            })
        })
        .collect()
}

/// `wrists` are the intended ones, left first.
pub(in crate::stride) fn body_response(
    wrists: &[Vec<Vec3>; 2],
    feet: &[Anchor; 2],
    h: &[f64],
    hz: f64,
    source: Source,
) -> Support {
    const TRUNK: f64 = 0.36342084591382395;
    let n = h.len();
    if source == Source::Kinematic {
        return Support::none(n);
    }
    let [l, r] = [&feet[0].ank, &feet[1].ank];
    let middle: Vec<Vec3> = (0..n).map(|i| scale(add(l[i], r[i]), 0.5)).collect();
    let foot = smooth3(&middle, 0.139 * hz);
    let low: Col = (0..n).map(|i| l[i][1].min(r[i][1])).collect();
    let level = smooth(&low, 0.065 * hz);
    let leg = length(bone(70)) + length(bone(71));
    let arm = length(bone(8)) + length(bone(9));
    let speed = [0, 1, 2].map(|k| gradient_step(&component(&foot, k), 1.));
    let [left, right] = wrists;
    let inputs: Vec<[f64; INPUTS]> = (0..n)
        .map(|i| {
            let to = ry(-h[i]);
            let center = scale(add(left[i], right[i]), 0.5);
            let mut mid = mv(&to, sub(center, foot[i]));
            mid[1] = 0.5 * (left[i][1] + right[i][1]) - level[i] - leg - TRUNK;
            let v = scale(mv(&to, [speed[0][i], speed[1][i], speed[2][i]]), hz);
            let a = mv(&to, sub(r[i], l[i]));
            let wide = mv(&to, sub(right[i], left[i]));
            [
                mid[0] / arm,
                mid[1] / arm,
                mid[2] / arm,
                wide[0] / arm,
                wide[1] / arm,
                wide[2] / arm,
                a[0] / leg,
                a[2] / leg,
                v[0] / leg,
                v[2] / leg,
            ]
        })
        .collect();
    let columns: [Col; INPUTS] =
        std::array::from_fn(|k| smooth(&inputs.iter().map(|x| x[k]).collect::<Col>(), 0.04 * hz));
    let inputs: Vec<[f64; INPUTS]> = (0..n)
        .map(|i| std::array::from_fn(|k| columns[k][i]))
        .collect();
    let y = estimate(&inputs, hz, source);
    let track = |k: usize| -> Col {
        let y: Col = y.iter().map(|y| y[k]).collect();
        let near = smooth(&shift(&y, 0.042 * hz), 0.068 * hz);
        let far = smooth(&shift(&y, 0.069 * hz), 0.137 * hz);
        near.iter()
            .zip(far)
            .map(|(a, b)| a * 0.73 + b * 0.27)
            .collect()
    };
    Support {
        shift: track(0),
        lower: track(1),
        advance: track(2),
        lean: track(3),
        side: track(4),
        twist: track(5),
        slope: track(6),
        pelvis: track(7),
        roll: track(8),
    }
}
