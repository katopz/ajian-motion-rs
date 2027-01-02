//! Two planted feet, and the one exchange of both during a return stroke.
use super::clock::Clock;
use crate::linalg::{mv, Mat3, Vec3};
use crate::stride::{action::Anchor, skill_gaze::wrap, skill_low::rocker, state::Col, vectors::*};

pub(in crate::stride) struct Plan<'a> {
    /// 1 if the left foot is in front.
    pub sign: f64,
    pub width: f64,
    pub stagger: f64,
    /// How much the rear heel comes up.
    pub heel: &'a [f64],
    /// The stroke before which the feet move.
    pub step: usize,
    /// Seconds of the half strokes around that move, if not the clock's own.
    pub around: Option<[f64; 2]>,
    /// Radians and metres of that move.
    pub turn: f64,
    pub distance: f64,
    pub outward: f64,
}

/// When each foot is in the air, the left one first, and the cues of it.
pub(in crate::stride) struct Exchange {
    pub flights: [(f64, f64); 2],
    pub at: [f64; 3],
}

pub(in crate::stride) struct Stance {
    pub h: Col,
    pub axes: Vec<Mat3>,
    pub moved: Vec<Vec3>,
    pub hop: Col,
    pub feet: [Anchor; 2],
    pub exchange: Option<Exchange>,
}

pub(in crate::stride) fn plant(clock: &Clock, t: &[f64], p: &Plan) -> Stance {
    let n = t.len();
    let moves = p.step > 0 && p.step < clock.n && p.turn.abs() / RAD + p.distance.abs() > 0.005;
    let exchange = moves.then(|| {
        let j = p.step * 2;
        let [before, after] = p.around.unwrap_or([clock.period[j - 1], clock.period[j]]);
        let begin = clock.at[j] - 0.51 * before;
        let end = clock.at[j] + 0.658 * after;
        let mid = mix(begin, end, 0.461);
        let (first, second) = ((begin, mid), (mid + (end - begin) * 0.063, end));
        Exchange {
            flights: if p.sign > 0. {
                [first, second]
            } else {
                [second, first]
            },
            at: [begin, mid, end],
        }
    });
    let travel = [
        p.distance * (0.5 * p.turn).sin() + p.turn.sin() * 0.138,
        0.,
        p.distance * (0.5 * p.turn).cos() - 0.011 * p.turn.abs(),
    ];
    let (h, moved): (Col, Vec<Vec3>) = match &exchange {
        Some(e) => {
            let [begin, _, end] = e.at;
            t.iter()
                .map(|&t| {
                    (
                        p.turn * smoother(t, begin - 0.177, end + 0.096),
                        scale(travel, smoother(t, begin - 0.144, end + 0.094)),
                    )
                })
                .unzip()
        }
        None => (vec![0.; n], vec![[0.; 3]; n]),
    };
    let mut hop = vec![0f64; n];
    let feet = [0, 1].map(|k| {
        let s = [-1., 1.][k];
        let front = s == -p.sign;
        let loc = [
            s * p.width * 0.5,
            0.,
            p.stagger * 0.5 * if front { 1. } else { -1. },
        ];
        let outward = s * if front { 0.076 } else { p.outward };
        let goal = add(travel, mv(&ry(p.turn), loc));
        let mut foot = Anchor::default();
        for i in 0..n {
            let mut base = if front { 0.022 * p.heel[i] } else { p.heel[i] };
            let (mut go, mut flight, mut at) = (0., 0., loc);
            if let Some(e) = &exchange {
                let (lo, hi) = e.flights[k];
                go = smoother(t[i], lo, hi);
                flight = 4. * go * (1. - go);
                hop[i] = hop[i].max(flight);
                let aside = [
                    s * 0.018 * flight,
                    0.,
                    if front { 0.037 } else { -0.016 } * flight,
                ];
                at = add(mix3(loc, goal, go), mv(&ry(h[i]), aside));
                base *= 1. - ease(flight, 0., 0.297);
            }
            let yaw = outward + go * p.turn + 0.058 * s * flight;
            let pitch = base + 0.195 * flight * (0.58 - go);
            let toe = 0.174 * base + 0.126 * flight * (0.46 - go);
            let up = if front { 0.059 } else { 0.047 } * flight;
            let (y, z) = rocker(pitch, toe);
            foot.ank.push(add(at, mv(&ry(yaw), [0., y + up, z])));
            foot.yaw.push(yaw);
            foot.p.push(pitch);
            foot.toe.push(toe);
            foot.pole.push(0.083 * s + 0.642 * wrap(yaw - h[i]));
        }
        foot
    });
    Stance {
        axes: h.iter().copied().map(ry).collect(),
        h,
        moved,
        hop: smooth(&hop, 0.042 * clock.hz),
        feet,
        exchange,
    }
}

impl Stance {
    /// Load the other foot before one leaves the ground.
    pub fn bias(&self, t: &[f64], amount: f64) -> Vec<Vec3> {
        let Some(e) = &self.exchange else {
            return vec![[0.; 3]; t.len()];
        };
        t.iter()
            .enumerate()
            .map(|(i, t)| {
                let (mut x, mut z) = (0., 0.);
                for (k, (lo, hi)) in e.flights.iter().enumerate() {
                    let middle = 0.5 * (lo + hi) - 0.067;
                    let wide = ((hi - lo) * 0.497).max(0.126);
                    let g = (-((t - middle) / wide).powi(2)).exp();
                    x -= amount * g * [-1., 1.][k];
                    z -= g * if self.feet[k].ank[0][2] > 0. {
                        0.037
                    } else {
                        -0.037
                    };
                }
                mv(&self.axes[i], [x, 0., z])
            })
            .collect()
    }
}
