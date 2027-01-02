//! What the trunk, the free toe and the arms do about the force of a turn.
//! The footprints of the support solve stay where they are.
use super::{
    super::{
        feet::{rocker, solve_legs},
        phase::peak,
        pose::Solved,
        signal::{gradient, interp},
        skill_cut::{Cut, Redirect},
        skill_recover::directed::derivative,
        state::{Col, Foot, State},
        vectors::*,
    },
    arc::Sweep,
};
use crate::linalg::{mul_mat, mv, tr, Mat3};

/// A solved turn, before its rows are packed.
pub(super) struct Posed {
    pub a: State,
    pub r: World,
    pub feet: [Foot; 2],
}

/// The turn as the load model sees it.
pub(super) struct Demand {
    pub arc: bool,
    /// Degrees, positive to the right.
    pub angle: f64,
    /// Seconds from the turning instant.
    pub u: Col,
    pub enter: f64,
    pub exit: f64,
    pub span: f64,
    pub speed: Col,
    pub acc: Col,
    pub activity: f64,
}

impl Demand {
    pub fn cut(a: &State, q: &Redirect, cut: &Cut) -> Self {
        let speed: Col = cut.flow.iter().map(|v| length(*v)).collect();
        Demand {
            arc: false,
            angle: q.degrees,
            u: cut.u.clone(),
            enter: q.speed,
            exit: q.exit,
            span: 0.326,
            acc: gradient(&smooth(&speed, a.p.hz * 0.061), &a.t),
            speed,
            activity: (0.477 + q.urgency * 0.46).clamp(0., 0.986),
        }
    }
}

struct Signal {
    arc: bool,
    side: f64,
    /// Size of the turn in degrees.
    angle: f64,
    u: Col,
    power: Col,
    roll: Col,
    press: Col,
    launch: Col,
    enter: Col,
}

impl Sweep {
    pub fn demand(&self, a: &State) -> Demand {
        let q = &self.path;
        Demand {
            arc: true,
            angle: q.turn,
            u: a.t.iter().map(|t| t - self.centre()).collect(),
            enter: q.enter,
            exit: q.exit,
            span: (0.244 * q.width).clamp(0.265, 0.718),
            speed: a.v.clone(),
            acc: gradient(&a.v, &a.t),
            activity: self.effort,
        }
    }
}

fn signal(a: &State, d: Demand) -> Signal {
    let span = d.span;
    let magnitude = ease(0.572 * d.enter + 0.428 * d.exit, 2.143, 4.41);
    let strength = ease(d.angle.abs(), 51., 146.) * 0.59 + 0.41;
    let turn = gradient(&a.h, &a.t);
    let force = smooth(&a.col(|i| turn[i].abs() * d.speed[i]), a.p.hz * 0.114);
    let power = magnitude * strength * d.activity;
    let taper = a.col(|i| 1. - smoother(d.u[i].abs(), span * 1.08, span * 2.78 + 0.19));
    let response = a.col(|i| (-0.5 * ((d.u[i] + 0.092) / (span * 0.89)).powi(2)).exp());
    let loaded = a.col(|i| ease(force[i].atan2(9.81), 0.144, 0.617));
    Signal {
        arc: d.arc,
        side: d.angle.signum(),
        angle: d.angle.abs(),
        power: a.col(|i| power * taper[i]),
        roll: a.col(|i| power * taper[i] * (0.84 * loaded[i] + 0.16 * response[i])),
        press: a.col(|i| power * (0.781 * response[i] + 0.219 * loaded[i]) * taper[i]),
        launch: a.col(|i| ease(d.acc[i], 0.32, 4.056)),
        enter: a.col(|i| smoother(d.u[i], -span * 0.86, span * 0.513)),
        u: d.u,
    }
}

/// Add the body reaction and return the clip.
pub(super) fn settle(mut m: Posed, demand: Demand) -> Vec<Col> {
    let signal = signal(&m.a, demand);
    let most = peak(&signal.power);
    if most >= 0.001 {
        press(&mut m, &signal);
        balance(&mut m, &signal);
    }
    if most >= 0.007 {
        roll_clear(&mut m);
        elbow_release(&mut m, &signal);
    }
    Solved::pack_rows(&m.a, &m.r)
}

fn press(m: &mut Posed, k: &Signal) {
    let Posed { a, r, feet } = m;
    let share = if k.arc { 0.126 } else { 0.033 };
    let height = a.col(|i| a.root[i][1]);
    let level = smooth(&height, a.p.hz * 0.091);
    for i in 0..a.n() {
        let w = k.press[i];
        // Most while the pressure is high, without an extra hop at the apex.
        let drop = share * w + 0.49 * w * (height[i] - level[i]);
        a.root[i][1] -= drop;
        let angle = k.side * if k.arc { k.roll[i] } else { 0.74 * w };
        let twist = k.side * (0.106 * w * (k.enter[i] - 0.67));
        let forward = k.power[i] * k.launch[i];
        let pitch = 0.147 * (0.45 * w + 0.65 * forward) * if k.arc { 1. } else { 0.62 };
        for (j, x, y, z) in [
            (1, 0.46, 0.28, 0.061),
            (2, 0.89, 0.62, 0.084),
            (3, 1., 1., 0.078),
            (4, 0.54, 0.82, 0.037),
            (5, 0.285, 0.44, 0.041),
            (6, 0.973, 1., 0.075),
            (32, 0.973, 1., 0.075),
        ] {
            r[i][j] = mul_mat(&r[i][j], &xyz(x * pitch, y * twist, -z * angle));
        }
        for (f, s) in feet.iter_mut().zip([-1., 1.]) {
            let free = 1. - smoother(f.lock[i], 0.08, 0.83);
            f.pole[i] += s * 0.068 * w;
            f.ank[i][1] -= (f.lift[i] * 0.36).max(0.).min((drop * 0.61).max(0.)) * free;
        }
    }
    solve_legs(a, feet, r);
}

/// A rotation given in the frame of heading `yaw`.
fn about(yaw: f64, x: f64, y: f64, z: f64) -> Mat3 {
    let q = ry(yaw);
    mul_mat(&mul_mat(&q, &xyz(x, y, z)), &tr(&q))
}

/// Turn a hand or forearm frame with everything that rides on it.
fn carry(row: &mut [Mat3; 87], joints: std::ops::Range<usize>, by: &Mat3) {
    for m in &mut row[joints] {
        *m = mul_mat(by, m);
    }
}

fn balance(m: &mut Posed, k: &Signal) {
    let Posed { a, r, .. } = m;
    let t = &a.t;
    let bell = |u: f64, c: f64, w: f64| (-0.5 * ((u - c) / w).powi(2)).exp();
    for (j, s) in [(7, -1.), (33, 1.)] {
        let side = s * k.side;
        let braking = a.col(|i| bell(k.u[i], -0.188, 0.182));
        let send = a.col(|i| bell(k.u[i], 0.142, 0.176));
        let out = a.col(|i| {
            let (drop, w) = (k.press[i], k.power[i]);
            (0.09 * drop + 0.114 * w * k.launch[i] - 0.078 * side * braking[i] * w) * s
        });
        let thrust = a.col(|i| {
            side * (0.215 * braking[i] - 0.287 * send[i]) * k.power[i] * 0.79 - 0.093 * k.press[i]
        });
        let mut tilt = smooth(&thrust, a.p.hz * 0.038);
        tilt.iter_mut().for_each(|x| *x = -*x);
        // The distal joints answer later than the shoulder.
        let far = a.shift(&tilt, -0.065);
        let late = a.shift(&far, -0.052);
        let wide = a.shift(&out, -0.082);
        for i in 0..t.len() {
            let (h, drop, w) = (a.h[i], k.press[i], k.power[i]);
            let row = &mut r[i];
            let lift = mv(&mul_mat(&tr(&ry(h)), &row[j]), bone(j + 1));
            let arm = -lift[2].atan2(-lift[1]);
            let extra = 0.062 * w * (arm * 0.57).clamp(-0.62, 0.62);
            let push = 0.109 * send[i] * w;
            carry(
                row,
                j..j + 1,
                &about(h, tilt[i] + extra, 0.026 * s * drop, out[i]),
            );
            let fore = 0.381 * tilt[i] + 0.562 * far[i] - push;
            carry(
                row,
                j + 1..j + 2,
                &about(h, fore, 0.044 * s * drop, 0.682 * out[i]),
            );
            let palm = 0.32 * tilt[i] + 0.693 * late[i] - push;
            carry(
                row,
                j + 2..j + 18,
                &about(h, palm, 0.094 * s * drop, 0.57 * wide[i]),
            );
        }
    }
}

/// Free-toe clearance on a curve.
fn roll_clear(m: &mut Posed) {
    let Posed { a, r, feet } = m;
    let hz = a.p.hz;
    let turn = gradient(&a.h, &a.t);
    for f in feet.iter_mut() {
        let mut floor = Col::with_capacity(a.n());
        let mut ground = Vec::with_capacity(a.n());
        for i in 0..a.n() {
            let (h, z) = rocker(&a.p, f.p[i], f.toe[i]);
            floor.push(f.ank[i][1] - h);
            ground.push(sub(f.ank[i], turned(&ry(f.yaw[i]), 0., h, z)));
        }
        let drift = derivative(&smooth3(&ground, 0.018 * hz), &a.t);
        let free = a.col(|i| 1. - smoother(f.lock[i], 0.64, 0.989));
        let near = a.col(|i| {
            let low = 0.046 - 0.01 * smoother(a.v[i], 2.692, 3.88);
            let risk = 0.006 * softplus((low - floor[i]) / 0.006);
            let activity = ease(length(drift[i]), 0.53, 1.862) * free[i];
            activity
                * ease(turn[i].abs(), 0.446, 1.427)
                * risk
                * smoother(f.phase[i], 0.172, 0.384)
                * (1. - smoother(f.phase[i], 0.498, 0.726))
        });
        for (i, x) in smooth(&near, 0.041 * hz).into_iter().enumerate() {
            f.ank[i][1] += (x * free[i] * (0.327 + 0.764 * a.runs[i])).min(0.030);
        }
    }
    solve_legs(a, feet, r);
}

/// The outward arm finishes braking before the inside arm opens.
fn elbow_release(m: &mut Posed, k: &Signal) {
    if k.arc {
        return;
    }
    let Posed { a, r, .. } = m;
    let strength = ease(k.angle, 67., 151.);
    for (j, s) in [(7, -1.), (33, 1.)] {
        let delay = 0.063 * s * k.side;
        let out = -k.side * s;
        let theta = a.col(|i| {
            let u = k.u[i];
            smoother(u, -0.354 + delay, -0.109 + delay)
                * (1. - smoother(u, 0.045 + delay, 0.252 + delay))
                * k.press[i]
                * strength
        });
        for i in 0..a.n() {
            let (h, x) = (a.h[i], theta[i]);
            let late = interp(k.u[i] - 0.054, &k.u, &theta);
            let upper = about(h, -x * (0.069 + 0.047 * out), 0., x * 0.037 * s * out);
            carry(&mut r[i], j..j + 1, &upper);
            let lower = about(
                h,
                late * (0.074 + 0.148 * out),
                -0.074 * s * x,
                late * 0.063 * s * out,
            );
            carry(&mut r[i], j + 1..j + 18, &lower);
        }
    }
}
