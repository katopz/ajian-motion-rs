//! Hands on the thighs, on the edge of the seat, or hanging free. They reach
//! the seated target from a moving upper arm and settle a little apart.
use super::{clearance::allow_knee, *};
use crate::{
    linalg::cross,
    stride::{
        action::arm_vectors, pose::ray, reach::joint_offset, skill_force::push_pose,
        skill_grip::wrist,
    },
};

/// One hand's contact with its support.
struct Contact {
    goal: Vec<Vec3>,
    normal: Vec<Vec3>,
    forward: Vec<Vec3>,
    guide: Vec<Vec3>,
    steady: Col,
}

pub(super) fn solve(a: &mut Sit) {
    for s in [-1., 1.] {
        let lag = (0.084 * s * a.s + 0.019 * (a.p.seed as f64).sin()) * a.p.life;
        swing(a, s, lag);
        let edge = match a.p.hands {
            Hands::Loose => {
                allow_knee(&mut a.st.r, &a.st.root, s, &a.st.h, &a.act, a.st.hz);
                continue;
            }
            Hands::Edge => true,
            Hands::One => s < 0.,
            Hands::Thighs => false,
        };
        let contact = if edge {
            on_edge(a, s, lag)
        } else {
            on_thigh(a, s, lag)
        };
        let hold: Col = contact.steady.iter().map(|w| w * 0.137).collect();
        let mid = ((a.sit + a.rise) * 0.5 * a.st.hz).round_ties_even() as usize;
        push_pose(
            s,
            &a.st.root,
            &mut a.st.r,
            &contact.goal,
            &contact.normal,
            &contact.forward,
            &contact.guide,
            &contact.steady,
            &hold,
            mid,
            a.st.hz,
            0.293,
            0.041,
            [0.367, 0.408, 0.231],
        );
        if edge {
            let attention = a.col(|i| {
                a.act[i]
                    * match &a.opening {
                        Some(o) => 0.25 + 0.75 * smoother(o.sec[i], -1.38, -0.953),
                        None => 0.44,
                    }
            });
            allow_knee(&mut a.st.r, &a.st.root, s, &a.st.h, &attention, a.st.hz);
        }
    }
}

/// The free swing of the arm, before any contact.
fn swing(a: &mut Sit, s: f64, lag: f64) {
    let seed = a.p.seed as f64;
    let n = a.st.t.len();
    let off_thigh = match a.p.hands {
        Hands::Edge | Hands::Loose => true,
        Hands::One => s < 0.,
        Hands::Thighs => false,
    };
    let inward = if a.p.hands == Hands::Loose {
        0.023
    } else {
        0.204
    };
    let (mut high, mut fore) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let (mut flex, mut twist, mut curl) = (
        Col::with_capacity(n),
        Col::with_capacity(n),
        Col::with_capacity(n),
    );
    for i in 0..n {
        let (t, u, v) = (a.st.t[i], a.u[i], a.v[i]);
        let up = a.energy[i].clamp(0., 1.);
        let low = smoother(u, -1.19 + lag, 0.654 + lag);
        let lap = low * (1. - smoother(v, -0.641 - lag, 1.017 - lag));
        let drive = (1. + s * 0.22) * (-((u + 0.169 - lag) / 0.632).powi(2)).exp();
        let recover = (-((v + 0.093 + lag) / 0.57).powi(2)).exp();
        let elbow = limit(a.signal(i, "elbow", 1.024), 0.29, 1.742, 0.118);
        let upper = limit(a.signal(i, "upper", 0.211), -0.517, 0.939, 0.07);
        let mut shoulder =
            0.143 * drive - 0.129 * recover - 0.051 + 0.149 * upper + 0.048 * s + a.breath[i];
        let mut bend = 0.193 + 0.369 * elbow + 0.077 * up + 0.394 * lap;
        if let (Some(o), true) = (&a.opening, off_thigh) {
            // Unload the palm and take it above the rising thigh, rather than
            // around a leg that is already open.
            let start = if s * o.delta > 0. { -1.29 } else { -1.016 };
            let ready =
                smoother(o.sec[i], start, start + 0.619) * (1. - smoother(o.sec[i], -0.262, 0.298));
            shoulder += ready * (0.379 + 0.091 * up);
            bend += ready * 0.494;
        }
        high.push(ray(
            shoulder,
            s * (0.224 + 0.157 * up + 0.069 * lap + 0.025 * (t * 3.13 + seed).sin()),
        ));
        fore.push(ray(
            shoulder + bend,
            s * (0.062 - inward * lap - 0.097 * up),
        ));
        flex.push(0.065 * lap);
        twist.push(0.213 * lap);
        curl.push(0.207 - 0.047 * up);
    }
    let mut free = a.st.r.clone();
    arm_vectors(
        &mut free, s, &a.st.h, &high, &fore, &flex, &twist, &curl, CLAVICLE, CLAVICLE,
    );
    let weight: Col = a.act.iter().map(|w| 0.91 * w).collect();
    for j in wrist(s) - 2..wrist(s) + 16 {
        let track = combine_rot(&joint(&a.st.r, j), &joint(&free, j), &weight);
        for (row, rot) in a.st.r.iter_mut().zip(track) {
            row[j] = rot;
        }
    }
}

/// Unmoved; only the arm below it is taken from the free swing.
const CLAVICLE: &[f64] = &[0.];

fn on_edge(a: &Sit, s: f64, lag: f64) -> Contact {
    let h = a.p.height;
    let pos = add(
        a.chair,
        [
            s * 0.221,
            h - 0.005,
            (field::seat_front(h) - 0.044).min(0.099),
        ],
    );
    let n = a.st.t.len();
    let mut c = Contact::new(n);
    for i in 0..n {
        let (u, v) = (a.u[i], a.v[i]);
        let up = a.energy[i].clamp(0., 1.);
        let low = smoother(u, -1.19 + lag, 0.654 + lag);
        let lap = low * (1. - smoother(v, -0.641 - lag, 1.017 - lag));
        let drive = (1. + s * 0.22) * (-((u + 0.169 - lag) / 0.632).powi(2)).exp();
        // Pressure is applied first. Fingers follow the edge until the weight
        // is back over the feet.
        let mut steady =
            smoother(u, -0.897 + lag, 0.246 + lag) * (1. - smoother(v, -0.524 - lag, 0.429 - lag));
        let mut follow = smoother(u, -0.462, 0.42) * (1. - smoother(v, -0.573, 0.056));
        if let Some(o) = &a.opening {
            let end = if s * o.delta > 0. { -0.526 } else { -0.297 };
            steady *= 1. - smoother(o.sec[i], end - 0.742, end);
            follow *= 1. - smoother(o.sec[i], end - 0.658, end - 0.046);
        }
        let axes = &a.st.axes[i];
        let loose = add(
            a.st.root[i],
            turned(
                axes,
                s * (0.162 + 0.062 * up),
                -0.107 + 0.054 * lap,
                0.082 + 0.046 * drive,
            ),
        );
        let mut goal = mix3(loose, pos, follow);
        goal[1] += 0.027 * (1. - follow);
        c.goal.push(goal);
        c.normal.push([0., -1., 0.]);
        c.forward.push(unit([s * 0.37, 0., 1.]));
        c.guide
            .push(turned(axes, s * (0.419 + 0.151 * up), -0.44, -1.));
        c.steady.push(steady);
    }
    c
}

fn on_thigh(a: &Sit, s: f64, lag: f64) -> Contact {
    let n = a.st.t.len();
    let hip_joint = if s < 0. { 69 } else { 83 };
    let mut c = Contact::new(n);
    for i in 0..n {
        let (u, v) = (a.u[i], a.v[i]);
        let up = a.energy[i].clamp(0., 1.);
        let (root, row, axes) = (a.st.root[i], &a.st.r[i], &a.st.axes[i]);
        let hip = add(root, joint_offset(row, hip_joint));
        let knee = add(root, joint_offset(row, hip_joint + 1));
        let along = unit(sub(knee, hip));
        let mut steady =
            smoother(u, -0.815 + lag, 0.332 + lag) * (1. - smoother(v, -0.472 - lag, 0.622 - lag));
        let mut follow = smoother(u, -0.754 + lag, 0.244 + lag) * (1. - smoother(v, -0.479, 0.327));
        if let Some(o) = &a.opening {
            let end = if s * o.delta > 0. { 0.24 } else { 0.14 };
            steady *= 1. - smoother(o.sec[i], end - 0.662, end);
            follow *= 1. - smoother(o.sec[i], end - 0.603, end - 0.056);
        }
        let depth = limit(0.566 + 0.17 * up - 0.18 * a.pitch[i], 0.352, 0.751, 0.059);
        let normal = unit(cross(EX, along));
        let pos = add(
            sub(mix3(hip, knee, depth), scale(normal, 0.079 - 0.011 * depth)),
            [s * 0.021, 0.006, 0.],
        );
        let nominal = add(
            root,
            turned(
                axes,
                s * (0.157 + 0.067 * up),
                -0.042 + 0.077 * up,
                0.144 + 0.091 * up,
            ),
        );
        c.goal.push(mix3(nominal, pos, follow));
        c.normal
            .push(unit(mix3(scale(EY, -1.), normal, 0.711 * follow)));
        c.forward.push(unit(add(
            scale(turned(axes, -0.335 * s, 0., 1.), 0.791),
            scale(along, 0.209),
        )));
        c.guide
            .push(turned(axes, s * (0.497 + 0.139 * up), -0.429, -1.));
        c.steady.push(steady);
    }
    c
}

impl Contact {
    fn new(n: usize) -> Self {
        let rows = || Vec::with_capacity(n);
        Contact {
            goal: rows(),
            normal: rows(),
            forward: rows(),
            guide: rows(),
            steady: Col::with_capacity(n),
        }
    }
}
