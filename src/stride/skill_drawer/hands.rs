//! The first hand controls the bar. The opposite hand intercepts the moving
//! fruit, then releases it into the bowl as the next stance settles.
use super::*;

pub(super) fn handle(drawer: &mut Drawer) {
    let a = &mut drawer.station;
    let p = &drawer.p;
    let s = drawer.s;
    let n = a.t.len();
    let [mut goal, mut axis, mut inward, mut pole]: [Vec<Vec3>; 4] =
        std::array::from_fn(|_| Vec::with_capacity(n));
    let [mut on, mut grasp]: [Col; 2] = std::array::from_fn(|_| Vec::with_capacity(n));
    for (i, &t) in a.t.iter().enumerate() {
        let c = (t - a.c) * p.urgency;
        let q = (t - drawer.grab) * p.urgency;
        let start = smoother(c, -0.627, -0.078);
        let exit = smoother(q, -0.069, 0.528);
        let active = smoother(c, -0.694, -0.051) * (1. - smoother(q, 0.086, 0.69));
        let grip = smoother(c, -0.108, 0.068) * (1. - smoother(q, -0.13, 0.172));
        let root = a.root[i];
        let local = |x| add(root, mv(&a.axes[i], x));
        let before = local([
            s * (0.183 + 0.058 * start),
            0.835 - root[1],
            0.156 + 0.099 * start,
        ]);
        let extra = 0.071 * pulse(c + 0.212, 0.15) * (1. - smoother(c, -0.216, -0.007));
        let mut desired = mix3(before, drawer.handle[i], start);
        desired[1] += extra;
        let post = local([
            s * (0.217 + 0.063 * exit),
            0.842 + 0.103 * (p.height - 0.817) - root[1],
            0.163 - 0.056 * exit,
        ]);
        let part = pulse(q - 0.228, 0.18) * smoother(q, -0.042, 0.153);
        goal.push(add(
            mix3(desired, post, exit),
            scale([s * 0.028, 0.061, -0.039], part),
        ));
        let hold = 1. - smoother(q, -0.047, 0.299);
        let facing = ry(a.h[i] * (1. - hold));
        axis.push(scale(mv(&facing, EX), -s));
        inward.push(mv(&facing, unit([-s * 0.158, -1., 0.227 + 0.061 * grip])));
        let release = smoother(q, -0.131, 0.275);
        pole.push(mv(
            &a.axes[i],
            [
                s * (0.273 + 0.146 * grip),
                -0.81 + 0.43 * release,
                -0.72 - 0.41 * release,
            ],
        ));
        on.push(active);
        grasp.push(grip);
    }
    bar_pose(
        s,
        &a.root,
        &mut a.r,
        &goal,
        &axis,
        &inward,
        &pole,
        &on,
        &grasp,
        (a.c * a.hz).round_ties_even() as usize,
        a.hz,
        0.211,
        0.032,
    );
}

pub(super) fn transfer(drawer: &mut Drawer, low: bool) -> (Vec<Vec3>, Vec<Mat3>) {
    let a = &mut drawer.station;
    let p = &drawer.p;
    let s = -drawer.s;
    let n = a.t.len();
    let [mut goal, mut pole, mut direct]: [Vec<Vec3>; 3] =
        std::array::from_fn(|_| Vec::with_capacity(n));
    let [mut roll, mut on, mut close]: [Col; 3] = std::array::from_fn(|_| Vec::with_capacity(n));
    let height: Col = a.root.iter().map(|x| x[1]).collect();
    let lead = gradient(&height, &a.t);
    let toward = f64::from(s * p.turn < 0.) * (1. - ease(p.turn.abs(), 77., 90.));
    let level = 1. - smoother(p.height, 0.486, 0.716);
    let bowl = ry(a.target_angle);
    for (i, &t) in a.t.iter().enumerate() {
        let u = (t - a.c) * p.urgency;
        let q = (t - drawer.grab) * p.urgency;
        let v = (t - drawer.put) * p.urgency;
        let root = a.root[i];
        let axes = &a.axes[i];
        let phase = drawer.progress[i];
        let base = add(
            root,
            mv(
                axes,
                [
                    s * (0.194 + 0.042 * smoother(u, -0.55, 0.)),
                    0.824 - root[1],
                    0.075,
                ],
            ),
        );
        let ahead = smoother(u, -0.479, 0.199);
        let into = smoother(q, -0.337, -0.014);
        let approach = add(
            drawer.tray[i],
            [s * 0.139, 0.163 - 0.041 * phase, -0.107 + 0.147 * phase],
        );
        let mut start = mix3(base, approach, ahead);
        if low {
            let origin = add(root, joint_offset(&a.r[i], wrist(s) - 2));
            let early = smoother(u, -0.475, 0.257);
            let rest = add(
                origin,
                mv(
                    axes,
                    [s * (0.079 + 0.022 * early), -0.304, 0.072 + 0.033 * early],
                ),
            );
            let control = mix3(rest, approach, smoother(u, -0.394, 0.22));
            start = mix3(start, control, level);
        }
        let mut hand = mix3(start, drawer.fruit, into);
        hand = add(
            hand,
            scale(
                [
                    s * 0.016 * pulse(q + 0.224, 0.127),
                    0.066 * pulse(q + 0.216, 0.132),
                    0.,
                ],
                1. - smoother(q, -0.174, 0.),
            ),
        );
        let mut carry = add(
            root,
            mv(
                axes,
                [
                    s * (0.204 + 0.019 * (t * 4.3 + p.seed).sin()),
                    0.116
                        + 0.013 * limit(lead[i], -0.948, 0.826, 0.015)
                        + 0.016 * (4.17 * t + 0.66).sin(),
                    0.281 + 0.032 * (4.65 * t).cos(),
                ],
            ),
        );
        let around = toward * window(q, 0.023, 0.583, 1.336, 1.982);
        let near = around * (0.57 + 0.43 * ease(p.height, 0.691, 0.863));
        carry = add(
            carry,
            mv(axes, [-s * 0.091 * around, 0.069 * near, -0.047 * around]),
        );
        let take = smoother(q, 0.025, 0.494);
        let mut point = add(
            mix3(hand, carry, take),
            scale(
                [s * 0.033, 0.116, -0.037],
                pulse(q - 0.233, 0.12) * smoother(q, 0., 0.157),
            ),
        );
        let handoff = smoother(v, -0.697, -0.031);
        point = mix3(point, drawer.target, handoff);
        point = add(
            point,
            scale(
                mv(&bowl, [s * 0.021, 0.097, -0.024]),
                pulse(v + 0.241, 0.148) * (1. - smoother(v, -0.217, 0.046)),
            ),
        );
        let ret = smoother(v, 0.055, 0.741);
        let end = add(
            root,
            mv(
                axes,
                [s * (0.208 + 0.041 * ret), -0.046, 0.154 - 0.08 * ret],
            ),
        );
        point = mix3(point, end, ret);
        point = add(
            point,
            scale(
                mv(&bowl, [s * 0.028, 0.118, -0.015]),
                pulse(v - 0.271, 0.148) * smoother(v, -0.021, 0.218),
            ),
        );
        goal.push(point);
        let active = smoother(u, -0.586, 0.003) * (1. - smoother(v, 0.257, 0.842));
        on.push(active);
        close.push(smoother(q, -0.094, 0.096) * (1. - smoother(v, -0.055, 0.137)));
        roll.push(0.18 + 1.007 * take * (1. - handoff) + 0.19 * (1. - ahead + ret));
        direct.push(mv(
            axes,
            unit([-s * (0.131 + 0.284 * take * (1. - handoff)), -0., 1.]),
        ));
        pole.push(mv(
            axes,
            [
                s * (0.324 + 0.113 * (1. - take + handoff)),
                -0.819,
                -0.689 - 0.19 * active,
            ],
        ));
    }
    let grab = (drawer.grab * a.hz).round_ties_even() as usize;
    let put = (drawer.put * a.hz).round_ties_even() as usize;
    let (point, hand) = overhand(
        s, &a.root, &mut a.r, &goal, &pole, &direct, &roll, &on, &close, grab, a.hz, p.radius,
        0.027,
    );
    let offset = sub(drawer.fruit, drawer.tray[n - 1]);
    let bind = tr(&hand[grab]);
    let mut center = Vec::with_capacity(n);
    let mut turn = Vec::with_capacity(n);
    let mut capture = Vec::with_capacity(n);
    let mut release = Vec::with_capacity(n);
    for (i, &t) in a.t.iter().enumerate() {
        let q = (t - drawer.grab) * p.urgency;
        let v = (t - drawer.put) * p.urgency;
        let start = add(drawer.tray[i], offset);
        let carried = mix3(start, point[i], smoother(q, -0.036, 0.053));
        center.push(mix3(carried, drawer.target, smoother(v, -0.041, 0.062)));
        turn.push(mul_mat(&hand[i], &bind));
        capture.push(smoother(q, -0.039, 0.126));
        release.push(smoother(v, -0.052, 0.122));
    }
    let mut still = vec![IDENTITY; n];
    let rotation = combine_rot(&still, &turn, &capture);
    still.fill(rotation[put]);
    (center, combine_rot(&rotation, &still, &release))
}
