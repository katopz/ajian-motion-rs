//! Footprints placed from the entering and leaving velocities, and the pelvis
//! height both legs can share.
use super::{
    super::{
        balance::joint_solve,
        feet::{knee_at, rocker},
        skill_landing::intervals,
        state::{Col, Foot, State},
        vectors::*,
    },
    bell, Cut, Redirect, Stamp, Step,
};
use crate::linalg::{mv, tr, Mat3, Vec3};
use std::f64::consts::PI;

/// The direction of the change of momentum. It stays defined at a reversal.
pub(super) fn push(q: &Redirect, d: &Cut) -> Vec3 {
    unit(sub([0., 0., q.speed], mv(&ry(d.curve), [0., 0., q.exit])))
}

/// The ankle above a sole that touches the floor at `(h, z)` of its rocker.
fn ankle(yaw: f64, h: f64, z: f64) -> Vec3 {
    [z * yaw.sin(), h, z * yaw.cos()]
}

/// Sole points, and the ankle offsets that were taken off.
pub(super) fn soles(a: &State, f: &Foot) -> (Vec<Vec3>, Vec<Vec3>) {
    (0..a.n())
        .map(|i| {
            let (h, z) = rocker(&a.p, f.p[i], f.toe[i]);
            let offset = ankle(f.yaw[i], h, z);
            (sub(f.ank[i], offset), offset)
        })
        .unzip()
}

fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(PI2) - PI
}

/// Lean the support against the force and fold the flying leg.
pub(in crate::stride) fn support(
    a: &State,
    q: &Redirect,
    d: &Cut,
    s: f64,
    mut f: Foot,
    amplitude: f64,
) -> Step {
    let mark = a.col(|i| a.phi[i] - f.phase[i] + 0.19);
    let hit = a.at(&d.u, &mark);
    let facing = a.at(&a.h, &mark);
    let push = push(q, d);
    let reach = (0.071 + 0.161 * d.fast + 0.076 * d.sharp)
        * q.drive
        * (0.653 + 0.372 * d.steer)
        * amplitude
        * if s == d.land { 1. } else { 0.84 };
    let (mut anchor, _) = soles(a, &f);
    let mut release = Col::with_capacity(a.n());
    for i in 0..a.n() {
        let (local, h) = (f.phase[i], a.h[i]);
        let (active, body) = (d.active[i], d.body[i]);
        let peel = smoother(local, -0.224, 0.026) * (1. - smoother(local, 0.315, 0.684));
        let target = reach * bell(hit[i], -0.062, 0.276 + 0.049 * d.sharp);
        let outward = (0.046 + 0.047 * d.sharp) * d.load * bell(hit[i], -0.107, 0.302);
        let alter = add(
            scale(push, target),
            turned(&ry(facing[i]), s * outward, 0., 0.),
        );
        // The flying leg folds under the pelvis prior to changing sides.
        let compression = (0.236 + 0.428 * d.sharp) * body;
        let behind = mv(&tr(&a.r[i]), sub(anchor[i], a.root[i]))[2];
        let recover = (1. - smoother(f.lock[i], 0., 0.937)) * body;
        let press = (1. - peel) * compression;
        // Yaw is constant through the flat plant and follows the pelvis on release.
        let twist = facing[i] - h;
        let still = smoother(local, -0.185, 0.046) * (1. - smoother(local, 0.297, 0.65));
        let lock = mix(f.lock[i], still, active * 0.843);
        let splay = limit(f.yaw[i] - h - f.lock[i] * twist, -0.17, 0.171, 0.011);
        let splay = mix(splay, s * 0.085, lock);
        f.yaw[i] = mix(f.yaw[i], h + splay + lock * twist, active);
        f.pole[i] += body * (0.696 * (f.yaw[i] - h) - 0.42 * f.pole[i] + 0.101 * s);
        // Arc away from the support shin while the leg flies through.
        let arc = s * recover * (0.075 + 0.043 * d.sharp) * ease(f.lift[i], 0.009, 0.094);
        let fold = turned(&a.r[i], arc, 0., -0.41 * behind * press);
        anchor[i] = add(anchor[i], add(scale(alter, peel), fold));
        f.anchor[i] = add(f.anchor[i], alter);
        f.lift[i] *= 1. - compression;
        f.lift[i] += 0.023 * recover * ease(f.lift[i], 0.006, 0.072);
        f.p[i] *= 1. - 0.203 * body;
        f.toe[i] *= 1. - 0.246 * body;
        let (high, z) = rocker(&a.p, f.p[i], f.toe[i]);
        anchor[i][1] = mix(anchor[i][1], f.lift[i], active);
        f.ank[i] = add(anchor[i], ankle(f.yaw[i], high, z));
        release.push(recover);
    }
    f.explicit = Some(d.active.iter().map(|x| 0.672 * x).collect());
    Step {
        s,
        foot: f,
        time: hit,
        release,
        stamps: vec![],
    }
}

fn median(mut x: Col) -> f64 {
    x.sort_unstable_by(f64::total_cmp);
    0.5 * (x[(x.len() - 1) / 2] + x[x.len() / 2])
}

/// Choose each footprint once per support, within reach of the moving hip.
fn stamps(a: &State, q: &Redirect, d: &Cut, f: &Step, points: &[Vec3]) -> Vec<Stamp> {
    let n = a.p.hz;
    let push = push(q, d);
    let held: Vec<bool> = f.foot.lock.iter().map(|&v| v > 0.705).collect();
    intervals(&held)
        .map(|(i, end)| (i, end - 1))
        .filter(|(i, j)| (j - i) as f64 > 0.038 * n)
        .map(|(i, j)| {
            let mid = (i + j) / 2;
            let x = f.time[mid];
            let centre = |c: usize| median(points[i..=j].iter().map(|p| p[c]).collect());
            let mut spot = [centre(0), 0., centre(2)];
            let power = 1. - smoother(x.abs(), 0.315, 0.811);
            // A longer pressure arm is needed only when reversing direction.
            let main = f.s == d.land;
            let extra = (0.039 + 0.117 * d.sharp)
                * d.fast
                * bell(x, -0.057, 0.339)
                * if main { 0.718 } else { 1. };
            let lateral = (0.033 + 0.057 * d.sharp)
                * d.fast
                * bell(x, -0.067, 0.353)
                * if main { 0.317 } else { 1. };
            let shift = add(
                scale(push, extra),
                turned(&ry(a.h[mid]), lateral * f.s, 0., 0.),
            );
            spot = add(spot, scale(shift, power));
            if power > 0. {
                let (mut worst, mut at) = (f64::NEG_INFINITY, [0.; 3]);
                for k in i..=j {
                    let hip = add(a.path[k], turned(&a.r[k], f.s * 0.071, 0., 0.));
                    let off = sub(spot, hip);
                    let height = 0.843 - 0.041 * d.fast - d.dip[k];
                    let cap = ((leg() * 0.963).powi(2) - (height - 0.101).powi(2)).max(0.046);
                    let miss = off[0].hypot(off[2]) - cap.sqrt();
                    if miss > worst {
                        (worst, at) = (miss, off);
                    }
                }
                if worst > 0. {
                    spot = sub(spot, scale(unit(at), (worst * 0.881 * power).min(0.178)));
                }
            }
            Stamp {
                i,
                j,
                mid,
                at: x,
                spot,
                yaw: median(f.foot.yaw[i..=j].to_vec()),
                power,
            }
        })
        .collect()
}

/// Hold one footprint per support and fly directly between them.
pub(in crate::stride) fn arc(a: &State, q: &Redirect, d: &Cut, f: &mut Step) {
    let (initial, _) = soles(a, &f.foot);
    f.stamps = stamps(a, q, d, f, &initial);
    let foot = &mut f.foot;
    let mut target = foot.yaw.clone();
    let mut moved = initial.clone();
    let mut lift = foot.lift.clone();
    for stamp in &f.stamps {
        moved[stamp.i..=stamp.j].fill(stamp.spot);
        target[stamp.i..=stamp.j].fill(stamp.yaw);
        lift[stamp.i..=stamp.j].fill(0.);
    }
    for pair in f.stamps.windows(2) {
        let (from, to) = (&pair[0], &pair[1]);
        let (i, j) = (from.j, to.i);
        if from.power.max(to.power) < 0.0001 || j <= i + 1 {
            continue;
        }
        let small = (1. - smoother(((from.at + to.at) * 0.5).abs(), 0.104, 0.376)) * d.sharp;
        let delta = sub(to.spot, from.spot);
        let height = (0.055 + 0.066 * d.fast + 0.054 * ease(length(delta), 0.47, 1.35))
            * (1. - 0.354 * small);
        let bias = -0.083 - 0.076 * d.fast + 0.129 * small;
        for k in i..=j {
            let x = (k - i) as f64 / (j - i) as f64;
            let arch = (PI * x).sin().powi(2);
            let alpha = mix(ease(x, 0., 1.), smoother(x, 0., 1.), 0.381 + 0.244 * small);
            let across = f.s * (0.048 + 0.055 * small + 0.025 * d.fast) * arch;
            let straight = add(from.spot, scale(delta, alpha));
            let curved = add(straight, turned(&a.r[k], across, 0., 0.));
            // Preserve a little of the free-leg arc from the running model.
            let mut point = mix3(curved, initial[k], (0.31 - 0.236 * small) * arch);
            target[k] = from.yaw + (to.yaw - from.yaw) * smoother(x, 0.043, 0.932);
            let shifted = (x - bias * 4. * x * (1. - x)).clamp(0., 1.);
            let pulse = (PI * shifted).sin().powi(2);
            lift[k] = mix(arch * initial[k][1], pulse * height, 0.596);
            point[1] = lift[k];
            moved[k] = point;
        }
    }
    let explicit = foot.explicit.as_mut().expect("set by the support");
    for i in 0..a.n() {
        let w = smoother(d.u[i], -0.783, -0.407)
            * (1. - smoother(d.u[i], 0.366, 0.724))
            * (0.827 + 0.156 * d.sharp);
        let spin = wrap(target[i] - foot.yaw[i]) * w;
        foot.pole[i] += 0.643 * spin * d.body[i];
        foot.yaw[i] += spin;
        foot.lift[i] = mix(foot.lift[i], lift[i], w);
        let (h, z) = rocker(&a.p, foot.p[i], foot.toe[i]);
        foot.ank[i] = add(mix3(initial[i], moved[i], w), ankle(foot.yaw[i], h, z));
        explicit[i] = explicit[i].max(0.825 * w);
    }
}

/// Move the free foot around its neighbour where both would share a space.
pub(super) fn clear_swing(a: &State, d: &Cut, feet: &mut [Step; 2]) {
    for _ in 0..2 {
        let need = a.col(|i| {
            let delta = mv(&tr(&a.r[i]), sub(feet[1].foot.ank[i], feet[0].foot.ank[i]));
            let far = (delta[2] / 0.207).powi(4) + (delta[1] / 0.319).powi(4);
            let risk = (-far.min(35.)).exp();
            let gap = (0.121 + 0.016 * d.body[i]) * risk - delta[0];
            0.009 * softplus(gap / 0.009) * d.active[i] * risk
        });
        if need[a.window.clone()].iter().all(|&v| v < 0.002) {
            return;
        }
        let free = [0, 1].map(|k: usize| -> Col {
            let f: &Step = &feet[k];
            f.release.iter().map(|x| x.powf(1.2)).collect()
        });
        for (f, own) in feet.iter_mut().zip(&free) {
            let share =
                a.col(|i| (need[i] * own[i] / (free[0][i] + free[1][i]).max(0.12)).min(0.118));
            for (i, x) in smooth(&share, 0.042 * a.p.hz).into_iter().enumerate() {
                let x = f.s * x * (1. - f.foot.lock[i]);
                f.foot.ank[i] = add(f.foot.ank[i], turned(&a.r[i], x, 0., 0.));
            }
        }
    }
}

/// Lower the pelvis by `dip` before the plant, within both knee lengths.
/// `top` is the highest pelvis both legs reach.
pub(in crate::stride) fn suit(
    a: &mut State,
    d: &Cut,
    dip: &[f64],
    feet: &mut [Foot; 2],
    hip: &[Mat3],
    top: &[f64],
) {
    let n = a.p.hz;
    let before = std::mem::take(&mut a.desired);
    let calm = smooth(&before, n * 0.128);
    let goal = a.col(|i| {
        let target = 0.841 - 0.037 * d.fast - dip[i] + 0.356 * (before[i] - calm[i]);
        mix(before[i], target, d.active[i])
    });
    let excess = a.col(|i| 0.006 * softplus((goal[i] - top[i] + 0.009) / 0.006));
    let wide = smooth(&excess, n * 0.073);
    let reached = a.col(|i| goal[i] - wide[i].max(excess[i] * 0.856) * d.active[i]);
    let reached = smooth(&reached, n * 0.019);
    a.desired = a.col(|i| mix(before[i], reached[i], d.active[i]));
    for (j, f) in [69, 83].into_iter().zip(feet.iter_mut()) {
        let knee = knee_at(a, f, hip, j, &a.desired, [-0.911, 0.986]);
        let safe = smooth(&knee, n * 0.034);
        for i in 0..a.n() {
            let bend = 0.397 * knee[i] + 0.603 * safe[i];
            f.bend[i] = mix(f.bend[i], bend, d.active[i] * 0.989);
        }
    }
    joint_solve(a, feet, hip);
}
