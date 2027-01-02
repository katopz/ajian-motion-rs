//! Open the knees as the last approach swing passes the other leg, before the
//! body turns side-on. Each leg rotates about its own hip to ankle line, so the
//! planted feet and the running time stay as they were.
use super::{regress, wall_drop::slot, wrap};
use crate::{
    format::AjianError,
    linalg::{cross, dot3, mul_mat, mv, unwrap_axis0, Vec3},
    stride,
};
use serde_json::Value;
use stride::{
    action::{fk, from_world},
    field, refuse,
    signal::{gradient, interp},
    skill_cover::{arrive, Arrival},
    skills::Response,
    state::Col,
    vectors::*,
    weights::group,
};

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    if cfg["response"] != "learned" {
        return refuse("Only the learned passing response is ported");
    }
    let mut arrival = arrive(cfg, false)?;
    if field(cfg, "speed", 3.72) != 0. {
        open_knees(
            &mut arrival,
            cfg["left"] == Value::Bool(true),
            field(cfg, "hz", 60.),
        );
    }
    Ok(arrival.response)
}

/// `estimate`: the separation at the pass, from the motion around it.
#[allow(clippy::too_many_arguments)]
fn estimate(v: f64, ankle: f64, lift: f64, hip: f64, face: f64, yaw: f64, delta: f64) -> Col {
    let a = (v - 3.55) / 1.43;
    let b = (ankle - 0.14) / 0.071;
    let c = (lift - 0.134) / 0.067;
    let y = (hip - 0.714) / 0.084;
    let g = (face + 15.) / 18.;
    let r = (yaw + 22.) / 21.;
    let d = (delta + 0.37) / 0.7;
    let x = [a, b, c, y, g, r, d, b * g, g * r, g * g, b * c].map(|v| v.clamp(-3., 3.));
    let net = group("entry_pass");
    regress(net, &x, ["mu", "sd", "w"])
        .iter()
        .enumerate()
        .map(|(i, v)| (v + net.vec("y0")[i]).clamp(net.vec("low")[i], net.vec("high")[i]))
        .collect()
}

/// A leg that turns about the line from its hip to its ankle.
struct Hinge {
    /// The hip joint.
    j: usize,
    /// The line, signed so that a positive turn moves the knee outward, and
    /// the knee's offset from it.
    axis: Vec<Vec3>,
    knee: Vec<Vec3>,
    /// Outward at the pass.
    side: Vec3,
}

fn open_knees(a: &mut Arrival, left: bool, hz: f64) -> Option<()> {
    let t = &a.relative;
    let n = t.len();
    let rows = &mut a.response.rows;
    let (p, mut r) = fk(rows);
    let (s, j) = if left { (1., 83) } else { (-1., 69) };
    let k = 152 - j;
    let [early, late] = a.contact;
    let pelvis = smooth3(&p.iter().map(|p| p[1]).collect::<Vec<_>>(), hz * 0.052);
    let [vx, vz] = [0, 2].map(|c| gradient(&pelvis.iter().map(|p| p[c]).collect::<Col>(), t));
    let vel: Vec<Vec3> = vx.into_iter().zip(vz).map(|(x, z)| [x, 0., z]).collect();
    let speed: Col = vel.iter().map(|v| length(*v)).collect();
    let apart: Vec<Vec3> = p.iter().map(|p| sub(p[j + 2], p[k + 2])).collect();
    let rel: Col = (0..n).map(|i| dot3(apart[i], unit(vel[i]))).collect();
    // The last time that the swinging ankle overtakes the other one.
    let i = (0..n - 1)
        .rfind(|&i| rel[i] <= 0. && rel[i + 1] > 0. && t[i + 1] > early && t[i + 1] < late)?;
    let pass = t[i] - rel[i] / ((rel[i + 1] - rel[i]) * hz).max(0.01);
    let forward = unit(add(
        vel[i],
        scale(sub(vel[i + 1], vel[i]), (pass - t[i]) * hz),
    ));
    let side = scale(cross(EY, forward), s);
    let at = |y: &[f64], d: f64| interp(pass + d, t, y);
    let column = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Col>();
    let width = at(&column(&|i| dot3(sub(p[i][j + 1], p[i][k + 1]), side)), 0.);
    let hinge = |j: usize, side: Vec3| {
        let (axis, knee): (Vec<Vec3>, Vec<Vec3>) = p
            .iter()
            .map(|p| {
                let d = unit(sub(p[j + 2], p[j]));
                let a = sub(p[j + 1], p[j]);
                (d, sub(a, scale(d, dot3(a, d))))
            })
            .unzip();
        let lever: Col = axis
            .iter()
            .zip(&knee)
            .map(|(d, u)| dot3(cross(*d, *u), side))
            .collect();
        let sign = if at(&lever, 0.) >= 0. { 1. } else { -1. };
        Hinge {
            j,
            axis: axis.iter().map(|d| scale(*d, sign)).collect(),
            knee,
            side,
        }
    };
    let legs = [hinge(j, side), hinge(k, scale(side, -1.))];
    let ankle = at(&column(&|i| dot3(apart[i], side)), 0.);
    let travelling = at(&speed, 0.);
    let mut facing = column(&|i| {
        let hips = sub(p[i][83], p[i][69]);
        (-hips[2]).atan2(hips[0])
    });
    unwrap_axis0(&mut facing);
    let predicted = estimate(
        travelling,
        ankle,
        at(&column(&|i| apart[i][1]), 0.),
        at(&column(&|i| p[i][1][1]), 0.),
        s * wrap(at(&facing, 0.) - forward[0].atan2(forward[2])) / RAD,
        s * (at(&facing, 0.156) - at(&facing, -0.162)) / RAD,
        at(&speed, 0.148) - at(&speed, -0.155),
    );
    // Do not force a generic separation through an already sound pass, and aim
    // lower when the ankle path leaves less room than the examples had.
    let gain = 1. - smoother(width, 0.047, 0.137);
    let wider = (0.82 * predicted[1] + 0.18 * predicted[3] - 0.117).clamp(0., 0.075);
    let mut target = (0.117 + gain * wider).min((0.09 + 0.521 * ankle).clamp(0.119, 0.164));
    if a.low && width > 0.064 {
        target = target.min(width + 0.32 * (0.121 - width).max(0.));
    }
    if width >= target || ankle < -0.02 || travelling < 0.72 {
        return None;
    }
    let change = split_turn(&legs, target - width, |z| {
        scale(
            add(scale(z[i], t[i + 1] - pass), scale(z[i + 1], pass - t[i])),
            hz,
        )
    });
    // The peak opening comes just after passing the other shin.
    let tail = (late - pass).clamp(0.118, 0.218);
    let pre = (pass - early).clamp(0.19, 0.337);
    let rise = pass - (0.779 * pre).clamp(0.163, 0.235);
    let peak = pass + (0.195 * tail).clamp(0.023, 0.048);
    for (ix, leg) in legs.iter().enumerate() {
        let end = pass + (1.58 * tail).clamp(0.215, 0.326) + 0.033 * ix as f64;
        let time = column(&|i| smoother(t[i], rise, peak) * (1. - smoother(t[i], peak, end)));
        let most = at(&time, 0.).clamp(0.9, 1.);
        for (i, time) in smooth(&time, 0.013 * hz).into_iter().enumerate() {
            let extra = change[ix] * (time / most);
            let turn = expv(scale(leg.axis[i], extra));
            let r = &mut r[i];
            for b in [leg.j, leg.j + 1] {
                r[b] = mul_mat(&turn, &r[b]);
            }
            if ix == 0 {
                // Turn the foot only while its sole is clearly off the floor.
                let free = smoother(t[i], early, pass - 0.02)
                    * (1. - smoother(t[i], pass + 0.024, late - 0.013));
                let foot = ry(s * 0.557 * extra * free);
                for b in [leg.j + 2, leg.j + 3] {
                    r[b] = mul_mat(&foot, &r[b]);
                }
            }
        }
    }
    let roots: Vec<Vec3> = rows.iter().map(|x| [x[0], x[1], x[2]]).collect();
    for (row, solved) in rows.iter_mut().zip(from_world(&roots, &r)) {
        for leg in [69, 83] {
            let at = slot(leg);
            row[at..at + 16].copy_from_slice(&solved[at..at + 16]);
        }
    }
    Some(())
}

/// Share the missing width between the legs by their levers at the pass.
fn split_turn(legs: &[Hinge; 2], need: f64, local: impl Fn(&[Vec3]) -> Vec3) -> [f64; 2] {
    const SHARE: [f64; 2] = [0.747, 1. - 0.747];
    const CAP: [f64; 2] = [0.606, 0.326];
    let mut change = [0.; 2];
    for _ in 0..5 {
        let mut gained = 0.;
        let mut lever = [0.; 2];
        for (ix, leg) in legs.iter().enumerate() {
            let (axis, knee) = (local(&leg.axis), local(&leg.knee));
            let turned = mv(&expv(scale(axis, change[ix])), knee);
            lever[ix] = dot3(cross(axis, turned), leg.side).max(0.);
            gained += dot3(sub(turned, knee), leg.side);
        }
        // A leg at its limit leaves the rest to the other one.
        let pull: [f64; 2] = std::array::from_fn(|ix| {
            if change[ix] >= CAP[ix] - 1e-6 && need >= gained {
                0.
            } else {
                lever[ix] * SHARE[ix]
            }
        });
        let total = lever[0] * pull[0] + lever[1] * pull[1] + 0.0003;
        for ix in 0..2 {
            change[ix] = (change[ix] + (need - gained) * pull[ix] / total).clamp(0., CAP[ix]);
        }
    }
    change
}
