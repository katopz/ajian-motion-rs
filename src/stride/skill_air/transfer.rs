//! Blend the two strides through flight while retaining each loaded toe pivot.
use super::*;
use crate::stride::skill_low::rocker;

pub(super) fn transfer_leg(a: &mut Air, s: f64) -> AirFoot {
    let take = s > 0.;
    let (j, side, prefix) = if take { (83, 1, "r_") } else { (69, 0, "l_") };
    let near = &a.early.feet[side];
    let far = &a.late.feet[side];
    let (home, stride, moment) = if take {
        (near, &a.early, a.i)
    } else {
        (far, &a.late, a.j)
    };
    let (hz, d, drop) = (a.p.hz, a.d, a.p.drop);
    let upper = length(bone(j + 1));
    let lower = length(bone(j + 2));
    let n = |k: &str| &a.m[format!("{prefix}{k}").as_str()];
    let (footy, poles, alpha, knees, ax, footp, toes) = (
        n("footy"),
        n("pole"),
        n("alpha"),
        n("knee"),
        n("ax"),
        n("footp"),
        n("toe"),
    );
    let mut cols: [Col; 4] = std::array::from_fn(|_| Vec::with_capacity(a.n));
    let mut flight = Vec::with_capacity(a.n);
    for (i, &t) in a.t.iter().enumerate() {
        let air = (t / d).clamp(0., 1.);
        let hip = add(a.root[i], mv(&a.r[i][1], bone(j)));
        let mut v = limit(alpha[i], -1.06, 1.075, 0.015);
        let mut bend = limit(knees[i], 0.196, 2.35, 0.015);
        let blend = if take {
            let gather = ease(air, 0.174, 0.647);
            if a.descent {
                v = mix(v, -0.347 - 0.138 * (PI * air).sin(), gather * 0.765);
            }
            bend = limit(bend, 0.178 + 1.073 * gather, 2.361, 0.071);
            v = limit(v, -1.046, 0.445 - 0.708 * gather, 0.062);
            smoother(t, -0.067, 0.126) * (1. - smoother(t, d - 0.081, d + 0.203))
        } else {
            v = limit(v, -1.08, 0.978, 0.015);
            bend = limit(bend, 0.197, 2.11, 0.015);
            smoother(t, -0.251, -0.018) * (1. - smoother(t, d - 0.124, d + 0.077))
        };
        let lateral = s * limit(ax[i] * 0.466, -0.034, 0.089, 0.008);
        let span2 = upper * upper + lower * lower + 2. * upper * lower * bend.cos();
        let span = (span2 - lateral * lateral).sqrt();
        let flying = add(hip, [lateral, -v.cos() * span, v.sin() * span]);
        flight.push((hip, span2, flying));
        let pitch = limit(footp[i], -0.4, 1.61, 0.015);
        let toe = pitch + limit(toes[i], -0.47, 0.138, 0.031);
        let angle = s * limit(footy[i] * 0.45, -0.174, 0.262, 0.015);
        let pole = s * limit(poles[i] * 0.52, -0.149, 0.284, 0.015);
        let join = |x: f64, y: f64, z: f64| mix(mix(x, y, ease(air, 0.2, 0.8)), z, blend);
        cols[0].push(join(near.p[i], far.p[i], pitch));
        cols[1].push(join(near.toe[i], far.toe[i], toe));
        cols[2].push(join(near.yaw[i], far.yaw[i], angle));
        cols[3].push(join(near.pole[i], far.pole[i], pole));
    }
    let p = smooth(&cols[0], hz * 0.019);
    let toe = smooth(&cols[1], hz * 0.021);
    let yaw = smooth(&cols[2], hz * 0.026);
    let pole = smooth(&cols[3], hz * 0.035);
    let offset = (hz * if take { 0.089 } else { 0.076 }).round_ties_even() as usize;
    let ii = if take {
        moment - offset
    } else {
        moment + offset
    };
    let (yb, zb) = rocker(home.p[ii], home.toe[ii]);
    let mut anchor = sub(stride.p[ii][j + 2], mv(&ry(home.yaw[ii]), [0., yb, zb]));
    anchor[1] = if take { 0. } else { -drop };
    if take {
        a.origin = anchor;
    } else {
        a.target = anchor;
    }
    let q = home.phase[moment];
    let period = 1. / ((stride.phase[moment + 1] - stride.phase[moment - 1]) / (2. * a.dt));
    let mut ankles = Vec::with_capacity(a.n);
    let mut planes = Vec::with_capacity(a.n);
    for (i, (hip, span2, flying)) in flight.into_iter().enumerate() {
        let t = a.t[i];
        let air = (t / d).clamp(0., 1.);
        let (h, z) = rocker(p[i], toe[i]);
        let roll = add(anchor, mv(&ry(yaw[i]), [0., h, z]));
        let gap = stride.p[i][j + 2];
        let (mut ankle, w) = if take {
            let stand = mix3(
                gap,
                roll,
                smoother(t, (0.024 - q) * period, (0.139 - q) * period),
            );
            let free = mix3(stand, flying, ease(t / d, -0.023, 0.264));
            (
                mix3(free, a.late.p[i][j + 2], ease(t - d, -0.085, 0.192)),
                ease(t, -0.019, 0.053) * (1. - ease(t, d - 0.122, d + 0.044)),
            )
        } else {
            let stand = mix3(
                gap,
                roll,
                1. - smoother(t - d, (0.245 - q) * period, (0.351 - q) * period),
            );
            let free = mix3(a.early.p[i][j + 2], flying, ease(t, -0.268, -0.046));
            (
                mix3(free, stand, ease(air, 0.674, 1.009)),
                ease(t, -0.12, 0.061) * (1. - ease(t, d - 0.055, d + 0.005)),
            )
        };
        let ground = -drop * ease(air, 0., 1.);
        let clearance = 0.024 * (ease(air, 0., 0.231) * (1. - ease(air, 0.784, 1.)));
        let dxz = [ankle[0] - hip[0], 0., ankle[2] - hip[2]];
        let target = hip[1] - (span2 - dot3(dxz, dxz)).max(0.018).sqrt();
        let proposed = mix(ankle[1], target, w);
        ankle[1] = proposed + 0.00165 * softplus((h + ground + clearance - proposed) / 0.00165);
        ankles.push(ankle);
        planes.push((h, ground));
    }
    let ank = smooth3(&ankles, hz * 0.022);
    let lift = ank
        .iter()
        .zip(planes)
        .map(|(pt, (h, g))| pt[1] - h - g)
        .collect();
    AirFoot {
        ank,
        p,
        toe,
        yaw,
        pole,
        lift,
    }
}
