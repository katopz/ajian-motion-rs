//! Locate the actual last swing of each foot and move it to the wall stance.
use super::*;
use action::Anchor;

pub(super) fn ankle(p: &Gait, pitch: f64, toe: f64, yaw: f64) -> Vec3 {
    let (h, d) = feet::rocker(p, pitch, toe);
    [yaw.sin() * d, h, yaw.cos() * d]
}

fn contact(
    a: &Motion,
    p: &Gait,
    f: &Foot,
    offset: usize,
    left: bool,
) -> Result<(Anchor, [f64; 2]), AjianError> {
    let n = a.t.len();
    let hz = a.p.hz;
    let active = |i: usize| f.lift[i + offset] > 0.012 && a.t[i] - a.cut < 0.472;
    let Some(end) = (0..n).rfind(|&i| active(i)) else {
        return refuse("No swing before shelter");
    };
    let start = (0..end).rfind(|&i| !active(i)).map_or(0, |i| i + 1);
    if end <= start + 1 {
        return refuse("No continuous swing before shelter");
    }
    let early = a.t[start] - 0.047;
    let late = a.t[end] + 0.023;
    let (shift, yaw, pole, j) = if left {
        let strength = ease(a.speed, 1.612, 3.158);
        let lateral = 0.123 + 0.089 * strength + a.sidestep * (0.34 + 0.66 * strength);
        let shift = match (a.low, a.p.speed == 0.0) {
            (true, true) => [0.04, 0.0, 0.169],
            (false, true) => [0.156 + 0.472 * a.sidestep, 0.0, 0.156],
            (true, false) => [0.061, 0.0, 0.108 + 0.049 * strength],
            (false, false) => [lateral, 0.0, 0.104 + 0.052 * strength],
        };
        (
            shift,
            if a.low { 0.217 } else { 0.713 },
            if a.low { 0.353 } else { 0.82 },
            71,
        )
    } else {
        let mut shift = if a.low {
            [-0.154, 0.0, -0.306]
        } else {
            [-0.282, 0.0, -0.236]
        };
        if a.p.speed == 0.0 {
            shift[2] -= 0.056;
        }
        (
            shift,
            if a.low { 1.164 } else { 1.313 },
            if a.low { 1.193 } else { 1.292 },
            85,
        )
    };
    let pitch = if a.low {
        0.248 + 0.623 * ease(1.256 - a.p.height, 0.018, 0.309)
    } else {
        0.261
    };
    let base = |i: usize| {
        let k = i + offset;
        sub(a.source[i][j], ankle(p, f.p[k], f.toe[k], f.yaw[k]))
    };
    let [x, _, z] = base(n - 1);
    let delta = sub(add(shift, a.goal), [x, 0.0, z]);
    let swing = a.col(|i| lin(a.t[i], early, late));
    let change = a.col(|i| smoother(swing[i], 0.018, 0.961));
    let yaw = a.col(|i| {
        mix(
            f.yaw[i + offset],
            yaw,
            if left {
                smoother(swing[i], 0.453, 0.988)
            } else {
                change[i]
            },
        )
    });
    let mut goal: Vec<_> = (0..n)
        .map(|i| {
            let mut g = add(base(i), scale(delta, change[i]));
            let lateral = if left {
                if a.low {
                    -0.076
                } else {
                    -0.117
                }
            } else {
                0.049
            };
            g[0] += lateral * (PI * swing[i]).sin().powi(2);
            g
        })
        .collect();
    if left {
        let gate = a.col(|i| ease(swing[i], 0.0, 0.317) * (1.0 - ease(swing[i], 0.868, 1.0)));
        let crossing = a.col(|i| {
            let fixed = a.source[i][85];
            let d = goal[i][2] - fixed[2];
            let w = ease(d, -0.391, -0.19) * (1.0 - ease(d, 0.186, 0.472));
            let margin = goal[i][0] + (0.117 * yaw[i].sin()).max(0.0) - fixed[0] + 0.106;
            margin * w * gate[i]
        });
        for (i, b) in action::envelope(&crossing, hz * 0.096, 0.003)
            .into_iter()
            .enumerate()
        {
            goal[i][0] -= b.min(0.301) * gate[i];
        }
        let free = smooth3(&goal, 0.039 * hz);
        for (i, &u) in swing.iter().enumerate() {
            let w = ease(u, 0.02, 0.313) * (1.0 - ease(u, 0.892, 1.056));
            for ax in [0, 2] {
                goal[i][ax] = mix(goal[i][ax], free[i][ax], w);
            }
        }
    }
    let pole = a.col(|i| {
        let spin = change[i]
            * (0.321
                + 0.679 * smoother(a.t[i] - a.cut, early - a.cut - 0.066, late - a.cut + 0.021));
        mix(a.h[i] + f.pole[i + offset], pole, spin)
    });
    let mut angles = Vec::with_capacity(n);
    let mut toe = Vec::with_capacity(n);
    for (i, point) in goal.iter_mut().enumerate() {
        let q = a.frames[i];
        let roll = if left {
            0.0
        } else if a.low {
            pitch * (1.0 - 0.606 * q.hips) + 0.061 * q.load
        } else {
            pitch * (1.0 + 0.759 * q.give - 0.212 * q.load) + 0.21 * q.hips
        };
        let w = smoother(a.t[i], late - 0.072, late + 0.185);
        angles.push(mix(f.p[i + offset], roll, w));
        toe.push(mix(f.toe[i + offset], 0.33 * roll, w));
        *point = add(*point, ankle(p, angles[i], toe[i], yaw[i]));
    }
    let anchor = Anchor {
        ank: goal,
        p: angles,
        toe,
        yaw,
        pole,
        custom_pole: None,
    };
    Ok((anchor, [early, late]))
}

/// Returns the contacts of both feet, and the lift-off and touchdown of the left foot's last swing.
pub(super) fn plant(
    a: &mut Motion,
    p: &Gait,
    feet: &[Foot; 2],
    offset: usize,
) -> Result<([Anchor; 2], [f64; 2]), AjianError> {
    let (left, swing) = contact(a, p, &feet[0], offset, true)?;
    let anchors = [left, contact(a, p, &feet[1], offset, false)?.0];
    let (u, v) = (length(bone(70)), length(bone(71)));
    let excess = a.col(|i| {
        let dt = a.t[i] - a.cut;
        let d = sub(add(a.root[i], mv(&a.r[i][1], bone(69))), anchors[0].ank[i]);
        let flex =
            0.173 + 0.247 * smoother(dt, -0.389, -0.201) * (1.0 - smoother(dt, 0.127, 0.343));
        let cap = u * u + v * v + 2.0 * u * v * flex.cos();
        d[1] - (cap - d[0] * d[0] - d[2] * d[2]).max(0.015).sqrt()
    });
    for (i, height) in action::envelope(&excess, 0.136 * a.p.hz, 0.0043)
        .into_iter()
        .enumerate()
    {
        a.root[i][1] -= height * smoother(a.t[i] - a.cut, -0.551, -0.372);
    }
    action::legs_from_anchors(&mut a.root, &mut a.r, &anchors, a.p.hz, 0.163, 0.072, None);
    let w = a.col(|i| smoother(a.t[i] - a.cut, -0.694, -0.382));
    for (i, root) in a.root.iter_mut().enumerate() {
        *root = mix3(a.source[i][1], *root, w[i]);
    }
    for j in [69, 70, 71, 72, 83, 84, 85, 86] {
        a.blend(j, &a.joint(j), &w, 0.0);
    }
    Ok((anchors, swing))
}
