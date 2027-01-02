//! Turn from sitting into an outgoing step. The foot on the side of the exit
//! opens first, and the opposite one becomes the first walking swing.
use super::*;
use crate::stride::skill_low::rocker;

pub(super) struct Opening {
    pub delta: f64,
    /// Seconds around the rise, slower for a slow body.
    pub sec: Col,
    /// Where the moving frame puts the pelvis, and the middle of that frame.
    root: Vec<Vec3>,
    center: Vec3,
    travel: Col,
    pub lead: Col,
    pub backlag: Col,
    pub cue: Col,
    pub at: f64,
}

/// The part of the exit turned while the seat still carries the body.
pub(super) fn turn_on_rising(p: &Seat) -> f64 {
    let v = p.exit.abs();
    let need = match p.departure {
        Departure::Forward => return 0.,
        Departure::Side => 28.,
        Departure::Auto => 57.,
    };
    if p.end != Limit::Walk || v < need {
        return 0.;
    }
    p.exit.signum() * (0.816 * v).min(80.81) * RAD
}

pub(super) fn open(a: &mut Sit, delta: f64) -> Opening {
    let p = &a.p;
    let (deg, sgn) = (p.exit.abs(), delta.signum());
    let st = &mut a.st;
    let (n, hz) = (st.t.len(), st.hz);
    // Short rests still have to leave time for a foot to clear the floor.
    let dt = 0.69 + 0.31 * a.up / 0.50;
    let pad = (1.222 / (a.rise - a.sit - 0.82 * a.down)).max(1.);
    let sec: Col =
        st.t.iter()
            .map(|t| (t - a.rise) / dt)
            .map(|x| if x < 0. { x * pad } else { x })
            .collect();
    let data = field::preparation(&sec, deg);
    let target = p.exit * RAD;
    // A wide bench leaves no space below the thigh for a seated pivot: open
    // towards its front edge first, finish as the weight leaves.
    let broad = matches!(p.style, Style::Bench | Style::Sofa);
    let phase: Col = (0..n)
        .map(|i| {
            let x = sec[i];
            let pelvis = (data["pelvis"][i] * 1.235).clamp(0., 1.);
            let w = mix(pelvis, 1., smoother(x, 0.059, 0.494)) * smoother(x, -1.243, -0.714);
            let share = if broad {
                0.605 + 0.395 * smoother(x, -0.427, 0.256)
            } else {
                1.
            };
            w * share * delta
        })
        .collect();
    let azimuth = smooth(&phase, hz * 0.068);
    // Shoulders and gaze start slightly ahead of the pelvis.
    let cue: Col = sec
        .iter()
        .map(|&x| smoother(x, -1.436, -0.716) * (1. - smoother(x, 0.311, 0.824)))
        .collect();
    let ahead = |key: &str, lo, hi, soft| -> Col {
        (0..n)
            .map(|i| limit(target * data[key][i] - st.h[i] - azimuth[i], lo, hi, soft) * cue[i])
            .collect()
    };
    let lead = ahead("head", -1.031, 1.031, 0.07);
    let backlag = ahead("chest", -0.177, 0.215, 0.028);
    for (i, &az) in azimuth.iter().enumerate() {
        st.h[i] += az;
        st.axes[i] = ry(st.h[i]);
        let turn = ry(az);
        for r in &mut st.pre[i][1..] {
            *r = mul_mat(&turn, r);
        }
        st.r[i] = st.pre[i];
    }
    let k = ((a.rise - 0.418) * hz).round_ties_even() as usize;
    let near = usize::from(sgn > 0.);
    let side_mark = st.feet[near].ank[k];
    let other_mark = st.feet[1 - near].ank[k];
    // Shift the foot forward to clear the front edge.
    let mut front = a.depth - 0.108 - 0.134 * ease(deg, 49., 107.);
    if broad {
        front = front.max(0.363 + 0.05 * ease(deg, 87., 112.));
    }
    if p.style == Style::Box {
        front = front.max(0.255);
    }
    let wide = (0.31 + 0.17 * p.width + 0.034 * ease(deg, 83., 124.))
        * (0.7 + 0.30 * ease(deg, 27., 67.))
        * if broad { 0.868 } else { 1. };
    let goal = [
        a.chair[0] + sgn * wide,
        side_mark[1],
        a.chair[2] + front.max(0.107),
    ];
    // Turn the departure as one rigid frame about the anchor of the near foot.
    let total = ry(delta);
    let center = sub(goal, mv(&total, sub(side_mark, a.stop)));
    let placed = |v: Vec3| add(mv(&total, sub(v, a.stop)), center);
    let prepared: Vec<Vec3> = st.root.iter().map(|&v| placed(v)).collect();
    for (i, v) in prepared.iter().enumerate() {
        st.root[i] = mix3(st.root[i], *v, smoother(sec[i], -0.543, 0.408));
    }
    // The near foot lifts and opens while the pelvis stays supported.
    let start = -1.072 - 0.121 * ease(deg, 92., 120.);
    let progress: Col = sec.iter().map(|&x| smoother(x, start, -0.347)).collect();
    let foot = &mut st.feet[near];
    for (i, &w) in progress.iter().enumerate() {
        let through = 4. * w * (1. - w);
        let base = foot.ank[i];
        let moved = add(
            mix3(base, placed(base), w),
            [sgn * 0.055 * through, 0.001 * through, 0.052 * through],
        );
        foot.yaw[i] += delta * w;
        if broad {
            // Guide the raised knee forward before turning away.
            foot.pole[i] -= sgn * 0.337 * w * (1. - smoother(sec[i], -0.327, 0.197));
        }
        let h0 = rocker(foot.p[i], foot.toe[i]).0;
        foot.p[i] += through * (-0.121 + 0.042 * w);
        foot.toe[i] -= 0.06 * through;
        let h1 = rocker(foot.p[i], foot.toe[i]).0;
        foot.ank[i] = add(moved, [0., h1 - h0 + through * 0.043, 0.]);
    }
    // The far foot stays planted until its swing. Rotate the anchor of the walk
    // in only while it is airborne: its own learned step takes over on contact.
    let offset = sub(other_mark, placed(other_mark));
    let az = limit(delta * 1.06, -1.53, 1.53, 0.02);
    let spread = (0.041 + 0.039 * ease(deg, 84., 120.)) * (1. - ease(p.width, 0.183, 0.281));
    let foot = &mut st.feet[1 - near];
    for i in 0..n {
        let t = st.t[i];
        let m = 1. - smoother(t, st.depart + 0.013, st.step - 0.039);
        let old = foot.ank[i];
        let stretch = add(placed(old), scale(offset, m));
        let ank = mix3(old, stretch, smoother(sec[i], -0.332, -0.071));
        foot.yaw[i] += delta * (1. - m);
        // Unload the heel just before the longer first step, with the toe as
        // the pivot until the support has peeled off.
        let x = (t - st.depart) / (st.step - st.depart);
        let lift = smoother(x, -0.073, 0.179) * (1. - smoother(x, 0.223, 0.494));
        let (h0, z0) = rocker(foot.p[i], foot.toe[i]);
        foot.p[i] += 0.164 * lift;
        foot.toe[i] += 0.052 * lift;
        let (h1, z1) = rocker(foot.p[i], foot.toe[i]);
        let heel = turned(&ry(foot.yaw[i]), 0., h1 - h0, z1 - z0);
        // Open the passing lane for the free foot in a tight turn.
        let transit = 4. * m * (1. - m);
        let shift = turned(&ry(az), -sgn * spread * transit, 0., 0.);
        foot.ank[i] = add(add(ank, heel), add([0., lift * 0.0098, 0.], shift));
    }
    let middle = progress.iter().position(|&w| w > 0.5).unwrap_or(0);
    Opening {
        delta,
        sec,
        root: prepared,
        center,
        travel: data["dx"].clone(),
        lead,
        backlag,
        cue,
        at: np_round(st.t[middle], 4),
    }
}

/// Lateral weight passes the projected foot line as the seat unloads.
pub(super) fn carry_root(a: &mut Sit, sag: &[f64]) {
    let Some(o) = &a.opening else { return };
    let side = o.delta.signum();
    let expected = (o.center[0] - a.chair[0]).abs() + 0.009;
    for (i, &z) in o.sec.iter().enumerate() {
        let travel = limit(o.travel[i] / expected, -0.135, 1., 0.041);
        let mut w = mix(1. - sag[i], travel, 0.48);
        w = mix(w, 1., smoother(z, 0.15, 0.474));
        w += 0.042 * (-((z - 0.145) / 0.26).powi(2)).exp();
        w = mix(w, 1., smoother(z, 0.272, 0.527));
        let mut x = mix(a.chair[0], o.root[i][0], w);
        x -= 0.016 * side * (-((z + 0.642) / 0.321).powi(2)).exp();
        let y = mix(a.chair[2], o.root[i][2], 1. - sag[i]);
        let root = &mut a.st.root[i];
        root[0] = mix(root[0], x, smoother(z, -1.163, -0.46));
        root[2] = mix(root[2], y, smoother(z, -0.874, -0.226));
    }
}
