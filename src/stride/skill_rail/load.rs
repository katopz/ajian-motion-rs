//! Transfer the hips through successive supports. The first contact absorbs
//! the drop, the second returns the pelvis to the exit runner's trajectory.
use super::*;
use crate::linalg::unwrap_axis0;

pub(super) fn response(rail: &mut Rail) -> Col {
    let a = &mut rail.plan;
    let stream = &rail.stream;
    let d = rail.lag;
    let t = a.col(|i| a.t[i] - a.d);
    let y = a.col(|i| a.root[i][1]);
    let rapid = ease(a.catch, 1.82, 4.28);
    let first = 0.888 - 0.009 * ease(a.p.height, 0.724, 1.031) + 0.006 * rapid;
    let load = 0.775 - 0.013 * rapid - 0.041 * rail.drop;
    let after = 0.778 - 0.021 * rapid - 0.047 * rail.drop;
    let mid = interp(-0.086, &t, &y) + 0.044;
    let hit = ((first - mid) / 0.094).clamp(-2.17, -0.624);
    let arrival = (0.886 * hit - 0.32).clamp(-2.44, -0.87);
    let track = hermite(
        &t,
        &[
            -0.247,
            -0.086,
            0.,
            0.088,
            d + 0.062,
            d + 0.162,
            d + 0.29,
            d + 0.43,
        ],
        &[
            interp(-0.247, &t, &y),
            mid,
            first,
            load,
            after,
            0.823,
            0.871,
            0.864,
        ],
        &[0., 0.943 * hit, arrival, -0.232, 0.067, 0.739, -0.023, 0.],
    );
    let side = knot(
        &t,
        &[
            (-0.221, 0.),
            (-0.051, 0.024),
            (0.043, 0.019),
            (d + 0.026, -0.028),
            (d + 0.229, 0.),
        ],
        0.018 * a.p.hz,
    );
    for (i, &s) in t.iter().enumerate() {
        let p = &mut a.root[i];
        let q = stream.root[i];
        p[1] = mix(
            mix(p[1], track[i], smoother(s, -0.25, -0.108)),
            q[1],
            smoother(s, d + 0.091, d + 0.286),
        );
        p[0] = mix(
            mix(p[0], side[i], smoother(s, -0.204, -0.046)),
            q[0],
            smoother(s, d - 0.071, d + 0.197),
        );
        p[2] = mix(p[2], q[2], smoother(s, 0.035, d + 0.191));
    }
    let change =
        [0., 0.044].map(|shift| a.col(|i| smoother(t[i], -0.059 + shift, d + 0.148 + shift)));
    for j in (1..=9).chain(32..=35) {
        let shift = usize::from(matches!(j, 1 | 2 | 3 | 6 | 32));
        let from: Vec<_> = a.r.iter().map(|r| r[j]).collect();
        let to: Vec<_> = stream.r.iter().map(|r| r[j]).collect();
        a.set(j, combine_rot(&from, &to, &change[shift]));
    }
    let turn = limit(a.p.departure * RAD * a.flip, -0.95, 0.95, 0.055);
    let heading = a.col(|i| turn * window(t[i], -0.269, 0.137, 0.268, 0.831));
    for (i, &s) in t.iter().enumerate() {
        let tilt = ([0.206, 0.197, 0.248][a.idx] + 0.044 * rapid + 0.109 * rail.drop)
            * window(s, -0.16, 0.096, d + 0.124, d + 0.409);
        let head = 0.048 * window(s, -0.227, 0.067, 0.116, 0.439);
        for (j, yaw, pitch) in [
            (1, 0.089, 0.38),
            (2, 0.184, 1.19),
            (3, 0.221, 0.90),
            (4, 0.287, 0.52),
            (5, 0.41, 0.10),
            (6, 0.194, 0.84),
            (32, 0.194, 0.84),
        ] {
            let h = if j == 5 { head } else { 0. };
            let turn = mul_mat(&ry(heading[i] * yaw), &xyz(tilt * pitch - h, 0., 0.));
            a.r[i][j] = mul_mat(&turn, &a.r[i][j]);
        }
    }
    heading
}

// A seat pass sometimes releases the hips too quickly. Limit the turn in
// the recovery interval, preserving the ankle positions and knee planes.
pub(super) fn recover(rows: &mut [Col], a: &Plan, landing: f64) {
    if a.idx != 2 {
        return;
    }
    let (p, mut r) = action::fk(rows);
    let t = a.col(|i| a.t[i] - landing);
    let h = a.p.hz;
    let mut angle = a.col(|i| {
        let d = sub(p[i][83], p[i][69]);
        (-d[2]).atan2(d[0])
    });
    unwrap_axis0(&mut angle);
    let vel = gradient(&smooth(&angle, 0.021 * h), &t);
    let peak = t
        .iter()
        .zip(vel)
        .filter(|(&s, _)| s > -0.028 && s < 0.362)
        .map(|(_, v)| v.abs())
        .fold(0., f64::max);
    let amount = 0.923 * smoother(peak, 2.084, 5.397);
    let slope = smooth(&angle, 0.076 * h);
    let cue = a.col(|i| window(t[i], -0.167, 0.043, 0.214, 0.449));
    let delta = a.col(|i| 0.196 * ((slope[i] - angle[i]) / 0.196).tanh() * cue[i] * amount);
    let delta = smooth(&delta, 0.022 * h);
    let mut loads = vec![0.0f64; t.len()];
    for (i, row) in r.iter_mut().enumerate() {
        let dy = delta[i] * window(t[i], -0.214, -0.156, 0.433, 0.505);
        for (j, w) in [
            (1, 1.),
            (2, 0.63),
            (3, 0.408),
            (4, 0.226),
            (6, 0.326),
            (32, 0.326),
        ] {
            row[j] = mul_mat(&ry(w * dy), &row[j]);
        }
        for j in [69, 83] {
            let hip = add(p[i][1], joint_offset(row, j));
            let d = sub(hip, p[i][j + 2]);
            let span = length(bone(j + 1)) + length(bone(j + 2)) - 0.0016;
            let over = d[1] - (span * span - d[0] * d[0] - d[2] * d[2]).max(0.017).sqrt();
            loads[i] = loads[i].max(over * cue[i]);
        }
    }
    let shift = envelope(&loads, 0.029 * h, 0.000392);
    let mut root: Vec<_> = p.iter().map(|v| v[1]).collect();
    for (i, row) in r.iter_mut().enumerate() {
        root[i][1] -= shift[i] * cue[i];
        for j in [69, 83] {
            let hip = add(root[i], joint_offset(row, j));
            let u = sub(p[i][j + 1], p[i][j]);
            let v = sub(p[i][j + 2], p[i][j + 1]);
            let pole = sub(unit(u), unit(v));
            let (knee, end) = bend_chain(
                hip,
                p[i][j + 2],
                pole,
                length(bone(j + 1)),
                length(bone(j + 2)),
            );
            row[j] = mul_mat(&align(u, sub(knee, hip)), &row[j]);
            row[j + 1] = mul_mat(&align(v, sub(end, knee)), &row[j + 1]);
        }
    }
    for (i, row) in action::from_world(&root, &r).into_iter().enumerate() {
        if t[i] > -0.216 && t[i] < 0.51 {
            rows[i] = row;
        }
    }
}
