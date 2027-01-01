//! Supported flight touches down close to the pelvis. Transfer the first
//! foot onto its toe, and let the other travel into the running stride.
use super::*;

struct Contact {
    j: usize,
    target: Vec<Vec3>,
    foot: Vec<Mat3>,
    toe: Vec<Mat3>,
    weight: Col,
    heel: Col,
    hinge: Col,
    span: f64,
}

fn roll(p: f64, toe: f64, yaw: f64) -> Vec3 {
    let (y, z) = rocker(p, toe);
    mv(&ry(yaw), [0., y, z])
}

fn arc(t: &[f64], y: &[f64], target: &[f64], hz: f64, lo: f64, hi: f64, last: f64) -> Col {
    let begin = interp(lo, t, y);
    let slope = interp(lo, t, &gradient(&smooth(y, hz * 0.022), t));
    let exact = interp(hi, t, target);
    let diff = (exact - begin) / (hi - lo);
    let slope = diff * (slope / if diff.abs() > 0.02 { diff } else { 1. }).clamp(0., 2.7);
    let curve = hermite(t, &[lo, hi], &[begin, exact], &[slope, last]);
    t.iter()
        .enumerate()
        .map(|(i, &s)| {
            mix(
                mix(y[i], curve[i], smoother(s, lo - 0.019, lo + 0.044)),
                target[i],
                smoother(s, hi - 0.025, hi + 0.026),
            )
        })
        .collect()
}

fn footprint(rail: &Rail, t: &[f64], heading: &[f64], side: usize) -> Contact {
    let a = &rail.plan;
    let hz = a.p.hz;
    let d = rail.lag;
    let fast = ease(a.catch, 1.93, 4.27);
    let j = 69 + side * 14;
    let end = &rail.stream.feet[side];
    let ankle = |i: usize| rail.stream.p[i][j + 2];
    let mut to = Vec::with_capacity(t.len());
    let mut foot = Vec::with_capacity(t.len());
    let mut toe = Vec::with_capacity(t.len());
    let mut hinge = Col::with_capacity(t.len());
    let (begin, arrival, last, enter, weight);
    if side == 1 {
        let lift = (d + 0.03).min(0.197 - 0.073 * fast);
        let toe_pitch = knot(
            t,
            &[
                (-0.231, 0.921),
                (-0.052, 0.418),
                (0.006, 0.126),
                (0.044, 0.043),
                (lift - 0.021, 0.043),
                (lift + 0.078, 0.835),
                (lift + 0.145, 1.248),
            ],
            0.018 * hz,
        );
        let pitch = knot(
            t,
            &[
                (-0.216, 1.051),
                (-0.05, 0.471),
                (0.009, 0.184),
                (0.043, 0.152),
                (lift - 0.016, 0.514),
                (lift + 0.092, 1.32),
                (lift + 0.156, 1.413),
            ],
            0.019 * hz,
        );
        let anchor = [0.099 + 0.021 * fast, 0., a.travel - 0.102 + 0.051 * fast];
        for (i, &s) in t.iter().enumerate() {
            let yaw = 0.116 + 0.029 * fast + 0.077 * heading[i];
            let target = add(anchor, roll(pitch[i], toe_pitch[i], yaw));
            let rec = smoother(s, lift - 0.019, lift + 0.162);
            to.push(mix3(target, ankle(i), rec));
            let turn = ry(mix(yaw, end.yaw[i], rec));
            foot.push(mul_mat(&turn, &xyz(mix(pitch[i], end.p[i], rec), 0., 0.)));
            toe.push(mul_mat(
                &turn,
                &xyz(mix(toe_pitch[i], end.toe[i], rec), 0., 0.),
            ));
            hinge.push(mix(0.16 + 0.094 * heading[i], end.pole[i], rec));
        }
        let start = if a.idx == 0 { -0.232 } else { -0.286 };
        begin = [start + 0.022, start, start];
        arrival = [0.011, 0.009, 0.];
        last = [0., -0.66, 0.132];
        enter = a.col(|i| smoother(t[i], start - 0.026, -0.028));
        weight = a.col(|i| smoother(t[i], start - 0.023, -0.043));
    } else {
        let start = if a.idx == 0 { d - 0.314 } else { d - 0.362 };
        let ix = t.partition_point(|&s| s < d + 0.067);
        let mut anchor = sub(ankle(ix), roll(end.p[ix], end.toe[ix], end.yaw[ix]));
        anchor[1] = 0.;
        let pitch = knot(
            t,
            &[
                (start, 0.478),
                (-0.012, 0.066),
                (d - 0.011, -0.118),
                (d + 0.063, 0.),
            ],
            0.024 * hz,
        );
        for (i, &s) in t.iter().enumerate() {
            let forward = add(anchor, roll(end.p[i], end.toe[i], end.yaw[i]));
            to.push(mix3(forward, ankle(i), smoother(s, d - 0.032, d + 0.111)));
            let ret = smoother(s, d - 0.062, d + 0.069);
            let turn = ry(end.yaw[i]);
            foot.push(mul_mat(&turn, &xyz(mix(pitch[i], end.p[i], ret), 0., 0.)));
            toe.push(mul_mat(&turn, &xyz(mix(pitch[i], end.toe[i], ret), 0., 0.)));
            hinge.push(mix(
                -0.121 + 0.119 * heading[i],
                end.pole[i],
                smoother(s, d - 0.023, d + 0.132),
            ));
        }
        begin = [start; 3];
        arrival = [d + 0.004; 3];
        last = [0., -0.39, 0.19];
        enter = a.col(|i| smoother(t[i], start - 0.016, d - 0.031));
        weight = a.col(|i| smoother(t[i], start - 0.042, d - 0.114));
    }
    let old: Vec<_> = a
        .root
        .iter()
        .zip(&a.r)
        .map(|(&root, row)| add(root, joint_offset(row, j + 2)))
        .collect();
    let coords = [0, 1, 2].map(|k| {
        arc(
            t,
            &a.col(|i| old[i][k]),
            &a.col(|i| to[i][k]),
            hz,
            begin[k],
            arrival[k],
            last[k],
        )
    });
    let entry = |k: usize, goal: &[Mat3]| {
        combine_rot(&a.r.iter().map(|r| r[k]).collect::<Vec<_>>(), goal, &enter)
    };
    let foot = entry(j + 2, &foot);
    let toe = entry(j + 3, &toe);
    let mut target: Vec<Vec3> = (0..t.len())
        .map(|i| std::array::from_fn(|k| coords[k][i]))
        .collect();
    let mut heel = a.col(|i| {
        vault::midpoints_from_foot(target[i], &foot[i], &toe[i], j)
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min)
    });
    let pressure = if side == 1 { 0. } else { d };
    let need = a.col(|i| {
        let diff = t[i] - pressure;
        0.0018 + 1.19 * (-diff - 0.01).max(0.).powf(1.5) * smoother(diff, -0.165, -0.077) - heel[i]
    });
    for (i, shift) in envelope(&need, hz * 0.021, 0.00136).into_iter().enumerate() {
        target[i][1] += shift;
        heel[i] += shift;
        target[i] = mix3(target[i], ankle(i), smoother(t[i], d + 0.097, d + 0.363));
    }
    Contact {
        j,
        target,
        foot,
        toe,
        weight,
        heel,
        hinge,
        span: length(bone(j + 1)) + length(bone(j + 2)) - 0.006,
    }
}

pub(super) fn finish(rail: &mut Rail, heading: &[f64]) {
    let lag = rail.lag;
    let t = rail.plan.col(|i| rail.plan.t[i] - rail.plan.d);
    let feet = [0, 1].map(|s| footprint(rail, &t, heading, s));
    let a = &mut rail.plan;
    let hz = a.p.hz;
    let burden = a.col(|i| {
        let close = 1. - smoother(t[i], lag + 0.072, lag + 0.283);
        feet.iter()
            .map(|f| {
                let hip = add(a.root[i], joint_offset(&a.r[i], f.j));
                let delta = sub(f.target[i], hip);
                let vertical = (f.span * f.span - delta[0] * delta[0] - delta[2] * delta[2])
                    .max(0.013)
                    .sqrt();
                let active = (1. - ease(f.heel[i], 0.014, 0.059)) * f.weight[i];
                (-delta[1] - vertical).max(0.) * active * close
            })
            .fold(0., f64::max)
    });
    for (i, load) in envelope(&burden, 0.037 * hz, 0.00124)
        .into_iter()
        .enumerate()
    {
        a.root[i][1] -= load * window(t[i], -0.179, -0.057, lag + 0.112, lag + 0.31);
    }
    let transfer = a.col(|i| smoother(t[i], lag + 0.114, lag + 0.317));
    for f in feet {
        let j = f.j;
        let (upper, lower) = (length(bone(j + 1)), length(bone(j + 2)));
        let sum = upper * upper + lower * lower;
        let product = 2. * upper * lower;
        let hip: Vec<_> = a
            .root
            .iter()
            .zip(&a.r)
            .map(|(&root, r)| add(root, joint_offset(r, j)))
            .collect();
        let theta = a.col(|i| {
            let dist = limit(length(sub(f.target[i], hip[i])), 0.257, f.span, 0.010);
            ((dist * dist - sum) / product).clamp(-1., 1.).acos()
        });
        let soft = smooth(&theta, 0.031 * hz);
        let mut thigh = Vec::with_capacity(t.len());
        let mut shin = Vec::with_capacity(t.len());
        for i in 0..t.len() {
            let opening = mix(theta[i], soft[i], 0.942 * ease(f.heel[i], 0.012, 0.084));
            let dist = (sum + product * opening.cos()).sqrt();
            let goal = add(hip[i], scale(unit(sub(f.target[i], hip[i])), dist));
            let guide = mv(&ry(f.hinge[i]), [0., 0., 1.]);
            let (knee, foot) = bend_chain(hip[i], goal, guide, upper, lower);
            let twist = ry(0.71 * f.hinge[i]);
            let turn = |k, dir| mul_mat(&align(mv(&twist, bone(k)), dir), &twist);
            thigh.push(turn(j + 1, sub(knee, hip[i])));
            shin.push(turn(j + 2, sub(foot, knee)));
        }
        for (k, part) in [thigh, shin, f.foot, f.toe].into_iter().enumerate() {
            let joint = j + k;
            let read = |r: &World| r.iter().map(|row| row[joint]).collect::<Vec<_>>();
            let part = if k < 2 {
                combine_rot(&read(&a.r), &part, &f.weight)
            } else {
                part
            };
            a.set(joint, combine_rot(&part, &read(&rail.stream.r), &transfer));
        }
    }
}
