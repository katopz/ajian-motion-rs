//! Apply the swing envelope, hand targets, and residual elbow flexion in order.
use super::{predict::Targets, *};

const ARMS: [(f64, usize); 2] = [(-1., 7), (1., 33)];

fn angles(points: &[Points], heading: &[Mat3], j: usize, s: f64) -> [Col; 4] {
    let mut out = std::array::from_fn(|_| Col::with_capacity(points.len()));
    for (v, h) in points.iter().zip(heading) {
        let f = tr(h);
        let a = unit(mv(&f, sub(v[j + 1], v[j])));
        let b = unit(mv(&f, sub(v[j + 2], v[j + 1])));
        out[0].push(wrap(pitch(a) + 0.53) - 0.53);
        out[1].push(wrap(pitch(b) - 0.95) + 0.95);
        out[2].push(s * a[0]);
        out[3].push(s * b[0]);
    }
    out
}

pub(super) fn attenuate(rows: &mut [Col], p: &Plan, gate: &[f64], heading: &[Mat3], amount: f64) {
    let (points, mut world) = fk(rows);
    for (s, j) in ARMS {
        let [high, low, out, spread] = angles(&points, heading, j, s);
        let softened = |v: &Col| smooth(v, (p.dt * 0.862).max(0.18) * p.hz);
        let (a, b) = (softened(&high), softened(&low));
        for (i, r) in world.iter_mut().enumerate() {
            let v = &points[i];
            let hi = mix(high[i], mix(a[i], high[i], amount), gate[i]);
            let lo = mix(low[i], mix(b[i], low[i], amount), gate[i]);
            let up = align(sub(v[j + 1], v[j]), mv(&heading[i], ray(hi, s * out[i])));
            let down = align(
                sub(v[j + 2], v[j + 1]),
                mv(&heading[i], ray(lo, s * spread[i])),
            );
            r[j] = mul_mat(&up, &r[j]);
            r[j + 1] = mul_mat(&down, &r[j + 1]);
            r[j + 2] = mul_mat(&down, &r[j + 2]);
        }
    }
    restrict(rows, &world, gate);
}

fn torso(
    points: &[Points],
    r: &mut World,
    gate: &[f64],
    heading: &[Mat3],
    ref_pose: &[Col],
    hz: f64,
) {
    let motion: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let f = tr(&heading[i]);
            let lean = mv(&f, sub(v[3], v[1]));
            let chest = sub(v[33], v[7]);
            let roll = unit(mv(&f, chest))[1].clamp(-1., 1.).asin();
            let side = lean[0].atan2(lean[1]);
            let yaw = wrap(horizontal(chest) - horizontal(heading[i].map(|r| r[0])));
            let goal = &ref_pose[i];
            let dy = wrap(goal[0] - yaw);
            let dz = 0.669 * (goal[1] - roll) - (goal[2] - side) * 0.421;
            scale(
                scale(
                    [0., 0.188 * (dy / 0.188).tanh(), 0.094 * (dz / 0.094).tanh()],
                    gate[i],
                ),
                0.48,
            )
        })
        .collect();
    for ((world, h), v) in r.iter_mut().zip(heading).zip(smooth3(&motion, hz * 0.022)) {
        let rotate = |amount| mul_mat(&mul_mat(h, &expv(scale(v, amount))), &tr(h));
        let adj = rotate(1.);
        for j in [3, 6, 32] {
            world[j] = mul_mat(&adj, &world[j]);
        }
        for (j, k) in [(2, 0.597), (4, 0.58), (5, 0.257)] {
            world[j] = mul_mat(&rotate(k), &world[j]);
        }
    }
}
fn residual(mut x: Col, sigma: f64) -> Col {
    let trend = smooth(&x, sigma);
    for (v, m) in x.iter_mut().zip(trend) {
        *v -= m;
    }
    x
}

pub(super) fn response(rows: &mut [Col], p: &Plan, gate: &[f64], heading: &[Mat3], pred: &Targets) {
    let (points, mut world) = fk(rows);
    let refs = pred.linked(p, &points, &world, heading);
    let h = p.hz;
    torso(&points, &mut world, gate, heading, &refs[1], h);
    for ((s, j), targets) in ARMS.into_iter().zip(refs) {
        let u = length(bone(j + 1));
        let b = length(bone(j + 2));
        let [hi, lo, out, spread] = angles(&points, heading, j, s);
        let high = residual(hi, 0.17 * h);
        let low = residual(lo, 0.185 * h);
        let lateral = residual(out, 0.167 * h);
        let fore = residual(spread, 0.162 * h);
        let keep = 0.14 * (1. - 0.38 * p.run);
        let mut correction = Col::with_capacity(rows.len());
        let mut reach = Vec::with_capacity(rows.len());
        for (i, r) in world.iter().enumerate() {
            let q = &targets[i][3..];
            let spine = add(mv(&r[1], bone(2)), mv(&r[2], bone(3)));
            let shoulder = add(add(spine, mv(&r[3], bone(j - 1))), mv(&r[j - 1], bone(j)));
            let shoulder = mv(&tr(&heading[i]), shoulder);
            let upper = ray(
                (q[0] + keep * high[i]).clamp(-1.51, 0.973),
                s * (q[2] + 0.21 * lateral[i]).clamp(0.006, 0.581),
            );
            let lower = ray(
                (q[1] + keep * low[i]).clamp(-0.332, 2.377),
                s * (q[3] + 0.19 * fore[i]).clamp(-0.57, 0.524),
            );
            let mut v = add(scale(upper, u), scale(lower, b));
            let hand = sub(scale([s * q[6], q[7], q[5]], leg()), shoulder);
            let err = sub(hand, v);
            v = add(
                v,
                scale(unit(err), 0.084 * (length(err) / 0.084).tanh() * 0.681),
            );
            let depth = (u * u + b * b + 2. * u * b * q[4].clamp(0.26, 2.167).cos()).sqrt();
            v = scale(unit(v), mix(length(v), depth, 0.172));
            let y = add(shoulder, v);
            let floor = 0.115 + 0.061 * (1. - smoother(y[2].abs(), 0.076, 0.213));
            correction.push(0.006 * softplus((floor - s * y[0]) / 0.006));
            reach.push((v, upper));
        }
        let mut palm = Vec::with_capacity(rows.len());
        for (i, ((mut v, shape), d)) in reach
            .into_iter()
            .zip(smooth(&correction, 0.026 * h))
            .enumerate()
        {
            let r = &mut world[i];
            let a = &points[i];
            let upper = sub(a[j + 1], a[j]);
            let lower = sub(a[j + 2], a[j + 1]);
            let dir = unit(mv(&tr(&heading[i]), upper));
            let anchor = unit(add(scale(shape, 0.832), scale(dir, 0.168)));
            v[0] += s * d;
            let (elbow, wrist) = bend_chain([0.; 3], v, anchor, u, b);
            let blend_dir = |original, len: f64, new| {
                unit(mix3(
                    scale(original, 1. / len),
                    unit(mv(&heading[i], new)),
                    gate[i],
                ))
            };
            let up = align(upper, blend_dir(upper, u, elbow));
            let down = align(lower, blend_dir(lower, b, sub(wrist, elbow)));
            r[j] = mul_mat(&up, &r[j]);
            r[j + 1] = mul_mat(&down, &r[j + 1]);
            let fingers = sub(add(a[j + 6], a[j + 9]), scale(a[j + 2], 2.));
            let q = &targets[i][3..];
            let toward = mv(&heading[i], ray(q[8], q[9].clamp(-0.621, 0.621) * s));
            let rotation = rotvec(&align(mv(&down, fingers), toward));
            palm.push(scale(
                unit(rotation),
                0.325 * (length(rotation) / 0.325).tanh() * 0.28 * gate[i],
            ));
            r[j + 2] = mul_mat(&down, &r[j + 2]);
        }
        for (r, v) in world.iter_mut().zip(smooth3(&palm, 0.023 * h)) {
            r[j + 2] = mul_mat(&expv(v), &r[j + 2]);
        }
    }
    restrict(rows, &world, gate);
}

pub(super) fn supple(
    rows: &mut [Col],
    p: &Plan,
    gate: &[f64],
    t: &[f64],
    pred: &Targets,
    strength: f64,
) {
    let first = t.partition_point(|x| *x < p.ticks[0] + 0.22 * p.dt);
    let end = t.partition_point(|x| *x <= *p.ticks.last().unwrap() - 0.22 * p.dt);
    if end < first + 4 {
        return;
    }
    let (points, mut world) = fk(rows);
    let slow = smoother(p.dt, 0.277, 0.391);
    for ((_, j), targets) in ARMS.into_iter().zip(&pred.limbs) {
        let current: Col = points
            .iter()
            .map(|a| angle(sub(a[j + 1], a[j]), sub(a[j + 2], a[j + 1])))
            .collect();
        let goal: Col = targets.iter().map(|q| q[7]).collect();
        let ratio = span(current[first..end].to_vec()) / span(goal[first..end].to_vec()).max(0.068);
        let fade = 1. - smoother(ratio, 0.517, 1.126);
        let mean = |x: &Col| x[first..end].iter().sum::<f64>() / (end - first) as f64;
        let relax = 0.29 * (mean(&goal) - mean(&current));
        let sigma = p.hz * p.dt * 0.82;
        let steps: Col = residual(goal, sigma)
            .into_iter()
            .zip(residual(current, sigma))
            .zip(gate)
            .map(|((v, c), w)| {
                let rad = (v - 0.27 * c + relax) * fade * strength * (1. - 0.876 * slow);
                w * 0.235 * (rad / 0.235).tanh()
            })
            .collect();
        for ((r, a), step) in world
            .iter_mut()
            .zip(&points)
            .zip(smooth(&steps, p.hz * 0.015))
        {
            let pole = unit(cross(sub(a[j + 1], a[j]), sub(a[j + 2], a[j + 1])));
            let u = expv(scale(pole, -0.309 * step));
            let v = expv(scale(pole, 0.691 * step));
            r[j] = mul_mat(&u, &r[j]);
            r[j + 1] = mul_mat(&v, &r[j + 1]);
            r[j + 2] = mul_mat(&v, &r[j + 2]);
        }
    }
    restrict(rows, &world, gate);
}
