//! An incoming gait can continue after a stumble or brake into a two-foot stance.
use super::super::{
    feet::bend_chain,
    signal::{gradient, Ends, Spline},
    skills::normalize,
};
use super::*;
use crate::scipy_rot;
use skill_misstep::Trip;

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let mut config = cfg.clone();
    let get = |k, d| field(cfg, k, d);
    let right = cfg["right"].as_bool().unwrap_or(false);
    match cfg["policy"].as_str().unwrap_or("address") {
        "legacy" => (),
        "address" => {
            config["drift"] = json!(get("drift", 0.103).abs() * if right { 1. } else { -1. })
        }
        _ => return refuse("Unknown recovery policy"),
    }
    let stand = match cfg["finish"].as_str().unwrap_or("stand") {
        "stand" => true,
        "continue" => false,
        _ => return refuse("Expected stand or continue"),
    };
    let react = get("react", 0.77);
    let delay = get("delay", 0.);
    let lift = get("height_response", 0.);
    let space = get("give_space", 0.);
    let transfer = get("transfer", 1.);
    let tails = get("tails", 1.);
    if [react, space, transfer, tails, get("support", 1.)]
        .iter()
        .any(|x| !(0.0..=1.).contains(x))
        || delay.abs() > 0.122
        || !(0.0..=1.2).contains(&lift)
        || !(0.77..=1.32).contains(&get("pace", 1.))
        || !(0.85..=1.23).contains(&get("space", 1.))
        || stand && (get("after_speed", 0.) != 0. || get("turn", 0.).abs() > 35.)
    {
        return refuse("Invalid recovery response");
    }
    let mut a = skill_misstep::setup_trip(&config)?;
    let onset = -a.t[0];
    let t: Col = a.t.iter().map(|v| v + onset).collect();
    let (catch, events) = if stand {
        let (catch, rear) = brake::stop(&config, &mut a)?;
        (
            catch,
            json!([
                ["失衡", onset],
                ["调整重心", onset + a.peak * 0.7],
                ["前脚接重", catch + onset],
                ["后脚收稳", rear],
                ["恢复站立", t[t.len() - 1].min(onset + a.end)]
            ]),
        )
    } else {
        (
            0.,
            json!([
                ["失衡", onset],
                ["补步", onset + a.peak],
                ["恢复前行", onset + a.end]
            ]),
        )
    };
    let mut rows = skill_misstep::render(&mut a)?;
    normalize(&mut rows)?;
    let hz = get("hz", 60.);
    let force = get("force", 0.84);
    if react != 0. {
        align_arm(&mut rows, &a, &t, hz, force, react, delay, lift);
        normalize(&mut rows)?;
    }
    if space > 0. {
        reserve(&mut rows, hz, |i| {
            0.091 * space * smoother(a.t[i], -0.179, 0.247) * (1. - smoother(a.u[i], 0.869, 0.992))
        });
        normalize(&mut rows)?;
    }
    if stand {
        if transfer > 0. {
            carry(&mut rows, &a.t, &a.q.path, catch, hz, right, transfer);
            normalize(&mut rows)?;
        }
        let rapid = ease(get("speed", 1.58), 1.69, 3.01);
        let strength = tails
            * (0.59 * rapid + 0.41 * ease(get("turn", 0.).abs(), 7., 24.))
            * (0.7 + 0.3 * ease(force, 0.44, 1.));
        if strength > 0.0001 {
            lag(&mut rows, &a, catch, right, strength);
            normalize(&mut rows)?;
        }
        if space > 0. && tails > 0. {
            reserve(&mut rows, hz, |i| {
                0.086 * smoother(a.t[i], -0.147, 0.25) * (1. - smoother(a.u[i], 0.89, 0.991))
            });
        }
    }
    Ok(Response {
        rows,
        events,
        props: json!({}),
    })
}

pub(in crate::stride) fn slot(j: usize) -> usize {
    3 + 4 * body()
        .ids
        .iter()
        .position(|&k| k == j)
        .expect("active joint")
}
fn set_local(row: &mut [f64], k: usize, m: Mat3) {
    let q = scipy_rot::from_matrix(m);
    let sign = if q.iter().zip(&row[k..]).map(|(a, b)| a * b).sum::<f64>() < 0. {
        -1.
    } else {
        1.
    };
    row[k..k + 4].copy_from_slice(&q.map(|x| sign * x));
}

pub(in crate::stride) fn derivative(y: &[Vec3], t: &[f64]) -> Vec<Vec3> {
    let d = [0, 1, 2].map(|j| gradient(&y.iter().map(|v| v[j]).collect::<Col>(), t));
    (0..y.len()).map(|i| [d[0][i], d[1][i], d[2][i]]).collect()
}

fn predict(p: &[[Vec3; 87]], t: &[f64], h: &[f64], s: f64, hz: f64) -> [Vec<Vec3>; 2] {
    let vel = |y: &[Vec3]| derivative(&smooth3(y, 0.051 * hz), t);
    let mirrored = |mut v: Vec3| {
        v[0] *= s;
        v
    };
    let local = |i: usize, v| mirrored(mv(&ry(-h[i]), v));
    let root: Vec<_> = p.iter().map(|row| row[1]).collect();
    let head: Vec<_> = p.iter().map(|row| sub(row[5], row[1])).collect();
    let foot: Vec<_> = p
        .iter()
        .enumerate()
        .map(|(i, row)| scale(local(i, sub(row[85], row[71])), s))
        .collect();
    let kin = vel(&root);
    let impulse = vel(&kin);
    let movement = vel(&head);
    let velocity = vel(&foot);
    let yaw = gradient(&smooth(h, 0.051 * hz), t);
    let inputs: Vec<Col> = p
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let a = local(i, unit(head[i]));
            let b = local(i, unit(sub(row[3], row[1])));
            let pair = |j, k| scale(local(i, unit(sub(row[j], row[k]))), s);
            let mid = |j, k| local(i, sub(scale(add(row[j], row[k]), 0.5), row[1]));
            let mut support = mid(85, 71);
            support[1] *= -1.;
            let mut y = Vec::with_capacity(33);
            y.extend([a[0], a[2], b[0], b[2]]);
            for v in [movement[i], kin[i], impulse[i]] {
                y.extend(local(i, v));
            }
            y.extend_from_slice(&pair(33, 7)[1..]);
            y.extend_from_slice(&pair(83, 69)[1..]);
            y.extend(foot[i]);
            y.extend(scale(local(i, sub(row[84], row[70])), s));
            y.extend(support);
            y.extend(mid(84, 70));
            y.extend(velocity[i]);
            y.push(yaw[i] * s);
            y
        })
        .collect();
    let basic = smooth_rows(&inputs, 0.019 * hz);
    let model = group("free_arm");
    let mut out = [Vec::with_capacity(t.len()), Vec::with_capacity(t.len())];
    let mut x = Vec::with_capacity(97);
    let mut y = Vec::with_capacity(97);
    let layers =
        [("W0", "b0"), ("W1", "b1"), ("W2", "b2")].map(|(w, b)| (model.vec(w), model.vec(b)));
    let mean = model.vec("mean");
    let sd = model.vec("sd");
    let ty = model.vec("ty");
    let my = model.vec("my");
    for (i, &u) in t.iter().enumerate() {
        x.clear();
        x.extend_from_slice(&basic[i]);
        for dt in [-0.215, -0.108, 0.126, 0.279] {
            let loc = ((u + dt - t[0]) * hz).clamp(0., (t.len() - 1) as f64);
            let j = (loc as usize).min(t.len() - 2);
            for k in [0, 1, 4, 6, 7, 8, 9, 13, 14, 17, 18, 19, 23, 24, 25, 32] {
                x.push(mix(basic[j][k], basic[j + 1][k], loc - j as f64));
            }
        }
        for (k, v) in x.iter_mut().enumerate() {
            *v = ((*v - mean[k]) / sd[k]).clamp(-3.22, 3.22);
        }
        for (k, (w, b)) in layers.iter().enumerate() {
            y.clear();
            y.extend_from_slice(b);
            combine_into(&x, w, &mut y);
            if k < 2 {
                y.iter_mut().for_each(|u| *u = u.tanh());
            }
            std::mem::swap(&mut x, &mut y);
        }
        for k in 0..6 {
            x[k] = x[k] * ty[k] + my[k];
        }
        for (v, k) in out.iter_mut().zip([0, 3]) {
            v.push(mirrored(unit([x[k], x[k + 1], x[k + 2]])));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn align_arm(
    rows: &mut [Col],
    a: &Trip,
    t: &[f64],
    hz: f64,
    force: f64,
    power: f64,
    delay: f64,
    lift: f64,
) {
    let (p, r) = fk(rows);
    let mut prev = 0.;
    let h: Col = p
        .iter()
        .map(|row| {
            let pair = mix3(
                unit(sub(row[83], row[69])),
                unit(sub(row[33], row[7])),
                0.47,
            );
            let y = (-pair[2]).atan2(pair[0]);
            prev += wrap(y - prev);
            prev
        })
        .collect();
    let gain = (0.55 + 0.5 * force).clamp(0.57, 1.) * power;
    let weights: Col =
        a.t.iter()
            .zip(&a.u)
            .map(|(&v, &u)| smoother(v, -0.142, 0.253) * (1. - smoother(u, 0.534, 0.93)))
            .collect();
    for (j, s) in [(7, -1.), (33, 1.)] {
        let [mut up, mut down] = predict(&p, t, &h, s, hz).map(|v| {
            let sm = smooth3(&v, 0.06 * hz);
            t.iter()
                .map(|u| unit(interp3(u - delay, t, &sm)))
                .collect::<Vec<_>>()
        });
        for i in 0..t.len() {
            up[i][0] = s * (s * up[i][0]).max(0.061);
            let push = lift * weights[i] * (0.38 + 0.69 * force).min(1.);
            up[i][1] += push * (0.067 + 0.122 * up[i][0].abs());
            down[i][1] += push * (0.05 + 0.23 * ((-0.68 - down[i][1]).max(0.) + 0.02));
            let adjust = |k: usize, goal| {
                unit(mix3(
                    mv(&ry(-h[i]), unit(sub(p[i][k + 1], p[i][k]))),
                    unit(goal),
                    gain,
                ))
            };
            up[i] = adjust(j, up[i]);
            down[i] = adjust(j + 1, down[i]);
        }
        let mut target = world(t.len());
        assign(&mut target, j - 1, column(&r, j - 1));
        arm_vectors(
            &mut target,
            s,
            &h,
            &up,
            &down,
            &[0.],
            &[0.],
            &[0.15],
            &[0.],
            &[0.],
        );
        let slots = [j, j + 1].map(slot);
        for i in 0..t.len() {
            let w = weights[i] * 0.98;
            if w <= 0. {
                continue;
            }
            let first = blend(&r[i][j], &target[i][j], w);
            let second = blend(&r[i][j + 1], &target[i][j + 1], w);
            set_local(&mut rows[i], slots[0], mul_mat(&tr(&r[i][j - 1]), &first));
            set_local(&mut rows[i], slots[1], mul_mat(&tr(&first), &second));
        }
    }
}

pub(in crate::stride) fn reserve(rows: &mut [Col], hz: f64, active: impl Fn(usize) -> f64) {
    let (p, r) = fk(rows);
    let lateral: Vec<_> = p
        .iter()
        .map(|row| {
            let [x, _, z] = sub(row[33], row[7]);
            unit([x, 0., z])
        })
        .collect();
    for (j, l, s) in [(7, 69, -1.), (33, 83, 1.)] {
        let delta = scale(sub(rest(j + 6), rest(j + 2)), 1.24);
        let gaps: Col = p
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let offset = mv(&r[i][j + 2], delta);
                let leg = sub(row[l + 1], row[l]);
                let arm = sub(row[j + 2], row[l]);
                let a = active(i);
                let mut gap = 0_f64;
                for u in [0., 0.25, 0.5, 0.75, 1.] {
                    let y = add(arm, scale(offset, u));
                    let v = sub(y, scale(leg, (dot3(y, leg) / dot3(leg, leg)).clamp(0., 1.)));
                    let signed = dot3(v, lateral[i]) * s;
                    let miss = (a * a - (dot3(v, v) - signed * signed)).max(0.).sqrt() - signed;
                    gap = gap.max(miss.min(1.57 * (a + 0.007 - length(v)).max(0.)));
                }
                gap - 0.0004
            })
            .collect();
        let peak = smooth(&envelope(&gaps, hz * 0.138, 0.00072), hz * 0.036);
        let k = slot(j);
        for (i, row) in rows.iter_mut().enumerate() {
            let amp = (peak[i] * 1.252 / (p[i][j][1] - p[i][j + 2][1]).max(0.284)).clamp(0., 0.232)
                * ease(active(i), 0., 0.017);
            if amp > 0.00007 {
                let rot = expv(scale(unit(cross(lateral[i], EY)), amp * s));
                set_local(row, k, mul_mat(&tr(&r[i][j - 1]), &mul_mat(&rot, &r[i][j])));
            }
        }
    }
}

pub(in crate::stride) fn carry(
    rows: &mut [Col],
    t: &[f64],
    path: &[Vec3],
    catch: f64,
    hz: f64,
    right: bool,
    gain: f64,
) {
    let gate: Col = t
        .iter()
        .map(|u| smoother(u - catch, -0.397, -0.145) * (1. - smoother(u - catch, 0.246, 0.548)))
        .collect();
    let residual: Vec<_> = rows
        .iter()
        .zip(path)
        .map(|(row, &path)| {
            let mut p = path;
            if right {
                p[0] *= -1.;
            }
            sub([row[0], row[1], row[2]], p)
        })
        .collect();
    let risk = derivative(&residual, t)
        .iter()
        .zip(&gate)
        .map(|(&v, w)| length(v) * w)
        .fold(0., f64::max);
    let intensity = gain * ease(risk, 0.28, 0.72);
    if intensity == 0. {
        return;
    }
    let (p, mut r) = fk(rows);
    let mut shift: Vec<_> = smooth3(&residual, 0.071 * hz)
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let mut x = sub(v, residual[i]);
            x[1] = 0.;
            scale(x.map(|f| 0.031 * (f / 0.031).tanh()), intensity * gate[i])
        })
        .collect();
    let debt: Col = p
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let demand = |j: usize| {
                let d = sub(row[j], row[j + 2]);
                let cap = (leg() - 0.0022).max(length(d));
                let [x, y, z] = add(d, shift[i]);
                y - (cap * cap - x * x - z * z).max(0.002).sqrt()
            };
            demand(69).max(demand(83))
        })
        .collect();
    let payment = envelope(&debt, 0.042 * hz, 0.00034);
    let mut root = Vec::with_capacity(rows.len());
    for (i, row) in p.iter().enumerate() {
        shift[i][1] -= payment[i] * smoother(gate[i], 0.001, 0.166);
        root.push(add([rows[i][0], rows[i][1], rows[i][2]], shift[i]));
        for j in [69, 83] {
            let hk = sub(row[j + 1], row[j]);
            let target = row[j + 2];
            let ori = unit(sub(target, row[j]));
            let hip = add(row[j], shift[i]);
            let swivel = mv(
                &align(ori, unit(sub(target, hip))),
                sub(hk, scale(ori, dot3(ori, hk))),
            );
            let (knee, foot) = bend_chain(
                hip,
                target,
                unit(swivel),
                length(bone(j + 1)),
                length(bone(j + 2)),
            );
            r[i][j] = mul_mat(&align(hk, sub(knee, hip)), &r[i][j]);
            r[i][j + 1] = mul_mat(
                &align(sub(target, row[j + 1]), sub(foot, knee)),
                &r[i][j + 1],
            );
        }
    }
    let slots = [69, 70, 71, 83, 84, 85].map(slot);
    for ((row, next), w) in rows.iter_mut().zip(from_world(&root, &r)).zip(gate) {
        if w > 0. {
            row[..3].copy_from_slice(&next[..3]);
            for k in slots {
                row[k..k + 4].copy_from_slice(&next[k..k + 4]);
            }
        }
    }
}

fn lag(rows: &mut [Col], a: &Trip, catch: f64, right: bool, intensity: f64) {
    let t = &a.t;
    for (j, s) in [(7, -1.), (33, 1.)] {
        let main = (s > 0.) == right;
        let duration = if main { 0.135 } else { 0.07 } * intensity;
        for joint in [j, j + 1] {
            let k = slot(joint);
            let y: Col = rows
                .iter()
                .flat_map(|row| row[k..k + 4].iter().copied())
                .collect();
            let spline = Spline::new(t, &y, Ends::NotAKnot);
            for (row, &u) in rows.iter_mut().zip(t) {
                let phase = u - a.peak;
                let tail = u - catch;
                let gate = smoother(phase, -0.281, 0.103) * (1. - smoother(tail, 0.116, 0.782));
                let q = spline.eval(u - duration * gate);
                let quat = scipy_rot::from_quat([q[0], q[1], q[2], q[3]]);
                row[k..k + 4].copy_from_slice(&quat);
                if joint == j {
                    let impulse =
                        smoother(phase, -0.285, 0.035) * (1. - smoother(tail, 0.178, 0.597));
                    let angle =
                        (if main { 0.215 } else { 0.078 } * intensity * impulse).clamp(0., 0.24);
                    set_local(
                        row,
                        k,
                        mul_mat(&xyz(0., 0., s * angle), &scipy_rot::as_matrix(quat)),
                    );
                }
            }
        }
    }
}
