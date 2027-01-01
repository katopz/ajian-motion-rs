//! Ease into support at the near edge, then release into the outgoing stride.
use super::*;

pub(in crate::stride) fn hands(a: &mut Plan) {
    for s in [-1., 1.] {
        arm(a, s)
    }
}

fn arm(a: &mut Plan, s: f64) {
    let key = s > 0.;
    let w = if key { 35 } else { 9 };
    let j = w - 2;
    let (idx, n, p) = (a.idx, a.t.len(), &a.p);
    let hold = match (p.exchange, key, idx) {
        (true, true, _) => Some((0.211, 0.548)),
        (true, false, _) => Some((0.552, 0.726)),
        (_, true, _) => Some([(0.237, 0.649), (0.086, 0.675), (0.164, 0.642)][idx]),
        (_, false, 1) => Some((0.039, 0.243)),
        _ => None,
    };
    let (width, z) = if p.exchange {
        (
            if key { 0.192 } else { -0.182 },
            a.z + p.depth * if key { -0.352 } else { 0.413 },
        )
    } else if key {
        (
            [0.272, 0.238, 0.185][idx],
            a.z + [-0.004, 0.022, 0.025][idx],
        )
    } else {
        (
            -0.087,
            a.z - 0.032 - 0.019 * (1. - ease(p.height, 0.747, 0.944)),
        )
    };
    let mut alpha = vec![0.; n];
    let (mut goal, mut guide, mut hands) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for (i, r) in a.r.iter_mut().enumerate() {
        let fore = unit(mv(&r[j + 1], bone(w)));
        let neutral = reach::wrist_cap(s, fore, r[w], 0.494, 0.578, 0.325);
        if let Some((open, close)) = hold {
            let prior = add(a.root[i], reach::joint_offset(r, w));
            let center = add(prior, reach::center_shift(s, &r[w], 0.571, 0.015));
            let u = a.u[i];
            let sinus = (3.7 * u).sin();
            let anchor = [
                width + 0.006 * sinus * p.life,
                p.height + 0.009,
                z + 0.009 * ((center[2] - z) * 14.).tanh(),
            ];
            let shoulder = add(a.root[i], reach::joint_offset(r, j));
            let gap = length(sub(anchor, shoulder));
            let contact = window(u, open - 0.233, open + 0.019, close - 0.029, close + 0.236);
            alpha[i] =
                contact * (1. - 0.855 * ease(gap, if p.exchange { 0.463 } else { 0.441 }, 0.697));
            goal.push(anchor);
            hands.push(reach::hand_orientation(
                s,
                unit([s * 0.226, -0.426 + 0.083 * sinus, 1.]),
                [0., -1., -0.068],
            ));
            let desired = unit(mv(&r[j], bone(j + 1)));
            guide.push(if p.exchange && !key {
                add(scale(desired, 0.339), [-0.69, 0.029, -0.46])
            } else {
                add(desired, [0.234 * s, 0., -0.171])
            });
        }
        r[w] = neutral;
    }
    if hold.is_some() {
        alpha = smooth(&alpha, 0.022 * p.hz);
        reach::contact_with_limits(
            &a.root,
            &mut a.r,
            s,
            &goal,
            &hands,
            &guide,
            &alpha,
            0.588,
            &[0.964],
            0.329,
            false,
            0.287,
            0.009,
        );
    }
    let mid = a.col(|i| window(a.t[i], -0.417, -0.228, a.d + 0.18, a.d + 0.399));
    for (k, sigma) in [(j, 0.035), (j + 1, 0.042), (w, 0.041)] {
        a.regularize(k, sigma, &mid)
    }
    let mut hand = world(n);
    for (i, r) in a.r.iter_mut().enumerate() {
        let lower = unit(mv(&r[j + 1], bone(w)));
        r[w] = reach::wrist_cap(s, lower, r[w], 0.51, 0.579 + 0.344 * alpha[i], 0.317);
        hand[i][w] = r[w];
    }
    let swing = a.col(|i| window(a.t[i], -0.396, -0.071, a.d + 0.051, a.d + 0.389));
    let curl = a.col(|i| mix(0.53, 0.236, swing[i]) - 0.143 * alpha[i]);
    fingers(&mut hand, w, s, &curl);
    for k in w + 1..w + 16 {
        let parent = body().par[k] as usize;
        let local = |row: &[Mat3; 87]| mul_mat(&tr(&row[parent]), &row[k]);
        let src: Vec<_> = (0..n).map(|i| local(a.prior(i))).collect();
        let dst: Vec<_> = hand.iter().map(local).collect();
        for (row, m) in a.r.iter_mut().zip(combine_rot(&src, &dst, &swing)) {
            row[k] = mul_mat(&row[parent], &m)
        }
    }
}
