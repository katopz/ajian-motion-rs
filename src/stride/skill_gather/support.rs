//! Keep pickup and support contacts continuous while an instruction changes.
use super::*;

pub(super) fn transition(old: &Journey, new: &mut Journey, at: f64, width: f64) {
    let a = &mut new.body;
    let weight: Col = a.t.iter().map(|&t| smoother(t, at, at + width)).collect();
    // Holding-point coordinates change with finger shape. The old hand must
    // still own all positions up to and including the time of the decision.
    for f in &mut new.trips {
        if let Some(prev) = old
            .trips
            .iter()
            .find(|p| p.idx == f.idx && p.s == f.s && p.item.kind == f.item.kind)
        {
            for ((current, previous), &w) in f.shape.iter_mut().zip(&prev.shape).zip(&weight) {
                if w == 0. {
                    *current = *previous;
                    continue;
                }
                current.origin = mix3(previous.origin, current.origin, w);
                current.axis = unit(mix3(previous.axis, current.axis, w));
                for k in 0..15 {
                    current.digits[k] = mix3(previous.digits[k], current.digits[k], w);
                    current.spread[k] = mix3(previous.spread[k], current.spread[k], w);
                }
            }
        }
    }
    for (i, &w) in weight.iter().enumerate() {
        let prev = &old.body.r[i];
        if a.t[i] <= at {
            a.root[i] = old.body.root[i];
            a.r[i] = *prev;
            continue;
        }
        a.root[i] = mix3(old.body.root[i], a.root[i], w);
        let next = a.r[i];
        for &j in &body().ids {
            let k = body().par[j] as usize;
            let from = mul_mat(&tr(&prev[k]), &prev[j]);
            let to = mul_mat(&tr(&next[k]), &next[j]);
            a.r[i][j] = mul_mat(&a.r[i][k], &blend(&from, &to, w));
        }
    }
    a.changed |= old.body.changed;
    hands(new);
    if new.body.changed {
        keep_support(&mut new.body, at, width)
    }
}

fn keep_support(a: &mut Body, at: f64, width: f64) {
    let start = a.t.partition_point(|&t| t <= at);
    let end = a.t.partition_point(|&t| t < at + width);
    for j in [69, 83] {
        let mut points = Vec::with_capacity(end - start);
        let mut max_diff = 0_f64;
        for i in start..end {
            let r = &a.r[i];
            let hip = add(a.root[i], mv(&r[1], bone(j)));
            let knee = add(hip, mv(&r[j], bone(j + 1)));
            let foot = add(knee, mv(&r[j + 1], bone(j + 2)));
            let ankle = sub(a.body[i][j + 3], mv(&r[j + 2], bone(j + 3)));
            let diff = length(sub(ankle, foot));
            max_diff = max_diff.max(diff);
            points.push((i, hip, knee, foot, ankle, diff));
        }
        if max_diff < 0.00014 {
            continue;
        }
        for (i, hip, knee, foot, ankle, diff) in points {
            let axis = unit(sub(ankle, hip));
            let lever = sub(knee, hip);
            let pole = sub(lever, scale(axis, dot3(lever, axis)));
            let weight = ease(length(pole), 0.003, 0.024) * ease(diff, 0.000037, 0.000315);
            if weight <= 0.0001 {
                continue;
            }
            let (k, d) = bend_chain(hip, ankle, pole, length(bone(j + 1)), length(bone(j + 2)));
            for (index, orig, dest) in
                [(j, lever, sub(k, hip)), (j + 1, sub(foot, knee), sub(d, k))]
            {
                let delta = rotvec(&align(orig, dest));
                let safe = (0.208 / length(delta).max(0.001)).min(1.);
                a.r[i][index] = mul_mat(&expv(scale(delta, weight * safe)), &a.r[i][index]);
            }
        }
    }
}
