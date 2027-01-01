//! Re-anchor the ordinary stride on each approach, then blend a single
//! uninterrupted stair swing between the same two loaded footprints.
use super::super::{
    feet,
    signal::{sample, sample3},
    skill_route::Swing,
    state::{Channels, GroundContact},
    vectors::{add, ease, limit, mix, mix3, ry, smooth, smooth3, smoother, softplus, sub, turned},
    weights::group,
};
use super::{clock::Clock, envelope, model, step_clearance};

pub(super) fn indices(c: &Clock, side: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
    let origin = c.k[0];
    let offset = if side * c.foot[(-origin) as usize] > 0.0 {
        0.0
    } else {
        1.0
    };
    c.pass.iter().map(move |&clock| {
        let prev = ((clock - offset) * 0.5).floor() * 2.0 + offset;
        ((prev + 1.0 - origin) as usize, clock - prev - 1.0)
    })
}

pub(super) fn stair_foot(c: &Clock, v: &Channels, s: f64) -> Swing {
    let a = &c.a;
    let hz = a.p.hz;
    let run = c.run;
    let mut f = feet::foot_plan(a, s);
    let base = sample3(&c.pass, &f.anchor, &c.k);
    let angle = sample(&c.pass, &f.yaw, &c.k);
    let adjust: Vec<_> = c
        .anchor
        .iter()
        .zip(base)
        .map(|(&pos, base)| sub(pos, base))
        .collect();
    let keys = group("steps").text("keys");
    let columns = ["over", "freePitch", "Lfree", "loft"]
        .map(|key| keys.iter().position(|k| k == key).expect("stair channel"));
    let knee = &v[if s > 0.0 { "r_knee" } else { "l_knee" }];
    let pole = &v[if s > 0.0 { "r_pole" } else { "l_pole" }];
    let mut step = Vec::with_capacity(a.n());
    let mut progress = Vec::with_capacity(a.n());
    let mut explicit = Vec::with_capacity(a.n());
    let mut delta = Vec::with_capacity(a.n());
    let mut aim = Vec::with_capacity(a.n());
    let mut y_under = Vec::with_capacity(a.n());
    for (i, (k, u)) in indices(c, s).enumerate() {
        let (l, r) = (k - 1, k + 1);
        let (start, end) = (c.anchor[l], c.anchor[r]);
        let rise = end[1] - start[1];
        let [over, pitch, free, loft] = columns.map(|j| model::point(&c.phase[k], u, j));
        let amount = c.direction[k].max(c.direction[r]);
        let go = smoother(u, -0.54 - 0.192 * run, 0.502 + 0.18 * run);
        let pos =
            limit(over, -0.008, 1.014, 0.008) * ease(u, -0.58 - 0.16 * run, -0.178 - 0.09 * run);
        let pos = mix(
            go,
            mix(pos, 1.0, ease(u, 0.252 + 0.14 * run, 0.49 + 0.21 * run)),
            0.882,
        );
        let strike = ease(u, -0.522 - 0.205 * run, -0.193 - 0.074 * run)
            * (1.0 - ease(u, 0.228 + 0.102 * run, 0.479 + 0.224 * run));
        let soft = ease(u, -1.0, -0.686) * (1.0 - ease(u, 0.639, 0.974));
        let ang = limit(pitch, -0.23, 1.126, 0.017) * soft;
        let toe = limit(free, -0.129, 0.968, 0.023) * soft;
        let toe = ang + limit(toe - ang, -0.611, 0.164, 0.027);
        let yaw = mix(c.roll[l], c.roll[r], go);
        let (_, depth) = feet::rocker(&a.p, ang, toe);
        let shift = (0.008 + 0.014 * run) * strike;
        let desired = add(
            mix3(start, end, pos),
            turned(&ry(yaw), s * shift, 0.0, depth),
        );
        let flat = add(f.ank[i], mix3(adjust[l], adjust[r], go));
        let flat_yaw = f.yaw[i] + mix(c.roll[l] - angle[l], c.roll[r] - angle[r], go);
        let j = if u < 0.0 { l } else { r };
        let contact = c.direction[j - 1]
            .max(c.direction[j])
            .max(c.direction[j + 1]);
        let weight = mix(amount, contact, ease(u.abs(), 0.757, 0.989));
        f.ank[i] = mix3(flat, desired, weight);
        f.ank[i][1] = 0.0;
        f.yaw[i] = mix(flat_yaw, yaw, weight);
        f.p[i] = mix(f.p[i], ang, weight);
        f.toe[i] = mix(f.toe[i], toe, weight);
        let (h, z) = feet::rocker(&a.p, f.p[i], f.toe[i]);
        let mark = 0.009 + 0.004 * run;
        delta.push(if c.k[k] == -1.0 && c.sign > 0.0 {
            0.007 * softplus((f.ank[i][2] - end[2] - z - mark) / 0.007)
        } else if c.k[k] == c.n as f64 + 1.0 && c.sign < 0.0 {
            -0.007 * softplus((start[2] + z - f.ank[i][2] - mark) / 0.007)
        } else {
            0.0
        });
        let size = (rise.abs() / (2.0 * c.rs[k].abs()).max(0.063)).min(1.0);
        let loft = limit(loft, -0.002, 0.441, 0.003) * strike * (0.364 + 0.636 * size);
        let ground = mix(start[1], end[1], pos);
        f.lift[i] = mix(f.lift[i], loft, weight);
        aim.push(h + ground + f.lift[i]);
        y_under.push(ground - c.yhop[i]);
        f.lock[i] = mix(f.lock[i], 1.0 - strike, weight);
        step.push(c.k[l]);
        progress.push(mix(go, pos, amount));
        explicit.push(strike * amount);
        f.bend[i] = mix(
            f.bend[i],
            limit(knee[i], 0.171, 2.358, 0.014),
            0.923 * c.stair[i],
        );
        f.pole[i] = mix(
            f.pole[i],
            s * limit(pole[i], -0.106, 0.317, 0.02),
            0.601 * c.stair[i],
        );
    }
    for (ank, d) in f.ank.iter_mut().zip(smooth(&delta, 0.019 * hz)) {
        ank[2] -= d;
    }
    let risk = a
        .col(|i| step_clearance(c, f.ank[i], f.yaw[i], f.p[i], f.toe[i], 0.009) + 0.00118 - aim[i]);
    for (i, lift) in envelope(&risk, a.dt, 0.096 - 0.024 * run)
        .into_iter()
        .enumerate()
    {
        f.ank[i][1] = aim[i] + lift - c.yhop[i];
        f.lift[i] += lift;
    }
    f.ank = smooth3(&f.ank, 0.013 * hz);
    f.p = smooth(&f.p, 0.014 * hz);
    f.toe = smooth(&f.toe, 0.014 * hz);
    f.yaw = smooth(&f.yaw, 0.022 * hz);
    f.explicit = Some(explicit);
    let zero = || vec![0.0; a.n()];
    f.terrain = Some(GroundContact {
        relative_pitch: f.p.clone(),
        roughness: c.surround.clone(),
        gradient: zero(),
        flexion_keep: zero(),
        y_under,
        newbend: zero(),
    });
    Swing {
        foot: f,
        step,
        progress,
    }
}
