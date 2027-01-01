use super::*;

/// Compare each arm against the nearby cross section of the thigh, then
/// rotate all three arm segments together so the wrist pose stays intact.
pub(in crate::stride) fn pass_thigh(root: &[Vec3], r: &mut World, s: f64, alpha: &[f64], hz: f64) {
    let (j, ll) = if s < 0. { (7, 69) } else { (33, 83) };
    for _ in 0..2 {
        let mut need = vec![0_f64; r.len()];
        let mut direction = Vec::with_capacity(r.len());
        for (i, row) in r.iter().enumerate() {
            let point = |k| add(root[i], joint_offset(row, k));
            let hip = point(ll);
            let thigh = sub(point(ll + 1), hip);
            let elbow = point(j + 1);
            let hand = point(j + 2);
            let long = palm_directions(s, &row[j + 2]).0;
            let mid = add(hand, scale(long, 0.083));
            direction.push(sub(mid, point(j)));
            let points = [
                add(scale(elbow, 0.327), scale(hand, 0.673)),
                hand,
                mid,
                add(hand, scale(long, 0.141)),
            ];
            for (n, h) in points.into_iter().enumerate() {
                let prox = sub(h, hip);
                let u = ((prox[1] * thigh[1] + prox[2] * thigh[2])
                    / (thigh[1] * thigh[1] + thigh[2] * thigh[2]).max(0.003))
                .clamp(0., 1.);
                let diff = sub(h, add(hip, scale(thigh, u)));
                let dx = s * diff[0];
                let dy = (diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
                let size = 0.112 - 0.029 * u - 0.009 * n.abs_diff(1) as f64;
                let shift = (size * size - dy * dy).clamp(0., 1.).sqrt();
                need[i] = need[i].max(
                    (1. - ease(dy, size - 0.022, size + 0.031)) * (shift - dx + 0.008).max(0.),
                );
            }
        }
        let demand = envelope(&need, hz * 0.082, 0.003);
        let rot: Vec<_> = direction
            .iter()
            .enumerate()
            .map(|(i, &d)| align(d, add(d, scale(EX, (demand[i] * alpha[i]).min(0.212) * s))))
            .collect();
        for (row, rot) in r.iter_mut().zip(soften(&rot, 0.048 * hz)) {
            for mat in &mut row[j..=j + 2] {
                *mat = mul_mat(&rot, mat)
            }
        }
    }
}

fn brace(a: &Lower, root: &[Vec3], r: &mut World, s: f64, drop: &[f64]) {
    let ll = if s < 0. { 69 } else { 83 };
    let mut point = Vec::with_capacity(r.len());
    let mut grip = Vec::with_capacity(r.len());
    let mut guide = Vec::with_capacity(r.len());
    let mut on = Vec::with_capacity(r.len());
    let high = ease(a.level, 0.46, 0.661);
    for i in 0..r.len() {
        let thigh = add(root[i], joint_offset(&r[i], ll));
        let knee = add(root[i], joint_offset(&r[i], ll + 1));
        let (u, v, d) = (a.u[i], a.v[i], drop[i]);
        let shallow = ease(root[i][1], 0.454, 0.808);
        let (weight, frac) = if a.knee {
            (
                smoother(u, 0.276, 0.693) * (1. - smoother(v, 0.276, 0.671)),
                0.742 + 0.091 * d - 0.171 * shallow,
            )
        } else {
            (
                smoother(u, 0.191 + 0.037 * s, 0.619 + 0.034 * s)
                    * (1. - smoother(v, 0.314 + 0.034 * s, 0.787 + 0.031 * s))
                    * (1. - 0.71 * smoother(root[i][1], 0.689, 0.836)),
                0.767 + 0.066 * d - (0.248 + 0.081 * high) * shallow,
            )
        };
        let above = unit([
            s * (0.385 + 0.203 * d),
            0.915 - 0.118 * shallow,
            0.077 + 0.526 * shallow,
        ]);
        point.push(add(blend3(thigh, knee, frac), scale(above, 0.082)));
        let normal = unit(sub(scale(above, -1.), scale(EZ, 0.07)));
        let reach = unit([
            s * 0.072 - 0.042 * d,
            -0.663 - 0.42 * shallow,
            0.628 + 0.109 * d - 0.303 * shallow,
        ]);
        grip.push(hand_orientation(s, reach, normal));
        guide.push([s * (0.414 + 0.332 * d), -0.363, -0.443]);
        on.push(weight);
    }
    contact_arm(
        root, r, s, &point, &grip, &guide, &on, a.hz, 0.401, 0.43, 0.24, true,
    );
}

pub(super) fn solve(a: &Lower, root: &[Vec3], r: &mut World, link: &World) {
    let span = (0.732 + 0.268 * a.effort) * a.shoulder;
    for (s, name, j, ch) in [(-1., "left", 7, 9), (1., "right", 33, 15)] {
        let w = j + 2;
        let field = |tag: &str| {
            let xyz = ["x", "y", "z"].map(|axis| &a.f[&format!("{name}{tag}{axis}")]);
            (0..r.len())
                .map(|i| unit(xyz.map(|col| col[i])))
                .collect::<Vec<_>>()
        };
        let high = field("U");
        let fore = field("F");
        let delay = 0.041 * s + 0.034;
        let drop = a.shift(&a.load, delay);
        let swing = a.col(|i| bell(a.v[i] - 0.684 + 0.061 * s, 0.156));
        let bounce = a.col(|i| 0.097 * (3.77 * a.t[i] + s).sin() * a.life);
        let mut up = Vec::with_capacity(r.len());
        let mut down = Vec::with_capacity(r.len());
        for i in 0..r.len() {
            let (d, b) = (drop[i], swing[i]);
            let advance = bell(a.u[i] - 0.266 - 0.063 * s, 0.156);
            let (upper, lower, active) = if a.knee {
                (
                    [
                        s * (0.235 + 0.098 * advance + 0.093 * b),
                        -0.761 - 0.083 * d,
                        -0.058 + (0.164 * advance - 0.196 * b) * s - 0.208 * d,
                    ],
                    [
                        0.19 * s - 0.104 * s * d,
                        -0.681 + 0.325 * d,
                        0.22 + 0.309 * d + 0.166 * s * advance,
                    ],
                    0.377,
                )
            } else if a.hands == "ahead" {
                (
                    [
                        s * (0.12 + 0.047 * advance),
                        -0.316 + 0.192 * d - 0.166 * b,
                        0.743 * span + d * 0.224,
                    ],
                    [
                        -0.144 * s,
                        -0.063 + 0.129 * advance + 0.066 * d + bounce[i],
                        0.87 * span + 0.11 * d,
                    ],
                    0.122,
                )
            } else {
                (
                    [
                        s * (0.27 + 0.114 * d),
                        -0.837 + 0.082 * d,
                        0.221 * advance + 0.171 * d - 0.342 * b,
                    ],
                    [
                        s * (0.135 - 0.214 * d),
                        -0.489 + 0.187 * d,
                        0.335 + 0.423 * d - 0.228 * b,
                    ],
                    0.296,
                )
            };
            up.push(unit(add(
                blend3(unit(upper), high[i], active),
                scale(xyz_at(&a.breath[i], ch), 1.48),
            )));
            down.push(unit(add(
                blend3(unit(lower), fore[i], active),
                scale(xyz_at(&a.breath[i], ch + 3), 1.63),
            )));
        }
        let mut out = r.clone();
        arm_vectors(
            &mut out,
            s,
            &[0.],
            &up,
            &down,
            &[0.],
            &[0.],
            &[0.191],
            &[0.],
            &[0.],
        );
        let alpha = a.shift(&a.weight, delay);
        for (b, wob) in [(j, 0.), (j + 1, 0.044)] {
            let target = combine_rot(&joint(link, b), &joint(&out, b), &a.shift(&alpha, wob));
            place(r, b, soften(&target, a.hz * 0.031));
        }
        let prefer = if a.hands == "ahead" { 0.814 } else { 0.536 };
        let axis: Vec<_> = r.iter().map(|row| unit(mv(&row[j + 1], bone(w)))).collect();
        let rotations: Vec<_> = r
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let long = unit(add(sub(axis[i], scale(EY, 0.139)), scale(EX, 0.019 * s)));
                let palm = unit([-s * (1. - prefer), -prefer, -0.173 - bounce[i]]);
                mul_mat(&tr(&row[j + 1]), &hand_orientation(s, long, palm))
            })
            .collect();
        let mut weight = a.shift(&alpha, 0.077);
        for v in &mut weight {
            *v *= 0.869
        }
        attach(r, w, combine_rot(&local(link, w), &rotations, &weight));
        for (i, row) in r.iter_mut().enumerate() {
            row[w] = wrist_cap(s, axis[i], row[w], 0.481, 0.512, 0.258)
        }
        if a.hands == "brace" && (!a.knee || s < 0.) {
            brace(a, root, r, s, &drop)
        }
        let wrist = soften(&local(r, w), 0.041 * a.hz);
        for (bone, delay) in [(j, 0.027), (j + 1, 0.036)] {
            let q = soften(&joint(r, bone), a.hz * delay);
            place(r, bone, q)
        }
        for (row, q) in r.iter_mut().zip(wrist) {
            let axis = unit(mv(&row[j + 1], bone(w)));
            row[w] = wrist_cap(s, axis, mul_mat(&row[j + 1], &q), 0.418, 0.421, 0.238)
        }
        if a.hands == "free" || (a.hands == "brace" && a.knee && s > 0.) {
            let amount =
                a.col(|i| smoother(a.u[i], 0.046, 0.379) * (1. - smoother(a.v[i], 0.572, 0.954)));
            pass_thigh(root, r, s, &amount, a.hz)
        }
        pose::fingers(
            r,
            w,
            s,
            &a.col(|i| 0.322 - 0.192 * alpha[i] + 0.05 * swing[i]),
        );
    }
}
