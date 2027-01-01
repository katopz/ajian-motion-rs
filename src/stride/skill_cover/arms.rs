//! Free swing and a palm brace against the face of the wall.
use super::*;

fn rest(a: &Motion, s: f64, upper: &mut [Vec3], fore: &mut [Vec3]) {
    if a.quiet <= 0.0 || (s < 0.0 && a.p.brace) {
        return;
    }
    let inward = a.delay(&a.col(|i| a.frames[i].ease), 0.065 * s);
    let wrist = a.delay(&inward, 0.107);
    let leave = a.delay(&a.col(|i| a.frames[i].peek), 0.102 + 0.081 * s);
    let speed = a.delay(&a.col(|i| a.frames[i].early), -0.042 * s);
    let drop = if s < 0.0 { -0.077 } else { 0.081 };
    for (i, &t) in a.t.iter().enumerate() {
        let l = leave[i];
        let motion = speed[i] - l;
        let hold = smoother(t, a.out - 0.056, a.out + 0.426)
            * (1.0 - smoother(t, a.hide - 0.076, a.hide + 0.231));
        let (up, down) = if a.low {
            let extend = s * (0.129 * l - 0.27 * motion + 0.071 * hold);
            (
                [0.067 * s, -0.076 * motion, drop - 0.092 * l - extend],
                [
                    s * 0.081,
                    -0.218 - 0.318 * l - 0.352 * motion - 0.123 * hold + drop,
                    0.037 + 0.107 * l,
                ],
            )
        } else {
            let extend = s * (0.109 * l + 0.071 * motion + 0.067 * hold);
            (
                [0.062 * s, -0.077 * motion, -0.011 + 0.085 * motion + extend],
                [
                    s * 0.086,
                    -0.491 - 0.204 * motion + drop + 0.169 * l - 0.115 * hold,
                    0.011 + 0.029 * l,
                ],
            )
        };
        upper[i] = unit(add(upper[i], scale(up, inward[i])));
        fore[i] = unit(add(fore[i], scale(down, wrist[i])));
    }
}

fn free(a: &Motion, s: f64) -> World {
    let q = if s < 0.0 { 9 } else { 15 };
    let mut upper = Vec::with_capacity(a.t.len());
    let mut fore = Vec::with_capacity(a.t.len());
    for (f, y) in a.frames.iter().zip(&a.sway) {
        let (b, o) = (f.catch, f.palm);
        let up = [y[q], y[q + 1], y[q + 2]];
        let down = [y[q + 3], y[q + 4], y[q + 5]];
        if s > 0.0 && !a.low {
            upper.push(unit(add(
                [
                    0.208 + 0.077 * b,
                    -0.858 + 0.184 * b,
                    -0.318 + 0.176 * o + 0.126 * b,
                ],
                scale(up, 1.47),
            )));
            fore.push(unit(add(
                [
                    -0.209 - 0.002 * b,
                    0.239 - 0.129 * o + 0.112 * b,
                    0.684 + 0.194 * o,
                ],
                scale(down, 1.63),
            )));
        } else {
            upper.push(unit(add(
                [
                    s * (0.251 + 0.177 * b + 0.054 * o),
                    -0.821 + 0.168 * b - 0.043 * o,
                    0.027 + 0.114 * o + 0.122 * b - 0.219 * b * a.tilt * s,
                ],
                scale(up, 1.37),
            )));
            fore.push(unit(add(
                [
                    -s * (0.214 + 0.085 * b + 0.207 * o),
                    0.291 + 0.164 * o + 0.349 * b,
                    0.748 + 0.084 * o + 0.163 * b - if a.low { 0.183 * o } else { 0.0 },
                ],
                scale(down, 1.71),
            )));
        }
    }
    if !a.low {
        let tuck = a.col(|i| {
            if s < 0.0 {
                a.frames[i].withdraw
            } else {
                a.frames[i].rest
            }
        });
        let pulse = a.delay(
            &a.col(|i| a.frames[i].give),
            if s < 0.0 { 0.058 } else { 0.101 },
        );
        let back = a.delay(&tuck, if s < 0.0 { 0.097 } else { 0.141 });
        for (i, &p) in pulse.iter().enumerate() {
            upper[i] = unit(add(
                upper[i],
                [s * 0.143 * p, 0.0, 0.286 * p - 0.144 * tuck[i]],
            ));
            fore[i] = unit(add(fore[i], [-s * 0.451 * p, -0.603 * back[i], 0.111 * p]));
        }
    }
    rest(a, s, &mut upper, &mut fore);
    let h = a.col(|i| a.frames[i].heading - 0.156 - 0.283 * a.frames[i].palm);
    let mut tab = a.r.clone();
    action::arm_vectors(
        &mut tab,
        s,
        &h,
        &upper,
        &fore,
        &[0.086],
        &[0.107],
        &[0.341],
        &[0.0],
        &[0.0],
    );
    tab
}

fn brace(a: &mut Motion, curl: &mut [f64]) {
    let high = if a.low { a.p.height - 0.185 } else { 1.147 };
    let x = a.goal[0] - if a.low { -0.014 } else { 0.029 };
    let mut point = Vec::with_capacity(a.t.len());
    let mut grip = Vec::with_capacity(a.t.len());
    let mut guide = Vec::with_capacity(a.t.len());
    let mut weights = Vec::with_capacity(a.t.len());
    for (i, f) in a.frames.iter().enumerate() {
        let dt = a.t[i] - a.cut;
        let shoulder = add(a.root[i], reach::joint_offset(&a.r[i], 7));
        let (o, b) = (f.palm, f.catch);
        let center = add(shoulder, [-0.194 + 0.064 * b, 0.046 + 0.134 * b, 0.375]);
        let end = [x + 0.048 * o, high + 0.025 * o, -0.014];
        point.push(mix3(center, end, smoother(dt, -0.299, 0.173)));
        guide.push([-0.408, -0.778, -0.311 + 0.183 * o]);
        grip.push(reach::hand_orientation(
            -1.0,
            [-0.158 + 0.094 * o, 0.967, 0.104],
            [0.0, 0.015, 1.0],
        ));
        weights.push(smoother(dt, -0.458, 0.019) * (1.0 - f.withdraw));
        curl[i] = 0.322 - 0.209 * smoother(dt, -0.313, 0.038) + 0.037 * o + 0.156 * f.withdraw;
    }
    reach::contact_arm(
        &a.root, &mut a.r, -1.0, &point, &grip, &guide, &weights, a.p.hz, 0.394, 0.436, 0.198, true,
    );
}

fn local(tab: &World, w: usize) -> Vec<Mat3> {
    tab.iter()
        .map(|row| mul_mat(&tr(&row[w - 1]), &row[w]))
        .collect()
}

pub(super) fn place(a: &mut Motion) {
    let hz = a.p.hz;
    for (s, j) in [(-1.0, 7), (1.0, 33)] {
        let w = j + 2;
        let tab = free(a, s);
        let on = a.col(|i| smoother(a.t[i] - a.cut, -0.458 + 0.057 * s, 0.106 + 0.054 * s));
        for k in [j, j + 1] {
            let goal: Vec<_> = tab.iter().map(|r| r[k]).collect();
            a.blend(k, &goal, &a.delay(&on, 0.021 * (k - j) as f64), 0.0);
        }
        let start = local(&a.pre, w);
        let finish = local(&tab, w);
        let hand = action::combine_rot(&start, &finish, &a.delay(&on, 0.041));
        for (r, grip) in a.r.iter_mut().zip(hand) {
            r[w] = mul_mat(&r[j + 1], &grip);
        }
        let mut curl = a.col(|i| 0.385 + 0.076 * a.frames[i].catch - 0.093 * a.frames[i].palm);
        if s < 0.0 && a.p.brace {
            brace(a, &mut curl);
        }
        let hand = action::soften(&local(&a.r, w), 0.045 * hz);
        for k in [j, j + 1] {
            let smooth = action::soften(&a.joint(k), 0.043 * hz);
            for (row, m) in a.r.iter_mut().zip(smooth) {
                row[k] = m;
            }
        }
        for (i, r) in a.r.iter_mut().enumerate() {
            let axis = unit(mv(&r[j + 1], bone(w)));
            r[w] = reach::wrist_cap(s, axis, mul_mat(&r[j + 1], &hand[i]), 0.391, 0.429, 0.199);
            curl[i] = mix(0.343, curl[i], on[i]);
        }
        pose::fingers(&mut a.r, w, s, &curl);
    }
}
