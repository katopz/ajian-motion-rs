use super::*;
pub(super) fn solve(a: &mut Climb) {
    let h = a.h;
    let p = a.period;
    let z = a.col(|i| a.e.root[i][2]);
    let dz = gradient_step(&z, 1. / a.hz);
    let entry = |t| interp(t, &a.t, &z);
    let v = |t| interp(t, &a.t, &dz);
    let y0 = interp3(-0.34, &a.t, &a.e.root)[1];
    for (i, &t) in a.t.iter().enumerate() {
        let [x, y, z] = a.field[i];
        let mut m = [
            0.914 * x,
            (a.u[i] + 1. + a.base) * h + y + 0.039 - (h - 0.299) * 0.226,
            0.67 * z - 0.111,
        ];
        let mut pre = smoother(t, -0.324, -0.18);
        if a.base > 0. {
            let g = 2. * h + 0.548;
            m[1] = mix(
                hermite(
                    t,
                    [-0.604, -0.429, -0.339, -0.24, 0.013, 0.103, 0.361],
                    [0.87, 0.764, 0.724, 0.85, g, g + 0.023, g + h * 0.794],
                    [0.126, -0.525, 0., 1.87, 0.252, 0.42, h / p],
                ),
                m[1],
                smoother(t, 0.038, 0.286),
            );
            pre = smoother(t, -0.548, -0.368);
            let launch = hermite(
                t,
                [-0.419, -0.217, -0.051, 0.054, 0.32],
                [entry(-0.419), -0.889, -0.429, -0.326, -0.379],
                [v(-0.419), 3.244, 1.752, 0., 0.],
            );
            m[2] = mix(
                mix(a.e.root[i][2], launch, smoother(t, -0.42, -0.317)),
                -0.359 + 0.59 * (z + 0.365),
                smoother(t, 0.107, 0.341),
            );
        } else {
            let c = hermite(
                t,
                [-0.33, -0.121, 0.065, 0.31],
                [entry(-0.33), -0.465, -0.324, -0.383],
                [v(-0.33), 1.49, 0., 0.],
            );
            m[2] = mix(m[2], c, swing(t, -0.363, -0.233, 0.104, 0.369));
            let b = 0.794 + 0.646 * (h - 0.30);
            let en = hermite(
                t,
                [-0.338, -0.194, -0.044, 0.061, 0.39],
                [y0, b - 0.042, b + 0.006, b + 0.039, h + 0.721],
                [-0.32, 0., 0.306, 0.339, h / p],
            );
            m[1] = mix(m[1], en, 1. - smoother(t, -0.042, 0.32));
        }
        let mut r = mix3(a.e.root[i], m, pre);
        if a.speed <= 1.84 {
            let b = 0.829 + 0.567 * (h - 0.296);
            let walk = hermite(
                t,
                [-0.535, -0.32, -0.111, 0.031, 0.32],
                [0.883, 0.856, b - 0.011, b + 0.003, h + 0.665],
                [-0.044, -0.18, 0., 0.228, 0.53],
            );
            r[1] = mix(
                a.e.root[i][1],
                mix(walk, m[1], smoother(t, -0.012, 0.317)),
                smoother(t, -0.543, -0.228),
            );
        } else if a.base == 0. {
            let start = -0.456;
            let law = hermite(
                t,
                [start, 0.054, 0.309],
                [entry(start), -0.33, -0.377],
                [v(start), 0., 0.],
            );
            r[2] = mix(r[2], law, swing(t, start, start + 0.116, 0.102, 0.316));
            let low = 0.789 + 0.49 * (h - 0.30);
            let soft = hermite(
                t,
                [start, -0.333, -0.186, 0.057, 0.271],
                [0.88, 0.845, low - 0.008, low + 0.042, h + 0.682],
                [0., -0.643, 0., 0.33, h / p],
            );
            r[1] = mix(r[1], soft, swing(t, -0.489, -0.267, -0.079, 0.182));
        }
        a.root[i] = r;
    }
    let start = (-p * 0.915).min(-0.462);
    let mz = interp3(0.435, &a.w, &a.l.root)[2];
    let rate = if a.exit >= 1.84 {
        interp(0.435, &a.w, &a.l.rate)
    } else {
        a.exit
    };
    let b = a.events[a.n - 2] - a.d - 0.079;
    let y = a.col(|i| a.root[i][1]);
    let init = interp(b, &a.w, &y);
    let vi = interp(b, &a.w, &gradient_step(&y, 1. / a.hz)).clamp(0.113, 1.017);
    let landing = a.height + 0.552;
    for (i, &w) in a.w.iter().enumerate() {
        let out_z = hermite(
            w,
            [start, -0.275, -0.099, 0.033, 0.435],
            [-0.365, -0.324, -0.178, 0.009, mz],
            [0., 0.389, 1.267, 1.399, rate],
        );
        let out_y = hermite(
            w,
            [b, b * 0.51, -0.024, 0.15, 0.439],
            [
                init,
                0.461 * init + 0.539 * landing - 0.013,
                landing,
                a.height + 0.694,
                a.height + 0.852,
            ],
            [
                vi,
                ((landing - init) / -b).clamp(0.294, 0.748),
                0.602,
                0.856,
                0.011,
            ],
        );
        let m = &mut a.root[i];
        m[2] = mix(m[2], out_z, smoother(w, start - 0.186, start + 0.178));
        m[1] = mix(m[1], out_y, smoother(w, b, b + 0.126));
        m[0] = mix(m[0], a.end_leg * 0.043, smoother(w, -0.312, 0.026));
        *m = mix3(*m, a.l.root[i], smoother(w, 0.171, 0.511));
    }
    for k in CORE {
        let mut prev = Vec::new();
        let mut out = Vec::new();
        let mut boost = Vec::new();
        let wrist = matches!(k, 9 | 35);
        for (i, &t) in a.t.iter().enumerate() {
            let w = a.w[i];
            let mut r = a.prior(i)[k];
            let mut m = a.raw[i][k];
            let b = if k <= 6 || k == 32 {
                let (ph, tilt, yaw) = match k {
                    1 => ([-0.339, 0.029, 0.098, 0.493], 0.291, 0.),
                    2 => ([-0.45, -0.016, 0.133, 0.484], 0.463, 0.),
                    3 => ([-0.486, -0.018, 0.128, 0.468], 0.385, 0.028),
                    4 => ([-0.606, -0.056, 0.072, 0.464], 0.258, 0.11),
                    5 => ([-0.719, -0.133, 0.018, 0.526], 0.139, 0.232),
                    _ => ([-0.476, -0.039, 0.126, 0.471], 0.349, 0.025),
                };
                let adv = swing(w, -0.779, -0.055, 0.057, 0.641);
                if matches!(k, 4 | 5) {
                    m = mul_mat(&xyz(-0.26 + 0.407 * adv, 0., 0.), &m)
                }
                m = mul_mat(
                    &mul_mat(
                        &ry(yaw * adv * a.departure),
                        &xyz(tilt * swing(w, -0.639, -0.132, -0.026, 0.448), 0., 0.),
                    ),
                    &m,
                );
                smoother(t, ph[0], ph[1]) * (1. - smoother(w, ph[2], ph[3]))
            } else if k <= 35 {
                (if a.speed <= 1.84 {
                    smoother(t, -0.696, -0.142)
                } else {
                    smoother(t, -0.429, -0.151)
                }) * (1. - smoother(w, -0.37, 0.057))
            } else {
                smoother(t, -0.36, -0.091) * (1. - smoother(w, 0.083, 0.395))
            };
            if wrist {
                r = mul_mat(&tr(&a.prior(i)[k - 1]), &r);
                m = mul_mat(&tr(&a.raw[i][k - 1]), &m)
            }
            prev.push(r);
            out.push(m);
            boost.push(b)
        }
        for (r, m) in
            a.r.iter_mut()
                .zip(soften(&combine_rot(&prev, &out, &boost), 0.023 * a.hz))
        {
            r[k] = if wrist { mul_mat(&r[k - 1], &m) } else { m }
        }
    }
    if !a.rail {
        lip(a)
    }
}
fn lip(a: &mut Climb) {
    let last = (a.n - 1) as f64;
    let prof = knot(
        &a.w,
        &[
            (-0.83, 1.),
            (-0.553, 0.898),
            (-0.147, 0.701),
            (0.103, 0.845),
            (0.427, 1.092),
        ],
        0.053 * a.hz,
    );
    for (i, &w) in a.w.iter().enumerate() {
        let ph = |l, r, x, y| smoother(a.u[i], last - l, last - r) * (1. - smoother(w, x, y));
        let prep = ph(4.05, 1.33, -0.348, 0.013);
        let lead = ph(3.57, 1.021, 0., 0.566);
        a.root[i][2] += 0.072 * prep;
        a.root[i][1] -= 0.035 * ph(3.59, 1.614, -0.307, 0.15) + 0.046 * lead;
        a.root[i][0] += (0.064 * prep - 0.071 * ph(2.948, 0.938, 0.106, 0.652)) * a.end_leg;
        let q = lead * prof[i];
        for (k, amount) in [
            (1, 0.837),
            (2, 1.128),
            (3, 0.928),
            (4, 0.611),
            (5, 0.44),
            (6, 0.956),
            (32, 0.956),
        ] {
            let mut bias = q * if k <= 3 { 0.11 } else { -0.064 } * a.end_leg;
            if matches!(k, 4 | 5) {
                bias += a.departure * 0.247 * swing(w, -0.468, 0.133, 0.195, 0.578)
            }
            a.r[i][k] = mul_mat(
                &mul_mat(
                    &ry(bias),
                    &xyz(
                        amount * q * if k <= 5 { 1. } else { 0.96 },
                        0.,
                        -0.071 * a.end_leg * lead,
                    ),
                ),
                &a.r[i][k],
            )
        }
    }
}
