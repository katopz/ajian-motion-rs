use super::*;

fn steering(t: &[f64]) -> Channels {
    let g = group("step_reverse");
    let rows: Vec<_> = t
        .iter()
        .map(|&v| {
            let x = ((v - 0.138) / 0.66).clamp(-1., 1.);
            let mut b = [1.; 8];
            b[1] = x;
            for j in 2..8 {
                b[j] = 2. * x * b[j - 1] - b[j - 2];
            }
            combine(&b, g.vec("coeff"))
        })
        .collect();
    Channels::from_rows(g.text("labels"), &rows)
}
impl Turn {
    pub(super) fn motion(&self, start: &Pass, end: &Pass) -> (Vec<Vec3>, World, Col) {
        let t = &self.t;
        let at = steering(t);
        let yaw = |key: &str, a, b, s| {
            let u: Col = t
                .iter()
                .zip(&at[key])
                .map(|(&v, &c)| {
                    mix(
                        smoother(v, a, b) * PI,
                        limit(c, -0.02, PI + 0.023, 0.031),
                        s,
                    )
                })
                .collect();
            smooth(&u, 0.023 * self.hz)
        };
        let pelvic = yaw("hips", -0.242, 0.522, 0.652);
        let chest = yaw("ribs", -0.261, 0.50, 0.707);
        let eye = yaw("look", -0.292, 0.409, 0.73);
        let (rise, lat, width) = (self.rise, self.lat, self.tread / 0.317);
        let di = |pairs: &[(f64, f64)]| knot(t, pairs, 0.037 * self.hz);
        let x = di(&[
            (-0.488, -lat),
            (-0.31, -lat + 0.009),
            (-0.125, -lat - 0.012),
            (0.064, -lat - 0.003),
            (0.196, -0.046),
            (0.323, -0.008),
            (0.462, lat - 0.019),
            (0.64, lat + 0.017),
        ]);
        let y = di(&[
            (-0.51, 0.808 - 4. * rise),
            (-0.26, 0.821 - 2. * rise),
            (-0.09, 0.604),
            (0.056, 0.556),
            (0.172, 0.576),
            (0.292, 0.604),
            (0.445, 0.831 - rise),
            (0.68, 0.833 - 2. * rise),
        ]);
        let z = if self.double {
            di(&[
                (-0.48, -1.14),
                (-0.268, -0.614),
                (-0.121, -0.359),
                (0.029, -0.242),
                (0.143, -0.208),
                (0.25, -0.226),
                (0.442, -0.319),
                (0.681, -0.629),
            ])
        } else {
            di(&[
                (-0.54, -0.778),
                (-0.381, -0.546),
                (-0.249, -0.397),
                (-0.142, -0.307),
                (-0.013, -0.247),
                (0.143, -0.203),
                (0.25, -0.221),
                (0.442, -0.319),
                (0.681, -0.629),
            ])
        };
        let q = di(&[
            (-0.46, 0.33),
            (-0.239, 0.29),
            (-0.118, 0.231),
            (0.02, 0.274),
            (0.115, 0.36),
            (0.24, 0.442),
            (0.33, 0.453),
            (0.449, 0.368),
            (0.644, 0.295),
        ]);
        let side = di(&[
            (-0.359, 0.0),
            (-0.101, -0.074),
            (0.071, -0.107),
            (0.198, -0.034),
            (0.343, 0.013),
            (0.59, 0.032),
        ]);
        let slope = di(&[
            (-0.377, 0.0),
            (-0.13, 0.12),
            (0.093, 0.164),
            (0.239, 0.06),
            (0.449, -0.056),
            (0.674, 0.0),
        ]);
        let view = di(&[
            (-0.368, 0.15),
            (-0.093, 0.139),
            (0.072, 0.217),
            (0.226, 0.379),
            (0.44, 0.433),
            (0.618, 0.379),
        ]);
        let mut root = Vec::with_capacity(t.len());
        let mut r = World::with_capacity(t.len());
        for (i, &v) in t.iter().enumerate() {
            let mut center = add(self.here, [x[i], y[i], width * z[i]]);
            if !self.double {
                center[1] += rise * (1. - smoother(v, -0.289, -0.063));
            }
            let sign = pulse(v, -0.197, -0.046, 0.346, 0.532);
            let reversal = limit(at["z"][i] * 0.52, -0.514, 0., 0.012);
            center[2] += sign * 0.331 * (self.here[2] - 0.199 * width + reversal - center[2]);
            center[1] += sign * 0.126 * (self.here[1] + 0.556 + at["y"][i] - center[1]);
            let approach = mix3(start.p[i][1], center, smoother(v, -0.356, -0.129));
            root.push(mix3(approach, end.p[i][1], smoother(v, 0.294, 0.543)));
            let lean = mix(q[i], limit(at["pitch"][i], 0.162, 0.566, 0.027), 0.286);
            let mut frame = action::spine(
                pelvic[i],
                lean,
                0.667 * lean - 0.043,
                0.,
                (chest[i] - pelvic[i]) / 0.942,
                -side[i] * 0.49,
                slope[i],
                side[i],
                view[i],
                eye[i] - pelvic[i],
                -0.14 * slope[i],
                0.105,
            );
            frame[4] = mul_mat(
                &ry(0.53 * chest[i] + 0.47 * eye[i]),
                &xyz(0.68 * lean + 0.187, 0., 0.38 * slope[i]),
            );
            r.push(frame);
        }
        let curl: Col = t
            .iter()
            .map(|&v| 0.484 - 0.15 * bump(v, 0.172, 0.211))
            .collect();
        for (s, lab) in [(-1., "outer"), (1., "inner")] {
            let part = |key: &str| {
                let [x, y, z] = ["x", "y", "z"].map(|c| &at[format!("{lab}{key}{c}").as_str()]);
                move |i: usize| unit([x[i], y[i], z[i]])
            };
            let upper = part("high");
            let fore = part("low");
            let (ua, fa) = if s < 0. {
                (
                    di(&[
                        (-0.39, 0.19),
                        (-0.228, -0.48),
                        (0.056, -0.63),
                        (0.174, -0.29),
                        (0.302, -0.432),
                        (0.45, -0.87),
                        (0.643, 0.158),
                    ]),
                    di(&[
                        (-0.34, 1.62),
                        (-0.16, 0.66),
                        (0.043, 0.54),
                        (0.174, 1.01),
                        (0.35, 0.62),
                        (0.456, 0.61),
                        (0.62, 1.46),
                    ]),
                )
            } else {
                (
                    di(&[
                        (-0.35, -0.72),
                        (-0.13, 0.052),
                        (0.014, -0.192),
                        (0.127, -0.989),
                        (0.229, -1.16),
                        (0.348, -0.61),
                        (0.46, 0.216),
                        (0.626, -0.72),
                    ]),
                    di(&[
                        (-0.39, 0.69),
                        (-0.181, 1.47),
                        (0.024, 1.083),
                        (0.16, -0.067),
                        (0.306, 0.051),
                        (0.458, 1.546),
                        (0.64, 0.58),
                    ]),
                )
            };
            let (up, lo): (Vec<_>, Vec<_>) = t
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let reach = if s < 0. {
                        0.252 + 0.477 * bump(v, -0.04, 0.182)
                    } else {
                        0.272 + 0.454 * bump(v, 0.227, 0.214)
                    };
                    (
                        unit(mix3(pose::ray(ua[i], s * reach), upper(i), 0.36)),
                        unit(mix3(
                            pose::ray(fa[i], s * (0.476 * reach - 0.142)),
                            fore(i),
                            0.384,
                        )),
                    )
                })
                .unzip();
            action::arm_vectors(
                &mut r,
                s,
                &chest,
                &up,
                &lo,
                &[-0.064],
                &[-0.198],
                &curl,
                &[0.],
                &[0.],
            );
        }
        self.join(&mut r, start, end, &pelvic);
        let mut h = Col::with_capacity(t.len());
        let mut last = 0.;
        for row in &r {
            let [x, _, z] = mv(&row[1], EX);
            let raw = (-z).atan2(x);
            last += wrap(raw - last);
            h.push(last);
        }
        (root, r, h)
    }
    // Interpolate local rotations to avoid coupling fingers to the half-turn.
    fn join(&self, r: &mut World, start: &Pass, end: &Pass, pelvic: &[f64]) {
        let weights = [
            (-0.578, -0.213, 0.31, 0.752),
            (-0.44, -0.066, 0.27, 0.695),
            (-0.372, -0.039, 0.226, 0.626),
        ]
        .map(|(a, b, c, d)| {
            self.t
                .iter()
                .map(|&v| (smoother(v, a, b), smoother(v, c, d)))
                .unzip::<_, _, Col, Col>()
        });
        let mut solved = vec![[crate::rig::IDENTITY; 87]; r.len()];
        for j in body().ids {
            if j >= 69 {
                continue;
            }
            let l = body().par[j] as usize;
            let (w0, w1) = &weights[match j {
                4 | 5 => 0,
                1..=3 => 1,
                _ => 2,
            }];
            let local = |world: &World| -> Vec<Mat3> {
                world
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        let v = mul_mat(&tr(&row[l]), &row[j]);
                        if j == 1 {
                            mul_mat(&ry(-pelvic[i]), &v)
                        } else {
                            v
                        }
                    })
                    .collect()
            };
            let step = combine_rot(&local(&start.r), &local(r), w0);
            let vals = combine_rot(&step, &local(&end.r), w1);
            for (i, row) in solved.iter_mut().enumerate() {
                row[j] = if j == 1 {
                    mul_mat(&ry(pelvic[i]), &vals[i])
                } else {
                    mul_mat(&row[l], &vals[i])
                };
            }
        }
        *r = solved;
    }
}
