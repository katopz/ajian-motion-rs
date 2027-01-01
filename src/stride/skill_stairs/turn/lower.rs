use super::*;

fn angle(m: &Mat3) -> f64 {
    let [x, y, z] = mv(m, EZ);
    (-y).atan2((x * x + z * z).sqrt())
}
fn heading(m: &Mat3, around: f64) -> f64 {
    let [x, _, z] = mv(m, EZ);
    around + wrap(x.atan2(z) - around)
}
impl Turn {
    fn foot(&self, s: f64, h: &[f64], [start, end]: [&Pass; 2], world: &Clock) -> action::Anchor {
        let t: Col = self
            .t
            .iter()
            .map(|&x| {
                if s < 0. {
                    x + 0.039
                        * self.brake.unwrap_or_default()
                        * pulse(x, -0.326, -0.206, -0.104, 0.132)
                } else {
                    x
                }
            })
            .collect();
        let lat = self.lat;
        let w = if self.double { 1. } else { 0.5 };
        let di = |pairs: &[(f64, f64)]| knot(&t, pairs, 0.027 * self.hz);
        let (az, pitch, x, z, y) = if s < 0. {
            (
                di(&[
                    (-0.375, -4.),
                    (-0.239, 13.),
                    (-0.074, 69.),
                    (0.095, 71.),
                    (0.203, 75.),
                    (0.303, 104.),
                    (0.407, 147.),
                    (0.539, 171.),
                ]),
                di(&[
                    (-0.303, 0.913),
                    (-0.199, 0.488),
                    (-0.083, 0.047),
                    (-0.026, 0.018),
                    (0.171, 0.024),
                    (0.271, 0.216),
                    (0.383, 0.661),
                    (0.429, 0.72),
                    (0.511, 0.476),
                    (0.61, 0.096),
                ]),
                di(&[
                    (-0.361, -lat - 0.068),
                    (-0.203, -lat - 0.041),
                    (-0.087, -lat + 0.008),
                    (0.262, -lat + 0.008),
                    (0.343, -lat + 0.033),
                    (0.427, -lat + 0.124),
                    (0.524, lat + 0.042),
                    (0.612, lat + 0.071),
                ]),
                di(&[
                    (-0.394, -3.61 * w),
                    (-0.286, -2.043 * w),
                    (-0.176, -0.573 * w),
                    (-0.081, -0.048),
                    (0.261, -0.048),
                    (0.344, -0.084),
                    (0.436, -0.757),
                    (0.514, -1.416),
                    (0.605, -1.848),
                ]),
                di(&[
                    (-0.34, -2.29 * w),
                    (-0.262, -0.232 * w),
                    (-0.195, 0.451),
                    (-0.091, 0.06),
                    (-0.056, 0.),
                    (0.297, 0.0),
                    (0.388, 0.246),
                    (0.433, 0.122),
                    (0.533, -0.938),
                    (0.617, -2.),
                ]),
            )
        } else {
            (
                di(&[
                    (-0.264, 5.),
                    (-0.164, 29.),
                    (0.0, 92.),
                    (0.122, 154.),
                    (0.163, 164.),
                    (0.32, 173.),
                    (0.412, 182.),
                    (0.525, 184.),
                ]),
                di(&[
                    (-0.267, 0.054),
                    (-0.207, 0.435),
                    (-0.144, 0.86),
                    (-0.059, 0.932),
                    (0.042, 0.465),
                    (0.142, 0.071),
                    (0.19, 0.017),
                    (0.351, 0.009),
                    (0.446, 0.003),
                ]),
                di(&[
                    (-0.258, -lat + 0.064),
                    (-0.181, -lat + 0.087),
                    (-0.063, -lat + 0.171),
                    (0.045, -lat + 0.21),
                    (0.151, lat + 0.012),
                    (0.261, lat + 0.012),
                    (0.437, lat - 0.072),
                ]),
                di(&[
                    (-0.27, -2.134 * w),
                    (-0.144, -1.687 * w),
                    (-0.032, -1.092 * w),
                    (0.071, -0.831),
                    (0.174, -0.953),
                    (0.253, -0.953),
                    (0.433, -0.835),
                ]),
                di(&[
                    (-0.264, -2. * w),
                    (-0.192, -1.688 * w),
                    (-0.096, -1.05 * w),
                    (-0.023, -0.505 * w),
                    (0.049, -0.602),
                    (0.137, -0.93),
                    (0.18, -1.),
                    (0.485, -1.),
                ]),
            )
        };
        let j = if s < 0. { 71 } else { 85 };
        let ip = nearest(&t, 0.439);
        let distal = sub(end.p[ip][j], self.here);
        let align = heading(&end.r[ip][j], PI);
        let mut anchor = action::Anchor::default();
        let mut gap = Col::with_capacity(t.len());
        for (i, &v) in t.iter().enumerate() {
            let az = az[i] * RAD;
            let p = pitch[i];
            let mut x = x[i];
            let mut z = self.tread * z[i];
            let mut floor = self.rise * y[i];
            let (enter, exit, toe) = if s < 0. {
                let off = sub(
                    turned(&ry(71. * RAD), 0., 0., 0.083),
                    turned(&ry(az), 0., 0., 0.083),
                );
                let loss = pulse(v, 0.14, 0.281, 0.331, 0.486);
                x += loss * off[0] + 0.074 * bump(v, 0.432, 0.071);
                z += loss * off[2];
                (
                    smoother(v, -0.371, -0.146),
                    smoother(v, 0.381, 0.637),
                    p * (1. - 0.887 * pulse(v, 0.144, 0.291, 0.319, 0.406)),
                )
            } else {
                let off = sub(
                    turned(&ry(align), 0., 0., 0.069),
                    turned(&ry(az), 0., 0., 0.069),
                );
                let sync = smoother(v, -0.055, 0.156);
                x = mix(x, distal[0] + off[0], sync);
                z = mix(z, distal[2] + off[2], sync);
                floor += 0.034 * bump(v, -0.128, 0.055);
                if !self.double {
                    z = z.min(-0.848 * self.tread);
                    floor -= 0.039 * bump(v, -0.064, 0.093);
                }
                (
                    if self.double {
                        smoother(v, -0.205, -0.06)
                    } else {
                        smoother(v, -0.161, 0.032)
                    },
                    smoother(v, 0.395, 0.513),
                    p * (0.172 + 0.828 * smoother(v, -0.179, -0.078)),
                )
            };
            let (heel, roll) = feet::rocker(&world.a.p, p, toe);
            let ank = add(
                add([x, floor + heel, z], self.here),
                turned(&ry(az), 0., 0., roll),
            );
            let between = |a, b, c| mix(mix(a, b, enter), c, exit);
            let ri = &start.r[i];
            let ro = &end.r[i];
            let yaw = between(heading(&ri[j], 0.), az, heading(&ro[j], PI));
            let p = between(angle(&ri[j]), p, angle(&ro[j]));
            let toe = between(angle(&ri[j + 1]), toe, angle(&ro[j + 1]));
            let pos = mix3(mix3(start.p[i][j], ank, enter), end.p[i][j], exit);
            gap.push(step_clearance(world, pos, yaw, p, toe, 0.0034) - pos[1] + 0.00036);
            let support = if s < 0. { 0.659 } else { 0.619 };
            anchor
                .pole
                .push(limit(wrap(yaw - h[i]) * support, -0.634, 0.676, 0.053) + s * 0.084);
            anchor.yaw.push(yaw);
            anchor.p.push(p);
            anchor.toe.push(toe);
            anchor.ank.push(pos);
        }
        let corr = action::envelope(&gap, self.hz * 0.061, 0.0017);
        for (i, &v) in t.iter().enumerate() {
            let mask = if self.fast {
                pulse(v, -0.473, -0.321, 0.53, 0.711)
            } else {
                pulse(v, -0.364, -0.219, 0.537, 0.715)
            };
            anchor.ank[i][1] += mask * corr[i];
        }
        anchor
    }
    pub(super) fn apply_lower(
        &self,
        root: &mut [Vec3],
        r: &mut World,
        h: &[f64],
        passes: [&Pass; 2],
        world: &Clock,
    ) {
        let feet = [-1., 1.].map(|s| self.foot(s, h, passes, world));
        let before = root.to_vec();
        action::legs_from_anchors(root, r, &feet, self.hz, 0.22, 0.057, Some(h));
        let (enter, exit): (Col, Col) = self
            .t
            .iter()
            .map(|&v| (smoother(v, -0.414, -0.218), smoother(v, 0.493, 0.731)))
            .unzip();
        for (i, p) in root.iter_mut().enumerate() {
            *p = mix3(before[i], *p, enter[i] * (1. - exit[i]));
        }
        for j in [69, 70, 71, 72, 83, 84, 85, 86] {
            let joint = |rows: &World| rows.iter().map(|row| row[j]).collect::<Vec<_>>();
            let step = combine_rot(&joint(&passes[0].r), &joint(r), &enter);
            let vals = combine_rot(&step, &joint(&passes[1].r), &exit);
            for (row, v) in r.iter_mut().zip(vals) {
                row[j] = v;
            }
        }
    }
}
