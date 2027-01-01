//! Join the asymmetric rise to the first planted step of a moving stride.
use super::*;

struct Join<'a> {
    q: &'a Stride,
    dt: Col,
    progress: Col,
    off: Vec3,
    lateral: f64,
    rolling_start: f64,
    build: f64,
    transition: f64,
    speed: f64,
}
impl Join<'_> {
    fn rise(&self, i: usize, l: f64, h: f64) -> f64 {
        smoother(self.progress[i], l, h)
    }
    fn weights(&self, l: f64, h: f64) -> Col {
        self.progress.iter().map(|&x| smoother(x, l, h)).collect()
    }
    fn adjust(&self, i: usize) -> f64 {
        1. - smoother(self.dt[i], -0.18, 0.586)
    }
    fn root(&self, a: &Lower, root: &mut [Vec3], r: &mut World) {
        let dt = &self.dt;
        let mut target_z = Vec::with_capacity(root.len());
        for (i, row) in root.iter_mut().enumerate() {
            let target = add(
                self.q.root[i],
                sub(self.off, scale(EX, self.lateral * self.adjust(i) * 0.292)),
            );
            target_z.push(target[2]);
            let pos = self.rise(i, if a.knee { 0.424 } else { 0.596 }, 1.098);
            let mask = pos * (0.44 + 0.56 * ease(target[2] - row[2], -0.208, 0.079));
            row[2] = blend(row[2], target[2], mask);
            row[0] = blend(row[0], target[0], self.rise(i, 0.376, 1.119));
            row[1] = blend(row[1], target[1], self.rise(i, 0.638, 1.134));
        }
        if !a.knee {
            let start = (self.rolling_start - 0.094).min(-a.ascent * 0.716);
            let stop = 0.071;
            let z0 = interp(start, dt, &a.col(|i| root[i][2]));
            let z1 = interp(stop, dt, &target_z);
            let w1 = interp(stop, dt, &gradient(&target_z, &a.t));
            let drive = smooth(
                &a.col(|i| {
                    let u = (dt[i] - start) / (stop - start);
                    u * u * (3. - 2. * u) * (z1 - z0)
                        + z0
                        + (stop - start) * (u.powi(3) - u * u) * w1
                }),
                a.hz * 0.011,
            );
            for (i, row) in root.iter_mut().enumerate() {
                let push = smoother(dt[i], self.rolling_start - 0.184, 0.028);
                row[0] -= 0.053 * push * (1. - smoother(dt[i], -0.153, 0.262));
                let shift = smoother(dt[i], start - 0.135, start + 0.082)
                    * (1. - smoother(dt[i], stop - 0.051, stop + 0.127));
                row[2] = blend(row[2], drive[i], shift);
            }
        }
        if self.build > 0. {
            let start = (-0.491 * a.ascent).max(-0.462);
            let stop = 0.353;
            let z = a.col(|i| root[i][2]);
            let dz = gradient(&z, &a.t);
            let z0 = interp(start, dt, &z);
            let z1 = interp(stop, dt, &z);
            let v0 = interp(start, dt, &dz).clamp(0.092, 0.827);
            let v1 = interp(stop, dt, &dz).clamp(1.521, 2.738);
            for (i, row) in root.iter_mut().enumerate() {
                let d = dt[i];
                let u = (d - start) / (stop - start);
                let fitted = z0
                    + (z1 - z0) * u * u * (3. - 2. * u)
                    + (stop - start) * ((1. - u).powi(2) * u * v0 + u * u * (u - 1.) * v1);
                let gate = smoother(d, start - 0.092, start + 0.117)
                    * (1. - smoother(d, stop - 0.108, stop + 0.087));
                row[2] = mix(z[i], fitted, gate * self.build);
                let arc = smoother(d, start, -0.186) * (1. - smoother(d, 0.157, 0.472));
                row[1] -= 0.036 * self.build * arc;
                if a.knee {
                    row[1] -= 0.025 * self.build * bell(d + 0.004, 0.136)
                }
                r[i][1] = mul_mat(&tilt(self.q.h[i], 0.124 * self.build * arc), &r[i][1]);
            }
        }
    }

    fn anchor(&self, a: &Lower, old: &Anchor, k: usize) -> Anchor {
        let q = self.q;
        let foot = &q.feet[k];
        let stance = k == 0;
        let mut out = old.clone();
        let base = |i: usize| sub(old.ank[i], rolling(old.p[i], old.toe[i], old.yaw[i]));
        let aim = |i: usize| {
            let mut p = add(q.p[i][71 + 14 * k], self.off);
            if !stance {
                p[0] -= 0.414 * self.adjust(i) * self.lateral
            }
            p
        };
        let target = |i: usize| sub(aim(i), rolling(foot.p[i], foot.toe[i], foot.yaw[i]));
        let mut pivot = target(nearest(&self.dt, 0.141));
        let mut origin = base(0);
        pivot[1] = 0.;
        origin[1] = 0.;
        for (i, &d) in self.dt.iter().enumerate() {
            let w = if stance {
                smoother(d, -0.267, -0.039)
            } else if a.knee {
                self.rise(i, 0.587, 0.996)
            } else {
                smoother(d, self.rolling_start + 0.085, 0.019)
            };
            let mut p = blend(old.p[i], foot.p[i], w);
            let mut toe = blend(old.toe[i], foot.toe[i], w);
            let yaw = blend(old.yaw[i], foot.yaw[i], w);
            let mut pos = blend3(base(i), target(i), w);
            if !stance {
                let h = self.rise(i, 0.343, 0.686) * (1. - self.rise(i, 0.716, 0.948));
                let arc = if a.knee { 0.384 } else { 0.248 };
                pos[2] += arc * h * (aim(i)[2] - old.ank[i][2]) * (1. - w);
                pos[1] += h * if a.knee { 0.018 } else { 0.026 };
                if !a.knee {
                    let u = lin(d, self.rolling_start, 0.006);
                    let travel = smoother(u, 0.012, 0.974);
                    let air = (PI * u).sin().powi(2);
                    let path = add(
                        blend3(origin, pivot, travel),
                        scale([0.031, 0.057, -0.027], air),
                    );
                    pos = blend3(path, target(i), smoother(d, -0.029, 0.172));
                    let roll = 0.336 * bell(u - 0.289, 0.234) * smoother(u, 0., 0.212);
                    let first = blend(old.p[i], roll, smoother(u, 0., 0.39));
                    let last = blend(old.toe[i], 0.419 * roll, smoother(u, 0., 0.456));
                    p = blend(first, foot.p[i], smoother(u, 0.53, 0.918));
                    toe = blend(last, foot.toe[i], smoother(u, 0.53, 0.918));
                }
            }
            out.ank[i] = add(pos, rolling(p, toe, yaw));
            out.p[i] = p;
            out.toe[i] = toe;
            out.yaw[i] = yaw;
            out.pole[i] = blend(old.pole[i], q.h[i] + foot.pole[i], w);
            if let Some(axis) = &mut out.custom_pole {
                axis[i] = unit(blend3(axis[i], mv(&ry(out.pole[i]), EZ), w))
            }
        }
        out
    }

    fn arms(&self, a: &Lower, r: &mut World, warm: &World) {
        let q = self.q;
        let hand = self.weights(0.36, 1.086);
        for j in [7, 33] {
            for (b, delay) in [(j, -0.092), (j + 1, -0.036)] {
                let y = combine_rot(
                    &joint(r, b),
                    &joint(&q.r, b),
                    &self.weights(0.386 + delay, 0.973 + delay),
                );
                place(r, b, y);
            }
            for b in j + 2..j + 18 {
                attach(r, b, combine_rot(&local(warm, b), &local(&q.r, b), &hand))
            }
        }
        let intent = ease(self.speed, 1.33, 3.683);
        for (i, row) in r.iter_mut().enumerate() {
            let d = self.dt[i];
            let launch =
                self.rise(i, 0.376, 0.839) * (1. - smoother(d, 0.139, self.transition + 0.194));
            let lift = launch * (0.041 + 0.258 * intent)
                + 0.167
                    * self.build
                    * self.rise(i, 0.427, 0.736)
                    * (1. - smoother(d, 0.128, 0.463));
            for (j, gain) in [
                (2, 1.247),
                (3, 0.978),
                (4, 0.53),
                (5, 0.242),
                (6, 1.001),
                (32, 1.001),
            ] {
                row[j] = mul_mat(&tilt(q.h[i], lift * gain), &row[j]);
            }
        }
        let relief = a.col(|i| {
            intent * smoother(self.dt[i], -0.069, 0.091) * (1. - smoother(self.dt[i], 0.683, 1.061))
        });
        let advance = a
            .col(|i| intent * self.rise(i, 0.40, 0.87) * (1. - smoother(self.dt[i], 0.065, 0.556)));
        let before = r.clone();
        for (j, amount) in [(7, 0.734), (33, 0.531)] {
            for k in [j, j + 1] {
                let x = joint(r, k);
                place(r, k, combine_rot(&x, &soften(&x, a.hz * 0.045), &relief));
            }
            for k in j + 2..j + 18 {
                attach(r, k, local(&before, k))
            }
            for (i, row) in r.iter_mut().enumerate() {
                let theta = -advance[i] * (amount - 0.042 * (2. * PI * q.phase[i]).cos());
                let m = tilt(q.h[i], theta);
                for x in &mut row[j + 1..j + 18] {
                    *x = mul_mat(&m, x)
                }
            }
        }
    }
}

fn tilt(h: f64, x: f64) -> Mat3 {
    mul_mat(&mul_mat(&ry(h), &xyz(x, 0., 0.)), &ry(-h))
}

pub(super) fn forward(
    a: &mut Lower,
    root: &mut [Vec3],
    r: &mut World,
    anchors: [Anchor; 2],
) -> Result<(), AjianError> {
    let first = a.rise + a.ascent * if a.knee { 0.933 } else { 0.996 };
    let now = (first * a.hz).round_ties_even() / a.hz;
    let dt = a.col(|i| a.t[i] - now);
    let angle =
        field(a.cfg, "distance_turn", 0.) * if a.cfg["lead_right"] == true { -1. } else { 1. };
    let speed = field(a.cfg, "speed", 1.375);
    let warm = (0.329 * speed + 0.743).clamp(0.921, 1.59);
    let transition = (0.279 * (speed - warm).abs() + 0.291).max(0.628);
    let pace = [
        [-0.293, warm],
        [0.01, warm],
        [0.382 * transition, 0.455 * speed + 0.545 * warm],
        [transition, speed],
    ];
    let heading = [
        [-0.24, 0.],
        [0.36, 0.433 * angle],
        [(field(a.cfg, "after", 2.39) - 0.026).min(1.261), angle],
    ];
    let q = stride_at(
        &dt,
        0.004,
        warm,
        a.hz,
        a.seed + 1731,
        &heading,
        &pace,
        a.shoulder,
        a.life,
        &[],
    )?;
    let index = nearest(&dt, -0.203);
    let mut off = sub(anchors[0].ank[index], q.p[index][71]);
    off[1] = 0.;
    let join = Join {
        q: &q,
        dt,
        off,
        progress: a.col(|i| (a.t[i] - a.rise) / a.ascent),
        lateral: (a.width * 0.5 - 0.054).clamp(0.006, 0.127),
        rolling_start: if a.knee {
            (-a.ascent * 0.585).clamp(-0.607, -0.469)
        } else {
            (-a.ascent * 0.501).clamp(-0.532, -0.347)
        },
        build: ease(speed, 1.938, 3.453),
        transition,
        speed,
    };
    let warm = r.clone();
    let initial = root.to_vec();
    join.root(a, root, r);
    for j in BACK {
        let early = match j {
            4 | 5 => 0.205,
            1 => 0.,
            _ => 0.114,
        };
        let y = combine_rot(
            &joint(r, j),
            &joint(&q.r, j),
            &join.weights(0.496 - early, 1.111 - early),
        );
        place(r, j, y)
    }
    let feet = [0, 1].map(|k| join.anchor(a, &anchors[k], k));
    legs_from_anchors(root, r, &feet, a.hz, 0.118, 0.069, None);
    let release = join.weights(0.192, 0.369);
    let steady = join.weights(1.113, 1.601);
    for (i, row) in root.iter_mut().enumerate() {
        *row = blend3(
            blend3(initial[i], *row, release[i]),
            add(q.root[i], off),
            steady[i],
        );
    }
    for j in LEGS {
        let first = combine_rot(&joint(&warm, j), &joint(r, j), &release);
        place(r, j, combine_rot(&first, &joint(&q.r, j), &steady));
    }
    join.arms(a, r, &warm);
    a.events.pop();
    a.events.push(json!(["第一步", now]));
    a.events.push(json!([
        "接上步态",
        a.t[a.t.len() - 1].min(now + transition)
    ]));
    Ok(())
}
