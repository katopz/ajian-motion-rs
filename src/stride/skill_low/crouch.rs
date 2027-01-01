//! Keep the cyclic stride running while changing support height.
use super::*;

struct Moving {
    t: Col,
    u: Col,
    v: Col,
    hz: f64,
    load: Col,
    q: Stride,
    field: Vec<Col>,
    sway: Vec<Col>,
    level: f64,
    speed: f64,
    start: f64,
    stop: f64,
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let p = |k, d| field(cfg, k, d);
    let hz = p("hz", 60.);
    let seed = cfg["seed"].as_u64().unwrap_or(924);
    let life = p("life", 0.845);
    let mut rng = Generator::from_seed(seed + 763);
    let speed = p("low_speed", 1.177);
    let sequence = cfg["sequence"].as_str().unwrap_or("both");
    let down = matches!(sequence, "down" | "both");
    let up = matches!(sequence, "up" | "both");
    let v0 = if down { p("speed", 1.364) } else { speed };
    let v1 = if up { p("exit_speed", 1.637) } else { speed };
    let level = p("level", 0.583);
    let tempo = p("tempo", 1.);
    let after = p("after", 1.782);
    let low_time = p("low_time", 2.162);
    let begin =
        (0.773 + 0.196 * (v0 - speed).max(0.) + 0.19 * ease(0.68 - level, 0., 0.17)) / tempo;
    let end = (0.796 + 0.184 * (v1 - speed).max(0.) + 0.174 * ease(0.68 - level, 0., 0.17)) / tempo;
    let a0 = if down {
        p("before", 1.403)
    } else {
        -begin - 0.17
    };
    let a1 = a0 + begin;
    let hold = if down { a1 } else { 0. } + low_time;
    let b0 = hold + if up { 0. } else { after + 1. };
    let b1 = b0 + end;
    let duration = if up { b1 + after } else { hold };
    if !(0.3..=90.).contains(&duration) || !(30.0..=120.0).contains(&hz) {
        return refuse("Invalid low walking clock");
    }
    let t = clock(duration, hz);
    let count = t.len();
    let u: Col = t.iter().map(|&x| lin(x, a0, a1)).collect();
    let v: Col = t.iter().map(|&x| lin(x, b0, b1)).collect();
    let latent = style(&mut rng, 0.197, life);
    let progress = |up, d, grid: &[f64]| {
        let row = query(
            fields::Task::Moving(speed),
            up,
            level,
            d / 2.064,
            grid,
            &latent,
        );
        soft_shape(&row["progress"], grid, up, hz)
    };
    let fall = if down {
        progress(false, begin, &u)
    } else {
        vec![1.; count]
    };
    let rise = if up {
        progress(true, end, &v)
    } else {
        vec![0.; count]
    };
    let load = fall.iter().zip(&rise).map(|(x, y)| x * (1. - y)).collect();
    let last_time = t[count - 1];
    let center = if down {
        0.5 * (a0 + a1)
    } else if up {
        0.5 * (b0 + b1)
    } else {
        last_time * 0.5
    };
    let origin = t[nearest(&t, center)];
    let first = (a1 - 0.961).max(0.);
    let last = last_time.min(b0 + 0.686);
    let bend = first + 0.54 * (last - first);
    let turn = p("turn", 0.);
    let path = [
        [first - origin, 0.],
        [bend - origin, 0.573 * turn],
        [last - origin, turn],
    ];
    let keys = [
        [a0 - 0.182 - origin, v0],
        [a1 - 0.127 - origin, speed],
        [b0 + 0.118 - origin, speed],
        [b1 + 0.151 - origin, v1],
    ];
    let period = fields::period(speed, level) / p("cadence", 1.);
    let model = super::super::phase::phase_model(false);
    let cadence = ((120. / period) / model.tempo(model.clip(speed))).clamp(0.836, 1.237);
    let walk = [
        [a0 - 0.103 - origin, 1.],
        [a1 + 0.019 - origin, cadence],
        [b0 - 0.169 - origin, cadence],
        [b1 + 0.083 - origin, 1.],
    ];
    let phase = if cfg["first_right"] == false {
        0.558
    } else {
        0.058
    };
    let arm = p("arm", 1.);
    let relative: Col = t.iter().map(|x| x - origin).collect();
    let mut q = stride_at(
        &relative,
        phase,
        v0,
        hz,
        seed,
        &path,
        &keys,
        arm,
        life,
        &walk[usize::from(!down)..4 - usize::from(!up)],
    )?;
    let offset = q.path[0];
    for i in 0..count {
        q.path[i] = sub(q.path[i], offset);
        q.root[i] = sub(q.root[i], offset);
        for pos in &mut q.p[i] {
            *pos = sub(*pos, offset)
        }
    }
    let field = fields::cycle(
        &q.phase.iter().map(|x| x + 0.034).collect::<Col>(),
        speed,
        level,
        Some(&style(&mut rng, 0.213, life)),
    );
    let sway = sway_low(&t, seed, p("low_life", 0.) * life);
    let mut events = vec![];
    if down {
        events.extend([json!(["准备低身", a0]), json!(["低姿移动", a1])])
    }
    if up {
        events.extend([json!(["边走边起", b0]), json!(["继续移动", b1])])
    }
    if events.is_empty() {
        events.extend([json!(["低姿移动", 0.]), json!(["方向调整", bend])])
    }
    let a = Moving {
        t,
        u,
        v,
        hz,
        load,
        q,
        field,
        sway,
        level,
        speed,
        start: a0,
        stop: b1,
    };
    let mut r = a.q.r.clone();
    let mut root = a.carry(&mut r, p("pitch", 0.), p("gaze", 0.));
    a.feet(&mut r, &mut root);
    a.arms(&mut r, arm);
    Ok(Response {
        rows: from_world(&root, &r),
        events: Value::Array(events),
        props: json!({}),
    })
}

impl Moving {
    fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }
    fn alpha(&self, d: f64) -> Col {
        shifted(&self.t, &self.load, d)
    }
    fn carry(&self, r: &mut World, pitch: f64, gaze: f64) -> Vec<Vec3> {
        let q = &self.q;
        let mean = self.field.iter().map(|x| x[0]).sum::<f64>() / r.len() as f64;
        let swing = gradient(&q.h, &self.t);
        let wh = (0.674 - self.level) / 0.178;
        let mut root = Vec::with_capacity(r.len());
        let mut back = Vec::with_capacity(r.len());
        for i in 0..r.len() {
            let h = q.h[i];
            let phase = q.phase[i];
            let f = &self.field[i];
            let m = &self.sway[i];
            let later = interp(self.t[i] + 0.177, &self.t, &q.h) - h;
            let lurch = bell(self.u[i] - 0.494, 0.247);
            let spring = bell(self.v[i] - 0.268, 0.181);
            let posture = limit(
                0.516 * f[3] + 0.484 * (0.953 + 0.116 * wh),
                0.694,
                1.172,
                0.015,
            );
            let lean = posture + 0.098 * lurch + 0.05 * spring + 0.021 * (2. * PI * phase).cos();
            let hip = 0.735 * lean + 0.059 + 0.025 * (4. * PI * phase).sin();
            let bank = limit(0.669 * f[4] + 0.038 * swing[i], -0.209, 0.209, 0.015);
            let yaw = limit(f[5] * 0.784, -0.257, 0.257, 0.015);
            let twist = limit(f[6] * 0.684 + later * 0.38, -0.248, 0.248, 0.015);
            let tilt = 0.653 * limit(f[7], -0.178, 0.178, 0.015);
            let roll = 0.689 * limit(f[8], -0.206, 0.206, 0.015);
            let look = limit(
                0.16 * f[9] + later * 0.65 + gaze * RAD,
                -0.926,
                0.926,
                0.015,
            );
            let view = pitch * RAD
                + 0.108
                + 0.156 * lurch
                + 0.069 * spring
                + 0.017 * (2. * PI * phase).sin();
            back.push(spine(
                h,
                lean + 1.02 * m[3],
                hip,
                yaw,
                twist + m[6],
                tilt,
                roll + m[5],
                bank + m[4],
                view + 0.968 * m[8],
                look + 0.88 * m[7],
                -0.303 * bank,
                0.,
            ));
            let mut target = add(
                q.path[i],
                turned(
                    &ry(h),
                    0.74 * f[1] + 0.034 * swing[i],
                    0.,
                    -0.074 + 0.49 * f[2] - 0.024 * wh,
                ),
            );
            target[1] = self.level + 0.769 * (f[0] - mean) + 0.007 * (4. * PI * phase + 0.52).cos()
                - 0.016 * lurch;
            target = add(target, mv(&ry(h), xyz_at(m, 0)));
            root.push(mix3(q.root[i], target, self.load[i]));
        }
        for j in BACK {
            let d = match j {
                5 => -0.168,
                4 => -0.107,
                1 => 0.028,
                _ => -0.06,
            };
            let low = soften(&joint(&back, j), self.hz * 0.023);
            place(r, j, combine_rot(&joint(&q.r, j), &low, &self.alpha(d)));
        }
        root
    }

    fn feet(&self, r: &mut World, root: &mut [Vec3]) {
        let q = &self.q;
        let feet = [0, 1].map(|k| {
            let s = if k == 0 { -1. } else { 1. };
            let f = &q.feet[k];
            let phase = self.col(|i| q.phase[i] + if s < 0. { 0.5 } else { 0. } + 0.034);
            let raw = fields::cycle(&phase, self.speed, self.level, None);
            let mut out = empty_anchor(r.len());
            for i in 0..r.len() {
                let load = self.load[i];
                let v = &raw[i];
                let (base, ds) = rocker(f.p[i], f.toe[i]);
                let ph = limit(v[27], -0.411, 1.309, 0.028);
                let to = limit(v[28], -0.454, 1.187, 0.029);
                let p = mix(f.p[i], ph, 0.713 * load);
                let toe = mix(f.toe[i], to, 0.648 * load);
                let (height, dz) = rocker(p, toe);
                let ankle = q.p[i][71 + 14 * k];
                let lift = ankle[1] - base;
                let w = 1. - smoother(f.lock[i], 0., 0.868);
                let air = ease(lift, 0.001, 0.057);
                let ex = limit(v[29], 0., 0.106, 0.006);
                let rise = mix(lift, lift * 0.488 + ex * 0.647 * w + 0.016 * air, load);
                let ankle = add(
                    ankle,
                    turned(&ry(f.yaw[i]), 0., height - base + (rise - lift), dz - ds),
                );
                let nudge = (0.031 + 0.019 * ease(0.689 - self.level, 0., 0.193))
                    * (0.703 * w + 0.297 * air);
                out.ank[i] = add(
                    ankle,
                    turned(&ry(q.h[i]), s * nudge * load, 0., -0.044 * air * load),
                );
                out.p[i] = p;
                out.toe[i] = toe;
                out.yaw[i] = f.yaw[i];
                let measured = limit(0.051 + 0.816 * (v[30] - 0.071), 0.008, 0.197, 0.018);
                out.pole[i] = mix(f.pole[i], s * measured, load * 0.969);
            }
            out
        });
        legs_from_anchors(root, r, &feet, self.hz, 0.159, 0.057, Some(&q.h));
        let w = self.col(|i| {
            smoother(self.t[i], self.start - 0.157, self.start + 0.18)
                * (1. - smoother(self.t[i], self.stop - 0.141, self.stop + 0.139))
        });
        for (i, pos) in root.iter_mut().enumerate() {
            *pos = mix3(q.root[i], *pos, w[i])
        }
        for j in LEGS {
            let y = combine_rot(&joint(&q.r, j), &joint(r, j), &w);
            place(r, j, y);
        }
    }
    fn arms(&self, r: &mut World, arm: f64) {
        let q = &self.q;
        let n = r.len();
        let zero = vec![[0.; 3]; n];
        let gate = self.col(|i| smoother(self.load[i], 0.018, 0.624));
        for (s, k, j, idx, ll) in [(-1., 12, 7, 9, 69), (1., 18, 33, 15, 83)] {
            let phase = self.col(|i| q.phase[i] + if s < 0. { 0.5 } else { 0. });
            let mut up = Vec::with_capacity(n);
            let mut low = Vec::with_capacity(n);
            for (i, ph) in phase.iter().enumerate() {
                let hue = (2. * PI * (ph - 0.068)).cos();
                let skew = bell(self.u[i] - 0.083 * s - 0.54, 0.244);
                let upper = unit(add(
                    xyz_at(&self.field[i], k),
                    [-s * 0.136, 0., -0.135 * hue],
                ));
                let fore = unit(add(
                    xyz_at(&self.field[i], k + 3),
                    [0.052 * s, 0.115 * hue, -0.094 * hue],
                ));
                let forward = 0.47 * hue * arm + 0.021;
                let high = unit(mix3(
                    upper,
                    unit([
                        0.334 * s + 0.024 * hue,
                        -0.474 - 0.128 * hue,
                        -0.536 - forward,
                    ]),
                    0.497,
                ));
                let lower = unit(mix3(
                    fore,
                    unit([
                        0.066 * s + 0.044 * hue,
                        -0.706 - 0.117 * hue,
                        0.44 - 0.51 * hue + 0.153 * skew,
                    ]),
                    0.521,
                ));
                up.push(add(high, scale(xyz_at(&self.sway[i], idx), 1.75)));
                low.push(add(lower, scale(xyz_at(&self.sway[i], idx + 3), 1.93)));
            }
            let mut target = r.clone();
            arm_vectors(
                &mut target,
                s,
                &q.h,
                &smooth3(&up, 0.022 * self.hz),
                &smooth3(&low, 0.028 * self.hz),
                &[0.],
                &[0.],
                &[0.318],
                &[0.],
                &[0.],
            );
            let lag = 0.021 * s - 0.025;
            for (z, d) in [(j, lag), (j + 1, lag + 0.035)] {
                place(
                    r,
                    z,
                    combine_rot(&joint(&q.r, z), &joint(&target, z), &self.alpha(d)),
                );
            }
            let w = j + 2;
            let rel = combine_rot(
                &local(&q.r, w),
                &local(&target, w),
                &self.alpha(lag + 0.087),
            );
            let result: Vec<_> = r
                .iter()
                .zip(&rel)
                .map(|(row, rel)| {
                    let mat = &row[j + 1];
                    wrist_cap(
                        s,
                        unit(mv(mat, bone(w))),
                        mul_mat(mat, rel),
                        0.474,
                        0.48,
                        0.208,
                    )
                })
                .collect();
            let weight: Col = self
                .alpha(lag + 0.028)
                .iter()
                .map(|&v| ease(v, 0., 0.3))
                .collect();
            place(r, w, combine_rot(&joint(&q.r, w), &result, &weight));
            // Work in the moving heading frame so inside and outside remain
            // consistent as the low stride turns through a corner.
            for (i, row) in r.iter().enumerate() {
                let neutral = tr(&ry(q.h[i]));
                for bone in [1, 2, 3, j - 1, j, j + 1, w, ll] {
                    target[i][bone] = mul_mat(&neutral, &row[bone]);
                }
            }
            arms::pass_thigh(&zero, &mut target, s, &gate, self.hz);
            for (i, row) in r.iter_mut().enumerate() {
                let yaw = ry(q.h[i]);
                for b in j..=w {
                    row[b] = mul_mat(&yaw, &target[i][b])
                }
                target[i][w] = row[w];
            }
            pose::fingers(
                &mut target,
                w,
                s,
                &self.col(|i| 0.25 + 0.039 * (phase[i] * 2. * PI).sin()),
            );
            for b in j + 3..j + 18 {
                attach(
                    r,
                    b,
                    combine_rot(&local(&q.r, b), &local(&target, b), &self.load),
                );
            }
        }
    }
}
