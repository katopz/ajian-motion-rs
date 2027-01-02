//! Airborne crossings and step-offs. The launch and landing share a
//! contact clock with the ordinary runner, even when its pace changes.
use super::cross::Crossing;
use super::*;
use crate::linalg::{logaddexp, unwrap_axis0, Mat3};
use crate::stride::signal::{gradient, integrate, interpolate, Ends, Spline};

pub(in crate::stride) fn effort(speed: f64, override_drive: f64) -> f64 {
    if override_drive >= 0. {
        override_drive
    } else {
        (0.854 * smoother(speed, 3.32, 4.91) + 0.139 * smoother(speed, 2.82, 3.78)).clamp(0., 1.)
    }
}

/// Apply an energy profile without changing support phase at the given sample.
/// For the second foot of a rail vault, the sample can be after the contact.
#[allow(clippy::too_many_arguments)]
pub(in crate::stride) fn drive(
    p: &Jump,
    power: f64,
    t: &[f64],
    frame: usize,
    sample: usize,
    slot: &mut Stride,
    offset: f64,
    exit: bool,
    down: f64,
) -> Result<(), AjianError> {
    if power <= 0.025 {
        return Ok(());
    }
    let (keys, burst) = if exit {
        (
            &p.depart_keys,
            [[-0.019, 0.], [0.213, 0.092], [0.535, 0.746], [0.971, 1.]],
        )
    } else {
        (
            &p.approach_keys,
            [[-0.812, 1.], [-0.463, 0.976], [-0.272, 0.782], [-0.036, 0.]],
        )
    };
    let shift = |keys: &[[f64; 2]]| {
        keys.iter()
            .map(|[x, y]| [t[frame] + x - t[0], *y])
            .collect::<Vec<_>>()
    };
    let burst = burst.map(|[x, y]| [t[frame] + x - t[0], y * power]);
    let mut gait = skill_walk::gait(&json!({
        "speed":p.speed,"hz":p.hz,"gait":"run","version":"D_multi","burst":burst,
        "angles":shift(&keys.0),"speeds":shift(&keys.1),"seconds":(t.len()-1)as f64/p.hz,
        "seed":p.seed+u64::from(exit)*331,"life":p.life,"arm":1.+0.43*(p.arm-1.),
        "phase":0.,"effort":(0.117+1.234*(p.energy-1.)).clamp(-0.739,1.16)
    }))?;
    let probe = phase::timeline_at(gait.clone(), &[])?;
    let reference = slot.phase[sample];
    gait.phase = (reference - probe.phi[probe.window.start + sample]).rem_euclid(1.);
    let (pose, feet) = pose::render_with_feet(phase::timeline_at(gait, &[])?);
    let i = pose.a.window.start + frame;
    let position = [-pose.a.path[i][0], -down, offset - pose.a.root[i][2]];
    let driven = action::from_solved(pose, feet, position, 0.);
    let residual = (driven.phase[sample] - reference + 0.5).rem_euclid(1.) - 0.5;
    if residual.abs() > 1e-6 {
        return refuse("Support phase mismatch");
    }
    *slot = driven;
    Ok(())
}

fn lower_plan(q: &Crossing) -> Jump {
    let end = if q.exit_speed == 0. {
        q.speed
    } else {
        q.exit_speed
    };
    let catch = q.speed + (0.38 * (end - q.speed)).clamp(-0.773, 0.761);
    let turn = (0.671 + q.approach.abs() * 0.0084).clamp(0.65, q.before - 0.261);
    Jump {
        action: "drop".into(),
        speed: q.speed,
        exit_speed: catch,
        drop: q.drop,
        before: q.before,
        after: q.after,
        seed: q.seed,
        left: q.left,
        energy: q.energy,
        life: q.life,
        arm: q.arm,
        hz: q.hz,
        approach_keys: (
            vec![[-turn - 0.238, q.sign() * q.approach], [-0.272, 0.]],
            vec![[-1.13, q.speed], [-0.269, q.speed]],
        ),
        depart_keys: (
            vec![
                [0.327, 0.],
                [(q.after - 0.09).min(1.168), q.sign() * q.departure],
            ],
            vec![[0.12, catch], [0.93, end]],
        ),
        ..Default::default()
    }
}

/// Pay part of the leg lift with a faster approach to a tall, broad bar.
fn preflight(q: &Crossing) -> Result<(Jump, f64), AjianError> {
    let (mut p, light) = q.flight_plan()?;
    if q.bar {
        let angle = q.angle * RAD;
        let width = q.width / angle.cos();
        let air = (q.hz * ((19.62 * p.height).sqrt() + (19.62 * (p.height + 0.039)).sqrt()) / 9.81)
            .round_ties_even()
            / q.hz;
        let charge = 1.062 + 0.815 * q.high + 1.076 * width + 0.137 * angle.sin().abs();
        let old = p.stride / air;
        let can = (q.speed + 1.487).min(5.612);
        let chosen = old
            + (charge / air - old).clamp(0., (can - old).max(0.)) * smoother(q.high, 0.178, 0.512);
        if chosen > old + 0.0001 {
            let v0 = mix(p.speed, chosen, 0.842);
            let v1 = mix(p.exit_speed, chosen, 0.576);
            let end = if q.exit_speed == 0. {
                q.speed
            } else {
                q.exit_speed
            };
            p.speed = v0;
            p.exit_speed = v1;
            p.stride = air * chosen;
            p.approach_keys.1 = vec![
                [-1.149, q.speed],
                [-0.813, 0.771 * q.speed + 0.229 * v0],
                [-0.244, v0],
            ];
            p.depart_keys.1 = vec![[0.136, v1], [0.541, 0.466 * v1 + 0.534 * end], [1.011, end]];
        }
    }
    Ok((p, light))
}

pub(super) struct Turn {
    theta: f64,
    early: f64,
    strength: f64,
}
/// `theta` is the signed turn after the landing, in degrees.
pub(super) fn route(p: &mut Jump, theta: f64, drop: f64, after: f64, speed: f64) -> Turn {
    let power = ease(theta.abs(), 0.5, 29.);
    let early = ease(theta, -9., 9.);
    let earlier = 0.035 + 0.036 * ease(drop, 0.213, 0.96);
    let start = mix(0.332, mix(earlier + 0.169, earlier, early), power);
    let end = (after - 0.127)
        .min(0.706 + 0.0033 * theta.abs() + 0.043 * (speed - 3.15) + 0.101 * (1. - early));
    let end = mix(p.depart_keys.0.last().unwrap()[0], 0.641f64.max(end), power);
    p.depart_keys.0 = [
        [0., 0.],
        [0.119, 0.055],
        [0.344, 0.333],
        [0.728, 0.846],
        [1., 1.],
    ]
    .map(|[k, y]| [start + k * (end - start), theta * y])
    .to_vec();
    Turn {
        theta: theta * RAD,
        early,
        strength: power,
    }
}

/// Anticipate the outgoing route while the feet still follow the pressure
/// points of the straight flight. Shoulder motion carries the whole arm.
fn rotate_arm(joints: &mut [Mat3; 87], shoulder: usize, turn: Mat3) {
    for m in &mut joints[shoulder..shoulder + 18] {
        *m = mul_mat(&turn, m);
    }
}

impl Turn {
    pub(super) fn transfer(&self, a: &mut Air) -> [AirFoot; 2] {
        if self.strength == 0. {
            return [-1., 1.].map(|s| transfer_leg(a, s));
        }
        let t: Col = a.t.iter().map(|x| x - a.d).collect();
        let outgoing: Col = interpolate(&t, &a.p.depart_keys.0, 0.)
            .into_iter()
            .map(|v| v * RAD)
            .collect();
        let h = smooth(&outgoing, 0.074 * a.p.hz);
        let lean = gradient(&h, &t);
        let radial = |f: fn(f64) -> f64| {
            let v: Col = outgoing.iter().map(|&x| f(x) * a.p.exit_speed).collect();
            integrate(&v, &a.t)
        };
        let x = radial(f64::sin);
        let z = radial(|h| h.cos() - 1.);
        let lead = 0.11 + 0.115 * self.early;
        for (i, &dt) in t.iter().enumerate() {
            let handoff = 1. - smoother(a.t[i], a.hit + 0.027, a.hit + 0.221);
            a.root[i][0] += (x[i] - x[a.j]) * handoff;
            a.root[i][2] += 0.362 * (z[i] - z[a.j]) * handoff;
            let window = smoother(dt, -0.375, -0.094) * (1. - smoother(dt, 0.252, 0.681));
            let delay = 0.171 * (1. - self.early);
            let look =
                smoother(dt, -0.289 + delay, 0.115 + delay) * (1. - smoother(dt, 0.202, 0.517));
            let cue = self.theta * look * (0.151 + 0.099 * self.early);
            let forward = |amount| interp(dt + amount, &t, &h) - h[i];
            let eye = limit(0.602 * forward(lead) + cue, -0.518, 0.518, 0.018);
            let shoulder = limit(
                0.482 * forward(0.69 * lead) + 0.418 * cue,
                -0.28,
                0.28,
                0.017,
            );
            let hip = 0.226 * forward(0.094) + 0.274 * cue;
            let tilt = limit(lean[i] * a.p.exit_speed * 0.032, -0.162, 0.162, 0.021);
            let joints = &mut a.r[i];
            for j in [1, 2, 3, 4, 5, 6, 32, 7, 33] {
                let (lock, follow, roll) = match j {
                    1 => (1. - smoother(dt, 0.048, 0.291), hip, -0.374 * tilt),
                    4 | 5 => (
                        1. - smoother(dt, 0.07, 0.389),
                        if j == 5 {
                            eye
                        } else {
                            0.716 * eye + 0.167 * shoulder
                        },
                        -0.286 * tilt,
                    ),
                    _ => (
                        1. - smoother(dt, 0.138, 0.48),
                        shoulder * if matches!(j, 2 | 7 | 33) { 0.647 } else { 1. },
                        -tilt * if matches!(j, 3 | 2) { 0.713 } else { 0.481 },
                    ),
                };
                let spin = mul_mat(
                    &ry(h[i] * lock + follow * window),
                    &xyz(0., 0., roll * window),
                );
                if matches!(j, 7 | 33) {
                    rotate_arm(joints, j, spin)
                } else {
                    joints[j] = mul_mat(&spin, &joints[j]);
                }
            }
        }
        self.fix_eyes(a, &t, &h);
        let mut feet = [-1., 1.].map(|s| transfer_leg(a, s));
        let pre = interpolate(&a.t, &a.p.approach_keys.0, 0.);
        for (side, f) in feet.iter_mut().enumerate() {
            for (i, &dt) in t.iter().enumerate() {
                let arrival = if side == 0 {
                    1. - smoother(dt, 0.121, 0.238)
                } else {
                    1. - smoother(dt, 0.17, 0.331)
                };
                f.pole[i] += h[i] * (1. - 0.128 * arrival)
                    + pre[i] * RAD * (1. - smoother(a.t[i], -0.372, -0.074));
                if side == 0 {
                    let target = self.theta * (0.073 + 0.043 * self.early) * self.strength;
                    let w = smoother(dt, -0.162, -0.028) * (1. - smoother(dt, 0.114, 0.34));
                    f.pole[i] += target * w;
                    f.yaw[i] += target * w;
                }
            }
        }
        feet
    }

    fn fix_eyes(&self, a: &mut Air, t: &[f64], h: &[f64]) {
        let turn = smoother(self.theta.abs(), 0.185, 0.723);
        let start = -0.168 - 0.181 * self.early;
        let end = 0.816 - 0.082 * self.early + 0.038 * ease(a.p.exit_speed, 3.053, 4.725);
        let mut yaw: Col = a.r.iter().map(|r| r[5][0][2].atan2(r[5][2][2])).collect();
        unwrap_axis0(&mut yaw);
        let bias: Col = t
            .iter()
            .zip(yaw)
            .map(|(&dt, current)| {
                let alpha = ease(((dt - start) / (end - start)).clamp(0., 1.), 0., 0.93);
                let lead = interp(dt + 0.156 + 0.071 * self.early, t, h);
                let goal = self.theta
                    * (0.812 * alpha
                        + 0.097
                            * self.early
                            * smoother(dt, -0.29, 0.056)
                            * (1. - smoother(dt, 0.219, 0.559)))
                    + 0.188 * lead;
                (goal - current + PI).rem_euclid(2. * PI) - PI
            })
            .collect();
        let bias = smooth(&bias, a.p.hz * 0.052);
        for (i, &dt) in t.iter().enumerate() {
            let window = smoother(dt, start - 0.088, start + 0.146)
                * (1. - smoother(dt, end - 0.156, end + 0.224));
            let correction = limit(
                bias[i] * window * (0.751 + 0.194 * turn),
                -0.444,
                0.444,
                0.021,
            );
            let joints = &mut a.r[i];
            for (j, coef) in [
                (5, 1.),
                (4, 0.652),
                (3, 0.247),
                (2, 0.154),
                (6, 0.183),
                (32, 0.183),
            ] {
                joints[j] = mul_mat(&ry(coef * correction), &joints[j]);
            }
            for j in [7, 33] {
                rotate_arm(joints, j, ry(0.166 * correction));
            }
        }
    }
}

fn bound_motion(a: &mut Air, q: &Crossing, light: f64) {
    q.assign_motion(a, light);
    if !q.bar {
        return;
    }
    let size = ease(q.high, 0.221, 0.658);
    let assist = size * (0.64 + 0.36 * ease(q.width, 0.123, 0.497));
    let high: Col =
        a.u.iter()
            .map(|&u| smoother(u, -0.113, 0.339) * (1. - smoother(u, 0.542, 1.028)))
            .collect();
    let catch: Col =
        a.u.iter()
            .map(|&u| smoother(u, 0.345, 0.674) * (1. - smoother(u, 0.796, 1.127)))
            .collect();
    for (key, amount, up, down) in [
        ("l_alpha", assist, 0.164, -0.033),
        ("l_knee", assist, 0.228, -0.104),
        ("r_knee", assist, 0.188, 0.133),
        ("r_alpha", assist, -0.072, -0.036),
        ("r_pole", assist, 0.231, 0.),
        ("r_ax", assist, 0.074, 0.),
        ("r_footp", assist, 0.131, -0.192),
        ("l_footp", assist, -0.18, -0.097),
        ("chest_yaw", size, 0.156, -0.042),
        ("pitch", assist, 0.154, 0.),
        ("head_pitch", 1., -0.031, 0.),
        ("side_bend", assist, 0.024, 0.),
        ("chest_roll", assist, -0.067, 0.),
    ] {
        a.m.edit(key, |i, x| x + amount * (up * high[i] + down * catch[i]));
    }
    for (side, s) in [("l_", -1.), ("r_", 1.)] {
        for (segment, bias) in [("upper", 0.297), ("lower", 0.228)] {
            let y = format!("{side}{segment}Y");
            let z = format!("{side}{segment}Z");
            let mut ys = Col::with_capacity(a.n);
            let mut zs = Col::with_capacity(a.n);
            for i in 0..a.n {
                let angle = s * assist * (bias * high[i] - 0.123 * catch[i]);
                let (sin, cos) = angle.sin_cos();
                let (a, b) = (a.m[&y][i], a.m[&z][i]);
                ys.push(a * cos + b * sin);
                zs.push(b * cos - a * sin);
            }
            a.m.set(&y, ys);
            a.m.set(&z, zs);
        }
    }
}

fn footprint(f: &AirFoot, i: usize, h: f64) -> [[f64; 2]; 8] {
    let rotation = ry(f.yaw[i]);
    let (s, c) = h.sin_cos();
    toe_patches(f.p[i], f.toe[i], 0.).map(|p| {
        let point = add(f.ank[i], mv(&rotation, p));
        [point[1], point[2] * c - point[0] * s]
    })
}

/// Balance clearance costs for both feet and leave room for the approach
/// and exit contacts. Merge candidate offsets with sigmoid weights online.
fn fit_lip(a: &Air, q: &Crossing, feet: &[AirFoot; 2], h: f64) -> f64 {
    let project = |p: Vec3| p[2] * h.cos() - p[0] * h.sin();
    let length = h.cos() * a.dist;
    let (start, end) = (project(a.origin), project(a.target));
    let lo = a.t.partition_point(|&x| x <= -0.144);
    let hi = a.t.partition_point(|&x| x < a.d + 0.148);
    let poses = feet
        .each_ref()
        .map(|foot| (lo..hi).map(|i| footprint(foot, i, h)).collect::<Vec<_>>());
    let near: Col = a.t[lo..hi]
        .iter()
        .map(|&t| 1. + 2.62 * (((t / a.d - 0.5).abs() - 0.214).max(0.) / 0.45).powi(2))
        .collect();
    let mut center = 0.;
    let mut mass = f64::NEG_INFINITY;
    for i in 0..35 {
        let u = 0.312 + f64::from(i) * ((0.711 - 0.312) / 34.);
        let edge = length * u - 0.5 * q.width;
        let spacing = (start + 0.288 - edge).max(0.) + (edge + q.width + 0.221 - end).max(0.);
        let [left, right] = poses.each_ref().map(|samples| {
            let mut peak = 0f64;
            let mut sum = 0.;
            for (points, &weight) in samples.iter().zip(&near) {
                let lift = points
                    .iter()
                    .map(|&[y, z]| {
                        let gap = (edge - z).max(z - edge - q.width).max(0.);
                        q.high + 0.065 - y - 2.26 * gap
                    })
                    .fold(0., f64::max);
                peak = peak.max(lift * weight);
                sum += lift * lift * weight;
            }
            0.63 * peak + 0.37 * (sum / near.len() as f64).sqrt()
        });
        let cost = 0.66 * left.max(right)
            + 0.17 * (left + right)
            + 0.56 * (u - 0.52).powi(2)
            + 0.11 * (u - 0.52).abs()
            + 1.327 * spacing;
        let score = -cost / 0.0071;
        center = mix(center, u, 1. / (1. + (mass - score).exp()));
        mass = logaddexp(mass, score);
    }
    length * center - 0.5 * q.width
}

/// The toe patches of a foot on a smooth path through its frames, seen along
/// the crossing: height, then distance.
pub(super) struct Swept {
    points: Col,
    path: Spline,
}

impl Swept {
    pub(super) fn new(a: &Air, foot: &AirFoot, h: f64) -> Self {
        let points: Col = (0..a.n)
            .flat_map(|i| footprint(foot, i, h).into_iter().flatten())
            .collect();
        let path = Spline::new(&a.t, &points, Ends::NotAKnot);
        Swept { points, path }
    }

    pub(super) fn at(&self, t: f64) -> [[f64; 2]; 8] {
        let (j, w) = self.path.segment(t);
        let column = |c: usize| {
            w[0] * self.points[j * 16 + c]
                + w[1] * self.points[(j + 1) * 16 + c]
                + w[2] * self.path.slope(j)[c]
                + w[3] * self.path.slope(j + 1)[c]
        };
        std::array::from_fn(|k| [column(2 * k), column(2 * k + 1)])
    }
}

/// Check swept toe patches between samples, including on low-rate clocks.
fn fence(a: &Air, q: &Crossing, feet: &mut [AirFoot; 2], edge: f64, h: f64) {
    let samples = (149. / a.p.hz).ceil().max(2.) as usize;
    let lo = a.t.partition_point(|&x| x < -0.191);
    let hi = a.t.partition_point(|&x| x <= a.d + 0.226);
    for foot in feet {
        let swept = Swept::new(a, foot, h);
        let mut base = vec![0.; a.n];
        for i in lo..hi {
            let t = a.t[i];
            let mut peak = f64::NEG_INFINITY;
            for k in 0..=samples {
                let sample = t + (-0.5 + k as f64 / samples as f64) / a.p.hz;
                for [y, z] in swept.at(sample) {
                    let z = z - edge;
                    let gap = (-z).max(z - q.width).max(0.);
                    peak = peak.max(q.high + 0.047 - y - 2.138 * gap);
                }
            }
            base[i] = peak * ease(t, -0.153, 0.) * (1. - ease(t, a.d, a.d + 0.174));
        }
        for (i, v) in crate::stride::skill_stairs::envelope(&base, a.dt, 0.086)
            .into_iter()
            .enumerate()
        {
            foot.ank[i][1] += v;
            foot.lift[i] += v;
        }
    }
}

/// A crossing with the phase of its run in and out, on one clock.
#[cfg_attr(not(feature = "skills-ways"), allow(dead_code))]
pub(in crate::stride) struct Flown {
    pub response: Response,
    pub early: Col,
    pub late: Col,
    pub onset: f64,
    pub landing: f64,
}

pub(in crate::stride) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    fly(mode, cfg).map(|flown| flown.response)
}

pub(in crate::stride) fn fly(mode: &str, cfg: &Value) -> Result<Flown, AjianError> {
    let down = mode == "StepOff";
    let q = Crossing::parameters(cfg, down);
    let power = cfg["drive"].as_f64().unwrap_or(-1.);
    let end = if q.exit_speed == 0. {
        q.speed
    } else {
        q.exit_speed
    };
    let (mut p, light) = if down {
        (lower_plan(&q), 0.)
    } else {
        preflight(&q)?
    };
    let turn = route(&mut p, q.departure * q.sign(), q.drop, q.after, q.speed);
    let mut a = design(p)?;
    drive(
        &a.p,
        effort(q.speed, power),
        &a.t,
        a.i,
        a.i,
        &mut a.early,
        0.,
        false,
        0.,
    )?;
    drive(
        &a.p,
        effort(end, power),
        &a.t,
        a.j,
        a.j,
        &mut a.late,
        a.dist,
        true,
        q.drop,
    )?;
    if down {
        let point = |t| smoother(t, -0.867, -0.275) * (1. - smoother(t, a.d - 0.014, a.d + 0.248));
        a.m.edit("head_pitch", |i, x| {
            x + point(a.t[i]) * (0.086 + 0.071 * q.drop)
        });
        a.m.edit("pitch", |i, x| x + 0.057 * point(a.t[i]));
    } else {
        bound_motion(&mut a, &q, light);
    }
    pelvis(&mut a);
    thorax(&mut a);
    let mut feet = turn.transfer(&mut a);
    let h = q.sign() * q.angle * RAD;
    let beam = |v: Vec3| v[2] * h.cos() - v[0] * h.sin();
    let edge = if down {
        beam(a.origin) + 0.218
    } else if q.bar {
        let z = fit_lip(&a, &q, &feet, h);
        fence(&a, &q, &mut feet, z, h);
        z
    } else {
        let full = beam(sub(a.target, a.origin));
        let pad = ((full - q.width - 0.26) * 0.48).clamp(0.045, 0.559);
        beam(a.origin) + 0.184 + pad
    };
    protect(&mut a, &mut feet);
    let mut rows = join_runner(&mut a);
    if q.left {
        rows = action::mirror(&rows);
    }
    orient_world(&mut rows, q.angle);
    for row in &mut rows {
        row[2] -= edge;
    }
    let props = if down {
        let width = (rows.iter().map(|r| r[0].abs()).fold(0., f64::max) * 2. + 0.89).max(2.73);
        props(ledges(
            &[0.],
            &[0., -q.drop],
            rows[0][2] - 1.42,
            rows[a.n - 1][2] + 1.63,
            width,
            true,
        ))
    } else {
        q.full_stage(&rows)
    };
    let high = a.onset;
    let low = high + a.d;
    let event = |name: &str, t| json!([name, np_round(t, 5)]);
    let events = Value::Array(vec![
        event(if down { "离沿" } else { "起跳" }, high),
        event(if down { "下落" } else { "越过" }, high + 0.467 * a.d),
        event("着地", low),
        event(
            if q.departure.abs() > 18. {
                "出弯"
            } else {
                "继续跑"
            },
            (low + 0.898).min(high + a.t[a.n - 1] - 0.017),
        ),
    ]);
    Ok(Flown {
        response: Response {
            rows,
            props,
            events,
        },
        early: a.early.phase,
        late: a.late.phase,
        onset: high,
        landing: low,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drop_and_a_hurdle_keep_their_own_events() {
        for (name, mode, n, events) in [
            (
                "flight/EdgeHigh",
                "StepOff",
                223,
                json!([
                    ["离沿", 1.5],
                    ["下落", 1.74128],
                    ["着地", 2.01667],
                    ["继续跑", 2.91467]
                ]),
            ),
            (
                "flight/AirMiddle",
                "Leap",
                234,
                json!([
                    ["起跳", 1.48333],
                    ["越过", 1.75575],
                    ["着地", 2.06667],
                    ["出弯", 2.96467]
                ]),
            ),
        ] {
            let preset = crate::presets::move_preset(name).unwrap();
            let clip = solve(mode, &preset["params"]).unwrap();
            assert_eq!(clip.rows.len(), n);
            assert_eq!(clip.events, events);
            assert!(clip.props["environment"]["parts"]
                .as_array()
                .is_some_and(|p| !p.is_empty()));
        }
    }
}
