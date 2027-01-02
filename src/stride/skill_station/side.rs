//! Measured opening and closing steps, composed across consecutive supports.
use super::*;

struct Shoe {
    travel: Col,
    lift: Col,
    toe: Col,
    free: Col,
}

impl Shoe {
    fn new(n: usize) -> Self {
        Self {
            travel: vec![0.; n],
            lift: vec![0.; n],
            toe: vec![0.; n],
            free: vec![0.; n],
        }
    }
    fn advance(&mut self, raw: &Channels, opening: bool, tau: &[f64], dist: f64, hz: f64) {
        let (travel, height, pitch) = if opening {
            ("advance", "rheight", "rp")
        } else {
            ("following", "lheight", "lp")
        };
        let d = |i: usize| tau[i] + if opening { 1. } else { 0. };
        let path: Col = (0..tau.len())
            .map(|i| {
                let v = mix(0., raw[travel][i], ease(d(i), -0.09, 0.265));
                mix(v, 1., ease(d(i), 0.705, 1.045)).clamp(0., 1.)
            })
            .collect();
        for (i, q) in smooth(&path, 0.024 * hz).into_iter().enumerate() {
            let flight = ease(d(i), -0.06, 0.26) * (1. - ease(d(i), 0.78, 1.05));
            let free = (q * PI).sin();
            let min_lift = (0.026 + 0.026 * dist) * free.max(0.).powf(0.66);
            self.travel[i] += q * dist;
            self.lift[i] += (0.65 * raw[height][i] * flight + min_lift * 0.57).max(min_lift * 0.81);
            self.toe[i] += raw[pitch][i] * flight + 0.056 * (2. * PI * q).sin() * free;
            self.free[i] += free;
        }
    }
}

pub(in crate::stride) fn lateral(cfg: &Value) -> Result<Rows, AjianError> {
    let (rows, last) = step_aside(cfg)?;
    if param(cfg, "forward", 0.) > 0. {
        return super::super::skill_exit::sideways_forward(cfg, rows, last);
    }
    Ok(rows)
}
/// The side-step alone, and the time its last step peaks.
pub(in crate::stride) fn step_aside(cfg: &Value) -> Result<(Rows, f64), AjianError> {
    let distance = param(cfg, "distance", 0.48);
    let (dist, rate) = (distance.abs(), distance.signum());
    let tempo = param(cfg, "tempo", 1.);
    let stance = param(cfg, "stance", 0.173);
    if !(0.149..=8.).contains(&dist)
        || !(0.64..=1.47).contains(&tempo)
        || !(0.12..=0.27).contains(&stance)
    {
        return refuse("requested side step is out of range");
    }
    let count = param(cfg, "count", 0.);
    let count = if count == 0. {
        ((dist - 0.092) / 0.51).ceil().max(1.)
    } else {
        count
    };
    let step = dist / count;
    if count.fract() != 0. || !(0.145..=0.662).contains(&step) {
        return refuse("requested side step is out of range");
    }
    let count = count as usize;
    let life = param(cfg, "life", 0.85);
    let mut rng = Generator::from_seed(seed(cfg)? + 662);
    let mut lengths = vec![step; count];
    if count > 1 {
        let offset: Col = (0..count)
            .map(|_| rng.uniform(-0.046, 0.046) * life)
            .collect();
        let mean = offset.iter().sum::<f64>() / count as f64;
        for (d, u) in lengths.iter_mut().zip(offset) {
            *d *= 1. + u - mean;
        }
    }
    let data = group("side");
    let nodes = data.vec("nodes");
    let extent = |d: f64| d.clamp(nodes[0], nodes[nodes.len() - 1]);
    let stats = Spline::new(nodes, data.vec("stats"), Ends::NotAKnot);
    let profiles = Spline::new(nodes, data.vec("profiles"), Ends::NotAKnot);
    let start = param(cfg, "wait", 0.55);
    let mut elapsed = 0.;
    let mut timing = Vec::with_capacity(count);
    for (k, &d) in lengths.iter().enumerate() {
        let v = stats.eval(extent(d));
        let speed = tempo * (1. + rng.uniform(-0.042, 0.042) * life);
        let left = v[2] / speed * if k > 0 { 0.82 } else { 1. };
        let right = v[3] / speed * if k + 1 < count { 0.78 } else { 1. };
        timing.push((start + elapsed + left, left, right));
        elapsed += left + right;
    }
    let (first, last, end) = (timing[0].0, timing[count - 1].0, start + elapsed);
    let mut a = still(cfg, end + param(cfg, "settle", 0.88), life)?;
    let hz = a.p.hz;
    let t = &a.t;
    let n = a.n();
    let response = param(cfg, "response", 0.81);
    let release = cfg["first_release"].as_bool().unwrap_or(false);
    let names = data.text("names");
    let mut combined = vec![vec![0.; names.len()]; n];
    let fields = group("side-upper").text("fields");
    let mut upper = vec![vec![0.; fields.len()]; if response > 0. { n } else { 0 }];
    let mut weight = vec![0.; n];
    let mut transfer = vec![0.; n];
    let mut shoes = [Shoe::new(n), Shoe::new(n)];
    for (k, (&(peak, left, right), &d)) in timing.iter().zip(&lengths).enumerate() {
        let tau = a.col(|i| (t[i] - peak) / if t[i] < peak { left } else { right });
        let curve = Spline::new(data.vec("time"), &profiles.eval(extent(d)), Ends::NotAKnot);
        let raw: Rows = tau
            .iter()
            .map(|v| curve.eval(v.clamp(-1.52, 1.52)))
            .collect();
        let sample = (response > 0.).then(|| {
            response::wave(
                "side-upper",
                d,
                &a.col(|i| tau[i] * 1.52),
                0,
                a.p.seed + 199 * k as u64,
                life,
            )
        });
        for (i, &u) in tau.iter().enumerate() {
            let fade_in = if release || k > 0 {
                ease(u, -1.31, -0.75)
            } else {
                1.
            };
            let fade_out = if release || k + 1 < count {
                1. - ease(u, 0.77, 1.29)
            } else {
                1.
            };
            let w = fade_in * fade_out;
            weight[i] += w;
            let hold = u.clamp(
                if !release && k == 0 { -1.04 } else { -1.52 },
                if !release && k + 1 == count {
                    1.06
                } else {
                    1.52
                },
            );
            let held = (hold != u.clamp(-1.52, 1.52)).then(|| curve.eval(hold));
            for (v, y) in combined[i].iter_mut().zip(held.as_ref().unwrap_or(&raw[i])) {
                *v += y * w;
            }
            if let Some(signal) = &sample {
                for (v, y) in upper[i].iter_mut().zip(&signal[i]) {
                    *v += y * w;
                }
            }
        }
        let raw = Channels::from_rows(names, &raw);
        for (i, &u) in tau.iter().enumerate() {
            let v = mix(0., raw["root"][i], ease(u, -1.19, -0.71));
            transfer[i] += mix(v, 1., ease(u, 0.72, 1.12)) * d;
        }
        shoes[0].advance(&raw, true, &tau, d, hz);
        shoes[1].advance(&raw, false, &tau, d, hz);
    }
    let filter = |mut rows: Rows, min: f64, sigma: f64| {
        for (row, w) in rows.iter_mut().zip(&weight) {
            for v in row {
                *v /= w.max(min);
            }
        }
        smooth_rows(&rows, sigma * hz)
    };
    let y = Channels::from_rows(names, &filter(combined, 0.21, 0.046));
    let dx = smooth(&transfer, 0.046 * hz);
    let after = a.col(|i| smoother(t[i], end - 0.035, end + 0.45));
    let g = a.col(|i| smoother(t[i], start - 0.36, start + 0.05) * (1. - after[i]));
    let arm = a.col(|i| {
        smoother(t[i], start - 0.18, first - 0.067) * (1. - smoother(t[i], last + 0.24, end + 0.43))
    });
    let target = a.col(|i| {
        rate * (-0.033
            + 0.064
                * if release {
                    after[i]
                } else {
                    smoother(t[i], first - 0.052, end - 0.078)
                })
    });
    let rest = stance_signal(t, a.p.seed, stance, &vec![0.045 * rate; n], &target, life);
    let gaze = param(cfg, "look", 16.) * RAD;
    for (i, &time) in t.iter().enumerate() {
        let bell = |u: f64| (-u.powi(2)).exp();
        let closing = if release {
            0.025 * bell((time - end + 0.045) / 0.198)
        } else {
            0.028 * smoother(time, last - 0.012, end - 0.058)
                + 0.005 * bell((time - end + 0.115) / 0.162)
        };
        let shift = -0.036 * bell((time - start - 0.016) / 0.206) + closing;
        a.sway[i] = mix(rest["weight"][i], rate * shift, g[i]);
        a.path[i] = turned(&a.r[i], rate * dx[i], 0., 0.);
        a.depth[i] = mix(rest["depth"][i] - 0.043, y["z"][i] * 0.78, g[i]);
        a.vertical[i] = y["y"][i] * 0.94 * g[i];
        a.root[i] = add(a.path[i], turned(&a.r[i], a.sway[i], 0., a.depth[i]));
        a.bias[i] = (rest["height"][i] - 0.903) * (1. - g[i]);
        a.add_hip_pitch[i] = mix(rest["hip_pitch"][i] + 0.042, 0.041, g[i]);
        a.head_idle[i] = 1. - g[i] * 0.71;
        a.pose_lead[i] = 0.021 * rate * arm[i];
        let look = ease(time, start - 0.405, first - 0.199)
            * (1. - smoother(time, last - 0.051, end + 0.279));
        a.gaze_lead[i] = rate * (gaze * look + y["head"][i] * 0.54 * g[i]);
        a.eyes[i] = 0.041 * look;
    }
    for (key, src, factor) in [
        ("hip_yaw", "hip", rate),
        ("chest_yaw", "chest", rate * 1.06),
        ("chest_roll", "shoulder", rate),
        ("hip_roll", "roll", rate),
        ("side_bend", "lean", rate),
        ("pitch", "pitch", 1.),
    ] {
        let values = if key == "side_bend" {
            a.col(|i| -rest["tilt"][i])
        } else {
            rest[key].clone()
        };
        a.y.set(key, a.col(|i| mix(values[i], factor * y[src][i], g[i])));
    }
    let feet = [-1., 1.].map(|s| {
        let j = usize::from(s != rate);
        let shoe = &shoes[j];
        let tag = if s > 0. { "r_" } else { "l_" };
        let pre = if j == 0 { "r" } else { "l" };
        for (key, src, factor, bias) in [
            ("up_arm", "upper", 0.98, 0.),
            ("fore", "fore", 1., -0.065),
            ("out_arm", "outward", s * rate * 0.93, 0.),
            ("out_fore", "spread", s * rate, 0.052),
        ] {
            let raw = &y[&format!("{pre}{src}")];
            a.y.set(&format!("{tag}{key}"), a.col(|i| raw[i] * factor + bias));
        }
        let q = &shoe.free;
        let p = smooth(&shoe.toe, 0.025 * hz);
        let toe = a.col(|i| 0.71 * p[i]);
        let yaw = a.col(|i| {
            a.h[i] + s * (0.153 + 0.205 * q[i] + 0.038 * ease(shoe.travel[i].abs(), 0.01, 0.24))
        });
        let ank = (0..n)
            .map(|i| {
                let base = turned(
                    &a.r[i],
                    s * 0.5 * stance + shoe.travel[i] * rate,
                    0.,
                    -0.043 + 0.0225 * s * rate + 0.024 * q[i],
                );
                let (h, z) = rocker(&a.p, p[i], toe[i]);
                add(base, turned(&ry(yaw[i]), 0., h + shoe.lift[i], z))
            })
            .collect();
        let idle = &rest[&format!("{tag}knee")];
        let active = &y[&format!("{pre}knee")];
        Foot {
            ank,
            p,
            toe,
            yaw,
            lift: shoe.lift.clone(),
            lock: a.col(|i| 1. - ease(q[i], 0.003, 0.155)),
            phase: a.col(|i| 0.14 + q[i] * 0.44),
            bend: a.col(|i| mix(idle[i], active[i] * 0.899, g[i])),
            pole: a.col(|i| s * (0.10 + 0.214 * g[i] + 0.088 * q[i]) + 0.62 * a.y["hip_yaw"][i]),
            ..Foot::default()
        }
    });
    if response > 0. {
        let coefficients = Channels::from_rows(fields, &filter(upper, 0.03, 0.032));
        response::apply(&mut a, &coefficients, rate, &g, &arm, response);
    }
    a.walkweight = g;
    a.armrest = Some(a.col(|i| 1. - arm[i]));
    a.rest_signal = Some(rest);
    Ok((finish(a, feet, Support::Lateral), last))
}
