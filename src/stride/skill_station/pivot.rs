//! Foot placement and upper-body anticipation for signed turns.
use super::*;

#[derive(Clone, Copy)]
struct Step {
    when: f64,
    width: f64,
    portion: f64,
}

fn steps(fit: &Channels, grid: &[f64], inside: bool, degrees: f64) -> [Vec<Step>; 2] {
    let crossing = |key: &str| {
        let mut peak = f64::NEG_INFINITY;
        fit[key]
            .iter()
            .map(|&v| {
                peak = peak.max(v);
                peak
            })
            .collect::<Col>()
    };
    let first = crossing(if inside { "raz" } else { "laz" });
    let other = crossing(if inside { "laz" } else { "raz" });
    let wide = smoother(degrees, 90., 146.);
    let share = 1. - wide * (1. - (102. / degrees).clamp(0.51, 0.77));
    let q0 = interp(share * 0.49, &first, grid).clamp(-0.804, -0.448);
    let mut q1 = interp(0.49, &other, grid).clamp(q0 + 0.685, 0.728);
    // The learned last crossing may run out of grid before the support interval ends.
    let q2 = interp(share + 0.51 * (1. - share), &first, grid)
        .max(q1 + 0.725)
        .min(1.25);
    if degrees < 88. {
        q1 = q1.clamp(0.41, 0.69);
    }
    let d1 = (q1 - q0).clamp(0.685, 1.16);
    let d2 = (q2 - q1).clamp(0.689, 1.03);
    let opening = vec![
        Step {
            when: q0,
            width: (d1 + 0.15).min(1.21),
            portion: share,
        },
        Step {
            when: q2,
            width: (d2 + 0.136).min(1.17),
            portion: 1. - share,
        },
    ];
    let closing = vec![Step {
        when: q1,
        width: (d1 + 0.166)
            .min(1.32)
            .min(if share < 0.972 { d2 + 0.214 } else { 1.28 }),
        portion: 1.,
    }];
    if inside {
        [opening, closing]
    } else {
        [closing, opening]
    }
}

fn wave(u: f64, when: f64, width: f64) -> (f64, f64) {
    let a = (u - when) / width + 0.5;
    (smoother(a, 0., 1.), (a.clamp(0., 1.) * PI).sin().powi(2))
}

/// A turn on the spot with what a task in the hands has to follow.
#[cfg_attr(
    not(any(feature = "skills-labor", feature = "skills-freight")),
    allow(dead_code)
)]
pub(in crate::stride) struct Turned {
    pub solved: pose::Solved,
    pub feet: [Foot; 2],
    /// How far each foot is off the ground, 0 to about 1.
    pub free: [Col; 2],
    /// Seconds at the middle of the turn.
    pub midpoint: f64,
}

pub(super) fn pivot(cfg: &Value) -> Result<Rows, AjianError> {
    Ok(turned_body(cfg)?.solved.rows())
}

pub(in crate::stride) fn turned_body(cfg: &Value) -> Result<Turned, AjianError> {
    let angle = param(cfg, "angle", 90.);
    let (deg, s, range) = (angle.abs(), angle.signum(), angle * RAD);
    let tempo = param(cfg, "tempo", 1.);
    let stance = param(cfg, "stance", 0.20);
    let stagger = param(cfg, "stagger", 0.025);
    if !(28.0..=188.).contains(&deg)
        || !(0.7..=1.55).contains(&tempo)
        || !(0.138..=0.28).contains(&stance)
    {
        return refuse("turn, speed or stance outside range");
    }
    let inside = match cfg.get("lead").and_then(Value::as_str).unwrap_or("inside") {
        "inside" => true,
        "outside" => false,
        _ => return refuse("lead must be inside or outside"),
    };
    let lead = usize::from(inside);
    let (fit, stats, profile) = timing_profile(deg, lead);
    let names = group("pivot").text("names");
    let grid = group("pivot").vec("grid");
    let patterns = steps(&fit, grid, inside, deg);
    let next_hop = patterns[usize::from(!inside)][0].portion;
    let (left, right) = (stats[0] / tempo, stats[1] / tempo);
    let center = 1.99 * left + param(cfg, "wait", 0.39);
    let end = center + 1.98 * right;
    let life = param(cfg, "life", 0.89);
    let mut a = still(cfg, end + param(cfg, "settle", 0.63), life)?;
    let (n, hz, start) = (a.n(), a.p.hz, a.h[0]);
    let u = a.col(|i| {
        (a.t[i] - center)
            / mix(
                left,
                right,
                smoother(a.t[i], center - 0.254, center + 0.254),
            )
    });
    let curve = PchipTable::new(grid, &profile);
    let y = Channels::from_rows(
        names,
        &u.iter()
            .map(|v| curve.eval(v.clamp(grid[0], grid[grid.len() - 1])))
            .collect::<Rows>(),
    );
    let body = a.col(|i| smoother(u[i], -1.755, -0.911) * (1. - smoother(u[i], 1.04, 1.924)));
    let up = a.col(|i| smoother(u[i], -1.896, -0.876) * (1. - smoother(u[i], 1.176, 2.01)));
    let guide = a.col(|i| ease(u[i], -1.81, 1.88));
    let fwd = a.col(|i| mix(guide[i], y["heading"][i], 0.825 * body[i]));
    a.h = smooth(&fwd, 0.034 * hz)
        .iter()
        .map(|v| start + range * v)
        .collect();
    a.r = a.h.iter().map(|&h| ry(h)).collect();

    let fixed = turned(&ry(start), 0., 0., -0.045);
    let escape = turned(
        &ry(start),
        if inside {
            0.032 * s * ease(deg, 146., 180.)
        } else {
            -0.022 * s
        },
        0.,
        if inside {
            0.016
        } else {
            0.131 * ease(deg, 30., 89.) + 0.026
        },
    );
    let wide = smoother(deg, 96., 136.);
    let initial = s * if inside { -0.025 } else { 0.025 };
    let final_weight = s * if inside {
        mix(0.028, -0.027, wide)
    } else {
        mix(-0.012, 0.016, wide)
    };
    // Both foot plans sample knee flexion in the initial support stance.
    // Only the trunk and pelvis follow the later shift in balance.
    let offsets = vec![stagger; n];
    let initial_rest = stance_signal(&a.t, a.p.seed, stance, &offsets, &vec![initial; n], life);
    let mut weight = vec![0.; n];
    let feet = [-1., 1.].map(|side| {
        let pre = if side == s { "r" } else { "l" };
        let tag = if side > 0. { "r_" } else { "l_" };
        let channel = |key: &str| &y[&format!("{pre}{key}")];
        let (az, pitch, heel, knee) = (
            channel("az"),
            channel("pitch"),
            channel("h"),
            channel("knee"),
        );
        let idle = &initial_rest[&format!("{tag}knee")];
        let opening = (side == s) == inside;
        let mut f = Foot {
            ank: vec![[0.; 3]; n],
            p: vec![0.; n],
            toe: vec![0.; n],
            yaw: vec![0.; n],
            anchor: vec![[0.; 3]; n],
            phase: vec![0.; n],
            lock: vec![0.; n],
            lift: vec![0.; n],
            bend: vec![0.; n],
            pole: vec![0.; n],
            ..Foot::default()
        };
        for i in 0..n {
            let (mut travel, mut free, mut height, mut weighting, mut pitch0, mut yaw) =
                (0., 0., 0., 0., 0., 0.);
            for &Step {
                when,
                width,
                portion,
            } in &patterns[usize::from(side != s)]
            {
                if portion < 0.0002 {
                    continue;
                }
                let (swing, pulse) = wave(u[i], when, width);
                let turn = wave(
                    u[i],
                    when - 0.007,
                    width * (1.05 + 0.128 * smoother(deg * portion, 99., 170.)),
                )
                .0;
                yaw += portion * turn;
                travel += portion * swing;
                let factor = ease(deg * portion, 0.75, 18.);
                free += pulse * factor;
                height += factor
                    * (0.023 + 0.00013 * (deg * portion).min(102.))
                    * wave(u[i], when, width * 1.123).1;
                weighting += factor * (-((u[i] - when + 0.075) / (0.431 * width)).powi(2)).exp();
                pitch0 += factor * pulse * (0.128 - 0.149 * swing);
            }
            weight[i] -= side * weighting;
            yaw = 0.953 * yaw + 0.047 * az[i] * body[i] + 0.047 * fwd[i] * (1. - body[i]);
            let heading = start + yaw * range;
            f.yaw[i] = heading + side * (0.142 + 0.059 * free);
            let delta = (heading - a.h[i]).clamp(-0.994, 0.994);
            let shift = ease(if opening { travel / next_hop } else { travel }, 0., 1.);
            let spread = 0.5 * stance
                + 0.015 * free
                + (0.207 - stance).max(0.) * 0.5 * shift * ease(deg, 52., 100.);
            let mut anchor = add(
                add(
                    fixed,
                    turned(
                        &ry(start + travel * range),
                        side * spread,
                        0.,
                        side * stagger * 0.5,
                    ),
                ),
                scale(escape, shift),
            );
            if opening && inside && next_hop < 0.985 {
                let x = s * 0.035 * ease(deg, 146., 180.) * (shift - ease(travel, next_hop, 1.));
                anchor = sub(anchor, turned(&ry(start), x, 0., 0.));
            } else if opening && !inside {
                anchor = add(
                    anchor,
                    turned(&ry(start), -s * 0.026 * free, 0., 0.024 * free),
                );
            }
            f.anchor[i] = anchor;
            f.p[i] = pitch0 + 0.47 * limit(pitch[i], -0.145, 0.34, 0.015) * free;
            f.lift[i] = (0.012 * free).max(height + 0.17 * free * heel[i]);
            let bounce = mix(idle[i], knee[i].clamp(0.159, 0.84), body[i]);
            f.bend[i] = mix(bounce, 0.273 + 0.221 * weighting, 0.27 * body[i]);
            f.lock[i] = 1. - ease(free, 0.01, 0.278);
            f.phase[i] = 0.186 + free * 0.38;
            f.pole[i] = side * (0.089 + 0.057 * body[i]) + 0.53 * delta;
        }
        f.p = smooth(&f.p, 0.022 * hz);
        for i in 0..n {
            f.toe[i] = f.p[i] * 0.61;
            let (ground, dz) = rocker(&a.p, f.p[i], f.toe[i]);
            f.ank[i] = add(
                f.anchor[i],
                turned(&ry(f.yaw[i]), 0., ground + f.lift[i], dz),
            );
        }
        f
    });
    let path: Vec<_> = (0..n)
        .map(|i| scale(add(feet[0].anchor[i], feet[1].anchor[i]), 0.5))
        .collect();
    a.path = smooth3(&path, hz * 0.131);
    let rest = stance_signal(
        &a.t,
        a.p.seed,
        stance,
        &offsets,
        &a.col(|i| mix(initial, final_weight, guide[i])),
        life,
    );
    let gaze = param(cfg, "gaze", 1.);
    let ahead = a.shift(&fwd, 0.26);
    for i in 0..n {
        let g = body[i];
        a.sway[i] = mix(
            rest["weight"][i],
            s * limit(y["x"][i], -0.066, 0.066, 0.01) * 0.67 + 0.030 * weight[i],
            g,
        );
        if !inside {
            let finish = smoother(u[i], 0.455 + wide * 0.343, 1.85 + wide * 0.17);
            a.sway[i] = mix(a.sway[i], rest["weight"][i], finish * 0.81);
        }
        a.depth[i] = mix(rest["depth"][i], 0.023 + 0.44 * y["z"][i], g);
        a.vertical[i] = limit(y["y"][i], -0.048, 0.004, 0.005) * g - 0.0079 * g;
        a.root[i] = add(a.path[i], turned(&a.r[i], a.sway[i], 0., a.depth[i]));
        a.bias[i] = (1. - g) * (rest["height"][i] - 0.903) - 0.009 * g;
        a.add_hip_pitch[i] = mix(rest["hip_pitch"][i] + 0.042, 0.042, g);
        a.head_idle[i] = 1. - g * 0.87;
        a.pose_lead[i] = (y["chest"][i] - fwd[i]) * range * g * 0.96;
        a.extra_yaw[i] = (y["hips"][i] - fwd[i]) * range * g;
        let look = smoother(u[i], -2.18, -1.14) * (1. - smoother(u[i], 0.92, 1.952));
        let dyaw = range * (y["look"][i] - fwd[i]) * look;
        let dvel = range * (ahead[i] - fwd[i]);
        let anticipation = smoother(deg, 113., 163.)
            * smoother(u[i], 0.123, 1.11)
            * (1. - smoother(u[i], 1.04, 1.91));
        a.gaze_lead[i] = mix(
            0.97 * (gaze * (dyaw * 0.78 + dvel * 0.42) / 0.97).tanh(),
            gaze * (range * (1. - fwd[i]) - 0.20 * a.pose_lead[i]),
            0.78 * anticipation,
        );
        a.eyes[i] = RAD * 2.12 * (PI * guide[i]).sin();
    }
    a.arms_turn = Some(a.col(|i| (interp(a.t[i] - 0.084, &a.t, &a.h) - a.h[i]) * 0.79));
    let lag = smooth(&gradient(&a.h, &a.t), hz * 0.059);
    let trail = a.col(|i| (lag[i] - interp(a.t[i] - 0.225, &a.t, &lag)) * 0.046 + lag[i] * 0.012);
    let delayed = a.shift(&trail, -0.064);
    for key in ["hip_yaw", "chest_yaw"] {
        a.y.set(key, a.col(|i| (1. - body[i]) * rest[key][i]));
    }
    for (key, src, factor) in [
        ("hip_roll", "hiproll", s),
        ("chest_roll", "roll", s),
        ("side_bend", "lean", s),
        ("pitch", "pitch", 1.),
    ] {
        a.y.set(
            key,
            a.col(|i| {
                mix(
                    if key == "side_bend" {
                        -rest["tilt"][i]
                    } else {
                        rest[key][i]
                    },
                    factor * y[src][i],
                    body[i],
                )
            }),
        );
    }
    for (side, tag) in [(-1., "l_"), (1., "r_")] {
        let pre = if side == s { "r" } else { "l" };
        let source = |key: &str| &y[&format!("{pre}{key}")];
        let (upper, fore, ua, la) = (source("upper"), source("fore"), source("ua"), source("la"));
        a.y.set(
            &format!("{tag}up_arm"),
            a.col(|i| upper[i] - 0.018 + side * trail[i] * 0.76),
        );
        a.y.set(
            &format!("{tag}fore"),
            a.col(|i| fore[i] - 0.078 + side * delayed[i]),
        );
        a.y.set(
            &format!("{tag}out_arm"),
            a.col(|i| (ua[i] * side * s).clamp(0.139, 0.405) + 0.039 * body[i]),
        );
        a.y.set(
            &format!("{tag}out_fore"),
            a.col(|i| (la[i] * side * s).clamp(-0.084, 0.25) + 0.064 + 0.026 * body[i]),
        );
    }
    let amount = param(cfg, "response", 0.86);
    if amount > 0. {
        let fields = group("pivot-upper").text("fields");
        let w = response::wave("pivot-upper", deg, &u, lead, a.p.seed, life);
        response::apply(
            &mut a,
            &Channels::from_rows(fields, &w),
            s,
            &body,
            &up,
            amount,
        );
        let speed = a.col(|i| {
            ((lag[i] - interp(a.t[i] - 0.248, &a.t, &lag)) * 0.066 + lag[i] * 0.018)
                * amount
                * up[i]
        });
        let delayed = a.shift(&speed, -0.061);
        for (side, tag) in [(-1., "l_"), (1., "r_")] {
            a.y.edit(&format!("{tag}up_arm"), |i, v| v + side * speed[i] * 0.86);
            a.y.edit(&format!("{tag}fore"), |i, v| v + side * delayed[i]);
            a.y.edit(&format!("{tag}out_arm"), |i, v| v + 0.042 * amount * up[i]);
            a.y.edit(&format!("{tag}out_fore"), |i, v| v + 0.041 * amount * up[i]);
        }
        for i in 0..n {
            let combo = (interp(a.t[i] + 0.056, &a.t, &a.h) - a.h[i]) * 0.78;
            a.pose_lead[i] += combo * 0.52 * amount;
            a.extra_yaw[i] -= combo * 0.26 * amount;
        }
    }
    a.walkweight = body;
    a.armrest = Some(a.col(|i| 1. - up[i]));
    a.rest_signal = Some(rest);
    let free = [0, 1].map(|k: usize| feet[k].phase.iter().map(|v| (v - 0.186) / 0.38).collect());
    let (solved, feet) = solve_stance(a, feet, Support::Pivot);
    Ok(Turned {
        solved,
        feet,
        free,
        midpoint: center,
    })
}

#[cfg(feature = "skills-interaction")]
pub(in crate::stride) fn timings(deg: f64, lead: usize) -> (Channels, Col) {
    let (fit, stats, _) = timing_profile(deg, lead);
    (fit, stats)
}
fn timing_profile(deg: f64, lead: usize) -> (Channels, Col, Col) {
    let model = group("pivot");
    let names = model.text("names");
    let knots = model.vec("angle");
    let target = deg.clamp(knots[0], knots[knots.len() - 1]);
    let read = |key| PchipTable::new(knots, model.arr(key).row(lead)).eval(target);
    let profile = read("profiles");
    let stats = read("stats");
    let fit = Channels::from_rows(
        names,
        &profile
            .chunks_exact(names.len())
            .map(<[f64]>::to_vec)
            .collect::<Rows>(),
    );
    (fit, stats, profile)
}
