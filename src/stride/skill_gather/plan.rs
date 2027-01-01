//! Predict the shoulder location over an unmodified step and choose which
//! contacts the two hands can service. Preserve each hand's release interval.
use super::*;

pub(super) fn retime(a: &Body, g: &mut Goal, i: usize) {
    g.i = i;
    g.t = a.t[i];
    g.dt = a.t.iter().map(|t| t - g.t).collect();
    g.lead = dot3(sub(g.point, a.path[i]), mv(&a.axes[i], EZ));
}

fn place_contact(a: &Body, g: &mut Goal) {
    let lateral = (g.width / 0.716).clamp(0.27, 0.94);
    let near = 1. - ease(g.width, 0.419, 0.65);
    let coords = pick::reach_coords(g.h, lateral, near, g.run, 0.);
    let curves = pick::pick_curves(&pick::pick_coefficients(&coords), 0.);
    let add = 0.072 * g.depth + 0.171 * g.low + 0.653 * curves[10].clamp(-0.02, 0.178);
    let high = 0.026 + 0.078 * g.high - 0.021 * (1. - g.run);
    let lead = 0.153 + 0.068 * g.run + if g.place { 0.021 } else { 0. } + high + add;
    let corrected = closest(a.t.len(), |i| {
        let at = tr(&a.axes[i]);
        let relative = mv(&at, sub(g.point, a.body[i][wrist(g.s) - 2]));
        let [x, _, z] = mv(&at, sub(g.point, a.path[i]));
        let elapsed = a.t[i] - a.t[g.near];
        squared((relative[2] - lead) / 0.13)
            + 0.338 * squared((x * g.s - g.width) / 0.158)
            + 0.46 * squared(elapsed / (0.411 + 0.071 * g.depth))
            + 1.9 * squared((z - 0.104).min(0.) / 0.065)
            + (elapsed.abs() - (0.47 + 0.19 * g.low)).max(0.) * 31.
    });
    let factor = 0.656 + 0.344 * g.depth;
    let at = ((1. - factor) * g.i as f64 + factor * corrected as f64).round_ties_even() as usize;
    retime(a, g, at);
    let reach = pick::reach_parameters(&coords)[0];
    g.attack += (reach - 0.455).clamp(-0.096, 0.123) * (0.411 - 0.116 * g.run);
    g.attack += 0.026 * g.depth;
    g.leave += 0.036 * g.depth;
    g.lean = curves[4];
    g.roll = curves[6];
    if g.t < 0.226 || g.t > a.t[a.t.len() - 1] - 0.143 {
        g.outer = true
    }
    schedule_goal(a, g);
}

fn time_reach(a: &Body, g: &mut Goal) {
    if g.outer {
        return;
    }
    place_contact(a, g);
    if g.outer {
        return;
    }
    if g.place {
        let side = ease(g.width, 0.367, 0.602);
        let weight = g.depth * (0.55 + 0.45 * side);
        let delay = (0.11 + 0.038 * g.low) * weight / g.speed.max(1.07);
        later(a, g, ((g.t + delay) * a.hz).round_ties_even() as usize);
    } else if g.p.notice >= 0. {
        let now = ((g.p.notice * a.hz).round_ties_even() as usize).min(a.t.len() - 1);
        let cost = lin(length(sub(a.body[now][wrist(g.s)], g.point)), 0.327, 1.435);
        let plan = 0.228 + 0.113 * cost + 0.068 * g.depth + 0.024 * g.high;
        if g.t - g.p.notice < plan {
            g.outer = true;
            schedule_goal(a, g);
            g.late = true;
        }
    }
}

fn site(a: &Body, item: &Parcel, mark: Vec3, place: bool) -> Goal {
    let [alongside, side, height] = mark;
    let i = ((alongside * a.hz).round_ties_even() as usize).min(a.t.len() - 1);
    let mut point = add(a.path[i], turned(&a.axes[i], side, 0., 0.));
    point[1] = height + object::object_offset(&item.kind, item.radius, item.size_m());
    let probe = Find {
        alongside,
        side: 0.527,
        height: point[1] - item.radius,
        radius: item.radius,
        x: Some(point[0]),
        z: Some(point[2]),
        notice: if place { -1. } else { item.notice },
        cancel: if place { -1. } else { item.cancel },
        item: "orange".into(),
    };
    let mut g = pass::project(a, probe);
    g.place = place;
    g.fruit = !item.vessel();
    if item.vessel() {
        let margin = 0.192 + 0.046 * g.run + 0.041 * g.low + if place { 0.012 } else { 0. };
        let k = closest(a.t.len(), |i| {
            let [x, _, z] = mv(&tr(&a.axes[i]), sub(point, a.path[i]));
            let elapsed = a.t[i] - a.t[g.near];
            let reach = length(sub(point, a.body[i][wrist(g.s) - 2]));
            squared((z - margin) / 0.139)
                + squared((x * g.s - g.width) / 0.29)
                + 0.55 * squared(elapsed / 0.313)
                + 0.56 * squared((reach - 0.543).max(0.) / 0.078)
                + (elapsed.abs() - 0.435).max(0.) * 27.
        });
        retime(a, &mut g, k);
        g.attack += 0.069 + if place { 0.063 } else { 0. };
        g.leave += 0.035;
        if g.h > 0.05 && g.h < 0.426 && g.speed > 2.47 {
            g.outer = true
        }
    }
    if g.t < 0.221 || g.t > a.t[a.t.len() - 1] - 0.118 {
        g.outer = true
    }
    schedule_goal(a, &mut g);
    time_reach(a, &mut g);
    g
}

fn requests(
    a: &mut Body,
    jobs: &[(usize, Parcel)],
    denied: &[(usize, bool)],
    adjust: &impl Fn(&Body, &mut Goal),
) -> Vec<Trip> {
    let mut trips = Vec::with_capacity(jobs.len());
    for (idx, item) in jobs {
        let make = |mark, place| {
            let mut g = site(a, item, mark, place);
            adjust(a, &mut g);
            if denied.contains(&(*idx, place)) || g.late {
                let late = g.late;
                g.outer = true;
                schedule_goal(a, &mut g);
                g.late = late;
            }
            g
        };
        let incoming = make(item.start, false);
        let outgoing = item.finish.map(|x| make(x, true));
        trips.push(Trip {
            idx: *idx,
            item: item.clone(),
            s: incoming.s,
            incoming,
            outgoing,
            got: false,
            placed: false,
            shape: vec![],
            actual: vec![],
            vertical: vec![],
        });
    }
    trips.sort_by(|f, g| {
        f.incoming
            .t
            .total_cmp(&g.incoming.t)
            .then(f.idx.cmp(&g.idx))
    });
    let mut available = [-1., -1.];
    for f in &mut trips {
        let take = &mut f.incoming;
        let free = &mut available[usize::from(take.s > 0.)];
        if take.t < *free {
            take.outer = true;
            take.busy = true;
            schedule_goal(a, take);
        }
        a.goals.push(take.clone());
        if let Some(put) = &mut f.outgoing {
            if take.outer || take.abort || take.late {
                put.outer = true
            }
            if put.outer {
                schedule_goal(a, put)
            } else {
                a.goals.push(put.clone())
            }
            if take.outer {
                put.consider.fill(0.)
            }
        }
        if usable(take) {
            *free = if take.abort {
                take.p.cancel + 0.146
            } else if let Some(d) = f.outgoing.as_ref().filter(|d| !d.outer) {
                d.t + 0.418
            } else {
                a.t[a.t.len() - 1] + 0.991
            };
        }
    }
    trips
}

fn chest(a: &mut Body, g: &Goal) {
    let s = g.s;
    let wish = 0.635 * g.depth + 0.327 * g.low;
    let fall = -s * (0.213 * g.roll.abs() + 0.106 * wish).clamp(0., 0.197);
    let slope = -0.143 * wish + 0.094 * g.lean.clamp(-0.1, 0.26);
    for (i, r) in a.r.iter_mut().enumerate() {
        let u = g.dt[i];
        let hold = smoother(u, -g.attack - 0.163, -0.125)
            * (1. - smoother(u, 0.09, g.leave + 0.09))
            * g.live[i];
        let rot = expv([
            slope * hold,
            s * (0.063 - 0.037 * g.high) * hold,
            fall * hold,
        ]);
        let att = mul_mat(&mul_mat(&a.axes[i], &rot), &tr(&a.axes[i]));
        for (j, fraction) in [(2, 0.87), (3, 1.), (6, 0.844), (32, 0.844)] {
            r[j] = mul_mat(&blend(&IDENTITY, &att, fraction), &r[j]);
        }
    }
    let sign = wrist(s) - 3;
    for _ in 0..3 {
        let current = shoulder(a, g.i, s);
        let toward = sub(g.point, current);
        let gap = length(toward) - (0.437 + 0.014 * g.run + 0.021 * g.low);
        if gap < 0.003 {
            break;
        }
        let pivot = add(a.root[g.i], joint_offset(&a.r[g.i], 2));
        let lever = cross(sub(current, pivot), unit(toward));
        let delta = scale(lever, gap / (0.025 + dot3(lever, lever)));
        let mut relative = mv(&tr(&a.axes[g.i]), delta);
        for (v, max) in relative.iter_mut().zip([0.083, 0.071, 0.089]) {
            *v = v.clamp(-max, max)
        }
        for (i, r) in a.r.iter_mut().enumerate() {
            let u = g.dt[i];
            let share =
                smoother(u, -g.attack - 0.107, -0.18) * (1. - smoother(u, 0.117, g.leave + 0.025));
            for (k, w) in [(2, 1.), (3, 0.935), (sign, 0.756), (38 - sign, 0.692)] {
                let rot = expv(scale(relative, w * share * g.live[i]));
                let transform = mul_mat(&mul_mat(&a.axes[i], &rot), &tr(&a.axes[i]));
                r[k] = mul_mat(&transform, &r[k]);
            }
        }
    }
}

fn limit_view(a: &mut Body, attention: f64) {
    for (r, pre) in a.r.iter_mut().zip(&a.pre) {
        for (j, cap) in [(4, 0.681), (5, 1.045)] {
            let current = blend(&pre[j], &r[j], attention);
            let delta = rotvec(&mul_mat(&tr(&r[3]), &current));
            let size = length(delta);
            let bounded = limit(size, 0., cap, 0.076);
            let trim = (1. - (bounded / size.max(0.00001)).min(1.))
                * smoother(size, cap - 0.266, cap + 0.022);
            r[j] = mul_mat(&r[3], &expv(scale(delta, 1. - trim)));
        }
    }
}

fn forecast(
    base: &Body,
    cfg: &Value,
    jobs: &[(usize, Parcel)],
    denied: &[(usize, bool)],
    adjust: impl Fn(&Body, &mut Goal),
) -> Journey {
    let mut a = base.clone();
    let trips = requests(&mut a, jobs, denied, &adjust);
    let mut goals = std::mem::take(&mut a.goals);
    let mut spare = Vec::new();
    if is_along(cfg) {
        for (i, g) in goals.iter_mut().enumerate().filter(|(_, g)| usable(g)) {
            let force = ease(g.speed, 1.75, 3.316) * ease(g.depth, 0., 0.459);
            if force < 0.001 {
                continue;
            }
            let power =
                force * field(cfg, "spare_reach", 0.) * (1. - 0.44 * ease(g.width, 0.482, 0.681));
            spare.push((i, g.depth, g.low, g.live.clone(), power));
            g.depth *= 1. - 0.476 * power;
            g.low *= 1. - 0.323 * power;
        }
    }
    a.goals = goals;
    pass::low_step(&mut a, None);
    pass::anchor_torso(&mut a);
    for (i, _, _, _, w) in &spare {
        for live in &mut a.goals[*i].live {
            *live *= 1. - 0.321 * w
        }
    }
    pass::raising(&mut a);
    let mut goals = std::mem::take(&mut a.goals);
    for g in goals.iter().filter(|g| usable(g)) {
        chest(&mut a, g)
    }
    for (i, depth, low, live, _) in spare {
        let g = &mut goals[i];
        g.depth = depth;
        g.low = low;
        g.live = live;
    }
    a.goals = goals;
    pass::aim_pass(&mut a);
    limit_view(&mut a, field(cfg, "attention", 1.));
    pass::opposite(&mut a);
    Journey {
        body: a,
        trips,
        carry: vec![],
    }
}

fn predict(a: &Body, g: &Goal) -> usize {
    let factor = ease(g.width, 0.376, 0.601);
    let cost = (0.101 + 0.038 * g.low) * g.depth * (0.49 + 0.51 * factor);
    let shift = (cost / g.speed.max(1.03)).min(0.14);
    closest(a.t.len(), |i| {
        let lag = a.t[i] - g.t;
        if lag < -0.00001 || lag > (0.165 / g.speed.max(0.945)).min(0.157) {
            return 99999.;
        }
        let diff = mv(&tr(&a.axes[i]), sub(g.point, shoulder(a, i, g.s)));
        let residual = ((length(diff) - 0.448) / 0.073).clamp(0., 4.);
        let forward = ((0.114 - diff[2]) / 0.096).clamp(0., 4.);
        squared(residual)
            + 0.52 * squared(forward)
            + 0.78 * squared((lag - 0.55 * shift) / 0.138)
            + squared(((lag - 0.131) * 47.).max(0.))
    })
}

pub(super) fn guide_body(
    base: &Body,
    cfg: &Value,
    jobs: &[(usize, Parcel)],
    denied: &[(usize, bool)],
) -> Journey {
    let mut guess = forecast(base, cfg, jobs, denied, |_, _| {});
    let mut corrections = Vec::new();
    for f in &guess.trips {
        let g = &f.incoming;
        if !usable(g) || g.abort || g.depth < 0.163 || g.speed > 2.586 {
            continue;
        }
        let k = predict(&guess.body, g);
        if k > g.i
            && f.outgoing
                .as_ref()
                .is_none_or(|d| d.t - guess.body.t[k] > 0.778)
        {
            corrections.push((g.point, k));
        }
    }
    if !corrections.is_empty() {
        guess = forecast(base, cfg, jobs, denied, |a, g| {
            if !g.outer && !g.place {
                if let Some((_, i)) = corrections.iter().find(|(pt, _)| *pt == g.point) {
                    later(a, g, *i)
                }
            }
        });
    }
    if is_along(cfg) {
        let eligible = |g: &Goal| usable(g) && !g.place && g.depth > 0.072 && g.speed > 1.75;
        if guess.body.goals.iter().any(eligible) {
            return forecast(base, cfg, jobs, denied, |a, g| {
                if let Some(prev) = guess
                    .body
                    .goals
                    .iter()
                    .find(|x| x.point == g.point && x.place == g.place)
                {
                    if eligible(prev) {
                        along::meet_near(a, g, cfg)
                    }
                    if prev.i > g.i && !g.outer {
                        later(a, g, prev.i)
                    }
                }
            });
        }
    }
    guess
}
