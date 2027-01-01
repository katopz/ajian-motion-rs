//! Register contact events and keep each prop on the original table until
//! the transfer, even if the destination changes after pickup.
use super::*;

pub(super) fn stamp(t: f64) -> f64 {
    format!("{t:.5}").parse().expect("finite time")
}

pub(super) fn events(j: &Journey) -> Vec<(String, f64)> {
    let a = &j.body;
    let mut out: Vec<(String, f64)> = serde_json::from_value(a.cues.clone()).expect("gait cues");
    for (_, t) in &mut out {
        *t = stamp(*t)
    }
    let mut push = |label: &str, t: f64| out.push((label.to_owned(), stamp(t)));
    for f in &j.trips {
        let g = &f.incoming;
        if usable(g) {
            let look = (g.t - g.attack - 0.383).max(0.).max(g.p.notice);
            let start = (g.t - g.attack).max(0.).max(g.p.notice);
            if !g.abort || g.p.cancel > look {
                push("视线转向", look)
            }
            if !g.abort || g.p.cancel > start {
                push("伸手", start)
            }
        }
        if f.got {
            push(
                if f.s < 0. {
                    "左手拿起"
                } else {
                    "右手拿起"
                },
                a.t[g.touch],
            )
        } else if g.abort {
            push("取消", g.p.cancel)
        } else if g.busy || g.blocked {
            push("手上有东西", g.t)
        } else {
            push("经过", g.t)
        }
        if let Some(d) = &f.outgoing {
            if f.placed {
                push("看向放置处", (d.t - d.attack - 0.334).max(0.));
                push("放下", a.t[d.touch]);
                push("回到摆臂", a.t[a.t.len() - 1].min(d.t + d.leave + 0.121));
            } else if f.got {
                push("保留手中物品", d.t)
            }
        }
    }
    out
}

fn table(a: &Body, g: &Goal, height: f64) -> Vec<Value> {
    let angle = a.heading[g.near] + g.s * PI * 0.5;
    let position = sub(
        add(g.point, turned(&ry(angle), 0., 0., 0.149)),
        scale(EY, g.h),
    );
    if height < 0.019 {
        return vec![];
    }
    if height < 0.317 {
        return object::place_parts(
            position,
            ry(angle),
            vec![
                object::box_part(
                    [0., 0.5 * height - 0.011, 0.],
                    [0.641, height - 0.021, 0.391],
                    [0.438, 0.585, 0.519],
                ),
                object::box_part(
                    [0., height - 0.011, 0.],
                    [0.653, 0.022, 0.409],
                    [0.831, 0.677, 0.478],
                ),
            ],
        );
    }
    object::stand_table(position, height, angle, 0.663, 0.411)
}

fn item_name(f: &Trip) -> String {
    if !f.item.name.is_empty() {
        return f.item.name.clone();
    }
    let label = match f.item.kind.as_str() {
        "cup" => "茶杯",
        "bottle" => "水瓶",
        "orange" => "橙子",
        _ => "红球",
    };
    format!("{label}{}", f.idx + 1)
}

fn object_path(a: &Body, f: &Trip, still: bool) -> object::Object {
    let g = &f.incoming;
    let mut center = vec![g.point; a.t.len()];
    let mut rotation = vec![IDENTITY; a.t.len()];
    if f.got {
        let handover = a.t[g.touch];
        for (i, &t) in a.t.iter().enumerate() {
            if still && i < g.touch {
                continue;
            }
            let mut grab = smoother(t, handover - 0.014, handover + 0.061 - 0.023 * g.run);
            center[i] = mix3(g.point, f.actual[i], grab);
            if let Some(d) = f.outgoing.as_ref().filter(|_| f.placed) {
                let end = a.t[d.touch];
                let leave = smoother(t, end - 0.068 + 0.017 * d.run, end + 0.032);
                center[i] = mix3(center[i], d.point, leave);
                grab *= 1. - leave;
            }
            if f.item.vessel() {
                let delta = rotvec(&align(EY, f.vertical[i]));
                let tilt = if f.item.kind == "cup" { 0.132 } else { 0.276 };
                let amount = (tilt / length(delta).max(0.01)).min(1.) * grab;
                rotation[i] = expv(scale(delta, amount));
            }
        }
    }
    let parts = object::stand_object(&f.item.kind, f.item.radius, f.item.size_m());
    object::object_motion(&item_name(f), &a.t, &center, &rotation, parts, None, None)
}

pub(super) fn scene(j: &Journey, tables: Vec<(Goal, f64)>, still: bool) -> Value {
    let a = &j.body;
    let lo = a.path.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min) - 2.41;
    let hi = a
        .path
        .iter()
        .map(|p| p[2])
        .fold(f64::NEG_INFINITY, f64::max)
        + 2.14;
    let width = a.path.iter().map(|p| p[0].abs()).fold(0., f64::max) * 2. + 4.78;
    let mut blocks = object::flat_room(lo, hi, width);
    let mut objects = Vec::with_capacity(j.trips.len() + 1);
    if !j.carry.is_empty() {
        let s = if a.occupied == "right" { 1. } else { -1. };
        let held = skill_grip::holding_point(&a.r, &a.root, s, &j.carry);
        let orientation: Vec<_> =
            a.r.iter()
                .zip(&j.carry)
                .map(|(r, shape)| {
                    let axis = mv(&r[wrist(s)], shape.axis);
                    expv(scale(rotvec(&align(EY, axis)), 0.436))
                })
                .collect();
        objects.push(object::object_motion(
            "随身水瓶",
            &a.t,
            &held,
            &orientation,
            object::stand_object("bottle", 0.033, 0.177),
            None,
            None,
        ));
    }
    let point_key = |g: &Goal| g.point.map(stamp);
    let mut placed = Vec::new();
    for f in &j.trips {
        blocks.extend(table(a, &f.incoming, f.item.start[2]));
        if let (Some(g), Some(mark)) = (&f.outgoing, f.item.finish) {
            blocks.extend(table(a, g, mark[2]));
            placed.push(point_key(g))
        }
        objects.push(object_path(a, f, still));
    }
    for (g, h) in tables {
        let key = point_key(&g);
        if !placed.contains(&key) {
            blocks.extend(table(a, &g, h));
            placed.push(key);
        }
    }
    object::object_tracks(&objects, blocks, a.hz, a.t.len())
}
