//! Brake, take weight for a moment and leave again as one speed program. A
//! short wait overlaps the shoulders of the arriving and the departing ramp.
use super::{
    super::{
        balance::joint_solve,
        changes::finish_around,
        course,
        feet::{knee_at, rocker},
        field, refuse,
        signal::{idct, interp},
        skill_route,
        state::{Channels, Col, Foot, Gait, Ramp, State, Stop},
        vectors::*,
        weights::group,
    },
    Response,
};
use crate::{
    format::AjianError,
    linalg::{dot3, Mat3, Vec3},
    scipy_interp::Pchip,
};
use serde_json::{json, Value};
use std::f64::consts::PI;

struct Ready {
    alert: f64,
    pressure: f64,
    learn: f64,
    hands: f64,
}

/// One pass through a full stop: how much it is a transfer of support rather
/// than a stand, and how long the request holds it.
#[derive(Clone, Copy)]
struct Pass {
    /// Indices of the braking and the leaving ramp.
    before: usize,
    after: usize,
    stop: usize,
    quick: f64,
    dwell: f64,
}

/// Where a pass owns the pelvis height, and how far below standing it asks.
struct Held {
    gate: Col,
    drop: Col,
}

fn bell(x: f64, centre: f64, width: f64) -> f64 {
    (-0.5 * ((x - centre) / width).powi(2)).exp()
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let (p, powers) = skill_route::course_plan(cfg)?;
    let q = Ready {
        alert: field(cfg, "alert", 0.934),
        pressure: field(cfg, "pressure", 0.88),
        learn: field(cfg, "learn", 1.),
        hands: field(cfg, "active_hands", 0.83),
    };
    let c = p.course.as_ref().expect("a course");
    let holds: Col = c
        .levels
        .iter()
        .filter(|v| v[0] == 0.)
        .map(|v| v[1])
        .collect();
    if !(0.0..=1.).contains(&q.alert)
        || !(0.0..=1.24).contains(&q.pressure)
        || !(0.0..=1.).contains(&q.learn)
        || !(0.0..=1.23).contains(&q.hands)
        || cfg["plan"].as_str().is_some_and(|v| v != "carry")
    {
        return refuse("Invalid readiness or stop model");
    }
    let last = c.levels.len() - 1;
    if last < 2 || c.levels[1..last].iter().all(|v| v[0] != 0.) {
        return refuse("An internal stop between travelling states is required");
    }
    if c.levels
        .iter()
        .any(|v| v[0] > 5.51 || (v[0] > 0. && v[0] < 0.69))
    {
        return refuse("Unsupported speed band");
    }
    if c.turns.windows(2).any(|v| (v[1][1] - v[0][1]).abs() > 75.) {
        return refuse("large-angle reversal should use a change-of-direction task");
    }
    if cfg["pause_type"] != "pass" {
        return refuse("Only a passing stop is supported");
    }
    let (timed, mut ramps, mut stops) = course::schedule_levels(&p, &powers)?;
    let (timed, passes) = reduce_wait(timed, &q, &holds, &mut ramps, &mut stops);
    let mut a = course::timeline(timed, ramps, stops)?;
    let held: Vec<Held> = passes
        .iter()
        .filter_map(|s| engage(&mut a, s, &q))
        .collect();
    for s in &passes {
        arm_contact(&mut a, s, &q);
    }
    let brace = cushion(&mut a);
    let (solved, _) = finish_around(
        a,
        |a, feet| {
            for (f, s) in feet.iter_mut().zip([-1., 1.]) {
                float_leg(a, f, &brace);
                line_stop(a, f, s);
            }
        },
        |a, feet, hip, top| match_load(a, feet, hip, top, &brace, &held),
    );
    let events: Vec<Value> = passes
        .iter()
        .flat_map(|s| {
            let a = &solved.a;
            [
                json!(["减速承重", a.ramps[s.before].tm]),
                json!(["换重心", a.stops[s.stop].at]),
                json!(["再出发", a.ramps[s.after].tm]),
            ]
        })
        .collect();
    Ok(Response {
        rows: solved.rows(),
        events: json!(events),
        props: json!({}),
    })
}

/// The flat tails of the two ramps are not part of the requested wait.
fn reduce_wait(
    mut timed: Gait,
    q: &Ready,
    holds: &[f64],
    ramps: &mut [Ramp],
    stops: &mut [Stop],
) -> (Gait, Vec<Pass>) {
    let sharp = timed.course.as_ref().expect("a course").sharp;
    let (mut cuts, mut passes): (Vec<[f64; 2]>, Vec<Pass>) = (vec![], vec![]);
    for (k, (s, &dwell)) in stops.iter_mut().zip(holds).enumerate() {
        let (Some(before), Some(after)) = (s.before, s.after) else {
            continue;
        };
        let (i, j) = (&ramps[before], &ramps[after]);
        let leave = j.tc - j.dt;
        let delay = (leave - i.t1).max(0.);
        let quick = (1. - smoother(delay, 0.171, 0.86)) * q.alert;
        let flow = ease(0.48 * (i.hi + j.hi), 1.31, 3.6);
        let desired = 0.58 - 0.182 * flow + 0.022 * (1. - sharp);
        let span = 0.176 + 0.135 * flow;
        let spare = |dt: f64| (dt * span + 0.082).min((dt - desired).max(0.));
        let advance = (i.dt * 0.431).min(spare(i.dt) * quick);
        let recover = (j.dt * 0.404).min(spare(j.dt) * quick);
        s.at -= cuts.iter().map(|c| c[1]).sum::<f64>() + advance;
        cuts.extend([[i.t1, advance], [leave, recover]]);
        passes.push(Pass {
            before,
            after,
            stop: k,
            quick,
            dwell,
        });
    }
    let shift = |t: f64| {
        let gone = cuts.iter().filter(|c| t > c[0] + 0.001);
        t - gone.map(|c| c[1]).sum::<f64>()
    };
    for s in stops
        .iter_mut()
        .filter(|s| s.before.is_none() || s.after.is_none())
    {
        s.at = shift(s.at);
    }
    for r in ramps {
        let by = shift(r.tc) - r.tc;
        r.tc += by;
        r.t1 += by;
    }
    timed.seconds -= cuts.iter().map(|c| c[1]).sum::<f64>();
    // Burst times stay strictly increasing.
    let mut last = f64::NEG_INFINITY;
    for node in &mut timed.burst {
        let at = shift(node[0]);
        last = if at <= last { last + 0.009 } else { at };
        node[0] = last;
    }
    (timed, passes)
}

/// The fitted response to braking (`leaving` false) or leaving at speed `v`.
fn profile(leaving: bool, v: f64, u: &[f64]) -> Channels {
    let d = group("restart");
    let (speed, grid) = (d.vec("v"), d.vec("t"));
    let k = speed.partition_point(|&s| s < v).clamp(1, speed.len() - 1);
    let terms = d.arr("terms");
    let (modes, width) = (terms.shape[2], terms.shape[3]);
    let size = modes * width;
    let row = |k: usize| &terms.data[(usize::from(leaving) * speed.len() + k) * size..][..size];
    let w = lin(v, speed[k - 1], speed[k]);
    let mixed: Col = row(k - 1)
        .iter()
        .zip(row(k))
        .map(|(x, y)| mix(*x, *y, w))
        .collect();
    let curves = idct(&mixed, width, grid.len());
    let columns: Vec<Col> = (0..width)
        .map(|c| curves.iter().map(|r| r[c]).collect())
        .collect();
    let rows: Vec<Col> = u
        .iter()
        .map(|&u| columns.iter().map(|c| interp(u, grid, c)).collect())
        .collect();
    Channels::from_rows(d.text("names"), &rows)
}

/// Keep the arriving and the leaving load on the same two footprints.
fn engage(a: &mut State, s: &Pass, q: &Ready) -> Option<Held> {
    let (i, j) = (&a.ramps[s.before], &a.ramps[s.after]);
    let (v0, v1, tm0, tm1) = (i.hi, j.hi, i.tm, j.tm);
    let sharp = a.p.course.as_ref().expect("a course").sharp;
    let working = s.quick * (0.72 + 0.28 * sharp);
    if working < 0.0001 {
        return None;
    }
    let flow = ease(0.52 * v0 + 0.48 * v1, 1.32, 3.45);
    let r0 = profile(false, v0, &a.col(|k| a.t[k] - i.tc));
    let r1 = profile(true, v1, &a.col(|k| a.t[k] - j.tc));
    let stop = &mut a.stops[s.stop];
    stop.width = mix(stop.width, 0.17 + 0.105 * flow, 0.652 * working);
    let aim = 0.103 + 0.163 * flow + 0.038 * ease(v1, 2., 5.);
    stop.bias = mix(stop.bias, aim, 0.879 * working);
    let (at, sign) = (stop.at, stop.sign);
    let p0 = ease(v0, 1.38, 3.58);
    let p1 = ease(v1, 1.37, 3.55);
    let (mut gate, mut drop) = (Col::new(), Col::new());
    for k in 0..a.n() {
        let t = a.t[k];
        let trust0 = q.learn * r0["confidence"][k];
        let trust1 = q.learn * r1["confidence"][k];
        let arrive = smoother(t, tm0 - 0.413, tm0 + 0.034);
        let depart = 1. - smoother(t, tm1 - 0.015, tm1 + 0.344);
        let prog = smoother(t, tm0 - 0.08, tm1 + 0.064);
        let g = working * arrive * depart;
        let active = 0.92
            * ease(t, tm0 - 0.422, tm0 + 0.046)
            * (1. - ease(t, tm1 - 0.068, tm1 + 0.357))
            * working;
        // The hip minimum of braking is the best measured part of the fit.
        let dip = limit(0.876 - r0["height"][k], 0.008, 0.171, 0.009);
        let low = mix(0.018 + 0.095 * p0, dip, 0.63 * trust0);
        let h = mix(low, 0.035 + 0.067 * p1, prog)
            + 0.025 * flow * bell(t, at, 0.278)
            + 0.023 * p1 * bell(t, tm1 - 0.117, 0.147);
        a.low_hip[k] = mix(a.low_hip[k], h * q.pressure, g);
        let pitch0 = mix(
            0.059 + 0.123 * p0,
            0.05 + limit(r0["pitch"][k], 0.014, 0.254, 0.015),
            0.131 * trust0,
        );
        let pitch1 = mix(
            0.129 + 0.354 * p1,
            limit(r1["pitch"][k], 0.061, 0.662, 0.015),
            0.747 * trust1,
        );
        let goal = mix(pitch0, pitch1, smoother(t, tm0 - 0.06, tm1 - 0.048));
        a.lean_w[k] = mix(a.lean_w[k], 1., active);
        a.lean_f[k] = mix(a.lean_f[k], goal, active);
        a.lean_rib[k] = mix(a.lean_rib[k], 0.894 * goal + 0.057, active);
        a.add_hip_pitch[k] = mix(a.add_hip_pitch[k], 0.451 * goal + 0.043, active);
        // Move over the new supporting foot while the old leg still recovers.
        a.sway[k] += sign * (0.024 + 0.023 * flow) * g * (1. - 1.94 * prog);
        a.depth[k] += g * (0.013 + 0.029 * flow) * (prog - 0.57);
        a.pose_lead[k] += sign * 0.082 * g * (0.76 - 1.67 * prog);
        a.extra_roll[k] += 0.024 * sign * active * (0.83 - 1.93 * prog);
        a.gaze_lead[k] += 0.016 * sign * g * (0.52 - prog);
        a.eyes[k] += g * (0.025 + 0.034 * flow) * (1. - 0.85 * prog);
        a.head_idle[k] *= 1. - active;
        a.armrest.as_mut().expect("a stop rests the arms")[k] *= 1. - active;
        a.root[k] = add(a.path[k], turned(&a.r[k], a.sway[k], 0., a.depth[k]));
        gate.push(g);
        drop.push(h * q.pressure);
    }
    Some(Held { gate, drop })
}

/// Start the next counter-swing while both feet still agree about support.
fn arm_contact(a: &mut State, s: &Pass, q: &Ready) {
    let (i, j) = (&a.ramps[s.before], &a.ramps[s.after]);
    let (tm0, tm1) = (i.tm, j.tm);
    let (fast0, fast1) = (ease(i.hi, 1.45, 3.892), ease(j.hi, 1.4, 3.741));
    let Stop { at, sign, .. } = a.stops[s.stop];
    let energy = q.hands * a.p.course.as_ref().expect("a course").readiness;
    let t = a.t.clone();
    let weight = a.col(|k| {
        let incoming = 1. - smoother(t[k], at - 0.194, at + 0.098);
        0.14 + 0.71 * mix(fast0, fast1, 1. - incoming)
    });
    let force = 1. - smoother(s.dwell, 0.236, 0.803);
    let activity = a.col(|k| {
        let free = smoother((t[k] - at).abs() - 0.5 * s.dwell, 0.02, 0.319);
        let ready = smoother(t[k], tm0 - 0.141, tm0 + 0.261)
            * (1. - smoother(t[k], tm1 - 0.281, tm1 + 0.229));
        ((1. - force) * free + force) * ready * energy * (0.668 + 0.332 * s.quick)
    });
    let lead = a.col(|k| smoother(t[k], tm0 + 0.044, tm1 + 0.12));
    // The forearm follows later than the shoulder.
    let late = a.shift(&lead, -0.057);
    let armrest = a.armrest.as_mut().expect("a stop rests the arms");
    for k in 0..t.len() {
        armrest[k] *= 1. - (activity[k] * 0.93).clamp(0., 1.);
        a.armlife[k] = mix(a.armlife[k], 0.889 + 0.11 * weight[k], 0.84 * activity[k]);
        a.eyes[k] += 0.018 * activity[k] * (0.5 - lead[k]);
    }
    for (side, key) in [(-1., "l_"), (1., "r_")] {
        let amount = |k: usize| -side * sign * (0.076 + 0.254 * weight[k]);
        let gain = |k: usize| activity[k] * 0.533;
        a.y.edit(&format!("{key}up_arm"), |k, v| {
            let goal = -(0.202 + 0.261 * weight[k]) + amount(k) * (1. - 2. * lead[k]);
            mix(v, goal, gain(k))
        });
        a.y.edit(&format!("{key}fore"), |k, v| {
            let goal = 0.241 + 0.42 * weight[k] + amount(k) * (1. - 2. * late[k]);
            mix(v, goal, gain(k))
        });
        a.y.edit(&format!("{key}out_arm"), |k, v| {
            mix(v, 0.205 + 0.067 * weight[k], gain(k))
        });
    }
}

/// Take the braking load early. Returns how strongly each frame is braced.
fn cushion(a: &mut State) -> Col {
    let mut brace = vec![0.; a.n()];
    let events = a.stops.iter().flat_map(|s| [s.before, s.after]).flatten();
    for r in events.map(|k| &a.ramps[k]) {
        let force = ease(r.hi, 1.68, 3.671);
        if force < 0.001 {
            continue;
        }
        for (k, t) in a.t.iter().enumerate() {
            let u = t - r.tm;
            let (load, shift, trend) = if r.way > 0. {
                let load = smoother(u, -0.132, 0.132) * (1. - smoother(u, 0.527, 0.821));
                (load, bell(u, 0.184, 0.245), 0.064)
            } else {
                let load = smoother(u, -0.712, -0.392) * (1. - smoother(u, 0.056, 0.323));
                (load, bell(u, -0.173, 0.204), 0.408)
            };
            a.forward_support[k] *= 1. - shift * force * trend;
            brace[k] += force * load;
        }
    }
    brace.iter_mut().for_each(|x| *x = x.clamp(0., 1.));
    brace
}

/// Move a foot to a new pitch and toe angle about the same floor contact.
fn repitch(a: &State, f: &mut Foot, k: usize, pitch: f64, toe: f64) {
    let (h, z) = rocker(&a.p, f.p[k], f.toe[k]);
    let (h1, z1) = rocker(&a.p, pitch, toe);
    f.ank[k] = add(f.ank[k], turned(&ry(f.yaw[k]), 0., h1 - h, z1 - z));
    (f.p[k], f.toe[k]) = (pitch, toe);
}

/// The free heel relaxes earlier when the next task is braking.
fn float_leg(a: &State, f: &mut Foot, brace: &[f64]) {
    let active = a.col(|k| {
        brace[k] * smoother(f.lift[k], 0.011, 0.16) * (1. - smoother(f.lock[k], 0.433, 0.981))
    });
    let drop = a.col(|k| {
        let y = f.p[k];
        ((1.406 - y).min(0.) - 0.115 * ease(y, 0.27, 1.27)) * active[k] * 0.67
    });
    for (k, d) in smooth(&drop, a.p.hz * 0.026).into_iter().enumerate() {
        let (pitch, toe) = (f.p[k] + d, f.toe[k] + d);
        repitch(a, f, k, pitch, toe);
        let explicit = f.explicit.as_mut().expect("set by the shoe");
        explicit[k] = explicit[k].max(0.812 * active[k]);
    }
}

/// One broad rise and an earlier reach into the braking footprint.
fn line_stop(a: &State, f: &mut Foot, s: f64) {
    let n = a.p.hz;
    for stop in &a.stops {
        let Some(r) = stop.before.map(|k| &a.ramps[k]).filter(|r| r.s == s) else {
            continue;
        };
        let active = ease(r.hi, 2.117, 4.111);
        if active == 0. {
            continue;
        }
        // The release comes from the preceding support, not a nominal phase.
        let held = |k: &usize| r.d[*k] < -0.66 && r.d[*k] > -1.867 && f.lock[*k] > 0.616;
        let Some(i) = (0..a.n()).rev().find(held) else {
            continue;
        };
        let j = a.t.partition_point(|&t| t < r.tm - 0.012 + 0.011);
        if i + (0.196 * n) as usize >= j || j >= a.n() {
            continue;
        }
        let soft = 0.762 * active;
        let peak = (0.327 + 0.02 * active).clamp(0.312, 0.373);
        let warp = Pchip::new(&[0., peak, 0.82, 1.], &[0., 0.5, 0.837, 1.]);
        let ground: Vec<Vec3> = (i..=j)
            .map(|k| {
                let (h, z) = rocker(&a.p, f.p[k], f.toe[k]);
                sub(f.ank[k], turned(&ry(f.yaw[k]), 0., h, z))
            })
            .collect();
        let (start, end) = (ground[0], ground[j - i]);
        let way = turned(&ry(stop.h), 0., 0., 1.);
        let calm_p = smooth(&f.p[i..=j], n * 0.032);
        let calm_toe = smooth(&f.toe[i..=j], n * 0.031);
        let explicit = f.explicit.as_mut().expect("set by the shoe");
        for (m, mut point) in ground.into_iter().enumerate() {
            let k = i + m;
            let phase = ((a.t[k] - a.t[i]) / (a.t[j] - a.t[i])).clamp(0., 1.);
            let gate = smoother(phase, 0., 0.182) * (1. - smoother(phase, 0.77, 1.));
            let wave = (warp.eval(phase) * PI).sin().powi(2);
            let high = mix(start[1], end[1], phase) + wave * (0.241 + 0.021 * (r.hi - 4.51));
            let high = mix(point[1], high, soft * gate);
            let flight = phase * phase * (3. - 2. * phase);
            let flight = mix(flight, smoother(phase, 0., 1.), 0.204);
            let along = dot3(sub(mix3(start, end, flight), point), way);
            let change = limit(along, -0.179, 0.169, 0.017) * soft * gate * 0.915;
            point = add(point, scale(way, change));
            point[1] = high;
            // Dampen toe flutter at the top of the lift.
            f.p[k] = mix(f.p[k], calm_p[m], soft * gate * 0.712);
            f.toe[k] = mix(f.toe[k], calm_toe[m], soft * gate * 0.712);
            let (h, z) = rocker(&a.p, f.p[k], f.toe[k]);
            f.ank[k] = add(point, turned(&ry(f.yaw[k]), 0., h, z));
            f.lift[k] = mix(f.lift[k], high.max(0.), gate * soft);
            explicit[k] = explicit[k].max(gate * soft);
        }
    }
}

/// Settle the height request against support reach, then fit the knees to it.
fn match_load(
    a: &mut State,
    feet: &mut [Foot; 2],
    hip: &[Mat3],
    top: &[f64],
    brace: &[f64],
    held: &[Held],
) {
    let n = a.p.hz;
    let legs = [69, 83];
    let threat = a.col(|k| 0.014 * softplus((a.desired[k] - top[k] + 0.019) / 0.014));
    let reaction = smooth(&threat, n * 0.046);
    let raw =
        a.col(|k| a.desired[k] - brace[k] * 0.38 * (reaction[k] + (0.42 * threat[k]).min(0.059)));
    let calm = smooth(&raw, n * 0.041);
    let mut target = a.col(|k| mix(raw[k], calm[k], 0.81 * brace[k]));
    for s in held {
        let slow = smooth(&target, 0.086 * n);
        let aim = a.col(|k| {
            let aim = 0.876 - s.drop[k] + 0.22 * (target[k] - slow[k]);
            mix(target[k], aim.min(top[k] - 0.009), 0.883 * s.gate[k])
        });
        let goal = smooth(&aim, 0.036 * n);
        target = a.col(|k| mix(target[k], goal[k], (1.36 * s.gate[k]).min(1.)));
        for (j, f) in legs.into_iter().zip(feet.iter_mut()) {
            let knee = smooth(&knee_at(a, f, hip, j, &goal, [-0.951, 0.983]), 0.028 * n);
            for (k, bend) in f.bend.iter_mut().enumerate() {
                *bend = mix(*bend, knee[k], 0.86 * s.gate[k]);
            }
        }
    }
    for (j, f) in legs.into_iter().zip(feet.iter_mut()) {
        let knee = knee_at(a, f, hip, j, &target, [-0.951, 0.975]);
        let soft = smooth(&knee, 0.034 * n);
        for k in 0..a.n() {
            let angle = 0.48 * knee[k] + 0.52 * soft[k];
            let force = mix(0.773, 0.681, smoother(f.lock[k], 0.12, 0.88));
            f.bend[k] = mix(f.bend[k], angle, brace[k] * force);
        }
    }
    a.desired = target;
    joint_solve(a, feet, hip);
}
