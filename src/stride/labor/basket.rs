//! Shovel soil into one basket. The swing ends over its rim, and the clods
//! fly only where the throw can really take them.
use crate::format::AjianError;
use crate::linalg::{mul_mat, mv, Vec3};
use crate::rig::IDENTITY;
use crate::stride::{
    refuse,
    skill_gaze::{flat, wrap, yaw},
    skill_object::*,
    skill_tool::{
        ahead, cues, respond,
        scene::tube,
        soil::{self, Digging, Earthwork, Spade},
        soil_scene::{picked_up, shovel},
        within, Scene,
    },
    skills::Response,
    vectors::*,
};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
struct Basket {
    #[serde(rename = "basket_radius")]
    radius: f64,
    #[serde(rename = "basket_height")]
    rim: f64,
    #[serde(rename = "basket_offset")]
    offset: f64,
    /// How early the trunk follows the throw, in seconds.
    lead: f64,
    /// How much of the longer foot exchange applies.
    #[serde(default)]
    step_flow: f64,
}

impl Basket {
    /// A woven wall around a bed of soil.
    fn parts(&self) -> Vec<Value> {
        const RIM: Vec3 = [0.81, 0.55, 0.313];
        let (r, h) = (self.radius, self.rim);
        let wall = json!([
            [0, 0],
            [0, r * 0.77],
            [0.045, r * 0.815],
            [h * 0.92, r],
            [h * 0.97, r + 0.006, RIM],
            [h, r + 0.002],
            [h, r - 0.018],
            [h - 0.022, r - 0.022, [0.659, 0.394, 0.222]],
            [0.04, 0.74 * r],
            [0.04, 0.]
        ]);
        let mut parts = vec![
            turned_part([0.; 3], wall, [0.756, 0.5, 0.299], 40),
            cylinder(
                [0., h * 0.277, 0.],
                0.812 * r,
                h * 0.428,
                [0.358, 0.213, 0.138],
                None,
                40,
            ),
        ];
        for f in [0.116, 0.271, 0.45, 0.64, 0.8, 0.921] {
            let off = r * (0.793 + 0.235 * f);
            let band = json!([
                [-0.008, off - 0.003],
                [-0.003, off + 0.006],
                [0.006, off + 0.008],
                [0.009, off - 0.004]
            ]);
            let edge = f == 0.116 || f == 0.921;
            let tone = if edge { DEEP } else { RIM };
            parts.push(turned_part([0., h * f, 0.], band, tone, 40));
        }
        for s in [-1., 1.] {
            for v in [-0.056, 0.056] {
                parts.push(tube(
                    [s * (r - 0.022), h - 0.037, v],
                    [s * (r + 0.047), h - 0.019, v],
                    0.011,
                    DEEP,
                ));
            }
            parts.push(tube(
                [s * (r + 0.047), h - 0.019, -0.069],
                [s * (r + 0.047), h - 0.019, 0.069],
                0.014,
                GOLD,
            ));
        }
        parts
    }
}

/// Under the middle of all throws, as the shovel goes without a basket.
fn stand_at(a: &Digging, spade: &Spade, b: &Basket) -> Vec3 {
    let scoops = a.clock.n;
    let sum = (0..scoops).fold([0.; 3], |sum, k| {
        let j = a.frame_of(k, 0.79);
        add(
            sum,
            add(spade.base[j], mv(&spade.rot[j], [0., -0.15, 0.06])),
        )
    });
    let middle = flat(scale(sum, 1. / scoops as f64));
    add(middle, [-0.117 * a.sign, 0., b.offset - 0.045])
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let bad = |e: serde_json::Error| AjianError::Message(e.to_string());
    let b = Basket::deserialize(cfg).map_err(bad)?;
    let p = Earthwork::deserialize(cfg).map_err(bad)?;
    if !within(b.step_flow, 0., 1.) {
        return refuse("step_flow ranges from 0 to 1");
    }
    let ok = !p.snow()
        && within(b.radius, 0.244, 0.345)
        && within(b.rim, 0.27, 0.44)
        && b.offset.abs() <= 0.14
        && within(b.lead, 0., 0.24);
    if !ok {
        return refuse("Outside soil-transfer limits");
    }
    p.check(60.)?;
    let mut a = Digging::new(p);
    let flows = b.step_flow != 0. && a.stance.exchange.is_some();
    if flows {
        a.plant_again([1. + b.step_flow * 0.244, 1. + b.step_flow * 0.217]);
    }
    let (hz, n) = (a.p.hz, a.clock.len());
    let first = soil::handle(&a);
    let target = stand_at(&a, &first, &b);
    let carry = a.clock.col(|i| {
        let phase = a.phase[i].rem_euclid(1.);
        ease(phase, 0.535, 0.762) * ease(phase, 0.963, 0.816)
    });
    // A small correction from the hands to the target. Entry and exit keep
    // the turn that was asked for.
    let more = a.clock.col(|i| {
        let to = yaw(unit(sub(target, flat(first.top[i]))));
        let tool = yaw(scale(first.axis[i], -1.));
        carry[i] * wrap(to - tool).clamp(-0.205, 0.205) * 0.69
    });
    for (h, d) in a.stance.h.iter_mut().zip(smooth(&more, 0.053 * hz)) {
        *h += d;
    }
    a.stance.axes = a.stance.h.iter().copied().map(ry).collect();
    let spade = soil::handle(&a);
    let mut trunk = soil::posture(&a, &spade);
    if flows {
        let bias = a.stance.bias(&a.clock.t, 0.028);
        for (p, v) in trunk.nominal.iter_mut().zip(bias) {
            *p = sub(*p, scale(v, a.p.recovery * b.step_flow));
        }
    }
    let late = ahead(&spade.swing, hz, 0.124, 0.071);
    let early = ahead(&spade.swing, hz, b.lead, 0.071);
    let watch = smooth(&ahead(&carry, hz, 0.171, 0.08), hz * 0.073);
    for i in 0..n {
        let swing = a.sign * RAD * a.p.throw * (late[i] - early[i]);
        trunk.turn[i] += swing * 0.515;
        trunk.twist[i] += swing * 0.911;
        let rim = add(target, scale(EY, b.rim));
        trunk.target[i] = mix3(trunk.target[i], rim, watch[i] * 0.56);
    }
    let (root, r) = soil::balance(&a, &spade, &trunk);
    let (scene, events) = throws(&a, &spade, &b, target)?;
    Ok(respond(&root, &r, hz, cues(events), scene))
}

type Cues = Vec<(String, f64)>;

fn throws(
    a: &Digging,
    spade: &Spade,
    b: &Basket,
    target: Vec3,
) -> Result<(Scene, Cues), AjianError> {
    let (t, hz) = (&a.clock.t, a.p.hz);
    let mut blocks = flat_room(-2.1, 3., 5.);
    blocks.extend(place_parts(target, IDENTITY, b.parts()));
    let mut objects = vec![shovel(a, spade)];
    let mut events: Cues = vec![];
    let mut heap: Option<Vec3> = None;
    for k in 0..a.clock.n {
        let at = |u: f64| a.frame_of(k, u);
        let first = at(0.43);
        let mut from = add(
            spade.base[first],
            mv(&spade.rot[first], [0., -0.212, 0.048]),
        );
        from[1] = 0.;
        if heap.is_none_or(|old| length(flat(sub(from, old))) > 0.14) {
            let parts = vec![
                sphere([0., -0.007, 0.], 0.267, 0.148, [0.523, 0.337, 0.216]),
                sphere([0.039, 0.006, -0.064], 0.151, 0.352, [0.465, 0.287, 0.167]),
            ];
            blocks.extend(place_parts(from, IDENTITY, parts));
            heap = Some(from);
        }
        for (name, u) in [
            ("入土", 0.415),
            ("提铲", 0.588),
            ("转向筐口", 0.708),
            ("卸土", 0.794),
        ] {
            events.push((name.to_owned(), t[at(u)]));
        }
        for j in 0..3 {
            let sign = j as f64 - 1.;
            let release = at(0.783 + j as f64 * 0.012);
            let on_blade = [0.057 * sign, -0.135 - 0.024 * j as f64, 0.067];
            let tip = |i: usize| add(spade.base[i], mv(&spade.rot[i], on_blade));
            let rest = add(from, [0.063 * sign, 0.075, 0.044 * sign]);
            let spread = mv(&ry(2.398 * k as f64 + j as f64 * 2.094), [0.078, 0., 0.017]);
            let level = 0.491 * b.rim + 0.044 + 0.022 * k as f64;
            let to = add(add(target, spread), scale(EY, level));
            let start = tip(release);
            // Released, only gravity changes the vertical speed.
            let up = (0.17 * hz * (start[1] - tip(release - 1)[1])).clamp(-0.04, 0.19);
            if start[1] < b.rim + 0.043 || to[1] > b.rim - 0.009 {
                return refuse("Bucket out of reach for this many scoops");
            }
            let falls = |y: f64| (up + (up * up + 19.62 * (start[1] - y)).sqrt()) / 9.81;
            let duration = falls(to[1]);
            let mut speed = scale(sub(to, start), 1. / duration);
            speed[1] = up;
            if length(flat(speed)) > 2.43 {
                return refuse("The spade is not over the basket");
            }
            let over = sub(add(start, scale(speed, falls(b.rim))), target);
            if length(flat(over)) + 0.059 > b.radius - 0.011 {
                return refuse("Soil would strike the rim");
            }
            let (begin, end) = (t[at(0.37)], t[first] + 0.058);
            let gone = picked_up(spade, release, smoother(t[release], begin, end));
            let (track, turns): (Vec<_>, Vec<_>) = t
                .iter()
                .enumerate()
                .map(|(i, &time)| {
                    if i < release {
                        let u = smoother(time, begin, end);
                        return (mix3(rest, tip(i), u), picked_up(spade, i, u));
                    }
                    let dt = (time - t[release]).clamp(0., duration);
                    let flown = add(start, scale(speed, dt));
                    (
                        sub(flown, scale(EY, 4.905 * dt * dt)),
                        mul_mat(&gone, &xyz(-dt * 4., dt * sign * 2., dt * 2.37)),
                    )
                })
                .unzip();
            let clod = vec![
                sphere([0.; 3], 0.047, 0.78, [0.443, 0.268, 0.16]),
                sphere([0.012, 0.006, 0.031], 0.03, 0.971, [0.623, 0.386, 0.257]),
            ];
            let name = format!("土块{}", 3 * k + j + 1);
            objects.push(object_motion(&name, t, &track, &turns, clod, None, None));
        }
    }
    if let Some(e) = &a.stance.exchange {
        events.push(("挪步换位".to_owned(), e.at[0]));
    }
    events.sort_by(|x, y| x.1.total_cmp(&y.1));
    Ok((Scene { objects, blocks }, events))
}
