//! Blend the continuous approach with measured step responses.
#[cfg(feature = "skills-steps")]
mod corner;
#[cfg(feature = "skills-steps")]
mod energy;
#[cfg(feature = "skills-steps")]
mod landing;
#[cfg(feature = "skills-steps")]
pub(super) mod posture;
#[cfg(feature = "skills-steps")]
mod regulate;
#[cfg(feature = "skills-steps")]
pub(super) mod steps;
#[cfg(feature = "skills-steps")]
mod turn;
#[cfg(feature = "skills-steps")]
struct Branch {
    rows: Vec<Vec<f64>>,
    at: f64,
    t: Vec<f64>,
    clock: Clock,
}
mod clock;
mod foot;
mod legs;
mod model;
use super::{
    field,
    signal::time_noise,
    state::{Channels, Col},
    vectors::*,
};
use crate::{
    format::AjianError,
    linalg::{mv, Vec3},
};
use clock::Clock;
use serde_json::Value;

pub(super) fn stairs(cfg: &Value) -> Result<Vec<Vec<f64>>, AjianError> {
    let mut c = clock::clock(cfg)?;
    let (v, preload) = prepare(&mut c, cfg);
    let feet = [-1., 1.].map(|s| foot::stair_foot(&c, &v, s));
    legs::render(c, feet, preload)
}
/// The same flight with a freely following upper body, and its scenery.
#[cfg(feature = "skills-terrain")]
pub(super) fn free(
    cfg: &Value,
    follow: &posture::Follow,
) -> Result<(Vec<Vec<f64>>, Value), AjianError> {
    let mut c = clock::clock(cfg)?;
    let (v, preload) = prepare(&mut c, cfg);
    let feet = [-1., 1.].map(|s| foot::stair_foot(&c, &v, s));
    let rows = legs::free_rows(&mut c, feet, preload, follow)?;
    Ok((rows, steps::flight_props(&c)))
}
#[cfg(feature = "skills-steps")]
impl Clock {
    fn ground(&self) -> posture::Ground<'_> {
        posture::Ground::Flight {
            up: self.sign > 0.,
            run: self.run != 0.,
            surround: &self.surround,
        }
    }
}
fn prepare(c: &mut Clock, cfg: &Value) -> (Channels, Col) {
    let mut v = model::decode(c);
    let gain = if field(cfg, "response", 1.) == 0. {
        0.
    } else {
        field(cfg, "emphasis", 1.)
    };
    let (tau, height) = model::amplify(c, &mut v, field(cfg, "assertive", 0.71), gain);
    let mut preload = apply(c, &v);
    legs::descending(c, &v, &mut preload, tau, &height, field(cfg, "unload", 1.));
    (v, preload)
}

fn apply(c: &mut Clock, v: &Channels) -> Col {
    let a = &mut c.a;
    let reach = a.shift(&c.stair, 0.124);
    let load = a.shift(&c.stair, 0.025);
    let look = a.shift(&c.stair, 0.289);
    let mean = smooth(&v["height"], 0.267 * a.p.hz);
    let run = c.run;
    let mut preload = Col::with_capacity(a.t.len());
    for i in 0..a.t.len() {
        let w = c.stair[i];
        a.sway[i] = mix(a.sway[i], v["sway"][i], 0.65 * w);
        let z = limit(v["shiftZ"][i], -0.066, 0.137, 0.008);
        a.depth[i] =
            mix(0.029 + 0.118 * run, z, c.surround[i]) + a.depth[i] * (1. - 0.83 * c.surround[i]);
        a.root[i] = add(a.path[i], mv(&a.r[i], [a.sway[i], 0., a.depth[i]]));
        a.root[i][1] = 0.;
        let h = v["height"][i];
        a.vertical[i] = mix(a.vertical[i], h - mean[i], w * 0.89);
        preload.push(limit(h, 0.735, 0.907, 0.017));
        let forward = limit(v["pitch"][i], -0.047, 0.482, 0.027);
        a.extra_lean[i] += (forward - (a.y["pitch"][i] * 0.73 + 0.031)) * 0.908 * reach[i];
        a.add_hip_pitch[i] += (limit(v["hip_pitch"][i], -0.233, 0.341, 0.015)
            - (-0.042 + run * 0.146))
            * 0.814
            * reach[i];
        a.eyes[i] += (limit(v["head_pitch"][i] * 0.86, -0.021, 0.421, 0.015) - 0.025) * look[i];
        a.gaze_lead[i] += limit(v["head_yaw"][i], -0.133, 0.133, 0.015) * 0.44 * reach[i];
    }
    for (k, weight, amp) in [
        ("hip_yaw", 0.76, 1.),
        ("hip_roll", 0.94, 1.05),
        ("chest_yaw", 0.767, 1.05),
        ("chest_roll", 0.912, 1.05),
        ("side_bend", 0.765, 1.),
    ] {
        a.y.edit(k, |i, x| mix(x, v[k][i] * amp, weight * load[i]));
    }
    for s in ["l_", "r_"] {
        for (k, lo, hi, scale) in [
            ("up_arm", -1.22, 0.73, 0.605),
            ("fore", -0.63, 1.94, 0.644),
            ("out_arm", 0.048, 0.43, 0.53),
            ("out_fore", -0.44, 0.374, 0.568),
        ] {
            let key = format!("{s}{k}");
            a.y.edit(&key, |i, x| {
                mix(
                    x,
                    limit(v[&key][i], lo, hi, 0.026),
                    reach[i] * (scale + 0.045 * run),
                )
            });
        }
    }
    if run != 0. && a.p.effort > 0. {
        let speed: Col = a.pace_v.iter().map(|x| x.clamp(2.88, 5.3)).collect();
        let drive: Col = time_noise(&a.t, &mut a.seed, 0.87, 0.072, 0.)
            .iter()
            .map(|x| 1.04 + x * a.p.life)
            .collect();
        let t = super::sprint::template(&speed, &drive, &a.phi);
        let effort: Col = c
            .surround
            .iter()
            .map(|w| a.p.effort.clamp(0., 1.) * (0.682 + 0.294 * w))
            .collect();
        for (i, &e) in effort.iter().enumerate() {
            let old = a.y["pitch"][i] * 0.73 + 0.031 + a.extra_lean[i];
            a.extra_lean[i] += (limit(t["pitch"][i], 0.31, 0.553, 0.028) - old) * 0.798 * e;
            a.add_hip_pitch[i] +=
                (limit(t["hip_pitch"][i], 0.126, 0.442, 0.04) - 0.104 - a.add_hip_pitch[i])
                    * 0.70
                    * e;
            a.eyes[i] += limit(-0.008 + t["head_pitch"][i] * 0.16, -0.04, 0.07, 0.015) * e;
        }
        for k in ["hip_roll", "chest_roll", "chest_yaw", "side_bend"] {
            a.y.edit(k, |i, x| mix(x, t[k][i], 0.33 * effort[i]));
        }
        for s in ["l_", "r_"] {
            for k in ["up_arm", "fore", "out_arm", "out_fore"] {
                let key = format!("{s}{k}");
                a.y.edit(&key, |i, x| {
                    mix(x, t[&key][i], (0.51 - 0.299 * c.surround[i]) * effort[i])
                });
            }
        }
    }
    preload
}

fn step_clearance(c: &Clock, ank: Vec3, yaw: f64, p: f64, toe: f64, buffer: f64) -> f64 {
    let r = ry(yaw);
    super::skill_hike::toe_patches(p, toe, 0.)
        .into_iter()
        .map(|x| {
            let local = mv(&r, x);
            let z = ank[2] + local[2] + buffer * c.sign;
            let j = if z < 0. {
                0
            } else {
                ((z / c.tread).floor() as usize + 1).min(c.levels.len() - 1)
            };
            c.levels[j] - local[1]
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

pub(super) fn envelope(danger: &[f64], dt: f64, time: f64) -> Col {
    let width = time / dt;
    let radius = (0.58 * width) as usize;
    let out: Col = danger.iter().map(|x| x.max(0.)).collect();
    let maxima = super::signal::maximum_filter(&out, radius);
    let mut z = smooth(&maxima, 0.41 * width);
    for s in [0.24, 0.119] {
        let offset: Col = out
            .iter()
            .zip(&z)
            .map(|(x, y)| 0.0013 * softplus((x - y) / 0.0013))
            .collect();
        for (x, d) in z.iter_mut().zip(smooth(&offset, s * width)) {
            *x += d;
        }
    }
    z
}
