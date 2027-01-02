//! The shovel, the heap, and the clods in flight. Gravity is in m/s².
use super::{
    scene::{room, tube, LEVEL, ORANGE, STEEL},
    soil::{Digging, Spade},
    Scene,
};
use crate::linalg::{mul_mat, mv, Mat3, Vec3};
use crate::rig::IDENTITY;
use crate::scipy_rot;
use crate::stride::{skill_gaze::flat, skill_object::*, vectors::*};
use serde_json::{json, Value};
use std::f64::consts::PI;

pub(in crate::stride) fn shovel(a: &Digging, spade: &Spade) -> Object {
    let (snow, long) = (a.p.snow(), a.p.handle);
    let w = if snow { 0.197 } else { 0.114 };
    let ring = |y: f64, r: f64, h: f64, tone, n| cylinder([0., y, 0.], r, h, tone, None, n);
    let hand = long - a.spacing;
    let mut parts = vec![
        ring((long - 0.094) / 2., 0.0128, long - 0.094, WOOD, 16),
        ring(0.059, 0.019, 0.177, DEEP, 17),
        ring(0.138, 0.02, 0.016, GOLD, 17),
        ring(hand, 0.013, 0.136, GREEN, 18),
        ring(hand - 0.074, 0.014, 0.011, GOLD, 18),
        ring(long - 0.133, 0.018, 0.076, DEEP, 26),
        cylinder([0., long, 0.], 0.0128, 0.157, ORANGE, Some(LEVEL), 26),
    ];
    for s in [-1., 1.] {
        let x = s * 0.076;
        parts.push(tube(
            [0., long - 0.113, 0.],
            [x, long - 0.056, 0.],
            0.009,
            DEEP,
        ));
        parts.push(tube([x, long - 0.057, 0.], [x, long, 0.], 0.009, DEEP));
    }
    // The reference writes this turn from a quaternion, unrounded.
    let (sin, cos) = (-0.191f64 * 0.5).sin_cos();
    let lean = scipy_rot::as_matrix([sin, 0., 0., cos]);
    let leaning = |c, size, tone| {
        let mut part = box_part(c, size, tone);
        part["rot"] = json!(lean.as_flattened());
        part
    };
    for i in 0..6 {
        let dy = (i as f64 + 0.5) * 0.037;
        parts.push(leaning(
            [0., -dy, dy * 0.192],
            [w * (1.84 + (0.1 * i as f64).min(0.16)), 0.04, 0.013],
            if snow { GREEN } else { STEEL },
        ));
    }
    parts.push(box_part(
        [0., -0.222, 0.041],
        [w * 2., 0.017, 0.012],
        if snow { GLAZE } else { GOLD },
    ));
    for s in [-1., 1.] {
        parts.push(leaning(
            [s * w * 0.931, -0.106, 0.04],
            [0.012, 0.212, 0.041],
            DEEP,
        ));
    }
    object_motion(
        "铲子",
        &a.clock.t,
        &spade.base,
        &spade.rot,
        parts,
        None,
        None,
    )
}

/// A track that turns from rest into that of the blade.
pub(in crate::stride) fn picked_up(spade: &Spade, i: usize, amount: f64) -> Mat3 {
    blend(
        &IDENTITY,
        &mul_mat(&spade.rot[i], &xyz(PI / 2., 0., 0.)),
        amount,
    )
}

pub(super) fn stage(a: &Digging, spade: &Spade) -> Scene {
    let mut room = room();
    room.objects.push(shovel(a, spade));
    let (snow, t, hz) = (a.p.snow(), &a.clock.t, a.p.hz);
    let (tone, light, patch) = if snow {
        (
            [0.749, 0.842, 0.881],
            [0.884, 0.943, 0.961],
            [0.837, 0.901, 0.922],
        )
    } else {
        (
            [0.494, 0.289, 0.176],
            [0.641, 0.402, 0.255],
            [0.661, 0.477, 0.333],
        )
    };
    let (small, w, rise, wide, top, bed) = if snow {
        (0.062, 0.143, 0.045 + 0.024, 0.135 + 0.09, 0.1 + 0.05, 0.421)
    } else {
        (0.047, 0.082, 0.045, 0.135, 0.1, 0.289)
    };
    let mut heap: Option<Vec3> = None;
    for k in 0..a.clock.n {
        let at = |u: f64| a.frame_of(k, u);
        let first = at(0.43);
        let mut center = add(
            spade.base[first],
            mv(&spade.rot[first], [0., -0.216, 0.048]),
        );
        center[1] = 0.003;
        if heap.is_none_or(|old| length(sub(flat(center), flat(old))) > 0.143) {
            let parts: Vec<Value> = vec![
                sphere([0., -0.008, 0.], bed, 0.061, patch),
                sphere([0.; 3], wide, 0.37, tone),
                sphere([0.052, 0.006, -0.052], top, 0.49, light),
            ];
            room.blocks.extend(place_parts(center, IDENTITY, parts));
            heap = Some(center);
        }
        for (ix, sign) in [-1., 1.].into_iter().enumerate() {
            let release = at(0.761 + 0.012 * ix as f64);
            if release <= first + 1 {
                continue;
            }
            let point = |i: usize| {
                let on_blade = [sign * w * 0.467, -0.128, 0.067];
                add(spade.base[i], mv(&spade.rot[i], on_blade))
            };
            let (from, base) = (point(release), t[release]);
            // A plausible throw also where the tempo varies.
            let v = scale(sub(from, point(release - 2)), hz * 0.5);
            let v = v.map(|v| limit(v, -1.93, 1.93, 0.081));
            let away = [-a.sign * (0.2 + ix as f64 * 0.111), 0.09, 0.057];
            let v = add(v, mv(&ry(a.stance.h[release]), away));
            let height = (from[1] - 0.03).max(0.01);
            let fall = (v[1] + (v[1] * v[1] + 2. * 9.81 * height).sqrt()) / 9.81;
            let rest = add(center, [sign * w * 0.48, rise, 0.]);
            let (begin, end) = (t[at(0.359)], t[first] + 0.081);
            let (mut track, mut turns) = (vec![], vec![]);
            let gone = picked_up(spade, release, smoother(base, begin, end));
            for (i, &time) in t.iter().enumerate() {
                let during = smoother(time, begin, end);
                let elapsed = (time - base).clamp(0., fall);
                let (mut p, mut spin) = if i < release {
                    (mix3(rest, point(i), during), picked_up(spade, i, during))
                } else {
                    let free = add(from, scale(v, elapsed));
                    let tumble = xyz(-elapsed * 3., 0., sign * elapsed * 2.5);
                    (
                        sub(free, scale(EY, 0.5 * 9.81 * elapsed * elapsed)),
                        mul_mat(&gone, &tumble),
                    )
                };
                let slide = smoother(time, base + fall, base + fall + 0.122);
                p = add(p, scale([0.056 * v[0], -0.007, 0.072 * v[2]], slide));
                let settled = smoother(time, base + 0.74 * fall, base + fall + 0.046);
                spin = blend(&spin, &IDENTITY, settled);
                track.push(p);
                turns.push(spin);
            }
            let clod = vec![
                sphere([0.; 3], small, 0.71, if ix == 1 { light } else { tone }),
                sphere([0., 0., 0.046], small * 0.828, 0.755, tone),
            ];
            let name = format!("{}{}", if snow { "雪" } else { "土" }, 2 * k + ix + 1);
            room.objects
                .push(object_motion(&name, t, &track, &turns, clod, None, None));
        }
    }
    room
}
