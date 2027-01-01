//! Solve both contacts from the same initial stance.
use super::*;

fn step(f: &mut Anchor, i: usize, base: Vec3, [p, toe]: [f64; 2], yaw: f64, pole: f64, lift: f64) {
    f.p[i] = p;
    f.toe[i] = toe;
    f.yaw[i] = yaw;
    f.pole[i] = pole;
    f.ank[i] = add(base, rolling(p, toe, yaw));
    f.ank[i][1] += lift;
}
pub(super) fn solve(a: &Lower, root: &mut [Vec3], r: &mut World, feet: &[Foot; 2]) -> [Anchor; 2] {
    let mut anchors = std::array::from_fn(|_| empty_anchor(root.len()));
    let origin = [0, 1].map(|k| [(k as f64 - 0.5) * a.width, 0., feet[k].ank[0][2]]);
    let (angle, soft) = if a.knee {
        kneel(a, root, r, feet, origin, &mut anchors);
        (0.124, 0.076)
    } else {
        squat(a, root, feet, origin, &mut anchors);
        (0.107, 0.068)
    };
    legs_from_anchors(root, r, &anchors, a.hz, angle, soft, None);
    anchors
}

fn squat(
    a: &Lower,
    root: &mut [Vec3],
    feet: &[Foot; 2],
    origin: [Vec3; 2],
    anchors: &mut [Anchor; 2],
) {
    let opening = ease(a.width, 0.19, 0.373);
    let heel = ease(0.641 - a.level, 0.048, 0.317);
    let tilt = (0.139 + 0.21 * heel - 0.138 * opening) * heel;
    let mid = 0.112 + 0.19 * a.effort + 0.102 * opening;
    let pitch = 0.126 + 0.066 * a.effort - 0.051 * heel - 0.053 * opening
        + if a.hands == "ahead" { 0.031 } else { 0. };
    for (i, row) in root.iter_mut().enumerate() {
        let load = a.load[i];
        let settle = smoother(load, 0.438, 1.);
        for (k, s) in [-1., 1.].into_iter().enumerate() {
            let p = settle * tilt * (1. + s * 0.056);
            step(
                &mut anchors[k],
                i,
                origin[k],
                [p, 0.329 * p],
                feet[k].yaw[0],
                blend(feet[k].pole[i], s * mid, load),
                0.,
            );
        }
        let breath = (2.37 * a.t[i] + a.seed as f64).sin() * a.life;
        let lead = bell(a.v[i] - 0.261, 0.147);
        let recoil = bell(a.u[i] - 0.729, 0.141);
        let low = [
            0.366 * limit(a.f["lower"][i], -0.071, 0.071, 0.015) + 0.006 * breath,
            a.level + 0.003 * breath - 0.012 * recoil - 0.008 * lead,
            -pitch + 0.024 + 0.179 * limit(a.f["upper"][i], -0.204, 0.062, 0.015),
        ];
        *row = blend3(*row, add(low, scale(xyz_at(&a.breath[i], 0), 0.751)), load);
        row[2] += 0.065 * lead - 0.024 * recoil;
    }
}

fn kneel(
    a: &Lower,
    root: &mut [Vec3],
    r: &World,
    feet: &[Foot; 2],
    [front, rear]: [Vec3; 2],
    anchors: &mut [Anchor; 2],
) {
    let (h, track) = rocker(1.413, 0.568 * 1.413);
    let shin = length(bone(85));
    let thigh = length(bone(84));
    let radius = (shin * shin - (h - 0.064).powi(2)).sqrt();
    let leg_x = 0.032 - 0.153 * (a.width - 0.228);
    let to_knee = (thigh * thigh - (a.level - 0.064).powi(2) - leg_x * leg_x)
        .max(0.013)
        .sqrt();
    let stride = field(a.cfg, "step", 0.534);
    let angle = interp(stride, &[0.416, 0.534, 0.66], &[24., 18., 10.]) * RAD;
    let knee_height = 0.077 + shin * angle.cos();
    let length0 =
        (thigh * thigh - (a.level - knee_height).powi(2) - (0.56 * a.width - 0.068).powi(2))
            .max(0.027)
            .sqrt();
    let goal = rear[2] - front[2] + track + radius - to_knee + length0 - shin * angle.sin();
    let distance = (0.153 * stride + 0.847 * goal).clamp(0.437, 0.776);
    let landing = add(front, [-0.024, 0., distance]);
    let end = distance - 0.095;
    let together = add(rear, [-0.013, 0., end]);
    let aim = 0.017 + 0.021 * ease(a.width, 0.179, 0.297);
    let pitch = knot(
        &a.u,
        &[
            (0., 0.),
            (0.061, 0.044),
            (0.186, 0.103),
            (0.319, -0.177),
            (0.389, -0.101),
            (0.478, 0.),
        ],
        0.021 * a.hz,
    );
    let anchor = add(rear, turned(&ry(0.124), 0., h, track));
    let rot = 0.028 - 0.215 * (a.width - 0.238);
    let pole = add(anchor, turned(&ry(rot), 0., 0.064 - h, radius));
    let mut custom = Vec::with_capacity(root.len());
    for (i, row) in root.iter_mut().enumerate() {
        let (t, u, v) = (a.t[i], a.u[i], a.v[i]);
        let advance = smoother(u, 0.018, 0.426);
        let air = (PI * lin(u, 0.041, 0.428)).sin().powi(2);
        let foot = add(blend3(front, landing, advance), [-0.047 * air, 0., 0.]);
        step(
            &mut anchors[0],
            i,
            foot,
            [pitch[i], 0.632 * pitch[i]],
            blend(feet[0].yaw[0], -0.217, advance),
            blend(feet[0].pole[i], -0.182 - aim, advance),
            0.064 * air,
        );
        let back = smoother(v, 0.318, 0.87);
        let swing = (PI * lin(v, 0.358, 0.916)).sin().powi(2);
        let release = smoother(u, 0.182, 0.746);
        let pressure = release * (1. - smoother(v, 0.312, 0.849));
        let heel = 1.413 * pressure - 0.127 * bell(v - 0.865, 0.062);
        let toe = 0.568 * heel + 0.066 * swing;
        let bp = add(
            blend3(rear, together, back),
            [0.05 * swing, 0., -0.027 * swing],
        );
        let yaw = blend(blend(feet[1].yaw[0], 0.124, release), feet[1].yaw[0], back);
        let casting = blend(feet[1].pole[i], 0.115, pressure);
        step(
            &mut anchors[1],
            i,
            bp,
            [heel, toe],
            yaw,
            casting,
            0.099 * swing,
        );
        let hip = mv(&r[i][1], bone(83));
        let breath = a.life * (t * 2.19 + 0.743 * a.seed as f64).sin();
        let fresh = a.life * (t * 3.04 + 1.493 * a.seed as f64).sin();
        let sx = blend(0.009, 0.033, ease(a.width, 0.167, 0.338))
            + 0.004 * fresh
            + 0.891 * a.breath[i][0];
        let dx = sx + hip[0] - pole[0];
        let dy = a.level + 0.0028 * breath + 0.757 * a.breath[i][1] + hip[1] - 0.064;
        let tall = limit(
            dy,
            0.177,
            (thigh * thigh - dx * dx - 0.008).max(0.058).sqrt(),
            0.004,
        );
        let full = (thigh * thigh - dx * dx - tall * tall).max(0.001).sqrt();
        let planted = [sx, 0.064 + tall - hip[1], pole[2] - full - hip[2]];
        row[2] += end * a.higher[i];
        *row = blend3(*row, planted, a.load[i]);
        let assume = smoother(u, 0., 0.166) * (1. - smoother(u, 0.166, 0.432));
        let incoming = smoother(u, 0.077, 0.542) * (1. - smoother(u, 0.541, 0.968));
        let send = smoother(v, 0.092, 0.52) * (1. - smoother(v, 0.543, 0.958));
        row[0] += (0.079 + 0.052 * aim) * assume - 0.072 * incoming - 0.094 * send;
        row[2] += distance * 0.216 * incoming + distance * 0.224 * send;
        row[1] -= 0.028 * assume + 0.023 * incoming + 0.027 * send;
        let hold = smoother(u, 0.68, 0.889) * (1. - smoother(v, 0.065, 0.342));
        let near = unit(sub(pole, add(*row, hip)));
        custom.push(unit(blend3(mv(&ry(casting), EZ), near, hold)));
    }
    anchors[1].custom_pole = Some(custom);
}
