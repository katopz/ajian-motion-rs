//! Eyes on the box, and both palms braced against its sides.
use super::{path::nearest, wrap, yaw, Carry};
use crate::linalg::{mul_mat, mv, tr, unwrap_axis0, Mat3, Vec3};
use crate::stride::{
    action::{combine_rot, soften},
    reach::{basis_xz, joint_offset, perpendicular, wrist_cap},
    signal::interp,
    skill_force::support_plane,
    skill_grip::{muscle_arm, shape_transition, wrist},
    state::Col,
    vectors::*,
};

/// Look at the box before the waist descends, and into a turn before the arms
/// return.
pub(super) fn posture(a: &mut Carry) {
    let n = a.n();
    let mut necks = Vec::with_capacity(n);
    let mut heads = Vec::with_capacity(n);
    let mut on = Col::with_capacity(n);
    for i in 0..n {
        let (h, t) = (a.h[i], a.t[i]);
        let ahead = wrap(interp(t + 0.168, &a.t, &a.h) - h);
        let prev = mv(&a.pre[i][5], EZ);
        let av = wrap(yaw(prev) - h);
        let mut ordinary = (-prev[1]).clamp(-1., 1.).asin();
        let trunk = mv(&a.r[i][3], EZ);
        let pitch = (-trunk[1]).atan2(mv(&ry(-h), trunk)[2]);
        let (mut watch, mut turn) = (0., 0.);
        let neck = add(a.root[i], joint_offset(&a.r[i], 4));
        for b in &a.stations {
            let d = mv(&tr(&b.ori), sub(sub(b.anchor, neck), scale(EY, 0.082)));
            let az = limit(d[0].atan2(d[2].max(0.245)), -0.449, 0.449, 0.045);
            let focus = limit((-d[1]).atan2((d[2] - 0.033).max(0.113)), -0.58, 1.416, 0.05);
            let (start, end) = if b.put {
                (-1.088, 0.541)
            } else {
                (-0.966, 0.317)
            };
            let w = smoother(b.u[i], start - 0.217, start + 0.207)
                * (1. - smoother(b.u[i], end - 0.124, end + 0.428));
            watch += w;
            turn += w * az;
            ordinary = mix(ordinary, 0.96 * focus, w);
        }
        let low = limit(ordinary - pitch, -0.647, 0.736, 0.052) + pitch;
        let rot = mix(av, ahead * 0.55, a.weight[i] * 0.42) * (1. - watch) + turn;
        let goal = h + limit(rot, -0.886, 0.886, 0.057);
        let curve = 0.016 * a.bob[i] + 0.031 * (3.43 * t).sin() * a.weight[i];
        let pose = |w: f64| {
            mul_mat(
                &ry(mix(h + a.spin[i], goal, w)),
                &xyz(mix(pitch, low, w), 0., curve),
            )
        };
        necks.push(pose(0.52));
        heads.push(pose(1.));
        on.push(a.adjacent[i].max(watch));
    }
    for (j, target) in [(4, necks), (5, heads)] {
        let old: Vec<Mat3> = a.pre.iter().map(|r| r[j]).collect();
        let track = soften(&combine_rot(&old, &target, &on), 0.053 * a.hz);
        for (row, m) in a.r.iter_mut().zip(track) {
            row[j] = m;
        }
    }
}

/// How one palm meets its side of a rigid load.
pub(in crate::stride) struct SideHold<'a> {
    pub width: f64,
    /// Room between the palm and the plate.
    pub free: &'a [f64],
    /// Blend from the free arm.
    pub on: &'a [f64],
    /// Blend of the fingers to the flat grip.
    pub grip: &'a [f64],
    /// Weight on the arm.
    pub load: &'a [f64],
    pub hz: f64,
    pub soft: f64,
}

fn flat_palm(frame: &Mat3, direction: Vec3, normal: Vec3) -> Mat3 {
    let d = unit(perpendicular(direction, normal));
    mul_mat(&basis_xz(d, normal), &tr(frame))
}

/// Fix the lateral depth of each elbow, then solve the other two degrees of
/// freedom by the cosine rule in the sagittal plane of the load. Near full
/// extension the elbow gives way before the grip or the wrist does.
pub(in crate::stride) fn hold_side(
    r: &mut World,
    root: &[Vec3],
    s: f64,
    center: &[Vec3],
    orientation: &[Mat3],
    hold: &SideHold,
) {
    let j = wrist(s) - 2;
    let (shape, frame) = support_plane(s);
    let (a, b) = (length(bone(j + 1)), length(bone(j + 2)));
    let [dx, _, dz] = mv(&tr(&frame), shape.origin);
    struct Plane {
        sa: f64,
        sb: f64,
        rad1: f64,
        rad2: f64,
        rad3: f64,
        phi: f64,
    }
    let n = r.len();
    let mut planes = Vec::with_capacity(n);
    let mut sagittal = Col::with_capacity(n);
    for i in 0..n {
        let rot = &orientation[i];
        let shoulder = add(root[i], joint_offset(&r[i], j));
        let (free, support) = (hold.free[i], hold.load[i]);
        let side = scale(mv(rot, EX), s);
        let target = add(center[i], scale(side, 0.5 * hold.width + free));
        let diff = mv(&tr(rot), sub(target, shoulder));
        let lat = diff[0] * s + dz;
        // A soft inward turn of the wrist, without the elbow popping out.
        let pole = 0.048 + 0.006 * s * (1.3 * support).sin() + 0.012 * support
            - 0.055 * ease(lat, 0.118, 0.246);
        let pole = limit(pole - 0.13 * free, -0.046, 0.071, 0.006);
        let sa = limit(lat + pole, -0.095, 0.168, 0.008);
        let depth = diff[1].hypot(diff[2]);
        let ext = ease(depth.hypot(lat), a + b + dx - 0.099, a + b + dx + 0.003);
        let sa = limit(mix(sa, lat * 0.513, ext * 0.95), -0.099, 0.175, 0.005);
        let sb = sa - lat;
        let rad1 = (a * a - sa * sa).max(0.006).sqrt();
        let rad2 = (b * b - sb * sb).max(0.006).sqrt();
        let rad3 = rad2 + dx;
        // Keep the flexion velocity finite at the reach limit.
        let bend = (0.227 + 0.046 * support).cos();
        let sum = rad1 + rad3;
        let high = (sum * sum - 2. * rad1 * rad3 * (1. - bend)).sqrt();
        let low = (rad1 * rad1 + rad3 * rad3 + 2. * rad1 * rad3 * 2.36f64.cos()).sqrt();
        let t = limit(depth, low, high, 0.0097);
        let q = (rad1 * rad1 + t * t - rad3 * rad3) / (2. * t);
        sagittal.push(diff[2].atan2(-diff[1]));
        planes.push(Plane {
            sa,
            sb,
            rad1,
            rad2,
            rad3,
            phi: (q / rad1).clamp(-1., 1.).acos(),
        });
    }
    unwrap_axis0(&mut sagittal);
    let mut up = Vec::with_capacity(n);
    let mut fore = Vec::with_capacity(n);
    let mut hand = Vec::with_capacity(n);
    for (i, (p, &angle)) in planes.iter().zip(&sagittal).enumerate() {
        let rot = &orientation[i];
        let au = angle - p.phi;
        let al = angle + (p.phi.sin() * p.rad1 / p.rad3).clamp(-1., 1.).asin();
        let long = mv(rot, [0., -al.cos(), al.sin()]);
        let upper = mv(rot, [p.sa * s, -p.rad1 * au.cos(), p.rad1 * au.sin()]);
        let down = scale(
            mv(rot, [-p.sb * s, -p.rad2 * al.cos(), p.rad2 * al.sin()]),
            1. / b,
        );
        let palm = flat_palm(&frame, long, scale(mv(rot, EX), -s));
        up.push(scale(upper, 1. / a));
        fore.push(down);
        hand.push(wrist_cap(s, down, palm, 0.366, 0.399, 0.262));
    }
    let saved = r.clone();
    muscle_arm(r, s, &up, &fore, &hand, hold.on, hold.hz, hold.soft);
    shape_transition(r, s, &[shape], &saved, hold.on, hold.grip);
}

pub(super) fn brace_arms(a: &mut Carry) {
    let n = a.n();
    for s in [-1., 1.] {
        let lead = a.left * s;
        let taken = a.col(|i| a.taken(i) + 0.018 * lead);
        let released = a.col(|i| a.released(i) - 0.021 * lead);
        let on = a.col(|i| {
            smoother(taken[i], -0.728, -0.116) * (1. - smoother(released[i], 0.118, 0.767))
        });
        // The hands approach the side plates with room to close.
        let free = a.col(|i| {
            (1. - smoother(taken[i], -0.216, -0.012))
                * (0.071 + 0.031 * ease(a.p.width, 0.344, 0.481))
                + smoother(released[i], 0.012, 0.22) * 0.087
        });
        let mut center = a.item.clone();
        for b in &a.stations {
            for (i, center) in center.iter_mut().enumerate() {
                let follow = 1. - smoother(b.u[i] + 0.014 * lead, -0.27, -0.022);
                let f = b.f.at[i];
                let hand = [0., f.hand - b.f.touch.hand, f.distance - b.f.touch.distance];
                *center = mix3(*center, add(b.anchor, mv(&b.ori, hand)), follow);
            }
        }
        if a.give() {
            let k = nearest(released.iter().copied());
            let stay = center[k];
            for (i, center) in center.iter_mut().enumerate() {
                let u = released[i];
                let held = mix3(*center, stay, smoother(u, -0.023, 0.135));
                // Draw the forearms in as the shoulders come back. A straight
                // way down would snap the elbows open on the release.
                let retreat = mv(
                    &ry(a.h[i]),
                    [
                        0.,
                        0.128 * smoother(u, 0.095, 0.631),
                        0.264 * smoother(u, 0.003, 0.521),
                    ],
                );
                let follow = scale(sub(a.root[i], a.root[k]), smoother(u, 0., 0.151));
                *center = add(sub(held, retreat), follow);
            }
        }
        let near = a.col(|i| {
            smoother(taken[i], -0.253, -0.049) * (1. - smoother(released[i], 0.043, 0.218))
        });
        debug_assert_eq!(center.len(), n);
        let hold = SideHold {
            width: a.p.width,
            free: &free,
            on: &on,
            grip: &near,
            load: &a.weight,
            hz: a.hz,
            soft: 0.026,
        };
        hold_side(&mut a.r, &a.root, s, &center, &a.item_rotation, &hold);
    }
}
