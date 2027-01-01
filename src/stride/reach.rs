//! Palm-space contact, elbow guidance and wrist motion on the public rig.
use super::{action::combine_rot, vectors::*};
use crate::linalg::{cross, dot3, mul_mat, mv, tr, Mat3, Vec3};
use std::sync::OnceLock;

pub(super) struct ArmReach {
    a: f64,
    b: f64,
    min: f64,
    max: f64,
    s: f64,
    fade: f64,
}
impl ArmReach {
    pub(super) fn new(s: f64, bend: f64, fold: f64, fade: f64) -> Self {
        let j = if s < 0. { 7 } else { 33 };
        let (a, b) = (length(bone(j + 1)), length(bone(j + 2)));
        let span = |angle: f64| (a * a + b * b + 2.0 * a * b * angle.cos()).sqrt();
        let (min, max) = (span(fold), span(bend));
        Self {
            a,
            b,
            min,
            max,
            s,
            fade,
        }
    }
    pub(super) fn aim(&self, shoulder: Vec3, wrist: Vec3, guide: Vec3) -> (Vec3, Vec3, Vec3, Vec3) {
        let Self {
            a,
            b,
            min,
            max,
            s,
            fade,
        } = *self;
        let v = sub(wrist, shoulder);
        let d = unit(v);
        let plane = safeaxis(guide, d, [s, 0.342, -0.215]);
        let reach = limit(length(v), min, max, fade);
        let gap = (a * a - b * b + reach * reach) / (2.0 * reach);
        let radius = (a * a - gap * gap).max(0.00023).sqrt();
        let elbow = add(add(shoulder, scale(d, gap)), scale(plane, radius));
        let tip = add(shoulder, scale(d, reach));
        (
            unit(sub(elbow, shoulder)),
            unit(sub(tip, elbow)),
            elbow,
            tip,
        )
    }
}
#[cfg(feature = "skills-pickup")]
pub(super) fn aim_joint(
    shoulder: Vec3,
    wrist: Vec3,
    guide: Vec3,
    s: f64,
    straight: f64,
    fold: f64,
    fade: f64,
) -> (Vec3, Vec3, Vec3, Vec3) {
    ArmReach::new(s, straight, fold, fade).aim(shoulder, wrist, guide)
}

pub(super) fn perpendicular(v: Vec3, d: Vec3) -> Vec3 {
    sub(v, scale(d, dot3(v, d)))
}

pub(crate) fn safeaxis(v: Vec3, d: Vec3, side: Vec3) -> Vec3 {
    let a = perpendicular(v, d);
    let b = perpendicular(side, d);
    unit(add(
        a,
        scale(b, (1.0 - ease(length(a), 0.075, 0.31)) * 0.46),
    ))
}

pub(super) fn basis_xz(main: Vec3, normal: Vec3) -> Mat3 {
    let u = unit(main);
    let v = unit(cross(normal, u));
    tr(&[u, v, unit(cross(u, v))])
}

struct Palm {
    frame: Mat3,
    mid: Vec3,
}

fn palm(s: f64) -> &'static Palm {
    static PALMS: OnceLock<[Palm; 2]> = OnceLock::new();
    &PALMS.get_or_init(|| {
        [-1.0, 1.0].map(|s| {
            let w = if s < 0.0 { 9 } else { 35 };
            let mid = scale(
                [1, 4, 7, 10]
                    .into_iter()
                    .fold([0.0; 3], |v, i| add(v, bone(w + i))),
                0.25,
            );
            let u = unit(mid);
            let thumb = perpendicular(bone(w + 13), u);
            let mut finger = sub(bone(w + 1), bone(w + 10));
            if dot3(thumb, finger) < 0.0 {
                finger = scale(finger, -1.0);
            }
            let radial = unit(add(scale(thumb, 0.082), perpendicular(finger, u)));
            Palm {
                frame: basis_xz(u, scale(unit(cross(u, radial)), s)),
                mid,
            }
        })
    })[usize::from(s > 0.0)]
}

pub(crate) fn hand_orientation(s: f64, fingers_axis: Vec3, palm_axis: Vec3) -> Mat3 {
    mul_mat(&basis_xz(fingers_axis, palm_axis), &tr(&palm(s).frame))
}
pub(crate) fn palm_directions(s: f64, hand: &Mat3) -> (Vec3, Vec3) {
    let local = tr(&palm(s).frame);
    (mv(hand, local[0]), mv(hand, local[2]))
}
pub(crate) fn joint_offset(row: &[Mat3; 87], mut j: usize) -> Vec3 {
    let mut d = [0.0; 3];
    while j > 1 {
        let parent = body().par[j] as usize;
        d = add(d, mv(&row[parent], bone(j)));
        j = parent;
    }
    d
}

pub(crate) fn wrist_cap(
    s: f64,
    lower: Vec3,
    hand: Mat3,
    flexion: f64,
    extension: f64,
    deviate: f64,
) -> Mat3 {
    let (long, normal) = palm_directions(s, &hand);
    let thumb = scale(unit(cross(normal, long)), s);
    let along = dot3(lower, long).max(0.041);
    let pitch = limit(dot3(lower, normal).atan2(along), -flexion, extension, 0.039);
    let abduct = limit(dot3(lower, thumb).atan2(along), -deviate, deviate, 0.034);
    let look = unit(add(
        add(long, scale(normal, pitch.tan())),
        scale(thumb, abduct.tan()),
    ));
    mul_mat(&align(look, lower), &hand)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn contact_arm(
    root: &[Vec3],
    r: &mut World,
    s: f64,
    point: &[Vec3],
    grip: &[Mat3],
    guide: &[Vec3],
    on: &[f64],
    _hz: f64,
    flexion: f64,
    extension: f64,
    deviate: f64,
    relative_hand: bool,
) {
    contact_with_limits(
        root,
        r,
        s,
        point,
        grip,
        guide,
        on,
        flexion,
        &[extension],
        deviate,
        relative_hand,
        0.202,
        0.014,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn contact_with_limits(
    root: &[Vec3],
    r: &mut World,
    s: f64,
    point: &[Vec3],
    grip: &[Mat3],
    guide: &[Vec3],
    on: &[f64],
    flexion: f64,
    extension: &[f64],
    deviate: f64,
    relative_hand: bool,
    bend: f64,
    fade: f64,
) {
    let j = if s < 0.0 { 7 } else { 33 };
    let arm = ArmReach::new(s, bend, 2.395, fade);
    let shift = add(
        scale(palm(s).mid, 0.584),
        scale(tr(&palm(s).frame)[2], 0.015),
    );
    let prior = [j, j + 1, j + 2].map(|k| r.iter().map(|row| row[k]).collect::<Vec<_>>());
    let [mut upper, mut lower, mut hands, mut twist] =
        std::array::from_fn(|_| Vec::with_capacity(root.len()));
    for (i, row) in r.iter().enumerate() {
        let shoulder = add(root[i], joint_offset(row, j));
        let mut hand = grip[i];
        let mut up = EX;
        let mut down = EX;
        for _ in 0..3 {
            (up, down, _, _) = arm.aim(shoulder, sub(point[i], mv(&hand, shift)), guide[i]);
            hand = wrist_cap(
                s,
                down,
                grip[i],
                flexion,
                extension[if extension.len() == 1 { 0 } else { i }],
                deviate,
            );
        }
        let point_at = |frame: &Mat3, k, d| mul_mat(&align(unit(mv(frame, bone(k))), d), frame);
        upper.push(point_at(&row[j], j + 1, up));
        lower.push(point_at(&row[j + 1], j + 2, down));
        twist.push(point_at(&hand, j + 2, down));
        hands.push(hand);
    }
    let lower = combine_rot(&lower, &twist, &[0.812]);
    let upper = combine_rot(&prior[0], &upper, on);
    let fore = combine_rot(&prior[1], &lower, on);
    let wrist = if relative_hand {
        let local = |x: &[Mat3], y: &[Mat3]| {
            x.iter()
                .zip(y)
                .map(|(x, y)| mul_mat(&tr(x), y))
                .collect::<Vec<_>>()
        };
        combine_rot(&local(&prior[1], &prior[2]), &local(&lower, &hands), on)
    } else {
        combine_rot(&prior[2], &hands, on)
    };
    for (i, row) in r.iter_mut().enumerate() {
        row[j] = upper[i];
        row[j + 1] = fore[i];
        row[j + 2] = if relative_hand {
            mul_mat(&fore[i], &wrist[i])
        } else {
            wrist[i]
        };
    }
}

#[cfg(feature = "skills-traversal")]
pub(crate) fn center_shift(s: f64, hand: &Mat3, part: f64, pad: f64) -> Vec3 {
    let local = palm(s);
    mv(
        hand,
        add(scale(local.mid, part), scale(tr(&local.frame)[2], pad)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_palms_align_to_the_same_wall() {
        for side in [-1.0, 1.0] {
            let hand = hand_orientation(side, EY, EZ);
            let (fingers, normal) = palm_directions(side, &hand);
            assert!(length(sub(fingers, EY)) < 1e-12);
            assert!(length(sub(normal, EZ)) < 1e-12);
        }
    }
    #[test]
    fn parallel_elbow_guide_falls_back_to_the_side() {
        assert!(length(sub(safeaxis(EZ, EZ, EX), EX)) < 1e-12);
    }
}
