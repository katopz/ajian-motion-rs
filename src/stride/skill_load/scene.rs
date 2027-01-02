//! The box, the stands that it leaves and reaches, and the cues of the task.
use super::{Carry, Crate};
use crate::linalg::{mv, Vec3};
use crate::stride::{skill_object::*, vectors::*};
use serde_json::Value;

const CARD: Vec3 = [0.855, 0.649, 0.429];
const EDGE: Vec3 = [0.587, 0.335, 0.221];
const RIBBON: Vec3 = [0.164, 0.448, 0.422];

pub(in crate::stride) fn package(p: &Crate) -> Vec<Value> {
    let (w, d, u) = (p.width, p.depth, p.size);
    let off = p.grip * u;
    let mut parts = vec![box_part([0., u * 0.5 - off, 0.], [w, u, d], CARD)];
    for v in [0.013, u - 0.017] {
        parts.push(box_part(
            [0., v - off, 0.],
            [w + 0.0034, 0.019, d + 0.0034],
            EDGE,
        ));
    }
    for s in [-1., 1.] {
        parts.push(box_part(
            [s * w * 0.334, u * 0.5 - off, 0.],
            [0.023, u + 0.005, d + 0.005],
            RIBBON,
        ));
        parts.push(box_part(
            [s * (w * 0.5 + 0.0014), 0., 0.],
            [0.0044, 0.093, d * 0.731],
            [0.773, 0.518, 0.32],
        ));
        parts.push(box_part(
            [0., 0.61 * u - off, s * (d * 0.5 + 0.0024)],
            [0.106, 0.047, 0.005],
            [0.994, 0.924, 0.787],
        ));
        parts.push(box_part(
            [-0.018, 0.61 * u - off, s * (d * 0.5 + 0.0056)],
            [0.042, 0.006, 0.002],
            RIBBON,
        ));
    }
    parts
}

pub(super) fn stage(a: &Carry) -> (Vec<Object>, Vec<Value>) {
    let p = &a.p;
    let fold = |k: usize, f: fn(f64, f64) -> f64| a.root.iter().map(|r| r[k]).reduce(f).unwrap();
    let wide = a.root.iter().map(|r| r[0].abs()).fold(0., f64::max);
    let mut blocks = flat_room(
        fold(2, f64::min) - 2.,
        fold(2, f64::max) + 2.,
        (wide * 2. + 3.).max(5.),
    );
    let stays = p.turn == 0. && p.travel == 0.;
    for b in &a.stations {
        let level = b.height - a.offset;
        // A box put back where it came from shares one stand.
        if level <= 0.008 || (b.put && a.pick && stays) {
            continue;
        }
        let ahead = scale(mv(&b.ori, EZ), 0.091 + 0.066 * ease(level, 0.716, 1.036));
        let at = add([b.anchor[0], 0., b.anchor[2]], ahead);
        blocks.extend(stand_table(
            at,
            level,
            b.face,
            (p.width + 0.172).max(0.631),
            (p.depth + 0.183).max(0.439),
        ));
    }
    let gone = a.give().then_some(a.u + 0.24);
    let item = object_motion(
        "双手承托",
        &a.t,
        &a.item,
        &a.item_rotation,
        package(p),
        None,
        gone,
    );
    (vec![item], blocks)
}

pub(super) fn events(a: &Carry) -> Vec<(&'static str, f64)> {
    let mut out = vec![];
    if a.pick {
        out.push(("看向物品", (a.c - 0.972 / a.fast).max(0.)));
        out.push(("承重", a.c));
        out.push(("收近身体", a.c + 0.519 / a.fast));
    }
    if a.p.travel != 0. {
        out.push(("起步", a.go + 0.103));
        out.push(("走近", a.arrive - 0.436));
    }
    if a.p.turn != 0. {
        out.push(("转向", a.mid));
    }
    if a.give() || a.put() {
        let [lower, hand] = if a.give() {
            ["送出", "交接"]
        } else {
            ["放低", "放下"]
        };
        out.push((lower, a.u - 0.567 / a.fast));
        out.push((hand, a.u));
        out.push(("松手", a.u + 0.19 / a.fast));
    }
    out.sort_by(|x, y| x.1.total_cmp(&y.1));
    out
}
