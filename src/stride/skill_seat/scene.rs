//! The furniture. The surface is at the height of the seat, its front edge
//! where the fitted support expects it.
use super::*;
use crate::{
    rig::IDENTITY,
    stride::skill_object::{box_part, flat_room, place_parts, BROWN, DEEP, GOLD, GREEN, LEG, WOOD},
};

pub(super) fn room(a: &Sit) -> Vec<Value> {
    let (mut far, mut side) = (f64::NEG_INFINITY, 0f64);
    for p in &a.st.root {
        far = far.max(p[2]);
        side = side.max(p[0].abs());
    }
    let mut blocks = flat_room(
        (a.chair[2] - 1.77).min(-1.714),
        (far + 1.25).max(3.64),
        2. * (side + 1.66),
    );
    blocks.extend(place_parts(
        a.chair,
        IDENTITY,
        furniture(a.p.style, a.p.height),
    ));
    blocks
}

fn furniture(style: Style, h: f64) -> Vec<Value> {
    let sofa = style == Style::Sofa;
    let d = if sofa { 0.534 } else { 0.42 };
    let width = match style {
        Style::Chair => 0.529,
        Style::Bench => 1.258,
        Style::Sofa => 1.336,
        Style::Box => 0.621,
    };
    let seat = field::seat_front(h) - 0.5 * d;
    let mut parts = vec![];
    let mut piece = |c: Vec3, size: Vec3, tone| parts.push(box_part(c, size, tone));
    if style == Style::Box {
        piece([0., h * 0.5, seat], [width, h, d], WOOD);
        for z in [-0.191, 0.191] {
            for y in [0.039, h - 0.032] {
                piece([0., y, z + seat], [width + 0.006, 0.044, 0.051], LEG);
            }
        }
        for s in [-1., 1.] {
            piece([s * 0.163, h * 0.5, 0.212 + seat], [0.039, h, 0.011], BROWN);
        }
        return parts;
    }
    if sofa {
        piece(
            [0., (h - 0.12) * 0.5 + 0.021, seat],
            [width - 0.019, h - 0.126, d - 0.009],
            DEEP,
        );
        piece([0., h - 0.055, seat], [width, 0.107, d], GREEN);
    } else {
        piece([0., h - 0.017, seat], [width, 0.034, d], WOOD);
        piece(
            [0., h - 0.049, seat],
            [width - 0.023, 0.033, d - 0.048],
            LEG,
        );
    }
    let thick = if sofa { 0.109 } else { 0.034 };
    piece(
        [0., h - thick - 0.005, seat],
        [width - 0.012, 0.012, d - 0.018],
        GOLD,
    );
    for s in [-1., 1.] {
        let x = s * (width * 0.5 - 0.043);
        for j in [-1., 1.] {
            let z = j * (d * 0.5 - 0.054) + seat;
            piece([x, (h - 0.042) * 0.5, z], [0.047, h - 0.042, 0.049], LEG);
            piece([x, 0.021, z], [0.049, 0.042, 0.05], BROWN);
        }
        if style == Style::Chair {
            piece([x, h + 0.206, seat - 0.191], [0.033, 0.496, 0.051], LEG);
            if s < 0. {
                let z = seat - 0.185;
                piece([0., h + 0.382, z], [width - 0.054, 0.145, 0.062], GREEN);
                piece([0., h + 0.259, z], [width - 0.065, 0.037, 0.041], WOOD);
            }
        }
    }
    if sofa {
        piece([0., h + 0.177, seat - 0.26], [width, 0.505, 0.115], GREEN);
        piece(
            [0., h + 0.22, seat - 0.189],
            [width - 0.036, 0.392, 0.074],
            [0.22, 0.59, 0.52],
        );
        for s in [-1., 1.] {
            piece(
                [s * (width * 0.5 - 0.014), h + 0.021, seat],
                [0.131, 0.326, d],
                DEEP,
            );
        }
    }
    parts
}
