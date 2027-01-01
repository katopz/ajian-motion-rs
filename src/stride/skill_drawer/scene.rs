//! Cabinet boards remain in world space. Only the tray and fruit move.
use super::*;
fn cabinet(a: &Drawer) -> (Vec<Value>, Vec<Value>) {
    let (w, h, d) = (0.624, a.p.height, 0.414);
    let mut cabinet = Vec::with_capacity(16);
    for s in [-1., 1.] {
        cabinet.push(box_part(
            [s * 0.5 * w, 0.5 * h + 0.054, 0.5 * d],
            [0.022, h + 0.108, d],
            LEG,
        ));
        for z in [0.06, d - 0.056] {
            cabinet.push(box_part(
                [s * (0.5 * w - 0.033), 0.059, z],
                [0.047, 0.118, 0.048],
                DEEP,
            ));
        }
    }
    cabinet.extend([
        box_part(
            [0., h + 0.122, d * 0.5],
            [w + 0.062, 0.039, d + 0.055],
            WOOD,
        ),
        box_part(
            [0., h + 0.097, d * 0.5],
            [w + 0.034, 0.015, d + 0.017],
            GOLD,
        ),
        box_part(
            [0., h * 0.5 + 0.052, d - 0.019],
            [w - 0.038, h + 0.104, 0.031],
            LEG,
        ),
        box_part(
            [0., (h + 0.026) * 0.5, 0.5 * d - 0.003],
            [w - 0.034, h - 0.218, d - 0.015],
            GREEN,
        ),
    ]);
    let mut tray = vec![
        box_part([0., 0., 0.], [w - 0.03, 0.156, 0.023], GREEN),
        box_part([0., 0.076, -0.004], [w - 0.037, 0.008, 0.024], WOOD),
        box_part([0., -0.079, -0.002], [w - 0.041, 0.008, 0.018], GOLD),
        box_part([0., 0., -0.013], [w - 0.096, 0.091, 0.009], DEEP),
        box_part([0., -0.019, 0.19], [w - 0.064, 0.016, 0.383], WOOD),
        box_part([0., 0.027, 0.386], [w - 0.064, 0.091, 0.013], BROWN),
    ];
    for s in [-1., 1.] {
        cabinet.extend([
            box_part(
                [s * w * 0.246, h * 0.5 + 0.011, -0.004],
                [w * 0.474, h - 0.21, 0.021],
                LEG,
            ),
            box_part(
                [s * w * 0.246, h * 0.5 + 0.011, -0.018],
                [w * 0.414, h - 0.286, 0.008],
                GREEN,
            ),
            box_part([s * 0.044, h - 0.187, -0.043], [0.022, 0.029, 0.043], GOLD),
        ]);
        tray.push(box_part(
            [s * (w * 0.5 - 0.034), 0.018, 0.192],
            [0.013, 0.108, 0.379],
            BROWN,
        ));
        tray.push(box_part(
            [s * 0.222, 0., -0.036],
            [0.024, 0.026, 0.049],
            GOLD,
        ));
    }
    tray.push(cylinder(
        [0., 0., -0.055],
        0.019,
        0.449,
        GOLD,
        Some(xyz(0., 0., PI * 0.5)),
        20,
    ));
    (
        place_parts(add(a.opens, [0., -h, 0.056]), IDENTITY, cabinet),
        tray,
    )
}
fn bowl(a: &Drawer) -> Vec<Value> {
    let p = &a.p;
    let dest = sub(a.target, scale(EY, p.radius));
    let center = sub(
        add(dest, scale(mv(&ry(a.target_angle), EZ), 0.142)),
        scale(EY, p.shelf + 0.022),
    );
    let mut table = stand_table(center, p.shelf, a.target_angle, 0.729, 0.546);
    let profile = json!([
        [0., 0., GLAZE],
        [0., 0.047, GLAZE],
        [0.012, 0.077, GLAZE],
        [0.034, 0.101, GLAZE],
        [0.054, 0.116, GOLD],
        [0.059, 0.119, GOLD],
        [0.062, 0.12, DEEP],
        [0.060, 0.127, GREEN],
        [0.039, 0.117, GREEN],
        [0.008, 0.092, GREEN],
        [-0.011, 0.073, DEEP],
        [-0.014, 0.053, GLAZE],
        [-0.022, 0.042, GLAZE],
        [-0.022, 0.]
    ]);
    table.push(turned_part(dest, profile, GREEN, 32));
    table
}
pub(super) fn props(a: &Drawer, center: &[Vec3], orientation: &[Mat3]) -> Value {
    let (cabinet, tray) = cabinet(a);
    let mut room = flat_room(
        -1.547,
        (a.last[2] + 1.37).max(a.first[2] + 1.14).max(4.42),
        2. * (a.last[0].abs() + 2.45).max(4.71),
    );
    room.extend(cabinet);
    room.extend(bowl(a));
    let orange = stand_object("orange", a.p.radius, 2. * a.p.radius);
    let objects = [
        object_motion("drawer", &a.t, &a.tray, &[IDENTITY], tray, None, None),
        object_motion("tangerine", &a.t, center, orientation, orange, None, None),
    ];
    object_tracks(&objects, room, a.hz, a.t.len())
}
