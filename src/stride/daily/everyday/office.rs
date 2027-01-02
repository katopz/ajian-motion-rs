use super::{desk, unknown};
use crate::stride::gift::prelude::*;

pub fn office(action: &str, take: Take) -> Result<Stage, AjianError> {
    let seconds = if action == "DeskCall" { 5.03 } else { 4.35 } / take.tempo;
    let mut s = match action {
        "Keyboard" | "Laptop" | "DeskCall" => Shot::seated(seconds, take)?,
        _ => Shot::standing(seconds, take)?,
    };
    match action {
        "Keyboard" => keyboard(&mut s),
        "Laptop" => laptop(&mut s),
        "DeskCall" => desk_call(&mut s),
        "CopyPage" => copy_page(&mut s),
        "PullScreen" => pull_screen(&mut s),
        _ => return unknown(action),
    }
    s.done()
}

fn monitor(s: &mut Shot, o: Vec3) {
    let c = add(o, [0., 0.261, 0.583]);
    s.scenery([
        rod(sub(c, scale(EY, 0.245)), c, 0.023, IRON),
        disk(sub(c, scale(EY, 0.246)), EY, 0.084, 0.029, STEEL),
        cube(c, [0.368, 0.243, 0.029], INK),
        cube(sub(c, scale(EZ, 0.016)), [0.341, 0.217, 0.007], SKY),
    ]);
}

fn keyboard(s: &mut Shot) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let o = desk(s);
    monitor(s, o);
    s.scenery([cube(add(o, [0., 0.012, 0.35]), [0.4, 0.023, 0.144], INK)]);
    for i in 0..4 {
        s.scenery((0..13).map(|j| {
            let at = [
                0.029 * f64::from(j - 6),
                0.026,
                0.304 + 0.031 * f64::from(i),
            ];
            let tone = if j == 12 { GOLD } else { STEEL };
            cube(add(o, at), [0.024, 0.008, 0.023], tone)
        }));
    }
    let enter = pulse(&u, 0.835, 0.079);
    s.lean(11. + 4.51 * ph.sin(), 6. * &enter, 2. * ph.cos());
    for k in PAIR {
        let q = &ph * (8. + k) + k;
        let reach = if k > 0. { 0.071 * &enter } else { 0. * &enter };
        let p = o + vec3(
            0.073 * k + 0.033 * (&q * 0.56).sin() + reach,
            0.049 + 0.016 * q.cos(),
            0.325 + 0.026 * (&q * 0.47).cos(),
        );
        s.hand(k, p, flat(EZ, DOWN).close(0.71 + 0.16 * q.cos()));
    }
    s.eyes(
        o + vec3(0., 0.259 - 0.21 * pulse(&u, 0.774, 0.112), 0.581),
        0.871,
    );
    s.mark(&[("Type", 0.167), ("Return", 0.836), ("Review", 0.947)]);
}

fn laptop(s: &mut Shot) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let o = desk(s);
    let a = wave(&u, 0.172, 0.624);
    let reach = hold(&u, 0., 0.163, 0.651, 0.971);
    s.lean(8. + 12. * &reach + 14. * &a, -8. * ph.sin(), 2. * ph.cos());
    let hinge = add(o, [0., 0.026, 0.469]);
    s.scenery([
        cube(add(hinge, [0., -0.013, -0.122]), [0.354, 0.026, 0.251], INK),
        cube(add(hinge, [0., 0.003, -0.09]), [0.276, 0.006, 0.127], STEEL),
    ]);
    let lid = s.prop(
        "Lid",
        vec![
            cube([0., 0.105, 0.], [0.352, 0.216, 0.015], COAL),
            cube([0., 0.105, -0.009], [0.325, 0.197, 0.005], SKY),
        ],
        hinge,
        degrees(-90. + 103. * a, 0., 0.),
    );
    s.hand(LEFT, add(o, [-0.151, 0.029, 0.291]), flat(EZ, DOWN));
    s.hand(
        RIGHT,
        mix(
            add(o, [0.201, 0.073, 0.293]),
            lid.point([0.09, 0.207, 0.]),
            reach,
        ),
        grip(EY).inward(ACROSS).fruit().close(0.58),
    );
    s.eyes(lid.point([0., 0.136, 0.]), 0.891);
    s.mark(&[("Grip", 0.153), ("Open", 0.427), ("Read", 0.819)]);
}

fn desk_call(s: &mut Shot) {
    let u = s.u.clone();
    let o = desk(s);
    let a = hold(&u, 0.097, 0.393, 0.762, 0.979);
    let ask = hold(&u, 0.383, 0.549, 0.634, 0.765);
    s.lean(17. - 13. * &a, -19. + 24. * &a, 7. * &a);
    let base = add(o, [-0.233, 0.078, 0.327]);
    s.scenery([
        cube(add(base, [0., -0.041, 0.]), [0.21, 0.074, 0.189], JADE),
        cube(add(base, [0.052, 0.002, 0.]), [0.067, 0.011, 0.124], MILK),
    ]);
    s.eyes(mix(base, [0.68, 1.112, 1.798], &a), 0.602);
    let c = mix(
        add(base, [-0.055, 0.024, 0.]),
        s.a.at(5) + [-0.127, 0.001, 0.072],
        &a,
    );
    let mut parts = vec![rod([0., -0.101, 0.], [0., 0.101, 0.], 0.02, INK)];
    parts.extend(PAIR.map(|k| disk([0.015, 0.097 * k, 0.], EX, 0.041, 0.062, INK)));
    let receiver = s.tool(
        LEFT,
        "Receiver",
        parts,
        c,
        degrees(-64. + 37. * &a, -9. * &a, 0.),
        grip(EY),
    );
    s.rope(
        "Cord",
        add(base, [0.003, 0., 0.062]),
        receiver.point([0., -0.111, 0.013]),
        0.005,
        COAL,
    );
    s.hand(
        RIGHT,
        o + vec3(
            0.157 + 0.111 * &ask,
            0.014 + 0.246 * &ask,
            0.302 + 0.113 * &ask,
        ),
        flat(EZ, DOWN),
    );
    s.mark(&[
        ("Lift", 0.215),
        ("Answer", 0.427),
        ("Respond", 0.601),
        ("Hang up", 0.972),
    ]);
}

fn copy_page(s: &mut Shot) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let a = wave(&u, 0.114, 0.507);
    let press = pulse(&u, 0.77, 0.042);
    s.body(
        0.027 + 0.062 * &a + 0.021 * &press,
        0.05 * ph.sin(),
        0.017,
        13. + 9. * &a,
        -13. + 23. * &a,
        3. * ph.cos(),
    );
    s.scenery([
        cube([0., 0.452, 0.547], [0.823, 0.904, 0.572], ICE),
        cube([0., 0.909, 0.522], [0.523, 0.021, 0.403], BLUE),
        cube([0., 0.925, 0.494], [0.32, 0.009, 0.231], MILK),
        disk([0.322, 0.917, 0.356], EY, 0.042, 0.021, JADE),
    ]);
    let lid = s.prop(
        "Cover",
        vec![cube([0., 0., -0.195], [0.546, 0.047, 0.39], STEEL)],
        [0., 0.951, 0.674],
        degrees(47. * (1. - &a), 0., 0.),
    );
    s.hand(LEFT, lid.point([-0.128, 0.024, -0.367]), flat(EZ, DOWN));
    s.hand(
        RIGHT,
        vec3(
            0.291 + 0.03 * &a,
            1.124 - 0.107 * &a - 0.091 * press,
            0.257 + 0.097 * &a,
        ),
        flat(EZ, DOWN),
    );
    s.eyes(vec3(0.3 * wave(&u, 0.49, 0.693), 0.917, 0.419), 0.842);
    s.mark(&[("Close", 0.334), ("Press start", 0.774)]);
}

fn pull_screen(s: &mut Shot) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let down = wave(&u, 0.28, 0.731);
    let release = wave(&u, 0.819, 1.);
    s.body(
        0.025 + 0.128 * &down,
        0.026 * ph.cos(),
        0.039 * &down,
        1. + 16. * &down,
        -6. * ph.sin(),
        0.,
    );
    let y = 1.605 - 0.758 * down;
    s.scenery([rod(
        [-0.643, 1.966, 0.302],
        [0.643, 1.966, 0.302],
        0.054,
        IRON,
    )]);
    s.prop(
        "Screen",
        vec![cube([0, 0, 0], [1.148, 1., 0.011], MILK)],
        vec3(0., (&y + 1.966) / 2., 0.302),
        ID,
    );
    s.tall(&(1.966 - &y));
    let bar = vec3(0., y, 0.302);
    s.prop(
        "Bar",
        vec![rod([-0.623, 0., 0.], [0.623, 0., 0.], 0.021, INK)],
        &bar,
        ID,
    );
    for k in PAIR {
        let a = hold(&u, 0., 0.27, 0.801, 1.);
        s.hand(
            k,
            mix([k * 0.218, 1.038, 0.189], &bar + [k * 0.176, 0., 0.], &a),
            grip(EX).inward(DOWN).close(0.53 + 0.41 * &a),
        );
    }
    s.eyes(bar + vec3(0., 0.18 + 0.327 * release, 0.), 0.738);
    s.mark(&[("Catch", 0.276), ("Unroll", 0.519), ("Release", 0.891)]);
}
