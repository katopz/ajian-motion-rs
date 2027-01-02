use super::{desk, unknown};
use crate::stride::gift::prelude::*;

pub fn stationery(action: &str, take: Take) -> Result<Stage, AjianError> {
    let seconds = if action == "SortTabs" { 4.91 } else { 3.91 } / take.tempo;
    let mut s = match action {
        "Autograph" => Shot::seated(seconds, take)?,
        _ => Shot::standing(seconds, take)?,
    };
    match action {
        "Autograph" => autograph(&mut s),
        "BoardGraph" => board_graph(&mut s),
        "InkSeal" => ink_seal(&mut s),
        "PinNotice" => pin_notice(&mut s),
        "SortTabs" => sort_tabs(&mut s),
        "RipSheet" => rip_sheet(&mut s),
        _ => return unknown(action),
    }
    s.done()
}

fn autograph(s: &mut Shot) {
    let u = s.u.clone();
    let a = hold(&u, 0.02, 0.239, 0.758, 0.953);
    let o = desk(s);
    s.scenery([
        cube(add(o, [0., 0.007, 0.361]), [0.366, 0.013, 0.243], BLUE),
        cube(add(o, [0., 0.016, 0.361]), [0.341, 0.006, 0.217], MILK),
    ]);
    let q = wave(&u, 0.193, 0.774);
    let t = TAU * &q * 3.39;
    let tip = o + vec3(
        -0.098 + 0.231 * &q + 0.027 * t.sin(),
        0.021 + 0.078 * (1. - &a),
        0.346 + 0.036 * t.cos() - 0.05 * wave(&u, 0.64, 0.8),
    );
    s.lean(9. + 15. * a, -16. + 24. * &q, 4. - 6. * q);
    let r = degrees(-22. + 6. * t.cos(), 0., -18. - 13. * t.sin());
    s.tool(
        RIGHT,
        "Pen",
        vec![
            rod([0., 0., 0.], [0., 0.177, 0.], 0.008, INK),
            disk([0., 0.142, 0.], EY, 0.01, 0.026, GOLD),
        ],
        &tip,
        r,
        grip(EY).at([0., 0.059, 0.]).r(0.026),
    );
    s.hand(LEFT, add(o, [-0.148, 0.022, 0.412]), flat(EZ, DOWN));
    for i in 0..8 {
        let at = f64::from(i) * 0.068;
        let trail = written(&u, &tip, 0.197 + at, 0.279 + at, false)
            .iter()
            .map(|p| [p[0], o[1] + 0.021, p[2]])
            .collect::<Vec<_>>();
        s.prop(&format!("Ink {i}"), line(&trail, 0.0028, BLUE), [0.; 3], ID);
        s.stage.show((0.26 + 0.068 * f64::from(i)) * s.d);
    }
    s.eyes(tip, 0.77);
    s.mark(&[("Sign", 0.232), ("Flourish", 0.655), ("Lift", 0.815)]);
}

/// Every third position of a pen between two parts of the clip.
fn written(u: &Curve, tip: &Points, from: f64, to: f64, ends: bool) -> Vec<Vec3> {
    u.0.iter()
        .zip(&tip.0)
        .filter(|(&u, _)| u > from && u < to || ends && (u == from || u == to))
        .map(|(_, &p)| p)
        .step_by(3)
        .collect()
}

fn board_graph(s: &mut Shot) {
    let u = s.u.clone();
    s.scenery([
        cube([0.076, 1.31, 0.453], [0.905, 0.59, 0.032], PINE),
        cube([0.076, 1.31, 0.433], [0.873, 0.557, 0.012], MILK),
        cube([-0.245, 1.287, 0.422], [0.006, 0.426, 0.007], INK),
        cube([0.093, 1.087, 0.422], [0.679, 0.006, 0.007], INK),
    ]);
    const KEYS: [(f64, Vec3); 6] = [
        (0.189, [-0.193, 1.147, 0.]),
        (0.35, [-0.062, 1.277, 0.]),
        (0.483, [0.064, 1.203, 0.]),
        (0.622, [0.179, 1.377, 0.]),
        (0.72, [0.248, 1.35, 0.]),
        (0.859, [0.364, 1.514, 0.]),
    ];
    let q = s.path(&KEYS);
    let w = hold(&u, 0., 0.18, 0.857, 1.);
    let p = vec3(q.axis(0), q.axis(1), 0.420 - 0.106 * (1. - w));
    s.body(
        0.074 * (1. - &u),
        -0.06 + 0.144 * &u,
        0.012,
        13. - 17. * &u,
        -24. + 41. * &u,
        8. - 13. * &u,
    );
    s.tool(
        RIGHT,
        "Marker",
        vec![
            rod([0., 0., -0.146], [0., 0., 0.], 0.014, BLUE),
            rod([0., 0., -0.145], [0., 0., -0.113], 0.016, SUN),
        ],
        &p,
        ID,
        grip(EZ).at([0., 0., -0.069]),
    );
    for (i, key) in KEYS.windows(2).enumerate() {
        let (from, to) = (key[0].0, key[1].0);
        let points = written(&u, &p, from, to, true);
        s.prop(
            &format!("Graph {i}"),
            line(&points, 0.006, JADE),
            [0.; 3],
            ID,
        );
        s.stage.show((to - 0.016) * s.d);
    }
    s.eyes(p, 0.92);
    s.mark(&[("Start", 0.187), ("Dip", 0.481), ("End", 0.859)]);
}

fn ink_seal(s: &mut Shot) {
    let u = s.u.clone();
    s.table(0.863);
    let w = pulse(&u, 0.203, 0.065) + pulse(&u, 0.611, 0.056);
    let x = s.curve(&[
        (0., 0.127),
        (0.134, 0.253),
        (0.281, 0.253),
        (0.536, -0.022),
        (0.698, -0.022),
        (1., 0.186),
    ]);
    let y = s.curve(&[
        (0., 1.038),
        (0.21, 0.891),
        (0.397, 1.168),
        (0.603, 0.872),
        (0.648, 0.872),
        (0.813, 1.081),
        (1., 1.02),
    ]);
    let z = s.curve(&[
        (0., 0.309),
        (0.21, 0.427),
        (0.408, 0.337),
        (0.601, 0.396),
        (0.699, 0.396),
        (1., 0.301),
    ]);
    s.body(
        0.038 + 0.052 * &w,
        0.22 * &x,
        0.03,
        15. + 8. * &w,
        37. * &x - 13.,
        2. * w,
    );
    s.scenery([
        cube([-0.047, 0.868, 0.424], [0.324, 0.009, 0.235], MILK),
        disk([0.253, 0.876, 0.427], EY, 0.066, 0.027, PLUM),
    ]);
    s.hand(LEFT, [-0.167, 0.876, 0.377], flat(EZ, DOWN));
    let p = vec3(x, y, z);
    s.tool(
        RIGHT,
        "Seal",
        vec![
            disk([0., 0.013, 0.], EY, 0.04, 0.026, INK),
            rod([0., 0.026, 0.], [0., 0.113, 0.], 0.021, OAK),
            bead([0., 0.112, 0.], 0.035, BARK),
        ],
        &p,
        ID,
        grip(EY).at([0., 0.072, 0.]),
    );
    s.prop(
        "Mark",
        vec![ring([0, 0, 0], EY, 0.036, 0.006, 0.004, RED)],
        [-0.022, 0.876, 0.396],
        ID,
    );
    s.stage.show(0.606 * s.d);
    s.eyes(p, 0.781);
    s.mark(&[("Ink", 0.21), ("Press", 0.614), ("Check", 0.849)]);
}

fn pin_notice(s: &mut Shot) {
    let u = s.u.clone();
    let sway = (TAU * &u).sin();
    let lift = wave(&u, 0.047, 0.438);
    let n = wave(&u, 0.756, 0.958);
    s.scenery([cube([0., 1.343, 0.428], [0.99, 0.665, 0.036], OAK)]);
    s.body(
        0.061 - 0.042 * &lift,
        -0.054 * &sway,
        0.019,
        7. - 9. * &lift,
        -16. * &sway,
        4. * &sway,
    );
    let p = vec3(0., 1.023 + 0.369 * &lift, 0.291 + 0.103 * &lift);
    let r = degrees(37. * (1. - &lift), 0., 11. * (1. - &lift));
    let mut sheet = vec![
        cube([0, 0, 0], [0.361, 0.286, 0.007], CREAM),
        cube([0., 0.062, -0.005], [0.268, 0.046, 0.004], RED),
    ];
    sheet.extend((0..4).map(|j| {
        cube(
            [0., -0.002 - 0.029 * f64::from(j), -0.005],
            [0.227, 0.009, 0.003],
            IRON,
        )
    }));
    let card = s.prop("Notice", sheet, &p, r);
    for (k, t, name) in [(LEFT, 0.49, "Tack -1"), (RIGHT, 0.707, "Tack 1")] {
        let spot = card.point([k * 0.154, 0.122, -0.008]);
        let tap = pulse(&u, t, 0.037);
        let away = vec3(
            0.078 * k * &n,
            -0.206 * &n,
            -0.032 + 0.028 * tap - 0.139 * &n,
        );
        s.hand(k, &spot + away, grip(EY).fruit().close(0.67 - 0.51 * &n));
        s.prop(name, vec![bead([0, 0, 0], 0.013, RED)], spot, ID);
        s.stage.show(t * s.d);
    }
    s.eyes(p + vec3(-0.14 * sway, 0.094, 0.), 0.86);
    s.mark(&[("Lift", 0.268), ("Pin left", 0.49), ("Pin right", 0.707)]);
}

fn sort_tabs(s: &mut Shot) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let a = hold(&u, 0.02, 0.239, 0.758, 0.953);
    s.table(0.783);
    s.scenery([
        cube([0., 0.859, 0.467], [0.537, 0.154, 0.267], PINE),
        cube([0., 0.884, 0.329], [0.146, 0.047, 0.009], GOLD),
    ]);
    let b = wave(&u, 0.135, 0.787);
    s.body(
        0.032 + 0.081 * &a,
        -0.066 + 0.121 * &b,
        0.029,
        9. + 18. * &a,
        -14. + 26. * &b,
        -4. * ph.sin(),
    );
    for j in 0..8usize {
        let k = j as f64;
        let shift = wave(&u, 0.115 + 0.079 * k, 0.235 + 0.079 * k);
        let r = degrees(0., 0., -18. + 39. * &shift);
        let p = vec3(-0.12 + k * 0.037 - 0.05 * shift, 0.912, 0.47);
        let tone = [SAND, BLUE, JADE][j % 3];
        s.prop(
            &format!("Folder {j}"),
            vec![
                cube([0., 0.021, 0.], [0.013, 0.204, 0.207], tone),
                cube([0., 0.13, -0.042], [0.017, 0.023, 0.066], MILK),
            ],
            p,
            r,
        );
    }
    let fast = ph * 7.;
    let c = vec3(-0.15 + 0.281 * b, 1.058 + 0.028 * fast.cos() * a, 0.414);
    s.hand(RIGHT, &c, grip(EY).fruit().close(0.43 + 0.215 * fast.sin()));
    let rest = vec3(-0.123, -0.027 - 0.015 * fast.cos(), 0.025);
    s.hand(LEFT, &c + rest, grip(EY).fruit().close(0.31));
    s.eyes(c, 0.93);
    s.mark(&[("Search", 0.176), ("Separate", 0.471), ("Locate", 0.804)]);
}

fn rip_sheet(s: &mut Shot) {
    let u = s.u.clone();
    let tear = wave(&u, 0.339, 0.652);
    let up = hold(&u, 0., 0.292, 0.636, 1.);
    s.body(
        0.019 + 0.036 * &tear,
        0.04 * (TAU * &u).sin(),
        0.012,
        5. + 9. * &up - 8. * &tear,
        24. * &tear - 14.,
        5. * &up,
    );
    for (k, name) in [(LEFT, "Half -1"), (RIGHT, "Half 1")] {
        let p = vec3(
            k * (0.078 + 0.209 * &tear),
            0.997 + 0.293 * &up + 0.087 * k * &tear,
            0.291 + 0.06 * &up - 0.059 * k * &tear,
        );
        let r = degrees(12. - 23. * k * &tear, 19. * k * &tear, -27. * k * &tear);
        s.tool(
            k,
            name,
            vec![
                cube([0, 0, 0], [0.156, 0.216, 0.006], MILK),
                cube([0., 0.002, 0.004], [0.139, 0.073, 0.003], SKY),
            ],
            p,
            r,
            grip(EY).at([-0.017 * k, 0.076, 0.]).close(0.835),
        );
    }
    s.eyes(vec3(0., 1.035 + 0.267 * up, 0.305), 0.78);
    s.mark(&[("Tension", 0.277), ("Tear", 0.43), ("Separate", 0.68)]);
}
