use super::{desk, seat_floor, unknown};
use crate::stride::gift::prelude::*;
use serde_json::Value;

fn book(w: f64) -> Vec<Value> {
    let (h, t) = (0.216, 0.04);
    let mut parts = vec![
        cube([0., 0., 0.003], [w, h, t], PINE),
        cube([0., 0., -0.005], [w - 0.014, h - 0.015, t - 0.006], CREAM),
        cube([0., 0., -t * 0.5 - 0.003], [0.008, h, 0.004], OAK),
    ];
    for i in 0..6 {
        for k in PAIR {
            parts.push(cube(
                [
                    k * w * 0.244,
                    h * (0.31 - 0.104 * f64::from(i)),
                    -0.5 * t - 0.003,
                ],
                [w * if i == 5 { 0.31 } else { 0.37 }, 0.005, 0.003],
                BARK,
            ));
        }
    }
    parts
}

pub fn reading(action: &str, take: Take) -> Result<Stage, AjianError> {
    let seconds = if action == "DozeOff" { 5.47 } else { 4.32 } / take.tempo;
    let mut s = match action {
        "Broadsheet" | "DozeOff" | "TurnPage" => Shot::seated(seconds, take)?,
        _ => Shot::standing(seconds, take)?,
    };
    match action {
        "TurnPage" => turn_page(&mut s),
        "ShelfSearch" => shelf_search(&mut s),
        "CradleBooks" => cradle_books(&mut s),
        "Broadsheet" => broadsheet(&mut s),
        "StudyScroll" => study_scroll(&mut s),
        "DozeOff" => doze_off(&mut s),
        _ => return unknown(action),
    }
    s.done()
}

fn turn_page(s: &mut Shot) {
    let u = s.u.clone();
    let a = hold(&u, 0.053, 0.342, 0.693, 0.943);
    let o = seat_floor(s);
    let flip = wave(&u, 0.24, 0.687);
    s.lean(8. + 6. * &a, 7. - 14. * &flip, 2. * &a);
    let r = degrees(51. - 7. * &a, -6. + 11. * &flip, 0.);
    let b = s.tool(
        LEFT,
        "Hardback",
        book(0.312),
        o + vec3(
            -0.008 - 0.028 * &flip,
            1.068 + 0.058 * &a,
            0.359 + 0.022 * &a,
        ),
        &r,
        grip(EY).at([-0.143, -0.05, 0.]).close(0.64),
    );
    let mut sheet = vec![cube([0.074, 0., 0.], [0.148, 0.196, 0.004], MILK)];
    sheet.extend((0..6).map(|i| {
        cube(
            [0.073, 0.067 - 0.019 * f64::from(i), -0.003],
            [0.104, 0.004, 0.002],
            STEEL,
        )
    }));
    let page = s.prop(
        "Page",
        sheet,
        b.point([0., 0., -0.024]),
        r * yawed(std::f64::consts::PI * &flip),
    );
    let palm = page.point([0.128, 0.053, 0.]);
    s.hand(
        RIGHT,
        mix(
            add(o, [0.226, 0.947, 0.248]),
            palm,
            hold(&u, 0., 0.236, 0.7, 1.),
        ),
        grip(EY).fruit().close(0.16 + 0.48 * &a).r(0.026),
    );
    s.eyes(b.point(vec3(0.079 - 0.16 * &flip, 0.038, 0.)), 0.89);
    s.mark(&[("Catch corner", 0.222), ("Turn", 0.451), ("Release", 0.704)]);
}

fn shelf_search(s: &mut Shot) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let sweep = s.curve(&[
        (0., 0.23),
        (0.27, -0.097),
        (0.52, 0.03),
        (0.703, 0.287),
        (0.91, 0.189),
        (1., 0.189),
    ]);
    let reach = hold(&u, 0.005, 0.196, 0.811, 1.);
    s.body(
        0.043 - 0.032 * &reach,
        0.163 * &sweep,
        0.012,
        7. - 10. * &reach,
        41. * &sweep - 7.,
        -6. * &reach,
    );
    s.scenery([
        cube([0., 1.309, 0.578], [1.13, 0.034, 0.287], OAK),
        cube([0., 1.637, 0.578], [1.13, 0.034, 0.287], OAK),
    ]);
    for i in 0..17usize {
        let x = (i as f64 - 8.) * 0.06;
        let h = 0.221 + 0.02 * (i % 4) as f64;
        s.scenery([
            cube(
                [x, 1.326 + h / 2., 0.56],
                [0.058, h, 0.196],
                [BLUE, BARK, RED, JADE, SAND][i % 5],
            ),
            cube([x, 1.391, 0.46], [0.041, 0.026, 0.007], CREAM),
        ]);
    }
    let p = vec3(sweep, 1.439 + 0.046 * (ph * 2.).sin(), 0.403);
    s.hand(RIGHT, mix([0.23, 1.029, 0.237], &p, reach), flat(EY, EZ));
    s.hand(
        LEFT,
        [-0.268, 1.325, 0.431],
        flat(EZ, DOWN).on(band(&u, 0.12, 0.86)),
    );
    s.eyes_lead(p, 0.867, 0.137);
    s.mark(&[("Scan", 0.188), ("Pause", 0.493), ("Find", 0.879)]);
}

fn cradle_books(s: &mut Shot) {
    let u = s.u.clone();
    let slip = wave(&u, 0.203, 0.386);
    let catch = wave(&u, 0.409, 0.689);
    let b = &slip - &catch;
    let slant = (TAU * &u).sin();
    s.body(
        0.027 + 0.124 * &b,
        -0.04 * &b,
        0.028 * &b,
        5. + 13. * &b - 9. * &catch,
        12. - 31. * &catch,
        4. - 10. * &b,
    );
    let p = vec3(
        0.047 - 0.124 * &b - 0.076 * &catch,
        1.118 - 0.191 * &b + 0.041 * &catch,
        0.331 + 0.069 * &b - 0.119 * &catch,
    );
    let r = degrees(5. + 13. * &b, -5. + 16. * &catch, 4. + 17. * &b);
    let mut parts = vec![];
    for (i, tone) in [BARK, BLUE, GOLD, PINE, RED].into_iter().enumerate() {
        let i = i as f64;
        let x = 0.018 * (4. * i).sin();
        parts.extend([
            cube([x, 0.046 * (i - 2.), 0.], [0.281, 0.044, 0.195], tone),
            cube([x, 0.046 * (i - 2.), 0.01], [0.266, 0.033, 0.19], CREAM),
        ]);
    }
    let ob = s.prop("Stack", parts, &p, r);
    s.hand(LEFT, ob.point([-0.073, -0.113, 0.]), flat(EZ, EY));
    let hug = ob.point([0.125, 0.025, 0.063]);
    let open = vec3(
        0.246 + 0.064 * &slant,
        0.989 - 0.081 * &b,
        0.189 + 0.123 * &slip,
    );
    s.hand(
        RIGHT,
        mix(open, hug, wave(&u, 0.221, 0.456)),
        flat(EY, ACROSS),
    );
    s.eyes(
        mix(
            p,
            [0.6, 1.41, 1.84],
            1. - hold(&u, 0.09, 0.267, 0.634, 0.882),
        ),
        0.792,
    );
    s.mark(&[("Slip", 0.262), ("Catch", 0.421), ("Hug", 0.69)]);
}

fn broadsheet(s: &mut Shot) {
    let u = s.u.clone();
    let peer = hold(&u, 0.198, 0.417, 0.703, 0.935);
    let c = seat_floor(s) + vec3(-0.09 * &peer, 1.273 - 0.218 * &peer, 0.361 - 0.028 * &peer);
    s.lean(-5. + 19. * &peer, 22. * &peer, -8. * &peer);
    let r = degrees(14. + 32. * &peer, 11. * &peer, 4. + 9. * &peer);
    let mut sheet = vec![
        cube([0, 0, 0], [0.452, 0.414, 0.007], MILK),
        cube([0., 0.154, 0.005], [0.39, 0.044, 0.003], PINE),
    ];
    for i in 0..3 {
        sheet.extend((0..11).map(|j| {
            cube(
                [
                    0.138 * (f64::from(i) - 1.),
                    0.09 - 0.024 * f64::from(j),
                    0.005,
                ],
                [0.111, 0.008, 0.003],
                STEEL,
            )
        }));
    }
    s.two(
        "Newspaper",
        sheet,
        &c,
        r,
        [[-0.204, -0.06, 0.], [0.204, -0.06, 0.]],
        grip(EY),
    );
    s.eyes(
        mix(c, [1.19, 1.284, 2.18], hold(&u, 0.14, 0.35, 0.742, 0.921)),
        0.907,
    );
    s.mark(&[("Read", 0.12), ("Peek", 0.41), ("Resume", 0.937)]);
}

fn study_scroll(s: &mut Shot) {
    let u = s.u.clone();
    let open = wave(&u, 0.045, 0.321);
    let q = s.curve(&[
        (0., 0.),
        (0.296, 0.),
        (0.467, 0.53),
        (0.586, 0.53),
        (0.794, 1.),
        (1., 0.87),
    ]);
    let half = 0.073 + 0.146 * &open - 0.035 * &q;
    let centre = vec3(
        -0.028 + 0.071 * &q,
        1.067 + 0.161 * &open + 0.101 * &q,
        0.319 + 0.028 * &q,
    );
    let r = degrees(21. + 9. * &q, 3., -8. + 12. * &q);
    s.body(
        0.036 - 0.021 * &q,
        0.014 * &q,
        0.,
        11. - 12. * &q,
        8. - 13. * &q,
        -3. + 8. * &q,
    );
    for (k, name) in [(LEFT, "Roll -1"), (RIGHT, "Roll 1")] {
        s.tool(
            k,
            name,
            vec![
                rod([-0.189, 0., 0.], [0.189, 0., 0.], 0.016, BARK),
                rod([-0.111, 0., 0.], [0.111, 0., 0.], 0.031, CREAM),
            ],
            &centre + &r * EY * (&half * k),
            &r,
            grip(EX).inward(DOWN).at([k * 0.149, 0., 0.]),
        );
    }
    let mut parchment = vec![cube([0, 0, 0], [0.218, 1., 0.005], CREAM)];
    parchment
        .extend([-1., 0., 1.].map(|i| cube([0.044 * i, 0., -0.004], [0.009, 0.67, 0.002], BARK)));
    s.prop("Parchment", parchment, &centre, r);
    s.tall(&(2. * half));
    let line = 0.082 * (5. * std::f64::consts::PI * &u).cos();
    s.eyes(centre + vec3(0., line, 0.), 0.91);
    s.mark(&[("Unroll", 0.234), ("Advance", 0.496), ("Read", 0.818)]);
}

fn doze_off(s: &mut Shot) {
    let u = s.u.clone();
    let o = desk(s);
    let sag = s.curve(&[
        (0., 0.),
        (0.31, 0.79),
        (0.404, 0.18),
        (0.56, 0.35),
        (0.84, 1.),
        (1., 0.98),
    ]);
    s.lean(14. + 32. * &sag, -6. * &sag, 3. + 9. * &sag);
    s.scenery([
        block(add(o, [0., 0.024, 0.39]), [0.346, 0.045, 0.239], PINE, ID),
        cube(add(o, [0., 0.048, 0.39]), [0.324, 0.009, 0.221], CREAM),
        cube(add(o, [0., 0.052, 0.39]), [0.008, 0.005, 0.22], BARK),
    ]);
    s.hand(
        RIGHT,
        o + vec3(0.153 - 0.033 * &sag, 0.054, 0.324 + 0.021 * &sag),
        flat(EZ, DOWN),
    );
    let cheek = s.a.at(5) + [-0.093, -0.015, 0.084];
    s.hand(
        LEFT,
        mix(add(o, [-0.19, 0.093, 0.289]), cheek, wave(&u, 0.397, 0.719)),
        grip(EY).fruit().close(0.49),
    );
    s.eyes(add(o, [0., -0.08, 0.425]), 0.642 + 0.33 * sag);
    s.mark(&[("Nod", 0.309), ("Wake", 0.412), ("Slump", 0.848)]);
}
