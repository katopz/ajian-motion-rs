use super::unknown;
use crate::stride::gift::prelude::*;
use serde_json::json;

pub fn wear(action: &str, take: Take) -> Result<Stage, AjianError> {
    let mut s = Shot::standing(3.96 / take.tempo, take)?;
    match action {
        "SunHat" => sun_hat(&mut s),
        "TimeCheck" => time_check(&mut s),
        "Shades" => shades(&mut s),
        _ => return unknown(action),
    }
    s.done()
}

fn sun_hat(s: &mut Shot) {
    let u = s.u.clone();
    let p = TAU * &u;
    let lift = wave(&u, 0.037, 0.422);
    let put = wave(&u, 0.387, 0.676);
    s.body(
        0.018 + 0.044 * &put,
        0.022 * p.sin(),
        0.023,
        9. + 11. * &put,
        -9. + 15. * &u,
        2. * p.cos(),
    );
    s.eyes([0., 1.586, 0.684], 0.494);
    let c = mix(
        vec3(0., 1.114 + 0.540 * &lift, 0.318 - 0.161 * &lift),
        s.on_joint(5, [0., 0.146, 0.01]),
        &put,
    );
    let r = degrees(-14. * (1. - lift) + 5. * put, 0., 5. * p.sin());
    let crown = json!([[0, 0.143], [0.072, 0.136], [0.122, 0.105], [0.133, 0]]);
    let hat = s.prop(
        "Sun hat",
        vec![
            disk([0, 0, 0], EY, 0.227, 0.013, SAND),
            turned([0, 0, 0], crown, CREAM, None, 32),
            disk([0., 0.022, 0.], EY, 0.145, 0.028, PLUM),
        ],
        c,
        r,
    );
    for k in PAIR {
        let brim = hat.point([k * 0.192, 0., 0.048]);
        s.hand(
            k,
            mix(brim, [k * 0.297, 1.131, 0.196], wave(&u, 0.764, 1.)),
            grip(EY)
                .fruit()
                .close(0.48)
                .pole([k * 0.94, -0.286, -0.113]),
        );
    }
    s.mark(&[("Raise", 0.28), ("Seat brim", 0.646), ("Release", 0.84)]);
}

fn time_check(s: &mut Shot) {
    let u = s.u.clone();
    let a = hold(&u, 0.059, 0.36, 0.707, 0.954);
    s.body(0.036, 0.042 * &a, 0.024, 3. + 15. * &a, -19. * &a, 3. * &a);
    let c = vec3(-0.244 + 0.332 * &a, 0.911 + 0.285 * &a, 0.121 + 0.169 * &a);
    s.hand(
        LEFT,
        c,
        grip(EY).fruit().close(0.337).pole([-0.95, -0.487, -0.115]),
    );
    let wrist = s.a.at(9);
    let axis = (&wrist - s.a.at(8)).unit();
    let strap: Turns = axis.0.iter().map(|&y| along(y, EZ)).collect();
    s.prop(
        "Watch",
        vec![
            ring([0, 0, 0], EY, 0.036, 0.011, 0.028, BARK),
            disk([0., 0., 0.037], EZ, 0.029, 0.012, GOLD),
            disk([0., 0., 0.045], EZ, 0.023, 0.006, MILK),
            rod([0., 0., 0.049], [0.012, 0.015, 0.049], 0.003, INK),
        ],
        &wrist - 0.035 * axis,
        strap * yawed(-0.794 + 0.637 * &a),
    );
    s.eyes(
        mix(
            [0., 1.517, 1.374],
            wrist,
            hold(&u, 0.091, 0.338, 0.764, 0.95),
        ),
        0.904,
    );
    s.mark(&[("Lift", 0.227), ("Read", 0.471), ("Lower", 0.822)]);
}

fn shades(s: &mut Shot) {
    let u = s.u.clone();
    let lower = hold(&u, 0.252, 0.424, 0.665, 0.829);
    s.body(
        0.031,
        0.06 * &lower,
        0.022,
        4. + 19. * &lower,
        26. * &lower,
        -8. * &lower,
    );
    s.eyes(vec3(0.746 * &lower, 1.448 + 0.191 * &lower, 1.27), 0.79);
    let mut parts = vec![rod([-0.081, 0., 0.], [0.081, 0., 0.], 0.006, IRON)];
    for k in PAIR {
        parts.extend([
            disk([k * 0.048, 0., 0.], EZ, 0.044, 0.009, DARK),
            ring([k * 0.048, 0., 0.], EZ, 0.046, 0.005, 0.011, GOLD),
            rod([k * 0.092, 0., 0.], [k * 0.104, 0.021, -0.126], 0.005, COAL),
        ]);
    }
    let glasses = s.prop(
        "Sunglasses",
        parts,
        s.on_joint(5, vec3(0., 0.038 - 0.042 * &lower, 0.124 + 0.013 * &lower)),
        s.a.turn(5) * degrees(15. * &lower, 0., 0.),
    );
    let p = mix(
        [0.217, 1.008, 0.216],
        glasses.point([0.119, 0., 0.021]),
        hold(&u, 0., 0.23, 0.838, 1.),
    );
    s.hand(
        RIGHT,
        p,
        grip(EY).fruit().close(0.397).pole([0.961, -0.25, -0.129]),
    );
    s.mark(&[("Touch", 0.226), ("Peer", 0.544), ("Reset", 0.856)]);
}
