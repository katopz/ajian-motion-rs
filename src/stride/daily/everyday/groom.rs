use super::unknown;
use crate::stride::gift::prelude::*;

pub fn groom(action: &str, take: Take) -> Result<Stage, AjianError> {
    let mut s = Shot::standing(4.26 / take.tempo, take)?;
    let a = hold(&s.u, 0.012, 0.24, 0.798, 0.98);
    match action {
        "BrushTeeth" => brush_teeth(&mut s, &a),
        "LipColor" => lip_color(&mut s),
        "BlowDry" => blow_dry(&mut s, &a),
        "Perfume" => perfume(&mut s, &a),
        _ => return unknown(action),
    }
    s.done()
}

fn brush_teeth(s: &mut Shot, a: &Curve) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let n = (&ph * 8.).sin() * a;
    s.body(
        0.028 + 0.024 * a,
        0.019 * ph.cos(),
        0.027,
        4. + 14. * a,
        -8. + 12. * &u,
        3. * ph.cos(),
    );
    s.eyes([0., 1.522, 0.856], 0.757);
    let mouth = vec3(0.096 + 0.041 * n, -0.016 + 0.009 * (2. * &ph).cos(), 0.189);
    let c = mix([0.222, 1.024, 0.245], s.on_joint(5, mouth), a);
    s.tool(
        RIGHT,
        "Toothbrush",
        vec![
            rod([0.044, 0., 0.013], [-0.128, 0., -0.046], 0.009, JADE),
            cube([-0.111, 0., -0.069], [0.043, 0.016, 0.041], MILK),
        ],
        c,
        ID,
        grip(EX).inward(DOWN).power(),
    );
    s.tool(
        LEFT,
        "Rinse cup",
        vessel(0.046, 0.126, SKY),
        vec3(-0.186, 1.009 + 0.117 * a, 0.289 + 0.019 * ph.cos()),
        ID,
        grip(EY).vessel(),
    );
    s.mark(&[("Brush", 0.24), ("Change side", 0.571), ("Pause", 0.882)]);
}

fn lip_color(s: &mut Shot) {
    let u = s.u.clone();
    let mirror = hold(&u, 0., 0.242, 0.849, 1.);
    let apply = hold(&u, 0.217, 0.447, 0.711, 0.926);
    let m = vec3(
        -0.187 + 0.092 * &mirror,
        1.019 + 0.366 * &mirror,
        0.254 + 0.128 * &mirror,
    );
    s.body(
        0.018,
        -0.029 * &mirror,
        0.,
        11. * &apply,
        -12. * &mirror,
        5. * &apply,
    );
    s.eyes(&m, 0.801);
    s.tool(
        LEFT,
        "Compact",
        vec![
            disk([0, 0, 0], EZ, 0.085, 0.021, GOLD),
            disk([0., 0., -0.013], EZ, 0.074, 0.008, ICE),
            rod([0., -0.128, 0.], [0., -0.064, 0.], 0.011, GOLD),
        ],
        m,
        fixed(14., -22., 0.),
        grip(EY).at([0., -0.102, 0.]),
    );
    let lips = s.on_joint(
        5,
        vec3(0.037 + 0.026 * (TAU * &u * 4.).sin(), -0.067, 0.149),
    );
    s.tool(
        RIGHT,
        "Lip color",
        vec![
            disk([0, 0, 0], EY, 0.014, 0.062, PLUM),
            disk([0., 0.045, 0.], EY, 0.012, 0.032, RED),
        ],
        mix([0.207, 0.954, 0.249], lips, apply),
        fixed(-27., 0., 27.),
        grip(EY).r(0.026),
    );
    s.mark(&[("Check", 0.233), ("Apply", 0.467), ("Inspect", 0.802)]);
}

fn blow_dry(s: &mut Shot, a: &Curve) {
    let u = s.u.clone();
    let ph = TAU * &u;
    let shift = (3. * &ph).sin() * a;
    s.body(
        0.034,
        0.038 * ph.cos(),
        0.027,
        7. + 9. * a,
        14. * ph.sin(),
        11. * a,
    );
    s.eyes([-0.471, 1.407, 1.286], 0.627);
    let p = s.on_joint(
        5,
        vec3(
            0.344 + 0.026 * &shift,
            -0.182 + 0.202 * a + 0.07 * &shift,
            0.109 + 0.098 * ph.cos() * a,
        ),
    );
    let r = degrees(17. * &shift, -17. * &shift, -11. + 13. * &shift);
    s.tool(
        RIGHT,
        "Hairdryer",
        vec![
            rod([0., -0.066, 0.], [0., 0.102, 0.], 0.023, CREAM),
            disk([0., 0.108, 0.], EX, 0.057, 0.134, BLUE),
            disk([-0.107, 0.108, 0.], EX, 0.033, 0.095, SKY),
            ring([0.071, 0.108, 0.], EX, 0.054, 0.009, 0.017, INK),
        ],
        p,
        r,
        grip(EY),
    );
    let hair = s.on_joint(5, vec3(-0.149, -0.052 + 0.061 * (&ph * 2.).cos(), 0.117));
    s.hand(
        LEFT,
        hair,
        grip(EY).fruit().close(0.31).on(band(&u, 0.292, 0.733)),
    );
    s.mark(&[("Raise", 0.214), ("Direct air", 0.462), ("Lift hair", 0.72)]);
}

fn perfume(s: &mut Shot, a: &Curve) {
    let u = s.u.clone();
    let sniff = hold(&u, 0.461, 0.683, 0.775, 0.997);
    let spray = pulse(&u, 0.319, 0.058);
    s.body(
        0.026,
        -0.028 * a,
        0.024,
        6. + 15. * &sniff,
        -12. * &sniff,
        4. * &sniff,
    );
    let p = mix(
        vec3(-0.15 + 0.156 * a, 1.024 + 0.164 * a, 0.294),
        s.a.at(5) + [0.013, -0.053, 0.138],
        sniff,
    );
    s.hand(LEFT, p, grip(EX).inward(DOWN).fruit().close(0.338));
    let wrist = s.a.at(9);
    let c = mix(
        [0.24, 1.021, 0.232],
        &wrist + vec3(0.189, 0.058 - 0.021 * spray, 0.016),
        hold(&u, 0.019, 0.241, 0.397, 0.593),
    );
    s.tool(
        RIGHT,
        "Perfume",
        vec![
            bead_tall([0, 0, 0], 0.045, SKY, 1.21),
            disk([0., 0.057, 0.], EY, 0.017, 0.037, GOLD),
            rod([0., 0.067, 0.], [-0.031, 0.067, 0.], 0.009, IRON),
        ],
        &c,
        degrees(0., 0., 19. * a),
        grip(EY).vessel(),
    );
    for i in 0..4 {
        let land = [0., 0.034, 0.021 * f64::from(i) - 0.019];
        s.prop(
            &format!("Mist {i}"),
            vec![bead([0, 0, 0], 0.006, MILK)],
            mix(
                &c + [-0.051, 0.051, 0.],
                &wrist + land,
                wave(&u, 0.289, 0.378),
            ),
            ID,
        );
        s.stage.show(0.29 * s.d);
        s.stage.hide(0.383 * s.d);
    }
    s.eyes(wrist, 0.762);
    s.mark(&[("Spray", 0.31), ("Smell", 0.705)]);
}
