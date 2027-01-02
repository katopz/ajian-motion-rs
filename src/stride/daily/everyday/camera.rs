use super::unknown;
use crate::stride::gift::prelude::*;
use serde_json::Value;

fn handset() -> Vec<Value> {
    vec![
        cube([0, 0, 0], [0.083, 0.159, 0.016], INK),
        cube([0., 0., -0.009], [0.072, 0.135, 0.004], SKY),
        cube([0., 0.027, -0.012], [0.058, 0.045, 0.002], MILK),
        disk([-0.023, 0.061, 0.009], EZ, 0.012, 0.006, STEEL),
    ]
}

fn camera_body() -> Vec<Value> {
    vec![
        cube([0, 0, 0], [0.194, 0.123, 0.069], INK),
        disk([0., 0., 0.064], EZ, 0.055, 0.078, IRON),
        disk([0., 0., 0.105], EZ, 0.047, 0.011, SKY),
        cube([0., 0.069, 0.002], [0.087, 0.026, 0.048], STEEL),
        disk([0.062, 0.064, 0.], EY, 0.013, 0.011, RED),
        cube([-0.016, 0., -0.036], [0.101, 0.073, 0.004], BLUE),
    ]
}

pub fn camera(action: &str, take: Take) -> Result<Stage, AjianError> {
    let mut s = Shot::stance(4.44 / take.tempo, take, 0.309, -0.182)?;
    let w = hold(&s.u, 0.032, 0.347, 0.751, 0.979);
    match action {
        "SelfPortrait" => self_portrait(&mut s, &w),
        "LowShot" => low_shot(&mut s),
        "TripodPan" => tripod_pan(&mut s),
        "InstantPrint" => instant_print(&mut s),
        "BounceLight" => bounce_light(&mut s, &w),
        "ShoulderCam" => shoulder_cam(&mut s),
        _ => return unknown(action),
    }
    s.done()
}

fn self_portrait(s: &mut Shot, w: &Curve) {
    let u = s.u.clone();
    let pose = hold(&u, 0.274, 0.503, 0.723, 0.896);
    s.body(
        0.038 - 0.031 * w,
        -0.036 * &pose,
        0.018,
        5. - 12. * w,
        -24. * w,
        12. * &pose,
    );
    let c = vec3(
        0.146 + 0.151 * w - 0.105 * &pose,
        1.03 + 0.499 * w + 0.062 * &pose,
        0.271 + 0.123 * w - 0.041 * &pose,
    );
    s.tool(
        RIGHT,
        "Phone",
        handset(),
        &c,
        degrees(19. - 31. * w, 31. * w - 11. * &pose, -19. * &pose),
        grip(EY).at([0., -0.029, 0.]).fruit(),
    );
    s.hand(
        LEFT,
        s.a.at(5) + [-0.158, -0.029, 0.112],
        flat(EY, EZ).on(hold(&u, 0.18, 0.469, 0.694, 0.954)),
    );
    s.eyes(c, 0.829);
    s.mark(&[("Frame", 0.309), ("Pose", 0.525), ("Shutter", 0.646)]);
}

fn low_shot(s: &mut Shot) {
    let u = s.u.clone();
    let crouch = hold(&u, 0.046, 0.43, 0.767, 0.974);
    s.body(
        0.029 + 0.327 * &crouch,
        0.063 * &crouch,
        0.105 * &crouch,
        11. + 26. * &crouch,
        -18. + 36. * &u,
        -7. * &crouch,
    );
    let c = vec3(
        -0.102 + 0.278 * &u,
        1.045 - 0.524 * &crouch,
        0.342 - 0.004 * &crouch,
    );
    let r = degrees(-18. * crouch, 27. * &u - 11., 4. * (TAU * &u).cos());
    s.two(
        "Camera",
        camera_body(),
        &c,
        r,
        [[-0.081, 0., 0.], [0.081, 0., 0.]],
        grip(EY),
    );
    s.eyes(c, 0.827);
    s.mark(&[("Duck", 0.288), ("Focus", 0.57), ("Expose", 0.673)]);
}

fn tripod_pan(s: &mut Shot) {
    let p = TAU * &s.u;
    let pan = s.curve(&[
        (0., -26.),
        (0.144, -26.),
        (0.606, 31.),
        (0.717, 32.),
        (1., 9.),
    ]);
    let r = degrees(-11. * p.sin(), &pan, 0.);
    s.body(
        0.039,
        0.047 * p.sin(),
        0.027,
        13. - 5. * p.sin(),
        -0.24 * pan,
        2. * p.cos(),
    );
    let pivot = [0., 1.19, 0.494];
    for j in 0..3 {
        let ang = f64::from(j) * TAU / 3.;
        let foot = [0.338 * ang.cos(), 0., 0.509 + 0.327 * ang.sin()];
        s.scenery([rod(pivot, foot, 0.018, IRON)]);
    }
    s.scenery([disk(pivot, EY, 0.074, 0.043, BARK)]);
    s.prop(
        "Tripod head",
        vec![
            rod([0.083, 0.032, 0.], [0.138, -0.087, -0.283], 0.019, INK),
            cube([0., 0.043, 0.], [0.231, 0.028, 0.105], STEEL),
        ],
        pivot,
        &r,
    );
    let camera = s.prop("Camera", camera_body(), pivot + &r * [0., 0.119, 0.], &r);
    s.hand(
        RIGHT,
        pivot + &r * [0.131, -0.075, -0.249],
        grip(camera.direction(EZ)).inward(DOWN).power(),
    );
    s.eyes(pivot + &r * [0., 0.164, 1.55], 0.826);
    s.mark(&[("Pan", 0.279), ("Follow", 0.586), ("Center", 0.916)]);
}

fn instant_print(s: &mut Shot) {
    let u = s.u.clone();
    let p = TAU * &u;
    let lift = wave(&u, 0.409, 0.741);
    let pull = wave(&u, 0.136, 0.412);
    s.body(
        0.02,
        -0.053 + 0.091 * &lift,
        0.018,
        13. - 12. * &lift,
        -19. + 39. * &lift,
        1. + 5. * &lift,
    );
    let c = vec3(
        -0.097 - 0.077 * &lift,
        1.124 - 0.169 * &lift,
        0.312 - 0.074 * &lift,
    );
    let mut parts = camera_body();
    parts.push(cube([0.096, 0., 0.], [0.004, 0.097, 0.016], STEEL));
    s.tool(
        LEFT,
        "Instant camera",
        parts,
        &c,
        ID,
        grip(EY).at([-0.077, -0.018, 0.]),
    );
    let wag = (&p * 3.).sin();
    let pos = mix(
        c + vec3(0.059 + 0.138 * pull, 0., 0.),
        vec3(
            0.19 + 0.051 * (&p * 3.).cos(),
            1.352 + 0.029 * (&p * 4.).sin(),
            0.311,
        ),
        &lift,
    );
    let r = degrees(13. * &lift, -21. * &lift, 13. * wag * &lift);
    s.tool(
        RIGHT,
        "Print",
        vec![
            cube([0, 0, 0], [0.125, 0.093, 0.006], MILK),
            cube([0., 0.004, -0.004], [0.107, 0.071, 0.003], SKY),
        ],
        &pos,
        r,
        grip(EY).at([0.051, 0., 0.]).fruit(),
    );
    s.eyes(pos, 0.89);
    s.mark(&[("Withdraw", 0.294), ("Inspect", 0.673), ("Wave dry", 0.864)]);
}

fn bounce_light(s: &mut Shot, w: &Curve) {
    let shift = s.curve(&[
        (0., -0.031),
        (0.319, -0.129),
        (0.706, 0.147),
        (0.894, 0.066),
        (1., 0.032),
    ]);
    s.body(
        0.063 - 0.052 * w,
        0.28 * &shift,
        0.029,
        12. - 19. * w,
        72. * &shift,
        -34. * &shift,
    );
    let c = vec3(&shift, 0.935 + 0.587 * w, 0.321 - 0.059 * w);
    let r = degrees(34. - 48. * w, 94. * &shift, 9. + 57. * &shift);
    s.two(
        "Reflector",
        vec![
            disk([0, 0, 0], EZ, 0.307, 0.015, MILK),
            ring([0, 0, 0], EZ, 0.321, 0.019, 0.024, INK),
        ],
        c,
        r,
        [[-0.262, -0.091, 0.], [0.262, -0.091, 0.]],
        grip(EY),
    );
    s.eyes(vec3(-0.743 + 2. * shift, 1.68, 1.83), 0.794);
    s.mark(&[("Raise", 0.212), ("Angle", 0.509), ("Bounce", 0.717)]);
}

fn shoulder_cam(s: &mut Shot) {
    let u = s.u.clone();
    let p = TAU * &u;
    let zoom = hold(&u, 0.184, 0.416, 0.667, 0.924);
    let pan = 21. * p.cos() - 19.;
    s.body(
        0.023 + 0.035 * &zoom,
        0.019,
        0.,
        4. + 8. * &zoom,
        0.71 * &pan,
        -8. + 3. * &zoom,
    );
    s.eyes(vec3(-0.466 + 0.582 * p.cos(), 1.506, 0.93), 0.804);
    let c = s.a.at(33) + [0.061, 0.106, 0.137];
    let r = degrees(7. * &zoom, pan, 0.);
    let camera = s.prop(
        "Shoulder camera",
        vec![
            cube([0, 0, 0], [0.127, 0.129, 0.311], INK),
            cube([0., 0.081, -0.052], [0.064, 0.047, 0.129], STEEL),
            rod([0.06, 0., 0.051], [0.098, -0.157, 0.041], 0.026, JADE),
            disk([0., 0., 0.203], EZ, 0.061, 0.124, IRON),
            disk([0., 0., 0.268], EZ, 0.053, 0.014, SKY),
        ],
        c,
        &r,
    );
    s.hand(RIGHT, camera.point([0.087, -0.103, 0.049]), grip(EY));
    let sleeve = camera.point(vec3(0., 0., 0.174 + 0.056 * zoom));
    s.prop(
        "Focus ring",
        vec![ring([0, 0, 0], EZ, 0.07, 0.012, 0.038, GOLD)],
        &sleeve,
        &r,
    );
    s.hand(
        LEFT,
        sleeve + r * [-0.053, -0.034, 0.],
        grip(EZ).inward(EY).power(),
    );
    s.mark(&[("Focus", 0.29), ("Track", 0.574), ("Reset", 0.872)]);
}
