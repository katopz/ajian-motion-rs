//! Standing takeoff and two-foot landing on a common flight clock.
use super::{basis, hermite, ledges, props, timebase, Jump};
use crate::stride::{
    action::{arm_vectors, combine_rot, fk, from_world, knot, legs_from_anchors, spine, Anchor},
    pose::ray,
    signal::interp,
    skill_low::rocker,
    skill_station::standing,
    skills::Response,
    state::Col,
    vectors::*,
};
use crate::{format::AjianError, linalg::mv, rng::Generator};
use serde_json::json;
use std::f64::consts::PI;

pub(super) fn spring(p: &Jump) -> Result<Response, AjianError> {
    let (t, d, i, _) = timebase(p, 2. * (2. * p.height / 9.81).sqrt());
    let hz = p.hz;
    let n = t.len();
    let duration = (n - 1) as f64 / hz;
    let (base, _) = standing(
        &json!({"seconds":duration,"hz":hz as u64,"stance":p.stance,"stagger":p.stagger,"seed":p.seed,"life":p.life,"support":-0.021,"transfer":[[0.,-0.023],[t[n-1]*0.25+0.09,-0.004],[duration-0.46,0.014],[duration,0.012]]}),
    )?;
    let (pos, old) = fk(&base.rows());
    let ext = p.advance;
    let v = ext / d;
    let gain = ((p.height - 0.075) / 0.265).clamp(0., 1.);
    let urge = (p.energy * (0.77 + 0.462 * gain)).clamp(0.596, 1.455);
    let crouch = 0.159 + 0.108 * gain + 0.026 * v.abs();
    let catch = 0.134 + 0.077 * gain + 0.012 * v.abs();
    let prep = -0.174 - 0.027 * gain;
    let touch = d + 0.132 + 0.038 * gain;
    let asym = p.life * (0.012 * Generator::from_seed(p.seed).standard_normal());
    let col = |f: &dyn Fn(usize) -> f64| -> Col { (0..n).map(f).collect() };
    let u = col(&|k| interp(t[k], &[-0.46, 0., d, d + 0.49], &[-1., 0., 1., 2.]));
    let pat = basis("spring", &u, v.abs(), 0., p.height);
    let weight = col(&|k| {
        smoother(t[k], -0.693, -0.241) * (1. - smoother(t[k], touch + 0.174, touch + 0.65))
    });
    let raw = col(&|k| {
        limit(
            (pat["r_knee"][k] + pat["l_knee"][k]) * 0.5 * 0.313,
            0.,
            0.522,
            0.015,
        )
    });
    let neutral = smooth(&raw, 0.156 * hz);
    let kn = |pairs: &[(f64, f64)]| knot(&t, pairs, 0.024 * hz);
    let lean = kn(&[
        (-0.65, 0.02),
        (prep - 0.039, 0.526 * urge),
        (0., 0.067),
        (0.36 * d, -0.047),
        (0.841 * d, 0.037),
        (touch + 0.014, 0.408 * urge),
        (touch + 0.332, 0.041),
        (touch + 0.519, -0.008),
        (touch + 0.806, 0.022),
    ]);
    let look = kn(&[
        (-0.65, 0.04),
        (prep - 0.097, 0.143),
        (-0.045, -0.098),
        (0.32 * d, -0.171),
        (0.85 * d, 0.09),
        (touch, 0.208),
        (touch + 0.41, 0.021),
    ]);
    let sw = col(&|k| asym + 0.009 * (t[k] * 4.3 + 0.17).sin());
    let mut r: World = (0..n)
        .map(|k| {
            let pitch = lean[k] + 0.127 * (raw[k] - neutral[k]) * weight[k] + 0.047 + 0.047 * v;
            let s = sw[k];
            spine(
                0.,
                pitch,
                pitch * 0.511 - 0.054,
                0.46 * s,
                -1.64 * s,
                pat["hip_roll"][k] * 0.347,
                s,
                s * 0.75,
                look[k],
                0.,
                s * 1.08,
                0.,
            )
        })
        .collect();
    for side in [-1., 1.] {
        let g = col(&|k| {
            t[k] + side
                * (0.013
                    + 0.018 * asym
                    + 0.011 * sw[k]
                    + 0.0085 * p.life * ease(t[k], 0.51 * d, touch + 0.13))
        });
        let ctrl = |pairs: &[(f64, f64)]| knot(&g, pairs, 0.029 * hz);
        let (up, bend) = if p.style == "brush" {
            (
                ctrl(&[
                    (-0.63, -0.06),
                    (prep - 0.126, 1.16),
                    (prep + 0.019, 1.07),
                    (-0.028, -0.22),
                    (0.296 * d, -0.55),
                    (0.72 * d, -0.38),
                    (touch, 0.53),
                    (touch + 0.337, -0.17),
                    (touch + 0.606, -0.045),
                ]),
                ctrl(&[
                    (-0.62, 0.37),
                    (prep - 0.094, 0.46),
                    (0., 0.186),
                    (0.69 * d, 0.165),
                    (touch, 0.485),
                    (touch + 0.46, 0.337),
                ]),
            )
        } else {
            (
                ctrl(&[
                    (-0.68, -0.08),
                    (-0.477, 0.095),
                    (prep - 0.033, -0.838 * urge),
                    (-0.104, -0.338),
                    (0., 0.616 + 0.41 * gain),
                    (d * 0.35, 1.338 + 0.499 * gain),
                    (d * 0.79, 1.051 + 0.262 * gain),
                    (touch + 0.054, -0.602 * urge),
                    (touch + 0.281, 0.086),
                    (touch + 0.477, -0.15),
                    (touch + 0.681, -0.071),
                ]),
                ctrl(&[
                    (-0.55, 0.403),
                    (prep - 0.063, 0.318),
                    (-0.074, 0.651),
                    (0.11 * d, 0.671),
                    (0.49 * d, 0.347),
                    (d, 0.41),
                    (touch, 0.568),
                    (touch + 0.358, 0.34),
                ]),
            )
        };
        let up = col(&|k| {
            up[k] * p.arm
                + 0.041
                    * p.life
                    * side
                    * (6.8 * t[k] + 0.16).sin()
                    * (0.45 + 0.55 * ease(t[k], d - 0.09, touch + 0.25))
        });
        let width = ctrl(&[
            (-0.64, 0.198),
            (prep, 0.285),
            (0.20 * d, 0.218),
            (0.51 * d, 0.302),
            (d, 0.325),
            (touch, 0.315),
            (touch + 0.424, 0.189),
        ]);
        let (upper, lower): (Vec<_>, Vec<_>) = (0..n)
            .map(|k| {
                let w = width[k] + 0.023 * (-((up[k] + 0.16) / 0.56).powi(2)).exp();
                let fore = up[k] + bend[k] + 0.084 * (g[k] * 8.4 - 0.29).sin() * p.life;
                (
                    ray(up[k], side * w),
                    ray(fore, side * (w * 0.566 + 0.011 * side)),
                )
            })
            .unzip();
        let rise = col(&|k| ease(up[k], 0.44, 1.856));
        arm_vectors(
            &mut r,
            side,
            &[0.],
            &upper,
            &lower,
            &col(&|k| -0.022 + 0.088 * (0.24 + t[k] * 6.9).sin()),
            &col(&|k| 0.015 + 0.135 * rise[k]),
            &col(&|k| 0.282 + 0.083 * (t[k] * 7.7).cos()),
            &col(&|k| 0.19 * up[k].sin()),
            &col(&|k| 0.196 * rise[k]),
        );
    }
    for j in 1..87 {
        let a: Vec<_> = old.iter().map(|row| row[j]).collect();
        let b: Vec<_> = r.iter().map(|row| row[j]).collect();
        for (row, m) in r.iter_mut().zip(combine_rot(&a, &b, &weight)) {
            row[j] = m;
        }
    }
    for (row, rest) in r.iter_mut().zip(&old) {
        row[0] = rest[0];
    }

    // Match vertical velocity across takeoff and impact.
    let crouch = 0.52 * crouch + 0.48 * (0.898 - interp(prep, &t, &pat["height"])) + 0.018 * gain;
    let y0 = 0.932 + 0.012 * gain;
    let y1 = 0.914 + 0.006 * gain;
    let vy = 0.5 * 9.81 * d + (y1 - y0) / d;
    let y = hermite(
        &t,
        &[
            -0.66,
            -0.496,
            prep,
            0.,
            d,
            touch,
            touch + 0.337,
            touch + 0.54,
            touch + 0.77,
        ],
        &[
            0.898,
            0.912,
            0.896 - crouch,
            y0,
            y1,
            0.896 - catch,
            0.902,
            0.891,
            0.90,
        ],
        &[0., 0., 0., vy, vy - 9.81 * d, 0., 0., 0., 0.],
    );
    let z = hermite(
        &t,
        &[
            -0.637,
            -0.411,
            prep - 0.016,
            0.,
            d,
            touch,
            touch + 0.36,
            touch + 0.678,
        ],
        &[
            0.,
            -0.01,
            -0.118 * urge + 0.028 * v,
            0.020,
            ext + 0.020,
            ext + 0.047 * v - 0.082 * urge,
            ext + 0.013,
            ext,
        ],
        &[0., -0.143, 0., v, v, 0., 0., 0.],
    );
    let f = col(&|k| t[k] / d);
    let mut root: Vec<_> = (0..n)
        .map(|k| {
            let h = y[k]
                - (0.014 * (-((t[k] + 0.46) / 0.204).powi(2)).exp()
                    + 0.015 * (-((t[k] - touch - 0.356) / 0.142).powi(2)).exp());
            [
                mix(
                    pos[k][1][0],
                    pat["sway"][k] * 0.37 + 0.0021 * (t[k] * 7.1).sin() + asym * 0.27,
                    weight[k],
                ),
                mix(pos[k][1][1], h, weight[k]),
                mix(pos[k][1][2] + ext * ease(f[k], 0., 1.), z[k], weight[k]),
            ]
        })
        .collect();
    let travel = smooth(
        &col(&|k| {
            let a = f[k].clamp(0., 1.);
            ext * (smoother(a, 0., 1.) * 0.411 + a * 0.589)
        }),
        hz * 0.018,
    );
    let toeoff = kn(&[
        (-0.19, 0.),
        (-0.082, 0.105),
        (0., 0.568),
        (0.194 * d, 0.604),
        (0.742 * d, 0.49),
        (d, 0.371),
        (d + 0.082, 0.033),
        (touch + 0.086, 0.),
    ]);
    let bend = kn(&[
        (-0.26, 0.01),
        (-0.08, 0.),
        (0., 0.185),
        (d * 0.184, 1.),
        (d * 0.742, 0.97),
        (d, 0.286),
        (touch, 0.034),
        (touch + 0.11, 1.),
    ]);
    let feet = [(-1., 71, "l_"), (1., 85, "r_")].map(|(s, j, prefix)| {
        let pivot = old[i][j];
        let yaw = pivot[0][2].atan2(pivot[2][2]);
        let foot = &pat[format!("{prefix}footp").as_str()];
        let knee = &pat[format!("{prefix}knee").as_str()];
        let alpha = &pat[format!("{prefix}alpha").as_str()];
        let angle = col(&|k| {
            mix(
                toeoff[k],
                limit(foot[k], 0.116, 0.777, 0.015),
                0.395 * ease(f[k], -0.115, 0.148) * (1. - ease(f[k], 0.741, 1.115)),
            )
        });
        let toe = col(&|k| angle[k] * bend[k]);
        let swing = smooth(
            &col(&|k| {
                let a = limit(knee[k], 0.129, 0.655, 0.015);
                a + 0.052 * (PI * f[k].clamp(0., 1.)).sin() * ease(a, 0.04, 0.42)
                    + 0.054
                    + 0.04 * urge
            }),
            hz * 0.057,
        );
        let dl = length(bone(j - 1));
        let dr = length(bone(j));
        let mut contact = Vec::with_capacity(n);
        let mut gap = Vec::with_capacity(n);
        for k in 0..n {
            let a = f[k].clamp(0., 1.);
            let (sole, rot) = rocker(angle[k], toe[k]);
            let mut c = pos[i][j];
            c[2] += travel[k];
            c = add(c, mv(&ry(yaw), [0., 0., rot]));
            c[1] = sole;
            let along = alpha[k] - 0.056 + (PI * a).sin() * (-0.119 * urge + 0.059 * s);
            let release = smoother(a, 0., 0.366) * (1. - smoother(a, 0.65, 1.));
            c[2] += along.sin() * leg() * release * 0.615;
            c[0] += release * (0.014 * s + 0.35 * asym);
            let hip = add(root[k], mv(&r[k][1], bone(j - 2)));
            let dd = length([c[0] - hip[0], 0., c[2] - hip[2]]).powi(2);
            let desired = dl * dl + dr * dr + 2. * dl * dr * swing[k].cos();
            gap.push(hip[1] - (desired - dd).max(0.004).sqrt() - sole);
            contact.push(c);
        }
        let lift = smooth(&col(&|k| 0.0033 * softplus(gap[k] / 0.0033)), hz * 0.029);
        let residual = smooth(
            &col(&|k| 0.005 * softplus(((gap[k] - lift[k]) - 0.009) / 0.005)),
            hz * 0.018,
        );
        for (k, c) in contact.iter_mut().enumerate() {
            c[1] += (lift[k] + residual[k])
                * (smoother(t[k], -0.069, -0.016) * (1. - smoother(t[k], d + 0.013, d + 0.077)));
            let mut target = pos[k][j];
            target[2] += ext * ease(f[k], 0., 1.);
            *c = mix3(target, *c, weight[k]);
        }
        Anchor {
            ank: contact,
            p: angle,
            toe,
            yaw: vec![yaw; n],
            pole: col(&|k| {
                s * (0.131 + 0.063 * ease(raw[k], 0.064, 0.43))
                    + 0.017 * (t[k] * 4.6 + 0.15 * s).sin()
            }),
            custom_pole: None,
        }
    });
    legs_from_anchors(&mut root, &mut r, &feet, hz, 0.151, 0.045, None);
    Ok(Response {
        rows: from_world(&root, &r),
        events: json!([]),
        props: props(ledges(&[], &[0.], -2.5, 2.65, 3.84, true)),
    })
}
