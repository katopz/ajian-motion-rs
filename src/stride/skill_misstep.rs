//! A disturbance changes support and free limb motion on the live stride clock.
use super::{
    action::*, field, kernels::combine, pose, reach::wrist_cap, signal::interp, skills::Response,
    state::Col, vectors::*, weights::group,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
    rng::Generator,
};
use serde_json::{json, Value};
pub(super) struct Trip {
    pub t: Col,
    pub q: Stride,
    pub peak: f64,
    pub end: f64,
    pub u: Col,
    drive: f64,
    field: Vec<Col>,
    base: f64,
    force: f64,
    drift: f64,
    right: bool,
    hz: f64,
    seed: u64,
    life: f64,
}
fn bell(x: f64, width: f64) -> f64 {
    (-(x / width).powi(2)).exp()
}
pub(super) fn setup_trip(cfg: &Value) -> Result<Trip, AjianError> {
    let get = |k, d| field(cfg, k, d);
    let speed = get("speed", 1.58);
    let force = get("force", 0.84);
    let hz = get("hz", 60.);
    let seed = cfg["seed"].as_u64().unwrap_or(44);
    let life = get("life", 0.91);
    let tempo = get("tempo", 1.);
    let right = cfg["right"].as_bool().unwrap_or(false);
    let sign = if right { -1. } else { 1. };
    let drift = get("drift", 0.103) * sign;
    let m = group("misstep");
    let v = ((speed - 2.) / 2.).clamp(-0.54, 1.29);
    let d = 2. * force - 1.;
    let features = [1., d, v, d * v];
    let terms = combine(&features, m.vec("features"));
    let drive = ease(speed, 1.48, 3.15);
    let peak = terms[5].clamp(0.493, 0.862) / tempo;
    let end = peak + (terms[6] - terms[5]).clamp(0.91, 1.471) / tempo;
    let t: Col = (-(hz * get("before", 1.184)).round_ties_even() as i64
        ..=(hz * (end + get("after", 1.37))).round_ties_even() as i64)
        .map(|i| i as f64 / hz)
        .collect();
    let u: Col = t
        .iter()
        .map(|&x| interp(x, &[0., peak, end], &[0., 0.318, 1.]))
        .collect();
    let mut rng = Generator::from_seed(seed + 13273);
    let style: [f64; 4] = std::array::from_fn(|_| rng.standard_normal().tanh() * 0.368 * life);
    let mut w = combine(&features, m.vec("B"));
    for (x, y) in w.iter_mut().zip(combine(&style, m.vec("modes"))) {
        *x += y;
    }
    let n = m.arr("B").shape[1];
    let field = u
        .iter()
        .map(|x| {
            combine(
                &(0..n)
                    .map(|k| (x * std::f64::consts::PI * k as f64).cos())
                    .collect::<Col>(),
                &w,
            )
        })
        .collect();
    let turn = (drift.atan2(speed * 0.725) / RAD).clamp(-21., 21.);
    let deflection = [
        [-0.067, 0.],
        [0.82 * peak, turn],
        [1.34 * peak, 0.91 * turn],
        [0.862 * end, 0.],
        [end + 0.531, get("turn", 0.) * sign],
    ];
    let loss = (0.082 + 0.092 * force + 0.054 * drift.abs()) * (0.94 - 0.242 * drive);
    let rate = get("after_speed", 0.);
    let rates = [
        [-0.229, speed],
        [0.189, speed * (1. - loss)],
        [peak + 0.039, speed * (1. + 0.137 * force)],
        [end - 0.371, speed * (1. + 0.086 * force)],
        [end + 0.204, if rate == 0. { speed } else { rate }],
    ];
    let beat = interp(
        speed,
        &[1., 1.41, 2.25, 3.23, 4.4],
        &[0.573, 0.523, 0.397, 0.348, 0.316],
    );
    let a = (0.058 + 0.162 * force) * (0.767 + 0.38 * drive);
    let pulse = [
        (-0.213, 0.),
        (0.251, 0.287),
        (0.677, 1.12),
        (1.126, 0.743),
        (1.717, -0.355),
        (2.771, 0.168),
        (3.412, 0.),
    ]
    .map(|(x, y)| [beat * x, 1. + y * a]);
    let q = stride_at(
        &t,
        0.59 + 0.035 * drive,
        speed,
        hz,
        seed,
        &deflection,
        &rates,
        get("arm", 1.),
        life,
        &pulse,
    )?;
    Ok(Trip {
        t,
        q,
        peak,
        end,
        u,
        drive,
        field,
        base: terms[0],
        force,
        drift,
        right,
        hz,
        seed,
        life,
    })
}
fn joint(r: &World, j: usize) -> Vec<Mat3> {
    r.iter().map(|row| row[j]).collect()
}
fn assign(r: &mut World, j: usize, values: &[Mat3]) {
    for (row, v) in r.iter_mut().zip(values) {
        row[j] = *v;
    }
}
pub(super) fn render(a: &mut Trip) -> Result<Vec<Vec<f64>>, AjianError> {
    let q = &a.q;
    let mut r = q.r.clone();
    let mut root = q.root.clone();
    let col = |f: &dyn Fn(usize) -> f64| (0..a.t.len()).map(f).collect::<Col>();
    let enter = col(&|i| smoother(a.t[i], -0.067, 0.217));
    let load = col(&|i| a.force * enter[i] * (1. - smoother(a.u[i], 0.591, 0.976)));
    let launch = col(&|i| bell(a.u[i] - 0.286, 0.181));
    let along = col(&|i| {
        limit(a.field[i][0] - a.base, -0.102, 0.688, 0.015)
            * (0.563 + 0.485 * a.force)
            * enter[i]
            * (1. - smoother(a.u[i], 0.591, 0.976))
            + 0.067 * load[i] * launch[i]
    });
    let side = col(&|i| {
        load[i]
            * (0.646 * a.field[i][1] + 0.974 * a.drift * launch[i] + 0.028 * (a.u[i] * 16.).sin())
    });
    let torsion = col(&|i| load[i] * (0.537 * a.field[i][4] - 0.201 * a.drift));
    for (i, x) in root.iter_mut().enumerate() {
        x[1] -= load[i] * (0.037 + 0.034 * launch[i])
            + limit(-a.field[i][8], 0., 0.045, 0.009) * load[i] * 0.738;
        x[0] += 0.047 * side[i] * q.h[i].cos();
        x[2] -= 0.047 * side[i] * q.h[i].sin();
    }
    for (j, gain, shift, roll, lean, turn) in [
        (1, 0.502, -0.032, 0., 0.633, 0.214),
        (2, 1.223, 0., 0., 1.062, 0.426),
        (3, 1.006, 0.034, 1., 1., 1.),
        (4, 0.516, 0.053, 0.22, 0.652, 0.66),
        (5, 0.345, 0.081, 0.13, 0.51, 0.),
        (6, 1.056, 0.045, 1., 1., 1.),
        (32, 0.966, 0.041, 1., 1., 1.),
    ] {
        let pitch = col(&|i| {
            along[i] * gain
                + if j == 4 || j == 5 {
                    load[i] * (0.124 * launch[i] + a.field[i][7] * 0.311)
                } else {
                    0.
                }
        });
        let spin = col(&|i| {
            if j == 5 {
                0.525 * a.field[i][6] * load[i]
            } else {
                turn * torsion[i]
            }
        });
        let bank = col(&|i| 0.594 * a.field[i][5] * load[i] * roll - side[i] * lean);
        let raw: Vec<_> =
            a.t.iter()
                .enumerate()
                .map(|(i, t)| {
                    let delay = |x: &Col| interp(t - shift, &a.t, x);
                    let local = mul_mat(
                        &ry(q.h[i] + delay(&spin)),
                        &xyz(delay(&pitch), 0., delay(&bank)),
                    );
                    mul_mat(&mul_mat(&local, &ry(-q.h[i])), &q.r[i][j])
                })
                .collect();
        assign(&mut r, j, &soften(&raw, a.hz * 0.019));
    }
    let feet = [0, 1].map(|k| {
        let s = if k == 0 { -1. } else { 1. };
        let f = &q.feet[k];
        let ank = q
            .p
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let off =
                    load[i] * (1. - ease(f.lock[i], 0.16, 0.966)) * ease(f.lift[i], 0.002, 0.044);
                let lift = bell(a.u[i] - if s > 0. { 0.29 } else { 0.388 }, 0.176);
                let delta = [
                    s * (0.021 + 0.051 * launch[i] + 0.047 * a.drift.abs()),
                    0.018 * launch[i] + 0.057 * lift,
                    -0.057 * lift,
                ];
                add(p[71 + k * 14], mv(&ry(q.h[i]), scale(delta, off)))
            })
            .collect();
        Anchor {
            ank,
            p: f.p.clone(),
            toe: f.toe.clone(),
            yaw: f.yaw.clone(),
            pole: col(&|i| f.pole[i] + 0.062 * s * load[i]),
            custom_pole: None,
        }
    });
    legs_from_anchors(&mut root, &mut r, &feet, a.hz, 0.144, 0.066, Some(&q.h));
    let w = col(&|i| smoother(a.t[i], -0.264, -0.043) * (1. - smoother(a.u[i], 0.882, 1.)));
    for (i, p) in root.iter_mut().enumerate() {
        *p = mix3(q.root[i], *p, w[i]);
    }
    for j in [69, 70, 71, 72, 83, 84, 85, 86] {
        let z = combine_rot(&joint(&q.r, j), &joint(&r, j), &w);
        assign(&mut r, j, &z);
    }
    arms(a, &mut r, &load);
    let rows = from_world(&root, &r);
    Ok(if a.right { mirror(&rows) } else { rows })
}
fn arms(a: &Trip, r: &mut World, load: &[f64]) {
    let q = &a.q;
    for (s, start, j) in [(-1., 10, 7), (1., 16, 33)] {
        let wrist = j + 2;
        let n = r.len();
        let mut upper = Vec::with_capacity(n);
        let mut lower = Vec::with_capacity(n);
        let mut moves = Col::with_capacity(n);
        let mut weights = Col::with_capacity(n);
        let role =
            s * (3.15 * a.drift + 0.774 * (a.seed as f64 * 1.803).sin() * a.life + 0.211).tanh();
        for (i, m) in a.field.iter().enumerate() {
            let slip = a.u[i] - 0.031 * s;
            let peak = bell(slip - 0.272, 0.21);
            let left = bell(slip - 0.166, 0.13);
            let right = bell(slip - 0.426, 0.152);
            let ahead = -s * (PI2 * (q.phase[i] + 0.038)).cos();
            let extend = bell(slip - 0.243, 0.178);
            let catch = bell(slip - 0.36, 0.196);
            let movement = (0.237 * s * (right - left)
                + 0.353 * ahead * peak
                + 0.184 * a.drift * s / 0.316 * catch)
                * a.force;
            moves.push(movement);
            let raise = 0.314 * extend + 0.176 * peak * ahead - 0.285 * role * catch;
            let aim = |k: usize, extra: Vec3, weight: f64| {
                let prior = unit(mv(
                    &mul_mat(&tr(&ry(q.h[i])), &q.r[i][j + k]),
                    bone(j + k + 1),
                ));
                let goal = unit(std::array::from_fn(|d| m[start + k * 3 + d] + extra[d]));
                unit(mix3(prior, goal, weight))
            };
            let free = 0.389 + 0.48 * a.force;
            upper.push(aim(
                0,
                [
                    s * (0.194 + 0.155 * role) * peak,
                    0.145 * peak + if s < 0. { 0.244 * left } else { 0. } - 0.174 * role * catch,
                    movement * 0.77 + 0.137 * left - 0.12 * catch - 0.152 * role * peak,
                ],
                (0.27 * peak + free).clamp(0., 0.859),
            ));
            lower.push(aim(
                1,
                [
                    (0.167 + 0.149 * role) * s * peak,
                    0.685 * raise - 0.069 * peak,
                    0.362 * left + 0.866 * movement - 0.096 * catch - 0.149 * role * peak,
                ],
                (0.18 * peak + free).clamp(0., 0.831),
            ));
            weights.push(
                limit(0.57 + 0.414 * a.force, 0.2, 1., 0.021)
                    * smoother(a.t[i], -0.014 + 0.035 * s, 0.282 + 0.035 * s)
                    * (1. - smoother(a.u[i], 0.462, 0.876)),
            );
        }
        let normalize = |v: &[Vec3], k| {
            smooth3(v, k * a.hz)
                .into_iter()
                .map(unit)
                .collect::<Vec<_>>()
        };
        arm_vectors(
            r,
            s,
            &q.h,
            &normalize(&upper, 0.049),
            &normalize(&lower, 0.053),
            &[0.],
            &[0.],
            &[0.224],
            &[0.],
            &[0.],
        );
        for (k, d) in [(j, 0.), (j + 1, 0.038)] {
            let blend: Col = a.t.iter().map(|t| interp(t - d, &a.t, &weights)).collect();
            let z = combine_rot(&joint(&q.r, k), &joint(r, k), &blend);
            assign(r, k, &soften(&z, a.hz * 0.037));
        }
        let target: Vec<_> = r
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let fore = &row[j + 1];
                let down = unit(mv(fore, bone(wrist)));
                let phase = mul_mat(&tr(&q.r[i][j + 1]), &q.r[i][wrist]);
                let swing = expv(scale(mv(fore, EY), 0.144 * moves[i] * s));
                wrist_cap(
                    s,
                    down,
                    mul_mat(&swing, &mul_mat(fore, &phase)),
                    0.533,
                    0.583,
                    0.309,
                )
            })
            .collect();
        let blend: Col =
            a.t.iter()
                .zip(&a.u)
                .map(|(&t, &u)| smoother(t, -0.194, 0.027) * (1. - smoother(u, 0.812, 1.)))
                .collect();
        assign(r, wrist, &combine_rot(&joint(&q.r, wrist), &target, &blend));
        let grip: Col = load
            .iter()
            .map(|x| limit(0.291 + 0.371 * a.drive - x * 0.443, 0.083, 0.804, 0.015))
            .collect();
        pose::fingers(r, wrist, s, &grip);
        let mut locals = vec![];
        for k in wrist + 1..wrist + 16 {
            let par = body().par[k] as usize;
            let local = |rows: &World| {
                rows.iter()
                    .map(|row| mul_mat(&tr(&row[par]), &row[k]))
                    .collect::<Vec<_>>()
            };
            locals.push((k, par, combine_rot(&local(&q.r), &local(r), &weights)));
        }
        for (k, par, rot) in locals {
            for (row, x) in r.iter_mut().zip(rot) {
                row[k] = mul_mat(&row[par], &x);
            }
        }
    }
}
pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let mut trip = setup_trip(cfg)?;
    Ok(Response {
        rows: render(&mut trip)?,
        events: json!([]),
        props: json!({}),
    })
}
