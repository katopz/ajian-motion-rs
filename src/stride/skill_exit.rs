//! Blend a lateral stride into forward travel over a shared support foot.
use super::{
    balance, field,
    signal::{interp, Ends, Spline},
    skills::normalize,
    vectors::*,
};
use crate::{
    format::AjianError,
    linalg::{dot3, mul_mat, mv, Mat3, Vec3},
    rig,
};
use serde_json::{json, Value};

fn sample(
    mut rows: Vec<Vec<f64>>,
    grid: &[f64],
    t: &[f64],
    offset: f64,
    shift: Vec3,
) -> Result<rig::Frames, AjianError> {
    normalize(&mut rows)?;
    let spline = Spline::new(
        grid,
        &rows.into_iter().flatten().collect::<Vec<_>>(),
        Ends::NotAKnot,
    );
    let mut sampled: Vec<_> = t
        .iter()
        .map(|&x| spline.eval((x + offset).clamp(grid[0], grid[grid.len() - 1])))
        .collect();
    normalize(&mut sampled)?;
    let mut roots = Vec::with_capacity(t.len());
    let mut q = Vec::with_capacity(51 * t.len());
    for row in sampled {
        roots.push(add([row[0], row[1], row[2]], shift));
        q.extend_from_slice(row[3..].as_chunks::<4>().0);
    }
    Ok(rig::unpack(body(), &roots, &q))
}

#[derive(Clone, Copy)]
struct Leg {
    target: Vec3,
    pole: Vec3,
    bend: f64,
}
fn reference(p: &[Vec3; 87], j: usize) -> Leg {
    let upper = sub(p[j + 1], p[j]);
    let axis = unit(sub(p[j + 2], p[j]));
    Leg {
        target: p[j + 2],
        pole: unit(sub(unit(upper), scale(axis, dot3(unit(upper), axis)))),
        bend: angle(upper, sub(p[j + 2], p[j + 1])),
    }
}

fn replace(r: &mut [Mat3; 87], j: usize, start: Vec3, axis: Vec3, pole: Vec3, span: f64) {
    let thigh = bone(j + 1);
    let shin = bone(j + 2);
    let (a, b) = (length(thigh), length(shin));
    let u = span.clamp((a - b).abs() + 0.00005, a + b - 0.00005);
    let m = (a * a - b * b + u * u) / (2. * u);
    let perp = unit(sub(pole, scale(axis, dot3(pole, axis))));
    let knee = add(
        add(start, scale(axis, m)),
        scale(perp, (a * a - m * m).max(0.).sqrt()),
    );
    let end = add(start, scale(axis, u));
    for (k, rest, dir) in [(j, thigh, sub(knee, start)), (j + 1, shin, sub(end, knee))] {
        r[k] = mul_mat(&align(mv(&r[k], rest), dir), &r[k]);
    }
}

const WIDTH: Vec3 = [0.011, 0.023, 0.011];
const KNEE: f64 = 0.185;
const D: usize = 7;
fn shift(x: &[f64]) -> Vec3 {
    std::array::from_fn(|k| x[k] * WIDTH[k])
}
fn span(j: usize, knee: f64) -> (f64, f64) {
    let (a, b) = (length(bone(j + 1)), length(bone(j + 2)));
    let d = (a * a + b * b + 2. * a * b * knee.cos()).sqrt();
    (d, KNEE * a * b * knee.sin() / d)
}

/// Seven variables per frame: three pelvic offsets, two knee corrections,
/// and compliance at the ankles. Keep planted feet stiffer than free feet.
fn project(root: &mut [Vec3], world: &mut World, legs: &[[Leg; 2]], amount: &[f64], hz: f64) {
    let n = root.len();
    let slope = [1.2, 1., 1.26, 0.85, 0.85, 0.93, 0.93].map(|x| x * 0.046);
    let prior = balance::smoothness(n, hz, slope, slope.map(|x| 0.87 * x));
    let mut x = vec![0.; n * D];
    for iter in 0..6 {
        let mut lhs = prior.clone();
        let mut rhs = vec![0.; n * D];
        for i in 0..n {
            let c = i * D;
            let xi = &x[c..c + D];
            for (k, j) in [69, 83].into_iter().enumerate() {
                let leg = legs[i][k];
                let hip = add(root[i], mv(&world[i][1], bone(j)));
                let delta = sub(leg.target, add(hip, shift(xi)));
                let (d, g) = span(j, leg.bend + xi[3 + k] * KNEE);
                let soft = 0.043 * ease(leg.target[1], 0.081, 0.132) + 0.00016;
                let err = length(delta) + soft * xi[5 + k] - d;
                let mut jac = [0.; D];
                let axis = unit(delta);
                for h in 0..3 {
                    jac[h] = -axis[h] * WIDTH[h];
                }
                jac[3 + k] = g;
                jac[5 + k] = soft;
                let target = (jac.iter().zip(xi).map(|(a, b)| a * b).sum::<f64>() - err) / 0.00039;
                let jac = jac.map(|a| a / 0.00039);
                for (h, &a) in jac.iter().enumerate() {
                    rhs[c + h] += a * target;
                    for (l, b) in jac[h..].iter().enumerate() {
                        *lhs.at(l, c + h) += a * b;
                    }
                }
            }
        }
        let z = lhs.solve(rhs);
        for (v, w) in x.iter_mut().zip(z) {
            *v = mix(*v, w, if iter < 3 { 0.68 } else { 0.89 });
        }
        for (xi, legs) in x.as_chunks_mut::<D>().0.iter_mut().zip(legs) {
            for (k, f) in legs.iter().enumerate() {
                xi[3 + k] = xi[3 + k].clamp((0.112 - f.bend) / KNEE, (2.622 - f.bend) / KNEE);
            }
        }
    }
    for i in 0..n {
        let xi = &x[i * D..];
        root[i] = add(root[i], scale(shift(xi), amount[i]));
        for (k, j) in [69, 83].into_iter().enumerate() {
            let f = legs[i][k];
            let hip = add(root[i], mv(&world[i][1], bone(j)));
            let bend = mix(
                f.bend,
                (f.bend + xi[3 + k] * KNEE).clamp(0.112, 2.622),
                amount[i],
            );
            replace(
                &mut world[i],
                j,
                hip,
                unit(sub(f.target, hip)),
                f.pole,
                span(j, bend).0,
            );
        }
    }
}

pub(super) fn sideways_forward(
    cfg: &Value,
    rows: Vec<Vec<f64>>,
    peak: f64,
) -> Result<Vec<Vec<f64>>, AjianError> {
    let forward = field(cfg, "forward", 0.);
    let heading = field(cfg, "heading", 0.);
    let turn = field(cfg, "turn", 0.);
    let bearing = if turn == 0. {
        json!([])
    } else {
        json!([[0, heading], [0.8f64.min(1.48 / forward), heading + turn]])
    };
    Ok(join(cfg, rows, peak, forward, bearing)?.0)
}

/// Leave a side-step over its planted foot and walk `length` along `bearing`.
/// Also returns the time the first forward step takes.
pub(super) fn join(
    cfg: &Value,
    rows: Vec<Vec<f64>>,
    peak: f64,
    length: f64,
    bearing: Value,
) -> Result<(Vec<Vec<f64>>, f64), AjianError> {
    let distance = field(cfg, "distance", 0.);
    let heading = field(cfg, "heading", 0.);
    let hz = field(cfg, "hz", 60.);
    let travel = super::skill_route::travel(&json!({
        "distance": length, "speed":cfg["speed"],"seed":cfg["seed"].as_u64().unwrap_or(244)+11,
        "hz":cfg["hz"],"heading":heading,"wait":0.36,"settle":cfg["settle"],
        "left_lead":distance>0.,"stance":cfg["stance"],"life":cfg["life"],"bearing_profile":bearing,"version":cfg["version"]
    }))?;
    let event = |k| interp(k, &travel.a.tau, &travel.a.t);
    let start = event(-1.063);
    let rate = (event(0.) - start).clamp(0.422, 0.82);
    let grid = &travel.a.t[travel.a.window.clone()];
    let dt = 1. / hz;
    let n = (((grid.len() - 1) as f64 * dt - start + peak) * hz).round_ties_even() as usize + 1;
    let t: Vec<_> = (0..n).map(|i| i as f64 * dt).collect();
    let source: Vec<_> = (0..rows.len()).map(|i| i as f64 / hz).collect();
    let dx = mv(&ry(heading * RAD), EX);
    let dz = mv(&ry(heading * RAD), EZ);
    let old = sample(rows, &source, &t, 0., [0.; 3])?;
    let new = sample(travel.rows(), grid, &t, start - peak, scale(dx, distance))?;
    let support = if distance > 0. { 83 } else { 69 };
    let mut world = super::state::world(n);
    let mut roots = Vec::with_capacity(n);
    let mut legs = Vec::with_capacity(n);
    let mut amount = Vec::with_capacity(n);
    for (i, &time) in t.iter().enumerate() {
        let q = (time - peak) / rate;
        let s = |a, b| smoother(q, a, b);
        let ankle = s(-0.145, 0.82);
        let heel = s(0.075, 0.73);
        for &j in &body().ids {
            let w = match j {
                1 => s(-0.44, 0.86),
                2..=3 => s(-0.54, 0.70),
                4..=5 => s(-0.71, 0.48),
                6..=68 => s(-0.32, 0.85),
                _ if j == support + 2 || j == support + 3 => heel,
                _ => ankle,
            };
            world[i][j] = blend(&old.d[i][j], &new.d[i][j], w);
        }
        let slide = |a, b, x, y, z| {
            let d = sub(b, a);
            add(
                add(mix3(a, b, y), scale(dx, (x - y) * dot3(dx, d))),
                scale(dz, (z - y) * dot3(dz, d)),
            )
        };
        roots.push(slide(
            old.p[i][1],
            new.p[i][1],
            s(0.07, 1.005),
            s(0.027, 0.775),
            s(-0.415, 0.22),
        ));
        let envelope = s(-0.31, 0.07) * (1. - s(0.79, 1.12));
        amount.push(envelope);
        legs.push([69, 83].map(|j| {
            let a = reference(&old.p[i], j);
            let b = reference(&new.p[i], j);
            let (x, y, z) = if j == support {
                (heel, heel, heel)
            } else {
                (s(0.26, 0.958), s(0.008, 0.78), s(-0.134, 0.286))
            };
            let mut target = slide(a.target, b.target, x, y, z);
            if j != support {
                target[1] += (-((q - 0.48) / 0.276).powi(2)).exp() * 0.009 * envelope;
            }
            Leg {
                target,
                pole: unit(mix3(a.pole, b.pole, ankle)),
                bend: mix(a.bend, b.bend, y),
            }
        }));
    }
    project(&mut roots, &mut world, &legs, &amount, hz);
    let rows = roots
        .into_iter()
        .zip(rig::pack(body(), &world))
        .map(|(p, q)| p.into_iter().chain(q.into_iter().flatten()).collect())
        .collect();
    Ok((rows, rate))
}
