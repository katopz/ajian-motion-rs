//! Contact-centered flight models for jumping and crossing.
mod cross;
mod spring;
mod thorax;
mod transfer;

use super::{
    action::{self, Anchor, Stride},
    phase, pose, refuse,
    signal::interp,
    skill_hike::toe_patches,
    skill_stairs::steps::{block, environment as props, platforms},
    skill_walk,
    skills::Response,
    state::{Channels, Col},
    vectors::*,
    weights::{self, group},
};
use crate::{
    format::AjianError,
    linalg::{dot3, mul_mat, mv, np_round, Vec3},
    rng::Generator,
};
use serde_json::{json, Value};
use std::f64::consts::PI;
use thorax::{pelvis, thorax};
use transfer::transfer_leg;

pub(super) type Keys = (Vec<[f64; 2]>, Vec<[f64; 2]>);

#[derive(serde::Deserialize, Default, Clone)]
pub(super) struct Jump {
    pub(super) action: String,
    pub(super) height: f64,
    pub(super) drop: f64,
    pub(super) speed: f64,
    pub(super) exit_speed: f64,
    pub(super) advance: f64,
    pub(super) stride: f64,
    pub(super) before: f64,
    pub(super) after: f64,
    pub(super) stance: f64,
    pub(super) stagger: f64,
    pub(super) arm: f64,
    pub(super) style: String,
    pub(super) energy: f64,
    pub(super) heading: f64,
    pub(super) left: bool,
    pub(super) life: f64,
    pub(super) seed: u64,
    pub(super) hz: f64,
    #[serde(skip)]
    pub(super) approach_keys: Keys,
    #[serde(skip)]
    pub(super) depart_keys: Keys,
}

struct Air {
    p: Jump,
    t: Col,
    dt: f64,
    n: usize,
    early: Stride,
    late: Stride,
    d: f64,
    i: usize,
    j: usize,
    speed: f64,
    end: f64,
    dist: f64,
    descent: bool,
    vt: f64,
    fall: f64,
    u: Col,
    m: Channels,
    seed: Generator,
    recoil: f64,
    bottom: f64,
    lean: f64,
    pre: f64,
    hit: f64,
    root: Vec<Vec3>,
    r: World,
    origin: Vec3,
    target: Vec3,
    stage: Vec<Value>,
    onset: f64,
}

struct AirFoot {
    ank: Vec<Vec3>,
    p: Col,
    toe: Col,
    yaw: Col,
    pole: Col,
    lift: Col,
}

pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    if mode == "Crossing" {
        return cross::solve(cfg);
    }
    let p: Jump =
        serde_json::from_value(cfg.clone()).map_err(|e| AjianError::Message(e.to_string()))?;
    let (left, heading) = (p.left, p.heading);
    let mut response = if p.action == "spring" {
        spring::spring(&p)?
    } else {
        let mut a = design(p)?;
        pelvis(&mut a);
        thorax(&mut a);
        let mut feet = [-1., 1.].map(|s| transfer_leg(&mut a, s));
        protect(&mut a, &mut feet);
        Response {
            rows: join_runner(&mut a),
            events: json!([]),
            props: props(a.stage),
        }
    };
    if left {
        response.rows = action::mirror(&response.rows)
    }
    orient_world(&mut response.rows, heading);
    Ok(response)
}

fn orient_world(rows: &mut [Col], angle: f64) {
    if angle.abs() < 1e-9 {
        return;
    }
    let h = ry(angle * RAD);
    let (_, mut r) = action::fk(rows);
    for row in &mut r {
        for joint in &mut row[1..] {
            *joint = mul_mat(&h, joint)
        }
    }
    let root: Vec<_> = rows.iter().map(|x| mv(&h, [x[0], x[1], x[2]])).collect();
    rows.clone_from_slice(&action::from_world(&root, &r))
}

pub(super) fn timebase(p: &Jump, flight: f64) -> (Col, f64, usize, usize) {
    let [i, n, end] = [p.before, flight, p.after].map(|v| (v * p.hz).round_ties_even() as usize);
    (
        (0..=i + n + end)
            .map(|k| (k as f64 - i as f64) / p.hz)
            .collect(),
        n as f64 / p.hz,
        i,
        i + n,
    )
}

pub(super) fn hermite(t: &[f64], x: &[f64], y: &[f64], d: &[f64]) -> Col {
    t.iter()
        .map(|&v| {
            let j = x.partition_point(|&k| k <= v).clamp(1, x.len() - 1);
            let i = j - 1;
            let h = x[j] - x[i];
            let w = (v.clamp(x[i], x[j]) - x[i]) / h;
            mix(y[i], y[j], w * w * (3. - 2. * w)) + h * w * (1. - w) * ((1. - w) * d[i] - w * d[j])
        })
        .collect()
}

fn project(u: &[f64], factors: &[f64], table: &weights::Array, names: &[String]) -> Channels {
    let (h, k) = (table.shape[1], table.shape[2]);
    let mut coeff = vec![0.; h * k];
    for (i, &f) in factors.iter().enumerate() {
        for (out, &c) in coeff.iter_mut().zip(table.row(i)) {
            *out += f * c;
        }
    }
    let rows: Vec<_> = u
        .iter()
        .map(|&t| {
            let theta = PI * ((t.clamp(-1., 2.) + 1.) * 40. + 0.5) / 121.;
            let mut row = vec![0.; k];
            for (j, weights) in coeff.chunks_exact(k).enumerate() {
                let b = (theta * j as f64).cos();
                for (out, &w) in row.iter_mut().zip(weights) {
                    *out += b * w;
                }
            }
            row
        })
        .collect();
    Channels::from_rows(names, &rows)
}

fn basis(mode: &str, u: &[f64], speed: f64, drop: f64, height: f64) -> Channels {
    let c = |v: f64| v.clamp(-1.45, 1.45);
    let factors: &[f64] = match mode {
        "spring" => &[1., c((height - 0.18) / 0.115)],
        "stride" | "light" => &[1., c((speed - 3.78) / 1.24), c((height - 0.295) / 0.139)],
        _ => &[1., c((speed - 1.8) / 1.57), c((drop - 1.11) / 0.762)],
    };
    if mode == "light" {
        let g = group("clear");
        return project(u, factors, g.arr("pattern"), g.text("features"));
    }
    let g = group("launch");
    project(
        u,
        factors,
        g.arr(&format!("b_{mode}")),
        g.text(&format!("keys_{mode}")),
    )
}

fn landing(speed: f64, fall: f64) -> std::collections::HashMap<String, f64> {
    let v = ((speed - 2.) / 2.).clamp(-1., 1.35);
    let z = ((fall - 2.) / 2.).clamp(-0.89, 1.72);
    let g = group("launch");
    let table = g.arr("landing");
    g.text("landing_keys")
        .iter()
        .enumerate()
        .map(|(k, name)| {
            (
                name.clone(),
                [1., z, v, v * z, v * v, z * z]
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| f * table.row(i)[k])
                    .sum(),
            )
        })
        .collect()
}

pub(super) fn runner(
    p: &Jump,
    t: &[f64],
    frame: usize,
    phase: f64,
    speed: f64,
    offset: f64,
    exit: bool,
) -> Result<Stride, AjianError> {
    let keys = if exit {
        &p.depart_keys
    } else {
        &p.approach_keys
    };
    let shift = |keys: &[[f64; 2]]| {
        keys.iter()
            .map(|[x, y]| [t[frame] + x - t[0], *y])
            .collect::<Vec<_>>()
    };
    let mut g = skill_walk::gait(
        &json!({"seconds":t.len()as f64/p.hz-1./p.hz,"speed":speed,"phase":0.,"seed":p.seed+u64::from(exit)*331,"arm":1.+0.43*(p.arm-1.),"life":p.life,"version":"D_multi","hz":p.hz,"gait":"run","angles":shift(&keys.0),"speeds":shift(&keys.1)}),
    )?;
    let first = phase::timeline_at(g.clone(), &[])?;
    g.phase = (phase - first.phi[first.window.start + frame]).rem_euclid(1.);
    let (solved, feet) = pose::render_with_feet(phase::timeline_at(g, &[])?);
    let i = solved.a.window.start + frame;
    let dx = if keys.0.is_empty() {
        0.
    } else {
        -solved.a.path[i][0]
    };
    let dz = offset - solved.a.root[i][2];
    Ok(action::from_solved(solved, feet, [dx, 0., dz], 0.))
}

fn design(p: Jump) -> Result<Air, AjianError> {
    let end = if p.exit_speed == 0. {
        p.speed
    } else {
        p.exit_speed
    };
    let descent = p.action == "drop";
    let vt = if descent {
        0.042 + 0.166 * (p.energy - 1.) - 0.064 * p.drop
    } else {
        (19.62 * p.height).sqrt()
    };
    let (t, d, i, j) = timebase(
        &p,
        (vt + (vt * vt + 19.62 * (p.drop + 0.039)).sqrt()) / 9.81,
    );
    let dist = if p.stride > 0. { p.stride } else { d * p.speed };
    let speed = dist / d;
    if speed < p.speed * 0.655 || speed > p.speed * 1.37 {
        return refuse("Unsupported speed change for this gap");
    }
    let seam = 0.328 - 0.027 * ease(p.speed, 2.44, 4.95) - if descent { 0.061 } else { 0. };
    let early = runner(&p, &t, i, seam, p.speed, 0., false)?;
    let mut late = runner(
        &p,
        &t,
        j,
        0.564 + 0.015 * ease(end, 2.9, 5.1),
        end,
        dist,
        true,
    )?;
    for (root, points) in late.root.iter_mut().zip(&mut late.p) {
        root[1] -= p.drop;
        for k in [71, 85] {
            points[k][1] -= p.drop
        }
    }
    let u: Col = t
        .iter()
        .map(|&v| interp(v, &[-0.356, 0., d, d + 0.356], &[-1., 0., 1., 2.]))
        .collect();
    let m = basis(
        &p.action,
        &u,
        speed,
        p.drop,
        if descent { 9.81 * d * d / 8. } else { p.height },
    );
    let fall = 9.81 * d - vt;
    let response = landing(end, fall);
    Ok(Air {
        seed: Generator::from_seed(p.seed + 6),
        dt: 1. / p.hz,
        n: t.len(),
        onset: -t[0],
        t,
        p,
        d,
        i,
        j,
        dist,
        speed,
        end,
        descent,
        vt,
        fall,
        u,
        m,
        early,
        late,
        recoil: response["base"].clamp(0.59, 0.79),
        bottom: 0.094 + ((fall - 1.6) * 0.019).clamp(0., 0.072),
        lean: (response["lean"] * RAD).clamp(0.24, 0.714),
        pre: 0.,
        hit: 0.,
        root: vec![],
        r: vec![],
        stage: vec![],
        origin: [0.; 3],
        target: [0.; 3],
    })
}

fn protect(a: &mut Air, feet: &mut [AirFoot; 2]) {
    let lip = a.origin[2] + 0.23;
    let drop = a.p.drop;
    let lo = (-0.8_f64).min(a.root[0][2] - 1.68);
    let hi = a.root[a.n - 1][2] + 1.9;
    a.stage = if drop == 0. {
        ledges(&[], &[0.], lo, hi, 2.36, true)
    } else {
        ledges(&[lip], &[0., -drop], lo, hi, 2.36, true)
    };
    let lip = np_round(lip, 6);
    let floor = np_round(-drop, 6);
    let danger = feet.each_ref().map(|f| {
        (0..a.n)
            .map(|i| {
                let r = ry(f.yaw[i]);
                toe_patches(f.p[i], f.toe[i], 0.)
                    .into_iter()
                    .map(|v| {
                        let point = add(f.ank[i], mv(&r, v));
                        let y = if point[2] - 0.015 >= lip { floor } else { 0. };
                        y - point[1]
                    })
                    .fold(f64::NEG_INFINITY, f64::max)
                    + 0.00038
            })
            .collect()
    });
    settle(a, feet, danger, 0.049, 0.0102);
}

/// Lift both feet out of `danger` ahead of `time`, keep `slack` of the free
/// leg's length, and place the legs on them.
fn settle(a: &mut Air, feet: &mut [AirFoot; 2], danger: [Col; 2], time: f64, slack: f64) {
    let anchors = std::array::from_fn(|k| {
        let f = &mut feet[k];
        for (i, need) in super::skill_stairs::envelope(&danger[k], a.dt, time)
            .into_iter()
            .enumerate()
        {
            f.ank[i][1] += need;
            let hip = add(a.root[i], mv(&a.r[i][1], bone(69 + k * 14)));
            let delta = sub(f.ank[i], hip);
            let moving = 1. - (-(f.lift[i].max(0.) / 0.044).powi(2)).exp();
            let spare = 0.006 * softplus((length(delta) - (leg() - slack)) / 0.006);
            f.ank[i] = sub(f.ank[i], scale(unit(delta), spare * moving));
        }
        use std::mem::take;
        Anchor {
            ank: take(&mut f.ank),
            p: take(&mut f.p),
            toe: take(&mut f.toe),
            yaw: take(&mut f.yaw),
            pole: take(&mut f.pole),
            custom_pole: None,
        }
    });
    action::legs_from_anchors(&mut a.root, &mut a.r, &anchors, a.p.hz, 0.18, 0.041, None);
}

fn join_runner(a: &mut Air) -> Vec<Col> {
    let w: Col =
        a.t.iter()
            .map(|&t| smoother(t, -0.664, -0.439) * (1. - smoother(t - a.d, 0.522, 0.725)))
            .collect();
    let base = |i: usize| {
        if a.t[i] < a.d * 0.5 {
            &a.early
        } else {
            &a.late
        }
    };
    for (i, p) in a.root.iter_mut().enumerate() {
        *p = mix3(base(i).root[i], *p, w[i]);
    }
    for k in (1..25).chain(32..51).chain(69..73).chain(83..87) {
        let src: Vec<_> = (0..a.n).map(|i| base(i).r[i][k]).collect();
        let dst: Vec<_> = a.r.iter().map(|r| r[k]).collect();
        for (row, r) in a.r.iter_mut().zip(action::combine_rot(&src, &dst, &w)) {
            row[k] = r
        }
    }
    action::from_world(&a.root, &a.r)
}

fn ledges(zs: &[f64], levels: &[f64], lo: f64, hi: f64, w: f64, edges: bool) -> Vec<Value> {
    platforms(zs, levels, lo, hi, w, None, None, edges)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ladder_props(
    n: usize,
    rise: f64,
    lo: f64,
    hi: f64,
    w0: f64,
    w1: f64,
    deck: f64,
    grip: f64,
    first: f64,
    handrail: bool,
) -> Value {
    let h = n as f64 * rise;
    let mut parts = platforms(
        &[deck],
        &[0., h],
        lo,
        hi,
        w0.max(w1),
        Some((0., w1)),
        Some((0., w0)),
        true,
    );
    let edge = [0.456, 0.621, 0.56];
    let cap = [0.81, 0.631, 0.416];
    for x in [-grip, grip] {
        let post = if handrail { h + 0.74 } else { h };
        parts.push(block([x, 0.5 * post, 0.], [0.037, post, 0.048], edge));
        if handrail {
            parts.push(block([x, h + 0.744, 0.113], [0.037, 0.039, 0.273], edge));
            parts.push(block([x, h + 0.374, 0.222], [0.037, 0.74, 0.043], edge));
        }
        parts.push(block([x, 0.042, 0.005], [0.058, 0.084, 0.069], cap));
    }
    for k in 1..=n {
        parts.push(block(
            [0., k as f64 * rise + first - 0.015, 0.],
            [grip * 2., 0.032, 0.054],
            cap,
        ))
    }
    props(parts)
}

#[cfg(feature = "skills-traversal")]
#[path = "skill_flight.rs"]
pub(super) mod flight;
#[cfg(feature = "skills-seating")]
pub(super) mod rise;
