//! Landing support, heel clearance and transfer on the running stride clock.
use super::{
    action::{envelope, fk, from_world},
    feet::bend_chain,
    field,
    kernels::combine,
    signal::interp,
    skill_rail::Rail,
    skill_recover::{
        self,
        brake::{course_stop, Binding, Stop},
    },
    skills::{normalize, Response},
    state::Col,
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{dot3, mul_mat, mv, Mat3, Vec3},
};
use serde_json::Value;
mod ground;
mod release;
mod swing;

pub(super) fn step_clear(cfg: &Value) -> Result<Response, AjianError> {
    let mut clip = skill_recover::solve("RecoverDirected", cfg)?;
    let onset = clip.events[0][1]
        .as_f64()
        .ok_or(AjianError::Arithmetic("Missing recovery onset"))?;
    let hz = field(cfg, "hz", 60.);
    approach(
        &mut clip.rows,
        hz,
        0.,
        onset - 0.287,
        field(cfg, "clear_heel", 1.),
    )?;
    Ok(clip)
}

pub(super) fn markers(p: &[Vec3; 87], r: &[Mat3; 87], j: usize) -> [Vec3; 4] {
    [
        (j, 0.001, -0.025),
        (j, 0.001, 0.041),
        (j + 1, 0.002, 0.001),
        (j + 1, 0.005, 0.055),
    ]
    .map(|(k, y, z)| add(p[k], mv(&r[k], [0., y - rest(k)[1], z])))
}

pub(super) fn intervals(mask: &[bool]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut i = 0;
    std::iter::from_fn(move || {
        i += mask[i..].iter().take_while(|&&v| !v).count();
        if i == mask.len() {
            return None;
        }
        let start = i;
        i += mask[i..].iter().take_while(|&&v| v).count();
        Some((start, i))
    })
}

fn rephase(
    rows: &mut [Col],
    p: &[[Vec3; 87]],
    r: &mut World,
    j: usize,
    delta: &[Vec3],
    active: impl Fn(usize) -> bool,
) -> Result<(), AjianError> {
    let (a, b) = (length(bone(j - 1)), length(bone(j)));
    for (i, points) in p.iter().enumerate().filter(|(i, _)| active(*i)) {
        let (hip, knee, ankle) = (points[j - 2], points[j - 1], points[j]);
        let aim = add(ankle, delta[i]);
        let line = unit(sub(ankle, hip));
        let k = sub(knee, hip);
        let pole = unit(sub(k, scale(line, dot3(line, k))));
        let hint = mv(&align(line, unit(sub(aim, hip))), pole);
        let (mid, end) = bend_chain(hip, aim, hint, a, b);
        for (idx, was, now) in [
            (j - 2, k, sub(mid, hip)),
            (j - 1, sub(ankle, knee), sub(end, mid)),
        ] {
            r[i][idx] = mul_mat(&align(was, now), &r[i][idx]);
        }
    }
    let root: Vec<_> = p.iter().map(|v| v[1]).collect();
    let solved = from_world(&root, r);
    for idx in j - 2..=j + 1 {
        let off = 3 + 4 * body()
            .ids
            .iter()
            .position(|&id| id == idx)
            .expect("leg joint");
        for (i, row) in rows.iter_mut().enumerate().filter(|(i, _)| active(*i)) {
            row[off..off + 4].copy_from_slice(&solved[i][off..off + 4]);
        }
    }
    normalize(rows)
}

fn approach(
    rows: &mut [Col],
    hz: f64,
    plane: f64,
    start: f64,
    strength: f64,
) -> Result<(), AjianError> {
    let n = rows.len();
    let (p, mut r) = fk(rows);
    for j in [71, 85] {
        let m: Vec<_> = p.iter().zip(&r).map(|(p, r)| markers(p, r, j)).collect();
        let mut fixed = vec![false; n];
        let mut low = vec![f64::INFINITY; n];
        let mut near = vec![0.; n];
        for i in 0..n {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            for k in 0..4 {
                let y = m[i][k][1] - plane;
                let v = scale(sub(m[b][k], m[a][k]), hz / (b - a) as f64);
                fixed[i] |= y < 0.021 && length(v) < 0.485;
                if y < low[i] {
                    low[i] = y;
                    near[i] = v[0].hypot(v[2]);
                }
            }
        }
        let mut high = vec![0_f64; n];
        for (a, b) in intervals(&fixed) {
            if ((b - a) as f64) < (0.046 * hz).max(2.) || a < 3 || (a as f64) / hz < start {
                continue;
            }
            let u = a.saturating_sub((0.169 * hz).round_ties_even() as usize);
            let u = (u..a).rev().find(|&k| low[k] > 0.032).unwrap_or(u);
            let distance = (u..=a)
                .filter(|&k| low[k] < 0.013 && near[k] > 0.95)
                .map(|k| near[k])
                .sum::<f64>()
                / hz;
            let prev = fixed[..a].iter().rposition(|v| *v).unwrap_or(0);
            let dur = ((a - prev) as f64 / hz).min(0.281);
            if distance < 0.031 || dur < 0.13 {
                continue;
            }
            let span = a.saturating_sub((dur * hz).floor() as usize)..a;
            let arc = |i: usize| {
                (std::f64::consts::PI * (a - i) as f64 / hz / dur)
                    .sin()
                    .powi(2)
            };
            let amp = span
                .clone()
                .filter(|&i| near[i] >= 0.81 && arc(i) > 0.112)
                .map(|i| {
                    ((0.007 + 0.0059 * near[i]).clamp(0.009, 0.039) - low[i]) / (arc(i) + 0.109)
                })
                .fold(0., f64::max)
                .min(0.043)
                * strength
                * ease(distance, 0.027, 0.108);
            for i in span {
                high[i] = high[i].max(amp * arc(i));
            }
        }
        if high.iter().any(|&v| v > 0.) {
            let delta: Vec<_> = high.iter().map(|&v| [0., v, 0.]).collect();
            rephase(rows, &p, &mut r, j, &delta, |i| high[i] > 1e-8)?;
        }
    }
    Ok(())
}

fn predict(
    table: &str,
    mut x: Col,
    scale_name: &str,
    weight_name: &str,
    lo: &str,
    hi: &str,
    cap: f64,
) -> Col {
    let net = group(table);
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((*v - net.vec("mean")[i]) / net.vec(scale_name)[i]).clamp(-cap, cap);
    }
    let mut y = combine(&x, net.vec(weight_name));
    for (i, v) in y.iter_mut().enumerate() {
        *v = (*v + net.vec("base")[i]).clamp(net.vec(lo)[i], net.vec(hi)[i]);
    }
    y
}
fn placement(d: f64, v: f64, b: f64) -> Col {
    let (d, v, b) = (d.clamp(0.22, 2.96), v.clamp(0.41, 5.03), b.clamp(0., 4.58));
    let (s, rate, lift) = ((d - 1.3) / 0.89, v - 2., b - 1.45);
    let avg = d / ((v + b) * 0.5).max(1.12);
    predict(
        "replant",
        vec![
            s,
            s * s,
            rate,
            rate * s,
            lift,
            lift * s,
            (v - b).clamp(-0.71, 3.84),
            avg,
            avg * s,
            d.sqrt(),
            (v - 2.89).clamp(0., 2.),
        ],
        "spread",
        "weights",
        "low",
        "high",
        2.69,
    )
}

/// Flow exits bind the braking stance to the support already chosen in flight.
pub(super) fn plan_exit(a: &mut Rail, cfg: &Value) -> Result<(), AjianError> {
    let p = &a.plan;
    let v = p.catch;
    let t: Col = p.t.iter().map(|u| u - p.d).collect();
    let fast = ease(v, 2.07, 4.164);
    let pace = field(cfg, "pace", 1.);
    let impulse = v + 0.473 * a.drop + 0.172 * (pace - 1.);
    let steps = usize::from(impulse >= 2.541) + usize::from(impulse >= 3.36);
    let adjust = 1. + 0.266 * (pace - 1.);
    let interval = (0.381 - 0.074 * fast) * adjust;
    let plant = a.lag
        + if steps == 0 {
            (0.091 - 0.023 * fast) * adjust
        } else {
            interval * (steps as f64 - 0.124)
        };
    let end = t[t.len() - 1];
    let focus = if steps == 0 {
        (0.278 + 0.021 * (v - 2.16) + 0.039 * a.drop) * adjust
    } else {
        plant + 0.028 - 0.105 * fast.powf(1.3)
    };
    let mut focus = focus.min(end - 0.715);
    let air = (0.612 + 0.13 * fast + a.drop * 0.875).clamp(0., 1.);
    let heading: Col = t
        .iter()
        .map(|&x| p.p.departure * RAD * p.flip * smoother(x, -0.089, focus + 0.119))
        .collect();
    let rate = vec![v; t.len()];
    let mut binding = Binding {
        touch: a.landing + a.lag,
        plant: plant + p.t[p.j] - p.t[0],
        steps,
    };
    let stop = |moment, binding, heading: &[f64]| {
        course_stop(
            cfg,
            Stop {
                speed: v,
                side: p.p.departure.abs() / 46.,
                air,
                loss: 0.,
                moment,
                t: &t,
                phase: &a.stream.phase,
                rate: &rate,
                heading,
                origin: [0., 0., p.travel],
                binding: Some(binding),
            },
        )
    };
    let mut course = stop(focus, binding, &heading)?;
    let extra = field(cfg, "step_time", 0.);
    if extra > 0. && steps == 1 {
        let lead = course.anchor;
        let rate = &course.stride.rate;
        let pos = &course.stride.p;
        let mut delta = sub(pos[t.partition_point(|&u| u < lead)][85], pos[p.j][85]);
        delta[1] = 0.;
        let duration = placement(
            length(delta).clamp(0.79, 1.93),
            interp(a.lag, &t, rate),
            interp(lead, &t, rate),
        )[0];
        // Measure the interval on the local landing clock. Round-tripping through
        // the clip origin loses precision before the second phase solve.
        let change = duration - (plant - a.lag) + 0.014;
        let room = (end - lead - 0.692).clamp(0., 0.168);
        let bonus = (0.164 * (change.max(0.) / 0.168).tanh()).min(room) * extra;
        if bonus >= 0.006 {
            binding.plant += bonus;
            focus = (focus + 0.246 * bonus).min(end - 0.717);
            course = stop(focus, binding, &course.stride.h)?;
        }
    }
    a.halt = focus;
    a.lead = course.anchor;
    a.steady = course.steady;
    a.stream = course.stride;
    Ok(())
}

fn contact(
    p: &[[Vec3; 87]],
    r: &World,
    j: usize,
    t: &[f64],
    hz: f64,
    plane: f64,
) -> (Vec<(usize, usize)>, Col) {
    let m: Vec<_> = p.iter().zip(r).map(|(p, r)| markers(p, r, j)).collect();
    let filtered: [Vec<Vec3>; 4] =
        std::array::from_fn(|k| smooth3(&m.iter().map(|v| v[k]).collect::<Vec<_>>(), hz * 0.016));
    let mut low = vec![f64::INFINITY; t.len()];
    let mut active = vec![false; t.len()];
    for i in 0..t.len() {
        let l = i.saturating_sub(1);
        let h = (i + 1).min(t.len() - 1);
        let mut slow = f64::INFINITY;
        for (k, v) in filtered.iter().enumerate() {
            let height = m[i][k][1] - plane;
            low[i] = low[i].min(height);
            let speed = length(sub(v[h], v[l])) / (t[h] - t[l]);
            slow = slow.min(speed + (height - 0.023).max(0.) * 15.);
        }
        active[i] = slow < 0.815 && low[i] < 0.031;
    }
    let windows = intervals(&active)
        .filter_map(|(a, b)| {
            (((b - a) as f64) >= (hz * 0.055).max(2.) && t[b - 1] > 0.025).then_some((a, b - 1))
        })
        .collect();
    (windows, low)
}

fn blend_motion(
    rows: &mut [Col],
    src: &[Col],
    weight: impl Fn(usize) -> f64,
) -> Result<(), AjianError> {
    for (i, (row, was)) in rows.iter_mut().zip(src).enumerate() {
        let w = weight(i);
        if w <= 0. {
            row.copy_from_slice(was);
            continue;
        }
        if w >= 1. {
            continue;
        }
        for j in 0..3 {
            row[j] = mix(was[j], row[j], w);
        }
        for (q, old) in row[3..]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(was[3..].as_chunks::<4>().0)
        {
            let sign = if q.iter().zip(old).map(|(a, b)| a * b).sum::<f64>() < 0. {
                -1.
            } else {
                1.
            };
            for (v, &u) in q.iter_mut().zip(old) {
                *v = mix(u, sign * *v, w);
            }
        }
    }
    normalize(rows)
}

/// The two standing transfers share a clock and support geometry with Rail.
pub(super) fn land(cfg: &Value) -> Result<Response, AjianError> {
    let (mut out, a) = super::skill_rail::solve_with_stop(cfg)?;
    let (p, hz) = (&a.plan, a.plan.p.hz);
    let rows = &mut out.rows;
    normalize(rows)?;
    let tau: Col = p.t.iter().map(|u| u - a.landing).collect();
    swing::repair(rows, &a, &tau, field(cfg, "arc", 1.))?;
    let before = rows.clone();
    skill_recover::directed::carry(
        rows,
        &tau,
        &a.stream.path,
        a.lead,
        hz,
        p.p.left,
        field(cfg, "load_response", 1.),
    );
    blend_motion(rows, &before, |i| smoother(tau[i], -0.025, 0.126))?;
    let rise = field(cfg, "rise_heel", 0.);
    if rise > 0. {
        ground::fit_ground(rows, &a, rise)?;
    }
    approach(
        rows,
        hz,
        -a.drop,
        a.second + 0.081,
        field(cfg, "clear_heel", 1.),
    )?;
    release::after_release(rows, &a, field(cfg, "elbow_ease", 0.))?;
    let tag = ["单手借力", "双手借力", "侧身过墙"][p.idx];
    let grip = a.onset + [0.472, 0.298, 0.389][p.idx] * p.d;
    let settled = (p.t[p.t.len() - 1] - 0.049).min((a.landing + 0.744).max(a.steady + 0.052));
    out.events = serde_json::json!([
        ["离地", a.onset],
        [tag, grip],
        ["第一脚落地", a.landing],
        ["另一脚落地", a.second],
        ["消化前冲", a.landing + a.halt],
        ["站稳", settled]
    ]);
    Ok(out)
}
