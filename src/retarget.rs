//! `movement/retarget.py` — a neutral-skeleton clip onto a VRM humanoid, as
//! `export.transfer` calls it (one-shot takes with a given foot clearance).
//!
//! Upstream also derives an arm swing that keeps the hands off a wide skirt,
//! scaled by `--avoidance`, stores it in `Bridge.drape` and never applies it.
//! The frames do not depend on it, so the port has no such code;
//! `scripts/sweep.py --pin-vrm` fails if that ever changes upstream.

use crate::format::AjianError;
use crate::linalg::{cross, dot3, mat_vec, mul_mat, mul_mat_bt, norm, tr, unit, Mat3, Vec3};
use crate::rig::{smooth, Frames, Rig, IDENTITY, RAD};
use crate::scipy_rot;
use crate::vrm::{add, det, sub, Avatar};
use std::collections::BTreeMap;

/// First arm row, first leg row and lateral sign of each side.
const SIDES: [(&str, usize, usize, f64); 2] = [("left", 6, 69, -1.0), ("right", 32, 83, 1.0)];
const HIPS: usize = 1;

/// `retarget.JOINTS`: neutral row to humanoid bone.
fn joints() -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = ["hips", "spine", "chest", "neck", "head"]
        .iter()
        .enumerate()
        .map(|(i, b)| (i + 1, b.to_string()))
        .collect();
    for (side, arm, leg, _) in SIDES {
        let mut row = |k: usize, part: String| out.push((k, format!("{side}{part}")));
        for (i, part) in ["Shoulder", "UpperArm", "LowerArm", "Hand"]
            .iter()
            .enumerate()
        {
            row(arm + i, part.to_string());
        }
        for (i, part) in ["UpperLeg", "LowerLeg", "Foot", "Toes"].iter().enumerate() {
            row(leg + i, part.to_string());
        }
        for (d, finger) in ["Index", "Middle", "Ring", "Little", "Thumb"]
            .iter()
            .enumerate()
        {
            let parts = if d == 4 {
                ["Metacarpal", "Proximal", "Distal"]
            } else {
                ["Proximal", "Intermediate", "Distal"]
            };
            for (r, part) in parts.iter().enumerate() {
                row(arm + 4 + 3 * d + r, format!("{finger}{part}"));
            }
        }
    }
    out
}

fn scaled(v: Vec3, s: f64) -> Vec3 {
    v.map(|c| c * s)
}

/// The shortest rotation from `u` to `v`.
fn aim(u: Vec3, v: Vec3) -> Result<Mat3, AjianError> {
    let (a, b) = (unit(u), unit(v));
    let c = cross(a, b);
    let w = dot3(a, b) + 1.0;
    if (dot3(c, c) + w * w).sqrt() < 1e-6 {
        return Err(AjianError::Antiparallel);
    }
    Ok(scipy_rot::as_matrix(scipy_rot::from_quat([
        c[0], c[1], c[2], w,
    ])))
}

/// `Rotation.from_matrix`, refusing what a malformed rig can put in it: a
/// collapsed palm or bone frame, or lengths past the float range.
fn quat(m: Mat3) -> Result<scipy_rot::Quat, AjianError> {
    let d = det(&m);
    if !d.is_finite() {
        return Err(AjianError::Message("Non-finite VRM result".into()));
    }
    if d <= 0.0 {
        return Err(AjianError::NullFrame);
    }
    Ok(scipy_rot::from_matrix(m))
}

fn axis(x: Vec3, angle: f64) -> Mat3 {
    scipy_rot::as_matrix(scipy_rot::from_rotvec(scaled(unit(x), angle)))
}

/// Columns along `x`, in the plane of `y`, and their normal.
fn frame(x: Vec3, y: Vec3) -> Mat3 {
    let u = unit(x);
    let z = unit(cross(u, y));
    tr(&[u, cross(z, u), z])
}

/// A sole vertex as (offset from the ankle, offset from the toe joint), each
/// already weighted: posed, it is `foot @ .0 + toe @ .1` from the ankle.
type SolePoint = (Vec3, Vec3);

fn sole_point(foot: &Mat3, toe: &Mat3, p: &SolePoint) -> Vec3 {
    add(mat_vec(foot, p.0), mat_vec(toe, p.1))
}

/// Height of the lowest sole point relative to the ankle.
fn ground(sole: &[SolePoint], foot: &Mat3, toe: &Mat3) -> f64 {
    sole.iter()
        .map(|p| dot3(foot[1], p.0) + dot3(toe[1], p.1))
        .fold(f64::INFINITY, f64::min)
}

/// `Bridge.shoes`: vertices held by the foot and toe branches alone.
fn shoe(m: &Avatar, foot: usize, toe: usize) -> Result<Vec<SolePoint>, AjianError> {
    let (below_foot, below_toe) = (m.branch(foot), m.branch(toe));
    let sum = |v: &crate::vrm::Vertex, pick: &dyn Fn(usize) -> bool| -> f32 {
        let held = |(j, w): (&usize, &f32)| if pick(*j) { *w } else { 0.0 };
        v.joints.iter().zip(&v.weights).map(held).sum()
    };
    let (foot, toe) = (m.pos[foot], m.pos[toe]);
    let mut out = Vec::new();
    for v in &m.vertices {
        let on_foot = sum(v, &|j| below_foot[j] && !below_toe[j]);
        let on_toe = sum(v, &|j| below_toe[j]);
        let held = on_foot + on_toe;
        if held > 0.995 {
            let t = on_toe / held;
            let (s, t) = (f64::from(1.0 - t), f64::from(t));
            let near = add(scaled(sub(v.at, foot), s), scaled(sub(toe, foot), t));
            out.push((near, scaled(sub(v.at, toe), t)));
        }
    }
    if out.is_empty() {
        return Err(AjianError::Message("shoe weights missing".into()));
    }
    Ok(out)
}

/// Solves `(aT S a + .035 bT b + .11 cT c + .000025 I) x = -aT S slide`, with
/// a, b, c the first three difference operators: symmetric, half bandwidth 3.
fn damped_offsets(strength: &[f64], slide: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = strength.len() + 1;
    // h[i][k] is the coefficient (i, i + k).
    let mut h = vec![[0.000025, 0.0, 0.0, 0.0]; n];
    let mut rhs = vec![[0.0; 2]; n];
    let mut penalty = |row: usize, stencil: &[f64], weight: f64| {
        for (i, a) in stencil.iter().enumerate() {
            for (j, b) in stencil.iter().enumerate().skip(i) {
                h[row + i][j - i] += weight * a * b;
            }
        }
    };
    for (i, s) in strength.iter().enumerate() {
        penalty(i, &[-1.0, 1.0], *s);
        if i + 2 < n {
            penalty(i, &[1.0, -2.0, 1.0], 0.035);
        }
        if i + 3 < n {
            penalty(i, &[-1.0, 3.0, -3.0, 1.0], 0.11);
        }
        for c in 0..2 {
            rhs[i][c] += s * slide[i][c];
            rhs[i + 1][c] -= s * slide[i][c];
        }
    }
    // LDLT inside the band; the system is positive definite.
    for i in 0..n {
        let [d, up @ ..] = h[i];
        for j in 1..=3.min(n - 1 - i) {
            let l = up[j - 1] / d;
            for k in j..=3.min(n - 1 - i) {
                h[i + j][k - j] -= l * up[k - 1];
            }
            for c in 0..2 {
                rhs[i + j][c] -= l * rhs[i][c];
            }
        }
    }
    for i in (0..n).rev() {
        for c in 0..2 {
            let known: f64 = (1..=3.min(n - 1 - i))
                .map(|k| h[i][k] * rhs[i + k][c])
                .sum();
            rhs[i][c] = (rhs[i][c] - known) / h[i][0];
        }
    }
    rhs
}

/// Moves the ankles horizontally so a planted sole does not slide.
fn stabilize(ankle: &mut [Vec3], sole: &[SolePoint], foot: &[Mat3], toe: &[Mat3], gap: &[f64]) {
    if gap.iter().copied().fold(f64::NEG_INFINITY, f64::max) < 0.015 {
        return;
    }
    let points: Vec<Vec<Vec3>> = (0..ankle.len())
        .map(|f| {
            let posed = |p| add(ankle[f], sole_point(&foot[f], &toe[f], p));
            sole.iter().map(posed).collect()
        })
        .collect();
    let slide: Vec<[f64; 2]> = points
        .windows(2)
        .map(|w| {
            let y: Vec<f64> = w[1]
                .iter()
                .zip(&w[0])
                .map(|(b, a)| 0.5 * (b[1] + a[1]))
                .collect();
            let low = y.iter().copied().fold(f64::INFINITY, f64::min);
            let (mut sum, mut total) = ([0.0; 2], 0.0);
            for ((b, a), y) in w[1].iter().zip(&w[0]).zip(&y) {
                let weight = (-(y - low) / 0.0015).exp();
                sum[0] += (b[0] - a[0]) * weight;
                sum[1] += (b[2] - a[2]) * weight;
                total += weight;
            }
            sum.map(|s| s / total)
        })
        .collect();
    let strength: Vec<f64> = gap
        .windows(2)
        .map(|g| ((0.010 - g[0].max(g[1])) / 0.008).clamp(0.0, 1.0).powi(3))
        .collect();
    for (p, d) in ankle.iter_mut().zip(damped_offsets(&strength, &slide)) {
        p[0] += d[0];
        p[2] += d[1];
    }
}

/// The knee between `hip` and `ankle` for bone lengths `a`, `b`, towards `guess`.
fn knee(hip: Vec3, ankle: Vec3, guess: Vec3, a: f64, b: f64) -> Result<Vec3, AjianError> {
    let v = sub(ankle, hip);
    let l = norm(v).max(1e-6);
    let d = v.map(|c| c / l);
    if l > a + b + 0.0001 || l < (a - b).abs() {
        return Err(AjianError::Message("unreachable ankle".into()));
    }
    let u = sub(guess, scaled(d, dot3(d, guess)));
    if norm(u) < 1e-6 {
        return Err(AjianError::Message("missing knee direction".into()));
    }
    let along = (a * a - b * b + l * l) / (2.0 * l);
    let off = (a * a - along * along).max(0.0).sqrt();
    Ok(add(add(hip, scaled(d, along)), scaled(unit(u), off)))
}

struct Bridge<'a> {
    m: &'a Avatar,
    /// Neutral row to node, where the avatar has that bone.
    map: BTreeMap<usize, usize>,
    /// World rotation of each driven node relative to its rest, per frame.
    rot: Vec<Option<Vec<Mat3>>>,
}

impl Bridge<'_> {
    /// Rest position of a neutral row's node.
    fn at(&self, j: usize) -> Vec3 {
        self.m.pos[self.map[&j]]
    }

    fn bone(&self, j: usize) -> Vec3 {
        sub(self.at(j + 1), self.at(j))
    }

    fn set(&mut self, j: usize, turns: Vec<Mat3>) {
        self.rot[self.map[&j]] = Some(turns);
    }

    /// Relaxed fingers in the target's own palm frame.
    fn hand(&mut self, d: &[[Mat3; 87]], w: usize, s: f64, rest: &Rig) {
        let span = |t: &dyn Fn(usize) -> Vec3| frame(sub(t(w + 4), t(w)), sub(t(w + 1), t(w + 10)));
        let palm = span(&|j| self.at(j));
        let turn = mul_mat_bt(&span(&|j| rest.t[j]), &palm);
        let wrist: Vec<Mat3> = d.iter().map(|d| mul_mat(&d[w], &turn)).collect();
        let [_, y, z] = tr(&palm);
        // `transfer` holds the curl channel at .071.
        let bend = 0.28 + 0.65 * 0.071;
        for f in 0..5 {
            let mut turns = wrist.clone();
            for j in 0..3 {
                let k = w + 1 + f * 3 + j;
                if !self.map.contains_key(&k) {
                    break;
                }
                let step = if f < 4 {
                    let curl = bend * [46.0, 62.0, 35.0][j] * (0.85 + 0.1 * f as f64);
                    let curl = axis(scaled(y, -s), curl * RAD);
                    if j == 0 {
                        mul_mat(&axis(z, (1.35 - f as f64) * 1.7 * RAD), &curl)
                    } else {
                        curl
                    }
                } else {
                    axis(scaled(z, -1.0), bend * 19.0 * [1.0, 0.6, 0.35][j] * RAD)
                };
                for t in &mut turns {
                    *t = mul_mat(t, &step);
                }
                self.set(k, turns.clone());
            }
        }
        self.set(w, wrist);
    }

    /// Nodes named `skirt_*` under the hips follow the thighs by sector.
    fn skirt(&mut self, d: &[[Mat3; 87]]) {
        let m = self.m;
        let hips = self.map[&HIPS];
        let swing = SIDES.map(|(_, _, leg, _)| {
            let bone = unit(self.bone(leg));
            let turns = self.rot[self.map[&leg]].as_ref().expect("legs are solved");
            let angle = |(d, r): (&[Mat3; 87], &Mat3)| {
                let v = mat_vec(&mul_mat(&tr(&d[HIPS]), r), bone);
                v[2].atan2(-v[1])
            };
            d.iter().zip(turns).map(angle).collect::<Vec<f64>>()
        });
        for (i, name) in m.names.iter().enumerate() {
            if !name.starts_with("skirt_") || m.par[i] != hips as i32 {
                continue;
            }
            let out = sub(m.pos[i], m.pos[hips]);
            let [x, _, z] = unit([out[0], 0.0, out[2]]);
            let sign = if z == 0.0 { 0.0 } else { z.signum() };
            let lift: Vec<f64> = swing[0]
                .iter()
                .zip(&swing[1])
                .map(|(&l, &r)| {
                    if z.abs() <= 0.15 {
                        return 0.0;
                    }
                    let side = l * (0.5 - 0.5 * x) + r * (0.5 + 0.5 * x);
                    let lead = if z > 0.0 { l.max(r) } else { l.min(r) };
                    let k = z.abs().powi(3);
                    let theta = side * (1.0 - k) + lead * k;
                    (theta * sign).max(0.0) * (0.17 + 0.8 * z.abs())
                })
                .collect();
            let lift = smooth(&lift, 1.0);
            let (ex, ez) = (IDENTITY[0], IDENTITY[2]);
            let first: Vec<Mat3> = d
                .iter()
                .zip(&lift)
                .map(|(d, a)| {
                    let out = mul_mat(&d[HIPS], &axis(ez, x * (-0.045 + 0.11 * a)));
                    mul_mat(&out, &axis(ex, -sign * a * (0.785 + 0.10 * x.abs())))
                })
                .collect();
            let fold = axis(ez, -x * 0.097);
            let second: Vec<Mat3> = first
                .iter()
                .zip(&lift)
                .map(|(t, a)| mul_mat(&mul_mat(t, &axis(ex, sign * 0.22 * a)), &fold))
                .collect();
            for (j, _) in m.par.iter().enumerate().filter(|(_, p)| **p == i as i32) {
                self.rot[j] = Some(second.clone());
            }
            self.rot[i] = Some(first);
        }
    }
}

/// `Bridge.run`: rows of world hips xyz, then a local xyzw per node.
pub fn run(
    m: &Avatar,
    rest: &Rig,
    pose: &Frames,
    clearance: &[[f64; 2]],
) -> Result<Vec<f32>, AjianError> {
    let (p, d, n) = (&pose.p, &pose.d, pose.n());
    let map = joints()
        .into_iter()
        .filter_map(|(k, bone)| Some((k, *m.bones.get(&bone)?)))
        .collect();
    let mut b = Bridge {
        m,
        map,
        rot: vec![None; m.par.len()],
    };
    let a = &rest.t;
    let source = |j: usize| -> Vec<Mat3> { d.iter().map(|d| d[j]).collect() };

    let mut shoes = Vec::new();
    let mut ratio = 0.0;
    for (_, _, l, _) in SIDES {
        let ours = norm(b.bone(l + 1)) + norm(b.bone(l));
        let theirs = norm(sub(a[l + 2], a[l + 1])) + norm(sub(a[l + 1], a[l]));
        ratio += ours / theirs;
        shoes.push(shoe(m, b.map[&(l + 2)], b.map[&(l + 3)])?);
    }
    let r = ratio / 2.0;

    for j in [1, 2, 3, 4, 5, 6, 32, 71, 72, 85, 86] {
        b.set(j, source(j));
    }
    if let Some(&upper) = m.bones.get("upperChest") {
        b.rot[upper] = Some(source(3));
    }

    // The root follows the source's hip sockets; its pivot may sit above them.
    let middle = sub(scaled(add(b.at(69), b.at(83)), 0.5), b.at(HIPS));
    let lift = (0..2)
        .map(|i| -ground(&shoes[i], &IDENTITY, &IDENTITY) - a[SIDES[i].2 + 2][1] * r)
        .sum::<f64>()
        / 2.0;
    let mut root: Vec<Vec3> = (0..n)
        .map(|f| {
            let sockets = scaled(add(p[f][69], p[f][83]), 0.5 * r);
            let at = sub(sockets, mat_vec(&d[f][HIPS], middle));
            [at[0], at[1] + lift, at[2]]
        })
        .collect();

    // Ankles first; the reach of each leg then caps the root height.
    let mut limit: Vec<f64> = root.iter().map(|p| p[1]).collect();
    let mut legs = Vec::new();
    for (i, (_, _, l, _)) in SIDES.into_iter().enumerate() {
        let (thigh, shin) = (norm(b.bone(l)), norm(b.bone(l + 1)));
        let socket = sub(b.at(l), b.at(HIPS));
        let hip: Vec<Vec3> = d.iter().map(|d| mat_vec(&d[HIPS], socket)).collect();
        let (foot, toe) = (source(l + 2), source(l + 3));
        let shift = b.at(l)[0] - a[l][0] * r;
        let mut ankle: Vec<Vec3> = (0..n)
            .map(|f| {
                let at = scaled(p[f][l + 2], r);
                let sole = ground(&shoes[i], &foot[f], &toe[f]);
                [at[0] + shift, clearance[f][i].max(0.0) * r - sole, at[2]]
            })
            .collect();
        let gap: Vec<f64> = clearance.iter().map(|g| g[i] * r).collect();
        stabilize(&mut ankle, &shoes[i], &foot, &toe, &gap);
        let reach = thigh + shin - 0.0016;
        for f in 0..n {
            let x = root[f][0] + hip[f][0] - ankle[f][0];
            let z = root[f][2] + hip[f][2] - ankle[f][2];
            let rise = (reach * reach - (x * x + z * z)).max(0.0).sqrt();
            limit[f] = limit[f].min(ankle[f][1] + rise - hip[f][1]);
        }
        legs.push((l, hip, ankle, thigh, shin));
    }
    // Smooth under the ceiling instead of clamping single knees.
    let mut y = limit.clone();
    for _ in 0..3 {
        y = smooth(&y, 1.35)
            .iter()
            .zip(&limit)
            .map(|(y, l)| l.min(*y))
            .collect();
    }
    for (p, y) in root.iter_mut().zip(y) {
        p[1] = y;
    }

    // `ref` carries the source segment's twist onto the target's rest segment.
    let carry = |b: &Bridge, j: usize| aim(b.bone(j), sub(a[j + 1], a[j]));
    for (l, hip, ankle, thigh, shin) in legs {
        let (upper, lower) = (carry(&b, l)?, carry(&b, l + 1)?);
        let (mut thighs, mut shins) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for f in 0..n {
            let x = add(root[f], hip[f]);
            // The source knee plane holds even when the leg is straight.
            let a1 = sub(p[f][l + 1], p[f][l]);
            let along = unit(sub(p[f][l + 2], p[f][l]));
            let bend = sub(a1, scaled(along, dot3(along, a1)));
            let guess = mat_vec(&aim(along, sub(ankle[f], x))?, unit(bend));
            let k = knee(x, ankle[f], guess, thigh, shin)?;
            for (j, turn, segment, out) in [
                (l, &upper, sub(k, x), &mut thighs),
                (l + 1, &lower, sub(ankle[f], k), &mut shins),
            ] {
                let base = mul_mat(&d[f][j], turn);
                let to = aim(mat_vec(&base, b.bone(j)), segment)?;
                out.push(mul_mat(&to, &base));
            }
        }
        b.set(l, thighs);
        b.set(l + 1, shins);
    }
    for (_, k, _, s) in SIDES {
        for j in [k + 1, k + 2] {
            let turn = carry(&b, j)?;
            b.set(j, d.iter().map(|d| mul_mat(&d[j], &turn)).collect());
        }
        b.hand(d, k + 3, s, rest);
    }
    b.skirt(d);

    // Local rotations, parents first, with quaternion signs continued in time.
    let nodes = m.par.len();
    let (mut world, mut local) = (vec![IDENTITY; nodes], vec![IDENTITY; nodes]);
    let mut last: Vec<[f64; 4]> = vec![[0.0; 4]; nodes];
    let mut out = Vec::with_capacity(n * (3 + 4 * nodes));
    for f in 0..n {
        out.extend(root[f].map(|c| c as f32));
        for &i in &m.order {
            let parent = usize::try_from(m.par[i]).map_or(IDENTITY, |j| world[j]);
            if let Some(turns) = &b.rot[i] {
                world[i] = mul_mat(&turns[f], &m.rest[i]);
                local[i] = mul_mat(&tr(&parent), &world[i]);
                continue;
            }
            local[i] = m.local[i];
            if let Some(&(source, weight)) = m.copy.get(&i) {
                let mut turn = mul_mat(&tr(&m.local[source]), &local[source]);
                if weight != 1.0 {
                    let v = scipy_rot::as_rotvec(quat(turn)?);
                    turn = scipy_rot::as_matrix(scipy_rot::from_rotvec(scaled(v, weight)));
                }
                local[i] = mul_mat(&m.local[i], &turn);
            }
            world[i] = mul_mat(&parent, &local[i]);
        }
        for (local, last) in local.iter().zip(&mut last) {
            let mut q = quat(*local)?;
            if q.iter().zip(&*last).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
                q = q.map(|c| -c);
            }
            *last = q;
            out.extend(q.map(|c| c as f32));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x` put back into the equation, one difference operator at a time.
    #[test]
    fn damped_offsets_solve_the_system() {
        let n = 41;
        let strength: Vec<f64> = (0..n - 1).map(|i| (i % 5) as f64 / 4.0).collect();
        let slide: Vec<[f64; 2]> = (0..n - 1)
            .map(|i| [0.01, (i as f64).sin() * 0.02])
            .collect();
        let x = damped_offsets(&strength, &slide);
        let diff = |v: &[f64]| -> Vec<f64> { v.windows(2).map(|w| w[1] - w[0]).collect() };
        let back = |v: &[f64]| -> Vec<f64> {
            let at = |i: usize| v.get(i).copied().unwrap_or(0.0);
            (0..=v.len())
                .map(|i| if i > 0 { at(i - 1) - at(i) } else { -at(0) })
                .collect()
        };
        for c in 0..2 {
            let x: Vec<f64> = x.iter().map(|r| r[c]).collect();
            let (a, b) = (diff(&x), diff(&diff(&x)));
            let held: Vec<f64> = (0..n - 1)
                .map(|i| strength[i] * (a[i] + slide[i][c]))
                .collect();
            let (first, second, third) = (back(&held), back(&back(&b)), diff(&b));
            let third = back(&back(&back(&third)));
            for i in 0..n {
                let rest = first[i] + 0.035 * second[i] + 0.11 * third[i] + 0.000025 * x[i];
                assert!(rest.abs() < 1e-12, "row {i}: {rest}");
            }
        }
    }
}
