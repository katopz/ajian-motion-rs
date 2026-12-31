//! `movement/dense.py` — the signal layer (`Signals`), the time warp
//! (`phases`), and the drive fitter (`estimate`). Only `Signals` feeds the
//! CLI-observable path (sparse cards consume its extraction); `estimate`
//! backs the library-only `fit_dense`.

use crate::assets;
use crate::format::AjianError;
use crate::linalg::{
    mat_vec, median_axis0, mul_mat, mul_mat_bt, np_round, np_sum, solve, svd_jacobi, tr, unit,
    unwrap_axis0, Mat3, NumpyTrig, Vec3,
};
use crate::rig;
use crate::scipy_interp::bspline_basis_row;
use crate::scipy_rot;
use crate::sparse::mag3;

pub fn serial(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    x.iter()
        .map(|r| r.iter().map(|v| np_round(*v, 9)).collect())
        .collect()
}

pub fn serial1(x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| np_round(*v, 9)).collect()
}

/// `dense.skeleton` — ids, parents, bind quats (identity), rest offsets.
pub fn skeleton() -> serde_json::Value {
    let rig = assets::rig();
    let bind: Vec<Vec<f64>> = rig.ids.iter().map(|_| vec![0.0, 0.0, 0.0, 1.0]).collect();
    let rest: Vec<Vec<f64>> = rig.ids.iter().map(|&i| rig.t[i].to_vec()).collect();
    serde_json::json!({
        "ids": rig.ids.iter().map(|i| *i as u64).collect::<Vec<_>>(),
        "parent": rig.ids.iter().map(|&i| rig.par[i]).collect::<Vec<_>>(),
        "bind": bind,
        "rest": rest,
    })
}

pub fn proper_mean(d: &[Mat3]) -> Mat3 {
    let quats: Vec<[f64; 4]> = d.iter().map(|m| scipy_rot::from_matrix(*m)).collect();
    scipy_rot::as_matrix(scipy_rot::mean_quats(&quats))
}

/// Mean rotation and the per-frame residual rotation vectors.
fn rotation_center(d: &[Mat3]) -> Result<([f64; 4], Vec<Vec<f64>>), AjianError> {
    let a = proper_mean(d);
    let mut r: Vec<Vec<f64>> = Vec::with_capacity(d.len());
    for m in d {
        let q = scipy_rot::from_matrix(mul_mat_bt(m, &a));
        r.push(scipy_rot::as_rotvec(q).to_vec());
    }
    // `!(all <)`: a NaN residual is refused too, as upstream's comparison does.
    if !r.iter().all(|v| mag3([v[0], v[1], v[2]]) < 3.13) {
        return Err(AjianError::Assertion);
    }
    Ok((scipy_rot::from_matrix(a), r))
}

/// Mean rotation and the unwrapped twist about the anatomical shaft `v`.
fn axial(d: &[Mat3], v: Vec3) -> Result<([f64; 4], Vec<f64>), AjianError> {
    let a = proper_mean(d);
    let u = mat_vec(&a, unit(v));
    let q: Vec<[f64; 4]> = d
        .iter()
        .map(|m| scipy_rot::from_matrix(mul_mat_bt(m, &a)))
        .collect();
    let mut t: Vec<f64> = q
        .iter()
        .map(|qq| {
            let x = qq[0] * u[0] + qq[1] * u[1] + qq[2] * u[2];
            2.0 * x.atan2(qq[3])
        })
        .collect();
    unwrap_axis0(&mut t);
    let mean = np_sum(&t) / t.len() as f64;
    let shift =
        (mean / (std::f64::consts::PI * 2.0)).round_ties_even() * std::f64::consts::PI * 2.0;
    for tv in t.iter_mut() {
        *tv -= shift;
    }
    let resolvable = q.iter().all(|qq| {
        let x = qq[0] * u[0] + qq[1] * u[1] + qq[2] * u[2];
        qq[3].hypot(x) > 0.08
    });
    if !resolvable {
        return Err(AjianError::Assertion);
    }
    Ok((scipy_rot::from_matrix(a), t))
}

#[derive(Clone)]
pub struct FeetCard {
    pub anchor: Vec<f64>,
    pub foot: [f64; 4],
    pub toe: [f64; 4],
}

/// One solver block: its name, per-column weights and per-frame rows.
pub struct Group {
    pub name: &'static str,
    pub w: Vec<f64>,
    pub rows: Vec<Vec<f64>>,
}

/// Where a named signal lives: columns `start..start + width` of a group.
pub struct Field {
    pub key: String,
    pub group: usize,
    pub start: usize,
    pub width: usize,
}

/// Aggregated solver inputs over the input frames. Every list keeps the
/// upstream insertion order, which is also the serialized key order.
pub struct Signals {
    pub n: usize,
    pub p: Vec<[Vec3; 87]>,
    pub d: Vec<[Mat3; 87]>,
    pub groups: Vec<Group>,
    pub fields: Vec<Field>,
    pub mu: Vec<(usize, Vec<f64>)>,
    pub feet: Vec<(usize, FeetCard)>,
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

impl Signals {
    pub fn new(x: &[[f64; 3]], q: &[Vec<[f64; 4]>]) -> Self {
        let rig = assets::rig();
        let qflat: Vec<[f64; 4]> = q.iter().flat_map(|r| r.iter().copied()).collect();
        let frames = rig::unpack(rig, x, &qflat);
        let n = frames.n();
        Signals {
            n,
            p: frames.p,
            d: frames.d,
            groups: Vec::new(),
            fields: Vec::new(),
            mu: Vec::new(),
            feet: Vec::new(),
        }
    }

    fn push(&mut self, name: &'static str, key: String, a: &[Vec<f64>], weight: f64) {
        let group = self
            .groups
            .iter()
            .position(|g| g.name == name)
            .unwrap_or_else(|| {
                self.groups.push(Group {
                    name,
                    w: Vec::new(),
                    rows: vec![Vec::new(); self.n],
                });
                self.groups.len() - 1
            });
        let block = &mut self.groups[group];
        let (start, width) = (block.w.len(), a[0].len());
        block.w.resize(start + width, weight);
        for (row, add) in block.rows.iter_mut().zip(a) {
            row.extend_from_slice(add);
        }
        self.fields.push(Field {
            key,
            group,
            start,
            width,
        });
    }

    fn rot(
        &mut self,
        group: &'static str,
        j: usize,
        weight: f64,
        local: bool,
    ) -> Result<(), AjianError> {
        let rig = assets::rig();
        let duse: Vec<Mat3> = if local {
            let h = rig.par[j] as usize;
            (0..self.n)
                .map(|f| mul_mat(&tr(&self.d[f][h]), &self.d[f][j]))
                .collect()
        } else {
            (0..self.n).map(|f| self.d[f][j]).collect()
        };
        let (zero, r) = rotation_center(&duse)?;
        self.mu.push((j, serial1(&zero)));
        self.push(group, format!("o{j}"), &r, weight);
        Ok(())
    }

    fn twist(&mut self, group: &'static str, j: usize, weight: f64) -> Result<(), AjianError> {
        let rig = assets::rig();
        let dcol: Vec<Mat3> = (0..self.n).map(|f| self.d[f][j]).collect();
        let (zero, a) = axial(&dcol, rig::vec(rig, j + 1))?;
        self.mu.push((j, serial1(&zero)));
        self.push(
            group,
            format!("r{j}"),
            &a.iter().map(|v| vec![*v]).collect::<Vec<_>>(),
            weight,
        );
        Ok(())
    }

    /// `Signals.build` — full extraction with the planted-foot check.
    pub fn build(mut self) -> Result<Self, AjianError> {
        let rig = assets::rig();
        let pelvis: Vec<Vec<f64>> = (0..self.n).map(|f| self.p[f][1].to_vec()).collect();
        self.push("body", "pelvis".into(), &pelvis, 2.8);
        for (j, w) in [(1usize, 0.34), (2, 0.32), (3, 0.52), (4, 0.22), (5, 0.28)] {
            self.rot("body", j, w, false)?;
        }
        for (arm, leg) in [(7usize, 69usize), (33, 83)] {
            let (group_arm, group_hand) = if arm == 7 {
                ("arm7", "hand7")
            } else {
                ("arm33", "hand33")
            };
            let group_support = "support";
            let elbow = arm + 1;
            let wrist = arm + 2;
            let c = arm - 1;
            let ankle = leg + 2;
            // Snapshot: `push` borrows self mutably below.
            let p_snap = self.p.clone();
            let sub = |f: usize, a: usize, b: usize| sub3(p_snap[f][a], p_snap[f][b]);
            let shoulder: Vec<Vec<f64>> = (0..self.n).map(|f| sub(f, arm, c).to_vec()).collect();
            self.push(group_arm, format!("shoulder{c}"), &shoulder, 1.6);
            let reach: Vec<Vec<f64>> = (0..self.n).map(|f| sub(f, wrist, arm).to_vec()).collect();
            self.push(group_arm, format!("reach{arm}"), &reach, 1.65);
            let guide: Vec<Vec<f64>> = (0..self.n).map(|f| sub(f, elbow, arm).to_vec()).collect();
            self.push(group_arm, format!("guide{arm}"), &guide, 1.14);
            let bend: Vec<Vec<f64>> = (0..self.n)
                .map(|f| vec![rig::flex(&self.p[f], elbow) * rig::RAD])
                .collect();
            self.push(group_arm, format!("bend{arm}"), &bend, 0.087);
            for (j, w) in [(c, 0.045), (arm, 0.06), (elbow, 0.052)] {
                self.twist(group_arm, j, w)?;
            }
            self.rot(group_arm, wrist, 0.115, true)?;
            for finger in wrist + 1..wrist + 16 {
                self.rot(group_hand, finger, 0.028, true)?;
            }
            let mut max_ptp = 0.0f64;
            for cc in 0..3 {
                let col: Vec<f64> = (0..self.n).map(|f| self.p[f][ankle][cc]).collect();
                let mx = col.iter().copied().fold(f64::MIN, f64::max);
                let mn = col.iter().copied().fold(f64::MAX, f64::min);
                max_ptp = max_ptp.max(mx - mn);
            }
            if max_ptp > 0.052 {
                return Err(AjianError::MovingSupport);
            }
            let footm: Vec<Mat3> = (0..self.n).map(|f| self.d[f][ankle]).collect();
            let toem: Vec<Mat3> = (0..self.n).map(|f| self.d[f][ankle + 1]).collect();
            let foot_mean = proper_mean(&footm);
            let toe_mean = proper_mean(&toem);
            let heel = mat_vec(&foot_mean, [0.0, -rig.t[ankle][1] + 0.002, -0.028]);
            let ball = add3(
                mat_vec(&foot_mean, rig::vec(rig, ankle + 1)),
                mat_vec(&toe_mean, [0.0, -rig.t[ankle + 1][1] + 0.002, 0.012]),
            );
            let frames_center: Vec<Vec<f64>> =
                (0..self.n).map(|f| self.p[f][ankle].to_vec()).collect();
            let mut foot_center = median_axis0(&frames_center);
            foot_center[1] = -heel[1].min(ball[1]) + 0.001;
            let foot_q = scipy_rot::from_matrix(foot_mean);
            let toe_q = scipy_rot::from_matrix(toe_mean);
            self.feet.push((
                leg,
                FeetCard {
                    anchor: serial1(&foot_center),
                    foot: serial1(&foot_q).try_into().unwrap(),
                    toe: serial1(&toe_q).try_into().unwrap(),
                },
            ));
            let guide_leg: Vec<Vec<f64>> =
                (0..self.n).map(|f| sub(f, leg + 1, leg).to_vec()).collect();
            self.push(group_support, format!("guide{leg}"), &guide_leg, 0.94);
            let bend_leg: Vec<Vec<f64>> = (0..self.n)
                .map(|f| vec![rig::flex(&self.p[f], leg + 1) * rig::RAD])
                .collect();
            self.push(group_support, format!("bend{leg}"), &bend_leg, 0.19);
            for j in [leg, leg + 1] {
                self.twist(group_support, j, 0.04)?;
            }
        }
        Ok(self)
    }

    pub fn mu_json(&self) -> serde_json::Value {
        self.mu
            .iter()
            .map(|(j, v)| (j.to_string(), serde_json::json!(v)))
            .collect()
    }

    pub fn feet_json(&self) -> serde_json::Value {
        self.feet
            .iter()
            .map(|(leg, card)| (leg.to_string(), card.to_json()))
            .collect()
    }
}

impl FeetCard {
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "anchor": self.anchor,
            "foot": self.foot.to_vec(),
            "toe": self.toe.to_vec(),
        })
    }
}

/// `dense.Setting`.
#[derive(Clone, Copy)]
pub struct Setting {
    pub rank: usize,
    pub knots: f64,
    pub penalty: f64,
    pub adapt: f64,
    pub fingers: usize,
}

pub fn settings(name: &str) -> Setting {
    match name {
        "simple" => Setting {
            rank: 3,
            knots: 2.3,
            penalty: 0.010,
            adapt: 0.0,
            fingers: 1,
        },
        "main" => Setting {
            rank: 9,
            knots: 7.4,
            penalty: 0.004,
            adapt: 0.19,
            fingers: 5,
        },
        _ => panic!("unknown setting {name}"),
    }
}

/// `np.gradient(y, t, axis=0)`: central differences, second order also when
/// rounding leaves the time steps unequal.
fn gradient_time(y: &[Vec<f64>], t: &[f64]) -> Vec<Vec<f64>> {
    let m = y.len();
    let h: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let uniform = h.iter().all(|d| *d == h[0]);
    (0..m)
        .map(|i| {
            let slope = |a: usize, b: usize, d: f64| -> Vec<f64> {
                y[b].iter().zip(&y[a]).map(|(p, q)| (p - q) / d).collect()
            };
            if i == 0 {
                return slope(0, 1, h[0]);
            }
            if i == m - 1 {
                return slope(m - 2, m - 1, h[m - 2]);
            }
            if uniform {
                return slope(i - 1, i + 1, 2.0 * h[0]);
            }
            let (l, r) = (h[i - 1], h[i]);
            let (a, b, c) = (-r / (l * (l + r)), (r - l) / (l * r), l / (r * (l + r)));
            (0..y[i].len())
                .map(|j| a * y[i - 1][j] + b * y[i][j] + c * y[i + 1][j])
                .collect()
        })
        .collect()
}

/// `dense.phases` — analytic time warp with a bounded derivative.
pub fn phases(y: &[Vec<f64>], t: &[f64], amount: f64) -> Result<(Vec<f64>, Vec<f64>), AjianError> {
    let m = y.len();
    let u: Vec<f64> = t.iter().map(|ti| ti / t[t.len() - 1]).collect();
    let n = ((t[t.len() - 1] * 3.2) as i32).max(3) as usize;
    if amount == 0.0 {
        return Ok((Vec::new(), u));
    }
    let vel = gradient_time(y, t);
    let acc = gradient_time(&vel, t);
    let vn: Vec<f64> = vel
        .iter()
        .map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let an: Vec<f64> = acc
        .iter()
        .map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let vmean = vn.iter().sum::<f64>() / m as f64;
    let amean = an.iter().sum::<f64>() / m as f64;
    let s: Vec<f64> = (0..m)
        .map(|i| (0.5 * vn[i] / (1e-8 + vmean) + 0.5 * an[i] / (1e-8 + amean) + 0.04).sqrt())
        .collect();
    let smean = s.iter().sum::<f64>() / m as f64;
    let du: Vec<f64> = (0..m).map(|i| (s[i] / smean - 1.0) * amount).collect();
    let big_i: Vec<f64> = (1..=n).map(|k| std::f64::consts::PI * k as f64).collect();
    let cz: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..n).map(|k| (u[i] * big_i[k]).np_cos()).collect())
        .collect();
    let mut ata = vec![vec![0.0f64; n]; n];
    for r in 0..n {
        for c in 0..n {
            ata[r][c] = (0..m).map(|i| cz[i][r] * cz[i][c]).sum::<f64>();
        }
    }
    for k in 0..n {
        let ratio = big_i[k] / big_i[n - 1];
        ata[k][k] += 1.0 + 0.7 * ratio.powf(4.0);
    }
    let rhs: Vec<f64> = (0..n)
        .map(|k| (0..m).map(|i| cz[i][k] * du[i]).sum())
        .collect();
    let q = solve(&ata, &rhs);
    let mut y0_min = f64::INFINITY;
    let mut y0_max = f64::NEG_INFINITY;
    for i in 0..320 {
        let frac = i as f64 / 319.0;
        let mut acc = 0.0;
        for k in 0..n {
            acc += (frac * big_i[k]).np_cos() * q[k];
        }
        y0_min = y0_min.min(acc);
        y0_max = y0_max.max(acc);
    }
    let denom = 1.0f64.max(-y0_min / 0.48).max(y0_max / 1.0);
    let q: Vec<f64> = q.iter().map(|v| v / denom).collect();
    let mut z = vec![0.0f64; m];
    for i in 0..m {
        let mut acc = 0.0;
        for k in 0..n {
            acc += (u[i] * big_i[k]).np_sin() * (q[k] / big_i[k]);
        }
        z[i] = u[i] + acc;
    }
    if !z.windows(2).all(|w| w[1] > w[0]) {
        return Err(AjianError::Assertion);
    }
    let z: Vec<f64> = z.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    Ok((serial1(&q), z))
}

/// `dense.estimate` — the per-group drive fit. A drive and its vector may both
/// be negated relative to upstream: that sign is LAPACK's arbitrary choice.
pub fn estimate(f: &Signals, seconds: f64, opt: Setting) -> Result<serde_json::Value, AjianError> {
    let t: Vec<f64> = (0..f.n)
        .map(|i| seconds * i as f64 / (f.n - 1) as f64)
        .collect();
    let mut total: Vec<Vec<f64>> = vec![Vec::new(); f.n];
    for group in &f.groups {
        for (out, row) in total.iter_mut().zip(&group.rows) {
            out.extend(row.iter().zip(&group.w).map(|(v, w)| v * w));
        }
    }
    let (warp, x) = phases(&total, &t, opt.adapt)?;
    let mut sets = serde_json::Map::new();
    for Group {
        name,
        w: wv,
        rows: y,
    } in &f.groups
    {
        let width = wv.len();
        let hand = name.starts_with("hand");
        let mut center = vec![0.0f64; width];
        for row in y.iter() {
            for (c, v) in row.iter().enumerate() {
                center[c] += v;
            }
        }
        for c in center.iter_mut() {
            *c /= y.len() as f64;
        }
        let a: Vec<Vec<f64>> = y
            .iter()
            .map(|row| (0..width).map(|c| (row[c] - center[c]) * wv[c]).collect())
            .collect();
        let (uu, s, r) = svd_jacobi(&a);
        let thresh = (s[0] * 0.004).max(6.0e-4);
        let count = s.iter().filter(|&&v| v > thresh).count();
        let rank = count.min(if hand { opt.fingers } else { opt.rank });
        let kn = (t[t.len() - 1] * opt.knots * (if hand { 0.74 } else { 1.0 })).round_ties_even()
            as usize
            + 3;
        let kn = kn.max(5);
        let b: Vec<Vec<f64>> = x.iter().map(|xi| bspline_basis_row(kn, *xi)).collect();
        let mut l = vec![vec![0.0f64; kn]; kn - 2];
        for (i, row) in l.iter_mut().enumerate() {
            row[i] = 1.0;
            row[i + 1] = -2.0;
            row[i + 2] = 1.0;
        }
        let mut signal = vec![vec![0.0f64; rank]; f.n];
        for (i, srow) in signal.iter_mut().enumerate() {
            for (k, slot) in srow.iter_mut().enumerate() {
                *slot = uu[i][k] * s[k];
            }
        }
        let mut sec = vec![vec![0.0f64; rank]; f.n - 1];
        for i in 0..f.n - 1 {
            let dx = x[i + 1] - x[i];
            for (k, slot) in sec[i].iter_mut().enumerate() {
                *slot = (signal[i + 1][k] - signal[i][k]) / dx;
            }
        }
        let limiter = |v: f64, w2: f64| -> f64 {
            if v == 0.0 {
                return 0.0;
            }
            v.signum() * v.abs().min(0.0f64.max(v.signum() * (v + 0.5 * (v - w2))))
        };
        let mut edge = vec![vec![0.0f64; rank]; 2];
        for k in 0..rank {
            edge[0][k] = limiter(sec[0][k], sec[1][k]) / (3.0 * (kn - 3) as f64);
            edge[1][k] = limiter(sec[f.n - 2][k], sec[f.n - 3][k]) / (3.0 * (kn - 3) as f64);
        }
        let mut ends = vec![vec![0.0f64; kn]; 2];
        ends[0][0] = -1.0;
        ends[0][1] = 1.0;
        ends[1][kn - 2] = -1.0;
        ends[1][kn - 1] = 1.0;
        let mut q = vec![vec![0.0f64; kn]; kn];
        for r_i in 0..kn {
            for c_i in 0..kn {
                q[r_i][c_i] = (0..f.n).map(|i| b[i][r_i] * b[i][c_i]).sum::<f64>()
                    + opt.penalty * (0..kn - 2).map(|i| l[i][r_i] * l[i][c_i]).sum::<f64>();
            }
        }
        for (k, row) in q.iter_mut().enumerate() {
            row[k] += 1e-9;
        }
        for r_i in 0..kn {
            for c_i in 0..kn {
                q[r_i][c_i] += 1.5 * (ends[0][r_i] * ends[0][c_i] + ends[1][r_i] * ends[1][c_i]);
            }
        }
        let mut coefs = vec![vec![0.0f64; rank]; kn];
        for k in 0..rank {
            let rhs_k: Vec<f64> = (0..kn)
                .map(|r_i| {
                    (0..f.n).map(|i| b[i][r_i] * signal[i][k]).sum::<f64>()
                        + 1.5 * (ends[0][r_i] * edge[0][k] + ends[1][r_i] * edge[1][k])
                })
                .collect();
            let sol = solve(&q, &rhs_k);
            for (r_i, slot) in coefs.iter_mut().enumerate() {
                slot[k] = sol[r_i];
            }
        }
        let vectors: Vec<Vec<f64>> = (0..rank)
            .map(|k| (0..width).map(|c| r[k][c] / wv[c]).collect())
            .collect();
        let gain: Vec<Vec<f64>> = (0..rank)
            .map(|k| (0..kn).map(|i| coefs[i][k]).collect())
            .collect();
        sets.insert(
            name.to_string(),
            serde_json::json!({
                "center": serial1(&center),
                "vectors": serial(&vectors),
                "gain": serial(&gain),
            }),
        );
    }
    let fields: serde_json::Value = f
        .fields
        .iter()
        .map(|x| {
            (
                x.key.clone(),
                serde_json::json!([f.groups[x.group].name, x.start, x.width]),
            )
        })
        .collect();
    Ok(serde_json::json!({
        "duration": seconds,
        "frames": (seconds * 90.0).round_ties_even() as u64 + 1,
        "feet": f.feet_json(),
        "mu": f.mu_json(),
        "fields": fields,
        "warp": warp,
        "sets": sets,
    }))
}
