//! `movement/sparse.py` — the sparse encoder: feature normalization, the
//! rhythm-aware dynamic program (`optimize`/`costs`), and the 6.3 card
//! compiler (`comp`). The greedy picker (`select`/`keymap`) has no caller
//! upstream and is not ported.

use crate::assets;
use crate::dense::{serial, Signals};
use crate::format::AjianError;
use crate::linalg::{dot3, unit, Vec3};
use crate::rig;
use std::sync::OnceLock;

pub fn mag3(x: Vec3) -> f64 {
    (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt()
}

/// Input is right/up/forward; features use right/forward/up. Operates on
/// frames of (root, 51 quats).
pub fn normalised(g: &rig::Rig, y_pos: &[[f64; 3]], y_q: &[Vec<[f64; 4]>]) -> Vec<Vec<f64>> {
    let n = y_pos.len();
    let qflat: Vec<[f64; 4]> = y_q.iter().flat_map(|r| r.iter().copied()).collect();
    let frames = rig::unpack(g, y_pos, &qflat);
    let p = &frames.p;
    let swap = |x: [f64; 3]| [x[0], x[2], x[1]];
    let mut out = Vec::with_capacity(n);
    let h0 = add3(
        p[0][1],
        scale3(0.5, add3(sub3(p[0][69], p[0][1]), sub3(p[0][83], p[0][1]))),
    );
    let side = unit({
        let s = swap(sub3(p[0][33], p[0][7]));
        [s[0], s[1], 0.0]
    });
    let front = [-side[1], side[0], 0.0];
    let z = [0.0f64, 0.0, 1.0];
    let arm = 0.5
        * (mag3(sub3(p[0][8], p[0][7]))
            + mag3(sub3(p[0][9], p[0][8]))
            + mag3(sub3(p[0][34], p[0][33]))
            + mag3(sub3(p[0][35], p[0][34])));
    let half_width = |f: usize| scale3(0.5, sub3(p[f][33], p[f][7]));
    let shoulder_scale = (0.293 * arm / mag3(half_width(0))).clamp(0.86, 1.45);
    for f in 0..n {
        let h = add3(
            p[f][1],
            scale3(0.5, add3(sub3(p[f][69], p[f][1]), sub3(p[f][83], p[f][1]))),
        );
        let shoulder = scale3(shoulder_scale, half_width(f));
        let chest_f = sub3(scale3(0.5, add3(p[f][7], p[f][33])), h);
        let headz = [
            frames.d[f][5][0][2],
            frames.d[f][5][1][2],
            frames.d[f][5][2][2],
        ];
        let features: [[f64; 3]; 9] = [
            sub3(p[f][9], p[f][7]),
            sub3(p[f][8], p[f][7]),
            sub3(p[f][35], p[f][33]),
            sub3(p[f][34], p[f][33]),
            sub3(chest_f, shoulder),
            add3(chest_f, shoulder),
            sub3(p[f][5], h),
            scale3(0.39 * arm, headz),
            sub3(h, h0),
        ];
        let mut row = Vec::with_capacity(27);
        for feat in &features {
            let swapped = swap(*feat);
            row.extend([side, front, z].map(|axis| dot3(swapped, axis)));
        }
        for v in row.iter_mut() {
            *v /= arm;
        }
        out.push(row);
    }
    out
}

fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(s: f64, a: Vec3) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// One weight per feature vector (`np.repeat(.., 3)` upstream: x, y and z of a
/// vector share it).
const WEIGHTS: [f32; 9] = [1.0, 0.74, 1.0, 0.74, 0.88, 0.88, 0.9, 1.1, 1.1];

/// `sparse.comp` — compile a sparse card from grid + key poses. `q_flat`
/// carries frames x 204 quat components (51 xyzw quats).
pub fn comp(
    grid: &[usize],
    poses3: &[[f64; 3]],
    q_flat: &[Vec<f64>],
    sec: f64,
) -> Result<serde_json::Value, AjianError> {
    let qpacked: Vec<Vec<[f64; 4]>> = q_flat
        .iter()
        .map(|row| {
            (0..51)
                .map(|c| [row[4 * c], row[4 * c + 1], row[4 * c + 2], row[4 * c + 3]])
                .collect()
        })
        .collect();
    let rig = assets::rig();
    let body = Signals::new(poses3, &qpacked).build()?;
    // values = serial(body.data[grp][:, s:s+n]) per field
    let mut values = serde_json::Map::new();
    for field in &body.fields {
        let span = field.start..field.start + field.width;
        let vals: Vec<Vec<f64>> = body.groups[field.group]
            .rows
            .iter()
            .map(|r| r[span.clone()].to_vec())
            .collect();
        values.insert(field.key.clone(), serde_json::json!(serial(&vals)));
    }
    // Direct shaft directions
    for j in [7usize, 33usize] {
        for k in [j, j + 1] {
            let dir: Vec<Vec<f64>> = (0..body.n)
                .map(|f| unit(sub3(body.p[f][k + 1], body.p[f][k])).to_vec())
                .collect();
            values.insert(format!("dir{}", k), serde_json::json!(serial(&dir)));
        }
    }
    let arm = 0.5
        * (mag3(sub3(body.p[0][8], body.p[0][7]))
            + mag3(sub3(body.p[0][9], body.p[0][8]))
            + mag3(sub3(body.p[0][34], body.p[0][33]))
            + mag3(sub3(body.p[0][35], body.p[0][34])));
    // side=(body.p[33]-body.p[7])[0,[0,2,1]]; side[2]=0
    let side = unit([
        body.p[0][33][0] - body.p[0][7][0],
        body.p[0][33][2] - body.p[0][7][2],
        0.0,
    ]);
    let fwd = [-side[1], side[0], 0.0];
    // toRig = np.stack([side, fwd, [0,0,1]], axis=0)[:, [0,2,1]]
    // stack axis=0 -> rows [side, fwd, z]; then [:, [0,2,1]] swaps columns 1<->2
    let mut basis = [[0.0f64; 3]; 3];
    let rows = [side, fwd, [0.0, 0.0, 1.0]];
    for (r, row) in rows.iter().enumerate() {
        basis[r][0] = row[0];
        basis[r][1] = row[2];
        basis[r][2] = row[1];
    }
    // obs = serial(normalised(g, x)) — x here = the key poses
    let obs = normalised(rig, poses3, &qpacked);
    let u: Vec<f64> = grid.iter().map(|g| *g as f64 / 40.0).collect();
    Ok(serde_json::json!({
        "duration": sec,
        // Python comp(): frames = round(sec*90) + 1.
        "frames": (sec * 90.0).round_ties_even() as u64 + 1,
        "fields": values,
        "obs": serial(&obs),
        "times": u,
        "grid": grid,
        "mu": body.mu_json(),
        "feet": body.feet_json(),
        "arm": arm,
        "basis": serial(&basis.map(|r| r.to_vec())),
    }))
}

const TICKS: usize = 41;
/// Rhythm variants the dynamic program scores side by side.
const LANES: usize = 3;
/// 27 weighted features plus two summed hand-position triples.
const DIM: usize = 33;

/// The quadratic cost of spanning ticks `from..=to` with one segment: per lane
/// a `(to - from + 1)^2` row-major matrix over those ticks.
struct Edge {
    from: usize,
    to: usize,
    weights: [Vec<f32>; LANES],
}

/// `sparse.costs`, computed once per process.
fn costs() -> &'static [Edge] {
    static EDGES: OnceLock<Vec<Edge>> = OnceLock::new();
    EDGES.get_or_init(|| {
        // The matrices depend on the span only.
        let spans: Vec<[Vec<f32>; LANES]> = (2..TICKS).map(|span| span_costs(span + 1)).collect();
        let mut edges = Vec::new();
        for from in 0..TICKS - 1 {
            for to in from + 2..TICKS {
                edges.push(Edge {
                    from,
                    to,
                    weights: spans[to - from - 2].clone(),
                });
            }
        }
        edges
    })
}

fn span_costs(steps: usize) -> [Vec<f32>; LANES] {
    // (ease, velocity penalty, acceleration penalty)
    [(0.25, 1.2, 0.64), (0.89, 3.0, 1.2), (0.53, 5.0, 2.3)].map(|(e, v, r)| {
        let diff = |m: &[Vec<f64>]| -> Vec<Vec<f64>> {
            m.windows(2)
                .map(|w| w[1].iter().zip(&w[0]).map(|(a, b)| a - b).collect())
                .collect()
        };
        // Residual of the eased interpolation between the end ticks.
        let b: Vec<Vec<f64>> = crate::format::unit_linspace(steps)
            .into_iter()
            .enumerate()
            .map(|(t, u)| {
                let w = u + e * u * (1.0 - u) * (2.0 * u - 1.0);
                let mut row = vec![0.0; steps];
                row[t] = 1.0;
                row[0] -= 1.0 - w;
                row[steps - 1] -= w;
                row
            })
            .collect();
        let f = diff(&b);
        let g = diff(&f);
        let gram = |m: &[Vec<f64>], i: usize, j: usize| m.iter().map(|q| q[i] * q[j]).sum::<f64>();
        let mut out = Vec::with_capacity(steps * steps);
        for i in 0..steps {
            for j in 0..steps {
                out.push((gram(&b, i, j) + v * gram(&f, i, j) + r * gram(&g, i, j)) as f32);
            }
        }
        out
    })
}

/// `sparse.optimize` for one clip: the `count` ticks (odd) that minimise the
/// quadratic proxy, one row per lane. `x` is 41 rows of 27 features.
pub fn optimize(x: &[Vec<f64>], count: usize) -> [Vec<usize>; LANES] {
    assert!(
        x.len() == TICKS && count % 2 == 1,
        "41 ticks and an odd key count"
    );
    let mut z = [[0.0f32; DIM]; TICKS];
    for c in 0..27 {
        let mean = x.iter().fold(0.0f32, |s, row| s + row[c] as f32) / TICKS as f32;
        for (out, row) in z.iter_mut().zip(x) {
            out[c] = row[c] as f32 - mean;
        }
    }
    for row in z.iter_mut() {
        let v = *row;
        for c in 0..3 {
            row[27 + c] = v[c] + v[12 + c] + v[24 + c];
            row[30 + c] = v[6 + c] + v[15 + c] + v[24 + c];
        }
        for c in 0..27 {
            row[c] = v[c] * WEIGHTS[c / 3];
        }
    }
    let mut gram = [[0.0f32; TICKS]; TICKS];
    for (out, a) in gram.iter_mut().zip(&z) {
        for (slot, b) in out.iter_mut().zip(&z) {
            *slot = a.iter().zip(b).fold(0.0, |s, (p, q)| p.mul_add(*q, s));
        }
    }
    std::array::from_fn(|lane| {
        let mut cost = [[1e20f32; TICKS]; TICKS];
        for edge in costs() {
            let width = edge.to - edge.from + 1;
            cost[edge.from][edge.to] = edge.weights[lane]
                .chunks_exact(width)
                .zip(&gram[edge.from..])
                .flat_map(|(w, g)| w.iter().zip(&g[edge.from..]))
                .fold(0.0, |s, (w, g)| w.mul_add(*g, s));
        }
        shortest_path(&cost, count)
    })
}

/// The cheapest 0 -> 40 path through exactly `count` ticks; ties keep the
/// earliest predecessor.
fn shortest_path(cost: &[[f32; TICKS]; TICKS], count: usize) -> Vec<usize> {
    let mut best = [1e20f32; TICKS];
    best[0] = 0.0;
    let mut parents = Vec::with_capacity(count - 1);
    for _ in 1..count {
        let mut next = [f32::INFINITY; TICKS];
        let mut parent = [0usize; TICKS];
        for from in 0..TICKS {
            for to in 0..TICKS {
                let total = best[from] + cost[from][to];
                if total < next[to] {
                    next[to] = total;
                    parent[to] = from;
                }
            }
        }
        best = next;
        parents.push(parent);
    }
    let mut path = vec![TICKS - 1];
    for parent in parents.iter().rev() {
        path.push(parent[path[path.len() - 1]]);
    }
    path.reverse();
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimize_spans_the_clip_with_legal_gaps() {
        let x: Vec<Vec<f64>> = (0..TICKS)
            .map(|t| (0..27).map(|c| (t as f64 * 0.2 + c as f64).sin()).collect())
            .collect();
        for count in [7, 13, 21] {
            for path in optimize(&x, count) {
                assert_eq!((path.len(), path[0], path[count - 1]), (count, 0, 40));
                assert!(path.windows(2).all(|w| w[1] - w[0] >= 2));
            }
        }
    }
}
