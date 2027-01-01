//! Quarter-turn landing. Model the floor along both incoming and outgoing
//! axes, and project all sole samples after yaw is known.
use super::{clock, envelope, foot, legs, prepare, regulate, Clock};
use crate::{
    format::AjianError,
    linalg::{mv, np_round, Vec3},
    stride::{feet, field, refuse, skill_hike, skills::Response, state::Foot, vectors::*},
};
use serde_json::{json, Value};

struct Floor {
    count: usize,
    rise: f64,
    tread: f64,
    side: f64,
    edge: f64,
    center: f64,
}

impl Floor {
    fn from_clock(c: &Clock, cfg: &Value) -> Self {
        let side = if cfg["turn"] == "left" { -1. } else { 1. };
        let top = c.center[(-c.k[0]) as usize + c.landing];
        Self {
            count: c.n - c.landing,
            rise: field(cfg, "rise", 0.153),
            tread: c.tread,
            side,
            edge: top[0] * side + 0.5 * c.tread + 0.055,
            center: top[2],
        }
    }

    fn ground(&self, x: f64, z: f64) -> f64 {
        let n = self.count as f64;
        let steps = |d: f64| ((d / self.tread).floor() + 1.).clamp(0., n);
        self.rise * steps(z).min(n - steps(self.side * x - self.edge))
    }

    fn clearance(&self, c: &Clock, f: &Foot, i: usize, pad: f64) -> f64 {
        let down = c.pass[i] > c.landing as f64 - 2.5;
        let yaw = ry(f.yaw[i]);
        skill_hike::toe_patches(f.p[i], f.toe[i], 0.)
            .into_iter()
            .map(|patch| {
                let v = mv(&yaw, patch);
                let [x, _, z] = add(f.ank[i], v);
                self.ground(
                    x - if down { self.side * pad } else { 0. },
                    z + if down { 0. } else { pad },
                ) - v[1]
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn project(&self, c: &Clock, f: &mut Foot, side: f64) {
        let mut shift = Vec::with_capacity(c.a.n());
        for (i, (index, u)) in foot::indices(c, side).enumerate() {
            f.ank[i][1] += c.yhop[i];
            let last = c.k[index] - c.n as f64;
            let down = c.k[index] - c.landing as f64;
            let w = smoother(down, -1., 2.) * (1. - smoother(last, 0., 2.));
            let (h, z) = feet::rocker(&c.a.p, f.p[i], f.toe[i]);
            f.p[i] *= 1. - 0.16 * w;
            f.toe[i] *= 1. - 0.16 * w;
            let (new_h, new_z) = feet::rocker(&c.a.p, f.p[i], f.toe[i]);
            f.ank[i] = add(f.ank[i], turned(&ry(f.yaw[i]), 0., new_h - h, new_z - z));
            if last == 0. {
                let blend = smoother(u, -0.76, -0.43) * (1. - smoother(u, 0.44, 0.832));
                let target = (-u).max(0.) * self.rise + new_h + 0.037;
                f.ank[i][1] = mix(f.ank[i][1], target, 0.82 * blend);
            }
            let delta = self.side * f.ank[i][0] - self.edge - (self.count - 1) as f64 * self.tread;
            shift.push(if last == 1. {
                0.009 * softplus((-delta + 0.026) / 0.009)
            } else {
                0.
            });
        }
        // The reference stores relative_pitch as a view of pitch. The
        // contact solver must see the lowered heel before joint_solve.
        if let Some(contact) = &mut f.terrain {
            contact.relative_pitch.copy_from_slice(&f.p);
        }
        for (ank, dx) in f.ank.iter_mut().zip(smooth(&shift, 0.018 * c.a.p.hz)) {
            ank[0] += dx * self.side;
        }
        let danger =
            c.a.col(|i| self.clearance(c, f, i, 0.006) + 0.001 - f.ank[i][1]);
        for (i, lift) in envelope(&danger, c.a.dt, 0.082).into_iter().enumerate() {
            f.ank[i][1] += lift;
            f.ank[i][1] -= c.yhop[i];
        }
    }

    fn props(&self, lo: f64, hi: f64) -> Value {
        let n = self.count as f64;
        let d = self.tread;
        let s = self.side;
        let top = n * self.rise;
        let deck = [0.656, 0.718, 0.688];
        let strip = [0.639, 0.725, 0.664];
        let tint = [0.847, 0.859, 0.789];
        let width = 1.72;
        let mut parts = Vec::new();
        let block = |c: Vec3, size: Vec3, rgb: Vec3| {
            let round = |x| np_round(x, 6);
            json!({"c":c.map(round),"size":size.map(round),"rgb":rgb})
        };
        let platform =
            |p: &mut Vec<Value>, x: f64, z: f64, w: f64, depth: f64, h: f64, color: Vec3| {
                p.push(block([s * x, h - 0.028, z], [w, 0.056, depth], color));
                p.push(block(
                    [s * x, h - 0.058 - 0.5 * self.rise, z],
                    [w - 0.003, self.rise + 0.005, depth - 0.003],
                    deck,
                ));
            };
        platform(&mut parts, 0., lo / 2., width, -lo, 0., tint);
        for j in 1..self.count {
            let h = self.rise * j as f64;
            let z = (j as f64 - 0.5) * d;
            let shade = if j % 2 == 1 {
                [0.813, 0.835, 0.773]
            } else {
                tint
            };
            platform(&mut parts, 0., z, width, d, h, shade);
            parts.push(block(
                [0., h + 0.00053, z - d * 0.5 + 0.027],
                [width - 0.038, 0.001, 0.021],
                strip,
            ));
            let x = self.edge + (n - j as f64 - 0.5) * d;
            platform(&mut parts, x, self.center, d, width, h, shade);
            parts.push(block(
                [s * (x + d * 0.5 - 0.027), h + 0.00053, self.center],
                [0.021, 0.001, width - 0.038],
                strip,
            ));
        }
        let ztop = (n - 1.) * d;
        let zmax = self.center + width * 0.5;
        platform(
            &mut parts,
            (self.edge - width * 0.5) * 0.5,
            (ztop + zmax) * 0.5,
            self.edge + width * 0.5,
            zmax - ztop,
            top,
            tint,
        );
        parts.push(block(
            [0., top + 0.00054, ztop + 0.027],
            [width - 0.038, 0.001, 0.021],
            strip,
        ));
        parts.push(block(
            [s * (self.edge - 0.027), top + 0.00054, self.center],
            [0.021, 0.001, width - 0.038],
            strip,
        ));
        let x0 = self.edge + ztop;
        platform(
            &mut parts,
            0.5 * (hi + x0),
            self.center,
            hi - x0,
            width,
            0.,
            tint,
        );
        json!({"environment":{"shape":"assembly","parameter":1,"parts":parts,"xyz_xyzw":[[0,0,0,0,0,0,1],[0,0,0,0,0,0,1]]}})
    }
}

/// Re-project after the first joint solve has moved the ankles.
pub(super) fn refine(c: &mut Clock, pair: &mut [Foot; 2], r: &mut World, cfg: &Value) {
    let floor = Floor::from_clock(c, cfg);
    for f in pair.iter_mut() {
        let danger =
            c.a.col(|i| floor.clearance(c, f, i, 0.001) - f.ank[i][1] + 0.00077);
        for (ank, lift) in f.ank.iter_mut().zip(envelope(&danger, c.a.dt, 0.047)) {
            ank[1] += lift;
        }
    }
    let hip: Vec<_> = r.iter().map(|frame| frame[1]).collect();
    skill_hike::settle_reach(&mut c.a, pair, &hip);
    feet::solve_legs(&c.a, pair, r);
}

pub(super) fn solve(cfg: &Value) -> Result<Response, AjianError> {
    let n = field(cfg, "highest", 10.) as usize;
    let stride = field(cfg, "stride", 2.) as usize;
    let land = field(cfg, "landing_steps", 6.) as usize;
    let after = field(cfg, "after", 9.) as usize;
    let small = field(cfg, "small_steps", 2.) as usize;
    if !(5..=22).contains(&n)
        || !(1..=2).contains(&stride)
        || !(5..=10).contains(&land)
        || !(2..=3).contains(&small)
        || !(small + 3..=12).contains(&after)
    {
        return refuse("Invalid stair landing dimensions");
    }
    let path = json!({
        "count":n,"tread":cfg["tread"],"rise":cfg["rise"],"skip":stride,
        "period":cfg["period"],"speed":cfg["speed"],"before":cfg["before"],
        "after":land+n+after,"left_lead":n.div_ceil(stride)%2==1,
        "gait":"run","assertive":0.932,"effort":cfg["sprint"],"hz":cfg["hz"],"seed":cfg["seed"]
    });
    let mut c = clock::flight(&path, cfg, true)?;
    let floor = Floor::from_clock(&c, cfg);
    if floor.edge <= 0.86
        || floor.center - 0.86 <= (n - 1) as f64 * floor.tread
        || c.anchor
            .iter()
            .any(|p| (floor.ground(p[0], p[2]) - p[1]).abs() > 0.005)
    {
        return refuse("Landing width cannot support selected path");
    }
    let first = (-c.k[0]) as usize;
    let at = |k: usize| c.times[first + k];
    let mid = c.top + land / 2;
    let turn = if floor.side < 0. {
        "向左转"
    } else {
        "向右转"
    };
    let events = json!([
        ["踏上楼梯", at(1)],
        ["登上平台", at(c.top)],
        [turn, at(mid)],
        ["转入下梯", at(c.landing)],
        ["末级承重", at(c.n)],
        ["拉开步幅", at(c.n + small)],
        ["接回快跑", at(c.n + small + 1)]
    ]);
    let crest = at(mid);
    let props = floor.props(
        c.center[19][2] - 1.64,
        c.center[first + c.n + after][0] * floor.side + 1.74,
    );
    let (v, preload) = prepare(&mut c, &path);
    // Suppress the straight-flight clearance pass. The two-axis floor
    // supplies the actual clearance constraints before and after IK.
    c.levels = vec![-1.];
    let swings = [-1., 1.].map(|side| {
        let mut swing = foot::stair_foot(&c, &v, side);
        floor.project(&c, &mut swing.foot, side);
        swing
    });
    let mut rows = legs::step_rows(&mut c, swings, preload, cfg, "StairAngle")?;
    if c.a.t[c.a.window.clone()]
        .iter()
        .zip(&rows)
        .any(|(t, row)| (*t - crest).abs() < 0.23 && row[1] <= n as f64 * floor.rise + 0.439)
    {
        return refuse("Insufficient clearance above the landing");
    }
    regulate::regulate(&mut rows, &regulate::corner_plan(&c, cfg), cfg)?;
    Ok(Response {
        rows,
        events,
        props,
    })
}

/// Ease the incoming momentum and free ankle around the shortest pass.
/// Retain the scheduled support positions and timestamps.
pub(super) fn drift(
    c: &mut Clock,
    swings: &mut [crate::stride::skill_route::Swing; 2],
    cfg: &Value,
) {
    let highest = field(cfg, "highest", 10.) as usize;
    let link = field(cfg, "short_balance", 1.);
    if c.sign < 0. || field(cfg, "stride", 2.) == 1. || highest.is_multiple_of(2) || link == 0. {
        return;
    }
    let onset = (-c.k[0]) as usize;
    let Some(short) = (onset + 1..=onset + highest.div_ceil(2))
        .min_by(|&i, &j| c.widths[i].total_cmp(&c.widths[j]))
    else {
        return;
    };
    let early = c.times[short - 1];
    let late = c.times[short];
    let dt = late - early;
    if dt <= 0. {
        return;
    }
    let a = &mut c.a;
    let sigma = 0.5 * (dt + field(cfg, "period", 0.254)) * 1.041;
    let predicted = smooth(&a.col(|i| a.root[i][2]), a.p.hz * sigma);
    let left = early - 0.037;
    let right = late + 0.046;
    for (i, z) in predicted.into_iter().enumerate() {
        let ramp = smoother(a.t[i], left - 2.02 * sigma, left)
            * (1. - smoother(a.t[i], right, right + 2.1 * sigma));
        let correction = 0.965 * link * ramp * (z - a.root[i][2]);
        a.root[i][2] += correction;
        a.path[i][2] += correction;
    }
    let free = usize::from(c.foot[short] < 0.);
    let ankle = &mut swings[free].foot.ank;
    let y = a.col(|i| ankle[i][1] + c.yhop[i]);
    let predicted = smooth(&y, a.p.hz * dt * (0.255 * link));
    for (i, height) in predicted.into_iter().enumerate() {
        let ph = c.pass[i] - c.k[short];
        let movement = smoother(ph, -0.916, -0.466) * (1. - smoother(ph, 0.222, 0.524));
        ankle[i][1] += movement * (height - y[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_landings_descend_only_after_the_exit_edge() {
        for side in [-1., 1.] {
            let f = Floor {
                count: 7,
                rise: 0.125,
                tread: 0.25,
                side,
                edge: 1.5,
                center: 3.,
            };
            assert_eq!(f.ground(0., -0.01), 0.);
            assert_eq!(f.ground(0., 0.25), 0.25);
            assert_eq!(f.ground(1.49 * side, 3.), 0.875);
            assert_eq!(f.ground(1.5 * side, 3.), 0.75);
            assert_eq!(f.ground(3. * side, 3.), 0.);
            let props = f.props(-2., 6.);
            assert_eq!(props["environment"]["parts"].as_array().unwrap().len(), 44);
        }
    }
}
