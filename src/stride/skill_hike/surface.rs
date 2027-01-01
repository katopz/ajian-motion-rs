use super::*;
use crate::rng::Generator;
use crate::scipy_interp::Pchip;
use serde::Deserialize;

struct Curve(Option<(Pchip, f64, f64)>);
impl Curve {
    fn new(cfg: &Value, key: &str) -> Result<Self, AjianError> {
        let points = skill_walk::profile(cfg, key)?;
        if points.is_empty() {
            return Ok(Self(None));
        }
        let (x, y): (Col, Col) = points.iter().map(|p| (p[0], p[1])).unzip();
        Ok(Self(Some((Pchip::new(&x, &y), x[0], x[x.len() - 1]))))
    }

    fn at(&self, z: f64) -> f64 {
        self.0
            .as_ref()
            .map_or(0., |(f, lo, hi)| f.eval(z.clamp(*lo, *hi)))
    }
}

pub(super) struct Surface {
    profile: Curve,
    lane: Curve,
    cross: Curve,
    rough: f64,
    length: f64,
    ridges: Vec<[f64; 5]>,
    phases: [f64; 5],
}

impl Surface {
    pub fn new(cfg: &Value, seed: u64, length: f64) -> Result<Self, AjianError> {
        let mut rng = Generator::from_seed(seed + 2001);
        let ridges = cfg
            .get("ridges")
            .map(Vec::<[f64; 5]>::deserialize)
            .transpose()
            .map_err(|_| AjianError::Message("Expected five values per ridge".into()))?
            .unwrap_or_default();
        if ridges.iter().any(|r| r[2] == 0. || r[3] == 0.) {
            return refuse("Ridge widths must be nonzero");
        }
        Ok(Self {
            profile: Curve::new(cfg, "profile")?,
            lane: Curve::new(cfg, "lane")?,
            cross: Curve::new(cfg, "camber")?,
            rough: bounded(field(cfg, "rough", 0.), 0., 0.126, "rough")?,
            length,
            ridges,
            phases: std::array::from_fn(|_| rng.uniform(-PI, PI)),
        })
    }
    pub fn center(&self, z: f64) -> f64 {
        self.lane.at(z)
    }
    pub fn height(&self, [x, _, z]: Vec3) -> f64 {
        let mut y =
            self.profile.at(z) + 0.66 * self.cross.at(z) * ((x - self.center(z)) / 0.66).tanh();
        if self.rough != 0. {
            let [a, b, c, d, e] = self.phases;
            let z0 = z + 0.044 * (x * 5.7 + d).sin();
            let k = self.rough
                * ease(z, 0.15, 1.12)
                * (1. - ease(z, self.length - 1.32, self.length - 0.13));
            y += k
                * (0.453 * (3.58 * z + 1.92 * x + a).sin()
                    + 0.34 * (7.06 * z0 - 4.23 * x + b).sin()
                    + 0.29 * (10.23 * x + 3.1 * z0 + c).sin() * (4.21 * z0 + d).cos()
                    + 0.13 * (11.69 * z0 + 6.82 * x + e).sin());
        }
        for &[rx, rz, wx, wz, v] in &self.ridges {
            let dist = ((x - rx) / wx).powi(2) + ((z - rz) / wz).powi(2);
            y += v * (-0.78 * dist.powf(1.38)).exp();
        }
        y
    }
    pub fn camber(&self, [x, _, z]: Vec3, heading: f64) -> f64 {
        let dx = (self.height([x + 0.12, 0., z]) - self.height([x - 0.12, 0., z])) / 0.24;
        let dz = (self.height([x, 0., z + 0.12]) - self.height([x, 0., z - 0.12])) / 0.24;
        dx * heading.cos() - dz * heading.sin()
    }

    /// Fit the supporting plane across the whole sole, including both edges.
    pub fn slope(&self, at: Vec3, yaw: f64) -> (f64, f64, f64) {
        let fwd = [-0.047, 0.020, 0.102, 0.137];
        let mean = fwd.iter().sum::<f64>() / 4.;
        let rot = ry(yaw);
        let points: [(f64, f64, f64); 8] = std::array::from_fn(|i| {
            let x = if i % 2 == 0 { -0.026 } else { 0.026 };
            let z = fwd[i / 2];
            (x, z - mean, self.height(add(at, mv(&rot, [x, 0., z]))))
        });
        let mean_y = points.iter().map(|p| p.2).sum::<f64>() / 8.;
        let mut dx = 0.;
        let mut dz = 0.;
        let mut zz = 0.;
        for (x, z, y) in points {
            dx += (y - mean_y) * x;
            dz += (y - mean_y) * z;
            zz += z * z;
        }
        dx /= 8. * 0.026 * 0.026;
        dz /= zz;
        let err = points
            .iter()
            .map(|&(x, z, y)| (y - mean_y - dz * z - dx * x).abs())
            .fold(0., f64::max);
        (dz, dx, err)
    }
    pub fn need_y(&self, ank: Vec3, yaw: f64, p: f64, toe: f64, roll: f64) -> f64 {
        let rot = ry(yaw);
        let gap = toe_patches(p, toe, roll).map(|v| {
            let point = mv(&rot, v);
            point[1] - self.height(add(ank, point))
        });
        0.00064 - feet::smoother_min(&gap, 0.0016)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn uphill_plane_rotates_into_lateral_support() {
        let cfg = json!({"profile": [[0,0],[4,1]]});
        let surface = Surface::new(&cfg, 1, 4.).unwrap();
        let p = [0., 0., 2.];
        let (forward, side, error) = surface.slope(p, 0.);
        assert!((forward - 0.25).abs() < 1e-12 && side.abs() < 1e-12 && error < 1e-12);
        let (forward, side, error) = surface.slope(p, PI / 2.);
        assert!(forward.abs() < 1e-12 && (side + 0.25).abs() < 1e-12 && error < 1e-12);
    }

    #[test]
    fn supporting_plane_clears_every_sole_patch() {
        let cfg = json!({"profile":[[0,0],[4,-1]],"rough":0.06,"camber":[[0,0.2],[4,-0.1]]});
        let surface = Surface::new(&cfg, 244, 4.).unwrap();
        let at = [0.03, 0., 1.2];
        let y = surface.need_y(at, 0.4, 0.2, 0.15, -0.1);
        for patch in toe_patches(0.2, 0.15, -0.1) {
            let point = add(at, mv(&ry(0.4), patch));
            assert!(point[1] + y >= surface.height(point));
        }
    }
}
