//! A bounded Hermite path joins the incoming and outgoing root velocities.
use super::*;

fn hermite(x: f64, points: &[(f64, f64, f64)]) -> f64 {
    let i = points
        .partition_point(|p| p.0 <= x)
        .clamp(1, points.len() - 1);
    let (a, u, du) = points[i - 1];
    let (b, v, dv) = points[i];
    let span = b - a;
    let w = (x.clamp(a, b) - a) / span;
    mix(u, v, w * w * (3. - 2. * w)) + span * w * (1. - w) * ((1. - w) * du - w * dv)
}
impl Turn {
    pub(super) fn continuous_path(&self, root: &mut [Vec3]) {
        let t = &self.t;
        let crest = 0.143;
        let top = self.here[2] - self.tread * if self.double { 0.646 } else { 0.607 };
        let q: Col = root.iter().map(|p| p[2]).collect();
        let speed = gradient(&q, t);
        let a = nearest(t, -0.433);
        let b = nearest(t, 0.635);
        let first = t[a];
        let last = t[b];
        let v = speed[a]
            .max(0.20)
            .min(2.55 * (top - q[a]) / (crest - first));
        let out = speed[b]
            .max(-2.43 * (top - q[b]) / (last - crest))
            .min(-0.39);
        let mut z = q.clone();
        for (i, &x) in t.iter().enumerate() {
            if !self.double {
                let approach = hermite(x, &[(first, q[a], v), (crest, top, 0.)]);
                z[i] = mix(
                    z[i],
                    approach,
                    pulse(x, first - 0.016, first + 0.117, 0.13, 0.187),
                );
            }
            let after = hermite(x, &[(crest, top, 0.), (last, q[b], out)]);
            z[i] = mix(z[i], after, pulse(x, 0.119, 0.182, 0.538, 0.634));
        }
        let path = smooth(&z, 0.029 * self.hz);
        for (i, &x) in t.iter().enumerate() {
            root[i][2] = mix(z[i], path[i], 0.67 * pulse(x, -0.49, -0.396, 0.581, 0.709));
        }
    }
    pub(super) fn finish_clock(&self, root: &mut [Vec3], brake: f64) {
        let t = &self.t;
        let q: Col = root.iter().map(|p| p[2]).collect();
        let speed = gradient(&q, t);
        let crest = 0.121;
        let j = nearest(t, 0.664);
        let k = nearest(t, -0.346);
        let first = t[k];
        let start = q[k];
        let stop = self.here[2] - self.tread * if self.double { 0.509 } else { 0.552 };
        let rate = (stop - start) / (crest - first);
        let slope = limit(
            speed[j],
            -2.13 * (stop - q[j]) / (t[j] - crest),
            -0.57,
            0.092,
        );
        let lead = -0.125;
        let offset = (start + 0.143).max(stop - 0.213_f64.min(0.304 * (stop - start)));
        let curve: Col = t
            .iter()
            .map(|&x| {
                let u = if self.double {
                    hermite(
                        x,
                        &[
                            (first, start, speed[k].min(2.392 * rate)),
                            (
                                lead,
                                offset,
                                (rate * 1.281).min(0.927 * 2. * (stop - offset) / (crest - lead)),
                            ),
                            (crest, stop, 0.),
                        ],
                    )
                } else {
                    hermite(
                        x,
                        &[
                            (first, start, speed[k].min(1.865 * rate)),
                            (crest, stop, 0.),
                        ],
                    )
                };
                let v = hermite(x, &[(crest, stop, 0.), (t[j], q[j], slope)]);
                mix(u, v, smoother(x, crest - 0.04, crest + 0.04))
            })
            .collect();
        let curve = smooth(&curve, 0.028 * self.hz);
        let one = if self.double { 0. } else { 0.014 };
        let h = self.rise;
        let low = knot(
            t,
            &[
                (-0.28, 0.569 + one),
                (-0.132, 0.625 + one),
                (0.012, 0.584 + one),
                (0.106, 0.557),
                (0.282, 0.595),
                (0.38, 0.777 - h),
                (0.493, 0.76 - h),
                (0.571, 0.88 - 1.812 * h),
                (0.705, 0.828 - 2.02 * h),
            ],
            0.049 * self.hz,
        );
        for (i, &x) in t.iter().enumerate() {
            root[i][2] = mix(
                q[i],
                curve[i],
                brake * pulse(x, first - 0.012, first + 0.134, t[j] - 0.157, t[j] + 0.012),
            );
            root[i][1] = self.here[1]
                + mix(
                    root[i][1] - self.here[1],
                    low[i],
                    pulse(x, -0.261, -0.091, 0.512, 0.683) * brake * 0.88,
                );
        }
    }
}
