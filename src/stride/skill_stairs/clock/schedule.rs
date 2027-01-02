//! Re-time steps around fixed risers. Each pass edits the previous pass's
//! intervals, keeping the entry contact fixed in space and time.
use super::{
    add, base, ease, gradient_step, limit, mix, model, refuse, ry, smoother, turned, AjianError,
    Col, Flight, Schedule, Value,
};
use crate::stride::{field, signal::interp, vectors::lin};

fn seconds(v: f64) -> f64 {
    60. / interp(
        v,
        &[1.97, 2.4, 3.4, 4.2, 5., 5.6],
        &[168., 174., 192., 204., 211., 220.],
    )
}

/// Zero small steps leaves the run in and the run out of a flight unplanned.
pub(in crate::stride::skill_stairs) fn planned(q: &Value) -> bool {
    field(q, "small_steps", 2.) > 0.
}

impl Schedule {
    pub(super) fn adjust(&mut self, f: &Flight, q: &Value, corner: bool) -> Result<(), AjianError> {
        let speed = field(q, "approach", 4.49);
        let strength = field(q, "strength", 1.);
        let down = f.median < 0.;
        // On a course the far landing may be run at a pace of its own.
        let level = field(q, "level_speed", speed * if down { 0.942 } else { 1. });
        self.energy(f, level, strength);
        if down {
            self.exit(f, q);
        } else {
            self.entry(f, q);
            let highest = field(q, "highest", 10.) as usize;
            if f.skip == 2
                && highest % 2 == 1
                && (!corner || q["first_short"].as_bool().unwrap_or(true))
            {
                if f.count.is_multiple_of(2) || !(5..=21).contains(&highest) || highest > f.count {
                    return refuse("Invalid short ascent");
                }
                self.short_ascent(f, q, highest.div_ceil(2));
            }
            if corner {
                self.corner(f, q)?;
            }
        }
        Ok(())
    }

    fn intervals(&self) -> Col {
        let t = &self.times;
        let mut d = Col::with_capacity(t.len());
        d.push(t[0] - (t[0] - (t[1] - t[0])));
        d.extend(t.windows(2).map(|w| w[1] - w[0]));
        d
    }

    fn retime(&mut self, d: &[f64]) {
        let mut t = 0.;
        for (i, &dt) in d.iter().enumerate() {
            t += dt;
            self.times[i] = t;
            self.at_time[i] = 0.5 * (dt + d[(i + 1) % d.len()]);
        }
        // The schedule always retains 19 padding contacts before the clip.
        let zero = self.times[19];
        for t in &mut self.times {
            *t -= zero;
        }
    }

    fn passes(&mut self, f: &Flight, edit: impl Fn(f64, f64, f64) -> (f64, f64)) {
        let mut d = self.intervals();
        let mut offset = 0.;
        let mut offsets = Col::with_capacity(d.len());
        for (i, dt) in d.iter_mut().enumerate() {
            let w = &mut self.widths[i];
            let (time, width) = edit(self.k[i], *dt, *w);
            offset += width - *w;
            *dt = time;
            *w = width;
            offsets.push(offset);
        }
        let origin = offsets[19 + f.before];
        for (i, off) in offsets.into_iter().enumerate() {
            self.center[i][2] += off - origin;
            self.anchor[i][2] += off - origin;
        }
        self.retime(&d);
    }

    fn energy(&mut self, f: &Flight, speed: f64, strength: f64) {
        let n = self.n as f64;
        let start = -(f.before as f64);
        self.passes(f, |k, dt, w| {
            let incoming = 1. - smoother(k, -3.04, 0.27);
            let leaving = smoother(k, n + 0.03, n + 3.44);
            let flat = (incoming + leaving) * strength;
            let intent = (0.784 + 0.216 * smoother(k, start - 0.43, start + 1.72)) * incoming
                + (0.917 + 0.083 * smoother(k, n + 2., n + 3.83)) * leaving;
            let v = mix(
                f.gait.speed,
                (speed * intent).clamp(f.gait.speed * 0.935, 5.26),
                flat,
            );
            let beat = seconds(v.max(2.4));
            let mut delta = mix(w, beat * v, flat) - w;
            if k == 0. {
                delta = delta.clamp(-0.034, 0.023);
            }
            if k > 0. && k <= n {
                delta = 0.;
            }
            (mix(dt, beat, flat), w + delta)
        });
    }

    fn entry(&mut self, f: &Flight, q: &Value) {
        if f.skip == 1 {
            self.passes(f, |u, dt, w| {
                if !(-3. ..=0.).contains(&u) {
                    return (dt, w);
                }
                let j = (u + 3.) as usize;
                (
                    dt.min([f64::INFINITY, 0.288, 0.271, 0.25][j]),
                    w.max([0.958, 0.882, 0.764, 0.538][j]),
                )
            });
        }
        if !planned(q) {
            return;
        }
        let tau = self.intervals()[f.before + 20];
        let v = f.skip as f64 * f.tread / tau;
        let cruise = field(q, "approach", 4.49);
        let carry = field(q, "carry_in", 1.);
        self.passes(f, |u, dt, w| {
            if u > 0. {
                return (dt, w);
            }
            let slow = 1. - smoother(u, -3.64, -1.);
            let fade = if f.skip == 2 {
                smoother(u, -2.54, 2.02)
            } else {
                smoother(u, -3.31, 1.723)
            };
            let mut du = mix(seconds(cruise), tau, smoother(u, -3.59, 1.16));
            du *= 1. + 0.24 * ((dt / du).clamp(0.94, 1.05) - 1.) * slow;
            let mut width = mix(cruise, v, fade) * du;
            if u == 0. {
                width = if f.skip == 1 {
                    width.clamp(0.466, 0.739)
                } else {
                    width.clamp(0.682, 0.945)
                };
            }
            (mix(dt, du, carry), mix(w, width, carry))
        });
        let shorten = if f.skip == 2 { 0.066 } else { 0.07 } * carry;
        self.passes(f, |k, dt, w| {
            let dt = if k == 1. || k == 2. {
                (dt * (1. - shorten * if k == 1. { 1. } else { 0.379 })).max(0.214)
            } else {
                dt
            };
            (dt, w)
        });
    }

    fn exit(&mut self, f: &Flight, q: &Value) {
        let n = self.n as f64;
        let speed = field(q, "runout", 4.31);
        let final_dt = 60.
            / interp(
                speed,
                &[1.94, 2.52, 3.5, 4.43, 5.3],
                &[173., 179., 194., 208., 218.],
            );
        let step = (f.tread + 0.067).clamp(0.334, 0.424);
        let d0 = 0.71 * field(q, "descend", 0.219) + 0.29 * 0.241;
        self.passes(f, |k, dt, w| {
            if k <= n {
                return (dt, w);
            }
            let u = k - n;
            let response = smoother(u, 0.42, 5.016);
            let phase = d0 + (0.079 * d0) * (1. - response);
            let width = mix(step, final_dt * speed, smoother(u, 0.041, 5.377));
            (
                mix(phase, final_dt, response),
                if u == 1. {
                    step
                } else if u == 2. {
                    width.min(0.531)
                } else {
                    width
                },
            )
        });
        if !planned(q) {
            return;
        }
        let tau = self.intervals()[f.before + 19 + self.n];
        let count = field(q, "small_steps", 2.);
        let drive = field(q, "drive_out", 1.);
        self.passes(f, |k, dt, w| {
            if k <= n {
                return (dt, w);
            }
            let u = k - n;
            let r = lin(u, 1., count);
            let tiny = (f.tread + 0.023).clamp(0.305, 0.377) + 0.036 * (count - 2.) * r + 0.061 * r;
            let width = mix(
                tiny,
                speed * seconds(speed),
                smoother(u, count - 0.54, count + 2.88),
            );
            let duration = mix(
                (tau * 0.97 + 0.003).clamp(0.199, 0.244) + 0.003 * r,
                seconds(speed),
                smoother(u, count - 0.893, count + 2.92),
            );
            (mix(dt, duration, drive), mix(w, width, drive))
        });
    }

    fn short_ascent(&mut self, f: &Flight, q: &Value, landing: usize) {
        let land = landing as f64;
        let expected = 0.282 * field(q, "turn_time", 0.987) + 0.016 * (f.median - 0.153) / 0.038;
        // Width and time edits both refer to the incoming schedule.
        let incoming = self.intervals();
        let zero = f.before + 19;
        let scale = 0.942 + 0.058 * field(q, "approach", 4.49) / 4.1;
        self.passes(f, |k, dt, w| {
            if (-2. ..=0.).contains(&k) {
                (dt, w.min([1.162, 0.975, 0.672][(k + 2.) as usize] * scale))
            } else {
                (dt, w)
            }
        });
        let end = self.n as f64;
        self.passes(f, |k, dt, w| {
            if !(1. ..=end).contains(&k) {
                return (dt, w);
            }
            let dt = incoming[zero + k as usize];
            let d = if k == 1. {
                (dt * 0.885).clamp(0.203, 0.272)
            } else {
                dt
            };
            let boost = (expected - d).max(0.)
                * smoother(k, land - 3.3, land - 0.877)
                * (1. - smoother(k, land, land + 1.3));
            (d + boost, if k == 1. { f.tread } else { 2. * f.tread })
        });
        let mut steps = vec![0.; self.k.len()];
        let mut prev = 0;
        for (i, &k) in self.k.iter().enumerate() {
            let j = (2 * k as usize).saturating_sub(1).min(f.count);
            steps[i] = (j - prev) as f64;
            self.y[i] = f.levels[j];
            self.anchor[i][1] = self.y[i];
            prev = j;
        }
        for (i, &s) in steps.iter().enumerate() {
            let next = steps[(i + 1) % steps.len()];
            let mean = match (s > 0., next > 0.) {
                (false, false) => 2.,
                (true, true) => (s + next) * 0.5,
                _ => s + next,
            };
            self.ds[i] = (mean * f.tread).clamp(0.218, 0.71);
            self.rs[i] = mean * f.median;
        }
        self.evaluate(f);
    }

    fn evaluate(&mut self, f: &Flight) {
        let dh = gradient_step(&self.h, 1.);
        for (i, &d) in dh.iter().enumerate() {
            self.phase[i] = model::evaluate(
                self.ds[i],
                self.rs[i],
                self.at_time[i],
                self.run,
                d * self.foot[i],
                f.sport,
            );
        }
    }

    fn corner(&mut self, f: &Flight, q: &Value) -> Result<(), AjianError> {
        let land = field(q, "landing_steps", 6.) as usize;
        if !(5..=10).contains(&land) || f.after < land + f.count + 2 {
            return refuse("Invalid corner landing");
        }
        let first = self.n + land;
        self.landing = first;
        let mut gait = f.gait.clone();
        let descend = field(q, "descend", 0.219);
        gait.tempo = descend.max(0.224) / descend;
        gait.speed *= 0.916;
        gait.left_lead = !(self.n + first).is_multiple_of(2);
        gait.seed = gait
            .seed
            .checked_add(51801)
            .ok_or_else(|| AjianError::Message("Invalid stair seed".into()))?;
        let down = Flight {
            gait,
            count: f.count,
            before: 3,
            after: f.after - land - f.count,
            skip: 1,
            turn: f.turn,
            tread: f.tread,
            sport: f.sport,
            period: descend.max(0.224),
            response: f.response,
            levels: f.levels.iter().map(|h| -h).collect(),
            median: -f.median,
        };
        let mut b = base(&down)?;
        b.adjust(&down, q, false)?;
        let down_dt = b.intervals();
        let mut time = self.intervals();
        time[0] = self.times[0] - (self.times[0] - 0.317);
        let speed = field(q, "side_speed", 2.23);
        let dt = 60. / interp(speed, &[1.72, 2.32, 2.91], &[162., 176., 184.]);
        let theta = if q["turn"] == "left" { -1. } else { 1. } * std::f64::consts::FRAC_PI_2;
        let land = land as f64;
        let mut position = [0.; 3];
        let mut last = 0.;
        for (i, &k) in self.k.iter().enumerate() {
            let j = k - self.n as f64;
            if j > 0. {
                let idx = (k - first as f64 - b.k[0]) as usize;
                self.y[i] = f.median * f.count as f64;
                if j <= land {
                    let ring = smoother(j, 0., 2.7) * (1. - smoother(j, land - 2.84, land + 0.3));
                    time[i] = dt - 0.052 * (1. - ring);
                    let mut dist = speed * time[i] * (1. - 0.158 * (1. - ring));
                    if j == 1. {
                        dist = 0.78 * dist + 0.22 * f.tread * f.skip as f64;
                    }
                    if j == land {
                        dist = 0.79 * dist + 0.21 * f.tread;
                        self.rs[i] = -f.median;
                        self.ds[i] = f.tread;
                    }
                    self.widths[i] = dist;
                    self.amount[i] = self.amount[i].max(b.amount[idx]);
                } else {
                    self.widths[i] = b.widths[idx];
                    time[i] = down_dt[idx];
                    self.y[i] += b.y[idx];
                    self.ds[i] = b.ds[idx];
                    self.rs[i] = b.rs[idx];
                    self.amount[i] = b.amount[idx];
                }
            }
            self.direction[i] = if (self.y[i] - last).abs() > 0.051 {
                1.
            } else {
                0.
            };
            last = self.y[i];
            self.h[i] = theta * smoother(j + 0.16, -0.37, land - 0.25);
            let track = theta * smoother(j - 0.5, 0.08, land - 0.37);
            position[0] += track.sin() * self.widths[i];
            position[2] += track.cos() * self.widths[i];
            self.center[i] = position;
        }
        self.n = first + f.count;
        self.retime(&time);
        self.evaluate(f);
        let origin = self.center[f.before + 19];
        let dh = gradient_step(&self.h, 1.);
        for (i, &slope) in dh.iter().enumerate() {
            let pos = &mut self.center[i];
            pos[0] -= origin[0];
            pos[2] -= origin[2];
            pos[2] -= f.tread * 0.5 + 0.055;
            let param = |name| model::get(&self.phase[i], 30, name);
            let mut spread = mix(
                0.058,
                limit(param("width"), 0.054, 0.096, 0.008),
                self.amount[i],
            );
            spread += 0.019 * ease(slope.abs(), 0.067, 0.421) + 0.006 * self.amount[i];
            self.roll[i] =
                self.h[i] + self.foot[i] * limit(param("r_footy") * 0.68, -0.054, 0.169, 0.035);
            self.anchor[i] = add(*pos, turned(&ry(self.h[i]), spread * self.foot[i], 0., 0.));
            self.anchor[i][1] = self.y[i];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn short_ascent_reaches_each_odd_riser_before_the_pivot() {
        let f=Flight::parse(&json!({"gait":"run","speed":2.97,"before":7,"after":3,"count":17,"skip":2,"tread":0.309,"rise":0.165,"period":0.254})).unwrap();
        let mut g = base(&f).unwrap();
        g.adjust(&f, &json!({"highest":9,"approach":4.064}), false)
            .unwrap();
        let start = f.before + 19;
        for j in 1..=g.n {
            let i = start + j;
            assert_eq!(g.anchor[i][1], f.levels[2 * j - 1]);
            assert!(
                (g.center[i][2] - g.center[start][2] - f.tread * (2 * j - 1) as f64).abs() < 1e-10
            );
        }
        assert_eq!(g.times[19], 0.);
        assert!(g.times.windows(2).all(|p| p[1] > p[0]));
    }

    #[test]
    fn crossing_splices_both_flights_around_a_level_landing() {
        let f=Flight::parse(&json!({"gait":"run","speed":2.704,"before":7,"after":27,"count":11,"skip":2,"tread":0.295,"rise":0.148,"period":0.269})).unwrap();
        let mut g = base(&f).unwrap();
        g.adjust(&f,&json!({"highest":11,"landing_steps":7,"turn":"right","side_speed":2.36,"descend":0.245}),true).unwrap();
        let start = f.before + 19;
        assert_eq!((g.landing, g.n), (13, 24));
        for j in 6..=g.landing {
            assert!((g.y[start + j] - 11. * f.median).abs() < 1e-12);
        }
        assert!(g.y[start + g.n].abs() < 1e-12);
        assert!(
            (g.center[start + g.n][0] - g.center[start + g.landing][0] - 11. * f.tread).abs()
                < 1e-10
        );
        assert_eq!(g.times[19], 0.);
        assert!(g.times.windows(2).all(|p| p[1] > p[0]));
    }
}
