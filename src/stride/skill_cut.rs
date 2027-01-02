//! One planted change of direction. Travel is the integral of two world
//! velocity commands, so at a reversal its heading is undefined for a moment:
//! the pelvis, ribs and gaze have orientation channels of their own.
use super::{
    feet::{foot_plan, solve_legs, straight_hip, vertical},
    phase, pose,
    signal::{gradient, idct, integrate, interp},
    skill_walk,
    state::{world, Col, Foot, Gait, State},
    vectors::*,
    weights::group,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, Mat3, Vec3},
};
use serde::Deserialize;
use serde_json::json;

pub(super) mod body;
pub(super) mod plant;
pub(super) mod swing;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Side {
    Auto,
    In,
    Out,
}

/// A requested cut: metres per second, degrees and seconds.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Redirect {
    pub speed: f64,
    pub exit: f64,
    pub degrees: f64,
    pub before: f64,
    pub after: f64,
    pub urgency: f64,
    pub lean: f64,
    pub drive: f64,
    pub tempo: f64,
    pub pause: f64,
    pub life: f64,
    pub seed: u64,
    pub hz: u32,
    pub alignment: f64,
    pub side: Side,
    pub learn: f64,
}

impl Default for Redirect {
    fn default() -> Self {
        Redirect {
            speed: 3.92,
            exit: 3.21,
            degrees: 174.,
            before: 2.146,
            after: 2.246,
            urgency: 0.77,
            lean: 1.,
            drive: 0.927,
            tempo: 1.,
            pause: 0.,
            life: 0.843,
            seed: 2881,
            hz: 60,
            alignment: 0.,
            side: Side::Auto,
            learn: 1.,
        }
    }
}

impl Redirect {
    pub fn checked(&self) -> Result<(), AjianError> {
        let fits = (1.32..=5.29).contains(&self.speed)
            && (1.25..=5.03).contains(&self.exit)
            && (54.0..=180.).contains(&self.degrees.abs())
            && (1.25..=9.).contains(&self.before)
            && (1.25..=9.).contains(&self.after)
            && (0.0..=1.).contains(&self.urgency)
            && (0.72..=1.17).contains(&self.lean)
            && (0.45..=1.16).contains(&self.drive)
            && (0.869..=1.14).contains(&self.tempo)
            && (0.0..=0.25).contains(&self.pause)
            && (0.0..=1.3).contains(&self.life)
            && (0.0..=1.).contains(&self.learn)
            && (30..=96).contains(&self.hz);
        if !fits {
            return super::refuse("Outside the calibrated change-of-direction task");
        }
        if self.alignment != 0. {
            return super::refuse("An aligned change of direction is not supported");
        }
        if self.pause > 0. && self.degrees.abs() < 135. {
            return super::refuse("A sustained hold requires a reversing step");
        }
        Ok(())
    }

    /// The foot that carries the turn, from speed, angle and support odds.
    pub fn foot(&self) -> Result<Side, AjianError> {
        let angle = self.degrees.abs();
        if self.side != Side::Auto {
            if self.side == Side::In && (angle > 136. || self.pause > 0.) {
                return super::refuse(
                    "Inside sweep requires an uninterrupted exit through 54–136 degrees",
                );
            }
            return Ok(self.side);
        }
        if self.pause > 0. || angle >= 131. {
            return Ok(Side::Out);
        }
        let support = self.learned()["support"][0];
        let prior = 0.51 + 0.082 * ease(self.speed.max(self.exit), 2.92, 3.53);
        let bias = 0.095 * ease(angle, 109., 132.)
            + 0.14 * ease((self.speed - self.exit).abs(), 1.39, 2.74);
        let inside = support + bias < prior && self.speed.min(self.exit) > 1.513;
        Ok(if inside { Side::In } else { Side::Out })
    }

    /// The fitted curves of this speed and angle, on the table's own grid.
    fn learned(&self) -> super::state::Channels {
        let d = group("redirect");
        let (v, angle) = (d.vec("v"), d.vec("angle"));
        let pick = |x: f64, k: &[f64]| {
            let i = k.partition_point(|&k| k < x).clamp(1, k.len() - 1);
            (i, lin(x, k[i - 1], k[i]))
        };
        let (i, u) = pick(self.speed.max(self.exit), v);
        let (j, w) = pick(self.degrees.abs(), angle);
        let terms = d.arr("terms");
        let (modes, width) = (terms.shape[2], terms.shape[3]);
        let at = |i: usize, j: usize, m: usize, c: usize| {
            terms.data[((i * angle.len() + j) * modes + m) * width + c]
        };
        let mixed: Col = (0..modes * width)
            .map(|k| {
                let (m, c) = (k / width, k % width);
                let over = |j: usize| mix(at(i - 1, j, m, c), at(i, j, m, c), u);
                mix(over(j - 1), over(j), w)
            })
            .collect();
        let rows = idct(&mixed, width, d.vec("grid").len());
        super::state::Channels::from_rows(d.text("labels"), &rows)
    }
}

/// How one side of the turn plants, clears and recovers.
#[derive(Clone, Debug)]
pub(super) struct Tuning {
    pub brake: f64,
    pub catch: f64,
    pub force_forward: f64,
    pub outer_recovery: f64,
    pub angle_prep: f64,
    pub sweep: f64,
    pub separation: f64,
    pub turn_load: f64,
    pub foot_at: f64,
}

impl Tuning {
    pub fn of(side: Side) -> Self {
        let base = Tuning {
            brake: 0.73,
            catch: 0.008,
            force_forward: 0.387,
            outer_recovery: 0.8,
            angle_prep: 0.424,
            sweep: 0.865,
            separation: 0.157,
            turn_load: 1.,
            foot_at: 0.201,
        };
        match side {
            Side::In => Tuning {
                brake: 0.667,
                catch: 0.019,
                force_forward: 0.148,
                outer_recovery: 0.481,
                angle_prep: 0.278,
                sweep: 0.704,
                separation: 0.171,
                turn_load: 1.103,
                foot_at: 0.194,
            },
            _ => base,
        }
    }
}

/// The body channels of the turn, over the padded clock.
#[derive(Default)]
pub(super) struct Cut {
    pub fast: f64,
    /// 0 for a bend, 1 for a reversal.
    pub sharp: f64,
    pub load: f64,
    /// The side turned toward, and the side that carries the turn.
    pub side: f64,
    pub land: f64,
    pub outside: bool,
    pub length: f64,
    /// Radians.
    pub curve: f64,
    pub ratio: f64,
    pub steer: f64,
    /// Seconds from the turning instant.
    pub u: Col,
    pub hip: Col,
    pub rib: Col,
    pub neck: Col,
    pub active: Col,
    pub body: Col,
    pub forward: Col,
    pub lateral: Col,
    pub incline: Col,
    pub roll: Col,
    pub dip: Col,
    /// Fitted elbow angles of the outer and the inner arm.
    pub elbows: [Col; 2],
    /// World velocity.
    pub flow: Vec<Vec3>,
}

/// One planted footprint of the turn.
pub(super) struct Stamp {
    /// First and last frame.
    pub i: usize,
    pub j: usize,
    pub mid: usize,
    /// Seconds from the turning instant to the middle of the support.
    pub at: f64,
    pub spot: Vec3,
    pub yaw: f64,
    pub power: f64,
}

/// What the turn adds to a foot plan.
pub(super) struct Step {
    pub s: f64,
    pub foot: Foot,
    pub time: Col,
    pub release: Col,
    pub stamps: Vec<Stamp>,
}

pub(super) fn bell(x: f64, centre: f64, width: f64) -> f64 {
    (-0.5 * ((x - centre) / width).powi(2)).exp()
}

fn carrier_gait(q: &Redirect, d: &Cut) -> Result<Gait, AjianError> {
    let (mid, v) = (q.before, q.speed.max(q.exit));
    let band = 1.816 + 0.51 * d.fast - 0.183 * d.sharp;
    let both = q.speed + q.exit;
    let centre = (0.75 * both).min(band.max(both * (0.42 - 0.12 * d.sharp)));
    let nominal = [
        [0., q.speed],
        [mid - 0.868, q.speed],
        [mid - 0.126, centre],
        [mid + q.pause + 0.111, centre],
        [mid + 0.856 + q.pause, q.exit],
    ];
    let burst: Vec<[f64; 2]> = if v > 3.78 {
        nominal
            .iter()
            .map(|&[t, v]| [t, ease(v, 3.67, 5.269) * 0.949])
            .collect()
    } else {
        vec![]
    };
    skill_walk::gait(&json!({
        "seconds": q.before + q.after + q.pause, "version": "D_multi", "hz": q.hz,
        "gait": "mix", "speed": q.speed, "speeds": nominal, "seed": q.seed,
        "tempo": q.tempo, "life": q.life, "burst": burst
    }))
}

/// The stride clock with one support interval fitted to the turn.
fn mid_step(a: &mut State, q: &Redirect, d: &Cut, b: &Tuning) {
    let u = a.col(|i| a.t[i] - q.before - q.pause * 0.5);
    let fast = ease(q.speed.max(q.exit), 3.85, 5.28);
    let pace = (1.194 + 0.427 * d.fast + 0.09 * d.sharp + 0.047 * fast) * (0.79 + 0.21 * q.tempo);
    let lead = if d.outside {
        -0.054 - 0.023 * d.sharp - 0.035 * q.pause
    } else {
        b.catch
    };
    a.cad = a.col(|i| {
        let u = u[i];
        let rise = smoother(u, -0.772, -0.376) * (1. - smoother(u, 0.337, 0.702));
        let bounce = bell(u, 0.185, 0.193);
        let land = bell(u, lead, 0.079 + 0.683 * q.pause);
        let release = if d.outside {
            0.182 * bounce * d.sharp - 0.294 * land * d.sharp
        } else {
            0.046 * bounce - 0.093 * land
        };
        let goal = (pace + release) / (1. + 1.89 * q.pause * land);
        mix(a.cad[i] / 120., goal, rise) * 120.
    });
    let clock = integrate(&a.col(|i| a.cad[i] / 120.), &a.t);
    let half = if d.land < 0. { 0.5 } else { 0. };
    let start = interp(lead, &u, &clock);
    a.phi = a.col(|i| clock[i] - start + b.foot_at + half);
}

/// The clock, path and body channels of a cut carried by `side`.
pub(super) fn prepare(q: &Redirect, side: Side, b: &Tuning) -> Result<(State, Cut), AjianError> {
    q.checked()?;
    let y = q.learned();
    let v = q.speed.max(q.exit);
    let fast = ease(v, 1.44, 3.91);
    let sharp = smoother(q.degrees.abs(), 96., 173.);
    let curve = q.degrees * RAD;
    let least = (0.5 * curve.abs()).cos();
    let demand = y["demand"][0].clamp(0.055, 0.947);
    let toward = if q.degrees > 0. { 1. } else { -1. };
    let outside = side == Side::Out;
    let mut d = Cut {
        fast,
        sharp,
        load: (0.59 + 0.41 * fast) * (0.71 + 0.29 * sharp) * q.drive,
        side: toward,
        land: if outside { -toward } else { toward },
        outside,
        length: (1.14 + 0.234 * sharp + 0.197 * ease(v, 2.94, 4.96)) * (1.168 - 0.276 * q.urgency),
        curve,
        ratio: 1. + 0.27 * q.learn * ((demand - least) / least.max(0.38)).clamp(-0.38, 0.265),
        steer: (0.5 * curve.abs()).sin(),
        ..Cut::default()
    };
    let gait = carrier_gait(q, &d)?;
    let mut a = phase::with_phase(gait, &[], |a| mid_step(a, q, &d, b))?;
    travel(&mut a, q, &mut d);
    orient(&mut a, q, &mut d, &y);
    lead(&mut a, q, &mut d, b);
    Ok((a, d))
}

/// The path and the world velocity.
fn travel(a: &mut State, q: &Redirect, d: &mut Cut) {
    let ratio = q.speed / (q.speed + q.exit);
    d.u = a.col(|i| a.t[i] - q.before - 0.5 * q.pause);
    let line: Col = (0..601).map(|i| i as f64 / 600.).collect();
    let curve: Col = line.iter().map(|&x| smoother(x, 0., 1.)).collect();
    let intro = interp(ratio, &curve, &line);
    let half = 0.5 * q.pause;
    d.flow =
        d.u.iter()
            .map(|&u| {
                let ct = u.signum() * (u.abs() - half).max(0.);
                let w = smoother(ct / d.length + intro, 0., 1.);
                let hold = if q.pause > 0. {
                    smoother(-u, half, half + 0.137) + smoother(u, half, half + 0.137)
                } else {
                    1.
                };
                let (left, right) = (q.speed * (1. - w) * hold, q.exit * w * hold);
                let force = 1. + (d.ratio - 1.) * bell(u, 0., 0.26);
                let sum = [right * d.curve.sin(), 0., left + right * d.curve.cos()];
                scale(sum, force)
            })
            .collect();
    let [x, z] = [0, 2].map(|c| integrate(&d.flow.iter().map(|v| v[c]).collect::<Col>(), &a.t));
    a.path = (0..a.n())
        .map(|i| [x[i] - x[a.pad], 0., z[i] - z[a.pad]])
        .collect();
    a.s = integrate(&d.flow.iter().map(|v| length(*v)).collect::<Col>(), &a.t);
}

/// Hips, ribs and gaze turn separately while the planted foot brakes.
fn orient(a: &mut State, q: &Redirect, d: &mut Cut, y: &super::state::Channels) {
    let n = a.p.hz;
    let grid = group("redirect").vec("grid");
    let stretch = 1.107 - 0.136 * q.urgency + 0.13 * (1. - d.fast) + q.pause * 0.916;
    let angular: Col = d.u.iter().map(|u| u / stretch).collect();
    let response = |k: &str| -> Col { angular.iter().map(|&x| interp(x, grid, &y[k])).collect() };
    let turn = |k: &str, offset: f64| -> Col {
        let raw: Col = response(k)
            .into_iter()
            .zip(&angular)
            .map(|(known, &x)| {
                let free = smoother(x, -0.61 + offset, 0.549 + offset);
                let z = mix(free, known, q.learn * 0.879) * smoother(x, -0.82, -0.32);
                mix(z, 1., smoother(x, 0.307, 0.814))
            })
            .collect();
        smooth(&raw, 0.032 * n)
            .iter()
            .map(|v| v * d.curve)
            .collect()
    };
    let (hip, neck, rib) = (
        turn("hip", -0.042),
        turn("gaze", -0.155),
        turn("chest", -0.091),
    );
    d.neck = a.col(|i| hip[i] + limit(neck[i] - hip[i], -0.967, 0.967, 0.047));
    (d.hip, d.rib) = (hip, rib);
    d.active = angular
        .iter()
        .map(|&x| smoother(x, -0.933, -0.441) * (1. - smoother(x, 0.345, 0.796)))
        .collect();
    d.body = angular
        .iter()
        .map(|&x| smoother(x, -0.831, -0.287) * (1. - smoother(x, 0.211, 0.747)))
        .collect();
    for i in 0..a.n() {
        a.ratio[i] *= 1. - (0.078 + 0.415 * d.sharp) * d.body[i];
        a.sway[i] *= 1. - 0.476 * d.active[i];
        a.depth[i] *= 1. - 0.787 * d.active[i];
    }
    a.extra_yaw = a.col(|i| -0.622 * d.active[i] * a.y["hip_yaw"][i]);
    let effort = q.lean * d.load;
    let (forward, lateral, drop) = (response("forward"), response("lateral"), response("drop"));
    d.forward = a.col(|i| {
        let u = d.u[i];
        let own = 0.235 + 0.086 * d.fast + 0.157 * smoother(u, -0.1, 0.354)
            - 0.188 * d.sharp * bell(u, -0.336, 0.203);
        mix(own, forward[i], 0.742 * q.learn) * (0.86 + 0.223 * q.lean) * (0.76 + 0.282 * d.fast)
    });
    d.lateral = a.col(|i| {
        let own = (0.128 + 0.16 * d.fast) * d.steer * bell(d.u[i], -0.087, 0.266);
        mix(own, lateral[i], 0.674 * q.learn) * d.curve.signum() * effort * 1.087
    });
    d.incline = a.col(|i| limit(0.422 * d.forward[i], 0.018, 0.318, 0.01));
    d.dip = a.col(|i| {
        let own = (0.036 + 0.061 * d.sharp + 0.052 * d.fast) * bell(d.u[i], -0.113, 0.227);
        mix(own, drop[i], q.learn * 0.689) * q.drive
    });
    d.elbows = [response("extElbow"), response("intElbow")];
}

/// Turn the body toward the exit early, and load the support foot.
fn lead(a: &mut State, q: &Redirect, d: &mut Cut, b: &Tuning) {
    let (u, sharp, fast) = (d.u.clone(), d.sharp, d.fast);
    let p = a.col(|i| bell(u[i], -0.222, 0.286) * d.active[i]);
    let band = a.col(|i| bell(u[i], 0., 0.319) * d.active[i]);
    let shift = a.col(|i| {
        let early = (0.022 + 0.051 * sharp) * p[i] * (0.4 + 0.6 * fast);
        let late = (0.021 + 0.006 * (1. - fast)) * band[i];
        b.angle_prep * early - late
    });
    let read = |x: &[f64], lag: f64| -> Col {
        (0..u.len())
            .map(|i| interp(u[i] + shift[i] - lag * band[i], &u, x))
            .collect()
    };
    d.hip = read(&d.hip, 0.);
    d.rib = read(&d.rib, 0.007);
    let neck = read(&d.neck, 0.026);
    d.neck = a.col(|i| d.hip[i] + limit(neck[i] - d.hip[i], -1.054, 1.054, 0.076));
    face(a, d);
    a.arms_turn = Some(a.col(|i| (d.rib[i] - a.h[i]) * 0.81));
    for i in 0..a.n() {
        let approach = bell(u[i], -0.237, 0.17);
        let drive = bell(u[i], -0.123, 0.244);
        d.dip[i] += fast * (0.016 + 0.035 * sharp) * approach * q.drive;
        d.dip[i] = d.dip[i] * b.turn_load + 0.023 * fast * (1. - sharp) * drive;
        d.lateral[i] += d.side * (0.013 + 0.055 * sharp) * fast * drive * q.lean;
        d.lateral[i] *= 0.829 + 0.103 * fast;
        d.forward[i] += fast
            * (0.083 * smoother(u[i], -0.079, 0.157) * (1. - smoother(u[i], 0.317, 0.662))
                - 0.14 * sharp * p[i]);
    }
    d.roll = d.lateral.iter().map(|x| -0.619 * x).collect();
    a.arm_bank = Some(a.col(|i| 0.587 * d.lateral[i] * d.body[i]));
}

/// Put the pelvis, trunk and gaze headings of the turn on the clock.
pub(super) fn face(a: &mut State, d: &Cut) {
    a.h = d.hip.clone();
    a.r = a.h.iter().map(|h| ry(*h)).collect();
    a.heading = a.h.clone();
    a.heading_slow = a.h.clone();
    a.heading_speed = gradient(&a.h, &a.t);
    a.root = (0..a.n())
        .map(|i| add(a.path[i], turned(&a.r[i], a.sway[i], 0., a.depth[i])))
        .collect();
    a.pose_lead = a.col(|i| (d.rib[i] - a.h[i]) - 0.476 * d.active[i] * a.y["chest_yaw"][i]);
    a.gaze_lead = a.col(|i| d.neck[i] - a.h[i]);
}

/// The pelvis leans into the turn.
pub(super) fn pelvis(a: &State, d: &Cut) -> Vec<Mat3> {
    let (yaw, roll) = (&a.y["hip_yaw"], &a.y["hip_roll"]);
    straight_hip(a)
        .iter()
        .enumerate()
        .map(|(i, hip)| {
            let lean = -0.34 * d.lateral[i] + 0.33 * roll[i];
            let goal = mul_mat(&ry(a.h[i] + 0.392 * yaw[i]), &xyz(d.incline[i], 0., lean));
            blend(hip, &goal, d.active[i])
        })
        .collect()
}

/// Every footprint and swing of the turn, before the height is solved.
pub(super) fn steps(a: &State, q: &Redirect, d: &Cut, b: &Tuning, hip: &[Mat3]) -> [Step; 2] {
    let mut steps = [-1., 1.].map(|s| {
        let mut f = plant::support(a, q, d, s, foot_plan(a, s), b.brake);
        plant::arc(a, q, d, &mut f);
        if d.outside {
            swing::relieve(a, q, d, &mut f);
        } else {
            swing::step_through(a, q, d, b, &mut f);
        }
        swing::settle_ankle(a, d, hip, &mut f);
        swing::relieve_air(a, d, hip, &mut f);
        f
    });
    swing::line_of_support(a, d, b, &mut steps);
    steps
}

/// A solved cut: the clip before packing, and when the turning foot lands.
pub(super) struct Turned {
    pub a: State,
    pub cut: Cut,
    pub r: World,
    pub feet: [Foot; 2],
    pub landing: f64,
}

pub(super) fn solve(q: &Redirect) -> Result<Turned, AjianError> {
    q.checked()?;
    let side = q.foot()?;
    let b = Tuning::of(side);
    let (mut a, d) = prepare(q, side, &b)?;
    let hip = pelvis(&a, &d);
    let plan = steps(&a, q, &d, &b, &hip);
    let main = plan[usize::from(d.land > 0.)]
        .stamps
        .iter()
        .min_by(|x, y| (x.at + 0.065).abs().total_cmp(&(y.at + 0.065).abs()))
        .ok_or(AjianError::Arithmetic("No support carries the turn"))?;
    let landing = a.t[main.i];
    let mut feet = plan.map(|f| f.foot);
    let over = vertical(&mut a, &feet, &hip);
    let top = a.col(|i| a.desired[i] - over[i]);
    plant::suit(&mut a, &d, &d.dip, &mut feet, &hip, &top);
    let mut r = world(a.n());
    for (row, hip) in r.iter_mut().zip(&hip) {
        row[1] = *hip;
    }
    solve_legs(&a, &feet, &mut r);
    body::knees_before_exit(&a, &d, &b, &mut feet, &mut r);
    pose::torso(&mut a, &mut r);
    body::shoulders(&a, &d, &mut r);
    body::pump(&mut a, &d);
    pose::place_arms(&mut a, &mut r, |_, _, _, s, swing| {
        body::guard(&d, s, swing)
    });
    Ok(Turned {
        a,
        cut: d,
        r,
        feet,
        landing,
    })
}
