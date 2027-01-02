//! Arrival, observation and return to a fixed wall. The course trajectory
//! supplies both support feet and the initial world-space pose.
use super::{
    action, changes, feet, pose, reach, refuse,
    signal::interp,
    skill_low, skill_route,
    skills::{self, Response},
    state::{Col, Foot, Gait},
    vectors::*,
};
use crate::{
    format::AjianError,
    linalg::{mul_mat, mv, tr, Mat3, Vec3},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::f64::consts::PI;
mod arms;
mod field;
mod legs;
#[cfg(feature = "skills-ways")]
mod replant;

#[derive(Deserialize)]
struct Shelter {
    height: f64,
    look: String,
    left: bool,
    speed: f64,
    power: f64,
    run_in: f64,
    angle: f64,
    clear: f64,
    lean: f64,
    wait: f64,
    duration: f64,
    after: f64,
    tempo: f64,
    eye: f64,
    seed: u64,
    brace: bool,
    release: bool,
    life: f64,
    hz: f64,
}
impl Shelter {
    fn parse(cfg: &Value) -> Result<Self, AjianError> {
        let p = Self::deserialize(cfg)
            .map_err(|e| AjianError::Message(format!("Invalid shelter settings: {e}")))?;
        let limits = match p.look.as_str() {
            "edge" => 1.352..=2.417,
            "over" => 0.924..=1.279,
            "none" => 0.923..=2.417,
            _ => return refuse("Unknown shelter view"),
        };
        if !limits.contains(&p.height)
            || !(p.speed == 0.0 || (1.041..=5.763).contains(&p.speed))
            || !(0.563..=19.0).contains(&p.run_in)
            || !(0.0..=1.0).contains(&p.power)
            || p.angle.abs() > 51.0
            || !(0.25..=0.436).contains(&p.clear)
            || !(0.271..=12.0).contains(&p.wait)
            || !(0.212..=12.0).contains(&p.duration)
            || !(0.39..=17.01).contains(&p.after)
            || !(0.694..=1.43).contains(&p.tempo)
            || !(0.691..=1.182).contains(&p.lean)
            || p.eye.abs() >= 39.0
            || !(0.0..=1.258).contains(&p.life)
            || !(30.0..=120.0).contains(&p.hz)
            || p.seed > u32::MAX as u64
        {
            return refuse("Shelter parameters outside the supported range");
        }
        Ok(p)
    }
}

#[derive(Default, Clone, Copy)]
struct Frame {
    eyes: f64,
    spine: f64,
    peek: f64,
    early: f64,
    palm: f64,
    hips: f64,
    ease: f64,
    catch: f64,
    give: f64,
    load: f64,
    rest: f64,
    withdraw: f64,
    heading: f64,
}

struct Motion {
    p: Shelter,
    low: bool,
    speed: f64,
    tilt: f64,
    cut: f64,
    out: f64,
    hide: f64,
    quiet: f64,
    goal: Vec3,
    sidestep: f64,
    t: Col,
    h: Col,
    frames: Vec<Frame>,
    sway: Vec<Col>,
    source: Vec<[Vec3; 87]>,
    pre: World,
    r: World,
    root: Vec<Vec3>,
}
impl Motion {
    fn col(&self, f: impl Fn(usize) -> f64) -> Col {
        (0..self.t.len()).map(f).collect()
    }
    fn delay(&self, field: &[f64], d: f64) -> Col {
        self.t
            .iter()
            .map(|t| interp(t - d, &self.t, field))
            .collect()
    }
    fn joint(&self, k: usize) -> Vec<Mat3> {
        self.r.iter().map(|r| r[k]).collect()
    }
    fn blend(&mut self, k: usize, target: &[Mat3], weight: &[f64], sigma: f64) {
        let start: Vec<_> = self.pre.iter().map(|r| r[k]).collect();
        let mut v = action::combine_rot(&start, target, weight);
        if sigma > 0.0 {
            v = action::soften(&v, sigma);
        }
        for (r, m) in self.r.iter_mut().zip(v) {
            r[k] = m;
        }
    }
}

/// An arrival behind the wall, and what a correction or a longer route reads.
#[cfg_attr(
    not(all(feature = "skills-ways", feature = "skills-obstacle")),
    allow(dead_code)
)]
pub(super) struct Arrival {
    pub(super) response: Response,
    /// Time from the first frame of the rows.
    pub(super) relative: Col,
    /// Lift-off and touchdown of the left foot's last swing.
    pub(super) contact: [f64; 2],
    pub(super) low: bool,
    /// The phase of the run in, on the clock of the clip.
    pub(super) phase: Col,
    pub(super) cut: f64,
    pub(super) end: f64,
}

pub(super) fn solve(mode: &str, cfg: &Value) -> Result<Response, AjianError> {
    if mode != "Shelter" {
        return refuse("Unknown cover controller");
    }
    arrive(cfg, false).map(|arrival| arrival.response)
}

/// `follow` lets the rear foot step after the load when the body leans out.
pub(super) fn arrive(cfg: &Value, follow: bool) -> Result<Arrival, AjianError> {
    let p = Shelter::parse(cfg)?;
    let low = p.look == "over" || p.height < 1.35;
    let speed = if p.speed == 0.0 { 1.37 } else { p.speed };
    let duration = if low { 0.829 } else { 1.014 };
    let after = p.after
        + if p.look == "none" {
            0.0
        } else {
            p.wait + p.duration + 2.0 * duration / p.tempo
        };
    let side = if p.left { -1.0 } else { 1.0 };
    let h = p.angle * side;
    let mut params = json!({
        "hz":p.hz,"levels":[[speed,p.run_in,p.power*ease(speed,2.613,4.8)],[0.0,after+1.248]],
        "version":"D_multi","left_lead":true,"sharp":0.849,"life":p.life,"seed":p.seed,"brake":0.774,"stance":0.225,
    });
    if h != 0.0 {
        params["turns"] = json!([[0.0, h], [0.376, 0.877 * h], [0.953, 0.0], [1.0, 0.0]]);
    }
    let mut course = skill_route::course_state(&params)?;
    if course.stops[0].sign != -1.0 {
        params["left_lead"] = json!(false);
        course = skill_route::course_state(&params)?;
    }
    let stop = &course.stops[0];
    if stop.sign != -1.0 {
        return refuse("No left support before shelter");
    }
    let cut = course.ramps[0].tc;
    let at = cut + 0.673;
    let lo = if p.speed == 0.0 {
        (at * p.hz).round_ties_even() as usize
    } else {
        0
    };
    let hi = course
        .window
        .len()
        .min(((at + after) * p.hz).round_ties_even() as usize + 1);
    let start = course.window.start;
    let range = start..start + hi;
    let t = course.t[range.clone()].to_vec();
    let h = course.h[range.clone()].to_vec();
    let phase = course.phi[range].to_vec();
    let level = if low {
        (p.height - 0.547).clamp(0.472, 0.727)
    } else {
        0.772
    };
    let clear = p.clear
        + if low {
            0.163 + 0.053 * ease(1.29 - p.height, 0.0, 0.212)
        } else {
            0.012
        };
    let goal = [if low { -0.143 } else { -0.358 }, 0.0, -clear];
    let shift = sub(goal, stop.pos);
    let (mut solved, feet) = changes::finish_with_feet(course);
    solved.a.window.end = start + hi;
    let (mut source, pre) = action::fk(&solved.rows());
    let gait = solved.a.p.clone();
    drop(solved);
    for row in &mut source {
        for v in row {
            *v = add(*v, shift);
        }
    }
    let watch = at + p.wait;
    let out = watch + duration / p.tempo;
    let hide = out + p.duration;
    let done = hide + duration / p.tempo;
    let mut events = Vec::new();
    if p.speed > 0.0 {
        events.extend([
            ("开始侧身", cut - 0.308),
            ("承重", cut + 0.076),
            ("入位", at),
        ]);
    }
    if p.look != "none" {
        events.extend([
            ("观察", watch),
            ("探出", out),
            ("撤回", hide),
            ("回到遮挡后", done),
        ]);
    }
    for (_, when) in &mut events {
        *when -= t[lo];
    }
    let sway = skill_low::sway_low(&t, p.seed, p.life * 0.674);
    let mut a = Motion {
        p,
        low,
        speed,
        tilt: ease(speed, 1.29, 4.974),
        cut,
        out,
        hide,
        quiet: 0.0,
        goal,
        sidestep: 0.0,
        t,
        h,
        frames: vec![Frame::default(); hi],
        sway,
        root: source.iter().map(|r| r[1]).collect(),
        source,
        r: pre.clone(),
        pre,
    };
    field::contact(&mut a, watch, duration);
    field::guard(&mut a);
    field::settle(&mut a, level);
    observe(&mut a)?;
    let (anchors, contact) = legs::plant(&mut a, &gait, &feet, start)?;
    arms::place(&mut a);
    let props = skills::shelter_wall(a.p.height, 0.0, side, a.root[lo][2], low);
    let (cut, end) = (a.cut, a.t[a.t.len() - 1]);
    a.r.drain(..lo);
    let mut rows = action::from_world(&a.root[lo..], &a.r);
    #[cfg(feature = "skills-ways")]
    if follow && a.p.look == "edge" {
        if lo != 0 {
            return refuse("The rear foot follows only after a run");
        }
        let marks = replant::step(&mut a, &mut rows, anchors, &gait)?;
        events.extend(marks);
        events.sort_by(|a, b| a.1.total_cmp(&b.1));
    }
    #[cfg(not(feature = "skills-ways"))]
    let _ = (follow, anchors);
    if a.p.left {
        rows = action::mirror(&rows);
    }
    Ok(Arrival {
        response: Response {
            rows,
            events: json!(events),
            props,
        },
        relative: a.t[lo..].iter().map(|t| t - a.t[lo]).collect(),
        contact,
        low,
        phase,
        cut,
        end,
    })
}

fn observe(a: &mut Motion) -> Result<(), AjianError> {
    let p = &a.p;
    if p.look == "none" {
        return Ok(());
    }
    let focused: Vec<_> =
        a.t.iter()
            .enumerate()
            .filter_map(|(i, &t)| (t >= a.out + 0.012 && t < a.hide - 0.022).then_some(i))
            .collect();
    if focused.is_empty() {
        return refuse("Observation too short");
    }
    let quantile = |a: &Motion, axis: usize, plane: f64, advance: f64, q: f64| {
        let mut samples: Col = focused
            .iter()
            .map(|&i| {
                let r = &a.r[i];
                let eyes = add(
                    add(a.root[i], reach::joint_offset(r, 5)),
                    mv(&r[5], [0.0, 0.044, 0.068]),
                );
                let dir = mv(&r[5], EZ);
                eyes[axis]
                    + dir[axis].min(0.0) * (plane - eyes[2] - advance * a.frames[i].hips)
                        / dir[2].max(0.504)
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        let x = (samples.len() - 1) as f64 * q;
        mix(
            samples[x.floor() as usize],
            samples[x.ceil() as usize],
            x.fract(),
        )
    };
    if a.low {
        let gap = p.height + 0.093 - quantile(a, 1, 0.191, 0.0, 0.163);
        for (root, f) in a.root.iter_mut().zip(&a.frames) {
            root[1] += gap.clamp(-0.073, 0.036) * f.hips;
        }
        return Ok(());
    }
    let front = 0.021 + 0.097 * limit(-p.eye / 36.0, 0.0, 1.0, 0.031);
    let miss = 0.067 + 0.034 * (p.lean - 0.87) - quantile(a, 0, 0.187, front, 0.119);
    a.sidestep = 0.437 * limit(miss, 0.0, 0.266, 0.024);
    let turn = 0.489 * limit(miss, -0.022, 0.314, 0.021);
    for (i, f) in a.frames.iter().enumerate() {
        a.root[i][2] += front * f.hips;
        let post = xyz(0.0, 0.0, -smoother(f.spine, 0.0, 0.966) * turn / 0.339);
        for k in [2, 3, 4, 6, 32] {
            a.r[i][k] = mul_mat(&post, &a.r[i][k]);
        }
    }
    let bias = 0.071 + 0.032 * (p.lean - 0.87) - quantile(a, 0, 0.187, 0.0, 0.119);
    for (root, f) in a.root.iter_mut().zip(&a.frames) {
        root[0] += bias.clamp(-0.023, 0.219) * f.hips;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wall_height_depends_on_the_view() {
        let mut cfg = crate::presets::move_preset("cover/EyeLine").unwrap()["params"].clone();
        assert!(Shelter::parse(&cfg).is_ok());
        cfg["look"] = json!("edge");
        assert!(Shelter::parse(&cfg).is_err());
        cfg["height"] = json!(1.72);
        assert!(Shelter::parse(&cfg).is_ok());
        cfg["look"] = json!("over");
        assert!(Shelter::parse(&cfg).is_err());
    }
}
