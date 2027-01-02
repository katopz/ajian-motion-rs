//! Lay the chosen clips on one course and blend the bodies at each cut.
use super::{
    join::Cut,
    tape::{self, JOINTS},
    track::{Stage, Track},
};
use crate::{
    format::AjianError,
    linalg::{mv, np_round, Vec3},
    scipy_rot,
    stride::{refuse, state::Col, vectors::*},
};

/// One action on the course. `start` is the frame at which its clock begins.
pub(super) struct Packet {
    pub track: Track,
    pub loc: Vec3,
    pub turn: f64,
    pub start: isize,
    pub stop: isize,
}

impl Packet {
    pub fn begin(&self) -> f64 {
        self.start as f64 / self.track.hz + self.track.action.begin
    }

    pub fn end(&self) -> f64 {
        self.start as f64 / self.track.hz + self.track.action.end
    }

    pub fn sheltered(&self) -> bool {
        matches!(self.track.action.stage, Stage::Wall(_))
    }
}

/// The cut between two packets.
pub(super) struct Seam {
    pub joint: usize,
    pub goal: f64,
    /// Floor height of the run.
    pub level: f64,
}

pub(super) struct Course {
    pub hz: f64,
    pub t: Col,
    pub packets: Vec<Packet>,
    pub seams: Vec<Seam>,
    pub events: Vec<(String, f64)>,
}

/// How long and how early each group of joints changes over.
fn handover(j: usize) -> (f64, f64) {
    match j {
        1 | 69..=72 | 83..=86 => (0.213, 0.),
        4 | 5 => (0.256, -0.024),
        _ => (0.243, -0.007),
    }
}

fn crossfade(a: &[Col], b: &[Col], time: impl Iterator<Item = f64>) -> Vec<Col> {
    let spans: Vec<_> = body().ids.iter().map(|&j| handover(j)).collect();
    a.iter()
        .zip(b)
        .zip(time)
        .map(|((a, b), t)| {
            let root = smoother(t, -0.238, 0.238);
            let mut row: Col = (0..3).map(|c| mix(a[c], b[c], root)).collect();
            for (k, &(span, lag)) in spans.iter().enumerate().take(JOINTS) {
                let w = smoother(t, lag - span, lag + span);
                let m = blend(&tape::local(a, k), &tape::local(b, k), w);
                row.extend(scipy_rot::from_matrix(m));
            }
            row
        })
        .collect()
}

pub(super) fn compose(tracks: Vec<Track>, cuts: &[Cut]) -> Result<(Vec<Col>, Course), AjianError> {
    let hz = tracks[0].hz;
    let (mut loc, mut turn, mut start) = ([0.; 3], 0., 0);
    let mut packets = Vec::with_capacity(tracks.len());
    for (k, track) in tracks.into_iter().enumerate() {
        if k > 0 {
            let cut = &cuts[k - 1];
            loc = add(loc, mv(&ry(turn), cut.shift));
            turn += cut.yaw;
            start += cut.i as isize - cut.j as isize;
        }
        let stop = start + track.t.len() as isize;
        packets.push(Packet {
            track,
            loc,
            turn,
            start,
            stop,
        });
    }
    let clips: Vec<_> = packets
        .iter()
        .map(|p| tape::place(&p.track.action.rows, p.turn, p.loc))
        .collect();
    let total = packets[packets.len() - 1].stop;
    let half = (0.297 * hz).round_ties_even() as isize;
    let mut out: Vec<Col> = Vec::with_capacity(total as usize);
    let mut seams = Vec::with_capacity(cuts.len());
    for (k, cut) in cuts.iter().enumerate() {
        let (a, b) = (&packets[k], &packets[k + 1]);
        let joint = a.start + cut.i as isize;
        let (left, right) = (joint - half, joint + half + 1);
        let pos = out.len() as isize;
        if left < pos || left < a.start.max(b.start).max(0) || right > a.stop.min(b.stop).min(total)
        {
            return refuse("Overlapping requested transitions");
        }
        if a.end() >= left as f64 / hz || b.begin() <= right as f64 / hz {
            return refuse("An edit would overwrite an active task");
        }
        let part = |k: usize, from: isize, to: isize| {
            let s = packets[k].start;
            &clips[k][(from - s) as usize..(to - s) as usize]
        };
        out.extend_from_slice(part(k, pos, left));
        out.extend(crossfade(
            part(k, left, right),
            part(k + 1, left, right),
            (left..right).map(|i| (i - joint) as f64 / hz),
        ));
        seams.push(Seam {
            joint: joint as usize,
            goal: cut.goal,
            level: b.loc[1],
        });
    }
    let last = &packets[packets.len() - 1];
    out.extend_from_slice(&clips[clips.len() - 1][(out.len() as isize - last.start) as usize..]);
    tape::steady(&mut out);
    let t: Col = (0..total).map(|i| i as f64 / hz).collect();
    let mut course = Course {
        hz,
        t,
        packets,
        seams,
        events: vec![],
    };
    course.events = course.labels();
    Ok((out, course))
}

impl Course {
    pub fn end_time(&self) -> f64 {
        self.t[self.t.len() - 1]
    }

    /// Moments at which the run between packets `k` and `k + 1` starts and ends.
    pub fn run(&self, k: usize) -> (f64, f64) {
        (self.packets[k].end(), self.packets[k + 1].begin())
    }

    fn labels(&self) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        for (k, p) in self.packets.iter().enumerate() {
            let at = |k: usize| self.seams[k].joint as f64 / self.hz;
            for (name, t) in &p.track.action.events {
                let t = p.start as f64 / self.hz + t;
                let early = k > 0 && t <= at(k - 1) + 0.16;
                let late = k < self.seams.len() && t >= at(k) - 0.16;
                if !early && !late && t <= self.end_time() {
                    out.push((name.clone(), np_round(t, 5)));
                }
            }
            if k < self.seams.len() {
                out.push((format!("接步 {}", k + 1), np_round(at(k), 5)));
            }
        }
        out
    }
}
