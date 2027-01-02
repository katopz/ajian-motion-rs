//! One generated action, measured once so that it can be matched against its
//! neighbours on the route.
use super::tape;
use crate::{
    format::AjianError,
    linalg::Vec3,
    stride::{action, refuse, signal::interp, sole_field::gradient3, state::Col, vectors::*},
};
use serde_json::Value;

/// The body joints that the matching compares.
pub(super) const MARKS: [usize; 17] =
    [1, 3, 5, 7, 8, 9, 33, 34, 35, 69, 70, 71, 72, 83, 84, 85, 86];

/// What an action leaves on the route, in its own frame.
pub(super) enum Stage {
    /// A wall between two floors.
    Ridge {
        lip: f64,
        parts: Vec<Value>,
    },
    /// A bar on one floor.
    Bar(Vec<Value>),
    Void(f64),
    Drop,
    Ladder(Vec<Value>),
    Wall(Vec<Value>),
    Flight {
        count: usize,
        rise: f64,
        tread: f64,
    },
}

/// A clip from one of the controllers, with its support phase.
pub(super) struct Action {
    pub rows: Vec<Col>,
    pub hz: f64,
    /// Phase of the run in and of the run out, on the left foot's clock.
    pub entry: Option<Col>,
    pub exit: Option<Col>,
    /// When the obstacle starts and ends to bind the feet.
    pub begin: f64,
    pub end: f64,
    pub arrive: f64,
    pub leave: f64,
    /// Height gained, and seconds to keep clear before and after.
    pub level: f64,
    pub margin: [f64; 2],
    pub events: Vec<(String, f64)>,
    pub stage: Stage,
}

pub(super) struct Track {
    pub action: Action,
    pub hz: f64,
    pub level: f64,
    pub t: Col,
    pub v: Vec<Vec3>,
    pub speed: Col,
    pub dist: Col,
    pub marks: Vec<[Vec3; 17]>,
    pub relative: Vec<[Vec3; 17]>,
    /// Speed of each mark against the pelvis, and over the ground.
    pub dv: Vec<[Vec3; 17]>,
    pub dw: Vec<[Vec3; 17]>,
}

fn rates(marks: &[[Vec3; 17]], sigma: f64, t: &[f64]) -> Vec<[Vec3; 17]> {
    let tracks: [Vec<Vec3>; 17] = std::array::from_fn(|k| {
        let path: Vec<_> = marks.iter().map(|p| p[k]).collect();
        gradient3(&smooth3(&path, sigma), t)
    });
    (0..marks.len())
        .map(|i| std::array::from_fn(|k| tracks[k][i]))
        .collect()
}

/// Ground covered since the first row, without the sway of the pelvis.
pub(super) fn arc(root: &[Vec3], hz: f64) -> Col {
    let path = smooth3(root, hz * 0.047);
    let mut sum = 0.;
    std::iter::once(0.)
        .chain(path.windows(2).map(|p| {
            sum += length(level(sub(p[1], p[0])));
            sum
        }))
        .collect()
}

pub(super) fn level(v: Vec3) -> Vec3 {
    [v[0], 0., v[2]]
}

impl Track {
    pub fn new(mut action: Action) -> Result<Self, AjianError> {
        let hz = action.hz;
        let n = action.rows.len();
        if action.rows.iter().flatten().any(|x| !x.is_finite()) {
            return refuse("Invalid clip on the route");
        }
        // A phase can stop before the clip does.
        for phase in [&mut action.entry, &mut action.exit].into_iter().flatten() {
            let last = phase[phase.len() - 1];
            phase.resize(n, last);
        }
        let t: Col = (0..n).map(|i| i as f64 / hz).collect();
        let root = tape::roots(&action.rows);
        let marks: Vec<[Vec3; 17]> = action::fk(&action.rows)
            .0
            .iter()
            .map(|p| MARKS.map(|j| p[j]))
            .collect();
        let relative: Vec<_> = marks.iter().map(|p| p.map(|v| sub(v, p[0]))).collect();
        let v = gradient3(&smooth3(&root, hz * 0.078), &t);
        Ok(Self {
            hz,
            level: action.level,
            speed: v.iter().map(|&v| length(level(v))).collect(),
            dist: arc(&root, hz),
            dv: rates(&relative, hz * 0.017, &t),
            dw: rates(&marks, hz * 0.021, &t),
            action,
            t,
            v,
            marks,
            relative,
        })
    }

    pub fn root(&self, i: usize) -> Vec3 {
        let row = &self.action.rows[i];
        [row[0], row[1], row[2]]
    }

    pub fn dist_at(&self, t: f64) -> f64 {
        interp(t, &self.t, &self.dist)
    }
}
