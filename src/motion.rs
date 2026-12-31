//! A finished clip as numbers instead of JSON: what a consumer in Rust
//! takes. Axes are upstream's: +Y up, +Z ahead, +X the actor's RIGHT
//! (so the space is left-handed), metres, XYZW.

use crate::format::AjianError;
use crate::input;
use serde_json::Value;

pub struct Motion {
    pub duration: f64,
    /// Hips position per frame.
    pub root: Vec<[f64; 3]>,
    /// Parent-relative rotations in `rig().ids` order.
    pub local: Vec<[[f64; 4]; 51]>,
}

impl Motion {
    /// The `poses` rows of any clip this crate writes or upstream wrote.
    pub fn from_clip(clip: &Value) -> Result<Self, AjianError> {
        let duration = input::float(input::field(clip, "duration")?)?;
        Self::from_rows(duration, &input::poses(input::field(clip, "poses")?)?)
    }

    /// 207-value rows: the hips position, then 51 quaternions.
    pub fn from_rows(duration: f64, rows: &[Vec<f64>]) -> Result<Self, AjianError> {
        if rows.len() < 2
            || rows
                .iter()
                .any(|r| r.len() != 207 || r.iter().any(|v| !v.is_finite()))
        {
            return Err(AjianError::ResampleShape);
        }
        Ok(Motion {
            duration,
            root: rows.iter().map(|r| [r[0], r[1], r[2]]).collect(),
            local: rows
                .iter()
                .map(|r| std::array::from_fn(|j| std::array::from_fn(|k| r[3 + 4 * j + k])))
                .collect(),
        })
    }

    pub fn frames(&self) -> usize {
        self.root.len()
    }
}
