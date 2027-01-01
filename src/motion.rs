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

/// Optional channels in a finished clip, independent of the body poses.
/// Track names retain their original spelling and order.
#[derive(Debug, Default)]
pub struct ClipExtras {
    pub events: Vec<ClipEvent>,
    pub props: Vec<PropTrack>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum ClipEvent {
    Named(String, f64),
    Time(f64),
}

impl ClipEvent {
    pub fn seconds(&self) -> f64 {
        match self {
            Self::Named(_, t) | Self::Time(t) => *t,
        }
    }
}

#[derive(Debug)]
pub struct PropTrack {
    pub name: String,
    /// Translation in metres followed by an XYZW quaternion. Static
    /// scenery can have just two samples even for a long body clip.
    pub xyz_xyzw: Vec<[f64; 7]>,
    pub scale: Option<Vec<[f64; 3]>>,
    pub geometry: PropGeometry,
}

#[derive(Debug, serde::Deserialize)]
#[serde(tag = "shape", rename_all = "lowercase")]
pub enum PropGeometry {
    Assembly { parts: Vec<PropPart> },
    Relief { grid: ReliefGrid },
}

#[derive(Debug, serde::Deserialize)]
pub struct PropPart {
    #[serde(rename = "c")]
    pub center: [f64; 3],
    pub size: [f64; 3],
    pub rgb: [f64; 3],
    pub rot: Option<[f64; 9]>,
    pub turn: Option<f64>,
    pub facets: Option<usize>,
    pub profile: Option<Vec<ProfilePoint>>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum ProfilePoint {
    Pair([f64; 2]),
    Colored(f64, f64, [f64; 3]),
}

#[derive(Debug, serde::Deserialize)]
pub struct ReliefGrid {
    pub name: String,
    pub x0: f64,
    pub z0: f64,
    pub dx: f64,
    pub dz: f64,
    pub nx: usize,
    pub nz: usize,
    pub heights: Vec<f64>,
}

impl ClipExtras {
    /// Read optional channels without decoding the 207-value pose rows.
    /// Earlier clips with no such channels return empty collections.
    pub fn from_clip(clip: &Value) -> Result<Self, AjianError> {
        use serde::Deserialize;
        let obj = clip.as_object().ok_or(AjianError::WrongType("a clip"))?;
        let events = match obj.get("events") {
            None => Vec::new(),
            Some(Value::Object(map)) if map.is_empty() => Vec::new(),
            Some(rows) => Vec::<ClipEvent>::deserialize(rows)
                .map_err(|e| AjianError::Json(format!("events: {e}")))?,
        };
        let mut props = Vec::new();
        if let Some(rows) = obj.get("props") {
            let tracks = rows
                .as_object()
                .ok_or(AjianError::WrongType("named props"))?;
            props.reserve(tracks.len());
            for (name, row) in tracks {
                props.push(
                    PropTrack::read(name, row)
                        .map_err(|e| AjianError::Json(format!("props.{name}: {e}")))?,
                );
            }
        }
        Ok(Self { events, props })
    }
}

impl PropTrack {
    fn read(name: &str, row: &Value) -> Result<Self, AjianError> {
        use serde::Deserialize;
        #[derive(Deserialize)]
        struct Samples {
            xyz_xyzw: Vec<[f64; 7]>,
            scale: Option<Vec<[f64; 3]>>,
        }
        let Samples { xyz_xyzw, scale } =
            Samples::deserialize(row).map_err(|e| AjianError::Json(e.to_string()))?;
        if xyz_xyzw.is_empty() || scale.as_ref().is_some_and(|s| s.len() != xyz_xyzw.len()) {
            return Err(AjianError::WrongType(
                "a nonempty track with matching scale samples",
            ));
        }
        let geometry =
            PropGeometry::deserialize(row).map_err(|e| AjianError::Json(e.to_string()))?;
        if let PropGeometry::Relief { grid } = &geometry {
            let vertices = grid
                .nx
                .checked_add(1)
                .zip(grid.nz.checked_add(1))
                .and_then(|(x, z)| x.checked_mul(z));
            if vertices != Some(grid.heights.len()) {
                return Err(AjianError::WrongType("one height per relief grid vertex"));
            }
        }
        Ok(Self {
            name: name.to_owned(),
            xyz_xyzw,
            scale,
            geometry,
        })
    }
}
