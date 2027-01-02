//! The engine of `skills65/gift/solo` that the on-demand scenes share.
//!
//! A scene takes a `Shot`, moves the body, aims the eyes, puts hands on moving
//! things and returns a `Stage`. `track` holds the arithmetic over time, `parts`
//! the solids, `grip` the hand contacts. `use super::super::gift::prelude::*`
//! brings all that a scene needs.
// Each scene file uses some of this. The unused rest belongs to scenes that
// another feature holds or that are not ported yet.
#![allow(dead_code)]

mod actor;
mod bar_grasp;
pub(super) mod grip;
pub(super) mod parts;
pub(super) mod shot;
mod stable_arm;
pub(super) mod stage;
mod stats;
mod support_band;
mod surface;
pub(super) mod track;

/// Every scene runs on this clock.
pub(super) const HZ: f64 = 60.;

/// Refuses as upstream does: its last line names the exception.
pub(super) fn refuse<T>(text: impl std::fmt::Display) -> Result<T, crate::format::AjianError> {
    super::refuse(format!("ValueError: {text}"))
}

#[allow(unused_imports)]
pub(super) mod prelude {
    /// `-EY`, `-EX` and `-EZ`
    pub const DOWN: Vec3 = [0., -1., 0.];
    pub const ACROSS: Vec3 = [-1., 0., 0.];
    pub const BACK: Vec3 = [0., 0., -1.];
    pub use super::grip::{flat, grip, Form, Grip, Mode, Solver};
    pub use super::parts::*;
    pub(in crate::stride) use super::refuse;
    pub use super::shot::{Shot, Take, LEFT, PAIR, RIGHT};
    pub use super::stage::{Rigid, Stage};
    pub use super::stats::linspace;
    pub use super::track::*;
    pub(in crate::stride) use super::HZ;
    pub use crate::format::AjianError;
    pub use crate::linalg::{cross, Mat3, Vec3};
    pub use crate::rig::IDENTITY as ID;
    pub use crate::stride::vectors::{add, scale, sub, unit, EX, EY, EZ, PI2 as TAU, RAD};
}
