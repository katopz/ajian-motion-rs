//! Rust port of [Ajian Motion](https://github.com/Ajian-Motion/ajian-motion),
//! a procedural animation engine for a neutral human skeleton.
//!
//! The command line ([`cli`]) writes the same bytes as the original
//! `motion.py`. That meant porting the rounding of what it runs on, not only
//! its formulas: numpy's random stream, `tanh` and matrix kernels, scipy's
//! interpolation and rotations, V8's `Math`. `tests/goldens.rs` pins it and
//! `scripts/sweep.py` compares the two engines on random input.
//!
//! [`stride`] and [`motion`] add what the original does not offer: clips as
//! numbers instead of JSON, and seamless walk, run and sprint cycles.

// The kernels read several channels at one frame or matrix index, as the numpy
// sources do; and some reference constants are truncated (3.14159, 6.28), where
// the exact one would change the output.
#![allow(clippy::needless_range_loop, clippy::approx_constant)]

mod actor;
pub mod assets;
pub mod check;
pub mod cli;
mod compose;
mod conversational_hands;
pub mod dense;
pub mod export;
mod fma;
pub mod format;
mod gait;
mod gesture_pose;
mod glb;
mod inflate;
mod input;
pub mod jsonw;
mod linalg;
pub mod motion;
mod motor;
mod net;
mod np_tanh;
mod npz;
mod presets;
mod pyfloat;
mod rebuild;
mod retarget;
pub mod rig;
mod rng;
mod scipy_interp;
mod scipy_ndimage;
mod scipy_rot;
mod scipy_special;
mod sparse;
pub mod stride;
mod v8_math;
mod vrm;
mod ziggurat;

pub use compose::render_scene;

pub const ENGINE_MODE: &str = "6.3";
