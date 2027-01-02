//! Free walking over stairs and trails, and pickups on the move.
use super::{refuse, skills::Response};
use crate::format::AjianError;
use serde_json::Value;

/// `key` is the full preset id.
pub(super) fn solve(key: &str, preset: &Value) -> Result<Response, AjianError> {
    let (mode, _cfg) = (&preset["mode"], &preset["params"]);
    refuse(format!("Unsupported controller: {key} {mode}"))
}
