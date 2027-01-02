//! `art_daily.py`: reading, work, photography and personal routines.
mod camera;
mod groom;
mod office;
mod reading;
mod stationery;
mod wear;

use super::super::gift::prelude::*;

pub fn scene(job: &str, action: &str, take: Take) -> Result<Stage, AjianError> {
    match job {
        "reading" => reading::reading(action, take),
        "stationery" => stationery::stationery(action, take),
        "office" => office::office(action, take),
        "camera" => camera::camera(action, take),
        "groom" => groom::groom(action, take),
        "wear" => wear::wear(action, take),
        _ => unknown(action),
    }
}

fn unknown<T>(action: &str) -> Result<T, AjianError> {
    refuse(format!("Unknown daily action {action}"))
}

/// The floor under a seated body.
fn seat_floor(s: &Shot) -> Vec3 {
    sub(s.rest.mean(), [0., 0.904, 0.])
}

/// A table in front of the seat. Returns the middle of the body at its height.
fn desk(s: &mut Shot) -> Vec3 {
    const H: f64 = 0.701;
    let floor = seat_floor(s);
    s.table_at(H, floor[2] + 0.472, 1.15, 0.51, 0.);
    [floor[0], H, floor[2]]
}
