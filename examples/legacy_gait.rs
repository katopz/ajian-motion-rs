//! `format::legacy_gait` for the differential sweep; not part of the CLI.
//!
//!     legacy_gait <run|walk|sprint> <speed|-> <seconds|-> <out.json>

use ajian_motion::{format::legacy_gait, jsonw::dumps};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, speed, seconds, out] = &args[..] else {
        eprintln!("usage: legacy_gait KIND SPEED SECONDS OUT");
        std::process::exit(2);
    };
    let number = |s: &String| (s != "-").then(|| s.parse().expect("a number"));
    match legacy_gait(kind, number(speed), number(seconds)) {
        Ok(track) => std::fs::write(out, dumps(&track)).expect("write the clip"),
        Err(e) => {
            eprintln!("{}", e.uncaught_line());
            std::process::exit(1);
        }
    }
}
