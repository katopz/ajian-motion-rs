//! The Rust half of `scripts/bench.py`: one request per stdin line, one
//! nanosecond count per stdout line. A long-lived process, like the Python half.
//!
//! `json KIND SECONDS TURN SEED`: the clip and its JSON text, as `motion.py`
//! makes it. `typed ..`: the same gait as numbers, wrists rigid.
//! `cycle KIND`: one seamless stride.

use ajian_motion::jsonw::dumps;
use ajian_motion::stride::{cycle, generate, motion, Detail};
use std::hint::black_box;
use std::io::{BufRead, Write};
use std::time::Instant;

fn main() {
    let mut out = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("request");
        let w: Vec<&str> = line.split_whitespace().collect();
        let number = |i: usize| w[i].parse::<f64>().expect("a number");
        let start = Instant::now();
        let work = match w[0] {
            "json" => {
                let clip = generate(w[1], None, Some(number(2)), number(3), number(4) as i128);
                black_box(dumps(&clip.expect("gait"))).len()
            }
            "typed" => {
                let (seconds, seed) = (Some(number(2)), number(4) as i128);
                let clip = motion(w[1], None, seconds, number(3), seed, Detail::Body);
                black_box(clip.expect("gait")).frames()
            }
            "cycle" => black_box(cycle(w[1], None, Detail::Body).expect("cycle")).frames(),
            other => panic!("unknown request {other}"),
        };
        let ns = start.elapsed().as_nanos();
        assert!(work > 0, "no work done");
        writeln!(out, "{ns}").expect("reply");
        out.flush().expect("reply");
    }
}
