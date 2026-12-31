//! `movement/actor.py` — the smoothstep window and the performer factory every
//! lane starts from.

use crate::motor::Performer;

/// `actor.span`.
pub fn span(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    crate::motor::step(t, a, b) - crate::motor::step(t, c, d)
}

/// `actor.md`.
pub fn md(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// `actor.universal`. It draws one resting-hand wave per side; no pose reads
/// them, but the generator still has to move past them.
pub fn universal(dur: f64, seed: u64, hz: f64) -> Performer {
    let mut x = Performer::new(dur, seed, hz);
    x.skip_wave();
    x.skip_wave();
    x
}

/// `actor.armkey`.
pub fn armkey(s: f64) -> usize {
    if s == -1.0 {
        7
    } else {
        33
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_smoothstep() {
        assert_eq!(span(0.5, 0.0, 1.0, 2.0, 3.0), 0.5);
        assert_eq!(span(2.5, 0.0, 1.0, 2.0, 3.0), 0.5);
        assert_eq!(span(3.5, 0.0, 1.0, 2.0, 3.0), 0.0);
    }
}
