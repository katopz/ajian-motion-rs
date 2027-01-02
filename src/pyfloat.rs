//! Python `repr(float)` and `json.dump` byte replicas.
//!
//! The port's JSON artifacts are byte-compared against the original engine's
//! output, so the float text must match CPython's `repr` exactly: shortest
//! round-trip digits (the same digits Rust's `{:e}` produces), formatted per
//! CPython's fixed/scientific thresholds (fixed iff -4 <= exp10 < 16, else
//! `d.ddde±XX` with a two-digit exponent), and always a fraction digit in
//! fixed notation (`4.0`, never `4`).

use std::fmt::Write;

/// CPython `repr(f)` for a finite double. Panics on non-finite input —
/// callers reject those first (`allow_nan=False` semantics).
pub fn py_repr(x: f64) -> String {
    let mut out = String::new();
    push_repr(x, &mut out);
    out
}

/// `py_repr`, appended to `out`.
pub fn push_repr(x: f64, out: &mut String) {
    if !x.is_finite() {
        panic!("py_repr on non-finite value (json allow_nan=False)")
    }
    if x.is_sign_negative() {
        out.push('-');
    }
    let mag = x.abs();
    if mag == 0.0 {
        out.push_str("0.0");
    } else if !six_decimals(mag, out) {
        shortest(mag, out);
    }
}

/// A value rounded to six decimals, as every gait writes. It is the double
/// nearest to `units / 1e6`; decimals of up to 15 digits name distinct
/// doubles, so no shorter text can name this one. False, with nothing
/// written, for any other value.
fn six_decimals(mag: f64, out: &mut String) -> bool {
    let units = (mag * 1e6).round_ties_even();
    if !(100.0..1e15).contains(&units) || units / 1e6 != mag {
        return false;
    }
    let units = units as u64;
    let (mut whole, mut part) = (units / 1_000_000, units % 1_000_000);
    // Up to nine digits, the point and six decimals.
    let mut text = [b'0'; 16];
    text[9] = b'.';
    for d in text[10..].iter_mut().rev() {
        *d = b'0' + (part % 10) as u8;
        part /= 10;
    }
    let mut start = 9;
    while whole > 0 || start == 9 {
        start -= 1;
        text[start] = b'0' + (whole % 10) as u8;
        whole /= 10;
    }
    let mut end = 16;
    while end > 11 && text[end - 1] == b'0' {
        end -= 1;
    }
    out.push_str(std::str::from_utf8(&text[start..end]).expect("digits"));
    true
}

/// The shortest digits that read back as `mag`, in CPython's notation.
fn shortest(mag: f64, out: &mut String) {
    // Rust's LowerExp is the shortest round-trip scientific form: d.ddde<exp>.
    let from = out.len();
    write!(out, "{mag:e}").expect("a string takes any text");
    let mut e = from + out[from..].find('e').expect("{:e} always carries e");
    // Between two equally near texts Rust takes the upper one, CPython the even
    // one, as does a fixed number of digits. Single precision values often tie.
    let digits = (e - from).saturating_sub(2);
    let even = format!("{mag:.digits$e}");
    if even != out[from..] && even.parse() == Ok(mag) {
        out.truncate(from);
        out.push_str(&even);
        e = from + even.find('e').expect("{:e} always carries e");
    }
    let exp: i32 = out[e + 1..].parse().expect("decimal exponent");
    out.truncate(e);
    if !(-4..16).contains(&exp) {
        // Scientific notation: d[.ddd]e(+|-)NN, exponent zero-padded to two.
        let sign = if exp < 0 { '-' } else { '+' };
        return write!(out, "e{sign}{:02}", exp.unsigned_abs()).expect("a string takes any text");
    }
    // Fixed notation: the digits alone, then the point where it belongs.
    if out.len() > from + 1 {
        out.remove(from + 1);
    }
    if exp < 0 {
        out.insert_str(from, &"0.000"[..1 + exp.unsigned_abs() as usize]);
    } else {
        let point = from + exp as usize + 1;
        while out.len() < point {
            out.push('0');
        }
        if out.len() == point {
            out.push_str(".0");
        } else {
            out.insert(point, '.');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::py_repr;

    #[test]
    fn matches_python_repr_samples() {
        // Samples recorded from CPython 3.11 repr().
        for (x, want) in [
            (4.0, "4.0"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (0.903868, "0.903868"),
            (7.2e-5, "7.2e-05"),
            (1e-4, "0.0001"),
            (9.9e-5, "9.9e-05"),
            (1e-3, "0.001"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (100000.0, "100000.0"),
            (123.456, "123.456"),
            (-0.004466, "-0.004466"),
            (5.233333333333333, "5.233333333333333"),
            (1.0, "1.0"),
            (-1.0, "-1.0"),
            (0.1, "0.1"),
            (0.30000000000000004, "0.30000000000000004"),
            (1e-5, "1e-05"),
            (1e-6, "1e-06"),
            (2e-06, "2e-06"),
            // Exactly between two texts of 16 digits.
            (0.741_065_979_003_906_3, "0.7410659790039062"),
        ] {
            assert_eq!(py_repr(x), want, "x = {}", x);
        }
    }

    /// The shortcut for six decimals against the general path.
    #[test]
    fn six_decimals_is_the_shortest_repr() {
        let mut seed = 1u64;
        for i in 0..200_000u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let units = (seed >> 20) >> (i % 40);
            let x = units as f64 / 1e6;
            let (mut short, mut general) = (String::new(), String::new());
            if !super::six_decimals(x, &mut short) {
                assert!(!(100..1_000_000_000_000_000).contains(&units), "{x}");
                continue;
            }
            super::shortest(x, &mut general);
            assert_eq!(short, general);
        }
    }
}
