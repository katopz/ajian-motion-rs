//! Python `repr(float)` and `json.dump` byte replicas.
//!
//! The port's JSON artifacts are byte-compared against the original engine's
//! output, so the float text must match CPython's `repr` exactly: shortest
//! round-trip digits (the same digits Rust's `{:e}` produces), formatted per
//! CPython's fixed/scientific thresholds (fixed iff -4 <= exp10 < 16, else
//! `d.ddde±XX` with a two-digit exponent), and always a fraction digit in
//! fixed notation (`4.0`, never `4`).

/// CPython `repr(f)` for a finite double. Panics on non-finite input —
/// callers reject those first (`allow_nan=False` semantics).
pub fn py_repr(x: f64) -> String {
    if !x.is_finite() {
        panic!("py_repr on non-finite value (json allow_nan=False)")
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let neg = x < 0.0;
    let mag = x.abs();
    if let Some(text) = six_decimals(mag) {
        return if neg { format!("-{text}") } else { text };
    }
    // Rust's LowerExp is the shortest round-trip scientific form: d.ddde<exp>.
    let sci = format!("{:e}", mag);
    let (mant, exp_s) = sci.split_once('e').expect("{:e} always carries e");
    let exp: i32 = exp_s.parse().expect("decimal exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let out = format_shortest(&digits, exp);
    if neg {
        format!("-{}", out)
    } else {
        out
    }
}

/// A value rounded to six decimals, as every gait writes. It is the double
/// nearest to `units / 1e6`; decimals of up to 15 digits name distinct
/// doubles, so no shorter text can name this one.
fn six_decimals(mag: f64) -> Option<String> {
    let units = (mag * 1e6).round_ties_even();
    if !(100.0..1e15).contains(&units) || units / 1e6 != mag {
        return None;
    }
    let units = units as u64;
    let (whole, mut part) = (units / 1_000_000, units % 1_000_000);
    let mut digits = [b'0'; 6];
    for d in digits.iter_mut().rev() {
        *d = b'0' + (part % 10) as u8;
        part /= 10;
    }
    let kept = 1 + digits.iter().rposition(|d| *d != b'0').unwrap_or(0);
    let mut text = whole.to_string();
    text.push('.');
    text.extend(digits[..kept].iter().map(|d| *d as char));
    Some(text)
}

fn format_shortest(digits: &str, exp: i32) -> String {
    if (-4..16).contains(&exp) {
        // Fixed notation.
        if exp >= 0 {
            let point = (exp + 1) as usize;
            if digits.len() > point {
                let (int_part, frac) = digits.split_at(point);
                format!("{}.{}", int_part, frac)
            } else {
                let padded = format!("{}{}", digits, "0".repeat(point - digits.len()));
                format!("{}.0", padded)
            }
        } else {
            let zeros = (-exp - 1) as usize;
            format!("0.{}{}", "0".repeat(zeros), digits)
        }
    } else {
        // Scientific notation: d[.ddd]e(+|-)NN, exponent zero-padded to two.
        let mut out = String::new();
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        if exp < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        let a = exp.unsigned_abs();
        if a < 10 {
            out.push('0');
        }
        out.push_str(&a.to_string());
        out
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
            let Some(text) = super::six_decimals(x) else {
                assert!(!(100..1_000_000_000_000_000).contains(&units), "{x}");
                continue;
            };
            let sci = format!("{x:e}");
            let (mant, exp) = sci.split_once('e').unwrap();
            let digits: String = mant.chars().filter(|c| *c != '.').collect();
            assert_eq!(text, super::format_shortest(&digits, exp.parse().unwrap()));
        }
    }
}
