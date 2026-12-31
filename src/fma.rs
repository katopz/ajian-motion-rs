//! `a * b + c` rounded once. The engines need its exact bits wherever numpy's
//! and V8's compiled loops fuse. WebAssembly has no such instruction, and the
//! compiler's stand-in works on integers; this one stays in the float unit.

pub trait Fused {
    fn fused(self, b: f64, c: f64) -> f64;
}

impl Fused for f64 {
    #[inline(always)]
    fn fused(self, b: f64, c: f64) -> f64 {
        if cfg!(target_arch = "wasm32") {
            emulated(self, b, c)
        } else {
            self.mul_add(b, c)
        }
    }
}

/// The sum and its rounding error.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

#[cold]
fn edge(a: f64, b: f64, c: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        a * b + c
    } else {
        a.mul_add(b, c)
    }
}

/// Boldo and Melquiond, "Emulation of FMA and correctly rounded sums: proved
/// algorithms using rounding to odd" (IEEE Trans. Computers, 2008).
#[inline]
fn emulated(a: f64, b: f64, c: f64) -> f64 {
    let p = a * b;
    let halves = |v: f64| {
        let t = v * 134_217_729.0;
        let high = t - (t - v);
        (high, v - high)
    };
    let ((ah, al), (bh, bl)) = (halves(a), halves(b));
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    // Overflow, or a product whose error is subnormal. A factor too large to
    // split leaves `e` without a value.
    if !(p.abs() > 1e-250 && e.abs() < 1e270 && c.abs() < 1e290) {
        return edge(a, b, c);
    }
    let (th, tl) = two_sum(c, e);
    let (vh, vl) = two_sum(p, th);
    let (z, rest) = two_sum(tl, vl);
    // Odd: an inexact, even `z` steps one unit towards what it lost.
    let bits = z.to_bits();
    let away = ((rest.to_bits() ^ bits) >> 63 == 0) as u64;
    let step = (rest != 0.0 && bits & 1 == 0) as u64;
    let odd = f64::from_bits(bits.wrapping_add(step * away * 2).wrapping_sub(step));
    vh + odd
}

#[cfg(test)]
mod tests {
    use super::emulated;
    use crate::rng::Generator;

    #[test]
    fn emulation_matches_the_instruction() {
        let mut g = Generator::from_seed(11);
        for i in 0..400_000 {
            let mut v = [0.0; 3];
            for v in &mut v {
                let scale = [2.0, 60.0, 1040.0][i % 3];
                *v = (g.next_double() - 0.5) * ((g.next_double() - 0.5) * scale).exp2();
                if i % 7 == 0 {
                    *v = *v as f32 as f64;
                }
            }
            let [a, b, mut c] = v;
            match i % 5 {
                0 => c = -a * b,
                1 => c = -(a * b) * (1.0 + f64::EPSILON),
                2 => c = a * b * 2f64.powi(-53),
                _ => {}
            }
            let want = a.mul_add(b, c);
            assert_eq!(
                emulated(a, b, c).to_bits(),
                want.to_bits(),
                "{a:e} {b:e} {c:e}"
            );
        }
        for (a, b, c) in [
            (0.0, -1.0, 0.0),
            (0.0, 1.0, -0.0),
            (-0.0, 1.0, -0.0),
            (1.0, 1.0, -1.0),
        ] {
            assert_eq!(emulated(a, b, c).to_bits(), f64::mul_add(a, b, c).to_bits());
        }
    }
}
