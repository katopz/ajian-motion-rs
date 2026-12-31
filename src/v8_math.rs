//! `Math.sin/cos/atan2/exp/tanh` as V8 computes them on arm64: fdlibm with
//! every `a * b + c` inside one statement fused by clang. Bit-exact with
//! node 26.13 (V8 14.6) on 200k random arguments per function.
//!
//! Ported from V8's `src/base/ieee754.cc` (fdlibm, Copyright (C) 1993 by Sun
//! Microsystems, Inc.; modifications Copyright 2016 the V8 project authors);
//! see `NOTICE.md`. The decimal constants are upstream's.
#![allow(clippy::excessive_precision)]

use crate::fma::Fused;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// `a * b + c`, rounded once.
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.fused(b, c)
}

/// `coef[0] + z * (coef[1] + z * (..))`, every step fused.
fn horner(z: f64, coef: &[f64]) -> f64 {
    let (last, rest) = coef.split_last().expect("coefficients");
    rest.iter().rev().fold(*last, |r, c| fma(z, r, *c))
}

fn high(x: f64) -> i32 {
    (x.to_bits() >> 32) as i32
}

fn from_high(word: i32) -> f64 {
    f64::from_bits((word as u32 as u64) << 32)
}

/// `2^k` for a normal exponent.
fn pow2(k: i32) -> f64 {
    from_high((0x3ff + k) << 20)
}

fn kernel_sin(x: f64, y: f64, tail: bool) -> f64 {
    const S1: f64 = -1.66666666666666324348e-01;
    const S: [f64; 5] = [
        8.33333333332248946124e-03,
        -1.98412698298579493134e-04,
        2.75573137070700676789e-06,
        -2.50507602534068634195e-08,
        1.58969099521155010221e-10,
    ];
    if high(x) & 0x7fff_ffff < 0x3e40_0000 {
        return x;
    }
    let z = x * x;
    let v = z * x;
    let r = horner(z, &S);
    if tail {
        x - fma(-v, S1, fma(z, fma(0.5, y, -(v * r)), -y))
    } else {
        fma(v, fma(z, r, S1), x)
    }
}

fn kernel_cos(x: f64, y: f64) -> f64 {
    const C: [f64; 6] = [
        4.16666666666666019037e-02,
        -1.38888888888741095749e-03,
        2.48015872894767294178e-05,
        -2.75573143513906633035e-07,
        2.08757232129817482790e-09,
        -1.13596475577881948265e-11,
    ];
    let ix = high(x) & 0x7fff_ffff;
    if ix < 0x3e40_0000 {
        return 1.0;
    }
    let z = x * x;
    let r = z * horner(z, &C);
    let tail = fma(z, r, -(x * y));
    if ix < 0x3fd3_3333 {
        return 1.0 - fma(0.5, z, -tail);
    }
    let qx = if ix > 0x3fe9_0000 {
        0.28125
    } else {
        from_high(ix - 0x0020_0000)
    };
    (1.0 - qx) - (fma(0.5, z, -qx) - tail)
}

/// `(n, y0, y1)` with `x = n * pi/2 + y0 + y1`. Covers `|x| <= 2^19 * pi/2`,
/// far past any joint angle; beyond that the caller falls back to `std`.
fn rem_pio2(x: f64) -> (i32, f64, f64) {
    const PIO2_1: f64 = 1.57079632673412561417e+00;
    const PIO2_1T: f64 = 6.07710050650619224932e-11;
    const PIO2_2: f64 = 6.07710050630396597660e-11;
    const PIO2_2T: f64 = 2.02226624879595063154e-21;
    const PIO2_3: f64 = 2.02226624871116645580e-21;
    const PIO2_3T: f64 = 8.47842766036889956997e-32;
    let t = x.abs();
    let ix = high(t);
    let (n, y0, y1);
    if ix < 0x4002_d97c {
        let (z, rest) = if ix != 0x3ff9_21fb {
            (t - PIO2_1, PIO2_1T)
        } else {
            (t - PIO2_1 - PIO2_2, PIO2_2T)
        };
        n = 1;
        y0 = z - rest;
        y1 = (z - y0) - rest;
    } else {
        n = fma(t, FRAC_2_PI, 0.5) as i32;
        let f = n as f64;
        let mut r = fma(-f, PIO2_1, t);
        let mut w = f * PIO2_1T;
        // Close to a multiple of pi/2 the difference cancels: refine it.
        let bits_lost = |y: f64| (ix >> 20) - ((high(y) >> 20) & 0x7ff);
        if (n >= 32 || ix == high(f * FRAC_PI_2)) && bits_lost(r - w) > 16 {
            for (part, tail, enough) in [(PIO2_2, PIO2_2T, 49), (PIO2_3, PIO2_3T, i32::MAX)] {
                let t = r;
                w = f * part;
                r = t - w;
                w = fma(f, tail, -((t - r) - w));
                if bits_lost(r - w) <= enough {
                    break;
                }
            }
        }
        y0 = r - w;
        y1 = (r - y0) - w;
    }
    if x < 0.0 {
        (-n, -y0, -y1)
    } else {
        (n, y0, y1)
    }
}

const FRAC_2_PI: f64 = std::f64::consts::FRAC_2_PI;
const REDUCIBLE: i32 = 0x4139_21fb;

pub fn sin(x: f64) -> f64 {
    let ix = high(x) & 0x7fff_ffff;
    if ix <= 0x3fe9_21fb {
        return kernel_sin(x, 0.0, false);
    }
    if ix > REDUCIBLE {
        return x.sin();
    }
    let (n, y0, y1) = rem_pio2(x);
    match n & 3 {
        0 => kernel_sin(y0, y1, true),
        1 => kernel_cos(y0, y1),
        2 => -kernel_sin(y0, y1, true),
        _ => -kernel_cos(y0, y1),
    }
}

pub fn cos(x: f64) -> f64 {
    let ix = high(x) & 0x7fff_ffff;
    if ix <= 0x3fe9_21fb {
        return kernel_cos(x, 0.0);
    }
    if ix > REDUCIBLE {
        return x.cos();
    }
    let (n, y0, y1) = rem_pio2(x);
    match n & 3 {
        0 => kernel_cos(y0, y1),
        1 => -kernel_sin(y0, y1, true),
        2 => -kernel_cos(y0, y1),
        _ => kernel_sin(y0, y1, true),
    }
}

fn atan(x: f64) -> f64 {
    const HI: [f64; 4] = [
        4.63647609000806093515e-01,
        FRAC_PI_4,
        9.82793723247329054082e-01,
        FRAC_PI_2,
    ];
    const LO: [f64; 4] = [
        2.26987774529616870924e-17,
        3.06161699786838301793e-17,
        1.39033110312309984516e-17,
        6.12323399573676603587e-17,
    ];
    const EVEN: [f64; 6] = [
        3.33333333333329318027e-01,
        1.42857142725034663711e-01,
        9.09088713343650656196e-02,
        6.66107313738753120669e-02,
        4.97687799461593236017e-02,
        1.62858201153657823623e-02,
    ];
    const ODD: [f64; 5] = [
        -1.99999999998764832476e-01,
        -1.11111104054623557880e-01,
        -7.69187620504482999495e-02,
        -5.83357013379057348645e-02,
        -3.65315727442169155270e-02,
    ];
    if x.is_nan() {
        return x;
    }
    let ix = high(x) & 0x7fff_ffff;
    if ix >= 0x4410_0000 {
        return (HI[3] + LO[3]).copysign(x);
    }
    if ix < 0x3e40_0000 {
        return x;
    }
    let a = x.abs();
    let (id, r) = match ix {
        _ if ix < 0x3fdc_0000 => (None, x),
        _ if ix < 0x3fe6_0000 => (Some(0), fma(2.0, a, -1.0) / (2.0 + a)),
        _ if ix < 0x3ff3_0000 => (Some(1), (a - 1.0) / (a + 1.0)),
        _ if ix < 0x4003_8000 => (Some(2), (a - 1.5) / fma(1.5, a, 1.0)),
        _ => (Some(3), -1.0 / a),
    };
    let z = r * r;
    let w = z * z;
    let s = z * horner(w, &EVEN) + w * horner(w, &ODD);
    match id {
        None => fma(-r, s, r),
        Some(id) => (HI[id] - (fma(r, s, -LO[id]) - r)).copysign(x),
    }
}

pub fn atan2(y: f64, x: f64) -> f64 {
    const PI_LO: f64 = 1.2246467991473531772e-16;
    if !x.is_finite() || !y.is_finite() || x == 0.0 || y == 0.0 {
        // The exact special values; no rounding is involved.
        return y.atan2(x);
    }
    if x == 1.0 {
        return atan(y);
    }
    let k = ((high(y) & 0x7fff_ffff) - (high(x) & 0x7fff_ffff)) >> 20;
    if k > 60 {
        return fma(0.5, PI_LO, FRAC_PI_2).copysign(y);
    }
    let z = if x < 0.0 && k < -60 {
        0.0
    } else {
        atan((y / x).abs())
    };
    match (x > 0.0, y > 0.0) {
        (true, true) => z,
        (true, false) => -z,
        (false, true) => PI - (z - PI_LO),
        (false, false) => (z - PI_LO) - PI,
    }
}

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const INV_LN2: f64 = std::f64::consts::LOG2_E;

/// `(k, hi, lo)` with `x = k * ln2 + (hi - lo)`, for `|x| > ln2 / 2`.
fn reduce_ln2(x: f64) -> (i32, f64, f64) {
    if high(x) & 0x7fff_ffff < 0x3ff0_a2b2 {
        let s = 1f64.copysign(x);
        return (s as i32, x - s * LN2_HI, s * LN2_LO);
    }
    let k = fma(INV_LN2, x, 0.5f64.copysign(x)) as i32;
    let t = k as f64;
    (k, fma(-t, LN2_HI, x), t * LN2_LO)
}

pub fn exp(x: f64) -> f64 {
    const P: [f64; 5] = [
        1.66666666666666019037e-01,
        -2.77777777770155933842e-03,
        6.61375632143793436117e-05,
        -1.65339022054652515390e-06,
        4.13813679705723846039e-08,
    ];
    if x.is_nan() {
        return x;
    }
    if x > 7.09782712893383973096e+02 {
        return f64::INFINITY;
    }
    if x < -7.45133219101941108420e+02 {
        return 0.0;
    }
    if x == 1.0 {
        return std::f64::consts::E;
    }
    let hx = high(x) & 0x7fff_ffff;
    if hx < 0x3e30_0000 {
        return 1.0 + x;
    }
    let (k, hi, lo) = if hx > 0x3fd6_2e42 {
        reduce_ln2(x)
    } else {
        (0, x, 0.0)
    };
    let r = hi - lo;
    let t = r * r;
    let c = fma(-t, horner(t, &P), r);
    if k == 0 {
        return 1.0 - ((r * c) / (c - 2.0) - r);
    }
    let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    match k {
        1024 => y * 2.0 * pow2(1023),
        _ if k >= -1021 => y * pow2(k),
        _ => y * pow2(k + 1000) * pow2(-1000),
    }
}

/// `expm1` for the arguments `tanh` produces (`|x| <= 44`).
fn expm1(x: f64) -> f64 {
    const Q: [f64; 6] = [
        1.0,
        -3.33333333333331316428e-02,
        1.58730158725481460165e-03,
        -7.93650757867487942473e-05,
        4.00821782732936239552e-06,
        -2.01099218183624371326e-07,
    ];
    if x < -56.0 * std::f64::consts::LN_2 {
        return -1.0;
    }
    let hx = high(x) & 0x7fff_ffff;
    if hx < 0x3c90_0000 {
        return x;
    }
    let (k, hi, lo) = if hx > 0x3fd6_2e42 {
        reduce_ln2(x)
    } else {
        (0, x, 0.0)
    };
    let r = hi - lo;
    let c = (hi - r) - lo;
    let half = 0.5 * r;
    let hxs = r * half;
    let r1 = horner(hxs, &Q);
    let t = fma(-r1, half, 3.0);
    let e = hxs * ((r1 - t) / fma(-r, t, 6.0));
    if k == 0 {
        return r - fma(r, e, -hxs);
    }
    let e = fma(r, e - c, -c) - hxs;
    match k {
        -1 => 0.5 * (r - e) - 0.5,
        1 if r < -0.25 => -2.0 * (e - (r + 0.5)),
        1 => 1.0 + 2.0 * (r - e),
        _ if k <= -2 || k > 56 => (1.0 - (e - r)) * pow2(k) - 1.0,
        _ if k < 20 => ((1.0 - pow2(-k)) - (e - r)) * pow2(k),
        _ => ((r - (e + pow2(-k))) + 1.0) * pow2(k),
    }
}

pub fn tanh(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    let z = if a < pow2(-28) {
        return x;
    } else if a >= 22.0 {
        1.0
    } else if a >= 1.0 {
        1.0 - 2.0 / (expm1(2.0 * a) + 2.0)
    } else {
        let t = expm1(-2.0 * a);
        -t / (t + 2.0)
    };
    z.copysign(x)
}
