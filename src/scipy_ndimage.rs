//! scipy.ndimage gaussian_filter1d (order 0) for the three modes the engine
//! uses: 'nearest', the default 'reflect', and 'wrap' (retarget.periodic). Kernel law from
//! scipy `_gaussian_kernel1d` + `gaussian_filter1d`: lw = int(truncate*sd +
//! 0.5) with truncate 4.0; phi = exp(-0.5/sigma2 * x^2) normalized; the
//! kernel is REVERSED for correlation (identity for this symmetric kernel).

use crate::fma::Fused;

pub fn gaussian_filter1d_nearest(x: &[f64], sigma: f64) -> Vec<f64> {
    correlate1d(x, sigma, Mode::Nearest)
}

/// scipy's default mode: mirrored about the edge, the edge sample repeated.
pub fn gaussian_filter1d_reflect(x: &[f64], sigma: f64) -> Vec<f64> {
    correlate1d(x, sigma, Mode::Reflect)
}

pub fn gaussian_filter1d_wrap(x: &[f64], sigma: f64) -> Vec<f64> {
    correlate1d(x, sigma, Mode::Wrap)
}

#[derive(Clone, Copy)]
enum Mode {
    Nearest,
    Reflect,
    Wrap,
}

fn kernel(sigma: f64) -> Vec<f64> {
    let lw = (4.0 * sigma + 0.5) as i32;
    let radius = lw.max(0) as usize;
    let sigma2 = sigma * sigma;
    let n = 2 * radius + 1;
    let mut phi = vec![0.0f64; n];
    for (i, slot) in phi.iter_mut().enumerate() {
        let xi = i as f64 - radius as f64;
        *slot = (-0.5 / sigma2 * (xi * xi)).exp();
    }
    let sum = crate::linalg::np_sum(&phi);
    for slot in phi.iter_mut() {
        *slot /= sum;
    }
    phi
}

fn sample(x: &[f64], i: i64, mode: Mode) -> f64 {
    let n = x.len() as i64;
    match mode {
        Mode::Nearest => x[i.clamp(0, n - 1) as usize],
        Mode::Reflect => {
            let k = i.rem_euclid(2 * n);
            x[k.min(2 * n - 1 - k) as usize]
        }
        Mode::Wrap => x[i.rem_euclid(n) as usize],
    }
}

/// scipy `NI_Correlate1D` for a symmetric kernel: the centre tap, then the
/// mirrored pairs from the outside in, each pair summed before its weight.
/// The shipped wheel vectorises that loop eight taps at a time once the radius
/// reaches 10: vector-body products round before the add, the scalar remainder
/// fuses (exact on radii 6..=40, both modes).
fn correlate1d(x: &[f64], sigma: f64, mode: Mode) -> Vec<f64> {
    let w = kernel(sigma);
    let radius = w.len() / 2;
    let vector_end = if radius >= 10 { radius / 8 * 8 } else { 0 };
    let r = radius as i64;
    let padded: Vec<f64> = (-r..x.len() as i64 + r)
        .map(|i| sample(x, i, mode))
        .collect();
    // Sixteen outputs side by side, each summed in scipy's order.
    const LANES: usize = 16;
    let mut out = vec![0.0; x.len().next_multiple_of(LANES)];
    let padded = [padded, vec![0.0; LANES]].concat();
    for (block, out) in out.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
        let line = |at: usize| &padded[block * LANES + at..].as_chunks::<LANES>().0[0];
        let centre = line(radius);
        for i in 0..LANES {
            out[i] = centre[i] * w[radius];
        }
        for (k, weight) in w[..radius].iter().enumerate() {
            let (left, right) = (line(k), line(2 * radius - k));
            for i in 0..LANES {
                let pair = left[i] + right[i];
                out[i] = if k < vector_end {
                    out[i] + pair * weight
                } else {
                    pair.fused(*weight, out[i])
                };
            }
        }
    }
    out.truncate(x.len());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_preserved() {
        let x = vec![3.0; 10];
        let y = gaussian_filter1d_nearest(&x, 1.0);
        for v in y {
            assert!((v - 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn scipy_reference_nearest() {
        // scipy.ndimage.gaussian_filter1d([1.,2.,3.,4.,5.], 1, mode='nearest')
        // recorded on scipy 1.17.1.
        let y = gaussian_filter1d_nearest(&[1.0, 2.0, 3.0, 4.0, 5.0], 1.0);
        for (got, want) in y
            .iter()
            .zip([1.36378461, 2.06312251, 3.0, 3.93687749, 4.63621539].iter())
        {
            assert!((got - want).abs() < 1e-8);
        }
    }
}
