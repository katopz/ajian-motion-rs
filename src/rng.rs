//! NumPy `default_rng(seed)` replica: SeedSequence(4-word pool) -> PCG64
//! (XSL-RR 128/64) -> `Generator.uniform` draws, bit-exact with numpy 2.4.6.
//!
//! Sources: numpy `bit_generator.pyx` SeedSequence
//! constants + mix/generate_state, `pcg64.h` step/output/seeding,
//! `random_uniform(lower, range) = lower + range * next_double` with
//! `next_double = (next_uint64 >> 11) * 2^-53`, and PCG64 seeding from
//! `generate_state(4, uint64)` -> seed=(w0,w1), inc=(w2,w3).

use crate::fma::Fused;
use crate::ziggurat::{FI, KI, WI};

#[derive(Clone)]
pub struct Generator {
    state: u128,
    inc: u128,
}

const MULT: u128 = ((2549297995355413924_u128) << 64) | (4865540595714422341_u128);

fn rotr64(x: u64, r: u32) -> u64 {
    x.rotate_right(r & 63)
}

impl Generator {
    /// `np.random.default_rng(seed)` for a non-negative int seed.
    pub fn from_seed(seed: u64) -> Self {
        let words = seed_sequence_state(seed);
        // pcg64_set_seed: s = (seed[0] << 64) | seed[1]; i = (inc[0] << 64) | inc[1]
        let initstate = ((words[0] as u128) << 64) | words[1] as u128;
        let initseq = ((words[2] as u128) << 64) | words[3] as u128;
        // pcg_setseq_128_srandom_r
        let mut inc = initseq << 1;
        inc |= 1;
        let mut state: u128 = 0;
        state = state.wrapping_mul(MULT).wrapping_add(inc);
        state = state.wrapping_add(initstate);
        state = state.wrapping_mul(MULT).wrapping_add(inc);
        Generator { state, inc }
    }

    fn next_u64(&mut self) -> u64 {
        // pcg_setseq_128_step_r + pcg_output_xsl_rr_128_64 (native 128-bit arm).
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        rotr64(hi ^ lo, (hi >> 58) as u32)
    }

    /// numpy `next_double`: (next_uint64 >> 11) * 2**-53.
    pub fn next_double(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// `Generator.uniform(low, high)` — `random_uniform(lower, range)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        // C `lower + range * next_double()`, contracted on this arch.
        (high - low).fused(self.next_double(), low)
    }

    /// `Generator.standard_normal()`: numpy's 256-step ziggurat.
    pub fn standard_normal(&mut self) -> f64 {
        const TAIL: f64 = 3.654_152_885_361_009;
        const INV_TAIL: f64 = 0.273_661_237_329_758_3;
        loop {
            let r = self.next_u64();
            let idx = (r & 0xff) as usize;
            let r = r >> 8;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let x = rabs as f64 * WI[idx] * if r & 1 == 1 { -1.0 } else { 1.0 };
            if rabs < KI[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -INV_TAIL * (-self.next_double()).ln_1p();
                    let yy = -(-self.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 {
                            -(TAIL + xx)
                        } else {
                            TAIL + xx
                        };
                    }
                }
            } else if (FI[idx - 1] - FI[idx]) * self.next_double() + FI[idx] < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }

    /// `Generator.standard_normal(n)`, also `normal(size=n)`, in C order.
    pub fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.standard_normal()).collect()
    }
}

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^= value >> XSHIFT;
    value
}

fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// `SeedSequence(seed).generate_state(4, np.uint64)` for a single-word
/// entropy source and an empty spawn key.
fn seed_sequence_state(seed: u64) -> [u64; 4] {
    // _int_to_uint32_array: lowest 32-bit word first.
    let entropy = [seed as u32, (seed >> 32) as u32];
    let entropy_len = if seed >> 32 == 0 { 1 } else { 2 };
    let pool_size = 4usize;

    let mut pool = [0u32; 4];
    // mix_entropy
    let mut hash_const = INIT_A;
    for i in 0..pool_size {
        pool[i] = if i < entropy_len {
            hashmix(entropy[i], &mut hash_const)
        } else {
            hashmix(0, &mut hash_const)
        };
    }
    for i_src in 0..pool_size {
        for i_dst in 0..pool_size {
            if i_src != i_dst {
                let m = hashmix(pool[i_src], &mut hash_const);
                pool[i_dst] = mix(pool[i_dst], m);
            }
        }
    }

    // generate_state(4 x uint64) = 8 uint32 words over the cycled pool.
    let n_words = 8usize;
    let mut state32 = [0u32; 8];
    let mut hash_const = INIT_B;
    for i in 0..n_words {
        let mut data_val = pool[i % pool_size];
        data_val ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        data_val = data_val.wrapping_mul(hash_const);
        data_val ^= data_val >> XSHIFT;
        state32[i] = data_val;
    }
    // Little-endian pairs -> uint64 (state.astype('<u4').view('<u8')).
    let mut words = [0u64; 4];
    for w in words.iter_mut().zip(state32.as_chunks::<2>().0) {
        *w.0 = w.1[0] as u64 | ((w.1[1] as u64) << 32);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::Generator;

    #[test]
    fn matches_numpy_stream() {
        // Recorded from numpy 2.4.6: np.random.default_rng(s).uniform(l, h)
        // draws, first six per seed.
        let cases: [(u64, f64, f64, [f64; 6]); 3] = [
            (
                342,
                0.0,
                1.0,
                [
                    0.599_126_36,
                    0.472_109_23,
                    0.137_522_32,
                    0.116_698_41,
                    0.484_182_67,
                    0.828_272_21,
                ],
            ),
            (
                18043,
                0.0,
                1.0,
                [
                    0.980_537_18,
                    0.098_369_36,
                    0.874_178_69,
                    0.980_797_48,
                    0.933_989_87,
                    0.985_639_54,
                ],
            ),
            (
                7,
                0.0,
                1.0,
                [
                    0.625_095_47,
                    0.897_213_80,
                    0.775_685_69,
                    0.225_207_19,
                    0.300_166_28,
                    0.873_553_45,
                ],
            ),
        ];
        for (seed, lo, hi, want) in cases {
            let mut g = Generator::from_seed(seed);
            for w in want {
                let got = g.uniform(lo, hi);
                assert!(
                    (got - w).abs() < 5e-8,
                    "seed {} got {} want {}",
                    seed,
                    got,
                    w
                );
            }
        }
    }
}
