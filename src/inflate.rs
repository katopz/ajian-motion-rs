//! RFC 1951 inflate for the one deflated asset (`model/stride-v1.npz`).
//! The input is embedded at build time, so malformed data is a panic.

struct Bits<'a> {
    src: &'a [u8],
    at: usize,
    hold: u64,
    count: u32,
}

impl Bits<'_> {
    /// At least 56 bits in `hold`. Bits of a half-taken byte may already sit
    /// above `count`; the next fill ors the same ones in again.
    #[inline(always)]
    fn fill(&mut self) {
        if let Some(word) = self.src.get(self.at..self.at + 8) {
            let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
            self.hold |= word << self.count;
            self.at += (63 - self.count) as usize / 8;
            self.count |= 56;
            return;
        }
        // The tail, where `hold` may carry such bits too.
        self.hold &= (1 << self.count) - 1;
        while self.count < 56 {
            let byte = self.src.get(self.at).copied().unwrap_or(0);
            self.hold |= (byte as u64) << self.count;
            self.at += 1;
            self.count += 8;
        }
    }

    fn take(&mut self, n: u32) -> usize {
        self.fill();
        let v = self.hold & ((1u64 << n) - 1);
        self.hold >>= n;
        self.count -= n;
        v as usize
    }
}

/// A direct lookup on as many bits as the longest code has:
/// `(symbol << 4) | length`.
struct Huffman(Vec<u16>);

impl Huffman {
    fn new(lengths: &[u8]) -> Self {
        let mut count = [0u32; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut next = [0u32; 16];
        for l in 1..16 {
            next[l] = (next[l - 1] + count[l - 1]) << 1;
        }
        let longest = lengths.iter().max().map_or(0, |l| *l as u32);
        let mut table = vec![0u16; 1 << longest];
        for (symbol, &l) in lengths.iter().enumerate().filter(|(_, l)| **l > 0) {
            let l = l as u32;
            let code = next[l as usize];
            next[l as usize] += 1;
            let reversed = code.reverse_bits() >> (32 - l);
            for slot in (reversed as usize..table.len()).step_by(1 << l) {
                table[slot] = (symbol as u16) << 4 | l as u16;
            }
        }
        Huffman(table)
    }

    /// The next symbol; the caller keeps 15 bits in `hold`.
    #[inline(always)]
    fn read(&self, bits: &mut Bits) -> usize {
        let e = self.0[bits.hold as usize & (self.0.len() - 1)];
        let l = (e & 15) as u32;
        assert!(l > 0, "deflate: unassigned code");
        bits.hold >>= l;
        bits.count -= l;
        (e >> 4) as usize
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

pub fn inflate(src: &[u8], size: usize) -> Vec<u8> {
    let mut bits = Bits {
        src,
        at: 0,
        hold: 0,
        count: 0,
    };
    let mut out = Vec::with_capacity(size);
    loop {
        let last = bits.take(1) == 1;
        match bits.take(2) {
            0 => {
                let skip = bits.count % 8;
                bits.take(skip);
                let len = bits.take(16);
                assert_eq!(len ^ 0xffff, bits.take(16), "deflate: stored length");
                for _ in 0..len {
                    let byte = bits.take(8) as u8;
                    out.push(byte);
                }
            }
            1 => {
                let mut lengths = [8u8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                block(
                    &mut bits,
                    &Huffman::new(&lengths),
                    &Huffman::new(&[5; 30]),
                    &mut out,
                );
            }
            2 => {
                let (lit, dist, codes) = (bits.take(5) + 257, bits.take(5) + 1, bits.take(4) + 4);
                let mut meta = [0u8; 19];
                for &slot in &ORDER[..codes] {
                    meta[slot] = bits.take(3) as u8;
                }
                let meta = Huffman::new(&meta);
                let mut lengths = Vec::with_capacity(lit + dist);
                while lengths.len() < lit + dist {
                    bits.fill();
                    let (value, repeat) = match meta.read(&mut bits) {
                        16 => (*lengths.last().expect("deflate: repeat"), 3 + bits.take(2)),
                        17 => (0, 3 + bits.take(3)),
                        18 => (0, 11 + bits.take(7)),
                        l => (l as u8, 1),
                    };
                    lengths.extend(std::iter::repeat_n(value, repeat));
                }
                let (lit, dist) = lengths.split_at(lit);
                block(&mut bits, &Huffman::new(lit), &Huffman::new(dist), &mut out);
            }
            _ => panic!("deflate: block type"),
        }
        if last {
            return out;
        }
    }
}

fn block(bits: &mut Bits, lit: &Huffman, dist: &Huffman, out: &mut Vec<u8>) {
    loop {
        if bits.count < 15 {
            bits.fill();
        }
        match lit.read(bits) {
            256 => return,
            s if s < 256 => out.push(s as u8),
            s => {
                let len = LEN_BASE[s - 257] + bits.take(LEN_EXTRA[s - 257]);
                bits.fill();
                let d = dist.read(bits);
                let back = DIST_BASE[d] + bits.take((d as u32 / 2).saturating_sub(1));
                for _ in 0..len {
                    out.push(out[out.len() - back]);
                }
            }
        }
    }
}
