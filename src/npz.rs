//! `np.savez`: `.npy` members in a zip. `np.savez_compressed` deflates them,
//! which would cost a dependency; `np.load` reads stored members the same way.

/// One `.npy` payload.
pub struct Array {
    descr: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

macro_rules! numeric {
    ($name:ident, $descr:literal) => {
        pub fn $name(values: &[$name], shape: &[usize]) -> Array {
            assert_eq!(values.len(), shape.iter().product::<usize>());
            Array {
                descr: $descr.into(),
                shape: shape.to_vec(),
                data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            }
        }
    };
}

impl Array {
    numeric!(f32, "<f4");
    numeric!(f64, "<f8");
    numeric!(i32, "<i4");
    numeric!(i64, "<i8");

    /// `np.array(names)`: UCS-4, zero padded to the longest.
    pub fn text(names: &[String]) -> Array {
        let len = |s: &String| s.chars().count();
        let width = names.iter().map(len).max().unwrap_or(0).max(1);
        let mut data = Vec::with_capacity(names.len() * width * 4);
        for name in names {
            let pad = std::iter::repeat_n(0, width - len(name));
            let units = name.chars().map(u32::from).chain(pad);
            data.extend(units.flat_map(u32::to_le_bytes));
        }
        Array {
            descr: format!("<U{width}"),
            shape: vec![names.len()],
            data,
        }
    }

    fn npy(&self) -> Vec<u8> {
        let shape = match self.shape[..] {
            [n] => format!("({n},)"),
            _ => {
                let dims: Vec<String> = self.shape.iter().map(usize::to_string).collect();
                format!("({})", dims.join(", "))
            }
        };
        let mut head = format!(
            "{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}",
            self.descr
        );
        // Magic, version and length take 10 bytes; data starts 64-aligned.
        let pad = 63 - (10 + head.len()) % 64;
        head.extend(std::iter::repeat_n(' ', pad));
        head.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((head.len() as u16).to_le_bytes());
        out.extend(head.as_bytes());
        out.extend(&self.data);
        out
    }
}

fn crc32(data: &[u8]) -> u32 {
    let table: [u32; 256] =
        std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| (c >> 1) ^ (0xEDB8_8320 * (c & 1))));
    !data.iter().fold(!0, |c, b| {
        (c >> 8) ^ table[((c ^ u32::from(*b)) & 0xFF) as usize]
    })
}

fn u32_len(n: usize) -> [u8; 4] {
    u32::try_from(n)
        .expect("an npz member stays under 4 GiB")
        .to_le_bytes()
}

/// The archive, dated 1980-01-01 as numpy does.
pub fn write(members: &[(&str, Array)]) -> Vec<u8> {
    let (mut out, mut directory) = (Vec::new(), Vec::new());
    for (name, array) in members {
        let (name, data) = (format!("{name}.npy"), array.npy());
        let offset = u32_len(out.len());
        // Version 2.0, no flags, stored, time 0, date 0x21; then CRC, sizes, name length, no extra.
        let mut common = vec![20, 0, 0, 0, 0, 0, 0, 0, 0x21, 0];
        common.extend(crc32(&data).to_le_bytes());
        common.extend(u32_len(data.len()));
        common.extend(u32_len(data.len()));
        common.extend((name.len() as u16).to_le_bytes());
        common.extend([0, 0]);
        out.extend(b"PK\x03\x04");
        out.extend(&common);
        out.extend(name.as_bytes());
        out.extend(&data);
        directory.extend(b"PK\x01\x02\x14\x00");
        directory.extend(&common);
        directory.extend([0; 10]); // comment, disk, attributes
        directory.extend(offset);
        directory.extend(name.as_bytes());
    }
    let start = u32_len(out.len());
    let count = (members.len() as u16).to_le_bytes();
    let size = u32_len(directory.len());
    out.extend(directory);
    out.extend(b"PK\x05\x06\x00\x00\x00\x00");
    out.extend(count);
    out.extend(count);
    out.extend(size);
    out.extend(start);
    out.extend([0, 0]);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_check_value() {
        assert_eq!(super::crc32(b"123456789"), 0xCBF4_3926);
    }
}
