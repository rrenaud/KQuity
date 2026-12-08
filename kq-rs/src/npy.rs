//! Minimal .npy writer/reader (v1.0, little-endian, C order) so outputs stay
//! loadable with `np.load` from notebooks.

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};

pub trait NpyDtype: Copy {
    const DESCR: &'static str;
    fn to_le(self, out: &mut Vec<u8>);
    fn from_le(b: &[u8]) -> Self;
}
macro_rules! dt {
    ($t:ty, $d:expr) => {
        impl NpyDtype for $t {
            const DESCR: &'static str = $d;
            fn to_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes())
            }
            fn from_le(b: &[u8]) -> Self {
                <$t>::from_le_bytes(b.try_into().unwrap())
            }
        }
    };
}
dt!(f32, "<f4");
dt!(f64, "<f8");
dt!(i8, "|i1");
dt!(i64, "<i8");

pub fn write<T: NpyDtype>(path: &str, data: &[T], shape: &[usize]) -> Result<()> {
    let shape_s = match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", T::DESCR, shape_s);
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut buf = Vec::with_capacity(10 + header.len() + std::mem::size_of_val(data));
    buf.extend_from_slice(b"\x93NUMPY\x01\x00");
    buf.extend_from_slice(&(header.len() as u16).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    for &x in data {
        x.to_le(&mut buf);
    }
    std::fs::File::create(path).with_context(|| format!("create {path}"))?.write_all(&buf)?;
    Ok(())
}

/// Read a .npy written by numpy or `write` (C order only). Returns (data, shape).
pub fn read<T: NpyDtype>(path: &str) -> Result<(Vec<T>, Vec<usize>)> {
    let mut raw = Vec::new();
    std::fs::File::open(path).with_context(|| format!("open {path}"))?.read_to_end(&mut raw)?;
    if &raw[0..6] != b"\x93NUMPY" {
        bail!("not a npy file: {path}");
    }
    let (hlen, off) = if raw[6] == 1 {
        (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(raw[8..12].try_into()?) as usize, 12)
    };
    let header = std::str::from_utf8(&raw[off..off + hlen])?;
    if !header.contains(T::DESCR) {
        bail!("{path}: dtype mismatch, header {header}, wanted {}", T::DESCR);
    }
    if header.contains("'fortran_order': True") {
        bail!("{path}: fortran order unsupported");
    }
    let s = header.split("'shape': (").nth(1).context("shape")?;
    let s = &s[..s.find(')').context("shape")?];
    let shape: Vec<usize> = s.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
    let sz = std::mem::size_of::<T>();
    let data = raw[off + hlen..].chunks_exact(sz).map(T::from_le).collect();
    Ok((data, shape))
}
