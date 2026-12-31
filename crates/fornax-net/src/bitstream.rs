//! Arbitrary-width deterministic bit packing and smallest-three quaternion quantization.

use core::f32::consts::FRAC_1_SQRT_2;
use core::fmt;
use fornax_math::{Quat, Vec3};

/// Error produced during bitstream decoding or snapshot reconstruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetError {
    UnexpectedEof,
    InvalidBitWidth(u8),
    InvalidSnapshotData(&'static str),
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of bitstream"),
            Self::InvalidBitWidth(bits) => write!(f, "invalid bit width: {bits}"),
            Self::InvalidSnapshotData(msg) => write!(f, "invalid snapshot data: {msg}"),
        }
    }
}

impl std::error::Error for NetError {}

/// Deterministic little-endian bit-level serializer.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    scratch: u64,
    scratch_bits: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(byte_capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(byte_capacity),
            scratch: 0,
            scratch_bits: 0,
        }
    }

    /// Total number of bits written so far.
    #[inline]
    pub fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.scratch_bits as usize
    }

    /// Writes the lowest `bits` bits of `value` (`0..=32`).
    #[inline]
    pub fn write_bits(&mut self, value: u32, bits: u8) {
        assert!(bits <= 32, "write_bits supports at most 32 bits, got {bits}");
        if bits == 0 {
            return;
        }
        let mask = if bits == 32 {
            u32::MAX as u64
        } else {
            (1u64 << bits) - 1
        };
        let masked = (value as u64) & mask;
        self.scratch |= masked << self.scratch_bits;
        self.scratch_bits += bits as u32;
        while self.scratch_bits >= 8 {
            self.bytes.push((self.scratch & 0xFF) as u8);
            self.scratch >>= 8;
            self.scratch_bits -= 8;
        }
    }

    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.write_bits(u32::from(value), 1);
    }

    #[inline]
    pub fn write_u8(&mut self, value: u8) {
        self.write_bits(u32::from(value), 8);
    }

    #[inline]
    pub fn write_u16(&mut self, value: u16) {
        self.write_bits(u32::from(value), 16);
    }

    #[inline]
    pub fn write_u32(&mut self, value: u32) {
        self.write_bits(value, 32);
    }

    #[inline]
    pub fn write_f32(&mut self, value: f32) {
        self.write_bits(value.to_bits(), 32);
    }

    /// Uniformly quantizes `val` clamped to `[min, max]` into `bits` bits (`1..=32`).
    pub fn write_quantized_f32(&mut self, val: f32, min: f32, max: f32, bits: u8) {
        assert!((1..=32).contains(&bits), "quantized f32 bits must be in 1..=32");
        let max_int = (1u64 << bits) - 1;
        let norm = if max > min {
            ((val - min) / (max - min)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = (norm as f64 * max_int as f64).round().clamp(0.0, max_int as f64) as u32;
        self.write_bits(q, bits);
    }

    /// Quantizes each component of `v` into `bits_per_axis` bits within `[min, max]`.
    pub fn write_quantized_vec3(&mut self, v: Vec3, min: Vec3, max: Vec3, bits_per_axis: u8) {
        self.write_quantized_f32(v.x, min.x, max.x, bits_per_axis);
        self.write_quantized_f32(v.y, min.y, max.y, bits_per_axis);
        self.write_quantized_f32(v.z, min.z, max.z, bits_per_axis);
    }

    /// Compresses a unit [`Quat`] into exactly **32 bits** using smallest-three encoding:
    /// 2 bits for the largest component index + 3 × 10 bits over `[-1/sqrt(2), +1/sqrt(2)]`.
    pub fn write_quantized_quat(&mut self, q: Quat) {
        let q = q.normalize();
        let mut comps = [q.x, q.y, q.z, q.w];

        let mut largest_idx = 0usize;
        let mut largest_abs = comps[0].abs();
        for (i, &c) in comps.iter().enumerate().skip(1) {
            let a = c.abs();
            if a > largest_abs {
                largest_abs = a;
                largest_idx = i;
            }
        }

        // Enforce positive sign on the omitted largest component (`q` and `-q` are identical).
        if comps[largest_idx] < 0.0 {
            for c in &mut comps {
                *c = -*c;
            }
        }

        self.write_bits(largest_idx as u32, 2);
        for (i, &c) in comps.iter().enumerate() {
            if i != largest_idx {
                self.write_quantized_f32(c, -FRAC_1_SQRT_2, FRAC_1_SQRT_2, 10);
            }
        }
    }

    /// Flushes any partial trailing byte (zero-padded in high bits) and returns the packed bytes.
    pub fn finish(mut self) -> Vec<u8> {
        if self.scratch_bits > 0 {
            self.bytes.push((self.scratch & 0xFF) as u8);
            self.scratch = 0;
            self.scratch_bits = 0;
        }
        self.bytes
    }
}

/// Deterministic little-endian bit-level deserializer matching [`BitWriter`].
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    scratch: u64,
    scratch_bits: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, byte_pos: 0, scratch: 0, scratch_bits: 0 }
    }

    /// Number of unread bits remaining in the underlying buffer.
    #[inline]
    pub fn bits_remaining(&self) -> usize {
        (self.bytes.len() - self.byte_pos) * 8 + self.scratch_bits as usize
    }

    /// Reads `bits` bits (`0..=32`) into the low bits of a `u32`.
    #[inline]
    pub fn read_bits(&mut self, bits: u8) -> Result<u32, NetError> {
        if bits > 32 {
            return Err(NetError::InvalidBitWidth(bits));
        }
        if bits == 0 {
            return Ok(0);
        }
        let needed = bits as u32;
        while self.scratch_bits < needed {
            let Some(&next_byte) = self.bytes.get(self.byte_pos) else {
                return Err(NetError::UnexpectedEof);
            };
            self.byte_pos += 1;
            self.scratch |= (next_byte as u64) << self.scratch_bits;
            self.scratch_bits += 8;
        }
        let mask = if bits == 32 {
            u32::MAX as u64
        } else {
            (1u64 << bits) - 1
        };
        let value = (self.scratch & mask) as u32;
        self.scratch >>= needed;
        self.scratch_bits -= needed;
        Ok(value)
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool, NetError> {
        Ok(self.read_bits(1)? != 0)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, NetError> {
        Ok(self.read_bits(8)? as u8)
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16, NetError> {
        Ok(self.read_bits(16)? as u16)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, NetError> {
        self.read_bits(32)
    }

    #[inline]
    pub fn read_f32(&mut self) -> Result<f32, NetError> {
        Ok(f32::from_bits(self.read_bits(32)?))
    }

    /// Reconstructs a quantized `f32` from `bits` bits over `[min, max]`.
    pub fn read_quantized_f32(&mut self, min: f32, max: f32, bits: u8) -> Result<f32, NetError> {
        if !(1..=32).contains(&bits) {
            return Err(NetError::InvalidBitWidth(bits));
        }
        let max_int = (1u64 << bits) - 1;
        let q = self.read_bits(bits)? as f64;
        let norm = q / max_int as f64;
        Ok((min as f64 + norm * (max as f64 - min as f64)) as f32)
    }

    /// Reconstructs a quantized [`Vec3`] packed with [`BitWriter::write_quantized_vec3`].
    pub fn read_quantized_vec3(
        &mut self,
        min: Vec3,
        max: Vec3,
        bits_per_axis: u8,
    ) -> Result<Vec3, NetError> {
        let x = self.read_quantized_f32(min.x, max.x, bits_per_axis)?;
        let y = self.read_quantized_f32(min.y, max.y, bits_per_axis)?;
        let z = self.read_quantized_f32(min.z, max.z, bits_per_axis)?;
        Ok(Vec3::new(x, y, z))
    }

    /// Reconstructs a unit [`Quat`] from a 32-bit smallest-three payload.
    pub fn read_quantized_quat(&mut self) -> Result<Quat, NetError> {
        let largest_idx = self.read_bits(2)? as usize;
        let c0 = self.read_quantized_f32(-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 10)?;
        let c1 = self.read_quantized_f32(-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 10)?;
        let c2 = self.read_quantized_f32(-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 10)?;

        let sum_sq = c0 * c0 + c1 * c1 + c2 * c2;
        let largest = (1.0 - sum_sq).max(0.0).sqrt();
        let small = [c0, c1, c2];

        let mut comps = [0.0f32; 4];
        let mut s_i = 0usize;
        for (i, slot) in comps.iter_mut().enumerate() {
            if i == largest_idx {
                *slot = largest;
            } else {
                *slot = small[s_i];
                s_i += 1;
            }
        }
        Ok(Quat::from_xyzw(comps[0], comps[1], comps[2], comps[3]).normalize())
    }
}
