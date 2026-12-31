use core::fmt;
use serde::{Deserialize, Serialize};

/// 64-bit generational Entity identifier (`index: u32`, `generation: u32`).
#[repr(C)]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

impl Entity {
    pub const INVALID: Self = Self { index: u32::MAX, generation: 0 };

    #[inline(always)]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    #[inline(always)]
    pub const fn from_bits(bits: u64) -> Self {
        Self::new(bits as u32, (bits >> 32) as u32)
    }

    #[inline(always)]
    pub const fn is_valid(self) -> bool {
        self.index != u32::MAX && self.generation != 0
    }
}

impl fmt::Debug for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Entity({}v{})", self.index, self.generation)
    }
}

impl fmt::Display for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "E{}v{}", self.index, self.generation)
    }
}

/// Maps a live entity to its exact archetype table and row index.
#[derive(Copy, Clone, Debug)]
pub struct EntityLocation {
    pub archetype_id: usize,
    pub row: usize,
}
