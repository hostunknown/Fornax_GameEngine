use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use serde::{Deserialize, Serialize};

/// Strongly-typed 64-bit generational handle (`32-bit index` + `32-bit generation`).
#[repr(C)]
#[derive(Serialize, Deserialize)]
pub struct Handle<T> {
    pub index: u32,
    pub generation: u32,
    #[serde(skip)]
    _marker: PhantomData<fn() -> T>,
}

impl<T> Copy for Handle<T> {}
impl<T> Clone for Handle<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> PartialEq for Handle<T> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}
impl<T> Eq for Handle<T> {}
impl<T> Hash for Handle<T> {
    #[inline(always)]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.to_bits().hash(state);
    }
}
impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}v{})", self.index, self.generation)
    }
}

impl<T> Handle<T> {
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
        _marker: PhantomData,
    };

    #[inline(always)]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation, _marker: PhantomData }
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

#[derive(Debug)]
struct Slot {
    generation: u32,
    dense_index: u32, // u32::MAX when free
}

/// Cache-friendly dense generational arena (`SlotMap`).
///
/// - O(1) insertion, removal, and safe generational lookup.
/// - Values are stored in a tightly packed `Vec<T>` for linear cache-friendly iteration.
#[derive(Debug)]
pub struct SlotMap<T> {
    slots: Vec<Slot>,
    free_list: Vec<u32>,
    values: Vec<T>,
    dense_to_slot: Vec<u32>,
}

impl<T> Default for SlotMap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SlotMap<T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            values: Vec::new(),
            dense_to_slot: Vec::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            free_list: Vec::new(),
            values: Vec::with_capacity(cap),
            dense_to_slot: Vec::with_capacity(cap),
        }
    }

    pub fn insert(&mut self, value: T) -> Handle<T> {
        let dense_idx = self.values.len() as u32;
        if let Some(slot_idx) = self.free_list.pop() {
            let slot = &mut self.slots[slot_idx as usize];
            slot.dense_index = dense_idx;
            self.values.push(value);
            self.dense_to_slot.push(slot_idx);
            Handle::new(slot_idx, slot.generation)
        } else {
            let slot_idx = self.slots.len() as u32;
            self.slots.push(Slot { generation: 1, dense_index: dense_idx });
            self.values.push(value);
            self.dense_to_slot.push(slot_idx);
            Handle::new(slot_idx, 1)
        }
    }

    #[inline]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation && slot.dense_index != u32::MAX {
            Some(&self.values[slot.dense_index as usize])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation && slot.dense_index != u32::MAX {
            Some(&mut self.values[slot.dense_index as usize])
        } else {
            None
        }
    }

    #[inline]
    pub fn contains(&self, handle: Handle<T>) -> bool {
        self.slots
            .get(handle.index as usize)
            .is_some_and(|s| s.generation == handle.generation && s.dense_index != u32::MAX)
    }

    pub fn remove(&mut self, handle: Handle<T>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation || slot.dense_index == u32::MAX {
            return None;
        }
        let dense_idx = slot.dense_index as usize;
        slot.dense_index = u32::MAX;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);

        let removed = self.values.swap_remove(dense_idx);
        self.dense_to_slot.swap_remove(dense_idx);
        if dense_idx < self.dense_to_slot.len() {
            let moved_slot = self.dense_to_slot[dense_idx] as usize;
            self.slots[moved_slot].dense_index = dense_idx as u32;
        }
        Some(removed)
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline(always)]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    #[inline(always)]
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<T>, &T)> {
        self.dense_to_slot.iter().zip(self.values.iter()).map(|(&slot_idx, val)| {
            let generation = self.slots[slot_idx as usize].generation;
            (Handle::new(slot_idx, generation), val)
        })
    }

    pub fn clear(&mut self) {
        for &slot_idx in &self.dense_to_slot {
            let slot = &mut self.slots[slot_idx as usize];
            slot.dense_index = u32::MAX;
            slot.generation = slot.generation.wrapping_add(1).max(1);
            self.free_list.push(slot_idx);
        }
        self.values.clear();
        self.dense_to_slot.clear();
    }
}
