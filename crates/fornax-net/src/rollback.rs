//! Deterministic input history and rollback ring buffer for prediction/resimulation.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Compact 8-byte deterministic player input sample for a single simulation tick.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize)]
pub struct InputFrame {
    pub tick: u32,
    pub move_x: i8,
    pub move_y: i8,
    pub buttons: u16,
}

impl InputFrame {
    #[inline]
    pub const fn new(tick: u32, move_x: i8, move_y: i8, buttons: u16) -> Self {
        Self { tick, move_x, move_y, buttons }
    }

    /// Compares input payload fields (`move_x`, `move_y`, `buttons`) independent of tick metadata.
    #[inline]
    pub const fn inputs_equal(self, other: Self) -> bool {
        self.move_x == other.move_x
            && self.move_y == other.move_y
            && self.buttons == other.buttons
    }
}

/// Single stored simulation history frame inside [`RollbackBuffer`].
#[derive(Clone, Debug, PartialEq)]
pub struct RollbackEntry<S> {
    pub tick: u32,
    pub state: S,
    pub local_input: InputFrame,
    pub remote_input: InputFrame,
    pub remote_confirmed: bool,
}

/// Fixed-capacity ring buffer storing `(tick, state, local_input, remote_input)` history
/// for misprediction detection, deterministic rewind, and forward resimulation.
#[derive(Clone, Debug)]
pub struct RollbackBuffer<S> {
    entries: Vec<Option<RollbackEntry<S>>>,
    latest_tick: Option<u32>,
}

impl<S> RollbackBuffer<S> {
    /// Creates a rollback ring buffer storing up to `capacity` simulation ticks (`capacity >= 1`).
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "RollbackBuffer capacity must be >= 1");
        let mut entries = Vec::with_capacity(capacity);
        entries.resize_with(capacity, || None);
        Self { entries, latest_tick: None }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn latest_tick(&self) -> Option<u32> {
        self.latest_tick
    }

    #[inline]
    fn slot_index(&self, tick: u32) -> usize {
        (tick as usize) % self.entries.len()
    }

    /// Records the pre-step `state` along with `local_input` and predicted `remote_input` for `tick`.
    pub fn record(
        &mut self,
        tick: u32,
        state: S,
        local_input: InputFrame,
        remote_input: InputFrame,
    ) {
        let idx = self.slot_index(tick);
        self.entries[idx] = Some(RollbackEntry {
            tick,
            state,
            local_input,
            remote_input,
            remote_confirmed: false,
        });
        self.latest_tick = Some(match self.latest_tick {
            Some(prev) => prev.max(tick),
            None => tick,
        });
    }

    /// Retrieves the stored entry for `tick` if still inside the ring window.
    pub fn get(&self, tick: u32) -> Option<&RollbackEntry<S>> {
        let idx = self.slot_index(tick);
        self.entries[idx].as_ref().filter(|e| e.tick == tick)
    }

    /// Retrieves the stored state snapshot at the start of `tick`.
    pub fn get_state(&self, tick: u32) -> Option<&S> {
        self.get(tick).map(|e| &e.state)
    }

    /// Checks whether `confirmed_remote_input` at `tick` differs from the predicted input.
    ///
    /// Always marks the entry confirmed and updates its stored `remote_input` when different.
    /// Returns `Some(tick)` when a rollback/resimulation is required, or `None` if prediction matched
    /// (or if `tick` is no longer in the ring buffer).
    pub fn detect_misprediction(
        &mut self,
        tick: u32,
        confirmed_remote_input: InputFrame,
    ) -> Option<u32> {
        let idx = self.slot_index(tick);
        let entry = self.entries[idx].as_mut().filter(|e| e.tick == tick)?;
        entry.remote_confirmed = true;
        if !entry.remote_input.inputs_equal(confirmed_remote_input) {
            entry.remote_input = confirmed_remote_input;
            Some(tick)
        } else {
            None
        }
    }

    /// Clears all buffered history.
    pub fn clear(&mut self) {
        for slot in &mut self.entries {
            *slot = None;
        }
        self.latest_tick = None;
    }
}

impl<S: Clone> RollbackBuffer<S> {
    /// Returns a cloned snapshot of the pre-step state at `tick` for manual rewind.
    pub fn rewind_state(&self, tick: u32) -> Option<S> {
        self.get_state(tick).cloned()
    }

    /// Rewinds to `from_tick` and deterministically resimulates every tick through `latest_tick`,
    /// updating stored pre-tick states along the way and returning the final post-`latest_tick` state.
    pub fn rewind_and_resimulate<F>(&mut self, from_tick: u32, mut step: F) -> Option<S>
    where
        F: FnMut(&S, InputFrame, InputFrame) -> S,
    {
        let end_tick = self.latest_tick?;
        if from_tick > end_tick {
            return None;
        }
        let mut current_state = self.get(from_tick)?.state.clone();

        for t in from_tick..=end_tick {
            let idx = self.slot_index(t);
            let entry = self.entries[idx].as_mut().filter(|e| e.tick == t)?;
            entry.state = current_state.clone();
            let local = entry.local_input;
            let remote = entry.remote_input;
            current_state = step(&current_state, local, remote);
        }

        Some(current_state)
    }
}
