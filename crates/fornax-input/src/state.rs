use fornax_math::Vec2;

use crate::codes::{KeyCode, MouseButton};

/// Zero-allocation, frame-coherent keyboard and mouse state.
///
/// Edge states (`just_pressed`, `just_released`) and per-frame deltas (`mouse_delta`,
/// `scroll_delta`) remain valid for the entire frame and are cleared by calling
/// [`InputState::begin_frame`] or [`InputState::end_frame`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputState {
    keys_pressed: u128,
    keys_just_pressed: u128,
    keys_just_released: u128,
    mouse_pressed: u8,
    mouse_just_pressed: u8,
    mouse_just_released: u8,
    /// Current cursor position in window coordinates.
    pub mouse_position: Vec2,
    /// Accumulated relative mouse motion since the last frame reset.
    pub mouse_delta: Vec2,
    /// Accumulated scroll wheel delta since the last frame reset.
    pub scroll_delta: Vec2,
}

impl InputState {
    /// Creates a new blank input state with no keys pressed and zeroed mouse vectors.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears per-frame edge transitions and accumulated mouse/scroll deltas at frame start.
    ///
    /// Held keys, held mouse buttons, and `mouse_position` are preserved.
    #[inline]
    pub fn begin_frame(&mut self) {
        self.reset_frame_transients();
    }

    /// Clears per-frame edge transitions and accumulated mouse/scroll deltas at frame end.
    ///
    /// Held keys, held mouse buttons, and `mouse_position` are preserved.
    #[inline]
    pub fn end_frame(&mut self) {
        self.reset_frame_transients();
    }

    #[inline]
    fn reset_frame_transients(&mut self) {
        self.keys_just_pressed = 0;
        self.keys_just_released = 0;
        self.mouse_just_pressed = 0;
        self.mouse_just_released = 0;
        self.mouse_delta = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
    }

    /// Clears all pressed states, edge states, and deltas (e.g., when the window loses focus).
    #[inline]
    pub fn clear(&mut self) {
        self.keys_pressed = 0;
        self.mouse_pressed = 0;
        self.reset_frame_transients();
    }

    /// Feeds a keyboard press/release event into the input state.
    ///
    /// Repeated `pressed == true` events for an already-held key do not re-trigger `just_pressed`.
    #[inline]
    pub fn on_key(&mut self, code: KeyCode, pressed: bool) {
        let mask = code.bit();
        let was_pressed = (self.keys_pressed & mask) != 0;
        if pressed {
            if !was_pressed {
                self.keys_just_pressed |= mask;
            }
            self.keys_pressed |= mask;
        } else {
            if was_pressed {
                self.keys_just_released |= mask;
            }
            self.keys_pressed &= !mask;
        }
    }

    /// Feeds a mouse button press/release event into the input state.
    #[inline]
    pub fn on_mouse_button(&mut self, btn: MouseButton, pressed: bool) {
        let mask = btn.bit();
        let was_pressed = (self.mouse_pressed & mask) != 0;
        if pressed {
            if !was_pressed {
                self.mouse_just_pressed |= mask;
            }
            self.mouse_pressed |= mask;
        } else {
            if was_pressed {
                self.mouse_just_released |= mask;
            }
            self.mouse_pressed &= !mask;
        }
    }

    /// Updates the absolute cursor position.
    #[inline]
    pub fn on_mouse_move(&mut self, pos: Vec2) {
        self.mouse_position = pos;
    }

    /// Accumulates relative mouse motion delta for the current frame.
    #[inline]
    pub fn on_mouse_motion(&mut self, delta: Vec2) {
        self.mouse_delta += delta;
    }

    /// Accumulates scroll wheel delta for the current frame.
    #[inline]
    pub fn on_scroll(&mut self, delta: Vec2) {
        self.scroll_delta += delta;
    }

    /// Returns `true` while `code` is currently held down.
    #[inline(always)]
    pub const fn key_pressed(&self, code: KeyCode) -> bool {
        (self.keys_pressed & code.bit()) != 0
    }

    /// Returns `true` only on the frame `code` transitioned from released to pressed.
    #[inline(always)]
    pub const fn key_just_pressed(&self, code: KeyCode) -> bool {
        (self.keys_just_pressed & code.bit()) != 0
    }

    /// Returns `true` only on the frame `code` transitioned from pressed to released.
    #[inline(always)]
    pub const fn key_just_released(&self, code: KeyCode) -> bool {
        (self.keys_just_released & code.bit()) != 0
    }

    /// Returns `true` while `btn` is currently held down.
    #[inline(always)]
    pub const fn mouse_pressed(&self, btn: MouseButton) -> bool {
        (self.mouse_pressed & btn.bit()) != 0
    }

    /// Returns `true` only on the frame `btn` transitioned from released to pressed.
    #[inline(always)]
    pub const fn mouse_just_pressed(&self, btn: MouseButton) -> bool {
        (self.mouse_just_pressed & btn.bit()) != 0
    }

    /// Returns `true` only on the frame `btn` transitioned from pressed to released.
    #[inline(always)]
    pub const fn mouse_just_released(&self, btn: MouseButton) -> bool {
        (self.mouse_just_released & btn.bit()) != 0
    }

    /// Returns `true` if any keyboard key is currently pressed.
    #[inline(always)]
    pub const fn any_key_pressed(&self) -> bool {
        self.keys_pressed != 0
    }

    /// Returns `true` if any mouse button is currently pressed.
    #[inline(always)]
    pub const fn any_mouse_pressed(&self) -> bool {
        self.mouse_pressed != 0
    }

    /// Returns the latest cursor position.
    #[inline(always)]
    pub const fn mouse_position(&self) -> Vec2 {
        self.mouse_position
    }

    /// Returns the accumulated mouse motion delta for the current frame.
    #[inline(always)]
    pub const fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Returns the accumulated scroll delta for the current frame.
    #[inline(always)]
    pub const fn scroll_delta(&self) -> Vec2 {
        self.scroll_delta
    }
}
