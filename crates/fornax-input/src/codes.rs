use serde::{Deserialize, Serialize};

/// Hardware-independent keyboard key codes.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    A = 0,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Key0,
    Key1,
    Key2,
    Key3,
    Key4,
    Key5,
    Key6,
    Key7,
    Key8,
    Key9,
    Space,
    ShiftLeft,
    ControlLeft,
    AltLeft,
    Escape,
    Enter,
    Tab,
    Backspace,
    Up,
    Down,
    Left,
    Right,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    BracketLeft,
    BracketRight,
    Minus,
    Equal,
    Period,
    Comma,
}

#[allow(non_upper_case_globals)]
impl KeyCode {
    /// Total number of `KeyCode` variants.
    pub const COUNT: usize = (Self::Comma as usize) + 1;

    // Ergonomic `KeyA`..`KeyZ` aliases matching winit-style naming alongside `A`..`Z`.
    pub const KeyA: Self = Self::A;
    pub const KeyB: Self = Self::B;
    pub const KeyC: Self = Self::C;
    pub const KeyD: Self = Self::D;
    pub const KeyE: Self = Self::E;
    pub const KeyF: Self = Self::F;
    pub const KeyG: Self = Self::G;
    pub const KeyH: Self = Self::H;
    pub const KeyI: Self = Self::I;
    pub const KeyJ: Self = Self::J;
    pub const KeyK: Self = Self::K;
    pub const KeyL: Self = Self::L;
    pub const KeyM: Self = Self::M;
    pub const KeyN: Self = Self::N;
    pub const KeyO: Self = Self::O;
    pub const KeyP: Self = Self::P;
    pub const KeyQ: Self = Self::Q;
    pub const KeyR: Self = Self::R;
    pub const KeyS: Self = Self::S;
    pub const KeyT: Self = Self::T;
    pub const KeyU: Self = Self::U;
    pub const KeyV: Self = Self::V;
    pub const KeyW: Self = Self::W;
    pub const KeyX: Self = Self::X;
    pub const KeyY: Self = Self::Y;
    pub const KeyZ: Self = Self::Z;

    /// Returns the dense zero-based index for this key.
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the single-bit mask representing this key inside a `u128` bitset.
    #[inline(always)]
    pub(crate) const fn bit(self) -> u128 {
        1u128 << (self as u8)
    }
}

/// Mouse button identifiers.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MouseButton {
    Left = 0,
    Right = 1,
    Middle = 2,
}

impl MouseButton {
    /// Total number of `MouseButton` variants.
    pub const COUNT: usize = 3;

    /// Returns the dense zero-based index for this mouse button.
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the single-bit mask representing this mouse button inside a `u8` bitset.
    #[inline(always)]
    pub(crate) const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}
