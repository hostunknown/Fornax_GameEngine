use std::collections::HashMap;

use fornax_math::Vec2;
use serde::{Deserialize, Serialize};

use crate::codes::{KeyCode, MouseButton};
use crate::state::InputState;

/// A single digital input trigger (keyboard key or mouse button).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputTrigger {
    Key(KeyCode),
    Mouse(MouseButton),
}

impl InputTrigger {
    #[inline]
    pub fn is_pressed(self, input: &InputState) -> bool {
        match self {
            Self::Key(k) => input.key_pressed(k),
            Self::Mouse(b) => input.mouse_pressed(b),
        }
    }

    #[inline]
    pub fn is_just_pressed(self, input: &InputState) -> bool {
        match self {
            Self::Key(k) => input.key_just_pressed(k),
            Self::Mouse(b) => input.mouse_just_pressed(b),
        }
    }

    #[inline]
    pub fn is_just_released(self, input: &InputState) -> bool {
        match self {
            Self::Key(k) => input.key_just_released(k),
            Self::Mouse(b) => input.mouse_just_released(b),
        }
    }
}

impl From<KeyCode> for InputTrigger {
    #[inline]
    fn from(code: KeyCode) -> Self {
        Self::Key(code)
    }
}

impl From<MouseButton> for InputTrigger {
    #[inline]
    fn from(btn: MouseButton) -> Self {
        Self::Mouse(btn)
    }
}

/// A 1D digital axis pair contributing `+1.0` for `positive` and `-1.0` for `negative`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AxisBinding {
    pub positive: InputTrigger,
    pub negative: InputTrigger,
}

impl AxisBinding {
    #[inline]
    pub fn evaluate(self, input: &InputState) -> f32 {
        let pos = if self.positive.is_pressed(input) { 1.0 } else { 0.0 };
        let neg = if self.negative.is_pressed(input) { 1.0 } else { 0.0 };
        pos - neg
    }
}

/// A 2D digital axis binding composed of horizontal (`x`) and vertical (`y`) axis pairs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Axis2DBinding {
    pub x: Vec<AxisBinding>,
    pub y: Vec<AxisBinding>,
}

impl Axis2DBinding {
    #[inline]
    pub fn evaluate_raw(&self, input: &InputState) -> Vec2 {
        let x: f32 = self.x.iter().map(|b| b.evaluate(input)).sum::<f32>().clamp(-1.0, 1.0);
        let y: f32 = self.y.iter().map(|b| b.evaluate(input)).sum::<f32>().clamp(-1.0, 1.0);
        Vec2::new(x, y)
    }

    #[inline]
    pub fn evaluate_clamped(&self, input: &InputState) -> Vec2 {
        let v = self.evaluate_raw(input);
        let len_sq = v.length_squared();
        if len_sq > 1.0 {
            v * (1.0 / len_sq.sqrt())
        } else {
            v
        }
    }
}

/// Configurable named action and 1D/2D axis input map.
///
/// Multiple bindings may be registered under the same action or axis name (for example,
/// binding both `D`/`A` and `Right`/`Left` to `"move_x"`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InputMap {
    actions: HashMap<String, Vec<InputTrigger>>,
    axes_1d: HashMap<String, Vec<AxisBinding>>,
    axes_2d: HashMap<String, Axis2DBinding>,
}

impl InputMap {
    /// Creates an empty `InputMap`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a standard first-person / 3D camera control map (WASD + arrows, Space jump,
    /// Shift sprint, Control crouch, Mouse Left/Right fire, Escape pause).
    pub fn fps_default() -> Self {
        let mut map = Self::new();
        map.bind_action("jump", KeyCode::Space);
        map.bind_action("sprint", KeyCode::ShiftLeft);
        map.bind_action("crouch", KeyCode::ControlLeft);
        map.bind_action("fire", MouseButton::Left);
        map.bind_action("alt_fire", MouseButton::Right);
        map.bind_action("pause", KeyCode::Escape);

        map.bind_axis("move_x", KeyCode::D, KeyCode::A);
        map.bind_axis("move_x", KeyCode::Right, KeyCode::Left);
        map.bind_axis("move_y", KeyCode::W, KeyCode::S);
        map.bind_axis("move_y", KeyCode::Up, KeyCode::Down);

        map.bind_axis_2d("move", KeyCode::D, KeyCode::A, KeyCode::W, KeyCode::S);
        map.bind_axis_2d("move", KeyCode::Right, KeyCode::Left, KeyCode::Up, KeyCode::Down);
        map
    }

    /// Binds a key or mouse button trigger to a named action.
    ///
    /// Duplicate triggers on the same action are ignored.
    pub fn bind_action(
        &mut self,
        name: impl Into<String>,
        trigger: impl Into<InputTrigger>,
    ) -> &mut Self {
        let trigger = trigger.into();
        let entry = self.actions.entry(name.into()).or_default();
        if !entry.contains(&trigger) {
            entry.push(trigger);
        }
        self
    }

    /// Removes all bindings for a named action.
    pub fn unbind_action(&mut self, name: &str) -> bool {
        self.actions.remove(name).is_some()
    }

    /// Binds a positive/negative trigger pair to a named 1D axis.
    pub fn bind_axis(
        &mut self,
        name: impl Into<String>,
        positive: impl Into<InputTrigger>,
        negative: impl Into<InputTrigger>,
    ) -> &mut Self {
        let binding = AxisBinding {
            positive: positive.into(),
            negative: negative.into(),
        };
        let entry = self.axes_1d.entry(name.into()).or_default();
        if !entry.contains(&binding) {
            entry.push(binding);
        }
        self
    }

    /// Removes all bindings for a named 1D axis.
    pub fn unbind_axis(&mut self, name: &str) -> bool {
        self.axes_1d.remove(name).is_some()
    }

    /// Binds directional triggers (`right` = `+X`, `left` = `-X`, `up` = `+Y`, `down` = `-Y`)
    /// to a named 2D axis.
    pub fn bind_axis_2d(
        &mut self,
        name: impl Into<String>,
        right: impl Into<InputTrigger>,
        left: impl Into<InputTrigger>,
        up: impl Into<InputTrigger>,
        down: impl Into<InputTrigger>,
    ) -> &mut Self {
        let x_binding = AxisBinding {
            positive: right.into(),
            negative: left.into(),
        };
        let y_binding = AxisBinding {
            positive: up.into(),
            negative: down.into(),
        };
        let entry = self
            .axes_2d
            .entry(name.into())
            .or_insert_with(|| Axis2DBinding {
                x: Vec::new(),
                y: Vec::new(),
            });
        if !entry.x.contains(&x_binding) {
            entry.x.push(x_binding);
        }
        if !entry.y.contains(&y_binding) {
            entry.y.push(y_binding);
        }
        self
    }

    /// Removes all bindings for a named 2D axis.
    pub fn unbind_axis_2d(&mut self, name: &str) -> bool {
        self.axes_2d.remove(name).is_some()
    }

    /// Returns `true` if any trigger bound to `name` is currently held down.
    #[inline]
    pub fn action_pressed(&self, name: &str, input: &InputState) -> bool {
        self.actions
            .get(name)
            .is_some_and(|triggers| triggers.iter().any(|t| t.is_pressed(input)))
    }

    /// Returns `true` if any trigger bound to `name` was just pressed this frame.
    #[inline]
    pub fn action_just_pressed(&self, name: &str, input: &InputState) -> bool {
        self.actions
            .get(name)
            .is_some_and(|triggers| triggers.iter().any(|t| t.is_just_pressed(input)))
    }

    /// Returns `true` if any trigger bound to `name` was just released this frame.
    #[inline]
    pub fn action_just_released(&self, name: &str, input: &InputState) -> bool {
        self.actions
            .get(name)
            .is_some_and(|triggers| triggers.iter().any(|t| t.is_just_released(input)))
    }

    /// Evaluates a named 1D axis in `[-1.0, 1.0]`. Returns `0.0` if the axis is unbound.
    #[inline]
    pub fn axis_value(&self, name: &str, input: &InputState) -> f32 {
        self.axes_1d.get(name).map_or(0.0, |bindings| {
            bindings
                .iter()
                .map(|b| b.evaluate(input))
                .sum::<f32>()
                .clamp(-1.0, 1.0)
        })
    }

    /// Evaluates a named 2D axis, clamping its length to `1.0` so diagonal movement is unit speed.
    /// Returns `Vec2::ZERO` if unbound.
    #[inline]
    pub fn axis_2d_value(&self, name: &str, input: &InputState) -> Vec2 {
        self.axes_2d
            .get(name)
            .map_or(Vec2::ZERO, |binding| binding.evaluate_clamped(input))
    }

    /// Evaluates a named 2D axis without diagonal normalization (`x` and `y` each in `[-1.0, 1.0]`).
    #[inline]
    pub fn axis_2d_raw(&self, name: &str, input: &InputState) -> Vec2 {
        self.axes_2d
            .get(name)
            .map_or(Vec2::ZERO, |binding| binding.evaluate_raw(input))
    }
}
