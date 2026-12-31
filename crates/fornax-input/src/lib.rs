//! # `fornax-input`
//!
//! Frame-coherent keyboard and mouse input tracking, action bindings, and 1D/2D axis mapping
//! for **Fornax Game Engine**.

pub mod codes;
pub mod mapping;
pub mod state;

pub use codes::{KeyCode, MouseButton};
pub use mapping::{Axis2DBinding, AxisBinding, InputMap, InputTrigger};
pub use state::InputState;

#[cfg(test)]
mod tests {
    use super::*;
    use fornax_math::Vec2;

    #[test]
    fn key_press_hold_release_transitions() {
        let mut input = InputState::new();

        // Initially released.
        assert!(!input.key_pressed(KeyCode::Space));
        assert!(!input.key_just_pressed(KeyCode::Space));
        assert!(!input.key_just_released(KeyCode::Space));

        // Frame 1: Key pressed.
        input.begin_frame();
        input.on_key(KeyCode::Space, true);
        assert!(input.key_pressed(KeyCode::Space));
        assert!(input.key_just_pressed(KeyCode::Space));
        assert!(!input.key_just_released(KeyCode::Space));
        assert!(input.any_key_pressed());

        // Repeat OS key-down within same frame or next frame should NOT re-trigger just_pressed.
        input.end_frame();
        input.begin_frame();
        input.on_key(KeyCode::Space, true);
        assert!(input.key_pressed(KeyCode::Space));
        assert!(!input.key_just_pressed(KeyCode::Space));
        assert!(!input.key_just_released(KeyCode::Space));

        // Frame 3: Key released.
        input.end_frame();
        input.begin_frame();
        input.on_key(KeyCode::Space, false);
        assert!(!input.key_pressed(KeyCode::Space));
        assert!(!input.key_just_pressed(KeyCode::Space));
        assert!(input.key_just_released(KeyCode::Space));
        assert!(!input.any_key_pressed());

        // Frame 4: Edge state cleared.
        input.end_frame();
        assert!(!input.key_pressed(KeyCode::Space));
        assert!(!input.key_just_pressed(KeyCode::Space));
        assert!(!input.key_just_released(KeyCode::Space));

        // Redundant release does not trigger just_released.
        input.on_key(KeyCode::Space, false);
        assert!(!input.key_just_released(KeyCode::Space));
    }

    #[test]
    fn mouse_buttons_and_deltas_reset_cleanly() {
        let mut input = InputState::new();

        input.begin_frame();
        input.on_mouse_button(MouseButton::Left, true);
        input.on_mouse_move(Vec2::new(640.0, 360.0));
        input.on_mouse_motion(Vec2::new(4.5, -2.0));
        input.on_mouse_motion(Vec2::new(1.5, 0.5));
        input.on_scroll(Vec2::new(0.0, 3.0));
        input.on_scroll(Vec2::new(1.0, -1.0));

        assert!(input.mouse_pressed(MouseButton::Left));
        assert!(input.mouse_just_pressed(MouseButton::Left));
        assert!(!input.mouse_pressed(MouseButton::Right));
        assert_eq!(input.mouse_position, Vec2::new(640.0, 360.0));
        assert_eq!(input.mouse_delta, Vec2::new(6.0, -1.5));
        assert_eq!(input.scroll_delta, Vec2::new(1.0, 2.0));

        // End of frame clears deltas and edge states while preserving held button and position.
        input.end_frame();
        assert!(input.mouse_pressed(MouseButton::Left));
        assert!(!input.mouse_just_pressed(MouseButton::Left));
        assert_eq!(input.mouse_position, Vec2::new(640.0, 360.0));
        assert_eq!(input.mouse_delta, Vec2::ZERO);
        assert_eq!(input.scroll_delta, Vec2::ZERO);

        // Release mouse button.
        input.on_mouse_button(MouseButton::Left, false);
        assert!(!input.mouse_pressed(MouseButton::Left));
        assert!(input.mouse_just_released(MouseButton::Left));

        input.begin_frame();
        assert!(!input.mouse_just_released(MouseButton::Left));
    }

    #[test]
    fn action_and_axis_evaluation() {
        let mut input = InputState::new();
        let mut map = InputMap::new();
        map.bind_action("jump", KeyCode::Space);
        map.bind_action("fire", MouseButton::Left);
        map.bind_axis("move_x", KeyCode::KeyD, KeyCode::KeyA);
        map.bind_axis("move_y", KeyCode::KeyW, KeyCode::KeyS);
        map.bind_axis_2d("move", KeyCode::D, KeyCode::A, KeyCode::W, KeyCode::S);

        // Press jump and move right + up simultaneously.
        input.on_key(KeyCode::Space, true);
        input.on_key(KeyCode::D, true);
        input.on_key(KeyCode::W, true);
        input.on_mouse_button(MouseButton::Left, true);

        assert!(map.action_pressed("jump", &input));
        assert!(map.action_just_pressed("jump", &input));
        assert!(map.action_pressed("fire", &input));
        assert!(!map.action_pressed("nonexistent", &input));

        assert_eq!(map.axis_value("move_x", &input), 1.0);
        assert_eq!(map.axis_value("move_y", &input), 1.0);

        // Diagonal 2D axis is normalized to unit length; raw retains (1, 1).
        let raw = map.axis_2d_raw("move", &input);
        assert_eq!(raw, Vec2::new(1.0, 1.0));
        let norm = map.axis_2d_value("move", &input);
        assert!((norm.length() - 1.0).abs() < 1e-5);
        assert!((norm.x - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((norm.y - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);

        // Opposing keys cancel cleanly to 0.0.
        input.end_frame();
        input.on_key(KeyCode::A, true);
        assert!(!map.action_just_pressed("jump", &input));
        assert!(map.action_pressed("jump", &input));
        assert_eq!(map.axis_value("move_x", &input), 0.0);

        // Releasing positive leaves negative (-1.0).
        input.on_key(KeyCode::D, false);
        assert_eq!(map.axis_value("move_x", &input), -1.0);

        // Focus-loss clear resets everything.
        input.clear();
        assert!(!map.action_pressed("jump", &input));
        assert_eq!(map.axis_value("move_x", &input), 0.0);
        assert_eq!(map.axis_2d_value("move", &input), Vec2::ZERO);
    }

    #[test]
    fn high_key_codes_fit_in_bitmask() {
        const { assert!(KeyCode::COUNT <= 128) };
        let mut input = InputState::new();
        for key in [KeyCode::A, KeyCode::F12, KeyCode::BracketLeft, KeyCode::Comma] {
            input.on_key(key, true);
            assert!(input.key_pressed(key));
            assert!(input.key_just_pressed(key));
        }
    }
}
