use crate::font::glyph_uv;
use bytemuck::{Pod, Zeroable};
use fornax_math::{Color, Vec2};

/// GPU-instanced UI quad (64 bytes, directly uploaded to storage/vertex instance buffer).
///
/// `mode == 0.0` renders an anti-aliased SDF rounded rectangle with optional border;
/// `mode == 1.0` renders a crisp font glyph sampled from the embedded font atlas.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct UiQuad {
    pub rect: [f32; 4],         // x, y, width, height (pixels)
    pub uv: [f32; 4],           // u0, v0, u1, v1
    pub color: [f32; 4],        // linear/srgb fill RGBA
    pub border_color: [f32; 4], // border RGBA
    pub params: [f32; 4],       // corner_radius, border_width, mode (0=SDF rect, 1=glyph), softness
}

#[derive(Copy, Clone, Debug)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl UiRect {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline(always)]
    pub fn contains(&self, p: Vec2) -> bool {
        p.x >= self.x && p.x <= self.x + self.w && p.y >= self.y && p.y <= self.y + self.h
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct UiInput {
    pub screen_size: Vec2,
    pub mouse_pos: Vec2,
    pub mouse_down: bool,
    pub mouse_just_pressed: bool,
}

/// Fornax Studio visual design palette (sleek dark obsidian glass + warm amber/cyan accents).
#[derive(Copy, Clone, Debug)]
pub struct UiTheme {
    pub panel_bg: Color,
    pub panel_header: Color,
    pub panel_border: Color,
    pub accent: Color,
    pub accent_alt: Color,
    pub text_primary: Color,
    pub text_muted: Color,
    pub button_bg: Color,
    pub button_hover: Color,
    pub button_active: Color,
    pub good: Color,
    pub warn: Color,
}

impl Default for UiTheme {
    fn default() -> Self {
        Self {
            panel_bg: Color::rgba(0.055, 0.062, 0.082, 0.86),
            panel_header: Color::rgba(0.09, 0.105, 0.14, 0.94),
            panel_border: Color::rgba(0.24, 0.28, 0.36, 0.65),
            accent: Color::rgba(0.98, 0.62, 0.16, 1.0),     // Fornax Solar Amber
            accent_alt: Color::rgba(0.18, 0.78, 0.96, 1.0), // Stellar Cyan
            text_primary: Color::rgba(0.94, 0.95, 0.98, 1.0),
            text_muted: Color::rgba(0.62, 0.67, 0.76, 1.0),
            button_bg: Color::rgba(0.12, 0.14, 0.19, 0.92),
            button_hover: Color::rgba(0.19, 0.22, 0.30, 0.96),
            button_active: Color::rgba(0.98, 0.62, 0.16, 0.92),
            good: Color::rgba(0.22, 0.88, 0.48, 1.0),
            warn: Color::rgba(0.98, 0.42, 0.26, 1.0),
        }
    }
}

/// Immediate-mode GPU-batched UI builder emitting a single flat `Vec<UiQuad>` each frame.
pub struct UiContext {
    pub theme: UiTheme,
    pub input: UiInput,
    quads: Vec<UiQuad>,
    pub pointer_captured: bool,
}

impl Default for UiContext {
    fn default() -> Self {
        Self::new()
    }
}

impl UiContext {
    pub fn new() -> Self {
        Self {
            theme: UiTheme::default(),
            input: UiInput::default(),
            quads: Vec::with_capacity(2048),
            pointer_captured: false,
        }
    }

    pub fn begin_frame(&mut self, input: UiInput) {
        self.input = input;
        self.quads.clear();
        self.pointer_captured = false;
    }

    #[inline(always)]
    pub fn quads(&self) -> &[UiQuad] {
        &self.quads
    }

    pub fn draw_rect(
        &mut self,
        rect: UiRect,
        color: Color,
        border_color: Color,
        corner_radius: f32,
        border_width: f32,
    ) {
        self.quads.push(UiQuad {
            rect: [rect.x, rect.y, rect.w, rect.h],
            uv: [0.0, 0.0, 1.0, 1.0],
            color: color.to_array(),
            border_color: border_color.to_array(),
            params: [corner_radius, border_width, 0.0, 1.0],
        });
    }

    /// Draws the embedded Fornax brand emblem (`mode = 2.0`) clipped cleanly to a rounded rect.
    pub fn draw_logo(&mut self, rect: UiRect, corner_radius: f32) {
        self.quads.push(UiQuad {
            rect: [rect.x, rect.y, rect.w, rect.h],
            uv: [0.0, 0.0, 1.0, 1.0],
            color: Color::WHITE.to_array(),
            border_color: self.theme.accent.to_array(),
            params: [corner_radius, 1.0, 2.0, 1.0],
        });
    }

    /// Draws crisp monospace ASCII text using the embedded font atlas.
    pub fn draw_text(&mut self, x: f32, y: f32, text: &str, scale: f32, color: Color) {
        let adv = 8.0 * scale;
        let h = 8.0 * scale;
        let mut cx = x;
        for ch in text.chars() {
            if ch == '\n' {
                cx = x;
                continue;
            }
            if ch != ' ' {
                let uv = glyph_uv(ch);
                self.quads.push(UiQuad {
                    rect: [cx, y, adv, h],
                    uv,
                    color: color.to_array(),
                    border_color: [0.0; 4],
                    params: [0.0, 0.0, 1.0, 0.0],
                });
            }
            cx += adv;
        }
    }

    /// Draws a titled dockable glass panel and returns its inner content rect.
    pub fn panel(&mut self, rect: UiRect, title: &str) -> UiRect {
        if rect.contains(self.input.mouse_pos) {
            self.pointer_captured = true;
        }
        self.draw_rect(rect, self.theme.panel_bg, self.theme.panel_border, 8.0, 1.2);
        let header = UiRect::new(rect.x + 1.0, rect.y + 1.0, rect.w - 2.0, 26.0);
        self.draw_rect(header, self.theme.panel_header, Color::TRANSPARENT, 7.0, 0.0);
        // Accent pill indicator
        self.draw_rect(
            UiRect::new(rect.x + 10.0, rect.y + 8.0, 4.0, 12.0),
            self.theme.accent,
            Color::TRANSPARENT,
            2.0,
            0.0,
        );
        self.draw_text(rect.x + 20.0, rect.y + 9.0, title, 1.4, self.theme.text_primary);
        UiRect::new(rect.x + 10.0, rect.y + 34.0, rect.w - 20.0, (rect.h - 42.0).max(0.0))
    }

    /// Interactive rounded button; returns `true` when clicked.
    pub fn button(&mut self, rect: UiRect, label: &str, active: bool) -> bool {
        let hovered = rect.contains(self.input.mouse_pos);
        if hovered {
            self.pointer_captured = true;
        }
        let clicked = hovered && self.input.mouse_just_pressed;
        let bg = if active {
            self.theme.button_active
        } else if hovered {
            self.theme.button_hover
        } else {
            self.theme.button_bg
        };
        let border = if active || hovered { self.theme.accent } else { self.theme.panel_border };
        self.draw_rect(rect, bg, border, 5.0, 1.0);
        let text_w = label.len() as f32 * 8.0 * 1.25;
        let tx = rect.x + ((rect.w - text_w) * 0.5).max(6.0);
        let ty = rect.y + (rect.h - 10.0) * 0.5;
        let txt_color = if active { Color::rgba(0.04, 0.05, 0.07, 1.0) } else { self.theme.text_primary };
        self.draw_text(tx, ty, label, 1.25, txt_color);
        clicked
    }

    /// Horizontal interactive slider in `[min, max]`; returns `true` if value changed.
    pub fn slider(&mut self, rect: UiRect, label: &str, value: &mut f32, min: f32, max: f32) -> bool {
        let hovered = rect.contains(self.input.mouse_pos);
        if hovered {
            self.pointer_captured = true;
        }
        let mut changed = false;
        let track = UiRect::new(rect.x, rect.y + 15.0, rect.w, 8.0);
        if hovered && self.input.mouse_down {
            let t = ((self.input.mouse_pos.x - track.x) / track.w.max(1.0)).clamp(0.0, 1.0);
            *value = min + (max - min) * t;
            changed = true;
        }
        let t = ((*value - min) / (max - min).max(1e-5)).clamp(0.0, 1.0);
        self.draw_text(rect.x, rect.y, &format!("{label}: {value:.2}"), 1.2, self.theme.text_muted);
        self.draw_rect(track, Color::rgba(0.14, 0.16, 0.22, 1.0), self.theme.panel_border, 4.0, 1.0);
        let fill = UiRect::new(track.x, track.y, (track.w * t).max(4.0), track.h);
        self.draw_rect(fill, self.theme.accent, Color::TRANSPARENT, 4.0, 0.0);
        changed
    }

    /// Draws a live bar-graph sparkline (e.g., per-frame frametime history).
    pub fn sparkline(&mut self, rect: UiRect, samples: &[f32], max_val: f32) {
        self.draw_rect(
            rect,
            Color::rgba(0.03, 0.035, 0.05, 0.9),
            self.theme.panel_border,
            4.0,
            1.0,
        );
        if samples.is_empty() {
            return;
        }
        let max_bars = ((rect.w - 4.0) / 3.0).floor().max(1.0) as usize;
        let start = samples.len().saturating_sub(max_bars);
        let visible = &samples[start..];
        let bar_w = ((rect.w - 4.0) / visible.len().max(1) as f32).max(1.5);
        for (i, &val) in visible.iter().enumerate() {
            let norm = (val / max_val.max(0.1)).clamp(0.04, 1.0);
            let h = (rect.h - 4.0) * norm;
            let color = if val <= 8.5 {
                self.theme.good
            } else if val <= 16.7 {
                self.theme.accent
            } else {
                self.theme.warn
            };
            self.draw_rect(
                UiRect::new(
                    rect.x + 2.0 + i as f32 * bar_w,
                    rect.y + rect.h - 2.0 - h,
                    (bar_w - 0.8).max(1.0),
                    h,
                ),
                color,
                Color::TRANSPARENT,
                1.0,
                0.0,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_font_atlas_rgba8;

    #[test]
    fn ui_batching_and_font_atlas() {
        let atlas = generate_font_atlas_rgba8();
        assert_eq!(atlas.len(), (crate::ATLAS_WIDTH * crate::ATLAS_HEIGHT * 4) as usize);
        let mut ui = UiContext::new();
        ui.begin_frame(UiInput {
            screen_size: Vec2::new(1920.0, 1080.0),
            mouse_pos: Vec2::new(60.0, 60.0),
            mouse_down: true,
            mouse_just_pressed: true,
        });
        let inner = ui.panel(UiRect::new(10.0, 10.0, 260.0, 200.0), "FORNAX STUDIO");
        assert!(ui.button(UiRect::new(inner.x, inner.y, 120.0, 32.0), "PLAY", false));
        ui.sparkline(UiRect::new(inner.x, inner.y + 40.0, 200.0, 48.0), &[4.2, 5.1, 6.0], 16.6);
        assert!(ui.quads().len() > 20);
    }
}
