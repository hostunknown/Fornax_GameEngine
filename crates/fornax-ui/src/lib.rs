//! # `fornax-ui`
//!
//! Hardware-accelerated, zero-dependency Immediate-Mode SDF 2D UI for **Fornax Engine** and **Fornax Studio**.
//! Emits a flat, single-draw-call GPU instance list (`Vec<UiQuad>`) plus an embedded crisp ASCII font atlas.

pub mod font;
pub mod widgets;

pub use font::{generate_font_atlas_rgba8, ATLAS_HEIGHT, ATLAS_WIDTH, GLYPH_H, GLYPH_W};
pub use widgets::{UiContext, UiInput, UiQuad, UiRect, UiTheme};
