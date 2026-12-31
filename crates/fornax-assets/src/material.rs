use fornax_math::{Color, Vec3};
use serde::{Deserialize, Serialize};

/// Physically Based Rendering material descriptor (metallic-roughness + emissive + procedural surface).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PbrMaterial {
    pub name: String,
    pub base_color: Color,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: Vec3,
    pub emissive_strength: f32,
    /// Procedural / bound texture set index:
    /// `0 = Smooth/Untextured`, `1 = Architectural Studio Grid`, `2 = Travertine Marble`,
    /// `3 = Brushed Titanium`, `4 = Basalt Stone`.
    pub texture_id: u32,
    pub uv_scale: f32,
    pub clearcoat: f32,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            name: "DefaultPBR".into(),
            base_color: Color::rgb(0.75, 0.76, 0.78),
            metallic: 0.0,
            roughness: 0.45,
            emissive: Vec3::ZERO,
            emissive_strength: 0.0,
            texture_id: 0,
            uv_scale: 1.0,
            clearcoat: 0.0,
        }
    }
}

impl PbrMaterial {
    pub fn dielectric(name: impl Into<String>, color: Color, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: color,
            metallic: 0.0,
            roughness: roughness.clamp(0.04, 1.0),
            ..Self::default()
        }
    }

    pub fn metal(name: impl Into<String>, color: Color, roughness: f32) -> Self {
        Self {
            name: name.into(),
            base_color: color,
            metallic: 1.0,
            roughness: roughness.clamp(0.04, 1.0),
            ..Self::default()
        }
    }

    pub fn emissive(name: impl Into<String>, color: Color, strength: f32) -> Self {
        Self {
            name: name.into(),
            base_color: color,
            metallic: 0.0,
            roughness: 0.25,
            emissive: Vec3::new(color.r, color.g, color.b),
            emissive_strength: strength,
            ..Self::default()
        }
    }

    pub fn with_texture(mut self, texture_id: u32, uv_scale: f32) -> Self {
        self.texture_id = texture_id;
        self.uv_scale = uv_scale;
        self
    }

    pub fn with_clearcoat(mut self, clearcoat: f32) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self
    }
}
