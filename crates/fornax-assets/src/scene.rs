use crate::PbrMaterial;
use fornax_math::{Color, Transform, Vec3};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneCameraDesc {
    pub position: Vec3,
    pub target: Vec3,
    #[serde(default)]
    pub yaw: Option<f32>,
    #[serde(default)]
    pub pitch: Option<f32>,
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneLightDesc {
    pub name: String,
    pub position: Vec3,
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenePointLightDesc {
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneSpinDesc {
    pub axis: Vec3,
    pub speed: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenePhysicsDesc {
    /// `"Dynamic"`, `"Static"`, or `"Kinematic"`.
    pub body_type: String,
    /// `"Box"`, `"Sphere"`, or `"Capsule"`.
    pub collider: String,
    pub mass: f32,
    pub restitution: f32,
    pub friction: f32,
}

fn default_true() -> bool {
    true
}

fn default_sun_intensity() -> f32 {
    5.8
}

fn default_sun_color() -> Color {
    Color::rgb(1.0, 0.94, 0.84)
}

fn default_exposure() -> f32 {
    1.05
}

fn default_fog_density() -> f32 {
    0.0022
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneEntityDesc {
    pub name: String,
    #[serde(default)]
    pub mesh_kind: String,
    pub transform: Transform,
    #[serde(default)]
    pub material: PbrMaterial,
    #[serde(default)]
    pub point_light: Option<ScenePointLightDesc>,
    #[serde(default)]
    pub spin: Option<SceneSpinDesc>,
    #[serde(default)]
    pub physics: Option<ScenePhysicsDesc>,
    #[serde(default)]
    pub script: Option<String>,
    #[serde(default = "default_true")]
    pub script_enabled: bool,
}

/// Complete human-readable `.fxscene` scene & app serialization document.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneDocument {
    pub version: u32,
    pub name: String,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    #[serde(default = "default_sun_intensity")]
    pub sun_intensity: f32,
    #[serde(default = "default_sun_color")]
    pub sun_color: Color,
    #[serde(default = "default_exposure")]
    pub exposure: f32,
    #[serde(default)]
    pub tonemapper: u32,
    #[serde(default)]
    pub quality: u32,
    #[serde(default = "default_true")]
    pub enable_gtao: bool,
    #[serde(default = "default_true")]
    pub enable_gi: bool,
    #[serde(default = "default_true")]
    pub enable_bloom: bool,
    #[serde(default = "default_fog_density")]
    pub fog_density: f32,
    #[serde(default = "default_true")]
    pub has_ground_plane: bool,
    pub camera: SceneCameraDesc,
    #[serde(default)]
    pub point_lights: Vec<SceneLightDesc>,
    pub entities: Vec<SceneEntityDesc>,
}

impl SceneDocument {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("scene serialize error: {e}"))
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|e| format!("scene parse error: {e}"))
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("scene mkdir error: {e}"))?;
        }
        let txt = self.to_json()?;
        std::fs::write(path, txt).map_err(|e| format!("scene write error: {e}"))
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path).map_err(|e| format!("scene read error: {e}"))?;
        Self::from_json(&txt)
    }
}
