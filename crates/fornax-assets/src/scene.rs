use crate::PbrMaterial;
use fornax_math::{Color, Transform, Vec3};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneCameraDesc {
    pub position: Vec3,
    pub target: Vec3,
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
pub struct SceneEntityDesc {
    pub name: String,
    pub mesh_kind: String,
    pub transform: Transform,
    pub material: PbrMaterial,
    pub script: Option<String>,
}

/// Human-readable `.fxscene` scene serialization document.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SceneDocument {
    pub version: u32,
    pub name: String,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub camera: SceneCameraDesc,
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
        let txt = self.to_json()?;
        std::fs::write(path, txt).map_err(|e| format!("scene write error: {e}"))
    }

    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path).map_err(|e| format!("scene read error: {e}"))?;
        Self::from_json(&txt)
    }
}
