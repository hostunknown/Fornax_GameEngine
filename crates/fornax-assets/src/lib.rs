//! # `fornax-assets`
//!
//! Asset pipeline, GPU meshlet baker (64v/124t clusters with bounding spheres & normal cones),
//! procedural PBR geometry & texture generators, glTF 2.0 loader, `.fxscene`, and `.fxpak`.

pub mod fxpak;
pub mod gltf_loader;
pub mod material;
pub mod mesh;
pub mod meshlet;
pub mod procedural;
pub mod scene;
pub mod texture;

pub use fxpak::FxPak;
pub use material::PbrMaterial;
pub use mesh::{MeshData, Vertex};
pub use meshlet::{bake_meshlets, Meshlet, MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES};
pub use scene::{
    SceneCameraDesc, SceneDocument, SceneEntityDesc, SceneLightDesc, ScenePhysicsDesc,
    ScenePointLightDesc, SceneSpinDesc,
};
pub use texture::{ProceduralTextureSet, TextureData};
