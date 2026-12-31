//! # `fornax-render`
//!
//! Zero-stutter, cached-bind-group, GPU-driven Physically Based Renderer for **Fornax Game Engine**.

pub mod gpu_types;
pub mod renderer;
pub mod scene_data;

pub use renderer::{FornaxRenderer, RenderStats};
pub use scene_data::{
    Camera, DebugViewMode, DirectionalLight, MaterialId, MeshId, PointLight, QualityPreset,
    RenderObject, RenderSettings, TonemapMode,
};

/// Saves raw RGBA8 pixel data to a PNG file on disk.
pub fn save_rgba8_png(
    path: impl AsRef<std::path::Path>,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), String> {
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let file =
        std::fs::File::create(path.as_ref()).map_err(|e| format!("create png failed: {e}"))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| format!("png header error: {e}"))?;
    writer.write_image_data(rgba).map_err(|e| format!("png write error: {e}"))?;
    Ok(())
}
