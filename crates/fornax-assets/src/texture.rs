use crate::procedural::fbm2;

/// RGBA8 CPU texture buffer ready for GPU upload.
#[derive(Clone, Debug)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Complete PBR texture set (albedo sRGB, tangent-space normal, roughness/AO).
#[derive(Clone, Debug)]
pub struct ProceduralTextureSet {
    pub albedo: TextureData,
    pub normal: TextureData,
}

impl ProceduralTextureSet {
    /// Generates a crisp architectural studio tile grid with beveled seams.
    pub fn studio_grid(size: u32) -> Self {
        let mut albedo = vec![0u8; (size * size * 4) as usize];
        let mut height = vec![0.0f32; (size * size) as usize];
        for y in 0..size {
            for x in 0..size {
                let u = x as f32 / size as f32;
                let v = y as f32 / size as f32;
                let major = (u * 2.0).fract().min(1.0 - (u * 2.0).fract()) < 0.015
                    || (v * 2.0).fract().min(1.0 - (v * 2.0).fract()) < 0.015;
                let minor = (u * 8.0).fract().min(1.0 - (u * 8.0).fract()) < 0.012
                    || (v * 8.0).fract().min(1.0 - (v * 8.0).fract()) < 0.012;
                let checker = (((u * 2.0).floor() as i32 + (v * 2.0).floor() as i32) & 1) == 0;
                let grain = fbm2(u * 16.0, v * 16.0) * 14.0;
                let base = if major {
                    72.0
                } else if minor {
                    128.0
                } else if checker {
                    195.0 + grain
                } else {
                    172.0 + grain
                };
                let b = base.clamp(0.0, 255.0) as u8;
                let idx = ((y * size + x) * 4) as usize;
                albedo[idx] = b;
                albedo[idx + 1] = b.saturating_sub(2);
                albedo[idx + 2] = b.saturating_sub(6);
                albedo[idx + 3] = 255;
                height[(y * size + x) as usize] = if major { 0.15 } else if minor { 0.55 } else { 1.0 };
            }
        }
        Self {
            albedo: TextureData { width: size, height: size, rgba8: albedo },
            normal: height_to_normal_map(&height, size, 2.2),
        }
    }

    /// Generates veined travertine / marble stone texture + normal map.
    pub fn travertine_marble(size: u32) -> Self {
        let mut albedo = vec![0u8; (size * size * 4) as usize];
        let mut height = vec![0.0f32; (size * size) as usize];
        for y in 0..size {
            for x in 0..size {
                let u = x as f32 / size as f32;
                let v = y as f32 / size as f32;
                let warp = fbm2(u * 6.0, v * 6.0) * 2.4;
                let vein = ((u * 5.0 + warp) * std::f32::consts::PI).sin().abs().powf(0.35);
                let pores = fbm2(u * 24.0 + 3.1, v * 24.0 - 1.7);
                let shade = (0.72 + 0.24 * vein - 0.08 * pores).clamp(0.0, 1.0);
                let idx = ((y * size + x) * 4) as usize;
                albedo[idx] = (shade * 238.0) as u8;
                albedo[idx + 1] = (shade * 224.0) as u8;
                albedo[idx + 2] = (shade * 204.0) as u8;
                albedo[idx + 3] = 255;
                height[(y * size + x) as usize] = shade;
            }
        }
        Self {
            albedo: TextureData { width: size, height: size, rgba8: albedo },
            normal: height_to_normal_map(&height, size, 3.0),
        }
    }
}

fn height_to_normal_map(height: &[f32], size: u32, strength: f32) -> TextureData {
    let mut out = vec![0u8; (size * size * 4) as usize];
    let s = size as i32;
    let sample = |x: i32, y: i32| -> f32 {
        let wx = x.rem_euclid(s) as u32;
        let wy = y.rem_euclid(s) as u32;
        height[(wy * size + wx) as usize]
    };
    for y in 0..s {
        for x in 0..s {
            let dx = (sample(x + 1, y) - sample(x - 1, y)) * strength;
            let dy = (sample(x, y + 1) - sample(x, y - 1)) * strength;
            let nx = -dx;
            let ny = -dy;
            let nz = 1.0f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            let idx = ((y as u32 * size + x as u32) * 4) as usize;
            out[idx] = ((nx * inv * 0.5 + 0.5) * 255.0) as u8;
            out[idx + 1] = ((ny * inv * 0.5 + 0.5) * 255.0) as u8;
            out[idx + 2] = ((nz * inv * 0.5 + 0.5) * 255.0) as u8;
            out[idx + 3] = 255;
        }
    }
    TextureData { width: size, height: size, rgba8: out }
}
