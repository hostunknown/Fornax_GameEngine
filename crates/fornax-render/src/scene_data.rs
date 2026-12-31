use fornax_math::{Color, Mat4, Ray, Transform, Vec2, Vec3};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct MeshId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct MaterialId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum DebugViewMode {
    LitPbr = 0,
    WorldNormals = 1,
    GtaoOcclusion = 2,
    RadianceGi = 3,
    MeshletClusters = 4,
    ShadowCascades = 5,
}

impl DebugViewMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::LitPbr => "Lit PBR",
            Self::WorldNormals => "Normals",
            Self::GtaoOcclusion => "GTAO",
            Self::RadianceGi => "Radiance GI",
            Self::MeshletClusters => "Meshlets",
            Self::ShadowCascades => "Shadows",
        }
    }

    pub fn from_u32(v: u32) -> Self {
        match v % 6 {
            0 => Self::LitPbr,
            1 => Self::WorldNormals,
            2 => Self::GtaoOcclusion,
            3 => Self::RadianceGi,
            4 => Self::MeshletClusters,
            _ => Self::ShadowCascades,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum TonemapMode {
    AgX = 0,
    Aces = 1,
    Neutral = 2,
}

impl TonemapMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AgX => "AgX",
            Self::Aces => "ACES",
            Self::Neutral => "Neutral",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum QualityPreset {
    Performance,
    High,
    Ultra,
}

impl QualityPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Performance => "Performance",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self::look_at(Vec3::new(0.0, 5.5, 16.0), Vec3::new(0.0, 2.2, 0.0), 52.0)
    }
}

impl Camera {
    pub fn look_at(position: Vec3, target: Vec3, fov_deg: f32) -> Self {
        let dir = (target - position).normalize_or_zero();
        let pitch = dir.y.clamp(-0.99, 0.99).asin();
        let yaw = dir.x.atan2(-dir.z);
        Self {
            position,
            yaw,
            pitch,
            fov_y_rad: fornax_math::deg_to_rad(fov_deg),
            near: 0.1,
            far: 400.0,
        }
    }

    pub fn forward(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp).normalize_or_zero()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::UP).normalize_or_zero()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::UP)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), self.near, self.far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Generates a world-space picking [`Ray`] from normalized `[0..1, 0..1]` viewport coordinates.
    pub fn screen_uv_to_ray(&self, uv: Vec2, aspect: f32) -> Ray {
        let inv_vp = self.view_proj(aspect).inverse();
        let ndc_x = uv.x * 2.0 - 1.0;
        let ndc_y = (1.0 - uv.y) * 2.0 - 1.0;
        let near_pt = inv_vp.transform_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let far_pt = inv_vp.transform_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        Ray::new(self.position, (far_pt - near_pt).normalize_or_zero())
    }

    /// Projects a world-space point into `[0..1, 0..1]` viewport UV coordinates + depth (`Some` if in front of camera).
    pub fn project_world_to_uv(&self, world_pos: Vec3, aspect: f32) -> Option<(Vec2, f32)> {
        let clip = self.view_proj(aspect) * world_pos.extend(1.0);
        if clip.w <= 0.001 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some((Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5), ndc.z))
    }
}

#[derive(Copy, Clone, Debug)]
pub struct DirectionalLight {
    pub elevation_deg: f32,
    pub azimuth_deg: f32,
    pub color: Color,
    pub intensity: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            elevation_deg: 24.0,
            azimuth_deg: 38.0,
            color: Color::rgb(1.0, 0.91, 0.78),
            intensity: 4.4,
        }
    }
}

impl DirectionalLight {
    /// Unit vector pointing FROM the scene TOWARD the sun.
    pub fn direction_toward_sun(&self) -> Vec3 {
        let elev = fornax_math::deg_to_rad(self.elevation_deg);
        let az = fornax_math::deg_to_rad(self.azimuth_deg);
        let (se, ce) = elev.sin_cos();
        let (sa, ca) = az.sin_cos();
        Vec3::new(ce * sa, se, ce * ca).normalize_or_zero()
    }
}

#[derive(Copy, Clone, Debug)]
pub struct PointLight {
    pub position: Vec3,
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct RenderSettings {
    pub debug_mode: DebugViewMode,
    pub tonemap_mode: TonemapMode,
    pub quality: QualityPreset,
    pub exposure: f32,
    pub gi_strength: f32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub enable_hiz_culling: bool,
    pub enable_gtao: bool,
    pub enable_gi: bool,
    pub enable_bloom: bool,
    pub show_editor_grid: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            debug_mode: DebugViewMode::LitPbr,
            tonemap_mode: TonemapMode::AgX,
            quality: QualityPreset::High,
            exposure: 1.05,
            gi_strength: 1.25,
            fog_density: 0.0045,
            fog_height_falloff: 0.14,
            enable_hiz_culling: true,
            enable_gtao: true,
            enable_gi: true,
            enable_bloom: true,
            show_editor_grid: false,
        }
    }
}

impl RenderSettings {
    pub fn apply_preset(&mut self, preset: QualityPreset) {
        self.quality = preset;
        match preset {
            QualityPreset::Performance => {
                self.enable_gtao = false;
                self.enable_gi = false;
                self.enable_bloom = false;
            }
            QualityPreset::High => {
                self.enable_gtao = true;
                self.enable_gi = true;
                self.enable_bloom = true;
            }
            QualityPreset::Ultra => {
                self.enable_gtao = true;
                self.enable_gi = true;
                self.enable_bloom = true;
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct RenderObject {
    pub entity_id: u32,
    pub mesh: MeshId,
    pub material: MaterialId,
    pub transform: Transform,
}
