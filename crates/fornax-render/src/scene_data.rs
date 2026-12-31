use fornax_math::{Color, Mat4, Transform, Vec3};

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
            Self::LitPbr => "LIT PBR",
            Self::WorldNormals => "NORMALS",
            Self::GtaoOcclusion => "GTAO",
            Self::RadianceGi => "RADIANCE GI",
            Self::MeshletClusters => "MESHLETS",
            Self::ShadowCascades => "CSM CASCADES",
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
            Self::Neutral => "NEUTRAL",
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
        Self::look_at(Vec3::new(0.0, 5.5, 16.0), Vec3::new(0.0, 2.2, 0.0), 55.0)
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

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position, self.position + self.forward(), Vec3::UP)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), self.near, self.far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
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
    pub exposure: f32,
    pub gi_strength: f32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub enable_hiz_culling: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            debug_mode: DebugViewMode::LitPbr,
            tonemap_mode: TonemapMode::AgX,
            exposure: 1.05,
            gi_strength: 1.35,
            fog_density: 0.0055,
            fog_height_falloff: 0.14,
            enable_hiz_culling: true,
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
