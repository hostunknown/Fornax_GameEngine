use fornax_assets::procedural::{
    create_box, create_cylinder, create_plane, create_terrain, create_torus, create_torus_knot,
    create_uv_sphere,
};
use fornax_math::{Aabb, Vec3};
use fornax_render::{FornaxRenderer, MeshId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Built-in procedural mesh archetypes cached on the GPU and selectable in Fornax Studio.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshKind {
    Cube,
    Sphere,
    Cylinder,
    FlutedColumn,
    Torus,
    TorusKnot,
    Plane,
    Terrain,
    Plinth,
    Cap,
    ArmSegment,
}

impl MeshKind {
    /// All spawnable primitives shown in Studio's Create menu & Content Browser.
    pub const SPAWNABLE: &'static [Self] = &[
        Self::Cube,
        Self::Sphere,
        Self::Cylinder,
        Self::FlutedColumn,
        Self::Torus,
        Self::TorusKnot,
        Self::Plane,
        Self::Plinth,
    ];

    /// All mesh kinds selectable in the Inspector Mesh dropdown.
    pub const ALL: &'static [Self] = &[
        Self::Cube,
        Self::Sphere,
        Self::Cylinder,
        Self::FlutedColumn,
        Self::Torus,
        Self::TorusKnot,
        Self::Plane,
        Self::Terrain,
        Self::Plinth,
        Self::Cap,
        Self::ArmSegment,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Cylinder",
            Self::FlutedColumn => "Fluted Column",
            Self::Torus => "Torus Ring",
            Self::TorusKnot => "Torus Knot",
            Self::Plane => "Ground Plane",
            Self::Terrain => "Alpine Terrain",
            Self::Plinth => "Stone Plinth",
            Self::Cap => "Column Capital",
            Self::ArmSegment => "Arm Segment",
        }
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Cylinder",
            Self::FlutedColumn => "FlutedColumn",
            Self::Torus => "Torus",
            Self::TorusKnot => "TorusKnot",
            Self::Plane => "Plane",
            Self::Terrain => "Terrain",
            Self::Plinth => "Plinth",
            Self::Cap => "Cap",
            Self::ArmSegment => "ArmSegment",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s {
            "Cube" | "Box" => Some(Self::Cube),
            "Sphere" | "UVSphere" => Some(Self::Sphere),
            "Cylinder" => Some(Self::Cylinder),
            "FlutedColumn" => Some(Self::FlutedColumn),
            "Torus" => Some(Self::Torus),
            "TorusKnot" => Some(Self::TorusKnot),
            "Plane" => Some(Self::Plane),
            "Terrain" => Some(Self::Terrain),
            "Plinth" => Some(Self::Plinth),
            "Cap" => Some(Self::Cap),
            "ArmSegment" => Some(Self::ArmSegment),
            _ => None,
        }
    }

    pub const fn is_background_surface(self) -> bool {
        matches!(self, Self::Plane | Self::Terrain)
    }
}

/// GPU-resident library of all standard Fornax meshes with cached local AABBs for exact 3D picking.
#[derive(Clone, Debug)]
pub struct MeshLibrary {
    kind_to_entry: HashMap<MeshKind, (MeshId, Aabb)>,
    id_to_aabb: HashMap<MeshId, Aabb>,
    id_to_kind: HashMap<MeshId, MeshKind>,
}

impl MeshLibrary {
    /// Uploads every standard procedural mesh once into `renderer`'s GPU meshlet mega-buffer.
    pub fn new(renderer: &mut FornaxRenderer) -> Self {
        let mut lib = Self {
            kind_to_entry: HashMap::new(),
            id_to_aabb: HashMap::new(),
            id_to_kind: HashMap::new(),
        };

        let specs = [
            (MeshKind::Cube, create_box(Vec3::splat(0.5))),
            (MeshKind::Sphere, create_uv_sphere(1.0, 36, 20)),
            (MeshKind::Cylinder, create_cylinder(0.5, 1.5, 28, false)),
            (MeshKind::FlutedColumn, create_cylinder(0.58, 6.2, 32, true)),
            (MeshKind::Torus, create_torus(2.65, 0.14, 64, 18)),
            (MeshKind::TorusKnot, create_torus_knot(2.0, 3.0, 1.55, 0.36, 120, 22)),
            (MeshKind::Plane, create_plane(32.0, 32.0, 8)),
            (MeshKind::Terrain, create_terrain(140.0, 72, 11.5)),
            (MeshKind::Plinth, create_cylinder(2.7, 0.55, 36, false)),
            (MeshKind::Cap, create_box(Vec3::new(0.75, 0.25, 0.75))),
            (MeshKind::ArmSegment, create_cylinder(0.14, 1.0, 16, false)),
        ];

        for (kind, data) in specs {
            let aabb = data.aabb;
            let id = renderer.upload_mesh(&data);
            lib.kind_to_entry.insert(kind, (id, aabb));
            lib.id_to_aabb.insert(id, aabb);
            lib.id_to_kind.insert(id, kind);
        }

        lib
    }

    #[inline]
    pub fn mesh_id(&self, kind: MeshKind) -> MeshId {
        self.kind_to_entry[&kind].0
    }

    #[inline]
    pub fn local_aabb(&self, kind: MeshKind) -> Aabb {
        self.kind_to_entry[&kind].1
    }

    #[inline]
    pub fn local_aabb_by_id(&self, id: MeshId) -> Aabb {
        self.id_to_aabb
            .get(&id)
            .copied()
            .unwrap_or_else(|| Aabb::from_center_half_extents(Vec3::ZERO, Vec3::splat(0.5)))
    }

    #[inline]
    pub fn kind_of(&self, id: MeshId) -> Option<MeshKind> {
        self.id_to_kind.get(&id).copied()
    }
}
