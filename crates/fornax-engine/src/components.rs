use crate::mesh_library::MeshKind;
use fornax_assets::PbrMaterial;
use fornax_ecs::Entity;
use fornax_math::{Color, Vec3};
use fornax_physics::BodyType;
use fornax_render::{MaterialId, MeshId};
use serde::{Deserialize, Serialize};

/// Links an ECS entity to a GPU-uploaded mesh and PBR material.
#[derive(Copy, Clone, Debug)]
pub struct MeshRenderer {
    pub mesh: MeshId,
    pub material: MaterialId,
}

/// Identifies the procedural mesh archetype attached to an entity (for Inspector & `.fxscene` IO).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshKindComponent(pub MeshKind);

/// Live editable PBR material owned by an entity; setting `dirty = true` pushes directly to GPU.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaterialComponent {
    pub data: PbrMaterial,
    #[serde(skip)]
    pub dirty: bool,
}

impl MaterialComponent {
    pub fn new(data: PbrMaterial) -> Self {
        Self { data, dirty: false }
    }
}

/// Simplified collider shape selector for Inspector authoring & `.fxscene` persistence.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColliderKind {
    Box,
    Sphere,
    Capsule,
}

impl ColliderKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Sphere => "Sphere",
            Self::Capsule => "Capsule",
        }
    }

    pub fn from_key(s: &str) -> Self {
        match s {
            "Sphere" => Self::Sphere,
            "Capsule" => Self::Capsule,
            _ => Self::Box,
        }
    }
}

/// ECS rigid body authoring component synchronized into [`fornax_physics::PhysicsWorld`].
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct PhysicsBodyComponent {
    pub body_type: BodyType,
    pub collider: ColliderKind,
    pub mass: f32,
    pub restitution: f32,
    pub friction: f32,
}

impl Default for PhysicsBodyComponent {
    fn default() -> Self {
        Self {
            body_type: BodyType::Dynamic,
            collider: ColliderKind::Box,
            mass: 2.0,
            restitution: 0.35,
            friction: 0.55,
        }
    }
}

/// Dynamic point light attached to an ECS entity's `GlobalTransform`.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct PointLightComponent {
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
}

/// Continuous angular rotation component for hero sculptures & kinetic art.
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct SpinComponent {
    pub axis: Vec3,
    pub speed: f32,
}

/// Live 2-Bone Analytic IK articulated sentinel arm tracking a target entity.
#[derive(Copy, Clone, Debug)]
pub struct IkSentinelArm {
    pub root: Vec3,
    pub upper_len: f32,
    pub lower_len: f32,
    pub pole: Vec3,
    pub upper_entity: Entity,
    pub lower_entity: Entity,
    pub joint_entity: Entity,
    pub target_entity: Entity,
}
