use fornax_ecs::Entity;
use fornax_math::{Color, Vec3};
use fornax_render::{MaterialId, MeshId};

/// Links an ECS entity to a GPU-uploaded mesh and PBR material.
#[derive(Copy, Clone, Debug)]
pub struct MeshRenderer {
    pub mesh: MeshId,
    pub material: MaterialId,
}

/// Dynamic point light attached to an ECS entity's `GlobalTransform`.
#[derive(Copy, Clone, Debug)]
pub struct PointLightComponent {
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
}

/// Continuous angular rotation component for hero sculptures & kinetic art.
#[derive(Copy, Clone, Debug)]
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
