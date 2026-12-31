use crate::collider::ColliderShape;
use fornax_ecs::Entity;
use fornax_math::{Aabb, Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Motion classification for a [`RigidBody`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyType {
    /// Fully simulated under gravity, forces, impulses, and collision response.
    #[default]
    Dynamic,
    /// Immovable infinite-mass body (floors, walls, terrain).
    Static,
    /// User-driven velocity/transform with infinite mass relative to dynamic bodies.
    Kinematic,
}

/// Rigid body physics state and attached [`ColliderShape`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidBody {
    pub body_type: BodyType,
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub force: Vec3,
    pub torque: Vec3,
    pub mass: f32,
    pub inv_mass: f32,
    pub inv_inertia_local: Vec3,
    pub restitution: f32,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub sleeping: bool,
    pub sleep_timer: f32,
    pub collider: ColliderShape,
    pub entity: Option<Entity>,
}

impl RigidBody {
    /// Constructs a rigid body with automatically derived inverse mass and principal inertia.
    pub fn new(body_type: BodyType, collider: ColliderShape, position: Vec3, mass: f32) -> Self {
        let is_dyn = body_type == BodyType::Dynamic && mass > 0.0 && !collider.is_infinite();
        let (eff_mass, inv_mass, inv_inertia_local) = if is_dyn {
            let inertia = collider.compute_inertia_tensor(mass);
            let inv_i = Vec3::new(
                if inertia.x > 1e-9 { 1.0 / inertia.x } else { 0.0 },
                if inertia.y > 1e-9 { 1.0 / inertia.y } else { 0.0 },
                if inertia.z > 1e-9 { 1.0 / inertia.z } else { 0.0 },
            );
            (mass, 1.0 / mass, inv_i)
        } else {
            (0.0, 0.0, Vec3::ZERO)
        };

        Self {
            body_type,
            position,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            force: Vec3::ZERO,
            torque: Vec3::ZERO,
            mass: eff_mass,
            inv_mass,
            inv_inertia_local,
            restitution: 0.2,
            friction: 0.5,
            linear_damping: 0.01,
            angular_damping: 0.05,
            sleeping: false,
            sleep_timer: 0.0,
            collider,
            entity: None,
        }
    }

    /// Creates a dynamic sphere rigid body.
    pub fn dynamic_sphere(position: Vec3, radius: f32, mass: f32) -> Self {
        Self::new(
            BodyType::Dynamic,
            ColliderShape::Sphere { radius },
            position,
            mass,
        )
    }

    /// Creates a dynamic box rigid body.
    pub fn dynamic_box(position: Vec3, half_extents: Vec3, mass: f32) -> Self {
        Self::new(
            BodyType::Dynamic,
            ColliderShape::Box { half_extents },
            position,
            mass,
        )
    }

    /// Creates a dynamic capsule rigid body aligned along local Y.
    pub fn dynamic_capsule(position: Vec3, radius: f32, half_height: f32, mass: f32) -> Self {
        Self::new(
            BodyType::Dynamic,
            ColliderShape::Capsule {
                radius,
                half_height,
            },
            position,
            mass,
        )
    }

    /// Creates a dynamic convex hull rigid body.
    pub fn dynamic_convex_hull(position: Vec3, vertices: Vec<Vec3>, mass: f32) -> Self {
        Self::new(
            BodyType::Dynamic,
            ColliderShape::ConvexHull { vertices },
            position,
            mass,
        )
    }

    /// Creates an immovable infinite plane `dot(normal, p) = distance`.
    pub fn static_plane(normal: Vec3, distance: f32) -> Self {
        let unit_n = normal.normalize_or_zero();
        let n = if unit_n.length_squared() > 0.5 {
            unit_n
        } else {
            Vec3::Y
        };
        Self::new(
            BodyType::Static,
            ColliderShape::Plane {
                normal: n,
                distance,
            },
            Vec3::ZERO,
            0.0,
        )
    }

    /// Creates an immovable static box.
    pub fn static_box(position: Vec3, half_extents: Vec3) -> Self {
        Self::new(
            BodyType::Static,
            ColliderShape::Box { half_extents },
            position,
            0.0,
        )
    }

    /// Creates an immovable static sphere.
    pub fn static_sphere(position: Vec3, radius: f32) -> Self {
        Self::new(
            BodyType::Static,
            ColliderShape::Sphere { radius },
            position,
            0.0,
        )
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation.normalize();
        self
    }

    #[inline]
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction.max(0.0);
        self
    }

    #[inline]
    pub fn with_linear_velocity(mut self, vel: Vec3) -> Self {
        self.linear_velocity = vel;
        self
    }

    #[inline]
    pub fn with_angular_velocity(mut self, omega: Vec3) -> Self {
        self.angular_velocity = omega;
        self
    }

    #[inline]
    pub fn with_damping(mut self, linear: f32, angular: f32) -> Self {
        self.linear_damping = linear.max(0.0);
        self.angular_damping = angular.max(0.0);
        self
    }

    #[inline]
    pub fn with_entity(mut self, entity: Entity) -> Self {
        self.entity = Some(entity);
        self
    }

    #[inline]
    pub fn is_dynamic(&self) -> bool {
        self.body_type == BodyType::Dynamic && self.inv_mass > 0.0
    }

    #[inline]
    pub fn is_static(&self) -> bool {
        self.body_type == BodyType::Static
    }

    /// Recomputes `mass`, `inv_mass`, and `inv_inertia_local` for a new mass.
    pub fn set_mass(&mut self, mass: f32) {
        if self.body_type == BodyType::Dynamic && mass > 0.0 && !self.collider.is_infinite() {
            self.mass = mass;
            self.inv_mass = 1.0 / mass;
            let inertia = self.collider.compute_inertia_tensor(mass);
            self.inv_inertia_local = Vec3::new(
                if inertia.x > 1e-9 { 1.0 / inertia.x } else { 0.0 },
                if inertia.y > 1e-9 { 1.0 / inertia.y } else { 0.0 },
                if inertia.z > 1e-9 { 1.0 / inertia.z } else { 0.0 },
            );
        } else {
            self.mass = 0.0;
            self.inv_mass = 0.0;
            self.inv_inertia_local = Vec3::ZERO;
        }
    }

    /// Wakes the body from sleep.
    #[inline]
    pub fn wake_up(&mut self) {
        self.sleeping = false;
        self.sleep_timer = 0.0;
    }

    /// Accumulates a world-space force acting through the center of mass.
    #[inline]
    pub fn apply_force(&mut self, force: Vec3) {
        if self.is_dynamic() {
            self.force += force;
            self.wake_up();
        }
    }

    /// Accumulates a world-space force at `world_point`, also generating torque.
    #[inline]
    pub fn apply_force_at_point(&mut self, force: Vec3, world_point: Vec3) {
        if self.is_dynamic() {
            self.force += force;
            self.torque += (world_point - self.position).cross(force);
            self.wake_up();
        }
    }

    /// Accumulates a world-space torque.
    #[inline]
    pub fn apply_torque(&mut self, torque: Vec3) {
        if self.is_dynamic() {
            self.torque += torque;
            self.wake_up();
        }
    }

    /// Immediately applies a linear impulse through the center of mass.
    #[inline]
    pub fn apply_impulse(&mut self, impulse: Vec3) {
        if self.is_dynamic() {
            self.linear_velocity += impulse * self.inv_mass;
            self.wake_up();
        }
    }

    /// Immediately applies a world-space impulse at `world_point`, updating linear and angular velocity.
    #[inline]
    pub fn apply_impulse_at_point(&mut self, impulse: Vec3, world_point: Vec3) {
        if self.is_dynamic() {
            self.linear_velocity += impulse * self.inv_mass;
            let r = world_point - self.position;
            let inv_i = self.world_inv_inertia_tensor();
            self.angular_velocity += inv_i * r.cross(impulse);
            self.wake_up();
        }
    }

    /// World-space inverse inertia tensor `R * diag(inv_inertia_local) * R^T`.
    #[inline]
    pub fn world_inv_inertia_tensor(&self) -> Mat3 {
        if !self.is_dynamic() {
            return Mat3::from_cols(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        }
        let r = Mat3::from_quat(self.rotation);
        let diag = Mat3::from_diagonal(self.inv_inertia_local);
        r * diag * r.transpose()
    }

    /// Computes the tight world-space AABB for this body's collider.
    #[inline]
    pub fn world_aabb(&self) -> Aabb {
        self.collider.compute_world_aabb(self.position, self.rotation)
    }
}
