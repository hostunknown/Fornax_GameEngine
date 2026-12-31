//! # `fornax-physics`
//!
//! 3D Rigid Body Physics Engine for **Fornax Game Engine**:
//! - Convex [`ColliderShape`] primitives (`Sphere`, `Box`, `Capsule`, `Plane`, `ConvexHull`)
//!   with exact GJK support functions, world AABBs, and analytical inertia tensors.
//! - [`RigidBody`] dynamics with sleeping, forces, torques, impulses, and ECS entity links.
//! - Dynamic SAH [`DynamicBvh`] with fat AABBs, AVL tree balancing, pair queries, and raycasting.
//! - Analytical narrowphase (including multi-point SAT+clipping Box-Box & Box-Plane manifolds)
//!   plus general **GJK + EPA** (`gjk_epa`) for arbitrary convex pairs.
//! - Sequential Impulse velocity solver with isotropic Coulomb friction, Split-Impulse
//!   positional correction, warm starting, XPBD [`DistanceJoint`]s, and ECS transform sync.

pub mod body;
pub mod bvh;
pub mod collider;
pub mod narrowphase;
pub mod world;

pub use body::{BodyType, RigidBody};
pub use bvh::DynamicBvh;
pub use collider::ColliderShape;
pub use narrowphase::{ContactPoint, collide_shapes, gjk_epa, raycast_collider};
pub use world::{ContactConstraint, DistanceJoint, PhysicsRayHit, PhysicsWorld};
