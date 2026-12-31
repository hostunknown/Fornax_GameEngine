//! # `fornax-ecs`
//!
//! High-performance data-oriented Archetype Entity Component System:
//! - Contiguous Structure-of-Arrays (SoA) component columns per archetype.
//! - Generational 64-bit [`Entity`] handles with O(1) swap-remove despawn.
//! - Per-component change-detection ticks (`added_tick` / `changed_tick`).
//! - Multi-threaded archetype slice iteration via [`fornax_core::JobSystem`].
//! - Automatic Read/Write conflict-resolving parallel DAG [`Schedule`].
//! - Built-in scene graph (`Name`, `Parent`, `Children`, `LocalTransform`, `GlobalTransform`).
//! - Instant [`WorldSnapshot`] capture & restore for zero-latency Play-In-Editor.

pub mod archetype;
pub mod commands;
pub mod entity;
pub mod hierarchy;
pub mod schedule;
pub mod snapshot;
pub mod world;

pub use archetype::Archetype;
pub use commands::CommandBuffer;
pub use entity::{Entity, EntityLocation};
pub use hierarchy::{
    propagate_transforms, set_parent, Children, GlobalTransform, LocalTransform, Name, Parent,
};
pub use schedule::{AccessSet, Schedule, Stage, SystemDescriptor};
pub use snapshot::{SnapshotRegistry, WorldSnapshot};
pub use world::World;
