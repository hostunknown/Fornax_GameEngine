use crate::{Entity, World};
use fornax_math::{Mat4, Transform};
use serde::{Deserialize, Serialize};

/// Human-readable entity name shown in Fornax Studio's Hierarchy & Inspector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Name(pub String);

impl Name {
    pub fn new(s: impl Into<String>) -> Self {
        Self(s.into())
    }
}

/// Parent link in the scene hierarchy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parent(pub Entity);

/// Children list maintained on parent entities.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Children(pub Vec<Entity>);

/// Local space TRS transform relative to `Parent` (or world origin if root).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LocalTransform(pub Transform);

/// World-space cached matrix and decomposed transform updated by [`propagate_transforms`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GlobalTransform {
    pub matrix: Mat4,
    pub transform: Transform,
}

impl GlobalTransform {
    pub fn from_transform(t: Transform) -> Self {
        Self { matrix: t.to_mat4(), transform: t }
    }
}

/// Attaches `child` under `parent`, updating both [`Parent`] and [`Children`].
pub fn set_parent(world: &mut World, child: Entity, parent: Entity) {
    world.insert(child, Parent(parent));
    if let Some(children) = world.get_mut::<Children>(parent) {
        if !children.0.contains(&child) {
            children.0.push(child);
        }
    } else {
        world.insert(parent, Children(vec![child]));
    }
}

/// Propagates [`LocalTransform`] down the scene hierarchy into [`GlobalTransform`].
pub fn propagate_transforms(world: &mut World) {
    // Pass 1: collect roots (entities with LocalTransform and no Parent).
    let mut stack: Vec<(Entity, Transform)> = Vec::with_capacity(world.entity_count());
    for (entity, local) in world.query_1::<LocalTransform>() {
        if !world.has::<Parent>(entity) {
            stack.push((entity, local.0));
        }
    }

    // Pass 2: iterative DFS updating GlobalTransform with zero recursion overhead.
    while let Some((entity, world_tf)) = stack.pop() {
        let global = GlobalTransform::from_transform(world_tf);
        if let Some(g) = world.get_mut::<GlobalTransform>(entity) {
            *g = global;
        } else {
            world.insert(entity, global);
        }

        if let Some(children) = world.get::<Children>(entity) {
            let child_list = children.0.clone();
            for child in child_list {
                if let Some(child_local) = world.get::<LocalTransform>(child) {
                    let combined = world_tf.mul_transform(&child_local.0);
                    stack.push((child, combined));
                }
            }
        }
    }
}
