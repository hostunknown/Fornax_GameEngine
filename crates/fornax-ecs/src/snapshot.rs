use crate::{Entity, World};
use core::any::{Any, TypeId};
use std::collections::HashMap;

pub type BoxedColumnData = Box<dyn Any + Send + Sync>;
pub type SnapshotColumn = (TypeId, BoxedColumnData);

type CaptureFn = fn(&World) -> BoxedColumnData;
type RestoreFn = fn(&mut World, &dyn Any, &HashMap<Entity, Entity>);
type CloneBoxFn = fn(&dyn Any) -> BoxedColumnData;

struct RegisteredType {
    capture: CaptureFn,
    restore: RestoreFn,
    clone_box: CloneBoxFn,
}

/// Registry of cloneable components enabling microsecond whole-column [`WorldSnapshot`] capture & rewind.
#[derive(Default)]
pub struct SnapshotRegistry {
    types: Vec<(TypeId, RegisteredType)>,
}

impl SnapshotRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<T: Clone + Send + Sync + 'static>(&mut self) {
        let tid = TypeId::of::<T>();
        if self.types.iter().any(|(t, _)| *t == tid) {
            return;
        }
        // Contiguous whole-column capture (1 Vec allocation per component type, 0 per-entity boxing!)
        fn capture_t<T: Clone + Send + Sync + 'static>(world: &World) -> BoxedColumnData {
            let mut entities = Vec::new();
            let mut values = Vec::new();
            for arch in world.archetypes() {
                if let Some(col) = arch.column::<T>() {
                    entities.extend_from_slice(&arch.entities);
                    values.extend_from_slice(col.as_slice());
                }
            }
            Box::new((entities, values))
        }
        fn restore_t<T: Clone + Send + Sync + 'static>(
            world: &mut World,
            boxed: &dyn Any,
            remap: &HashMap<Entity, Entity>,
        ) {
            if let Some((entities, values)) = boxed.downcast_ref::<(Vec<Entity>, Vec<T>)>() {
                for (&old_e, val) in entities.iter().zip(values.iter()) {
                    if let Some(&new_e) = remap.get(&old_e) {
                        world.insert(new_e, val.clone());
                    }
                }
            }
        }
        fn clone_t<T: Clone + Send + Sync + 'static>(val: &dyn Any) -> BoxedColumnData {
            let data = val.downcast_ref::<(Vec<Entity>, Vec<T>)>().unwrap();
            Box::new(data.clone())
        }
        self.types.push((
            tid,
            RegisteredType {
                capture: capture_t::<T>,
                restore: restore_t::<T>,
                clone_box: clone_t::<T>,
            },
        ));
    }

    /// Captures a complete instant snapshot of all alive entities and registered components.
    pub fn capture(&self, world: &World) -> WorldSnapshot {
        let entities: Vec<Entity> = world.entities().collect();
        let mut columns = Vec::with_capacity(self.types.len());
        for (tid, reg) in &self.types {
            columns.push((*tid, (reg.capture)(world)));
        }
        WorldSnapshot { tick: world.tick(), entities, columns }
    }

    /// Restores a fresh [`World`] from a captured [`WorldSnapshot`] in microseconds.
    pub fn restore_new_world(&self, snapshot: &WorldSnapshot) -> (World, HashMap<Entity, Entity>) {
        let mut world = World::new();
        let mut remap = HashMap::with_capacity(snapshot.entities.len());
        for &old_e in &snapshot.entities {
            let new_e = world.spawn_empty();
            remap.insert(old_e, new_e);
        }
        for (tid, boxed) in &snapshot.columns {
            if let Some((_, reg)) = self.types.iter().find(|(t, _)| t == tid) {
                (reg.restore)(&mut world, boxed.as_ref(), &remap);
            }
        }
        (world, remap)
    }

    /// Duplicates a snapshot in memory (useful for multi-point time-travel rewind stacks).
    pub fn clone_snapshot(&self, snap: &WorldSnapshot) -> WorldSnapshot {
        let mut columns = Vec::with_capacity(snap.columns.len());
        for (tid, boxed) in &snap.columns {
            if let Some((_, reg)) = self.types.iter().find(|(t, _)| t == tid) {
                columns.push((*tid, (reg.clone_box)(boxed.as_ref())));
            }
        }
        WorldSnapshot {
            tick: snap.tick,
            entities: snap.entities.clone(),
            columns,
        }
    }
}

/// Self-contained in-memory snapshot of an ECS world for Instant Play-In-Editor & Rewind.
pub struct WorldSnapshot {
    pub tick: u32,
    pub entities: Vec<Entity>,
    pub columns: Vec<SnapshotColumn>,
}

#[cfg(test)]
mod tests {
    use crate::{
        propagate_transforms, set_parent, AccessSet, GlobalTransform, LocalTransform, Name,
        Schedule, SnapshotRegistry, Stage, World,
    };
    use fornax_core::JobSystem;
    use fornax_math::{Transform, Vec3};

    #[derive(Clone, Debug, PartialEq)]
    struct Pos(Vec3);
    #[derive(Clone, Debug, PartialEq)]
    struct Vel(Vec3);

    #[test]
    fn ecs_archetypes_parallel_scheduler_hierarchy_and_snapshot() {
        let mut world = World::new();
        let jobs = JobSystem::new(4);

        for i in 0..5_000 {
            world.spawn_2(Pos(Vec3::new(i as f32, 0.0, 0.0)), Vel(Vec3::new(1.0, 2.0, 3.0)));
        }
        assert_eq!(world.entity_count(), 5_000);

        world.par_for_each_2_mut::<Pos, Vel>(&jobs, 256, |positions, velocities| {
            for (p, v) in positions.iter_mut().zip(velocities.iter()) {
                p.0 += v.0 * 0.5;
            }
        });
        let count = world.query_1::<Pos>().filter(|(_, p)| (p.0.y - 1.0).abs() < 1e-5).count();
        assert_eq!(count, 5_000);

        let root = world.spawn_2(Name::new("Root"), LocalTransform(Transform::from_xyz(10.0, 0.0, 0.0)));
        let child = world.spawn_2(Name::new("Child"), LocalTransform(Transform::from_xyz(0.0, 5.0, 0.0)));
        set_parent(&mut world, child, root);
        propagate_transforms(&mut world);
        let child_world = world.get::<GlobalTransform>(child).unwrap().transform.translation;
        assert!((child_world - Vec3::new(10.0, 5.0, 0.0)).length() < 1e-5);

        let mut sched = Schedule::new();
        sched.add_system(Stage::Update, "read_a", AccessSet::new().read::<Pos>(), |_, _| {});
        sched.add_system(Stage::Update, "write_b", AccessSet::new().write::<Vel>(), |_, _| {});
        sched.add_system(Stage::Update, "write_a", AccessSet::new().write::<Pos>(), |_, _| {});
        let plan = sched.wave_plan(Stage::Update);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].len(), 2);
        sched.run_stage(Stage::Update, &mut world, &jobs);

        let mut reg = SnapshotRegistry::new();
        reg.register::<Pos>();
        reg.register::<Vel>();
        let snap = reg.capture(&world);
        let (restored, _) = reg.restore_new_world(&snap);
        assert_eq!(restored.entity_count(), world.entity_count());
        assert_eq!(restored.query_1::<Pos>().count(), 5_000);
    }
}
