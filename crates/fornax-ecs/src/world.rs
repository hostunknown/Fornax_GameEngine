use crate::archetype::{AnyColumn, Archetype, TypedColumn};
use crate::{Entity, EntityLocation};
use core::any::{Any, TypeId};
use fornax_core::JobSystem;
use std::collections::HashMap;

struct EntitySlot {
    generation: u32,
    location: Option<EntityLocation>,
}

/// Core Archetype Entity Component System World.
///
/// Stores entities in tightly packed SoA [`Archetype`] tables and global singletons as resources.
pub struct World {
    slots: Vec<EntitySlot>,
    free_list: Vec<u32>,
    archetypes: Vec<Archetype>,
    signature_to_archetype: HashMap<Vec<TypeId>, usize>,
    column_factories: HashMap<TypeId, fn() -> Box<dyn AnyColumn>>,
    resources: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    tick: u32,
    alive_count: usize,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        let mut world = Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            archetypes: Vec::new(),
            signature_to_archetype: HashMap::new(),
            column_factories: HashMap::new(),
            resources: HashMap::new(),
            tick: 1,
            alive_count: 0,
        };
        // Archetype 0 is always the empty archetype.
        world.archetypes.push(Archetype::new(0, Vec::new(), HashMap::new()));
        world.signature_to_archetype.insert(Vec::new(), 0);
        world
    }

    #[inline(always)]
    pub fn tick(&self) -> u32 {
        self.tick
    }

    #[inline(always)]
    pub fn advance_tick(&mut self) -> u32 {
        self.tick = self.tick.wrapping_add(1).max(1);
        self.tick
    }

    #[inline(always)]
    pub fn entity_count(&self) -> usize {
        self.alive_count
    }

    #[inline(always)]
    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    #[inline(always)]
    pub fn archetypes(&self) -> &[Archetype] {
        &self.archetypes
    }

    #[inline(always)]
    pub fn archetypes_mut(&mut self) -> &mut [Archetype] {
        &mut self.archetypes
    }

    fn ensure_factory<T: Send + Sync + 'static>(&mut self) {
        self.column_factories
            .entry(TypeId::of::<T>())
            .or_insert(|| Box::new(TypedColumn::<T>::new()));
    }

    fn get_or_create_archetype(&mut self, mut sig: Vec<TypeId>) -> usize {
        sig.sort_unstable();
        sig.dedup();
        if let Some(&id) = self.signature_to_archetype.get(&sig) {
            return id;
        }
        let id = self.archetypes.len();
        let mut cols = HashMap::with_capacity(sig.len());
        for &ty in &sig {
            let factory = self.column_factories[&ty];
            cols.insert(ty, factory());
        }
        self.archetypes.push(Archetype::new(id, sig.clone(), cols));
        self.signature_to_archetype.insert(sig, id);
        id
    }

    /// Spawns a new empty entity in O(1).
    pub fn spawn_empty(&mut self) -> Entity {
        let entity = if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            Entity::new(idx, slot.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(EntitySlot { generation: 1, location: None });
            Entity::new(idx, 1)
        };

        let row = self.archetypes[0].entities.len();
        self.archetypes[0].entities.push(entity);
        self.slots[entity.index as usize].location = Some(EntityLocation { archetype_id: 0, row });
        self.alive_count += 1;
        entity
    }

    /// Convenience spawn with 1 component.
    pub fn spawn_1<A: Send + Sync + 'static>(&mut self, a: A) -> Entity {
        self.ensure_factory::<A>();
        let e = self.spawn_empty();
        self.insert(e, a);
        e
    }

    /// Fast archetype-direct spawn with 2 components (zero intermediate migration).
    pub fn spawn_2<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &mut self,
        a: A,
        b: B,
    ) -> Entity {
        self.ensure_factory::<A>();
        self.ensure_factory::<B>();
        let sig = vec![TypeId::of::<A>(), TypeId::of::<B>()];
        let arch_id = self.get_or_create_archetype(sig);
        let entity = self.alloc_entity_in(arch_id);
        let tick = self.tick;
        let arch = &mut self.archetypes[arch_id];
        arch.column_mut::<A>().unwrap().push(a, tick);
        arch.column_mut::<B>().unwrap().push(b, tick);
        entity
    }

    /// Fast archetype-direct spawn with 3 components (zero intermediate migration).
    pub fn spawn_3<
        A: Send + Sync + 'static,
        B: Send + Sync + 'static,
        C: Send + Sync + 'static,
    >(
        &mut self,
        a: A,
        b: B,
        c: C,
    ) -> Entity {
        self.ensure_factory::<A>();
        self.ensure_factory::<B>();
        self.ensure_factory::<C>();
        let sig = vec![TypeId::of::<A>(), TypeId::of::<B>(), TypeId::of::<C>()];
        let arch_id = self.get_or_create_archetype(sig);
        let entity = self.alloc_entity_in(arch_id);
        let tick = self.tick;
        let arch = &mut self.archetypes[arch_id];
        arch.column_mut::<A>().unwrap().push(a, tick);
        arch.column_mut::<B>().unwrap().push(b, tick);
        arch.column_mut::<C>().unwrap().push(c, tick);
        entity
    }

    fn alloc_entity_in(&mut self, arch_id: usize) -> Entity {
        let entity = if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            Entity::new(idx, slot.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(EntitySlot { generation: 1, location: None });
            Entity::new(idx, 1)
        };
        let row = self.archetypes[arch_id].entities.len();
        self.archetypes[arch_id].entities.push(entity);
        self.slots[entity.index as usize].location = Some(EntityLocation { archetype_id: arch_id, row });
        self.alive_count += 1;
        entity
    }

    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.slots
            .get(entity.index as usize)
            .is_some_and(|s| s.generation == entity.generation && s.location.is_some())
    }

    /// Despawns an entity in O(components) via swap-remove and increments its generation.
    pub fn despawn(&mut self, entity: Entity) -> bool {
        let Some(slot) = self.slots.get_mut(entity.index as usize) else {
            return false;
        };
        if slot.generation != entity.generation {
            return false;
        }
        let Some(loc) = slot.location.take() else {
            return false;
        };
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(entity.index);
        self.alive_count -= 1;

        let arch = &mut self.archetypes[loc.archetype_id];
        arch.entities.swap_remove(loc.row);
        for col in arch.columns.values_mut() {
            col.swap_remove_drop(loc.row);
        }
        if loc.row < arch.entities.len() {
            let moved = arch.entities[loc.row];
            if let Some(m_loc) = self.slots[moved.index as usize].location.as_mut() {
                m_loc.row = loc.row;
            }
        }
        true
    }

    /// Inserts or replaces component `T` on `entity`, migrating archetype via cached edges if needed.
    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: Entity, value: T) -> bool {
        let Some(loc) = self.location(entity) else {
            return false;
        };
        self.ensure_factory::<T>();
        let ty = TypeId::of::<T>();
        let tick = self.tick;

        // Fast path: entity already has component T -> overwrite in place.
        if self.archetypes[loc.archetype_id].has_component(ty) {
            let col = self.archetypes[loc.archetype_id].column_mut::<T>().unwrap();
            col.data[loc.row] = value;
            col.changed_ticks[loc.row] = tick;
            return true;
        }

        // Lookup or build archetype transition edge.
        let dst_id = if let Some(&cached) = self.archetypes[loc.archetype_id].add_edges.get(&ty) {
            cached
        } else {
            let mut next_sig = self.archetypes[loc.archetype_id].signature.clone();
            next_sig.push(ty);
            let id = self.get_or_create_archetype(next_sig);
            self.archetypes[loc.archetype_id].add_edges.insert(ty, id);
            id
        };

        self.migrate_entity(entity, loc, dst_id);
        let new_loc = self.location(entity).unwrap();
        self.archetypes[new_loc.archetype_id]
            .column_mut::<T>()
            .unwrap()
            .push(value, tick);
        true
    }

    /// Removes component `T` from `entity`.
    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: Entity) -> bool {
        let Some(loc) = self.location(entity) else {
            return false;
        };
        let ty = TypeId::of::<T>();
        if !self.archetypes[loc.archetype_id].has_component(ty) {
            return false;
        }
        let dst_id = if let Some(&cached) = self.archetypes[loc.archetype_id].remove_edges.get(&ty) {
            cached
        } else {
            let next_sig: Vec<TypeId> = self.archetypes[loc.archetype_id]
                .signature
                .iter()
                .copied()
                .filter(|&t| t != ty)
                .collect();
            let id = self.get_or_create_archetype(next_sig);
            self.archetypes[loc.archetype_id].remove_edges.insert(ty, id);
            id
        };

        self.migrate_entity(entity, loc, dst_id);
        true
    }

    fn migrate_entity(&mut self, entity: Entity, loc: EntityLocation, dst_id: usize) {
        let src_id = loc.archetype_id;
        assert_ne!(src_id, dst_id);

        let (src, dst) = if src_id < dst_id {
            let (left, right) = self.archetypes.split_at_mut(dst_id);
            (&mut left[src_id], &mut right[0])
        } else {
            let (left, right) = self.archetypes.split_at_mut(src_id);
            (&mut right[0], &mut left[dst_id])
        };

        src.entities.swap_remove(loc.row);
        let new_row = dst.entities.len();
        dst.entities.push(entity);

        for (&col_ty, src_col) in &mut src.columns {
            if let Some(dst_col) = dst.columns.get_mut(&col_ty) {
                src_col.move_row_to(loc.row, dst_col.as_mut());
            } else {
                src_col.swap_remove_drop(loc.row);
            }
        }

        if loc.row < src.entities.len() {
            let moved = src.entities[loc.row];
            if let Some(m_loc) = self.slots[moved.index as usize].location.as_mut() {
                m_loc.row = loc.row;
            }
        }
        self.slots[entity.index as usize].location =
            Some(EntityLocation { archetype_id: dst_id, row: new_row });
    }

    #[inline]
    pub fn location(&self, entity: Entity) -> Option<EntityLocation> {
        let slot = self.slots.get(entity.index as usize)?;
        if slot.generation == entity.generation {
            slot.location
        } else {
            None
        }
    }

    #[inline]
    pub fn get<T: Send + Sync + 'static>(&self, entity: Entity) -> Option<&T> {
        let loc = self.location(entity)?;
        let col = self.archetypes[loc.archetype_id].column::<T>()?;
        col.data.get(loc.row)
    }

    #[inline]
    pub fn get_mut<T: Send + Sync + 'static>(&mut self, entity: Entity) -> Option<&mut T> {
        let loc = self.location(entity)?;
        let tick = self.tick;
        let col = self.archetypes[loc.archetype_id].column_mut::<T>()?;
        col.changed_ticks[loc.row] = tick;
        col.data.get_mut(loc.row)
    }

    #[inline]
    pub fn has<T: Send + Sync + 'static>(&self, entity: Entity) -> bool {
        self.location(entity)
            .is_some_and(|loc| self.archetypes[loc.archetype_id].has_component(TypeId::of::<T>()))
    }

    /// Returns all currently alive entities.
    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.archetypes.iter().flat_map(|a| a.entities.iter().copied())
    }

    // ---- Queries (contiguous SoA slice loops for peak CPU L1/L2 cache speed) ----

    pub fn query_1<A: Send + Sync + 'static>(&self) -> impl Iterator<Item = (Entity, &A)> {
        self.archetypes.iter().filter_map(|arch| {
            let col_a = arch.column::<A>()?;
            Some(arch.entities.iter().copied().zip(col_a.data.iter()))
        }).flatten()
    }

    pub fn query_1_mut<A: Send + Sync + 'static>(
        &mut self,
    ) -> impl Iterator<Item = (Entity, &mut A)> {
        let tick = self.tick;
        self.archetypes
            .iter_mut()
            .filter_map(move |arch| {
                let entities = &arch.entities;
                let col_a = arch
                    .columns
                    .get_mut(&TypeId::of::<A>())?
                    .as_any_mut()
                    .downcast_mut::<TypedColumn<A>>()?;
                col_a.changed_ticks.fill(tick);
                Some(entities.iter().copied().zip(col_a.data.iter_mut()))
            })
            .flatten()
    }

    pub fn query_2<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &self,
    ) -> impl Iterator<Item = (Entity, &A, &B)> {
        self.archetypes
            .iter()
            .filter_map(|arch| {
                let ca = arch.column::<A>()?;
                let cb = arch.column::<B>()?;
                Some(
                    arch.entities
                        .iter()
                        .copied()
                        .zip(ca.data.iter())
                        .zip(cb.data.iter())
                        .map(|((e, a), b)| (e, a, b)),
                )
            })
            .flatten()
    }

    pub fn query_3<
        A: Send + Sync + 'static,
        B: Send + Sync + 'static,
        C: Send + Sync + 'static,
    >(
        &self,
    ) -> impl Iterator<Item = (Entity, &A, &B, &C)> {
        self.archetypes
            .iter()
            .filter_map(|arch| {
                let ca = arch.column::<A>()?;
                let cb = arch.column::<B>()?;
                let cc = arch.column::<C>()?;
                Some(
                    arch.entities
                        .iter()
                        .copied()
                        .zip(ca.data.iter())
                        .zip(cb.data.iter())
                        .zip(cc.data.iter())
                        .map(|(((e, a), b), c)| (e, a, b, c)),
                )
            })
            .flatten()
    }

    /// Direct contiguous slice callback for `(A mut, B ref)` with zero iterator overhead.
    pub fn for_each_2_mut<A, B>(&mut self, mut f: impl FnMut(&mut [A], &[B]))
    where
        A: Send + Sync + 'static,
        B: Send + Sync + 'static,
    {
        let tick = self.tick;
        for arch in &mut self.archetypes {
            if arch.is_empty() {
                continue;
            }
            if let Some((ca, cb)) = arch.columns_2_mut::<A, B>() {
                ca.changed_ticks.fill(tick);
                f(ca.as_mut_slice(), cb.as_slice());
            }
        }
    }

    /// Parallel multi-core archetype chunk iteration over `(A mut, B ref)` via [`JobSystem`].
    ///
    /// Splits contiguous SoA slices across all worker threads with zero locks or heap allocations.
    pub fn par_for_each_2_mut<A, B>(
        &mut self,
        jobs: &JobSystem,
        min_chunk: usize,
        f: impl Fn(&mut [A], &[B]) + Sync,
    ) where
        A: Send + Sync + 'static,
        B: Send + Sync + 'static,
    {
        let tick = self.tick;
        let chunk_min = min_chunk.max(64);
        for arch in &mut self.archetypes {
            let n = arch.len();
            if n == 0 {
                continue;
            }
            if let Some((ca, cb)) = arch.columns_2_mut::<A, B>() {
                ca.changed_ticks.fill(tick);
                let a_slice = ca.as_mut_slice();
                let b_slice = cb.as_slice();
                if n <= chunk_min || jobs.thread_count() <= 1 {
                    f(a_slice, b_slice);
                } else {
                    let target = (jobs.thread_count() * 2).min(n.div_ceil(chunk_min));
                    let step = n.div_ceil(target).max(chunk_min);
                    jobs.scope(|s| {
                        let f_ref = &f;
                        for (ac, bc) in a_slice.chunks_mut(step).zip(b_slice.chunks(step)) {
                            s.spawn(move || f_ref(ac, bc));
                        }
                    });
                }
            }
        }
    }

    // ---- Global Resources ----

    pub fn insert_resource<R: Send + Sync + 'static>(&mut self, resource: R) {
        self.resources.insert(TypeId::of::<R>(), Box::new(resource));
    }

    #[inline]
    pub fn resource<R: Send + Sync + 'static>(&self) -> Option<&R> {
        self.resources.get(&TypeId::of::<R>()).and_then(|r| r.downcast_ref::<R>())
    }

    #[inline]
    pub fn resource_mut<R: Send + Sync + 'static>(&mut self) -> Option<&mut R> {
        self.resources.get_mut(&TypeId::of::<R>()).and_then(|r| r.downcast_mut::<R>())
    }

    pub fn remove_resource<R: Send + Sync + 'static>(&mut self) -> Option<R> {
        self.resources
            .remove(&TypeId::of::<R>())
            .and_then(|r| r.downcast::<R>().ok().map(|b| *b))
    }
}
