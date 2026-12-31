use crate::Entity;
use core::any::{Any, TypeId};
use std::collections::HashMap;

/// Type-erased contiguous SoA column storing component values plus per-row change ticks.
pub trait AnyColumn: Send + Sync {
    fn type_id(&self) -> TypeId;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn swap_remove_drop(&mut self, row: usize);
    fn push_boxed(&mut self, value: Box<dyn Any + Send + Sync>, tick: u32);
    fn move_row_to(&mut self, row: usize, dst: &mut dyn AnyColumn);
    fn create_empty(&self) -> Box<dyn AnyColumn>;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn changed_ticks(&self) -> &[u32];
    fn added_ticks(&self) -> &[u32];
    fn mark_all_changed(&mut self, tick: u32);
    fn mark_row_changed(&mut self, row: usize, tick: u32);
}

pub struct TypedColumn<T: Send + Sync + 'static> {
    pub data: Vec<T>,
    pub added_ticks: Vec<u32>,
    pub changed_ticks: Vec<u32>,
}

impl<T: Send + Sync + 'static> TypedColumn<T> {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            added_ticks: Vec::new(),
            changed_ticks: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn push(&mut self, value: T, tick: u32) {
        self.data.push(value);
        self.added_ticks.push(tick);
        self.changed_ticks.push(tick);
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
}

impl<T: Send + Sync + 'static> Default for TypedColumn<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + Sync + 'static> AnyColumn for TypedColumn<T> {
    #[inline(always)]
    fn type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn swap_remove_drop(&mut self, row: usize) {
        self.data.swap_remove(row);
        self.added_ticks.swap_remove(row);
        self.changed_ticks.swap_remove(row);
    }

    fn push_boxed(&mut self, value: Box<dyn Any + Send + Sync>, tick: u32) {
        let v = *value.downcast::<T>().expect("type mismatch pushing into TypedColumn");
        self.push(v, tick);
    }

    fn move_row_to(&mut self, row: usize, dst: &mut dyn AnyColumn) {
        let val = self.data.swap_remove(row);
        let added = self.added_ticks.swap_remove(row);
        let changed = self.changed_ticks.swap_remove(row);
        let dst_col = dst
            .as_any_mut()
            .downcast_mut::<TypedColumn<T>>()
            .expect("target column type mismatch");
        dst_col.data.push(val);
        dst_col.added_ticks.push(added);
        dst_col.changed_ticks.push(changed);
    }

    fn create_empty(&self) -> Box<dyn AnyColumn> {
        Box::new(TypedColumn::<T>::new())
    }

    #[inline(always)]
    fn as_any(&self) -> &dyn Any {
        self
    }

    #[inline(always)]
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    #[inline(always)]
    fn changed_ticks(&self) -> &[u32] {
        &self.changed_ticks
    }

    #[inline(always)]
    fn added_ticks(&self) -> &[u32] {
        &self.added_ticks
    }

    #[inline]
    fn mark_all_changed(&mut self, tick: u32) {
        self.changed_ticks.fill(tick);
    }

    #[inline]
    fn mark_row_changed(&mut self, row: usize, tick: u32) {
        if let Some(slot) = self.changed_ticks.get_mut(row) {
            *slot = tick;
        }
    }
}

/// Contiguous Structure-of-Arrays table storing all entities sharing an identical set of components.
pub struct Archetype {
    pub id: usize,
    pub signature: Vec<TypeId>,
    pub entities: Vec<Entity>,
    pub columns: HashMap<TypeId, Box<dyn AnyColumn>>,
    /// Cached graph transitions for O(1) structural add/remove archetype lookup.
    pub add_edges: HashMap<TypeId, usize>,
    pub remove_edges: HashMap<TypeId, usize>,
}

impl Archetype {
    pub fn new(id: usize, signature: Vec<TypeId>, columns: HashMap<TypeId, Box<dyn AnyColumn>>) -> Self {
        Self {
            id,
            signature,
            entities: Vec::new(),
            columns,
            add_edges: HashMap::new(),
            remove_edges: HashMap::new(),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    #[inline(always)]
    pub fn has_component(&self, ty: TypeId) -> bool {
        self.columns.contains_key(&ty)
    }

    #[inline]
    pub fn column<T: Send + Sync + 'static>(&self) -> Option<&TypedColumn<T>> {
        self.columns
            .get(&TypeId::of::<T>())
            .and_then(|c| c.as_any().downcast_ref::<TypedColumn<T>>())
    }

    #[inline]
    pub fn column_mut<T: Send + Sync + 'static>(&mut self) -> Option<&mut TypedColumn<T>> {
        self.columns
            .get_mut(&TypeId::of::<T>())
            .and_then(|c| c.as_any_mut().downcast_mut::<TypedColumn<T>>())
    }

    /// Borrows two distinct typed columns mutably/immutably simultaneously without cloning.
    #[inline]
    pub fn columns_2_mut<A: Send + Sync + 'static, B: Send + Sync + 'static>(
        &mut self,
    ) -> Option<(&mut TypedColumn<A>, &mut TypedColumn<B>)> {
        let ta = TypeId::of::<A>();
        let tb = TypeId::of::<B>();
        assert_ne!(ta, tb, "cannot borrow the same component column twice mutably");
        let pa = self.columns.get_mut(&ta)? as *mut Box<dyn AnyColumn>;
        let pb = self.columns.get_mut(&tb)? as *mut Box<dyn AnyColumn>;
        unsafe {
            let ca = (*pa).as_any_mut().downcast_mut::<TypedColumn<A>>()?;
            let cb = (*pb).as_any_mut().downcast_mut::<TypedColumn<B>>()?;
            Some((ca, cb))
        }
    }

    /// Borrows three distinct typed columns simultaneously.
    #[inline]
    pub fn columns_3_mut<
        A: Send + Sync + 'static,
        B: Send + Sync + 'static,
        C: Send + Sync + 'static,
    >(
        &mut self,
    ) -> Option<(&mut TypedColumn<A>, &mut TypedColumn<B>, &mut TypedColumn<C>)> {
        let ta = TypeId::of::<A>();
        let tb = TypeId::of::<B>();
        let tc = TypeId::of::<C>();
        assert!(ta != tb && tb != tc && ta != tc, "duplicate component types in columns_3_mut");
        let pa = self.columns.get_mut(&ta)? as *mut Box<dyn AnyColumn>;
        let pb = self.columns.get_mut(&tb)? as *mut Box<dyn AnyColumn>;
        let pc = self.columns.get_mut(&tc)? as *mut Box<dyn AnyColumn>;
        unsafe {
            let ca = (*pa).as_any_mut().downcast_mut::<TypedColumn<A>>()?;
            let cb = (*pb).as_any_mut().downcast_mut::<TypedColumn<B>>()?;
            let cc = (*pc).as_any_mut().downcast_mut::<TypedColumn<C>>()?;
            Some((ca, cb, cc))
        }
    }
}
