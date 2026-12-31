use crate::{Entity, World};

type DeferredCmd = Box<dyn FnOnce(&mut World) + Send>;

/// Deferred structural ECS command queue executed cleanly between schedule stages.
#[derive(Default)]
pub struct CommandBuffer {
    commands: Vec<DeferredCmd>,
}

impl CommandBuffer {
    pub fn new() -> Self {
        Self { commands: Vec::new() }
    }

    pub fn push(&mut self, cmd: impl FnOnce(&mut World) + Send + 'static) {
        self.commands.push(Box::new(cmd));
    }

    pub fn despawn(&mut self, entity: Entity) {
        self.push(move |w| {
            w.despawn(entity);
        });
    }

    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: Entity, component: T) {
        self.push(move |w| {
            w.insert(entity, component);
        });
    }

    pub fn apply(&mut self, world: &mut World) {
        for cmd in self.commands.drain(..) {
            cmd(world);
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}
