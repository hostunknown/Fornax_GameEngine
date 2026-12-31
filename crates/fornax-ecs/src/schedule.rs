use crate::World;
use core::any::TypeId;
use fornax_core::JobSystem;

/// Well-defined frame execution stages.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum Stage {
    PreUpdate = 0,
    FixedUpdate = 1,
    Update = 2,
    PostUpdate = 3,
    RenderExtract = 4,
}

/// Read/Write component & resource access footprint used by the parallel DAG scheduler.
#[derive(Clone, Debug, Default)]
pub struct AccessSet {
    pub reads: Vec<TypeId>,
    pub writes: Vec<TypeId>,
    pub exclusive: bool,
}

impl AccessSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn read<T: 'static>(mut self) -> Self {
        let id = TypeId::of::<T>();
        if !self.reads.contains(&id) {
            self.reads.push(id);
        }
        self
    }

    pub fn write<T: 'static>(mut self) -> Self {
        let id = TypeId::of::<T>();
        if !self.writes.contains(&id) {
            self.writes.push(id);
        }
        self
    }

    pub fn exclusive(mut self) -> Self {
        self.exclusive = true;
        self
    }

    /// Returns `true` if two systems cannot safely run concurrently.
    pub fn conflicts_with(&self, other: &Self) -> bool {
        if self.exclusive || other.exclusive {
            return true;
        }
        for w in &self.writes {
            if other.writes.contains(w) || other.reads.contains(w) {
                return true;
            }
        }
        for w in &other.writes {
            if self.reads.contains(w) {
                return true;
            }
        }
        false
    }
}

pub type SystemFn = Box<dyn FnMut(&mut World, &JobSystem) + Send>;

pub struct SystemDescriptor {
    pub name: &'static str,
    pub stage: Stage,
    pub access: AccessSet,
    pub func: SystemFn,
}

/// Automatic conflict-resolving DAG scheduler grouping non-conflicting systems into waves.
pub struct Schedule {
    systems: Vec<SystemDescriptor>,
    /// Precomputed parallel execution waves per stage (indices into `systems`).
    waves: [Vec<Vec<usize>>; 5],
    dirty: bool,
}

impl Default for Schedule {
    fn default() -> Self {
        Self::new()
    }
}

impl Schedule {
    pub fn new() -> Self {
        Self {
            systems: Vec::new(),
            waves: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            dirty: true,
        }
    }

    pub fn add_system<F>(&mut self, stage: Stage, name: &'static str, access: AccessSet, func: F)
    where
        F: FnMut(&mut World, &JobSystem) + Send + 'static,
    {
        self.systems.push(SystemDescriptor {
            name,
            stage,
            access,
            func: Box::new(func),
        });
        self.dirty = true;
    }

    /// Builds topological conflict-free parallel waves for every stage.
    pub fn build(&mut self) {
        for w in &mut self.waves {
            w.clear();
        }
        for stage_idx in 0..5 {
            let stage_systems: Vec<usize> = self
                .systems
                .iter()
                .enumerate()
                .filter(|(_, s)| s.stage as usize == stage_idx)
                .map(|(i, _)| i)
                .collect();

            let mut waves: Vec<Vec<usize>> = Vec::new();
            for sys_idx in stage_systems {
                let mut placed = false;
                // Greedy placement into earliest wave with zero data conflicts (preserving order of conflicting peers).
                let mut min_wave = 0;
                for (w_i, wave) in waves.iter().enumerate() {
                    if wave.iter().any(|&other| {
                        self.systems[sys_idx].access.conflicts_with(&self.systems[other].access)
                    }) {
                        min_wave = w_i + 1;
                    }
                }
                if min_wave < waves.len() {
                    waves[min_wave].push(sys_idx);
                    placed = true;
                }
                if !placed {
                    waves.push(vec![sys_idx]);
                }
            }
            self.waves[stage_idx] = waves;
        }
        self.dirty = false;
    }

    /// Returns the computed parallel wave plan for diagnostics & profiling.
    pub fn wave_plan(&mut self, stage: Stage) -> Vec<Vec<&'static str>> {
        if self.dirty {
            self.build();
        }
        self.waves[stage as usize]
            .iter()
            .map(|wave| wave.iter().map(|&idx| self.systems[idx].name).collect())
            .collect()
    }

    /// Runs every wave in `stage`. Non-conflicting systems inside a wave execute concurrently
    /// via `JobSystem::scope` while exclusive systems run on the main thread.
    pub fn run_stage(&mut self, stage: Stage, world: &mut World, jobs: &JobSystem) {
        if self.dirty {
            self.build();
        }
        let waves = self.waves[stage as usize].clone();
        for wave in waves {
            if wave.len() == 1 {
                let idx = wave[0];
                (self.systems[idx].func)(world, jobs);
                continue;
            }
            // SAFETY: Wave construction guarantees every pair of systems in `wave` has strictly
            // disjoint component/resource read/write AccessSets and none are exclusive.
            let world_ptr = world as *mut World as usize;
            let sys_base = self.systems.as_mut_ptr() as usize;
            jobs.scope(|s| {
                for idx in wave {
                    s.spawn(move || unsafe {
                        let w = &mut *(world_ptr as *mut World);
                        let sys = &mut *(sys_base as *mut SystemDescriptor).add(idx);
                        (sys.func)(w, jobs);
                    });
                }
            });
        }
    }
}
