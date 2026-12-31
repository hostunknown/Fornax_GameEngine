use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

type BoxedJob = Box<dyn FnOnce() + Send + 'static>;

struct SharedQueue {
    queues: Vec<Mutex<VecDeque<BoxedJob>>>,
    wake_lock: Mutex<()>,
    wake_cv: Condvar,
    shutdown: AtomicBool,
    pending: AtomicUsize,
}

impl SharedQueue {
    fn pop_or_steal(&self, worker_id: usize) -> Option<BoxedJob> {
        // LIFO pop from local deque for hot cache locality.
        if let Some(job) = self.queues[worker_id].lock().pop_back() {
            return Some(job);
        }
        // FIFO steal from peer workers.
        let n = self.queues.len();
        for offset in 1..n {
            let victim = (worker_id + offset) % n;
            if let Some(mut q) = self.queues[victim].try_lock()
                && let Some(job) = q.pop_front()
            {
                return Some(job);
            }
        }
        None
    }
}

/// Multi-threaded work-stealing job system with zero-`'static` scoped fork-join.
///
/// Designed to saturate all physical/logical CPU cores for ECS systems, physics
/// broadphase/islands, asset baking, and SoA math kernels.
pub struct JobSystem {
    shared: Arc<SharedQueue>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
    next_queue: AtomicUsize,
}

impl JobSystem {
    /// Creates a new work-stealing pool using `num_threads` background workers.
    /// Pass `0` to automatically match hardware parallelism.
    pub fn new(num_threads: usize) -> Self {
        let count = if num_threads == 0 {
            thread::available_parallelism().map(|n| n.get()).unwrap_or(4).max(2)
        } else {
            num_threads.max(1)
        };
        let queues = (0..count).map(|_| Mutex::new(VecDeque::with_capacity(64))).collect();
        let shared = Arc::new(SharedQueue {
            queues,
            wake_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            pending: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(count);
        for id in 0..count {
            let q = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("fornax-worker-{id}"))
                .spawn(move || worker_loop(id, q))
                .expect("spawn fornax worker thread");
            workers.push(handle);
        }

        Self {
            shared,
            workers,
            num_threads: count,
            next_queue: AtomicUsize::new(0),
        }
    }

    #[inline(always)]
    pub fn thread_count(&self) -> usize {
        self.num_threads
    }

    /// Spawns a fire-and-forget `'static` job onto the work-stealing pool.
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.enqueue_boxed(Box::new(f));
    }

    fn enqueue_boxed(&self, job: BoxedJob) {
        let idx = self.next_queue.fetch_add(1, Ordering::Relaxed) % self.num_threads;
        self.shared.pending.fetch_add(1, Ordering::Release);
        self.shared.queues[idx].lock().push_back(job);
        self.shared.wake_cv.notify_one();
    }

    /// Executes a scoped fork-join block where spawned tasks can borrow local stack data.
    ///
    /// The calling thread participates in executing queued work while waiting, avoiding
    /// thread oversubscription and deadlock even under nested scopes.
    pub fn scope<'scope, F, R>(&self, f: F) -> R
    where
        F: FnOnce(&Scope<'scope, '_>) -> R,
    {
        let remaining = Arc::new(AtomicUsize::new(0));
        let scope = Scope {
            jobs: self,
            remaining: Arc::clone(&remaining),
            _marker: core::marker::PhantomData,
        };
        let result = f(&scope);

        // Help drain queued work until all jobs spawned inside this scope finish.
        while remaining.load(Ordering::Acquire) > 0 {
            if let Some(job) = self.shared.pop_or_steal(0) {
                self.shared.pending.fetch_sub(1, Ordering::AcqRel);
                job();
            } else {
                thread::yield_now();
            }
        }
        result
    }

    /// Splits `[0..len)` into chunks of at least `min_chunk` and processes them in parallel.
    pub fn parallel_for<F>(&self, len: usize, min_chunk: usize, f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        if len == 0 {
            return;
        }
        let chunk = min_chunk.max(1);
        if len <= chunk || self.num_threads <= 1 {
            f(0..len);
            return;
        }
        let target_chunks = (self.num_threads * 2).min(len.div_ceil(chunk));
        let step = len.div_ceil(target_chunks).max(chunk);
        self.scope(|s| {
            let f_ref = &f;
            let mut start = 0;
            while start < len {
                let end = (start + step).min(len);
                let range = start..end;
                s.spawn(move || f_ref(range));
                start = end;
            }
        });
    }

    /// Processes a mutable slice in parallel disjoint chunks without allocations or locks.
    pub fn parallel_for_each_mut<T, F>(&self, data: &mut [T], min_chunk: usize, f: F)
    where
        T: Send,
        F: Fn(&mut [T]) + Sync,
    {
        let len = data.len();
        if len == 0 {
            return;
        }
        let chunk = min_chunk.max(1);
        if len <= chunk || self.num_threads <= 1 {
            f(data);
            return;
        }
        let target_chunks = (self.num_threads * 2).min(len.div_ceil(chunk));
        let step = len.div_ceil(target_chunks).max(chunk);
        self.scope(|s| {
            let f_ref = &f;
            for slice in data.chunks_mut(step) {
                s.spawn(move || f_ref(slice));
            }
        });
    }
}

impl Default for JobSystem {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Drop for JobSystem {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.shared.wake_lock.lock();
            self.shared.wake_cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

pub struct Scope<'scope, 'pool> {
    jobs: &'pool JobSystem,
    remaining: Arc<AtomicUsize>,
    _marker: core::marker::PhantomData<&'scope mut &'scope ()>,
}

impl<'scope> Scope<'scope, '_> {
    pub fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        let rem = Arc::clone(&self.remaining);
        rem.fetch_add(1, Ordering::AcqRel);

        let wrapped = move || {
            f();
            rem.fetch_sub(1, Ordering::Release);
        };
        // SAFETY: `JobSystem::scope` blocks until `remaining == 0`, guaranteeing every
        // spawned closure finishes strictly before `'scope` ends.
        let boxed: Box<dyn FnOnce() + Send + 'scope> = Box::new(wrapped);
        let erased: BoxedJob = unsafe { core::mem::transmute(boxed) };
        self.jobs.enqueue_boxed(erased);
    }
}

fn worker_loop(id: usize, shared: Arc<SharedQueue>) {
    loop {
        if let Some(job) = shared.pop_or_steal(id) {
            shared.pending.fetch_sub(1, Ordering::AcqRel);
            job();
            continue;
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        let mut guard = shared.wake_lock.lock();
        if shared.pending.load(Ordering::Acquire) == 0 && !shared.shutdown.load(Ordering::Acquire) {
            shared.wake_cv.wait(&mut guard);
        }
    }
}
