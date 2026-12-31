use parking_lot::Mutex;
use std::collections::VecDeque;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub struct LogEntry {
    pub level: LogLevel,
    pub subsystem: &'static str,
    pub message: String,
}

/// Thread-safe ring buffer of engine logs for Fornax Studio's live console.
pub struct LogRing {
    entries: Mutex<VecDeque<LogEntry>>,
    capacity: usize,
}

impl Default for LogRing {
    fn default() -> Self {
        Self::new(512)
    }
}

impl LogRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Mutex::new(VecDeque::with_capacity(capacity)),
            capacity,
        }
    }

    pub fn push(&self, level: LogLevel, subsystem: &'static str, message: impl Into<String>) {
        let mut q = self.entries.lock();
        if q.len() >= self.capacity {
            q.pop_front();
        }
        q.push_back(LogEntry { level, subsystem, message: message.into() });
    }

    pub fn snapshot(&self, max_entries: usize) -> Vec<LogEntry> {
        let q = self.entries.lock();
        let skip = q.len().saturating_sub(max_entries);
        q.iter().skip(skip).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::{FrameArena, FrameCounters, JobSystem, Pcg64, Profiler, SlotMap};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn arena_slotmap_jobs_and_profiler() {
        // Arena
        let mut arena = FrameArena::new(4096);
        let slice = arena.alloc_slice_copy(&[1u32, 2, 3, 4]);
        assert_eq!(slice, &[1, 2, 3, 4]);
        assert!(arena.bytes_allocated() >= 16);
        arena.reset();
        assert_eq!(arena.bytes_allocated(), 0);

        // SlotMap generational safety
        let mut sm = SlotMap::new();
        let h1 = sm.insert("alpha");
        let h2 = sm.insert("beta");
        assert_eq!(sm.get(h1), Some(&"alpha"));
        assert_eq!(sm.remove(h1), Some("alpha"));
        assert_eq!(sm.get(h1), None);
        let h3 = sm.insert("gamma");
        assert_eq!(sm.get(h1), None); // Old generation rejected
        assert_eq!(sm.get(h2), Some(&"beta"));
        assert_eq!(sm.get(h3), Some(&"gamma"));

        // Work-stealing JobSystem parallel_for_each_mut
        let jobs = JobSystem::new(4);
        let mut data: Vec<u32> = (0..10_000).collect();
        jobs.parallel_for_each_mut(&mut data, 256, |chunk| {
            for x in chunk {
                *x = x.wrapping_mul(3).wrapping_add(1);
            }
        });
        assert_eq!(data[0], 1);
        assert_eq!(data[9999], 9999 * 3 + 1);

        let sum = AtomicUsize::new(0);
        jobs.parallel_for(1000, 64, |r| {
            let local: usize = r.sum();
            sum.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 499_500);

        // Deterministic PRNG
        let mut r1 = Pcg64::new(42);
        let mut r2 = Pcg64::new(42);
        for _ in 0..32 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }

        // Profiler
        let mut prof = Profiler::new();
        prof.begin_frame();
        prof.measure_cpu("sim", || std::hint::black_box(42));
        prof.end_frame(FrameCounters {
            frame_index: 1,
            draw_calls: 10,
            triangles: 1000,
            meshlets_total: 16,
            meshlets_visible: 12,
            entity_count: 500,
            physics_bodies: 20,
        });
        assert_eq!(prof.latest.frame_index, 1);
        assert_eq!(prof.latest.passes.len(), 1);
    }
}
