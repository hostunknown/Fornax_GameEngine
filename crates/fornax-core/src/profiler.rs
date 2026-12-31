use std::time::Instant;

pub const FRAME_HISTORY_LEN: usize = 240;

#[derive(Clone, Debug)]
pub struct PassTiming {
    pub name: &'static str,
    pub duration_ms: f32,
    pub is_gpu: bool,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct FrameCounters {
    pub frame_index: u64,
    pub draw_calls: u32,
    pub triangles: u32,
    pub meshlets_total: u32,
    pub meshlets_visible: u32,
    pub entity_count: u32,
    pub physics_bodies: u32,
}

#[derive(Clone, Debug, Default)]
pub struct FrameMetrics {
    pub frame_index: u64,
    pub frame_ms: f32,
    pub fps: f32,
    pub avg_fps: f32,
    pub low_1pct_fps: f32,
    pub draw_calls: u32,
    pub triangles: u32,
    pub meshlets_total: u32,
    pub meshlets_visible: u32,
    pub entity_count: u32,
    pub physics_bodies: u32,
    pub passes: Vec<PassTiming>,
}

/// Real-time ring-buffer profiler feeding Fornax Studio's live performance HUD.
pub struct Profiler {
    history_ms: [f32; FRAME_HISTORY_LEN],
    cursor: usize,
    filled: usize,
    frame_start: Instant,
    current_passes: Vec<PassTiming>,
    pub latest: FrameMetrics,
}

impl Default for Profiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Profiler {
    pub fn new() -> Self {
        Self {
            history_ms: [16.666; FRAME_HISTORY_LEN],
            cursor: 0,
            filled: 0,
            frame_start: Instant::now(),
            current_passes: Vec::with_capacity(32),
            latest: FrameMetrics::default(),
        }
    }

    #[inline]
    pub fn begin_frame(&mut self) {
        self.frame_start = Instant::now();
        self.current_passes.clear();
    }

    #[inline]
    pub fn record_pass(&mut self, name: &'static str, duration_ms: f32, is_gpu: bool) {
        self.current_passes.push(PassTiming { name, duration_ms, is_gpu });
    }

    #[inline]
    pub fn measure_cpu<R>(&mut self, name: &'static str, f: impl FnOnce() -> R) -> R {
        let t0 = Instant::now();
        let res = f();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.record_pass(name, ms, false);
        res
    }

    pub fn end_frame(&mut self, counters: FrameCounters) {
        let frame_ms = (self.frame_start.elapsed().as_secs_f32() * 1000.0).max(0.001);
        self.history_ms[self.cursor] = frame_ms;
        self.cursor = (self.cursor + 1) % FRAME_HISTORY_LEN;
        if self.filled < FRAME_HISTORY_LEN {
            self.filled += 1;
        }

        let mut sum = 0.0f32;
        let mut sorted = [0.0f32; FRAME_HISTORY_LEN];
        for i in 0..self.filled {
            let v = self.history_ms[i];
            sum += v;
            sorted[i] = v;
        }
        let slice = &mut sorted[..self.filled];
        slice.sort_by(|a, b| a.total_cmp(b));
        let avg_ms = (sum / self.filled as f32).max(0.001);
        let p99_idx = ((self.filled as f32) * 0.99).floor() as usize;
        let p99_ms = slice[p99_idx.min(self.filled - 1)].max(0.001);

        self.latest = FrameMetrics {
            frame_index: counters.frame_index,
            frame_ms,
            fps: 1000.0 / frame_ms,
            avg_fps: 1000.0 / avg_ms,
            low_1pct_fps: 1000.0 / p99_ms,
            draw_calls: counters.draw_calls,
            triangles: counters.triangles,
            meshlets_total: counters.meshlets_total,
            meshlets_visible: counters.meshlets_visible,
            entity_count: counters.entity_count,
            physics_bodies: counters.physics_bodies,
            passes: self.current_passes.clone(),
        };
    }

    /// Returns ordered frame times from oldest to newest for HUD sparkline rendering.
    pub fn frame_history_ordered(&self, out: &mut Vec<f32>) {
        out.clear();
        if self.filled < FRAME_HISTORY_LEN {
            out.extend_from_slice(&self.history_ms[..self.filled]);
        } else {
            out.extend_from_slice(&self.history_ms[self.cursor..]);
            out.extend_from_slice(&self.history_ms[..self.cursor]);
        }
    }
}
