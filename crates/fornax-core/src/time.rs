use std::time::Instant;

/// High-resolution simulation & rendering clock.
#[derive(Clone, Debug)]
pub struct Clock {
    start: Instant,
    last: Instant,
    pub dt: f32,
    pub elapsed: f32,
    pub frame: u64,
    pub time_scale: f32,
    pub max_dt: f32,
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last: now,
            dt: 1.0 / 60.0,
            elapsed: 0.0,
            frame: 0,
            time_scale: 1.0,
            max_dt: 0.1,
        }
    }

    pub fn tick(&mut self) -> f32 {
        let now = Instant::now();
        let raw_dt = (now - self.last).as_secs_f32().min(self.max_dt);
        self.last = now;
        self.dt = raw_dt * self.time_scale;
        self.elapsed += self.dt;
        self.frame += 1;
        self.dt
    }

    pub fn wall_elapsed(&self) -> f32 {
        self.start.elapsed().as_secs_f32()
    }
}

/// Deterministic fixed-timestep accumulator with spiral-of-death guard.
#[derive(Clone, Debug)]
pub struct FixedTimestep {
    pub step: f32,
    pub accumulator: f32,
    pub max_steps_per_frame: u32,
    pub total_ticks: u64,
}

impl FixedTimestep {
    pub fn new(hz: f32) -> Self {
        Self {
            step: 1.0 / hz.max(1.0),
            accumulator: 0.0,
            max_steps_per_frame: 6,
            total_ticks: 0,
        }
    }

    /// Accumulates `dt` and invokes `on_tick(step)` for each fixed tick due.
    pub fn advance(&mut self, dt: f32, mut on_tick: impl FnMut(f32)) -> u32 {
        self.accumulator += dt.min(self.step * self.max_steps_per_frame as f32);
        let mut steps = 0;
        while self.accumulator >= self.step && steps < self.max_steps_per_frame {
            on_tick(self.step);
            self.accumulator -= self.step;
            self.total_ticks += 1;
            steps += 1;
        }
        steps
    }

    /// Interpolation alpha `[0, 1]` for smooth visual rendering between fixed physics states.
    #[inline(always)]
    pub fn alpha(&self) -> f32 {
        (self.accumulator / self.step).clamp(0.0, 1.0)
    }
}
