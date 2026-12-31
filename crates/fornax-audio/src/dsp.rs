use fornax_math::TAU;

/// Denormal flush threshold preventing x86 subnormal float stalls on decaying audio tails.
const DENORMAL_THRESHOLD: f32 = 1e-24;

/// Filter response topology for [`BiquadFilter`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FilterKind {
    LowPass,
    HighPass,
    BandPass,
}

/// Second-order IIR biquad filter using Robert Bristow-Johnson's Audio EQ Cookbook coefficients
/// and Transposed Direct Form II state updates for numerical stability under modulation.
#[derive(Copy, Clone, Debug)]
pub struct BiquadFilter {
    kind: FilterKind,
    cutoff_hz: f32,
    q: f32,
    sample_rate: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadFilter {
    /// Creates a new biquad filter configured with the specified response, cutoff, Q, and sample rate.
    pub fn new(kind: FilterKind, cutoff_hz: f32, q: f32, sample_rate: f32) -> Self {
        let mut filter = Self {
            kind,
            cutoff_hz,
            q,
            sample_rate,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        filter.set_params(kind, cutoff_hz, q, sample_rate);
        filter
    }

    /// Creates a Butterworth-style low-pass biquad filter (`q = 0.7071` for maximally flat passband).
    #[inline]
    pub fn low_pass(cutoff_hz: f32, q: f32, sample_rate: f32) -> Self {
        Self::new(FilterKind::LowPass, cutoff_hz, q, sample_rate)
    }

    /// Creates a high-pass biquad filter.
    #[inline]
    pub fn high_pass(cutoff_hz: f32, q: f32, sample_rate: f32) -> Self {
        Self::new(FilterKind::HighPass, cutoff_hz, q, sample_rate)
    }

    /// Creates a constant-0dB-peak-gain band-pass biquad filter.
    #[inline]
    pub fn band_pass(cutoff_hz: f32, q: f32, sample_rate: f32) -> Self {
        Self::new(FilterKind::BandPass, cutoff_hz, q, sample_rate)
    }

    /// Recomputes filter coefficients without clearing internal delay state (click-free modulation).
    pub fn set_params(&mut self, kind: FilterKind, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let sr = sample_rate.max(1000.0);
        let max_cutoff = sr * 0.49;
        let cutoff = cutoff_hz.clamp(10.0, max_cutoff);
        let q_clamped = q.clamp(0.05, 32.0);

        self.kind = kind;
        self.cutoff_hz = cutoff;
        self.q = q_clamped;
        self.sample_rate = sr;

        let omega = TAU * cutoff / sr;
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let alpha = sin_w / (2.0 * q_clamped);

        let (b0, b1, b2, a0, a1, a2) = match kind {
            FilterKind::LowPass => {
                let one_minus_cos = 1.0 - cos_w;
                (
                    one_minus_cos * 0.5,
                    one_minus_cos,
                    one_minus_cos * 0.5,
                    1.0 + alpha,
                    -2.0 * cos_w,
                    1.0 - alpha,
                )
            }
            FilterKind::HighPass => {
                let one_plus_cos = 1.0 + cos_w;
                (
                    one_plus_cos * 0.5,
                    -one_plus_cos,
                    one_plus_cos * 0.5,
                    1.0 + alpha,
                    -2.0 * cos_w,
                    1.0 - alpha,
                )
            }
            FilterKind::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha),
        };

        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    /// Returns the currently configured cutoff frequency in Hz.
    #[inline]
    pub fn cutoff_hz(&self) -> f32 {
        self.cutoff_hz
    }

    /// Resets the internal filter delay registers to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Processes a single audio sample through the biquad filter.
    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        let next_z1 = self.b1 * x - self.a1 * y + self.z2;
        let next_z2 = self.b2 * x - self.a2 * y;
        self.z1 = if next_z1.abs() < DENORMAL_THRESHOLD {
            0.0
        } else {
            next_z1
        };
        self.z2 = if next_z2.abs() < DENORMAL_THRESHOLD {
            0.0
        } else {
            next_z2
        };
        y
    }

    /// Processes an in-place slice of samples.
    #[inline]
    pub fn process_slice(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process(*s);
        }
    }
}

/// Damped feedback comb filter used as a building block in [`SchroederReverb`].
#[derive(Clone, Debug)]
struct CombFilter {
    buffer: Vec<f32>,
    index: usize,
    filter_store: f32,
}

impl CombFilter {
    fn new(delay_samples: usize) -> Self {
        let len = delay_samples.max(1);
        Self {
            buffer: vec![0.0; len],
            index: 0,
            filter_store: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
        self.filter_store = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let delayed = self.buffer[self.index];
        let filtered = delayed * (1.0 - damp) + self.filter_store * damp;
        self.filter_store = if filtered.abs() < DENORMAL_THRESHOLD {
            0.0
        } else {
            filtered
        };

        let next = input + self.filter_store * feedback;
        self.buffer[self.index] = if next.abs() < DENORMAL_THRESHOLD {
            0.0
        } else {
            next
        };

        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        delayed
    }
}

/// Unity-gain Schroeder all-pass diffuser (`H(z) = (-g + z^-D) / (1 - g * z^-D)`).
#[derive(Clone, Debug)]
struct AllPassFilter {
    buffer: Vec<f32>,
    index: usize,
    gain: f32,
}

impl AllPassFilter {
    fn new(delay_samples: usize, gain: f32) -> Self {
        let len = delay_samples.max(1);
        Self {
            buffer: vec![0.0; len],
            index: 0,
            gain: gain.clamp(-0.95, 0.95),
        }
    }

    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
    }

    #[inline(always)]
    fn process(&mut self, input: f32) -> f32 {
        let delayed = self.buffer[self.index];
        let v = input + self.gain * delayed;
        let output = -self.gain * v + delayed;
        self.buffer[self.index] = if v.abs() < DENORMAL_THRESHOLD {
            0.0
        } else {
            v
        };

        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

/// Single-channel Schroeder reverberator core: 4 parallel damped comb filters into 2 series all-passes.
#[derive(Clone, Debug)]
struct SchroederChannel {
    combs: [CombFilter; 4],
    allpasses: [AllPassFilter; 2],
}

impl SchroederChannel {
    fn new(sample_rate: u32, stereo_offset_samples: usize) -> Self {
        let sr = sample_rate.max(8000) as f32;
        let ms = |t_ms: f32| -> usize { ((t_ms * 0.001 * sr).round() as usize).max(1) };

        Self {
            combs: [
                CombFilter::new(ms(29.7) + stereo_offset_samples),
                CombFilter::new(ms(37.1) + stereo_offset_samples),
                CombFilter::new(ms(41.1) + stereo_offset_samples),
                CombFilter::new(ms(43.7) + stereo_offset_samples),
            ],
            allpasses: [
                AllPassFilter::new(ms(5.0) + (stereo_offset_samples / 2), 0.65),
                AllPassFilter::new(ms(1.7) + (stereo_offset_samples / 3), 0.65),
            ],
        }
    }

    fn reset(&mut self) {
        for c in &mut self.combs {
            c.reset();
        }
        for ap in &mut self.allpasses {
            ap.reset();
        }
    }

    #[inline(always)]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let mut sum = 0.0;
        for comb in &mut self.combs {
            sum += comb.process(input, feedback, damp);
        }
        // Normalize parallel comb sum before diffusion.
        let mut diffused = sum * 0.25;
        for ap in &mut self.allpasses {
            diffused = ap.process(diffused);
        }
        diffused
    }
}

/// Stereo Schroeder algorithmic reverberator (4 parallel damped comb filters + 2 series all-pass
/// diffusers per channel, with stereo decorrelation offset).
///
/// All delay lines are pre-allocated on creation; processing performs zero heap allocations.
#[derive(Clone, Debug)]
pub struct SchroederReverb {
    left: SchroederChannel,
    right: SchroederChannel,
    feedback: f32,
    damping: f32,
}

impl SchroederReverb {
    /// Creates a new stereo Schroeder reverb tuned for `sample_rate`.
    pub fn new(sample_rate: u32) -> Self {
        let stereo_spread = ((sample_rate.max(8000) as f32 * 0.00052).round() as usize).max(1);
        Self {
            left: SchroederChannel::new(sample_rate, 0),
            right: SchroederChannel::new(sample_rate, stereo_spread),
            feedback: 0.82,
            damping: 0.35,
        }
    }

    /// Configures room decay (`room_size` in `[0.0, 1.0]`) and high-frequency air damping (`[0.0, 1.0]`).
    #[inline]
    pub fn set_params(&mut self, room_size: f32, damping: f32) {
        self.feedback = 0.65 + room_size.clamp(0.0, 1.0) * 0.27;
        self.damping = damping.clamp(0.0, 0.9);
    }

    /// Clears all internal reverb delay lines.
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    /// Processes a mono sample through the left reverb bank and returns the wet output.
    #[inline(always)]
    pub fn process(&mut self, input: f32) -> f32 {
        self.left.process(input, self.feedback, self.damping)
    }

    /// Processes a stereo input pair and returns decorrelated wet `(left, right)` reverb samples.
    #[inline(always)]
    pub fn process_stereo(&mut self, left: f32, right: f32) -> (f32, f32) {
        // Cross-feed slightly so hard-panned dry sources bloom naturally across the stereo field.
        let in_l = left * 0.75 + right * 0.25;
        let in_r = right * 0.75 + left * 0.25;
        let wet_l = self.left.process(in_l, self.feedback, self.damping);
        let wet_r = self.right.process(in_r, self.feedback, self.damping);
        (wet_l, wet_r)
    }
}

/// Smooth, zero-NaN hyperbolic tangent soft-clip limiter keeping output strictly within `[-1.0, 1.0]`.
#[inline(always)]
pub fn soft_clip(sample: f32) -> f32 {
    if sample.is_nan() {
        0.0
    } else {
        sample.tanh()
    }
}
