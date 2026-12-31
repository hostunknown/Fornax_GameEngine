use fornax_core::Pcg64;
use fornax_math::{PI, TAU};

use crate::dsp::{BiquadFilter, FilterKind, soft_clip};

/// Mono floating-point PCM audio buffer.
#[derive(Clone, Debug)]
pub struct SoundClip {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl SoundClip {
    /// Creates a new `SoundClip` from mono PCM samples at `sample_rate` Hz.
    pub fn new(sample_rate: u32, samples: Vec<f32>) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            samples,
        }
    }

    /// Returns the clip duration in seconds.
    #[inline]
    pub fn duration(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate.max(1) as f32
    }

    /// Returns the number of PCM samples.
    #[inline]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` if the clip contains no samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns the peak absolute amplitude in the buffer.
    pub fn peak(&self) -> f32 {
        self.samples
            .iter()
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()))
    }

    /// Returns the Root-Mean-Square (RMS) energy of the buffer.
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self.samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / self.samples.len() as f64).sqrt() as f32
    }

    /// Samples the clip at fractional index `pos` using linear interpolation.
    #[inline(always)]
    pub fn sample_linear(&self, pos: f64, looping: bool) -> f32 {
        let len = self.samples.len();
        if len == 0 {
            return 0.0;
        }
        if len == 1 {
            return self.samples[0];
        }
        let idx0 = pos.floor() as isize;
        let frac = (pos - idx0 as f64) as f32;
        if looping {
            let i0 = idx0.rem_euclid(len as isize) as usize;
            let i1 = (i0 + 1) % len;
            let s0 = self.samples[i0];
            let s1 = self.samples[i1];
            s0 + (s1 - s0) * frac
        } else {
            if idx0 < 0 || (idx0 as usize) >= len {
                return 0.0;
            }
            let i0 = idx0 as usize;
            let s0 = self.samples[i0];
            let s1 = if i0 + 1 < len { self.samples[i0 + 1] } else { 0.0 };
            s0 + (s1 - s0) * frac
        }
    }
}

/// Applies a short raised-cosine fade-in/fade-out envelope to avoid start/end click artifacts.
fn apply_edge_fades(samples: &mut [f32], fade_samples: usize) {
    let n = samples.len();
    if n < 2 || fade_samples == 0 {
        return;
    }
    let fade = fade_samples.min(n / 2);
    for i in 0..fade {
        let t = i as f32 / fade as f32;
        let gain = 0.5 - 0.5 * (PI * t).cos();
        samples[i] *= gain;
        samples[n - 1 - i] *= gain;
    }
}

/// Normalizes a buffer to `target_peak` if its peak exceeds `1e-6`.
fn normalize_peak(samples: &mut [f32], target_peak: f32) {
    let peak = samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if peak > 1e-6 {
        let scale = target_peak / peak;
        for s in samples.iter_mut() {
            *s *= scale;
        }
    }
}

/// Generates a clean anti-clicked sine wave tone at `freq` Hz.
pub fn synth_sine_tone(freq: f32, duration: f32, sample_rate: u32) -> SoundClip {
    let sr = sample_rate.max(8000);
    let count = ((duration.max(0.001) * sr as f32).round() as usize).max(1);
    let freq_clamped = freq.clamp(1.0, sr as f32 * 0.49);
    let mut samples = Vec::with_capacity(count);
    let inv_sr = 1.0 / sr as f32;

    for i in 0..count {
        let t = i as f32 * inv_sr;
        samples.push((TAU * freq_clamped * t).sin() * 0.8);
    }

    let fade = ((sr as f32 * 0.005) as usize).min(count / 4);
    apply_edge_fades(&mut samples, fade);
    SoundClip::new(sr, samples)
}

/// Generates a punchy physics collision thud combining an exponential pitch drop,
/// sub-harmonic weight, and a low-pass filtered transient noise burst.
pub fn synth_impact_thud(base_freq: f32, duration: f32, sample_rate: u32) -> SoundClip {
    let sr = sample_rate.max(8000);
    let dur = duration.max(0.02);
    let count = ((dur * sr as f32).round() as usize).max(1);
    let base = base_freq.clamp(25.0, 2000.0);
    let inv_sr = 1.0 / sr as f32;

    let mut rng = Pcg64::new(0xF024_A010_0001);
    let mut noise_lp = BiquadFilter::low_pass((base * 6.5).min(sr as f32 * 0.42), 0.85, sr as f32);
    let mut samples = Vec::with_capacity(count);

    let mut phase = 0.0_f32;
    let mut sub_phase = 0.0_f32;
    let decay_rate = 6.5 / dur;

    for i in 0..count {
        let t = i as f32 * inv_sr;

        // Exponential downward pitch sweep mimicking a struck rigid body.
        let inst_freq = base * (0.55 + 1.85 * (-t * 28.0).exp());
        phase += TAU * inst_freq * inv_sr;
        sub_phase += TAU * (inst_freq * 0.5) * inv_sr;
        if phase > TAU {
            phase -= TAU;
        }
        if sub_phase > TAU {
            sub_phase -= TAU;
        }

        let body_env = (1.0 - (-t * 550.0).exp()) * (-t * decay_rate).exp();
        let body = (phase.sin() * 0.72 + sub_phase.sin() * 0.28) * body_env;

        // Filtered impact transient crack.
        let white = rng.range_f32(-1.0, 1.0);
        let noise_env = (-t * (42.0 / dur.clamp(0.05, 0.5) * 0.15).max(30.0)).exp();
        let crack = noise_lp.process(white) * noise_env * 0.55;

        samples.push(soft_clip((body + crack) * 1.25));
    }

    let tail_fade = ((sr as f32 * 0.008) as usize).min(count / 4);
    if tail_fade > 0 {
        for i in 0..tail_fade {
            let gain = i as f32 / tail_fade as f32;
            samples[count - 1 - i] *= gain;
        }
    }
    normalize_peak(&mut samples, 0.9);
    SoundClip::new(sr, samples)
}

/// Generates a crisp, click-free mechanical/glass UI click impulse (~28 ms).
pub fn synth_ui_click(sample_rate: u32) -> SoundClip {
    let sr = sample_rate.max(8000);
    let dur = 0.028_f32;
    let count = ((dur * sr as f32).round() as usize).max(16);
    let inv_sr = 1.0 / sr as f32;

    let mut rng = Pcg64::new(0x0001_C11C_0042);
    let mut bp = BiquadFilter::band_pass(2800.0, 2.2, sr as f32);
    let mut samples = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 * inv_sr;
        let attack = (1.0 - (-t * 2400.0).exp()).clamp(0.0, 1.0);
        let tone_env = attack * (-t * 210.0).exp();
        let tone = (TAU * 1750.0 * t).sin() * 0.65 + (TAU * 3320.0 * t).sin() * 0.35;

        let tick_env = attack * (-t * 520.0).exp();
        let tick = bp.process(rng.range_f32(-1.0, 1.0)) * tick_env * 0.6;

        samples.push(soft_clip((tone * tone_env + tick) * 1.1));
    }

    let fade = ((sr as f32 * 0.002) as usize).min(count / 4);
    apply_edge_fades(&mut samples, fade);
    normalize_peak(&mut samples, 0.75);
    SoundClip::new(sr, samples)
}

/// Generates a lush detuned warm harmonic chord pad (root, third, fifth, octave, ninth).
pub fn synth_ambient_pad(root_freq: f32, duration: f32, sample_rate: u32) -> SoundClip {
    let sr = sample_rate.max(8000);
    let dur = duration.max(0.05);
    let count = ((dur * sr as f32).round() as usize).max(1);
    let root = root_freq.clamp(30.0, 2000.0);
    let inv_sr = 1.0 / sr as f32;

    // Harmonic intervals paired with subtle +/- detune ratios and relative amplitudes.
    let voices: [(f32, f32); 10] = [
        (1.0 * 0.996, 0.22),
        (1.0 * 1.004, 0.22),
        (1.25 * 0.997, 0.13),
        (1.25 * 1.003, 0.13),
        (1.5 * 0.995, 0.18),
        (1.5 * 1.005, 0.18),
        (2.0 * 0.998, 0.10),
        (2.0 * 1.002, 0.10),
        (2.25 * 0.999, 0.07),
        (0.5, 0.16),
    ];

    let mut phases = [0.0_f32; 10];
    // Deterministic spread of initial phases prevents an overly sharp initial spike.
    for (idx, p) in phases.iter_mut().enumerate() {
        *p = (idx as f32 * 0.618_034) * TAU;
    }

    let mut lp = BiquadFilter::low_pass((root * 4.5).clamp(400.0, sr as f32 * 0.4), 0.75, sr as f32);
    let mut samples = Vec::with_capacity(count);

    for i in 0..count {
        let t = i as f32 * inv_sr;
        // Slow harmonic filter movement (periodic over duration).
        if i % 64 == 0 {
            let lfo = 0.5 + 0.5 * (TAU * (t / dur)).sin();
            let cutoff = (root * (3.0 + 3.5 * lfo)).clamp(300.0, sr as f32 * 0.4);
            lp.set_params(FilterKind::LowPass, cutoff, 0.75, sr as f32);
        }

        let mut acc = 0.0_f32;
        for (v_idx, &(ratio, amp)) in voices.iter().enumerate() {
            let freq = root * ratio;
            phases[v_idx] += TAU * freq * inv_sr;
            if phases[v_idx] > TAU {
                phases[v_idx] -= TAU;
            }
            // Soft warm triangle-ish overtone saturation.
            let s = phases[v_idx].sin() + 0.2 * (2.0 * phases[v_idx]).sin();
            acc += s * amp;
        }

        samples.push(lp.process(acc));
    }

    let max_fade = count / 3;
    let fade = ((count as f32 * 0.12) as usize).min(max_fade);
    apply_edge_fades(&mut samples, fade);
    normalize_peak(&mut samples, 0.68);
    SoundClip::new(sr, samples)
}

/// Generates a seamless loopable wind soundscape using bandpass-filtered pink/brown noise
/// with periodic slow LFO resonance sweeps and an equal-power loop crossfade.
pub fn synth_wind_loop(duration: f32, sample_rate: u32) -> SoundClip {
    let sr = sample_rate.max(8000);
    let dur = duration.max(0.1);
    let count = ((dur * sr as f32).round() as usize).max(64);
    let xfade = ((count as f32 * 0.12) as usize).clamp(16, count / 2);
    let total = count + xfade;
    let inv_sr = 1.0 / sr as f32;

    let mut rng = Pcg64::new(0x571D_1009_BEEF);
    // Paul Kellet's pink noise filter state + leaky brown integrator.
    let mut b0 = 0.0_f32;
    let mut b1 = 0.0_f32;
    let mut b2 = 0.0_f32;
    let mut b3 = 0.0_f32;
    let mut b4 = 0.0_f32;
    let mut b5 = 0.0_f32;
    let mut b6 = 0.0_f32;
    let mut brown = 0.0_f32;

    let mut bp_low = BiquadFilter::band_pass(420.0, 1.8, sr as f32);
    let mut bp_high = BiquadFilter::band_pass(1150.0, 2.4, sr as f32);

    let mut raw = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f32 * inv_sr;

        // Periodically modulate wind howl resonances with integer-cycle LFOs over `dur`.
        if i % 64 == 0 {
            let phase1 = TAU * (t / dur);
            let phase2 = TAU * (2.0 * t / dur) + 1.1;
            let f_low = 320.0 + 240.0 * (0.5 + 0.5 * phase1.sin());
            let f_high = 850.0 + 520.0 * (0.5 + 0.5 * phase2.sin());
            bp_low.set_params(FilterKind::BandPass, f_low, 1.9, sr as f32);
            bp_high.set_params(FilterKind::BandPass, f_high, 2.6, sr as f32);
        }

        let white = rng.range_f32(-1.0, 1.0);
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.153_852;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        let pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
        b6 = white * 0.115926;

        brown = (brown * 0.985 + white * 0.045).clamp(-1.0, 1.0);
        let colored = pink * 0.65 + brown * 0.35;

        let gust = 0.65 + 0.35 * (TAU * (t / dur)).sin();
        let out = (bp_low.process(colored) * 0.75 + bp_high.process(colored) * 0.35) * gust;
        raw.push(out);
    }

    // Equal-power crossfade the extra tail back into the opening samples for a click-free loop.
    let mut samples = raw[..count].to_vec();
    for i in 0..xfade {
        let u = i as f32 / xfade as f32;
        let fade_in = (u * PI * 0.5).sin();
        let fade_out = (u * PI * 0.5).cos();
        samples[i] = samples[i] * fade_in + raw[count + i] * fade_out;
    }

    normalize_peak(&mut samples, 0.55);
    SoundClip::new(sr, samples)
}
