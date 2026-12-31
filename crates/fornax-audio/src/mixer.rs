use std::sync::Arc;

use fornax_math::{PI, Vec3};
use parking_lot::{Mutex, RwLock};

use crate::dsp::{BiquadFilter, FilterKind, SchroederReverb, soft_clip};
use crate::spsc::{SpscConsumer, SpscProducer, SpscRing};
use crate::synth::SoundClip;

/// Maximum number of clips addressable in the mixer's pre-allocated O(1) clip table.
pub const MAX_CLIPS: usize = 4096;
/// Maximum simultaneous voices mixed in real time without heap allocation.
pub const MAX_VOICES: usize = 64;
/// Power-of-two per-voice inline delay line capacity for Interaural Time Difference (ITD).
const MAX_ITD_SAMPLES: usize = 64;
/// Stack-allocated mixing sub-block size (stereo frames) keeping hot buffers in L1 cache.
const MIX_CHUNK_FRAMES: usize = 256;
/// Speed of sound in dry air at 20 °C (meters per second).
const SPEED_OF_SOUND: f32 = 343.0;
/// Maximum realistic human Interaural Time Difference (~0.65 ms).
const MAX_ITD_SECONDS: f32 = 0.000_65;
/// Default lock-free command queue capacity.
const DEFAULT_COMMAND_CAPACITY: usize = 4096;

/// Opaque identifier for a sound clip registered with [`AudioEngine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ClipId(pub u32);

/// 3D audio listener pose and velocity (right-handed: `+X` right, `+Y` up, `-Z` forward).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Listener {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub velocity: Vec3,
}

impl Default for Listener {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            forward: Vec3::FORWARD,
            up: Vec3::UP,
            velocity: Vec3::ZERO,
        }
    }
}

/// Spatial attenuation and acoustic cues configuration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SpatialConfig {
    /// Distance at which gain is `1.0` before inverse-distance rolloff begins (meters).
    pub reference_distance: f32,
    /// Distance rolloff factor (`1.0` = physically realistic inverse distance).
    pub rolloff_factor: f32,
    /// Maximum audible distance (meters) beyond which voices smoothly fade to silence.
    pub max_distance: f32,
    /// Doppler intensity scalar (`1.0` = physical Doppler, `0.0` = disabled).
    pub doppler_factor: f32,
    /// Speed of sound in meters per second.
    pub speed_of_sound: f32,
}

impl Default for SpatialConfig {
    fn default() -> Self {
        Self {
            reference_distance: 1.0,
            rolloff_factor: 1.0,
            max_distance: 150.0,
            doppler_factor: 1.0,
            speed_of_sound: SPEED_OF_SOUND,
        }
    }
}

/// Playback parameters for [`AudioEngine::play`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlayParams {
    pub position: Vec3,
    pub velocity: Vec3,
    pub volume: f32,
    pub pitch: f32,
    pub looping: bool,
    pub spatial: bool,
}

impl Default for PlayParams {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            volume: 1.0,
            pitch: 1.0,
            looping: false,
            spatial: false,
        }
    }
}

impl PlayParams {
    /// Convenience constructor for non-spatial 2D playback (UI, music, ambient beds).
    #[inline]
    pub fn sound_2d(volume: f32) -> Self {
        Self {
            volume,
            spatial: false,
            ..Self::default()
        }
    }

    /// Convenience constructor for 3D spatialized world playback at `position`.
    #[inline]
    pub fn spatial_3d(position: Vec3, volume: f32) -> Self {
        Self {
            position,
            volume,
            spatial: true,
            ..Self::default()
        }
    }

    #[inline]
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    #[inline]
    pub fn with_pitch(mut self, pitch: f32) -> Self {
        self.pitch = pitch;
        self
    }

    #[inline]
    pub fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }
}

/// Lock-free commands sent from the game thread ([`AudioEngine`]) to the audio render thread ([`AudioMixer`]).
#[derive(Clone, Debug)]
pub enum AudioCommand {
    /// Registers a clip inside the mixer's pre-allocated clip table.
    RegisterClip {
        clip_id: ClipId,
        clip: Arc<SoundClip>,
    },
    /// Triggers a new voice playing `clip_id`.
    Play {
        clip_id: ClipId,
        position: Vec3,
        velocity: Vec3,
        volume: f32,
        pitch: f32,
        looping: bool,
        spatial: bool,
    },
    /// Updates the 3D listener transform and velocity.
    SetListener(Listener),
    /// Updates the master output volume multiplier.
    SetMasterVolume(f32),
    /// Immediately stops all currently active voices and clears reverb tails.
    StopAll,
    /// Sets the wet reverb send mix in `[0.0, 1.0]`.
    SetReverbMix(f32),
}

/// Game-thread audio front-end owning the registered [`SoundClip`] bank and the lock-free
/// command producer feeding [`AudioMixer`].
///
/// Safe to share across game systems (`Send + Sync`); the real-time audio thread never locks.
pub struct AudioEngine {
    sample_rate: u32,
    producer: Mutex<SpscProducer<AudioCommand>>,
    clips: RwLock<Vec<Arc<SoundClip>>>,
}

impl AudioEngine {
    /// Creates a connected `(AudioEngine, AudioMixer)` pair running at `sample_rate` Hz.
    pub fn new(sample_rate: u32) -> (Self, AudioMixer) {
        Self::with_command_capacity(sample_rate, DEFAULT_COMMAND_CAPACITY)
    }

    /// Creates a connected `(AudioEngine, AudioMixer)` pair with a custom command ring capacity.
    pub fn with_command_capacity(sample_rate: u32, command_capacity: usize) -> (Self, AudioMixer) {
        let sr = sample_rate.max(8000);
        let (producer, consumer) = SpscRing::channel(command_capacity);
        let engine = Self {
            sample_rate: sr,
            producer: Mutex::new(producer),
            clips: RwLock::new(Vec::new()),
        };
        let mixer = AudioMixer::new(sr, consumer);
        (engine, mixer)
    }

    /// Returns the target mixer sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Registers a [`SoundClip`] in the bank and forwards a handle to the audio mixer.
    pub fn register_clip(&self, clip: SoundClip) -> ClipId {
        let arc = Arc::new(clip);
        let id = {
            let mut bank = self.clips.write();
            let idx = bank.len() as u32;
            bank.push(Arc::clone(&arc));
            ClipId(idx)
        };
        let _ = self.send_command(AudioCommand::RegisterClip {
            clip_id: id,
            clip: arc,
        });
        id
    }

    /// Retrieves a registered clip from the game-thread clip bank.
    pub fn get_clip(&self, id: ClipId) -> Option<Arc<SoundClip>> {
        self.clips.read().get(id.0 as usize).cloned()
    }

    /// Returns the number of registered sound clips.
    pub fn clip_count(&self) -> usize {
        self.clips.read().len()
    }

    /// Enqueues a raw [`AudioCommand`] into the lock-free ring buffer.
    ///
    /// Returns `false` if the ring buffer is full and the command was dropped.
    #[inline]
    pub fn send_command(&self, command: AudioCommand) -> bool {
        self.producer.lock().push(command).is_ok()
    }

    /// Triggers playback of `clip_id` using [`PlayParams`].
    #[inline]
    pub fn play(&self, clip_id: ClipId, params: PlayParams) -> bool {
        self.send_command(AudioCommand::Play {
            clip_id,
            position: params.position,
            velocity: params.velocity,
            volume: params.volume,
            pitch: params.pitch,
            looping: params.looping,
            spatial: params.spatial,
        })
    }

    /// Convenience method to play a non-spatialized 2D sound at `volume`.
    #[inline]
    pub fn play_2d(&self, clip_id: ClipId, volume: f32) -> bool {
        self.play(clip_id, PlayParams::sound_2d(volume))
    }

    /// Convenience method to play a 3D spatialized sound at `position` and `volume`.
    #[inline]
    pub fn play_spatial(&self, clip_id: ClipId, position: Vec3, volume: f32) -> bool {
        self.play(clip_id, PlayParams::spatial_3d(position, volume))
    }

    /// Updates the 3D listener pose and velocity.
    #[inline]
    pub fn set_listener(&self, listener: Listener) -> bool {
        self.send_command(AudioCommand::SetListener(listener))
    }

    /// Sets the master output volume multiplier (`>= 0.0`).
    #[inline]
    pub fn set_master_volume(&self, volume: f32) -> bool {
        self.send_command(AudioCommand::SetMasterVolume(volume.max(0.0)))
    }

    /// Sets the Schroeder reverb wet mix in `[0.0, 1.0]`.
    #[inline]
    pub fn set_reverb_mix(&self, mix: f32) -> bool {
        self.send_command(AudioCommand::SetReverbMix(mix.clamp(0.0, 1.0)))
    }

    /// Stops all active voices.
    #[inline]
    pub fn stop_all(&self) -> bool {
        self.send_command(AudioCommand::StopAll)
    }
}

/// Pre-allocated per-voice synthesis and 3D spatialization state (zero heap allocations on render).
struct Voice {
    active: bool,
    clip_id: ClipId,
    playhead: f64,
    position: Vec3,
    velocity: Vec3,
    volume: f32,
    pitch: f32,
    looping: bool,
    spatial: bool,
    age: u64,
    gains_initialized: bool,
    gain_l: f32,
    gain_r: f32,
    air_filter: BiquadFilter,
    itd_buf: [f32; MAX_ITD_SAMPLES],
    itd_write: usize,
}

impl Voice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            clip_id: ClipId(0),
            playhead: 0.0,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            volume: 0.0,
            pitch: 1.0,
            looping: false,
            spatial: false,
            age: 0,
            gains_initialized: false,
            gain_l: 0.0,
            gain_r: 0.0,
            air_filter: BiquadFilter::low_pass(18_000.0, 0.707, sample_rate),
            itd_buf: [0.0; MAX_ITD_SAMPLES],
            itd_write: 0,
        }
    }

    fn reset_dsp(&mut self, sample_rate: f32) {
        self.gains_initialized = false;
        self.gain_l = 0.0;
        self.gain_r = 0.0;
        self.air_filter
            .set_params(FilterKind::LowPass, (sample_rate * 0.45).min(18_000.0), 0.707, sample_rate);
        self.air_filter.reset();
        self.itd_buf.fill(0.0);
        self.itd_write = 0;
    }
}

/// Real-time audio thread mixer consuming lock-free commands from [`AudioEngine`].
///
/// Features 3D inverse-distance rolloff, equal-power stereo panning with subtle ITD, Doppler
/// pitch shifting, distance-based low-pass air absorption, stereo Schroeder reverb, and
/// zero-NaN `tanh` soft clipping — performing **zero heap allocations** during mixing.
pub struct AudioMixer {
    sample_rate: u32,
    consumer: SpscConsumer<AudioCommand>,
    clips: Box<[Option<Arc<SoundClip>>]>,
    voices: Vec<Voice>,
    listener: Listener,
    spatial_config: SpatialConfig,
    master_volume: f32,
    reverb_mix: f32,
    reverb: SchroederReverb,
    voice_clock: u64,
}

impl AudioMixer {
    /// Constructs a new real-time mixer paired with `consumer`.
    pub fn new(sample_rate: u32, consumer: SpscConsumer<AudioCommand>) -> Self {
        let sr = sample_rate.max(8000);
        let mut clips = Vec::with_capacity(MAX_CLIPS);
        clips.resize_with(MAX_CLIPS, || None);

        let mut voices = Vec::with_capacity(MAX_VOICES);
        for _ in 0..MAX_VOICES {
            voices.push(Voice::new(sr as f32));
        }

        Self {
            sample_rate: sr,
            consumer,
            clips: clips.into_boxed_slice(),
            voices,
            listener: Listener::default(),
            spatial_config: SpatialConfig::default(),
            master_volume: 1.0,
            reverb_mix: 0.12,
            reverb: SchroederReverb::new(sr),
            voice_clock: 0,
        }
    }

    /// Returns the mixer output sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the current number of active voices.
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }

    /// Returns the current master volume multiplier.
    #[inline]
    pub fn master_volume(&self) -> f32 {
        self.master_volume
    }

    /// Returns the current reverb wet mix.
    #[inline]
    pub fn reverb_mix(&self) -> f32 {
        self.reverb_mix
    }

    /// Returns the current 3D listener state.
    #[inline]
    pub fn listener(&self) -> Listener {
        self.listener
    }

    /// Overrides spatial attenuation and Doppler parameters.
    #[inline]
    pub fn set_spatial_config(&mut self, config: SpatialConfig) {
        self.spatial_config = config;
    }

    /// Directly registers a clip into the mixer table (useful for offline rendering/tests).
    pub fn register_clip(&mut self, clip_id: ClipId, clip: Arc<SoundClip>) {
        let idx = clip_id.0 as usize;
        if idx < self.clips.len() {
            self.clips[idx] = Some(clip);
        }
    }

    /// Drains all pending commands from the lock-free SPSC ring buffer.
    pub fn process_commands(&mut self) {
        while let Some(cmd) = self.consumer.pop() {
            match cmd {
                AudioCommand::RegisterClip { clip_id, clip } => {
                    self.register_clip(clip_id, clip);
                }
                AudioCommand::Play {
                    clip_id,
                    position,
                    velocity,
                    volume,
                    pitch,
                    looping,
                    spatial,
                } => {
                    self.spawn_voice(
                        clip_id,
                        PlayParams {
                            position,
                            velocity,
                            volume,
                            pitch,
                            looping,
                            spatial,
                        },
                    );
                }
                AudioCommand::SetListener(listener) => {
                    self.listener = listener;
                }
                AudioCommand::SetMasterVolume(vol) => {
                    self.master_volume = if vol.is_finite() { vol.max(0.0) } else { 0.0 };
                }
                AudioCommand::StopAll => {
                    for v in &mut self.voices {
                        v.active = false;
                    }
                    self.reverb.reset();
                }
                AudioCommand::SetReverbMix(mix) => {
                    self.reverb_mix = if mix.is_finite() {
                        mix.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        }
    }

    fn spawn_voice(&mut self, clip_id: ClipId, params: PlayParams) {
        let idx = clip_id.0 as usize;
        let has_clip = self
            .clips
            .get(idx)
            .and_then(|c| c.as_ref())
            .is_some_and(|c| !c.is_empty());
        if !has_clip {
            return;
        }

        // Prefer a free slot; otherwise steal the quietest / oldest non-looping voice.
        let slot_idx = if let Some(free) = self.voices.iter().position(|v| !v.active) {
            free
        } else {
            let mut best = 0usize;
            let mut best_score = f32::INFINITY;
            for (i, v) in self.voices.iter().enumerate() {
                let loop_penalty = if v.looping { 10.0 } else { 0.0 };
                let audible = (v.gain_l + v.gain_r) * 0.5 + loop_penalty;
                if audible < best_score {
                    best_score = audible;
                    best = i;
                }
            }
            best
        };

        self.voice_clock = self.voice_clock.wrapping_add(1);
        let sr = self.sample_rate as f32;
        let voice = &mut self.voices[slot_idx];
        voice.active = true;
        voice.clip_id = clip_id;
        voice.playhead = 0.0;
        voice.position = params.position;
        voice.velocity = params.velocity;
        voice.volume = if params.volume.is_finite() {
            params.volume.max(0.0)
        } else {
            0.0
        };
        voice.pitch = if params.pitch.is_finite() {
            params.pitch.clamp(0.05, 8.0)
        } else {
            1.0
        };
        voice.looping = params.looping;
        voice.spatial = params.spatial;
        voice.age = self.voice_clock;
        voice.reset_dsp(sr);
    }

    /// Alias for [`AudioMixer::render_interleaved_stereo`].
    #[inline]
    pub fn render_stereo(&mut self, out: &mut [f32]) {
        self.render_interleaved_stereo(out);
    }

    /// Renders interleaved stereo PCM samples (`[L0, R0, L1, R1, ...]`) into `out`.
    ///
    /// Performs **zero heap allocations** and acquires **zero locks**.
    pub fn render_interleaved_stereo(&mut self, out: &mut [f32]) {
        self.process_commands();

        let total_frames = out.len() / 2;
        if out.len() % 2 == 1 {
            out[out.len() - 1] = 0.0;
        }
        if total_frames == 0 {
            return;
        }

        // Compute orthonormal listener basis once per render call.
        let forward = {
            let f = self.listener.forward.normalize_or_zero();
            if f.length_squared() > 0.5 {
                f
            } else {
                Vec3::FORWARD
            }
        };
        let up = {
            let u = self.listener.up.normalize_or_zero();
            if u.length_squared() > 0.5 {
                u
            } else {
                Vec3::UP
            }
        };
        let right = {
            let r = forward.cross(up).normalize_or_zero();
            if r.length_squared() > 0.5 {
                r
            } else {
                Vec3::RIGHT
            }
        };

        let sr_f32 = self.sample_rate as f32;
        let sr_f64 = self.sample_rate as f64;
        let max_itd_samples = (MAX_ITD_SECONDS * sr_f32).min((MAX_ITD_SAMPLES - 2) as f32);
        let max_cutoff = (sr_f32 * 0.45).min(18_000.0);

        let mut dry = [0.0_f32; MIX_CHUNK_FRAMES * 2];
        let mut rev_send = [0.0_f32; MIX_CHUNK_FRAMES * 2];

        let mut frame_offset = 0usize;
        while frame_offset < total_frames {
            let chunk_frames = (total_frames - frame_offset).min(MIX_CHUNK_FRAMES);
            let chunk_samples = chunk_frames * 2;
            dry[..chunk_samples].fill(0.0);
            rev_send[..chunk_samples].fill(0.0);

            for voice in &mut self.voices {
                if !voice.active {
                    continue;
                }
                let Some(clip) = self
                    .clips
                    .get(voice.clip_id.0 as usize)
                    .and_then(|c| c.as_ref())
                else {
                    voice.active = false;
                    continue;
                };
                if clip.samples.is_empty() {
                    voice.active = false;
                    continue;
                }

                // Compute per-chunk spatial acoustics.
                let (target_gain_l, target_gain_r, doppler, pan, itd_delay, send_scale) =
                    if voice.spatial {
                        let to_source = voice.position - self.listener.position;
                        let dist = to_source.length();
                        let cfg = self.spatial_config;
                        let ref_d = cfg.reference_distance.max(0.01);
                        let max_d = cfg.max_distance.max(ref_d + 1.0);
                        let rolloff = cfg.rolloff_factor.max(0.0);

                        let base_atten =
                            ref_d / (ref_d + rolloff * (dist - ref_d).max(0.0));
                        // Smooth fade-out over the final 15% of max_distance.
                        let fade_start = max_d * 0.85;
                        let dist_fade = if dist >= max_d {
                            0.0
                        } else if dist > fade_start {
                            1.0 - (dist - fade_start) / (max_d - fade_start)
                        } else {
                            1.0
                        };
                        let atten = base_atten * dist_fade;

                        let dir = if dist > 1e-4 {
                            to_source * (1.0 / dist)
                        } else {
                            Vec3::ZERO
                        };
                        let pan = if dist > 1e-4 {
                            dir.dot(right).clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };

                        // Equal-power stereo panning law.
                        let angle = (pan + 1.0) * 0.25 * PI;
                        let pan_l = angle.cos();
                        let pan_r = angle.sin();

                        // Physical Doppler shift along the listener-to-source axis.
                        let c = cfg.speed_of_sound.max(50.0);
                        let df = cfg.doppler_factor.max(0.0);
                        let v_listener = self.listener.velocity.dot(dir);
                        let v_source = voice.velocity.dot(dir);
                        let num = (c + df * v_listener).max(1.0);
                        let den = (c + df * v_source).max(1.0);
                        let doppler = (num / den).clamp(0.5, 2.0);

                        // Distance-dependent high-frequency air absorption low-pass.
                        let cutoff =
                            (18_000.0 * (-dist * 0.035).exp()).clamp(600.0, max_cutoff);
                        if (cutoff - voice.air_filter.cutoff_hz()).abs() > cutoff * 0.02 {
                            voice
                                .air_filter
                                .set_params(FilterKind::LowPass, cutoff, 0.707, sr_f32);
                        }

                        // Subtle interaural time difference for off-center sources.
                        let itd = pan.abs() * max_itd_samples;
                        // Distant sources excite proportionally slightly more diffuse reverb.
                        let reverb_send = (0.35 + (dist / (dist + 12.0)) * 0.65).clamp(0.0, 1.0);

                        (
                            voice.volume * atten * pan_l,
                            voice.volume * atten * pan_r,
                            doppler,
                            pan,
                            itd,
                            reverb_send,
                        )
                    } else {
                        (voice.volume, voice.volume, 1.0, 0.0, 0.0, 0.15)
                    };

                if !voice.gains_initialized {
                    voice.gain_l = target_gain_l;
                    voice.gain_r = target_gain_r;
                    voice.gains_initialized = true;
                }

                let inv_chunk = 1.0 / chunk_frames as f32;
                let step_gain_l = (target_gain_l - voice.gain_l) * inv_chunk;
                let step_gain_r = (target_gain_r - voice.gain_r) * inv_chunk;
                let step =
                    (clip.sample_rate as f64 / sr_f64) * (voice.pitch as f64) * (doppler as f64);
                let clip_len_f64 = clip.samples.len() as f64;

                let mut g_l = voice.gain_l;
                let mut g_r = voice.gain_r;

                for f in 0..chunk_frames {
                    if !voice.looping && voice.playhead >= clip_len_f64 {
                        voice.active = false;
                        break;
                    }

                    let mut s = clip.sample_linear(voice.playhead, voice.looping);
                    voice.playhead += step;
                    if voice.looping && voice.playhead >= clip_len_f64 {
                        voice.playhead %= clip_len_f64;
                    }

                    let (ear_l, ear_r) = if voice.spatial {
                        s = voice.air_filter.process(s);

                        let w_idx = voice.itd_write;
                        voice.itd_buf[w_idx] = s;
                        voice.itd_write = (w_idx + 1) & (MAX_ITD_SAMPLES - 1);

                        let delayed = if itd_delay > 0.001 {
                            let d_int = itd_delay as usize;
                            let frac = itd_delay - d_int as f32;
                            let i0 = w_idx.wrapping_sub(d_int) & (MAX_ITD_SAMPLES - 1);
                            let i1 = w_idx.wrapping_sub(d_int + 1) & (MAX_ITD_SAMPLES - 1);
                            let d0 = voice.itd_buf[i0];
                            let d1 = voice.itd_buf[i1];
                            d0 + (d1 - d0) * frac
                        } else {
                            s
                        };

                        if pan >= 0.0 {
                            (delayed, s)
                        } else {
                            (s, delayed)
                        }
                    } else {
                        (s, s)
                    };

                    g_l += step_gain_l;
                    g_r += step_gain_r;

                    let vl = ear_l * g_l;
                    let vr = ear_r * g_r;
                    let idx = f * 2;
                    dry[idx] += vl;
                    dry[idx + 1] += vr;
                    rev_send[idx] += vl * send_scale;
                    rev_send[idx + 1] += vr * send_scale;
                }

                voice.gain_l = target_gain_l;
                voice.gain_r = target_gain_r;
            }

            // Master bus: stereo Schroeder reverb + master volume + zero-NaN tanh soft limiter.
            let out_slice = &mut out[(frame_offset * 2)..((frame_offset + chunk_frames) * 2)];
            let wet_mix = self.reverb_mix;
            let dry_mix = 1.0 - wet_mix * 0.35;
            let master = self.master_volume;

            if wet_mix > 1e-5 {
                for f in 0..chunk_frames {
                    let idx = f * 2;
                    let (wet_l, wet_r) = self.reverb.process_stereo(rev_send[idx], rev_send[idx + 1]);
                    let mix_l = (dry[idx] * dry_mix + wet_l * wet_mix) * master;
                    let mix_r = (dry[idx + 1] * dry_mix + wet_r * wet_mix) * master;
                    out_slice[idx] = soft_clip(mix_l);
                    out_slice[idx + 1] = soft_clip(mix_r);
                }
            } else {
                for f in 0..chunk_frames {
                    let idx = f * 2;
                    out_slice[idx] = soft_clip(dry[idx] * master);
                    out_slice[idx + 1] = soft_clip(dry[idx + 1] * master);
                }
            }

            frame_offset += chunk_frames;
        }
    }
}
