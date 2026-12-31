//! # `fornax-audio`
//!
//! Lock-free real-time 3D spatial audio mixer, procedural synthesizer, RBJ biquad DSP filters,
//! and stereo Schroeder reverb for **Fornax Game Engine**.

#[cfg(feature = "device")]
pub mod device;
pub mod dsp;
pub mod mixer;
pub mod spsc;
pub mod synth;

#[cfg(feature = "device")]
pub use device::{AudioDeviceError, AudioDeviceOutput};
pub use dsp::{BiquadFilter, FilterKind, SchroederReverb, soft_clip};
pub use mixer::{
    AudioCommand, AudioEngine, AudioMixer, ClipId, Listener, MAX_CLIPS, MAX_VOICES, PlayParams,
    SpatialConfig,
};
pub use spsc::{SpscConsumer, SpscProducer, SpscRing};
pub use synth::{
    SoundClip, synth_ambient_pad, synth_impact_thud, synth_sine_tone, synth_ui_click,
    synth_wind_loop,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fornax_math::{TAU, Vec3};
    use std::thread;

    #[test]
    fn spsc_wrap_around_and_concurrency() {
        // Wrap-around check on a tiny capacity ring (4 slots).
        let (mut tx, mut rx) = SpscRing::<usize>::channel(4);
        assert_eq!(tx.capacity(), 4);

        for round in 0..50 {
            let base = round * 4;
            for i in 0..4 {
                assert!(tx.push(base + i).is_ok());
            }
            assert!(tx.push(999_999).is_err());
            for i in 0..4 {
                assert_eq!(rx.pop(), Some(base + i));
            }
            assert_eq!(rx.pop(), None);
        }

        // Cross-thread wait-free stress test across 100,000 items.
        const TOTAL: usize = 100_000;
        let (mut prod, mut cons) = SpscRing::<usize>::channel(256);

        let producer_handle = thread::spawn(move || {
            for i in 0..TOTAL {
                let mut val = i;
                while let Err(returned) = prod.push(val) {
                    val = returned;
                    core::hint::spin_loop();
                }
            }
        });

        let consumer_handle = thread::spawn(move || {
            for expected in 0..TOTAL {
                loop {
                    if let Some(got) = cons.pop() {
                        assert_eq!(got, expected);
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
        });

        producer_handle.join().expect("producer panicked");
        consumer_handle.join().expect("consumer panicked");
    }

    #[test]
    fn procedural_synths_produce_finite_non_silent_audio() {
        let sr = 48_000;
        let clips = [
            ("sine", synth_sine_tone(440.0, 0.25, sr)),
            ("thud", synth_impact_thud(120.0, 0.35, sr)),
            ("click", synth_ui_click(sr)),
            ("pad", synth_ambient_pad(220.0, 0.6, sr)),
            ("wind", synth_wind_loop(0.6, sr)),
        ];

        for (name, clip) in clips {
            assert_eq!(clip.sample_rate, sr, "{name}: wrong sample rate");
            assert!(!clip.is_empty(), "{name}: empty clip");
            assert!(
                clip.samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0001),
                "{name}: contains non-finite or clipped out-of-range sample"
            );
            assert!(
                clip.rms() > 0.01,
                "{name}: audio appears silent (rms = {})",
                clip.rms()
            );
            assert!(
                clip.peak() > 0.05,
                "{name}: peak amplitude too low (peak = {})",
                clip.peak()
            );
        }
    }

    #[test]
    fn spatial_panning_and_distance_attenuation() {
        let sr = 48_000;
        let (engine, mut mixer) = AudioEngine::new(sr);
        engine.set_reverb_mix(0.0);
        engine.set_listener(Listener::default()); // origin, looking -Z, +X right

        let tone_id = engine.register_clip(synth_sine_tone(440.0, 0.5, sr));

        // 1. Source directly to the right (+X = 5m): right channel must be markedly louder.
        engine.play_spatial(tone_id, Vec3::new(5.0, 0.0, 0.0), 1.0);
        let mut right_buf = vec![0.0_f32; 4096 * 2];
        mixer.render_interleaved_stereo(&mut right_buf);

        let (rms_l, rms_r) = stereo_rms(&right_buf);
        assert!(
            rms_r > rms_l * 4.0 && rms_r > 0.02,
            "right-side source should dominate right channel: L={rms_l}, R={rms_r}"
        );

        // 2. Compare near source (2m ahead) vs distant source (25m ahead).
        engine.stop_all();
        engine.play_spatial(tone_id, Vec3::new(0.0, 0.0, -2.0), 1.0);
        let mut near_buf = vec![0.0_f32; 4096 * 2];
        mixer.render_interleaved_stereo(&mut near_buf);
        let (near_l, near_r) = stereo_rms(&near_buf);

        engine.stop_all();
        engine.play_spatial(tone_id, Vec3::new(0.0, 0.0, -25.0), 1.0);
        let mut far_buf = vec![0.0_f32; 4096 * 2];
        mixer.render_interleaved_stereo(&mut far_buf);
        let (far_l, far_r) = stereo_rms(&far_buf);

        let near_energy = near_l + near_r;
        let far_energy = far_l + far_r;
        assert!(
            near_energy > far_energy * 4.0,
            "distant source must be attenuated: near={near_energy}, far={far_energy}"
        );
        // Center-front source should have balanced L/R levels.
        assert!(
            (near_l - near_r).abs() < 0.01,
            "front-center source should be stereo balanced: L={near_l}, R={near_r}"
        );
    }

    #[test]
    fn biquad_lowpass_attenuates_high_frequencies() {
        let sr = 48_000.0_f32;
        let cutoff = 600.0_f32;
        let n = 4800;

        let mut lp_low = BiquadFilter::low_pass(cutoff, 0.707, sr);
        let mut lp_high = BiquadFilter::low_pass(cutoff, 0.707, sr);

        let mut low_out = Vec::with_capacity(n);
        let mut high_out = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f32 / sr;
            let s_low = (TAU * 150.0 * t).sin();
            let s_high = (TAU * 6000.0 * t).sin();
            low_out.push(lp_low.process(s_low));
            high_out.push(lp_high.process(s_high));
        }

        // Measure steady-state RMS over the second half (past filter startup transient).
        let rms_low = mono_rms(&low_out[n / 2..]);
        let rms_high = mono_rms(&high_out[n / 2..]);

        assert!(
            rms_low > 0.65,
            "150 Hz passband tone should pass near unity (rms={rms_low})"
        );
        assert!(
            rms_high < 0.05,
            "6000 Hz stopband tone should be heavily attenuated (rms={rms_high})"
        );
        assert!(rms_low > rms_high * 20.0);
    }

    #[test]
    fn schroeder_reverb_produces_decaying_stereo_tail() {
        let sr = 48_000;
        let mut reverb = SchroederReverb::new(sr);
        reverb.set_params(0.8, 0.3);

        // Feed a short impulse and inspect the resulting stereo wet tail.
        let mut left_tail = Vec::with_capacity(sr as usize / 2);
        let mut right_tail = Vec::with_capacity(sr as usize / 2);

        for i in 0..(sr as usize / 2) {
            let impulse = if i < 32 { 1.0 } else { 0.0 };
            let (wl, wr) = reverb.process_stereo(impulse, impulse);
            assert!(wl.is_finite() && wr.is_finite());
            left_tail.push(wl);
            right_tail.push(wr);
        }

        let early = mono_rms(&left_tail[2000..6000]);
        let late = mono_rms(&left_tail[16000..22000]);
        assert!(early > 0.01, "reverb tail should be audible (early={early})");
        assert!(
            late < early,
            "reverb tail should decay naturally over time (early={early}, late={late})"
        );
        // Stereo decorrelation: L and R should differ slightly.
        let diff: f32 = left_tail
            .iter()
            .zip(right_tail.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1.0, "stereo reverb channels should be decorrelated");
    }

    #[test]
    fn zero_nan_soft_clipping_under_extreme_overload() {
        let sr = 48_000;
        let (engine, mut mixer) = AudioEngine::new(sr);
        engine.set_reverb_mix(0.35);
        engine.set_master_volume(50.0);

        let tone_id = engine.register_clip(synth_sine_tone(330.0, 0.25, sr));
        // Pile up 32 loud overlapping voices to massively overload the mix bus.
        for _ in 0..32 {
            engine.play_2d(tone_id, 25.0);
        }

        let mut buf = vec![0.0_f32; 2048 * 2];
        mixer.render_interleaved_stereo(&mut buf);

        for &s in &buf {
            assert!(s.is_finite(), "overloaded mixer produced non-finite sample: {s}");
            assert!(
                (-1.0..=1.0).contains(&s),
                "soft-clip limiter failed to bound sample: {s}"
            );
        }

        // Direct edge-case tests on `soft_clip`.
        assert_eq!(soft_clip(f32::NAN), 0.0);
        assert_eq!(soft_clip(f32::INFINITY), 1.0);
        assert_eq!(soft_clip(f32::NEG_INFINITY), -1.0);
        assert!((soft_clip(1000.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn doppler_and_voice_pool_stealing() {
        let sr = 48_000;
        let (engine, mut mixer) = AudioEngine::new(sr);
        engine.set_reverb_mix(0.0);

        let clip_id = engine.register_clip(synth_sine_tone(440.0, 0.4, sr));

        // Approaching source should produce higher zero-crossing frequency than receding source.
        engine.play(
            clip_id,
            PlayParams::spatial_3d(Vec3::new(0.0, 0.0, -5.0), 1.0)
                .with_velocity(Vec3::new(0.0, 0.0, 80.0)), // moving toward listener (+Z)
        );
        let mut approach_buf = vec![0.0_f32; 4096 * 2];
        mixer.render_interleaved_stereo(&mut approach_buf);

        engine.stop_all();
        engine.play(
            clip_id,
            PlayParams::spatial_3d(Vec3::new(0.0, 0.0, -5.0), 1.0)
                .with_velocity(Vec3::new(0.0, 0.0, -80.0)), // moving away from listener (-Z)
        );
        let mut recede_buf = vec![0.0_f32; 4096 * 2];
        mixer.render_interleaved_stereo(&mut recede_buf);

        let zc_approach = count_zero_crossings_left(&approach_buf);
        let zc_recede = count_zero_crossings_left(&recede_buf);
        assert!(
            zc_approach > zc_recede,
            "approaching source should pitch up vs receding: approach={zc_approach}, recede={zc_recede}"
        );

        // Voice pool caps cleanly at MAX_VOICES without panicking or allocating.
        engine.stop_all();
        for i in 0..(MAX_VOICES + 16) {
            engine.play_spatial(clip_id, Vec3::new(i as f32, 0.0, -2.0), 0.5);
        }
        let mut mix_buf = vec![0.0_f32; 512 * 2];
        mixer.render_interleaved_stereo(&mut mix_buf);
        assert_eq!(mixer.active_voice_count(), MAX_VOICES);
        assert!(mix_buf.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    #[test]
    fn biquad_highpass_and_bandpass_responses() {
        let sr = 48_000.0_f32;
        let n = 4800;

        let mut hp_low = BiquadFilter::high_pass(1500.0, 0.707, sr);
        let mut hp_high = BiquadFilter::high_pass(1500.0, 0.707, sr);
        let mut bp_center = BiquadFilter::band_pass(1000.0, 3.0, sr);
        let mut bp_off = BiquadFilter::band_pass(1000.0, 3.0, sr);

        let mut hp_l_out = Vec::with_capacity(n);
        let mut hp_h_out = Vec::with_capacity(n);
        let mut bp_c_out = Vec::with_capacity(n);
        let mut bp_o_out = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f32 / sr;
            hp_l_out.push(hp_low.process((TAU * 120.0 * t).sin()));
            hp_h_out.push(hp_high.process((TAU * 5000.0 * t).sin()));
            bp_c_out.push(bp_center.process((TAU * 1000.0 * t).sin()));
            bp_o_out.push(bp_off.process((TAU * 100.0 * t).sin()));
        }

        assert!(mono_rms(&hp_h_out[n / 2..]) > mono_rms(&hp_l_out[n / 2..]) * 20.0);
        assert!(mono_rms(&bp_c_out[n / 2..]) > mono_rms(&bp_o_out[n / 2..]) * 10.0);
    }

    fn count_zero_crossings_left(interleaved: &[f32]) -> usize {
        let frames = interleaved.len() / 2;
        let mut crossings = 0usize;
        for f in 1..frames {
            let prev = interleaved[(f - 1) * 2];
            let curr = interleaved[f * 2];
            if (prev <= 0.0 && curr > 0.0) || (prev >= 0.0 && curr < 0.0) {
                crossings += 1;
            }
        }
        crossings
    }

    fn mono_rms(samples: &[f32]) -> f32 {
        let sum: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum / samples.len().max(1) as f64).sqrt() as f32
    }

    fn stereo_rms(interleaved: &[f32]) -> (f32, f32) {
        let frames = interleaved.len() / 2;
        let mut sum_l = 0.0_f64;
        let mut sum_r = 0.0_f64;
        for f in 0..frames {
            let l = interleaved[f * 2] as f64;
            let r = interleaved[f * 2 + 1] as f64;
            sum_l += l * l;
            sum_r += r * r;
        }
        let inv = 1.0 / frames.max(1) as f64;
        ((sum_l * inv).sqrt() as f32, (sum_r * inv).sqrt() as f32)
    }
}
