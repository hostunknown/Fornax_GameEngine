//! Optional live audio hardware output stream backed by `cpal` (`feature = "device"`).

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};

use crate::mixer::{AudioEngine, AudioMixer};

/// Errors that can occur when opening a hardware audio output stream.
#[derive(Debug)]
pub enum AudioDeviceError {
    NoOutputDevice,
    UnsupportedSampleFormat(SampleFormat),
    Backend(String),
}

impl core::fmt::Display for AudioDeviceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoOutputDevice => write!(f, "no default audio output device available"),
            Self::UnsupportedSampleFormat(fmt) => {
                write!(f, "unsupported audio output sample format: {fmt:?}")
            }
            Self::Backend(msg) => write!(f, "audio backend error: {msg}"),
        }
    }
}

impl std::error::Error for AudioDeviceError {}

/// Live hardware audio output stream keeping the real-time callback running while alive.
pub struct AudioDeviceOutput {
    _stream: Stream,
    sample_rate: u32,
    channels: u16,
}

impl AudioDeviceOutput {
    /// Opens the system default audio output device and spawns a real-time [`AudioMixer`] stream.
    ///
    /// Returns the game-thread [`AudioEngine`] along with the live stream guard. Dropping the
    /// returned `AudioDeviceOutput` cleanly stops audio playback.
    pub fn start_default() -> Result<(AudioEngine, Self), AudioDeviceError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or(AudioDeviceError::NoOutputDevice)?;
        let supported = device
            .default_output_config()
            .map_err(|e| AudioDeviceError::Backend(e.to_string()))?;

        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();
        let sample_rate = config.sample_rate;
        let channels = config.channels;

        let (engine, mixer) = AudioEngine::new(sample_rate);
        let stream = match sample_format {
            SampleFormat::F32 => build_stream_f32(&device, config, mixer)?,
            SampleFormat::I16 => build_stream_i16(&device, config, mixer)?,
            SampleFormat::U16 => build_stream_u16(&device, config, mixer)?,
            other => return Err(AudioDeviceError::UnsupportedSampleFormat(other)),
        };

        stream
            .play()
            .map_err(|e| AudioDeviceError::Backend(e.to_string()))?;

        Ok((
            engine,
            Self {
                _stream: stream,
                sample_rate,
                channels,
            },
        ))
    }

    /// Returns the hardware output sample rate in Hz.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the hardware output channel count.
    #[inline]
    pub fn channels(&self) -> u16 {
        self.channels
    }
}

fn render_into_channels<S>(
    mixer: &mut AudioMixer,
    out: &mut [S],
    channels: usize,
    mut convert: impl FnMut(f32) -> S,
) {
    let ch = channels.max(1);
    let mut stereo_chunk = [0.0_f32; 512]; // 256 stereo frames on the stack
    let mut frame_idx = 0usize;
    let total_frames = out.len() / ch;

    while frame_idx < total_frames {
        let frames = (total_frames - frame_idx).min(256);
        let stereo = &mut stereo_chunk[..frames * 2];
        mixer.render_interleaved_stereo(stereo);

        for f in 0..frames {
            let l = stereo[f * 2];
            let r = stereo[f * 2 + 1];
            let dst = (frame_idx + f) * ch;
            if ch == 1 {
                out[dst] = convert((l + r) * 0.5);
            } else {
                out[dst] = convert(l);
                out[dst + 1] = convert(r);
                for extra in 2..ch {
                    out[dst + extra] = convert(0.0);
                }
            }
        }
        frame_idx += frames;
    }
}

fn build_stream_f32(
    device: &cpal::Device,
    config: StreamConfig,
    mut mixer: AudioMixer,
) -> Result<Stream, AudioDeviceError> {
    let channels = config.channels as usize;
    device
        .build_output_stream(
            config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                if channels == 2 {
                    mixer.render_interleaved_stereo(data);
                } else {
                    render_into_channels(&mut mixer, data, channels, |s| s);
                }
            },
            |_err| {},
            None,
        )
        .map_err(|e| AudioDeviceError::Backend(e.to_string()))
}

fn build_stream_i16(
    device: &cpal::Device,
    config: StreamConfig,
    mut mixer: AudioMixer,
) -> Result<Stream, AudioDeviceError> {
    let channels = config.channels as usize;
    device
        .build_output_stream(
            config,
            move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                render_into_channels(&mut mixer, data, channels, |s| {
                    (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                });
            },
            |_err| {},
            None,
        )
        .map_err(|e| AudioDeviceError::Backend(e.to_string()))
}

fn build_stream_u16(
    device: &cpal::Device,
    config: StreamConfig,
    mut mixer: AudioMixer,
) -> Result<Stream, AudioDeviceError> {
    let channels = config.channels as usize;
    device
        .build_output_stream(
            config,
            move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                render_into_channels(&mut mixer, data, channels, |s| {
                    (((s.clamp(-1.0, 1.0) * 0.5) + 0.5) * u16::MAX as f32) as u16
                });
            },
            |_err| {},
            None,
        )
        .map_err(|e| AudioDeviceError::Backend(e.to_string()))
}
