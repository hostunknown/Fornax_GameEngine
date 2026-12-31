//! Keyframe animation clips, transform tracks, and interpolation kernels.

use fornax_math::{Quat, Transform, Vec3};
use serde::{Deserialize, Serialize};

/// Interpolation curve mode between adjacent keyframes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    CubicHermite,
}

/// Helper trait providing an additive zero tangent for animatable value types.
pub trait AnimTangent: Copy {
    fn zero_tangent() -> Self;
}

impl AnimTangent for Vec3 {
    #[inline(always)]
    fn zero_tangent() -> Self {
        Vec3::ZERO
    }
}

impl AnimTangent for Quat {
    #[inline(always)]
    fn zero_tangent() -> Self {
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
    }
}

impl AnimTangent for f32 {
    #[inline(always)]
    fn zero_tangent() -> Self {
        0.0
    }
}

/// A single timestamped keyframe with optional cubic Hermite tangents.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Keyframe<T> {
    pub time: f32,
    pub value: T,
    pub in_tangent: T,
    pub out_tangent: T,
}

impl<T: AnimTangent> Keyframe<T> {
    /// Creates a keyframe with zero Hermite tangents (ideal for `Step` and `Linear`).
    #[inline]
    pub fn new(time: f32, value: T) -> Self {
        Self {
            time,
            value,
            in_tangent: T::zero_tangent(),
            out_tangent: T::zero_tangent(),
        }
    }

    /// Creates a keyframe with explicit cubic Hermite incoming and outgoing tangents.
    #[inline]
    pub const fn cubic(time: f32, value: T, in_tangent: T, out_tangent: T) -> Self {
        Self { time, value, in_tangent, out_tangent }
    }
}

/// Keyframe track targeting a named bone or scene channel with TRS channels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformTrack {
    pub name: String,
    pub interpolation: Interpolation,
    pub translation: Vec<Keyframe<Vec3>>,
    pub rotation: Vec<Keyframe<Quat>>,
    pub scale: Vec<Keyframe<Vec3>>,
}

impl TransformTrack {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            interpolation: Interpolation::Linear,
            translation: Vec::new(),
            rotation: Vec::new(),
            scale: Vec::new(),
        }
    }

    pub fn with_interpolation(mut self, interpolation: Interpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    pub fn with_translation(mut self, keys: Vec<Keyframe<Vec3>>) -> Self {
        self.translation = keys;
        self
    }

    pub fn with_rotation(mut self, keys: Vec<Keyframe<Quat>>) -> Self {
        self.rotation = keys;
        self
    }

    pub fn with_scale(mut self, keys: Vec<Keyframe<Vec3>>) -> Self {
        self.scale = keys;
        self
    }

    /// Samples this track's TRS transform at `time` (already normalized/clamped by clip).
    pub fn sample(&self, time: f32) -> Transform {
        let translation = sample_vec3_channel(&self.translation, time, self.interpolation, Vec3::ZERO);
        let rotation = sample_quat_channel(&self.rotation, time, self.interpolation, Quat::IDENTITY);
        let scale = sample_vec3_channel(&self.scale, time, self.interpolation, Vec3::ONE);
        Transform { translation, rotation, scale }
    }
}

/// Keyframe animation clip containing named [`TransformTrack`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub tracks: Vec<TransformTrack>,
}

impl AnimationClip {
    pub fn new(name: impl Into<String>, duration: f32, looping: bool) -> Self {
        Self {
            name: name.into(),
            duration: duration.max(0.0),
            looping,
            tracks: Vec::new(),
        }
    }

    pub fn add_track(&mut self, track: TransformTrack) -> usize {
        let idx = self.tracks.len();
        self.tracks.push(track);
        idx
    }

    pub fn find_track(&self, name: &str) -> Option<usize> {
        self.tracks.iter().position(|t| t.name == name)
    }

    /// Maps an arbitrary playback `time` into `[0, duration]` according to `self.looping`.
    #[inline]
    pub fn normalize_time(&self, time: f32) -> f32 {
        if self.duration <= 0.0 {
            return 0.0;
        }
        if self.looping {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        }
    }

    /// Samples track `track_idx` at `time`, returning [`Transform::IDENTITY`] if out of bounds.
    pub fn sample_track(&self, track_idx: usize, time: f32) -> Transform {
        let Some(track) = self.tracks.get(track_idx) else {
            return Transform::IDENTITY;
        };
        track.sample(self.normalize_time(time))
    }

    /// Samples a named track at `time`, returning `None` if no track matches `name`.
    pub fn sample_track_by_name(&self, name: &str, time: f32) -> Option<Transform> {
        let idx = self.find_track(name)?;
        Some(self.sample_track(idx, time))
    }
}

fn find_keyframe_span<T>(keys: &[Keyframe<T>], time: f32) -> (usize, usize) {
    // `partition_point` finds the first keyframe with `k.time > time`.
    let right = keys.partition_point(|k| k.time <= time);
    if right == 0 {
        (0, 0)
    } else if right >= keys.len() {
        let last = keys.len() - 1;
        (last, last)
    } else {
        (right - 1, right)
    }
}

fn hermite_basis(u: f32) -> (f32, f32, f32, f32) {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    (h00, h10, h01, h11)
}

fn sample_vec3_channel(
    keys: &[Keyframe<Vec3>],
    time: f32,
    interp: Interpolation,
    default_val: Vec3,
) -> Vec3 {
    if keys.is_empty() {
        return default_val;
    }
    if keys.len() == 1 || time <= keys[0].time {
        return keys[0].value;
    }
    let last = keys.len() - 1;
    if time >= keys[last].time {
        return keys[last].value;
    }

    let (i0, i1) = find_keyframe_span(keys, time);
    let k0 = &keys[i0];
    let k1 = &keys[i1];
    let dt = k1.time - k0.time;
    if dt <= 1e-6 {
        return k0.value;
    }
    let u = ((time - k0.time) / dt).clamp(0.0, 1.0);

    match interp {
        Interpolation::Step => k0.value,
        Interpolation::Linear => k0.value.lerp(k1.value, u),
        Interpolation::CubicHermite => {
            let (h00, h10, h01, h11) = hermite_basis(u);
            k0.value * h00 + k0.out_tangent * (dt * h10) + k1.value * h01 + k1.in_tangent * (dt * h11)
        }
    }
}

fn sample_quat_channel(
    keys: &[Keyframe<Quat>],
    time: f32,
    interp: Interpolation,
    default_val: Quat,
) -> Quat {
    if keys.is_empty() {
        return default_val;
    }
    if keys.len() == 1 || time <= keys[0].time {
        return keys[0].value.normalize();
    }
    let last = keys.len() - 1;
    if time >= keys[last].time {
        return keys[last].value.normalize();
    }

    let (i0, i1) = find_keyframe_span(keys, time);
    let k0 = &keys[i0];
    let k1 = &keys[i1];
    let dt = k1.time - k0.time;
    if dt <= 1e-6 {
        return k0.value.normalize();
    }
    let u = ((time - k0.time) / dt).clamp(0.0, 1.0);

    match interp {
        Interpolation::Step => k0.value.normalize(),
        Interpolation::Linear => k0.value.normalize().slerp(k1.value.normalize(), u),
        Interpolation::CubicHermite => {
            let (h00, h10, h01, h11) = hermite_basis(u);
            let q0 = k0.value.normalize();
            let mut q1 = k1.value.normalize();
            let mut in_t = k1.in_tangent;
            if q0.dot(q1) < 0.0 {
                q1 = -q1;
                in_t = -in_t;
            }
            let out_t = k0.out_tangent;
            let x = q0.x * h00 + out_t.x * (dt * h10) + q1.x * h01 + in_t.x * (dt * h11);
            let y = q0.y * h00 + out_t.y * (dt * h10) + q1.y * h01 + in_t.y * (dt * h11);
            let z = q0.z * h00 + out_t.z * (dt * h10) + q1.z * h01 + in_t.z * (dt * h11);
            let w = q0.w * h00 + out_t.w * (dt * h10) + q1.w * h01 + in_t.w * (dt * h11);
            Quat::from_xyzw(x, y, z, w).normalize()
        }
    }
}
