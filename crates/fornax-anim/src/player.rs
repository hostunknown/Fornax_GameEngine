//! Stateful animation playback, crossfade transitions, and 1D blend trees.

use crate::clip::AnimationClip;
use fornax_math::Transform;
use serde::{Deserialize, Serialize};

/// ECS-compatible animation playback component supporting smooth crossfade transitions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnimationPlayer {
    pub active_clip: Option<AnimationClip>,
    pub current_time: f32,
    pub speed: f32,
    pub playing: bool,
    pub crossfade_target: Option<AnimationClip>,
    pub crossfade_target_time: f32,
    pub blend_weight: f32,
    pub blend_duration: f32,
}

impl Default for AnimationPlayer {
    fn default() -> Self {
        Self {
            active_clip: None,
            current_time: 0.0,
            speed: 1.0,
            playing: true,
            crossfade_target: None,
            crossfade_target_time: 0.0,
            blend_weight: 0.0,
            blend_duration: 0.0,
        }
    }
}

impl AnimationPlayer {
    pub fn new(clip: AnimationClip) -> Self {
        Self { active_clip: Some(clip), ..Self::default() }
    }

    /// Immediately switches playback to `clip` from time `0.0` and cancels any active crossfade.
    pub fn play(&mut self, clip: AnimationClip) {
        self.active_clip = Some(clip);
        self.current_time = 0.0;
        self.playing = true;
        self.crossfade_target = None;
        self.crossfade_target_time = 0.0;
        self.blend_weight = 0.0;
        self.blend_duration = 0.0;
    }

    /// Starts a smooth linear/slerp crossfade into `target` over `duration` seconds.
    pub fn crossfade_to(&mut self, target: AnimationClip, duration: f32) {
        if duration <= 0.0 || self.active_clip.is_none() {
            self.play(target);
            return;
        }
        self.crossfade_target = Some(target);
        self.crossfade_target_time = 0.0;
        self.blend_weight = 0.0;
        self.blend_duration = duration;
        self.playing = true;
    }

    /// Returns `true` if a crossfade transition is currently in progress.
    #[inline]
    pub fn is_blending(&self) -> bool {
        self.crossfade_target.is_some()
    }

    /// Advances playback timers and crossfade blend progress by `dt` seconds.
    pub fn advance(&mut self, dt: f32) {
        if !self.playing {
            return;
        }
        let step = dt * self.speed;
        if let Some(active) = &self.active_clip {
            self.current_time = active.normalize_time(self.current_time + step);
        }

        if let Some(target) = &self.crossfade_target {
            self.crossfade_target_time = target.normalize_time(self.crossfade_target_time + step);
            if self.blend_duration > 0.0 {
                self.blend_weight += dt / self.blend_duration;
            } else {
                self.blend_weight = 1.0;
            }
            if self.blend_weight >= 1.0 {
                self.active_clip = self.crossfade_target.take();
                self.current_time = self.crossfade_target_time;
                self.crossfade_target_time = 0.0;
                self.blend_weight = 0.0;
                self.blend_duration = 0.0;
            }
        }
    }

    /// Evaluates the blended [`Transform`] for track `name` at the current playback state.
    pub fn evaluate_track(&self, name: &str) -> Option<Transform> {
        let a = self
            .active_clip
            .as_ref()
            .and_then(|c| c.sample_track_by_name(name, self.current_time));
        let b = self
            .crossfade_target
            .as_ref()
            .and_then(|c| c.sample_track_by_name(name, self.crossfade_target_time));

        match (a, b) {
            (Some(ta), Some(tb)) => Some(ta.lerp(&tb, self.blend_weight.clamp(0.0, 1.0))),
            (Some(ta), None) => Some(ta),
            (None, Some(tb)) => Some(tb),
            (None, None) => None,
        }
    }
}

/// Single entry in a [`BlendTree1D`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlendNode1D {
    pub threshold: f32,
    pub clip: AnimationClip,
}

/// 1D parameter-driven animation blend tree (e.g. idle -> walk -> run by speed).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BlendTree1D {
    pub nodes: Vec<BlendNode1D>,
}

impl BlendTree1D {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a clip at `threshold`, maintaining sorted threshold order.
    pub fn add_node(&mut self, threshold: f32, clip: AnimationClip) {
        self.nodes.push(BlendNode1D { threshold, clip });
        self.nodes.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));
    }

    /// Evaluates track `name` by blending adjacent nodes around `param` at phase `normalized_time` in `[0, 1]`.
    pub fn evaluate_track(&self, name: &str, param: f32, normalized_time: f32) -> Option<Transform> {
        if self.nodes.is_empty() {
            return None;
        }
        if self.nodes.len() == 1 || param <= self.nodes[0].threshold {
            let clip = &self.nodes[0].clip;
            return clip.sample_track_by_name(name, normalized_time * clip.duration);
        }
        let last = self.nodes.len() - 1;
        if param >= self.nodes[last].threshold {
            let clip = &self.nodes[last].clip;
            return clip.sample_track_by_name(name, normalized_time * clip.duration);
        }

        let right = self.nodes.partition_point(|n| n.threshold <= param);
        let n0 = &self.nodes[right - 1];
        let n1 = &self.nodes[right];
        let span = n1.threshold - n0.threshold;
        let weight = if span > 1e-6 {
            ((param - n0.threshold) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let a = n0.clip.sample_track_by_name(name, normalized_time * n0.clip.duration);
        let b = n1.clip.sample_track_by_name(name, normalized_time * n1.clip.duration);
        match (a, b) {
            (Some(ta), Some(tb)) => Some(ta.lerp(&tb, weight)),
            (Some(ta), None) => Some(ta),
            (None, Some(tb)) => Some(tb),
            (None, None) => None,
        }
    }
}
