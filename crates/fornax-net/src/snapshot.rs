//! Bit-packed entity world snapshots and deterministic delta compression.

use crate::bitstream::{BitReader, BitWriter, NetError};
use fornax_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

const FIELD_POS: u8 = 0b0001;
const FIELD_ROT: u8 = 0b0010;
const FIELD_VEL: u8 = 0b0100;
const FIELD_FLAGS: u8 = 0b1000;

/// Quantization parameters controlling snapshot wire precision and bounds.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SnapshotConfig {
    pub pos_min: Vec3,
    pub pos_max: Vec3,
    pub pos_bits: u8,
    pub vel_min: Vec3,
    pub vel_max: Vec3,
    pub vel_bits: u8,
    pub pos_epsilon_sq: f32,
    pub vel_epsilon_sq: f32,
    pub rot_dot_threshold: f32,
}

impl Default for SnapshotConfig {
    fn default() -> Self {
        Self {
            pos_min: Vec3::splat(-1024.0),
            pos_max: Vec3::splat(1024.0),
            pos_bits: 20,
            vel_min: Vec3::splat(-256.0),
            vel_max: Vec3::splat(256.0),
            vel_bits: 16,
            pos_epsilon_sq: 1e-6,
            vel_epsilon_sq: 1e-6,
            rot_dot_threshold: 0.999_99,
        }
    }
}

/// Replicated physics/kinematic state of a single networked entity.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetEntityState {
    pub net_id: u32,
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub flags: u8,
}

impl Default for NetEntityState {
    fn default() -> Self {
        Self {
            net_id: 0,
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            flags: 0,
        }
    }
}

/// Authoritative world state snapshot for a discrete simulation tick.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NetSnapshot {
    pub tick: u32,
    pub entities: Vec<NetEntityState>,
}

/// Encodes `current` relative to an optional `base` snapshot using default quantization settings.
pub fn encode_delta(base: Option<&NetSnapshot>, current: &NetSnapshot) -> Vec<u8> {
    encode_delta_with_config(base, current, &SnapshotConfig::default())
}

/// Decodes a snapshot payload produced by [`encode_delta`] relative to the same `base` snapshot.
pub fn decode_delta(base: Option<&NetSnapshot>, bytes: &[u8]) -> Result<NetSnapshot, NetError> {
    decode_delta_with_config(base, bytes, &SnapshotConfig::default())
}

/// Encodes `current` relative to `base` with custom [`SnapshotConfig`] bounds and bit widths.
pub fn encode_delta_with_config(
    base: Option<&NetSnapshot>,
    current: &NetSnapshot,
    cfg: &SnapshotConfig,
) -> Vec<u8> {
    let mut w = BitWriter::with_capacity(current.entities.len() * 16 + 16);
    w.write_u32(current.tick);

    let Some(base_snap) = base else {
        w.write_bool(false);
        w.write_u16(current.entities.len() as u16);
        for ent in &current.entities {
            let mut mask = FIELD_POS | FIELD_ROT;
            if ent.linear_velocity.length_squared() > cfg.vel_epsilon_sq {
                mask |= FIELD_VEL;
            }
            if ent.flags != 0 {
                mask |= FIELD_FLAGS;
            }
            write_entity_fields(&mut w, ent, mask, cfg);
        }
        return w.finish();
    };

    w.write_bool(true);

    // Index base entities by net_id for O(1) lookup while preserving deterministic output order.
    let base_map: HashMap<u32, &NetEntityState> =
        base_snap.entities.iter().map(|e| (e.net_id, e)).collect();
    let current_ids: HashSet<u32> = current.entities.iter().map(|e| e.net_id).collect();

    // Removed entities (present in base, absent in current) in deterministic base order.
    let removed: Vec<u32> = base_snap
        .entities
        .iter()
        .filter(|e| !current_ids.contains(&e.net_id))
        .map(|e| e.net_id)
        .collect();
    w.write_u16(removed.len() as u16);
    for id in removed {
        w.write_u32(id);
    }

    // Collect changed and newly spawned entities in deterministic `current.entities` order.
    let mut updates: Vec<(&NetEntityState, u8)> = Vec::new();
    for ent in &current.entities {
        let mask = match base_map.get(&ent.net_id) {
            Some(prev) => compute_dirty_mask(prev, ent, cfg),
            None => {
                let mut m = FIELD_POS | FIELD_ROT;
                if ent.linear_velocity.length_squared() > cfg.vel_epsilon_sq {
                    m |= FIELD_VEL;
                }
                if ent.flags != 0 {
                    m |= FIELD_FLAGS;
                }
                m
            }
        };
        if mask != 0 {
            updates.push((ent, mask));
        }
    }

    w.write_u16(updates.len() as u16);
    for (ent, mask) in updates {
        write_entity_fields(&mut w, ent, mask, cfg);
    }

    w.finish()
}

/// Decodes a snapshot payload produced by [`encode_delta_with_config`].
pub fn decode_delta_with_config(
    base: Option<&NetSnapshot>,
    bytes: &[u8],
    cfg: &SnapshotConfig,
) -> Result<NetSnapshot, NetError> {
    let mut r = BitReader::new(bytes);
    let tick = r.read_u32()?;
    let is_delta = r.read_bool()?;

    if !is_delta {
        let count = r.read_u16()? as usize;
        let mut entities = Vec::with_capacity(count);
        for _ in 0..count {
            let mut ent = NetEntityState::default();
            read_entity_fields(&mut r, &mut ent, cfg)?;
            entities.push(ent);
        }
        return Ok(NetSnapshot { tick, entities });
    }

    let Some(base_snap) = base else {
        return Err(NetError::InvalidSnapshotData(
            "delta snapshot cannot be decoded without a base snapshot",
        ));
    };

    let removed_count = r.read_u16()? as usize;
    let mut removed_ids = HashSet::with_capacity(removed_count);
    for _ in 0..removed_count {
        removed_ids.insert(r.read_u32()?);
    }

    let mut entities: Vec<NetEntityState> = base_snap
        .entities
        .iter()
        .copied()
        .filter(|e| !removed_ids.contains(&e.net_id))
        .collect();
    let mut index_by_id: HashMap<u32, usize> = entities
        .iter()
        .enumerate()
        .map(|(i, e)| (e.net_id, i))
        .collect();

    let update_count = r.read_u16()? as usize;
    for _ in 0..update_count {
        let net_id = r.read_u32()?;
        let mask = r.read_bits(4)? as u8;
        if let Some(&idx) = index_by_id.get(&net_id) {
            apply_masked_fields(&mut r, &mut entities[idx], mask, cfg)?;
        } else {
            let mut ent = NetEntityState { net_id, ..NetEntityState::default() };
            apply_masked_fields(&mut r, &mut ent, mask, cfg)?;
            let idx = entities.len();
            entities.push(ent);
            index_by_id.insert(net_id, idx);
        }
    }

    Ok(NetSnapshot { tick, entities })
}

fn compute_dirty_mask(prev: &NetEntityState, cur: &NetEntityState, cfg: &SnapshotConfig) -> u8 {
    let mut mask = 0u8;
    if (cur.position - prev.position).length_squared() > cfg.pos_epsilon_sq {
        mask |= FIELD_POS;
    }
    let rot_dot = cur.rotation.normalize().dot(prev.rotation.normalize()).abs();
    if rot_dot < cfg.rot_dot_threshold {
        mask |= FIELD_ROT;
    }
    if (cur.linear_velocity - prev.linear_velocity).length_squared() > cfg.vel_epsilon_sq {
        mask |= FIELD_VEL;
    }
    if cur.flags != prev.flags {
        mask |= FIELD_FLAGS;
    }
    mask
}

fn vec3_in_bounds(v: Vec3, min: Vec3, max: Vec3) -> bool {
    v.x >= min.x && v.x <= max.x && v.y >= min.y && v.y <= max.y && v.z >= min.z && v.z <= max.z
}

fn write_bounded_vec3(w: &mut BitWriter, v: Vec3, min: Vec3, max: Vec3, bits: u8) {
    if vec3_in_bounds(v, min, max) {
        w.write_bool(true);
        w.write_quantized_vec3(v, min, max, bits);
    } else {
        w.write_bool(false);
        w.write_f32(v.x);
        w.write_f32(v.y);
        w.write_f32(v.z);
    }
}

fn read_bounded_vec3(
    r: &mut BitReader<'_>,
    min: Vec3,
    max: Vec3,
    bits: u8,
) -> Result<Vec3, NetError> {
    if r.read_bool()? {
        r.read_quantized_vec3(min, max, bits)
    } else {
        let x = r.read_f32()?;
        let y = r.read_f32()?;
        let z = r.read_f32()?;
        Ok(Vec3::new(x, y, z))
    }
}

fn write_entity_fields(w: &mut BitWriter, ent: &NetEntityState, mask: u8, cfg: &SnapshotConfig) {
    w.write_u32(ent.net_id);
    w.write_bits(u32::from(mask), 4);
    if mask & FIELD_POS != 0 {
        write_bounded_vec3(w, ent.position, cfg.pos_min, cfg.pos_max, cfg.pos_bits);
    }
    if mask & FIELD_ROT != 0 {
        w.write_quantized_quat(ent.rotation);
    }
    if mask & FIELD_VEL != 0 {
        write_bounded_vec3(w, ent.linear_velocity, cfg.vel_min, cfg.vel_max, cfg.vel_bits);
    }
    if mask & FIELD_FLAGS != 0 {
        w.write_u8(ent.flags);
    }
}

fn read_entity_fields(
    r: &mut BitReader<'_>,
    ent: &mut NetEntityState,
    cfg: &SnapshotConfig,
) -> Result<(), NetError> {
    ent.net_id = r.read_u32()?;
    let mask = r.read_bits(4)? as u8;
    apply_masked_fields(r, ent, mask, cfg)
}

fn apply_masked_fields(
    r: &mut BitReader<'_>,
    ent: &mut NetEntityState,
    mask: u8,
    cfg: &SnapshotConfig,
) -> Result<(), NetError> {
    if mask & FIELD_POS != 0 {
        ent.position = read_bounded_vec3(r, cfg.pos_min, cfg.pos_max, cfg.pos_bits)?;
    }
    if mask & FIELD_ROT != 0 {
        ent.rotation = r.read_quantized_quat()?;
    }
    if mask & FIELD_VEL != 0 {
        ent.linear_velocity = read_bounded_vec3(r, cfg.vel_min, cfg.vel_max, cfg.vel_bits)?;
    }
    if mask & FIELD_FLAGS != 0 {
        ent.flags = r.read_u8()?;
    }
    Ok(())
}
