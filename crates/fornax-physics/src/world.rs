use crate::body::{BodyType, RigidBody};
use crate::bvh::DynamicBvh;
use crate::narrowphase::{ContactPoint, collide_shapes};
use fornax_ecs::{Entity, LocalTransform, World};
use fornax_math::{Ray, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const SLEEP_LINEAR_SPEED_SQ: f32 = 0.05 * 0.05;
const SLEEP_ANGULAR_SPEED_SQ: f32 = 0.05 * 0.05;
const SLEEP_TIME_THRESHOLD: f32 = 0.5;
const RESTITUTION_VELOCITY_THRESHOLD: f32 = 0.5;
const PENETRATION_SLOP: f32 = 0.002;
const SPLIT_IMPULSE_BETA: f32 = 0.35;
const WARM_START_SCALE: f32 = 0.95;

/// Active contact constraint solved by the Sequential Impulse & Split-Impulse solver.
#[derive(Copy, Clone, Debug)]
pub struct ContactConstraint {
    pub body_a: usize,
    pub body_b: usize,
    pub point: Vec3,
    /// Unit contact normal pointing from `body_a` toward `body_b`.
    pub normal: Vec3,
    pub penetration: f32,
    pub r_a: Vec3,
    pub r_b: Vec3,
    pub tangent1: Vec3,
    pub tangent2: Vec3,
    pub normal_mass: f32,
    pub tangent1_mass: f32,
    pub tangent2_mass: f32,
    pub normal_impulse: f32,
    pub tangent1_impulse: f32,
    pub tangent2_impulse: f32,
    pub pseudo_impulse: f32,
    pub restitution_bias: f32,
    pub friction: f32,
}

/// Distance constraint joining two rigid bodies at local anchor offsets via XPBD.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistanceJoint {
    pub body_a: usize,
    pub body_b: usize,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub rest_length: f32,
    /// XPBD inverse stiffness (`0.0` = rigid inextensible rod).
    pub compliance: f32,
    /// Optional relative velocity damping along the joint axis.
    pub damping: f32,
}

impl DistanceJoint {
    /// Creates a rigid distance joint between `body_a` and `body_b`.
    pub fn new(
        body_a: usize,
        body_b: usize,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        rest_length: f32,
    ) -> Self {
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            rest_length: rest_length.max(0.0),
            compliance: 0.0,
            damping: 0.0,
        }
    }

    #[inline]
    pub fn with_compliance(mut self, compliance: f32) -> Self {
        self.compliance = compliance.max(0.0);
        self
    }

    #[inline]
    pub fn with_damping(mut self, damping: f32) -> Self {
        self.damping = damping.max(0.0);
        self
    }
}

/// Result of a BVH-accelerated [`PhysicsWorld::raycast`] query.
#[derive(Copy, Clone, Debug)]
pub struct PhysicsRayHit {
    pub body_index: usize,
    pub entity: Option<Entity>,
    pub t: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Copy, Clone, Debug)]
struct CachedImpulse {
    point: Vec3,
    normal: Vec3,
    normal_impulse: f32,
    friction_impulse: Vec3,
}

/// Complete 3D rigid body physics simulation world.
#[derive(Clone, Debug)]
pub struct PhysicsWorld {
    pub bodies: Vec<RigidBody>,
    pub bvh: DynamicBvh,
    pub gravity: Vec3,
    pub solver_iterations: usize,
    pub contacts: Vec<ContactConstraint>,
    pub joints: Vec<DistanceJoint>,
    bvh_proxies: Vec<Option<u32>>,
    infinite_bodies: Vec<usize>,
    broadphase_pairs: Vec<(u32, u32)>,
    manifold_buf: Vec<ContactPoint>,
    impulse_cache: HashMap<(usize, usize), Vec<CachedImpulse>>,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// Creates an empty physics world with Earth gravity `(0, -9.81, 0)` and 8 solver iterations.
    pub fn new() -> Self {
        Self {
            bodies: Vec::new(),
            bvh: DynamicBvh::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            solver_iterations: 8,
            contacts: Vec::new(),
            joints: Vec::new(),
            bvh_proxies: Vec::new(),
            infinite_bodies: Vec::new(),
            broadphase_pairs: Vec::new(),
            manifold_buf: Vec::with_capacity(8),
            impulse_cache: HashMap::new(),
        }
    }

    /// Inserts a [`RigidBody`], registers it in the broadphase, and returns its body index.
    pub fn add_body(&mut self, body: RigidBody) -> usize {
        let idx = self.bodies.len();
        if body.collider.is_infinite() {
            self.bvh_proxies.push(None);
            self.infinite_bodies.push(idx);
        } else {
            let aabb = body.world_aabb();
            let proxy = self.bvh.insert(idx as u32, aabb);
            self.bvh_proxies.push(Some(proxy));
        }
        self.bodies.push(body);
        idx
    }

    /// Adds a [`DistanceJoint`] and returns its joint index.
    pub fn add_joint(&mut self, joint: DistanceJoint) -> usize {
        let idx = self.joints.len();
        self.joints.push(joint);
        idx
    }

    #[inline]
    pub fn body(&self, index: usize) -> Option<&RigidBody> {
        self.bodies.get(index)
    }

    #[inline]
    pub fn body_mut(&mut self, index: usize) -> Option<&mut RigidBody> {
        self.bodies.get_mut(index)
    }

    #[inline]
    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = gravity;
    }

    /// Synchronizes internal BVH proxy tracking if callers mutated `self.bodies` directly.
    fn sync_bvh_proxies(&mut self) {
        if self.bvh_proxies.len() == self.bodies.len() {
            return;
        }
        if self.bvh_proxies.len() > self.bodies.len() {
            // Rebuild cleanly if bodies were truncated/removed externally.
            self.bvh.clear();
            self.bvh_proxies.clear();
            self.infinite_bodies.clear();
        }
        let start = self.bvh_proxies.len();
        for idx in start..self.bodies.len() {
            let body = &self.bodies[idx];
            if body.collider.is_infinite() {
                self.bvh_proxies.push(None);
                self.infinite_bodies.push(idx);
            } else {
                let aabb = body.world_aabb();
                let proxy = self.bvh.insert(idx as u32, aabb);
                self.bvh_proxies.push(Some(proxy));
            }
        }
    }

    /// Advances the physics simulation by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }

        self.sync_bvh_proxies();
        let body_count = self.bodies.len();
        if body_count == 0 {
            return;
        }

        // 1. Integrate external forces & gravity into velocities (skip static/sleeping).
        for body in &mut self.bodies {
            if !body.is_dynamic() || body.sleeping {
                body.force = Vec3::ZERO;
                body.torque = Vec3::ZERO;
                continue;
            }
            body.linear_velocity += (self.gravity + body.force * body.inv_mass) * dt;
            let inv_i = body.world_inv_inertia_tensor();
            body.angular_velocity += (inv_i * body.torque) * dt;

            let lin_damp = (1.0 - body.linear_damping * dt).clamp(0.0, 1.0);
            let ang_damp = (1.0 - body.angular_damping * dt).clamp(0.0, 1.0);
            body.linear_velocity *= lin_damp;
            body.angular_velocity *= ang_damp;

            body.force = Vec3::ZERO;
            body.torque = Vec3::ZERO;
        }

        // 2. Refit BVH & collect candidate broadphase pairs (plus infinite planes).
        for idx in 0..body_count {
            if let Some(proxy) = self.bvh_proxies[idx] {
                let body = &self.bodies[idx];
                if body.body_type != BodyType::Static || body.linear_velocity.length_squared() > 0.0
                {
                    let aabb = body.world_aabb();
                    self.bvh.update(proxy, aabb, body.linear_velocity * dt);
                }
            }
        }

        self.broadphase_pairs.clear();
        self.bvh.query_pairs(&mut self.broadphase_pairs);

        for &plane_idx in &self.infinite_bodies {
            for other_idx in 0..body_count {
                if other_idx == plane_idx || self.bodies[other_idx].collider.is_infinite() {
                    continue;
                }
                if self.bodies[other_idx].is_static() {
                    continue;
                }
                let pair = if plane_idx < other_idx {
                    (plane_idx as u32, other_idx as u32)
                } else {
                    (other_idx as u32, plane_idx as u32)
                };
                self.broadphase_pairs.push(pair);
            }
        }

        // Cache previous step impulses for warm starting.
        self.impulse_cache.clear();
        for c in &self.contacts {
            self.impulse_cache
                .entry((c.body_a, c.body_b))
                .or_default()
                .push(CachedImpulse {
                    point: c.point,
                    normal: c.normal,
                    normal_impulse: c.normal_impulse,
                    friction_impulse: c.tangent1 * c.tangent1_impulse
                        + c.tangent2 * c.tangent2_impulse,
                });
        }

        // Precompute world inverse inertia tensors once per step.
        let inv_inertias: Vec<_> = self
            .bodies
            .iter()
            .map(RigidBody::world_inv_inertia_tensor)
            .collect();

        // 3. Narrowphase contact generation.
        self.contacts.clear();
        for i in 0..self.broadphase_pairs.len() {
            let (raw_a, raw_b) = self.broadphase_pairs[i];
            let a_idx = raw_a as usize;
            let b_idx = raw_b as usize;
            if a_idx >= body_count || b_idx >= body_count || a_idx == b_idx {
                continue;
            }
            let a_dyn = self.bodies[a_idx].is_dynamic();
            let b_dyn = self.bodies[b_idx].is_dynamic();
            if !a_dyn && !b_dyn {
                continue;
            }
            let a_asleep = !a_dyn || self.bodies[a_idx].sleeping;
            let b_asleep = !b_dyn || self.bodies[b_idx].sleeping;
            if a_asleep && b_asleep {
                continue;
            }

            self.manifold_buf.clear();
            {
                let a = &self.bodies[a_idx];
                let b = &self.bodies[b_idx];
                collide_shapes(
                    &a.collider,
                    a.position,
                    a.rotation,
                    &b.collider,
                    b.position,
                    b.rotation,
                    &mut self.manifold_buf,
                );
            }
            if self.manifold_buf.is_empty() {
                continue;
            }

            // Wake sleeping dynamic partner if contacted by an active moving body.
            let a_moving = a_dyn
                && !self.bodies[a_idx].sleeping
                && (self.bodies[a_idx].linear_velocity.length_squared() > SLEEP_LINEAR_SPEED_SQ
                    || self.bodies[a_idx].angular_velocity.length_squared()
                        > SLEEP_ANGULAR_SPEED_SQ);
            let b_moving = b_dyn
                && !self.bodies[b_idx].sleeping
                && (self.bodies[b_idx].linear_velocity.length_squared() > SLEEP_LINEAR_SPEED_SQ
                    || self.bodies[b_idx].angular_velocity.length_squared()
                        > SLEEP_ANGULAR_SPEED_SQ);
            if a_moving && b_dyn && self.bodies[b_idx].sleeping {
                self.bodies[b_idx].wake_up();
            }
            if b_moving && a_dyn && self.bodies[a_idx].sleeping {
                self.bodies[a_idx].wake_up();
            }

            let a = &self.bodies[a_idx];
            let b = &self.bodies[b_idx];
            let inv_i_a = inv_inertias[a_idx];
            let inv_i_b = inv_inertias[b_idx];
            let restitution = a.restitution.max(b.restitution);
            let friction = (a.friction * b.friction).sqrt();
            let cached_list = self.impulse_cache.get(&(a_idx, b_idx));

            for cp in &self.manifold_buf {
                let n = cp.normal;
                let r_a = cp.position - a.position;
                let r_b = cp.position - b.position;

                let rn_a = r_a.cross(n);
                let rn_b = r_b.cross(n);
                let k_n = a.inv_mass
                    + b.inv_mass
                    + rn_a.dot(inv_i_a * rn_a)
                    + rn_b.dot(inv_i_b * rn_b);
                let normal_mass = if k_n > 1e-10 { 1.0 / k_n } else { 0.0 };

                let t1 = n.any_orthonormal_vector();
                let t2 = n.cross(t1);
                let rt1_a = r_a.cross(t1);
                let rt1_b = r_b.cross(t1);
                let k_t1 = a.inv_mass
                    + b.inv_mass
                    + rt1_a.dot(inv_i_a * rt1_a)
                    + rt1_b.dot(inv_i_b * rt1_b);
                let tangent1_mass = if k_t1 > 1e-10 { 1.0 / k_t1 } else { 0.0 };

                let rt2_a = r_a.cross(t2);
                let rt2_b = r_b.cross(t2);
                let k_t2 = a.inv_mass
                    + b.inv_mass
                    + rt2_a.dot(inv_i_a * rt2_a)
                    + rt2_b.dot(inv_i_b * rt2_b);
                let tangent2_mass = if k_t2 > 1e-10 { 1.0 / k_t2 } else { 0.0 };

                let v_a = a.linear_velocity + a.angular_velocity.cross(r_a);
                let v_b = b.linear_velocity + b.angular_velocity.cross(r_b);
                let v_n = (v_b - v_a).dot(n);
                let restitution_bias = if v_n < -RESTITUTION_VELOCITY_THRESHOLD {
                    -restitution * v_n
                } else {
                    0.0
                };

                // Warm-start resting contacts from previous frame.
                let mut normal_impulse = 0.0f32;
                let mut tangent1_impulse = 0.0f32;
                let mut tangent2_impulse = 0.0f32;
                if restitution_bias == 0.0
                    && let Some(prev_list) = cached_list
                    && let Some(prev) = prev_list.iter().find(|p| {
                        p.point.distance_squared(cp.position) < 0.05 * 0.05
                            && p.normal.dot(n) > 0.9
                    })
                {
                    normal_impulse = prev.normal_impulse * WARM_START_SCALE;
                    tangent1_impulse = prev.friction_impulse.dot(t1) * WARM_START_SCALE;
                    tangent2_impulse = prev.friction_impulse.dot(t2) * WARM_START_SCALE;
                }

                self.contacts.push(ContactConstraint {
                    body_a: a_idx,
                    body_b: b_idx,
                    point: cp.position,
                    normal: n,
                    penetration: cp.penetration,
                    r_a,
                    r_b,
                    tangent1: t1,
                    tangent2: t2,
                    normal_mass,
                    tangent1_mass,
                    tangent2_mass,
                    normal_impulse,
                    tangent1_impulse,
                    tangent2_impulse,
                    pseudo_impulse: 0.0,
                    restitution_bias,
                    friction,
                });
            }
        }

        // Propagate wake-up across all active contact islands so a dynamic stack never half-sleeps.
        let mut woke = true;
        while woke {
            woke = false;
            for c in &self.contacts {
                let a_dyn = self.bodies[c.body_a].is_dynamic();
                let b_dyn = self.bodies[c.body_b].is_dynamic();
                if a_dyn && b_dyn {
                    let a_sleep = self.bodies[c.body_a].sleeping;
                    let b_sleep = self.bodies[c.body_b].sleeping;
                    if a_sleep && !b_sleep {
                        self.bodies[c.body_a].wake_up();
                        woke = true;
                    } else if b_sleep && !a_sleep {
                        self.bodies[c.body_b].wake_up();
                        woke = true;
                    }
                }
            }
        }

        // Apply warm-starting impulses before velocity iterations.
        for c in &self.contacts {
            if c.normal_impulse == 0.0 && c.tangent1_impulse == 0.0 && c.tangent2_impulse == 0.0 {
                continue;
            }
            let p = c.normal * c.normal_impulse
                + c.tangent1 * c.tangent1_impulse
                + c.tangent2 * c.tangent2_impulse;
            let a = &mut self.bodies[c.body_a];
            if a.is_dynamic() && !a.sleeping {
                a.linear_velocity -= p * a.inv_mass;
                a.angular_velocity -= inv_inertias[c.body_a] * c.r_a.cross(p);
            }
            let b = &mut self.bodies[c.body_b];
            if b.is_dynamic() && !b.sleeping {
                b.linear_velocity += p * b.inv_mass;
                b.angular_velocity += inv_inertias[c.body_b] * c.r_b.cross(p);
            }
        }

        // 4. Symmetric Sequential Impulse velocity solver + Split-Impulse positional correction.
        // Separate normal and friction passes prevent torque from one corner of a manifold
        // from injecting spurious lateral friction before sibling corners balance it.
        let mut pseudo_lin = vec![Vec3::ZERO; body_count];
        let mut pseudo_ang = vec![Vec3::ZERO; body_count];
        let iterations = self.solver_iterations.max(1);
        let contact_count = self.contacts.len();

        for iter in 0..iterations {
            let reverse = iter % 2 == 1;

            // Pass A: Normal impulses.
            for step in 0..contact_count {
                let idx = if reverse {
                    contact_count - 1 - step
                } else {
                    step
                };
                let c = &mut self.contacts[idx];
                let a_inv_m = if self.bodies[c.body_a].sleeping {
                    0.0
                } else {
                    self.bodies[c.body_a].inv_mass
                };
                let b_inv_m = if self.bodies[c.body_b].sleeping {
                    0.0
                } else {
                    self.bodies[c.body_b].inv_mass
                };
                let inv_i_a = inv_inertias[c.body_a];
                let inv_i_b = inv_inertias[c.body_b];

                let v_a = self.bodies[c.body_a].linear_velocity
                    + self.bodies[c.body_a].angular_velocity.cross(c.r_a);
                let v_b = self.bodies[c.body_b].linear_velocity
                    + self.bodies[c.body_b].angular_velocity.cross(c.r_b);
                let v_n = (v_b - v_a).dot(c.normal);
                let delta_j = c.normal_mass * (-v_n + c.restitution_bias);
                let old_j = c.normal_impulse;
                c.normal_impulse = (old_j + delta_j).max(0.0);
                let apply_j = c.normal_impulse - old_j;
                let impulse = c.normal * apply_j;

                if a_inv_m > 0.0 {
                    let a = &mut self.bodies[c.body_a];
                    a.linear_velocity -= impulse * a_inv_m;
                    a.angular_velocity -= inv_i_a * c.r_a.cross(impulse);
                }
                if b_inv_m > 0.0 {
                    let b = &mut self.bodies[c.body_b];
                    b.linear_velocity += impulse * b_inv_m;
                    b.angular_velocity += inv_i_b * c.r_b.cross(impulse);
                }
            }

            // Pass B: Isotropic Coulomb friction impulses.
            for step in 0..contact_count {
                let idx = if reverse {
                    contact_count - 1 - step
                } else {
                    step
                };
                let c = &mut self.contacts[idx];
                let a_inv_m = if self.bodies[c.body_a].sleeping {
                    0.0
                } else {
                    self.bodies[c.body_a].inv_mass
                };
                let b_inv_m = if self.bodies[c.body_b].sleeping {
                    0.0
                } else {
                    self.bodies[c.body_b].inv_mass
                };
                let inv_i_a = inv_inertias[c.body_a];
                let inv_i_b = inv_inertias[c.body_b];

                let v_a = self.bodies[c.body_a].linear_velocity
                    + self.bodies[c.body_a].angular_velocity.cross(c.r_a);
                let v_b = self.bodies[c.body_b].linear_velocity
                    + self.bodies[c.body_b].angular_velocity.cross(c.r_b);
                let v_rel = v_b - v_a;
                let vt1 = v_rel.dot(c.tangent1);
                let vt2 = v_rel.dot(c.tangent2);

                let old_t1 = c.tangent1_impulse;
                let old_t2 = c.tangent2_impulse;
                let mut new_t1 = old_t1 - vt1 * c.tangent1_mass;
                let mut new_t2 = old_t2 - vt2 * c.tangent2_mass;
                let max_f = c.friction * c.normal_impulse;
                let mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
                if mag_sq > max_f * max_f {
                    let scale = if mag_sq > 1e-12 {
                        max_f / mag_sq.sqrt()
                    } else {
                        0.0
                    };
                    new_t1 *= scale;
                    new_t2 *= scale;
                }
                c.tangent1_impulse = new_t1;
                c.tangent2_impulse = new_t2;
                let f_impulse =
                    c.tangent1 * (new_t1 - old_t1) + c.tangent2 * (new_t2 - old_t2);

                if a_inv_m > 0.0 {
                    let a = &mut self.bodies[c.body_a];
                    a.linear_velocity -= f_impulse * a_inv_m;
                    a.angular_velocity -= inv_i_a * c.r_a.cross(f_impulse);
                }
                if b_inv_m > 0.0 {
                    let b = &mut self.bodies[c.body_b];
                    b.linear_velocity += f_impulse * b_inv_m;
                    b.angular_velocity += inv_i_b * c.r_b.cross(f_impulse);
                }
            }

            // Pass C: Split-Impulse positional correction (zero kinetic energy injection).
            for step in 0..contact_count {
                let idx = if reverse {
                    contact_count - 1 - step
                } else {
                    step
                };
                let c = &mut self.contacts[idx];
                let pen_err = (c.penetration - PENETRATION_SLOP).max(0.0);
                if pen_err <= 0.0 {
                    continue;
                }
                let a_inv_m = if self.bodies[c.body_a].sleeping {
                    0.0
                } else {
                    self.bodies[c.body_a].inv_mass
                };
                let b_inv_m = if self.bodies[c.body_b].sleeping {
                    0.0
                } else {
                    self.bodies[c.body_b].inv_mass
                };
                let inv_i_a = inv_inertias[c.body_a];
                let inv_i_b = inv_inertias[c.body_b];

                let pv_a = pseudo_lin[c.body_a] + pseudo_ang[c.body_a].cross(c.r_a);
                let pv_b = pseudo_lin[c.body_b] + pseudo_ang[c.body_b].cross(c.r_b);
                let pv_n = (pv_b - pv_a).dot(c.normal);
                let bias = (SPLIT_IMPULSE_BETA * pen_err) / dt;
                let dp = c.normal_mass * (bias - pv_n);
                let old_p = c.pseudo_impulse;
                c.pseudo_impulse = (old_p + dp).max(0.0);
                let apply_p = c.pseudo_impulse - old_p;
                let p_vec = c.normal * apply_p;

                if a_inv_m > 0.0 {
                    pseudo_lin[c.body_a] -= p_vec * a_inv_m;
                    pseudo_ang[c.body_a] -= inv_i_a * c.r_a.cross(p_vec);
                }
                if b_inv_m > 0.0 {
                    pseudo_lin[c.body_b] += p_vec * b_inv_m;
                    pseudo_ang[c.body_b] += inv_i_b * c.r_b.cross(p_vec);
                }
            }
        }

        // 5. Integrate positions & orientations (combining real + split-impulse pseudo velocities).
        for (i, body) in self.bodies.iter_mut().enumerate() {
            if body.body_type == BodyType::Static || body.sleeping {
                continue;
            }
            if body.body_type == BodyType::Kinematic {
                body.position += body.linear_velocity * dt;
                body.rotation = body
                    .rotation
                    .integrate_angular_velocity(body.angular_velocity, dt);
                continue;
            }
            let total_lin = body.linear_velocity + pseudo_lin[i];
            let total_ang = body.angular_velocity + pseudo_ang[i];
            body.position += total_lin * dt;
            body.rotation = body.rotation.integrate_angular_velocity(total_ang, dt);
        }

        // 6. Resolve DistanceJoint constraints via XPBD positional projection + velocity sync.
        self.solve_distance_joints(dt);

        // 7. Update sleep timers & put settled contact islands to sleep together.
        let mut can_sleep = vec![true; body_count];
        for (i, body) in self.bodies.iter_mut().enumerate() {
            if !body.is_dynamic() || body.sleeping {
                continue;
            }
            let lin_sq = body.linear_velocity.length_squared();
            let ang_sq = body.angular_velocity.length_squared();
            if lin_sq < SLEEP_LINEAR_SPEED_SQ && ang_sq < SLEEP_ANGULAR_SPEED_SQ {
                body.sleep_timer += dt;
                if body.sleep_timer < SLEEP_TIME_THRESHOLD {
                    can_sleep[i] = false;
                }
            } else {
                body.sleep_timer = 0.0;
                can_sleep[i] = false;
            }
        }

        // Propagate `!can_sleep` across dynamic contact islands so stacked bodies sleep as a unit.
        let mut changed = true;
        while changed {
            changed = false;
            for c in &self.contacts {
                let a_dyn = self.bodies[c.body_a].is_dynamic();
                let b_dyn = self.bodies[c.body_b].is_dynamic();
                if a_dyn && b_dyn {
                    if !can_sleep[c.body_a] && can_sleep[c.body_b] {
                        can_sleep[c.body_b] = false;
                        changed = true;
                    } else if !can_sleep[c.body_b] && can_sleep[c.body_a] {
                        can_sleep[c.body_a] = false;
                        changed = true;
                    }
                }
            }
        }

        for (i, body) in self.bodies.iter_mut().enumerate() {
            if body.is_dynamic() && !body.sleeping && can_sleep[i] {
                body.sleeping = true;
                body.linear_velocity = Vec3::ZERO;
                body.angular_velocity = Vec3::ZERO;
            }
        }
    }

    fn solve_distance_joints(&mut self, dt: f32) {
        if self.joints.is_empty() {
            return;
        }
        let body_count = self.bodies.len();
        let joint_count = self.joints.len();
        let mut lambdas = vec![0.0f32; joint_count];
        let mut delta_pos = vec![Vec3::ZERO; body_count];
        let mut delta_ang = vec![Vec3::ZERO; body_count];
        let inv_dt = 1.0 / dt;
        let inv_dt2 = inv_dt * inv_dt;

        for _ in 0..self.solver_iterations.max(1) {
            for j_idx in 0..joint_count {
                let joint = self.joints[j_idx];
                if joint.body_a >= body_count
                    || joint.body_b >= body_count
                    || joint.body_a == joint.body_b
                {
                    continue;
                }
                let a = &self.bodies[joint.body_a];
                let b = &self.bodies[joint.body_b];
                if !a.is_dynamic() && !b.is_dynamic() {
                    continue;
                }

                let r_a = a.rotation * joint.local_anchor_a;
                let r_b = b.rotation * joint.local_anchor_b;
                let p_a = a.position + r_a;
                let p_b = b.position + r_b;
                let diff = p_b - p_a;
                let dist = diff.length();
                if dist < 1e-6 {
                    continue;
                }
                let dir = diff / dist;
                let c_err = dist - joint.rest_length;

                let inv_m_a = a.inv_mass;
                let inv_m_b = b.inv_mass;
                let inv_i_a = a.world_inv_inertia_tensor();
                let inv_i_b = b.world_inv_inertia_tensor();
                let rn_a = r_a.cross(dir);
                let rn_b = r_b.cross(dir);
                let w = inv_m_a
                    + inv_m_b
                    + rn_a.dot(inv_i_a * rn_a)
                    + rn_b.dot(inv_i_b * rn_b);
                if w < 1e-10 {
                    continue;
                }

                let alpha_tilde = joint.compliance * inv_dt2;
                let delta_lambda = -(c_err + alpha_tilde * lambdas[j_idx]) / (w + alpha_tilde);
                lambdas[j_idx] += delta_lambda;
                let p_imp = dir * delta_lambda;

                if inv_m_a > 0.0 {
                    let dp = -p_imp * inv_m_a;
                    let dw = -(inv_i_a * r_a.cross(p_imp));
                    let a_mut = &mut self.bodies[joint.body_a];
                    a_mut.wake_up();
                    a_mut.position += dp;
                    a_mut.rotation = a_mut.rotation.integrate_angular_velocity(dw, 1.0);
                    delta_pos[joint.body_a] += dp;
                    delta_ang[joint.body_a] += dw;
                }
                if inv_m_b > 0.0 {
                    let dp = p_imp * inv_m_b;
                    let dw = inv_i_b * r_b.cross(p_imp);
                    let b_mut = &mut self.bodies[joint.body_b];
                    b_mut.wake_up();
                    b_mut.position += dp;
                    b_mut.rotation = b_mut.rotation.integrate_angular_velocity(dw, 1.0);
                    delta_pos[joint.body_b] += dp;
                    delta_ang[joint.body_b] += dw;
                }
            }
        }

        // Derive consistent velocity adjustments from XPBD position corrections.
        for i in 0..body_count {
            if delta_pos[i].length_squared() > 0.0 || delta_ang[i].length_squared() > 0.0 {
                let body = &mut self.bodies[i];
                body.linear_velocity += delta_pos[i] * inv_dt;
                body.angular_velocity += delta_ang[i] * inv_dt;
            }
        }

        // Apply optional joint-axis velocity damping.
        for j_idx in 0..joint_count {
            let joint = self.joints[j_idx];
            if joint.damping <= 0.0
                || joint.body_a >= body_count
                || joint.body_b >= body_count
                || joint.body_a == joint.body_b
            {
                continue;
            }
            let a = &self.bodies[joint.body_a];
            let b = &self.bodies[joint.body_b];
            let r_a = a.rotation * joint.local_anchor_a;
            let r_b = b.rotation * joint.local_anchor_b;
            let dir = ((b.position + r_b) - (a.position + r_a)).normalize_or_zero();
            if dir.length_squared() < 0.5 {
                continue;
            }
            let v_a = a.linear_velocity + a.angular_velocity.cross(r_a);
            let v_b = b.linear_velocity + b.angular_velocity.cross(r_b);
            let v_rel = (v_b - v_a).dot(dir);
            let inv_m_a = a.inv_mass;
            let inv_m_b = b.inv_mass;
            let inv_i_a = a.world_inv_inertia_tensor();
            let inv_i_b = b.world_inv_inertia_tensor();
            let rn_a = r_a.cross(dir);
            let rn_b = r_b.cross(dir);
            let w = inv_m_a + inv_m_b + rn_a.dot(inv_i_a * rn_a) + rn_b.dot(inv_i_b * rn_b);
            if w < 1e-10 {
                continue;
            }
            let factor = (joint.damping * dt).clamp(0.0, 1.0);
            let j_damp = -(v_rel * factor) / w;
            let imp = dir * j_damp;
            if inv_m_a > 0.0 {
                let a_mut = &mut self.bodies[joint.body_a];
                a_mut.linear_velocity -= imp * inv_m_a;
                a_mut.angular_velocity -= inv_i_a * r_a.cross(imp);
            }
            if inv_m_b > 0.0 {
                let b_mut = &mut self.bodies[joint.body_b];
                b_mut.linear_velocity += imp * inv_m_b;
                b_mut.angular_velocity += inv_i_b * r_b.cross(imp);
            }
        }
    }

    /// Performs a BVH-accelerated closest raycast across all bodies (including infinite planes).
    pub fn raycast(&self, ray: &Ray, max_t: f32) -> Option<PhysicsRayHit> {
        let mut best: Option<PhysicsRayHit> = None;
        let mut best_t = max_t;

        self.bvh.raycast_pruned(ray, best_t, |body_u32, cur_max_t| {
            let idx = body_u32 as usize;
            if let Some(body) = self.bodies.get(idx)
                && let Some(hit) = body
                    .collider
                    .raycast_collider(ray, body.position, body.rotation, cur_max_t)
                && hit.t < best_t
            {
                best_t = hit.t;
                best = Some(PhysicsRayHit {
                    body_index: idx,
                    entity: body.entity,
                    t: hit.t,
                    point: hit.point,
                    normal: hit.normal,
                });
            }
            best_t
        });

        for &idx in &self.infinite_bodies {
            if let Some(body) = self.bodies.get(idx)
                && let Some(hit) = body
                    .collider
                    .raycast_collider(ray, body.position, body.rotation, best_t)
                && hit.t < best_t
            {
                best_t = hit.t;
                best = Some(PhysicsRayHit {
                    body_index: idx,
                    entity: body.entity,
                    t: hit.t,
                    point: hit.point,
                    normal: hit.normal,
                });
            }
        }

        best
    }

    /// Writes simulated rigid body positions and rotations back to linked ECS [`LocalTransform`]s,
    /// preserving each entity's scale.
    pub fn sync_to_ecs(&self, world: &mut World) {
        for body in &self.bodies {
            if let Some(entity) = body.entity
                && let Some(local) = world.get_mut::<LocalTransform>(entity)
            {
                local.0.translation = body.position;
                local.0.rotation = body.rotation;
            }
        }
    }

    /// Reads ECS [`LocalTransform`]s into kinematic rigid bodies (useful for animated platforms).
    pub fn sync_kinematics_from_ecs(&mut self, world: &World) {
        for body in &mut self.bodies {
            if body.body_type == BodyType::Kinematic
                && let Some(entity) = body.entity
                && let Some(local) = world.get::<LocalTransform>(entity)
            {
                body.position = local.0.translation;
                body.rotation = local.0.rotation;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collider::ColliderShape;
    use crate::narrowphase::gjk_epa;
    use fornax_core::Pcg64;
    use fornax_ecs::{LocalTransform, World};
    use fornax_math::{Aabb, Quat, Transform, Vec3};

    #[test]
    fn sphere_falling_onto_plane_bounces_and_settles_without_tunneling() {
        let mut world = PhysicsWorld::new();
        world.add_body(RigidBody::static_plane(Vec3::Y, 0.0).with_restitution(0.0));
        let sphere_idx = world.add_body(
            RigidBody::dynamic_sphere(Vec3::new(0.0, 5.0, 0.0), 0.5, 1.0)
                .with_restitution(0.55)
                .with_damping(0.01, 0.05),
        );

        let dt = 1.0 / 60.0;
        let mut min_y = f32::INFINITY;
        let mut hit_floor = false;
        let mut bounced_up = false;
        let mut max_post_bounce_y = 0.0f32;

        for _ in 0..480 {
            world.step(dt);
            let b = &world.bodies[sphere_idx];
            assert!(b.position.is_finite(), "sphere position became NaN/Inf");
            min_y = min_y.min(b.position.y);

            if !hit_floor && b.position.y < 0.65 {
                hit_floor = true;
            }
            if hit_floor && b.linear_velocity.y > 0.5 {
                bounced_up = true;
            }
            if bounced_up {
                max_post_bounce_y = max_post_bounce_y.max(b.position.y);
            }
        }

        let final_body = &world.bodies[sphere_idx];
        assert!(hit_floor, "sphere never reached the floor");
        assert!(bounced_up, "sphere did not bounce off the floor");
        assert!(
            max_post_bounce_y > 1.2 && max_post_bounce_y < 4.5,
            "unexpected bounce peak height: {max_post_bounce_y}"
        );
        assert!(
            min_y > 0.35,
            "sphere tunneled too far into the floor: min_y={min_y}"
        );
        assert!(
            (final_body.position.y - 0.5).abs() < 0.02,
            "sphere did not settle at radius height 0.5: y={}",
            final_body.position.y
        );
        assert!(
            final_body.linear_velocity.length() < 0.05,
            "sphere did not come to rest: vel={:?}",
            final_body.linear_velocity
        );
    }

    #[test]
    fn five_box_vertical_stack_settles_cleanly_without_exploding() {
        let mut world = PhysicsWorld::new();
        assert_eq!(world.solver_iterations, 8);
        world.add_body(
            RigidBody::static_plane(Vec3::Y, 0.0)
                .with_restitution(0.0)
                .with_friction(0.7),
        );

        let half = Vec3::splat(0.5);
        let mut indices = Vec::new();
        for i in 0..5 {
            let y = 0.5 + (i as f32) * 1.005;
            let idx = world.add_body(
                RigidBody::dynamic_box(Vec3::new(0.0, y, 0.0), half, 1.0)
                    .with_restitution(0.0)
                    .with_friction(0.7),
            );
            indices.push(idx);
        }

        let dt = 1.0 / 60.0;
        for _ in 0..360 {
            world.step(dt);
        }

        for (i, &idx) in indices.iter().enumerate() {
            let b = &world.bodies[idx];
            let expected_y = 0.5 + i as f32;
            assert!(b.position.is_finite(), "box {i} exploded to NaN/Inf");
            assert!(
                (b.position.y - expected_y).abs() < 0.06,
                "box {i} drifted vertically: expected {expected_y}, got {}",
                b.position.y
            );
            assert!(
                b.position.x.abs() < 0.1 && b.position.z.abs() < 0.1,
                "box {i} slipped horizontally: {:?}",
                b.position
            );
            assert!(
                b.linear_velocity.length() < 0.1 && b.angular_velocity.length() < 0.1,
                "box {i} failed to settle: lin={:?}, ang={:?}",
                b.linear_velocity,
                b.angular_velocity
            );
            assert!(b.sleeping, "box {i} should have gone to sleep after settling");
        }
    }

    #[test]
    fn gjk_epa_detects_overlapping_rotated_boxes_and_capsules() {
        // 1. Overlapping rotated boxes.
        let box_a = ColliderShape::Box {
            half_extents: Vec3::new(1.0, 0.5, 0.75),
        };
        let box_b = ColliderShape::Box {
            half_extents: Vec3::new(0.8, 0.6, 0.8),
        };
        let pos_a = Vec3::new(0.0, 0.0, 0.0);
        let rot_a = Quat::from_euler_yxz(0.5, 0.3, -0.2);
        let pos_b = Vec3::new(1.1, 0.2, 0.1);
        let rot_b = Quat::from_euler_yxz(-0.4, 0.6, 0.25);

        let hit = gjk_epa(&box_a, pos_a, rot_a, &box_b, pos_b, rot_b)
            .expect("overlapping rotated boxes must be detected by GJK+EPA");
        assert!(hit.penetration > 0.01 && hit.penetration < 2.0);
        assert!((hit.normal.length() - 1.0).abs() < 1e-4);
        assert!(
            hit.normal.dot(pos_b - pos_a) > 0.0,
            "normal must point from A toward B: {:?}",
            hit.normal
        );

        // Separating B along +normal by penetration + epsilon must clear the overlap.
        let sep_pos_b = pos_b + hit.normal * (hit.penetration + 0.02);
        assert!(
            gjk_epa(&box_a, pos_a, rot_a, &box_b, sep_pos_b, rot_b).is_none(),
            "separating along EPA MTV did not resolve box-box overlap"
        );

        // 2. Overlapping rotated capsule vs rotated box.
        let capsule = ColliderShape::Capsule {
            radius: 0.4,
            half_height: 0.9,
        };
        let cap_pos = Vec3::new(0.85, 0.1, 0.0);
        let cap_rot = Quat::from_axis_angle(Vec3::new(0.3, 0.2, 1.0).normalize(), 0.7);
        let cap_hit = gjk_epa(&box_a, pos_a, rot_a, &capsule, cap_pos, cap_rot)
            .expect("overlapping rotated box & capsule must be detected by GJK+EPA");
        assert!(cap_hit.penetration > 0.01);
        assert!((cap_hit.normal.length() - 1.0).abs() < 1e-4);
        let sep_cap_pos = cap_pos + cap_hit.normal * (cap_hit.penetration + 0.02);
        assert!(
            gjk_epa(&box_a, pos_a, rot_a, &capsule, sep_cap_pos, cap_rot).is_none(),
            "separating along EPA MTV did not resolve box-capsule overlap"
        );

        // 3. Convex hull (octahedron) vs rotated box.
        let octahedron = ColliderShape::ConvexHull {
            vertices: vec![
                Vec3::X,
                -Vec3::X,
                Vec3::Y,
                -Vec3::Y,
                Vec3::Z,
                -Vec3::Z,
            ],
        };
        let hull_pos = Vec3::new(0.9, 0.0, 0.0);
        let hull_hit = gjk_epa(&box_a, pos_a, Quat::IDENTITY, &octahedron, hull_pos, rot_b)
            .expect("overlapping box & convex hull must be detected by GJK+EPA");
        assert!(hull_hit.penetration > 0.5);
        let sep_hull_pos = hull_pos + hull_hit.normal * (hull_hit.penetration + 0.02);
        assert!(
            gjk_epa(&box_a, pos_a, Quat::IDENTITY, &octahedron, sep_hull_pos, rot_b).is_none(),
            "separating along EPA MTV did not resolve box-hull overlap"
        );

        // 4. Clearly separated pair returns None.
        assert!(
            gjk_epa(
                &box_a,
                Vec3::ZERO,
                rot_a,
                &capsule,
                Vec3::new(5.0, 0.0, 0.0),
                cap_rot,
            )
            .is_none()
        );
    }

    #[test]
    fn dynamic_bvh_handles_1000_bodies_broadphase_and_raycast() {
        let mut rng = Pcg64::new(0xF02A_5EED);
        let mut bvh = DynamicBvh::new();
        let mut aabbs: Vec<Aabb> = Vec::with_capacity(1000);
        let mut proxies: Vec<u32> = Vec::with_capacity(1000);

        for i in 0..1000u32 {
            let cx = rng.next_f32() * 100.0 - 50.0;
            let cy = rng.next_f32() * 100.0 - 50.0;
            let cz = rng.next_f32() * 100.0 - 50.0;
            let he = Vec3::splat(0.5 + rng.next_f32() * 1.0);
            let aabb = Aabb::from_center_half_extents(Vec3::new(cx, cy, cz), he);
            let proxy = bvh.insert(i, aabb);
            aabbs.push(aabb);
            proxies.push(proxy);
        }
        assert_eq!(bvh.len(), 1000);
        bvh.validate();

        // Move 250 bodies and verify incremental updates preserve invariants.
        for i in 0..250usize {
            let delta = Vec3::new(
                rng.next_f32() * 4.0 - 2.0,
                rng.next_f32() * 4.0 - 2.0,
                rng.next_f32() * 4.0 - 2.0,
            );
            aabbs[i] = Aabb::new(aabbs[i].min + delta, aabbs[i].max + delta);
            bvh.update(proxies[i], aabbs[i], delta);
        }
        bvh.validate();

        // Compare BVH broadphase pairs against brute-force tight AABB overlaps.
        let mut bvh_pairs = Vec::new();
        bvh.query_pairs(&mut bvh_pairs);
        bvh_pairs.sort_unstable();
        let before_dedup = bvh_pairs.len();
        bvh_pairs.dedup();
        assert_eq!(before_dedup, bvh_pairs.len(), "BVH emitted duplicate pairs");

        let mut brute_pairs = Vec::new();
        for i in 0..aabbs.len() {
            for j in (i + 1)..aabbs.len() {
                if aabbs[i].intersects(&aabbs[j]) {
                    brute_pairs.push((i as u32, j as u32));
                }
            }
        }
        // Every true tight overlap must be a subset of the fat-AABB BVH candidate pairs.
        for pair in &brute_pairs {
            assert!(
                bvh_pairs.binary_search(pair).is_ok(),
                "BVH missed overlapping pair {pair:?}"
            );
        }

        // Verify BVH raycast finds every tight AABB hit by the ray.
        let ray = Ray::new(Vec3::new(-60.0, 0.0, 0.0), Vec3::new(1.0, 0.15, -0.1));
        let max_t = 150.0;
        let mut bvh_ray_hits = Vec::new();
        bvh.raycast(&ray, max_t, &mut bvh_ray_hits);
        bvh_ray_hits.sort_unstable();

        for (i, aabb) in aabbs.iter().enumerate() {
            if ray.intersect_aabb(aabb, max_t).is_some() {
                assert!(
                    bvh_ray_hits.binary_search(&(i as u32)).is_ok(),
                    "BVH raycast missed body {i}"
                );
            }
        }

        // Remove 200 bodies and re-validate.
        for &proxy in &proxies[..200] {
            bvh.remove(proxy);
        }
        assert_eq!(bvh.len(), 800);
        bvh.validate();
    }

    #[test]
    fn distance_joint_maintains_rest_length_in_pendulum() {
        let mut world = PhysicsWorld::new();
        let anchor = world.add_body(RigidBody::static_sphere(Vec3::new(0.0, 5.0, 0.0), 0.1));
        let bob = world.add_body(RigidBody::dynamic_sphere(Vec3::new(2.0, 5.0, 0.0), 0.25, 1.0));
        world.add_joint(DistanceJoint::new(anchor, bob, Vec3::ZERO, Vec3::ZERO, 2.0));

        let dt = 1.0 / 60.0;
        for _ in 0..180 {
            world.step(dt);
            let dist = world.bodies[anchor]
                .position
                .distance(world.bodies[bob].position);
            assert!(
                (dist - 2.0).abs() < 0.02,
                "pendulum distance drifted from 2.0: {dist}"
            );
        }
        // Bob should have swung below the pivot.
        assert!(world.bodies[bob].position.y < 4.5);
    }

    #[test]
    fn raycast_and_ecs_sync_work_across_all_shapes() {
        let mut ecs = World::new();
        let entity = ecs.spawn_1(LocalTransform(
            Transform::from_xyz(0.0, 4.0, 0.0).with_scale(Vec3::splat(2.5)),
        ));

        let mut phys = PhysicsWorld::new();
        phys.add_body(RigidBody::static_plane(Vec3::Y, 0.0));
        let body_idx = phys.add_body(
            RigidBody::dynamic_box(Vec3::new(0.0, 4.0, 0.0), Vec3::splat(0.5), 1.0)
                .with_entity(entity),
        );
        let hull_idx = phys.add_body(
            RigidBody::dynamic_convex_hull(
                Vec3::new(4.0, 2.0, 0.0),
                vec![
                    Vec3::X,
                    -Vec3::X,
                    Vec3::Y,
                    -Vec3::Y,
                    Vec3::Z,
                    -Vec3::Z,
                ],
                1.0,
            )
            .with_rotation(Quat::from_rotation_y(0.4)),
        );

        // Raycast hits box before falling.
        let hit_box = phys
            .raycast(&Ray::new(Vec3::new(0.0, 4.0, 5.0), Vec3::NEG_Z), 20.0)
            .expect("raycast should hit dynamic box");
        assert_eq!(hit_box.body_index, body_idx);
        assert_eq!(hit_box.entity, Some(entity));
        assert!((hit_box.t - 4.5).abs() < 1e-3);

        // Raycast hits rotated convex hull.
        let hit_hull = phys
            .raycast(&Ray::new(Vec3::new(4.0, 2.0, 5.0), Vec3::NEG_Z), 20.0)
            .expect("raycast should hit convex hull");
        assert_eq!(hit_hull.body_index, hull_idx);
        assert!(hit_hull.t > 3.5 && hit_hull.t < 4.5);

        // Step physics and sync back to ECS, verifying scale preservation.
        for _ in 0..30 {
            phys.step(1.0 / 60.0);
        }
        phys.sync_to_ecs(&mut ecs);

        let synced = ecs.get::<LocalTransform>(entity).unwrap();
        assert_eq!(synced.0.translation, phys.bodies[body_idx].position);
        assert_eq!(synced.0.rotation, phys.bodies[body_idx].rotation);
        assert_eq!(synced.0.scale, Vec3::splat(2.5));
        assert!(synced.0.translation.y < 3.5);
    }

    #[test]
    fn collider_support_aabb_and_inertia_tensors_are_accurate() {
        let sphere = ColliderShape::Sphere { radius: 2.0 };
        let s_sup = sphere.support(Vec3::new(3.0, 4.0, 0.0));
        assert!((s_sup - Vec3::new(1.2, 1.6, 0.0)).length() < 1e-5);
        let s_i = sphere.compute_inertia_tensor(5.0);
        // 2/5 * 5 * 4 = 8.0
        assert!((s_i.x - 8.0).abs() < 1e-4 && (s_i.y - 8.0).abs() < 1e-4);

        let bx = ColliderShape::Box {
            half_extents: Vec3::new(1.0, 2.0, 3.0),
        };
        let b_sup = bx.support(Vec3::new(-0.1, 0.5, -2.0));
        assert_eq!(b_sup, Vec3::new(-1.0, 2.0, -3.0));
        let b_i = bx.compute_inertia_tensor(3.0);
        // factor = 3/3 = 1 -> Ix = 4+9=13, Iy = 1+9=10, Iz = 1+4=5
        assert!((b_i - Vec3::new(13.0, 10.0, 5.0)).length() < 1e-4);

        // Capsule with half_height == 0 reduces exactly to a sphere.
        let deg_cap = ColliderShape::Capsule {
            radius: 2.0,
            half_height: 0.0,
        };
        let cap_i = deg_cap.compute_inertia_tensor(5.0);
        assert!((cap_i - s_i).length() < 1e-4);

        // Rotated box world AABB matches exact transformed corners.
        let rot = Quat::from_rotation_z(fornax_math::FRAC_PI_2 * 0.5); // 45 deg
        let aabb = bx.compute_world_aabb(Vec3::new(10.0, 0.0, 0.0), rot);
        let expected_half_xy = (1.0 + 2.0) * core::f32::consts::FRAC_1_SQRT_2;
        assert!((aabb.half_extents().x - expected_half_xy).abs() < 1e-4);
        assert!((aabb.half_extents().y - expected_half_xy).abs() < 1e-4);
        assert!((aabb.half_extents().z - 3.0).abs() < 1e-4);
    }

    #[test]
    fn analytical_narrowphase_and_body_impulses() {
        let mut body = RigidBody::dynamic_box(Vec3::ZERO, Vec3::new(1.0, 0.5, 0.5), 2.0)
            .with_rotation(Quat::from_rotation_y(0.7));
        body.apply_impulse_at_point(Vec3::new(0.0, 4.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        assert!((body.linear_velocity - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5);
        assert!(body.angular_velocity.length() > 0.5);

        let mut contacts = Vec::new();

        // Sphere-Box exterior & interior.
        let sph = ColliderShape::Sphere { radius: 0.5 };
        let bx = ColliderShape::Box {
            half_extents: Vec3::splat(1.0),
        };
        collide_shapes(
            &sph,
            Vec3::new(1.3, 0.0, 0.0),
            Quat::IDENTITY,
            &bx,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut contacts,
        );
        assert_eq!(contacts.len(), 1);
        assert!((contacts[0].penetration - 0.2).abs() < 1e-4);
        assert!(contacts[0].normal.x < -0.99); // A(sphere at +1.3) -> B(box at 0) is -X.

        contacts.clear();
        collide_shapes(
            &sph,
            Vec3::new(0.2, 0.0, 0.0),
            Quat::IDENTITY,
            &bx,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut contacts,
        );
        assert_eq!(contacts.len(), 1);
        assert!(contacts[0].penetration > 1.0);

        // Capsule-Plane horizontal (2 contacts).
        contacts.clear();
        let cap = ColliderShape::Capsule {
            radius: 0.5,
            half_height: 1.0,
        };
        let plane = ColliderShape::Plane {
            normal: Vec3::Y,
            distance: 0.0,
        };
        collide_shapes(
            &cap,
            Vec3::new(0.0, 0.4, 0.0),
            Quat::from_rotation_z(fornax_math::FRAC_PI_2),
            &plane,
            Vec3::ZERO,
            Quat::IDENTITY,
            &mut contacts,
        );
        assert_eq!(contacts.len(), 2);
        assert!((contacts[0].penetration - 0.1).abs() < 1e-4);

        // GJK+EPA handles identical coincident centers cleanly.
        let hit = gjk_epa(&bx, Vec3::ZERO, Quat::IDENTITY, &bx, Vec3::ZERO, Quat::IDENTITY)
            .expect("coincident boxes must produce a valid EPA contact");
        assert!((hit.penetration - 2.0).abs() < 1e-3);

        // Raycast against rotated capsule & tilted plane.
        let cap_ray = Ray::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, -1.0, 0.0));
        let cap_hit = cap
            .raycast_collider(
                &cap_ray,
                Vec3::ZERO,
                Quat::from_rotation_z(fornax_math::FRAC_PI_2),
                10.0,
            )
            .expect("downward ray must hit horizontal capsule");
        assert!((cap_hit.t - 4.5).abs() < 1e-3);
        assert!(cap_hit.normal.y > 0.99);

        let plane_hit = plane
            .raycast_collider(&cap_ray, Vec3::ZERO, Quat::IDENTITY, 10.0)
            .expect("downward ray must hit horizontal plane");
        assert!((plane_hit.t - 5.0).abs() < 1e-4);
        assert!(plane_hit.normal.y > 0.99);
    }

    #[test]
    fn public_types_implement_serde() {
        fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
        assert_serde::<ColliderShape>();
        assert_serde::<BodyType>();
        assert_serde::<RigidBody>();
        assert_serde::<DistanceJoint>();
    }
}
