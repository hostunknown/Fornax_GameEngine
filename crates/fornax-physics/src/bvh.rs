use fornax_math::{Aabb, Ray, Vec3};

const NULL_NODE: u32 = u32::MAX;
const DEFAULT_FAT_MARGIN: f32 = 0.1;
const DISPLACEMENT_MULTIPLIER: f32 = 2.0;

#[derive(Clone, Debug)]
struct BvhNode {
    aabb: Aabb,
    user_data: u32,
    parent: u32,
    left: u32,
    right: u32,
    /// `0` for leaf, `> 0` for internal node, `-1` for freed slot.
    height: i32,
}

impl BvhNode {
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        self.left == NULL_NODE
    }

    #[inline(always)]
    fn is_free(&self) -> bool {
        self.height < 0
    }
}

/// Dynamic AABB Tree with fat bounding boxes, Surface Area Heuristic (SAH) insertion,
/// AVL height balancing, incremental updates, broadphase pair queries, and raycasting.
#[derive(Clone, Debug)]
pub struct DynamicBvh {
    nodes: Vec<BvhNode>,
    free_list: Vec<u32>,
    root: u32,
    leaf_count: usize,
    fat_margin: f32,
}

impl Default for DynamicBvh {
    fn default() -> Self {
        Self::new()
    }
}

impl DynamicBvh {
    /// Creates an empty BVH with default fat AABB margin (`0.1`).
    pub fn new() -> Self {
        Self::with_margin(DEFAULT_FAT_MARGIN)
    }

    /// Creates an empty BVH with a custom fat AABB expansion margin.
    pub fn with_margin(fat_margin: f32) -> Self {
        Self {
            nodes: Vec::new(),
            free_list: Vec::new(),
            root: NULL_NODE,
            leaf_count: 0,
            fat_margin: fat_margin.max(0.0),
        }
    }

    /// Number of active leaf proxies currently stored in the tree.
    #[inline]
    pub fn len(&self) -> usize {
        self.leaf_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.leaf_count == 0
    }

    /// Removes all nodes and resets the tree.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        self.root = NULL_NODE;
        self.leaf_count = 0;
    }

    /// Returns the stored fat AABB for an active proxy id.
    #[inline]
    pub fn fat_aabb(&self, proxy_id: u32) -> Option<Aabb> {
        let node = self.nodes.get(proxy_id as usize)?;
        if node.is_free() || !node.is_leaf() {
            return None;
        }
        Some(node.aabb)
    }

    fn alloc_node(&mut self, aabb: Aabb, user_data: u32, height: i32) -> u32 {
        if let Some(id) = self.free_list.pop() {
            self.nodes[id as usize] = BvhNode {
                aabb,
                user_data,
                parent: NULL_NODE,
                left: NULL_NODE,
                right: NULL_NODE,
                height,
            };
            id
        } else {
            let id = self.nodes.len() as u32;
            self.nodes.push(BvhNode {
                aabb,
                user_data,
                parent: NULL_NODE,
                left: NULL_NODE,
                right: NULL_NODE,
                height,
            });
            id
        }
    }

    fn free_node(&mut self, id: u32) {
        let node = &mut self.nodes[id as usize];
        node.parent = NULL_NODE;
        node.left = NULL_NODE;
        node.right = NULL_NODE;
        node.height = -1;
        self.free_list.push(id);
    }

    /// Inserts a leaf with `user_data` and `tight_aabb` (fattened internally), returning its proxy id.
    pub fn insert(&mut self, user_data: u32, tight_aabb: Aabb) -> u32 {
        let fat_aabb = tight_aabb.expand(self.fat_margin);
        let leaf = self.alloc_node(fat_aabb, user_data, 0);
        self.insert_leaf(leaf);
        self.leaf_count += 1;
        leaf
    }

    /// Removes a previously inserted leaf proxy in O(log N).
    pub fn remove(&mut self, proxy_id: u32) {
        let Some(node) = self.nodes.get(proxy_id as usize) else {
            return;
        };
        if node.is_free() || !node.is_leaf() {
            return;
        }
        self.remove_leaf(proxy_id);
        self.free_node(proxy_id);
        self.leaf_count = self.leaf_count.saturating_sub(1);
    }

    /// Incrementally updates a leaf proxy. Returns `true` if the leaf left its fat AABB and was reinserted.
    pub fn update(&mut self, proxy_id: u32, tight_aabb: Aabb, displacement: Vec3) -> bool {
        let Some(node) = self.nodes.get(proxy_id as usize) else {
            return false;
        };
        if node.is_free() || !node.is_leaf() {
            return false;
        }

        // Fast path: tight AABB still fits inside the existing fat AABB.
        if node.aabb.contains_aabb(&tight_aabb) {
            // Only reinsert if the fat AABB has grown way too large relative to the tight AABB.
            let huge = tight_aabb.expand(self.fat_margin * 4.0);
            if huge.contains_aabb(&node.aabb) {
                return false;
            }
        }

        self.remove_leaf(proxy_id);

        let mut fat = tight_aabb.expand(self.fat_margin);
        let d = displacement * DISPLACEMENT_MULTIPLIER;
        if d.x < 0.0 {
            fat.min.x += d.x;
        } else {
            fat.max.x += d.x;
        }
        if d.y < 0.0 {
            fat.min.y += d.y;
        } else {
            fat.max.y += d.y;
        }
        if d.z < 0.0 {
            fat.min.z += d.z;
        } else {
            fat.max.z += d.z;
        }

        self.nodes[proxy_id as usize].aabb = fat;
        self.insert_leaf(proxy_id);
        true
    }

    /// Finds the optimal sibling node using branch-and-bound Surface Area Heuristic (SAH).
    fn find_best_sibling(&self, leaf_aabb: &Aabb) -> u32 {
        let root = self.root;
        let leaf_area = leaf_aabb.surface_area();
        let mut best_sibling = root;
        let mut best_cost = self.nodes[root as usize].aabb.merge(leaf_aabb).surface_area();

        // Stack of (node_idx, inherited_cost).
        let mut stack: Vec<(u32, f32)> = Vec::with_capacity(64);
        stack.push((root, 0.0));

        while let Some((idx, inherited_cost)) = stack.pop() {
            if inherited_cost + leaf_area >= best_cost {
                continue;
            }
            let node = &self.nodes[idx as usize];
            let combined_area = node.aabb.merge(leaf_aabb).surface_area();
            let total_cost = inherited_cost + combined_area;
            if total_cost < best_cost {
                best_cost = total_cost;
                best_sibling = idx;
            }

            if !node.is_leaf() {
                let delta_area = combined_area - node.aabb.surface_area();
                let child_inherited = inherited_cost + delta_area;
                if child_inherited + leaf_area < best_cost {
                    let left = node.left;
                    let right = node.right;
                    let left_cost = self.nodes[left as usize].aabb.merge(leaf_aabb).surface_area();
                    let right_cost = self.nodes[right as usize].aabb.merge(leaf_aabb).surface_area();
                    // Push more expensive child first so cheaper child is explored first (LIFO).
                    if left_cost < right_cost {
                        stack.push((right, child_inherited));
                        stack.push((left, child_inherited));
                    } else {
                        stack.push((left, child_inherited));
                        stack.push((right, child_inherited));
                    }
                }
            }
        }

        best_sibling
    }

    fn insert_leaf(&mut self, leaf: u32) {
        if self.root == NULL_NODE {
            self.root = leaf;
            self.nodes[leaf as usize].parent = NULL_NODE;
            return;
        }

        let leaf_aabb = self.nodes[leaf as usize].aabb;
        let sibling = self.find_best_sibling(&leaf_aabb);

        let old_parent = self.nodes[sibling as usize].parent;
        let new_aabb = leaf_aabb.merge(&self.nodes[sibling as usize].aabb);
        let new_height = self.nodes[sibling as usize].height + 1;
        let new_parent = self.alloc_node(new_aabb, u32::MAX, new_height);

        self.nodes[new_parent as usize].parent = old_parent;
        self.nodes[new_parent as usize].left = sibling;
        self.nodes[new_parent as usize].right = leaf;
        self.nodes[sibling as usize].parent = new_parent;
        self.nodes[leaf as usize].parent = new_parent;

        if old_parent != NULL_NODE {
            if self.nodes[old_parent as usize].left == sibling {
                self.nodes[old_parent as usize].left = new_parent;
            } else {
                self.nodes[old_parent as usize].right = new_parent;
            }
        } else {
            self.root = new_parent;
        }

        self.refit_and_balance(self.nodes[leaf as usize].parent);
    }

    fn remove_leaf(&mut self, leaf: u32) {
        if leaf == self.root {
            self.root = NULL_NODE;
            return;
        }

        let parent = self.nodes[leaf as usize].parent;
        let grand_parent = self.nodes[parent as usize].parent;
        let sibling = if self.nodes[parent as usize].left == leaf {
            self.nodes[parent as usize].right
        } else {
            self.nodes[parent as usize].left
        };

        if grand_parent != NULL_NODE {
            if self.nodes[grand_parent as usize].left == parent {
                self.nodes[grand_parent as usize].left = sibling;
            } else {
                self.nodes[grand_parent as usize].right = sibling;
            }
            self.nodes[sibling as usize].parent = grand_parent;
            self.free_node(parent);
            self.refit_and_balance(grand_parent);
        } else {
            self.root = sibling;
            self.nodes[sibling as usize].parent = NULL_NODE;
            self.free_node(parent);
        }

        self.nodes[leaf as usize].parent = NULL_NODE;
    }

    fn refit_and_balance(&mut self, mut index: u32) {
        while index != NULL_NODE {
            index = self.balance(index);
            let left = self.nodes[index as usize].left;
            let right = self.nodes[index as usize].right;
            self.nodes[index as usize].height =
                1 + self.nodes[left as usize].height.max(self.nodes[right as usize].height);
            self.nodes[index as usize].aabb =
                self.nodes[left as usize].aabb.merge(&self.nodes[right as usize].aabb);
            index = self.nodes[index as usize].parent;
        }
    }

    /// Performs an AVL tree rotation when child heights differ by more than 1.
    fn balance(&mut self, i_a: u32) -> u32 {
        let a = &self.nodes[i_a as usize];
        if a.is_leaf() || a.height < 2 {
            return i_a;
        }

        let i_b = a.left;
        let i_c = a.right;
        let balance = self.nodes[i_c as usize].height - self.nodes[i_b as usize].height;

        // Rotate C up.
        if balance > 1 {
            let i_f = self.nodes[i_c as usize].left;
            let i_g = self.nodes[i_c as usize].right;
            let a_parent = self.nodes[i_a as usize].parent;

            self.nodes[i_c as usize].left = i_a;
            self.nodes[i_c as usize].parent = a_parent;
            self.nodes[i_a as usize].parent = i_c;

            if a_parent != NULL_NODE {
                if self.nodes[a_parent as usize].left == i_a {
                    self.nodes[a_parent as usize].left = i_c;
                } else {
                    self.nodes[a_parent as usize].right = i_c;
                }
            } else {
                self.root = i_c;
            }

            if self.nodes[i_f as usize].height > self.nodes[i_g as usize].height {
                self.nodes[i_c as usize].right = i_f;
                self.nodes[i_a as usize].right = i_g;
                self.nodes[i_g as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_b as usize].aabb.merge(&self.nodes[i_g as usize].aabb);
                self.nodes[i_c as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(&self.nodes[i_f as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_b as usize].height.max(self.nodes[i_g as usize].height);
                self.nodes[i_c as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_f as usize].height);
            } else {
                self.nodes[i_c as usize].right = i_g;
                self.nodes[i_a as usize].right = i_f;
                self.nodes[i_f as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_b as usize].aabb.merge(&self.nodes[i_f as usize].aabb);
                self.nodes[i_c as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(&self.nodes[i_g as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_b as usize].height.max(self.nodes[i_f as usize].height);
                self.nodes[i_c as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_g as usize].height);
            }
            return i_c;
        }

        // Rotate B up.
        if balance < -1 {
            let i_d = self.nodes[i_b as usize].left;
            let i_e = self.nodes[i_b as usize].right;
            let a_parent = self.nodes[i_a as usize].parent;

            self.nodes[i_b as usize].left = i_a;
            self.nodes[i_b as usize].parent = a_parent;
            self.nodes[i_a as usize].parent = i_b;

            if a_parent != NULL_NODE {
                if self.nodes[a_parent as usize].left == i_a {
                    self.nodes[a_parent as usize].left = i_b;
                } else {
                    self.nodes[a_parent as usize].right = i_b;
                }
            } else {
                self.root = i_b;
            }

            if self.nodes[i_d as usize].height > self.nodes[i_e as usize].height {
                self.nodes[i_b as usize].right = i_d;
                self.nodes[i_a as usize].left = i_e;
                self.nodes[i_e as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_c as usize].aabb.merge(&self.nodes[i_e as usize].aabb);
                self.nodes[i_b as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(&self.nodes[i_d as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_c as usize].height.max(self.nodes[i_e as usize].height);
                self.nodes[i_b as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_d as usize].height);
            } else {
                self.nodes[i_b as usize].right = i_e;
                self.nodes[i_a as usize].left = i_d;
                self.nodes[i_d as usize].parent = i_a;
                self.nodes[i_a as usize].aabb =
                    self.nodes[i_c as usize].aabb.merge(&self.nodes[i_d as usize].aabb);
                self.nodes[i_b as usize].aabb =
                    self.nodes[i_a as usize].aabb.merge(&self.nodes[i_e as usize].aabb);
                self.nodes[i_a as usize].height =
                    1 + self.nodes[i_c as usize].height.max(self.nodes[i_d as usize].height);
                self.nodes[i_b as usize].height =
                    1 + self.nodes[i_a as usize].height.max(self.nodes[i_e as usize].height);
            }
            return i_b;
        }

        i_a
    }

    /// Appends `user_data` of every leaf whose fat AABB overlaps `aabb`.
    pub fn query_aabb(&self, aabb: &Aabb, out: &mut Vec<u32>) {
        if self.root == NULL_NODE {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(self.root);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if !node.aabb.intersects(aabb) {
                continue;
            }
            if node.is_leaf() {
                out.push(node.user_data);
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }

    /// Collects all unique overlapping leaf `user_data` pairs `(a, b)` (with `a < b` when distinct).
    pub fn query_pairs(&self, out: &mut Vec<(u32, u32)>) {
        if self.root == NULL_NODE || self.leaf_count < 2 {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        for (leaf_idx, node) in self.nodes.iter().enumerate() {
            if node.is_free() || !node.is_leaf() {
                continue;
            }
            let leaf_id = leaf_idx as u32;
            let leaf_aabb = node.aabb;
            let leaf_data = node.user_data;

            stack.clear();
            stack.push(self.root);
            while let Some(idx) = stack.pop() {
                let other = &self.nodes[idx as usize];
                if !other.aabb.intersects(&leaf_aabb) {
                    continue;
                }
                if other.is_leaf() {
                    if leaf_id < idx {
                        let a = leaf_data;
                        let b = other.user_data;
                        if a <= b {
                            out.push((a, b));
                        } else {
                            out.push((b, a));
                        }
                    }
                } else {
                    stack.push(other.left);
                    stack.push(other.right);
                }
            }
        }
    }

    /// Appends `user_data` of every leaf whose fat AABB is intersected by `ray` within `[0, max_t]`.
    pub fn raycast(&self, ray: &Ray, max_t: f32, out: &mut Vec<u32>) {
        if self.root == NULL_NODE || max_t < 0.0 {
            return;
        }
        let mut stack = Vec::with_capacity(64);
        stack.push(self.root);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            if ray.intersect_aabb(&node.aabb, max_t).is_none() {
                continue;
            }
            if node.is_leaf() {
                out.push(node.user_data);
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }

    /// Distance-ordered BVH raycast that dynamically shrinks `max_t` via `visitor(user_data, current_max_t) -> new_max_t`.
    pub fn raycast_pruned<F>(&self, ray: &Ray, mut max_t: f32, mut visitor: F)
    where
        F: FnMut(u32, f32) -> f32,
    {
        if self.root == NULL_NODE || max_t < 0.0 {
            return;
        }
        let Some(root_t) = ray.intersect_aabb(&self.nodes[self.root as usize].aabb, max_t) else {
            return;
        };
        let mut stack: Vec<(u32, f32)> = Vec::with_capacity(64);
        stack.push((self.root, root_t));

        while let Some((idx, t_box)) = stack.pop() {
            if t_box > max_t {
                continue;
            }
            let node = &self.nodes[idx as usize];
            if node.is_leaf() {
                max_t = visitor(node.user_data, max_t).min(max_t);
            } else {
                let left = node.left;
                let right = node.right;
                let tl = ray.intersect_aabb(&self.nodes[left as usize].aabb, max_t);
                let tr = ray.intersect_aabb(&self.nodes[right as usize].aabb, max_t);
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        // Push farther child first so nearer child is popped first.
                        if a < b {
                            stack.push((right, b));
                            stack.push((left, a));
                        } else {
                            stack.push((left, a));
                            stack.push((right, b));
                        }
                    }
                    (Some(a), None) => stack.push((left, a)),
                    (None, Some(b)) => stack.push((right, b)),
                    (None, None) => {}
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn validate(&self) {
        if self.root == NULL_NODE {
            assert_eq!(self.leaf_count, 0);
            return;
        }
        assert_eq!(self.nodes[self.root as usize].parent, NULL_NODE);
        let mut counted_leaves = 0usize;
        let mut stack = vec![self.root];
        while let Some(idx) = stack.pop() {
            let n = &self.nodes[idx as usize];
            assert!(!n.is_free());
            if n.is_leaf() {
                assert_eq!(n.height, 0);
                assert_eq!(n.right, NULL_NODE);
                counted_leaves += 1;
            } else {
                let l = &self.nodes[n.left as usize];
                let r = &self.nodes[n.right as usize];
                assert_eq!(l.parent, idx);
                assert_eq!(r.parent, idx);
                assert_eq!(n.height, 1 + l.height.max(r.height));
                assert!(n.aabb.contains_aabb(&l.aabb));
                assert!(n.aabb.contains_aabb(&r.aabb));
                stack.push(n.left);
                stack.push(n.right);
            }
        }
        assert_eq!(counted_leaves, self.leaf_count);
    }
}
