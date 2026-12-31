use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ResourceId(pub usize);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct PassId(pub usize);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PassKind {
    Compute,
    Graphics,
    Transfer,
}

#[derive(Clone, Debug)]
pub struct PassNode {
    pub id: PassId,
    pub name: &'static str,
    pub kind: PassKind,
    pub reads: Vec<ResourceId>,
    pub writes: Vec<ResourceId>,
    pub has_side_effects: bool,
}

#[derive(Clone, Debug)]
pub struct ResourceLifetime {
    pub resource: ResourceId,
    pub name: &'static str,
    pub first_use: usize,
    pub last_use: usize,
}

/// Compiled, topologically ordered & dead-pass-culled Render Graph execution plan.
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    pub ordered_passes: Vec<PassNode>,
    pub lifetimes: Vec<ResourceLifetime>,
    pub culled_pass_count: usize,
}

/// Declarative DAG Render Graph that orders GPU passes automatically from resource reads/writes
/// and strips unused passes before command encoding.
#[derive(Default)]
pub struct RenderGraph {
    resources: Vec<&'static str>,
    passes: Vec<PassNode>,
}

impl RenderGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_resource(&mut self, name: &'static str) -> ResourceId {
        let id = ResourceId(self.resources.len());
        self.resources.push(name);
        id
    }

    pub fn add_pass(
        &mut self,
        name: &'static str,
        kind: PassKind,
        reads: &[ResourceId],
        writes: &[ResourceId],
        has_side_effects: bool,
    ) -> PassId {
        let id = PassId(self.passes.len());
        self.passes.push(PassNode {
            id,
            name,
            kind,
            reads: reads.to_vec(),
            writes: writes.to_vec(),
            has_side_effects,
        });
        id
    }

    /// Compiles the DAG: finds reachable passes feeding external/side-effect sinks,
    /// topologically sorts them, and computes transient resource lifetimes for aliasing.
    pub fn compile(&self) -> Result<CompiledGraph, String> {
        let n = self.passes.len();
        let mut last_writer: HashMap<ResourceId, usize> = HashMap::new();
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (p_idx, pass) in self.passes.iter().enumerate() {
            for &r in &pass.reads {
                if let Some(&writer) = last_writer.get(&r)
                    && writer != p_idx
                    && !deps[p_idx].contains(&writer)
                {
                    deps[p_idx].push(writer);
                    dependents[writer].push(p_idx);
                }
            }
            for &w in &pass.writes {
                if let Some(&prev_w) = last_writer.get(&w)
                    && prev_w != p_idx
                    && !deps[p_idx].contains(&prev_w)
                {
                    deps[p_idx].push(prev_w);
                    dependents[prev_w].push(p_idx);
                }
                last_writer.insert(w, p_idx);
            }
        }

        // Backward reachability from passes with side effects (e.g., Present / Capture / Writeback)
        let mut live = vec![false; n];
        let mut stack: Vec<usize> = self
            .passes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.has_side_effects)
            .map(|(i, _)| i)
            .collect();
        while let Some(u) = stack.pop() {
            if live[u] {
                continue;
            }
            live[u] = true;
            for &d in &deps[u] {
                if !live[d] {
                    stack.push(d);
                }
            }
        }

        // Kahn topological sort over live passes
        let mut in_deg = vec![0usize; n];
        for i in 0..n {
            if !live[i] {
                continue;
            }
            for &d in &deps[i] {
                if live[d] {
                    in_deg[i] += 1;
                }
            }
        }

        let mut q = VecDeque::new();
        for i in 0..n {
            if live[i] && in_deg[i] == 0 {
                q.push_back(i);
            }
        }

        let mut order = Vec::new();
        while let Some(u) = q.pop_front() {
            order.push(u);
            for &v in &dependents[u] {
                if live[v] {
                    in_deg[v] -= 1;
                    if in_deg[v] == 0 {
                        q.push_back(v);
                    }
                }
            }
        }

        let live_count = live.iter().filter(|&&b| b).count();
        if order.len() != live_count {
            return Err("RenderGraph contains a cyclic resource dependency".into());
        }

        let ordered_passes: Vec<PassNode> = order.iter().map(|&i| self.passes[i].clone()).collect();

        // Compute transient resource lifetimes across ordered execution indices
        let mut lifetimes_map: HashMap<ResourceId, (usize, usize)> = HashMap::new();
        for (step, pass) in ordered_passes.iter().enumerate() {
            let mut touched = HashSet::new();
            for &r in pass.reads.iter().chain(pass.writes.iter()) {
                touched.insert(r);
            }
            for r in touched {
                lifetimes_map
                    .entry(r)
                    .and_modify(|(first, last)| {
                        *first = (*first).min(step);
                        *last = (*last).max(step);
                    })
                    .or_insert((step, step));
            }
        }

        let mut lifetimes: Vec<ResourceLifetime> = lifetimes_map
            .into_iter()
            .map(|(res, (first_use, last_use))| ResourceLifetime {
                resource: res,
                name: self.resources[res.0],
                first_use,
                last_use,
            })
            .collect();
        lifetimes.sort_by_key(|l| l.first_use);

        Ok(CompiledGraph {
            ordered_passes,
            lifetimes,
            culled_pass_count: n - live_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_graph_toposort_and_dead_pass_culling() {
        let mut g = RenderGraph::new();
        let indirect = g.add_resource("indirect_args");
        let gbuf = g.add_resource("gbuffer");
        let unused_buf = g.add_resource("unused");
        let hdr = g.add_resource("hdr");
        let swapchain = g.add_resource("swapchain");

        g.add_pass("cull", PassKind::Compute, &[], &[indirect], false);
        g.add_pass("dead_pass", PassKind::Compute, &[], &[unused_buf], false);
        g.add_pass("gbuffer", PassKind::Graphics, &[indirect], &[gbuf], false);
        g.add_pass("lighting", PassKind::Graphics, &[gbuf], &[hdr], false);
        g.add_pass("tonemap_present", PassKind::Graphics, &[hdr], &[swapchain], true);

        let compiled = g.compile().unwrap();
        assert_eq!(compiled.culled_pass_count, 1);
        let names: Vec<&str> = compiled.ordered_passes.iter().map(|p| p.name).collect();
        assert_eq!(names, vec!["cull", "gbuffer", "lighting", "tonemap_present"]);
    }
}
