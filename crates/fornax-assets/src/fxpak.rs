use std::collections::HashMap;

const MAGIC: &[u8; 4] = b"FXPK";
const VERSION: u32 = 1;

/// Lightweight binary `.fxpak` asset archive supporting O(1) named blob lookup.
#[derive(Default, Debug)]
pub struct FxPak {
    entries: HashMap<String, Vec<u8>>,
}

impl FxPak {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.entries.insert(name.into(), bytes);
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.entries.get(name).map(|v| v.as_slice())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (name, data) in &self.entries {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[0..4] != MAGIC {
            return Err("invalid FXPK header".into());
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != VERSION {
            return Err(format!("unsupported FXPK version {ver}"));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut cursor = 12usize;
        let mut entries = HashMap::with_capacity(count);
        for _ in 0..count {
            if cursor + 4 > bytes.len() {
                return Err("truncated FXPK name length".into());
            }
            let nlen = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if cursor + nlen + 8 > bytes.len() {
                return Err("truncated FXPK entry".into());
            }
            let name = String::from_utf8(bytes[cursor..cursor + nlen].to_vec())
                .map_err(|_| "invalid UTF-8 asset name")?;
            cursor += nlen;
            let dlen = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap()) as usize;
            cursor += 8;
            if cursor + dlen > bytes.len() {
                return Err("truncated FXPK payload".into());
            }
            entries.insert(name, bytes[cursor..cursor + dlen].to_vec());
            cursor += dlen;
        }
        Ok(Self { entries })
    }
}

#[cfg(test)]
mod tests {
    use crate::procedural::{create_terrain, create_torus_knot, create_uv_sphere};
    use crate::{FxPak, ProceduralTextureSet, MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES};

    #[test]
    fn meshlet_baking_procedural_assets_and_fxpak() {
        let knot = create_torus_knot(2.0, 3.0, 1.5, 0.35, 96, 20);
        assert!(knot.triangle_count() > 3000);
        assert!(!knot.meshlets.is_empty());
        let mut total_tris = 0usize;
        for m in &knot.meshlets {
            assert!(m.vertex_count as usize <= MAX_MESHLET_VERTICES);
            assert!(m.triangle_count as usize <= MAX_MESHLET_TRIANGLES);
            assert!(m.bounds_radius > 0.0);
            total_tris += m.triangle_count as usize;
        }
        assert_eq!(total_tris, knot.triangle_count());
        assert_eq!(knot.meshlet_indices.len(), knot.indices.len());

        let sphere = create_uv_sphere(1.0, 32, 16);
        assert!(!sphere.meshlets.is_empty());
        let terrain = create_terrain(64.0, 32, 6.0);
        assert_eq!(terrain.triangle_count(), 32 * 32 * 2);

        let tex = ProceduralTextureSet::studio_grid(64);
        assert_eq!(tex.albedo.rgba8.len(), 64 * 64 * 4);
        assert_eq!(tex.normal.rgba8.len(), 64 * 64 * 4);

        let mut pak = FxPak::new();
        pak.insert("mesh/hero", vec![1, 2, 3, 4, 5]);
        pak.insert("shader/pbr", b"fn main() {}".to_vec());
        let bytes = pak.encode();
        let decoded = FxPak::decode(&bytes).unwrap();
        assert_eq!(decoded.get("mesh/hero"), Some(&[1, 2, 3, 4, 5][..]));
        assert_eq!(decoded.get("shader/pbr"), Some(&b"fn main() {}"[..]));
    }
}
