use crate::{MeshData, Vertex};
use fornax_math::{Vec2, Vec3};
use std::path::Path;

/// Loads triangle meshes from a glTF 2.0 (`.gltf` / `.glb`) asset and automatically bakes meshlets.
pub fn load_gltf_meshes(path: impl AsRef<Path>) -> Result<Vec<MeshData>, String> {
    let (doc, buffers, _) = gltf::import(path.as_ref()).map_err(|e| format!("glTF import failed: {e}"))?;
    let mut out = Vec::new();
    for mesh in doc.meshes() {
        let base_name = mesh.name().unwrap_or("GltfMesh").to_string();
        for (prim_idx, prim) in mesh.primitives().enumerate() {
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(positions) = reader.read_positions() else { continue };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|n| n.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; pos_vec.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; pos_vec.len()]);
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..pos_vec.len() as u32).collect());

            let vertices: Vec<Vertex> = pos_vec
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    Vertex::new(
                        Vec3::from_array(p),
                        Vec3::from_array(normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0])),
                        [1.0, 0.0, 0.0, 1.0],
                        Vec2::from(uvs.get(i).copied().unwrap_or([0.0, 0.0])),
                    )
                })
                .collect();

            out.push(MeshData::new(format!("{base_name}_{prim_idx}"), vertices, indices));
        }
    }
    Ok(out)
}
