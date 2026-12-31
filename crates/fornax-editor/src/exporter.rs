use fornax_engine::{export_scene_document, FornaxEngine};
use std::path::{Path, PathBuf};

/// Summary returned after exporting a standalone playable Fornax app / game.
#[derive(Clone, Debug)]
pub struct ExportSummary {
    pub exe_path: PathBuf,
    pub scene_path: PathBuf,
    pub entity_count: usize,
}

/// Sanitizes a user-typed application name into a safe executable filename stem.
pub fn sanitize_app_name(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else if ch.is_whitespace() && !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "MyFornaxApp".into()
    } else {
        trimmed.into()
    }
}

/// Exports the current scene as a self-contained standalone playable Windows `.exe` package:
///
/// - `<output_dir>/<AppName>.exe` (native Fornax runtime executable)
/// - `<output_dir>/fornax_app.fxscene` (complete serialized scene, PBR materials, physics, lights, `.fx` scripts)
/// - `<output_dir>/README.txt` (controls & launch instructions)
///
/// When launched, the exported `.exe` automatically detects `fornax_app.fxscene` beside itself
/// and boots directly into pure full-screen playable 3D App / Game Mode (zero editor chrome).
pub fn export_standalone_app(
    engine: &FornaxEngine,
    app_name: &str,
    output_dir: &Path,
) -> Result<ExportSummary, String> {
    let safe_name = sanitize_app_name(app_name);
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create export folder '{}': {e}", output_dir.display()))?;

    let scene_path = output_dir.join("fornax_app.fxscene");
    let doc = export_scene_document(engine, app_name.trim());
    let entity_count = doc.entities.len();
    doc.save_file(&scene_path)?;

    let current_exe =
        std::env::current_exe().map_err(|e| format!("Failed to locate current executable: {e}"))?;
    let exe_ext = current_exe.extension().and_then(|s| s.to_str()).unwrap_or("exe");
    let exe_path = output_dir.join(format!("{safe_name}.{exe_ext}"));
    std::fs::copy(&current_exe, &exe_path).map_err(|e| {
        format!("Failed to copy runtime binary to '{}': {e}", exe_path.display())
    })?;

    let readme = format!(
        "{app_name} — Built with Fornax Game Engine v0.2.0\n\
         ================================================\n\n\
         Run `{safe_name}.{exe_ext}` to launch the standalone 3D application.\n\
         Scene file: `fornax_app.fxscene` ({entity_count} entities).\n\n\
         Controls:\n\
           - W / A / S / D + Q / E : Move camera (hold Shift to sprint)\n\
           - Hold Right Mouse      : Look around\n\
           - Space                 : Launch dynamic physics orb\n\
           - R                     : Instant rewind / reset scene\n\
           - 1..6                  : Render debug views (1 = Lit PBR)\n\
           - Esc                   : Quit\n"
    );
    let _ = std::fs::write(output_dir.join("README.txt"), readme);

    Ok(ExportSummary {
        exe_path,
        scene_path,
        entity_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_and_export_standalone_package() {
        assert_eq!(sanitize_app_name("My Space Game!"), "My_Space_Game");
        assert_eq!(sanitize_app_name("   "), "MyFornaxApp");

        let engine = FornaxEngine::new();
        let tmp = std::env::temp_dir().join("fornax_export_unit_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let sum = export_standalone_app(&engine, "Demo App", &tmp).expect("export app");
        assert!(sum.exe_path.exists());
        assert!(sum.scene_path.exists());
        assert!(tmp.join("README.txt").exists());
        let parsed = fornax_assets::SceneDocument::load_file(&sum.scene_path).expect("load scene");
        assert_eq!(parsed.name, "Demo App");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
