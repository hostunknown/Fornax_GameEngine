use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../assets/branding/fornax.ico");
    println!("cargo:rerun-if-changed=fornax.rc");

    #[cfg(windows)]
    {
        let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let ico_path = manifest_dir.join("../../assets/branding/fornax.ico");
        if !ico_path.exists() {
            return;
        }
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let rc_path = out_dir.join("fornax_icon.rc");
        let res_path = out_dir.join("fornax_icon.res");

        let ico_escaped = ico_path
            .canonicalize()
            .unwrap_or(ico_path)
            .to_string_lossy()
            .replace("\\\\?\\", "")
            .replace('\\', "\\\\");
        let rc_content = format!("1 ICON \"{ico_escaped}\"\r\n");
        std::fs::write(&rc_path, rc_content).expect("write rc file");

        if let Some(rc_exe) = find_rc_exe() {
            let status = Command::new(rc_exe)
                .args(["/nologo", "/fo"])
                .arg(&res_path)
                .arg(&rc_path)
                .status();
            if let Ok(st) = status
                && st.success()
                && res_path.exists()
            {
                println!("cargo:rustc-link-arg-bins={}", res_path.display());
            }
        }
    }
}

#[cfg(windows)]
fn find_rc_exe() -> Option<PathBuf> {
    if let Ok(output) = Command::new("where").arg("rc.exe").output()
        && output.status.success()
    {
        let line = String::from_utf8_lossy(&output.stdout).lines().next()?.trim().to_string();
        if !line.is_empty() {
            return Some(PathBuf::from(line));
        }
    }
    let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(&kits) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("x64").join("rc.exe").exists())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return Some(latest.join("x64").join("rc.exe"));
        }
    }
    None
}
