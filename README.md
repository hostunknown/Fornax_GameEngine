<p align="center">
  <img src="assets/branding/fornax_logo.png" alt="Fornax Game Engine Logo" width="160" />
</p>

<h1 align="center">Fornax Game Engine &amp; Studio</h1>

<p align="center">
  <strong>Fast by construction. Free forever. Build &amp; export standalone 3D games and apps.</strong>
</p>

<p align="center">
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/rust-2024%20edition-orange.svg" alt="Rust 2024" /></a>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/RTX%204060%201080p-120%2B%20FPS%20(15W)-brightgreen.svg" alt="RTX 4060 1080p 120+ FPS" /></a>
  <a href="https://github.com/hostunknown/Fornax_GameEngine/releases"><img src="https://img.shields.io/badge/download-FornaxStudio.exe%20v0.2.0-FF9E2C.svg" alt="Download FornaxStudio.exe v0.2.0" /></a>
</p>

![Fornax Studio v0.2 — Docked 3D Game & App Creation IDE](docs/screenshots/01_fornax_studio_ide.png)

**Fornax** is an open-source, data-oriented 3D game engine and interactive **Game & App Creation Studio** built from scratch in **Rust** (`MIT OR Apache-2.0`). Create 3D worlds, drag interactive 3D transform gizmos, edit live PBR materials, attach 3D rigid-body physics, hot-reload native FornaxScript (`.fx`) behaviors, play-test with microsecond snapshot rewind, save `.fxscene` projects, and **export self-contained standalone `.exe` apps and games** with one click.

---

## What's Inside Fornax Studio v0.2

- **Docked 3D Game & App Creation IDE (`fornax-editor`)**:
  - **Scene Outliner**: Searchable entity hierarchy with component badges (`3D`, `PH`, `LT`, `FX`), double-click focus, and right-click Focus / Duplicate / Delete.
  - **Dedicated Live 3D Viewport**: Renders strictly at the center pane's pixel resolution with an infinite depth-tested 3D world grid, accurate 3D raycast entity picking, amber wireframe selection bounds, and interactive **Move (`W`) / Rotate (`E`) / Scale (`R`) 3D Gizmos** with optional grid/angle snapping.
  - **Live Inspector & World/Sky Panel**: Edit entity Transform (Position, Euler Rotation, Scale), swap GPU meshes live, tweak PBR Base Color, Metallic, Roughness, Clearcoat, Emissive Glow, and procedural Surface textures directly on the GPU, add/remove RigidBody Physics, Point Lights, Kinetic Spin, and FornaxScript, or tune Quality Presets (`Performance` / `High` / `Ultra`), Nishita Sky time-of-day, Exposure, Tonemapper (`AgX` / `ACES` / `Neutral`), and VSync.
  - **Content Browser & Starter Templates**: 1-click spawnable 3D primitives, Physics Crates, Point Lights, and Scripted Orbs, plus 4 starter templates (*Celestial Sanctuary*, *3D App Sandbox Arena*, *Physics Destruction Tower*, *Empty 3D Scene*) and `.fxscene` project loading.
  - **Built-In FornaxScript (`.fx`) Code Editor**: Write, compile, and hot-reload entity scripts live inside Studio with quick behavior snippets and inline compile diagnostics.
  - **One-Click Export Standalone App (`.exe`)**: Packages your scene (`fornax_app.fxscene`), PBR materials, physics, lights, and scripts alongside a native Windows executable that launches directly into full-screen playable 3D runtime mode (zero editor UI).
  - **Instant Play-In-Editor & Microsecond Rewind**: Press **Play** to capture a `WorldSnapshot` and run live physics/scripts; press **Stop** to rewind instantaneously with zero scene reload.

---

## Core Engine Architecture (15-Crate Acyclic Rust Workspace)

- **100% Data-Oriented Archetype ECS (`fornax-ecs`)**: Cache-line-friendly Structure-of-Arrays (SoA) columns, generational 64-bit entity handles, change ticks, hierarchy propagation, automatic read/write conflict-resolving parallel DAG scheduler, and whole-column `WorldSnapshot` capture/restore (`0.11–0.21 ms` for 10,000 entities).
- **Zero-Allocation 10-Pass GPU-Driven Renderer (`fornax-rhi` + `fornax-render`)**:
  - Pre-cached GPU Bind Groups (**zero** `create_bind_group()` allocations per frame).
  - **GPU Compute Meshlet Culling** (`64v/124t` clusters with frustum, normal-cone & Hi-Z occlusion) feeding **GPU Multi-Draw Indirect (`MDI`)** for **both** G-Buffer geometry and Cascaded Shadow Maps (1 draw call per shadow cascade).
  - **Cook-Torrance GGX PBR** with Kulla-Conty energy conservation, physical clearcoat, and procedural TBN normal-mapped PBR materials.
  - **Analytical Nishita Physical Sky** with CPU-precomputed sky IBL, **GTAO**, **Screen-Space Radiance Cascades GI**, **Multi-Mip Kawase HDR Bloom**, and single-pass **AgX / ACES / Neutral** tone mapping.
- **Native 3D Rigid-Body Physics (`fornax-physics`)**: AVL-balanced SAH Dynamic BVH broadphase, analytical + SAT/clipping manifolds + GJK/EPA narrowphase, warm-started Sequential Impulse + Split-Impulse solver, XPBD distance joints, and BVH raycasting.
- **Lock-Free 3D Spatial Audio DSP (`fornax-audio`)**: Wait-free SPSC ring buffer, 64-voice stereo mixer, 3D attenuation, equal-power panning + ITD, Doppler shift, RBJ biquads, stereo Schroeder reverb, and procedural synths.
- **FornaxScript (`.fx`) Native VM (`fornax-script`)**: Custom lexer, parser, bytecode compiler, and sandboxed stack VM (`137+ M ops/sec`) with instruction-limit guards and hot-reload.
- **Animation, IK & Deterministic Netcode (`fornax-anim`, `fornax-net`)**: Keyframe clips (`Step`/`Linear`/`CubicHermite`), crossfade blending, 1D blend trees, 2-bone analytic IK, bit-packed 32-bit smallest-three quaternion delta snapshots (`92.3%` smaller), and rollback buffer.

---

## Download & Quick Start

### Windows Prebuilt Executable
Download **`FornaxStudio.exe`** (standalone native binary — zero installer, zero runtime dependencies) from [**GitHub Releases (`v0.2.0`)**](https://github.com/hostunknown/Fornax_GameEngine/releases) and double-click to launch **Fornax Studio**.

### Build From Source
```bash
# 1. Run full workspace test suite (all 15 crates + live GPU & export tests)
cargo test --workspace

# 2. Launch Fornax Studio v0.2 IDE
cargo run --release --bin FornaxStudio

# 3. Launch any saved .fxscene directly in Standalone Playable App Mode
cargo run --release --bin FornaxStudio -- --play scenes/my_game.fxscene

# 4. Capture 1920x1080 Studio IDE & debug-pass screenshots headlessly on GPU
cargo run --release --bin FornaxStudio -- --capture captures

# 5. Run full CPU + GPU quantitative benchmark suite
cargo run --release --bin FornaxStudio -- --bench
```

### Studio Controls
| Input | Action |
| :--- | :--- |
| `Left-Click` (Viewport) | Pick 3D entity / drag 3D Transform Gizmo handle |
| `Right-Click + Drag` + `WASD / QE` | Fly camera (`Shift` to boost) |
| `Middle-Click` or `Alt + Left-Click` | Orbit camera around selected entity |
| `Scroll Wheel` | Smooth dolly zoom |
| `Q / W / E / R` | Switch Gizmo mode (`Select`, `Move`, `Rotate`, `Scale`) |
| `F` / `G` | Frame selected entity / Toggle infinite 3D grid |
| `Ctrl+D` / `Del` / `Ctrl+S` | Duplicate entity / Delete entity / Quick-save `.fxscene` |
| `Space` (Play Mode) | Launch dynamic 3D physics orb |

---

## Visual Showcase (1920x1080 Real-Time on RTX 4060)

### Clean Cinematic Beauty Shot (Cook-Torrance GGX + Clearcoat + Travertine Normal Mapping)
![Fornax Cinematic Beauty Render](docs/screenshots/02_fornax_cinematic_beauty.png)

### Low-Sun Nishita Sunset Atmosphere & Kawase Emissive Bloom
![Fornax Dramatic Sunset Atmosphere](docs/screenshots/03_fornax_sunset_dramatic.png)

### Live GPU Meshlet Clusters (`64v/124t` Morton-Sorted) & Screen-Space Radiance Cascades GI
| GPU Meshlet Cluster Debug View | Real-Time Screen-Space Radiance Cascades GI |
| :---: | :---: |
| ![GPU Meshlet Clusters](docs/screenshots/04_fornax_meshlet_clusters.png) | ![Screen-Space Radiance Cascades GI](docs/screenshots/06_fornax_radiance_gi.png) |

---

## Verified Benchmarks

Measured on **Intel Core i7-13700H (14C / 20T)** + **NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan / `MDI=true`)** via `FornaxStudio.exe --bench`:

| Subsystem Benchmark | Measured Result | Target Budget |
| :--- | :--- | :--- |
| **Compiled Release Binary (`FornaxStudio.exe` + Full IDE)** | **~11.6 MB** | Single native binary |
| **Full 10-Pass 1920x1080 GPU Render Frame (15W low-power / full-power)** | **8.34 ms (120 FPS) @ 15W** / **2.96 ms (338 FPS) @ full** | < 8.3 ms (>=120 FPS) |
| **Per-Frame GPU Bind Group Allocations** | **0 / frame** (100% cached) | Zero descriptor thrash |
| **Shadow Pass Draw Calls (GPU-Indirect MDI)** | **1 per active cascade** (down from 1,581) | GPU-driven MDI |
| **ECS 100,000-Entity Parallel SoA Step** | **0.18 ms** | < 1.0 ms |
| **ECS 10,000-Entity `WorldSnapshot` Capture** | **0.21 ms** | < 0.5 ms |
| **Physics 1,000-Body 3D BVH + Solver Step** | **0.45 ms** | < 2.5 ms |
| **FornaxScript VM Throughput** | **137.2 M ops/sec** | Sandboxed bytecode VM |
| **Spatial Audio 3D DSP (1s @ 48kHz stereo)** | **8.09 ms (124x realtime)** | < 10 ms |
| **Netcode Delta Compression Savings** | **92.3% smaller** | > 50% |
| **Resolved Dependency Licenses** | **351 / 351 permissive** | 100% free open-source |

---

## License

Dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
100% free for open-source and commercial release forever — zero royalties, zero proprietary blobs.
