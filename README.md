<p align="center">
  <img src="assets/branding/fornax_logo.png" alt="Fornax Game Engine Logo" width="160" />
</p>

<h1 align="center">Fornax Game Engine</h1>

<p align="center">
  <strong>Fast by construction. Free forever. Zero legacy weight.</strong>
</p>

<p align="center">
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/rust-2024%20edition-orange.svg" alt="Rust 2024" /></a>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/RTX%204060%201080p-338%20FPS%20(2.96ms)-brightgreen.svg" alt="RTX 4060 1080p 338 FPS" /></a>
  <a href="https://github.com/hostunknown/Fornax_GameEngine/releases"><img src="https://img.shields.io/badge/download-FornaxStudio.exe%20(5.9%20MB)-FF9E2C.svg" alt="Download FornaxStudio.exe" /></a>
</p>

![Fornax Studio — Golden Hour Celestial Sanctuary (1920x1080 @ 338 FPS on RTX 4060)](docs/screenshots/01_fornax_studio_golden_hour.png)

**Fornax** is an open-source, data-oriented, next-generation 3D/2D game engine engineered from scratch in **Rust** (`MIT OR Apache-2.0`) to overcome the core architectural bottlenecks of Unreal Engine 5 and Unity 6: zero garbage collection pauses, zero legacy OOP overhead, full multi-core CPU saturation, a unified GPU-driven rendering pipeline, instant play-in-editor snapshots, and zero royalties forever.

---

## Highlights

- **100% Data-Oriented Archetype ECS (`fornax-ecs`)**: Cache-line-friendly Structure-of-Arrays (SoA) component columns, generational 64-bit entity handles, change-detection ticks, hierarchical transform propagation, automatic read/write conflict-resolving parallel DAG scheduler, and microsecond `WorldSnapshot` capture/restore for zero-reload Play-In-Editor.
- **Unified 10-Pass GPU-Driven Renderer (`fornax-rhi` + `fornax-render`)**:
  - Declarative DAG **Render Graph** with automatic topological ordering and dead-pass culling.
  - **Meshlet Baker** (`64` vertices / `124` triangles per cluster with tight Ritter bounding spheres & normal cones) + **GPU Compute Culling** (6-plane frustum + normal-cone backface + Hierarchical-Z occlusion culling) feeding **GPU Multi-Draw Indirect (`MDI`)**.
  - **3-Cascade Texel-Snapped Soft Shadow Maps** (12-tap rotated Vogel-disk PCF).
  - **Cook-Torrance GGX PBR** with Kulla-Conty multi-scattering energy conservation, physical clearcoat, and procedural TBN normal-mapped PBR materials.
  - **Analytical Nishita Physical Atmospheric Sky** (Rayleigh + Mie scattering, solar disk, dynamic time-of-day, procedural wisps & aerial perspective height fog).
  - **Ground-Truth Ambient Occlusion (GTAO)** + **Real-Time Screen-Space Radiance Cascades Diffuse GI** + **Multi-Mip Dual-Filter Kawase HDR Bloom** + **AgX / ACES Filmic Tone Mapping** + **FXAA 3.11**.
- **Native 3D Rigid-Body Physics (`fornax-physics`)**: AVL-balanced SAH Dynamic BVH broadphase, analytical + SAT/clipping manifolds + general GJK/EPA narrowphase, Sequential Impulse + Split-Impulse + Warm-Starting solver with Coulomb friction, sleeping, XPBD distance joints, and raycasting.
- **Lock-Free 3D Spatial Audio DSP (`fornax-audio`)**: Wait-free SPSC ring buffer, zero-allocation 64-voice stereo mixer, 3D distance attenuation, equal-power panning + ITD, Doppler shift, RBJ biquad filters, stereo Schroeder reverb, and procedural sound synthesis.
- **FornaxScript (`.fx`) Native Scripting VM (`fornax-script`)**: Original lexer, recursive-descent parser, bytecode compiler, and sandboxed stack VM with hot-reload and ECS bindings.
- **Animation, IK & Deterministic Netcode (`fornax-anim`, `fornax-net`)**: Keyframe clips (`Step`/`Linear`/`CubicHermite`), crossfade player, 1D blend trees, analytic 2-bone Inverse Kinematics, bit-packed smallest-three 32-bit quaternion delta snapshots, and multiplayer rollback buffer.
- **Fornax Studio (`fornax-ui` + `fornax-editor`)**: Zero-dependency GPU-batched SDF 2D UI powering a live 3D editor with Scene Hierarchy, Inspector, Physical Atmosphere sliders, 6 live Render Debug Modes, Instant Snapshot Rewind, and real-time Telemetry & Frame-Time Sparkline Profiler.

---

## Download & Quick Start

### Windows Prebuilt Executable
Download **`FornaxStudio.exe`** (standalone ~6 MB native binary — zero install, zero runtime dependencies) from [**GitHub Releases (`v0.1.0`)**](https://github.com/hostunknown/Fornax_GameEngine/releases) and double-click to launch **Fornax Studio**.

### Build From Source
```bash
# 1. Run full workspace test suite (all 15 crates + live GPU smoke test)
cargo test --workspace

# 2. Launch interactive Fornax Studio 3D Editor (Celestial Sanctuary showcase)
cargo run --release --bin FornaxStudio

# 3. Capture 1920x1080 showcase & debug-pass screenshots headlessly on GPU
cargo run --release --bin FornaxStudio -- --capture captures

# 4. Run full CPU + GPU quantitative benchmark suite
cargo run --release --bin FornaxStudio -- --bench
```

### Studio Controls
| Input | Action |
| :--- | :--- |
| `W / A / S / D` + `Q / E` | Fly camera (`Shift` for boost) |
| `Right-Click + Drag` | Free-look camera |
| `Space` | Launch dynamic 3D physics orb with spatial audio |
| `1` – `6` | Switch live GPU view (`Lit PBR`, `Normals`, `GTAO`, `Radiance GI`, `Meshlets`, `CSM`) |
| `P` | Play / Pause simulation |
| `R` | Instant `WorldSnapshot` rewind (zero scene reload) |
| `H` | Toggle Studio HUD |

---

## Workspace Crates (15-Crate Acyclic DAG)

- `fornax-math` — SIMD linear algebra, geometry, Frustum, Ray, SoA batch kernels
- `fornax-core` — Linear `FrameArena`, generational `SlotMap`, work-stealing `JobSystem`, `Profiler`, `Pcg64`
- `fornax-ecs` — Archetype SoA ECS, change ticks, parallel DAG `Schedule`, hierarchy, `WorldSnapshot`
- `fornax-assets` — Meshlet Baker (`64v/124t`), procedural PBR geometry & textures, glTF 2.0, `.fxscene`, `.fxpak`
- `fornax-rhi` — `wgpu 31` GPU context & declarative DAG `RenderGraph`
- `fornax-render` — 10-pass GPU-driven PBR + CSM + Nishita Sky + GTAO + Radiance GI + Bloom + AgX + FXAA
- `fornax-physics` — Dynamic BVH, GJK+EPA, SAT manifolds, Sequential Impulse + XPBD physics
- `fornax-audio` — Wait-free SPSC 3D spatial audio DSP mixer, reverb, filters & synth
- `fornax-input` — Zero-allocation keyboard/mouse state & Action/Axis mapper
- `fornax-ui` — Single-draw-call GPU-instanced SDF 2D UI & embedded font atlas
- `fornax-script` — FornaxScript (`.fx`) compiler & sandboxed bytecode VM
- `fornax-anim` — Keyframe clips, crossfade blending, 1D blend trees, 2-bone analytic IK
- `fornax-net` — Bit-packed delta snapshots, 32-bit smallest-three quats, rollback buffer
- `fornax-engine` — Unified runtime, Celestial Sanctuary showcase & benchmark suite
- `fornax-editor` — Fornax Studio desktop app, headless 1080p capture & CLI

---

## Visual Showcase (1920x1080 Real-Time on RTX 4060)

All images below were rendered directly by **Fornax Engine v0.1.0** on an **NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan, GPU Multi-Draw Indirect `MDI=true`)** at **1920x1080** in **2.96 ms (338 FPS)**:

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

Measured on **Intel Core i7-13700H (14C / 20T)** + **NVIDIA GeForce RTX 4060 Laptop GPU (Vulkan / DiscreteGpu)** via `cargo run --release -p fornax-editor -- --bench`:

| Subsystem Benchmark | Measured Result | Target Budget |
| :--- | :--- | :--- |
| **Compiled Release Binary (Full Engine + 3D Studio)** | **5.24 – 5.93 MB** | Single native binary |
| **GPU Backend & Indirect Pipeline** | **RTX 4060 (Vulkan, `MDI=true`)** | Native GPU-driven |
| **CPU Work-Stealing Threads** | **20 threads** | All logical cores |
| **Full 10-Pass 1920x1080 GPU Render Frame** | **2.96 ms (338.0 FPS)** | < 8.3 ms (>=120 FPS) |
| **ECS 100,000-Entity Parallel SoA Step** | **0.16 ms** | < 1.0 ms |
| **ECS 10,000-Entity `WorldSnapshot` Capture** | **0.11 ms** | < 0.5 ms |
| **ECS 1,000,000-Entity Contiguous Query** | **1.44 – 2.63 ms** | < 2.0 ms |
| **Physics 1,000-Body 3D BVH + Solver Step** | **0.30 – 0.73 ms** | < 2.5 ms |
| **FornaxScript VM Throughput** | **96 – 208 M ops/sec** | Sandboxed bytecode VM |
| **Spatial Audio 3D DSP (1s @ 48kHz stereo, 8 voices + Reverb)** | **4.79 – 7.80 ms (128x–209x realtime)** | < 10 ms |
| **Netcode Delta Compression Savings** | **92.3% smaller** | > 50% |
| **Resolved Dependency Licenses** | **300 / 300 permissive** | 100% free open-source |

---

## License

Dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
100% free for open-source and commercial release forever — zero royalties, zero proprietary blobs.
