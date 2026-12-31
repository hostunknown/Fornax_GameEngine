use fornax_assets::procedural::{create_plane, create_torus_knot, create_uv_sphere};
use fornax_assets::PbrMaterial;
use fornax_math::{Color, Transform, Vec2, Vec3};
use fornax_render::{
    Camera, DirectionalLight, FornaxRenderer, PointLight, RenderObject, RenderSettings,
};
use fornax_rhi::{wgpu, GpuContext};
use fornax_ui::{UiContext, UiInput, UiRect};

#[test]
fn headless_gpu_full_10_pass_pipeline_smoke() {
    let gpu = GpuContext::new_headless().expect("initialize headless GPU adapter");
    println!(
        "GPU: {} ({} / {}) | MDI={}",
        gpu.info.name, gpu.info.backend, gpu.info.device_type, gpu.info.supports_multi_draw_indirect
    );

    let mut renderer =
        FornaxRenderer::new(&gpu, 640, 360, wgpu::TextureFormat::Rgba8UnormSrgb);

    let floor_mesh = renderer.upload_mesh(&create_plane(30.0, 30.0, 4));
    let knot_mesh = renderer.upload_mesh(&create_torus_knot(2.0, 3.0, 1.4, 0.36, 96, 20));
    let orb_mesh = renderer.upload_mesh(&create_uv_sphere(0.45, 24, 16));

    let floor_mat = renderer.upload_material(
        &PbrMaterial::dielectric("Floor", Color::rgb(0.85, 0.85, 0.85), 0.35).with_texture(1, 10.0),
    );
    let gold_mat = renderer.upload_material(
        &PbrMaterial::metal("Gold", Color::rgb(1.0, 0.78, 0.34), 0.16).with_clearcoat(0.4),
    );
    let emissive_mat =
        renderer.upload_material(&PbrMaterial::emissive("SolarOrb", Color::CYAN, 5.0));

    let objects = vec![
        RenderObject {
            entity_id: 1,
            mesh: floor_mesh,
            material: floor_mat,
            transform: Transform::IDENTITY,
        },
        RenderObject {
            entity_id: 2,
            mesh: knot_mesh,
            material: gold_mat,
            transform: Transform::from_xyz(0.0, 2.0, 0.0),
        },
        RenderObject {
            entity_id: 3,
            mesh: orb_mesh,
            material: emissive_mat,
            transform: Transform::from_xyz(2.8, 1.8, 1.6),
        },
    ];

    let lights = vec![PointLight {
        position: Vec3::new(2.8, 1.8, 1.6),
        color: Color::CYAN,
        intensity: 18.0,
        radius: 14.0,
    }];

    let camera = Camera::look_at(Vec3::new(0.0, 3.6, 8.2), Vec3::new(0.0, 1.6, 0.0), 52.0);
    let sun = DirectionalLight::default();
    let settings = RenderSettings::default();

    let mut ui = UiContext::new();
    ui.begin_frame(UiInput {
        screen_size: Vec2::new(640.0, 360.0),
        ..Default::default()
    });
    let _ = ui.panel(UiRect::new(12.0, 12.0, 200.0, 62.0), "FORNAX ENGINE");

    let out_path = std::env::temp_dir().join("fornax_smoke_test.png");
    let stats = renderer
        .render_to_png(&out_path, &camera, &sun, &lights, &objects, &settings, ui.quads(), 1.0)
        .expect("GPU headless render_to_png succeeded");

    assert!(stats.meshlets_total > 10);
    assert!(stats.triangles > 3000);
    assert_eq!(stats.graph_passes, 10);
    assert!(out_path.exists());
    let meta = std::fs::metadata(&out_path).unwrap();
    assert!(meta.len() > 4000, "rendered PNG should contain non-trivial image data");
    let _ = std::fs::remove_file(&out_path);
}
