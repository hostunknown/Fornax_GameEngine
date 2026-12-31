use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub supports_multi_draw_indirect: bool,
}

/// Owned GPU Instance, Adapter, Device, and Queue supporting both headless and windowed rendering.
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub info: GpuInfo,
}

impl GpuContext {
    /// Creates a high-performance GPU context without requiring a window (ideal for headless tests,
    /// baking, CI screenshot verification, and servers).
    pub fn new_headless() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        Self::from_instance_and_surface(instance, None)
    }

    /// Creates a GPU context compatible with an existing `wgpu::Surface`.
    pub fn new_for_surface(
        instance: wgpu::Instance,
        surface: &wgpu::Surface<'_>,
    ) -> Result<Self, String> {
        Self::from_instance_and_surface(instance, Some(surface))
    }

    fn from_instance_and_surface(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, String> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to find suitable GPU adapter: {e}"))?;

        let adapter_info = adapter.get_info();
        let adapter_features = adapter.features();

        let mut required_features = wgpu::Features::empty();
        let supports_mdi = adapter_features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT)
            && adapter_features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        if supports_mdi {
            required_features |= wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
                | wgpu::Features::INDIRECT_FIRST_INSTANCE;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Fornax GPU Device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create GPU device: {e}"))?;

        let info = GpuInfo {
            name: adapter_info.name,
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
            supports_multi_draw_indirect: supports_mdi,
        };

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            info,
        })
    }
}
