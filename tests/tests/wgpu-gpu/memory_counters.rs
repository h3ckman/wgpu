use wgpu::{
    AccelerationStructureFlags, AccelerationStructureUpdateMode, Backends, BufferDescriptor,
    BufferUsages, CreateTlasDescriptor, Extent3d, Features, Limits, PollType, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages,
};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        BUFFER_AND_TEXTURE_MEMORY_COUNTED,
        ACCELERATION_STRUCTURE_MEMORY_COUNTED,
    ]);
}

#[apply(gpu_test!)]
static BUFFER_AND_TEXTURE_MEMORY_COUNTED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().skip(FailureCase::backend(!Backends::METAL)))
    .run_async(|ctx| async move {
        const BUFFER_SIZE: u64 = 1024 * 1024;
        const TEXTURE_SIZE: u32 = 256;

        let before = ctx.device.get_internal_counters().hal;

        let buffer = ctx.device.create_buffer(&BufferDescriptor {
            label: None,
            size: BUFFER_SIZE,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let texture = ctx.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: TEXTURE_SIZE,
                height: TEXTURE_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let alive = ctx.device.get_internal_counters().hal;
        assert!(
            alive.buffer_memory.read() >= before.buffer_memory.read() + BUFFER_SIZE as isize,
            "buffer memory should grow by at least the buffer's size",
        );
        assert!(
            alive.texture_memory.read()
                >= before.texture_memory.read() + (TEXTURE_SIZE * TEXTURE_SIZE * 4) as isize,
            "texture memory should grow by at least the texture's size",
        );

        drop(buffer);
        drop(texture);
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();

        let after = ctx.device.get_internal_counters().hal;
        assert_eq!(after.buffer_memory.read(), before.buffer_memory.read());
        assert_eq!(after.texture_memory.read(), before.texture_memory.read());
    });

#[apply(gpu_test!)]
static ACCELERATION_STRUCTURE_MEMORY_COUNTED: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::EXPERIMENTAL_RAY_QUERY)
            .limits(Limits::default().using_minimum_supported_acceleration_structure_values())
            .skip(FailureCase::backend(!Backends::METAL)),
    )
    .run_async(|ctx| async move {
        let before = ctx
            .device
            .get_internal_counters()
            .hal
            .acceleration_structure_memory
            .read();

        let tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
            label: None,
            max_instances: 64,
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: AccelerationStructureUpdateMode::Build,
        });

        let alive = ctx
            .device
            .get_internal_counters()
            .hal
            .acceleration_structure_memory
            .read();
        assert!(
            alive > before,
            "acceleration structure memory should grow with a new TLAS",
        );

        drop(tlas);
        ctx.async_poll(PollType::wait_indefinitely()).await.unwrap();

        let after = ctx
            .device
            .get_internal_counters()
            .hal
            .acceleration_structure_memory
            .read();
        assert_eq!(after, before);
    });
