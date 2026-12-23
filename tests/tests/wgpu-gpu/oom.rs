use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, Backends, BlasGeometrySizeDescriptors,
    BlasTriangleGeometrySizeDescriptor, Buffer, BufferDescriptor, BufferUsages,
    CreateBlasDescriptor, CreateTlasDescriptor, Device, Error, ErrorFilter, Extent3d, Features,
    InstanceDescriptor, Limits, MemoryBudgetThresholds, PollType, QuerySetDescriptor, QueryType,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, VertexFormat,
};
use wgpu_test::GpuTestInitializer;
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        TEXTURE_OOM_TEST,
        BUFFER_OOM_TEST,
        MAPPING_BUFFER_OOM_TEST,
        QUERY_SET_OOM_TEST,
        BLAS_OOM_TEST,
        TLAS_OOM_TEST,
        RESOURCE_CREATION_THRESHOLD_OOM_TEST,
        DEVICE_LOSS_THRESHOLD_OOM_TEST,
    ]);
}

// Tests in this file must all end with "OOM_TEST" so that nextest doesn't run any other tests while it runs one of the OOM tests.
// This is done so that other tests that create resources will not fail with OOM errors due to the OOM tests running in parallel.

/// Backends for which OOM detection is implemented
const OOM_DETECTION_IMPL: Backends = Backends::DX12
    .union(Backends::VULKAN)
    .union(Backends::METAL);

/// Backends for which query set OOM detection is implemented
///
/// Metal is covered by `RESOURCE_CREATION_THRESHOLD_OOM_TEST` instead: Macs with large
/// memory budgets need more than `LOOP_BOUND` query sets to reach them.
const QUERY_SET_OOM_DETECTION_IMPL: Backends = Backends::DX12;

// All tests skip llvmpipe.
// Even though llvmpipe supports VK_EXT_memory_budget it's happy to continue creating resources until
// the process crashes with SIGABRT "memory allocation of X bytes failed" or the test times out.

/// Nr of resources tests will try to create before failing.
const LOOP_BOUND: u32 = 1_000_000;

#[apply(gpu_test!)]
static TEXTURE_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .skip(FailureCase::backend(!OOM_DETECTION_IMPL))
            // see comment at the top of the file
            .skip(FailureCase::backend_adapter(Backends::VULKAN, "llvmpipe")),
    )
    .run_async(|ctx| async move {
        let mut textures = Vec::new();
        for _ in 0..LOOP_BOUND {
            let scope = ctx.device.push_error_scope(ErrorFilter::OutOfMemory);
            let texture = ctx.device.create_texture(&TextureDescriptor {
                label: None,
                size: Extent3d {
                    width: 2048,
                    height: 2048,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            if let Some(err) = scope.pop().await {
                match err {
                    Error::OutOfMemory { .. } => {
                        return;
                    }
                    _ => unreachable!(),
                }
            }
            textures.push(texture);
        }
        panic!("Failed to OOM after {LOOP_BOUND} iterations.");
    });

#[apply(gpu_test!)]
static BUFFER_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .skip(FailureCase::backend(!OOM_DETECTION_IMPL))
            // see comment at the top of the file
            .skip(FailureCase::backend_adapter(Backends::VULKAN, "llvmpipe")),
    )
    .run_async(|ctx| async move {
        let mut buffers = Vec::new();
        for _ in 0..LOOP_BOUND {
            let scope = ctx.device.push_error_scope(ErrorFilter::OutOfMemory);
            let buffer = ctx.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 256 * 1024 * 1024,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            if let Some(err) = scope.pop().await {
                match err {
                    Error::OutOfMemory { .. } => {
                        return;
                    }
                    _ => unreachable!(),
                }
            }
            buffers.push(buffer);
        }
        panic!("Failed to OOM after {LOOP_BOUND} iterations.");
    });

#[apply(gpu_test!)]
static MAPPING_BUFFER_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .skip(FailureCase::backend(!OOM_DETECTION_IMPL))
            // see comment at the top of the file
            .skip(FailureCase::backend_adapter(Backends::VULKAN, "llvmpipe")),
    )
    .run_async(|ctx| async move {
        let mut buffers = Vec::new();
        for _ in 0..LOOP_BOUND {
            let scope = ctx.device.push_error_scope(ErrorFilter::OutOfMemory);
            let buffer = ctx.device.create_buffer(&BufferDescriptor {
                label: None,
                size: 256 * 1024 * 1024,
                usage: BufferUsages::COPY_SRC | BufferUsages::MAP_WRITE,
                mapped_at_creation: false,
            });
            if let Some(err) = scope.pop().await {
                match err {
                    Error::OutOfMemory { .. } => {
                        return;
                    }
                    _ => unreachable!(),
                }
            }
            buffers.push(buffer);
        }
        panic!("Failed to OOM after {LOOP_BOUND} iterations.");
    });

#[apply(gpu_test!)]
static QUERY_SET_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            // Vulkan: https://github.com/gfx-rs/wgpu/issues/7817
            .skip(FailureCase::backend(!QUERY_SET_OOM_DETECTION_IMPL))
            // see comment at the top of the file
            .skip(FailureCase::backend_adapter(Backends::VULKAN, "llvmpipe")),
    )
    .run_async(|ctx| async move {
        let mut query_sets = Vec::new();
        for _ in 0..LOOP_BOUND {
            let scope = ctx.device.push_error_scope(ErrorFilter::OutOfMemory);
            let query_set = ctx.device.create_query_set(&QuerySetDescriptor {
                label: None,
                ty: QueryType::Occlusion,
                count: 4096,
            });
            if let Some(err) = scope.pop().await {
                match err {
                    Error::OutOfMemory { .. } => {
                        return;
                    }
                    _ => unreachable!(),
                }
            }
            query_sets.push(query_set);
        }
        panic!("Failed to OOM after {LOOP_BOUND} iterations.");
    });

#[apply(gpu_test!)]
static BLAS_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::EXPERIMENTAL_RAY_QUERY)
            .limits(Limits::default().using_minimum_supported_acceleration_structure_values())
            .skip(FailureCase::backend(!OOM_DETECTION_IMPL))
            // see comment at the top of the file
            .skip(FailureCase::backend_adapter(Backends::VULKAN, "llvmpipe")),
    )
    .run_async(|ctx| async move {
        let mut blases = Vec::new();
        for _ in 0..LOOP_BOUND {
            let scope = ctx.device.push_error_scope(ErrorFilter::OutOfMemory);
            let blas = ctx.device.create_blas(
                &CreateBlasDescriptor {
                    label: None,
                    flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: AccelerationStructureUpdateMode::Build,
                },
                BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![BlasTriangleGeometrySizeDescriptor {
                        vertex_format: VertexFormat::Float32x3,
                        vertex_count: 1024 * 1024,
                        index_format: None,
                        index_count: None,
                        flags: AccelerationStructureGeometryFlags::OPAQUE,
                    }],
                },
            );
            if let Some(err) = scope.pop().await {
                match err {
                    Error::OutOfMemory { .. } => {
                        return;
                    }
                    _ => unreachable!(),
                }
            }
            blases.push(blas);
        }
        panic!("Failed to OOM after {LOOP_BOUND} iterations.");
    });

#[apply(gpu_test!)]
static TLAS_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .features(Features::EXPERIMENTAL_RAY_QUERY)
            .limits(Limits::default().using_minimum_supported_acceleration_structure_values())
            .skip(FailureCase::backend(!OOM_DETECTION_IMPL))
            // see comment at the top of the file
            .skip(FailureCase::backend_adapter(Backends::VULKAN, "llvmpipe")),
    )
    .run_async(|ctx| async move {
        let mut tlases = Vec::new();
        for _ in 0..LOOP_BOUND {
            let scope = ctx.device.push_error_scope(ErrorFilter::OutOfMemory);
            let tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
                label: None,
                max_instances: 1024 * 1024,
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: AccelerationStructureUpdateMode::Build,
            });
            if let Some(err) = scope.pop().await {
                match err {
                    Error::OutOfMemory { .. } => {
                        return;
                    }
                    _ => unreachable!(),
                }
            }
            tlases.push(tlas);
        }
        panic!("Failed to OOM after {LOOP_BOUND} iterations.");
    });

/// Size of the buffers the threshold tests create.
const THRESHOLD_TEST_BUFFER_SIZE: u64 = 64 * 1024 * 1024;

/// Opens a new device on the test's adapter, with the given thresholds.
async fn request_device_with_thresholds(
    ctx: &TestingContext,
    memory_budget_thresholds: MemoryBudgetThresholds,
) -> Device {
    let backends = Backends::from(ctx.adapter_info.backend);
    let instance = wgpu::Instance::new(InstanceDescriptor {
        backends,
        memory_budget_thresholds,
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .enumerate_adapters(backends)
        .await
        .into_iter()
        .find(|adapter| adapter.get_info() == ctx.adapter_info)
        .expect("the test's adapter should be enumerated again");
    let (device, _queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default())
        .await
        .unwrap();
    device
}

/// Creates a buffer and returns it with the out-of-memory error it raised, if any.
async fn create_threshold_test_buffer(device: &Device) -> (Buffer, Option<Error>) {
    let scope = device.push_error_scope(ErrorFilter::OutOfMemory);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: THRESHOLD_TEST_BUFFER_SIZE,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    (buffer, scope.pop().await)
}

#[apply(gpu_test!)]
static RESOURCE_CREATION_THRESHOLD_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().skip(FailureCase::backend(!Backends::METAL)))
    .run_async(|ctx| async move {
        let device = request_device_with_thresholds(
            &ctx,
            MemoryBudgetThresholds {
                for_resource_creation: Some(1),
                for_device_loss: None,
            },
        )
        .await;
        let mut buffers = Vec::new();
        loop {
            match create_threshold_test_buffer(&device).await {
                (buffer, None) => buffers.push(buffer),
                (_, Some(Error::OutOfMemory { .. })) => break,
                (_, Some(error)) => panic!("unexpected error: {error}"),
            }
            assert!(
                buffers.len() < LOOP_BOUND as usize,
                "Failed to OOM after {LOOP_BOUND} iterations."
            );
        }
        let refused_buffer_count = buffers.len() + 1;

        // Less than one buffer of room is left, so query sets reach the threshold quickly.
        let mut query_sets = Vec::new();
        loop {
            let scope = device.push_error_scope(ErrorFilter::OutOfMemory);
            let query_set = device.create_query_set(&QuerySetDescriptor {
                label: None,
                ty: QueryType::Occlusion,
                count: 4096,
            });
            match scope.pop().await {
                None => query_sets.push(query_set),
                Some(Error::OutOfMemory { .. }) => break,
                Some(error) => panic!("unexpected error: {error}"),
            }
            assert!(
                query_sets.len() < LOOP_BOUND as usize,
                "Failed to OOM after {LOOP_BOUND} iterations."
            );
        }
        drop(query_sets);
        drop(buffers);
        drop(device);

        // Without thresholds, the allocation that was refused succeeds.
        let device = request_device_with_thresholds(&ctx, MemoryBudgetThresholds::default()).await;
        let mut buffers = Vec::new();
        for _ in 0..refused_buffer_count {
            let (buffer, error) = create_threshold_test_buffer(&device).await;
            assert!(error.is_none(), "unexpected error: {error:?}");
            buffers.push(buffer);
        }
    });

#[apply(gpu_test!)]
static DEVICE_LOSS_THRESHOLD_OOM_TEST: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().skip(FailureCase::backend(!Backends::METAL)))
    .run_async(|ctx| async move {
        let device = request_device_with_thresholds(
            &ctx,
            MemoryBudgetThresholds {
                for_resource_creation: None,
                for_device_loss: Some(1),
            },
        )
        .await;
        let lost = Arc::new(AtomicBool::new(false));
        device.set_device_lost_callback({
            let lost = Arc::clone(&lost);
            move |_reason, _message| lost.store(true, Ordering::SeqCst)
        });

        let mut buffers = Vec::new();
        for _ in 0..LOOP_BOUND {
            let (buffer, error) = create_threshold_test_buffer(&device).await;
            assert!(error.is_none(), "unexpected error: {error:?}");
            buffers.push(buffer);
            let _ = device.poll(PollType::Poll);
            if lost.load(Ordering::SeqCst) {
                return;
            }
        }
        panic!("Device was not lost after {LOOP_BOUND} iterations.");
    });
