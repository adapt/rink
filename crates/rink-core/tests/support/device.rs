use super::Device;
use rink_core::{Accelerator, Argument, KernelSource};

#[test]
#[ignore = "requires a GPU"]
fn page_grants_preserve_a_completion_order_and_restore_the_identity_table() {
    use rink_core::paged_kv::{PAGE_TOKENS, PagePool, PagesBusy};
    let mut device = Device::new().unwrap();
    let layout = rink_core::paged_kv::Layout::new(vec![2], rink_core::KvCachePrecision::F16);
    let mut pool = PagePool::new(&mut device, &layout, 3).unwrap();
    for slot in 0..2 {
        pool.open(slot, 3 * PAGE_TOKENS).unwrap();
    }
    pool.grow(&mut device, 0, 1).unwrap();
    // Two pages remain free. Giving one to B would strand both full-window chats.
    assert!(pool.grow(&mut device, 1, 1).unwrap_err().is::<PagesBusy>());
    pool.grow(&mut device, 0, 3 * PAGE_TOKENS).unwrap();
    assert_eq!(
        device.read(pool.table(0)).unwrap(),
        [0u32, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    pool.release(0);
    pool.grow(&mut device, 1, PAGE_TOKENS).unwrap();
    pool.open(0, PAGE_TOKENS).unwrap();
    pool.grow(&mut device, 0, 1).unwrap();
    pool.grow(&mut device, 1, PAGE_TOKENS + 1).unwrap();
    let ids = device.read_prefix(pool.table(1), 8).unwrap();
    assert_eq!(ids, [0, 0, 0, 0, 2, 0, 0, 0]);
    pool.reset(1);
    pool.release(0);
    pool.grow(&mut device, 1, 3 * PAGE_TOKENS).unwrap();
    assert_eq!(
        device.read(pool.table(1)).unwrap(),
        [0u32, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
#[ignore = "requires a GPU"]
fn views_bound_host_io_and_preserve_order_and_other_regions() {
    use rink_core::Buffer;
    let mut device = Device::new().unwrap();
    let source = KernelSource {
        name: "view-test",
        metal: Some(
            "#include <metal_stdlib>\nusing namespace metal; kernel void copy_one(device uint* y [[buffer(0)]], device const uint* x [[buffer(1)]], uint i [[thread_position_in_grid]]) { if(i==0)y[0]=x[0]; }",
        ),
        cuda: Some(
            r#"extern "C" __global__ void copy_one(unsigned* y,const unsigned* x) { if(threadIdx.x==0)y[0]=x[0]; }"#,
        ),
        subgroup_size: None,
    };
    let kernel = device.compile(&source, "copy_one").unwrap();
    let storage = device.upload(&[0x55; 1024]).unwrap();
    let input = storage.view(256, 256).unwrap();
    let output = storage.view(512, 256).unwrap();
    let nested = storage.view(256, 768).unwrap().view(256, 4).unwrap();
    device.write(&input, 0, &41u32.to_le_bytes()).unwrap();
    // SAFETY: disjoint four-byte inputs/outputs in views of the same allocation.
    unsafe {
        device
            .dispatch(
                &kernel,
                &[Argument::Buffer(&output), Argument::Buffer(&input)],
                1,
                32,
            )
            .unwrap();
    }
    // Host mutation must wait for the pending copy, even through an alias.
    device.write(&storage, 256, &99u32.to_le_bytes()).unwrap();
    let mut value = [0; 4];
    device.read_into(&nested, &mut value).unwrap();
    assert_eq!(value, 41u32.to_le_bytes());
    assert_eq!(device.read_prefix(&input, 4).unwrap(), 99u32.to_le_bytes());
    let floats = storage.view(768, 16).unwrap();
    // SAFETY: every requested float is initialized.
    unsafe {
        device
            .initialize_f32(&floats, 4, |v| {
                for (i, x) in v.iter_mut().enumerate() {
                    x.write(i as f32 - 1.);
                }
            })
            .unwrap();
    }
    assert_eq!(
        device.read(&floats).unwrap(),
        [-1f32, 0., 1., 2.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let bytes = device.read(&storage).unwrap();
    for (i, byte) in bytes.iter().enumerate() {
        if !(256..260).contains(&i) && !(512..516).contains(&i) && !(768..784).contains(&i) {
            assert_eq!(*byte, 0x55);
        }
    }
    assert!(storage.view(1, 4).is_err());
    assert!(storage.view(1024, 1).is_err());
    assert!(input.view(256, 1).is_err());
    assert!(device.write(&input, 255, &[0; 2]).is_err());
    assert!(device.write(&input, usize::MAX, &[]).is_err());
    assert!(device.read_into(&nested, &mut [0; 5]).is_err());
    let mut other = Device::new().unwrap();
    assert!(other.write(&input, 0, &[0]).is_err());
    assert!(other.read_into(&nested, &mut [0; 4]).is_err());
    drop(storage);
    assert_eq!(device.read(&nested).unwrap(), 41u32.to_le_bytes());
}

#[test]
#[ignore = "requires a GPU"]
fn ordered_dispatch_keeps_resources_alive_and_synchronizes_reads() {
    let mut device = Device::new().unwrap();
    let source = KernelSource {
        name: "device-test",
        metal: Some(
            "#include <metal_stdlib>\nusing namespace metal; kernel void add_one(device uint* y [[buffer(0)]], device const uint* x [[buffer(1)]], uint i [[thread_position_in_grid]]) { if (i<1) y[0]=x[0]+1; }",
        ),
        cuda: Some(
            r#"extern "C" __global__ void add_one(unsigned* y,const unsigned* x) { if(threadIdx.x==0)y[0]=x[0]+1; }"#,
        ),
        subgroup_size: None,
    };
    let kernel = device.compile(&source, "add_one").unwrap();
    let input = device.upload(&41u32.to_le_bytes()).unwrap();
    let intermediate = device.allocate(4).unwrap();
    let output = device.allocate(4).unwrap();
    let peak = device.stats().peak_allocated_bytes;
    assert_eq!(peak, device.allocated_memory());
    // SAFETY: each buffer contains one u32 and the kernel guards extra threads.
    unsafe {
        device
            .dispatch(
                &kernel,
                &[Argument::Buffer(&intermediate), Argument::Buffer(&input)],
                1,
                32,
            )
            .unwrap();
        device
            .dispatch(
                &kernel,
                &[Argument::Buffer(&output), Argument::Buffer(&intermediate)],
                1,
                32,
            )
            .unwrap();
    }
    drop(input);
    drop(intermediate); // Command buffer must retain both resources.
    assert_eq!(device.read(&output).unwrap(), 43u32.to_le_bytes());
    #[cfg(target_os = "macos")]
    assert_eq!(device.stats().encoders, 1);
    #[cfg(target_os = "macos")]
    assert_eq!(device.stats().command_buffers, 1);
    assert_eq!(device.read_prefix(&output, 2).unwrap(), [43, 0]);
    assert_eq!(device.stats().peak_allocated_bytes, peak);
    assert!(device.allocated_memory() <= peak);
    device.reset_stats();
    assert_eq!(
        device.stats().peak_allocated_bytes,
        device.allocated_memory()
    );
    assert!(device.read_prefix(&output, 5).is_err());
    let mut other = Device::new().unwrap();
    assert!(other.read(&output).is_err());
    assert!(device.allocate(0).is_err());
    assert!(device.allocate(usize::MAX).is_err());
}

#[test]
#[ignore = "requires a GPU with timestamp counters"]
fn kernel_timestamps_preserve_order_and_reset_between_phases() {
    let mut device = Device::new().unwrap();
    device.set_profiling(true);
    device.set_kernel_profiling(true).unwrap();
    let source = KernelSource {
        name: "timestamp-test",
        metal: Some(
            "#include <metal_stdlib>\nusing namespace metal; kernel void increment(device uint* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i]+=1; }",
        ),
        cuda: Some(
            r#"extern "C" __global__ void increment(unsigned* x) { x[blockIdx.x*blockDim.x+threadIdx.x]+=1; }"#,
        ),
        subgroup_size: None,
    };
    let kernel = device.compile(&source, "increment").unwrap();
    let buffer = device.allocate(4096).unwrap();
    // Also cross the sample-buffer capacity to verify rollover and aggregation.
    for _ in 0..2051 {
        // SAFETY: 1024 threads each update one u32 in a 4096-byte buffer.
        unsafe {
            device
                .dispatch(&kernel, &[Argument::Buffer(&buffer)], 1024, 128)
                .unwrap()
        };
    }
    assert!(
        device
            .read(&buffer)
            .unwrap()
            .chunks_exact(4)
            .all(|v| v == 2051u32.to_le_bytes())
    );
    let stat = device.kernel_stats().unwrap()["timestamp-test::increment"];
    assert_eq!(stat.dispatches, 2051);
    assert!(stat.gpu_seconds > 0. && stat.gpu_seconds.is_finite());
    assert!(stat.gpu_seconds <= device.stats().gpu_seconds * 1.1);
    #[cfg(target_os = "macos")]
    assert_eq!(device.stats().encoders, 2051);
    #[cfg(target_os = "macos")]
    assert_eq!(device.stats().command_buffers, 2);
    device.reset_stats();
    assert!(device.kernel_stats().unwrap().is_empty());
    // SAFETY: same buffer and dispatch geometry as above.
    unsafe {
        device
            .dispatch(&kernel, &[Argument::Buffer(&buffer)], 1024, 128)
            .unwrap()
    };
    device.synchronize().unwrap();
    assert_eq!(
        device.kernel_stats().unwrap()["timestamp-test::increment"].dispatches,
        1
    );
    device.set_kernel_profiling(false).unwrap();
    assert!(device.kernel_stats().is_none());
    device.reset_stats();
    // SAFETY: same buffer and dispatch geometry as above.
    unsafe {
        device
            .dispatch(&kernel, &[Argument::Buffer(&buffer)], 1024, 128)
            .unwrap()
    };
    assert_eq!(
        device.read_prefix(&buffer, 4).unwrap(),
        2053u32.to_le_bytes()
    );
    #[cfg(target_os = "macos")]
    assert_eq!(device.stats().encoders, 1);
}
