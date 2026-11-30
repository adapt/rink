#![cfg(target_os = "linux")]
use rink_core::{Accelerator, Argument, KernelSource, Result};
use rink_cuda::Cuda;

#[test]
#[ignore = "requires a CUDA GPU"]
fn decode_replays_update_bindings_geometry_and_parameters_in_stream_order() -> Result<()> {
    let mut device = Cuda::new()?;
    let code = KernelSource {
        name: "graph-replay-test",
        metal: None,
        cuda: Some(
            r#"
            struct Params { unsigned u[32]; };
            #define ARGS unsigned* y, const unsigned* x, void*, void*, void*, void*, void*, \
                void*, void*, void*, void*, void*, void*, void*, void*, Params p
            extern "C" __global__ void add(ARGS) {
                unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
                y[i] = x[i] + p.u[31];
            }
            extern "C" __global__ void multiply(ARGS) {
                unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
                y[i] = x[i] * p.u[31];
            }
            extern "C" __global__ void last(unsigned* out, const unsigned* y, unsigned n) {
                *out = y[n-1];
            }
        "#,
        ),
        subgroup_size: None,
    };
    let add = device.compile(&code, "add")?;
    let multiply = device.compile(&code, "multiply")?;
    let last = device.compile(&code, "last")?;
    let intermediate = device.allocate(256)?;
    let output = device.allocate(256)?;
    let answer = device.allocate(4)?;
    let source = device.upload(&3u32.to_le_bytes().repeat(64))?;
    for (trial, (slot, n, width, value, factor)) in [
        (0, 32u32, 32, 2u32, None),
        (0, 64, 32, 8, None),
        (1, 32, 16, 6, Some(7u32)),
        (0, 64, 16, 4, Some(11)),
        (2, 64, 32, 9, Some(13)),
    ]
    .into_iter()
    .enumerate()
    {
        let input = if let Some(factor) = factor {
            device.upload(&factor.to_le_bytes().repeat(64))?
        } else {
            source.clone()
        };
        let mut params = [0u8; 128];
        params[124..].copy_from_slice(&value.to_le_bytes());
        device.begin_decode(slot)?;
        {
            let mut args = std::array::from_fn::<_, 16, _>(|_| Argument::Skip);
            args[0] = Argument::Buffer(&intermediate);
            args[1] = Argument::Buffer(&input);
            args[15] = Argument::Bytes(&params);
            // SAFETY: the grid writes exactly n initialized u32 elements.
            unsafe {
                device.dispatch(
                    if factor.is_some() { &multiply } else { &add },
                    &args,
                    n as usize,
                    width,
                )?;
            }
            let mut increment = [0u8; 128];
            increment[124..].copy_from_slice(&1u32.to_le_bytes());
            args[0] = Argument::Buffer(&output);
            args[1] = Argument::Buffer(&intermediate);
            args[15] = Argument::Bytes(&increment);
            // SAFETY: the preceding node initializes the same n elements.
            unsafe {
                device.dispatch(&add, &args, n as usize, width)?;
            }
        }
        drop(input);
        if trial == 0 {
            // A host write must wait for the recorded read of the old input.
            device.write(&source, 0, &5u32.to_le_bytes().repeat(64))?;
        }
        // SAFETY: this ordinary launch reads the last initialized output and
        // writes a single u32. It must follow the recorded graph on the stream.
        unsafe {
            device.dispatch(
                &last,
                &[
                    Argument::Buffer(&answer),
                    Argument::Buffer(&output),
                    Argument::Bytes(&n.to_le_bytes()),
                ],
                1,
                1,
            )?;
        }
        let source_value = if trial == 0 { 3 } else { 5 };
        let expected = factor.map_or(source_value + value, |x| x * value) + 1;
        assert_eq!(device.read(&answer)?, expected.to_le_bytes());
    }
    Ok(())
}
