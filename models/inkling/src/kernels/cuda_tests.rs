use super::*;
use rink_cuda::Cuda;

// Compare partition data before the common sink/softmax merge. Poison unused
// cache rows so the first partition crossing from old to fresh KV also checks
// the address source. Reverse the physical pages for full attention.
#[test]
#[ignore = "requires CUDA"]
fn tensor_attention_handles_masked_tails_ring_wrap_and_fragmented_pages() -> Result<()> {
    let mut dev = Cuda::new()?;
    let kernels = Kernels::compile(&mut dev)?;
    let (heads, kv_heads, dim, rel_dim, extent) = (6usize, 2usize, 128usize, 16usize, 1024usize);
    let floats = |n: usize, seed: usize| {
        (0..n)
            .map(|i| (((i * 17 + seed) % 113) as f32 - 56.) / 79.)
            .collect::<Vec<_>>()
    };
    for (local, position, capacity) in [
        (false, 0usize, 512usize),
        (false, 251, 512),
        (false, 1531, 1792),
        (true, 125, 256),
        (true, 1029, 256),
    ] {
        let batch = 73usize;
        let pages: Vec<_> = (0..capacity / 128).rev().map(|i| i as u32).collect();
        let page_table = dev.upload(bytemuck::cast_slice(&pages))?;
        let mut cache = vec![half::f16::NAN.to_bits(); capacity * kv_heads * dim];
        for i in 0..position.min(capacity) {
            let physical = if local {
                i
            } else {
                pages[i / 128] as usize * 128 + i % 128
            };
            for k in 0..kv_heads * dim {
                cache[physical * kv_heads * dim + k] =
                    half::f16::from_f32(((i * 13 + k) % 89) as f32 / 57. - 0.8).to_bits();
            }
        }
        let cached = dev.upload(bytemuck::cast_slice(&cache))?;
        let mut upload = |n, seed| dev.upload(bytemuck::cast_slice(&floats(n, seed)));
        let q = upload(batch * heads * dim, 13)?;
        let k = upload(batch * kv_heads * dim, 17)?;
        let v = upload(batch * kv_heads * dim, 21)?;
        let rel = upload(batch * heads * rel_dim, 23)?;
        let profiles = upload(rel_dim * extent, 29)?;
        let parts = (position + batch).min(capacity).div_ceil(128);
        for (offset, count) in [(0usize, 73usize), (19, 37), (62, 11)] {
            let p = Params::new(
                &[
                    heads,
                    kv_heads,
                    dim,
                    position,
                    capacity,
                    (position + batch).min(capacity),
                    rel_dim,
                    extent,
                    parts,
                    count,
                    1,
                    offset,
                ],
                &[],
            );
            let len = count * heads * parts * (dim + 2);
            let mut results = Vec::new();
            for (name, tile, threads) in [
                ("attention_partition_prefetch", 1usize, 256),
                ("attention_prompt_tensor", if local { 16 } else { 64 }, 128),
            ] {
                let out = dev.upload(bytemuck::cast_slice(&vec![f32::NAN; len + 32]))?;
                let args = [&out, &q, &cached, &cached, &k, &v, &rel, &profiles];
                let grid = count.div_ceil(tile) * heads * parts * threads;
                // SAFETY: the grid covers the query slice and every logical or physical KV row is allocated.
                unsafe {
                    if local {
                        kernels.run(&mut dev, name, &args, p, grid, threads)?;
                    } else {
                        kernels.run_paged(&mut dev, name, &args, &page_table, p, grid, threads)?;
                    }
                }
                let result = dev
                    .read(&out)?
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>();
                assert!(result[len..].iter().all(|v| v.is_nan()));
                results.push(result);
            }
            for (i, (&a, &b)) in results[0][..len].iter().zip(&results[1]).enumerate() {
                assert!(
                    a == b || (a - b).abs() < 3e-5 * (1. + a.abs()),
                    "local={local} position={position} offset={offset} index={i} reference={a} tensor={b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and cuBLAS"]
fn split_bf16_dense_projection_preserves_activation_residuals_and_offset() -> Result<()> {
    let mut dev = Cuda::new()?;
    if !dev.has_bf16_matmul() {
        return Ok(());
    }
    let kernels = Kernels::compile(&mut dev)?;
    let (batch, rows, cols, offset) = (35usize, 33usize, 64usize, 2usize);
    // Adjacent large terms nearly cancel. Rounding the inputs to a single BF16
    // would erase much of the result. Poison the unused prefix and output guard.
    let mut inputs = vec![f32::NAN; offset];
    inputs.extend((0..batch * cols).map(|i| 100.0 + (i * 13 % 97) as f32 / 1000.));
    let weights: Vec<_> = (0..rows * cols)
        .map(|i| {
            let w = ((i / 2 * 7 % 23) + 1) as f32 / 16.;
            half::bf16::from_f32(if i % 2 == 0 { w } else { -w }).to_bits()
        })
        .collect();
    let input = dev.upload(bytemuck::cast_slice(&inputs))?;
    let weight = dev.upload(bytemuck::cast_slice(&weights))?;
    let split = dev.allocate(batch * cols * 6)?;
    let products = dev.allocate(batch * rows * 12)?;
    let output = dev.upload(bytemuck::cast_slice(&vec![f32::NAN; batch * rows + 1]))?;
    // SAFETY: each writable buffer is disjoint. The kernels cover all logical
    // elements of the three input and output planes, including the partial tile.
    unsafe {
        kernels.run(
            &mut dev,
            "dense_split_bf16",
            &[&split, &input],
            Params::new(&[batch * cols, offset], &[]),
            batch * cols / 2,
            128,
        )?;
        dev.bf16_matmul(&products, &weight, &split, [3 * batch, rows, cols])?;
        kernels.run(
            &mut dev,
            "dense_merge_f32",
            &[&output, &products],
            Params::new(&[batch * rows], &[]),
            batch * rows,
            128,
        )?;
    }
    let bytes = dev.read(&output)?;
    let mut result = bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()));
    for input in inputs[offset..].chunks_exact(cols) {
        for row in weights.chunks_exact(cols) {
            let reference: f64 = row
                .iter()
                .zip(input)
                .map(|(w, x)| f64::from(half::bf16::from_bits(*w).to_f32()) * f64::from(*x))
                .sum();
            let actual = f64::from(result.next().unwrap());
            assert!((actual - reference).abs() < 1e-5, "{actual} vs {reference}");
        }
    }
    assert!(result.next().unwrap().is_nan());
    Ok(())
}
