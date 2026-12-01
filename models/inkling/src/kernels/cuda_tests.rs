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

#[test]
#[ignore = "requires CUDA"]
fn nvfp4_prompt_tiles_gather_the_right_weights_and_routed_slots() -> Result<()> {
    let mut dev = Cuda::new()?;
    let kernels = Kernels::compile(&mut dev)?;
    let (batch, top, rows) = (35usize, 8usize, 2304usize);
    let counts = [15usize, 33];
    let slot = |expert: usize, i: usize| top * ((11 * i + 3) % batch) + expert;
    let mut groups = vec![0u32; counts.len() * (batch + 1)];
    for (expert, &count) in counts.iter().enumerate() {
        let group = &mut groups[expert * (batch + 1)..];
        group[0] = count as u32;
        for i in 0..count {
            group[i + 1] = slot(expert, i) as u32;
        }
    }
    let groups = dev.upload(bytemuck::cast_slice(&groups))?;
    let tiles = dev.upload(bytemuck::cast_slice(&[3u32, 0, 0, 1, 0, 1, 32]))?;
    let factors = dev.upload(bytemuck::cast_slice(&[0.5f32, 2.]))?;
    let pairs = dev.allocate(65536 * 4)?;
    // SAFETY: each thread initializes one entry of the packed weight table.
    unsafe {
        kernels.run(
            &mut dev,
            "nvfp4_packed_pairs",
            &[&pairs],
            Params::default(),
            65536,
            128,
        )?
    };
    for (down, cols) in [(false, 2304), (true, 1152)] {
        let elements = counts.len() * rows * cols;
        let codes: Vec<u8> = (0..elements / 2)
            .map(|i| (i * 37 + i / 11 + i / cols) as u8)
            .collect();
        let scales: Vec<u8> = (0..elements / 16).map(|i| [48, 56, 64][i % 3]).collect();
        let inputs: Vec<_> = (0..batch * cols * if down { top } else { 1 })
            .map(|i| ((i * 3 % 31) as f32 - 15.) / 8.)
            .collect();
        let w = dev.upload(&codes)?;
        let scale = dev.upload(&scales)?;
        let x = dev.upload(bytemuck::cast_slice(&inputs))?;
        let split = dev.allocate(inputs.len() * 6)?;
        let out = dev.upload(bytemuck::cast_slice(&vec![f32::NAN; batch * top * rows]))?;
        let kernel = if down {
            "expert_cuda_nvfp4_down"
        } else {
            "expert_cuda_nvfp4_up"
        };
        // SAFETY: the three tiles cover two distinct experts. Every listed slot belongs
        // to the input batch and the output has room for all eight routes per token.
        unsafe {
            kernels.run(
                &mut dev,
                "dense_split_bf16",
                &[&split, &x],
                Params::new(&[inputs.len(), 0], &[]),
                inputs.len() / 2,
                128,
            )?;
            kernels.run(
                &mut dev,
                kernel,
                &[&out, &w, &scale, &factors, &split, &groups, &tiles, &pairs],
                Params::new(&[rows, cols, top, 0, usize::from(down), batch], &[]),
                3 * (rows / 64) * 128,
                128,
            )?;
        }
        let bytes = dev.read(&out)?;
        let value = |i: usize| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        for (expert, &count) in counts.iter().enumerate() {
            for i in 0..count {
                let slot = slot(expert, i);
                let input = if down { slot } else { slot / top } * cols;
                for row in [0, 7, 8, 15, 16, 31, 63, 64, 127, 128, 1151, 2303] {
                    let base = (expert * rows + row) * cols;
                    let mut sum = 0.;
                    for k in 0..cols {
                        let j = base + k;
                        let nibble = (codes[j / 2] >> (4 * (j % 2))) & 15;
                        let level = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][usize::from(nibble & 7)];
                        let scale = [0.5, 1., 2.][(j / 16) % 3];
                        sum +=
                            inputs[input + k] * level * scale * if nibble < 8 { 1. } else { -1. };
                    }
                    assert_eq!(
                        value(slot * rows + row),
                        sum * [0.5, 2.][expert],
                        "{kernel} slot {slot} row {row}"
                    );
                }
            }
        }
        for token in 0..batch {
            assert!(value((token * top + 2) * rows).is_nan());
        }
    }
    Ok(())
}
