//! Compare direct addressing with two chats owning alternating pages, through 256K history.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn main() -> anyhow::Result<()> {
    use anyhow::ensure;
    use rink_core::{Accelerator, Argument, paged_kv::PAGE_TOKENS};
    #[cfg(target_os = "linux")]
    use rink_cuda::Cuda as Device;
    #[cfg(target_os = "macos")]
    use rink_metal::Metal as Device;

    const CONTEXT: usize = 262_144;
    const HEADS: usize = 24;
    let mut device = Device::new()?;
    device.set_profiling(true);
    for (model, kv_heads, dim, source, paged_source) in [
        (
            "inkling",
            8,
            128,
            rink_inkling::kernels::SOURCE,
            rink_inkling::kernels::PAGED_SOURCE,
        ),
        (
            "bonsai",
            4,
            256,
            rink_bonsai::kernels::SOURCE,
            rink_bonsai::kernels::PAGED_SOURCE,
        ),
    ] {
        let inkling = model == "inkling";
        let stride = kv_heads * dim;
        let bytes = CONTEXT * stride * 2;
        let dense = (device.allocate(bytes)?, device.allocate(bytes)?);
        let interleaved = (device.allocate(bytes * 2)?, device.allocate(bytes * 2)?);
        let mut page_ids = Vec::new();
        for page in 0..CONTEXT / PAGE_TOKENS {
            let physical = 2 * page + 1;
            page_ids.extend_from_slice(&(physical as u32).to_le_bytes());
            // Put different signals at the start of each page. A wrong mapping
            // changes the partition output even though most rows have zero KV.
            let row: Vec<_> = (0..stride)
                .flat_map(|i| (0x3800 + ((page * 19 + i) % 1024) as u16).to_le_bytes())
                .collect();
            for (buffers, id) in [(&dense, page), (&interleaved, physical)] {
                let offset = id * PAGE_TOKENS * stride * 2;
                device.write(&buffers.0, offset, &row)?;
                device.write(&buffers.1, offset, &row)?;
            }
        }
        let table = device.upload(&page_ids)?;

        let shapes = if inkling {
            [(128, 128), (2048, 1024), (CONTEXT, 1), (CONTEXT, 4)]
        } else {
            [(128, 1), (2048, 8), (CONTEXT, 1), (CONTEXT, 4)]
        };
        for (context, batch) in shapes {
            let position = context - batch;
            let partition = if inkling {
                PAGE_TOKENS
            } else if context <= 4096 {
                32
            } else {
                256
            };
            let parts = context / partition;
            let (kernel, groups, group_size) =
                if cfg!(target_os = "linux") && inkling && batch == 1 && parts >= 32 {
                    ("attention_partition_heads3", batch * kv_heads * parts, 256)
                } else if inkling && (batch == 1 || parts < 8) {
                    ("attention_partition_prefetch", batch * HEADS * parts, 256)
                } else if inkling {
                    (
                        "attention_partition_queries4_heads3",
                        batch.div_ceil(4) * kv_heads * parts,
                        256,
                    )
                } else if cfg!(target_os = "linux") && partition == 256 {
                    ("attention_part_gqa", batch * kv_heads * parts, 256)
                } else {
                    ("attention_part", batch * HEADS * parts, 128)
                };
            let direct = device.compile(&source, kernel)?;
            let paged = device.compile(&paged_source, kernel)?;
            let previous = match kernel {
                "attention_partition_heads3" => Some((
                    device.compile(&paged_source, "attention_partition_prefetch")?,
                    256,
                )),
                "attention_part_gqa" => {
                    Some((device.compile(&paged_source, "attention_part")?, 128))
                }
                _ => None,
            };
            let query_value = if inkling {
                0.125f32.to_le_bytes().to_vec()
            } else {
                0x3000u16.to_le_bytes().to_vec()
            };
            let q = device.upload(&query_value.repeat(batch * HEADS * dim))?;
            let fresh_k = device.allocate(batch * stride * 4)?;
            let fresh_v = device.allocate(batch * stride * 4)?;
            let rel = device.allocate(batch * HEADS * 4)?;
            let profiles = device.allocate(4)?;
            let out = device.allocate(batch * HEADS * parts * (dim + 2) * 4)?;
            let mut params = [0u32; 32];
            let ints = if inkling {
                vec![
                    HEADS, kv_heads, dim, position, context, context, 1, 1, parts, batch, 1,
                ]
            } else {
                params[16] = (dim as f32).sqrt().recip().to_bits();
                vec![
                    parts,
                    dim,
                    HEADS,
                    kv_heads,
                    position + 1,
                    0,
                    batch,
                    partition,
                ]
            };
            for (dst, src) in params.iter_mut().zip(ints) {
                *dst = src as u32;
            }
            let params: Vec<_> = params.into_iter().flat_map(u32::to_le_bytes).collect();
            let mut reference = Vec::new();
            let modes = 2 + usize::from(previous.is_some());
            let mut times = vec![Vec::new(); modes];
            for trial in 0..9 {
                for step in 0..modes {
                    let mode = (trial + step) % modes;
                    let (keys, values) = if mode == 0 { &dense } else { &interleaved };
                    let buffers = if inkling {
                        vec![&out, &q, keys, values, &fresh_k, &fresh_v, &rel, &profiles]
                    } else {
                        vec![&q, keys, values, &out]
                    };
                    let mut args = std::array::from_fn::<_, 16, _>(|_| Argument::Skip);
                    if mode != 0 {
                        args[buffers.len()] = Argument::Buffer(&table);
                    }
                    for (dst, buf) in args.iter_mut().zip(buffers) {
                        *dst = Argument::Buffer(buf);
                    }
                    args[15] = Argument::Bytes(&params);
                    let (entry, blocks, threads) = match mode {
                        0 => (&direct, groups, group_size),
                        1 => (&paged, groups, group_size),
                        _ => {
                            let (entry, threads) = previous.as_ref().unwrap();
                            (entry, batch * HEADS * parts, *threads)
                        }
                    };
                    device.reset_stats();
                    // SAFETY: native full-attention geometry, initialized FP16
                    // rows, complete page table and one output per partition.
                    unsafe {
                        device.dispatch(entry, &args, blocks * threads, threads)?;
                    }
                    device.synchronize()?;
                    if trial == 0 {
                        let result = device.read(&out)?;
                        if mode == 0 {
                            reference = result;
                        } else {
                            ensure!(
                                reference == result,
                                "{model} context {context} batch {batch} mode {mode} partition mismatch"
                            );
                        }
                    } else {
                        times[mode].push(device.stats().gpu_seconds * 1000.);
                    }
                }
            }
            let medians: Vec<_> = times
                .into_iter()
                .map(|mut t| {
                    t.sort_by(f64::total_cmp);
                    (t[3] + t[4]) / 2.
                })
                .collect();
            let (before, after) = (medians[0], medians[1]);
            let prior = medians
                .get(2)
                .map_or_else(String::new, |ms| format!(", prior interleaved {ms:.3} ms"));
            println!(
                "{model} {context} history, {batch} queries: direct {before:.3} ms, interleaved {after:.3} ms ({:+.1}%){prior}",
                100. * (after / before - 1.)
            );
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn main() {
    eprintln!("This benchmark requires Metal or CUDA.");
}
