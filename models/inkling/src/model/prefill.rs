use rink_core::AcceleratorKind;

pub(super) fn block_read_shards(backend: AcceleratorKind, batch: usize, width: usize) -> usize {
    let limit = match (backend, batch) {
        (_, 0..8) => 8,
        (AcceleratorKind::Cuda, 128..) => 1,
        _ => 4,
    };
    width.div_ceil(256).min(limit)
}

pub(super) struct GroupedProjection {
    pub kernel: &'static str,
    pub row_tile: usize,
    pub threads: usize,
    pub split_input: bool,
}

impl GroupedProjection {
    pub fn select(
        backend: AcceleratorKind,
        tile: usize,
        rows: usize,
        cols: usize,
        top: usize,
        format: usize,
        down: bool,
    ) -> Self {
        let native = rows == 2304 && top == 8 && cols == if down { 1152 } else { 2304 };
        let (kernel, row_tile, threads, split_input) = match (backend, tile) {
            (AcceleratorKind::Cuda, 32) if native && format < 2 => {
                let kernel = match (format, down) {
                    (0, false) => "expert_cuda_nvfp4_up",
                    (0, true) => "expert_cuda_nvfp4_down",
                    (_, false) => "expert_cuda_mxfp8_up",
                    (_, true) => "expert_cuda_mxfp8_down",
                };
                (kernel, 64, 128, true)
            }
            (AcceleratorKind::Cuda, 8)
                if format == 0 && cols % 32 == 0 && cols >= 512 && rows >= 1024 =>
            {
                ("expert_cuda_nvfp4", 128, 128, false)
            }
            (AcceleratorKind::Metal, 64) if native && format < 2 => {
                let kernel = match (format, down) {
                    (0, false) => "expert_prefill_nvfp4_up",
                    (0, true) => "expert_prefill_nvfp4_down",
                    (_, false) => "expert_prefill_mxfp8_up",
                    (_, true) => "expert_prefill_mxfp8_down",
                };
                (kernel, 64, 128, false)
            }
            (_, 64) => ("expert_matmul_prefill", 64, 256, false),
            (_, 32) => ("expert_matmul_m32k32", 32, 256, false),
            _ if format == 0 => ("expert_matmul_nvfp4", 32, 128, false),
            _ => ("expert_matmul_tiled", 32, 128, false),
        };
        Self {
            kernel,
            row_tile,
            threads,
            split_input,
        }
    }
}

/// Select the partition kernel before slicing a prompt. All backends produce
/// the same per-partition maximum, denominator and value vector for the merge.
pub(super) fn attention_partition(
    backend: AcceleratorKind,
    local: bool,
    geometry: &[usize; 12],
) -> (&'static str, usize, usize, usize) {
    let &[
        heads,
        kv_heads,
        dim,
        _,
        capacity,
        length,
        rel_dim,
        _,
        parts,
        batch,
        fp16,
        _,
    ] = geometry;
    let grouped = dim == 128 && heads == 3 * kv_heads;
    if backend == AcceleratorKind::Cuda {
        if batch >= 32 && dim == 128 && rel_dim == 16 && fp16 == 1 {
            return (
                "attention_prompt_tensor",
                128,
                if local { 16 } else { 64 },
                heads,
            );
        }
        if !local && grouped && batch < 4 && parts >= 32 {
            return ("attention_partition_heads3", 256, 1, kv_heads);
        }
    }
    if local && grouped && batch >= 128 && capacity >= 132 && length == capacity {
        (
            "attention_partition_local_queries4_heads3",
            256,
            4,
            kv_heads,
        )
    } else if local && grouped && batch >= 4 {
        ("attention_partition_heads3", 256, 1, kv_heads)
    } else if !local && grouped && batch >= 4 && parts >= 8 {
        ("attention_partition_queries4_heads3", 256, 4, kv_heads)
    } else if !local && dim == 128 && batch >= 4 && parts >= 8 {
        ("attention_partition_queries4", 256, 4, heads)
    } else if batch == 1 && parts <= 2 {
        ("attention_partition_wide", 512, 1, heads)
    } else {
        ("attention_partition_prefetch", 256, 1, heads)
    }
}
