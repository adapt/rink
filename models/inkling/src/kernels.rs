//! The model owns shader source and its ABI. A CUDA implementation can add a source
//! variant here without changing the model's execution graph or the core crate.
use bytemuck::{Pod, Zeroable};
use rink_core::{Accelerator, Argument, KernelSource, Result};
use std::collections::HashMap;

pub const SOURCE: KernelSource<'static> = KernelSource {
    name: "inkling-2-mini-v1",
    metal: Some(concat!(
        include_str!("kernels.metal"),
        "\n",
        include_str!("vision.metal"),
        "\n",
        include_str!("vision_attention.metal"),
        "\n",
        include_str!("prefill_attention.metal"),
        "\n",
        include_str!("prefill_matmul.metal")
    )),
    cuda: rink_core::cuda_source!("kernels.cu"),
    subgroup_size: Some(32),
};

/// Optional newer Metal primitives; failure to compile retains the base kernels.
pub const TENSOR_SOURCE: KernelSource<'static> = KernelSource {
    name: "inkling-2-mini-tensor-v1",
    metal: Some(include_str!("prefill_tensor.metal")),
    cuda: None,
    subgroup_size: Some(32),
};

/// Full-attention kernels used by every model entry point.
pub const PAGED_SOURCE: KernelSource<'static> = KernelSource {
    name: "inkling-paged-kv",
    metal: Some(concat!(
        "#define RINK_PAGED_KV 1\n",
        include_str!("kernels.metal"),
        "\n",
        include_str!("prefill_attention.metal")
    )),
    cuda: rink_core::cuda_source!("paged.cu"),
    subgroup_size: Some(32),
};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub struct Params {
    pub u: [u32; 16],
    pub f: [f32; 16],
}
impl Params {
    pub fn new(ints: &[usize], floats: &[f32]) -> Self {
        let mut p = Self::default();
        for (dst, &src) in p.u.iter_mut().zip(ints) {
            *dst = u32::try_from(src).expect("validated kernel dimension");
        }
        p.f[..floats.len()].copy_from_slice(floats);
        p
    }
}

pub struct Kernels<A: Accelerator> {
    paged: HashMap<&'static str, A::Kernel>,
    entries: HashMap<&'static str, A::Kernel>,
}
impl<A: Accelerator> Kernels<A> {
    pub fn compile(device: &mut A) -> Result<Self> {
        let mut entries = HashMap::new();
        for name in [
            "vision_positions",
            "vision_norm",
            "vision_bias",
            "vision_residual",
            "vision_rope",
            "vision_attention",
            "vision_attention_64x16",
            "vision_attention_64x32",
            "vision_attention_64x64",
            "nvfp4_decode_table",
            "expert_matvec_nvfp4",
            "expert_swiglu_nvfp4",
            "expert_matvec_mxfp8_native",
            "expert_swiglu_mxfp8_native",
            "matvec_scalar_bf16_2304",
            "matvec_scalar_bf16_4608",
            "matvec_bf16_2304",
            "matvec_bf16_3072",
            "copy_vec",
            "embedding",
            "embedding_batch",
            "matvec",
            "matvec_prefetch",
            "matvec4",
            "matvec_packed",
            "matmul",
            "matmul_tiled",
            "matmul_packed",
            "matmul_prefill_m32",
            "matmul_prefill_m64",
            "matmul_prefill_compact",
            "expert_matmul_prefill",
            "expert_prefill_nvfp4_up",
            "expert_prefill_nvfp4_down",
            "expert_prefill_mxfp8_up",
            "expert_prefill_mxfp8_down",
            "cache_write",
            "attention_partition",
            "attention_partition_wide",
            "attention_partition_prefetch",
            "attention_partition_queries4",
            "attention_partition_heads3",
            "attention_partition_queries4_heads3",
            "attention_partition_local_queries4_heads3",
            "attention_finish",
            "attention_finish_cached",
            "rms",
            "rms_parallel",
            "clip",
            "add",
            "block_read",
            "block_read_parallel",
            "block_read_prefetch",
            "concat_norm",
            "concat_norm_parallel",
            "controller",
            "controller_matvec",
            "controller_matmul",
            "convolution",
            "convolution_prefill",
            "convolution_commit",
            "residual_convolution",
            "attn_scores",
            "attn_values",
            "gate",
            "route",
            "route_parallel",
            "expert_matvec",
            "expert_swiglu_matvec",
            "expert_groups",
            "expert_tiles",
            "expert_matmul",
            "expert_matmul_tiled",
            "expert_matmul_nvfp4",
            "expert_matmul_m32k32",
            "swiglu",
            "expert_sum",
            "softcap",
            "argmax_partial",
            "argmax_finish",
        ] {
            entries.insert(name, device.compile(&SOURCE, name)?);
        }
        if device.kind() == rink_core::AcceleratorKind::Cuda {
            for name in [
                "matvec_bf16_cooperative",
                "matmul_cuda_bf16",
                "dense_split_bf16",
                "dense_merge_f32",
                "expert_cuda_nvfp4",
                "expert_cuda_nvfp4_up",
                "expert_cuda_nvfp4_down",
                "expert_cuda_mxfp8_up",
                "expert_cuda_mxfp8_down",
                "nvfp4_packed_pairs",
                "attention_prompt_tensor",
            ] {
                entries.insert(name, device.compile(&SOURCE, name)?);
            }
        }
        if let Ok(kernel) = device.compile(&TENSOR_SOURCE, "matmul_prefill_tensor") {
            entries.insert("matmul_prefill_tensor", kernel);
        }
        let mut paged = HashMap::new();
        for name in [
            "cache_write",
            "attention_partition_wide",
            "attention_partition_heads3",
            "attention_partition_prefetch",
            "attention_partition_queries4",
            "attention_partition_queries4_heads3",
        ] {
            paged.insert(name, device.compile(&PAGED_SOURCE, name)?);
        }
        if device.kind() == rink_core::AcceleratorKind::Cuda {
            paged.insert(
                "attention_prompt_tensor",
                device.compile(&PAGED_SOURCE, "attention_prompt_tensor")?,
            );
        }
        Ok(Self { entries, paged })
    }

    pub fn has_tensor_prefill(&self) -> bool {
        self.entries.contains_key("matmul_prefill_tensor")
    }

    /// # Safety
    /// Buffers, dimensions and dispatch geometry must match the documented shader ABI.
    pub unsafe fn run(
        &self,
        device: &mut A,
        name: &str,
        buffers: &[&A::Buffer],
        p: Params,
        threads: usize,
        group: usize,
    ) -> Result<()> {
        assert!(
            buffers.len() <= 15,
            "kernel buffers overlap parameter binding"
        );
        let mut args = std::array::from_fn::<_, 16, _>(|_| Argument::Skip);
        for (slot, buffer) in args.iter_mut().zip(buffers) {
            *slot = Argument::Buffer(*buffer);
        }
        // Parameter block is always binding 15.
        args[15] = Argument::Bytes(bytemuck::bytes_of(&p));
        // SAFETY: forwarded caller contract; argument bytes live until dispatch copies them.
        unsafe { device.dispatch(&self.entries[name], &args, threads, group) }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn run_paged(
        &self,
        device: &mut A,
        name: &str,
        buffers: &[&A::Buffer],
        pages: &A::Buffer,
        p: Params,
        threads: usize,
        group: usize,
    ) -> Result<()> {
        assert!(
            buffers.len() < 15,
            "kernel buffers overlap parameter binding"
        );
        let mut args = std::array::from_fn::<_, 16, _>(|_| Argument::Skip);
        for (slot, buffer) in args.iter_mut().zip(buffers) {
            *slot = Argument::Buffer(*buffer);
        }
        // Parameter block is always binding 15.
        args[buffers.len()] = Argument::Buffer(pages);
        let kernel = &self.paged[name];
        args[15] = Argument::Bytes(bytemuck::bytes_of(&p));
        // SAFETY: forwarded caller contract; argument bytes live until dispatch copies them.
        unsafe { device.dispatch(kernel, &args, threads, group) }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod cuda_tests;
