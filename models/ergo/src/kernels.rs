use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use rink_core::{Accelerator, Argument, KernelSource};
use rink_cuda::{Cuda, CudaBuffer as B, CudaKernel};
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(super) struct Params {
    pub rows: i32,
    pub hidden: i32,
    pub heads: i32,
    pub kv: i32,
    pub position: i32,
    pub window: i32,
    pub ring: i32,
    pub parts: i32,
    pub experts: i32,
    pub first_expert: i32,
    pub local_experts: i32,
    pub topk: i32,
    pub input: i32,
    pub output: i32,
    pub first_vocab: i32,
    pub vocab: i32,
    pub eps: f32,
    pub theta: f32,
    pub scale: f32,
    pub routed_scale: f32,
    pub routed_input: i32,
    pub thinking: i32,
    pub layer: i32,
}
pub(super) struct Kernels(HashMap<&'static str, CudaKernel>);
impl Kernels {
    pub fn load(gpu: &mut Cuda) -> Result<Self> {
        let source = KernelSource {
            name: "ergo",
            metal: None,
            cuda: Some(include_str!("kernels.cu")),
            subgroup_size: Some(32),
        };
        let mut kernels = HashMap::new();
        for name in [
            "pack_experts",
            "embed",
            "peer_sum",
            "input_norm",
            "boundary",
            "branch_stats",
            "add_shared_stats",
            "mix_residual",
            "finish_norm",
            "residual_coefficients",
            "relu2",
            "prepare_qkv",
            "decode_qkv",
            "decode_attention",
            "decode_merge",
            "attention",
            "attention_tile",
            "merge_attention",
            "route",
            "mx_activation",
            "bucket_routes",
            "make_tiles",
            "pack_routed",
            "grouped_up",
            "grouped_down",
            "decode_expert_up",
            "decode_expert_down",
            "expert_up",
            "expert_down",
            "expert_norm",
            "combine",
            "shared_add",
            "argmax",
        ] {
            kernels.insert(name, gpu.compile(&source, name)?);
        }
        Ok(Self(kernels))
    }
    // All call sites use weights validated against the checkpoint shape and dimensioned
    // scratch buffers. Extra lanes have bounds guards in the elementwise kernels.
    pub fn launch(
        &self,
        gpu: &mut Cuda,
        name: &str,
        buffers: &[&B],
        p: Params,
        threads: usize,
        group: usize,
    ) -> Result<()> {
        let mut args = std::array::from_fn::<_, 9, _>(|_| Argument::Skip);
        let n = buffers.len();
        for (slot, b) in args.iter_mut().zip(buffers) {
            *slot = Argument::Buffer(*b);
        }
        args[n] = Argument::Bytes(bytemuck::bytes_of(&p));
        unsafe { gpu.dispatch(&self.0[name], &args[..=n], threads, group) }
    }
}
