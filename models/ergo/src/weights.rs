use super::config::Config;
use anyhow::{Result, ensure};
use rink_core::{Accelerator, checkpoint::Checkpoint};
use rink_cuda::{Cuda, CudaBuffer as B};
use safetensors::{Dtype, tensor::TensorView};
use std::ops::Range;

struct Loader<'a> {
    checkpoint: &'a Checkpoint,
    gpu: &'a mut Cuda,
    prefix: String,
    rank: usize,
    ranks: usize,
}
impl Loader<'_> {
    fn view(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<TensorView<'_>> {
        let name = format!("{}{name}", self.prefix);
        let tensor = self.checkpoint.tensor(&name)?;
        ensure!(
            tensor.dtype() == dtype && tensor.shape() == shape,
            "{name}: expected {shape:?} {dtype:?}, got {:?} {:?}",
            tensor.shape(),
            tensor.dtype()
        );
        Ok(tensor)
    }
    fn tensor(&mut self, name: &str, dtype: Dtype, shape: &[usize], shard: bool) -> Result<B> {
        let t = self.checkpoint.tensor(&format!("{}{name}", self.prefix))?;
        ensure!(
            t.dtype() == dtype && t.shape() == shape,
            "unexpected shape or dtype for {}{name}",
            self.prefix
        );
        let mut data = t.data();
        if shard {
            ensure!(shape[0] % self.ranks == 0, "invalid first-axis shard");
            let bytes = data.len() / self.ranks;
            data = &data[self.rank * bytes..(self.rank + 1) * bytes];
        }
        Ok(self.gpu.upload(data)?)
    }
    fn vector(&mut self, name: &str, width: usize) -> Result<B> {
        self.tensor(name, Dtype::F32, &[width], false)
    }
    fn rows(&self, len: usize) -> Range<usize> {
        self.rank * (len / self.ranks)..(self.rank + 1) * (len / self.ranks)
    }
    // All BLAS weights are prepared as [out, in] once on load.
    fn matrix(
        &mut self,
        name: &str,
        shape: [usize; 2],
        transpose: bool,
        out: Range<usize>,
        input: Range<usize>,
    ) -> Result<B> {
        let t = self.view(name, Dtype::BF16, &shape)?;
        let src = t.data();
        let mut bytes = Vec::with_capacity(out.len() * input.len() * 2);
        if transpose {
            bytes.resize(out.len() * input.len() * 2, 0);
            let width = input.len();
            for first in (out.clone()).step_by(32) {
                let last = (first + 32).min(out.end);
                for col in input.clone() {
                    for row in first..last {
                        let src_offset = 2 * (col * shape[1] + row);
                        let dst_offset = 2 * ((row - out.start) * width + col - input.start);
                        bytes[dst_offset..dst_offset + 2]
                            .copy_from_slice(&src[src_offset..src_offset + 2]);
                    }
                }
            }
        } else {
            for row in out {
                let base = row * shape[1];
                bytes.extend_from_slice(&src[2 * (base + input.start)..2 * (base + input.end)]);
            }
        }
        Ok(self.gpu.upload(&bytes)?)
    }
    fn qkv(&mut self, c: &Config) -> Result<B> {
        let q = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let t = self.view(
            "attention.wqkv.weight",
            Dtype::BF16,
            &[q + 2 * kv, c.hidden_size],
        )?;
        let stride = c.hidden_size * 2;
        let mut bytes = Vec::with_capacity(t.data().len() / self.ranks);
        for (start, width) in [(0, q), (q, kv), (q + kv, kv)] {
            let rows = self.rows(width);
            bytes.extend_from_slice(
                &t.data()[(start + rows.start) * stride..(start + rows.end) * stride],
            );
        }
        Ok(self.gpu.upload(&bytes)?)
    }
    fn mlp(&mut self, width: usize, hidden: usize, shared: bool) -> Result<Dense> {
        let rows = self.rows(width);
        let (up, down) = if shared {
            (
                self.matrix(
                    "feed_forward.shared_up_proj",
                    [hidden, width],
                    true,
                    rows.clone(),
                    0..hidden,
                )?,
                self.matrix(
                    "feed_forward.shared_down_proj",
                    [width, hidden],
                    true,
                    0..hidden,
                    rows,
                )?,
            )
        } else {
            (
                self.tensor(
                    "feed_forward.up.weight",
                    Dtype::BF16,
                    &[width, hidden],
                    true,
                )?,
                self.matrix(
                    "feed_forward.down.weight",
                    [hidden, width],
                    false,
                    0..hidden,
                    rows,
                )?,
            )
        };
        Ok(Dense {
            up,
            down,
            width: width / self.ranks,
        })
    }
}
pub(super) struct Dense {
    pub up: B,
    pub down: B,
    pub width: usize,
}
pub(super) struct Experts {
    pub gate: B,
    pub bias: B,
    pub up: B,
    pub up_scales: B,
    pub down: B,
    pub down_scales: B,
    pub scales: B,
    pub shared_scale: B,
}
pub(super) struct Layer {
    pub input_norm: B,
    pub qkv: B,
    pub q_norm: B,
    pub k_norm: B,
    pub output: B,
    pub attn_norm: B,
    pub attn_gate: B,
    pub ffn_norm: B,
    pub post_norm: B,
    pub ffn_gate: B,
    pub dense: Dense,
    pub experts: Option<Experts>,
}
pub(super) struct Weights {
    pub embed: B,
    pub head: B,
    pub norm: B,
    pub layers: Vec<Layer>,
}
impl Weights {
    pub fn load(
        gpu: &mut Cuda,
        checkpoint: &Checkpoint,
        c: &Config,
        rank: usize,
        ranks: usize,
    ) -> Result<Self> {
        let mut l = Loader {
            checkpoint,
            gpu,
            prefix: String::new(),
            rank,
            ranks,
        };
        let h = c.hidden_size;
        let embed = l.tensor(
            "tok_embeddings.weight",
            Dtype::F32,
            &[c.vocab_size, h],
            true,
        )?;
        let head = l.tensor("output.weight", Dtype::BF16, &[c.vocab_size, h], true)?;
        let norm = l.vector("norm.weight", h)?;
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            l.prefix = format!("layers.{i}.");
            let moe = i >= c.num_dense_blocks;
            let dense = l.mlp(
                if moe {
                    c.shared_intermediate_size
                } else {
                    c.first_dense_intermediate_size
                },
                h,
                moe,
            )?;
            let (e, m) = (c.num_experts, c.moe_intermediate_size);
            let experts = if moe {
                Some(Experts {
                    gate: l.matrix("feed_forward.gate_kernel", [h, e], true, 0..e, 0..h)?,
                    bias: l.vector("feed_forward.router_bias", e)?,
                    up: l.tensor("feed_forward.up_proj", Dtype::U8, &[e, m, h / 2], true)?,
                    up_scales: l.tensor(
                        "feed_forward.up_proj_scale",
                        Dtype::U8,
                        &[e, m, h / 32],
                        true,
                    )?,
                    down: l.tensor("feed_forward.down_proj", Dtype::U8, &[e, h, m / 2], true)?,
                    down_scales: l.tensor(
                        "feed_forward.down_proj_scale",
                        Dtype::U8,
                        &[e, h, m / 32],
                        true,
                    )?,
                    scales: l.tensor(
                        "feed_forward.expert_output_norm.scale",
                        Dtype::F32,
                        &[e, h],
                        true,
                    )?,
                    shared_scale: l.vector("feed_forward.shared_expert_output_norm.scale", h)?,
                })
            } else {
                None
            };
            let q = c.num_attention_heads * c.head_dim;
            layers.push(Layer {
                qkv: l.qkv(c)?,
                q_norm: l.vector("attention.q_norm.weight", c.head_dim)?,
                k_norm: l.vector("attention.k_norm.weight", c.head_dim)?,
                output: l.matrix("attention.wo.weight", [h, q], false, 0..h, l.rows(q))?,
                input_norm: l.vector("attention_norm.weight", h)?,
                attn_norm: l.vector("post_attention_norm.weight", h)?,
                attn_gate: l.vector("post_attention_residual.scale", h)?,
                ffn_norm: l.vector("ffn_norm.weight", h)?,
                post_norm: l.vector("post_ffn_norm.weight", h)?,
                ffn_gate: l.vector("post_ffn_residual.scale", h)?,
                dense,
                experts,
            });
        }
        Ok(Self {
            embed,
            head,
            norm,
            layers,
        })
    }
}
