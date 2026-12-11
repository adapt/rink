use crate::{image::Image, kernels::Kernels};
use anyhow::{Result, ensure};
use half::bf16;
use rink_core::{Accelerator, checkpoint::Checkpoint};
use rink_metal::{Metal, MetalBuffer as B};
use safetensors::{Dtype, tensor::TensorView};

struct Linear {
    w: B,
    b: B,
    cols: usize,
    rows: usize,
}
struct Norm {
    w: B,
    b: B,
}
struct Block {
    n1: Norm,
    n2: Norm,
    qkv: Linear,
    out: Linear,
    up: Linear,
    down: Linear,
}
pub struct Vision {
    patch: Linear,
    pos: B,
    blocks: Vec<Block>,
    norm: Norm,
    up: Linear,
    down: Linear,
}
struct Loader<'a> {
    d: &'a mut Metal,
    c: &'a Checkpoint,
}
impl Loader<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<TensorView<'_>> {
        let v = self.c.tensor(&format!("model.visual.{name}"))?;
        ensure!(
            v.dtype() == Dtype::BF16 && v.shape() == shape,
            "unexpected vision tensor {name}"
        );
        Ok(v)
    }
    fn vector(&mut self, name: &str, n: usize) -> Result<B> {
        let v = self.tensor(name, &[n])?;
        let data: Vec<f32> = v
            .data()
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        self.d.upload(bytemuck::cast_slice(&data))
    }
    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        let v = self.c.tensor(&format!("model.visual.{name}.weight"))?;
        ensure!(
            v.dtype() == Dtype::BF16 && v.shape() == [rows, cols],
            "unexpected vision projection {name}"
        );
        Ok(Linear {
            w: self.d.upload(v.data())?,
            b: self.vector(&format!("{name}.bias"), rows)?,
            rows,
            cols,
        })
    }
    fn norm(&mut self, name: &str) -> Result<Norm> {
        Ok(Norm {
            w: self.vector(&format!("{name}.weight"), 1152)?,
            b: self.vector(&format!("{name}.bias"), 1152)?,
        })
    }
}
impl Vision {
    pub fn load(d: &mut Metal, c: &Checkpoint) -> Result<Self> {
        let mut l = Loader { d, c };
        let v = l.tensor("patch_embed.proj.weight", &[1152, 3, 2, 16, 16])?;
        let mut folded = Vec::with_capacity(1152 * 768);
        for channels in v.data().chunks_exact(1024) {
            for j in (0..512).step_by(2) {
                let a = bf16::from_le_bytes([channels[j], channels[j + 1]]).to_f32();
                let b = bf16::from_le_bytes([channels[j + 512], channels[j + 513]]).to_f32();
                folded.push(bf16::from_f32(a + b).to_bits());
            }
        }
        let patch = Linear {
            w: l.d.upload(bytemuck::cast_slice(&folded))?,
            b: l.vector("patch_embed.proj.bias", 1152)?,
            cols: 768,
            rows: 1152,
        };
        let pos = c.tensor("model.visual.pos_embed.weight")?;
        ensure!(
            pos.dtype() == Dtype::BF16 && pos.shape() == [2304, 1152],
            "unexpected vision positional embeddings"
        );
        let pos = l.d.upload(pos.data())?;
        let mut blocks = Vec::new();
        for i in 0..27 {
            let name = format!("blocks.{i}");
            blocks.push(Block {
                n1: l.norm(&format!("{name}.norm1"))?,
                n2: l.norm(&format!("{name}.norm2"))?,
                qkv: l.linear(&format!("{name}.attn.qkv"), 3456, 1152)?,
                out: l.linear(&format!("{name}.attn.proj"), 1152, 1152)?,
                up: l.linear(&format!("{name}.mlp.linear_fc1"), 4304, 1152)?,
                down: l.linear(&format!("{name}.mlp.linear_fc2"), 1152, 4304)?,
            });
        }
        Ok(Self {
            patch,
            pos,
            blocks,
            norm: l.norm("merger.norm")?,
            up: l.linear("merger.linear_fc1", 4608, 4608)?,
            down: l.linear("merger.linear_fc2", 2048, 4608)?,
        })
    }
    pub fn encode(&self, d: &mut Metal, k: &Kernels, image: &Image) -> Result<B> {
        let cells = image.tokens();
        let n = cells * 4;
        let pixels = d.upload(bytemuck::cast_slice(&image.patches))?;
        let mut array = |width| d.allocate(width * n * 4);
        let hidden = array(1152usize)?;
        let normalized = array(1152)?;
        let qkv = array(3456)?;
        let attn = array(1152)?;
        let mid = array(4304)?;
        let features = d.allocate(cells * 2048 * 4)?;
        let mm =
            |d: &mut Metal, w: &Linear, out: &B, input: &B, add: &B, mode: usize, count: usize| {
                k.run(
                    d,
                    "vision_mm",
                    &[out, &w.w, input, &w.b, add],
                    &[w.cols, w.rows, count, mode],
                    count.div_ceil(16) * w.rows.div_ceil(32) * 256,
                    256,
                )
            };
        let norm = |d: &mut Metal, w: &Norm| {
            k.run(
                d,
                "vision_norm",
                &[&normalized, &hidden, &w.w, &w.b],
                &[n],
                n * 32,
                128,
            )
        };
        mm(d, &self.patch, &hidden, &pixels, &pixels, 0, n)?;
        k.run(
            d,
            "vision_position",
            &[&hidden, &self.pos],
            &[n, image.width, image.height],
            n * 1152,
            128,
        )?;
        for block in &self.blocks {
            norm(d, &block.n1)?;
            mm(d, &block.qkv, &qkv, &normalized, &hidden, 0, n)?;
            k.run(
                d,
                "vision_rope",
                &[&qkv],
                &[n, image.width],
                n * 32 * 36,
                128,
            )?;
            // Bound each command buffer's quadratic attention work on large images.
            let queries = (16 * 1024 * 1024 / n).clamp(1, n);
            for first in (0..n).step_by(queries) {
                let count = queries.min(n - first);
                k.run(
                    d,
                    "vision_attention",
                    &[&attn, &qkv],
                    &[n, first],
                    count * 16 * 32,
                    128,
                )?;
                if n >= 4096 {
                    d.synchronize()?;
                }
            }
            mm(d, &block.out, &hidden, &attn, &hidden, 1, n)?;
            norm(d, &block.n2)?;
            mm(d, &block.up, &mid, &normalized, &hidden, 2, n)?;
            mm(d, &block.down, &hidden, &mid, &hidden, 1, n)?;
        }
        norm(d, &self.norm)?;
        mm(d, &self.up, &mid, &normalized, &hidden, 3, cells)?;
        mm(d, &self.down, &features, &mid, &hidden, 0, cells)?;
        Ok(features)
    }
}
