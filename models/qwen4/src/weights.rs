use crate::{EOS, VOCAB, kernels::Kernels};
use anyhow::{Result, ensure};
use rink_core::{Accelerator, checkpoint::Checkpoint};
use rink_metal::{Metal, MetalBuffer as B};
use safetensors::{Dtype, tensor::TensorView};
use std::path::Path;

fn view<'a>(ck: &'a Checkpoint, name: &str, shape: &[usize]) -> Result<TensorView<'a>> {
    let v = ck.tensor(name)?;
    ensure!(
        v.shape() == shape,
        "{name}: expected shape {shape:?}, got {:?}",
        v.shape()
    );
    Ok(v)
}

struct Loader<'a> {
    ck: &'a Checkpoint,
    d: &'a mut Metal,
    k: &'a Kernels,
    pack: Option<&'a crate::pack::Pack>,
    prefix: String,
}
impl Loader<'_> {
    fn matrix(&mut self, name: &str, shape: &[usize]) -> Result<B> {
        let name = format!("{}{name}", self.prefix);
        let v = view(self.ck, &name, shape)?;
        ensure!(
            v.dtype() == Dtype::BF16 && shape.last().unwrap() % 64 == 0,
            "{name}: expected group-aligned BF16 matrix"
        );
        let groups = v.data().len() / 128;
        if let Some(pack) = self.pack {
            return pack.upload(self.d, &name, groups);
        }
        crate::pack::pack_matrix(self.d, self.k, &v)
    }
    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<B> {
        self.matrix(&format!("{name}.weight"), &[rows, cols])
    }
    fn vector(&mut self, name: &str, shape: &[usize], transform: fn(f32) -> f32) -> Result<B> {
        let name = format!("{}{name}", self.prefix);
        let v = view(self.ck, &name, shape)?;
        let values: Vec<f32> = match v.dtype() {
            Dtype::F32 => v
                .data()
                .chunks_exact(4)
                .map(|b| transform(f32::from_le_bytes(b.try_into().unwrap())))
                .collect(),
            Dtype::BF16 => v
                .data()
                .chunks_exact(2)
                .map(|b| {
                    transform(f32::from_bits(
                        (u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16,
                    ))
                })
                .collect(),
            _ => anyhow::bail!("unsupported vector dtype in {name}"),
        };
        self.d.upload(bytemuck::cast_slice(&values))
    }
    fn norm(&mut self, name: &str, n: usize) -> Result<B> {
        self.vector(&format!("{name}.weight"), &[n], |x| 1. + x)
    }
    fn hyper(&mut self, name: &str, inject: bool) -> Result<Hyper> {
        Ok(Hyper {
            norm: self.norm(&format!("{name}.hc_norm"), 8192)?,
            down: self.linear(&format!("{name}.input_mix_weight_down"), 256, 8192)?,
            up: self.linear(&format!("{name}.input_mix_weight_up"), 8192, 256)?,
            inject: if inject {
                Some(self.linear(&format!("{name}.block_inject_weight"), 4, 8192)?)
            } else {
                None
            },
        })
    }
    fn moe(&mut self) -> Result<Moe> {
        Ok(Moe {
            route: self.linear("mlp.gate", 256, 2048)?,
            gate_up: self.matrix("mlp.experts.gate_up_proj", &[256, 1024, 2048])?,
            down: self.matrix("mlp.experts.down_proj", &[256, 2048, 512])?,
            shared_gate: self.linear("mlp.shared_expert.gate_proj", 512, 2048)?,
            shared_up: self.linear("mlp.shared_expert.up_proj", 512, 2048)?,
            shared_down: self.linear("mlp.shared_expert.down_proj", 2048, 512)?,
            shared_score: self.linear("mlp.shared_expert_gate", 1, 2048)?,
        })
    }
}
pub struct Hyper {
    pub norm: B,
    pub down: B,
    pub up: B,
    pub inject: Option<B>,
}
pub struct Moe {
    pub route: B,
    pub gate_up: B,
    pub down: B,
    pub shared_gate: B,
    pub shared_up: B,
    pub shared_down: B,
    pub shared_score: B,
}
pub struct Delta {
    pub qkv: B,
    pub z: B,
    pub a: B,
    pub b: B,
    pub out: B,
    pub conv: B,
    pub log_a: B,
    pub dt: B,
    pub norm: B,
}
pub struct Attention {
    pub q: B,
    pub k: B,
    pub v: B,
    pub out: B,
    pub qn: B,
    pub kn: B,
    pub index: B,
    pub iqn: B,
    pub ikn: B,
}
pub enum Block {
    Delta(Delta),
    Attention(Attention),
}
pub struct Layer {
    pub attn_hc: Hyper,
    pub mlp_hc: Hyper,
    pub block: Block,
    pub moe: Moe,
}
pub struct Ple {
    pub key: B,
    pub value: B,
    pub conv: B,
    pub kn: B,
    pub qn: B,
    pub cn: B,
}
pub struct Weights {
    pub(super) ck: Checkpoint,
    shards: Vec<(usize, String)>,
    multipliers: [u64; 3],
    sizes: [u64; 16],
    offsets: [u64; 16],
    pub layers: Vec<Layer>,
    pub ple: Ple,
    pub mixer: Hyper,
    pub head: B,
}
const EMB: &str = "model.language_model.embed_tokens.weight";
const PLE: &str = "model.language_model.layers.1.ple.ple_embedding.";
impl Weights {
    pub fn load(d: &mut Metal, k: &Kernels, path: &Path) -> Result<Self> {
        let ck = Checkpoint::open(path)?;
        ensure!(
            view(&ck, EMB, &[VOCAB, 2048])?.dtype() == Dtype::BF16,
            "expected BF16 token embeddings"
        );
        fn ints<const N: usize>(ck: &Checkpoint, name: &str) -> Result<[u64; N]> {
            let v = view(ck, &format!("{PLE}{name}"), &[N])?;
            ensure!(v.dtype() == Dtype::I64, "expected I64 {name}");
            Ok(std::array::from_fn(|i| {
                u64::from_le_bytes(v.data()[i * 8..i * 8 + 8].try_into().unwrap())
            }))
        }
        let multipliers = ints(&ck, "layer_multipliers")?;
        let sizes = ints(&ck, "ngram_heads_vocab_sizes")?;
        let offsets = ints(&ck, "ngram_heads_offsets")?;
        let mut shards = Vec::new();
        let mut rows = 0usize;
        for i in 0..128 {
            let name = format!("{PLE}ngram_embedding.shard_{i}.weight");
            let v = ck.tensor(&name)?;
            ensure!(
                v.dtype() == Dtype::BF16
                    && v.shape().len() == 2
                    && v.shape()[1] == 128
                    && v.shape()[0] > 0,
                "unexpected n-gram shard {name}"
            );
            rows = rows
                .checked_add(v.shape()[0])
                .ok_or_else(|| anyhow::anyhow!("n-gram row count overflow"))?;
            shards.push((rows, name));
        }
        ensure!(
            sizes
                .iter()
                .zip(&offsets)
                .all(|(&n, &o)| n > 0 && o.checked_add(n).is_some_and(|end| end <= rows as u64)),
            "invalid n-gram table extents"
        );
        let pack = crate::pack::Pack::open(path)?;
        if pack.is_some() {
            eprintln!("Loading prepared Q4 projections on {}…", d.name());
        } else {
            eprintln!("Packing the original BF16 projections on {}…", d.name());
        }
        let mut l = Loader {
            pack: pack.as_ref(),
            ck: &ck,
            d,
            k,
            prefix: "model.language_model.".into(),
        };
        let mixer = l.hyper("hyper_connection_mixer", false)?;
        l.prefix = "model.language_model.layers.1.ple.".into();
        let ple = Ple {
            key: l.linear("key_proj", 8192, 2048)?,
            value: l.linear("value_proj", 2048, 2048)?,
            conv: l.vector("conv1d.weight", &[8192, 1, 4], |x| x)?,
            kn: l.norm("norm_key", 8192)?,
            qn: l.norm("norm_query", 8192)?,
            cn: l.norm("norm_conv", 8192)?,
        };
        let mut layers = Vec::new();
        for i in 0..40 {
            l.prefix = format!("model.language_model.layers.{i}.");
            let attn_hc = l.hyper("attn_hyper_connection", true)?;
            let mlp_hc = l.hyper("mlp_hyper_connection", true)?;
            let moe = l.moe()?;
            let block = if i % 4 == 3 {
                l.prefix.push_str("self_attn.");
                Block::Attention(Attention {
                    q: l.linear("q_proj", 8192, 2048)?,
                    k: l.linear("k_proj", 512, 2048)?,
                    v: l.linear("v_proj", 512, 2048)?,
                    out: l.linear("o_proj", 2048, 4096)?,
                    qn: l.norm("q_norm", 256)?,
                    kn: l.norm("k_norm", 256)?,
                    index: l.linear("indexer.index_qk_proj", 640, 2048)?,
                    iqn: l.norm("indexer.q_layernorm", 128)?,
                    ikn: l.norm("indexer.k_layernorm", 128)?,
                })
            } else {
                l.prefix.push_str("linear_attn.");
                Block::Delta(Delta {
                    qkv: l.linear("in_proj_qkv", 8192, 2048)?,
                    z: l.linear("in_proj_z", 4096, 2048)?,
                    a: l.linear("in_proj_a", 32, 2048)?,
                    b: l.linear("in_proj_b", 32, 2048)?,
                    out: l.linear("out_proj", 2048, 4096)?,
                    conv: l.vector("conv1d.weight", &[8192, 1, 4], |x| x)?,
                    log_a: l.vector("A_log", &[32], f32::exp)?,
                    dt: l.vector("dt_bias", &[32], |x| x)?,
                    norm: l.vector("norm.weight", &[128], |x| x)?,
                })
            };
            layers.push(Layer {
                attn_hc,
                mlp_hc,
                moe,
                block,
            });
        }
        l.prefix.clear();
        let head = l.linear("lm_head", VOCAB, 2048)?;
        Ok(Self {
            ck,
            shards,
            multipliers,
            sizes,
            offsets,
            layers,
            ple,
            mixer,
            head,
        })
    }
    // The 41 GB lexical table stays file-backed. Each input touches only
    // sixteen 256-byte rows, and the GPU receives a single contiguous batch.
    pub fn embeddings(&self, tokens: &[u32], mut history: [u32; 2]) -> Result<(Vec<u8>, [u32; 2])> {
        let mut out = Vec::with_capacity(tokens.len() * 8192);
        let main = self.ck.tensor(EMB)?;
        for &id in tokens {
            let start = id as usize * 4096;
            out.extend_from_slice(&main.data()[start..start + 4096]);
            let bigram = self.multipliers[0].wrapping_mul(id.into())
                ^ self.multipliers[1].wrapping_mul(history[0].into());
            let trigram = bigram ^ self.multipliers[2].wrapping_mul(history[1].into());
            for h in 0..16 {
                let hash = if h < 8 { bigram } else { trigram };
                let row = (self.offsets[h] + hash % self.sizes[h]) as usize;
                let shard = self.shards.partition_point(|(end, _)| *end <= row);
                let base = if shard == 0 {
                    0
                } else {
                    self.shards[shard - 1].0
                };
                let data = self.ck.tensor(&self.shards[shard].1)?;
                let start = (row - base) * 256;
                out.extend_from_slice(&data.data()[start..start + 256]);
            }
            history = if id == EOS {
                [EOS; 2]
            } else {
                [id, history[0]]
            };
        }
        Ok((out, history))
    }
}
