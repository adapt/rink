use crate::{
    EOS, MAX_CONTEXT, VOCAB,
    kernels::Kernels,
    weights::{self, Block, Hyper, Weights},
};
use anyhow::{Context, Result, ensure};
use rink_core::{Accelerator, AutoregressiveModel, MultiSequenceModel};
use rink_metal::{Metal, MetalBuffer as B};
use std::{collections::BTreeMap, path::Path};

fn workspace(d: &mut Metal, bytes: usize) -> Result<B> {
    // All logical elements are written by the producing kernel before use.
    unsafe { d.allocate_uninitialized(bytes.max(4)) }
}
struct Scratch {
    embeddings: B,
    streams: B,
    lexical: B,
    norm: B,
    low: B,
    high: B,
    input: B,
    inject: B,
    qkv: B,
    z: B,
    a: B,
    b: B,
    filtered: B,
    core: B,
    output: B,
    query: B,
    index: B,
    index_q: B,
    scores: B,
    selected: B,
    partial: B,
    route: B,
    ids: B,
    probs: B,
    expert_groups: B,
    expert_tiles: B,
    expert_pair: B,
    expert_mid: B,
    expert_out: B,
    shared_gate: B,
    shared_up: B,
    shared_mid: B,
    shared_score: B,
    logits: B,
    next: B,
    maxima: B,
}
impl Scratch {
    fn new(d: &mut Metal, n: usize, context: usize) -> Result<Self> {
        let mut array = |width: usize| workspace(d, n * width * 4);
        let groups = context.div_ceil(4);
        Ok(Self {
            embeddings: array(2048)?,
            streams: array(8192)?,
            lexical: array(2048)?,
            norm: array(8192)?,
            low: array(256)?,
            high: array(8192)?,
            input: array(2048)?,
            inject: array(4)?,
            qkv: array(8192)?,
            z: array(4096)?,
            a: array(32)?,
            b: array(32)?,
            filtered: array(8192)?,
            core: array(4096)?,
            output: array(2048)?,
            query: array(4096)?,
            index: array(640)?,
            index_q: array(512)?,
            scores: array(if groups > 512 { groups } else { 1 })?,
            selected: array(512)?,
            partial: array(16 * context.min(2051).div_ceil(32) * 260)?,
            route: array(256)?,
            ids: array(8)?,
            probs: array(8)?,
            expert_pair: array(8 * 1024)?,
            expert_mid: array(8 * 512)?,
            expert_out: array(8 * 2048)?,
            shared_gate: array(512)?,
            shared_up: array(512)?,
            shared_mid: array(512)?,
            shared_score: array(1)?,
            expert_groups: workspace(d, if n >= 64 { 256 * (n + 1) * 4 } else { 4 })?,
            expert_tiles: workspace(
                d,
                if n >= 64 {
                    (expert_tiles(n) + 1) * 4
                } else {
                    4
                },
            )?,
            logits: workspace(d, VOCAB * 4)?,
            next: workspace(d, 4)?,
            maxima: workspace(d, VOCAB.div_ceil(256) * 8)?,
        })
    }
}
enum Cache {
    Delta {
        ring: B,
        state: B,
    },
    Attention {
        key: B,
        value: B,
        raw: B,
        compressed: B,
        starts: B,
    },
}
struct Sequence {
    layers: Vec<Cache>,
    ple: B,
    capacity: usize,
    pos: usize,
    history: [u32; 2],
    rope: usize,
}
impl Sequence {
    fn new(d: &mut Metal, capacity: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(40);
        for i in 0..40 {
            layers.push(if i % 4 == 3 {
                let index = if capacity > 2048 { capacity } else { 0 };
                Cache::Attention {
                    key: workspace(d, capacity * 1024)?,
                    value: workspace(d, capacity * 1024)?,
                    raw: workspace(d, index * 256)?,
                    starts: workspace(d, index.div_ceil(4) * 16)?,
                    compressed: workspace(d, index.div_ceil(4) * 256)?,
                }
            } else {
                Cache::Delta {
                    ring: workspace(d, 3 * 8192 * 4)?,
                    state: workspace(d, 32 * 128 * 128 * 4)?,
                }
            });
        }
        Ok(Self {
            layers,
            ple: workspace(d, 9 * 8192 * 4)?,
            capacity,
            pos: 0,
            history: [EOS; 2],
            rope: 0,
        })
    }
}
struct ImageChunk<'a> {
    features: &'a B,
    start: usize,
    width: usize,
    offset: usize,
}
// A partly filled final tile per expert plus one tile per sixteen routing slots.
fn expert_tiles(n: usize) -> usize {
    (n * 8).min(256 + n * 8 / 16)
}
struct Forward<'a> {
    positions: [usize; 5],
    d: &'a mut Metal,
    k: &'a Kernels,
    s: &'a Scratch,
    n: usize,
    pos: usize,
}
impl Forward<'_> {
    fn run(&mut self, name: &str, buf: &[&B], p: &[usize], threads: usize) -> Result<()> {
        self.k.run(self.d, name, buf, p, threads, 128)
    }
    fn project(&mut self, out: &B, w: &B, x: &B, cols: usize, rows: usize) -> Result<()> {
        self.projection(out, w, x, [cols, rows, self.n, 1, 0, 0, 0])
    }
    fn projection(&mut self, out: &B, w: &B, x: &B, p: [usize; 7]) -> Result<()> {
        let [_, rows, n, choices, _, _, _] = p;
        if rows % 32 == 0 && (choices == 1 && n >= 8 || choices == 8 && n >= 64) {
            let tiles = if choices == 1 {
                n.div_ceil(16)
            } else {
                expert_tiles(n)
            };
            return self.k.run(
                self.d,
                "project_mm",
                &[out, w, x, &self.s.expert_groups, &self.s.expert_tiles],
                &p,
                tiles * (rows / 32) * 256,
                256,
            );
        }
        if choices == 1 && n < 8 && (rows <= 32 || p[0] >= 8192 && rows == 256) {
            return self.k.run(
                self.d,
                "project_split",
                &[out, w, x],
                &p,
                n * rows * 256,
                256,
            );
        }
        let (name, rows_per_simd) = if rows % 4 == 0 && rows >= 32 {
            ("project4", 4)
        } else {
            ("project", 1)
        };
        self.run(
            name,
            &[out, w, x, &self.s.ids],
            &p,
            rows * n * choices / rows_per_simd * 32,
        )
    }
    fn norm(&mut self, out: &B, x: &B, w: &B) -> Result<()> {
        if self.n < 8 {
            return self.k.run(
                self.d,
                "norm_decode",
                &[out, x, w],
                &[self.n],
                self.n * 4 * 256,
                256,
            );
        }
        self.run("norm", &[out, x, w], &[self.n], self.n * 4 * 32)
    }
    fn hyper(&mut self, h: &Hyper) -> Result<()> {
        let s = self.s;
        self.norm(&s.norm, &s.streams, &h.norm)?;
        self.projection(&s.low, &h.down, &s.norm, [8192, 256, self.n, 1, 0, 1, 0])?;
        self.project(&s.high, &h.up, &s.low, 256, 8192)?;
        if let Some(w) = &h.inject {
            self.project(&s.inject, w, &s.norm, 8192, 4)?;
        }
        self.run(
            "mix",
            &[&s.input, &s.norm, &s.high],
            &[self.n],
            self.n * 2048,
        )
    }
    fn inject(&mut self) -> Result<()> {
        let s = self.s;
        self.run(
            "inject",
            &[&s.streams, &s.output, &s.inject],
            &[self.n],
            self.n * 8192,
        )
    }
    fn ple(&mut self, w: &weights::Ple, ring: &B) -> Result<()> {
        let s = self.s;
        self.project(&s.qkv, &w.key, &s.lexical, 2048, 8192)?;
        self.project(&s.input, &w.value, &s.lexical, 2048, 2048)?;
        self.norm(&s.filtered, &s.qkv, &w.kn)?;
        self.norm(&s.norm, &s.streams, &w.qn)?;
        self.run(
            "ple_gate",
            &[&s.high, &s.filtered, &s.norm, &s.input],
            &[self.n],
            self.n * 4 * 32,
        )?;
        self.norm(&s.norm, &s.high, &w.cn)?;
        self.run(
            "conv",
            &[&s.filtered, &s.norm, &w.conv, ring],
            &[self.n, self.pos, 3],
            8192,
        )?;
        self.run(
            "ple_add",
            &[&s.streams, &s.high, &s.filtered],
            &[self.n],
            self.n * 8192,
        )
    }
    fn delta(&mut self, w: &weights::Delta, ring: &B, state: &B) -> Result<()> {
        let s = self.s;
        self.project(&s.qkv, &w.qkv, &s.input, 2048, 8192)?;
        self.project(&s.z, &w.z, &s.input, 2048, 4096)?;
        self.project(&s.a, &w.a, &s.input, 2048, 32)?;
        self.project(&s.b, &w.b, &s.input, 2048, 32)?;
        self.run(
            "conv",
            &[&s.filtered, &s.qkv, &w.conv, ring],
            &[self.n, self.pos, 1],
            8192,
        )?;
        self.run(
            "delta",
            &[&s.core, &s.filtered, &s.a, &s.b, &w.log_a, &w.dt, state],
            &[self.n, self.pos],
            32 * 128 * 32,
        )?;
        self.run(
            "gate_norm",
            &[&s.core, &s.z, &w.norm],
            &[self.n],
            self.n * 32 * 32,
        )?;
        self.project(&s.output, &w.out, &s.core, 4096, 2048)
    }
    fn attention(&mut self, w: &weights::Attention, c: &Cache, capacity: usize) -> Result<()> {
        let positions = self.positions;
        let Cache::Attention {
            key,
            value,
            raw,
            compressed,
            starts,
        } = c
        else {
            unreachable!()
        };
        let s = self.s;
        self.project(&s.qkv, &w.q, &s.input, 2048, 8192)?;
        self.project(&s.shared_gate, &w.k, &s.input, 2048, 512)?;
        self.project(&s.shared_up, &w.v, &s.input, 2048, 512)?;
        self.run(
            "rope_cache",
            &[
                &s.query,
                key,
                value,
                &s.qkv,
                &s.shared_gate,
                &s.shared_up,
                &w.qn,
                &w.kn,
            ],
            &positions,
            self.n * 18 * 32,
        )?;
        let end = self.pos + self.n;
        if capacity > 2048 {
            self.project(&s.index, &w.index, &s.input, 2048, 640)?;
            self.run(
                "index_cache",
                &[&s.index_q, raw, &s.index, &w.iqn, starts],
                &positions,
                self.n * 5 * 32,
            )?;
            let groups = end / 4;
            if groups > self.pos / 4 {
                self.run(
                    "compress",
                    &[compressed, raw, &w.ikn, starts],
                    &[self.pos / 4, groups],
                    (groups - self.pos / 4) * 32,
                )?;
            }
            if groups > 512 {
                let p = [self.n, self.pos, groups];
                self.run(
                    "index_score",
                    &[&s.scores, &s.index_q, compressed],
                    &p,
                    self.n * groups * 32,
                )?;
                self.k.run(
                    self.d,
                    "select_blocks",
                    &[&s.selected, &s.scores],
                    &p,
                    self.n * 256,
                    256,
                )?;
            }
        }
        let tiles = end.min(2051).div_ceil(32);
        let p = [self.n, self.pos, tiles];
        self.run(
            "attention",
            &[&s.partial, &s.query, key, value, &s.selected],
            &p,
            self.n * 16 * tiles * 32,
        )?;
        self.run(
            "attn_finish",
            &[&s.core, &s.partial, &s.qkv],
            &p,
            self.n * 16 * 32,
        )?;
        self.project(&s.output, &w.out, &s.core, 4096, 2048)
    }
    fn moe(&mut self, w: &weights::Moe) -> Result<()> {
        let s = self.s;
        self.project(&s.route, &w.route, &s.input, 2048, 256)?;
        self.k.run(
            self.d,
            "route",
            &[&s.ids, &s.probs, &s.route],
            &[self.n],
            self.n * 32,
            32,
        )?;
        if self.n >= 64 {
            self.run(
                "expert_groups",
                &[&s.expert_groups, &s.ids],
                &[self.n],
                256 * 32,
            )?;
            self.k.run(
                self.d,
                "expert_tiles",
                &[&s.expert_tiles, &s.expert_groups],
                &[self.n],
                32,
                32,
            )?;
        }
        self.projection(
            &s.expert_pair,
            &w.gate_up,
            &s.input,
            [2048, 1024, self.n, 8, 0, 0, 0],
        )?;
        self.run(
            "swiglu",
            &[&s.expert_mid, &s.expert_pair, &s.expert_pair],
            &[self.n * 8, 1],
            self.n * 8 * 512,
        )?;
        self.projection(
            &s.expert_out,
            &w.down,
            &s.expert_mid,
            [512, 2048, self.n, 8, 1, 0, 0],
        )?;
        self.project(&s.shared_gate, &w.shared_gate, &s.input, 2048, 512)?;
        self.project(&s.shared_up, &w.shared_up, &s.input, 2048, 512)?;
        self.run(
            "swiglu",
            &[&s.shared_mid, &s.shared_gate, &s.shared_up],
            &[self.n, 0],
            self.n * 512,
        )?;
        self.project(&s.output, &w.shared_down, &s.shared_mid, 512, 2048)?;
        self.project(&s.shared_score, &w.shared_score, &s.input, 2048, 1)?;
        self.run(
            "combine",
            &[&s.output, &s.expert_out, &s.probs, &s.shared_score],
            &[self.n],
            self.n * 2048,
        )
    }
}
pub struct Qwen4 {
    d: Metal,
    k: Kernels,
    w: Weights,
    vision: Option<crate::vision::Vision>,
    s: Scratch,
    sequences: BTreeMap<usize, Sequence>,
    slot: usize,
    pool_limit: Option<usize>,
    context: usize,
    batch: usize,
}
impl Qwen4 {
    pub fn load(mut d: Metal, path: &Path, context: usize, batch: usize) -> Result<Self> {
        crate::validate(path)?;
        ensure!(
            (1..=MAX_CONTEXT).contains(&context),
            "invalid Qwen4 context"
        );
        ensure!((1..=4096).contains(&batch), "invalid Qwen4 prefill batch");
        // The sparse index scorer addresses its flattened Metal thread grid
        // with a uint. Preserve that bound for the largest supported contexts.
        let max_index_batch = u32::MAX as usize / (context.div_ceil(4) * 32);
        let batch = batch.min(context).min(max_index_batch);
        let k = Kernels::new(&mut d)?;
        let w = Weights::load(&mut d, &k, path)?;
        let s = Scratch::new(&mut d, batch, context)?;
        Ok(Self {
            d,
            k,
            w,
            s,
            vision: None,
            sequences: BTreeMap::new(),
            slot: 0,
            pool_limit: None,
            context,
            batch,
        })
    }
    pub fn accelerator(&self) -> &Metal {
        &self.d
    }
    pub fn accelerator_mut(&mut self) -> &mut Metal {
        &mut self.d
    }
    pub fn prefill_batch_limit(&self) -> usize {
        self.batch
    }
    pub fn configure_pool(&mut self, slots: usize, requested: Option<usize>) -> Result<usize> {
        let available = self
            .d
            .recommended_memory()
            .saturating_sub(self.d.allocated_memory()) as usize;
        let private = (30 * (3 * 8192 * 4 + 32 * 128 * 128 * 4) + 9 * 8192 * 4) * slots;
        let per_token = 10 * (2048 + if self.context > 2048 { 324 } else { 0 });
        let limit = (available.saturating_sub(private) / per_token).min(self.context * slots);
        let n = requested.unwrap_or(limit);
        ensure!(
            n > 0 && n <= limit,
            "insufficient Qwen4 sequence memory for requested pool"
        );
        self.pool_limit = Some(n);
        Ok(n)
    }
    fn check(&self, tokens: &[u32]) -> Result<()> {
        let seq = self
            .sequences
            .get(&self.slot)
            .context("no selected Qwen4 sequence")?;
        ensure!(
            !tokens.is_empty() && tokens.len() <= seq.capacity - seq.pos,
            "empty prompt or Qwen4 context exceeded"
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "token outside Qwen4 vocabulary"
        );
        Ok(())
    }
    fn forward(&mut self, tokens: &[u32], logits: bool, image: Option<ImageChunk>) -> Result<()> {
        let seq = self
            .sequences
            .get_mut(&self.slot)
            .context("no selected Qwen4 sequence")?;
        let (rows, history) = self.w.embeddings(tokens, seq.history)?;
        let mut positions = [tokens.len(), seq.pos, seq.rope, 0, 0];
        if let Some(chunk) = &image {
            positions[2..].copy_from_slice(&[chunk.start, chunk.width, chunk.offset]);
        }
        self.d.write(&self.s.embeddings, 0, &rows)?;
        let n = tokens.len();
        let s = &self.s;
        let mut f = Forward {
            positions,
            d: &mut self.d,
            s,
            k: &self.k,
            n,
            pos: seq.pos,
        };
        f.run(
            "expand",
            &[
                &s.streams,
                &s.lexical,
                &s.embeddings,
                image.as_ref().map_or(&s.embeddings, |im| im.features),
            ],
            &[n, usize::from(image.is_some()), positions[4]],
            n * 8192,
        )?;
        for (i, (layer, cache)) in self.w.layers.iter().zip(&seq.layers).enumerate() {
            if i == 1 {
                f.ple(&self.w.ple, &seq.ple)?;
            }
            f.hyper(&layer.attn_hc)?;
            match (&layer.block, cache) {
                (Block::Delta(w), Cache::Delta { ring, state }) => f.delta(w, ring, state)?,
                (Block::Attention(w), c) => f.attention(w, c, seq.capacity)?,
                _ => unreachable!(),
            }
            f.inject()?;
            f.hyper(&layer.mlp_hc)?;
            f.moe(&layer.moe)?;
            f.inject()?;
        }
        if logits {
            f.hyper(&self.w.mixer)?;
            f.projection(
                &s.logits,
                &self.w.head,
                &s.input,
                [2048, VOCAB, 1, 1, 0, 0, n - 1],
            )?;
        }
        seq.history = history;
        seq.pos += n;
        seq.rope += n;
        Ok(())
    }
    fn prompt(
        &mut self,
        tokens: &[u32],
        logits: bool,
        mut progress: impl FnMut(usize),
    ) -> Result<()> {
        self.check(tokens)?;
        let mut done = 0;
        for chunk in tokens.chunks(self.batch) {
            done += chunk.len();
            self.forward(chunk, logits && done == tokens.len(), None)?;
            if !logits || done < tokens.len() {
                self.d.synchronize()?;
                progress(done);
            }
        }
        Ok(())
    }
    pub fn prefill_image_prefix(
        &mut self,
        tokens: &[u32],
        image: &crate::image::Image,
    ) -> Result<()> {
        self.check(tokens)?;
        ensure!(
            tokens.len() == image.tokens()
                && tokens.iter().all(|&id| id == crate::image::PATCH_TOKEN),
            "Qwen4 image placeholders do not match the image grid"
        );
        if self.vision.is_none() {
            self.vision = Some(crate::vision::Vision::load(&mut self.d, &self.w.ck)?);
        }
        let features = self
            .vision
            .as_ref()
            .unwrap()
            .encode(&mut self.d, &self.k, image)?;
        let start = self.sequences[&self.slot].rope;
        let mut offset = 0;
        for chunk in tokens.chunks(self.batch) {
            let end = offset + chunk.len();
            self.forward(
                chunk,
                false,
                Some(ImageChunk {
                    features: &features,
                    width: image.width,
                    offset,
                    start,
                }),
            )?;
            self.d.synchronize()?;
            offset = end;
        }
        self.sequences.get_mut(&self.slot).unwrap().rope = start + image.width.max(image.height);
        Ok(())
    }
    pub fn prefill_progress(
        &mut self,
        tokens: &[u32],
        mut progress: impl FnMut(usize),
    ) -> Result<u32> {
        self.prompt(tokens, true, &mut progress)?;
        self.k.run(
            &mut self.d,
            "argmax_part",
            &[&self.s.maxima, &self.s.logits],
            &[],
            VOCAB.div_ceil(256) * 32,
            128,
        )?;
        self.k.run(
            &mut self.d,
            "argmax",
            &[&self.s.next, &self.s.maxima],
            &[],
            32,
            32,
        )?;
        let mut bytes = [0; 4];
        self.d.read_into(&self.s.next, &mut bytes)?;
        progress(tokens.len());
        let next = u32::from_le_bytes(bytes);
        ensure!((next as usize) < VOCAB, "non-finite Qwen4 logits");
        Ok(next)
    }
}
impl AutoregressiveModel for Qwen4 {
    fn context_capacity(&self) -> usize {
        self.sequences.get(&self.slot).map_or(0, |s| s.capacity)
    }
    fn position(&self) -> usize {
        self.sequences.get(&self.slot).map_or(0, |s| s.pos)
    }
    fn reset(&mut self) -> Result<()> {
        self.d.synchronize()?;
        let s = self
            .sequences
            .get_mut(&self.slot)
            .context("no selected sequence")?;
        s.pos = 0;
        s.history = [EOS; 2];
        s.rope = 0;
        Ok(())
    }
    fn step(&mut self, t: u32) -> Result<Vec<f32>> {
        self.prefill(&[t])
    }
    fn step_greedy(&mut self, t: u32) -> Result<u32> {
        self.prefill_greedy(&[t])
    }
    fn prefill(&mut self, t: &[u32]) -> Result<Vec<f32>> {
        self.prompt(t, true, |_| {})?;
        let mut values = vec![0.; VOCAB];
        self.d
            .read_into(&self.s.logits, bytemuck::cast_slice_mut(&mut values))?;
        Ok(values)
    }
    fn prefill_greedy(&mut self, t: &[u32]) -> Result<u32> {
        self.prefill_progress(t, |_| {})
    }
}
impl MultiSequenceModel for Qwen4 {
    fn reserve_slot(&mut self, id: usize, capacity: usize) -> Result<()> {
        ensure!(
            (1..=self.context).contains(&capacity) && !self.sequences.contains_key(&id),
            "invalid or occupied Qwen4 slot"
        );
        if let Some(limit) = self.pool_limit {
            let used = self.sequences.values().map(|s| s.capacity).sum::<usize>();
            ensure!(
                capacity <= limit.saturating_sub(used),
                rink_core::InsufficientMemory("Qwen4 sequence cache is occupied".into())
            );
        }
        let seq = Sequence::new(&mut self.d, capacity)?;
        self.sequences.insert(id, seq);
        Ok(())
    }
    fn release_slot(&mut self, id: usize) {
        self.sequences.remove(&id);
    }
    fn select_slot(&mut self, id: usize) -> Result<()> {
        ensure!(self.sequences.contains_key(&id), "empty Qwen4 slot");
        self.slot = id;
        Ok(())
    }
    fn prefill_prefix(&mut self, t: &[u32]) -> Result<()> {
        self.prompt(t, false, |_| {})
    }
}
