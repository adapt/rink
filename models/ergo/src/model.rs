use super::{
    config::Config,
    kernels::{Kernels, Params},
    weights::Weights,
};
use anyhow::{Context, Result, ensure};
use rink_core::{
    Accelerator, AutoregressiveModel, Buffer, KvCachePrecision, MultiSequenceModel,
    checkpoint::Checkpoint,
    paged_kv::{Layout, PAGE_TOKENS, PagePool, PrefixState},
};
use rink_cuda::{CapturedGraph, Collective, Cuda, CudaBuffer as B};
use std::path::Path;

const MAX_PARTS: usize = 64;
const DEFAULT_BATCH: usize = 1024;

struct Scratch {
    ids: B,
    residual: B,
    x: B,
    qkv: B,
    query: B,
    partial: B,
    attention: B,
    branch: B,
    dense: B,
    activation: B,
    logits: B,
    routes: B,
    weights: B,
    bins: B,
    tiles: B,
    mx_input: B,
    expert_up: B,
    expert_down: B,
    token: B,
}
impl Scratch {
    fn new(gpu: &mut Cuda, c: &Config, b: usize, n: usize, context: usize) -> Result<Self> {
        let h = c.hidden_size;
        let q = c.num_attention_heads / n;
        let kv = c.num_key_value_heads / n;
        let dense = c
            .shared_intermediate_size
            .max(c.first_dense_intermediate_size)
            / n;
        let route_rows = b * c.num_experts_per_tok;
        let mut alloc = |bytes| unsafe { gpu.allocate_uninitialized(bytes) };
        Ok(Self {
            ids: alloc((4 * b).max(8 * (3 + 2 * c.num_hidden_layers)))?,
            residual: alloc(4 * b * h)?,
            x: alloc(2 * b * h)?,
            qkv: alloc(4 * b * (q + 2 * kv) * 128)?,
            query: alloc(2 * b * q * 128)?,
            partial: alloc(4 * b * q * context.div_ceil(256).min(MAX_PARTS) * 130)?,
            attention: alloc(2 * b * q * 128)?,
            branch: alloc(8 * b * h)?,
            dense: alloc(4 * b * dense)?,
            activation: alloc(2 * b * dense)?,
            logits: alloc(4 * (c.vocab_size / n).max(b * c.num_experts))?,
            routes: alloc(4 * route_rows)?,
            weights: alloc(4 * route_rows)?,
            bins: alloc(4 * (c.num_experts / n) * (b + 1))?,
            tiles: alloc(4 * (1 + 2 * (route_rows.div_ceil(64) + c.num_experts / n)))?,
            mx_input: alloc(2 * b * h)?,
            expert_up: alloc(2 * route_rows * c.moe_intermediate_size)?,
            expert_down: alloc(2 * route_rows * h)?,
            token: alloc(8)?,
        })
    }
}
struct Slot {
    capacity: usize,
    ring: usize,
    local: Vec<Option<(B, B)>>,
    decode_state: Vec<u64>,
}
#[derive(Clone, Copy)]
enum Stage {
    Attention,
    FeedForward,
}
#[derive(Default)]
struct LayerGraphs {
    attention: [Option<CapturedGraph>; 2],
    ffn: Option<CapturedGraph>,
}
impl LayerGraphs {
    fn entry(&mut self, stage: Stage, parts: usize) -> &mut Option<CapturedGraph> {
        match stage {
            Stage::Attention => &mut self.attention[usize::from(parts > 8)],
            Stage::FeedForward => &mut self.ffn,
        }
    }
}
struct Rank {
    decode_graphs: Option<Vec<LayerGraphs>>,
    gpu: Cuda,
    w: Weights,
    k: Kernels,
    s: Scratch,
    special: B,
    pool: PagePool<B>,
    slots: Vec<Option<Slot>>,
}
pub struct Ergo {
    group: Collective,
    ranks: Vec<Rank>,
    c: Config,
    context: usize,
    batch: usize,
    selected: usize,
    positions: Vec<usize>,
    thinking: Vec<bool>,
    reasoning_markers: Option<(u32, u32)>,
}
impl Ergo {
    pub fn load(first: Cuda, path: &Path, context: usize, batch: Option<usize>) -> Result<Self> {
        let c = Config::load(path)?;
        let n = Cuda::device_count()?;
        c.validate_parallelism(n)?;
        let batch = batch.unwrap_or(DEFAULT_BATCH).min(context);
        ensure!(
            (1..=1024).contains(&batch) && context > 0 && context <= c.max_position_embeddings,
            "unsupported Ergo context or prefill batch"
        );
        let mut devices = vec![first];
        for i in 1..n {
            devices.push(Cuda::on_device(i)?);
        }
        ensure!(
            devices.iter().all(Accelerator::has_bf16_matmul),
            "Ergo requires cuBLAS"
        );
        let group = Collective::new(&devices)?;
        let checkpoint = Checkpoint::open(path)?;
        let mut special = vec![0u8; c.vocab_size];
        let tokenizer_path = path.join("tokenizer.json");
        let reasoning_markers = if tokenizer_path.is_file() {
            let tok =
                tokenizers::Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;
            let start = tok
                .token_to_id("<ctrl1>")
                .context("missing reasoning start")?;
            let end = tok
                .token_to_id("<ctrl2>")
                .context("missing reasoning end")?;
            for (id, token) in tok.get_added_tokens_decoder() {
                if token.special {
                    *special
                        .get_mut(id as usize)
                        .context("special token exceeds Ergo vocabulary")? =
                        if id == end { 2 } else { 1 };
                }
            }
            Some((start, end))
        } else {
            None
        };
        let mut ranks = Vec::new();
        for (i, mut gpu) in devices.into_iter().enumerate() {
            eprintln!("Loading Ergo rank {}/{} on {}", i + 1, n, gpu.name());
            let decode_graphs = match gpu.prepare_blas_capture() {
                Ok(()) => Some(
                    (0..c.num_hidden_layers)
                        .map(|_| LayerGraphs::default())
                        .collect(),
                ),
                Err(error) => {
                    eprintln!("Ergo using eager launches on rank {i}: {error:#}");
                    None
                }
            };
            let k = Kernels::load(&mut gpu)?;
            let w = Weights::load(&mut gpu, &checkpoint, &k, &c, i, n)?;
            let s = Scratch::new(&mut gpu, &c, batch, n, context)?;
            let pool = PagePool::new(
                &mut gpu,
                &Self::layout(&c, n),
                context.div_ceil(PAGE_TOKENS),
            )?;
            let width = c.vocab_size / n;
            let special = gpu.upload(&special[i * width..(i + 1) * width])?;
            ranks.push(Rank {
                decode_graphs,
                special,
                gpu,
                w,
                k,
                s,
                pool,
                slots: Vec::new(),
            });
        }
        Ok(Self {
            group,
            ranks,
            c,
            context,
            batch,
            selected: 0,
            positions: Vec::new(),
            thinking: Vec::new(),
            reasoning_markers,
        })
    }
    pub fn accelerator(&self) -> &Cuda {
        &self.ranks[0].gpu
    }
    pub fn accelerator_mut(&mut self) -> &mut Cuda {
        &mut self.ranks[0].gpu
    }
    pub fn prefill_batch_limit(&self) -> usize {
        self.batch
    }
    fn layout(c: &Config, n: usize) -> Layout {
        Layout::new(
            (0..c.num_hidden_layers)
                .map(|i| {
                    if c.global(i) {
                        c.num_key_value_heads / n * 128
                    } else {
                        0
                    }
                })
                .collect(),
            KvCachePrecision::F16,
        )
    }
    pub fn enable_pool(&mut self, slots: usize, requested: Option<usize>) -> Result<usize> {
        ensure!(
            self.ranks[0].slots.iter().all(Option::is_none),
            "active Ergo slots"
        );
        let n = self.ranks.len();
        let layout = Self::layout(&self.c, n);
        let row = layout.bytes_per_token();
        let local_layers = (0..self.c.num_hidden_layers)
            .filter(|&i| !self.c.global(i))
            .count();
        let private = 4
            * (self.c.num_key_value_heads / n)
            * 128
            * local_layers
            * self.context.min(self.c.local_attention_window + self.batch)
            * slots;
        let maximum = self
            .ranks
            .iter()
            .map(|r| {
                let available =
                    r.gpu
                        .recommended_memory()
                        .saturating_sub(r.gpu.allocated_memory()) as usize;
                let existing = r.pool.allocated_bytes();
                let bytes = available
                    .saturating_add(existing)
                    .saturating_sub(available / 20)
                    .saturating_sub(private);
                (bytes / row.max(1)).min(layout.max_tokens(r.gpu.max_buffer_bytes())) / PAGE_TOKENS
            })
            .min()
            .unwrap();
        let pages = requested
            .map(|t| t.div_ceil(PAGE_TOKENS))
            .unwrap_or(maximum.min(self.context.div_ceil(PAGE_TOKENS) * slots));
        ensure!(
            pages > 0 && pages <= maximum,
            "insufficient GPU memory for {pages} Ergo KV pages"
        );
        for r in &mut self.ranks {
            r.pool = PagePool::new(&mut r.gpu, &layout, pages)?;
        }
        // Materialize the final slabs before accepting any client.
        for r in &mut self.ranks {
            for i in 0..self.c.num_hidden_layers {
                if self.c.global(i) {
                    unsafe {
                        r.pool.layer(&mut r.gpu, i)?;
                    }
                }
            }
        }
        Ok(pages * PAGE_TOKENS)
    }
    fn params(&self, rank: usize, rows: usize) -> Params {
        let c = &self.c;
        let n = self.ranks.len();
        Params {
            rows: rows as i32,
            hidden: c.hidden_size as i32,
            heads: (c.num_attention_heads / n) as i32,
            kv: (c.num_key_value_heads / n) as i32,
            position: self.position() as i32,
            experts: c.num_experts as i32,
            topk: c.num_experts_per_tok as i32,
            local_experts: (c.num_experts / n) as i32,
            first_expert: (rank * c.num_experts / n) as i32,
            vocab: (c.vocab_size / n) as i32,
            first_vocab: (rank * c.vocab_size / n) as i32,
            eps: c.rms_norm_eps,
            theta: c.rope_theta,
            routed_scale: c.moe_routed_scaling_factor,
            ..Default::default()
        }
    }
    fn reduce(&mut self, buf: fn(&Scratch) -> &B, count: usize) -> Result<()> {
        let buffers: Vec<_> = self.ranks.iter().map(|r| buf(&r.s)).collect();
        unsafe { self.group.sum_f32(&buffers, count) }
    }
    fn forward(&mut self, tokens: &[u32], head: bool) -> Result<()> {
        let rows = tokens.len();
        let h = self.c.hidden_size;
        let slot = self.selected;
        ensure!(
            rows > 0
                && rows <= self.batch
                && tokens.iter().all(|&t| (t as usize) < self.c.vocab_size),
            "invalid Ergo input tokens"
        );
        ensure!(
            self.ranks[0]
                .slots
                .get(slot)
                .and_then(Option::as_ref)
                .is_some(),
            "no selected Ergo slot"
        );
        let pos = self.position();
        ensure!(
            rows <= self.context_capacity().saturating_sub(pos),
            "Ergo context exceeded"
        );
        let params: Vec<_> = (0..self.ranks.len())
            .map(|i| self.params(i, rows))
            .collect();
        for (r, &p) in self.ranks.iter_mut().zip(&params) {
            r.pool.grow(&mut r.gpu, slot, pos + rows)?;
            if rows == 1 {
                let state = &mut r.slots[slot].as_mut().unwrap().decode_state;
                state[0] = (pos as u64) << 32 | u64::from(tokens[0]);
                state[2] = r.pool.table(slot).device_address();
                r.gpu.write(&r.s.ids, 0, bytemuck::cast_slice(state))?;
            } else {
                r.gpu.write(&r.s.ids, 0, bytemuck::cast_slice(tokens))?;
            }
            r.k.launch(
                &mut r.gpu,
                "embed",
                &[&r.s.residual, &r.w.embed, &r.s.ids],
                p,
                rows * h,
                256,
            )?;
        }
        self.reduce(|s| &s.residual, rows * h)?;
        for (r, &p) in self.ranks.iter_mut().zip(&params) {
            r.k.launch(
                &mut r.gpu,
                "input_norm",
                &[&r.s.x, &r.s.residual, &r.w.layers[0].input_norm],
                p,
                rows * 256,
                256,
            )?;
        }
        for i in 0..self.c.num_hidden_layers {
            for (r, &p) in self.ranks.iter_mut().zip(&params) {
                r.run_stage(&self.c, slot, i, p, Stage::Attention)?;
            }
            self.reduce(|s| &s.branch, rows * h)?;
            for (r, &p) in self.ranks.iter_mut().zip(&params) {
                r.run_stage(&self.c, slot, i, p, Stage::FeedForward)?;
            }
            // Routed and shared branches occupy adjacent rows. One NVLink collective
            // supplies both complete vectors for their separate normalizations.
            let branches = if i >= self.c.num_dense_blocks { 2 } else { 1 };
            self.reduce(|s| &s.branch, branches * rows * h)?;
        }
        for (r, &p) in self.ranks.iter_mut().zip(&params) {
            r.post_ffn(self.c.num_hidden_layers - 1, p)?;
        }
        if head {
            for (r, &p) in self.ranks.iter_mut().zip(&params) {
                let last = r.s.x.view((rows - 1) * h * 2, h * 2)?;
                unsafe {
                    r.gpu
                        .bf16_matmul(&r.s.logits, &r.w.head, &last, [1, p.vocab as usize, h])?;
                }
            }
        }
        if let Some((start, end)) = self.reasoning_markers {
            for &t in tokens {
                if t == start {
                    self.thinking[slot] = true;
                } else if t == end {
                    self.thinking[slot] = false;
                }
            }
        }
        self.positions[slot] += rows;
        Ok(())
    }
    fn run(&mut self, tokens: &[u32], head: bool) -> Result<()> {
        ensure!(
            !tokens.is_empty()
                && tokens.len() <= self.context_capacity().saturating_sub(self.position()),
            "invalid Ergo prompt length"
        );
        for (i, chunk) in tokens.chunks(self.batch).enumerate() {
            self.forward(chunk, head && (i + 1) * self.batch >= tokens.len())?;
        }
        Ok(())
    }
}
impl Rank {
    fn project_experts(
        k: &Kernels,
        gpu: &mut Cuda,
        s: &Scratch,
        up: bool,
        grouped: bool,
        [out, input, w, scales]: [&B; 4],
        p: Params,
    ) -> Result<()> {
        let count = p.rows as usize * p.topk as usize;
        if grouped {
            let blocks =
                (count.div_ceil(64) + p.local_experts as usize) * (p.output as usize).div_ceil(64);
            k.launch(
                gpu,
                if up { "grouped_up" } else { "grouped_down" },
                &[out, input, w, scales, &s.bins, &s.tiles],
                p,
                blocks.min(2048) * 128,
                128,
            )
        } else {
            k.launch(
                gpu,
                if up { "expert_up" } else { "expert_down" },
                &[out, input, w, scales, &s.routes],
                p,
                count * (p.output as usize / 8) * 256,
                256,
            )
        }
    }
    fn attention(
        &mut self,
        c: &Config,
        slot: usize,
        i: usize,
        mut p: Params,
        grid_parts: usize,
    ) -> Result<()> {
        let l = &self.w.layers[i];
        let s = &self.s;
        let rows = p.rows as usize;
        let h = c.hidden_size;
        let q = p.heads as usize * 128;
        p.layer = i as i32;
        if !c.global(i) {
            p.window = c.local_attention_window as i32;
        }
        p.scale = 128f32.sqrt().recip()
            * if c.global(i) {
                c.global_attention_scale.unwrap_or(1.)
            } else {
                1.
            };
        let heads = (p.heads + 2 * p.kv) as usize;
        unsafe {
            self.gpu
                .bf16_matmul(&s.qkv, &l.qkv, &s.x, [rows, heads * 128, h])?;
        }
        if rows == 1 {
            self.k.launch(
                &mut self.gpu,
                "decode_qkv",
                &[&s.query, &s.qkv, &l.q_norm, &l.k_norm, &s.ids],
                p,
                heads * 128,
                128,
            )?;
            self.k.launch(
                &mut self.gpu,
                "decode_attention",
                &[&s.partial, &s.query, &s.ids],
                p,
                q * grid_parts,
                128,
            )?;
            self.k.launch(
                &mut self.gpu,
                "decode_merge",
                &[&s.attention, &s.partial, &s.ids],
                p,
                q,
                128,
            )?;
        } else {
            let state = self.slots[slot].as_ref().unwrap();
            let (keys, values) = if c.global(i) {
                unsafe { self.pool.layer(&mut self.gpu, i)? }
            } else {
                p.ring = state.ring as i32;
                state.local[i].as_ref().unwrap().clone()
            };
            let table = self.pool.table(slot);
            self.k.launch(
                &mut self.gpu,
                "prepare_qkv",
                &[
                    &s.query, &keys, &values, &s.qkv, &l.q_norm, &l.k_norm, table,
                ],
                p,
                rows * heads * 128,
                128,
            )?;
            let length = if p.window == 0 {
                p.position + p.rows
            } else {
                p.window.min(p.position + p.rows)
            } as usize;
            p.parts = length.div_ceil(256).min(MAX_PARTS) as i32;
            let threads = rows * q;
            let (attention_kernel, attention_threads) = if rows >= 16 {
                ("attention_tile", rows.div_ceil(16) * p.heads as usize * 128)
            } else {
                ("attention", threads)
            };
            self.k.launch(
                &mut self.gpu,
                attention_kernel,
                &[&s.partial, &s.query, &keys, &values, table],
                p,
                attention_threads * p.parts as usize,
                128,
            )?;
            self.k.launch(
                &mut self.gpu,
                "merge_attention",
                &[&s.attention, &s.partial],
                p,
                threads,
                128,
            )?;
        }
        unsafe {
            self.gpu
                .bf16_matmul(&s.branch, &l.output, &s.attention, [rows, h, q])
        }
    }
    fn post_ffn(&mut self, i: usize, p: Params) -> Result<()> {
        let rows = p.rows as usize;
        let h = p.hidden as usize;
        let l = &self.w.layers[i];
        let s = &self.s;
        if let Some(e) = &l.experts {
            let shared = s.branch.view(rows * h * 4, rows * h * 4)?;
            self.k.launch(
                &mut self.gpu,
                "shared_add",
                &[&s.branch, &shared, &e.shared_scale],
                p,
                rows * 256,
                256,
            )?;
        }
        let next = self
            .w
            .layers
            .get(i + 1)
            .map_or(&self.w.norm, |l| &l.input_norm);
        self.k.launch(
            &mut self.gpu,
            "boundary",
            &[
                &s.residual,
                &s.x,
                &s.branch,
                &l.post_norm,
                &l.ffn_gate,
                next,
            ],
            p,
            rows * 256,
            256,
        )
    }
    fn stage(
        &mut self,
        c: &Config,
        slot: usize,
        i: usize,
        p: Params,
        stage: Stage,
        parts: usize,
    ) -> Result<()> {
        match stage {
            Stage::Attention => {
                if i > 0 {
                    self.post_ffn(i - 1, p)?;
                }
                self.attention(c, slot, i, p, parts)
            }
            Stage::FeedForward => self.ffn(c, i, p),
        }
    }
    fn run_stage(
        &mut self,
        c: &Config,
        slot: usize,
        i: usize,
        p: Params,
        stage: Stage,
    ) -> Result<()> {
        if p.rows != 1 {
            return self.stage(c, slot, i, p, stage, 0);
        }
        let length = if c.global(i) {
            p.position + 1
        } else {
            (p.position + 1).min(c.local_attention_window as i32)
        };
        let parts = if length > 8 * 256 { MAX_PARTS } else { 8 };
        if self.gpu.kernel_stats().is_some() {
            return self.stage(c, slot, i, p, stage, parts);
        }
        let Some(graphs) = &mut self.decode_graphs else {
            return self.stage(c, slot, i, p, stage, parts);
        };
        if let Some(graph) = graphs[i].entry(stage, parts) {
            // Weights, scratch, and the decode descriptor have permanent addresses.
            return unsafe { graph.launch(&mut self.gpu) };
        }
        let captured = (|| {
            let capture = self.gpu.begin_stream_capture()?;
            self.stage(c, slot, i, p, stage, parts)?;
            capture.finish(&mut self.gpu)
        })();
        match captured {
            Ok(graph) => {
                unsafe {
                    graph.launch(&mut self.gpu)?;
                }
                *self.decode_graphs.as_mut().unwrap()[i].entry(stage, parts) = Some(graph);
                Ok(())
            }
            Err(error) => {
                eprintln!("Ergo using eager launches after CUDA capture failed: {error:#}");
                self.decode_graphs = None;
                self.stage(c, slot, i, p, stage, parts)
            }
        }
    }
    fn ffn(&mut self, c: &Config, i: usize, mut p: Params) -> Result<()> {
        let l = &self.w.layers[i];
        let s = &self.s;
        let rows = p.rows as usize;
        let h = c.hidden_size;
        self.k.launch(
            &mut self.gpu,
            "boundary",
            &[
                &s.residual,
                &s.x,
                &s.branch,
                &l.attn_norm,
                &l.attn_gate,
                &l.ffn_norm,
            ],
            p,
            rows * 256,
            256,
        )?;
        let width = l.dense.width;
        unsafe {
            self.gpu
                .bf16_matmul(&s.dense, &l.dense.up, &s.x, [rows, width, h])?;
        }
        p.output = width as i32;
        self.k.launch(
            &mut self.gpu,
            "relu2",
            &[&s.activation, &s.dense],
            p,
            rows * width,
            256,
        )?;
        let shared = if l.experts.is_some() {
            s.branch.view(rows * h * 4, rows * h * 4)?
        } else {
            s.branch.clone()
        };
        unsafe {
            self.gpu
                .bf16_matmul(&shared, &l.dense.down, &s.activation, [rows, h, width])?;
        }
        if let Some(e) = &l.experts {
            unsafe {
                self.gpu
                    .bf16_matmul(&s.logits, &e.gate, &s.x, [rows, c.num_experts, h])?;
            }
            self.k.launch(
                &mut self.gpu,
                "route",
                &[&s.routes, &s.weights, &s.logits, &e.bias],
                p,
                rows * 32,
                128,
            )?;
            let count = rows * c.num_experts_per_tok;
            p.input = h as i32;
            p.output = c.moe_intermediate_size as i32;
            self.k.launch(
                &mut self.gpu,
                "mx_activation",
                &[&s.mx_input, &s.x, &s.routes],
                p,
                rows * h,
                256,
            )?;
            let grouped = rows >= 16;
            if grouped {
                self.k.launch(
                    &mut self.gpu,
                    "bucket_routes",
                    &[&s.bins, &s.routes],
                    p,
                    p.local_experts as usize * 256,
                    256,
                )?;
                self.k
                    .launch(&mut self.gpu, "make_tiles", &[&s.tiles, &s.bins], p, 1, 1)?;
            }
            Self::project_experts(
                &self.k,
                &mut self.gpu,
                s,
                true,
                grouped,
                [&s.expert_up, &s.mx_input, &e.up, &e.up_scales],
                p,
            )?;
            std::mem::swap(&mut p.input, &mut p.output);
            let expanded = Params {
                routed_input: 1,
                rows: count as i32,
                ..p
            };
            self.k.launch(
                &mut self.gpu,
                "mx_activation",
                &[&s.expert_up, &s.expert_up, &s.routes],
                expanded,
                count * c.moe_intermediate_size,
                256,
            )?;
            Self::project_experts(
                &self.k,
                &mut self.gpu,
                s,
                false,
                grouped,
                [&s.expert_down, &s.expert_up, &e.down, &e.down_scales],
                p,
            )?;
            self.k.launch(
                &mut self.gpu,
                "expert_norm",
                &[&s.expert_down, &e.scales, &s.routes],
                p,
                count * 256,
                256,
            )?;
            self.k.launch(
                &mut self.gpu,
                "combine",
                &[&s.branch, &s.expert_down, &s.weights, &s.routes],
                p,
                rows * h,
                256,
            )?;
        }
        Ok(())
    }
}
impl AutoregressiveModel for Ergo {
    fn context_capacity(&self) -> usize {
        self.ranks[0]
            .slots
            .get(self.selected)
            .and_then(Option::as_ref)
            .map_or(self.context, |s| s.capacity)
    }
    fn position(&self) -> usize {
        self.positions.get(self.selected).copied().unwrap_or(0)
    }
    fn reset(&mut self) -> Result<()> {
        self.select_slot(self.selected)?;
        for r in &mut self.ranks {
            r.pool.reset(self.selected);
        }
        self.positions[self.selected] = 0;
        self.thinking[self.selected] = false;
        Ok(())
    }
    fn step(&mut self, t: u32) -> Result<Vec<f32>> {
        self.prefill(&[t])
    }
    fn step_greedy(&mut self, t: u32) -> Result<u32> {
        self.prefill_greedy(&[t])
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run(tokens, true)?;
        let width = self.c.vocab_size / self.ranks.len();
        let mut result = vec![0f32; self.c.vocab_size];
        for (r, dst) in self.ranks.iter_mut().zip(result.chunks_exact_mut(width)) {
            r.gpu
                .read_into(&r.s.logits, bytemuck::cast_slice_mut(dst))?;
        }
        Ok(result)
    }
    fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32> {
        self.run(tokens, true)?;
        for i in 0..self.ranks.len() {
            let mut p = self.params(i, 1);
            if self.thinking[self.selected] {
                let empty = self
                    .reasoning_markers
                    .is_some_and(|(start, _)| tokens.last() == Some(&start));
                p.thinking = if empty { 2 } else { 1 };
            }
            let r = &mut self.ranks[i];
            r.k.launch(
                &mut r.gpu,
                "argmax",
                &[&r.s.token, &r.s.logits, &r.special],
                p,
                256,
                256,
            )?;
        }
        let mut best = None;
        for r in &mut self.ranks {
            let mut pair = [0u32; 2];
            r.gpu
                .read_into(&r.s.token, bytemuck::cast_slice_mut(&mut pair))?;
            let score = f32::from_bits(pair[1]);
            if score == f32::NEG_INFINITY {
                continue;
            }
            ensure!(score.is_finite(), "invalid Ergo logits");
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((pair[0], score));
            }
        }
        Ok(best.context("no finite Ergo token available")?.0)
    }
}
impl MultiSequenceModel for Ergo {
    fn reserve_slot(&mut self, id: usize, capacity: usize) -> Result<()> {
        ensure!(
            capacity > 0 && capacity <= self.context,
            "invalid Ergo slot capacity"
        );
        ensure!(
            self.ranks[0]
                .slots
                .get(id)
                .and_then(Option::as_ref)
                .is_none(),
            "Ergo slot is occupied"
        );
        let n = self.ranks.len();
        let c = &self.c;
        let ring = capacity.min(c.local_attention_window + self.batch);
        let bytes = ring * (c.num_key_value_heads / n) * 128 * 2;
        let result = (|| {
            for r in &mut self.ranks {
                r.pool.open(id, capacity)?;
                if r.slots.len() <= id {
                    r.slots.resize_with(id + 1, || None);
                }
                let mut local = Vec::new();
                // DecodeState's header contains token/position, ring and page map.
                // Subsequent words are K/V address pairs in layer order. The slot
                // owns its local buffers and the resident pool owns the global ones.
                let mut decode_state = vec![0, ring as u64, 0];
                for i in 0..c.num_hidden_layers {
                    let (k, v) = if c.global(i) {
                        unsafe { r.pool.layer(&mut r.gpu, i)? }
                    } else {
                        (r.gpu.allocate(bytes)?, r.gpu.allocate(bytes)?)
                    };
                    decode_state.extend([k.device_address(), v.device_address()]);
                    local.push((!c.global(i)).then_some((k, v)));
                }
                r.slots[id] = Some(Slot {
                    capacity,
                    ring,
                    local,
                    decode_state,
                });
            }
            Ok(())
        })();
        if result.is_err() {
            self.release_slot(id);
            return result;
        }
        if self.positions.len() <= id {
            self.positions.resize(id + 1, 0);
            self.thinking.resize(id + 1, false);
        }
        self.positions[id] = 0;
        self.thinking[id] = false;
        self.selected = id;
        Ok(())
    }
    fn release_slot(&mut self, id: usize) {
        for r in &mut self.ranks {
            r.pool.release(id);
            if let Some(s) = r.slots.get_mut(id) {
                *s = None;
            }
        }
        if let Some(p) = self.positions.get_mut(id) {
            *p = 0;
        }
    }
    fn select_slot(&mut self, id: usize) -> Result<()> {
        ensure!(
            self.ranks[0]
                .slots
                .get(id)
                .and_then(Option::as_ref)
                .is_some(),
            "unknown Ergo slot"
        );
        self.selected = id;
        Ok(())
    }
    fn prefill_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        self.run(tokens, false)?;
        for r in &mut self.ranks {
            r.gpu.synchronize()?;
        }
        Ok(())
    }
    fn snapshot_prefix(&mut self, budget: usize) -> Result<Option<PrefixState>> {
        let pos = self.position();
        let mut states = Vec::new();
        // Each rank stores the same number of KV heads and page markers.
        let per_rank = budget.saturating_sub(1) / self.ranks.len();
        for r in &mut self.ranks {
            let slot = r.slots[self.selected]
                .as_ref()
                .context("no selected Ergo slot")?;
            // A small-capacity slot can use a shorter ring; before wrapping only its
            // initialized prefix is needed. Beyond the window all slots use the same ring.
            let saved = slot
                .local
                .iter()
                .flatten()
                .flat_map(|(k, v)| [k, v])
                .map(|b| (b.clone(), b.byte_len() / slot.ring * slot.ring.min(pos)))
                .collect::<Vec<_>>();
            let Some(state) = (unsafe {
                r.pool
                    .snapshot(&mut r.gpu, self.selected, pos, &saved, per_rank)?
            }) else {
                return Ok(None);
            };
            states.push(state);
        }
        let mut states = states.into_iter();
        Ok(Some(states.next().unwrap().with_peers(
            states.collect(),
            vec![u8::from(self.thinking[self.selected])],
        )?))
    }
    fn restore_prefix(&mut self, state: &PrefixState) -> Result<bool> {
        let [thinking @ 0..=1] = state.host_state() else {
            return Ok(false);
        };
        if state.ranks().count() != self.ranks.len() {
            return Ok(false);
        }
        let pos = state.tokens();
        let id = self.selected;
        // Once a ring wraps, the physical layout depends on its capacity. Only
        // full-size rings can wrap before a restorable, extendible prefix ends.
        let result = (|| {
            for (r, state) in self.ranks.iter_mut().zip(state.ranks()) {
                let slot = r.slots[id].as_ref().context("no selected Ergo slot")?;
                if pos > slot.capacity {
                    return Ok(false);
                }
                let saved = slot
                    .local
                    .iter()
                    .flatten()
                    .flat_map(|(k, v)| [k, v])
                    .map(|b| (b.clone(), b.byte_len() / slot.ring * slot.ring.min(pos)))
                    .collect::<Vec<_>>();
                if !r.pool.restore(&mut r.gpu, id, state, &saved)? {
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        if matches!(result, Ok(true)) {
            self.positions[id] = pos;
            self.thinking[id] = *thinking != 0;
        } else {
            self.positions[id] = 0;
            self.thinking[id] = false;
            for r in &mut self.ranks {
                r.pool.reset(id);
            }
        }
        result
    }
}
