//! Application model registry. Detection uses checkpoint metadata, never its path.
use anyhow::{Context, Result, bail};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Inkling,
    Bonsai,
    Ergo,
    Qwen4,
}
impl Kind {
    pub fn detect(directory: &Path) -> Result<Self> {
        let c: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        match c
            .get("model_type")
            .and_then(|v| v.as_str())
            .context("config.json is missing model_type")?
        {
            "inkling2_loop" => Ok(Self::Inkling),
            "prism_hadamard_qwen35" => Ok(Self::Bonsai),
            "qwen4_moe" => Ok(Self::Qwen4),
            "ergo" => Ok(Self::Ergo),
            other => bail!(
                "unsupported model_type {other:?}; supported models: Inkling 2 Mini, Bonsai 2.5, Ergo, Qwen4-35B-A3B"
            ),
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod loaded {
    use super::*;
    use crate::Device;
    use rink_core::{Accelerator, AutoregressiveModel, KvCachePrecision, MultiSequenceModel};

    pub enum Model {
        #[cfg(target_os = "macos")]
        Qwen4(Box<rink_qwen4::Qwen4>),
        Inkling(Box<rink_inkling::Inkling<Device>>),
        Bonsai(Box<rink_bonsai::Bonsai<Device>>),
        #[cfg(target_os = "linux")]
        Ergo(Box<rink_ergo::Ergo>),
    }
    fn pool_pages(
        device: &Device,
        layout: rink_core::paged_kv::Layout,
        cache_bytes: usize,
        context: usize,
        slots: usize,
        requested: Option<usize>,
    ) -> Result<usize> {
        use rink_core::paged_kv::PAGE_TOKENS;
        let row = layout.bytes_per_token();
        if row == 0 {
            return Ok(0);
        }
        let available = device
            .recommended_memory()
            .saturating_sub(device.allocated_memory()) as usize;
        let private = cache_bytes - row * context;
        // Leave room for device allocation rounding, page tables, and changes
        // in shared workspace size as prompt shapes change.
        let bytes = available
            .saturating_sub(available / 20)
            .saturating_sub(private.saturating_mul(slots));
        let slab_limit = layout.max_tokens(device.max_buffer_bytes());
        let max_pages = (bytes / row).min(slab_limit) / PAGE_TOKENS;
        let pages = match requested {
            Some(tokens) => {
                anyhow::ensure!(
                    tokens > 0 && tokens.div_ceil(PAGE_TOKENS) <= max_pages,
                    "requested KV pool exceeds the available {} tokens",
                    max_pages * PAGE_TOKENS
                );
                tokens.div_ceil(PAGE_TOKENS)
            }
            None => max_pages.min(context.div_ceil(PAGE_TOKENS).saturating_mul(slots)),
        };
        anyhow::ensure!(
            pages > 0,
            "insufficient memory for a KV pool and {slots} active chats"
        );
        Ok(pages)
    }
    fn check_slot(
        device: &Device,
        layout: rink_core::paged_kv::Layout,
        cache_bytes: usize,
        pool: Option<usize>,
        capacity: usize,
    ) -> Result<()> {
        let mut needed = cache_bytes as u64;
        if let Some(total) = pool {
            anyhow::ensure!(
                capacity <= total,
                rink_core::InsufficientMemory(format!(
                    "the request's {capacity}-token budget exceeds the {total}-token KV pool"
                ))
            );
            needed -= (layout.bytes_per_token() * capacity) as u64;
            needed += (capacity.div_ceil(rink_core::paged_kv::PAGE_TOKENS) * 4) as u64;
        }
        let available = device
            .recommended_memory()
            .saturating_sub(device.allocated_memory());
        anyhow::ensure!(
            needed <= available,
            rink_core::InsufficientMemory(format!(
                "the {capacity}-token sequence needs {needed} bytes of cache, {available} bytes available"
            ))
        );
        Ok(())
    }
    impl Model {
        pub fn load(
            device: Device,
            directory: &Path,
            context: usize,
            kv: KvCachePrecision,
            batch: Option<usize>,
        ) -> Result<Self> {
            let mut model = Self::load_for_serving(device, directory, context, kv, batch)?;
            model.reserve_slot(0, context)?;
            Ok(model)
        }
        pub fn load_for_serving(
            device: Device,
            directory: &Path,
            context: usize,
            kv: KvCachePrecision,
            batch: Option<usize>,
        ) -> Result<Self> {
            match Kind::detect(directory)? {
                Kind::Inkling => {
                    let mut m =
                        rink_inkling::Inkling::load_for_serving(device, directory, context, kv)?;
                    if let Some(n) = batch {
                        m.set_prefill_batch_limit(n)?;
                    }
                    Ok(Self::Inkling(Box::new(m)))
                }
                Kind::Qwen4 => {
                    #[cfg(target_os = "macos")]
                    {
                        anyhow::ensure!(
                            kv == KvCachePrecision::F16,
                            "Qwen4 requires f16 KV storage"
                        );
                        Ok(Self::Qwen4(Box::new(rink_qwen4::Qwen4::load(
                            device,
                            directory,
                            context,
                            batch.unwrap_or(rink_qwen4::DEFAULT_PREFILL_BATCH),
                        )?)))
                    }
                    #[cfg(not(target_os = "macos"))]
                    anyhow::bail!("Qwen4 requires macOS with Metal")
                }
                Kind::Ergo => {
                    #[cfg(target_os = "linux")]
                    {
                        anyhow::ensure!(kv == KvCachePrecision::F16, "Ergo uses 16-bit KV storage");
                        Ok(Self::Ergo(Box::new(rink_ergo::Ergo::load(
                            device, directory, context, batch,
                        )?)))
                    }
                    #[cfg(not(target_os = "linux"))]
                    anyhow::bail!("Ergo requires Linux with NVIDIA CUDA")
                }
                Kind::Bonsai => {
                    crate::bonsai::validate(kv, batch)?;
                    Ok(Self::Bonsai(Box::new(
                        rink_bonsai::Bonsai::load_for_serving(
                            device,
                            directory,
                            context,
                            batch.unwrap_or(rink_bonsai::DEFAULT_PREFILL_BATCH),
                        )?,
                    )))
                }
            }
        }
        pub fn accelerator(&self) -> &Device {
            match self {
                Self::Inkling(m) => m.accelerator(),
                Self::Bonsai(m) => m.accelerator(),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.accelerator(),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.accelerator(),
            }
        }
        pub fn accelerator_mut(&mut self) -> &mut Device {
            match self {
                Self::Inkling(m) => m.accelerator_mut(),
                Self::Bonsai(m) => m.accelerator_mut(),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.accelerator_mut(),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.accelerator_mut(),
            }
        }
        pub fn device_name(&self) -> &str {
            self.accelerator().name()
        }
        pub fn enable_kv_pool(
            &mut self,
            context: usize,
            slots: usize,
            requested: Option<usize>,
        ) -> Result<usize> {
            let pages = match self {
                Self::Inkling(m) => {
                    m.set_kv_pool(None)?;
                    let pages = pool_pages(
                        m.accelerator(),
                        m.kv_layout(),
                        m.cache_bytes(context)?,
                        context,
                        slots,
                        requested,
                    )?;
                    if pages > 0 {
                        m.set_kv_pool(Some(pages))?;
                    }
                    pages
                }
                Self::Bonsai(m) => {
                    m.set_kv_pool(None)?;
                    let pages = pool_pages(
                        m.accelerator(),
                        m.kv_layout(),
                        m.config().text_config.cache_bytes(context)?,
                        context,
                        slots,
                        requested,
                    )?;
                    if pages > 0 {
                        m.set_kv_pool(Some(pages))?;
                    }
                    pages
                }
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => return m.enable_pool(slots, requested),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => return m.configure_pool(slots, requested),
            };
            Ok(pages * rink_core::paged_kv::PAGE_TOKENS)
        }
        pub fn concurrent_prefill_chunk(&self) -> usize {
            match self {
                #[cfg(target_os = "linux")]
                Self::Ergo(_) => 192,
                _ => 32,
            }
        }
        pub fn prefill_batch_limit(&self) -> usize {
            match self {
                Self::Inkling(m) => m.prefill_batch_limit(),
                Self::Bonsai(m) => m.prefill_batch_limit(),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.prefill_batch_limit(),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.prefill_batch_limit(),
            }
        }
        pub fn prefill_progress(
            &mut self,
            tokens: &[u32],
            mut progress: impl FnMut(usize),
        ) -> Result<u32> {
            match self {
                Self::Inkling(m) => m.prefill_greedy_with_progress(tokens, |event| match event {
                    rink_inkling::PrefillProgress::Prompt {
                        completed_tokens, ..
                    } => progress(completed_tokens),
                    rink_inkling::PrefillProgress::Complete => progress(tokens.len()),
                    _ => {}
                }),
                Self::Bonsai(m) => m.prefill_greedy_with_progress(tokens, progress),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.prefill_progress(tokens, progress),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => {
                    anyhow::ensure!(
                        tokens.len() <= m.context_capacity().saturating_sub(m.position()),
                        "Ergo context exceeded"
                    );
                    let mut chunks = tokens.chunks(m.prefill_batch_limit());
                    let last = chunks
                        .next_back()
                        .ok_or_else(|| anyhow::anyhow!("empty Ergo prompt"))?;
                    for (i, chunk) in chunks.enumerate() {
                        m.prefill_prefix(chunk)?;
                        progress((i + 1) * m.prefill_batch_limit());
                    }
                    let token = m.prefill_greedy(last)?;
                    progress(tokens.len());
                    Ok(token)
                }
            }
        }
    }
    impl AutoregressiveModel for Model {
        fn context_capacity(&self) -> usize {
            match self {
                Self::Inkling(m) => m.context_capacity(),
                Self::Bonsai(m) => m.context_capacity(),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.context_capacity(),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.context_capacity(),
            }
        }
        fn position(&self) -> usize {
            match self {
                Self::Inkling(m) => m.position(),
                Self::Bonsai(m) => m.position(),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.position(),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.position(),
            }
        }
        fn reset(&mut self) -> Result<()> {
            match self {
                Self::Inkling(m) => m.reset(),
                Self::Bonsai(m) => m.reset(),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.reset(),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.reset(),
            }
        }
        fn step(&mut self, token: u32) -> Result<Vec<f32>> {
            match self {
                Self::Inkling(m) => m.step(token),
                Self::Bonsai(m) => m.step(token),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.step(token),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.step(token),
            }
        }
        fn step_greedy(&mut self, token: u32) -> Result<u32> {
            match self {
                Self::Inkling(m) => m.step_greedy(token),
                Self::Bonsai(m) => m.step_greedy(token),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.step_greedy(token),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.step_greedy(token),
            }
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
            match self {
                Self::Inkling(m) => m.prefill(tokens),
                Self::Bonsai(m) => m.prefill(tokens),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.prefill(tokens),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.prefill(tokens),
            }
        }
        fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32> {
            match self {
                Self::Inkling(m) => m.prefill_greedy(tokens),
                Self::Bonsai(m) => m.prefill_greedy(tokens),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.prefill_greedy(tokens),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.prefill_greedy(tokens),
            }
        }
    }
    impl MultiSequenceModel for Model {
        fn reserve_slot(&mut self, slot: usize, capacity: usize) -> Result<()> {
            match self {
                Self::Inkling(m) => {
                    check_slot(
                        m.accelerator(),
                        m.kv_layout(),
                        m.cache_bytes(capacity)?,
                        m.paged_capacity(),
                        capacity,
                    )?;
                    m.reserve_slot(slot, capacity)
                }
                Self::Bonsai(m) => {
                    check_slot(
                        m.accelerator(),
                        m.kv_layout(),
                        m.config().text_config.cache_bytes(capacity)?,
                        m.paged_capacity(),
                        capacity,
                    )?;
                    m.reserve_slot(slot, capacity)
                }
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.reserve_slot(slot, capacity),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.reserve_slot(slot, capacity),
            }
        }
        fn release_slot(&mut self, slot: usize) {
            match self {
                Self::Inkling(m) => m.release_slot(slot),
                Self::Bonsai(m) => m.release_slot(slot),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.release_slot(slot),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.release_slot(slot),
            }
        }
        fn select_slot(&mut self, slot: usize) -> Result<()> {
            match self {
                Self::Inkling(m) => m.select_slot(slot),
                Self::Bonsai(m) => m.select_slot(slot),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.select_slot(slot),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.select_slot(slot),
            }
        }
        fn snapshot_prefix(
            &mut self,
            budget: usize,
        ) -> Result<Option<rink_core::paged_kv::PrefixState>> {
            match self {
                Self::Inkling(m) => m.snapshot_prefix(budget),
                Self::Bonsai(m) => m.snapshot_prefix(budget),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.snapshot_prefix(budget),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.snapshot_prefix(budget),
            }
        }
        fn restore_prefix(&mut self, state: &rink_core::paged_kv::PrefixState) -> Result<bool> {
            match self {
                Self::Inkling(m) => m.restore_prefix(state),
                Self::Bonsai(m) => m.restore_prefix(state),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.restore_prefix(state),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.restore_prefix(state),
            }
        }
        fn prefill_prefix(&mut self, tokens: &[u32]) -> Result<()> {
            match self {
                Self::Inkling(m) => m.prefill_prefix(tokens),
                Self::Bonsai(m) => m.prefill_prefix(tokens),
                #[cfg(target_os = "macos")]
                Self::Qwen4(m) => m.prefill_prefix(tokens),
                #[cfg(target_os = "linux")]
                Self::Ergo(m) => m.prefill_prefix(tokens),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routes_both_architectures_from_metadata() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        assert_eq!(
            Kind::detect(&root.join("inkling/tests/fixtures/tiny")).unwrap(),
            Kind::Inkling
        );
        assert_eq!(
            Kind::detect(&root.join("bonsai/tests/fixtures/tiny")).unwrap(),
            Kind::Bonsai
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn fixture_directory(architecture: &str, context: usize) -> tempfile::TempDir {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../models/{architecture}/tests/fixtures/tiny"));
        let directory = tempfile::tempdir().unwrap();
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
        let field = if architecture == "inkling" {
            "model_max_length"
        } else {
            "max_position_embeddings"
        };
        config["text_config"][field] = context.into();
        std::fs::write(directory.path().join("config.json"), config.to_string()).unwrap();
        std::fs::copy(
            source.join("model.safetensors"),
            directory.path().join("model.safetensors"),
        )
        .unwrap();
        directory
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn fixture_model(
        architecture: &str,
        context: usize,
        precision: rink_core::KvCachePrecision,
    ) -> loaded::Model {
        let directory = fixture_directory(architecture, context);
        loaded::Model::load_for_serving(
            crate::Device::new().unwrap(),
            directory.path(),
            context,
            precision,
            Some(32),
        )
        .unwrap()
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    #[ignore = "requires a GPU"]
    fn prefix_snapshots_fork_private_state_and_survive_only_while_pages_match() {
        use rink_core::{
            AutoregressiveModel,
            KvCachePrecision::{F16, F32},
            MultiSequenceModel,
        };
        for (arch, precision) in [("inkling", F16), ("inkling", F32), ("bonsai", F16)] {
            let mut model = fixture_model(arch, 512, precision);
            model.enable_kv_pool(512, 2, Some(512)).unwrap();
            let prefix: Vec<_> = (0..128).map(|i| 1 + i % 13).collect();
            let a = [9, 1, 7];
            let b = [1, 2, 4];
            let mut cold = |suffix: &[u32]| {
                model.reserve_slot(0, 512).unwrap();
                model.select_slot(0).unwrap();
                model.prefill_prefix(&prefix).unwrap();
                let logits = model.prefill(suffix).unwrap();
                model.release_slot(0);
                logits
            };
            let (expected_a, expected_b) = (cold(&a), cold(&b));
            model.reserve_slot(0, 256).unwrap();
            model.prefill_prefix(&prefix).unwrap();
            assert!(model.snapshot_prefix(1).unwrap().is_none());
            let state = model.snapshot_prefix(usize::MAX).unwrap().unwrap();
            model.reserve_slot(1, 384).unwrap();
            model.select_slot(1).unwrap();
            assert!(model.restore_prefix(&state).unwrap());
            assert_eq!(model.position(), 128);
            assert_eq!(model.prefill(&b).unwrap(), expected_b);
            model.select_slot(0).unwrap();
            assert_eq!(model.prefill(&a).unwrap(), expected_a);
            model.release_slot(0);
            model.release_slot(1);
            // Cached pages are reclaimable, including when one sequence grows
            // all the way to the configured context limit.
            model.reserve_slot(0, 512).unwrap();
            model.select_slot(0).unwrap();
            model.prefill_prefix(&vec![3; 512]).unwrap();
            model.release_slot(0);
            model.reserve_slot(0, 512).unwrap();
            assert!(!model.restore_prefix(&state).unwrap());
            assert_eq!(model.position(), 0);
            model.prefill_prefix(&prefix).unwrap();
            assert_eq!(model.prefill(&a).unwrap(), expected_a);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    #[ignore = "requires GPU kernel profiling"]
    fn chat_and_fragmented_server_slots_dispatch_identical_kernels() {
        use loaded::Model;
        use rink_core::{AutoregressiveModel, KvCachePrecision, MultiSequenceModel};
        use std::collections::BTreeMap;
        for architecture in ["inkling", "bonsai"] {
            let directory = fixture_directory(architecture, 256);
            let mut chat = Model::load(
                crate::Device::new().unwrap(),
                directory.path(),
                256,
                KvCachePrecision::F16,
                Some(32),
            )
            .unwrap();
            let mut server = Model::load_for_serving(
                crate::Device::new().unwrap(),
                directory.path(),
                256,
                KvCachePrecision::F16,
                Some(32),
            )
            .unwrap();
            server.enable_kv_pool(256, 2, None).unwrap();
            server.reserve_slot(0, 256).unwrap();
            let prefix: Vec<_> = (0..128).map(|n| 1 + n % 12).collect();
            chat.prefill_prefix(&prefix).unwrap();
            server.prefill_prefix(&prefix).unwrap();
            server.reserve_slot(1, 128).unwrap();
            server.select_slot(1).unwrap();
            server.prefill_prefix(&[9, 8]).unwrap();
            server.select_slot(0).unwrap();
            // The next prompt grows chat onto physical page 1 and the server slot onto page 2.
            let profile = |model: &mut Model| {
                let device = model.accelerator_mut();
                device.set_profiling(true);
                device.set_kernel_profiling(true).unwrap();
                device.reset_stats();
                let prompt = model.prefill(&[1, 2, 3, 4]).unwrap();
                let decode = model.step(5).unwrap();
                let dispatches: BTreeMap<_, _> = model
                    .accelerator()
                    .kernel_stats()
                    .unwrap()
                    .iter()
                    .map(|(name, stats)| (name.clone(), stats.dispatches))
                    .collect();
                (prompt, decode, dispatches)
            };
            let solo = profile(&mut chat);
            assert!(
                solo.2
                    .contains_key(&format!("{architecture}-paged-kv::cache_write"))
            );
            assert_eq!(solo, profile(&mut server));
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    #[ignore = "requires a GPU"]
    fn bonsai_long_attention_spans_disjoint_pages_in_one_tile() {
        use rink_core::{AutoregressiveModel, MultiSequenceModel};
        let mut model = fixture_model("bonsai", 4224, rink_core::KvCachePrecision::F16);
        let tokens: Vec<_> = (0..4096).map(|n| 1 + (n * 5) % 13).collect();
        model.reserve_slot(0, 4224).unwrap();
        model.prefill_prefix(&tokens[..128]).unwrap();
        model.prefill_prefix(&tokens[128..]).unwrap();
        let expected = model.prefill(&[1, 2, 3, 4]).unwrap();
        model.release_slot(0);
        model.enable_kv_pool(4224, 2, Some(4352)).unwrap();
        model.reserve_slot(0, 4224).unwrap();
        model.prefill_prefix(&tokens[..128]).unwrap();
        model.reserve_slot(1, 128).unwrap();
        model.select_slot(1).unwrap();
        model.prefill_prefix(&[12, 10, 8]).unwrap();
        model.select_slot(0).unwrap();
        model.prefill_prefix(&tokens[128..]).unwrap();
        assert_eq!(model.prefill(&[1, 2, 3, 4]).unwrap(), expected);
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    #[ignore = "requires a GPU"]
    fn fragmented_pages_match_solo_logits_and_retry_without_losing_state() {
        use rink_core::KvCachePrecision::{F16, F32};
        use rink_core::{AutoregressiveModel, MultiSequenceModel, paged_kv::PagesBusy};
        for (architecture, precision) in [("inkling", F16), ("inkling", F32), ("bonsai", F16)] {
            let mut model = fixture_model(architecture, 512, precision);
            let a: Vec<_> = (0..128).map(|n| 1 + n % 12).collect();
            let b: Vec<_> = (0..128).map(|n| 1 + (n * 5) % 13).collect();
            model.reserve_slot(0, 256).unwrap();
            let mut expected = Vec::new();
            for prefix in [&a, &b] {
                model.reset().unwrap();
                model.prefill_prefix(prefix).unwrap();
                expected.push((
                    model.step(5).unwrap(),
                    model.prefill(&[2, 3, 4, 5]).unwrap(),
                ));
            }
            model.release_slot(0);

            // Four pages of declared demand share three physical pages.
            model.enable_kv_pool(512, 2, Some(384)).unwrap();
            for (slot, prefix) in [&a, &b].into_iter().enumerate() {
                model.reserve_slot(slot, 256).unwrap();
                model.select_slot(slot).unwrap();
                model.prefill_prefix(prefix).unwrap();
            }
            model.select_slot(0).unwrap();
            assert_eq!(model.step(5).unwrap(), expected[0].0);
            model.select_slot(1).unwrap();
            assert!(model.step(5).unwrap_err().is::<PagesBusy>());
            assert_eq!(model.position(), 128);
            model.select_slot(0).unwrap();
            assert_eq!(model.prefill(&[2, 3, 4, 5]).unwrap(), expected[0].1);
            model.release_slot(0);
            model.select_slot(1).unwrap();
            assert_eq!(model.step(5).unwrap(), expected[1].0);
            // A new chat reuses the other physical page while B is still resident.
            model.reserve_slot(0, 128).unwrap();
            model.select_slot(0).unwrap();
            model.prefill_prefix(&a).unwrap();
            model.select_slot(1).unwrap();
            assert_eq!(model.prefill(&[2, 3, 4, 5]).unwrap(), expected[1].1);
            model.reset().unwrap();
            model.prefill_prefix(&b).unwrap();
            assert_eq!(model.step(5).unwrap(), expected[1].0);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    #[ignore = "requires a GPU"]
    fn interleaving_and_reusing_slots_preserves_every_logit() {
        use super::loaded::Model;
        use rink_core::{AutoregressiveModel, KvCachePrecision, MultiSequenceModel};
        for architecture in ["inkling", "bonsai"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../models/{architecture}/tests/fixtures/tiny"));
            let mut model = Model::load_for_serving(
                crate::Device::new().unwrap(),
                &path,
                16,
                KvCachePrecision::F16,
                Some(32),
            )
            .unwrap();
            model.enable_kv_pool(16, 2, None).unwrap();
            model.reserve_slot(0, 16).unwrap();
            let baseline = |model: &mut Model, prefix: &[u32], last: u32| {
                model.reset().unwrap();
                model.prefill_prefix(prefix).unwrap();
                let logits = model.prefill(&[last]).unwrap();
                let next = model.step(3).unwrap();
                (logits, next)
            };
            let a = baseline(&mut model, &[1, 2, 3, 4, 5], 6);
            let b = baseline(&mut model, &[7, 8], 9);
            model.reset().unwrap();
            model.reserve_slot(1, 4).unwrap();
            model.prefill_prefix(&[1, 2, 3, 4, 5]).unwrap();
            model.select_slot(1).unwrap();
            model.prefill_prefix(&[7, 8]).unwrap();
            model.select_slot(0).unwrap();
            assert_eq!(model.prefill(&[6]).unwrap(), a.0);
            model.select_slot(1).unwrap();
            assert_eq!(model.prefill(&[9]).unwrap(), b.0);
            model.select_slot(0).unwrap();
            assert_eq!(model.step(3).unwrap(), a.1);
            assert_eq!(baseline(&mut model, &[7, 8], 9), b);
            model.select_slot(1).unwrap();
            assert_eq!(model.position(), 3);
            assert_eq!(model.step(3).unwrap(), b.1);
            assert_eq!(model.context_capacity(), 4);
            assert!(model.step(1).is_err());
            model.release_slot(1);
            assert!(model.select_slot(1).is_err());
            model.reserve_slot(1, 3).unwrap();
            model.select_slot(1).unwrap();
            assert_eq!(model.position(), 0);
            model.prefill_prefix(&[7, 8]).unwrap();
            assert_eq!(model.prefill(&[9]).unwrap(), b.0);
        }
    }
}
