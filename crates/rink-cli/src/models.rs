//! Application model registry. Detection uses checkpoint metadata, never its path.
use anyhow::{Context, Result, bail};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Inkling,
    Bonsai,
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
            other => bail!(
                "unsupported model_type {other:?}; supported models: Inkling 2 Mini, Bonsai 2.5"
            ),
        }
    }
}

#[cfg(target_os = "macos")]
pub mod loaded {
    use super::*;
    use rink_core::{Accelerator, AutoregressiveModel, KvCachePrecision, MultiSequenceModel};
    use rink_metal::Metal;

    pub enum Model {
        Inkling(Box<rink_inkling::Inkling<Metal>>),
        Bonsai(Box<rink_bonsai::Bonsai<Metal>>),
    }
    impl Model {
        pub fn load(
            device: Metal,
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
            device: Metal,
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
        pub fn accelerator(&self) -> &Metal {
            match self {
                Self::Inkling(m) => m.accelerator(),
                Self::Bonsai(m) => m.accelerator(),
            }
        }
        pub fn accelerator_mut(&mut self) -> &mut Metal {
            match self {
                Self::Inkling(m) => m.accelerator_mut(),
                Self::Bonsai(m) => m.accelerator_mut(),
            }
        }
        pub fn device_name(&self) -> &str {
            self.accelerator().name()
        }
        pub fn prefill_batch_limit(&self) -> usize {
            match self {
                Self::Inkling(m) => m.prefill_batch_limit(),
                Self::Bonsai(m) => m.prefill_batch_limit(),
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
            }
        }
    }
    impl AutoregressiveModel for Model {
        fn context_capacity(&self) -> usize {
            match self {
                Self::Inkling(m) => m.context_capacity(),
                Self::Bonsai(m) => m.context_capacity(),
            }
        }
        fn position(&self) -> usize {
            match self {
                Self::Inkling(m) => m.position(),
                Self::Bonsai(m) => m.position(),
            }
        }
        fn reset(&mut self) -> Result<()> {
            match self {
                Self::Inkling(m) => m.reset(),
                Self::Bonsai(m) => m.reset(),
            }
        }
        fn step(&mut self, token: u32) -> Result<Vec<f32>> {
            match self {
                Self::Inkling(m) => m.step(token),
                Self::Bonsai(m) => m.step(token),
            }
        }
        fn step_greedy(&mut self, token: u32) -> Result<u32> {
            match self {
                Self::Inkling(m) => m.step_greedy(token),
                Self::Bonsai(m) => m.step_greedy(token),
            }
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
            match self {
                Self::Inkling(m) => m.prefill(tokens),
                Self::Bonsai(m) => m.prefill(tokens),
            }
        }
        fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32> {
            match self {
                Self::Inkling(m) => m.prefill_greedy(tokens),
                Self::Bonsai(m) => m.prefill_greedy(tokens),
            }
        }
    }
    impl MultiSequenceModel for Model {
        fn reserve_slot(&mut self, slot: usize, capacity: usize) -> Result<()> {
            let needed = match self {
                Self::Inkling(m) => m.cache_bytes(capacity)?,
                Self::Bonsai(m) => m.config().text_config.cache_bytes(capacity)?,
            } as u64;
            let device = self.accelerator();
            let available = device
                .recommended_memory()
                .saturating_sub(device.allocated_memory());
            anyhow::ensure!(
                needed <= available,
                rink_core::InsufficientMemory(format!(
                    "the {capacity}-token sequence needs {needed} bytes of cache, {available} bytes available"
                ))
            );
            match self {
                Self::Inkling(m) => m.reserve_slot(slot, capacity),
                Self::Bonsai(m) => m.reserve_slot(slot, capacity),
            }
        }
        fn release_slot(&mut self, slot: usize) {
            match self {
                Self::Inkling(m) => m.release_slot(slot),
                Self::Bonsai(m) => m.release_slot(slot),
            }
        }
        fn select_slot(&mut self, slot: usize) -> Result<()> {
            match self {
                Self::Inkling(m) => m.select_slot(slot),
                Self::Bonsai(m) => m.select_slot(slot),
            }
        }
        fn prefill_prefix(&mut self, tokens: &[u32]) -> Result<()> {
            match self {
                Self::Inkling(m) => m.prefill_prefix(tokens),
                Self::Bonsai(m) => m.prefill_prefix(tokens),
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

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a Metal GPU"]
    fn interleaving_and_reusing_slots_preserves_every_logit() {
        use super::loaded::Model;
        use rink_core::{AutoregressiveModel, KvCachePrecision, MultiSequenceModel};
        for architecture in ["inkling", "bonsai"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../models/{architecture}/tests/fixtures/tiny"));
            let mut model = Model::load(
                rink_metal::Metal::new().unwrap(),
                &path,
                16,
                KvCachePrecision::F16,
                Some(32),
            )
            .unwrap();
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
