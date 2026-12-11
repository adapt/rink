use super::ApiError;
use super::codec::{Codec, ReplyDecoder};
use super::prefix_cache::{Plan, PrefixCache};
use super::prompt::Prompt;
use super::protocol::{ApiFunction, Settings};
use anyhow::{Context, Result};
use rink_core::MultiSequenceModel;
use rink_inkling::Image;
use std::{collections::VecDeque, io::Cursor, time::Instant};
use tokio::sync::{OwnedSemaphorePermit, mpsc, oneshot};

pub(super) trait ServeModel: MultiSequenceModel {
    fn prefill_image_prefix(&mut self, tokens: &[u32], image: &Image) -> Result<()>;
}

impl ServeModel for crate::models::loaded::Model {
    fn prefill_image_prefix(&mut self, tokens: &[u32], image: &Image) -> Result<()> {
        match self {
            Self::Inkling(model) => model.prefill_image_prefix(tokens, image),
            #[cfg(target_os = "macos")]
            Self::Qwen4(_) => crate::qwen4::prefill_image(self, tokens, image),
            _ => anyhow::bail!("the selected model does not support image input"),
        }
    }
}

pub(super) enum Output {
    Text(String),
    Reasoning(String),
    Finished {
        reason: &'static str,
        tokens: usize,
        calls: Vec<ApiFunction>,
    },
    Failed(ApiError),
}

pub(super) struct Job {
    pub id: String,
    pub prompt: Prompt,
    pub settings: Settings,
    pub limit: usize,
    pub output: mpsc::Sender<Output>,
    pub _permit: OwnedSemaphorePermit,
}
pub(super) type Submission = (Job, oneshot::Sender<Result<usize>>);

struct Active<'a> {
    job: Job,
    offset: usize,
    plan: Plan,
    admitted_at: Instant,
    last_token: Option<u32>,
    generated: usize,
    decoder: ReplyDecoder<'a>,
}

impl Active<'_> {
    /// A tick returns true when the slot can be released. Each tick performs at
    /// most one text chunk, complete image, or decode, and never waits for a client.
    fn advance(
        &mut self,
        model: &mut impl ServeModel,
        slot: usize,
        chunk: usize,
        codec: &Codec,
        cache: &mut PrefixCache,
    ) -> Result<bool> {
        if self.job.output.is_closed() {
            return Ok(true);
        }
        model.select_slot(slot).context("selecting sequence")?;
        let token = if let Some(previous) = self.last_token {
            model.step_greedy(previous).context("decoding token")?
        } else {
            let prompt = &self.job.prompt;
            let proposed = self
                .plan
                .next_end((self.offset + chunk).min(prompt.tokens.len()));
            let (part, image) = prompt.chunk(self.offset, proposed);
            let end = self.offset + part.len();
            if end < prompt.tokens.len() {
                if let Some(im) = image {
                    let pixels = Image::read(Cursor::new(&*im.bytes)).map_err(InvalidImage)?;
                    model
                        .prefill_image_prefix(part, &pixels)
                        .context("prefilling image attachment")?;
                } else {
                    model.prefill_prefix(part).context("prefilling prefix")?;
                }
                self.offset = end;
                if self.plan.reached(end) {
                    // A checkpoint is optional. Capture reads only completed state.
                    if let Err(error) = cache.record(model, &self.job.prompt, end) {
                        eprintln!(
                            "{}",
                            serde_json::json!({"event":"prefix_snapshot_skipped","request_id":self.job.id,"error":format!("{error:#}")})
                        );
                    }
                }
                return Ok(false);
            }
            let token = model
                .prefill_greedy(part)
                .context("prefilling final prompt chunk")?;
            self.offset = end;
            eprintln!(
                "{}",
                serde_json::json!({
                    "event":"prefill_complete", "request_id":self.job.id,
                    "prefill_tokens":end-self.plan.cached,
                    "elapsed_ms":self.admitted_at.elapsed().as_millis()
                })
            );
            token
        };

        self.generated += 1;
        let (reason, calls) = if codec.is_stop(token) {
            let calls = self
                .decoder
                .finish(&self.job.settings)
                .context("finishing response parser")?;
            (
                if calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                },
                calls,
            )
        } else {
            if let Some(delta) = self
                .decoder
                .push(token)
                .context("parsing generated token")?
            {
                // The sole sender keeps one slot for a terminal error or finish.
                anyhow::ensure!(self.job.output.capacity() > 1, "client output buffer full");
                match self.job.output.try_send(delta) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Closed(_)) => return Ok(true),
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        anyhow::bail!("client output buffer full")
                    }
                }
            }
            if self.generated < self.job.limit {
                self.last_token = Some(token);
                return Ok(false);
            }
            ("length", Vec::new())
        };
        if let Err(mpsc::error::TrySendError::Full(_)) =
            self.job.output.try_send(Output::Finished {
                reason,
                tokens: self.generated,
                calls,
            })
        {
            anyhow::bail!("client output buffer full at completion");
        }
        Ok(true)
    }
}

#[derive(Debug)]
struct InvalidImage(anyhow::Error);
impl std::fmt::Display for InvalidImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid image_url attachment: {:#}", self.0)
    }
}
impl std::error::Error for InvalidImage {}

fn advance_slot(
    slot: usize,
    active: &mut Option<Active<'_>>,
    model: &mut impl ServeModel,
    chunk: usize,
    codec: &Codec,
    cache: &mut PrefixCache,
) -> bool {
    let chat = active.as_mut().expect("scheduler selected an active slot");
    match chat.advance(model, slot, chunk, codec, cache) {
        Ok(false) => return false,
        Ok(true) => {}
        Err(error) if error.is::<rink_core::paged_kv::PagesBusy>() => return false,
        Err(error) => {
            let message = format!("{error:#}");
            eprintln!(
                "{}",
                serde_json::json!({
                    "event":"request_error", "request_id":chat.job.id, "stage":"inference",
                    "slot":slot, "prompt_tokens":chat.job.prompt.tokens.len(), "cached_tokens":chat.plan.cached,
                    "processed_tokens":chat.offset, "completion_tokens":chat.generated, "error":message
                })
            );
            let error = if error.is::<InvalidImage>() {
                ApiError::invalid(message)
            } else {
                ApiError::internal(message)
            };
            let _ = chat.job.output.try_send(Output::Failed(error));
        }
    }
    *active = None;
    model.release_slot(slot);
    true
}

pub(super) fn run(
    model: &mut impl ServeModel,
    codec: &Codec,
    mut jobs: mpsc::Receiver<Submission>,
    slots: usize,
    chunk: usize,
    idle_chunk: usize,
) {
    let mut active: Vec<Option<Active<'_>>> = (0..slots).map(|_| None).collect();
    let mut waiting = VecDeque::new();
    let mut cache = PrefixCache::default();
    let mut next_prefill = 0;
    let mut memory_blocked = false;
    loop {
        if waiting.is_empty() && active.iter().all(Option::is_none) {
            let Some(job) = jobs.blocking_recv() else {
                return;
            };
            waiting.push_back(job);
        }
        while let Ok(job) = jobs.try_recv() {
            waiting.push_back(job);
        }
        if waiting
            .front()
            .is_some_and(|(job, _)| job.output.is_closed())
        {
            memory_blocked = false;
        }
        waiting.retain(|(job, _)| !job.output.is_closed());
        for (id, slot) in active.iter_mut().enumerate() {
            if slot
                .as_ref()
                .is_some_and(|chat| chat.job.output.is_closed())
            {
                *slot = None;
                model.release_slot(id);
                memory_blocked = false;
            }
        }
        // Keep FIFO order under pressure. A large prompt that fits by itself
        // cannot starve behind a stream of short jobs. Retry after a release.
        let mut has_resident = active.iter().any(Option::is_some);
        for (id, slot) in active.iter_mut().enumerate().filter(|(_, s)| s.is_none()) {
            if memory_blocked {
                break;
            }
            while let Some((job, admitted)) = waiting.pop_front() {
                match model.reserve_slot(id, job.prompt.tokens.len() + job.limit) {
                    Ok(()) => {
                        let plan = model
                            .select_slot(id)
                            .and_then(|()| cache.prepare(model, &job.prompt));
                        let plan = match plan {
                            Ok(plan) => plan,
                            Err(error) => {
                                model.release_slot(id);
                                let _ = admitted.send(Err(error));
                                continue;
                            }
                        };
                        let _ = admitted.send(Ok(plan.cached));
                        *slot = Some(Active {
                            decoder: codec.decoder(&job.settings),
                            job,
                            offset: plan.cached,
                            plan,
                            admitted_at: Instant::now(),
                            last_token: None,
                            generated: 0,
                        });
                        has_resident = true;
                        break;
                    }
                    Err(e) if e.is::<rink_core::InsufficientMemory>() && has_resident => {
                        waiting.push_front((job, admitted));
                        memory_blocked = true;
                        break;
                    }
                    Err(e) => {
                        let _ = admitted.send(Err(e));
                    }
                }
            }
        }
        let prefill_slot = (0..slots)
            .map(|i| (next_prefill + i) % slots)
            .find(|&i| active[i].as_ref().is_some_and(|c| c.last_token.is_none()));
        // With a bulk prefill chunk, advance each streaming chat twice so its
        // output rate keeps up while the scheduler works through the new prompt.
        let decode_steps = if prefill_slot.is_some() && chunk >= 128 {
            2
        } else {
            1
        };
        for _ in 0..decode_steps {
            for (slot, chat) in active.iter_mut().enumerate() {
                if chat.as_ref().is_some_and(|c| c.last_token.is_some())
                    && advance_slot(slot, chat, model, chunk, codec, &mut cache)
                {
                    memory_blocked = false;
                }
            }
        }
        if let Some(slot) = prefill_slot {
            let decoding = active
                .iter()
                .flatten()
                .any(|chat| chat.last_token.is_some());
            let prefill = if decoding { chunk } else { idle_chunk };
            if advance_slot(slot, &mut active[slot], model, prefill, codec, &mut cache) {
                memory_blocked = false;
            }
            next_prefill = (slot + 1) % slots;
        }
    }
}
