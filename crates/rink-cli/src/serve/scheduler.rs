use super::codec::{Codec, ReplyDecoder};
use super::prefix_cache::{Plan, PrefixCache};
use super::protocol::{ApiFunction, Settings};
use anyhow::{Context, Result};
use rink_core::MultiSequenceModel;
use std::{collections::VecDeque, time::Instant};
use tokio::sync::{OwnedSemaphorePermit, mpsc, oneshot};

pub(super) enum Output {
    Text(String),
    Finished {
        reason: &'static str,
        tokens: usize,
        calls: Vec<ApiFunction>,
    },
    Failed(String),
}

pub(super) struct Job {
    pub id: String,
    pub prompt: Vec<u32>,
    pub header_tokens: usize,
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
    /// most one prefill chunk or one decode, and never waits for a client.
    fn advance(
        &mut self,
        model: &mut impl MultiSequenceModel,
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
            let end = self
                .plan
                .next_end((self.offset + chunk).min(self.job.prompt.len()));
            let part = &self.job.prompt[self.offset..end];
            if end < self.job.prompt.len() {
                model.prefill_prefix(part).context("prefilling prefix")?;
                self.offset = end;
                if self.plan.reached(end) {
                    // A checkpoint is optional. Capture reads only completed state.
                    if let Err(error) = cache.record(model, &self.job.prompt[..end]) {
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
            if let Some(text) = self
                .decoder
                .push(token)
                .context("parsing generated token")?
            {
                // The sole sender keeps one slot for a terminal error or finish.
                anyhow::ensure!(self.job.output.capacity() > 1, "client output buffer full");
                match self.job.output.try_send(Output::Text(text)) {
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

fn advance_slot(
    slot: usize,
    active: &mut Option<Active<'_>>,
    model: &mut impl MultiSequenceModel,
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
                    "slot":slot, "prompt_tokens":chat.job.prompt.len(), "cached_tokens":chat.plan.cached,
                    "processed_tokens":chat.offset, "completion_tokens":chat.generated, "error":message
                })
            );
            let _ = chat.job.output.try_send(Output::Failed(message));
        }
    }
    *active = None;
    model.release_slot(slot);
    true
}

pub(super) fn run(
    model: &mut impl MultiSequenceModel,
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
                match model.reserve_slot(id, job.prompt.len() + job.limit) {
                    Ok(()) => {
                        let plan = model
                            .select_slot(id)
                            .and_then(|()| cache.prepare(model, &job.prompt, job.header_tokens));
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
        for (slot, chat) in active.iter_mut().enumerate() {
            if chat.as_ref().is_some_and(|c| c.last_token.is_some())
                && advance_slot(slot, chat, model, chunk, codec, &mut cache)
            {
                memory_blocked = false;
            }
        }
        // One rotating prefill per round gives prompts progress and bounds
        // how much prompt work can delay an already streaming reply.
        if let Some(slot) = (0..slots)
            .map(|i| (next_prefill + i) % slots)
            .find(|&i| active[i].as_ref().is_some_and(|c| c.last_token.is_none()))
        {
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
