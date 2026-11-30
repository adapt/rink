use super::codec::{Codec, ReplyDecoder};
use super::prefix_cache::{Plan, PrefixCache};
use super::protocol::{ApiFunction, Settings};
use anyhow::Result;
use rink_core::MultiSequenceModel;
use std::collections::VecDeque;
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
        model.select_slot(slot)?;
        let token = if let Some(previous) = self.last_token {
            model.step_greedy(previous)?
        } else {
            let end = self
                .plan
                .next_end((self.offset + chunk).min(self.job.prompt.len()));
            let part = &self.job.prompt[self.offset..end];
            if end < self.job.prompt.len() {
                model.prefill_prefix(part)?;
                self.offset = end;
                if self.plan.reached(end) {
                    // A checkpoint is optional. Capture reads only completed state.
                    if let Err(error) = cache.record(model, &self.job.prompt[..end]) {
                        eprintln!("prefix snapshot skipped: {error}");
                    }
                }
                return Ok(false);
            }
            model.prefill_greedy(part)?
        };

        self.generated += 1;
        let (reason, calls) = if codec.is_stop(token) {
            let calls = self.decoder.finish(&self.job.settings)?;
            (
                if calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                },
                calls,
            )
        } else {
            if let Some(text) = self.decoder.push(token)? {
                if self.job.output.try_send(Output::Text(text)).is_err() {
                    return Ok(true);
                }
            }
            if self.generated < self.job.limit {
                self.last_token = Some(token);
                return Ok(false);
            }
            ("length", Vec::new())
        };
        let _ = self.job.output.try_send(Output::Finished {
            reason,
            tokens: self.generated,
            calls,
        });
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
            let _ = chat
                .job
                .output
                .try_send(Output::Failed(format!("{error:#}")));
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
            let prefill =
                if active.iter().flatten().count() == 1 && waiting.is_empty() && jobs.is_empty() {
                    idle_chunk
                } else {
                    chunk
                };
            if advance_slot(slot, &mut active[slot], model, prefill, codec, &mut cache) {
                memory_blocked = false;
            }
            next_prefill = (slot + 1) % slots;
        }
    }
}
