use anyhow::Result;
use rink_core::{
    MultiSequenceModel,
    paged_kv::{PAGE_TOKENS, PrefixState},
};
use std::collections::VecDeque;

// The slab already holds the full-attention KV. This budget is for host copies
// of private sliding-window/recurrent state and the exact prompt keys.
const CACHE_BYTES: usize = 512 << 20;
const MAX_ENTRIES: usize = 16;

struct Entry {
    tokens: Vec<u32>,
    state: PrefixState,
}

impl Entry {
    fn bytes(&self) -> usize {
        self.state.bytes() + self.tokens.len() * 4
    }
}

#[derive(Default)]
pub(super) struct PrefixCache {
    entries: VecDeque<Entry>,
    bytes: usize,
}

pub(super) struct Plan {
    pub cached: usize,
    checkpoints: VecDeque<usize>,
}

impl Plan {
    pub fn next_end(&self, proposed: usize) -> usize {
        self.checkpoints
            .front()
            .map_or(proposed, |&pos| proposed.min(pos))
    }
    pub fn reached(&mut self, offset: usize) -> bool {
        if self.checkpoints.front() != Some(&offset) {
            return false;
        }
        self.checkpoints.pop_front();
        true
    }
}

impl PrefixCache {
    pub fn prepare(
        &mut self,
        model: &mut impl MultiSequenceModel,
        tokens: &[u32],
        header: usize,
    ) -> Result<Plan> {
        // Leave a suffix to produce logits, even on a repeated identical prompt.
        let last = tokens.len().saturating_sub(1) / PAGE_TOKENS * PAGE_TOKENS;
        let mut shared = 0;
        let mut matches = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            let common = entry
                .tokens
                .iter()
                .zip(tokens)
                .take_while(|(a, b)| a == b)
                .count();
            shared = shared.max(common);
            if common == entry.tokens.len() && common <= last {
                matches.push((common, index));
            }
        }
        matches.sort_unstable_by(|a, b| b.cmp(a));
        let mut cached = 0;
        for (len, index) in matches {
            if model.restore_prefix(&self.entries[index].state)? {
                let entry = self.entries.remove(index).unwrap();
                self.entries.push_back(entry);
                cached = len;
                break;
            }
        }
        // Keep the stable system/tools, a boundary learned from diverging
        // requests, and the history just before generation. No per-page copies
        // of the model's private state on long prompts.
        let mut checkpoints: Vec<_> = [header, shared, last]
            .into_iter()
            .map(|n| n.min(last) / PAGE_TOKENS * PAGE_TOKENS)
            .filter(|&n| n > cached)
            .collect();
        checkpoints.sort_unstable();
        checkpoints.dedup();
        Ok(Plan {
            cached,
            checkpoints: checkpoints.into(),
        })
    }

    pub fn record(&mut self, model: &mut impl MultiSequenceModel, tokens: &[u32]) -> Result<()> {
        let Some(state) = model.snapshot_prefix(CACHE_BYTES.saturating_sub(tokens.len() * 4))?
        else {
            return Ok(());
        };
        if let Some(index) = self.entries.iter().position(|e| e.tokens == tokens) {
            self.bytes -= self.entries.remove(index).unwrap().bytes();
        }
        let entry = Entry {
            tokens: tokens.to_vec(),
            state,
        };
        let bytes = entry.bytes();
        while self.entries.len() >= MAX_ENTRIES || self.bytes + bytes > CACHE_BYTES {
            self.bytes -= self
                .entries
                .pop_front()
                .expect("checkpoint fits budget")
                .bytes();
        }
        self.bytes += bytes;
        self.entries.push_back(entry);
        Ok(())
    }
}
