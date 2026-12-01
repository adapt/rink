use super::prompt::{Prompt, PromptImage};
use anyhow::Result;
use rink_core::{MultiSequenceModel, paged_kv::PrefixState};
use std::collections::VecDeque;

// The slab already holds the full-attention KV. This budget is for host copies
// of private sliding-window/recurrent state and the exact prompt keys.
const CACHE_BYTES: usize = 512 << 20;
const MAX_ENTRIES: usize = 16;

struct Entry {
    tokens: Vec<u32>,
    images: Vec<PromptImage>,
    state: PrefixState,
}

impl Entry {
    fn bytes(&self) -> usize {
        self.state.bytes() + key_bytes(&self.tokens, &self.images)
    }
}

fn key_bytes(tokens: &[u32], images: &[PromptImage]) -> usize {
    std::mem::size_of_val(tokens)
        + std::mem::size_of_val(images)
        + images.iter().map(|im| im.bytes.len()).sum::<usize>()
}

fn common_prefix(tokens: &[u32], images: &[PromptImage], prompt: &Prompt) -> usize {
    let common = tokens
        .iter()
        .zip(&prompt.tokens)
        .take_while(|(a, b)| a == b)
        .count();
    let mut left = images.iter();
    let mut right = prompt.images.iter();
    loop {
        match (left.next(), right.next()) {
            (Some(a), Some(b)) => {
                let start = a.patches.start.min(b.patches.start);
                if start >= common || a != b {
                    return common.min(start);
                }
            }
            (Some(im), None) | (None, Some(im)) => return common.min(im.patches.start),
            (None, None) => return common,
        }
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
        prompt: &Prompt,
    ) -> Result<Plan> {
        // Leave a suffix to produce logits, even on a repeated identical prompt.
        let last = prompt.checkpoint(prompt.tokens.len().saturating_sub(1));
        let mut shared = 0;
        let mut matches = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            let common = common_prefix(&entry.tokens, &entry.images, prompt);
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
        let mut checkpoints: Vec<_> = [prompt.header_tokens, shared, last]
            .into_iter()
            .map(|n| prompt.checkpoint(n.min(last)))
            .filter(|&n| n > cached)
            .collect();
        checkpoints.sort_unstable();
        checkpoints.dedup();
        Ok(Plan {
            cached,
            checkpoints: checkpoints.into(),
        })
    }

    pub fn record(
        &mut self,
        model: &mut impl MultiSequenceModel,
        prompt: &Prompt,
        end: usize,
    ) -> Result<()> {
        let tokens = &prompt.tokens[..end];
        let count = prompt.images.partition_point(|im| im.patches.end <= end);
        let images = &prompt.images[..count];
        let Some(budget) = CACHE_BYTES.checked_sub(key_bytes(tokens, images)) else {
            return Ok(());
        };
        let Some(state) = model.snapshot_prefix(budget)? else {
            return Ok(());
        };
        if let Some(index) = self
            .entries
            .iter()
            .position(|e| e.tokens == tokens && e.images == images)
        {
            self.bytes -= self.entries.remove(index).unwrap().bytes();
        }
        let entry = Entry {
            tokens: tokens.to_vec(),
            images: images.to_vec(),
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_checkpoints_require_identical_attachments_and_never_split_an_encoder_pass() {
        let first = PromptImage {
            patches: 105..152,
            bytes: vec![1].into(),
        };
        let second = PromptImage {
            patches: 234..320,
            bytes: vec![2].into(),
        };
        let mut prompt = Prompt::new(vec![1; 500], 0);
        prompt.images = vec![first.clone(), second.clone()];
        let tokens = &prompt.tokens;
        assert_eq!(
            common_prefix(tokens, &[first.clone(), second.clone()], &prompt),
            500
        );
        let changed = PromptImage {
            bytes: vec![3].into(),
            ..second
        };
        assert_eq!(
            common_prefix(tokens, &[first.clone(), changed], &prompt),
            234
        );
        assert_eq!(common_prefix(tokens, &[first], &prompt), 234);
        assert_eq!(common_prefix(&tokens[..100], &[], &prompt), 100);
        assert_eq!(prompt.checkpoint(300), 0);
        assert_eq!(prompt.checkpoint(390), 384);
    }
}
