//! A physical page ID addresses the same token rows in every full-attention layer.
//! Sliding-window and recurrent state remain private to each sequence.
use crate::{Accelerator, Buffer, InsufficientMemory, KvCachePrecision, Result, ensure};

use std::sync::{Arc, Weak};

/// Part of the Metal kernel ABI. One Inkling attention partition covers one page.
pub const PAGE_TOKENS: usize = 128;

pub struct Layout {
    // Elements per K or V row, in execution order. Zero denotes private state.
    widths: Vec<usize>,
    precision: KvCachePrecision,
}

impl Layout {
    pub fn new(widths: Vec<usize>, precision: KvCachePrecision) -> Self {
        Self { widths, precision }
    }

    pub fn bytes_per_token(&self) -> usize {
        2 * self.widths.iter().sum::<usize>() * self.precision.bytes()
    }

    pub fn max_tokens(&self, max_buffer_bytes: usize) -> usize {
        let widest = self.widths.iter().copied().max().unwrap_or(0);
        // The shaders index elements with u32. Metal limits each buffer in bytes.
        (max_buffer_bytes / self.precision.bytes())
            .min(u32::MAX as usize)
            .checked_div(widest)
            .unwrap_or(usize::MAX)
    }
}

#[derive(Debug)]
pub struct PagesBusy;
impl std::fmt::Display for PagesBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KV pages are in use by another sequence")
    }
}
impl std::error::Error for PagesBusy {}

struct Table<B> {
    // A private table is needed only when a grant differs from the shared map.
    gpu: Option<B>,
    pages: Vec<u32>,
    limit: usize,
}

struct Layer<B> {
    bytes: usize,
    buffers: Option<(B, B)>,
}

/// Only full pages can be shared. A marker identifies one incarnation of a
/// physical page, including after its former slot has been released.
pub struct PrefixState {
    pages: Vec<(u32, Arc<()>)>,
    private: Vec<Vec<u8>>,
    peers: Vec<PrefixState>,
    host_state: Vec<u8>,
}

impl PrefixState {
    /// Attach model-owned CPU state and the other ranks’ page identities.
    pub fn with_peers(mut self, peers: Vec<Self>, host_state: Vec<u8>) -> Result<Self> {
        ensure!(
            peers
                .iter()
                .all(|p| p.tokens() == self.tokens() && p.peers.is_empty()),
            "inconsistent distributed prefix length"
        );
        self.peers = peers;
        self.host_state = host_state;
        Ok(self)
    }
    pub fn host_state(&self) -> &[u8] {
        &self.host_state
    }
    pub fn ranks(&self) -> impl Iterator<Item = &Self> {
        std::iter::once(self).chain(&self.peers)
    }
    pub fn tokens(&self) -> usize {
        self.pages.len() * PAGE_TOKENS
    }
    pub fn bytes(&self) -> usize {
        self.host_state.len()
            + self.peers.iter().map(Self::bytes).sum::<usize>()
            + self.private.iter().map(Vec::len).sum::<usize>()
            + self.pages.len() * std::mem::size_of::<(u32, Arc<()>)>()
    }
}

pub struct PagePool<B> {
    layers: Vec<Layer<B>>,
    identity: B,
    free: Vec<u32>,
    total: usize,
    owners: Vec<usize>,
    markers: Vec<Weak<()>>,
    tables: Vec<Option<Table<B>>>,
}

impl<B: Buffer> PagePool<B> {
    pub fn new<A: Accelerator<Buffer = B>>(
        device: &mut A,
        layout: &Layout,
        pages: usize,
    ) -> Result<Self> {
        ensure!(
            pages > 0 && pages <= u32::MAX as usize / PAGE_TOKENS,
            "invalid KV page count"
        );
        let tokens = pages * PAGE_TOKENS;
        ensure!(
            tokens <= layout.max_tokens(usize::MAX),
            "KV slab exceeds shader address range"
        );
        let layers = layout
            .widths
            .iter()
            .map(|row| Layer {
                bytes: tokens * row * layout.precision.bytes(),
                buffers: None,
            })
            .collect();
        Ok(Self {
            layers,
            identity: device.upload(
                &(0..pages as u32)
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?,
            free: (0..pages as u32).rev().collect(),
            total: pages,
            owners: vec![0; pages],
            markers: (0..pages).map(|_| Weak::new()).collect(),
            tables: Vec::new(),
        })
    }
    /// # Safety
    /// Both slabs contain uninitialized and other sequences' rows. Callers must
    /// write only owned pages and read only rows initialized by that sequence.
    pub unsafe fn layer<A: Accelerator<Buffer = B>>(
        &mut self,
        device: &mut A,
        index: usize,
    ) -> Result<(B, B)> {
        let layer = &mut self.layers[index];
        ensure!(layer.bytes > 0, "local layer has no full-attention slab");
        if layer.buffers.is_none() {
            // SAFETY: callers may only read previously written logical rows.
            layer.buffers = unsafe {
                Some((
                    device.allocate_uninitialized(layer.bytes)?,
                    device.allocate_uninitialized(layer.bytes)?,
                ))
            };
        }
        Ok(layer.buffers.as_ref().unwrap().clone())
    }
    pub fn table(&self, slot: usize) -> &B {
        self.tables[slot]
            .as_ref()
            .expect("resident slot")
            .gpu
            .as_ref()
            .unwrap_or(&self.identity)
    }
    pub fn allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| l.buffers.is_some())
            .map(|l| 2 * l.bytes)
            .sum()
    }
    pub fn capacity(&self) -> usize {
        self.total * PAGE_TOKENS
    }

    pub fn open(&mut self, slot: usize, tokens: usize) -> Result<()> {
        let limit = tokens.div_ceil(PAGE_TOKENS);
        ensure!(
            limit > 0 && limit <= self.total,
            InsufficientMemory(format!(
                "request needs up to {tokens} tokens, the KV pool holds {}",
                self.capacity()
            ))
        );
        if self.tables.len() <= slot {
            self.tables.resize_with(slot + 1, || None);
        }
        ensure!(self.tables[slot].is_none(), "KV slot is occupied");
        self.tables[slot] = Some(Table {
            gpu: None,
            pages: Vec::new(),
            limit,
        });
        Ok(())
    }

    /// Called before any model state is changed. An unsuccessful grant can be
    /// retried as-is. Test for a completion order so growing chats cannot deadlock.
    pub fn grow<A: Accelerator<Buffer = B>>(
        &mut self,
        device: &mut A,
        slot: usize,
        tokens: usize,
    ) -> Result<()> {
        let required = tokens.div_ceil(PAGE_TOKENS);
        let table = self.tables[slot].as_ref().expect("resident slot");
        ensure!(
            required <= table.limit,
            "KV page request exceeds the sequence limit"
        );
        let count = required.saturating_sub(table.pages.len());
        if count == 0 {
            return Ok(());
        }
        ensure!(count <= self.free.len(), PagesBusy);
        ensure!(self.can_finish(slot, &[], count), PagesBusy);
        // Unclaimed cache pages cost no capacity. Overwrite them only after
        // using the other free pages; stale snapshots then fail by identity.
        let tail = self.free.len() - count;
        if self.free[tail..]
            .iter()
            .any(|&p| self.markers[p as usize].strong_count() != 0)
        {
            self.free
                .sort_by_key(|&p| self.markers[p as usize].strong_count() == 0);
        }
        let table = self.tables[slot].as_mut().unwrap();
        let new_ids = self.free[self.free.len() - count..].iter().rev().copied();
        if let Some(gpu) = &table.gpu {
            let bytes: Vec<_> = new_ids.clone().flat_map(u32::to_le_bytes).collect();
            device.write(gpu, table.pages.len() * 4, &bytes)?;
        } else if !new_ids
            .clone()
            .eq(table.pages.len() as u32..required as u32)
        {
            let gpu = device.allocate(table.limit * 4)?;
            let bytes: Vec<_> = table
                .pages
                .iter()
                .copied()
                .chain(new_ids.clone())
                .flat_map(u32::to_le_bytes)
                .collect();
            device.write(&gpu, 0, &bytes)?;
            table.gpu = Some(gpu);
        }
        for page in new_ids {
            self.owners[page as usize] = 1;
            self.markers[page as usize] = Weak::new();
            table.pages.push(page);
        }
        self.free.truncate(self.free.len() - count);
        Ok(())
    }
    // Simulate finishing in increasing order of remaining claim. A shared
    // page returns to the allocator only after the last reader finishes.
    fn can_finish(&self, slot: usize, attach: &[u32], fresh: usize) -> bool {
        if self.tables.iter().flatten().count() <= 1 {
            return true;
        }
        let mut available = self.free.len() - fresh;
        let mut refs = self.owners.clone();
        for &page in attach {
            let count = &mut refs[page as usize];
            if *count == 0 {
                available -= 1;
            }
            *count += 1;
        }
        let mut claims: Vec<_> = self
            .tables
            .iter()
            .enumerate()
            .filter_map(|(id, table)| {
                let table = table.as_ref()?;
                let extra = if id == slot { attach.len() + fresh } else { 0 };
                Some((table.limit - table.pages.len() - extra, id))
            })
            .collect();
        claims.sort_unstable();
        for (remaining, id) in claims {
            if remaining > available {
                return false;
            }
            let table = self.tables[id].as_ref().unwrap();
            let extra = if id == slot { attach } else { &[] };
            for &page in table.pages.iter().chain(extra) {
                refs[page as usize] -= 1;
                available += usize::from(refs[page as usize] == 0);
            }
            if id == slot {
                available += fresh;
            }
        }
        true
    }

    /// Snapshot the initialized, model-private state at an immutable page boundary.
    /// # Safety
    /// Every range in `buffers` and the first `position` KV rows of this slot
    /// must be initialized, and the next model write must append at `position`.
    pub unsafe fn snapshot<A: Accelerator<Buffer = B>>(
        &mut self,
        device: &mut A,
        slot: usize,
        position: usize,
        buffers: &[(B, usize)],
        budget: usize,
    ) -> Result<Option<PrefixState>> {
        ensure!(
            position > 0 && position % PAGE_TOKENS == 0,
            "snapshot must end on a page boundary"
        );
        let pages = &self.tables[slot].as_ref().expect("resident slot").pages;
        ensure!(
            pages.len() == position / PAGE_TOKENS,
            "snapshot position differs from page table"
        );
        let bytes = buffers.iter().map(|(_, bytes)| bytes).sum::<usize>()
            + pages.len() * std::mem::size_of::<(u32, Arc<()>)>();
        if bytes > budget {
            return Ok(None);
        }
        let private = buffers
            .iter()
            .map(|(b, bytes)| device.read_prefix(b, *bytes))
            .collect::<Result<_>>()?;
        let pages = pages
            .iter()
            .map(|&id| {
                let weak = &mut self.markers[id as usize];
                let marker = weak.upgrade().unwrap_or_else(|| {
                    let m = Arc::new(());
                    *weak = Arc::downgrade(&m);
                    m
                });
                (id, marker)
            })
            .collect();
        Ok(Some(PrefixState {
            pages,
            private,
            peers: Vec::new(),
            host_state: Vec::new(),
        }))
    }

    pub fn restore<A: Accelerator<Buffer = B>>(
        &mut self,
        device: &mut A,
        slot: usize,
        state: &PrefixState,
        buffers: &[(B, usize)],
    ) -> Result<bool> {
        let table = self.tables[slot].as_ref().expect("resident slot");
        ensure!(table.pages.is_empty(), "restore requires a fresh sequence");
        if state.pages.len() > table.limit
            || state.pages.iter().any(|(page, marker)| {
                self.markers
                    .get(*page as usize)
                    .is_none_or(|weak| weak.as_ptr() != Arc::as_ptr(marker))
            })
        {
            return Ok(false);
        }
        ensure!(
            buffers.len() == state.private.len()
                && buffers
                    .iter()
                    .zip(&state.private)
                    .all(|((b, n), data)| *n == data.len() && *n <= b.byte_len()),
            "incompatible private prefix state"
        );
        let pages: Vec<_> = state.pages.iter().map(|(id, _)| *id).collect();
        if !self.can_finish(slot, &pages, 0) {
            return Ok(false);
        }
        let gpu = if pages.iter().copied().eq(0..pages.len() as u32) {
            None
        } else {
            let gpu = device.allocate(table.limit * 4)?;
            let bytes: Vec<_> = pages.iter().flat_map(|p| p.to_le_bytes()).collect();
            device.write(&gpu, 0, &bytes)?;
            Some(gpu)
        };
        for ((buffer, _), data) in buffers.iter().zip(&state.private) {
            device.write(buffer, 0, data)?;
        }
        for &page in &pages {
            self.owners[page as usize] += 1;
        }
        self.free.retain(|p| self.owners[*p as usize] == 0);
        let table = self.tables[slot].as_mut().unwrap();
        table.pages = pages;
        table.gpu = gpu;
        Ok(true)
    }

    pub fn reset(&mut self, slot: usize) {
        if let Some(table) = self.tables.get_mut(slot).and_then(Option::as_mut) {
            table.gpu = None;
            if table.pages.is_empty() {
                return;
            }
            for page in table.pages.drain(..).rev() {
                let refs = &mut self.owners[page as usize];
                *refs -= 1;
                if *refs == 0 {
                    self.free.push(page);
                }
            }
            if self.free.len() == self.total && self.tables.len() > 1 {
                // The next owner can reuse the shared identity table.
                self.free.clear();
                self.free.extend((0..self.total as u32).rev());
            }
        }
    }
    pub fn release(&mut self, slot: usize) {
        self.reset(slot);
        if let Some(table) = self.tables.get_mut(slot) {
            *table = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_size_obeys_both_the_buffer_and_element_index_limits() {
        for precision in [KvCachePrecision::F16, KvCachePrecision::F32] {
            let layout = Layout::new(vec![0, 1024, 512], precision);
            assert_eq!(layout.bytes_per_token(), 2 * 1536 * precision.bytes());
            assert_eq!(layout.max_tokens(1024 * precision.bytes() * 256), 256);
            #[cfg(target_pointer_width = "64")]
            assert_eq!(layout.max_tokens(usize::MAX), u32::MAX as usize / 1024);
        }
    }
}
