//! A physical page ID addresses the same token rows in every full-attention layer.
//! Sliding-window and recurrent state remain private to each sequence.
use crate::{Accelerator, Buffer, InsufficientMemory, KvCachePrecision, Result, ensure};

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
    // Identity-mapped sequences can use the original contiguous kernels.
    gpu: Option<B>,
    pages: Vec<u32>,
    limit: usize,
}

struct Layer<B> {
    bytes: usize,
    buffers: Option<(B, B)>,
}

pub struct PagePool<B> {
    layers: Vec<Layer<B>>,
    free: Vec<u32>,
    total: usize,
    tables: Vec<Option<Table<B>>>,
}

impl<B: Buffer> PagePool<B> {
    pub fn new(layout: &Layout, pages: usize) -> Result<Self> {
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
            free: (0..pages as u32).rev().collect(),
            total: pages,
            tables: Vec::new(),
        })
    }
    /// Back a multi-chat pool before admission. A standalone model creates the
    /// same buffers in its ordinary per-layer allocation order.
    pub fn preallocate<A: Accelerator<Buffer = B>>(&mut self, device: &mut A) -> Result<()> {
        for layer in 0..self.layers.len() {
            // SAFETY: retain the allocations without reading any rows.
            unsafe {
                self.layer(device, layer)?;
            }
        }
        Ok(())
    }

    /// # Safety
    /// Both slabs contain uninitialized and other sequences' rows. Callers must
    /// write only owned pages and read only rows initialized by that sequence.
    pub unsafe fn layer<A: Accelerator<Buffer = B>>(
        &mut self,
        device: &mut A,
        index: usize,
    ) -> Result<Option<(B, B)>> {
        let layer = &mut self.layers[index];
        if layer.bytes != 0 && layer.buffers.is_none() {
            // SAFETY: callers may only read previously written logical rows.
            layer.buffers = unsafe {
                Some((
                    device.allocate_uninitialized(layer.bytes)?,
                    device.allocate_uninitialized(layer.bytes)?,
                ))
            };
        }
        Ok(layer.buffers.clone())
    }
    pub fn table(&self, slot: usize) -> Option<&B> {
        self.tables[slot]
            .as_ref()
            .expect("resident slot")
            .gpu
            .as_ref()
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
        if self.tables.len() > 1 {
            let mut available = self.free.len() - count;
            let mut claims: Vec<_> = self
                .tables
                .iter()
                .enumerate()
                .filter_map(|(id, t)| {
                    let t = t.as_ref()?;
                    let held = if id == slot { required } else { t.pages.len() };
                    Some((t.limit - held, held))
                })
                .collect();
            claims.sort_unstable();
            for (remaining, held) in claims {
                ensure!(remaining <= available, PagesBusy);
                available += held;
            }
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
        table.pages.extend(new_ids);
        self.free.truncate(self.free.len() - count);
        Ok(())
    }
    pub fn reset(&mut self, slot: usize) {
        if let Some(table) = self.tables.get_mut(slot).and_then(Option::as_mut) {
            table.gpu = None;
            if table.pages.is_empty() {
                return;
            }
            self.free.extend(table.pages.drain(..).rev());
            if self.free.len() == self.total && self.tables.len() > 1 {
                // Restore the identity fast path after the last fragmented chat.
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
