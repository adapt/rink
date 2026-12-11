use anyhow::{Context, Result, ensure};
use rink_inkling::Image;
use std::{io::Cursor, ops::Range, sync::Arc};

/// Keep compressed attachments in the request queue and prefix cache. Only the
/// selected image needs a decoded pixel buffer during a miss.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct PromptImage {
    pub patches: Range<usize>,
    pub bytes: Arc<[u8]>,
}

pub(super) struct Prompt {
    pub tokens: Vec<u32>,
    pub header_tokens: usize,
    pub images: Vec<PromptImage>,
}

pub(super) struct Attachment {
    bytes: Arc<[u8]>,
    pub count: usize,
}

impl Attachment {
    pub fn from_url(url: &str, model: crate::models::Kind) -> Result<Self> {
        let (metadata, encoded) = url
            .split_once(',')
            .context("image_url must contain an inline base64 PNG or JPEG data URL")?;
        ensure!(
            metadata.eq_ignore_ascii_case("data:image/png;base64")
                || metadata.eq_ignore_ascii_case("data:image/jpeg;base64"),
            "image_url must contain an inline base64 PNG or JPEG data URL"
        );
        let bytes = base64::decode(encoded).context("invalid base64 in image_url")?;
        let count = if model == crate::models::Kind::Qwen4 {
            let (w, h) = Image::dimensions_from_reader(Cursor::new(&bytes))
                .context("invalid image_url attachment")?;
            let (w, h) = rink_qwen4::image::grid(w as usize, h as usize)?;
            w * h
        } else {
            Image::token_count_from_reader(Cursor::new(&bytes))
                .context("invalid image_url attachment")?
        };
        Ok(Self {
            bytes: bytes.into(),
            count,
        })
    }
}

impl Prompt {
    pub fn new(tokens: Vec<u32>, header_tokens: usize) -> Self {
        Self {
            tokens,
            header_tokens,
            images: Vec::new(),
        }
    }

    pub fn attach(&mut self, attachments: Vec<Attachment>, patch: u32) -> Result<()> {
        let mut offset = 0;
        for image in attachments {
            let start = offset
                + self.tokens[offset..]
                    .iter()
                    .position(|&t| t == patch)
                    .context("missing image placeholders in prompt")?;
            let end = start + image.count;
            ensure!(
                self.tokens
                    .get(start..end)
                    .is_some_and(|s| s.iter().all(|&t| t == patch)),
                "invalid image placeholder span"
            );
            self.images.push(PromptImage {
                patches: start..end,
                bytes: image.bytes,
            });
            offset = end;
        }
        Ok(())
    }

    /// End text chunks at the next image and give its entire span to the encoder.
    pub fn chunk(&self, start: usize, end: usize) -> (&[u32], Option<&PromptImage>) {
        let next = self.images.partition_point(|im| im.patches.end <= start);
        match self.images.get(next) {
            Some(image) if image.patches.start == start => {
                (&self.tokens[image.patches.clone()], Some(image))
            }
            Some(image) => (&self.tokens[start..end.min(image.patches.start)], None),
            None => (&self.tokens[start..end], None),
        }
    }

    /// A vision encoder consumes the complete placeholder span. Snapshot only
    /// page boundaries that the scheduler can actually visit.
    pub fn checkpoint(&self, end: usize) -> usize {
        use rink_core::paged_kv::PAGE_TOKENS;
        let mut page = end / PAGE_TOKENS * PAGE_TOKENS;
        for image in self.images.iter().rev() {
            if image.patches.start < page && page < image.patches.end {
                page = image.patches.start / PAGE_TOKENS * PAGE_TOKENS;
            }
        }
        page
    }
}
