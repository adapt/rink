use crate::{END_MESSAGE, EOS};
use anyhow::{Result, ensure};
use rink_core::chat::ChatTurn;
use std::path::Path;
use tokenizers::{AddedToken, Tokenizer};

pub const THINK: u32 = 248068;
pub const END_THINK: u32 = 248069;
const START: u32 = 248045;

pub fn tokenizer(path: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(path.join("tokenizer-compat/tokenizer.json")).map_err(anyhow::Error::msg)
}
pub struct Codec {
    tokenizer: Tokenizer,
}
impl Codec {
    pub fn load(path: &Path) -> Result<Self> {
        let mut t = tokenizer(path)?;
        for (s, id) in [
            ("<|im_start|>", START),
            ("<|im_end|>", END_MESSAGE),
            ("<|endoftext|>", EOS),
            ("<think>", THINK),
            ("</think>", END_THINK),
        ] {
            ensure!(
                t.token_to_id(s) == Some(id),
                "unexpected Qwen4 tokenizer ID for {s}"
            );
        }
        let special: Vec<_> = t
            .get_added_tokens_decoder()
            .values()
            .map(|v| AddedToken::from(v.content.clone(), true))
            .collect();
        t.add_special_tokens(&special);
        t.set_encode_special_tokens(true);
        t.with_padding(None);
        t.with_truncation(None).map_err(anyhow::Error::msg)?;
        Ok(Self { tokenizer: t })
    }
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    fn text(&self, ids: &mut Vec<u32>, s: &str) -> Result<()> {
        ids.extend(
            self.tokenizer
                .encode(s, false)
                .map_err(anyhow::Error::msg)?
                .get_ids(),
        );
        Ok(())
    }
    fn start(&self, ids: &mut Vec<u32>, role: &str) -> Result<()> {
        ids.push(START);
        self.text(ids, &format!("{role}\n"))
    }
    fn end(&self, ids: &mut Vec<u32>) -> Result<()> {
        ids.push(END_MESSAGE);
        self.text(ids, "\n")
    }
    fn message(&self, ids: &mut Vec<u32>, role: &str, txt: &str) -> Result<()> {
        self.start(ids, role)?;
        self.text(ids, txt)?;
        self.end(ids)
    }
    fn header(&self, ids: &mut Vec<u32>, effort: f32) -> Result<()> {
        let value = if effort == 0. {
            "off"
        } else if effort < 0.33 {
            "low"
        } else if effort < 0.95 {
            "high"
        } else {
            "xhigh"
        };
        self.message(
            ids,
            "system",
            &format!("Reasoning effort is set to {value}."),
        )
    }
    fn assistant(&self, ids: &mut Vec<u32>, effort: f32) -> Result<()> {
        self.start(ids, "assistant")?;
        ids.push(THINK);
        if effort == 0. {
            ids.push(END_THINK);
        }
        Ok(())
    }
    fn image(&self, ids: &mut Vec<u32>, count: usize) {
        ids.push(crate::image::VISION_START);
        ids.extend(std::iter::repeat_n(crate::image::PATCH_TOKEN, count));
        ids.push(crate::image::VISION_END);
    }
    pub fn turn(
        &self,
        text: &str,
        first: bool,
        effort: f32,
        image: Option<usize>,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if first {
            self.header(&mut ids, effort)?;
        } else {
            self.text(&mut ids, "\n")?;
        }
        self.start(&mut ids, "user")?;
        if let Some(count) = image {
            self.image(&mut ids, count);
        }
        self.text(&mut ids, text)?;
        self.end(&mut ids)?;
        self.assistant(&mut ids, effort)?;
        Ok(ids)
    }
    pub fn history<'a>(
        &self,
        turns: &[ChatTurn<'_>],
        effort: f32,
        mut user_parts: impl Iterator<Item = usize>,
        mut reasoning: impl Iterator<Item = &'a str>,
    ) -> Result<(Vec<u32>, usize)> {
        let mut ids = Vec::new();
        self.header(&mut ids, effort)?;
        let header = ids.len();
        let mut parts_left = 0;
        for turn in turns {
            ensure!(
                parts_left == 0 || matches!(turn, ChatTurn::User(_) | ChatTurn::UserImage(_)),
                "incomplete Qwen4 user message"
            );
            match turn {
                ChatTurn::System(s) => self.message(&mut ids, "system", s)?,
                ChatTurn::User(_) | ChatTurn::UserImage(_) => {
                    if parts_left == 0 {
                        self.start(&mut ids, "user")?;
                        parts_left = user_parts
                            .next()
                            .filter(|&n| n > 0)
                            .ok_or_else(|| anyhow::anyhow!("missing user parts"))?;
                    }
                    match turn {
                        ChatTurn::User(s) => self.text(&mut ids, s)?,
                        ChatTurn::UserImage(n) => self.image(&mut ids, *n),
                        _ => unreachable!(),
                    }
                    parts_left -= 1;
                    if parts_left == 0 {
                        self.end(&mut ids)?;
                    }
                }
                ChatTurn::Assistant { text, calls } if calls.is_empty() => {
                    self.start(&mut ids, "assistant")?;
                    ids.push(THINK);
                    self.text(&mut ids, reasoning.next().unwrap_or("").trim())?;
                    ids.push(END_THINK);
                    self.text(&mut ids, text.trim())?;
                    self.end(&mut ids)?;
                }
                _ => anyhow::bail!("Qwen4 tool calling is unavailable"),
            }
        }
        ensure!(
            parts_left == 0 && user_parts.next().is_none(),
            "incomplete Qwen4 user message"
        );
        self.assistant(&mut ids, effort)?;
        Ok((ids, header))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the official Qwen4 tokenizer"]
    fn matches_published_chat_encoding_with_literal_think_tag() -> Result<()> {
        let path = std::env::var_os("QWEN4_CHECKPOINT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../checkpoints/Qwen4-35B-A3B-original")
            });
        let codec = Codec::load(&path)?;
        let ids = codec.turn(
            "Write a Python function to merge two sorted linked lists. <think>",
            true,
            0.5,
            None,
        )?;
        assert_eq!(
            ids,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045,
                846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361,
                26003, 29, 248046, 198, 248045, 74455, 198, 248068
            ]
        );
        let turns = [
            ChatTurn::UserImage(6),
            ChatTurn::User("Describe the picture."),
        ];
        let (history, _) = codec.history(&turns, 0., [2].into_iter(), std::iter::empty())?;
        assert_eq!(
            history,
            codec.turn("Describe the picture.", true, 0., Some(6))?
        );
        Ok(())
    }
}
