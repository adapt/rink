use super::prompt::Prompt;
use super::protocol::{ApiFunction, Message, Settings, history};
use super::scheduler::Output;
use crate::models::Kind;
use anyhow::{Result, ensure};
use rink_bonsai::chat as bonsai;
use rink_ergo::chat as ergo;
use rink_inkling::chat as inkling;
use std::path::Path;
use tokenizers::{
    DecodeStream, Tokenizer, decoders::DecoderWrapper, models::ModelWrapper,
    normalizers::NormalizerWrapper, pre_tokenizers::PreTokenizerWrapper,
    processors::PostProcessorWrapper,
};

pub(super) enum Codec {
    Qwen4(rink_qwen4::chat::Codec),
    Inkling(inkling::Codec),
    Bonsai(bonsai::Codec),
    Ergo(ergo::Codec),
}

impl Codec {
    pub fn load(path: &Path) -> Result<Self> {
        match Kind::detect(path)? {
            Kind::Qwen4 => Ok(Self::Qwen4(rink_qwen4::chat::Codec::load(path)?)),
            Kind::Inkling => {
                let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
                    .map_err(anyhow::Error::msg)?;
                let codec = inkling::Codec::new(tokenizer)?;
                let config = rink_inkling::Config::load(path.join("config.json"))?;
                ensure!(
                    codec.eos() == config.eos_token_id,
                    "tokenizer EOS does not match checkpoint"
                );
                Ok(Self::Inkling(codec))
            }
            Kind::Ergo => Ok(Self::Ergo(crate::ergo::codec(path)?)),
            Kind::Bonsai => Ok(Self::Bonsai(crate::bonsai::codec(path)?)),
        }
    }

    pub fn prompt(
        &self,
        messages: &[Message],
        settings: &Settings,
        context: usize,
    ) -> Result<Prompt> {
        let (kind, image_budget) = match self {
            Self::Inkling(_) => (Kind::Inkling, context),
            Self::Qwen4(_) => (Kind::Qwen4, context),
            Self::Ergo(_) => (Kind::Ergo, 0),
            Self::Bonsai(_) => (Kind::Bonsai, 0),
        };
        let (turns, attachments) = history(messages, image_budget, kind)?;
        let (tokens, header) = match self {
            Self::Qwen4(c) => {
                ensure!(
                    settings.tools.is_empty(),
                    "Qwen4 tool calling is unavailable"
                );
                c.history(
                    &turns,
                    settings.effort,
                    messages.iter().filter_map(|m| {
                        if let Message::User { content } = m {
                            Some(content.len())
                        } else {
                            None
                        }
                    }),
                    messages.iter().filter_map(Message::assistant_reasoning),
                )
            }
            Self::Inkling(c) => c.chat_prompt_with_header(&turns, settings.effort, &settings.tools),
            Self::Ergo(c) => c.prompt_with_reasoning(
                &turns,
                &settings.tools,
                messages.iter().filter_map(Message::assistant_reasoning),
            ),
            Self::Bonsai(c) => c.chat_prompt_with_header(&turns, settings.effort, &settings.tools),
        }?;
        let mut prompt = Prompt::new(tokens, header);
        if let Self::Inkling(c) = self {
            prompt.attach(attachments, c.image_token())?;
        } else if let Self::Qwen4(_) = self {
            prompt.attach(attachments, rink_qwen4::image::PATCH_TOKEN)?;
        }
        Ok(prompt)
    }

    pub fn is_stop(&self, token: u32) -> bool {
        match self {
            Self::Qwen4(_) => [rink_qwen4::EOS, rink_qwen4::END_MESSAGE].contains(&token),
            Self::Inkling(c) => token == c.eos(),
            Self::Ergo(c) => c.is_stop(token),
            Self::Bonsai(c) => c.eos().contains(&token),
        }
    }

    pub fn decoder(&self, settings: &Settings) -> ReplyDecoder<'_> {
        let (tokenizer, parser) = match self {
            Self::Qwen4(c) => (
                c.tokenizer(),
                Parser::Qwen4 {
                    thinking: settings.effort > 0.,
                },
            ),
            Self::Inkling(c) => (c.tokenizer(), Parser::Inkling(c.parser())),
            Self::Ergo(c) => (c.tokenizer(), Parser::Ergo(c.parser())),
            Self::Bonsai(c) => (
                c.tokenizer(),
                Parser::Bonsai(c.parser(settings.effort, &settings.tools)),
            ),
        };
        ReplyDecoder {
            tokenizer,
            parser,
            text: tokenizer.decode_stream(true),
        }
    }
}

enum Parser {
    Qwen4 { thinking: bool },
    Inkling(inkling::ResponseParser),
    Bonsai(bonsai::ResponseParser),
    Ergo(ergo::Parser),
}

pub(super) struct ReplyDecoder<'a> {
    tokenizer: &'a Tokenizer,
    parser: Parser,
    text: DecodeStream<
        'a,
        ModelWrapper,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >,
}

impl ReplyDecoder<'_> {
    pub fn push(&mut self, token: u32) -> Result<Option<Output>> {
        let visible = match &mut self.parser {
            Parser::Qwen4 { thinking } => {
                if token == rink_qwen4::chat::END_THINK || token == rink_qwen4::chat::THINK {
                    *thinking = token == rink_qwen4::chat::THINK;
                    self.text = self.tokenizer.decode_stream(true);
                    false
                } else if *thinking {
                    return Ok(self
                        .text
                        .step(token)
                        .map_err(anyhow::Error::msg)?
                        .map(Output::Reasoning));
                } else {
                    true
                }
            }
            Parser::Inkling(p) => match p.push(token, self.tokenizer)? {
                inkling::Event::Token(inkling::Channel::Text, _) => true,
                inkling::Event::Token(_, _) => false,
                inkling::Event::Boundary(_) => {
                    self.text = self.tokenizer.decode_stream(true);
                    false
                }
            },
            Parser::Ergo(p) => match p.push(token, self.tokenizer)? {
                ergo::Event::Visible => true,
                ergo::Event::Hidden if p.thinking() => {
                    return self
                        .text
                        .step(token)
                        .map(|s| s.map(Output::Reasoning))
                        .map_err(anyhow::Error::msg);
                }
                ergo::Event::Hidden => false,
                ergo::Event::Boundary => {
                    self.text = self.tokenizer.decode_stream(true);
                    false
                }
            },
            Parser::Bonsai(p) => match p.push(token, self.tokenizer)? {
                bonsai::Event::Token(bonsai::Channel::Text, _) => true,
                bonsai::Event::Token(_, _) => false,
                bonsai::Event::Boundary(_) => {
                    self.text = self.tokenizer.decode_stream(true);
                    false
                }
            },
        };
        if visible {
            self.text
                .step(token)
                .map(|s| s.map(Output::Text))
                .map_err(anyhow::Error::msg)
        } else {
            Ok(None)
        }
    }

    pub fn finish(&mut self, settings: &Settings) -> Result<Vec<ApiFunction>> {
        let calls = match &mut self.parser {
            Parser::Qwen4 { .. } => Vec::new(),
            Parser::Inkling(p) => p.finish()?,
            Parser::Ergo(p) => p.finish()?,
            Parser::Bonsai(p) => p.finish(self.tokenizer)?,
        };
        calls
            .into_iter()
            .map(|call| {
                ensure!(
                    settings
                        .tools
                        .iter()
                        .any(|t| t["name"].as_str() == Some(&call.name)),
                    "model emitted an unrequested tool call"
                );
                let arguments = call.arguments.map_err(anyhow::Error::msg)?;
                Ok(ApiFunction {
                    name: call.name,
                    arguments: arguments.to_string(),
                })
            })
            .collect()
    }
}
