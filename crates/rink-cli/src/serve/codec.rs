use super::prompt::Prompt;
use super::protocol::{ApiFunction, Message, Settings, history};
use crate::models::Kind;
use anyhow::{Result, ensure};
use rink_bonsai::chat as bonsai;
use rink_inkling::chat as inkling;
use std::path::Path;
use tokenizers::{
    DecodeStream, Tokenizer, decoders::DecoderWrapper, models::ModelWrapper,
    normalizers::NormalizerWrapper, pre_tokenizers::PreTokenizerWrapper,
    processors::PostProcessorWrapper,
};

pub(super) enum Codec {
    Inkling(inkling::Codec),
    Bonsai(bonsai::Codec),
}

impl Codec {
    pub fn load(path: &Path) -> Result<Self> {
        match Kind::detect(path)? {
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
            Kind::Bonsai => Ok(Self::Bonsai(crate::bonsai::codec(path)?)),
        }
    }

    pub fn prompt(
        &self,
        messages: &[Message],
        settings: &Settings,
        context: usize,
    ) -> Result<Prompt> {
        let image_budget = if matches!(self, Self::Inkling(_)) {
            context
        } else {
            0
        };
        let (turns, attachments) = history(messages, image_budget)?;
        let (tokens, header) = match self {
            Self::Inkling(c) => c.chat_prompt_with_header(&turns, settings.effort, &settings.tools),
            Self::Bonsai(c) => c.chat_prompt_with_header(&turns, settings.effort, &settings.tools),
        }?;
        let mut prompt = Prompt::new(tokens, header);
        if let Self::Inkling(c) = self {
            prompt.attach(attachments, c.image_token())?;
        }
        Ok(prompt)
    }

    pub fn is_stop(&self, token: u32) -> bool {
        match self {
            Self::Inkling(c) => token == c.eos(),
            Self::Bonsai(c) => c.eos().contains(&token),
        }
    }

    pub fn decoder(&self, settings: &Settings) -> ReplyDecoder<'_> {
        let (tokenizer, parser) = match self {
            Self::Inkling(c) => (c.tokenizer(), Parser::Inkling(c.parser())),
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
    Inkling(inkling::ResponseParser),
    Bonsai(bonsai::ResponseParser),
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
    pub fn push(&mut self, token: u32) -> Result<Option<String>> {
        let visible = match &mut self.parser {
            Parser::Inkling(p) => match p.push(token, self.tokenizer)? {
                inkling::Event::Token(inkling::Channel::Text, _) => true,
                inkling::Event::Token(_, _) => false,
                inkling::Event::Boundary(_) => {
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
            self.text.step(token).map_err(anyhow::Error::msg)
        } else {
            Ok(None)
        }
    }

    pub fn finish(&mut self, settings: &Settings) -> Result<Vec<ApiFunction>> {
        let calls = match &mut self.parser {
            Parser::Inkling(p) => p.finish()?,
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
