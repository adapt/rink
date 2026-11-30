//! Model-independent tool calls. Each model owns its wire format and parser.
use anyhow::{Result, bail};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextRole {
    #[serde(alias = "developer")]
    System,
    User,
    Assistant,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextMessage {
    pub role: TextRole,
    #[serde(deserialize_with = "text_content")]
    pub content: String,
}

fn text_content<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    use serde::Deserialize;
    #[derive(Deserialize)]
    #[serde(tag = "type", rename_all = "lowercase")]
    enum Part {
        Text { text: String },
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Content {
        String(String),
        Parts(Vec<Part>),
    }
    Ok(match Content::deserialize(deserializer)? {
        Content::String(text) => text,
        Content::Parts(parts) => parts.into_iter().map(|Part::Text { text }| text).collect(),
    })
}

#[derive(Debug)]
pub struct Invocation {
    pub name: String,
    /// Invalid payloads become tool errors and must never reach an executor.
    pub arguments: std::result::Result<Value, String>,
}

/// Encode result bodies and any framing shared by a complete tool round.
/// All framing is reserved before execution, including the assistant prefix.
pub trait ToolCodec {
    fn tool_result(&self, name: &str, content: &str) -> Result<Vec<u32>>;
    fn tool_image(&self, _name: &str, _image_tokens: usize) -> Result<Vec<u32>> {
        bail!("this model does not support image tool results")
    }
    fn tool_round_start(&self) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }
    fn tool_round_end(&self) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }
}
