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

pub fn text_content<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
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

/// A complete assistant tool round has one result per call. The API resolves
/// client call IDs to names before either model renders its native history.
pub enum ChatTurn<'a> {
    System(&'a str),
    User(&'a str),
    /// One user image in content order, expanded to this many vision tokens.
    UserImage(usize),
    Assistant {
        text: &'a str,
        calls: Vec<FunctionCall>,
    },
    ToolResults(Vec<(&'a str, &'a str)>),
}

impl<'a> From<&'a TextMessage> for ChatTurn<'a> {
    fn from(message: &'a TextMessage) -> Self {
        match message.role {
            TextRole::System => Self::System(&message.content),
            TextRole::User => Self::User(&message.content),
            TextRole::Assistant => Self::Assistant {
                text: &message.content,
                calls: Vec::new(),
            },
        }
    }
}

#[derive(Debug)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: serde_json::Map<String, Value>,
}

pub fn valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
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
