use super::prompt::Attachment;
use anyhow::{Context, Result, ensure};
use rink_core::chat::{ChatTurn, FunctionCall, text_content, valid_tool_name};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum FunctionType {
    Function,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Tool {
    #[serde(rename = "type")]
    _kind: FunctionType,
    function: Definition,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Definition {
    name: String,
    description: Option<String>,
    parameters: Option<Map<String, Value>>,
    strict: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum ToolChoice {
    #[default]
    Auto,
    None,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum ReasoningEffort {
    #[default]
    #[serde(alias = "off")]
    None,
    Low,
    Medium,
    High,
    Xhigh,
}

#[derive(Default)]
pub(super) struct Settings {
    pub tools: Vec<Value>,
    pub effort: f32,
}

impl Settings {
    pub fn new(tools: Vec<Tool>, choice: ToolChoice, effort: ReasoningEffort) -> Result<Self> {
        let mut names = HashSet::new();
        let mut schemas = Vec::new();
        for tool in tools {
            let f = tool.function;
            ensure!(valid_tool_name(&f.name), "invalid function name");
            ensure!(names.insert(f.name.clone()), "duplicate function name");
            ensure!(
                f.strict != Some(true),
                "strict function schemas are unsupported"
            );
            if matches!(choice, ToolChoice::Auto) {
                let mut schema = json!({"type":"function","name":f.name});
                schema["parameters"] = f
                    .parameters
                    .map(Value::Object)
                    .unwrap_or_else(|| json!({"type":"object","properties":{}}));
                if let Some(description) = f.description {
                    schema["description"] = Value::String(description);
                }
                schemas.push(schema);
            }
        }
        let effort = match effort {
            ReasoningEffort::None => 0.0,
            ReasoningEffort::Low => 0.25,
            ReasoningEffort::Medium => 0.5,
            ReasoningEffort::High => 0.9,
            ReasoningEffort::Xhigh => 0.99,
        };
        Ok(Self {
            tools: schemas,
            effort,
        })
    }
}

#[derive(Deserialize)]
pub(super) struct Text(#[serde(deserialize_with = "text_content")] String);

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum UserPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Deserialize)]
pub(super) struct ImageUrl {
    url: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum UserContent {
    Text(String),
    Parts(Vec<UserPart>),
}

fn user_content<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<UserPart>, D::Error> {
    let parts = match UserContent::deserialize(d)? {
        UserContent::Text(text) => return Ok(vec![UserPart::Text { text }]),
        UserContent::Parts(parts) => parts,
    };
    let mut result = Vec::new();
    for part in parts {
        match (result.last_mut(), part) {
            (Some(UserPart::Text { text }), UserPart::Text { text: next }) => text.push_str(&next),
            (_, part) => result.push(part),
        }
    }
    if result.is_empty() {
        result.push(UserPart::Text {
            text: String::new(),
        });
    }
    Ok(result)
}

#[derive(Deserialize)]
#[serde(tag = "role", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Message {
    #[serde(alias = "developer")]
    System {
        content: Text,
    },
    User {
        #[serde(deserialize_with = "user_content")]
        content: Vec<UserPart>,
    },
    Assistant {
        content: Option<Text>,
        #[serde(default)]
        reasoning_content: Option<Text>,
        #[serde(default)]
        tool_calls: Vec<HistoricalCall>,
    },
    Tool {
        tool_call_id: String,
        content: Text,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HistoricalCall {
    id: String,
    #[serde(rename = "type")]
    _kind: FunctionType,
    function: ApiFunction,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ApiFunction {
    pub name: String,
    pub arguments: String,
}

impl Message {
    pub(super) fn assistant_reasoning(&self) -> Option<&str> {
        if let Self::Assistant {
            reasoning_content, ..
        } = self
        {
            Some(reasoning_content.as_ref().map_or("", |t| t.0.as_str()))
        } else {
            None
        }
    }
}
pub(super) fn history(
    messages: &[Message],
    image_budget: usize,
    model: crate::models::Kind,
) -> Result<(Vec<ChatTurn<'_>>, Vec<Attachment>)> {
    let order_results = matches!(
        model,
        crate::models::Kind::Ergo | crate::models::Kind::Qwen4
    );
    let mut attachments = Vec::new();
    let mut remaining = image_budget;
    let mut turns = Vec::with_capacity(messages.len());
    let mut pending = HashMap::new();
    let mut result_order = Vec::new();
    for message in messages {
        if let Message::Tool {
            tool_call_id,
            content,
        } = message
        {
            let (order, name) = pending
                .remove(tool_call_id.as_str())
                .context("tool_call_id does not match an outstanding call")?;
            if let Some(ChatTurn::ToolResults(results)) = turns.last_mut() {
                let i = if order_results {
                    result_order.partition_point(|&x| x < order)
                } else {
                    results.len()
                };
                results.insert(i, (name, &content.0));
                result_order.insert(i, order);
            } else {
                result_order.clear();
                result_order.push(order);
                turns.push(ChatTurn::ToolResults(vec![(name, &content.0)]));
            }
            continue;
        }
        ensure!(
            pending.is_empty(),
            "missing result for a preceding tool call"
        );
        let turn = match message {
            Message::System { content } => ChatTurn::System(&content.0),
            Message::User { content } => {
                for part in content {
                    match part {
                        UserPart::Text { text } => turns.push(ChatTurn::User(text)),
                        UserPart::ImageUrl { image_url } => {
                            ensure!(
                                image_budget > 0,
                                "the selected model does not support image input"
                            );
                            let image = Attachment::from_url(&image_url.url, model)?;
                            remaining = remaining
                                .checked_sub(image.count)
                                .context("image tokens exceed the model context")?;
                            turns.push(ChatTurn::UserImage(image.count));
                            attachments.push(image);
                        }
                    }
                }
                continue;
            }
            Message::Assistant {
                content,
                tool_calls,
                ..
            } => {
                ensure!(
                    content.is_some() || !tool_calls.is_empty(),
                    "assistant message needs content or tool_calls"
                );
                let mut calls = Vec::with_capacity(tool_calls.len());
                for call in tool_calls {
                    let name = &call.function.name;
                    ensure!(valid_tool_name(name), "invalid function name in history");
                    ensure!(
                        !call.id.is_empty()
                            && pending
                                .insert(call.id.as_str(), (calls.len(), name.as_str()))
                                .is_none(),
                        "empty or duplicate tool call ID"
                    );
                    let arguments = serde_json::from_str(&call.function.arguments)
                        .context("function arguments must encode a JSON object")?;
                    calls.push(FunctionCall {
                        name: name.clone(),
                        arguments,
                    });
                }
                ChatTurn::Assistant {
                    text: content.as_ref().map_or("", |c| c.0.as_str()),
                    calls,
                }
            }
            Message::Tool { .. } => unreachable!(),
        };
        turns.push(turn);
    }
    ensure!(
        pending.is_empty(),
        "missing result for a preceding tool call"
    );
    ensure!(
        matches!(
            turns.last(),
            Some(ChatTurn::User(_) | ChatTurn::UserImage(_) | ChatTurn::ToolResults(_))
        ),
        "messages must end with a user message or tool results"
    );
    Ok((turns, attachments))
}
