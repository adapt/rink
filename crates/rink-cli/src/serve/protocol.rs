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
    None,
    Low,
    Medium,
    High,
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
#[serde(tag = "role", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Message {
    #[serde(alias = "developer")]
    System {
        content: Text,
    },
    User {
        content: Text,
    },
    Assistant {
        content: Option<Text>,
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

pub(super) fn history(messages: &[Message]) -> Result<Vec<ChatTurn<'_>>> {
    let mut turns = Vec::with_capacity(messages.len());
    let mut pending = HashMap::new();
    for message in messages {
        if let Message::Tool {
            tool_call_id,
            content,
        } = message
        {
            let name = pending
                .remove(tool_call_id.as_str())
                .context("tool_call_id does not match an outstanding call")?;
            if let Some(ChatTurn::ToolResults(results)) = turns.last_mut() {
                results.push((name, &content.0));
            } else {
                turns.push(ChatTurn::ToolResults(vec![(name, &content.0)]));
            }
            continue;
        }
        ensure!(
            pending.is_empty(),
            "missing result for a preceding tool call"
        );
        turns.push(match message {
            Message::System { content } => ChatTurn::System(&content.0),
            Message::User { content } => ChatTurn::User(&content.0),
            Message::Assistant {
                content,
                tool_calls,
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
                            && pending.insert(call.id.as_str(), name.as_str()).is_none(),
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
        });
    }
    ensure!(
        pending.is_empty(),
        "missing result for a preceding tool call"
    );
    ensure!(
        matches!(
            turns.last(),
            Some(ChatTurn::User(_) | ChatTurn::ToolResults(_))
        ),
        "messages must end with a user message or tool results"
    );
    Ok(turns)
}
