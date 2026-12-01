use anyhow::{Context, Result, ensure};
use rink_core::chat::{ChatTurn, Invocation, valid_tool_name};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

const DEFAULT_SYSTEM: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

pub struct Codec {
    tokenizer: Tokenizer,
    control: [u32; 6],
    eos: u32,
}

#[derive(Serialize, Deserialize)]
struct Call<T> {
    name: String,
    arguments: T,
}

#[derive(Serialize)]
struct ToolDefinition<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: FunctionSchema<'a>,
}
#[derive(Serialize)]
struct FunctionSchema<'a> {
    name: &'a Value,
    description: &'a str,
    parameters: serde_json::Map<String, Value>,
}

impl Codec {
    pub fn new(mut tokenizer: Tokenizer) -> Result<Self> {
        let specials = tokenizer.get_added_tokens_decoder();
        let control_id = |name: &str| {
            tokenizer
                .token_to_id(name)
                .filter(|id| specials.get(id).is_some_and(|t| t.special))
                .with_context(|| format!("missing Ergo control token {name}"))
        };
        let control = [
            control_id("<ctrl0>")?,
            control_id("<ctrl1>")?,
            control_id("<ctrl2>")?,
            control_id("<ctrl3>")?,
            control_id("<ctrl4>")?,
            control_id("<ctrl100>")?,
        ];
        let eos = control_id("<eos>")?;
        tokenizer.set_encode_special_tokens(true);
        Ok(Self {
            tokenizer,
            control,
            eos,
        })
    }
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn is_stop(&self, token: u32) -> bool {
        token == self.eos || token == self.control[5]
    }
    fn text(&self, out: &mut Vec<u32>, text: &str) -> Result<()> {
        out.extend(
            self.tokenizer
                .encode(text, false)
                .map_err(anyhow::Error::msg)?
                .get_ids(),
        );
        Ok(())
    }
    pub fn prompt(&self, turns: &[ChatTurn<'_>], tools: &[Value]) -> Result<(Vec<u32>, usize)> {
        self.prompt_with_reasoning(turns, tools, std::iter::repeat(""))
    }
    pub fn prompt_with_reasoning<'a>(
        &self,
        turns: &[ChatTurn<'_>],
        tools: &[Value],
        mut reasoning: impl Iterator<Item = &'a str>,
    ) -> Result<(Vec<u32>, usize)> {
        let [start, think, answer, call, end_call, end] = self.control;
        let mut out = Vec::new();
        let mut header = 0;
        let default = ChatTurn::System(DEFAULT_SYSTEM);
        let needs_default = !turns.iter().any(|t| matches!(t, ChatTurn::System(_)));
        let mut first_system = true;
        for turn in needs_default.then_some(&default).into_iter().chain(turns) {
            if !out.is_empty() {
                self.text(&mut out, "\n")?;
            }
            let label = match turn {
                ChatTurn::User(_) => "User",
                ChatTurn::System(_) => "System",
                ChatTurn::Assistant { .. } => "Assistant",
                ChatTurn::ToolResults(_) => "CodeExecutor",
                ChatTurn::UserImage(_) => anyhow::bail!("Ergo accepts text only"),
            };
            self.text(&mut out, label)?;
            out.push(start);
            match turn {
                ChatTurn::System(s) if first_system && !tools.is_empty() => {
                    let schemas: Vec<_> = tools
                        .iter()
                        .map(|t| {
                            let mut params =
                                t["parameters"].as_object().cloned().unwrap_or_default();
                            params.entry("type").or_insert(json!("object"));
                            params.entry("properties").or_insert(json!({}));
                            ToolDefinition {
                                kind: "function",
                                function: FunctionSchema {
                                    name: &t["name"],
                                    description: t["description"].as_str().unwrap_or(""),
                                    parameters: params,
                                },
                            }
                        })
                        .collect();
                    self.text(
                        &mut out,
                        &format!(
                            "{s}\nThe tool definition is:\n\n```json\n{}\n```",
                            serde_json::to_string(&schemas)?
                        ),
                    )?;
                }
                ChatTurn::User(s) | ChatTurn::System(s) => self.text(&mut out, s)?,
                ChatTurn::Assistant { text, calls } => {
                    out.push(think);
                    self.text(&mut out, reasoning.next().unwrap_or(""))?;
                    out.push(answer);
                    self.text(&mut out, text)?;
                    for f in calls {
                        out.push(call);
                        self.text(
                            &mut out,
                            &serde_json::to_string(&Call {
                                name: f.name.clone(),
                                arguments: &f.arguments,
                            })?,
                        )?;
                        out.push(end_call);
                    }
                }
                ChatTurn::ToolResults(results) => {
                    for (i, (_, text)) in results.iter().enumerate() {
                        if i != 0 {
                            out.push(end);
                            self.text(&mut out, "\n")?;
                            self.text(&mut out, label)?;
                            out.push(start);
                        }
                        self.text(&mut out, text)?;
                    }
                }
                ChatTurn::UserImage(_) => unreachable!(),
            }
            out.push(end);
            if matches!(turn, ChatTurn::System(_)) && first_system {
                first_system = false;
                header = out.len();
            }
        }
        self.text(&mut out, "\nAssistant")?;
        out.extend([start, think]);
        Ok((out, header))
    }
    pub fn parser(&self) -> Parser {
        Parser {
            mode: Mode::Thinking,
            control: self.control,
            payload: Vec::new(),
            calls: Vec::new(),
        }
    }
}
enum Mode {
    Thinking,
    Answer,
    Tool,
}
pub struct Parser {
    mode: Mode,
    control: [u32; 6],
    payload: Vec<u32>,
    calls: Vec<Invocation>,
}
pub enum Event {
    Visible,
    Hidden,
    Boundary,
}
impl Parser {
    pub fn push(&mut self, token: u32, tokenizer: &Tokenizer) -> Result<Event> {
        if token == self.control[2] && matches!(self.mode, Mode::Thinking) {
            self.mode = Mode::Answer;
            return Ok(Event::Boundary);
        }
        if token == self.control[3] && matches!(self.mode, Mode::Answer) {
            self.mode = Mode::Tool;
            return Ok(Event::Boundary);
        }
        if token == self.control[4] && matches!(self.mode, Mode::Tool) {
            let text = tokenizer
                .decode(&self.payload, false)
                .map_err(anyhow::Error::msg)?;
            let call: Call<serde_json::Map<String, Value>> =
                serde_json::from_str(&text).context("invalid Ergo tool call")?;
            ensure!(valid_tool_name(&call.name), "invalid Ergo function name");
            self.calls.push(Invocation {
                name: call.name,
                arguments: Ok(Value::Object(call.arguments)),
            });
            self.payload.clear();
            self.mode = Mode::Answer;
            return Ok(Event::Boundary);
        }
        Ok(match self.mode {
            Mode::Thinking => Event::Hidden,
            Mode::Answer => Event::Visible,
            Mode::Tool => {
                self.payload.push(token);
                Event::Hidden
            }
        })
    }
    pub fn finish(&mut self) -> Result<Vec<Invocation>> {
        ensure!(
            !matches!(self.mode, Mode::Tool),
            "incomplete Ergo tool call"
        );
        Ok(std::mem::take(&mut self.calls))
    }
}

impl Codec {
    pub fn stops(&self) -> [u32; 2] {
        [self.eos, self.control[5]]
    }
    pub fn user_turn(&self, prompt: &str, first: bool, tools: &[Value]) -> Result<Vec<u32>> {
        if first {
            return Ok(self.prompt(&[ChatTurn::User(prompt)], tools)?.0);
        }
        let mut out = Vec::new();
        self.text(&mut out, "\n")?;
        self.text(&mut out, "User")?;
        out.push(self.control[0]);
        self.text(&mut out, prompt)?;
        out.push(self.control[5]);
        out.extend(rink_core::chat::ToolCodec::tool_round_end(self)?);
        Ok(out)
    }
}
impl rink_core::chat::ToolCodec for Codec {
    fn tool_result(&self, _name: &str, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.text(&mut out, "\n")?;
        self.text(&mut out, "CodeExecutor")?;
        out.push(self.control[0]);
        self.text(&mut out, text)?;
        out.push(self.control[5]);
        Ok(out)
    }
    fn tool_round_end(&self) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.text(&mut out, "\nAssistant")?;
        out.extend([self.control[0], self.control[1]]);
        Ok(out)
    }
}
impl Parser {
    pub fn thinking(&self) -> bool {
        matches!(self.mode, Mode::Thinking)
    }
}
