//! Text generation and interactive sessions use the serving model and codec.
use crate::{
    Device, ToolOptions,
    agent::{ToolLoop, display_tool},
    models::loaded::Model,
    session::Session,
};
use anyhow::{Result, ensure};
use rink_core::{AutoregressiveModel, KvCachePrecision};
use rink_ergo::chat::{Codec, Event};
use std::{
    io::{BufRead, Write},
    path::Path,
};

pub(crate) fn codec(path: &Path) -> Result<Codec> {
    Codec::new(
        tokenizers::Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(anyhow::Error::msg)?,
    )
}
pub fn generate(
    path: &Path,
    prompt: &str,
    count: usize,
    context: usize,
    raw: bool,
    kv: KvCachePrecision,
    batch: Option<usize>,
) -> Result<()> {
    let codec = codec(path)?;
    let tokens = if raw {
        codec
            .tokenizer()
            .encode(prompt, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec()
    } else {
        codec.user_turn(prompt, true, &[])?
    };
    ensure!(
        !tokens.is_empty()
            && count.saturating_sub(1) <= context.saturating_sub(tokens.len())
            && tokens.len() <= context,
        "prompt and output exceed the context"
    );
    let mut model = Model::load(Device::new()?, path, context, kv, batch)?;
    let mut next = model.prefill_greedy(&tokens)?;
    let mut stream = codec.tokenizer().decode_stream(false);
    let mut stdout = std::io::stdout().lock();
    for i in 0..count {
        if codec.is_stop(next) {
            break;
        }
        if let Some(text) = stream.step(next).map_err(anyhow::Error::msg)? {
            write!(stdout, "{text}")?;
            stdout.flush()?;
        }
        if i + 1 < count {
            next = model.step_greedy(next)?;
        }
    }
    writeln!(stdout)?;
    Ok(())
}
pub fn chat(
    path: &Path,
    limit: usize,
    context: usize,
    show_thinking: bool,
    tools: ToolOptions,
    kv: KvCachePrecision,
    batch: Option<usize>,
) -> Result<()> {
    let codec = codec(path)?;
    let registry = crate::agent::registry(&tools, false)?;
    let defs = registry.definitions();
    let mut tool_loop = ToolLoop::new(registry, tools.max_tool_rounds as usize, false);
    let model = Model::load(Device::new()?, path, context, kv, batch)?;
    let mut session = Session::with_eos(model, &codec.stops());
    let mut output = std::io::stdout().lock();
    let mut input = std::io::stdin().lock();
    let mut parser = codec.parser();
    let mut stream = codec.tokenizer().decode_stream(true);
    let mut line = String::new();
    writeln!(
        output,
        "Rink chat — Amazon Ergo. /continue resumes a reply, /reset clears history, and /quit exits."
    )?;
    loop {
        write!(output, "\nYou: ")?;
        output.flush()?;
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                session.reset()?;
                continue;
            }
            "/continue" => {
                if !session.pending() {
                    writeln!(output, "No unfinished reply.")?;
                    continue;
                }
            }
            text => {
                if session.pending() {
                    writeln!(output, "Use /continue or /reset before a new turn.")?;
                    continue;
                }
                let ids = codec.user_turn(text, session.position() == 0, &defs)?;
                if let Err(err) = session.check_prompt(&ids, limit) {
                    writeln!(output, "{err}")?;
                    continue;
                }
                session.start_with(&ids, limit, |m, t| m.prefill_greedy(t))?;
                parser = codec.parser();
                stream = codec.tokenizer().decode_stream(true);
                tool_loop.reset();
            }
        }
        for _ in 0..session.reply_budget(limit)? {
            if let Some(t) = session.next_token()? {
                let thinking = parser.thinking();
                let event = parser.push(t, codec.tokenizer())?;
                match event {
                    Event::Boundary => stream = codec.tokenizer().decode_stream(true),
                    _ if matches!(event, Event::Visible) || (thinking && show_thinking) => {
                        if let Some(text) = stream.step(t).map_err(anyhow::Error::msg)? {
                            write!(output, "{text}")?;
                            output.flush()?;
                        }
                    }
                    _ => {}
                }
                continue;
            }
            let calls = parser.finish()?;
            if calls.is_empty() {
                break;
            }
            let interrupt = rink_tools::Interrupt::install()?;
            let result = tool_loop.run(
                &codec,
                calls,
                session.remaining_capacity().saturating_sub(1),
                interrupt.flag(),
                |e| display_tool(&mut output, e),
            )?;
            let pause = result.pause;
            drop(interrupt);
            session.start_append(result.token_budget(), 1, |model| {
                result.prefill(|tokens, _| model.prefill_greedy(tokens))
            })?;
            parser = codec.parser();
            stream = codec.tokenizer().decode_stream(true);
            if let Some(reason) = pause {
                writeln!(output, "[{reason}]")?;
                break;
            }
        }
        writeln!(output)?;
        if session.pending() {
            writeln!(output, "Use /continue to resume.")?;
        }
    }
    Ok(())
}
