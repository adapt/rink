use crate::{Device, models::loaded::Model, session::Session};
use anyhow::{Result, ensure};
use rink_core::{AutoregressiveModel, KvCachePrecision};
use rink_qwen4::{
    END_MESSAGE, EOS,
    chat::{self, Codec},
};
use std::{
    io::{BufRead, Write},
    path::Path,
    time::Instant,
};

#[allow(clippy::too_many_arguments)]
pub fn generate(
    path: &Path,
    prompt: &str,
    max: usize,
    context: usize,
    raw: bool,
    image_path: Option<&Path>,
    effort: f32,
    kv: KvCachePrecision,
    batch: Option<usize>,
) -> Result<()> {
    ensure!(!raw || image_path.is_none(), "--raw conflicts with --image");
    let codec = Codec::load(path)?;
    let image = image_path.map(rink_inkling::Image::open).transpose()?;
    let count = image
        .as_ref()
        .map(|img| rink_qwen4::image::grid(img.width(), img.height()).map(|(w, h)| w * h))
        .transpose()?;
    let ids = if raw {
        chat::tokenizer(path)?
            .encode(prompt, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec()
    } else {
        codec.turn(prompt, true, effort, count)?
    };
    ensure!(
        !ids.is_empty() && ids.len().checked_add(max - 1).is_some_and(|n| n <= context),
        "prompt must be nonempty and fit --context with its reply"
    );
    let mut model = Model::load(Device::new()?, path, context, kv, batch)?;
    let start = Instant::now();
    let mut next = prefill(&mut model, &ids, image.as_ref())?;
    eprintln!(
        "Prefill {:.1} tok/s",
        ids.len() as f64 / start.elapsed().as_secs_f64()
    );
    let mut stream = codec.tokenizer().decode_stream(false);
    let mut out = std::io::stdout().lock();
    let start = Instant::now();
    let mut steps = 0;
    for i in 0..max {
        if [EOS, END_MESSAGE].contains(&next) {
            break;
        }
        if let Some(s) = stream.step(next).map_err(anyhow::Error::msg)? {
            write!(out, "{s}")?;
            out.flush()?;
        }
        if i + 1 < max {
            next = model.step_greedy(next)?;
            steps += 1;
        }
    }
    writeln!(out)?;
    eprintln!(
        "Decode {:.1} tok/s",
        steps as f64 / start.elapsed().as_secs_f64()
    );
    Ok(())
}
pub fn chat(
    path: &Path,
    max: usize,
    context: usize,
    effort: f32,
    show: bool,
    kv: KvCachePrecision,
    batch: Option<usize>,
) -> Result<()> {
    let codec = Codec::load(path)?;
    let model = Model::load(Device::new()?, path, context, kv, batch)?;
    let mut session = Session::with_eos(model, &[EOS, END_MESSAGE]);
    let mut stream = codec.tokenizer().decode_stream(true);
    let mut pending_image = None;
    let mut thinking = false;
    let mut out = std::io::stdout().lock();
    let mut lines = std::io::stdin().lock().lines();
    writeln!(out, "Rink chat — Qwen4-35B-A3B")?;
    loop {
        write!(out, "\nYou: ")?;
        out.flush()?;
        let Some(line) = lines.next().transpose()? else {
            break;
        };
        match line.trim() {
            "" => continue,
            "/quit" | "/exit" => break,
            "/image clear" => {
                pending_image = None;
                continue;
            }
            command if command.starts_with("/image ") => {
                match rink_inkling::Image::open(command[7..].trim()) {
                    Ok(img) => pending_image = Some(img),
                    Err(e) => writeln!(out, "{e}")?,
                }
                continue;
            }
            "/reset" => {
                session.reset()?;
                pending_image = None;
                continue;
            }
            "/help" => {
                writeln!(
                    out,
                    "/image PATH attaches a picture, /reset clears the conversation, /continue resumes a reply, /quit exits."
                )?;
                continue;
            }
            "/continue" => {
                if !session.pending() {
                    writeln!(out, "No reply to continue.")?;
                    continue;
                }
            }
            _ => {
                let count = pending_image
                    .as_ref()
                    .map(|img| {
                        rink_qwen4::image::grid(img.width(), img.height()).map(|(w, h)| w * h)
                    })
                    .transpose()?;
                let tokens = codec.turn(&line, session.position() == 0, effort, count)?;
                if let Err(e) = session.check_prompt(&tokens, max) {
                    writeln!(out, "{e}")?;
                    continue;
                }
                session.start_with(&tokens, max, |m, t| prefill(m, t, pending_image.as_ref()))?;
                pending_image = None;
                thinking = effort > 0.;
                stream = codec.tokenizer().decode_stream(true);
            }
        }
        let budget = match session.reply_budget(max) {
            Ok(n) => n,
            Err(e) => {
                writeln!(out, "{e}")?;
                continue;
            }
        };
        for _ in 0..budget {
            let Some(id) = session.next_token()? else {
                break;
            };
            if [chat::THINK, chat::END_THINK].contains(&id) {
                thinking = id == chat::THINK;
                stream = codec.tokenizer().decode_stream(true);
            } else if !thinking || show {
                if let Some(s) = stream.step(id).map_err(anyhow::Error::msg)? {
                    write!(out, "{s}")?;
                    out.flush()?;
                }
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn prefill(model: &mut Model, tokens: &[u32], image: Option<&rink_inkling::Image>) -> Result<u32> {
    if let Some(img) = image {
        use rink_core::MultiSequenceModel;
        let start = tokens
            .iter()
            .position(|&t| t == rink_qwen4::image::PATCH_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("missing image placeholders"))?;
        let end = start
            + tokens[start..]
                .iter()
                .take_while(|&&t| t == rink_qwen4::image::PATCH_TOKEN)
                .count();
        model.prefill_prefix(&tokens[..start])?;
        prefill_image(model, &tokens[start..end], img)?;
        model.prefill_greedy(&tokens[end..])
    } else {
        model.prefill_greedy(tokens)
    }
}
pub fn prefill_image(model: &mut Model, tokens: &[u32], img: &rink_inkling::Image) -> Result<()> {
    #[cfg(target_os = "macos")]
    if let Model::Qwen4(m) = model {
        let image = rink_qwen4::image::Image::from_rgba(img.width(), img.height(), img.rgba())?;
        return m.prefill_image_prefix(tokens, &image);
    }
    let _ = (model, tokens, img);
    anyhow::bail!("Qwen4 image inference requires Metal")
}
