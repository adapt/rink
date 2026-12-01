mod auth;
mod codec;
mod prefix_cache;
mod prompt;
mod protocol;
mod scheduler;
#[cfg(test)]
mod tests;

use crate::{ServeOptions, models::loaded::Model};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use codec::Codec;
use futures_util::{StreamExt, stream};
use protocol::{ApiFunction, Message, ReasoningEffort, Settings, Tool, ToolChoice};
use rink_core::{AutoregressiveModel, KvCachePrecision, MultiSequenceModel};
use scheduler::{Job, Output, Submission};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{Semaphore, mpsc, oneshot};

struct App {
    name: String,
    codec: Arc<Codec>,
    context: usize,
    pool_tokens: usize,
    jobs: mpsc::Sender<Submission>,
    capacity: Arc<Semaphore>,
    next_id: AtomicU64,
    started: u64,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn run(options: ServeOptions) -> Result<()> {
    let ServeOptions {
        model: path,
        listen,
        context,
        max_active,
        max_queued,
        kv_pool_tokens,
        prefill_chunk,
        api_key,
    } = options;
    let api_key = api_key.map(auth::ApiKey::new).transpose()?;
    let slots = usize::from(max_active);
    let queued = usize::from(max_queued);
    let directory = path
        .canonicalize()
        .with_context(|| format!("opening {}", path.display()))?;
    let name = path
        .file_name()
        .or_else(|| directory.file_name())
        .and_then(|s| s.to_str())
        .context("checkpoint directory must have a UTF-8 name")?
        .to_owned();
    let codec = Arc::new(Codec::load(&directory)?);
    let mut model = Model::load_for_serving(
        crate::Device::new()?,
        &directory,
        context,
        KvCachePrecision::F16,
        None,
    )?;
    // Charge the shared prefill/decode workspace before admitting requests.
    let idle_chunk = model.prefill_batch_limit();
    let prefill_chunk = prefill_chunk
        .map(usize::from)
        .unwrap_or_else(|| model.concurrent_prefill_chunk());
    let warmup = idle_chunk.min(context);
    model.reserve_slot(0, warmup)?;
    model.prefill_greedy(&vec![0; warmup])?;
    model.release_slot(0);
    let pool_tokens = model.enable_kv_pool(context, slots, kv_pool_tokens)?;
    // Materialize the final slabs before listening using the normal admission path.
    model.reserve_slot(0, 1)?;
    #[cfg(target_os = "linux")]
    if let Model::Ergo(ergo) = &mut model {
        // Capture the short-context decode stages before returning HTTP traffic.
        ergo.step_greedy(0)?;
    }
    model.release_slot(0);
    let (send, jobs) = mpsc::channel(slots + queued);
    let app = Arc::new(App {
        name: name.clone(),
        codec: codec.clone(),
        context,
        pool_tokens,
        jobs: send,
        capacity: Arc::new(Semaphore::new(slots + queued)),
        next_id: AtomicU64::new(1),
        started: now(),
    });
    let router = router(app, api_key);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let listener = TcpListener::bind(listen)?;
    listener.set_nonblocking(true)?;
    eprintln!(
        "Serving {name} on http://{}/v1 ({slots} active chats, {context} tokens per chat, {pool_tokens} shared KV tokens)",
        listener.local_addr()?
    );
    let http = std::thread::spawn(move || {
        runtime.block_on(async move {
            axum::serve(tokio::net::TcpListener::from_std(listener)?, router).await
        })
    });
    scheduler::run(
        &mut model,
        &codec,
        jobs,
        slots,
        prefill_chunk.min(idle_chunk),
        idle_chunk,
    );
    http.join()
        .map_err(|_| anyhow::anyhow!("HTTP thread panicked"))??;
    Ok(())
}

fn router(app: Arc<App>, api_key: Option<auth::ApiKey>) -> Router {
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(complete))
        .layer(DefaultBodyLimit::max(
            app.context.saturating_mul(128).max(2 << 20),
        ))
        .with_state(app);
    match api_key {
        Some(key) => router.layer(axum::middleware::from_fn_with_state(key, auth::authorize)),
        None => router,
    }
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":app.name,"object":"model","created":app.started,"owned_by":"rink"}]}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Tool>,
    #[serde(default)]
    tool_choice: ToolChoice,
    #[serde(default)]
    reasoning_effort: ReasoningEffort,
    #[serde(default, alias = "max_tokens")]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    n: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug)]
struct ApiError(StatusCode, &'static str, String);
impl ApiError {
    fn invalid(message: impl ToString) -> Self {
        Self(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            message.to_string(),
        )
    }
    fn internal(message: impl ToString) -> Self {
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference_error",
            message.to_string(),
        )
    }
    fn body(&self) -> Value {
        let kind = match self.0 {
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            s if s.is_server_error() => "server_error",
            _ => "invalid_request_error",
        };
        json!({"error":{"message":self.2,"type":kind,"param":null,"code":self.1}})
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(self.body())).into_response()
    }
}

async fn complete(
    State(app): State<Arc<App>>,
    body: Result<Json<Request>, JsonRejection>,
) -> Response {
    let id = format!(
        "chatcmpl-rink-{}-{}",
        app.started,
        app.next_id.fetch_add(1, Ordering::Relaxed)
    );
    let rejected_json = body.is_err();
    let mut response = match complete_request(&app, &id, body).await {
        Ok(response) => response,
        Err(error) => {
            // A JSON deserializer can quote submitted values in its error.
            let message = if rejected_json {
                "request body rejected"
            } else {
                &error.2
            };
            eprintln!(
                "{}",
                json!({
                    "event":"request_error", "request_id":id, "stage":"http_response",
                    "status":error.0.as_u16(), "code":error.1, "error":message
                })
            );
            error.into_response()
        }
    };
    response
        .headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    response
}

fn log_error(id: &str, stage: &str, error: &str) {
    eprintln!(
        "{}",
        json!({"event":"request_error","request_id":id,"stage":stage,"error":error})
    );
}

async fn complete_request(
    app: &App,
    id: &str,
    body: Result<Json<Request>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = body.map_err(|e| {
        let status = match e.status() {
            StatusCode::UNPROCESSABLE_ENTITY => StatusCode::BAD_REQUEST,
            other => other,
        };
        ApiError(status, "invalid_request", e.body_text())
    })?;
    if request.model != app.name {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("This server serves {}", app.name),
        ));
    }
    if request.temperature.is_some_and(|t| t != 0.0)
        || request.top_p.is_some_and(|p| p != 1.0)
        || request.n.is_some_and(|n| n != 1)
    {
        return Err(ApiError::invalid(
            "Rink supports greedy decoding with temperature 0, top_p 1 and n 1",
        ));
    }
    if request.stream_options.is_some() && !request.stream {
        return Err(ApiError::invalid("stream_options requires stream=true"));
    }
    let permit = app.capacity.clone().try_acquire_owned().map_err(|_| {
        ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "queue_full",
            "All chat and queue slots are occupied".into(),
        )
    })?;
    let codec = app.codec.clone();
    let context = app.context;
    let (prompt, settings, permit) = tokio::task::spawn_blocking(move || -> Result<_> {
        let settings = Settings::new(request.tools, request.tool_choice, request.reasoning_effort)?;
        let prompt = codec.prompt(&request.messages, &settings, context)?;
        Ok((prompt, settings, permit))
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::invalid)?;
    let prompt_tokens = prompt.tokens.len();
    let available = app.context.saturating_sub(prompt_tokens);
    let limit = request
        .max_completion_tokens
        .unwrap_or(available.min(crate::CHAT_REPLY_TOKENS));
    if limit == 0 || limit > available {
        return Err(ApiError::invalid(format!(
            "prompt uses {prompt_tokens} tokens; reply must fit in the remaining {available} tokens"
        )));
    }
    let budget = prompt_tokens + limit;
    if app.pool_tokens > 0 && budget > app.pool_tokens {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "insufficient_memory",
            format!(
                "The request allows {budget} tokens and the GPU KV pool holds {}",
                app.pool_tokens
            ),
        ));
    }
    let (output, mut events) = mpsc::channel(65);
    let (admit, admitted) = oneshot::channel();
    app.jobs
        .try_send((
            Job {
                id: id.to_owned(),
                prompt,
                settings,
                limit,
                output,
                _permit: permit,
            },
            admit,
        ))
        .map_err(|_| ApiError::internal("inference worker unavailable"))?;
    let cached_tokens = admitted
        .await
        .map_err(ApiError::internal)?
        .map_err(|error| {
            if error.is::<rink_core::InsufficientMemory>() {
                ApiError(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "insufficient_memory",
                    error.to_string(),
                )
            } else {
                ApiError::internal(format!("{error:#}"))
            }
        })?;
    let meta = Metadata {
        id: id.to_owned(),
        model: app.name.clone(),
        created: now(),
        prompt_tokens,
        cached_tokens,
    };
    eprintln!(
        "{} prompt_tokens={prompt_tokens} cached_tokens={cached_tokens} prefill_tokens={}",
        meta.id,
        prompt_tokens - cached_tokens
    );
    if request.stream {
        return Ok(stream_reply(
            meta,
            events,
            request.stream_options.is_some_and(|s| s.include_usage),
        ));
    }
    let mut text = String::new();
    let mut reasoning = String::new();
    while let Some(event) = events.recv().await {
        match event {
            Output::Text(delta) => text.push_str(&delta),
            Output::Reasoning(delta) => reasoning.push_str(&delta),
            Output::Failed(error) => return Err(error),
            Output::Finished {
                reason,
                tokens,
                calls,
            } => {
                let mut message = json!({"role":"assistant","content":text});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = Value::String(reasoning);
                }
                if !calls.is_empty() {
                    if text.is_empty() {
                        message["content"] = Value::Null;
                    }
                    message["tool_calls"] = meta.tool_calls(calls, false);
                }
                let mut reply = meta.response(
                    "chat.completion",
                    json!([{"index":0,"message":message,"finish_reason":reason}]),
                );
                reply["usage"] = meta.usage(tokens);
                return Ok(Json(reply).into_response());
            }
        }
    }
    Err(ApiError::internal("inference output interrupted"))
}

struct Metadata {
    id: String,
    model: String,
    created: u64,
    prompt_tokens: usize,
    cached_tokens: usize,
}
impl Metadata {
    fn tool_calls(&self, calls: Vec<ApiFunction>, streaming: bool) -> Value {
        Value::Array(calls.into_iter().enumerate().map(|(index, function)| {
            let mut call = json!({"id":format!("call_{}_{index}",self.id),"type":"function","function":function});
            if streaming {
                call["index"] = json!(index);
            }
            call
        }).collect())
    }
    fn response(&self, object: &str, choices: Value) -> Value {
        json!({"id":self.id,"object":object,"created":self.created,"model":self.model,"choices":choices})
    }
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        self.response(
            "chat.completion.chunk",
            json!([{"index":0,"delta":delta,"finish_reason":finish}]),
        )
    }
    fn usage(&self, tokens: usize) -> Value {
        json!({"prompt_tokens":self.prompt_tokens,"prompt_tokens_details":{"cached_tokens":self.cached_tokens},"completion_tokens":tokens,"total_tokens":self.prompt_tokens+tokens})
    }
}

fn stream_reply(meta: Metadata, events: mpsc::Receiver<Output>, usage: bool) -> Response {
    let initial = meta.chunk(json!({"role":"assistant","content":""}), None);
    let stream = stream::unfold(Some((meta, events)), move |state| async move {
        let (meta, mut events) = state?;
        let values = match events.recv().await {
            Some(Output::Reasoning(text)) => {
                let delta = meta.chunk(json!({"reasoning_content":text}), None);
                return Some((vec![delta], Some((meta, events))));
            }
            Some(Output::Text(text)) => {
                let delta = meta.chunk(json!({"content":text}), None);
                return Some((vec![delta], Some((meta, events))));
            }
            Some(Output::Finished {
                reason,
                tokens,
                calls,
            }) => {
                let mut values = Vec::new();
                if !calls.is_empty() {
                    values
                        .push(meta.chunk(json!({"tool_calls":meta.tool_calls(calls, true)}), None));
                }
                values.push(meta.chunk(json!({}), Some(reason)));
                if usage {
                    let mut chunk = meta.response("chat.completion.chunk", json!([]));
                    chunk["usage"] = meta.usage(tokens);
                    values.push(chunk);
                }
                values
            }
            Some(Output::Failed(error)) => vec![error.body()],
            None => {
                let error = ApiError::internal("inference output interrupted");
                log_error(&meta.id, "stream_delivery", &error.2);
                vec![error.body()]
            }
        };
        Some((values, None))
    });
    let events = stream::iter([initial])
        .chain(stream.flat_map(stream::iter))
        .map(move |mut value| {
            if usage && value.get("choices").is_some() && value.get("usage").is_none() {
                value["usage"] = Value::Null;
            }
            Ok::<_, Infallible>(Event::default().data(value.to_string()))
        })
        .chain(stream::iter([Ok(Event::default().data("[DONE]"))]));
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}
