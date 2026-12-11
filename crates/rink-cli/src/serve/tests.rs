use super::prompt::Prompt;
use super::*;
use rink_core::AutoregressiveModel;

#[test]
fn bearer_key_guards_the_entire_router_before_chat_extraction() {
    use axum::{
        body::{Body, to_bytes},
        http::{Request as HttpRequest, header},
    };
    use tower::ServiceExt;

    let codec = Codec::Bonsai(
        rink_bonsai::chat::Codec::new(crate::bonsai_chat_fixture::tokenizer()).unwrap(),
    );
    let (jobs, mut queued) = mpsc::channel(1);
    let app = Arc::new(App {
        name: "tiny".into(),
        codec: Arc::new(codec),
        context: 128,
        pool_tokens: 128,
        jobs,
        capacity: Arc::new(Semaphore::new(1)),
        next_id: AtomicU64::new(1),
        started: 0,
    });
    let key = auth::ApiKey::new("test-token==".into()).unwrap();
    let protected = router(app.clone(), Some(key));
    let open = router(app.clone(), None);
    let request = |method: &str, path: &str, credentials: &[&str]| {
        let mut req = HttpRequest::builder()
            .method(method)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json");
        for value in credentials {
            req = req.header(header::AUTHORIZATION, *value);
        }
        req.body(Body::from("{")).unwrap()
    };
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            for (method, path, credentials) in [
                ("GET", "/v1/models", &[][..]),
                ("POST", "/v1/chat/completions", &[]),
                ("POST", "/v1/chat/completions", &["Bearer Test-token=="]),
                ("GET", "/v1/models", &["Basic test-token=="]),
                (
                    "GET",
                    "/v1/models",
                    &["Bearer test-token==", "Bearer test-token=="],
                ),
                ("GET", "/v1/models?api_key=test-token==", &[]),
                ("GET", "/unknown", &[]),
            ] {
                let response = protected
                    .clone()
                    .oneshot(request(method, path, credentials))
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
                assert_eq!(response.headers()[header::WWW_AUTHENTICATE], "Bearer");
                let body: Value =
                    serde_json::from_slice(&to_bytes(response.into_body(), 1024).await.unwrap())
                        .unwrap();
                assert_eq!(body["error"]["code"], "invalid_api_key");
            }
            let valid = &["bEaReR  test-token=="];
            let response = protected
                .clone()
                .oneshot(request("GET", "/v1/models", valid))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let response = protected
                .oneshot(request("POST", "/v1/chat/completions", valid))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let response = open
                .oneshot(request("GET", "/v1/models", &[]))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        });
    assert!(matches!(
        queued.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    assert_eq!(app.capacity.available_permits(), 1);
}

#[test]
fn rejects_empty_or_unusable_bearer_keys_at_startup() {
    for value in ["", " ", "=", "a b", "a,b", "a=b", "a\n", "é"] {
        assert!(auth::ApiKey::new(value.into()).is_err());
    }
    assert!(auth::ApiKey::new("aZ09-._~+/==".into()).is_ok());
}

#[test]
fn text_history_uses_native_framing_and_accepts_text_parts() {
    let history = json!([
        {"role":"system","content":"Rules"},
        {"role":"user","content":[{"type":"text","text":"Hi"},{"type":"text","text":"!"}]},
        {"role":"assistant","content":"Hello"},
        {"role":"user","content":"Next"}
    ]);
    let messages: Vec<Message> = serde_json::from_value(history).unwrap();
    let ink = crate::chat_fixture::tokenizer();
    let codec = Codec::Inkling(rink_inkling::chat::Codec::new(ink.clone()).unwrap());
    let expected = concat!(
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
        "<|message_system|><|content_text|>Rules<|end_message|>",
        "<|message_user|><|content_text|>Hi!<|end_message|>",
        "<|message_model|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>",
        "<|message_user|><|content_text|>Next<|end_message|>"
    );
    assert_eq!(
        codec
            .prompt(&messages, &Settings::default(), 4096)
            .unwrap()
            .tokens,
        crate::chat_fixture::wire(&ink, expected)
    );
    let bonsai = crate::bonsai_chat_fixture::tokenizer();
    let codec = Codec::Bonsai(rink_bonsai::chat::Codec::new(bonsai.clone()).unwrap());
    let expected = concat!(
        "<|im_start|>system\nRules<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n",
        "<|im_start|>assistant\n<think>\n\n</think>\n\nHello<|im_end|>\n",
        "<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(
        codec
            .prompt(&messages, &Settings::default(), 4096)
            .unwrap()
            .tokens,
        crate::bonsai_chat_fixture::wire(&bonsai, expected)
    );
}

fn lookup_tool() -> Value {
    json!({"type":"function","function":{"name":"lookup","description":"Look up a city",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})
}

#[test]
fn api_tools_use_the_native_chat_declarations_and_result_framing() {
    let request: Request = serde_json::from_value(json!({
        "model":"tiny","messages":[{"role":"user","content":"Hello"}],
        "tools":[lookup_tool()],"tool_choice":"auto","reasoning_effort":"low","stream":true
    }))
    .unwrap();
    let settings =
        Settings::new(request.tools, request.tool_choice, request.reasoning_effort).unwrap();
    let ink = crate::chat_fixture::tokenizer();
    let bonsai = crate::bonsai_chat_fixture::tokenizer();
    let ink_codec = rink_inkling::chat::Codec::new(ink.clone()).unwrap();
    let bonsai_codec = rink_bonsai::chat::Codec::new(bonsai.clone()).unwrap();
    let ink_expected = ink_codec
        .user_turn("Hello", None, Some(0.25), &settings.tools)
        .unwrap();
    let bonsai_expected = bonsai_codec
        .user_turn_with_tools("Hello", true, 0.25, &settings.tools)
        .unwrap();
    let native_ink = r#"<|message_model|>lookup<|content_invoke_tool_json|>{"name":"other","args":{"city":"Lima"}}<|end_message|>"#;
    let native_bonsai = "<tool_call>\n<function=lookup>\n<parameter=city>\nLima\n</parameter>\n</function>\n</tool_call>";
    let history: Vec<Message> = serde_json::from_value(json!([
        {"role":"system","content":"Rules"},
        {"role":"user","content":"Where?"},
        {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"first",
            "function":{"name":"lookup","arguments":r#"{"city":"Lima"}"#}}]},
        {"role":"tool","tool_call_id":"first","content":"Result: Peru"}
    ]))
    .unwrap();
    for (codec, expected, reply, tokenizer, result) in [
        (
            Codec::Inkling(ink_codec),
            ink_expected,
            native_ink,
            &ink,
            "<|message_tool|>lookup<|content_text|>Result: Peru<|end_message|>",
        ),
        (
            Codec::Bonsai(bonsai_codec),
            bonsai_expected,
            native_bonsai,
            &bonsai,
            "<tool_response>\nResult: Peru\n</tool_response>",
        ),
    ] {
        assert_eq!(
            codec
                .prompt(&request.messages, &settings, 4096)
                .unwrap()
                .tokens,
            expected
        );
        let rendered = tokenizer
            .decode(
                &codec.prompt(&history, &settings, 4096).unwrap().tokens,
                false,
            )
            .unwrap();
        assert!(
            rendered.contains("Rules") && rendered.contains(result),
            "{rendered}"
        );
        let mut decoder = codec.decoder(&settings);
        if matches!(codec, Codec::Bonsai(_)) {
            decoder
                .push(tokenizer.token_to_id("</think>").unwrap())
                .unwrap();
        }
        for token in tokenizer.encode(reply, false).unwrap().get_ids() {
            assert!(decoder.push(*token).unwrap().is_none());
        }
        let calls = decoder.finish(&settings).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
        assert_eq!(calls[0].arguments, r#"{"city":"Lima"}"#);
        let disabled = Settings::new(
            serde_json::from_value(json!([lookup_tool()])).unwrap(),
            ToolChoice::None,
            ReasoningEffort::None,
        )
        .unwrap();
        assert!(disabled.tools.is_empty());
        let mut decoder = codec.decoder(&disabled);
        for token in tokenizer.encode(reply, false).unwrap().get_ids() {
            decoder.push(*token).unwrap();
        }
        assert!(decoder.finish(&disabled).is_err());
    }
}

#[test]
fn tool_history_matches_each_result_to_one_call_in_its_round() {
    let call =
        |id, name| json!({"id":id,"type":"function","function":{"name":name,"arguments":"{}"}});
    let calls = json!({"role":"assistant","tool_calls":[call("a","left"),call("b","right")]});
    let result = |id| json!({"role":"tool","tool_call_id":id,"content":"ok"});
    let messages: Vec<Message> =
        serde_json::from_value(json!([calls, result("b"), result("a")])).unwrap();
    assert!(
        matches!(protocol::history(&messages, 4096,crate::models::Kind::Inkling).unwrap().0.last(),
        Some(rink_core::chat::ChatTurn::ToolResults(results)) if results == &[("right","ok"),("left","ok")])
    );
    for invalid in [
        json!([result("a")]),
        json!([calls, result("a")]),
        json!([calls, result("a"), result("a")]),
        json!([calls,{"role":"user","content":"next"}]),
        json!([{"role":"assistant","tool_calls":[call("a","left"),call("a","right")]}]),
        json!([{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"x","arguments":"[]"}}]},result("a")]),
    ] {
        let messages: Vec<Message> = serde_json::from_value(invalid).unwrap();
        assert!(protocol::history(&messages, 4096, crate::models::Kind::Inkling).is_err());
    }
}

#[test]
fn completions_return_client_tool_calls_in_json_and_sse() {
    use axum::body::to_bytes;
    let tokenizer = crate::chat_fixture::tokenizer();
    let reply = crate::chat_fixture::wire(
        &tokenizer,
        concat!(
            r#"<|message_model|>lookup<|content_invoke_tool_json|>{"args":{"city":"Lima"}}<|end_message|>"#,
            r#"<|message_model|>status<|content_invoke_tool_json|>{}<|end_message|>"#
        ),
    );
    let completion_tokens = reply.len() + 1; // Includes the stop token.
    let (jobs, mut submissions) = mpsc::channel::<Submission>(1);
    let app = Arc::new(App {
        name: "tiny".into(),
        codec: Arc::new(Codec::Inkling(
            rink_inkling::chat::Codec::new(tokenizer).unwrap(),
        )),
        context: 4096,
        pool_tokens: 4096,
        jobs,
        capacity: Arc::new(Semaphore::new(1)),
        next_id: AtomicU64::new(1),
        started: 0,
    });
    tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(async {
        let codec = app.codec.clone();
        let worker = tokio::spawn(async move {
            for _ in 0..2 {
                let (job, admitted) = submissions.recv().await.unwrap();
                assert_eq!(job.settings.tools[0]["name"], "lookup");
                admitted.send(Ok(0)).unwrap();
                let mut decoder = codec.decoder(&job.settings);
                for &token in &reply {
                    assert!(decoder.push(token).unwrap().is_none());
                }
                let calls = decoder.finish(&job.settings).unwrap();
                job.output.send(Output::Finished { reason:"tool_calls", tokens:completion_tokens, calls }).await.unwrap();
            }
        });
        for streaming in [false, true] {
            let mut body = json!({"model":"tiny","max_tokens":128,"messages":[{"role":"user","content":"Where?"}],
                "tools":[lookup_tool(), {"type":"function","function":{"name":"status"}}],
                "tool_choice":"auto","stream":streaming});
            if streaming {
                body["stream_options"] = json!({"include_usage":true});
            }
            let request = serde_json::from_value(body).unwrap();
            let response = complete(State(app.clone()), Ok(Json(request))).await;
            assert!(response.headers().contains_key("x-request-id"));
            let bytes = to_bytes(response.into_body(), 16384).await.unwrap();
            let calls = if streaming {
                let text = std::str::from_utf8(&bytes).unwrap();
                let mut data = text.lines().filter_map(|line| line.strip_prefix("data: ")).collect::<Vec<_>>();
                assert_eq!(data.pop(), Some("[DONE]"));
                let chunks = data.into_iter().map(|s| serde_json::from_str::<Value>(s).unwrap()).collect::<Vec<_>>();
                assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
                assert_eq!(chunks[2]["choices"][0]["finish_reason"], "tool_calls");
                assert_eq!(chunks[3]["usage"]["completion_tokens"], completion_tokens);
                chunks[1]["choices"][0]["delta"]["tool_calls"].clone()
            } else {
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let choice = &body["choices"][0];
                assert_eq!(choice["finish_reason"], "tool_calls");
                assert_eq!(choice["message"]["content"], Value::Null);
                assert_eq!(body["usage"]["completion_tokens"],completion_tokens);
                choice["message"]["tool_calls"].clone()
            };
            assert_eq!(calls.as_array().unwrap().len(), 2);
            for (i, call) in calls.as_array().unwrap().iter().enumerate() {
                assert_eq!(call.get("index").and_then(Value::as_u64), streaming.then_some(i as u64));
                assert!(!call["id"].as_str().unwrap().is_empty());
                assert_eq!(call["type"], "function");
            }
            assert_eq!(calls[0]["function"],json!({"name":"lookup","arguments":r#"{"city":"Lima"}"#}));
            assert_eq!(calls[1]["function"],json!({"name":"status","arguments":"{}"}));
        }
        worker.await.unwrap();
    });
}

#[test]
fn worker_failures_reach_json_and_streaming_clients_with_the_request_id() {
    use axum::body::to_bytes;
    let codec =
        Codec::Inkling(rink_inkling::chat::Codec::new(crate::chat_fixture::tokenizer()).unwrap());
    let (jobs, mut submissions) = mpsc::channel::<Submission>(1);
    let app = Arc::new(App {
        name: "tiny".into(),
        codec: Arc::new(codec),
        context: 4096,
        pool_tokens: 4096,
        jobs,
        capacity: Arc::new(Semaphore::new(1)),
        next_id: AtomicU64::new(1),
        started: 0,
    });
    tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(async {
        for (index,(stream,interrupted)) in [(false,false),(true,false),(true,true),(false,true)].into_iter().enumerate() {
            let request = serde_json::from_value(json!({
                "model":"tiny","messages":[{"role":"user","content":"Hi"}],"max_tokens":5,"stream":stream
            })).unwrap();
            let call = complete(State(app.clone()), Ok(Json(request)));
            let worker = async {
                let (job,admitted)=submissions.recv().await.unwrap();
                admitted.send(Ok(0)).unwrap();
                if !interrupted {
                    job.output.send(Output::Failed(ApiError::internal("parsing generated token: expected an assistant message"))).await.unwrap();
                }
                job.id
            };
            let (response,id) = futures_util::future::join(call,worker).await;
            assert_eq!(id,format!("chatcmpl-rink-0-{}",index+1));
            assert_eq!(response.headers()["x-request-id"],id);
            assert_eq!(response.status(),if stream {StatusCode::OK} else {StatusCode::INTERNAL_SERVER_ERROR});
            let body=to_bytes(response.into_body(),8192).await.unwrap();
            let error:Value=if stream {
                let body=std::str::from_utf8(&body).unwrap();
                assert!(body.contains("data: [DONE]"));
                body.lines().filter_map(|l|l.strip_prefix("data: ")).filter_map(|l|serde_json::from_str::<Value>(l).ok()).find(|v|v.get("error").is_some()).unwrap()
            } else {serde_json::from_slice(&body).unwrap()};
            assert_eq!(error["error"]["code"],"inference_error");
            assert_eq!(error["error"]["message"],if interrupted {"inference output interrupted"} else {"parsing generated token: expected an assistant message"});
        }
    });
}

#[derive(Default)]
struct Echo {
    slot: usize,
    positions: [usize; 2],
    capacities: [usize; 2],
    budget: Option<usize>,
    reservations: Vec<(usize, bool)>,
    // Record which tokens were prefetched/decoded to check fairness deterministically.
    work: Vec<(usize, Vec<u32>)>,
    images: Vec<(usize, usize, usize, usize)>,
}
impl Echo {
    fn append(&mut self, tokens: &[u32]) {
        self.work.push((self.slot, tokens.to_vec()));
        self.positions[self.slot] += tokens.len();
    }
}
impl AutoregressiveModel for Echo {
    fn context_capacity(&self) -> usize {
        128
    }
    fn position(&self) -> usize {
        self.positions[self.slot]
    }
    fn reset(&mut self) -> Result<()> {
        self.positions[self.slot] = 0;
        Ok(())
    }
    fn step(&mut self, _: u32) -> Result<Vec<f32>> {
        unreachable!()
    }
    fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.append(&[token]);
        Ok(token)
    }
    fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32> {
        self.append(tokens);
        Ok(*tokens.last().unwrap())
    }
}
impl scheduler::ServeModel for Echo {
    fn prefill_image_prefix(&mut self, tokens: &[u32], image: &rink_inkling::Image) -> Result<()> {
        assert_eq!(tokens.len(), image.token_count());
        self.images.push((
            self.slot,
            self.positions[self.slot],
            image.width(),
            image.height(),
        ));
        self.append(tokens);
        Ok(())
    }
}

impl MultiSequenceModel for Echo {
    fn reserve_slot(&mut self, slot: usize, capacity: usize) -> Result<()> {
        assert_eq!(self.capacities[slot], 0);
        let fits = self
            .budget
            .is_none_or(|limit| self.capacities.iter().sum::<usize>() + capacity <= limit);
        self.reservations.push((capacity, fits));
        anyhow::ensure!(
            fits,
            rink_core::InsufficientMemory("test budget exhausted".into())
        );
        self.capacities[slot] = capacity;
        self.positions[slot] = 0;
        Ok(())
    }
    fn release_slot(&mut self, slot: usize) {
        self.capacities[slot] = 0;
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.slot = slot;
        Ok(())
    }
    fn prefill_prefix(&mut self, tokens: &[u32]) -> Result<()> {
        self.append(tokens);
        Ok(())
    }
}

#[test]
fn memory_pressure_waits_for_a_release_and_rejects_only_a_job_that_cannot_fit_alone() {
    let t = crate::bonsai_chat_fixture::tokenizer();
    let token = t.token_to_id("a").unwrap();
    let codec = Codec::Bonsai(rink_bonsai::chat::Codec::new(t).unwrap());
    let capacity = Arc::new(Semaphore::new(3));
    let (jobs, rx) = mpsc::channel(3);
    let mut receivers = Vec::new();
    for limit in [5, 6, 10] {
        let (output, events) = mpsc::channel(16);
        let (admit, admission) = oneshot::channel();
        let job = Job {
            id: "test".into(),
            settings: Settings::default(),
            prompt: Prompt::new(vec![token], 0),
            limit,
            output,
            _permit: capacity.clone().try_acquire_owned().unwrap(),
        };
        jobs.try_send((job, admit)).unwrap();
        receivers.push((admission, events));
    }
    drop(jobs);
    let mut model = Echo {
        budget: Some(10),
        ..Echo::default()
    };
    scheduler::run(&mut model, &codec, rx, 2, 2, 8);
    assert_eq!(
        model.reservations,
        [(6, true), (7, false), (7, true), (11, false), (11, false)]
    );
    for (index, (admission, _)) in receivers.into_iter().enumerate() {
        let result = admission.blocking_recv().unwrap();
        if index == 2 {
            assert!(result.unwrap_err().is::<rink_core::InsufficientMemory>());
        } else {
            result.unwrap();
        }
    }
    assert_eq!(model.capacities, [0, 0]);
}

#[test]
fn waiting_and_slow_clients_allow_other_chats_to_progress() {
    let t = crate::bonsai_chat_fixture::tokenizer();
    let ids = ["a", "b", "c", "d"].map(|s| t.token_to_id(s).unwrap());
    let codec = Codec::Bonsai(rink_bonsai::chat::Codec::new(t).unwrap());
    let capacity = Arc::new(Semaphore::new(4));
    let (jobs, rx) = mpsc::channel(4);
    let enqueue = |token: u32, prompt_len, limit, buffer: usize| {
        let (output, receiver) = mpsc::channel(buffer + 1);
        jobs.try_send((
            Job {
                id: "test".into(),
                settings: Settings::default(),
                prompt: Prompt::new(vec![token; prompt_len], 0),
                limit,
                output,
                _permit: capacity.clone().try_acquire_owned().unwrap(),
            },
            oneshot::channel().0,
        ))
        .unwrap();
        receiver
    };
    let mut slow = enqueue(ids[0], 13, 99, 1);
    let mut survivor = enqueue(ids[1], 1, 6, 10);
    drop(enqueue(ids[2], 1, 6, 1));
    let mut replacement = enqueue(ids[3], 1, 2, 10);
    drop(jobs);
    let mut model = Echo::default();
    scheduler::run(&mut model, &codec, rx, 2, 2, 8);
    assert_eq!(capacity.available_permits(), 4);
    assert_eq!(
        model.work[..4],
        [
            (0, vec![ids[0]; 8]),
            (1, vec![ids[1]]),
            (1, vec![ids[1]]),
            (0, vec![ids[0]; 2])
        ]
    );
    assert!(
        !model
            .work
            .iter()
            .any(|(_, tokens)| tokens.contains(&ids[2]))
    );
    // Even with its receiver alive, the slow chat gets evicted when its buffer fills.
    assert!(matches!(slow.try_recv(), Ok(Output::Text(_))));
    assert!(
        matches!(slow.try_recv(), Ok(Output::Failed(e)) if e.2.contains("client output buffer full"))
    );
    for (receiver, expected) in [(&mut survivor, "bbbbbb"), (&mut replacement, "dd")] {
        let mut text = String::new();
        loop {
            match receiver
                .try_recv()
                .expect("reply must end with a finish event")
            {
                Output::Text(delta) => text.push_str(&delta),
                Output::Reasoning(_) => panic!("unexpected reasoning delta"),
                Output::Finished { reason, tokens, .. } => {
                    assert_eq!((reason, tokens), ("length", expected.len()));
                    break;
                }
                Output::Failed(error) => panic!("{error:?}"),
            }
        }
        assert_eq!(text, expected);
    }
}

#[test]
fn a_bulk_prefill_round_advances_the_companion_stream_twice() {
    let tokenizer = crate::bonsai_chat_fixture::tokenizer();
    let a = tokenizer.token_to_id("a").unwrap();
    let b = tokenizer.token_to_id("b").unwrap();
    let codec = Codec::Bonsai(rink_bonsai::chat::Codec::new(tokenizer).unwrap());
    let capacity = Arc::new(Semaphore::new(2));
    let (jobs, rx) = mpsc::channel(2);
    let mut receivers = Vec::new();
    for (token, length) in [(a, 1), (b, 768)] {
        let (output, receiver) = mpsc::channel(16);
        jobs.try_send((
            Job {
                id: "bulk".into(),
                settings: Settings::default(),
                prompt: Prompt::new(vec![token; length], 0),
                limit: 6,
                output,
                _permit: capacity.clone().try_acquire_owned().unwrap(),
            },
            oneshot::channel().0,
        ))
        .unwrap();
        receivers.push(receiver);
    }
    drop(jobs);
    let mut model = Echo::default();
    scheduler::run(&mut model, &codec, rx, 2, 192, 512);
    assert_eq!(
        model.work[..4],
        [(0, vec![a]), (0, vec![a]), (0, vec![a]), (1, vec![b; 192])]
    );
    assert_eq!(capacity.available_permits(), 2);
}

#[test]
fn inline_images_use_native_framing_and_reach_the_selected_slot_as_complete_images() {
    let t = crate::chat_fixture::tokenizer();
    let ink = rink_inkling::chat::Codec::new(t).unwrap();
    let native = ink.user_turn("First?", Some(6), Some(0.0), &[]).unwrap();
    let codec = Codec::Inkling(ink);
    let part = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAFEAAAApCAIAAADCnFLNAAAAS0lEQVR4nO3PMQ0AMBADsfAn3TL4NUMsHYBzXrJW/4CZmZmZmZmZmXml/gEzMzMzMzMzM/NK/QNmZmZmZmZmZuaV+gfMzMzMzMx3H6C67Lz1kPYvAAAAAElFTkSuQmCC","detail":"auto"}});
    let first = json!({"role":"user","content":[part,{"type":"text","text":"First?"}]});
    let messages = serde_json::from_value::<Vec<Message>>(json!([first])).unwrap();
    let settings = Settings::default();
    assert_eq!(
        codec.prompt(&messages, &settings, 4096).unwrap().tokens,
        native
    );
    let history = serde_json::from_value::<Vec<Message>>(json!([
        first, {"role":"assistant","content":"Red."},
        {"role":"user","content":[{"type":"text","text":"Again?"},part,part]}
    ]))
    .unwrap();
    let prompt = codec.prompt(&history, &settings, 4096).unwrap();
    let expected: Vec<_> = prompt
        .images
        .iter()
        .map(|im| (0, im.patches.start, 81, 41))
        .collect();
    assert_eq!(expected.len(), 3);
    let (jobs, rx) = mpsc::channel(1);
    let (output, _events) = mpsc::channel(4);
    let (admit, admission) = oneshot::channel();
    jobs.try_send((
        Job {
            id: "test-images".into(),
            prompt,
            settings,
            limit: 1,
            output,
            _permit: Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap(),
        },
        admit,
    ))
    .unwrap();
    drop(jobs);
    let mut model = Echo::default();
    scheduler::run(&mut model, &codec, rx, 1, 2, 2);
    admission.blocking_recv().unwrap().unwrap();
    assert_eq!(model.images, expected);
    assert!(codec.prompt(&messages, &Settings::default(), 5).is_err());
    let bonsai = Codec::Bonsai(
        rink_bonsai::chat::Codec::new(crate::bonsai_chat_fixture::tokenizer()).unwrap(),
    );
    assert!(
        bonsai
            .prompt(&messages, &Settings::default(), 4096)
            .is_err()
    );
    for url in [
        "https://example.org/image.png",
        "data:image/png;base64,!",
        "data:image/jpeg;base64,aGVsbG8=",
    ] {
        let messages = serde_json::from_value::<Vec<Message>>(json!([
            {"role":"user","content":[{"type":"image_url","image_url":{"url":url}}]}
        ]))
        .unwrap();
        assert!(codec.prompt(&messages, &Settings::default(), 4096).is_err());
    }
}
