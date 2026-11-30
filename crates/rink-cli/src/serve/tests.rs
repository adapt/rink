use super::*;
use rink_core::AutoregressiveModel;

#[test]
fn text_history_uses_native_framing_and_accepts_text_parts() {
    let history = json!([
        {"role":"system","content":"Rules"},
        {"role":"user","content":[{"type":"text","text":"Hi"},{"type":"text","text":"!"}]},
        {"role":"assistant","content":"Hello"},
        {"role":"user","content":"Next"}
    ]);
    let messages: Vec<TextMessage> = serde_json::from_value(history).unwrap();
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
        codec.prompt(&messages).unwrap(),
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
        codec.prompt(&messages).unwrap(),
        crate::bonsai_chat_fixture::wire(&bonsai, expected)
    );
    assert!(
        serde_json::from_value::<TextMessage>(json!({
            "role":"user","content":[{"type":"image_url","image_url":{"url":"example"}}]
        }))
        .is_err()
    );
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
            prompt: vec![token],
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
    let enqueue = |token: u32, prompt_len, limit, buffer| {
        let (output, receiver) = mpsc::channel(buffer);
        jobs.try_send((
            Job {
                prompt: vec![token; prompt_len],
                limit,
                output,
                _permit: capacity.clone().try_acquire_owned().unwrap(),
            },
            oneshot::channel().0,
        ))
        .unwrap();
        receiver
    };
    let mut slow = enqueue(ids[0], 5, 99, 1);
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
            (0, vec![ids[0]; 2]),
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
    assert!(slow.try_recv().is_err());
    for (receiver, expected) in [(&mut survivor, "bbbbbb"), (&mut replacement, "dd")] {
        let mut text = String::new();
        loop {
            match receiver
                .try_recv()
                .expect("reply must end with a finish event")
            {
                Output::Text(delta) => text.push_str(&delta),
                Output::Finished { reason, tokens } => {
                    assert_eq!((reason, tokens), ("length", expected.len()));
                    break;
                }
                Output::Failed(error) => panic!("{error}"),
            }
        }
        assert_eq!(text, expected);
    }
}
