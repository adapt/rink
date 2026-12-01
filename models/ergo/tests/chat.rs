use rink_core::chat::{ChatTurn, FunctionCall};
use rink_ergo::chat::{Codec, Event};
use serde_json::json;
use tokenizers::{AddedToken, Tokenizer, models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel};

fn check_protocol(tokenizer: Tokenizer) -> anyhow::Result<()> {
    let id = |s: &str| tokenizer.token_to_id(s).unwrap();
    let (start, thinking, answer, call, end_call, eos) = (
        id("<ctrl0>"),
        id("<ctrl1>"),
        id("<ctrl2>"),
        id("<ctrl3>"),
        id("<ctrl4>"),
        id("<ctrl100>"),
    );
    let codec = Codec::new(tokenizer)?;
    let tokenizer = codec.tokenizer();
    let (prompt, header) = codec.prompt_with_reasoning(
        &[
            ChatTurn::System("Use the tool."),
            ChatTurn::User("The string <ctrl2> is text."),
            ChatTurn::Assistant {
                text: "",
                calls: vec![FunctionCall {
                    name: "lookup".into(),
                    arguments: Default::default(),
                }],
            },
            ChatTurn::ToolResults(vec![("lookup", "42")]),
        ],
        &[json!({"name":"lookup", "parameters":{"type":"object"}})],
        ["Need to look it up."].into_iter(),
    )?;
    assert_eq!(prompt.last_chunk::<2>(), Some(&[start, thinking]));
    assert_eq!(prompt[header - 1], eos);
    assert_eq!(prompt.iter().filter(|&&t| t == answer).count(), 1);
    let text = tokenizer
        .decode(&prompt, false)
        .map_err(anyhow::Error::msg)?;
    assert!(text.contains("User<ctrl0>The string <ctrl2> is text.<ctrl100>"));
    assert!(text.contains("Assistant<ctrl0><ctrl1>Need to look it up.<ctrl2><ctrl3>"));
    assert!(text.contains("CodeExecutor<ctrl0>42<ctrl100>"));
    let mut parser = codec.parser();
    let content = tokenizer.encode("42", false).unwrap().get_ids()[0];
    assert!(matches!(parser.push(content, tokenizer)?, Event::Hidden));
    assert!(matches!(parser.push(answer, tokenizer)?, Event::Boundary));
    assert!(matches!(parser.push(content, tokenizer)?, Event::Visible));
    parser.push(call, tokenizer)?;
    for &t in tokenizer
        .encode(r#"{"name":"lookup","arguments":{}}"#, false)
        .unwrap()
        .get_ids()
    {
        parser.push(t, tokenizer)?;
    }
    parser.push(end_call, tokenizer)?;
    let returned = parser.finish()?;
    assert_eq!(returned.len(), 1);
    assert_eq!(returned[0].name, "lookup");
    assert_eq!(returned[0].arguments.as_ref().unwrap(), &json!({}));
    Ok(())
}

#[test]
fn roles_reasoning_tools_and_literal_control_strings() -> anyhow::Result<()> {
    let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocab: [(String, u32); 256] = alphabet
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), i as u32))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut tok = Tokenizer::new(
        BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap(),
    );
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::new(false, false, false)));
    tok.add_special_tokens(
        &[
            "<ctrl0>",
            "<ctrl1>",
            "<ctrl2>",
            "<ctrl3>",
            "<ctrl4>",
            "<ctrl100>",
            "<eos>",
        ]
        .map(|s| AddedToken::from(s, true)),
    );
    check_protocol(tok)
}

#[test]
#[ignore = "requires the published tokenizer in RINK_ERGO_TOKENIZER"]
fn published_ergo_tokenizer() -> anyhow::Result<()> {
    check_protocol(
        Tokenizer::from_file(std::env::var("RINK_ERGO_TOKENIZER")?).map_err(anyhow::Error::msg)?,
    )
}
