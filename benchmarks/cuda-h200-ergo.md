# Amazon Ergo on eight H200s

Measured December 1, 2026 on a GCP `a3-ultragpu-8g` with eight NVSwitch-connected H200s and NVIDIA driver 595.91.07. Rink revision `cdb68e3` loaded all 64 layers of the published MXFP4 checkpoint. The server used 1,024-token prefill batches, two active slots, a 262,144-token context per slot, and a 524,288-token shared KV pool. [Checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

## Full-model Chat Completions

Each row is one streaming request over loopback on a warmed server. The API reported zero cached prompt tokens and 64 generated tokens in each case. Time to first token includes tokenization, scheduling, GPU prefill, and delivery of the first nonempty reasoning or content delta. Decode rate uses the remaining 63 tokens and wall time through stream completion.

| Prompt tokens | Time to first token | Prompt tokens/s through first token | Decode tokens/s |
| ---: | ---: | ---: | ---: |
| 1,387 | 1.411 s | 983 | 22.9 |
| 5,828 | 4.961 s | 1,175 | 23.0 |
| 30,066 | 26.196 s | 1,148 | 23.1 |

The prompts used the following text generator with `("cedars", 120)`, `("sequoias", 480)`, and `("oaks", 3000)` as inputs. Each request had a single user message, `stream_options.include_usage=true`, and `max_completion_tokens=64`.

```python
def prompt(noun, repeats):
    return (
        f"Archive of the {noun}. "
        + f"The {noun} line the river bank throughout the valley. " * repeats
        + "\nWrite a detailed list of thirty interesting facts about trees."
    )
```

Two overlapping chat requests returned their expected answers via streaming and non-streaming responses. A second 970-token request sharing an orchard description reused 896 cached tokens. The server recorded 111 ms of prefill for the remaining 74 tokens, versus 980 ms for the cold request.

With the default Ergo system prompt and a weather function, the model returned a structured `get_weather({"city":"Paris"})` call. Replaying that call and its tool result produced an answer using the supplied temperature. With a different system prompt, automatic tool choice produced a text reply instead. The public HTTPS endpoint returned 401 without a bearer key and completed an authenticated chat.

## Reproduce the numerical checks

The fixture generator needs Python and NumPy. It writes a small three-layer checkpoint and computes its reference logits independently. The CUDA test checks those logits after prefilling, decoding, and forking a prefix across slots.

```sh
export RINK_ERGO_FIXTURE=/tmp/rink-ergo-reference
python3 models/ergo/tests/reference.py "$RINK_ERGO_FIXTURE"
CUDA_VISIBLE_DEVICES=0 cargo test --release -p rink-ergo --test cuda -- --ignored
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 cargo test --release -p rink-ergo --test cuda -- --ignored
```
