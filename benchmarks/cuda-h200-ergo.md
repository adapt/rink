# Amazon Ergo on eight H200s

Measured December 1, 2026 on a GCP `a3-ultragpu-8g` with eight NVSwitch-connected H200s and NVIDIA driver 595.91.07. Rink revision `cdb68e3` loaded all 64 layers of the published MXFP4 checkpoint. The server used 1,024-token prefill batches, two active slots, a 262,144-token context per slot, and a 524,288-token shared KV pool. [Checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

## CUDA tuning on the full checkpoint

Rink `62c953d` repacks the MXFP4 expert weights once at load, reuses fragments across larger tensor-core tiles during prefill, and replays rank-local CUDA graphs during decode. Each decode uploads the selected slot’s position, current page table, and KV addresses. NCCL reductions run between the graphs.

Before and after the restart, the eight-H200 service ran the same three streaming requests over loopback. Each request returned 64 output tokens and reported zero cached prompt tokens. For this comparison, prepend `Independent December measurement. ` to the prompts generated below. Each row is one observation per release.

| Prompt tokens | First token before | First token after | Prompt tokens/s before → after¹ | Decode tokens/s before → after |
| ---: | ---: | ---: | ---: | ---: |
| 1,391 | 1.377 s | 1.016 s | 1,010 → 1,370 | 19.1 → 39.6 |
| 5,832 | 4.884 s | 2.864 s | 1,194 → 2,036 | 19.0 → 39.4 |
| 30,070 | 26.070 s | 14.255 s | 1,153 → 2,110 | 22.9 → 38.0 |

¹ Prompt throughput includes the entire time to the first nonempty streamed delta. Decode throughput uses the following 63 tokens. The server retained two 262,144-token slots and a 524,288-token shared KV pool. A repeated-prefix request reused 896 of 970 tokens.

The one- and eight-GPU fixture checks exercised prefix forks, interleaved decoding across a page boundary, and graph reuse after replacing the KV pool. Interleaved and isolated decoding with the same chunk boundaries produced identical logits. On an additional reversed synthetic sequence, the old and new single-GPU releases also produced identical logits in both tested chunking patterns. Its token-at-a-time suffix differed from the NumPy oracle by 0.216 RMS on both releases, with the same greedy token on all three.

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
