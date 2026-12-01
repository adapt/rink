# Amazon Ergo on eight H200s

Measured December 1, 2026 on a GCP `a3-ultragpu-8g` with eight NVSwitch-connected H200s and NVIDIA driver 595.91.07. Rink revision `cdb68e3` loaded all 64 layers of the published MXFP4 checkpoint. The server used 1,024-token prefill batches, two active slots, a 262,144-token context per slot, and a 524,288-token shared KV pool. [Checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/5700ec7df58ec686f71aff5705e640c03aa530f9)

## Cold prompts and concurrent decode

On the same eight H200s, `9809cbd` used 4,096-token idle prefill batches and up to 192 prompt tokens between pairs of decode steps when another request was streaming. The baseline was `62c953d`. Both runs used the full checkpoint, two 262,144-token slots and 524,288 shared KV tokens.

| Prompt tokens | First token before | First token after | Prompt tok/s before | Prompt tok/s after | Decode tok/s before | Decode tok/s after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,394 | 0.990 s | 0.567 s | 1,409 | 2,461 | 39.6 | 52.8 |
| 5,835 | 2.810 s | 1.552 s | 2,077 | 3,760 | 39.5 | 52.4 |
| 30,075 | 14.250 s | 8.128 s | 2,111 | 3,700 | 38.1 | 50.7 |

Each row covers two loopback streaming requests per release, each with 96 generated tokens and zero cached tokens. Time to first token is the mean time to the first nonempty content or reasoning delta. Prompt throughput divides the prompt length by this time. Decode throughput is the mean rate for the following 95 tokens. These runs used the text generator below with each prompt prefixed by `Quarry trial {run} {shape}. `, for run 0 or 1 and shape `medium`, `long` or `long_context`.

With another chat already generating, a cold 17,571-token prompt reached its first output in **15.70 s**, down from 71.87 s (4.6×). The existing chat delivered 11.9 nonempty deltas/s during that prefill, up from 7.7. The p95 gap between deltas went from 134 to 151 ms, and the longest gap fell from 298 to 186 ms. Once both chats were decoding, the new request generated 26.0 tokens/s, up from 19.7. This was one overlap run per release, starting the second request after the companion stream produced its first delta.

Ergo packs routed activations once for reuse by the expert projection tiles. Decode replays per-GPU graphs and uses direct peer reductions on supported NVLink topologies. Global attention continues to use the page table. Prefix snapshots copy only the live sliding window, and serving reuses each slot’s private KV allocation between requests. A 7,059-token follow-up restored 7,040 tokens after its sliding-window ring had wrapped.

The CUDA fixture passed its independent reference-logit and greedy-token checks on one and eight GPUs. Slot interleaving, release and reuse, prefix forks and pool replacement were also checked. Floating-point reduction order changed, and generated text in the throughput runs differed across releases. The deployed service passed concurrent streaming and non-streaming chats, a weather tool call and its result, bearer authentication, and a public HTTPS completion through Cloudflare.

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
