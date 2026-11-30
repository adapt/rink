# A100 paged inference

Measured on November 30, 2026 with an NVIDIA A100-SXM4-40GB, CUDA 12.9 and driver 580.178.04 on a GCP `a2-highgpu-1g`. The runtime revision is `b639566`. The checked-in measurements include individual rates, output token checksums and GPU memory high-water marks. [Raw measurements](a100-paged-kv.json)

## Full-model throughput

Both released checkpoints used FP16 KV, a 262,144-token context, 128-token pages and greedy decoding. Rates are median wall-clock tokens per second across three trials per shape. Each trial prefills a fresh chat and runs 64 decode steps. The checkpoint stays resident between trials.

| Model | Prompt tokens | Prefill tok/s | Decode tok/s | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 128 | 365.8 | 51.9 | 27.3 GiB |
| Inkling 2 Mini | 2,048 | 643.5 | 49.8 | 28.1 GiB |
| Inkling 2 Mini | 8,192 | 578.4 | 47.6 | 28.1 GiB |
| Bonsai 2.5 27B | 128 | 548.1 | 43.2 | 24.5 GiB |
| Bonsai 2.5 27B | 2,048 | 637.5 | 42.2 | 24.5 GiB |
| Bonsai 2.5 27B | 8,192 | 453.7 | 38.2 | 24.5 GiB |

All three CUDA trials produced identical token IDs for each shape. Bonsai matched the Metal benchmark for all 64 output tokens at every length. Inkling matched all 64 tokens at 2,048 and 8,192 prompt tokens. At 128 prompt tokens the first 16 output tokens matched. Replaying those 16 tokens on both GPUs produced a Pearson correlation of 0.99882 over the 200,058 next-token logits. CUDA selected token 100887 (20.6242), ahead of token 1377 (20.5608). Metal selected token 1377 (20.3913), ahead of token 100887 (19.9298).

## Populated 256K attention

The GPU microbenchmark runs one attention layer at native head dimensions with every other physical page owned by another chat. Eight timed pairs alternate direct and paged dispatches after warmup. All output partitions matched bit-for-bit. These timings cover attention on a populated cache. The full-model prompt runs above extend to 8,192 tokens.

| Model | History tokens | Query rows | Direct (ms) | Interleaved (ms) |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 128 | 128 | 0.156 | 0.147 |
| Inkling 2 Mini | 2,048 | 1,024 | 8.476 | 9.043 |
| Inkling 2 Mini | 262,144 | 1 | 3.884 | 3.772 |
| Inkling 2 Mini | 262,144 | 4 | 7.417 | 7.691 |
| Bonsai 2.5 27B | 128 | 1 | 0.020 | 0.024 |
| Bonsai 2.5 27B | 2,048 | 8 | 0.303 | 0.314 |
| Bonsai 2.5 27B | 262,144 | 1 | 4.254 | 4.429 |
| Bonsai 2.5 27B | 262,144 | 4 | 13.018 | 13.473 |

At 262,144 tokens the interleaved timings were within 4.2% of direct addressing for both models and query counts. At 128 tokens the Bonsai cost rose from 0.020 to 0.024 ms.

## Concurrent HTTP chats

Each server loaded one checkpoint with two active slots. The HTTP check compared isolated and overlapping completions, validated stream content and usage, and exercised cancellation, page reuse, queue overload and full-window admission. Each timing below is one pair of overlapping streams with up to 192 output tokens per request.

| Model | Shared KV tokens | Sequential pair (s) | Overlapping pair (s) |
| --- | ---: | ---: | ---: |
| Inkling 2 Mini | 524,288 | 8.00 | 8.00 |
| Bonsai 2.5 27B | 481,152 | 9.22 | 9.33 |

## Reproduce

```sh
cargo build --release --locked -p rink-cli
cargo test --release --workspace --locked -- --include-ignored --test-threads=1
cargo run --release --locked -p rink-cli --example bench_paged_attention
for model in inkling-2-mini bonsai-2.5-27b; do
  target/release/rink bench --model "checkpoints/$model" --context 262144 \
    --prompt-tokens 128,2048,8192 --decode-tokens 64 --repetitions 3
  python3 scripts/check_server.py --model "checkpoints/$model" --timing-trials 1
done
```
