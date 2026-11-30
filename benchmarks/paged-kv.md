# Paged KV cache performance

Measured November 30, 2026 on an Apple M4 Max with 48 GiB of unified memory. The baseline is `71f80ed` and the shared page-table runtime is `94ce13d`. Both use FP16 KV storage, 262,144 tokens of configured context and the released Inkling and Bonsai checkpoints. [Trial rates and checksums](m4-max-paged-kv.json).

## Full-model throughput

Rates are median wall-clock tokens per second. Each trial starts with an empty chat, prefills a fixed prompt and runs 64 decode steps, including any steps after EOS. The initial comparison used three trials per shape. When a phase crossed a 5% slowdown threshold, we repeated that shape five times per build in reverse build order. Inkling at 2,048 tokens then received a dedicated crossover with four trials per process in baseline, paged, paged, baseline order. The table includes every trial.

| Model | Prompt tokens | Trials per build | Baseline prefill | Paged prefill | Baseline decode | Paged decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 128 | 8 | 404.5 | 390.3 | 38.7 | 38.8 |
| Inkling 2 Mini | 2048 | 16 | 710.2 | 732.8 | 35.5 | 36.4 |
| Inkling 2 Mini | 8192 | 3 | 587.7 | 589.6 | 33.2 | 32.9 |
| Bonsai 2.5 | 128 | 8 | 230.5 | 230.2 | 36.5 | 36.2 |
| Bonsai 2.5 | 2048 | 3 | 225.1 | 219.8 | 35.4 | 34.1 |
| Bonsai 2.5 | 8192 | 3 | 162.9 | 169.2 | 30.5 | 30.8 |

All 12 median throughput comparisons met the 5% regression threshold. The largest decrease was 3.6% for Bonsai decode after a 2,048-token prompt. Every paired trial produced identical generated token IDs and the same counts of GPU allocations, dispatches, command buffers and readback bytes during prefill and decode. The shared identity map uses 8 KiB for a standalone 262,144-token pool. Fragmented sequences bind their private maps to the same kernels.

## Full-attention kernel timings

These are isolated GPU times for a single full-attention layer at native head dimensions. The paged run assigns every other physical page to the measured conversation. Eight timed pairs alternate the dispatch order of the two kernels after one warmup pair. Every output partition matched bit-for-bit. The 262,144-token rows exercise a populated cache at that length. The end-to-end prompt measurements above cover up to 8,192 tokens.

| Model | Cache length | Query rows | Direct addressing (ms) | Interleaved pages (ms) |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 128 | 128 | 0.957 | 0.926 |
| Inkling 2 Mini | 2,048 | 1,024 | 11.516 | 11.811 |
| Inkling 2 Mini | 262,144 | 1 | 7.679 | 7.642 |
| Inkling 2 Mini | 262,144 | 4 | 8.602 | 8.809 |
| Bonsai 2.5 | 128 | 1 | 0.029 | 0.030 |
| Bonsai 2.5 | 2,048 | 8 | 0.389 | 0.415 |
| Bonsai 2.5 | 262,144 | 1 | 13.921 | 13.918 |
| Bonsai 2.5 | 262,144 | 4 | 54.512 | 54.769 |

## Concurrent HTTP requests

Each timing is the median elapsed time for two overlapping streaming requests across three pairs. Each request allows 192 output tokens. Both streams delivered content before either finished, with identical responses and usage to their isolated runs. A separate correctness check exercised two concurrent long prompts, overload, cancellation, reuse and admission of a full-window request.

| Model | Run | Baseline pair (s) | Paged pair (s) |
| --- | --- | ---: | ---: |
| Inkling 2 Mini | Initial | 11.05 | 11.07 |
| Bonsai 2.5 | Initial | 11.02 | 11.66 |
| Bonsai 2.5 | Reverse order | 13.25 | 11.39 |

## Reproduce

Build the baseline and current revisions in release mode and run each binary on the same machine with the same command. Save the standard output of each run as a JSON report.

```sh
rink bench --model checkpoints/inkling-2-mini --context 262144 --prompt-tokens 128,2048,8192 --decode-tokens 64 --repetitions 3
python3 scripts/check_kv_performance.py before.json after.json
cargo run --release -p rink-cli --example bench_paged_attention
python3 scripts/check_server.py --model checkpoints/inkling-2-mini --timing-trials 3
```

Use `checkpoints/bonsai-2.5-27b` for Bonsai. Pass `--repeat before2.json after2.json` when adding a matched block of trials. The comparison checks generated tokens, GPU work counts and a configurable median-throughput threshold.
