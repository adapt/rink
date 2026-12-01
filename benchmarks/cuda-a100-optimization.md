# CUDA inference on an NVIDIA A100

On November 30, 2026, we compared `ebcc0ee` with `a1ae432` on the same GCP `a2-highgpu-1g` with an A100-SXM4-40GB, driver 580.178.04 and CUDA 12.9. Both binaries used the released checkpoints, FP16 KV and 128-token pages. [Individual trials and output checksums](a100-optimized.json)

## Full-model throughput

Each trial starts a fresh chat with a 262,144-token context, processes the specified prompt and runs 64 greedy decode steps. Rates are median wall-clock tokens per second from three trials per shape. Each model remains loaded across its trials. Inkling uses its default 1,024-token prefill batch and Bonsai uses 512.

| Model | Prompt tokens | Prefill tok/s, before → after | Change | Decode tok/s, before → after | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 128 | 366.2 → 478.6 | +30.7% | 52.7 → 56.8 | +7.8% |
| Inkling 2 Mini | 2,048 | 643.7 → 782.2 | +21.5% | 50.4 → 54.1 | +7.3% |
| Inkling 2 Mini | 8,192 | 578.5 → 688.1 | +18.9% | 48.2 → 50.9 | +5.7% |
| Bonsai 2.5 27B | 128 | 548.1 → 808.8 | +47.6% | 43.3 → 49.8 | +15.0% |
| Bonsai 2.5 27B | 2,048 | 637.3 → 835.7 | +31.1% | 42.3 → 48.5 | +14.7% |
| Bonsai 2.5 27B | 8,192 | 453.6 → 650.4 | +43.4% | 38.2 → 44.0 | +15.2% |

All 1,152 generated token IDs matched the baseline across the 18 paired trials. A separate fixed-token replay compared every next-token logit after each of five prompt chunks and five subsequent decode steps per model. All 4,483,780 FP32 logit values matched bit-for-bit. The chunks contained 1, 31, 128, 1,024 and 3,072 tokens in one continuous chat, ending at position 4,261. The token ID at zero-based prompt position `i` was `100 + (73 * i) % 997` using the absolute position in the chat. Each decode step supplied token 1,377.

The highest sampled device memory use across these single-chat trials was 28.06 → 28.08 GiB for Inkling and 24.46 → 24.48 GiB for Bonsai. The allocator recorded zero new device buffers during timed decode in both revisions.

Inkling's two CUDA kernel libraries took 15.87 → 16.33 seconds to compile, load and resolve with a separate empty driver cache per revision. A second process with the populated cache took 0.333 → 0.345 seconds. These measurements exclude checkpoint loading.

## Populated 256K attention

These CUDA-event timings cover the attention partition kernel for a 262,144-token history. Two simulated chats own alternating physical pages. The benchmark rotates through direct addressing, the new paged kernel and the prior paged kernel. Each timed result is the median of eight runs after warmup. Every output partition matched bit-for-bit across all three paths. The full-model throughput table above measures prompts through 8,192 tokens.

| Model | Query rows | Prior paged (ms) | Optimized paged (ms) | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 1 | 3.375 | 2.731 | 19.1% |
| Bonsai 2.5 27B | 1 | 3.541 | 2.481 | 29.9% |
| Bonsai 2.5 27B | 4 | 13.474 | 8.519 | 36.8% |

For a single query against 256K history, interleaved pages were within 1% of direct addressing on both models. The shortest Bonsai case measured 0.016 ms direct and 0.019 ms with interleaved pages.

## OpenAI-compatible HTTP service

Both revisions served Inkling on loopback with two active slots, a 262,144-token context per chat and a shared 524,288-token KV pool. Each entry is median end-to-end request time for the last three of four consecutive identical requests. The comparison includes prompt processing, generation and returning the complete JSON response. Choices and token usage matched for all 16 pairs.

| Prompt tokens | Completion tokens | Prior (s) | Optimized (s) |
| ---: | ---: | ---: | ---: |
| 126 | 1 | 0.576 | 0.525 |
| 2,114 | 1 | 3.565 | 2.986 |
| 8,414 | 1 | 15.113 | 12.742 |
| 27 | 192 | 3.763 | 3.441 |

For the one-token cases, the user message repeated `Explain how a computer processes information. ` 16, 300 or 1,200 times. The 192-token case used `Repeat the word violet separated by spaces. Keep going until cut off.` Each request contained one user message and set `max_completion_tokens` to the requested length. Separate streaming tests on both checkpoints exercised overlapping chats, history, overload, cancellation, page reuse and admission at the full context limit.

One pair of Inkling streams finished in 7.28 seconds sequentially and 7.31 seconds concurrently. For Bonsai, the pair took 7.92 seconds sequentially and 8.05 seconds concurrently. Both requests made progress during the overlapping runs. Aggregate throughput was similar to serving the pair in sequence.

## Runtime changes

Bonsai loads symmetric ternary projection weights into an equally sized tensor-core layout. Prompt and decode kernels read that layout directly. Inkling reuses BF16 input tiles and NVFP4 expert tables during prefill and uses vector loads for the native decode projections. Long-context attention shares cached keys and values across query heads. CUDA graphs replay single-token work and update arguments, launch geometry and buffer addresses before each submission. Interactive chat and HTTP serving both call the same model code.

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

## Cold prompts and prefix reuse

We measured Inkling 2 Mini on the A100 above with two active slots, a 262,144-token context per chat and a 524,288-token shared KV pool. The baseline was `ff5975b`. The throughput rows use the kernels from `c01b8af`. The HTTP rows compare the baseline with deployed revision `34af47e` using synthetic requests over loopback. Each cold request reported zero cached tokens.

| Measurement | Before | After |
| --- | ---: | ---: |
| Cold prefill, 2,048 tokens | 782 tokens/s | 1,586 tokens/s |
| Cold prefill, 8,192 tokens | 688 tokens/s | 1,416 tokens/s |
| Cold 12,586-token prompt, through one generated token | 18.98 s | 9.51 s |
| Same request with 12,544 cached tokens | 0.38 s | 0.35 s |
| Two distinct cold 2,064-token prompts, through both responses | 18.48 s | 3.09 s |
| First visible text for a cold 14,881-token prompt with 15 tool declarations | 25.59 s | 12.85 s |
| First visible text on repeat, with 14,848 cached tokens | 0.89 s | 0.83 s |

The throughput rows use `rink bench` with a warm model and a reset sequence, one baseline trial and the mean of two optimized trials. Each HTTP measurement is a single observation. Both builds generated the same greeting for the tool-bearing request. The ten fixed-token replay checkpoints described above selected the same next token. The Tensor Core prefill changes FP32 reduction order, and individual logit values differed.

With `34af47e`, a cold 2,064-token request arriving while a second chat streamed a 192-token reply completed in 8.81 seconds, down from 10.44 seconds at `ff5975b`. The streaming reply’s 95th-percentile gap between visible chunks fell from 163 to 140 milliseconds. Both servers used the default 32-token scheduling quantum.

## Inkling prefill with shared KV tiles and cuBLAS

On the same 40 GB A100, we compared `1f7c1bc` with `7d3eed6` using the released Inkling 2 Mini checkpoint, a 262,144-token context, 128-token FP16 KV pages and the default 1,024-token prefill batch. The table reports median cold prefill wall time from two trials per shape, except for one 65,536-token baseline trial. We reset the sequence between trials and excluded checkpoint loading and subsequent decode from the timings.

| Prompt tokens | Before | After | Throughput before → after | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1.31 s | 0.97 s | 1,562 → 2,112 tokens/s | 1.35× |
| 8,192 | 5.78 s | 3.97 s | 1,417 → 2,062 tokens/s | 1.46× |
| 32,768 | 31.31 s | 18.41 s | 1,047 → 1,780 tokens/s | 1.70× |
| 65,536 | 87.58 s | 44.59 s | 748 → 1,470 tokens/s | 1.96× |

The paged kernel loads one physical KV tile for up to 64 queries. Dense projections batch three BF16 activation components into one cuBLAS matrix multiply with FP32 output. The routed projections reuse the packed activation components across expert tiles. Peak sampled device memory during the single-chat trials was 28.03 GiB before and 28.09 GiB after.

We also ran the same requests over loopback with two serving slots and a 524,288-token shared KV pool. Each HTTP row is one observation per build.

| Serving measurement | Before | After |
| --- | ---: | ---: |
| First visible text, cold 14,881-token prompt with 15 tool definitions | 12.83 s | 8.74 s |
| First visible text on repeat, 14,848 cached tokens | 0.83 s | 0.75 s |
| Cold 2,064-token request while a second chat streamed | 8.86 s | 4.29 s |
| Streaming chat's 95th-percentile gap between visible chunks | 140 ms | 71 ms |

Both builds returned the same greeting for the tool-bearing prompt and the same first four greedy token IDs at all four benchmark lengths. The optimized build returned bit-identical FP32 logits across two independent fixed-token replays. All ten greedy decisions matched the recorded `c01b8af` reference replay. The same replay on `1f7c1bc` stopped at position 162 with non-finite logits in two runs. Individual logits differ from the complete reference because the Tensor Core reductions have a different accumulation order.

To reproduce the cold prefill measurements on a loaded checkpoint, run

```sh
target/release/rink bench --model checkpoints/inkling-2-mini --context 262144 \
  --prompt-tokens 2048,8192,32768,65536 --decode-tokens 8 --repetitions 2
```

## Inkling expert weight loading on the A100

In a 2,048-token cold prefill, the baseline spent 342 ms in the NVFP4 expert up projections and 174 ms in the down projections. Each warp now reads consecutive compressed weight groups and unpacks them directly into its Tensor Core registers. Eight lanes load one activation row and reuse its routed address throughout the projection. The controller also reads its two gate matrices directly into registers. For batches of at least 128 tokens, each CUDA block computes a token's residual-block scores once and writes all its output channels.

We compared `f46e491` and `d071bcf` on a single 40 GB A100 with a 262,144-token context. Each entry is the median of two full-checkpoint cold-prefill trials with eight subsequent greedy decode steps. The timing excludes checkpoint loading and decode. The model used 1,024-token prefill batches and 128-token paged KV throughout.

| Prompt tokens | Before | After | Throughput before → after |
| ---: | ---: | ---: | ---: |
| 2,048 | 0.97 s | 0.85 s | 2,109 → 2,416 tokens/s |
| 8,192 | 3.97 s | 3.46 s | 2,062 → 2,366 tokens/s |
| 32,768 | 18.41 s | 16.40 s | 1,780 → 1,998 tokens/s |

All eight greedy token IDs matched at each length. All 2,000,580 FP32 logits matched the recorded `7d3eed6` text replay bit for bit across the ten checkpoints described above. Peak device allocation was 28.09 GiB on both builds.

The HTTP comparison used two serving slots and a shared 524,288-token KV pool. Each row is one loopback observation per build. The responses, finish reasons, tool calls and token counts matched.

| Serving measurement | Before | After |
| --- | ---: | ---: |
| First visible text, cold 14,881-token prompt with 15 tools | 8.87 s | 7.68 s |
| First visible text on repeat, 14,848 cached tokens | 0.85 s | 0.74 s |
| Cold 2,064-token request while a second chat streamed | 4.27 s | 3.93 s |
| Streaming chat's 95th-percentile gap between visible chunks | 70 ms | 62 ms |

Both servers used the default 32-token prefill chunk while another chat decoded. In a separate trial with `--prefill-chunk 64`, the optimized server completed the overlapping prompt in 2.49 s and the streaming chat's 95th-percentile gap was 71 ms.
