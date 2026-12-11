# Qwen4-35B-A3B on Apple M4 Max

Rink ran the official checkpoint on a 40-core M4 Max with 48 GiB of unified memory and macOS 27.2.1. Both builds used the same group-64 affine 4-bit language projections, FP16 attention cache and FP32 recurrent state. The first native build used one SIMD group per projection row and a 32-token prefill batch. The optimized build uses 512-token batches, groups prompt tokens routed to the same expert, and parallelizes narrow decode projections and normalization. [Checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) · [Raw trials, token IDs and reference comparison](m4-max-qwen4.json)

| Prompt tokens | Initial prefill, tok/s | Optimized prefill, tok/s | Initial decode, tok/s | Optimized decode, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 231.0 | 459.0 | 66.5 | 112.1 |
| 128 | 233.5 | 750.1 | 66.4 | 110.5 |
| 512 | 233.0 | 966.0 | 66.2 | 105.3 |
| 2,056 | — | 923.2 | — | 100.1 |

Each entry is the median of three wall-clock trials, with 4,096 tokens of reserved context, four warmup steps and 64 greedy decode steps per trial. The benchmark repeats its standard text to reach each prompt length. Both builds generated the same 64 token IDs in every paired trial. The 2,056-token prompt exercises the sparse block selector beyond its 2,048-token budget. The optimized prefill and decode phases made zero Metal allocations. Each decode step read four bytes back to the host.

Preparing the 18.09 GiB projection file is a one-time operation. The initial benchmark packed weights from the BF16 shards during its 97.9-second load. The final benchmark loaded the prepared weights in 4.6 seconds and reported 18.95 GiB of Metal allocations. Startup depends on the filesystem cache. The 41 GB n-gram table and the text embeddings are file-backed. The vision encoder loads on the first image.

A second prompt asked the model to summarize the first 480 tokens of the project README. With chat formatting it contained 514 tokens. The first pass measured 368 tok/s prefill and 97 tok/s decode. Repeating the prompt after resetting the model produced 915 and 116 tok/s. File pages can stay resident between passes.

## Correctness

An independent NumPy implementation read the original BF16 shards, applied the same 4-bit quantization, and computed all 248,320 logits after three teacher-forced tokens. Metal and NumPy both predicted token 3296. The largest absolute logit difference was 0.00124, with an RMS difference of 0.000097. This check measures agreement for the quantized model. The hardware tests also cover routes and partial matrix tiles, recurrence, sparse attention selection and its incomplete final block, and the vision projection. Concurrent HTTP requests returned `4` for a streamed arithmetic question and `red` for the center square of a supplied PNG. [Reference implementation](../models/qwen4/tests/reference.py) · [Checkpoint regression](../models/qwen4/tests/checkpoint.rs)

## Reproduce

```sh
model=checkpoints/Qwen4-35B-A3B-original
cargo build --release --locked -p rink-cli
target/release/rink prepare --model "$model"
target/release/rink bench --model "$model" --context 4096 \
  --prompt-tokens 32,128,512,2056 --decode-tokens 64 --repetitions 3
cargo test -p rink-qwen4 --lib -- --ignored
QWEN4_CHECKPOINT="$PWD/$model" cargo test --release -p rink-qwen4 --test checkpoint -- --ignored
```
