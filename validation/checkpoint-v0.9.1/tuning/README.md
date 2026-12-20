# Decoder and dictionary follow-up

- [x] Verify saved inputs against the recorded capture hashes and profile decoder stages.
- [x] Compare compatible decode paths against v0.9.0 and 8d62096.
- [x] Evaluate dictionary training and encoding on separate prompts, count all bytes.
- [x] Challenge results with Neon and test failures and compatibility.
- [x] Retain measured improvements and document limitations.

## Results

Both interleaved runs cleared 15% lower paired median restore time versus v0.9.0 for these four hot workloads. The independent minimum-size option also saved space on every capture. Prefer that option when both matter. The external dictionary missed the 5% target.

### Minimum tested LP01, zero percent allowance

The first four rows are run A, the next four run B. Times are milliseconds. Savings use median paired reductions, so can differ from ratios of the displayed medians. All percentages compare with v0.9.0.

| Capture | v0.9.0 | Minimum LP01 | Time saved | CPU saved | File bytes saved |
|---|---:|---:|---:|---:|---:|
| phi-bf16 | 33.72 | 25.57 | 22.6% | 24.4% | 4.32% |
| phi-f16 | 26.10 | 21.54 | 17.8% | 17.7% | 1.85% |
| qwen-bf16 | 3.72 | 2.19 | 41.1% | 41.5% | 13.11% |
| qwen-f16 | 3.24 | 2.22 | 31.5% | 31.5% | 7.70% |
| phi-bf16 | 28.81 | 21.20 | 26.3% | 26.6% | 4.32% |
| phi-f16 | 27.10 | 22.53 | 16.9% | 16.7% | 1.85% |
| qwen-bf16 | 3.73 | 2.15 | 42.8% | 42.2% | 13.11% |
| qwen-f16 | 3.30 | 2.30 | 30.7% | 30.6% | 7.70% |

### Restore planner, two percent allowance

The same two runs compare with the prior development build at 8d62096. The 2% cap is relative to the smallest tested complete LP01. Negative file savings indicate growth. Offline planning cost is a single CLI invocation per run, including process launch and verified file publication.

| Capture | v0.9.0 ms | Previous ms | Tuned ms | Time saved vs v0.9 | CPU saved vs v0.9 | Time saved vs previous | File bytes saved vs v0.9 | Plan ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16 | 33.72 | 31.44 | 25.08 | 26.1% | 26.3% | 19.2% | 2.44% | 1134 |
| phi-f16 | 26.10 | 23.45 | 20.92 | 20.1% | 20.0% | 10.1% | -0.07% | 467 |
| qwen-bf16 | 3.72 | 3.44 | 2.16 | 42.0% | 42.1% | 37.4% | 11.39% | 100 |
| qwen-f16 | 3.24 | 2.84 | 2.12 | 34.4% | 34.7% | 24.9% | 5.90% | 61 |
| phi-bf16 | 28.81 | 26.38 | 20.97 | 26.6% | 26.9% | 20.2% | 2.51% | 697 |
| phi-f16 | 27.10 | 24.48 | 21.99 | 20.5% | 19.6% | 11.4% | -0.07% | 466 |
| qwen-bf16 | 3.73 | 3.47 | 2.14 | 43.2% | 43.2% | 38.1% | 11.42% | 94 |
| qwen-f16 | 3.30 | 2.91 | 2.20 | 34.1% | 34.4% | 24.2% | 5.89% | 60 |

### Dictionary economics

A shared Zstd dictionary trained only on high bytes did not beat independent frames consistently. In the production candidate's size comparison using the existing dictionary, Phi f16 saved 955 bytes per file before the 8192-byte dictionary. Nine comparable files would cover that cost. The other three cases selected zero dictionary tiles and added 32 bytes of framing each. An explicit QD01 still requires the external dictionary. These experiments do not support using dictionaries by default.

### Method

Apple M4, macOS arm64, rustc 1.97.0, release builds, one restore thread, warm files. Qwen2.5 0.5B Instruct and Phi-4 Mini, f16 and bf16. The same eight [pinned inputs](../captures.txt) as the earlier experiment were checked by raw hash and baseline pin. CHANGELOG prompts train dictionaries, README prompts evaluate them. The pre-tuning outputs were reused from the saved evidence archive. Each round randomly orders nine separate processes. Each opens the file and restores all streams into a preallocated destination four times. Every operation is compared with raw KV outside the timer. Discard the first sample for timing and use the median of three per process. Process CPU time uses CLOCK_PROCESS_CPUTIME_ID, elapsed time uses Instant. CPU measurements include the wall timer calls. Each run uses 15 rounds, with seeds 91 and 92. The host was shared. No cold storage, inference, concurrency or tail-latency claim.

[Run A](tuned.jsonl) and [run B](repeat.jsonl) include nanosecond pairs (elapsed, CPU), sizes, plans, receipts and quartiles. Base is the v0.9.0 reader with its fast-sealed file. Control reads that file with the new binary. Old_fast uses the original reader on the new LP01. Prev variants use 8d62096 with its respective outputs. Fast, small and dict use the new reader and plans with 2%, 0% and dictionary plus 0% respectively. All 4320 restores were byte-checked, including warm-ups. The v0.9.0 and prior development CLIs verified the new independent encodings. Only the development versions support QD01.

### Replay

Use a clean macOS checkout including v0.9.0 and 8d62096, with QWEN, PHI and LLAMA set as in the [original replay](../replay.sh). Run `bash validation/checkpoint-v0.9.1/tuning/replay.sh`. Replay regenerates prior outputs when the archive is absent. Timing-dependent choices may differ. Run summary.py and minimum.py with target/tuned.jsonl and target/repeat.jsonl as arguments. These diagnostics use trusted local fixtures only.

The diagnostic profile reports encoded hash, Zstd or raw copy, plane interleave and decoded hash in nanoseconds. The ten-variant probe records file, variant, total payload bytes without framing, encode milliseconds and median decode microseconds including comparison. Variants 0 and 1 are levels 1 and 6. Variants 2–4 flush between planes, then add fast strategy with minimum match 7, then target length 256. Variants 5–7 repeat 2–4 with a shared dictionary. Variants 8 and 9 repeat 2 and 3 with high-only training. Retain variant 3 as one additional option. Variants 4 and 7 were near-raw in size. The short diagnostic timings guided selection only.

### Review and validation

Neon challenged odd-length inputs, staged publication, mixed tags, timing fidelity, context reuse, toolchain support and dictionary accounting. LP01 permits only two-byte words. Opening bounds each raw extent to one MiB and each stream to 64 MiB. The fast path also checks parity. No record depends on preceding records. Tests mix raw, split and predicted records with a deliberately incorrect final digest. Existing Zstd decode helpers cache a context per thread. Encoder::with_context resets the session on each new frame. Candidate timings still use in-memory tile buffers, so the measured end-to-end table takes precedence. The dictionary threshold requires strictly fewer bytes than independent files, excluding exact ties.

The local release-mode suite passed 276 tests including ignored cases. A follow-up test also covered a predictor mixed with raw and split records. The Rust 1.96.0 all-targets, all-features check passed, as did compilation without default features, first-use checks and fuzz harness compilation. Clippy reported existing warnings. Cargo audit used the local advisory database. Across both runs, all 24 final artifacts with a corrupted last byte were rejected and left no output or staging file. Hosted CI, long-running fuzzing and speed validation on other platforms remain outstanding.
