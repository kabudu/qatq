# Independent validation of the living checkpoint store

- [x] Neon challenge of the experimental design
- [x] Hosted Linux x86 and Arm, macOS, Windows, independent oracle and CLI
- [x] Verify cold data with mincore and process disk accounting
- [x] Validate Qwen, full Phi-4 Mini and untuned SmolLM2 on CPU
- [x] Challenge results with Neon and rerun any affected controls

Compare the cost to resume one greedy step at four decoder workers. Hold model and runtime metadata warm, require exact cache bytes and finite, bit-identical logits. Check both single-file and four-shard v0.8.0 PB01, LG01 eager and progressive, raw file and resident raw. Separate reset and template import from timed payload load. Treat OS cache eviction and physical device cache as distinct. Do not change defaults or publish a release.

## Method

The release candidate at 29d8a47 and v0.8.0 at 6a7e584 were compiled as separate optimized Rust libraries. A test-only CPU adapter drives the same llama.cpp build as the [initial evaluation](../README.md) on a 24 GiB Apple M4 with four performance cores. A prefix from the project documentation feeds one fresh prefill per process. All layers and K,V heads are included with f16 KV and Flash Attention. Each process generates its own uninterrupted reference. It validates sequence and tensor geometry, verifies the exact bytes of every compressed representation, and compares every output logit bit for bit against a finite reference after each step. A failed check aborts the fixture.

| Model | Layers | Tokens | Heads × width | KV bytes |
|---|---:|---:|---:|---:|
| Qwen2.5 0.5B Q4_K_M | 24 | 1,024 | 2 × 64 | 12 MiB |
| Phi-4 Mini Q4_K_M | 32 | 512 | 8 × 128 | 64 MiB |
| SmolLM2 135M Instruct Q4_K_M | 30 | 1,024 | 3 × 64 | 22.5 MiB |

SmolLM2 is the held-out model. The earlier Phi tuning samples were slices of two layers. This test uses all 32 layers, a new CPU capture and the same prompt source. Only the checkpoint data pages vary between cold and warm measurements. Model weights, directory metadata, the store lock and process are warm. There is no GPU, network or model-start time in this comparison.

Each model runs in three separate processes in rotating order. The first round is excluded in each process. Fourteen subsequent rounds rotate all seven arms in both directions. A warm and a cold observation of the same arm have six intervening operations. Resident raw has no file, so its two labels are repeat controls. Report medians and nearest-rank p95 over 42 observations per cell. Matched wins compare observations in the same process, round and cache condition. The process range compares within-process medians. Observations on one machine are correlated.

Each arm resets its runtime context and installs an empty KV template outside the timed interval. Start timing before opening the checkpoint or starting decoder workers. Stop after the resumed greedy step, full logit comparison, token selection and worker joins. The four PB01 files are split at layer boundaries. Both sharded PB01 and LG01 create fresh decoder threads inside the timer. The pipeline can use four decode workers concurrently with four runtime threads. This comparison includes scheduling, file layout and parallelism. Compare eager LG01 with progressive LG01 to isolate the effect of overlapping layer consumption. Compare progressive LG01 to four shards to assess the alternative deployable paths. Raw file and resident raw have no cryptographic verification.

Cold runs invalidate file-backed pages using macOS msync on the fixture files only. Each warm pass reads those files in advance. The benchmark checks mincore before and after every run. A cold run requires zero resident pages before access, full residency after and a process disk-read counter increase at least as large as the logical bytes. Counters include unrelated process reads. The manifest is g-<digest> and all payload and index objects use b-<digest>. The benchmark includes these files in residency and byte counts. Eager and progressive use separate stores with the same pin. No SSD controller caches are flushed. Logical file sizes exclude external trust pins, empty lock files and filesystem overhead.

## Replay and scope

Use the [parent CPU source snapshot](../README.md#replay) under target/llama and set MODEL and PHI to the Qwen and Phi GGUFs. Place [SmolLM2 Q4_K_M at revision 09816ac](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf) at target/smol.gguf. The harness checks model and prompt digests. Use an isolated target tree. From the repository root run `bash validation/checkpoint-v0.9.0/living/validation/replay.sh`. The adapter is macOS-specific test code for this pinned host layout, with 16 KiB pages, direct CPU tensor access and fail-stop FFI checks. It does not ship a runtime plugin. Reproduce the summary alone with `python3 validation/checkpoint-v0.9.0/living/validation/report.py`.

The CSV columns give model, process seed, round, arm, cold condition, elapsed microseconds, greedy output token, resident pages before and after, process disk bytes read and logical file bytes. Arm order is 0 standalone PB01, 1 eager LG01, 2 progressive LG01, 3 progressive automatic LG01, 4 unverified raw file, 5 four PB01 shards and 6 resident raw. Do not compare absolute times directly to the initial warm evaluation because reset is now outside the timed interval.

## Review log

Antigravity Neon challenged geometry assumptions, K/V sharding and reset overhead. The adapter verifies the sequence header, every row size and the host buffers. Shards split only at layer boundaries. An initial diagnostic sweep also revealed run-to-run Phi tail spikes. Neon identified the signed tokenizer check and carryover between adjacent cache conditions. The final harness checks the tokenizer result before casting, separates passes and uses independently written eager and progressive stores. Neon's concern about omitted manifest data was checked against the implementation. LG01 g- files are the manifests. The benchmark asserts one per store and checks every b- and g- file. Both LG01 and sharded PB01 spawn scoped decoder workers in the timed interval.

## Results

All 1,890 resumed steps matched their uninterrupted reference, including 126 warm-ups. Of the 1,764 measured steps, 756 file-backed cold reads started with no data pages resident and 756 warm reads started with all pages resident. The remaining 252 steps used resident raw bytes. Every measured cold disk counter increase matched the sum of file lengths rounded individually to 4 KiB, and every measured warm increase was zero. The harness checks 16 KiB VM pages independently. See verified.txt for the model and tensor digests, logical sizes, rounded sizes, page counts and tokenizer output lengths. The first diagnostic and final runs had identical tensor hashes.

Median payload-to-token time in milliseconds. The last column is the ratio of four-shard v0.8.0 time to progressive LG01 time.

| Model | Cache | One PB01 | Four PB01 | LG01 eager | LG01 progressive | Raw file | Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Warm | 35.30 | 19.66 | 18.03 | 16.73 | 14.47 | 1.18× |
| Qwen | Cold | 38.14 | 23.08 | 26.84 | 21.34 | 16.94 | 1.08× |
| Phi | Warm | 175.17 | 92.95 | 80.03 | 68.27 | 65.15 | 1.36× |
| Phi | Cold | 187.34 | 106.19 | 108.00 | 77.17 | 78.10 | 1.38× |
| SmolLM2 | Warm | 51.68 | 22.90 | 19.95 | 16.29 | 12.38 | 1.41× |
| SmolLM2 | Cold | 57.62 | 28.80 | 37.72 | 28.30 | 17.20 | 1.02× |

Keep LG01 opt-in. The 2× target failed against four shards in every condition. Cold SmolLM2 won only 25/42 matched rounds, with individual process ratios on either side of parity. Cold p95 increased from 61.90 to 75.19 ms on SmolLM2. Warm Qwen p95 increased from 32.82 to 48.03 ms. The machine was shared, stall attribution is unresolved and tails are noisy. Cold Phi won against unverified raw in 23/42 rounds, insufficient to establish superiority. No single model establishes a general result.

Compared with standalone PB01, fast LG01 saved 2.39% on Qwen and 2.30% on Phi, and grew 0.63% on SmolLM2. Automatic encoding saved 3.23% and 2.62% respectively, and grew 0.19% on SmolLM2. These comparisons include a 32-byte pin per artifact. The earlier 15% storage goal did not generalize. See summary.txt for automatic timings, all p95 values and process sensitivity.

The release review also challenged queue memory accounting, timed policy stability and collection limits. The documented 128 MiB cap includes both K and V, excluding scratch and retained consumer buffers. Added boundary tests and a reduced-limit test for the same fail-closed marking path used by garbage collection. The lock test now requires the specific cross-process conflict diagnostic. These follow-up changes affect tests, collection-limit plumbing and lock errors only. The benchmarked decode and inference paths are unchanged.

Neon's final assessment recommended holding general release and keeping both progressive and automatic paths experimental. The principal open questions are whether reducing file fan-out helps cold reads, and whether a fixed total compute budget can reduce long-tail contention.
