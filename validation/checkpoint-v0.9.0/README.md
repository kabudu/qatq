# QATQ collective checkpoint evaluation

## Prior art and scope

Read the [novelty audit](AUDIT.md) and [usage and trust contract](../../docs/CHECKPOINT_V0_9.md). This evaluates a local collection codec. The results do not cover runtime import, generation, networks, disks, GPU restore or service latency.

## Inputs

Apple M4, 24 GiB, Rust 1.97.0, Cargo release, llama.cpp b8640 via Homebrew, Metal Flash Attention, Phi-4 Mini Instruct Q4_K_M. The GGUF SHA-256 is in extract.py. A fresh 512-token context per session produced separate f16 and bf16 sequence files. Each sample is 4 MiB combining K and V at layers 0 and 15. Verify all 44 extracted hashes in inputs.txt. This tests one model, two layers and one document corpus.

- Related uses sessions 0, 2, 3, 4. Sixteen adds 5 and 11–21. All share the first 384 tokens, then take distinct 128-token tails from the same tokenised corpus.
- Different uses disjoint 512-token windows 6–9 from that corpus. These are a control for low overlap. They do not represent unrelated models.
- Repeat uses 0, 1, 0, 1. Session 1 was freshly prefetched and byte-identical to 0.
- Sparse mutates three copies of 0 with reproducible pseudorandom XOR edits on approximately 1/128 bytes. This artificial stress case is the only workload showing 73–74% savings.
- Session 10 is held out for training. The timed trained path includes building the profile. Storage includes every embedded table, header, alignment byte and one 32-byte pin per artifact.

## Matched results

Time is median milliseconds to verified owned buffers. CL01 here is the untrained setting. Each arm has up to four worker threads. Size change compares the entire collection to one PB01 base and dependent PB01 bundles from v0.8.0 (6a7e584). The PB01 arm opens its base once and shares it across worker threads. The CL01 arm opens one authenticated index and runs restore_many. Both start with resident file bytes. Full output construction and verification are timed. Every returned byte is compared with the source outside the timer. Timings exclude loading files, tokenisation, training sample acquisition and verification by llama.cpp.

| Family | Dtype | PB01 ms | CL01 ms | Speedup | CL01 size change | Trained ms | Trained size change |
|---|---|---:|---:|---:|---:|---:|---:|
| Four related | f16 | 7.066 | 2.692 | 2.625× | -3.587% | 6.233 | -4.628% |
| Four related | bf16 | 7.583 | 2.602 | 2.914× | -3.355% | 6.385 | -6.327% |
| Sixteen related | f16 | 23.842 | 7.314 | 3.260× | -8.078% | 15.804 | -9.230% |
| Sixteen related | bf16 | 25.668 | 7.281 | 3.525× | -7.692% | 15.856 | -10.658% |
| Four different | f16 | 8.413 | 5.299 | 1.588× | -3.449% | 12.651 | -4.730% |
| Four different | bf16 | 8.482 | 5.361 | 1.582× | -5.041% | 12.500 | -8.119% |

The four-way latency and sixteen-way throughput targets passed in memory. The 30–50% related storage target failed. The 5% lower bound on different prompts held only for bf16. On repeats plain collections grew by 1.55% f16 and 1.15% bf16. Trained encoding is optional because of higher CPU cost and worse restore time than PB01 on disjoint prompts. Retain PB01 when appropriate.

Across the four related requests the planner scheduled 112 payloads for 256 logical tile references. Sixteen required 304 for 1,024. The 48 common prefix tiles are each visited once, saving 75% and 93.75% of common tile visits relative to independent decoding of the same CL01 records. The overall reductions are 56.25% and 70.31%. These are logical tile counts, not measured PB01 physical I/O savings. No XOR prediction won on four related sessions. The conventional codec and deduplication account for most of that gain. See mix.txt.

## Replay and limits

Use a clean checkout with git history. Set MODEL to the matching local GGUF. capture.sh requires Apple Silicon Homebrew and Xcode tools. The original runs generated sessions 0–10 and 11–21 in two processes. Check hashes before comparing. Build in an isolated target directory so both versioned release libraries are unambiguous. From the repository root run:

```sh
set -eu
E=validation/checkpoint-v0.9.0
bash "$E"/capture.sh
python3 "$E"/extract.py | cmp - "$E"/inputs.txt
mkdir target/v080-src
git archive v0.8.0 | tar xf - -C target/v080-src
CARGO_TARGET_DIR="$PWD/target" cargo build --release --locked --manifest-path target/v080-src/Cargo.toml --lib --bin qatq
cp target/release/libqatq.rlib target/libbaseline.rlib
export BASE=target/libbaseline.rlib
cargo build --release --locked --lib
export SHA=$(find target/release/deps -name 'libsha2-*.rlib' | head -1)
bash "$E"/benchmark.sh
python3 "$E"/ops.py
rustc -O --edition 2024 "$E"/limits.rs --extern qatq=target/release/libqatq.rlib -L dependency=target/release/deps -o target/limits
/usr/bin/time -l target/limits
```

Five separate processes each warm all arms, then randomise arm order for five matched rounds. One additional timed encode per process follows the restores. Only five encode timings are available per arm. Treat those as exploratory. report.py resamples processes and rounds 3,000 times for paired median differences. This small sample cannot establish tails or fleet-wide effects. run*.csv columns are process, dtype, case, round or encode, arm (0 PB01, 1 plain, 2 trained), bytes and microseconds. Reanalyse recorded data with `python3 report.py` from this directory. The scalar subdirectory retains the earlier single-state profile screen, superseded by four interleaved states.

operations.csv records secondary checks after each workload, with no archive-open time. Columns are marker, process, dtype, case, round, caller-owned restore microseconds, 2 KiB range microseconds, scheduled blocks and bytes, two diffs in microseconds, decoded blocks, compose, rebase and apply microseconds. Related ranges scheduled one tile. Two sparse diffs decoded zero original tensor blocks. Each direct restore, range and rebased application was compared to the matching original. Do not treat these secondary checks as matched PB01 comparisons.

rss.txt covers the mixed harness retaining all arms. limits.txt records the separate 256 MiB incompressible stress run including inputs, encoded archive, destinations, cache and allocator overhead. Peak RSS reached about 1.13 GiB. The logical size limit is not a process memory quota.

## Local validation

All-feature suites passed in debug (248 passed, two ignored) and release (249 passed, one ignored). The separately invoked release stress matrix passed. The no-default-features suite passed 150 tests with one ignored. The release suite includes the large SHA-256 parity test. The portable checkpoint fuzz target completed 214,053 iterations and a further 58,983 after predictor validation tightened. These bounded runs do not establish parser safety for every input.

Formatting, repository punctuation checks, Rust 1.96 all-target checks, Clippy with existing warnings, documentation, fuzz compilation, fixture verification, geometry corpus, production KV and competitive compression gates and local crate packaging passed. The existing fixture gates cover established codec paths. Use the paired results above to judge CL01. Hosted CI and other platforms remain unverified.
