# Living checkpoint programme

- [x] L0 Novelty audit and feasibility against v0.8.0
- [x] L1 Transactional incremental generations and rollback
- [x] L2 Branch, export and reclamation
- [x] L3 Reversible geometry-aware prediction
- [x] L4 Automatic per-block planning under constraints
- [x] L5 Bounded compressed transformations
- [x] L6 Progressive verified restore and inference experiment
- [x] L7 Regression, stress, security review and documentation

Each milestone requires a Neon review and recorded limitations. Keep all paths opt-in. No placement, migration or service policy. Compare matched f16/bf16 inputs with PB01. Distinguish incremental writes from cumulative bytes and standalone versus dependent baselines. Measure restore to first token separately from first layer availability. Count metadata, preserve exact bytes, fail closed and retain unsuccessful results.

L0 Neon flagged tile overhead and optimistic overlap. Added 32, 128 and 512-row framing estimates in screen.txt. Only the 512 case clears 15% on both. Include random words, truncations, tampering, malformed shape/lengths, many forks and a constructed high-overlap control. Keep disjoint and real prefixes separate.

L1 and L2 Neon identified a missing tiled reader, repeated manifest writes, deletion coupling, per-file sync costs and directory durability. Added verified tile iteration, immutable index pages every 32 tiles, explicit sweep separate from pin removal, and Unix directory barriers. Roots still scale with page count. Keep per-file sync for durability and measure wall time. Non-Unix directory durability is unverified.

L3 Neon requested exercise of all predictors on the production write path and real compaction. Added exhaustive trials, full bit-pattern tests and cross-layer restore/fork coverage. L4 and L5 flagged planner costs, ambiguous timing budgets and repeated verification. Size ties now prefer the lowest codec ID. The proportional budget excludes anchors and counts disabled trials. Metadata pages from a validated parent are retained during append. Same-stream immediate duplicate reuse checks the encoded digest on each visit and verifies the first copy against the raw digest. Metadata is still opened eagerly. The scale fixture reordered 100 GiB of logical data using 100 distinct repeated constant tiles, verifying output records and sample bytes. See large-first.txt and large.txt for unoptimized and optimized results.

L6 Neon flagged a double-buffer accounting error, stale page risks, concurrent writes, benchmark checks disabled by NDEBUG and missing comparators. Count both K and V, verify retained page identities on commit, serialize publication, use always-on benchmark checks and include automatic, raw and matching-worker PB01 controls. Cancellation takes effect between tiles. Workers cannot interrupt a filesystem operation.

L7 Neon found no hard blocker in the supplied code. Its main remaining concerns were repeated page hashing, the live-object ceiling, consumer panic teardown, incomplete fuzz coverage and the limits of warm and repeated-input benchmarks. Kept page hash checks for correctness. Added a separate first-layer experiment and expanded fuzzing to paged manifests and branch operations. The panic test guards receiver destruction before the scoped worker joins.

## Matched inference step

Apple M4, 24 GiB, CPU llama.cpp with four inference threads, Flash Attention, Qwen2.5 0.5B Q4_K_M and 1,024 prefix tokens. A real prefill produced 24 layers of f16 K and V (12 MiB). The harness chooses the greedy continuation token from prefill. Each timed run reads a warm checkpoint, resets sequence state using the same zeroed tensor template, installs verified rows via a CPU graph callback, evaluates that token and selects the next token. It compares the entire logit array byte for byte with the uninterrupted computation. All 1,728 steps agreed. This is a test integration for contiguous host KV tensors. It does not measure network service latency, cold disk, GPU inference or generic runtime compatibility. The baseline also uses the callback and template, with their overhead.

Medians in milliseconds from three processes, 24 rounds per worker count per process, six warm-up rounds excluded per group. Six arms rotate order and reverse direction. Worker counts run in ascending order. These measurements share a host, model, prefix and page cache. The reported p95 values are descriptive, with only 54 retained observations per cell.

| Decoder workers | PB01 one file | LG01 eager | LG01 progressive | LG01 progressive auto | Resident raw | PB01 sharded |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 31.11 | 25.52 | 18.61 | 23.04 | 10.43 | 31.25 |
| 2 | 31.61 | 18.23 | 13.19 | 14.33 | 10.46 | 21.13 |
| 3 | 31.49 | 15.84 | 12.91 | 13.73 | 10.34 | 17.91 |
| 4 | 31.88 | 14.82 | 12.54 | 13.66 | 10.40 | 16.65 |

At four workers, progressive restore was 2.54× faster than v0.8.0 PB01 in one file, 1.33× faster than matching-worker PB01 shards and 1.18× faster than waiting for all LG01 layers. The 2× goal passed only against a single PB01 file. Its p95 was 15.09 ms versus 19.20 ms for four shards. Resident raw skips file access and decompression. A separate 24-round process measuring through the first verified layer, with six warm-ups, reached 0.60 ms at four workers. The raw files resume*.txt give plan microseconds, model hash and sizes, then jobs, round, arm (0–5 in table order), microseconds and selected token. See summary.txt for unrounded inputs to comparisons and p95.

## Storage and writes

The parent [Phi-4 Mini fixture](../README.md) provides K and V from two layers, 4 MiB per sample. Both arms serialize K,V for each layer. The comparison counts file contents and 32 bytes per pin, including retained roots and metadata. Filesystem block rounding, journal traffic, wear and physical write amplification are outside this test. Same-model samples 6–9 use different windows from tuning sample 0. The levels.py follow-up used session 0 after seeing initial aggregate results, so these are development measurements. Qwen uses a separate model.

| Workload | f16 | bf16 |
|---|---:|---:|
| Fast single snapshot vs PB01 | 14.55% smaller | 16.14% smaller |
| Automatic single snapshot vs PB01 | 16.72% smaller | 18.44% smaller |
| Append traffic vs repeated full snapshots | 97.79% less | 97.67% less |
| Append traffic vs PB01 fixed base | 87.54% less | 86.51% less |
| Sixteen 75% shared branches vs independent snapshots | 71.98% smaller | 72.09% smaller |
| Same branches vs PB01 fixed base | 14.31% smaller | 13.88% smaller |
| Sixteen constructed 98.4% shared branches vs independent snapshots | 93.02% smaller | 92.97% smaller |
| Same constructed branches vs PB01 fixed base | 33.88% smaller | 25.65% smaller |

Append adds eight tokens 16 times from a committed 384-token base. Counting the initial checkpoint as well reduces savings to 93.69% and 93.62% against full snapshots, 71.20% and 70.22% against fixed-base bundles. The 95% target applies to incremental traffic. Synchronous append medians were 35 and 34 ms. Consider grouping tails. The 504-token fork control splices real eight-token suffixes onto a shared prefix, for storage testing only. Such spliced tensors are not valid inference states.

The planner chooses the smallest eligible measured payload per tile by exhaustive encoding. This is a local oracle over its ten candidates, excluding global sharing and metadata. There is no independent 5% guarantee across whole archives. Four-sample median durable write times were 188/203 ms automatic and 42/43 ms fast. The PB01 encode timings in compare.txt exclude disk publication and are unsuitable for a latency comparison. On the Qwen capture, automatic storage was 10,512,146 bytes versus 10,862,547 bytes in PB01 (3.23% smaller). The 15% target did not generalize. Planning that capture took about 0.68 seconds. Keep the fast encoder for interactive use.

The 100 GiB logical test used 100 distinct repeated 1 MiB tiles. The optimized run touched every encoded reference but skipped 102,300 duplicate decodes and publications, peaking at 148.7 MiB RSS including metadata. The first run reverified every tile. This validates reference scale and bounded processing. It does not measure 100 GiB of unique disk reads.

## Replay

Follow the parent setup for target/data, target/libbaseline.rlib from v0.8.0 (6a7e584), target/v080 and the current release library. From the repository root run the commands below. Use the locally preserved CPU llama.cpp source snapshot with ggml 0.9.11 at target/llama. The local evidence contains the runtime sources and runtime-inputs.txt (SHA-256 c1382c9e6609785fe232f049f3f093fd356e017131a03f215a03b4c2c34ec6a8). This was a local baseline tree, without a verified upstream git tag. MODEL must be the exact GGUF identified in resume1.txt. The harness verifies its SHA-256 before loading. The CPU adapter is benchmark-only code with checked assumptions about this model and llama.cpp sequence representation.

```sh
set -eu
D=validation/checkpoint-v0.9.0/living
python3 "$D/screen.py"
python3 "$D/levels.py"
bash "$D/compare.sh"
bash "$D/build-runtime.sh"
bash "$D/runtime.sh"
target/resume "$MODEL"
target/resume "$MODEL"
FIRST_LAYER_ONLY=1 target/resume "$MODEL"
cargo test --release --lib living_large -- --ignored
cargo +nightly fuzz run --features checkpoint living -- -max_total_time=55 -max_len=65536
(cd "$D" && python3 report.py)
```

The report script reads the recorded runs. Save new stdout separately for comparison. The large test used /usr/bin/time -l directly on the compiled release test executable to exclude Cargo. compare.txt includes solo dtype, session, automatic flag, old and new sizes, encode and write microseconds, then codec counts. Fork rows give prefix length, standalone bytes, dependent bytes and LG01 bytes. Append rows give resulting token count, full, fixed-base and LG01 writes plus LG01 microseconds.

## Local checks

Debug all features passed 257 tests with three ignored, release all features passed 258 with two ignored and no-default-features passed 150 with one ignored. Both ignored release tests passed separately (the large transformation and exact KV stress matrix). The initial living fuzz pass executed 105,584 inputs and the extended harness completed 4,863 more. These short runs do not prove absence of defects. Rust 1.96, all targets, rustdoc, formatting, CLI example, fixture verification, geometry checks, fuzz compilation and existing production and competitive gates passed locally. Clippy completed with existing warnings. No hosted CI, Windows, power-loss hardware or fleet testing was performed.
