# Consolidated checkpoint validation

- [x] S0 Antigravity Neon challenge of design and controls
- [x] S1 Single-file export and verified restore, corruption and bounds
- [x] S2 Adaptive size fallback against v0.8.0 standalone PB01
- [x] S3 Bounded ordered read and decode under variable worker latency
- [x] S4 All-layer Qwen, Phi and SmolLM2 matched warm and cold benchmarks
- [x] S5 Challenge results with Neon, test failures, package and document

Keep LG01 for mutable histories. Keep all new paths opt-in. Require exact KV and uninterrupted finite logits. Include file framing and one pin per artifact, compare p50 and p95 with four PB01 shards, loose LG01, standalone PB01 and raw. Require verified OS data-page conditions. Report adverse results and avoid extrapolation to SSD controller caches.

S0 review. Count both streams in the 128 MiB decoded budget and account for encoded data separately. Reject incomplete consumption. Measure data-page residency before and after each run. One handle and four decoders have different I/O concurrency from four independent shards.

S1 review led to a total record count in the fixed prefix, pin verification before JSON parsing, a symmetric 64 MiB per-stream limit and no spare decoded allocation for one-tile streams. Geometry and manifest validation already require nonempty aligned streams and bounded tile sizes. Tests reject malformed lengths, truncation and late encoded or decoded hash failures.

S2 review clarified the two choices. Adaptive deliberately tries an extra level-6 split encoding and retains it only on a strict tile-size win. The plain export avoids that encode cost. Store the selected format with its pin. The fixed PB01 layout interpolates only validated lowercase hex, typed integers and fixed strings. Both format winners round-trip in tests.

S3 review flagged that the parallel path has a tighter memory limit than the file format. Keep its budget and supply an atomic sequential file restore for the full supported range. Both SHA checks and private staging remain deliberate. Cancellation releases pending channels, and an interrupted operating system read must finish before join. Adaptive entry checks total bytes before allocating. Unix workers use independent positional reads on one shared handle.

S4 review requested matched ratios for adaptive as well as plain export. Both appear in summary.txt. The test includes all g- manifests and b- objects, retaining the loose store lock. A fresh LP01 handle opens inside the timer. This CPU experiment permits up to four decoder workers alongside four inference threads. It cannot isolate worker scheduling from file layout or predict GPU performance. Raw controls copy into the runtime without cryptographic verification. The resume timer includes full logit comparison. Process counters can include unrelated reads.

## Replay

Follow the [previous validation setup](../validation/README.md#replay-and-scope) with the same source snapshot, model files and prompt. Use this directory's replay.sh from the repository root. The CSV schema and crossed design are unchanged. Arms 1 and 3 now measure plain LP01 and adaptive export respectively. Run report.py without arguments to recompute the table from the archived CSV files. Use verify.py with the fresh target directory to compare model, tensor and tokenization evidence with the prior run. The one-file PB01 fallback must match v0.8.0 bytes and pin exactly.

## Results

On the shared Apple M4, all 1,890 resumed steps matched finite uninterrupted logits bit for bit. Before timing, every process compared every K,V stream with the original f16 capture. The fallback matched the v0.8.0 file and whole-file digest. Captures, tokenization and unchanged arm sizes match the [prior fixtures](../validation/verified.txt). The timed interval covers opening through the first resumed greedy step. Export, context reset and template setup are excluded.

Median / nearest-rank p95 in milliseconds, 42 measured observations per cell after warm-up. Cold means zero resident checkpoint data pages immediately before reading. Model weights and filesystem metadata may remain warm. Device caches were untouched.

| Model | Pages | v0.8 single | v0.8 four shards | Loose LG01 | Plain LP01 | Adaptive |
|---|---|---:|---:|---:|---:|---:|
| Qwen | Warm | 33.36 / 39.31 | 19.44 / 25.41 | 16.05 / 20.66 | 16.16 / 20.80 | 16.09 / 21.45 |
| Qwen | Cold | 38.18 / 46.65 | 22.91 / 31.57 | 19.91 / 80.58 | 16.49 / 28.12 | 16.87 / 41.24 |
| Phi | Warm | 173.14 / 216.17 | 87.93 / 124.83 | 68.69 / 101.69 | 66.47 / 96.24 | 66.16 / 122.35 |
| Phi | Cold | 181.65 / 261.03 | 105.44 / 145.22 | 74.44 / 107.63 | 70.37 / 110.38 | 71.02 / 192.61 |
| SmolLM2 | Warm | 48.41 / 55.11 | 21.06 / 26.11 | 14.43 / 21.66 | 13.71 / 18.72 | 48.89 / 56.42 |
| SmolLM2 | Cold | 53.32 / 60.24 | 26.56 / 56.05 | 25.68 / 27.89 | 16.53 / 20.12 | 53.53 / 59.13 |

All 756 measured file-backed cold observations required a process read increase of at least the file bytes. All 756 measured warm observations started fully resident. Two warm Phi controls recorded incidental process reads, 128 KiB for raw and 160 KiB for four shards. Keeping all observations avoids filtering out stalls. Excluding those two individually gives medians of 61.75 and 87.79 ms respectively, with the same ranking against LP01.

Compared with one PB01 including one 32-byte pin each, plain LP01 saves 2.43% on Qwen and 2.31% on Phi and costs 0.60% more on SmolLM2. Adaptive saves 2.53%, 2.46% and 0% respectively. SmolLM2 selects PB01, trading away layer streaming. The size guarantee applies to standalone files with the specified layout. It excludes encoding time and temporary disk space.

Plain LP01 beats four shards at median and p95 across all six cells. The 2× target against four shards remains unmet. Compared with loose LG01, warm Qwen and cold Phi p95 rose slightly. Cold adaptive Phi has a pronounced tail. The data do not establish consistent gains against raw reload or isolate a cause for the slowest calls. Keep these paths opt-in. See [all measured controls](summary.txt).

S5 review. Neon favored the plain LP01 path for frequent resumes and challenged promotion. The user guide now quantifies the adaptive fallback and p95 costs. Writer-side record limits and model digest checks are explicit even though the manifest already enforces these. Test-only injected delays on early and later streams exercise ordered delivery, cancellation and late failure. Post-measurement changes add export preflight checks, sequential file publication and CLI support. They leave the benchmarked decode path unchanged.

Neon follow-up found no blocking issue for opt-in use. The checked manifest already enforces identical tile boundaries on all streams. The release-mode all-feature suite passed 263 tests, plus the explicit large-generation and exact KV stress tests. Rust 1.96 all-target checks and local crate verification passed.
