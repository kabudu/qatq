# v0.9.2 working checklist

- [x] M0 Audit and v0.9.1 feasibility probe
- [x] M1 Offline weighted profile and verified token window reads
- [x] M2 Adaptive shared LP01 boundaries under a global byte ceiling
- [x] M3 Incremental optimization with exact verified payload reuse
- [x] M4 Trusted content receipts, range comparison and identity CLI
- [x] M5 Efficiency and break-even reporting
- [x] M6 Paired benchmarks, adversarial tests, documentation and final review

See the [review follow-up and equal-budget comparison](REVIEW_FIXES.md) for the current candidate. Earlier timings below compare different storage allowances and are historical experiments only.

## Scope and audit, 2026-12-21

Access-driven compression block selection already appears in [US10585856B1](https://patents.google.com/patent/US10585856B1/en) (2020).
[Qd-tree](https://arxiv.org/abs/2004.10898) (2020) minimizes blocks read for a query workload.
[casync](https://github.com/systemd/casync) reuses compressed content-defined chunks.
[Bao](https://github.com/oconnor663/bao) verifies byte slices. [SplitZip](https://github.com/Intelligent-Microsystems-Lab/SplitZip) targets lossless GPU BF16 transfer.
Searched access patterns compression block size, workload array chunking, KV lossless random access, content-addressed reuse and verified streaming across patent, scholarly and implementation sources. Limited scan, no priority or patent clearance claim.
QATQ v0.9.1 already has ordered content_id, tile trials, geometry binding and exact equivalence. The experiment combines an offline token workload with measured verified decode, LP01-compatible shared cuts and proof reuse. No telemetry, scheduling or migration.

## Feasibility

Apple M4, v0.9.1 release 82bdc4c, four saved README captures from validation/checkpoint-v0.9.1/prepare.py. Run probe.py with target/base from that tag. Both whole and separated files round-tripped. Joining two independent 0% plans after removing one header estimates 0.085 to 0.45% growth for an eight-token prefix cut. This changes 128 decoded rows to eight for that request. It does not establish latency or size savings. See probe.jsonl.
Targets versus v0.9.1: 30% less weighted latency, 40% less narrow amplification, 3-8% smaller on heterogeneous inputs, 70% less encoding work on sparse changes, <=3% full regression. Test full and mixed separately, including misses, corruption, wrong pins and no partial output. Keep features explicit.

Neon M0 identified stale probe files, hot-timing bias and record pressure. Probe now requires fresh outputs. Identity already uses a validated fixed 64-character model ID. Measure a 9:1 first-eight vs full-stream mix across every K,V stream, plus independent full and shifted-window controls. Compare against the same verified reader using baseline bytes to isolate layout effects and against the old reader for full restores. No cold-cache claim.

M1 Qwen F16 CLI verified 2,048 requested bytes and v0.9.1 equivalent accepted the new file. Neon challenged hot timing, multiple upgrades and full regressions. Apply one upgrade per tile and a full decode estimate guard in M2. A window validates only overlapping records.

M2 The Qwen F16 smoke test used the adaptive layout, stayed inside the 2% ceiling, restored the exact window and passed v0.9.1 equivalent. Candidates share cuts across streams. Estimated full time is a preference after enforcing size.

M3 sparse.py targets the first eight tokens of stream zero. All other encoded payloads matched and v0.9.1 equivalent passed on all four captures. 98.37 to 98.77% of raw bytes bypassed encoding trials. This excludes verification, copying and sync. After Neon M2, entropy votes cover all streams, choices are trimmed, and source duplication removed. Upgrades only decrease projected full time. Report if the cap disqualifies a faster layout.

M4 Added whole-file and scoped receipts. Neon challenged pin confusion and stale evidence. A qr1 prefix and distinct domain separate receipt pins. Comparison returns committed_equivalent and payloads_checked=false. Missing, swapped, expanded or altered scopes fail closed. A window is bound to total token count as well as geometry, stream and positions.

M5 Efficiency compares weighted tile costs, payload bytes and decoded amplification. Neon flagged analysis-only cost and missing budget visibility. Break-even now requires publication and positive estimated savings. Caps disclose rejected shapes. After M3 review, copied incremental records use one verification timing sample instead of five and retain mandatory input and output verification. Wall time is benchmarked separately.

## Early access-pattern challenge

At 5dd49ae an eight-token hot prefix was fast but shifting the same request to tokens 80 through 87 required decoding the rest of a merged stream. Median time rose 16 to 27% in the first run. Preserve old cuts for window profiles. Full-only optimisation can still merge cuts. All timings below are local warm file tests.

## Replay

1. Use the v0.9.1 benchmark captures for Qwen2.5 0.5B and Phi-4 Mini in F16 and BF16. In a separate v0.9.1 checkout follow validation/checkpoint-v0.9.1/replay.sh through prepare.py, using the v0.9.0 prompt files as that script specifies. Copy **only** the four target/*-README.md/{raw,geometry} pairs into matching directories in this checkout. Do not copy the old base files. Compare raw SHA-256 to probe.jsonl. Model files are not bundled.
2. In a clean build directory from this checkout run the following from the repository root.

```sh
v=validation/checkpoint-v0.9.2
bash "$v/base.sh"
python3 "$v/probe.py"
bash "$v/build.sh"
python3 "$v/sparse.py"
python3 "$v/limits.py"
python3 "$v/heterogeneous.py"
python3 "$v/run.py" >target/results.jsonl
python3 "$v/summary.py" target/results.jsonl
```

The probe creates the v0.9.1 0% files used by run.py. Run in a private checkout with fresh target directories. To run check.py manually, pass the path of an optimised Qwen F16 file followed by the saved optimize JSON report. Keep pins private in real applications.

One thread, Apple M4, rustc 1.97.0, release profile and rustc -O. Each seed replans from scratch at 2%. Each of 15 shuffled rounds launches three processes, discards the first pass then uses the median of three timed operations per process. Full measures opening the index and restoring every stream into preallocated memory against the real v0.9.1 reader. Since v0.9.1 lacks LP01 windows, compare both files with the same new reader for all window measures. Each request covers every stream with the index already open. The 9:1 mix is the weighted mean of separately timed prefix and full reads. Shifted is an unprofiled window starting at 80. Time excludes model inference, output comparison, file publication and offline optimisation. Every timed operation checks exact bytes outside timing. Sparse measures CLI wall time through verified publication, three pairs per seed versus v0.9.1 full optimisation, targeting just stream zero in the new optimiser. These operations have different search scopes. Summary shows median paired savings and interquartile range. Negative values mean slower or larger. No production traffic, cold I/O or tail claims.

## Results on a6114f8

[Paired changes and dispersion](summary.txt) and [all samples](results.jsonl). Values in the table are absolute medians in ms. Paired reductions can differ from ratios of these medians.

| Capture and seed | Mix base | Mix planned | Full old | Full planned | Full optimise | Sparse optimise |
|---|---:|---:|---:|---:|---:|---:|
| phi-bf16 9201 | 16.047 | 2.811 | 20.180 | 20.142 | 661.252 | 113.372 |
| phi-f16 9201 | 16.483 | 2.741 | 20.661 | 20.092 | 412.308 | 114.697 |
| qwen-bf16 9201 | 1.532 | 0.313 | 2.048 | 2.074 | 82.390 | 20.627 |
| qwen-f16 9201 | 1.603 | 0.293 | 2.127 | 2.087 | 55.520 | 20.514 |
| qwen-f16 9202 | 1.615 | 0.295 | 2.137 | 2.109 | 55.375 | 21.285 |
| qwen-bf16 9202 | 1.543 | 0.315 | 2.056 | 2.096 | 82.882 | 20.286 |
| phi-f16 9202 | 16.456 | 2.787 | 20.765 | 20.260 | 417.254 | 116.394 |
| phi-bf16 9202 | 15.970 | 2.764 | 20.132 | 20.027 | 659.097 | 113.236 |

- Each of these eight plans selected adaptive cuts. Mixed median savings were 79.5 to 83.4%. Decoded window amplification fell from 16 to 1, a 93.75% reduction. Shifted reads saved 2.3 to 7.6%. These are hot-prefix results with a synthetic request distribution and real KV bytes. They do not describe all access patterns.
- Full medians ranged from 1.9% slower to 2.7% faster. The 3% target is for median time, with no guarantee for individual restores. Window plans grew 1.96 to 2.00% versus the source. Full-only size plans at 0% saved just 0.24 to 0.92% on model data (density.py and density.txt).
- The 3 to 8% size target did **not** hold generally. Synthetic alternating entropy alone saved 0 to 0.03%. In a separate synthetic cross-cut repetition control, reusing eight random rows across each boundary saved 4.87%, 32 rows saved 18.85% and no repetition saved 0.33%. See heterogeneous.txt. These engineered patterns are unsuitable as model claims.
- Sparse wall savings of 61.6 to 83.1% include verification. Only skipped encoder input exceeded 98% in every case. The old general optimiser searched the whole file.
- 279 release tests including ignored cases, default-feature and no-default compilation checks, fuzz harness compilation, existing geometry corpus, first use, package verification and local advisory database checks passed. Existing Clippy warnings remain. No hosted or non-Apple testing of these additions. The 64 MiB zero-data limit test records child high-water RSS in bytes on macOS (includes baseline generation). This is not a worst-case memory guarantee.

For Qwen BF16 full-only variability, run tail.py three times (redirect each to a different JSONL file), then tail_summary.py on each and repeat.py for 30 more independent plans. Each tail run holds one new plan fixed, launches the identical full-only harness compiled against each revision for 240 shuffled groups and uses the fourth verified pass. Control is the new reader on old bytes. This is a separate warm-page diagnostic, without concurrent workload claims.

[Run 1](tail.txt), [run 2](tail2.txt), [run 3](tail3.txt) selected fixed, adaptive, fixed respectively. Full median changes were 1.31% slower, 1.74% slower and 0.70% faster. p95 went from 3.72 to 3.52 ms, 3.03 to 2.75 ms and 2.23 to 2.31 ms. The last fixed plan exceeded a 3% regression at p95. No stable p95 improvement is established. In a separate [30-plan diagnostic](repeat.txt), 29 plans selected adaptive cuts. Check the report before adoption. Timing noise can lead to a fixed fallback even with the same profile.

## Paired guard follow-up, f210ed6

Neon challenged the frequency of fallback near the 3% guard, and requested an incompressible limit run, more corruption tests and dictionary lifecycle coverage. The revised planner takes the median of nine alternating full decode ratios for feasible adaptive window candidates and reports layout_decision. These passes include both hashes, excluding storage. The explicit decision lets callers see when a profile could not obtain a cut. The guard is an estimate, not an SLO.

[Final paired results](paired.txt), [raw samples](paired.jsonl). Same commands as above with a fresh planning pass per seed. Absolute time in ms.

| Capture and seed | Mix base | Mix planned | Full old | Full planned | Full optimise | Sparse optimise |
|---|---:|---:|---:|---:|---:|---:|
| phi-bf16 9201 | 15.974 | 2.774 | 20.082 | 20.008 | 693.416 | 112.320 |
| phi-f16 9201 | 16.522 | 2.754 | 20.879 | 20.333 | 423.965 | 125.007 |
| qwen-bf16 9201 | 1.523 | 0.314 | 2.049 | 2.092 | 82.854 | 19.906 |
| qwen-f16 9201 | 1.628 | 0.300 | 2.166 | 2.119 | 56.099 | 20.368 |
| qwen-f16 9202 | 1.599 | 0.293 | 2.126 | 2.098 | 55.718 | 20.481 |
| qwen-bf16 9202 | 1.542 | 0.316 | 2.060 | 2.104 | 81.524 | 19.795 |
| phi-f16 9202 | 16.617 | 2.785 | 20.840 | 20.439 | 429.203 | 115.733 |
| phi-bf16 9202 | 16.447 | 2.889 | 20.744 | 20.869 | 815.397 | 123.944 |

All eight paired plans were adaptive. Mixed time fell 79.5 to 83.3%, shifted time fell 3.5 to 7.8%, and median full time ranged from 0.9% slower to 3.0% faster. Decoded amplification fell from 16 to 1. Files grew 1.96 to 2.00%. Sparse repacking bypassed encoder trials for 98.37 to 98.77% of raw bytes. The narrower search took 63.2 to 84.4% less wall time than full optimisation.

**Selection varies.** In a separate [repeat test](paired-repeat.txt) only 19 of 30 Qwen BF16 analyses selected adaptive cuts. The other 11 kept fixed boundaries because replay exceeded 1.03. A separate [240-pair test](paired-tail.txt) also kept fixed boundaries, with p95 of 3.40 ms versus 3.38 ms. Such fallbacks retain 16x amplification. No claim that replay stabilises selection or guarantees gains. Check the specific output on target hardware. Keep planning opt-in.

[CLI checks](check.txt) cover receipts, damaged and truncated inputs, corrupted dictionaries, a valid workload with an incorrect file pin and absence of partial output. [Random input](random.txt) uses limits.py --random and [zero input](limits.txt) uses limits.py. Both exercised the maximum profile and file bounds. No fixed RSS guarantee. A 1,200-run development fuzz smoke test covered living checkpoints with a seeded window read. It is not an exhaustive security assessment.

## Symmetric comparison and compact choices, 6708223

Neon challenged the asymmetric guard at f210ed6. Its whole-layout test compared the adaptive candidate against the input but the fixed candidate still used summed tile estimates. Now a feasible window comparison warms all three layouts and measures 12 rounds, using every permutation twice. Both candidate ratios compare against the same original pass per round. The 1.03 preference and byte ceiling are unchanged. If size forces a layout above the guard the report explicitly states that override.

Warming by itself produced [18 adaptive decisions out of 30](warmed-repeat.txt) on Qwen BF16. The fastest tile candidate is often raw and consumes too much space. Keeping the fastest compressed option within 1/32 of raw length above the smallest option as well as the original, fastest and smallest choices gave [30 out of 30](compact-repeat.txt) on the first follow-up. This is a bounded heuristic. A deterministic regression test checks that an affordable compact upgrade survives when the fastest candidate exceeds the byte cap. The observed frequency is specific to this machine and workload.

[Final paired changes](final.txt), [raw samples](final.jsonl), [240-pair Qwen BF16 comparison](final-tail.txt) and [30 additional plans](final-repeat.txt). Absolute medians in ms below.

| Capture and seed | Mix base | Mix planned | Full old | Full planned | Full optimise | Sparse optimise |
|---|---:|---:|---:|---:|---:|---:|
| phi-bf16 9201 | 15.970 | 2.769 | 19.847 | 19.919 | 644.224 | 111.351 |
| phi-f16 9201 | 16.187 | 2.716 | 20.306 | 19.891 | 404.328 | 112.747 |
| qwen-bf16 9201 | 1.508 | 0.308 | 2.002 | 2.015 | 81.415 | 19.639 |
| qwen-f16 9201 | 1.584 | 0.291 | 2.111 | 2.097 | 54.499 | 20.040 |
| qwen-f16 9202 | 1.576 | 0.289 | 2.096 | 2.054 | 55.014 | 20.119 |
| qwen-bf16 9202 | 1.495 | 0.308 | 1.998 | 2.017 | 82.051 | 19.654 |
| phi-f16 9202 | 16.449 | 2.738 | 20.676 | 20.170 | 414.053 | 118.388 |
| phi-bf16 9202 | 15.916 | 2.766 | 20.124 | 20.046 | 655.444 | 112.846 |

These pre-review results supersede the earlier experiments above. All eight primary plans selected adaptive cuts. Mix savings ranged from 79.4 to 83.3%, shifted savings from 4.1 to 7.1%, and median full restore changes from 1.0% slower to 2.5% faster. Files grew 1.95 to 2.00%. Decoded amplification dropped from 16 to 1 for the targeted window. Sparse encoder input skipped remained 98.37 to 98.77%. Sparse wall time fell 63.6 to 82.7% under the different search scopes described above.

The separate Qwen BF16 full test selected adaptive cuts. Median paired time rose 1.19%, and p95 rose from 2.117 to 2.166 ms (+2.3%). The independent repeat selected adaptive in 28 of 30 plans, with two fixed fallbacks. Use the reported decision and measure the saved file before deployment. Storage savings on natural captures remain below target. No default change is justified.

To reproduce the final series, use run.py, summary.py, tail.py, tail_summary.py and repeat.py as above with final instead of results filenames. Earlier data is historical. The final version also tests wrong dictionary pins. No Kubernetes, AWS, production migration or cutover actions were taken.

## Final review

Antigravity Neon (gemini-4-neon-low) reviewed M0 through M6 and re-reviewed the paired timing and compact selection changes. The final assessment was conditional sign-off for opt-in use. The two remaining fallback decisions, the model size shortfall and single-machine measurement limits rule out default promotion. A separate receipt pin is a trust requirement. Planning includes sync when publishing, while the estimated decode savings exclude I/O.

The final local release suite passed 280 tests including ignored cases after adding the compact-upgrade regression test. All-target compilation passed with Rust 1.96.0 and 1.97.0. Formatting, local cargo audit --no-fetch, CLI first-use tests and the 36-profile geometry corpus passed. No new dependencies. This is a development candidate. Version promotion, hosted CI and publication are separate steps.
