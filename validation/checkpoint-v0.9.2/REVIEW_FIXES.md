# v0.9.2 review follow-up

- [x] Allow repeated affordable upgrades and cover zero-weight tiles.
- [x] Isolate requested cuts from entropy heuristics and test the 4,096-record cap.
- [x] Compare candidate guard outcomes consistently and distinguish source fallback, size limits and replay decisions.
- [x] Compare both revisions at matching 0% and 2% byte ceilings on all four hashed captures. Use the same full harness, the same window reader, exact output checks and paired, shuffled trials.
- [x] Prepare the v0.9.2 manifests, lockfiles, changelog and curated notes. Keep the published installer links at v0.9.1 until release.
- [x] Validate failure paths, run the suite, and have Neon challenge code and evidence.
- [x] Verify the local crate and review the PR acceptance criteria. Keep existing defaults.

Use the prior 3% full-restore median regression threshold for each workload. Check full p95 on Qwen BF16 separately. Report achieved size, matched controls, shifted windows and fallbacks. A 0% ceiling can exclude all new cuts. No speed claim for a rejected candidate.

## Reproduction

Use an empty target directory and the four README raw captures and geometry files described in [the previous validation](../checkpoint-v0.9.1/). Run from the repository root with Python assertions enabled.

```sh
V=validation/checkpoint-v0.9.2
bash "$V/base.sh"
python3 "$V/probe.py" >target/probe.jsonl
diff "$V/probe.jsonl" target/probe.jsonl
bash "$V/build.sh"
python3 "$V/equal.py" >target/equal.jsonl
python3 "$V/equal_summary.py" target/equal.jsonl
```

Both optimizers read the same pinned 0% source. Each pair has the same minimum tested size, byte ceiling and decoded identity. v0.9.1 uses its existing restore optimizer. The candidate uses the nine-prefix-reads-per-full-restore profile. Verify both outputs with v0.9.1, flip the last payload byte and require the new restore command to fail without creating output. Timed readers check every result against the raw capture outside the timer.

Two seeded runs reverse capture and budget order. Each uses 20 pairs per reader with balanced randomized first positions. Discard one warmup and take the median of three warm passes per process. Full restores use the identical v0.9.1 restore harness linked to each respective revision, including open and restoring into existing buffers. For the window comparison both files use the new reader on an open handle. Model the mix as nine prefix reads plus one full-range read, and repeat with tokens 80 through 87 instead. This estimates a workload from separate timings. It does not measure a live inference loop. For Qwen BF16 also compare p95 across 240 separate pairs using the fourth pass per process.

[Raw trials](equal.jsonl) and [summary](equal.txt) include both seeds, selected sizes, planner wall time, fallback decisions and paired savings. Percentages are medians of within-pair changes, with interquartile ranges. The p95 comparison uses each side's 95th percentile. Single Apple M4 host with warm files. Results may change with load.

## Equal-budget results

The 3% full median limit held in all eight comparisons. At 0% all plans retained the source and median mix changes were within 0.4%. At 2% the targeted window went from 16 decoded bytes per requested byte to one on three captures. It stayed at 16 on Qwen BF16. Positive numbers below mean less time than v0.9.1.

| 2% allowance | Paired full savings | Paired mix savings | Shifted mix savings | Selected in both runs |
|---|---:|---:|---:|---|
| Phi BF16 | -0.16% | 82.28% | 4.58% | Adaptive |
| Phi F16 | -0.17% | 82.96% | 3.32% | Adaptive |
| Qwen BF16 | -0.13% | 0.32% | 0.82% | Fixed |
| Qwen F16 | -0.95% | 81.17% | 3.16% | Adaptive |

Qwen BF16 adaptive replay took 3.35% and 3.69% longer than the fixed candidate. Both decisions rejected the extra cuts. The 30% mix and 40% amplification goals were missed on that capture. This is a latency trade-off, with no general density improvement. Offline optimisation also costs more. At 2% it took 182 to 3,064 ms compared with 57 to 824 ms for v0.9.1.

Qwen BF16 full p95 increased from 3.180 to 3.427 ms at 0% (identical pins) and 2.965 to 3.380 ms at 2% (different files). The full median guard does not bound tail latency. No tail improvement claim.

## Qwen BF16 follow-up

After the manifest update and a fresh release build with unchanged planner and reader sources, run `python3 -B "$V/cross.py" >target/cross.jsonl`. To regenerate the saved summary use `python3 "$V/cross_summary.py"` on the [committed trials](cross.jsonl). This diagnostic generates fresh plans. It cannot reproduce the exact noise or 2% payload choices from the primary trials. Within each allowance, each of the two readers restored each of the two outputs 480 times. All 24 execution orders occurred 20 times in seeded shuffled order. Each trial used the fourth pass with byte checks after every pass.

The [crossed comparison](cross.txt) reproduced source and fixed selections. At 0% the files shared a pin. On the old file the new reader's p95 fell from 2.718 to 2.701 ms and on the new file it rose from 2.788 to 2.816 ms. At 2% it fell from 2.271 to 2.244 ms on the old file and from 2.229 to 2.213 ms on the new file. The larger p95 changes did not follow either the reader or file consistently. The runs cannot rule out a tail regression. Keep planning opt-in.

## Checks

All 283 release-mode tests passed including ignored cases, as did first-use examples, scoped and dictionary receipts, malformed input and publication checks, 36 geometry profiles, the 64 MiB random and zero limit cases, Rust 1.96 all-target checks, no-default compilation, fuzz target compilation, formatting and the local offline dependency audit. Clippy completed with existing warnings. The 3,008-record entropy fixture kept the requested cut on both uniform and alternating input. A regression test checks exactly 4,096 records and one shared boundary beyond it. Sparse repacking skipped trials for 98.37 to 98.77% of decoded bytes. Full-only density changes on the captures remained below 1%.

Antigravity Neon reviewed the planner and challenged the benchmark controls. After correcting the source decision and adding paired replay even without adaptive cuts, Neon found no blockers for an opt-in PR. The follow-up tightened summary completeness checks for explicit paths. Remaining considerations include replay allocation overhead, fixed-versus-source timing estimates on full-only workloads and distinguishing a failed guard from the primary reason for selection. The report keeps candidate guard failures separate from the selected layout. The v0.9.2 crate built and verified locally. No release has been published.
