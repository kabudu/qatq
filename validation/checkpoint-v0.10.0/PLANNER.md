# Workload planner milestones

- [x] Push the validated pre-planner revision ca768b3 to origin. Verify eight source captures.
- [x] Implement opt-in offline planning, immutable input checks and exact size accounting.
- [x] Challenge with Neon, add negative tests, demonstrate usage and push implementation.
- [x] Compare all eight captures with v0.9.2 LP01 and ca768b3, including held-out requests.
- [x] Repeat validation, record limitations, review and push evidence.

The CLI is `qatq paged plan RAW OUT GEOMETRY PROFILE PREFIX WORKERS [MAX_BYTES]`.
Keep the existing pack path unchanged. Compare the baseline against a bounded number of shared, request-derived grids with the same wire format. Try an alternative fast Zstd strategy for high bytes. Measure real compressed bytes including metadata. Default to the original pack size. An explicit byte ceiling replaces that limit. Rank by deterministic weighted bytes decoded plus per-record overhead. Check the winning encoded digest sequence on replay before atomic publication. Immutable regular files in a private directory remain required. Profiles are bounded JSON. No runtime orchestration.


## Decisions after Neon review

Use the original pack path as a measured fallback. Planned alternatives try the existing high-plane frame with an additional fast Zstd strategy and minimum match length seven. Both tag and frame remain readable by the previous PX01 implementation. No format change. A second search pass reads from the same open regular file. Every candidate must match the complete raw SHA-256 from the first pass. Replay must match the winning raw hash, ordered digest sequence, score and byte count. The writer checks actual bytes before linking. Keep source files immutable throughout. This detects inconsistent reads and cannot provide snapshot isolation.

The estimated cost includes encoded and decoded bytes plus bytes passed through Zstd, with a 512-unit setup allowance per tile during page walks and 4096 for individual window reads. These are heuristic weights. Requests affect every candidate score even when their individual boundaries cannot fit. Candidate generation includes all endpoints, the outer prefix and tail envelope, an uncut layout and weighted subsets. At most 12 candidates including the reference. Alternative count is bounded by the smaller of 11 and 4 GiB divided by input size, rounded down with a minimum of one. At sizes over 2 GiB, the planner can still read the entire source three times. Use pack for a single pass.

The first review identified that forcing the pack cap even with an explicit larger budget disadvantaged the planner against LP01. The revised comparison includes both no-growth and equal-budget modes, plus two fully disjoint held-out windows. See the [usage walkthrough](../../docs/PAGED.md#choose-cuts-from-a-workload).

## Reproduction

Use a private working directory with Python 3.9 or later and Rust 1.96 or later. Build the locked release CLI at v0.9.2 and at ca768b3, placing copies in this checkout at `target/base` and `target/prev` respectively. Prepare the four README and four CHANGELOG captures from the v0.9.1 manifest as described in the [validation guide](README.md#reproduction). Run with assertions enabled.

```sh
V=validation/checkpoint-v0.10.0
python3 "$V/verify_inputs.py"
bash "$V/build.sh"
rustc -O --edition 2024 "$V/planner.rs" -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/planner
python3 "$V/planner.py" >target/planner.jsonl
python3 "$V/planner_report.py" target/planner.jsonl
# Optional macOS peak resident memory check using repeated Phi BF16 streams
python3 "$V/planner_scale.py"
```

## Method

The same raw K/V captures feed four variants. Use v0.9.2 save with zero overhead and its LP01 workload optimizer with a 2% budget. Use ca768b3 to pack PX01 with prefix eight. Use the new planner both with the exact LP01 byte ceiling and with its default no-growth cap. The reference prefix stays eight. All variants use the same release-mode reader harness linked against the current crate. This compares file layouts, with v0.9.2 producing the LP01 files. The LP01 reader is unchanged. The ca768b3 CLI also restores every equal-budget planned file. One-worker and eight-worker equal-budget plans must have identical receipts and bytes.

The profile weights one full restore, four eight-token prefixes, two 13-token requests at offset 37 and three 32-token tails. The mix is the sum of those independently timed operations weighted by frequency. No packing time is included in restore results. CLI creation times are single observations including process startup and file publication. Matched planning uses one worker. Default no-growth planning and standard PX01 packing also use one worker. The timing report also includes two disjoint windows and ranges 5..12 and 45..55 crossing requested boundaries. Shorter tails overlap training ranges and are sensitivity checks, not independent samples.

After one warm-up, use 16 paired rounds per capture, rotating and reversing the four layouts. Every one-worker full restore includes open and publication. Windows reuse a handle and read all streams. Four-worker PX01 restores have an extra parallelism advantage over serial LP01. Each raw file and window is compared byte-for-byte outside the timer. These are warm-file measurements on a shared Apple Silicon host. Planner decisions in v0.9.2 can change across runs. Percentage savings summarize within-round ratios. Quartiles describe variation across rounds, not confidence intervals.

## Measurements

See [paired time distributions](planner.txt), [all trials and selected cuts](planner.jsonl) and the [memory check](planner-scale.txt). Timing columns give the median paired percentage of elapsed time saved. Negative values mean slower. The equal-budget columns compare against v0.9.2 LP01 at one worker. The last column compares the default no-growth plan against ca768b3 PX01 pack.

| Capture | Smaller than raw | Budget left (B) | Mix vs LP01 | Full vs LP01 | Unseen 7 | Unseen 19 | No-growth mix vs pack |
|---|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16-CHANGELOG | 31.6% | 193006 | +6.9% | +9.1% | 0.0% | +5.9% | +58.9% |
| phi-bf16-README | 31.7% | 225397 | +68.8% | +1.7% | +76.4% | +38.4% | +66.1% |
| phi-f16-CHANGELOG | 14.3% | 214248 | +73.4% | -2.0% | +74.8% | +72.0% | -5.3% |
| phi-f16-README | 14.5% | 226389 | +64.4% | -6.1% | +75.7% | +35.7% | +8.2% |
| qwen-bf16-CHANGELOG | 30.9% | 5605 | +62.3% | +9.4% | +34.5% | +40.6% | +69.9% |
| qwen-bf16-README | 30.9% | 2278 | +68.0% | +15.5% | +71.7% | +30.1% | +57.6% |
| qwen-f16-CHANGELOG | 13.4% | 9917 | +53.2% | -2.0% | +33.1% | +22.3% | +9.4% |
| qwen-f16-README | 13.3% | 6818 | +62.1% | -17.6% | +72.5% | +40.0% | +8.8% |

**Decision** Keep planning opt-in. Across the eight capture medians, equal-budget planning reduced mixed workload time by 63.4% relative to LP01. With the default no-growth cap the reduction was 36.4% versus LP01 and 33.5% versus the prior PX01 pack. Under the equal budget all eight fits were verified, with 13.3% to 31.7% savings versus raw storage. The four F16 files used 8,717 to 37,926 more bytes than ordinary PX01 pack when given explicit headroom. The default cap never increased file size. The shorter Qwen BF16 file now fits the LP01 budget with 5,605 bytes to spare in equal-budget mode. Default planning has its own cap and does not guarantee a match to another format's budget.

Do not extrapolate to full restores or unseen models. Full restore medians were slower on four captures, including a 17.6% regression on Qwen F16 README. In the first mixed-workload run, the Phi BF16 CHANGELOG mix regressed by 10.9%. In the final run it improved by 6.9% but its interquartile range still crossed zero. Equal-budget planning took 102 to 1,166 ms versus 17 to 132 ms for ordinary PX01 packing in these one-off measurements. Measure amortization on the intended workload.

The 489 MiB repeated-stream stress case packed in about 31.4 MiB process RSS and restored byte-exactly. This is a memory test rather than a compression benchmark. On Apple Silicon the final all-feature release run and explicit ignored run passed 306 tests. Negative tests cover infeasible budgets, untrusted JSON, symlink inputs on Unix, same-length mutation, wrong replay digest, post-write size checks and no-overwrite publication. Neon found no active integrity bypass and identified the full-stream envelope, duplicate-pass and receipt issues addressed in 4843bcb. No hosted CI or cold-cache measurements are claimed.

See the [single-worker restore follow-up](SERIAL.md) for the decoder changes, dedicated timing and remaining exceptions.
