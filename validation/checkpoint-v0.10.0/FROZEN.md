# Frozen checkpoint comparison

- [x] Verify eight archived source digests and geometry files.
- [x] Build v0.9.2, 7d95ef4 and the candidate as separate release processes.
- [x] Freeze LP01 and both PX01 layouts for the full and mixed phases.
- [x] Challenge benchmark bias, malformed inputs and cache bounds with Antigravity Neon.
- [x] Repeat local checks and record limitations.
- [x] Repeat on an otherwise idle, isolated host. See [Graviton4 results](GRAVITON.md). Keep the planner opt-in.

## Reproduction

Use an exclusive local working directory and immutable inputs. Prepare the eight raw and geometry files under target as described in the [validation guide](README.md). Use Python with assertions and Rust 1.96 or later. Build the v0.9.2 and 7d95ef4 archives in that order using the same Rust toolchain, locked release profile, default features and shared target directory as the candidate. Copy their CLI and library outputs immediately after each build to target/base and target/lib092.rlib, then target/prev and target/libprev.rlib respectively. Keep the dependency artifacts. No source captures or model state are published.

```sh
V=validation/checkpoint-v0.10.0
bash "$V/build.sh"
bash "$V/frozen.sh"
python3 "$V/frozen.py" prepare
python3 "$V/frozen.py" measure 2 >target/results.jsonl
python3 "$V/frozen_report.py" target/results.jsonl
```

Prepare once per host. Retain the private target/frozen directory for subsequent comparisons. The v0.9.2 optimizer chooses its own layout on that machine. The two PX01 layouts must reproduce the archived planner receipts. Candidate four-worker plans must match the one-worker reference byte for byte. The verification and four-worker restore preflights run outside the timers. The same payloads, geometry, byte ceilings and pins apply to all phases. Each process reads a distinct file. Check SHA-256 before and after the measurements.

The parent runs one process at a time in all 24 permutations per repetition. Full and mixed phases alternate order. After two discarded rounds, each process measures open through atomic publication on a new handle with one worker. Mixed rounds also time five all-stream requests on a reused handle. Every byte is checked outside the timer. The mixed score weights full, prefix, shifted and tail by 1, 4, 2 and 3. The two held-out requests are reported separately. After one discarded round, a separate phase opens a fresh handle for each of the prefix, shifted and tail requests. It times open plus the first all-stream sweep, then second and third sweeps on that same handle. The second sweep includes admission costs. The third is the first potential hit when every stream is distinct. The steady-state measurements include revalidation and any remaining misses. Files are warm in all phases. Fresh does not imply cold storage.

The reported percentages are medians of paired time saved. Negative indicates slower. The primary comparison is matched planning versus v0.9.2. Strict uses the ordinary PX01 pack ceiling, which differs from the LP01 budget. Retain both results. A 3% tolerance applies separately to single-worker full restore on each capture. Do not treat noisy point estimates as proof of equivalence or pool mixed and dedicated times.

## Implementation and review

The root bounds each page before the serial walk allocates its largest input span once. The sixteen cached page tables cover the ten-page Phi plans without repeated table eviction. The twenty-page eviction test still exercises collisions. Exact single-tile windows can return their own verified allocation.

The first FIFO experiment used one MiB of decoded storage and admitted on first touch. Neon identified a churn risk for sweeps over capacity. A subsequent size-priority experiment failed a duplicate insertion test and could retain obsolete small tiles. Both experiments were discarded. The revision under test uses second-chance eviction within 256 entries and 1 MiB of decoded data per handle, plus metadata. Neon found alternating digest collisions could starve a direct-mapped admission filter. The replacement queue holds 512 full digests and evicts the oldest when full. Two observations are required before storing a result. Only exact compressed tiles up to 16 KiB qualify. These choices favor repeated small requests and cannot accelerate every window.

The on-disk input must remain immutable. Every request still reads the selected payload, checks its encoded digest and validates framing. Reuse requires the same full encoded digest and length, followed by verification of the decoded commitment against the current authenticated record. Frame or digest errors fail the request. The caller receives a private copy. Full restore and gather never use this cache. An ordered scan of more than 512 distinct eligible tiles can miss indefinitely. Reuse is specific to the workload. Tests cover a 640-tile scan, a complete second-chance rotation, raw bypass, both compressed codecs, a corrupt source after a hit, corrupt cached data, conflicting decoded commitments, mixed sizes, duplicate keys, admission collisions and a 96-stream sweep of 1.5 MiB. Cached contents are sensitive and are released with the handle without secure erasure.

## Shared Mac diagnostics at 753df4a

The [local measurements](frozen-local.jsonl) used one repetition of 24 orders. The machine was running unrelated workloads. These results do not qualify as isolated-host validation. No timing outliers were discarded. Run frozen_report.py on the JSONL for quartiles, held-out requests and individual sweep timings.

Time saved versus v0.9.2 LP01 unless labeled otherwise. The first four timing columns use matched planning. Prefix is the repeated eight-row read.

| Capture | LP01 | Dedicated full | Mix | Mixed full | Prefix | Mix vs 7d95ef4 | Strict mix vs LP01 |
|---|---|---:|---:|---:|---:|---:|---:|
| phi-bf16-CHANGELOG | adaptive | +4.0% | +5.5% | +4.7% | +28.2% | +5.8% | +3.8% |
| phi-bf16-README | fixed | +2.0% | +68.7% | -1.6% | +95.4% | +5.8% | +68.4% |
| phi-f16-CHANGELOG | adaptive | +2.5% | -0.9% | +4.6% | +4.9% | +3.7% | -131.0% |
| phi-f16-README | fixed | -0.5% | +67.3% | -1.0% | +95.0% | +5.7% | +14.0% |
| qwen-bf16-CHANGELOG | fixed | -2.9% | +63.4% | -3.9% | +92.9% | +15.2% | +73.1% |
| qwen-bf16-README | fixed | +1.3% | +67.5% | +1.9% | +92.9% | +20.3% | +68.0% |
| qwen-f16-CHANGELOG | fixed | +1.0% | +64.1% | +3.4% | +92.5% | +13.3% | +38.5% |
| qwen-f16-README | fixed | -1.8% | +66.1% | -2.4% | +92.4% | +19.3% | +8.7% |

The matched mix had lower point estimates on all eight versus 7d95ef4, with 9.6% median time saved across captures. Versus LP01 it saved 65.1% at the median. The worst mixed score was Phi F16 CHANGELOG at -0.9% with a middle half of -6.8% to +18.3%. The no-growth layout on the same input was 131.0% slower than adaptive LP01. The two budgets must be evaluated separately. All matched and strict candidate pins and lengths reproduced the original planner receipts. Matched storage savings remained 13.3% to 31.7% versus raw.

The dedicated full-restore paired medians were within the tolerance on eight captures. In the mixed phase Qwen BF16 CHANGELOG full restore missed it at -3.9% with a middle half of -10.5% to +2.2%. There is no evidence of a repeatable full-restore speedup here. Median paired savings versus the previous decoder were 0.4% in both full measurements.

Versus 7d95ef4 the prefix sweep took 1.4% longer including opening a new handle, 3.6% longer on the second request and 40.4% less time on the third, at the median across captures. The steady repeated prefix saved 39.3%. On Phi F16 CHANGELOG the first two prefix sweeps were 28.0% and 32.6% slower than adaptive LP01. Its adaptive reference used uncompressed prefix records while matched PX01 used split-plane Zstd. Reused-handle results should not be extrapolated to one-off reads. Keep planning opt-in.

Neon independently confirmed the arithmetic and challenged the scope. Some paired ranges crossed zero even against the previous decoder. In particular Phi BF16 README ranged from -3.2% to +9.4% between quartiles. The median across the eight capture medians describes this sample only. The adaptive LP01 controls were much more competitive than the fixed controls. Strict planning has substantial boundary costs, including 655.1% more time for the shifted read on Phi F16 CHANGELOG.

The report also estimates the same workload with each request opening its own handle. It combines dedicated full times and first sweeps at the same permutation index, with the original weights. This synthetic estimate saved 56.8% versus LP01 and cost 0.1% more versus 7d95ef4 across capture medians. Reuse is the main benefit. These phases do not measure cold disk access.

The final release-mode all-feature and explicit ignored test runs passed 313 tests. Formatting, Rust 1.96 compatibility, the no-default build, Clippy with existing warnings, offline audit, geometry corpus and cookbook checks passed locally. No hosted CI or isolated host run is claimed. Use measure 1 to reproduce the diagnostic sample count and measure 2 or higher on the isolated host.
