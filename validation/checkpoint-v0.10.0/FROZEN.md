# Frozen checkpoint comparison

- [x] Verify eight archived source digests and geometry files.
- [x] Build v0.9.2, 7d95ef4 and the candidate as separate release processes.
- [x] Freeze LP01 and both PX01 layouts for the full and mixed phases.
- [x] Challenge benchmark bias, malformed inputs and cache bounds with Antigravity Neon.
- [ ] Repeat local checks and record limitations.
- [ ] Repeat on an otherwise idle, isolated host. Keep the planner opt-in.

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
