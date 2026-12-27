# QATQ v0.10.0 working checklist

See the [final Graviton4 comparison](PAIRED.md) for all eight captures. The release keeps PX01 and planning opt-in.

For workload-aware planning see [planner measurements](PLANNER.md#measurements). See [final measurements](#confirmation-run) for the current 4 KiB tail layout. Earlier results document the design iterations.

- [x] Design review and baseline. Preserve existing formats and commands.
- [x] Paged lossless KV files with bounded memory, parallel encoding and full restore plus verified token windows.
- [x] Gather, slice, diff, patch, splice and repack. Skip decoding complete reused tiles only with explicit prior verification.
- [x] Challenge collective and geometry prediction on captures before any promotion.
- [x] Adversarial tests, matched controls, memory and scale checks, Neon review and fixes.
- [ ] Default promotion remains open. Strict no-growth planning still regresses mixed Phi F16 workloads.
- [x] Runnable cookbook, decision guide and CI. Record limitations before release.

## Initial design before review

Opt-in single file. Private directory and immutable regular inputs. Pin SHA256 of bounded root header including version, geometry, token count, optional prefix cut and ordered page descriptors. Derive tile lengths from shape, at most 256 KiB per tile except one larger row up to 1 MiB. Up to 128 GiB raw, 4M tiles, 64 per page. Each descriptor commits page end and hash of fixed-size table of encoded lengths, encoded and decoded hashes. Payloads inline after each table. Pin first, page table before use, verify encoded before bounded decompression and decoded before returning. Fast full traversal and narrow seek use identical payloads. Stage local output privately and sync then link without overwrite. Diff compares committed hashes only. Same-geometry edits copy authenticated payloads and recompress boundary tiles. Target under 256 MiB RSS, full latency within 3% of LP01 and narrow gains at matched sizes. Compare independently before claiming. No orchestrator, tenant sharing or runtime migration.

## M1 implementation

Neon challenged shifted edits, size accounting, memory and digest semantics. Changed to 32 entries per page with committed variable row counts, a 256 KiB hard tile limit, 8 MiB footer limit, domain magic, exact coverage, and 2 jobs per lane in flight (1 to 8 workers). Encoded hash covers codec tag. Metadata-only diff will require matching tile shapes. Write to a private directory with the existing atomic no-overwrite helper. No power-loss durability guarantee. Preliminary feasibility thresholds for experimental collective and geometry predictors are at least 5% smaller than matched independent encoding on all four real captures including metadata, without more than 3% slower full reads. Do not promote from synthetic data.

## M2 edits and M1 fixes

Both round-trip and edit tests pass. Added new adversarial cases. Geometry::check restricts Precision to F16/Bf16 and returns 2 * width * heads. Root commits actual grid through page tables. Hash classes use separate domain tags. Gather caches the most recent decoded tile. Prefix is a writer hint. New high-plane-only frame competes with joint encoding. Source files must be immutable. Restored raw files use the same staged flush as LP01, with no power-loss durability guarantee. Before the M3 changes, outputs with copied records transferred authenticated encoded bytes and raw commitments, without fresh decoding of whole records. Use verify before adopting. No guarantee that edits preserve model semantics.

## M3 security, scale and feasibility

Neon challenged copying opaque records. Strict edits now verify decoded commitments even for unchanged selected tiles. Explicit --reuse-verified trusts earlier decoded checks, validates encoded bytes and reports copied_without_decode. Added a cache for adjacent donor and repacking reads, a bounded low-byte compression probe, positional Unix reads and an eight-table cache. Repeated edits may fragment the index. Repack before hitting the tile limit. Edits are serial.

The first scale run mixed binaries across a format revision and the final range read correctly failed pin validation. The corrected [100 GiB sparse run](scale.txt) used a private copy of one binary. Pack and full verify completed with peak RSS 40,271,872 and 10,125,312 bytes. The last eight V rows of layer 31 matched. The source was all zeros, so this tests indexing and process memory only. Full verification decompresses every record and checks both digests. It does not publish a 100 GiB raw file.

[Prediction probe](predict.txt) columns give the directory, independent bytes, best lag predictor, best same-kind prior stream and a second capture as an external reference. All include a 72-byte entry and tag per tile. The prototype uses an optimistic minimum of raw, split and joint coding, adds four bytes per external reference and excludes root and base storage. The lag, preceding stream and separate-prompt predictors saved less than 1% even on that basis. No production predictor or cross-tenant references. Two prompts per model cannot establish performance across thousands of related sessions.

## M4 follow-up

Both handles must explicitly permit trusted reuse during splice. Patch always decodes the donor rows. A new sparse fixture exercises the maximum tile count and a corrupt page at that limit. The writer now targets at least 64 KiB or 128 rows subject to the 256 KiB cap to reduce excess decoding in short streams. The development version is 0.10.0. PX01 remains opt-in. The 3% full restore gate applies to one worker on each capture. Independent prefixes, shifted reads and tails must be reported even if slower.

## M5 revised grid and full reads

Neon challenged regressions on Qwen, where 164 tokens at 256 bytes per row still left all 156 non-prefix rows together. The failing test now includes that row width. Streams up to 256 tokens target 128 rows subject to the same byte cap. Full walks read one bounded page of payloads at once and share its bytes across workers. Opening rejects page spans too short for even two bytes per tile. The CLI requires explicit donor consent in addition to base consent for splice reuse. Patch donor bytes always go through normal decoding. Gather syncs its staged output.

### Measurement protocol

The v0.9.2 binary saves LP01 with zero overhead and runs its optimiser with a 2% budget, nine prefix requests per full restore. PX01 packs the same bytes directly. Compare actual file sizes to the LP01 budget. PX01 has no planner enforcing this budget. The same candidate-linked harness reads both formats, using the existing LP01 implementation. No cache eviction or CPU isolation. The host was shared and busy. The one-time save and planning timings include CLI startup and are descriptive only.

Use 20 seeded shuffled paired trials after one discarded round. Each process warms up once then takes the median of three measurements. Compare the median paired time saving, with quartiles, separately from the absolute time medians. Full restores include opening, writing and atomic publication. Windows request eight tokens across every stream at offsets zero, 80 and the last eight on reused handles. Also measure opening a fresh handle for the prefix, then reading all rows via windows without file publication as a diagnostic. Check bytes outside each timer. The px and plain rows use one worker with an eight-token prefix or none respectively. The px4 row uses the same prefix file with four workers for full restores only. LP01 uses one worker. This comparison spends extra CPU parallelism. It does not establish a speedup at equal CPU cost.

## Initial results at 65c937e

[Raw trials](results.jsonl) and [time distributions](results.txt) include the no-prefix control. Each percentage in the timing columns is median paired time saved against LP01. Negative means slower. Sizes include the index.

| Capture | Raw bytes | LP01 bytes | PX01 bytes | Smaller than raw | Full, 1 worker | Full, 4 workers | Prefix | Shifted | Tail | Fresh prefix | All via windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16 | 21364736 | 14813088 | 14804388 | 30.7% | -23.5% | +63.9% | -43.5% | -7.7% | +7.1% | -21.8% | +4.0% |
| phi-f16 | 21364736 | 18481817 | 18220414 | 14.7% | +15.8% | +72.1% | +93.3% | -11.3% | +25.8% | +92.6% | -19.6% |
| qwen-bf16 | 2015232 | 1367279 | 1419929 | 29.5% | -32.3% | -0.1% | +85.0% | -30.5% | +4.8% | +83.1% | -19.7% |
| qwen-f16 | 2015232 | 1753897 | 1733736 | 14.0% | -6.1% | +12.6% | -86.3% | -7.6% | +15.8% | -67.5% | -8.3% |


**Decision** Keep PX01 opt-in. Three of four one-worker medians missed the target. The two Qwen tail medians moved from large regressions to modest gains after using smaller tiles. The LP01 planner also selected a different layout for Qwen BF16 between runs. Its budget was 1,394,624 bytes, exceeded by 25,305 bytes on PX01. The other three PX01 files fit. Shifted reads remained slower on every capture. The distributions on this shared machine are too wide to demonstrate a 3% margin. These are warm file measurements, without a cold disk, GPU import, live inference or uncompressed reload baseline. The all-rows diagnostic also uses a different read API, so subtraction cannot isolate publication time.

The last code change after timing was restricted to buffering gather output. The timed methods do not call gather. The existing Zstd wrapper already caches thread-local decompression contexts with shutdown fallback. Additional regression cases cover publication races, Unix file permissions and symlinks, and 256 requests across ten pages repeatedly evicting cached tables.

### Memory and edit stress

[Per-capture peak RSS](rss.txt) was below 18 MiB for all four captures on the single-worker pack and one- and four-worker restore paths. The CLI runs in a separate process. These are absolute process measurements and exclude the OS file cache. They do not measure memory in a live inference engine.

The [repeated-stream test](large.txt) expands the same captured Phi BF16 streams 104 times to 2,221,932,544 bytes. The file took 1,538,201,686 bytes. Peak RSS was 32,342,016 bytes on pack and 64,667,648 on the first full restore. A byte comparison passed. Both an unaligned strict splice and explicit reuse of 8,448 tiles restored exactly, including every row outside the edit. The peak across all those operations was 72,761,344 bytes. This exercises multi-GiB file I/O with nonzero input. Repeated streams do not establish savings on naturally long conversations. The one-off timings include other machine activity and are unsuitable for speed claims.

### Review conclusions

Keep both encoded and decoded checks on strict reads. Skipping the first would let altered encodings reach the decompressor. This earlier revision cached up to eight page tables. The [frozen comparison](FROZEN.md) tests sixteen. The four timed captures have fewer than eight pages each, so direct-mapped cache collisions do not explain their latency. The current eviction test checks twenty pages separately. No production migration, scheduling or runtime inference behavior is added.

### Local coverage

On Apple Silicon, 293 all-feature release tests and two explicitly ignored tests passed, including 12 paged tests. The sparse maximum-index test opens the full 4,194,304-tile directory and rejects a bad table on access. It does not decode four million real tiles. The separate 100 GiB check decodes 409,664 tiles. The cross-platform CI matrix is configured. No hosted results are claimed.

## Reproduction

Use macOS on Apple Silicon for the RSS commands. From v0.9.2 build the locked release CLI and copy it to target/base. Follow validation/checkpoint-v0.9.1/prepare.py for README and CHANGELOG capture directories in target. Check hashes against validation/checkpoint-v0.9.1/captures.txt. Use Python 3 with assertions enabled.

```sh
V=validation/checkpoint-v0.10.0
python3 "$V/verify_inputs.py"
bash "$V/build.sh"
bash "$V/predict.sh"
python3 "$V/bench.py" >target/results.jsonl
python3 "$V/report.py" target/results.jsonl
python3 "$V/rss.py"
python3 "$V/large.py" 104
python3 "$V/scale.py" 100
```

The last command requires sparse file support. The large edit test needs about 9 GiB free. Neither test runs in CI.

## Follow-up checklist

- [x] Recycle per-worker planes and ordered output buffers. Preserve exact lengths and private publication.
- [x] Adapt the grid to row width and stream length. Check encoded sizes against v0.9.2.
- [x] Avoid repeated frame parsing. Retain both SHA-256 commitments on strict paths.
- [x] Review with Neon, test hostile frames and buffer reuse, compare against the original candidate and LP01, repeat RSS checks.

### Revised decoder and initial 2 KiB tail experiment

The original v0.10.0 candidate is commit 65c937e. The 2 KiB layout is superseded by the 4 KiB layout below. The first review challenged a mirrored prefix heuristic, the working set, and reuse on edit paths. The intermediate writer used row width and remaining rows to target a final 2 KiB (rounded up to a row) only where two body tiles already suffice and the enlarged first tile fits in 64 KiB. No model or token ID is special. For tiles up to 64 KiB compare joint and split coding directly. This spends additional compression work. The previous cut still decodes. Shape-sensitive diff may require a repack first.

Workers keep private plane storage. The ordered pipeline returns raw storage for reuse after emission, with at most two pending tiles per lane. Full reads recycle pages only when the Arc has no outstanding readers. Edits use private scratch for strict copies and boundary decoding. Window scratch never acts as proof of verification. The decoder validates encoded bytes and a single exact frame once, checks decompressed length into the bounded slice, then verifies decoded bytes. The fast-path Zstd wrapper already uses a thread-local context with a shutdown fallback. No digest is omitted.

### Repeat the paired comparison

Prepare target/base and the eight inputs as above. At 65c937e run the build script and save target/measure as target/prevmeasure and target/release/qatq as target/prev. Then build the current revision in the same environment. Use Python 3.9 or later.

```sh
V=validation/checkpoint-v0.10.0
python3 "$V/verify_inputs.py"
bash "$V/build.sh"
python3 "$V/bench.py" --prior >target/reuse.jsonl
python3 "$V/report.py" target/reuse.jsonl
python3 "$V/paired.py" target/reuse.jsonl
python3 "$V/verify_cost.py"
```

Each capture has one LP01 plan held fixed across the six shuffled variants. The planner can pick different layouts across runs. Compare only within the new run. The prior and prior4 rows use the old binary and harness. The new LP01 timing uses the original LP01 reader code linked into the new harness. Each PX01 generation also restores the other's output and compares against the raw capture. A pilot comparison was interrupted after its first capture to replace the initial cut rule. Its measurements are excluded.

### Intermediate measurements with the 2 KiB target

[Raw trials](reuse.jsonl) and [time distributions](reuse.txt) include the no-prefix control. Each percentage in the timing columns is median paired time saved against LP01. Negative means slower. Sizes include the index.

| Capture | Raw bytes | LP01 bytes | PX01 bytes | Smaller than raw | Full, 1 worker | Full, 4 workers | Prefix | Shifted | Tail | Fresh prefix | All via windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16 | 21364736 | 14810710 | 14804388 | 30.7% | -23.4% | +53.6% | -1.6% | +11.2% | +9.5% | -40.7% | -5.0% |
| phi-f16 | 21364736 | 18483564 | 18220414 | 14.7% | +2.1% | +59.4% | -34.0% | -9.2% | +26.8% | -31.8% | -12.5% |
| qwen-bf16 | 2015232 | 1393728 | 1390333 | 31.0% | +3.7% | +29.8% | +87.5% | -11.0% | +64.7% | +86.8% | -0.7% |
| qwen-f16 | 2015232 | 1754551 | 1724788 | 14.4% | +15.8% | +24.8% | -107.8% | -11.8% | +63.8% | -37.5% | -4.2% |


All four revised prefix files met the LP01 budgets. Compared with [the prior PX01 build](paired.txt), Qwen BF16 shrank by 29,596 bytes and Qwen F16 by 8,948 bytes. Both Phi files kept their sizes. Qwen tail time fell by 55.8% and 50.8% versus the prior build. Its shifted F16 window took 13.1% longer. The four-worker full restore comparisons spend extra CPU parallelism relative to LP01.

**Decision** Keep PX01 opt-in. The one-worker full restore time on Phi BF16 missed the 3% threshold. For all four captures the interquartile range of one-worker full restore time saved spans zero, both versus LP01 and versus the previous PX01 implementation. No uniform speedup is established. Qwen F16 prefix latency remains a concern, with median times of 0.368 ms versus LP01 at 0.183 ms. These are warm-file measurements from a shared Apple Silicon machine.

### Review follow-up

The same process measured both grid generations in an additional run on all eight raw captures. These tests use the same final reader for both generations to separate layout from code version. The four-capture comparison above preceded the last internal change to express successful framing validation as a checked tile type and retain patch and gather scratch. The larger comparison below uses that change. Each PX01 file requests an eight-token prefix per stream. Use all 12 rounds after one warm-up, rotating and reversing the three formats. Verify the restored file and every stream window against raw bytes outside the timer. Trials cover 4, 8, 16 and 32 tokens at the tail and 13 tokens starting at offset 37. The LP01 planner runs afresh for this independent experiment.

The [100 GiB stress run](reuse-scale.txt) used 34,422,784 peak resident bytes to pack and 7,028,736 to verify, with an exact tail gather. The [2.07 GiB repeated capture](reuse-large.txt) restored exactly after both strict and verified-reuse splices. These runs precede the final type and scratch-lifetime changes. Timings overlap other validation and only test correctness and memory bounds.

After preparing the three executables and inputs as above, build the revised library and run the broader comparison.

```sh
rustc -O --edition 2024 "$V/windows.rs" -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/windows
python3 "$V/windows.py" >target/windows.jsonl
python3 "$V/windows_report.py" target/windows.jsonl
```

### Final layout

The [eight-capture pilot](pilot-windows.txt) exposed a 16-row tail crossing the 2 KiB cut on Qwen. Those requests took over four times as long as on the original PX01 grid. The final target is 4 KiB rounded up to whole rows, still bounded by the two-tile and 64 KiB checks. The new comparison also times a separate four-worker PX01 restore after the window measurements. This uses the same one-worker LP01 full restore as the denominator. The comparisons use the same final decoder on both PX01 grids. This tests the effect of layout, separately from the earlier comparison using two binaries.

Neon reviewed the buffer ownership, encoded and decoded checks, edit paths and failure handling. The checked-tile type binds frame validation to the immutable payload. On a decoded digest mismatch the output length is cleared before the error propagates. No output buffer is published on failure. Clearing the length does not securely erase memory. Tests exercise failed edits, malformed raw and Zstd data, authenticated malformed frames in trusted reuse, bad donor commitments, cache eviction and repeated reads after errors.

### First 4 KiB run

The [eight-capture report](windows.txt) and [raw trials](windows.jsonl) cover the 4 KiB layout before the final internal hardening. All percentages below are median paired time saved against v0.9.2 LP01 using one worker. Negative values mean slower. Four workers consume extra parallelism. Headroom is the LP01 budget minus actual PX01 bytes, including the index.

| Capture | Headroom (bytes) | Full, 1 worker | Full, 4 workers | Prefix 8 | Tail 8 | Tail 16 | Tail 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16-CHANGELOG | 57845 | -0.8% | +23.0% | -27.5% | +6.3% | +1.0% | -5.2% |
| phi-bf16-README | 10102 | -23.0% | +26.7% | -23.4% | +4.9% | +5.4% | -423.1% |
| phi-f16-CHANGELOG | 231629 | -2.1% | +40.8% | +92.0% | +8.1% | +12.6% | +8.0% |
| phi-f16-README | 264315 | -3.4% | +49.8% | -40.7% | +23.7% | +22.8% | -341.9% |
| qwen-bf16-CHANGELOG | -16066 | -7.3% | +30.3% | +85.8% | -14.8% | -15.3% | -13.3% |
| qwen-bf16-README | 1290 | -3.3% | +26.7% | +85.5% | +35.6% | +34.6% | -347.4% |
| qwen-f16-CHANGELOG | 18634 | +1.5% | +27.3% | -83.8% | +0.2% | +1.7% | +0.1% |
| qwen-f16-README | 28106 | +2.8% | +38.1% | -83.6% | +43.3% | +43.5% | -292.8% |

**Keep PX01 opt-in.** Seven files fit. The shorter Qwen BF16 CHANGELOG capture exceeded the LP01 budget by 16,066 bytes. The one-worker gate failed on four captures. Tail requests of 32 rows crossed a tile boundary on the README captures, taking 3.9 to 5.2 times LP01 latency. Smaller reads improved on the two Qwen README captures, including the previously regressing 16-row reads. Large differences relative to LP01 can reflect its planner's choice of cuts. Inspect the prior-grid rows for the effect of the new layout alone. The shared machine and warm file cache limit the conclusions. No cold-storage or throughput guarantee.

[Process RSS](final-rss.txt) stayed below 18 MiB across the four primary CLI runs at each worker setting. In a separate [verification control](verify_cost.txt), both binaries restored the same 489 MiB file and passed a byte comparison. The previous binary packed the file. Twelve randomized single-worker verification pairs after warm-up had median CPU times of 0.49 and 0.48 seconds respectively, with 2.0% median paired CPU time saved. The lower quartile was zero. Wall-clock medians were 0.50 and 0.49 seconds. The macOS timer prints hundredths of a second, so the measured change is small relative to its precision.

### Confirmation run

After Neon’s follow-up, the checked-tile constructor is private to the validation module. The decompressor clears output length on codec failures as well as digest failures. Patch scratch is recycled and gather and repack return reusable storage after success. No changes were made to the 4 KiB cut or the LP01 comparison method between the last two measurements.

See [paired results](confirmation.txt), [trials](confirmation.jsonl), [CLI memory](confirmation-rss.txt), [verification cost](confirmation-cpu.txt), [large-file edits](confirmation-large.txt) and [sparse validation](confirmation-scale.txt). The table shows median paired time saved versus one-worker LP01. Four-worker PX01 trades extra parallelism for latency. The extra columns compare 8- and 16-row tail reads. Negative values mean slower.

| Capture | Headroom (bytes) | Full, 1 worker | Full, 4 workers | Prefix 8 | Tail 8 | Tail 16 | Tail 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16-CHANGELOG | 57845 | -4.1% | +7.1% | -34.8% | -1.3% | -10.4% | -0.2% |
| phi-bf16-README | 10102 | -7.6% | +31.8% | -31.5% | +22.9% | +15.5% | -355.9% |
| phi-f16-CHANGELOG | 231629 | -4.0% | +8.1% | -16.7% | -8.3% | +1.9% | -6.9% |
| phi-f16-README | 264315 | -2.6% | +42.1% | -31.2% | +26.2% | +33.9% | -352.8% |
| qwen-bf16-CHANGELOG | -16066 | +9.7% | +18.4% | -31.0% | -25.5% | -18.0% | -10.2% |
| qwen-bf16-README | 1290 | -2.7% | +26.9% | -57.1% | +35.2% | +34.6% | -338.9% |
| qwen-f16-CHANGELOG | 18634 | -3.5% | +17.6% | -87.1% | +2.2% | +1.9% | -4.7% |
| qwen-f16-README | 28106 | +8.8% | +33.2% | -76.4% | +44.5% | +45.3% | -266.7% |

**Final decision** Retain opt-in status. The three percent single-worker limit was missed on four captures. Four-worker median time saved was 7.1% to 42.1% versus the serial LP01 baseline. All prefixes were slower in this confirmation run and the 32-row penalty remained on the four primary captures. The shorter Qwen BF16 capture exceeded the storage budget by 16,066 bytes again. All other captures fit. Hardware load and LP01 planning variability prevent a general speed claim.

Across 12 paired verification trials the median CPU saving on the same 489 MiB file was 3.1%, with quartiles of 0.8% and 5.2%. Paired wall time was 0.8% slower with quartiles spanning zero. No reliable latency gain was established for verification alone. Each comparison uses the median of within-trial percentage changes, which can differ from comparing the two standalone medians.

Final local coverage included 301 tests with the two ignored tests run explicitly, Rust 1.96, the no-default feature check, Clippy, local advisory database audit, CLI walkthroughs and cookbook. No hosted CI or isolated host measurements. The repeated-stream test and 100 GiB sparse test passed again. The latter used 35,143,680 peak resident bytes to pack and 6,963,200 to verify.
