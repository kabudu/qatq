# QATQ v0.10.0 working checklist

- [x] Design review and baseline. Preserve existing formats and commands.
- [x] Paged lossless KV files with bounded memory, parallel encoding and full restore plus verified token windows.
- [x] Gather, slice, diff, patch, splice and repack. Skip decoding complete reused tiles only with explicit prior verification.
- [x] Challenge collective and geometry prediction on captures before any promotion.
- [x] Adversarial tests, matched controls, memory and scale checks, Neon review and fixes.
- [ ] Promotion gate remains open. Improve one-worker and shifted reads, meet every size budget and confirm on an isolated machine.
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

## Measured results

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

Keep both encoded and decoded checks on strict reads. Skipping the first would let altered encodings reach the decompressor. Index caching is bounded to eight page tables. The four timed captures have fewer than eight pages each, so direct-mapped cache collisions do not explain their latency. The ten-page eviction test checks correctness separately. No production migration, scheduling or runtime inference behavior is added.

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
