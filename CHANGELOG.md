# Changelog

All notable changes to QATQ are recorded here.

## 0.10.0 - 2026-12-27

### Added

- Add opt-in [workload-aware tile planning](docs/PAGED.md#choose-cuts-from-a-workload) for PX01 with a hard file size ceiling and verified replay.

- Add opt-in [paged KV files](docs/PAGED.md) with bounded parallel pack and restore, authenticated windows, ordered gather, slice, splice, patch, repack and index comparison.

- Verify adjacent encoded tiles together on eligible Linux ARM64 CPUs during single-worker PX01 reads. See [measurements and limitations](validation/checkpoint-v0.10.0/PAIRED.md).

## 0.9.2 - 2026-12-21

### Added

- Add [opt-in offline LP01 planning](docs/WORKLOAD_PLANNING.md) with weighted token windows, adaptive shared boundaries, incremental payload reuse and efficiency reports. Existing save and optimize defaults stay unchanged.
- Add verified token reads, whole and scoped identity receipts, and comparison of independently trusted prior commitments.

## 0.9.1 - 2026-12-20

### Added

- Improve LP01 planning with separate byte planes in one compatible frame, direct interleaving into verified staging buffers and accelerated tile verification on Apple Silicon macOS. Report when shared dictionary storage pays off.

- Add opt-in [restore-aware planning](docs/CHECKPOINT_V0_9.md#restore-aware-planning-v091), verified LP01 rewrites, content equivalence, analysis and experimental dictionary-bound QD01 files.

## 0.9.0 - 2026-12-15

### Added

- [Get started](docs/START_HERE.md) with short tensor and checkpoint commands, four save profiles, measured recommendations, contextual help, shell completions and machine-readable receipts. Older command forms and wire formats remain available.

- Export a verified generation into a single LP01 file, restore ordered layers with bounded workers or choose the smaller of LP01 and standalone PB01 for a dense llama cache. See [single-file checkpoints](docs/CHECKPOINT_V0_9.md#single-file-checkpoints).

- Add an opt-in LG01 store for exact incremental and branched KV generations, head and layer transforms, bounded progressive restoration, reversible geometry predictors and automatic codec selection. See the [usage guide](docs/CHECKPOINT_V0_9.md#living-checkpoints).

- Introduce opt-in CL01 collections for matching f16 and bf16 exports. Share verified blocks within a batch, select predictive XOR per tile, and optionally embed a trained channel profile.
- Add aligned borrowed reads, independent per-member status, caller-owned restore destinations and XD01 diff, invert, compose, rebase and apply. See the [0.9.0 guide](docs/CHECKPOINT_V0_9.md). Existing formats and defaults remain available.

### Maintenance

- Update locked libc, SHA-256, Zstd and LZ4 dependencies and refresh the Rust toolchain action used for fuzzing.

## 0.8.0 - 2026-12-13

### Added

- Add `portable select` and `resolve` for v1-based checkpoint selection, with separate cold, aligned append and repartitioned append benchmarks.
- Report the profiler process peak RSS on macOS and Linux and support an optional publication threshold.
- Add opt-in content-defined f16 and bf16 bundles with standalone or one-base restore.
- Compose compressed ranges and compact existing archives by snapshot name.
- Inspect independently verified sign, exponent and mantissa planes before exact restore.
- Prove arbitrary value ranges against a trusted root without sending a full index.
- Profile existing native codecs under explicit constraints. See [usage, costs and limits](docs/CHECKPOINT_V0_8.md).

### Changed

- Give concurrent checkpoint writes distinct staging names while retaining atomic publication.

### Security

- Replace pre-release PF01 with seeded PF02 range proofs. Producers must regenerate roots with a private key. Old unblinded proofs are rejected.
- Extend sanitizer fuzzing to 1 MiB inputs, file parsers, strided edits, selection and archive compaction.

## 0.7.6 - 2026-12-11

### Added

- Add opt-in dense indexed encoding for native f16 and bf16 checkpoints with `--dense-indexed-sub-blocks`. See the [checkpoint guide](docs/CHECKPOINT_V0_7.md#dense-indexed-research-prototype) for compatibility and read-cost tradeoffs.

### Changed

- Append authenticated words directly to the serial indexed restore buffer, avoiding zero-filling the result before decoding.

### Security

- Isolate macOS signing credentials from the release build process.

## 0.7.5 - 2026-12-10

### Added

- Add bounded native sub-block decoding with `--jobs` and an indexed native format for authenticated compressed slice export. Existing native encoders keep their original wire formats.

### Changed

- Verify pairs of indexed native sub-block digests concurrently on Arm systems with SHA-256 instructions to speed up full restores.

### Security

- Create CLI staging files exclusively, reject non-regular checkpoint files after opening, and bound decoder and Oracle input reads.
- Validate compressed frame sizes before decoding, exercise native checkpoints in fuzz CI, and pin third-party GitHub Actions while narrowing release token permissions.

## 0.7.4 - 2026-12-10

### Added

- Add experimental adaptive lossless sub-block encoding for standalone native f16 and bf16 artifacts, with batched, SHA-256-pinned value-range reads. See the [usage guide and benchmarks](docs/CHECKPOINT_V0_7.md#experimental-adaptive-native-sub-blocks).

### Security

- Require Zstd 0.14.3 or later to keep downstream dependency resolution on the patched side of [RUSTSEC-2026-0391](https://rustsec.org/advisories/RUSTSEC-2026-0391.html).

## 0.7.3 - 2026-12-09

### Added

- Report which single contiguous payload gaps a selected checkpoint restore can survive, with an example of the smallest gap that prevents recovery.
- Add an opt-in `--parity-layout spread` companion index builder that separates nearby objects across parity stripes.

### Changed

- Reuse verified checkpoint objects and stripe members across restore windows with bounded memory.
- Update Serde to 1.0.230 to replace the yanked Serde, serde_core and serde_derive 1.0.229 packages.

## 0.7.2 - 2026-12-08

### Changed

- Reuse authenticated archive range bytes and combine nearby reads during parity repair. Fall back to exact reads after two rejected combined requests per restore.

## 0.7.1 - 2026-12-08

### Added

- Add opt-in bounded parallel workers for independent checkpoint packing and verified v1/v2 restore through `--jobs`.

### Changed

- Combine nearby payload and delta-base reads during selective archive restores, with bounded gap reads, verified caches, and exact-read fallback before parity repair.

### Security

- Require serde_json 1.0.157 or later for the fixes in RUSTSEC-2026-0649 and RUSTSEC-2026-0650.

## 0.7.0 - 2026-12-07

See the [v0.7 checkpoint guide](docs/CHECKPOINT_V0_7.md) for commands, Rust usage, and limits.

### Added

- Produce receiver-specific exact checkpoint manifests with bounded multi-base planning and shared transfer costs.
- Create authenticated companion indexes for block and tensor-token range reads from existing archives through a caller-supplied positional reader.
- Add optional archive parity that prioritises shared objects and can repair a damaged base during a selected restore.
- Canonicalise dense KV layout permutations and byte order per block for deduplication, and reconstruct source layouts exactly.
- Add an opt-in native f16/bf16 block codec with raw fallback, bounded decode, and SHA-256 verification.

## 0.6.0 - 2026-12-06

### Added

- Added opt-in exact checkpoint deltas against verified, independently stored base blocks.
- Added Rust and CLI checkpoint transfer planning with validated object names and encoded byte counts.
- Added indexed multi-snapshot checkpoint archives with shared exact objects, selective reads, and portable or delta checkpoint export.

## 0.5.0 - 2026-12-01

### Added

- Added an opt-in checkpoint workflow for independently verified tensor blocks, selective reads, and resumable imports with exact byte restoration.

## 0.4.5 - 2026-11-24

### Changed

- Accelerated exact tensor encode and decode with byte-plane transforms, reusable Zstd contexts, and buffered QATC I/O.
- Improved lossless compression by flushing byte planes within a standard Zstd frame. Default QATQ and QATC output remains readable by QATQ 0.4.4.

## 0.4.4 - 2026-10-26

### Changed

- Updated the locked Zstd dependency from 0.14.2 to 0.14.3.
- Retained existing compression interfaces, QATQ and QATC formats, and research tool contracts.

## 0.4.3 - 2026-10-22

### Changed

- Updated Zstd to 0.14.2, num-bigint to 0.5.1, SHA-2 to 0.11.1, and serde_json to 1.0.154.
- Updated release artifact upload and download actions to 7.0.2 and 8.0.2.
- Retained the existing QATQ and QATC wire formats, public APIs, and Capacity Oracle certificate semantics.

## 0.4.2 - 2026-08-01

### Added

- Added the feature-gated `qatq-kv-geometry` research binary with versioned capture and result contracts, bounded exact or deterministic-sampled pair analysis, norm, cosine, angular, duplicate, spectral, and descriptive binary metrics.
- Added a reproducible 36-profile llama.cpp evidence corpus spanning Qwen2.5 and Phi3 families, three prompt and context regimes, f16 and bf16, selected layers, all KV heads, and three partition layouts.

### Changed

- Froze further Capacity Oracle theorem expansion after the geometry gate found high real-capture correlations and no defensible application capacity requirement; Capacity Oracle certificate semantics remain unchanged.

## 0.4.1 - 2026-08-01

### Added

- Added a pinned, network-disabled SageMath 10.6 implementation that separately
  reproduces all 27 published binary Hamming and spherical Rankin certificate
  rows without importing QATQ code or expected numeric answers.
- Added a deterministic differential corpus with requests, certificates,
  SHA-256 manifests, exact per-row comparisons, environment versions, and a CI
  gate against the published machine-readable results.

### Changed

- Distinguished certificates that are checkable by QATQ, reproduced by
  separate software, and externally reviewed by a person. No completed external
  human review is claimed.

## 0.4.0 - 2026-08-01

### Added

- Added the feature-gated `qatq-oracle` binary and `qatq::oracle` library API for
  strict binary/spherical capacity requests, deterministic normalization, and
  SHA-256 request binding.
- Added independently checkable finite impossibility certificates for the exact
  binary Hamming bound and spherical Rankin bounds at maximum inner product
  `s <= 0`.
- Added fail-closed certificate checking, adversarial schema/arithmetic tests,
  logical exit statuses, and atomically published evidence bundles.

### Changed

- Cargo-dist production archives now enable the `oracle` feature and include the
  separate `qatq-oracle` executable without changing QATQ or QATC wire formats.

## 0.3.0 - 2026-07-25

### Added

- Added production shape-aware strided-XOR byte-plane Zstd encoding for native
  f16/bf16 tensors through
  `try_encode_qatq_exact_tensor_le_with_stride_hint` and CLI
  `--stride-elements`.
- Added exact strategy identifier `10`,
  `QatqExactStrategy::StridedXorBytePlaneZstd`, validated stride metadata,
  corruption coverage, deterministic experiment fixtures, and release
  evidence.

### Changed

- The shape-aware path uses a conservative sample-compression classifier to
  select ordinary byte-plane or strided-XOR Zstd before one full compression
  pass. The default no-hint encoder performs no strided probing.

## 0.2.1 - 2026-07-25

### Changed

- `qatq encode` now defaults to the production `qatq-exact` mode when `--mode`
  is omitted. Explicit comparator and research modes remain available through
  `--mode`.

## 0.2.0 - 2026-07-25

### Added

- Added a sparsity-gated adjacent-XOR byte-plane Zstd strategy for native f16
  and bf16 tensors. A bounded sample of 4,096 words across 64 consecutive
  windows avoids full residual allocation for unsuitable inputs; the reversible
  predictor is selected only when both the sample and complete residual stream
  contain more than half zero bytes.
  Original bytes remain exact and the existing byte-plane Zstd path remains the
  fallback.
- Added a native f16/bf16 exact round-trip fuzz target and exhaustive ordered
  coverage of every 16-bit word pattern.

## 0.1.5 - 2026-07-22

### Fixed

- Preflight the caller-authenticated decoded byte length against QATC aggregate
  limits before the exact-byte decode API attempts its output allocation.
- Reject empty default llama.cpp model paths as missing configuration instead
  of misreading the repository directory as a model.

## 0.1.4 - 2026-07-22

### Added

- Added exact opaque byte QATC encode, decode and bounded chunk-visitor APIs.
  They preserve the existing QATC v2 wire format, require the surrounding
  protocol's authenticated byte length, and reject non-canonical padding.

## 0.1.3 - 2026-07-22

### Fixed

- Prevented the crates.io publication path-scrub guard from matching its own
  workflow source on runners whose search includes hidden directories.

### Added

- Added an opaque `u32` QATC chunk visitor that validates the complete
  container before callbacks and materialises only one decoded chunk at a time.

## 0.1.2 - 2026-07-22

### Added

- Added exact opaque `u32` QATC encode/decode helpers for non-tensor protocols.
- Added public, resource-bounded QATC chunk metadata inspection so integrations
  can validate decoded counts and canonical chunk layout before body decoding.

## 0.1.1 - 2026-06-23

### Fixed

- Removed local absolute llama.cpp/model paths from scripts and documentation
  included in the crates.io source package. Runtime benchmark scripts now use
  documented environment variables for local model locations.

## 0.1.0 - 2026-06-22

### Added

- Added a standalone generated public fixture corpus and manifest so QATQ can
  benchmark and validate itself without external runtime captures.
- Added explicit benchmark gate policies for production KV throughput readiness
  competitive compression, and fixed-us latency-budget analysis.
- Added production chunk metadata/restore helpers for runtime integrations.
- Added native exact f16 and bf16 tensor byte support.
- Added direct external KV/tensor benchmark adapters and runtime evidence
  documentation for exported LLM cache migration artifacts.
- Added deterministic KV stress coverage and scheduled fuzzing workflow
  scaffolding.
- Added cargo-dist GitHub Release automation with cross-platform archives,
  checksums, shell installers, and signed/notarized macOS release artifacts.
- Added manual crates.io publication workflow guarded by the `crates-io`
  environment and an explicit expected-version check.
- Added a technical whitepaper connecting the original quaternion TurboQuant
  foundation to the current exact QATQ/QATC product surface.
- Added open-source readiness files, issue/PR templates, Dependabot
  configuration, and QATQ brand assets.

### Changed

- Made `qatq-exact` and the `QATC` container the primary exact QATQ product
  surface.
- Moved the crate to Rust 2024 edition with an explicit MSRV/toolchain record.
- Scoped lossless claims to QATQ exact and QATC, with lossy Phase 1 and
  TurboQuant paths retained as research/baseline comparators.
- Recorded API/CLI freeze status for the initial public release.
