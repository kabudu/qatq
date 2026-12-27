# Single-core paired verification on Graviton4

- [x] Reproduce the pinned Qwen workloads and profile both readers.
- [x] Check paired SHA-256 against RustCrypto and review with Antigravity Neon.
- [ ] Run Linux ARM64 integrity tests and the portable release suite.
- [ ] Compare all eight captures with v0.9.2 and faf81e9.
- [ ] Review results, verify cleanup and push evidence.

## Scope

Linux on little-endian AArch64 can verify two neighboring encoded tiles on the same core using SHA2 instructions. Each input must contain at least 1,024 bytes and fit the maximum encoded tile length. Ineligible pairs and odd final records use the original verifier. No changes to the planner, encoder, file format, public API, default selection, multi-worker schedule or selective reader. The planner and PX01 remain opt-in.

On a Qwen F16 README sample of 500 full restores with byte comparisons, perf attributed about 64% of sampled user cycles to RustCrypto's ARM SHA-256 compression function. The prior code already used hardware acceleration. A separate 256 KiB output batching trial in the [earlier run](GRAVITON.md) had negligible impact.

The paired path interleaves independent SHA-256 instruction chains while both inputs have full blocks. Each lane uses its own state, block schedule, original length and padding. RustCrypto processes the unmatched blocks and final padding. Both ordinary domain-separated encoded commitments must match before framing and decoding. Each decoded tile still receives its own full decoded digest check before advancing the private output watermark. No additional workers or retained payloads are involved. A malformed second payload can now fail before the first tile is decoded. Publication still requires complete success.

## Validation

Neon challenged the runtime gate, length arithmetic, test coverage and labeling of preliminary numbers. The implementation bounds the bit count using the existing tile cap. Differential tests compare both lane orders with RustCrypto across every tail length, offsets 0 through 15, asymmetric lengths, the maximum tile, fallback thresholds and both padding cases. Fault injection targets either lane including header, block boundaries, final byte and a malformed frame with a matching encoded commitment. The existing native Linux ARM CI job runs all features. Its presence does not establish a hosted pass.

Use the [frozen protocol](FROZEN.md) with faf81e9 as the previous PX01 checkout in place of 7d95ef4. Build all three independently with Rust 1.96 and locked default release features. Keep the three separate reader binaries. Prepare once and compare on the same VM.

```sh
V=validation/checkpoint-v0.10.0
bash "$V/frozen.sh"
taskset -c 3 python3 "$V/frozen.py" prepare
taskset -c 3 python3 "$V/frozen.py" measure 2 >target/results.jsonl
python3 "$V/frozen_report.py" target/results.jsonl
```

The previous reader and v0.9.2 generated the inputs ahead of the candidate run. Both the matched and strict candidate four-worker plans must reproduce the archived pins and file lengths. Full restores are timed through atomic publication, with the byte comparison outside the timer. The mixed test weights full, prefix, shifted and tail requests 1, 4, 2 and 3. The fresh-handle estimate combines the first timed sweep and the separately timed full restore. A fresh handle still reads warm files.
