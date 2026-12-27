# Single-core paired verification on Graviton4

- [x] Reproduce the pinned Qwen workloads and profile both readers.
- [x] Check paired SHA-256 against RustCrypto and review with Antigravity Neon.
- [x] Run Linux ARM64 integrity tests and the portable release suite.
- [x] Compare all eight captures with v0.9.2 and faf81e9.
- [x] Review results, verify cleanup and push evidence.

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

## Graviton4 results

[Raw samples](paired-graviton.jsonl) and [host counters and reader hashes](paired-host.txt) are included. Candidate f8e42b2 ran on a fresh c8g.xlarge in Ireland on standard EC2 tenancy, with no other user workload and no recorded increase in CPU 3 steal time. This was an isolated VM workload, not dedicated physical hardware. Files were warm. The measured candidate source hashes matched the local files. Two passes over 24 permutations produced 48 paired samples per phase and capture. The LP01 optimizer ran anew on this machine. Each of the comparisons below uses the reference chosen on this run. All PX01 plan and strict pins and sizes matched the archived receipts, including the four-worker encoding replay. The matched files retained 13.3% to 31.7% savings versus raw. All byte comparisons passed.

Each cell reports median paired time saved versus v0.9.2 LP01 unless otherwise labeled. Negative means slower. Brackets give the middle 50% of trials. The first six timing columns use matched planning. The last column uses the independent no-growth cap.

| Capture | LP01 | Full | Mixed full | Mix | Fresh estimate | Full vs faf81e9 | Strict mix |
|---|---|---:|---:|---:|---:|---:|---:|
| phi-bf16-CHANGELOG | adaptive | +8.1% [+7.9,+8.2] | +8.2% [+8.0,+8.3] | +5.7% | +2.7% | +7.1% | +5.8% |
| phi-bf16-README | adaptive | +7.1% [+7.0,+7.3] | +7.3% [+7.1,+7.4] | +5.5% | +2.8% | +5.2% | +5.5% |
| phi-f16-CHANGELOG | adaptive | +8.0% [+7.8,+8.1] | +8.0% [+7.9,+8.1] | +3.0% | -0.3% | +8.7% | -144.4% |
| phi-f16-README | adaptive | +6.5% [+6.4,+6.7] | +6.6% [+6.5,+6.7] | +3.0% | +0.1% | +6.3% | -175.6% |
| qwen-bf16-CHANGELOG | fixed | +2.2% [+1.8,+3.4] | +1.9% [+1.0,+3.4] | +66.0% | +60.4% | +4.8% | +77.1% |
| qwen-bf16-README | fixed | +1.2% [+0.4,+1.9] | +0.6% [-0.5,+1.3] | +70.2% | +61.9% | +4.7% | +70.2% |
| qwen-f16-CHANGELOG | fixed | +0.9% [-0.1,+1.7] | +1.0% [+0.0,+2.9] | +65.0% | +59.9% | +4.7% | +39.3% |
| qwen-f16-README | fixed | +0.4% [-0.4,+1.1] | +0.4% [-0.2,+2.0] | +68.9% | +61.5% | +5.3% | +9.5% |

All eight matched dedicated and mixed full medians were within the 3% tolerance. On this same VM, faf81e9 missed both thresholds for Qwen BF16 README (-3.57%, -4.30%), Qwen F16 CHANGELOG (-4.13%, -3.62%) and Qwen F16 README (-5.03%, -4.85%). The new paired path reduced dedicated restore time by 4.7% to 5.3% relative to faf81e9 on those three. Some ranges versus v0.9.2 cross zero. The result establishes parity within the tested tolerance, not a consistent lead in every trial.

Across the eight capture medians, dedicated full time fell 5.2% versus faf81e9 and 4.4% versus LP01. The mixed workload improved 3.0% versus faf81e9. The large Qwen mixed gains versus fixed-layout LP01 also include the earlier planner and repeated-window reuse. These gains should not be attributed to paired verification alone. The weighted fresh-handle estimate for Phi F16 CHANGELOG was 0.3% slower than LP01. The strict mode still has serious mixed penalties on both Phi F16 inputs. Keep the planner opt-in.

On Linux Graviton4, 16 unit and 17 integration tests passed. On macOS, 313 release-mode all-feature tests passed including explicit ignored tests. The macOS run exercises the ordinary fallback. The validation does not establish cold storage, multi-worker performance, live inference speed or hosted CI status.

Antigravity Neon reviewed the implementation and the paired results. Its review highlighted the narrow F16 margins and the difference between model families. Matched mixed workloads saved 3.0% to 5.7% on Phi and 65.0% to 70.2% on Qwen versus LP01. The test instance terminated after about eight minutes. Follow-up checks found no remaining test volume, network interface, security group or allocated Elastic IP.
