# Single-worker full restore

- [x] Verify eight capture hashes and geometry manifests. Build the v0.9.2 and 29c487e references.
- [x] Review the design with Antigravity Neon. Keep both SHA-256 commitments, frame checks and no-overwrite publication.
- [x] Implement bounded serial batches, combined page reads and in-place high-plane decoding.
- [x] Exercise all three codecs across multiple dirty batches, page changes and a late authenticated wrong decoded digest.
- [x] Compare the three release builds in separate processes and rerun the mixed and selective workload matrix.
- [x] Run the broader checks, record limitations, get the results challenged and push the evidence.

The serial walk reads the complete bounded page, authenticates the table and validates every record before using any payload offset. It borrows payloads from the same immutable read. Each tile decodes directly into a private slice. The filled length advances only after the decoded digest matches. Restore writes up to 1 MiB at a time to the private staging file. Verification alone uses 256 KiB. As before, restore publishes only on complete success and does not guarantee power-loss durability. The split-plane codec decompresses the high bytes into the destination tail and uses the existing overlap-safe interleaver. Other worker counts retain the ordered scheduler. No new wire format, encoder changes, trust options or CLI flags.

## Reproduction

Use the [planner inputs and workload](PLANNER.md). Use separate locked release builds with default features. Copy the v0.9.2 CLI and library to target/base and target/lib092.rlib. Copy the 29c487e CLI and library to target/prev and target/libprev.rlib. Keep their dependency artifacts in target/release/deps by building with the same target directory and toolchain. Build the candidate last. Run on a private filesystem with Python assertions enabled.

```sh
V=validation/checkpoint-v0.10.0
bash "$V/build.sh"
bash "$V/serial.sh" >target/confirm.jsonl
python3 "$V/serial_report.py" target/confirm.jsonl
rustc -O --edition 2024 "$V/planner.rs" -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/planner
python3 "$V/planner.py" >target/final.jsonl
python3 "$V/planner_report.py" target/final.jsonl
python3 "$V/rss.py"
python3 "$V/serial_rss.py"
# Only on a sparse-capable local volume
python3 "$V/scale.py" 100 1
```

The [original comparison](serial.jsonl) at c77398b used three processes, six permutations six times after warmup and a shared PX01 file. Both PX01 builds timed a separate verification immediately after each restore. Neon flagged the unequal cache access. Treat that run as exploratory.

The confirmation uses four persistent processes with only one active at a time. It compares v0.9.2 LP01, 29c487e planned, candidate planned and candidate ordinary pack in all 24 orders twice after warmup. Each process times open through atomic publication, checks every byte outside the timer and removes the output. The two planned readers use separate files with identical bytes. The entire restore phase finishes before verification timings begin. Each trial stores pairs of restore and verify nanoseconds. Zero means verification was not timed for that variant. The candidate must reproduce the original matched planner receipt and ordinary pack pin. The LP01 optimizer can select different layouts by timing. Each run keeps its LP01 file fixed across trials.

The separate planner matrix uses the candidate library for all readers, including the LP01 reader on v0.9.2 files. It rotates four layouts over 16 measured rounds and checks ten windows across every stream plus one-worker and four-worker PX01 outputs. Its previous column is ordinary pack, not a second decoder implementation. The mixed score weights full, prefix, shifted and tail times by 1, 4, 2 and 3. Percentages are median paired time saved. Negative values mean slower.

## Mixed workload and selective reads

The [16-round matrix](serial-windows.jsonl) used the same PX01 bytes as the previous planner run for all three layouts, verified by matching all 24 pins and lengths. Planned files stayed within all eight LP01 budgets. Savings versus raw remained 13.3% to 31.7%. The matched workload median improved 62.4% versus LP01. The median gains for prefix, shifted and tail were 88.6%, 86.3% and 45.0%. The gain varies with the selected LP01 layout and request. Phi F16 README lost 30.1% on prefix and 5.5% on tail with the adaptive LP01 layout. No blanket selective-read win is implied.

| Capture | LP01 layout | Mixed | Full 1 | Prefix 8 | Shifted 13 | Tail 32 |
|---|---|---:|---:|---:|---:|---:|
| Phi BF16 CHANGELOG | fixed | +77.3% | +5.5% | +92.3% | +88.4% | +73.1% |
| Phi BF16 README | fixed | +71.0% | +16.6% | +94.5% | +92.7% | +15.6% |
| Phi F16 CHANGELOG | fixed | +75.9% | -11.5% | +92.5% | +91.3% | +76.4% |
| Phi F16 README | adaptive | +6.2% | +14.5% | -30.1% | +2.5% | -5.5% |
| Qwen BF16 CHANGELOG | fixed | +58.4% | -22.0% | +88.6% | +28.8% | +70.6% |
| Qwen BF16 README | source | +53.9% | -1.5% | +84.7% | +84.9% | +16.8% |
| Qwen F16 CHANGELOG | source | +57.7% | +12.4% | +87.0% | +33.9% | +71.5% |
| Qwen F16 README | fixed | +66.3% | +6.2% | +88.7% | +87.7% | +19.3% |

All eight full-restore interquartile ranges cross zero. The full phase of this mixed test missed the 3% threshold twice. For example, on Phi F16 CHANGELOG the candidate ranged from 18.9 to 72.0 ms across 16 trials on the same input. Keep the results separate from the dedicated restore test.

## Dedicated single-worker confirmation

[48 trials per capture](serial-confirm.jsonl), measured on a shared Apple Silicon Mac with warm files. Time saved uses the median of paired percentages. Ratios of the separate latency medians can differ substantially under load. For example, on Qwen BF16 CHANGELOG the candidate and LP01 had unpaired medians of 3.34 and 3.04 ms.

| Capture | LP01 layout | Planned vs LP01 | Middle 50% | Planned vs 29c487e | Pack vs LP01 |
|---|---|---:|---:|---:|---:|
| Phi BF16 CHANGELOG | source | +5.1% | -10.1 to +33.1% | +6.5% | +2.9% |
| Phi BF16 README | source | +2.9% | -9.6 to +20.8% | -0.1% | -4.0% |
| Phi F16 CHANGELOG | adaptive | +11.2% | -8.9 to +28.1% | +8.0% | +18.1% |
| Phi F16 README | source | +2.7% | -11.7 to +20.6% | +0.7% | +9.0% |
| Qwen BF16 CHANGELOG | fixed | -0.5% | -19.5 to +18.4% | +6.6% | -8.0% |
| Qwen BF16 README | fixed | -0.4% | -30.0 to +19.5% | +4.9% | -1.9% |
| Qwen F16 CHANGELOG | fixed | +2.4% | -13.5 to +26.2% | +1.7% | +7.7% |
| Qwen F16 README | fixed | +2.4% | -15.5 to +14.0% | +3.6% | +9.0% |

Median paired planned restore time fell 4.3% versus 29c487e and 2.6% versus v0.9.2 across capture medians. Verification time alone fell 1.5% versus 29c487e. All eight planned point estimates met the 3% tolerance in this dedicated test. The middle half of all eight comparisons against LP01 includes both gains and losses. Ordinary pack missed the threshold twice. Keep both options experimental. No isolated-host, cold-cache or cross-platform speed claim.

The [separate RSS check](serial-rss.txt) ran rss.py on the four README captures. The largest single-worker restore process peaked at 6.75 MiB. All output bytes matched.


## Review and scope

Neon challenged the initial cache asymmetry, late failure coverage, odd lengths and exact destination sizing. The revised tests and harness cover those cases. Its final review recommended retaining the change as opt-in. The two suites generated LP01 files independently. Do not attribute differences between suites solely to scheduling. For promotion, reuse the same pinned LP01 files across suites on an isolated host and require repeatable results per capture.

The no-growth planner has a different limit from the matched planner. It stayed within ordinary pack size but exceeded the LP01 budget by 5,054 bytes on Qwen BF16 CHANGELOG. Its mixed time on Phi F16 README was 170.6% worse than adaptive LP01. Verification alone also varied, with 6.0% and 6.4% regressions versus the prior decoder on Phi BF16 CHANGELOG and Phi F16 README respectively.

The [matched RSS check](serial-all-rss.txt) compared all eight planned single-worker restores with the original files using cmp. Peak process RSS was 7.29 MiB or less. Repeating each nonzero Phi BF16 stream 101 times produced a 2,157,838,336-byte input. Ordinary pack and single-worker restore reproduced every byte at 9.32 MiB peak restore RSS. These are memory and correctness controls. They ran alongside other work and are excluded from the latency results.

The [100 GiB sparse control](serial-scale.txt) packed 409,664 tiles, verified the whole checkpoint with one worker and compared the last eight rows of stream 63. Peak verification RSS was 3.94 MiB. This zero-filled case tests bounds and traversal. It does not measure representative throughput or write a 100 GiB restored file.

All 308 release-mode tests passed including explicit ignored tests. The no-default build, Rust 1.96 all-target check, formatting, Clippy with existing warnings, offline advisory scan, first-use checks, Rust and Python cookbook and 36-profile geometry corpus passed locally. No hosted CI was run.
