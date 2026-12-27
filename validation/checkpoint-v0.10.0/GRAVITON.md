# Graviton4 validation of frozen checkpoints

- [x] Verify all eight captures and geometry files on the benchmark machine.
- [x] Compile independent release readers and check that all executable hashes differ.
- [x] Freeze a new reference selection on the idle machine before timing.
- [x] Compare 48 paired trials in each phase, with no outlier removal.
- [x] Run targeted integrity and failure-isolation checks on Linux.
- [x] Challenge results with Neon and record the per-capture decision.
- [x] Confirm temporary cloud resources are retired.

## Method

The test used one fresh c8g.xlarge EC2 virtual machine in Ireland, with four Graviton4 cores and an encrypted gp3 root volume. No other user workloads were scheduled on the VM. This is workload isolation on standard EC2 tenancy. There was no physical dedicated-host allocation. All benchmark processes inherited CPU 3 affinity and only one reader ran at a time. Builds and tests ran outside the timed interval. The files were warm. The results describe local checkpoint operations and exclude cold storage, network transfer and inference.

The [frozen protocol](FROZEN.md) used locked default-feature release builds with rustc 1.96.0. The v0.9.2 reference made its own LP01 layout choices here. The other readers were 7d95ef4 and 4df55f5. Before preparing the files, a hash comparison detected that Cargo reused one release build for both 0.10.0 revisions. We forced a rebuild of 4df55f5, relinked all three readers and verified distinct binaries before collecting any samples. The harness now rejects identical readers. When using a shared Cargo target directory, force recompilation of the package after switching source revisions, for example by touching src/lib.rs in each disposable build checkout immediately before building.

After running frozen.sh, the commands on the VM were

```sh
V=validation/checkpoint-v0.10.0
taskset -c 3 python3 "$V/frozen.py" prepare
taskset -c 3 python3 "$V/frozen.py" measure 2 >target/results.jsonl
python3 "$V/frozen_report.py" target/results.jsonl
```

All percentages below are median paired time saved. Negative means slower. Dedicated and mixed full restores must each be within 3% on every capture. The matched planner uses the LP01 byte ceiling. Strict planning uses the ordinary PX01 pack size and can choose different cuts. Mixed uses repeated requests on an open handle. The fresh estimate uses the first sweep of each request with a new handle and dedicated restore times. It is a synthetic weighted cost.

## Results

[Raw trial data](graviton.jsonl) and [host counters and reader hashes](graviton-host.txt) are included. Two passes over 24 permutations produced 48 paired trials per capture per phase. The measured CPU reported no additional steal time. All 16 matched and strict files reproduced the original planned pins and sizes with one and four encoding workers. All full and selective byte comparisons passed. Matched files saved 13.3% to 31.7% relative to raw.

| Capture | LP01 | Dedicated full | Mix | Mixed full | Repeated prefix | Mix vs 7d95ef4 | Fresh estimate | Strict mix |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16-CHANGELOG | adaptive | +0.8% | +2.3% | +0.9% | +15.9% | +3.4% | -0.9% | +2.3% |
| phi-bf16-README | adaptive | +2.1% | +3.0% | +2.2% | +16.1% | +3.2% | +0.2% | +3.3% |
| phi-f16-CHANGELOG | adaptive | -0.5% | -0.6% | -0.6% | +3.2% | +3.6% | -4.0% | -145.2% |
| phi-f16-README | adaptive | +0.2% | -0.5% | +0.2% | +1.9% | +3.1% | -3.4% | -178.1% |
| qwen-bf16-CHANGELOG | fixed | -2.3% | +65.4% | -2.6% | +93.0% | +11.5% | +59.7% | +76.4% |
| qwen-bf16-README | fixed | -3.6% | +69.2% | -3.8% | +93.4% | +18.4% | +61.1% | +69.3% |
| qwen-f16-CHANGELOG | fixed | -3.9% | +64.4% | -3.7% | +92.6% | +10.0% | +59.3% | +38.9% |
| qwen-f16-README | fixed | -4.9% | +68.1% | -4.6% | +92.8% | +16.1% | +60.7% | +9.2% |

Keep planning opt-in. Five captures met the full-restore limit in both phases. All four Phi files used the adaptive LP01 reference. Both Phi F16 mixes remained slightly slower. Qwen used fixed LP01 layouts. All four Qwen mixes were substantially faster, but three full restores missed the target. For Qwen F16 README, dedicated full medians were 4.013 ms for LP01 and 4.214 ms for matched PX01. The middle half of paired savings ranged from -5.7% to -4.0%. The newly opened handle estimate also regressed on both Phi F16 captures. Strict no-growth planning remains especially costly for these two workloads.

The median of the eight matched mixed-workload savings was 6.8% against the previous decoder. The estimated fresh-handle mix was flat against that decoder. The all-capture median of 33.7% versus LP01 lies between two very different model families and should not be used as a general speed claim. See frozen_report.py for the full first, second and third request results.

Antigravity Neon challenged the full-restore misses, admission costs and strict planning. Its proposed smaller output batch was tested separately on the same VM. With identical matched bytes, a 256 KiB output batch versus 1 MiB saved -0.49%, -0.37%, +0.13% and -0.07% in the Qwen table order. The probe alternated two persistent readers, discarded two paired warmups, timed 48 full restores per variant and compared every result with raw. The change was discarded. Linux release-mode testing of the original candidate passed 13 focused unit tests and 17 integration tests including late failures, malformed records and no-overwrite publication.

The VM was terminated after the run. The temporary root volume, network interface and security group were confirmed absent. No Elastic IP was allocated.
