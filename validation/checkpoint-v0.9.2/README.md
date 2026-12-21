# v0.9.2 working checklist

- [x] M0 Audit and v0.9.1 feasibility probe
- [x] M1 Offline weighted profile and verified token window reads
- [x] M2 Adaptive shared LP01 boundaries under a global byte ceiling
- [x] M3 Incremental optimization with exact verified payload reuse
- [x] M4 Trusted content receipts, range comparison and identity CLI
- [x] M5 Efficiency and break-even reporting
- [ ] M6 Paired benchmarks, adversarial tests, documentation and final review

## Scope and audit, 2026-12-21

Access-driven compression block selection already appears in [US10585856B1](https://patents.google.com/patent/US10585856B1/en) (2020).
[Qd-tree](https://arxiv.org/abs/2004.10898) (2020) minimizes blocks read for a query workload.
[casync](https://github.com/systemd/casync) reuses compressed content-defined chunks.
[Bao](https://github.com/oconnor663/bao) verifies byte slices. [SplitZip](https://github.com/Intelligent-Microsystems-Lab/SplitZip) targets lossless GPU BF16 transfer.
Searched access patterns compression block size, workload array chunking, KV lossless random access, content-addressed reuse and verified streaming across patent, scholarly and implementation sources. Limited scan, no priority or patent clearance claim.
QATQ v0.9.1 already has ordered content_id, tile trials, geometry binding and exact equivalence. The experiment combines an offline token workload with measured verified decode, LP01-compatible shared cuts and proof reuse. No telemetry, scheduling or migration.

## Feasibility

Apple M4, v0.9.1 release 82bdc4c, four saved README captures from validation/checkpoint-v0.9.1/prepare.py. Run probe.py with target/base from that tag. Both whole and separated files round-tripped. Joining two independent 0% plans after removing one header estimates 0.085 to 0.45% growth for an eight-token prefix cut. This changes 128 decoded rows to eight for that request. It does not establish latency or size savings. See probe.jsonl.
Targets versus v0.9.1: 30% less weighted latency, 40% less narrow amplification, 3-8% smaller on heterogeneous inputs, 70% less encoding work on sparse changes, <=3% full regression. Test full and mixed separately, including misses, corruption, wrong pins and no partial output. Keep features explicit.

Neon M0 identified stale probe files, hot-timing bias and record pressure. Probe now requires fresh outputs. Identity already uses a validated fixed 64-character model ID. Measure a 9:1 first-eight vs full-stream mix across every K,V stream, plus independent full and shifted-window controls. Compare against the same verified reader using baseline bytes to isolate layout effects and against the old reader for full restores. No cold-cache claim.

M1 Qwen F16 CLI verified 2,048 requested bytes and v0.9.1 equivalent accepted the new file. Neon challenged hot timing, multiple upgrades and full regressions. Apply one upgrade per tile and a full decode estimate guard in M2. A window validates only overlapping records.

M2 The Qwen F16 smoke test used the adaptive layout, stayed inside the 2% ceiling, restored the exact window and passed v0.9.1 equivalent. Candidates share cuts across streams. Estimated full time is a preference after enforcing size.

M3 sparse.py targets the first eight tokens of stream zero. All other encoded payloads matched and v0.9.1 equivalent passed on all four captures. 98.37 to 98.77% of raw bytes bypassed encoding trials. This excludes verification, copying and sync. After Neon M2, entropy votes cover all streams, choices are trimmed, and source duplication removed. Upgrades only decrease projected full time. Report if the cap disqualifies a faster layout.

M4 Added whole-file and scoped receipts. Neon challenged pin confusion and stale evidence. A qr1 prefix and distinct domain separate receipt pins. Comparison returns committed_equivalent and payloads_checked=false. Missing, swapped, expanded or altered scopes fail closed. A window is bound to total token count as well as geometry, stream and positions.

M5 Efficiency compares weighted tile costs, payload bytes and decoded amplification. Neon flagged analysis-only cost and missing budget visibility. Break-even now requires publication and positive estimated savings. Caps disclose rejected shapes. After M3 review, copied incremental records use one verification timing sample instead of five and retain mandatory input and output verification. Wall time is benchmarked separately.
