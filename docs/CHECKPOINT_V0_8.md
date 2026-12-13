# QATQ 0.8.0 portable checkpoint work

Baseline v0.7.6, fb378047704c32aa320ff08dfc73f08a640d8f39. Changes are
opt-in. Original checkpoint and native readers and default encoders stay
compatible. QATQ owns local formats, codecs, proofs and measurements.
PermeantOS owns inventory exchange, migration, scheduling and cutover.

## Running checklist

- [x] Isolate from the live Metal work and build the tagged release.
- [x] M1 Reuse exact content across block boundaries, inserts and sliding windows.
  Verify pinned bases, cold fallback, identity and token spans.
- [x] M2 Slice, split, concatenate, replace, extract heads and layers,
  repartition and compact retained archive snapshots. Count actual decode work.
- [x] M3 Progressive sign/exponent and mantissa streams, explicit incomplete
  inspection and exact verified restore.
- [x] M4 Compact Merkle proofs for arbitrary value ranges, standalone
  verification and equality across compatible artifacts.
- [x] M5 Select a lossless representation from size, encoding, decoding,
  access, verification and working memory constraints. Explain infeasibility.
- [ ] Neon review and disposition per milestone.
- [ ] Compare v0.7.6 and candidate on the same real f16 and bf16 inputs.
  Publish sizes, timing spread, read/decode work and failed targets.
- [ ] Corruption, truncation, bounds, compatibility, atomic-output and CLI
  lifecycle tests, feature matrix, packaging, documentation and final review.

Measure 50–90% fewer new bytes for substantial overlap and at least 90%
less decoding for a small edit. Count all required metadata. Test cold,
changed, appended and shifted data. Neither target is a universal claim.
