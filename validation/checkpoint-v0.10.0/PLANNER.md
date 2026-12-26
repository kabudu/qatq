# Workload planner milestones

- [x] Push the validated pre-planner revision ca768b3 to origin. Verify eight source captures.
- [x] Implement opt-in offline planning, immutable input checks and exact size accounting.
- [x] Challenge with Neon, add negative tests, demonstrate usage and push implementation.
- [ ] Compare all eight captures with v0.9.2 LP01 and ca768b3, including held-out requests.
- [ ] Repeat validation, record limitations, review and push evidence.

The CLI is `qatq paged plan RAW OUT GEOMETRY PROFILE PREFIX WORKERS [MAX_BYTES]`.
Keep the existing pack path unchanged. Compare the baseline against a bounded number of shared, request-derived grids with the same wire format. Try an alternative fast Zstd strategy for high bytes. Measure real compressed bytes including metadata. Default to the original pack size. An explicit byte ceiling replaces that limit. Rank by deterministic weighted bytes decoded plus per-record overhead. Check the winning encoded digest sequence on replay before atomic publication. Immutable regular files in a private directory remain required. Profiles are bounded JSON. No runtime orchestration.


## Decisions after Neon review

Use the original pack path as a measured fallback. Planned alternatives try the existing high-plane frame with an additional fast Zstd strategy and minimum match length seven. Both tag and frame remain readable by the previous PX01 implementation. No format change. A second search pass reads from the same open regular file. Every candidate must match the complete raw SHA-256 from the first pass. Replay must match the winning raw hash, ordered digest sequence, score and byte count. The writer checks actual bytes before linking. Keep source files immutable throughout. This detects inconsistent reads and cannot provide snapshot isolation.

The estimated cost includes encoded and decoded bytes plus bytes passed through Zstd, with a 512-unit setup allowance per tile during page walks and 4096 for individual window reads. These are heuristic weights. Requests affect every candidate score even when their individual boundaries cannot fit. Candidate generation includes all endpoints, the outer prefix and tail envelope, an uncut layout and weighted subsets. At most 12 candidates including the reference. Alternative count is bounded by the smaller of 11 and 4 GiB divided by input size, rounded down with a minimum of one. At sizes over 4 GiB, the planner can still read the entire source three times. Use pack for a single pass.

The first review identified that forcing the pack cap even with an explicit larger budget disadvantaged the planner against LP01. The revised comparison includes both no-growth and equal-budget modes, plus two fully disjoint held-out windows. See the [usage walkthrough](../../docs/PAGED.md#choose-cuts-from-a-workload).
