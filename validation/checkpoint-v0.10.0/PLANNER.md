# Workload planner milestones

- [x] Push the validated pre-planner revision ca768b3 to origin. Verify eight source captures.
- [x] Implement opt-in offline planning, immutable input checks and exact size accounting.
- [ ] Challenge with Neon, add negative tests, demonstrate usage and push implementation.
- [ ] Compare all eight captures with v0.9.2 LP01 and ca768b3, including held-out requests.
- [ ] Repeat validation, record limitations, review and push evidence.

The proposed CLI is paged plan RAW OUT GEOMETRY PROFILE PREFIX WORKERS [MAX_BYTES].
Keep the existing pack path unchanged. Compare the baseline against a bounded number of shared, request-derived grids with the same wire format. Try an alternative fast Zstd strategy for high bytes. Measure real compressed bytes including metadata. Never exceed the original pack size or an optional tighter byte ceiling. Rank by deterministic weighted bytes decoded plus per-record overhead. Check the winning encoded digest sequence on replay before atomic publication. Immutable regular files in a private directory remain required. Profiles are bounded JSON. No runtime orchestration.
