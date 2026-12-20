# Restore optimisation research, v0.9.1

These initial measurements describe commit 8d62096. See [the follow-up](tuning/README.md) for the current decoder, dictionary economics and fresh replay instructions.

- [x] Pin baseline v0.9.0 (5b11004). Preserve existing LP01 readers and CLI defaults.
- [x] Canonical identity and verified equivalence across tile boundaries.
- [x] Restore-aware selection under a global complete-file budget.
- [x] Offline rewrite with verified payload reuse and atomic publication.
- [x] Opt-in shared dictionaries with explicit trust boundaries.
- [x] Opportunity scanner with measurements, dispersion and actionable reports.
- [x] Neon review, negative tests, release-mode suite, interleaved benchmarks and documentation.

Prior art reviewed 2026-12-20. Search terms included adaptive per-block codec selection, decompression latency, KV cache lossless compression. [ClickHouse RFC](https://github.com/ClickHouse/ClickHouse/issues/105404) proposes adaptive block selection. QATQ v0.9 already has per-tile time budgets. The experiment here is whether redistributing spare bytes across a verified checkpoint improves restore time. No priority or patent claim. Targets are 15% faster at 2% extra space versus minimum tested bytes, and 5% dictionary savings including amortised training data overhead. Measure hot restore separately from runtime resume.

## Local feasibility on Apple M4

On macOS arm64 with rustc 1.97.0, we built a v0.9.0 baseline from the tag and a development candidate in release mode. Each driver opens the index and restores every stream into a preallocated buffer, sequentially on one thread. The original and the candidate read the same v0.9 LP01 files created with fast mode and 128-row tiles. The candidate also reads newly optimised LP01, minimum-size LP01 and dictionary-bound QD01 files. The QD01 time includes loading its dictionary. The v0.9 binary verified every new LP01. Every timed output was compared against the original capture after stopping the timer.

Each of 15 rounds randomises five processes. Discard the first restore of four per process and take the median of the next three, then the median across rounds. Time excludes startup, capture, output comparison, file publication and inference. No page eviction. The host had concurrent activity. Percentages are paired time reductions versus v0.9.0 at sorted positions 4, 8 and 12 of 15. These are descriptive spreads. The last column is one offline optimize invocation including process launch and publication.

| Capture | v0.9 ms | Unchanged input, new reader ms | Planned ms | Minimum ms | Dictionary ms | Paired savings | Plan ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| phi-bf16 | 27.83 | 27.77 | 25.42 | 26.25 | 25.64 | 5.7% / 8.6% / 10.0% | 592 |
| phi-f16 | 25.58 | 25.41 | 22.42 | 25.53 | 25.42 | 10.6% / 12.6% / 13.4% | 357 |
| qwen-bf16 | 3.66 | 3.64 | 3.36 | 3.52 | 3.48 | 6.1% / 7.7% / 12.7% | 78 |
| qwen-f16 | 3.23 | 3.24 | 2.80 | 3.20 | 3.26 | 11.4% / 12.6% / 14.6% | 50 |

Storage includes each file's header. The last column compares dictionary output plus all 8192 dictionary bytes against minimum tested LP01. The dictionary was trained on a different prompt for each model and dtype. Only one evaluation file per dictionary was charged. With ten uses, charge 819.2 bytes each. Even a free dictionary would save less than 1% in all four cases.

| Capture | v0.9 bytes | Planned bytes | Minimum LP01 | QD01 bytes | Dictionary tiles | Net saving |
|---|---:|---:|---:|---:|---:|---:|
| phi-bf16 | 15179848 | 15317931 | 15019207 | 14977115 | 54 | 0.226 % |
| phi-f16 | 18464097 | 18804274 | 18445188 | 18443878 | 3 | -0.037 % |
| qwen-bf16 | 1573561 | 1540152 | 1510314 | 1499291 | 53 | 0.187 % |
| qwen-f16 | 1864128 | 1894730 | 1857584 | 1857140 | 3 | -0.417 % |

Neither promotion target was met. Keep these paths opt-in. A [second dataset](contended.jsonl) from an earlier build under concurrent compilation shows weaker and more variable BF16 results. The [final samples](samples.jsonl) are hot checkpoint measurements only. Do not extrapolate to cold files, simultaneous restores, other hardware or end-to-end model latency. Planning cost can exceed savings for a single restore.

### Replay

Use a clean checkout with the v0.9.0 tag available. Set QWEN, PHI and LLAMA as described in replay.sh. The [patched llama.cpp exporter](../../docs/LLAMA_CPP_KV_CAPTURE.md) is required. Run `bash validation/checkpoint-v0.9.1/replay.sh` from the root. The first 520 bytes of the v0.9.0 changelog train each dictionary. The first 520 bytes of the v0.9.0 README provide held-out prompts. Compare input byte counts, raw SHA-256 and baseline pins with [captures.txt](captures.txt). Layout model identities are the GGUF SHA-256 values. The reference and candidate binaries use identical build profiles. JSONL samples are in nanoseconds.

Reference model SHA-256 values

- Qwen2.5 0.5B Instruct Q4_K_M `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`
- Phi-4 Mini `3c168af1dea0a414299c7d9077e100ac763370e5a98b3c53801a958a47f0a5db`

### Review record

Antigravity Neon challenged the content identity, planner, dictionary, offline publication, analysis and developer workflow. Changes include explicit binary identity fields, reusable prepared dictionary state, extra timing runs only in analysis, checked dictionary loading, charging dictionary bytes in storage advice and syncing the staged file before publication. A path beginning with a dash can be written with a leading `./`. The top-level CLI serializes errors when passed `--json`. QD01 is intentionally an experimental export format, with the conversion route documented in the guide.

### Validation

273 release-mode tests passed, including ignored stress cases. The first-use examples and the two new documented workflows passed locally. All-target checks, the no-default-features build and a compile check of the fuzz harnesses passed. Cargo audit used the locally cached advisory database. Clippy completed with warnings elsewhere in the codebase. The final timings cover 4 captures × 5 variants × 15 rounds × 4 restores = 1,200 byte comparisons including warm-ups. No hosted CI or sustained fuzz run is claimed.
