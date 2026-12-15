# First-use CLI and guide checklist

Each milestone needs an Antigravity Neon first-time developer challenge and disposition. Preserve legacy invocations, encodings and stdout contracts. No default format changes.

- [x] U1 Simple tensor and checkpoint verbs, format detection and verified publication
- [x] U2 Balanced, speed, size and resilient profiles
- [x] U3 Measure recommendations on the actual input and explain tradeoffs
- [x] U4 Task-based onboarding, reference, runnable examples and navigation in the repo and qatq-web
- [x] U5 Contextual help, errors, JSON, dry runs, progress and completions
- [x] Compatibility, corruption, package validation and hosted test integration

## Neon review log

- U1. Separate simple tensors from pinned checkpoints. Validate the layout and raw length before encoding. Label inspection without authentication as unverified. CLI help and example coverage belong to U4 and U5.
- U2. Provide a separate backup destination and explicit manual recovery. Publish each verified file independently and report a retained backup and pin on primary publication failure. Reads of PB01 already use the bounded 96 MiB reader. One verified decode per candidate suffices for ordinary saves.
- U3. Give older readers a PB01 compatibility switch. Publish the full warm restore samples, median and exact sizes, with one untimed warmup and alternating order. Timings exclude disk and inference. Check every output against the original bytes. Encode time is a single observation, never a selection criterion. The synthetic 128 KiB input exercised all four profiles.
- U4. Both guides separate the published installer and the development build. Keep old documentation anchors, show new paths for each attempt, clearly mark synthetic metadata, and test examples on real binaries. Website links will use an immutable source revision. All eight browser-rendered blocks executed on matching builds, including both directions of PB01 compatibility.
- U5. Added a terminal layout template, cap and chunk guidance, scoped help, JSON backup recovery fields and completion options. Save explicitly reports CL01 reader requirements and accepts --compat 0.8. Index pins authenticate commitments and verification checks payloads. File readback is a page-cache check. Mirroring is independent of archive parity.

## Reproduction

Use cargo test --locked --test checkpoint_cli guided_cli for the profile, compatibility, corruption, command discovery and recovery checks. Run python3 scripts/check_first_use.py target/release/qatq after building the release binary. CI executes first-use Rust tests on Windows, macOS and Linux and shell walkthroughs on macOS and Linux.

Final Neon challenge. Added the missing completion flags, including compatibility values. Minimal builds omit checkpoint and JSON suggestions. Tested Bash and Zsh syntax in both builds. Fish output was inspected without a Fish runtime. Regression tests cover dash-prefixed input and output names after the option terminator. Large tensor compression now switches to exact QATC chunks. A 134,217,730-byte synthetic bf16 input just over the single-payload limit restored byte-for-byte. Hard-link publication requires a suitable local filesystem. Timing data remains specific to warm local decoding.

The final Neon follow-up found no demonstrated unresolved onboarding blockers. The local release suite passed 267 tests plus the two explicit stress tests. The minimal CLI suite passed 24 tests. Rust 1.96 checks, documentation build and package verification passed. See the commit checks for hosted results.
