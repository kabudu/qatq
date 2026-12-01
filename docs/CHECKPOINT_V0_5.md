# QATQ 0.5.0 checkpoint implementation checklist

The release target is reproducible, byte-exact KV checkpoint restore with reuse of verified destination blocks. Scope the runtime promise to the pinned, same-model llama.cpp sequence format and identical position semantics. Keep existing QATQ and QATC encoders and decoders compatible.

- [x] Inventory QATQ codec limits, QATC compatibility, current exporter, and prior work.
- [x] Implement bounded, versioned layout and manifest formats, typed blocks, digest-verified inventory and incremental import.
- [x] Provide pack, missing, pull, recover, verify, read and restore commands with a first-run example.
- [x] Validate corruption, hostile metadata, wrong model or format, truncation, interruption, repeated attempts, and no partial output publication.
- [x] Add a pinned llama.cpp adapter path and replay deterministic continuation across processes.
- [x] Compare bytes and restore latency with v0.4.5 QATC, rsync and fixed blocks on cold and warm cases across two model families and both native dtypes. Record peak RSS where measured.
- [x] Interrupt real loopback TCP transfers and verify that QATQ reuses completed blocks on retry.
- [x] Compare interrupted transfers against full QATC, compressed rsync and fixed blocks across six paced configurations.
- [x] Restore a macOS checkpoint over TCP on a Linux Arm64 VM and verify its replay.
- [ ] Measure performance across separate physical hosts and a production network.
- [x] Measure a separate exact XOR residual size experiment. Keep it outside the shipped format until an end-to-end latency and resource benefit is established.
- [x] Run local formatting, focused and full tests, fixture and benchmark gates, fuzz target build, 85.74% line coverage, package verification and dependency audit.
- [x] Review the implementation and confirm the Rust, coverage, supply-chain, independent Oracle and release-plan checks on [draft PR #56](https://github.com/kabudu/qatq/pull/56).
- [ ] Prepare and verify v0.5.0 release artifacts after runtime and performance evidence is complete.

Obtain the manifest digest and intended compatibility identity from the trusted producer or control plane. Transport and staging can supply corrupt or missing data. Local directories belong to the operator and must not be writable by untrusted local users. The command interface supports an external transport via a list of missing object names.

## Restore contract

A layout v1 has `version`, an `identity` object and ordered `spans`. The identity
has the required fields `model_sha256`, `runtime`, `position_semantics` and
`kv_layout`. Each span has `name`, `first_token`, `token_count`, `len` (bytes)
and `dtype` (`bytes`, `f16`, `bf16` or `f32`). Spans describe consecutive bytes
in a closed, immutable input file. Spans for each tensor name keep one dtype
and increasing, nonoverlapping token ranges. Runtime metadata is represented
as opaque spans.

The manifest pairs each span with a SHA-256 digest over a format-specific
domain separator, dtype and decoded bytes. Content is reusable at a different
offset or tensor coordinate when those bytes and dtype match. The manifest
digest binds the order and logical coordinates. The `read` command verifies
and extracts one zero-based block index without opening any other object.
The `restore` command reconstructs the complete serialized byte stream.

The limit is 1 MiB per decoded block, 16 MiB per layout or manifest, 65,536
blocks and 64 GiB per checkpoint. An encoded block is stored raw when exact
compression would increase its size. The block file is named by its digest and starts with one byte
identifying raw or QATQ encoding. All operations independently validate block
contents as needed. Corrupt regular files in the receiver store can be
replaced by `pull`. A truncated or wrong object from the source is rejected.
Store directories and output files created on Unix use private permissions.
Keep pre-existing store directories private. On Windows, provision a private
directory before use.

The `checkpoint` Cargo feature is enabled by default. Codec-only consumers
can disable default features. `checkpoint --help` shows all commands. The
[llama.cpp adapter](../adapters/llama-cpp/README.md) gives a first-run example.
For remote transport, `missing` emits only verified-safe digest filenames,
one per line. Send that list to an authenticated file transport in one batch
and download selected objects into an incoming directory. Run `pull` against
the incoming directory to retain each verified object in the destination
store. Repeat `missing` after a failure. When both stores are directly
accessible, `recover` verifies, imports and restores in a single pass.
The destination publishes a restored file only after every block has passed verification. Publication requires a
filesystem that supports hard links and preserves a pre-existing output.

## Repeat the benchmark

Build release binaries from this branch and the v0.4.5 tag. Follow the adapter
guide to save a shorter base and a longer target with a common prompt prefix.
Keep the target's uninterrupted token IDs. For the optional XOR experiment,
also save a second target-length session with small changes to the prefix.

```sh
python3 scripts/benchmark_kv_checkpoint.py \
  --qatq target/release/qatq --legacy "$V045_QATQ" \
  --replay ./checkpoint-replay --model "$MODEL" --model-sha256 "$MODEL_SHA" \
  --dtype bf16 --base base.state --target source.state --delta-base changed.state \
  --prompt prompt.txt --tokens original.tokens --output results.json \
  --runs 5 --bwlimit 1024
```

The recorded inputs used 15 repetitions of `The observatory records the
temperature, wind and humidity every morning.` followed by a space. The base
appended `Write a brief summary.` The target appended five repetitions of
`Explain why the data matters to local farmers.` followed by a space. The
XOR comparison replaced `wind` with `rain` in the target prompt.

The benchmark verifies the restored file digest and token IDs after each run.
It rotates the local method order, reports transfer-only time and time through
the first resumed token, and runs an injected mid-object disconnect over
loopback HTTP. The optional paced comparison relays the rsync sender's bytes
at a controlled rate. It models a bandwidth cap with negligible link latency.

## Candidate evidence

In a follow-up release validation, 90 interrupted restores across six local
paced configurations reproduced the source bytes and the 16 continuation
tokens. QATQ sent 74 to 79% fewer sender bytes than full QATC, and 27 to 38%
fewer than compressed rsync using the original base on retry. Compressed
rsync reached the first resumed token sooner in four configurations. These
are local paced trials with different rates across cases.

The [machine-readable results](../validation/checkpoint-v0.5.0/results.json)
cover Qwen2.5 0.5B and Phi-4 Mini with f16 and bf16 KV. All 140 local restore
trials and all four interrupted trials recovered the original native state
and reproduced the 16 greedy continuation tokens. After the injected
disconnect, the retry skipped all 193 already verified Qwen blocks or 257
Phi blocks. A separate Qwen f16 run restored into a destination with a
different sequence occupying the initial KV slot. Re-exporting the restored
sequence produced the original bytes and continuation.

| Case | Warm QATQ bytes, MiB | Full QATC bytes, MiB | Warm rsync bytes, MiB | QATQ first token at 1 MiB/s | Full QATC first token at 1 MiB/s | Compressed rsync first token at 1 MiB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 f16 | 0.55 | 2.30 | 0.66 | 1.03 s | 2.66 s | 0.96 s |
| Qwen2.5 bf16 | 0.46 | 1.78 | 0.66 | 0.93 s | 2.14 s | 0.85 s |
| Phi-4 Mini f16 | 5.16 | 24.97 | 5.98 | 7.78 s | 27.15 s | 7.44 s |
| Phi-4 Mini bf16 | 4.16 | 19.71 | 5.98 | 6.38 s | 21.73 s | 6.72 s |

The local byte columns count manifest and block payload for QATQ, file bytes
for full QATC, and both rsync protocol directions for rsync. The paced trials
use rsync transfer on all paths. There was one paced trial per method per case,
so the timings are individual observations. The five-run local p95 fields
report the slowest sample. No native hardware or network extrapolation is
implied. The fixed-block baseline tests byte offsets over the native sequence
file with 64 KiB blocks. Per-process peak RSS excludes the benchmark harness and
runtime. In the paced runs, QATQ's recovery process used 2.9 to 3.4 MiB peak RSS.
Local warm QATQ restores took longer than full QATC restores before inference
on all four cases. Cold QATQ packaging also sent more bytes than full QATC.

The bounded XOR experiment compared matching logical spans against an alternate
target-length capture. Measured changed-block bytes fell by 8.5% to 18.3%
after accounting for the base digest and retaining ordinary blocks where
smaller. The experiment verified every reconstruction. Those figures quantify
size only. The candidate format uses ordinary exact objects.

A repeatable latency win against compressed rsync remains an open research
question. The recorded candidate evidence supports smaller transfers
and faster paced warm recovery against full v0.4.5 QATC, plus independently
verified block reuse and retry.
