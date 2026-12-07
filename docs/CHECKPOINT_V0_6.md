# QATQ v0.6.0 checkpoint plan

- [x] Establish the scope and compatibility contract.
- [x] Add opt-in one-hop exact delta objects and keep v1 packing as the default.
- [x] Add a transport-independent Rust and CLI plan with verified reuse and byte counts.
- [x] Verify interrupted recovery, corruption rejection, compatibility and resource bounds.
- [x] Compare stored and transferred bytes and restore costs against v0.5.0.
- [x] Validate the checkpoint path through PermeantOS transport and orchestration in a local A/B.
- [x] Validate the production PermeantOS runtime integration before publishing a release.

QATQ owns the checkpoint representation, verification and restore. The caller
supplies the transport and coordinates the runtime. An opt-in v2 manifest can
reference an independently stored, digest-verified v1 block at the same
logical span. Delta objects live alongside the existing digest-named objects.
Existing QATQ, QATC and v1 checkpoint formats retain their existing semantics.

To choose among several independent bases for a known receiver inventory, use
[receiver-aware planning](CHECKPOINT_V0_7.md#receiver-aware-plans).

## Pack and measure an incremental checkpoint

Provide two closed, immutable native snapshots and their v1 layouts. Use the
same compatibility identity for both, and supply `identity.json` from a trusted
source. The receiver store can start empty or contain verified base objects.

```sh
base_sha=$(qatq checkpoint pack base-layout.json base.state sender base.manifest)
target_sha=$(qatq checkpoint pack-delta target-layout.json target.state sender \
  target.manifest base.manifest "$base_sha")
qatq checkpoint plan target.manifest "$target_sha" identity.json sender receiver
qatq checkpoint recover target.manifest "$target_sha" identity.json sender receiver restored.state
cmp target.state restored.state
```

On separate machines, run `missing` against the receiver store, fetch the
reported filenames using your authenticated transport and stage them in a
private incoming directory. Use that directory as the source for `pull` or
`recover`. Obtain the expected manifest hash and compatibility identity from
your trusted control plane. A retry reuses verified target blocks. A cold
receiver also needs the independent bases named by the plan. For a portable
checkpoint whose objects are independently decodable, use ordinary `pack`.

The Rust `qatq::checkpoint::plan_transfer` function and `checkpoint plan`
return the distinct verified reuse count and the missing objects in dependency
order, with encoded bytes per object and in total. Totals exclude manifest
bytes and transport framing. The sender store must be accessible when
computing exact costs. Use `missing` for a receiver-only plan. A plan is
advisory because files can change between planning and recovery.

## Format and failure behaviour

- Standalone objects keep their existing digest names and v1 representation.
  Ordinary `pack` always emits a v1 manifest. `pack-delta` emits v1 when no
  useful delta is selected, or v2 with a `base` digest on each delta block.
- A delta uses one independently decodable v1 block of the same dtype, length
  and logical span. It stores a single level-1 Zstd frame containing the
  bytewise XOR under `<target-digest>.<base-digest>.delta`. Delta chains are
  excluded. Retain relevant independent base objects for the lifetime of
  each dependent checkpoint.
- Packing selects the delta only when its payload plus the base reference is
  smaller than the independent object. Recovery verifies the base and target
  digests, requires a matching frame content size, bounds bulk decode output to 1 MiB
  per block, and publishes the reconstructed checkpoint only when all blocks verify.
- V0.5 readers support the original v1 manifests. Use a reader with v2 support
  when loading delta manifests. QATQ and QATC wire formats are independent of
  the checkpoint manifest version.

## Reproduce the comparison

Follow the [pinned llama.cpp guide](../adapters/llama-cpp/README.md#sequence-checkpoint-and-deterministic-replay)
to capture two related snapshots. Pass the arguments for the
[v0.5 benchmark](CHECKPOINT_V0_5.md#repeat-the-benchmark) and add
`--checkpoint-delta-only`. That mode uses the same warm inventory for both
representations and records incremental disk bytes, transfer payload,
planning, recovery, local restore and runtime replay. It requires no older
binary. Use `--delta-base` for a separate same-length capture.

### Measured comparison

On Apple M4, pinned llama.cpp captured Qwen2.5 0.5B Instruct using the
Q4_K_M weights and native f16 or bf16 KV. Both representations used the
same verified warm inventory and the same release-mode QATQ build. Each
mode ran five times per case. Each restored 6,263,340 bytes exactly and
matched all 16 uninterrupted continuation tokens.

The edited case uses 38 repetitions of
`The observatory records the temperature, wind and humidity every morning.`
followed by `Explain why this data matters to local farmers and how they can use the record.`
The base replaces `local` with `regional`. The append case starts with 32
repetitions and `Write a brief summary.` as its base.

| Edited checkpoint | Incremental storage and payload, v1 to v2 | Paced wire bytes, v1 to v2 | Paced delivery plus recovery, median | Unpaced local restore, median |
| --- | ---: | ---: | ---: | ---: |
| f16 | 445,837 to 226,200 bytes | 453,400 to 237,236 | 628 to 416 ms | 51.3 to 53.5 ms |
| bf16 | 388,287 to 210,667 bytes | 395,850 to 221,703 | 568 to 401 ms | 48.8 to 54.0 ms |

Storage and payload include the new manifest and objects and exclude the
already retained base. The paced trial uses `--bwlimit 1024` and counts
both rsync protocol directions. Delivery plus recovery starts after planning,
excludes checkpoint packing and inference, and runs on a local relay with
negligible link latency. The append cases used no deltas and emitted exactly
the same number of payload bytes in either mode. These measurements support
reduced transfer and recovery time on the tested warm, bandwidth-limited
edits. Local restore did more work.

In an incomplete f16 delivery, recovery retained 24 of 49 required objects
and published no partial file. The retry requested the remaining 25 and
reproduced the exact checkpoint and continuation tokens. The published
v0.5.0 macOS binary and the candidate separately produced identical v1
manifests and objects for the real f16 checkpoint and restored each other's
output. See the [machine-readable results](../validation/checkpoint-v0.6.0/results.json).

## PermeantOS integration A/B

The test harness used PermeantOS PMT1 framing over paced loopback TCP and its
migration state machine. It transferred real pinned llama.cpp native sequence
checkpoints between isolated sender and receiver stores. At both 1 and
10 MiB/s, all 40 measured transfers committed with byte-exact state and
matching 16-token continuations. Four interrupted warm trials rolled back
and committed on retry with the completed 24 blocks retained. The candidate
also keeps a newly verified independent base when a cold transfer stops
before its dependent delta arrives.

See the [local A/B results](../validation/checkpoint-v0.6.0/permeantos-ab.json).
Validate the production PermeantOS runtime and transport path before publishing
the release.


## Production PermeantOS comparison

On 6 December 2026, both trials migrated a frozen 512-token Qwen2.5-0.5B-Instruct checkpoint from MLX to vLLM 0.23.0 on separate AWS g4dn.xlarge targets over PermeantOS WSS/mTLS. Both endpoints began with the same earlier checkpoint. The target verified identical restored KV bytes and reused 496 prefix tokens. Both migrations committed and reproduced all 16 continuation tokens from MLX and a fresh vLLM baseline.

| Checkpoint format | Checkpoint frame bytes | Transfer and recovery | Migration total |
| --- | ---: | ---: | ---: |
| v1 independent objects | 1,797,696 | 2.528 s | 15.134 s |
| v2 deltas | 150,073 | 2.261 s | 14.878 s |

The delta trial sent 48 deltas and reduced checkpoint frame bytes by 91.7%. Frame counts include the manifest and PermeantOS binary frame headers. Seed transfer and WSS/TLS overhead are outside those counts. Timing values are single observations on separate targets for this workload. [PermeantOS runner and reproduction instructions](https://github.com/kabudu/permeant-os/pull/57).
