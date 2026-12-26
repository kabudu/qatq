# Use QATQ

[Get started](#get-started) · [How-to guides](#how-to-guides) · [Choosing a strategy](#choosing-a-strategy) · [Reference](#reference) · [Research and engineering](#research-and-engineering)

## Get started

Use **compress** for a single tensor. Use **save** for a checkpoint with a model and layout. Both work on exported bytes. A runtime integration must supply the cache and restore it into a compatible model.

### Install

[Install QATQ v0.9.2](../README.md#install) and run `qatq --version`. Alternatively, with Rust 1.96 or later, run `cargo install qatq --version 0.9.2 --locked --bin qatq`. The longer v0.8.0 commands below still work. Run examples in a fresh private directory using a POSIX shell and Python 3. A successful `cmp` prints nothing. Use a fresh directory each time. New commands never replace existing output files.

### Your first tensor

Create eight bytes of sample data. Treat them as four little-endian f16 words.

```sh
python3 -c 'from pathlib import Path; Path("kv.raw").write_bytes(bytes(range(8)))'
qatq compress kv.raw tensor.qatq --dtype f16
qatq decompress tensor.qatq tensor.raw
cmp kv.raw tensor.raw
```

The default is f32. Set `--dtype f16` or `--dtype bf16` for half precision. Above 67,108,864 values, compress automatically uses exact QATC chunks of 65,536 values. For custom chunk sizes use [encode-chunked](../README.md#exact-tensor-compression). On v0.8.0 use `qatq encode --dtype f16 kv.raw tensor.qatq` and `qatq decode tensor.qatq tensor.raw` in place of the two short commands.

### Your first checkpoint

Continue with kv.raw. Run `qatq save --example-layout` to print the same template from the CLI. This layout describes the same eight bytes as two tokens. The all-zero model hash is only a placeholder for this example. In a real capture, use the SHA-256 of your weights, the actual runtime, positions, layout and ordered spans. Each span covers the next len bytes, up to 1 MiB. The total must match the file. See [layout rules](CHECKPOINT_V0_5.md#restore-contract).

```sh
cat >layout.json <<'JSON'
{
  "version": 1,
  "identity": {
    "model_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "runtime": "demo",
    "position_semantics": "absolute",
    "kv_layout": "row"
  },
  "spans": [
    {"name":"kv","first_token":0,"token_count":2,"len":8,"dtype":"f16"}
  ]
}
JSON
qatq save kv.raw cache.qkv --layout layout.json --json >receipt.json
pin=$(python3 -c 'import json; print(json.load(open("receipt.json"))["pin"])')
qatq inspect cache.qkv
qatq verify cache.qkv --pin "$pin"
qatq restore cache.qkv exact.raw --pin "$pin"
cmp kv.raw exact.raw
```

This demo uses local files. In production protect the receipt separately from the checkpoint. Use the **64 lowercase hex characters** from a trusted producer. An attacker who can change both can substitute a different checkpoint. Inspection without a pin reports unverified header information. Verification checks the data. Restore needs the pin and a new destination, with no separate layout file. Check runtime compatibility before importing.

### Existing v0.8.0 workflow

With the same sample files, this standalone bundle works with both versions.

```sh
legacy_pin=$(qatq checkpoint portable pack layout.json kv.raw old.pb)
qatq checkpoint portable restore old.pb "$legacy_pin" old.raw
cmp kv.raw old.raw
```

## How-to guides

Building from source? The [paged checkpoint cookbook](PAGED.md) covers large files, selective reads and editing. PX01 is opt-in and requires the v0.10.0 development build.

| I want to | Start here |
|---|---|
| Reduce checkpoint storage | Use the size profile below or [reuse a shared base](CHECKPOINT_V0_8.md#1a-select-an-encoding-from-a-shared-v1-base) |
| Accelerate repeated restores | Try speed below or [seal an existing history](CHECKPOINT_V0_9.md#single-file-checkpoints) |
| Save incremental updates | [Append or fork a history](CHECKPOINT_V0_9.md#living-checkpoints) or [transfer deltas](CHECKPOINT_V0_6.md) |
| Read selected layers | [Transform a checkpoint](CHECKPOINT_V0_9.md#geometry-planning-and-compaction) or [read archive ranges](CHECKPOINT_V0_7.md#range-restores) |
| Recover damaged data | Use a backup below or [repair authenticated ranges with parity](CHECKPOINT_V0_7.md#recovery-reports-and-spread-parity) |
| Resume interrupted transfers | [Resume a KV checkpoint](CHECKPOINT_V0_5.md) |
| Keep related snapshots together | [Use indexed archives](CHECKPOINT_ARCHIVES.md) or [restore a collection](CHECKPOINT_V0_9.md#when-to-use-a-collection) |
| Integrate with llama.cpp | [Capture KV](LLAMA_CPP_KV_CAPTURE.md) and [try the pinned adapter](../adapters/llama-cpp/) |

### Recover from a separate copy

```sh
qatq save kv.raw primary.qkv --layout layout.json --profile resilient \
  --backup spare.qkv --json >protected.json
spare_pin=$(python3 -c 'import json; print(json.load(open("protected.json"))["pin"])')
qatq restore spare.qkv recovered.raw --pin "$spare_pin"
cmp kv.raw recovered.raw
```

Use a separate device for drive failure protection. Omit `--backup` to create OUTPUT.backup beside the primary. Each copy is published atomically, backup first. If publishing the primary fails, the error includes the retained backup and pin. Restore the backup explicitly. A mirror costs twice the bytes and does not provide parity repair. Readback checks staged bytes through the OS cache. Keep private directories under your control.

## Choosing a strategy

```sh
qatq recommend kv.raw --layout layout.json
qatq save kv.raw candidate.qkv --layout layout.json --profile size --dry-run --explain
qatq save kv.raw compatible.qkv --layout layout.json --compat 0.8 --explain
```

| Profile | Selection |
|---|---|
| balanced (default) | Prefer the v0.8 portable bundle when within 5% of the smallest complete candidate. Otherwise use the smaller file. |
| speed | Lowest median verified in-memory restore time on this machine. Expect additional work during save. |
| size | Fewest bytes including framing. Small inputs can still expand. |
| resilient | Two independently readable portable bundles with the same trusted pin. |

Save and recommend accept up to 64 MiB of one f16 or bf16 dtype and a v1 layout up to 16 MiB. Candidates are standalone PB01 and a single-member CL01 for layouts up to 1 MiB. **CL01 needs v0.9.0**. Use `--compat 0.8` to force PB01 with any profile. Resilient always uses PB01. For a living store with explicit head and layer geometry, use the [LP01 workflow](CHECKPOINT_V0_9.md#single-file-checkpoints).

Recommend writes no checkpoint. It encodes each eligible candidate once, warms it up, then times five in-memory opens and restores per candidate in alternating order. Each output must match the original byte for byte. JSON includes raw samples in nanoseconds. The encode observation is descriptive. File I/O, inference and startup are excluded. Timing varies and speed selection can change between runs. Allow memory for input, both candidates, decoded data and scratch. For native blocks see [profiling constraints](CHECKPOINT_V0_8.md#5-profile-native-codecs).

## Reference

Run `qatq --help` and `qatq save --help`. Use new output paths on a local filesystem supporting hard links. The seven short commands accept `--json` in the default build. Success writes one JSON object to stdout. When a resilient save leaves a valid backup after a primary failure, the error includes backup and pin fields. Failure exits nonzero and writes a JSON error to stderr. Save returns pin, format, file_bytes and total_bytes. Verify and restore return verified. A successful inspect can report verified=false. Use `--progress` for stage messages on stderr and `--explain` for policy details. Tensor dry runs check paths and size only. Checkpoint dry runs do the full codec work without publishing.

| File | Pin and selection |
|---|---|
| PB01 | Whole-file hash. For dependent bundles use [portable restore with a base](CHECKPOINT_V0_8.md). |
| CL01 | Index pin. Restore a zero-based `--member NUMBER` when there are several. |
| LP01 | Index pin. Restore one sealed generation. |
| PG01 | Header pin. Restore all planes. |
| ARC1 | Index pin. Choose `--member NAME` for multi-snapshot archives. |
| Native blocks | Whole-file SHA-256 for short commands. Range APIs use their own roots. |
| QATQ and QATC | Use decompress. These tensor formats have no checkpoint pin. |

File type comes from the header. Verified reads also check the selected payloads. Use verify for all members. A failed restore leaves the destination unpublished. Never bypass a failed pin check by recomputing the pin from the suspect file.

Generate completions with `qatq completions bash`, `qatq completions zsh` or `qatq completions fish`. Source the output in the matching shell. See [Rust API](../README.md#rust-library), [compatibility](API_CLI_FREEZE.md) and [security](../SECURITY.md).

## Research and engineering

See [architecture](ARCHITECTURE.md), [benchmark evidence](../validation/checkpoint-v0.9.0/living/sealed/README.md), [Capacity Oracle](../README.md#capacity-oracle) and the [CLI validation checklist](../validation/checkpoint-v0.9.0/ux/README.md). Historical implementation notes remain in the versioned guides.

For opt-in LP01 optimisation and experimental dictionary use, see [restore-aware planning and shared dictionaries](CHECKPOINT_V0_9.md#restore-aware-planning-v091).

QATQ v0.9.2 adds [offline workload planning, verified windows, incremental repacking and receipts](WORKLOAD_PLANNING.md).
