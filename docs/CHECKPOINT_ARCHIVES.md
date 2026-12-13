# Indexed checkpoint archives

## v0.6.0 implementation checklist

- [x] Define a portable archive for a series of exact checkpoints with one compatibility identity.
- [x] Deduplicate content and compare bounded one-hop bases from earlier snapshots.
- [x] Add indexed listing, verification, block reads, full restore and checkpoint export.
- [x] Test malformed indexes, payload corruption, atomicity and v0.5 interoperability.
- [x] Measure archive size and read/restore behaviour with real captured state.

The archive stores immutable snapshots and can be created from verified v1 or
v2 checkpoint manifests. Each archive has one model, runtime, position
semantics and layout identity. Migration coordination and runtime cutover
remain the caller's responsibility.

For authenticated ranges, remote positional readers, and parity-backed repair,
see the [v0.7 archive workflow](CHECKPOINT_V0_7.md#authenticated-range-reads-and-repair).

## Create and inspect an archive

Each snapshot takes a name, a manifest path, its trusted SHA-256 and the store
directory. The identities in all input manifests must match the trusted
`identity.json`. Snapshot names are case-sensitive ASCII identifiers.

```sh
index_sha=$(qatq checkpoint archive pack series.qatqarc identity.json \
  first first.manifest "$first_sha" first-store \
  edited edited.manifest "$edited_sha" edited-store)
qatq checkpoint archive list series.qatqarc "$index_sha"
qatq checkpoint archive verify series.qatqarc "$index_sha"
qatq checkpoint archive read series.qatqarc "$index_sha" edited 0 block.raw
qatq checkpoint archive restore series.qatqarc "$index_sha" edited restored.state
```

Keep the expected index digest in trusted metadata. Listing authenticates the
index. Selected reads verify the requested object and its base, if any. Full
verification checks every object. Restore verifies and stages all output before
publication. Input files and output directories must be operator-controlled.

Rust callers can open the archive with `qatq::checkpoint::archive::Archive` and
read a named snapshot or a zero-based block without scanning payloads first.

## Export a snapshot

```sh
portable_sha=$(qatq checkpoint archive export series.qatqarc "$index_sha" \
  edited portable-store portable.manifest)
warm_sha=$(qatq checkpoint archive export series.qatqarc "$index_sha" \
  edited delta-store delta.manifest --with-deltas)
qatq checkpoint plan delta.manifest "$warm_sha" identity.json delta-store receiver-store
```

The default export writes independent v1 objects readable by QATQ v0.5.0.
The optional delta export includes any required independent base objects in the
sender store. Use the existing checkpoint planner to select the objects a
receiver needs. Archive creation accepts either kind of manifest.

## Format and limits

The file starts with `QATQARC1`, followed by contiguous object payloads, a
UTF-8 JSON index, the index length as an unsigned little-endian 64-bit integer,
and the raw 32-byte SHA-256 of the index. The index contains the compatibility
identity, snapshot names and ordered span references, and each object's byte
range, dtype, size, digest and optional base index. The trusted index digest
authenticates these references. Each object's digest verifies its decoded bytes.

Identical blocks share an object. For a changed block, the packer compares its
standalone representation with deltas against up to four recent independent
objects at the same logical span. It stores a delta only when its encoded
payload and index field are smaller. A base is earlier in the object table,
and each delta has at most one dependency. Use `--independent` to produce an
archive with deduplication and independently decodable objects.

Each archive can contain up to 256 snapshots, 65,536 span records in total,
1 MiB of decoded data per object, and a 16 MiB index. The packer and readers
keep only a bounded number of object buffers in memory. An individual block
read fetches one object and at most its independent base.


## Measured archive comparison

On Apple M4, three real Qwen2.5 0.5B Instruct snapshots per dtype were packed
into a deduplicated independent archive and a delta-capable archive. The
snapshots are the base, the same-length alternate and the edited target from
the [checkpoint comparison](CHECKPOINT_V0_6.md#measured-comparison).
Each mode was measured five times. Reads in both modes used the same
8,172-byte block of the edited snapshot.

| Dtype | Independent archive | Delta archive | Selected read, delta median | Full restore, delta median |
| --- | ---: | ---: | ---: | ---: |
| f16 | 5,846,852 bytes | 5,624,125 bytes | 13.3 ms | 181.8 ms |
| bf16 | 4,735,629 bytes | 4,554,919 bytes | 10.8 ms | 182.0 ms |

The deltas saved a further 3.8% after identical blocks were deduplicated.
Each archive held 867 distinct objects and the delta modes encoded 49 of
those against earlier bases. The timings are local CLI medians and include
process startup, index authentication and output publication.

Both archives restored the edited snapshot byte for byte and matched 16
continuation tokens. The published QATQ v0.5.0 macOS binary independently
restored the portable export for both dtypes. With the alternate snapshot
already at the receiver, the delta exports requested 49 objects totalling
86,228 f16 or 69,925 bf16 encoded bytes, excluding manifests and framing.
See the [machine-readable results](../validation/checkpoint-v0.6.0/archive-results.json).

## Compact selected snapshots (0.8.0)

```sh
new_pin=$(qatq checkpoint archive compact series.qatqarc "$index_sha" kept.qatqarc first last)
qatq checkpoint archive verify kept.qatqarc "$new_pin"
```

Supply existing names once each. The new archive preserves source order and
verifies all selected content including dependencies. Rebuild any external
range index and parity against the new archive. See the
[portable checkpoint guide](CHECKPOINT_V0_8.md#2-editing-and-archive-retention)
for details on delta promotion and compressed editing.
