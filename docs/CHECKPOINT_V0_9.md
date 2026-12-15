# QATQ v0.9.0 collective checkpoints

## Running checklist

- [x] M0 Prior art, feasibility and v0.8.0 baseline
- [x] M1 Cross-snapshot prediction and exact fallback
- [x] M2 Shared batch decoding with independent failures
- [x] M3 Embedded model profile
- [x] M4 Compressed-domain diff, composition and rebase
- [x] M5 Aligned verified region access and CLI
- [x] M6 Paired benchmarks, hardening, docs and review

Each milestone includes Antigravity Neon review. Migration, scheduling, remote trust and placement stay in PermeantOS.

## When to use a collection

Use CL01 when several snapshots have the **same layout, identity, dtype and byte length**. A collection is one immutable local artifact. Snapshot numbers follow input order. Use PB01 for variable lengths, shifted data or standalone interchange with v0.8.0. A CL01 snapshot contains the declared canonical little-endian tensors. Runtime metadata, prompt IDs and native import remain the caller's responsibility.

Build with `cargo build --locked --release --bin qatq`. These commands assume a [v1 checkpoint layout](CHECKPOINT_V0_5.md) and three matching raw exports. Every output path must be new. Save the printed pins in trusted metadata. The example uses a local producer and consumer.

```sh
q() { target/release/qatq checkpoint portable collective "$@"; }
pin=$(q pack layout.json sessions.cl a.raw b.raw c.raw)
q inspect sessions.cl "$pin"
q restore sessions.cl "$pin" 1 b.restored
q batch sessions.cl "$pin" 4 0 a.copy 1 b.copy 2 c.copy
q range sessions.cl "$pin" 1 0 4096 b.prefix
cmp b.raw b.restored
dense=$(q pack layout.json dense.cl --train training.raw a.raw b.raw c.raw)
q inspect dense.cl "$dense"
```

- The first member is the only predictor. Exact typed duplicates use one record. For changed blocks the encoder tries standalone native encoding, raw bytes and a Zstd-compressed bytewise XOR with the matching first-member block. It chooses a residual only when its 64-byte-rounded size wins. This handles bit patterns including NaNs and negative zero without any floating-point arithmetic. Size selection makes no latency guarantee.
- `--train` opts into a size-oriented model profile. Supply a representative same-model, same-dtype sample with matching channel phase. The caller owns this association. The encoder groups channels by average signless word magnitude over four repeating 1 MiB bands with 1,024 channels each. Eight learned frequency tables drive four interleaved rANS states for high bytes. bf16 rotates left one bit first. Low bytes remain exact. The archive embeds 4,096 class bytes and 8 × 256 little-endian u16 frequencies normalised to 16,384. Each tile carries its band. Omit the dictionary unless savings exceed its entire 8 KiB. No training file is needed to read. Other shapes remain exact but may fit poorly. Prefer plain CL01 for latency.
- `inspect` authenticates the index only. `range` uses a nonempty half-open byte range with even endpoints. The CLI buffers the file. For lazy access, pass an immutable slice, including an existing read-only file mapping, to Rust. The owner must prevent concurrent modification or truncation for the entire mapping lifetime. A read-only view alone cannot guarantee this.
- `batch` takes a worker budget and pairs of zero-based member numbers and destinations. Every successful destination is staged and published separately. On member failure the CLI returns nonzero and retains healthy outputs. No existing output is replaced. Use distinct destination paths, avoiding aliases. Batch publication is not transactionally atomic across files.

## Delta operations

```sh
ab=$(q diff sessions.cl "$pin" 0 1 ab.xd)
bc=$(q diff sessions.cl "$pin" 1 2 bc.xd)
ac=$(q compose ab.xd "$ab" bc.xd "$bc" ac.xd)
rebased=$(q rebase ac.xd "$ac" ab.xd "$ab" new-bc.xd)
cb=$(q invert new-bc.xd "$rebased" cb.xd)
q apply cb.xd "$cb" layout.json c.raw b.from-c
cmp b.raw b.from-c
```

XD01 records typed endpoint hashes and one compressed XOR per changed tile. Whole-file pins authenticate deltas. An equal reference needs no payload read. Sibling differences use verified residuals directly and skip the anchor. For unrelated records the implementation decodes only the necessary tiles and reports the count in `Delta::decoded`. Composition and rebasing expand residuals a tile at a time without reconstructing intermediate snapshots. Inversion swaps endpoints. The layout JSON must match byte for byte. Applying checks every original and resulting tile before returning any output. A successful diff does not certify the health of payloads it skipped.

## Rust integration

```rust
use qatq::checkpoint::portable::collective::Archive;

fn restore_pair(file: &[u8], trusted_pin: &str, expected_layout: &[u8],
                a: &mut [u8], b: &mut [u8]) -> Result<(), String> {
    let archive = Archive::open(file, trusted_pin)?;
    if archive.layout_json() != expected_layout {
        return Err("wrong model or layout".into());
    }
    let statuses = archive.restore_into(&mut [(0, a), (1, b)], 4)?;
    for result in statuses { result?; }
    Ok(())
}
```

Use `restore_many` for owned buffers and `ranges` for mixed member and byte-range requests. Each call schedules each needed record once and verifies predictors before use. A failed record affects only dependent outputs. `restore_into` validates all destination sizes before work and all blocks of each member before copying that member. It avoids the second owned output allocation. A healthy destination can change even when a peer fails. Use `Batch::blocks` and `encoded_bytes` for scheduled work, including failed dependencies. They exclude the index, padding and physical I/O effects.

## Authentication, format and limits

Use only within one trust domain. A pin is an external commitment, not a signature or encryption. Shared records, sizes and training statistics can reveal similarity and distributions. Do not train on another tenant's data. A trusted CL01 pin is SHA-256 of the aligned header. Each record binds encoded SHA-256 and typed raw SHA-256. Payload padding must be zero on access. Corruption outside a requested dependency set may remain undetected until that region is read. Restore every member to check the full archive.

CL01 starts with QATQCL01, header length, layout length and layout bytes, row and unique counts, profile length and optional profile. Next are row-major zero-based record indices followed by descriptors in first-use order. Each descriptor carries a codec byte (raw 0, NT16 1, XOR 2, profile 3), one-based predictor or zero, decoded and encoded lengths, typed and encoded digests. All integer fields except the codec and profile use little-endian u32. Zero-pad header and each payload to 64-byte boundaries. Offsets follow cumulatively. No paths, pointers, chains or cycles are stored. XD01 uses QATQXD01, layout length and layout, then pairs of raw typed digests, residual length and residual bytes. Length zero means unchanged.

Limit each collection to 1–16 snapshots, 64 MiB per snapshot, 256 MiB combined, 1 MiB layout JSON and 2 MiB index. Each tile holds at most 64 KiB. Each batch accepts 1–16 requests, 1–16 jobs and up to 256 MiB total requested output. These are logical limits. In addition to input storage, batch decoding may hold up to 256 MiB verified tile data and 256 MiB owned outputs plus worker and metadata allocations. Training can also hold candidate encodings. Use smaller batches on memory-constrained hosts. Output publication does not imply durable fsync.

## Results and limitations

On one M4, restoring four related 4 MiB Phi-4 Mini tensor snapshots from resident buffers took 2.69 ms f16 and 2.60 ms bf16 with plain CL01. The v0.8.0 PB01 baselines took 7.07 and 7.58 ms. Sixteen related snapshots restored 3.26× and 3.53× faster. Plain CL01 saved 3.4–3.6% at four snapshots and 7.7–8.1% at sixteen. These workloads missed the 30–50% storage goal. Repeated identical inputs can grow slightly. Training reduced size further but was slower than PB01 for disjoint prompts. These are local tensor buffer results with four workers, excluding runtime import and disk. Read the [full measurements and replay steps](../validation/checkpoint-v0.9.0/README.md), [prior art](../validation/checkpoint-v0.9.0/AUDIT.md) and [Neon review dispositions](../validation/checkpoint-v0.9.0/REVIEWS.md).
