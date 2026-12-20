# QATQ v0.9 collective checkpoints

## Running checklist

- [x] M0 Prior art, feasibility and v0.8.0 baseline
- [x] M1 Cross-snapshot prediction and exact fallback
- [x] M2 Shared batch decoding with independent failures
- [x] M3 Embedded model profile
- [x] M4 Compressed-domain diff, composition and rebase
- [x] M5 Aligned verified region access and CLI
- [x] M6 Paired benchmarks, hardening, docs and review

See the [single-file checklist and benchmark](../validation/checkpoint-v0.9.0/living/sealed/README.md), [additional six milestones](../validation/checkpoint-v0.9.0/living/README.md) and the [living store](#living-checkpoints). Each milestone includes Antigravity Neon review. Migration, scheduling, remote trust and placement stay in PermeantOS.

## Living checkpoints

The optional LG01 store holds multiple exact generations with a variable token count. Use it when the producer already knows which rows changed. PB01, CL01 and LG01 are separate formats. An LG01 pin is the lowercase SHA-256 of one immutable JSON manifest. Obtain pins through trusted metadata. A pin provides neither confidentiality nor a signature. Keep one private directory per trust domain. Each open Store holds an exclusive lock, including read-only sessions. Share a single Store within a process and close it before opening the same directory elsewhere. Never point a store at an existing data directory. Use a local filesystem supporting advisory locks, hard links and atomic directory operations. The directory and its parents must remain under the owner's control. External writers, remote filesystems and moving the directory during use are unsupported.

### Try it locally

The example stores two layers, each containing K then V. Each stream contains token-major little-endian words ordered by head then channel. The 256-byte input contains four streams of eight tokens with two heads and two channels each. In production derive identity from a canonical description binding the model weights, runtime, layout and position semantics. LG01 cannot check that a supplied tail actually follows the prompt or that the model can use a subset of its heads.

```sh
set -eu
q() { qatq checkpoint portable living "$@"; }
python3 - <<'PY'
import hashlib, json
from pathlib import Path
shape = dict(identity=hashlib.sha256(b"example model, layout and positions").hexdigest(),
             layers=[0,1], heads=[0,1], width=2, dtype="F16")
Path("geometry.json").write_text(json.dumps(shape))
Path("kv.raw").write_bytes(bytes(range(256)))
Path("row.raw").write_bytes(bytes(8))
PY
q create history
a=$(q append history new geometry.json 4 fast kv.raw)
q inspect history "$a"
p=$(q prefix history "$a" 5)
b=$(q append history "$p" geometry.json 4 auto kv.raw)
c=$(q replace history "$b" 0 2 row.raw)
d=$(q transform history "$c" 8 reuse all all)
q export history "$d" standalone
q verify standalone "$d"
q pipeline standalone "$d" 2 streamed.raw
q restore history "$c" full.raw
cmp full.raw streamed.raw
q restore history "$a" original.raw
cmp kv.raw original.raw
```

Append takes equal-length tails in every stream. It writes only new payloads and updated metadata. Replace takes a zero-based stream index and first token and replaces complete rows, detaching affected dependent tiles. Prefix shares complete tiles and rewrites partial boundaries. Pass a previous pin to read or branch from that generation. A pin identifies the serialized generation. The same raw tensors can have different pins when tile boundaries or codec choices differ. A decode-time budget can change those choices as host load varies. Retain the returned pin for each commit. There is no mutable current generation. Persist a new pin only after a successful commit. All manifest and payload files are synced before success, with directory barriers on Unix. Windows does not perform the Unix directory barriers. Power-loss durability depends on the filesystem and storage device. A failed write can leave unreferenced files or an unpublished pin. A failed export can leave its new directory. Rollback means reopening a retained pin.

Only use `forget <store> <pin>` after retiring **every** external alias of that pin. This removes the manifest permanently. Other generations reference their own objects, never another generation. Run `collect <store>` separately with exclusive access to remove unreferenced b- objects. Collection fails closed on unreadable surviving manifests and stops before sweeping above 1,048,576 unique live objects. A failed unlink during sweep may leave garbage for a retry. Files with other names, including abandoned staging files, are left alone.

### Geometry, planning and compaction

- Use `F16` or `Bf16`. Each axis has 1–512 distinct unsigned 32-bit IDs. Head width is 1–1,024 words. Tile size in rows times head count times width times two must fit in 1 MiB. The CLI accepts 256 MiB of tails or 64 MiB of replacement data in one call. The Rust API takes borrowed slices.
- Each generation permits 262,144 tile references, 32 per immutable page and a 16 MiB root. Opening a pin reads the entire index. Appending still scales with metadata count. Inherited payloads are trusted by reference and verified on access. Run verify to audit all streams. Small appends incur per-file sync costs. Coalesce tails when latency matters.
- `transform <store> <pin> <tile-rows> <reuse|fast|auto> <layers|all> <heads|all>` accepts comma-separated IDs in desired order. Use larger tiles before reaching the reference limit. Reuse preserves compatible independent payloads after verification. Other tiles decode through bounded buffers. Reordering or removing heads preserves selected words exactly. The transform does not convert dtype, infer model compatibility or adjust rotary positions.
- Fast tries byte splitting with Zstd and raw fallback. Auto compares actual tile sizes including the codec byte. It trials raw, split, channel/head/token XOR, preceding paired layer XOR, sign/exponent/mantissa planes, transposed channels, head-major and channel-major within heads. Tags 0 through 9 follow this order. Only odd layer positions can predict from the preceding even position. Transform trials exclude the layer predictor. There is no external dictionary. Raw words preserve NaNs, subnormals and signed zero.
- Use `Store::append_with` with `Some(Policy { max_decode_ns: Some(20_000_000), max_tile_work: Some(16 << 20) })` for automatic selection with estimates. The decode budget covers new tensors only. It allocates each tile its proportional share by raw bytes and excludes cross-layer predictors. Each competitive candidate is verified and timed three times in memory. These are hot CPU estimates excluding I/O. Buffer estimates exclude allocator overhead, Zstd contexts and the caller. Neither is a hard latency or RSS guarantee. An infeasible tile aborts publication. Counts in `Commit.plan` describe automatic trials. `written` counts newly written file contents, `reused` counts identical on-disk publication hits and `copied` counts preserved tile references in prefix or transform.

### Progressive reads

Use `qatq::checkpoint::portable::living::Store` and `snapshot(pin)`. The iterator from `tiles(stream)` verifies one tile at a time. `restore_into` verifies an entire stream of up to 64 MiB before changing the caller's destination. CLI restore and pipeline stage output without overwriting existing files.

```rust
use qatq::checkpoint::portable::living::Snapshot;
use std::sync::atomic::AtomicBool;

fn consume(snapshot: &Snapshot<'_>, cancel: &AtomicBool) -> Result<(), String> {
    snapshot.with_workers(2, 1, cancel, |layers| {
        for layer in layers {
            let layer = layer?;
            // Feed the verified K and V into a private inference context.
            assert_eq!(layer.k.len(), layer.v.len());
        }
        Ok(())
    })
}
```

Each of 1–8 decoder workers has a bounded queue of 0–8 complete layers. The pipeline limits queued and in-flight raw layer bytes plus one consumer layer to 128 MiB. Worker scratch buffers, metadata and any outputs retained by the consumer are additional. Layers arrive in manifest order. Cancellation is cooperative between tiles. Exit the callback to unblock pending sends. A later failure cannot undo earlier callback actions. Keep the inference context private and discard it on any error. Publish tokens only after success. The [cold and warm validation](../validation/checkpoint-v0.9.0/living/validation/README.md) uses a test adapter for a pinned CPU configuration. Migration, scheduling, remote trust and runtime integration remain outside the codec.

See the [living benchmark report](../validation/checkpoint-v0.9.0/living/README.md) for controls, limitations and reproduction.

### Single-file checkpoints

Keep mutable generations in LG01. Use `seal` to copy a verified generation into one independent LP01 file for repeated restores. Keep the printed format and pin in trusted metadata. From the example above, with the original generation still available, run

```sh
receipt=$(q seal history "$a" cache.lp)
q unseal cache.lp "${receipt#LP01 }" restored.kv
cmp kv.raw restored.kv
```

For a dense llama cache with zero-based consecutive layers and heads, absolute positions, row layout and the model SHA-256 as identity, `seal-adaptive-llama` can spend more time encoding to limit file size. It compares the complete LP01 candidate, including optional level-6 split compression per tile, with an actual standalone PB01. PB01 wins ties. This mode needs up to 64 MiB of total raw KV plus encoding workspace and candidate storage. Retain expected geometry separately. PB01 spans are named kv0, kv1 and so on in K,V order. A PB01 win gives up progressive LP01 access and may increase latency. Prefer plain LP01 for frequent resumes. In the M4 CPU test, adaptive SmolLM2 saved 0.60% versus plain LP01 at 3.57× the warm and 3.24× the cold median latency. Adaptive Qwen and Phi cold p95 measured 41 and 193 ms versus 28 and 110 ms for plain LP01. Use adaptive only when the file size ceiling matters more.

```sh
receipt=$(q seal-adaptive-llama history "$llama_pin" selected.kv)
case "$receipt" in
  "LP01 "*) q unseal selected.kv "${receipt#LP01 }" exact.raw ;;
  "PB01 "*) qatq checkpoint portable restore selected.kv "${receipt#PB01 }" exact.raw ;;
  *) exit 1 ;;
esac
```

Rust callers use `Snapshot::seal` or `Snapshot::seal_adaptive_llama`. Check `Selection::is_portable()` to select `Bundle::open` with a whole-file pin or `Sealed::open` with an index pin. Compare geometry and tokens against trusted expectations before use. `Sealed::restore_into` stages one stream and `restore_file` publishes only a complete new file. Both accept streams up to 64 MiB each. Use `Sealed::with_workers(jobs, ahead, &cancel, consume)` to overlap reads with inference. Keep all effects private until it returns success. A callback must drain all layers. Cancellation is cooperative and joins wait for filesystem operations.

Workers pull independent streams and deliver pairs in order. Unix uses positional reads. Other platforms serialize the file cursor. The decoded window is the smaller of the stream count and max(2, jobs × (ahead + 1)). The window plus one pair must fit in 128 MiB. Larger pairs can use `restore_file`. Encoded buffers, decoder scratch, index and caller-retained layers are additional. Use 1 to 8 workers and 0 to 8 lookahead. See the [three-model measurements](../validation/checkpoint-v0.9.0/living/sealed/README.md).

LP01 begins with QATQLP01, two little-endian u32 values for geometry byte length and total tile count, then geometry JSON and stream-major records. Each record has u32 rows, u32 encoded length and two binary SHA-256 digests covering encoded and raw bytes respectively. The trusted SHA-256 covers that entire index. The payload follows in record order with no gaps. Layer predictors are materialized on export. Limits are 16 KiB of geometry, 262,144 records and 1 MiB raw per tile. Opening validates the index and length. Reading verifies payloads on demand. Use the same private filesystem and trust assumptions as LG01.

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

## Restore-aware planning (v0.9.1)

Use this opt-in workflow for ordered, token-major K,V streams. Ordinary `save --layout` still uses the existing profiles and formats. A portable layout does not describe the head geometry required here. Use your model's actual geometry and keep all pins in separate trusted storage.

For a local demonstration, use a new private directory and run these commands with the development binary on PATH. The sample identity is illustrative. Each token has one four-word head, one K stream and one V stream.

```sh
printf '{"identity":"%064d","dtype":"F16","layers":[0],"heads":[0],"width":4}\n' 0 >geometry.json
python3 -c 'open("kv.raw","xb").write(bytes(range(256))*512)'
qatq save kv.raw base.lp --geometry geometry.json --optimize restore
```

Copy the JSON receipt's `pin` to `PIN`. Replace `NEXT` with the pin from optimize. Commands planning or comparing files print JSON. Add `--json` for structured errors.

```sh
qatq analyze base.lp --pin "$PIN"
qatq optimize base.lp next.lp --pin "$PIN" --max-size-overhead 2%
qatq equivalent base.lp next.lp --pin "$PIN" --other-pin "$NEXT"
qatq restore next.lp recovered.raw --pin "$NEXT"
cmp kv.raw recovered.raw
```

- Analyze performs a full verified scan without publishing files. It tries the original bytes, raw storage, split Zstd at levels 1 and 6 and a level-1 frame that flushes between the low and high byte planes. The last variant uses a fast match strategy with a seven-byte minimum match. It stays within the existing tag 1 format. The smallest tested representation is a per-tile minimum including framing. The default 2% allowance is relative to this minimum. Pass an integer from 0 to 100 with optional percent sign. Use 0% for size.
- The planner measures five hot decodes per candidate including both hashes. It ranks upgrades by estimated nanoseconds saved per extra byte, then fits them into one shared allowance. This greedy policy gives no global optimality or latency guarantee. Save uses 128 rows or fewer per tile. Optimize preserves boundaries, tries alternatives for each tile and copies winning original payloads intact. It requires no model. It writes a new file, verifies its complete identity before publication and refuses existing outputs.
- Only analyze runs nine alternating paired replays. Positive `hot_saved_ns_median` favours the proposed encoding. The interval gives the second and eighth ordered differences. This is a local variability indicator that excludes disk, process startup and runtime work. An interval spanning zero warrants measuring on your hardware. Optimizing again may make different choices.
- The planner and trainer accept up to 64 MiB raw and 4096 records. Candidate buffers, training and verification require additional memory. Full rewrites are expensive. Keep the originals until you have evaluated the new file. Use the same private local filesystem assumptions as LP01.
- Equivalent checks all payloads, returning failure for different geometry, bytes or invalid pins. The content ID is SHA-256 over ASCII `qatq:ordered-kv:v1` followed by a zero byte, the 64-byte lowercase identity, a dtype byte (1 f16, 2 bf16), layer then head axes (each a u32 count and ordered u32 IDs), u32 width, u64 token count and all K,V bytes in order. Integers are little-endian. Tile boundaries and codecs are excluded. Continue to authenticate each representation with its own trusted pin.

### Experimental shared dictionary

Train on a separate LP01 from the same trusted model, dtype and layout. The trainer samples up to 4096 byte-split chunks of up to 2048 bytes. Use at least 32 chunks of 256 bytes or more. Protect the dictionary like raw KV because it can contain training data. Avoid sharing across trust boundaries. Keep it available for the lifetime of all dependent files.

```sh
qatq dictionary train training.lp shared.qdict --pin "$TRAIN"
qatq optimize base.lp compact.qd --pin "$PIN" --dictionary shared.qdict --dictionary-pin "$DICT" --max-size-overhead 0%
qatq verify compact.qd --pin "$COMPACT" --dictionary shared.qdict
qatq equivalent base.lp compact.qd --pin "$PIN" --other-pin "$COMPACT" --other-dictionary shared.qdict
qatq restore compact.qd restored.raw --pin "$COMPACT" --dictionary shared.qdict
```

Use the training receipt's `dictionary_pin` for DICT and optimize's `pin` for COMPACT. The same dictionary options work on geometry-based save and analyze. Check `dictionary_tiles` and count `dictionary_bytes` separately from the file budget, amortised across actual uses. A requested dictionary always produces a dependent QD01, even if zero tiles win. Prefer LP01 unless the measured savings justify the dependency.

QD01 uses magic `QATQQD01`, LP01 framing with an extra 32-byte SHA-256 of the external dictionary immediately after geometry, and a trusted pin covering the complete extended index. Codec 10 stores one Zstd frame of byte-split words using that dictionary (maximum 8192 bytes). Existing LP01 readers reject this format. QD01 supports restore, verify, inspection and equivalence. Planning and training start from LP01. To make a QD01 independent, restore and save again with the original geometry and no dictionary.

When testing a dictionary, compare `independent_minimum_bytes` against `smallest_tested_bytes`. The receipt field `dictionary_break_even_files` gives the first file count at which a shared dictionary beats the independent minimum, assuming the same savings per file. A null value means it never pays for itself on that assumption. This estimate is for minimum-size plans, irrespective of the allowance you requested.

For frequent local restores, start with `qatq optimize base.lp next.lp --pin "$PIN" --max-size-overhead 0%`. In the [follow-up comparison](../validation/checkpoint-v0.9.1/tuning/README.md), this setting improved both warm restore time and size on the tested Apple M4. Offline planning took hundreds of milliseconds to over a second in these tests. The default 2% allowance can produce a larger file than the original. Measure repeated use before adopting it. Apple Silicon macOS uses CommonCrypto for tile verification from 1024 bytes, with portable SHA-256 fallback. Both encoded and decoded hashes remain mandatory.

See [initial measurements and replay](../validation/checkpoint-v0.9.1/README.md).
