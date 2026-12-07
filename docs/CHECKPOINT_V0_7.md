# QATQ v0.7 checkpoint guide

## Implementation checklist

QATQ owns lossless representations, verification, and restore plans. Callers own transport, runtime injection, and cutover.

- [x] Start from the released v0.6 code in an isolated worktree.
- [x] Request a public/synthetic, read-only Antigravity Neon performance review.
- [x] Receiver-aware planning. Produce a normal verified checkpoint manifest and object set using verified inventory, up to four independent bases, and shared base costs. Check cold, partial, warm, retry and repeated-object cases.
- [x] Authenticated range restores. Produce a trusted index root with independently authenticated bounded pages and read a selected block range through caller-supplied positional reads. Check malformed indexes, corrupt payloads and unnecessary reads.
- [x] Native f16/bf16 codec. Implement an opt-in exact payload with a raw fallback and bounded decode. Compare size and CPU against the current codec, including small and incompressible inputs.
- [x] Layout-independent checkpoints. Canonicalise declared reversible dense axis permutations and endianness per block and reconstruct the original export. Validate shape, byte counts, dtype, and invalid permutations.
- [x] Archive repair. Protect compressed objects with optional bounded parity, prioritise independent bases and shared objects, and verify recovered content against the trusted archive index. Exercise damage within and beyond the redundancy budget.
- [x] Run CLI end-to-end and regression tests, fmt, Clippy, full feature tests and targeted compatibility and performance checks. Clippy reports existing repository warnings.
- [x] Reconcile Neon findings and record evidence and limits before presenting the branch for review.
- [x] Link the usage guide from the README and related docs, run the CLI examples, and compile and run the Rust range example.

- [x] Verify CI on the final feature revision, review changes, and merge [PR #63](https://github.com/kabudu/qatq/pull/63).

Keep v0.6 file readers and default writers compatible. New formats are opt-in. Store and archive inputs have explicit byte and work limits. Pin roots and manifests through a trusted caller channel. Never publish a partial restore. Release publishing requires a separate request.


## Receiver-aware plans

Start with the same compatibility identity for the target and its candidate
bases. The sender must be able to read both checkpoints. Use an empty
`receiver` directory to try a cold receiver, or point to the existing store
to plan around its verified inventory. Use new paths for the planned store
and manifest. This example uses `jq` to read the JSON receipt.

```sh
base_sha=$(qatq checkpoint pack base-layout.json base.state sender base.manifest)
target_sha=$(qatq checkpoint pack target-layout.json target.state sender target.manifest)
mkdir -p receiver
qatq checkpoint plan-adaptive target.manifest "$target_sha" identity.json \
  sender receiver planned-store planned.manifest 0 0 base.manifest "$base_sha" \
  > plan.json
planned_sha=$(jq -er .manifest_sha256 plan.json)
qatq checkpoint recover planned.manifest "$planned_sha" identity.json \
  planned-store receiver restored.state
cmp target.state restored.state
```

Supply up to four independent base manifest and trusted SHA-256 pairs. The
two required cost arguments are the estimated cost per object request and
per delta decode, expressed in byte-equivalent integers from 0 to
4,294,967,295. Use zero for both to optimise for bytes alone. The planner
charges a missing base once across the group using it and reuses up to
16 MiB of evaluated encodings.

For remote recovery, transfer the new manifest and staged objects listed
in `plan.objects[].name`. The receipt also gives `plan.reusable_blocks` and
`plan.encoded_bytes`. Obtain the manifest digest and compatibility identity
through a trusted channel, then run `checkpoint recover` with the downloaded
objects as the source store and the original receiver store as the
destination. A retry reuses verified progress. Replan from the original
source when receiver inventory changes. Use ordinary `checkpoint pack` for a
portable standalone copy.

## Authenticated range reads and repair

Start with an [indexed archive and its trusted index SHA-256](CHECKPOINT_ARCHIVES.md#create-and-inspect-an-archive).
Here `edited` is a snapshot name and `k.layer.4` is a tensor name from its
checkpoint layout. Block indexes are zero-based. Both ranges include the
start and exclude the end. Use new output paths.

```sh
root=$(qatq checkpoint archive index history.qatqarc "$archive_sha" history.qatqidx)
qatq checkpoint archive range history.qatqarc history.qatqidx "$root" edited 128 132 blocks.raw
qatq checkpoint archive tensor-range history.qatqarc history.qatqidx "$root" edited k.layer.4 128 192 keys.raw
```

Keep the companion root SHA-256 in trusted metadata together with the archive
location. The Rust `RangeArchive` uses caller-provided `RangeRead` implementations
over immutable archive and index objects. The CLI uses local files. Reads fetch a
small directory, relevant 64-block authenticated pages, and the payload ranges
needed for the selection. The reader reuses the most recently authenticated page.
The caller supplies any transport-level batching. A tensor range emits whole
verified blocks intersecting the token interval in snapshot order. The existing archive's snapshot
and object limits still apply. A request that spans many pages fetches them in
order and stages output until verification completes.

Build a companion with parity to let the same restore commands repair a
protected object during a read. Use the root returned by this build.

```sh
repair_root=$(qatq checkpoint archive index history.qatqarc "$archive_sha" \
  protected.qatqidx --parity-bytes 1048576)
qatq checkpoint archive range history.qatqarc protected.qatqidx "$repair_root" \
  edited 128 132 repaired-blocks.raw
```

The limit covers parity payload bytes. Directory,
hash, and descriptor bytes are tracked separately. Objects referenced by more
blocks or used as delta bases receive priority. Similar encoded sizes share a stripe
to limit padding overhead. Each stripe covers up to eight
objects and can reconstruct one bad or unavailable encoded object. The reader
verifies parity, surviving encoded members, the reconstructed object, and the
decoded block. This repairs a selected read without modifying the archive.
Keep the companion independently available if you need protection against loss of
the archive's payload storage. Index creation returns an error if the budget
cannot cover any stripe. If repair fails, the selected restore returns an
error without publishing an output file.

### Use the range reader from Rust

The local-file example shows both lengths and the trusted root required to
open the reader. For a remote backend, implement `RangeRead::read_exact_at`
with immutable positional reads and return an error for short reads.

```rust
use qatq::checkpoint::archive::RangeArchive;
use std::{fs::File, path::Path};

fn restore_keys(trusted_root: &str) -> Result<(), Box<dyn std::error::Error>> {
    let index = File::open("history.qatqidx")?;
    let archive = File::open("history.qatqarc")?;
    let index_len = index.metadata()?.len();
    let archive_len = archive.metadata()?.len();
    let mut reader = RangeArchive::open(index, index_len, archive, archive_len, trusted_root)?;
    reader.restore_tensor_range("edited", "k.layer.4", 128..192, Path::new("keys.raw"))?;
    Ok(())
}
```

Use `read_block` to return one block as bytes or `restore_range` to write
a block interval to a new file.

## Reversible layout maps

Use a v1 canonical checkpoint layout with the same model, runtime semantics,
tensor identities, token positions, and span boundaries for each physical layout.
The canonical order inside each typed block is token, head, channel, in little
endian. Each physical span must be contiguous in the input file.

A map contains one entry for each span and the SHA-256 of the exact canonical
layout file. Compute it with `shasum -a 256 layout.json`. Axes `0`, `1` and `2` describe token,
head and channel. The order lists axes from slowest to fastest. Use `null` for
opaque spans or spans already stored in canonical order.

```json
{"version":1,"layout_sha256":"<64 hex characters>","blocks":[null,{"shape":[32,2,64],"order":[1,0,2],"big_endian":false}]}
```

```sh
qatq checkpoint layout normalize layout.json physical-map.json snapshot.raw canonical.raw
qatq checkpoint pack layout.json canonical.raw store canonical.manifest
qatq checkpoint layout denormalize layout.json physical-map.json canonical.raw physical.raw
```

For a reconstruction from storage, run `checkpoint restore` to obtain the
canonical bytes before denormalising. Preserve each physical map and the
exact layout file. The transform only permutes bytes within a span. Dtype casts, position changes, automatic model identity inference, and
cross-block reordering are outside this contract.

## Native tensor block codec

```sh
qatq checkpoint native encode bf16 one-kv-block.bf16le one-kv-block.qatqnt
qatq checkpoint native decode one-kv-block.qatqnt roundtrip.bf16le
```

The independent block format supports f16 and bf16 spans up to 1 MiB and uses
separate byte planes, a bf16 rotation that isolates exponent bits, a raw lane
for near-uniform residuals, and an uncompressed fallback. For Rust, call
`qatq::checkpoint::native::encode_block(raw, TensorDType::Bf16)` and
`qatq::checkpoint::native::decode_block(&encoded)`. The decoder returns the
dtype and verified bytes. The raw input must be a nonempty little-endian
block with an even byte length. Use `f16` or `TensorDType::F16` for binary16.
The existing checkpoint encoder continues to use its established default. Run `cargo run --release --example checkpoint_native_bench -- layout.json checkpoint.state`
to compare both encoders and decoders on an identical set of blocks.

## Validation evidence

Both real Qwen2.5 native cache replays used the same partially warm receiver for
each plan. It already held the shared blocks, half of the older-only objects and
one eighth of target-only objects. Byte counts exclude manifests and framing.

| Dtype | Independent objects | Fixed single-base delta | Adaptive plan |
| --- | ---: | ---: | ---: |
| f16 | 265,312 | 212,585 | 173,096 |
| bf16 | 214,457 | 169,241 | 137,915 |

Both replays restored the full state exactly using the candidate and the published
v0.6.0 macOS binary. A selected delta range restored
after damage to its base. Each capture also survived a head-first layout
conversion and restored its original bytes, including opaque headers.

On the same captures, the native experiment was measured over 768 blocks per
dtype, with seven timed repetitions in alternating codec order. These are local
median wall times under a contended host. The codecs use different envelope
integrity metadata. Sizes include both envelopes.

| Dtype and codec | Encoded bytes | Encode median | Decode median |
| --- | ---: | ---: | ---: |
| f16 QATQ exact | 5,127,578 | 21.19 ms | 11.54 ms |
| f16 native | 5,136,473 | 11.17 ms | 6.81 ms |
| bf16 QATQ exact | 4,079,977 | 25.57 ms | 11.74 ms |
| bf16 native | 4,178,077 | 14.94 ms | 7.23 ms |

The native codec stays opt-in while broader measurements are gathered. There
is no claim of a production migration speedup from these timings.

Antigravity Neon reviewed the v0.6 baseline and the candidate PR. The follow-up
changes avoid duplicate transfers when a target also serves as a base, make the
planner count marginal savings, reuse authenticated index pages, and apply a
decoded XOR delta without cloning the base. The native path reuses the existing
NEON byte-plane kernels and rejects mismatched Zstd lengths and frame boundaries
before decoding. The layout map pins the canonical layout digest. Additional x86
SIMD kernels and WAN range batching remain follow-up work.
