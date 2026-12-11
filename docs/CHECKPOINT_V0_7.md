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
needed for the selection. A tensor range emits whole verified blocks intersecting
the token interval in snapshot order. The existing archive's snapshot and object
limits apply. The reader stages output until verification completes.

### Range restores

Use the existing commands and Rust API with the same archive, sidecar and root
digest. For batch restores, the reader plans up to eight selected blocks at a
time. It combines nearby encoded payload and base reads into contiguous
requests of up to 4 MiB. Each combined request can include up to 16 KiB of
unselected data and at most one extra byte per eight selected bytes. The
reader keeps four authenticated pages and up to four verified independent
bases, capped at 4 MiB of decoded base data.

Each selected object is still verified independently. When a combined read
fails or cannot verify a selected object, the reader retries the precise
object range. If that exact read cannot verify a parity-protected object, the
parity repair path applies. Single-block reads start with precise requests.
Caller-supplied readers still open immutable objects and provide exact
positional reads. They can use one HTTP Range GET per request without a
multipart API.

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

### Lower-request parity repair in v0.7.2

The reader reuses encoded stripe members that are already in the current
restore window. It independently checks each member against the authenticated
stripe descriptor, including any member present in bytes fetched to bridge a
gap. It combines nearby missing members under the same range bounds and
retries suspect slices exactly. After two combined reads return I/O errors,
the rest of that operation uses exact reads. A new operation gets its own
retry budget.

This applies automatically to block and tensor range restores and to
single-block repair. Existing archives, companion indexes, commands and
Rust APIs work without changes. The one-object-per-stripe recovery limit
still applies. The reader publishes a new file only after complete
verification and leaves any existing destination intact on failure.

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

### v0.7.1 range restore measurements

An Apple M4 client restored ranges from the same indexed f16 and bf16
Qwen2.5-0.5B-Instruct captures in SeaweedFS 4.57 over loopback HTTP. Both
versions used the same persistent positional reader. The table shows 20
interleaved, cold-reader trials per cell with 8 ms of delay added per GET.
Timing includes opening the archive and publishing the restored file.
Every trial was compared byte-for-byte with the original range.

| Dtype | Requested blocks | GETs, v0.7.0 to candidate | Response body bytes, both | Restore p95, v0.7.0 to candidate |
| --- | ---: | ---: | ---: | ---: |
| f16 | 64 | 73 to 21 | 458,181 | 900 to 262 ms |
| bf16 | 64 | 73 to 21 | 382,797 | 1,008 to 272 ms |
| f16 | 128 | 141 to 37 | 903,242 | 1,927 to 489 ms |
| bf16 | 128 | 141 to 37 | 743,448 | 1,722 to 466 ms |

On loopback without added delay, 64-block p95 fell from 42.8 to 20.2 ms
for f16 and 56.8 to 16.8 ms for bf16. A single block used six GETs and
the same body bytes in each version. Local-file single-block p95 moved
from 0.281 to 0.284 ms for f16 and held at 0.292 ms for bf16. One
loopback 128-block run per version and dtype showed peak process RSS
changing from 4.58 to 4.69 MiB for f16 and 4.55 to 4.64 MiB for bf16.
These are local S3-compatible measurements, with the delayed trials
modelling network cost. Production object-store latency will vary.


### v0.7.2 parity repair measurements

We replayed the same Qwen2.5-0.5B-Instruct f16 and bf16 captures used in
the v0.7.1 benchmark from SeaweedFS 4.57 over loopback HTTP. Both readers
used the same original archives and sidecars, including the same damage.
In the existing 64-block window `64..128`, we flipped one encoded byte in
each of its four protected delta bases, one per stripe. We ran 12 interleaved
cold-reader trials per dtype and version with 8 ms of added delay per GET.
Timing includes opening the archive and publishing the file. Additional
repair GETs are measured by subtracting the healthy case from the damaged
case for each version.

| Dtype | Total GETs | Additional repair GETs | Response body bytes | Median restore time |
| --- | ---: | ---: | ---: | ---: |
| f16 | 61 to 36 | 40 to 15 | 700,027 to 554,085 | 670 to 398 ms |
| bf16 | 61 to 36 | 40 to 15 | 582,448 to 462,104 | 659 to 395 ms |

That is 62.5% fewer additional repair GETs and 41.0% fewer total GETs for
both dtypes. Healthy 64-block restores used 21 GETs and identical transfer
bytes on both versions. Reading each of the four damaged blocks separately
took 16 to 10 GETs, with 9 to 3 additional repair GETs. Every successful
restore matched the original bytes. Two corrupt members in the same stripe
failed after a 415,524-byte healthy prefix. The restore left no new output
or staging file and preserved a pre-existing destination.

We also tried speculative index-tail reads in the HTTP adapter. A 24 KiB
tail reduced a healthy cold single-block read from six to five GETs and
added 785 bytes on both captures. A 32 KiB tail added 8,977 bytes, and a
16 KiB tail added 16,376 bytes while still requiring six GETs. The roots
were 23,783 bytes on both sidecars. Because the root size is known only
after reading the footer, the default still reads the footer and root
exactly. These timings model request cost on a local S3-compatible endpoint.


### Recovery reports and spread parity

`recovery-report` models a single contiguous unreadable byte range entirely
inside the encoded archive payload. It follows the selected objects and
their delta bases through verified index pages and stripe descriptors. It
assumes an intact archive header, trusted companion index, and valid,
readable parity. QATQ opens the archive and reads its header. The report
uses metadata for the analysis and performs no payload or parity reads.
Use an actual restore to check the current health of stored bytes.

```sh
# Build a spread layout and save the returned root in trusted metadata.
root=$(qatq checkpoint archive index history.qatqarc "$archive_sha" \
  spread.qatqidx --parity-bytes 1048576 --parity-layout spread)

# Ask about a 4 KiB gap for the whole snapshot, selected blocks or a tensor range.
qatq checkpoint archive recovery-report history.qatqarc spread.qatqidx "$root" edited 4096
qatq checkpoint archive recovery-report history.qatqarc spread.qatqidx "$root" edited 4096 64 128
qatq checkpoint archive recovery-report history.qatqarc spread.qatqidx "$root" edited 4096 k.layer.4 128 192
```

The JSON report includes `guaranteed_gap_bytes`, the largest single gap the
selection can survive at every payload offset. For the requested gap size,
`unrecoverable_starts` counts byte offsets where the selection would fail.
A zero count means the model predicts recovery for every possible start.
`shortest_failure` gives a half-open counterexample, the dependency and
optional second stripe member it hits, and how many selected blocks use
that dependency. Rust callers with a `RangeArchive` use `recovery_report`
or `tensor_recovery_report`.

Spread parity redistributes already selected objects among stripes when it
improves their minimum physical separation and fits the same budget.
Tight budgets or small groups can leave some stripes unchanged. A stripe
still repairs at most one missing member, and spreading can require more
GETs to repair an isolated fault. Locality stays the default. Existing
readers can use the new companion index with its newly returned root.
Keep the companion available separately from the archive.

The range reader now retains up to 32 decoded objects and 32 encoded range
buffers for the current restore, capped at 4 MiB of bytes in each cache.
Decoded reuse requires the same indexed object and base. A stripe member
from an earlier buffer still needs its authenticated encoded digest
before it can contribute to parity. Staged publication protects existing
destinations when a restore fails.

### v0.7.3 measurements

Both versions used the same Qwen2.5-0.5B-Instruct f16 and bf16 captures from
the previous benchmark. HTTP tests used SeaweedFS 4.57 on loopback. The
64-block and tensor cases used 12 interleaved cold-reader trials per
configuration with 8 ms added per GET. The whole-snapshot confirmation
used 24 interleaved cold-reader trials without added delay. Every
successful restore matched the original bytes.

| Workload | Total GETs, v0.7.2 to v0.7.3 locality | f16 response bytes | bf16 response bytes |
| --- | ---: | ---: | ---: |
| Blocks `64..128` | 21 to 18 | 458,181 to 458,142 | 382,797 to 382,758 |
| Tensor `v.layer.0`, tokens `32..480` | 8 to 7 | 88,997 to 86,006 | 81,342 to 78,907 |
| All 817 blocks | 217 to 169 | 5,536,943 to 5,533,341 | 4,474,584 to 4,471,538 |

The tensor case saved 12.5% of GETs, below the 20% target. The full snapshot
saved 22.1%. The 64-block median was 235 to 200 ms on f16 and 241 to 210 ms
on bf16. Whole-snapshot p95 was 275 to 227 ms on f16 and 142 to 130 ms
on bf16. Peak process RSS for that workload rose from 15.3 to 18.1 MiB
on f16 and from 15.2 to 17.7 MiB on bf16.

At the same 1 MiB parity payload cap, the locality index reproduced the
v0.7.2 companion byte-for-byte. Both layouts covered all 65 dependencies
in the tested 64-block selection.

| Dtype | Parity bytes, locality to spread | Guaranteed gap, locality to spread | Failing starts for a 4 KiB gap |
| --- | ---: | ---: | ---: |
| f16 | 677,181 to 680,433 | 1 to 8,890 bytes | 232,315 to 0 |
| bf16 | 543,454 to 540,077 | 1 to 7,106 bytes | 230,861 to 0 |

When the cap was tightened to the original **actual** parity bytes for
each capture, spread still reduced failing starts for 4 KiB gaps by
86.4% for f16 and 86.9% for bf16. The guaranteed gap under those tighter
caps stayed at one byte. For the single-fault HTTP case, locality on the
candidate used 22 GETs and spread used 28 on both captures.

On each capture, we injected 132 distinct contiguous losses of different
lengths and checked the outcomes against an independent dependency and
stripe calculation. Spread restored 130 of 132, compared with 69 for
f16 and 72 for bf16 using locality. These deliberately selected offsets
do not estimate a real-world fault rate. Above-budget failures left no
partial output or staging file and preserved existing destinations,
including failures after 293,400 healthy bytes on f16 and 423,716 on bf16.
The byte-exact repair also worked when the spread sidecar was read by
the published v0.7.2 CLI.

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

### Experimental adaptive native sub-blocks

```sh
root=$(qatq checkpoint native encode bf16 tensor.bf16le tensor.qatqns --sub-blocks)
qatq checkpoint native decode tensor.qatqns tensor.restored.bf16le
cmp tensor.bf16le tensor.restored.bf16le
qatq checkpoint native range tensor.qatqns "$root" 32 64 slice.bf16le
```

The range `32 64` returns 32 values (64 bytes). Offsets count 16-bit
values from zero, and the end offset is exclusive. Store the printed
directory SHA-256 in trusted metadata. The range reader authenticates
that directory and the decoded contents of every intersecting sub-block
before returning the selected values. Full decode checks the embedded
directory digest and every sub-block. If decoding or verification fails,
the CLI leaves an existing destination intact and publishes no partial
file.

The input is a nonempty, little-endian f16 or bf16 span of at most 1 MiB.
Each 4, 8 or 16 KiB sub-block can use the native Zstd byte planes, a
lossless bit-packed local exponent interval with literal exceptions, or
raw bytes. The encoder chooses by encoded size, and all bit patterns,
including NaNs and signed zeros, round-trip exactly. Sub-block size
depends on the raw artifact length.

Rust callers can use `qatq::checkpoint::native::encode_subblocks(raw, dtype)`
to get the artifact and directory SHA-256. Call
`SubblockReader::open(source, encoded_len, &root)?.read_values(32..64)`
with an immutable source implementing `qatq::checkpoint::archive::RangeRead`
and the exact encoded length in bytes. Reuse an opened reader to avoid
fetching the directory again for each selection.

The reader fetches adjacent selected payloads together in batches of
up to 64 KiB, without reading unselected sub-blocks. If a combined request
fails, it retries those sub-blocks individually and uses precise reads for
the remaining batches in that selection. Every selected sub-block still
has to pass verification before the reader returns any bytes.

This is a standalone native format. Native decode accepts both formats
in v0.7.4, and v0.7.3 reads only the original format. Native encoding
without `--sub-blocks` still produces the original format. Checkpoint
pack, restore and archive formats retain their existing paths.

#### Comparison with v0.7.3

The initial Apple M4 benchmark compared the v0.7.3 native codec with the
opt-in sub-block codec. It used the same 768 typed blocks per dtype from
Qwen2.5-0.5B-Instruct, then grouped those exact bytes into 48 per-tensor
artifacts. The held-out run used 60 per-tensor artifacts per dtype captured
with the llama.cpp CPU exporter from a pinned Q4_K_M conversion of
SmolLM2-135M-Instruct. [Held-out model and revision](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c)

The test read 32 values near the midpoint of each artifact, using full
decode then slicing as the v0.7.3 baseline. Narrow-read bytes include
the directory and the fetched encoded sub-blocks. Timings cover 24
interleaved warmed trials per case with in-memory sources. Every artifact
and selected range was checked against the original bytes.

| Workload | Dtype | Complete artifact bytes, v0.7.3 to sub-blocks | Narrow-read bytes saved | Narrow-read p95, ms | Full-decode median, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen blocks | f16 | 5,136,473 to 5,467,945 | 45.7% | 6.11 to 3.75 | 6.08 to 6.84 |
| Qwen blocks | bf16 | 4,178,077 to 4,425,899 | 45.7% | 6.20 to 4.15 | 6.37 to 7.78 |
| Qwen tensors | f16 | 5,001,199 to 4,965,187 | 87.5% | 4.36 to 0.74 | 4.41 to 5.58 |
| Qwen tensors | bf16 | 3,886,453 to 4,057,003 | 86.7% | 4.69 to 0.74 | 4.79 to 5.86 |
| SmolLM2 tensors | f16 | 1,152,129 to 1,167,432 | 62.5% | 0.99 to 0.46 | 1.00 to 1.23 |
| SmolLM2 tensors | bf16 | 935,597 to 947,095 | 62.3% | 1.25 to 0.52 | 1.27 to 1.44 |

Median encoding took 21% to 81% longer. Complete artifacts ranged
from 0.7% smaller to 6.5% larger, and full decodes took 12% to 26%
longer. Those results miss the promotion target of a 3% improvement in
complete size or 15% faster full decodes without a material regression
in the other measure. Sub-blocks remain opt-in.

#### Payload read batching

Reading the whole value range through an open reader reduced payload
requests without changing bytes fetched. Both dtypes showed the same
request counts.

| Capture | Payload reads per artifact, before to batched | Reduction |
| --- | ---: | ---: |
| Qwen blocks | 2 to 1 | 50% |
| Qwen tensors | 8 to 2 | 75% |
| SmolLM2 tensors | 3 to 1 | 67% |

A cold reader also makes two metadata reads. These counts were measured
with an instrumented in-memory source. Object-store latency depends on
request costs and reuse.

The follow-up benchmark used the same captures and 36 interleaved
trials per case. Reusing decode scratch and writing directly into the
result reduced median full decode time by 0.6% to 4.0% compared with
the initial sub-block implementation. Median encode time changed by
0.5% to 1.3%, and median single-sub-block read timings were within 4%.
The original and revised sub-block artifacts were byte-identical across
all six cases. Full decode remains 10% to 22% slower than v0.7.3.

### Verified compressed slices

QATQ v0.7.5 can publish a standalone compressed artifact for a selected
native tensor range. Encode with the indexed format when you plan to export
slices from the same artifact.

```sh
root=$(qatq checkpoint native encode bf16 tensor.bf16le tensor.qatqni --indexed-sub-blocks)
slice_root=$(qatq checkpoint native export tensor.qatqni "$root" 17 16384 slice.qatqni)
qatq checkpoint native decode slice.qatqni slice.bf16le --jobs 4
qatq checkpoint native range slice.qatqni "$slice_root" 0 64 first64.bf16le
```

Offsets count 16-bit values and the end is exclusive. In the exported
artifact, value zero is the first selected value. When the source is indexed,
export authenticates the compressed bytes of wholly selected sub-blocks
against the pinned directory and copies those bytes as they are. It decodes
and re-encodes partial boundary sub-blocks. Export from a v0.7.4 sub-block
artifact verifies selected sub-blocks by decoding them before reuse. The
source pin must come from trusted metadata for a correctly encoded artifact.
A failed export writes no partial file and preserves an existing destination.

Rust callers can use `encode_indexed_subblocks` and
`SubblockReader::export_values` in `qatq::checkpoint::native`. Keep the
returned directory SHA-256 with the exported artifact. `decode_block_with_jobs`
accepts a budget of one through 16 workers. Only large independent sub-block
artifacts use multiple workers. The CLI and Rust decoder wait for every
selected worker's verification before publishing or returning results.

The indexed format adds a new magic, `QATQNI16`, while keeping the
v0.7.4 default and `--sub-blocks` encoders byte-compatible. The indexed
format uses the same 45-byte header size, with the raw byte length in the
low 21 bits and the record count in the high 11 bits of its length field.
Each 37-byte record holds the mode, 16-bit encoded and raw lengths and
SHA-256 of its encoded payload. The SHA-256 directory root binds the
magic, dtype, lengths, order, modes and record digests. A correctly pinned
directory permits validation before a compressed payload is reused.
There are at most 256 records and 1 MiB of raw data. v0.7.5 reads both
sub-block formats. Indexed artifacts and exports require v0.7.5 or later.

#### v0.7.5 measurements

The Apple M4 benchmark used 36 interleaved trials per dtype and capture.
It compared v0.7.3 whole-block decoding, v0.7.4 sub-blocks, the original
v0.7.5 indexed implementation and the reviewed indexed implementation
with paired SHA-256 verification. The held-out TinyLlama 1.1B Chat CPU
capture produced 44 artifacts and 1,622,016 bytes per dtype.
[Pinned TinyLlama GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/52e7645ba7c309695bec7ac98f4f005b139cf465)

| Capture | Median full decode, v0.7.3 / v0.7.4 / original indexed / reviewed indexed, f16 ms | Median full decode, same order, bf16 ms | 32-value reads, fewer bytes than v0.7.3, f16 / bf16 |
| --- | ---: | ---: | ---: |
| Qwen blocks | 6.89 / 7.73 / 7.04 / 6.59 | 7.02 / 8.53 / 7.59 / 7.21 | 45.6% / 45.6% |
| Qwen tensors | 5.03 / 6.12 / 5.43 / 4.77 | 5.25 / 6.27 / 5.22 / 4.77 | 87.5% / 86.7% |
| SmolLM2 tensors | 1.18 / 1.40 / 1.30 / 1.20 | 1.39 / 1.55 / 1.39 / 1.27 | 62.4% / 62.3% |
| TinyLlama tensors | 1.36 / 1.68 / 1.56 / 1.41 | 1.51 / 1.89 / 1.67 / 1.51 | 77.0% / 76.6% |

Median single-worker full decodes took 5.0% to 12.2% less time than the
original indexed implementation and 14.6% to 23.9% less time than v0.7.4.
Against v0.7.3, the largest single-worker slowdown was 3.1% (TinyLlama
f16). At a matched four workers across independent artifacts, the
largest slowdown was 6.7% (TinyLlama bf16). In the earlier v0.7.5
measurement, a four-worker budget within individual artifacts reduced
the Qwen tensor medians by roughly 30% on existing v0.7.4 artifacts
versus one worker. Each 130,304-byte Qwen tensor used two workers under
that budget.

Cold narrow reads used the same three requests per artifact as v0.7.4,
with 0.08% to 0.17% more bytes fetched for the larger record entries.
Storage size, range requests and fetched bytes were identical between
the two indexed implementations. All full and narrow outputs were
byte-exact. Compatible v0.7.4 sub-block encodings were byte-identical
across all eight cases. These comparisons use local in-memory sources.

In 24 interleaved trials of exporting all but 11 leading and 13 trailing
values per tensor, compressed export took 32% to 68% less time than
decoding and re-encoding the same range. It decoded only the selected
boundary sub-blocks and produced exact bytes after restore. An
experimental shared exponent codebook won the size selection on only
15 sub-blocks across all eight cases and missed the restore gate. The
indexed format uses the established independent coding modes.

### Dense indexed research prototype

The prototype adds `--dense-indexed-sub-blocks` to
`qatq checkpoint native encode` and
`checkpoint::native::encode_dense_indexed_subblocks` to the Rust API.
It tries doubling the independent
sub-block size up to 32 KiB and selects that layout only when the complete
artifact is at least 2% smaller before the lane pass. The f16 lane pass
tries storing the residual plane raw and compressing the high plane with
Zstd. The bf16 lane pass tries compressing both planes in one frame.
It keeps an alternative when it saves the required bytes for that offer.
If lane compaction makes an eligible regular f16 layout as small as the
larger-record layout, it keeps the regular boundaries. Serial indexed
restores append authenticated decoded words to the result buffer.
It uses the same authenticated directory and per-payload SHA-256 hashes.
Existing readers can open outputs whose
records fit the previous 16 KiB limit. An artifact containing larger
records has the `QATQND16` magic and requires a decoder from this branch.
Keep the returned root with its encoded artifact. A compressor upgrade
can change the selected layout, payload bytes and root.
The ordinary indexed encoder remains the recommended format for range reads.

```sh
root=$(qatq checkpoint native encode bf16 tensor.bf16le tensor.qatq --dense-indexed-sub-blocks)
qatq checkpoint native decode tensor.qatq restored.bf16le --jobs 4
cmp tensor.bf16le restored.bf16le
qatq checkpoint native range tensor.qatq "$root" 32 64 selected.bf16le
```

The first larger-record prototype missed its promotion gates on Apple M4.
Two runs of 36
interleaved trials per case covered the eight v0.7.5 workloads and two
held-out TinyStories 15M captures. The prototype saved 2.92% in aggregate
against v0.7.5 indexed sub-blocks in both runs. The largest median
full-restore slowdowns across both runs were 7.41% at one worker and
7.98% at four concurrent workers across artifacts. Cold 32-value requests
stayed at three reads, but fetched 1.16% to 69.89% more bytes. Both formats
restored every tested byte exactly. The separately tried shared Zstd
dictionary saved less than 0.4% in its screening runs after dictionary
overhead. [Held-out GGUF](https://huggingface.co/ggml-org/models-moved/blob/aa8fd9b9b46c50f05dd4eac3ba4ea456e5cdafaa/tinyllamas/stories15M-q4_0.gguf)

The append-restore prototype saved 5.03% in aggregate on the same ten
workloads. In 48 interleaved comparisons per workload and worker count
on Apple M4, the median full restore took 0.72% to 25.16% less time than
v0.7.5 at matched one and four workers across artifacts. The largest
upper 95% confidence bound was 0.42% slower, on Qwen f16 tensors with
four workers. All 1,864 whole and narrow restores were byte-exact.
Cold 32-value reads made the same 5,592 requests and fetched 48.60%
more bytes in aggregate. Dense encoding is intended for offline,
write-once use. In six paired trials per capture, the dense encoder
measured a 15.13× geometric mean encode-time ratio against v0.7.5.
This branch remains experimental and its larger-record format may change.

## Parallel packing and restore

For a local checkpoint store, add `--jobs` after the output path to process
independent objects concurrently. The default is one worker. The accepted
range is 1 through 16. Start with four workers and measure on your storage.

```sh
sha=$(qatq checkpoint pack layout.json snapshot.raw store checkpoint.manifest --jobs 4)
qatq checkpoint restore checkpoint.manifest "$sha" identity.json store restored.raw --jobs 4
cmp snapshot.raw restored.raw
```

Parallel `pack` uses the same independent object representation and orders the
manifest as the layout specifies. Repeated content is packed once. Parallel
`restore` resolves both v1 and v2 manifests, verifies each decoded block and
writes in manifest order. A failed restore leaves an existing output intact
and publishes no partial file. A failed pack can leave complete reusable
objects, and publishes no incomplete manifest. Worker batches hold at most
one block per worker, with up to 1 MiB of raw block data each, plus codec and
I/O buffers. `pack-delta`, `pull`, `recover`, and archive commands retain
their existing execution paths.

### Measured local checkpoint performance

The same captured Qwen2.5-0.5B-Instruct state was packed into an empty local
store and restored on Apple M4. Each dtype was 6,263,340 bytes with 769
objects. The medians cover nine timed interleaved runs per worker count.
Timings include CLI startup and publication. The benchmark checked each
manifest, encoded object and restore against the serial reference.

| Dtype | Workers | Pack median | Restore median |
| --- | ---: | ---: | ---: |
| f16 | 1 | 120.94 ms | 33.07 ms |
| f16 | 4 | 71.12 ms | 21.05 ms |
| f16 | 8 | 67.42 ms | 19.51 ms |
| bf16 | 1 | 123.40 ms | 35.43 ms |
| bf16 | 4 | 74.40 ms | 24.36 ms |
| bf16 | 8 | 72.03 ms | 20.01 ms |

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
SIMD kernels remain follow-up work. The v0.7.1 reader implements bounded range coalescing.


### Layered and parallel compression experiment

An in-memory prototype ran the existing exact codec on 768 typed blocks
per capture. Blocks were batched in groups of 16, with one or four workers
processing independent groups in deterministic order. The optional second
layer used level-1 Zstd on each group of already compressed blocks and
kept the smaller representation. All variants restored the original bits.
The timings are medians from nine interleaved runs on Apple M4.

| Dtype | One worker encode / decode | Four workers encode / decode | Four workers with second layer | Extra bytes saved by layer |
| --- | ---: | ---: | ---: | ---: |
| f16 | 17.83 / 10.02 ms | 6.61 / 3.38 ms | 7.04 / 3.37 ms | 0.69% |
| bf16 | 22.12 / 10.43 ms | 7.30 / 3.52 ms | 8.09 / 3.50 ms | 0.80% |

Parallel groups alone produced the same encoded sizes as the serial
baseline. The second layer added encode time and requires reading and
inflating a complete group to recover one of its blocks. The experiment
supports evaluating bounded parallel work on independent existing objects
first. Better compression can be evaluated using reversible transforms
before entropy coding. The v0.7.1 restore changes use the existing format.


### Reversible transforms before entropy coding

A follow-up used the known token width in each of the same 768 typed
f16 and bf16 blocks. It tested QATQ's existing shape hint and forced
row XOR and wrapping subtraction before running the exact codec. Every
transformed block round-tripped. Forced transforms were charged five bytes
for the mode and stride. The existing hint selected the same sizes as
ordinary exact encoding. Choosing the smallest result after running every
candidate would save at most 0.32% for f16 and approximately 0.002% for
bf16 on these captures. Both forced transforms increased total bytes when
applied across all blocks. Parallel pack and restore use the established
exact representation.
