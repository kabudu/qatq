# QATQ 0.8.0 portable checkpoint work

Baseline v0.7.6, fb378047704c32aa320ff08dfc73f08a640d8f39. Changes are
opt-in. Original checkpoint and native readers and default encoders stay
compatible. QATQ owns local formats, codecs, proofs and measurements.
PermeantOS owns inventory exchange, migration, scheduling and cutover.

## Running checklist

- [x] Isolate from the live Metal work and build the tagged release.
- [x] M1 Reuse exact content across block boundaries, inserts and sliding windows.
  Verify pinned bases, cold fallback, identity and token spans.
- [x] M2 Slice, split, concatenate, replace, extract heads and layers,
  repartition and compact retained archive snapshots. Count actual decode work.
- [x] M3 Progressive sign/exponent and mantissa streams, explicit incomplete
  inspection and exact verified restore.
- [x] M4 Compact Merkle proofs for arbitrary value ranges, standalone
  verification and equality across compatible artifacts.
- [x] M5 Select a lossless representation from size, encoding, decoding,
  access, verification and working memory constraints. Explain infeasibility.
- [x] Neon review and disposition per milestone.
- [x] Compare v0.7.6 and candidate on the same real f16 and bf16 inputs.
  Publish sizes, timing spread, read/decode work and failed targets.
- [x] Corruption, truncation, bounds, compatibility, atomic-output and CLI
  lifecycle tests, feature matrix, packaging, documentation and final review.

Measure 50–90% fewer new bytes for substantial overlap and at least 90%
less decoding for a small edit. Count all required metadata. Test cold,
changed, appended and shifted data. Neither target is a universal claim.

## Choose the operation

Build with `cargo build --release --locked --bin qatq`. The examples assume
that binary is on PATH. Use a private, trusted output directory on a filesystem
supporting hard links. CLI data outputs are staged and published without
replacing existing files. Failure before publication leaves the destination
unchanged. Atomic visibility does not guarantee power-loss durability.
Store each pin with trusted metadata. A hash supplied by the same untrusted
party as the data provides no authentication.

| Need | Operation | What to retain |
| --- | --- | --- |
| Lowest cold storage cost | Existing checkpoint pack or pack-delta | Manifest, identity and objects |
| Reuse after shifts and boundary changes | portable pack | Bundle SHA-256 and any referenced standalone base |
| Change a few values | portable edit | Output bundle and JSON sha256 field |
| Retain selected snapshots | archive compact | New archive and new index SHA-256 |
| Inspect early statistics | portable progressive | Stream and **header** SHA-256 |
| Verify candidate bytes | portable proof | Trusted Merkle root, range and proof |
| Select a native block | portable optimise | Native file, file SHA-256 and optional directory root |

### 1. Content-defined bundles

Start with canonical little-endian bytes and a [v1 layout](CHECKPOINT_V0_5.md).
For example, this layout describes four BF16 values in two tokens.

```json
{"version":1,"identity":{"model_sha256":"0000000000000000000000000000000000000000000000000000000000000000","runtime":"example","position_semantics":"absolute","kv_layout":"token-major"},"spans":[{"name":"k.0","first_token":0,"token_count":2,"len":8,"dtype":"bf16"}]}
```

Use the actual model digest in production. Each span is at most 1 MiB.
Use one dtype per file, at most 64 MiB decoded, 96 MiB encoded, 16 MiB layout
and 65,536 records. Normalize physical layouts with `checkpoint layout normalize`
first. A content-defined cut follows the byte sequence independently of token
and span boundaries. The target layout preserves the declared tensor order
and positions. QATQ cannot infer valid positions or head dimensions.

```sh
base=$(qatq checkpoint portable pack layout.json old.raw base.pb)
pin=$(qatq checkpoint portable pack next.json next.raw next.pb --base base.pb "$base")
qatq checkpoint portable layout next.pb "$pin" saved.json
qatq checkpoint portable restore next.pb "$pin" restored.raw --base base.pb "$base"
cmp next.raw restored.raw
```

PB01 embeds authenticated native NT16 records, repeated content references
and the original layout. The word-aligned Gear cuts normally span 4 to 32
KiB. Identical streams can reference a whole base by pin even when repartitioned.
The CLI validates the complete file pin before extracting its layout. Layout
inspection alone skips payload verification. Reuse requires matching model,
runtime, position semantics, KV layout and dtype. A missing or corrupt required
base fails closed. With no matching chunks, packing produces the same standalone
bytes as omitting the base. For a cold receiver omit `--base` at the producer.
No chains. Keep the original standalone base or make a new one from restored
bytes. A portable base is an additional storage cost if you already have a v1
store. The two do not share content identifiers at the same granularity.

### 2. Editing and archive retention

Supply a target layout and a JSON array of parts. Each part selects a half-open
range of 16-bit **values** in the concatenated source, counted from zero. For
example, replace value 2 in a four-value file with the first value of a patch.

```sh
patch=$(qatq checkpoint portable pack patch.json patch.raw patch.pb)
echo '[{"source":0,"first":0,"end":2},{"source":1,"first":0,"end":1},{"source":0,"first":3,"end":4}]' > parts.json
qatq checkpoint portable edit layout.json parts.json edited.pb base.pb "$base" patch.pb "$patch"
qatq checkpoint archive compact history.arc "$index_pin" retained.arc s2 s5
```

For a split, produce each output with one slice. Concatenate by listing full
source ranges. Extract a layer by its contiguous range or a head by listing
one range per token at the declared stride. Repartition by passing the whole
range and a new layout. The caller specifies the meaning of these transforms.
Up to 16 compatible standalone sources share a 192 MiB encoded input limit.
At most 65,536 parts and 128 MiB of edge decompression are permitted.
The JSON report counts raw bytes represented by intact records, decoded bytes
and re-encoded bytes. Complete records rely on the trusted source pin.
The full source is read and hashed. Only clipped records require decoding.
One decoded record is cached. Rust callers can use
`qatq::checkpoint::portable::edit::compose`.

ARC1 compaction preserves archive order. It verifies raw hashes one object at
a time, retains compatible encoded records and rewrites a delta as independent
when its parent disappears. Recreate any range index or parity for the new
archive. Retaining children can increase size. No original archive is modified.

### 3. Progressive inspection

```sh
header=$(qatq checkpoint portable progressive encode bf16 old.raw cache.pg)
qatq checkpoint portable progressive inspect cache.pg "$header" 0
qatq checkpoint portable progressive inspect cache.pg "$header" 1
qatq checkpoint portable progressive inspect cache.pg "$header" 2
qatq checkpoint portable progressive restore cache.pg "$header" exact.raw
```

PG01 accepts 2 bytes through 64 MiB of complete words. Level 0 reads a
153-byte header with dtype, decoded length, final raw hash and three
length/hash pairs. Each plane uses Zstd only if smaller than packed bits.
Level 1 authenticates sign and exponent (6 bits f16, 9 bf16). Level 2 adds
4 or 3 high mantissa bits. Level 3 adds the remaining 6 or 4 bits and verifies
the raw digest and EOF. All NaN payloads, infinities, subnormals and signed
zeros survive. Statistics include sign counts and exponent and mantissa-prefix
histograms. Prefixes return `complete=false`. No incomplete values are published.
The Rust `progressive::Reader` supports `info`, successive `advance` calls
and `restore`. Failed streams cannot resume. The reader buffers the decoded
extent after the first plane. This saves prefix I/O, not peak decode memory.

### 4. Prove local bytes before requesting data

```sh
root=$(qatq checkpoint portable proof root base.pb "$base")
qatq checkpoint portable proof create base.pb "$base" 1 3 section.pf
qatq checkpoint portable proof verify section.pf "$root" 1 3 local-four-bytes.raw
```

The receiver needs an independently trusted root and the requested half-open
value range. For equality, append `--also other.pf "$other_root" 7 9` to verify
the same bytes at another offset in a compatible identity and dtype. Root and
create accept the same trailing `--base` arguments as restore. Success prints
the verified bytes' SHA-256. Equality of content does not authorize moving KV
between positions. Both locations must be meaningful to the caller.

PF01 hashes one word per leaf, splitting odd counts with the shorter half
on the left. SHA-256 domains use QATQPF01 followed by tag 0 (leaf), 1 (node)
or 2 (root). The root binds count, dtype, identity digest, layout digest and
tree hash. Metadata uses compact serde JSON in the declared struct field order.
The proof contains an 85-byte header and left-to-right disjoint subtree
digests. Verification takes the candidate and logarithmic sibling metadata.
Creation restores and hashes the full input. Up to four CPU lanes process
large subtrees. Proofs provide integrity only. Single-word sibling hashes
can be guessed by enumeration. Keep proofs and fingerprints inside the same
trust boundary as the underlying data.

### 5. Profile native codecs

```sh
qatq checkpoint portable optimise bf16 old.raw selected.nt --optimise balanced \
  --random-access-granularity 4096 --max-decode-overhead 5%
qatq checkpoint native decode selected.nt decoded.raw
```

This example can be infeasible. Each input is a single block of at most
1 MiB. The profiler tests plain, sub-block, indexed, dense indexed and
4 KiB indexed encodings, skipping duplicate fine trials on small blocks.
It warms each codec and takes five trials, reporting medians for encode, decode with built-in
validation and file SHA-256. Every trial checks type, bits and determinism.
The chosen artifact is one of the verified encodings. The native 0.7.6
reader can consume it. Use this for offline profiling. Timing varies
with hardware and load. A profile is no throughput guarantee.

| Constraint | Meaning |
| --- | --- |
| --max-encoded-bytes | Serialized native file bytes |
| --min-encode-mib-s, --min-decode-mib-s | Minimum integer MiB/s of raw data |
| --max-decode-overhead | Whole percentage above the fastest measured decoder, including otherwise ineligible codecs |
| --random-access-granularity | Require a directory and cap each decoded record in bytes |
| --max-verify-us | Time for a separate SHA-256 over encoded bytes in microseconds |
| --max-work-bytes | Serial decode buffer estimate including input, output, parsed records and two record buffers |

The memory estimate excludes Zstd state, allocator overhead, parallel workers
and the profiler's own candidate buffers. It cannot enforce a process RSS limit.
`size` minimizes bytes, `speed` minimizes decode time and `balanced` sums
size and both timings normalized by the best feasible value of each.
Constraints are hard filters on those measurements. Read the JSON candidate
table for rejected fields. If all fail, the CLI exits unsuccessfully with
diagnostics and leaves the output absent.

## Review log

Antigravity Neon High reviewed each milestone independently. Changes following
those reviews are recorded here so the checklist can be audited.

| Milestone | Disposition |
| --- | --- |
| M1 | Removed a fixed-cut fallback that impaired subsequent reuse. Added whole-base commitments, duplicate restore copies, native header checks, early count bounds and independent layout retrieval. |
| M2 | Cached the last decoded record, skipped duplicate edge encodes, increased the source budget to fit two maximum files and tested corrupt archives and orphan deltas. |
| M3 | Added header-only stream dimensions, deferred raw allocation, retried interrupted EOF checks and tested padding, extra bytes, truncation and poisoned readers. Staging names include a nonce. Hard links and the crash-durability limit are documented above. |
| M4 | Added base-aware generation, typed verification, exact witness counts and bounded candidate reads. Tested altered metadata and equal roots across encodings. Measured bounded parallel hashing separately. |
| M5 | Compared overhead with the fastest measured codec before filtering. Required a directory for random access, normalized scores after rejection, reused verified artifacts and skipped duplicate fine trials. |

The optimiser deliberately profiles even structurally ineligible formats to
establish an independent timing baseline. The CLI does no remote reads,
inventory exchange or scheduling. Requests for filesystem-independent atomic
publication and a proof-generation cache remain outside this version.

The integration review led to coalescing consecutive clipped slices before
encoding. The 5,000-part head extraction test requires a 10,000-byte result
to fit within 11,000 bytes on disk. A separate test confirms 4 KiB access
for an 8 KiB input. At that size the existing indexed encoder already uses
4 KiB records. The review's suggested extra fine trial would duplicate it.
PG01 carries no model identity. Keep its trusted header pin associated with
the appropriate external layout and identity.

## Local validation and reproduction

Run the same release builds on the same machine. Build the baseline from
the v0.7.6 tag with the same release flags in a separate checkout. The
capture directory needs doc-f16, doc-bf16, phi-f16 and phi-bf16. Each contains
cache_k_l0_s0 and cache_v_l0_s0 with the matching .f16le or .bf16le suffix.
The JSON records SHA-256 for the first 2 MiB of each input. No user data is
included in the repository.

```sh
cargo build --locked --release --bin qatq
python3 scripts/benchmark_portable.py /path/to/v076/qatq target/release/qatq /path/to/captures --repeat 7
cargo test --all-features --locked
cargo test --no-default-features --locked
cargo test --locked --release --test kv_stress -- --ignored
cargo +nightly fuzz run --features checkpoint portable_checkpoint -- -max_total_time=45 -timeout=15 -max_len=8200
```

The [A/B results](../validation/checkpoint-v0.8.0/portable.json) give minimum,
median and maximum wall times including process launch and file I/O. Each
pair alternates order. These are local artifact costs. Network, migration,
cutover and GPU inference are outside the measurement. The four inputs are
two saved Phi-4 Mini Instruct captures in two dtypes. Shift, append and
insertion are controlled edits of real captured bytes. They do not establish
generalization to another model.

Start with a 1 MiB K block. Shift by 2,048 bytes, append 64 KiB or insert
2,048 V bytes at midpoint. Repartition uses 512 KiB spans as do append
and insertion. The unrelated control replaces K with V. Count new stored
objects plus the manifest for 0.7.6 pack-delta, or the complete incremental
bundle for portable. Include one 32-byte trusted pin on each side. Assume
the corresponding baseline artifact, identity and pin are already present.
All outputs must restore byte for byte. Compare edit decode work with a
full 1 MiB materialization, since 0.7.6 has no equivalent general edit
command. An intact record still requires a file read and pin verification.

For a large-input check, run
`python3 scripts/benchmark_portable_proof.py SERIAL CANDIDATE` using a
release build with `tree` calling `serial` directly as SERIAL. Across five
alternating trials on a 64 MiB zero BF16 bundle, median one-word proof
generation fell from 3.1392 to 1.0298 seconds. Every 885-byte witness and
root matched. See the [large-proof results](../validation/checkpoint-v0.8.0/large-proof.json).
There was no 0.7.6 proof implementation to compare against.

### Measured trade-offs on Apple silicon

All seven runs per case restored the requested bytes exactly. In the shift
case, each pair below gives v0.7.6 followed by v0.8.0. Times are medians.

| Capture | New bytes | Pack ms | Restore ms | Decoded for one-value edit |
| --- | ---: | ---: | ---: | ---: |
| doc f16 | 790,023 → 20,608 | 6.42 → 4.63 | 5.53 → 5.36 | 13,386 B |
| doc bf16 | 601,867 → 14,339 | 6.59 → 4.48 | 5.45 → 5.15 | 28,202 B |
| phi f16 | 518,146 → 36,659 | 6.40 → 4.64 | 5.50 → 5.05 | 27,526 B |
| phi bf16 | 388,619 → 16,008 | 6.78 → 4.40 | 5.42 → 5.08 | 9,392 B |

- New bytes fell 92.9–97.6% for shifts, 86.1–92.2% for appends,
  95.4–97.6% for inserts and 99.88–99.94% for repartitioning.
  Unchanged data cost an extra 15 bytes over the existing manifest.
- Cold portable storage cost 14.7–84.8% more. The unrelated V control
  cost 65.6–90.1% more. Prefer the original pack path for cold or unrelated
  data. Small restore timing differences can be noise. Some append and
  unrelated cases restored more slowly.
- Replacing word 250,000 with negative zero decoded 97.3–99.1% fewer
  bytes than full materialization. Median edit time was 4.17–4.40 ms with
  a prepacked patch. Those decode savings do not imply equal time savings.
- First-plane inspection read 111,759–274,371 bytes including the pin.
  A 4 KiB candidate at values [17, 2065) needed 725 bytes of proof and
  root. Creation took 52.3–52.9 ms and verification 3.41–3.49 ms.
- The size goal selected files of 795,279, 668,241, 676,535 and 397,517
  bytes respectively including the pin. The old CLI decoded every chosen
  file exactly. Profiling took 221–449 ms versus about 5–6 ms to run the
  indexed encoder alone. Use it off the latency-critical path. A 4 KiB
  access cap increased file sizes in all four cases.

### Local checks on 2026-12-13

- Rust 1.96 all-target, all-feature check and stable format, Clippy, rustdoc
  with warnings denied for documentation, fuzz-target build and crate package
  verification passed. Clippy still reports existing warnings elsewhere.
- 234 all-feature tests, 150 without defaults and 40 focused release-mode
  tests passed. The separately invoked stress matrix passed 4,096 cases.
  Public fixture, geometry, production and competitive gates passed.
- The last sanitizer fuzz smoke run completed 324,829 executions in 46 seconds
  without a crash. The scheduled workflow includes the new target.
- Both dtypes passed all 65,536 bit patterns in progressive mode. Corrupt,
  incomplete, oversized and incompatible inputs and occupied destinations
  were exercised. A separate 64 MiB zero-file restore passed for PB01 and PG01.
- Run `python3 scripts/verify_portable_roots.py target/release/qatq` for
  independent Python verification of 12 Merkle roots.
- The v0.7.6 reader verified and restored compacted archives with the delta
  parent retained and removed. Existing plain, sub-block, indexed and dense
  native encoders produced identical bytes across versions on both doc inputs.

These checks were local on macOS arm64. Other platforms and hosted CI have
not been exercised for this branch.
