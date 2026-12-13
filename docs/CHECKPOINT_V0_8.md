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

## Hardening follow-up

- [x] Repeat append with identical aligned and split layouts, measure cold plus warm costs, p95 and another model family.
- [x] Choose the smaller incremental representation from one v1 base, preserving the existing cold path. Check a fresh receiver and failure atomicity.
- [x] Protect proof neighbors, bound memory and validate malformed-input handling.
- [x] Extend parser, edit, selector and archive fuzzing. Run sanitizers and both feature configurations.
- [x] Obtain independent Neon follow-up, run local cross-platform checks and record outstanding release gates.

## Matched comparison

[Raw results](../validation/checkpoint-v0.8.0/selection.json) record 20
alternating trials per case on macOS ARM64, with CLI launch and file I/O.
The comparison uses v0.7.6 pack or pack-delta and the new select command.
The explicit PB01 column in the JSON is a separate size control. Both sides
receive identical layouts and data. The harness deletes the sender store
before restoring from a separate receiver and checks every output byte.
Each size includes one binary pin and all newly required files. The six
inputs are two Phi-4 Mini Instruct captures and held-out TinyLlama 1.1B Chat,
each in f16 and bf16. TinyLlama uses the captured K or V layer streams
concatenated in manifest order, with 512-byte rows. Workloads are controlled
byte edits, not live migrations.

| Case | Reduction in incremental bytes vs 0.7.6 |
| --- | ---: |
| Cold, aligned append, single-byte edit, unrelated V | 0% |
| Unchanged | 1.57% |
| Append with split base spans | 86.1–96.8% |
| Shift by one row | 92.9–97.6% |
| Insert one row | 95.4–97.6% |
| Repartition identical data | 99.89–99.94% |

An aligned append preserves the original first span and adds a new span of
32 rows. The split case divides the original first span in half before adding
the same 32 rows. Explicit PB01 cost 23.2–95.3% more on the aligned case.
Selection kept the standard representation. Across the six shifted cases,
counting **both** the initial checkpoint and one shift reduced total bytes
by 46.4–48.8%. A cold receiver with no base gets no such discount.

| Shift case | New bytes, old → selected | Median pack ms | Median restore ms | p95 restore ms |
| --- | ---: | ---: | ---: | ---: |
| doc f16 | 790,025 → 20,589 | 6.24 → 9.34 | 5.31 → 6.20 | 5.95 → 6.78 |
| doc bf16 | 601,869 → 14,320 | 6.63 → 9.68 | 5.53 → 6.26 | 6.12 → 6.99 |
| phi f16 | 518,148 → 36,640 | 6.31 → 9.36 | 5.27 → 6.15 | 5.57 → 6.65 |
| phi bf16 | 388,621 → 15,989 | 6.83 → 10.14 | 5.70 → 6.75 | 6.47 → 7.28 |
| tiny f16 | 685,559 → 20,309 | 5.62 → 8.32 | 5.10 → 5.95 | 5.50 → 6.89 |
| tiny bf16 | 548,376 → 20,975 | 6.21 → 8.72 | 5.21 → 5.96 | 5.92 → 6.80 |

Selection favors bytes. Shifted writes added 2.51–3.31 ms and restores
added 0.73–1.05 ms at the median. Use the existing pack path if local
latency dominates. The p95 is a nearest-rank observation from only 20 trials.
A runtime throughput claim would require separate end-to-end testing.

```sh
python3 scripts/benchmark_checkpoint_selection.py /path/to/v076/qatq target/release/qatq PHI_ROOT TINY_ROOT --trials 20
```

PHI_ROOT contains doc-f16, doc-bf16, phi-f16 and phi-bf16. TINY_ROOT
contains f16 and bf16. Each directory includes a capture manifest.json
with tensor paths, row sizes and dtypes. Input hashes identify the captures.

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
| Cold writes or uncertain overlap | portable select | Manifest or PS01, identity, object store and declared base |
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

### 1a. Select an encoding from a shared v1 base

Use this path to avoid the cold and aligned-append size penalties of explicit
PB01. The following produces a reusable v1 base and chooses a representation
for a second checkpoint. Supply the same v1 manifest and store at restore.
The output artifact must be outside the object store.

```sh
qatq checkpoint portable select layout.json old.raw objects base.json > base-report.json
base=$(python3 -c 'import json;print(json.load(open("base-report.json"))["sha256"])')
qatq checkpoint portable select next.json next.raw objects next.selected --base base.json "$base" > next-report.json
pin=$(python3 -c 'import json;print(json.load(open("next-report.json"))["sha256"])')
qatq checkpoint portable resolve next.selected "$pin" identity.json objects resolved.raw --base base.json "$base"
cmp next.raw resolved.raw
```

Use private, trusted directories. Keep the SHA-256 in trusted metadata.
`select` reports the format, SHA-256 and incremental bytes, excluding
the pin. The manifest cost includes the manifest and each unique required
object outside the declared base. Extra sender-side objects give no credit.
The report assumes a receiver already has the same v1 base and its objects.
Ties favor the conventional representation. Only the winning objects are
written. A failed publish can leave complete content-addressed objects for
reuse, with no partial output manifest. Existing conflicting files fail closed.

- Cold writes emit a v1 manifest. Prefix-aligned appends reuse existing
  objects directly. Unchanged data also gets a whole-base comparison.
  The optional portable cost is null when
  that comparison is skipped. This protects the baseline without promising
  the global minimum of every possible encoding.
- Otherwise the encoder compares the serialized conventional representation
  with content-defined references against the verified v1 bytes. It can use
  PS01 if the conventional manifest exceeds its 16 MiB limit. The selected
  file embeds a canonical version of the layout. Values and declared position
  semantics are preserved. JSON whitespace is immaterial.
- `format=manifest` uses the existing v1/v2 wire format. `format=portable`
  uses QATQPS01. Use `resolve` for both. PS01 requires a v1 manifest base
  and uses a separate magic from PB01. PS01 cannot be fed to PB01 editing
  or proof commands. Materialize and pack a standalone PB01 for those.
- The same 64 MiB, single-dtype bounds apply to both snapshots. The selector
  may buffer both raw snapshots, both representations and directories.
  Budget several hundred MiB near the limit. Measure local cost before
  putting selection on a latency-sensitive path.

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
qatq checkpoint portable proof keygen producer.key
root=$(qatq checkpoint portable proof root base.pb "$base" producer.key)
qatq checkpoint portable proof create base.pb "$base" 1 3 section.pf producer.key
qatq checkpoint portable proof verify section.pf "$root" 1 3 local-four-bytes.raw
```

The receiver needs an independently trusted root and the requested half-open
value range. For equality, append `--also other.pf "$other_root" 7 9` to verify
the same bytes at another offset in a compatible identity and dtype. Root and
create accept the same trailing `--base` arguments as restore. Success prints
the verified bytes' SHA-256. Equality of content does not authorize moving KV
between positions. Both locations must be meaningful to the caller.

**Proof privacy and compatibility.** Regenerate all pre-release PF01 roots
and proofs. PF02 rejects PF01. Only the producer needs the secret. On Unix
`keygen` creates a new private file from 32 random bytes. On other platforms
provision 32 cryptographically random bytes with a private ACL externally.
Keep the file private and use the same key for root and proof creation.
Do not send the key to the verifier. Rotation requires new roots and proofs.

PF02 derives a tree seed with [HMAC](https://www.rfc-editor.org/rfc/rfc2104.html)-SHA-256 keyed by the producer secret over
the 77-byte metadata followed by the full raw stream. Metadata includes magic,
word count, dtype, identity digest and layout digest. Text is length-prefixed
UTF-8. Integer fields use little-endian order. The independent implementation
in scripts/verify_portable_roots.py specifies the field order and widths.
Tree nodes divide the word count in half, shorter half on the left. SHA-256
uses the QATQPF02 prefix followed by tag 0 for a seeded leaf, 1 for a pair
of digests, 2 for the metadata and tree root, and 3 or 4 for child seeds.

A proof contains an 85-byte header and a bounded logarithmic sequence of
32-byte entries. A maximal requested subtree supplies its opening seed.
A disjoint subtree supplies only its digest. This removes the PF01 direct
lookup of hashes of individual neighboring words. An opening lets its holder
test guesses **within the requested range**. Treat proofs as sensitive.
There is no encryption, access control or claim of zero knowledge here.

Generation reads and hashes the entire source. Verification hashes the
candidate and up to 4 KiB of proof metadata. Large subtrees use up to four
CPU lanes. Bound concurrent calls and choose the requested range independently
of the peer. The CLI prints the candidate SHA-256 on success.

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
| --max-peak-rss-bytes | Reject profiling above an observed process high-water mark on macOS and Linux |
| --max-work-bytes | Serial decode buffer estimate including input, output, parsed records and two record buffers |

The memory estimate excludes Zstd state, allocator overhead, parallel workers
and the profiler's own candidate buffers. The separate peak RSS check samples process lifetime high-water memory
before profiling, after each candidate and before CLI publication. The report
includes peak_rss_bytes when available. A requested unavailable measurement
fails closed. This rejects results after a peak and cannot stop an allocation
before it happens. Use OS process limits for hard isolation.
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

When random access is required, the optimiser skips the plain format unless
needed for the decode overhead baseline. The CLI does no remote reads,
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
cargo +nightly fuzz run --features checkpoint portable_checkpoint -- -max_total_time=240 -timeout=30 -max_len=1048577
cargo +nightly fuzz run --features checkpoint checkpoint_files -- -max_total_time=150 -timeout=30 -max_len=1048577
```

The original [A/B results](../validation/checkpoint-v0.8.0/portable.json) give minimum,
median and maximum wall times including process launch and file I/O. Each
pair alternates order. These are local artifact costs. Network, migration,
cutover and GPU inference are outside the measurement. The four original inputs are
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

For a large-input check of the historical PF01 design, the original experiment ran
`python3 scripts/benchmark_portable_proof.py SERIAL CANDIDATE` using a
release build with `tree` calling `serial` directly as SERIAL. Across five
alternating trials on a 64 MiB zero BF16 bundle, median one-word proof
generation fell from 3.1392 to 1.0298 seconds. Every 885-byte witness and
root matched. See the [large-proof results](../validation/checkpoint-v0.8.0/large-proof.json).
There was no 0.7.6 proof implementation to compare against. These timings do not apply to PF02.

### Historical PB01 comparison before hardening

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

### Initial local checks before hardening

- Rust 1.96 all-target, all-feature check and stable format, Clippy, rustdoc
  with warnings denied for documentation, fuzz-target build and crate package
  verification passed. Clippy still reports existing warnings elsewhere.
- 234 all-feature tests, 150 without defaults and 40 focused release-mode
  tests passed. The separately invoked stress matrix passed 4,096 cases.
  Public fixture, geometry, production and competitive gates passed.
- The initial sanitizer fuzz smoke run completed 324,829 executions in 46 seconds
  without a crash. The scheduled workflow includes the new target.
- Both dtypes passed all 65,536 bit patterns in progressive mode. Corrupt,
  incomplete, oversized and incompatible inputs and occupied destinations
  were exercised. A separate 64 MiB zero-file restore passed for PB01 and PG01.
- Run `python3 scripts/verify_portable_roots.py target/release/qatq` for
  independent Python verification of 12 Merkle roots.
- The v0.7.6 reader verified and restored compacted archives with the delta
  parent retained and removed. Existing plain, sub-block, indexed and dense
  native encoders produced identical bytes across versions on both doc inputs.

This initial pass ran on macOS arm64. See below for the subsequent platform checks.

## Hardening validation

Local runs covered macOS ARM64 and an ephemeral Debian Linux ARM64
container with a 3 GiB memory limit. Each passed 240 all-feature and 150
no-default-feature tests. macOS also passed 46 focused release-mode tests,
serial versus parallel proof parity for an odd number of words over 4 MiB,
the 4,096-case stress matrix, the 1.96 MSRV check, public fixture validation,
both benchmark gates and the independent Unicode PF02 verifier. Clippy
reported existing warnings outside the new portable code. Both lockfiles
passed cargo audit against RustSec revision 9af89d8d.

Local AddressSanitizer runs completed without a detected crash.

| Target | Executions | Seconds | Coverage focus |
| --- | ---: | ---: | --- |
| portable_checkpoint | 10,405 | 241 | Raw parsers, mutated pins, 1 MiB seeds, progressive planes, rotated edits, proofs and optimiser |
| checkpoint_files | 199,903 | 151 | Archive compaction, select, resolve and edit recipes in a private scratch directory |
| checkpoint_files with warm bases | 44,871 | 61 | Seeded file cases, v1 reuse and verified restore |

The large-input run used seeds of 16 KiB, 64 KiB and 1 MiB plus a flag
byte. Raw inputs in the file harness are bounded separately at 64 KiB.
The portable and initial file corpora were replayed after review changes.
These are bounded campaigns, not exhaustive security verification.

Neon reviewed selection, proof blinding and the integrated changes.
Selection rejects aliased output locations and dangling destination links,
preserves conflicting objects and distinguishes manifest-backed PS01 from
bundle-backed PB01. PF02 uses fixed binary metadata and the Python reference
checks multilingual runtime strings. A local 64 MiB zero-input smoke check
produced a 917-byte PF02 proof for one value and verified it successfully.
The original PF01 and standalone PB01 measurements below the reproduction
instructions remain historical evidence only.

[Hosted PR tests](https://github.com/kabudu/qatq/actions/runs/49152892140)
passed on Ubuntu, Windows and macOS, including the independent PF02
verifier. Linux ARM64 and the independent SageMath comparison also passed.
[Line coverage](https://github.com/kabudu/qatq/actions/runs/49152892163)
was 87.09% across the workspace. No resource scheduler, network transfer
or migration code was introduced.
