# Work with a large KV checkpoint

The v0.10.0 development CLI adds `qatq paged` for local, immutable model state. This opt-in PX01 format stores each encoded tile once. A full restore walks the tiles in order. A token request jumps directly to the pages covering its rows. You can edit one region without expanding a whole stream.

## Choose a workflow

| What are you trying to do? | Start here |
|---|---|
| Save an exported conversation before shutting down | [Save and restore with a portable layout](START_HERE.md#your-first-checkpoint). A compatible runtime must import the bytes and restore positions. |
| Decide whether repeated prompt reuse pays | [Measure a workload](WORKLOAD_PLANNING.md). Compare prefill time with restore plus runtime import. Divide one-time packing cost by the time saved per reuse. If savings are zero or negative, keep prefilling. |
| Trade storage for restore speed | [Compare profiles](START_HERE.md#choosing-a-strategy) on your own data. |
| Store related versions | [Use an indexed archive](CHECKPOINT_ARCHIVES.md) or [a small collection](CHECKPOINT_V0_9.md#when-to-use-a-collection). |
| Transfer less after a change | [Plan a delta](CHECKPOINT_V0_6.md) or [resume a transfer](../adapters/llama-cpp/README.md#interrupt-and-resume-a-transfer). |
| Recover damaged checkpoint ranges | [Check recovery coverage and parity](CHECKPOINT_V0_7.md#recovery-reports-and-spread-parity). PX01 detects damage and has no built-in parity. |
| See if two encodings represent the same content | [Use LP01 equivalence and trusted receipts](WORKLOAD_PLANNING.md#compare-prior-verification-receipts). |
| Read, compare or edit a large file within bounded RAM | Follow the PX01 recipes below. |
| Integrate with an inference engine | [Capture with llama.cpp](LLAMA_CPP_KV_CAPTURE.md) or use the Rust example below. |

## Run the demo

From this checkout run `cargo build --release --locked --bin qatq` then `python3 examples/paged.py target/release/qatq`. This [self-contained demo](../examples/paged.py) checks a 64-byte prefix, two exact restores and one changed tile. The input is a repeating pattern to make the example reproducible. Its compression ratio is unrepresentative.

For a hands-on walkthrough, put that binary on PATH. Use a fresh private directory on a local filesystem supporting hard links, a POSIX shell and Python 3. Commands refuse to overwrite a path. Run the sections in order.

### Save a session before restarting

The sample has one layer and one head. Each stream has 65,536 tokens of four F16 words. First come the K rows, then the V rows. Production files use the actual weight identity, layer order, head order, head width and little-endian F16 or Bf16 words. Give every stream the same number of rows. A model identifier alone cannot validate runtime positions, attention masks or context.

```sh
set -eu
umask 077
python3 - <<'PY'
import json
from pathlib import Path
Path('kv.raw').write_bytes(bytes(range(256))*4096)
Path('geometry.json').write_text(json.dumps(dict(identity='0'*64, dtype='F16',layers=[0],heads=[0],width=4)))
PY
get_pin() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pin"])' "$1"; }
qatq paged pack kv.raw session.px geometry.json 8 4 >session.json
pin=$(get_pin session.json)
qatq paged verify session.px "$pin" 4
qatq paged restore session.px "$pin" recovered.raw 4
cmp kv.raw recovered.raw
```

The first number after geometry isolates an eight-token prefix per stream. Use zero to fill tiles from the start. For streams up to 256 tokens the writer targets 128 rows after the prefix. Longer streams take the larger of 128 rows and the number of whole rows in 64 KiB. If the remaining rows already need two tiles, the writer can grow the first to at most 64 KiB to leave about 4 KiB of whole rows in the last tile. This makes short tail reads cheaper without adding an index entry. Every tile is capped at 256 KiB. The last tile can be shorter. The last number sets the worker count from 1 to 8. Start with one for small inputs. Compare four on larger files. A successful `cmp` prints nothing. Protect each pin in separate trusted storage. Never accept a pin from the same untrusted sender as the data.

### Choose cuts from a workload

Suppose a debugger reads the first eight tokens four times, a middle window twice and the final 32 tokens three times per full restore. An offline plan can isolate those regions. Use the same raw file and geometry as above.

```sh
cat >workload.json <<'JSON'
{"full_weight":1,"requests":[
  {"start":0,"end":8,"weight":4},
  {"start":37,"end":50,"weight":2},
  {"start":65504,"end":65536,"weight":3}
]}
JSON
qatq paged plan kv.raw planned.px geometry.json workload.json 8 4 >plan.json
planned=$(get_pin plan.json)
qatq paged restore planned.px "$planned" planned.raw 4
cmp kv.raw planned.raw
python3 -c 'import json; r=json.load(open("plan.json")); assert r["file_bytes"] <= r["budget_bytes"] <= r["baseline_bytes"]'
```

The arguments after the workload are the reference pack prefix and worker count. Without a byte limit the file cannot exceed the measured size of ordinary `pack` with that prefix. Append a positive integer to **replace** that limit with an explicit maximum in bytes. A larger limit lets the planner spend more space on extra cuts. No fitting candidate means an error with no publication. The selected grid can change the prefix cut. The result remains a regular PX01 file with its own pin. Repack onto matching grids before using metadata-only diff.

Use a JSON profile of at most 64 KiB with up to 32 requests. Each half-open request has a positive integer weight and an optional zero-based `stream`. Omit it for all streams. Counts fit unsigned 32-bit integers. Set `full_weight` to zero for windows only. At least one weight must be positive. The Rust API is `Paged::plan` with `Workload` and `WindowRequest` in the paged module.

Use planning when the checkpoint will be reused. It measures the reference pack and up to 11 alternatives, then replays the winner. Each is a full input pass. Alternative passes share a 4 GiB read allowance with a minimum of one pass for larger inputs. Keep the input immutable. Ordinary pack remains the faster starting point for one-off writes. The shared cuts apply across streams. The score estimates bytes read, hashed and decompressed with a fixed per-tile allowance. Lower scores do not guarantee lower latency. Compare real traffic, including requests outside your profile. The receipt includes selected boundaries in `cuts`, a row upper bound in `max_rows`, and decimal work estimates in `baseline_cost` and `selected_cost`. See [measurements and limitations](../validation/checkpoint-v0.10.0/PLANNER.md).

### Inspect a few tokens

A debugger needs the first eight K rows and the last two V rows. Stream numbers start at zero in K,V order for each layer. The end token is exclusive. Gather writes one raw result in request order. Slice instead creates a reusable checkpoint over the same token interval in every stream.

```sh
qatq paged gather session.px "$pin" selected.raw 0:0:8 1:65534:65536
python3 -c 'from pathlib import Path; b=Path("kv.raw").read_bytes(); assert Path("selected.raw").read_bytes()==b[:64]+b[-16:]'
qatq paged slice session.px "$pin" first.px 0 8 >first.json
qatq paged verify first.px "$(get_pin first.json)" 1
```

Expect 80 raw bytes and a checkpoint with eight tokens per stream. An unrelated damaged tile can go undetected by a narrow read. Verify the whole file before relying on all of it.

### Correct a range and check what changed

Use a compatible donor to replace the first row in both streams. Here the donor changes one byte of K only. Patch keeps the destination cuts. Splice also supports changing the length. It requires a nonempty donor range, so pure deletion is unsupported. The example inserts the eight rows from the slice at position eight. This demonstrates byte operations only. Reusing token positions or changing context can invalidate a live model's attention state.

```sh
python3 -c 'from pathlib import Path; x=bytearray(Path("kv.raw").read_bytes()); x[0]^=1; Path("correction.raw").write_bytes(x)'
qatq paged pack correction.raw donor.px geometry.json 0 1 >donor.json
qatq paged patch session.px "$pin" fixed.px 0 1 donor.px "$(get_pin donor.json)" >fixed.json
fixed=$(get_pin fixed.json)
qatq paged diff session.px "$pin" fixed.px "$fixed"
qatq paged restore fixed.px "$fixed" fixed.raw 2
cmp correction.raw fixed.raw
qatq paged splice session.px "$pin" longer.px 8 8 first.px "$(get_pin first.json)" 0 8 >longer.json
qatq paged verify longer.px "$(get_pin longer.json)" 2
```

Expect one changed tile and 65,544 tokens after insertion. Diff compares decoded hashes committed by matching geometry, token counts and tile boundaries. It reports the first affected stream and half-open range plus the total bytes in changed tiles. It never checks payloads. Compare fresh restores if the grids differ.

### Compact after many edits

Unaligned edits can create small tiles. Repack with a new prefix length to rebuild the grid. Check the output size and verify the bytes before retiring a source.

```sh
qatq paged repack session.px "$pin" compact.px 0 >compact.json
qatq paged restore compact.px "$(get_pin compact.json)" compact.raw 2
cmp kv.raw compact.raw
```

Edits use one worker. Complete selected tiles keep their compressed representation. By default the editor verifies encoded and decoded bytes of each reused tile. Append `--reuse-verified` only if **all** inputs were already verified and stayed immutable. This checks encoded commitments and frame structure but trusts the prior decoded hashes. Check `copied_without_decode` in the receipt. For splice, supply both `--reuse-verified --reuse-verified-donor` in that order. Patch always decodes donor rows. Removed tiles are outside the scope of an edit.

### Call from Rust

From the repository root run `cargo run --release --example paged_window -- /path/to/session.px "$pin"`. The [example](../examples/paged_window.rs) reads the first K stream with a 16 MiB result limit and reports 64 bytes on this sample. Use `Paged::gather` for larger output. The caller must enforce trusted model geometry and positions before passing verified bytes to a runtime.

## Limits and failure behavior

- PX01 is a development format. Existing QATQ formats and defaults are unchanged. Older readers cannot open PX01. Input and output contain sensitive data. Use a private, trusted directory, immutable regular files and new destinations. There is no encryption, signature, tenant isolation or snapshot lock. Concurrent same-length writes to raw input cannot be detected reliably.
- The raw limit is 128 GiB, with up to 4,194,304 tiles, 32 per page, a 256 KiB maximum row and tile size and 16 KiB geometry JSON. The prefix must fit one tile and the stream. Fragmentation and stride can reduce the effective capacity. A gather accepts up to 256 ranges and 128 GiB of output. Reserve disk space for both source and output.
- Pages are addressed through an authenticated footer of at most 8 MiB. The reader validates the pin before parsing geometry, the table before using any offset, then both hashes on decode. Raw, joint byte-plane Zstd and literal low bytes plus a Zstd high plane are reversible for every 16-bit pattern.
- On little-endian Linux ARM64 with SHA2 hardware, single-worker restore and verify can check two adjacent encoded tiles together. Both payloads must be at least 1 KiB. Each digest and frame is still checked separately. Short tiles, unpaired records and other platforms keep the ordinary verifier. Use the same CLI and pins. See the [Graviton validation](../validation/checkpoint-v0.10.0/PAIRED.md).
- Full reads recycle private worker buffers after ordered consumption. A handle can retain sixteen authenticated page tables, encoded input, a byte plane and decoded scratch. Repeated exact compressed windows up to 16 KiB can also retain up to 1 MiB of decoded data across at most 256 entries. The first read records a digest. A second read while that digest is still tracked can admit the tile. The third and subsequent reads can reuse decoded data, giving recently used entries a second chance before eviction. Every hit reads and validates the encoded payload and frame again and checks the decoded digest. This optimization does not apply to full restores, partial tiles or gather. Drop the handle to release this storage. Each request still verifies selected payloads. Treat this memory as sensitive. There is no secure erasure guarantee.
- Writers stage a private sibling file and publish without overwriting on success. A normal error removes the staged file. Pack, gather and edit sync the staged file. Full restore matches LP01 and uses a buffered flush. Atomic publication does not guarantee durability after power loss. A killed process may leave a private temporary file.
- [Benchmark method, limitations and review log](../validation/checkpoint-v0.10.0/README.md)
