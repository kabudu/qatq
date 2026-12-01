# llama.cpp Adapter

This directory covers two llama.cpp integrations. The patched exporter captures
raw internal K/V tensors for measurement. The sequence checkpoint adapter
indexes and replays a compatible native sequence state.

Expected exporter behavior:

- run llama.cpp with deterministic model, prompt, seed, and KV dtype settings;
- export `cache_k_l*` and `cache_v_l*` tensors as raw little-endian `.f16le`,
  `.bf16le`, or `.f32le` files;
- write a manifest with tensor names, shapes, dtypes, llama.cpp commit, model
  hash, prompt hash, and capture point;
- invoke QATQ exact with `--dtype` matching the exported tensor dtype.

Example QATQ calls:

```sh
cargo run -- encode --mode qatq-exact --dtype f16 cache_k_l0.f16le cache_k_l0.qatq
cargo run -- encode-chunked --max-values-per-chunk 65536 --dtype bf16 cache_v_all.bf16le cache_v_all.qatc
```

The full capture plan is in
[`docs/LLAMA_CPP_KV_CAPTURE.md`](../../docs/LLAMA_CPP_KV_CAPTURE.md).

## Owned llama.cpp Patch

QATQ carries the exporter hook as a source patch in this directory:

- `qatq-kv-export-7992aa7c8.patch`

It targets llama.cpp commit `7992aa7c8`, the commit reported by the local
Homebrew `llama-cli` build `8640`. Apply it to a llama.cpp source checkout and
build the patched `llama-simple` runner. The patch adds:

- `llama_qatq_export_kv_cache(ctx, export_dir, seq_id)`;
- `llama-simple --qatq-kv-export-dir <dir>`;
- `llama-simple --cache-type-k <f16|bf16|f32>`;
- `llama-simple --cache-type-v <f16|bf16|f32>`.

Then run `qatq-kv-bench` or `scripts/llama_cpp_kv_matrix.py` over the export
directory.

The patch is deliberately a runtime adapter hook, not part of QATQ's codec
core. If upstream llama.cpp internals move, refresh the patch here and keep the
QATQ benchmark contract unchanged: raw `.f16le`, `.bf16le`, or `.f32le` files
plus a manifest.

## Sequence checkpoint and deterministic replay

The checkpoint adapter also works with the pinned llama.cpp native sequence
state. It indexes the state file and derives tensor blocks without loading the
model in QATQ. Use the same model bytes and pinned CPU replay configuration on
both processes. The adapter accepts a single ordinary attention stream,
contiguous positions in sequence zero, and row-major K and V. It rejects
transposed values, extra memory-state bytes, and unsupported data types.

Build the upstream `llama` library at commit
`7992aa7c8e21ea2eb7a5e4802da56eec7b376036`. The export patch above is optional
for this sequence-state workflow. From the QATQ checkout, with
`LLAMA_SRC` and `LLAMA_BUILD` set to the pinned source and its CMake build:

```sh
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$LLAMA_BUILD" --target llama
c++ -O2 -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  adapters/llama-cpp/checkpoint_replay.cpp -L"$LLAMA_BUILD/bin" \
  -Wl,-rpath,"$LLAMA_BUILD/bin" -lllama -o checkpoint-replay
```

Save the prompt prefix in one process and record its uninterrupted continuation.
Restore the checkpoint with QATQ, then start a second process with the same
prompt and compare its continuation. Use only a locally generated or
authenticated-and-verified sequence file as native replay input.

```sh
umask 077
./checkpoint-replay save "$MODEL" bf16 prompt.txt source.state > original.tokens
MODEL_SHA=$(shasum -a 256 "$MODEL" | cut -d ' ' -f 1)
python3 adapters/llama-cpp/checkpoint_layout.py source.state \
  --model-sha256 "$MODEL_SHA" > layout.json
jq .identity layout.json > identity.json
DIGEST=$(qatq checkpoint pack layout.json source.state sender-store manifest.json)
qatq checkpoint recover manifest.json "$DIGEST" identity.json \
  sender-store receiver-store restored.state
cmp source.state restored.state
./checkpoint-replay load "$MODEL" bf16 prompt.txt restored.state > restored.tokens
cmp original.tokens restored.tokens
```

On independent machines, provision the receiver's identity and target manifest
digest through your trusted control plane. A previously verified compatible
snapshot can supply the destination identity and any warm blocks.

To exercise physical placement on the supported unified-cache backend, use
`load-offset` in place of `load` and supply a final re-export path. The runner
occupies the first slot with another sequence before restoring the target.
Compare the re-exported bytes and token IDs with the original.
