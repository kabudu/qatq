#!/usr/bin/env python3
"""Index pinned llama.cpp sequence states without decoding their tensor values."""

import argparse
import json
import os
import struct

PIN = "llama.cpp@7992aa7c8e21ea2eb7a5e4802da56eec7b376036:seq-v2"
POSITIONS = "contiguous-zero-based-single-stream-post-rope"
DTYPES = {0: ("f32", 4), 1: ("f16", 2), 30: ("bf16", 2)}
MAX_BLOCK = 1024 * 1024
MAX_SPANS = 65_536


def index(state, model_sha256, block_tokens):
    spans = []
    size = os.fstat(state.fileno()).st_size

    def fields(fmt):
        fmt = struct.Struct("<" + fmt)
        data = state.read(fmt.size)
        if len(data) != fmt.size:
            raise ValueError("truncated sequence state fields")
        return fmt.unpack(data)

    def span(name, first_token, count, length, dtype):
        if length < 1 or length > MAX_BLOCK or len(spans) >= MAX_SPANS:
            raise ValueError("checkpoint block exceeds limits")
        spans.append(dict(name=name, first_token=first_token, token_count=count,
                          len=length, dtype=dtype))

    def skip(length):
        if not 0 <= length <= size - state.tell():
            raise ValueError("truncated sequence state")
        state.seek(length, os.SEEK_CUR)

    magic, version, tokens = fields("III")
    if (magic, version) != (0x67677371, 2) or not 1 <= tokens <= 131072:
        raise ValueError("unsupported llama.cpp sequence state")
    skip(4 * tokens)
    streams, cells = fields("II")
    if streams != 1 or cells != tokens:
        raise ValueError("expected one stream with one cell per saved token")
    for expected in range(cells):
        pos, sequence_count, seq_id = fields("iIi")
        if (pos, sequence_count, seq_id) != (expected, 1, 0):
            raise ValueError("expected contiguous zero-based positions in sequence zero")
    transposed, layers = fields("II")
    if transposed != 0 or not 1 <= layers <= 256:
        raise ValueError("expected ordinary non-transposed KV tensors")

    span("state-header", 0, 1, state.tell(), "bytes")
    type_by_kind = {}
    for kind in ("k", "v"):
        for layer in range(layers):
            code, row_bytes = fields("iQ")
            if code not in DTYPES:
                raise ValueError(f"unsupported KV tensor dtype {code}")
            dtype, width = DTYPES[code]
            if type_by_kind.setdefault(kind, dtype) != dtype:
                raise ValueError(f"mixed dtypes within {kind.upper()} tensors")
            if row_bytes < width or row_bytes % width or row_bytes > MAX_BLOCK:
                raise ValueError("invalid KV tensor row width")
            name = f"{kind}.layer.{layer}"
            span(f"{name}.header", 0, 1, 12, "bytes")
            step = min(block_tokens, MAX_BLOCK // row_bytes)
            for first in range(0, cells, step):
                count = min(cells - first, step)
                length = count * row_bytes
                skip(length)
                span(name, first, count, length, dtype)
    if state.tell() != size:
        raise ValueError("unexpected data after KV tensors")

    return dict(version=1, identity=dict(model_sha256=model_sha256, runtime=PIN,
                                         position_semantics=POSITIONS,
                                         kv_layout=f"k={type_by_kind['k']};v={type_by_kind['v']};row-major"),
                spans=spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state")
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--block-tokens", default=32, type=int)
    parser.add_argument("--identity-only", action="store_true")
    args = parser.parse_args()
    if len(args.model_sha256) != 64 or set(args.model_sha256) - set("0123456789abcdef"):
        parser.error("expected a lowercase model SHA-256")
    if not 1 <= args.block_tokens <= 4096:
        parser.error("block token count must be between 1 and 4096")
    try:
        with open(args.state, "rb") as state:
            result = index(state, args.model_sha256, args.block_tokens)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"checkpoint layout: {exc}\n")
    print(json.dumps(result["identity"] if args.identity_only else result))


if __name__ == "__main__":
    main()
