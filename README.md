<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/quadrants/qatq-quadrants-lockup-dark.svg">
    <img src="assets/brand/quadrants/qatq-quadrants-lockup-light.svg" alt="QATQ" width="360">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/kabudu/qatq/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/kabudu/qatq/actions/workflows/ci.yml/badge.svg?branch=master"></a>
  <a href="https://github.com/kabudu/qatq/actions/workflows/coverage-supply-chain.yml"><img alt="Coverage and supply-chain" src="https://github.com/kabudu/qatq/actions/workflows/coverage-supply-chain.yml/badge.svg?branch=master"></a>
  <a href="https://github.com/kabudu/qatq/actions/workflows/release.yml"><img alt="Release" src="https://github.com/kabudu/qatq/actions/workflows/release.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-c78a55?style=flat-square"></a>
  <img alt="Rust edition 2024" src="https://img.shields.io/badge/rust%20edition-2024-547182?style=flat-square">
  <img alt="MSRV 1.96" src="https://img.shields.io/badge/MSRV-1.96-8a8f90?style=flat-square">
  <img alt="QATQ release 0.9.2" src="https://img.shields.io/badge/release-0.9.2-2a4e66?style=flat-square">
</p>

# QATQ

**Exact, portable compression for LLM memory in motion, with a proof-carrying
capacity analysis tool.**

QATQ is a Rust toolkit for exported LLM KV caches and other typed tensor streams.
Its main codec restores input bytes bit-for-bit, while its optional Capacity
Oracle can prove that a requested state count is impossible under a precisely
declared finite binary or spherical model.

QATQ targets storage, transfer, and runtime migration artifacts. It is not a
transparent GPU-memory layer, and it does not claim universal compression wins
or translate observed KV distortion into mathematical separation automatically.

<p align="center">
  <img src="assets/qatq-architecture.svg" alt="QATQ architecture diagram showing exported tensors flowing through exact strategy search, QATC transport, and bit-identical restore">
</p>

## Start here

**v0.10.0 development** · [Work with checkpoints larger than RAM](docs/PAGED.md). Try the opt-in paged format, [plan tile boundaries from a workload](docs/PAGED.md#choose-cuts-from-a-workload), read token windows or patch selected rows. The published v0.9.2 binary does not include these commands.

QATQ v0.9.1 adds opt-in [restore-aware LP01 optimisation and exact content comparison](docs/CHECKPOINT_V0_9.md#restore-aware-planning-v091).

QATQ v0.9.2 adds [offline workload planning, verified windows, incremental repacking and receipts](docs/WORKLOAD_PLANNING.md).

[Get started](docs/START_HERE.md#get-started) · [How-to guides](docs/START_HERE.md#how-to-guides) · [Choosing a strategy](docs/START_HERE.md#choosing-a-strategy) · [Reference](docs/START_HERE.md#reference) · [Research and engineering](docs/START_HERE.md#research-and-engineering)

For one tensor, use the exact compression example below. For a KV checkpoint,
[save, verify and restore a small sample](docs/START_HERE.md#your-first-checkpoint).
Use `qatq --version` to check your installation. For older portable readers,
add `--compat 0.8` to `qatq save`.

## Install

Install all production CLIs from the v0.9.2 GitHub release:

```sh
curl --proto '=https' --tlsv1.2 -LsSf \
  https://github.com/kabudu/qatq/releases/download/v0.9.2/qatq-installer.sh | sh
```

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://github.com/kabudu/qatq/releases/download/v0.9.2/qatq-installer.ps1 | iex"
```

Or build the codec from source:

```sh
cargo install --path .
```

To build the Capacity Oracle or research-only KV Geometry Profiler from source, enable the corresponding optional feature:

```sh
cargo build --release --features oracle --bin qatq-oracle
cargo build --release --features geometry --bin qatq-kv-geometry
```

## Exact tensor compression

`qatq-exact` is the default codec. It selects the smallest applicable exact
strategy automatically; users do not need to choose internal byte-plane,
delta-XOR, strided-XOR, Zstd, or reversible quaternion-chain transforms.

```sh
# f32 input
qatq encode input.f32le output.qatq
qatq decode output.qatq restored.f32le

# Native half-precision input
qatq encode --dtype bf16 input.bf16le output.qatq
qatq encode --dtype f16 input.f16le output.qatq

# Optional row width for the reversible cross-row predictor
qatq encode --dtype bf16 --stride-elements 128 input.bf16le output.qatq

# Bounded QATC container for large tensors
qatq encode-chunked --max-values-per-chunk 65536 input.f32le output.qatc
qatq decode output.qatc restored.f32le
```

QATQ and QATC writes are atomic. QATC v2 provides bounded sequential chunks and
an aggregate checksum. Comparator codecs remain available for research, but
lossless product claims apply only to `qatq-exact` and QATC.

For runtime capture integration, see
[`docs/LLAMA_CPP_KV_CAPTURE.md`](docs/LLAMA_CPP_KV_CAPTURE.md). For the wire and
strategy design, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Living and collective checkpoints in 0.9.0

Run `qatq checkpoint portable living --help` for variable-length checkpoint
histories. Append or replace token rows, fork a prefix, compact or reorder
layers and heads, and consume verified layers during inference. Automatic
encoding is optional. [Seal a generation](docs/CHECKPOINT_V0_9.md#single-file-checkpoints) for single-file restores or compare the full encoded size with standalone PB01. See the [worked example](docs/CHECKPOINT_V0_9.md#living-checkpoints)
and [measured tradeoffs](validation/checkpoint-v0.9.0/living/README.md).

Restore several related f16 or bf16 snapshots together. The new opt-in
collection format verifies shared blocks once per batch, stores beneficial
XOR residuals, and supports aligned range access. An optional model profile
trades CPU for space. Compose and rebase compatible deltas without rebuilding
intermediate snapshots.

Run `qatq checkpoint portable collective --help`.
See the [CLI and Rust guide](docs/CHECKPOINT_V0_9.md) for examples,
trust boundaries, compatibility and [paired measurements](validation/checkpoint-v0.9.0/README.md).

## Portable checkpoints in 0.8.0

Start with `qatq checkpoint portable select` for an existing v1 base. It
preserves the conventional cold and aligned-append paths. On shifted data it
can reduce new bytes at the cost of extra local compute. Use `resolve` for
the selected artifact. See [matched measurements](docs/CHECKPOINT_V0_8.md#matched-comparison).

Use [the portable checkpoint guide](docs/CHECKPOINT_V0_8.md) for shifted
window reuse, editing compressed tensors, archive compaction, progressive
inspection, range proofs and measured codec selection. The checkpoint feature
is enabled by default. The 0.7.6 CLI
can decode the optimiser's native output. Portable bundles and progressive
streams require the new reader.

## Capacity Oracle

`qatq-oracle` returns exactly one logical outcome:

- `CONSTRUCTED`: a concrete construction passed every declared constraint;
- `INFEASIBLE_UNDER_MODEL`: a checked finite certificate proves the request
  exceeds an applicable upper bound;
- `UNKNOWN`: supported analysis did not decide the request; or
- `REFUSED`: input was malformed, unsupported, ambiguous, or over budget.

The v0.4.x finite-certified scope is deliberately narrow: exact binary Hamming
bounds and exact spherical Rankin bounds for maximum inner product `s <= 0`.
Positive-inner-product spherical requests and asymptotic rate results cannot produce
finite impossibility claims in this release. Construction search and automatic
KV-to-model derivation are also not shipped.

```sh
qatq-oracle bound examples/oracle/binary-128-d48-48bit.json \
  --output oracle-result

qatq-oracle check oracle-result/certificate.json
```

Completed runs publish a SHA-256-bound evidence bundle atomically. The checker
uses a strict schema and independently recomputes the theorem witness and
decisive inequality. Start with [`docs/oracle/README.md`](docs/oracle/README.md),
then review the [claim boundary](docs/oracle/CLAIM_BOUNDARY.md) and
[trust boundary](docs/oracle/TRUST_BOUNDARY.md).

The v0.4.1 evidence corpus is also independently reproduced by a separate,
pinned SageMath implementation. See the
[machine-readable validation results](validation/oracle-v0.4.1/evidence/results.json)
and the [precise validation terminology](docs/PUBLIC_RELEASE_0_4_1_EVIDENCE.md).

The research-only KV Geometry Profiler measures bounded observations from exported KV tensors without deriving a capacity requirement or emitting an Oracle verdict. The preregistered two-family study found high correlations and froze further theorem expansion. See the [decision report](docs/oracle/KV_GEOMETRY_RELEVANCE.md).

## Rust library

```rust
use qatq::{decode, try_encode, CodecMode};

let values = [0.25_f32, -0.5, 1.0, 2.0];
let payload = try_encode(&values, CodecMode::QatqExact)?;
let decoded = decode(&payload)?;
assert_eq!(values.as_slice(), decoded.as_slice());
# Ok::<(), qatq::QatqError>(())
```

Single payloads are bounded to 67,108,864 values. Use the chunk/container APIs
for larger tensors. Native f16/bf16 callers can use
`try_encode_qatq_exact_tensor_le_with_stride_hint`; opaque 32-bit state can use
the exact u32 container APIs. The public compatibility contract is documented in
[`docs/API_CLI_FREEZE.md`](docs/API_CLI_FREEZE.md).

The additive Oracle API is available under `qatq::oracle` when the `oracle`
feature is enabled.

## Evidence and development

QATQ includes deterministic public fixtures, exactness and corruption tests,
fuzz targets, benchmark gates, comparator reports, and a fresh llama.cpp
integration matrix. The concise entry points are:

- [public compression summary](docs/PUBLIC_COMPRESSION_SUMMARY.md)
- [benchmark and competitive gates](docs/PUBLIC_BENCHMARK_GATE.md)
- [llama.cpp KV matrix](docs/LLAMA_CPP_KV_MATRIX.md)
- [production readiness](docs/PRODUCTION_READINESS.md)
- [v0.4.0 release evidence](docs/PUBLIC_RELEASE_0_4_0_EVIDENCE.md)
- [v0.4.1 independent reproduction evidence](docs/PUBLIC_RELEASE_0_4_1_EVIDENCE.md)
- [v0.4.2 KV geometry release evidence](docs/PUBLIC_RELEASE_0_4_2_EVIDENCE.md)
- [release checklist](docs/RELEASE_CHECKLIST.md)
- [roadmap](docs/ROADMAP.md)

Run the primary checks locally:

```sh
cargo fmt --all -- --check
cargo check --all-targets --all-features --locked
cargo test --all-features --locked
cargo test --test kv_stress -- --ignored --nocapture
```

The `qatq checkpoint` commands pack, verify, transfer and restore exact,
independently addressable blocks. See the
[checkpoint guide](docs/CHECKPOINT_V0_5.md) and the
[pinned llama.cpp example](adapters/llama-cpp/README.md). The
[checkpoint delta workflow](docs/CHECKPOINT_V0_6.md) describes opt-in delta
packing and exact transfer planning. [Indexed checkpoint archives](docs/CHECKPOINT_ARCHIVES.md)
store and restore a series of snapshots through one file.

The [v0.7 checkpoint guide](docs/CHECKPOINT_V0_7.md) has examples for
[receiver-aware plans](docs/CHECKPOINT_V0_7.md#receiver-aware-plans),
[authenticated ranges and parity repair](docs/CHECKPOINT_V0_7.md#authenticated-range-reads-and-repair),
[recovery reports](docs/CHECKPOINT_V0_7.md#recovery-reports-and-spread-parity),
[reversible layout maps](docs/CHECKPOINT_V0_7.md#reversible-layout-maps), and
[experimental native sub-block compression](docs/CHECKPOINT_V0_7.md#experimental-adaptive-native-sub-blocks).

Detailed fixture, benchmark, release, and integration commands live in the
linked documentation rather than on this front page.

## Scope and attribution

QATQ is independent. TurboQuant is credited to the Google Research / Google
DeepMind / NYU work by Amir Zandieh, Majid Daliri, Majid Hadian, and Vahab
Mirrokni. The quaternion/Hamilton-product foundation traces to William Rowan
Hamilton and modern quaternion neural-network research. See
[`docs/CREDITS.md`](docs/CREDITS.md).

Apache-2.0 licensed. QATQ/QATC compatibility, claims, and evidence are versioned
in this repository; historical research comparators are not the default product
path.
