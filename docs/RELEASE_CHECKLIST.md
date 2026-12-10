# Release Checklist

An annotated stable release tag starts the GitHub Releases workflow. It
builds, signs, and publishes the GitHub artifacts, then publishes the same
tagged Cargo package to crates.io. Prerelease tags only publish GitHub artifacts.

## Required Before Tagging

Run from the repository root:

```sh
cargo fmt --check
cargo check --all-targets --all-features
cargo test --all-features
scripts/run_oracle_independent_validation.sh /tmp/qatq-oracle-evidence
python3 scripts/oracle_validation/compare_results.py \
  --expected validation/oracle-v0.4.1/evidence/results.json \
  --actual /tmp/qatq-oracle-evidence/results.json
cargo metadata --locked --format-version 1
cargo tree -d
cargo audit
cargo llvm-cov --workspace --all-targets --all-features --locked --fail-under-lines 75
cargo run --bin qatq -- fixture verify \
  --manifest fixtures/public.manifest \
  --output docs/PUBLIC_FIXTURE_AUDIT.md
cargo run --release --bin qatq-bench -- \
  --no-synthetic \
  --output docs/PUBLIC_COMPARATIVE_BASELINES.md \
  --paper-output docs/PUBLIC_COMPARATIVE_TABLES.md \
  --manifest fixtures/public.manifest
cargo run --release --bin qatq-bench -- \
  --exact-only \
  --no-synthetic \
  --output docs/PUBLIC_BENCHMARKS.md \
  --paper-output docs/PUBLIC_PAPER_TABLES.md \
  --manifest fixtures/public.manifest
cargo run --release --bin qatq-bench -- \
  --no-synthetic \
  --quality-output docs/PUBLIC_QUALITY_EXPERIMENTS.md \
  --manifest fixtures/public.manifest
cargo run --release --bin qatq-bench -- \
  --no-synthetic \
  --task-quality-output docs/PUBLIC_TASK_QUALITY_EXPERIMENTS.md \
  --manifest fixtures/public.manifest
cargo run --release --bin qatq-bench -- \
  --exact-only \
  --no-synthetic \
  --manifest fixtures/public.manifest \
  --gate-output docs/PUBLIC_BENCHMARK_GATE.md \
  --gate-require-external \
  --gate-policy production-kv \
  --max-exact-ratio 0.96 \
  --max-exact-encode-us 5000 \
  --max-exact-decode-ns-per-value 50.00 \
  --max-exact-container-ratio 0.97 \
  --max-exact-container-decode-ns-per-value 50.00
cargo run --release --bin qatq-bench -- \
  --exact-only \
  --no-synthetic \
  --manifest fixtures/public.manifest \
  --gate-output docs/PUBLIC_COMPETITIVE_COMPRESSION_GATE.md \
  --gate-require-external \
  --gate-policy competitive-compression
cargo test --test kv_stress -- --ignored --nocapture
python3 scripts/llama_cpp_kv_matrix.py --max-cases 2
```

For a patch release whose source diff is limited to additive wrappers around
the existing exact codec, tests, and documentation, the pinned llama.cpp matrix
may be inherited when all of the following are recorded in a release evidence
document:

- the llama.cpp adapter patch and matrix harness are unchanged from the prior
  release tag;
- the existing matrix report and adapter patch SHA-256 digests are recorded;
- the exact codec, container, public compression gates, and full KV stress
  matrix are rerun on the release commit;
- no runtime or compression claim is broadened by the release.

This exception does not apply to changes in codec strategy selection, QATC wire
format, tensor decoding, the llama.cpp adapter, or runtime claims. Those changes
must rerun the live matrix before tagging.

After regenerating benchmark outputs, review
[`PUBLIC_COMPRESSION_SUMMARY.md`](PUBLIC_COMPRESSION_SUMMARY.md) and update it
if the public fixture ratios changed.

Update [`CHANGELOG.md`](../CHANGELOG.md) manually before tagging. cargo-dist
uses it for package history, but QATQ does not publish the generated changelog
excerpt as the GitHub Release description.

Create `.github/release-notes/vX.Y.Z.md` before tagging. Its first line must be
`# QATQ vX.Y.Z: <release theme>`; the remaining Markdown is the exact public
release body. Keep it concise and product-facing: one opening summary, three to
five high-signal changes, an explicit claim/validation boundary when relevant,
one primary install path, and links to detailed evidence. Do not repeat the
release title as a body heading, paste the raw changelog, or duplicate the
automatically attached asset list.

Do not hard-wrap prose in a GitHub Release notes source. Each paragraph and
each list item must occupy one source line; let the browser wrap it to the
available viewport. Use source newlines only for intentional Markdown block
boundaries. GitHub release rendering can preserve soft source newlines and make
80-column wrapping appear as arbitrary line breaks.

Preview the rendered Markdown on GitHub and inspect it at desktop and narrow
widths before tagging. Confirm heading hierarchy, list indentation, code fences,
link targets, line wrapping, and the absence of placeholder or internal-only
text. The release workflow fails closed if the versioned notes file is absent,
its H1 does not match the tag, its body is empty, or prose/list items are
hard-wrapped. Run the same validation locally:

```sh
python3 scripts/validate_release_notes.py \
  .github/release-notes/vX.Y.Z.md --product QATQ --tag vX.Y.Z
python3 scripts/check_no_em_dash.py
```

Optional external runtime validation:

```sh
cargo run --bin qatq -- fixture verify \
  --manifest fixtures/runtime.manifest \
  --output docs/RUNTIME_FIXTURE_AUDIT.md
python3 scripts/ollama_task_quality.py --model phi4-mini:latest
```

Do not tag a public release if:

- generated public fixtures cannot be regenerated and verified;
- `cargo test` fails;
- the coverage/supply-chain CI workflow is failing;
- `cargo audit` reports a vulnerability;
- `cargo tree -d` reports duplicate dependency versions without a documented
  reason;
- the deterministic KV stress matrix fails;
- the llama.cpp KV smoke matrix cannot run in an environment with patched
  llama.cpp and local GGUF models;
- the public production gate fails;
- the public competitive compression gate fails;
- docs claim external runtime data is required for QATQ to operate;
- raw private captures are staged.
- the independent SageMath corpus does not reproduce every published finite
  certificate row or differs semantically from the committed results.

## GitHub Release

GitHub Releases are built by `.github/workflows/release.yml`, generated by
cargo-dist and intentionally customised. cargo-dist builds and uploads the
artifacts; the workflow takes the public title/body only from the reviewed
`.github/release-notes/vX.Y.Z.md` file, then publishes:

- source tarball plus checksum;
- `qatq` binary archives for Linux, macOS, and Windows;
- shell and PowerShell installers;
- per-archive `.sha256` files and a unified `sha256.sum`.

macOS release binaries are codesigned by cargo-dist using the Apple Developer ID
certificate configured in GitHub secrets. The macOS zip archives are then
submitted to Apple notarization with `xcrun notarytool` before they are uploaded
to the GitHub Release.

The binary archives also include auxiliary benchmark binaries from the crate.
`qatq` and the feature-gated `qatq-oracle` are supported end-user CLIs;
`qatq-bench` and `qatq-kv-bench` are developer/release validation utilities.

Release tags must point at commits reachable from `origin/master`; the release
workflow rejects tags that are cut from any other branch.

## Tagging

Use annotated tags only:

```sh
git tag -a vX.Y.Z -m "QATQ vX.Y.Z"
git push origin vX.Y.Z
```

## crates.io Publication

The stable release workflow starts the crates.io job after the published GitHub
Release is available. It verifies the tag, its commit on `master`, and the
matching Cargo version. It runs format, check, test, package, and
`cargo publish --dry-run` before running `cargo publish --locked`. The job
uses the configured `crates-io` environment and its deployment protections.

If the GitHub Release succeeded but crate publication failed, rerun the failed
job or run **Publish crate** from `master` with the expected version. For
example, use `0.7.0` to publish the source at the existing `v0.7.0` tag. A
retry succeeds without uploading again if the registry already has that version
from the same release commit.

## Release Workflow Changes

Changes to the release workflow or cargo-dist configuration run the artifact
matrix on pull requests without publishing or using Apple credentials.
Before updating cargo-dist, update the pinned installer version and both
installer SHA-256 values in the workflow. Confirm that the packaging
matrix and Arm native codec tests pass. Apple signing credentials belong
only to the macOS build step, and notarization credentials belong only to
the macOS notarization step.

## Required GitHub Secrets And Variables

Secrets:

- `CARGO_REGISTRY_TOKEN`: crates.io token for stable release publication.
- `APPLE_CERTIFICATE`: base64-encoded Developer ID Application `.p12`
  certificate.
- `APPLE_CERTIFICATE_PASSWORD`: password for the `.p12` certificate.
- `APPLE_SIGNING_IDENTITY`: Developer ID Application signing identity, unless
  provided as a repository/environment variable.
- `APPLE_ID`: Apple ID used for notarization.
- `APPLE_PASSWORD`: app-specific password for notarization.
- `APPLE_TEAM_ID`: Apple Developer Team ID, unless provided as a
  repository/environment variable.

Variables:

- `APPLE_SIGNING_IDENTITY`: optional non-secret signing identity override.
- `APPLE_TEAM_ID`: optional non-secret Team ID override.
