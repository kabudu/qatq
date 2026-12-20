set -eu
mkdir target/prev-src
git archive 8d62096 | tar -x -C target/prev-src
CARGO_TARGET_DIR="$PWD/target/prev-build" cargo build --manifest-path target/prev-src/Cargo.toml --release --locked --lib --bin qatq
cp target/prev-build/release/qatq target/prevcli
