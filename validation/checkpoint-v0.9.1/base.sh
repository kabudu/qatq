set -eu
mkdir target/v090
git archive v0.9.0 | tar -x -C target/v090
CARGO_TARGET_DIR="$PWD/target/v090-build" cargo build --manifest-path target/v090/Cargo.toml --release --locked --lib --bin qatq
cp target/v090-build/release/qatq target/base
rustc --edition 2024 -O validation/checkpoint-v0.9.1/restore.rs -L dependency=target/v090-build/release/deps --extern qatq=target/v090-build/release/libqatq.rlib -o target/old
