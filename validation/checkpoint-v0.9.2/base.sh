set -eu
mkdir -p target
mkdir target/v091
git archive v0.9.1 | tar -x -C target/v091
CARGO_TARGET_DIR="$PWD/target/v091-build" cargo build --manifest-path target/v091/Cargo.toml --release --locked --lib --bin qatq
cp target/v091-build/release/qatq target/base
rustc --edition 2024 -O validation/checkpoint-v0.9.1/restore.rs -L dependency=target/v091-build/release/deps --extern qatq=target/v091-build/release/libqatq.rlib -o target/old
