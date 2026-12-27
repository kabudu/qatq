set -eu
cargo build --locked --release --lib --bin qatq
rustc --edition 2024 -O validation/checkpoint-v0.10.0/measure.rs -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/measure
