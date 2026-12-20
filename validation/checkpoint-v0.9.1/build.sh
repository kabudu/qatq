set -eu
cargo build --locked --release --lib --bin qatq
rustc --edition 2024 -O --cfg dictionary validation/checkpoint-v0.9.1/restore.rs -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/new
