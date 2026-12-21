set -eu
cargo build --locked --release --lib --bin qatq
rustc --edition 2024 -O validation/checkpoint-v0.9.2/windows.rs -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/windows
rustc --edition 2024 -O validation/checkpoint-v0.9.1/restore.rs -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/full
