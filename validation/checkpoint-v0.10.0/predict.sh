set -eu
rustc --edition 2024 -O validation/checkpoint-v0.10.0/predict.rs -L dependency=target/release/deps --extern zstd="$(ls -t target/release/deps/libzstd-*.rlib | head -1)" --extern serde_json="$(ls -t target/release/deps/libserde_json-*.rlib | head -1)" -o target/predict
target/predict target/*-README.md
