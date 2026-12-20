set -e
rustc --edition 2024 -O validation/checkpoint-v0.9.1/tuning/probe.rs -L dependency=target/release/deps --extern zstd=$(ls target/release/deps/libzstd-*.rlib|head -1) -o target/probe
target/probe target/*-README.md >target/probe.txt
