set -eu
v=validation/checkpoint-v0.9.1/tuning
rustc -O --edition 2024 "$v/profile.rs" -L dependency=target/release/deps --extern sha2=$(ls target/release/deps/libsha2-*.rlib|head -1) --extern zstd=$(ls target/release/deps/libzstd-*.rlib|head -1) -o target/profile
target/profile target/*-README.md/base
