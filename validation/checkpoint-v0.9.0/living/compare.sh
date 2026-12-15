set -eu
d=validation/checkpoint-v0.9.0/living
rustc -O --edition 2024 "$d"/compare.rs --extern old=target/libbaseline.rlib --extern new=target/release/libqatq.rlib --extern sha2="$(find target/release/deps -name 'libsha2-*.rlib'|head -1)" -L dependency=target/release/deps -o target/compare
target/compare
