set -eu
v=validation/checkpoint-v0.9.1/tuning
for variant in old prev new; do
  flags=""
  case "$variant" in
    old) d=target/v090-build/release;;
    prev) d=target/prev-build/release;flags="--cfg dictionary";;
    new) d=target/release;flags="--cfg dictionary";;
  esac
  rustc --edition 2024 -O $flags "$v/driver.rs" -L dependency="$d/deps" --extern qatq="$d/libqatq.rlib" --extern libc="$(ls "$d"/deps/liblibc-*.rlib|head -1)" -o "target/$variant"
done
