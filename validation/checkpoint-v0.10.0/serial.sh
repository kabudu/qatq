set -eu
V=validation/checkpoint-v0.10.0
for version in 092 prev candidate; do
    set --
    lib=target/lib$version.rlib
    case $version in
        092) set -- --cfg release_lp ;;
        candidate) lib=target/release/libqatq.rlib ;;
    esac
    rustc --edition 2024 -O "$V/serial.rs" -L dependency=target/release/deps \
        --extern qatq="$lib" "$@" -o "target/serial-$version"
done
python3 "$V/verify_inputs.py" >&2
python3 "$V/serial.py"
