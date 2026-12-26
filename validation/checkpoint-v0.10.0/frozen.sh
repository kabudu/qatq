set -eu
V=validation/checkpoint-v0.10.0
python3 "$V/verify_inputs.py" >&2
for version in 092 prev new; do
    set --
    lib=target/lib$version.rlib
    case $version in
        092) set -- --cfg lp ;;
        new) lib=target/release/libqatq.rlib ;;
    esac
    rustc --edition 2024 -O "$V/frozen.rs" -L dependency=target/release/deps \
        --extern qatq="$lib" "$@" -o "target/frozen-$version"
done
