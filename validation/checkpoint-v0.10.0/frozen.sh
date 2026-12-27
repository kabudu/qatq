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
# Same-version checkouts sharing a target directory can silently reuse an
# existing build. Reject an A/A test before preparing or timing any files.
for pair in "092 prev" "092 new" "prev new"; do
    set -- $pair
    if cmp -s "target/frozen-$1" "target/frozen-$2"; then
        echo "Identical benchmark readers ($1, $2). Rebuild each revision separately." >&2
        exit 1
    fi
done
