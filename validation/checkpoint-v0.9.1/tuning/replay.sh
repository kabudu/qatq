# Run from a new checkout on macOS after exporting QWEN, PHI and LLAMA.
set -eu
v=validation/checkpoint-v0.9.1
t=$v/tuning
mkdir -p target
bash "$v/base.sh"
bash "$t/previous.sh"
bash "$v/build.sh"
bash "$t/drivers.sh"
for m in qwen phi; do
    model=$QWEN
    if test "$m" = phi; then model=$PHI; fi
    for d in f16 bf16; do
        for prompt in README.md CHANGELOG.md; do
            dir=$PWD/target/$m-$d-$prompt
            mkdir "$dir"
            "$LLAMA" -m "$model" -ngl 0 -n 2 --cache-type-k "$d" --cache-type-v "$d" --qatq-kv-export-dir "$dir" "$(git show v0.9.0:$prompt |head -c 520)" >"$dir/log" 2>&1
        done
    done
done

python3 "$v/prepare.py" >target/captures.txt
diff -u "$v/captures.txt" target/captures.txt
python3 "$t/bench.py" tuned >target/tuned.jsonl
python3 "$t/bench.py" repeat >target/repeat.jsonl
