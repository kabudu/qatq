# Run in a clean checkout with the QATQ llama.cpp adapter built.
set -eu
: "${QWEN:?set QWEN to Qwen2.5 0.5B Instruct GGUF}"
: "${PHI:?set PHI to Phi-4 Mini GGUF}"
: "${LLAMA:?set LLAMA to the patched llama-simple executable}"
v=validation/checkpoint-v0.9.1
mkdir -p target
bash "$v/base.sh"
bash "$v/build.sh"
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
python3 "$v/run.py" replay >target/replay.jsonl
