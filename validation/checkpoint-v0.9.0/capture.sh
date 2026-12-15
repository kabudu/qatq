set -eu
E=validation/checkpoint-v0.9.0
test ! -e target/data || { echo "Use a fresh target/data directory" >&2; exit 1; }
test "$(shasum -a 256 "$MODEL" | cut -d " " -f1)" = "3c168af1dea0a414299c7d9077e100ac763370e5a98b3c53801a958a47f0a5db"
mkdir -p target/data
git show v0.8.0:README.md >target/data/prompt
for n in 7 8;do git show "v0.8.0:docs/CHECKPOINT_V0_$n.md" >>target/data/prompt;done
clang++ -O2 -std=c++17 -I/opt/homebrew/include "$E"/capture.cpp -L/opt/homebrew/lib -lllama -lggml -lggml-base -o target/capture
cd target/data
../capture "$MODEL" prompt >capture.log 2>&1
