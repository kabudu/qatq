# macOS validation only. Start with a clean target directory.
set -eu
W=validation/checkpoint-v0.9.0/living/validation
D=${W%/*}
: "${MODEL:?point MODEL at the Qwen GGUF}"
: "${PHI:?point PHI at the Phi-4 Mini GGUF}"
test -f target/llama/CMakeLists.txt
test -f target/smol.gguf
test ! -e target/base
mkdir target/base
mkdir -p target/data
git show v0.8.0:README.md >target/data/prompt
for n in 7 8; do git show "v0.8.0:docs/CHECKPOINT_V0_$n.md" >>target/data/prompt; done
git archive v0.8.0 | tar xf - -C target/base
CARGO_TARGET_DIR=$PWD/target cargo build --locked --release --manifest-path target/base/Cargo.toml --lib
cp target/release/libqatq.rlib target/libbaseline.rlib
cargo build --locked --release --lib
bash "$D/build-runtime.sh"
bash "$D/sealed/build.sh"
bash "$W/run.sh"
python3 "$D/sealed/report.py" target
python3 "$D/sealed/verify.py" target
