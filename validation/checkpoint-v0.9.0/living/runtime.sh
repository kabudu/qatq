set -eu
d=validation/checkpoint-v0.9.0/living
lib=$PWD/target/runtime/bin
clang++ -O3 -std=c++17 -Itarget/llama/include -Itarget/llama/ggml/include -c "$d"/runtime.cpp -o target/runtime.o
rustc -O --edition 2024 "$d"/runtime.rs --extern old=target/libbaseline.rlib --extern new=target/release/libqatq.rlib --extern sha2="$(find target/release/deps -name 'libsha2-*.rlib'|head -1)" -L dependency=target/release/deps -C link-arg=target/runtime.o -L "$lib" -l llama -l ggml-base -l c++ -C link-arg=-Wl,-rpath,"$lib" -o target/resume
target/resume "$MODEL"
