set -eu
E=validation/checkpoint-v0.9.0
rustfmt --edition 2024 "$E"/bench.rs
rustc -O --edition 2024 "$E"/bench.rs --extern old="$BASE" --extern new=target/release/libqatq.rlib --extern sha2="$SHA" -L dependency=target/release/deps -o target/bench
for seed in 1 2 3 4 5;do /usr/bin/time -l target/bench "$seed" >"$E"/run"$seed".csv 2>target/bench"$seed".log;done
grep 'Stats {' target/bench1.log >"$E"/mix.txt
grep 'maximum resident' target/bench?.log >"$E"/rss.txt
grep -h '^ops,' target/bench?.log >"$E"/operations.csv
python3 "$E"/report.py >"$E"/results.txt
