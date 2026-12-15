set -eu
for seed in 0 1 2; do
  for offset in 0 1 2; do
    case $(((seed + offset) % 3)) in
      0) name=phi; file=$PHI;;
      1) name=qwen; file=$MODEL;;
      2) name=smol; file=target/smol.gguf;;
    esac
    target/cold-run "$file" 15 "$seed" >"target/$name-$seed.csv" 2>"target/$name-$seed.log"
  done
done
