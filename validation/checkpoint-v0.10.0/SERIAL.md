# Single-worker full restore

- [x] Verify eight capture hashes and geometry manifests. Build the v0.9.2 and 29c487e references.
- [x] Review the design with Antigravity Neon. Keep both SHA-256 commitments, frame checks and no-overwrite publication.
- [x] Implement bounded serial batches, combined page reads and in-place high-plane decoding.
- [x] Exercise all three codecs across multiple dirty batches, page changes and a late authenticated wrong decoded digest.
- [ ] Compare the three release builds in isolation and rerun the mixed and selective workload matrix.
- [ ] Run the broader checks, record limitations, get the results challenged and push the evidence.

The serial walk reads the complete bounded page, authenticates the table and validates every record before using any payload offset. It borrows payloads from the same immutable read. Each tile decodes directly into a private slice. The filled length advances only after the decoded digest matches. Restore writes up to 1 MiB at a time to the private staging file. Verification alone uses 256 KiB. As before, restore publishes only on complete success and does not guarantee power-loss durability. The split-plane codec decompresses the high bytes into the destination tail and uses the existing overlap-safe interleaver. Other worker counts retain the ordered scheduler. No new wire format, encoder changes, trust options or CLI flags.

## Reproduction

Use the [planner inputs and workload](PLANNER.md). Use separate locked release builds with default features. Copy the v0.9.2 CLI and library to target/base and target/lib092.rlib. Copy the 29c487e CLI and library to target/prev and target/libprev.rlib. Keep their dependency artifacts in target/release/deps by building with the same target directory and toolchain. Build the candidate last. Run on a private filesystem with Python assertions enabled.

```sh
V=validation/checkpoint-v0.10.0
bash "$V/build.sh"
bash "$V/serial.sh" >target/serial.jsonl
python3 "$V/serial_report.py" target/serial.jsonl
rustc -O --edition 2024 "$V/planner.rs" -L dependency=target/release/deps --extern qatq=target/release/libqatq.rlib -o target/planner
python3 "$V/planner.py" >target/final.jsonl
python3 "$V/planner_report.py" target/final.jsonl
```

The standalone comparison uses three persistent processes, one active at a time. Each process times open through atomic publication, checks every byte outside the timer and removes the output. Both PX01 processes also time open and verification without publication. All six process orders repeat six times after warmup. The candidate must reproduce the original matched planner receipt including its pin. The LP01 optimizer can select different layouts by timing. Each run keeps its LP01 file fixed across trials. The separate planner matrix uses the candidate library for all readers, including the LP01 reader on v0.9.2 files. It rotates four layouts over 16 measured rounds and checks ten windows across every stream plus one-worker and four-worker PX01 outputs.
