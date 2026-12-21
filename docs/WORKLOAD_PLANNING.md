# Offline checkpoint planning for v0.9.2

Use the development build with the default checkpoint feature. Keep existing save settings unless you have a reason to repack. This workflow consumes a local JSON file. It never collects access traces, watches an inference process or schedules transfers.

## Restore a frequently read token window

Start with the [geometry example](CHECKPOINT_V0_9.md#restore-aware-planning-v091), an LP01 file named `base.lp` and its independently trusted pin in `PIN`. Use new paths in a private directory. This example assumes at least eight tokens.

```sh
printf '%s\n' '{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}' >reads.json
qatq analyze base.lp --pin "$PIN" --workload reads.json
qatq optimize base.lp planned.lp --pin "$PIN" --workload reads.json --max-size-overhead 2%
```

Store the returned pin securely as `NEXT`. Verify once and then read the first K stream.

```sh
qatq equivalent base.lp planned.lp --pin "$PIN" --other-pin "$NEXT"
qatq window planned.lp first-k.raw --pin "$NEXT" --stream 0 --start 0 --end 8
```

The window is zero-based and excludes the end token. Streams follow the serialized layer order, K then V for each layer. A successful window verifies both hashes of each touched record. Untouched bytes can still be corrupt. Full verification uses `qatq verify`. Rust callers can use `Sealed::read_window(stream, start..end)` on an already authenticated handle, including a dictionary-backed handle. The window CLI accepts LP01. New outputs are staged without overwriting existing files.

## Choose a profile

- The example weights nine reads of the first eight tokens across all streams for every full restore. Add `"stream":0` inside a request to target only stream zero. Overlaps represent separate requests.
- Supply a nonnegative integer `full_weight` and at most 256 nonempty requests with positive integer weights. Weights fit u32. At least one operation must have positive weight. Files are limited to 64 KiB. Avoid storing prompt text or credentials in profiles.
- A profiled plan compares source, fixed and adaptive layouts using measured hot decode time including verification. LP01 shares cuts across streams. A window profile retains existing cuts and trials extra boundaries only at requested endpoints. Full-only profiles can merge tiles or split them at shared high-byte entropy changes. The planner can upgrade the same tile repeatedly as long as the next choice fits. Unrequested tiles with zero weight get access to any remaining budget last. An oversized candidate is discarded. No inference takes place.
- The cap is relative to the smallest complete file among the tested candidates, including metadata. At 0% the smallest size wins. The byte ceiling takes precedence over the estimated 3% full-time guard. The planner warms the source, fixed layout and any feasible adaptive layout, then measures twelve paired in-memory decode passes in balanced order. This also applies to incremental and full-only profiles. Full-only comparisons between fixed and adaptive candidates use paired replay times.

  Check `selected_layout`, `layout_decision` and `selected_full_ratio` (relative to source). `fixed_candidate_full_replay_ratio` describes the fixed candidate before any rollback. When adaptive replay runs, `adaptive_full_replay_ratio` compares it with the source, and `adaptive_vs_fixed_replay_ratio` compares it with the fixed candidate. The guard protects the source and a feasible, selected fixed alternative. `adaptive_guard_rejected` indicates a discarded adaptive candidate that failed the guard. Check `estimated_full_guard_met` for the final decision. Near the threshold, timing noise can preserve the original cuts and forfeit the entire window benefit. Confirm real workload performance before replacing anything.
- For sparse re-optimisation, add `--incremental` to analyze or optimize with explicit requests. This freezes the original cuts and copies all records outside those requests without trying encoders, even when full restores have weight. Every input record is still verified and a published output is decoded and compared before commit. The cap applies to this narrower search. A tiny window still targets the entire intersecting tile.

Planning accepts LP01 inputs up to 64 MiB decoded and 4,096 records. Allow several times the decoded size for candidates and workspace. The output stays LP01 and works with v0.9.1. Dictionary encoding stays experimental and separate. Plain analyze and optimize without these flags retain v0.9.1 behaviour.

## Interpret the JSON report

`qatq analyze base.lp --pin "$PIN" --efficiency` uses a full-only profile. Use the same flag on optimize to write the result. Providing a workload enables this report automatically.

Compare `input_bytes`, `selected_bytes`, `budget_bytes` and `adaptive_over_budget`. The `efficiency` section compares weighted verified tile time estimates, decoded bytes per requested byte and encoded payload bytes per requested byte. Window ratios exclude the full-restore weight and index. Missing windows yield null ratios. The model excludes I/O, scheduling and reassembly. A single retained incremental sample is shared across both estimates. `untried_raw_bytes` counts source bytes skipped by encoder trials. `reused_payload_bytes` counts preserved encoded bytes on the original partition.

Only optimize includes staged publication, verification and sync in elapsed time. Its estimated break-even request count rounds elapsed time divided by estimated mean savings up to a whole request. Null means no published measurement or no positive representable estimate. Replanning is an offline expense and may never pay for itself.

## Compare prior verification receipts

```sh
qatq identity base.lp --pin "$PIN" --receipt base.json
qatq identity planned.lp --pin "$NEXT" --receipt planned.json
```

Keep the two returned `qr1:` receipt pins separately as `LEFT` and `RIGHT`. Compare only when you trust both verification runs.

```sh
qatq equivalent --proof base.json planned.json --pin "$LEFT" --other-pin "$RIGHT"
```

Check the returned file pins against the artifacts you intended to compare. This compares **past commitments** without opening either payload. It cannot detect subsequent corruption or deletion. Never trust a receipt pin supplied alongside untrusted bytes. Receipts are unsigned. Use ordinary equivalent for fresh verification.

Add the same `--stream 0 --start 0 --end 8` to both identity commands and the comparison to prove only that window. Window IDs bind the ordered geometry, total token count, stream and endpoints. Whole IDs retain the v0.9.1 definition across repacking. Identity supports experimental QD01 with `--dictionary FILE`. Protect receipts and pins as sensitive equality metadata.

See the [validation notes and limits](../validation/checkpoint-v0.9.2/README.md).
