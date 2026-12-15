# Prior art and feasibility, 15 December 2026

The strongest counterexample to a broad novelty claim is [Sequential KV Cache Compression](https://arxiv.org/abs/2604.15356) (April 2026). It proposes cross-session prefix handling plus predictive KV residuals. Its model prediction and prefix equivalence differ from the requirement here for byte-identical restoration from exported tensors with no model at decode.

| Mechanism | Verified overlap and scope |
| --- | --- |
| Predictive storage | [US20260119065A1](https://patents.google.com/patent/US20260119065A1/en) describes XOR partial-page similarity and storage. A publication, not evidence of deployment. |
| Batch reuse | [PagedAttention](https://arxiv.org/abs/2309.06180) (2023) implements KV block sharing in serving. Here clients receive independent verified outputs from one immutable offline file. |
| Dictionary | [Zstandard](https://github.com/facebook/zstd) ships trained dictionaries. [KVSeal](https://arxiv.org/abs/2611.40469) (November 2026) targets losslessly compressed resident KV. Splitting typed planes or using learned symbol distributions alone is insufficient for originality. |
| Patch operations | [xdelta3 merge](https://github.com/jmacd/xdelta/blob/main/site/docs/commandline.md) implements delta chain composition. Our constraint is exact typed endpoints with bounded dependencies. |
| Mappable storage | [safetensors](https://github.com/huggingface/safetensors) implements indexed tensor offsets. We also require independently checked compressed regions and partial corruption isolation. |

Queries covered lossless KV entropy coding, predictive KV deltas, PagedAttention sharing, XOR storage deduplication, xdelta merge, Zstd dictionaries and safetensors offsets on arXiv, Google Patents and GitHub. Dates are source dates where verified. Living implementations were inspected as documentation. This limited review establishes neither priority nor patent clearance. No exhaustive patent-family, closed product or citation search. A comparable implementation combining these contracts and head-to-head results on identical inputs would be stronger evidence.

## Screening

Run scripts/collective_probe.py with the v0.8.0 binary and v0.8.0 capture directory. Columns in probe.txt give family, dtype, case, incremental PB01 bytes with pin, bare Zstd-1 XOR bytes and identical 64 KiB blocks out of 16. Both round trips checked. Synthetic low-bit changes every 128 bytes defeat exact matches and compress well as residuals. Different K and V bytes often make prediction worse. A 75% common prefix permits sharing 12 blocks. Bare XOR excludes metadata and is a feasibility bound only. No fleet performance claims.
