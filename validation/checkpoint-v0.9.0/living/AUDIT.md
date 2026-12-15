# Feasibility and prior art, 15 December 2026

Searched public research and primary implementation documentation for differential checkpointing, layerwise transfer, lossless KV, RadixAttention, bounded rechunking and sampled codec selection. The following are counterexamples to broad novelty claims. This limited screen omits exhaustive patent, citation and product searches. No priority or patent clearance is implied.

| Goal | Overlap | Question to test in QATQ |
|---|---|---|
| Incremental | [Application-Level Differential Checkpointing](https://upcommons.upc.edu/bitstream/handle/2117/188786/Keller%20et%20al.pdf) covers changed blocks. | Can caller-provided tails and authenticated immutable generations cut logical writes 95% including manifests? |
| Progressive | [LMCache](https://docs.lmcache.ai/api_reference/configurations.html) already supports layerwise pipelining. | Can verified layer consumption with cancellation halve time through the first inference step? |
| Geometry | [ZipServ](https://arxiv.org/abs/2603.17435) studies hardware-aware lossless serving. See also the [predictive audit](../AUDIT.md). | Can independently decodable typed tiles beat PB01 by 15% including overhead? |
| Fork | [SGLang](https://arxiv.org/abs/2312.07104) shares KV prefixes. | Can immutable variable-length disk branches save 90% at high overlap including all metadata? |
| Transform | [Rechunker](https://rechunker.readthedocs.io/en/latest/api.html) already bounds working memory. | Can QATQ reuse verified compressed objects and stream only changed boundaries under 256 MiB? |
| Automatic | [BtrBlocks](https://www.cs.cit.tum.de/fileadmin/w00cfj/dis/papers/btrblocks.pdf) samples compression choices. | Can actual per-tile trials meet a local budget within 5% of the eligible size oracle? |

Run screen.py from the root with the parent evaluation inputs and v0.8.0 CLI at target/v080. See screen.txt. CLI time includes process and filesystem and is only a smoke test. Session 0 split planes with Zstd-1 beat lag XOR on both types. Cross-layer uses a free reference for screening only. Ideal append and fork ratios assume raw equal-sized rows and free metadata. A 75% prefix cannot deliver 90% savings by sharing alone. First-layer fraction and retile input size describe opportunity only. Test actual implementations separately, including hostile inputs, cold history overhead, held-out data and complete inference before making claims.
