# Independent validation of the living checkpoint store

- [x] Neon challenge of the experimental design
- [ ] Hosted Linux x86 and Arm, macOS, Windows, independent oracle and CLI
- [ ] Verify cold data with mincore and process disk accounting
- [ ] Validate Qwen, full Phi-4 Mini and untuned SmolLM2 on CPU
- [ ] Challenge results with Neon and rerun any affected controls

Compare the cost to resume one greedy step at four decoder workers. Hold model and runtime metadata warm, require exact cache bytes and finite, bit-identical logits. Check both single-file and four-shard v0.8.0 PB01, LG01 eager and progressive, raw file and resident raw. Separate reset and template import from timed payload load. Treat OS cache eviction and physical device cache as distinct. Do not change defaults or publish a release.
