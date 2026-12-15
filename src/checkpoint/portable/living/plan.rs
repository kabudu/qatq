use super::*;
use std::time::Instant;

/// Unlimited by default. Limits apply to newly supplied tensors, excluding
/// inherited prefixes, file I/O, scheduling, index storage and codec internals.
#[derive(Debug, Default, Clone, Copy)]
pub struct Policy {
    /// Per-tile proportional share of this hot verified decode budget.
    /// No slack transfers between tiles. Cross-layer trials are disabled
    /// under a timing budget because they require reading a second stream.
    pub max_decode_ns: Option<u64>,
    /// Estimated per-tile buffer allowance, excluding allocator and Zstd context.
    pub max_tile_work: Option<usize>,
}
#[derive(Debug, Default)]
pub struct Plan {
    pub counts: [usize; 10],
    pub payload_bytes: u64,
    pub estimated_decode_ns: u64,
    pub trials: usize,
    pub rejected: usize,
    pub disabled_anchors: usize,
}
impl Policy {
    pub(super) fn select(
        &self,
        raw: &[u8],
        g: &Geometry,
        anchor: Option<&[u8]>,
        total: u64,
        p: &mut Plan,
    ) -> Fallible<Vec<u8>> {
        let expected = digest(raw);
        let mut best: Option<(Vec<u8>, u64)> = None;
        for tag in 0..=9 {
            if tag == 5 && (anchor.is_none() || self.max_decode_ns.is_some()) {
                p.disabled_anchors += 1;
                continue;
            }
            p.trials += 1;
            let work = if tag == 0 {
                3
            } else if tag == 5 {
                9
            } else {
                6
            };
            if self
                .max_tile_work
                .is_some_and(|limit| limit < work * (raw.len() + 1))
            {
                p.rejected += 1;
                continue;
            }
            let candidate = codec::trial(raw, tag, g, anchor)?;
            if candidate.len() > raw.len() + 1 {
                p.rejected += 1;
                continue;
            }
            // A larger or tied candidate cannot displace an eligible lower tag.
            if best
                .as_ref()
                .is_some_and(|(b, _)| b.len() <= candidate.len())
            {
                continue;
            }
            let encoded = digest(&candidate);
            let mut times = [0; 3];
            for t in &mut times {
                let start = Instant::now();
                if digest(&candidate) != encoded {
                    return Err("encoded trial mismatch".into());
                }
                let bytes = codec::decode(&candidate, raw.len(), g, anchor)?;
                if digest(&bytes) != expected {
                    return Err("decode trial mismatch".into());
                }
                *t = u64::try_from(start.elapsed().as_nanos())
                    .unwrap_or(u64::MAX)
                    .max(1);
                if bytes != raw {
                    return Err("non-exact trial".into());
                }
            }
            times.sort_unstable();
            let ns = times[1];
            if self.max_decode_ns.is_some_and(|limit| {
                u128::from(ns) * u128::from(total) > u128::from(limit) * raw.len() as u128
            }) {
                p.rejected += 1;
                continue;
            }
            if best.as_ref().is_none_or(|(b, _)| candidate.len() < b.len()) {
                best = Some((candidate, ns))
            }
        }
        let (data, ns) = best.ok_or("no eligible tile encoding")?;
        p.counts[data[0] as usize] += 1;
        p.estimated_decode_ns = p.estimated_decode_ns.saturating_add(ns);
        p.payload_bytes += data.len() as u64;
        Ok(data)
    }
}
