//! Analyse a single missing interval in the archive payload.

use super::{
    ARCHIVE_MAGIC, ArchiveError, BTreeMap, Entry, PAGE_BLOCKS, Payload, Range, RangeArchive,
    RangeRead,
};
use serde::Serialize;

const PAYLOAD_START: u64 = ARCHIVE_MAGIC.len() as u64;

/// Predicted recovery of a selection from a single contiguous payload erasure.
/// The archive header, trusted companion index and parity must remain available.
/// This report authenticates metadata and does not check live payload health.
#[derive(Debug, Serialize)]
#[non_exhaustive]
pub struct RecoveryReport {
    /// Number of logical blocks covered by the selection.
    pub selected_blocks: usize,
    /// Number of distinct encoded objects required, including independent bases.
    pub dependencies: usize,
    /// Number of those objects covered by a parity stripe.
    pub protected_dependencies: usize,
    /// Size of the hypothetical missing range in bytes.
    pub gap_bytes: u64,
    /// Number of byte offsets at which this gap fits entirely in the payload.
    pub possible_starts: u64,
    /// Number of those offsets where at least one selected block would fail.
    pub unrecoverable_starts: u64,
    /// Lowest failing start offset for the requested gap size.
    pub first_unrecoverable_start: Option<u64>,
    /// Largest gap size guaranteed recoverable at every possible offset.
    pub guaranteed_gap_bytes: u64,
    /// A smallest gap that would prevent a full restore of the selection.
    pub shortest_failure: Option<RecoveryFailure>,
}

/// A minimal counterexample to recovery of a checkpoint selection.
#[derive(Debug, Serialize)]
#[non_exhaustive]
pub struct RecoveryFailure {
    /// Half-open byte range of the simulated erasure.
    pub gap: Range<u64>,
    /// Encoded byte range of the required object that would be lost.
    pub dependency: Range<u64>,
    /// Second member of the same stripe hit by the erasure, if protected.
    pub conflicting_member: Option<Range<u64>>,
    /// Selected logical blocks using this required object.
    pub blocks_using_dependency: usize,
}

impl<I: RangeRead, A: RangeRead> RangeArchive<I, A> {
    /// Analyse an entire snapshot or a nonempty half-open block range.
    ///
    /// # Errors
    /// Returns an error for invalid selections or gap sizes, unavailable index
    /// pages, or malformed or unauthenticated recovery metadata.
    pub fn recovery_report(
        &mut self,
        snapshot: &str,
        blocks: Option<Range<usize>>,
        gap_bytes: u64,
    ) -> Result<RecoveryReport, ArchiveError> {
        let id = self.snapshot(snapshot, 0..1)?;
        let blocks = blocks.unwrap_or(0..self.root.snapshots[id].blocks);
        self.snapshot(snapshot, blocks.clone())?;
        let mut selection = Dependencies::default();
        for page in blocks.start / PAGE_BLOCKS..=(blocks.end - 1) / PAGE_BLOCKS {
            let entries = self.page(id, page)?;
            let start = blocks.start.saturating_sub(page * PAGE_BLOCKS);
            let end = (blocks.end - page * PAGE_BLOCKS).min(entries.len());
            for entry in &entries[start..end] {
                selection.add(entry)?;
            }
        }
        Ok(self.analyse(selection, gap_bytes)?)
    }

    /// Analyse the whole blocks intersecting a half-open tensor token range.
    ///
    /// # Errors
    /// Returns an error for an empty selection, invalid gap size, or unavailable,
    /// malformed or unauthenticated recovery metadata.
    pub fn tensor_recovery_report(
        &mut self,
        snapshot: &str,
        tensor: &str,
        tokens: Range<u64>,
        gap_bytes: u64,
    ) -> Result<RecoveryReport, ArchiveError> {
        let id = self.snapshot(snapshot, 0..1)?;
        let pages = self.tensor_pages(id, tensor, &tokens)?;
        let mut selection = Dependencies::default();
        for page in pages {
            for entry in self
                .page(id, page)?
                .iter()
                .filter(|entry| entry.intersects(tensor, &tokens))
            {
                selection.add(entry)?;
            }
        }
        Ok(self.analyse(selection, gap_bytes)?)
    }

    fn analyse(&mut self, selection: Dependencies, gap: u64) -> Result<RecoveryReport, String> {
        if selection.blocks == 0 {
            return Err("no tensor blocks intersect token range".into());
        }
        let size = self.root.payload_end - PAYLOAD_START;
        if gap == 0 || gap > size {
            return Err("gap size must be positive and fit inside the archive payload".into());
        }
        let mut counts = Failures {
            gap,
            last_start: self.root.payload_end - gap,
            ranges: Vec::new(),
            shortest: None,
        };
        let total = selection.objects.len();
        let mut protected = 0;
        let mut by_stripe = BTreeMap::<_, Vec<_>>::new();
        for (payload, blocks) in selection.objects.into_values() {
            if let Some(p) = &payload.protection {
                by_stripe
                    .entry(p.stripe)
                    .or_default()
                    .push((payload, blocks));
                protected += 1;
            } else {
                counts.add(payload.range(), None, blocks);
            }
        }
        for (id, dependencies) in by_stripe {
            let stripe = self.repair_stripe(id)?;
            for (payload, blocks) in dependencies {
                let target = stripe.target(
                    &payload,
                    payload.protection.as_ref().expect("grouped by protection"),
                )?;
                for (i, sibling) in stripe.members.iter().enumerate() {
                    if i != target {
                        counts.add(payload.range(), Some(sibling.range()), blocks);
                    }
                }
            }
        }
        let first = counts.ranges.iter().map(|range| range.start).min();
        Ok(RecoveryReport {
            selected_blocks: selection.blocks,
            dependencies: total,
            protected_dependencies: protected,
            gap_bytes: gap,
            possible_starts: counts.last_start - PAYLOAD_START + 1,
            unrecoverable_starts: covered_bytes(&mut counts.ranges),
            first_unrecoverable_start: first,
            guaranteed_gap_bytes: counts
                .shortest
                .as_ref()
                .map_or(size, |f| f.gap.end - f.gap.start - 1),
            shortest_failure: counts.shortest,
        })
    }
}

#[derive(Default)]
struct Dependencies {
    blocks: usize,
    objects: BTreeMap<u64, (Payload, usize)>,
}

impl Dependencies {
    fn add(&mut self, entry: &Entry) -> Result<(), String> {
        self.blocks += 1;
        for payload in std::iter::once(&entry.object).chain(entry.base.as_ref()) {
            let (previous, count) = self
                .objects
                .entry(payload.offset)
                .or_insert_with(|| (payload.clone(), 0));
            if previous != payload {
                return Err("conflicting archive dependency metadata".into());
            }
            *count += 1;
        }
        Ok(())
    }
}

struct Failures {
    gap: u64,
    last_start: u64,
    ranges: Vec<Range<u64>>,
    shortest: Option<RecoveryFailure>,
}

impl Failures {
    fn add(&mut self, dependency: Range<u64>, peer: Option<Range<u64>>, blocks: usize) {
        // A failure hits the dependency alone if unprotected, or both the
        // dependency and a peer. Pick the nearest byte in each member.
        let (example, last_start, start_limit) = match &peer {
            Some(peer) if peer.start < dependency.start => (
                peer.end - 1..dependency.start + 1,
                dependency.start,
                peer.end,
            ),
            Some(peer) => (
                dependency.end - 1..peer.start + 1,
                peer.start,
                dependency.end,
            ),
            None => (
                dependency.start..dependency.start + 1,
                dependency.start,
                dependency.end,
            ),
        };
        let length = example.end - example.start;
        if self
            .shortest
            .as_ref()
            .is_none_or(|f| (length, example.start) < (f.gap.end - f.gap.start, f.gap.start))
        {
            self.shortest = Some(RecoveryFailure {
                gap: example,
                dependency: dependency.clone(),
                conflicting_member: peer,
                blocks_using_dependency: blocks,
            });
        }
        let start = last_start.saturating_sub(self.gap - 1).max(PAYLOAD_START);
        let end = start_limit.min(self.last_start + 1);
        if start < end {
            self.ranges.push(start..end);
        }
    }
}

fn covered_bytes(ranges: &mut [Range<u64>]) -> u64 {
    ranges.sort_unstable_by_key(|range| (range.start, range.end));
    let mut total = 0;
    let mut end = 0;
    for range in ranges {
        total += range.end.saturating_sub(range.start.max(end));
        end = end.max(range.end);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_intervals_match_a_byte_by_byte_sweep() {
        let payload_end = 38;
        let required = [
            (9..12, None),
            (14..17, Some(25..28)),
            (28..31, Some(25..28)),
            (32..35, Some(35..38)),
        ];
        let overlaps = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
        for gap in 1..=payload_end - PAYLOAD_START {
            let mut counts = Failures {
                gap,
                last_start: payload_end - gap,
                ranges: Vec::new(),
                shortest: None,
            };
            for (dependency, peer) in &required {
                counts.add(dependency.clone(), peer.clone(), 1);
            }
            let failures: Vec<_> = (PAYLOAD_START..=payload_end - gap)
                .filter(|&start| {
                    let missing = start..start + gap;
                    required.iter().any(|(dep, peer)| {
                        overlaps(&missing, dep)
                            && peer.as_ref().is_none_or(|peer| overlaps(&missing, peer))
                    })
                })
                .collect();
            assert_eq!(covered_bytes(&mut counts.ranges), failures.len() as u64);
            assert_eq!(
                counts.ranges.iter().map(|r| r.start).min(),
                failures.first().copied()
            );
            assert_eq!(counts.shortest.unwrap().gap, 9..10);
        }
    }
}
