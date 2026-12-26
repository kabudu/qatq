//! Offline grid search. All candidates use the existing PX01 tags and writer.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const MAX_GRIDS: usize = 12;
/// Offline frequency hints. All streams share the selected grid.
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    pub full_weight: u32,
    pub requests: Vec<WindowRequest>,
}
/// Half-open token range. Omit stream to request all K/V streams.
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct WindowRequest {
    pub stream: Option<usize>,
    pub start: u64,
    pub end: u64,
    pub weight: u32,
}
#[derive(Serialize, Debug)]
pub struct PlanReceipt {
    #[serde(flatten)]
    pub output: Receipt,
    pub baseline_bytes: u64,
    pub budget_bytes: u64,
    pub candidates: usize,
    pub baseline_selected: bool,
    pub cuts: Vec<u64>,
    pub max_rows: usize,
    pub baseline_cost: String,
    pub selected_cost: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Grid {
    cuts: Vec<u64>,
    step: usize,
    baseline: bool,
    reference_grid: bool,
}
impl Grid {
    fn end(&self, pos: u64, tokens: u64) -> u64 {
        let next = self
            .cuts
            .get(self.cuts.partition_point(|&x| x <= pos))
            .copied()
            .unwrap_or(tokens);
        if self.reference_grid && pos == 0 && !self.cuts.is_empty() {
            next
        } else {
            next.min(pos + self.step as u64)
        }
    }
    fn count(&self, s: &Shape) -> u64 {
        let mut start = 0;
        let mut count = 0;
        for end in self.cuts.iter().copied().chain([s.tokens]) {
            if end > start {
                count += if self.reference_grid && start == 0 && !self.cuts.is_empty() {
                    1
                } else {
                    (end - start).div_ceil(self.step as u64)
                };
            }
            start = end;
        }
        count * (s.rows / s.tokens)
    }
}
impl Workload {
    fn grids(&self, s: &Shape, prefix: usize) -> Fallible<Vec<Grid>> {
        let max = BLOCK / s.stride;
        if prefix > max
            || prefix as u64 > s.tokens
            || self.requests.len() > 32
            || (self.full_weight == 0 && self.requests.is_empty())
            || self.requests.iter().any(|r| {
                r.start >= r.end
                    || r.end > s.tokens
                    || r.weight == 0
                    || r.stream.is_some_and(|i| i >= s.geometry.layers.len() * 2)
            })
        {
            return Err("invalid workload or prefix (maximum 32 positive-weight windows)".into());
        }
        let step = tile_rows(s.stride, s.tokens, prefix);
        let mut grids = vec![Grid {
            cuts: if prefix > 0 && (prefix as u64 != s.tokens || prefix > step) {
                vec![prefix as u64]
            } else {
                vec![]
            },
            step,
            baseline: true,
            reference_grid: prefix > step,
        }];
        if grids[0].count(s) > MAX_TILES as u64 {
            return Err("baseline exceeds tile limit".into());
        }
        // Limit extra work to 4 GiB of candidate reads or one alternative
        // for larger inputs. Baseline and final replay are always separate.
        let limit = 1 + ((4u64 << 30) / s.bytes()).clamp(1, (MAX_GRIDS - 1) as u64) as usize;
        // Try the existing grid with the alternate high-plane strategy too.
        if limit >= 5 {
            let mut reference = grids[0].clone();
            reference.baseline = false;
            grids.push(reference);
        }
        let mut add = |mut cuts: Vec<u64>| {
            cuts.retain(|&x| x > 0 && x < s.tokens);
            cuts.sort_unstable();
            cuts.dedup();
            let g = Grid {
                cuts,
                step: max,
                baseline: false,
                reference_grid: false,
            };
            if grids.len() < limit && !grids.contains(&g) && g.count(s) <= MAX_TILES as u64 {
                grids.push(g);
            }
        };
        // Try the complete set and the envelope of nested requests first.
        let mut req: Vec<_> = self.requests.iter().collect();
        req.sort_by_key(|r| {
            std::cmp::Reverse(
                u64::from(r.weight)
                    * if r.stream.is_some() {
                        1
                    } else {
                        s.rows / s.tokens
                    },
            )
        });
        let all: Vec<_> = req.iter().flat_map(|r| [r.start, r.end]).collect();
        let mut envelope = vec![];
        if let Some(end) = req
            .iter()
            .filter(|r| r.start == 0 && r.end < s.tokens)
            .map(|r| r.end)
            .max()
        {
            envelope.push(end);
        }
        if let Some(start) = req
            .iter()
            .filter(|r| r.end == s.tokens && r.start > 0)
            .map(|r| r.start)
            .min()
        {
            envelope.push(start);
        }
        // With only one alternative, prefer a less fragmented envelope.
        // For interior-only traffic isolate the most heavily weighted request.
        if limit == 2 {
            if envelope.is_empty()
                && let Some(r) = req.first()
            {
                envelope.extend([r.start, r.end]);
            }
            add(envelope.clone());
        }
        add(all.clone());
        add(vec![]);
        add(envelope.clone());
        add(vec![prefix as u64]);
        let mut anchored = all;
        anchored.push(prefix as u64);
        add(anchored);
        // Spread the remaining candidate slots across all weight ranks.
        // Every request contributes to every score even if cuts are limited.
        for n in 1..=6 {
            let count = (req.len() * n).div_ceil(6);
            let mut cuts = vec![prefix as u64];
            cuts.extend(req.iter().take(count).flat_map(|r| [r.start, r.end]));
            add(cuts);
        }
        for r in req {
            let mut combined = envelope.clone();
            combined.extend([r.start, r.end]);
            add(combined);
            add(vec![r.start, r.end]);
        }
        Ok(grids)
    }
}
#[derive(Debug, PartialEq)]
struct Measurement {
    bytes: u64,
    cost: u128,
    raw: Hash,
    sequence: Hash,
}
struct Search<'a> {
    shape: &'a Shape,
    profile: &'a Workload,
    jobs: usize,
    meta: usize,
}
impl Search<'_> {
    fn measure(
        &self,
        file: &mut File,
        grid: &Grid,
        mut emit: impl FnMut(Tile) -> Fallible<()>,
    ) -> Fallible<Measurement> {
        use zstd::zstd_safe::{CParameter, Strategy};
        let s = self.shape;
        let count = grid.count(s);
        let mut bytes = 16
            + (self.meta + TRAILER) as u64
            + count * ENTRY as u64
            + count.div_ceil(PAGE as u64) * DESC as u64;
        let mut cost = 0u128;
        let mut raw = Sha256::new();
        let mut sequence = Sha256::new();
        let mut row = 0;
        let mut index = 0u64;
        let mut consumed = 0;
        file.rewind().map_err(err)?;
        ordered(
            self.jobs,
            || {
                if row == s.rows {
                    return Ok(None);
                }
                let pos = row % s.tokens;
                let n = (grid.end(pos, s.tokens) - pos) as usize;
                s.check_tile(row, n)?;
                let mut data = vec![0; n * s.stride];
                file.read_exact(&mut data).map_err(err)?;
                raw.update(&data);
                row += n as u64;
                Ok(Some((data, grid.baseline)))
            },
            |(data, original), ctx: &mut Option<zstd::bulk::Compressor<'static>>, ()| {
                if original {
                    return Tile::encode(&data);
                }
                if ctx.is_none() {
                    let mut c = zstd::bulk::Compressor::new(1).map_err(err)?;
                    c.set_parameter(CParameter::Strategy(Strategy::ZSTD_fast))
                        .map_err(err)?;
                    c.set_parameter(CParameter::MinMatch(7)).map_err(err)?;
                    *ctx = Some(c);
                }
                Tile::encode_with(&data, ctx.as_mut())
            },
            |t| {
                let start = consumed % s.tokens;
                let end = start + (t.len / s.stride) as u64;
                let stream = (consumed / s.tokens) as usize;
                let full = u128::from(self.profile.full_weight);
                let weight = self
                    .profile
                    .requests
                    .iter()
                    .filter(|r| {
                        r.stream.is_none_or(|i| i == stream) && r.start < end && r.end > start
                    })
                    .map(|r| u128::from(r.weight))
                    .sum::<u128>();
                let inflate = match t.bytes[0] {
                    0 => 0,
                    2 => t.len / 2,
                    _ => t.len,
                };
                // A work estimate, not nanoseconds. Both hashes, inflation and
                // a fixed per-record allowance for I/O and decoder setup.
                let work = (t.len + t.bytes.len() + inflate) as u128;
                cost += weight * (work + 4096) + full * (work + 512);
                bytes += t.bytes.len() as u64;
                sequence.update(index.to_le_bytes());
                sequence.update((t.len as u64).to_le_bytes());
                sequence.update(t.encoded);
                sequence.update(t.raw);
                consumed += end - start;
                index += 1;
                emit(t)
            },
        )?;
        if file.metadata().map_err(err)?.len() != s.bytes() || index != count || consumed != s.rows
        {
            return Err("planner input or coverage changed".into());
        }
        Ok(Measurement {
            bytes,
            cost,
            raw: raw.finalize().into(),
            sequence: sequence.finalize().into(),
        })
    }
}
impl Paged {
    /// Plan and atomically publish a PX01 file from immutable raw data.
    /// Without a byte limit, the actual pack size is the hard ceiling.
    /// A caller-supplied ceiling can explicitly allow larger or smaller files.
    pub fn plan(
        input: &Path,
        out: &Path,
        g: Geometry,
        profile: &Workload,
        prefix: usize,
        jobs: usize,
        max_bytes: Option<u64>,
    ) -> Fallible<PlanReceipt> {
        let mut file = open_regular(input).map_err(err)?;
        let bytes = file.metadata().map_err(err)?.len();
        let stride = g.check()?;
        let tokens = bytes / stride as u64 / (2 * g.layers.len()) as u64;
        let shape = Shape::new(g, tokens)?;
        if bytes != shape.bytes() || max_bytes == Some(0) {
            return Err("invalid raw size or budget".into());
        }
        let meta = serde_json::to_vec(&shape.geometry)
            .map_err(|e| e.to_string())?
            .len();
        if meta > 16384 {
            return Err("oversized geometry".into());
        }
        let grids = profile.grids(&shape, prefix)?;
        let search = Search {
            shape: &shape,
            profile,
            jobs,
            meta,
        };
        let base = search.measure(&mut file, &grids[0], |_| Ok(()))?;
        let budget = max_bytes.unwrap_or(base.bytes);
        let baseline_bytes = base.bytes;
        let baseline_cost = base.cost.to_string();
        let digest = base.raw;
        let mut best = (base.bytes <= budget).then_some((&grids[0], base));
        for g in &grids[1..] {
            let m = search.measure(&mut file, g, |_| Ok(()))?;
            if m.raw != digest {
                return Err("planner input changed".into());
            }
            if m.bytes <= budget
                && best
                    .as_ref()
                    .is_none_or(|(_, old)| (m.cost, m.bytes) < (old.cost, old.bytes))
            {
                best = Some((g, m));
            }
        }
        let (grid, expected) = best.ok_or("no candidate fits byte budget")?;
        let output = search.replay(&mut file, out, grid, &expected, budget)?;
        Ok(PlanReceipt {
            output,
            baseline_bytes,
            budget_bytes: budget,
            candidates: grids.len(),
            baseline_selected: grid.baseline,
            cuts: grid.cuts.clone(),
            max_rows: if grid.reference_grid {
                prefix
            } else {
                grid.step
            },
            baseline_cost,
            selected_cost: expected.cost.to_string(),
        })
    }
}

impl Search<'_> {
    fn replay(
        &self,
        file: &mut File,
        out: &Path,
        grid: &Grid,
        expected: &Measurement,
        budget: u64,
    ) -> Fallible<Receipt> {
        publish_checked(
            out,
            self.shape.clone(),
            |w| {
                let actual = self.measure(file, grid, |t| w.push(t, false))?;
                if &actual != expected {
                    return Err("planner replay mismatch".into());
                }
                Ok(())
            },
            |receipt| {
                if receipt.file_bytes != expected.bytes || receipt.file_bytes > budget {
                    return Err("planner size mismatch".into());
                }
                Ok(())
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_inputs_prioritize_the_outer_windows() {
        let shape = Shape::new(
            serde_json::from_str(&format!(
                r#"{{"identity":"{}","layers":[0],"heads":[0],"width":4,"dtype":"F16"}}"#,
                "0".repeat(64)
            ))
            .unwrap(),
            (1 << 27) + 1,
        )
        .unwrap();
        let profile = Workload {
            full_weight: 1,
            requests: vec![
                WindowRequest {
                    stream: None,
                    start: 0,
                    end: shape.tokens,
                    weight: 1,
                },
                WindowRequest {
                    stream: None,
                    start: 10,
                    end: 15,
                    weight: 1,
                },
                WindowRequest {
                    stream: None,
                    start: 0,
                    end: 8,
                    weight: 2,
                },
                WindowRequest {
                    stream: None,
                    start: shape.tokens - 32,
                    end: shape.tokens,
                    weight: 4,
                },
            ],
        };
        let grids = profile.grids(&shape, 8).unwrap();
        assert_eq!(grids.len(), 2);
        assert_eq!(grids[1].cuts, vec![8, shape.tokens - 32]);
    }
    #[test]
    fn fast_reference_grid_is_not_measured_twice() {
        let shape = Shape::new(
            serde_json::from_str(&format!(
                r#"{{"identity":"{}","layers":[0],"heads":[0],"width":1024,"dtype":"F16"}}"#,
                "0".repeat(64)
            ))
            .unwrap(),
            163,
        )
        .unwrap();
        let profile = Workload {
            full_weight: 1,
            requests: vec![],
        };
        let grids = profile.grids(&shape, 8).unwrap();
        assert_eq!(
            grids
                .iter()
                .filter(|g| !g.baseline && g.cuts == [8])
                .count(),
            1
        );
        assert_eq!(grids[0].count(&shape), 6);
        assert_eq!(grids[1].count(&shape), 6);
    }
    #[test]
    fn replay_fails_closed_on_same_length_changes_and_size_mismatch() {
        let dir = std::env::temp_dir().join(format!("qatq-plan-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&dir).unwrap();
        let input = dir.join("raw");
        let output = dir.join("result");
        let shape = Shape::new(
            serde_json::from_str(&format!(
                r#"{{"identity":"{}","layers":[0],"heads":[0],"width":4,"dtype":"F16"}}"#,
                "0".repeat(64)
            ))
            .unwrap(),
            512,
        )
        .unwrap();
        let profile = Workload {
            full_weight: 1,
            requests: vec![],
        };
        let search = Search {
            shape: &shape,
            profile: &profile,
            jobs: 2,
            meta: serde_json::to_vec(&shape.geometry).unwrap().len(),
        };
        let grid = &profile.grids(&shape, 8).unwrap()[1];
        std::fs::write(&input, [1; 8192]).unwrap();
        let mut file = open_regular(&input).unwrap();
        let mut m = search.measure(&mut file, grid, |_| Ok(())).unwrap();
        std::fs::write(&input, [2; 8192]).unwrap();
        assert_eq!(
            search
                .replay(&mut file, &output, grid, &m, m.bytes)
                .unwrap_err(),
            "planner replay mismatch"
        );
        assert!(!output.exists());
        std::fs::write(&input, [1; 8192]).unwrap();
        m.sequence[0] ^= 1;
        assert!(
            search
                .replay(&mut file, &output, grid, &m, m.bytes)
                .is_err()
        );
        m.sequence[0] ^= 1;
        assert_eq!(
            search
                .replay(&mut file, &output, grid, &m, m.bytes - 1)
                .unwrap_err(),
            "planner size mismatch"
        );
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(
            search
                .replay(&mut file, &output, grid, &m, m.bytes)
                .unwrap()
                .file_bytes,
            m.bytes
        );
        drop(file);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
