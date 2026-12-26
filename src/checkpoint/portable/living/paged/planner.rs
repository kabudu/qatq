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
}
impl Grid {
    fn end(&self, pos: u64, tokens: u64) -> u64 {
        let next = self
            .cuts
            .get(self.cuts.partition_point(|&x| x <= pos))
            .copied()
            .unwrap_or(tokens);
        if self.baseline && pos == 0 && !self.cuts.is_empty() {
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
                count += if self.baseline && start == 0 && !self.cuts.is_empty() {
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
        let mut grids = vec![Grid {
            cuts: if prefix > 0 {
                vec![prefix as u64]
            } else {
                vec![]
            },
            step: tile_rows(s.stride, s.tokens, prefix),
            baseline: true,
        }];
        if grids[0].count(s) > MAX_TILES as u64 {
            return Err("baseline exceeds tile limit".into());
        }
        let mut add = |mut cuts: Vec<u64>| {
            cuts.retain(|&x| x > 0 && x < s.tokens);
            cuts.sort_unstable();
            cuts.dedup();
            let g = Grid {
                cuts,
                step: max,
                baseline: false,
            };
            if grids.len() < MAX_GRIDS && !grids.contains(&g) && g.count(s) <= MAX_TILES as u64 {
                grids.push(g);
            }
        };
        add(vec![]);
        add(vec![prefix as u64]);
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
        add(req.iter().flat_map(|r| [r.start, r.end]).collect());
        let mut envelope = vec![];
        if let Some(end) = req.iter().filter(|r| r.start == 0).map(|r| r.end).max() {
            envelope.push(end);
        }
        if let Some(start) = req
            .iter()
            .filter(|r| r.end == s.tokens)
            .map(|r| r.start)
            .min()
        {
            envelope.push(start);
        }
        add(envelope.clone());
        let mut cumulative = vec![];
        for r in req {
            cumulative.extend([r.start, r.end]);
            add(cumulative.clone());
            add(vec![r.start, r.end]);
            let mut combined = envelope.clone();
            combined.extend([r.start, r.end]);
            add(combined);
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
                let weight = u128::from(self.profile.full_weight)
                    + self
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
                cost += weight * (t.len + t.bytes.len() + inflate + 4096) as u128;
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
    /// The budget is the smaller of max_bytes and the actual pack size.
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
        let budget = base.bytes.min(max_bytes.unwrap_or(u64::MAX));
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
        let output = publish_checked(
            out,
            shape.clone(),
            |w| {
                let actual = search.measure(&mut file, grid, |t| w.push(t, false))?;
                if actual != expected {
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
        )?;
        Ok(PlanReceipt {
            output,
            baseline_bytes,
            budget_bytes: budget,
            candidates: grids.len(),
            baseline_selected: grid.baseline,
            cuts: grid.cuts.clone(),
            max_rows: grid.step,
            baseline_cost,
            selected_cost: expected.cost.to_string(),
        })
    }
}
