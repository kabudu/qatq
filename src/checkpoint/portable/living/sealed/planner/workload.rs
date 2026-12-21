//! Offline token requests. No observations of live access or inference.
use super::*;
use std::ops::Range;

impl Sealed {
    /// Read a non-empty half-open token window from a zero-based K,V stream.
    /// Verify both hashes of every overlapping record before returning any bytes.
    /// Untouched records are not verified. The stream must fit the 64 MiB limit.
    pub fn read_window(&self, stream: usize, tokens: Range<usize>) -> Fallible<Vec<u8>> {
        let s = self.streams.get(stream).ok_or("unknown stream")?;
        if tokens.is_empty() || tokens.end > self.tokens || self.size > LIMIT {
            return Err("invalid token window".into());
        }
        let stride = self.size / self.tokens;
        let start = tokens.start * stride;
        let end = tokens.end * stride;
        if start == 0 && end == self.size {
            return self.read_stream(stream);
        }
        let (mut pos, mut offset, mut first) = (0, s.start, 0);
        for r in &s.records {
            if pos + r.raw > start {
                break;
            }
            pos += r.raw;
            offset += r.len as u64;
            first += 1;
        }
        let (mut len, mut raw, mut last) = (0, 0, first);
        for r in &s.records[first..] {
            len += r.len;
            raw += r.raw;
            last += 1;
            if pos + raw >= end {
                break;
            }
        }
        let data = self.payload_at(offset, len)?;
        let mut bytes = self.decode_records(&s.records[first..last], &mut data.as_slice(), raw)?;
        bytes.copy_within(start - pos..end - pos, 0);
        bytes.truncate(end - start);
        Ok(bytes)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    full_weight: u32,
    requests: Vec<Request>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    stream: Option<usize>,
    start: usize,
    end: usize,
    weight: u32,
}
impl Profile {
    pub(super) fn load(path: &Path, s: &Sealed) -> Fallible<Self> {
        let w: Self =
            serde_json::from_slice(&read_bounded(path, 65536)?).map_err(|e| e.to_string())?;
        if w.requests.len() > 256
            || (w.requests.is_empty() && w.full_weight == 0)
            || w.requests.iter().any(|r| {
                r.start >= r.end
                    || r.end > s.tokens
                    || r.weight == 0
                    || r.stream.is_some_and(|i| i >= s.streams.len())
            })
        {
            return Err("expected <=256 valid nonempty token windows and positive weights".into());
        }
        Ok(w)
    }
    fn weight(&self, stream: usize, rows: &Range<usize>) -> u64 {
        u64::from(self.full_weight)
            + self
                .requests
                .iter()
                .filter(|r| {
                    r.stream.is_none_or(|i| i == stream) && r.start < rows.end && r.end > rows.start
                })
                .map(|r| u64::from(r.weight))
                .sum::<u64>()
    }
}

struct Piece {
    stream: usize,
    rows: Range<usize>,
    tile: TilePlan,
    weight: u64,
    retained: bool,
}

struct Layout {
    pieces: Vec<Piece>,
    bytes: usize,
}
impl Layout {
    fn cost(&self) -> u128 {
        self.pieces
            .iter()
            .map(|p| u128::from(p.weight) * u128::from(p.tile.chosen().ns))
            .sum()
    }
    fn spend(&mut self, cap: usize) {
        let mut upgrades = vec![];
        for (i, p) in self.pieces.iter().enumerate() {
            let old = p.tile.chosen();
            for (j, c) in p.tile.choices.iter().enumerate() {
                if p.weight > 0 && c.ns < old.ns && c.bytes.len() > old.bytes.len() {
                    let gain = (old.ns - c.ns) as f64 * p.weight as f64
                        / (c.bytes.len() - old.bytes.len()) as f64;
                    upgrades.push((gain, i, j));
                }
            }
        }
        upgrades.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut upgraded = vec![false; self.pieces.len()];
        for (_, i, j) in upgrades {
            if upgraded[i] {
                continue;
            }
            let t = &mut self.pieces[i].tile;
            let next = &t.choices[j];
            let bytes = self.bytes - t.chosen().bytes.len() + next.bytes.len();
            if next.ns < t.chosen().ns && bytes <= cap {
                upgraded[i] = true;
                t.selected = j;
                self.bytes = bytes;
            }
        }
    }
    fn publish(&self, g: &Geometry, path: &Path, id: &str) -> Fallible<String> {
        let meta = serde_json::to_vec(g).map_err(|e| e.to_string())?;
        let mut index = MAGIC.to_vec();
        index.extend((meta.len() as u32).to_le_bytes());
        index.extend((self.pieces.len() as u32).to_le_bytes());
        index.extend(meta);
        for p in &self.pieces {
            let data = &p.tile.chosen().bytes;
            index.extend((p.rows.len() as u32).to_le_bytes());
            index.extend((data.len() as u32).to_le_bytes());
            index.extend(Sha256::digest(data));
            index.extend(p.tile.hash);
        }
        let pin = digest(&index);
        write_staged(path, false, |f| {
            f.write_all(&index).map_err(err)?;
            for p in &self.pieces {
                f.write_all(&p.tile.chosen().bytes).map_err(err)?
            }
            let actual = Sealed::from_file(f.try_clone().map_err(err)?, &pin, None)?;
            if actual.content_id()? != id || f.metadata().map_err(err)?.len() != self.bytes as u64 {
                return Err("invalid staged layout".into());
            }
            f.sync_all().map_err(err)
        })?;
        Ok(pin)
    }
}

// All streams must share row boundaries for old LP01 readers. Consider a
// second complete layout, merging old cuts between requested endpoints.
// Probe high-byte entropy on the first K stream for abrupt distribution
// changes. Only actual encoded sizes and verified timings decide acceptance.
fn boundaries(w: &Profile, s: &Sealed, input: &Input, stride: usize) -> Vec<usize> {
    let mut ends = vec![s.tokens];
    for r in &w.requests {
        ends.extend([r.start, r.end])
    }
    let max = TILE / stride;
    let mut prior = None::<f64>;
    let mut changes = Vec::new();
    let sample: Vec<_> = input
        .records
        .iter()
        .take(s.streams[0].records.len())
        .flat_map(|(raw, _)| raw.iter().copied())
        .collect();
    let step = 16.max(s.tokens.div_ceil(512));
    for (i, block) in sample.chunks_exact(step * stride).enumerate() {
        let mut counts = [0usize; 256];
        for pair in block.chunks_exact(2) {
            counts[pair[1] as usize] += 1
        }
        let entropy = counts
            .into_iter()
            .filter(|&x| x > 0)
            .map(|x| {
                let p = x as f64 / (block.len() / 2) as f64;
                -p * p.log2()
            })
            .sum::<f64>();
        if let Some(old) = prior
            && (entropy - old).abs() > 1.5
        {
            changes.push(i * step)
        }
        prior = Some(entropy);
    }
    ends.extend(changes);
    ends.sort_unstable();
    ends.dedup();
    let mut cuts = vec![0];
    for end in ends {
        let mut pos = *cuts.last().unwrap();
        while end - pos > max {
            pos += max;
            cuts.push(pos)
        }
        if end > pos {
            cuts.push(end)
        }
    }
    cuts
}

fn adaptive(
    s: &Sealed,
    w: &Profile,
    input: &Input,
    meta: usize,
    stride: usize,
) -> Fallible<Option<Layout>> {
    let cuts = boundaries(w, s, input, stride);
    let count = s.streams[0].records.len();
    if (cuts.len() - 1) * s.streams.len() > 4096
        || cuts
            .windows(2)
            .map(|r| (r[1] - r[0]) * stride)
            .eq(s.streams[0].records.iter().map(|r| r.raw))
    {
        return Ok(None);
    }
    let mut context = zstd::zstd_safe::CCtx::try_create().ok_or("encoder allocation failed")?;
    let mut bytes = 16 + meta;
    let mut pieces = vec![];
    for (stream, records) in input.records.chunks_exact(count).enumerate() {
        let data: Vec<_> = records
            .iter()
            .flat_map(|(raw, _)| raw.iter().copied())
            .collect();
        for pair in cuts.windows(2) {
            let rows = pair[0]..pair[1];
            let raw = &data[rows.start * stride..rows.end * stride];
            let tile = TilePlan::measure(
                raw,
                encode(raw, &input.geometry)?,
                &input.geometry,
                None,
                None,
                &mut context,
            )?;
            bytes += ENTRY + tile.chosen().bytes.len();
            pieces.push(Piece {
                stream,
                weight: w.weight(stream, &rows),
                rows,
                tile,
                retained: false,
            });
        }
    }
    Ok(Some(Layout { pieces, bytes }))
}

impl Layout {
    fn full(&self) -> u128 {
        self.pieces
            .iter()
            .map(|p| u128::from(p.tile.chosen().ns))
            .sum()
    }
}

pub(super) fn run(
    s: &Sealed,
    path: Option<&Path>,
    profile: &Path,
    percent: usize,
) -> Fallible<Value> {
    if percent > 100 {
        return Err("expected 0..100 percent".into());
    }
    let w = Profile::load(profile, s)?;
    let input = Input::load(s)?;
    let g = &input.geometry;
    let stride = g.check()?;
    let meta = serde_json::to_vec(g).map_err(|e| e.to_string())?.len();
    if meta > MAX_GEOMETRY {
        return Err("oversized geometry".into());
    }
    let alternative = adaptive(s, &w, &input, meta, stride)?;
    let mut h = identity(g, s.tokens)?;
    let mut context = zstd::zstd_safe::CCtx::try_create().ok_or("encoder allocation failed")?;
    let mut pieces = vec![];
    let mut bytes = 16 + meta;
    let count = s.streams[0].records.len();
    let mut start = 0;
    for (i, (raw, encoded)) in input.records.into_iter().enumerate() {
        let stream = i / count;
        if i % count == 0 {
            start = 0
        }
        let rows = start..start + raw.len() / stride;
        start = rows.end;
        h.update(&raw);
        let tile = TilePlan::measure(&raw, encoded, g, None, None, &mut context)?;
        bytes += ENTRY + tile.chosen().bytes.len();
        pieces.push(Piece {
            stream,
            weight: w.weight(stream, &rows),
            rows,
            tile,
            retained: true,
        });
    }
    let id = crate::checkpoint::hex_digest(&h.finalize());
    let fixed = Layout { pieces, bytes };
    let original_full = fixed
        .pieces
        .iter()
        .map(|p| u128::from(p.tile.choices[0].ns))
        .sum::<u128>();
    let original_cost = fixed
        .pieces
        .iter()
        .map(|p| u128::from(p.weight) * u128::from(p.tile.choices[0].ns))
        .sum::<u128>();
    let minimum = alternative.as_ref().map_or(bytes, |a| bytes.min(a.bytes));
    let cap = minimum + (minimum as u64 * percent as u64 / 100) as usize;
    let mut source = Layout {
        pieces: vec![],
        bytes: 16 + meta,
    };
    for p in &fixed.pieces {
        let old = &p.tile.choices[0];
        source.bytes += ENTRY + old.bytes.len();
        source.pieces.push(Piece {
            stream: p.stream,
            rows: p.rows.clone(),
            weight: p.weight,
            retained: true,
            tile: TilePlan {
                raw: p.tile.raw,
                hash: p.tile.hash,
                selected: 0,
                choices: vec![Choice {
                    bytes: old.bytes.clone(),
                    ns: old.ns,
                }],
            },
        });
    }
    let mut selected = None;
    for mut candidate in [source, fixed].into_iter().chain(alternative) {
        if candidate.bytes > cap {
            continue;
        }
        candidate.spend(cap);
        // Prefer layouts meeting the estimated full-restore guard. The byte
        // limit remains binding when every feasible candidate exceeds it.
        let rank = |a: &Layout| (a.full() * 100 > original_full * 103, a.cost(), a.bytes);
        if selected
            .as_ref()
            .is_none_or(|old| rank(&candidate) < rank(old))
        {
            selected = Some(candidate);
        }
    }
    let selected = selected.ok_or("no feasible layout")?;
    let mut report = json!({"format":"LP01","content_id":id,"input_bytes":input.bytes,
        "smallest_tested_bytes":minimum,"budget_bytes":cap,"selected_bytes":selected.bytes,
        "tiles":selected.pieces.len(),"unchanged_tiles":selected.pieces.iter().filter(|p|p.retained&&p.tile.selected==0).count(),
        "streams":s.streams.len(),"weighted_tile_ns":selected.cost().to_string(),"input_weighted_tile_ns":original_cost.to_string(),
        "estimated_full_guard_met":selected.full()*100<=original_full*103,
        "adaptive":!selected.pieces[0].retained});
    if let Some(out) = path {
        report["pin"] = json!(selected.publish(g, out, &id)?)
    }
    Ok(report)
}
