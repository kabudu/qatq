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
// Limit buffered variants to the original, smallest, fastest and fastest compact candidate per tile.
fn trim(mut tile: TilePlan, retained: bool) -> TilePlan {
    let fastest = tile
        .choices
        .iter()
        .enumerate()
        .min_by_key(|(_, c)| c.ns)
        .map(|(i, _)| i);
    // A raw record may be fastest but too costly. Keep a compressed
    // alternative so the remaining allowance can still buy cheaper decode.
    let compact = tile
        .choices
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.bytes[0] != 0 && c.bytes.len() <= tile.chosen().bytes.len() + tile.raw / 32
        })
        .min_by_key(|(_, c)| c.ns)
        .map(|(i, _)| i);
    let mut choices = Vec::new();
    for (i, c) in tile.choices.into_iter().enumerate() {
        if i == tile.selected || Some(i) == fastest || Some(i) == compact || (retained && i == 0) {
            if i == tile.selected {
                tile.selected = choices.len()
            }
            choices.push(c)
        }
    }
    tile.choices = choices;
    tile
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
// second layout. Preserve existing cuts for window profiles so a new hot
// window cannot increase decoded bytes for an unprofiled request.
// Probe high-byte entropy in each stream for abrupt distribution
// changes. Only actual encoded sizes and verified timings decide acceptance.
fn boundaries(w: &Profile, s: &Sealed, input: &Input, stride: usize) -> Vec<usize> {
    let mut ends = vec![s.tokens];
    if !w.requests.is_empty() {
        let mut pos = 0;
        for r in &s.streams[0].records {
            pos += r.raw / stride;
            ends.push(pos);
        }
    }
    for r in &w.requests {
        ends.extend([r.start, r.end])
    }
    let max = TILE / stride;
    let step = 16.max(s.tokens.div_ceil(512));
    let mut votes = vec![0usize; s.tokens / step];
    for stream in input.records.chunks_exact(s.streams[0].records.len()) {
        let mut prior = None::<f64>;
        let sample: Vec<_> = stream
            .iter()
            .flat_map(|(raw, _)| raw.iter().copied())
            .collect();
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
                votes[i] += 1
            }
            prior = Some(entropy);
        }
    }
    // Only shared changes justify splitting every layer.
    ends.extend(
        votes
            .iter()
            .enumerate()
            .filter(|(_, n)| **n >= s.streams.len().div_ceil(4))
            .map(|(i, _)| i * step),
    );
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
                tile: trim(tile, false),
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

// Compare complete, verified hot decode passes in alternating order. Timing
// individual tiny tiles and adding medians is noisy near the guard boundary.
fn replay(layout: &Layout, g: &Geometry, source: bool) -> Fallible<u128> {
    let start = Instant::now();
    let mut out = Vec::new();
    let mut decoder = None;
    for p in &layout.pieces {
        if p.rows.start == 0 {
            out.clear()
        }
        let c = if source {
            &p.tile.choices[0]
        } else {
            p.tile.chosen()
        };
        std::hint::black_box(tile_digest(&c.bytes));
        let offset = out.len();
        append_tile(&c.bytes, p.tile.raw, g, None, &mut decoder, &mut out)?;
        if tile_digest(&out[offset..]) != p.tile.hash {
            return Err("full replay mismatch".into());
        }
    }
    Ok(start.elapsed().as_nanos().max(1))
}
fn guard_ratios(source: &Layout, alt: &Layout, g: &Geometry) -> Fallible<(f64, f64)> {
    // Rotate through all permutations so each plan precedes and follows
    // the others equally often. Warm each before collecting samples.
    const ORDER: [[usize; 3]; 6] = [
        [0, 1, 2],
        [2, 1, 0],
        [1, 0, 2],
        [2, 0, 1],
        [0, 2, 1],
        [1, 2, 0],
    ];
    let pass = |i| match i {
        0 => replay(source, g, true),
        1 => replay(source, g, false),
        _ => replay(alt, g, false),
    };
    for i in 0..3 {
        pass(i)?;
    }
    let mut ratios = [[0.0; 12]; 2];
    for (i, order) in ORDER.iter().cycle().take(12).enumerate() {
        let mut times = [0; 3];
        for &k in order {
            times[k] = pass(k)?
        }
        for k in 0..2 {
            ratios[k][i] = times[k + 1] as f64 / times[0] as f64
        }
    }
    let [fixed, adaptive] = ratios.map(|mut r| {
        r.sort_by(f64::total_cmp);
        (r[5] + r[6]) * 0.5
    });
    Ok((fixed, adaptive))
}
pub(super) fn run(
    s: &Sealed,
    path: Option<&Path>,
    profile: Option<&Path>,
    percent: usize,
    incremental: bool,
) -> Fallible<Value> {
    if percent > 100 {
        return Err("expected 0..100 percent".into());
    }
    let clock = Instant::now();
    let w = if let Some(path) = profile {
        Profile::load(path, s)?
    } else {
        Profile {
            full_weight: 1,
            requests: vec![],
        }
    };
    let input = Input::load(s)?;
    let g = &input.geometry;
    let stride = g.check()?;
    let meta = serde_json::to_vec(g).map_err(|e| e.to_string())?.len();
    if meta > MAX_GEOMETRY {
        return Err("oversized geometry".into());
    }
    if incremental && w.requests.is_empty() {
        return Err("incremental requires explicit windows".into());
    }
    let alternative = if incremental {
        None
    } else {
        adaptive(s, &w, &input, meta, stride)?
    };
    let mut skipped = 0;
    let mut skipped_tiles = 0;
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
        // LP01 has a common partition across all streams. Freeze it for
        // incremental edits so an unrelated record never needs encoding.
        let tile = if incremental && w.weight(stream, &rows) == u64::from(w.full_weight) {
            skipped += raw.len();
            skipped_tiles += 1;
            TilePlan::measure_variants::<1>(&raw, g, None, vec![encoded])?
        } else {
            TilePlan::measure(&raw, encoded, g, None, None, &mut context)?
        };
        bytes += ENTRY + tile.chosen().bytes.len();
        pieces.push(Piece {
            stream,
            weight: w.weight(stream, &rows),
            rows,
            tile: trim(tile, true),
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
    let before = metrics(&fixed, &w, stride, true);
    let minimum = alternative.as_ref().map_or(bytes, |a| bytes.min(a.bytes));
    let cap = minimum + (minimum as u64 * percent as u64 / 100) as usize;
    let adaptive_min = alternative.as_ref().map(|alt| alt.bytes);
    let mut selected = fixed;
    let original_bytes = 16
        + meta
        + selected
            .pieces
            .iter()
            .map(|p| ENTRY + p.tile.choices[0].bytes.len())
            .sum::<usize>();
    selected.spend(cap);
    let mut alt = alternative.filter(|a| a.bytes <= cap);
    if let Some(a) = &mut alt {
        a.spend(cap)
    }
    let ratios = match alt.as_ref() {
        Some(a) if !w.requests.is_empty() => Some(guard_ratios(&selected, a, g)?),
        _ => None,
    };
    let mut guard_met = ratios.map_or_else(
        || selected.full() * 100 <= original_full * 103,
        |(r, _)| r <= 1.03,
    );
    if original_bytes <= cap && (!guard_met || selected.cost() >= original_cost) {
        for p in &mut selected.pieces {
            p.tile.selected = 0
        }
        selected.bytes = original_bytes;
        guard_met = true;
    }
    if let Some(a) = alt {
        let alt_ok =
            ratios.map_or_else(|| a.full() * 100 <= original_full * 103, |(_, r)| r <= 1.03);
        if selected.bytes > cap
            || (!alt_ok, a.cost(), a.bytes) < (!guard_met, selected.cost(), selected.bytes)
        {
            selected = a;
            guard_met = alt_ok;
        }
    }
    if selected.bytes > cap {
        return Err("no feasible layout".into());
    }
    let decision = if !guard_met {
        "byte_ceiling_overrides_guard"
    } else if !selected.pieces[0].retained {
        "adaptive"
    } else if incremental {
        "fixed_incremental"
    } else if adaptive_min.is_none() {
        "fixed_no_distinct_feasible_cuts"
    } else if adaptive_min.is_some_and(|n| n > cap) {
        "fixed_byte_ceiling"
    } else if ratios.is_some_and(|(_, r)| r > 1.03) {
        "fixed_full_replay_guard"
    } else {
        "fixed_layout_preferred"
    };
    let after = metrics(&selected, &w, stride, false);
    let planning = clock.elapsed().as_nanos();
    let mut report = json!({"format":"LP01","content_id":id,"input_bytes":input.bytes,
        "fixed_minimum_bytes":bytes,"adaptive_minimum_bytes":adaptive_min,
        "adaptive_over_budget":adaptive_min.is_some_and(|n|n>cap),"source_over_budget":original_bytes>cap,
        "smallest_tested_bytes":minimum,"budget_bytes":cap,"selected_bytes":selected.bytes,
        "tiles":selected.pieces.len(),"unchanged_tiles":selected.pieces.iter().filter(|p|p.retained&&p.tile.selected==0).count(),
        "streams":s.streams.len(),"weighted_tile_ns":selected.cost().to_string(),"input_weighted_tile_ns":original_cost.to_string(),
        "estimated_full_guard_met":guard_met,"fixed_candidate_full_replay_ratio":ratios.map(|r|r.0),"adaptive_full_replay_ratio":ratios.map(|r|r.1),
        "incremental":incremental,"untried_raw_bytes":skipped,"untried_tiles":skipped_tiles,
        "raw_bytes":s.size*s.streams.len(),"reused_payload_bytes":selected.pieces.iter().filter(|p|p.retained&&p.tile.selected==0).map(|p|p.tile.chosen().bytes.len()).sum::<usize>(),
        "layout_decision":decision,"adaptive":!selected.pieces[0].retained});
    if let Some(out) = path {
        report["pin"] = json!(selected.publish(g, out, &id)?)
    }
    let elapsed = clock.elapsed().as_nanos();
    let weight = u128::from(w.full_weight)
        + w.requests
            .iter()
            .map(|r| u128::from(r.weight))
            .sum::<u128>();
    let saving = original_cost.saturating_sub(selected.cost());
    report["efficiency"] = json!({
        "input":before,"selected":after,"planning_ns":u64::try_from(planning).ok(),
        "elapsed_ns":u64::try_from(elapsed).ok(),"published":path.is_some(),
        "estimated_break_even_requests":path.and_then(|_|break_even(elapsed,weight,saving)),
        "model":"Warm verified tile medians, excluding I/O. Retained incremental tiles sampled once. Elapsed includes publication only for optimize."
    });
    Ok(report)
}
fn break_even(elapsed: u128, weight: u128, saving: u128) -> Option<u64> {
    if saving == 0 {
        return None;
    }
    elapsed
        .checked_mul(weight)?
        .div_ceil(saving)
        .try_into()
        .ok()
}
fn metrics(layout: &Layout, w: &Profile, stride: usize, original: bool) -> Value {
    let (mut requested, mut decoded, mut encoded, mut narrow, mut full) =
        (0u128, 0u128, 0u128, 0u128, 0u128);
    for p in &layout.pieces {
        let c = if original {
            &p.tile.choices[0]
        } else {
            p.tile.chosen()
        };
        full += u128::from(c.ns);
        for r in &w.requests {
            if r.stream.is_some_and(|i| i != p.stream) {
                continue;
            }
            let rows = r
                .end
                .min(p.rows.end)
                .saturating_sub(r.start.max(p.rows.start));
            if rows > 0 {
                let wt = u128::from(r.weight);
                requested += wt * (rows * stride) as u128;
                decoded += wt * p.tile.raw as u128;
                encoded += wt * c.bytes.len() as u128;
                narrow += wt * u128::from(c.ns);
            }
        }
    }
    let weights = w
        .requests
        .iter()
        .map(|r| u128::from(r.weight))
        .sum::<u128>();
    let ratio = |n: u128, d: u128| {
        if d == 0 {
            None
        } else {
            Some(n as f64 / d as f64)
        }
    };
    json!({"estimated_full_ns":u64::try_from(full).ok(),
        "estimated_window_ns":ratio(narrow,weights),
        "estimated_mean_ns":ratio(narrow+full*u128::from(w.full_weight),weights+u128::from(w.full_weight)),
        "window_decode_amplification":ratio(decoded,requested),
        "window_payload_per_requested_byte":ratio(encoded,requested)})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_upgrade_survives_when_fastest_is_over_budget() {
        let choice = |tag, len, ns| Choice {
            bytes: vec![tag; len],
            ns,
        };
        let plan = TilePlan {
            raw: 128,
            hash: [0; 32],
            selected: 2,
            choices: vec![
                choice(1, 98, 31),
                choice(0, 129, 1),
                choice(1, 90, 29),
                choice(1, 93, 12),
                choice(1, 111, 9),
            ],
        };
        let tile = trim(plan, true);
        assert_eq!(tile.chosen().bytes.len(), 90);
        assert_eq!(tile.choices[0].bytes.len(), 98);
        let mut layout = Layout {
            bytes: 90,
            pieces: vec![Piece {
                stream: 0,
                rows: 0..1,
                tile,
                weight: 1,
                retained: true,
            }],
        };
        layout.spend(93);
        assert_eq!(layout.bytes, 93);
        assert_eq!(layout.pieces[0].tile.chosen().ns, 12);
    }
    #[test]
    fn break_even_requires_positive_savings_and_rounds_up() {
        assert_eq!(break_even(840, 10, 120), Some(70));
        assert_eq!(break_even(841, 10, 120), Some(71));
        assert_eq!(break_even(840, 10, 0), None);
        assert_eq!(break_even(u128::MAX, 2, 1), None);
    }
}
