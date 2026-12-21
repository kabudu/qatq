//! Opt-in planning for verified LP01 checkpoints and dictionary-bound QD01.
use super::*;
use serde_json::{Value, json};
use std::time::Instant;
mod receipt;
mod workload;
const LIMIT: usize = 64 << 20;
type Prepared = zstd::dict::DecoderDictionary<'static>;
const DICT: usize = 8192;

impl Sealed {
    /// Hash typed KV in stream order, independently of the tile partition.
    /// Identity is meaningful only within the same ordered geometry.
    pub fn content_id(&self) -> Fallible<String> {
        let mut h = identity(&self.geometry, self.tokens)?;
        for i in 0..self.streams.len() {
            h.update(self.read_stream(i)?)
        }
        Ok(crate::checkpoint::hex_digest(&h.finalize()))
    }
}
fn identity(g: &Geometry, tokens: usize) -> Fallible<Sha256> {
    let mut h = Sha256::new();
    h.update(b"qatq:ordered-kv:v1\0");
    h.update(g.identity.as_bytes());
    h.update([match g.dtype {
        Precision::F16 => 1,
        Precision::Bf16 => 2,
    }]);
    for axis in [&g.layers, &g.heads] {
        h.update((axis.len() as u32).to_le_bytes());
        for x in axis {
            h.update(x.to_le_bytes());
        }
    }
    h.update((g.width as u32).to_le_bytes());
    h.update((tokens as u64).to_le_bytes());
    Ok(h)
}
pub(super) fn unpack<'a>(
    data: &[u8],
    len: usize,
    g: &Geometry,
    d: Option<&'a Prepared>,
    context: &mut Option<zstd::bulk::Decompressor<'a>>,
) -> Fallible<Vec<u8>> {
    if data.first() != Some(&10) {
        return codec::decode(data, len, g, None);
    }
    let d = d.ok_or("dictionary required")?;
    let frame = &data[1..];
    if zstd::zstd_safe::find_frame_compressed_size(frame).ok() != Some(frame.len()) {
        return Err("invalid dictionary frame".into());
    }
    if context.is_none() {
        let mut decoder = zstd::bulk::Decompressor::with_prepared_dictionary(d).map_err(err)?;
        decoder.window_log_max(20).map_err(err)?;
        *context = Some(decoder);
    }
    let decoder = context.as_mut().ok_or("missing decoder")?;
    let split = decoder.decompress(frame, len).map_err(err)?;
    if split.len() != len {
        return Err("invalid dictionary length".into());
    }
    Ok(codec::shuffle(&split, 1, g, true))
}

struct Choice {
    bytes: Vec<u8>,
    ns: u64,
}
struct TilePlan {
    raw: usize,
    hash: [u8; 32],
    choices: Vec<Choice>,
    selected: usize,
}
impl TilePlan {
    fn chosen(&self) -> &Choice {
        &self.choices[self.selected]
    }
    fn measure(
        raw: &[u8],
        original: Vec<u8>,
        g: &Geometry,
        encoder: Option<&mut zstd::bulk::Compressor<'_>>,
        prepared: Option<&Prepared>,
        plane_context: &mut zstd::zstd_safe::CCtx<'static>,
    ) -> Fallible<Self> {
        if !(2..=raw.len() + 1).contains(&original.len()) {
            return Err("invalid original".into());
        }
        let split = codec::shuffle(raw, 1, g, false);
        let mut variants = vec![
            original,
            codec::trial(raw, 0, g, None)?,
            codec::trial(raw, 1, g, None)?,
            codec::dense(raw, g)?,
            codec::plane_frame(&split, plane_context)?,
        ];
        if let Some(encoder) = encoder {
            let mut encoded = vec![10];
            encoded.extend(encoder.compress(&split).map_err(err)?);
            variants.push(encoded);
        }
        Self::measure_variants::<5>(raw, g, prepared, variants)
    }
    fn measure_variants<const N: usize>(
        raw: &[u8],
        g: &Geometry,
        prepared: Option<&Prepared>,
        variants: Vec<Vec<u8>>,
    ) -> Fallible<Self> {
        let hash: [u8; 32] = Sha256::digest(raw).into();
        let mut choices = Vec::<Choice>::new();
        let mut context = None;
        let mut restored = Vec::with_capacity(raw.len());
        for bytes in variants {
            if bytes.len() > raw.len() + 1 || choices.iter().any(|c| c.bytes == bytes) {
                continue;
            }
            let mut samples = [0; N];
            for ns in &mut samples {
                let start = Instant::now();
                std::hint::black_box(tile_digest(&bytes));
                restored.clear();
                append_tile(&bytes, raw.len(), g, prepared, &mut context, &mut restored)?;
                let decoded = tile_digest(&restored);
                *ns = start.elapsed().as_nanos() as u64;
                if decoded[..] != hash || restored != raw {
                    return Err("candidate failed exact verification".into());
                }
            }
            samples.sort_unstable();
            choices.push(Choice {
                bytes,
                ns: samples[N / 2],
            });
        }
        let selected = choices
            .iter()
            .enumerate()
            .min_by_key(|(_, c)| (c.bytes.len(), c.ns))
            .ok_or("no candidate")?
            .0;
        Ok(Self {
            raw: raw.len(),
            hash,
            choices,
            selected,
        })
    }
}
// Spend one global allowance on the largest estimated savings per extra byte.
// Recheck the current choice after each upgrade. This is a bounded heuristic.
fn allocate(tiles: &mut [TilePlan], mut spare: usize) {
    let mut upgrades = Vec::new();
    for (i, t) in tiles.iter().enumerate() {
        for (j, c) in t.choices.iter().enumerate() {
            if c.ns < t.chosen().ns && c.bytes.len() > t.chosen().bytes.len() {
                let score =
                    (t.chosen().ns - c.ns) as f64 / (c.bytes.len() - t.chosen().bytes.len()) as f64;
                upgrades.push((score, i, j))
            }
        }
    }
    upgrades.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, i, j) in upgrades {
        let t = &mut tiles[i];
        let c = &t.choices[j];
        if c.ns < t.chosen().ns && c.bytes.len() <= spare + t.chosen().bytes.len() {
            spare = spare + t.chosen().bytes.len() - c.bytes.len();
            t.selected = j;
        }
    }
}
fn bounded(s: &Sealed) -> Fallible<()> {
    if s.size > LIMIT / s.streams.len()
        || s.streams.iter().map(|s| s.records.len()).sum::<usize>() > 4096
    {
        return Err("planning supports up to 64 MiB and 4096 records".into());
    }
    Ok(())
}

struct Input {
    geometry: Geometry,
    records: Vec<(Vec<u8>, Vec<u8>)>,
    tokens: usize,
    bytes: usize,
}
impl Input {
    fn load(s: &Sealed) -> Fallible<Self> {
        bounded(s)?;
        let mut records = vec![];
        for (i, stream) in s.streams.iter().enumerate() {
            let data = s.payload_stream(i)?;
            let raw = s.decode(i, &mut data.as_slice())?;
            let (mut a, mut b) = (raw.as_slice(), data.as_slice());
            for r in &stream.records {
                records.push((
                    a.split_off(..r.raw).ok_or("short raw")?.to_vec(),
                    b.split_off(..r.len).ok_or("short payload")?.to_vec(),
                ));
            }
        }
        let bytes = s
            .streams
            .last()
            .map(|s| s.start as usize + s.records.iter().map(|r| r.len).sum::<usize>())
            .ok_or("empty")?;
        Ok(Self {
            geometry: s.geometry.clone(),
            records,
            tokens: s.tokens,
            bytes,
        })
    }
    fn fresh(g: Geometry, path: &Path) -> Fallible<Self> {
        let stride = g.check()?;
        let raw = read_bounded(path, LIMIT)?;
        let width = stride * 2 * g.layers.len();
        if raw.is_empty() || !raw.len().is_multiple_of(width) {
            return Err("incomplete K,V streams".into());
        }
        let tokens = raw.len() / width;
        if tokens.div_ceil((TILE / stride).min(128)) * g.layers.len() * 2 > 4096 {
            return Err("too many tiles".into());
        }
        let mut records = vec![];
        for stream in raw.chunks_exact(tokens * stride) {
            for b in stream.chunks((TILE / stride).min(128) * stride) {
                records.push((b.to_vec(), encode(b, &g)?))
            }
        }
        Ok(Self {
            geometry: g,
            records,
            tokens,
            bytes: raw.len(),
        })
    }
    fn plan(self, out: Option<&Path>, percent: usize, d: Option<Vec<u8>>) -> Fallible<Value> {
        if percent > 100 || self.records.len() > 4096 {
            return Err("expected 0..100 percent and <=4096 records".into());
        }
        let g = &self.geometry;
        let meta = serde_json::to_vec(g).map_err(|e| e.to_string())?;
        if meta.len() > MAX_GEOMETRY {
            return Err("oversized geometry".into());
        }
        let mut index = Vec::new();
        index.extend(if d.is_some() { b"QATQQD01" } else { MAGIC });
        index.extend((meta.len() as u32).to_le_bytes());
        index.extend((self.records.len() as u32).to_le_bytes());
        index.extend(meta);
        if let Some(dict) = &d {
            index.extend(Sha256::digest(dict))
        }
        let mut h = identity(g, self.tokens)?;
        let prepared = d
            .as_deref()
            .map(Prepared::try_copy)
            .transpose()
            .map_err(err)?;
        let mut encoder = d
            .as_deref()
            .map(|dict| zstd::bulk::Compressor::with_dictionary(3, dict))
            .transpose()
            .map_err(err)?;
        let mut plane_context =
            zstd::zstd_safe::CCtx::try_create().ok_or("cannot allocate encoder")?;
        let mut tiles = vec![];
        for (raw, encoded) in self.records {
            h.update(&raw);
            tiles.push(TilePlan::measure(
                &raw,
                encoded,
                g,
                encoder.as_mut(),
                prepared.as_ref(),
                &mut plane_context,
            )?);
        }
        let id = crate::checkpoint::hex_digest(&h.finalize());
        let header = index.len() + ENTRY * tiles.len();
        let minimum = header + tiles.iter().map(|t| t.chosen().bytes.len()).sum::<usize>();
        let budget = minimum + ((minimum as u64 * percent as u64) / 100) as usize;
        // Also report the best independent representation at this tile
        // partition. The dictionary costs a 32-byte commitment per file.
        let independent = header - if d.is_some() { 32 } else { 0 }
            + tiles
                .iter()
                .map(|t| {
                    t.choices
                        .iter()
                        .filter(|c| c.bytes[0] != 10)
                        .map(|c| c.bytes.len())
                        .min()
                        .unwrap_or(t.raw + 1)
                })
                .sum::<usize>();
        allocate(&mut tiles, budget - minimum);
        let original_ns = tiles.iter().map(|t| t.choices[0].ns).sum::<u64>();
        let projected = tiles.iter().map(|t| t.chosen().ns).sum::<u64>();
        if header
            + tiles
                .iter()
                .map(|t| t.choices[0].bytes.len())
                .sum::<usize>()
            <= budget
            && d.is_none()
            && original_ns <= projected
        {
            for t in &mut tiles {
                t.selected = 0
            }
        }
        let stride = g.check()?;
        let mut bytes = header;
        for t in &tiles {
            let data = &t.chosen().bytes;
            bytes += data.len();
            index.extend(((t.raw / stride) as u32).to_le_bytes());
            index.extend((data.len() as u32).to_le_bytes());
            index.extend(Sha256::digest(data));
            index.extend(t.hash);
        }
        if bytes > budget {
            return Err("size budget exceeded".into());
        }
        let pin = digest(&index);
        let mut report = json!({
            "format":if d.is_some(){"QD01"}else{"LP01"},
            "content_id":id,

            "input_bytes":self.bytes,
            "reference_bytes":header+tiles.iter().map(|t|t.choices[0].bytes.len()).sum::<usize>(),
            "most_expensive_input_tile":tiles.iter().enumerate().max_by_key(|(_,t)|t.choices[0].ns).map(|(i,t)|json!({"index":i,"ns":t.choices[0].ns})),
            "smallest_tested_bytes":minimum,"budget_bytes":budget,"selected_bytes":bytes,
            "standalone_bytes":bytes+d.as_ref().map_or(0,Vec::len),
            "dictionary_bytes":d.as_ref().map_or(0,Vec::len),"dictionary_tiles":tiles.iter().filter(|t|t.chosen().bytes[0]==10).count(),
            "tiles":tiles.len(),"unchanged_tiles":tiles.iter().filter(|t|t.selected==0).count(),
            "input_estimated_ns":original_ns,"selected_estimated_ns":tiles.iter().map(|t|t.chosen().ns).sum::<u64>(),
            "measurement":"sum of 5-trial hot tile medians including both hashes, excludes I/O"});
        if let Some(dict) = &d {
            report["independent_minimum_bytes"] = json!(independent);
            report["dictionary_break_even_files"] = json!(
                independent
                    .checked_sub(minimum)
                    .filter(|v| *v > 0)
                    .map(|v| dict.len() / v + 1)
            );
        }
        if out.is_none() {
            let mut diffs = [0i64; 9];
            let replay = |original: bool| -> Fallible<i64> {
                let start = Instant::now();
                let mut context = None;
                let mut raw = Vec::new();
                for t in &tiles {
                    let c = if original { &t.choices[0] } else { t.chosen() };
                    std::hint::black_box(tile_digest(&c.bytes));
                    raw.clear();
                    append_tile(
                        &c.bytes,
                        t.raw,
                        g,
                        prepared.as_ref(),
                        &mut context,
                        &mut raw,
                    )?;
                    if tile_digest(&raw) != t.hash {
                        return Err("replay mismatch".into());
                    }
                }
                Ok(start.elapsed().as_nanos() as i64)
            };
            for (i, v) in diffs.iter_mut().enumerate() {
                *v = if i % 2 == 0 {
                    replay(true)? - replay(false)?
                } else {
                    -(replay(false)? - replay(true)?)
                };
            }
            diffs.sort_unstable();
            let advice = if diffs[1] > 0 {
                "restore"
            } else if bytes + d.as_ref().map_or(0, Vec::len) < self.bytes {
                "size"
            } else {
                "no clear gain"
            };

            report["recommendation"] = json!(advice);
            report["action"] = json!(match advice {
                "restore" => "Benchmark the proposed encoding with optimize and the same options",
                "size" => "Try optimize --max-size-overhead 0% if storage matters more",
                _ => "Keep the original and measure on the target hardware",
            });
            report["hot_saved_ns_median"] = json!(diffs[4]);
            report["hot_saved_ns_interval"] = json!([diffs[1], diffs[7]]);
        }
        if let Some(path) = out {
            write_staged(path, false, |f| {
                f.write_all(&index).map_err(err)?;
                for t in &tiles {
                    f.write_all(&t.chosen().bytes).map_err(err)?
                }
                let result = Sealed::from_file(f.try_clone().map_err(err)?, &pin, d)?;
                if result.content_id()? != id {
                    return Err("final content mismatch".into());
                }
                f.sync_all().map_err(err)
            })?;
            report["pin"] = json!(pin);
        }
        Ok(report)
    }
}

/// Open a dictionary-backed file. The trusted index pin commits to the entire dictionary.
impl Sealed {
    pub fn open_with_dictionary(path: &Path, pin: &str, dict: &Path) -> Fallible<Self> {
        let d = read_bounded(dict, DICT)?;
        if d.is_empty() {
            return Err("empty dictionary".into());
        }
        Self::from_file(
            crate::checkpoint::open_regular(path).map_err(err)?,
            pin,
            Some(d),
        )
    }
    /// Evaluate all tiles. With a destination, verify staged bytes before publication.
    pub fn optimize(&self, path: Option<&Path>, overhead_percent: usize) -> Fallible<Value> {
        if self.dictionary.is_some() {
            return Err("expected LP01 input".into());
        }
        Input::load(self)?.plan(path, overhead_percent, None)
    }
    /// Train from a verified capture. Protect the result like raw KV.
    pub fn train_dictionary(&self, out: &Path) -> Fallible<String> {
        bounded(self)?;
        let mut samples = vec![];
        for i in 0..self.streams.len() {
            let x = codec::shuffle(&self.read_stream(i)?, 1, &self.geometry, false);
            for b in x.chunks(2048).take(4096 / self.streams.len()) {
                if b.len() >= 256 {
                    samples.push(b.to_vec())
                }
            }
        }
        if samples.len() < 32 {
            return Err("need at least 32 training chunks (2048 bytes each except tails >=256). Use a larger LP01 or omit --dictionary".into());
        }
        let d = zstd::dict::from_samples(&samples, DICT).map_err(err)?;
        write_staged(out, false, |f| {
            f.write_all(&d).and_then(|_| f.sync_all()).map_err(err)
        })?;
        Ok(digest(&d))
    }
}

pub const HELP:&str="qatq window LP01 NEW --pin PIN --stream I --start TOKEN --end EXCLUSIVE
qatq analyze LP01 --pin PIN [--max-size-overhead 2%] [--efficiency] [--workload FILE [--incremental]]
qatq optimize LP01 NEW --pin PIN [--max-size-overhead 2%] [--efficiency] [--workload FILE [--incremental]]
qatq identity FILE --pin PIN [--receipt NEW] [--stream I --start A --end B]
qatq equivalent --proof RECEIPT RECEIPT --pin RECEIPT_PIN --other-pin RECEIPT_PIN
Proof compares prior commitments only. Repeat the same window options for range receipts.
qatq equivalent LEFT RIGHT --pin LEFT_PIN --other-pin RIGHT_PIN
qatq dictionary train LP01 NEW_DICT --pin PIN
qatq save RAW NEW --geometry GEOMETRY.json --optimize restore
Planner inputs use living geometry with ordered K,V streams. Reports are JSON.
For dictionary output add --dictionary FILE --dictionary-pin HASH to optimize or save.
Use --dictionary FILE for QD01 restore or verify, or --other-dictionary FILE for the right side of equivalent.
Keep dictionaries private. They may contain training bytes. See docs/CHECKPOINT_V0_9.md.";

pub fn run(args: &[String]) -> Fallible<()> {
    let mut it = args.iter().map(String::as_str);
    let cmd = it.next().ok_or(HELP)?;
    let mut opts = std::collections::BTreeMap::new();
    let mut paths = vec![];
    while let Some(x) = it.next() {
        if x == "--" {
            paths.extend(it);
            break;
        }
        if !x.starts_with('-') {
            paths.push(x);
            continue;
        }
        let v = if matches!(x, "--json" | "--incremental" | "--proof" | "--efficiency") {
            ""
        } else {
            it.next()
                .filter(|s| !s.starts_with('-'))
                .ok_or_else(|| format!("missing value for {x}"))?
        };
        if opts.insert(x, v).is_some() {
            return Err(format!("duplicate option {x}"));
        }
    }
    opts.remove("--json");
    let check = |o: &std::collections::BTreeMap<&str, &str>| -> Fallible<()> {
        if let Some(k) = o.keys().next() {
            return Err(format!("unexpected option {k}"));
        }
        Ok(())
    };
    let result = match (cmd, paths.as_slice()) {
        ("identity", [source]) => receipt::create(source, &mut opts)?,
        ("equivalent", [a, b]) if opts.remove("--proof").is_some() => {
            receipt::compare(a, b, &mut opts)?
        }
        ("window", [source, out]) => {
            let pin = opts.remove("--pin").ok_or("supply trusted --pin")?;
            let mut number = |key: &str| {
                opts.remove(key)
                    .and_then(|x| x.parse::<usize>().ok())
                    .ok_or_else(|| format!("expected integer {key}"))
            };
            let (i, a, b) = (number("--stream")?, number("--start")?, number("--end")?);
            check(&opts)?;
            let s = Sealed::open(Path::new(source), pin)?;
            let raw = s.read_window(i, a..b)?;
            write_staged(Path::new(out), false, |f| {
                f.write_all(&raw).map_err(err)?;
                f.sync_all().map_err(err)
            })?;
            json!({"bytes":raw.len()})
        }
        ("dictionary", ["train", source, out]) => {
            let pin = opts.remove("--pin").ok_or("supply trusted --pin")?;
            check(&opts)?;
            json!({"dictionary_pin":Sealed::open(Path::new(source),pin)?.train_dictionary(Path::new(out))?})
        }
        ("equivalent", [a, b]) => {
            let open = |file: &str, pin: Option<&str>, dict: Option<&str>| -> Fallible<String> {
                let pin = pin.ok_or("supply trusted --pin and --other-pin")?;
                let s = if let Some(d) = dict {
                    Sealed::open_with_dictionary(Path::new(file), pin, Path::new(d))?
                } else {
                    Sealed::open(Path::new(file), pin)?
                };
                s.content_id()
            };
            let a = open(a, opts.remove("--pin"), opts.remove("--dictionary"))?;
            let b = open(
                b,
                opts.remove("--other-pin"),
                opts.remove("--other-dictionary"),
            )?;
            check(&opts)?;
            if a != b {
                return Err("different content".into());
            }
            json!({"equivalent":true,"content_id":a})
        }
        ("analyze", [source]) | ("optimize" | "save", [source, _]) => {
            let p = opts.remove("--max-size-overhead").unwrap_or("2%");
            let percent = p
                .strip_suffix('%')
                .unwrap_or(p)
                .parse::<usize>()
                .map_err(|_| "expected integer percent")?;
            if cmd != "save"
                && (opts.contains_key("--workload") || opts.contains_key("--efficiency"))
            {
                let pin = opts.remove("--pin").ok_or("supply trusted --pin")?;
                opts.remove("--efficiency");
                let profile = opts.remove("--workload").map(Path::new);
                let incremental = opts.remove("--incremental").is_some();
                check(&opts)?;
                let s = Sealed::open(Path::new(source), pin)?;
                let report = workload::run(
                    &s,
                    paths.get(1).map(Path::new),
                    profile,
                    percent,
                    incremental,
                )?;
                println!("{report}");
                return Ok(());
            }
            let d = if let Some(path) = opts.remove("--dictionary") {
                let pin = opts
                    .remove("--dictionary-pin")
                    .ok_or("supply trusted --dictionary-pin")?;
                let bytes = read_bounded(Path::new(path), DICT)?;
                if bytes.is_empty() || digest(&bytes) != pin {
                    return Err("incorrect dictionary pin".into());
                }
                Some(bytes)
            } else {
                None
            };
            let input = if cmd == "save" {
                if opts.remove("--optimize") != Some("restore") {
                    return Err("use --optimize restore".into());
                }
                let file = opts
                    .remove("--geometry")
                    .ok_or("use --geometry with ordered LP01 streams")?;
                check(&opts)?;
                let g = serde_json::from_slice(&read_bounded(Path::new(file), MAX_GEOMETRY)?)
                    .map_err(|e| e.to_string())?;
                Input::fresh(g, Path::new(source))?
            } else {
                let pin = opts.remove("--pin").ok_or("supply trusted --pin")?;
                check(&opts)?;
                Input::load(&Sealed::open(Path::new(source), pin)?)?
            };
            input.plan(paths.get(1).map(Path::new), percent, d)?
        }
        _ => return Err(HELP.into()),
    };
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dictionary_frames_are_exact_and_bounded() {
        let g = Geometry {
            identity: "a".repeat(64),
            dtype: Precision::Bf16,
            layers: vec![0],
            heads: vec![0],
            width: 1,
        };
        let dict = vec![99; 512];
        let prepared = Prepared::copy(&dict);
        let raw = [0x80, 0xff, 0x01, 0x7f].repeat(1024);
        let mut data = vec![10];
        data.extend(
            zstd::bulk::Compressor::with_dictionary(3, &dict)
                .unwrap()
                .compress(&codec::shuffle(&raw, 1, &g, false))
                .unwrap(),
        );
        let verify = |x: &[u8], n| unpack(x, n, &g, Some(&prepared), &mut None);
        assert_eq!(verify(&data, raw.len()).unwrap(), raw);
        assert!(unpack(&data, raw.len(), &g, None, &mut None).is_err());
        for n in [raw.len() - 2, raw.len() + 2] {
            assert!(verify(&data, n).is_err())
        }
        for i in 0..data.len() {
            assert!(verify(&data[..i], raw.len()).is_err())
        }
        data.push(0);
        assert!(verify(&data, raw.len()).is_err())
    }
    #[test]
    fn scarce_bytes_go_to_the_costliest_tile() {
        let tile = |ns| TilePlan {
            raw: 100,
            hash: [0; 32],
            choices: vec![
                Choice {
                    bytes: vec![1; 80],
                    ns,
                },
                Choice {
                    bytes: vec![0; 100],
                    ns: 1,
                },
            ],
            selected: 0,
        };
        let mut v = [tile(10), tile(100)];
        allocate(&mut v, 20);
        assert_eq!([v[0].selected, v[1].selected], [0, 1]);
    }
}
