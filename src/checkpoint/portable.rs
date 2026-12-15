//! Opt-in, local, content-defined checkpoints of canonical little-endian tensors.
//! Supply SHA-256 pins from trusted metadata. PB01 pins cover the whole file. CL01 authenticates an index with per-record commitments.
pub mod collective;
pub mod edit;
pub mod living;
pub mod optimise;
pub mod progressive;
pub mod proof;
mod select;

fn kind16(s: &str) -> Result<TensorDType, String> {
    match s {
        "f16" => Ok(TensorDType::F16),
        "bf16" => Ok(TensorDType::BF16),
        _ => Err("expected f16 or bf16".into()),
    }
}

use super::{
    Dtype, Layout, MAX_BLOCKS, MAX_FORMAT, block_sha256, digest, is_digest, native, read_bounded,
    validate_layout, write_staged,
};
use crate::TensorDType;
use std::{collections::HashMap, io::Write, path::Path};

const MAGIC: &[u8; 8] = b"QATQPB01";
const MAX_RAW: usize = 64 << 20;
const MAX_FILE: usize = 96 << 20;
const MAX_CHUNK: usize = 32768;
type Key = [u8; 32];

fn layout(json: &[u8]) -> Result<(Layout, TensorDType, usize), String> {
    if json.len() > MAX_FORMAT {
        return Err("layout too large".into());
    }
    let map: Layout = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let total = validate_layout(map.version, &map.identity, map.spans.iter().enumerate())?;
    let dtype = map.spans[0].dtype;
    if total > MAX_RAW as u64
        || !matches!(dtype, Dtype::F16 | Dtype::Bf16)
        || map.spans.iter().any(|s| s.dtype != dtype)
    {
        return Err("expected one f16 or bf16 dtype, at most 64 MiB".into());
    }
    Ok((map, dtype.tensor().ok_or("invalid dtype")?, total as usize))
}

fn word(s: &mut &[u8]) -> Result<usize, String> {
    Ok(u32::from_le_bytes(
        s.split_off(..4)
            .and_then(|x| x.try_into().ok())
            .ok_or("truncated length")?,
    ) as usize)
}

#[derive(Clone, Copy)]
struct Chunk<'a> {
    key: Key,
    len: usize,
    body: &'a [u8],
    is_raw: bool,
}
impl Chunk<'_> {
    fn decode(&self, ty: TensorDType) -> Result<Vec<u8>, String> {
        if self.is_raw {
            return Ok(self.body.to_vec());
        }
        let (got, bytes) = native::decode_block(self.body)?;
        if got != ty || bytes.len() != self.len || key(ty, &bytes) != self.key {
            return Err("portable content mismatch".into());
        }
        Ok(bytes)
    }
}
fn key(ty: TensorDType, bytes: &[u8]) -> Key {
    block_sha256(
        if ty == TensorDType::F16 {
            Dtype::F16
        } else {
            Dtype::Bf16
        },
        bytes,
    )
}

/// An authenticated directory borrowing its own and optionally one base's payloads.
pub struct Bundle<'a> {
    map: Layout,
    layout_bytes: &'a [u8],
    dtype: TensorDType,
    len: usize,
    chunks: Vec<Chunk<'a>>,
    known: HashMap<Key, Chunk<'a>>,
    dependent: bool,
    pin: String,
}

impl<'a> Bundle<'a> {
    /// Validate the file pin, shape and all reference bounds. Payload decoding
    /// and raw-content checks happen on restore. Chained bases are rejected.
    pub fn open(bytes: &'a [u8], pin: &str, base: Option<&Bundle<'a>>) -> Result<Self, String> {
        Self::from_header(header(bytes, pin, MAGIC)?, pin, base)
    }

    fn from_header(
        (layout_bytes, count, mut bytes): (&'a [u8], usize, &'a [u8]),
        pin: &str,
        base: Option<&Bundle<'a>>,
    ) -> Result<Self, String> {
        let (map, dtype, len) = layout(layout_bytes)?;
        compatible(&map, dtype, base)?;
        // A zero-record file repeats the entire base under a new layout.
        if count == 0 {
            let b = base.ok_or("missing portable base chunk")?;
            if b.len != len || bytes != b.pin.as_bytes() {
                return Err("whole-base commitment mismatch".into());
            }
            return Ok(Self {
                map,
                layout_bytes,
                dtype,
                len,
                chunks: b.chunks.clone(),
                known: b.known.clone(),
                dependent: true,
                pin: pin.into(),
            });
        }
        let mut known = HashMap::<Key, Chunk>::new();
        let mut chunks = Vec::with_capacity(count);
        let mut remaining = len;
        let mut dependent = false;
        for _ in 0..count {
            let n = word(&mut bytes)?;
            let size = word(&mut bytes)?;
            let id: Key = bytes
                .split_off(..32)
                .and_then(|x| x.try_into().ok())
                .ok_or("short chunk id")?;
            if n == 0 || n > MAX_CHUNK || n % 2 != 0 || n > remaining {
                return Err("invalid portable chunk size".into());
            }
            let chunk = if size == 0 {
                if let Some(&c) = known.get(&id) {
                    c
                } else {
                    dependent = true;
                    *base
                        .and_then(|b| b.known.get(&id))
                        .ok_or("missing portable base chunk")?
                }
            } else {
                let body = bytes.split_off(..size).ok_or("truncated chunk")?;
                if known.contains_key(&id)
                    || !native::matches_record(body, map.spans[0].dtype, n, &id)
                {
                    return Err("invalid native chunk descriptor".into());
                }
                Chunk {
                    is_raw: false,
                    key: id,
                    len: n,
                    body,
                }
            };
            if n != chunk.len {
                return Err("reference length mismatch".into());
            }
            known.insert(id, chunk);
            chunks.push(chunk);
            remaining -= n;
        }
        if remaining != 0 || !bytes.is_empty() {
            return Err("portable extent mismatch".into());
        }
        Ok(Self {
            map,
            layout_bytes,
            dtype,
            len,
            chunks,
            known,
            dependent,
            pin: pin.into(),
        })
    }

    /// Original, pinned layout including names and token positions.
    pub fn layout_json(&self) -> &[u8] {
        self.layout_bytes
    }

    /// Return bytes only after every selected record has decoded and verified.
    pub fn restore(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(self.len);
        let mut offsets = HashMap::new();
        for chunk in &self.chunks {
            if let Some(&start) = offsets.get(&chunk.key) {
                out.extend_from_within(start..start + chunk.len);
            } else {
                offsets.insert(chunk.key, out.len());
                out.extend(chunk.decode(self.dtype)?)
            }
        }
        Ok(out)
    }
}

fn compatible(map: &Layout, ty: TensorDType, base: Option<&Bundle<'_>>) -> Result<(), String> {
    if let Some(other) = base
        && (other.dependent || other.dtype != ty || other.map.identity != map.identity)
    {
        return Err("incompatible or chained base".into());
    }
    Ok(())
}

// A 64-bit Gear hash forgets the previous window after 64 words. Absolute
// positions belong to the layout, never to a chunk's content identity.
fn cut(bytes: &[u8]) -> usize {
    let mut state = 0u64;
    let limit = bytes.len().min(MAX_CHUNK);
    for (i, pair) in bytes[..limit].chunks_exact(2).enumerate().skip(2048 - 64) {
        let mut x = u64::from(u16::from_le_bytes([pair[0], pair[1]])) + 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        state = (state << 1).wrapping_add(x ^ (x >> 31));
        if i >= 2047 && state >> 52 == 0 {
            return (i + 1) * 2;
        }
    }
    limit
}

struct Builder {
    bytes: Vec<u8>,
    seen: std::collections::HashSet<Key>,
    count: usize,
}
impl Builder {
    fn new(json: &[u8]) -> Self {
        let mut bytes = MAGIC.to_vec();
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend([0; 4]);
        bytes.extend(json);
        Self {
            bytes,
            seen: Default::default(),
            count: 0,
        }
    }
    fn push(&mut self, id: Key, n: usize, body: &[u8]) -> Result<(), String> {
        let body = if self.seen.insert(id) { body } else { &[] };
        if self.count == MAX_BLOCKS || self.bytes.len() + 40 + body.len() > MAX_FILE {
            return Err("portable record or size limit".into());
        }
        self.bytes.extend((n as u32).to_le_bytes());
        self.bytes.extend((body.len() as u32).to_le_bytes());
        self.bytes.extend(id);
        self.bytes.extend(body);
        self.count += 1;
        Ok(())
    }
    fn finish(mut self) -> Vec<u8> {
        self.bytes[12..16].copy_from_slice(&(self.count as u32).to_le_bytes());
        self.bytes
    }
}

/// Encode canonical bytes independently of the declared span boundaries.
/// With zero base hits the result is identical to a standalone pack.
pub fn pack(json: &[u8], raw: &[u8], base: Option<&Bundle<'_>>) -> Result<Vec<u8>, String> {
    let (map, ty, len) = layout(json)?;
    if len != raw.len() {
        return Err("input length differs from layout".into());
    }
    compatible(&map, ty, base)?;
    let mut builder = Builder::new(json);
    if let Some(b) = base
        && b.len == len
    {
        let mut offset = 0;
        if b.chunks.iter().all(|chunk| {
            let first = offset;
            offset += chunk.len;
            key(ty, &raw[first..offset]) == chunk.key
        }) {
            let mut bytes = builder.finish();
            bytes.extend(b.pin.as_bytes());
            return Ok(bytes);
        }
    }
    let mut rest = raw;
    while !rest.is_empty() {
        let (piece, tail) = rest.split_at(cut(rest));
        rest = tail;
        let id = key(ty, piece);
        if builder.seen.contains(&id) || base.is_some_and(|b| b.known.contains_key(&id)) {
            builder.push(id, piece.len(), &[])?;
        } else {
            builder.push(id, piece.len(), &native::encode_block(piece, ty)?)?;
        }
    }
    Ok(builder.finish())
}

fn publish(out: &str, data: &[u8]) -> Result<(), String> {
    write_staged(Path::new(out), false, |f| {
        f.write_all(data).map_err(|e| e.to_string())
    })
}
fn read(path: &str) -> Result<Vec<u8>, String> {
    read_bounded(Path::new(path), MAX_FILE)
}

pub(crate) const HELP: &str =
    "qatq checkpoint portable living --help
qatq checkpoint portable collective --help
qatq checkpoint portable pack <layout.json> <raw> <out> [--base <bundle> <sha256>]
qatq checkpoint portable select <layout> <raw> <store> <out> [--base <v1-manifest> <sha256>]
qatq checkpoint portable resolve <artifact> <pin> <identity> <store> <out> [--base <v1-manifest> <sha256>]
qatq checkpoint portable restore <bundle> <sha256> <out> [--base <bundle> <sha256>]
qatq checkpoint portable edit <layout> <parts.json> <out> <source> <sha256> [...]
qatq checkpoint portable progressive encode <f16|bf16> <raw> <out>
qatq checkpoint portable progressive inspect <file> <header-pin> <0|1|2|3>
qatq checkpoint portable progressive restore <file> <header-pin> <out>
qatq checkpoint portable proof keygen <private-key>
qatq checkpoint portable proof root <bundle> <pin> <private-key> [--base <bundle> <sha256>]
qatq checkpoint portable proof create <bundle> <pin> <first> <end> <out> <private-key> [--base <bundle> <sha256>]
qatq checkpoint portable proof verify <proof> <root> <first> <end> <candidate> [--also <proof> <root> <first> <end>]
qatq checkpoint portable optimise <f16|bf16> <raw> <native-out> [--optimise balanced|size|speed] [--max-encoded-bytes N] [--random-access-granularity N] [--max-work-bytes N] [--max-peak-rss-bytes N] [--min-encode-mib-s N] [--min-decode-mib-s N] [--max-verify-us N] [--max-decode-overhead N%]
qatq checkpoint portable layout <bundle> <sha256> <out> [--base <bundle> <sha256>]
Select accepts up to 64 MiB f16 or bf16 and prints JSON with format, sha256 and new_bytes. Use resolve for its output.
Without --base, layout checks only the pinned header and layout. Progressive inspect level 0 reports stream metadata. Levels 1-3 report statistics.";

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    if let ["living", rest @ ..] = args {
        return living::run(rest);
    }
    if matches!(args, [] | [.., "--help" | "-h"]) {
        println!("{HELP}");
        return Ok(());
    }
    if let ["collective", rest @ ..] = args {
        return collective::run(rest);
    }
    if matches!(args, ["select" | "resolve", ..]) {
        return select::run(args);
    }
    if let ["edit", rest @ ..] = args {
        return edit::run(rest);
    }
    if let ["progressive", rest @ ..] = args {
        return progressive::run(rest);
    }
    if let ["proof", rest @ ..] = args {
        return proof::run(rest);
    }
    if let ["optimise", rest @ ..] = args {
        return optimise::run(rest);
    }
    if let ["layout", path, pin, out] = args {
        let file = read(path)?;
        let (json, _, _) = header(&file, pin, MAGIC)?;
        layout(json)?;
        return publish(out, json);
    }
    if !matches!(
        args,
        ["pack" | "restore", _, _, _] | ["pack" | "restore" | "layout", _, _, _, "--base", _, _]
    ) {
        return Err(HELP.into());
    }
    let data;
    let (args, base) = if let [cmd @ .., "--base", path, sha] = args
        && cmd.len() == 4
    {
        data = read(path)?;
        (cmd, Some(Bundle::open(&data, sha, None)?))
    } else {
        (args, None)
    };
    match args {
        ["pack", map, input, out] => {
            let packed = pack(
                &read_bounded(Path::new(map), MAX_FORMAT)?,
                &read_bounded(Path::new(input), MAX_RAW)?,
                base.as_ref(),
            )?;
            publish(out, &packed)?;
            println!("{}", digest(&packed));
        }
        [op @ ("restore" | "layout"), path, pin, out] => {
            let bytes = read(path)?;
            let b = Bundle::open(&bytes, pin, base.as_ref())?;
            if *op == "restore" {
                publish(out, &b.restore()?)?
            } else {
                publish(out, b.layout_json())?
            }
        }
        _ => return Err(HELP.into()),
    }
    Ok(())
}

fn header<'a>(
    mut bytes: &'a [u8],
    pin: &str,
    magic: &[u8; 8],
) -> Result<(&'a [u8], usize, &'a [u8]), String> {
    if bytes.len() > MAX_FILE || !is_digest(pin) || digest(bytes) != pin {
        return Err("portable file SHA-256 or size mismatch".into());
    }
    bytes = bytes.strip_prefix(magic).ok_or("invalid portable header")?;
    let size = word(&mut bytes)?;
    let count = word(&mut bytes)?;
    if count > MAX_BLOCKS {
        return Err("invalid chunk count".into());
    }
    let layout_bytes = bytes.split_off(..size).ok_or("short layout")?;
    if count * 40 > bytes.len() {
        return Err("truncated portable directory".into());
    }
    Ok((layout_bytes, count, bytes))
}

#[doc(hidden)]
pub mod guided;
