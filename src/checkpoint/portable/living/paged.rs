//! Seekable, bounded-memory checkpoints for ordered K,V streams.
//! Callers must protect the pin independently and use immutable local files.
use super::{Fallible, Geometry, err, sealed::tile_digest, write_staged};
use crate::checkpoint::{hex_digest, open_regular};
use crate::fast_paths::{zstd_compress, zstd_decompress_into};
use serde::Serialize;
use std::{
    fs::File,
    io::{Read, Seek, Write},
    ops::Range,
    path::Path,
};

mod cli;
mod edit;
mod planner;
pub use cli::{HELP, run};
pub use edit::Difference;
pub use planner::{PlanReceipt, WindowRequest, Workload};

const MAGIC: &[u8; 8] = b"QATQPX01";
const BLOCK: usize = 256 * 1024;
const PAGE: usize = 32;
const CACHED_TABLES: usize = 16;
const ENTRY: usize = 72;
const DESC: usize = 48;
const MAX_TILES: usize = 1 << 22;
const MAX_ROOT: usize = 8 << 20;
const LIMIT: u64 = 128 << 30;
const TRAILER: usize = 12;
type Hash = [u8; 32];

#[cfg(all(target_os = "linux", target_arch = "aarch64", target_endian = "little"))]
mod paired;

// Domain-separate the four uses without copying the full payload.
fn commitment(domain: u8, bytes: &[u8]) -> Hash {
    wrap_digest(domain, tile_digest(bytes))
}
fn wrap_digest(domain: u8, digest: Hash) -> Hash {
    let mut message = [0u8; 41];
    message[..8].copy_from_slice(MAGIC);
    message[8] = domain;
    message[9..].copy_from_slice(&digest);
    tile_digest(&message)
}
fn u32_at(b: &[u8]) -> usize {
    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize
}
fn u64_at(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn read(file: &mut File, at: u64, n: usize) -> Fallible<Vec<u8>> {
    let mut b = vec![0; n];
    read_at(file, at, &mut b)?;
    Ok(b)
}
fn read_at(file: &mut File, at: u64, b: &mut [u8]) -> Fallible<()> {
    #[cfg(unix)]
    std::os::unix::fs::FileExt::read_exact_at(file, b, at).map_err(err)?;
    #[cfg(not(unix))]
    {
        file.seek(std::io::SeekFrom::Start(at)).map_err(err)?;
        file.read_exact(b).map_err(err)?;
    }
    Ok(())
}
#[derive(Clone)]
struct Shape {
    geometry: Geometry,
    tokens: u64,
    stride: usize,
    rows: u64,
}
// Keep narrow streams seekable, while amortizing index and I/O costs on
// very small rows. Prefix cuts may be larger than the normal target.
fn tile_rows(stride: usize, tokens: u64, prefix: usize) -> usize {
    let target = if tokens <= 256 {
        128
    } else {
        (65536 / stride).max(128)
    };
    let step = target.min(BLOCK / stride);
    // When two body tiles are already required, target a final 4 KiB
    // (whole rows). Keep the first tile within the 64 KiB locality bound.
    // Avoid creating extra records or straddling a stream boundary.
    let remaining = tokens.saturating_sub(prefix as u64);
    let tail = 4096u64.div_ceil(stride as u64);
    if remaining > step as u64 + tail
        && remaining <= 2 * step as u64
        && remaining - tail <= (65536 / stride) as u64
    {
        return (remaining - tail) as usize;
    }
    step
}
impl Shape {
    fn new(g: Geometry, tokens: u64) -> Fallible<Self> {
        let stride = g.check()?;
        let streams = g.layers.len() as u64 * 2;
        if tokens == 0 || stride > BLOCK || tokens > LIMIT / streams / stride as u64 {
            return Err("invalid size or row wider than 256 KiB".into());
        }
        Ok(Self {
            geometry: g,
            tokens,
            stride,
            rows: tokens * streams,
        })
    }
    fn bytes(&self) -> u64 {
        self.rows * self.stride as u64
    }
    fn check_tile(&self, row: u64, n: usize) -> Fallible<()> {
        if n == 0
            || n > BLOCK / self.stride
            || row >= self.rows
            || n as u64 > self.tokens - row % self.tokens
        {
            return Err("invalid tile boundary".into());
        }
        Ok(())
    }
    fn range(&self, stream: usize, r: Range<u64>) -> Fallible<Range<u64>> {
        if stream >= self.geometry.layers.len() * 2 || r.start >= r.end || r.end > self.tokens {
            return Err("invalid stream or token range".into());
        }
        let start = stream as u64 * self.tokens;
        Ok(start + r.start..start + r.end)
    }
}
#[derive(Clone)]
struct Record {
    rows: Range<u64>,
    offset: u64,
    len: usize,
    encoded: Hash,
    raw: Hash,
}
struct Page {
    end: u64,
    rows: u64,
    hash: Hash,
}
// Per-handle results for repeated exact windows. Never cache an integrity
// decision. A bounded queue of full digests avoids retaining first reads.
#[derive(Default)]
struct SmallWindows {
    entries: std::collections::VecDeque<(Hash, Vec<u8>, bool)>,
    seen: std::collections::VecDeque<Hash>,
    bytes: usize,
}

impl SmallWindows {
    const LIMIT: usize = 1 << 20;
    const MAX_ENTRIES: usize = 256;
    const MAX_TILE: usize = BLOCK / 16;

    fn get(&mut self, encoded: &Hash, len: usize) -> Option<&[u8]> {
        let (_, data, recent) = self
            .entries
            .iter_mut()
            .find(|(hash, data, _)| hash == encoded && data.len() == len)?;
        *recent = true;
        Some(data)
    }

    fn remember(&mut self, encoded: Hash, bytes: &[u8]) {
        let n = bytes.len();
        if n > Self::MAX_TILE {
            return;
        }
        let Some(slot) = self.seen.iter().position(|key| *key == encoded) else {
            if self.seen.len() == 2 * Self::MAX_ENTRIES {
                self.seen.pop_front();
            }
            self.seen.push_back(encoded);
            return;
        };
        self.seen.remove(slot);
        if self.get(&encoded, n).is_some() {
            return;
        }
        // Second chance. At most one extra pass over recently used entries.
        while self.bytes + n > Self::LIMIT || self.entries.len() >= Self::MAX_ENTRIES {
            let Some((hash, old, recent)) = self.entries.pop_front() else {
                return;
            };
            if recent {
                self.entries.push_back((hash, old, false));
            } else {
                self.bytes -= old.len();
            }
        }
        self.bytes += n;
        self.entries.push_back((encoded, bytes.to_vec(), false));
    }
}

/// A pinned root and up to sixteen cached page tables. Open checks the index root only.
pub struct Paged {
    file: File,
    shape: Shape,
    pages: Vec<Page>,
    count: usize,
    cache: [Option<(usize, Vec<Record>)>; CACHED_TABLES],
    windows: SmallWindows,
    input: Vec<u8>,
    planes: Vec<u8>,
    decoded: Vec<u8>,
    reuse: bool,
}
impl Paged {
    pub fn open(path: &Path, pin: &str) -> Fallible<Self> {
        let mut file = open_regular(path).map_err(err)?;
        let size = file.metadata().map_err(err)?.len();
        if !(TRAILER as u64..=LIMIT + (1 << 30)).contains(&size) {
            return Err("invalid file length".into());
        }
        let trailer = read(&mut file, size - TRAILER as u64, TRAILER)?;
        let n = u32_at(&trailer);
        if &trailer[4..] != MAGIC || !(16..=MAX_ROOT).contains(&n) || size < (n + TRAILER) as u64 {
            return Err("invalid PX01 trailer".into());
        }
        let boundary = size - (n + TRAILER) as u64;
        let mut root = read(&mut file, boundary, n)?;
        root.extend(trailer);
        if hex_digest(&commitment(b'R', &root)) != pin {
            return Err("wrong PX01 pin".into());
        }
        let tokens = u64_at(&root);
        let count = u32_at(&root[8..]);
        let meta = u32_at(&root[12..]);
        if !(1..=MAX_TILES).contains(&count)
            || meta > 16384
            || 16 + meta + count.div_ceil(PAGE) * DESC != n
        {
            return Err("invalid root dimensions".into());
        }
        let shape = Shape::new(
            serde_json::from_slice(&root[16..16 + meta]).map_err(|e| e.to_string())?,
            tokens,
        )?;
        let mut pages = Vec::with_capacity(count.div_ceil(PAGE));
        let (mut offset, mut rows) = (0, 0);
        for (i, d) in root[16 + meta..n].chunks_exact(DESC).enumerate() {
            let end = u64_at(d);
            let next = u64_at(&d[8..]);
            let tiles = (count - i * PAGE).min(PAGE) as u64;
            if end > boundary
                || end < offset + tiles * (ENTRY + 2) as u64
                || end > offset + tiles * (ENTRY + BLOCK + 1) as u64
                || next < rows + tiles
                || next > shape.rows
                || next > rows + tiles * (BLOCK / shape.stride) as u64
            {
                return Err("invalid page bounds".into());
            }
            pages.push(Page {
                end,
                rows: next,
                hash: d[16..].try_into().unwrap(),
            });
            (offset, rows) = (end, next);
        }
        if offset != boundary || rows != shape.rows {
            return Err("uncommitted data or missing rows".into());
        }
        Ok(Self {
            file,
            shape,
            pages,
            count,
            cache: std::array::from_fn(|_| None),
            windows: SmallWindows::default(),
            input: vec![],
            planes: vec![],
            decoded: vec![],
            reuse: false,
        })
    }
    /// Reuse complete tiles from independently verified, immutable sources.
    /// Splicing requires this opt-in on both handles to skip decoded checks.
    /// Encoded hashes are still checked. Fresh decoded verification is skipped.
    pub fn reuse_verified_tiles(mut self) -> Self {
        self.reuse = true;
        self
    }
    pub fn geometry(&self) -> &Geometry {
        &self.shape.geometry
    }
    pub fn tokens(&self) -> u64 {
        self.shape.tokens
    }
    pub fn raw_bytes(&self) -> u64 {
        self.shape.bytes()
    }
    fn parse_table(&self, i: usize, b: &[u8], records: &mut Vec<Record>) -> Fallible<()> {
        let page = &self.pages[i];
        let (mut pos, mut row) = if i == 0 {
            (0, 0)
        } else {
            (self.pages[i - 1].end, self.pages[i - 1].rows)
        };
        let size = (self.count - i * PAGE).min(PAGE) * ENTRY;
        if b.len() != size {
            return Err("invalid table size".into());
        }
        if commitment(b'T', b) != page.hash {
            return Err("page table digest mismatch".into());
        }
        pos += size as u64;
        records.clear();
        for e in b.chunks_exact(ENTRY) {
            let n = u32_at(e);
            let len = u32_at(&e[4..]);
            self.shape.check_tile(row, n)?;
            if !(2..=1 + n * self.shape.stride).contains(&len) {
                return Err("invalid payload length".into());
            }
            records.push(Record {
                rows: row..row + n as u64,
                offset: pos,
                len,
                encoded: e[8..40].try_into().unwrap(),
                raw: e[40..].try_into().unwrap(),
            });
            row += n as u64;
            pos += len as u64;
        }
        if pos != page.end || row != page.rows {
            return Err("inexact page coverage".into());
        }
        Ok(())
    }
    fn table(&mut self, i: usize) -> Fallible<&[Record]> {
        if self.cache[i % CACHED_TABLES].as_ref().map(|c| c.0) != Some(i) {
            let pos = if i == 0 { 0 } else { self.pages[i - 1].end };
            let size = (self.count - i * PAGE).min(PAGE) * ENTRY;
            let b = read(&mut self.file, pos, size)?;
            let mut records = Vec::with_capacity(PAGE);
            self.parse_table(i, &b, &mut records)?;
            self.cache[i % CACHED_TABLES] = Some((i, records));
        }
        Ok(&self.cache[i % CACHED_TABLES].as_ref().unwrap().1)
    }
    fn locate(&mut self, row: u64) -> Fallible<Record> {
        let i = self.pages.partition_point(|p| p.rows <= row);
        if i == self.pages.len() {
            return Err("row outside file".into());
        }
        let table = self.table(i)?;
        Ok(table[table.partition_point(|r| r.rows.end <= row)].clone())
    }
    fn fetch(&mut self, r: &Record) -> Fallible<Tile> {
        let bytes = read(&mut self.file, r.offset, r.len)?;
        let len = (r.rows.end - r.rows.start) as usize * self.shape.stride;
        Ok(Tile {
            bytes,
            len,
            raw: r.raw,
            encoded: r.encoded,
        })
    }
    fn load(&mut self, r: &Record) -> Fallible<CheckedTile> {
        self.fetch(r)?.validate()
    }
}
// Full walks issue one positional payload read per authenticated page.
// Queued tiles share that allocation. Window reads still fetch just one tile.
struct PageBytes {
    data: std::sync::Arc<Vec<u8>>,
    range: Range<usize>,
}
impl std::ops::Deref for PageBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.data[self.range.clone()]
    }
}
struct Tile<B = Vec<u8>> {
    bytes: B,
    len: usize,
    raw: Hash,
    encoded: Hash,
}
impl Tile {
    fn encode(raw: &[u8]) -> Fallible<Self> {
        Self::encode_with(raw, None)
    }
    fn encode_with(
        raw: &[u8],
        alternative: Option<&mut zstd::bulk::Compressor<'static>>,
    ) -> Fallible<Self> {
        let len = raw.len();
        let mut planes = vec![0; len];
        let (lo, hi) = planes.split_at_mut(len / 2);
        for ((word, a), b) in raw.chunks_exact(2).zip(lo.iter_mut()).zip(hi.iter_mut()) {
            *a = word[0];
            *b = word[1]
        }
        // A separate frame for the high plane avoids routing the low
        // bytes through the decoder. Try a joint frame for structured data.
        let mut high = zstd_compress(hi, 1).map_err(err)?;
        if let Some(ctx) = alternative {
            let other = ctx.compress(hi).map_err(err)?;
            if other.len() < high.len() {
                high = other;
            }
        }
        let mut bytes = Vec::with_capacity(len + 1);
        if high.len() < hi.len() {
            bytes.push(2);
            bytes.extend_from_slice(lo);
            bytes.extend(high);
        } else {
            bytes.push(0);
            bytes.extend_from_slice(raw)
        }
        // A 512-byte probe avoids a second full compression pass on
        // incompressible low planes. This only influences encoding choice.
        let sample = &lo[..lo.len().min(512)];
        if len <= 65536 || zstd_compress(sample, 1).map_err(err)?.len() < sample.len() || lo == hi {
            let frame = zstd_compress(&planes, 1).map_err(err)?;
            if frame.len() + 1
                < bytes
                    .len()
                    .saturating_sub(if len <= 65536 { 0 } else { bytes.len() / 128 })
            {
                bytes.clear();
                bytes.push(1);
                bytes.extend(frame);
            }
        }
        Ok(Self {
            encoded: commitment(b'E', &bytes),
            bytes,
            len,
            raw: commitment(b'D', raw),
        })
    }
}
use checked::CheckedTile;
mod checked {
    use super::*;

    fn decompress(frame: &[u8], dst: &mut [u8]) -> Fallible<()> {
        if zstd_decompress_into(frame, dst).map_err(err)? != dst.len() {
            return Err("invalid decoded frame length".into());
        }
        Ok(())
    }
    impl<B: std::ops::Deref<Target = [u8]>> Tile<B> {
        pub(super) fn validate(self) -> Fallible<CheckedTile<B>> {
            if commitment(b'E', &self.bytes) != self.encoded {
                return Err("encoded digest mismatch".into());
            }
            self.validate_frame()
        }

        #[cfg(all(target_os = "linux", target_arch = "aarch64", target_endian = "little"))]
        pub(super) fn validate_pair(self, other: Self) -> Fallible<[CheckedTile<B>; 2]> {
            if let Some([a, b]) = paired::digests(&self.bytes, &other.bytes) {
                if wrap_digest(b'E', a) != self.encoded || wrap_digest(b'E', b) != other.encoded {
                    return Err("encoded digest mismatch".into());
                }
                return Ok([self.validate_frame()?, other.validate_frame()?]);
            }
            Ok([self.validate()?, other.validate()?])
        }

        // Private to this module. Only call after authenticating the exact bytes.
        fn validate_frame(self) -> Fallible<CheckedTile<B>> {
            if !self.len.is_multiple_of(2) {
                return Err("invalid 16-bit tile length".into());
            }
            match &self.bytes[..] {
                [0, ..] if self.len + 1 == self.bytes.len() => (),
                [1, frame @ ..] if crate::fast_paths::zstd_frame_matches(frame, self.len) => (),
                [2, data @ ..]
                    if data.len() > self.len / 2
                        && crate::fast_paths::zstd_frame_matches(
                            &data[self.len / 2..],
                            self.len / 2,
                        ) => {}
                _ => return Err("invalid tile codec or frame".into()),
            };
            Ok(CheckedTile(self))
        }
        pub(super) fn decode(self, planes: &mut Vec<u8>, mut out: Vec<u8>) -> Fallible<Vec<u8>> {
            self.validate()?.fill_validated(planes, &mut out)?;
            Ok(out)
        }
    }
    /// Owns the exact immutable input that passed digest and framing checks.
    pub(super) struct CheckedTile<B = Vec<u8>>(Tile<B>);
    impl<B: std::ops::Deref<Target = [u8]>> CheckedTile<B> {
        pub(super) fn len(&self) -> usize {
            self.0.len
        }
        pub(super) fn into_inner(self) -> Tile<B> {
            self.0
        }
        pub(super) fn fill_validated(
            &self,
            planes: &mut Vec<u8>,
            out: &mut Vec<u8>,
        ) -> Fallible<()> {
            out.resize(self.len(), 0);
            self.decode_private(planes, out)
                .inspect_err(|_| out.clear())
        }

        // Scratch may contain unauthenticated bytes on error. Only emit on success.
        pub(super) fn decode_private(&self, planes: &mut Vec<u8>, out: &mut [u8]) -> Fallible<()> {
            let (codec, data) = self.0.bytes.split_first().unwrap();
            let n = self.len();
            if out.len() != n {
                return Err("invalid tile destination length".into());
            }
            match codec {
                0 => out.copy_from_slice(data),
                1 => {
                    if planes.len() < n {
                        planes.resize(n, 0);
                    }
                    let split = &mut planes[..n];
                    decompress(data, split)?;
                    let (lo, hi) = split.split_at(n / 2);
                    crate::fast_paths::untranspose_u16_le_into(hi, lo, false, out);
                }
                2 => {
                    let (lo, frame) = data.split_at(n / 2);
                    decompress(frame, &mut out[n / 2..])?;
                    crate::fast_paths::untranspose_u16_le_from_tail(lo, false, out);
                }
                _ => unreachable!("validated codec"),
            }
            if commitment(b'D', out) != self.0.raw {
                return Err("decoded digest mismatch".into());
            }
            Ok(())
        }
    }
}
/// A single producer feeds at most two tiles per worker and drains in order.
/// Dropping the channels on error unblocks all workers before staging ends.
// Scratch belongs to a lane. The emitter returns reusable storage only
// after consuming verified bytes. At most two output buffers per lane.
fn ordered<A: Send, B: Send, S: Default, R: Default + Send>(
    jobs: usize,
    mut next: impl FnMut() -> Fallible<Option<A>>,
    work: fn(A, &mut S, R) -> Fallible<B>,
    mut emit: impl FnMut(B) -> Fallible<R>,
) -> Fallible<()> {
    if !(1..=8).contains(&jobs) {
        return Err("workers must be 1..8".into());
    }
    if jobs == 1 {
        let mut scratch = S::default();
        let mut spare = R::default();
        while let Some(v) = next()? {
            spare = emit(work(v, &mut scratch, spare)?)?;
        }
        return Ok(());
    }
    std::thread::scope(|scope| {
        let mut lanes = Vec::new();
        for _ in 0..jobs {
            let (send, input) = std::sync::mpsc::sync_channel(2);
            let (output, receive) = std::sync::mpsc::sync_channel(2);
            std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    let mut scratch = S::default();
                    for (item, spare) in input {
                        if output.send(work(item, &mut scratch, spare)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(err)?;
            lanes.push((send, receive))
        }
        let (mut sent, mut done) = (0usize, 0usize);
        let mut finished = false;
        let mut recycled = R::default();
        loop {
            while !finished && sent - done < jobs * 2 {
                if let Some(item) = next()? {
                    lanes[sent % jobs]
                        .0
                        .send((item, std::mem::take(&mut recycled)))
                        .map_err(|_| "worker stopped")?;
                    sent += 1;
                } else {
                    finished = true
                }
            }
            if sent == done {
                return Ok(());
            }
            recycled = emit(
                lanes[done % jobs]
                    .1
                    .recv()
                    .map_err(|_| "worker stopped")??,
            )?;
            done += 1;
        }
    })
}

#[derive(Serialize, Debug)]
pub struct Receipt {
    pub pin: String,
    pub raw_bytes: u64,
    pub file_bytes: u64,
    pub tiles: usize,
    pub copied_tiles: usize,
    pub copied_without_decode: usize,
}
struct Writer<'a> {
    out: &'a mut File,
    shape: Shape,
    tiles: Vec<Tile>,
    index: Vec<u8>,
    count: usize,
    rows: u64,
    copied: usize,
    planes: Vec<u8>,
    decoded: Vec<u8>,
    reuse: bool,
}
impl Writer<'_> {
    fn copy(&mut self, t: CheckedTile) -> Fallible<()> {
        if !self.reuse {
            t.fill_validated(&mut self.planes, &mut self.decoded)?;
        }
        self.push(t.into_inner(), true)
    }
    fn push(&mut self, t: Tile, copied: bool) -> Fallible<()> {
        if self.count >= MAX_TILES {
            return Err("tile limit exceeded".into());
        }
        let n = t.len / self.shape.stride;
        self.shape.check_tile(self.rows, n)?;
        self.rows += n as u64;
        self.count += 1;
        self.copied += usize::from(copied);
        self.tiles.push(t);
        if self.tiles.len() == PAGE {
            self.flush()?
        }
        Ok(())
    }
    fn flush(&mut self) -> Fallible<()> {
        if self.tiles.is_empty() {
            return Ok(());
        }
        let mut table = Vec::with_capacity(self.tiles.len() * ENTRY);
        for tile in &self.tiles {
            table.extend(((tile.len / self.shape.stride) as u32).to_le_bytes());
            table.extend((tile.bytes.len() as u32).to_le_bytes());
            table.extend(tile.encoded);
            table.extend(tile.raw);
        }
        self.out.write_all(&table).map_err(err)?;
        for tile in self.tiles.drain(..) {
            self.out.write_all(&tile.bytes).map_err(err)?
        }
        self.index
            .extend(self.out.stream_position().map_err(err)?.to_le_bytes());
        self.index.extend(self.rows.to_le_bytes());
        self.index.extend(commitment(b'T', &table));
        Ok(())
    }
    fn finish(mut self) -> Fallible<Receipt> {
        if self.rows != self.shape.rows {
            return Err("incomplete checkpoint".into());
        }
        self.flush()?;
        let meta = serde_json::to_vec(&self.shape.geometry).map_err(|e| e.to_string())?;
        if meta.len() > 16384 {
            return Err("oversized geometry".into());
        }
        let mut root = Vec::with_capacity(16 + meta.len() + self.index.len() + TRAILER);
        root.extend(self.shape.tokens.to_le_bytes());
        root.extend((self.count as u32).to_le_bytes());
        root.extend((meta.len() as u32).to_le_bytes());
        root.extend(meta);
        root.extend(self.index);
        root.extend((root.len() as u32).to_le_bytes());
        root.extend(MAGIC);
        self.out.write_all(&root).map_err(err)?;
        self.out.sync_all().map_err(err)?;
        Ok(Receipt {
            pin: hex_digest(&commitment(b'R', &root)),
            raw_bytes: self.shape.bytes(),
            file_bytes: self.out.stream_position().map_err(err)?,
            tiles: self.count,
            copied_tiles: self.copied,
            copied_without_decode: if self.reuse { self.copied } else { 0 },
        })
    }
}
fn publish(
    path: &Path,
    shape: Shape,
    build: impl FnOnce(&mut Writer<'_>) -> Fallible<()>,
) -> Fallible<Receipt> {
    publish_checked(path, shape, build, |_| Ok(()))
}
fn publish_checked(
    path: &Path,
    shape: Shape,
    build: impl FnOnce(&mut Writer<'_>) -> Fallible<()>,
    check: impl FnOnce(&Receipt) -> Fallible<()>,
) -> Fallible<Receipt> {
    let mut receipt = None;
    write_staged(path, false, |out| {
        let mut w = Writer {
            out,
            shape,
            tiles: vec![],
            index: vec![],
            count: 0,
            rows: 0,
            copied: 0,
            planes: vec![],
            decoded: vec![],
            reuse: false,
        };
        build(&mut w)?;
        let result = w.finish()?;
        check(&result)?;
        receipt = Some(result);
        Ok(())
    })?;
    receipt.ok_or("missing receipt".into())
}
impl Paged {
    /// Pack stream-major little-endian 16-bit KV data. Zero disables the prefix cut.
    pub fn pack(
        input: &Path,
        out: &Path,
        g: Geometry,
        prefix: usize,
        jobs: usize,
    ) -> Fallible<Receipt> {
        let mut file = open_regular(input).map_err(err)?;
        let bytes = file.metadata().map_err(err)?.len();
        let stride = g.check()?;
        let shape = Shape::new(
            g.clone(),
            bytes / stride as u64 / (2 * g.layers.len()) as u64,
        )?;
        if bytes != shape.bytes() {
            return Err("partial row or uneven streams".into());
        }
        let tokens = shape.tokens;
        let rows = shape.rows;
        let step = tile_rows(stride, tokens, prefix);
        if prefix > BLOCK / stride || prefix as u64 > tokens {
            return Err("prefix exceeds tile or stream".into());
        }
        let per_stream = (tokens - prefix as u64).div_ceil(step as u64) + u64::from(prefix > 0);
        if per_stream * 2 * g.layers.len() as u64 > MAX_TILES as u64 {
            return Err("too many tiles".into());
        }
        publish(out, shape, |w| {
            let mut row = 0;
            ordered(
                jobs,
                || {
                    if row == rows {
                        return Ok(None);
                    }
                    let pos = row % tokens;
                    let n = if pos == 0 && prefix > 0 {
                        prefix
                    } else {
                        (tokens - pos).min(step as u64) as usize
                    };
                    let mut raw = vec![0; n * stride];
                    file.read_exact(&mut raw).map_err(err)?;
                    row += n as u64;
                    Ok(Some(raw))
                },
                |input, _: &mut (), ()| Tile::encode(&input),
                |tile| w.push(tile, false),
            )?;
            if file.metadata().map_err(err)?.len() != bytes {
                return Err("input length changed".into());
            }
            Ok(())
        })
    }
    // A serial reader can borrow the authenticated page and write directly
    // into private batches. No shared ownership or second output copy needed.
    fn walk_serial<const BATCH: usize>(
        &mut self,
        mut emit: impl FnMut(&[u8]) -> Fallible<()>,
    ) -> Fallible<()> {
        const { assert!(BATCH >= BLOCK) };
        let mut batch = vec![0; self.raw_bytes().min(BATCH as u64) as usize];
        let mut used = 0;
        let mut planes = Vec::new();
        // The root already bounded every span. Allocate once, even when
        // successive pages grow by just a few bytes.
        let mut previous = 0;
        let largest = self
            .pages
            .iter()
            .map(|p| {
                let size = p.end - previous;
                previous = p.end;
                size as usize
            })
            .max()
            .unwrap_or_default();
        let mut input = vec![0; largest];
        let mut records = Vec::with_capacity(PAGE);
        let mut start = 0;
        for page in 0..self.pages.len() {
            // open() bounds the complete page before any allocation or slicing.
            let table_len = (self.count - page * PAGE).min(PAGE) * ENTRY;
            let size = (self.pages[page].end - start) as usize;
            read_at(&mut self.file, start, &mut input[..size])?;
            let stride = self.shape.stride;
            self.parse_table(page, &input[..table_len], &mut records)?;
            let tile = |r: &Record| {
                let pos = (r.offset - start) as usize;
                Tile {
                    bytes: &input[pos..pos + r.len],
                    len: (r.rows.end - r.rows.start) as usize * stride,
                    raw: r.raw,
                    encoded: r.encoded,
                }
            };
            let mut decode = |item: CheckedTile<&[u8]>| -> Fallible<()> {
                let len = item.len();
                if used + len > batch.len() {
                    emit(&batch[..used])?;
                    used = 0;
                }
                item.decode_private(&mut planes, &mut batch[used..used + len])?;
                used += len;
                Ok(())
            };
            let remaining = records.as_slice();
            #[cfg(all(target_os = "linux", target_arch = "aarch64", target_endian = "little"))]
            let remaining = {
                let (pairs, tail) = remaining.as_chunks::<2>();
                for [a, b] in pairs {
                    for item in tile(a).validate_pair(tile(b))? {
                        decode(item)?;
                    }
                }
                tail
            };
            for r in remaining {
                decode(tile(r).validate()?)?;
            }
            start = self.pages[page].end;
        }
        emit(&batch[..used])
    }

    fn walk(&mut self, jobs: usize, mut emit: impl FnMut(&[u8]) -> Fallible<()>) -> Fallible<()> {
        let mut i = 0;
        let mut page = std::sync::Arc::new(Vec::new());
        let mut start = 0;
        ordered(
            jobs,
            || {
                if i == self.count {
                    return Ok(None);
                }
                let r = self.table(i / PAGE)?[i % PAGE].clone();
                if i % PAGE == 0 {
                    start = r.offset;
                    let len = (self.pages[i / PAGE].end - start) as usize;
                    // Single-worker walks and drained pages can recycle the
                    // allocation. A queued reader keeps its own immutable Arc.
                    if let Some(buf) = std::sync::Arc::get_mut(&mut page) {
                        buf.resize(len, 0);
                        read_at(&mut self.file, start, buf)?;
                    } else {
                        page = std::sync::Arc::new(read(&mut self.file, start, len)?);
                    }
                }
                let pos = (r.offset - start) as usize;
                i += 1;
                Ok(Some(Tile {
                    bytes: PageBytes {
                        data: page.clone(),
                        range: pos..pos + r.len,
                    },
                    len: (r.rows.end - r.rows.start) as usize * self.shape.stride,
                    raw: r.raw,
                    encoded: r.encoded,
                }))
            },
            Tile::decode,
            |v| {
                emit(&v)?;
                Ok(v)
            },
        )
    }
    pub fn verify(&mut self, jobs: usize) -> Fallible<()> {
        if jobs == 1 {
            return self.walk_serial::<BLOCK>(|_| Ok(()));
        }
        self.walk(jobs, |_| Ok(()))
    }
    /// Like LP01 restore_file, publish atomically without a persistence barrier.
    pub fn restore(&mut self, out: &Path, jobs: usize) -> Fallible<()> {
        write_staged(out, false, |f| {
            if jobs == 1 {
                return self.walk_serial::<{ 4 * BLOCK }>(|v| f.write_all(v).map_err(err));
            }
            let mut buffer = std::io::BufWriter::with_capacity(BLOCK, f);
            self.walk(jobs, |v| buffer.write_all(v).map_err(err))?;
            buffer.flush().map_err(err)
        })
    }
    fn visit(
        &mut self,
        r: Range<u64>,
        mut cb: impl FnMut(CheckedTile, Range<usize>) -> Fallible<()>,
    ) -> Fallible<()> {
        let mut pos = r.start;
        while pos < r.end {
            let record = self.locate(pos)?;
            let end = r.end.min(record.rows.end);
            let offset = |p: u64| (p - record.rows.start) as usize * self.shape.stride;
            let part = offset(pos)..offset(end);
            cb(self.load(&record)?, part)?;
            pos = end;
        }
        Ok(())
    }
    fn decode_record(
        &mut self,
        tile: &Record,
        mut spare: Vec<u8>,
        exact: bool,
    ) -> Fallible<Vec<u8>> {
        if self.input.len() < tile.len {
            self.input.resize(tile.len, 0);
        }
        let bytes = &mut self.input[..tile.len];
        read_at(&mut self.file, tile.offset, bytes)?;
        let checked = Tile {
            bytes: &*bytes,
            len: (tile.rows.end - tile.rows.start) as usize * self.shape.stride,
            raw: tile.raw,
            encoded: tile.encoded,
        }
        .validate()?;
        let cacheable = exact && checked.len() <= SmallWindows::MAX_TILE && bytes[0] != 0;
        if cacheable && let Some(hit) = self.windows.get(&tile.encoded, checked.len()) {
            if commitment(b'D', hit) != tile.raw {
                return Err("decoded digest mismatch".into());
            }
            return Ok(hit.to_vec());
        }
        checked.fill_validated(&mut self.planes, &mut spare)?;
        if cacheable {
            self.windows.remember(tile.encoded, &spare);
        }
        Ok(spare)
    }
    fn read_rows(
        &mut self,
        rows: Range<u64>,
        mut first: Option<Record>,
        cache: &mut Option<(u64, Vec<u8>)>,
        out: &mut impl Write,
    ) -> Fallible<()> {
        let mut pos = rows.start;
        while pos < rows.end {
            let tile = match first.take() {
                Some(record) => record,
                None => self.locate(pos)?,
            };
            if cache.as_ref().map(|x| x.0) != Some(tile.offset) {
                let spare = cache
                    .take()
                    .map(|(_, buf)| buf)
                    .unwrap_or_else(|| std::mem::take(&mut self.decoded));
                let data = self.decode_record(&tile, spare, false)?;
                *cache = Some((tile.offset, data));
            }
            let to = tile.rows.end.min(rows.end);
            let offset = |row: u64| (row - tile.rows.start) as usize * self.shape.stride;
            let decoded = &cache.as_ref().unwrap().1;
            out.write_all(&decoded[offset(pos)..offset(to)])
                .map_err(err)?;
            pos = to;
        }
        Ok(())
    }
    /// Return at most 16 MiB. No bytes escape until the entire request succeeds.
    pub fn window(&mut self, stream: usize, range: Range<u64>) -> Fallible<Vec<u8>> {
        let r = self.shape.range(stream, range)?;
        let bytes = (r.end - r.start) * self.shape.stride as u64;
        if bytes > 16 << 20 {
            return Err("use gather for windows above 16 MiB".into());
        }
        let first = self.locate(r.start)?;
        if first.rows == r {
            // The caller can own the verified tile directly. No scratch copy.
            return self.decode_record(&first, Vec::new(), true);
        }
        let mut out = Vec::with_capacity(bytes as usize);
        let mut cache = None;
        self.read_rows(r, Some(first), &mut cache, &mut out)?;
        if let Some((_, buf)) = cache {
            self.decoded = buf;
        }
        Ok(out)
    }
    /// Concatenate ranges in caller order and atomically publish one raw file.
    pub fn gather(&mut self, out: &Path, requests: &[(usize, Range<u64>)]) -> Fallible<u64> {
        if !(1..=256).contains(&requests.len()) {
            return Err("expected 1..256 ranges".into());
        }
        let mut bytes = 0;
        for (i, r) in requests {
            self.shape.range(*i, r.clone())?;
            bytes += (r.end - r.start) * self.shape.stride as u64;
            if bytes > LIMIT {
                return Err("gather exceeds output limit".into());
            }
        }
        write_staged(out, false, |f| {
            let mut cache = None;
            let mut buffer = std::io::BufWriter::with_capacity(64 * 1024, f);
            for (i, r) in requests {
                self.read_rows(
                    self.shape.range(*i, r.clone())?,
                    None,
                    &mut cache,
                    &mut buffer,
                )?;
            }
            if let Some((_, buf)) = cache {
                self.decoded = buf;
            }
            buffer.flush().map_err(err)?;
            buffer.get_ref().sync_all().map_err(err)
        })?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(raw: &[u8], codec: u8) -> Tile {
        let mut bytes = vec![codec];
        let lo: Vec<_> = raw.iter().step_by(2).copied().collect();
        let hi: Vec<_> = raw.iter().skip(1).step_by(2).copied().collect();
        match codec {
            0 => bytes.extend(raw),
            1 => bytes.extend(zstd_compress(&[lo, hi].concat(), 1).unwrap()),
            2 => {
                bytes.extend(lo);
                bytes.extend(zstd_compress(&hi, 1).unwrap());
            }
            _ => unreachable!(),
        }
        Tile {
            len: raw.len(),
            raw: commitment(b'D', raw),
            encoded: commitment(b'E', &bytes),
            bytes,
        }
    }
    #[test]
    fn scratch_reuse_handles_growth_shrink_and_codec_switches() {
        let mut planes = vec![0x99; BLOCK];
        let mut out = vec![0x77; BLOCK];
        let allocations = (planes.as_ptr(), out.as_ptr());
        for (codec, n) in [
            (1, BLOCK),
            (0, 2),
            (2, 4098),
            (1, 2046),
            (2, BLOCK),
            (0, 30),
        ] {
            let raw: Vec<_> = (0..n).map(|i| (i % 251) as u8).collect();
            out = fixture(&raw, codec).decode(&mut planes, out).unwrap();
            assert_eq!(out, raw);
            assert_eq!(allocations, (planes.as_ptr(), out.as_ptr()));
        }
    }

    #[test]
    fn recycled_storage_never_substitutes_for_verification() {
        let bytes = [42; 8192];
        let mut scratch = vec![42; BLOCK];
        for codec in [0, 1, 2] {
            for attack in 0..5 {
                let mut tile = fixture(&bytes, codec);
                match attack {
                    0 => tile.raw[0] ^= 1,
                    1 => tile.encoded[0] ^= 1,
                    2 => tile.len += 2,
                    3 => {
                        tile.bytes.extend(zstd_compress(&[], 1).unwrap());
                        tile.encoded = commitment(b'E', &tile.bytes);
                    }
                    _ => {
                        tile.bytes.pop();
                        tile.encoded = commitment(b'E', &tile.bytes);
                    }
                }
                assert!(tile.decode(&mut scratch, bytes.to_vec()).is_err());
                assert_eq!(
                    fixture(&bytes, codec)
                        .decode(&mut scratch, Vec::new())
                        .unwrap(),
                    bytes
                );
            }
        }
    }

    #[test]
    fn decoder_error_clears_previous_output() {
        let mut planes = vec![];
        let mut output = fixture(&[7; 8192], 1).decode(&mut planes, vec![]).unwrap();
        // One single-segment frame, eight declared bytes. Its last compressed
        // block has a one-byte body, too short to encode its sequences.
        let bytes = vec![1, 0x28, 0xb5, 0x2f, 0xfd, 0x20, 8, 0x0d, 0, 0, 0xff];
        let invalid = Tile {
            encoded: commitment(b'E', &bytes),
            raw: commitment(b'D', &[0; 8]),
            len: 8,
            bytes,
        };
        let checked = invalid.validate().unwrap();
        assert!(checked.fill_validated(&mut planes, &mut output).is_err());
        assert!(output.is_empty());
        assert_eq!(
            fixture(&[5; 512], 2).decode(&mut planes, output).unwrap(),
            [5; 512]
        );
    }

    #[test]
    fn exact_window_storage_is_bounded_and_adapts() {
        let mut cache = SmallWindows::default();
        for n in [2, SmallWindows::MAX_TILE, 8192] {
            let block = vec![7; n];
            for i in 0..300u16 {
                let key = commitment(b'E', &i.to_le_bytes());
                for _ in 0..4 {
                    cache.remember(key, &block);
                }
                assert!(cache.bytes <= SmallWindows::LIMIT);
                assert!(cache.entries.len() <= SmallWindows::MAX_ENTRIES);
                assert_eq!(
                    cache.bytes,
                    cache.entries.iter().map(|(_, v, _)| v.len()).sum::<usize>()
                );
                assert_eq!(
                    cache
                        .entries
                        .iter()
                        .filter(|(k, v, _)| *k == key && v.len() == n)
                        .count(),
                    1
                );
            }
            assert!(cache.entries.iter().all(|(_, v, _)| v.len() == n));
            assert_eq!(
                cache.entries.len(),
                SmallWindows::MAX_ENTRIES.min(SmallWindows::LIMIT / n)
            );
        }
        cache.remember([0; 32], &vec![0; SmallWindows::LIMIT + 1]);
        assert!(cache.get(&[0; 32], SmallWindows::LIMIT + 1).is_none());
    }

    #[test]
    fn exact_window_second_chance_and_collisions() {
        let mut cache = SmallWindows::default();
        let data = vec![8; SmallWindows::MAX_TILE];
        for i in 0..64 {
            for _ in 0..2 {
                cache.remember([i; 32], &data);
            }
        }
        assert!(cache.get(&[0; 32], data.len()).is_some());
        for _ in 0..2 {
            cache.remember([64; 32], &data);
        }
        assert!(cache.get(&[0; 32], data.len()).is_some());
        assert!(cache.get(&[1; 32], data.len()).is_none());
        let mut key = [65; 32];
        cache.remember(key, &data);
        key[31] ^= 1;
        cache.remember(key, &data);
        assert!(cache.get(&key, data.len()).is_none());
        for digest in [[65; 32], key] {
            cache.remember(digest, &data);
            assert!(cache.get(&digest, data.len()).is_some());
        }
        for i in 0..600u16 {
            cache.remember(commitment(b'E', &i.to_le_bytes()), &data);
        }
        assert_eq!(cache.seen.len(), 2 * SmallWindows::MAX_ENTRIES);
    }

    #[test]
    fn exact_admission_over_capacity_and_full_clock_rotation() {
        let mut cache = SmallWindows::default();
        let data = vec![2; 4096];
        // An oversized sweep never admits a one-off entry, even on repeat.
        for _ in 0..3 {
            for i in 0..640u16 {
                cache.remember(commitment(b'E', &i.to_le_bytes()), &data);
            }
            assert!(cache.entries.is_empty());
            assert_eq!(cache.seen.len(), 512);
        }
        for i in 0..256u16 {
            let hash = commitment(b'T', &i.to_le_bytes());
            cache.remember(hash, &data);
            cache.remember(hash, &data);
            assert!(cache.get(&hash, data.len()).is_some());
        }
        assert!(cache.entries.iter().all(|e| e.2));
        for _ in 0..2 {
            cache.remember([17; 32], &data);
        }
        assert_eq!(cache.entries.len(), 256);
        assert!(cache.entries.iter().all(|e| !e.2));
        assert_eq!(cache.get(&[17; 32], data.len()), Some(data.as_slice()));
    }

    #[test]
    fn exact_hits_recheck_source_and_decoded_bytes() {
        let dir = std::env::temp_dir().join(format!("qatq-window-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("checkpoint");
        let shape = Shape::new(
            serde_json::from_str(&format!(
                r#"{{"identity":"{}","layers":[0],"heads":[0],"width":4,"dtype":"F16"}}"#,
                "0".repeat(64)
            ))
            .unwrap(),
            512,
        )
        .unwrap();
        let raw = vec![3; 4096];
        for codec in 0..=2 {
            let r = publish(&file, shape.clone(), |w| {
                w.push(fixture(&raw, codec), false)?;
                // Same payload, deliberately different authenticated raw commitment.
                let mut other = fixture(&raw, codec);
                other.raw[0] ^= 1;
                w.push(other, false)
            })
            .unwrap();
            let mut reader = Paged::open(&file, &r.pin).unwrap();
            assert_eq!(reader.window(0, 0..512).unwrap(), raw);
            assert!(reader.windows.entries.is_empty());
            assert_eq!(reader.window(0, 0..512).unwrap(), raw);
            if codec == 0 {
                assert!(reader.windows.entries.is_empty() && reader.windows.seen.is_empty());
                drop(reader);
                std::fs::remove_file(&file).unwrap();
                continue;
            }
            assert_eq!(reader.windows.entries.len(), 1);
            assert!(reader.window(1, 0..512).is_err());
            reader.windows.entries[0].1[0] ^= 1;
            assert!(reader.window(0, 0..512).is_err());
            reader.windows.entries[0].1[0] ^= 1;
            assert_eq!(reader.window(0, 0..512).unwrap(), raw);
            let mut bytes = std::fs::read(&file).unwrap();
            bytes[2 * ENTRY + 1] ^= 1;
            std::fs::write(&file, bytes).unwrap();
            assert!(reader.window(0, 0..512).is_err());
            drop(reader);
            std::fs::remove_file(&file).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn private_decode_requires_exact_even_lengths() {
        for codec in 0..=2 {
            let mut tile = fixture(&[1; 16], codec);
            tile.len = 15;
            assert!(tile.validate().is_err());
            let checked = fixture(&[1; 16], codec).validate().unwrap();
            assert!(checked.decode_private(&mut vec![], &mut [0; 14]).is_err());
        }
    }

    #[test]
    fn serial_batches_reuse_dirty_pages_and_isolate_final_digest_failure() {
        let dir = std::env::temp_dir().join(format!("qatq-batches-{}", getrandom::u64().unwrap()));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("checkpoint");
        let out = dir.join("result");
        // Each stream has 33 tiles. V starts partway through page two.
        let lengths = [32776usize; 16]
            .into_iter()
            .chain([65544; 17])
            .collect::<Vec<_>>();
        let tokens = lengths.iter().sum::<usize>() / 8;
        let shape = Shape::new(
            serde_json::from_str(&format!(
                r#"{{"identity":"{}","layers":[0],"heads":[0],"width":4,"dtype":"F16"}}"#,
                "0".repeat(64)
            ))
            .unwrap(),
            tokens as u64,
        )
        .unwrap();
        for corrupt in [false, true] {
            let mut raw = Vec::new();
            let receipt = publish(&file, shape.clone(), |writer| {
                for (i, &len) in lengths.iter().chain(&lengths).enumerate() {
                    let start = raw.len();
                    raw.extend((0..len).map(|j| ((j + i) % 251) as u8));
                    let mut tile = fixture(&raw[start..], (i % 3) as u8);
                    if corrupt && i == 65 {
                        tile.raw[0] ^= 1;
                    }
                    writer.push(tile, false)?;
                }
                Ok(())
            })
            .unwrap();
            let mut reader = Paged::open(&file, &receipt.pin).unwrap();
            if corrupt {
                assert_eq!(
                    reader.restore(&out, 1).unwrap_err(),
                    "decoded digest mismatch"
                );
                assert!(reader.verify(1).is_err());
                assert!(!out.exists());
            } else {
                reader.verify(1).unwrap();
                reader.restore(&out, 1).unwrap();
                assert_eq!(std::fs::read(&out).unwrap(), raw);
                std::fs::remove_file(&out).unwrap();
            }
            drop(reader);
            std::fs::remove_file(&file).unwrap();
        }
        // Fails if any staging files remain.
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn adaptive_cut_respects_stride_tail_and_hard_cap() {
        assert_eq!(tile_rows(256, 164, 8), 140);
        assert_eq!(tile_rows(2048, 164, 8), 128);
        for stride in [2, 256, 512, 1024, 2048, 4096, BLOCK] {
            for tokens in [127, 128, 129, 160, 256, 257, 4096] {
                for prefix in [0, 1, 8, 32, 127] {
                    let step = tile_rows(stride, tokens, prefix);
                    assert!(step > 0 && step * stride <= BLOCK);
                }
            }
        }
    }
}
