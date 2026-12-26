//! Seekable, bounded-memory checkpoints for ordered K,V streams.
//! Callers must protect the pin independently and use immutable local files.
use super::{Fallible, Geometry, err, sealed::tile_digest, write_staged};
use crate::checkpoint::{hex_digest, open_regular};
use crate::fast_paths::{zstd_compress, zstd_decompress_exact};
use serde::Serialize;
use std::{
    fs::File,
    io::{Read, Seek, Write},
    ops::Range,
    path::Path,
};

mod cli;
mod edit;
pub use cli::{HELP, run};
pub use edit::Difference;

const MAGIC: &[u8; 8] = b"QATQPX01";
const BLOCK: usize = 256 * 1024;
const PAGE: usize = 32;
const ENTRY: usize = 72;
const DESC: usize = 48;
const MAX_TILES: usize = 1 << 22;
const MAX_ROOT: usize = 8 << 20;
const LIMIT: u64 = 128 << 30;
const TRAILER: usize = 12;
type Hash = [u8; 32];

// Domain-separate the four uses without copying the full payload.
fn commitment(domain: u8, bytes: &[u8]) -> Hash {
    let mut message = [0u8; 41];
    message[..8].copy_from_slice(MAGIC);
    message[8] = domain;
    message[9..].copy_from_slice(&tile_digest(bytes));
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
    #[cfg(unix)]
    std::os::unix::fs::FileExt::read_exact_at(file, &mut b, at).map_err(err)?;
    #[cfg(not(unix))]
    {
        file.seek(std::io::SeekFrom::Start(at)).map_err(err)?;
        file.read_exact(&mut b).map_err(err)?;
    }
    Ok(b)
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
fn tile_rows(stride: usize, tokens: u64) -> usize {
    let target = if tokens <= 256 {
        128
    } else {
        (65536 / stride).max(128)
    };
    target.min(BLOCK / stride)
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
/// A pinned root and up to eight cached page tables. Open checks the index root only.
pub struct Paged {
    file: File,
    shape: Shape,
    pages: Vec<Page>,
    count: usize,
    cache: [Option<(usize, Vec<Record>)>; 8],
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
    fn table(&mut self, i: usize) -> Fallible<&[Record]> {
        if self.cache[i % 8].as_ref().map(|c| c.0) != Some(i) {
            let page = &self.pages[i];
            let (mut pos, mut row) = if i == 0 {
                (0, 0)
            } else {
                (self.pages[i - 1].end, self.pages[i - 1].rows)
            };
            let size = (self.count - i * PAGE).min(PAGE) * ENTRY;
            let b = read(&mut self.file, pos, size)?;
            if commitment(b'T', &b) != page.hash {
                return Err("page table digest mismatch".into());
            }
            pos += size as u64;
            let mut records = Vec::with_capacity(PAGE);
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
            self.cache[i % 8] = Some((i, records));
        }
        Ok(&self.cache[i % 8].as_ref().unwrap().1)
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
    fn load(&mut self, r: &Record) -> Fallible<Tile> {
        let tile = self.fetch(r)?;
        tile.validate()?;
        Ok(tile)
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
    fn encode(raw: Vec<u8>) -> Fallible<Self> {
        let len = raw.len();
        let mut planes = vec![0; len];
        let (lo, hi) = planes.split_at_mut(len / 2);
        for ((word, a), b) in raw.chunks_exact(2).zip(lo.iter_mut()).zip(hi.iter_mut()) {
            *a = word[0];
            *b = word[1]
        }
        // A separate frame for the high plane avoids routing the low
        // bytes through the decoder. Try a joint frame for structured data.
        let high = zstd_compress(hi, 1).map_err(err)?;
        let mut bytes = Vec::with_capacity(len + 1);
        if high.len() < hi.len() {
            bytes.push(2);
            bytes.extend_from_slice(lo);
            bytes.extend(high);
        } else {
            bytes.push(0);
            bytes.extend_from_slice(&raw)
        }
        // A 512-byte probe avoids a second full compression pass on
        // incompressible low planes. This only influences encoding choice.
        let sample = &lo[..lo.len().min(512)];
        if sample.len() < 512
            || zstd_compress(sample, 1).map_err(err)?.len() < sample.len()
            || lo == hi
        {
            let frame = zstd_compress(&planes, 1).map_err(err)?;
            if frame.len() + 1 < bytes.len().saturating_sub(bytes.len() / 128) {
                bytes.clear();
                bytes.push(1);
                bytes.extend(frame);
            }
        }
        Ok(Self {
            encoded: commitment(b'E', &bytes),
            bytes,
            len,
            raw: commitment(b'D', &raw),
        })
    }
}
impl<B: std::ops::Deref<Target = [u8]>> Tile<B> {
    fn validate(&self) -> Fallible<()> {
        if commitment(b'E', &self.bytes) != self.encoded {
            return Err("encoded digest mismatch".into());
        }
        match &self.bytes[..] {
            [0, ..] if self.len + 1 == self.bytes.len() => Ok(()),
            [1, frame @ ..] if crate::fast_paths::zstd_frame_matches(frame, self.len) => Ok(()),
            [2, data @ ..]
                if data.len() > self.len / 2
                    && crate::fast_paths::zstd_frame_matches(
                        &data[self.len / 2..],
                        self.len / 2,
                    ) =>
            {
                Ok(())
            }
            _ => Err("invalid tile codec or frame".into()),
        }
    }
    fn decode(self) -> Fallible<Vec<u8>> {
        self.validate()?;
        self.decode_validated()
    }
    fn decode_validated(&self) -> Fallible<Vec<u8>> {
        let raw = if self.bytes[0] == 0 {
            self.bytes[1..].to_vec()
        } else {
            let split;
            let (lo, hi) = if self.bytes[0] == 2 {
                let (lo, frame) = self.bytes[1..].split_at(self.len / 2);
                split = zstd_decompress_exact(frame, self.len / 2).map_err(err)?;
                (lo, split.as_slice())
            } else {
                split = zstd_decompress_exact(&self.bytes[1..], self.len).map_err(err)?;
                split.split_at(self.len / 2)
            };
            let mut out = vec![0; self.len];
            crate::fast_paths::untranspose_u16_le_into(hi, lo, false, &mut out);
            out
        };
        if commitment(b'D', &raw) != self.raw {
            return Err("decoded digest mismatch".into());
        }
        Ok(raw)
    }
}

/// A single producer feeds at most two tiles per worker and drains in order.
/// Dropping the channels on error unblocks all workers before staging ends.
fn ordered<A: Send, B: Send>(
    jobs: usize,
    mut next: impl FnMut() -> Fallible<Option<A>>,
    work: fn(A) -> Fallible<B>,
    mut emit: impl FnMut(B) -> Fallible<()>,
) -> Fallible<()> {
    if !(1..=8).contains(&jobs) {
        return Err("workers must be 1..8".into());
    }
    if jobs == 1 {
        while let Some(v) = next()? {
            emit(work(v)?)?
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
                    for item in input {
                        if output.send(work(item)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(err)?;
            lanes.push((send, receive))
        }
        let (mut sent, mut done) = (0usize, 0usize);
        let mut finished = false;
        loop {
            while !finished && sent - done < jobs * 2 {
                if let Some(item) = next()? {
                    lanes[sent % jobs]
                        .0
                        .send(item)
                        .map_err(|_| "worker stopped")?;
                    sent += 1;
                } else {
                    finished = true
                }
            }
            if sent == done {
                return Ok(());
            }
            emit(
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
    reuse: bool,
}
impl Writer<'_> {
    fn push(&mut self, t: Tile, copied: bool) -> Fallible<()> {
        if self.count >= MAX_TILES {
            return Err("tile limit exceeded".into());
        }
        if copied && !self.reuse {
            t.decode_validated()?;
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
            reuse: false,
        };
        build(&mut w)?;
        receipt = Some(w.finish()?);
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
        let step = tile_rows(stride, tokens);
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
                Tile::encode,
                |tile| w.push(tile, false),
            )?;
            if file.metadata().map_err(err)?.len() != bytes {
                return Err("input length changed".into());
            }
            Ok(())
        })
    }
    fn walk(&mut self, jobs: usize, emit: impl FnMut(Vec<u8>) -> Fallible<()>) -> Fallible<()> {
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
                    page = std::sync::Arc::new(read(&mut self.file, start, len)?);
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
            emit,
        )
    }
    pub fn verify(&mut self, jobs: usize) -> Fallible<()> {
        self.walk(jobs, |_| Ok(()))
    }
    /// Like LP01 restore_file, publish atomically without a persistence barrier.
    pub fn restore(&mut self, out: &Path, jobs: usize) -> Fallible<()> {
        write_staged(out, false, |f| {
            let mut buffer = std::io::BufWriter::with_capacity(64 * 1024, f);
            self.walk(jobs, |v| buffer.write_all(&v).map_err(err))?;
            buffer.flush().map_err(err)
        })
    }
    fn visit(
        &mut self,
        r: Range<u64>,
        mut cb: impl FnMut(Tile, Range<usize>) -> Fallible<()>,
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
    fn read_rows(
        &mut self,
        rows: Range<u64>,
        cache: &mut Option<(u64, Vec<u8>)>,
        out: &mut impl Write,
    ) -> Fallible<()> {
        let mut pos = rows.start;
        while pos < rows.end {
            let tile = self.locate(pos)?;
            if cache.as_ref().map(|x| x.0) != Some(tile.offset) {
                *cache = Some((tile.offset, self.fetch(&tile)?.decode()?));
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
        let mut out = Vec::with_capacity(bytes as usize);
        self.read_rows(r, &mut None, &mut out)?;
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
                self.read_rows(self.shape.range(*i, r.clone())?, &mut cache, &mut buffer)?;
            }
            buffer.flush().map_err(err)?;
            buffer.get_ref().sync_all().map_err(err)
        })?;
        Ok(bytes)
    }
}
