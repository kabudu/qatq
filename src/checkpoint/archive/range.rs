//! Authenticated partial reads and optional repair for an existing archive.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fs::File,
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::Path,
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use super::{Archive, ArchiveError, MAGIC as ARCHIVE_MAGIC, Object, io_error, valid_name};
use crate::checkpoint::{
    Dtype, MAX_BLOCK, MAX_BLOCKS, MAX_FORMAT, Span, decode_delta_sized, decode_object_sized,
    digest, is_digest, open_regular, write_staged,
};

const MAGIC: &[u8; 8] = b"QATQIDX1";
const PAGE_BLOCKS: usize = 64;
const MAX_PAGE: usize = 128 * 1024;
const STRIPE: usize = 8;
const CACHE_ENTRIES: usize = 4;
const READ_WINDOW: usize = 8;
const MAX_READ: u64 = 4 * 1024 * 1024;
const MAX_GAP: u64 = 4 * 1024;
const MAX_OVERFETCH: u64 = 16 * 1024;
const MAX_REJECTED_READS: u8 = 2;

/// Fills a requested byte range from an immutable object. A short read must be
/// reported as an error. Implementations can read remote ranges or local files.
pub trait RangeRead {
    /// Read precisely the range described by the offset and destination length.
    ///
    /// # Errors
    /// Returns an error when the complete range is unavailable.
    fn read_exact_at(&mut self, offset: u64, destination: &mut [u8]) -> io::Result<()>;
}

impl RangeRead for File {
    fn read_exact_at(&mut self, offset: u64, destination: &mut [u8]) -> io::Result<()> {
        self.seek(SeekFrom::Start(offset))?;
        self.read_exact(destination)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Blob {
    offset: u64,
    len: usize,
    sha: String,
}

impl Blob {
    fn within(&self, first: u64, end: u64, limit: usize) -> bool {
        self.offset >= first
            && self.len > 0
            && self.len <= limit
            && is_digest(&self.sha)
            && self
                .offset
                .checked_add(self.len as u64)
                .is_some_and(|n| n <= end)
    }

    fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.len as u64
    }

    fn buffered<'a>(&self, reads: &'a [ReadBuffer]) -> Option<&'a [u8]> {
        reads
            .iter()
            .rev()
            .filter_map(|read| read.get(self.offset, self.len))
            .find(|bytes| digest(bytes) == self.sha)
    }

    fn checked(&self, source: &mut impl RangeRead) -> Result<Vec<u8>, String> {
        let bytes = fetch(source, self.offset, self.len)?;
        if digest(&bytes) != self.sha {
            return Err("range digest mismatch".into());
        }
        Ok(bytes)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Directory {
    name: String,
    blocks: usize,
    pages: Vec<Blob>,
    tensors: BTreeMap<String, Vec<TokenPage>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenPage {
    page: usize,
    first: u64,
    end: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Root {
    archive_len: u64,
    payload_end: u64,
    snapshots: Vec<Directory>,
    repair: Vec<Blob>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Protection {
    stripe: usize,
    sha: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    offset: u64,
    encoded_len: usize,
    dtype: Dtype,
    len: usize,
    digest: String,
    protection: Option<Protection>,
}

impl Payload {
    fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.encoded_len as u64
    }

    fn within(&self, end: u64, stripes: usize, delta: bool) -> bool {
        let width = self
            .dtype
            .tensor()
            .map_or(1, crate::TensorDType::element_width);
        self.len > 0
            && self.len <= MAX_BLOCK
            && self.len.is_multiple_of(width)
            && self.encoded_len > 0
            && self.encoded_len <= self.len + usize::from(!delta)
            && self.offset >= ARCHIVE_MAGIC.len() as u64
            && self
                .offset
                .checked_add(self.encoded_len as u64)
                .is_some_and(|n| n <= end)
            && is_digest(&self.digest)
            && self
                .protection
                .as_ref()
                .is_none_or(|p| p.stripe < stripes && is_digest(&p.sha))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    span: Span,
    object: Payload,
    base: Option<Payload>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Repair {
    members: Vec<Blob>,
    parity: Blob,
}

/// An authenticated directory that loads only the pages and payloads a read needs.
pub struct RangeArchive<I, A> {
    index: I,
    archive: A,
    root: Root,
    root_offset: u64,
    base_cache: VecDeque<(Payload, Arc<Vec<u8>>)>,
    page_cache: VecDeque<(usize, usize, Arc<[Entry]>)>,
}

impl<I: RangeRead, A: RangeRead> RangeArchive<I, A> {
    /// Open an immutable archive and companion index using a trusted root SHA-256.
    ///
    /// # Errors
    /// Returns an error for an unsupported or malformed index, mismatched file
    /// sizes, a failed positional read or an untrusted root.
    pub fn open(
        mut index: I,
        index_len: u64,
        mut archive: A,
        archive_len: u64,
        root_sha: &str,
    ) -> Result<Self, ArchiveError> {
        if index_len < 16
            || !is_digest(root_sha)
            || fetch(&mut index, 0, 8)? != MAGIC
            || fetch(&mut archive, 0, 8)? != ARCHIVE_MAGIC
        {
            return Err("invalid archive range index header or root digest"
                .to_owned()
                .into());
        }
        let footer: [u8; 8] = fetch(&mut index, index_len - 8, 8)?
            .try_into()
            .expect("fixed footer size");
        let root_len = u64::from_le_bytes(footer);
        if root_len == 0 || root_len > MAX_FORMAT as u64 || root_len > index_len - 16 {
            return Err("archive range root exceeds bounds".to_owned().into());
        }
        let root_offset = index_len - 8 - root_len;
        let bytes = fetch(&mut index, root_offset, root_len as usize)?;
        if digest(&bytes) != root_sha {
            return Err("archive range root digest mismatch".to_owned().into());
        }
        let root: Root = parse(&bytes)?;
        validate_root(&root, archive_len, root_offset)?;
        Ok(Self {
            index,
            archive,
            root,
            root_offset,
            base_cache: VecDeque::new(),
            page_cache: VecDeque::new(),
        })
    }

    /// Read a verified zero-based block from a named snapshot.
    ///
    /// # Errors
    /// Returns an error if the block cannot be found, fetched or authenticated.
    pub fn read_block(&mut self, snapshot: &str, block: usize) -> Result<Vec<u8>, ArchiveError> {
        let id = self.snapshot(snapshot, block..block.saturating_add(1))?;
        let page = self.page(id, block / PAGE_BLOCKS)?;
        Ok(self.read_entry(
            &page[block % PAGE_BLOCKS],
            &mut Vec::new(),
            &mut Coalescing::default(),
        )?)
    }

    /// Restore a nonempty half-open range of block indices to a new file.
    ///
    /// # Errors
    /// Returns an error for invalid ranges, failed verification, or inability
    /// to publish the output. A partial output is never published.
    pub fn restore_range(
        &mut self,
        snapshot: &str,
        blocks: Range<usize>,
        output: &Path,
    ) -> Result<(), ArchiveError> {
        let id = self.snapshot(snapshot, blocks.clone())?;
        write_staged(output, false, |file| {
            let mut output = BufWriter::with_capacity(128 * 1024, file);
            let mut coalescing = Coalescing::default();
            for p in blocks.start / PAGE_BLOCKS..=(blocks.end - 1) / PAGE_BLOCKS {
                let page = self.page(id, p)?;
                let start = blocks.start.saturating_sub(p * PAGE_BLOCKS);
                let stop = (blocks.end - p * PAGE_BLOCKS).min(page.len());
                self.write_entries(page[start..stop].iter(), &mut output, &mut coalescing)?;
            }
            output.flush().map_err(io_error)
        })?;
        Ok(())
    }

    /// Restore whole blocks of a tensor that intersect a half-open token range.
    ///
    /// # Errors
    /// Returns an error for a range with no matching blocks, failed verification,
    /// or inability to publish the complete selected output.
    pub fn restore_tensor_range(
        &mut self,
        snapshot: &str,
        tensor: &str,
        tokens: Range<u64>,
        output: &Path,
    ) -> Result<(), ArchiveError> {
        let id = self.snapshot(snapshot, 0..1)?;
        let tensor_pages = self.root.snapshots[id]
            .tensors
            .get(tensor)
            .ok_or_else(|| "unknown archive tensor".to_owned())?;
        if tokens.start >= tokens.end {
            return Err("empty token range".to_owned().into());
        }
        let pages: Vec<_> = tensor_pages
            .iter()
            .skip_while(|page| page.end <= tokens.start)
            .take_while(|page| page.first < tokens.end)
            .map(|page| page.page)
            .collect();
        if pages.is_empty() {
            return Err("no tensor blocks intersect token range".to_owned().into());
        }
        write_staged(output, false, |file| {
            let mut output = BufWriter::with_capacity(128 * 1024, file);
            let mut coalescing = Coalescing::default();
            let mut written = false;
            for page in pages {
                let entries = self.page(id, page)?;
                written |= self.write_entries(
                    entries.iter().filter(|entry| {
                        entry.span.name == tensor
                            && entry.span.first_token < tokens.end
                            && entry.span.first_token + entry.span.token_count > tokens.start
                    }),
                    &mut output,
                    &mut coalescing,
                )?;
            }
            if !written {
                return Err("no tensor blocks intersect token range".into());
            }
            output.flush().map_err(io_error)
        })?;
        Ok(())
    }

    fn snapshot(&self, name: &str, range: Range<usize>) -> Result<usize, String> {
        let id = self
            .root
            .snapshots
            .iter()
            .position(|s| s.name == name)
            .ok_or("unknown range snapshot")?;
        if range.start >= range.end || range.end > self.root.snapshots[id].blocks {
            return Err("archive block range exceeds snapshot".into());
        }
        Ok(id)
    }

    fn page(&mut self, id: usize, page: usize) -> Result<Arc<[Entry]>, String> {
        if let Some(position) = self
            .page_cache
            .iter()
            .position(|(cached_id, cached_page, _)| (*cached_id, *cached_page) == (id, page))
        {
            let entry = self
                .page_cache
                .remove(position)
                .expect("matched cache entry");
            let contents = Arc::clone(&entry.2);
            self.page_cache.push_front(entry);
            return Ok(contents);
        }
        let snapshot = &self.root.snapshots[id];
        let entries: Vec<Entry> = parse(&snapshot.pages[page].checked(&mut self.index)?)?;
        if entries.len() != (snapshot.blocks - page * PAGE_BLOCKS).min(PAGE_BLOCKS)
            || entries.iter().any(|e| {
                !valid_name(&e.span.name)
                    || e.span.token_count == 0
                    || e.span.first_token.checked_add(e.span.token_count).is_none()
                    || e.span.len != e.object.len
                    || e.span.dtype != e.object.dtype
                    || !e.object.within(
                        self.root.payload_end,
                        self.root.repair.len(),
                        e.base.is_some(),
                    )
                    || e.base.as_ref().is_some_and(|b| {
                        !b.within(self.root.payload_end, self.root.repair.len(), false)
                            || b.offset
                                .checked_add(b.encoded_len as u64)
                                .is_none_or(|end| end > e.object.offset)
                            || b.dtype != e.object.dtype
                            || b.len != e.object.len
                    })
            })
        {
            return Err("invalid archived range page".into());
        }
        let entries: Arc<[Entry]> = entries.into();
        self.page_cache.push_front((id, page, Arc::clone(&entries)));
        self.page_cache.truncate(CACHE_ENTRIES);
        Ok(entries)
    }

    fn write_entries<'a>(
        &mut self,
        mut entries: impl Iterator<Item = &'a Entry>,
        output: &mut impl Write,
        coalescing: &mut Coalescing,
    ) -> Result<bool, String> {
        let mut wrote = false;
        let mut window = Vec::with_capacity(READ_WINDOW);
        loop {
            window.extend(entries.by_ref().take(READ_WINDOW));
            if window.is_empty() {
                return Ok(wrote);
            }
            let mut reads = self.prefetch(&window, coalescing);
            for entry in window.drain(..) {
                output
                    .write_all(&self.read_entry(entry, &mut reads, coalescing)?)
                    .map_err(io_error)?;
            }
            wrote = true;
        }
    }

    fn prefetch(&mut self, entries: &[&Entry], coalescing: &mut Coalescing) -> Vec<ReadBuffer> {
        if entries.len() < 2 || !coalescing.enabled() {
            return Vec::new();
        }
        let ranges = entries.iter().flat_map(|entry| {
            let base = entry
                .base
                .as_ref()
                .filter(|base| self.base_position(base).is_none());
            std::iter::once(&entry.object)
                .chain(base)
                .map(Payload::range)
        });
        let requests = ranges.collect();
        coalescing.read(&mut self.archive, requests)
    }

    fn base_position(&self, base: &Payload) -> Option<usize> {
        self.base_cache.iter().position(|(previous, _)| {
            previous.digest == base.digest
                && previous.len == base.len
                && previous.dtype == base.dtype
        })
    }

    fn read_entry(
        &mut self,
        entry: &Entry,
        reads: &mut Vec<ReadBuffer>,
        coalescing: &mut Coalescing,
    ) -> Result<Vec<u8>, String> {
        let object = &entry.object;
        let Some(base) = &entry.base else {
            return self.decode_payload(object, reads, coalescing, |encoded| {
                decode_object_sized(encoded, object.dtype, object.len, &object.digest)
            });
        };
        let cached = if let Some(position) = self.base_position(base) {
            self.base_cache
                .remove(position)
                .expect("matched cache entry")
        } else {
            let raw = self.decode_payload(base, reads, coalescing, |encoded| {
                decode_object_sized(encoded, base.dtype, base.len, &base.digest)
            })?;
            (base.clone(), Arc::new(raw))
        };
        let raw = Arc::clone(&cached.1);
        self.base_cache.push_front(cached);
        self.base_cache.truncate(CACHE_ENTRIES);
        self.decode_payload(object, reads, coalescing, |encoded| {
            decode_delta_sized(encoded, &raw, object.dtype, object.len, &object.digest)
        })
    }

    fn decode_payload(
        &mut self,
        payload: &Payload,
        reads: &mut Vec<ReadBuffer>,
        coalescing: &mut Coalescing,
        decode: impl Fn(&[u8]) -> Result<Vec<u8>, String>,
    ) -> Result<Vec<u8>, String> {
        if let Some(bytes) = reads
            .iter()
            .rev()
            .find_map(|read| read.get(payload.offset, payload.encoded_len))
            && payload
                .protection
                .as_ref()
                .is_none_or(|p| digest(bytes) == p.sha)
            && let Ok(raw) = decode(bytes)
        {
            return Ok(raw);
        }
        // Retry a selected object precisely before resorting to parity.
        let encoded = self.read_payload(payload, reads, coalescing)?;
        let raw = decode(&encoded)?;
        // Only protected objects can contribute to another repair in this window.
        if payload.protection.is_some() {
            reads.push(ReadBuffer {
                offset: payload.offset,
                bytes: encoded,
            });
        }
        Ok(raw)
    }

    fn read_payload(
        &mut self,
        p: &Payload,
        reads: &[ReadBuffer],
        coalescing: &mut Coalescing,
    ) -> Result<Vec<u8>, String> {
        let result = fetch(&mut self.archive, p.offset, p.encoded_len);
        let Some(protection) = &p.protection else {
            return result;
        };
        if let Ok(bytes) = result
            && digest(&bytes) == protection.sha
        {
            return Ok(bytes);
        }
        let stripe: Repair = parse(&self.root.repair[protection.stripe].checked(&mut self.index)?)?;
        let mut target = None;
        let mut end = ARCHIVE_MAGIC.len() as u64;
        if stripe.members.is_empty()
            || stripe.members.len() > STRIPE
            || !stripe.parity.within(8, self.root_offset, MAX_BLOCK + 1)
        {
            return Err("invalid archive repair stripe".into());
        }
        for (i, blob) in stripe.members.iter().enumerate() {
            if !blob.within(end, self.root.payload_end, stripe.parity.len) {
                return Err("invalid archive repair member bounds".into());
            }
            end = blob.offset + blob.len as u64;
            if blob.offset == p.offset && blob.len == p.encoded_len && blob.sha == protection.sha {
                target = Some(i);
            }
        }
        let target = target.ok_or("repair stripe does not contain target object")?;
        let mut repaired = stripe.parity.checked(&mut self.index)?;
        // A range buffer can include unrelated or corrupt bytes. Verify each
        // surviving member against the stripe descriptor before applying parity.
        let mut missing = Vec::new();
        for (i, blob) in stripe.members.iter().enumerate() {
            if i == target {
                continue;
            }
            if let Some(bytes) = blob.buffered(reads) {
                xor(&mut repaired, bytes);
            } else {
                missing.push(blob);
            }
        }
        let siblings = coalescing.read(
            &mut self.archive,
            missing.iter().map(|blob| blob.range()).collect(),
        );
        for blob in missing {
            if let Some(bytes) = blob.buffered(&siblings) {
                xor(&mut repaired, bytes);
            } else {
                xor(&mut repaired, &blob.checked(&mut self.archive)?);
            }
        }
        repaired.truncate(p.encoded_len);
        if digest(&repaired) != protection.sha {
            return Err("reconstructed archive object failed authentication".into());
        }
        Ok(repaired)
    }
}

#[derive(Default)]
struct Coalescing {
    rejected: u8,
}

impl Coalescing {
    fn enabled(&self) -> bool {
        self.rejected < MAX_REJECTED_READS
    }

    fn read(
        &mut self,
        source: &mut impl RangeRead,
        mut requests: Vec<Range<u64>>,
    ) -> Vec<ReadBuffer> {
        if !self.enabled() || requests.len() < 2 {
            return Vec::new();
        }
        requests.sort_unstable_by_key(|range| (range.start, range.end));
        let mut reads = Vec::new();
        let mut cursor = requests.into_iter().peekable();
        while let Some(mut merged) = cursor.next() {
            let mut count = 1;
            let mut overfetch = 0;
            while let Some(next) = cursor.peek() {
                let end = merged.end.max(next.end);
                let gap = next.start.saturating_sub(merged.end);
                let len = end - merged.start;
                if len > MAX_READ || gap > MAX_GAP || overfetch + gap > MAX_OVERFETCH.min(len / 9) {
                    break;
                }
                overfetch += gap;
                merged.end = end;
                cursor.next();
                count += 1;
            }
            // Isolated ranges and rejected speculative reads use exact reads.
            if count > 1 {
                match fetch(source, merged.start, (merged.end - merged.start) as usize) {
                    Ok(bytes) => reads.push(ReadBuffer {
                        offset: merged.start,
                        bytes,
                    }),
                    Err(_) => {
                        self.rejected += 1;
                        if !self.enabled() {
                            break;
                        }
                    }
                }
            }
        }
        reads
    }
}

struct ReadBuffer {
    offset: u64,
    bytes: Vec<u8>,
}

impl ReadBuffer {
    fn get(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let start = usize::try_from(offset.checked_sub(self.offset)?).ok()?;
        self.bytes.get(start..start.checked_add(len)?)
    }
}

fn fetch(source: &mut impl RangeRead, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut bytes = vec![0; len];
    source.read_exact_at(offset, &mut bytes).map_err(io_error)?;
    Ok(bytes)
}

fn parse<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("range index: {e}"))
}

fn validate_root(root: &Root, archive_len: u64, root_offset: u64) -> Result<(), String> {
    let mut blocks = 0;
    let mut names = std::collections::HashSet::new();
    let mut tensor_pages = 0;
    if root.archive_len != archive_len
        || root.payload_end < 8
        || root.payload_end > archive_len
        || root.snapshots.is_empty()
        || root.snapshots.len() > super::MAX_SNAPSHOTS
        || root.repair.len() > MAX_BLOCKS
    {
        return Err("invalid archive range directory".into());
    }
    for s in &root.snapshots {
        blocks += s.blocks.min(MAX_BLOCKS + 1);
        if blocks > MAX_BLOCKS
            || s.blocks == 0
            || !valid_name(&s.name)
            || !names.insert(&s.name)
            || s.pages.len() != s.blocks.div_ceil(PAGE_BLOCKS)
            || s.pages
                .iter()
                .any(|blob| !blob.within(8, root_offset, MAX_PAGE))
        {
            return Err("invalid snapshot range directory".into());
        }
        for (name, pages) in &s.tensors {
            tensor_pages += pages.len().min(MAX_BLOCKS + 1);
            if tensor_pages > MAX_BLOCKS
                || !valid_name(name)
                || pages.is_empty()
                || pages
                    .iter()
                    .any(|page| page.page >= s.pages.len() || page.first >= page.end)
                || pages
                    .windows(2)
                    .any(|pair| pair[0].page >= pair[1].page || pair[0].end > pair[1].first)
            {
                return Err("invalid range directory tensor page".into());
            }
        }
    }
    if root
        .repair
        .iter()
        .any(|b| !b.within(8, root_offset, MAX_PAGE))
    {
        return Err("invalid repair directory".into());
    }
    Ok(())
}

fn append(file: &mut File, bytes: &[u8]) -> Result<Blob, String> {
    let blob = Blob {
        offset: file.stream_position().map_err(io_error)?,
        len: bytes.len(),
        sha: digest(bytes),
    };
    file.write_all(bytes).map_err(io_error)?;
    Ok(blob)
}

fn serialise(value: &impl Serialize, limit: usize) -> Result<Vec<u8>, String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    if bytes.len() > limit {
        return Err("range index record exceeds bounds".into());
    }
    Ok(bytes)
}

fn payload(object: &Object, protection: Option<Protection>) -> Payload {
    Payload {
        offset: object.offset,
        encoded_len: object.encoded_len,
        dtype: object.dtype,
        len: object.len,
        digest: object.digest.clone(),
        protection,
    }
}

fn xor(destination: &mut [u8], bytes: &[u8]) {
    for (dest, src) in destination.iter_mut().zip(bytes) {
        *dest ^= src;
    }
}

fn repair_stripes(
    archive: &mut Archive,
    output: &mut File,
    budget: u64,
) -> Result<(Vec<Blob>, HashMap<usize, Protection>), String> {
    let objects = &archive.index.objects;
    let mut reach = vec![0; objects.len()];
    for entry in archive.index.snapshots.iter().flat_map(|s| &s.blocks) {
        reach[entry.object] += 1;
        if let Some(base) = objects[entry.object].base {
            reach[base] += 1;
        }
    }
    let mut buckets = BTreeMap::<usize, Vec<usize>>::new();
    for (id, object) in objects.iter().enumerate() {
        if object.encoded_len as u64 <= budget {
            buckets
                .entry(object.encoded_len.next_power_of_two())
                .or_default()
                .push(id);
        }
    }
    for bucket in buckets.values_mut() {
        bucket.sort_unstable_by_key(|&id| (std::cmp::Reverse(reach[id]), id));
    }
    let mut batches: Vec<_> = buckets
        .values()
        .flat_map(|objects| objects.chunks(STRIPE))
        .collect();
    batches.sort_by_cached_key(|batch| {
        (
            std::cmp::Reverse(batch.iter().map(|&id| reach[id]).sum::<usize>()),
            std::cmp::Reverse(reach[batch[0]]),
            batch[0],
        )
    });
    let mut remaining = budget;
    let mut references = Vec::new();
    let mut protected = HashMap::new();
    for batch in batches {
        let width = batch
            .iter()
            .map(|&id| objects[id].encoded_len)
            .max()
            .unwrap_or(0);
        if width as u64 > remaining {
            continue;
        }
        let mut parity = vec![0; width];
        let mut members = Vec::with_capacity(batch.len());
        for &id in batch {
            let object = &objects[id];
            let checked = super::checked_object(&mut archive.file, objects, id)?;
            let sha = digest(&checked.encoded);
            xor(&mut parity, &checked.encoded);
            members.push(Blob {
                offset: object.offset,
                len: object.encoded_len,
                sha: sha.clone(),
            });
            protected.insert(
                id,
                Protection {
                    stripe: references.len(),
                    sha,
                },
            );
        }
        members.sort_unstable_by_key(|entry| entry.offset);
        let parity = append(output, &parity)?;
        remaining -= width as u64;
        references.push(append(
            output,
            &serialise(&Repair { members, parity }, MAX_PAGE)?,
        )?);
    }
    Ok((references, protected))
}

pub(super) fn build(
    archive_path: &Path,
    sha: &str,
    output: &Path,
    parity_budget: u64,
) -> Result<String, String> {
    let mut archive = Archive::open(archive_path, sha).map_err(|e| e.to_string())?;
    let mut root = Root {
        archive_len: archive.file.metadata().map_err(io_error)?.len(),
        payload_end: archive
            .index
            .objects
            .last()
            .map_or(8, |o| o.offset + o.encoded_len as u64),
        snapshots: Vec::new(),
        repair: Vec::new(),
    };
    let mut hash = String::new();
    write_staged(output, false, |file| {
        file.write_all(MAGIC).map_err(io_error)?;
        let protected = if parity_budget > 0 {
            let (refs, objects) = repair_stripes(&mut archive, file, parity_budget)?;
            if refs.is_empty() {
                return Err("parity budget cannot protect an archive stripe".into());
            }
            root.repair = refs;
            objects
        } else {
            HashMap::new()
        };
        let object = |id: usize| payload(&archive.index.objects[id], protected.get(&id).cloned());
        for snapshot in &archive.index.snapshots {
            let mut pages = Vec::new();
            let mut tensors = BTreeMap::<String, Vec<TokenPage>>::new();
            for (page, chunk) in snapshot.blocks.chunks(PAGE_BLOCKS).enumerate() {
                for block in chunk {
                    let span = &block.span;
                    let end = span.first_token + span.token_count;
                    let pages = tensors.entry(span.name.clone()).or_default();
                    if let Some(previous) = pages.last_mut()
                        && previous.page == page
                    {
                        previous.end = end;
                    } else {
                        pages.push(TokenPage {
                            page,
                            first: span.first_token,
                            end,
                        });
                    }
                }

                let entries: Vec<_> = chunk
                    .iter()
                    .map(|e| Entry {
                        span: e.span.clone(),
                        object: object(e.object),
                        base: archive.index.objects[e.object].base.map(object),
                    })
                    .collect();
                pages.push(append(file, &serialise(&entries, MAX_PAGE)?)?);
            }
            root.snapshots.push(Directory {
                name: snapshot.name.clone(),
                blocks: snapshot.blocks.len(),
                pages,
                tensors,
            });
        }
        let bytes = serialise(&root, MAX_FORMAT)?;
        hash = append(file, &bytes)?.sha;
        file.write_all(&(bytes.len() as u64).to_le_bytes())
            .map_err(io_error)
    })?;
    Ok(hash)
}

pub(super) enum Selection<'a> {
    Blocks(Range<usize>),
    Tensor(&'a str, Range<u64>),
}

pub(super) fn restore_files(
    archive_path: &Path,
    index_path: &Path,
    root: &str,
    name: &str,
    selection: Selection<'_>,
    output: &Path,
) -> Result<(), String> {
    let archive = open_regular(archive_path).map_err(io_error)?;
    let index = open_regular(index_path).map_err(io_error)?;
    let archive_len = archive.metadata().map_err(io_error)?.len();
    let index_len = index.metadata().map_err(io_error)?.len();
    RangeArchive::open(index, index_len, archive, archive_len, root)
        .and_then(|mut archive| match selection {
            Selection::Blocks(blocks) => archive.restore_range(name, blocks, output),
            Selection::Tensor(tensor, tokens) => {
                archive.restore_tensor_range(name, tensor, tokens, output)
            }
        })
        .map_err(|e| e.to_string())
}
