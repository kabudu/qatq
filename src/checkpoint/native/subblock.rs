//! Independently verified slices of an opt-in native tensor block.

use std::{borrow::Cow, ops::Range, thread};

use sha2::{Digest, Sha256};

mod index;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
mod sha256_pair;
use index::{Header, Index, IndexedWriter, Record};

use super::{Dtype, MAX_BLOCK, block_sha256, compress_lanes, decode_lanes, split_lanes};
use crate::{
    TensorDType,
    checkpoint::{archive::RangeRead, hex_digest, is_digest},
};

pub(super) const MAGIC: &[u8; 8] = b"QATQNS16";
pub(super) const INDEXED_MAGIC: &[u8; 8] = b"QATQNI16";
pub(super) const DENSE_MAGIC: &[u8; 8] = b"QATQND16";
const MIN_PARALLEL_BYTES: usize = 96 * 1024;
const MIN_SUBBLOCK: usize = 4096;
const MAX_INDEXED_SUBBLOCK: usize = 4 * MIN_SUBBLOCK;
const MAX_DENSE_SUBBLOCK: usize = 2 * MAX_INDEXED_SUBBLOCK;
const MAX_PAYLOAD_READ: usize = 64 * 1024;

const PREFIX: usize = 8 + 1 + 4;
const DIGEST: usize = 32;
const HEADER: usize = PREFIX + DIGEST;
const RECORD: usize = 1 + 2 + DIGEST;
const INDEXED_RECORD: usize = RECORD + 2;
const MAX_RECORDS: usize = MAX_BLOCK / MIN_SUBBLOCK;
const LENGTH_BITS: u32 = 21;
const LENGTH_MASK: u32 = (1 << LENGTH_BITS) - 1;
pub(super) const MAX_ENCODED: usize = MAX_BLOCK + HEADER + INDEXED_RECORD * MAX_RECORDS;
const RAW: u8 = 0;
const RAW_RESIDUAL: u8 = 2;
const EXPONENT: u8 = 3;
const F16_STRONG_OFFER_MIN_SAVING: usize = 32;

fn subblock_bytes(len: usize) -> usize {
    match len {
        ..=16_384 => MIN_SUBBLOCK,
        16_385..=65_536 => 2 * MIN_SUBBLOCK,
        _ => 4 * MIN_SUBBLOCK,
    }
}

/// Encode an f16 or bf16 block with independently decodable sub-blocks.
///
/// Returns the encoded bytes and the directory SHA-256. Keep the digest in
/// trusted metadata if you need verified positional reads.
/// # Errors
/// Rejects unsupported dtypes, empty or oversized input, and incomplete words.
pub fn encode_subblocks(raw: &[u8], dtype: TensorDType) -> Result<(Vec<u8>, String), String> {
    let dtype = super::native_dtype(dtype)?;
    super::validate_length(raw.len())?;
    let mut prefix = [0; PREFIX];
    prefix[..8].copy_from_slice(MAGIC);
    prefix[8] = dtype.id();
    prefix[9..].copy_from_slice(&(raw.len() as u32).to_le_bytes());
    let subblock = subblock_bytes(raw.len());
    let directory_len = raw.len().div_ceil(subblock) * RECORD;
    let mut packed = Vec::with_capacity(HEADER + directory_len + raw.len());
    packed.resize(HEADER + directory_len, 0);
    packed[..PREFIX].copy_from_slice(&prefix);
    let mut lanes = Vec::new();
    for (i, chunk) in raw.chunks(subblock).enumerate() {
        let (mode, encoded) = encode_chunk(chunk, dtype, &mut lanes)?;
        let record = HEADER + i * RECORD;
        packed[record] = mode;
        packed[record + 1..record + 3].copy_from_slice(&(encoded.len() as u16).to_le_bytes());
        packed[record + 3..record + RECORD].copy_from_slice(&block_sha256(dtype, chunk));
        packed.extend_from_slice(&encoded);
    }
    let root = directory_hash(&prefix, &packed[HEADER..HEADER + directory_len]);
    packed[PREFIX..HEADER].copy_from_slice(&root);
    Ok((packed, hex_digest(&root)))
}

/// Encode a lossless sub-block artifact with authenticated compressed payloads.
///
/// Each sub-block uses the same coding choices as `encode_subblocks`. Keep
/// the returned directory SHA-256 in trusted metadata for reads and exports.
///
/// # Errors
/// Rejects unsupported dtypes, empty or oversized input, and incomplete words.
pub fn encode_indexed_subblocks(
    raw: &[u8],
    dtype: TensorDType,
) -> Result<(Vec<u8>, String), String> {
    let dtype = super::native_dtype(dtype)?;
    super::validate_length(raw.len())?;
    encode_indexed(raw, dtype, subblock_bytes(raw.len()), false)
}

/// Try larger independently decodable sub-blocks and compact high lanes.
/// Keep the regular record boundaries unless larger groups reduce serialized
/// size by at least 2% before the high-lane pass.
/// Returns the artifact and its directory SHA-256 for verified positional reads.
/// Larger records may increase bytes fetched by a narrow read.
///
/// # Errors
/// Rejects unsupported dtypes, empty or oversized input, and incomplete words.
pub fn encode_dense_indexed_subblocks(
    raw: &[u8],
    dtype: TensorDType,
) -> Result<(Vec<u8>, String), String> {
    let dtype = super::native_dtype(dtype)?;
    super::validate_length(raw.len())?;
    let size = subblock_bytes(raw.len());
    let regular = encode_indexed(raw, dtype, size, false)?;
    if raw.len() <= size {
        return compact_lanes(raw, dtype, regular);
    }
    let dense_size = size * 2;
    let mut writer = IndexedWriter::new(
        dtype,
        raw.len(),
        raw.len().div_ceil(dense_size),
        dense_size > MAX_INDEXED_SUBBLOCK,
    );
    let mut lanes = Vec::new();
    for chunk in raw.chunks(dense_size) {
        let (mode, payload) = encode_chunk(chunk, dtype, &mut lanes)?;
        let limit = payload.len() - 1;
        let compact = (chunk.len() >= 128)
            .then(|| {
                crate::fast_paths::zstd_compress_planes_flushed_bounded(
                    &lanes,
                    chunk.len() / 2,
                    2,
                    3,
                    limit,
                )
            })
            .flatten();
        match compact {
            Some(bytes) => writer.push_hashed(1, chunk.len(), &bytes),
            None => writer.push_hashed(mode, chunk.len(), &payload),
        }
    }
    let dense = writer.finish();
    // A whole group takes more bytes to fetch for a narrow selection. Require a
    // material size improvement before choosing it.
    if dense.0.len() * 100 > regular.0.len() * 98 {
        return compact_lanes(raw, dtype, regular);
    }
    let dense = compact_lanes(raw, dtype, dense)?;
    if dtype == Dtype::F16 {
        let regular = compact_lanes(raw, dtype, regular)?;
        if regular.0.len() <= dense.0.len() {
            return Ok(regular);
        }
    }
    Ok(dense)
}

fn compact_lanes(
    raw: &[u8],
    dtype: Dtype,
    selected: (Vec<u8>, String),
) -> Result<(Vec<u8>, String), String> {
    let packed = &selected.0;
    let header = Header::parse(&packed[..HEADER], packed.len() as u64)?;
    let directory = &packed[HEADER..HEADER + header.directory_len()];
    let index = Index::parse(
        header,
        &packed[..HEADER],
        directory,
        packed.len() as u64,
        None,
    )?;
    let mut compressor = zstd::bulk::Compressor::new(1).map_err(|err| err.to_string())?;
    let mut writer = IndexedWriter::new(
        dtype,
        raw.len(),
        index.records.len(),
        packed.starts_with(DENSE_MAGIC),
    );
    let mut lanes = Vec::new();
    let mut frame = Vec::new();
    let mut best_frame = Vec::new();
    let mut body = Vec::new();
    for record in index.records {
        let chunk = &raw[record.raw];
        let payload = &packed[record.offset..record.offset + record.len];
        let half = chunk.len() / 2;
        if chunk.len() >= 128 && (dtype == Dtype::Bf16 || half < payload.len()) {
            let (high, low) = split_lanes(chunk, dtype, &mut lanes);
            // Keep the strong f16 offer restricted to records that already
            // store a raw residual. BF16 uses the two-plane offer below.
            let offers: &[(i32, u32)] = if dtype == Dtype::Bf16 {
                &[]
            } else if record.mode == RAW_RESIDUAL {
                &[(1, 0), (3, 0), (6, 0), (6, 5), (12, 7)]
            } else {
                &[(1, 0), (3, 0), (6, 0), (6, 5)]
            };
            let mut limit = payload.len().saturating_sub(half);
            let capacity = zstd::zstd_safe::compress_bound(high.len());
            best_frame.clear();
            for &(level, min_match) in offers {
                let saving = if dtype == Dtype::F16 && level == 12 {
                    F16_STRONG_OFFER_MIN_SAVING
                } else {
                    1
                };
                if limit <= saving {
                    continue;
                }
                frame.clear();
                frame.reserve(capacity);
                let len = compressor
                    .set_compression_level(level)
                    .and_then(|()| {
                        compressor.set_parameter(zstd::zstd_safe::CParameter::MinMatch(min_match))
                    })
                    .and_then(|()| compressor.compress_to_buffer(high, &mut frame))
                    .map_err(|err| err.to_string())?;
                if len.saturating_add(saving) <= limit {
                    limit = len;
                    std::mem::swap(&mut frame, &mut best_frame);
                }
            }
            body.clear();
            if !best_frame.is_empty() {
                body.extend_from_slice(low);
                body.extend_from_slice(&best_frame);
            }
            if dtype == Dtype::Bf16 {
                let limit = if body.is_empty() {
                    payload.len()
                } else {
                    body.len()
                } - 1;
                let whole = crate::fast_paths::zstd_compress_planes_flushed_bounded(
                    &lanes, half, 2, 18, limit,
                );
                if let Some(frame) = whole {
                    writer.push_hashed(1, chunk.len(), &frame);
                    continue;
                }
            }
            if !body.is_empty() {
                writer.push_hashed(RAW_RESIDUAL, chunk.len(), &body);
                continue;
            }
        }
        writer.push(record.mode, chunk.len(), payload, record.sha);
    }
    Ok(writer.finish())
}

fn encode_indexed(
    raw: &[u8],
    dtype: Dtype,
    subblock: usize,
    dense: bool,
) -> Result<(Vec<u8>, String), String> {
    let mut writer = IndexedWriter::new(dtype, raw.len(), raw.len().div_ceil(subblock), dense);
    let mut lanes = Vec::new();
    for chunk in raw.chunks(subblock) {
        let (mode, payload) = encode_chunk(chunk, dtype, &mut lanes)?;
        writer.push_hashed(mode, chunk.len(), &payload);
    }
    Ok(writer.finish())
}

fn directory_hash(prefix: &[u8], directory: &[u8]) -> [u8; DIGEST] {
    let mut digest = Sha256::new();
    digest.update(prefix);
    digest.update(directory);
    digest.finalize().into()
}

/// An authenticated positional reader for one native sub-block artifact.
///
/// The source must describe an immutable encoded object. Opening reads the
/// header and directory. A selection fetches only its intersecting sub-blocks.
pub struct SubblockReader<R> {
    source: R,
    index: Index,
}

impl<R: RangeRead> SubblockReader<R> {
    /// Open an artifact using a trusted directory SHA-256 and exact encoded length.
    /// # Errors
    /// Returns an error for malformed metadata, a wrong digest or a short read.
    pub fn open(mut source: R, encoded_len: u64, root: &str) -> Result<Self, String> {
        if !is_digest(root) {
            return Err("invalid native sub-block root".into());
        }
        if !(HEADER as u64..=MAX_ENCODED as u64).contains(&encoded_len) {
            return Err("invalid native sub-block encoded length".into());
        }
        let mut header = [0; HEADER];
        source
            .read_exact_at(0, &mut header)
            .map_err(|err| err.to_string())?;
        let parsed = Header::parse(&header, encoded_len)?;
        let mut directory = vec![0; parsed.directory_len()];
        source
            .read_exact_at(HEADER as u64, &mut directory)
            .map_err(|err| err.to_string())?;
        let index = Index::parse(parsed, &header, &directory, encoded_len, Some(root))?;
        Ok(Self { source, index })
    }

    /// Decode and verify a nonempty half-open range of 16-bit values.
    /// # Errors
    /// Returns an error for out-of-bounds ranges, unavailable bytes or corrupt
    /// selected sub-blocks. No result is returned if any selected block fails.
    pub fn read_values(&mut self, values: Range<usize>) -> Result<Vec<u8>, String> {
        let (raw, selected) = self.index.select(values)?;
        let mut output = Vec::with_capacity(raw.len());
        let mut lanes = Vec::new();
        let mut decoded = Vec::new();
        visit_payloads(&mut self.source, selected, |record, payload| {
            let selected = selected_bytes(&raw, &record.raw);
            let data = if record.mode == RAW {
                if self.index.indexed {
                    record.verify_payload(payload)?;
                } else {
                    record.verify_legacy(self.index.dtype, payload)?;
                }
                payload
            } else {
                decoded.resize(record.raw.len(), 0);
                record.decode_into(payload, &self.index, &mut lanes, &mut decoded)?;
                &decoded
            };
            output.extend_from_slice(&data[selected]);
            Ok(())
        })?;
        Ok(output)
    }

    /// Export a nonempty half-open value range as a standalone compressed artifact.
    ///
    /// Returns the encoded artifact and its directory SHA-256. A copied indexed
    /// payload is verified against the pinned source directory. Legacy records
    /// are verified by decoding their selected blocks before reuse.
    ///
    /// # Errors
    /// Rejects invalid ranges, unavailable data and corrupt selected payloads.
    pub fn export_values(&mut self, values: Range<usize>) -> Result<(Vec<u8>, String), String> {
        let (raw, records) = self.index.select(values)?;
        let dense = records
            .iter()
            .any(|record| selected_bytes(&raw, &record.raw).len() > MAX_INDEXED_SUBBLOCK);
        let mut output = IndexedWriter::new(self.index.dtype, raw.len(), records.len(), dense);
        let mut decoded = Vec::new();
        let mut lanes = Vec::new();
        visit_payloads(&mut self.source, records, |record, payload| {
            let selected = selected_bytes(&raw, &record.raw);
            let whole = selected.len() == record.raw.len();
            if whole && self.index.indexed {
                record.verify_payload(payload)?;
                output.push(record.mode, selected.len(), payload, record.sha);
            } else {
                decoded.resize(record.raw.len(), 0);
                record.decode_into(payload, &self.index, &mut lanes, &mut decoded)?;
                if whole {
                    output.push_hashed(record.mode, selected.len(), payload);
                } else {
                    let boundary = &decoded[selected];
                    let (mode, payload) = encode_chunk(boundary, self.index.dtype, &mut lanes)?;
                    output.push_hashed(mode, boundary.len(), &payload);
                }
            }
            Ok(())
        })?;
        Ok(output.finish())
    }
}

fn selected_bytes(wanted: &Range<usize>, record: &Range<usize>) -> Range<usize> {
    wanted.start.saturating_sub(record.start)..(wanted.end.min(record.end) - record.start)
}

fn visit_payloads(
    source: &mut impl RangeRead,
    mut records: &[Record],
    mut visit: impl FnMut(&Record, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let mut encoded = Vec::new();
    let mut combine = true;
    while let Some(first) = records.first() {
        let count =
            records.partition_point(|record| record.raw.end <= first.raw.start + MAX_PAYLOAD_READ);
        let (batch, remaining) = records.split_at(count);
        let last = &batch[count - 1];
        encoded.resize(last.offset + last.len - first.offset, 0);
        if count == 1 {
            source
                .read_exact_at(first.offset as u64, &mut encoded)
                .map_err(|err| err.to_string())?;
        } else if !combine
            || source
                .read_exact_at(first.offset as u64, &mut encoded)
                .is_err()
        {
            combine = false;
            let mut remaining = encoded.as_mut_slice();
            for record in batch {
                let (payload, rest) = remaining.split_at_mut(record.len);
                source
                    .read_exact_at(record.offset as u64, payload)
                    .map_err(|err| err.to_string())?;
                remaining = rest;
            }
        }
        for record in batch {
            let start = record.offset - first.offset;
            visit(record, &encoded[start..start + record.len])?;
        }
        records = remaining;
    }
    Ok(())
}

pub(in crate::checkpoint) fn fine(
    raw: &[u8],
    ty: TensorDType,
) -> Result<(Vec<u8>, String), String> {
    super::validate_length(raw.len())?;
    encode_indexed(raw, super::native_dtype(ty)?, MIN_SUBBLOCK, false)
}

pub(in crate::checkpoint) fn dimensions(packed: &[u8]) -> Result<(usize, usize), String> {
    let index = parse_block(packed)?;
    Ok((
        index
            .records
            .iter()
            .map(|r| r.raw.len())
            .max()
            .ok_or("empty directory")?,
        index.records.len() * std::mem::size_of::<Record>(),
    ))
}

fn parse_block(packed: &[u8]) -> Result<Index, String> {
    let prefix = packed
        .get(..HEADER)
        .ok_or("truncated native sub-block header")?;
    let header = Header::parse(prefix, packed.len() as u64)?;
    let directory = &packed[HEADER..HEADER + header.directory_len()];
    Index::parse(header, prefix, directory, packed.len() as u64, None)
}

pub(super) fn decode(packed: &[u8], jobs: usize) -> Result<(TensorDType, Vec<u8>), String> {
    let index = parse_block(packed)?;
    let jobs = jobs
        .min(index.len.div_ceil(MIN_PARALLEL_BYTES))
        .min(index.records.len());
    if jobs <= 1 && index.indexed {
        let mut raw = Vec::with_capacity(index.len / 2);
        index.append_indexed_records(packed, &mut raw)?;
        debug_assert_eq!(raw.len() * 2, index.len);
        return Ok((
            index.dtype.tensor().expect("native dtype was validated"),
            raw.into_flattened(),
        ));
    }
    let mut raw = vec![0; index.len];
    if jobs <= 1 {
        index.decode_records(packed, &index.records, &mut raw)?;
    } else {
        thread::scope(|scope| {
            let group = index.records.len().div_ceil(jobs);
            let mut remaining = raw.as_mut_slice();
            let mut groups = index.records.chunks(group);
            let first = groups.next().expect("nonempty index");
            let first_out;
            (first_out, remaining) =
                remaining.split_at_mut(first.last().expect("nonempty group").raw.end);
            let mut workers = Vec::with_capacity(jobs - 1);
            for records in groups {
                let len = records.last().expect("nonempty group").raw.end - records[0].raw.start;
                let (out, rest) = remaining.split_at_mut(len);
                remaining = rest;
                let index = &index;
                let worker = thread::Builder::new()
                    .spawn_scoped(scope, move || index.decode_records(packed, records, out))
                    .map_err(|err| format!("start native restore worker: {err}"))?;
                workers.push(worker);
            }
            let mut result = index.decode_records(packed, first, first_out);
            for worker in workers {
                let decoded = worker
                    .join()
                    .unwrap_or_else(|_| Err("native restore worker panicked".into()));
                result = result.and(decoded);
            }
            result
        })?;
    }
    Ok((
        index.dtype.tensor().expect("native dtype was validated"),
        raw,
    ))
}

fn encode_chunk<'a>(
    raw: &'a [u8],
    dtype: Dtype,
    lanes: &mut Vec<u8>,
) -> Result<(u8, Cow<'a, [u8]>), String> {
    if raw.len() < 128 {
        return Ok((RAW, Cow::Borrowed(raw)));
    }
    let baseline = compress_lanes(raw, dtype, lanes)?;
    let limit = baseline
        .as_ref()
        .map_or(raw.len(), |(_, bytes)| bytes.len());
    if let Some(plan) = Exponents::choose(raw, dtype, limit) {
        return Ok((EXPONENT, Cow::Owned(plan.encode(raw, dtype))));
    }
    Ok(baseline.map_or((RAW, Cow::Borrowed(raw)), |(mode, body)| {
        (mode, Cow::Owned(body))
    }))
}

// A local exponent interval uses short codes. The all-ones code escapes to
// one literal exponent byte. Sign and significand bits are kept verbatim.
struct Exponents {
    first: u8,
    width: u8,
    size: usize,
}

impl Exponents {
    fn choose(raw: &[u8], dtype: Dtype, limit: usize) -> Option<Self> {
        let (_, exponent_mask, shift) = fields(dtype);
        let n = raw.len() / 2;
        if 2 + (n * (shift + 3)).div_ceil(8) >= limit {
            return None;
        }
        let mut hist = [0; 256];
        for bytes in raw.chunks_exact(2) {
            let word = u16::from_le_bytes([bytes[0], bytes[1]]);
            hist[((word >> shift) & exponent_mask) as usize] += 1;
        }
        let mut smallest = limit;
        let mut best = None;
        for width in 2..=4 {
            let codes = (1 << width) - 1;
            let packed = (n * (shift + 1 + width)).div_ceil(8);
            if 2 + packed >= smallest {
                continue;
            }
            let bins = &hist[..=exponent_mask as usize];
            let mut inside: usize = bins[..codes].iter().sum();
            let mut peak = inside;
            let mut first = 0;
            for i in codes..bins.len() {
                inside += bins[i];
                inside -= bins[i - codes];
                if inside > peak {
                    peak = inside;
                    first = i + 1 - codes;
                }
            }
            let size = 2 + packed + n - peak;
            if size < smallest {
                smallest = size;
                best = Some(Self {
                    first: first as u8,
                    width: width as u8,
                    size,
                });
            }
        }
        best
    }

    fn encode(&self, raw: &[u8], dtype: Dtype) -> Vec<u8> {
        let (frac_mask, exponent_mask, shift) = fields(dtype);
        let residual = shift + 1;
        let width = self.width as usize + residual;
        let escape = (1u16 << self.width) - 1;
        let tail = 2 + (raw.len() / 2 * width).div_ceil(8);
        let mut out = Vec::with_capacity(self.size);
        out.resize(tail, 0);
        out[..2].copy_from_slice(&[self.first, self.width]);
        let mut bits = 0u32;
        let mut used = 0;
        let mut pos = 2;
        for bytes in raw.chunks_exact(2) {
            let word = u16::from_le_bytes([bytes[0], bytes[1]]);
            let exponent = (word >> shift) & exponent_mask;
            let relative = exponent.wrapping_sub(self.first as u16);
            let code = if relative < escape {
                relative
            } else {
                out.push(exponent as u8);
                escape
            };
            let significand = (word & frac_mask) | ((word >> 15) << shift);
            bits |= u32::from((code << residual) | significand) << used;
            used += width;
            while used >= 8 {
                out[pos] = bits as u8;
                bits >>= 8;
                used -= 8;
                pos += 1;
            }
        }
        if used != 0 {
            out[pos] = bits as u8;
        }
        out
    }
}

fn fields(dtype: Dtype) -> (u16, u16, usize) {
    if dtype == Dtype::Bf16 {
        (0x7f, 0xff, 7)
    } else {
        (0x3ff, 0x1f, 10)
    }
}

fn decode_exponents(encoded: &[u8], dtype: Dtype, out: &mut [u8]) -> Result<(), String> {
    let invalid = || "invalid native sub-block exponent stream".to_owned();
    let (&first, body) = encoded.split_first().ok_or_else(invalid)?;
    let (&width, data) = body.split_first().ok_or_else(invalid)?;
    let (frac_mask, exponent_mask, shift) = fields(dtype);
    if !(2..=4).contains(&width) {
        return Err(invalid());
    }
    let escape = (1u16 << width) - 1;
    if first as u16 + escape - 1 > exponent_mask {
        return Err(invalid());
    }
    let residual = shift + 1;
    let packed_width = width as usize + residual;
    let packed_len = (out.len() / 2 * packed_width).div_ceil(8);
    let (packed, mut exceptions) = data.split_at_checked(packed_len).ok_or_else(invalid)?;
    let mut packed = packed.iter();
    let mut bits = 0u32;
    let mut used = 0usize;
    for bytes in out.chunks_exact_mut(2) {
        while used < packed_width {
            bits |= u32::from(*packed.next().ok_or_else(invalid)?) << used;
            used += 8;
        }
        let word = bits as u16 & ((1 << packed_width) - 1);
        bits >>= packed_width;
        used -= packed_width;
        let code = word >> residual;
        let exponent = if code == escape {
            let (&value, remaining) = exceptions.split_first().ok_or_else(invalid)?;
            exceptions = remaining;
            let value = u16::from(value);
            if value > exponent_mask || value.wrapping_sub(first as u16) < escape {
                return Err(invalid());
            }
            value
        } else {
            u16::from(first) + code
        };
        let sign = (word >> shift) & 1;
        let raw = (sign << 15) | (exponent << shift) | (word & frac_mask);
        bytes.copy_from_slice(&raw.to_le_bytes());
    }
    if !exceptions.is_empty() || bits != 0 {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Memory<'a>(&'a [u8]);

    impl RangeRead for Memory<'_> {
        fn read_exact_at(&mut self, offset: u64, out: &mut [u8]) -> std::io::Result<()> {
            let start = usize::try_from(offset).map_err(std::io::Error::other)?;
            let source = self
                .0
                .get(start..)
                .and_then(|rest| rest.get(..out.len()))
                .ok_or(std::io::ErrorKind::UnexpectedEof)?;
            out.copy_from_slice(source);
            Ok(())
        }
    }

    fn test_index(data: &[u8]) -> Index {
        let prefix = &data[..HEADER];
        let header = Header::parse(prefix, data.len() as u64).unwrap();
        let directory = &data[HEADER..HEADER + header.directory_len()];
        Index::parse(header, prefix, directory, data.len() as u64, None).unwrap()
    }

    #[test]
    fn high_lane_pass_rewrites_only_the_smaller_record() {
        let word_count = MIN_SUBBLOCK / 2;
        for (dtype, expected_mode) in [(Dtype::F16, RAW_RESIDUAL), (Dtype::Bf16, 1)] {
            let mut state = 0x2260_f16a_u32;
            let mut raw: Vec<_> = (0..word_count)
                .flat_map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let low = if expected_mode == RAW_RESIDUAL {
                        state as u8
                    } else {
                        0
                    };
                    let word = 0x7d00_u16 | u16::from(low);
                    if dtype == Dtype::Bf16 {
                        word.rotate_right(1).to_le_bytes()
                    } else {
                        word.to_le_bytes()
                    }
                })
                .collect();
            raw.extend_from_slice(&[0x01, 0x80, 0x23, 0x45]);

            let mut writer = IndexedWriter::new(dtype, raw.len(), 2, false);
            writer.push_hashed(RAW, MIN_SUBBLOCK, &raw[..MIN_SUBBLOCK]);
            writer.push_hashed(RAW, raw.len() - MIN_SUBBLOCK, &raw[MIN_SUBBLOCK..]);
            let original = writer.finish();
            let original_index = test_index(&original.0);
            let (packed, root) = compact_lanes(&raw, dtype, original.clone()).unwrap();
            let index = test_index(&packed);

            assert!(packed.len() < original.0.len());
            assert!(packed.starts_with(INDEXED_MAGIC));
            assert_ne!(root, original.1);
            assert_eq!(index.records[0].mode, expected_mode);
            assert_eq!(index.records[1].mode, RAW);
            assert_eq!(index.records[1].sha, original_index.records[1].sha);
            assert_eq!(
                decode(&packed, 1).unwrap(),
                (dtype.tensor().unwrap(), raw.clone())
            );

            let mut reader =
                SubblockReader::open(Memory(&packed), packed.len() as u64, &root).unwrap();
            let joined = reader.read_values(word_count - 1..word_count + 1).unwrap();
            assert_eq!(joined, raw[MIN_SUBBLOCK - 2..MIN_SUBBLOCK + 2]);
        }
    }

    #[test]
    fn indexed_append_restores_mixed_modes_and_rejects_corruption() {
        let modes = [RAW, 1, RAW_RESIDUAL, EXPONENT, RAW];
        let len = MAX_DENSE_SUBBLOCK;
        let raw_len = modes.len() * len;
        assert!(raw_len > MIN_PARALLEL_BYTES);
        for dtype in [Dtype::F16, Dtype::Bf16] {
            let mut writer = IndexedWriter::new(dtype, raw_len, modes.len(), true);
            let mut expected = Vec::with_capacity(raw_len);
            let mut lanes = Vec::new();
            for (record, mode) in modes.into_iter().enumerate() {
                let raw: Vec<_> = (0..len / 2)
                    .flat_map(|i| {
                        let lane = (i + record) as u8;
                        let word = 0x7d00_u16 | u16::from(lane);
                        if dtype == Dtype::Bf16 {
                            word.rotate_right(1).to_le_bytes()
                        } else {
                            word.to_le_bytes()
                        }
                    })
                    .collect();
                let payload = match mode {
                    RAW => raw.clone(),
                    1 => {
                        split_lanes(&raw, dtype, &mut lanes);
                        crate::fast_paths::zstd_compress(&lanes, 1).unwrap()
                    }
                    RAW_RESIDUAL => {
                        let (high, low) = split_lanes(&raw, dtype, &mut lanes);
                        let mut payload = low.to_vec();
                        payload.extend(crate::fast_paths::zstd_compress(high, 1).unwrap());
                        payload
                    }
                    EXPONENT => Exponents::choose(&raw, dtype, len)
                        .unwrap()
                        .encode(&raw, dtype),
                    _ => unreachable!(),
                };
                writer.push_hashed(mode, len, &payload);
                expected.extend(raw);
            }
            let (packed, _) = writer.finish();
            for jobs in [1, 4] {
                assert_eq!(
                    decode(&packed, jobs).unwrap(),
                    (dtype.tensor().unwrap(), expected.clone())
                );
            }

            let index = test_index(&packed);
            for record in [1, modes.len() - 1] {
                let mut corrupt = packed.clone();
                corrupt[index.records[record].offset] ^= 1;
                for jobs in [1, 4] {
                    assert_eq!(
                        decode(&corrupt, jobs).unwrap_err(),
                        "native sub-block payload digest mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_index_preserves_bits_and_authenticates_larger_records() {
        let raw = [0x00, 0x80].repeat(65_536);
        for dtype in [TensorDType::F16, TensorDType::BF16] {
            let (packed, root) = encode_dense_indexed_subblocks(&raw, dtype).unwrap();
            let (indexed, _) = encode_indexed_subblocks(&raw, dtype).unwrap();
            assert!(packed.len() < indexed.len());
            assert!(packed.starts_with(DENSE_MAGIC));
            assert_eq!(
                encode_dense_indexed_subblocks(&raw, dtype).unwrap(),
                (packed.clone(), root.clone())
            );
            assert_eq!(decode(&packed, 4).unwrap(), (dtype, raw.clone()));
            let mut reader =
                SubblockReader::open(Memory(&packed), packed.len() as u64, &root).unwrap();
            let range = 16_371..35_321;
            let expected = raw[range.start * 2..range.end * 2].to_vec();
            assert_eq!(reader.read_values(range.clone()).unwrap(), expected);
            let (slice, _) = reader.export_values(range.clone()).unwrap();
            assert_eq!(decode(&slice, 4).unwrap(), (dtype, expected));
            let (small_slice, _) = reader.export_values(11..1011).unwrap();
            assert!(small_slice.starts_with(INDEXED_MAGIC));
            assert_eq!(decode(&small_slice, 4).unwrap().1, raw[22..2022]);

            let first = test_index(&packed).records[0].offset;
            let mut corrupt = packed.clone();
            corrupt[first] ^= 1;
            assert!(decode(&corrupt, 4).is_err());
            let mut reader =
                SubblockReader::open(Memory(&corrupt), corrupt.len() as u64, &root).unwrap();
            assert!(reader.read_values(0..32).is_err());
            assert_eq!(reader.read_values(16384..16416).unwrap(), raw[..64]);

            let directory_end = HEADER + test_index(&packed).records.len() * INDEXED_RECORD;
            let mut wrong_magic = packed;
            wrong_magic[..8].copy_from_slice(INDEXED_MAGIC);
            let digest =
                directory_hash(&wrong_magic[..PREFIX], &wrong_magic[HEADER..directory_end]);
            wrong_magic[PREFIX..HEADER].copy_from_slice(&digest);
            assert_eq!(
                decode(&wrong_magic, 1).unwrap_err(),
                "invalid native sub-block record"
            );

            let mut oversized = wrong_magic;
            oversized[..8].copy_from_slice(DENSE_MAGIC);
            oversized[HEADER + 3..HEADER + 5]
                .copy_from_slice(&((MAX_DENSE_SUBBLOCK + 2) as u16).to_le_bytes());
            let digest = directory_hash(&oversized[..PREFIX], &oversized[HEADER..directory_end]);
            oversized[PREFIX..HEADER].copy_from_slice(&digest);
            assert_eq!(
                decode(&oversized, 1).unwrap_err(),
                "invalid native sub-block record"
            );
        }
    }

    #[test]
    fn indexed_export_reuses_whole_payloads_and_skips_unselected_corruption() {
        let raw: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let (mut encoded, root) = encode_indexed_subblocks(&raw, TensorDType::BF16).unwrap();
        let source = test_index(&encoded);
        let range = 5..39000;
        let last = source.records.last().unwrap();
        encoded[last.offset] ^= 1;
        let mut reader =
            SubblockReader::open(Memory(&encoded), encoded.len() as u64, &root).unwrap();
        let (slice, digest) = reader.export_values(range.clone()).unwrap();
        let expected = &raw[range.start * 2..range.end * 2];
        assert_eq!(decode(&slice, 1).unwrap().1, expected);
        let read = SubblockReader::open(Memory(&slice), slice.len() as u64, &digest)
            .unwrap()
            .read_values(0..expected.len() / 2)
            .unwrap();
        assert_eq!(read, expected);
        let exported = test_index(&slice);
        for (original, copied) in source.records[1..4].iter().zip(&exported.records[1..4]) {
            assert_eq!(original.mode, copied.mode);
            assert_eq!(original.sha, copied.sha);
            assert_eq!(
                encoded[original.offset..original.offset + original.len],
                slice[copied.offset..copied.offset + copied.len]
            );
        }
        assert!(reader.export_values(0..raw.len() / 2).is_err());
        assert!(decode(&encoded, 2).is_err());
    }

    #[test]
    fn indexed_directory_rejects_inconsistent_lengths_even_with_matching_root() {
        let (packed, _) = encode_indexed_subblocks(&vec![0; 8192], TensorDType::F16).unwrap();
        for (field, value) in [
            (HEADER, 255),
            (HEADER + 3, 1),
            (HEADER + 4, 0),
            (HEADER + 1, 0),
        ] {
            let mut invalid = packed.clone();
            if invalid[field] == value {
                continue;
            }
            invalid[field] = value;
            let root = directory_hash(
                &invalid[..PREFIX],
                &invalid[HEADER..HEADER + 2 * INDEXED_RECORD],
            );
            invalid[PREFIX..HEADER].copy_from_slice(&root);
            assert!(decode(&invalid, 1).is_err());
            assert!(
                SubblockReader::open(Memory(&invalid), invalid.len() as u64, &hex_digest(&root))
                    .is_err()
            );
        }
    }

    #[test]
    fn exponent_escape_round_trips_sparse_outliers_and_rejects_invalid_streams() {
        for dtype in [Dtype::F16, Dtype::Bf16] {
            let (frac, exp, shift) = fields(dtype);
            let raw: Vec<_> = (0..128u16)
                .flat_map(|i| {
                    let exponent = if i % 31 == 0 {
                        exp
                    } else {
                        (exp / 2) + (i % 3)
                    };
                    ((i % 2) << 15 | (exponent << shift) | (i & frac)).to_le_bytes()
                })
                .collect();
            let plan = Exponents::choose(&raw, dtype, raw.len()).unwrap();
            let packed = plan.encode(&raw, dtype);
            let mut out = vec![0; raw.len()];
            decode_exponents(&packed, dtype, &mut out).unwrap();
            assert_eq!(out, raw);
            assert!(decode_exponents(&packed[..packed.len() - 1], dtype, &mut out).is_err());
            let mut trailing = packed;
            trailing.push(0);
            assert!(decode_exponents(&trailing, dtype, &mut out).is_err());
        }
    }

    #[test]
    fn maximum_native_subblock_input_round_trips() {
        let raw = vec![0x80; MAX_BLOCK];
        let (packed, _) = encode_subblocks(&raw, TensorDType::BF16).unwrap();
        assert_eq!(decode(&packed, 1).unwrap().1, raw);
        assert_eq!(decode(&packed, 4).unwrap().1, raw);
        assert!(encode_subblocks(&vec![0; MAX_BLOCK + 2], TensorDType::BF16).is_err());
    }
}
