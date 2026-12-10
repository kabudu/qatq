//! Independently verified slices of an opt-in native tensor block.

use std::{borrow::Cow, io, ops::Range};

use sha2::{Digest, Sha256};

use super::{Dtype, MAX_BLOCK, block_sha256, compress_lanes, decode_lanes};
use crate::{
    TensorDType,
    checkpoint::{archive::RangeRead, hex_digest, is_digest},
};

pub(super) const MAGIC: &[u8; 8] = b"QATQNS16";
const MIN_SUBBLOCK: usize = 4096;
const MAX_PAYLOAD_READ: usize = 64 * 1024;

const PREFIX: usize = 8 + 1 + 4;
const DIGEST: usize = 32;
const HEADER: usize = PREFIX + DIGEST;
const RECORD: usize = 1 + 2 + DIGEST;
pub(super) const MAX_ENCODED: usize = MAX_BLOCK + HEADER + RECORD * (MAX_BLOCK / MIN_SUBBLOCK);
const RAW: u8 = 0;
const EXPONENT: u8 = 3;

fn subblock_bytes(len: usize) -> usize {
    match len {
        ..=16_384 => MIN_SUBBLOCK,
        16_385..=65_536 => 2 * MIN_SUBBLOCK,
        _ => 4 * MIN_SUBBLOCK,
    }
}

struct Record {
    mode: u8,
    offset: u64,
    len: usize,
    sha: [u8; DIGEST],
}

impl Record {
    fn decode_into(
        &self,
        encoded: &[u8],
        dtype: Dtype,
        scratch: &mut Vec<u8>,
        out: &mut [u8],
    ) -> Result<(), String> {
        match self.mode {
            RAW => out.copy_from_slice(encoded),
            EXPONENT => decode_exponents(encoded, dtype, out)?,
            mode => decode_lanes(mode, encoded, dtype, scratch, out)?,
        }
        self.verify(dtype, out)
    }

    fn verify(&self, dtype: Dtype, raw: &[u8]) -> Result<(), String> {
        if block_sha256(dtype, raw) != self.sha {
            return Err("native sub-block digest mismatch".into());
        }
        Ok(())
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
    dtype: Dtype,
    len: usize,
    records: Vec<Record>,
}

impl<R: RangeRead> SubblockReader<R> {
    /// Open an artifact using a trusted directory SHA-256 and exact encoded length.
    /// # Errors
    /// Returns an error for malformed metadata, a wrong digest or a short read.
    pub fn open(source: R, encoded_len: u64, root: &str) -> Result<Self, String> {
        if !is_digest(root) {
            return Err("invalid native sub-block root".into());
        }
        Self::open_inner(source, encoded_len, Some(root))
    }

    fn open_inner(
        mut source: R,
        encoded_len: u64,
        expected_root: Option<&str>,
    ) -> Result<Self, String> {
        if !(HEADER as u64..=MAX_ENCODED as u64).contains(&encoded_len) {
            return Err("invalid native sub-block encoded length".into());
        }
        let mut header = [0; HEADER];
        source
            .read_exact_at(0, &mut header)
            .map_err(|err| err.to_string())?;
        if &header[..8] != MAGIC {
            return Err("invalid native sub-block header".into());
        }
        let dtype = super::read_dtype(header[8])?;
        let len = u32::from_le_bytes(header[9..PREFIX].try_into().expect("fixed header")) as usize;
        super::validate_length(len)?;
        let subblock = subblock_bytes(len);
        let mut directory = vec![0; len.div_ceil(subblock) * RECORD];
        let mut offset = (HEADER + directory.len()) as u64;
        if offset >= encoded_len {
            return Err("truncated native sub-block directory".into());
        }
        source
            .read_exact_at(HEADER as u64, &mut directory)
            .map_err(|err| err.to_string())?;
        let root = directory_hash(&header[..PREFIX], &directory);
        if root != header[PREFIX..]
            || expected_root.is_some_and(|expected| expected != hex_digest(&root))
        {
            return Err("native sub-block directory digest mismatch".into());
        }
        let mut records = Vec::with_capacity(len.div_ceil(subblock));
        for (i, entry) in directory.chunks_exact(RECORD).enumerate() {
            let mode = entry[0];
            let size = u16::from_le_bytes([entry[1], entry[2]]) as usize;
            let chunk_len = (len - i * subblock).min(subblock);
            if !(1..=chunk_len).contains(&size)
                || mode > EXPONENT
                || (mode == RAW) != (size == chunk_len)
            {
                return Err("invalid native sub-block record".into());
            }
            records.push(Record {
                mode,
                offset,
                len: size,
                sha: entry[3..].try_into().expect("fixed record"),
            });
            offset += size as u64;
        }
        if offset != encoded_len {
            return Err("native sub-block encoded length mismatch".into());
        }
        Ok(Self {
            source,
            dtype,
            len,
            records,
        })
    }

    /// Decode and verify a nonempty half-open range of 16-bit values.
    /// # Errors
    /// Returns an error for out-of-bounds ranges, unavailable bytes or corrupt
    /// selected sub-blocks. No result is returned if any selected block fails.
    pub fn read_values(&mut self, values: Range<usize>) -> Result<Vec<u8>, String> {
        if values.start >= values.end || values.end > self.len / 2 {
            return Err("native sub-block value range exceeds block".into());
        }
        let first = values.start * 2;
        let end = values.end * 2;
        let subblock = subblock_bytes(self.len);
        let mut output = Vec::with_capacity(end - first);
        let mut encoded = Vec::new();
        let mut lanes = Vec::new();
        let mut decoded = Vec::new();
        let first_index = first / subblock;
        let subblocks_per_read = MAX_PAYLOAD_READ / subblock;
        let selected = &self.records[first_index..=(end - 1) / subblock];
        let mut combine = true;
        for (batch, records) in selected.chunks(subblocks_per_read).enumerate() {
            // Consecutive directory records have adjacent payloads. Cap the
            // scratch space by the maximum raw size of the batch.
            let offset = records[0].offset;
            let last = &records[records.len() - 1];
            encoded.resize((last.offset - offset) as usize + last.len, 0);
            if records.len() == 1 {
                self.source
                    .read_exact_at(offset, &mut encoded)
                    .map_err(|err| err.to_string())?;
            } else if !combine || self.source.read_exact_at(offset, &mut encoded).is_err() {
                // Some sources only accept smaller ranges. Retry precisely,
                // and avoid additional failed combinations in this selection.
                combine = false;
                let mut remaining = encoded.as_mut_slice();
                for record in records {
                    let (payload, rest) = remaining.split_at_mut(record.len);
                    self.source
                        .read_exact_at(record.offset, payload)
                        .map_err(|err| err.to_string())?;
                    remaining = rest;
                }
            }
            let batch_index = first_index + batch * subblocks_per_read;
            for (i, record) in records.iter().enumerate() {
                let start = (record.offset - offset) as usize;
                let payload = &encoded[start..start + record.len];
                let base = (batch_index + i) * subblock;
                let expected = (self.len - base).min(subblock);
                let raw = if record.mode == RAW {
                    record.verify(self.dtype, payload)?;
                    payload
                } else {
                    decoded.resize(expected, 0);
                    record.decode_into(payload, self.dtype, &mut lanes, &mut decoded)?;
                    &decoded
                };
                output.extend_from_slice(
                    &raw[first.saturating_sub(base)..(end - base).min(expected)],
                );
            }
        }
        Ok(output)
    }
}

pub(super) fn decode(packed: &[u8]) -> Result<(TensorDType, Vec<u8>), String> {
    // An in-memory artifact still verifies its embedded directory digest.
    let reader = SubblockReader::open_inner(Slice(packed), packed.len() as u64, None)?;
    let subblock = subblock_bytes(reader.len);
    let mut raw = vec![0; reader.len];
    let mut lanes = Vec::new();
    for (out, record) in raw.chunks_mut(subblock).zip(&reader.records) {
        let start = record.offset as usize;
        let encoded = &packed[start..start + record.len];
        record.decode_into(encoded, reader.dtype, &mut lanes, out)?;
    }
    Ok((
        reader.dtype.tensor().expect("native dtype was validated"),
        raw,
    ))
}

struct Slice<'a>(&'a [u8]);

impl RangeRead for Slice<'_> {
    fn read_exact_at(&mut self, offset: u64, destination: &mut [u8]) -> std::io::Result<()> {
        let bytes = usize::try_from(offset)
            .ok()
            .and_then(|start| self.0.get(start..)?.get(..destination.len()))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        destination.copy_from_slice(bytes);
        Ok(())
    }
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
        assert_eq!(decode(&packed).unwrap().1, raw);
        assert!(encode_subblocks(&vec![0; MAX_BLOCK + 2], TensorDType::BF16).is_err());
    }
}
