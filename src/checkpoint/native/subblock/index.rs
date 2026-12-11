//! Native directory parsing and authenticated record I/O.

use std::ops::Range;

use sha2::{Digest, Sha256};

use super::{
    DENSE_MAGIC, DIGEST, Dtype, EXPONENT, HEADER, INDEXED_MAGIC, INDEXED_RECORD, LENGTH_BITS,
    LENGTH_MASK, MAGIC, MAX_DENSE_SUBBLOCK, MAX_ENCODED, MAX_INDEXED_SUBBLOCK, MAX_RECORDS, PREFIX,
    RAW, RECORD, block_sha256, decode_exponents, decode_lanes, directory_hash, fields, hex_digest,
    subblock_bytes,
};

pub(super) struct Record {
    pub(super) mode: u8,
    pub(super) offset: usize,
    pub(super) len: usize,
    pub(super) raw: Range<usize>,
    pub(super) sha: [u8; DIGEST],
}

impl Record {
    pub(super) fn decode_into(
        &self,
        encoded: &[u8],
        header: &Index,
        scratch: &mut Vec<u8>,
        out: &mut [u8],
    ) -> Result<(), String> {
        if header.indexed {
            self.verify_payload(encoded)?;
        }
        self.decode_payload(encoded, header.dtype, scratch, out)?;
        if !header.indexed {
            self.verify_legacy(header.dtype, out)?;
        }
        Ok(())
    }

    fn decode_payload(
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
        Ok(())
    }

    fn append_payload(
        &self,
        encoded: &[u8],
        dtype: Dtype,
        scratch: &mut Vec<u8>,
        output: &mut Vec<[u8; 2]>,
    ) -> Result<(), String> {
        let len = self.raw.len();
        match self.mode {
            RAW => {
                let (words, remainder) = encoded.as_chunks::<2>();
                debug_assert!(remainder.is_empty());
                output.extend_from_slice(words);
            }
            EXPONENT => {
                let start = output.len();
                output.resize(start + len / 2, [0; 2]);
                decode_exponents(encoded, dtype, output[start..].as_flattened_mut())?;
            }
            mode => super::super::append_decoded_lanes(mode, encoded, dtype, len, scratch, output)?,
        }
        Ok(())
    }

    pub(super) fn verify_payload(&self, payload: &[u8]) -> Result<(), String> {
        if <[u8; DIGEST]>::from(Sha256::digest(payload)) != self.sha {
            return Err("native sub-block payload digest mismatch".into());
        }
        Ok(())
    }

    pub(super) fn verify_legacy(&self, dtype: Dtype, raw: &[u8]) -> Result<(), String> {
        if block_sha256(dtype, raw) != self.sha {
            return Err("native sub-block digest mismatch".into());
        }
        Ok(())
    }
}

pub(super) struct Header {
    dtype: Dtype,
    len: usize,
    count: usize,
    indexed: bool,
    dense: bool,
}

impl Header {
    pub(super) fn parse(header: &[u8], encoded_len: u64) -> Result<Self, String> {
        if !(HEADER as u64..=MAX_ENCODED as u64).contains(&encoded_len) {
            return Err("invalid native sub-block encoded length".into());
        }
        let (indexed, dense) = match &header[..8] {
            magic if magic == MAGIC => (false, false),
            magic if magic == INDEXED_MAGIC => (true, false),
            magic if magic == DENSE_MAGIC => (true, true),
            _ => return Err("invalid native sub-block header".into()),
        };
        let dtype = super::super::read_dtype(header[8])?;
        let length = u32::from_le_bytes(header[9..PREFIX].try_into().expect("fixed header"));
        let len = if indexed {
            length & LENGTH_MASK
        } else {
            length
        } as usize;
        super::super::validate_length(len)?;
        let count = if indexed {
            (length >> LENGTH_BITS) as usize
        } else {
            len.div_ceil(subblock_bytes(len))
        };
        if count == 0 || count > MAX_RECORDS || count > len / 2 {
            return Err("invalid native sub-block count".into());
        }
        let parsed = Self {
            dtype,
            len,
            count,
            indexed,
            dense,
        };
        if (HEADER + parsed.directory_len()) as u64 >= encoded_len {
            return Err("truncated native sub-block directory".into());
        }
        Ok(parsed)
    }

    pub(super) fn directory_len(&self) -> usize {
        if self.indexed {
            self.count * INDEXED_RECORD
        } else {
            self.count * RECORD
        }
    }
}

pub(super) struct Index {
    pub(super) dtype: Dtype,
    pub(super) len: usize,
    pub(super) indexed: bool,
    pub(super) records: Vec<Record>,
}

impl Index {
    pub(super) fn parse(
        header: Header,
        prefix: &[u8],
        directory: &[u8],
        encoded_len: u64,
        expected_root: Option<&str>,
    ) -> Result<Self, String> {
        let root = directory_hash(&prefix[..PREFIX], directory);
        if root != prefix[PREFIX..]
            || expected_root.is_some_and(|expected| expected != hex_digest(&root))
        {
            return Err("native sub-block directory digest mismatch".into());
        }
        let mut offset = HEADER + directory.len();
        let width = if header.indexed {
            INDEXED_RECORD
        } else {
            RECORD
        };
        let mut records = Vec::with_capacity(header.count);
        let mut raw_offset = 0;
        let subblock = subblock_bytes(header.len);
        let (_, _, exponent_shift) = fields(header.dtype);
        let max_subblock = if header.dense {
            MAX_DENSE_SUBBLOCK
        } else {
            MAX_INDEXED_SUBBLOCK
        };
        for entry in directory.chunks_exact(width) {
            let mode = entry[0];
            let size = u16::from_le_bytes([entry[1], entry[2]]) as usize;
            let (raw_len, digest) = if header.indexed {
                (
                    u16::from_le_bytes([entry[3], entry[4]]) as usize,
                    &entry[5..],
                )
            } else {
                ((header.len - raw_offset).min(subblock), &entry[3..])
            };
            let raw_end = raw_offset + raw_len;
            if raw_len == 0
                || raw_len > max_subblock
                || !raw_len.is_multiple_of(2)
                || raw_end > header.len
                || !(1..=raw_len).contains(&size)
                || (mode == RAW) != (size == raw_len)
                || (mode == 2 && size <= raw_len / 2)
                || (mode == EXPONENT && size < 2 + (raw_len / 2 * (exponent_shift + 3)).div_ceil(8))
                || mode > EXPONENT
            {
                return Err("invalid native sub-block record".into());
            }
            records.push(Record {
                mode,
                offset,
                len: size,
                raw: raw_offset..raw_end,
                sha: digest.try_into().expect("fixed record"),
            });
            offset += size;
            raw_offset = raw_end;
        }
        if offset as u64 != encoded_len || raw_offset != header.len {
            return Err("native sub-block encoded length mismatch".into());
        }
        Ok(Self {
            dtype: header.dtype,
            len: header.len,
            indexed: header.indexed,
            records,
        })
    }

    pub(super) fn select(&self, values: Range<usize>) -> Result<(Range<usize>, &[Record]), String> {
        if values.start >= values.end || values.end > self.len / 2 {
            return Err("native sub-block value range exceeds block".into());
        }
        let raw = values.start * 2..values.end * 2;
        let first = self.records.partition_point(|r| r.raw.end <= raw.start);
        let end = self.records.partition_point(|r| r.raw.start < raw.end);
        Ok((raw, &self.records[first..end]))
    }

    pub(super) fn append_indexed_records(
        &self,
        packed: &[u8],
        output: &mut Vec<[u8; 2]>,
    ) -> Result<(), String> {
        debug_assert!(self.indexed);
        let mut scratch = Vec::new();
        let records = &self.records[..];
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        let records = {
            let mut pairs = records.chunks_exact(2);
            for pair in pairs.by_ref() {
                let left = &packed[pair[0].offset..pair[0].offset + pair[0].len];
                let right = &packed[pair[1].offset..pair[1].offset + pair[1].len];
                if super::sha256_pair::hash_pair(left, right) != [pair[0].sha, pair[1].sha] {
                    return Err("native sub-block payload digest mismatch".into());
                }
                pair[0].append_payload(left, self.dtype, &mut scratch, output)?;
                pair[1].append_payload(right, self.dtype, &mut scratch, output)?;
            }
            pairs.remainder()
        };
        for record in records {
            let payload = &packed[record.offset..record.offset + record.len];
            record.verify_payload(payload)?;
            record.append_payload(payload, self.dtype, &mut scratch, output)?;
        }
        Ok(())
    }

    pub(super) fn decode_records(
        &self,
        packed: &[u8],
        records: &[Record],
        mut raw: &mut [u8],
    ) -> Result<(), String> {
        let mut lanes = Vec::new();
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        let records = if self.indexed && records.len() >= 2 {
            let mut pairs = records.chunks_exact(2);
            for pair in pairs.by_ref() {
                let left = &packed[pair[0].offset..pair[0].offset + pair[0].len];
                let right = &packed[pair[1].offset..pair[1].offset + pair[1].len];
                if super::sha256_pair::hash_pair(left, right) != [pair[0].sha, pair[1].sha] {
                    return Err("native sub-block payload digest mismatch".into());
                }
                for (record, encoded) in pair.iter().zip([left, right]) {
                    let (out, remainder) = raw.split_at_mut(record.raw.len());
                    record.decode_payload(encoded, self.dtype, &mut lanes, out)?;
                    raw = remainder;
                }
            }
            pairs.remainder()
        } else {
            records
        };
        for record in records {
            let (out, remainder) = raw.split_at_mut(record.raw.len());
            record.decode_into(
                &packed[record.offset..record.offset + record.len],
                self,
                &mut lanes,
                out,
            )?;
            raw = remainder;
        }
        Ok(())
    }
}

pub(super) struct IndexedWriter {
    bytes: Vec<u8>,
    next: usize,
    body: usize,
}

impl IndexedWriter {
    pub(super) fn new(dtype: Dtype, raw_len: usize, count: usize, dense: bool) -> Self {
        let body = HEADER + count * INDEXED_RECORD;
        let mut bytes = Vec::with_capacity(body + raw_len);
        bytes.resize(body, 0);
        bytes[..8].copy_from_slice(if dense { DENSE_MAGIC } else { INDEXED_MAGIC });
        bytes[8] = dtype.id();
        let length = raw_len as u32 | ((count as u32) << LENGTH_BITS);
        bytes[9..PREFIX].copy_from_slice(&length.to_le_bytes());
        Self {
            bytes,
            next: HEADER,
            body,
        }
    }

    pub(super) fn push_hashed(&mut self, mode: u8, raw_len: usize, payload: &[u8]) {
        self.push(mode, raw_len, payload, Sha256::digest(payload).into());
    }

    pub(super) fn push(&mut self, mode: u8, raw_len: usize, payload: &[u8], digest: [u8; DIGEST]) {
        let record = &mut self.bytes[self.next..self.next + INDEXED_RECORD];
        record[0] = mode;
        record[1..3].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        record[3..5].copy_from_slice(&(raw_len as u16).to_le_bytes());
        record[5..].copy_from_slice(&digest);
        self.bytes.extend_from_slice(payload);
        self.next += INDEXED_RECORD;
    }

    pub(super) fn finish(mut self) -> (Vec<u8>, String) {
        debug_assert_eq!(self.next, self.body);
        let root = directory_hash(&self.bytes[..PREFIX], &self.bytes[HEADER..self.body]);
        self.bytes[PREFIX..HEADER].copy_from_slice(&root);
        (self.bytes, hex_digest(&root))
    }
}
