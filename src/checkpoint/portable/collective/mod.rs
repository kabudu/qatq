//! Opt-in collections of equal-layout tensors. All members must be in one trust
//! domain. A trusted external pin authenticates the index. Payload checks are lazy.
use super::{Key, TensorDType, digest, key, layout, native, word};
use crate::fast_paths::{zstd_compress, zstd_decompress_exact};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

const MAGIC: &[u8; 8] = b"QATQCL01";
const BLOCK: usize = 65536;
const MAX_ROWS: usize = 16;
const MAX_TOTAL: usize = 256 << 20;
const MAX_INDEX: usize = 2 << 20;
const MAX_FILE: usize = MAX_TOTAL + MAX_INDEX + (1 << 20);
const RAW: u8 = 0;
const NATIVE: u8 = 1;
mod profile;
const PROFILE: u8 = 3;
const XOR: u8 = 2;

fn put(out: &mut Vec<u8>, n: usize) {
    let value = u32::try_from(n).expect("bounded collection field");
    out.extend_from_slice(&value.to_le_bytes());
}
fn take<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    s.split_off(..n)
        .ok_or_else(|| "truncated collection".into())
}
fn hash(data: &[u8]) -> Key {
    Sha256::digest(data).into()
}
fn aligned(n: usize) -> usize {
    n.next_multiple_of(64)
}
fn xor(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter().zip(b).map(|(x, y)| x ^ y).collect()
}

struct Encoded {
    codec: u8,
    base: usize,
    data: Vec<u8>,
    id: Key,
    n: usize,
}
impl Encoded {
    fn choose(&mut self, codec: u8, base: usize, data: Vec<u8>) {
        if aligned(data.len()) < aligned(self.data.len()) {
            self.codec = codec;
            self.base = base;
            self.data = data
        }
    }
}
/// Encode up to 16 snapshots with the same validated v1 layout and identity.
/// Returns file bytes and the externally trusted index pin. Member zero is the
/// only predictor. No raw tensor may exceed 64 MiB, or 256 MiB summed.
pub fn pack(json: &[u8], inputs: &[&[u8]]) -> Result<(Vec<u8>, String), String> {
    pack_inner(json, inputs, None)
}
/// Train a model-specific high-plane dictionary on caller-supplied bytes
/// from this layout. Store it only when net aligned savings exceed its cost.
/// Keep samples in the same security domain as the collection.
pub fn pack_trained(
    json: &[u8],
    inputs: &[&[u8]],
    training: &[u8],
) -> Result<(Vec<u8>, String), String> {
    pack_inner(
        json,
        inputs,
        Some(profile::Table::train(training, layout(json)?.1)?),
    )
}
fn pack_inner(
    json: &[u8],
    inputs: &[&[u8]],
    table: Option<profile::Table>,
) -> Result<(Vec<u8>, String), String> {
    let (_, ty, len) = layout(json)?;
    if len == 0
        || !len.is_multiple_of(2)
        || json.len() > 1 << 20
        || inputs.is_empty()
        || inputs.len() > MAX_ROWS
        || inputs.len().saturating_mul(len) > MAX_TOTAL
        || inputs.iter().any(|r| r.len() != len)
    {
        return Err("invalid collection dimensions".into());
    }
    let mut candidates = Vec::new();
    let mut saved = 0;
    let mut known = HashMap::new();
    let mut refs = Vec::new();
    let mut records = Vec::new();
    for (i, raw) in inputs.iter().enumerate() {
        for (j, piece) in raw.chunks(BLOCK).enumerate() {
            let id = key(ty, piece);
            if let Some(&k) = known.get(&id) {
                refs.push(k);
                continue;
            }
            let mut rec = Encoded {
                codec: RAW,
                base: 0,
                data: piece.to_vec(),
                id,
                n: piece.len(),
            };
            rec.choose(NATIVE, 0, native::encode_block(piece, ty)?);
            if i > 0 {
                let start = j * BLOCK;
                let delta = xor(piece, &inputs[0][start..start + piece.len()]);
                rec.choose(
                    XOR,
                    refs[j] + 1,
                    zstd_compress(&delta, 1).map_err(|e| e.to_string())?,
                );
            }
            if let Some(t) = &table {
                let encoded = t.encode(piece, j * BLOCK);
                if aligned(encoded.len()) < aligned(rec.data.len()) {
                    saved += aligned(rec.data.len()) - aligned(encoded.len());
                    candidates.push((records.len(), encoded));
                }
            }
            known.insert(id, records.len());
            refs.push(records.len());
            records.push(rec);
        }
    }
    let mut header = MAGIC.to_vec();
    put(&mut header, 0);
    put(&mut header, json.len());
    header.extend_from_slice(json);
    put(&mut header, inputs.len());
    put(&mut header, records.len());
    if let Some(t) = table.filter(|_| saved > profile::SIZE) {
        put(&mut header, profile::SIZE);
        t.write(&mut header);
        for (i, data) in candidates {
            records[i].choose(PROFILE, 0, data);
        }
    } else {
        put(&mut header, 0);
    }
    for index in refs {
        put(&mut header, index);
    }
    for rec in &records {
        header.push(rec.codec);
        put(&mut header, rec.base);
        put(&mut header, rec.n);
        put(&mut header, rec.data.len());
        header.extend(rec.id);
        header.extend(hash(&rec.data));
    }
    let end = aligned(header.len());
    if end > MAX_INDEX {
        return Err("oversized index".into());
    }
    header.resize(end, 0);
    header[8..12].copy_from_slice(&(end as u32).to_le_bytes());
    let pin = digest(&header);
    for rec in records {
        header.extend_from_slice(&rec.data);
        header.resize(aligned(header.len()), 0);
    }
    Ok((header, pin))
}

struct Record<'a> {
    codec: u8,
    base: Option<usize>,
    n: usize,
    id: Key,
    encoded: Key,
    body: &'a [u8],
    padding: &'a [u8],
}
impl Record<'_> {
    fn check(&self) -> Result<(), String> {
        if self.padding.iter().any(|&x| x != 0) || hash(self.body) != self.encoded {
            return Err("collection payload mismatch".into());
        }
        Ok(())
    }
}
/// An immutable, slice-backed collection. The caller keeps the storage alive.
pub struct Archive<'a> {
    header_bytes: usize,
    table: Option<profile::Table>,
    json: &'a [u8],
    ty: TensorDType,
    len: usize,
    rows: usize,
    refs: Vec<usize>,
    records: Vec<Record<'a>>,
}
impl<'a> Archive<'a> {
    /// Verify the pinned header and all bounds before following any references.
    pub fn open(bytes: &'a [u8], pin: &str) -> Result<Self, String> {
        if bytes.len() > MAX_FILE || !bytes.starts_with(MAGIC) {
            return Err("invalid collection".into());
        }
        let mut file = &bytes[8..];
        let end = word(&mut file)?;
        if !(64..=MAX_INDEX).contains(&end)
            || end > bytes.len()
            || !end.is_multiple_of(64)
            || digest(&bytes[..end]) != pin
        {
            return Err("invalid collection index or pin".into());
        }
        let mut h = &bytes[12..end];
        file = &bytes[end..];
        let size = word(&mut h)?;
        if size > 1 << 20 {
            return Err("layout too large".into());
        }
        let json = take(&mut h, size)?;
        let (_, ty, len) = layout(json)?;
        let rows = word(&mut h)?;
        let count = word(&mut h)?;
        let table = profile::Table::read(&mut h, ty)?;
        if len == 0
            || !len.is_multiple_of(2)
            || !(1..=MAX_ROWS).contains(&rows)
            || rows.saturating_mul(len) > MAX_TOTAL
            || count == 0
            || count > rows * len.div_ceil(BLOCK)
        {
            return Err("invalid collection count".into());
        }
        let cols = len.div_ceil(BLOCK);
        let mut refs = Vec::new();
        let mut sizes = vec![0; count];
        let mut first_column = Vec::with_capacity(count);
        for i in 0..cols * rows {
            let r = word(&mut h)?;
            let n = (len - i % cols * BLOCK).min(BLOCK);
            if r >= count || r > first_column.len() || (sizes[r] != 0 && sizes[r] != n) {
                return Err("invalid block reference".into());
            }
            if r == first_column.len() {
                first_column.push(i % cols);
            }
            sizes[r] = n;
            refs.push(r);
        }
        if first_column.len() != count {
            return Err("unreferenced block".into());
        }
        let roots = refs[..cols].iter().max().copied().ok_or("missing anchor")? + 1;
        let mut records = Vec::new();
        let mut identities = std::collections::HashSet::<Key>::new();
        for (i, expected) in sizes.iter().enumerate() {
            let codec = take(&mut h, 1)?[0];
            let base = word(&mut h)?.checked_sub(1);
            let n = word(&mut h)?;
            let size = word(&mut h)?;
            let id = take(&mut h, 32)?.try_into().unwrap();
            if !identities.insert(id) {
                return Err("duplicate collective id".into());
            }
            let encoded = take(&mut h, 32)?.try_into().unwrap();
            let valid = match (codec, base) {
                (RAW, None) => size == n,
                (NATIVE, None) => true,
                (PROFILE, None) => table.is_some(),
                (XOR, Some(b)) => {
                    i >= roots && b < roots && sizes[b] == n && refs[first_column[i]] == b
                }
                _ => false,
            };
            if !valid || n != *expected || size == 0 || size > n {
                return Err("invalid collective record".into());
            }
            let (body, padding) = take(&mut file, aligned(size))?.split_at(size);
            records.push(Record {
                codec,
                base,
                n,
                id,
                encoded,
                body,
                padding,
            });
        }
        if !file.is_empty() || h.len() >= 64 || h.iter().any(|&x| x != 0) {
            return Err("invalid collection extent".into());
        }
        Ok(Self {
            header_bytes: end,
            table,
            json,
            ty,
            len,
            rows,
            refs,
            records,
        })
    }
    /// Original validated layout, including model identity.
    pub fn layout_json(&self) -> &'a [u8] {
        self.json
    }
    /// Number of logical snapshots, including duplicates.
    pub fn snapshots(&self) -> usize {
        self.rows
    }
    fn row(&self, index: usize) -> Result<&[usize], String> {
        if index >= self.rows {
            return Err("unknown snapshot".into());
        }
        let cols = self.len.div_ceil(BLOCK);
        Ok(&self.refs[index * cols..(index + 1) * cols])
    }
    fn decode(&self, index: usize, parent: Option<&[u8]>) -> Result<Vec<u8>, String> {
        let r = &self.records[index];
        r.check()?;
        let raw = match r.codec {
            RAW => r.body.to_vec(),
            PROFILE => self
                .table
                .as_ref()
                .ok_or("missing profile")?
                .decode(r.body, r.n)?,
            NATIVE => {
                let dtype = match self.ty {
                    TensorDType::F16 => super::Dtype::F16,
                    TensorDType::BF16 => super::Dtype::Bf16,
                    _ => return Err("unsupported dtype".into()),
                };
                if !native::matches_record(r.body, dtype, r.n, &r.id) {
                    return Err("native record mismatch".into());
                }
                // matches_record binds the typed id and length verified by the native decoder.
                return native::decode_block(r.body).map(|(_, bytes)| bytes);
            }
            XOR => {
                let mut bytes = zstd_decompress_exact(r.body, r.n).map_err(|e| e.to_string())?;
                for (v, b) in bytes.iter_mut().zip(parent.ok_or("missing predictor")?) {
                    *v ^= b;
                }
                bytes
            }
            _ => return Err("invalid codec".into()),
        };
        if raw.len() != r.n || key(self.ty, &raw) != r.id {
            return Err("decoded block mismatch".into());
        }
        Ok(raw)
    }
}

mod batch;
pub use batch::Batch;
mod delta;
pub use delta::Delta;

pub(crate) mod cli;
pub(super) use cli::run;

/// Counts from the authenticated index. No payload verification is implied.
#[derive(Default, Debug, serde::Serialize)]
pub struct Stats {
    pub snapshots: usize,
    pub logical_blocks: usize,
    pub unique_blocks: usize,
    pub raw: usize,
    pub native: usize,
    pub predicted: usize,
    pub profiled: usize,
    pub header_bytes: usize,
}
impl Archive<'_> {
    /// Inspect codec selection without touching payload pages.
    pub fn stats(&self) -> Stats {
        let mut s = Stats {
            snapshots: self.rows,
            logical_blocks: self.refs.len(),
            unique_blocks: self.records.len(),
            header_bytes: self.header_bytes,
            ..Stats::default()
        };
        for r in &self.records {
            match r.codec {
                RAW => s.raw += 1,
                NATIVE => s.native += 1,
                XOR => s.predicted += 1,
                _ => s.profiled += 1,
            }
        }
        s
    }
}

#[cfg(test)]
mod tests;
