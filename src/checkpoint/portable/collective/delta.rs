//! Typed XOR deltas. Composition inflates only residuals, one tile at a time.
//! Endpoint block digests commit to the entire source and destination.
use super::*;
const MAX_RESIDUAL: usize = BLOCK + 1024;
const TAG: &[u8; 8] = b"QATQXD01";

/// Owned, reversible delta. Use an independently trusted pin when importing.
pub struct Delta {
    json: Vec<u8>,
    ty: TensorDType,
    len: usize,
    parts: Vec<Part>,
    /// Number of tensor blocks decoded during difference construction. This
    /// diagnostic is zero after import, inversion or composition.
    pub decoded: usize,
}
struct Part {
    from: Key,
    to: Key,
    data: Vec<u8>,
}
fn width(len: usize, i: usize) -> usize {
    (len - i * BLOCK).min(BLOCK)
}
fn compress(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.iter().all(|&x| x == 0) {
        return Ok(Vec::new());
    }
    let data = zstd_compress(raw, 1).map_err(|e| e.to_string())?;
    if data.len() > MAX_RESIDUAL {
        return Err("oversized XOR residual".into());
    }
    Ok(data)
}
fn expand(data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        Ok(vec![0; n])
    } else {
        zstd_decompress_exact(data, n).map_err(|e| e.to_string())
    }
}
impl Archive<'_> {
    /// Diff snapshots under the same layout. Equal records need no payload
    /// access. Siblings sharing an anchor combine only their residuals.
    pub fn difference(&self, from: usize, to: usize) -> Result<Delta, String> {
        let mut out = Delta {
            json: self.json.to_vec(),
            ty: self.ty,
            len: self.len,
            parts: Vec::new(),
            decoded: 0,
        };
        for (&a, &b) in self.row(from)?.iter().zip(self.row(to)?) {
            let x = &self.records[a];
            let y = &self.records[b];
            let data = if a == b {
                vec![]
            } else if x.base.unwrap_or(a) == y.base.unwrap_or(b) {
                let residual = |r: &Record<'_>| -> Result<Vec<u8>, String> {
                    if r.base.is_none() {
                        return Ok(vec![0; r.n]);
                    }
                    r.check()?;
                    expand(r.body, r.n)
                };
                compress(&xor(&residual(x)?, &residual(y)?))?
            } else {
                let mut restore = |id: usize| -> Result<Vec<u8>, String> {
                    let base = self.records[id]
                        .base
                        .map(|p| self.decode(p, None))
                        .transpose()?;
                    out.decoded += 1 + usize::from(base.is_some());
                    self.decode(id, base.as_deref())
                };
                compress(&xor(&restore(a)?, &restore(b)?))?
            };
            if (x.id == y.id) != data.is_empty() {
                return Err("inconsistent residual".into());
            }
            out.parts.push(Part {
                from: x.id,
                to: y.id,
                data,
            });
        }
        Ok(out)
    }
}
impl Delta {
    /// Reverse direction without reading either tensor.
    pub fn invert(mut self) -> Self {
        for p in &mut self.parts {
            std::mem::swap(&mut p.from, &mut p.to);
        }
        self.decoded = 0;
        self
    }
    /// Chain A→B and B→C to produce A→C without materialising B.
    pub fn then(&self, next: &Self) -> Result<Self, String> {
        self.combine(next, false)
    }
    /// Given A→C and A→B, return B→C without materialising an endpoint.
    pub fn rebase(&self, base: &Self) -> Result<Self, String> {
        self.combine(base, true)
    }
    fn combine(&self, other: &Self, rebase: bool) -> Result<Self, String> {
        if self.json != other.json {
            return Err("delta layouts differ".into());
        }
        let mut parts = Vec::new();
        for (i, (a, b)) in self.parts.iter().zip(&other.parts).enumerate() {
            let (from, to, matched) = if rebase {
                (b.to, a.to, a.from == b.from)
            } else {
                (a.from, b.to, a.to == b.from)
            };
            if !matched {
                return Err("incompatible delta endpoints".into());
            }
            let n = width(self.len, i);
            let data = compress(&xor(&expand(&a.data, n)?, &expand(&b.data, n)?))?;
            if (from == to) != data.is_empty() {
                return Err("inconsistent delta".into());
            }
            parts.push(Part { from, to, data });
        }
        Ok(Self {
            json: self.json.clone(),
            ty: self.ty,
            len: self.len,
            parts,
            decoded: 0,
        })
    }
    /// Authenticate the original layout and every input and output block.
    pub fn apply(&self, json: &[u8], raw: &[u8]) -> Result<Vec<u8>, String> {
        if self.json != json || self.len != raw.len() {
            return Err("wrong delta input".into());
        }
        let mut out = Vec::with_capacity(self.len);
        for (p, bytes) in self.parts.iter().zip(raw.chunks(BLOCK)) {
            if key(self.ty, bytes) != p.from {
                return Err("wrong delta source".into());
            }
            let restored = xor(bytes, &expand(&p.data, bytes.len())?);
            if key(self.ty, &restored) != p.to {
                return Err("wrong delta target".into());
            }
            out.extend(restored);
        }
        Ok(out)
    }
    /// Serialize with a whole-file SHA-256 pin.
    pub fn encode(&self) -> (Vec<u8>, String) {
        let mut out = TAG.to_vec();
        put(&mut out, self.json.len());
        out.extend(&self.json);
        for p in &self.parts {
            out.extend(p.from);
            out.extend(p.to);
            put(&mut out, p.data.len());
            out.extend(&p.data);
        }
        let pin = digest(&out);
        (out, pin)
    }
    /// Import a pinned delta. Endpoint verification is deferred until apply.
    pub fn open(bytes: &[u8], pin: &str) -> Result<Self, String> {
        if bytes.len() > super::super::MAX_FILE || !bytes.starts_with(TAG) || digest(bytes) != pin {
            return Err("bad delta or pin".into());
        }
        let mut data = &bytes[8..];
        let size = word(&mut data)?;
        if size > 1 << 20 {
            return Err("delta layout too large".into());
        }
        let json = take(&mut data, size)?.to_vec();
        let (_, ty, len) = layout(&json)?;
        let mut parts = Vec::new();
        for i in 0..len.div_ceil(BLOCK) {
            let from = take(&mut data, 32)?.try_into().unwrap();
            let to = take(&mut data, 32)?.try_into().unwrap();
            let n = word(&mut data)?;
            if n > MAX_RESIDUAL || (n == 0) != (from == to) {
                return Err("bad delta length".into());
            }
            let body = take(&mut data, n)?;
            if n != 0 && !crate::fast_paths::zstd_frame_matches(body, width(len, i)) {
                return Err("bad delta frame".into());
            }
            parts.push(Part {
                from,
                to,
                data: body.to_vec(),
            });
        }
        if !data.is_empty() {
            return Err("trailing delta data".into());
        }
        Ok(Self {
            json,
            ty,
            len,
            parts,
            decoded: 0,
        })
    }
}
