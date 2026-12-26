use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
#[cfg(not(unix))]
use std::sync::Mutex;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

pub mod planner;
const MAGIC: &[u8; 8] = b"QATQLP01";
const ENTRY: usize = 72;
const MAX_GEOMETRY: usize = 16384;
// Only the one-shot tile verifier dispatches to CommonCrypto. Writers still
// commit the portable SHA-256 digest, so both implementations must agree.
pub(super) fn tile_digest(data: &[u8]) -> [u8; 32] {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Ok(len) = u32::try_from(data.len())
        && len >= 1024
    {
        unsafe extern "C" {
            fn CC_SHA256(data: *const std::ffi::c_void, len: u32, md: *mut u8) -> *mut u8;
        }
        let mut out = [0u8; 32];
        // SAFETY: CommonDigest.h defines CC_LONG as uint32_t. data covers
        // exactly len readable bytes, out is a distinct 32-byte writable
        // buffer and this synchronous system routine retains neither pointer.
        let result = unsafe { CC_SHA256(data.as_ptr().cast(), len, out.as_mut_ptr()) };
        if result == out.as_mut_ptr() {
            return out;
        }
    }
    Sha256::digest(data).into()
}

// The caller verifies the appended region before exposing the private buffer.
// Use this same decode path when measuring plans and replaying candidates.
fn append_tile<'a>(
    bytes: &[u8],
    len: usize,
    g: &Geometry,
    dictionary: Option<&'a zstd::dict::DecoderDictionary<'static>>,
    decoder: &mut Option<zstd::bulk::Decompressor<'a>>,
    out: &mut Vec<u8>,
) -> Fallible<()> {
    match bytes {
        [0, raw @ ..] if raw.len() == len => out.extend_from_slice(raw),
        [1, frame @ ..] => {
            if !len.is_multiple_of(2) {
                return Err("invalid plane length".into());
            }
            let split = zstd_decompress_exact(frame, len).map_err(err)?;
            let (lo, hi) = split.split_at(len / 2);
            let start = out.len();
            out.resize(start + len, 0);
            crate::fast_paths::untranspose_u16_le_into(hi, lo, false, &mut out[start..]);
        }
        _ => {
            let raw = planner::unpack(bytes, len, g, dictionary, decoder)?;
            if raw.len() != len {
                return Err("invalid decoded length".into());
            }
            if out.capacity() == 0 {
                *out = raw
            } else {
                out.extend_from_slice(&raw)
            }
        }
    }
    Ok(())
}

struct Record {
    len: usize,
    raw: usize,
    encoded_hash: [u8; 32],
    raw_hash: [u8; 32],
}
struct Stream {
    start: u64,
    records: Vec<Record>,
}
/// Immutable LP01 index. A trusted pin authenticates the index. Payloads
/// are checked on demand against both encoded and decoded commitments.
pub struct Sealed {
    #[cfg(test)]
    pub(super) before_read: Option<fn(usize)>,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    dictionary: Option<zstd::dict::DecoderDictionary<'static>>,
    geometry: Geometry,
    tokens: usize,
    size: usize,
    streams: Vec<Stream>,
}

impl Snapshot<'_> {
    /// Freeze one generation into a new independent file. Keep the returned
    /// index pin separately. Layer-relative predictors are materialized.
    pub fn seal(&self, path: &Path) -> Fallible<String> {
        let mut pin = String::new();
        write_staged(path, false, |f| {
            pin = self.freeze(f, None)?;
            Ok(())
        })?;
        Ok(pin)
    }
    pub(super) fn freeze(
        &self,
        f: &mut File,
        mut capture: Option<&mut Vec<u8>>,
    ) -> Fallible<String> {
        if self.tokens() > (64 << 20) / self.stride {
            return Err("LP01 stream exceeds 64 MiB".into());
        }
        let meta = serde_json::to_vec(self.geometry()).map_err(|e| e.to_string())?;
        if meta.len() > MAX_GEOMETRY {
            return Err("oversized geometry".into());
        }
        let count = self.m.streams.first().ok_or("missing streams")?.len();
        let records = count
            .checked_mul(self.m.streams.len())
            .filter(|n| (1..=RECORDS).contains(n))
            .ok_or("invalid LP01 record count")?;
        let size = 16 + meta.len() + ENTRY * records;
        let mut index = Vec::with_capacity(size);
        index.extend(MAGIC);
        index.extend((meta.len() as u32).to_le_bytes());
        index.extend((records as u32).to_le_bytes());
        index.extend(meta);
        f.seek(SeekFrom::Start(size as u64)).map_err(err)?;
        for (s, stream) in self.m.streams.iter().enumerate() {
            for (i, b) in stream.iter().enumerate() {
                let mut data = self.payload(b)?;
                let raw = self.verify(s, i, &data)?;
                if data.first() == Some(&5) || data.len() > raw.len() + 1 {
                    data = encode(&raw, self.geometry())?;
                }
                if let Some(all) = &mut capture {
                    all.extend_from_slice(&raw);
                    let alt = codec::dense(&raw, self.geometry())?;
                    if alt.len() < data.len() {
                        data = alt;
                    }
                }
                if !(2..=raw.len() + 1).contains(&data.len()) {
                    return Err("invalid encoded length".into());
                }
                index.extend((b.rows as u32).to_le_bytes());
                index.extend((data.len() as u32).to_le_bytes());
                index.extend(Sha256::digest(&data));
                index.extend(Sha256::digest(&raw));
                f.write_all(&data).map_err(err)?;
            }
        }
        f.rewind().map_err(err)?;
        f.write_all(&index).map_err(err)?;
        Ok(digest(&index))
    }
}
impl Sealed {
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
    pub fn tokens(&self) -> usize {
        self.tokens
    }
    pub fn open(path: &Path, pin: &str) -> Fallible<Self> {
        Self::from_file(
            crate::checkpoint::open_regular(path).map_err(err)?,
            pin,
            None,
        )
    }
    fn from_file(mut f: File, pin: &str, dictionary: Option<Vec<u8>>) -> Fallible<Self> {
        f.rewind().map_err(err)?;
        let length = f.metadata().map_err(err)?.len();
        let mut index = vec![0; 16];
        f.read_exact(&mut index).map_err(err)?;
        let mut words = &index[8..];
        let n = super::super::word(&mut words)?;
        let count = super::super::word(&mut words)?;
        let (magic, extra) = if dictionary.is_some() {
            (b"QATQQD01", 32)
        } else {
            (MAGIC, 0)
        };
        if &index[..8] == b"QATQQD01" && dictionary.is_none() {
            return Err("QD01 requires a dictionary".into());
        }
        if &index[..8] != magic
            || n > MAX_GEOMETRY
            || count == 0
            || count > RECORDS
            || !is_digest(pin)
        {
            return Err("invalid LP01 prefix".into());
        }
        // Prefix limits bound this arithmetic even on 32-bit hosts.
        let header = 16 + n + extra + ENTRY * count;
        if header as u64 > length {
            return Err("truncated LP01 index".into());
        }
        index.resize(header, 0);
        f.read_exact(&mut index[16..]).map_err(err)?;
        if digest(&index) != pin {
            return Err("LP01 pin mismatch".into());
        }
        let geometry: Geometry =
            serde_json::from_slice(&index[16..16 + n]).map_err(|e| e.to_string())?;
        if let Some(d) = &dictionary
            && Sha256::digest(d)[..] != index[16 + n..16 + n + extra]
        {
            return Err("dictionary mismatch".into());
        }
        let stride = geometry.check()?;
        let num = geometry.layers.len() * 2;
        if !count.is_multiple_of(num) {
            return Err("inconsistent stream counts".into());
        }
        let count = count / num;
        let mut offset = index.len() as u64;
        let body = &index[16 + n + extra..];
        let mut streams = Vec::with_capacity(num);
        let mut size = 0usize;
        for (s, entries) in body.chunks_exact(count * ENTRY).enumerate() {
            let start = offset;
            let mut records = Vec::with_capacity(count);
            for (i, e) in entries.chunks_exact(ENTRY).enumerate() {
                let mut bytes = e;
                let rows = super::super::word(&mut bytes)?;
                let len = super::super::word(&mut bytes)?;
                if rows == 0
                    || rows > TILE / stride
                    || len < 2
                    || len > rows * stride + 1
                    || e[..4] != body[i * ENTRY..i * ENTRY + 4]
                {
                    return Err("invalid LP01 record".into());
                }
                let raw = rows * stride;
                if s == 0 {
                    size = size.checked_add(raw).ok_or("stream overflow")?;
                }
                offset += len as u64;
                records.push(Record {
                    len,
                    raw,
                    encoded_hash: bytes[..32].try_into().unwrap(),
                    raw_hash: bytes[32..].try_into().unwrap(),
                });
            }
            streams.push(Stream { start, records });
        }
        if size > 64 << 20 || offset != length {
            return Err("LP01 length mismatch".into());
        }
        Ok(Self {
            #[cfg(test)]
            before_read: None,
            #[cfg(unix)]
            file: f,
            #[cfg(not(unix))]
            file: Mutex::new(f),
            geometry,
            dictionary: dictionary
                .as_deref()
                .map(zstd::dict::DecoderDictionary::try_copy)
                .transpose()
                .map_err(err)?,
            tokens: size / stride,
            size,
            streams,
        })
    }
    fn read_stream(&self, i: usize) -> Fallible<Vec<u8>> {
        #[cfg(test)]
        if let Some(hook) = self.before_read {
            hook(i)
        }
        let data = self.payload_stream(i)?;
        self.decode(i, &mut data.as_slice())
    }
    fn payload_stream(&self, i: usize) -> Fallible<Vec<u8>> {
        let stream = &self.streams[i];
        // Each record contributes at most raw+1, and the whole stream is capped.
        let len = stream.records.iter().map(|r| r.len).sum();
        self.payload_at(stream.start, len)
    }
    fn payload_at(&self, offset: u64, len: usize) -> Fallible<Vec<u8>> {
        let mut data = vec![0; len];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(&mut data, offset).map_err(err)?;
        }
        #[cfg(not(unix))]
        {
            let mut f = self.file.lock().map_err(|_| "file lock poisoned")?;
            f.seek(SeekFrom::Start(offset)).map_err(err)?;
            f.read_exact(&mut data).map_err(err)?;
        }
        Ok(data)
    }
    fn decode(&self, i: usize, data: &mut &[u8]) -> Fallible<Vec<u8>> {
        self.decode_records(&self.streams[i].records, data, self.size)
    }
    fn decode_records(
        &self,
        records: &[Record],
        data: &mut &[u8],
        size: usize,
    ) -> Fallible<Vec<u8>> {
        let mut out = if records.len() == 1 {
            Vec::new()
        } else {
            Vec::with_capacity(size)
        };
        let mut decoder = None;
        for r in records {
            let bytes = data.split_off(..r.len).ok_or("truncated record")?;
            if tile_digest(bytes) != r.encoded_hash {
                return Err("encoded hash mismatch".into());
            }
            let start = out.len();
            append_tile(
                bytes,
                r.raw,
                &self.geometry,
                self.dictionary.as_ref(),
                &mut decoder,
                &mut out,
            )?;
            if tile_digest(&out[start..]) != r.raw_hash {
                return Err("decoded hash mismatch".into());
            }
        }
        Ok(out)
    }
    /// Stream verified K,V pairs to a private staging file and publish
    /// only on success. Also works when one pair fills the entire worker budget.
    pub fn restore_file(&self, path: &Path) -> Fallible<()> {
        write_staged(path, false, |f| {
            for i in 0..self.streams.len() {
                f.write_all(&self.read_stream(i)?).map_err(err)?;
            }
            Ok(())
        })
    }
    /// Restore a single stream atomically, up to 64 MiB.
    pub fn restore_into(&self, i: usize, out: &mut [u8]) -> Fallible<()> {
        if self.size > 64 << 20 || out.len() != self.size || i >= self.streams.len() {
            return Err("invalid stream or length".into());
        }
        out.copy_from_slice(&self.read_stream(i)?);
        Ok(())
    }

    /// Dynamically dispatch independent K and V streams into a bounded
    /// window. Only a fully verified pair is yielded. Stage effects until Ok.
    /// Early return or cancellation fails the operation. The caller owns
    /// any retained layers. Blocking filesystem operations finish before join.
    pub fn with_workers<T>(
        &self,
        jobs: usize,
        ahead: usize,
        cancel: &AtomicBool,
        consume: impl FnOnce(&mut dyn Iterator<Item = Fallible<Layer>>) -> Fallible<T>,
    ) -> Fallible<T> {
        if !(1..=8).contains(&jobs) || ahead > 8 {
            return Err("invalid pipeline settings".into());
        }
        let window = (jobs * (ahead + 1)).max(2).min(self.streams.len());
        if self.size > (128 << 20) / (window + 2) {
            return Err("decoded window exceeds budget".into());
        }
        type Work = (usize, mpsc::SyncSender<Fallible<Vec<u8>>>);
        let (tx, rx) = mpsc::channel::<Work>();
        let work = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let stopped = AtomicBool::new(false);
        let stopped = &stopped;
        let active = || !cancel.load(Ordering::Acquire) && !stopped.load(Ordering::Acquire);
        thread::scope(move |scope| {
            // Own the only producer inside the scope, including on unwind.
            let producer = tx;
            let mut handles = Vec::new();
            for _ in 0..jobs.min(window) {
                let work = work.clone();
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            while active() {
                                let task = work.lock().expect("task queue").recv();
                                let Ok((i, reply)) = task else { break };
                                if !active() || reply.send(self.read_stream(i)).is_err() {
                                    break;
                                }
                            }
                        })
                        .map_err(err)?,
                );
            }
            drop(work);
            let mut pending = VecDeque::new();
            let mut next = 0;
            let mut take = || -> Fallible<Vec<u8>> {
                if !active() {
                    return Err("cancelled".into());
                }
                while pending.len() < window && next < self.streams.len() {
                    let (send, recv) = mpsc::sync_channel(1);
                    producer.send((next, send)).map_err(|_| "dispatch failed")?;
                    pending.push_back(recv);
                    next += 1;
                }
                pending
                    .pop_front()
                    .ok_or("incomplete queue")?
                    .recv()
                    .map_err(|_| "worker lost")?
            };
            let mut delivered = 0;
            let mut failed = false;
            let mut layers = std::iter::from_fn(|| {
                if failed {
                    return None;
                }
                let id = *self.geometry.layers.get(delivered)?;
                let pair = (|| {
                    let k = take()?;
                    let v = take()?;
                    if !active() {
                        return Err("cancelled".into());
                    }
                    Ok(Layer { id, k, v })
                })();
                if pair.is_ok() {
                    delivered += 1
                } else {
                    failed = true
                }
                Some(pair)
            });
            let result = consume(&mut layers);
            stopped.store(true, Ordering::Release);
            drop(producer);
            drop(pending);
            let mut panicked = false;
            for handle in handles {
                panicked |= handle.join().is_err();
            }
            let value = result?;
            if panicked
                || failed
                || delivered != self.geometry.layers.len()
                || cancel.load(Ordering::Acquire)
            {
                return Err("incomplete sealed restore".into());
            }
            Ok(value)
        })
    }
}

impl Sealed {
    pub(in crate::checkpoint::portable) fn verify_all(&self) -> Fallible<()> {
        for i in 0..self.streams.len() {
            self.read_stream(i)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn tile_verification_matches_portable_sha256() {
    let b: Vec<_> = (0..TILE + 3)
        .map(|i| (i.wrapping_mul(31) >> 4) as u8)
        .collect();
    for n in [
        0,
        1,
        63,
        64,
        65,
        1023,
        1024,
        1025,
        32768,
        131073,
        TILE,
        TILE + 1,
    ] {
        for start in [0, 1, 2] {
            let data = &b[start..start + n];
            assert_eq!(tile_digest(data)[..], Sha256::digest(data)[..]);
        }
    }
}
