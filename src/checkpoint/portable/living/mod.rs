//! Immutable local KV generations. A trusted pin selects a commit. See
//! docs/CHECKPOINT_V0_9.md for the private-directory and durability contract.
use super::{digest, is_digest, read_bounded, write_staged};
use crate::fast_paths::{zstd_compress, zstd_decompress_exact};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};
const TILE: usize = 1 << 20;
const INDEX: usize = 16 << 20;
const PAGE: usize = 32;
const RECORDS: usize = 262144;
type Fallible<T> = Result<T, String>;
fn err(e: std::io::Error) -> String {
    e.to_string()
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Precision {
    F16,
    Bf16,
}
/// Layer IDs and head IDs describe the serialized order. Each layer has
/// a K stream followed by a V stream, both token-major little-endian.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub identity: String,
    pub dtype: Precision,
    pub layers: Vec<u32>,
    pub heads: Vec<u32>,
    pub width: usize,
}
impl Geometry {
    fn check(&self) -> Fallible<usize> {
        fn valid(ids: &[u32]) -> bool {
            !ids.is_empty()
                && ids.len() <= 512
                && ids.iter().enumerate().all(|(i, x)| !ids[..i].contains(x))
        }
        if !is_digest(&self.identity)
            || !valid(&self.layers)
            || !valid(&self.heads)
            || !(1..=1024).contains(&self.width)
        {
            return Err("invalid KV geometry".into());
        }
        Ok(self.width * self.heads.len() * 2)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Tile {
    object: String,
    raw: String,
    rows: usize,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    pages: Vec<Vec<String>>,
    format: String,
    geometry: Geometry,
    tokens: usize,
    streams: Vec<Vec<Tile>>,
}
impl Manifest {
    fn check(&self) -> Fallible<usize> {
        let stride = self.geometry.check()?;
        if self.format != "QATQLG01"
            || self.tokens == 0
            || self.streams.len() != 2 * self.geometry.layers.len()
        {
            return Err("invalid generation".into());
        }
        let mut count = 0;
        for s in &self.streams {
            if !s
                .iter()
                .map(|b| b.rows)
                .eq(self.streams[0].iter().map(|b| b.rows))
            {
                return Err("inconsistent tile boundaries".into());
            }
            count += s.len();
            if count > RECORDS {
                return Err("too many tiles".into());
            }
            let mut n = 0usize;
            for b in s {
                if b.rows == 0
                    || b.rows > TILE / stride
                    || !is_digest(&b.object)
                    || !is_digest(&b.raw)
                {
                    return Err("invalid tile metadata".into());
                }
                n = n.checked_add(b.rows).ok_or("token overflow")?;
            }
            if n != self.tokens {
                return Err("inconsistent token count".into());
            }
        }
        Ok(stride)
    }
}
/// Owns an exclusive process lock until drop. Use one dedicated, private directory.
pub struct Store {
    path: PathBuf,
    _lock: File,
    writes: std::sync::Mutex<()>,
}
#[derive(Default, Debug)]
pub struct Commit {
    pub plan: Plan,
    pub pin: String,
    pub written: u64,
    pub reused: usize,
    pub copied: usize,
}
pub struct Snapshot<'a> {
    store: &'a Store,
    m: Manifest,
    stride: usize,
}
impl Store {
    pub fn create(path: &Path) -> Fallible<Self> {
        let mut d = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            d.mode(0o700);
        }
        d.create(path).map_err(err)?;
        let f = File::create_new(path.join("QATQLG01")).map_err(err)?;
        f.sync_all().map_err(err)?;
        let store = Self::open(path)?;
        store.barrier()?;
        #[cfg(unix)]
        File::open(store.path.parent().ok_or("no parent")?)
            .and_then(|p| p.sync_all())
            .map_err(err)?;
        Ok(store)
    }
    pub fn open(path: &Path) -> Fallible<Self> {
        let path = path.canonicalize().map_err(err)?;
        let file = crate::checkpoint::open_regular(&path.join("QATQLG01")).map_err(err)?;
        file.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => "checkpoint store is locked".to_string(),
            std::fs::TryLockError::Error(err) => format!("checkpoint lock failed: {err}"),
        })?;
        Ok(Self {
            path,
            _lock: file,
            writes: std::sync::Mutex::new(()),
        })
    }
    fn publish(&self, name: &str, data: &[u8], c: &mut Commit) -> Fallible<()> {
        let _guard = self.writes.lock().map_err(|_| "store lock poisoned")?;
        let path = self.path.join(name);
        if path.try_exists().map_err(err)? {
            if read_bounded(&path, data.len())? != data {
                return Err("existing object differs".into());
            }
            c.reused += 1;
        } else {
            write_staged(&path, false, |f| {
                f.write_all(data).and_then(|_| f.sync_all()).map_err(err)
            })?;
            c.written += data.len() as u64;
        }
        Ok(())
    }
    fn barrier(&self) -> Fallible<()> {
        #[cfg(unix)]
        File::open(&self.path)
            .and_then(|f| f.sync_all())
            .map_err(err)?;
        Ok(())
    }
    fn commit(&self, mut m: Manifest, mut c: Commit) -> Fallible<Commit> {
        m.check()?;
        let previous = std::mem::take(&mut m.pages);
        for (i, s) in m.streams.iter_mut().enumerate() {
            let mut pages = previous.get(i).cloned().unwrap_or_default();
            if pages.len() > s.len() / PAGE {
                return Err("stale page count".into());
            }
            for (id, page) in pages.iter().zip(s.chunks_exact(PAGE)) {
                if digest(&serde_json::to_vec(page).map_err(|e| e.to_string())?) != *id {
                    return Err("stale page".into());
                }
            }
            for page in s.chunks_exact(PAGE).skip(pages.len()) {
                let bytes = serde_json::to_vec(page).map_err(|e| e.to_string())?;
                let pin = digest(&bytes);
                self.publish(&format!("b-{pin}"), &bytes, &mut c)?;
                pages.push(pin);
            }
            *s = s.split_off(s.len() / PAGE * PAGE);
            m.pages.push(pages);
        }
        let data = serde_json::to_vec(&m).map_err(|e| e.to_string())?;
        if data.len() > INDEX {
            return Err("manifest too large".into());
        }
        self.barrier()?;
        let pin = digest(&data);
        self.publish(&format!("g-{pin}"), &data, &mut c)?;
        self.barrier()?;
        c.pin = pin;
        Ok(c)
    }
    /// Reopening any retained pin rolls back without mutating other generations.
    pub fn snapshot(&self, pin: &str) -> Fallible<Snapshot<'_>> {
        if !is_digest(pin) {
            return Err("invalid generation pin".into());
        }
        let bytes = read_bounded(&self.path.join(format!("g-{pin}")), INDEX)?;
        if digest(&bytes) != pin {
            return Err("generation mismatch".into());
        }
        let mut m: Manifest = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        m.geometry.check()?;
        if m.pages.len() != m.streams.len() || m.streams.len() != m.geometry.layers.len() * 2 {
            return Err("invalid page count".into());
        }
        let mut remaining = RECORDS;
        for (s, pages) in m.streams.iter_mut().zip(&m.pages) {
            if s.len() >= PAGE || s.len() > remaining || pages.len() > (remaining - s.len()) / PAGE
            {
                return Err("page overflow".into());
            }
            remaining -= s.len() + pages.len() * PAGE;
            let mut records = Vec::with_capacity(pages.len() * PAGE + s.len());
            for id in pages {
                if !is_digest(id) {
                    return Err("invalid page".into());
                }
                let page = read_bounded(&self.path.join(format!("b-{id}")), 8192)?;
                if digest(&page) != *id {
                    return Err("page mismatch".into());
                }
                let entries: Vec<Tile> =
                    serde_json::from_slice(&page).map_err(|e| e.to_string())?;
                if entries.len() != PAGE {
                    return Err("short page".into());
                }
                records.extend(entries);
            }
            records.append(s);
            *s = records;
        }
        let stride = m.check()?;
        Ok(Snapshot {
            store: self,
            m,
            stride,
        })
    }
    /// Append equal-length tails to every stream, or create a root with no parent.
    pub fn append(
        &self,
        parent: Option<&str>,
        geometry: &Geometry,
        tails: &[&[u8]],
        tile_rows: usize,
    ) -> Fallible<Commit> {
        self.append_with(parent, geometry, tails, tile_rows, None)
    }
    /// Supply a policy to exhaustively score the actual tiles before storing them.
    pub fn append_with(
        &self,
        parent: Option<&str>,
        geometry: &Geometry,
        tails: &[&[u8]],
        tile_rows: usize,
        policy: Option<Policy>,
    ) -> Fallible<Commit> {
        let stride = geometry.check()?;
        if tails.len() != 2 * geometry.layers.len() || tile_rows == 0 || tile_rows > TILE / stride {
            return Err("invalid streams or tile size".into());
        }
        let n = tails[0].len();
        if n == 0 || !n.is_multiple_of(stride) || tails.iter().any(|t| t.len() != n) {
            return Err("invalid tail".into());
        }
        let mut m = match parent {
            Some(pin) => self.snapshot(pin)?.m,
            None => Manifest {
                pages: vec![vec![]; tails.len()],
                format: "QATQLG01".into(),
                geometry: geometry.clone(),
                tokens: 0,
                streams: vec![vec![]; tails.len()],
            },
        };
        if m.geometry != *geometry {
            return Err("identity or geometry mismatch".into());
        }
        let rows = n / stride;
        if rows.div_ceil(tile_rows)
            > (RECORDS - m.streams.iter().map(Vec::len).sum::<usize>()) / tails.len()
        {
            return Err("generation requires compaction".into());
        }
        m.tokens = m.tokens.checked_add(rows).ok_or("token overflow")?;
        let mut c = Commit::default();
        let total = (n as u64)
            .checked_mul(tails.len() as u64)
            .ok_or("size overflow")?;
        for (stream, (s, t)) in m.streams.iter_mut().zip(tails).enumerate() {
            for (i, raw) in t.chunks(tile_rows * stride).enumerate() {
                let start = i * tile_rows * stride;
                let anchor =
                    (stream % 4 >= 2).then(|| &tails[stream - 2][start..start + raw.len()]);
                let data = match policy {
                    Some(policy) => policy.select(raw, geometry, anchor, total, &mut c.plan)?,
                    None => encode(raw, geometry)?,
                };
                s.push(self.save(raw, stride, &data, &mut c)?);
            }
        }
        self.commit(m, c)
    }
    fn save(&self, raw: &[u8], stride: usize, data: &[u8], c: &mut Commit) -> Fallible<Tile> {
        let object = digest(data);
        self.publish(&format!("b-{object}"), data, c)?;
        Ok(Tile {
            object,
            raw: digest(raw),
            rows: raw.len() / stride,
        })
    }
}
mod codec;
mod plan;
pub use plan::{Plan, Policy};
fn encode(raw: &[u8], g: &Geometry) -> Fallible<Vec<u8>> {
    let data = codec::trial(raw, 1, g, None)?;
    if data.len() <= raw.len() {
        Ok(data)
    } else {
        codec::trial(raw, 0, g, None)
    }
}
impl Snapshot<'_> {
    pub fn geometry(&self) -> &Geometry {
        &self.m.geometry
    }
    pub fn tokens(&self) -> usize {
        self.m.tokens
    }
    fn payload(&self, b: &Tile) -> Fallible<Vec<u8>> {
        let data = read_bounded(&self.store.path.join(format!("b-{}", b.object)), TILE + 1)?;
        if digest(&data) != b.object {
            return Err("payload mismatch".into());
        }
        Ok(data)
    }
    fn unpack(&self, stream: usize, index: usize) -> Fallible<Vec<u8>> {
        let b = &self.m.streams[stream][index];
        self.verify(stream, index, &self.payload(b)?)
    }
    fn verify(&self, stream: usize, index: usize, data: &[u8]) -> Fallible<Vec<u8>> {
        let b = &self.m.streams[stream][index];
        let anchor = if data.first() == Some(&5) {
            if stream % 4 < 2
                || self.m.streams[stream - 2].get(index).map(|t| t.rows) != Some(b.rows)
            {
                return Err("invalid anchor position".into());
            }
            Some(self.unpack(stream - 2, index)?)
        } else {
            None
        };
        let raw = codec::decode(
            data,
            b.rows * self.stride,
            self.geometry(),
            anchor.as_deref(),
        )?;
        if digest(&raw) != b.raw {
            return Err("raw mismatch".into());
        }
        Ok(raw)
    }
    pub fn tiles(&self, stream: usize) -> Fallible<impl Iterator<Item = Fallible<Vec<u8>>> + '_> {
        let n = self.m.streams.get(stream).ok_or("unknown stream")?.len();
        Ok((0..n).map(move |i| self.unpack(stream, i)))
    }
    /// No caller-visible writes on failure. Large streams use the tiled API.
    pub fn restore_into(&self, stream: usize, out: &mut [u8]) -> Fallible<()> {
        let s = self.m.streams.get(stream).ok_or("unknown stream")?;
        if out.len() > 64 << 20 || self.m.tokens.checked_mul(self.stride) != Some(out.len()) {
            return Err("destination size".into());
        }
        let mut tmp = Vec::with_capacity(out.len());
        for i in 0..s.len() {
            tmp.extend(self.unpack(stream, i)?)
        }
        out.copy_from_slice(&tmp);
        Ok(())
    }
}

#[cfg(test)]
mod tests;

mod branch;
mod transform;
pub use transform::{Mode, Transform};
mod progressive;
pub use progressive::Layer;
pub(crate) mod cli;
pub(super) fn run(args: &[&str]) -> Fallible<()> {
    cli::run(args)
}
pub mod paged;
mod sealed;
pub use sealed::{Sealed, planner};
mod adaptive;
pub use adaptive::Selection;
