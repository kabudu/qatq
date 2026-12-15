//! Indexed, byte-exact access to immutable checkpoint archives.

mod range;
pub use range::{RangeArchive, RangeRead, RecoveryFailure, RecoveryReport};

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::File,
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};

use super::{
    Block, Dtype, Identity, MAX_BLOCK, MAX_BLOCKS, MAX_FORMAT, Manifest, Span, decode_delta_sized,
    decode_object_sized, digest, encode_delta, encode_object, ensure_store, hex_digest, is_digest,
    open_regular, publish_manifest, read_independent, read_json, read_manifest, read_resolved,
    validate_layout, write_staged,
};

const MAGIC: &[u8; 8] = b"QATQARC1";
const FOOTER_LEN: u64 = 40;
const MAX_SNAPSHOTS: usize = 256;
const BASE_CANDIDATES: usize = 4;
// Includes the comma, field name and largest allowed decimal object index.
const BASE_INDEX_OVERHEAD: usize = 13;

pub(crate) const HELP: &str = "\
qatq checkpoint archive pack <archive> <identity.json> <name> <manifest.json> <manifest-sha256> <store> [...] [--independent]
qatq checkpoint archive index <archive> <index-sha256> <range-index> [--parity-bytes <limit>] [--parity-layout <locality|spread>]
qatq checkpoint archive recovery-report <archive> <range-index> <root-sha256> <name> <gap-bytes> [<first-block> <end-block> | <tensor> <first-token> <end-token>]
qatq checkpoint archive range <archive> <range-index> <root-sha256> <name> <first-block> <end-block> <output>
qatq checkpoint archive tensor-range <archive> <range-index> <root-sha256> <name> <tensor> <first-token> <end-token> <output>
qatq checkpoint archive compact <archive> <index-sha256> <output> <name> [...]
qatq checkpoint archive list <archive> <index-sha256>
qatq checkpoint archive verify <archive> <index-sha256>
qatq checkpoint archive read <archive> <index-sha256> <name> <block-index> <output>
qatq checkpoint archive restore <archive> <index-sha256> <name> <output>
qatq checkpoint archive export <archive> <index-sha256> <name> <store> <manifest.json> [--with-deltas]";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    identity: Identity,
    objects: Vec<Object>,
    snapshots: Vec<Snapshot>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Object {
    digest: String,
    dtype: Dtype,
    len: usize,
    offset: u64,
    encoded_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    base: Option<usize>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    name: String,
    blocks: Vec<SnapshotBlock>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotBlock {
    span: Span,
    object: usize,
}

struct CheckedObject {
    raw: Vec<u8>,
    encoded: Vec<u8>,
    base_encoded: Option<Vec<u8>>,
}

/// An archive could not be opened, validated, read or restored.
#[derive(Debug)]
pub struct ArchiveError(String);

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ArchiveError {}

impl From<String> for ArchiveError {
    fn from(error: String) -> Self {
        Self(error)
    }
}

/// An immutable archive with a verified index. Payloads are checked on access.
pub struct Archive {
    file: File,
    index: Index,
}

impl Archive {
    /// Open an archive using the index SHA-256 from a trusted source.
    ///
    /// # Errors
    ///
    /// Returns an error if the file, index digest or any index entry is invalid.
    pub fn open(path: &Path, expected_index_sha256: &str) -> Result<Self, ArchiveError> {
        if !is_digest(expected_index_sha256) {
            return Err("invalid archive index SHA-256".to_owned().into());
        }
        let mut file = open_regular(path).map_err(|err| format!("{}: {err}", path.display()))?;
        let size = file.metadata().map_err(io_error)?.len();
        let mut magic = [0; MAGIC.len()];
        file.read_exact(&mut magic).map_err(io_error)?;
        if &magic != MAGIC || size < MAGIC.len() as u64 + FOOTER_LEN {
            return Err("invalid checkpoint archive header".to_owned().into());
        }
        file.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
            .map_err(io_error)?;
        let mut footer = [0; FOOTER_LEN as usize];
        file.read_exact(&mut footer).map_err(io_error)?;
        let (len, stored_digest) = footer.split_at(8);
        let len = u64::from_le_bytes(len.try_into().expect("footer length field is eight bytes"));
        if len == 0 || len > MAX_FORMAT as u64 || len > size - FOOTER_LEN - MAGIC.len() as u64 {
            return Err("checkpoint archive index exceeds file or size limit"
                .to_owned()
                .into());
        }
        let index_start = size - FOOTER_LEN - len;
        let bytes = read_range(&mut file, index_start, len as usize)?;
        let actual = digest(&bytes);
        if actual != expected_index_sha256 || actual != hex_digest(stored_digest) {
            return Err("checkpoint archive index SHA-256 mismatch"
                .to_owned()
                .into());
        }
        let index =
            serde_json::from_slice(&bytes).map_err(|err| format!("archive index: {err}"))?;
        validate_index(&index, index_start)?;
        Ok(Self { file, index })
    }

    /// List snapshot names and their block counts in archive order.
    pub fn snapshots(&self) -> impl Iterator<Item = (&str, usize)> {
        self.index
            .snapshots
            .iter()
            .map(|snapshot| (snapshot.name.as_str(), snapshot.blocks.len()))
    }

    /// Verify and return one zero-based block from the named snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing snapshot, an out-of-range block index or
    /// invalid object bytes.
    pub fn read_block(&mut self, name: &str, block_index: usize) -> Result<Vec<u8>, ArchiveError> {
        let block = find_snapshot(&self.index, name)?
            .blocks
            .get(block_index)
            .ok_or_else(|| "archive block index out of range".to_owned())?;
        let checked = checked_object(&mut self.file, &self.index.objects, block.object)?;
        Ok(checked.raw)
    }

    /// Verify and restore one snapshot. The output must not already exist.
    ///
    /// # Errors
    ///
    /// Returns an error if any required object is invalid or the output cannot
    /// be atomically published.
    pub fn restore(&mut self, name: &str, output: &Path) -> Result<(), ArchiveError> {
        let snapshot = find_snapshot(&self.index, name)?;
        write_staged(output, false, |file| {
            let mut file = BufWriter::with_capacity(128 * 1024, file);
            for block in &snapshot.blocks {
                let checked = checked_object(&mut self.file, &self.index.objects, block.object)?;
                file.write_all(&checked.raw).map_err(io_error)?;
            }
            file.flush().map_err(io_error)
        })?;
        Ok(())
    }

    /// Verify every object, including delta bases, with bounded working memory.
    ///
    /// # Errors
    ///
    /// Returns an error if any object is missing or corrupt.
    pub fn verify(&mut self) -> Result<(), ArchiveError> {
        for object in 0..self.index.objects.len() {
            checked_object(&mut self.file, &self.index.objects, object)?;
        }
        Ok(())
    }
}

pub(super) fn run(args: &[&str]) -> Result<(), String> {
    let result = match args {
        [] | ["--help"] | ["-h"] => {
            println!("{HELP}");
            return Ok(());
        }
        ["compact", path, sha, out, keep @ ..] => {
            let archive = Archive::open(Path::new(path), sha).map_err(|e| e.to_string())?;
            println!("{}", compact(archive, Path::new(out), keep)?);
            return Ok(());
        }
        ["pack", output, identity, snapshots @ ..] => {
            let (snapshots, independent) = match snapshots.strip_suffix(&["--independent"]) {
                Some(snapshots) => (snapshots, true),
                None => (snapshots, false),
            };
            let hash = pack(
                Path::new(output),
                Path::new(identity),
                snapshots,
                independent,
            )?;
            println!("{hash}");
            return Ok(());
        }
        ["index", archive, sha, output, flags @ ..] => {
            let mut budget = None;
            let mut layout = None;
            for flag in flags.chunks(2) {
                match flag {
                    ["--parity-bytes", bytes] if budget.is_none() => {
                        budget = Some(
                            bytes
                                .parse::<u64>()
                                .map_err(|_| "invalid parity byte budget")?,
                        );
                    }
                    ["--parity-layout", policy] if layout.is_none() => {
                        layout = Some(match *policy {
                            "locality" => range::ParityLayout::Locality,
                            "spread" => range::ParityLayout::Spread,
                            _ => {
                                return Err(
                                    "invalid parity layout, expected locality or spread".into()
                                );
                            }
                        });
                    }
                    _ => return Err(HELP.to_owned()),
                }
            }
            let budget = budget.unwrap_or(0);
            if budget == 0 && layout.is_some() {
                return Err("parity layout requires a positive parity byte budget".into());
            }
            let root = range::build(
                Path::new(archive),
                sha,
                Path::new(output),
                budget,
                layout.unwrap_or_default(),
            )?;
            println!("{root}");
            return Ok(());
        }
        [
            "recovery-report",
            archive,
            index,
            root,
            name,
            gap,
            selection @ ..,
        ] => {
            let gap = gap.parse::<u64>().map_err(|_| "invalid gap size")?;
            let selection = match selection {
                [] => None,
                [first, end] => {
                    let first = first.parse::<usize>().map_err(|_| "invalid first block")?;
                    let end = end.parse::<usize>().map_err(|_| "invalid end block")?;
                    Some(range::Selection::Blocks(first..end))
                }
                [tensor, first, end] => {
                    let first = first.parse::<u64>().map_err(|_| "invalid first token")?;
                    let end = end.parse::<u64>().map_err(|_| "invalid end token")?;
                    Some(range::Selection::Tensor(tensor, first..end))
                }
                _ => return Err(HELP.to_owned()),
            };
            let report = range::report_files(
                Path::new(archive),
                Path::new(index),
                root,
                name,
                selection,
                gap,
            )?;
            println!(
                "{}",
                serde_json::to_string(&report).map_err(|err| err.to_string())?
            );
            return Ok(());
        }
        ["range", archive, index, root, name, first, end, output] => {
            let first = first.parse::<usize>().map_err(|_| "invalid first block")?;
            let end = end.parse::<usize>().map_err(|_| "invalid end block")?;
            return range::restore_files(
                Path::new(archive),
                Path::new(index),
                root,
                name,
                range::Selection::Blocks(first..end),
                Path::new(output),
            );
        }
        [
            "tensor-range",
            archive,
            index,
            root,
            name,
            tensor,
            first,
            end,
            output,
        ] => {
            let first = first.parse::<u64>().map_err(|_| "invalid first token")?;
            let end = end.parse::<u64>().map_err(|_| "invalid end token")?;
            return range::restore_files(
                Path::new(archive),
                Path::new(index),
                root,
                name,
                range::Selection::Tensor(tensor, first..end),
                Path::new(output),
            );
        }
        ["list", path, hash] => {
            let archive = Archive::open(Path::new(path), hash).map_err(|err| err.to_string())?;
            let snapshots: Vec<_> = archive
                .snapshots()
                .map(|(name, blocks)| serde_json::json!({"name": name, "blocks": blocks}))
                .collect();
            let objects = &archive.index.objects;
            println!(
                "{}",
                serde_json::json!({
                    "snapshots": snapshots,
                    "identity": archive.index.identity,
                    "objects": objects.len(),
                    "delta_objects": objects.iter().filter(|object| object.base.is_some()).count(),
                    "encoded_object_bytes": objects.iter().map(|object| object.encoded_len as u64).sum::<u64>(),
                })
            );
            return Ok(());
        }
        ["verify", path, hash] => {
            Archive::open(Path::new(path), hash).and_then(|mut archive| archive.verify())
        }
        ["read", path, hash, name, index, output] => {
            let index = index
                .parse::<usize>()
                .map_err(|_| "invalid archive block index")?;
            Archive::open(Path::new(path), hash).and_then(|mut archive| {
                let data = archive.read_block(name, index)?;
                write_staged(Path::new(output), false, |file| {
                    file.write_all(&data).map_err(io_error)
                })?;
                Ok(())
            })
        }
        ["restore", path, hash, name, output] => Archive::open(Path::new(path), hash)
            .and_then(|mut archive| archive.restore(name, Path::new(output))),
        ["export", path, hash, name, store, manifest, flags @ ..]
            if flags.is_empty() || *flags == ["--with-deltas"] =>
        {
            let mut archive =
                Archive::open(Path::new(path), hash).map_err(|err| err.to_string())?;
            let hash = export(
                &mut archive,
                name,
                Path::new(store),
                Path::new(manifest),
                !flags.is_empty(),
            )?;
            println!("{hash}");
            return Ok(());
        }
        _ => return Err(HELP.to_owned()),
    };
    result.map_err(|err| err.to_string())
}

fn io_error(err: io::Error) -> String {
    err.to_string()
}

fn read_range(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
    let mut data = vec![0; len];
    file.read_exact(&mut data).map_err(io_error)?;
    Ok(data)
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
}

fn validate_index(index: &Index, index_start: u64) -> Result<(), String> {
    if index.objects.is_empty()
        || index.objects.len() > MAX_BLOCKS
        || index.snapshots.is_empty()
        || index.snapshots.len() > MAX_SNAPSHOTS
    {
        return Err("invalid checkpoint archive object or snapshot count".into());
    }
    let mut offset = MAGIC.len() as u64;
    let mut digests = HashSet::new();
    for (id, object) in index.objects.iter().enumerate() {
        if object.offset != offset
            || object.len == 0
            || object.len > MAX_BLOCK
            || object.encoded_len == 0
            || object.encoded_len > object.len + usize::from(object.base.is_none())
            || !is_digest(&object.digest)
            || !digests.insert(&object.digest)
        {
            return Err(format!("invalid checkpoint archive object {id}"));
        }
        if let Some(base) = object.base
            && (base >= id
                || index.objects[base].base.is_some()
                || index.objects[base].dtype != object.dtype
                || index.objects[base].len != object.len)
        {
            return Err(format!("invalid checkpoint archive base for object {id}"));
        }
        offset += object.encoded_len as u64;
    }
    if offset != index_start {
        return Err("checkpoint archive payload bounds do not match index".into());
    }
    let mut names = HashSet::new();
    let mut referenced = HashSet::new();
    let mut spans = 0;
    for snapshot in &index.snapshots {
        spans += snapshot.blocks.len();
        if spans > MAX_BLOCKS || !valid_name(&snapshot.name) || !names.insert(&snapshot.name) {
            return Err("invalid checkpoint archive snapshot name or span count".into());
        }
        validate_layout(
            1,
            &index.identity,
            snapshot.blocks.iter().map(|block| &block.span).enumerate(),
        )?;
        for block in &snapshot.blocks {
            let object = index
                .objects
                .get(block.object)
                .ok_or("archive block references an unknown object")?;
            if object.dtype != block.span.dtype || object.len != block.span.len {
                return Err("archive block attributes differ from its object".into());
            }
            referenced.insert(block.object);
        }
    }
    if referenced.len() != index.objects.len() {
        return Err("checkpoint archive contains unreferenced objects".into());
    }
    Ok(())
}

fn find_snapshot<'a>(index: &'a Index, name: &str) -> Result<&'a Snapshot, String> {
    index
        .snapshots
        .iter()
        .find(|snapshot| snapshot.name == name)
        .ok_or_else(|| format!("unknown archive snapshot {name}"))
}

fn checked_object(file: &mut File, objects: &[Object], id: usize) -> Result<CheckedObject, String> {
    let object = &objects[id];
    let encoded = read_range(file, object.offset, object.encoded_len)?;
    let (raw, base_encoded) = if let Some(base) = object.base {
        let base = &objects[base];
        let bytes = read_range(file, base.offset, base.encoded_len)?;
        let raw = decode_object_sized(&bytes, base.dtype, base.len, &base.digest)?;
        (
            decode_delta_sized(&encoded, &raw, object.dtype, object.len, &object.digest)?,
            Some(bytes),
        )
    } else {
        (
            decode_object_sized(&encoded, object.dtype, object.len, &object.digest)?,
            None,
        )
    };
    Ok(CheckedObject {
        raw,
        encoded,
        base_encoded,
    })
}

fn pack(
    output: &Path,
    identity: &Path,
    args: &[&str],
    independent: bool,
) -> Result<String, String> {
    let sources = args.chunks_exact(4);
    if !sources.remainder().is_empty() || sources.len() == 0 || sources.len() > MAX_SNAPSHOTS {
        return Err(HELP.to_owned());
    }
    let identity = read_json(identity, 4096)?;
    let mut hash = String::new();
    write_staged(output, false, |file| {
        let mut index = Index {
            identity,
            objects: Vec::new(),
            snapshots: Vec::new(),
        };
        let mut names = HashSet::new();
        let mut known = HashMap::new();
        let mut history = HashMap::<Span, VecDeque<usize>>::new();
        let mut offset = MAGIC.len() as u64;
        let mut spans = 0;
        file.write_all(MAGIC).map_err(io_error)?;
        for source in sources {
            let [name, manifest, expected, store] = source else {
                unreachable!("fixed-size source record")
            };
            if !valid_name(name) || !names.insert(*name) {
                return Err("invalid or duplicate checkpoint archive snapshot name".into());
            }
            let manifest = read_manifest(Path::new(manifest), expected, &index.identity)?;
            spans += manifest.blocks.len();
            if spans > MAX_BLOCKS {
                return Err("checkpoint archive span count exceeds limit".into());
            }
            let mut snapshot = Snapshot {
                name: (*name).to_owned(),
                blocks: Vec::with_capacity(manifest.blocks.len()),
            };
            for block in manifest.blocks {
                let id = if let Some(&id) = known.get(&block.digest) {
                    id
                } else {
                    let raw = read_resolved(Path::new(store), &block)?;
                    let (base, encoded) = choose_encoding(
                        file,
                        &index.objects,
                        &raw,
                        block.span.dtype,
                        if independent {
                            None
                        } else {
                            history.get(&block.span)
                        },
                    )?;
                    let id = index.objects.len();
                    file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
                    file.write_all(&encoded).map_err(io_error)?;
                    index.objects.push(Object {
                        digest: block.digest.clone(),
                        dtype: block.span.dtype,
                        len: block.span.len,
                        offset,
                        encoded_len: encoded.len(),
                        base,
                    });
                    offset += encoded.len() as u64;
                    known.insert(block.digest, id);
                    id
                };
                if index.objects[id].base.is_none() && !independent {
                    let candidates = history.entry(block.span.clone()).or_default();
                    candidates.retain(|&candidate| candidate != id);
                    if candidates.len() == BASE_CANDIDATES {
                        candidates.pop_front();
                    }
                    candidates.push_back(id);
                }
                snapshot.blocks.push(SnapshotBlock {
                    span: block.span,
                    object: id,
                });
            }
            index.snapshots.push(snapshot);
        }
        hash = finish_archive(file, &index, offset)?;
        Ok(())
    })?;
    Ok(hash)
}

fn finish_archive(file: &mut File, index: &Index, offset: u64) -> Result<String, String> {
    validate_index(index, offset)?;
    let bytes = serde_json::to_vec(index).map_err(|err| err.to_string())?;
    if bytes.len() > MAX_FORMAT {
        return Err("checkpoint archive index exceeds size limit".into());
    }
    let sha = <sha2::Sha256 as sha2::Digest>::digest(&bytes);
    file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
    file.write_all(&bytes).map_err(io_error)?;
    file.write_all(&(bytes.len() as u64).to_le_bytes())
        .map_err(io_error)?;
    file.write_all(&sha).map_err(io_error)?;
    Ok(hex_digest(&sha))
}

// ARC1 authenticates decoded objects. Verify even the records copied intact.
fn compact(mut archive: Archive, output: &Path, keep: &[&str]) -> Result<String, String> {
    let selected: HashSet<_> = keep.iter().copied().collect();
    let index = &mut archive.index;
    index
        .snapshots
        .retain(|s| selected.contains(s.name.as_str()));
    if keep.is_empty() || index.snapshots.len() != keep.len() {
        return Err("unknown or duplicate snapshot".into());
    }
    let used: HashSet<_> = index
        .snapshots
        .iter()
        .flat_map(|s| s.blocks.iter().map(|b| b.object))
        .collect();
    let mut ids = HashMap::new();
    let mut hash = String::new();
    write_staged(output, false, |file| {
        file.write_all(MAGIC).map_err(io_error)?;
        let mut offset = MAGIC.len() as u64;
        let mut objects = Vec::new();
        for (id, obj) in index.objects.iter().enumerate() {
            if !used.contains(&id) {
                continue;
            }
            let checked = checked_object(&mut archive.file, &index.objects, id)?;
            let base = obj.base.and_then(|b| ids.get(&b).copied());
            let bytes = if obj.base.is_some() && base.is_none() {
                encode_object(&checked.raw, obj.dtype)?
            } else {
                checked.encoded
            };
            file.write_all(&bytes).map_err(io_error)?;
            ids.insert(id, objects.len());
            objects.push(Object {
                digest: obj.digest.clone(),
                dtype: obj.dtype,
                len: obj.len,
                offset,
                encoded_len: bytes.len(),
                base,
            });
            offset += bytes.len() as u64;
        }
        for s in &mut index.snapshots {
            for b in &mut s.blocks {
                b.object = ids[&b.object];
            }
        }
        index.objects = objects;
        hash = finish_archive(file, index, offset)?;
        Ok(())
    })?;
    Ok(hash)
}

fn choose_encoding(
    file: &mut File,
    objects: &[Object],
    raw: &[u8],
    dtype: Dtype,
    candidates: Option<&VecDeque<usize>>,
) -> Result<(Option<usize>, Vec<u8>), String> {
    let mut encoded = encode_object(raw, dtype)?;
    let mut best_base = None;
    let mut best_cost = encoded.len();
    for id in candidates.into_iter().flatten().rev().copied() {
        if best_cost <= BASE_INDEX_OVERHEAD {
            break;
        }
        let base = checked_object(file, objects, id)?;
        let delta = encode_delta(base.raw, raw)?;
        let cost = delta.len() + BASE_INDEX_OVERHEAD;
        if cost < best_cost {
            encoded = delta;
            best_cost = cost;
            best_base = Some(id);
        }
    }
    Ok((best_base, encoded))
}

fn export(
    archive: &mut Archive,
    name: &str,
    store: &Path,
    manifest: &Path,
    with_deltas: bool,
) -> Result<String, String> {
    let snapshot = find_snapshot(&archive.index, name)?;
    ensure_store(store)?;
    let mut blocks = Vec::with_capacity(snapshot.blocks.len());
    let mut representations = HashMap::new();
    for entry in &snapshot.blocks {
        let object = &archive.index.objects[entry.object];
        let mut block = Block {
            span: entry.span.clone(),
            digest: object.digest.clone(),
            base: None,
        };
        if let Some(base) = representations.get(&entry.object) {
            block.base = Option::<String>::clone(base);
        } else {
            export_object(
                &mut archive.file,
                &archive.index.objects,
                entry.object,
                &mut block,
                store,
                with_deltas,
            )?;
            representations.insert(entry.object, block.base.clone());
        }
        blocks.push(block);
    }
    let identity = &archive.index.identity;
    let manifest_data = Manifest {
        version: if blocks.iter().any(|block| block.base.is_some()) {
            2
        } else {
            1
        },
        identity: Identity {
            model_sha256: identity.model_sha256.clone(),
            runtime: identity.runtime.clone(),
            position_semantics: identity.position_semantics.clone(),
            kv_layout: identity.kv_layout.clone(),
        },
        blocks,
    };
    publish_manifest(manifest, &manifest_data)
}

fn export_object(
    file: &mut File,
    objects: &[Object],
    id: usize,
    block: &mut Block,
    store: &Path,
    with_deltas: bool,
) -> Result<(), String> {
    if read_independent(store, block)?.is_some() {
        return Ok(());
    }
    let object = &objects[id];
    if with_deltas {
        block.base = object.base.map(|base| objects[base].digest.clone());
    }
    let checked = checked_object(file, objects, id)?;
    if let Some(base) = block.base_block() {
        let encoded = checked
            .base_encoded
            .ok_or("archive delta did not resolve a base")?;
        if read_independent(store, &base)?.is_none() {
            write_staged(&store.join(&base.digest), true, |file| {
                file.write_all(&encoded).map_err(io_error)
            })?;
        }
        write_staged(&store.join(block.delta_name(&base)), true, |file| {
            file.write_all(&checked.encoded).map_err(io_error)
        })?;
    } else {
        let encoded = if object.base.is_some() {
            encode_object(&checked.raw, object.dtype)?
        } else {
            checked.encoded
        };
        write_staged(&store.join(&block.digest), true, |file| {
            file.write_all(&encoded).map_err(io_error)
        })?;
    }
    Ok(())
}
